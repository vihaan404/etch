//! Compact versioned `.etch` binary persistence, CPU thumbnail rasterization,
//! crash-safe atomic background auto-save, and local folder library management.
//!
//! File layout (`.etch` v1):
//! ```text
//! [0..4]   magic            = b"ETCH"
//! [4..8]   version          = 1u32 (LE)
//! [8]      codec            = 1u8 (1 = zlib/flate2, 0 = raw)
//! [9..12]  flags            = [0u8; 3]
//! [12..16] meta_len         = u32 LE
//! [...]    meta_bytes       = created_secs(u64), modified_secs(u64), canvas_bg(u8),
//!                             grid_enabled(u8), cam_x(f64), cam_y(f64), cam_zoom(f64),
//!                             stroke_count(u64), image_count(u32)
//! [+4]     thumb_len        = u32 LE
//! [...]    thumb_png        = embedded PNG thumbnail (fast-readable without decompressing payload!)
//! [+8]     payload_len      = u64 LE
//! [...]    payload_bytes    = zlib-compressed assets + image placements + strokes
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use glam::DVec2;

use crate::camera::Camera;
use crate::document::{Document, MAX_GROUP_CHAIN_LEN, MAX_TOTAL_GROUP_REFS};
use crate::images::{CanvasImage, ImageData};
use crate::ink::{Aabb, InkKind, Stroke, StrokePoint};
use crate::ui::CanvasBg;

pub const ETCH_MAGIC: &[u8; 4] = b"ETCH";
const ETCH_VERSION_V1: u32 = 1;
const ETCH_VERSION_V2: u32 = 2;
pub const ETCH_VERSION: u32 = 3;
const CODEC_RAW: u8 = 0;
const CODEC_ZLIB: u8 = 1;

pub const THUMB_WIDTH: u32 = 640;
pub const THUMB_HEIGHT: u32 = 400;
/// Stored in `.etch` header byte 9 (`flags[0]`). Legacy files have `0` and are lazily
/// upgraded to crisp sub-pixel SDF thumbnails on first Gallery scan (preserving timestamps).
const THUMB_VERSION: u8 = 1;
/// Physical sub-pixel radius floor matching the GPU stroke shader (`src/renderer.rs`).
const THUMB_MIN_RADIUS_PX: f32 = 0.35;

// Sane upper caps for untrusted/corrupt `.etch` file validation (prevent OOM-abort on bad headers).
const MAX_META_LEN: usize = 64 * 1024;
const MAX_THUMB_LEN: usize = 16 * 1024 * 1024;
const MAX_ASSET_COUNT: usize = 100_000;
const MAX_ASSET_PNG_LEN: usize = 128 * 1024 * 1024;
const MAX_TOTAL_DECODED_IMAGE_BYTES: usize = 512 * 1024 * 1024;
const MAX_IMAGE_COUNT: usize = 200_000;
const MAX_STROKE_COUNT: usize = 5_000_000;
const MAX_POINTS_PER_STROKE: usize = 2_000_000;
const MAX_TOTAL_POINTS: usize = 25_000_000;
const MAX_GROUP_ENTRY_COUNT: usize = MAX_STROKE_COUNT + MAX_IMAGE_COUNT;
const MAX_DECOMPRESSED_PAYLOAD_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct EtchLimits {
    max_meta_len: usize,
    max_thumb_len: usize,
    max_asset_count: usize,
    max_asset_png_len: usize,
    max_total_decoded_image_bytes: usize,
    max_image_count: usize,
    max_stroke_count: usize,
    max_points_per_stroke: usize,
    max_total_points: usize,
    max_decompressed_payload_bytes: u64,
}

impl EtchLimits {
    const DEFAULT: Self = Self {
        max_meta_len: MAX_META_LEN,
        max_thumb_len: MAX_THUMB_LEN,
        max_asset_count: MAX_ASSET_COUNT,
        max_asset_png_len: MAX_ASSET_PNG_LEN,
        max_total_decoded_image_bytes: MAX_TOTAL_DECODED_IMAGE_BYTES,
        max_image_count: MAX_IMAGE_COUNT,
        max_stroke_count: MAX_STROKE_COUNT,
        max_points_per_stroke: MAX_POINTS_PER_STROKE,
        max_total_points: MAX_TOTAL_POINTS,
        max_decompressed_payload_bytes: MAX_DECOMPRESSED_PAYLOAD_BYTES,
    };
}

const MIN_ASSET_HEADER_BYTES: u64 = 12; // w(4) + h(4) + png_len(4)
const IMAGE_PLACEMENT_BYTES: u64 = 60; // id(8) + asset_idx(4) + 6 * f64(48)
const MIN_STROKE_HEADER_BYTES: u64 = 25; // id(8) + kind(1) + color(4) + width(8) + pt_count(4)
const STROKE_POINT_BYTES: u64 = 20; // x(8) + y(8) + pressure(4)
const MIN_GROUP_ENTRY_BYTES: u64 = 12; // elem_id(8) + chain_len(4)
const GROUP_ID_BYTES: u64 = 8; // group_id(8)

/// Metadata stored in the uncompressed header of an `.etch` file so the Folder Gallery
/// can scan dozens of canvases in milliseconds without decompressing stroke payloads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EtchMetadata {
    pub created_secs: u64,
    pub modified_secs: u64,
    pub canvas_bg: CanvasBg,
    pub grid_enabled: bool,
    pub camera_center: DVec2,
    pub camera_zoom: f64,
    pub stroke_count: u64,
    pub image_count: u32,
}

impl Default for EtchMetadata {
    fn default() -> Self {
        let now = unix_now_secs();
        Self {
            created_secs: now,
            modified_secs: now,
            canvas_bg: CanvasBg::PitchBlack,
            grid_enabled: true,
            camera_center: DVec2::ZERO,
            camera_zoom: 1.0,
            stroke_count: 0,
            image_count: 0,
        }
    }
}

/// Fast-read summary of an `.etch` file for the Gallery view.
#[derive(Debug, Clone)]
pub struct EtchSummary {
    pub path: PathBuf,
    pub name: String,
    pub meta: EtchMetadata,
    pub thumb_png: Vec<u8>,
}

/// Full loaded `.etch` document + view state.
pub struct LoadedEtch {
    pub doc: Document,
    pub meta: EtchMetadata,
    pub recovered_from_backup: bool,
}

/// Self-contained snapshot handed off to the background auto-save thread.
#[derive(Clone)]
pub struct EtchSnapshot {
    pub strokes: Vec<Stroke>,
    pub images: Vec<CanvasImage>,
    pub element_groups: BTreeMap<u64, Vec<u64>>,
    pub meta: EtchMetadata,
    pub doc_instance_id: u64,
    pub doc_revision: u64,
}

impl EtchSnapshot {
    pub fn capture(
        doc: &Document,
        camera: &Camera,
        canvas_bg: CanvasBg,
        grid_enabled: bool,
        created_secs: u64,
    ) -> Self {
        let strokes: Vec<Stroke> = doc.strokes().cloned().collect();
        let images: Vec<CanvasImage> = doc.images().cloned().collect();
        let element_groups = doc.all_element_groups().clone();
        let now = unix_now_secs();
        let meta = EtchMetadata {
            created_secs: if created_secs == 0 { now } else { created_secs },
            modified_secs: now,
            canvas_bg,
            grid_enabled,
            camera_center: camera.center,
            camera_zoom: camera.zoom,
            stroke_count: strokes.len() as u64,
            image_count: images.len() as u32,
        };
        Self {
            strokes,
            images,
            element_groups,
            meta,
            doc_instance_id: doc.instance_id(),
            doc_revision: doc.revision(),
        }
    }
}

/// Returns the current Unix timestamp in seconds.
pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Default local library folder: `%USERPROFILE%\Documents\Etch` on Windows.
pub fn default_library_root() -> PathBuf {
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        return PathBuf::from(profile).join("Documents").join("Etch");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join("Documents").join("Etch");
    }
    PathBuf::from("Etch")
}

/// Sanitizes a user-provided folder or canvas name so it is always a valid Windows filename.
pub fn sanitize_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || ch.is_control() {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    let out = out.trim().trim_end_matches('.').to_owned();
    if out.is_empty() {
        "Untitled".to_owned()
    } else {
        out
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Binary Encoding / Decoding
// ─────────────────────────────────────────────────────────────────────────────

fn write_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32(w: &mut impl Write, v: f32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f64(w: &mut impl Write, v: f64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u8(r: &mut impl Read) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64(r: &mut impl Read) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn encode_meta(meta: &EtchMetadata) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    let _ = write_u64(&mut buf, meta.created_secs);
    let _ = write_u64(&mut buf, meta.modified_secs);
    buf.push(meta.canvas_bg.to_u8());
    buf.push(u8::from(meta.grid_enabled));
    let _ = write_f64(&mut buf, meta.camera_center.x);
    let _ = write_f64(&mut buf, meta.camera_center.y);
    let _ = write_f64(&mut buf, meta.camera_zoom);
    let _ = write_u64(&mut buf, meta.stroke_count);
    let _ = write_u32(&mut buf, meta.image_count);
    buf
}

fn decode_meta(mut bytes: &[u8]) -> Result<EtchMetadata, String> {
    let err = |e: std::io::Error| format!("Corrupt .etch metadata: {e}");
    let created_secs = read_u64(&mut bytes).map_err(err)?;
    let modified_secs = read_u64(&mut bytes).map_err(err)?;
    let canvas_bg = CanvasBg::from_u8(read_u8(&mut bytes).map_err(err)?);
    let grid_enabled = read_u8(&mut bytes).map_err(err)? != 0;
    let cam_x = read_f64(&mut bytes).map_err(err)?;
    let cam_y = read_f64(&mut bytes).map_err(err)?;
    let cam_zoom = read_f64(&mut bytes).map_err(err)?;
    let stroke_count = read_u64(&mut bytes).map_err(err)?;
    let image_count = read_u32(&mut bytes).map_err(err)?;
    if !cam_x.is_finite() || !cam_y.is_finite() || !cam_zoom.is_finite() || cam_zoom <= 0.0 {
        return Err("Corrupt .etch metadata: non-finite or invalid camera".to_owned());
    }
    Ok(EtchMetadata {
        created_secs,
        modified_secs,
        canvas_bg,
        grid_enabled,
        camera_center: DVec2::new(cam_x, cam_y),
        camera_zoom: cam_zoom,
        stroke_count,
        image_count,
    })
}

fn try_alloc_bytes(
    len: usize,
    cap: usize,
    remaining: Option<u64>,
    label: &str,
) -> Result<Vec<u8>, String> {
    if len > cap {
        return Err(format!(
            "Corrupt .etch file: {label} length {len} exceeds cap {cap}"
        ));
    }
    if let Some(rem) = remaining
        && (len as u64) > rem
    {
        return Err(format!(
            "Truncated .etch file: {label} length {len} exceeds remaining {rem} bytes"
        ));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| format!("Allocation failed for .etch {label} ({len} bytes)"))?;
    buf.resize(len, 0);
    Ok(buf)
}

fn try_alloc_vec<T>(
    count: usize,
    cap: usize,
    max_by_bytes: Option<u64>,
    label: &str,
) -> Result<Vec<T>, String> {
    if count > cap {
        return Err(format!(
            "Corrupt .etch file: {label} count {count} exceeds cap {cap}"
        ));
    }
    if let Some(max_count) = max_by_bytes
        && (count as u64) > max_count
    {
        return Err(format!(
            "Truncated .etch file: {label} count {count} exceeds remaining capacity {max_count}"
        ));
    }
    let mut vec = Vec::new();
    vec.try_reserve_exact(count)
        .map_err(|_| format!("Allocation failed for .etch {label} ({count} items)"))?;
    Ok(vec)
}

fn encode_rgba_to_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc
            .write_header()
            .map_err(|e| format!("PNG header error: {e}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| format!("PNG write error: {e}"))?;
    }
    Ok(out)
}

fn png_decoded_rgba_bytes(png_bytes: &[u8]) -> Result<usize, String> {
    let decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let reader = decoder
        .read_info()
        .map_err(|e| format!("Embedded PNG header error: {e}"))?;
    let info = reader.info();
    if info.width == 0 || info.height == 0 {
        return Err("Embedded PNG has zero dimensions".to_owned());
    }
    (info.width as usize)
        .checked_mul(info.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "Embedded PNG dimensions overflow RGBA byte size".to_owned())
}

fn decode_png_to_rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .map_err(|e| format!("Embedded PNG decode error: {e}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((w, h, rgba.into_raw()))
}

fn validate_snapshot_for_write(
    snapshot: &EtchSnapshot,
    unique_assets: &[&Arc<ImageData>],
    meta_len: usize,
    thumb_len: usize,
    limits: EtchLimits,
) -> Result<(), String> {
    if meta_len > limits.max_meta_len || meta_len > u32::MAX as usize {
        return Err(format!(
            "Canvas metadata length {meta_len} exceeds limit {}",
            limits.max_meta_len
        ));
    }
    if !snapshot.meta.camera_center.is_finite()
        || !snapshot.meta.camera_zoom.is_finite()
        || snapshot.meta.camera_zoom <= 0.0
    {
        return Err("Canvas metadata has non-finite or invalid camera".to_owned());
    }
    if thumb_len > limits.max_thumb_len || thumb_len > u32::MAX as usize {
        return Err(format!(
            "Canvas thumbnail length {thumb_len} exceeds limit {}",
            limits.max_thumb_len
        ));
    }
    if unique_assets.len() > limits.max_asset_count || unique_assets.len() > u32::MAX as usize {
        return Err(format!(
            "Canvas image asset count {} exceeds limit {}",
            unique_assets.len(),
            limits.max_asset_count
        ));
    }
    let mut total_decoded_image_bytes: usize = 0;
    for asset in unique_assets {
        let png_bytes = asset.png_bytes()?;
        if png_bytes.len() > limits.max_asset_png_len || png_bytes.len() > u32::MAX as usize {
            return Err(format!(
                "Image asset PNG length {} exceeds limit {}",
                png_bytes.len(),
                limits.max_asset_png_len
            ));
        }
        total_decoded_image_bytes = total_decoded_image_bytes
            .checked_add(asset.rgba.len())
            .ok_or_else(|| "Total decoded image memory overflows budget".to_owned())?;
        if total_decoded_image_bytes > limits.max_total_decoded_image_bytes {
            return Err(format!(
                "Total decoded image memory {} exceeds limit {}",
                total_decoded_image_bytes, limits.max_total_decoded_image_bytes
            ));
        }
    }

    if snapshot.images.len() > limits.max_image_count || snapshot.images.len() > u32::MAX as usize {
        return Err(format!(
            "Canvas image placement count {} exceeds limit {}",
            snapshot.images.len(),
            limits.max_image_count
        ));
    }
    for img in &snapshot.images {
        if img.id == u64::MAX {
            return Err("Image ID u64::MAX is reserved".to_owned());
        }
        if !img.center.is_finite() || !img.half_u.is_finite() || !img.half_v.is_finite() {
            return Err(format!("Image {} contains non-finite transform", img.id));
        }
    }

    if snapshot.strokes.len() > limits.max_stroke_count
        || snapshot.strokes.len() > u32::MAX as usize
    {
        return Err(format!(
            "Canvas stroke count {} exceeds limit {}",
            snapshot.strokes.len(),
            limits.max_stroke_count
        ));
    }
    let mut total_points: usize = 0;
    for stroke in &snapshot.strokes {
        if stroke.id == u64::MAX {
            return Err("Stroke ID u64::MAX is reserved".to_owned());
        }
        if !stroke.width.is_finite() || stroke.width < 0.0 {
            return Err(format!("Stroke {} has invalid width", stroke.id));
        }
        if stroke.points.is_empty() {
            return Err(format!("Stroke {} has no points", stroke.id));
        }
        if stroke.points.len() > limits.max_points_per_stroke
            || stroke.points.len() > u32::MAX as usize
        {
            return Err(format!(
                "Stroke {} point count {} exceeds limit {}",
                stroke.id,
                stroke.points.len(),
                limits.max_points_per_stroke
            ));
        }
        total_points = total_points
            .checked_add(stroke.points.len())
            .ok_or_else(|| "Total stroke point count overflows budget".to_owned())?;
        if total_points > limits.max_total_points {
            return Err(format!(
                "Total stroke point count {total_points} exceeds limit {}",
                limits.max_total_points
            ));
        }
        for pt in stroke.points.iter() {
            if !pt.pos.is_finite() || !pt.pressure.is_finite() {
                return Err(format!("Stroke {} contains non-finite point data", stroke.id));
            }
        }
    }

    let mut total_group_refs: usize = 0;
    if snapshot.element_groups.len() > MAX_GROUP_ENTRY_COUNT
        || snapshot.element_groups.len() > u32::MAX as usize
    {
        return Err(format!(
            "Canvas group entry count {} exceeds limit {MAX_GROUP_ENTRY_COUNT}",
            snapshot.element_groups.len()
        ));
    }
    for (&elem_id, chain) in &snapshot.element_groups {
        if chain.is_empty() || chain.len() > MAX_GROUP_CHAIN_LEN {
            return Err(format!(
                "Element {elem_id} has invalid group chain length {}",
                chain.len()
            ));
        }
        for &gid in chain {
            if gid == 0 || gid == u64::MAX {
                return Err(format!("Element {elem_id} has reserved group ID {gid}"));
            }
        }
        total_group_refs = total_group_refs
            .checked_add(chain.len())
            .ok_or_else(|| "Total group ref count overflows budget".to_owned())?;
        if total_group_refs > MAX_TOTAL_GROUP_REFS {
            return Err(format!(
                "Total group ref count {total_group_refs} exceeds limit {MAX_TOTAL_GROUP_REFS}"
            ));
        }
    }

    let uncompressed_payload_bytes = 4u64
        .checked_add((snapshot.images.len() as u64).checked_mul(IMAGE_PLACEMENT_BYTES).ok_or_else(|| "Payload size overflow".to_owned())?)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| n.checked_add((snapshot.strokes.len() as u64).checked_mul(MIN_STROKE_HEADER_BYTES)?))
        .and_then(|n| n.checked_add((total_points as u64).checked_mul(STROKE_POINT_BYTES)?))
        .and_then(|n| n.checked_add(4))
        .and_then(|n| n.checked_add((snapshot.element_groups.len() as u64).checked_mul(MIN_GROUP_ENTRY_BYTES)?))
        .and_then(|n| n.checked_add((total_group_refs as u64).checked_mul(GROUP_ID_BYTES)?))
        .ok_or_else(|| "Uncompressed payload size overflows budget".to_owned())?;
    if uncompressed_payload_bytes > limits.max_decompressed_payload_bytes {
        return Err(format!(
            "Uncompressed canvas payload {uncompressed_payload_bytes} bytes exceeds limit {}",
            limits.max_decompressed_payload_bytes
        ));
    }

    Ok(())
}

fn collect_unique_assets(snapshot: &EtchSnapshot) -> (HashMap<u64, u32>, Vec<&Arc<ImageData>>) {
    let mut asset_map: HashMap<u64, u32> = HashMap::new();
    let mut unique_assets: Vec<&Arc<ImageData>> = Vec::new();
    for img in &snapshot.images {
        let aid = img.data.asset_id;
        if !asset_map.contains_key(&aid) {
            let idx = unique_assets.len() as u32;
            asset_map.insert(aid, idx);
            unique_assets.push(&img.data);
        }
    }
    (asset_map, unique_assets)
}

fn warm_png_caches_parallel(assets: &[&Arc<ImageData>]) -> Result<(), String> {
    if assets.is_empty() {
        return Ok(());
    }
    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(assets.len());
    if workers <= 1 {
        for asset in assets {
            let _ = asset.png_bytes()?;
        }
        return Ok(());
    }
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Result<(), String>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| -> Result<(), String> {
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= assets.len() {
                        break;
                    }
                    let _ = assets[i].png_bytes()?;
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("PNG encode worker panicked".to_owned())))
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

fn write_doc_placements_and_strokes(
    w: &mut impl Write,
    snapshot: &EtchSnapshot,
    asset_map: &HashMap<u64, u32>,
) -> Result<(), String> {
    let io_err = |e: std::io::Error| format!("Payload encode error: {e}");
    write_u32(w, snapshot.images.len() as u32).map_err(io_err)?;
    for img in &snapshot.images {
        let asset_idx = asset_map[&img.data.asset_id];
        write_u64(w, img.id).map_err(io_err)?;
        write_u32(w, asset_idx).map_err(io_err)?;
        write_f64(w, img.center.x).map_err(io_err)?;
        write_f64(w, img.center.y).map_err(io_err)?;
        write_f64(w, img.half_u.x).map_err(io_err)?;
        write_f64(w, img.half_u.y).map_err(io_err)?;
        write_f64(w, img.half_v.x).map_err(io_err)?;
        write_f64(w, img.half_v.y).map_err(io_err)?;
    }

    write_u32(w, snapshot.strokes.len() as u32).map_err(io_err)?;
    for stroke in &snapshot.strokes {
        write_u64(w, stroke.id).map_err(io_err)?;
        w.write_all(&[match stroke.kind {
            InkKind::Pen => 0,
            InkKind::Highlighter => 1,
        }])
        .map_err(io_err)?;
        w.write_all(&stroke.color).map_err(io_err)?;
        write_f64(w, stroke.width).map_err(io_err)?;
        write_u32(w, stroke.points.len() as u32).map_err(io_err)?;
        for pt in stroke.points.iter() {
            write_f64(w, pt.pos.x).map_err(io_err)?;
            write_f64(w, pt.pos.y).map_err(io_err)?;
            write_f32(w, pt.pressure).map_err(io_err)?;
        }
    }

    // v3 element groups section: element_id -> [innermost .. outermost group_id]
    write_u32(w, snapshot.element_groups.len() as u32).map_err(io_err)?;
    for (&elem_id, chain) in &snapshot.element_groups {
        write_u64(w, elem_id).map_err(io_err)?;
        write_u32(w, chain.len() as u32).map_err(io_err)?;
        for &gid in chain {
            write_u64(w, gid).map_err(io_err)?;
        }
    }
    Ok(())
}

fn encode_v2_doc_payload(
    snapshot: &EtchSnapshot,
    asset_map: &HashMap<u64, u32>,
) -> Result<Vec<u8>, String> {
    let encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    let mut bw = BufWriter::with_capacity(64 * 1024, encoder);
    write_doc_placements_and_strokes(&mut bw, snapshot, asset_map)?;
    let encoder = bw
        .into_inner()
        .map_err(|e| format!("Compression buffer flush error: {e}"))?;
    encoder
        .finish()
        .map_err(|e| format!("Compression finish error: {e}"))
}

fn decode_doc_placements_and_strokes(
    r: &mut impl Read,
    assets: &[Arc<ImageData>],
    max_bytes: u64,
    read_groups: bool,
) -> Result<(Vec<Stroke>, Vec<CanvasImage>, BTreeMap<u64, Vec<u64>>), String> {
    let err = |e: std::io::Error| format!("Corrupt .etch payload: {e}");
    let mut remaining = max_bytes;
    let consume = |rem: &mut u64, n: u64| -> Result<(), String> {
        *rem = rem
            .checked_sub(n)
            .ok_or_else(|| "Corrupt .etch payload: exceeds size budget".to_owned())?;
        Ok(())
    };

    consume(&mut remaining, 4)?;
    let image_count = read_u32(r).map_err(err)? as usize;
    let mut images: Vec<CanvasImage> = try_alloc_vec(
        image_count,
        MAX_IMAGE_COUNT,
        Some(remaining / IMAGE_PLACEMENT_BYTES),
        "image placement",
    )?;
    for _ in 0..image_count {
        consume(&mut remaining, IMAGE_PLACEMENT_BYTES)?;
        let id = read_u64(r).map_err(err)?;
        let asset_idx = read_u32(r).map_err(err)? as usize;
        let cx = read_f64(r).map_err(err)?;
        let cy = read_f64(r).map_err(err)?;
        let ux = read_f64(r).map_err(err)?;
        let uy = read_f64(r).map_err(err)?;
        let vx = read_f64(r).map_err(err)?;
        let vy = read_f64(r).map_err(err)?;
        if !cx.is_finite()
            || !cy.is_finite()
            || !ux.is_finite()
            || !uy.is_finite()
            || !vx.is_finite()
            || !vy.is_finite()
        {
            return Err(format!("Corrupt .etch payload: non-finite image {id} geometry"));
        }
        let data = assets
            .get(asset_idx)
            .ok_or_else(|| format!("Invalid image asset index {asset_idx}"))?
            .clone();
        images.push(CanvasImage::new(
            id,
            data,
            DVec2::new(cx, cy),
            DVec2::new(ux, uy),
            DVec2::new(vx, vy),
        ));
    }

    consume(&mut remaining, 4)?;
    let stroke_count = read_u32(r).map_err(err)? as usize;
    let mut strokes: Vec<Stroke> = try_alloc_vec(
        stroke_count,
        MAX_STROKE_COUNT,
        Some(remaining / MIN_STROKE_HEADER_BYTES),
        "stroke",
    )?;
    let mut total_points: usize = 0;
    for _ in 0..stroke_count {
        consume(&mut remaining, MIN_STROKE_HEADER_BYTES)?;
        let id = read_u64(r).map_err(err)?;
        let kind = match read_u8(r).map_err(err)? {
            0 => InkKind::Pen,
            1 => InkKind::Highlighter,
            other => return Err(format!("Corrupt .etch payload: invalid stroke kind {other}")),
        };
        let mut color = [0u8; 4];
        r.read_exact(&mut color).map_err(err)?;
        let width = read_f64(r).map_err(err)?;
        if !width.is_finite() || width < 0.0 {
            return Err(format!("Corrupt .etch payload: invalid stroke {id} width"));
        }
        let pt_count = read_u32(r).map_err(err)? as usize;
        let points_left = MAX_TOTAL_POINTS.saturating_sub(total_points);
        if pt_count > points_left {
            return Err(format!(
                "Corrupt .etch payload: total point count exceeds cap {MAX_TOTAL_POINTS}"
            ));
        }
        let mut pts: Vec<StrokePoint> = try_alloc_vec(
            pt_count,
            MAX_POINTS_PER_STROKE,
            Some(remaining / STROKE_POINT_BYTES),
            "stroke point",
        )?;
        for _ in 0..pt_count {
            consume(&mut remaining, STROKE_POINT_BYTES)?;
            let x = read_f64(r).map_err(err)?;
            let y = read_f64(r).map_err(err)?;
            let pressure = read_f32(r).map_err(err)?;
            if !x.is_finite() || !y.is_finite() || !pressure.is_finite() {
                return Err(format!(
                    "Corrupt .etch payload: non-finite point in stroke {id}"
                ));
            }
            pts.push(StrokePoint {
                pos: DVec2::new(x, y),
                pressure,
            });
        }
        total_points += pt_count;
        strokes.push(Stroke::new(id, kind, color, width, pts));
    }

    let mut element_groups: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    if read_groups {
        consume(&mut remaining, 4)?;
        let entry_count = read_u32(r).map_err(err)? as usize;
        if entry_count > MAX_GROUP_ENTRY_COUNT {
            return Err(format!(
                "Corrupt .etch payload: group entry count {entry_count} exceeds cap {MAX_GROUP_ENTRY_COUNT}"
            ));
        }
        if (entry_count as u64) > remaining / MIN_GROUP_ENTRY_BYTES {
            return Err(format!(
                "Truncated .etch payload: group entry count {entry_count} exceeds remaining capacity"
            ));
        }
        let mut total_group_refs: usize = 0;
        for _ in 0..entry_count {
            consume(&mut remaining, MIN_GROUP_ENTRY_BYTES)?;
            let elem_id = read_u64(r).map_err(err)?;
            let chain_len = read_u32(r).map_err(err)? as usize;
            if chain_len == 0 || chain_len > MAX_GROUP_CHAIN_LEN {
                return Err(format!(
                    "Corrupt .etch payload: element {elem_id} has invalid group chain length {chain_len}"
                ));
            }
            let refs_left = MAX_TOTAL_GROUP_REFS.saturating_sub(total_group_refs);
            if chain_len > refs_left {
                return Err(format!(
                    "Corrupt .etch payload: total group ref count exceeds cap {MAX_TOTAL_GROUP_REFS}"
                ));
            }
            let mut chain: Vec<u64> = try_alloc_vec(
                chain_len,
                MAX_GROUP_CHAIN_LEN,
                Some(remaining / GROUP_ID_BYTES),
                "group chain",
            )?;
            for _ in 0..chain_len {
                consume(&mut remaining, GROUP_ID_BYTES)?;
                let gid = read_u64(r).map_err(err)?;
                if gid == 0 || gid == u64::MAX {
                    return Err(format!(
                        "Corrupt .etch payload: invalid group ID {gid} on element {elem_id}"
                    ));
                }
                chain.push(gid);
            }
            total_group_refs += chain_len;
            if element_groups.insert(elem_id, chain).is_some() {
                return Err(format!(
                    "Corrupt .etch payload: duplicate group entry for element {elem_id}"
                ));
            }
        }
    }

    Ok((strokes, images, element_groups))
}

#[cfg(test)]
fn encode_payload_v1(snapshot: &EtchSnapshot) -> Result<Vec<u8>, String> {
    let mut raw = Vec::with_capacity(snapshot.strokes.len() * 64 + 1024);

    // Deduplicate embedded images by asset_id so duplicated screenshots are stored once.
    let mut asset_map: HashMap<u64, u32> = HashMap::new();
    let mut unique_assets: Vec<&Arc<ImageData>> = Vec::new();
    for img in &snapshot.images {
        let aid = img.data.asset_id;
        if !asset_map.contains_key(&aid) {
            let idx = unique_assets.len() as u32;
            asset_map.insert(aid, idx);
            unique_assets.push(&img.data);
        }
    }

    let io_err = |e: std::io::Error| format!("Payload encode error: {e}");
    write_u32(&mut raw, unique_assets.len() as u32).map_err(io_err)?;
    for asset in &unique_assets {
        let png_bytes = encode_rgba_to_png(asset.width, asset.height, &asset.rgba)?;
        write_u32(&mut raw, asset.width).map_err(io_err)?;
        write_u32(&mut raw, asset.height).map_err(io_err)?;
        write_u32(&mut raw, png_bytes.len() as u32).map_err(io_err)?;
        raw.write_all(&png_bytes).map_err(io_err)?;
    }

    write_u32(&mut raw, snapshot.images.len() as u32).map_err(io_err)?;
    for img in &snapshot.images {
        let asset_idx = asset_map[&img.data.asset_id];
        write_u64(&mut raw, img.id).map_err(io_err)?;
        write_u32(&mut raw, asset_idx).map_err(io_err)?;
        write_f64(&mut raw, img.center.x).map_err(io_err)?;
        write_f64(&mut raw, img.center.y).map_err(io_err)?;
        write_f64(&mut raw, img.half_u.x).map_err(io_err)?;
        write_f64(&mut raw, img.half_u.y).map_err(io_err)?;
        write_f64(&mut raw, img.half_v.x).map_err(io_err)?;
        write_f64(&mut raw, img.half_v.y).map_err(io_err)?;
    }

    write_u32(&mut raw, snapshot.strokes.len() as u32).map_err(io_err)?;
    for stroke in &snapshot.strokes {
        write_u64(&mut raw, stroke.id).map_err(io_err)?;
        raw.push(match stroke.kind {
            InkKind::Pen => 0,
            InkKind::Highlighter => 1,
        });
        raw.write_all(&stroke.color).map_err(io_err)?;
        write_f64(&mut raw, stroke.width).map_err(io_err)?;
        write_u32(&mut raw, stroke.points.len() as u32).map_err(io_err)?;
        for pt in stroke.points.iter() {
            write_f64(&mut raw, pt.pos.x).map_err(io_err)?;
            write_f64(&mut raw, pt.pos.y).map_err(io_err)?;
            write_f32(&mut raw, pt.pressure).map_err(io_err)?;
        }
    }

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(&raw)
        .map_err(|e| format!("Compression error: {e}"))?;
    encoder
        .finish()
        .map_err(|e| format!("Compression finish error: {e}"))
}

fn decode_payload(bytes: &[u8]) -> Result<(Vec<Stroke>, Vec<CanvasImage>), String> {
    decode_payload_with_budget(bytes, MAX_TOTAL_DECODED_IMAGE_BYTES)
}

fn decode_payload_with_budget(
    mut bytes: &[u8],
    max_total_rgba_bytes: usize,
) -> Result<(Vec<Stroke>, Vec<CanvasImage>), String> {
    let err = |e: std::io::Error| format!("Corrupt .etch payload: {e}");
    let asset_count = read_u32(&mut bytes).map_err(err)? as usize;
    let mut assets: Vec<Arc<ImageData>> = try_alloc_vec(
        asset_count,
        MAX_ASSET_COUNT,
        Some(bytes.len() as u64 / MIN_ASSET_HEADER_BYTES),
        "v1 image asset",
    )?;
    let mut total_rgba_bytes: usize = 0;
    for _ in 0..asset_count {
        let _w = read_u32(&mut bytes).map_err(err)?;
        let _h = read_u32(&mut bytes).map_err(err)?;
        let png_len = read_u32(&mut bytes).map_err(err)? as usize;
        if png_len > MAX_ASSET_PNG_LEN {
            return Err(format!(
                "Corrupt .etch file: v1 asset PNG length {png_len} exceeds cap {MAX_ASSET_PNG_LEN}"
            ));
        }
        if bytes.len() < png_len {
            return Err("Truncated image asset in .etch file".to_owned());
        }
        let (png_slice, rest) = bytes.split_at(png_len);
        bytes = rest;
        let expected_rgba_bytes = png_decoded_rgba_bytes(png_slice)?;
        total_rgba_bytes = total_rgba_bytes
            .checked_add(expected_rgba_bytes)
            .ok_or_else(|| "Corrupt .etch file: decoded image memory overflows budget".to_owned())?;
        if total_rgba_bytes > max_total_rgba_bytes {
            return Err(format!(
                "Corrupt .etch file: cumulative decoded image memory {total_rgba_bytes} exceeds cap {max_total_rgba_bytes}"
            ));
        }
        let (w, h, rgba) = decode_png_to_rgba(png_slice)?;
        if rgba.len() != expected_rgba_bytes {
            return Err("Decoded PNG RGBA length mismatch".to_owned());
        }
        let data = ImageData::new(w, h, rgba)
            .ok_or_else(|| "Invalid decoded image dimensions".to_owned())?;
        assets.push(Arc::new(data));
    }

    let remaining = bytes.len() as u64;
    let (strokes, images, _groups) =
        decode_doc_placements_and_strokes(&mut bytes, &assets, remaining, false)?;
    if !bytes.is_empty() {
        return Err(format!(
            "Corrupt .etch v1 payload: {} unexpected trailing bytes",
            bytes.len()
        ));
    }
    Ok((strokes, images))
}

/// Returns the hidden sibling rolling-backup path for a canvas (e.g. `.DBMS.etch.bak`).
pub fn backup_path_for(path: &Path) -> PathBuf {
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("canvas.etch");
    path.with_file_name(format!(".{fname}.bak"))
}

/// Tracks primary canvas paths that were recently recovered from `.bak` so the next
/// `save_etch_atomic` does not copy a corrupt primary file over a known-good `.bak`
/// before the new primary is safely installed.
fn recovered_paths() -> &'static Mutex<HashSet<PathBuf>> {
    static RECOVERED: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    RECOVERED.get_or_init(|| Mutex::new(HashSet::new()))
}

fn mark_recovered_from_backup(path: &Path) {
    if let Ok(mut guard) = recovered_paths().lock() {
        guard.insert(path.to_path_buf());
    }
}

fn is_recovered_from_backup(path: &Path) -> bool {
    recovered_paths()
        .lock()
        .is_ok_and(|guard| guard.contains(path))
}

fn clear_recovered_marker(path: &Path) {
    if let Ok(mut guard) = recovered_paths().lock() {
        guard.remove(path);
    }
}

fn transfer_recovered_marker(old_path: &Path, new_path: &Path) {
    if let Ok(mut guard) = recovered_paths().lock()
        && guard.remove(old_path)
    {
        guard.insert(new_path.to_path_buf());
    }
}

fn transfer_recovered_markers_under_folder(old_folder: &Path, new_folder: &Path) {
    if let Ok(mut guard) = recovered_paths().lock() {
        let moved: Vec<(PathBuf, PathBuf)> = guard
            .iter()
            .filter_map(|p| {
                p.strip_prefix(old_folder)
                    .ok()
                    .map(|rel| (p.clone(), new_folder.join(rel)))
            })
            .collect();
        for (old_p, new_p) in moved {
            guard.remove(&old_p);
            guard.insert(new_p);
        }
    }
}

fn clear_recovered_markers_under_folder(folder: &Path) {
    if let Ok(mut guard) = recovered_paths().lock() {
        guard.retain(|p| !p.starts_with(folder));
    }
}

/// Fast structural check (header + section sizes vs file length, no decompression)
/// used before copying an existing primary `.etch` file over `.bak`.
fn is_etch_file_structurally_valid(path: &Path) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let Ok(file_len) = file.metadata().map(|m| m.len()) else {
        return false;
    };
    let Ok((_meta, _thumb, codec, version, _thumb_ver, consumed)) =
        read_etch_header(&mut file, Some(file_len))
    else {
        return false;
    };
    if codec != CODEC_RAW && codec != CODEC_ZLIB {
        return false;
    }
    let Some(mut remaining) = file_len.checked_sub(consumed) else {
        return false;
    };
    if version == ETCH_VERSION_V1 {
        if remaining < 8 {
            return false;
        }
        let Ok(payload_len) = read_u64(&mut file) else {
            return false;
        };
        remaining -= 8;
        return payload_len == remaining;
    }
    // v2: assets table + payload_len + payload
    if remaining < 4 {
        return false;
    }
    let Ok(asset_count) = read_u32(&mut file) else {
        return false;
    };
    remaining -= 4;
    if (asset_count as usize) > MAX_ASSET_COUNT
        || (asset_count as u64) > remaining / MIN_ASSET_HEADER_BYTES
    {
        return false;
    }
    for _ in 0..asset_count {
        if remaining < MIN_ASSET_HEADER_BYTES {
            return false;
        }
        if read_u32(&mut file).is_err() || read_u32(&mut file).is_err() {
            return false;
        }
        let Ok(png_len) = read_u32(&mut file) else {
            return false;
        };
        remaining -= MIN_ASSET_HEADER_BYTES;
        let png_len_u64 = png_len as u64;
        if (png_len as usize) > MAX_ASSET_PNG_LEN || png_len_u64 > remaining {
            return false;
        }
        if file.seek(SeekFrom::Current(png_len_u64 as i64)).is_err() {
            return false;
        }
        remaining -= png_len_u64;
    }
    if remaining < 8 {
        return false;
    }
    let Ok(payload_len) = read_u64(&mut file) else {
        return false;
    };
    remaining -= 8;
    payload_len == remaining
}

/// Retries `fs::rename` with short exponential backoff so transient Windows Defender /
/// OneDrive scan locks never cause a failed save.
fn rename_with_retry(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    let delays_ms = [15u64, 30, 60, 120, 240];
    let mut last_err = None;
    for attempt in 0..=delays_ms.len() {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                if attempt < delays_ms.len() {
                    std::thread::sleep(std::time::Duration::from_millis(delays_ms[attempt]));
                }
            }
        }
    }
    Err(last_err.unwrap())
}

/// Atomically writes an `.etch` snapshot to `path` (temp file + `sync_all` + rolling `.bak`
/// preservation + retry-hardened atomic rename).
pub fn save_etch_atomic(path: &Path, snapshot: &EtchSnapshot) -> Result<(), String> {
    save_etch_atomic_with_limits(path, snapshot, EtchLimits::DEFAULT)
}

fn save_etch_atomic_with_limits(
    path: &Path,
    snapshot: &EtchSnapshot,
    limits: EtchLimits,
) -> Result<(), String> {
    save_etch_atomic_with_thumb(path, snapshot, limits, None)
}

fn save_etch_atomic_with_thumb(
    path: &Path,
    snapshot: &EtchSnapshot,
    limits: EtchLimits,
    precomputed_thumb: Option<&[u8]>,
) -> Result<(), String> {
    let meta_bytes = encode_meta(&snapshot.meta);
    let owned_thumb;
    let thumb_png: &[u8] = if let Some(cached) = precomputed_thumb {
        cached
    } else {
        owned_thumb = render_thumbnail_png(snapshot, THUMB_WIDTH, THUMB_HEIGHT)?;
        &owned_thumb
    };
    let (asset_map, unique_assets) = collect_unique_assets(snapshot);
    warm_png_caches_parallel(&unique_assets)?;
    validate_snapshot_for_write(
        snapshot,
        &unique_assets,
        meta_bytes.len(),
        thumb_png.len(),
        limits,
    )?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create folder: {e}"))?;
    }

    let compressed_payload = encode_v2_doc_payload(snapshot, &asset_map)?;

    // Write to a sibling temp file in the same directory so rename stays on the same volume.
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("canvas"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);

    let write_res = (|| -> Result<(), String> {
        let file = fs::File::create(&tmp_path).map_err(|e| format!("Create temp file: {e}"))?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);
        let io_err = |e: std::io::Error| format!("Write error: {e}");
        w.write_all(ETCH_MAGIC).map_err(io_err)?;
        write_u32(&mut w, ETCH_VERSION).map_err(io_err)?;
        w.write_all(&[CODEC_ZLIB, THUMB_VERSION, 0, 0]).map_err(io_err)?;
        write_u32(&mut w, meta_bytes.len() as u32).map_err(io_err)?;
        w.write_all(&meta_bytes).map_err(io_err)?;
        write_u32(&mut w, thumb_png.len() as u32).map_err(io_err)?;
        w.write_all(&thumb_png).map_err(io_err)?;

        // v2 assets section: uncompressed container of already-compressed PNG blobs
        write_u32(&mut w, unique_assets.len() as u32).map_err(io_err)?;
        for asset in &unique_assets {
            let png_bytes = asset.png_bytes()?;
            write_u32(&mut w, asset.width).map_err(io_err)?;
            write_u32(&mut w, asset.height).map_err(io_err)?;
            write_u32(&mut w, png_bytes.len() as u32).map_err(io_err)?;
            w.write_all(png_bytes).map_err(io_err)?;
        }

        // v2 document payload section: zlib-compressed image placements + strokes
        write_u64(&mut w, compressed_payload.len() as u64).map_err(io_err)?;
        w.write_all(&compressed_payload).map_err(io_err)?;
        let file = w.into_inner().map_err(|e| format!("Flush error: {e}"))?;
        file.sync_all().map_err(|e| format!("Sync error: {e}"))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    // Preserve the previous verified `.etch` file as a rolling `.bak` before replacing it,
    // so two complete synced copies exist on disk at all times.
    // Never overwrite a known-good `.bak` with a corrupt primary (e.g., after `.bak` recovery).
    if path.exists() && !is_recovered_from_backup(path) && is_etch_file_structurally_valid(path) {
        let bak_path = backup_path_for(path);
        let bak_tmp = path.with_file_name(format!(
            ".{}.{}.bak.tmp",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("canvas"),
            std::process::id()
        ));
        if fs::copy(path, &bak_tmp).is_ok() {
            if let Ok(f) = fs::OpenOptions::new().write(true).open(&bak_tmp) {
                let _ = f.sync_all();
            }
            if rename_with_retry(&bak_tmp, &bak_path).is_err() {
                let _ = fs::remove_file(&bak_tmp);
            }
        }
    }

    if let Err(err) = rename_with_retry(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("Atomic replace failed: {err}"));
    }

    // Only clear the recovery marker once the new verified primary is safely installed.
    clear_recovered_marker(path);
    Ok(())
}

/// Fast-reads only the header metadata & embedded thumbnail PNG from an `.etch` file,
/// automatically falling back to its rolling `.bak` copy if the primary file is damaged.
pub fn read_etch_summary(path: &Path) -> Result<EtchSummary, String> {
    match read_etch_summary_raw(path, path) {
        Ok(s) => Ok(s),
        Err(primary_err) => {
            let bak = backup_path_for(path);
            if bak.is_file() {
                read_etch_summary_raw(&bak, path).map_err(|_| primary_err)
            } else {
                Err(primary_err)
            }
        }
    }
}

fn read_etch_summary_raw(read_from: &Path, logical_path: &Path) -> Result<EtchSummary, String> {
    let file =
        fs::File::open(read_from).map_err(|e| format!("Open {}: {e}", read_from.display()))?;
    let file_len = file.metadata().ok().map(|m| m.len());
    let mut r = BufReader::new(file);
    let (meta, mut thumb_png, _codec, _version, thumb_version, _consumed) =
        read_etch_header(&mut r, file_len)?;
    drop(r);

    // Lazily upgrade legacy (pre-subpixel-SDF) thumbnails in memory for display.
    // Keep Gallery scans strictly read-only so we never overwrite edits from another window;
    // the upgraded embedded thumbnail will persist naturally on the next real save.
    if thumb_version < THUMB_VERSION
        && (meta.stroke_count > 0 || meta.image_count > 0)
        && read_from == logical_path
        && let Ok(loaded) = load_etch_raw(read_from)
    {
        let snap = EtchSnapshot {
            strokes: loaded.doc.strokes().cloned().collect(),
            images: loaded.doc.images().cloned().collect(),
            element_groups: loaded.doc.all_element_groups().clone(),
            meta: loaded.meta,
            doc_instance_id: loaded.doc.instance_id(),
            doc_revision: loaded.doc.revision(),
        };
        if let Ok(fresh_thumb) = render_thumbnail_png(&snap, THUMB_WIDTH, THUMB_HEIGHT) {
            thumb_png = fresh_thumb;
        }
    }

    let name = logical_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled")
        .to_owned();
    Ok(EtchSummary {
        path: logical_path.to_path_buf(),
        name,
        meta,
        thumb_png,
    })
}

fn decode_assets_parallel(raw_assets: Vec<Vec<u8>>) -> Result<Vec<Arc<ImageData>>, String> {
    decode_assets_parallel_with_budget(raw_assets, MAX_TOTAL_DECODED_IMAGE_BYTES)
}

fn decode_assets_parallel_with_budget(
    raw_assets: Vec<Vec<u8>>,
    max_total_rgba_bytes: usize,
) -> Result<Vec<Arc<ImageData>>, String> {
    if raw_assets.is_empty() {
        return Ok(Vec::new());
    }

    // Pre-validate cumulative decoded RGBA memory budget from PNG headers before allocating pixels.
    let mut expected_sizes = Vec::with_capacity(raw_assets.len());
    let mut total_rgba_bytes: usize = 0;
    for png_bytes in &raw_assets {
        let rgba_bytes = png_decoded_rgba_bytes(png_bytes)?;
        total_rgba_bytes = total_rgba_bytes
            .checked_add(rgba_bytes)
            .ok_or_else(|| "Corrupt .etch file: decoded image memory overflows budget".to_owned())?;
        if total_rgba_bytes > max_total_rgba_bytes {
            return Err(format!(
                "Corrupt .etch file: cumulative decoded image memory {total_rgba_bytes} exceeds cap {max_total_rgba_bytes}"
            ));
        }
        expected_sizes.push(rgba_bytes);
    }

    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(raw_assets.len());

    if workers <= 1 {
        return raw_assets
            .into_iter()
            .zip(expected_sizes)
            .map(|(png_bytes, expected_rgba_bytes)| {
                let (w, h, rgba) = decode_png_to_rgba(&png_bytes)?;
                if rgba.len() != expected_rgba_bytes {
                    return Err("Decoded PNG RGBA length mismatch".to_owned());
                }
                let data = ImageData::new_with_png(w, h, rgba, png_bytes)
                    .ok_or_else(|| "Invalid decoded image dimensions".to_owned())?;
                Ok(Arc::new(data))
            })
            .collect();
    }

    // Move each encoded PNG buffer into its worker without cloning.
    let inputs: Vec<Mutex<Option<Vec<u8>>>> =
        raw_assets.into_iter().map(|b| Mutex::new(Some(b))).collect();
    let slots: Vec<Mutex<Option<Result<Arc<ImageData>, String>>>> =
        (0..inputs.len()).map(|_| Mutex::new(None)).collect();
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);

    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if failed.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= inputs.len() {
                    break;
                }
                let png_bytes = inputs[i].lock().unwrap().take().unwrap();
                let res = decode_png_to_rgba(&png_bytes).and_then(|(w, h, rgba)| {
                    if rgba.len() != expected_sizes[i] {
                        return Err("Decoded PNG RGBA length mismatch".to_owned());
                    }
                    ImageData::new_with_png(w, h, rgba, png_bytes)
                        .map(Arc::new)
                        .ok_or_else(|| "Invalid decoded image dimensions".to_owned())
                });
                if res.is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                *slots[i].lock().unwrap() = Some(res);
            });
        }
    });

    let mut assets = Vec::with_capacity(slots.len());
    let mut first_err: Option<String> = None;
    for slot in slots {
        match slot.into_inner().unwrap() {
            Some(Ok(img)) => assets.push(img),
            Some(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            None => {
                if first_err.is_none() {
                    first_err = Some("Missing decoded image asset".to_owned());
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(assets)
}

/// Loads a full `.etch` document + metadata (camera, background, grid).
/// If the primary file is ever damaged or truncated externally, automatically recovers
/// from the sibling rolling `.bak` copy so mindmaps are never lost.
pub fn load_etch(path: &Path) -> Result<LoadedEtch, String> {
    match load_etch_raw(path) {
        Ok(loaded) => {
            clear_recovered_marker(path);
            Ok(loaded)
        }
        Err(primary_err) => {
            let bak = backup_path_for(path);
            if bak.is_file() {
                let mut recovered = load_etch_raw(&bak).map_err(|bak_err| {
                    format!("{primary_err} (backup recovery also failed: {bak_err})")
                })?;
                recovered.recovered_from_backup = true;
                mark_recovered_from_backup(path);
                Ok(recovered)
            } else {
                Err(primary_err)
            }
        }
    }
}

fn load_etch_raw(path: &Path) -> Result<LoadedEtch, String> {
    let file = fs::File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Stat {}: {e}", path.display()))?
        .len();
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let (meta, _thumb, codec, version, _thumb_ver, header_consumed) =
        read_etch_header(&mut r, Some(file_len))?;
    let mut remaining = file_len
        .checked_sub(header_consumed)
        .ok_or_else(|| "Truncated .etch file after header".to_owned())?;

    let (strokes, images, element_groups) = if version == ETCH_VERSION_V1 {
        if remaining < 8 {
            return Err("Truncated .etch v1 payload length".to_owned());
        }
        let payload_len_u64 = read_u64(&mut r).map_err(|e| format!("Read payload len: {e}"))?;
        remaining -= 8;
        if payload_len_u64 > remaining {
            return Err(format!(
                "Truncated .etch v1 file: payload length {payload_len_u64} exceeds remaining {remaining} bytes"
            ));
        }
        if payload_len_u64 != remaining {
            return Err(format!(
                "Corrupt .etch v1 file: {} unexpected trailing bytes after payload",
                remaining - payload_len_u64
            ));
        }
        let payload_len = usize::try_from(payload_len_u64)
            .map_err(|_| format!("Corrupt .etch v1 payload length {payload_len_u64}"))?;
        let mut payload_buf = try_alloc_bytes(
            payload_len,
            MAX_DECOMPRESSED_PAYLOAD_BYTES as usize,
            Some(remaining),
            "v1 payload",
        )?;
        r.read_exact(&mut payload_buf)
            .map_err(|e| format!("Read payload: {e}"))?;

        let decompressed = match codec {
            CODEC_RAW => payload_buf,
            CODEC_ZLIB => {
                let mut dec = ZlibDecoder::new(payload_buf.as_slice())
                    .take(MAX_DECOMPRESSED_PAYLOAD_BYTES + 1);
                let mut out = Vec::new();
                dec.read_to_end(&mut out)
                    .map_err(|e| format!("Decompression error: {e}"))?;
                if (out.len() as u64) > MAX_DECOMPRESSED_PAYLOAD_BYTES {
                    return Err(format!(
                        "Decompressed .etch v1 payload exceeds limit ({MAX_DECOMPRESSED_PAYLOAD_BYTES} bytes)"
                    ));
                }
                if dec.into_inner().total_in() != payload_len_u64 {
                    return Err("Corrupt .etch v1 payload: unexpected trailing compressed data".to_owned());
                }
                out
            }
            other => return Err(format!("Unsupported .etch compression codec {other}")),
        };
        let (strokes, images) = decode_payload(&decompressed)?;
        (strokes, images, BTreeMap::new())
    } else {
        let read_groups = version >= ETCH_VERSION;
        let err = |e: std::io::Error| format!("Read .etch v{version} assets: {e}");
        if remaining < 4 {
            return Err(format!("Truncated .etch v{version} asset count"));
        }
        let asset_count = read_u32(&mut r).map_err(err)? as usize;
        remaining -= 4;
        let mut raw_assets: Vec<Vec<u8>> = try_alloc_vec(
            asset_count,
            MAX_ASSET_COUNT,
            Some(remaining / MIN_ASSET_HEADER_BYTES),
            "v2 image asset",
        )?;
        for _ in 0..asset_count {
            if remaining < MIN_ASSET_HEADER_BYTES {
                return Err(format!("Truncated .etch v{version} asset header"));
            }
            let _w = read_u32(&mut r).map_err(err)?;
            let _h = read_u32(&mut r).map_err(err)?;
            let png_len = read_u32(&mut r).map_err(err)? as usize;
            remaining -= MIN_ASSET_HEADER_BYTES;
            let mut png_bytes = try_alloc_bytes(
                png_len,
                MAX_ASSET_PNG_LEN,
                Some(remaining),
                "v2 asset PNG",
            )?;
            r.read_exact(&mut png_bytes).map_err(err)?;
            remaining -= png_len as u64;
            raw_assets.push(png_bytes);
        }
        let assets = decode_assets_parallel(raw_assets)?;

        if remaining < 8 {
            return Err(format!("Truncated .etch v{version} payload length"));
        }
        let payload_len = read_u64(&mut r).map_err(|e| format!("Read payload len: {e}"))?;
        remaining -= 8;
        if payload_len > remaining {
            return Err(format!(
                "Truncated .etch v{version} file: payload length {payload_len} exceeds remaining {remaining} bytes"
            ));
        }
        if payload_len != remaining {
            return Err(format!(
                "Corrupt .etch v{version} file: {} unexpected trailing bytes after payload",
                remaining - payload_len
            ));
        }
        let limited = r.by_ref().take(payload_len);
        match codec {
            CODEC_RAW => {
                if payload_len > MAX_DECOMPRESSED_PAYLOAD_BYTES {
                    return Err(format!(
                        "Corrupt .etch v{version} raw payload length {payload_len} exceeds cap {MAX_DECOMPRESSED_PAYLOAD_BYTES}"
                    ));
                }
                let mut br = BufReader::with_capacity(64 * 1024, limited);
                let decoded =
                    decode_doc_placements_and_strokes(&mut br, &assets, payload_len, read_groups)?;
                let mut trailing = [0u8; 1];
                match br.read(&mut trailing) {
                    Ok(0) => decoded,
                    Ok(_) => {
                        return Err(format!(
                            "Corrupt .etch v{version} raw payload: unexpected trailing data"
                        ));
                    }
                    Err(e) => return Err(format!("Corrupt .etch v{version} raw payload: {e}")),
                }
            }
            CODEC_ZLIB => {
                let dec = flate2::bufread::ZlibDecoder::new(limited);
                let bounded = dec.take(MAX_DECOMPRESSED_PAYLOAD_BYTES + 1);
                let mut br = BufReader::with_capacity(64 * 1024, bounded);
                let decoded = decode_doc_placements_and_strokes(
                    &mut br,
                    &assets,
                    MAX_DECOMPRESSED_PAYLOAD_BYTES,
                    read_groups,
                )?;
                let mut trailing = [0u8; 1];
                match br.read(&mut trailing) {
                    Ok(0) => {}
                    Ok(_) => {
                        return Err(format!(
                            "Corrupt .etch v{version} payload: unexpected trailing decompressed data"
                        ));
                    }
                    Err(e) => return Err(format!("Corrupt .etch v{version} compressed stream: {e}")),
                }
                let dec = br.into_inner().into_inner();
                if dec.total_in() != payload_len {
                    return Err(format!(
                        "Corrupt .etch v{version} payload: {} unexpected trailing compressed bytes",
                        payload_len.saturating_sub(dec.total_in())
                    ));
                }
                decoded
            }
            other => return Err(format!("Unsupported .etch compression codec {other}")),
        }
    };

    let doc = Document::from_parts_with_groups(strokes, images, element_groups)?;
    Ok(LoadedEtch {
        doc,
        meta,
        recovered_from_backup: false,
    })
}

fn read_etch_header(
    r: &mut impl Read,
    file_len: Option<u64>,
) -> Result<(EtchMetadata, Vec<u8>, u8, u32, u8, u64), String> {
    let err = |e: std::io::Error| format!("Read .etch header: {e}");
    let mut consumed = 0u64;
    let remaining_after = |file_len: Option<u64>, used: u64| -> Option<u64> {
        file_len.map(|total| total.saturating_sub(used))
    };

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(err)?;
    if &magic != ETCH_MAGIC {
        return Err("Not an .etch file (bad magic)".to_owned());
    }
    let version = read_u32(r).map_err(err)?;
    if !matches!(version, ETCH_VERSION_V1 | ETCH_VERSION_V2 | ETCH_VERSION) {
        return Err(format!("Unsupported .etch version {version}"));
    }
    let codec = read_u8(r).map_err(err)?;
    let mut flags = [0u8; 3];
    r.read_exact(&mut flags).map_err(err)?;
    let thumb_version = flags[0];
    consumed += 12;

    let meta_len = read_u32(r).map_err(err)? as usize;
    consumed += 4;
    let mut meta_buf = try_alloc_bytes(
        meta_len,
        MAX_META_LEN,
        remaining_after(file_len, consumed),
        "metadata",
    )?;
    r.read_exact(&mut meta_buf).map_err(err)?;
    consumed += meta_len as u64;
    let meta = decode_meta(&meta_buf)?;

    let thumb_len = read_u32(r).map_err(err)? as usize;
    consumed += 4;
    let mut thumb_png = try_alloc_bytes(
        thumb_len,
        MAX_THUMB_LEN,
        remaining_after(file_len, consumed),
        "thumbnail",
    )?;
    r.read_exact(&mut thumb_png).map_err(err)?;
    consumed += thumb_len as u64;

    Ok((meta, thumb_png, codec, version, thumb_version, consumed))
}

// ─────────────────────────────────────────────────────────────────────────────
// Fast CPU Thumbnail Rasterizer (runs on background thread, never stalls GPU!)
// ─────────────────────────────────────────────────────────────────────────────

/// Renders a crisp, anti-aliased thumbnail PNG of `snapshot` fitted to its content bounds.
pub fn render_thumbnail_png(
    snapshot: &EtchSnapshot,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let w = width as usize;
    let h = height as usize;
    let bg = snapshot.meta.canvas_bg.rgb();
    let mut rgba = vec![0u8; w * h * 4];
    for px in rgba.chunks_exact_mut(4) {
        px[0] = bg[0];
        px[1] = bg[1];
        px[2] = bg[2];
        px[3] = 255;
    }

    // Subtle dot grid hint in empty or grid-enabled canvases
    if snapshot.meta.grid_enabled {
        let dot_rgb = [
            bg[0].saturating_add(26),
            bg[1].saturating_add(30),
            bg[2].saturating_add(38),
        ];
        let step = (w / 16).max(16);
        let offset = step / 2;
        for y in (offset..h).step_by(step) {
            for x in (offset..w).step_by(step) {
                let i = (y * w + x) * 4;
                rgba[i] = dot_rgb[0];
                rgba[i + 1] = dot_rgb[1];
                rgba[i + 2] = dot_rgb[2];
            }
        }
    }

    let mut bounds = Aabb::EMPTY;
    for s in &snapshot.strokes {
        if !s.bounds.is_empty() {
            bounds.include(s.bounds.min);
            bounds.include(s.bounds.max);
        }
    }
    for img in &snapshot.images {
        if !img.bounds.is_empty() {
            bounds.include(img.bounds.min);
            bounds.include(img.bounds.max);
        }
    }

    if bounds.is_empty() {
        return encode_rgba_to_png(width, height, &rgba);
    }

    let bw = (bounds.max.x - bounds.min.x).max(40.0);
    let bh = (bounds.max.y - bounds.min.y).max(40.0);
    let pad = 0.08;
    let avail_w = width as f64 * (1.0 - 2.0 * pad);
    let avail_h = height as f64 * (1.0 - 2.0 * pad);
    let zoom = (avail_w / bw).min(avail_h / bh);
    let center = (bounds.min + bounds.max) * 0.5;
    let half_vp = DVec2::new(width as f64 * 0.5, height as f64 * 0.5);

    let world_to_px = |p: DVec2| -> (f32, f32) {
        let s = (p - center) * zoom + half_vp;
        (s.x as f32, s.y as f32)
    };

    // 1. Pasted images (affine-mapped into thumbnail)
    for img in &snapshot.images {
        rasterize_image_thumb(&mut rgba, width, height, img, center, zoom, half_vp);
    }

    // 2. Highlighters (MAX-blended layer behind ink, matching GPU pipeline)
    let has_hl = snapshot
        .strokes
        .iter()
        .any(|s| s.kind == InkKind::Highlighter);
    if has_hl {
        let mut hl_buf = vec![0u8; w * h * 4];
        for s in snapshot
            .strokes
            .iter()
            .filter(|s| s.kind == InkKind::Highlighter)
        {
            let alpha = (s.color[3] as f32 / 255.0) * 0.42;
            rasterize_stroke_thumb(&mut hl_buf, width, height, s, zoom, alpha, true, &world_to_px);
        }
        // Composite premultiplied MAX layer over rgba
        for i in (0..rgba.len()).step_by(4) {
            let a = hl_buf[i + 3] as f32 / 255.0;
            if a > 0.0 {
                let inv = 1.0 - a;
                rgba[i] = (hl_buf[i] as f32 + rgba[i] as f32 * inv).min(255.0) as u8;
                rgba[i + 1] = (hl_buf[i + 1] as f32 + rgba[i + 1] as f32 * inv).min(255.0) as u8;
                rgba[i + 2] = (hl_buf[i + 2] as f32 + rgba[i + 2] as f32 * inv).min(255.0) as u8;
            }
        }
    }

    // 3. Pen strokes on top
    for s in snapshot.strokes.iter().filter(|s| s.kind == InkKind::Pen) {
        let alpha = s.color[3] as f32 / 255.0;
        rasterize_stroke_thumb(&mut rgba, width, height, s, zoom, alpha, false, &world_to_px);
    }

    encode_rgba_to_png(width, height, &rgba)
}

fn rasterize_image_thumb(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    img: &CanvasImage,
    cam_center: DVec2,
    zoom: f64,
    half_vp: DVec2,
) {
    let corners = img.corners();
    let mut min_x = width as f64;
    let mut min_y = height as f64;
    let mut max_x = 0.0f64;
    let mut max_y = 0.0f64;
    for c in corners {
        let s = (c - cam_center) * zoom + half_vp;
        min_x = min_x.min(s.x);
        min_y = min_y.min(s.y);
        max_x = max_x.max(s.x);
        max_y = max_y.max(s.y);
    }
    let x0 = (min_x.floor() as i32).clamp(0, width as i32);
    let y0 = (min_y.floor() as i32).clamp(0, height as i32);
    let x1 = (max_x.ceil() as i32).clamp(0, width as i32);
    let y1 = (max_y.ceil() as i32).clamp(0, height as i32);

    let det = img.half_u.x * img.half_v.y - img.half_u.y * img.half_v.x;
    if det.abs() < 1e-12 {
        return;
    }
    let inv_det = 1.0 / det;
    let src_w = img.data.width as usize;
    let src_h = img.data.height as usize;

    for py in y0..y1 {
        let wy = cam_center.y + (py as f64 + 0.5 - half_vp.y) / zoom;
        for px in x0..x1 {
            let wx = cam_center.x + (px as f64 + 0.5 - half_vp.x) / zoom;
            let dx = wx - img.center.x;
            let dy = wy - img.center.y;
            let a = (dx * img.half_v.y - dy * img.half_v.x) * inv_det;
            let b = (img.half_u.x * dy - img.half_u.y * dx) * inv_det;
            if a.abs() <= 1.0 && b.abs() <= 1.0 {
                let u = ((a + 1.0) * 0.5).clamp(0.0, 0.9999);
                let v = ((b + 1.0) * 0.5).clamp(0.0, 0.9999);
                let sx = (u * src_w as f64) as usize;
                let sy = (v * src_h as f64) as usize;
                let si = (sy * src_w + sx) * 4;
                let di = (py as usize * width as usize + px as usize) * 4;
                let sa = img.data.rgba[si + 3] as f32 / 255.0;
                let inv = 1.0 - sa;
                rgba[di] = (img.data.rgba[si] as f32 * sa + rgba[di] as f32 * inv) as u8;
                rgba[di + 1] =
                    (img.data.rgba[si + 1] as f32 * sa + rgba[di + 1] as f32 * inv) as u8;
                rgba[di + 2] =
                    (img.data.rgba[si + 2] as f32 * sa + rgba[di + 2] as f32 * inv) as u8;
            }
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[allow(clippy::too_many_arguments)]
fn rasterize_stroke_thumb(
    buf: &mut [u8],
    width: u32,
    height: u32,
    stroke: &Stroke,
    zoom: f64,
    alpha: f32,
    max_blend: bool,
    world_to_px: &impl Fn(DVec2) -> (f32, f32),
) {
    if stroke.points.is_empty() {
        return;
    }
    let color = stroke.color;
    let w = width as i32;
    let h = height as i32;
    let base_r_px = stroke.width * 0.5 * zoom;
    let point_rf = |pressure: f32| -> (f32, f32) {
        let mult = match stroke.kind {
            InkKind::Highlighter => 1.0,
            InkKind::Pen => (pressure as f64).clamp(0.45, 1.40),
        };
        let true_r = (base_r_px * mult) as f32;
        let r = true_r.max(THUMB_MIN_RADIUS_PX);
        let fade = (true_r / THUMB_MIN_RADIUS_PX).clamp(0.08, 1.0);
        (r, fade)
    };

    // Fast path for sub-pixel strokes at 100k+ scale: plot a single sub-pixel-faded pixel at center.
    let (min_x, min_y) = world_to_px(stroke.bounds.min);
    let (max_x, max_y) = world_to_px(stroke.bounds.max);
    if (max_x - min_x) < 1.2 && (max_y - min_y) < 1.2 {
        let cx = ((min_x + max_x) * 0.5) as i32;
        let cy = ((min_y + max_y) * 0.5) as i32;
        if cx >= 0 && cx < w && cy >= 0 && cy < h {
            let (r, fade) = point_rf(stroke.points[0].pressure);
            let center_cov = (r + 0.5).min(1.0);
            let a = (alpha * center_cov * fade).clamp(0.0, 1.0);
            let idx = (cy as usize * width as usize + cx as usize) * 4;
            if max_blend {
                let pr = (color[0] as f32 * a).round() as u8;
                let pg = (color[1] as f32 * a).round() as u8;
                let pb = (color[2] as f32 * a).round() as u8;
                let pa = (a * 255.0).round() as u8;
                buf[idx] = buf[idx].max(pr);
                buf[idx + 1] = buf[idx + 1].max(pg);
                buf[idx + 2] = buf[idx + 2].max(pb);
                buf[idx + 3] = buf[idx + 3].max(pa);
            } else {
                let inv = 1.0 - a;
                buf[idx] = (color[0] as f32 * a + buf[idx] as f32 * inv) as u8;
                buf[idx + 1] = (color[1] as f32 * a + buf[idx + 1] as f32 * inv) as u8;
                buf[idx + 2] = (color[2] as f32 * a + buf[idx + 2] as f32 * inv) as u8;
            }
        }
        return;
    }

    // Analytic tapered SDF capsule matching `src/shaders/stroke.wgsl`:
    // - true sub-pixel radius floor (0.35px) + proportional opacity fade
    // - +0.5px AA edge
    // - start-cap disk subtraction when zoomed out (fade < 0.99) so curved joints never blob
    let mut draw_capsule = |ax: f32,
                            ay: f32,
                            r0: f32,
                            fade0: f32,
                            bx: f32,
                            by: f32,
                            r1: f32,
                            fade1: f32,
                            has_prev: bool| {
        let pad = r0.max(r1) + 1.5;
        let x0 = (ax.min(bx) - pad).floor().max(0.0) as i32;
        let y0 = (ay.min(by) - pad).floor().max(0.0) as i32;
        let x1 = (ax.max(bx) + pad).ceil().min((w - 1) as f32) as i32;
        let y1 = (ay.max(by) + pad).ceil().min((h - 1) as f32) as i32;
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;

        for py in y0..=y1 {
            let fy = py as f32 + 0.5;
            for px in x0..=x1 {
                let fx = px as f32 + 0.5;
                let t = if len2 > 1e-6 {
                    (((fx - ax) * abx + (fy - ay) * aby) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = fx - (ax + abx * t);
                let dy = fy - (ay + aby * t);
                let dist = (dx * dx + dy * dy).sqrt();
                let r_t = r0 + (r1 - r0) * t;
                let fade_t = fade0 + (fade1 - fade0) * t;
                let mut cov = (r_t - dist + 0.5).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                if !max_blend && has_prev && fade_t < 0.99 {
                    let subpixel_strength = 1.0 - smoothstep(0.65, 0.99, fade_t);
                    let dax = fx - ax;
                    let day = fy - ay;
                    let prev_cap = (r0 - (dax * dax + day * day).sqrt() + 0.5).clamp(0.0, 1.0);
                    cov = (cov - prev_cap * subpixel_strength).max(0.0);
                    if cov <= 0.0 {
                        continue;
                    }
                }
                let a = (cov * fade_t * alpha).clamp(0.0, 1.0);
                let idx = (py as usize * width as usize + px as usize) * 4;
                if max_blend {
                    let pr = (color[0] as f32 * a).round() as u8;
                    let pg = (color[1] as f32 * a).round() as u8;
                    let pb = (color[2] as f32 * a).round() as u8;
                    let pa = (a * 255.0).round() as u8;
                    buf[idx] = buf[idx].max(pr);
                    buf[idx + 1] = buf[idx + 1].max(pg);
                    buf[idx + 2] = buf[idx + 2].max(pb);
                    buf[idx + 3] = buf[idx + 3].max(pa);
                } else {
                    let inv = 1.0 - a;
                    buf[idx] = (color[0] as f32 * a + buf[idx] as f32 * inv) as u8;
                    buf[idx + 1] = (color[1] as f32 * a + buf[idx + 1] as f32 * inv) as u8;
                    buf[idx + 2] = (color[2] as f32 * a + buf[idx + 2] as f32 * inv) as u8;
                }
            }
        }
    };

    if stroke.points.len() == 1 {
        let (x, y) = world_to_px(stroke.points[0].pos);
        let (r, fade) = point_rf(stroke.points[0].pressure);
        draw_capsule(x, y, r, fade, x, y, r, fade, false);
        return;
    }

    // Decimate tiny sub-pixel steps in thumbnail space so 50k+ stroke maps render in milliseconds.
    let (mut prev_x, mut prev_y) = world_to_px(stroke.points[0].pos);
    let (mut prev_r, mut prev_fade) = point_rf(stroke.points[0].pressure);
    let mut has_prev = false;
    let last_idx = stroke.points.len() - 1;
    for (i, pt) in stroke.points.iter().enumerate().skip(1) {
        let (x, y) = world_to_px(pt.pos);
        let dx = x - prev_x;
        let dy = y - prev_y;
        if i == last_idx || dx * dx + dy * dy >= 0.64 {
            let (r, fade) = point_rf(pt.pressure);
            draw_capsule(prev_x, prev_y, prev_r, prev_fade, x, y, r, fade, has_prev);
            prev_x = x;
            prev_y = y;
            prev_r = r;
            prev_fade = fade;
            has_prev = true;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Background Auto-Save Worker (non-blocking, atomic, bounded latest-wins)
// ─────────────────────────────────────────────────────────────────────────────

struct AutoSaveQueue {
    /// Latest-wins pending snapshot per canvas path (prevents unbounded snapshot pileup).
    pending: BTreeMap<PathBuf, (EtchSnapshot, u64)>,
    in_flight: bool,
    shutdown: bool,
}

#[derive(Debug, Clone)]
pub struct SaveOutcome {
    pub path: PathBuf,
    #[allow(dead_code)]
    pub revision: u64,
    pub result: Result<(), String>,
}

pub struct AutoSaveWorker {
    queue: Arc<(Mutex<AutoSaveQueue>, Condvar)>,
    rx: Receiver<SaveOutcome>,
    handle: Option<JoinHandle<()>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ThumbCacheKey {
    doc_instance_id: u64,
    doc_revision: u64,
    canvas_bg: CanvasBg,
    grid_enabled: bool,
}

impl AutoSaveWorker {
    /// Notifies the event loop after publishing each success or failure, so it can sleep between saves.
    pub fn spawn(on_result: impl Fn() + Send + 'static) -> Self {
        let queue = Arc::new((
            Mutex::new(AutoSaveQueue {
                pending: BTreeMap::new(),
                in_flight: false,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_queue = Arc::clone(&queue);
        let (out_tx, rx) = mpsc::channel::<SaveOutcome>();

        let handle = thread::Builder::new()
            .name("etch-autosave".to_owned())
            .spawn(move || {
                // Cache the rendered 640x400 thumbnail PNG per canvas path so camera-only or
                // repeated saves at the same visual revision skip CPU rasterization.
                let mut thumb_cache: HashMap<PathBuf, (ThumbCacheKey, Vec<u8>)> = HashMap::new();

                loop {
                    let job = {
                        let (lock, cvar) = &*worker_queue;
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some((path, (snapshot, revision))) = q.pending.pop_first() {
                                q.in_flight = true;
                                break Some((path, snapshot, revision));
                            }
                            if q.shutdown {
                                break None;
                            }
                            q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };

                    let Some((path, snapshot, revision)) = job else {
                        break;
                    };

                    let key = ThumbCacheKey {
                        doc_instance_id: snapshot.doc_instance_id,
                        doc_revision: snapshot.doc_revision,
                        canvas_bg: snapshot.meta.canvas_bg,
                        grid_enabled: snapshot.meta.grid_enabled,
                    };
                    let cached_thumb = thumb_cache
                        .get(&path)
                        .and_then(|(k, bytes)| (*k == key).then_some(bytes.as_slice()));

                    let result = if let Some(thumb) = cached_thumb {
                        save_etch_atomic_with_thumb(&path, &snapshot, EtchLimits::DEFAULT, Some(thumb))
                    } else {
                        match render_thumbnail_png(&snapshot, THUMB_WIDTH, THUMB_HEIGHT) {
                            Ok(fresh_thumb) => {
                                let res = save_etch_atomic_with_thumb(
                                    &path,
                                    &snapshot,
                                    EtchLimits::DEFAULT,
                                    Some(&fresh_thumb),
                                );
                                if res.is_ok() {
                                    if thumb_cache.len() >= 16 && !thumb_cache.contains_key(&path) {
                                        thumb_cache.clear();
                                    }
                                    thumb_cache.insert(path.clone(), (key, fresh_thumb));
                                }
                                res
                            }
                            Err(err) => Err(err),
                        }
                    };

                    let _ = out_tx.send(SaveOutcome {
                        path,
                        revision,
                        result,
                    });
                    on_result();

                    let (lock, cvar) = &*worker_queue;
                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                    q.in_flight = false;
                    cvar.notify_all();
                }
            })
            .expect("failed to spawn etch autosave thread");

        Self {
            queue,
            rx,
            handle: Some(handle),
        }
    }

    pub fn enqueue(&self, path: PathBuf, snapshot: EtchSnapshot, revision: u64) {
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.pending.insert(path, (snapshot, revision));
        cvar.notify_all();
    }

    /// Blocks until all previously enqueued saves have been synced to disk (used on close / switch).
    pub fn flush_blocking(&self) {
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !q.pending.is_empty() || q.in_flight {
            q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Non-blocking poll for completed background saves.
    pub fn poll_results(&self) -> Vec<SaveOutcome> {
        let mut out = Vec::new();
        while let Ok(r) = self.rx.try_recv() {
            out.push(r);
        }
        out
    }
}

impl Drop for AutoSaveWorker {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Local Folder Library Management
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct FolderEntry {
    pub name: String,
    pub path: PathBuf,
    pub canvas_count: usize,
    /// Embedded thumbnail PNG of the most recently updated canvas in this folder (if any).
    pub preview_thumb_png: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortMode {
    UpdatedDesc,
    UpdatedAsc,
    NameAsc,
    NameDesc,
}

impl SortMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::UpdatedDesc => "Date Updated (Newest)",
            Self::UpdatedAsc => "Date Updated (Oldest)",
            Self::NameAsc => "Name (A-Z)",
            Self::NameDesc => "Name (Z-A)",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::UpdatedDesc => Self::UpdatedAsc,
            Self::UpdatedAsc => Self::NameAsc,
            Self::NameAsc => Self::NameDesc,
            Self::NameDesc => Self::UpdatedDesc,
        }
    }
}

/// Ensures the library root and at least one folder exist on disk.
pub fn ensure_library_root(root: &Path) -> Result<(), String> {
    fs::create_dir_all(root).map_err(|e| format!("Failed to create library folder: {e}"))
}

/// Sorts canvas summaries in place by `sort`.
pub fn sort_canvases(items: &mut [EtchSummary], sort: SortMode) {
    match sort {
        SortMode::UpdatedDesc => items.sort_by(|a, b| {
            b.meta
                .modified_secs
                .cmp(&a.meta.modified_secs)
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        }),
        SortMode::UpdatedAsc => items.sort_by(|a, b| {
            a.meta
                .modified_secs
                .cmp(&b.meta.modified_secs)
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        }),
        SortMode::NameAsc => {
            items.sort_by_key(|a| a.name.to_lowercase());
        }
        SortMode::NameDesc => {
            items.sort_by_key(|a| std::cmp::Reverse(a.name.to_lowercase()));
        }
    }
}

/// Lists all real folders inside `root` (skipping hidden folders and `Exports`).
pub fn list_folders(root: &Path) -> Vec<FolderEntry> {
    let (folders, _, _) = list_folders_with_selected(root, None, SortMode::UpdatedDesc);
    folders
}

/// Scans all folders inside `root` once and returns `(folders, resolved_selected_folder, canvases)`
/// without scanning the selected folder a second time.
pub fn list_folders_with_selected(
    root: &Path,
    selected_folder: Option<&Path>,
    sort: SortMode,
) -> (Vec<FolderEntry>, Option<PathBuf>, Vec<EtchSummary>) {
    let _ = ensure_library_root(root);
    let mut folder_paths: Vec<(String, PathBuf)> = Vec::new();
    let Ok(entries) = fs::read_dir(root) else {
        return (Vec::new(), None, Vec::new());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name.eq_ignore_ascii_case("Exports") {
            continue;
        }
        folder_paths.push((name.to_owned(), path));
    }
    folder_paths.sort_by_key(|a| a.0.to_lowercase());

    let resolved_selected = selected_folder
        .filter(|sel| folder_paths.iter().any(|(_, p)| p.as_path() == *sel))
        .map(Path::to_path_buf)
        .or_else(|| folder_paths.first().map(|(_, p)| p.clone()));

    let mut folders = Vec::with_capacity(folder_paths.len());
    let mut selected_canvases = Vec::new();
    for (name, path) in folder_paths {
        let is_selected = resolved_selected
            .as_deref()
            .is_some_and(|sel| sel == path.as_path());
        let mut canvases = list_canvases(&path, SortMode::UpdatedDesc);
        let canvas_count = canvases.len();
        let preview_thumb_png = if is_selected {
            canvases
                .first()
                .filter(|c| !c.thumb_png.is_empty())
                .map(|c| c.thumb_png.clone())
        } else {
            canvases
                .first_mut()
                .filter(|c| !c.thumb_png.is_empty())
                .map(|c| std::mem::take(&mut c.thumb_png))
        };
        if is_selected {
            if sort != SortMode::UpdatedDesc {
                sort_canvases(&mut canvases, sort);
            }
            selected_canvases = canvases;
        }
        folders.push(FolderEntry {
            name,
            path,
            canvas_count,
            preview_thumb_png,
        });
    }
    (folders, resolved_selected, selected_canvases)
}

/// Lists all `.etch` files inside `folder`, sorted by `sort`.
pub fn list_canvases(folder: &Path, sort: SortMode) -> Vec<EtchSummary> {
    let mut items = Vec::new();
    let Ok(entries) = fs::read_dir(folder) else {
        return items;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_etch = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("etch"));
        if !is_etch {
            continue;
        }
        if let Ok(summary) = read_etch_summary(&path) {
            items.push(summary);
        }
    }

    sort_canvases(&mut items, sort);
    items
}

fn validate_visible_folder_name(name: &str) -> Result<(), String> {
    if name.starts_with('.') {
        return Err("Folder names cannot start with '.'".to_owned());
    }
    if name.eq_ignore_ascii_case("Exports") {
        return Err("\"Exports\" is reserved for exported PNGs".to_owned());
    }
    Ok(())
}

pub fn create_folder(root: &Path, raw_name: &str) -> Result<PathBuf, String> {
    ensure_library_root(root)?;
    let name = sanitize_name(raw_name);
    validate_visible_folder_name(&name)?;
    let path = root.join(&name);
    if path.exists() {
        return Err(format!("Folder \"{name}\" already exists"));
    }
    fs::create_dir_all(&path).map_err(|e| format!("Failed to create folder: {e}"))?;
    Ok(path)
}

pub fn rename_folder(old_path: &Path, new_raw_name: &str) -> Result<PathBuf, String> {
    let name = sanitize_name(new_raw_name);
    validate_visible_folder_name(&name)?;
    let new_path = old_path.with_file_name(&name);
    if new_path == old_path {
        return Ok(new_path);
    }
    if new_path.exists() {
        return Err(format!("Folder \"{name}\" already exists"));
    }
    fs::rename(old_path, &new_path).map_err(|e| format!("Failed to rename folder: {e}"))?;
    transfer_recovered_markers_under_folder(old_path, &new_path);
    Ok(new_path)
}

pub fn delete_folder(path: &Path) -> Result<(), String> {
    fs::remove_dir_all(path).map_err(|e| format!("Failed to delete folder: {e}"))?;
    clear_recovered_markers_under_folder(path);
    Ok(())
}

/// Allocates a unique `.etch` file path inside `folder` (e.g. `Untitled.etch`, `Untitled 2.etch`).
pub fn unique_canvas_path(folder: &Path, base_name: &str) -> PathBuf {
    let base = sanitize_name(base_name);
    let first = folder.join(format!("{base}.etch"));
    if !first.exists() {
        return first;
    }
    for n in 2..10_000 {
        let candidate = folder.join(format!("{base} {n}.etch"));
        if !candidate.exists() {
            return candidate;
        }
    }
    folder.join(format!("{base} {}.etch", unix_now_secs()))
}

pub fn create_new_canvas(folder: &Path, base_name: &str, bg: CanvasBg) -> Result<PathBuf, String> {
    fs::create_dir_all(folder).map_err(|e| format!("Failed to create folder: {e}"))?;
    let path = unique_canvas_path(folder, base_name);
    let mut meta = EtchMetadata::default();
    meta.canvas_bg = bg;
    let snap = EtchSnapshot {
        strokes: Vec::new(),
        images: Vec::new(),
        element_groups: BTreeMap::new(),
        meta,
        doc_instance_id: 0,
        doc_revision: 0,
    };
    save_etch_atomic(&path, &snap)?;
    Ok(path)
}

pub fn rename_canvas(old_path: &Path, new_raw_name: &str) -> Result<PathBuf, String> {
    let name = sanitize_name(new_raw_name);
    let new_path = old_path.with_file_name(format!("{name}.etch"));
    if new_path == old_path {
        return Ok(new_path);
    }
    if new_path.exists() {
        return Err(format!("Canvas \"{name}\" already exists"));
    }
    rename_with_retry(old_path, &new_path).map_err(|e| format!("Failed to rename canvas: {e}"))?;
    let old_bak = backup_path_for(old_path);
    if old_bak.is_file() {
        let _ = rename_with_retry(&old_bak, &backup_path_for(&new_path));
    }
    transfer_recovered_marker(old_path, &new_path);
    Ok(new_path)
}

pub fn duplicate_canvas(path: &Path) -> Result<PathBuf, String> {
    let folder = path
        .parent()
        .ok_or_else(|| "Invalid canvas path".to_owned())?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled");
    let dest = unique_canvas_path(folder, &format!("{stem} Copy"));
    fs::copy(path, &dest).map_err(|e| format!("Failed to duplicate canvas: {e}"))?;
    Ok(dest)
}

pub fn move_canvas(path: &Path, dest_folder: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(dest_folder).map_err(|e| format!("Failed to access folder: {e}"))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled");
    let dest = unique_canvas_path(dest_folder, stem);
    rename_with_retry(path, &dest).map_err(|e| format!("Failed to move canvas: {e}"))?;
    let old_bak = backup_path_for(path);
    if old_bak.is_file() {
        let _ = rename_with_retry(&old_bak, &backup_path_for(&dest));
    }
    transfer_recovered_marker(path, &dest);
    Ok(dest)
}

pub fn delete_canvas(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("Failed to delete canvas: {e}")),
    }
    let bak = backup_path_for(path);
    if bak.exists() {
        let _ = fs::remove_file(bak);
    }
    clear_recovered_marker(path);
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Lightweight Last-Session State (`<library>/.etch_state`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Default, Clone)]
pub struct LibraryState {
    pub last_canvas: Option<PathBuf>,
    pub last_folder: Option<PathBuf>,
}

pub fn load_library_state(root: &Path) -> LibraryState {
    let path = root.join(".etch_state");
    let Ok(text) = fs::read_to_string(path) else {
        return LibraryState::default();
    };
    let mut state = LibraryState::default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("last_canvas=")
            && !rest.is_empty()
        {
            let p = root.join(rest);
            if p.exists() {
                state.last_canvas = Some(p);
            }
        } else if let Some(rest) = line.strip_prefix("last_folder=")
            && !rest.is_empty()
        {
            let p = root.join(rest);
            if p.is_dir() {
                state.last_folder = Some(p);
            }
        }
    }
    state
}

pub fn save_library_state(root: &Path, state: &LibraryState) {
    let _ = ensure_library_root(root);
    let rel = |p: &Option<PathBuf>| -> String {
        p.as_ref()
            .and_then(|path| path.strip_prefix(root).ok())
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default()
    };
    let content = format!(
        "last_canvas={}\nlast_folder={}\n",
        rel(&state.last_canvas),
        rel(&state.last_folder),
    );
    let tmp = root.join(".etch_state.tmp");
    if fs::write(&tmp, content).is_ok() {
        let _ = fs::rename(&tmp, root.join(".etch_state"));
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MaxFps {
    #[default]
    MatchDisplay,
    Fps120,
    Fps100,
    Fps60,
}

impl MaxFps {
    pub const OPTIONS: [Self; 4] = [Self::MatchDisplay, Self::Fps120, Self::Fps100, Self::Fps60];

    pub fn fps(self) -> Option<u32> {
        match self {
            Self::MatchDisplay => None,
            Self::Fps120 => Some(120),
            Self::Fps100 => Some(100),
            Self::Fps60 => Some(60),
        }
    }
}

const MAX_FPS_FILE: &str = ".etch_max_fps";
const LASSO_PREFS_FILE: &str = ".etch_lasso_prefs";
const TOUCHSCREEN_PAD_FILE: &str = ".etch_touchscreen_pad";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LassoPrefs {
    pub single_hit_mode: crate::selection::LassoHitMode,
    pub multi_hit_mode: crate::selection::LassoHitMode,
}

impl Default for LassoPrefs {
    fn default() -> Self {
        Self {
            single_hit_mode: crate::selection::LassoHitMode::Partial,
            multi_hit_mode: crate::selection::LassoHitMode::Full,
        }
    }
}

pub fn load_lasso_prefs(root: &Path) -> LassoPrefs {
    let mut prefs = LassoPrefs::default();
    let Ok(text) = fs::read_to_string(root.join(LASSO_PREFS_FILE)) else {
        return prefs;
    };
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let mode = match v.trim() {
            "full" => Some(crate::selection::LassoHitMode::Full),
            "partial" => Some(crate::selection::LassoHitMode::Partial),
            _ => None,
        };
        if let Some(m) = mode {
            match k.trim() {
                "single" => prefs.single_hit_mode = m,
                "multi" => prefs.multi_hit_mode = m,
                _ => {}
            }
        }
    }
    prefs
}

pub fn save_lasso_prefs(root: &Path, prefs: LassoPrefs) -> std::io::Result<()> {
    fs::create_dir_all(root)?;
    let tmp = root.join(format!("{LASSO_PREFS_FILE}.{}.tmp", std::process::id()));
    let fmt_mode = |m| match m {
        crate::selection::LassoHitMode::Partial => "partial",
        crate::selection::LassoHitMode::Full => "full",
    };
    let value = format!(
        "single={}\nmulti={}\n",
        fmt_mode(prefs.single_hit_mode),
        fmt_mode(prefs.multi_hit_mode),
    );
    fs::write(&tmp, value)?;
    let result = fs::rename(&tmp, root.join(LASSO_PREFS_FILE));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub fn load_max_fps(root: &Path) -> MaxFps {
    let Ok(text) = fs::read_to_string(root.join(MAX_FPS_FILE)) else {
        return MaxFps::default();
    };
    let fps = text.trim().parse::<u32>().ok();
    MaxFps::OPTIONS
        .into_iter()
        .find(|limit| limit.fps() == fps)
        .unwrap_or_default()
}

pub fn save_max_fps(root: &Path, limit: MaxFps) -> std::io::Result<()> {
    fs::create_dir_all(root)?;
    let tmp = root.join(format!("{MAX_FPS_FILE}.{}.tmp", std::process::id()));
    let value = limit
        .fps()
        .map_or_else(|| "display".to_owned(), |fps| fps.to_string());
    fs::write(&tmp, value)?;
    let result = fs::rename(&tmp, root.join(MAX_FPS_FILE));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub fn load_touchscreen_pad(root: &Path) -> bool {
    let Ok(text) = fs::read_to_string(root.join(TOUCHSCREEN_PAD_FILE)) else {
        return false;
    };
    matches!(text.trim(), "1" | "true" | "on")
}

pub fn save_touchscreen_pad(root: &Path, enabled: bool) -> std::io::Result<()> {
    fs::create_dir_all(root)?;
    let tmp = root.join(format!("{TOUCHSCREEN_PAD_FILE}.{}.tmp", std::process::id()));
    fs::write(&tmp, if enabled { "1" } else { "0" })?;
    let result = fs::rename(&tmp, root.join(TOUCHSCREEN_PAD_FILE));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Formats a Unix timestamp as a concise human-readable date (e.g. `21 Nov 2026`).
pub fn format_unix_date(secs: u64) -> String {
    if secs == 0 {
        return "—".to_owned();
    }
    // Civil date from Unix days (Howard Hinnant's algorithm, zero external crate needed).
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mon = MONTHS[(m as usize).saturating_sub(1).min(11)];
    format!("{d} {mon} {year}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::images::generate_demo_textbook_card;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "etch_m5_test_{tag}_{}_{}",
            std::process::id(),
            unix_now_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn max_fps_persists_each_choice_and_defaults_for_missing_or_invalid_files() {
        let dir = temp_dir("max_fps");
        assert_eq!(load_max_fps(&dir), MaxFps::MatchDisplay);
        for limit in [
            MaxFps::Fps60,
            MaxFps::Fps100,
            MaxFps::Fps120,
            MaxFps::MatchDisplay,
        ] {
            save_max_fps(&dir, limit).unwrap();
            assert_eq!(load_max_fps(&dir), limit);
        }
        fs::write(dir.join(MAX_FPS_FILE), "165").unwrap();
        assert_eq!(load_max_fps(&dir), MaxFps::MatchDisplay);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lasso_prefs_default_to_partial_single_and_full_multi_and_persist() {
        use crate::selection::LassoHitMode;

        let dir = temp_dir("lasso_prefs");
        let def = load_lasso_prefs(&dir);
        assert_eq!(def.single_hit_mode, LassoHitMode::Partial);
        assert_eq!(def.multi_hit_mode, LassoHitMode::Full);

        let custom = LassoPrefs {
            single_hit_mode: LassoHitMode::Full,
            multi_hit_mode: LassoHitMode::Partial,
        };
        save_lasso_prefs(&dir, custom).unwrap();
        assert_eq!(load_lasso_prefs(&dir), custom);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn touchscreen_pad_pref_defaults_false_and_persists() {
        let dir = temp_dir("touchscreen_pad");
        assert!(!load_touchscreen_pad(&dir));
        save_touchscreen_pad(&dir, true).unwrap();
        assert!(load_touchscreen_pad(&dir));
        save_touchscreen_pad(&dir, false).unwrap();
        assert!(!load_touchscreen_pad(&dir));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn etch_binary_roundtrip_preserves_strokes_images_camera_and_bg() {
        let dir = temp_dir("roundtrip");
        let file_path = dir.join("DBMS.etch");

        let mut doc = Document::new();
        let s1 = Stroke::new(
            doc.alloc_id(),
            InkKind::Pen,
            [56, 189, 248, 255],
            2.5,
            vec![
                StrokePoint {
                    pos: DVec2::new(-123.5, 45.25),
                    pressure: 0.75,
                },
                StrokePoint {
                    pos: DVec2::new(340.125, -88.0),
                    pressure: 1.0,
                },
            ],
        );
        let s2 = Stroke::from_positions(
            doc.alloc_id(),
            InkKind::Highlighter,
            [251, 113, 133, 210],
            42.0,
            &[DVec2::new(-200.0, 0.0), DVec2::new(200.0, 0.0)],
        );
        doc.commit_add(vec![s1.clone(), s2.clone()]);

        // Two CanvasImages sharing one Arc<ImageData> to test asset deduplication.
        let card = Arc::new(generate_demo_textbook_card(120, 80));
        let i1 = CanvasImage::from_size(
            doc.alloc_id(),
            card.clone(),
            DVec2::new(100.0, 200.0),
            DVec2::new(120.0, 80.0),
        );
        let i2 = CanvasImage::new(
            doc.alloc_id(),
            card,
            DVec2::new(-150.0, -50.0),
            DVec2::new(50.0, 20.0),
            DVec2::new(-15.0, 40.0),
        );
        doc.commit_add_images(vec![i1.clone(), i2.clone()]);

        let mut cam = Camera::new(1440, 900);
        cam.center = DVec2::new(420.5, -915.25);
        cam.zoom = 0.37;

        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::AhmniSlate, false, 1_795_000_000);
        save_etch_atomic(&file_path, &snap).unwrap();

        // 1. Fast summary read (gallery path)
        let summary = read_etch_summary(&file_path).unwrap();
        assert_eq!(summary.name, "DBMS");
        assert_eq!(summary.meta.canvas_bg, CanvasBg::AhmniSlate);
        assert!(!summary.meta.grid_enabled);
        assert_eq!(summary.meta.stroke_count, 2);
        assert_eq!(summary.meta.image_count, 2);
        assert!(!summary.thumb_png.is_empty());
        let (tw, th, _) = decode_png_to_rgba(&summary.thumb_png).unwrap();
        assert_eq!((tw, th), (THUMB_WIDTH, THUMB_HEIGHT));

        // 2. Full load
        let loaded = load_etch(&file_path).unwrap();
        assert_eq!(loaded.meta.camera_center, DVec2::new(420.5, -915.25));
        assert!((loaded.meta.camera_zoom - 0.37).abs() < 1e-12);
        assert_eq!(loaded.meta.canvas_bg, CanvasBg::AhmniSlate);
        assert!(!loaded.meta.grid_enabled);
        assert_eq!(loaded.doc.len(), 2);
        assert_eq!(loaded.doc.image_count(), 2);

        let ls1 = loaded.doc.stroke(s1.id).unwrap();
        assert_eq!(ls1.color, s1.color);
        assert_eq!(ls1.points, s1.points);

        let li1 = loaded.doc.image(i1.id).unwrap();
        let li2 = loaded.doc.image(i2.id).unwrap();
        assert_eq!(li1.data.asset_id, li2.data.asset_id, "shared asset should stay deduplicated");
        assert_eq!(li2.half_u, i2.half_u);
        assert_eq!(li2.half_v, i2.half_v);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_autosave_worker_flushes_cleanly() {
        let dir = temp_dir("autosave");
        let path = dir.join("Auto.etch");

        let mut doc = Document::new();
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id,
            InkKind::Pen,
            [255, 255, 255, 255],
            2.0,
            &[DVec2::ZERO, DVec2::new(50.0, 50.0)],
        )]);
        let cam = Camera::new(1280, 720);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::Charcoal, true, 0);

        let (wake_tx, wake_rx) = mpsc::channel();
        let worker = AutoSaveWorker::spawn(move || {
            let _ = wake_tx.send(());
        });
        worker.enqueue(path.clone(), snap, 1);
        worker.flush_blocking();
        wake_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        let outcomes = worker.poll_results();
        assert_eq!(outcomes.len(), 1);
        assert!(outcomes[0].result.is_ok());

        let loaded = load_etch(&path).unwrap();
        assert_eq!(loaded.doc.len(), 1);
        assert_eq!(loaded.meta.canvas_bg, CanvasBg::Charcoal);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_autosave_failure_wakes_the_event_loop() {
        let dir = temp_dir("autosave_wakeup_failure");
        let blocker = dir.join("not_a_directory");
        fs::write(&blocker, b"block canvas creation").unwrap();
        let path = blocker.join("Auto.etch");
        let snap = EtchSnapshot::capture(
            &Document::new(),
            &Camera::new(1280, 720),
            CanvasBg::Charcoal,
            true,
            0,
        );
        let (wake_tx, wake_rx) = mpsc::channel();
        let worker = AutoSaveWorker::spawn(move || {
            let _ = wake_tx.send(());
        });
        worker.enqueue(path, snap, 1);
        wake_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        let outcomes = worker.poll_results();
        assert_eq!(outcomes.len(), 1);
        assert!(outcomes[0].result.is_err());
        drop(worker);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn folder_and_canvas_crud_operations() {
        let root = temp_dir("crud");
        let f1 = create_folder(&root, "Gate CSE").unwrap();
        let f2 = create_folder(&root, "nptel").unwrap();
        assert_eq!(list_folders(&root).len(), 2);

        let c1 = create_new_canvas(&f1, "DBMS", CanvasBg::PitchBlack).unwrap();
        let c1_dup = duplicate_canvas(&c1).unwrap();
        assert_eq!(list_canvases(&f1, SortMode::NameAsc).len(), 2);

        let c1_renamed = rename_canvas(&c1_dup, "OS Notes").unwrap();
        assert!(c1_renamed.exists());

        let moved = move_canvas(&c1_renamed, &f2).unwrap();
        assert!(moved.starts_with(&f2));
        assert_eq!(list_canvases(&f1, SortMode::UpdatedDesc).len(), 1);
        assert_eq!(list_canvases(&f2, SortMode::UpdatedDesc).len(), 1);

        delete_canvas(&moved).unwrap();
        assert_eq!(list_canvases(&f2, SortMode::UpdatedDesc).len(), 0);

        let f2_renamed = rename_folder(&f2, "NPTEL Lectures").unwrap();
        assert!(f2_renamed.is_dir());
        delete_folder(&f2_renamed).unwrap();
        assert_eq!(list_folders(&root).len(), 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn date_formatter_handles_known_timestamp() {
        // 2026-11-21 00:00:00 UTC = 1795219200? Let's test 2026-01-01 = 1767225600
        assert_eq!(format_unix_date(1_767_225_600), "1 Jan 2026");
    }

    #[test]
    fn v1_etch_backward_compatibility_loads_cleanly() {
        let dir = temp_dir("v1_compat");
        let path = dir.join("legacy_v1.etch");

        let mut doc = Document::new();
        let sid = doc.alloc_id();
        let s = Stroke::from_positions(
            sid,
            InkKind::Pen,
            [200, 220, 255, 255],
            3.0,
            &[DVec2::ZERO, DVec2::new(100.0, 50.0)],
        );
        doc.commit_add(vec![s.clone()]);

        let card = Arc::new(crate::images::generate_demo_textbook_card(64, 48));
        let iid = doc.alloc_id();
        let img = CanvasImage::from_size(iid, card, DVec2::new(50.0, 25.0), DVec2::new(64.0, 48.0));
        doc.commit_add_images(vec![img]);

        let cam = Camera::new(1280, 720);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 1_795_000_000);
        let meta_bytes = encode_meta(&snap.meta);
        let thumb_png = render_thumbnail_png(&snap, THUMB_WIDTH, THUMB_HEIGHT).unwrap();
        let payload_v1 = encode_payload_v1(&snap).unwrap();

        let mut file = fs::File::create(&path).unwrap();
        file.write_all(ETCH_MAGIC).unwrap();
        write_u32(&mut file, ETCH_VERSION_V1).unwrap();
        file.write_all(&[CODEC_ZLIB, 0, 0, 0]).unwrap();
        write_u32(&mut file, meta_bytes.len() as u32).unwrap();
        file.write_all(&meta_bytes).unwrap();
        write_u32(&mut file, thumb_png.len() as u32).unwrap();
        file.write_all(&thumb_png).unwrap();
        write_u64(&mut file, payload_v1.len() as u64).unwrap();
        file.write_all(&payload_v1).unwrap();
        drop(file);

        let loaded = load_etch(&path).unwrap();
        assert_eq!(loaded.doc.len(), 1);
        assert_eq!(loaded.doc.image_count(), 1);
        assert_eq!(loaded.doc.stroke(sid).unwrap().points, s.points);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_stress_roundtrip_with_multiple_distinct_images() {
        let dir = temp_dir("v2_stress");
        let path = dir.join("stress_v2.etch");

        let mut doc = Document::new();
        doc.generate_stress(DVec2::ZERO, 2_000);
        doc.generate_stress_images(DVec2::ZERO, 8, 4_000.0);

        let cam = Camera::new(1440, 900);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::Charcoal, true, 0);
        save_etch_atomic(&path, &snap).unwrap();

        let loaded = load_etch(&path).unwrap();
        assert_eq!(loaded.doc.len(), 2_000);
        assert_eq!(loaded.doc.image_count(), 8);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rolling_backup_recovers_if_primary_file_is_corrupted() {
        let dir = temp_dir("bak_recovery");
        let path = dir.join("GATE_DBMS.etch");
        let cam = Camera::new(1440, 900);

        // Save #1 (3 strokes)
        let mut doc = Document::new();
        for i in 0..3 {
            let id = doc.alloc_id();
            doc.commit_add(vec![Stroke::from_positions(
                id,
                InkKind::Pen,
                [255; 4],
                2.0,
                &[DVec2::new(i as f64 * 10.0, 0.0), DVec2::new(i as f64 * 10.0, 50.0)],
            )]);
        }
        save_etch_atomic(&path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
            .unwrap();

        // Save #2 (4 strokes) -> previous save is preserved in `.GATE_DBMS.etch.bak`
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(99.0, 0.0), DVec2::new(99.0, 50.0)],
        )]);
        save_etch_atomic(&path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
            .unwrap();
        assert!(backup_path_for(&path).is_file());

        // Simulate catastrophic external corruption of the primary file
        fs::write(&path, b"CORRUPTED_GARBAGE").unwrap();

        // Both Gallery summary and full load seamlessly recover from `.bak`!
        let summary = read_etch_summary(&path).unwrap();
        assert_eq!(summary.name, "GATE_DBMS");
        let recovered = load_etch(&path).unwrap();
        assert_eq!(recovered.doc.len(), 3);

        // `.bak` file must never appear as a duplicate canvas in Gallery listings
        let listed = list_canvases(&dir, SortMode::NameAsc);
        assert_eq!(listed.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_header_and_excessive_lengths_fail_gracefully_without_oom() {
        let dir = temp_dir("bounds_check");

        // 1. Excessive meta_len (u32::MAX) in header -> returns Err immediately (no OOM)
        let bad_meta = dir.join("bad_meta.etch");
        {
            let mut f = fs::File::create(&bad_meta).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_ZLIB, 0, 0, 0]).unwrap();
            write_u32(&mut f, u32::MAX).unwrap();
        }
        assert!(read_etch_summary(&bad_meta).is_err());
        assert!(load_etch(&bad_meta).is_err());

        // 2. Truncated thumb_len exceeding remaining file bytes -> returns Err
        let bad_thumb = dir.join("bad_thumb.etch");
        {
            let meta = encode_meta(&EtchMetadata::default());
            let mut f = fs::File::create(&bad_thumb).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_RAW, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta.len() as u32).unwrap();
            f.write_all(&meta).unwrap();
            write_u32(&mut f, 100_000).unwrap(); // only 4 bytes left
            f.write_all(&[1, 2, 3, 4]).unwrap();
        }
        assert!(read_etch_summary(&bad_thumb).is_err());
        assert!(load_etch(&bad_thumb).is_err());

        // 3. v2 excessive asset_count -> returns Err
        let bad_assets = dir.join("bad_assets.etch");
        {
            let meta = encode_meta(&EtchMetadata::default());
            let mut f = fs::File::create(&bad_assets).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_RAW, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta.len() as u32).unwrap();
            f.write_all(&meta).unwrap();
            write_u32(&mut f, 0).unwrap(); // empty thumb
            write_u32(&mut f, u32::MAX).unwrap(); // absurd asset_count
        }
        assert!(load_etch(&bad_assets).is_err());

        // 4. v2 excessive stroke point count -> returns Err
        let bad_pts = dir.join("bad_pts.etch");
        {
            let meta = encode_meta(&EtchMetadata::default());
            let mut payload = Vec::new();
            write_u32(&mut payload, 0).unwrap(); // 0 images
            write_u32(&mut payload, 1).unwrap(); // 1 stroke
            write_u64(&mut payload, 1).unwrap(); // id
            payload.push(0); // Pen
            payload.extend_from_slice(&[255, 255, 255, 255]); // color
            write_f64(&mut payload, 2.0).unwrap(); // width
            write_u32(&mut payload, u32::MAX).unwrap(); // absurd point count

            let mut f = fs::File::create(&bad_pts).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_RAW, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta.len() as u32).unwrap();
            f.write_all(&meta).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u32(&mut f, 0).unwrap(); // 0 assets
            write_u64(&mut f, payload.len() as u64).unwrap();
            f.write_all(&payload).unwrap();
        }
        assert!(load_etch(&bad_pts).is_err());

        // 5. v1 truncated payload_len -> returns Err
        let bad_v1 = dir.join("bad_v1.etch");
        {
            let meta = encode_meta(&EtchMetadata::default());
            let mut f = fs::File::create(&bad_v1).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION_V1).unwrap();
            f.write_all(&[CODEC_ZLIB, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta.len() as u32).unwrap();
            f.write_all(&meta).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u64(&mut f, 999_999_999).unwrap();
        }
        assert!(load_etch(&bad_v1).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_nan_geometry_camera_and_duplicate_ids_are_rejected() {
        let dir = temp_dir("nan_dup_validation");

        // 1. Non-finite camera metadata rejected
        let bad_cam = dir.join("bad_cam.etch");
        {
            let meta = EtchMetadata {
                camera_center: DVec2::new(f64::NAN, 0.0),
                ..Default::default()
            };
            let meta_bytes = encode_meta(&meta);
            let mut f = fs::File::create(&bad_cam).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_RAW, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta_bytes.len() as u32).unwrap();
            f.write_all(&meta_bytes).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u64(&mut f, 8).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u32(&mut f, 0).unwrap();
        }
        assert!(load_etch(&bad_cam).is_err());

        // 2. Non-finite stroke point rejected
        let bad_geo = dir.join("bad_geo.etch");
        {
            let meta = encode_meta(&EtchMetadata::default());
            let mut payload = Vec::new();
            write_u32(&mut payload, 0).unwrap(); // 0 images
            write_u32(&mut payload, 1).unwrap(); // 1 stroke
            write_u64(&mut payload, 1).unwrap();
            payload.push(0);
            payload.extend_from_slice(&[255; 4]);
            write_f64(&mut payload, 2.0).unwrap();
            write_u32(&mut payload, 1).unwrap();
            write_f64(&mut payload, f64::INFINITY).unwrap();
            write_f64(&mut payload, 0.0).unwrap();
            write_f32(&mut payload, 1.0).unwrap();

            let mut f = fs::File::create(&bad_geo).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_RAW, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta.len() as u32).unwrap();
            f.write_all(&meta).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u64(&mut f, payload.len() as u64).unwrap();
            f.write_all(&payload).unwrap();
        }
        assert!(load_etch(&bad_geo).is_err());

        // 3. Duplicate stroke IDs rejected
        let dup_ids = dir.join("dup_ids.etch");
        {
            let meta = encode_meta(&EtchMetadata::default());
            let mut payload = Vec::new();
            write_u32(&mut payload, 0).unwrap(); // 0 images
            write_u32(&mut payload, 2).unwrap(); // 2 strokes with same id=42
            for _ in 0..2 {
                write_u64(&mut payload, 42).unwrap();
                payload.push(0);
                payload.extend_from_slice(&[255; 4]);
                write_f64(&mut payload, 2.0).unwrap();
                write_u32(&mut payload, 1).unwrap();
                write_f64(&mut payload, 1.0).unwrap();
                write_f64(&mut payload, 2.0).unwrap();
                write_f32(&mut payload, 1.0).unwrap();
            }
            write_u32(&mut payload, 0).unwrap(); // 0 group entries

            let mut f = fs::File::create(&dup_ids).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_RAW, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta.len() as u32).unwrap();
            f.write_all(&meta).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u32(&mut f, 0).unwrap();
            write_u64(&mut f, payload.len() as u64).unwrap();
            f.write_all(&payload).unwrap();
        }
        assert!(load_etch(&dup_ids).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn backup_is_preserved_across_recovery_save_and_failed_delete() {
        let dir = temp_dir("bak_preserve");
        let path = dir.join("Notes.etch");
        let bak = backup_path_for(&path);
        let cam = Camera::new(1440, 900);

        // Save #1 (1 stroke) and Save #2 (2 strokes) so `.bak` has 1 stroke.
        let mut doc = Document::new();
        let id1 = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id1,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::ZERO, DVec2::new(10.0, 0.0)],
        )]);
        save_etch_atomic(&path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
            .unwrap();

        let id2 = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id2,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(20.0, 0.0), DVec2::new(30.0, 0.0)],
        )]);
        save_etch_atomic(&path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
            .unwrap();
        let bak_before = fs::read(&bak).unwrap();

        // Corrupt primary, then recover via load_etch.
        fs::write(&path, b"CORRUPT_PRIMARY").unwrap();
        let recovered = load_etch(&path).unwrap();
        assert!(recovered.recovered_from_backup);
        assert_eq!(recovered.doc.len(), 1);

        // Next save must NOT overwrite the known-good `.bak` with `CORRUPT_PRIMARY`!
        let mut recovered_doc = recovered.doc;
        let id3 = recovered_doc.alloc_id();
        recovered_doc.commit_add(vec![Stroke::from_positions(
            id3,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(40.0, 0.0), DVec2::new(50.0, 0.0)],
        )]);
        save_etch_atomic(
            &path,
            &EtchSnapshot::capture(&recovered_doc, &cam, CanvasBg::PitchBlack, true, 0),
        )
        .unwrap();

        // `.bak` must still be identical to the known-good pre-recovery backup!
        assert_eq!(fs::read(&bak).unwrap(), bak_before);
        // Primary now has the newly saved 2 strokes.
        let reloaded = load_etch(&path).unwrap();
        assert!(!reloaded.recovered_from_backup);
        assert_eq!(reloaded.doc.len(), 2);

        // delete_canvas: if primary deletion fails (simulate by pointing at a directory),
        // `.bak` must NOT be deleted.
        let dir_as_canvas = dir.join("Locked.etch");
        fs::create_dir(&dir_as_canvas).unwrap();
        let dir_bak = backup_path_for(&dir_as_canvas);
        fs::write(&dir_bak, &bak_before).unwrap();
        assert!(delete_canvas(&dir_as_canvas).is_err());
        assert!(dir_bak.is_file(), ".bak must survive when primary deletion fails");

        // Normal delete_canvas removes both primary and `.bak`.
        delete_canvas(&path).unwrap();
        assert!(!path.exists());
        assert!(!bak.exists());

        // Orphaned `.bak` with missing primary is also cleaned up cleanly.
        let orphan = dir.join("Orphan.etch");
        let orphan_bak = backup_path_for(&orphan);
        fs::write(&orphan_bak, &bak_before).unwrap();
        delete_canvas(&orphan).unwrap();
        assert!(!orphan_bak.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recovered_backup_protection_transfers_across_rename_move_and_folder_rename() {
        let dir = temp_dir("bak_transfer");
        let folder_a = dir.join("FolderA");
        let folder_b = dir.join("FolderB");
        fs::create_dir_all(&folder_a).unwrap();
        fs::create_dir_all(&folder_b).unwrap();
        let cam = Camera::new(1440, 900);

        let make_recovered = |path: &Path| -> Vec<u8> {
            let mut doc = Document::new();
            let id1 = doc.alloc_id();
            doc.commit_add(vec![Stroke::from_positions(
                id1,
                InkKind::Pen,
                [255; 4],
                2.0,
                &[DVec2::ZERO, DVec2::new(10.0, 0.0)],
            )]);
            save_etch_atomic(path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
                .unwrap();

            let id2 = doc.alloc_id();
            doc.commit_add(vec![Stroke::from_positions(
                id2,
                InkKind::Pen,
                [255; 4],
                2.0,
                &[DVec2::new(20.0, 0.0), DVec2::new(30.0, 0.0)],
            )]);
            save_etch_atomic(path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
                .unwrap();

            let bak_bytes = fs::read(backup_path_for(path)).unwrap();
            fs::write(path, b"CORRUPT_PRIMARY").unwrap();
            let recovered = load_etch(path).unwrap();
            assert!(recovered.recovered_from_backup);
            bak_bytes
        };

        let empty_snap = EtchSnapshot::capture(&Document::new(), &cam, CanvasBg::PitchBlack, true, 0);

        // 1. rename_canvas transfers protection
        let p1 = folder_a.join("One.etch");
        let bak1 = make_recovered(&p1);
        let p1_renamed = rename_canvas(&p1, "OneRenamed").unwrap();
        save_etch_atomic(&p1_renamed, &empty_snap).unwrap();
        assert_eq!(
            fs::read(backup_path_for(&p1_renamed)).unwrap(),
            bak1,
            "rename_canvas must preserve recovered .bak on first save"
        );

        // 2. move_canvas transfers protection
        let p2 = folder_a.join("Two.etch");
        let bak2 = make_recovered(&p2);
        let p2_moved = move_canvas(&p2, &folder_b).unwrap();
        save_etch_atomic(&p2_moved, &empty_snap).unwrap();
        assert_eq!(
            fs::read(backup_path_for(&p2_moved)).unwrap(),
            bak2,
            "move_canvas must preserve recovered .bak on first save"
        );

        // 3. rename_folder transfers protection for canvases inside it
        let p3 = folder_b.join("Three.etch");
        let bak3 = make_recovered(&p3);
        let folder_b_renamed = rename_folder(&folder_b, "FolderBRenamed").unwrap();
        let p3_after = folder_b_renamed.join("Three.etch");
        save_etch_atomic(&p3_after, &empty_snap).unwrap();
        assert_eq!(
            fs::read(backup_path_for(&p3_after)).unwrap(),
            bak3,
            "rename_folder must preserve recovered .bak on first save"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cumulative_decoded_image_budget_is_enforced_for_v1_and_v2() {
        // Two 16x16 RGBA images = 2 * 1024 = 2048 decoded RGBA bytes total.
        let img1 = Arc::new(ImageData::new(16, 16, vec![200u8; 16 * 16 * 4]).unwrap());
        let img2 = Arc::new(ImageData::new(16, 16, vec![100u8; 16 * 16 * 4]).unwrap());
        let png1 = img1.png_bytes().unwrap().to_vec();
        let png2 = img2.png_bytes().unwrap().to_vec();

        // v2 parallel decoder: succeeds at exact budget (2048), fails below budget (1500)
        assert!(decode_assets_parallel_with_budget(vec![png1.clone(), png2.clone()], 2048).is_ok());
        assert!(decode_assets_parallel_with_budget(vec![png1.clone(), png2.clone()], 1500).is_err());

        // v1 payload decoder: build uncompressed v1 payload with both assets
        let mut doc = Document::new();
        let id1 = doc.alloc_id();
        let id2 = doc.alloc_id();
        doc.commit_add_images(vec![
            CanvasImage::from_size(id1, img1, DVec2::ZERO, DVec2::splat(16.0)),
            CanvasImage::from_size(id2, img2, DVec2::splat(32.0), DVec2::splat(16.0)),
        ]);
        let cam = Camera::new(1440, 900);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0);
        let compressed_v1 = encode_payload_v1(&snap).unwrap();
        let mut raw_v1 = Vec::new();
        ZlibDecoder::new(compressed_v1.as_slice())
            .read_to_end(&mut raw_v1)
            .unwrap();

        assert!(decode_payload_with_budget(&raw_v1, 2048).is_ok());
        assert!(decode_payload_with_budget(&raw_v1, 1500).is_err());
    }

    #[test]
    fn writer_validates_reader_limits_before_replacing_existing_file() {
        let dir = temp_dir("writer_limits");
        let path = dir.join("Guarded.etch");
        let cam = Camera::new(1440, 900);

        // First write a valid file.
        let mut doc = Document::new();
        let id1 = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id1,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::ZERO, DVec2::new(10.0, 0.0)],
        )]);
        save_etch_atomic(&path, &EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0))
            .unwrap();
        let original_bytes = fs::read(&path).unwrap();

        // Attempt to save with tighter limits (e.g. max_stroke_count = 0) -> must fail
        // and leave the existing valid file untouched on disk.
        let mut tight = EtchLimits::DEFAULT;
        tight.max_stroke_count = 0;
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0);
        assert!(save_etch_atomic_with_limits(&path, &snap, tight).is_err());
        assert_eq!(fs::read(&path).unwrap(), original_bytes);

        // Also reject non-finite camera and u64::MAX ID under default limits.
        let mut bad_cam_snap = snap.clone();
        bad_cam_snap.meta.camera_zoom = f64::NAN;
        assert!(save_etch_atomic(&path, &bad_cam_snap).is_err());
        assert_eq!(fs::read(&path).unwrap(), original_bytes);

        let mut bad_id_snap = snap;
        bad_id_snap.strokes[0].id = u64::MAX;
        assert!(save_etch_atomic(&path, &bad_id_snap).is_err());
        assert_eq!(fs::read(&path).unwrap(), original_bytes);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_compressed_decoder_rejects_trailing_data_and_bad_zlib_trailer() {
        let dir = temp_dir("v2_eof");
        let cam = Camera::new(1440, 900);
        let mut doc = Document::new();
        let id1 = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id1,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::ZERO, DVec2::new(10.0, 0.0)],
        )]);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0);

        let write_custom_v2 = |path: &Path, compressed_payload: &[u8]| {
            let meta_bytes = encode_meta(&snap.meta);
            let mut f = fs::File::create(path).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION).unwrap();
            f.write_all(&[CODEC_ZLIB, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta_bytes.len() as u32).unwrap();
            f.write_all(&meta_bytes).unwrap();
            write_u32(&mut f, 0).unwrap(); // empty thumb
            write_u32(&mut f, 0).unwrap(); // 0 assets
            write_u64(&mut f, compressed_payload.len() as u64).unwrap();
            f.write_all(compressed_payload).unwrap();
        };

        // 1. Trailing decompressed bytes inside valid zlib stream
        let (asset_map, _) = collect_unique_assets(&snap);
        let mut raw_with_trailing = Vec::new();
        write_doc_placements_and_strokes(&mut raw_with_trailing, &snap, &asset_map).unwrap();
        raw_with_trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw_with_trailing).unwrap();
        let compressed_trailing_decompressed = enc.finish().unwrap();
        let p_trailing_dec = dir.join("trailing_dec.etch");
        write_custom_v2(&p_trailing_dec, &compressed_trailing_decompressed);
        assert!(load_etch(&p_trailing_dec).is_err());

        // 2. Trailing compressed bytes after valid zlib stream
        let mut compressed_with_extra = encode_v2_doc_payload(&snap, &asset_map).unwrap();
        compressed_with_extra.extend_from_slice(&[0x01, 0x02, 0x03]);
        let p_trailing_comp = dir.join("trailing_comp.etch");
        write_custom_v2(&p_trailing_comp, &compressed_with_extra);
        assert!(load_etch(&p_trailing_comp).is_err());

        // 3. Corrupted zlib Adler-32 trailer byte
        let mut bad_checksum = encode_v2_doc_payload(&snap, &asset_map).unwrap();
        let last = bad_checksum.last_mut().unwrap();
        *last ^= 0xFF;
        let p_bad_checksum = dir.join("bad_checksum.etch");
        write_custom_v2(&p_bad_checksum, &bad_checksum);
        assert!(load_etch(&p_bad_checksum).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_roundtrip_preserves_nested_and_mixed_groups_and_loads_legacy_v2() {
        let dir = temp_dir("v3_groups");
        let cam = Camera::new(1440, 900);
        let mut doc = Document::new();

        let s1 = doc.alloc_id();
        let s2 = doc.alloc_id();
        let s3 = doc.alloc_id();
        doc.commit_add(vec![
            Stroke::from_positions(s1, InkKind::Pen, [255; 4], 2.0, &[DVec2::ZERO, DVec2::new(10.0, 0.0)]),
            Stroke::from_positions(s2, InkKind::Pen, [56, 189, 248, 255], 2.0, &[DVec2::new(20.0, 0.0), DVec2::new(30.0, 0.0)]),
            Stroke::from_positions(s3, InkKind::Pen, [250, 204, 21, 255], 2.0, &[DVec2::new(40.0, 0.0), DVec2::new(50.0, 0.0)]),
        ]);
        let img_id = doc.alloc_id();
        let data = Arc::new(ImageData::new(2, 2, vec![255; 16]).unwrap());
        doc.commit_add_images(vec![CanvasImage::from_size(
            img_id,
            data,
            DVec2::new(80.0, 0.0),
            DVec2::new(20.0, 20.0),
        )]);

        // Inner group g1 = {s1, s2}, outer group g2 = {g1, img_id}, s3 stays ungrouped.
        let g1 = doc.commit_group(&[s1, s2]).unwrap();
        let g2 = doc.commit_group(&[s1, img_id]).unwrap();

        let v3_path = dir.join("grouped.etch");
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, 0);
        save_etch_atomic(&v3_path, &snap).unwrap();

        let loaded = load_etch(&v3_path).unwrap();
        assert_eq!(loaded.doc.element_groups(s1), &[g1, g2]);
        assert_eq!(loaded.doc.element_groups(s2), &[g1, g2]);
        assert_eq!(loaded.doc.element_groups(img_id), &[g2]);
        assert!(loaded.doc.element_groups(s3).is_empty());
        assert_eq!(loaded.doc.group_members(g2), &[s1, s2, img_id]);
        assert_eq!(loaded.doc.expand_ids_with_groups(vec![s2]), vec![s1, s2, img_id]);

        // Also verify a legacy v2 file (without the groups section) still loads cleanly.
        let v2_path = dir.join("legacy_v2.etch");
        {
            let mut raw = Vec::new();
            write_u32(&mut raw, 0).unwrap(); // 0 images
            write_u32(&mut raw, 1).unwrap(); // 1 stroke
            write_u64(&mut raw, 10).unwrap();
            raw.push(0);
            raw.extend_from_slice(&[255; 4]);
            write_f64(&mut raw, 2.0).unwrap();
            write_u32(&mut raw, 2).unwrap();
            write_f64(&mut raw, 0.0).unwrap();
            write_f64(&mut raw, 0.0).unwrap();
            write_f32(&mut raw, 1.0).unwrap();
            write_f64(&mut raw, 10.0).unwrap();
            write_f64(&mut raw, 5.0).unwrap();
            write_f32(&mut raw, 1.0).unwrap();

            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&raw).unwrap();
            let comp = enc.finish().unwrap();

            let meta_bytes = encode_meta(&EtchMetadata::default());
            let mut f = fs::File::create(&v2_path).unwrap();
            f.write_all(ETCH_MAGIC).unwrap();
            write_u32(&mut f, ETCH_VERSION_V2).unwrap();
            f.write_all(&[CODEC_ZLIB, 0, 0, 0]).unwrap();
            write_u32(&mut f, meta_bytes.len() as u32).unwrap();
            f.write_all(&meta_bytes).unwrap();
            write_u32(&mut f, 0).unwrap(); // 0 thumb
            write_u32(&mut f, 0).unwrap(); // 0 assets
            write_u64(&mut f, comp.len() as u64).unwrap();
            f.write_all(&comp).unwrap();
        }
        let legacy = load_etch(&v2_path).unwrap();
        assert_eq!(legacy.doc.len(), 1);
        assert_eq!(legacy.doc.group_count(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn thumbnail_subpixel_strokes_fade_without_joint_blobbing() {
        let mut doc = Document::new();
        // Wide canvas (10,000 world units) so a 2.0-unit pen stroke is deeply sub-pixel (~0.05px).
        let id1 = doc.alloc_id();
        let pts: Vec<DVec2> = (0..64)
            .map(|i| DVec2::new(-5000.0 + i as f64 * 160.0, (i as f64 * 0.4).sin() * 40.0))
            .collect();
        doc.commit_add(vec![Stroke::from_positions(
            id1,
            InkKind::Pen,
            [255, 255, 255, 255],
            2.0,
            &pts,
        )]);

        let cam = Camera::new(1280, 720);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, false, 1_795_000_000);
        let png = render_thumbnail_png(&snap, THUMB_WIDTH, THUMB_HEIGHT).unwrap();
        let (tw, th, rgba) = decode_png_to_rgba(&png).unwrap();
        assert_eq!((tw, th), (THUMB_WIDTH, THUMB_HEIGHT));

        let bg = CanvasBg::PitchBlack.rgb()[0];
        let max_luma = rgba.chunks_exact(4).map(|px| px[0]).max().unwrap_or(0);
        // Must be visible above background, yet faded well below full 255 white (no opaque blob).
        assert!(max_luma > bg + 10, "expected visible stroke, got max_luma={max_luma}");
        assert!(
            max_luma < 140,
            "expected sub-pixel faded stroke without joint stacking, got max_luma={max_luma}"
        );
    }

    #[test]
    fn legacy_thumbnail_version_auto_upgrades_preserving_timestamps() {
        let dir = temp_dir("thumb_upgrade");
        let path = dir.join("legacy_thumb.etch");

        let mut doc = Document::new();
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id,
            InkKind::Pen,
            [255, 200, 80, 255],
            2.0,
            &[DVec2::new(-2000.0, 0.0), DVec2::new(2000.0, 500.0)],
        )]);

        let cam = Camera::new(1280, 720);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, false, 1_700_000_000);
        snap.meta.modified_secs = 1_750_000_123;
        save_etch_atomic(&path, &snap).unwrap();

        // Simulate a legacy file by resetting header byte 9 (`flags[0]`) to 0 and writing a tiny dummy thumb.
        let mut bytes = fs::read(&path).unwrap();
        assert_eq!(bytes[9], THUMB_VERSION);
        bytes[9] = 0;
        fs::write(&path, &bytes).unwrap();

        let summary = read_etch_summary(&path).unwrap();
        assert_eq!(summary.meta.created_secs, 1_700_000_000);
        assert_eq!(summary.meta.modified_secs, 1_750_000_123);
        let (tw, th, _) = decode_png_to_rgba(&summary.thumb_png).unwrap();
        assert_eq!((tw, th), (THUMB_WIDTH, THUMB_HEIGHT));

        // Gallery scans must stay strictly read-only on disk so they can never overwrite
        // concurrent edits from another Etch window; the upgraded thumbnail persists on next save.
        let after_scan = fs::read(&path).unwrap();
        assert_eq!(after_scan, bytes);

        let _ = fs::remove_dir_all(&dir);
    }
}
