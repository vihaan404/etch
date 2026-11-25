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

use std::collections::HashMap;
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use glam::DVec2;

use crate::camera::Camera;
use crate::document::Document;
use crate::images::{CanvasImage, ImageData};
use crate::ink::{Aabb, InkKind, Stroke, StrokePoint};
use crate::ui::CanvasBg;

pub const ETCH_MAGIC: &[u8; 4] = b"ETCH";
const ETCH_VERSION_V1: u32 = 1;
pub const ETCH_VERSION: u32 = 2;
const CODEC_RAW: u8 = 0;
const CODEC_ZLIB: u8 = 1;

pub const THUMB_WIDTH: u32 = 448;
pub const THUMB_HEIGHT: u32 = 280;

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
}

/// Self-contained snapshot handed off to the background auto-save thread.
#[derive(Clone)]
pub struct EtchSnapshot {
    pub strokes: Vec<Stroke>,
    pub images: Vec<CanvasImage>,
    pub meta: EtchMetadata,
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
            meta,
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
    Ok(EtchMetadata {
        created_secs,
        modified_secs,
        canvas_bg,
        grid_enabled,
        camera_center: DVec2::new(
            if cam_x.is_finite() { cam_x } else { 0.0 },
            if cam_y.is_finite() { cam_y } else { 0.0 },
        ),
        camera_zoom: if cam_zoom.is_finite() && cam_zoom > 0.0 {
            cam_zoom
        } else {
            1.0
        },
        stroke_count,
        image_count,
    })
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

fn decode_png_to_rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .map_err(|e| format!("Embedded PNG decode error: {e}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((w, h, rgba.into_raw()))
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
) -> Result<(Vec<Stroke>, Vec<CanvasImage>), String> {
    let err = |e: std::io::Error| format!("Corrupt .etch payload: {e}");
    let image_count = read_u32(r).map_err(err)? as usize;
    let mut images = Vec::with_capacity(image_count);
    for _ in 0..image_count {
        let id = read_u64(r).map_err(err)?;
        let asset_idx = read_u32(r).map_err(err)? as usize;
        let cx = read_f64(r).map_err(err)?;
        let cy = read_f64(r).map_err(err)?;
        let ux = read_f64(r).map_err(err)?;
        let uy = read_f64(r).map_err(err)?;
        let vx = read_f64(r).map_err(err)?;
        let vy = read_f64(r).map_err(err)?;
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

    let stroke_count = read_u32(r).map_err(err)? as usize;
    let mut strokes = Vec::with_capacity(stroke_count);
    for _ in 0..stroke_count {
        let id = read_u64(r).map_err(err)?;
        let kind = match read_u8(r).map_err(err)? {
            1 => InkKind::Highlighter,
            _ => InkKind::Pen,
        };
        let mut color = [0u8; 4];
        r.read_exact(&mut color).map_err(err)?;
        let width = read_f64(r).map_err(err)?;
        let pt_count = read_u32(r).map_err(err)? as usize;
        let mut pts = Vec::with_capacity(pt_count);
        for _ in 0..pt_count {
            let x = read_f64(r).map_err(err)?;
            let y = read_f64(r).map_err(err)?;
            let pressure = read_f32(r).map_err(err)?;
            pts.push(StrokePoint {
                pos: DVec2::new(x, y),
                pressure,
            });
        }
        strokes.push(Stroke::new(id, kind, color, width, pts));
    }

    Ok((strokes, images))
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

fn decode_payload(mut bytes: &[u8]) -> Result<(Vec<Stroke>, Vec<CanvasImage>), String> {
    let err = |e: std::io::Error| format!("Corrupt .etch payload: {e}");
    let asset_count = read_u32(&mut bytes).map_err(err)? as usize;
    let mut assets: Vec<Arc<ImageData>> = Vec::with_capacity(asset_count);
    for _ in 0..asset_count {
        let _w = read_u32(&mut bytes).map_err(err)?;
        let _h = read_u32(&mut bytes).map_err(err)?;
        let png_len = read_u32(&mut bytes).map_err(err)? as usize;
        if bytes.len() < png_len {
            return Err("Truncated image asset in .etch file".to_owned());
        }
        let (png_slice, rest) = bytes.split_at(png_len);
        bytes = rest;
        let (w, h, rgba) = decode_png_to_rgba(png_slice)?;
        let data = ImageData::new(w, h, rgba)
            .ok_or_else(|| "Invalid decoded image dimensions".to_owned())?;
        assets.push(Arc::new(data));
    }

    let image_count = read_u32(&mut bytes).map_err(err)? as usize;
    let mut images = Vec::with_capacity(image_count);
    for _ in 0..image_count {
        let id = read_u64(&mut bytes).map_err(err)?;
        let asset_idx = read_u32(&mut bytes).map_err(err)? as usize;
        let cx = read_f64(&mut bytes).map_err(err)?;
        let cy = read_f64(&mut bytes).map_err(err)?;
        let ux = read_f64(&mut bytes).map_err(err)?;
        let uy = read_f64(&mut bytes).map_err(err)?;
        let vx = read_f64(&mut bytes).map_err(err)?;
        let vy = read_f64(&mut bytes).map_err(err)?;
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

    let stroke_count = read_u32(&mut bytes).map_err(err)? as usize;
    let mut strokes = Vec::with_capacity(stroke_count);
    for _ in 0..stroke_count {
        let id = read_u64(&mut bytes).map_err(err)?;
        let kind = match read_u8(&mut bytes).map_err(err)? {
            1 => InkKind::Highlighter,
            _ => InkKind::Pen,
        };
        let mut color = [0u8; 4];
        bytes.read_exact(&mut color).map_err(err)?;
        let width = read_f64(&mut bytes).map_err(err)?;
        let pt_count = read_u32(&mut bytes).map_err(err)? as usize;
        let mut pts = Vec::with_capacity(pt_count);
        for _ in 0..pt_count {
            let x = read_f64(&mut bytes).map_err(err)?;
            let y = read_f64(&mut bytes).map_err(err)?;
            let pressure = read_f32(&mut bytes).map_err(err)?;
            pts.push(StrokePoint {
                pos: DVec2::new(x, y),
                pressure,
            });
        }
        strokes.push(Stroke::new(id, kind, color, width, pts));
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
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create folder: {e}"))?;
    }

    let meta_bytes = encode_meta(&snapshot.meta);
    let thumb_png = render_thumbnail_png(snapshot, THUMB_WIDTH, THUMB_HEIGHT)?;
    let (asset_map, unique_assets) = collect_unique_assets(snapshot);
    warm_png_caches_parallel(&unique_assets)?;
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
        w.write_all(&[CODEC_ZLIB, 0, 0, 0]).map_err(io_err)?;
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
    if path.exists() {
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
    let mut r = BufReader::new(file);
    let (meta, thumb_png, _codec, _version) = read_etch_header(&mut r)?;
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
    if raw_assets.is_empty() {
        return Ok(Vec::new());
    }
    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(raw_assets.len());

    if workers <= 1 {
        return raw_assets
            .into_iter()
            .map(|png_bytes| {
                let (w, h, rgba) = decode_png_to_rgba(&png_bytes)?;
                let data = ImageData::new_with_png(w, h, rgba, png_bytes)
                    .ok_or_else(|| "Invalid decoded image dimensions".to_owned())?;
                Ok(Arc::new(data))
            })
            .collect();
    }

    let slots: Vec<std::sync::Mutex<Option<Result<Arc<ImageData>, String>>>> =
        (0..raw_assets.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let next_idx = std::sync::atomic::AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= raw_assets.len() {
                    break;
                }
                let png_bytes = &raw_assets[i];
                let res = decode_png_to_rgba(png_bytes).and_then(|(w, h, rgba)| {
                    ImageData::new_with_png(w, h, rgba, png_bytes.clone())
                        .map(Arc::new)
                        .ok_or_else(|| "Invalid decoded image dimensions".to_owned())
                });
                *slots[i].lock().unwrap() = Some(res);
            });
        }
    });

    let mut assets = Vec::with_capacity(raw_assets.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .unwrap()
            .ok_or_else(|| "Missing decoded image asset".to_owned())?;
        assets.push(res?);
    }
    Ok(assets)
}

/// Loads a full `.etch` document + metadata (camera, background, grid).
/// If the primary file is ever damaged or truncated externally, automatically recovers
/// from the sibling rolling `.bak` copy so mindmaps are never lost.
pub fn load_etch(path: &Path) -> Result<LoadedEtch, String> {
    match load_etch_raw(path) {
        Ok(loaded) => Ok(loaded),
        Err(primary_err) => {
            let bak = backup_path_for(path);
            if bak.is_file() {
                load_etch_raw(&bak).map_err(|bak_err| {
                    format!("{primary_err} (backup recovery also failed: {bak_err})")
                })
            } else {
                Err(primary_err)
            }
        }
    }
}

fn load_etch_raw(path: &Path) -> Result<LoadedEtch, String> {
    let file = fs::File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let (meta, _thumb, codec, version) = read_etch_header(&mut r)?;

    let (strokes, images) = if version == ETCH_VERSION_V1 {
        let payload_len = read_u64(&mut r).map_err(|e| format!("Read payload len: {e}"))? as usize;
        let mut payload_buf = vec![0u8; payload_len];
        r.read_exact(&mut payload_buf)
            .map_err(|e| format!("Read payload: {e}"))?;

        let decompressed = match codec {
            CODEC_RAW => payload_buf,
            CODEC_ZLIB => {
                let mut dec = ZlibDecoder::new(payload_buf.as_slice());
                let mut out = Vec::new();
                dec.read_to_end(&mut out)
                    .map_err(|e| format!("Decompression error: {e}"))?;
                out
            }
            other => return Err(format!("Unsupported .etch compression codec {other}")),
        };
        decode_payload(&decompressed)?
    } else {
        let err = |e: std::io::Error| format!("Read .etch v2 assets: {e}");
        let asset_count = read_u32(&mut r).map_err(err)? as usize;
        let mut raw_assets = Vec::with_capacity(asset_count);
        for _ in 0..asset_count {
            let _w = read_u32(&mut r).map_err(err)?;
            let _h = read_u32(&mut r).map_err(err)?;
            let png_len = read_u32(&mut r).map_err(err)? as usize;
            let mut png_bytes = vec![0u8; png_len];
            r.read_exact(&mut png_bytes).map_err(err)?;
            raw_assets.push(png_bytes);
        }
        let assets = decode_assets_parallel(raw_assets)?;

        let payload_len = read_u64(&mut r).map_err(|e| format!("Read payload len: {e}"))?;
        let limited = r.by_ref().take(payload_len);
        match codec {
            CODEC_RAW => {
                let mut br = BufReader::with_capacity(64 * 1024, limited);
                decode_doc_placements_and_strokes(&mut br, &assets)?
            }
            CODEC_ZLIB => {
                let mut br = BufReader::with_capacity(64 * 1024, ZlibDecoder::new(limited));
                decode_doc_placements_and_strokes(&mut br, &assets)?
            }
            other => return Err(format!("Unsupported .etch compression codec {other}")),
        }
    };

    let doc = Document::from_parts(strokes, images);
    Ok(LoadedEtch { doc, meta })
}

fn read_etch_header(r: &mut impl Read) -> Result<(EtchMetadata, Vec<u8>, u8, u32), String> {
    let err = |e: std::io::Error| format!("Read .etch header: {e}");
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(err)?;
    if &magic != ETCH_MAGIC {
        return Err("Not an .etch file (bad magic)".to_owned());
    }
    let version = read_u32(r).map_err(err)?;
    if version != ETCH_VERSION_V1 && version != ETCH_VERSION {
        return Err(format!("Unsupported .etch version {version}"));
    }
    let codec = read_u8(r).map_err(err)?;
    let mut _flags = [0u8; 3];
    r.read_exact(&mut _flags).map_err(err)?;

    let meta_len = read_u32(r).map_err(err)? as usize;
    let mut meta_buf = vec![0u8; meta_len];
    r.read_exact(&mut meta_buf).map_err(err)?;
    let meta = decode_meta(&meta_buf)?;

    let thumb_len = read_u32(r).map_err(err)? as usize;
    let mut thumb_png = vec![0u8; thumb_len];
    r.read_exact(&mut thumb_png).map_err(err)?;

    Ok((meta, thumb_png, codec, version))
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
        let step = 28usize;
        for y in (14..h).step_by(step) {
            for x in (14..w).step_by(step) {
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
            let radius = ((s.width * 0.5 * zoom) as f32).max(1.2);
            let alpha = (s.color[3] as f32 / 255.0) * 0.42;
            rasterize_stroke_thumb(&mut hl_buf, width, height, s, radius, alpha, true, &world_to_px);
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
        let radius = ((s.width * 0.5 * zoom) as f32).max(0.65);
        let alpha = s.color[3] as f32 / 255.0;
        rasterize_stroke_thumb(&mut rgba, width, height, s, radius, alpha, false, &world_to_px);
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

#[allow(clippy::too_many_arguments)]
fn rasterize_stroke_thumb(
    buf: &mut [u8],
    width: u32,
    height: u32,
    stroke: &Stroke,
    radius: f32,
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

    // Fast path for sub-pixel strokes at 100k+ scale: plot a single blended pixel at center.
    let (min_x, min_y) = world_to_px(stroke.bounds.min);
    let (max_x, max_y) = world_to_px(stroke.bounds.max);
    if (max_x - min_x) < 1.2 && (max_y - min_y) < 1.2 {
        let cx = ((min_x + max_x) * 0.5) as i32;
        let cy = ((min_y + max_y) * 0.5) as i32;
        if cx >= 0 && cx < w && cy >= 0 && cy < h {
            let idx = (cy as usize * width as usize + cx as usize) * 4;
            let a = alpha.clamp(0.0, 1.0);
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

    let mut draw_capsule = |ax: f32, ay: f32, bx: f32, by: f32| {
        let pad = radius + 1.2;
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
                let cov = (radius + 0.6 - dist).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let a = cov * alpha;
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
        draw_capsule(x, y, x, y);
        return;
    }

    // Decimate tiny sub-pixel steps in thumbnail space so 50k+ stroke maps render in milliseconds.
    let (mut prev_x, mut prev_y) = world_to_px(stroke.points[0].pos);
    let last_idx = stroke.points.len() - 1;
    for (i, pt) in stroke.points.iter().enumerate().skip(1) {
        let (x, y) = world_to_px(pt.pos);
        let dx = x - prev_x;
        let dy = y - prev_y;
        if i == last_idx || dx * dx + dy * dy >= 0.64 {
            draw_capsule(prev_x, prev_y, x, y);
            prev_x = x;
            prev_y = y;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Background Auto-Save Worker (non-blocking, atomic, coalescing)
// ─────────────────────────────────────────────────────────────────────────────

enum WorkerMsg {
    Save {
        path: PathBuf,
        snapshot: EtchSnapshot,
        revision: u64,
    },
    Flush(Sender<()>),
    Shutdown,
}

#[derive(Debug, Clone)]
pub struct SaveOutcome {
    pub path: PathBuf,
    #[allow(dead_code)]
    pub revision: u64,
    pub result: Result<(), String>,
}

pub struct AutoSaveWorker {
    tx: Sender<WorkerMsg>,
    rx: Receiver<SaveOutcome>,
    handle: Option<JoinHandle<()>>,
}

impl AutoSaveWorker {
    /// Notifies the event loop after publishing each success or failure, so it can sleep between saves.
    pub fn spawn(on_result: impl Fn() + Send + 'static) -> Self {
        let (tx, job_rx) = mpsc::channel::<WorkerMsg>();
        let (out_tx, rx) = mpsc::channel::<SaveOutcome>();

        let handle = thread::Builder::new()
            .name("etch-autosave".to_owned())
            .spawn(move || {
                while let Ok(msg) = job_rx.recv() {
                    match msg {
                        WorkerMsg::Save {
                            mut path,
                            mut snapshot,
                            mut revision,
                        } => {
                            // Coalesce burst saves for the same path if newer ones are queued.
                            let mut pending_flush: Option<Sender<()>> = None;
                            let mut shutdown = false;
                            while let Ok(next) = job_rx.try_recv() {
                                match next {
                                    WorkerMsg::Save {
                                        path: p2,
                                        snapshot: s2,
                                        revision: r2,
                                    } if p2 == path => {
                                        path = p2;
                                        snapshot = s2;
                                        revision = r2;
                                    }
                                    WorkerMsg::Save {
                                        path: p2,
                                        snapshot: s2,
                                        revision: r2,
                                    } => {
                                        let result = save_etch_atomic(&path, &snapshot);
                                        let _ = out_tx.send(SaveOutcome {
                                            path,
                                            revision,
                                            result,
                                        });
                                        on_result();
                                        path = p2;
                                        snapshot = s2;
                                        revision = r2;
                                    }
                                    WorkerMsg::Flush(ack) => {
                                        pending_flush = Some(ack);
                                    }
                                    WorkerMsg::Shutdown => {
                                        shutdown = true;
                                        break;
                                    }
                                }
                            }

                            let result = save_etch_atomic(&path, &snapshot);
                            let _ = out_tx.send(SaveOutcome {
                                path,
                                revision,
                                result,
                            });
                            on_result();
                            if let Some(ack) = pending_flush {
                                let _ = ack.send(());
                            }
                            if shutdown {
                                break;
                            }
                        }
                        WorkerMsg::Flush(ack) => {
                            let _ = ack.send(());
                        }
                        WorkerMsg::Shutdown => break,
                    }
                }
            })
            .expect("failed to spawn etch autosave thread");

        Self {
            tx,
            rx,
            handle: Some(handle),
        }
    }

    pub fn enqueue(&self, path: PathBuf, snapshot: EtchSnapshot, revision: u64) {
        let _ = self.tx.send(WorkerMsg::Save {
            path,
            snapshot,
            revision,
        });
    }

    /// Blocks until all previously enqueued saves have been synced to disk (used on close / switch).
    pub fn flush_blocking(&self) {
        let (ack_tx, ack_rx) = mpsc::channel();
        if self.tx.send(WorkerMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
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
        let _ = self.tx.send(WorkerMsg::Shutdown);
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

/// Lists all real folders inside `root` (skipping hidden folders and `Exports`).
pub fn list_folders(root: &Path) -> Vec<FolderEntry> {
    let _ = ensure_library_root(root);
    let mut folders = Vec::new();
    let Ok(entries) = fs::read_dir(root) else {
        return folders;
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
        let mut canvases = list_canvases(&path, SortMode::UpdatedDesc);
        let preview_thumb_png = canvases
            .first_mut()
            .filter(|c| !c.thumb_png.is_empty())
            .map(|c| std::mem::take(&mut c.thumb_png));
        folders.push(FolderEntry {
            name: name.to_owned(),
            path,
            canvas_count: canvases.len(),
            preview_thumb_png,
        });
    }
    folders.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    folders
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
            items.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        }
        SortMode::NameDesc => {
            items.sort_by(|a, b| b.name.to_lowercase().cmp(&a.name.to_lowercase()))
        }
    }

    items
}

pub fn create_folder(root: &Path, raw_name: &str) -> Result<PathBuf, String> {
    ensure_library_root(root)?;
    let name = sanitize_name(raw_name);
    let path = root.join(&name);
    if path.exists() {
        return Err(format!("Folder \"{name}\" already exists"));
    }
    fs::create_dir_all(&path).map_err(|e| format!("Failed to create folder: {e}"))?;
    Ok(path)
}

pub fn rename_folder(old_path: &Path, new_raw_name: &str) -> Result<PathBuf, String> {
    let name = sanitize_name(new_raw_name);
    let new_path = old_path.with_file_name(&name);
    if new_path == old_path {
        return Ok(new_path);
    }
    if new_path.exists() {
        return Err(format!("Folder \"{name}\" already exists"));
    }
    fs::rename(old_path, &new_path).map_err(|e| format!("Failed to rename folder: {e}"))?;
    Ok(new_path)
}

pub fn delete_folder(path: &Path) -> Result<(), String> {
    fs::remove_dir_all(path).map_err(|e| format!("Failed to delete folder: {e}"))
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
        meta,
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
    Ok(dest)
}

pub fn delete_canvas(path: &Path) -> Result<(), String> {
    let _ = fs::remove_file(backup_path_for(path));
    fs::remove_file(path).map_err(|e| format!("Failed to delete canvas: {e}"))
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
}
