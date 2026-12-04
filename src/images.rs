//! Pasted canvas images: immutable RGBA8 pixel assets, affine world-space placement,
//! mipmapped `wgpu` GPU texture cache, Windows clipboard paste, and drag-and-drop file loading.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use glam::DVec2;
use rustc_hash::FxHashMap;

use crate::ink::Aabb;

static NEXT_ASSET_ID: AtomicU64 = AtomicU64::new(1);

/// Immutable RGBA8 image pixel buffer shared via `Arc` across duplicates and undo history.
#[derive(Debug)]
pub struct ImageData {
    pub asset_id: u64,
    pub width: u32,
    pub height: u32,
    /// Straight RGBA8 pixels, length == `width * height * 4`.
    pub rgba: Vec<u8>,
    png_cache: OnceLock<Vec<u8>>,
}

impl ImageData {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Option<Self> {
        let expected = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
        if width == 0 || height == 0 || rgba.len() != expected {
            return None;
        }
        Some(Self {
            asset_id: NEXT_ASSET_ID.fetch_add(1, Ordering::Relaxed),
            width,
            height,
            rgba,
            png_cache: OnceLock::new(),
        })
    }

    pub fn new_with_png(
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        png_bytes: Vec<u8>,
    ) -> Option<Self> {
        let img = Self::new(width, height, rgba)?;
        let _ = img.png_cache.set(png_bytes);
        Some(img)
    }

    /// Returns cached PNG-encoded bytes for this image, encoding once on demand with fast compression.
    pub fn png_bytes(&self) -> Result<&[u8], String> {
        if let Some(cached) = self.png_cache.get() {
            return Ok(cached.as_slice());
        }
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, self.width, self.height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_compression(png::Compression::Fast);
            let mut writer = enc
                .write_header()
                .map_err(|e| format!("PNG header error: {e}"))?;
            writer
                .write_image_data(&self.rgba)
                .map_err(|e| format!("PNG write error: {e}"))?;
        }
        let _ = self.png_cache.set(out);
        Ok(self.png_cache
            .get()
            .expect("png_cache initialized")
            .as_slice())
    }

    pub fn estimated_ram_bytes(&self) -> usize {
        self.rgba.len() + self.png_cache.get().map_or(0, Vec::len)
    }
}

/// An image placed on the infinite 64-bit world canvas.
///
/// Stored as `(center, half_u, half_v)` so arbitrary sequences of translation, uniform resize,
/// non-uniform X/Y stretch, and rotation are exact with zero precision loss.
#[derive(Debug, Clone)]
pub struct CanvasImage {
    pub id: u64,
    pub data: Arc<ImageData>,
    /// World-space center of the image quad.
    pub center: DVec2,
    /// Half-axis vector along image local +X (center -> right edge midpoint).
    pub half_u: DVec2,
    /// Half-axis vector along image local +Y (center -> bottom edge midpoint).
    pub half_v: DVec2,
    /// World-space axis-aligned bounding box enclosing all four corners.
    pub bounds: Aabb,
}

impl CanvasImage {
    pub fn new(id: u64, data: Arc<ImageData>, center: DVec2, half_u: DVec2, half_v: DVec2) -> Self {
        let mut img = Self {
            id,
            data,
            center,
            half_u,
            half_v,
            bounds: Aabb::EMPTY,
        };
        img.recompute_bounds();
        img
    }

    /// Creates an axis-aligned image centered at `center` with world dimensions `(width, height)`.
    pub fn from_size(id: u64, data: Arc<ImageData>, center: DVec2, world_size: DVec2) -> Self {
        Self::new(
            id,
            data,
            center,
            DVec2::new(world_size.x * 0.5, 0.0),
            DVec2::new(0.0, world_size.y * 0.5),
        )
    }

    pub fn recompute_bounds(&mut self) {
        let mut b = Aabb::EMPTY;
        for c in self.corners() {
            b.include(c);
        }
        self.bounds = b;
    }

    /// Four world-space corners in order: NW (uv 0,0), NE (uv 1,0), SE (uv 1,1), SW (uv 0,1).
    #[inline]
    pub fn corners(&self) -> [DVec2; 4] {
        [
            self.center - self.half_u - self.half_v,
            self.center + self.half_u - self.half_v,
            self.center + self.half_u + self.half_v,
            self.center - self.half_u + self.half_v,
        ]
    }

    /// True if world point `p` lies inside the (possibly rotated/stretched) image quad.
    pub fn contains_point(&self, p: DVec2) -> bool {
        let d = p - self.center;
        let det = self.half_u.x * self.half_v.y - self.half_u.y * self.half_v.x;
        if det.abs() < 1e-12 {
            return false;
        }
        let a = (d.x * self.half_v.y - d.y * self.half_v.x) / det;
        let b = (self.half_u.x * d.y - self.half_u.y * d.x) / det;
        a.abs() <= 1.0 && b.abs() <= 1.0
    }
}

/// Loads an RGBA8 image from the Windows clipboard (`Ctrl+V`).
pub fn load_from_clipboard() -> Result<ImageData, String> {
    let mut clipboard = arboard::Clipboard::new().map_err(|e| format!("Clipboard error: {e}"))?;
    let img = clipboard
        .get_image()
        .map_err(|_| "Clipboard has no image".to_owned())?;
    let width = u32::try_from(img.width).map_err(|_| "Image too wide".to_owned())?;
    let height = u32::try_from(img.height).map_err(|_| "Image too tall".to_owned())?;
    ImageData::new(width, height, img.bytes.into_owned())
        .ok_or_else(|| "Invalid clipboard image dimensions".to_owned())
}

/// Decodes a PNG / JPG / BMP / WebP image file dropped onto the canvas.
pub fn load_from_path(path: &Path) -> Result<ImageData, String> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        let png_bytes =
            std::fs::read(path).map_err(|e| format!("Failed to read image: {e}"))?;
        if let Ok(dyn_img) =
            image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
        {
            let rgba = dyn_img.to_rgba8();
            let (width, height) = rgba.dimensions();
            return ImageData::new_with_png(width, height, rgba.into_raw(), png_bytes)
                .ok_or_else(|| "Invalid image dimensions".to_owned());
        }
        // Fallback for mislabeled non-PNG files with a `.png` extension: decode via autodetect
        // and let `ImageData` encode real PNG bytes on save instead of caching invalid PNG bytes.
        let dyn_img = image::load_from_memory(&png_bytes)
            .map_err(|e| format!("Failed to decode image: {e}"))?;
        let rgba = dyn_img.to_rgba8();
        let (width, height) = rgba.dimensions();
        return ImageData::new(width, height, rgba.into_raw())
            .ok_or_else(|| "Invalid image dimensions".to_owned());
    }

    let dyn_img = image::open(path).map_err(|e| format!("Failed to open image: {e}"))?;
    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();
    ImageData::new(width, height, rgba.into_raw())
        .ok_or_else(|| "Invalid image dimensions".to_owned())
}

/// Computes the number of mip levels for a 2D texture of size `(width, height)`.
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (32 - max_dim.leading_zeros()).max(1)
}

/// Computes total GPU VRAM bytes for a full RGBA8 mipmap chain of `(width, height)`.
pub fn texture_vram_bytes(width: u32, height: u32) -> u64 {
    if width == 0 || height == 0 {
        return 0;
    }
    let mut w = width as u64;
    let mut h = height as u64;
    let mut total = w * h * 4;
    while w > 1 || h > 1 {
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        total += w * h * 4;
    }
    total
}

fn downsample_2x2(src_w: u32, src_h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let next_w = (src_w / 2).max(1);
    let next_h = (src_h / 2).max(1);
    let src_w_us = src_w as usize;
    let src_h_us = src_h as usize;
    let row_bytes = src_w_us * 4;
    let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];

    for y in 0..next_h as usize {
        let sy0 = y * 2;
        let sy1 = (sy0 + 1).min(src_h_us - 1);
        let row0 = &src[sy0 * row_bytes..(sy0 + 1) * row_bytes];
        let row1 = &src[sy1 * row_bytes..(sy1 + 1) * row_bytes];
        let dst_row = &mut next[y * (next_w as usize) * 4..(y + 1) * (next_w as usize) * 4];

        for x in 0..next_w as usize {
            let sx0 = (x * 2) * 4;
            let sx1 = ((x * 2 + 1).min(src_w_us - 1)) * 4;
            let d = x * 4;
            for c in 0..4 {
                let sum = row0[sx0 + c] as u32
                    + row0[sx1 + c] as u32
                    + row1[sx0 + c] as u32
                    + row1[sx1 + c] as u32;
                dst_row[d + c] = ((sum + 2) >> 2) as u8;
            }
        }
    }

    (next_w, next_h, next)
}

/// Generates a full mipmap chain (level 0 = original) using a clean 2×2 box filter
/// so pasted screenshots stay crisp zoomed in and smooth without shimmering at 12% zoom.
#[allow(dead_code)]
pub fn generate_mipmaps(width: u32, height: u32, rgba: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    let levels = mip_level_count(width, height) as usize;
    let mut chain = Vec::with_capacity(levels);
    chain.push((width, height, rgba.to_vec()));

    let mut cur_w = width;
    let mut cur_h = height;
    while cur_w > 1 || cur_h > 1 {
        let (next_w, next_h, next) = {
            let prev = &chain.last().unwrap().2;
            downsample_2x2(cur_w, cur_h, prev)
        };
        chain.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }

    chain
}

/// Vertex layout matching `src/shaders/image.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ImageVertex {
    pub world_rel: [f32; 2],
    pub uv: [f32; 2],
}

impl ImageVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<ImageVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 8,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x2,
            },
        ],
    };
}

pub const IMAGE_VRAM_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

/// GPU-side mipmapped texture + bind group for one `ImageData` asset.
pub struct GpuImage {
    _texture: wgpu::Texture,
    pub bind_group: wgpu::BindGroup,
    last_used_frame: u64,
    vram_bytes: u64,
}

/// Manages GPU textures keyed by `ImageData::asset_id`, uploading each unique asset once
/// and evicting least-recently-used textures when VRAM exceeds `IMAGE_VRAM_BUDGET_BYTES`.
pub struct ImageGpuCache {
    textures: FxHashMap<u64, GpuImage>,
    sampler: wgpu::Sampler,
    total_vram_bytes: u64,
    frame_index: u64,
}

impl ImageGpuCache {
    pub fn new(device: &wgpu::Device) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("etch_image_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        Self {
            textures: FxHashMap::default(),
            sampler,
            total_vram_bytes: 0,
            frame_index: 0,
        }
    }

    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    pub fn stats(&self) -> (usize, u64) {
        (self.textures.len(), self.total_vram_bytes)
    }

    pub fn clear(&mut self) {
        self.textures.clear();
        self.total_vram_bytes = 0;
    }

    pub fn evict_to_budget(&mut self) {
        while self.total_vram_bytes > IMAGE_VRAM_BUDGET_BYTES {
            let lru_id = self
                .textures
                .iter()
                .filter(|(_, img)| img.last_used_frame < self.frame_index)
                .min_by_key(|(_, img)| img.last_used_frame)
                .map(|(&id, _)| id);
            let Some(id) = lru_id else {
                break;
            };
            if let Some(removed) = self.textures.remove(&id) {
                self.total_vram_bytes = self.total_vram_bytes.saturating_sub(removed.vram_bytes);
            }
        }
    }

    pub fn ensure_uploaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        data: &ImageData,
    ) {
        if let Some(existing) = self.textures.get_mut(&data.asset_id) {
            existing.last_used_frame = self.frame_index;
            return;
        }
        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let (upload_w, upload_h, downscaled_rgba): (u32, u32, Option<Vec<u8>>) =
            if data.width > max_dim || data.height > max_dim {
                let scale = (max_dim as f64 / data.width.max(data.height) as f64).min(1.0);
                let dst_w = ((data.width as f64 * scale).round() as u32).clamp(1, max_dim);
                let dst_h = ((data.height as f64 * scale).round() as u32).clamp(1, max_dim);
                if let Some(src) =
                    image::RgbaImage::from_raw(data.width, data.height, data.rgba.clone())
                {
                    let resized = image::imageops::resize(
                        &src,
                        dst_w,
                        dst_h,
                        image::imageops::FilterType::Triangle,
                    );
                    (dst_w, dst_h, Some(resized.into_raw()))
                } else {
                    return;
                }
            } else {
                (data.width, data.height, None)
            };
        let level0_rgba: &[u8] = downscaled_rgba.as_deref().unwrap_or(&data.rgba);

        let mip_count = mip_level_count(upload_w, upload_h);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("etch_pasted_image_tex"),
            size: wgpu::Extent3d {
                width: upload_w,
                height: upload_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let write_level = |level: u32, w: u32, h: u32, pixels: &[u8]| {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        };

        // Level 0: upload directly from &data.rgba (or the GPU-clamped downscale) without extra copying.
        write_level(0, upload_w, upload_h, level0_rgba);

        let mut cur_w = upload_w;
        let mut cur_h = upload_h;
        let mut level = 1u32;
        let mut prev_owned: Option<Vec<u8>> = None;
        while cur_w > 1 || cur_h > 1 {
            let src_slice = prev_owned.as_deref().unwrap_or(level0_rgba);
            let (next_w, next_h, next) = downsample_2x2(cur_w, cur_h, src_slice);
            write_level(level, next_w, next_h, &next);
            cur_w = next_w;
            cur_h = next_h;
            prev_owned = Some(next);
            level += 1;
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("etch_pasted_image_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let vram_bytes = texture_vram_bytes(upload_w, upload_h);
        self.total_vram_bytes += vram_bytes;
        self.textures.insert(
            data.asset_id,
            GpuImage {
                _texture: texture,
                bind_group,
                last_used_frame: self.frame_index,
                vram_bytes,
            },
        );
    }

    pub fn bind_group(&mut self, asset_id: u64) -> Option<&wgpu::BindGroup> {
        let frame = self.frame_index;
        let entry = self.textures.get_mut(&asset_id)?;
        entry.last_used_frame = frame;
        Some(&entry.bind_group)
    }
}

/// Generates a crisp, self-contained synthetic textbook diagram (RGBA8) for `--demo-m3`
/// screenshots so automated verification doesn't depend on external image files.
pub fn generate_demo_textbook_card(width: u32, height: u32) -> ImageData {
    let mut rgba = vec![248u8; (width as usize) * (height as usize) * 4];
    for px in rgba.chunks_exact_mut(4) {
        px[0] = 248;
        px[1] = 250;
        px[2] = 252;
        px[3] = 255;
    }

    fn fill_rect(rgba: &mut [u8], width: u32, height: u32, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 4]) {
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                if x >= 0 && y >= 0 && (x as u32) < width && (y as u32) < height {
                    let i = ((y as u32 * width + x as u32) * 4) as usize;
                    rgba[i..i + 4].copy_from_slice(&c);
                }
            }
        }
    }

    fn stroke_rect(rgba: &mut [u8], width: u32, height: u32, x0: i32, y0: i32, w: i32, h: i32, t: i32, c: [u8; 4]) {
        fill_rect(rgba, width, height, x0, y0, w, t, c);
        fill_rect(rgba, width, height, x0, y0 + h - t, w, t, c);
        fill_rect(rgba, width, height, x0, y0, t, h, c);
        fill_rect(rgba, width, height, x0 + w - t, y0, t, h, c);
    }

    let w = width as i32;
    let h = height as i32;

    // Header bar (dark navy textbook callout)
    fill_rect(&mut rgba, width, height, 0, 0, w, 34, [24, 34, 54, 255]);
    // Header "title" bars (simulating crisp textbook typography)
    fill_rect(&mut rgba, width, height, 14, 12, 110, 10, [56, 189, 248, 255]);
    fill_rect(&mut rgba, width, height, 134, 14, 64, 6, [203, 213, 225, 255]);

    // Outer border
    stroke_rect(&mut rgba, width, height, 0, 0, w, h, 3, [51, 65, 85, 255]);

    // Simulated relational table (3 columns, 4 rows) inside the textbook screenshot
    let tx = 18;
    let ty = 48;
    let tw = w - 36;
    let row_h = 26;
    fill_rect(&mut rgba, width, height, tx, ty, tw, row_h, [226, 232, 240, 255]);
    stroke_rect(&mut rgba, width, height, tx, ty, tw, row_h * 4, 2, [71, 85, 105, 255]);
    for r in 1..4 {
        fill_rect(&mut rgba, width, height, tx, ty + r * row_h, tw, 2, [148, 163, 184, 255]);
    }
    let col1 = tx + tw / 3;
    let col2 = tx + (tw * 2) / 3;
    fill_rect(&mut rgba, width, height, col1, ty, 2, row_h * 4, [148, 163, 184, 255]);
    fill_rect(&mut rgba, width, height, col2, ty, 2, row_h * 4, [148, 163, 184, 255]);

    // Cell content bars (high-frequency detail that tests mipmap crispness & anti-shimmering)
    let dark = [30, 41, 59, 255];
    let accent = [225, 29, 72, 255];
    let blue = [2, 132, 199, 255];
    for r in 0..4 {
        let cy = ty + r * row_h + 9;
        let c = if r == 0 { dark } else if r == 2 { accent } else { blue };
        fill_rect(&mut rgba, width, height, tx + 12, cy, (tw / 3) - 28, 7, c);
        fill_rect(&mut rgba, width, height, col1 + 12, cy, (tw / 3) - 34, 7, dark);
        fill_rect(&mut rgba, width, height, col2 + 12, cy, (tw / 3) - 24, 7, if r == 0 { dark } else { [71, 85, 105, 255] });
    }

    // Mini B+ tree schematic at bottom of card
    let by = ty + row_h * 4 + 16;
    if by + 54 < h {
        let root_x = w / 2 - 42;
        stroke_rect(&mut rgba, width, height, root_x, by, 84, 20, 2, [15, 23, 42, 255]);
        fill_rect(&mut rgba, width, height, root_x + 28, by, 2, 20, [15, 23, 42, 255]);
        fill_rect(&mut rgba, width, height, root_x + 56, by, 2, 20, [15, 23, 42, 255]);
        fill_rect(&mut rgba, width, height, root_x + 8, by + 7, 14, 6, blue);
        fill_rect(&mut rgba, width, height, root_x + 36, by + 7, 14, 6, blue);
        fill_rect(&mut rgba, width, height, root_x + 64, by + 7, 12, 6, blue);

        let leaf_y = by + 34;
        for i in 0..3 {
            let lx = 24 + i * ((w - 48) / 3);
            stroke_rect(&mut rgba, width, height, lx, leaf_y, 76, 18, 2, [2, 132, 199, 255]);
            fill_rect(&mut rgba, width, height, lx + 10, leaf_y + 6, 22, 5, dark);
            fill_rect(&mut rgba, width, height, lx + 42, leaf_y + 6, 22, 5, dark);
        }
    }

    ImageData::new(width, height, rgba).expect("valid demo textbook card")
}

/// Generates visually varied, crisp synthetic textbook/diagram screenshots so 50+ stress
/// screenshots are genuinely distinct assets.
pub fn generate_stress_image(index: usize, width: u32, height: u32) -> ImageData {
    const ACCENTS: [[u8; 4]; 6] = [
        [56, 189, 248, 255],  // sky
        [244, 63, 94, 255],   // rose
        [52, 211, 153, 255],  // emerald
        [251, 191, 36, 255],  // amber
        [167, 139, 250, 255], // violet
        [251, 146, 60, 255],  // orange
    ];
    const HEADERS: [[u8; 4]; 4] = [
        [24, 34, 54, 255],
        [30, 27, 46, 255],
        [20, 42, 46, 255],
        [40, 28, 36, 255],
    ];
    const BGS: [[u8; 4]; 3] = [
        [248, 250, 252, 255],
        [244, 247, 250, 255],
        [252, 250, 245, 255],
    ];

    let bg = BGS[index % BGS.len()];
    let header = HEADERS[(index / 2) % HEADERS.len()];
    let accent = ACCENTS[index % ACCENTS.len()];
    let secondary = ACCENTS[(index + 2) % ACCENTS.len()];
    let dark = [30, 41, 59, 255];
    let muted = [100, 116, 139, 255];

    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for px in rgba.chunks_exact_mut(4) {
        px.copy_from_slice(&bg);
    }

    let fill_rect = |rgba: &mut [u8], x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 4]| {
        let x_start = x0.max(0);
        let y_start = y0.max(0);
        let x_end = (x0 + rw).min(width as i32);
        let y_end = (y0 + rh).min(height as i32);
        if x_start >= x_end || y_start >= y_end {
            return;
        }
        for y in y_start..y_end {
            let row_off = (y as usize * width as usize) * 4;
            for x in x_start..x_end {
                let i = row_off + (x as usize) * 4;
                rgba[i..i + 4].copy_from_slice(&c);
            }
        }
    };

    let stroke_rect = |rgba: &mut [u8], x0: i32, y0: i32, rw: i32, rh: i32, t: i32, c: [u8; 4]| {
        fill_rect(rgba, x0, y0, rw, t, c);
        fill_rect(rgba, x0, y0 + rh - t, rw, t, c);
        fill_rect(rgba, x0, y0, t, rh, c);
        fill_rect(rgba, x0 + rw - t, y0, t, rh, c);
    };

    let w = width as i32;
    let h = height as i32;

    // Header bar + per-index title bar + binary index marker pips in top-right
    fill_rect(&mut rgba, 0, 0, w, 38, header);
    let title_w = (90 + ((index * 37) % 140) as i32).min(w - 160);
    fill_rect(&mut rgba, 16, 13, title_w, 12, accent);
    for bit in 0..10 {
        let active = (index >> bit) & 1 == 1;
        let pip_x = w - 26 - (bit as i32) * 11;
        let pip_c = if active { accent } else { [71, 85, 105, 255] };
        fill_rect(&mut rgba, pip_x, 14, 7, 10, pip_c);
    }

    // Outer border
    stroke_rect(&mut rgba, 0, 0, w, h, 3, header);

    // Vary between table+diagram and chart+nodes layouts
    let layout = index % 3;
    let body_y = 54;
    let body_w = w - 36;
    if layout == 0 {
        // Relational table + node diagram
        let rows = 4 + (index % 2) as i32;
        let row_h = 26;
        fill_rect(&mut rgba, 18, body_y, body_w, row_h, [226, 232, 240, 255]);
        stroke_rect(&mut rgba, 18, body_y, body_w, row_h * rows, 2, [71, 85, 105, 255]);
        for r in 1..rows {
            fill_rect(&mut rgba, 18, body_y + r * row_h, body_w, 2, [148, 163, 184, 255]);
        }
        let col1 = 18 + body_w / 3;
        let col2 = 18 + (body_w * 2) / 3;
        fill_rect(&mut rgba, col1, body_y, 2, row_h * rows, [148, 163, 184, 255]);
        fill_rect(&mut rgba, col2, body_y, 2, row_h * rows, [148, 163, 184, 255]);
        for r in 0..rows {
            let cy = body_y + r * row_h + 9;
            let bar_c = if r == 0 { dark } else if r == (index as i32 % rows).max(1) { accent } else { secondary };
            fill_rect(&mut rgba, 30, cy, ((body_w / 3) - 28).max(12), 7, bar_c);
            fill_rect(&mut rgba, col1 + 12, cy, ((body_w / 3) - 34).max(12), 7, dark);
            fill_rect(&mut rgba, col2 + 12, cy, ((body_w / 3) - 26).max(12), 7, muted);
        }
        let diag_y = body_y + row_h * rows + 20;
        if diag_y + 70 < h {
            for i in 0..4 {
                let bx = 24 + i * ((w - 48) / 4);
                stroke_rect(&mut rgba, bx, diag_y, 96, 48, 2, accent);
                fill_rect(&mut rgba, bx + 10, diag_y + 12, 54, 7, dark);
                fill_rect(&mut rgba, bx + 10, diag_y + 26, 72, 6, muted);
            }
        }
    } else if layout == 1 {
        // Bar chart + callout sidebar
        let chart_w = (body_w * 2) / 3 - 12;
        let chart_h = (h - body_y - 24).max(80);
        stroke_rect(&mut rgba, 18, body_y, chart_w, chart_h, 2, [148, 163, 184, 255]);
        let bars = 6;
        let slot = (chart_w - 24) / bars;
        for b in 0..bars {
            let frac = (((index * 7 + b as usize * 13) % 75) + 15) as i32;
            let bh = (chart_h - 32) * frac / 100;
            let bx = 30 + b * slot;
            let by = body_y + chart_h - 16 - bh;
            let c = if b % 2 == 0 { accent } else { secondary };
            fill_rect(&mut rgba, bx, by, (slot - 10).max(8), bh, c);
        }
        let side_x = 18 + chart_w + 16;
        let side_w = (body_w - chart_w - 16).max(40);
        fill_rect(&mut rgba, side_x, body_y, side_w, 28, header);
        fill_rect(&mut rgba, side_x + 10, body_y + 10, (side_w - 20).max(10), 8, accent);
        for line in 0..6 {
            let ly = body_y + 44 + line * 22;
            if ly + 10 < h - 16 {
                let lw = (side_w - 20 - ((line * 17 + index as i32 * 5) % 45)).max(20);
                fill_rect(&mut rgba, side_x + 10, ly, lw, 8, if line == 0 { dark } else { muted });
            }
        }
    } else {
        // Hierarchical node graph
        let levels = 3;
        let level_h = ((h - body_y - 24) / levels).max(36);
        for lv in 0..levels {
            let nodes = lv + 1;
            let nw = 110.min((body_w - 24) / nodes - 12);
            let total_w = nodes * nw + (nodes - 1) * 24;
            let start_x = (w - total_w) / 2;
            let ny = body_y + lv * level_h + 8;
            for n in 0..nodes {
                let nx = start_x + n * (nw + 24);
                let border_c = if (lv + n + index as i32) % 2 == 0 { accent } else { secondary };
                stroke_rect(&mut rgba, nx, ny, nw, 34, 2, border_c);
                fill_rect(&mut rgba, nx + 10, ny + 10, (nw - 24).max(12), 7, dark);
                fill_rect(&mut rgba, nx + 10, ny + 21, (nw - 36).max(8), 5, muted);
            }
        }
    }

    ImageData::new(width, height, rgba).expect("valid stress image")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mipmap_chain_halves_down_to_1x1() {
        let img = generate_demo_textbook_card(64, 32);
        let mips = generate_mipmaps(img.width, img.height, &img.rgba);
        assert_eq!(mips.len(), 7); // 64, 32, 16, 8, 4, 2, 1
        assert_eq!((mips[0].0, mips[0].1), (64, 32));
        assert_eq!((mips[1].0, mips[1].1), (32, 16));
        assert_eq!((mips.last().unwrap().0, mips.last().unwrap().1), (1, 1));
    }

    #[test]
    fn contains_point_handles_rotated_and_stretched_quad() {
        let data = Arc::new(ImageData::new(4, 4, vec![255; 64]).unwrap());
        let angle = std::f64::consts::FRAC_PI_4; // 45 deg
        let (s, c) = angle.sin_cos();
        let half_u = DVec2::new(c, s) * 100.0;
        let half_v = DVec2::new(-s, c) * 50.0;
        let img = CanvasImage::new(1, data, DVec2::new(200.0, 300.0), half_u, half_v);

        assert!(img.contains_point(DVec2::new(200.0, 300.0)));
        assert!(img.contains_point(DVec2::new(200.0, 300.0) + half_u * 0.9 + half_v * 0.9));
        assert!(!img.contains_point(DVec2::new(200.0, 300.0) + half_u * 1.1));
        assert!(!img.contains_point(DVec2::new(200.0, 300.0) + half_v * 1.1));
    }

    #[test]
    fn png_bytes_caches_after_first_encode() {
        let img = generate_demo_textbook_card(64, 48);
        assert_eq!(img.estimated_ram_bytes(), img.rgba.len());
        let first = img.png_bytes().expect("encode png").to_vec();
        assert!(!first.is_empty());
        assert_eq!(img.estimated_ram_bytes(), img.rgba.len() + first.len());
        let second = img.png_bytes().expect("cached png");
        assert_eq!(first.as_slice(), second);
    }

    #[test]
    fn texture_vram_bytes_sums_full_mip_chain() {
        assert_eq!(texture_vram_bytes(0, 10), 0);
        // 4x4 (64) + 2x2 (16) + 1x1 (4) = 84 bytes
        assert_eq!(texture_vram_bytes(4, 4), 84);
    }

    #[test]
    fn generate_stress_image_produces_distinct_assets() {
        let a = generate_stress_image(0, 160, 100);
        let b = generate_stress_image(1, 160, 100);
        let c = generate_stress_image(49, 160, 100);
        assert_ne!(a.asset_id, b.asset_id);
        assert_ne!(a.rgba, b.rgba);
        assert_ne!(b.rgba, c.rgba);
        assert_ne!(a.rgba, c.rgba);
    }
}
