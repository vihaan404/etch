//! Pasted canvas images: immutable RGBA8 pixel assets, affine world-space placement,
//! mipmapped `wgpu` GPU texture cache, Windows clipboard paste, and drag-and-drop file loading.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::DVec2;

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
        })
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

/// Generates a full mipmap chain (level 0 = original) using a clean 2×2 box filter
/// so pasted screenshots stay crisp zoomed in and smooth without shimmering at 12% zoom.
pub fn generate_mipmaps(width: u32, height: u32, rgba: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    let levels = mip_level_count(width, height) as usize;
    let mut chain = Vec::with_capacity(levels);
    chain.push((width, height, rgba.to_vec()));

    let mut cur_w = width;
    let mut cur_h = height;
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &chain.last().unwrap().2;
        let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];

        for y in 0..next_h {
            let sy0 = (y * 2) as usize;
            let sy1 = (sy0 + 1).min(cur_h as usize - 1);
            for x in 0..next_w {
                let sx0 = (x * 2) as usize;
                let sx1 = (sx0 + 1).min(cur_w as usize - 1);

                let i00 = (sy0 * cur_w as usize + sx0) * 4;
                let i10 = (sy0 * cur_w as usize + sx1) * 4;
                let i01 = (sy1 * cur_w as usize + sx0) * 4;
                let i11 = (sy1 * cur_w as usize + sx1) * 4;

                let dst = (y as usize * next_w as usize + x as usize) * 4;
                for c in 0..4 {
                    let sum = prev[i00 + c] as u32
                        + prev[i10 + c] as u32
                        + prev[i01 + c] as u32
                        + prev[i11 + c] as u32;
                    next[dst + c] = ((sum + 2) >> 2) as u8;
                }
            }
        }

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

/// GPU-side mipmapped texture + bind group for one `ImageData` asset.
pub struct GpuImage {
    _texture: wgpu::Texture,
    pub bind_group: wgpu::BindGroup,
}

/// Manages GPU textures keyed by `ImageData::asset_id`, uploading each unique asset once.
pub struct ImageGpuCache {
    textures: HashMap<u64, GpuImage>,
    sampler: wgpu::Sampler,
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
            textures: HashMap::new(),
            sampler,
        }
    }

    pub fn ensure_uploaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        data: &ImageData,
    ) {
        if self.textures.contains_key(&data.asset_id) {
            return;
        }
        let mips = generate_mipmaps(data.width, data.height, &data.rgba);
        let mip_count = mips.len() as u32;

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("etch_pasted_image_tex"),
            size: wgpu::Extent3d {
                width: data.width,
                height: data.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        for (level, (w, h, pixels)) in mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * *w),
                    rows_per_image: Some(*h),
                },
                wgpu::Extent3d {
                    width: *w,
                    height: *h,
                    depth_or_array_layers: 1,
                },
            );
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

        self.textures.insert(
            data.asset_id,
            GpuImage {
                _texture: texture,
                bind_group,
            },
        );
    }

    pub fn bind_group(&self, asset_id: u64) -> Option<&wgpu::BindGroup> {
        self.textures.get(&asset_id).map(|g| &g.bind_group)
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
}
