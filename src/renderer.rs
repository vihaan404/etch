use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::ScreenDescriptor;
use glam::DVec2;
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::camera::Camera;
use crate::document::{DocChange, Document};
use crate::images::{CanvasImage, ImageGpuCache, ImageVertex};
use crate::ink::{Aabb, InkKind, Stroke};
use crate::stroke_gpu::{InkBuffer, MERGE_GAP, merge_ranges_with_gap, subtract_ranges};

/// When the camera drifts this far (world units) from the GPU render origin, all ink buffers are
/// re-encoded relative to a new origin so f32 vertex precision never degrades.
const REBASE_DISTANCE: f64 = 65_536.0;
const HIGHLIGHT_LAYER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Uniform buffer layout matching `src/shaders/grid.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridUniforms {
    minor_step_px: f32,
    major_step_px: f32,
    minor_fade: f32,
    grid_enabled: f32,

    minor_offset_px: [f32; 2],
    major_offset_px: [f32; 2],

    origin_screen_px: [f32; 2],
    dot_radius_px: f32,
    origin_visible: f32,

    bg_color: [f32; 4],
}

impl GridUniforms {
    fn from_camera(
        camera: &Camera,
        scale_factor: f64,
        grid_enabled: bool,
        bg_rgb: [u8; 3],
    ) -> Self {
        const BASE_UNIT: f64 = 32.0;
        const SUBDIV: f64 = 4.0;

        // Target minimum screen-space distance between minor dots (DPI-aware).
        let min_px = 28.0 * scale_factor.max(1.0);
        let raw_world = min_px / camera.zoom;
        let exp = (raw_world / BASE_UNIT).log(SUBDIV).ceil();

        let minor_world = BASE_UNIT * SUBDIV.powf(exp);
        let major_world = minor_world * SUBDIV;

        let minor_step_px = minor_world * camera.zoom;
        let major_step_px = major_world * camera.zoom;

        // Smoothly fade minor dots in [min_px, 4 * min_px] so zoom transitions never pop.
        let t = ((minor_step_px - min_px) / ((SUBDIV - 1.0) * min_px)).clamp(0.0, 1.0);
        let minor_fade = (t * t * (3.0 - 2.0 * t)) as f32;

        // Compute modular offsets in f64 so distant world coordinates have zero f32 drift.
        let top_left_world = camera.screen_to_world(DVec2::ZERO);
        let minor_off = DVec2::new(
            top_left_world.x.rem_euclid(minor_world) * camera.zoom,
            top_left_world.y.rem_euclid(minor_world) * camera.zoom,
        );
        let major_off = DVec2::new(
            top_left_world.x.rem_euclid(major_world) * camera.zoom,
            top_left_world.y.rem_euclid(major_world) * camera.zoom,
        );

        let origin_screen = camera.world_to_screen(DVec2::ZERO);
        let margin = 64.0;
        let origin_visible = grid_enabled
            && origin_screen.x >= -margin
            && origin_screen.x <= camera.viewport.x + margin
            && origin_screen.y >= -margin
            && origin_screen.y <= camera.viewport.y + margin;

        Self {
            minor_step_px: minor_step_px as f32,
            major_step_px: major_step_px as f32,
            minor_fade,
            grid_enabled: if grid_enabled { 1.0 } else { 0.0 },
            minor_offset_px: [minor_off.x as f32, minor_off.y as f32],
            major_offset_px: [major_off.x as f32, major_off.y as f32],
            origin_screen_px: if origin_visible {
                [origin_screen.x as f32, origin_screen.y as f32]
            } else {
                [0.0, 0.0]
            },
            dot_radius_px: (1.35 * scale_factor.max(1.0)) as f32,
            origin_visible: if origin_visible { 1.0 } else { 0.0 },
            bg_color: [
                bg_rgb[0] as f32 / 255.0,
                bg_rgb[1] as f32 / 255.0,
                bg_rgb[2] as f32 / 255.0,
                1.0,
            ],
        }
    }
}

/// Uniform buffer layout matching `src/shaders/stroke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StrokeUniforms {
    center_rel: [f32; 2],
    viewport: [f32; 2],
    zoom: f32,
    min_radius_px: f32,
    _pad: [f32; 2],
}

/// Uniform buffer layout matching `src/shaders/image.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageUniforms {
    center_rel: [f32; 2],
    viewport: [f32; 2],
    zoom: f32,
    _pad: [f32; 3],
}

/// Everything the renderer needs to draw one frame.
pub struct Scene<'a> {
    pub camera: &'a Camera,
    pub scale_factor: f64,
    pub grid_enabled: bool,
    pub bg_rgb: [u8; 3],
    pub doc: &'a Document,
    pub live: Option<&'a Stroke>,
    /// Document stroke/image IDs temporarily hidden during a live transform or eraser drag.
    pub hidden_ids: &'a HashSet<u64>,
    /// Transient strokes rendered in place of `hidden_ids` (live transform or slice-eraser preview).
    pub preview_strokes: &'a [Stroke],
    /// Transient images rendered in place of hidden images during a live transform drag.
    pub preview_images: &'a [CanvasImage],
}

#[derive(Debug, Default, Clone, Copy)]
#[allow(dead_code)]
pub struct InkStats {
    pub visible_strokes: usize,
    pub visible_images: usize,
    pub draw_calls: usize,
    pub gpu_points: usize,
    pub ink_vram_bytes: u64,
    pub image_vram_bytes: u64,
    pub cached_textures: usize,
}

#[derive(Debug, Clone, Copy)]
struct CullCacheKey {
    cached_view: Aabb,
    cached_zoom: f64,
    doc_rev: u64,
    origin_x: u64,
    origin_y: u64,
}

impl CullCacheKey {
    fn matches(&self, view: &Aabb, zoom: f64, doc_rev: u64, origin: DVec2) -> bool {
        self.doc_rev == doc_rev
            && self.origin_x == origin.x.to_bits()
            && self.origin_y == origin.y.to_bits()
            && zoom >= self.cached_zoom * 0.65
            && zoom <= self.cached_zoom * 1.55
            && self.cached_view.contains(view)
    }
}

#[derive(Default)]
struct DrawLists {
    pen: Vec<Range<u32>>,
    highlight: Vec<Range<u32>>,
    live_pen: Option<Range<u32>>,
    live_highlight: Option<Range<u32>>,
    images: Vec<(u64, Range<u32>)>,
}

impl DrawLists {
    fn clear(&mut self) {
        self.pen.clear();
        self.highlight.clear();
        self.live_pen = None;
        self.live_highlight = None;
        self.images.clear();
    }
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: (u32, u32),
    adapter_name: String,
    backend_name: String,

    grid_pipeline: wgpu::RenderPipeline,
    grid_uniform_buffer: wgpu::Buffer,
    grid_bind_group: wgpu::BindGroup,

    // Ink
    stroke_uniform_buffer: wgpu::Buffer,
    stroke_bind_group: wgpu::BindGroup,
    points_layout: wgpu::BindGroupLayout,
    pen_pipeline: wgpu::RenderPipeline,
    highlight_pipeline: wgpu::RenderPipeline,
    ink_pen: InkBuffer,
    ink_highlight: InkBuffer,
    ink_live_pen: InkBuffer,
    ink_live_highlight: InkBuffer,
    render_origin: DVec2,
    document_needs_rebuild: bool,
    visible_scratch: Vec<u64>,
    pen_ranges_scratch: Vec<Range<u32>>,
    hl_ranges_scratch: Vec<Range<u32>>,
    draw_lists: DrawLists,
    cull_cache_key: Option<CullCacheKey>,
    cached_pen_ranges: Vec<Range<u32>>,
    cached_hl_ranges: Vec<Range<u32>>,
    cached_visible_strokes: usize,
    stats: InkStats,

    // Pasted images (mipmapped quads drawn above grid, behind highlighter & ink)
    image_pipeline: wgpu::RenderPipeline,
    image_uniform_buffer: wgpu::Buffer,
    image_uniform_bind_group: wgpu::BindGroup,
    image_tex_layout: wgpu::BindGroupLayout,
    image_cache: ImageGpuCache,
    image_vertex_buffer: wgpu::Buffer,
    image_vertex_cap: usize,
    visible_images_scratch: Vec<u64>,
    img_verts_scratch: Vec<ImageVertex>,

    // Offscreen benchmark target (reused across benchmark_frame calls)
    #[allow(dead_code)]
    bench_target: Option<(u32, u32, wgpu::TextureView)>,

    // Highlighter layer (MAX-blended offscreen target, composited behind ink)
    composite_layout: wgpu::BindGroupLayout,
    composite_pipeline: wgpu::RenderPipeline,
    highlight_view: wgpu::TextureView,
    composite_bind_group: wgpu::BindGroup,

    egui_renderer: egui_wgpu::Renderer,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(window.clone()),
        ));

        let surface = instance
            .create_surface(window)
            .expect("failed to create wgpu surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("failed to find a compatible GPU adapter");

        let adapter_info = adapter.get_info();
        let adapter_name = adapter_info.name.clone();
        let backend_name = format!("{:?}", adapter_info.backend);

        // Ask for the adapter's full storage-buffer size so huge mindmaps fit in one ink buffer.
        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..wgpu::Limits::default()
        };
        let max_binding_bytes = required_limits
            .max_storage_buffer_binding_size
            .min(required_limits.max_buffer_size);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("etch_device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("failed to request wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        // Use Fifo (VSync) so redraws are naturally paced to the display refresh rate
        // instead of burning CPU/GPU rendering hundreds of uncapped frames per second on hover.
        let present_mode = wgpu::PresentMode::Fifo;

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        // ---------------------------------------------------------------- Grid
        let grid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("etch_grid_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/grid.wgsl").into()),
        });

        let grid_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("etch_grid_uniforms"),
            contents: bytemuck::bytes_of(&GridUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let grid_bind_group_layout = uniform_layout(&device, "etch_grid_bgl", wgpu::ShaderStages::FRAGMENT);
        let grid_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("etch_grid_bg"),
            layout: &grid_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: grid_uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_pipeline = fullscreen_pipeline(
            &device,
            "etch_grid_pipeline",
            &grid_shader,
            &grid_bind_group_layout,
            surface_format,
            wgpu::BlendState::REPLACE,
        );

        // ---------------------------------------------------------------- Ink
        let stroke_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("etch_stroke_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/stroke.wgsl").into()),
        });

        let stroke_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("etch_stroke_uniforms"),
            contents: bytemuck::bytes_of(&StrokeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let stroke_uniform_layout = uniform_layout(&device, "etch_stroke_bgl", wgpu::ShaderStages::VERTEX);
        let stroke_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("etch_stroke_bg"),
            layout: &stroke_uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: stroke_uniform_buffer.as_entire_binding(),
            }],
        });

        let points_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("etch_points_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let stroke_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("etch_stroke_pipeline_layout"),
            bind_group_layouts: &[Some(&stroke_uniform_layout), Some(&points_layout)],
            immediate_size: 0,
        });

        let make_stroke_pipeline = |label: &str, fs: &str, format: wgpu::TextureFormat, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&stroke_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &stroke_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &stroke_shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let pen_pipeline = make_stroke_pipeline(
            "etch_pen_pipeline",
            "fs_pen",
            surface_format,
            wgpu::BlendState::ALPHA_BLENDING,
        );
        let max_blend = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Max,
        };
        let highlight_pipeline = make_stroke_pipeline(
            "etch_highlight_pipeline",
            "fs_highlight",
            HIGHLIGHT_LAYER_FORMAT,
            wgpu::BlendState {
                color: max_blend,
                alpha: max_blend,
            },
        );

        let ink_pen = InkBuffer::new(&device, &points_layout, "etch_ink_pen", max_binding_bytes);
        let ink_highlight =
            InkBuffer::new(&device, &points_layout, "etch_ink_highlight", max_binding_bytes);
        let ink_live_pen =
            InkBuffer::new(&device, &points_layout, "etch_ink_live_pen", max_binding_bytes);
        let ink_live_highlight = InkBuffer::new(
            &device,
            &points_layout,
            "etch_ink_live_highlight",
            max_binding_bytes,
        );

        // ---------------------------------------------------------------- Pasted images
        let image_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("etch_image_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/image.wgsl").into()),
        });
        let image_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("etch_image_uniforms"),
            contents: bytemuck::bytes_of(&ImageUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let image_uniform_layout =
            uniform_layout(&device, "etch_image_uniform_bgl", wgpu::ShaderStages::VERTEX);
        let image_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("etch_image_uniform_bg"),
            layout: &image_uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: image_uniform_buffer.as_entire_binding(),
            }],
        });
        let image_tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("etch_image_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let image_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("etch_image_pipeline_layout"),
            bind_group_layouts: &[Some(&image_uniform_layout), Some(&image_tex_layout)],
            immediate_size: 0,
        });
        let image_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("etch_image_pipeline"),
            layout: Some(&image_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &image_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(ImageVertex::LAYOUT)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &image_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let image_cache = ImageGpuCache::new(&device);
        let image_vertex_cap = 64 * 6;
        let image_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("etch_image_vertices"),
            size: (image_vertex_cap * std::mem::size_of::<ImageVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---------------------------------------------------------------- Highlighter composite
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("etch_composite_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/composite.wgsl").into()),
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("etch_composite_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let composite_pipeline = fullscreen_pipeline(
            &device,
            "etch_composite_pipeline",
            &composite_shader,
            &composite_layout,
            surface_format,
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        );
        let (highlight_view, composite_bind_group) =
            create_highlight_layer(&device, &composite_layout, width, height);

        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            surface_format,
            egui_wgpu::RendererOptions::default(),
        );

        Self {
            surface,
            device,
            queue,
            config,
            size: (width, height),
            adapter_name,
            backend_name,
            grid_pipeline,
            grid_uniform_buffer,
            grid_bind_group,
            stroke_uniform_buffer,
            stroke_bind_group,
            points_layout,
            pen_pipeline,
            highlight_pipeline,
            ink_pen,
            ink_highlight,
            ink_live_pen,
            ink_live_highlight,
            render_origin: DVec2::ZERO,
            document_needs_rebuild: false,
            visible_scratch: Vec::new(),
            pen_ranges_scratch: Vec::new(),
            hl_ranges_scratch: Vec::new(),
            draw_lists: DrawLists::default(),
            cull_cache_key: None,
            cached_pen_ranges: Vec::new(),
            cached_hl_ranges: Vec::new(),
            cached_visible_strokes: 0,
            stats: InkStats::default(),
            image_pipeline,
            image_uniform_buffer,
            image_uniform_bind_group,
            image_tex_layout,
            image_cache,
            image_vertex_buffer,
            image_vertex_cap,
            visible_images_scratch: Vec::new(),
            img_verts_scratch: Vec::new(),
            bench_target: None,
            composite_layout,
            composite_pipeline,
            highlight_view,
            composite_bind_group,
            egui_renderer,
        }
    }

    pub fn gpu_label(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend_name)
    }

    pub fn stats(&self) -> InkStats {
        self.stats
    }

    /// Clears the GPU caches and forces the next document sync to upload all ink.
    pub fn reset_document(&mut self) {
        self.ink_pen.reset_and_shrink(&self.device, &self.points_layout);
        self.ink_highlight
            .reset_and_shrink(&self.device, &self.points_layout);
        self.ink_live_pen.clear();
        self.ink_live_highlight.clear();
        self.image_cache.clear();
        self.render_origin = DVec2::ZERO;
        self.document_needs_rebuild = true;
        self.cull_cache_key = None;
        self.cached_pen_ranges.clear();
        self.cached_hl_ranges.clear();
        self.cached_visible_strokes = 0;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            self.size = (0, 0);
            return;
        }
        self.size = (width, height);
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        let (view, bg) = create_highlight_layer(&self.device, &self.composite_layout, width, height);
        self.highlight_view = view;
        self.composite_bind_group = bg;
    }

    fn buffer_for(&mut self, kind: InkKind) -> &mut InkBuffer {
        match kind {
            InkKind::Pen => &mut self.ink_pen,
            InkKind::Highlighter => &mut self.ink_highlight,
        }
    }

    /// Applies document changes to the GPU ink caches (images upload lazily in `prepare`).
    pub fn sync_document(&mut self, doc: &mut Document, camera: &Camera) {
        let drift = (camera.center - self.render_origin).abs().max_element();
        if self.document_needs_rebuild || drift > REBASE_DISTANCE {
            self.document_needs_rebuild = false;
            self.cull_cache_key = None;
            if drift > REBASE_DISTANCE {
                self.render_origin = camera.center.round();
            }
            self.ink_pen.clear();
            self.ink_highlight.clear();
            if doc.len() > 1024 {
                let mut pen_strokes = 0usize;
                let mut pen_pts = 0usize;
                let mut hl_strokes = 0usize;
                let mut hl_pts = 0usize;
                for stroke in doc.strokes() {
                    let pts = stroke.points.len().max(2);
                    match stroke.kind {
                        InkKind::Pen => {
                            pen_strokes += 1;
                            pen_pts += pts;
                        }
                        InkKind::Highlighter => {
                            hl_strokes += 1;
                            hl_pts += pts;
                        }
                    }
                }
                self.ink_pen.reserve(pen_strokes, pen_pts);
                self.ink_highlight.reserve(hl_strokes, hl_pts);
            }
            let origin = self.render_origin;
            for stroke in doc.strokes() {
                self.buffer_for(stroke.kind).push_stroke(stroke, origin);
            }
            doc.clear_changes();
        } else {
            let origin = self.render_origin;
            let changes = doc.take_changes();
            if !changes.is_empty() {
                self.cull_cache_key = None;
            }
            if changes.len() > 1024 {
                let mut pen_strokes = 0usize;
                let mut pen_pts = 0usize;
                let mut hl_strokes = 0usize;
                let mut hl_pts = 0usize;
                for change in &changes {
                    if let DocChange::Added(id) = *change
                        && let Some(stroke) = doc.stroke(id)
                    {
                        let pts = stroke.points.len().max(2);
                        match stroke.kind {
                            InkKind::Pen => {
                                pen_strokes += 1;
                                pen_pts += pts;
                            }
                            InkKind::Highlighter => {
                                hl_strokes += 1;
                                hl_pts += pts;
                            }
                        }
                    }
                }
                self.ink_pen.reserve(pen_strokes, pen_pts);
                self.ink_highlight.reserve(hl_strokes, hl_pts);
            }
            for change in changes {
                match change {
                    DocChange::Added(id) => {
                        if let Some(stroke) = doc.stroke(id) {
                            self.buffer_for(stroke.kind).push_stroke(stroke, origin);
                        }
                    }
                    DocChange::Removed(id) => {
                        if !self.ink_pen.remove(id) {
                            self.ink_highlight.remove(id);
                        }
                    }
                    DocChange::ImageAdded(_) | DocChange::ImageRemoved(_) => {
                        // Images upload lazily in prepare() only when visible.
                    }
                }
            }
        }
        self.ink_pen.flush(&self.device, &self.queue, &self.points_layout);
        self.ink_highlight
            .flush(&self.device, &self.queue, &self.points_layout);
    }

    /// Uploads per-frame uniforms + live stroke and computes culled draw ranges into `self.draw_lists`.
    fn prepare(&mut self, scene: &Scene) {
        self.prepare_with_filter(scene, None);
    }

    /// Uploads uniforms + live stroke and populates persistent `self.draw_lists`.
    /// When `only_ids` is `Some`, draws only those stroke/image IDs directly (used for selection PNG export).
    fn prepare_with_filter(&mut self, scene: &Scene, only_ids: Option<&HashSet<u64>>) {
        let cam = scene.camera;
        self.image_cache.begin_frame();

        let grid =
            GridUniforms::from_camera(cam, scene.scale_factor, scene.grid_enabled, scene.bg_rgb);
        self.queue
            .write_buffer(&self.grid_uniform_buffer, 0, bytemuck::bytes_of(&grid));

        let center_rel = cam.center - self.render_origin;
        let stroke_uniforms = StrokeUniforms {
            center_rel: [center_rel.x as f32, center_rel.y as f32],
            viewport: [cam.viewport.x as f32, cam.viewport.y as f32],
            zoom: cam.zoom as f32,
            // True physical sub-pixel floor (not scaled by Windows DPI) so zoomed-out
            // handwriting stays razor-thin and letter loops stay open instead of blobbing.
            min_radius_px: 0.35,
            _pad: [0.0; 2],
        };
        self.queue.write_buffer(
            &self.stroke_uniform_buffer,
            0,
            bytemuck::bytes_of(&stroke_uniforms),
        );

        let image_uniforms = ImageUniforms {
            center_rel: [center_rel.x as f32, center_rel.y as f32],
            viewport: [cam.viewport.x as f32, cam.viewport.y as f32],
            zoom: cam.zoom as f32,
            _pad: [0.0; 3],
        };
        self.queue.write_buffer(
            &self.image_uniform_buffer,
            0,
            bytemuck::bytes_of(&image_uniforms),
        );

        // Reuse persistent DrawLists scratch buffers across frames (zero per-frame Vec allocs).
        let mut lists = std::mem::take(&mut self.draw_lists);
        lists.clear();

        let view = Aabb::from_corners(cam.screen_to_world(DVec2::ZERO), cam.screen_to_world(cam.viewport))
            .expand(2.0 / cam.zoom);
        let doc_bounds = scene.doc.bounds();
        let doc_rev = scene.doc.revision();
        let visible_strokes;
        if let Some(keep) = only_ids {
            // Direct selection export path: draw only the selected IDs without building a
            // document-sized `hidden_ids` set or touching the viewport cull cache.
            self.pen_ranges_scratch.clear();
            self.hl_ranges_scratch.clear();
            let mut count = 0usize;
            for &id in keep {
                if scene.hidden_ids.contains(&id) {
                    continue;
                }
                if let Some(r) = self.ink_pen.segment_range(id) {
                    self.pen_ranges_scratch.push(r);
                    count += 1;
                } else if let Some(r) = self.ink_highlight.segment_range(id) {
                    self.hl_ranges_scratch.push(r);
                    count += 1;
                }
            }
            visible_strokes = count + scene.preview_strokes.len();
            merge_ranges_with_gap(&mut self.pen_ranges_scratch, 1, &mut lists.pen);
            merge_ranges_with_gap(&mut self.hl_ranges_scratch, 1, &mut lists.highlight);
        } else if doc_bounds.is_empty() {
            visible_strokes = 0;
            self.cull_cache_key = None;
        } else {
            // Reuse expanded-margin cull cache while camera stays inside the cached world rect
            // and zoom stays within ~[0.65x, 1.55x] — including during eraser/transform drags!
            let cache_hit = self
                .cull_cache_key
                .is_some_and(|k| k.matches(&view, cam.zoom, doc_rev, self.render_origin));
            if !cache_hit {
                if view.contains(&doc_bounds) {
                    self.cached_pen_ranges.clear();
                    self.cached_pen_ranges.extend(self.ink_pen.full_range());
                    self.cached_hl_ranges.clear();
                    self.cached_hl_ranges.extend(self.ink_highlight.full_range());
                    self.cached_visible_strokes = scene.doc.len();
                    self.cull_cache_key = Some(CullCacheKey {
                        cached_view: Aabb {
                            min: view.min.min(doc_bounds.min),
                            max: view.max.max(doc_bounds.max),
                        },
                        cached_zoom: cam.zoom,
                        doc_rev,
                        origin_x: self.render_origin.x.to_bits(),
                        origin_y: self.render_origin.y.to_bits(),
                    });
                } else {
                    // Query a ~1.35x expanded world rect so smooth panning hits the cache across frames.
                    let pad = (view.max - view.min) * 0.175;
                    let expanded_view = Aabb {
                        min: view.min - pad,
                        max: view.max + pad,
                    };
                    let mut ids = std::mem::take(&mut self.visible_scratch);
                    scene.doc.query_visible(expanded_view, &mut ids);
                    self.pen_ranges_scratch.clear();
                    self.hl_ranges_scratch.clear();
                    for &id in &ids {
                        if let Some(r) = self.ink_pen.segment_range(id) {
                            self.pen_ranges_scratch.push(r);
                        } else if let Some(r) = self.ink_highlight.segment_range(id) {
                            self.hl_ranges_scratch.push(r);
                        }
                    }
                    merge_ranges_with_gap(
                        &mut self.pen_ranges_scratch,
                        MERGE_GAP,
                        &mut self.cached_pen_ranges,
                    );
                    merge_ranges_with_gap(
                        &mut self.hl_ranges_scratch,
                        MERGE_GAP,
                        &mut self.cached_hl_ranges,
                    );
                    self.cached_visible_strokes = ids.len();
                    self.visible_scratch = ids;
                    self.cull_cache_key = Some(CullCacheKey {
                        cached_view: expanded_view,
                        cached_zoom: cam.zoom,
                        doc_rev,
                        origin_x: self.render_origin.x.to_bits(),
                        origin_y: self.render_origin.y.to_bits(),
                    });
                }
            }

            if scene.hidden_ids.is_empty() {
                lists.pen.extend_from_slice(&self.cached_pen_ranges);
                lists.highlight.extend_from_slice(&self.cached_hl_ranges);
                visible_strokes = self.cached_visible_strokes + scene.preview_strokes.len();
            } else {
                // Punch exact hidden stroke segment ranges out of the cached draw intervals.
                self.pen_ranges_scratch.clear();
                self.hl_ranges_scratch.clear();
                for &id in scene.hidden_ids {
                    if let Some(r) = self.ink_pen.segment_range(id) {
                        self.pen_ranges_scratch.push(r);
                    } else if let Some(r) = self.ink_highlight.segment_range(id) {
                        self.hl_ranges_scratch.push(r);
                    }
                }
                let hidden_stroke_count =
                    self.pen_ranges_scratch.len() + self.hl_ranges_scratch.len();
                subtract_ranges(
                    &self.cached_pen_ranges,
                    &mut self.pen_ranges_scratch,
                    &mut lists.pen,
                );
                subtract_ranges(
                    &self.cached_hl_ranges,
                    &mut self.hl_ranges_scratch,
                    &mut lists.highlight,
                );
                visible_strokes = self
                    .cached_visible_strokes
                    .saturating_sub(hidden_stroke_count)
                    + scene.preview_strokes.len();
            }
        }

        // Live (in-progress) stroke + transform / slice-eraser preview strokes.
        self.ink_live_pen.clear();
        self.ink_live_highlight.clear();
        let origin = self.render_origin;
        let mut push_live = |stroke: &Stroke| match stroke.kind {
            InkKind::Pen => self.ink_live_pen.push_ephemeral(stroke, origin),
            InkKind::Highlighter => self.ink_live_highlight.push_ephemeral(stroke, origin),
        };
        if let Some(live) = scene.live {
            push_live(live);
        }
        for stroke in scene.preview_strokes {
            push_live(stroke);
        }
        lists.live_pen = self.ink_live_pen.full_range();
        lists.live_highlight = self.ink_live_highlight.full_range();
        self.ink_live_pen
            .flush(&self.device, &self.queue, &self.points_layout);
        self.ink_live_highlight
            .flush(&self.device, &self.queue, &self.points_layout);

        // Visible pasted images + live transform preview images.
        let mut img_ids = std::mem::take(&mut self.visible_images_scratch);
        if let Some(keep) = only_ids {
            img_ids.clear();
            for &id in keep {
                if !scene.hidden_ids.contains(&id) && scene.doc.image(id).is_some() {
                    img_ids.push(id);
                }
            }
            img_ids.sort_unstable();
        } else {
            scene.doc.query_visible_images(view, &mut img_ids);
        }
        self.img_verts_scratch.clear();
        let push_image = |img: &CanvasImage,
                          verts: &mut Vec<ImageVertex>,
                          draws: &mut Vec<(u64, Range<u32>)>| {
            let corners = img.corners();
            let rel = |p: DVec2| {
                let r = p - origin;
                [r.x as f32, r.y as f32]
            };
            let nw = ImageVertex { world_rel: rel(corners[0]), uv: [0.0, 0.0] };
            let ne = ImageVertex { world_rel: rel(corners[1]), uv: [1.0, 0.0] };
            let se = ImageVertex { world_rel: rel(corners[2]), uv: [1.0, 1.0] };
            let sw = ImageVertex { world_rel: rel(corners[3]), uv: [0.0, 1.0] };
            let start = verts.len() as u32;
            verts.extend_from_slice(&[nw, ne, se, nw, se, sw]);
            draws.push((img.data.asset_id, start..start + 6));
        };
        for &id in &img_ids {
            if scene.hidden_ids.contains(&id) {
                continue;
            }
            if let Some(img) = scene.doc.image(id) {
                self.image_cache.ensure_uploaded(
                    &self.device,
                    &self.queue,
                    &self.image_tex_layout,
                    &img.data,
                );
                push_image(img, &mut self.img_verts_scratch, &mut lists.images);
            }
        }
        for img in scene.preview_images {
            self.image_cache.ensure_uploaded(
                &self.device,
                &self.queue,
                &self.image_tex_layout,
                &img.data,
            );
            push_image(img, &mut self.img_verts_scratch, &mut lists.images);
        }
        self.visible_images_scratch = img_ids;
        self.image_cache.evict_to_budget();

        if !self.img_verts_scratch.is_empty() {
            if self.img_verts_scratch.len() > self.image_vertex_cap {
                self.image_vertex_cap = self.img_verts_scratch.len().next_power_of_two();
                self.image_vertex_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("etch_image_vertices"),
                    size: (self.image_vertex_cap * std::mem::size_of::<ImageVertex>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            self.queue.write_buffer(
                &self.image_vertex_buffer,
                0,
                bytemuck::cast_slice(&self.img_verts_scratch),
            );
        }

        let visible_images = lists.images.len();
        let (cached_textures, image_vram_bytes) = self.image_cache.stats();
        let ink_vram_bytes = self.ink_pen.vram_bytes()
            + self.ink_highlight.vram_bytes()
            + self.ink_live_pen.vram_bytes()
            + self.ink_live_highlight.vram_bytes();
        self.stats = InkStats {
            visible_strokes,
            visible_images,
            draw_calls: lists.pen.len()
                + lists.highlight.len()
                + visible_images
                + usize::from(lists.live_pen.is_some())
                + usize::from(lists.live_highlight.is_some()),
            gpu_points: self.ink_pen.point_count() + self.ink_highlight.point_count(),
            ink_vram_bytes,
            image_vram_bytes,
            cached_textures,
        };
        self.draw_lists = lists;
    }

    fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        paint_jobs: &[egui::ClippedPrimitive],
        screen_descriptor: &ScreenDescriptor,
    ) {
        let lists = &self.draw_lists;
        let live_hl = lists.live_highlight.clone();
        let live_pen = lists.live_pen.clone();
        let highlight_active = !lists.highlight.is_empty() || live_hl.is_some();

        // Pass 1: highlighter strokes → offscreen layer (MAX blend, no double-darkening).
        if highlight_active {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("etch_highlight_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.highlight_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.highlight_pipeline);
            pass.set_bind_group(0, &self.stroke_bind_group, &[]);
            if !lists.highlight.is_empty() {
                pass.set_bind_group(1, self.ink_highlight.bind_group(), &[]);
                for r in &lists.highlight {
                    pass.draw(0..6, r.clone());
                }
            }
            if let Some(r) = live_hl {
                pass.set_bind_group(1, self.ink_live_highlight.bind_group(), &[]);
                pass.draw(0..6, r);
            }
        }

        // Pass 2: canvas + grid → highlighter composite → ink → HUD.
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("etch_main_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass = pass.forget_lifetime();

        pass.set_pipeline(&self.grid_pipeline);
        pass.set_bind_group(0, &self.grid_bind_group, &[]);
        pass.draw(0..3, 0..1);

        if !lists.images.is_empty() {
            pass.set_pipeline(&self.image_pipeline);
            pass.set_bind_group(0, &self.image_uniform_bind_group, &[]);
            pass.set_vertex_buffer(0, self.image_vertex_buffer.slice(..));
            for (asset_id, range) in &lists.images {
                if let Some(bg) = self.image_cache.bind_group(*asset_id) {
                    pass.set_bind_group(1, bg, &[]);
                    pass.draw(range.clone(), 0..1);
                }
            }
        }

        if highlight_active {
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.composite_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        if !lists.pen.is_empty() || live_pen.is_some() {
            pass.set_pipeline(&self.pen_pipeline);
            pass.set_bind_group(0, &self.stroke_bind_group, &[]);
            if !lists.pen.is_empty() {
                pass.set_bind_group(1, self.ink_pen.bind_group(), &[]);
                for r in &lists.pen {
                    pass.draw(0..6, r.clone());
                }
            }
            if let Some(r) = live_pen {
                pass.set_bind_group(1, self.ink_live_pen.bind_group(), &[]);
                pass.draw(0..6, r);
            }
        }

        self.egui_renderer
            .render(&mut pass, paint_jobs, screen_descriptor);
    }

    /// Uploads egui texture deltas immediately; returns textures to free after submission.
    fn apply_egui_textures(&mut self, full_output: &mut egui::FullOutput) -> Vec<egui::TextureId> {
        for (id, image_deltas) in full_output.textures_delta.set.drain() {
            for image_delta in &image_deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, id, image_delta);
            }
        }
        let free: Vec<_> = full_output.textures_delta.free.drain().collect();
        full_output.textures_delta.clear();
        free
    }

    fn render_frame_to(
        &mut self,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
        scene: &Scene,
        egui_ctx: &egui::Context,
        full_output: egui::FullOutput,
        extra: impl FnOnce(&mut wgpu::CommandEncoder),
    ) {
        self.prepare(scene);

        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: scene.scale_factor as f32,
        };
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("etch_frame_encoder"),
            });
        let egui_cmd_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        self.encode(&mut encoder, target, &paint_jobs, &screen_descriptor);
        extra(&mut encoder);

        self.queue.submit(
            egui_cmd_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
    }

    pub fn render(
        &mut self,
        scene: &Scene,
        egui_ctx: &egui::Context,
        mut full_output: egui::FullOutput,
    ) -> Result<(), wgpu::CurrentSurfaceTexture> {
        let textures_to_free = self.apply_egui_textures(&mut full_output);
        let free_all = |r: &mut Self| {
            for id in &textures_to_free {
                r.egui_renderer.free_texture(id);
            }
        };

        if self.size.0 == 0 || self.size.1 == 0 {
            free_all(self);
            return Ok(());
        }

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            other => {
                free_all(self);
                return Err(other);
            }
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let (w, h) = (self.config.width, self.config.height);
        self.render_frame_to(&view, w, h, scene, egui_ctx, full_output, |_| {});
        self.queue.present(output);

        free_all(self);
        Ok(())
    }

    /// UI-only presentation path (e.g. `AppView::Gallery`), skipping canvas sync, culling,
    /// grid, images, highlighter, and stroke passes beneath opaque panels.
    pub fn render_ui_only(
        &mut self,
        scale_factor: f64,
        clear_rgb: [f64; 3],
        egui_ctx: &egui::Context,
        mut full_output: egui::FullOutput,
    ) -> Result<(), wgpu::CurrentSurfaceTexture> {
        let textures_to_free = self.apply_egui_textures(&mut full_output);
        let free_all = |r: &mut Self| {
            for id in &textures_to_free {
                r.egui_renderer.free_texture(id);
            }
        };

        if self.size.0 == 0 || self.size.1 == 0 {
            free_all(self);
            return Ok(());
        }

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            other => {
                free_all(self);
                return Err(other);
            }
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let (w, h) = (self.config.width, self.config.height);
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: scale_factor as f32,
        };
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("etch_ui_only_encoder"),
            });
        let egui_cmd_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("etch_ui_only_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear_rgb[0],
                            g: clear_rgb[1],
                            b: clear_rgb[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            self.egui_renderer
                .render(&mut pass, &paint_jobs, &screen_descriptor);
        }

        self.queue.submit(
            egui_cmd_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.queue.present(output);

        free_all(self);
        Ok(())
    }

    /// Renders one HUD-free frame to a reused offscreen target and waits for GPU completion,
    /// measuring pure CPU+GPU frame time without VSync or swapchain overhead.
    #[allow(dead_code)]
    pub fn benchmark_frame(&mut self, scene: &Scene) -> std::time::Duration {
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);
        let needs_alloc = !matches!(self.bench_target, Some((w, h, _)) if w == width && h == height);
        if needs_alloc {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("etch_bench_tex"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.bench_target = Some((width, height, view));
        }
        let view = self
            .bench_target
            .as_ref()
            .expect("bench_target initialized")
            .2
            .clone();

        let start = std::time::Instant::now();
        self.prepare(scene);
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: scene.scale_factor.max(1.0) as f32,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("etch_bench_encoder"),
            });
        self.encode(&mut encoder, &view, &[], &screen_descriptor);
        self.queue.submit(std::iter::once(encoder.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        start.elapsed()
    }

    /// Renders the exact current frame to an offscreen GPU texture and saves it as a PNG.
    /// Used for automated visual verification (`--screenshot <path>`) and later for export/thumbnails.
    pub fn render_to_png(
        &mut self,
        path: &std::path::Path,
        scene: &Scene,
        egui_ctx: &egui::Context,
        mut full_output: egui::FullOutput,
    ) -> Result<(), String> {
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);
        let textures_to_free = self.apply_egui_textures(&mut full_output);

        let offscreen = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("etch_screenshot_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = offscreen.create_view(&wgpu::TextureViewDescriptor::default());

        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("etch_screenshot_readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.render_frame_to(&view, width, height, scene, egui_ctx, full_output, |encoder| {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &offscreen,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bytes_per_row),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        });

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{e:?}"))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("{e:?}"))?;
        let is_bgra = matches!(
            self.config.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let row_bytes = &data[start..start + unpadded_bytes_per_row as usize];
            if is_bgra {
                for px in row_bytes.chunks_exact(4) {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
                }
            } else {
                for px in row_bytes.chunks_exact(4) {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        drop(data);
        readback.unmap();

        for id in textures_to_free {
            self.egui_renderer.free_texture(&id);
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut png_encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
        png_encoder.set_color(png::ColorType::Rgba);
        png_encoder.set_depth(png::BitDepth::Eight);
        let mut writer = png_encoder.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(&rgba).map_err(|e| e.to_string())?;

        Ok(())
    }

    /// Renders a clean, HUD-free high-resolution PNG of `bounds` (full canvas or current selection)
    /// using the exact GPU SDF ink, MAX-blended highlighter, and mipmapped image pipelines.
    #[allow(clippy::too_many_arguments)]
    pub fn export_canvas_png(
        &mut self,
        path: &std::path::Path,
        doc: &mut Document,
        bounds: Aabb,
        bg_rgb: [u8; 3],
        grid_enabled: bool,
        scale: f64,
        only_ids: Option<&HashSet<u64>>,
    ) -> Result<(u32, u32), String> {
        if bounds.is_empty() {
            return Err("Nothing to export (canvas is empty)".to_owned());
        }

        // Compute target pixel size with generous padding, clamped to GPU max texture dim (<= 4096).
        let max_dim = self.device.limits().max_texture_dimension_2d.min(4096) as f64;
        let pad_world = ((bounds.max - bounds.min).max_element() * 0.05).clamp(24.0, 200.0);
        let padded = bounds.expand(pad_world);
        let world_w = (padded.max.x - padded.min.x).max(64.0);
        let world_h = (padded.max.y - padded.min.y).max(64.0);

        let scale = scale.clamp(0.5, 4.0);
        let mut px_w = (world_w * scale).ceil();
        let mut px_h = (world_h * scale).ceil();
        let down = (max_dim / px_w).min(max_dim / px_h).min(1.0);
        px_w = (px_w * down).round().clamp(64.0, max_dim);
        px_h = (px_h * down).round().clamp(64.0, max_dim);
        let width = px_w as u32;
        let height = px_h as u32;

        let mut export_cam = Camera::new(width, height);
        export_cam.center = (padded.min + padded.max) * 0.5;
        export_cam.zoom = (px_w / world_w).min(px_h / world_h);

        self.sync_document(doc, &export_cam);

        let empty_hidden = HashSet::new();
        let scene = Scene {
            camera: &export_cam,
            scale_factor: scale.max(1.0),
            grid_enabled,
            bg_rgb,
            doc,
            live: None,
            hidden_ids: &empty_hidden,
            preview_strokes: &[],
            preview_images: &[],
        };

        // Temporarily swap highlight_view/composite_bind_group to match export dimensions.
        let (exp_hl_view, exp_comp_bg) =
            create_highlight_layer(&self.device, &self.composite_layout, width, height);
        let saved_hl_view = std::mem::replace(&mut self.highlight_view, exp_hl_view);
        let saved_comp_bg = std::mem::replace(&mut self.composite_bind_group, exp_comp_bg);

        let offscreen = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("etch_export_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = offscreen.create_view(&wgpu::TextureViewDescriptor::default());

        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("etch_export_readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.prepare_with_filter(&scene, only_ids);
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("etch_export_encoder"),
            });
        self.encode(&mut encoder, &view, &[], &screen_descriptor);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &offscreen,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        // Restore live swapchain highlight layer immediately.
        self.highlight_view = saved_hl_view;
        self.composite_bind_group = saved_comp_bg;

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{e:?}"))?;

        let data = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;
        let is_bgra = matches!(
            self.config.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let row_bytes = &data[start..start + unpadded_bytes_per_row as usize];
            if is_bgra {
                for px in row_bytes.chunks_exact(4) {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
                }
            } else {
                for px in row_bytes.chunks_exact(4) {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        drop(data);
        readback.unmap();

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut png_encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
        png_encoder.set_color(png::ColorType::Rgba);
        png_encoder.set_depth(png::BitDepth::Eight);
        let mut writer = png_encoder.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(&rgba).map_err(|e| e.to_string())?;

        Ok((width, height))
    }
}

fn uniform_layout(device: &wgpu::Device, label: &str, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_highlight_layer(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    width: u32,
    height: u32,
) -> (wgpu::TextureView, wgpu::BindGroup) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("etch_highlight_layer"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HIGHLIGHT_LAYER_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("etch_composite_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
    (view, bind_group)
}
