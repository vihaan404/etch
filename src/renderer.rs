use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::ScreenDescriptor;
use glam::DVec2;
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::camera::Camera;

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
}

impl GridUniforms {
    fn from_camera(camera: &Camera, scale_factor: f64, grid_enabled: bool) -> Self {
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
        // Smoothstep curve for gentle visual fade.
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
        let origin_visible = origin_screen.x >= -margin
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
        }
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

    egui_renderer: egui_wgpu::Renderer,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        // Prefer native DX12 / Vulkan on Windows for minimum latency.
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

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("etch_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("failed to request wgpu device");

        let caps = surface.get_capabilities(&adapter);
        // Prefer standard non-sRGB or sRGB format supported by egui-wgpu cleanly.
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        // Mailbox gives ultra-low latency without tearing; fall back to Fifo (VSync).
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };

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

        // Grid shader & pipeline.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("etch_grid_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/grid.wgsl").into()),
        });

        let initial_uniforms = GridUniforms::zeroed();
        let grid_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("etch_grid_uniforms"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let grid_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("etch_grid_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let grid_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("etch_grid_bg"),
            layout: &grid_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: grid_uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("etch_grid_pipeline_layout"),
            bind_group_layouts: &[Some(&grid_bind_group_layout)],
            immediate_size: 0,
        });

        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("etch_grid_pipeline"),
            layout: Some(&grid_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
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
            egui_renderer,
        }
    }

    pub fn gpu_label(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend_name)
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
    }

    pub fn render(
        &mut self,
        camera: &Camera,
        scale_factor: f64,
        grid_enabled: bool,
        egui_ctx: &egui::Context,
        mut full_output: egui::FullOutput,
    ) -> Result<(), wgpu::CurrentSurfaceTexture> {
        // Always apply texture uploads immediately so font/UI atlas updates are never lost
        // even if the window is minimized or the swapchain needs reconfiguration.
        for (id, image_deltas) in full_output.textures_delta.set.drain() {
            for image_delta in &image_deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, id, image_delta);
            }
        }
        let textures_to_free: Vec<_> = full_output.textures_delta.free.drain().collect();
        full_output.textures_delta.clear();

        if self.size.0 == 0 || self.size.1 == 0 {
            for id in textures_to_free {
                self.egui_renderer.free_texture(&id);
            }
            return Ok(());
        }

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            other => {
                for id in textures_to_free {
                    self.egui_renderer.free_texture(&id);
                }
                return Err(other);
            }
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Update infinite dot-grid uniforms.
        let uniforms = GridUniforms::from_camera(camera, scale_factor, grid_enabled);
        self.queue
            .write_buffer(&self.grid_uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // Update egui vertex buffers.
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: scale_factor as f32,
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

        {
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("etch_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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

            let mut render_pass = render_pass.forget_lifetime();

            // 1. Pitch-black canvas + multi-scale GPU dot grid + origin anchor.
            render_pass.set_pipeline(&self.grid_pipeline);
            render_pass.set_bind_group(0, &self.grid_bind_group, &[]);
            render_pass.draw(0..3, 0..1);

            // 2. Minimal dark HUD & hover reticle.
            self.egui_renderer
                .render(&mut render_pass, &paint_jobs, &screen_descriptor);
        }

        self.queue.submit(
            egui_cmd_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.queue.present(output);

        for id in textures_to_free {
            self.egui_renderer.free_texture(&id);
        }

        Ok(())
    }

    /// Renders the exact current frame to an offscreen GPU texture and saves it as a PNG.
    /// Used for automated visual verification (`--screenshot <path>`) and later for export/thumbnails.
    pub fn render_to_png(
        &mut self,
        path: &std::path::Path,
        camera: &Camera,
        scale_factor: f64,
        grid_enabled: bool,
        egui_ctx: &egui::Context,
        mut full_output: egui::FullOutput,
    ) -> Result<(), String> {
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);

        for (id, image_deltas) in full_output.textures_delta.set.drain() {
            for image_delta in &image_deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, id, image_delta);
            }
        }
        let textures_to_free: Vec<_> = full_output.textures_delta.free.drain().collect();
        full_output.textures_delta.clear();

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

        let uniforms = GridUniforms::from_camera(camera, scale_factor, grid_enabled);
        self.queue
            .write_buffer(&self.grid_uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: scale_factor as f32,
        };
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("etch_screenshot_encoder"),
            });

        let egui_cmd_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        {
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("etch_screenshot_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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

            let mut render_pass = render_pass.forget_lifetime();
            render_pass.set_pipeline(&self.grid_pipeline);
            render_pass.set_bind_group(0, &self.grid_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
            self.egui_renderer
                .render(&mut render_pass, &paint_jobs, &screen_descriptor);
        }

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

        self.queue.submit(
            egui_cmd_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );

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
}
