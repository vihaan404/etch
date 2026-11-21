#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod camera;
mod document;
mod eraser;
mod gallery;
mod icon;
mod images;
mod ink;
mod raw_touchpad;
mod renderer;
mod selection;
mod shapes;
mod storage;
mod stroke_gpu;
mod ui;
mod win_pen;
mod win_touchpad;

use winit::event_loop::{ControlFlow, EventLoop};

use crate::app::{EtchApp, StartupOptions};
use crate::win_pen::PenEvent;

fn main() {
    // Flags (verification / stress testing):
    //   --screenshot <path.png>   render offscreen and save a PNG, then exit
    //   --demo                    load a small demo ink scene
    //   --stress <n>              load n generated handwriting-like strokes
    //   --zoom <percent>          initial zoom level
    let mut opts = StartupOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--screenshot" => opts.screenshot_path = args.next().map(std::path::PathBuf::from),
            "--demo" => opts.demo = true,
            "--demo-m2" => opts.demo_m2 = true,
            "--demo-m3" => opts.demo_m3 = true,
            "--wheel" => opts.wheel = Some(true),
            "--no-wheel" => opts.wheel = Some(false),
            "--color-picker" => opts.color_picker = true,
            "--collapsed" => opts.collapsed = true,
            "--fit" => opts.fit = true,
            "--bg" => opts.bg = args.next(),
            "--stress" => opts.stress = args.next().and_then(|n| n.parse().ok()).unwrap_or(50_000),
            "--stress-images" => {
                opts.stress_images = args.next().and_then(|n| n.parse().ok()).unwrap_or(50);
            }
            "--telemetry" => opts.show_telemetry = true,
            "--benchmark-stress" => opts.benchmark_stress = true,
            "--bench-out" => opts.bench_out = args.next().map(std::path::PathBuf::from),
            "--zoom" => opts.zoom_percent = args.next().and_then(|z| z.parse().ok()),
            "--library" => opts.library_root = args.next().map(std::path::PathBuf::from),
            "--gallery" => opts.start_in_gallery = true,
            "--demo-gallery" => opts.demo_gallery = true,
            "--open" => opts.open_path = args.next().map(std::path::PathBuf::from),
            "--export-png" => opts.export_png_path = args.next().map(std::path::PathBuf::from),
            _ => {}
        }
    }

    let event_loop = EventLoop::<PenEvent>::with_user_event()
        .build()
        .expect("failed to create event loop");
    // Event-driven: zero idle CPU/GPU usage when you aren't moving the pen,
    // instant sub-frame redraw on every pointer/scroll/key event.
    event_loop.set_control_flow(ControlFlow::Wait);

    let proxy = event_loop.create_proxy();
    let mut app = EtchApp::new(opts, proxy);
    event_loop.run_app(&mut app).expect("event loop error");
}
