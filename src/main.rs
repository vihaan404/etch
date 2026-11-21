mod app;
mod camera;
mod renderer;

use winit::event_loop::{ControlFlow, EventLoop};

use crate::app::EtchApp;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut screenshot_path = None;
    while let Some(arg) = args.next() {
        if arg == "--screenshot" {
            screenshot_path = args.next().map(std::path::PathBuf::from);
        }
    }

    let event_loop = EventLoop::new().expect("failed to create event loop");
    // Event-driven: zero idle CPU/GPU usage when you aren't moving the pen,
    // instant sub-frame redraw on every pointer/scroll/key event.
    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = EtchApp::new(screenshot_path);
    event_loop.run_app(&mut app).expect("event loop error");
}
