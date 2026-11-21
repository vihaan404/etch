const ICON_PNG: &[u8] = include_bytes!("../assets/etch_icon.png");

/// Decodes the embedded 256×256 Etch app icon into a `winit` window/taskbar icon.
pub fn window_icon() -> Option<winit::window::Icon> {
    let img = image::load_from_memory(ICON_PNG).ok()?.into_rgba8();
    let (w, h) = img.dimensions();
    winit::window::Icon::from_rgba(img.into_raw(), w, h).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_window_icon_decodes() {
        assert!(window_icon().is_some());
    }
}
