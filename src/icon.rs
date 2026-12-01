const ICON_PNG: &[u8] = include_bytes!("../assets/etch_icon.png");

/// Decodes the embedded 256×256 Etch app icon into raw RGBA8 pixels `(width, height, rgba)`.
pub fn icon_rgba() -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory(ICON_PNG).ok()?.into_rgba8();
    let (w, h) = img.dimensions();
    Some((w, h, img.into_raw()))
}

/// Decodes the embedded 256×256 Etch app icon into a `winit` window/taskbar icon.
pub fn window_icon() -> Option<winit::window::Icon> {
    let (w, h, rgba) = icon_rgba()?;
    winit::window::Icon::from_rgba(rgba, w, h).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_window_icon_decodes() {
        assert!(window_icon().is_some());
    }
}
