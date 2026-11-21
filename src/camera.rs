use glam::DVec2;

use crate::ink::Aabb;

/// Minimum zoom level (2% — lets you inspect huge GATE mindmaps at a glance).
pub const MIN_ZOOM: f64 = 0.02;
/// Maximum zoom level (2000% — crisp detail for tiny subscripts & formulas).
pub const MAX_ZOOM: f64 = 20.0;

/// 64-bit world-space camera for an infinite 2D canvas.
///
/// Using `f64` on the CPU ensures zero floating-point jitter even when panning
/// millions of world units away from the origin or zooming to 2000%.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    /// World-space coordinates currently at the center of the viewport.
    pub center: DVec2,
    /// Scale factor in physical pixels per world unit (`1.0` = 100%).
    pub zoom: f64,
    /// Viewport dimensions in physical pixels.
    pub viewport: DVec2,
}

impl Camera {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            center: DVec2::ZERO,
            zoom: 1.0,
            viewport: DVec2::new(width.max(1) as f64, height.max(1) as f64),
        }
    }

    pub fn set_viewport(&mut self, width: u32, height: u32) {
        self.viewport = DVec2::new(width.max(1) as f64, height.max(1) as f64);
    }

    /// Converts a physical screen-space pixel coordinate (origin top-left)
    /// into a 64-bit world-space coordinate.
    #[inline]
    pub fn screen_to_world(&self, screen_px: DVec2) -> DVec2 {
        let half = self.viewport * 0.5;
        self.center + (screen_px - half) / self.zoom
    }

    /// Converts a 64-bit world-space coordinate into a physical screen-space
    /// pixel coordinate (origin top-left).
    #[inline]
    pub fn world_to_screen(&self, world: DVec2) -> DVec2 {
        let half = self.viewport * 0.5;
        (world - self.center) * self.zoom + half
    }

    /// Pans the canvas directly by a screen-space pixel delta (1:1 hand-drag feel).
    /// Dragging the cursor right (`delta_px.x > 0`) moves the canvas content right,
    /// which moves the camera center left.
    #[inline]
    pub fn pan_by_screen_delta(&mut self, delta_px: DVec2) {
        self.center -= delta_px / self.zoom;
    }

    /// Zooms by `factor` while keeping the world point under `anchor_screen_px`
    /// completely stationary on screen.
    pub fn zoom_at(&mut self, anchor_screen_px: DVec2, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let world_before = self.screen_to_world(anchor_screen_px);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let half = self.viewport * 0.5;
        // Solve: world_before == new_center + (anchor_screen_px - half) / new_zoom
        self.center = world_before - (anchor_screen_px - half) / self.zoom;
    }

    /// Resets the camera back to world origin `(0, 0)` at 100% zoom.
    pub fn reset(&mut self) {
        self.center = DVec2::ZERO;
        self.zoom = 1.0;
    }

    /// Fits `bounds` cleanly inside the viewport with `padding_frac` margin on each side.
    pub fn fit_bounds(&mut self, bounds: Aabb, padding_frac: f64) {
        if bounds.is_empty() {
            self.reset();
            return;
        }
        let size = bounds.max - bounds.min;
        let w = size.x.max(40.0);
        let h = size.y.max(40.0);
        let pad = padding_frac.clamp(0.0, 0.4);
        let avail_w = (self.viewport.x * (1.0 - 2.0 * pad)).max(1.0);
        let avail_h = (self.viewport.y * (1.0 - 2.0 * pad)).max(1.0);
        self.zoom = (avail_w / w).min(avail_h / h).clamp(MIN_ZOOM, MAX_ZOOM);
        self.center = (bounds.min + bounds.max) * 0.5;
    }

    /// Human-readable zoom percentage (e.g., `12.0` for 12%, `100.0` for 100%).
    #[inline]
    pub fn zoom_percent(&self) -> f64 {
        self.zoom * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_extreme_coords_and_zooms() {
        let mut cam = Camera::new(1920, 1080);
        cam.center = DVec2::new(12_345_678.25, -9_876_543.75);

        for &zoom in &[MIN_ZOOM, 0.12, 1.0, 5.5, MAX_ZOOM] {
            cam.zoom = zoom;
            let screen_pt = DVec2::new(413.5, 822.25);
            let world_pt = cam.screen_to_world(screen_pt);
            let back = cam.world_to_screen(world_pt);
            assert!(
                (back - screen_pt).length() < 1e-6,
                "roundtrip failed at zoom={zoom}: got {back:?}, expected {screen_pt:?}"
            );
        }
    }

    #[test]
    fn zoom_at_keeps_anchor_stationary() {
        let mut cam = Camera::new(1920, 1080);
        cam.center = DVec2::new(450.0, -320.0);
        cam.zoom = 0.75;

        let cursor = DVec2::new(1310.0, 290.0);
        let world_before = cam.screen_to_world(cursor);

        cam.zoom_at(cursor, 2.35);
        let world_after = cam.screen_to_world(cursor);

        assert!(
            (world_after - world_before).length() < 1e-9,
            "anchor drifted: before={world_before:?}, after={world_after:?}"
        );
    }

    #[test]
    fn pan_moves_world_point_by_exact_screen_delta() {
        let mut cam = Camera::new(1280, 720);
        cam.zoom = 0.25;

        let world_pt = DVec2::new(100.0, 200.0);
        let before = cam.world_to_screen(world_pt);

        let drag = DVec2::new(150.0, -80.0);
        cam.pan_by_screen_delta(drag);
        let after = cam.world_to_screen(world_pt);

        assert!(((after - before) - drag).length() < 1e-9);
    }

    #[test]
    fn zoom_clamps_to_bounds() {
        let mut cam = Camera::new(1280, 720);
        let center_px = DVec2::new(640.0, 360.0);

        cam.zoom_at(center_px, 1e-6);
        assert_eq!(cam.zoom, MIN_ZOOM);

        cam.zoom_at(center_px, 1e6);
        assert_eq!(cam.zoom, MAX_ZOOM);
    }

    #[test]
    fn fit_bounds_empty_resets_camera() {
        let mut cam = Camera::new(1440, 900);
        cam.center = DVec2::new(500.0, -300.0);
        cam.zoom = 2.5;
        cam.fit_bounds(Aabb::EMPTY, 0.08);
        assert_eq!(cam.center, DVec2::ZERO);
        assert_eq!(cam.zoom, 1.0);
    }

    #[test]
    fn fit_bounds_centers_and_fits_wide_and_tall_maps() {
        let mut cam = Camera::new(1440, 900);
        let wide = Aabb::from_corners(DVec2::new(-1000.0, -100.0), DVec2::new(2000.0, 300.0));
        cam.fit_bounds(wide, 0.1);
        assert_eq!(cam.center, DVec2::new(500.0, 100.0));
        assert!((MIN_ZOOM..=MAX_ZOOM).contains(&cam.zoom));
        for corner in [
            wide.min,
            DVec2::new(wide.max.x, wide.min.y),
            wide.max,
            DVec2::new(wide.min.x, wide.max.y),
        ] {
            let p = cam.world_to_screen(corner);
            assert!(p.x >= 1440.0 * 0.1 - 1e-6 && p.x <= 1440.0 * 0.9 + 1e-6);
            assert!(p.y >= 900.0 * 0.1 - 1e-6 && p.y <= 900.0 * 0.9 + 1e-6);
        }

        let tall = Aabb::from_corners(DVec2::new(-100.0, -1200.0), DVec2::new(100.0, 1200.0));
        cam.fit_bounds(tall, 0.08);
        assert_eq!(cam.center, DVec2::ZERO);
        let top = cam.world_to_screen(DVec2::new(0.0, -1200.0));
        let bot = cam.world_to_screen(DVec2::new(0.0, 1200.0));
        assert!(top.y >= 900.0 * 0.08 - 1e-6);
        assert!(bot.y <= 900.0 * 0.92 + 1e-6);
    }

    #[test]
    fn fit_bounds_single_point_does_not_explode_zoom() {
        let mut cam = Camera::new(1440, 900);
        let dot = Aabb::from_corners(DVec2::new(10.0, 20.0), DVec2::new(10.0, 20.0));
        cam.fit_bounds(dot, 0.1);
        assert_eq!(cam.center, DVec2::new(10.0, 20.0));
        assert!(cam.zoom <= MAX_ZOOM && (cam.zoom - 18.0).abs() < 1e-6);
    }
}
