//! Native Windows DirectManipulation (`IDirectManipulationManager`) touchpad controller.
//!
//! Why this exists:
//! When Windows converts a Precision Touchpad gesture into legacy `WM_MOUSEWHEEL` /
//! `WM_MOUSEHWHEEL` messages, the OS applies axis-locking ("scroll railing") that tethers
//! slightly diagonal swipes to pure X or pure Y until a break-out threshold is crossed, and
//! quantizes pinch-to-zoom into discrete `Ctrl + MouseWheel` ticks.
//!
//! By attaching Precision Touchpad contacts (`DM_POINTERHITTEST` -> `SetContact`) directly to
//! an `IDirectManipulationViewport` configured **without** `RAILS_X` / `RAILS_Y`:
//! - Diagonal two-finger swipes pan freely in true 2D from pixel 1 (zero axis-locking).
//! - Two-finger pinch-to-zoom is completely continuous, high-frequency, and simultaneous with pan.
//! - Smooth native inertia glides naturally after lifting fingers and drops back to 0% idle CPU.
//! - `PT_PEN` contacts are never intercepted, so Huion stylus input stays 100% untouched.

use glam::DVec2;

use crate::camera::Camera;

/// Pure 2D similarity transform (`scale`, `tx`, `ty`) tracked across DirectManipulation frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DmTransform {
    pub scale: f64,
    pub tx: f64,
    pub ty: f64,
}

impl DmTransform {
    pub const IDENTITY: Self = Self {
        scale: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    /// Constructs from DirectManipulation's 6-float row-major 3x2 matrix
    /// `[m11, m12, m21, m22, m31, m32]`.
    pub fn from_matrix(m: [f32; 6]) -> Self {
        let scale = (m[0] as f64).max(1e-4);
        Self {
            scale,
            tx: m[4] as f64,
            ty: m[5] as f64,
        }
    }
}

/// Applies the exact incremental screen-space delta between `prev` and `cur`
/// DirectManipulation transforms to `camera`.
///
/// Derivation:
/// Under DirectManipulation, a content point `p` maps to `s = S * p + T`.
/// Moving from `(S0, T0)` to `(S1, T1)` maps any screen point `s0` to:
///   `s1 = (S1 / S0) * s0 + (T1 - (S1 / S0) * T0)`
/// Applying `zoom_at(ZERO, d_scale)` followed by `pan_by_screen_delta(T1 - actual_d_scale * T0)`
/// reproduces this exact screen-space motion (simultaneous cursor-anchored pinch-zoom + free 2D
/// pan), and remains jump-free even if `camera.zoom` hits `MIN_ZOOM` or `MAX_ZOOM`.
#[allow(dead_code)]
pub fn apply_dm_delta(camera: &mut Camera, prev: DmTransform, cur: DmTransform) -> bool {
    apply_dm_delta_with_zoom(camera, prev, cur, DVec2::ZERO, true)
}

/// Applies the incremental DirectManipulation delta to `camera`. When `allow_zoom` is `false`,
/// zoom and its scale-induced translation around `anchor` are suppressed so a stationary
/// off-origin pinch neither zooms nor moves `camera.center`, while simultaneous panning still works.
pub fn apply_dm_delta_with_zoom(
    camera: &mut Camera,
    prev: DmTransform,
    cur: DmTransform,
    anchor: DVec2,
    allow_zoom: bool,
) -> bool {
    let dm_d_scale = cur.scale / prev.scale.max(1e-6);
    if !allow_zoom {
        // Under DirectManipulation, screen point `anchor` maps from `anchor` to
        // `dm_d_scale * anchor + (cur.T - dm_d_scale * prev.T)`.
        // Its net pan displacement is `(cur.T - dm_d_scale * prev.T) + (dm_d_scale - 1) * anchor`,
        // which cancels the scale-induced translation around `anchor` while preserving true pan.
        let pan_x = (cur.tx - prev.tx * dm_d_scale) + (dm_d_scale - 1.0) * anchor.x;
        let pan_y = (cur.ty - prev.ty * dm_d_scale) + (dm_d_scale - 1.0) * anchor.y;
        if pan_x.abs() < 1e-4 && pan_y.abs() < 1e-4 {
            return false;
        }
        camera.pan_by_screen_delta(DVec2::new(pan_x, pan_y));
        return true;
    }

    let raw_d_tx = cur.tx - prev.tx * dm_d_scale;
    let raw_d_ty = cur.ty - prev.ty * dm_d_scale;

    if (dm_d_scale - 1.0).abs() < 1e-6 && raw_d_tx.abs() < 1e-4 && raw_d_ty.abs() < 1e-4 {
        return false;
    }

    let old_zoom = camera.zoom;
    if (dm_d_scale - 1.0).abs() >= 1e-6 {
        camera.zoom_at(DVec2::ZERO, dm_d_scale);
    }
    let actual_d_scale = camera.zoom / old_zoom;

    let pan_x = cur.tx - prev.tx * actual_d_scale;
    let pan_y = cur.ty - prev.ty * actual_d_scale;
    if pan_x.abs() >= 1e-4 || pan_y.abs() >= 1e-4 {
        camera.pan_by_screen_delta(DVec2::new(pan_x, pan_y));
    }

    true
}

#[cfg(not(windows))]
mod imp {
    use glam::DVec2;
    use crate::camera::Camera;
    use winit::window::Window;

    pub struct TouchpadController;

    impl TouchpadController {
        pub fn new(_window: &Window) -> Option<Self> {
            None
        }
        pub fn resize(&mut self, _width: u32, _height: u32) {}
        pub fn update(&mut self, _camera: &mut Camera, _anchor: DVec2, _allow_zoom: bool) -> bool {
            false
        }
        pub fn is_active(&self) -> bool {
            false
        }
        pub fn reset(&mut self) {}
    }
}

#[cfg(windows)]
mod imp {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::Graphics::DirectManipulation::{
        DIRECTMANIPULATION_CONFIGURATION_INTERACTION, DIRECTMANIPULATION_CONFIGURATION_SCALING,
        DIRECTMANIPULATION_CONFIGURATION_SCALING_INERTIA,
        DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_INERTIA,
        DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_X,
        DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_Y, DIRECTMANIPULATION_INERTIA,
        DIRECTMANIPULATION_READY, DIRECTMANIPULATION_RUNNING, DIRECTMANIPULATION_STATUS,
        DIRECTMANIPULATION_VIEWPORT_OPTIONS_MANUALUPDATE, DirectManipulationManager,
        IDirectManipulationContent, IDirectManipulationManager,
        IDirectManipulationPrimaryContent, IDirectManipulationUpdateManager,
        IDirectManipulationViewport, IDirectManipulationViewportEventHandler,
        IDirectManipulationViewportEventHandler_Impl,
    };
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    };
    use windows_core::{Interface, Ref, Result as WinResult, implement};
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use winit::window::Window;

    use glam::DVec2;
    use super::{DmTransform, apply_dm_delta_with_zoom};
    use crate::camera::Camera;

    const IDENTITY_MATRIX: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    /// Huge virtual content rect so continuous panning never hits a viewport wall.
    const CONTENT_EXTENT: i32 = 100_000;

    /// Raw pointer to the active `IDirectManipulationViewport` (UI-thread-only COM object,
    /// accessed strictly from `WndProc` on the same UI thread).
    struct ActiveViewport {
        viewport_raw: usize,
    }

    static ACTIVE_VIEWPORT: Mutex<Option<ActiveViewport>> = Mutex::new(None);
    static CONTACT_PENDING: AtomicBool = AtomicBool::new(false);

    /// Called from `win_pen`'s `WndProc` when `DM_POINTERHITTEST` (`0x0250`) arrives for a
    /// Precision Touchpad (`PT_TOUCHPAD`) or touch (`PT_TOUCH`) contact.
    ///
    /// Attaches the contact to DirectManipulation and returns `true` so Windows routes the
    /// gesture directly into `IDirectManipulationViewport` without legacy scroll railing.
    pub fn on_dm_pointer_hittest(pointer_id: u32) -> bool {
        let Ok(guard) = ACTIVE_VIEWPORT.lock() else {
            return false;
        };
        let Some(active) = guard.as_ref() else {
            return false;
        };
        if active.viewport_raw == 0 {
            return false;
        }

        // SAFETY: `viewport_raw` is valid for the lifetime of `TouchpadController` on this UI
        // thread, and we borrow it without taking ownership.
        let ok = unsafe {
            let vp: &IDirectManipulationViewport =
                &*(&active.viewport_raw as *const usize as *const IDirectManipulationViewport);
            vp.SetContact(pointer_id).is_ok()
        };
        if ok {
            CONTACT_PENDING.store(true, Ordering::Release);
        }
        ok
    }

    struct SharedState {
        last_transform: DmTransform,
        latest_transform: DmTransform,
        has_pending_delta: bool,
        active: bool,
        needs_reset: bool,
        resetting: bool,
    }

    #[implement(IDirectManipulationViewportEventHandler)]
    struct ViewportHandler {
        state: Rc<RefCell<SharedState>>,
    }

    impl IDirectManipulationViewportEventHandler_Impl for ViewportHandler_Impl {
        fn OnViewportStatusChanged(
            &self,
            _viewport: Ref<IDirectManipulationViewport>,
            current: DIRECTMANIPULATION_STATUS,
            previous: DIRECTMANIPULATION_STATUS,
        ) -> WinResult<()> {
            let mut st = self.state.borrow_mut();
            let is_moving =
                current == DIRECTMANIPULATION_RUNNING || current == DIRECTMANIPULATION_INERTIA;
            st.active = is_moving;

            if current == DIRECTMANIPULATION_READY
                && (previous == DIRECTMANIPULATION_RUNNING
                    || previous == DIRECTMANIPULATION_INERTIA)
            {
                st.needs_reset = true;
            }
            Ok(())
        }

        fn OnViewportUpdated(&self, _viewport: Ref<IDirectManipulationViewport>) -> WinResult<()> {
            Ok(())
        }

        fn OnContentUpdated(
            &self,
            _viewport: Ref<IDirectManipulationViewport>,
            content: Ref<IDirectManipulationContent>,
        ) -> WinResult<()> {
            let mut st = self.state.borrow_mut();
            if st.resetting {
                return Ok(());
            }
            if let Some(content) = content.as_ref() {
                let mut mat = IDENTITY_MATRIX;
                if unsafe { content.GetContentTransform(&mut mat) }.is_ok() {
                    st.latest_transform = DmTransform::from_matrix(mat);
                    st.has_pending_delta = true;
                }
            }
            Ok(())
        }
    }

    pub struct TouchpadController {
        manager: IDirectManipulationManager,
        update_manager: IDirectManipulationUpdateManager,
        viewport: IDirectManipulationViewport,
        content: IDirectManipulationContent,
        hwnd: HWND,
        cookie: u32,
        state: Rc<RefCell<SharedState>>,
    }

    impl TouchpadController {
        pub fn new(window: &Window) -> Option<Self> {
            let handle = window.window_handle().ok()?;
            let RawWindowHandle::Win32(win32) = handle.as_raw() else {
                return None;
            };
            let hwnd = HWND(win32.hwnd.get() as *mut _);
            let size = window.inner_size();
            let width = size.width.max(1) as i32;
            let height = size.height.max(1) as i32;

            unsafe {
                // winit may have already initialized COM on this thread; ignore S_FALSE / RPC_E_CHANGED_MODE.
                let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);

                let manager: IDirectManipulationManager =
                    CoCreateInstance(&DirectManipulationManager, None, CLSCTX_INPROC_SERVER)
                        .ok()?;
                let update_manager: IDirectManipulationUpdateManager =
                    manager.GetUpdateManager().ok()?;
                let viewport: IDirectManipulationViewport =
                    manager.CreateViewport(None, hwnd).ok()?;

                // Free 2D pan + continuous pinch-zoom + smooth inertia — NO RAILS_X / RAILS_Y!
                let config = DIRECTMANIPULATION_CONFIGURATION_INTERACTION
                    | DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_X
                    | DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_Y
                    | DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_INERTIA
                    | DIRECTMANIPULATION_CONFIGURATION_SCALING
                    | DIRECTMANIPULATION_CONFIGURATION_SCALING_INERTIA;
                viewport.ActivateConfiguration(config).ok()?;
                viewport
                    .SetViewportOptions(DIRECTMANIPULATION_VIEWPORT_OPTIONS_MANUALUPDATE)
                    .ok()?;

                let vp_rect = RECT {
                    left: 0,
                    top: 0,
                    right: width,
                    bottom: height,
                };
                viewport.SetViewportRect(&vp_rect).ok()?;

                let content: IDirectManipulationContent = viewport.GetPrimaryContent().ok()?;
                let content_rect = RECT {
                    left: -CONTENT_EXTENT,
                    top: -CONTENT_EXTENT,
                    right: CONTENT_EXTENT,
                    bottom: CONTENT_EXTENT,
                };
                let _ = content.SetContentRect(&content_rect);
                let _ = content.SyncContentTransform(&IDENTITY_MATRIX);

                if let Ok(primary) = content.cast::<IDirectManipulationPrimaryContent>() {
                    // Wide zoom range so continuous pinch never stalls inside a single gesture.
                    let _ = primary.SetZoomBoundaries(0.01, 100.0);
                }

                let state = Rc::new(RefCell::new(SharedState {
                    last_transform: DmTransform::IDENTITY,
                    latest_transform: DmTransform::IDENTITY,
                    has_pending_delta: false,
                    active: false,
                    needs_reset: false,
                    resetting: false,
                }));

                let handler: IDirectManipulationViewportEventHandler = ViewportHandler {
                    state: state.clone(),
                }
                .into();
                let cookie = viewport.AddEventHandler(Some(hwnd), &handler).ok()?;

                viewport.Enable().ok()?;
                manager.Activate(hwnd).ok()?;

                if let Ok(mut guard) = ACTIVE_VIEWPORT.lock() {
                    *guard = Some(ActiveViewport {
                        viewport_raw: viewport.as_raw() as usize,
                    });
                }

                Some(Self {
                    manager,
                    update_manager,
                    viewport,
                    content,
                    hwnd,
                    cookie,
                    state,
                })
            }
        }

        pub fn resize(&mut self, width: u32, height: u32) {
            if width == 0 || height == 0 {
                return;
            }
            let rect = RECT {
                left: 0,
                top: 0,
                right: width as i32,
                bottom: height as i32,
            };
            unsafe {
                let _ = self.viewport.SetViewportRect(&rect);
            }
        }

        /// Pumps DirectManipulation for the current frame and applies any 2D pan/zoom delta
        /// directly to `camera`. Returns `true` if the camera moved.
        pub fn update(&mut self, camera: &mut Camera, anchor: DVec2, allow_zoom: bool) -> bool {
            let had_contact = CONTACT_PENDING.swap(false, Ordering::AcqRel);
            if !had_contact && !self.state.borrow().active && !self.state.borrow().needs_reset {
                return false;
            }

            unsafe {
                let _ = self.update_manager.Update(None);
            }

            let mut moved = false;
            let needs_reset = {
                let mut st = self.state.borrow_mut();
                if st.has_pending_delta {
                    st.has_pending_delta = false;
                    let prev = st.last_transform;
                    let cur = st.latest_transform;
                    st.last_transform = cur;
                    moved = apply_dm_delta_with_zoom(camera, prev, cur, anchor, allow_zoom);
                }
                let r = st.needs_reset;
                st.needs_reset = false;
                r
            };

            // Reset virtual content transform back to identity once a gesture + inertia finishes
            // so infinite panning can never hit the virtual content rect boundary.
            if needs_reset {
                self.state.borrow_mut().resetting = true;
                unsafe {
                    let _ = self.content.SyncContentTransform(&IDENTITY_MATRIX);
                }
                let mut st = self.state.borrow_mut();
                st.last_transform = DmTransform::IDENTITY;
                st.latest_transform = DmTransform::IDENTITY;
                st.has_pending_delta = false;
                st.resetting = false;
            }

            moved
        }

        /// True while a touchpad gesture or its inertia tail is actively animating.
        pub fn is_active(&self) -> bool {
            self.state.borrow().active || CONTACT_PENDING.load(Ordering::Acquire)
        }

        pub fn reset(&mut self) {
            CONTACT_PENDING.store(false, Ordering::Release);
            let mut st = self.state.borrow_mut();
            st.active = false;
            st.has_pending_delta = false;
            st.needs_reset = true;
        }
    }

    impl Drop for TouchpadController {
        fn drop(&mut self) {
            if let Ok(mut guard) = ACTIVE_VIEWPORT.lock() {
                *guard = None;
            }
            unsafe {
                let _ = self.viewport.RemoveEventHandler(self.cookie);
                let _ = self.viewport.Abandon();
                let _ = self.manager.Deactivate(self.hwnd);
            }
        }
    }
}

pub use imp::TouchpadController;
#[cfg(windows)]
pub use imp::on_dm_pointer_hittest;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{MAX_ZOOM, MIN_ZOOM};

    #[test]
    fn dm_diagonal_pan_moves_camera_in_both_axes() {
        let mut cam = Camera::new(1440, 900);
        let world_pt = DVec2::new(120.0, -80.0);
        let before = cam.world_to_screen(world_pt);

        let prev = DmTransform::IDENTITY;
        let cur = DmTransform {
            scale: 1.0,
            tx: -42.5,
            ty: 17.25,
        };
        assert!(apply_dm_delta(&mut cam, prev, cur));

        let after = cam.world_to_screen(world_pt);
        let actual_delta = after - before;
        assert!((actual_delta - DVec2::new(-42.5, 17.25)).length() < 1e-6);
    }

    #[test]
    fn dm_pinch_zoom_keeps_cursor_anchor_stationary() {
        let mut cam = Camera::new(1440, 900);
        cam.center = DVec2::new(300.0, -150.0);
        cam.zoom = 0.8;

        // DirectManipulation pinch around cursor A = (900, 350) with scale S = 1.35
        // produces T = (1 - S) * A so screen point A stays fixed.
        let anchor = DVec2::new(900.0, 350.0);
        let world_before = cam.screen_to_world(anchor);

        let s1 = 1.35;
        let cur = DmTransform {
            scale: s1,
            tx: (1.0 - s1) * anchor.x,
            ty: (1.0 - s1) * anchor.y,
        };
        assert!(apply_dm_delta(&mut cam, DmTransform::IDENTITY, cur));

        let world_after = cam.screen_to_world(anchor);
        assert!(
            (world_after - world_before).length() < 1e-6,
            "pinch anchor drifted: before={world_before:?}, after={world_after:?}"
        );
        assert!((cam.zoom - 0.8 * s1).abs() < 1e-9);
    }

    #[test]
    fn dm_multi_frame_simultaneous_pan_and_zoom_matches_total_transform() {
        let mut cam = Camera::new(1440, 900);
        let world_pt = DVec2::new(50.0, 75.0);
        let s0 = cam.world_to_screen(world_pt);

        let frames = [
            DmTransform::IDENTITY,
            DmTransform {
                scale: 1.12,
                tx: -18.0,
                ty: 9.0,
            },
            DmTransform {
                scale: 1.28,
                tx: -45.0,
                ty: 24.5,
            },
            DmTransform {
                scale: 1.50,
                tx: -80.0,
                ty: 40.0,
            },
        ];

        for w in frames.windows(2) {
            apply_dm_delta(&mut cam, w[0], w[1]);
        }

        let final_t = *frames.last().unwrap();
        let expected = s0 * final_t.scale + DVec2::new(final_t.tx, final_t.ty);
        let actual = cam.world_to_screen(world_pt);
        assert!(
            (actual - expected).length() < 1e-5,
            "multi-frame drift: actual={actual:?}, expected={expected:?}"
        );
    }

    #[test]
    fn dm_clamped_zoom_does_not_jump_pan() {
        let mut cam = Camera::new(1440, 900);
        cam.zoom = MAX_ZOOM;
        let before = cam.center;

        // Try zooming further past MAX_ZOOM while also panning (+10, -20).
        let prev = DmTransform {
            scale: 1.0,
            tx: 0.0,
            ty: 0.0,
        };
        let cur = DmTransform {
            scale: 1.5,
            tx: 10.0,
            ty: -20.0,
        };
        apply_dm_delta(&mut cam, prev, cur);

        assert_eq!(cam.zoom, MAX_ZOOM);
        // Should pan cleanly by (10, -20) / MAX_ZOOM with zero scale jump.
        let expected_center = before - DVec2::new(10.0, -20.0) / MAX_ZOOM;
        assert!((cam.center - expected_center).length() < 1e-9);

        cam.zoom = MIN_ZOOM;
        assert_eq!(cam.zoom, MIN_ZOOM);
    }

    #[test]
    fn dm_zoom_locked_does_not_zoom_or_jump_center() {
        let mut cam = Camera::new(1440, 900);
        cam.center = DVec2::new(100.0, 200.0);
        cam.zoom = 1.25;

        let prev = DmTransform::IDENTITY;
        let cur = DmTransform {
            scale: 1.4,
            tx: 0.0,
            ty: 0.0,
        };
        assert!(!apply_dm_delta_with_zoom(&mut cam, prev, cur, DVec2::ZERO, false));
        assert_eq!(cam.zoom, 1.25);
        assert_eq!(cam.center, DVec2::new(100.0, 200.0));
    }

    #[test]
    fn dm_zoom_locked_off_origin_stationary_pinch_keeps_center_fixed() {
        let mut cam = Camera::new(1440, 900);
        cam.center = DVec2::new(300.0, -150.0);
        cam.zoom = 0.8;

        // Stationary pinch around off-origin anchor A = (900, 350) produces nonzero (tx, ty) = (1 - S) * A.
        let anchor = DVec2::new(900.0, 350.0);
        let s1 = 1.35;
        let f1 = DmTransform {
            scale: s1,
            tx: (1.0 - s1) * anchor.x,
            ty: (1.0 - s1) * anchor.y,
        };
        assert!(!apply_dm_delta_with_zoom(&mut cam, DmTransform::IDENTITY, f1, anchor, false));
        assert_eq!(cam.zoom, 0.8);
        assert_eq!(cam.center, DVec2::new(300.0, -150.0));

        // Second frame of the same stationary pinch (S1 -> S2) must also keep center fixed.
        let s2 = 1.75;
        let f2 = DmTransform {
            scale: s2,
            tx: (1.0 - s2) * anchor.x,
            ty: (1.0 - s2) * anchor.y,
        };
        assert!(!apply_dm_delta_with_zoom(&mut cam, f1, f2, anchor, false));
        assert_eq!(cam.zoom, 0.8);
        assert_eq!(cam.center, DVec2::new(300.0, -150.0));

        // Simultaneous pinch + pan (+24, -16) under zoom_locked still pans by exact (+24, -16) without zooming.
        let s3 = 2.0;
        let dm_d_scale = s3 / s2;
        let pan = DVec2::new(24.0, -16.0);
        let f3 = DmTransform {
            scale: s3,
            tx: f2.tx * dm_d_scale + (1.0 - dm_d_scale) * anchor.x + pan.x,
            ty: f2.ty * dm_d_scale + (1.0 - dm_d_scale) * anchor.y + pan.y,
        };
        assert!(apply_dm_delta_with_zoom(&mut cam, f2, f3, anchor, false));
        assert_eq!(cam.zoom, 0.8);
        let expected_center = DVec2::new(300.0, -150.0) - pan / 0.8;
        assert!((cam.center - expected_center).length() < 1e-9);
    }
}
