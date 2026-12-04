//! Native Windows Ink (`WM_POINTER*`) pen handler.
//!
//! Why this exists:
//! `winit 0.30` intercepts `WM_POINTERDOWN/UPDATE/UP` and calls `GetPointerDeviceRects`
//! on every pen packet. For screenless tablet drivers (Huion, Wacom, XP-Pen),
//! `GetPointerDeviceRects` often returns `FALSE`, causing `winit` to silently drop every
//! pen event while STILL returning `0` (suppressing Windows' mouse fallback).
//!
//! By subclassing our window and handling `PT_PEN` directly:
//! - We read the full 200–300Hz `GetPointerPenInfoHistory` queue.
//! - We use sub-pixel himetric coordinates when `GetPointerDeviceRects` succeeds and
//!   automatically fall back to `ptPixelLocation` when it fails.
//! - Non-pen events (mouse, touch, keyboard) pass untouched to `winit`.

use crate::app::AppEvent;

#[cfg(not(windows))]
use winit::event_loop::EventLoopProxy;
#[cfg(not(windows))]
use winit::window::Window;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenPhase {
    Hover,
    Down,
    Move,
    Up,
    Cancel,
}

#[derive(Debug, Clone, Copy)]
pub struct PenEvent {
    pub id: u32,
    pub phase: PenPhase,
    /// Client-area physical pixels.
    pub x: f64,
    pub y: f64,
    /// Normalized pen pressure in `0.0..=1.0` (1.0 if unavailable).
    #[allow(dead_code)]
    pub pressure: f32,
    /// True if the pen's secondary (barrel) button is held.
    pub barrel: bool,
    /// Hardware QPC delta in seconds from the previous pen packet (falls back to wall-clock if None).
    pub dt_secs: Option<f64>,
}

#[cfg(not(windows))]
pub fn install(_window: &Window, _proxy: EventLoopProxy<AppEvent>) {}

#[cfg(not(windows))]
pub fn prepare_dark_window(_window: &Window) {}

#[cfg(windows)]
pub use imp::{install, prepare_dark_window};

#[cfg(windows)]
mod imp {
    use std::mem::MaybeUninit;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{
        BLACK_BRUSH, GetStockObject, InvalidateRect, ScreenToClient,
    };
    use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
    use windows_sys::Win32::UI::Input::Pointer::{
        GetPointerDeviceRects, GetPointerInfo, GetPointerPenInfo, GetPointerPenInfoHistory,
        POINTER_FLAG_CANCELED, POINTER_FLAG_DOWN, POINTER_FLAG_INCONTACT,
        POINTER_FLAG_SECONDBUTTON, POINTER_FLAG_UP, POINTER_INFO, POINTER_PEN_INFO,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallWindowProcW, GCLP_HBRBACKGROUND, GWLP_WNDPROC, PT_PEN, PT_TOUCH, PT_TOUCHPAD,
        SetClassLongPtrW, SetWindowLongPtrW, WM_INPUT, WM_MOUSEMOVE, WM_POINTERACTIVATE,
        WM_POINTERCAPTURECHANGED, WM_POINTERDOWN, WM_POINTERENTER, WM_POINTERLEAVE, WM_POINTERUP,
        WM_POINTERUPDATE, WNDPROC,
    };

    /// Windows DirectManipulation hit-test message sent on Precision Touchpad / touch contact.
    const DM_POINTERHITTEST: u32 = 0x0250;
    use winit::event_loop::EventLoopProxy;
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use winit::window::Window;

    use super::{AppEvent, PenEvent, PenPhase};

    struct HookState {
        orig_proc: WNDPROC,
        proxy: EventLoopProxy<AppEvent>,
        qpc_freq: f64,
        last_pen_qpc: AtomicU64,
    }

    // Etch has a single main window; OnceLock gives lock-free reads inside WndProc.
    static HOOK: OnceLock<HookState> = OnceLock::new();

    fn qpc_dt_secs(state: &HookState, perf_count: u64, reset: bool) -> Option<f64> {
        if perf_count == 0 || state.qpc_freq <= 0.0 {
            if reset {
                state.last_pen_qpc.store(0, Ordering::Relaxed);
            }
            return None;
        }
        let prev = state.last_pen_qpc.swap(perf_count, Ordering::Relaxed);
        if reset || prev == 0 || perf_count <= prev {
            return None;
        }
        let dt = (perf_count - prev) as f64 / state.qpc_freq;
        (dt.is_finite() && dt > 0.0 && dt < 0.5).then_some(dt)
    }

    /// Sets the window class background brush to pure black (`BLACK_BRUSH`) so Windows
    /// never paints a white flash during startup reveal, maximize, or rapid resize.
    pub fn prepare_dark_window(window: &Window) {
        let Ok(handle) = window.window_handle() else {
            return;
        };
        let RawWindowHandle::Win32(win32) = handle.as_raw() else {
            return;
        };
        let hwnd = win32.hwnd.get() as HWND;
        unsafe {
            let brush = GetStockObject(BLACK_BRUSH);
            if !brush.is_null() {
                SetClassLongPtrW(hwnd, GCLP_HBRBACKGROUND, brush as isize);
            }
        }
    }

    pub fn install(window: &Window, proxy: EventLoopProxy<AppEvent>) {
        let Ok(handle) = window.window_handle() else {
            return;
        };
        let RawWindowHandle::Win32(win32) = handle.as_raw() else {
            return;
        };
        let hwnd = win32.hwnd.get() as HWND;

        unsafe {
            let mut freq: i64 = 0;
            let qpc_freq = if QueryPerformanceFrequency(&mut freq) != 0 && freq > 0 {
                freq as f64
            } else {
                0.0
            };
            let prev = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, pen_wndproc as *const () as isize);
            if prev != 0 {
                let orig_proc: WNDPROC = std::mem::transmute(prev);
                let _ = HOOK.set(HookState {
                    orig_proc,
                    proxy,
                    qpc_freq,
                    last_pen_qpc: AtomicU64::new(0),
                });
            }
        }
    }

    fn pointer_to_client(hwnd: HWND, info: &POINTER_INFO) -> Option<(f64, f64)> {
        // Prefer sub-pixel himetric conversion when the tablet driver supports GetPointerDeviceRects.
        let mut dev_rect = MaybeUninit::<RECT>::uninit();
        let mut disp_rect = MaybeUninit::<RECT>::uninit();
        let ok = unsafe {
            GetPointerDeviceRects(
                info.sourceDevice,
                dev_rect.as_mut_ptr(),
                disp_rect.as_mut_ptr(),
            )
        };
        if ok != 0 {
            let dev = unsafe { dev_rect.assume_init() };
            let disp = unsafe { disp_rect.assume_init() };
            let dev_w = (dev.right - dev.left) as f64;
            let dev_h = (dev.bottom - dev.top) as f64;
            if dev_w > 0.0 && dev_h > 0.0 {
                let sx = disp.left as f64
                    + (info.ptHimetricLocation.x as f64 - dev.left as f64)
                        * ((disp.right - disp.left) as f64 / dev_w);
                let sy = disp.top as f64
                    + (info.ptHimetricLocation.y as f64 - dev.top as f64)
                        * ((disp.bottom - disp.top) as f64 / dev_h);
                let mut pt = POINT {
                    x: sx.floor() as i32,
                    y: sy.floor() as i32,
                };
                if unsafe { ScreenToClient(hwnd, &mut pt) } != 0 {
                    return Some((
                        pt.x as f64 + (sx - sx.floor()),
                        pt.y as f64 + (sy - sy.floor()),
                    ));
                }
            }
        }

        // Universal fallback (always works for Huion / virtual HID drivers).
        let mut pt = info.ptPixelLocation;
        if unsafe { ScreenToClient(hwnd, &mut pt) } != 0 {
            Some((pt.x as f64, pt.y as f64))
        } else {
            None
        }
    }

    fn classify_phase(msg: u32, flags: u32, is_latest: bool) -> PenPhase {
        if (flags & POINTER_FLAG_CANCELED) != 0 || (is_latest && msg == WM_POINTERCAPTURECHANGED) {
            PenPhase::Cancel
        } else if (flags & POINTER_FLAG_DOWN) != 0 || (is_latest && msg == WM_POINTERDOWN) {
            PenPhase::Down
        } else if (flags & POINTER_FLAG_UP) != 0 || (is_latest && msg == WM_POINTERUP) {
            PenPhase::Up
        } else if (flags & POINTER_FLAG_INCONTACT) != 0 {
            PenPhase::Move
        } else {
            PenPhase::Hover
        }
    }

    fn handle_pen_message(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        state: &HookState,
    ) -> bool {
        let pointer_id = (wparam & 0xFFFF) as u32;
        let mut info = MaybeUninit::<POINTER_INFO>::uninit();
        if unsafe { GetPointerInfo(pointer_id, info.as_mut_ptr()) } == 0 {
            return false;
        }
        let info = unsafe { info.assume_init() };
        if info.pointerType != PT_PEN {
            return false;
        }
        crate::raw_touchpad::notify_pen_activity();

        // Try to pull the full coalesced 200-300Hz history for this frame in a single wakeup.
        let mut count: u32 = 0;
        let has_history =
            unsafe { GetPointerPenInfoHistory(pointer_id, &mut count, std::ptr::null_mut()) } != 0
                && count > 0;

        if has_history {
            let mut history = vec![MaybeUninit::<POINTER_PEN_INFO>::uninit(); count as usize];
            if unsafe {
                GetPointerPenInfoHistory(
                    pointer_id,
                    &mut count,
                    history.as_mut_ptr() as *mut POINTER_PEN_INFO,
                )
            } != 0
                && count > 0
            {
                let entries = &history[..count as usize];
                let mut batch = Vec::with_capacity(entries.len());
                // History is returned newest-first; replay oldest-first.
                for (idx, raw) in entries.iter().rev().enumerate() {
                    let pen = unsafe { raw.assume_init() };
                    let is_latest = idx + 1 == entries.len();
                    if let Some((x, y)) = pointer_to_client(hwnd, &pen.pointerInfo) {
                        let flags = pen.pointerInfo.pointerFlags;
                        let phase = classify_phase(msg, flags, is_latest);
                        let pressure = if pen.pressure > 0 {
                            (pen.pressure as f32 / 1024.0).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let dt_secs = qpc_dt_secs(
                            state,
                            pen.pointerInfo.PerformanceCount,
                            phase == PenPhase::Down,
                        );
                        batch.push(PenEvent {
                            id: pointer_id,
                            phase,
                            x,
                            y,
                            pressure,
                            barrel: (flags & POINTER_FLAG_SECONDBUTTON) != 0,
                            dt_secs,
                        });
                    }
                }
                if batch.len() == 1 {
                    let _ = state.proxy.send_event(AppEvent::Pen(batch[0]));
                } else if !batch.is_empty() {
                    let _ = state.proxy.send_event(AppEvent::PenBatch(batch));
                }
                return true;
            }
        }

        // Single-packet fallback.
        let mut pen_info = MaybeUninit::<POINTER_PEN_INFO>::uninit();
        let (pinfo, pressure) = if unsafe { GetPointerPenInfo(pointer_id, pen_info.as_mut_ptr()) } != 0 {
            let pen = unsafe { pen_info.assume_init() };
            let p = if pen.pressure > 0 {
                (pen.pressure as f32 / 1024.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            (pen.pointerInfo, p)
        } else {
            (info, 1.0)
        };

        if let Some((x, y)) = pointer_to_client(hwnd, &pinfo) {
            let flags = pinfo.pointerFlags;
            let phase = classify_phase(msg, flags, true);
            let dt_secs = qpc_dt_secs(state, pinfo.PerformanceCount, phase == PenPhase::Down);
            let _ = state.proxy.send_event(AppEvent::Pen(PenEvent {
                id: pointer_id,
                phase,
                x,
                y,
                pressure,
                barrel: (flags & POINTER_FLAG_SECONDBUTTON) != 0,
                dt_secs,
            }));
        }
        true
    }

    fn is_pen_pointer(wparam: WPARAM) -> bool {
        let pointer_id = (wparam & 0xFFFF) as u32;
        let mut info = MaybeUninit::<POINTER_INFO>::uninit();
        if unsafe { GetPointerInfo(pointer_id, info.as_mut_ptr()) } == 0 {
            return false;
        }
        unsafe { info.assume_init() }.pointerType == PT_PEN
    }

    unsafe extern "system" fn pen_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let Some(state) = HOOK.get() else {
            return 0;
        };

        match msg {
            WM_INPUT => {
                if crate::raw_touchpad::on_wm_input(lparam) {
                    let _ = state.proxy.send_event(AppEvent::TouchpadInput);
                }
                // Fall through so DefWindowProc cleans up WM_INPUT properly.
            }
            WM_MOUSEMOVE => {
                crate::raw_touchpad::pin_cursor_if_touchpad_active();
            }
            WM_POINTERDOWN | WM_POINTERUPDATE | WM_POINTERUP | WM_POINTERCAPTURECHANGED => {
                if handle_pen_message(hwnd, msg, wparam, state) {
                    return 0;
                }
            }
            WM_POINTERENTER | WM_POINTERLEAVE | WM_POINTERACTIVATE => {
                // Swallow pen proximity/activation messages so DefWindowProc/DirectManipulation
                // does not abort an active touchpad pan/pinch gesture when the pen enters hover.
                if is_pen_pointer(wparam) {
                    return 0;
                }
            }
            DM_POINTERHITTEST => {
                let pointer_id = (wparam & 0xFFFF) as u32;
                let mut info = MaybeUninit::<POINTER_INFO>::uninit();
                if unsafe { GetPointerInfo(pointer_id, info.as_mut_ptr()) } != 0 {
                    let info = unsafe { info.assume_init() };
                    // Swallow PT_PEN hit-tests so DirectManipulation ignores pen proximity.
                    if info.pointerType == PT_PEN {
                        return 0;
                    }
                    // If Raw HID Precision Touchpad is streaming directly, skip DirectManipulation
                    // for PT_TOUCHPAD so we never double-pan (while keeping PT_TOUCH on DM).
                    if info.pointerType == PT_TOUCHPAD && crate::raw_touchpad::is_raw_hid_available()
                    {
                        return 0;
                    }
                    if (info.pointerType == PT_TOUCHPAD || info.pointerType == PT_TOUCH)
                        && crate::win_touchpad::on_dm_pointer_hittest(pointer_id)
                    {
                        unsafe {
                            InvalidateRect(hwnd, std::ptr::null(), 0);
                        }
                        return 0;
                    }
                }
            }
            _ => {}
        }

        unsafe { CallWindowProcW(state.orig_proc, hwnd, msg, wparam, lparam) }
    }
}
