//! Native Windows Raw Input HID Precision Touchpad (`WM_INPUT`, Usage Page `0x0D` / Usage `0x05`).
//!
//! Why this exists:
//! Even with Windows DirectManipulation, the Windows kernel (`win32k`) aborts an active touchpad
//! manipulation session the instant a `PT_PEN` digitizer (like a screenless Huion tablet) enters
//! hover proximity.
//!
//! Reading Precision Touchpad HID reports directly via `WM_INPUT` operates **below** Windows'
//! shared-cursor and pointer-arbitration layers:
//! - Left hand on laptop touchpad (2-finger free-2D pan + continuous pinch-zoom) and right hand
//!   on Huion pen (hovering or even drawing!) work **100% simultaneously**.
//! - Zero OS axis-locking ("scroll railing") on diagonal swipes.
//! - True continuous pinch-to-zoom anchored right at the cursor / Huion pen tip.
//! - Smooth iPad-like inertia when lifting fingers, dropping back to 0% idle CPU when settled.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use glam::DVec2;

use crate::camera::Camera;

/// A single finger contact in aspect-corrected normalized touchpad coordinates:
/// `x` in `0..=aspect`, `y` in `0..=1.0` (so 1 unit in X equals 1 unit in Y physically).
#[derive(Debug, Clone, Copy)]
pub struct TouchContact {
    pub id: u32,
    pub pos: DVec2,
}

/// Discrete gesture actions emitted by `TwoFingerTracker` (e.g. iPad-style multi-finger taps
/// in Touchscreen Pad mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchpadAction {
    Undo,
    Redo,
}

/// Output delta produced by `TwoFingerTracker` for a single frame.
#[derive(Debug, Clone, Copy)]
pub struct TouchpadDelta {
    pub pan_px: DVec2,
    pub zoom_factor: f64,
    pub action: Option<TouchpadAction>,
}

impl Default for TouchpadDelta {
    fn default() -> Self {
        Self::NONE
    }
}

impl TouchpadDelta {
    pub const NONE: Self = Self {
        pan_px: DVec2::ZERO,
        zoom_factor: 1.0,
        action: None,
    };

    pub fn is_nonzero(&self) -> bool {
        self.pan_px.length_squared() > 1e-6 || (self.zoom_factor - 1.0).abs() > 1e-6
    }
}

/// Result returned by `RawTouchpad::update` for a single render frame.
#[derive(Debug, Default)]
pub struct TouchpadUpdate {
    pub moved: bool,
    pub actions: Vec<TouchpadAction>,
}

/// Tracks a single continuous touch cycle (`0 -> >=1 -> 0` fingers) for iPad/Procreate-style
/// 2-finger tap (Undo) and 3-finger tap (Redo) recognition.
struct TapSession {
    started_at: Instant,
    max_fingers: usize,
    origins: Vec<(u32, DVec2)>,
    max_travel: f64,
    invalidated: bool,
}

impl TapSession {
    fn new(now: Instant, contacts: &[TouchContact]) -> Self {
        let mut origins = Vec::with_capacity(contacts.len().max(4));
        for c in contacts {
            origins.push((c.id, c.pos));
        }
        Self {
            started_at: now,
            max_fingers: contacts.len(),
            origins,
            max_travel: 0.0,
            invalidated: contacts.len() >= 4,
        }
    }

    fn update(&mut self, now: Instant, contacts: &[TouchContact], max_dur: Duration, max_travel: f64) {
        self.max_fingers = self.max_fingers.max(contacts.len());
        if self.max_fingers >= 4 || now.duration_since(self.started_at) > max_dur {
            self.invalidated = true;
        }
        for c in contacts {
            if let Some(&(_, origin)) = self.origins.iter().find(|&&(id, _)| id == c.id) {
                let travel = (c.pos - origin).length();
                if travel > self.max_travel {
                    self.max_travel = travel;
                }
            } else {
                self.origins.push((c.id, c.pos));
            }
        }
        if self.max_travel > max_travel {
            self.invalidated = true;
        }
    }

    fn resolve_on_lift(self, now: Instant, max_dur: Duration, max_travel: f64) -> Option<TouchpadAction> {
        if self.invalidated
            || now.duration_since(self.started_at) > max_dur
            || self.max_travel > max_travel
        {
            return None;
        }
        match self.max_fingers {
            2 => Some(TouchpadAction::Undo),
            3 => Some(TouchpadAction::Redo),
            _ => None,
        }
    }
}

/// Pure touchpad gesture tracker with zero axis-locking, continuous pinch-to-zoom,
/// consistent soft-capped inertia, and optional Touchscreen Pad mode (1-finger panning +
/// 2-finger tap Undo / 3-finger tap Redo).
pub struct TwoFingerTracker {
    touchscreen_mode: bool,
    prev_contacts: Option<[TouchContact; 2]>,
    initial_dist: f64,
    pinch_unlocked: bool,
    prev_single: Option<TouchContact>,
    single_origin: Option<DVec2>,
    single_pan_unlocked: bool,
    last_single_time: Option<Instant>,
    last_any_contact_time: Option<Instant>,
    /// Brief settle cooldown after stepping down from >=2 fingers to 1 finger so staggered
    /// 2-finger lift-off preserves pan inertia and never causes a post-pinch jump.
    single_cooldown_until: Option<Instant>,
    tap_session: Option<TapSession>,
    /// Rolling window of recent `(timestamp, pan_delta_px)` samples for rock-solid release velocity
    /// that is immune to single-packet `dt` spikes or capacitive lift-off glitches.
    recent_samples: VecDeque<(Instant, DVec2)>,
    /// Active post-release glide velocity in physical pixels/sec.
    velocity_px: DVec2,
    last_two_finger_time: Option<Instant>,
    inertia_active: bool,
    last_inertia_time: Option<Instant>,
}

impl TwoFingerTracker {
    /// Physical pixels moved on screen per 1.0 touchpad-height swipe (at 100% DPI).
    const PAN_GAIN_BASE: f64 = 1250.0;
    /// Fractional finger-distance change required before unlocking pinch-to-zoom
    /// (prevents tiny accidental zoom wobble during pure 2-finger panning).
    const PINCH_UNLOCK_THRESHOLD: f64 = 0.035;
    /// Tiny 1-finger movement deadzone (in normalized touchpad-height units, ~3px at 100% DPI)
    /// so staggered 2-finger / 3-finger tap landings never wiggle the canvas.
    const SINGLE_PAN_DEADZONE: f64 = 0.0025;
    /// Maximum duration from first finger touch-down to final finger lift-off for a tap gesture.
    const TAP_MAX_DURATION: Duration = Duration::from_millis(280);
    /// Maximum per-finger displacement (normalized touchpad-height units, ~3.5mm) for a tap.
    const TAP_MAX_TRAVEL: f64 = 0.045;
    /// Cooldown after transitioning from >=2 fingers down to 1 finger before 1-finger pan re-engages.
    const DOWNSHIFT_COOLDOWN: Duration = Duration::from_millis(90);
    /// Sliding window used to compute consistent release velocity.
    const VELOCITY_WINDOW: Duration = Duration::from_millis(65);
    /// If fingers paused for longer than this before lifting, release cleanly with zero glide.
    const RELEASE_STALE_LIMIT: Duration = Duration::from_millis(55);
    /// If two consecutive gesture packets are separated by more than this, treat the new
    /// packet as a fresh touch-down so stale coordinates can never cause a jump.
    const GESTURE_GAP_LIMIT: Duration = Duration::from_millis(120);
    /// Smooth exponential decay rate (`total_glide_px ≈ speed / 11.5`).
    /// Gives a consistent, silky, slight settle (~40–120px) without flying across screens.
    const INERTIA_DECAY: f64 = 11.5;
    /// Smooth asymptotic speed cap (physical px/sec at 100% DPI) via `tanh`.
    const MAX_INERTIA_SPEED_BASE: f64 = 1400.0;
    const INERTIA_MIN_LAUNCH_SPEED: f64 = 65.0;
    const INERTIA_STOP_SPEED: f64 = 14.0;

    pub fn new() -> Self {
        Self {
            touchscreen_mode: false,
            prev_contacts: None,
            initial_dist: 0.0,
            pinch_unlocked: false,
            prev_single: None,
            single_origin: None,
            single_pan_unlocked: false,
            last_single_time: None,
            last_any_contact_time: None,
            single_cooldown_until: None,
            tap_session: None,
            recent_samples: VecDeque::with_capacity(16),
            velocity_px: DVec2::ZERO,
            last_two_finger_time: None,
            inertia_active: false,
            last_inertia_time: None,
        }
    }

    pub fn set_touchscreen_mode(&mut self, enabled: bool) {
        if self.touchscreen_mode != enabled {
            self.touchscreen_mode = enabled;
            self.reset();
        }
    }

    /// Cancels any active inertia glide (e.g. when the user starts drawing or touches down).
    pub fn stop_inertia(&mut self) {
        self.inertia_active = false;
        self.velocity_px = DVec2::ZERO;
        self.last_inertia_time = None;
    }

    fn clear_single_state(&mut self) {
        self.prev_single = None;
        self.single_origin = None;
        self.single_pan_unlocked = false;
        self.last_single_time = None;
    }

    fn clear_two_finger_state(&mut self) {
        self.prev_contacts = None;
        self.initial_dist = 0.0;
        self.pinch_unlocked = false;
        self.last_two_finger_time = None;
    }

    fn launch_inertia_if_fast(&mut self, now: Instant, scale_factor: f64) {
        let release_vel = self.compute_release_velocity(now, scale_factor);
        if release_vel.length() >= Self::INERTIA_MIN_LAUNCH_SPEED * 0.8 {
            self.velocity_px = release_vel;
            self.inertia_active = true;
            self.last_inertia_time = Some(now);
        } else {
            self.stop_inertia();
        }
    }

    /// Resets all active contact, tap, and inertia state (e.g. when the window loses focus).
    pub fn reset(&mut self) {
        self.clear_two_finger_state();
        self.clear_single_state();
        self.last_any_contact_time = None;
        self.single_cooldown_until = None;
        self.tap_session = None;
        self.recent_samples.clear();
        self.stop_inertia();
    }

    /// Clears stale contact state if no packet has arrived within `GESTURE_GAP_LIMIT`.
    pub fn expire_stale_contacts(&mut self, now: Instant) {
        if self.prev_contacts.is_some()
            && self
                .last_two_finger_time
                .is_none_or(|t| now.duration_since(t) > Self::GESTURE_GAP_LIMIT)
        {
            self.clear_two_finger_state();
            self.recent_samples.clear();
        }
        if self.prev_single.is_some()
            && self
                .last_single_time
                .is_none_or(|t| now.duration_since(t) > Self::GESTURE_GAP_LIMIT)
        {
            self.clear_single_state();
            self.recent_samples.clear();
        }
        // Only clear `tap_session` when HID packets actually stopped arriving; while fingers are
        // still held down, keep the invalidated session alive so a long hold can never start a
        // fresh tap session mid-hold and falsely fire Undo/Redo on lift!
        if self.tap_session.is_some()
            && self
                .last_any_contact_time
                .is_none_or(|t| now.duration_since(t) > Self::GESTURE_GAP_LIMIT)
        {
            self.tap_session = None;
            self.last_any_contact_time = None;
        }
    }

    pub fn is_animating(&self) -> bool {
        self.inertia_active
    }

    /// Earliest deadline by which stationary/unterminated contacts should be expired without
    /// busy-rendering every frame while fingers rest on the pad.
    pub fn next_expiry_deadline(&self) -> Option<Instant> {
        let two = if self.prev_contacts.is_some() {
            self.last_two_finger_time
                .map(|t| t + Self::GESTURE_GAP_LIMIT)
        } else {
            None
        };
        let single = if self.prev_single.is_some() {
            self.last_single_time.map(|t| t + Self::GESTURE_GAP_LIMIT)
        } else {
            None
        };
        let tap = if self.tap_session.is_some() {
            self.last_any_contact_time
                .map(|t| t + Self::GESTURE_GAP_LIMIT)
        } else {
            None
        };
        [two, single, tap].into_iter().flatten().min()
    }

    fn compute_release_velocity(&self, now: Instant, scale_factor: f64) -> DVec2 {
        if self.recent_samples.is_empty() {
            return DVec2::ZERO;
        }
        // If the user paused their fingers before lifting, stop dead-still.
        let latest_ts = self.recent_samples.back().unwrap().0;
        if now.duration_since(latest_ts) > Self::RELEASE_STALE_LIMIT {
            return DVec2::ZERO;
        }

        // Drop the very last sample when we have >= 3 samples so a capacitive lift-off glitch
        // (one finger leaving 8–15ms before the other) can't spike or kill the glide.
        let usable_len = if self.recent_samples.len() >= 3 {
            self.recent_samples.len() - 1
        } else {
            self.recent_samples.len()
        };

        let first_ts = self.recent_samples[0].0;
        let last_ts = self.recent_samples[usable_len - 1].0;
        // Clamp denominator to >= 16ms so a 2-sample burst can never blow up velocity.
        let span_s = last_ts.duration_since(first_ts).as_secs_f64().max(0.016);

        let mut total_pan = DVec2::ZERO;
        for &(_, dp) in self.recent_samples.iter().take(usable_len) {
            total_pan += dp;
        }

        let raw_vel = total_pan / span_s;
        let raw_speed = raw_vel.length();
        if raw_speed < Self::INERTIA_MIN_LAUNCH_SPEED {
            return DVec2::ZERO;
        }

        // Smooth asymptotic soft-cap: slight, tactile glide even on a fast flick — never flies across screens.
        let max_speed = Self::MAX_INERTIA_SPEED_BASE * scale_factor.max(1.0);
        let capped_speed = max_speed * (raw_speed / max_speed).tanh();
        raw_vel * (capped_speed / raw_speed)
    }

    fn push_velocity_sample(&mut self, now: Instant, pan_px: DVec2) {
        self.recent_samples.push_back((now, pan_px));
        while let Some(&(ts, _)) = self.recent_samples.front() {
            if now.duration_since(ts) > Self::VELOCITY_WINDOW {
                self.recent_samples.pop_front();
            } else {
                break;
            }
        }
    }

    /// Feeds a complete finger snapshot from a touchpad HID frame.
    pub fn push_snapshot(
        &mut self,
        contacts: &[TouchContact],
        scale_factor: f64,
        now: Instant,
    ) -> TouchpadDelta {
        if !self.touchscreen_mode {
            return self.push_standard_snapshot(contacts, scale_factor, now);
        }
        self.push_touchscreen_snapshot(contacts, scale_factor, now)
    }

    /// Standard mode: pure 2-finger pan + pinch-zoom + inertia (1-finger stays normal OS cursor).
    fn push_standard_snapshot(
        &mut self,
        contacts: &[TouchContact],
        scale_factor: f64,
        now: Instant,
    ) -> TouchpadDelta {
        if contacts.len() != 2 {
            if self.prev_contacts.take().is_some() {
                if !self.pinch_unlocked {
                    self.launch_inertia_if_fast(now, scale_factor);
                } else {
                    self.stop_inertia();
                }
            }
            self.recent_samples.clear();
            self.clear_two_finger_state();
            return TouchpadDelta::NONE;
        }

        self.push_two_finger_pair([contacts[0], contacts[1]], scale_factor, now)
    }

    /// Touchscreen Pad mode: 1-finger pan + inertia, 2-finger pan/pinch, 2-finger tap Undo,
    /// 3-finger tap Redo.
    fn push_touchscreen_snapshot(
        &mut self,
        contacts: &[TouchContact],
        scale_factor: f64,
        now: Instant,
    ) -> TouchpadDelta {
        // Complete finger lift-off (`0` contacts): check for 2/3-finger tap or launch inertia.
        if contacts.is_empty() {
            let tap_action = self.tap_session.take().and_then(|s| {
                s.resolve_on_lift(now, Self::TAP_MAX_DURATION, Self::TAP_MAX_TRAVEL)
            });

            if tap_action.is_some() {
                self.clear_two_finger_state();
                self.clear_single_state();
                self.single_cooldown_until = None;
                self.recent_samples.clear();
                self.stop_inertia();
                return TouchpadDelta {
                    pan_px: DVec2::ZERO,
                    zoom_factor: 1.0,
                    action: tap_action,
                };
            }

            if self.prev_contacts.take().is_some() {
                if !self.pinch_unlocked {
                    self.launch_inertia_if_fast(now, scale_factor);
                } else {
                    self.stop_inertia();
                }
            } else if self.prev_single.take().is_some() && self.single_pan_unlocked {
                self.launch_inertia_if_fast(now, scale_factor);
            }

            self.clear_two_finger_state();
            self.clear_single_state();
            self.last_any_contact_time = None;
            self.single_cooldown_until = None;
            self.recent_samples.clear();
            return TouchpadDelta::NONE;
        }

        self.last_any_contact_time = Some(now);

        // Update multi-finger tap tracking for this continuous touch cycle.
        match self.tap_session.as_mut() {
            Some(session) => {
                session.update(now, contacts, Self::TAP_MAX_DURATION, Self::TAP_MAX_TRAVEL);
            }
            None => {
                self.tap_session = Some(TapSession::new(now, contacts));
            }
        }
        let saw_three_plus = self.tap_session.as_ref().is_some_and(|s| s.max_fingers >= 3);

        match contacts.len() {
            1 => {
                // Transitioning down from 2 fingers -> 1 finger: launch 2-finger inertia (if panning)
                // and guard briefly so staggered 2-finger lift-off doesn't cancel inertia or jump.
                if self.prev_contacts.take().is_some() {
                    if !saw_three_plus && !self.pinch_unlocked {
                        self.launch_inertia_if_fast(now, scale_factor);
                    } else {
                        self.stop_inertia();
                    }
                    self.recent_samples.clear();
                    self.clear_two_finger_state();
                    self.single_cooldown_until = Some(now + Self::DOWNSHIFT_COOLDOWN);
                    return TouchpadDelta::NONE;
                }

                // Lifting off from a 3+ finger gesture: never pan on the trailing finger.
                if saw_three_plus {
                    return TouchpadDelta::NONE;
                }

                // Wait out post-2-finger downshift cooldown (lets staggered 2->1->0 glide cleanly).
                if self.single_cooldown_until.is_some_and(|until| now < until) {
                    return TouchpadDelta::NONE;
                }
                self.single_cooldown_until = None;

                // Active 1-finger touch: stop any prior inertia immediately.
                self.inertia_active = false;
                self.last_inertia_time = None;

                if self
                    .last_single_time
                    .is_some_and(|t| now.duration_since(t) > Self::GESTURE_GAP_LIMIT)
                {
                    self.clear_single_state();
                }
                self.last_single_time = Some(now);

                let cur = contacts[0];
                let Some(prev) = self.prev_single else {
                    self.prev_single = Some(cur);
                    self.single_origin = Some(cur.pos);
                    self.single_pan_unlocked = false;
                    self.recent_samples.clear();
                    self.velocity_px = DVec2::ZERO;
                    return TouchpadDelta::NONE;
                };

                if prev.id != cur.id {
                    self.prev_single = Some(cur);
                    self.single_origin = Some(cur.pos);
                    self.single_pan_unlocked = false;
                    self.recent_samples.clear();
                    self.velocity_px = DVec2::ZERO;
                    return TouchpadDelta::NONE;
                }

                let gain = Self::PAN_GAIN_BASE * scale_factor.max(1.0);
                let delta_norm = if !self.single_pan_unlocked {
                    let origin = self.single_origin.unwrap_or(prev.pos);
                    let total = cur.pos - origin;
                    if total.length() < Self::SINGLE_PAN_DEADZONE {
                        return TouchpadDelta::NONE;
                    }
                    self.single_pan_unlocked = true;
                    total
                } else {
                    cur.pos - prev.pos
                };

                let pan_px = delta_norm * gain;
                self.push_velocity_sample(now, pan_px);
                self.prev_single = Some(cur);

                TouchpadDelta {
                    pan_px,
                    zoom_factor: 1.0,
                    action: None,
                }
            }
            2 => {
                // Stepping up from 1 finger -> 2 fingers: clear 1-finger state cleanly.
                if self.prev_single.is_some() {
                    self.clear_single_state();
                    self.recent_samples.clear();
                }
                self.single_cooldown_until = None;

                // Lifting off from a 3+ finger gesture: don't accidentally pan/pinch on trailing pair.
                if saw_three_plus {
                    return TouchpadDelta::NONE;
                }

                let delta = self.push_two_finger_pair([contacts[0], contacts[1]], scale_factor, now);
                if self.pinch_unlocked
                    && let Some(session) = self.tap_session.as_mut()
                {
                    session.invalidated = true;
                }
                delta
            }
            _ => {
                // 3+ fingers down: pause panning/zooming while tracking for 3-finger tap Redo.
                self.clear_single_state();
                self.clear_two_finger_state();
                self.recent_samples.clear();
                self.stop_inertia();
                self.single_cooldown_until = Some(now + Self::DOWNSHIFT_COOLDOWN);
                TouchpadDelta::NONE
            }
        }
    }

    fn push_two_finger_pair(
        &mut self,
        cur: [TouchContact; 2],
        scale_factor: f64,
        now: Instant,
    ) -> TouchpadDelta {
        // Active 2-finger contact: stop any previous inertia immediately.
        self.inertia_active = false;
        self.last_inertia_time = None;

        // If a long time elapsed since the last 2-finger packet, re-anchor as a fresh gesture
        // so stale finger coordinates can never cause a jump.
        if self
            .last_two_finger_time
            .is_some_and(|t| now.duration_since(t) > Self::GESTURE_GAP_LIMIT)
        {
            self.prev_contacts = None;
        }
        self.last_two_finger_time = Some(now);

        let Some(prev) = self.prev_contacts else {
            self.prev_contacts = Some(cur);
            self.initial_dist = (cur[0].pos - cur[1].pos).length().max(1e-4);
            self.pinch_unlocked = false;
            self.recent_samples.clear();
            self.velocity_px = DVec2::ZERO;
            return TouchpadDelta::NONE;
        };

        // Match contacts by Contact ID so finger-order swaps in HID reports never cause jumps.
        let (p0, p1, c0, c1) = if prev[0].id == cur[0].id && prev[1].id == cur[1].id {
            (prev[0].pos, prev[1].pos, cur[0].pos, cur[1].pos)
        } else if prev[0].id == cur[1].id && prev[1].id == cur[0].id {
            (prev[0].pos, prev[1].pos, cur[1].pos, cur[0].pos)
        } else {
            // One of the finger IDs changed (lift + replace): re-anchor smoothly without jumping.
            self.prev_contacts = Some(cur);
            self.initial_dist = (cur[0].pos - cur[1].pos).length().max(1e-4);
            self.pinch_unlocked = false;
            self.recent_samples.clear();
            self.velocity_px = DVec2::ZERO;
            return TouchpadDelta::NONE;
        };

        let gain = Self::PAN_GAIN_BASE * scale_factor.max(1.0);
        let prev_mid = (p0 + p1) * 0.5;
        let cur_mid = (c0 + c1) * 0.5;
        let pan_px = (cur_mid - prev_mid) * gain;

        let prev_dist = (p0 - p1).length().max(1e-4);
        let cur_dist = (c0 - c1).length().max(1e-4);

        let mut zoom_factor = 1.0;
        if !self.pinch_unlocked {
            let ratio_from_start = cur_dist / self.initial_dist.max(1e-4);
            if (ratio_from_start - 1.0).abs() >= Self::PINCH_UNLOCK_THRESHOLD {
                self.pinch_unlocked = true;
            }
        }
        if self.pinch_unlocked {
            // Smooth continuous pinch ratio (clamped per packet to guard against sensor glitches).
            zoom_factor = (cur_dist / prev_dist).clamp(0.75, 1.35);
        }

        // Record into rolling 65ms window for consistent, glitch-free release inertia.
        self.push_velocity_sample(now, pan_px);

        self.prev_contacts = Some(cur);

        TouchpadDelta {
            pan_px,
            zoom_factor,
            action: None,
        }
    }

    /// Advances smooth post-release inertia for the current frame.
    pub fn step_inertia(&mut self, now: Instant) -> DVec2 {
        if !self.inertia_active {
            return DVec2::ZERO;
        }
        let dt = self
            .last_inertia_time
            .map(|t| now.duration_since(t).as_secs_f64().clamp(0.0, 0.05))
            .unwrap_or(0.0);
        self.last_inertia_time = Some(now);

        if dt <= 0.0 {
            return DVec2::ZERO;
        }

        let decay = (-dt * Self::INERTIA_DECAY).exp();
        // Exact integral of exponential velocity decay over [0, dt].
        let step_px = self.velocity_px * ((1.0 - decay) / Self::INERTIA_DECAY);
        self.velocity_px *= decay;

        if self.velocity_px.length() < Self::INERTIA_STOP_SPEED {
            self.stop_inertia();
        }
        step_px
    }
}

/// Applies a `TouchpadDelta` to `camera`, anchoring pinch-zoom at `anchor_px`.
#[allow(dead_code)]
pub fn apply_touchpad_delta(camera: &mut Camera, delta: TouchpadDelta, anchor_px: DVec2) -> bool {
    apply_touchpad_delta_with_zoom(camera, delta, anchor_px, true)
}

/// Applies a `TouchpadDelta` to `camera`, suppressing pinch-zoom before `zoom_at` mutates
/// `camera.center` when `allow_zoom` is `false`.
pub fn apply_touchpad_delta_with_zoom(
    camera: &mut Camera,
    mut delta: TouchpadDelta,
    anchor_px: DVec2,
    allow_zoom: bool,
) -> bool {
    if !allow_zoom {
        delta.zoom_factor = 1.0;
    }
    if !delta.is_nonzero() {
        return false;
    }
    if (delta.zoom_factor - 1.0).abs() > 1e-6 {
        camera.zoom_at(anchor_px, delta.zoom_factor);
    }
    if delta.pan_px.length_squared() > 1e-6 {
        camera.pan_by_screen_delta(delta.pan_px);
    }
    true
}

#[cfg(not(windows))]
mod imp {
    use super::{TouchpadUpdate, TwoFingerTracker};
    use crate::camera::Camera;
    use glam::DVec2;
    use winit::window::Window;

    pub struct RawTouchpad {
        tracker: TwoFingerTracker,
    }

    impl RawTouchpad {
        pub fn new(_window: &Window) -> Self {
            Self {
                tracker: TwoFingerTracker::new(),
            }
        }
        pub fn set_touchscreen_mode(&mut self, enabled: bool) {
            self.tracker.set_touchscreen_mode(enabled);
        }
        pub fn update(
            &mut self,
            _camera: &mut Camera,
            _anchor_px: DVec2,
            _scale: f64,
            _allow_zoom: bool,
        ) -> TouchpadUpdate {
            TouchpadUpdate::default()
        }
        pub fn is_animating(&self) -> bool {
            self.tracker.is_animating()
        }

        pub fn next_expiry_deadline(&self) -> Option<Instant> {
            self.tracker.next_expiry_deadline()
        }
        pub fn stop_inertia(&mut self) {
            self.tracker.stop_inertia();
        }
        pub fn reset(&mut self) {
            self.tracker.reset();
        }
        pub fn suppress_legacy_wheel(&self) -> bool {
            false
        }
        pub fn suppress_mouse_events(&self) -> bool {
            false
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::collections::{HashMap, HashSet};
    use std::mem::{size_of, zeroed};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    use glam::DVec2;
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDP_BUTTON_CAPS, HIDP_CAPS, HIDP_STATUS_SUCCESS, HIDP_VALUE_CAPS, HidP_GetButtonCaps,
        HidP_GetCaps, HidP_GetUsageValue, HidP_GetUsages, HidP_GetValueCaps, HidP_Input,
        PHIDP_PREPARSED_DATA,
    };
    use windows_sys::Win32::Foundation::{HANDLE, HWND, LPARAM, POINT};
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, GetRawInputDeviceInfoW, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE,
        RAWINPUTHEADER, RID_INPUT, RIDI_PREPARSEDDATA, RIM_TYPEHID, RegisterRawInputDevices,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetCursorPos, SetCursorPos};
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use winit::window::Window;

    use super::{TouchContact, TouchpadUpdate, TwoFingerTracker, apply_touchpad_delta_with_zoom};
    use crate::camera::Camera;

    const USAGE_PAGE_GENERIC_DESKTOP: u16 = 0x01;
    const USAGE_PAGE_DIGITIZER: u16 = 0x0D;
    const USAGE_TOUCH_PAD: u16 = 0x05;
    const USAGE_X: u16 = 0x30;
    const USAGE_Y: u16 = 0x31;
    const USAGE_TIP_SWITCH: u16 = 0x42;
    const USAGE_CONFIDENCE: u16 = 0x47;
    const USAGE_CONTACT_ID: u16 = 0x51;
    const USAGE_CONTACT_COUNT: u16 = 0x54;

    /// Milliseconds after a pen packet during which we never pin the OS cursor, so the Huion pen
    /// owns cursor motion 100% uninterrupted while the left hand pans on the touchpad.
    const PEN_RECENT_WINDOW_MS: u64 = 200;
    /// Milliseconds after touchpad lift-off during which Windows-synthesized tap-to-click /
    /// right-click / mouse-move events are suppressed in Touchscreen Pad mode.
    const MOUSE_SUPPRESS_GRACE_MS: u64 = 260;
    /// Fail-safe expiry for cursor pinning if a lift-off HID packet was ever missed.
    const CURSOR_PIN_STALE_MS: u64 = 150;

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    static TOUCHSCREEN_PAD_ACTIVE: AtomicBool = AtomicBool::new(false);
    static ACTIVE_CONTACT_COUNT: AtomicUsize = AtomicUsize::new(0);
    static LAST_ANY_TOUCH_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_TWO_FINGER_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_PEN_MS: AtomicU64 = AtomicU64::new(0);
    static CURSOR_ANCHORED: AtomicBool = AtomicBool::new(false);
    static CURSOR_ANCHOR_PACKED: AtomicU64 = AtomicU64::new(0);

    #[inline]
    fn now_ms() -> u64 {
        let epoch = EPOCH.get_or_init(Instant::now);
        // Offset by 1 so `0` always means "never recorded".
        epoch.elapsed().as_millis() as u64 + 1
    }

    #[inline]
    fn pack_point(pt: POINT) -> u64 {
        ((pt.x as u32 as u64) << 32) | (pt.y as u32 as u64)
    }

    #[inline]
    fn unpack_point(packed: u64) -> POINT {
        POINT {
            x: (packed >> 32) as u32 as i32,
            y: packed as u32 as i32,
        }
    }

    #[inline]
    fn is_pen_recently_active(cur_ms: u64) -> bool {
        let last_pen = LAST_PEN_MS.load(Ordering::Acquire);
        last_pen != 0 && cur_ms.saturating_sub(last_pen) <= PEN_RECENT_WINDOW_MS
    }

    /// Called lock-free from `win_pen`'s `WndProc` on every `PT_PEN` packet so Touchscreen Pad
    /// cursor pinning never fights the Huion pen.
    pub fn notify_pen_activity() {
        LAST_PEN_MS.store(now_ms(), Ordering::Release);
        CURSOR_ANCHORED.store(false, Ordering::Release);
    }

    /// Restores the OS cursor back to its touch-down anchor while a Touchscreen Pad finger is
    /// actively down and the pen is idle, keeping the Windows pointer from flying off-window.
    pub fn pin_cursor_if_touchpad_active() {
        if !TOUCHSCREEN_PAD_ACTIVE.load(Ordering::Acquire)
            || !CURSOR_ANCHORED.load(Ordering::Acquire)
        {
            return;
        }
        let cur_ms = now_ms();
        let last_touch = LAST_ANY_TOUCH_MS.load(Ordering::Acquire);
        if ACTIVE_CONTACT_COUNT.load(Ordering::Acquire) == 0
            || last_touch == 0
            || cur_ms.saturating_sub(last_touch) > CURSOR_PIN_STALE_MS
            || is_pen_recently_active(cur_ms)
        {
            CURSOR_ANCHORED.store(false, Ordering::Release);
            return;
        }
        let anchor = unpack_point(CURSOR_ANCHOR_PACKED.load(Ordering::Acquire));
        let mut cur = POINT { x: 0, y: 0 };
        if unsafe { GetCursorPos(&mut cur) } != 0 && (cur.x != anchor.x || cur.y != anchor.y) {
            unsafe {
                let _ = SetCursorPos(anchor.x, anchor.y);
            }
        }
    }

    struct ContactCollection {
        link: u16,
        x_min: f64,
        x_span: f64,
        y_min: f64,
        y_span: f64,
        aspect: f64,
        /// True when this Precision Touchpad exposes HID Digitizer `Confidence (0x47)` button cap
        /// for hardware palm rejection (e.g. `PIXA3848` and all Windows PTP devices).
        has_confidence: bool,
    }

    struct DeviceCache {
        preparsed: Vec<u8>,
        contact_count_link: u16,
        collections: Vec<ContactCollection>,
    }

    struct HidDecoder {
        devices: HashMap<usize, DeviceCache>,
        /// Remaining HID packets expected to complete the current multi-packet frame.
        /// Using packet count (rather than active tip count) ensures that simultaneous finger
        /// lift-offs (`ContactCount > 0` with `TipSwitch == 0`) still emit an empty `[]` snapshot
        /// immediately instead of hanging until the next touch!
        pending_packets_left: usize,
        pending_contacts: Vec<TouchContact>,
        queue: Vec<(Instant, Vec<TouchContact>)>,
    }

    impl HidDecoder {
        fn new() -> Self {
            Self {
                devices: HashMap::new(),
                pending_packets_left: 0,
                pending_contacts: Vec::with_capacity(8),
                queue: Vec::with_capacity(32),
            }
        }

        fn get_or_build_device(&mut self, device: HANDLE) -> Option<&DeviceCache> {
            let key = device as usize;
            if !self.devices.contains_key(&key) {
                let cache = build_device_cache(device)?;
                self.devices.insert(key, cache);
            }
            self.devices.get(&key)
        }

        fn decode_report(&mut self, device: HANDLE, report: &[u8]) -> bool {
            let (contact_count, slots_per_packet, packet_contacts) = {
                let Some(cache) = self.get_or_build_device(device) else {
                    return false;
                };
                if cache.collections.is_empty() {
                    return false;
                }
                let slots_per_packet = cache.collections.len();
                let ppd = cache.preparsed.as_ptr() as PHIDP_PREPARSED_DATA;

                let mut count_val: u32 = 0;
                let has_count = unsafe {
                    HidP_GetUsageValue(
                        HidP_Input,
                        USAGE_PAGE_DIGITIZER,
                        cache.contact_count_link,
                        USAGE_CONTACT_COUNT,
                        &mut count_val,
                        ppd,
                        report.as_ptr() as *const u8,
                        report.len() as u32,
                    )
                } == HIDP_STATUS_SUCCESS;

                let mut contacts = Vec::with_capacity(cache.collections.len());
                for col in &cache.collections {
                    // Check Tip Switch (0x42) and Confidence (0x47) on Digitizer page (0x0D).
                    let mut usages = [0u16; 16];
                    let mut usage_len = usages.len() as u32;
                    let tip_ok = unsafe {
                        HidP_GetUsages(
                            HidP_Input,
                            USAGE_PAGE_DIGITIZER,
                            col.link,
                            usages.as_mut_ptr(),
                            &mut usage_len,
                            ppd,
                            report.as_ptr() as *mut u8,
                            report.len() as u32,
                        )
                    } == HIDP_STATUS_SUCCESS;

                    if !tip_ok {
                        continue;
                    }
                    let active_usages = &usages[..usage_len as usize];
                    if !active_usages.contains(&USAGE_TIP_SWITCH) {
                        continue;
                    }
                    // Hardware palm rejection: skip low-confidence palm/thumb contacts when
                    // the Precision Touchpad reports Digitizer Confidence (0x47).
                    if col.has_confidence && !active_usages.contains(&USAGE_CONFIDENCE) {
                        continue;
                    }

                    let mut id: u32 = 0;
                    let mut raw_x: u32 = 0;
                    let mut raw_y: u32 = 0;

                    let id_ok = unsafe {
                        HidP_GetUsageValue(
                            HidP_Input,
                            USAGE_PAGE_DIGITIZER,
                            col.link,
                            USAGE_CONTACT_ID,
                            &mut id,
                            ppd,
                            report.as_ptr() as *const u8,
                            report.len() as u32,
                        )
                    } == HIDP_STATUS_SUCCESS;
                    let x_ok = unsafe {
                        HidP_GetUsageValue(
                            HidP_Input,
                            USAGE_PAGE_GENERIC_DESKTOP,
                            col.link,
                            USAGE_X,
                            &mut raw_x,
                            ppd,
                            report.as_ptr() as *const u8,
                            report.len() as u32,
                        )
                    } == HIDP_STATUS_SUCCESS;
                    let y_ok = unsafe {
                        HidP_GetUsageValue(
                            HidP_Input,
                            USAGE_PAGE_GENERIC_DESKTOP,
                            col.link,
                            USAGE_Y,
                            &mut raw_y,
                            ppd,
                            report.as_ptr() as *const u8,
                            report.len() as u32,
                        )
                    } == HIDP_STATUS_SUCCESS;

                    if id_ok && x_ok && y_ok {
                        let nx = ((raw_x as f64 - col.x_min) / col.x_span).clamp(0.0, 1.0);
                        let ny = ((raw_y as f64 - col.y_min) / col.y_span).clamp(0.0, 1.0);
                        contacts.push(TouchContact {
                            id,
                            pos: DVec2::new(nx * col.aspect, ny),
                        });
                    }
                }

                (
                    if has_count { count_val as usize } else { 0 },
                    slots_per_packet,
                    contacts,
                )
            };

            let now = Instant::now();

            // Hybrid vs. parallel multi-packet assembly using packet count:
            // On simultaneous finger lift, `contact_count > 0` while `packet_contacts` is empty
            // (all TipSwitch == 0). Counting packets guarantees we immediately emit `[]`!
            if contact_count > 0 {
                let total_packets = contact_count.div_ceil(slots_per_packet.max(1));
                self.pending_packets_left = total_packets.saturating_sub(1);
                self.pending_contacts.clear();
                self.pending_contacts.extend(packet_contacts);
            } else if self.pending_packets_left > 0 {
                self.pending_packets_left -= 1;
                self.pending_contacts.extend(packet_contacts);
            } else {
                // Zero contacts on touchpad -> emit empty snapshot so gesture/inertia completes.
                self.record_snapshot_atomics(0);
                self.queue.push((now, Vec::new()));
                return true;
            }

            if self.pending_packets_left == 0 {
                let snapshot = std::mem::take(&mut self.pending_contacts);
                self.record_snapshot_atomics(snapshot.len());
                self.queue.push((now, snapshot));
            }

            true
        }

        fn record_snapshot_atomics(&self, count: usize) {
            let cur_ms = now_ms();
            let prev_count = ACTIVE_CONTACT_COUNT.swap(count, Ordering::AcqRel);
            if count > 0 {
                LAST_ANY_TOUCH_MS.store(cur_ms, Ordering::Release);
            }
            if count == 2 {
                LAST_TWO_FINGER_MS.store(cur_ms, Ordering::Release);
            }

            if TOUCHSCREEN_PAD_ACTIVE.load(Ordering::Acquire) {
                if count > 0 {
                    if is_pen_recently_active(cur_ms) {
                        CURSOR_ANCHORED.store(false, Ordering::Release);
                    } else if prev_count == 0 || !CURSOR_ANCHORED.load(Ordering::Acquire) {
                        let mut pt = POINT { x: 0, y: 0 };
                        if unsafe { GetCursorPos(&mut pt) } != 0 {
                            CURSOR_ANCHOR_PACKED.store(pack_point(pt), Ordering::Release);
                            CURSOR_ANCHORED.store(true, Ordering::Release);
                        }
                    } else {
                        pin_cursor_if_touchpad_active();
                    }
                } else {
                    CURSOR_ANCHORED.store(false, Ordering::Release);
                }
            } else {
                CURSOR_ANCHORED.store(false, Ordering::Release);
            }
        }
    }

    fn build_device_cache(device: HANDLE) -> Option<DeviceCache> {
        let mut size: u32 = 0;
        let res = unsafe {
            GetRawInputDeviceInfoW(device, RIDI_PREPARSEDDATA, std::ptr::null_mut(), &mut size)
        };
        if res == u32::MAX || size == 0 {
            return None;
        }
        let mut preparsed = vec![0u8; size as usize];
        let res = unsafe {
            GetRawInputDeviceInfoW(
                device,
                RIDI_PREPARSEDDATA,
                preparsed.as_mut_ptr() as *mut _,
                &mut size,
            )
        };
        if res == u32::MAX {
            return None;
        }

        let ppd = preparsed.as_ptr() as PHIDP_PREPARSED_DATA;
        let mut caps: HIDP_CAPS = unsafe { zeroed() };
        if unsafe { HidP_GetCaps(ppd, &mut caps) } != HIDP_STATUS_SUCCESS {
            return None;
        }
        if caps.UsagePage != USAGE_PAGE_DIGITIZER || caps.Usage != USAGE_TOUCH_PAD {
            return None;
        }

        let mut num_caps = caps.NumberInputValueCaps;
        let mut value_caps = vec![unsafe { zeroed::<HIDP_VALUE_CAPS>() }; num_caps as usize];
        if unsafe { HidP_GetValueCaps(HidP_Input, value_caps.as_mut_ptr(), &mut num_caps, ppd) }
            != HIDP_STATUS_SUCCESS
        {
            return None;
        }

        // Detect which contact LinkCollections expose Digitizer Confidence (0x47) for palm rejection.
        let mut confidence_links: HashSet<u16> = HashSet::new();
        let mut num_btn_caps = caps.NumberInputButtonCaps;
        if num_btn_caps > 0 {
            let mut btn_caps = vec![unsafe { zeroed::<HIDP_BUTTON_CAPS>() }; num_btn_caps as usize];
            if unsafe {
                HidP_GetButtonCaps(HidP_Input, btn_caps.as_mut_ptr(), &mut num_btn_caps, ppd)
            } == HIDP_STATUS_SUCCESS
            {
                for bc in &btn_caps[..num_btn_caps as usize] {
                    if bc.UsagePage != USAGE_PAGE_DIGITIZER {
                        continue;
                    }
                    let has_conf = if bc.IsRange {
                        let r = unsafe { bc.Anonymous.Range };
                        r.UsageMin <= USAGE_CONFIDENCE && USAGE_CONFIDENCE <= r.UsageMax
                    } else {
                        unsafe { bc.Anonymous.NotRange.Usage == USAGE_CONFIDENCE }
                    };
                    if has_conf {
                        confidence_links.insert(bc.LinkCollection);
                    }
                }
            }
        }

        let mut contact_count_link: u16 = 0;
        let mut x_caps: HashMap<u16, (f64, f64, f64)> = HashMap::new();
        let mut y_caps: HashMap<u16, (f64, f64, f64)> = HashMap::new();

        for vc in &value_caps[..num_caps as usize] {
            if vc.IsRange {
                continue;
            }
            let usage = unsafe { vc.Anonymous.NotRange.Usage };
            if vc.UsagePage == USAGE_PAGE_DIGITIZER && usage == USAGE_CONTACT_COUNT {
                contact_count_link = vc.LinkCollection;
            } else if vc.UsagePage == USAGE_PAGE_GENERIC_DESKTOP && usage == USAGE_X {
                let lmin = vc.LogicalMin as f64;
                let lspan = ((vc.LogicalMax - vc.LogicalMin) as f64).max(1.0);
                let pspan = (vc.PhysicalMax - vc.PhysicalMin) as f64;
                x_caps.insert(vc.LinkCollection, (lmin, lspan, pspan));
            } else if vc.UsagePage == USAGE_PAGE_GENERIC_DESKTOP && usage == USAGE_Y {
                let lmin = vc.LogicalMin as f64;
                let lspan = ((vc.LogicalMax - vc.LogicalMin) as f64).max(1.0);
                let pspan = (vc.PhysicalMax - vc.PhysicalMin) as f64;
                y_caps.insert(vc.LinkCollection, (lmin, lspan, pspan));
            }
        }

        let mut collections = Vec::new();
        for (&link, &(x_min, x_span, x_phys)) in &x_caps {
            if let Some(&(y_min, y_span, y_phys)) = y_caps.get(&link) {
                let aspect = if x_phys > 0.0 && y_phys > 0.0 {
                    (x_phys / y_phys).clamp(0.5, 3.0)
                } else {
                    1.6 // Standard laptop Precision Touchpad aspect ratio fallback.
                };
                collections.push(ContactCollection {
                    link,
                    x_min,
                    x_span,
                    y_min,
                    y_span,
                    aspect,
                    has_confidence: confidence_links.contains(&link),
                });
            }
        }
        collections.sort_by_key(|c| c.link);

        Some(DeviceCache {
            preparsed,
            contact_count_link,
            collections,
        })
    }

    static DECODER: Mutex<Option<HidDecoder>> = Mutex::new(None);
    static RAW_HID_ACTIVE: AtomicBool = AtomicBool::new(false);

    /// True once at least one Precision Touchpad Raw HID packet has been decoded.
    pub fn is_raw_hid_available() -> bool {
        RAW_HID_ACTIVE.load(Ordering::Acquire)
    }

    /// Called from `win_pen`'s `WndProc` on `WM_INPUT` (`0x00FF`).
    /// Returns `true` if a Precision Touchpad HID packet was decoded (caller should invalidate
    /// the window to wake the render loop).
    pub fn on_wm_input(lparam: LPARAM) -> bool {
        let hraw = lparam as HRAWINPUT;
        let mut size: u32 = 0;
        let header_size = size_of::<RAWINPUTHEADER>() as u32;
        if unsafe { GetRawInputData(hraw, RID_INPUT, std::ptr::null_mut(), &mut size, header_size) }
            != 0
            || size == 0
        {
            return false;
        }

        #[repr(C, align(16))]
        struct StackRawBuf([u8; 256]);

        let size_usize = size as usize;
        let mut stack_buf = StackRawBuf([0u8; 256]);
        let mut heap_buf: Vec<u64>;
        let buf: &mut [u8] = if size_usize <= stack_buf.0.len() {
            &mut stack_buf.0[..size_usize]
        } else {
            heap_buf = vec![0u64; size_usize.div_ceil(8)];
            // SAFETY: `heap_buf` is 8-byte aligned and `size_usize <= heap_buf.len() * 8`.
            unsafe { std::slice::from_raw_parts_mut(heap_buf.as_mut_ptr() as *mut u8, size_usize) }
        };
        let read = unsafe {
            GetRawInputData(
                hraw,
                RID_INPUT,
                buf.as_mut_ptr() as *mut _,
                &mut size,
                header_size,
            )
        };
        let read_len = (read as usize).min(buf.len());
        if read == u32::MAX || read_len < size_of::<RAWINPUTHEADER>() {
            return false;
        }

        // Read `RAWINPUTHEADER` and `RAWHID` fixed fields directly without forming `&RAWINPUT`
        // (whose union may exceed the returned variable-length HID record size).
        let header = unsafe { std::ptr::read_unaligned(buf.as_ptr() as *const RAWINPUTHEADER) };
        if header.dwType != RIM_TYPEHID {
            return false;
        }

        let hid_offset = std::mem::offset_of!(RAWINPUT, data);
        let data_offset = hid_offset + 8; // `dwSizeHid: u32` + `dwCount: u32` precede `bRawData`.
        if read_len < data_offset {
            return false;
        }
        let report_size =
            unsafe { std::ptr::read_unaligned(buf.as_ptr().add(hid_offset) as *const u32) }
                as usize;
        let count =
            unsafe { std::ptr::read_unaligned(buf.as_ptr().add(hid_offset + 4) as *const u32) }
                as usize;
        if count == 0 || report_size == 0 {
            return false;
        }

        let Some(payload_end) = count
            .checked_mul(report_size)
            .and_then(|bytes| data_offset.checked_add(bytes))
        else {
            return false;
        };
        if payload_end > read_len {
            return false;
        }

        let Ok(mut guard) = DECODER.lock() else {
            return false;
        };
        let Some(decoder) = guard.as_mut() else {
            return false;
        };

        let mut decoded_any = false;
        for i in 0..count {
            let start = data_offset + i * report_size;
            let report = &buf[start..start + report_size];
            if decoder.decode_report(header.hDevice, report) {
                decoded_any = true;
            }
        }
        if decoded_any {
            RAW_HID_ACTIVE.store(true, Ordering::Release);
        }
        decoded_any
    }

    pub struct RawTouchpad {
        tracker: TwoFingerTracker,
        drain_scratch: Vec<(Instant, Vec<TouchContact>)>,
    }

    impl RawTouchpad {
        pub fn new(window: &Window) -> Self {
            if let Ok(mut guard) = DECODER.lock() {
                *guard = Some(HidDecoder::new());
            }

            if let Ok(handle) = window.window_handle()
                && let RawWindowHandle::Win32(win32) = handle.as_raw()
            {
                let hwnd = win32.hwnd.get() as HWND;
                let rid = RAWINPUTDEVICE {
                    usUsagePage: USAGE_PAGE_DIGITIZER,
                    usUsage: USAGE_TOUCH_PAD,
                    dwFlags: 0,
                    hwndTarget: hwnd,
                };
                unsafe {
                    let _ = RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32);
                }
            }

            Self {
                tracker: TwoFingerTracker::new(),
                drain_scratch: Vec::new(),
            }
        }

        pub fn set_touchscreen_mode(&mut self, enabled: bool) {
            let prev = TOUCHSCREEN_PAD_ACTIVE.swap(enabled, Ordering::AcqRel);
            if prev != enabled {
                CURSOR_ANCHORED.store(false, Ordering::Release);
            }
            self.tracker.set_touchscreen_mode(enabled);
        }

        /// Drains queued Raw HID finger snapshots, updates inertia, and applies 2D pan +
        /// continuous cursor-anchored pinch-zoom directly to `camera`.
        pub fn update(
            &mut self,
            camera: &mut Camera,
            anchor_px: DVec2,
            scale_factor: f64,
            allow_zoom: bool,
        ) -> TouchpadUpdate {
            self.drain_scratch.clear();
            if let Ok(mut guard) = DECODER.lock()
                && let Some(decoder) = guard.as_mut()
            {
                std::mem::swap(&mut decoder.queue, &mut self.drain_scratch);
            }

            let mut out = TouchpadUpdate::default();
            for (ts, contacts) in self.drain_scratch.drain(..) {
                let delta = self.tracker.push_snapshot(&contacts, scale_factor, ts);
                if let Some(action) = delta.action {
                    out.actions.push(action);
                }
                if apply_touchpad_delta_with_zoom(camera, delta, anchor_px, allow_zoom) {
                    out.moved = true;
                }
            }

            let now = Instant::now();
            self.tracker.expire_stale_contacts(now);
            let inertia_px = self.tracker.step_inertia(now);
            if inertia_px.length_squared() > 1e-6 {
                camera.pan_by_screen_delta(inertia_px);
                out.moved = true;
            }

            out
        }

        pub fn is_animating(&self) -> bool {
            self.tracker.is_animating()
        }

        pub fn next_expiry_deadline(&self) -> Option<Instant> {
            self.tracker.next_expiry_deadline()
        }

        pub fn stop_inertia(&mut self) {
            self.tracker.stop_inertia();
        }

        pub fn reset(&mut self) {
            ACTIVE_CONTACT_COUNT.store(0, Ordering::Release);
            LAST_ANY_TOUCH_MS.store(0, Ordering::Release);
            LAST_TWO_FINGER_MS.store(0, Ordering::Release);
            CURSOR_ANCHORED.store(false, Ordering::Release);
            if let Ok(mut guard) = DECODER.lock()
                && let Some(decoder) = guard.as_mut()
            {
                decoder.pending_packets_left = 0;
                decoder.pending_contacts.clear();
                decoder.queue.clear();
            }
            self.tracker.reset();
        }

        /// Returns `true` right after a Raw HID gesture so legacy Windows-synthesized
        /// `WM_MOUSEWHEEL` / `Ctrl+WM_MOUSEWHEEL` messages from the same touchpad don't double-pan.
        pub fn suppress_legacy_wheel(&self) -> bool {
            let cur_ms = now_ms();
            let last_two = LAST_TWO_FINGER_MS.load(Ordering::Acquire);
            if last_two != 0 && cur_ms.saturating_sub(last_two) < 350 {
                return true;
            }
            if TOUCHSCREEN_PAD_ACTIVE.load(Ordering::Acquire) {
                let last_any = LAST_ANY_TOUCH_MS.load(Ordering::Acquire);
                if last_any != 0 && cur_ms.saturating_sub(last_any) < 350 {
                    return true;
                }
            }
            false
        }

        /// Returns `true` in Touchscreen Pad mode while any confident touchpad finger is down or
        /// within a brief post-lift grace window so Windows-synthesized cursor moves / tap-clicks /
        /// right-clicks from the touchpad never leak to egui or the canvas.
        pub fn suppress_mouse_events(&self) -> bool {
            if !TOUCHSCREEN_PAD_ACTIVE.load(Ordering::Acquire) {
                return false;
            }
            let cur_ms = now_ms();
            let last_any = LAST_ANY_TOUCH_MS.load(Ordering::Acquire);
            if ACTIVE_CONTACT_COUNT.load(Ordering::Acquire) > 0
                && last_any != 0
                && cur_ms.saturating_sub(last_any) <= CURSOR_PIN_STALE_MS
            {
                return true;
            }
            last_any != 0 && cur_ms.saturating_sub(last_any) < MOUSE_SUPPRESS_GRACE_MS
        }
    }
}

pub use imp::RawTouchpad;
#[cfg(windows)]
pub use imp::{
    is_raw_hid_available, notify_pen_activity, on_wm_input, pin_cursor_if_touchpad_active,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn diagonal_two_finger_pan_has_zero_axis_locking() {
        let mut tracker = TwoFingerTracker::new();
        let t0 = Instant::now();
        let f0 = [
            TouchContact {
                id: 1,
                pos: DVec2::new(0.40, 0.50),
            },
            TouchContact {
                id: 2,
                pos: DVec2::new(0.55, 0.50),
            },
        ];
        let d0 = tracker.push_snapshot(&f0, 1.0, t0);
        assert!(!d0.is_nonzero());

        // Slight diagonal move: +0.02 in X, +0.005 in Y (14-degree angle).
        let f1 = [
            TouchContact {
                id: 1,
                pos: DVec2::new(0.42, 0.505),
            },
            TouchContact {
                id: 2,
                pos: DVec2::new(0.57, 0.505),
            },
        ];
        let d1 = tracker.push_snapshot(&f1, 1.0, t0 + Duration::from_millis(8));
        assert!(d1.pan_px.x > 0.0, "expected positive X pan");
        assert!(d1.pan_px.y > 0.0, "expected positive Y pan immediately");
        assert!((d1.zoom_factor - 1.0).abs() < 1e-9, "pure pan must not zoom");
    }

    #[test]
    fn pinch_unlocks_and_zooms_continuously_around_anchor() {
        let mut tracker = TwoFingerTracker::new();
        let mut cam = Camera::new(1440, 900);
        let anchor = DVec2::new(1020.0, 310.0);
        let world_before = cam.screen_to_world(anchor);

        let t0 = Instant::now();
        let f0 = [
            TouchContact {
                id: 1,
                pos: DVec2::new(0.40, 0.50),
            },
            TouchContact {
                id: 2,
                pos: DVec2::new(0.60, 0.50),
            },
        ];
        tracker.push_snapshot(&f0, 1.0, t0);

        // Spread fingers apart by 20% (exceeds 3.5% unlock threshold).
        let f1 = [
            TouchContact {
                id: 1,
                pos: DVec2::new(0.38, 0.50),
            },
            TouchContact {
                id: 2,
                pos: DVec2::new(0.62, 0.50),
            },
        ];
        let d1 = tracker.push_snapshot(&f1, 1.0, t0 + Duration::from_millis(8));
        assert!((d1.zoom_factor - 1.2).abs() < 1e-6);
        assert!(d1.pan_px.length() < 1e-9);

        apply_touchpad_delta(&mut cam, d1, anchor);
        let world_after = cam.screen_to_world(anchor);
        assert!((world_after - world_before).length() < 1e-6);
        assert!((cam.zoom - 1.2).abs() < 1e-6);
    }

    #[test]
    fn swapped_contact_order_still_tracks_by_id() {
        let mut tracker = TwoFingerTracker::new();
        let t0 = Instant::now();
        tracker.push_snapshot(
            &[
                TouchContact {
                    id: 7,
                    pos: DVec2::new(0.3, 0.4),
                },
                TouchContact {
                    id: 9,
                    pos: DVec2::new(0.5, 0.4),
                },
            ],
            1.0,
            t0,
        );
        // Same fingers shifted by (+0.05, -0.02), reported in reversed order.
        let d = tracker.push_snapshot(
            &[
                TouchContact {
                    id: 9,
                    pos: DVec2::new(0.55, 0.38),
                },
                TouchContact {
                    id: 7,
                    pos: DVec2::new(0.35, 0.38),
                },
            ],
            1.0,
            t0 + Duration::from_millis(8),
        );
        assert!(d.pan_px.x > 0.0 && d.pan_px.y < 0.0);
        assert!((d.zoom_factor - 1.0).abs() < 1e-9);
    }

    #[test]
    fn inertia_glides_and_decays_cleanly_after_release() {
        let mut tracker = TwoFingerTracker::new();
        let t0 = Instant::now();
        tracker.push_snapshot(
            &[
                TouchContact {
                    id: 1,
                    pos: DVec2::new(0.40, 0.50),
                },
                TouchContact {
                    id: 2,
                    pos: DVec2::new(0.50, 0.50),
                },
            ],
            1.0,
            t0,
        );
        tracker.push_snapshot(
            &[
                TouchContact {
                    id: 1,
                    pos: DVec2::new(0.45, 0.52),
                },
                TouchContact {
                    id: 2,
                    pos: DVec2::new(0.55, 0.52),
                },
            ],
            1.0,
            t0 + Duration::from_millis(16),
        );
        // Lift fingers -> inertia activates.
        tracker.push_snapshot(&[], 1.0, t0 + Duration::from_millis(24));
        assert!(tracker.is_animating());

        let step = tracker.step_inertia(t0 + Duration::from_millis(40));
        assert!(step.x > 0.0 && step.y > 0.0);

        tracker.stop_inertia();
        assert!(!tracker.is_animating());
    }

    #[test]
    fn holding_contacts_does_not_busy_animate_and_expires_after_gap() {
        let mut tracker = TwoFingerTracker::new();
        let t0 = Instant::now();
        tracker.push_snapshot(
            &[
                TouchContact {
                    id: 1,
                    pos: DVec2::new(0.40, 0.50),
                },
                TouchContact {
                    id: 2,
                    pos: DVec2::new(0.55, 0.50),
                },
            ],
            1.0,
            t0,
        );
        // Active two-finger contact without inertia must not trigger a continuous redraw loop.
        assert!(!tracker.is_animating());
        assert!(tracker.prev_contacts.is_some());

        // After GESTURE_GAP_LIMIT passes with no packets, expire_stale_contacts clears prev_contacts.
        tracker.expire_stale_contacts(t0 + Duration::from_millis(200));
        assert!(tracker.prev_contacts.is_none());
    }

    #[test]
    fn zoom_locked_suppresses_pinch_without_jumping_camera_center() {
        let mut cam = Camera::new(1440, 900);
        cam.center = DVec2::new(250.0, -120.0);
        cam.zoom = 1.5;

        let anchor = DVec2::new(1200.0, 150.0);
        let delta = TouchpadDelta {
            pan_px: DVec2::ZERO,
            zoom_factor: 1.35,
            action: None,
        };
        let moved = apply_touchpad_delta_with_zoom(&mut cam, delta, anchor, false);
        assert!(!moved);
        assert_eq!(cam.zoom, 1.5);
        assert_eq!(cam.center, DVec2::new(250.0, -120.0));

        // Panning still works cleanly while zoom is locked.
        let pan_and_pinch = TouchpadDelta {
            pan_px: DVec2::new(30.0, -15.0),
            zoom_factor: 1.35,
            action: None,
        };
        assert!(apply_touchpad_delta_with_zoom(&mut cam, pan_and_pinch, anchor, false));
        assert_eq!(cam.zoom, 1.5);
        let expected_center = DVec2::new(250.0, -120.0) - DVec2::new(30.0, -15.0) / 1.5;
        assert!((cam.center - expected_center).length() < 1e-9);
    }

    #[test]
    fn touchscreen_mode_one_finger_pan_and_inertia_work_without_axis_lock() {
        let mut tracker = TwoFingerTracker::new();
        tracker.set_touchscreen_mode(true);
        let t0 = Instant::now();

        // Touch down with 1 finger -> anchor only, zero pan.
        let d0 = tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.40, 0.50),
            }],
            1.0,
            t0,
        );
        assert!(!d0.is_nonzero());

        // Tiny sub-deadzone jitter (< 0.0025) does not wiggle canvas.
        let d_jitter = tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.401, 0.5005),
            }],
            1.0,
            t0 + Duration::from_millis(8),
        );
        assert!(!d_jitter.is_nonzero());

        // Deliberate diagonal 1-finger drag pans smoothly in both X and Y.
        let d1 = tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.45, 0.52),
            }],
            1.0,
            t0 + Duration::from_millis(16),
        );
        assert!(d1.pan_px.x > 0.0 && d1.pan_px.y > 0.0);
        assert!((d1.zoom_factor - 1.0).abs() < 1e-9);
        assert_eq!(d1.action, None);

        let d2 = tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.50, 0.54),
            }],
            1.0,
            t0 + Duration::from_millis(24),
        );
        assert!(d2.pan_px.x > 0.0 && d2.pan_px.y > 0.0);

        // Lift finger -> smooth 65ms inertia activates (and no spurious tap action).
        let d_lift = tracker.push_snapshot(&[], 1.0, t0 + Duration::from_millis(32));
        assert_eq!(d_lift.action, None);
        assert!(tracker.is_animating());

        let step = tracker.step_inertia(t0 + Duration::from_millis(48));
        assert!(step.x > 0.0 && step.y > 0.0);
    }

    #[test]
    fn touchscreen_mode_two_finger_tap_emits_undo_and_three_finger_tap_emits_redo() {
        let mut tracker = TwoFingerTracker::new();
        tracker.set_touchscreen_mode(true);
        let t0 = Instant::now();

        // Staggered 2-finger tap: 1 -> 2 -> 1 -> 0 within ~100ms, minimal movement.
        let f1 = TouchContact {
            id: 1,
            pos: DVec2::new(0.40, 0.50),
        };
        let f2 = TouchContact {
            id: 2,
            pos: DVec2::new(0.55, 0.50),
        };
        assert_eq!(tracker.push_snapshot(&[f1], 1.0, t0).action, None);
        assert_eq!(
            tracker
                .push_snapshot(&[f1, f2], 1.0, t0 + Duration::from_millis(8))
                .action,
            None
        );
        assert_eq!(
            tracker
                .push_snapshot(&[f1], 1.0, t0 + Duration::from_millis(80))
                .action,
            None
        );
        let lift2 = tracker.push_snapshot(&[], 1.0, t0 + Duration::from_millis(90));
        assert_eq!(lift2.action, Some(TouchpadAction::Undo));
        assert!(!tracker.is_animating());

        // Staggered 3-finger tap: 1 -> 2 -> 3 -> 2 -> 1 -> 0 within ~120ms -> Redo.
        let t1 = t0 + Duration::from_millis(400);
        let f3 = TouchContact {
            id: 3,
            pos: DVec2::new(0.70, 0.50),
        };
        tracker.push_snapshot(&[f1], 1.0, t1);
        tracker.push_snapshot(&[f1, f2], 1.0, t1 + Duration::from_millis(8));
        tracker.push_snapshot(&[f1, f2, f3], 1.0, t1 + Duration::from_millis(16));
        let d_down2 = tracker.push_snapshot(&[f1, f2], 1.0, t1 + Duration::from_millis(95));
        assert!(!d_down2.is_nonzero(), "3->2 lift-off must not pan");
        let d_down1 = tracker.push_snapshot(&[f1], 1.0, t1 + Duration::from_millis(105));
        assert!(!d_down1.is_nonzero(), "2->1 lift-off from 3-finger tap must not pan");
        let lift3 = tracker.push_snapshot(&[], 1.0, t1 + Duration::from_millis(115));
        assert_eq!(lift3.action, Some(TouchpadAction::Redo));
        assert!(!tracker.is_animating());
    }

    #[test]
    fn touchscreen_mode_two_finger_drag_or_long_hold_does_not_fire_undo() {
        let mut tracker = TwoFingerTracker::new();
        tracker.set_touchscreen_mode(true);
        let t0 = Instant::now();

        // Fast 2-finger drag exceeding TAP_MAX_TRAVEL must pan (and keep inertia on staggered lift),
        // never triggering Undo.
        tracker.push_snapshot(
            &[
                TouchContact {
                    id: 1,
                    pos: DVec2::new(0.40, 0.50),
                },
                TouchContact {
                    id: 2,
                    pos: DVec2::new(0.55, 0.50),
                },
            ],
            1.0,
            t0,
        );
        let d1 = tracker.push_snapshot(
            &[
                TouchContact {
                    id: 1,
                    pos: DVec2::new(0.50, 0.50),
                },
                TouchContact {
                    id: 2,
                    pos: DVec2::new(0.65, 0.50),
                },
            ],
            1.0,
            t0 + Duration::from_millis(16),
        );
        assert!(d1.pan_px.x > 0.0);

        // Staggered 2 -> 1 -> 0 lift-off preserves 2-finger pan inertia without 1-finger jump!
        let d_stagger = tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.52, 0.50),
            }],
            1.0,
            t0 + Duration::from_millis(24),
        );
        assert!(!d_stagger.is_nonzero());
        assert!(tracker.is_animating());

        let d_end = tracker.push_snapshot(&[], 1.0, t0 + Duration::from_millis(34));
        assert_eq!(d_end.action, None);
        assert!(tracker.is_animating());

        // Long stationary 2-finger hold (> 280ms) also must NOT fire Undo.
        let t1 = t0 + Duration::from_millis(500);
        let pair = [
            TouchContact {
                id: 10,
                pos: DVec2::new(0.40, 0.50),
            },
            TouchContact {
                id: 11,
                pos: DVec2::new(0.55, 0.50),
            },
        ];
        tracker.push_snapshot(&pair, 1.0, t1);
        tracker.push_snapshot(&pair, 1.0, t1 + Duration::from_millis(320));
        let lift_hold = tracker.push_snapshot(&[], 1.0, t1 + Duration::from_millis(330));
        assert_eq!(lift_hold.action, None);

        // Long 3-finger hold with continuous HID updates + `expire_stale_contacts` ticks must
        // never reset `tap_session` mid-hold and falsely fire Redo on lift.
        let t2 = t1 + Duration::from_millis(500);
        let triple = [
            TouchContact {
                id: 20,
                pos: DVec2::new(0.35, 0.50),
            },
            TouchContact {
                id: 21,
                pos: DVec2::new(0.50, 0.50),
            },
            TouchContact {
                id: 22,
                pos: DVec2::new(0.65, 0.50),
            },
        ];
        for step in 0..10 {
            let ts = t2 + Duration::from_millis(step * 40);
            tracker.push_snapshot(&triple, 1.0, ts);
            tracker.expire_stale_contacts(ts);
        }
        let lift_triple_hold = tracker.push_snapshot(&[], 1.0, t2 + Duration::from_millis(410));
        assert_eq!(lift_triple_hold.action, None);
    }

    #[test]
    fn standard_mode_ignores_one_finger_and_two_finger_tap_actions() {
        let mut tracker = TwoFingerTracker::new();
        let t0 = Instant::now();

        // Standard mode: 1-finger drags do NOT pan canvas.
        tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.40, 0.50),
            }],
            1.0,
            t0,
        );
        let d = tracker.push_snapshot(
            &[TouchContact {
                id: 1,
                pos: DVec2::new(0.55, 0.60),
            }],
            1.0,
            t0 + Duration::from_millis(16),
        );
        assert!(!d.is_nonzero());
        assert_eq!(d.action, None);

        // Standard mode: 2-finger tap does NOT fire Undo.
        let t1 = t0 + Duration::from_millis(200);
        let pair = [
            TouchContact {
                id: 1,
                pos: DVec2::new(0.40, 0.50),
            },
            TouchContact {
                id: 2,
                pos: DVec2::new(0.55, 0.50),
            },
        ];
        tracker.push_snapshot(&pair, 1.0, t1);
        let lift = tracker.push_snapshot(&[], 1.0, t1 + Duration::from_millis(60));
        assert_eq!(lift.action, None);
    }
}
