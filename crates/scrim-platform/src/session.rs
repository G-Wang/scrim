//! Display-free live session state machine, fixed-timestep clock, canonical
//! keyboard/mouse translation, and deterministic [`InputRecord`] capture.
//!
//! Everything in this module compiles and runs with zero windowing or GPU
//! dependencies so headless CI and tests can prove stall clamping, focus-loss
//! release, minimized resize/occlusion guards, same-tick tap semantics, and
//! multi-rate (`30 / 60 / 120 / 144 Hz`) replay parity without a display server.

use scrim_core::{Bindings, Error, InputRecord, Sim};
use scrim_math::dmath;
use std::ops::ControlFlow;

/// Maximum swapchain width or height passed to `scrim-render` (`Renderer::render_to_view`).
pub const MAX_SURFACE_DIMENSION: u32 = 4096;
/// Minimum shadow map resolution accepted by `scrim-render`.
pub const MIN_SHADOW_SIZE: u32 = 128;
/// Upper safety cap on fixed simulation substeps per presented frame.
pub const MAX_SUBSTEPS_LIMIT: u32 = 1024;

/// Relative floating-point tolerance (`1e-9` of one fixed tick, ~16 ps at 60 Hz)
/// so rational display rates like 144 Hz (`12 / 144 == 5 / 60`) never miss a
/// tick due to 1-ULP IEEE 754 `f64` rounding.
const STEP_EPS_RATIO: f64 = 1e-9;

/// Configuration for a [`LiveSession`] and optional desktop window runner.
#[derive(Clone, Debug, PartialEq)]
pub struct PlatformConfig {
    /// Window title shown by the desktop runner.
    pub title: String,
    /// Requested initial inner size `(width, height)` in physical pixels.
    /// Rendering uses the granted size, subject to renderer and device limits.
    pub initial_size: (u32, u32),
    /// Directional shadow map resolution passed to `scrim-render`.
    pub shadow_size: u32,
    /// Maximum frame delta in seconds accepted by [`FixedStepClock`] before clamping.
    pub max_frame_dt_s: f64,
    /// Maximum fixed simulation ticks executed in a single frame before dropping excess time.
    pub max_substeps: u32,
    /// Present with VSync (`PresentMode::AutoVsync`) when `true`, or `AutoNoVsync` when `false`.
    pub present_vsync: bool,
}

impl Default for PlatformConfig {
    fn default() -> Self {
        Self {
            title: "Scrim".to_string(),
            initial_size: (1280, 720),
            shadow_size: 1024,
            max_frame_dt_s: 0.1,
            max_substeps: 8,
            present_vsync: true,
        }
    }
}

impl PlatformConfig {
    /// Validates all numeric bounds before launching a session or window.
    pub fn validate(&self) -> Result<(), Error> {
        let (w, h) = self.initial_size;
        if w == 0 || w > MAX_SURFACE_DIMENSION || h == 0 || h > MAX_SURFACE_DIMENSION {
            return Err(Error::new(
                "E-USAGE",
                format!("initial_size ({w}x{h}) dimensions must be in 1..={MAX_SURFACE_DIMENSION}"),
            ));
        }
        if self.shadow_size < MIN_SHADOW_SIZE || self.shadow_size > MAX_SURFACE_DIMENSION {
            return Err(Error::new(
                "E-USAGE",
                format!(
                    "shadow_size {} must be in {MIN_SHADOW_SIZE}..={MAX_SURFACE_DIMENSION}",
                    self.shadow_size
                ),
            ));
        }
        if !self.max_frame_dt_s.is_finite() || self.max_frame_dt_s <= 0.0 {
            return Err(Error::new(
                "E-USAGE",
                format!(
                    "max_frame_dt_s must be finite and > 0.0, got {}",
                    self.max_frame_dt_s
                ),
            ));
        }
        if self.max_substeps == 0 || self.max_substeps > MAX_SUBSTEPS_LIMIT {
            return Err(Error::new(
                "E-USAGE",
                format!(
                    "max_substeps {} must be in 1..={MAX_SUBSTEPS_LIMIT}",
                    self.max_substeps
                ),
            ));
        }
        Ok(())
    }
}

/// Platform-neutral physical key identifiers mapped to canonical [`Bindings`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlatformKey {
    KeyA,
    KeyB,
    KeyC,
    KeyD,
    KeyE,
    KeyF,
    KeyG,
    KeyH,
    KeyI,
    KeyJ,
    KeyK,
    KeyL,
    KeyM,
    KeyN,
    KeyO,
    KeyP,
    KeyQ,
    KeyR,
    KeyS,
    KeyT,
    KeyU,
    KeyV,
    KeyW,
    KeyX,
    KeyY,
    KeyZ,
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    Space,
    Enter,
    Escape,
    Tab,
    Backspace,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
}

/// Complete ordered list of every [`PlatformKey`] variant.
pub const ALL_PLATFORM_KEYS: [PlatformKey; 63] = [
    PlatformKey::KeyA,
    PlatformKey::KeyB,
    PlatformKey::KeyC,
    PlatformKey::KeyD,
    PlatformKey::KeyE,
    PlatformKey::KeyF,
    PlatformKey::KeyG,
    PlatformKey::KeyH,
    PlatformKey::KeyI,
    PlatformKey::KeyJ,
    PlatformKey::KeyK,
    PlatformKey::KeyL,
    PlatformKey::KeyM,
    PlatformKey::KeyN,
    PlatformKey::KeyO,
    PlatformKey::KeyP,
    PlatformKey::KeyQ,
    PlatformKey::KeyR,
    PlatformKey::KeyS,
    PlatformKey::KeyT,
    PlatformKey::KeyU,
    PlatformKey::KeyV,
    PlatformKey::KeyW,
    PlatformKey::KeyX,
    PlatformKey::KeyY,
    PlatformKey::KeyZ,
    PlatformKey::Digit0,
    PlatformKey::Digit1,
    PlatformKey::Digit2,
    PlatformKey::Digit3,
    PlatformKey::Digit4,
    PlatformKey::Digit5,
    PlatformKey::Digit6,
    PlatformKey::Digit7,
    PlatformKey::Digit8,
    PlatformKey::Digit9,
    PlatformKey::Space,
    PlatformKey::Enter,
    PlatformKey::Escape,
    PlatformKey::Tab,
    PlatformKey::Backspace,
    PlatformKey::ArrowUp,
    PlatformKey::ArrowDown,
    PlatformKey::ArrowLeft,
    PlatformKey::ArrowRight,
    PlatformKey::ShiftLeft,
    PlatformKey::ShiftRight,
    PlatformKey::ControlLeft,
    PlatformKey::ControlRight,
    PlatformKey::AltLeft,
    PlatformKey::AltRight,
    PlatformKey::F1,
    PlatformKey::F2,
    PlatformKey::F3,
    PlatformKey::F4,
    PlatformKey::F5,
    PlatformKey::F6,
    PlatformKey::F7,
    PlatformKey::F8,
    PlatformKey::F9,
    PlatformKey::F10,
    PlatformKey::F11,
    PlatformKey::F12,
];

/// Returns the canonical [`Bindings`] input string for `key` (e.g. `"KeyW"`, `"Space"`, `"ArrowUp"`).
pub const fn canonical_key_name(key: PlatformKey) -> &'static str {
    match key {
        PlatformKey::KeyA => "KeyA",
        PlatformKey::KeyB => "KeyB",
        PlatformKey::KeyC => "KeyC",
        PlatformKey::KeyD => "KeyD",
        PlatformKey::KeyE => "KeyE",
        PlatformKey::KeyF => "KeyF",
        PlatformKey::KeyG => "KeyG",
        PlatformKey::KeyH => "KeyH",
        PlatformKey::KeyI => "KeyI",
        PlatformKey::KeyJ => "KeyJ",
        PlatformKey::KeyK => "KeyK",
        PlatformKey::KeyL => "KeyL",
        PlatformKey::KeyM => "KeyM",
        PlatformKey::KeyN => "KeyN",
        PlatformKey::KeyO => "KeyO",
        PlatformKey::KeyP => "KeyP",
        PlatformKey::KeyQ => "KeyQ",
        PlatformKey::KeyR => "KeyR",
        PlatformKey::KeyS => "KeyS",
        PlatformKey::KeyT => "KeyT",
        PlatformKey::KeyU => "KeyU",
        PlatformKey::KeyV => "KeyV",
        PlatformKey::KeyW => "KeyW",
        PlatformKey::KeyX => "KeyX",
        PlatformKey::KeyY => "KeyY",
        PlatformKey::KeyZ => "KeyZ",
        PlatformKey::Digit0 => "Digit0",
        PlatformKey::Digit1 => "Digit1",
        PlatformKey::Digit2 => "Digit2",
        PlatformKey::Digit3 => "Digit3",
        PlatformKey::Digit4 => "Digit4",
        PlatformKey::Digit5 => "Digit5",
        PlatformKey::Digit6 => "Digit6",
        PlatformKey::Digit7 => "Digit7",
        PlatformKey::Digit8 => "Digit8",
        PlatformKey::Digit9 => "Digit9",
        PlatformKey::Space => "Space",
        PlatformKey::Enter => "Enter",
        PlatformKey::Escape => "Escape",
        PlatformKey::Tab => "Tab",
        PlatformKey::Backspace => "Backspace",
        PlatformKey::ArrowUp => "ArrowUp",
        PlatformKey::ArrowDown => "ArrowDown",
        PlatformKey::ArrowLeft => "ArrowLeft",
        PlatformKey::ArrowRight => "ArrowRight",
        PlatformKey::ShiftLeft => "ShiftLeft",
        PlatformKey::ShiftRight => "ShiftRight",
        PlatformKey::ControlLeft => "ControlLeft",
        PlatformKey::ControlRight => "ControlRight",
        PlatformKey::AltLeft => "AltLeft",
        PlatformKey::AltRight => "AltRight",
        PlatformKey::F1 => "F1",
        PlatformKey::F2 => "F2",
        PlatformKey::F3 => "F3",
        PlatformKey::F4 => "F4",
        PlatformKey::F5 => "F5",
        PlatformKey::F6 => "F6",
        PlatformKey::F7 => "F7",
        PlatformKey::F8 => "F8",
        PlatformKey::F9 => "F9",
        PlatformKey::F10 => "F10",
        PlatformKey::F11 => "F11",
        PlatformKey::F12 => "F12",
    }
}

/// Platform-neutral mouse buttons mapped to canonical [`Bindings`] names (`"Mouse0"`..`"Mouse4"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlatformMouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
}

/// Complete ordered list of every [`PlatformMouseButton`] variant.
pub const ALL_MOUSE_BUTTONS: [PlatformMouseButton; 5] = [
    PlatformMouseButton::Left,
    PlatformMouseButton::Right,
    PlatformMouseButton::Middle,
    PlatformMouseButton::Back,
    PlatformMouseButton::Forward,
];

/// Returns the canonical [`Bindings`] input string for `button` (`"Mouse0"`..`"Mouse4"`).
pub const fn canonical_mouse_button(button: PlatformMouseButton) -> &'static str {
    match button {
        PlatformMouseButton::Left => "Mouse0",
        PlatformMouseButton::Right => "Mouse1",
        PlatformMouseButton::Middle => "Mouse2",
        PlatformMouseButton::Back => "Mouse3",
        PlatformMouseButton::Forward => "Mouse4",
    }
}

/// Platform-neutral input and window lifecycle events consumed by [`LiveSession`].
#[derive(Clone, Debug, PartialEq)]
pub enum PlatformEvent {
    /// Physical key press (`down = true`) or release (`down = false`).
    Key { key: PlatformKey, down: bool },
    /// Mouse button press (`down = true`) or release (`down = false`).
    MouseButton {
        button: PlatformMouseButton,
        down: bool,
    },
    /// Cursor position `(x, y)` in surface pixels and motion delta `(dx, dy)`.
    MouseMove { pos: (f32, f32), delta: (f32, f32) },
    /// Scroll wheel delta `(dx, dy)` in lines.
    Wheel { dx: f32, dy: f32 },
    /// Surface resized to physical pixels `(width, height)`. `0x0` (minimized) is valid.
    Resized { width: u32, height: u32 },
    /// Window focus changed. `Focused(false)` releases all held bindings.
    Focused(bool),
    /// Window occlusion changed. `Occluded(true)` pauses presentation redraws.
    Occluded(bool),
    /// Host requested closing the window cleanly.
    CloseRequested,
}

/// Deterministic fixed-timestep accumulator with stall clamping and anti-spiral shedding.
///
/// `PartialEq` compares all observable clock state, including pending time-drop and
/// reset flags reported by [`Self::last_time_dropped`].
#[derive(Clone, Debug, PartialEq)]
pub struct FixedStepClock {
    tick_hz: u32,
    fixed_dt_s: f64,
    max_frame_dt_s: f64,
    max_substeps: u32,
    accumulator_s: f64,
    last_time_dropped: bool,
    reset_since_advance: bool,
}

impl FixedStepClock {
    /// Constructs a fixed-step clock for a `tick_hz` simulation.
    pub fn new(tick_hz: u32, max_frame_dt_s: f64, max_substeps: u32) -> Result<Self, Error> {
        if tick_hz == 0 {
            return Err(Error::new("E-USAGE", "tick_hz must be >= 1"));
        }
        if !max_frame_dt_s.is_finite() || max_frame_dt_s <= 0.0 {
            return Err(Error::new(
                "E-USAGE",
                format!("max_frame_dt_s must be finite and > 0.0, got {max_frame_dt_s}"),
            ));
        }
        if max_substeps == 0 || max_substeps > MAX_SUBSTEPS_LIMIT {
            return Err(Error::new(
                "E-USAGE",
                format!("max_substeps {max_substeps} must be in 1..={MAX_SUBSTEPS_LIMIT}"),
            ));
        }
        Ok(Self {
            tick_hz,
            fixed_dt_s: 1.0 / f64::from(tick_hz),
            max_frame_dt_s,
            max_substeps,
            accumulator_s: 0.0,
            last_time_dropped: false,
            reset_since_advance: false,
        })
    }

    /// Simulation tick rate in Hz.
    #[inline]
    pub fn tick_hz(&self) -> u32 {
        self.tick_hz
    }

    /// Duration of one fixed simulation tick in seconds (`1.0 / tick_hz`).
    #[inline]
    pub fn fixed_dt_s(&self) -> f64 {
        self.fixed_dt_s
    }

    /// Unconsumed sub-tick remainder currently buffered in seconds.
    #[inline]
    pub fn accumulator_s(&self) -> f64 {
        self.accumulator_s
    }

    /// Unconsumed sub-tick remainder as a normalized fraction clamped to `[0.0, 1.0]`.
    ///
    /// Returns `0.0` at startup, right after [`Self::reset_accumulator`], after
    /// anti-spiral shedding discards excess remainder, or after an intentional early stop via
    /// [`LiveSession::step_frame_until`] / [`LiveSession::step_with_timed_events_until`].
    /// Never affects simulation stepping.
    #[inline]
    pub fn alpha(&self) -> f64 {
        let clamped = dmath::clamp_f64(self.accumulator_s / self.fixed_dt_s, 0.0, 1.0);
        if clamped == 0.0 { 0.0 } else { clamped }
    }

    /// Returns `true` when the most recent [`Self::advance`] clamped a finite stall delta
    /// (`raw_dt_s.is_finite() && raw_dt_s > max_frame_dt_s`), shed anti-spiral excess
    /// remainder at `max_substeps`, followed a [`Self::reset_accumulator`] call (also
    /// `true` immediately after `reset_accumulator` before the next `advance`), or when an
    /// intentional early stop via [`LiveSession::step_frame_until`] /
    /// [`LiveSession::step_with_timed_events_until`] discarded unexecuted ticks or a
    /// buffered sub-tick remainder (`> fixed_dt_s * 1e-9`).
    ///
    /// Non-finite (`NaN`, `±inf`) or non-positive (`<= 0.0`) deltas are ignored by
    /// `advance` (returning `0` ticks) and clear `last_time_dropped` unless a
    /// `reset_accumulator` was pending.
    #[inline]
    pub fn last_time_dropped(&self) -> bool {
        self.last_time_dropped
    }

    /// Discards any buffered sub-tick remainder (e.g. when resuming from minimization
    /// or occlusion) and marks a time discontinuity for the next extraction.
    #[inline]
    pub fn reset_accumulator(&mut self) {
        self.accumulator_s = 0.0;
        self.last_time_dropped = true;
        self.reset_since_advance = true;
    }

    /// Discards any unexecuted fixed ticks and buffered sub-tick remainder after an
    /// intentional early stop (`ControlFlow::Break(())`), without arming
    /// `reset_since_advance` for the following frame.
    #[inline]
    fn drop_frame_remainder(&mut self, unexecuted_ticks: u32) {
        let eps = self.fixed_dt_s * STEP_EPS_RATIO;
        let dropped_remainder = unexecuted_ticks > 0 || self.accumulator_s > eps;
        self.accumulator_s = 0.0;
        if dropped_remainder {
            self.last_time_dropped = true;
        }
        self.reset_since_advance = false;
    }

    /// Feeds one display frame delta (`raw_dt_s`) and returns the number of fixed
    /// simulation ticks to step (`0..=max_substeps`).
    ///
    /// Non-finite or non-positive deltas return `0` without corrupting the
    /// accumulator. Finite deltas larger than `max_frame_dt_s` are clamped. If the
    /// accumulator still holds at least one whole tick after `max_substeps`
    /// steps, excess remainder is shed (`accumulator_s = 0.0`) to prevent
    /// spiral-of-death lag accumulation.
    pub fn advance(&mut self, raw_dt_s: f64) -> u32 {
        let was_reset = std::mem::take(&mut self.reset_since_advance);
        if !raw_dt_s.is_finite() || raw_dt_s <= 0.0 {
            self.last_time_dropped = was_reset;
            return 0;
        }
        let clamped = raw_dt_s > self.max_frame_dt_s;
        let clamped_dt = dmath::min_f64(raw_dt_s, self.max_frame_dt_s);
        self.accumulator_s += clamped_dt;

        let eps = self.fixed_dt_s * STEP_EPS_RATIO;
        let mut ticks = 0u32;
        while ticks < self.max_substeps && self.accumulator_s + eps >= self.fixed_dt_s {
            self.accumulator_s = dmath::max_f64(self.accumulator_s - self.fixed_dt_s, 0.0);
            ticks += 1;
        }
        let mut shed = false;
        if ticks == self.max_substeps && self.accumulator_s + eps >= self.fixed_dt_s {
            self.accumulator_s = 0.0;
            shed = true;
        }
        self.last_time_dropped = clamped || shed || was_reset;
        ticks
    }
}

/// Read-only presentation extraction context passed to opt-in desktop frame extractors.
///
/// Combines the committed deterministic [`Sim`] with the session's clamped fixed-step
/// presentation fraction (`alpha`) and redraw metadata so games can interpolate
/// caller-owned previous/current poses smoothly across uneven redraws (`40 / 42 / 45 /
/// 60 / 120 / 144 Hz`) without changing hit ticks, [`InputRecord`]s, or `Renderer` state.
///
/// # Policy for First Frame, Pause, Resume, and Dropped Time
/// - **First frame (`tick == 0`, startup):** `alpha() == 0.0`, `time_dropped() == false`.
///   Initialize `prev_pose = curr_pose` from tick-0 state before launching `DesktopRunner`
///   if you want the very first `0 -> 1` tick transition to interpolate smoothly.
/// - **Normal redraw (including zero-step redraws):** `alpha()` is
///   `clamp(accumulator_s / fixed_dt_s, 0.0, 1.0)` (`[0.0, 1.0)`), advancing smoothly
///   even across consecutive draws at the same `sim().tick()`.
/// - **Paused (`scrim_core::Time::paused == true`):** `paused() == true` and
///   `alpha() == 1.0` so a paused frame holds the latest committed pose cleanly instead
///   of oscillating as the host accumulator ticks over no-op paused steps.
/// - **Stall clamp, anti-spiral drop, minimize/occlusion resume, or early stop with
///   discarded remainder:** `time_dropped() == true` on the affected redraw
///   (`alpha() == 1.0` while paused, and `0.0` when unpaused immediately after shed,
///   reset, or early stop via [`LiveSession::step_frame_until`] /
///   [`LiveSession::step_with_timed_events_until`]; stall clamps without shedding and
///   resumes followed by a positive sub-tick `dt` retain their sub-tick `alpha()` in
///   `[0.0, 1.0)`; [`FixedStepClock::alpha`] is always `0.0` immediately after shed,
///   reset, or early stop) so callers can snap their presentation cache cleanly across
///   time discontinuities. Note that an unpaused exact early stop (without a stall clamp,
///   anti-spiral shed, or `reset_accumulator` on that frame, and with zero unexecuted
///   ticks and no sub-tick remainder `> fixed_dt_s * 1e-9`) leaves
///   `time_dropped() == false` and `alpha() == 0.0`, which makes the `PoseCache` example
///   below display `prev_x` (tick `N - 1`) unless the caller sets
///   `scrim_core::Time::paused = true` (`paused() == true`, `alpha() == 1.0`) or passes
///   `cut_or_impact = true` to `PoseCache::on_tick` on the stop tick so all frame
///   schedules present the exact same stopped pose `N`.
/// - **Read-only contract:** Must not mutate reflected `Sim::world` state; interpolation,
///   previous/current pose storage, and impact/cut snapping remain caller-owned.
///
/// # Previous/Current Pose Interpolation Example
/// ```no_run
/// # use scrim_core::Sim;
/// # use scrim_platform::ExtractContext;
/// struct PoseCache {
///     prev_x: f32,
///     curr_x: f32,
///     initialized: bool,
/// }
///
/// impl PoseCache {
///     // Optional: call once with tick-0 state before `DesktopRunner::run` so tick 0 -> 1 blends.
///     // Call from `DesktopRunner::with_tick_observer` once per committed tick.
///     fn on_tick(&mut self, sample_x: f32, cut_or_impact: bool) {
///         if !self.initialized || cut_or_impact {
///             self.prev_x = sample_x;
///             self.curr_x = sample_x;
///             self.initialized = true;
///         } else {
///             self.prev_x = self.curr_x;
///             self.curr_x = sample_x;
///         }
///     }
///
///     // Call from `DesktopRunner::with_context` on every redraw.
///     fn presented_x(&mut self, ctx: &ExtractContext<'_>, latest_x: f32) -> f32 {
///         if !self.initialized || ctx.time_dropped() || ctx.paused() {
///             self.prev_x = latest_x;
///             self.curr_x = latest_x;
///             self.initialized = true;
///             return latest_x;
///         }
///         let a = ctx.alpha() as f32;
///         self.prev_x + (self.curr_x - self.prev_x) * a
///     }
/// }
/// ```
#[derive(Clone, Copy)]
pub struct ExtractContext<'a> {
    sim: &'a Sim,
    alpha: f64,
    ticks_committed: u32,
    paused: bool,
    time_dropped: bool,
}

impl std::fmt::Debug for ExtractContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractContext")
            .field("tick", &self.sim.tick())
            .field("alpha", &self.alpha)
            .field("ticks_committed", &self.ticks_committed)
            .field("paused", &self.paused)
            .field("time_dropped", &self.time_dropped)
            .finish()
    }
}

impl<'a> ExtractContext<'a> {
    /// Shared reference to the committed deterministic simulation.
    #[inline]
    pub fn sim(&self) -> &'a Sim {
        self.sim
    }

    /// Clamped presentation interpolation fraction in `[0.0, 1.0]`.
    ///
    /// Equal to `1.0` while `scrim_core::Time::paused` is `true`, and otherwise
    /// equal to [`FixedStepClock::alpha`].
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Number of fixed simulation ticks committed during this redraw (`0..=max_substeps`).
    #[inline]
    pub fn ticks_committed(&self) -> u32 {
        self.ticks_committed
    }

    /// Whether `scrim_core::Time::paused` is currently `true`.
    #[inline]
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Whether stall clamping, anti-spiral shedding, a minimize/occlusion resume, or an
    /// early stop with discarded remainder dropped wall time on this redraw.
    #[inline]
    pub fn time_dropped(&self) -> bool {
        self.time_dropped
    }
}

/// Display-free live simulation controller bridging host events, [`Bindings`],
/// [`FixedStepClock`], and [`Sim`] / [`InputRecord`].
pub struct LiveSession {
    sim: Sim,
    bindings: Bindings,
    clock: FixedStepClock,
    surface_size: (u32, u32),
    focused: bool,
    occluded: bool,
    close_requested: bool,
}

impl LiveSession {
    /// Creates a new [`LiveSession`] validated against `cfg` and `sim.tick_hz()`.
    pub fn new(sim: Sim, bindings: Bindings, cfg: &PlatformConfig) -> Result<Self, Error> {
        cfg.validate()?;
        let clock = FixedStepClock::new(sim.tick_hz(), cfg.max_frame_dt_s, cfg.max_substeps)?;
        Ok(Self {
            sim,
            bindings,
            clock,
            surface_size: cfg.initial_size,
            focused: true,
            occluded: false,
            close_requested: false,
        })
    }

    /// Routes one [`PlatformEvent`] into the session and its [`Bindings`].
    ///
    /// - Input events (`Key`, `MouseButton`, `MouseMove`, `Wheel`) are ignored
    ///   while unfocused so background windows never inject ghost inputs.
    /// - `Focused(false)` calls [`Bindings::release_all`] so held keys, buttons,
    ///   and axes never stick across focus loss. It does not retract edges,
    ///   deltas, or bound commands already written to [`Sim`] by earlier
    ///   [`Self::handle_event`] calls before the next fixed tick; hosts that
    ///   need to cancel uncommitted sub-tick gameplay input on focus loss or
    ///   modal open should stage gameplay events only while [`Self::focused`]
    ///   is `true`, stamped with
    ///   `self.sim().tick() as f64 * self.clock().fixed_dt_s()`, clear the
    ///   staged buffer on interruption, and consume it via
    ///   [`Self::step_with_timed_events`] or
    ///   [`Self::step_with_timed_events_until`] (see
    ///   `docs/GAME_GUIDE.md#route-input`).
    /// - `Resized { width: 0, height: 0 }` is accepted cleanly and suppresses
    ///   rendering via [`Self::should_render`].
    pub fn handle_event(&mut self, event: PlatformEvent) -> Result<(), Error> {
        match event {
            PlatformEvent::Key { key, down } => {
                if self.focused {
                    self.bindings
                        .press(&mut self.sim, canonical_key_name(key), down)?;
                }
            }
            PlatformEvent::MouseButton { button, down } => {
                if self.focused {
                    self.bindings
                        .press(&mut self.sim, canonical_mouse_button(button), down)?;
                }
            }
            PlatformEvent::MouseMove { pos, delta } => {
                if self.focused {
                    self.bindings
                        .mouse_move(&mut self.sim, pos, delta, self.surface_size)?;
                }
            }
            PlatformEvent::Wheel { dx, dy } => {
                if self.focused {
                    self.bindings.wheel(&mut self.sim, dx, dy)?;
                }
            }
            PlatformEvent::Resized { width, height } => {
                self.surface_size = (width, height);
            }
            PlatformEvent::Focused(focused) => {
                if !focused {
                    self.bindings.release_all(&mut self.sim)?;
                }
                self.focused = focused;
            }
            PlatformEvent::Occluded(occluded) => {
                self.occluded = occluded;
            }
            PlatformEvent::CloseRequested => {
                self.close_requested = true;
            }
        }
        Ok(())
    }

    /// Advances the fixed-timestep accumulator by `raw_dt_s` and executes every
    /// due simulation tick.
    ///
    /// Always integrates [`Bindings::advance`] with the simulation's fixed tick
    /// duration (`1.0 / sim.tick_hz()`), never the variable display frame delta.
    pub fn step_frame(&mut self, raw_dt_s: f64) -> Result<u32, Error> {
        self.step_frame_observing(raw_dt_s, |_| {})
    }

    /// Advances the fixed-timestep accumulator by `raw_dt_s`, executes every
    /// due simulation tick, and invokes `on_tick` once immediately after each
    /// successfully committed fixed tick.
    ///
    /// - Zero-step frames, non-finite/non-positive deltas, and excess time shed
    ///   by `max_frame_dt_s` / `max_substeps` emit zero callbacks.
    /// - If [`Bindings::advance`] or [`Sim::step`] returns `Err`, the failed
    ///   tick is never reported to `on_tick`.
    /// - Read-only contract: `on_tick` receives `&Sim` and must not mutate
    ///   reflected `Sim::world` state (draining hash-invisible `World` host
    ///   observers via `observer_mut` is safe); under this contract, observation
    ///   never alters `Sim::hash`, snapshots, or the captured [`InputRecord`].
    pub fn step_frame_observing(
        &mut self,
        raw_dt_s: f64,
        mut on_tick: impl FnMut(&Sim),
    ) -> Result<u32, Error> {
        self.step_frame_until(raw_dt_s, |sim| {
            on_tick(sim);
            ControlFlow::Continue(())
        })
    }

    /// Advances the fixed-timestep accumulator by `raw_dt_s`, executes due
    /// simulation ticks, and invokes `on_tick` once immediately after each
    /// successfully committed fixed tick — stopping the frame immediately when
    /// `on_tick` returns [`ControlFlow::Break`].
    ///
    /// Returns the actual number of committed ticks (`0..=max_substeps`).
    ///
    /// # Remainder-Drop & Extraction Contract
    /// - When `on_tick` returns [`ControlFlow::Break`], remaining unexecuted
    ///   due ticks from this frame are skipped and [`FixedStepClock::accumulator_s`]
    ///   is cleared to `0.0` ([`FixedStepClock::alpha`] is `0.0`;
    ///   [`ExtractContext::alpha`] is `0.0` when unpaused and `1.0` while paused).
    /// - [`FixedStepClock::last_time_dropped`] (and therefore
    ///   [`ExtractContext::time_dropped`] for this frame) is raised to `true`
    ///   whenever unexecuted ticks or a buffered sub-tick remainder
    ///   (`> fixed_dt_s * 1e-9`) were discarded — preserving any drop already
    ///   recorded by stall clamping, anti-spiral shedding, or
    ///   [`FixedStepClock::reset_accumulator`], without arming a sticky reset on
    ///   the following frame after resume.
    /// - When freezing presentation on an early-stop tick `N` with a previous/current
    ///   pose interpolator (see [`ExtractContext`]), an unpaused exact stop
    ///   (`time_dropped() == false`, `alpha() == 0.0`) still interpolates at `prev_pose`
    ///   (tick `N - 1`) whereas a discarded-remainder stop (`time_dropped() == true`)
    ///   snaps to `curr_pose` (tick `N`). To present identical pose `N` across all frame
    ///   schedules, either set `scrim_core::Time::paused = true` (`paused() == true`,
    ///   `alpha() == 1.0`) or snap the presentation cache explicitly on the stop tick.
    /// - When `on_tick` always returns [`ControlFlow::Continue`], behavior is
    ///   bit-identical to [`Self::step_frame_observing`].
    /// - Non-finite/non-positive deltas emit zero callbacks and leave the accumulator
    ///   untouched; positive sub-tick deltas that do not cross a tick boundary
    ///   (zero-step frames) emit zero callbacks and accumulate normally without
    ///   discarding remainder. Excess time shed by `max_frame_dt_s` / `max_substeps`
    ///   emits zero callbacks.
    /// - If [`Bindings::advance`] or [`Sim::step`] returns `Err`, the failed
    ///   tick is never reported to `on_tick`.
    /// - Read-only contract: `on_tick` receives `&Sim` and must not mutate
    ///   reflected `Sim::world` state (draining hash-invisible `World` host
    ///   observers via `observer_mut` is safe).
    pub fn step_frame_until(
        &mut self,
        raw_dt_s: f64,
        mut on_tick: impl FnMut(&Sim) -> ControlFlow<()>,
    ) -> Result<u32, Error> {
        let ticks = self.clock.advance(raw_dt_s);
        let fixed_dt_s = self.clock.fixed_dt_s();
        let mut committed = 0u32;
        while committed < ticks {
            self.bindings.advance(&mut self.sim, fixed_dt_s)?;
            self.sim.step()?;
            committed += 1;
            if on_tick(&self.sim).is_break() {
                self.clock.drop_frame_remainder(ticks - committed);
                return Ok(committed);
            }
        }
        Ok(committed)
    }

    /// Advances by `raw_dt_s` while dispatching timed [`PlatformEvent`]s onto
    /// their exact fixed-tick intervals `[tick * dt, (tick + 1) * dt)`.
    ///
    /// Events with timestamps falling in tick `k`'s interval are dispatched in
    /// stable chronological order immediately before tick `k` runs, leaving
    /// later events in `pending`. Because tick assignment depends solely on
    /// `sim.tick()` and `fixed_dt_s`, replaying the same timed event stream
    /// across arbitrary display schedules (`30 / 60 / 120 / 144 Hz`) produces
    /// bit-exact identical [`InputRecord`]s and simulation hashes.
    pub fn step_with_timed_events(
        &mut self,
        raw_dt_s: f64,
        pending: &mut Vec<(f64, PlatformEvent)>,
    ) -> Result<u32, Error> {
        self.step_with_timed_events_observing(raw_dt_s, pending, |_| {})
    }

    /// Advances by `raw_dt_s` while dispatching timed [`PlatformEvent`]s onto
    /// their exact fixed-tick intervals and invoking `on_tick` once immediately
    /// after each successfully committed fixed tick.
    ///
    /// Semantics match [`Self::step_with_timed_events`] and
    /// [`Self::step_frame_observing`]: zero-step frames and clamped-away excess
    /// time emit nothing, failed event dispatch / step calls never report the
    /// failed tick, and `on_tick` receives `&Sim` under a read-only contract
    /// (must not mutate reflected `Sim::world` state).
    pub fn step_with_timed_events_observing(
        &mut self,
        raw_dt_s: f64,
        pending: &mut Vec<(f64, PlatformEvent)>,
        mut on_tick: impl FnMut(&Sim),
    ) -> Result<u32, Error> {
        self.step_with_timed_events_until(raw_dt_s, pending, |sim| {
            on_tick(sim);
            ControlFlow::Continue(())
        })
    }

    /// Advances by `raw_dt_s` while dispatching timed [`PlatformEvent`]s onto
    /// their exact fixed-tick intervals and invoking `on_tick` once immediately
    /// after each successfully committed fixed tick — stopping the frame
    /// immediately when `on_tick` returns [`ControlFlow::Break`].
    ///
    /// Returns the actual number of committed ticks (`0..=max_substeps`).
    ///
    /// - Timed events with timestamps after the last executed tick's interval
    ///   remain untouched in `pending` so resuming after the stop dispatches
    ///   them on their exact scheduled ticks.
    /// - Remainder-drop, [`FixedStepClock::last_time_dropped`] /
    ///   [`ExtractContext::time_dropped`] reporting, zero-step, error, and
    ///   read-only contracts match [`Self::step_frame_until`].
    /// - When `on_tick` always returns [`ControlFlow::Continue`], behavior is
    ///   bit-identical to [`Self::step_with_timed_events_observing`].
    pub fn step_with_timed_events_until(
        &mut self,
        raw_dt_s: f64,
        pending: &mut Vec<(f64, PlatformEvent)>,
        mut on_tick: impl FnMut(&Sim) -> ControlFlow<()>,
    ) -> Result<u32, Error> {
        for (t, _) in pending.iter() {
            if !t.is_finite() || *t < 0.0 {
                return Err(Error::path(format!(
                    "timed platform event timestamp must be finite and >= 0.0, got {t}"
                )));
            }
        }
        let ticks = self.clock.advance(raw_dt_s);
        let fixed_dt_s = self.clock.fixed_dt_s();
        let eps = fixed_dt_s * STEP_EPS_RATIO;
        let canon_t = |t: f64| if t == 0.0 { 0.0 } else { t };
        let mut committed = 0u32;

        while committed < ticks {
            let next_tick_end_s = (self.sim.tick().saturating_add(1) as f64) * fixed_dt_s - eps;
            let mut due = Vec::new();
            let mut later = Vec::with_capacity(pending.len());
            for item in pending.drain(..) {
                if item.0 < next_tick_end_s {
                    due.push(item);
                } else {
                    later.push(item);
                }
            }
            *pending = later;
            due.sort_by(|a, b| canon_t(a.0).total_cmp(&canon_t(b.0)));
            for (_, event) in due {
                self.handle_event(event)?;
            }
            self.bindings.advance(&mut self.sim, fixed_dt_s)?;
            self.sim.step()?;
            committed += 1;
            if on_tick(&self.sim).is_break() {
                self.clock.drop_frame_remainder(ticks - committed);
                return Ok(committed);
            }
        }
        Ok(committed)
    }

    /// Returns `true` when the surface has non-zero dimensions and is not occluded.
    #[inline]
    pub fn should_render(&self) -> bool {
        self.surface_size.0 > 0 && self.surface_size.1 > 0 && !self.occluded
    }

    /// Current surface physical pixel size `(width, height)`.
    #[inline]
    pub fn surface_size(&self) -> (u32, u32) {
        self.surface_size
    }

    /// Whether the window currently has keyboard/pointer focus.
    #[inline]
    pub fn focused(&self) -> bool {
        self.focused
    }

    /// Whether the window is currently occluded.
    #[inline]
    pub fn occluded(&self) -> bool {
        self.occluded
    }

    /// Whether a close request has been received.
    #[inline]
    pub fn close_requested(&self) -> bool {
        self.close_requested
    }

    /// Whether `scrim_core::Time::paused` is currently `true` in the simulation world.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.sim
            .world
            .try_resource::<scrim_core::Time>()
            .is_ok_and(|t| t.paused)
    }

    /// Presentation interpolation fraction in `[0.0, 1.0]` derived from the session's
    /// fixed-step clock and pause state.
    ///
    /// Returns `1.0` while `scrim_core::Time::paused` is `true` so paused frames hold
    /// the latest committed state without oscillating; otherwise returns
    /// [`FixedStepClock::alpha`].
    #[inline]
    pub fn presentation_alpha(&self) -> f64 {
        if self.is_paused() {
            1.0
        } else {
            self.clock.alpha()
        }
    }

    /// Builds a read-only [`ExtractContext`] for a redraw after `ticks_committed` fixed
    /// simulation ticks ran.
    #[inline]
    pub fn extract_context(&self, ticks_committed: u32) -> ExtractContext<'_> {
        self.extract_context_with_drop(ticks_committed, false)
    }

    /// Internal helper used by the desktop runner to combine clock time-drop status with
    /// window minimize/occlusion resume discontinuities.
    #[cfg_attr(not(feature = "window"), allow(dead_code))]
    #[inline]
    pub(crate) fn extract_context_with_drop(
        &self,
        ticks_committed: u32,
        extra_time_dropped: bool,
    ) -> ExtractContext<'_> {
        let paused = self.is_paused();
        let alpha = if paused { 1.0 } else { self.clock.alpha() };
        ExtractContext {
            sim: &self.sim,
            alpha,
            ticks_committed,
            paused,
            time_dropped: self.clock.last_time_dropped() || extra_time_dropped,
        }
    }

    /// Shared reference to the fixed-timestep clock.
    #[inline]
    pub fn clock(&self) -> &FixedStepClock {
        &self.clock
    }

    /// Mutable reference to the fixed-timestep clock.
    #[inline]
    pub fn clock_mut(&mut self) -> &mut FixedStepClock {
        &mut self.clock
    }

    /// Shared reference to the underlying deterministic simulation.
    #[inline]
    pub fn sim(&self) -> &Sim {
        &self.sim
    }

    /// Mutable reference to the underlying deterministic simulation.
    #[inline]
    pub fn sim_mut(&mut self) -> &mut Sim {
        &mut self.sim
    }

    /// Shared reference to the active input bindings.
    #[inline]
    pub fn bindings(&self) -> &Bindings {
        &self.bindings
    }

    /// Mutable reference to the active input bindings.
    #[inline]
    pub fn bindings_mut(&mut self) -> &mut Bindings {
        &mut self.bindings
    }

    /// Exports the lossless [`InputRecord`] captured during this live session.
    pub fn record(&self) -> InputRecord {
        self.sim.record()
    }

    /// Consumes the session and returns its `(Sim, Bindings)` pair.
    pub fn into_parts(self) -> (Sim, Bindings) {
        (self.sim, self.bindings)
    }
}
