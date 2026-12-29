//! Display-free live session state machine, fixed-timestep clock, canonical
//! keyboard/mouse translation, and deterministic [`InputRecord`] capture.
//!
//! Everything in this module compiles and runs with zero windowing or GPU
//! dependencies so headless CI and tests can prove stall clamping, focus-loss
//! release, minimized resize/occlusion guards, same-tick tap semantics, and
//! multi-rate (`30 / 60 / 120 / 144 Hz`) replay parity without a display server.

use scrim_core::{Bindings, Error, InputRecord, Sim};
use scrim_math::dmath;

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
#[derive(Clone, Debug, PartialEq)]
pub struct FixedStepClock {
    tick_hz: u32,
    fixed_dt_s: f64,
    max_frame_dt_s: f64,
    max_substeps: u32,
    accumulator_s: f64,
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

    /// Discards any buffered sub-tick remainder (e.g. when resuming from minimization).
    #[inline]
    pub fn reset_accumulator(&mut self) {
        self.accumulator_s = 0.0;
    }

    /// Feeds one display frame delta (`raw_dt_s`) and returns the number of fixed
    /// simulation ticks to step (`0..=max_substeps`).
    ///
    /// Non-finite or non-positive deltas return `0` without corrupting the
    /// accumulator. Deltas larger than `max_frame_dt_s` are clamped. If the
    /// accumulator still holds at least one whole tick after `max_substeps`
    /// steps, excess remainder is shed (`accumulator_s = 0.0`) to prevent
    /// spiral-of-death lag accumulation.
    pub fn advance(&mut self, raw_dt_s: f64) -> u32 {
        if !raw_dt_s.is_finite() || raw_dt_s <= 0.0 {
            return 0;
        }
        let clamped_dt = dmath::min_f64(raw_dt_s, self.max_frame_dt_s);
        self.accumulator_s += clamped_dt;

        let eps = self.fixed_dt_s * STEP_EPS_RATIO;
        let mut ticks = 0u32;
        while ticks < self.max_substeps && self.accumulator_s + eps >= self.fixed_dt_s {
            self.accumulator_s = dmath::max_f64(self.accumulator_s - self.fixed_dt_s, 0.0);
            ticks += 1;
        }
        if ticks == self.max_substeps && self.accumulator_s + eps >= self.fixed_dt_s {
            self.accumulator_s = 0.0;
        }
        ticks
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
    ///   and axes never stick across focus loss.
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
        let ticks = self.clock.advance(raw_dt_s);
        let fixed_dt_s = self.clock.fixed_dt_s();
        for _ in 0..ticks {
            self.bindings.advance(&mut self.sim, fixed_dt_s)?;
            self.sim.step()?;
            on_tick(&self.sim);
        }
        Ok(ticks)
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

        for _ in 0..ticks {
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
            due.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, event) in due {
                self.handle_event(event)?;
            }
            self.bindings.advance(&mut self.sim, fixed_dt_s)?;
            self.sim.step()?;
            on_tick(&self.sim);
        }
        Ok(ticks)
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
