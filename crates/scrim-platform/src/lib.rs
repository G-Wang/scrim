//! Opt-in live desktop presentation layer for **Scrim**.
//!
//! `scrim-platform` lives in its own standalone Cargo workspace excluded from
//! the headless engine workspace so `scrim-core` and `scrim-render` never pull
//! in windowing or display-server dependencies.
//!
//! # Architecture
//!
//! - **Display-free core (always enabled):** [`PlatformConfig`], [`PlatformKey`],
//!   [`PlatformMouseButton`], [`PlatformEvent`], [`FixedStepClock`],
//!   [`ExtractContext`], and [`LiveSession`] implement fixed-timestep accumulation
//!   with stall clamping, clamped sub-tick presentation fractions
//!   ([`FixedStepClock::alpha`] / [`LiveSession::presentation_alpha`]), minimized
//!   `0x0` resize and occlusion guards, focus-loss input release via
//!   [`scrim_core::Bindings::release_all`], fixed-tick [`scrim_core::Bindings::advance`],
//!   and lossless [`scrim_core::InputRecord`] capture that feeds straight back
//!   into `scrim replay`, `scrim inspect`, and `scrim clip`.
//! - **Opt-in desktop window (`window` feature):** `run_desktop` drives a
//!   `winit` event loop with safe `wgpu::Instance::create_surface(Arc<Window>)`
//!   under `#![forbid(unsafe_code)]`, hands the surface-compatible device to
//!   `scrim_render::Renderer::from_device`, renders directly to the swapchain
//!   via `Renderer::render_to_view`, handles all `wgpu::CurrentSurfaceTexture`
//!   states cleanly, and returns the session's [`scrim_core::InputRecord`] on
//!   close. `run_desktop_with_overlay` adds an opt-in post-tonemap presentation
//!   callback (`OverlayContext`) invoked between `Renderer::render_to_view` and
//!   swapchain presentation without depending on `scrim-ui`. `DesktopRunner`
//!   composes opt-in context-aware frame extraction (`DesktopRunner::with_context`
//!   passing [`ExtractContext`]), optional post-tonemap overlays, and read-only
//!   post-tick `FnMut(&Sim)` observers (invoked once after each committed fixed
//!   tick, matching [`LiveSession::step_frame_observing`] and
//!   [`LiveSession::step_with_timed_events_observing`]). Under their read-only
//!   contract (without mutating reflected `Sim::world` state; draining
//!   hash-invisible `World` host observers is safe), desktop extractors,
//!   overlays, and post-tick observers never affect `Sim::hash`, snapshots,
//!   or the returned [`scrim_core::InputRecord`], and ordinary offline
//!   `Renderer::render` / `scrim clip` captures do not execute desktop overlays.

#![forbid(unsafe_code)]

pub mod session;
#[cfg(feature = "window")]
pub mod window;

pub use session::{
    ALL_MOUSE_BUTTONS, ALL_PLATFORM_KEYS, ExtractContext, FixedStepClock, LiveSession,
    MAX_SUBSTEPS_LIMIT, MAX_SURFACE_DIMENSION, MIN_SHADOW_SIZE, PlatformConfig, PlatformEvent,
    PlatformKey, PlatformMouseButton, canonical_key_name, canonical_mouse_button,
};

#[cfg(feature = "window")]
pub use wgpu;

#[cfg(feature = "window")]
pub use window::{
    DesktopRunner, OverlayContext, clamp_surface_size, pick_surface_format, required_limits,
    run_desktop, run_desktop_with_overlay, translate_mouse_button, translate_physical_key,
    translate_scroll_delta,
};
