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
//!   opt-in early-stop catch-up stepping via [`LiveSession::step_frame_until`] and
//!   [`LiveSession::step_with_timed_events_until`] (`FnMut(&Sim) -> std::ops::ControlFlow<()>`),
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
//!   passing [`ExtractContext`]), optional post-tonemap overlays, read-only
//!   post-tick `FnMut(&Sim)` observers (invoked once after each committed fixed
//!   tick, matching [`LiveSession::step_frame_observing`] and
//!   [`LiveSession::step_with_timed_events_observing`]), and one-shot
//!   `with_renderer_init` startup hooks (e.g. `Renderer::warm_surface_shaders`
//!   before frame 0, also available on `OverlappedDesktopRunner`), and opt-in
//!   lower-resolution 3D rendering (`with_scene_scale` on `DesktopRunner`,
//!   `OverlappedDesktopRunner`, and `OverlappedRenderPipeline`, keeping the
//!   default 1:1 path allocation-free and keeping `OverlayContext` /
//!   `SnapshotOverlayContext` / `LiveSession` input normalization at native
//!   surface resolution), and opt-in runtime-switchable relative pointer capture
//!   (`with_pointer_capture` / `PointerCapture` with `Locked -> Confined -> None`
//!   grab fallback, single-source `DeviceEvent::MouseMotion` routing, and automatic
//!   focus/occlusion/minimize/close/`Drop` release). Under their
//!   read-only contract (without mutating reflected `Sim::world` state; draining
//!   hash-invisible `World` host observers is safe), desktop extractors,
//!   overlays, init hooks, pointer-capture policies, and post-tick observers never affect `Sim::hash`,
//!   snapshots, or the returned [`scrim_core::InputRecord`], and ordinary offline
//!   `Renderer::render` / `scrim clip` captures do not execute desktop overlays.
//! - **Opt-in `scrim-ui` overlay bridge (`ui` feature):** `ui_overlay` exposes
//!   `UiOverlayRenderer` and pure-CPU `composite_ui_on_image` /
//!   `composite_engine_on_image` (and `*_in_space`) helpers so a single shared
//!   `scrim_ui::UiDisplayList` (plus `UiAssets` and optional authored `R8`
//!   `GlyphAtlas`) renders from identical display-list pixels across CPU
//!   reference images, offscreen `Renderer::render` / `Renderer::render_to_view`
//!   recordings, and (when combined with `window`) live desktop `OverlayContext`
//!   or `SnapshotOverlayContext` passes—matching linear-light compositing on
//!   sRGB targets (`*UnormSrgb`) and encoded-space compositing on non-sRGB
//!   `*Unorm` targets—without adding `wgpu` or `winit` to `scrim-ui` and without
//!   adding `scrim-ui` to default or `window`-only builds.
//! - **Opt-in bounded 2-slot overlapped pipeline (`window` or `ui` feature):**
//!   `pipeline` exposes `OverlappedRenderPipeline`, `OverlapConfig`,
//!   `OverlapPacingPolicy`, `OverlappedFrameMetrics`, `SnapshotOverlayContext`,
//!   `OverlappedTarget`, and `OffscreenTarget` (and under `window`,
//!   `OverlappedDesktopRunner`) for CPU-bound scenes where preparing Frame `N + 1`
//!   (`Frame::reset_from_sim`, extraction, and `OwnedPreparedFrame::prepare`)
//!   overlaps with GPU encoding/submission of Frame `N` on a single render
//!   worker thread. Serial `DesktopRunner` remains the default; `OverlappedDesktopRunner`
//!   keeps `EventLoop`, `Window`, `Surface`, `Sim`, `get_current_texture()`,
//!   `pre_present_notify()`, `queue.present()`, and swapchain reconfiguration
//!   strictly on the main thread while pairing every rendered `Frame` with its
//!   own immutable `Send` overlay snapshot `H` so HUD overlays never desync
//!   1 frame ahead.

#![forbid(unsafe_code)]

#[cfg(any(feature = "window", feature = "ui"))]
pub mod pipeline;
#[cfg(feature = "window")]
mod pointer_capture;
#[cfg(any(feature = "window", feature = "ui"))]
mod scene_scale;
pub mod session;
#[cfg(feature = "ui")]
pub mod ui_overlay;
#[cfg(feature = "window")]
pub mod window;

pub use session::{
    ALL_MOUSE_BUTTONS, ALL_PLATFORM_KEYS, ExtractContext, FixedStepClock, LiveSession,
    MAX_SUBSTEPS_LIMIT, MAX_SURFACE_DIMENSION, MIN_SHADOW_SIZE, PlatformConfig, PlatformEvent,
    PlatformKey, PlatformMouseButton, canonical_key_name, canonical_mouse_button,
};

#[cfg(feature = "ui")]
pub use scrim_ui;
#[cfg(any(feature = "window", feature = "ui"))]
pub use wgpu;

/// Device limits matching `scrim-render`'s downlevel requirements without
/// raising WebGPU baseline caps.
#[cfg(any(feature = "window", feature = "ui"))]
pub fn required_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_color_attachments: 1,
        max_color_attachment_bytes_per_sample: 8,
        max_dynamic_storage_buffers_per_pipeline_layout: 0,
        max_storage_buffers_per_shader_stage: 1,
        max_storage_buffers_in_vertex_stage: 1,
        max_storage_buffers_in_fragment_stage: 1,
        max_storage_textures_per_shader_stage: 0,
        max_storage_textures_in_vertex_stage: 0,
        max_storage_textures_in_fragment_stage: 0,
        ..wgpu::Limits::downlevel_defaults().using_resolution(adapter.clone())
    }
}

#[cfg(any(feature = "window", feature = "ui"))]
pub use pipeline::{
    MAX_OVERLAP_WAIT_MS, OVERLAP_FRAME_SLOTS, OffscreenTarget, OverlapConfig, OverlapPacingPolicy,
    OverlappedFrameMetrics, OverlappedRenderPipeline, OverlappedTarget, SnapshotOverlayContext,
    compute_pre_sample_wait_ms,
};

#[cfg(feature = "ui")]
pub use ui_overlay::{
    UiOverlayBlendSpace, UiOverlayConfig, UiOverlayFilter, UiOverlayRenderer, UiOverlaySizing,
    UiOverlayStats, composite_engine_on_image, composite_engine_on_image_in_space,
    composite_engine_on_image_with_config, composite_ui_on_image, composite_ui_on_image_in_space,
    composite_ui_on_image_with_config,
};

#[cfg(feature = "window")]
pub use window::{
    DesktopRunner, OverlappedDesktopRunner, OverlayContext, PointerCapture, PointerCaptureError,
    PointerCaptureMode, PointerCaptureStatus, PointerGrabMode, clamp_surface_size,
    pick_surface_format, run_desktop, run_desktop_with_overlay, translate_mouse_button,
    translate_physical_key, translate_scroll_delta,
};
