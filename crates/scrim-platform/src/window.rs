//! Opt-in `winit` + `wgpu` desktop window runner built on top of [`LiveSession`]
//! and `scrim-render`'s `Renderer::from_device` / `Renderer::render_to_view` seam.
//!
//! Operates completely under `#![forbid(unsafe_code)]` via safe
//! `wgpu::Instance::create_surface(Arc<Window>)`.

use crate::pipeline::{
    OverlapConfig, OverlappedFrameMetrics, OverlappedRenderPipeline, OverlappedTarget,
    SnapshotOverlayContext,
};
use crate::pointer_capture::{CursorHost, PointerInputController};
pub use crate::pointer_capture::{
    PointerCapture, PointerCaptureError, PointerCaptureMode, PointerCaptureStatus, PointerGrabMode,
};
use crate::scene_scale::{
    SceneBlitter, resolve_scene_size, validate_blit_target, validate_scene_scale,
};
use crate::session::{
    ExtractContext, LiveSession, MAX_SURFACE_DIMENSION, MIN_SHADOW_SIZE, PlatformConfig,
    PlatformEvent, PlatformKey, PlatformMouseButton,
};
use scrim_core::{Bindings, Error, InputRecord, Sim};
use scrim_render::{
    AdapterSummary, BackendPref, Frame, MAX_DIMENSION, MIN_SHADOW_SIZE as RENDER_MIN_SHADOW_SIZE,
    OwnedPreparedFrame, RenderConfig, Renderer, render_err,
};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

const _: () = assert!(MAX_SURFACE_DIMENSION == MAX_DIMENSION);
const _: () = assert!(MIN_SHADOW_SIZE == RENDER_MIN_SHADOW_SIZE);

/// Standard desktop conversion from smooth pixel scroll deltas to line units.
const PIXELS_PER_SCROLL_LINE: f64 = 120.0;
/// Short backoff after `CurrentSurfaceTexture::Timeout` so Wayland/compositor
/// throttling never spins a CPU core at 100%.
const TIMEOUT_BACKOFF: Duration = Duration::from_millis(4);

/// Selects a swapchain format accepted by [`Renderer::from_device`], preferring
/// sRGB formats (`Bgra8UnormSrgb`, `Rgba8UnormSrgb`) before linear fallbacks
/// (`Bgra8Unorm`, `Rgba8Unorm`).
pub fn pick_surface_format(formats: &[wgpu::TextureFormat]) -> Result<wgpu::TextureFormat, Error> {
    const PREFERRED: [wgpu::TextureFormat; 4] = [
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ];
    for candidate in PREFERRED {
        if formats.contains(&candidate) {
            return Ok(candidate);
        }
    }
    Err(render_err(format!(
        "surface exposes no supported RGBA8/BGRA8 swapchain format (available: {formats:?})"
    )))
}

/// Clamps a physical surface size to the bounds accepted by `scrim-render` and
/// the device's `max_texture_dimension_2d`.
///
/// Returns `(0, 0)` whenever either input dimension is zero (minimized window)
/// so callers skip `surface.configure()` and `render_to_view()`.
#[inline]
pub fn clamp_surface_size(width: u32, height: u32, max_tex_dim: u32) -> (u32, u32) {
    if width == 0 || height == 0 || max_tex_dim == 0 {
        return (0, 0);
    }
    let cap = MAX_SURFACE_DIMENSION.min(max_tex_dim);
    (width.min(cap), height.min(cap))
}

pub use crate::required_limits;

/// Translates a `winit` physical key into a canonical [`PlatformKey`].
pub fn translate_physical_key(key: PhysicalKey) -> Option<PlatformKey> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };
    Some(match code {
        KeyCode::KeyA => PlatformKey::KeyA,
        KeyCode::KeyB => PlatformKey::KeyB,
        KeyCode::KeyC => PlatformKey::KeyC,
        KeyCode::KeyD => PlatformKey::KeyD,
        KeyCode::KeyE => PlatformKey::KeyE,
        KeyCode::KeyF => PlatformKey::KeyF,
        KeyCode::KeyG => PlatformKey::KeyG,
        KeyCode::KeyH => PlatformKey::KeyH,
        KeyCode::KeyI => PlatformKey::KeyI,
        KeyCode::KeyJ => PlatformKey::KeyJ,
        KeyCode::KeyK => PlatformKey::KeyK,
        KeyCode::KeyL => PlatformKey::KeyL,
        KeyCode::KeyM => PlatformKey::KeyM,
        KeyCode::KeyN => PlatformKey::KeyN,
        KeyCode::KeyO => PlatformKey::KeyO,
        KeyCode::KeyP => PlatformKey::KeyP,
        KeyCode::KeyQ => PlatformKey::KeyQ,
        KeyCode::KeyR => PlatformKey::KeyR,
        KeyCode::KeyS => PlatformKey::KeyS,
        KeyCode::KeyT => PlatformKey::KeyT,
        KeyCode::KeyU => PlatformKey::KeyU,
        KeyCode::KeyV => PlatformKey::KeyV,
        KeyCode::KeyW => PlatformKey::KeyW,
        KeyCode::KeyX => PlatformKey::KeyX,
        KeyCode::KeyY => PlatformKey::KeyY,
        KeyCode::KeyZ => PlatformKey::KeyZ,
        KeyCode::Digit0 => PlatformKey::Digit0,
        KeyCode::Digit1 => PlatformKey::Digit1,
        KeyCode::Digit2 => PlatformKey::Digit2,
        KeyCode::Digit3 => PlatformKey::Digit3,
        KeyCode::Digit4 => PlatformKey::Digit4,
        KeyCode::Digit5 => PlatformKey::Digit5,
        KeyCode::Digit6 => PlatformKey::Digit6,
        KeyCode::Digit7 => PlatformKey::Digit7,
        KeyCode::Digit8 => PlatformKey::Digit8,
        KeyCode::Digit9 => PlatformKey::Digit9,
        KeyCode::Space => PlatformKey::Space,
        KeyCode::Enter => PlatformKey::Enter,
        KeyCode::Escape => PlatformKey::Escape,
        KeyCode::Tab => PlatformKey::Tab,
        KeyCode::Backspace => PlatformKey::Backspace,
        KeyCode::ArrowUp => PlatformKey::ArrowUp,
        KeyCode::ArrowDown => PlatformKey::ArrowDown,
        KeyCode::ArrowLeft => PlatformKey::ArrowLeft,
        KeyCode::ArrowRight => PlatformKey::ArrowRight,
        KeyCode::ShiftLeft => PlatformKey::ShiftLeft,
        KeyCode::ShiftRight => PlatformKey::ShiftRight,
        KeyCode::ControlLeft => PlatformKey::ControlLeft,
        KeyCode::ControlRight => PlatformKey::ControlRight,
        KeyCode::AltLeft => PlatformKey::AltLeft,
        KeyCode::AltRight => PlatformKey::AltRight,
        KeyCode::F1 => PlatformKey::F1,
        KeyCode::F2 => PlatformKey::F2,
        KeyCode::F3 => PlatformKey::F3,
        KeyCode::F4 => PlatformKey::F4,
        KeyCode::F5 => PlatformKey::F5,
        KeyCode::F6 => PlatformKey::F6,
        KeyCode::F7 => PlatformKey::F7,
        KeyCode::F8 => PlatformKey::F8,
        KeyCode::F9 => PlatformKey::F9,
        KeyCode::F10 => PlatformKey::F10,
        KeyCode::F11 => PlatformKey::F11,
        KeyCode::F12 => PlatformKey::F12,
        _ => return None,
    })
}

/// Translates a `winit` mouse button into a canonical [`PlatformMouseButton`].
pub fn translate_mouse_button(button: MouseButton) -> Option<PlatformMouseButton> {
    Some(match button {
        MouseButton::Left => PlatformMouseButton::Left,
        MouseButton::Right => PlatformMouseButton::Right,
        MouseButton::Middle => PlatformMouseButton::Middle,
        MouseButton::Back => PlatformMouseButton::Back,
        MouseButton::Forward => PlatformMouseButton::Forward,
        MouseButton::Other(_) => return None,
    })
}

/// Converts a `winit` scroll delta into finite line units `(dx, dy)`.
pub fn translate_scroll_delta(delta: MouseScrollDelta) -> Option<(f32, f32)> {
    let (dx, dy) = match delta {
        MouseScrollDelta::LineDelta(dx, dy) => (dx, dy),
        MouseScrollDelta::PixelDelta(pos) => (
            (pos.x / PIXELS_PER_SCROLL_LINE) as f32,
            (pos.y / PIXELS_PER_SCROLL_LINE) as f32,
        ),
    };
    (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
}

/// Validates that a newly created or recreated surface still supports the
/// `locked_format` already bound into [`Renderer`], and refreshes its alpha and
/// presentation modes from the live surface capabilities.
fn resolve_recreated_surface_caps(
    caps_formats: &[wgpu::TextureFormat],
    caps_alpha_modes: &[wgpu::CompositeAlphaMode],
    caps_present_modes: &[wgpu::PresentMode],
    locked_format: wgpu::TextureFormat,
    prefer_vsync: bool,
) -> Result<(wgpu::CompositeAlphaMode, wgpu::PresentMode), Error> {
    if !caps_formats.contains(&locked_format) {
        return Err(render_err(format!(
            "recreated surface no longer supports renderer format {locked_format:?} (available: {caps_formats:?})"
        )));
    }
    let alpha_mode = caps_alpha_modes
        .first()
        .copied()
        .unwrap_or(wgpu::CompositeAlphaMode::Auto);
    let present_mode = select_present_mode(prefer_vsync, caps_present_modes);
    Ok((alpha_mode, present_mode))
}

fn select_present_mode(prefer_vsync: bool, supported: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    if prefer_vsync {
        wgpu::PresentMode::AutoVsync
    } else if supported.is_empty()
        || supported.contains(&wgpu::PresentMode::Immediate)
        || supported.contains(&wgpu::PresentMode::Mailbox)
    {
        wgpu::PresentMode::AutoNoVsync
    } else {
        wgpu::PresentMode::AutoVsync
    }
}

struct GpuState {
    // Field order guarantees deterministic teardown:
    // scene_blitter -> renderer -> surface -> queue -> device -> adapter -> instance -> window.
    scene_blitter: SceneBlitter,
    renderer: Renderer,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: wgpu::SurfaceConfiguration,
    configured: bool,
    prefer_vsync: bool,
    scene_scale: f32,
    queue: wgpu::Queue,
    device: wgpu::Device,
    adapter: wgpu::Adapter,
    instance: wgpu::Instance,
    window: Arc<Window>,
}

fn initial_window_attributes(cfg: &PlatformConfig) -> WindowAttributes {
    Window::default_attributes()
        .with_title(cfg.title.clone())
        .with_inner_size(PhysicalSize::new(cfg.initial_size.0, cfg.initial_size.1))
}

impl GpuState {
    fn new(
        event_loop: &ActiveEventLoop,
        cfg: &PlatformConfig,
        scene_scale: f32,
    ) -> Result<Self, Error> {
        let scene_scale = validate_scene_scale(scene_scale)?;
        let attrs = initial_window_attributes(cfg);
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| render_err(format!("failed to create desktop window: {e}")))?,
        );

        let mut instance_desc = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
            event_loop.owned_display_handle(),
        ));
        instance_desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(instance_desc);

        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| render_err(format!("failed to create wgpu surface: {e}")))?;

        let adapter = request_compatible_adapter(&instance, &surface)?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("scrim-platform-device"),
            required_features: wgpu::Features::empty(),
            required_limits: required_limits(&adapter.limits()),
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|e| {
            render_err(format!(
                "failed to create wgpu device on `{}` ({:?}): {e}",
                adapter_info.name, adapter_info.backend
            ))
        })?;
        let adapter_summary = AdapterSummary::from(device.adapter_info());

        let caps = surface.get_capabilities(&adapter);
        let format = pick_surface_format(&caps.formats)?;
        let (alpha_mode, present_mode) = resolve_recreated_surface_caps(
            &caps.formats,
            &caps.alpha_modes,
            &caps.present_modes,
            format,
            cfg.present_vsync,
        )?;

        let max_tex = device.limits().max_texture_dimension_2d;
        let physical = window.inner_size();
        let (surf_w, surf_h) = clamp_surface_size(physical.width, physical.height, max_tex);
        let (render_w, render_h) = if surf_w > 0 && surf_h > 0 {
            (surf_w, surf_h)
        } else {
            clamp_surface_size(cfg.initial_size.0, cfg.initial_size.1, max_tex)
        };
        let (scene_w, scene_h) = resolve_scene_size(render_w, render_h, scene_scale);
        let shadow_size = cfg.shadow_size.min(max_tex);
        let render_cfg = RenderConfig {
            width: scene_w.max(1),
            height: scene_h.max(1),
            shadow_size,
            backend: BackendPref::Auto,
        };
        let renderer = Renderer::from_device(
            device.clone(),
            queue.clone(),
            adapter_summary,
            format,
            render_cfg,
        )?;

        let surface_cfg = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: surf_w,
            height: surf_h,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        let configured = if surf_w > 0 && surf_h > 0 {
            surface.configure(&device, &surface_cfg);
            true
        } else {
            false
        };

        Ok(Self {
            scene_blitter: SceneBlitter::new(),
            renderer,
            surface: Some(surface),
            surface_cfg,
            configured,
            prefer_vsync: cfg.present_vsync,
            scene_scale,
            queue,
            device,
            adapter,
            instance,
            window,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        let max_tex = self.device.limits().max_texture_dimension_2d;
        let (w, h) = clamp_surface_size(width, height, max_tex);
        let (scene_w, scene_h) = resolve_scene_size(w, h, self.scene_scale);
        if w == 0 || h == 0 || (scene_w == w && scene_h == h) {
            self.scene_blitter.drop_target();
        }
        self.surface_cfg.width = w;
        self.surface_cfg.height = h;
        self.reconfigure();
    }

    fn reconfigure(&mut self) {
        if let Some(surface) = &self.surface
            && self.surface_cfg.width > 0
            && self.surface_cfg.height > 0
        {
            surface.configure(&self.device, &self.surface_cfg);
            self.configured = true;
        } else {
            self.configured = false;
        }
    }

    fn recreate_surface(&mut self) -> Result<(), Error> {
        // Drop the existing surface before creating a new one for the same window
        // so Vulkan/DX12 do not report the native window as still in use.
        self.surface = None;
        self.configured = false;
        let surface = self
            .instance
            .create_surface(self.window.clone())
            .map_err(|e| render_err(format!("failed to recreate lost wgpu surface: {e}")))?;

        let caps = surface.get_capabilities(&self.adapter);
        let (alpha_mode, present_mode) = resolve_recreated_surface_caps(
            &caps.formats,
            &caps.alpha_modes,
            &caps.present_modes,
            self.surface_cfg.format,
            self.prefer_vsync,
        )?;
        self.surface_cfg.alpha_mode = alpha_mode;
        self.surface_cfg.present_mode = present_mode;
        self.surface = Some(surface);
        self.reconfigure();
        Ok(())
    }
}

/// Borrowed post-tonemap presentation target and read-only simulation handle
/// passed to the optional overlay callback in [`run_desktop_with_overlay`].
///
/// The swapchain texture behind [`Self::view`] already holds the completed,
/// tonemapped `scrim-render` frame (`StoreOp::Store`) and accepts a subsequent
/// render pass with `LoadOp::Load` matching [`Self::format`].
///
/// # Presentation-Only Guarantee
/// Desktop overlays are strictly presentation-only:
/// - They never mutate simulation state and never affect `Sim::hash` or
///   `Frame::ir_hash`.
/// - Ordinary offline captures (`Renderer::render`, `Renderer::render_to_view`,
///   and `scrim clip`) do **not** run desktop overlays.
/// - Skipped, occluded, timed-out, or size-mismatched frames never invoke the
///   overlay callback.
/// - For straight RGBA8 buffers (such as `scrim_ui::rasterize_rgba8`), upload
///   to an `Rgba8UnormSrgb` texture when `format.has_srgb_suffix()` (or
///   `Rgba8Unorm` otherwise), premultiply in the fragment shader
///   (`vec4(s.rgb * s.a, s.a)`), and blend with
///   `BlendState::PREMULTIPLIED_ALPHA_BLENDING` to avoid double-darkening
///   semi-transparent edges on sRGB swapchains.
#[non_exhaustive]
pub struct OverlayContext<'a> {
    /// Device owning [`Self::view`] and the swapchain surface.
    pub device: &'a wgpu::Device,
    /// Queue paired with [`Self::device`]; `render_to_view` has already submitted.
    pub queue: &'a wgpu::Queue,
    /// Default view of the acquired swapchain texture (`RENDER_ATTACHMENT`).
    pub view: &'a wgpu::TextureView,
    /// Swapchain texture format (prefers `Bgra8UnormSrgb` / `Rgba8UnormSrgb`).
    pub format: wgpu::TextureFormat,
    /// Clamped physical width in pixels matching `view`.
    pub width: u32,
    /// Clamped physical height in pixels matching `view`.
    pub height: u32,
    /// Read-only simulation view (exposes `sim.tick()`, `sim.elapsed()`, and any
    /// game-owned pause/menu/HUD resources).
    pub sim: &'a Sim,
}

#[allow(clippy::too_many_arguments)]
fn render_target_with_overlay<O>(
    renderer: &mut Renderer,
    scene_blitter: &mut SceneBlitter,
    scene_scale: f32,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: &Frame,
    sim: &Sim,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    overlay: &mut O,
) -> Result<(), Error>
where
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error>,
{
    let (scene_w, scene_h) = resolve_scene_size(width, height, scene_scale);
    if scene_w == 0 || scene_h == 0 || (scene_w == width && scene_h == height) {
        scene_blitter.drop_target();
        renderer.render_to_view(frame, view, width, height)?;
    } else {
        if format != renderer.target_format() {
            return Err(render_err(format!(
                "render target format {format:?} does not match Renderer target format {:?}",
                renderer.target_format()
            )));
        }
        validate_blit_target(device, view, format, width, height)?;
        let scene_view = scene_blitter.prepare_target(device, format, scene_w, scene_h)?;
        renderer.render_to_view(frame, scene_view, scene_w, scene_h)?;
        scene_blitter.blit(device, queue, view, format)?;
    }
    let ctx = OverlayContext {
        device,
        queue,
        view,
        format,
        width,
        height,
        sim,
    };
    overlay(&ctx)
}

trait SurfaceTarget {
    fn dimensions(&self) -> (u32, u32);
}

impl SurfaceTarget for wgpu::SurfaceTexture {
    fn dimensions(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
    }
}

enum SurfaceAcquire<T> {
    Success(T),
    Suboptimal(T),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

impl SurfaceAcquire<wgpu::SurfaceTexture> {
    fn from_wgpu(tex: wgpu::CurrentSurfaceTexture) -> Self {
        match tex {
            wgpu::CurrentSurfaceTexture::Success(t) => Self::Success(t),
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => Self::Suboptimal(t),
            wgpu::CurrentSurfaceTexture::Timeout => Self::Timeout,
            wgpu::CurrentSurfaceTexture::Occluded => Self::Occluded,
            wgpu::CurrentSurfaceTexture::Outdated => Self::Outdated,
            wgpu::CurrentSurfaceTexture::Lost => Self::Lost,
            wgpu::CurrentSurfaceTexture::Validation => Self::Validation,
        }
    }
}

trait PresentHost {
    type SurfaceTex: SurfaceTarget;

    fn surface_size(&self) -> (u32, u32);
    fn has_surface(&self) -> bool;
    fn is_configured(&self) -> bool;
    fn reconfigure(&mut self);
    fn recreate_surface(&mut self) -> Result<(), Error>;
    fn acquire_texture(&mut self) -> Option<SurfaceAcquire<Self::SurfaceTex>>;
    fn render_and_overlay(&mut self, tex: &Self::SurfaceTex, w: u32, h: u32) -> Result<(), Error>;
    fn pre_present_and_present(&mut self, tex: Self::SurfaceTex);
}

fn drive_present_frame<H: PresentHost>(host: &mut H) -> Result<PresentOutcome, Error> {
    let (w, h) = host.surface_size();
    if w == 0 || h == 0 {
        return Ok(PresentOutcome::Skipped);
    }
    if !host.has_surface() {
        host.recreate_surface()?;
    }
    if !host.is_configured() {
        host.reconfigure();
    }
    let Some(acquired) = host.acquire_texture() else {
        return Ok(PresentOutcome::Skipped);
    };
    let (tex, reconfigure_after) = match acquired {
        SurfaceAcquire::Success(tex) => (tex, false),
        SurfaceAcquire::Suboptimal(tex) => {
            // Present valid suboptimal frames (e.g. Wayland fractional scaling)
            // before reconfiguring so the window never freezes blank.
            (tex, true)
        }
        SurfaceAcquire::Timeout => return Ok(PresentOutcome::TimedOut),
        SurfaceAcquire::Occluded => return Ok(PresentOutcome::Occluded),
        SurfaceAcquire::Outdated => {
            host.reconfigure();
            return Ok(PresentOutcome::Skipped);
        }
        SurfaceAcquire::Lost => {
            host.recreate_surface()?;
            return Ok(PresentOutcome::Skipped);
        }
        SurfaceAcquire::Validation => {
            return Err(render_err(
                "wgpu surface acquisition failed with a validation error",
            ));
        }
    };
    let (tw, th) = tex.dimensions();
    if tw != w || th != h {
        drop(tex);
        host.reconfigure();
        return Ok(PresentOutcome::Skipped);
    }
    if let Err(err) = host.render_and_overlay(&tex, w, h) {
        drop(tex);
        return Err(err);
    }
    host.pre_present_and_present(tex);
    if reconfigure_after {
        host.reconfigure();
    }
    Ok(PresentOutcome::Presented)
}

struct GpuPresentAdapter<'a, O> {
    gpu: &'a mut GpuState,
    frame: &'a Frame,
    sim: &'a Sim,
    overlay: &'a mut O,
}

impl<O> PresentHost for GpuPresentAdapter<'_, O>
where
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error>,
{
    type SurfaceTex = wgpu::SurfaceTexture;

    fn surface_size(&self) -> (u32, u32) {
        (self.gpu.surface_cfg.width, self.gpu.surface_cfg.height)
    }

    fn has_surface(&self) -> bool {
        self.gpu.surface.is_some()
    }

    fn is_configured(&self) -> bool {
        self.gpu.configured
    }

    fn reconfigure(&mut self) {
        self.gpu.reconfigure();
    }

    fn recreate_surface(&mut self) -> Result<(), Error> {
        self.gpu.recreate_surface()
    }

    fn acquire_texture(&mut self) -> Option<SurfaceAcquire<Self::SurfaceTex>> {
        let surface = self.gpu.surface.as_ref()?;
        Some(SurfaceAcquire::from_wgpu(surface.get_current_texture()))
    }

    fn render_and_overlay(&mut self, tex: &Self::SurfaceTex, w: u32, h: u32) -> Result<(), Error> {
        let view = tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        render_target_with_overlay(
            &mut self.gpu.renderer,
            &mut self.gpu.scene_blitter,
            self.gpu.scene_scale,
            &self.gpu.device,
            &self.gpu.queue,
            self.frame,
            self.sim,
            &view,
            self.gpu.surface_cfg.format,
            w,
            h,
            self.overlay,
        )
    }

    fn pre_present_and_present(&mut self, tex: Self::SurfaceTex) {
        self.gpu.window.pre_present_notify();
        self.gpu.queue.present(tex);
    }
}

impl GpuState {
    fn present_frame<O>(
        &mut self,
        frame: &Frame,
        sim: &Sim,
        overlay: &mut O,
    ) -> Result<PresentOutcome, Error>
    where
        O: FnMut(&OverlayContext<'_>) -> Result<(), Error>,
    {
        let mut adapter = GpuPresentAdapter {
            gpu: self,
            frame,
            sim,
            overlay,
        };
        drive_present_frame(&mut adapter)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PresentOutcome {
    Presented,
    Skipped,
    TimedOut,
    Occluded,
}

fn request_compatible_adapter(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
) -> Result<wgpu::Adapter, Error> {
    let try_req = |fallback: bool| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(surface),
            force_fallback_adapter: fallback,
            apply_limit_buckets: false,
        }))
    };
    try_req(false).or_else(|_| try_req(true)).map_err(|e| {
        render_err(format!(
            "no surface-compatible GPU or software adapter available: {e}"
        ))
    })
}

/// Executes the fixed-step, post-tick observation, and optional `Frame` extraction
/// phase of one `RedrawRequested` cycle.
fn drive_redraw_step<F, T>(
    session: &mut LiveSession,
    dt_s: f64,
    resumed_from_hidden: &mut bool,
    on_tick: &mut T,
    extract: &mut F,
) -> Result<Option<Frame>, Error>
where
    F: FnMut(&ExtractContext<'_>) -> Result<Frame, Error>,
    T: FnMut(&Sim),
{
    let ticks = session.step_frame_observing(dt_s, on_tick)?;
    if !session.should_render() {
        return Ok(None);
    }
    let extra_drop = std::mem::take(resumed_from_hidden);
    let ctx = session.extract_context_with_drop(ticks, extra_drop);
    extract(&ctx).map(Some)
}

type RendererInitFn = Box<dyn FnOnce(&mut Renderer, &Sim) -> Result<(), Error>>;

fn run_renderer_init(
    renderer_init: &mut Option<RendererInitFn>,
    renderer: &mut Renderer,
    sim: &Sim,
) -> Result<(), Error> {
    if let Some(init) = renderer_init.take() {
        init(renderer, sim)?;
    }
    Ok(())
}

struct DesktopApp<F, O, T> {
    cfg: PlatformConfig,
    scene_scale: f32,
    session: LiveSession,
    extract: F,
    overlay: O,
    on_tick: T,
    renderer_init: Option<RendererInitFn>,
    pointer: PointerInputController,
    gpu: Option<GpuState>,
    last_frame: Instant,
    retry_at: Option<Instant>,
    resumed_from_hidden: bool,
    window_occluded: bool,
    error: Option<Error>,
}

impl<F, O, T> Drop for DesktopApp<F, O, T> {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            self.pointer.release_on_exit(gpu.window.as_ref());
        }
    }
}

macro_rules! impl_runner_ptr {
    () => {
        fn sync_pointer(&mut self) {
            if let Some(gpu) = &self.gpu {
                self.pointer.sync(gpu.window.as_ref(), self.session.sim());
            }
        }
        fn reset_clock(&mut self) {
            self.last_frame = Instant::now();
            self.retry_at = None;
            self.session.clock_mut().reset_accumulator();
            self.resumed_from_hidden = true;
        }
        fn apply_redraw(&mut self, el: &ActiveEventLoop, res: Result<bool, Error>, reset: bool) {
            match res {
                Ok(true) => {
                    if reset {
                        self.reset_clock();
                    }
                    if let Some(gpu) = &self.gpu {
                        gpu.window.request_redraw();
                    }
                }
                Ok(false) => {}
                Err(err) => self.fail(el, err),
            }
        }
        fn finish_resume(&mut self, el: &ActiveEventLoop, focus: bool, sz: PhysicalSize<u32>) {
            self.last_frame = Instant::now();
            self.retry_at = None;
            self.resumed_from_hidden = false;
            self.window_occluded = self.session.occluded();
            if self.session.clock().accumulator_s() > 0.0 {
                self.session.clock_mut().reset_accumulator();
            }
            let min = sz.width == 0 || sz.height == 0;
            if let Some(gpu) = &self.gpu
                && let Err(err) = init_pointer_on_resume(
                    &mut self.pointer,
                    &mut self.session,
                    focus,
                    min,
                    gpu.window.as_ref(),
                )
            {
                return self.fail(el, err);
            }
            if self.session.should_render()
                && let Some(gpu) = &self.gpu
            {
                gpu.window.request_redraw();
            }
        }
        fn on_focused(&mut self, el: &ActiveEventLoop, foc: bool) {
            if !foc {
                self.pointer.reset_baseline();
            }
            if let Err(e) = self.session.handle_event(PlatformEvent::Focused(foc)) {
                return self.fail(el, e);
            }
            if let Some(gpu) = &self.gpu {
                let r = if foc {
                    maybe_clear_swapchain_occlusion(
                        &self.pointer,
                        self.window_occluded,
                        &mut self.session,
                    )
                } else {
                    Ok(false)
                };
                if r.is_ok() {
                    self.pointer
                        .on_focus_changed(foc, gpu.window.as_ref(), self.session.sim());
                }
                self.apply_redraw(el, r, true);
            } else {
                self.pointer.set_focused_without_host(foc);
            }
        }
        fn on_occluded(&mut self, el: &ActiveEventLoop, occ: bool, was_occ: bool) {
            if let Err(e) = self.session.handle_event(PlatformEvent::Occluded(occ)) {
                return self.fail(el, e);
            }
            if was_occ && !occ && self.gpu.is_some() {
                self.reset_clock();
                if self.session.should_render()
                    && let Some(gpu) = &self.gpu
                {
                    gpu.window.request_redraw();
                }
            }
            if let Some(gpu) = &self.gpu {
                self.pointer
                    .on_occluded_changed(occ, gpu.window.as_ref(), self.session.sim());
            }
        }
        fn finish_present(&mut self, el: &ActiveEventLoop, outcome: Result<PresentOutcome, Error>) {
            let k = match outcome {
                Ok(k) => k,
                Err(e) => return self.fail(el, e),
            };
            if k == PresentOutcome::TimedOut {
                self.retry_at = Some(Instant::now() + TIMEOUT_BACKOFF);
            }
            let Some(gpu) = &self.gpu else { return };
            let h = gpu.window.as_ref();
            let res = match k {
                PresentOutcome::Presented => {
                    self.pointer.on_frame_presented(h, self.session.sim());
                    Ok(true)
                }
                PresentOutcome::Skipped | PresentOutcome::TimedOut => {
                    self.sync_pointer();
                    Ok(k != PresentOutcome::TimedOut)
                }
                PresentOutcome::Occluded => {
                    on_swapchain_occluded(&mut self.pointer, &mut self.session, h).map(|()| false)
                }
            };
            let ok =
                res.map(|go| go && self.session.should_render() && !self.session.close_requested());
            self.apply_redraw(el, ok, false);
        }
    };
}

macro_rules! impl_device_motion {
    () => {
        fn device_event(&mut self, el: &ActiveEventLoop, _: DeviceId, ev: DeviceEvent) {
            if self.error.is_some() || self.session.close_requested() {
                return;
            }
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = ev
                && let Some(e) = self.pointer.on_device_mouse_motion(dx, dy)
                && let Err(err) = self.session.handle_event(e)
            {
                self.fail(el, err);
            }
        }
    };
}

impl<F, O, T> DesktopApp<F, O, T>
where
    F: FnMut(&ExtractContext<'_>) -> Result<Frame, Error> + 'static,
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'static,
    T: FnMut(&Sim) + 'static,
{
    fn fail(&mut self, event_loop: &ActiveEventLoop, err: Error) {
        if let Some(gpu) = &self.gpu {
            self.pointer.release_on_exit(gpu.window.as_ref());
        }
        if self.error.is_none() {
            self.error = Some(err);
        }
        event_loop.exit();
    }
    fn dispatch(&mut self, event_loop: &ActiveEventLoop, event: PlatformEvent) {
        if let Err(err) = self.session.handle_event(event) {
            self.fail(event_loop, err);
        }
    }
    impl_runner_ptr!();
}

fn init_pointer_on_resume<H: CursorHost + ?Sized>(
    ptr: &mut PointerInputController,
    s: &mut LiveSession,
    focus: bool,
    min: bool,
    host: &H,
) -> Result<(), Error> {
    if ptr.has_capture() && s.focused() != focus {
        s.handle_event(PlatformEvent::Focused(focus))?;
    }
    ptr.init_from_window(focus, s.occluded(), min, host, s.sim());
    Ok(())
}

fn on_swapchain_occluded<H: CursorHost + ?Sized>(
    ptr: &mut PointerInputController,
    s: &mut LiveSession,
    h: &H,
) -> Result<(), Error> {
    s.handle_event(PlatformEvent::Occluded(true))?;
    ptr.on_swapchain_occluded(h, s.sim());
    Ok(())
}

fn maybe_clear_swapchain_occlusion(
    ptr: &PointerInputController,
    win_occ: bool,
    s: &mut LiveSession,
) -> Result<bool, Error> {
    if !ptr.is_swapchain_occluded() || win_occ {
        return Ok(false);
    }
    s.handle_event(PlatformEvent::Occluded(false))?;
    Ok(s.should_render())
}

fn handle_resize_pointer<H: CursorHost + ?Sized>(
    ptr: &mut PointerInputController,
    s: &mut LiveSession,
    win_occ: bool,
    min: bool,
    was_ok: bool,
    h: &H,
) -> Result<bool, Error> {
    let cleared = !min && maybe_clear_swapchain_occlusion(ptr, win_occ, s)?;
    ptr.on_surface_resized(min, h, s.sim());
    Ok((!was_ok && s.should_render()) || cleared)
}

impl<F, O, T> ApplicationHandler for DesktopApp<F, O, T>
where
    F: FnMut(&ExtractContext<'_>) -> Result<Frame, Error> + 'static,
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'static,
    T: FnMut(&Sim) + 'static,
{
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.error.is_some() {
            event_loop.exit();
            return;
        }
        if self.gpu.is_some() {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Wait);
        match GpuState::new(event_loop, &self.cfg, self.scene_scale) {
            Ok(mut gpu) => {
                if let Err(err) = run_renderer_init(
                    &mut self.renderer_init,
                    &mut gpu.renderer,
                    self.session.sim(),
                ) {
                    drop(gpu);
                    self.fail(event_loop, err);
                    return;
                }
                let sz = gpu.window.inner_size();
                let has_focus = gpu.window.has_focus();
                self.gpu = Some(gpu);
                // Keep unclamped physical window size in LiveSession so `CursorMoved`
                // physical coordinates normalize cleanly to [0, 1] on 5K+ HiDPI displays,
                // while GpuState independently clamps the swapchain to MAX_SURFACE_DIMENSION.
                self.dispatch(
                    event_loop,
                    PlatformEvent::Resized {
                        width: sz.width,
                        height: sz.height,
                    },
                );
                if self.error.is_none() {
                    self.finish_resume(event_loop, has_focus, sz);
                }
            }
            Err(err) => self.fail(event_loop, err),
        }
    }

    impl_device_motion!();

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.error.is_some() || self.session.close_requested() {
            event_loop.exit();
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                if let Some(gpu) = &self.gpu {
                    self.pointer.release_on_exit(gpu.window.as_ref());
                }
                self.dispatch(event_loop, PlatformEvent::CloseRequested);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                let was_ok = self.session.should_render();
                // Retain unclamped physical window size for cursor normalization.
                self.dispatch(
                    event_loop,
                    PlatformEvent::Resized {
                        width: size.width,
                        height: size.height,
                    },
                );
                if self.error.is_some() {
                    return;
                }
                let redraw = if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                    let min = size.width == 0 || size.height == 0;
                    handle_resize_pointer(
                        &mut self.pointer,
                        &mut self.session,
                        self.window_occluded,
                        min,
                        was_ok,
                        gpu.window.as_ref(),
                    )
                } else {
                    Ok(false)
                };
                self.apply_redraw(event_loop, redraw, true);
            }
            WindowEvent::Focused(focused) => self.on_focused(event_loop, focused),
            WindowEvent::CursorLeft { .. } => {
                self.pointer.reset_baseline();
            }
            WindowEvent::Occluded(occluded) => {
                let was_occluded = self.session.occluded();
                self.window_occluded = occluded;
                self.on_occluded(event_loop, occluded, was_occluded);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.repeat {
                    return;
                }
                if let Some(key) = translate_physical_key(event.physical_key) {
                    self.dispatch(
                        event_loop,
                        PlatformEvent::Key {
                            key,
                            down: event.state == ElementState::Pressed,
                        },
                    );
                    if self.error.is_none() {
                        self.sync_pointer();
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(button) = translate_mouse_button(button) {
                    self.dispatch(
                        event_loop,
                        PlatformEvent::MouseButton {
                            button,
                            down: state == ElementState::Pressed,
                        },
                    );
                    if self.error.is_none() {
                        self.sync_pointer();
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(ev) = self.pointer.on_cursor_moved(position.x, position.y) {
                    self.dispatch(event_loop, ev);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if let Some((dx, dy)) = translate_scroll_delta(delta) {
                    self.dispatch(event_loop, PlatformEvent::Wheel { dx, dy });
                }
            }
            WindowEvent::RedrawRequested => {
                self.retry_at = None;
                let now = Instant::now();
                let dt_s = now.saturating_duration_since(self.last_frame).as_secs_f64();
                self.last_frame = now;

                let frame = match drive_redraw_step(
                    &mut self.session,
                    dt_s,
                    &mut self.resumed_from_hidden,
                    &mut self.on_tick,
                    &mut self.extract,
                ) {
                    Ok(Some(frame)) => frame,
                    Ok(None) => {
                        self.sync_pointer();
                        return;
                    }
                    Err(err) => {
                        self.fail(event_loop, err);
                        return;
                    }
                };
                let sim = self.session.sim();
                let outcome = match &mut self.gpu {
                    Some(gpu) => gpu.present_frame(&frame, sim, &mut self.overlay),
                    None => return,
                };
                self.finish_present(event_loop, outcome);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.error.is_some() || self.session.close_requested() {
            event_loop.exit();
            return;
        }
        if !self.session.should_render() {
            self.retry_at = None;
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if let Some(deadline) = self.retry_at {
            if Instant::now() >= deadline {
                self.retry_at = None;
                event_loop.set_control_flow(ControlFlow::Wait);
                if let Some(gpu) = &self.gpu {
                    gpu.window.request_redraw();
                }
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

fn noop_overlay(_: &OverlayContext<'_>) -> Result<(), Error> {
    Ok(())
}

fn noop_tick_observer(_: &Sim) {}

type BoxedContextExtractor = Box<dyn FnMut(&ExtractContext<'_>) -> Result<Frame, Error>>;

#[allow(clippy::too_many_arguments)]
fn run_desktop_inner<F, O, T>(
    sim: Sim,
    bindings: Bindings,
    cfg: PlatformConfig,
    scene_scale: f32,
    extract: F,
    overlay: O,
    on_tick: T,
    renderer_init: Option<RendererInitFn>,
    pointer_capture: Option<PointerCapture>,
) -> Result<InputRecord, Error>
where
    F: FnMut(&ExtractContext<'_>) -> Result<Frame, Error> + 'static,
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'static,
    T: FnMut(&Sim) + 'static,
{
    let scene_scale = validate_scene_scale(scene_scale)?;
    let session = LiveSession::new(sim, bindings, &cfg)?;
    let event_loop = EventLoop::new()
        .map_err(|e| render_err(format!("failed to create desktop event loop: {e}")))?;

    let mut app = DesktopApp {
        cfg,
        scene_scale,
        session,
        extract,
        overlay,
        on_tick,
        renderer_init,
        pointer: PointerInputController::new(pointer_capture),
        gpu: None,
        last_frame: Instant::now(),
        retry_at: None,
        resumed_from_hidden: false,
        window_occluded: false,
        error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| render_err(format!("desktop event loop failed: {e}")))?;

    if let Some(err) = app.error.take() {
        return Err(err);
    }
    Ok(app.session.record())
}

/// Composable builder for an interactive desktop window session with optional
/// context-aware presentation extraction ([`Self::with_context`]), post-tonemap
/// presentation overlays ([`Self::with_overlay`]), read-only post-tick
/// observers ([`Self::with_tick_observer`]), one-shot renderer initialization
/// ([`Self::with_renderer_init`]), lower-resolution 3D rendering
/// ([`Self::with_scene_scale`]), and runtime-switchable relative pointer capture
/// ([`Self::with_pointer_capture`]).
///
/// Use [`DesktopRunner`] when combining hooks (such as sub-tick pose interpolation,
/// HUD overlay blitting, `SurfaceShader` pre-warming, relative mouse-look capture,
/// and per-tick audio/telemetry/haptics observation) without duplicating the window
/// event loop or adding audio/UI crate dependencies to `scrim-platform`.
#[must_use = "call `.run()` to launch the desktop window"]
pub struct DesktopRunner<
    F = BoxedContextExtractor,
    O = fn(&OverlayContext<'_>) -> Result<(), Error>,
    T = fn(&Sim),
> {
    sim: Sim,
    bindings: Bindings,
    cfg: PlatformConfig,
    scene_scale: f32,
    extract: F,
    overlay: O,
    on_tick: T,
    renderer_init: Option<RendererInitFn>,
    pointer_capture: Option<PointerCapture>,
}

impl DesktopRunner {
    /// Creates a new desktop runner using a `&Sim`-only frame extractor with
    /// default no-op overlay and tick observer.
    pub fn new<F>(sim: Sim, bindings: Bindings, cfg: PlatformConfig, mut extract: F) -> Self
    where
        F: FnMut(&Sim) -> Result<Frame, Error> + 'static,
    {
        Self {
            sim,
            bindings,
            cfg,
            scene_scale: 1.0,
            extract: Box::new(move |ctx: &ExtractContext<'_>| extract(ctx.sim())),
            overlay: noop_overlay,
            on_tick: noop_tick_observer,
            renderer_init: None,
            pointer_capture: None,
        }
    }
}

impl<F> DesktopRunner<F>
where
    F: FnMut(&ExtractContext<'_>) -> Result<Frame, Error> + 'static,
{
    /// Creates a new desktop runner whose frame extractor receives a read-only
    /// [`ExtractContext`] (including the clamped fixed-step presentation fraction
    /// `alpha`, committed tick count, pause state, and time-drop discontinuity flag).
    ///
    /// Interpolation, previous/current pose caching, and impact/cut snapping remain
    /// strictly caller-owned; existing `&Sim` extractors via [`Self::new`],
    /// [`run_desktop`], and [`run_desktop_with_overlay`] remain source-compatible.
    pub fn with_context(sim: Sim, bindings: Bindings, cfg: PlatformConfig, extract: F) -> Self {
        Self {
            sim,
            bindings,
            cfg,
            scene_scale: 1.0,
            extract,
            overlay: noop_overlay,
            on_tick: noop_tick_observer,
            renderer_init: None,
            pointer_capture: None,
        }
    }
}

impl<F, O, T> DesktopRunner<F, O, T>
where
    F: FnMut(&ExtractContext<'_>) -> Result<Frame, Error> + 'static,
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'static,
    T: FnMut(&Sim) + 'static,
{
    /// Attaches an opt-in post-tonemap presentation `overlay` callback invoked
    /// between `Renderer::render_to_view` and swapchain presentation.
    ///
    /// Follows the same presentation-only contract documented on
    /// [`run_desktop_with_overlay`].
    pub fn with_overlay<O2>(self, overlay: O2) -> DesktopRunner<F, O2, T>
    where
        O2: FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'static,
    {
        DesktopRunner {
            sim: self.sim,
            bindings: self.bindings,
            cfg: self.cfg,
            scene_scale: self.scene_scale,
            extract: self.extract,
            overlay,
            on_tick: self.on_tick,
            renderer_init: self.renderer_init,
            pointer_capture: self.pointer_capture,
        }
    }

    /// Attaches an opt-in caller-owned read-only observer invoked once immediately
    /// after each committed fixed simulation tick (`Sim::step` returning `Ok`).
    ///
    /// - Multi-tick catchup frames invoke `on_tick` once per committed tick in
    ///   strict chronological order before `extract` runs.
    /// - Extra redraws, zero-step frames, clamped-away excess time, and failed
    ///   ticks emit zero callbacks.
    /// - Callers that need the initial tick-0 state can inspect `&Sim` before
    ///   launching [`Self::run`].
    /// - Read-only contract: `on_tick` receives `&Sim` and must not mutate
    ///   reflected `Sim::world` state (draining hash-invisible `World` host
    ///   observers via `observer_mut` is safe); under this contract, observation
    ///   never alters `Sim::hash`, snapshots, `Frame::ir_hash`, or the returned
    ///   [`InputRecord`].
    pub fn with_tick_observer<T2>(self, on_tick: T2) -> DesktopRunner<F, O, T2>
    where
        T2: FnMut(&Sim) + 'static,
    {
        DesktopRunner {
            sim: self.sim,
            bindings: self.bindings,
            cfg: self.cfg,
            scene_scale: self.scene_scale,
            extract: self.extract,
            overlay: self.overlay,
            on_tick,
            renderer_init: self.renderer_init,
            pointer_capture: self.pointer_capture,
        }
    }

    /// Sets an opt-in 3D scene render scale in `(0.0, 1.0]` (default `1.0`)
    /// while keeping window size, `LiveSession` input normalization,
    /// [`OverlayContext`], `Sim::hash`, `Frame::ir_hash`, and `InputRecord`
    /// unchanged at native surface resolution.
    ///
    /// - Validated eagerly inside [`Self::run`] before creating the event loop,
    ///   window, or GPU device (`E-USAGE` on `NaN`, `±inf`, `<= 0.0` including
    ///   `-0.0`, or `> 1.0`).
    /// - Whenever rounded `(scene_w, scene_h) == (surf_w, surf_h)` (including
    ///   default `1.0` or e.g. `0.9999` rounding up to native), allocates zero
    ///   intermediate texture, drops any previously cached scene target, and
    ///   renders directly into the swapchain with zero extra blit or submit.
    /// - Initializes [`Renderer`] at the resolved initial `(scene_w, scene_h)`
    ///   so [`Self::with_renderer_init`] (`Renderer::warm_passes`) warms
    ///   internal targets without a frame-0 resize.
    /// - Color space: `*Srgb` swapchain formats filter in linear light via
    ///   hardware sRGB decode/encode, while `*Unorm` fallback formats
    ///   interpolate in sRGB-encoded space (matching `UiOverlayBlendSpace::Encoded`).
    ///   Blits use `LoadOp::Clear(Color::TRANSPARENT)` and `blend: None`,
    ///   preserving premultiplied alpha when `transparent_background = true`.
    pub fn with_scene_scale(mut self, scale: f32) -> Self {
        self.scene_scale = scale;
        self
    }

    /// Attaches (or replaces) an opt-in one-shot initialization hook invoked once
    /// immediately after the desktop [`Renderer`] is created (already configured
    /// with the resolved initial 3D scene target size and locked swapchain format)
    /// and before frame 0 is extracted, rendered, or timed.
    ///
    /// HDR depth priming starts off on every adapter. For a profiled,
    /// overdraw-heavy game, call `renderer.set_depth_priming_enabled(true)`
    /// here before warming. Extra geometry can slow down sparse scenes.
    ///
    /// Use this hook to pre-warm built-in passes ([`Renderer::warm_passes`]) and
    /// custom `SurfaceShader` variants ([`Renderer::warm_surface_shaders`]), or to
    /// enable opt-in renderer timing before the first live frame so first-use setup
    /// does not stall frame 0 or inflate the first fixed-step delta:
    ///
    /// ```no_run
    /// # use scrim_core::Error;
    /// # use scrim_render::{Frame, Renderer};
    /// # fn warm_recipe(renderer: &mut Renderer, representative: &Frame) -> Result<(), Error> {
    /// renderer.warm_passes(representative)?;
    /// renderer.warm_surface_shaders(representative)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// - Read-only `&Sim` contract: `init` receives `&Sim` at the session's initial
    ///   state before this runner steps it and must not mutate reflected `Sim::world`
    ///   state, so `Sim::hash`, snapshots, and the returned [`InputRecord`] remain unchanged.
    /// - Returning `Err(err)` aborts window startup cleanly and returns `Err(err)`
    ///   from [`Self::run`] without advancing `Sim` or drawing frame 0.
    pub fn with_renderer_init<R>(mut self, init: R) -> Self
    where
        R: FnOnce(&mut Renderer, &Sim) -> Result<(), Error> + 'static,
    {
        self.renderer_init = Some(Box::new(init));
        self
    }

    /// Attaches (or replaces) an opt-in, runtime-switchable relative pointer
    /// capture policy ([`PointerCapture`]).
    ///
    /// Attempts `Locked -> Confined -> None` grab fallback when focused,
    /// unoccluded, and non-minimized; routes `DeviceEvent::MouseMotion` as the
    /// sole source of [`PlatformEvent::MouseMove`] deltas while captured; resets
    /// the absolute cursor baseline across transitions; and releases grab and
    /// restores cursor visibility automatically on mode switch, focus loss,
    /// occlusion, `0×0` minimize, window close, and `Drop`.
    pub fn with_pointer_capture(mut self, capture: PointerCapture) -> Self {
        self.pointer_capture = Some(capture);
        self
    }

    /// Launches the interactive desktop window and returns the session's lossless
    /// [`InputRecord`] when the user closes the window.
    pub fn run(self) -> Result<InputRecord, Error> {
        run_desktop_inner(
            self.sim,
            self.bindings,
            self.cfg,
            self.scene_scale,
            self.extract,
            self.overlay,
            self.on_tick,
            self.renderer_init,
            self.pointer_capture,
        )
    }
}

/// Runs an interactive desktop window for `sim` and returns the session's
/// lossless [`InputRecord`] when the user closes the window.
///
/// The returned [`InputRecord`] feeds directly into `Sim::replay`, `scrim replay`,
/// `scrim inspect`, and `scrim clip` for bit-exact offline reproduction.
pub fn run_desktop<F>(
    sim: Sim,
    bindings: Bindings,
    cfg: PlatformConfig,
    extract: F,
) -> Result<InputRecord, Error>
where
    F: FnMut(&Sim) -> Result<Frame, Error> + 'static,
{
    DesktopRunner::new(sim, bindings, cfg, extract).run()
}

/// Runs an interactive desktop window for `sim` with an opt-in post-tonemap
/// `overlay` callback invoked on every presented frame right between
/// `Renderer::render_to_view` and swapchain presentation.
///
/// Use this hook to composite sharp viewport-space UI/HUD passes (such as a
/// `scrim_ui::rasterize_rgba8` texture blit) after 3D post-processing (DoF,
/// bloom, exposure, tonemapping) without owning a second window/surface loop
/// or adding a `scrim-ui` dependency to `scrim-platform`.
///
/// # Presentation-Only Contract
/// - Overlays never mutate `Sim` and never change `Sim::hash`, `Frame::ir_hash`,
///   or the returned [`InputRecord`].
/// - Ordinary offline captures (`Renderer::render`, `Renderer::render_to_view`,
///   and `scrim clip`) do **not** run desktop overlays.
/// - Skipped (`0x0`, `Outdated`, `Lost`, dimension mismatch), timed-out, and
///   occluded surfaces do **not** invoke `overlay`.
/// - Returning `Err(err)` from `overlay` drops the swapchain texture without
///   presenting and exits the window loop cleanly with `Err(err)`.
pub fn run_desktop_with_overlay<F, O>(
    sim: Sim,
    bindings: Bindings,
    cfg: PlatformConfig,
    extract: F,
    overlay: O,
) -> Result<InputRecord, Error>
where
    F: FnMut(&Sim) -> Result<Frame, Error> + 'static,
    O: FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'static,
{
    DesktopRunner::new(sim, bindings, cfg, extract)
        .with_overlay(overlay)
        .run()
}

struct SwapchainTarget {
    tex: wgpu::SurfaceTexture,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    reconfigure_after: bool,
}

impl OverlappedTarget for SwapchainTarget {
    fn create_view(&self) -> wgpu::TextureView {
        self.tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    #[inline]
    fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    #[inline]
    fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    fn height(&self) -> u32 {
        self.height
    }
}

/// Returns `Some((clamped_w, clamped_h))` only when a `WindowEvent::Resized`
/// changes the clamped swapchain dimensions or its configured state; returns
/// `None` on no-op resize pings (identical clamped dimensions with matching
/// configured state) so in-flight overlapped frames are not spuriously drained
/// and discarded.
fn should_reconfigure_on_resize(
    current: (u32, u32),
    configured: bool,
    incoming: (u32, u32),
    max_tex_dim: u32,
) -> Option<(u32, u32)> {
    let clamped = clamp_surface_size(incoming.0, incoming.1, max_tex_dim);
    let unchanged = clamped == current
        && ((clamped == (0, 0) && !configured) || (clamped.0 > 0 && clamped.1 > 0 && configured));
    (!unchanged).then_some(clamped)
}

struct OverlappedGpuState<H: Send + 'static> {
    // Field order guarantees deterministic teardown:
    // pipeline (drains & drops any in-flight SwapchainTarget, drains GPU, joins worker)
    // -> surface -> queue -> device -> adapter -> instance -> window.
    pipeline: OverlappedRenderPipeline<SwapchainTarget, H>,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: wgpu::SurfaceConfiguration,
    configured: bool,
    prefer_vsync: bool,
    scene_scale: f32,
    queue: wgpu::Queue,
    device: wgpu::Device,
    adapter: wgpu::Adapter,
    instance: wgpu::Instance,
    window: Arc<Window>,
}

impl<H: Send + 'static> OverlappedGpuState<H> {
    #[allow(clippy::too_many_arguments)]
    fn new<O>(
        event_loop: &ActiveEventLoop,
        cfg: &PlatformConfig,
        overlap_cfg: OverlapConfig,
        scene_scale: f32,
        overlay: O,
        mut renderer_init: Option<RendererInitFn>,
        sim: &Sim,
    ) -> Result<Self, Error>
    where
        O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    {
        let mut gpu = GpuState::new(event_loop, cfg, scene_scale)?;
        run_renderer_init(&mut renderer_init, &mut gpu.renderer, sim)?;
        let GpuState {
            scene_blitter,
            renderer,
            surface,
            surface_cfg,
            configured,
            prefer_vsync,
            scene_scale,
            queue,
            device,
            adapter,
            instance,
            window,
        } = gpu;
        drop(scene_blitter);
        let pipeline = match OverlappedRenderPipeline::with_scene_scale(
            renderer,
            overlap_cfg,
            scene_scale,
            overlay,
        ) {
            Ok(pipeline) => pipeline,
            Err(err) => {
                drop(surface);
                drop(queue);
                drop(device);
                drop(adapter);
                drop(instance);
                drop(window);
                return Err(err);
            }
        };
        Ok(Self {
            pipeline,
            surface,
            surface_cfg,
            configured,
            prefer_vsync,
            scene_scale,
            queue,
            device,
            adapter,
            instance,
            window,
        })
    }

    fn drain_before_surface_change(&mut self) -> Result<(), Error> {
        self.pipeline.drain_gpu(|target, _metrics| drop(target))
    }

    fn drain_before_surface_change_releasing(&mut self, release_scene: bool) -> Result<(), Error> {
        if release_scene {
            self.pipeline
                .drain_gpu_and_release_scene(|target, _metrics| drop(target))
        } else {
            self.drain_before_surface_change()
        }
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<bool, Error> {
        let max_tex = self.device.limits().max_texture_dimension_2d;
        let Some((w, h)) = should_reconfigure_on_resize(
            (self.surface_cfg.width, self.surface_cfg.height),
            self.configured,
            (width, height),
            max_tex,
        ) else {
            return Ok(false);
        };
        let (scene_w, scene_h) = resolve_scene_size(w, h, self.scene_scale);
        let release_scene = w == 0 || h == 0 || (scene_w == w && scene_h == h);
        self.drain_before_surface_change_releasing(release_scene)?;
        self.surface_cfg.width = w;
        self.surface_cfg.height = h;
        self.reconfigure();
        Ok(true)
    }

    fn reconfigure(&mut self) {
        if let Some(surface) = &self.surface
            && self.surface_cfg.width > 0
            && self.surface_cfg.height > 0
        {
            surface.configure(&self.device, &self.surface_cfg);
            self.configured = true;
        } else {
            self.configured = false;
        }
    }

    fn recreate_surface(&mut self) -> Result<(), Error> {
        // Caller must drain GPU before recreating the native surface.
        self.surface = None;
        self.configured = false;
        let surface = self
            .instance
            .create_surface(self.window.clone())
            .map_err(|e| render_err(format!("failed to recreate lost wgpu surface: {e}")))?;

        let caps = surface.get_capabilities(&self.adapter);
        let (alpha_mode, present_mode) = resolve_recreated_surface_caps(
            &caps.formats,
            &caps.alpha_modes,
            &caps.present_modes,
            self.surface_cfg.format,
            self.prefer_vsync,
        )?;
        self.surface_cfg.alpha_mode = alpha_mode;
        self.surface_cfg.present_mode = present_mode;
        self.surface = Some(surface);
        self.reconfigure();
        Ok(())
    }
}

fn finish_swapchain_present(
    window: &Window,
    queue: &wgpu::Queue,
    target: SwapchainTarget,
    metrics: OverlappedFrameMetrics,
    needs_reconfigure: &mut bool,
    on_metrics: &mut impl FnMut(OverlappedFrameMetrics),
) {
    let reconfigure_after = target.reconfigure_after;
    window.pre_present_notify();
    queue.present(target.tex);
    on_metrics(metrics);
    if reconfigure_after {
        *needs_reconfigure = true;
    }
}

trait OverlappedPresentHost<H> {
    type SurfaceTex: SurfaceTarget;

    fn wait_pacing_budget(&mut self) -> Result<f64, Error>;
    fn take_slot(&mut self) -> Result<Frame, Error>;
    fn return_unused_slot(&mut self, frame: Frame);
    fn drain_in_flight_and_present(&mut self) -> Result<(), Error>;
    fn drain_gpu_discard(&mut self) -> Result<(), Error>;
    fn surface_size(&self) -> (u32, u32);
    fn has_surface(&self) -> bool;
    fn is_configured(&self) -> bool;
    fn reconfigure(&mut self);
    fn recreate_surface(&mut self) -> Result<(), Error>;
    fn acquire_texture(&mut self) -> Option<SurfaceAcquire<Self::SurfaceTex>>;
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        prepared: OwnedPreparedFrame,
        payload: H,
        tex: Self::SurfaceTex,
        reconfigure_after: bool,
        sample_start: Instant,
        prep_ms: f64,
        pre_sample_wait_ms: f64,
    ) -> Result<(), Error>;
}

/// Executes one `RedrawRequested` cycle of the opt-in bounded 2-slot overlapped
/// desktop presentation pipeline.
///
/// Order of operations:
/// 1. Optional bounded pre-sample wait (wakes early and presents Frame `N - 1`
///    immediately if the render worker finishes before the wait budget expires).
/// 2. Sample wall-clock delta, step fixed simulation (`on_tick`), reset a
///    recycled `Frame` slot, extract Frame `N` + immutable overlay payload `H`,
///    and validate/bound into [`OwnedPreparedFrame`] in parallel with Frame `N - 1`.
/// 3. Drain and present Frame `N - 1` on the main thread before acquiring Frame `N`'s
///    swapchain texture (preserving single active swapchain acquire and bounded
///    1-job worker depth).
/// 4. Acquire Frame `N`'s swapchain texture on the main thread (handling every
///    `SurfaceAcquire` variant and dimension mismatch, draining the GPU before
///    any `reconfigure` / `recreate_surface` and returning unused slots on skips).
/// 5. Dispatch Frame `N` + matching payload `H` + swapchain target to the worker.
#[allow(clippy::too_many_arguments)]
fn drive_overlapped_redraw<Host, F, T, H>(
    host: &mut Host,
    session: &mut LiveSession,
    last_frame: &mut Instant,
    resumed_from_hidden: &mut bool,
    on_tick: &mut T,
    extract: &mut F,
    dt_override: Option<f64>,
) -> Result<PresentOutcome, Error>
where
    Host: OverlappedPresentHost<H>,
    F: FnMut(&ExtractContext<'_>, &mut Frame) -> Result<H, Error>,
    T: FnMut(&Sim),
{
    let pre_sample_wait_ms = host.wait_pacing_budget()?;

    let sample_start = Instant::now();
    let dt_s = match dt_override {
        Some(dt) => {
            *last_frame = sample_start;
            dt
        }
        None => {
            let dt = sample_start
                .saturating_duration_since(*last_frame)
                .as_secs_f64();
            *last_frame = sample_start;
            dt
        }
    };

    let ticks = match session.step_frame_observing(dt_s, on_tick) {
        Ok(ticks) => ticks,
        Err(err) => {
            let _ = host.drain_gpu_discard();
            return Err(err);
        }
    };
    if !session.should_render() {
        host.drain_gpu_discard()?;
        return Ok(PresentOutcome::Skipped);
    }

    let mut frame = match host.take_slot() {
        Ok(frame) => frame,
        Err(err) => {
            let _ = host.drain_gpu_discard();
            return Err(err);
        }
    };
    if let Err(err) = frame.reset_from_sim(session.sim()) {
        host.return_unused_slot(frame);
        let _ = host.drain_gpu_discard();
        return Err(err);
    }
    let extra_drop = std::mem::take(resumed_from_hidden);
    let ctx = session.extract_context_with_drop(ticks, extra_drop);
    let payload = match extract(&ctx, &mut frame) {
        Ok(payload) => payload,
        Err(err) => {
            host.return_unused_slot(frame);
            let _ = host.drain_gpu_discard();
            return Err(err);
        }
    };
    let prepared = match OwnedPreparedFrame::prepare_or_return(frame) {
        Ok(prepared) => prepared,
        Err((returned_frame, err)) => {
            host.return_unused_slot(returned_frame);
            let _ = host.drain_gpu_discard();
            return Err(err);
        }
    };
    // Measure full producer pre-dispatch work starting at `sample_start`
    // (fixed-step sim + slot reset + extraction + OwnedPreparedFrame::prepare)
    // so BoundedLatencyWait never oversleeps on sim-heavy or catchup frames.
    let prep_ms = sample_start.elapsed().as_secs_f64() * 1000.0;

    if let Err(err) = host.drain_in_flight_and_present() {
        host.return_unused_slot(prepared.into_frame());
        let _ = host.drain_gpu_discard();
        return Err(err);
    }

    let (w, h) = host.surface_size();
    if w == 0 || h == 0 {
        host.return_unused_slot(prepared.into_frame());
        return Ok(PresentOutcome::Skipped);
    }
    if !host.has_surface() {
        if let Err(err) = host.drain_gpu_discard() {
            host.return_unused_slot(prepared.into_frame());
            return Err(err);
        }
        if let Err(err) = host.recreate_surface() {
            host.return_unused_slot(prepared.into_frame());
            return Err(err);
        }
    }
    if !host.is_configured() {
        if let Err(err) = host.drain_gpu_discard() {
            host.return_unused_slot(prepared.into_frame());
            return Err(err);
        }
        host.reconfigure();
    }
    let Some(acquired) = host.acquire_texture() else {
        host.return_unused_slot(prepared.into_frame());
        return Ok(PresentOutcome::Skipped);
    };
    let (tex, reconfigure_after) = match acquired {
        SurfaceAcquire::Success(tex) => (tex, false),
        SurfaceAcquire::Suboptimal(tex) => (tex, true),
        SurfaceAcquire::Timeout => {
            host.return_unused_slot(prepared.into_frame());
            return Ok(PresentOutcome::TimedOut);
        }
        SurfaceAcquire::Occluded => {
            host.return_unused_slot(prepared.into_frame());
            return Ok(PresentOutcome::Occluded);
        }
        SurfaceAcquire::Outdated => {
            host.return_unused_slot(prepared.into_frame());
            host.drain_gpu_discard()?;
            host.reconfigure();
            return Ok(PresentOutcome::Skipped);
        }
        SurfaceAcquire::Lost => {
            host.return_unused_slot(prepared.into_frame());
            host.drain_gpu_discard()?;
            host.recreate_surface()?;
            return Ok(PresentOutcome::Skipped);
        }
        SurfaceAcquire::Validation => {
            host.return_unused_slot(prepared.into_frame());
            return Err(render_err(
                "wgpu surface acquisition failed with a validation error",
            ));
        }
    };
    let (tw, th) = tex.dimensions();
    if tw != w || th != h {
        drop(tex);
        host.return_unused_slot(prepared.into_frame());
        host.drain_gpu_discard()?;
        host.reconfigure();
        return Ok(PresentOutcome::Skipped);
    }

    host.dispatch(
        prepared,
        payload,
        tex,
        reconfigure_after,
        sample_start,
        prep_ms,
        pre_sample_wait_ms,
    )?;
    Ok(PresentOutcome::Presented)
}

struct OverlappedGpuPresentAdapter<'a, H: Send + 'static, M> {
    gpu: &'a mut OverlappedGpuState<H>,
    on_metrics: &'a mut M,
}

impl<H: Send + 'static, M: FnMut(OverlappedFrameMetrics)> OverlappedPresentHost<H>
    for OverlappedGpuPresentAdapter<'_, H, M>
{
    type SurfaceTex = wgpu::SurfaceTexture;

    fn wait_pacing_budget(&mut self) -> Result<f64, Error> {
        let mut needs_reconfigure = false;
        let window = &self.gpu.window;
        let queue = &self.gpu.queue;
        let on_metrics = &mut *self.on_metrics;
        let waited = self.gpu.pipeline.wait_pacing_budget(|target, metrics| {
            finish_swapchain_present(
                window,
                queue,
                target,
                metrics,
                &mut needs_reconfigure,
                on_metrics,
            );
        })?;
        if needs_reconfigure {
            self.gpu.drain_before_surface_change()?;
            self.gpu.reconfigure();
        }
        Ok(waited)
    }

    fn take_slot(&mut self) -> Result<Frame, Error> {
        self.gpu.pipeline.take_slot()
    }

    fn return_unused_slot(&mut self, frame: Frame) {
        self.gpu.pipeline.return_unused_slot(frame);
    }

    fn drain_in_flight_and_present(&mut self) -> Result<(), Error> {
        let mut needs_reconfigure = false;
        let window = &self.gpu.window;
        let queue = &self.gpu.queue;
        let on_metrics = &mut *self.on_metrics;
        self.gpu.pipeline.drain_in_flight(|target, metrics| {
            finish_swapchain_present(
                window,
                queue,
                target,
                metrics,
                &mut needs_reconfigure,
                on_metrics,
            );
        })?;
        if needs_reconfigure {
            self.gpu.drain_before_surface_change()?;
            self.gpu.reconfigure();
        }
        Ok(())
    }

    fn drain_gpu_discard(&mut self) -> Result<(), Error> {
        self.gpu.drain_before_surface_change()
    }

    fn surface_size(&self) -> (u32, u32) {
        (self.gpu.surface_cfg.width, self.gpu.surface_cfg.height)
    }

    fn has_surface(&self) -> bool {
        self.gpu.surface.is_some()
    }

    fn is_configured(&self) -> bool {
        self.gpu.configured
    }

    fn reconfigure(&mut self) {
        self.gpu.reconfigure();
    }

    fn recreate_surface(&mut self) -> Result<(), Error> {
        self.gpu.recreate_surface()
    }

    fn acquire_texture(&mut self) -> Option<SurfaceAcquire<Self::SurfaceTex>> {
        let surface = self.gpu.surface.as_ref()?;
        Some(SurfaceAcquire::from_wgpu(surface.get_current_texture()))
    }

    fn dispatch(
        &mut self,
        prepared: OwnedPreparedFrame,
        payload: H,
        tex: Self::SurfaceTex,
        reconfigure_after: bool,
        sample_start: Instant,
        prep_ms: f64,
        pre_sample_wait_ms: f64,
    ) -> Result<(), Error> {
        let target = SwapchainTarget {
            tex,
            format: self.gpu.surface_cfg.format,
            width: self.gpu.surface_cfg.width,
            height: self.gpu.surface_cfg.height,
            reconfigure_after,
        };
        self.gpu.pipeline.dispatch(
            prepared,
            payload,
            target,
            sample_start,
            prep_ms,
            pre_sample_wait_ms,
        )
    }
}

struct OverlappedDesktopApp<F, O, T, M, H: Send + 'static> {
    cfg: PlatformConfig,
    overlap_cfg: OverlapConfig,
    scene_scale: f32,
    session: LiveSession,
    extract: F,
    overlay: Option<O>,
    on_tick: T,
    on_metrics: M,
    renderer_init: Option<RendererInitFn>,
    pointer: PointerInputController,
    gpu: Option<OverlappedGpuState<H>>,
    last_frame: Instant,
    retry_at: Option<Instant>,
    resumed_from_hidden: bool,
    window_occluded: bool,
    error: Option<Error>,
}

impl<F, O, T, M, H: Send + 'static> Drop for OverlappedDesktopApp<F, O, T, M, H> {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            self.pointer.release_on_exit(gpu.window.as_ref());
        }
    }
}

impl<F, O, T, M, H> OverlappedDesktopApp<F, O, T, M, H>
where
    F: FnMut(&ExtractContext<'_>, &mut Frame) -> Result<H, Error> + 'static,
    O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    T: FnMut(&Sim) + 'static,
    M: FnMut(OverlappedFrameMetrics) + 'static,
    H: Send + 'static,
{
    fn fail(&mut self, event_loop: &ActiveEventLoop, err: Error) {
        if let Some(gpu) = &self.gpu {
            self.pointer.release_on_exit(gpu.window.as_ref());
        }
        if let Some(gpu) = &mut self.gpu {
            let _ = gpu.drain_before_surface_change();
        }
        if self.error.is_none() {
            self.error = Some(err);
        }
        event_loop.exit();
    }

    fn dispatch_event(&mut self, event_loop: &ActiveEventLoop, event: PlatformEvent) {
        if let Err(err) = self.session.handle_event(event) {
            self.fail(event_loop, err);
        }
    }

    impl_runner_ptr!();
}

impl<F, O, T, M, H> ApplicationHandler for OverlappedDesktopApp<F, O, T, M, H>
where
    F: FnMut(&ExtractContext<'_>, &mut Frame) -> Result<H, Error> + 'static,
    O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    T: FnMut(&Sim) + 'static,
    M: FnMut(OverlappedFrameMetrics) + 'static,
    H: Send + 'static,
{
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.error.is_some() {
            event_loop.exit();
            return;
        }
        if self.gpu.is_some() {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Wait);
        let Some(overlay) = self.overlay.take() else {
            self.fail(
                event_loop,
                render_err("overlapped desktop overlay callback was already consumed"),
            );
            return;
        };
        let renderer_init = self.renderer_init.take();
        match OverlappedGpuState::new(
            event_loop,
            &self.cfg,
            self.overlap_cfg,
            self.scene_scale,
            overlay,
            renderer_init,
            self.session.sim(),
        ) {
            Ok(gpu) => {
                let sz = gpu.window.inner_size();
                let has_focus = gpu.window.has_focus();
                self.gpu = Some(gpu);
                self.dispatch_event(
                    event_loop,
                    PlatformEvent::Resized {
                        width: sz.width,
                        height: sz.height,
                    },
                );
                if self.error.is_none() {
                    self.finish_resume(event_loop, has_focus, sz);
                }
            }
            Err(err) => self.fail(event_loop, err),
        }
    }

    impl_device_motion!();

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.error.is_some() || self.session.close_requested() {
            event_loop.exit();
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                if let Some(gpu) = &self.gpu {
                    self.pointer.release_on_exit(gpu.window.as_ref());
                }
                if let Some(gpu) = &mut self.gpu
                    && let Err(err) = gpu.drain_before_surface_change()
                {
                    self.fail(event_loop, err);
                }
                self.dispatch_event(event_loop, PlatformEvent::CloseRequested);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                let was_ok = self.session.should_render();
                self.dispatch_event(
                    event_loop,
                    PlatformEvent::Resized {
                        width: size.width,
                        height: size.height,
                    },
                );
                if self.error.is_some() {
                    return;
                }
                let (resized, redraw) = if let Some(gpu) = &mut self.gpu {
                    let resized = match gpu.resize(size.width, size.height) {
                        Ok(resized) => resized,
                        Err(err) => {
                            self.fail(event_loop, err);
                            return;
                        }
                    };
                    let min = size.width == 0 || size.height == 0;
                    let r = handle_resize_pointer(
                        &mut self.pointer,
                        &mut self.session,
                        self.window_occluded,
                        min,
                        was_ok,
                        gpu.window.as_ref(),
                    );
                    (resized, r)
                } else {
                    (false, Ok(false))
                };
                let reset = matches!(redraw, Ok(true));
                let r = redraw.map(|ok| {
                    ok || (resized && self.retry_at.is_none() && self.session.should_render())
                });
                self.apply_redraw(event_loop, r, reset);
            }
            WindowEvent::Focused(focused) => self.on_focused(event_loop, focused),
            WindowEvent::CursorLeft { .. } => {
                self.pointer.reset_baseline();
            }
            WindowEvent::Occluded(occluded) => {
                let was_occluded = self.session.occluded();
                self.window_occluded = occluded;
                if occluded
                    && let Some(gpu) = &mut self.gpu
                    && let Err(err) = gpu.drain_before_surface_change()
                {
                    self.fail(event_loop, err);
                    return;
                }
                self.on_occluded(event_loop, occluded, was_occluded);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.repeat {
                    return;
                }
                if let Some(key) = translate_physical_key(event.physical_key) {
                    self.dispatch_event(
                        event_loop,
                        PlatformEvent::Key {
                            key,
                            down: event.state == ElementState::Pressed,
                        },
                    );
                    if self.error.is_none() {
                        self.sync_pointer();
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(button) = translate_mouse_button(button) {
                    self.dispatch_event(
                        event_loop,
                        PlatformEvent::MouseButton {
                            button,
                            down: state == ElementState::Pressed,
                        },
                    );
                    if self.error.is_none() {
                        self.sync_pointer();
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(ev) = self.pointer.on_cursor_moved(position.x, position.y) {
                    self.dispatch_event(event_loop, ev);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if let Some((dx, dy)) = translate_scroll_delta(delta) {
                    self.dispatch_event(event_loop, PlatformEvent::Wheel { dx, dy });
                }
            }
            WindowEvent::RedrawRequested => {
                self.retry_at = None;
                let outcome = match &mut self.gpu {
                    Some(gpu) => {
                        let mut host = OverlappedGpuPresentAdapter {
                            gpu,
                            on_metrics: &mut self.on_metrics,
                        };
                        drive_overlapped_redraw(
                            &mut host,
                            &mut self.session,
                            &mut self.last_frame,
                            &mut self.resumed_from_hidden,
                            &mut self.on_tick,
                            &mut self.extract,
                            None,
                        )
                    }
                    None => return,
                };
                if matches!(outcome, Ok(PresentOutcome::Occluded))
                    && let Some(gpu) = &mut self.gpu
                    && let Err(err) = gpu.drain_before_surface_change()
                {
                    self.fail(event_loop, err);
                    return;
                }
                self.finish_present(event_loop, outcome);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.error.is_some() || self.session.close_requested() {
            event_loop.exit();
            return;
        }
        if !self.session.should_render() {
            self.retry_at = None;
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if let Some(deadline) = self.retry_at {
            if Instant::now() >= deadline {
                self.retry_at = None;
                event_loop.set_control_flow(ControlFlow::Wait);
                if let Some(gpu) = &self.gpu {
                    gpu.window.request_redraw();
                }
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

fn noop_snapshot_overlay<H>(_: &SnapshotOverlayContext<'_, H>) -> Result<(), Error> {
    Ok(())
}

fn noop_metrics_observer(_: OverlappedFrameMetrics) {}

#[allow(clippy::too_many_arguments)]
fn run_overlapped_desktop_inner<F, O, T, M, H>(
    sim: Sim,
    bindings: Bindings,
    cfg: PlatformConfig,
    overlap_cfg: OverlapConfig,
    scene_scale: f32,
    extract: F,
    overlay: O,
    on_tick: T,
    on_metrics: M,
    renderer_init: Option<RendererInitFn>,
    pointer_capture: Option<PointerCapture>,
) -> Result<InputRecord, Error>
where
    F: FnMut(&ExtractContext<'_>, &mut Frame) -> Result<H, Error> + 'static,
    O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    T: FnMut(&Sim) + 'static,
    M: FnMut(OverlappedFrameMetrics) + 'static,
    H: Send + 'static,
{
    let scene_scale = validate_scene_scale(scene_scale)?;
    overlap_cfg.validate()?;
    let session = LiveSession::new(sim, bindings, &cfg)?;
    let event_loop = EventLoop::new()
        .map_err(|e| render_err(format!("failed to create desktop event loop: {e}")))?;

    let mut app = OverlappedDesktopApp {
        cfg,
        overlap_cfg,
        scene_scale,
        session,
        extract,
        overlay: Some(overlay),
        on_tick,
        on_metrics,
        renderer_init,
        pointer: PointerInputController::new(pointer_capture),
        gpu: None,
        last_frame: Instant::now(),
        retry_at: None,
        resumed_from_hidden: false,
        window_occluded: false,
        error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| render_err(format!("desktop event loop failed: {e}")))?;

    if let Some(err) = app.error.take() {
        return Err(err);
    }
    Ok(app.session.record())
}

/// Composable opt-in builder for a bounded 2-slot overlapped desktop window
/// session (Issue #218).
///
/// Serial presentation on [`DesktopRunner`] remains the default for GPU-bound
/// scenes and lowest input-to-submit latency. Opt into [`OverlappedDesktopRunner`]
/// on CPU-bound scenes where preparing Frame `N + 1` (`extract` +
/// `OwnedPreparedFrame::prepare`) overlaps profitably with GPU encoding and
/// submission of Frame `N` on a single render worker thread.
///
/// # Ownership & Frame-Matched HUD Guarantee
/// - The main thread strictly owns `EventLoop`, `Window`, `Surface`, `Sim`,
///   `Bindings`, `LiveSession`, `extract`, `on_tick`, `on_metrics`,
///   `get_current_texture()`, `pre_present_notify()`, `queue.present()`, and
///   swapchain reconfiguration (`surface.configure` / surface recreation).
/// - Every `extract(&ExtractContext<'_>, &mut Frame) -> Result<H, Error>` call
///   receives a recycled `&mut Frame` slot (pre-reset via `Frame::reset_from_sim`,
///   retaining `Vec` capacities) and returns an owned, immutable overlay payload
///   `H: Send + 'static` captured from the exact same tick and presentation fraction.
/// - The single render worker owns `Renderer`, `FramePacer`, and `overlay`,
///   invoking `overlay(&SnapshotOverlayContext<'_, H>)` with the exact payload
///   paired with that `Frame` so HUD overlays never read Frame `N + 1`'s state.
#[must_use = "call `.run()` to launch the overlapped desktop window"]
pub struct OverlappedDesktopRunner<
    F,
    H = (),
    O = fn(&SnapshotOverlayContext<'_, H>) -> Result<(), Error>,
    T = fn(&Sim),
    M = fn(OverlappedFrameMetrics),
> {
    sim: Sim,
    bindings: Bindings,
    cfg: PlatformConfig,
    overlap_cfg: OverlapConfig,
    scene_scale: f32,
    extract: F,
    overlay: O,
    on_tick: T,
    on_metrics: M,
    renderer_init: Option<RendererInitFn>,
    pointer_capture: Option<PointerCapture>,
    _marker: std::marker::PhantomData<fn() -> H>,
}

impl<F, H> OverlappedDesktopRunner<F, H>
where
    F: FnMut(&ExtractContext<'_>, &mut Frame) -> Result<H, Error> + 'static,
    H: Send + 'static,
{
    /// Creates an opt-in overlapped desktop runner whose `extract` callback
    /// populates a recycled `&mut Frame` slot and returns an owned, immutable
    /// overlay snapshot `H` matching that frame.
    pub fn new(
        sim: Sim,
        bindings: Bindings,
        cfg: PlatformConfig,
        overlap_cfg: OverlapConfig,
        extract: F,
    ) -> Self {
        Self {
            sim,
            bindings,
            cfg,
            overlap_cfg,
            scene_scale: 1.0,
            extract,
            overlay: noop_snapshot_overlay::<H>,
            on_tick: noop_tick_observer,
            on_metrics: noop_metrics_observer,
            renderer_init: None,
            pointer_capture: None,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<F, H, O, T, M> OverlappedDesktopRunner<F, H, O, T, M>
where
    F: FnMut(&ExtractContext<'_>, &mut Frame) -> Result<H, Error> + 'static,
    H: Send + 'static,
    O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    T: FnMut(&Sim) + 'static,
    M: FnMut(OverlappedFrameMetrics) + 'static,
{
    /// Attaches a `Send` post-tonemap presentation `overlay` callback executed on
    /// the render worker with [`SnapshotOverlayContext`] carrying the immutable
    /// payload `H` captured alongside the rendered `Frame`.
    pub fn with_overlay<O2>(self, overlay: O2) -> OverlappedDesktopRunner<F, H, O2, T, M>
    where
        O2: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    {
        OverlappedDesktopRunner {
            sim: self.sim,
            bindings: self.bindings,
            cfg: self.cfg,
            overlap_cfg: self.overlap_cfg,
            scene_scale: self.scene_scale,
            extract: self.extract,
            overlay,
            on_tick: self.on_tick,
            on_metrics: self.on_metrics,
            renderer_init: self.renderer_init,
            pointer_capture: self.pointer_capture,
            _marker: self._marker,
        }
    }

    /// Attaches a read-only post-tick observer invoked on the main thread once
    /// after each committed fixed simulation tick (identical contract to
    /// [`DesktopRunner::with_tick_observer`]).
    pub fn with_tick_observer<T2>(self, on_tick: T2) -> OverlappedDesktopRunner<F, H, O, T2, M>
    where
        T2: FnMut(&Sim) + 'static,
    {
        OverlappedDesktopRunner {
            sim: self.sim,
            bindings: self.bindings,
            cfg: self.cfg,
            overlap_cfg: self.overlap_cfg,
            scene_scale: self.scene_scale,
            extract: self.extract,
            overlay: self.overlay,
            on_tick,
            on_metrics: self.on_metrics,
            renderer_init: self.renderer_init,
            pointer_capture: self.pointer_capture,
            _marker: self._marker,
        }
    }

    /// Attaches a main-thread observer receiving [`OverlappedFrameMetrics`]
    /// (prep time, render+pace time, pre-sample wait, and sample-to-submit age)
    /// as each presented overlapped frame completes.
    pub fn with_metrics_observer<M2>(
        self,
        on_metrics: M2,
    ) -> OverlappedDesktopRunner<F, H, O, T, M2>
    where
        M2: FnMut(OverlappedFrameMetrics) + 'static,
    {
        OverlappedDesktopRunner {
            sim: self.sim,
            bindings: self.bindings,
            cfg: self.cfg,
            overlap_cfg: self.overlap_cfg,
            scene_scale: self.scene_scale,
            extract: self.extract,
            overlay: self.overlay,
            on_tick: self.on_tick,
            on_metrics,
            renderer_init: self.renderer_init,
            pointer_capture: self.pointer_capture,
            _marker: self._marker,
        }
    }

    /// Sets an opt-in 3D scene render scale in `(0.0, 1.0]` (default `1.0`)
    /// while keeping window size, `LiveSession` input normalization,
    /// [`SnapshotOverlayContext`], `Sim::hash`, `Frame::ir_hash`, and
    /// `InputRecord` unchanged at native surface resolution.
    ///
    /// Shares the exact validation, zero-overhead 1:1 fast path, initial
    /// warming target sizing, `*Srgb` linear vs. `*Unorm` encoded filtering,
    /// and premultiplied-alpha blit contract documented on
    /// [`DesktopRunner::with_scene_scale`].
    pub fn with_scene_scale(mut self, scale: f32) -> Self {
        self.scene_scale = scale;
        self
    }

    /// Attaches (or replaces) an opt-in one-shot initialization hook invoked once
    /// on the main thread immediately after the desktop [`Renderer`] is created
    /// (already configured with the resolved initial 3D scene target size and locked
    /// swapchain format) and before handing it to the overlapped render worker thread
    /// (and before frame 0 is extracted, rendered, or timed).
    ///
    /// HDR depth priming starts off on every adapter. For a profiled,
    /// overdraw-heavy game, call `renderer.set_depth_priming_enabled(true)`
    /// here before warming. Extra geometry can slow down sparse scenes.
    ///
    /// Use this hook to pre-warm built-in passes ([`Renderer::warm_passes`]) and
    /// custom `SurfaceShader` variants ([`Renderer::warm_surface_shaders`]), or to
    /// enable opt-in renderer timing before the worker thread starts so first-use
    /// setup never stalls frame 0 or inflates the first fixed-step delta.
    ///
    /// - Read-only `&Sim` contract: `init` receives `&Sim` at the session's initial
    ///   state before this runner steps it and must not mutate reflected `Sim::world`
    ///   state, so `Sim::hash`, snapshots, and the returned [`InputRecord`] remain unchanged.
    /// - Returning `Err(err)` aborts window startup cleanly and returns `Err(err)`
    ///   from [`Self::run`] without spawning the worker, advancing `Sim`, or drawing
    ///   frame 0.
    pub fn with_renderer_init<R>(mut self, init: R) -> Self
    where
        R: FnOnce(&mut Renderer, &Sim) -> Result<(), Error> + 'static,
    {
        self.renderer_init = Some(Box::new(init));
        self
    }

    /// Attaches (or replaces) an opt-in, runtime-switchable relative pointer
    /// capture policy ([`PointerCapture`]), sharing the exact contract documented
    /// on [`DesktopRunner::with_pointer_capture`] and keeping cursor grab/release
    /// strictly on the main thread alongside `Window` and `LiveSession`.
    pub fn with_pointer_capture(mut self, capture: PointerCapture) -> Self {
        self.pointer_capture = Some(capture);
        self
    }

    /// Launches the interactive overlapped desktop window and returns the
    /// session's lossless [`InputRecord`] when the user closes the window.
    pub fn run(self) -> Result<InputRecord, Error> {
        run_overlapped_desktop_inner(
            self.sim,
            self.bindings,
            self.cfg,
            self.overlap_cfg,
            self.scene_scale,
            self.extract,
            self.overlay,
            self.on_tick,
            self.on_metrics,
            self.renderer_init,
            self.pointer_capture,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{ALL_MOUSE_BUTTONS, ALL_PLATFORM_KEYS};
    use std::collections::BTreeSet;
    use winit::dpi::PhysicalPosition;

    #[test]
    fn initial_window_size_keeps_the_configured_pixel_budget_at_any_scale() {
        // Exercise the actual winit request without opening a window in CI.
        for (width, height) in [(960, 540), (901, 507), (4096, 1)] {
            let cfg = PlatformConfig {
                initial_size: (width, height),
                ..PlatformConfig::default()
            };
            let request = initial_window_attributes(&cfg).inner_size.unwrap();
            for scale in [1.0, 1.25, 2.0] {
                assert_eq!(
                    request.to_physical::<u32>(scale),
                    PhysicalSize::new(width, height),
                    "scale factor {scale}"
                );
            }
        }
    }

    #[test]
    fn pick_surface_format_prefers_srgb_and_rejects_unsupported() {
        use wgpu::TextureFormat::*;
        assert_eq!(
            pick_surface_format(&[Rgba8Unorm, Bgra8UnormSrgb, Rgba16Float]).unwrap(),
            Bgra8UnormSrgb
        );
        assert_eq!(
            pick_surface_format(&[Rgba8Unorm, Rgba8UnormSrgb]).unwrap(),
            Rgba8UnormSrgb
        );
        assert_eq!(
            pick_surface_format(&[Rgba8Unorm, Bgra8Unorm]).unwrap(),
            Bgra8Unorm
        );
        assert_eq!(pick_surface_format(&[Rgba8Unorm]).unwrap(), Rgba8Unorm);

        let err = pick_surface_format(&[Rgba16Float, Depth32Float]).unwrap_err();
        assert_eq!(err.code, "E-RENDER");
    }

    #[test]
    fn clamp_surface_size_handles_minimized_and_hidpi_caps() {
        assert_eq!(clamp_surface_size(0, 720, 8192), (0, 0));
        assert_eq!(clamp_surface_size(1280, 0, 8192), (0, 0));
        assert_eq!(clamp_surface_size(1280, 720, 0), (0, 0));
        assert_eq!(clamp_surface_size(5120, 2880, 8192), (4096, 2880));
        assert_eq!(clamp_surface_size(5120, 2880, 2048), (2048, 2048));
        assert_eq!(clamp_surface_size(1280, 720, 4096), (1280, 720));
    }

    #[test]
    fn translate_key_button_and_scroll_cover_all_variants_and_reject_non_finite() {
        let codes = [
            KeyCode::KeyA,
            KeyCode::KeyB,
            KeyCode::KeyC,
            KeyCode::KeyD,
            KeyCode::KeyE,
            KeyCode::KeyF,
            KeyCode::KeyG,
            KeyCode::KeyH,
            KeyCode::KeyI,
            KeyCode::KeyJ,
            KeyCode::KeyK,
            KeyCode::KeyL,
            KeyCode::KeyM,
            KeyCode::KeyN,
            KeyCode::KeyO,
            KeyCode::KeyP,
            KeyCode::KeyQ,
            KeyCode::KeyR,
            KeyCode::KeyS,
            KeyCode::KeyT,
            KeyCode::KeyU,
            KeyCode::KeyV,
            KeyCode::KeyW,
            KeyCode::KeyX,
            KeyCode::KeyY,
            KeyCode::KeyZ,
            KeyCode::Digit0,
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
            KeyCode::Space,
            KeyCode::Enter,
            KeyCode::Escape,
            KeyCode::Tab,
            KeyCode::Backspace,
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
            KeyCode::ShiftLeft,
            KeyCode::ShiftRight,
            KeyCode::ControlLeft,
            KeyCode::ControlRight,
            KeyCode::AltLeft,
            KeyCode::AltRight,
            KeyCode::F1,
            KeyCode::F2,
            KeyCode::F3,
            KeyCode::F4,
            KeyCode::F5,
            KeyCode::F6,
            KeyCode::F7,
            KeyCode::F8,
            KeyCode::F9,
            KeyCode::F10,
            KeyCode::F11,
            KeyCode::F12,
        ];
        let mapped: BTreeSet<PlatformKey> = codes
            .into_iter()
            .filter_map(|c| translate_physical_key(PhysicalKey::Code(c)))
            .collect();
        let expected: BTreeSet<PlatformKey> = ALL_PLATFORM_KEYS.into_iter().collect();
        assert_eq!(mapped, expected);

        let buttons: BTreeSet<PlatformMouseButton> = [
            MouseButton::Left,
            MouseButton::Right,
            MouseButton::Middle,
            MouseButton::Back,
            MouseButton::Forward,
        ]
        .into_iter()
        .filter_map(translate_mouse_button)
        .collect();
        let expected_btns: BTreeSet<PlatformMouseButton> = ALL_MOUSE_BUTTONS.into_iter().collect();
        assert_eq!(buttons, expected_btns);
        assert_eq!(translate_mouse_button(MouseButton::Other(9)), None);

        assert_eq!(
            translate_scroll_delta(MouseScrollDelta::LineDelta(1.5, -2.0)),
            Some((1.5, -2.0))
        );
        assert_eq!(
            translate_scroll_delta(MouseScrollDelta::PixelDelta(PhysicalPosition::new(
                240.0, -120.0
            ))),
            Some((2.0, -1.0))
        );
        assert_eq!(
            translate_scroll_delta(MouseScrollDelta::LineDelta(f32::NAN, 1.0)),
            None
        );
        assert_eq!(
            translate_scroll_delta(MouseScrollDelta::PixelDelta(PhysicalPosition::new(
                f64::INFINITY,
                0.0
            ))),
            None
        );
    }

    #[test]
    fn required_limits_fit_downlevel_adapter() {
        let adapter = wgpu::Limits {
            max_color_attachments: 1,
            max_color_attachment_bytes_per_sample: 8,
            max_dynamic_storage_buffers_per_pipeline_layout: 0,
            max_storage_buffers_per_shader_stage: 1,
            max_storage_buffers_in_vertex_stage: 1,
            max_storage_buffers_in_fragment_stage: 1,
            max_storage_textures_per_shader_stage: 0,
            max_storage_textures_in_vertex_stage: 0,
            max_storage_textures_in_fragment_stage: 0,
            ..wgpu::Limits::downlevel_defaults()
        };
        let mut failures = Vec::new();
        required_limits(&adapter).check_limits_with_fail_fn(&adapter, false, |field, _, _| {
            failures.push(field);
        });
        assert!(
            failures.is_empty(),
            "unexpected limit failures: {failures:?}"
        );
    }

    #[test]
    fn resolve_recreated_surface_caps_validates_locked_format_and_refreshes_modes() {
        use wgpu::{CompositeAlphaMode, PresentMode, TextureFormat};

        let (alpha, mode) = resolve_recreated_surface_caps(
            &[TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba8Unorm],
            &[
                CompositeAlphaMode::Opaque,
                CompositeAlphaMode::PreMultiplied,
            ],
            &[PresentMode::Fifo, PresentMode::Mailbox],
            TextureFormat::Bgra8UnormSrgb,
            false,
        )
        .unwrap();
        assert_eq!(alpha, CompositeAlphaMode::Opaque);
        assert_eq!(mode, PresentMode::AutoNoVsync);

        // When Immediate/Mailbox disappear after surface recreation, fall back to AutoVsync.
        let (alpha2, mode2) = resolve_recreated_surface_caps(
            &[TextureFormat::Bgra8UnormSrgb],
            &[],
            &[PresentMode::Fifo],
            TextureFormat::Bgra8UnormSrgb,
            false,
        )
        .unwrap();
        assert_eq!(alpha2, CompositeAlphaMode::Auto);
        assert_eq!(mode2, PresentMode::AutoVsync);

        // Missing locked renderer format returns E-RENDER cleanly instead of panicking.
        let err = resolve_recreated_surface_caps(
            &[TextureFormat::Rgba8Unorm],
            &[CompositeAlphaMode::Opaque],
            &[PresentMode::Fifo],
            TextureFormat::Bgra8UnormSrgb,
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, "E-RENDER");
    }

    #[derive(Clone, Copy)]
    struct FakeTex(u32, u32);

    impl SurfaceTarget for FakeTex {
        fn dimensions(&self) -> (u32, u32) {
            (self.0, self.1)
        }
    }

    struct MockPresentHost {
        size: (u32, u32),
        has_surface: bool,
        configured: bool,
        next_acquire: Option<SurfaceAcquire<FakeTex>>,
        render_ok: bool,
        overlay_err: Option<&'static str>,
        recreate_err: Option<&'static str>,
        reconfigure_calls: usize,
        recreate_calls: usize,
        render_calls: usize,
        overlay_calls: usize,
        overlay_sizes: Vec<(u32, u32)>,
        present_calls: usize,
    }

    impl MockPresentHost {
        fn new(width: u32, height: u32) -> Self {
            Self {
                size: (width, height),
                has_surface: true,
                configured: true,
                next_acquire: None,
                render_ok: true,
                overlay_err: None,
                recreate_err: None,
                reconfigure_calls: 0,
                recreate_calls: 0,
                render_calls: 0,
                overlay_calls: 0,
                overlay_sizes: Vec::new(),
                present_calls: 0,
            }
        }
    }

    impl PresentHost for MockPresentHost {
        type SurfaceTex = FakeTex;

        fn surface_size(&self) -> (u32, u32) {
            self.size
        }

        fn has_surface(&self) -> bool {
            self.has_surface
        }

        fn is_configured(&self) -> bool {
            self.configured
        }

        fn reconfigure(&mut self) {
            self.reconfigure_calls += 1;
            self.configured = self.has_surface && self.size.0 > 0 && self.size.1 > 0;
        }

        fn recreate_surface(&mut self) -> Result<(), Error> {
            self.recreate_calls += 1;
            if let Some(msg) = self.recreate_err {
                return Err(render_err(msg));
            }
            self.has_surface = true;
            self.reconfigure();
            Ok(())
        }

        fn acquire_texture(&mut self) -> Option<SurfaceAcquire<Self::SurfaceTex>> {
            if !self.has_surface {
                return None;
            }
            self.next_acquire.take()
        }

        fn render_and_overlay(
            &mut self,
            _tex: &Self::SurfaceTex,
            w: u32,
            h: u32,
        ) -> Result<(), Error> {
            self.render_calls += 1;
            if !self.render_ok {
                return Err(render_err("render_to_view failed"));
            }
            self.overlay_calls += 1;
            self.overlay_sizes.push((w, h));
            if let Some(msg) = self.overlay_err {
                return Err(Error::new("E-OVERLAY", msg));
            }
            Ok(())
        }

        fn pre_present_and_present(&mut self, _tex: Self::SurfaceTex) {
            self.present_calls += 1;
        }
    }

    #[test]
    fn drive_present_frame_skips_overlay_on_unavailable_and_aborts_on_error() {
        // 1. Minimized 0x0 skips without invoking render, overlay, or present.
        let mut h = MockPresentHost::new(0, 480);
        h.next_acquire = Some(SurfaceAcquire::Success(FakeTex(0, 480)));
        assert_eq!(
            drive_present_frame(&mut h).unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(
            (h.render_calls, h.overlay_calls, h.present_calls),
            (0, 0, 0)
        );

        // 2. Outdated, Lost, Timeout, Occluded, and Validation never invoke overlay.
        for (acq, expected) in [
            (SurfaceAcquire::Outdated, PresentOutcome::Skipped),
            (SurfaceAcquire::Lost, PresentOutcome::Skipped),
            (SurfaceAcquire::Timeout, PresentOutcome::TimedOut),
            (SurfaceAcquire::Occluded, PresentOutcome::Occluded),
        ] {
            let mut h = MockPresentHost::new(640, 360);
            h.next_acquire = Some(acq);
            assert_eq!(drive_present_frame(&mut h).unwrap(), expected);
            assert_eq!(
                (h.render_calls, h.overlay_calls, h.present_calls),
                (0, 0, 0)
            );
        }
        let mut h_val = MockPresentHost::new(640, 360);
        h_val.next_acquire = Some(SurfaceAcquire::Validation);
        assert_eq!(
            drive_present_frame(&mut h_val).unwrap_err().code,
            "E-RENDER"
        );
        assert_eq!(
            (h_val.render_calls, h_val.overlay_calls, h_val.present_calls),
            (0, 0, 0)
        );

        // 3. Stale swapchain texture dimensions skip and reconfigure without overlay.
        let mut h_mis = MockPresentHost::new(640, 360);
        h_mis.next_acquire = Some(SurfaceAcquire::Success(FakeTex(320, 180)));
        assert_eq!(
            drive_present_frame(&mut h_mis).unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(h_mis.reconfigure_calls, 1);
        assert_eq!(
            (h_mis.render_calls, h_mis.overlay_calls, h_mis.present_calls),
            (0, 0, 0)
        );

        // 4. Missing surface that fails recreation returns Err without invoking overlay.
        let mut h_rec = MockPresentHost::new(640, 360);
        h_rec.has_surface = false;
        h_rec.recreate_err = Some("lost surface");
        assert_eq!(
            drive_present_frame(&mut h_rec).unwrap_err().code,
            "E-RENDER"
        );
        assert_eq!(
            (
                h_rec.recreate_calls,
                h_rec.overlay_calls,
                h_rec.present_calls
            ),
            (1, 0, 0)
        );

        // 5. Render error short-circuits before overlay and present.
        let mut h_rerr = MockPresentHost::new(640, 360);
        h_rerr.render_ok = false;
        h_rerr.next_acquire = Some(SurfaceAcquire::Success(FakeTex(640, 360)));
        assert_eq!(
            drive_present_frame(&mut h_rerr).unwrap_err().code,
            "E-RENDER"
        );
        assert_eq!(
            (
                h_rerr.render_calls,
                h_rerr.overlay_calls,
                h_rerr.present_calls
            ),
            (1, 0, 0)
        );

        // 6. Overlay error propagates and drops texture without presenting.
        let mut h_oerr = MockPresentHost::new(640, 360);
        h_oerr.overlay_err = Some("overlay failure");
        h_oerr.next_acquire = Some(SurfaceAcquire::Success(FakeTex(640, 360)));
        assert_eq!(
            drive_present_frame(&mut h_oerr).unwrap_err().code,
            "E-OVERLAY"
        );
        assert_eq!(
            (
                h_oerr.render_calls,
                h_oerr.overlay_calls,
                h_oerr.present_calls
            ),
            (1, 1, 0)
        );

        // 7. Suboptimal valid texture invokes overlay, presents, then reconfigures.
        let mut h_sub = MockPresentHost::new(640, 360);
        h_sub.next_acquire = Some(SurfaceAcquire::Suboptimal(FakeTex(640, 360)));
        assert_eq!(
            drive_present_frame(&mut h_sub).unwrap(),
            PresentOutcome::Presented
        );
        assert_eq!(
            (
                h_sub.render_calls,
                h_sub.overlay_calls,
                h_sub.present_calls,
                h_sub.reconfigure_calls
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(h_sub.overlay_sizes, vec![(640, 360)]);

        // 8. Resized Success passes updated physical dimensions to overlay.
        h_sub.size = (800, 600);
        h_sub.next_acquire = Some(SurfaceAcquire::Success(FakeTex(800, 600)));
        assert_eq!(
            drive_present_frame(&mut h_sub).unwrap(),
            PresentOutcome::Presented
        );
        assert_eq!(h_sub.overlay_sizes, vec![(640, 360), (800, 600)]);

        // 9. Unconfigured surface reconfigures before acquiring and presenting.
        let mut h_unconf = MockPresentHost::new(640, 360);
        h_unconf.configured = false;
        h_unconf.next_acquire = Some(SurfaceAcquire::Success(FakeTex(640, 360)));
        assert_eq!(
            drive_present_frame(&mut h_unconf).unwrap(),
            PresentOutcome::Presented
        );
        assert!(h_unconf.configured);
        assert_eq!(
            (
                h_unconf.reconfigure_calls,
                h_unconf.overlay_calls,
                h_unconf.present_calls
            ),
            (1, 1, 1)
        );

        // 10. acquire_texture() == None skips cleanly without invoking overlay or present.
        let mut h_none = MockPresentHost::new(640, 360);
        h_none.next_acquire = None;
        assert_eq!(
            drive_present_frame(&mut h_none).unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(
            (
                h_none.render_calls,
                h_none.overlay_calls,
                h_none.present_calls
            ),
            (0, 0, 0)
        );
    }

    fn request_headless_test_device() -> (wgpu::Device, wgpu::Queue, AdapterSummary) {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends =
            wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(instance_desc);
        let try_req = |fallback: bool| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: fallback,
                apply_limit_buckets: false,
            }))
        };
        let adapter = if cfg!(target_os = "macos") {
            try_req(false).or_else(|_| try_req(true))
        } else {
            try_req(true).or_else(|_| try_req(false))
        }
        .expect("headless GPU or software adapter for overlay test");
        let limits = required_limits(&adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("scrim-platform-overlay-test-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless overlay test device");
        let summary = AdapterSummary::from(device.adapter_info());
        (device, queue, summary)
    }

    fn readback_rgba8(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = u64::from(padded_bpr) * u64::from(height);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay-test-readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("overlay-test-copy"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded_bpr as usize;
            out.extend_from_slice(&data[start..start + unpadded_bpr as usize]);
        }
        drop(data);
        staging.unmap();
        out
    }

    fn blit_straight_rgba8_rect(
        ctx: &OverlayContext<'_>,
        rect: (u32, u32, u32, u32),
        rgba: [u8; 4],
    ) {
        const WGSL: &str = r#"
@group(0) @binding(0) var overlay_tex: texture_2d<f32>;
@group(0) @binding(1) var overlay_sampler: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(1 - i32(vid & 2u) * 2);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let s = textureSample(overlay_tex, overlay_sampler, in.uv);
    return vec4<f32>(s.rgb * s.a, s.a);
}
"#;
        let tex_fmt = if ctx.format.has_srgb_suffix() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let mut pixels = vec![0u8; (ctx.width * ctx.height * 4) as usize];
        let (x0, y0, x1, y1) = rect;
        for y in y0.min(ctx.height)..y1.min(ctx.height) {
            for x in x0.min(ctx.width)..x1.min(ctx.width) {
                let idx = ((y * ctx.width + x) * 4) as usize;
                pixels[idx..idx + 4].copy_from_slice(&rgba);
            }
        }
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-overlay-src"),
            size: wgpu::Extent3d {
                width: ctx.width,
                height: ctx.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: tex_fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ctx.width * 4),
                rows_per_image: Some(ctx.height),
            },
            wgpu::Extent3d {
                width: ctx.width,
                height: ctx.height,
                depth_or_array_layers: 1,
            },
        );
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test-overlay-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-overlay-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test-overlay-shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL)),
            });
        let pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("test-overlay-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("test-overlay-pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ctx.format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-overlay-enc"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
    }

    #[test]
    fn overlay_blits_premultiplied_rect_across_resize_pause_and_formats_without_affecting_hashes() {
        use scrim_core::glam::Vec3;
        use scrim_core::{App, Config, Ctx, reflect};
        use scrim_render::{Camera, Instance, Material, Primitive};

        reflect! {
            pub struct TestPauseMenu {
                pub paused: bool = false,
                pub steps: u32 = 0,
            }
        }

        fn step_menu(ctx: &mut Ctx<'_>) -> Result<(), Error> {
            let mut m = ctx.res_mut::<TestPauseMenu>()?;
            if !m.paused {
                m.steps = m.steps.saturating_add(1);
            }
            Ok(())
        }

        let mut app = App::new();
        app.tick_hz = 60;
        app.resource(TestPauseMenu::default());
        app.system("test::step", step_menu)
            .writes::<TestPauseMenu>();
        app.schedule("[[tick]]\nname = \"test::step\"\n").unwrap();
        let mut sim = app.build(&Config::default()).unwrap();
        sim.step().unwrap();

        let mut frame = Frame {
            tick: sim.tick(),
            camera: Camera {
                eye: Vec3::new(0.0, 1.0, 3.0),
                target: Vec3::new(0.0, 0.5, 0.0),
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.05,
                far: 50.0,
            },
            ..Frame::default()
        };
        frame.instances.push(Instance::new(
            1,
            "cube",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(0.0, 0.5, 0.0),
            Material {
                albedo: [0.12, 0.14, 0.18, 1.0],
                roughness: 0.8,
                ..Material::default()
            },
        ));

        let sim_hash_before = sim.hash().unwrap();
        let ir_hash_before = frame.ir_hash().unwrap();
        let (device, queue, summary) = request_headless_test_device();

        for target_format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let mut renderer = Renderer::from_device(
                device.clone(),
                queue.clone(),
                summary.clone(),
                target_format,
                RenderConfig {
                    width: 64,
                    height: 48,
                    shadow_size: 256,
                    backend: BackendPref::Auto,
                },
            )
            .unwrap();

            for (step_idx, (w, h, paused, rect, rgba)) in [
                (
                    0usize,
                    (64u32, 48u32, false, (6, 6, 26, 20), [230, 48, 32, 180]),
                ),
                (
                    1usize,
                    (96u32, 64u32, true, (10, 8, 42, 26), [40, 224, 140, 192]),
                ),
            ] {
                if paused {
                    sim.world
                        .try_resource_mut::<TestPauseMenu>()
                        .unwrap()
                        .paused = true;
                    let steps_before = sim.world.try_resource::<TestPauseMenu>().unwrap().steps;
                    sim.step().unwrap();
                    assert_eq!(
                        sim.world.try_resource::<TestPauseMenu>().unwrap().steps,
                        steps_before,
                        "paused game state remains frozen while tick advances"
                    );
                }

                let make_target = |label: &str| {
                    device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: target_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                };

                let base_tex = make_target("base-target");
                let base_view = base_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let mut scene_blitter = SceneBlitter::new();
                render_target_with_overlay(
                    &mut renderer,
                    &mut scene_blitter,
                    1.0,
                    &device,
                    &queue,
                    &frame,
                    &sim,
                    &base_view,
                    target_format,
                    w,
                    h,
                    &mut |_: &OverlayContext<'_>| Ok(()),
                )
                .unwrap();
                let base_px = readback_rgba8(&device, &queue, &base_tex, w, h);

                let sim_hash_pre = sim.hash().unwrap();
                let ir_hash_pre = frame.ir_hash().unwrap();

                let ov_tex = make_target("overlay-target");
                let ov_view = ov_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let mut observed = None;
                render_target_with_overlay(
                    &mut renderer,
                    &mut scene_blitter,
                    1.0,
                    &device,
                    &queue,
                    &frame,
                    &sim,
                    &ov_view,
                    target_format,
                    w,
                    h,
                    &mut |ctx: &OverlayContext<'_>| {
                        let is_paused = ctx.sim.world.try_resource::<TestPauseMenu>()?.paused;
                        observed = Some((ctx.width, ctx.height, ctx.format, is_paused));
                        blit_straight_rgba8_rect(ctx, rect, rgba);
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(observed, Some((w, h, target_format, paused)));
                assert_eq!(
                    sim.hash().unwrap(),
                    sim_hash_pre,
                    "overlay must never change Sim::hash"
                );
                assert_eq!(
                    frame.ir_hash().unwrap(),
                    ir_hash_pre,
                    "overlay must never change Frame::ir_hash"
                );
                let ov_px = readback_rgba8(&device, &queue, &ov_tex, w, h);

                // Outside the overlay rect: 0 byte difference vs un-overlaid `render_to_view`.
                // Inside the overlay rect: verify exact premultiplied blend within ±2 LSB
                // in linear light (for `Rgba8UnormSrgb`) or encoded space (for `Rgba8Unorm`).
                let linear_to_srgb = |c: f32| -> f32 {
                    let c = scrim_math::dmath::clamp(c, 0.0, 1.0);
                    if c <= 0.003_130_8 {
                        c * 12.92
                    } else {
                        1.055 * scrim_math::dmath::powf(c, 1.0 / 2.4) - 0.055
                    }
                };
                let srgb_to_lin = |b: u8| -> f32 {
                    let s = f32::from(b) / 255.0;
                    if s <= 0.040_45 {
                        s / 12.92
                    } else {
                        scrim_math::dmath::powf((s + 0.055) / 1.055, 2.4)
                    }
                };
                let a = f32::from(rgba[3]) / 255.0;

                let mut exterior_diffs = 0usize;
                let mut interior_checked = 0usize;
                for y in 0..h {
                    for x in 0..w {
                        let idx = ((y * w + x) * 4) as usize;
                        let inside = x >= rect.0 && x < rect.2 && y >= rect.1 && y < rect.3;
                        if inside {
                            interior_checked += 1;
                            for c in 0..3 {
                                let expected = if target_format.has_srgb_suffix() {
                                    let lin = srgb_to_lin(rgba[c]) * a
                                        + srgb_to_lin(base_px[idx + c]) * (1.0 - a);
                                    (linear_to_srgb(lin) * 255.0 + 0.5) as i32
                                } else {
                                    let enc = (f32::from(rgba[c]) / 255.0) * a
                                        + (f32::from(base_px[idx + c]) / 255.0) * (1.0 - a);
                                    (enc * 255.0 + 0.5) as i32
                                };
                                let actual = i32::from(ov_px[idx + c]);
                                assert!(
                                    (actual - expected).abs() <= 2,
                                    "pixel ({x},{y}) ch {c} mismatch for {target_format:?}: actual={actual}, expected={expected} (base={}, ov={})",
                                    base_px[idx + c],
                                    rgba[c]
                                );
                            }
                            let ch = if step_idx == 0 { 0 } else { 1 };
                            assert!(
                                ov_px[idx + ch] > base_px[idx + ch].saturating_add(15),
                                "pixel ({x},{y}) ch {ch} should visibly brighten toward badge tint"
                            );
                        } else if ov_px[idx..idx + 4] != base_px[idx..idx + 4] {
                            exterior_diffs += 1;
                        }
                    }
                }
                assert_eq!(
                    exterior_diffs, 0,
                    "pixels outside overlay rect must stay bit-identical ({target_format:?}, {w}x{h})"
                );
                let rect_area = ((rect.2 - rect.0) * (rect.3 - rect.1)) as usize;
                assert_eq!(interior_checked, rect_area);

                // Ordinary offline `Renderer::render` never runs desktop overlays.
                if step_idx == 0 && target_format == wgpu::TextureFormat::Rgba8UnormSrgb {
                    let offline = renderer.render(&frame).unwrap();
                    assert_eq!(
                        offline.rgba(),
                        base_px.as_slice(),
                        "offline Renderer::render must exclude desktop overlays"
                    );
                }

                // Reset pause flag for second format iteration.
                if paused {
                    sim.world
                        .try_resource_mut::<TestPauseMenu>()
                        .unwrap()
                        .paused = false;
                }
            }

            // Overlay error propagates cleanly without panicking.
            let err_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("err-target"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 48,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let err_view = err_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let mut scene_blitter = SceneBlitter::new();
            let err = render_target_with_overlay(
                &mut renderer,
                &mut scene_blitter,
                1.0,
                &device,
                &queue,
                &frame,
                &sim,
                &err_view,
                target_format,
                64,
                48,
                &mut |_: &OverlayContext<'_>| Err(Error::new("E-OVERLAY", "synthetic fail")),
            )
            .unwrap_err();
            assert_eq!(err.code, "E-OVERLAY");
        }

        // Simulation and Frame hashes remain bit-exact against an overlay-free reference run.
        let mut ref_sim = app.build(&Config::default()).unwrap();
        ref_sim.step().unwrap();
        assert_eq!(ref_sim.hash().unwrap(), sim_hash_before);
        assert_eq!(frame.ir_hash().unwrap(), ir_hash_before);
    }

    #[test]
    fn redraw_step_observes_each_committed_tick_and_desktop_runner_composes_hooks() {
        use scrim_core::{App, Config, Ctx};

        let mut app = App::new();
        app.tick_hz = 60;
        let sim = app.build(&Config::default()).unwrap();
        let cfg = PlatformConfig {
            max_frame_dt_s: 0.1,
            max_substeps: 4,
            ..PlatformConfig::default()
        };
        let mut session = LiveSession::new(sim, Bindings::default(), &cfg).unwrap();

        let mut observed = Vec::new();
        let mut extracted_ticks = Vec::new();
        let mut resumed_from_hidden = false;

        // 1) Catchup frame (1/30s = 2 ticks at 60 Hz): observer sees [1, 2], extractor sees [2].
        let f1 = drive_redraw_step(
            &mut session,
            1.0 / 30.0,
            &mut resumed_from_hidden,
            &mut |s: &Sim| observed.push(s.tick()),
            &mut |ctx: &ExtractContext<'_>| {
                assert_eq!(ctx.ticks_committed(), 2);
                assert!(!ctx.time_dropped());
                assert!(!ctx.paused());
                assert_eq!(ctx.alpha(), 0.0);
                extracted_ticks.push(ctx.sim().tick());
                Frame::from_sim(ctx.sim())
            },
        )
        .unwrap();
        assert!(f1.is_some());
        assert_eq!(observed, vec![1, 2]);
        assert_eq!(extracted_ticks, vec![2]);

        // 2) Extra redraw (0.0s) and sub-tick delta (0.002s): redraws frame at tick 2, ZERO new tick observations,
        //    with distinct presentation fractions on the same committed tick.
        let mut same_tick_alphas = Vec::new();
        for dt in [0.0, 0.002] {
            let f = drive_redraw_step(
                &mut session,
                dt,
                &mut resumed_from_hidden,
                &mut |s: &Sim| observed.push(s.tick()),
                &mut |ctx: &ExtractContext<'_>| {
                    assert_eq!(ctx.ticks_committed(), 0);
                    assert!(!ctx.time_dropped());
                    same_tick_alphas.push(ctx.alpha());
                    extracted_ticks.push(ctx.sim().tick());
                    Frame::from_sim(ctx.sim())
                },
            )
            .unwrap();
            assert!(f.is_some());
        }
        assert_eq!(observed, vec![1, 2]);
        assert_eq!(extracted_ticks, vec![2, 2, 2]);
        assert_eq!(same_tick_alphas[0], 0.0);
        assert!((same_tick_alphas[1] - 0.12).abs() < 1e-9);

        // 3) Clamped-away stall (10.0s -> max_substeps=4): only committed ticks [3, 4, 5, 6] observed,
        //    and time_dropped is flagged with alpha shed to 0.0.
        let f_stall = drive_redraw_step(
            &mut session,
            10.0,
            &mut resumed_from_hidden,
            &mut |s: &Sim| observed.push(s.tick()),
            &mut |ctx: &ExtractContext<'_>| {
                assert_eq!(ctx.ticks_committed(), 4);
                assert!(ctx.time_dropped());
                assert_eq!(ctx.alpha(), 0.0);
                extracted_ticks.push(ctx.sim().tick());
                Frame::from_sim(ctx.sim())
            },
        )
        .unwrap();
        assert!(f_stall.is_some());
        assert_eq!(observed, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(extracted_ticks, vec![2, 2, 2, 6]);

        // 4) Minimized (0x0) suppresses extract while still honoring per-tick stepping cleanly
        //    and preserving `resumed_from_hidden` until the first rendered redraw.
        resumed_from_hidden = true;
        session
            .handle_event(PlatformEvent::Resized {
                width: 0,
                height: 0,
            })
            .unwrap();
        let f_min = drive_redraw_step(
            &mut session,
            1.0 / 60.0,
            &mut resumed_from_hidden,
            &mut |s: &Sim| observed.push(s.tick()),
            &mut |ctx: &ExtractContext<'_>| {
                extracted_ticks.push(ctx.sim().tick());
                Frame::from_sim(ctx.sim())
            },
        )
        .unwrap();
        assert!(f_min.is_none());
        assert!(
            resumed_from_hidden,
            "unrendered redraw must not consume resume flag"
        );
        assert_eq!(observed, vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(extracted_ticks, vec![2, 2, 2, 6]);

        // Restoring non-zero size delivers `time_dropped == true` once and clears the flag.
        session
            .handle_event(PlatformEvent::Resized {
                width: 640,
                height: 360,
            })
            .unwrap();
        let f_restored = drive_redraw_step(
            &mut session,
            0.0,
            &mut resumed_from_hidden,
            &mut |s: &Sim| observed.push(s.tick()),
            &mut |ctx: &ExtractContext<'_>| {
                assert!(ctx.time_dropped());
                assert_eq!(ctx.ticks_committed(), 0);
                Frame::from_sim(ctx.sim())
            },
        )
        .unwrap();
        assert!(f_restored.is_some());
        assert!(!resumed_from_hidden);
        let f_after_restore = drive_redraw_step(
            &mut session,
            0.0,
            &mut resumed_from_hidden,
            &mut |s: &Sim| observed.push(s.tick()),
            &mut |ctx: &ExtractContext<'_>| {
                assert!(!ctx.time_dropped());
                Frame::from_sim(ctx.sim())
            },
        )
        .unwrap();
        assert!(f_after_restore.is_some());

        // 5) Failed tick returns Err, never reports the failed tick, and skips extract.
        fn fail_tick_2(ctx: &mut Ctx<'_>) -> Result<(), Error> {
            if ctx.tick() == 1 {
                return Err(Error::new("E-STEP-FAIL", "synthetic step failure"));
            }
            Ok(())
        }
        let mut fail_app = App::new();
        fail_app.tick_hz = 60;
        fail_app.system("fail_tick_2", fail_tick_2);
        fail_app
            .schedule("[[tick]]\nname = \"fail_tick_2\"\n")
            .unwrap();
        let mut fail_session = LiveSession::new(
            fail_app.build(&Config::default()).unwrap(),
            Bindings::default(),
            &cfg,
        )
        .unwrap();
        let mut fail_obs = Vec::new();
        let mut fail_ext = 0usize;
        let mut fail_resumed = false;
        let err = drive_redraw_step(
            &mut fail_session,
            3.0 / 60.0,
            &mut fail_resumed,
            &mut |s: &Sim| fail_obs.push(s.tick()),
            &mut |ctx: &ExtractContext<'_>| {
                fail_ext += 1;
                Frame::from_sim(ctx.sim())
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "E-STEP-FAIL");
        assert_eq!(fail_obs, vec![1]);
        assert_eq!(fail_ext, 0);

        // 6) Verify DesktopRunner composes capturing FnMut overlays, tick observers, and
        //    opt-in ExtractContext extractors in either builder order without a display server.
        let mut obs_log = Vec::<u64>::new();
        let mut ov_log = Vec::<u32>::new();
        let r1 = DesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            Frame::from_sim,
        )
        .with_tick_observer(|_s: &Sim| {})
        .with_tick_observer(move |s: &Sim| {
            obs_log.push(s.tick());
        })
        .with_overlay(|_ctx: &OverlayContext<'_>| Ok(()))
        .with_overlay(move |ctx: &OverlayContext<'_>| {
            ov_log.push(ctx.width);
            Ok(())
        });
        let mut obs_log2 = Vec::<u64>::new();
        let r2 = DesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            Frame::from_sim,
        )
        .with_overlay(|_ctx: &OverlayContext<'_>| Ok(()))
        .with_tick_observer(move |s: &Sim| {
            obs_log2.push(s.tick());
        });
        let mut alpha_log = Vec::<f64>::new();
        let mut obs_log3 = Vec::<u64>::new();
        let r3 = DesktopRunner::with_context(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            move |ctx: &ExtractContext<'_>| {
                alpha_log.push(ctx.alpha());
                Frame::from_sim(ctx.sim())
            },
        )
        .with_tick_observer(move |s: &Sim| {
            obs_log3.push(s.tick());
        })
        .with_overlay(|_ctx: &OverlayContext<'_>| Ok(()));
        let r4 = DesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            |sim| {
                let _ = sim.tick();
                Frame::from_sim(sim)
            },
        );
        let r5 = DesktopRunner::with_context(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg,
            |ctx| {
                let _ = ctx.alpha();
                Frame::from_sim(ctx.sim())
            },
        );
        drop((r1, r2, r3, r4, r5));
    }

    #[test]
    fn redraw_step_pause_policy_and_identical_ir_hash_at_same_alpha() {
        use scrim_core::{App, Config};
        use scrim_math::glam::Vec3;
        use scrim_render::{Instance, Material, Primitive};

        let mut app = App::new();
        app.tick_hz = 60;
        let cfg = PlatformConfig::default();
        let mut session = LiveSession::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            &cfg,
        )
        .unwrap();
        let mut resumed = false;

        let build_interpolated_frame = |ctx: &ExtractContext<'_>| -> Result<Frame, Error> {
            let mut frame = Frame::from_sim(ctx.sim())?;
            let x = (ctx.sim().tick() as f32) + (ctx.alpha() as f32);
            frame.instances.push(Instance::new(
                1,
                "blade",
                Primitive::Sphere {
                    radius: 0.25,
                    rings: 8,
                    segments: 12,
                },
                Vec3::new(x, 1.0, 0.0),
                Material::default(),
            ));
            Ok(frame)
        };

        // Advance 1 tick + half-tick remainder: alpha = 0.5.
        let f_a = drive_redraw_step(
            &mut session,
            1.5 / 60.0,
            &mut resumed,
            &mut |_| {},
            &mut |ctx| {
                assert!((ctx.alpha() - 0.5).abs() < 1e-12);
                assert!(!ctx.paused());
                build_interpolated_frame(ctx)
            },
        )
        .unwrap()
        .unwrap();

        // Repeated render-only draw (dt = 0.0) at the exact same fraction reproduces bit-exact IR!
        let f_a_repeat =
            drive_redraw_step(&mut session, 0.0, &mut resumed, &mut |_| {}, &mut |ctx| {
                assert!((ctx.alpha() - 0.5).abs() < 1e-12);
                assert_eq!(ctx.ticks_committed(), 0);
                build_interpolated_frame(ctx)
            })
            .unwrap()
            .unwrap();
        assert_eq!(f_a.ir_hash().unwrap(), f_a_repeat.ir_hash().unwrap());

        // Another sub-tick draw (dt = 0.25 / 60.0) at the SAME tick produces a distinct IR hash!
        let f_b = drive_redraw_step(
            &mut session,
            0.25 / 60.0,
            &mut resumed,
            &mut |_| {},
            &mut |ctx| {
                assert!((ctx.alpha() - 0.75).abs() < 1e-12);
                assert_eq!(ctx.ticks_committed(), 0);
                build_interpolated_frame(ctx)
            },
        )
        .unwrap()
        .unwrap();
        assert_ne!(f_a.ir_hash().unwrap(), f_b.ir_hash().unwrap());

        // Pause (`Time::paused = true`): alpha pins to 1.0 across draws with zero oscillation.
        session
            .sim_mut()
            .world
            .try_resource_mut::<scrim_core::Time>()
            .unwrap()
            .paused = true;
        let f_p1 = drive_redraw_step(
            &mut session,
            0.2 / 60.0,
            &mut resumed,
            &mut |_| {},
            &mut |ctx| {
                assert!(ctx.paused());
                assert_eq!(ctx.alpha(), 1.0);
                build_interpolated_frame(ctx)
            },
        )
        .unwrap()
        .unwrap();
        let f_p2 = drive_redraw_step(&mut session, 0.0, &mut resumed, &mut |_| {}, &mut |ctx| {
            assert!(ctx.paused());
            assert_eq!(ctx.alpha(), 1.0);
            build_interpolated_frame(ctx)
        })
        .unwrap()
        .unwrap();
        assert_eq!(f_p1.ir_hash().unwrap(), f_p2.ir_hash().unwrap());
    }

    struct FakeOverlappedHost {
        size: (u32, u32),
        has_surface: bool,
        configured: bool,
        acquires: std::collections::VecDeque<Option<SurfaceAcquire<FakeTex>>>,
        free_slots: Vec<Frame>,
        in_flight: Option<(OwnedPreparedFrame, u64, bool)>,
        log: Vec<String>,
        presented: Vec<(u64, u64, bool)>,
        dispatched_prep_ms: Vec<f64>,
        fail_wait: Option<Error>,
        fail_drain_present: Option<Error>,
        fail_recreate: Option<Error>,
        complete_during_wait: bool,
        wait_return_ms: f64,
    }

    impl FakeOverlappedHost {
        fn new(w: u32, h: u32) -> Self {
            Self {
                size: (w, h),
                has_surface: true,
                configured: true,
                acquires: std::collections::VecDeque::new(),
                free_slots: vec![Frame::default(), Frame::default()],
                in_flight: None,
                log: Vec::new(),
                presented: Vec::new(),
                dispatched_prep_ms: Vec::new(),
                fail_wait: None,
                fail_drain_present: None,
                fail_recreate: None,
                complete_during_wait: false,
                wait_return_ms: 0.0,
            }
        }
    }

    impl OverlappedPresentHost<u64> for FakeOverlappedHost {
        type SurfaceTex = FakeTex;

        fn wait_pacing_budget(&mut self) -> Result<f64, Error> {
            self.log.push("wait".into());
            if let Some(err) = self.fail_wait.take() {
                return Err(err);
            }
            if self.complete_during_wait
                && let Some((prep, payload, reconf)) = self.in_flight.take()
            {
                let tick = prep.frame().tick;
                self.free_slots.push(prep.into_frame());
                self.presented.push((tick, payload, reconf));
                if reconf {
                    self.log.push("wait_drain_gpu_discard".into());
                    self.log.push("wait_reconfigure".into());
                    self.configured = true;
                }
            }
            Ok(self.wait_return_ms)
        }

        fn take_slot(&mut self) -> Result<Frame, Error> {
            self.log.push("take_slot".into());
            let mut slot = self
                .free_slots
                .pop()
                .ok_or_else(|| render_err("no free overlapped slot"))?;
            slot.clear_for_reuse();
            Ok(slot)
        }

        fn return_unused_slot(&mut self, mut frame: Frame) {
            self.log.push("return_slot".into());
            frame.clear_for_reuse();
            self.free_slots.push(frame);
        }

        fn drain_in_flight_and_present(&mut self) -> Result<(), Error> {
            self.log.push("drain_present".into());
            if let Some(err) = self.fail_drain_present.take() {
                if let Some((prep, _, _)) = self.in_flight.take() {
                    self.free_slots.push(prep.into_frame());
                }
                return Err(err);
            }
            if let Some((prep, payload, reconf)) = self.in_flight.take() {
                let tick = prep.frame().tick;
                self.free_slots.push(prep.into_frame());
                self.presented.push((tick, payload, reconf));
                if reconf {
                    self.log.push("drain_gpu_discard".into());
                    self.log.push("reconfigure".into());
                    self.configured = true;
                }
            }
            Ok(())
        }

        fn drain_gpu_discard(&mut self) -> Result<(), Error> {
            self.log.push("drain_gpu_discard".into());
            if let Some((prep, _, _)) = self.in_flight.take() {
                self.free_slots.push(prep.into_frame());
            }
            Ok(())
        }

        fn surface_size(&self) -> (u32, u32) {
            self.size
        }

        fn has_surface(&self) -> bool {
            self.has_surface
        }

        fn is_configured(&self) -> bool {
            self.configured
        }

        fn reconfigure(&mut self) {
            self.log.push("reconfigure".into());
            self.configured = self.has_surface && self.size.0 > 0 && self.size.1 > 0;
        }

        fn recreate_surface(&mut self) -> Result<(), Error> {
            self.log.push("recreate_surface".into());
            if let Some(err) = self.fail_recreate.take() {
                return Err(err);
            }
            self.has_surface = true;
            self.reconfigure();
            Ok(())
        }

        fn acquire_texture(&mut self) -> Option<SurfaceAcquire<Self::SurfaceTex>> {
            self.log.push("acquire".into());
            self.acquires.pop_front().flatten()
        }

        fn dispatch(
            &mut self,
            prepared: OwnedPreparedFrame,
            payload: u64,
            _tex: Self::SurfaceTex,
            reconfigure_after: bool,
            _sample_start: Instant,
            prep_ms: f64,
            _pre_sample_wait_ms: f64,
        ) -> Result<(), Error> {
            self.log
                .push(format!("dispatch({})", prepared.frame().tick));
            self.dispatched_prep_ms.push(prep_ms);
            assert!(
                self.in_flight.is_none(),
                "dispatch called while prior frame was still in flight"
            );
            self.in_flight = Some((prepared, payload, reconfigure_after));
            Ok(())
        }
    }

    #[test]
    fn overlapped_redraw_handles_all_swapchain_states_and_conserves_slots() {
        use scrim_core::{App, Config};

        let mut app = App::new();
        app.tick_hz = 60;
        let cfg = PlatformConfig::default();
        let mut session = LiveSession::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            &cfg,
        )
        .unwrap();
        let mut host = FakeOverlappedHost::new(640, 360);
        let mut last_frame = Instant::now();
        let mut resumed = false;
        let mut extract_ok = |ctx: &ExtractContext<'_>, frame: &mut Frame| -> Result<u64, Error> {
            assert_eq!(frame.tick, ctx.sim().tick());
            Ok(ctx.sim().tick())
        };

        // 1) Normal Success followed by Suboptimal: Frame 1 is presented before Frame 2 dispatches,
        //    and Suboptimal triggers drain_gpu_discard + reconfigure on completion.
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(640, 360))));
        host.acquires
            .push_back(Some(SurfaceAcquire::Suboptimal(FakeTex(640, 360))));
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(640, 360))));

        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        assert_eq!(host.free_slots.len(), 1);
        assert_eq!(host.presented, Vec::<(u64, u64, bool)>::new());

        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        // Frame 1 was drained & presented before Frame 2 was dispatched; slot count stays 1 free + 1 in-flight.
        assert_eq!(host.presented, vec![(1, 1, false)]);
        assert_eq!(host.free_slots.len(), 1);

        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        // Suboptimal Frame 2 presented and triggered drain + reconfigure before Frame 3 acquired!
        assert_eq!(host.presented, vec![(1, 1, false), (2, 2, true)]);
        assert!(host.log.contains(&"reconfigure".to_string()));
        assert_eq!(host.free_slots.len(), 1);

        // 2) Timeout, Occluded, Outdated, Lost, Dimension Mismatch, 0x0, and Validation
        //    all conserve both Frame slots and drain GPU before surface mutation.
        host.log.clear();
        host.acquires.push_back(Some(SurfaceAcquire::Timeout));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::TimedOut
        );
        // Frame 3 was drained & presented, Frame 4's slot was returned -> both slots free!
        assert_eq!(host.presented.len(), 3);
        assert_eq!(host.free_slots.len(), 2);

        host.acquires.push_back(Some(SurfaceAcquire::Occluded));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Occluded
        );
        assert_eq!(host.free_slots.len(), 2);

        host.log.clear();
        host.acquires.push_back(Some(SurfaceAcquire::Outdated));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(host.free_slots.len(), 2);
        let d_pos = host
            .log
            .iter()
            .position(|s| s == "drain_gpu_discard")
            .unwrap();
        let r_pos = host.log.iter().position(|s| s == "reconfigure").unwrap();
        assert!(
            d_pos < r_pos,
            "must drain GPU before reconfigure on Outdated"
        );

        host.log.clear();
        host.acquires.push_back(Some(SurfaceAcquire::Lost));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(host.free_slots.len(), 2);
        let d_pos = host
            .log
            .iter()
            .position(|s| s == "drain_gpu_discard")
            .unwrap();
        let rec_pos = host
            .log
            .iter()
            .position(|s| s == "recreate_surface")
            .unwrap();
        assert!(
            d_pos < rec_pos,
            "must drain GPU before recreate_surface on Lost"
        );

        host.log.clear();
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(320, 180))));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(host.free_slots.len(), 2);
        assert!(host.log.contains(&"reconfigure".to_string()));

        host.acquires.push_back(Some(SurfaceAcquire::Validation));
        let err = drive_overlapped_redraw(
            &mut host,
            &mut session,
            &mut last_frame,
            &mut resumed,
            &mut |_| {},
            &mut extract_ok,
            Some(0.0),
        )
        .unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert_eq!(host.free_slots.len(), 2);

        // 0x0 surface size skips and returns the slot cleanly.
        host.size = (0, 0);
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Skipped
        );
        assert_eq!(host.free_slots.len(), 2);
        host.size = (640, 360);

        // Missing surface & unconfigured surface recover cleanly after draining GPU.
        host.has_surface = false;
        host.configured = false;
        host.log.clear();
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(640, 360))));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut extract_ok,
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        assert!(host.has_surface && host.configured);
        assert_eq!(host.free_slots.len(), 1);

        // 3) Extraction error, invalid Frame (prepare_or_return error), and in-flight worker error
        //    all return slots and drain pending GPU work cleanly.
        let err = drive_overlapped_redraw(
            &mut host,
            &mut session,
            &mut last_frame,
            &mut resumed,
            &mut |_| {},
            &mut |_ctx: &ExtractContext<'_>, _frame: &mut Frame| -> Result<u64, Error> {
                Err(Error::new("E-EXTRACT", "synthetic extract failure"))
            },
            Some(0.0),
        )
        .unwrap_err();
        assert_eq!(err.code, "E-EXTRACT");
        assert!(host.in_flight.is_none());
        assert_eq!(host.free_slots.len(), 2);

        let err = drive_overlapped_redraw(
            &mut host,
            &mut session,
            &mut last_frame,
            &mut resumed,
            &mut |_| {},
            &mut |_ctx: &ExtractContext<'_>, frame: &mut Frame| -> Result<u64, Error> {
                frame.elapsed_s = -1.0; // invalid Frame rejected by OwnedPreparedFrame::prepare_or_return
                Ok(0)
            },
            Some(0.0),
        )
        .unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert_eq!(host.free_slots.len(), 2);

        host.fail_drain_present = Some(Error::new("E-OVERLAY", "synthetic worker failure"));
        let err = drive_overlapped_redraw(
            &mut host,
            &mut session,
            &mut last_frame,
            &mut resumed,
            &mut |_| {},
            &mut extract_ok,
            Some(0.0),
        )
        .unwrap_err();
        assert_eq!(err.code, "E-OVERLAY");
        assert_eq!(host.free_slots.len(), 2);

        // 4) Pause (Time::paused = true) pins alpha == 1.0, and minimize/restore preserves
        //    `resumed_from_hidden` across skipped draws and delivers `time_dropped == true` once.
        session
            .sim_mut()
            .world
            .try_resource_mut::<scrim_core::Time>()
            .unwrap()
            .paused = true;
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(640, 360))));
        let mut saw_paused = false;
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut |ctx: &ExtractContext<'_>, _frame: &mut Frame| -> Result<u64, Error> {
                    assert!(ctx.paused());
                    assert_eq!(ctx.alpha(), 1.0);
                    saw_paused = true;
                    Ok(ctx.sim().tick())
                },
                Some(0.5 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        assert!(saw_paused);
        assert_eq!(host.free_slots.len(), 1);

        // Minimizing (0x0) drains pending GPU work, skips extract, and keeps resumed_from_hidden set.
        resumed = true;
        session
            .handle_event(PlatformEvent::Resized {
                width: 0,
                height: 0,
            })
            .unwrap();
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut |_ctx: &ExtractContext<'_>, _frame: &mut Frame| -> Result<u64, Error> {
                    panic!("extract must not run while minimized");
                },
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Skipped
        );
        assert!(resumed, "minimized draw must preserve resumed_from_hidden");
        assert!(host.in_flight.is_none());
        assert_eq!(host.free_slots.len(), 2);

        // Restoring non-zero size delivers `time_dropped == true` once and clears the flag.
        session
            .handle_event(PlatformEvent::Resized {
                width: 640,
                height: 360,
            })
            .unwrap();
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(640, 360))));
        let mut saw_drop = false;
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut |ctx: &ExtractContext<'_>, _frame: &mut Frame| -> Result<u64, Error> {
                    saw_drop = ctx.time_dropped();
                    Ok(ctx.sim().tick())
                },
                Some(0.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        assert!(saw_drop);
        assert!(!resumed);

        // Error during wait_pacing_budget aborts cleanly without extracting.
        host.fail_wait = Some(Error::new("E-WAIT", "synthetic pacing worker failure"));
        let err = drive_overlapped_redraw(
            &mut host,
            &mut session,
            &mut last_frame,
            &mut resumed,
            &mut |_| {},
            &mut |_ctx: &ExtractContext<'_>, _frame: &mut Frame| -> Result<u64, Error> {
                panic!("extract must not run if wait_pacing_budget errored");
            },
            Some(0.0),
        )
        .unwrap_err();
        assert_eq!(err.code, "E-WAIT");
    }

    #[test]
    fn overlapped_desktop_runner_composes_hooks_and_validates_config_fast() {
        use scrim_core::{App, Config};

        let mut app = App::new();
        app.tick_hz = 60;
        let cfg = PlatformConfig::default();

        // Invalid OverlapConfig fails fast with E-RENDER before creating an OS event loop.
        let bad_overlap = OverlapConfig {
            max_in_flight: 0,
            ..OverlapConfig::default()
        };
        let err = OverlappedDesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            bad_overlap,
            |ctx, _frame| Ok(ctx.sim().tick()),
        )
        .run()
        .unwrap_err();
        assert_eq!(err.code, "E-RENDER");

        // Verify builder composes capturing extractors, Send overlays, tick observers, and
        // metrics observers in any order without opening a window.
        let mut tick_log = Vec::<u64>::new();
        let mut metric_log = Vec::<OverlappedFrameMetrics>::new();
        let mut worker_ticks = Vec::<u64>::new();
        let r1 = OverlappedDesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            OverlapConfig::default(),
            |ctx, frame| {
                assert_eq!(frame.tick, ctx.sim().tick());
                Ok(ctx.sim().tick())
            },
        )
        .with_overlay(move |ctx| {
            worker_ticks.push(*ctx.payload);
            Ok(())
        })
        .with_tick_observer(move |sim| tick_log.push(sim.tick()))
        .with_metrics_observer(move |m| metric_log.push(m));

        let r2 = OverlappedDesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg,
            OverlapConfig::default(),
            |ctx, _frame| Ok(ctx.sim().tick()),
        )
        .with_metrics_observer(|_| {})
        .with_tick_observer(|_| {})
        .with_overlay(|_| Ok(()));

        drop((r1, r2));
    }

    #[test]
    fn should_reconfigure_on_resize_skips_noop_and_clamped_unchanged_events() {
        // Configured matching size is a no-op (must NOT drain GPU or discard in-flight frame).
        assert_eq!(
            should_reconfigure_on_resize((640, 360), true, (640, 360), 8192),
            None
        );
        // HiDPI sizes above MAX_SURFACE_DIMENSION that clamp to the same (4096, 2160) are no-ops.
        assert_eq!(
            should_reconfigure_on_resize((4096, 2160), true, (5120, 2160), 8192),
            None
        );
        // Repeated minimized (0, 0) while already unconfigured is a no-op.
        assert_eq!(
            should_reconfigure_on_resize((0, 0), false, (0, 720), 8192),
            None
        );
        // Unconfigured non-zero surface MUST reconfigure even if dimensions match.
        assert_eq!(
            should_reconfigure_on_resize((640, 360), false, (640, 360), 8192),
            Some((640, 360))
        );
        // Genuine size change and minimize transition MUST drain & reconfigure.
        assert_eq!(
            should_reconfigure_on_resize((640, 360), true, (800, 600), 8192),
            Some((800, 600))
        );
        assert_eq!(
            should_reconfigure_on_resize((640, 360), true, (0, 0), 8192),
            Some((0, 0))
        );
    }

    #[test]
    fn overlapped_redraw_prep_ms_includes_sim_step_and_wait_handles_suboptimal_reconfigure() {
        use scrim_core::{App, Config};

        let mut app = App::new();
        app.tick_hz = 60;
        let cfg = PlatformConfig::default();
        let mut session = LiveSession::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            &cfg,
        )
        .unwrap();
        let mut host = FakeOverlappedHost::new(640, 360);
        let mut last_frame = Instant::now();
        let mut resumed = false;

        // Dispatch a Suboptimal frame with a 6ms on_tick sim cost and assert prep_ms captures it!
        host.acquires
            .push_back(Some(SurfaceAcquire::Suboptimal(FakeTex(640, 360))));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {
                    std::thread::sleep(Duration::from_millis(6));
                },
                &mut |ctx, _frame| Ok(ctx.sim().tick()),
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        assert!(
            host.dispatched_prep_ms[0] >= 4.5,
            "prep_ms must include step_frame_observing/on_tick work, got {} ms",
            host.dispatched_prep_ms[0]
        );

        // Next redraw completes the Suboptimal frame inside wait_pacing_budget before acquiring!
        host.log.clear();
        host.complete_during_wait = true;
        host.acquires
            .push_back(Some(SurfaceAcquire::Success(FakeTex(640, 360))));
        assert_eq!(
            drive_overlapped_redraw(
                &mut host,
                &mut session,
                &mut last_frame,
                &mut resumed,
                &mut |_| {},
                &mut |ctx, _frame| Ok(ctx.sim().tick()),
                Some(1.0 / 60.0),
            )
            .unwrap(),
            PresentOutcome::Presented
        );
        let wait_rec = host
            .log
            .iter()
            .position(|s| s == "wait_reconfigure")
            .expect("Suboptimal frame completing in wait_pacing_budget must reconfigure");
        let acq = host
            .log
            .iter()
            .position(|s| s == "acquire")
            .expect("next frame acquire must follow");
        assert!(wait_rec < acq);
        assert_eq!(host.presented, vec![(1, 1, true)]);
        assert_eq!(host.free_slots.len(), 1);
    }

    #[test]
    fn desktop_and_overlapped_runners_compose_with_renderer_init() {
        use scrim_core::{App, Config};

        let mut app = App::new();
        app.tick_hz = 60;
        let cfg = PlatformConfig::default();

        // DesktopRunner::new and DesktopRunner::with_context compose with_renderer_init
        // in any order alongside overlay and tick_observer without changing type params.
        let d1 = DesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            |_sim| Ok(Frame::default()),
        )
        .with_renderer_init(|_renderer, sim| {
            assert_eq!(sim.tick(), 0);
            Ok(())
        })
        .with_overlay(|_| Ok(()))
        .with_tick_observer(|_| {});

        let d2 = DesktopRunner::with_context(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            |_ctx| Ok(Frame::default()),
        )
        .with_tick_observer(|_| {})
        .with_overlay(|_| Ok(()))
        .with_renderer_init(|_, _| Ok(()))
        // Replacing a prior renderer_init hook compiles and overwrites cleanly.
        .with_renderer_init(|_, _| Ok(()));

        // OverlappedDesktopRunner composes with_renderer_init in any order too.
        let o1 = OverlappedDesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg.clone(),
            OverlapConfig::default(),
            |ctx, _frame| Ok(ctx.sim().tick()),
        )
        .with_renderer_init(|_renderer, sim| {
            assert_eq!(sim.tick(), 0);
            Ok(())
        })
        .with_overlay(|_| Ok(()))
        .with_tick_observer(|_| {})
        .with_metrics_observer(|_| {});

        let o2 = OverlappedDesktopRunner::new(
            app.build(&Config::default()).unwrap(),
            Bindings::default(),
            cfg,
            OverlapConfig::default(),
            |ctx, _frame| Ok(ctx.sim().tick()),
        )
        .with_metrics_observer(|_| {})
        .with_tick_observer(|_| {})
        .with_overlay(|_| Ok(()))
        .with_renderer_init(|_, _| Ok(()));

        drop((d1, d2, o1, o2));
    }

    #[test]
    fn renderer_init_warms_surface_shaders_before_frame_zero_and_preserves_sim_hash() {
        use crate::pipeline::OffscreenTarget;
        use scrim_core::glam::Vec3;
        use scrim_core::{App, Config};
        use scrim_render::{
            Instance, Material, Primitive, SurfaceShaderData, parse_surface_diagnostic_spans,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends =
            wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(instance_desc);
        let try_req = |fallback: bool| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: fallback,
                apply_limit_buckets: false,
            }))
        };
        let adapter = if cfg!(target_os = "macos") {
            try_req(false).or_else(|_| try_req(true))
        } else {
            try_req(true).or_else(|_| try_req(false))
        }
        .expect("headless GPU or Lavapipe adapter");
        let limits = crate::required_limits(&adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("scrim-platform-renderer-init-test-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("device");
        let summary = AdapterSummary::from(device.adapter_info());
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let (w, h) = (64u32, 64u32);
        let render_cfg = RenderConfig {
            width: w,
            height: h,
            shadow_size: 128,
            backend: BackendPref::Auto,
        };

        let mut app = App::new();
        app.tick_hz = 60;
        let sim = app.build(&Config::default()).unwrap();
        let hash_before = sim.hash();
        assert_eq!(sim.tick(), 0);

        let shader = SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.2, 0.75, 0.35);
    out.alpha = in.params[0].x;
    return out;
}
"#,
        )
        .unwrap();

        let mut warm_frame = Frame::default();
        warm_frame.camera.eye = Vec3::new(0.0, 2.0, 4.0);
        warm_frame.camera.target = Vec3::ZERO;
        warm_frame.post_fx.hdr_pipeline = true;
        warm_frame.planar_reflection = Some(scrim_render::PlanarReflectionConfig::new(-0.8));
        warm_frame.surface_shaders.insert(1, shader);
        let mut mirror_floor = Material::matte(0.5, 0.5, 0.5, 0.25);
        mirror_floor.reflection_strength = 0.6;
        warm_frame.instances.push(Instance::new(
            10,
            "mirror_floor",
            Primitive::plane(6.0, 6.0),
            Vec3::new(0.0, -0.8, 0.0),
            mirror_floor,
        ));
        warm_frame.instances.push(Instance::new(
            1,
            "warm_opaque",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(-0.8, 0.0, 0.0),
            Material::matte(0.5, 0.5, 0.5, 0.4)
                .with_surface_shader(1, [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]),
        ));
        let mut blend_mat = Material::matte(0.5, 0.5, 0.5, 0.4)
            .with_surface_shader(1, [[0.5, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        blend_mat.albedo[3] = 0.5;
        warm_frame.instances.push(
            Instance::new(
                2,
                "warm_blend",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(0.8, 0.0, 0.0),
                blend_mat,
            )
            .with_cast_shadow(false),
        );

        // 1. Direct desktop path: run_renderer_init warms built-in HDR/planar passes + custom
        //    shaders once, preserves Sim::hash & tick 0, leaves last-frame stats/timings None,
        //    and frame 0 executes with 0 built-in pass setup and 0 shader misses.
        let mut renderer = Renderer::from_device(
            device.clone(),
            queue.clone(),
            summary.clone(),
            format,
            render_cfg,
        )
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_hook = calls.clone();
        let warm_for_hook = warm_frame.clone();
        let mut hook: Option<RendererInitFn> = Some(Box::new(move |r, s| {
            calls_hook.fetch_add(1, Ordering::Relaxed);
            assert_eq!(s.tick(), 0);
            r.set_timing_enabled(true);
            assert!(!r.depth_priming_enabled());
            r.set_depth_priming_enabled(true);
            assert!(r.depth_priming_enabled());
            let pass_stats = r.warm_passes(&warm_for_hook)?;
            assert_eq!(pass_stats.counts.depth_prime_pipelines_built, 2);
            assert_eq!(pass_stats.target_size, [w, h]);
            assert_eq!(pass_stats.counts.hdr_pipelines_built, 1);
            assert_eq!(pass_stats.counts.hdr_targets_resized, 1);
            assert_eq!(pass_stats.counts.planar_reflection_pipelines_built, 1);
            assert_eq!(pass_stats.counts.planar_reflection_targets_resized, 1);
            assert_eq!(pass_stats.counts.shadow_bind_group_rebuilds, 1);
            let stats = r.warm_surface_shaders(&warm_for_hook)?;
            assert_eq!(stats.compiled_modules, 1);
            assert_eq!(stats.compiled_pipelines, 4);
            Ok(())
        }));
        run_renderer_init(&mut hook, &mut renderer, &sim).unwrap();
        // One-shot consumption: a second call is a no-op.
        run_renderer_init(&mut hook, &mut renderer, &sim).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(hook.is_none());
        assert_eq!(sim.tick(), 0);
        assert_eq!(sim.hash(), hash_before);
        assert!(renderer.last_render_stats().is_none());
        assert!(renderer.last_frame_timing().is_none());

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("renderer-init-frame0"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.render_to_view(&warm_frame, &view, w, h).unwrap();
        let st = renderer.last_render_stats().unwrap();
        assert!(st.pass_setup.is_empty(), "{:?}", st.pass_setup);
        assert_eq!(st.reflection_passes, 1);
        assert!(st.depth_prime_draws > 0 && st.reflection_prime_draws > 0);
        assert_eq!(st.surface_shader_module_misses, 0);
        assert_eq!(st.surface_shader_pipeline_misses, 0);
        let timing = renderer.last_frame_timing().unwrap();
        assert_eq!(timing.frame_seq, 1);
        assert_eq!(timing.cpu.pass_setup_ms, 0.0);
        assert_eq!(timing.cpu.surface_shader_compile_ms, 0.0);

        // 2. Overlapped path: warm before OverlappedRenderPipeline::new handoff, then submit frame 0.
        let mut overlap_renderer = Renderer::from_device(
            device.clone(),
            queue.clone(),
            summary.clone(),
            format,
            render_cfg,
        )
        .unwrap();
        let warm_for_overlap = warm_frame.clone();
        let mut overlap_hook: Option<RendererInitFn> = Some(Box::new(move |r, s| {
            assert_eq!(s.tick(), 0);
            assert!(!r.depth_priming_enabled());
            let pass_stats = r.warm_passes(&warm_for_overlap)?;
            assert_eq!(pass_stats.counts.depth_prime_pipelines_built, 0);
            assert!(!pass_stats.is_noop());
            let stats = r.warm_surface_shaders(&warm_for_overlap)?;
            assert_eq!(stats.compiled_modules, 1);
            assert_eq!(stats.compiled_pipelines, 4);
            Ok(())
        }));
        run_renderer_init(&mut overlap_hook, &mut overlap_renderer, &sim).unwrap();
        // Verify subsequent warm is a 0-work no-op before worker ownership transfer.
        assert!(overlap_renderer.warm_passes(&warm_frame).unwrap().is_noop());
        let rewarm = overlap_renderer.warm_surface_shaders(&warm_frame).unwrap();
        assert_eq!(rewarm.compiled_modules, 0);
        assert_eq!(rewarm.compiled_pipelines, 0);

        let mut pipe = OverlappedRenderPipeline::<OffscreenTarget, u64>::new(
            overlap_renderer,
            OverlapConfig::default(),
            |_| Ok(()),
        )
        .unwrap();
        let target = OffscreenTarget {
            texture: tex,
            format,
            width: w,
            height: h,
        };
        let prepared = OwnedPreparedFrame::prepare(warm_frame).unwrap();
        pipe.dispatch(prepared, 0, target, Instant::now(), 0.0, 0.0)
            .unwrap();
        let mut presented = 0usize;
        pipe.drain_in_flight(|_target, _metrics| presented += 1)
            .unwrap();
        assert_eq!(presented, 1);
        assert_eq!(sim.hash(), hash_before);

        // 3. Error propagation: broken WGSL in renderer_init fails cleanly with diagnostic spans.
        let mut err_renderer =
            Renderer::from_device(device, queue, summary, format, render_cfg).unwrap();
        let mut bad_frame = Frame::default();
        bad_frame.surface_shaders.insert(
            1,
            SurfaceShaderData::new(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return broken_sym; }",
            )
            .unwrap(),
        );
        bad_frame.instances.push(Instance::new(
            1,
            "bad",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(1, [[0.0; 4]; 4]),
        ));
        let mut bad_hook: Option<RendererInitFn> = Some(Box::new(move |r, _| {
            r.warm_surface_shaders(&bad_frame).map(|_| ())
        }));
        let err = run_renderer_init(&mut bad_hook, &mut err_renderer, &sim).unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(!parse_surface_diagnostic_spans(&err.message).is_empty());
        assert_eq!(sim.tick(), 0);
        assert_eq!(sim.hash(), hash_before);
    }

    #[test]
    fn desktop_and_overlapped_runners_compose_and_validate_scene_scale() {
        use {
            Bindings as Bi, DesktopRunner as Dr, OverlapConfig as Oc,
            OverlappedDesktopRunner as Odr, PlatformEvent as Pe,
            scrim_core::{App, Config, Sink},
        };
        let (mut app, cfg) = (App::new(), PlatformConfig::default());
        app.tick_hz = 60;
        let sim = || app.build(&Config::default()).unwrap();
        let d = || Dr::new(sim(), Bi::default(), cfg.clone(), |_| Ok(Frame::default()));
        let o = || {
            Odr::new(sim(), Bi::default(), cfg.clone(), Oc::default(), |c, _| {
                Ok(c.sim().tick())
            })
        };
        let dc = Dr::with_context(sim(), Bi::default(), cfg.clone(), |_| Ok(Frame::default()));
        drop((
            d().with_scene_scale(640.0 / 1440.0)
                .with_overlay(|_| Ok(()))
                .with_tick_observer(|_| {})
                .with_renderer_init(|_, _| Ok(())),
            dc.with_renderer_init(|_, _| Ok(()))
                .with_overlay(|_| Ok(()))
                .with_scene_scale(0.5)
                .with_tick_observer(|_| {}),
            o().with_scene_scale(640.0 / 1440.0)
                .with_overlay(|_| Ok(()))
                .with_tick_observer(|_| {})
                .with_metrics_observer(|_| {})
                .with_renderer_init(|_, _| Ok(())),
            o().with_metrics_observer(|_| {})
                .with_scene_scale(0.75)
                .with_overlay(|_| Ok(())),
        ));
        for bad in [
            0.0,
            -0.0,
            -0.5,
            1.0001,
            2.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert_eq!(d().with_scene_scale(bad).run().unwrap_err().code, "E-USAGE");
            assert_eq!(o().with_scene_scale(bad).run().unwrap_err().code, "E-USAGE");
        }
        let mut ca = App::new();
        ca.tick_hz = 60;
        ca.action("aim_x", "X").action("aim_y", "Y");
        let b = Bi::parse("[action.aim_x]\nmouse=\"x\"\n[action.aim_y]\nmouse=\"y\"").unwrap();
        let mut s = LiveSession::new(ca.build(&Config::default()).unwrap(), b, &cfg).unwrap();
        let rz = Pe::Resized {
            width: 5120,
            height: 2880,
        };
        let mv = Pe::MouseMove {
            pos: (2560.0, 1440.0),
            delta: (0.0, 0.0),
        };
        s.handle_event(rz).unwrap();
        s.handle_event(mv).unwrap();
        assert!(
            s.surface_size() == (5120, 2880)
                && (s.sim().level("aim_x") - 0.5).abs() < 1e-6
                && (s.sim().level("aim_y") - 0.5).abs() < 1e-6
        );
    }

    #[test]
    fn desktop_scene_scale_renders_sharp_hud_warms_at_scene_size_and_preserves_alpha_across_formats()
     {
        use {
            scrim_core::{App, Config, glam::Vec3},
            scrim_render::{Instance as I, Material as M, Primitive as P},
            wgpu::TextureFormat as F,
        };
        let (dev, q, sum) = request_headless_test_device();
        let rc = |width, height| RenderConfig {
            width,
            height,
            shadow_size: 128,
            backend: BackendPref::Auto,
        };
        let mk_r = |fmt, w, h| {
            Renderer::from_device(dev.clone(), q.clone(), sum.clone(), fmt, rc(w, h)).unwrap()
        };
        let mk_t = |fmt, w, h| crate::scene_scale::tests::mk_tex(&dev, fmt, w, h);
        let rb = |t: &wgpu::Texture, w, h| readback_rgba8(&dev, &q, t, w, h);
        let canon = |p: &[u8], f| {
            if matches!(f, F::Bgra8UnormSrgb | F::Bgra8Unorm) {
                [p[2], p[1], p[0], p[3]]
            } else {
                [p[0], p[1], p[2], p[3]]
            }
        };
        let premul = |px: &[u8], fmt: F| {
            assert_eq!(canon(&px[0..4], fmt), [0, 0, 0, 0]);
            let (mut op, mut tr, sr) = (0usize, 0usize, fmt.has_srgb_suffix());
            let lin = |x: u8| {
                let s = f64::from(x) / 255.0;
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    scrim_math::dmath::powf(((s + 0.055) / 1.055) as f32, 2.4) as f64
                }
            };
            for p in px.as_chunks::<4>().0 {
                let [r, g, b, a] = canon(p, fmt);
                let ok = if sr {
                    [r, g, b]
                        .iter()
                        .all(|&c| lin(c) <= f64::from(a) / 255.0 + 0.01)
                } else {
                    [r, g, b].iter().all(|&c| c <= a.saturating_add(1))
                };
                assert!(ok, "premul {fmt:?}: [{r},{g},{b},{a}]");
                op += usize::from(a == 255);
                tr += usize::from(a > 0 && a < 255);
            }
            assert!(op > 500 && tr > 100);
        };
        let scene = |hdr, tbg| {
            let mut f = Frame::default();
            (f.camera.eye, f.camera.target) = (Vec3::new(0.0, 0.8, 3.6), Vec3::new(0.0, 0.4, 0.0));
            (f.post_fx.hdr_pipeline, f.environment.transparent_background) = (hdr, tbg);
            let m = M::matte(0.95, 0.25, 0.15, 0.35);
            f.instances.push(I::new(
                1,
                "p",
                P::cube(1.1, 1.8, 0.6),
                Vec3::new(-0.35, 0.5, 0.0),
                m,
            ));
            if tbg {
                let mut g = M::matte(0.2, 0.8, 0.9, 0.25);
                g.albedo[3] = 0.5;
                let i = I::new(2, "g", P::cube(0.9, 1.2, 0.2), Vec3::new(0.6, 0.5, 0.5), g);
                f.instances.push(i.with_cast_shadow(false));
            }
            f
        };
        let mut app = App::new();
        app.tick_hz = 60;
        let sim = app.build(&Config::default()).unwrap();
        let (sim_hash, hdr, tbg) = (sim.hash().unwrap(), scene(true, false), scene(false, true));
        let hdr_ir_hash = hdr.ir_hash().unwrap();
        let (sw, sh, scale, cw, ch) = (160u32, 90u32, 0.5_f32, 80u32, 45u32);
        let (cx, cy) = (sw / 2, sh / 2);
        assert_eq!(resolve_scene_size(sw, sh, scale), (cw, ch));
        type Ov<'a> = dyn FnMut(&OverlayContext<'_>) -> Result<(), Error> + 'a;
        let ro = |r: &mut _, b: &mut _, s, f: &_, v: &wgpu::TextureView, w, h, ov: &mut Ov<'_>| {
            render_target_with_overlay(
                r,
                b,
                s,
                &dev,
                &q,
                f,
                &sim,
                v,
                v.texture().format(),
                w,
                h,
                &mut |c| ov(c),
            )
        };
        let rn =
            |r: &mut _, b: &mut _, s, f: &_, v: &_, w, h| ro(r, b, s, f, v, w, h, &mut |_| Ok(()));
        for fmt in [
            F::Bgra8UnormSrgb,
            F::Rgba8UnormSrgb,
            F::Bgra8Unorm,
            F::Rgba8Unorm,
        ] {
            let (mut nr, (dt, dv), mut bl) =
                (mk_r(fmt, sw, sh), mk_t(fmt, sw, sh), SceneBlitter::new());
            nr.render_to_view(&hdr, &dv, sw, sh).unwrap();
            let dir_px = rb(&dt, sw, sh);
            for s in [1.0_f32, 0.9999_f32] {
                let ((t, v), mut seen) = (mk_t(fmt, sw, sh), (0, 0));
                ro(&mut nr, &mut bl, s, &hdr, &v, sw, sh, &mut |c| {
                    seen = (c.width, c.height);
                    Ok(())
                })
                .unwrap();
                assert!(
                    seen == (sw, sh)
                        && bl.target_size().is_none()
                        && !bl.has_shared_objects()
                        && rb(&t, sw, sh) == dir_px
                );
            }
            let (mut sr, warm_hdr) = (mk_r(fmt, cw, ch), hdr.clone());
            let mut hook: Option<RendererInitFn> = Some(Box::new(move |r, s| {
                assert_eq!(s.tick(), 0);
                r.set_timing_enabled(true);
                let ps = r.warm_passes(&warm_hdr)?;
                assert!(ps.target_size == [cw, ch] && !ps.is_noop());
                Ok(())
            }));
            run_renderer_init(&mut hook, &mut sr, &sim).unwrap();
            let ((bt, bv), mut fresh) = (mk_t(fmt, sw, sh), SceneBlitter::new());
            let wf = if fmt == F::Rgba8UnormSrgb {
                F::Bgra8UnormSrgb
            } else {
                F::Rgba8UnormSrgb
            };
            let mut np = |_: &OverlayContext<'_>| Ok(());
            let err = render_target_with_overlay(
                &mut sr, &mut fresh, scale, &dev, &q, &hdr, &sim, &bv, wf, sw, sh, &mut np,
            )
            .unwrap_err();
            assert!(
                err.code == "E-RENDER"
                    && fresh.target_size().is_none()
                    && !fresh.has_shared_objects()
            );
            ro(&mut sr, &mut bl, scale, &hdr, &bv, sw, sh, &mut |c| {
                assert_eq!((c.width, c.height), (sw, sh));
                Ok(())
            })
            .unwrap();
            assert_eq!(bl.target_size(), Some((cw, ch)));
            assert!(sr.last_render_stats().unwrap().pass_setup.is_empty());
            assert_eq!(sr.last_frame_timing().unwrap().cpu.pass_setup_ms, 0.0);
            let base_px = rb(&bt, sw, sh);
            assert_ne!(base_px, dir_px);
            let (ht, hv) = mk_t(fmt, sw, sh);
            ro(&mut sr, &mut bl, scale, &hdr, &hv, sw, sh, &mut |c| {
                blit_straight_rgba8_rect(c, (cx, cy, cx + 1, cy + 1), [255, 64, 0, 255]);
                Ok(())
            })
            .unwrap();
            let hud_px = rb(&ht, sw, sh);
            let [r, g, b, a] = canon(&hud_px[((cy * sw + cx) * 4) as usize..][..4], fmt);
            assert!(
                r > 240 && (40..90).contains(&g) && b < 15 && a == 255,
                "{fmt:?}"
            );
            for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
                let o = ((ny * sw + nx) * 4) as usize;
                assert_eq!(&hud_px[o..o + 4], &base_px[o..o + 4]);
            }
            if sr.msaa_4x_supported(true) {
                let (mut m, (mt, mv)) = (hdr.clone(), mk_t(fmt, sw, sh));
                m.post_fx.msaa_samples = 4;
                rn(&mut sr, &mut bl, scale, &m, &mv, sw, sh).unwrap();
                assert!(rb(&mt, sw, sh).iter().any(|&v| v > 0));
            }
            let ((tt, tv), (ot, ov), (_pt, pv), (_nt, nv)) = (
                mk_t(fmt, sw, sh),
                mk_t(fmt, 161, 91),
                mk_t(fmt, 1000, 100),
                mk_t(fmt, sw, sh),
            );
            rn(&mut sr, &mut bl, scale, &tbg, &tv, sw, sh).unwrap();
            premul(&rb(&tt, sw, sh), fmt);
            rn(&mut sr, &mut bl, scale, &hdr, &ov, 161, 91).unwrap();
            assert!(bl.target_size() == Some((81, 46)) && rb(&ot, 161, 91).iter().any(|&v| v > 0));
            rn(&mut sr, &mut bl, 0.999, &hdr, &pv, 1000, 100).unwrap();
            assert_eq!(bl.target_size(), Some((999, 100)));
            let e = rn(&mut sr, &mut bl, 0.999, &hdr, &pv, 0, 0).unwrap_err();
            assert!(e.code == "E-RENDER" && bl.target_size().is_none());
            rn(&mut sr, &mut bl, 0.999, &hdr, &pv, 1000, 100).unwrap();
            assert_eq!(bl.target_size(), Some((999, 100)));
            rn(&mut sr, &mut bl, 0.999, &hdr, &nv, sw, sh).unwrap();
            assert_eq!(bl.target_size(), None);
        }
        assert!(sim.hash().unwrap() == sim_hash && hdr.ir_hash().unwrap() == hdr_ir_hash);
    }

    #[test]
    fn pointer_capture_builders_compose_and_preserve_policy() {
        use scrim_core::{App, Bindings, Config};
        use std::{cell::Cell, rc::Rc};
        let sim = || {
            let mut app = App::new();
            app.tick_hz = 60;
            app.build(&Config::default()).unwrap()
        };
        let bi = || Bindings::parse("").unwrap();
        let (cfg, ov, called) = (
            PlatformConfig::default(),
            OverlapConfig::default(),
            Rc::new(Cell::new(0u32)),
        );
        let cap = |bit: u32, m: PointerCaptureMode| {
            let c = called.clone();
            PointerCapture::new(move |_| {
                c.set(c.get() | bit);
                m
            })
            .with_status_observer(|_| {})
        };
        use PointerCaptureMode::{Absolute as A, Relative as R};
        let mut d1 = DesktopRunner::new(sim(), bi(), cfg.clone(), |_| Ok(Frame::default()))
            .with_pointer_capture(cap(1, R))
            .with_overlay(|_| Ok(()))
            .with_tick_observer(|_| {})
            .with_renderer_init(|_, _| Ok(()))
            .with_scene_scale(0.75);
        let mut d2 =
            DesktopRunner::with_context(sim(), bi(), cfg.clone(), |_| Ok(Frame::default()))
                .with_scene_scale(0.5)
                .with_tick_observer(|_| {})
                .with_overlay(|_| Ok(()))
                .with_renderer_init(|_, _| Ok(()))
                .with_pointer_capture(cap(2, A));
        let mut o1 = OverlappedDesktopRunner::new(sim(), bi(), cfg.clone(), ov, |_, _| Ok(()))
            .with_pointer_capture(cap(4, R))
            .with_overlay(|_| Ok(()))
            .with_tick_observer(|_| {})
            .with_metrics_observer(|_| {})
            .with_renderer_init(|_, _| Ok(()))
            .with_scene_scale(0.75);
        let mut o2 = OverlappedDesktopRunner::new(sim(), bi(), cfg, ov, |_, _| Ok(()))
            .with_scene_scale(0.5)
            .with_renderer_init(|_, _| Ok(()))
            .with_metrics_observer(|_| {})
            .with_tick_observer(|_| {})
            .with_overlay(|_| Ok(()))
            .with_pointer_capture(cap(8, A));
        let p = sim();
        let got = [
            d1.pointer_capture.as_mut().unwrap().eval_policy(&p),
            d2.pointer_capture.as_mut().unwrap().eval_policy(&p),
            o1.pointer_capture.as_mut().unwrap().eval_policy(&p),
            o2.pointer_capture.as_mut().unwrap().eval_policy(&p),
        ];
        assert!(got == [R, A, R, A] && called.get() == 0b1111);
        assert!(
            d1.scene_scale == 0.75
                && d2.scene_scale == 0.5
                && o1.scene_scale == 0.75
                && o2.scene_scale == 0.5
        );
    }

    #[test]
    fn pointer_capture_resume_and_swapchain_occlusion_helpers() {
        use {
            crate::pointer_capture::test_rig,
            PlatformEvent as PE,
            PointerCaptureMode::Relative as Rel,
            PointerGrabMode as PG,
            scrim_core::Sink,
            winit::window::CursorGrabMode::{Locked as Lk, None as No},
        };
        let mk = || {
            let (s, _, log, h, p) = test_rig(Rel, Ok(()), Ok(()));
            (s, log, h, p)
        };
        let (mut s, log, h, mut p) = mk();
        init_pointer_on_resume(&mut p, &mut s, false, false, &h).unwrap();
        let st = log.borrow().last().unwrap().clone();
        assert!(
            !s.focused()
                && st.requested == Rel
                && st.active_grab == PG::None
                && st.cursor_visible
                && !st.relative_active
                && st.error.is_none()
        );
        h.is(&[], &[]);
        if let Some(ev) = p.on_cursor_moved(200.0, 120.0) {
            s.handle_event(ev).unwrap();
        }
        assert!(p.on_device_mouse_motion(40.0, 0.0).is_none());
        s.handle_event(PE::Key {
            key: PlatformKey::Space,
            down: true,
        })
        .unwrap();
        s.handle_event(PE::MouseButton {
            button: PlatformMouseButton::Left,
            down: true,
        })
        .unwrap();
        assert!(
            s.sim().level("cursor_x") == 0.0
                && s.sim().action("look_x") == 0.0
                && s.sim().level("fire") == 0.0
        );
        s.handle_event(PE::Focused(true)).unwrap();
        p.on_focus_changed(true, &h, s.sim());
        assert!(s.focused());
        h.is(&[Lk], &[false]);
        let ev = p.on_device_mouse_motion(25.0, 0.0).unwrap();
        s.handle_event(ev).unwrap();
        assert!(s.sim().action("look_x") == 25.0 && s.sim().level("cursor_x") == 0.0);
        let (mut ps, _, ph, _) = mk();
        let mut plain = PointerInputController::new(None);
        init_pointer_on_resume(&mut plain, &mut ps, false, false, &ph).unwrap();
        assert!(ps.focused() && plain.on_cursor_moved(10.0, 20.0).is_some());
        let (mut os, olog, oh, mut op) = mk();
        os.handle_event(PE::Occluded(true)).unwrap();
        init_pointer_on_resume(&mut op, &mut os, true, false, &oh).unwrap();
        oh.is(&[], &[]);
        assert!(olog.borrow().last().unwrap().cursor_visible);
        os.handle_event(PE::Occluded(false)).unwrap();
        op.on_occluded_changed(false, &oh, os.sim());
        oh.is(&[Lk], &[false]);
        let (mut fs, _, fh, mut fp) = mk();
        fs.handle_event(PE::Focused(false)).unwrap();
        fp.set_focused_without_host(false);
        init_pointer_on_resume(&mut fp, &mut fs, true, false, &fh).unwrap();
        assert!(fs.focused());
        fh.is(&[Lk], &[false]);
        fs.handle_event(fp.on_device_mouse_motion(11.0, 0.0).unwrap())
            .unwrap();
        assert_eq!(fs.sim().action("look_x"), 11.0);
        for (win_occ, resize) in [(false, false), (false, true), (true, false), (true, true)] {
            let (mut s, plog, h, mut p) = mk();
            init_pointer_on_resume(&mut p, &mut s, true, false, &h).unwrap();
            h.is(&[Lk], &[false]);
            on_swapchain_occluded(&mut p, &mut s, &h).unwrap();
            assert!(s.occluded() && p.is_swapchain_occluded());
            h.is(&[No], &[true]);
            if win_occ {
                s.handle_event(PE::Occluded(true)).unwrap();
                p.on_occluded_changed(true, &h, s.sim());
            }
            let r = if resize {
                s.handle_event(PE::Resized {
                    width: 800,
                    height: 600,
                })
                .unwrap();
                handle_resize_pointer(&mut p, &mut s, win_occ, false, false, &h).unwrap()
            } else {
                s.handle_event(PE::Focused(true)).unwrap();
                let r = maybe_clear_swapchain_occlusion(&p, win_occ, &mut s).unwrap();
                p.on_focus_changed(true, &h, s.sim());
                r
            };
            let st = plog.borrow().last().unwrap().clone();
            assert!(
                r == !win_occ
                    && s.occluded() == win_occ
                    && st.active_grab == PG::None
                    && st.cursor_visible
            );
            h.is(&[], &[]);
            if !win_occ {
                p.on_frame_presented(&h, s.sim());
                h.is(&[Lk], &[false]);
                assert!(!p.is_swapchain_occluded());
            }
        }
        let (mut ms, _, mh, mut mp) = mk();
        init_pointer_on_resume(&mut mp, &mut ms, true, false, &mh).unwrap();
        on_swapchain_occluded(&mut mp, &mut ms, &mh).unwrap();
        mh.is(&[Lk, No], &[false, true]);
        ms.handle_event(PE::Resized {
            width: 0,
            height: 0,
        })
        .unwrap();
        assert!(!handle_resize_pointer(&mut mp, &mut ms, false, true, false, &mh).unwrap());
        assert!(ms.occluded() && mp.is_swapchain_occluded());
        mh.is(&[], &[]);
    }
}
