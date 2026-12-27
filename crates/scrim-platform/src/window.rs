//! Opt-in `winit` + `wgpu` desktop window runner built on top of [`LiveSession`]
//! and `scrim-render`'s `Renderer::from_device` / `Renderer::render_to_view` seam.
//!
//! Operates completely under `#![forbid(unsafe_code)]` via safe
//! `wgpu::Instance::create_surface(Arc<Window>)`.

use crate::session::{
    LiveSession, MAX_SURFACE_DIMENSION, MIN_SHADOW_SIZE, PlatformConfig, PlatformEvent,
    PlatformKey, PlatformMouseButton,
};
use scrim_core::{Bindings, Error, InputRecord, Sim};
use scrim_render::{
    AdapterSummary, BackendPref, Frame, MAX_DIMENSION, MIN_SHADOW_SIZE as RENDER_MIN_SHADOW_SIZE,
    RenderConfig, Renderer, render_err,
};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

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

/// Device limits matching `scrim-render`'s downlevel requirements without
/// raising WebGPU baseline caps.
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
    // renderer -> surface -> queue -> device -> adapter -> instance -> window.
    renderer: Renderer,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: wgpu::SurfaceConfiguration,
    configured: bool,
    prefer_vsync: bool,
    queue: wgpu::Queue,
    device: wgpu::Device,
    adapter: wgpu::Adapter,
    instance: wgpu::Instance,
    window: Arc<Window>,
}

impl GpuState {
    fn new(event_loop: &ActiveEventLoop, cfg: &PlatformConfig) -> Result<Self, Error> {
        let attrs = Window::default_attributes()
            .with_title(cfg.title.clone())
            .with_inner_size(LogicalSize::new(
                f64::from(cfg.initial_size.0),
                f64::from(cfg.initial_size.1),
            ));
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
        let shadow_size = cfg.shadow_size.min(max_tex);
        let render_cfg = RenderConfig {
            width: render_w.max(1),
            height: render_h.max(1),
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
            renderer,
            surface: Some(surface),
            surface_cfg,
            configured,
            prefer_vsync: cfg.present_vsync,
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

    fn render_and_present(
        &mut self,
        frame: &Frame,
        tex: wgpu::SurfaceTexture,
        w: u32,
        h: u32,
        reconfigure_after: bool,
    ) -> Result<PresentOutcome, Error> {
        if tex.texture.width() != w || tex.texture.height() != h {
            drop(tex);
            self.reconfigure();
            return Ok(PresentOutcome::Skipped);
        }
        let view = tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.renderer.render_to_view(frame, &view, w, h)?;
        self.window.pre_present_notify();
        self.queue.present(tex);
        if reconfigure_after {
            self.reconfigure();
        }
        Ok(PresentOutcome::Presented)
    }

    fn present_frame(&mut self, frame: &Frame) -> Result<PresentOutcome, Error> {
        let w = self.surface_cfg.width;
        let h = self.surface_cfg.height;
        if w == 0 || h == 0 {
            return Ok(PresentOutcome::Skipped);
        }
        if self.surface.is_none() {
            self.recreate_surface()?;
        }
        if !self.configured {
            self.reconfigure();
        }
        let Some(surface) = &self.surface else {
            return Ok(PresentOutcome::Skipped);
        };
        match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => {
                self.render_and_present(frame, tex, w, h, false)
            }
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => {
                // Present valid suboptimal frames (e.g. Wayland fractional scaling)
                // before reconfiguring so the window never freezes blank.
                self.render_and_present(frame, tex, w, h, true)
            }
            wgpu::CurrentSurfaceTexture::Timeout => Ok(PresentOutcome::TimedOut),
            wgpu::CurrentSurfaceTexture::Occluded => Ok(PresentOutcome::Occluded),
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.reconfigure();
                Ok(PresentOutcome::Skipped)
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface()?;
                Ok(PresentOutcome::Skipped)
            }
            wgpu::CurrentSurfaceTexture::Validation => Err(render_err(
                "wgpu surface acquisition failed with a validation error",
            )),
        }
    }
}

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

struct DesktopApp<F> {
    cfg: PlatformConfig,
    session: LiveSession,
    extract: F,
    gpu: Option<GpuState>,
    last_frame: Instant,
    last_cursor: Option<(f64, f64)>,
    retry_at: Option<Instant>,
    error: Option<Error>,
}

impl<F> DesktopApp<F>
where
    F: FnMut(&Sim) -> Result<Frame, Error> + 'static,
{
    fn fail(&mut self, event_loop: &ActiveEventLoop, err: Error) {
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
}

impl<F> ApplicationHandler for DesktopApp<F>
where
    F: FnMut(&Sim) -> Result<Frame, Error> + 'static,
{
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Wait);
        match GpuState::new(event_loop, &self.cfg) {
            Ok(gpu) => {
                let sz = gpu.window.inner_size();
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
                self.last_frame = Instant::now();
                self.retry_at = None;
                self.session.clock_mut().reset_accumulator();
                if self.session.should_render() {
                    gpu.window.request_redraw();
                }
                self.gpu = Some(gpu);
            }
            Err(err) => self.fail(event_loop, err),
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.error.is_some() {
            event_loop.exit();
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                self.dispatch(event_loop, PlatformEvent::CloseRequested);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                let was_renderable = self.session.should_render();
                // Retain unclamped physical window size for cursor normalization.
                self.dispatch(
                    event_loop,
                    PlatformEvent::Resized {
                        width: size.width,
                        height: size.height,
                    },
                );
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                    if !was_renderable && self.session.should_render() {
                        self.last_frame = Instant::now();
                        self.retry_at = None;
                        self.session.clock_mut().reset_accumulator();
                        gpu.window.request_redraw();
                    }
                }
            }
            WindowEvent::Focused(focused) => {
                if !focused {
                    self.last_cursor = None;
                }
                self.dispatch(event_loop, PlatformEvent::Focused(focused));
            }
            WindowEvent::CursorLeft { .. } => {
                self.last_cursor = None;
            }
            WindowEvent::Occluded(occluded) => {
                self.dispatch(event_loop, PlatformEvent::Occluded(occluded));
                if !occluded {
                    self.last_frame = Instant::now();
                    self.retry_at = None;
                    self.session.clock_mut().reset_accumulator();
                    if let Some(gpu) = &self.gpu
                        && self.session.should_render()
                    {
                        gpu.window.request_redraw();
                    }
                }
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
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if !position.x.is_finite() || !position.y.is_finite() {
                    return;
                }
                let (dx, dy) = match self.last_cursor {
                    Some((px, py)) => ((position.x - px) as f32, (position.y - py) as f32),
                    None => (0.0, 0.0),
                };
                self.last_cursor = Some((position.x, position.y));
                let pos = (position.x as f32, position.y as f32);
                if pos.0.is_finite() && pos.1.is_finite() && dx.is_finite() && dy.is_finite() {
                    self.dispatch(
                        event_loop,
                        PlatformEvent::MouseMove {
                            pos,
                            delta: (dx, dy),
                        },
                    );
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

                if let Err(err) = self.session.step_frame(dt_s) {
                    self.fail(event_loop, err);
                    return;
                }
                if !self.session.should_render() {
                    return;
                }
                let frame = match (self.extract)(self.session.sim()) {
                    Ok(frame) => frame,
                    Err(err) => {
                        self.fail(event_loop, err);
                        return;
                    }
                };
                let outcome = match &mut self.gpu {
                    Some(gpu) => gpu.present_frame(&frame),
                    None => return,
                };
                match outcome {
                    Ok(PresentOutcome::Presented | PresentOutcome::Skipped) => {
                        if self.session.should_render()
                            && !self.session.close_requested()
                            && let Some(gpu) = &self.gpu
                        {
                            gpu.window.request_redraw();
                        }
                    }
                    Ok(PresentOutcome::TimedOut) => {
                        self.retry_at = Some(Instant::now() + TIMEOUT_BACKOFF);
                    }
                    Ok(PresentOutcome::Occluded) => {
                        self.dispatch(event_loop, PlatformEvent::Occluded(true));
                    }
                    Err(err) => self.fail(event_loop, err),
                }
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
    let session = LiveSession::new(sim, bindings, &cfg)?;
    let event_loop = EventLoop::new()
        .map_err(|e| render_err(format!("failed to create desktop event loop: {e}")))?;

    let mut app = DesktopApp {
        cfg,
        session,
        extract,
        gpu: None,
        last_frame: Instant::now(),
        last_cursor: None,
        retry_at: None,
        error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| render_err(format!("desktop event loop failed: {e}")))?;

    if let Some(err) = app.error {
        return Err(err);
    }
    Ok(app.session.record())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{ALL_MOUSE_BUTTONS, ALL_PLATFORM_KEYS};
    use std::collections::BTreeSet;
    use winit::dpi::PhysicalPosition;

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
}
