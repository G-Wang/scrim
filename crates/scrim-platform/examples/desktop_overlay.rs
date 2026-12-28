//! Opt-in post-tonemap desktop overlay example for [`scrim_platform::run_desktop_with_overlay`].
//!
//! Demonstrates:
//! - Keeping `run_desktop` untouched while opting into [`OverlayContext`] via
//!   `run_desktop_with_overlay`, using `scrim_platform::wgpu` with **zero**
//!   dependency on `scrim-ui`.
//! - Compositing a sharp, premultiplied translucent RGBA8 hint rectangle on top
//!   of a tonemapped HDR/DoF 3D scene via `LoadOp::Load` and
//!   `wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING`.
//! - Reallocating the overlay texture cleanly on window **resize** while caching
//!   the pipeline by `ctx.format`.
//! - Rendering on **paused** frames by reading game-owned pause state directly
//!   from `ctx.sim.world` (toggled with `Space` in this example).
//! - Relying on the stock runner's **skipped-surface** contract (`0x0`,
//!   `Outdated`, `Lost`, `Timeout`, `Occluded`, and dimension mismatches never
//!   invoke the overlay callback).
//!
//! # Offline Captures & Determinism
//! Desktop overlays are strictly presentation-only: they never affect
//! `Sim::hash`, `Frame::ir_hash`, or the returned `InputRecord`. Ordinary
//! offline captures (`scrim_render::Renderer::render`,
//! `Renderer::render_to_view`, and `scrim clip`) do **not** run desktop
//! overlays.
//!
//! Run interactively with:
//! ```sh
//! cargo run --manifest-path crates/scrim-platform/Cargo.toml --locked --features window --example desktop_overlay
//! ```

#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_core::{App, Bindings, Config, Ctx, Error, Sim, reflect};
use scrim_math::spatial::quat_from_rotation_y;
use scrim_platform::{OverlayContext, PlatformConfig, run_desktop_with_overlay, wgpu};
use scrim_render::{
    Camera, DofConfig, Frame, Instance, Material, PostFxConfig, Primitive, TonemapMode,
};
use std::borrow::Cow;

reflect! {
    /// Game-owned simulation and pause/hint state.
    pub struct DemoState {
        /// When `true`, simulation motion pauses while the desktop overlay remains
        /// sharp and switches its hint badge to amber.
        pub paused: bool = false,
        /// Prop yaw angle in radians (frozen while `paused == true`).
        pub yaw_rad: f32 ["rad"] [-10_000.0..=10_000.0] = 0.0,
    }
}

reflect! {
    /// Recorded command toggling [`DemoState::paused`].
    pub struct TogglePause {
        pub reason: u32 = 0,
    }
}

fn step_demo(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let toggle_count = ctx.commands::<TogglePause>()?.len();
    let dt = ctx.dt();
    let mut state = ctx.res_mut::<DemoState>()?;
    if toggle_count % 2 == 1 {
        state.paused = !state.paused;
    }
    if !state.paused {
        let tau = core::f32::consts::TAU;
        state.yaw_rad = (state.yaw_rad + 1.2 * dt) % tau;
    }
    Ok(())
}

fn build_sim() -> Result<Sim, Error> {
    let mut app = App::new();
    app.tick_hz = 60;
    app.resource(DemoState::default())
        .command::<TogglePause>("toggle demo pause");
    app.system("demo::step", step_demo).writes::<DemoState>();
    app.schedule(
        r#"
        [[tick]]
        name = "demo::step"
        "#,
    )?;
    app.build(&Config::default())
}

fn extract_frame(sim: &Sim) -> Result<Frame, Error> {
    let state = sim.world.try_resource::<DemoState>()?;
    let mut frame = Frame {
        tick: sim.tick(),
        elapsed_s: sim.try_elapsed()?,
        camera: Camera {
            eye: Vec3::new(0.0, 1.4, 3.8),
            target: Vec3::new(0.0, 0.6, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.05,
            far: 100.0,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            dof: DofConfig {
                enabled: true,
                focus_dist: 3.8,
                focus_range: 1.5,
                max_blur_px: 8.0,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };

    let mut floor = Instance::new(
        1,
        "floor",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material {
            albedo: [0.16, 0.18, 0.22, 1.0],
            roughness: 0.7,
            ..Material::default()
        },
    );
    floor.cast_shadow = false;
    frame.instances.push(floor);

    let mut prop = Instance::new(
        2,
        "prop",
        Primitive::cube(0.45, 0.45, 0.45),
        Vec3::new(0.0, 0.65, 0.0),
        Material {
            albedo: [0.78, 0.62, 0.34, 1.0],
            metallic: 0.85,
            roughness: 0.22,
            ..Material::default()
        },
    );
    prop.rotation = quat_from_rotation_y(state.yaw_rad);
    frame.instances.push(prop);
    Ok(frame)
}

const OVERLAY_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var overlay_tex: texture_2d<f32>;
@group(0) @binding(1) var overlay_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering NDC [-1, 1] x [-1, 1] with top-left UV (0, 0).
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(1 - i32(vid & 2u) * 2);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // `overlay_tex` carries straight RGBA8 (matching `scrim_ui::rasterize_rgba8`).
    // When targeting an sRGB swapchain, `Rgba8UnormSrgb` decodes RGB to linear
    // before we premultiply here, avoiding double-darkened translucent edges.
    let s = textureSample(overlay_tex, overlay_sampler, in.uv);
    return vec4<f32>(s.rgb * s.a, s.a);
}
"#;

/// Stateful, zero-allocation steady-state post-tonemap RGBA8 overlay blitter.
///
/// Rebuilds the render pipeline only if `ctx.format` changes and reallocates the
/// overlay texture only when `(ctx.width, ctx.height)` changes on window resize.
struct PremultipliedOverlayBlit {
    bgl: Option<wgpu::BindGroupLayout>,
    sampler: Option<wgpu::Sampler>,
    pipeline_format: Option<wgpu::TextureFormat>,
    pipeline: Option<wgpu::RenderPipeline>,
    tex_size: (u32, u32),
    tex_srgb: bool,
    last_paused: Option<bool>,
    texture: Option<wgpu::Texture>,
    bind_group: Option<wgpu::BindGroup>,
    rgba_scratch: Vec<u8>,
}

impl PremultipliedOverlayBlit {
    fn new() -> Self {
        Self {
            bgl: None,
            sampler: None,
            pipeline_format: None,
            pipeline: None,
            tex_size: (0, 0),
            tex_srgb: false,
            last_paused: None,
            texture: None,
            bind_group: None,
            rgba_scratch: Vec::new(),
        }
    }

    fn ensure_resources(&mut self, ctx: &OverlayContext<'_>) -> bool {
        if self.bgl.is_none() {
            let bgl = ctx
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("overlay-bgl"),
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
            let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("overlay-sampler"),
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                ..wgpu::SamplerDescriptor::default()
            });
            self.bgl = Some(bgl);
            self.sampler = Some(sampler);
        }

        if self.pipeline_format != Some(ctx.format) {
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("overlay-blit-shader"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(OVERLAY_BLIT_WGSL)),
                });
            let bgl = self.bgl.as_ref().expect("bgl initialized");
            let pl = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("overlay-pl"),
                    bind_group_layouts: &[Some(bgl)],
                    immediate_size: 0,
                });
            let pipeline = ctx
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("overlay-blit-pipeline"),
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
            self.pipeline = Some(pipeline);
            self.pipeline_format = Some(ctx.format);
        }

        let want_srgb = ctx.format.has_srgb_suffix();
        if self.tex_size != (ctx.width, ctx.height) || self.tex_srgb != want_srgb {
            let tex_format = if want_srgb {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            };
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("overlay-rgba8"),
                size: wgpu::Extent3d {
                    width: ctx.width,
                    height: ctx.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: tex_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("overlay-bg"),
                layout: self.bgl.as_ref().expect("bgl initialized"),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            self.sampler.as_ref().expect("sampler initialized"),
                        ),
                    },
                ],
            });
            self.texture = Some(texture);
            self.bind_group = Some(bg);
            self.tex_size = (ctx.width, ctx.height);
            self.tex_srgb = want_srgb;
            self.last_paused = None;
            return true;
        }
        false
    }

    fn draw_hint_badge(&mut self, ctx: &OverlayContext<'_>) -> Result<(), Error> {
        let resized = self.ensure_resources(ctx);

        // Read game-owned pause state without mutating simulation or hashes.
        let paused = ctx
            .sim
            .world
            .try_resource::<DemoState>()
            .map(|s| s.paused)
            .unwrap_or(false);

        // Re-upload straight RGBA8 bytes only when dimensions or badge state change
        // (callers using `scrim_ui::rasterize_rgba8` upload its RGBA8 slice identically).
        if resized || self.last_paused != Some(paused) {
            let w = ctx.width as usize;
            let h = ctx.height as usize;
            self.rgba_scratch.clear();
            self.rgba_scratch.resize(w * h * 4, 0);

            let margin_x = (w / 24).clamp(4, 24).min(w);
            let margin_y = (h / 24).clamp(4, 24).min(h);
            let rect_w = (w / 5).clamp(24, 220).min(w.saturating_sub(margin_x));
            let rect_h = (h / 12).clamp(16, 56).min(h.saturating_sub(margin_y));
            // Translucent amber badge while paused; translucent teal badge while running.
            let badge_rgba: [u8; 4] = if paused {
                [236, 170, 48, 192]
            } else {
                [42, 196, 168, 180]
            };

            for y in margin_y..(margin_y + rect_h) {
                for x in margin_x..(margin_x + rect_w) {
                    let idx = (y * w + x) * 4;
                    self.rgba_scratch[idx..idx + 4].copy_from_slice(&badge_rgba);
                }
            }

            let texture = self.texture.as_ref().expect("overlay texture initialized");
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.rgba_scratch,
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
            self.last_paused = Some(paused);
        }

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("overlay-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay-pass"),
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
            pass.set_pipeline(self.pipeline.as_ref().expect("overlay pipeline"));
            pass.set_bind_group(0, self.bind_group.as_ref().expect("overlay bg"), &[]);
            pass.draw(0..3, 0..1);
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}

fn main() -> Result<(), Error> {
    let sim = build_sim()?;
    let bindings = Bindings::parse(
        r#"
        [command.toggle_pause]
        keys = ["Space"]
        [command.toggle_pause.data]
        reason = 1
        "#,
    )?;
    let cfg = PlatformConfig {
        title: "Scrim Desktop Overlay Example (Space: pause/resume)".to_string(),
        initial_size: (960, 540),
        ..PlatformConfig::default()
    };

    let mut blit = PremultipliedOverlayBlit::new();
    let _record = run_desktop_with_overlay(sim, bindings, cfg, extract_frame, move |ctx| {
        blit.draw_hint_badge(ctx)
    })?;
    Ok(())
}
