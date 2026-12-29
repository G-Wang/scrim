//! Opt-in `scrim-ui` GPU overlay and offscreen `RenderedImage` composition bridge
//! (`ui` feature on `scrim-platform`).
//!
//! Renders a single shared [`scrim_ui::UiDisplayList`] (with [`scrim_ui::UiAssets`]
//! and optional caller-supplied `R8` [`scrim_ui::GlyphAtlas`]) across:
//! - CPU reference rasterization (`UiEngine::render_image`),
//! - Pure-CPU offscreen recording ([`composite_ui_on_image`] / [`composite_engine_on_image`]
//!   and [`composite_ui_on_image_in_space`] / [`composite_engine_on_image_in_space`]),
//! - Headless GPU offscreen recording (`Renderer::render_to_view` + [`UiOverlayRenderer::render_to_view`]), and
//! - Live desktop swapchain presentation (`run_desktop_with_overlay` / `DesktopRunner::with_overlay`
//!   + `UiOverlayRenderer::render_overlay` when the `window` feature is also enabled).
//!
//! # Hardware Budget, Color Space & Isolation
//! - Uses **1** non-filterable sampled texture (`textureLoad`), **0** samplers,
//!   **0** storage buffers, **0** vertex buffers, and `wgpu::Features::empty()`,
//!   staying strictly within `wgpu::Limits::downlevel_defaults()`.
//! - Presentation-only: never mutates `Sim`, `Frame`, or `UiEngine`, and never
//!   affects `Sim::hash()`, `Frame::ir_hash()`, snapshots, or `InputRecord`.
//! - Uploads straight sRGB RGBA8 pixels from [`scrim_ui::rasterize_rgba8_with_font`]
//!   into `Rgba8UnormSrgb` for sRGB targets (`Rgba8UnormSrgb` / `Bgra8UnormSrgb`)
//!   so hardware decodes sRGB → linear before the shader premultiplies each texel
//!   (`vec4(s.rgb * s.a, s.a)`), runs optional 4-tap bilinear filtering, and blends
//!   via `BlendState::PREMULTIPLIED_ALPHA_BLENDING` (matching
//!   [`UiOverlayBlendSpace::LinearLight`] and preventing dark translucent fringes
//!   on antialiased `R8` glyph edges). Non-sRGB `*Unorm` targets (`Rgba8Unorm` /
//!   `Bgra8Unorm`) store sRGB-encoded bytes in `scrim-render` and upload to
//!   `Rgba8Unorm`, therefore filtering and blending in encoded space (matching
//!   [`UiOverlayBlendSpace::Encoded`] and `Renderer::from_device` translucency).

#[cfg(feature = "window")]
use crate::window::OverlayContext;
use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use scrim_render::{RenderedImage, render_err};
use scrim_ui::{
    BUILTIN_FONT_HASH, BUILTIN_FONT_REVISION, GlyphAtlas, MAX_ASSET_DIM, MAX_RASTER_DIM, QuadKind,
    TextureRef, UiAssets, UiDisplayList, UiEngine, UiRasterStats, rasterize_rgba8_with_font,
    ui_err,
};
use std::borrow::Cow;
#[cfg(not(target_family = "wasm"))]
use wgpu::wgc::resource::ParentDevice;

const UI_OVERLAY_WGSL: &str = r#"
@group(0) @binding(0) var overlay_tex: texture_2d<f32>;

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
fn fs_nearest(in: VsOut) -> @location(0) vec4<f32> {
    let dims_u = textureDimensions(overlay_tex, 0);
    let max_coord = vec2<i32>(dims_u) - vec2<i32>(1, 1);
    let coord = clamp(
        vec2<i32>(floor(in.uv * vec2<f32>(dims_u))),
        vec2<i32>(0, 0),
        max_coord,
    );
    let s = textureLoad(overlay_tex, coord, 0);
    return vec4<f32>(s.rgb * s.a, s.a);
}

@fragment
fn fs_linear(in: VsOut) -> @location(0) vec4<f32> {
    // Premultiply each texel individually after sRGB->linear decode and BEFORE
    // bilinear interpolation so transparent [0,0,0,0] neighbors never bleed dark
    // fringes into scaled antialiased glyph or widget edges.
    let dims_u = textureDimensions(overlay_tex, 0);
    let dims = vec2<f32>(dims_u);
    let max_coord = vec2<i32>(dims_u) - vec2<i32>(1, 1);
    let tc = in.uv * dims - vec2<f32>(0.5, 0.5);
    let p0 = vec2<i32>(floor(tc));
    let f = tc - floor(tc);

    let c00 = clamp(p0, vec2<i32>(0, 0), max_coord);
    let c10 = clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0, 0), max_coord);
    let c01 = clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0, 0), max_coord);
    let c11 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0, 0), max_coord);

    let t00 = textureLoad(overlay_tex, c00, 0);
    let t10 = textureLoad(overlay_tex, c10, 0);
    let t01 = textureLoad(overlay_tex, c01, 0);
    let t11 = textureLoad(overlay_tex, c11, 0);

    let pm00 = vec4<f32>(t00.rgb * t00.a, t00.a);
    let pm10 = vec4<f32>(t10.rgb * t10.a, t10.a);
    let pm01 = vec4<f32>(t01.rgb * t01.a, t01.a);
    let pm11 = vec4<f32>(t11.rgb * t11.a, t11.a);

    let top = mix(pm00, pm10, f.x);
    let bot = mix(pm01, pm11, f.x);
    return mix(top, bot, f.y);
}
"#;

/// Resampling filter used when blitting the rasterized UI overlay texture onto a
/// target surface or [`RenderedImage`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UiOverlayFilter {
    /// Point sampling (crisp 1:1 physical pixels or sharp pixel-art scaling).
    #[default]
    Nearest,
    /// Premultiplied-alpha 4-tap bilinear sampling (smooth scaling with zero
    /// dark fringes when display-list dimensions differ from target dimensions;
    /// bit-identical to [`Self::Nearest`] at exact 1:1 texel centers).
    Linear,
}

/// Resolution policy controlling the pixel grid on which [`scrim_ui::UiDisplayList`]
/// is rasterized before compositing onto the target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UiOverlaySizing {
    /// Rasterize directly at the target's physical `(width, height)` in 1:1
    /// coordinates (matches [`scrim_ui::rasterize_rgba8_with_font`] directly).
    /// Best when the caller updates `UiEngine::set_viewport` on resize for
    /// native-DPI crisp text.
    #[default]
    TargetPixels,
    /// Rasterize at the display list's authored `(viewport_w, viewport_h)` and
    /// blit across the full target bounds. Useful when a simulation-owned
    /// `UiStore` stays at a fixed deterministic viewport while the desktop
    /// window resizes or scales on HiDPI displays.
    DisplayListViewport,
}

/// Configuration for [`UiOverlayRenderer`] and [`composite_ui_on_image_with_config`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiOverlayConfig {
    /// Filtering mode when compositing onto the target.
    pub filter: UiOverlayFilter,
    /// Rasterization resolution policy.
    pub sizing: UiOverlaySizing,
}

/// Blending color space for pure-CPU [`RenderedImage`] compositing helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UiOverlayBlendSpace {
    /// Linear-light premultiplied alpha compositing (decodes sRGB → linear before
    /// premultiplying, optional 4-tap bilinear filtering, and blending, then
    /// re-encodes linear → sRGB). Matches [`UiOverlayRenderer`] targeting sRGB
    /// swapchains (`Rgba8UnormSrgb` / `Bgra8UnormSrgb`) on opaque, transparent,
    /// and premultiplied translucent targets.
    #[default]
    LinearLight,
    /// sRGB-encoded premultiplied alpha compositing without linear conversion.
    /// Matches [`UiOverlayRenderer`] targeting non-sRGB `*Unorm` textures
    /// (`Rgba8Unorm` / `Bgra8Unorm`, which store sRGB-encoded bytes in
    /// `scrim-render`) and `scrim_render::Renderer::new`'s default `Rgba8Unorm`
    /// translucency path.
    Encoded,
}

/// Per-call diagnostics returned by [`UiOverlayRenderer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiOverlayStats {
    /// Width of the rasterized UI overlay texture in pixels (`0` when an empty
    /// display list with zero viewport is skipped).
    pub raster_width: u32,
    /// Height of the rasterized UI overlay texture in pixels (`0` when an empty
    /// display list with zero viewport is skipped).
    pub raster_height: u32,
    /// `true` when [`scrim_ui::rasterize_rgba8_with_font`] ran and uploaded fresh
    /// RGBA8 bytes to the GPU texture (`false` on steady-state cache hit or skip).
    pub uploaded: bool,
    /// `true` when a GPU `LoadOp::Load` premultiplied-alpha render pass executed.
    pub drew_pass: bool,
    /// Software rasterizer counters from the upload (`Default` on cache hit/skip).
    pub raster_stats: UiRasterStats,
}

/// Stateful, zero-allocation steady-state GPU compositor for [`scrim_ui::UiDisplayList`].
///
/// Caches the `wgpu` pipeline by `(target_format, filter)`, reallocates the
/// intermediate RGBA8 texture only on raster size or sRGB-mode changes, and skips
/// both CPU rasterization and `queue.write_texture` whenever the display list,
/// referenced [`scrim_ui::UiAssets`], and active [`scrim_ui::GlyphAtlas`] are
/// unchanged.
///
/// # Example
/// ```no_run
/// # #[cfg(feature = "window")]
/// # fn desktop_example(
/// #     sim: scrim_core::Sim,
/// #     bindings: scrim_core::Bindings,
/// #     cfg: scrim_platform::PlatformConfig,
/// #     mut ui: scrim_ui::UiEngine,
/// # ) -> Result<(), scrim_core::Error> {
/// use scrim_platform::{DesktopRunner, UiOverlayRenderer};
/// use scrim_render::Frame;
///
/// let mut overlay = UiOverlayRenderer::new();
/// let _record = DesktopRunner::new(sim, bindings, cfg, Frame::from_sim)
///     .with_overlay(move |ctx| {
///         ui.set_viewport(ctx.width as f32, ctx.height as f32)?;
///         ui.update()?;
///         overlay.render_engine_overlay(ctx, &ui)?;
///         Ok(())
///     })
///     .run()?;
/// # Ok(())
/// # }
/// ```
pub struct UiOverlayRenderer {
    config: UiOverlayConfig,
    bgl: Option<wgpu::BindGroupLayout>,
    shader: Option<wgpu::ShaderModule>,
    pipeline_layout: Option<wgpu::PipelineLayout>,
    pipeline_key: Option<(wgpu::TextureFormat, UiOverlayFilter)>,
    pipeline: Option<wgpu::RenderPipeline>,
    tex_size: (u32, u32),
    tex_srgb: bool,
    texture: Option<wgpu::Texture>,
    bind_group: Option<wgpu::BindGroup>,
    cached_fingerprint: Option<(u64, u64)>,
    rgba_scratch: Vec<u8>,
    ref_images: Vec<u32>,
    ref_canvases: Vec<u32>,
}

impl Default for UiOverlayRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl UiOverlayRenderer {
    /// Creates a new [`UiOverlayRenderer`] with default settings
    /// ([`UiOverlaySizing::TargetPixels`] and [`UiOverlayFilter::Nearest`]).
    ///
    /// GPU resources are initialized lazily on the first draw call so instances
    /// can be constructed before `winit`/`wgpu` device creation.
    pub fn new() -> Self {
        Self::with_config(UiOverlayConfig::default())
    }

    /// Creates a new [`UiOverlayRenderer`] with explicit [`UiOverlayConfig`].
    pub fn with_config(config: UiOverlayConfig) -> Self {
        Self {
            config,
            bgl: None,
            shader: None,
            pipeline_layout: None,
            pipeline_key: None,
            pipeline: None,
            tex_size: (0, 0),
            tex_srgb: false,
            texture: None,
            bind_group: None,
            cached_fingerprint: None,
            rgba_scratch: Vec::new(),
            ref_images: Vec::new(),
            ref_canvases: Vec::new(),
        }
    }

    /// Returns the active [`UiOverlayConfig`].
    #[inline]
    pub fn config(&self) -> UiOverlayConfig {
        self.config
    }

    /// Updates [`UiOverlayConfig`] in place without reallocating unchanged GPU
    /// resources (`filter` switches only the cached render pipeline; `sizing`
    /// reallocates the intermediate texture only if resolved dimensions change).
    #[inline]
    pub fn set_config(&mut self, config: UiOverlayConfig) {
        self.config = config;
    }

    /// Drops all cached `wgpu` objects (layout, shader, pipeline, texture, bind
    /// group) while retaining CPU scratch buffers.
    pub fn reset_gpu_cache(&mut self) {
        self.bgl = None;
        self.shader = None;
        self.pipeline_layout = None;
        self.pipeline_key = None;
        self.pipeline = None;
        self.tex_size = (0, 0);
        self.tex_srgb = false;
        self.texture = None;
        self.bind_group = None;
        self.cached_fingerprint = None;
    }

    /// Composites a [`UiDisplayList`] (with `assets` and optional authored `R8`
    /// [`GlyphAtlas`]) post-tonemap onto `view` using `LoadOp::Load` and
    /// premultiplied alpha blending.
    ///
    /// Pass the default view of a live, single-sample, single-mip, single-layer
    /// 2D non-transient `RENDER_ATTACHMENT` texture matching `format` (`Rgba8Unorm`,
    /// `Bgra8Unorm`, `Rgba8UnormSrgb`, or `Bgra8UnormSrgb`). `wgpu` 31 does not
    /// expose reinterpreted `view_formats` overrides on `TextureView` prior to
    /// submission; if native `wgpu-core` rejects the submission (for example, on
    /// a destroyed texture or reinterpreted view under a validation error scope),
    /// this method returns `Err` (`E-RENDER`) rather than reporting `drew_pass: true`.
    ///
    /// Works display-free on headless offscreen `wgpu::TextureView` targets
    /// (such as targets rendered via `scrim_render::Renderer::render_to_view`)
    /// as well as desktop swapchain views.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        dl: &UiDisplayList,
        assets: &UiAssets,
        glyph_atlas: Option<&GlyphAtlas>,
    ) -> Result<UiOverlayStats, Error> {
        validate_target_view(device, queue, view, format, width, height)?;
        validate_display_list_and_font(dl, glyph_atlas)?;
        collect_referenced_assets(dl, &mut self.ref_images, &mut self.ref_canvases);
        validate_referenced_assets(assets, &self.ref_images, &self.ref_canvases)?;

        let max_tex = device.limits().max_texture_dimension_2d;
        let Some((raster_w, raster_h)) =
            resolve_raster_size(width, height, max_tex, dl, self.config.sizing)?
        else {
            return Ok(UiOverlayStats::default());
        };

        if dl.batches.is_empty() {
            return Ok(UiOverlayStats {
                raster_width: raster_w,
                raster_height: raster_h,
                uploaded: false,
                drew_pass: false,
                raster_stats: UiRasterStats::default(),
            });
        }

        let fp = compute_overlay_fingerprint(
            raster_w,
            raster_h,
            dl,
            assets,
            glyph_atlas,
            &self.ref_images,
            &self.ref_canvases,
        );

        self.ensure_device_match(device);
        let tex_rebuilt = self.ensure_gpu_resources(device, format, raster_w, raster_h);

        let mut uploaded = false;
        let mut raster_stats = UiRasterStats::default();
        if tex_rebuilt || self.cached_fingerprint != Some(fp) {
            let expected_len = (raster_w as usize)
                .checked_mul(raster_h as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| ui_err("UI overlay RGBA buffer size overflow"))?;
            self.rgba_scratch.resize(expected_len, 0);
            raster_stats = rasterize_rgba8_with_font(
                dl,
                raster_w,
                raster_h,
                [0, 0, 0, 0],
                assets,
                glyph_atlas,
                &mut self.rgba_scratch,
            )?;

            let texture = self.texture.as_ref().expect("overlay texture initialized");
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.rgba_scratch,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(raster_w * 4),
                    rows_per_image: Some(raster_h),
                },
                wgpu::Extent3d {
                    width: raster_w,
                    height: raster_h,
                    depth_or_array_layers: 1,
                },
            );
            self.cached_fingerprint = Some(fp);
            uploaded = true;
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scrim-ui-overlay-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scrim-ui-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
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
            pass.set_bind_group(
                0,
                self.bind_group.as_ref().expect("overlay bind group"),
                &[],
            );
            pass.draw(0..3, 0..1);
        }
        let submitted = queue.submit(std::iter::once(encoder.finish()));
        #[cfg(not(target_family = "wasm"))]
        if submitted.is_none() && device.as_core().is_some() {
            return Err(render_err(
                "UI overlay queue submission failed without returning a submission index",
            ));
        }
        #[cfg(target_family = "wasm")]
        let _ = submitted;

        Ok(UiOverlayStats {
            raster_width: raster_w,
            raster_height: raster_h,
            uploaded,
            drew_pass: true,
            raster_stats,
        })
    }

    /// Convenience wrapper around [`Self::render_to_view`] borrowing `engine`'s
    /// current display list, assets, and optional authored [`GlyphAtlas`] without
    /// mutating `engine`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_engine_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        engine: &UiEngine,
    ) -> Result<UiOverlayStats, Error> {
        self.render_to_view(
            device,
            queue,
            view,
            format,
            width,
            height,
            engine.display_list(),
            &engine.assets,
            engine.glyph_atlas(),
        )
    }

    /// Composites a [`UiDisplayList`] post-tonemap onto a
    /// [`crate::SnapshotOverlayContext`] inside [`crate::OverlappedRenderPipeline`]
    /// or (when the `window` feature is also enabled) `OverlappedDesktopRunner::with_overlay`.
    pub fn render_snapshot_overlay<H>(
        &mut self,
        ctx: &crate::pipeline::SnapshotOverlayContext<'_, H>,
        dl: &UiDisplayList,
        assets: &UiAssets,
        glyph_atlas: Option<&GlyphAtlas>,
    ) -> Result<UiOverlayStats, Error> {
        self.render_to_view(
            ctx.device,
            ctx.queue,
            ctx.view,
            ctx.format,
            ctx.width,
            ctx.height,
            dl,
            assets,
            glyph_atlas,
        )
    }

    /// Composites a [`UiDisplayList`] post-tonemap onto a desktop swapchain
    /// [`OverlayContext`] inside `run_desktop_with_overlay` or
    /// `DesktopRunner::with_overlay`.
    #[cfg(feature = "window")]
    pub fn render_overlay(
        &mut self,
        ctx: &OverlayContext<'_>,
        dl: &UiDisplayList,
        assets: &UiAssets,
        glyph_atlas: Option<&GlyphAtlas>,
    ) -> Result<UiOverlayStats, Error> {
        self.render_to_view(
            ctx.device,
            ctx.queue,
            ctx.view,
            ctx.format,
            ctx.width,
            ctx.height,
            dl,
            assets,
            glyph_atlas,
        )
    }

    /// Convenience wrapper around [`Self::render_overlay`] borrowing `engine`'s
    /// current display list, assets, and optional authored [`GlyphAtlas`] without
    /// mutating `engine` (works directly with read-only `ctx.sim` resources as
    /// well as closure-owned presentation [`UiEngine`] instances).
    #[cfg(feature = "window")]
    pub fn render_engine_overlay(
        &mut self,
        ctx: &OverlayContext<'_>,
        engine: &UiEngine,
    ) -> Result<UiOverlayStats, Error> {
        self.render_engine_to_view(
            ctx.device, ctx.queue, ctx.view, ctx.format, ctx.width, ctx.height, engine,
        )
    }

    fn ensure_device_match(&mut self, device: &wgpu::Device) {
        #[cfg(not(target_family = "wasm"))]
        if let (Some(tex), Some(d)) = (
            self.texture.as_ref().and_then(wgpu::Texture::as_core),
            device.as_core(),
        ) && tex.same_device(&d).is_err()
        {
            self.reset_gpu_cache();
        }
        #[cfg(target_family = "wasm")]
        let _ = device;
    }

    fn ensure_gpu_resources(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        raster_w: u32,
        raster_h: u32,
    ) -> bool {
        if self.bgl.is_none() {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scrim-ui-overlay-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scrim-ui-overlay-shader"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(UI_OVERLAY_WGSL)),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scrim-ui-overlay-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            self.bgl = Some(bgl);
            self.shader = Some(shader);
            self.pipeline_layout = Some(pl);
        }

        let want_pipe_key = (format, self.config.filter);
        if self.pipeline_key != Some(want_pipe_key) {
            let fs_entry = match self.config.filter {
                UiOverlayFilter::Nearest => "fs_nearest",
                UiOverlayFilter::Linear => "fs_linear",
            };
            let shader = self.shader.as_ref().expect("overlay shader initialized");
            let pl = self
                .pipeline_layout
                .as_ref()
                .expect("overlay pipeline layout initialized");
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scrim-ui-overlay-pipeline"),
                layout: Some(pl),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fs_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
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
            self.pipeline_key = Some(want_pipe_key);
        }

        let want_srgb = format.has_srgb_suffix();
        if self.tex_size != (raster_w, raster_h) || self.tex_srgb != want_srgb {
            let tex_format = if want_srgb {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scrim-ui-overlay-rgba8"),
                size: wgpu::Extent3d {
                    width: raster_w,
                    height: raster_h,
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
            let tex_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scrim-ui-overlay-bg"),
                layout: self.bgl.as_ref().expect("overlay bgl initialized"),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tex_view),
                }],
            });
            self.texture = Some(texture);
            self.bind_group = Some(bg);
            self.tex_size = (raster_w, raster_h);
            self.tex_srgb = want_srgb;
            self.cached_fingerprint = None;
            return true;
        }
        false
    }
}

/// Pure-CPU deterministic offscreen compositor that overlays a [`UiDisplayList`]
/// onto an sRGB [`RenderedImage`] using [`UiOverlayConfig::default()`] and
/// [`UiOverlayBlendSpace::LinearLight`].
///
/// # Color Space & Alpha Contract
/// - `base` follows `scrim-render`'s premultiplied sRGB [`RenderedImage`]
///   convention (identical to straight RGBA8 for opaque pixels with `alpha == 255`,
///   and premultiplied RGB for translucent pixels with `alpha < 255`, such as
///   `Environment::transparent_background = true` renders).
/// - Output is sRGB-encoded premultiplied RGBA8, matching [`UiOverlayRenderer`]
///   targeting `Rgba8UnormSrgb` / `Bgra8UnormSrgb` (`BlendState::PREMULTIPLIED_ALPHA_BLENDING`)
///   within `<= 2` LSB across opaque, transparent (`[0, 0, 0, 0]`), and
///   premultiplied translucent targets while staying bit-exact across
///   architectures (`x86_64 == arm64`).
/// - For parity with non-sRGB `*Unorm` targets (`Rgba8Unorm` / `Bgra8Unorm`,
///   including `scrim_render::Renderer::new`'s default `Rgba8Unorm`
///   `transparent_background = true` output), call
///   [`composite_ui_on_image_in_space`] with [`UiOverlayBlendSpace::Encoded`].
pub fn composite_ui_on_image(
    base: &RenderedImage,
    dl: &UiDisplayList,
    assets: &UiAssets,
    glyph_atlas: Option<&GlyphAtlas>,
) -> Result<RenderedImage, Error> {
    composite_ui_on_image_in_space(
        base,
        dl,
        assets,
        glyph_atlas,
        UiOverlayConfig::default(),
        UiOverlayBlendSpace::LinearLight,
    )
}

/// Pure-CPU deterministic offscreen compositor with explicit [`UiOverlayConfig`]
/// using [`UiOverlayBlendSpace::LinearLight`].
pub fn composite_ui_on_image_with_config(
    base: &RenderedImage,
    dl: &UiDisplayList,
    assets: &UiAssets,
    glyph_atlas: Option<&GlyphAtlas>,
    config: UiOverlayConfig,
) -> Result<RenderedImage, Error> {
    composite_ui_on_image_in_space(
        base,
        dl,
        assets,
        glyph_atlas,
        config,
        UiOverlayBlendSpace::LinearLight,
    )
}

/// Pure-CPU deterministic offscreen compositor with explicit [`UiOverlayConfig`]
/// and [`UiOverlayBlendSpace`].
///
/// Use [`UiOverlayBlendSpace::LinearLight`] for parity with `Rgba8UnormSrgb` /
/// `Bgra8UnormSrgb` targets and [`UiOverlayBlendSpace::Encoded`] for parity with
/// `Rgba8Unorm` / `Bgra8Unorm` targets (including `Renderer::new`'s default
/// `Rgba8Unorm` `transparent_background = true` captures).
pub fn composite_ui_on_image_in_space(
    base: &RenderedImage,
    dl: &UiDisplayList,
    assets: &UiAssets,
    glyph_atlas: Option<&GlyphAtlas>,
    config: UiOverlayConfig,
    blend_space: UiOverlayBlendSpace,
) -> Result<RenderedImage, Error> {
    validate_display_list_and_font(dl, glyph_atlas)?;
    let mut ref_images = Vec::new();
    let mut ref_canvases = Vec::new();
    collect_referenced_assets(dl, &mut ref_images, &mut ref_canvases);
    validate_referenced_assets(assets, &ref_images, &ref_canvases)?;

    let dst_w = base.width();
    let dst_h = base.height();
    let Some((raster_w, raster_h)) =
        resolve_raster_size(dst_w, dst_h, MAX_RASTER_DIM, dl, config.sizing)?
    else {
        return Ok(base.clone());
    };

    if dl.batches.is_empty() {
        return Ok(base.clone());
    }

    let ui_len = (raster_w as usize)
        .checked_mul(raster_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ui_err("UI overlay RGBA buffer size overflow"))?;
    let mut ui_rgba = vec![0u8; ui_len];
    rasterize_rgba8_with_font(
        dl,
        raster_w,
        raster_h,
        [0, 0, 0, 0],
        assets,
        glyph_atlas,
        &mut ui_rgba,
    )?;

    let decode_lut = build_decode_lut(blend_space);
    let mut out = base.rgba().to_vec();

    if raster_w == dst_w && raster_h == dst_h {
        for (dst_px, src_px) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ui_rgba.as_chunks::<4>().0.iter())
        {
            if src_px[3] == 0 {
                continue;
            }
            let a = f32::from(src_px[3]) / 255.0;
            let src_pm = [
                decode_lut[src_px[0] as usize] * a,
                decode_lut[src_px[1] as usize] * a,
                decode_lut[src_px[2] as usize] * a,
                a,
            ];
            *dst_px = blend_premul_over_premul(*dst_px, src_pm, &decode_lut, blend_space);
        }
    } else {
        let src_w_i = raster_w as i32;
        let src_h_i = raster_h as i32;
        let src_w_f = raster_w as f32;
        let src_h_f = raster_h as f32;
        let dst_w_f = dst_w as f32;
        let dst_h_f = dst_h as f32;

        let load_pm = |cx: i32, cy: i32| -> [f32; 4] {
            let x = cx.clamp(0, src_w_i - 1) as usize;
            let y = cy.clamp(0, src_h_i - 1) as usize;
            let off = (y * (raster_w as usize) + x) * 4;
            let a = f32::from(ui_rgba[off + 3]) / 255.0;
            if a == 0.0 {
                return [0.0, 0.0, 0.0, 0.0];
            }
            [
                decode_lut[ui_rgba[off] as usize] * a,
                decode_lut[ui_rgba[off + 1] as usize] * a,
                decode_lut[ui_rgba[off + 2] as usize] * a,
                a,
            ]
        };

        for py in 0..dst_h {
            let v = (py as f32 + 0.5) / dst_h_f;
            for px in 0..dst_w {
                let u = (px as f32 + 0.5) / dst_w_f;
                let src_pm = match config.filter {
                    UiOverlayFilter::Nearest => {
                        let sx = (u * src_w_f).floor() as i32;
                        let sy = (v * src_h_f).floor() as i32;
                        load_pm(sx, sy)
                    }
                    UiOverlayFilter::Linear => {
                        let tc_x = u * src_w_f - 0.5;
                        let tc_y = v * src_h_f - 0.5;
                        let x0 = tc_x.floor() as i32;
                        let y0 = tc_y.floor() as i32;
                        let fx = tc_x - (x0 as f32);
                        let fy = tc_y - (y0 as f32);
                        let pm00 = load_pm(x0, y0);
                        let pm10 = load_pm(x0 + 1, y0);
                        let pm01 = load_pm(x0, y0 + 1);
                        let pm11 = load_pm(x0 + 1, y0 + 1);
                        let mut res = [0.0_f32; 4];
                        for c in 0..4 {
                            let top = pm00[c] + (pm10[c] - pm00[c]) * fx;
                            let bot = pm01[c] + (pm11[c] - pm01[c]) * fx;
                            res[c] = top + (bot - top) * fy;
                        }
                        res
                    }
                };
                if src_pm[3] <= 0.0 {
                    continue;
                }
                let off = ((py as usize) * (dst_w as usize) + (px as usize)) * 4;
                let dst_px = [out[off], out[off + 1], out[off + 2], out[off + 3]];
                let blended = blend_premul_over_premul(dst_px, src_pm, &decode_lut, blend_space);
                out[off..off + 4].copy_from_slice(&blended);
            }
        }
    }

    RenderedImage::new(dst_w, dst_h, out)
}

/// Convenience wrapper around [`composite_ui_on_image`] borrowing `engine`'s
/// current display list, assets, and optional authored [`GlyphAtlas`].
pub fn composite_engine_on_image(
    base: &RenderedImage,
    engine: &UiEngine,
) -> Result<RenderedImage, Error> {
    composite_ui_on_image(
        base,
        engine.display_list(),
        &engine.assets,
        engine.glyph_atlas(),
    )
}

/// Convenience wrapper around [`composite_ui_on_image_with_config`] borrowing
/// `engine`'s current display list, assets, and optional authored [`GlyphAtlas`].
pub fn composite_engine_on_image_with_config(
    base: &RenderedImage,
    engine: &UiEngine,
    config: UiOverlayConfig,
) -> Result<RenderedImage, Error> {
    composite_ui_on_image_with_config(
        base,
        engine.display_list(),
        &engine.assets,
        engine.glyph_atlas(),
        config,
    )
}

/// Convenience wrapper around [`composite_ui_on_image_in_space`] borrowing
/// `engine`'s current display list, assets, and optional authored [`GlyphAtlas`].
pub fn composite_engine_on_image_in_space(
    base: &RenderedImage,
    engine: &UiEngine,
    config: UiOverlayConfig,
    blend_space: UiOverlayBlendSpace,
) -> Result<RenderedImage, Error> {
    composite_ui_on_image_in_space(
        base,
        engine.display_list(),
        &engine.assets,
        engine.glyph_atlas(),
        config,
        blend_space,
    )
}

fn validate_target_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> Result<(), Error> {
    if !matches!(
        format.remove_srgb_suffix(),
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
    ) {
        return Err(render_err(format!(
            "unsupported UI overlay target format {format:?}, expected Rgba8Unorm, Bgra8Unorm, Rgba8UnormSrgb or Bgra8UnormSrgb"
        )));
    }
    let max_tex = device.limits().max_texture_dimension_2d;
    if width == 0 || height == 0 || width > max_tex || height > max_tex {
        return Err(render_err(format!(
            "UI overlay target {width}x{height} out of range 1..={max_tex}"
        )));
    }
    #[cfg(not(target_family = "wasm"))]
    if let (Some(d), Some(q)) = (device.as_core(), queue.as_core())
        && q.same_device(&d).is_err()
    {
        return Err(render_err("UI overlay queue belongs to another device"));
    }
    #[cfg(not(target_family = "wasm"))]
    if let (Some(d), Some(v)) = (device.as_core(), view.as_core())
        && v.same_device(&d).is_err()
    {
        return Err(render_err(
            "UI overlay target view belongs to another device",
        ));
    }
    let tex = view.texture();
    if tex.format() != format
        || tex.width() != width
        || tex.height() != height
        || tex.dimension() != wgpu::TextureDimension::D2
        || tex.depth_or_array_layers() != 1
        || tex.sample_count() != 1
        || tex.mip_level_count() != 1
        || !tex.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        || tex
            .usage()
            .contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT)
    {
        return Err(render_err(format!(
            "expected a single-sample, single-mip, single-layer 2D non-transient RENDER_ATTACHMENT of size {width}x{height} and format {format:?}, got {}x{} {:?} {:?}, {} samples, {} mip(s), {} layer(s), usage {:?}",
            tex.width(),
            tex.height(),
            tex.dimension(),
            tex.format(),
            tex.sample_count(),
            tex.mip_level_count(),
            tex.depth_or_array_layers(),
            tex.usage()
        )));
    }
    #[cfg(target_family = "wasm")]
    let _ = queue;
    Ok(())
}

fn validate_display_list_and_font(
    dl: &UiDisplayList,
    glyph_atlas: Option<&GlyphAtlas>,
) -> Result<(), Error> {
    match glyph_atlas {
        None => {
            if dl.font_revision != BUILTIN_FONT_REVISION || dl.font_hash != BUILTIN_FONT_HASH {
                return Err(ui_err(format!(
                    "UiDisplayList requires authored GlyphAtlas (revision={}, hash={:016x}); pass engine.glyph_atlas()",
                    dl.font_revision, dl.font_hash
                )));
            }
        }
        Some(atlas) => {
            if dl.font_revision != atlas.revision() || dl.font_hash != atlas.content_hash() {
                return Err(ui_err(format!(
                    "GlyphAtlas mismatch: display list expects (revision={}, hash={:016x}), got (revision={}, hash={:016x})",
                    dl.font_revision,
                    dl.font_hash,
                    atlas.revision(),
                    atlas.content_hash()
                )));
            }
        }
    }
    for batch in &dl.batches {
        let q_start = batch.quad_start as usize;
        let q_end = q_start
            .checked_add(batch.quad_count as usize)
            .ok_or_else(|| ui_err("UiBatch quad range overflow"))?;
        if q_end > dl.quads.len() {
            return Err(ui_err("UiBatch quad range out of bounds"));
        }
    }
    Ok(())
}

fn collect_referenced_assets(
    dl: &UiDisplayList,
    ref_images: &mut Vec<u32>,
    ref_canvases: &mut Vec<u32>,
) {
    ref_images.clear();
    ref_canvases.clear();
    for batch in &dl.batches {
        match batch.texture {
            TextureRef::Image(id) => ref_images.push(id),
            TextureRef::Canvas(id) => ref_canvases.push(id),
            TextureRef::None | TextureRef::FontAtlas => {}
        }
    }
    ref_images.sort_unstable();
    ref_images.dedup();
    ref_canvases.sort_unstable();
    ref_canvases.dedup();
}

fn validate_referenced_assets(
    assets: &UiAssets,
    ref_images: &[u32],
    ref_canvases: &[u32],
) -> Result<(), Error> {
    for &id in ref_images {
        if let Some(img) = assets.images.get(&id) {
            validate_asset_buf("Image", id, img.width, img.height, img.rgba.len())?;
        }
    }
    for &id in ref_canvases {
        if let Some(canvas) = assets.canvases.get(&id) {
            validate_asset_buf("Canvas", id, canvas.width, canvas.height, canvas.rgba.len())?;
        }
    }
    Ok(())
}

fn validate_asset_buf(
    kind: &str,
    id: u32,
    width: u32,
    height: u32,
    rgba_len: usize,
) -> Result<(), Error> {
    if width == 0 || height == 0 || width > MAX_ASSET_DIM || height > MAX_ASSET_DIM {
        return Err(ui_err(format!(
            "{kind} asset {id} dimensions {width}x{height} out of range 1..={MAX_ASSET_DIM}"
        )));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ui_err(format!("{kind} asset {id} byte length overflow")))?;
    if rgba_len != expected {
        return Err(ui_err(format!(
            "{kind} asset {id} RGBA length {rgba_len} != expected {expected} ({width}x{height}x4)"
        )));
    }
    Ok(())
}

fn resolve_raster_size(
    target_w: u32,
    target_h: u32,
    max_tex: u32,
    dl: &UiDisplayList,
    sizing: UiOverlaySizing,
) -> Result<Option<(u32, u32)>, Error> {
    let cap = MAX_RASTER_DIM.min(max_tex);
    match sizing {
        UiOverlaySizing::TargetPixels => {
            if target_w == 0 || target_h == 0 || target_w > cap || target_h > cap {
                return Err(ui_err(format!(
                    "UI overlay target dimensions {target_w}x{target_h} out of range 1..={cap}"
                )));
            }
            Ok(Some((target_w, target_h)))
        }
        UiOverlaySizing::DisplayListViewport => {
            if dl.batches.is_empty() && dl.viewport_w == 0.0 && dl.viewport_h == 0.0 {
                return Ok(None);
            }
            if !dl.viewport_w.is_finite()
                || !dl.viewport_h.is_finite()
                || dl.viewport_w <= 0.0
                || dl.viewport_h <= 0.0
            {
                return Err(ui_err(format!(
                    "UiDisplayList viewport {}x{} must be finite and > 0 for DisplayListViewport sizing",
                    dl.viewport_w, dl.viewport_h
                )));
            }
            let rw_f = dl.viewport_w.ceil();
            let rh_f = dl.viewport_h.ceil();
            if rw_f > (cap as f32) || rh_f > (cap as f32) {
                return Err(ui_err(format!(
                    "UiDisplayList viewport {}x{} exceeds maximum raster/texture dimension {cap}",
                    dl.viewport_w, dl.viewport_h
                )));
            }
            let rw = (rw_f as u32).max(1);
            let rh = (rh_f as u32).max(1);
            Ok(Some((rw, rh)))
        }
    }
}

struct PairHash {
    h1: Fnv1a64,
    h2: Fnv1a64,
}

impl PairHash {
    fn new() -> Self {
        let mut h1 = Fnv1a64::new();
        let mut h2 = Fnv1a64::new();
        h1.write_str("scrim-ui-overlay-fp-v1-a");
        h2.write_str("scrim-ui-overlay-fp-v1-b");
        Self { h1, h2 }
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.h1.write_u32(v);
        self.h2.write_u32(v.rotate_left(13) ^ 0x9e37_79b9);
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.h1.write_u64(v);
        self.h2.write_u64(v.rotate_left(29) ^ 0x517c_c1b7_2722_0a95);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.h1.write_u64(bytes.len() as u64);
        self.h1.write_bytes(bytes);
        self.h2.write_u64((bytes.len() as u64).rotate_left(7));
        for &b in bytes {
            self.h2.write_u8(b ^ 0xa5);
        }
    }

    #[inline]
    fn finish(self) -> (u64, u64) {
        (self.h1.finish(), self.h2.finish())
    }
}

fn compute_overlay_fingerprint(
    raster_w: u32,
    raster_h: u32,
    dl: &UiDisplayList,
    assets: &UiAssets,
    glyph_atlas: Option<&GlyphAtlas>,
    ref_images: &[u32],
    ref_canvases: &[u32],
) -> (u64, u64) {
    let mut h = PairHash::new();

    h.write_u32(raster_w);
    h.write_u32(raster_h);
    h.write_u64(dl.font_revision);
    h.write_u64(dl.font_hash);
    if let Some(atlas) = glyph_atlas {
        h.write_u32(1);
        h.write_u64(atlas.revision());
        h.write_u64(atlas.content_hash());
    } else {
        h.write_u32(0);
    }

    h.write_u64(dl.batches.len() as u64);
    for b in &dl.batches {
        h.write_u32(b.scissor.x.to_bits());
        h.write_u32(b.scissor.y.to_bits());
        h.write_u32(b.scissor.w.to_bits());
        h.write_u32(b.scissor.h.to_bits());
        match b.texture {
            TextureRef::None => {
                h.write_u32(0);
                h.write_u32(0);
            }
            TextureRef::FontAtlas => {
                h.write_u32(1);
                h.write_u32(0);
            }
            TextureRef::Image(id) => {
                h.write_u32(2);
                h.write_u32(id);
            }
            TextureRef::Canvas(id) => {
                h.write_u32(3);
                h.write_u32(id);
            }
        }
        h.write_u32(b.quad_start);
        h.write_u32(b.quad_count);
    }

    h.write_u64(dl.quads.len() as u64);
    for q in &dl.quads {
        h.write_u32(q.rect.x.to_bits());
        h.write_u32(q.rect.y.to_bits());
        h.write_u32(q.rect.w.to_bits());
        h.write_u32(q.rect.h.to_bits());
        for u in q.uv {
            h.write_u32(u.to_bits());
        }
        h.write_u32(u32::from_le_bytes(q.fill));
        h.write_u32(u32::from_le_bytes(q.border));
        h.write_u32(q.border_width.to_bits());
        h.write_u32(q.corner_radius.to_bits());
        h.write_u32(q.param0.to_bits());
        h.write_u32(q.param1.to_bits());
        h.write_u32(q.param2.to_bits());
        let kind_tag = match q.kind {
            QuadKind::Rect => 0u32,
            QuadKind::Glyph => 1u32,
            QuadKind::Image => 2u32,
            QuadKind::Canvas => 3u32,
            QuadKind::RadialRing => 4u32,
        };
        h.write_u32(kind_tag);
        h.write_u32(q.node.0);
    }

    h.write_u64(ref_images.len() as u64);
    for &id in ref_images {
        h.write_u32(id);
        if let Some(img) = assets.images.get(&id) {
            h.write_u32(1);
            h.write_u32(img.width);
            h.write_u32(img.height);
            h.write_bytes(&img.rgba);
        } else {
            h.write_u32(0);
        }
    }

    h.write_u64(ref_canvases.len() as u64);
    for &id in ref_canvases {
        h.write_u32(id);
        if let Some(canvas) = assets.canvases.get(&id) {
            h.write_u32(1);
            h.write_u32(canvas.width);
            h.write_u32(canvas.height);
            h.write_u64(canvas.generation);
            h.write_bytes(&canvas.rgba);
        } else {
            h.write_u32(0);
        }
    }

    h.finish()
}

#[inline]
fn srgb_u8_to_linear(b: u8) -> f32 {
    let s = f32::from(b) / 255.0;
    if s <= 0.040_45 {
        s / 12.92
    } else {
        dmath::powf((s + 0.055) / 1.055, 2.4)
    }
}

fn build_decode_lut(blend_space: UiOverlayBlendSpace) -> [f32; 256] {
    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = match blend_space {
            UiOverlayBlendSpace::LinearLight => srgb_u8_to_linear(i as u8),
            UiOverlayBlendSpace::Encoded => f32::from(i as u8) / 255.0,
        };
    }
    lut
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = dmath::clamp(c, 0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * dmath::powf(c, 1.0 / 2.4) - 0.055
    };
    let scaled = dmath::clamp(s * 255.0 + 0.5, 0.0, 255.0);
    scaled as u8
}

#[inline]
fn encode_channel_u8(c: f32, blend_space: UiOverlayBlendSpace) -> u8 {
    match blend_space {
        UiOverlayBlendSpace::LinearLight => linear_to_srgb_u8(c),
        UiOverlayBlendSpace::Encoded => {
            let scaled = dmath::clamp(dmath::clamp(c, 0.0, 1.0) * 255.0 + 0.5, 0.0, 255.0);
            scaled as u8
        }
    }
}

#[inline]
fn blend_premul_over_premul(
    dst: [u8; 4],
    src_pm: [f32; 4],
    decode_lut: &[f32; 256],
    blend_space: UiOverlayBlendSpace,
) -> [u8; 4] {
    let sa = dmath::clamp(src_pm[3], 0.0, 1.0);
    if sa <= 0.0 {
        return dst;
    }
    let inv_sa = 1.0 - sa;
    let out_a_u8 = if dst[3] == 255 {
        255
    } else {
        let da = f32::from(dst[3]) / 255.0;
        let out_a = dmath::clamp(sa + da * inv_sa, 0.0, 1.0);
        dmath::clamp(out_a * 255.0 + 0.5, 0.0, 255.0) as u8
    };
    let r = src_pm[0] + decode_lut[dst[0] as usize] * inv_sa;
    let g = src_pm[1] + decode_lut[dst[1] as usize] * inv_sa;
    let b = src_pm[2] + decode_lut[dst[2] as usize] * inv_sa;
    [
        encode_channel_u8(r, blend_space),
        encode_channel_u8(g, blend_space),
        encode_channel_u8(b, blend_space),
        out_a_u8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_u8_linear_roundtrip_is_bit_exact_for_all_256_values() {
        let lut = build_decode_lut(UiOverlayBlendSpace::LinearLight);
        let enc = build_decode_lut(UiOverlayBlendSpace::Encoded);
        for b in 0u8..=255 {
            assert_eq!(
                encode_channel_u8(lut[b as usize], UiOverlayBlendSpace::LinearLight),
                b,
                "sRGB u8 -> linear -> u8 round-trip drifted at {b}"
            );
            assert_eq!(
                encode_channel_u8(enc[b as usize], UiOverlayBlendSpace::Encoded),
                b,
                "encoded u8 -> f32 -> u8 round-trip drifted at {b}"
            );
        }
    }

    #[cfg(feature = "window")]
    #[test]
    fn render_overlay_and_engine_overlay_composite_authored_glyph_atlas_across_all_4_formats() {
        use scrim_core::glam::Vec3;
        use scrim_core::{App, Config};
        use scrim_render::{
            AdapterSummary, BackendPref, Camera, Frame, Instance, Material, Primitive,
            RenderConfig, Renderer,
        };
        use scrim_ui::{
            GlyphAtlasDesc, GlyphMetrics, Layout, NodeId, SizeSpec, UiNode, UiTheme, WidgetKind,
        };
        use std::collections::BTreeMap;

        // Request a headless Vulkan/Metal/DX12 device with Scrim's downlevel limits.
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
            label: Some("ui-overlay-unit-test-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("device");
        let summary = AdapterSummary::from(device.adapter_info());

        // Synthetic proportional R8 glyph atlas (`i` narrow, `W` wide, `•` distinct).
        let mut bytes = vec![0u8; 32 * 16];
        // Glyph 0 (fallback `?`): 6x8 solid box at (0, 0)
        for y in 0..8 {
            for x in 0..6 {
                bytes[y * 32 + x] = 200;
            }
        }
        // Glyph 1 (`i`): 2x8 stem at (8, 0) with soft 140 top dot
        for y in 0..8 {
            bytes[y * 32 + 8] = if y == 0 { 140 } else { 255 };
            bytes[y * 32 + 9] = if y == 0 { 140 } else { 255 };
        }
        // Glyph 2 (`W`): 10x8 block at (12, 0) with translucent edge column
        for y in 0..8 {
            for x in 12..22 {
                bytes[y * 32 + x] = if x == 12 || x == 21 { 160 } else { 255 };
            }
        }
        // Glyph 3 (`•`): 4x4 diamond at (24, 2)
        for y in 2..6 {
            for x in 24..28 {
                bytes[y * 32 + x] = 220;
            }
        }
        let mut cmap = BTreeMap::new();
        cmap.insert('?', 0);
        cmap.insert('i', 1);
        cmap.insert('W', 2);
        cmap.insert('•', 3);
        let atlas = GlyphAtlas::new(GlyphAtlasDesc {
            revision: 1,
            width: 32,
            height: 16,
            line_height_px: 12.0,
            baseline_px: 9.0,
            base_scale: 1.25,
            fallback_glyph_id: 0,
            glyphs: vec![
                GlyphMetrics::from_atlas_rect(0, [0, 0, 6, 8], 7.0, 0.0, 8.0),
                GlyphMetrics::from_atlas_rect(1, [8, 0, 2, 8], 4.0, 1.0, 8.0),
                GlyphMetrics::from_atlas_rect(2, [12, 0, 10, 8], 12.0, 0.0, 8.0),
                GlyphMetrics::from_atlas_rect(3, [24, 2, 4, 4], 6.0, 1.0, 6.0),
            ],
            cmap,
            bytes,
        })
        .unwrap();

        let (w, h) = (128u32, 96u32);
        let mut ui = UiEngine::new(w as f32, h as f32, UiTheme::default()).unwrap();
        ui.set_glyph_atlas(Some(atlas));
        let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root.key = "root".to_string();
        root.layout = Layout::Column;
        root.width = SizeSpec::Fixed(w as f32);
        root.height = SizeSpec::Fixed(h as f32);
        root.padding = [6.0; 4];
        root.bg = Some([0, 0, 0, 0]);
        let root_id = ui.tree.add_node(None, root).unwrap();

        let mut panel = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
        panel.key = "panel".to_string();
        panel.layout = Layout::Column;
        panel.width = SizeSpec::Fixed(92.0);
        panel.padding = [4.0; 4];
        panel.bg = Some([22, 30, 44, 196]);
        let panel_id = ui.tree.add_node(Some(root_id), panel).unwrap();

        let mut lbl = UiNode::new(
            NodeId(0),
            Some(panel_id),
            WidgetKind::Label {
                text: "iiii•WWWW".to_string(),
                scale: 1,
                wrap: true,
            },
        );
        lbl.key = "lbl".to_string();
        lbl.fg = Some([244, 236, 210, 255]);
        ui.tree.add_node(Some(panel_id), lbl).unwrap();
        ui.update().unwrap();

        let mut app = App::new();
        app.tick_hz = 60;
        let sim = app.build(&Config::default()).unwrap();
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
            Primitive::cube(0.6, 0.6, 0.6),
            Vec3::new(0.0, 0.5, 0.0),
            Material {
                albedo: [0.35, 0.45, 0.65, 1.0],
                roughness: 0.5,
                ..Material::default()
            },
        ));

        let readback = |tex: &wgpu::Texture, fmt: wgpu::TextureFormat| -> Vec<u8> {
            let unpadded = w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded = unpadded.div_ceil(align) * align;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ui-overlay-unit-readback"),
                size: u64::from(padded) * u64::from(h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_texture_to_buffer(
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
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(std::iter::once(enc.finish()));
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().unwrap();
            let mapped = slice.get_mapped_range().unwrap();
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            let is_bgra = matches!(
                fmt,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            );
            for row in 0..h as usize {
                let row_slice =
                    &mapped[row * padded as usize..row * padded as usize + unpadded as usize];
                if is_bgra {
                    for px in row_slice.as_chunks::<4>().0 {
                        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                    }
                } else {
                    out.extend_from_slice(row_slice);
                }
            }
            drop(mapped);
            staging.unmap();
            out
        };

        let mut overlay = UiOverlayRenderer::new();
        for format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        ] {
            let mut renderer = Renderer::from_device(
                device.clone(),
                queue.clone(),
                summary.clone(),
                format,
                RenderConfig {
                    width: w,
                    height: h,
                    shadow_size: 256,
                    backend: BackendPref::Auto,
                },
            )
            .unwrap();

            let make_tex = |label: &str| {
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
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };

            let base_tex = make_tex("base");
            let base_view = base_tex.create_view(&wgpu::TextureViewDescriptor::default());
            renderer.render_to_view(&frame, &base_view, w, h).unwrap();
            let base_px = readback(&base_tex, format);

            let ov_tex = make_tex("ov");
            let ov_view = ov_tex.create_view(&wgpu::TextureViewDescriptor::default());
            renderer.render_to_view(&frame, &ov_view, w, h).unwrap();
            let ctx = OverlayContext {
                device: &device,
                queue: &queue,
                view: &ov_view,
                format,
                width: w,
                height: h,
                sim: &sim,
            };
            let st1 = overlay.render_engine_overlay(&ctx, &ui).unwrap();
            assert!(st1.drew_pass);
            assert_eq!((st1.raster_width, st1.raster_height), (w, h));
            let ov_px = readback(&ov_tex, format);

            // Second draw on same format & unchanged UI must be a GPU cache hit (`uploaded == false`)
            // and produce bit-identical output when drawn over a fresh scene copy!
            let ov_tex2 = make_tex("ov2");
            let ov_view2 = ov_tex2.create_view(&wgpu::TextureViewDescriptor::default());
            renderer.render_to_view(&frame, &ov_view2, w, h).unwrap();
            let ctx2 = OverlayContext {
                device: &device,
                queue: &queue,
                view: &ov_view2,
                format,
                width: w,
                height: h,
                sim: &sim,
            };
            let st2 = overlay
                .render_overlay(&ctx2, ui.display_list(), &ui.assets, ui.glyph_atlas())
                .unwrap();
            assert!(
                !st2.uploaded,
                "unchanged UI must hit upload cache ({format:?})"
            );
            assert!(st2.drew_pass);
            let ov_px2 = readback(&ov_tex2, format);
            assert_eq!(ov_px, ov_px2);

            // Verify non-vacuous visible HUD change and exact match with CPU composite across
            // ALL 4 formats (`LinearLight` on `*UnormSrgb`, `Encoded` on `*Unorm`).
            let changed_px = ov_px
                .as_chunks::<4>()
                .0
                .iter()
                .zip(base_px.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                changed_px > 500,
                "HUD overlay must visibly modify pixels on {format:?}, got {changed_px}"
            );

            let blend_space = if format.has_srgb_suffix() {
                UiOverlayBlendSpace::LinearLight
            } else {
                UiOverlayBlendSpace::Encoded
            };
            let base_img = RenderedImage::new(w, h, base_px).unwrap();
            let cpu_comp = composite_engine_on_image_in_space(
                &base_img,
                &ui,
                UiOverlayConfig::default(),
                blend_space,
            )
            .unwrap();
            let max_diff = cpu_comp
                .rgba()
                .iter()
                .zip(ov_px.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 2,
                "OverlayContext GPU composite must match CPU composite ({blend_space:?}) within 2 LSB on {format:?}, got {max_diff}"
            );
        }
    }
}
