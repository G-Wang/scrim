//! Headless and caller-supplied target `wgpu` PBR/lit renderer (`Renderer`, `RenderConfig`,
//! `BackendPref`, `AdapterSummary`).
//!
//! Operates completely without a window or display server — works identically
//! on Lavapipe software Vulkan (CI / containers), NVIDIA/AMD hardware Vulkan,
//! Metal, and DX12, with zero process-wide mutable globals.

use crate::image::RenderedImage;
#[cfg(test)]
use crate::ir::Primitive;
use crate::ir::{Camera, Frame, Instance, PreparedFrame, render_err};
#[cfg(test)]
use crate::mesh::{Aabb, MeshData, SkinInfluence, Vertex, generate_primitive};
#[cfg(test)]
use bytemuck::Zeroable;
use scrim_core::Error;
#[cfg(test)]
use scrim_core::glam::{Mat4, Vec3};
#[cfg(test)]
use scrim_math::dmath;
use std::collections::BTreeMap;
#[cfg(test)]
use std::collections::BTreeSet;
#[cfg(test)]
use std::sync::mpsc;
#[cfg(not(target_family = "wasm"))]
use wgpu::wgc::resource::ParentDevice;

mod area_light;
#[cfg(test)]
mod area_light_tests;
#[cfg(test)]
mod atmosphere_tests;
#[cfg(test)]
mod billboard_tests;
mod config;
mod depth_priming;
mod frustum;
#[cfg(test)]
mod frustum_tests;
mod gpu;
mod highlight;
#[cfg(test)]
mod highlight_tests;
#[cfg(test)]
mod horizon_ring_tests;
#[cfg(test)]
mod light_filter_tests;
mod mesh_cache;
#[cfg(test)]
mod mesh_cache_tests;
mod msaa;
#[cfg(test)]
mod msaa_tests;
mod passes;
#[cfg(test)]
mod pbr_material_tests;
mod pick;
#[cfg(test)]
mod pick_tests;
mod pipelines;
mod planar_reflection;
#[cfg(test)]
mod planar_reflection_tests;
mod point_shadow;
#[cfg(test)]
mod point_shadow_tests;
mod post_fx;
#[cfg(test)]
mod post_fx_tests;
#[cfg(test)]
mod pr4a_tests;
mod reflection_probe;
#[cfg(test)]
mod reflection_probe_tests;
#[cfg(test)]
mod refraction_tests;
mod shadow;
mod skin;
#[cfg(test)]
mod skin_tests;
#[cfg(test)]
mod surface_field_tests;
mod surface_shader;
mod surface_shader_splice;
#[cfg(test)]
mod surface_shader_tests;
mod texture;
#[cfg(test)]
mod texture_tests;
mod timing;
#[cfg(test)]
mod timing_tests;
mod warm;
#[cfg(test)]
mod warm_tests;

pub use config::{
    AdapterSummary, BackendPref, BuiltInPassSetupCounts, BuiltInPassSetupTimings, FramePacer,
    FrameRenderStats, FrameRenderingTelemetry, MAX_CACHED_PRIMITIVES, MAX_CUSTOM_MESH_FRAME_BYTES,
    MAX_DIMENSION, MAX_IN_FLIGHT_FRAMES, MIN_SHADOW_SIZE, PassWarmStats, RenderConfig,
    SunShadowSplitDiagnostics, SurfaceShaderWarmStats, ViewRenderStats, ViewShadowDiagnostics,
};
pub use mesh_cache::{MAX_CACHED_CUSTOM_MESHES, MAX_CUSTOM_MESH_CACHE_BYTES};
pub use pick::PixelHit;
pub use surface_shader::{
    MAX_SURFACE_SHADER_CACHE_MODULES, MAX_SURFACE_SHADER_CACHE_PIPELINES,
    MAX_SURFACE_SHADER_MISS_DIAGNOSTICS, SurfaceShaderBlend, SurfaceShaderMissReport,
    SurfaceShaderPipelineMiss, SurfaceShaderTarget,
};
pub use texture::{MAX_CACHED_TEXTURES, MAX_TEXTURE_CACHE_BYTES};
pub use timing::{
    CpuTimingBreakdown, FrameTimingReport, GpuPassTiming, GpuTimingReport, GpuTimingStatus,
};

#[cfg(test)]
use config::PacerQueue;
use config::compute_frame_rendering_telemetry;
use gpu::{
    FrameUniformsGpu, GpuMesh, InstanceGpu, LIGHT_VIEW_PROJ_OFFSET, RunEmitter,
    SurfacePipelineResolver, build_frame_uniforms, build_instance_gpu, compute_camera_basis,
    diff_instance_span, needs_world_overflow_check, primitive_cache_key, resolve_sun_light_filter,
    resolve_surface_field, resolve_surface_field_uniforms, upload_lightmap_uv_vb, upload_mesh,
    upload_skin_vb,
};
#[cfg(test)]
use pipelines::{request_adapter, required_limits, should_label_passes};
use shadow::{
    DrawItem, NearCascadePlan, ShadowDrawRange, SunShadowProjection, build_near_cascade_projection,
    build_sun_shadow_projection, collect_shadow_runs, cull_shadow_runs_into, cull_view_instances,
    filter_shadow_runs_for_light, same_shadow_run,
};
#[cfg(test)]
use shadow::{build_light_view_proj, shadow_caster_aabb};

/// PBR/lit `wgpu` renderer with bounded per-instance mesh caching,
/// 2-pass opaque + back-to-front translucent rendering, and zero process-wide mutable globals.
pub struct Renderer {
    cfg: RenderConfig,
    adapter_summary: AdapterSummary,
    label_passes: bool,
    priming: depth_priming::Priming,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene_shader: wgpu::ShaderModule,
    shadow_mask_shader: wgpu::ShaderModule,
    frame_bgl: wgpu::BindGroupLayout,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_bind_group: wgpu::BindGroup,
    refraction_shadow_bind_group: Option<wgpu::BindGroup>,
    sky_pl: wgpu::PipelineLayout,
    main_pl: wgpu::PipelineLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_mask_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    transparent_translucent_pipeline: Option<wgpu::RenderPipeline>,
    msaa_sdr: Option<msaa::MsaaSdrPipelines>,
    uniform_buf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    inst_buf_cap: usize,
    inst_shadow: Vec<InstanceGpu>,
    frame_bg: wgpu::BindGroup,
    target_format: wgpu::TextureFormat,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    shadow_view: wgpu::TextureView,
    shadow_atlas_dims: [u32; 2],
    sun_cascade_vp_staging_buf: Option<wgpu::Buffer>,
    shadow_sampler: wgpu::Sampler,
    pbr_lut_view: wgpu::TextureView,
    area_light_uniform_buf: wgpu::Buffer,
    area_light_active_last_frame: bool,
    point_shadow_fallback_view: wgpu::TextureView,
    point_shadow_uniform_buf: wgpu::Buffer,
    point_shadow_atlas: Option<point_shadow::PointShadowAtlas>,
    point_shadow_active_last_frame: bool,
    planar_refl_fallback_view: wgpu::TextureView,
    planar_reflection: Option<planar_reflection::PlanarReflectionState>,
    reflection_probe_fallback_view: wgpu::TextureView,
    reflection_probe_cache: Option<reflection_probe::ReflectionProbeGpuCache>,
    bound_sun_filter_upload_id: Option<u64>,
    bound_surface_field_upload_id: Option<u64>,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
    primitive_cache: BTreeMap<String, GpuMesh>,
    custom_mesh_cache: mesh_cache::CustomMeshCache,
    #[cfg(test)]
    pub(crate) passes: PassCounts,
    textures: texture::TextureCache,
    hdr_caps: post_fx::HdrCaps,
    hdr: Option<post_fx::HdrState>,
    msaa_caps: msaa::MsaaCaps,
    msaa: Option<msaa::MsaaState>,
    skin_bgl: Option<wgpu::BindGroupLayout>,
    skin: Option<skin::SkinState>,
    surface_shaders: surface_shader::SurfaceShaderCache,
    highlight: Option<highlight::Highlight>,
    last_stats: Option<FrameRenderStats>,
    last_shadow_diagnostics: Vec<ViewShadowDiagnostics>,
    last_surface_shader_misses: Option<SurfaceShaderMissReport>,
    timing: timing::TimingState,
    pick: Option<pick::PickState>,
}

#[cfg(test)]
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct PassCounts {
    pub(crate) mesh_uploads: usize,
    pub(crate) instance_uploads: usize,
    pub(crate) skin_uploads: usize,
    pub(crate) highlight_passes: usize,
    pub(crate) msaa_depth_resolves: usize,
    pub(crate) shadows: usize,
    pub(crate) shadow_draws: usize,
    pub(crate) main_draws: usize,
    pub(crate) views: usize,
}

impl Renderer {
    #[cfg(test)]
    pub(crate) fn surface_shader_cache_stats(&self) -> (usize, usize, usize, usize) {
        self.surface_shaders.stats()
    }

    #[cfg(test)]
    pub(crate) fn set_surface_shader_miss_diagnostics_cap_for_test(&mut self, max_entries: usize) {
        self.surface_shaders
            .set_miss_diagnostics_cap_for_test(max_entries);
    }

    #[cfg(test)]
    pub(crate) fn last_compiled_surface_module_keys(&self) -> &[([u64; 2], u64)] {
        self.surface_shaders.last_compiled_module_keys()
    }

    #[cfg(test)]
    pub(crate) fn set_surface_shader_cache_caps_for_test(
        &mut self,
        max_pipelines: usize,
        max_modules: usize,
    ) {
        self.surface_shaders
            .set_caps_for_test(max_pipelines, max_modules);
    }

    /// Returns the active renderer configuration.
    #[inline]
    pub fn config(&self) -> RenderConfig {
        self.cfg
    }

    /// Returns the `wgpu::Device` owned by this renderer.
    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns the `wgpu::Queue` paired with [`Self::device`].
    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Returns the target `wgpu::TextureFormat` this renderer's pipelines are compiled for.
    #[inline]
    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Returns metadata describing the selected GPU or software adapter.
    #[inline]
    pub fn adapter_summary(&self) -> &AdapterSummary {
        &self.adapter_summary
    }

    /// Returns `true` when this device supports the opt-in linear HDR (`Rgba16Float`)
    /// and sampleable `Depth32Float` post-FX pipeline (`PostFxConfig::hdr_pipeline`).
    #[inline]
    pub fn hdr_supported(&self) -> bool {
        self.hdr_caps.supported
    }

    /// Returns the human-readable reason why the opt-in linear HDR pipeline is unavailable
    /// on this device, or `None` when HDR is supported.
    #[inline]
    pub fn hdr_fallback_reason(&self) -> Option<&'static str> {
        (!self.hdr_caps.supported).then_some(self.hdr_caps.reason)
    }

    /// Returns `true` when this device supports opt-in 4× hardware MSAA (`PostFxConfig::msaa_samples = 4`)
    /// on the selected path (`hdr_pipeline == true` for linear `Rgba16Float`, `false` for SDR target).
    #[inline]
    pub fn msaa_4x_supported(&self, hdr_pipeline: bool) -> bool {
        (!hdr_pipeline || self.hdr_caps.supported) && self.msaa_caps.supported(hdr_pipeline)
    }

    /// Returns the human-readable reason why 4× hardware MSAA is unavailable on the selected path,
    /// or `None` when supported.
    #[inline]
    pub fn msaa_4x_fallback_reason(&self, hdr_pipeline: bool) -> Option<&'static str> {
        if hdr_pipeline && !self.hdr_caps.supported {
            Some(self.hdr_caps.reason)
        } else {
            self.msaa_caps.fallback_reason(hdr_pipeline)
        }
    }

    /// Computes active-path and fallback rendering telemetry for `frame` on this [`Renderer`],
    /// matching the live GPU pass and shader execution predicates 1:1.
    ///
    /// Note: `planar_reflection_width` and `planar_reflection_height` are computed from this
    /// renderer's configured capture dimensions (`self.config()`); `render_to_view` and
    /// `MultiviewCapture` scale from their own target dimensions.
    ///
    /// Clean-room Rust design adapted from the per-frame `"rendering"` telemetry block in
    /// `georgevibing/raysynapse` (`docs/agent-json.md`, MIT License,
    /// Copyright (c) 2026 georgevibing and contributors, commit `c28623ab58b2402c139b2c2873ba525537c9f0d1`).
    pub fn frame_rendering_telemetry(&self, frame: &Frame) -> FrameRenderingTelemetry {
        compute_frame_rendering_telemetry(
            &self.adapter_summary.backend,
            self.hdr_caps,
            self.msaa_caps,
            self.device.limits().max_texture_dimension_2d,
            self.cfg.width,
            self.cfg.height,
            frame,
        )
    }

    /// Returns the per-view and aggregate draw/upload counts for the most recent completed
    /// [`Renderer::render`], [`Renderer::render_to_view`], or [`crate::MultiviewCapture::capture_frame`] call.
    ///
    /// Returns `None` before the first completed render. Counts reset on every successful
    /// render and remain unchanged if a subsequent frame is rejected before completion.
    #[inline]
    pub fn last_render_stats(&self) -> Option<&FrameRenderStats> {
        self.last_stats.as_ref()
    }

    /// Returns the per-view directional shadow cascade diagnostics for the most recent completed
    /// [`Renderer::render`], [`Renderer::render_to_view`], or [`crate::MultiviewCapture::capture_frame`] call.
    ///
    /// Returns an empty slice before the first completed render. Diagnostics reset on every
    /// successful render, remain unchanged if a subsequent frame is rejected before completion,
    /// and never enter [`Frame::ir_hash`] or simulation hashes.
    #[inline]
    pub fn last_shadow_diagnostics(&self) -> &[ViewShadowDiagnostics] {
        &self.last_shadow_diagnostics
    }

    /// Returns bounded attribution details for `SurfaceShader` module and pipeline cache misses
    /// on the most recent completed [`Renderer::render`], [`Renderer::render_prepared`],
    /// [`Renderer::render_to_view`], [`Renderer::render_to_view_prepared`],
    /// [`Renderer::render_to_view_paced`], [`Renderer::render_to_view_prepared_paced`], or
    /// [`crate::MultiviewCapture::capture_frame`] call.
    ///
    /// Returns `None` before the first completed render. Warm frames record an empty report
    /// (`is_empty() == true`) with zero heap allocation. The report resets on every successful
    /// render, remains unchanged if a subsequent frame is rejected before completion (if a
    /// failure occurs after pipeline commit during queue submission or readback, the previous
    /// report stays intact and already-committed pipelines will not miss again on retry) or
    /// during [`Self::warm_surface_shaders`], [`Self::warm_surface_shaders_prepared`],
    /// [`Self::warm_passes`], [`Self::warm_passes_prepared`], [`Self::warm_passes_for_size`],
    /// [`Self::warm_passes_for_size_prepared`], [`Self::bake_reflection_probe`], or
    /// `pick_visible_instance*`, and never enters [`Frame::ir_hash`] or simulation hashes.
    #[inline]
    pub fn last_surface_shader_misses(&self) -> Option<&SurfaceShaderMissReport> {
        self.last_surface_shader_misses.as_ref()
    }

    /// Enables or disables opt-in CPU preparation and optional GPU pass timing collection.
    ///
    /// Disabled by default (`false`), performing zero clock syscalls and zero GPU timestamp
    /// query allocations when off. Timing data is strictly isolated from [`FrameRenderStats`],
    /// [`Frame::ir_hash`], and simulation hashes.
    #[inline]
    pub fn set_timing_enabled(&mut self, enabled: bool) {
        self.timing.set_enabled(enabled);
    }

    /// Returns `true` when opt-in CPU/GPU frame timing collection is active.
    #[inline]
    pub fn timing_enabled(&self) -> bool {
        self.timing.enabled
    }

    /// Sets optional host benchmark context metadata (`warmup_frames`, `frames_in_flight_policy`)
    /// stamped into subsequent [`FrameTimingReport`] snapshots.
    #[inline]
    pub fn set_timing_context(&mut self, warmup_frames: u32, frames_in_flight_policy: Option<u32>) {
        self.timing
            .set_context(warmup_frames, frames_in_flight_policy);
    }

    /// Returns `true` when this device exposes valid `wgpu::Features::TIMESTAMP_QUERY` support.
    #[inline]
    pub fn gpu_timestamps_supported(&self) -> bool {
        self.timing.gpu_supported
    }

    /// Returns the CPU preparation breakdown and latest GPU pass timing report for the most
    /// recent completed timed render, or `None` if no timed frame has completed yet.
    ///
    /// Preserves the prior report if a subsequent frame fails validation or rendering,
    /// or after calling [`Self::set_timing_enabled`]`(false)`.
    #[inline]
    pub fn last_frame_timing(&self) -> Option<&FrameTimingReport> {
        self.timing.last_report.as_ref()
    }

    /// Non-blockingly harvests any completed GPU pass timestamp reports from prior submissions
    /// (`device.poll(PollType::Poll)`) and drains all buffered reports in monotonic
    /// `(frame_seq, view_index)` order.
    ///
    /// Completed samples harvested internally during [`Self::render`], [`Self::render_prepared`],
    /// [`Self::render_to_view`], [`Self::render_to_view_prepared`], [`Self::render_to_view_paced`],
    /// [`Self::render_to_view_prepared_paced`], and [`crate::MultiviewCapture::capture_frame`] are
    /// retained in a bounded queue (up to 64 reports, evicting the oldest by
    /// `(frame_seq, view_index)` on overflow) so callers correlating per-frame submissions never
    /// lose reports to internal slot recycling, while [`Self::last_frame_timing`] continues
    /// exposing the newest snapshot independently. Both queued reports and still-in-flight slots
    /// remain drainable after calling [`Self::set_timing_enabled`]`(false)`. On Metal an initial
    /// poll may submit a deferred counter resolve; continue polling to collect its mapped result.
    /// Never blocks or waits synchronously for the GPU.
    pub fn poll_gpu_timings(&mut self) -> Vec<GpuTimingReport> {
        self.timing.drain_gpu_timings(&self.device)
    }

    /// Returns the cumulative number of completed GPU timing reports evicted (oldest by
    /// `(frame_seq, view_index)`) from the bounded [`Self::poll_gpu_timings`] queue because the
    /// caller did not drain it before the 64-report cap filled.
    #[inline]
    pub fn gpu_timing_dropped_count(&self) -> u64 {
        self.timing.dropped_queue_reports
    }

    /// Returns the cumulative number of timed view submissions whose GPU pass timestamps were
    /// skipped because all `4` in-flight GPU timestamp query slots
    /// (`MAX_IN_FLIGHT_GPU_TIMING_SLOTS`) were still occupied at submission time (non-blocking
    /// backpressure; rendered output is unaffected).
    #[inline]
    pub fn gpu_timing_skipped_count(&self) -> u64 {
        self.timing.skipped_slot_exhaustions
    }

    /// Only the single-view offline clip exporter needs to drain each sample.
    /// This runs after synchronous pixel readback, outside the measured frame.
    #[cfg(feature = "cli")]
    pub(crate) fn clip_timing(&mut self) -> Result<Option<FrameTimingReport>, Error> {
        let Some(mut report) = self.last_frame_timing().cloned() else {
            return Ok(None);
        };
        let seq = report.frame_seq;
        let matches = |gpu: &GpuTimingReport| {
            gpu.frame_seq == Some(seq)
                && gpu.view_index == Some(0)
                && gpu.status != GpuTimingStatus::Pending
        };
        if !self.gpu_timestamps_supported() || matches(&report.gpu) {
            if self.gpu_timestamps_supported() {
                let _ = self.poll_gpu_timings();
            }
            return Ok(Some(report));
        }
        // Metal can require two polls, one for the draw and one for its resolve.
        for _ in 0..2 {
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| {
                    render_err(format!("wgpu device poll failed during clip timing: {e}"))
                })?;
            if let Some(gpu) = self.poll_gpu_timings().into_iter().find(matches) {
                report.gpu = gpu;
                return Ok(Some(report));
            }
        }
        report.gpu = GpuTimingReport {
            frame_seq: Some(seq),
            view_index: Some(0),
            ..GpuTimingReport::unavailable("no matching GPU sample after clip readback")
        };
        Ok(Some(report))
    }

    /// Returns the number of cached procedural GPU meshes currently retained.
    #[inline]
    pub fn cached_primitive_count(&self) -> usize {
        self.primitive_cache.len()
    }

    /// Returns the number of cached custom GPU meshes currently retained.
    #[inline]
    pub fn cached_custom_mesh_count(&self) -> usize {
        self.custom_mesh_cache.len()
    }

    /// Returns the total resident GPU bytes currently retained by the custom mesh cache.
    #[inline]
    pub fn cached_custom_mesh_bytes(&self) -> u64 {
        self.custom_mesh_cache.bytes()
    }

    /// Pre-compiles and caches every `SurfaceShader` WGSL module and render pipeline
    /// variant referenced by `frame` without submitting a GPU render pass, polling the
    /// queue, or mutating [`Self::last_render_stats`], [`Self::last_shadow_diagnostics`],
    /// [`Self::last_surface_shader_misses`], or [`Self::last_frame_timing`].
    ///
    /// Uses the exact same variant key selection as [`Self::render`] and
    /// [`Self::render_to_view`] across HDR/SDR target format, opaque/translucent/
    /// transparent-background blend mode, static/skinned vertex layout, Pass 0r
    /// mirrored planar-reflection winding, and main-pass `sample_count` (`1×` vs `4×` MSAA).
    ///
    /// Build a single representative `Frame` containing dummy instances covering every
    /// `(surface_shader, blend/opacity, skinned, planar_reflection, sample_count)` combination your
    /// scene uses (within [`crate::MAX_FRAME_SURFACE_SHADERS`] per call; call repeatedly
    /// if warming more distinct shaders across passes) and pass it here before frame 0
    /// so subsequent live frames hit `0` module and pipeline misses. Up to
    /// [`MAX_SURFACE_SHADER_CACHE_PIPELINES`] (`64`) compiled pipelines remain resident
    /// without recompiling evicted [`MAX_SURFACE_SHADER_CACHE_MODULES`] (`32`) shader
    /// modules (requesting a brand-new variant for a shader whose module was evicted
    /// past `32` distinct shaders recompiles its module on demand). Note that
    /// [`Self::bake_reflection_probe`] selects HDR iff `hdr_caps.supported &&
    /// hdr_caps.copy_src_hdr` (otherwise SDR), so warming a frame whose `hdr_pipeline`
    /// flag differs from the probe-bake target warms main passes rather than probe-bake
    /// variants.
    ///
    /// On validation or WGSL compilation failure, returns `Err` (`E-RENDER`) with
    /// snippet-relative line/column diagnostics without mutating the existing cache.
    pub fn warm_surface_shaders(&mut self, frame: &Frame) -> Result<SurfaceShaderWarmStats, Error> {
        frame.validate()?;
        self.warm_surface_shaders_inner(frame)
    }

    /// Like [`Self::warm_surface_shaders`], reusing an already-validated [`PreparedFrame`].
    pub fn warm_surface_shaders_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
    ) -> Result<SurfaceShaderWarmStats, Error> {
        self.warm_surface_shaders_inner(prepared.frame())
    }

    /// Pre-compiles built-in pass pipelines and allocates/resizes built-in pass render
    /// targets required by `frame` at this renderer's configured dimensions
    /// (`self.config().width × self.config().height`, locked `self.target_format()`).
    ///
    /// Covers every lazy built-in pass family without conflating custom `SurfaceShader`
    /// counters: linear HDR + post-FX (`HdrState`, bloom pyramid, SSGI), optional
    /// camera and mirror depth priming pipelines, HDR Pass 1b
    /// screen-space refraction targets, horizontal planar reflections (`PlanarReflectionState`
    /// and optional roughness filter-mip blur pipeline), 2-split directional sun shadow CSM
    /// atlas, point-light cube shadow atlas, built-in skinned render pipelines, SDR
    /// `transparent_background` translucent pipeline, SDR depth resize/upgrade,
    /// occluded-highlight pipelines/depth target, and 4× hardware MSAA pipelines and
    /// color/depth/resolve targets.
    ///
    /// Uses the exact same pipeline keys, target dimensions, and bind-group refresh rules as
    /// [`Self::render`] and [`Self::render_to_view`] (evaluating 2-split CSM sizing for
    /// `frame.camera`; `MultiviewCapture` cameras that separately activate Split 0 when
    /// `frame.camera` falls back still resize the sun shadow atlas on first capture):
    /// - Never steps any simulation, submits GPU draw passes, uploads frame meshes/textures/uniforms,
    ///   advances `frame_seq`, or mutates [`Self::last_render_stats`],
    ///   [`Self::last_shadow_diagnostics`], [`Self::last_surface_shader_misses`], or
    ///   [`Self::last_frame_timing`].
    /// - A second identical call is an exact no-op (`stats.is_noop() == true`).
    /// - Calling [`Self::warm_passes_for_size`] with new dimensions resizes only
    ///   size-dependent targets (`stats.total_pipelines_built() == 0`).
    /// - Validates `frame` (`PreparedFrame::prepare`), target dimensions, pipeline mode, and
    ///   built-in pass limits atomically before mutating any GPU state.
    ///
    /// Pair with [`Self::warm_surface_shaders`] inside a desktop runner's
    /// `with_renderer_init(|renderer, sim| ...)` hook so frame 0 executes with zero
    /// first-use built-in pass setup and zero custom shader misses.
    pub fn warm_passes(&mut self, frame: &Frame) -> Result<PassWarmStats, Error> {
        let prepared = PreparedFrame::prepare(frame)?;
        self.warm_passes_for_size_inner(&prepared, self.cfg.width, self.cfg.height)
    }

    /// Like [`Self::warm_passes`], reusing an already-validated [`PreparedFrame`].
    pub fn warm_passes_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
    ) -> Result<PassWarmStats, Error> {
        self.warm_passes_for_size_inner(prepared, self.cfg.width, self.cfg.height)
    }

    /// Like [`Self::warm_passes`], preparing built-in pass targets for an explicit
    /// host target size `(width, height)` (such as a [`Self::render_to_view`] swapchain
    /// dimension that differs from [`Self::config`]).
    pub fn warm_passes_for_size(
        &mut self,
        frame: &Frame,
        width: u32,
        height: u32,
    ) -> Result<PassWarmStats, Error> {
        let prepared = PreparedFrame::prepare(frame)?;
        self.warm_passes_for_size_inner(&prepared, width, height)
    }

    /// Like [`Self::warm_passes_for_size`], reusing an already-validated [`PreparedFrame`].
    pub fn warm_passes_for_size_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
        width: u32,
        height: u32,
    ) -> Result<PassWarmStats, Error> {
        self.warm_passes_for_size_inner(prepared, width, height)
    }

    /// Submit shadow, sky and scene passes to a host-owned target without polling
    /// or reading pixels back. After submission the host can draw overlays or present.
    ///
    /// Pass the default view of a single-layer, single-mip, single-sample 2D render
    /// attachment from the same device, in the renderer's original target format.
    /// Reinterpreted formats, dimension overrides (e.g. `D2Array`), restricted view
    /// usages and transient views are unsupported. The texture metadata does not
    /// expose view overrides, so use a default view.
    /// The host must keep the target live through submission. Only the native core
    /// backend exposes the owning device for cross-device validation.
    pub fn render_to_view(
        &mut self,
        frame: &Frame,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<(), Error> {
        self.render_to_view_paced(frame, target, width, height)?;
        Ok(())
    }

    /// Like [`Self::render_to_view`], reusing the prepared frame's validation
    /// and pose bounds. Device and target checks still run on every call.
    pub fn render_to_view_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<(), Error> {
        self.render_to_view_prepared_paced(prepared, target, width, height)?;
        Ok(())
    }

    /// Submit shadow, sky and scene passes to a host-owned target and return the
    /// queue's optional [`wgpu::SubmissionIndex`] for bounded frame pacing without
    /// flushing the whole queue or reading pixels back.
    ///
    /// Returns `Ok(Some(index))` on native `wgpu-core` backends and `Ok(None)` when
    /// the active backend (such as WebGPU) does not expose submission indices. On any
    /// validation or preparation error before submission — or when a native `wgpu-core`
    /// backend rejects the submission and returns `None` (for example, a destroyed host
    /// texture) — returns `Err` (`E-RENDER`) without leaking a submission index from a
    /// previous frame.
    ///
    /// Pair with [`FramePacer`] to bound concurrent work on the GPU:
    ///
    /// ```no_run
    /// # use scrim_render::{Frame, FramePacer, Renderer};
    /// # fn pace_loop(
    /// #     renderer: &mut Renderer,
    /// #     device: &wgpu::Device,
    /// #     target: &wgpu::TextureView,
    /// #     frames: &[Frame],
    /// #     width: u32,
    /// #     height: u32,
    /// # ) -> Result<(), scrim_core::Error> {
    /// let mut pacer = FramePacer::new(2)?;
    /// for frame in frames {
    ///     let sub = renderer.render_to_view_paced(frame, target, width, height)?;
    ///     pacer.pace(device, sub)?;
    /// }
    /// pacer.drain(device)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn render_to_view_paced(
        &mut self,
        frame: &Frame,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<Option<wgpu::SubmissionIndex>, Error> {
        let outer_sw = self.timing.enabled.then(scrim_core::time::StopWatch::start);
        let cfg = self.target_config(target, width, height)?;
        let val_sw = self.timing.enabled.then(scrim_core::time::StopWatch::start);
        let prepared = PreparedFrame::prepare(frame)?;
        let validate_ms = val_sw.map_or(0.0, |sw| sw.elapsed_ms());
        self.draw_host(&prepared, target, cfg, outer_sw, validate_ms)
    }

    /// Like [`Self::render_to_view_paced`], reusing a [`PreparedFrame`]'s
    /// validation and pose bounds while returning the optional submission token.
    pub fn render_to_view_prepared_paced(
        &mut self,
        prepared: &PreparedFrame<'_>,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<Option<wgpu::SubmissionIndex>, Error> {
        let outer_sw = self.timing.enabled.then(scrim_core::time::StopWatch::start);
        let cfg = self.target_config(target, width, height)?;
        self.draw_host(prepared, target, cfg, outer_sw, 0.0)
    }

    fn target_config(
        &self,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<RenderConfig, Error> {
        let cfg = RenderConfig {
            width,
            height,
            ..self.cfg
        };
        cfg.validate()?;
        let max_tex = self.device.limits().max_texture_dimension_2d;
        if width > max_tex || height > max_tex {
            return Err(render_err(format!(
                "target {width}x{height} exceeds device limit max_texture_dimension_2d={max_tex}"
            )));
        }
        #[cfg(not(target_family = "wasm"))]
        if let (Some(d), Some(view)) = (self.device.as_core(), target.as_core())
            && view.same_device(&d).is_err()
        {
            return Err(render_err("target belongs to another device"));
        }
        let tex = target.texture();
        if tex.format() != self.target_format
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
                "expected a single-sample, single-mip, single-layer 2D non-transient RENDER_ATTACHMENT of size {width}x{height} and format {:?}, got {}x{} {:?} {:?}, {} samples, {} mip(s), {} layer(s), usage {:?}",
                self.target_format,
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
        Ok(cfg)
    }

    fn draw_host(
        &mut self,
        prepared: &PreparedFrame<'_>,
        target: &wgpu::TextureView,
        cfg: RenderConfig,
        outer_sw: Option<scrim_core::time::StopWatch>,
        validate_ms: f64,
    ) -> Result<Option<wgpu::SubmissionIndex>, Error> {
        let frame = prepared.frame();
        let (_, submission) = self.draw_views(
            prepared,
            &frame.instances,
            std::slice::from_ref(&frame.camera),
            Some(target),
            cfg,
            outer_sw,
            validate_ms,
        )?;
        Ok(submission)
    }

    /// The frame and cameras have been checked by the caller. Instances
    /// are the original slice or an order-preserving subset, never a new IR.
    pub(crate) fn render_views_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
        instances: &[Instance],
        cameras: &[Camera],
    ) -> Result<Vec<RenderedImage>, Error> {
        let outer_sw = self.timing.enabled.then(scrim_core::time::StopWatch::start);
        let (images, _) =
            self.draw_views(prepared, instances, cameras, None, self.cfg, outer_sw, 0.0)?;
        Ok(images)
    }

    /// Render at the configured capture size and read back tightly-packed 8-bit
    /// sRGB RGBA pixels, even when presenting to a BGRA surface at another size.
    pub fn render(&mut self, frame: &Frame) -> Result<RenderedImage, Error> {
        let outer_sw = self.timing.enabled.then(scrim_core::time::StopWatch::start);
        let val_sw = self.timing.enabled.then(scrim_core::time::StopWatch::start);
        let prepared = PreparedFrame::prepare(frame)?;
        let validate_ms = val_sw.map_or(0.0, |sw| sw.elapsed_ms());
        let frame = prepared.frame();
        self.draw_views(
            &prepared,
            &frame.instances,
            std::slice::from_ref(&frame.camera),
            None,
            self.cfg,
            outer_sw,
            validate_ms,
        )?
        .0
        .pop()
        .ok_or_else(|| render_err("expected one rendered image"))
    }

    /// Capture using a prepared frame, sharing its validation and pose bounds
    /// with CPU queries and the host presentation path.
    pub fn render_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
    ) -> Result<RenderedImage, Error> {
        let frame = prepared.frame();
        self.render_views_prepared(
            prepared,
            &frame.instances,
            std::slice::from_ref(&frame.camera),
        )?
        .pop()
        .ok_or_else(|| render_err("expected one rendered image"))
    }
}

#[cfg(test)]
mod diffuse_irradiance_tests;
#[cfg(test)]
mod lightmap_tests;
#[cfg(test)]
mod presentation_tests;
#[cfg(test)]
mod shadow_bounds_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transparent_bg_tests;
