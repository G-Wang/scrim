//! Public renderer configuration, adapter summary, telemetry, per-frame stats,
//! and bounded host-target submission pacing (`FramePacer`).

#[cfg(doc)]
use super::Renderer;
use super::{area_light, msaa, planar_reflection, point_shadow, post_fx};
use crate::ir::{Frame, render_err};
use scrim_core::Error;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

/// Maximum offscreen viewport width or height.
pub const MAX_DIMENSION: u32 = 4096;
/// Minimum shadow map resolution.
pub const MIN_SHADOW_SIZE: u32 = 128;
/// Maximum number of distinct procedural primitive GPU meshes retained across frames.
pub const MAX_CACHED_PRIMITIVES: usize = 512;
/// Maximum aggregate vertex + index + skin-influence bytes uploaded for custom meshes in a single frame (128 MiB).
pub const MAX_CUSTOM_MESH_FRAME_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum bounded in-flight frame window supported by [`FramePacer::new`].
pub const MAX_IN_FLIGHT_FRAMES: usize = 64;

/// Adapter selection preference for [`Renderer::new`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendPref {
    /// Prefer a hardware GPU if available; fall back cleanly to software (Lavapipe).
    #[default]
    Auto,
    /// Require a non-CPU hardware GPU (`DiscreteGpu`, `IntegratedGpu`, or `VirtualGpu`).
    Hardware,
    /// Force software fallback adapter (e.g., Mesa Lavapipe CPU Vulkan for CI parity).
    Software,
}

/// Configuration for a [`Renderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub shadow_size: u32,
    pub backend: BackendPref,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            shadow_size: 1024,
            backend: BackendPref::Auto,
        }
    }
}

impl RenderConfig {
    pub fn validate(&self) -> Result<(), Error> {
        if self.width == 0 || self.width > MAX_DIMENSION {
            return Err(render_err(format!(
                "render width {} must be in 1..={MAX_DIMENSION}",
                self.width
            )));
        }
        if self.height == 0 || self.height > MAX_DIMENSION {
            return Err(render_err(format!(
                "render height {} must be in 1..={MAX_DIMENSION}",
                self.height
            )));
        }
        if self.shadow_size < MIN_SHADOW_SIZE || self.shadow_size > MAX_DIMENSION {
            return Err(render_err(format!(
                "shadow_size {} must be in {MIN_SHADOW_SIZE}..={MAX_DIMENSION}",
                self.shadow_size
            )));
        }
        Ok(())
    }
}

/// Machine-readable summary of the active `wgpu` GPU/software adapter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
}

impl From<wgpu::AdapterInfo> for AdapterSummary {
    fn from(info: wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
            driver_info: info.driver_info,
        }
    }
}

/// Per-frame active-path and fallback rendering telemetry emitted by [`Renderer::frame_rendering_telemetry`]
/// and embedded in `scrim clip` JSON.
///
/// Clean-room Rust design adapted from `georgevibing/raysynapse` (`docs/agent-json.md`,
/// MIT License, Copyright (c) 2026 georgevibing and contributors, commit `c28623ab58b2402c139b2c2873ba525537c9f0d1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameRenderingTelemetry {
    /// Active graphics backend (`Vulkan`, `Metal`, `Dx12`, etc.).
    pub backend: String,
    /// `true` when the linear HDR (`Rgba16Float`) + sampleable `Depth32Float` pipeline executed.
    pub hdr_active: bool,
    /// Human-readable reason HDR is unavailable on this adapter, or `None` when supported.
    pub hdr_fallback_reason: Option<String>,
    /// `true` when the HDR bloom pyramid executed.
    pub bloom: bool,
    /// `true` when 15-tap depth-buffer contact AO executed.
    pub contact_ao: bool,
    /// `true` when 10-tap screen-space indirect bounce executed.
    pub ssgi: bool,
    /// `true` when 12-tap Vogel bokeh depth-of-field executed.
    pub dof: bool,
    /// `true` when single-pass edge-aware spatial AA executed.
    pub spatial_aa: bool,
    /// `true` when monochrome TPDF ±1-LSB quantization dithering executed.
    pub dither: bool,
    /// `true` when at least one instance sampled the pre-integrated skin SSS LUT (`sss_strength > 0`).
    pub sss_lut: bool,
    /// `true` when directional shadow mapping executed (`frame.sun.casts_shadow`).
    pub shadows: bool,
    /// `true` when the sky dome pass was skipped and the target cleared to transparent `(0, 0, 0, 0)`.
    pub transparent_background: bool,
    /// Number of point lights with `casts_shadow == true` (`0..=MAX_SHADOWED_POINT_LIGHTS`).
    #[serde(default)]
    pub point_shadow_lights: usize,
    /// Per-face resolution of the 6-face point-light shadow atlas (`0` when `point_shadow_lights == 0`).
    #[serde(default)]
    pub point_shadow_face_size: u32,
    /// `true` when horizontal planar reflections are configured and valid for this frame
    /// (individual camera views still skip Pass 0r when no reflective receiver is visible;
    /// see [`FrameRenderStats::reflection_passes`]).
    #[serde(default)]
    pub planar_reflection_active: bool,
    /// Width in pixels of the planar reflection target (`0` when inactive).
    #[serde(default)]
    pub planar_reflection_width: u32,
    /// Height in pixels of the planar reflection target (`0` when inactive).
    #[serde(default)]
    pub planar_reflection_height: u32,
    /// Number of roughness-filtered downsample mip levels generated below mip 0 (`0` when disabled or inactive).
    #[serde(default)]
    pub planar_reflection_filter_mips: u32,
    /// Human-readable reason planar reflections fell back to inactive, or `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planar_reflection_fallback_reason: Option<String>,
    /// Number of active depth-clipped local fog volumes evaluated in the HDR composite pass (`0` when HDR is inactive).
    #[serde(default)]
    pub local_fog_volumes: usize,
    /// Number of shadowed sun-shaft raymarch steps executed in the HDR composite pass (`0` when inactive).
    #[serde(default)]
    pub sun_shaft_steps: u32,
    /// Number of active rectangular LTC area lights evaluated in the main pass (`0..=MAX_AREA_LIGHTS`).
    #[serde(default)]
    pub area_lights: usize,
    /// Number of distinct opt-in `SurfaceShader` (`eval_surface`) hooks referenced by instances in this frame.
    #[serde(default)]
    pub surface_shaders: usize,
    /// Total number of opt-in `SurfaceShader` (`eval_surface`) hooks registered in `Frame::surface_shaders`
    /// (including unreferenced persistent catalog entries).
    #[serde(default)]
    pub surface_shaders_registered: usize,
    /// Number of distinct active baked diffuse lightmap textures referenced by instances in this frame.
    #[serde(default)]
    pub lightmaps: usize,
    /// Number of instances supplying opt-in per-instance L1 directional diffuse irradiance.
    #[serde(default)]
    pub diffuse_irradiance_instances: usize,
    /// Configured directional sun shadow cascade count for this frame (`0` when
    /// `sun.casts_shadow == false`, `1` for single-map shadows, `2` when opt-in 2-split CSM is
    /// configured; per-view runtime fallbacks when `camera.near >= near_split_distance_m` or
    /// Split 0 would not refine Split 1 are reported by `Renderer::last_shadow_diagnostics()`).
    #[serde(default)]
    pub sun_shadow_cascades: u32,
    /// `true` when an opt-in baked 2D octahedral reflection probe is active (`intensity > 0.0`).
    #[serde(default)]
    pub reflection_probe_active: bool,
    /// Base mip-0 dimension in texels of the active baked reflection probe (`0` when inactive).
    #[serde(default)]
    pub reflection_probe_size: u32,
    /// `true` when depth-aware HDR screen-space refraction is configured and supported for this
    /// frame (individual camera views still skip the Pass 1a -> snapshot -> Pass 1b split when
    /// no transmissive instance is visible; see [`FrameRenderStats::refraction_passes`]).
    #[serde(default)]
    pub refraction_active: bool,
    /// Number of instances with active transmission (`material.transmission.factor > 0.0`).
    #[serde(default)]
    pub refractive_instances: usize,
    /// Human-readable reason depth-aware screen-space refraction fell back to inactive when
    /// transmissive instances are present, or `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refraction_fallback_reason: Option<String>,
    /// `true` when an opt-in world-space directional sun light filter (`sun.light_filter`)
    /// is active for this frame (`sun.intensity > 0.0` and non-parallel aperture projection).
    #[serde(default)]
    pub sun_light_filter_active: bool,
    /// Human-readable reason `sun.light_filter` fell back to unfiltered white `(1, 1, 1)`,
    /// or `None` when inactive by default or active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_light_filter_fallback_reason: Option<String>,
    /// `true` when an opt-in world-space linear simulation field (`Frame::surface_field`)
    /// is active and exposed to `eval_surface` hooks via `SurfaceInput.field`.
    #[serde(default)]
    pub surface_field_active: bool,
    /// Effective main-pass hardware MSAA sample count (`4` when supported and requested, else `1`;
    /// also `1` when `hdr_pipeline == true && !hdr_caps.supported`).
    #[serde(default = "default_telemetry_msaa_samples")]
    pub msaa_samples: u32,
    /// Human-readable reason opt-in 4× hardware MSAA fell back to `1×`, or `None`
    /// (`hdr_caps.reason` when `hdr_pipeline == true && !hdr_caps.supported`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msaa_fallback_reason: Option<String>,
}

const fn default_telemetry_msaa_samples() -> u32 {
    1
}

/// Per-split directional shadow projection diagnostics for a single rendered view.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SunShadowSplitDiagnostics {
    /// Allocated shadow tile resolution in texels (`resolution × resolution`).
    pub resolution: u32,
    /// Orthographic half-extent (world meters) covered by this split (`[-radius_m, +radius_m]`).
    pub radius_m: f32,
    /// Light-space orthographic depth span (`far - near`, world meters).
    pub depth_range_m: f32,
    /// World-space footprint of one shadow-map texel (`(2 * radius_m) / resolution`, meters).
    pub world_texel_m: f32,
    /// Effective receiver normal offset applied in world meters.
    pub normal_bias_m: f32,
    /// Effective light-clip depth bias applied in normalized `[0, 1]` depth units.
    pub depth_bias: f32,
}

/// Per-view directional shadow diagnostics recorded on the most recent completed render.
///
/// Exposed via [`Renderer::last_shadow_diagnostics`] as a caller-owned observer strictly
/// isolated from [`Frame::ir_hash`] and [`FrameRenderStats`] (so `FrameRenderStats` keeps `Eq`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewShadowDiagnostics {
    /// Active directional shadow cascade count for this view (`0` when `sun.casts_shadow == false`,
    /// `1` for single-map or when Split 0 fell back to Split 1, `2` when Split 0 + Split 1 ran).
    pub active_cascades: u32,
    /// Allocated directional shadow atlas dimensions `[width, height]` in texels.
    pub atlas_size: [u32; 2],
    /// Effective Split 0 near cut distance in view meters (`None` when Split 0 did not run).
    pub near_split_end_m: Option<f32>,
    /// View-depth distance where Split 0 -> Split 1 linear blending starts (`None` when Split 0 did not run).
    pub blend_start_m: Option<f32>,
    /// Split 0 (camera-fitted, texel-snapped near detail) diagnostics (`None` when inactive).
    pub near_split: Option<SunShadowSplitDiagnostics>,
    /// Split 1 (whole-room / explicit `shadow_bounds`) diagnostics (`None` when `casts_shadow == false`).
    pub far_split: Option<SunShadowSplitDiagnostics>,
}

/// Per-view draw and instance counts recorded for the most recent completed render.
///
/// `main_draws` equals `opaque_draws + translucent_draws` and counts only 3D geometry
/// draw calls (excluding the fullscreen sky backdrop). Because `scrim-render` coalesces
/// contiguous identical `(mesh, material_textures, skin_palette)` runs without reordering
/// the caller's instance slice (differing scalar material parameters already coalesce
/// when texture bindings match), grouping disjoint opaque instances by
/// `(mesh, material, skin_palette)` collapses fragmented batches (`main_draws` and
/// `shadow_draws`) with identical pixels. Preserve caller order for overlapping
/// alpha-cutout geometry and translucent geometry (the renderer already sorts
/// translucent instances back-to-front per view).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ViewRenderStats {
    /// Number of scene instances supplied for this view (`visible_instances + culled_instances`).
    pub instance_count: usize,
    /// Number of instances that survived per-view frustum culling and entered the main pass.
    #[serde(default)]
    pub visible_instances: usize,
    /// Number of instances rejected by per-view frustum culling in the main pass
    /// (shadow casters still participate in Pass 0 directional shadows).
    #[serde(default)]
    pub culled_instances: usize,
    /// Total 3D geometry draw calls in the main pass (`opaque_draws + translucent_draws`,
    /// excluding the fullscreen sky backdrop).
    pub main_draws: usize,
    /// Opaque 3D geometry draw calls in the main pass.
    pub opaque_draws: usize,
    /// Depth-only draws included in `opaque_draws` when priming is enabled.
    #[serde(default)]
    pub depth_prime_draws: usize,
    /// Depth-only draws included in `reflection_draws` when priming is enabled.
    #[serde(default)]
    pub reflection_prime_draws: usize,
    /// Translucent 3D geometry draw calls in the main pass.
    pub translucent_draws: usize,
    /// Shadow-map geometry draw calls executed on this view (`0` on secondary multiview
    /// views that reuse view 0's directional shadow map, or when `sun.casts_shadow == false`).
    pub shadow_draws: usize,
    /// Planar reflection geometry draw calls executed on this view (`0` when inactive or when
    /// no reflective receiver is visible in this view).
    #[serde(default)]
    pub reflection_draws: usize,
}

/// Aggregate and per-view draw and upload counts for the most recent completed
/// [`Renderer::render`], [`Renderer::render_to_view`], or [`crate::MultiviewCapture::capture_frame`].
///
/// Counts reset on every successful render and remain unchanged when a frame is rejected
/// before completion. These diagnostics never affect IR hashes or simulation determinism.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FrameRenderStats {
    /// Number of camera views rendered in this submission (`1` for `render` / `render_to_view`).
    pub views: usize,
    /// Number of scene instances rendered per view in this submission.
    pub instance_count: usize,
    /// Total 3D geometry draw calls across all views (`opaque_draws + translucent_draws`,
    /// excluding the fullscreen sky backdrop).
    pub main_draws: usize,
    /// Total opaque 3D geometry draw calls across all views.
    pub opaque_draws: usize,
    /// Depth-only draws included in `opaque_draws` when priming is enabled.
    #[serde(default)]
    pub depth_prime_draws: usize,
    /// Depth-only draws included in `reflection_draws` when priming is enabled.
    #[serde(default)]
    pub reflection_prime_draws: usize,
    /// Total translucent 3D geometry draw calls across all views.
    pub translucent_draws: usize,
    /// Total shadow-map geometry draw calls across all views.
    pub shadow_draws: usize,
    /// Number of directional shadow depth passes executed (`1` per frame submission in
    /// single-map mode, shared across multiview cameras; under opt-in 2-split CSM, `2` passes
    /// per view with an active Split 0, while fallback views reuse Split 1; `shadow_draws` is
    /// `0` when `sun.casts_shadow` is `false`).
    pub shadow_passes: usize,
    /// Number of point-light cube-atlas depth passes executed (`0` when no point light casts
    /// shadows, shared across multiview cameras on view 0; cube faces with zero casters in
    /// light range and face frustum are skipped, falling back to a single clear pass when every
    /// face is empty).
    #[serde(default)]
    pub point_shadow_passes: usize,
    /// Number of horizontal planar reflection passes executed across all views (`0` when inactive
    /// or when every camera view culls all reflective receivers).
    #[serde(default)]
    pub reflection_passes: usize,
    /// Total planar reflection geometry draw calls across all views (`0` when inactive or when
    /// every camera view culls all reflective receivers).
    #[serde(default)]
    pub reflection_draws: usize,
    /// Number of HDR opaque-snapshot + Pass 1b refraction passes executed across all views
    /// (`0` when HDR refraction is inactive or every camera view culls all transmissive instances).
    #[serde(default)]
    pub refraction_passes: usize,
    /// Number of fullscreen 4× `Depth32Float` min-resolve passes executed across scene and
    /// 4× highlight depth targets (`0` at `1×`).
    #[serde(default)]
    pub msaa_depth_resolves: usize,
    /// Number of custom meshes uploaded to GPU buffers for this submission (cache misses + skin-only upgrades).
    pub mesh_uploads: usize,
    /// Number of distinct referenced custom meshes reused directly from the renderer cache without GPU upload.
    pub custom_mesh_cache_hits: usize,
    /// Number of distinct referenced custom meshes that missed the renderer cache and required GPU upload
    /// (including skin-only influence upgrades; `custom_mesh_cache_hits + custom_mesh_cache_misses`
    /// equals the number of distinct custom meshes referenced by this submission).
    pub custom_mesh_cache_misses: usize,
    /// Total resident GPU bytes currently held by the renderer's custom mesh cache after this submission.
    pub custom_mesh_cache_bytes: u64,
    /// Raw vertex + index bytes hashed by `mesh_content_hash` during custom-mesh cache
    /// lookup for this submission (`0` on warm `PreparedFrame` or `PreparedMesh` hits).
    #[serde(default)]
    pub custom_mesh_rehash_bytes: u64,
    /// Number of instance storage buffer uploads for this submission (`0` when unchanged, `1` when dirty).
    pub instance_uploads: usize,
    /// Number of bytes written to the persistent instance storage buffer for this submission (`0` when unchanged).
    pub instance_uploaded_bytes: usize,
    /// Number of skin palette buffer uploads for this submission (`0` or `1`).
    pub skin_uploads: usize,
    /// Number of `SurfaceShader` WGSL shader modules compiled on cache miss for this submission (`0` on warm cache).
    #[serde(default)]
    pub surface_shader_module_misses: usize,
    /// Number of `SurfaceShader` render pipeline variants compiled on cache miss for this submission (`0` on warm cache).
    #[serde(default)]
    pub surface_shader_pipeline_misses: usize,
    /// Built-in pass pipeline builds and render-target allocations/resizes executed during
    /// this submission (strictly separate from custom `SurfaceShader` misses; all zeros on
    /// warm frames).
    #[serde(default)]
    pub pass_setup: BuiltInPassSetupCounts,
    /// Per-view draw breakdown in camera order (`per_view.len() == views`).
    pub per_view: Vec<ViewRenderStats>,
}

/// Exact per-family counts of built-in pass pipelines compiled and render targets
/// allocated or resized during a single render submission or [`Renderer::warm_passes`] call.
///
/// Strictly separate from custom `SurfaceShader` counters (`surface_shader_module_misses` /
/// `surface_shader_pipeline_misses`). On a warm frame at unchanged target dimensions and
/// pass settings, every field is `0` (`Self::is_empty() == true`). On a viewport resize,
/// only size-dependent target counters increment while `total_pipelines_built()` stays `0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BuiltInPassSetupCounts {
    /// Number of times the built-in linear HDR + post-FX pipeline bundle (`HdrState`) was compiled (`0` or `1`).
    #[serde(default)]
    pub hdr_pipelines_built: usize,
    /// Number of HDR depth priming pipelines compiled (camera and mirror, up to two).
    #[serde(default)]
    pub depth_prime_pipelines_built: usize,
    /// Number of times HDR scene, depth, bloom, or SSGI targets were allocated or resized (`0` or `1`).
    #[serde(default)]
    pub hdr_targets_resized: usize,
    /// Number of times HDR Pass 1b opaque-snapshot refraction targets were allocated or resized (`0` or `1`).
    #[serde(default)]
    pub refraction_targets_resized: usize,
    /// Number of built-in planar-reflection pipeline bundles compiled (`+1` for mirrored
    /// Pass 0r pipelines, `+1` for lazy roughness filter-mip blur pipeline).
    #[serde(default)]
    pub planar_reflection_pipelines_built: usize,
    /// Number of times horizontal planar-reflection color/depth/mip targets were allocated or resized (`0` or `1`).
    #[serde(default)]
    pub planar_reflection_targets_resized: usize,
    /// Number of times the directional sun shadow atlas was resized (e.g. single-map <-> 2-split CSM; `0` or `1`).
    #[serde(default)]
    pub sun_shadow_targets_resized: usize,
    /// Number of times the 6-face point-light shadow cube atlas was allocated or resized (`0` or `1`).
    #[serde(default)]
    pub point_shadow_targets_resized: usize,
    /// Number of built-in skinned pipeline bundles compiled (base SDR/shadow, HDR, planar
    /// reflection, transparent-background translucent, and 4× MSAA variants: `msaa_sdr`,
    /// `msaa_transparent_translucent`, `msaa_hdr`).
    #[serde(default)]
    pub skin_pipelines_built: usize,
    /// Number of built-in occluded-highlight pipeline bundles compiled (`+1` base/rigid,
    /// `+1` skinned silhouette, `+1` `rigid_msaa`, `+1` `skinned_msaa`).
    #[serde(default)]
    pub highlight_pipelines_built: usize,
    /// Number of times the occluded-highlight selected-depth target was allocated or resized
    /// (`0`, `1`, or `2` when both `1×` and `4×` selected-depth targets are allocated/resized).
    #[serde(default)]
    pub highlight_targets_resized: usize,
    /// Number of times the SDR depth attachment was resized or upgraded to sampleable depth (`0` or `1`).
    #[serde(default)]
    pub sdr_depth_resized: usize,
    /// Number of times the SDR `transparent_background` static translucent pipeline was compiled (`0` or `1`).
    #[serde(default)]
    pub transparent_translucent_pipelines_built: usize,
    /// Number of built-in 4× hardware MSAA pipeline bundles compiled (depth-resolve, SDR, HDR, transparent translucent).
    #[serde(default)]
    pub msaa_pipelines_built: usize,
    /// Number of times the 4× hardware MSAA color/depth targets were allocated or resized (`0` or `1`).
    #[serde(default)]
    pub msaa_targets_resized: usize,
    /// Number of `@group(1)` shadow/pass bind-group rebuilds triggered by built-in pass target creation or resize.
    #[serde(default)]
    pub shadow_bind_group_rebuilds: usize,
}

impl BuiltInPassSetupCounts {
    /// Total built-in pipeline bundles compiled across all pass families.
    #[inline]
    #[must_use]
    pub const fn total_pipelines_built(&self) -> usize {
        self.hdr_pipelines_built
            + self.depth_prime_pipelines_built
            + self.planar_reflection_pipelines_built
            + self.skin_pipelines_built
            + self.highlight_pipelines_built
            + self.transparent_translucent_pipelines_built
            + self.msaa_pipelines_built
    }

    /// Total built-in pass target allocations or resizes across all pass families.
    #[inline]
    #[must_use]
    pub const fn total_targets_resized(&self) -> usize {
        self.hdr_targets_resized
            + self.refraction_targets_resized
            + self.planar_reflection_targets_resized
            + self.sun_shadow_targets_resized
            + self.point_shadow_targets_resized
            + self.highlight_targets_resized
            + self.sdr_depth_resized
            + self.msaa_targets_resized
    }

    /// Returns `true` iff no built-in pipelines were compiled, no built-in targets were
    /// allocated or resized, and no built-in shadow bind-group rebuild occurred.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_pipelines_built() == 0
            && self.total_targets_resized() == 0
            && self.shadow_bind_group_rebuilds == 0
    }
}

/// Per-family host CPU wall-clock durations (milliseconds) spent creating built-in pass
/// pipelines or allocating/resizing built-in pass targets.
///
/// Always `0.0` for pass families that performed no work (and on bare `wasm32` where no
/// wall clock is available). Strictly isolated from simulation state and `Frame::ir_hash()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BuiltInPassSetupTimings {
    /// CPU time spent compiling `HdrState` and depth priming pipelines and allocating/resizing HDR/bloom/SSGI targets.
    #[serde(default)]
    pub hdr_ms: f64,
    /// CPU time spent allocating or resizing HDR Pass 1b opaque-snapshot refraction targets
    /// (`@group(1)` bind-group rebuilds are timed under [`Self::other_ms`]).
    #[serde(default)]
    pub refraction_ms: f64,
    /// CPU time spent compiling `PlanarReflectionState`/blur pipelines and allocating/resizing reflection targets.
    #[serde(default)]
    pub planar_reflection_ms: f64,
    /// CPU time spent resizing the directional sun shadow atlas or allocating/resizing the point-light shadow atlas.
    #[serde(default)]
    pub shadow_atlas_ms: f64,
    /// CPU time spent compiling built-in skinned render pipeline variants.
    #[serde(default)]
    pub skin_pipelines_ms: f64,
    /// CPU time spent compiling occluded-highlight pipelines and allocating/resizing its depth target.
    #[serde(default)]
    pub highlight_ms: f64,
    /// CPU time spent compiling 4× MSAA pipelines and allocating/resizing 4× MSAA targets.
    #[serde(default)]
    pub msaa_ms: f64,
    /// CPU time spent on SDR depth resize/upgrade, SDR `transparent_background` translucent pipeline, and `@group(1)` rebuilds.
    #[serde(default)]
    pub other_ms: f64,
    /// Total CPU time across all built-in pass setup families (`0.0` when already warm).
    #[serde(default)]
    pub total_ms: f64,
}

/// Built-in pass pre-warming report returned by [`Renderer::warm_passes`],
/// [`Renderer::warm_passes_prepared`], [`Renderer::warm_passes_for_size`], and
/// [`Renderer::warm_passes_for_size_prepared`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PassWarmStats {
    /// Target dimensions `[width, height]` prepared for built-in passes.
    pub target_size: [u32; 2],
    /// Exact deterministic counts of built-in pass pipelines compiled and targets allocated/resized.
    pub counts: BuiltInPassSetupCounts,
    /// Host CPU wall-clock setup times per built-in pass family (`0.0` when already warm).
    pub cpu_ms: BuiltInPassSetupTimings,
}

impl PassWarmStats {
    /// Returns `true` iff every required built-in pass was already warm at [`Self::target_size`].
    #[inline]
    #[must_use]
    pub const fn is_noop(&self) -> bool {
        self.counts.is_empty()
    }

    /// Total built-in pipeline bundles compiled during this warm call.
    #[inline]
    #[must_use]
    pub const fn total_pipelines_built(&self) -> usize {
        self.counts.total_pipelines_built()
    }

    /// Total built-in pass targets allocated or resized during this warm call.
    #[inline]
    #[must_use]
    pub const fn total_targets_resized(&self) -> usize {
        self.counts.total_targets_resized()
    }
}

/// Deterministic cache-warming report returned by [`Renderer::warm_surface_shaders`]
/// and [`Renderer::warm_surface_shaders_prepared`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SurfaceShaderWarmStats {
    /// Distinct referenced `SurfaceShader` modules required by the representative frame.
    pub referenced_modules: usize,
    /// Distinct `(shader, target, blend, skinned, reflection_cw, sample_count)` pipeline variants required.
    pub referenced_pipelines: usize,
    /// Newly compiled `SurfaceShader` WGSL shader modules (`0` when already resident).
    pub compiled_modules: usize,
    /// Newly compiled `SurfaceShader` render pipeline variants (`0` when already resident).
    pub compiled_pipelines: usize,
    /// Pipeline variants that exceeded [`super::MAX_SURFACE_SHADER_CACHE_PIPELINES`] in this
    /// call and could not remain resident in the persistent LRU cache (`0` normally; when
    /// warming across multiple batches, compare [`Self::cached_pipelines`] against the total
    /// distinct variants warmed to detect cross-batch LRU eviction).
    pub overflow_pipelines: usize,
    /// Total `SurfaceShader` shader modules resident in the renderer's LRU cache after warming.
    pub cached_modules: usize,
    /// Total `SurfaceShader` render pipelines resident in the renderer's LRU cache after warming.
    pub cached_pipelines: usize,
}

#[derive(Clone, Debug)]
pub(super) struct PacerQueue<T> {
    max_in_flight: usize,
    in_flight: VecDeque<T>,
}

impl<T: Clone> PacerQueue<T> {
    pub(super) fn new(max_in_flight: usize) -> Result<Self, Error> {
        if max_in_flight == 0 || max_in_flight > MAX_IN_FLIGHT_FRAMES {
            return Err(render_err(format!(
                "FramePacer max_in_flight={max_in_flight} must be in 1..={MAX_IN_FLIGHT_FRAMES}"
            )));
        }
        Ok(Self {
            max_in_flight,
            in_flight: VecDeque::with_capacity(max_in_flight),
        })
    }

    #[inline]
    pub(super) fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    #[inline]
    pub(super) fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    pub(super) fn pace_with(
        &mut self,
        submission: Option<T>,
        mut wait: impl FnMut(T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if let Some(idx) = submission {
            self.in_flight.push_back(idx);
        }
        while self.in_flight.len() >= self.max_in_flight {
            let Some(oldest) = self.in_flight.front().cloned() else {
                break;
            };
            wait(oldest)?;
            self.in_flight.pop_front();
        }
        Ok(())
    }

    pub(super) fn drain_with(
        &mut self,
        mut wait: impl FnMut(T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let Some(latest) = self.in_flight.back().cloned() else {
            return Ok(());
        };
        wait(latest)?;
        self.in_flight.clear();
        Ok(())
    }
}

/// Bounded in-flight GPU submission pacer for host-owned targets paired with
/// [`Renderer::render_to_view_paced`].
///
/// With `max_in_flight == 2`, submitting frame `N` allows frames `N - 1` and `N`
/// to overlap on the GPU while waiting only on the older submission before frame
/// `N + 1` is prepared, instead of flushing the entire queue every two frames.
/// When a backend does not expose submission indices (e.g. WebGPU, where
/// [`Renderer::render_to_view_paced`] returns `Ok(None)`), [`FramePacer::pace`]
/// and [`FramePacer::drain`] cleanly no-op without blocking or leaking stale tokens.
///
/// Each `FramePacer` instance must be paired exclusively with a single [`wgpu::Device`]
/// and submission indices created by that device's queue; `wgpu::SubmissionIndex` does
/// not carry an owning-device tag. Timing and pacing never enter simulation state or IR hashes.
#[derive(Clone, Debug)]
pub struct FramePacer {
    inner: PacerQueue<wgpu::SubmissionIndex>,
}

impl FramePacer {
    /// Creates a pacer permitting at most `max_in_flight` (`1..=MAX_IN_FLIGHT_FRAMES`)
    /// concurrent GPU submissions.
    pub fn new(max_in_flight: usize) -> Result<Self, Error> {
        Ok(Self {
            inner: PacerQueue::new(max_in_flight)?,
        })
    }

    /// Maximum number of submissions allowed in flight simultaneously.
    #[inline]
    pub fn max_in_flight(&self) -> usize {
        self.inner.max_in_flight()
    }

    /// Number of tracked submissions currently outstanding.
    #[inline]
    pub fn in_flight(&self) -> usize {
        self.inner.in_flight()
    }

    /// Records the optional submission index returned by [`Renderer::render_to_view_paced`]
    /// and waits only on the oldest submission whenever the in-flight window reaches
    /// [`Self::max_in_flight`].
    pub fn pace(
        &mut self,
        device: &wgpu::Device,
        submission: Option<wgpu::SubmissionIndex>,
    ) -> Result<(), Error> {
        self.inner.pace_with(submission, |idx| {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(idx),
                    timeout: None,
                })
                .map(|_| ())
                .map_err(|e| render_err(format!("wgpu device poll failed while pacing frame: {e}")))
        })
    }

    /// Waits for all remaining tracked submissions to complete (e.g. at end of a benchmark
    /// run or before tearing down host-owned render targets).
    pub fn drain(&mut self, device: &wgpu::Device) -> Result<(), Error> {
        self.inner.drain_with(|idx| {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(idx),
                    timeout: None,
                })
                .map(|_| ())
                .map_err(|e| {
                    render_err(format!(
                        "wgpu device poll failed while draining frames: {e}"
                    ))
                })
        })
    }
}

pub(super) fn compute_frame_rendering_telemetry(
    backend: &str,
    hdr_caps: post_fx::HdrCaps,
    msaa_caps: msaa::MsaaCaps,
    max_texture_dimension_2d: u32,
    view_width: u32,
    view_height: u32,
    frame: &Frame,
) -> FrameRenderingTelemetry {
    let p = &frame.post_fx;
    let hdr_active = hdr_caps.supported && p.hdr_pipeline;
    let point_shadow_lights = frame
        .point_lights
        .iter()
        .filter(|pl| pl.casts_shadow)
        .count();
    let point_shadow_face_size = if point_shadow_lights > 0 {
        point_shadow::choose_face_size(max_texture_dimension_2d).unwrap_or(0)
    } else {
        0
    };
    let has_refl_receiver = frame
        .instances
        .iter()
        .any(|inst| inst.material.reflection_strength > 0.0);
    let (
        planar_reflection_active,
        planar_reflection_width,
        planar_reflection_height,
        planar_reflection_filter_mips,
        planar_reflection_fallback_reason,
    ) = match frame.planar_reflection {
        None => (false, 0, 0, 0, None),
        Some(_) if !hdr_caps.supported => (false, 0, 0, 0, Some(hdr_caps.reason.to_string())),
        Some(_) if !has_refl_receiver => (false, 0, 0, 0, None),
        Some(refl_cfg) => {
            let main_vp = frame.camera.view_projection(view_width, view_height);
            match planar_reflection::validate_mirrored_camera(
                &frame.camera,
                refl_cfg.plane_y,
                main_vp,
            ) {
                Err(reason) => (false, 0, 0, 0, Some(reason.to_string())),
                Ok(_) => {
                    let (rw, rh) = planar_reflection::reflection_target_dims(
                        view_width,
                        view_height,
                        refl_cfg.resolution_scale,
                        max_texture_dimension_2d,
                    );
                    let mips =
                        planar_reflection::effective_filter_mips(rw, rh, refl_cfg.filter_mips);
                    (true, rw, rh, mips, None)
                }
            }
        }
    };
    let local_fog_volumes = if hdr_active {
        frame
            .local_fog_volumes
            .iter()
            .filter(|vol| vol.density > 0.0)
            .count()
            .min(crate::ir::MAX_LOCAL_FOG_VOLUMES)
    } else {
        0
    };
    let sun_shaft_steps = if hdr_active
        && p.sun_shafts.enabled
        && p.sun_shafts.intensity > 0.0
        && p.sun_shafts.density > 0.0
        && frame.sun.casts_shadow
        && frame.sun.intensity > 0.0
    {
        p.sun_shafts.steps.min(crate::ir::MAX_SUN_SHAFT_STEPS)
    } else {
        0
    };
    let active_surface_shaders: BTreeSet<u64> = frame
        .instances
        .iter()
        .filter_map(|inst| inst.material.surface_shader)
        .filter(|key| frame.surface_shaders.contains_key(key))
        .collect();
    let active_lightmaps: BTreeSet<u64> = frame
        .instances
        .iter()
        .filter(|inst| inst.material.lightmap_intensity > 0.0)
        .filter_map(|inst| inst.material.lightmap_texture)
        .filter(|key| frame.textures.contains_key(key))
        .collect();
    let active_probe = frame
        .reflection_probe
        .as_ref()
        .filter(|p| p.intensity > 0.0);
    let refractive_instances = frame
        .instances
        .iter()
        .filter(|inst| inst.material.transmission.is_active())
        .count();
    let (refraction_active, refraction_fallback_reason) = if refractive_instances == 0 {
        (false, None)
    } else if !p.hdr_pipeline {
        (
            false,
            Some(
                "post_fx.hdr_pipeline must be enabled for depth-aware screen-space refraction"
                    .to_string(),
            ),
        )
    } else if !hdr_caps.supported {
        (false, Some(hdr_caps.reason.to_string()))
    } else if !hdr_caps.copy_src_hdr || !hdr_caps.copy_src_depth {
        (
            false,
            Some(
                "adapter lacks COPY_SRC/COPY_DST support on Rgba16Float or Depth32Float targets for opaque refraction snapshots"
                    .to_string(),
            ),
        )
    } else {
        (true, None)
    };
    let (sun_light_filter_active, sun_light_filter_fallback_reason) =
        match super::resolve_sun_light_filter(&frame.sun) {
            Ok(Some((key, _))) if frame.textures.contains_key(&key) => (true, None),
            Ok(Some((key, _))) => (
                false,
                Some(format!("sun.light_filter texture key {key} is missing")),
            ),
            Ok(None) => (false, None),
            Err(reason) => (false, Some(reason.to_string())),
        };
    let (msaa_samples, msaa_fallback_reason) = if p.msaa_samples != 4 {
        (1, None)
    } else if p.hdr_pipeline {
        if !hdr_caps.supported {
            (1, Some(hdr_caps.reason.to_string()))
        } else if let Some(reason) = msaa_caps.fallback_reason(true) {
            (1, Some(reason.to_string()))
        } else {
            (4, None)
        }
    } else if let Some(reason) = msaa_caps.fallback_reason(false) {
        (1, Some(reason.to_string()))
    } else {
        (4, None)
    };
    FrameRenderingTelemetry {
        backend: backend.to_string(),
        hdr_active,
        hdr_fallback_reason: (!hdr_caps.supported).then(|| hdr_caps.reason.to_string()),
        bloom: hdr_active && p.bloom.enabled && p.bloom.intensity > 0.0 && p.bloom.mip_levels > 0,
        contact_ao: hdr_active && p.contact_ao.enabled && p.contact_ao.strength > 0.0,
        ssgi: hdr_active && p.ssgi.enabled && p.ssgi.intensity > 0.0,
        dof: hdr_active && p.dof.enabled && p.dof.max_blur_px > 0.0,
        spatial_aa: hdr_active && p.spatial_aa.enabled && p.spatial_aa.strength > 0.0,
        dither: hdr_active && p.dither,
        sss_lut: frame
            .instances
            .iter()
            .any(|inst| inst.material.sss_strength > 0.0),
        shadows: frame.sun.casts_shadow,
        transparent_background: frame.environment.transparent_background && !p.hdr_pipeline,
        point_shadow_lights,
        point_shadow_face_size,
        planar_reflection_active,
        planar_reflection_width,
        planar_reflection_height,
        planar_reflection_filter_mips,
        planar_reflection_fallback_reason,
        local_fog_volumes,
        sun_shaft_steps,
        area_lights: area_light::active_area_light_count(&frame.area_lights),
        surface_shaders: active_surface_shaders.len(),
        surface_shaders_registered: frame.surface_shaders.len(),
        lightmaps: active_lightmaps.len(),
        diffuse_irradiance_instances: frame
            .instances
            .iter()
            .filter(|inst| inst.diffuse_irradiance.is_some())
            .count(),
        sun_shadow_cascades: if !frame.sun.casts_shadow {
            0
        } else if frame.sun.shadow_cascade.is_some() {
            2
        } else {
            1
        },
        reflection_probe_active: active_probe.is_some(),
        reflection_probe_size: active_probe.map_or(0, |p| p.data.base_size()),
        refraction_active,
        refractive_instances,
        refraction_fallback_reason,
        sun_light_filter_active,
        sun_light_filter_fallback_reason,
        surface_field_active: super::resolve_surface_field(frame).is_some(),
        msaa_samples,
        msaa_fallback_reason,
    }
}
