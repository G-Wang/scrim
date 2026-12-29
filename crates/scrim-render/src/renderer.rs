//! Headless and caller-supplied target `wgpu` PBR/lit renderer (`Renderer`, `RenderConfig`,
//! `BackendPref`, `AdapterSummary`).
//!
//! Operates completely without a window or display server — works identically
//! on Lavapipe software Vulkan (CI / containers), NVIDIA/AMD hardware Vulkan,
//! Metal, and DX12, with zero process-wide mutable globals.

use crate::image::RenderedImage;
use crate::ir::{Camera, Frame, Instance, MAX_POINT_LIGHTS, PreparedFrame, Primitive, render_err};
use crate::mesh::{Aabb, MeshData, SkinInfluence, Vertex, generate_primitive};
use bytemuck::{Pod, Zeroable};
use scrim_core::Error;
use scrim_core::glam::{Mat4, Vec3, Vec4};
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f32::consts::PI;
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
mod frustum;
#[cfg(test)]
mod frustum_tests;
mod highlight;
#[cfg(test)]
mod highlight_tests;
mod mesh_cache;
#[cfg(test)]
mod mesh_cache_tests;
#[cfg(test)]
mod pbr_material_tests;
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
mod skin;
#[cfg(test)]
mod skin_tests;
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
pub use mesh_cache::{MAX_CACHED_CUSTOM_MESHES, MAX_CUSTOM_MESH_CACHE_BYTES};
pub use surface_shader::MAX_SURFACE_SHADER_CACHE_PIPELINES;
pub use texture::{MAX_CACHED_TEXTURES, MAX_TEXTURE_CACHE_BYTES};
pub use timing::{
    CpuTimingBreakdown, FrameTimingReport, GpuPassTiming, GpuTimingReport, GpuTimingStatus,
};

/// Maximum offscreen viewport width or height.
pub const MAX_DIMENSION: u32 = 4096;
/// Minimum shadow map resolution.
pub const MIN_SHADOW_SIZE: u32 = 128;
/// Maximum number of distinct procedural primitive GPU meshes retained across frames.
pub const MAX_CACHED_PRIMITIVES: usize = 512;
/// Maximum aggregate vertex + index + skin-influence bytes uploaded for custom meshes in a single frame (128 MiB).
pub const MAX_CUSTOM_MESH_FRAME_BYTES: u64 = 128 * 1024 * 1024;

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
    /// Number of distinct active baked diffuse lightmap textures referenced by instances in this frame.
    #[serde(default)]
    pub lightmaps: usize,
    /// Number of instances supplying opt-in per-instance L1 directional diffuse irradiance.
    #[serde(default)]
    pub diffuse_irradiance_instances: usize,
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
    /// Total translucent 3D geometry draw calls across all views.
    pub translucent_draws: usize,
    /// Total shadow-map geometry draw calls across all views.
    pub shadow_draws: usize,
    /// Number of directional shadow depth passes executed (`1` per frame submission, shared across
    /// multiview cameras; `shadow_draws` is `0` when `sun.casts_shadow` is `false`).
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
    /// Per-view draw breakdown in camera order (`per_view.len() == views`).
    pub per_view: Vec<ViewRenderStats>,
}

/// Maximum bounded in-flight frame window supported by [`FramePacer::new`].
pub const MAX_IN_FLIGHT_FRAMES: usize = 64;

#[derive(Clone, Debug)]
struct PacerQueue<T> {
    max_in_flight: usize,
    in_flight: VecDeque<T>,
}

impl<T: Clone> PacerQueue<T> {
    fn new(max_in_flight: usize) -> Result<Self, Error> {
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
    fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    #[inline]
    fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    fn pace_with(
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

    fn drain_with(&mut self, mut wait: impl FnMut(T) -> Result<(), Error>) -> Result<(), Error> {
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointLightGpu {
    pos_range: [f32; 4],
    color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniformsGpu {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_top: [f32; 4],
    sky_horizon: [f32; 4],
    ground_color: [f32; 4],
    fog_color: [f32; 4],
    point_lights: [PointLightGpu; MAX_POINT_LIGHTS],
    refl_params: [f32; 4],
    time_params: [f32; 4],
}
const LIGHT_VIEW_PROJ_OFFSET: u64 = std::mem::offset_of!(FrameUniformsGpu, light_view_proj) as u64;
const _: () = assert!(LIGHT_VIEW_PROJ_OFFSET == 64);
const _: () = assert!(size_of::<FrameUniformsGpu>() == 576);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceGpu {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    albedo: [f32; 4],
    pbr: [f32; 4],
    emissive: [f32; 4],
    uv_transform: [f32; 4],
    pbr_ext: [f32; 4],
    surface_sss: [f32; 4],
    surface_fuzz: [f32; 4],
    contact_shading: [f32; 4],
    contact_shading_ext: [f32; 4],
    billboard: [f32; 4],
    surface_params: [[f32; 4]; 4],
    lightmap_uv_transform: [f32; 4],
    lightmap_params: [f32; 4],
    diffuse_irradiance_r: [f32; 4],
    diffuse_irradiance_g: [f32; 4],
    diffuse_irradiance_b: [f32; 4],
}
const _: () = assert!(size_of::<InstanceGpu>() == 432);

struct GpuMesh {
    vb: wgpu::Buffer,
    skin_vb: Option<wgpu::Buffer>,
    lm_vb: Option<wgpu::Buffer>,
    ib: wgpu::Buffer,
    index_count: u32,
}

#[derive(Clone, Copy)]
struct SurfacePipelineResolver<'a> {
    cache: &'a surface_shader::SurfaceShaderCache,
    ephemeral: &'a BTreeMap<surface_shader::SurfacePipelineKey, wgpu::RenderPipeline>,
    target: surface_shader::SurfaceTargetFormat,
    blend: surface_shader::SurfaceBlendMode,
    reflection_cw: bool,
}

impl<'a> SurfacePipelineResolver<'a> {
    fn resolve(&self, shader_hash: [u64; 2], skinned: bool) -> Option<&'a wgpu::RenderPipeline> {
        let key = surface_shader::SurfacePipelineKey {
            shader_hash,
            target: self.target,
            blend: self.blend,
            skinned,
            reflection_cw: self.reflection_cw,
        };
        self.cache.get(&key).or_else(|| self.ephemeral.get(&key))
    }
}

/// Shared contiguous-run draw emitter across solid shadow, masked shadow, main opaque,
/// and main translucent passes. Tracks pipeline/material/skin bind state and asserts
/// preflight invariants in debug builds so skinned or custom-shader draws cannot be
/// silently skipped.
struct RunEmitter<'a> {
    static_pipe: &'a wgpu::RenderPipeline,
    skin_pipe: Option<&'a wgpu::RenderPipeline>,
    surface_resolver: Option<SurfacePipelineResolver<'a>>,
    frame_bg: &'a wgpu::BindGroup,
    shadow_bg: Option<&'a wgpu::BindGroup>,
    textures: &'a texture::TextureCache,
    skin_upload: Option<&'a skin::SkinFrameUpload>,
    mat_slot: Option<u32>,
    skin_slot: u32,
    bind_lightmap_vb: bool,
    bound_pipeline: Option<(bool, Option<[u64; 2]>)>,
    bound_mat: Option<texture::MaterialTextureKey>,
    bound_skin_off: Option<u32>,
    draws: usize,
}

impl<'a> RunEmitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        static_pipe: &'a wgpu::RenderPipeline,
        skin_pipe: Option<&'a wgpu::RenderPipeline>,
        surface_resolver: Option<SurfacePipelineResolver<'a>>,
        frame_bg: &'a wgpu::BindGroup,
        shadow_bg: Option<&'a wgpu::BindGroup>,
        textures: &'a texture::TextureCache,
        skin_upload: Option<&'a skin::SkinFrameUpload>,
        mat_slot: Option<u32>,
        skin_slot: u32,
        bind_lightmap_vb: bool,
    ) -> Self {
        Self {
            static_pipe,
            skin_pipe,
            surface_resolver,
            frame_bg,
            shadow_bg,
            textures,
            skin_upload,
            mat_slot,
            skin_slot,
            bind_lightmap_vb,
            bound_pipeline: None,
            bound_mat: None,
            bound_skin_off: None,
            draws: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &GpuMesh,
        skin_palette: Option<u64>,
        surface_shader: Option<[u64; 2]>,
        mat_key: texture::MaterialTextureKey,
        start: u32,
        end: u32,
    ) {
        if let Some(pal_key) = skin_palette {
            let pipe = if let Some(hash) = surface_shader {
                self.surface_resolver
                    .as_ref()
                    .and_then(|r| r.resolve(hash, true))
            } else {
                self.skin_pipe
            };
            let (Some(pipe), Some(upload), Some(skin_vb)) =
                (pipe, self.skin_upload, mesh.skin_vb.as_ref())
            else {
                debug_assert!(
                    false,
                    "skinned draw missing prepared pipeline/upload/skin_vb"
                );
                return;
            };
            let Some(&off) = upload.offsets.get(&pal_key) else {
                debug_assert!(false, "skinned draw missing planned skin palette offset");
                return;
            };
            let desired = (true, surface_shader);
            if self.bound_pipeline != Some(desired) {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, self.frame_bg, &[]);
                if let Some(sbg) = self.shadow_bg {
                    pass.set_bind_group(1, sbg, &[]);
                }
                self.bound_pipeline = Some(desired);
                self.bound_mat = None;
                self.bound_skin_off = None;
            }
            if let Some(mslot) = self.mat_slot
                && self.bound_mat != Some(mat_key)
            {
                pass.set_bind_group(mslot, self.textures.group(mat_key), &[]);
                self.bound_mat = Some(mat_key);
            }
            if self.bound_skin_off != Some(off) {
                pass.set_bind_group(self.skin_slot, &upload.bind_group, &[off]);
                self.bound_skin_off = Some(off);
            }
            pass.set_vertex_buffer(0, mesh.vb.slice(..));
            pass.set_vertex_buffer(1, skin_vb.slice(..));
            if self.bind_lightmap_vb {
                pass.set_vertex_buffer(2, mesh.lm_vb.as_ref().unwrap_or(&mesh.vb).slice(..));
            }
            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, start..end);
            self.draws += 1;
        } else {
            let pipe = if let Some(hash) = surface_shader {
                let Some(p) = self
                    .surface_resolver
                    .as_ref()
                    .and_then(|r| r.resolve(hash, false))
                else {
                    debug_assert!(
                        false,
                        "static draw missing prepared surface shader pipeline"
                    );
                    return;
                };
                p
            } else {
                self.static_pipe
            };
            let desired = (false, surface_shader);
            if self.bound_pipeline != Some(desired) {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, self.frame_bg, &[]);
                if let Some(sbg) = self.shadow_bg {
                    pass.set_bind_group(1, sbg, &[]);
                }
                self.bound_pipeline = Some(desired);
                self.bound_mat = None;
                self.bound_skin_off = None;
            }
            if let Some(mslot) = self.mat_slot
                && self.bound_mat != Some(mat_key)
            {
                pass.set_bind_group(mslot, self.textures.group(mat_key), &[]);
                self.bound_mat = Some(mat_key);
            }
            pass.set_vertex_buffer(0, mesh.vb.slice(..));
            if self.bind_lightmap_vb {
                pass.set_vertex_buffer(1, mesh.lm_vb.as_ref().unwrap_or(&mesh.vb).slice(..));
            }
            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, start..end);
            self.draws += 1;
        }
    }
}

/// PBR/lit `wgpu` renderer with bounded per-instance mesh caching,
/// 2-pass opaque + back-to-front translucent rendering, and zero process-wide mutable globals.
pub struct Renderer {
    cfg: RenderConfig,
    adapter_summary: AdapterSummary,
    label_passes: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene_shader: wgpu::ShaderModule,
    shadow_mask_shader: wgpu::ShaderModule,
    frame_bgl: wgpu::BindGroupLayout,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_bind_group: wgpu::BindGroup,
    main_pl: wgpu::PipelineLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_mask_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    translucent_pipeline: wgpu::RenderPipeline,
    transparent_translucent_pipeline: Option<wgpu::RenderPipeline>,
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
    shadow_sampler: wgpu::Sampler,
    sss_lut_view: wgpu::TextureView,
    ltc_lut_view: wgpu::TextureView,
    area_light_uniform_buf: wgpu::Buffer,
    area_light_active_last_frame: bool,
    point_shadow_fallback_view: wgpu::TextureView,
    point_shadow_uniform_buf: wgpu::Buffer,
    point_shadow_atlas: Option<point_shadow::PointShadowAtlas>,
    point_shadow_active_last_frame: bool,
    planar_refl_fallback_view: wgpu::TextureView,
    planar_reflection: Option<planar_reflection::PlanarReflectionState>,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
    primitive_cache: BTreeMap<String, GpuMesh>,
    custom_mesh_cache: mesh_cache::CustomMeshCache,
    #[cfg(test)]
    pub(crate) passes: PassCounts,
    textures: texture::TextureCache,
    hdr_caps: post_fx::HdrCaps,
    hdr: Option<post_fx::HdrState>,
    skin_bgl: Option<wgpu::BindGroupLayout>,
    skin: Option<skin::SkinState>,
    surface_shaders: surface_shader::SurfaceShaderCache,
    highlight: Option<highlight::Highlight>,
    last_stats: Option<FrameRenderStats>,
    timing: timing::TimingState,
}

#[cfg(test)]
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct PassCounts {
    pub(crate) mesh_uploads: usize,
    pub(crate) instance_uploads: usize,
    pub(crate) skin_uploads: usize,
    pub(crate) highlight_passes: usize,
    pub(crate) shadows: usize,
    pub(crate) shadow_draws: usize,
    pub(crate) main_draws: usize,
    pub(crate) views: usize,
}

// Device limits, not adapter limits, are enforced after device creation.
// A second render target (e.g. picking) or storage buffer must raise these caps.
fn required_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    // The shadow pass is depth-only. Sky and geometry share one RGBA target.
    // Both shader stages read the same instance buffer with no dynamic offset.
    // Three samplers (comparison, repeating material, and ClampToEdge lightmap)
    // and eleven sampled textures total (shadow + sss_lut + point_shadow_atlas +
    // planar_reflection_tex + ltc_lut_tex in group 1; base_color, normal,
    // metallic_roughness, emissive, micro_detail, lightmap in group 2) plus three
    // fragment UBOs (frame in group 0; point_shadows + area_lights in group 1).
    // Neither requires a storage texture.
    wgpu::Limits {
        max_color_attachments: 1,
        max_color_attachment_bytes_per_sample: 8, // Rgba8Unorm target cost in WebGPU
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

fn should_label_passes(info: &wgpu::AdapterInfo) -> bool {
    // Some CPU Vulkan stacks lack the command label entry points. AdapterInfo
    // exposes the driver, not the loader version. Skip pass command-buffer
    // names on this path, preserving validation, resource and encoder names.
    info.backend != wgpu::Backend::Vulkan || info.device_type != wgpu::DeviceType::Cpu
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

impl Renderer {
    /// Initializes a headless `wgpu` device (`Features::empty()` on `downlevel_defaults()`),
    /// pipelines, and offscreen targets.
    pub fn new(cfg: RenderConfig) -> Result<Self, Error> {
        Self::new_with_features(cfg, false)
    }

    /// Initializes a headless `wgpu` device, additionally requesting
    /// `wgpu::Features::TIMESTAMP_QUERY` when supported by the selected adapter
    /// so opt-in GPU pass timings ([`Self::set_timing_enabled`]) can record pass
    /// intervals without blocking. Succeeds cleanly with GPU timing reported as
    /// [`GpuTimingStatus::Unavailable`] if the adapter lacks timestamp queries.
    pub fn new_with_gpu_timestamps(cfg: RenderConfig) -> Result<Self, Error> {
        Self::new_with_features(cfg, true)
    }

    fn new_with_features(cfg: RenderConfig, opt_in_gpu_timestamps: bool) -> Result<Self, Error> {
        cfg.validate()?;

        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(instance_desc);

        let adapter = request_adapter(&instance, cfg.backend)?;
        let adapter_summary = AdapterSummary::from(adapter.get_info());
        let required_features = if opt_in_gpu_timestamps
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("scrim-render-device"),
            required_features,
            required_limits: required_limits(&adapter.limits()),
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|e| {
            render_err(format!(
                "failed to create wgpu device on adapter `{}` ({}): {e}",
                adapter_summary.name, adapter_summary.backend
            ))
        })?;

        let hdr_caps = post_fx::HdrCaps::from_adapter_and_device(&adapter, &device);
        Self::from_device_with_caps(
            device,
            queue,
            adapter_summary,
            wgpu::TextureFormat::Rgba8Unorm,
            cfg,
            hdr_caps,
        )
    }

    /// Uses a device and queue acquired together by the host, e.g. from a surface-compatible
    /// adapter. The host owns surface acquisition, configuration and presentation.
    /// Choose RGBA8 or BGRA8 Unorm, either linear or sRGB. The configuration's size
    /// governs [`render`](Self::render) only. The shadow size applies to both draw paths.
    /// The backend preference is ignored. Only native core exposes cross-device queue checks.
    /// Use downlevel limits with one storage binding in both shader stages (at least 4 bind
    /// groups, 11 sampled textures, 3 fragment UBOs, and 3 samplers — all within
    /// `wgpu::Limits::downlevel_defaults()`). Smaller instance buffers are allowed. Frames must
    /// fit the device's storage binding size.
    /// Supply `AdapterSummary::from(device.adapter_info())` for the selected device.
    /// Opaque colors use a single sRGB conversion. Translucency blends in linear light
    /// on sRGB targets and in encoded space on Unorm, as in existing captures.
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_summary: AdapterSummary,
        target_format: wgpu::TextureFormat,
        cfg: RenderConfig,
    ) -> Result<Self, Error> {
        let hdr_caps = post_fx::HdrCaps::from_device(&device);
        Self::from_device_with_caps(device, queue, adapter_summary, target_format, cfg, hdr_caps)
    }

    fn from_device_with_caps(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_summary: AdapterSummary,
        target_format: wgpu::TextureFormat,
        cfg: RenderConfig,
        hdr_caps: post_fx::HdrCaps,
    ) -> Result<Self, Error> {
        cfg.validate()?;
        if !matches!(
            target_format.remove_srgb_suffix(),
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) {
            return Err(render_err(format!(
                "unsupported render target format {target_format:?}, expected Rgba8Unorm, Bgra8Unorm, Rgba8UnormSrgb or Bgra8UnormSrgb"
            )));
        }
        let info = device.adapter_info();
        let label_passes = should_label_passes(&info);
        if AdapterSummary::from(info) != adapter_summary {
            return Err(render_err("adapter summary does not match device"));
        }
        #[cfg(not(target_family = "wasm"))]
        if let (Some(d), Some(q)) = (device.as_core(), queue.as_core())
            && q.same_device(&d).is_err()
        {
            return Err(render_err("queue belongs to another device"));
        }
        let limits = device.limits();
        let mut missing = Vec::new();
        // The device may intentionally restrict the storage binding to a small
        // number of instances. Even an empty draw needs space for one entry.
        let required = wgpu::Limits {
            max_storage_buffer_binding_size: size_of::<InstanceGpu>() as u64,
            ..required_limits(&limits)
        };
        required.check_limits_with_fail_fn(&limits, false, |field, required, allowed| {
            missing.push(format!("{field}: need {required}, got {allowed}"));
        });
        if !missing.is_empty() {
            return Err(render_err(format!(
                "insufficient device limits: {}",
                missing.join(", ")
            )));
        }
        let max_tex = limits.max_texture_dimension_2d;
        if cfg.width > max_tex || cfg.height > max_tex || cfg.shadow_size > max_tex {
            return Err(render_err(format!(
                "render dimensions {}x{} / shadow {} exceed device limit max_texture_dimension_2d={max_tex}",
                cfg.width, cfg.height, cfg.shadow_size
            )));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-pbr-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-frame-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // @group(1) ABI (shared across static, skinned, SDR, and HDR main passes):
        //   0: directional shadow map (`texture_depth_2d`)
        //   1: comparison sampler (`sampler_comparison`, shared with point-light atlas)
        //   2: pre-integrated skin SSS LUT (`texture_2d<f32>`, non-filterable)
        //   3: point-light 6-face cube shadow atlas (`texture_depth_2d`, Issue #64)
        //   4: point-light shadow uniforms (`PointShadowUniformsGpu`, Issue #64)
        //   5: planar reflection color texture (`texture_2d<f32>`, non-filterable, Issue #66)
        //   6: GGX LTC 64x128 2-band LUT (`texture_2d<f32>`, non-filterable, Issue #114)
        //   7: rectangular area-light uniforms (`AreaLightUniformsGpu`, Issue #114)
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-shadow-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<
                            point_shadow::PointShadowUniformsGpu,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<
                            area_light::AreaLightUniformsGpu,
                        >() as u64),
                    },
                    count: None,
                },
            ],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
            ],
        };

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-shadow-layout"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-shadow-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout.clone())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-sky-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let textures = texture::TextureCache::new(&device, &queue);
        let shadow_mask_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-shadow-mask-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shadow_mask.wgsl").into()),
        });
        let shadow_mask_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-shadow-mask-layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&textures.layout)],
            immediate_size: 0,
        });
        let shadow_mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-shadow-mask-pipeline"),
            layout: Some(&shadow_mask_pl),
            vertex: wgpu::VertexState {
                module: &shadow_mask_shader,
                entry_point: Some("vs_shadow_mask"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout.clone())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shadow_mask_shader,
                entry_point: Some("fs_shadow_mask"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });

        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-main-layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&shadow_bgl), Some(&textures.layout)],
            immediate_size: 0,
        });
        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-opaque-pipeline"),
            layout: Some(&main_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(vertex_layout.clone()),
                    Some(skin::vertex_layout_lightmap_uv()),
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Translucent pass: depth test on, depth write off, preserve opaque destination alpha (= 1.0).
        let translucent_pipeline =
            create_translucent_pipeline(&device, &main_pl, &shader, target_format, false);

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-frame-uniforms"),
            size: size_of::<FrameUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-color-target"),
            size: wgpu::Extent3d {
                width: cfg.width,
                height: cfg.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_view = make_depth(&device, cfg);

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-shadow-map"),
            size: wgpu::Extent3d {
                width: cfg.shadow_size,
                height: cfg.shadow_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scrim-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..wgpu::SamplerDescriptor::default()
        });
        let sss_lut_bytes = crate::sss_lut::build_sss_lut_rgba16f();
        let sss_lut_size = wgpu::Extent3d {
            width: crate::sss_lut::SSS_LUT_WIDTH,
            height: crate::sss_lut::SSS_LUT_HEIGHT,
            depth_or_array_layers: 1,
        };
        let sss_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-sss-lut"),
            size: sss_lut_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            sss_lut_tex.as_image_copy(),
            &sss_lut_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(crate::sss_lut::SSS_LUT_WIDTH * 8),
                rows_per_image: Some(crate::sss_lut::SSS_LUT_HEIGHT),
            },
            sss_lut_size,
        );
        let sss_lut_view = sss_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let ltc_lut_view = area_light::create_ltc_lut_texture(&device, &queue);
        let area_light_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-area-light-uniforms"),
            size: size_of::<area_light::AreaLightUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &area_light_uniform_buf,
            0,
            bytemuck::bytes_of(&area_light::AreaLightUniformsGpu::zeroed()),
        );

        let point_shadow_fallback_view = point_shadow::make_fallback_depth_view(&device);
        let planar_refl_fallback_view =
            planar_reflection::make_fallback_color_view(&device, &queue);
        let point_shadow_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-point-shadow-uniforms"),
            size: size_of::<point_shadow::PointShadowUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &point_shadow_uniform_buf,
            0,
            bytemuck::bytes_of(&point_shadow::PointShadowUniformsGpu::zeroed()),
        );

        let shadow_bind_group = create_shadow_bind_group(
            &device,
            &shadow_bgl,
            &shadow_view,
            &shadow_sampler,
            &sss_lut_view,
            &point_shadow_fallback_view,
            &point_shadow_uniform_buf,
            &planar_refl_fallback_view,
            &ltc_lut_view,
            &area_light_uniform_buf,
        );

        let unpadded = cfg.width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-readback-buf"),
            size: u64::from(padded_bytes_per_row) * u64::from(cfg.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let inst_buf_cap = 1usize;
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-instances-buf"),
            size: (inst_buf_cap * size_of::<InstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bg = create_frame_bind_group(&device, &frame_bgl, &uniform_buf, &inst_buf);
        let timing = timing::TimingState::new(&device, &queue);

        Ok(Self {
            cfg,
            adapter_summary,
            label_passes,
            device,
            queue,
            scene_shader: shader,
            shadow_mask_shader,
            frame_bgl,
            shadow_bgl,
            shadow_bind_group,
            main_pl,
            shadow_pipeline,
            shadow_mask_pipeline,
            sky_pipeline,
            opaque_pipeline,
            translucent_pipeline,
            transparent_translucent_pipeline: None,
            uniform_buf,
            inst_buf,
            inst_buf_cap,
            inst_shadow: Vec::new(),
            frame_bg,
            target_format,
            color_tex,
            color_view,
            depth_view,
            shadow_view,
            shadow_sampler,
            sss_lut_view,
            ltc_lut_view,
            area_light_uniform_buf,
            area_light_active_last_frame: false,
            point_shadow_fallback_view,
            point_shadow_uniform_buf,
            point_shadow_atlas: None,
            point_shadow_active_last_frame: false,
            planar_refl_fallback_view,
            planar_reflection: None,
            readback_buf,
            padded_bytes_per_row,
            primitive_cache: BTreeMap::new(),
            custom_mesh_cache: mesh_cache::CustomMeshCache::new(),
            #[cfg(test)]
            passes: PassCounts::default(),
            textures,
            hdr_caps,
            hdr: None,
            skin_bgl: None,
            skin: None,
            surface_shaders: surface_shader::SurfaceShaderCache::new(),
            highlight: None,
            last_stats: None,
            timing,
        })
    }

    #[cfg(test)]
    pub(crate) fn surface_shader_cache_stats(&self) -> (usize, usize, usize, usize) {
        self.surface_shaders.stats()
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
    /// (`device.poll(PollType::Poll)`). On Metal an initial poll may submit a
    /// deferred counter resolve. Continue polling to collect its mapped result.
    /// Never blocks or waits synchronously for the GPU.
    pub fn poll_gpu_timings(&mut self) -> Vec<GpuTimingReport> {
        self.timing.poll_harvest(&self.device)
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

    #[allow(clippy::too_many_arguments)]
    fn draw_views(
        &mut self,
        prepared: &PreparedFrame<'_>,
        instances: &[Instance],
        cameras: &[Camera],
        target: Option<&wgpu::TextureView>,
        cfg: RenderConfig,
        outer_sw: Option<scrim_core::time::StopWatch>,
        validate_ms: f64,
    ) -> Result<(Vec<RenderedImage>, Option<wgpu::SubmissionIndex>), Error> {
        let timing_on = outer_sw.is_some();
        let mut cpu_timing = CpuTimingBreakdown {
            validate_ms,
            ..CpuTimingBreakdown::default()
        };
        let frame = prepared.frame();
        debug_assert!(!cameras.is_empty() && (target.is_none() || cameras.len() == 1));
        let transparent_bg = frame.environment.transparent_background;
        let use_hdr = frame.post_fx.hdr_pipeline;
        if transparent_bg && use_hdr {
            return Err(render_err(
                "environment.transparent_background cannot be combined with post_fx.hdr_pipeline",
            ));
        }
        if use_hdr && !self.hdr_caps.supported {
            return Err(render_err(format!(
                "post_fx.hdr_pipeline is not supported on this device: {}",
                self.hdr_caps.reason
            )));
        }
        texture::device_sizes(frame, self.device.limits().max_texture_dimension_2d)?;

        let bounds_sw = timing_on.then(scrim_core::time::StopWatch::start);
        // Compute world AABBs once via PreparedFrame (reusing cached posed local bounds).
        // Non-shadow-casting instances whose world AABB overflows fail open in culling
        // (stay visible) so callers like `scrim clip` still save diagnostic sheets before
        // projection checks report the overflow, while shadow-required bounds preserve
        // exact error behavior.
        let mut world_aabbs: Vec<Option<Aabb>> = Vec::with_capacity(instances.len());
        let mut caster_bounds = None::<Aabb>;
        let mut all_bounds = None::<Aabb>;
        let mut first_all_err = None::<Error>;
        for (idx, inst) in instances.iter().enumerate() {
            let is_caster = inst.cast_shadow && !texture::translucent(frame, &inst.material);
            match prepared.instance_world_aabb(idx, inst) {
                Ok(b) => {
                    world_aabbs.push(Some(b));
                    all_bounds = Some(all_bounds.map_or(b, |a| a.union(b)));
                    if is_caster {
                        caster_bounds = Some(caster_bounds.map_or(b, |a| a.union(b)));
                    }
                }
                Err(e) => {
                    let required_for_shadow = match frame.sun.shadow_bounds {
                        Some(_) => needs_world_overflow_check(inst),
                        None => is_caster,
                    };
                    if required_for_shadow {
                        return Err(e);
                    }
                    if first_all_err.is_none() {
                        first_all_err = Some(e);
                    }
                    world_aabbs.push(None);
                }
            }
        }
        let shadow_aabb = match frame.sun.shadow_bounds {
            Some(bounds) => bounds,
            None => match caster_bounds {
                Some(b) => b,
                None => {
                    if let Some(e) = first_all_err {
                        return Err(e);
                    }
                    match all_bounds {
                        Some(b) => b,
                        None => prepared.instances_aabb(&[])?,
                    }
                }
            },
        };
        let sun_shadow = build_sun_shadow_projection(&frame.sun, shadow_aabb, cfg.shadow_size)?;
        let light_vp = sun_shadow.light_vp;
        let storage_bytes = instances.len().max(1) * size_of::<InstanceGpu>();
        let limits = self.device.limits();
        let point_shadow_plan = point_shadow::PointShadowPlan::prepare(
            frame,
            light_vp,
            limits.max_texture_dimension_2d,
        )?;
        if let Some(sw) = bounds_sw {
            cpu_timing.bounds_and_cull_ms += sw.elapsed_ms();
        }
        let upload_sw = timing_on.then(scrim_core::time::StopWatch::start);
        let max_storage = limits.max_storage_buffer_binding_size;
        let max_buf = limits.max_buffer_size;
        if storage_bytes as u64 > max_storage {
            return Err(render_err(format!(
                "instance storage buffer ({storage_bytes} bytes) exceeds device limit max_storage_buffer_binding_size={max_storage}"
            )));
        }
        if storage_bytes as u64 > max_buf {
            return Err(render_err(format!(
                "instance storage buffer ({storage_bytes} bytes) exceeds device limit max_buffer_size={max_buf}"
            )));
        }
        let skin_plan = skin::SkinUploadPlan::build(&self.device, frame, instances)?;

        // Stage ONLY referenced custom mesh misses (or skin-influence / lightmap-UV1 upgrades)
        // against the immutable cache, enforcing per-buffer device limits and total byte budget.
        let mut referenced_custom: BTreeSet<&str> = BTreeSet::new();
        let mut referenced_skinned_custom: BTreeSet<&str> = BTreeSet::new();
        let mut referenced_lightmap_custom: BTreeSet<&str> = BTreeSet::new();
        for inst in instances {
            if let Primitive::Custom(name) = &inst.mesh {
                referenced_custom.insert(name.as_str());
                if inst.skin_palette.is_some() {
                    referenced_skinned_custom.insert(name.as_str());
                }
                if inst.material.lightmap_texture.is_some()
                    && inst.material.lightmap_intensity > 0.0
                    && frame.lightmap_uvs.contains_key(name.as_str())
                {
                    referenced_lightmap_custom.insert(name.as_str());
                }
            }
        }
        let custom_stage = self.custom_mesh_cache.stage(
            &self.device,
            prepared,
            &referenced_custom,
            &referenced_skinned_custom,
            &referenced_lightmap_custom,
        )?;

        // Stage misses locally. A rejected draw must not evict the previous
        // frame's resources, resize its depth attachment or submit uniform writes.
        let mut pending = BTreeMap::new();
        let mut instance_gpu: Vec<InstanceGpu> = Vec::with_capacity(instances.len().max(1));
        let mut draw_items: Vec<DrawItem> = Vec::with_capacity(instances.len());

        for (idx, inst) in instances.iter().enumerate() {
            let key = primitive_cache_key(&inst.mesh);
            let is_custom = matches!(inst.mesh, Primitive::Custom(_));
            if !is_custom && !self.primitive_cache.contains_key(&key) && !pending.contains_key(&key)
            {
                let mesh = generate_primitive(&inst.mesh)?;
                let gpu = upload_mesh(&self.device, &key, &mesh, None, None)?;
                pending.insert(key.clone(), gpu);
            }
            let translucent = texture::translucent(frame, &inst.material);
            let alpha_masked = inst.material.alpha_cutoff.is_some();
            let mat_key = texture::material_key(&inst.material);
            let surface_shader = inst
                .material
                .surface_shader
                .and_then(|key| frame.surface_shaders.get(&key))
                .map(crate::surface_shader::SurfaceShaderData::content_hash);
            let translucent_flag = if translucent { 1.0 } else { 0.0 };
            let lightmap_intensity = if inst.material.lightmap_texture.is_some() {
                inst.material.lightmap_intensity
            } else {
                0.0
            };
            let has_lightmap_uv1 = lightmap_intensity > 0.0
                && matches!(
                    &inst.mesh,
                    Primitive::Custom(name) if frame.lightmap_uvs.contains_key(name.as_str())
                );
            instance_gpu.push(InstanceGpu {
                model: inst.model_matrix().to_cols_array_2d(),
                normal_mat: inst.normal_matrix().to_cols_array_2d(),
                albedo: inst.material.albedo,
                uv_transform: [
                    inst.material.uv_scale[0],
                    inst.material.uv_scale[1],
                    inst.material.uv_offset[0],
                    inst.material.uv_offset[1],
                ],
                pbr: [
                    inst.material.metallic,
                    inst.material.roughness,
                    inst.material.checker_scale,
                    if inst.material.micro_detail_texture.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                ],
                emissive: [
                    inst.material.emissive[0],
                    inst.material.emissive[1],
                    inst.material.emissive[2],
                    inst.material.reflection_strength,
                ],
                pbr_ext: [
                    inst.material.normal_scale,
                    inst.material.alpha_cutoff.unwrap_or(-1.0),
                    if inst.material.normal_texture.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                    if inst.material.has_uv_texture() || surface_shader.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                ],
                surface_sss: [
                    inst.material.sss_strength,
                    inst.material.sss_curvature,
                    inst.material.micro_detail_scale,
                    inst.material.micro_detail_strength,
                ],
                surface_fuzz: [
                    inst.material.fuzz_color[0],
                    inst.material.fuzz_color[1],
                    inst.material.fuzz_color[2],
                    inst.material.fuzz_strength,
                ],
                contact_shading: [
                    inst.material.contact_shading.blanch_intensity,
                    inst.material.contact_shading.shear_norm,
                    inst.material.contact_shading.crease_darkening,
                    inst.material.contact_shading.motion_fold_slope,
                ],
                contact_shading_ext: [
                    inst.material.contact_shading.contact_ao_weight,
                    inst.material.contact_shading.tension_norm,
                    inst.material.contact_shading.subcutaneous_contrast,
                    inst.material.contact_shading.fold_frequency,
                ],
                billboard: match inst.mesh {
                    Primitive::Billboard { half_extents: h } => [
                        1.0,
                        h.x * inst.scale.x.abs(),
                        h.y * inst.scale.y.abs(),
                        translucent_flag,
                    ],
                    _ => [0.0, 0.0, 0.0, translucent_flag],
                },
                surface_params: inst.material.surface_params,
                lightmap_uv_transform: [
                    inst.material.lightmap_uv_scale[0],
                    inst.material.lightmap_uv_scale[1],
                    inst.material.lightmap_uv_offset[0],
                    inst.material.lightmap_uv_offset[1],
                ],
                lightmap_params: [
                    lightmap_intensity,
                    if has_lightmap_uv1 { 1.0 } else { 0.0 },
                    0.0,
                    0.0,
                ],
                diffuse_irradiance_r: inst.diffuse_irradiance.map_or([0.0; 4], |irr| irr.r),
                diffuse_irradiance_g: inst.diffuse_irradiance.map_or([0.0; 4], |irr| irr.g),
                diffuse_irradiance_b: inst.diffuse_irradiance.map_or([0.0; 4], |irr| irr.b),
            });
            draw_items.push(DrawItem {
                idx: idx as u32,
                key: match &inst.mesh {
                    Primitive::Custom(name) => name.clone(),
                    _ => key,
                },
                is_custom,
                skin_palette: inst.skin_palette,
                surface_shader,
                mat_key,
                cast_shadow: inst.cast_shadow && !translucent,
                alpha_masked,
                translucent,
                reflective_receiver: inst.material.reflection_strength > 0.0,
            });
        }
        if instance_gpu.is_empty() {
            // Keep storage buffer non-zero so bind group validation always succeeds on empty scenes.
            instance_gpu.push(InstanceGpu::zeroed());
        }

        debug_assert_eq!(instance_gpu.len() * size_of::<InstanceGpu>(), storage_bytes);

        let has_refl_receiver = draw_items.iter().any(|d| d.reflective_receiver);
        let refl_enabled = frame
            .planar_reflection
            .filter(|_| self.hdr_caps.supported && has_refl_receiver);
        let staged_skin_bgl = if skin_plan.is_some() && self.skin_bgl.is_none() {
            Some(skin::create_skin_bgl(&self.device))
        } else {
            None
        };
        let skin_bgl_ref = self.skin_bgl.as_ref().or(staged_skin_bgl.as_ref());
        let surface_stage = self.surface_shaders.stage(
            &self.device,
            &self.main_pl,
            &self.frame_bgl,
            &self.shadow_bgl,
            &self.textures.layout,
            skin_bgl_ref,
            self.target_format,
            frame,
            instances,
            use_hdr,
            transparent_bg,
            refl_enabled.is_some(),
        )?;

        // All fallible preparation passed. Commit staged shader/mesh/primitive resources
        // and promote staged misses. Under pressure retain this frame's hits and draw
        // excess primitives or surface pipelines from the temporary frame-local maps.
        if let Some(bgl) = staged_skin_bgl {
            self.skin_bgl = Some(bgl);
        }
        let ephemeral_surface_pipelines = self.surface_shaders.commit(surface_stage);
        if self.primitive_cache.len() == MAX_CACHED_PRIMITIVES && !pending.is_empty() {
            let live: BTreeSet<&str> = draw_items
                .iter()
                .filter(|d| !d.is_custom)
                .map(|d| d.key.as_str())
                .collect();
            self.primitive_cache
                .retain(|key, _| live.contains(key.as_str()));
        }
        while self.primitive_cache.len() < MAX_CACHED_PRIMITIVES {
            let Some((key, mesh)) = pending.pop_first() else {
                break;
            };
            self.primitive_cache.insert(key, mesh);
        }
        // Resolve once per isolated instance list. No allocation, extra
        // pass or GPU object creation for absent or unmatched selections.
        let mut selected = Vec::<(usize, u32)>::new();
        let cue = frame.occluded_highlight.as_ref().filter(|cue| {
            if cue.opacity == 0.0 {
                return false;
            }
            for (i, d) in draw_items.iter().enumerate() {
                if d.translucent || !cue.ids.contains(&instances[d.idx as usize].id) {
                    continue;
                }
                if let Some((start, end)) = selected.last_mut() {
                    let first = &draw_items[*start];
                    if *end == d.idx
                        && first.key == d.key
                        && first.is_custom == d.is_custom
                        && first.mat_key == d.mat_key
                        && first.skin_palette == d.skin_palette
                    {
                        *end += 1;
                        continue;
                    }
                }
                selected.push((i, d.idx + 1));
            }
            !selected.is_empty()
        });
        if use_hdr {
            if let Some(hdr) = self.hdr.as_mut() {
                hdr.ensure_targets(&self.device, cfg.width, cfg.height, &frame.post_fx);
            } else {
                let mut hdr = post_fx::HdrState::new(
                    &self.device,
                    &self.queue,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    self.target_format,
                    self.hdr_caps.filterable_hdr,
                    cfg.width,
                    cfg.height,
                );
                hdr.ensure_targets(&self.device, cfg.width, cfg.height, &frame.post_fx);
                self.hdr = Some(hdr);
            }
        } else {
            let depth = self.depth_view.texture();
            let resized = depth.width() != cfg.width || depth.height() != cfg.height;
            if cue.is_some() {
                // Upgrade only on demand. Reuse this attachment when the
                // selection clears instead of caching a second SDR depth.
                if resized || !depth.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) {
                    self.depth_view =
                        post_fx::make_sampleable_depth(&self.device, cfg.width, cfg.height);
                }
            } else if resized {
                self.depth_view = make_depth(&self.device, cfg);
            }
        }
        let has_static_translucent = draw_items
            .iter()
            .any(|d| d.translucent && d.skin_palette.is_none());
        let has_skinned_translucent = draw_items
            .iter()
            .any(|d| d.translucent && d.skin_palette.is_some());
        if transparent_bg
            && has_static_translucent
            && self.transparent_translucent_pipeline.is_none()
        {
            self.transparent_translucent_pipeline = Some(create_translucent_pipeline(
                &self.device,
                &self.main_pl,
                &self.scene_shader,
                self.target_format,
                true,
            ));
        }
        let skin_upload = if let Some(plan) = skin_plan {
            let bgl = self
                .skin_bgl
                .get_or_insert_with(|| skin::create_skin_bgl(&self.device))
                .clone();
            let skin_state = self.skin.get_or_insert_with(|| {
                skin::SkinState::new(
                    &self.device,
                    bgl,
                    &self.scene_shader,
                    &self.shadow_mask_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                    self.target_format,
                )
            });
            if use_hdr {
                skin_state.ensure_hdr_pipelines(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                );
            }
            if transparent_bg && has_skinned_translucent {
                skin_state.ensure_transparent_translucent_pipeline(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                    self.target_format,
                );
            }
            let upload = plan.upload(&self.device, &self.queue, &skin_state.bgl, frame);
            #[cfg(test)]
            {
                self.passes.skin_uploads += 1;
            }
            Some(upload)
        } else {
            None
        };
        self.textures.prepare(
            &self.device,
            &self.queue,
            frame,
            instances,
            MAX_TEXTURE_CACHE_BYTES,
        );
        if cue.is_some() {
            let skinned = selected
                .iter()
                .any(|(i, _)| draw_items[*i].skin_palette.is_some());
            self.prepare_highlight(cfg, skinned);
        }
        let custom_hits = custom_stage.hits;
        let custom_misses = custom_stage.misses;
        let custom_rehash_bytes = custom_stage.rehash_bytes;
        self.custom_mesh_cache.commit(custom_stage);
        let custom_cache_bytes = self.custom_mesh_cache.bytes();

        if instance_gpu.len() > self.inst_buf_cap {
            let max_slots = (max_storage.min(max_buf) / (size_of::<InstanceGpu>() as u64)) as usize;
            let new_cap = instance_gpu
                .len()
                .next_power_of_two()
                .min(max_slots)
                .max(instance_gpu.len());
            self.inst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scrim-instances-buf"),
                size: (new_cap * size_of::<InstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.inst_buf_cap = new_cap;
            self.frame_bg = create_frame_bind_group(
                &self.device,
                &self.frame_bgl,
                &self.uniform_buf,
                &self.inst_buf,
            );
            self.inst_shadow.clear();
        }

        let (instance_uploads, instance_uploaded_bytes) =
            if let Some((first, last)) = diff_instance_span(&self.inst_shadow, &instance_gpu) {
                let dirty_slice = bytemuck::cast_slice(&instance_gpu[first..=last]);
                let byte_offset = (first * size_of::<InstanceGpu>()) as u64;
                self.queue
                    .write_buffer(&self.inst_buf, byte_offset, dirty_slice);
                if self.inst_shadow.len() < instance_gpu.len() {
                    self.inst_shadow
                        .resize(instance_gpu.len(), InstanceGpu::zeroed());
                }
                self.inst_shadow[first..=last].copy_from_slice(&instance_gpu[first..=last]);
                (1usize, dirty_slice.len())
            } else {
                (0usize, 0usize)
            };

        let mut need_shadow_bg_rebuild = false;
        if point_shadow_plan.active_count > 0 {
            let need_atlas = self
                .point_shadow_atlas
                .as_ref()
                .is_none_or(|a| a.face_size != point_shadow_plan.face_size);
            if need_atlas {
                let atlas =
                    point_shadow::PointShadowAtlas::new(&self.device, point_shadow_plan.face_size);
                self.point_shadow_atlas = Some(atlas);
                need_shadow_bg_rebuild = true;
            }
            if let Some(atlas) = self.point_shadow_atlas.as_ref() {
                self.queue.write_buffer(
                    &self.point_shadow_uniform_buf,
                    0,
                    bytemuck::bytes_of(&point_shadow_plan.uniforms),
                );
                self.queue.write_buffer(
                    &atlas.vp_staging_buf,
                    0,
                    bytemuck::cast_slice(&point_shadow_plan.vp_staging),
                );
            }
            self.point_shadow_active_last_frame = true;
        } else if self.point_shadow_active_last_frame {
            self.queue.write_buffer(
                &self.point_shadow_uniform_buf,
                0,
                bytemuck::cast_slice(&[0.0f32; 4]),
            );
            self.point_shadow_active_last_frame = false;
        }

        if area_light::active_area_light_count(&frame.area_lights) > 0 {
            let area_uniforms = area_light::build_area_light_uniforms(&frame.area_lights);
            self.queue.write_buffer(
                &self.area_light_uniform_buf,
                0,
                bytemuck::bytes_of(&area_uniforms),
            );
            self.area_light_active_last_frame = true;
        } else if self.area_light_active_last_frame {
            self.queue.write_buffer(
                &self.area_light_uniform_buf,
                0,
                bytemuck::cast_slice(&[0.0f32; 4]),
            );
            self.area_light_active_last_frame = false;
        }

        if let Some(refl_cfg) = refl_enabled {
            let max_tex = self.device.limits().max_texture_dimension_2d;
            let (refl_w, refl_h) = planar_reflection::reflection_target_dims(
                cfg.width,
                cfg.height,
                refl_cfg.resolution_scale,
                max_tex,
            );
            let refl_mip_levels =
                planar_reflection::effective_mip_levels(refl_w, refl_h, refl_cfg.filter_mips);
            if let Some(refl) = self.planar_reflection.as_mut() {
                if refl.ensure_size(
                    &self.device,
                    refl_w,
                    refl_h,
                    refl_mip_levels,
                    self.hdr_caps.filterable_hdr,
                ) {
                    need_shadow_bg_rebuild = true;
                }
            } else {
                let point_view = self
                    .point_shadow_atlas
                    .as_ref()
                    .map_or(&self.point_shadow_fallback_view, |a| &a.view);
                let refl_shadow_bg = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bgl,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.sss_lut_view,
                    point_view,
                    &self.point_shadow_uniform_buf,
                    &self.planar_refl_fallback_view,
                    &self.ltc_lut_view,
                    &self.area_light_uniform_buf,
                );
                self.planar_reflection = Some(planar_reflection::PlanarReflectionState::new(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                    refl_shadow_bg,
                    refl_w,
                    refl_h,
                    refl_mip_levels,
                    self.hdr_caps.filterable_hdr,
                ));
                need_shadow_bg_rebuild = true;
            }
            if let Some(skin_state) = self.skin.as_mut() {
                skin_state.ensure_reflection_pipelines(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                );
            }
        }
        if need_shadow_bg_rebuild {
            self.rebuild_shadow_bind_groups();
        }
        if let Some(sw) = upload_sw {
            cpu_timing.upload_prep_ms += sw.elapsed_ms();
        }

        #[cfg(test)]
        {
            self.passes.mesh_uploads += custom_misses;
            self.passes.instance_uploads += instance_uploads;
        }

        // Each camera gets its own submit before the next uniform write. Meshes,
        // instances, materials, skin palettes, and the light-space shadow textures are shared.
        let next_frame_seq = self.timing.frame_seq.saturating_add(1);
        let mut frame_stats = FrameRenderStats {
            views: cameras.len(),
            instance_count: instances.len(),
            mesh_uploads: custom_misses,
            custom_mesh_cache_hits: custom_hits,
            custom_mesh_cache_misses: custom_misses,
            custom_mesh_cache_bytes: custom_cache_bytes,
            custom_mesh_rehash_bytes: custom_rehash_bytes,
            instance_uploads,
            instance_uploaded_bytes,
            skin_uploads: usize::from(skin_upload.is_some()),
            per_view: Vec::with_capacity(cameras.len()),
            ..FrameRenderStats::default()
        };
        let mut images = Vec::new();
        let mut submission: Option<wgpu::SubmissionIndex> = None;
        let mut visible_mask = Vec::with_capacity(instances.len());
        let mut refl_visible_mask = Vec::with_capacity(instances.len());
        for (view, camera) in cameras.iter().enumerate() {
            #[cfg(test)]
            {
                self.passes.views += 1;
            }
            let view_upload_sw = timing_on.then(scrim_core::time::StopWatch::start);
            let mut uniforms = build_frame_uniforms(frame, camera, cfg, sun_shadow);
            uniforms.ground_color[3] = f32::from(self.target_format.has_srgb_suffix());
            let main_view_proj = Mat4::from_cols_array_2d(&uniforms.view_proj);
            if let Some(sw) = view_upload_sw {
                cpu_timing.upload_prep_ms += sw.elapsed_ms();
            }

            let cull_sw = timing_on.then(scrim_core::time::StopWatch::start);
            let frustum = frustum::Frustum::from_view_proj(main_view_proj);
            let (view_visible, view_has_refl_receiver) =
                cull_view_instances(frustum, &draw_items, &world_aabbs, &mut visible_mask);
            let view_culled = instances.len() - view_visible;
            if let Some(sw) = cull_sw {
                cpu_timing.bounds_and_cull_ms += sw.elapsed_ms();
            }

            let view_upload_sw = timing_on.then(scrim_core::time::StopWatch::start);
            // Skip Pass 0r when this view's conservative main frustum mask contains no
            // reflective receiver. Unknown bounds stay `true` in `visible_mask` so they remain
            // conservative, and Pass 0r still uses the separate mirrored frustum for casters.
            let refl_plan = if view_has_refl_receiver {
                refl_enabled.and_then(|refl_cfg| {
                    planar_reflection::build_mirrored_camera_plan(
                        &uniforms,
                        camera,
                        refl_cfg,
                        main_view_proj,
                    )
                })
            } else {
                None
            };
            if let (Some(refl_cfg), Some(plan)) = (refl_enabled, refl_plan.as_ref()) {
                uniforms.cam_up[3] = 1.0;
                uniforms.refl_params = [
                    refl_cfg.plane_y,
                    refl_cfg.clip_bias,
                    0.0,
                    refl_cfg.distortion_scale,
                ];
                if let Some(refl) = self.planar_reflection.as_ref() {
                    let staged = [plan.uniforms, uniforms];
                    self.queue.write_buffer(
                        &refl.uniform_staging_buf,
                        0,
                        bytemuck::cast_slice(&staged),
                    );
                }
            }
            self.queue
                .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            if let Some(sw) = view_upload_sw {
                cpu_timing.upload_prep_ms += sw.elapsed_ms();
            }

            let mut gpu_rec = if timing_on {
                self.timing.begin_submit(&self.device, next_frame_seq, view)
            } else {
                None
            };
            let encode_sw = timing_on.then(scrim_core::time::StopWatch::start);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("scrim-render-encoder"),
                });

            let mut view_shadow_draws = 0usize;
            let mut view_refl_draws = 0usize;

            // Pass 0a: Directional shadow depth map (opaque + alpha-cutout shadow casters)
            if view == 0 {
                frame_stats.shadow_passes += 1;
                #[cfg(test)]
                {
                    self.passes.shadows += 1;
                }
                {
                    let timestamp_writes = gpu_rec
                        .as_mut()
                        .and_then(|t| t.next_pass_writes("sun_shadow", view));
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: self.label_passes.then_some("scrim-shadow-pass"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.shadow_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    if frame.sun.casts_shadow {
                        view_shadow_draws += self.encode_shadow_draws(
                            &mut pass,
                            &draw_items,
                            &pending,
                            skin_upload.as_ref(),
                        );
                    }
                }

                // Pass 0b: Selected point-light 6-face rectilinear cube atlas (unculled against
                // main camera, but culled per light range sphere and per cube-face frustum).
                if point_shadow_plan.active_count > 0
                    && let Some(atlas) = self.point_shadow_atlas.as_ref()
                {
                    let (solid_runs, masked_runs) = collect_shadow_runs(&draw_items, &world_aabbs);
                    let mut atlas_cleared = false;
                    if !solid_runs.is_empty() || !masked_runs.is_empty() {
                        let mat_bytes = size_of::<[[f32; 4]; 4]>() as u64;
                        let mut light_solid_runs = Vec::with_capacity(solid_runs.len());
                        let mut light_masked_runs = Vec::with_capacity(masked_runs.len());
                        let mut solid_ranges = Vec::new();
                        let mut masked_ranges = Vec::new();
                        for (slot, light) in point_shadow_plan.lights.iter().enumerate() {
                            filter_shadow_runs_for_light(
                                &solid_runs,
                                light.position,
                                light.range,
                                atlas.face_size,
                                &mut light_solid_runs,
                            );
                            filter_shadow_runs_for_light(
                                &masked_runs,
                                light.position,
                                light.range,
                                atlas.face_size,
                                &mut light_masked_runs,
                            );
                            if light_solid_runs.is_empty() && light_masked_runs.is_empty() {
                                continue;
                            }
                            for face in 0..6usize {
                                cull_shadow_runs_into(
                                    &solid_runs,
                                    &light_solid_runs,
                                    &draw_items,
                                    &world_aabbs,
                                    light.position,
                                    light.range,
                                    atlas.face_size,
                                    light.face_frustums[face],
                                    &mut solid_ranges,
                                );
                                cull_shadow_runs_into(
                                    &masked_runs,
                                    &light_masked_runs,
                                    &draw_items,
                                    &world_aabbs,
                                    light.position,
                                    light.range,
                                    atlas.face_size,
                                    light.face_frustums[face],
                                    &mut masked_ranges,
                                );
                                if solid_ranges.is_empty() && masked_ranges.is_empty() {
                                    continue;
                                }
                                let vp_slot = slot * 6 + face;
                                encoder.copy_buffer_to_buffer(
                                    &atlas.vp_staging_buf,
                                    (vp_slot as u64) * mat_bytes,
                                    &self.uniform_buf,
                                    LIGHT_VIEW_PROJ_OFFSET,
                                    mat_bytes,
                                );
                                let (tx, ty, tw, th) =
                                    point_shadow::tile_rect(slot, face, atlas.face_size);
                                let timestamp_writes = gpu_rec.as_mut().and_then(|t| {
                                    t.next_pass_writes(
                                        format!("point_shadow_s{slot}_f{face}"),
                                        view,
                                    )
                                });
                                let load = if !atlas_cleared {
                                    atlas_cleared = true;
                                    wgpu::LoadOp::Clear(1.0)
                                } else {
                                    wgpu::LoadOp::Load
                                };
                                let mut pass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: self
                                            .label_passes
                                            .then_some("scrim-point-shadow-pass"),
                                        color_attachments: &[],
                                        depth_stencil_attachment: Some(
                                            wgpu::RenderPassDepthStencilAttachment {
                                                view: &atlas.view,
                                                depth_ops: Some(wgpu::Operations {
                                                    load,
                                                    store: wgpu::StoreOp::Store,
                                                }),
                                                stencil_ops: None,
                                            },
                                        ),
                                        timestamp_writes,
                                        occlusion_query_set: None,
                                        multiview_mask: None,
                                    });
                                pass.set_viewport(
                                    tx as f32, ty as f32, tw as f32, th as f32, 0.0, 1.0,
                                );
                                pass.set_scissor_rect(tx, ty, tw, th);
                                view_shadow_draws += self.encode_shadow_ranges(
                                    &mut pass,
                                    &draw_items,
                                    &solid_ranges,
                                    &masked_ranges,
                                    &pending,
                                    skin_upload.as_ref(),
                                );
                                frame_stats.point_shadow_passes += 1;
                            }
                        }
                        if atlas_cleared {
                            // Restore directional sun `light_view_proj` in `uniform_buf` before Pass 0r/Pass 1.
                            let sun_slot = point_shadow_plan.active_count * 6;
                            encoder.copy_buffer_to_buffer(
                                &atlas.vp_staging_buf,
                                (sun_slot as u64) * mat_bytes,
                                &self.uniform_buf,
                                LIGHT_VIEW_PROJ_OFFSET,
                                mat_bytes,
                            );
                        }
                    }
                    if !atlas_cleared {
                        // Still clear the atlas so no stale depth survives from a prior frame
                        // (whether there were zero scene casters or every caster was culled).
                        let timestamp_writes = gpu_rec
                            .as_mut()
                            .and_then(|t| t.next_pass_writes("point_shadow_clear", view));
                        let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: self.label_passes.then_some("scrim-point-shadow-clear"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &atlas.view,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        frame_stats.point_shadow_passes += 1;
                    }
                }
            }

            // Pass 0r: Per-camera horizontal planar reflection into lazy Rgba16Float target
            if let (Some(refl_cfg), Some(plan), Some(refl)) = (
                refl_enabled,
                refl_plan.as_ref(),
                self.planar_reflection.as_ref(),
            ) {
                let uniform_bytes = size_of::<FrameUniformsGpu>() as u64;
                encoder.copy_buffer_to_buffer(
                    &refl.uniform_staging_buf,
                    0,
                    &self.uniform_buf,
                    0,
                    uniform_bytes,
                );
                let refl_frustum = frustum::Frustum::from_view_proj(plan.view_proj);
                refl_visible_mask.clear();
                for (item, &aabb) in draw_items.iter().zip(&world_aabbs) {
                    if item.reflective_receiver {
                        refl_visible_mask.push(false);
                        continue;
                    }
                    let vis = match (refl_frustum, aabb) {
                        (Some(f), Some(b)) => {
                            !planar_reflection::is_culled_by_clip_plane(
                                b,
                                refl_cfg.plane_y,
                                refl_cfg.clip_bias,
                                plan.clip_side,
                            ) && f.intersects_aabb(b)
                        }
                        (None, Some(b)) => !planar_reflection::is_culled_by_clip_plane(
                            b,
                            refl_cfg.plane_y,
                            refl_cfg.clip_bias,
                            plan.clip_side,
                        ),
                        _ => true,
                    };
                    refl_visible_mask.push(vis);
                }
                let (refl_skin_opaque, refl_skin_translucent) = match self.skin.as_ref() {
                    Some(s) => (
                        s.refl_hdr_opaque_pipeline.as_ref(),
                        s.refl_hdr_translucent_pipeline.as_ref(),
                    ),
                    None => (None, None),
                };
                {
                    let timestamp_writes = gpu_rec
                        .as_mut()
                        .and_then(|t| t.next_pass_writes("planar_reflection", view));
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: self.label_passes.then_some("scrim-planar-reflection-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &refl.color_mip_views[0],
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &refl.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&refl.sky_pipeline);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    pass.draw(0..3, 0..1);

                    let (ro, rt) = self.encode_scene_draws(
                        &mut pass,
                        &refl.opaque_pipeline,
                        &refl.translucent_pipeline,
                        refl_skin_opaque,
                        refl_skin_translucent,
                        &ephemeral_surface_pipelines,
                        surface_shader::SurfaceTargetFormat::Hdr,
                        surface_shader::SurfaceBlendMode::Translucent,
                        true,
                        &refl.reflection_pass_shadow_bg,
                        &draw_items,
                        &pending,
                        skin_upload.as_ref(),
                        instances,
                        plan.eye,
                        &refl_visible_mask,
                    );
                    view_refl_draws += ro + rt;
                }
                refl.encode_filter_mips(&mut encoder, &mut gpu_rec, view, self.label_passes);
                // Restore main camera uniforms before Pass 1.
                encoder.copy_buffer_to_buffer(
                    &refl.uniform_staging_buf,
                    uniform_bytes,
                    &self.uniform_buf,
                    0,
                    uniform_bytes,
                );
                frame_stats.reflection_passes += 1;
            }

            let final_color_view = target.unwrap_or(&self.color_view);
            let hdr_state = if use_hdr { self.hdr.as_ref() } else { None };
            let (main_color_view, main_depth_view, sky_pipe, opaque_pipe, translucent_pipe) =
                if let Some(hdr) = hdr_state {
                    (
                        &hdr.scene_hdr_view,
                        &hdr.scene_depth_view,
                        &hdr.hdr_sky_pipeline,
                        &hdr.hdr_opaque_pipeline,
                        &hdr.hdr_translucent_pipeline,
                    )
                } else {
                    debug_assert!(
                        !transparent_bg
                            || !has_static_translucent
                            || self.transparent_translucent_pipeline.is_some()
                    );
                    let translucent = if transparent_bg {
                        self.transparent_translucent_pipeline
                            .as_ref()
                            .unwrap_or(&self.translucent_pipeline)
                    } else {
                        &self.translucent_pipeline
                    };
                    (
                        final_color_view,
                        &self.depth_view,
                        &self.sky_pipeline,
                        &self.opaque_pipeline,
                        translucent,
                    )
                };
            let (skin_opaque_pipe, skin_translucent_pipe) = match (self.skin.as_ref(), use_hdr) {
                (Some(s), true) => (
                    s.hdr_opaque_pipeline.as_ref(),
                    s.hdr_translucent_pipeline.as_ref(),
                ),
                (Some(s), false) => {
                    debug_assert!(
                        !transparent_bg
                            || !has_skinned_translucent
                            || s.transparent_translucent_pipeline.is_some()
                    );
                    let translucent = if transparent_bg {
                        s.transparent_translucent_pipeline
                            .as_ref()
                            .unwrap_or(&s.translucent_pipeline)
                    } else {
                        &s.translucent_pipeline
                    };
                    (Some(&s.opaque_pipeline), Some(translucent))
                }
                (None, _) => (None, None),
            };
            let clear_color = if transparent_bg {
                wgpu::Color::TRANSPARENT
            } else {
                wgpu::Color::BLACK
            };

            // Pass 1: Sky backdrop (when opaque) -> Opaque PBR -> Back-to-front Translucent PBR
            let (view_opaque_draws, view_translucent_draws) = {
                let timestamp_writes = gpu_rec
                    .as_mut()
                    .and_then(|t| t.next_pass_writes("main", view));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: self.label_passes.then_some("scrim-main-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: main_color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_color),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: main_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                // Sky gradient backdrop (writes alpha = 1.0 across entire target; skipped when transparent)
                if !transparent_bg {
                    pass.set_pipeline(sky_pipe);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    pass.draw(0..3, 0..1);
                }

                let main_target = if use_hdr {
                    surface_shader::SurfaceTargetFormat::Hdr
                } else {
                    surface_shader::SurfaceTargetFormat::Sdr
                };
                let main_translucent_blend = if !use_hdr && transparent_bg {
                    surface_shader::SurfaceBlendMode::TransparentTranslucent
                } else {
                    surface_shader::SurfaceBlendMode::Translucent
                };
                self.encode_scene_draws(
                    &mut pass,
                    opaque_pipe,
                    translucent_pipe,
                    skin_opaque_pipe,
                    skin_translucent_pipe,
                    &ephemeral_surface_pipelines,
                    main_target,
                    main_translucent_blend,
                    false,
                    &self.shadow_bind_group,
                    &draw_items,
                    &pending,
                    skin_upload.as_ref(),
                    instances,
                    camera.eye,
                    &visible_mask,
                )
            };

            let view_main_draws = view_opaque_draws + view_translucent_draws;
            #[cfg(test)]
            {
                self.passes.shadow_draws += view_shadow_draws;
                self.passes.main_draws += view_main_draws;
            }

            // Pass 2 (optional bloom pyramid) + Pass 3 (composite + tonemap + sRGB encode)
            if let Some(hdr) = hdr_state {
                hdr.encode_post_passes(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    self.label_passes,
                    frame,
                    camera,
                    &uniforms,
                    self.target_format,
                    final_color_view,
                    gpu_rec.as_mut(),
                    view,
                );
            }

            if let Some((h, cue)) = self.highlight.as_ref().zip(cue) {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: self.label_passes.then_some("scrim-highlight-depth"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &h.selected,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: gpu_rec
                        .as_mut()
                        .and_then(|r| r.next_pass_writes("highlight_depth", view)),
                    ..Default::default()
                });
                let mut silhouette = RunEmitter::new(
                    &h.rigid,
                    h.skinned.as_ref(),
                    None,
                    &self.frame_bg,
                    Some(&self.shadow_bind_group),
                    &self.textures,
                    skin_upload.as_ref(),
                    Some(2),
                    3,
                    true,
                );
                for &(idx, end) in &selected {
                    let d = &draw_items[idx];
                    if let Some(mesh) = if d.is_custom {
                        self.custom_mesh_cache.get(&d.key)
                    } else {
                        self.primitive_cache
                            .get(&d.key)
                            .or_else(|| pending.get(&d.key))
                    } {
                        silhouette.emit(
                            &mut pass,
                            mesh,
                            d.skin_palette,
                            None,
                            d.mat_key,
                            d.idx,
                            end,
                        );
                    }
                }
                drop(pass);
                #[cfg(test)]
                {
                    self.passes.highlight_passes += 2;
                }
                let comp_ts = gpu_rec
                    .as_mut()
                    .and_then(|r| r.next_pass_writes("highlight_composite", view));
                h.composite(
                    self,
                    &mut encoder,
                    main_depth_view,
                    final_color_view,
                    camera,
                    cue,
                    comp_ts,
                );
            }
            if let Some(rec) = gpu_rec.as_ref() {
                self.timing.encode_resolve(rec, &mut encoder);
            }
            if let Some(sw) = encode_sw {
                cpu_timing.encode_ms += sw.elapsed_ms();
            }

            if target.is_some() {
                let submit_sw = timing_on.then(scrim_core::time::StopWatch::start);
                let submitted = self.submit_encoder(encoder)?;
                if let Some(sw) = submit_sw {
                    cpu_timing.submit_ms += sw.elapsed_ms();
                }
                if let Some(rec) = gpu_rec {
                    self.timing.finish_submit(rec.into_submitted());
                }
                if timing_on {
                    let _ = self.timing.poll_harvest(&self.device);
                }
                submission = submitted;
            } else {
                images.push(
                    self.readback_timed(encoder, gpu_rec, timing_on, &mut cpu_timing)
                        .map_err(|e| {
                            render_err(format!("camera index {view} (zero-based): {}", e.message))
                        })?,
                );
            }

            frame_stats.main_draws += view_main_draws;
            frame_stats.opaque_draws += view_opaque_draws;
            frame_stats.translucent_draws += view_translucent_draws;
            frame_stats.shadow_draws += view_shadow_draws;
            frame_stats.reflection_draws += view_refl_draws;
            frame_stats.per_view.push(ViewRenderStats {
                instance_count: instances.len(),
                visible_instances: view_visible,
                culled_instances: view_culled,
                main_draws: view_main_draws,
                opaque_draws: view_opaque_draws,
                translucent_draws: view_translucent_draws,
                shadow_draws: view_shadow_draws,
                reflection_draws: view_refl_draws,
            });
        }
        self.last_stats = Some(frame_stats);
        if let Some(sw) = outer_sw {
            cpu_timing.total_wall_ms = sw.elapsed_ms();
            self.timing.frame_seq = next_frame_seq;
            self.timing.sample_count = self.timing.sample_count.saturating_add(1);
            let gpu = self
                .timing
                .snapshot_gpu_report(next_frame_seq, cameras.len().saturating_sub(1));
            self.timing.last_report = Some(FrameTimingReport {
                frame_seq: next_frame_seq,
                backend: self.adapter_summary.backend.clone(),
                target_size: [cfg.width, cfg.height],
                cpu_clock_available: scrim_core::time::HAS_CLOCK,
                warmup_frames: self.timing.warmup_frames,
                sample_count: self.timing.sample_count,
                frames_in_flight_policy: self.timing.frames_in_flight_policy,
                cpu: cpu_timing,
                gpu,
            });
        }
        Ok((images, submission))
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

    // Native wgpu-core can reject a submit under a validation error scope.
    // Check before queuing timestamps or mapping a previous frame's bytes.
    fn submit_encoder(
        &self,
        encoder: wgpu::CommandEncoder,
    ) -> Result<Option<wgpu::SubmissionIndex>, Error> {
        let submitted = self.queue.submit([encoder.finish()]);
        #[cfg(not(target_family = "wasm"))]
        if submitted.is_none() && self.device.as_core().is_some() {
            return Err(render_err(
                "wgpu queue submission failed without returning a submission index",
            ));
        }
        Ok(submitted)
    }

    fn readback_timed(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        gpu_rec: Option<timing::ActiveSubmitTiming>,
        timing_on: bool,
        cpu_timing: &mut CpuTimingBreakdown,
    ) -> Result<RenderedImage, Error> {
        let rb_sw = timing_on.then(scrim_core::time::StopWatch::start);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.cfg.height),
                },
            },
            wgpu::Extent3d {
                width: self.cfg.width,
                height: self.cfg.height,
                depth_or_array_layers: 1,
            },
        );

        let submit_sw = timing_on.then(scrim_core::time::StopWatch::start);
        self.submit_encoder(encoder)?;
        if let Some(sw) = submit_sw {
            cpu_timing.submit_ms += sw.elapsed_ms();
        }
        if let Some(rec) = gpu_rec {
            self.timing.finish_submit(rec.into_submitted());
        }

        // RAII guard ensures `readback_buf` is always unmapped even on error/early return.
        struct UnmapGuard<'a>(&'a wgpu::Buffer);
        impl Drop for UnmapGuard<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _unmap_guard = UnmapGuard(&self.readback_buf);

        let wait_sw = timing_on.then(scrim_core::time::StopWatch::start);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| render_err(format!("wgpu device poll failed during readback: {e}")))?;
        rx.recv()
            .map_err(|_| render_err("readback channel closed before GPU map completed"))?
            .map_err(|e| render_err(format!("GPU readback map_async failed: {e}")))?;
        if let Some(sw) = wait_sw {
            cpu_timing.wait_ms += sw.elapsed_ms();
        }

        let rgba = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| render_err(format!("GPU readback get_mapped_range failed: {e}")))?;
            let unpadded = (self.cfg.width * 4) as usize;
            let padded = self.padded_bytes_per_row as usize;
            let mut rgba = Vec::with_capacity(unpadded * self.cfg.height as usize);
            for row in 0..self.cfg.height as usize {
                let start = row * padded;
                rgba.extend_from_slice(&mapped[start..start + unpadded]);
            }
            if self.target_format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm {
                for pixel in rgba.as_chunks_mut::<4>().0 {
                    pixel.swap(0, 2);
                }
            }
            rgba
        };
        drop(_unmap_guard);
        if let Some(sw) = rb_sw {
            cpu_timing.readback_ms += sw.elapsed_ms();
        }
        if timing_on {
            let _ = self.timing.poll_harvest(&self.device);
        }

        RenderedImage::new(self.cfg.width, self.cfg.height, rgba)
    }

    #[cfg(test)]
    fn readback(
        &self,
        mut encoder: wgpu::CommandEncoder,
        texture: &wgpu::Texture,
    ) -> Result<RenderedImage, Error> {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.cfg.height),
                },
            },
            wgpu::Extent3d {
                width: self.cfg.width,
                height: self.cfg.height,
                depth_or_array_layers: 1,
            },
        );

        self.submit_encoder(encoder)?;

        // RAII guard ensures `readback_buf` is always unmapped even on error/early return.
        struct UnmapGuard<'a>(&'a wgpu::Buffer);
        impl Drop for UnmapGuard<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _unmap_guard = UnmapGuard(&self.readback_buf);

        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| render_err(format!("wgpu device poll failed during readback: {e}")))?;
        rx.recv()
            .map_err(|_| render_err("readback channel closed before GPU map completed"))?
            .map_err(|e| render_err(format!("GPU readback map_async failed: {e}")))?;

        let rgba = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| render_err(format!("GPU readback get_mapped_range failed: {e}")))?;
            let unpadded = (self.cfg.width * 4) as usize;
            let padded = self.padded_bytes_per_row as usize;
            let mut rgba = Vec::with_capacity(unpadded * self.cfg.height as usize);
            for row in 0..self.cfg.height as usize {
                let start = row * padded;
                rgba.extend_from_slice(&mapped[start..start + unpadded]);
            }
            if self.target_format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm {
                for pixel in rgba.as_chunks_mut::<4>().0 {
                    pixel.swap(0, 2);
                }
            }
            rgba
        };
        drop(_unmap_guard);

        RenderedImage::new(self.cfg.width, self.cfg.height, rgba)
    }

    fn encode_shadow_draws(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        draw_items: &[DrawItem],
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
    ) -> usize {
        let mut draws = 0usize;
        let mut has_masked_casters = false;
        let mut solid = RunEmitter::new(
            &self.shadow_pipeline,
            self.skin.as_ref().map(|s| &s.shadow_pipeline),
            None,
            &self.frame_bg,
            None,
            &self.textures,
            skin_upload,
            None,
            1,
            false,
        );
        let mut i = 0usize;
        while i < draw_items.len() {
            let item = &draw_items[i];
            if !item.cast_shadow {
                i += 1;
                continue;
            }
            if item.alpha_masked {
                has_masked_casters = true;
                i += 1;
                continue;
            }
            let start = item.idx;
            let mut end = start + 1;
            let mut j = i + 1;
            while j < draw_items.len() && same_shadow_run(item, &draw_items[j], end, false) {
                end += 1;
                j += 1;
            }
            if let Some(m) = if item.is_custom {
                self.custom_mesh_cache.get(&item.key)
            } else {
                self.primitive_cache
                    .get(&item.key)
                    .or_else(|| pending.get(&item.key))
            } {
                solid.emit(pass, m, item.skin_palette, None, item.mat_key, start, end);
            }
            i = j;
        }
        draws += solid.draws;

        if has_masked_casters {
            let mut masked = RunEmitter::new(
                &self.shadow_mask_pipeline,
                self.skin.as_ref().map(|s| &s.shadow_mask_pipeline),
                None,
                &self.frame_bg,
                None,
                &self.textures,
                skin_upload,
                Some(1),
                2,
                false,
            );
            let mut i = 0usize;
            while i < draw_items.len() {
                let item = &draw_items[i];
                if !item.cast_shadow || !item.alpha_masked {
                    i += 1;
                    continue;
                }
                let start = item.idx;
                let mut end = start + 1;
                let mut j = i + 1;
                while j < draw_items.len() && same_shadow_run(item, &draw_items[j], end, true) {
                    end += 1;
                    j += 1;
                }
                if let Some(m) = if item.is_custom {
                    self.custom_mesh_cache.get(&item.key)
                } else {
                    self.primitive_cache
                        .get(&item.key)
                        .or_else(|| pending.get(&item.key))
                } {
                    masked.emit(pass, m, item.skin_palette, None, item.mat_key, start, end);
                }
                i = j;
            }
            draws += masked.draws;
        }
        draws
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shadow_ranges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        draw_items: &[DrawItem],
        solid_ranges: &[ShadowDrawRange],
        masked_ranges: &[ShadowDrawRange],
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
    ) -> usize {
        let mut draws = 0usize;
        if !solid_ranges.is_empty() {
            let mut solid = RunEmitter::new(
                &self.shadow_pipeline,
                self.skin.as_ref().map(|s| &s.shadow_pipeline),
                None,
                &self.frame_bg,
                None,
                &self.textures,
                skin_upload,
                None,
                1,
                false,
            );
            for r in solid_ranges {
                let item = &draw_items[r.first_item];
                if let Some(m) = if item.is_custom {
                    self.custom_mesh_cache.get(&item.key)
                } else {
                    self.primitive_cache
                        .get(&item.key)
                        .or_else(|| pending.get(&item.key))
                } {
                    solid.emit(
                        pass,
                        m,
                        item.skin_palette,
                        None,
                        item.mat_key,
                        r.start_idx,
                        r.end_idx,
                    );
                }
            }
            draws += solid.draws;
        }

        if !masked_ranges.is_empty() {
            let mut masked = RunEmitter::new(
                &self.shadow_mask_pipeline,
                self.skin.as_ref().map(|s| &s.shadow_mask_pipeline),
                None,
                &self.frame_bg,
                None,
                &self.textures,
                skin_upload,
                Some(1),
                2,
                false,
            );
            for r in masked_ranges {
                let item = &draw_items[r.first_item];
                if let Some(m) = if item.is_custom {
                    self.custom_mesh_cache.get(&item.key)
                } else {
                    self.primitive_cache
                        .get(&item.key)
                        .or_else(|| pending.get(&item.key))
                } {
                    masked.emit(
                        pass,
                        m,
                        item.skin_palette,
                        None,
                        item.mat_key,
                        r.start_idx,
                        r.end_idx,
                    );
                }
            }
            draws += masked.draws;
        }
        draws
    }

    fn rebuild_shadow_bind_groups(&mut self) {
        let point_view = self
            .point_shadow_atlas
            .as_ref()
            .map_or(&self.point_shadow_fallback_view, |a| &a.view);
        let refl_view = self
            .planar_reflection
            .as_ref()
            .map_or(&self.planar_refl_fallback_view, |r| &r.color_view);
        self.shadow_bind_group = create_shadow_bind_group(
            &self.device,
            &self.shadow_bgl,
            &self.shadow_view,
            &self.shadow_sampler,
            &self.sss_lut_view,
            point_view,
            &self.point_shadow_uniform_buf,
            refl_view,
            &self.ltc_lut_view,
            &self.area_light_uniform_buf,
        );
        if let Some(refl) = self.planar_reflection.as_mut() {
            // Pass 0r ALWAYS binds @binding(5) to the 1x1 fallback texture to prevent read/write hazards.
            refl.reflection_pass_shadow_bg = create_shadow_bind_group(
                &self.device,
                &self.shadow_bgl,
                &self.shadow_view,
                &self.shadow_sampler,
                &self.sss_lut_view,
                point_view,
                &self.point_shadow_uniform_buf,
                &self.planar_refl_fallback_view,
                &self.ltc_lut_view,
                &self.area_light_uniform_buf,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scene_draws<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'a>,
        opaque_pipe: &'a wgpu::RenderPipeline,
        translucent_pipe: &'a wgpu::RenderPipeline,
        skin_opaque_pipe: Option<&'a wgpu::RenderPipeline>,
        skin_translucent_pipe: Option<&'a wgpu::RenderPipeline>,
        ephemeral_surface_pipelines: &'a BTreeMap<
            surface_shader::SurfacePipelineKey,
            wgpu::RenderPipeline,
        >,
        surface_target: surface_shader::SurfaceTargetFormat,
        translucent_blend: surface_shader::SurfaceBlendMode,
        reflection_cw: bool,
        shadow_bg: &'a wgpu::BindGroup,
        draw_items: &'a [DrawItem],
        pending: &'a BTreeMap<String, GpuMesh>,
        skin_upload: Option<&'a skin::SkinFrameUpload>,
        instances: &[Instance],
        sort_eye: Vec3,
        visible_mask: &[bool],
    ) -> (usize, usize)
    where
        Self: 'a,
    {
        let mut opaque = RunEmitter::new(
            opaque_pipe,
            skin_opaque_pipe,
            Some(SurfacePipelineResolver {
                cache: &self.surface_shaders,
                ephemeral: ephemeral_surface_pipelines,
                target: surface_target,
                blend: surface_shader::SurfaceBlendMode::Opaque,
                reflection_cw,
            }),
            &self.frame_bg,
            Some(shadow_bg),
            &self.textures,
            skin_upload,
            Some(2),
            3,
            true,
        );
        let mut translucent_order = Vec::new();
        let mut i = 0usize;
        while i < draw_items.len() {
            let item = &draw_items[i];
            if !visible_mask[item.idx as usize] {
                i += 1;
                continue;
            }
            if item.translucent {
                let d2 = (instances[item.idx as usize].position - sort_eye).length_squared();
                translucent_order.push((d2, item));
                i += 1;
                continue;
            }
            let start = item.idx;
            let mut end = start + 1;
            let mut j = i + 1;
            while j < draw_items.len() {
                let next = &draw_items[j];
                if !visible_mask[next.idx as usize]
                    || next.translucent
                    || next.idx != end
                    || next.is_custom != item.is_custom
                    || next.key != item.key
                    || next.skin_palette != item.skin_palette
                    || next.surface_shader != item.surface_shader
                    || next.mat_key != item.mat_key
                {
                    break;
                }
                end += 1;
                j += 1;
            }
            if let Some(m) = if item.is_custom {
                self.custom_mesh_cache.get(&item.key)
            } else {
                self.primitive_cache
                    .get(&item.key)
                    .or_else(|| pending.get(&item.key))
            } {
                opaque.emit(
                    pass,
                    m,
                    item.skin_palette,
                    item.surface_shader,
                    item.mat_key,
                    start,
                    end,
                );
            }
            i = j;
        }
        let opaque_draws = opaque.draws;

        let mut translucent_draws = 0usize;
        if !translucent_order.is_empty() {
            translucent_order
                .sort_by(|(da, a), (db, b)| db.total_cmp(da).then_with(|| a.idx.cmp(&b.idx)));
            let mut translucent = RunEmitter::new(
                translucent_pipe,
                skin_translucent_pipe,
                Some(SurfacePipelineResolver {
                    cache: &self.surface_shaders,
                    ephemeral: ephemeral_surface_pipelines,
                    target: surface_target,
                    blend: translucent_blend,
                    reflection_cw,
                }),
                &self.frame_bg,
                Some(shadow_bg),
                &self.textures,
                skin_upload,
                Some(2),
                3,
                true,
            );
            let mut i = 0usize;
            while i < translucent_order.len() {
                let item = translucent_order[i].1;
                let start = item.idx;
                let mut end = start + 1;
                let mut j = i + 1;
                while j < translucent_order.len() {
                    let next = translucent_order[j].1;
                    if next.idx != end
                        || next.is_custom != item.is_custom
                        || next.key != item.key
                        || next.skin_palette != item.skin_palette
                        || next.surface_shader != item.surface_shader
                        || next.mat_key != item.mat_key
                    {
                        break;
                    }
                    end += 1;
                    j += 1;
                }
                if let Some(m) = if item.is_custom {
                    self.custom_mesh_cache.get(&item.key)
                } else {
                    self.primitive_cache
                        .get(&item.key)
                        .or_else(|| pending.get(&item.key))
                } {
                    translucent.emit(
                        pass,
                        m,
                        item.skin_palette,
                        item.surface_shader,
                        item.mat_key,
                        start,
                        end,
                    );
                }
                i = j;
            }
            translucent_draws = translucent.draws;
        }
        (opaque_draws, translucent_draws)
    }
}

struct DrawItem {
    idx: u32,
    key: String,
    is_custom: bool,
    skin_palette: Option<u64>,
    surface_shader: Option<[u64; 2]>,
    mat_key: texture::MaterialTextureKey,
    cast_shadow: bool,
    alpha_masked: bool,
    translucent: bool,
    reflective_receiver: bool,
}

/// Maximal contiguous run of batchable shadow casters (`draw_items[item_start..item_end]`).
struct ShadowRun {
    item_start: usize,
    item_end: usize,
    /// Union world AABB of all instances in `item_start..item_end`, or `None` if any
    /// instance in the run lacks a finite world AABB (forces per-instance fail-open check).
    union_aabb: Option<Aabb>,
}

/// Shadow run that survived per-light range-sphere filtering for a single shadowed point light.
#[derive(Clone, Copy)]
struct LightShadowRun {
    run_idx: usize,
    sphere_class: frustum::CullClass,
}

/// Contiguous visible sub-run of shadow casters emitted for a single point-shadow cube face.
#[derive(Clone, Copy)]
struct ShadowDrawRange {
    first_item: usize,
    start_idx: u32,
    end_idx: u32,
}

/// Populates `visible_mask` for a single camera view and returns
/// `(visible_count, has_visible_reflective_receiver)`.
///
/// Missing world bounds (`None`) or a degenerate frustum (`None`) fail open (`true`)
/// so culling stays conservative for both main-pass visibility and planar-reflection gating.
fn cull_view_instances(
    frustum: Option<frustum::Frustum>,
    draw_items: &[DrawItem],
    world_aabbs: &[Option<Aabb>],
    visible_mask: &mut Vec<bool>,
) -> (usize, bool) {
    debug_assert_eq!(draw_items.len(), world_aabbs.len());
    visible_mask.clear();
    let mut visible = 0usize;
    let mut has_refl_receiver = false;
    for (item, &aabb) in draw_items.iter().zip(world_aabbs) {
        let vis = match (frustum, aabb) {
            (Some(f), Some(b)) => f.intersects_aabb(b),
            _ => true,
        };
        visible_mask.push(vis);
        visible += usize::from(vis);
        if vis && item.reflective_receiver {
            has_refl_receiver = true;
        }
    }
    (visible, has_refl_receiver)
}

fn same_shadow_run(first: &DrawItem, next: &DrawItem, expected_idx: u32, masked: bool) -> bool {
    next.cast_shadow
        && next.alpha_masked == masked
        && next.idx == expected_idx
        && next.is_custom == first.is_custom
        && next.key == first.key
        && next.skin_palette == first.skin_palette
        && (!masked || next.mat_key == first.mat_key)
}

fn collect_shadow_runs(
    draw_items: &[DrawItem],
    world_aabbs: &[Option<Aabb>],
) -> (Vec<ShadowRun>, Vec<ShadowRun>) {
    debug_assert_eq!(draw_items.len(), world_aabbs.len());
    let mut solid = Vec::new();
    let mut masked = Vec::new();
    let mut i = 0usize;
    while i < draw_items.len() {
        let item = &draw_items[i];
        if !item.cast_shadow {
            i += 1;
            continue;
        }
        let is_masked = item.alpha_masked;
        let mut end_idx = item.idx + 1;
        let mut union_aabb = world_aabbs[i];
        let mut j = i + 1;
        while j < draw_items.len() && same_shadow_run(item, &draw_items[j], end_idx, is_masked) {
            union_aabb = match (union_aabb, world_aabbs[j]) {
                (Some(u), Some(b)) => Some(u.union(b)),
                _ => None,
            };
            end_idx += 1;
            j += 1;
        }
        let run = ShadowRun {
            item_start: i,
            item_end: j,
            union_aabb,
        };
        if is_masked {
            masked.push(run);
        } else {
            solid.push(run);
        }
        i = j;
    }
    (solid, masked)
}

fn filter_shadow_runs_for_light(
    runs: &[ShadowRun],
    light_pos: Vec3,
    light_range: f32,
    face_size: u32,
    out: &mut Vec<LightShadowRun>,
) {
    out.clear();
    for (run_idx, run) in runs.iter().enumerate() {
        let sphere_class = match run.union_aabb {
            Some(union) => {
                point_shadow::classify_aabb_sphere(union, light_pos, light_range, face_size)
            }
            None => frustum::CullClass::Intersecting,
        };
        if sphere_class != frustum::CullClass::Outside {
            out.push(LightShadowRun {
                run_idx,
                sphere_class,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cull_shadow_runs_into(
    runs: &[ShadowRun],
    light_runs: &[LightShadowRun],
    draw_items: &[DrawItem],
    world_aabbs: &[Option<Aabb>],
    light_pos: Vec3,
    light_range: f32,
    face_size: u32,
    face_frustum: Option<frustum::Frustum>,
    out: &mut Vec<ShadowDrawRange>,
) {
    out.clear();
    for &lr in light_runs {
        let run = &runs[lr.run_idx];
        let count = run.item_end - run.item_start;
        // Single-instance fast path: range-sphere classification already passed for this light.
        if count == 1 {
            let visible = match (face_frustum, world_aabbs[run.item_start]) {
                (Some(f), Some(aabb)) => f.intersects_aabb(aabb),
                _ => true,
            };
            if visible {
                let idx = draw_items[run.item_start].idx;
                out.push(ShadowDrawRange {
                    first_item: run.item_start,
                    start_idx: idx,
                    end_idx: idx + 1,
                });
            }
            continue;
        }

        // Multi-instance coarse check using the run's union AABB when every instance has finite bounds.
        if let Some(union) = run.union_aabb {
            let frustum_class = match face_frustum {
                Some(f) => f.classify_aabb(union),
                None => frustum::CullClass::Inside,
            };
            if frustum_class == frustum::CullClass::Outside {
                continue;
            }
            if lr.sphere_class == frustum::CullClass::Inside
                && frustum_class == frustum::CullClass::Inside
            {
                let start_idx = draw_items[run.item_start].idx;
                out.push(ShadowDrawRange {
                    first_item: run.item_start,
                    start_idx,
                    end_idx: start_idx + count as u32,
                });
                continue;
            }
        }

        // Straddling or fail-open (`union_aabb == None`) multi-instance run: split into
        // maximal contiguous visible sub-runs preserving exact submission order.
        let need_sphere_check = lr.sphere_class != frustum::CullClass::Inside;
        let mut sub_start: Option<usize> = None;
        for (offset, &aabb_opt) in world_aabbs[run.item_start..run.item_end].iter().enumerate() {
            let k = run.item_start + offset;
            let visible = match aabb_opt {
                None => true,
                Some(aabb) => {
                    let in_sphere = !need_sphere_check
                        || point_shadow::aabb_intersects_sphere(
                            aabb,
                            light_pos,
                            light_range,
                            face_size,
                        );
                    in_sphere && face_frustum.is_none_or(|f| f.intersects_aabb(aabb))
                }
            };
            if visible {
                if sub_start.is_none() {
                    sub_start = Some(k);
                }
            } else if let Some(s) = sub_start.take() {
                let start_idx = draw_items[s].idx;
                out.push(ShadowDrawRange {
                    first_item: s,
                    start_idx,
                    end_idx: start_idx + (k - s) as u32,
                });
            }
        }
        if let Some(s) = sub_start {
            let start_idx = draw_items[s].idx;
            out.push(ShadowDrawRange {
                first_item: s,
                start_idx,
                end_idx: start_idx + (run.item_end - s) as u32,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn create_shadow_bind_group(
    device: &wgpu::Device,
    shadow_bgl: &wgpu::BindGroupLayout,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    sss_lut_view: &wgpu::TextureView,
    point_shadow_view: &wgpu::TextureView,
    point_shadow_uniform_buf: &wgpu::Buffer,
    planar_refl_view: &wgpu::TextureView,
    ltc_lut_view: &wgpu::TextureView,
    area_light_uniform_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scrim-shadow-bg"),
        layout: shadow_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(sss_lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(point_shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: point_shadow_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(planar_refl_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(ltc_lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: area_light_uniform_buf.as_entire_binding(),
            },
        ],
    })
}

fn make_depth(device: &wgpu::Device, cfg: RenderConfig) -> wgpu::TextureView {
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-depth-target"),
        size: wgpu::Extent3d {
            width: cfg.width,
            height: cfg.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    depth_tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn request_adapter(instance: &wgpu::Instance, pref: BackendPref) -> Result<wgpu::Adapter, Error> {
    let try_req = |fallback: bool| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: fallback,
            apply_limit_buckets: false,
        }))
    };

    match pref {
        BackendPref::Software => {
            let hint = if cfg!(target_os = "macos") {
                "macOS Metal does not expose a CPU software adapter; pass `--backend auto` to use Metal"
            } else if cfg!(target_os = "windows") {
                "ensure Microsoft Basic Render Driver (DX12 WARP) is available or pass `--backend auto`"
            } else {
                "install `libvulkan1 mesa-vulkan-drivers` and point `VK_DRIVER_FILES` at `lvp_icd.json`"
            };
            let adapter = try_req(true).map_err(|e| {
                render_err(format!(
                    "no software fallback GPU adapter available ({hint}): {e}"
                ))
            })?;
            if adapter.get_info().device_type != wgpu::DeviceType::Cpu {
                return Err(render_err(format!(
                    "requested Software backend, but adapter `{}` reported non-CPU device_type {:?} ({hint})",
                    adapter.get_info().name,
                    adapter.get_info().device_type
                )));
            }
            Ok(adapter)
        }
        BackendPref::Hardware => {
            let adapter = try_req(false)
                .map_err(|e| render_err(format!("no hardware GPU adapter available: {e}")))?;
            if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
                return Err(render_err(format!(
                    "requested Hardware backend, but only CPU adapter `{}` was found",
                    adapter.get_info().name
                )));
            }
            Ok(adapter)
        }
        BackendPref::Auto => try_req(false).or_else(|_| try_req(true)).map_err(|e| {
            let hint = if cfg!(target_os = "macos") {
                "ensure a Metal-capable macOS environment is available"
            } else if cfg!(target_os = "windows") {
                "ensure DX12/Vulkan drivers or Microsoft Basic Render Driver (WARP) are available"
            } else {
                "on headless Linux install `libvulkan1 mesa-vulkan-drivers` for Lavapipe"
            };
            render_err(format!(
                "no hardware or software GPU adapter available ({hint}): {e}"
            ))
        }),
    }
}

fn create_frame_bind_group(
    device: &wgpu::Device,
    frame_bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    inst_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scrim-frame-bg"),
        layout: frame_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: inst_buf.as_entire_binding(),
            },
        ],
    })
}

/// Computes the minimal inclusive `[first, last]` slot span of `next` whose raw bytes
/// differ from the GPU shadow buffer `prev` (or extend beyond `prev.len()`).
///
/// Returns `None` when every slot in `0..next.len()` is already resident and byte-identical.
fn diff_instance_span(prev: &[InstanceGpu], next: &[InstanceGpu]) -> Option<(usize, usize)> {
    let mut first: Option<usize> = None;
    let mut last: usize = 0;
    for (i, n) in next.iter().enumerate() {
        let same = prev
            .get(i)
            .is_some_and(|p| bytemuck::bytes_of(p) == bytemuck::bytes_of(n));
        if !same {
            if first.is_none() {
                first = Some(i);
            }
            last = i;
        }
    }
    first.map(|f| (f, last))
}

fn upload_skin_vb(
    device: &wgpu::Device,
    label: &str,
    vertex_count: usize,
    influences: &[SkinInfluence],
) -> Result<wgpu::Buffer, Error> {
    if influences.len() != vertex_count {
        return Err(render_err(format!(
            "skin influence count {} does not match vertex count {vertex_count} for `{label}`",
            influences.len()
        )));
    }
    let bytes = bytemuck::cast_slice(influences);
    let max_buf = device.limits().max_buffer_size;
    if (bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "skin influence buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            bytes.len()
        )));
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("skin_vb:{label}")),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| {
            render_err(format!(
                "skin influence buffer map failed for `{label}`: {e}"
            ))
        })?
        .copy_from_slice(bytes);
    buf.unmap();
    Ok(buf)
}

fn upload_lightmap_uv_vb(
    device: &wgpu::Device,
    label: &str,
    vertex_count: usize,
    uvs: &[[f32; 2]],
) -> Result<wgpu::Buffer, Error> {
    if uvs.len() != vertex_count {
        return Err(render_err(format!(
            "lightmap UV count {} does not match vertex count {vertex_count} for `{label}`",
            uvs.len()
        )));
    }
    let bytes = bytemuck::cast_slice(uvs);
    let max_buf = device.limits().max_buffer_size;
    if (bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "lightmap UV buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            bytes.len()
        )));
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("lm_vb:{label}")),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| render_err(format!("lightmap UV buffer map failed for `{label}`: {e}")))?
        .copy_from_slice(bytes);
    buf.unmap();
    Ok(buf)
}

fn upload_mesh(
    device: &wgpu::Device,
    label: &str,
    mesh: &MeshData,
    influences: Option<&[SkinInfluence]>,
    lightmap_uvs: Option<&[[f32; 2]]>,
) -> Result<GpuMesh, Error> {
    let max_buf = device.limits().max_buffer_size;
    let v_bytes = bytemuck::cast_slice(&mesh.vertices);
    if (v_bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "vertex buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            v_bytes.len()
        )));
    }
    let i_bytes = bytemuck::cast_slice(&mesh.indices);
    if (i_bytes.len() as u64) > max_buf {
        return Err(render_err(format!(
            "index buffer for `{label}` ({} bytes) exceeds adapter max_buffer_size={max_buf}",
            i_bytes.len()
        )));
    }
    let skin_vb = if let Some(inf) = influences {
        Some(upload_skin_vb(device, label, mesh.vertices.len(), inf)?)
    } else {
        None
    };
    let lm_vb = if let Some(uvs) = lightmap_uvs {
        Some(upload_lightmap_uv_vb(
            device,
            label,
            mesh.vertices.len(),
            uvs,
        )?)
    } else {
        None
    };

    let vb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("vb:{label}")),
        size: v_bytes.len() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    vb.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| render_err(format!("vertex buffer map failed for `{label}`: {e}")))?
        .copy_from_slice(v_bytes);
    vb.unmap();

    let ib = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("ib:{label}")),
        size: i_bytes.len() as u64,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    ib.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| render_err(format!("index buffer map failed for `{label}`: {e}")))?
        .copy_from_slice(i_bytes);
    ib.unmap();

    Ok(GpuMesh {
        vb,
        skin_vb,
        lm_vb,
        ib,
        index_count: mesh.indices.len() as u32,
    })
}

fn needs_world_overflow_check(inst: &Instance) -> bool {
    // All built-in bounds are symmetric. When the extents, scales and
    // translation are <= 1e18, a TRS coordinate sums at most three rotated
    // products on the order of 1e36, safely below f32::MAX. Otherwise check
    // actual corners. Custom meshes may also have a posed vertex range.
    let Some(local) = crate::mesh::primitive_local_aabb(&inst.mesh) else {
        return true;
    };
    let limit = Vec3::splat(1.0e18);
    // Instance validation has already rejected non-positive scales.
    !(inst.scale.cmple(limit).all()
        && inst.position.abs().cmple(limit).all()
        && local.max.cmple(limit).all())
}

#[cfg(test)]
fn shadow_caster_aabb(prepared: &PreparedFrame<'_>, instances: &[Instance]) -> Result<Aabb, Error> {
    let bounds = prepared.bounds_for(instances, |i| {
        i.cast_shadow && !texture::translucent(prepared.frame(), &i.material)
    })?;
    match bounds {
        Some(b) => Ok(b),
        None => prepared.instances_aabb(instances),
    }
}

const LEGACY_SUN_SHADOW_NORMAL_BIAS: f32 = 0.02;
const LEGACY_SUN_SHADOW_DEPTH_BIAS: f32 = 0.0015;

#[derive(Clone, Copy, Debug)]
struct SunShadowProjection {
    light_vp: Mat4,
    normal_bias: f32,
    depth_bias: f32,
}

impl SunShadowProjection {
    #[cfg(test)]
    const fn legacy(light_vp: Mat4) -> Self {
        Self {
            light_vp,
            normal_bias: LEGACY_SUN_SHADOW_NORMAL_BIAS,
            depth_bias: LEGACY_SUN_SHADOW_DEPTH_BIAS,
        }
    }
}

fn build_sun_shadow_projection(
    sun: &crate::ir::DirectionalLight,
    bounds: Aabb,
    shadow_size: u32,
) -> Result<SunShadowProjection, Error> {
    let (center, half_diag) = bounds.center_and_half_diagonal().ok_or_else(|| {
        render_err("shadow caster scene bounds overflowed to non-finite coordinates")
    })?;
    let (radius, near) = if sun.shadow_bias.is_some() {
        let r = dmath::clamp(half_diag * 1.15, 0.01, 120.0);
        (r, r * 0.025)
    } else {
        (dmath::clamp(half_diag * 1.15, 4.0, 120.0), 0.1_f32)
    };

    let to_sun = -sun.direction.normalize();
    let eye = center + to_sun * (radius * 2.0);
    let up = if to_sun.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    // Use `-to_sun` directly so huge `center` coordinates never suffer `center - eye == 0` cancellation.
    let f = -to_sun;
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    let view = Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    );

    // Orthographic projection into right-handed WebGPU NDC (z in [0, 1]).
    let inv_r = 1.0 / radius;
    let far = radius * 4.5;
    let inv_depth = 1.0 / (near - far);
    let proj = Mat4::from_cols(
        Vec4::new(inv_r, 0.0, 0.0, 0.0),
        Vec4::new(0.0, inv_r, 0.0, 0.0),
        Vec4::new(0.0, 0.0, inv_depth, 0.0),
        Vec4::new(0.0, 0.0, near * inv_depth, 1.0),
    );
    let light_vp = proj * view;
    if !light_vp.to_cols_array().iter().all(|v| v.is_finite()) {
        return Err(render_err(
            "directional shadow view-projection matrix overflowed to non-finite values",
        ));
    }

    let (normal_bias, depth_bias) = match sun.shadow_bias {
        None => (LEGACY_SUN_SHADOW_NORMAL_BIAS, LEGACY_SUN_SHADOW_DEPTH_BIAS),
        Some(crate::ir::DirectionalShadowBias::TexelScaled {
            normal_texels,
            depth_texels,
        }) => {
            let world_texel = (2.0 * radius) / (shadow_size.max(1) as f32);
            let depth_range = far - near;
            (
                normal_texels * world_texel,
                (depth_texels * world_texel) / depth_range,
            )
        }
        Some(crate::ir::DirectionalShadowBias::Fixed {
            normal_bias,
            depth_bias,
        }) => (normal_bias, depth_bias),
    };
    if !normal_bias.is_finite() || !depth_bias.is_finite() {
        return Err(render_err(
            "directional shadow bias overflowed to non-finite values",
        ));
    }

    Ok(SunShadowProjection {
        light_vp,
        normal_bias,
        depth_bias,
    })
}

#[cfg(test)]
fn build_light_view_proj(sun_direction: Vec3, bounds: Aabb) -> Result<Mat4, Error> {
    let sun = crate::ir::DirectionalLight {
        direction: sun_direction,
        ..Default::default()
    };
    Ok(build_sun_shadow_projection(&sun, bounds, 1024)?.light_vp)
}

fn build_frame_uniforms(
    frame: &Frame,
    camera: &Camera,
    cfg: RenderConfig,
    sun_shadow: SunShadowProjection,
) -> FrameUniformsGpu {
    let view_proj = camera.view_projection(cfg.width, cfg.height);
    let f = (camera.target - camera.eye).normalize();
    let s = f.cross(camera.up.normalize()).normalize();
    let u = s.cross(f);
    let aspect = (cfg.width as f32) / (cfg.height as f32);
    let half_rad = (camera.fov_y_deg * 0.5) * (PI / 180.0);
    let (sin_h, cos_h) = dmath::sin_cos(half_rad);
    let tan_half = sin_h / cos_h;

    let cam_right = s * (aspect * tan_half);
    let cam_up = u * tan_half;
    let to_sun = -frame.sun.direction.normalize();

    let mut point_lights = [PointLightGpu::zeroed(); MAX_POINT_LIGHTS];
    for (dst, src) in point_lights.iter_mut().zip(&frame.point_lights) {
        dst.pos_range = [src.position.x, src.position.y, src.position.z, src.range];
        dst.color_intensity = [src.color[0], src.color[1], src.color[2], src.intensity];
    }

    FrameUniformsGpu {
        view_proj: view_proj.to_cols_array_2d(),
        light_view_proj: sun_shadow.light_vp.to_cols_array_2d(),
        camera_pos: [
            camera.eye.x,
            camera.eye.y,
            camera.eye.z,
            frame.environment.fog_density,
        ],
        cam_right: [
            cam_right.x,
            cam_right.y,
            cam_right.z,
            f32::from(frame.post_fx.hdr_pipeline && frame.post_fx.depth_fog),
        ],
        cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
        cam_fwd: [f.x, f.y, f.z, f32::from(frame.post_fx.hdr_pipeline)],
        sun_dir: [
            to_sun.x,
            to_sun.y,
            to_sun.z,
            if frame.sun.casts_shadow { 1.0 } else { 0.0 },
        ],
        sun_color: [
            frame.sun.color[0],
            frame.sun.color[1],
            frame.sun.color[2],
            frame.sun.intensity,
        ],
        sky_top: [
            frame.environment.sky_top[0],
            frame.environment.sky_top[1],
            frame.environment.sky_top[2],
            frame.environment.ambient_intensity,
        ],
        sky_horizon: [
            frame.environment.sky_horizon[0],
            frame.environment.sky_horizon[1],
            frame.environment.sky_horizon[2],
            1.0 / (cfg.shadow_size as f32),
        ],
        ground_color: [
            frame.environment.ground_color[0],
            frame.environment.ground_color[1],
            frame.environment.ground_color[2],
            0.0,
        ],
        fog_color: [
            frame.environment.fog_color[0],
            frame.environment.fog_color[1],
            frame.environment.fog_color[2],
            frame.point_lights.len() as f32,
        ],
        point_lights,
        refl_params: [0.0; 4],
        time_params: [
            frame.elapsed_s as f32,
            0.0,
            sun_shadow.normal_bias,
            sun_shadow.depth_bias,
        ],
    }
}

fn create_translucent_pipeline(
    device: &wgpu::Device,
    main_pl: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    transparent_background: bool,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
        ],
    };
    let (label, alpha_blend) = if transparent_background {
        (
            "scrim-transparent-translucent-pipeline",
            wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        )
    } else {
        (
            "scrim-translucent-pipeline",
            wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        )
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(main_pl),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout), Some(skin::vertex_layout_lightmap_uv())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: alpha_blend,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn compute_frame_rendering_telemetry(
    backend: &str,
    hdr_caps: post_fx::HdrCaps,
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
        lightmaps: active_lightmaps.len(),
        diffuse_irradiance_instances: frame
            .instances
            .iter()
            .filter(|inst| inst.diffuse_irradiance.is_some())
            .count(),
    }
}

#[inline]
fn f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Canonical cache key (`String`) for deduplicating identical procedural meshes on the GPU.
fn primitive_cache_key(prim: &Primitive) -> String {
    match prim {
        Primitive::Cube { half_extents: h } => format!(
            "cube:{:08x}:{:08x}:{:08x}",
            f32_bits(h.x),
            f32_bits(h.y),
            f32_bits(h.z)
        ),
        Primitive::Sphere {
            radius,
            segments,
            rings,
        } => format!("sphere:{:08x}:{segments}:{rings}", f32_bits(*radius)),
        Primitive::Cylinder {
            radius,
            half_height,
            segments,
        } => format!(
            "cyl:{:08x}:{:08x}:{segments}",
            f32_bits(*radius),
            f32_bits(*half_height)
        ),
        Primitive::Capsule {
            radius,
            half_height,
            segments,
            rings,
        } => format!(
            "cap:{:08x}:{:08x}:{segments}:{rings}",
            f32_bits(*radius),
            f32_bits(*half_height)
        ),
        Primitive::Plane {
            half_extents: h,
            subdivisions,
        } => format!(
            "plane:{:08x}:{:08x}:{subdivisions}",
            f32_bits(h.x),
            f32_bits(h.y)
        ),
        Primitive::Billboard { .. } => "billboard".to_string(),
        Primitive::Custom(name) => format!("custom:{name}"),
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
mod transparent_bg_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_labels_only_omitted_for_cpu_vulkan() {
        use wgpu::{Backend, DeviceType};
        for (device, backend, expected) in [
            (DeviceType::Cpu, Backend::Vulkan, false),
            (DeviceType::DiscreteGpu, Backend::Vulkan, true),
            (DeviceType::IntegratedGpu, Backend::Metal, true),
            (DeviceType::Cpu, Backend::Dx12, true),
        ] {
            let info = wgpu::AdapterInfo::new(device, backend);
            assert_eq!(should_label_passes(&info), expected, "{info:?}");
        }
    }

    #[test]
    fn device_limits_fit_small_adapters_and_preserve_required_bindings() {
        fn failures(adapter: &wgpu::Limits) -> Vec<&'static str> {
            let mut errors = Vec::new();
            required_limits(adapter).check_limits_with_fail_fn(adapter, false, |field, _, _| {
                errors.push(field);
            });
            errors
        }

        let mut adapter = wgpu::Limits {
            max_color_attachments: 1,
            // Vulkan budgets 16 bytes per color slot, independent of storage.
            max_color_attachment_bytes_per_sample: 16,
            max_dynamic_storage_buffers_per_pipeline_layout: 0,
            max_storage_buffers_per_shader_stage: 1,
            max_storage_buffers_in_vertex_stage: 1,
            max_storage_buffers_in_fragment_stage: 1,
            max_storage_textures_per_shader_stage: 0,
            max_storage_textures_in_vertex_stage: 0,
            max_storage_textures_in_fragment_stage: 0,
            ..wgpu::Limits::downlevel_defaults()
        };
        assert_eq!(failures(&adapter), Vec::<&str>::new());
        adapter.max_color_attachment_bytes_per_sample = 8;
        for side in [1024, 4096] {
            adapter.max_texture_dimension_2d = side;
            let required = required_limits(&adapter);
            assert_eq!(required.max_texture_dimension_2d, side);
            assert_eq!(required.max_color_attachment_bytes_per_sample, 8);
            assert_eq!(
                wgpu::TextureFormat::Rgba8Unorm.target_pixel_byte_cost(),
                Some(8)
            );
            assert!(required.max_bind_groups >= 4);
            assert!(required.max_uniform_buffers_per_shader_stage >= 3);
            assert!(required.max_sampled_textures_per_shader_stage >= 11);
            assert!(required.max_samplers_per_shader_stage >= 3);
            assert!(required.max_vertex_buffers >= 3);
            assert!(required.max_vertex_attributes >= 6);
            assert!(required.max_inter_stage_shader_variables >= 6);
            assert_eq!(failures(&adapter), Vec::<&str>::new());
        }
        macro_rules! reject {
            ($field:ident, $value:expr) => {
                let too_small = wgpu::Limits {
                    $field: $value,
                    ..adapter.clone()
                };
                assert_eq!(failures(&too_small), [stringify!($field)]);
            };
        }
        reject!(max_color_attachment_bytes_per_sample, 7);
        reject!(max_color_attachments, 0);
        reject!(max_storage_buffers_per_shader_stage, 0);
        reject!(max_storage_buffers_in_vertex_stage, 0);
        reject!(max_storage_buffers_in_fragment_stage, 0);
    }

    #[test]
    fn all_wgsl_shaders_stay_within_downlevel_budget() {
        use std::collections::BTreeSet;
        use wgpu::naga::{
            AddressSpace, ImageClass, ShaderStage, TypeInner,
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        struct StageUsage {
            sampled_textures: u32,
            storage_textures: u32,
            samplers: u32,
            ubos: u32,
            storage_buffers: u32,
        }

        impl StageUsage {
            fn max_with(self, other: Self) -> Self {
                Self {
                    sampled_textures: self.sampled_textures.max(other.sampled_textures),
                    storage_textures: self.storage_textures.max(other.storage_textures),
                    samplers: self.samplers.max(other.samplers),
                    ubos: self.ubos.max(other.ubos),
                    storage_buffers: self.storage_buffers.max(other.storage_buffers),
                }
            }
        }

        let downlevel = wgpu::Limits::downlevel_defaults();
        let req = required_limits(&downlevel);

        struct ShaderBudgetSpec {
            name: &'static str,
            src: &'static str,
            groups: usize,
            group_counts: [u32; 4],
            vs: StageUsage,
            fs: StageUsage,
        }

        // Exact live binding ledger across all 6 WGSL modules (Stewardship Rule 2).
        // Update intentionally alongside docs/DESIGN.md & required_limits when refactoring passes.
        let shaders: &[ShaderBudgetSpec] = &[
            ShaderBudgetSpec {
                name: "shader.wgsl",
                src: include_str!("shader.wgsl"),
                groups: 4,
                group_counts: [2, 8, 8, 1],
                vs: StageUsage {
                    sampled_textures: 0,
                    storage_textures: 0,
                    samplers: 0,
                    ubos: 2,
                    storage_buffers: 1,
                },
                fs: StageUsage {
                    sampled_textures: 11,
                    storage_textures: 0,
                    samplers: 3,
                    ubos: 3,
                    storage_buffers: 1,
                },
            },
            ShaderBudgetSpec {
                name: "post_fx.wgsl",
                src: include_str!("post_fx.wgsl"),
                groups: 2,
                group_counts: [6, 2, 0, 0],
                vs: StageUsage::default(),
                fs: StageUsage {
                    sampled_textures: 5,
                    storage_textures: 0,
                    samplers: 2,
                    ubos: 1,
                    storage_buffers: 0,
                },
            },
            ShaderBudgetSpec {
                name: "shadow_mask.wgsl",
                src: include_str!("shadow_mask.wgsl"),
                groups: 3,
                group_counts: [2, 2, 1, 0],
                vs: StageUsage {
                    sampled_textures: 0,
                    storage_textures: 0,
                    samplers: 0,
                    ubos: 2,
                    storage_buffers: 1,
                },
                fs: StageUsage {
                    sampled_textures: 1,
                    storage_textures: 0,
                    samplers: 1,
                    ubos: 0,
                    storage_buffers: 1,
                },
            },
            ShaderBudgetSpec {
                name: "shadow_skin.wgsl",
                src: include_str!("shadow_skin.wgsl"),
                groups: 2,
                group_counts: [2, 1, 0, 0],
                vs: StageUsage {
                    sampled_textures: 0,
                    storage_textures: 0,
                    samplers: 0,
                    ubos: 2,
                    storage_buffers: 1,
                },
                fs: StageUsage::default(),
            },
            ShaderBudgetSpec {
                name: "planar_blur.wgsl",
                src: include_str!("planar_blur.wgsl"),
                groups: 1,
                group_counts: [2, 0, 0, 0],
                vs: StageUsage::default(),
                fs: StageUsage {
                    sampled_textures: 1,
                    storage_textures: 0,
                    samplers: 1,
                    ubos: 0,
                    storage_buffers: 0,
                },
            },
            ShaderBudgetSpec {
                name: "highlight.wgsl",
                src: include_str!("highlight.wgsl"),
                groups: 1,
                group_counts: [3, 0, 0, 0],
                vs: StageUsage::default(),
                fs: StageUsage {
                    sampled_textures: 2,
                    storage_textures: 0,
                    samplers: 0,
                    ubos: 1,
                    storage_buffers: 0,
                },
            },
        ];

        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        for spec in shaders {
            let name = spec.name;
            let src = spec.src;
            let expected_groups = spec.groups;
            let expected_group_counts = spec.group_counts;
            let expected_vs = spec.vs;
            let expected_fs = spec.fs;
            let module = wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name}: WGSL parse failed: {}", e.emit_to_string(src)));
            let info = validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: Naga validation failed: {e:?}"));

            let mut groups = BTreeSet::new();
            let mut slots = BTreeSet::new();
            let mut group_counts = [0u32; 4];
            let gctx = module.to_ctx();

            for (_, gv) in module.global_variables.iter() {
                let Some(rb) = gv.binding else {
                    continue;
                };
                assert!(
                    rb.group < 4,
                    "{name}: @group({}) exceeds 4 WebGPU bind groups",
                    rb.group
                );
                assert!(
                    slots.insert((rb.group, rb.binding)),
                    "{name}: duplicate @group({}) @binding({})",
                    rb.group,
                    rb.binding
                );
                groups.insert(rb.group);
                group_counts[rb.group as usize] += 1;

                if matches!(gv.space, AddressSpace::Uniform) {
                    let ubo_bytes = u64::from(module.types[gv.ty].inner.size(gctx));
                    assert!(
                        ubo_bytes <= downlevel.max_uniform_buffer_binding_size
                            && ubo_bytes <= req.max_uniform_buffer_binding_size,
                        "{name}: UBO @group({}) @binding({}) is {ubo_bytes} bytes (> 16 KiB downlevel cap)",
                        rb.group,
                        rb.binding
                    );
                }
            }

            let mut max_vs = StageUsage::default();
            let mut max_fs = StageUsage::default();
            for (ep_idx, ep) in module.entry_points.iter().enumerate() {
                let ep_info = info.get_entry_point(ep_idx);
                let mut usage = StageUsage::default();
                for (handle, gv) in module.global_variables.iter() {
                    if gv.binding.is_none() || ep_info[handle].is_empty() {
                        continue;
                    }
                    match gv.space {
                        AddressSpace::Uniform => usage.ubos += 1,
                        AddressSpace::Storage { .. } => usage.storage_buffers += 1,
                        AddressSpace::Handle => match module.types[gv.ty].inner {
                            TypeInner::Image {
                                class: ImageClass::Storage { .. },
                                ..
                            } => usage.storage_textures += 1,
                            TypeInner::Image { .. } => usage.sampled_textures += 1,
                            TypeInner::Sampler { .. } => usage.samplers += 1,
                            ref other => {
                                panic!("{name}: unexpected handle binding type {other:?}")
                            }
                        },
                        other => panic!("{name}: unexpected binding address space {other:?}"),
                    }
                }
                match ep.stage {
                    ShaderStage::Vertex => max_vs = max_vs.max_with(usage),
                    ShaderStage::Fragment => max_fs = max_fs.max_with(usage),
                    other => panic!("{name}: unexpected shader stage {other:?}"),
                }
            }

            assert_eq!(groups.len(), expected_groups, "{name}: bind group count");
            assert_eq!(
                group_counts, expected_group_counts,
                "{name}: per-group counts"
            );
            assert_eq!(max_vs, expected_vs, "{name}: vertex stage usage");
            assert_eq!(max_fs, expected_fs, "{name}: fragment stage usage");

            for (label, lim) in [
                ("downlevel_defaults", &downlevel),
                ("required_limits", &req),
            ] {
                assert!(
                    groups.len() as u32 <= lim.max_bind_groups,
                    "{name} vs {label}"
                );
                assert!(
                    max_vs.sampled_textures <= lim.max_sampled_textures_per_shader_stage
                        && max_fs.sampled_textures <= lim.max_sampled_textures_per_shader_stage,
                    "{name}: sampled_textures vs {label}"
                );
                assert!(
                    max_vs.samplers <= lim.max_samplers_per_shader_stage
                        && max_fs.samplers <= lim.max_samplers_per_shader_stage,
                    "{name}: samplers vs {label}"
                );
                assert!(
                    max_vs.ubos <= lim.max_uniform_buffers_per_shader_stage
                        && max_fs.ubos <= lim.max_uniform_buffers_per_shader_stage,
                    "{name}: ubos vs {label}"
                );
                assert!(
                    max_vs.storage_buffers <= lim.max_storage_buffers_per_shader_stage
                        && max_vs.storage_buffers <= lim.max_storage_buffers_in_vertex_stage
                        && max_fs.storage_buffers <= lim.max_storage_buffers_per_shader_stage
                        && max_fs.storage_buffers <= lim.max_storage_buffers_in_fragment_stage,
                    "{name}: storage_buffers vs {label}"
                );
                assert!(
                    max_vs.storage_textures <= lim.max_storage_textures_per_shader_stage
                        && max_vs.storage_textures <= lim.max_storage_textures_in_vertex_stage
                        && max_fs.storage_textures <= lim.max_storage_textures_per_shader_stage
                        && max_fs.storage_textures <= lim.max_storage_textures_in_fragment_stage,
                    "{name}: storage_textures vs {label}"
                );
            }
        }
    }

    #[test]
    fn build_light_view_proj_stays_finite_at_large_world_offset() {
        let huge = Aabb {
            min: Vec3::new(1e10 - 5.0, 0.0, -5.0),
            max: Vec3::new(1e10 + 5.0, 4.0, 5.0),
        };
        let mat = build_light_view_proj(Vec3::new(-0.4, -0.85, -0.35), huge)
            .expect("light view proj must stay finite at x = 1e10");
        assert!(mat.to_cols_array().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn frame_rendering_telemetry_reports_hdr_fallback_reason_and_disables_post_fx() {
        let mut frame = Frame::default();
        frame.post_fx.hdr_pipeline = true;
        frame.post_fx.bloom.enabled = true;
        frame.post_fx.bloom.intensity = 0.5;
        frame.post_fx.bloom.mip_levels = 3;
        frame.post_fx.contact_ao.enabled = true;
        frame.post_fx.contact_ao.strength = 0.6;
        frame.post_fx.ssgi.enabled = true;
        frame.post_fx.ssgi.intensity = 0.4;
        frame.post_fx.dof.enabled = true;
        frame.post_fx.dof.max_blur_px = 4.0;
        frame.post_fx.spatial_aa.enabled = true;
        frame.post_fx.spatial_aa.strength = 0.7;
        frame.post_fx.dither = true;
        frame.post_fx.sun_shafts.enabled = true;
        frame.post_fx.sun_shafts.steps = 16;
        frame.local_fog_volumes.push(crate::ir::LocalFogVolume::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::splat(3.0),
            [0.6, 0.7, 0.8],
            0.25,
        ));
        frame.area_lights.push(crate::ir::AreaLight::new(
            Vec3::new(0.0, 2.0, -2.0),
            [1.0, 0.5],
            [1.0, 0.9, 0.8],
            6.0,
        ));
        frame.area_lights.push(crate::ir::AreaLight::new(
            Vec3::new(0.0, 3.0, -2.0),
            [0.5, 0.5],
            [1.0, 1.0, 1.0],
            0.0,
        ));
        frame.sun.casts_shadow = true;
        frame.planar_reflection = Some(crate::ir::PlanarReflectionConfig::new(0.0));
        let mut inst = Instance::new(
            1,
            "skin",
            Primitive::Sphere {
                radius: 0.5,
                segments: 12,
                rings: 8,
            },
            Vec3::ZERO,
            crate::ir::Material::default(),
        );
        inst.material.sss_strength = 0.5;
        inst.material.reflection_strength = 0.8;
        frame.instances.push(inst);

        let unsupported = post_fx::HdrCaps {
            supported: false,
            filterable_hdr: false,
            reason: "Rgba16Float render attachment is unsupported on this adapter",
        };
        let fallback = compute_frame_rendering_telemetry("Gl", unsupported, 2048, 320, 180, &frame);
        assert_eq!(fallback.backend, "Gl");
        assert!(!fallback.hdr_active);
        assert_eq!(
            fallback.hdr_fallback_reason.as_deref(),
            Some("Rgba16Float render attachment is unsupported on this adapter")
        );
        assert!(!fallback.bloom);
        assert!(!fallback.contact_ao);
        assert!(!fallback.ssgi);
        assert!(!fallback.dof);
        assert!(!fallback.spatial_aa);
        assert!(!fallback.dither);
        assert!(fallback.sss_lut);
        assert!(fallback.shadows);
        assert_eq!(fallback.point_shadow_lights, 0);
        assert_eq!(fallback.point_shadow_face_size, 0);
        assert!(!fallback.planar_reflection_active);
        assert_eq!(fallback.planar_reflection_width, 0);
        assert_eq!(fallback.planar_reflection_height, 0);
        assert_eq!(
            fallback.planar_reflection_fallback_reason.as_deref(),
            Some("Rgba16Float render attachment is unsupported on this adapter")
        );
        assert_eq!(fallback.local_fog_volumes, 0);
        assert_eq!(fallback.sun_shaft_steps, 0);
        assert_eq!(fallback.area_lights, 1);

        let supported = post_fx::HdrCaps {
            supported: true,
            filterable_hdr: true,
            reason: "",
        };
        let active = compute_frame_rendering_telemetry("Vulkan", supported, 2048, 320, 180, &frame);
        assert_eq!(active.backend, "Vulkan");
        assert!(active.hdr_active);
        assert_eq!(active.hdr_fallback_reason, None);
        assert!(active.bloom);
        assert!(active.contact_ao);
        assert!(active.ssgi);
        assert!(active.dof);
        assert!(active.spatial_aa);
        assert!(active.dither);
        assert!(active.sss_lut);
        assert!(active.shadows);
        assert!(active.planar_reflection_active);
        assert_eq!(active.planar_reflection_width, 160);
        assert_eq!(active.planar_reflection_height, 90);
        assert_eq!(active.planar_reflection_fallback_reason, None);
        assert_eq!(active.local_fog_volumes, 1);
        assert_eq!(active.sun_shaft_steps, 16);
        assert_eq!(active.area_lights, 1);

        // Disabling sun shadows disables sun shafts telemetry while keeping local fog active.
        let mut no_shadow = frame.clone();
        no_shadow.sun.casts_shadow = false;
        let active_no_shadow =
            compute_frame_rendering_telemetry("Vulkan", supported, 2048, 320, 180, &no_shadow);
        assert_eq!(active_no_shadow.local_fog_volumes, 1);
        assert_eq!(active_no_shadow.sun_shaft_steps, 0);
        assert_eq!(active_no_shadow.area_lights, 1);
    }

    #[test]
    fn last_render_stats_surfaces_fragmented_batches_resets_and_preserves_on_error() {
        let cfg = RenderConfig {
            width: 128,
            height: 80,
            shadow_size: MIN_SHADOW_SIZE,
            backend: if cfg!(target_os = "macos") {
                BackendPref::Auto
            } else {
                BackendPref::Software
            },
        };
        let mut renderer = Renderer::new(cfg).unwrap();
        assert_eq!(renderer.last_render_stats(), None);

        let cube = Primitive::Cube {
            half_extents: Vec3::splat(0.11),
        };
        let sphere = Primitive::Sphere {
            radius: 0.11,
            segments: 8,
            rings: 6,
        };
        let mat = crate::ir::Material::matte_srgb(0.75, 0.55, 0.35, 0.6);

        let build_grid = |grouped: bool| -> Frame {
            let mut f = Frame::default();
            f.camera.eye = Vec3::new(0.0, 12.0, 9.0);
            f.camera.target = Vec3::ZERO;
            f.sun.casts_shadow = true;
            let mut instances = Vec::with_capacity(1024);
            for row in 0..32usize {
                for col in 0..32usize {
                    let i = row * 32 + col;
                    let pos =
                        Vec3::new((col as f32 - 15.5) * 0.25, 0.0, (row as f32 - 15.5) * 0.25);
                    let mesh = if i % 2 == 0 {
                        cube.clone()
                    } else {
                        sphere.clone()
                    };
                    instances.push(Instance::new(
                        (i + 1) as u64,
                        format!("cell_{i}"),
                        mesh,
                        pos,
                        mat,
                    ));
                }
            }
            if grouped {
                let mut evens = Vec::with_capacity(512);
                let mut odds = Vec::with_capacity(512);
                for (i, inst) in instances.into_iter().enumerate() {
                    if i % 2 == 0 {
                        evens.push(inst);
                    } else {
                        odds.push(inst);
                    }
                }
                evens.extend(odds);
                f.instances = evens;
            } else {
                f.instances = instances;
            }
            f
        };

        let alternating = build_grid(false);
        let grouped = build_grid(true);

        // Headless render(): alternating 1024 draws -> grouped 2 draws with 0 changed pixels.
        let img_alt = renderer.render(&alternating).unwrap();
        let st_alt = renderer.last_render_stats().unwrap().clone();
        assert_eq!(st_alt.views, 1);
        assert_eq!(st_alt.instance_count, 1024);
        assert_eq!(st_alt.main_draws, 1024);
        assert_eq!(st_alt.opaque_draws, 1024);
        assert_eq!(st_alt.translucent_draws, 0);
        assert_eq!(st_alt.shadow_draws, 1024);
        assert_eq!(st_alt.shadow_passes, 1);
        assert_eq!(st_alt.mesh_uploads, 0);
        assert_eq!(st_alt.instance_uploads, 1);
        assert_eq!(st_alt.skin_uploads, 0);
        assert_eq!(st_alt.per_view.len(), 1);
        assert_eq!(st_alt.per_view[0].main_draws, 1024);
        assert_eq!(st_alt.per_view[0].shadow_draws, 1024);

        let img_grp = renderer.render(&grouped).unwrap();
        let st_grp = renderer.last_render_stats().unwrap().clone();
        assert_eq!(st_grp.instance_count, 1024);
        assert_eq!(st_grp.main_draws, 2);
        assert_eq!(st_grp.opaque_draws, 2);
        assert_eq!(st_grp.translucent_draws, 0);
        assert_eq!(st_grp.shadow_draws, 2);
        assert_eq!(st_grp.shadow_passes, 1);
        assert_eq!(img_alt.rgba(), img_grp.rgba());

        // Host render_to_view(): same 1024 -> 2 collapse and 0 changed pixels.
        let target_tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stats-host-target"),
            size: wgpu::Extent3d {
                width: cfg.width,
                height: cfg.height,
                depth_or_array_layers: 1,
            },
            dimension: wgpu::TextureDimension::D2,
            mip_level_count: 1,
            sample_count: 1,
            format: renderer.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target_view = target_tex.create_view(&Default::default());

        renderer
            .render_to_view(&alternating, &target_view, cfg.width, cfg.height)
            .unwrap();
        let host_st_alt = renderer.last_render_stats().unwrap().clone();
        // `grouped` shares slot 0 and slot 1023 with `alternating`, so switching back
        // uploads only the 1022 changed interior slots while draw counts match identically.
        assert_eq!(
            st_alt.instance_uploaded_bytes,
            1024 * size_of::<InstanceGpu>()
        );
        assert_eq!(
            st_grp.instance_uploaded_bytes,
            1022 * size_of::<InstanceGpu>()
        );
        assert_eq!(
            host_st_alt,
            FrameRenderStats {
                instance_uploaded_bytes: 1022 * size_of::<InstanceGpu>(),
                ..st_alt.clone()
            }
        );
        let enc_alt = renderer
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let host_img_alt = renderer.readback(enc_alt, &target_tex).unwrap();

        renderer
            .render_to_view(&grouped, &target_view, cfg.width, cfg.height)
            .unwrap();
        let host_st_grp = renderer.last_render_stats().unwrap().clone();
        assert_eq!(host_st_grp, st_grp);
        let enc_grp = renderer
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let host_img_grp = renderer.readback(enc_grp, &target_tex).unwrap();
        assert_eq!(host_img_alt.rgba(), host_img_grp.rgba());

        // Mixed opaque + translucent + shadows off resets cleanly (never accumulates).
        let mut mixed = Frame::default();
        mixed.sun.casts_shadow = false;
        mixed.instances.push(Instance::new(
            1,
            "op",
            cube.clone(),
            Vec3::new(-0.5, 0.0, 0.0),
            mat,
        ));
        let glass = crate::ir::Material {
            albedo: [0.2, 0.6, 0.9, 0.4],
            ..Default::default()
        };
        mixed.instances.push(Instance::new(
            2,
            "tr1",
            sphere.clone(),
            Vec3::new(0.4, 0.0, 0.2),
            glass,
        ));
        mixed.instances.push(Instance::new(
            3,
            "tr2",
            cube,
            Vec3::new(0.8, 0.0, -0.3),
            glass,
        ));
        renderer.render(&mixed).unwrap();
        let st_mixed = renderer.last_render_stats().unwrap().clone();
        assert_eq!(st_mixed.instance_count, 3);
        assert_eq!(st_mixed.opaque_draws, 1);
        assert_eq!(st_mixed.translucent_draws, 2);
        assert_eq!(st_mixed.main_draws, 3);
        assert_eq!(st_mixed.shadow_draws, 0);
        assert_eq!(st_mixed.shadow_passes, 1);

        // Rejected frames (invalid IR or mismatched host target) must preserve prior stats.
        let mut invalid = mixed.clone();
        invalid.camera.fov_y_deg = 0.0;
        assert!(renderer.render(&invalid).is_err());
        assert_eq!(renderer.last_render_stats(), Some(&st_mixed));

        assert!(
            renderer
                .render_to_view(&mixed, &target_view, cfg.width + 1, cfg.height)
                .is_err()
        );
        assert_eq!(renderer.last_render_stats(), Some(&st_mixed));

        // Empty scene resets draw counts to 0 while keeping shadow_passes=1, instance_uploads=1.
        let empty = Frame::default();
        renderer.render(&empty).unwrap();
        let st_empty = renderer.last_render_stats().unwrap().clone();
        assert_eq!(st_empty.instance_count, 0);
        assert_eq!(st_empty.main_draws, 0);
        assert_eq!(st_empty.opaque_draws, 0);
        assert_eq!(st_empty.translucent_draws, 0);
        assert_eq!(st_empty.shadow_draws, 0);
        assert_eq!(st_empty.shadow_passes, 1);
        assert_eq!(st_empty.mesh_uploads, 0);
        assert_eq!(st_empty.instance_uploads, 1);
        assert_eq!(st_empty.skin_uploads, 0);

        // Custom skinned + alpha-cutout shadow caster covers mesh_uploads, skin_uploads, and masked shadow draws.
        let mut skinned = Frame::default();
        skinned.sun.casts_shadow = true;
        let mesh = crate::build_cube(Vec3::splat(0.3));
        let vert_count = mesh.vertices.len();
        skinned.custom_meshes.insert("rig_box".into(), mesh);
        skinned.skin_influences.insert(
            "rig_box".into(),
            crate::SkinInfluenceData::new(vec![
                SkinInfluence {
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                };
                vert_count
            ])
            .unwrap(),
        );
        skinned.skin_palettes.insert(
            7,
            crate::SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
        );
        let mut cutout_mat = mat;
        cutout_mat.alpha_cutoff = Some(0.5);
        let mut skinned_inst = Instance::new(
            10,
            "skinned_cutout",
            Primitive::Custom("rig_box".into()),
            Vec3::ZERO,
            cutout_mat,
        );
        skinned_inst.skin_palette = Some(7);
        skinned.instances.push(skinned_inst);
        renderer.render(&skinned).unwrap();
        let st_skin = renderer.last_render_stats().unwrap().clone();
        assert_eq!(st_skin.instance_count, 1);
        assert_eq!(st_skin.main_draws, 1);
        assert_eq!(st_skin.opaque_draws, 1);
        assert_eq!(st_skin.translucent_draws, 0);
        assert_eq!(st_skin.shadow_draws, 1);
        assert_eq!(st_skin.mesh_uploads, 1);
        assert_eq!(st_skin.instance_uploads, 1);
        assert_eq!(st_skin.skin_uploads, 1);
    }
}
