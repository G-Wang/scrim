//! Bounded deterministic LRU WGSL `ShaderModule` + `RenderPipeline` cache for
//! opt-in [`crate::SurfaceShaderData`] hooks (`eval_surface`).
//!
//! Zero startup cost when unused; compiles and stages all required shader modules
//! and pipeline variants before mutating cache state so compilation failures return
//! structured `E-RENDER` diagnostics with snippet-relative line numbers without
//! evicting or perturbing prior cached pipelines.

use super::skin;
use super::surface_shader_splice::{remap_spliced_line, splice_surface_shader_wgsl};
use crate::ir::{Frame, Instance, render_err};
use crate::surface_shader::{SurfaceDiagnosticSpan, SurfaceDiagnosticSpanRole, SurfaceShaderData};
use scrim_core::Error;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of compiled `SurfaceShader` [`wgpu::RenderPipeline`] entries retained in the
/// renderer's persistent deterministic LRU cache.
pub const MAX_SURFACE_SHADER_CACHE_PIPELINES: usize = 64;

/// Maximum number of compiled `SurfaceShader` [`wgpu::ShaderModule`] entries retained in the
/// renderer's persistent deterministic LRU cache.
pub const MAX_SURFACE_SHADER_CACHE_MODULES: usize = 32;

/// Maximum number of [`SurfaceShaderPipelineMiss`] attribution entries retained in
/// [`SurfaceShaderMissReport::pipelines`] for a single render submission.
pub const MAX_SURFACE_SHADER_MISS_DIAGNOSTICS: usize = MAX_SURFACE_SHADER_CACHE_PIPELINES;

/// Target color attachment format class for a compiled `SurfaceShader` pipeline variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceShaderTarget {
    /// Renderer's primary SDR target format (`Renderer::target_format()`).
    Sdr,
    /// Linear `Rgba16Float` target (HDR scene pass or Pass 0r planar reflection).
    Hdr,
}

/// Color/alpha blend and depth-write class for a compiled `SurfaceShader` pipeline variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceShaderBlend {
    /// Opaque or `alpha_cutoff` depth-writing pipeline.
    Opaque,
    /// Alpha-blended translucent pipeline (depth-test, no depth-write).
    Translucent,
    /// SDR `transparent_background` translucent pipeline with separate alpha blending.
    TransparentTranslucent,
}

/// Attribution record for a single `SurfaceShader` render pipeline variant compiled on
/// cache miss during a render submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SurfaceShaderPipelineMiss {
    /// Smallest [`Frame::surface_shaders`] key on an instance that requested this
    /// pipeline variant during the submission.
    pub shader_key: u64,
    /// Canonical 128-bit content hash ([`SurfaceShaderData::content_hash`]) keying the
    /// renderer's shader module and pipeline caches.
    pub shader_hash: [u64; 2],
    /// Target color attachment format class (`Sdr` vs `Hdr`).
    pub target: SurfaceShaderTarget,
    /// Color/alpha blend and depth-write class.
    pub blend: SurfaceShaderBlend,
    /// Whether this variant uses the skinned vertex layout (`Instance::skin_palette.is_some()`).
    pub skinned: bool,
    /// Whether this variant targets the clockwise-wound Pass 0r planar reflection pass.
    pub reflection_cw: bool,
    /// Effective render-target sample count (`1` or `4` for 4× MSAA).
    pub sample_count: u32,
    /// Whether this shader's WGSL module was also compiled on a cache miss in the same
    /// submission (`true` for every missed pipeline sharing a newly compiled `shader_hash`;
    /// see [`SurfaceShaderMissReport::module_misses`] for the distinct module compile count).
    pub module_compiled: bool,
}

/// Bounded attribution report of `SurfaceShader` module and pipeline cache misses for the
/// most recent completed [`super::Renderer::render`], [`super::Renderer::render_prepared`],
/// [`super::Renderer::render_to_view`], [`super::Renderer::render_to_view_prepared`],
/// [`super::Renderer::render_to_view_paced`], [`super::Renderer::render_to_view_prepared_paced`],
/// or [`crate::MultiviewCapture::capture_frame`] submission.
///
/// Exposed via [`super::Renderer::last_surface_shader_misses`] as a caller-polled observer
/// strictly isolated from [`Frame::ir_hash`], [`super::FrameRenderStats`], and rendered pixels.
/// Warm frames record an empty `pipelines` list with zero heap allocation; rejected frames
/// preserve the previous successful report identically to [`super::Renderer::last_render_stats`]
/// (if a failure occurs after pipeline commit during queue submission or readback, the previous
/// report stays intact and already-committed pipelines will not miss again on retry).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SurfaceShaderMissReport {
    /// Total distinct `SurfaceShader` WGSL modules compiled on cache miss in this submission
    /// (matches [`super::FrameRenderStats::surface_shader_module_misses`]).
    pub module_misses: usize,
    /// Total `SurfaceShader` render pipeline variants compiled on cache miss in this submission
    /// (matches [`super::FrameRenderStats::surface_shader_pipeline_misses`]).
    pub pipeline_misses: usize,
    /// Deterministic sorted attribution entries for newly compiled pipeline variants, capped at
    /// [`MAX_SURFACE_SHADER_MISS_DIAGNOSTICS`] (`64`). Ordered by
    /// `(shader_key, shader_hash, target, blend, skinned, reflection_cw, sample_count, module_compiled)`.
    pub pipelines: Vec<SurfaceShaderPipelineMiss>,
    /// Number of additional missed pipeline variants beyond [`MAX_SURFACE_SHADER_MISS_DIAGNOSTICS`]
    /// omitted from [`Self::pipelines`] (`pipelines.len() + overflow_pipelines == pipeline_misses`).
    pub overflow_pipelines: usize,
}

impl SurfaceShaderMissReport {
    /// Returns `true` when zero shader modules and zero pipeline variants missed the cache.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.module_misses == 0
            && self.pipeline_misses == 0
            && self.pipelines.is_empty()
            && self.overflow_pipelines == 0
    }

    /// Returns `true` when more than [`MAX_SURFACE_SHADER_MISS_DIAGNOSTICS`] pipeline
    /// variants missed in a single submission and trailing entries were omitted.
    #[inline]
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.overflow_pipelines > 0
    }

    pub(super) fn from_misses(
        module_misses: usize,
        mut misses: Vec<SurfaceShaderPipelineMiss>,
        max_entries: usize,
    ) -> Self {
        let pipeline_misses = misses.len();
        if pipeline_misses == 0 && module_misses == 0 {
            return Self::default();
        }
        misses.sort_unstable();
        let overflow_pipelines = pipeline_misses.saturating_sub(max_entries);
        misses.truncate(max_entries);
        if overflow_pipelines > 0 {
            misses.shrink_to_fit();
        }
        Self {
            module_misses,
            pipeline_misses,
            pipelines: misses,
            overflow_pipelines,
        }
    }
}

/// Deterministic cache key uniquely identifying one compiled `SurfaceShader` pipeline variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SurfacePipelineKey {
    pub(super) shader_hash: [u64; 2],
    pub(super) target: SurfaceShaderTarget,
    pub(super) blend: SurfaceShaderBlend,
    pub(super) skinned: bool,
    pub(super) reflection_cw: bool,
    pub(super) sample_count: u32,
}

struct CachedModule {
    module: wgpu::ShaderModule,
    last_used: u64,
}

struct CachedPipeline {
    pipeline: wgpu::RenderPipeline,
    last_used: u64,
}

/// Staged compilation results ready to commit atomically once all fallible frame
/// preparation succeeds.
pub(super) struct SurfaceShaderStage {
    needed_shaders: BTreeSet<[u64; 2]>,
    needed_keys: BTreeMap<SurfacePipelineKey, u64>,
    new_modules: BTreeMap<[u64; 2], wgpu::ShaderModule>,
    new_pipelines: BTreeMap<SurfacePipelineKey, wgpu::RenderPipeline>,
    staged_skin_pl: Option<wgpu::PipelineLayout>,
    compiled_modules: usize,
    compiled_pipelines: usize,
    #[cfg(test)]
    compiled_module_keys: Vec<([u64; 2], u64)>,
}

impl SurfaceShaderStage {
    pub(super) fn empty() -> Self {
        Self {
            needed_shaders: BTreeSet::new(),
            needed_keys: BTreeMap::new(),
            new_modules: BTreeMap::new(),
            new_pipelines: BTreeMap::new(),
            staged_skin_pl: None,
            compiled_modules: 0,
            compiled_pipelines: 0,
            #[cfg(test)]
            compiled_module_keys: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn referenced_modules(&self) -> usize {
        self.needed_shaders.len()
    }

    #[inline]
    pub(super) fn referenced_pipelines(&self) -> usize {
        self.needed_keys.len()
    }

    #[inline]
    pub(super) fn compiled_modules(&self) -> usize {
        self.compiled_modules
    }

    #[inline]
    pub(super) fn compiled_pipelines(&self) -> usize {
        self.compiled_pipelines
    }

    pub(super) fn miss_report(&self, max_entries: usize) -> SurfaceShaderMissReport {
        if self.compiled_pipelines == 0 && self.compiled_modules == 0 {
            return SurfaceShaderMissReport::default();
        }
        let mut misses = Vec::with_capacity(self.new_pipelines.len());
        for &key in self.new_pipelines.keys() {
            debug_assert!(
                self.needed_keys.contains_key(&key),
                "every newly compiled pipeline key must exist in needed_keys"
            );
            let shader_key = self.needed_keys.get(&key).copied().unwrap_or(0);
            misses.push(SurfaceShaderPipelineMiss {
                shader_key,
                shader_hash: key.shader_hash,
                target: key.target,
                blend: key.blend,
                skinned: key.skinned,
                reflection_cw: key.reflection_cw,
                sample_count: key.sample_count,
                module_compiled: self.new_modules.contains_key(&key.shader_hash),
            });
        }
        SurfaceShaderMissReport::from_misses(self.compiled_modules, misses, max_entries)
    }
}

/// Persistent deterministic `BTreeMap` LRU cache of compiled `SurfaceShader` modules
/// and pipelines (zero `HashMap`/`HashSet`, zero startup cost).
pub(super) struct SurfaceShaderCache {
    modules: BTreeMap<[u64; 2], CachedModule>,
    pipelines: BTreeMap<SurfacePipelineKey, CachedPipeline>,
    skin_pl: Option<wgpu::PipelineLayout>,
    use_seq: u64,
    max_pipelines: usize,
    max_modules: usize,
    max_miss_diagnostics: usize,
    #[cfg(test)]
    total_module_compiles: usize,
    #[cfg(test)]
    total_pipeline_compiles: usize,
    #[cfg(test)]
    last_compiled_module_keys: Vec<([u64; 2], u64)>,
}

impl SurfaceShaderCache {
    pub(super) fn new() -> Self {
        Self {
            modules: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            skin_pl: None,
            use_seq: 0,
            max_pipelines: MAX_SURFACE_SHADER_CACHE_PIPELINES,
            max_modules: MAX_SURFACE_SHADER_CACHE_MODULES,
            max_miss_diagnostics: MAX_SURFACE_SHADER_MISS_DIAGNOSTICS,
            #[cfg(test)]
            total_module_compiles: 0,
            #[cfg(test)]
            total_pipeline_compiles: 0,
            #[cfg(test)]
            last_compiled_module_keys: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn cached_counts(&self) -> (usize, usize) {
        (self.modules.len(), self.pipelines.len())
    }

    #[inline]
    pub(super) fn max_miss_diagnostics(&self) -> usize {
        self.max_miss_diagnostics
    }

    #[cfg(test)]
    pub(super) fn set_caps_for_test(&mut self, max_pipelines: usize, max_modules: usize) {
        self.max_pipelines = max_pipelines.max(1);
        self.max_modules = max_modules.max(1);
    }

    #[cfg(test)]
    pub(super) fn set_miss_diagnostics_cap_for_test(&mut self, max_entries: usize) {
        self.max_miss_diagnostics = max_entries;
    }

    #[cfg(test)]
    pub(super) fn last_compiled_module_keys(&self) -> &[([u64; 2], u64)] {
        &self.last_compiled_module_keys
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize, usize, usize) {
        (
            self.modules.len(),
            self.pipelines.len(),
            self.total_module_compiles,
            self.total_pipeline_compiles,
        )
    }

    /// Compiles and validates every missing shader module and pipeline variant needed by
    /// `instances` without mutating `self`. Returns `Err(E-RENDER)` with snippet-relative
    /// line/column diagnostics on any WGSL compilation or pipeline validation failure.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage(
        &self,
        device: &wgpu::Device,
        main_pl: &wgpu::PipelineLayout,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        skin_bgl: Option<&wgpu::BindGroupLayout>,
        target_format: wgpu::TextureFormat,
        frame: &Frame,
        instances: &[Instance],
        use_hdr: bool,
        transparent_bg: bool,
        refl_active: bool,
        main_sample_count: u32,
    ) -> Result<SurfaceShaderStage, Error> {
        let mut needed_shaders: BTreeMap<[u64; 2], &SurfaceShaderData> = BTreeMap::new();
        let mut needed_keys: BTreeMap<SurfacePipelineKey, u64> = BTreeMap::new();
        let mut needs_skinned = false;

        for inst in instances {
            let Some(shader_key) = inst.material.surface_shader else {
                continue;
            };
            let shader = frame.surface_shaders.get(&shader_key).ok_or_else(|| {
                render_err(format!(
                    "instance {:?} references missing surface_shaders key {shader_key}",
                    inst.label
                ))
            })?;
            let hash = shader.content_hash();
            needed_shaders.entry(hash).or_insert(shader);

            let translucent = super::texture::translucent(frame, &inst.material);
            let skinned = inst.skin_palette.is_some();
            if skinned {
                needs_skinned = true;
            }
            let main_target = if use_hdr {
                SurfaceShaderTarget::Hdr
            } else {
                SurfaceShaderTarget::Sdr
            };
            let main_blend = if !translucent {
                SurfaceShaderBlend::Opaque
            } else if !use_hdr && transparent_bg {
                SurfaceShaderBlend::TransparentTranslucent
            } else {
                SurfaceShaderBlend::Translucent
            };
            let main_key = SurfacePipelineKey {
                shader_hash: hash,
                target: main_target,
                blend: main_blend,
                skinned,
                reflection_cw: false,
                sample_count: main_sample_count,
            };
            needed_keys
                .entry(main_key)
                .and_modify(|k| *k = (*k).min(shader_key))
                .or_insert(shader_key);
            // Non-reflective casters also render into planar reflection Pass 0r (Rgba16Float, Cw, 1x).
            if refl_active && inst.material.reflection_strength <= 0.0 {
                let refl_blend = if translucent {
                    SurfaceShaderBlend::Translucent
                } else {
                    SurfaceShaderBlend::Opaque
                };
                let refl_key = SurfacePipelineKey {
                    shader_hash: hash,
                    target: SurfaceShaderTarget::Hdr,
                    blend: refl_blend,
                    skinned,
                    reflection_cw: true,
                    sample_count: 1,
                };
                needed_keys
                    .entry(refl_key)
                    .and_modify(|k| *k = (*k).min(shader_key))
                    .or_insert(shader_key);
            }
        }

        if needed_keys.is_empty() {
            return Ok(SurfaceShaderStage::empty());
        }

        // Only compile missing ShaderModules for shaders that actually have at least one
        // uncached RenderPipeline variant — already-built RenderPipelines stay valid in wgpu
        // after their ShaderModule LRU entry is evicted past MAX_SURFACE_SHADER_CACHE_MODULES,
        // so resident pipelines must not trigger spurious module recompiles or false misses.
        // Attribute each newly compiled module to the smallest shader_key among the uncached
        // pipeline variants requesting it (never a lower-key warm pipeline aliasing the same hash).
        let mut missing_pipeline_shaders: BTreeMap<[u64; 2], u64> = BTreeMap::new();
        for (key, &shader_key) in &needed_keys {
            if !self.pipelines.contains_key(key) {
                missing_pipeline_shaders
                    .entry(key.shader_hash)
                    .and_modify(|k| *k = (*k).min(shader_key))
                    .or_insert(shader_key);
            }
        }
        let mut new_modules = BTreeMap::new();
        #[cfg(test)]
        let mut compiled_module_keys = Vec::new();
        for (&hash, &shader_key) in &missing_pipeline_shaders {
            if !self.modules.contains_key(&hash) {
                let shader = needed_shaders.get(&hash).copied().ok_or_else(|| {
                    render_err("internal error: staged surface shader source missing")
                })?;
                let module = compile_surface_shader_module(device, shader_key, shader)?;
                new_modules.insert(hash, module);
                #[cfg(test)]
                compiled_module_keys.push((hash, shader_key));
            }
        }

        let staged_skin_pl = if needs_skinned && self.skin_pl.is_none() {
            let sbgl = skin_bgl.ok_or_else(|| {
                render_err(
                    "internal error: missing skin bind group layout for skinned surface shader",
                )
            })?;
            Some(
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("scrim-surface-skin-layout"),
                    bind_group_layouts: &[
                        Some(frame_bgl),
                        Some(shadow_bgl),
                        Some(material_bgl),
                        Some(sbgl),
                    ],
                    immediate_size: 0,
                }),
            )
        } else {
            None
        };
        let skin_pl_ref = self.skin_pl.as_ref().or(staged_skin_pl.as_ref());

        let mut new_pipelines = BTreeMap::new();
        for (&key, &shader_key) in &needed_keys {
            if self.pipelines.contains_key(&key) {
                continue;
            }
            let module = self
                .modules
                .get(&key.shader_hash)
                .map(|c| &c.module)
                .or_else(|| new_modules.get(&key.shader_hash))
                .ok_or_else(|| {
                    render_err("internal error: staged surface shader module missing")
                })?;
            let layout = if key.skinned {
                skin_pl_ref.ok_or_else(|| {
                    render_err("internal error: missing skinned surface shader pipeline layout")
                })?
            } else {
                main_pl
            };
            let pipeline = create_surface_pipeline_checked(
                device,
                layout,
                module,
                target_format,
                shader_key,
                key,
            )?;
            new_pipelines.insert(key, pipeline);
        }

        let compiled_modules = new_modules.len();
        let compiled_pipelines = new_pipelines.len();
        Ok(SurfaceShaderStage {
            needed_shaders: needed_shaders.into_keys().collect(),
            needed_keys,
            new_modules,
            new_pipelines,
            staged_skin_pl,
            compiled_modules,
            compiled_pipelines,
            #[cfg(test)]
            compiled_module_keys,
        })
    }

    /// Commits a staged compilation into the deterministic LRU cache, returning any
    /// frame-local overflow pipelines if a single frame required more than
    /// [`MAX_SURFACE_SHADER_CACHE_PIPELINES`] distinct pipeline variants.
    pub(super) fn commit(
        &mut self,
        stage: SurfaceShaderStage,
    ) -> BTreeMap<SurfacePipelineKey, wgpu::RenderPipeline> {
        if stage.needed_keys.is_empty() {
            #[cfg(test)]
            self.last_compiled_module_keys.clear();
            return BTreeMap::new();
        }
        if let Some(pl) = stage.staged_skin_pl {
            self.skin_pl = Some(pl);
        }
        #[cfg(test)]
        {
            self.total_module_compiles += stage.compiled_modules;
            self.total_pipeline_compiles += stage.compiled_pipelines;
            self.last_compiled_module_keys = stage.compiled_module_keys;
        }

        self.use_seq = self.use_seq.saturating_add(1);
        let now = self.use_seq;

        // Touch all hit pipelines and modules first.
        for &key in stage.needed_keys.keys() {
            if let Some(entry) = self.pipelines.get_mut(&key) {
                entry.last_used = now;
            }
        }
        for &hash in &stage.needed_shaders {
            if let Some(entry) = self.modules.get_mut(&hash) {
                entry.last_used = now;
            }
        }

        // Evict cold pipelines (ordered by oldest `last_used`, tie-broken by `key`)
        // to make room for newly compiled pipelines within `self.max_pipelines`.
        let needed_slots = stage.new_pipelines.len();
        let total_after = self.pipelines.len().saturating_add(needed_slots);
        if total_after > self.max_pipelines {
            let to_evict = total_after - self.max_pipelines;
            let mut cold: Vec<(u64, SurfacePipelineKey)> = self
                .pipelines
                .iter()
                .filter(|(k, _)| !stage.needed_keys.contains_key(k))
                .map(|(&k, v)| (v.last_used, k))
                .collect();
            cold.sort_unstable();
            for (_, k) in cold.into_iter().take(to_evict) {
                self.pipelines.remove(&k);
            }
        }

        let mut ephemeral = BTreeMap::new();
        for (key, pipeline) in stage.new_pipelines {
            if self.pipelines.len() < self.max_pipelines {
                self.pipelines.insert(
                    key,
                    CachedPipeline {
                        pipeline,
                        last_used: now,
                    },
                );
            } else {
                ephemeral.insert(key, pipeline);
            }
        }

        // Evict cold modules before inserting newly compiled modules so `self.modules.len()`
        // stays strictly bounded by `self.max_modules` even on single-frame bursts (already-built
        // RenderPipelines stay valid in wgpu after their ShaderModule handle is dropped).
        let total_mods_after = self.modules.len().saturating_add(stage.new_modules.len());
        if total_mods_after > self.max_modules {
            let live_hashes: BTreeSet<[u64; 2]> = self
                .pipelines
                .keys()
                .map(|k| k.shader_hash)
                .chain(stage.needed_shaders.iter().copied())
                .collect();
            let to_evict = total_mods_after - self.max_modules;
            let mut cold_mods: Vec<(u64, [u64; 2])> = self
                .modules
                .iter()
                .filter(|&(h, _)| !live_hashes.contains(h))
                .map(|(&h, v)| (v.last_used, h))
                .collect();
            cold_mods.sort_unstable();
            let mut evicted = 0usize;
            for (_, h) in cold_mods.into_iter().take(to_evict) {
                self.modules.remove(&h);
                evicted += 1;
            }
            if evicted < to_evict {
                let mut older_mods: Vec<(u64, [u64; 2])> = self
                    .modules
                    .iter()
                    .filter(|&(h, _)| !stage.needed_shaders.contains(h))
                    .map(|(&h, v)| (v.last_used, h))
                    .collect();
                older_mods.sort_unstable();
                for (_, h) in older_mods.into_iter().take(to_evict - evicted) {
                    self.modules.remove(&h);
                }
            }
            if self.modules.len() > self.max_modules {
                let extra = self.modules.len() - self.max_modules;
                let mut remaining: Vec<(u64, [u64; 2])> = self
                    .modules
                    .iter()
                    .map(|(&h, v)| (v.last_used, h))
                    .collect();
                remaining.sort_unstable();
                for (_, h) in remaining.into_iter().take(extra) {
                    self.modules.remove(&h);
                }
            }
        }
        for (hash, module) in stage.new_modules {
            if self.modules.len() < self.max_modules {
                self.modules.insert(
                    hash,
                    CachedModule {
                        module,
                        last_used: now,
                    },
                );
            }
        }

        ephemeral
    }

    pub(super) fn get(&self, key: &SurfacePipelineKey) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(key).map(|entry| &entry.pipeline)
    }

    pub(super) fn module(&self, hash: &[u64; 2]) -> Option<&wgpu::ShaderModule> {
        self.modules.get(hash).map(|entry| &entry.module)
    }
}

pub(super) fn compile_surface_shader_module(
    device: &wgpu::Device,
    shader_key: u64,
    shader: &SurfaceShaderData,
) -> Result<wgpu::ShaderModule, Error> {
    let spliced = splice_surface_shader_wgsl(shader.source())?;
    let label = format!("scrim-surface-shader:{shader_key}");
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&label),
        source: wgpu::ShaderSource::Wgsl(spliced.wgsl.into()),
    });
    let info = pollster::block_on(module.get_compilation_info());
    let validation_err = pollster::block_on(scope.pop());

    let mut errors = Vec::new();
    for msg in &info.messages {
        if msg.message_type == wgpu::CompilationMessageType::Error {
            errors.push(format_compilation_error(
                &msg.message,
                msg.location.as_ref(),
                shader.source(),
                spliced.snippet_start_line,
                spliced.snippet_line_count,
            ));
        }
    }
    if !errors.is_empty() {
        return Err(render_err(format!(
            "surface_shaders[{shader_key}] WGSL compilation failed:\n{}",
            errors.join("\n")
        )));
    }
    if let Some(err) = validation_err {
        return Err(render_err(format!(
            "surface_shaders[{shader_key}] WGSL validation failed: {err}"
        )));
    }
    Ok(module)
}

fn format_compilation_error(
    raw_message: &str,
    location: Option<&wgpu::SourceLocation>,
    snippet_source: &str,
    snippet_start_line: u32,
    snippet_line_count: u32,
) -> String {
    let raw_trimmed = raw_message.trim();
    let text = remap_diagnostic_lines(raw_trimmed, snippet_start_line, snippet_line_count);

    // If Naga's primary location lies strictly outside the user snippet (e.g., call-site mismatch
    // in Scrim's base shader template for a wrong `eval_surface` signature), always report the
    // hook contract mismatch authoritatively without leaking template spans.
    if let Some(loc) = location
        && remap_spliced_line(loc.line_number, snippet_start_line, snippet_line_count).is_none()
    {
        return format!(
            "hook contract mismatch (expected 'fn eval_surface(in: SurfaceInput) -> SurfaceOutput'): {text}"
        );
    }

    let (spans, enclosing_only) = extract_diagnostic_spans(
        raw_trimmed,
        location,
        snippet_source,
        snippet_start_line,
        snippet_line_count,
    );
    let spans_footer = format_spans_json(&spans);

    if let Some(primary) = spans
        .iter()
        .find(|s| s.role == SurfaceDiagnosticSpanRole::Primary)
    {
        return format!(
            "line {}, col {}: {text}\nspans: {spans_footer}",
            primary.line, primary.col
        );
    }
    if enclosing_only
        && let Some(enclosing) = spans
            .iter()
            .find(|s| s.role == SurfaceDiagnosticSpanRole::EnclosingFunction)
    {
        return format!(
            "line {}, col {} [enclosing function span only]: {text}\nspans: {spans_footer}",
            enclosing.line, enclosing.col
        );
    }

    text
}

/// Formats spans as deterministic single-line JSON with spaces after `:` so numeric fields
/// never contain `:<digits>` substrings that could collide with file:line assertions.
fn format_spans_json(spans: &[SurfaceDiagnosticSpan]) -> String {
    let mut out = String::from("[");
    for (idx, span) in spans.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let role = match span.role {
            SurfaceDiagnosticSpanRole::Primary => "primary",
            SurfaceDiagnosticSpanRole::Secondary => "secondary",
            SurfaceDiagnosticSpanRole::EnclosingFunction => "enclosing_function",
        };
        out.push_str("{\"role\": \"");
        out.push_str(role);
        out.push_str("\", \"line\": ");
        out.push_str(&span.line.to_string());
        out.push_str(", \"col\": ");
        out.push_str(&span.col.to_string());
        out.push_str(", \"end\": ");
        match span.end {
            Some(end) => out.push_str(&end.to_string()),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push(']');
    out
}

/// Parses an anchored `┌─ <source>:<line>:<col>` locus line into
/// `(prefix_incl_arrow, source, raw_line, raw_col, col_text)`.
///
/// Strictly anchored to the start of the trimmed line so WGSL comments containing `┌─ ...`
/// inside echoed source lines can never spoof a diagnostic header.
fn parse_header_locus(line: &str) -> Option<(&str, &str, u32, u32, &str)> {
    let trimmed = line.trim_start_matches(' ');
    let after_arrow = trimmed.strip_prefix("┌─ ")?;
    let leading_spaces = line.len() - trimmed.len();
    let arrow_end = leading_spaces + "┌─ ".len();
    let (prefix_and_line, col_part) = after_arrow.rsplit_once(':')?;
    let (source_part, line_part) = prefix_and_line.rsplit_once(':')?;
    let raw_line = line_part.parse::<u32>().ok()?;
    let col_digits: String = col_part
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let raw_col = col_digits.parse::<u32>().ok()?;
    Some((&line[..arrow_end], source_part, raw_line, raw_col, col_part))
}

/// Parses a numbered codespan gutter line (`<spaces><digits><spaces>│<after>`) into `(raw_line, after_border)`.
fn parse_numbered_gutter(line: &str) -> Option<(u32, &str)> {
    let trimmed = line.trim_start_matches(' ');
    let digit_len = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return None;
    }
    let raw_line = trimmed[..digit_len].parse::<u32>().ok()?;
    let rest_after_space = trimmed[digit_len..].trim_start_matches(' ');
    rest_after_space
        .strip_prefix('│')
        .map(|after| (raw_line, after))
}

/// Parses a border-only codespan gutter line (`<spaces>│<after>`) into `after_border`.
fn parse_blank_gutter(line: &str) -> Option<&str> {
    line.trim_start_matches(' ').strip_prefix('│')
}

/// Terminal display width matching `codespan-reporting` (`unicode-width`) for common
/// zero-width combining marks and East Asian wide/fullwidth characters without extra crate deps.
fn char_display_width(ch: char) -> usize {
    let cp = ch as u32;
    if matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200B..=0x200F
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    ) {
        return 0;
    }
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
    ) {
        return 2;
    }
    1
}

/// Expands `\t` to spaces matching `codespan-reporting`'s default `tab_width = 4` using display width.
fn expand_tabs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            let spaces = 4 - (col % 4);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += char_display_width(ch);
        }
    }
    out
}

/// Converts a 1-based UTF-8 byte column (`wgpu::SourceLocation::line_position`) on `src_line`
/// into a 1-based Unicode scalar (`char`) column.
fn byte_col_to_char_col(src_line: Option<&str>, byte_col_1based: u32) -> u32 {
    let Some(line) = src_line else {
        return byte_col_1based.max(1);
    };
    let target_byte = byte_col_1based.saturating_sub(1) as usize;
    let mut char_idx = 0u32;
    for (byte_idx, _) in line.char_indices() {
        if byte_idx >= target_byte {
            return char_idx.saturating_add(1);
        }
        char_idx = char_idx.saturating_add(1);
    }
    char_idx.saturating_add(1)
}

/// Maps a 0-based visual column range `[vis_start, vis_end)` on `src_line` (accounting for
/// `tab_width = 4` and wide/zero-width characters) to a 1-based Unicode scalar (`char`) range
/// `(col, Some(end))`.
fn visual_range_to_char_range(
    src_line: Option<&str>,
    vis_start: usize,
    vis_end: usize,
) -> (u32, Option<u32>) {
    let Some(line) = src_line else {
        let col = (vis_start as u32).saturating_add(1);
        let len = vis_end.saturating_sub(vis_start) as u32;
        return (col, if len > 0 { col.checked_add(len) } else { None });
    };
    let mut vis = 0usize;
    let mut start_char: Option<u32> = None;
    let mut end_char: Option<u32> = None;
    let mut char_count = 0u32;
    for ch in line.chars() {
        let w = if ch == '\t' {
            4 - (vis % 4)
        } else {
            char_display_width(ch)
        };
        let next_vis = vis + w;
        if start_char.is_none() && (next_vis > vis_start || (w == 0 && vis == vis_start)) {
            start_char = Some(char_count.saturating_add(1));
        }
        char_count = char_count.saturating_add(1);
        if (next_vis <= vis_end && next_vis > vis_start)
            || (end_char.is_none() && next_vis >= vis_end && start_char.is_some())
        {
            end_char = Some(char_count.saturating_add(1));
        }
        vis = next_vis;
    }
    let col = start_char.unwrap_or_else(|| char_count.saturating_add(1));
    let end = if vis_end > vis_start {
        Some(
            end_char
                .unwrap_or_else(|| col.saturating_add(1))
                .max(col.saturating_add(1)),
        )
    } else {
        None
    };
    (col, end)
}

/// Estimates `codespan-reporting`'s `inner_gutter + 1` char width when source-line suffix
/// matching is unavailable.
///
/// Only scans numbered source lines (where hanging caret pointers `│` never appear) and
/// explicit multi-line corners (`╭`, `╰`) on blank-gutter lines so hanging pointer bars
/// underneath single-line carets can never inflate the multi-label slot count.
fn detect_fallback_inner_gutter_chars(raw_message: &str) -> usize {
    let mut max_multi_slots = 0usize;
    for line in raw_message.lines() {
        if let Some((_, after)) = parse_numbered_gutter(line) {
            let chars: Vec<char> = after.chars().collect();
            let mut slot = 0usize;
            while 2 * slot + 1 < chars.len() {
                let c0 = chars[2 * slot];
                let c1 = chars[2 * slot + 1];
                if c0 == ' ' && matches!(c1, '╭' | '╰' | '│') {
                    max_multi_slots = max_multi_slots.max(slot + 1);
                    slot += 1;
                } else if c0 == ' ' && c1 == ' ' {
                    slot += 1;
                } else {
                    break;
                }
            }
        } else if let Some(after) = parse_blank_gutter(line) {
            let chars: Vec<char> = after.chars().collect();
            let mut slot = 0usize;
            while 2 * slot + 1 < chars.len() {
                let c0 = chars[2 * slot];
                let c1 = chars[2 * slot + 1];
                if matches!(c0, ' ' | '─') && matches!(c1, '╭' | '╰') {
                    max_multi_slots = max_multi_slots.max(slot + 1);
                    slot += 1;
                } else if (c0 == ' ' && c1 == ' ') || (matches!(c0, ' ' | '─') && c1 == '│') {
                    slot += 1;
                } else {
                    break;
                }
            }
        }
    }
    2 * max_multi_slots + 1
}

fn is_function_validation_error(raw_message: &str) -> bool {
    raw_message.contains("Function [") && raw_message.contains("is invalid")
}

/// Extracts 1-based snippet-relative spans from `raw_message` **before** line remapping so
/// template lines outside `[snippet_start_line, snippet_start_line + snippet_line_count)` can
/// never be confused with user snippet lines.
fn extract_diagnostic_spans(
    raw_message: &str,
    location: Option<&wgpu::SourceLocation>,
    snippet_source: &str,
    snippet_start_line: u32,
    snippet_line_count: u32,
) -> (Vec<SurfaceDiagnosticSpan>, bool) {
    let snippet_lines: Vec<&str> = snippet_source.lines().collect();
    let line_text = |user_line: u32| -> Option<&str> {
        user_line
            .checked_sub(1)
            .and_then(|idx| snippet_lines.get(idx as usize).copied())
    };
    let fallback_inner_gutter = detect_fallback_inner_gutter_chars(raw_message);
    let func_validation = is_function_validation_error(raw_message);

    let mut header_spans: Vec<(u32, u32)> = Vec::new();
    let mut inline_spans: Vec<(u32, u32, Option<u32>)> = Vec::new();

    if let Some(loc) = location
        && let Some(user_line) =
            remap_spliced_line(loc.line_number, snippet_start_line, snippet_line_count)
    {
        let col = byte_col_to_char_col(line_text(user_line), loc.line_position.max(1));
        header_spans.push((user_line, col));
    }

    // First pass for anchored `┌─` locus headers so `enclosing_loc` is known while scanning lines.
    for line in raw_message.lines() {
        if parse_numbered_gutter(line).is_some() {
            continue;
        }
        if let Some((_, _, raw_line, raw_col, _)) = parse_header_locus(line)
            && let Some(user_line) =
                remap_spliced_line(raw_line, snippet_start_line, snippet_line_count)
        {
            let pair = (user_line, raw_col.max(1));
            if !header_spans.contains(&pair) {
                header_spans.push(pair);
            }
        }
    }

    let enclosing_loc = if func_validation {
        header_spans.first().copied()
    } else {
        None
    };

    let mut current_user_line: Option<u32> = None;
    let mut current_inner_gutter = fallback_inner_gutter;
    let mut seen_single_caret_or_text = false;

    for line in raw_message.lines() {
        // Check numbered gutters FIRST so WGSL comments containing `┌─ ...` cannot spoof headers.
        if let Some((raw_line, after_border)) = parse_numbered_gutter(line) {
            seen_single_caret_or_text = false;
            if let Some(user_line) =
                remap_spliced_line(raw_line, snippet_start_line, snippet_line_count)
            {
                current_user_line = Some(user_line);
                let src = line_text(user_line);
                current_inner_gutter = src
                    .and_then(|s| {
                        let expanded = expand_tabs(s);
                        after_border
                            .strip_suffix(&expanded)
                            .map(|prefix| prefix.chars().count())
                    })
                    .filter(|&cols| cols >= 1)
                    .unwrap_or(fallback_inner_gutter);

                // Detect a multi-line inner span starting at the first non-whitespace token of
                // this numbered source line (`MultiLabel::Top` rendered as `╭` in inner gutter).
                let inner_prefix: String =
                    after_border.chars().take(current_inner_gutter).collect();
                if inner_prefix.contains('╭') {
                    let first_non_ws_col = src
                        .and_then(|s| {
                            s.chars()
                                .enumerate()
                                .find(|&(_, c)| !c.is_whitespace())
                                .map(|(idx, _)| (idx as u32).saturating_add(1))
                        })
                        .unwrap_or(1);
                    let is_enclosing_start = enclosing_loc
                        .is_some_and(|(el, ec)| el == user_line && ec == first_non_ws_col);
                    if !is_enclosing_start {
                        inline_spans.push((user_line, first_non_ws_col, None));
                    }
                }
            } else {
                current_user_line = None;
            }
            continue;
        }

        if parse_header_locus(line).is_some() {
            current_user_line = None;
            seen_single_caret_or_text = false;
            continue;
        }

        if let Some(after_border) = parse_blank_gutter(line) {
            let Some(user_line) = current_user_line else {
                continue;
            };
            let src = line_text(user_line);
            let mut chars = after_border.chars();
            let mut has_top_corner = false;
            let mut has_bottom_corner = false;
            let mut consumed = 0usize;
            for _ in 0..current_inner_gutter {
                let Some(ch) = chars.next() else {
                    break;
                };
                consumed += 1;
                if ch == '╭' {
                    has_top_corner = true;
                } else if ch == '╰' {
                    has_bottom_corner = true;
                }
            }
            if consumed < current_inner_gutter || has_bottom_corner {
                continue;
            }

            let caret_chars: Vec<char> = chars.collect();

            // Multi-line inner label top rendered below its starting source line (`╭────^`):
            // capture the exact `^` column as an actionable inner span start.
            if has_top_corner {
                if let Some(caret_pos) = caret_chars.iter().position(|&c| c == '^' || c == '\'')
                    && caret_chars[..caret_pos]
                        .iter()
                        .all(|&c| matches!(c, '─' | '│' | ' '))
                {
                    let (col, _) = visual_range_to_char_range(src, caret_pos, caret_pos);
                    let is_enclosing_start =
                        enclosing_loc.is_some_and(|(el, ec)| el == user_line && ec == col);
                    if !is_enclosing_start {
                        inline_spans.push((user_line, col, None));
                    }
                }
                continue;
            }

            if seen_single_caret_or_text {
                continue;
            }

            // Scan contiguous `^` or `-` caret runs before any trailing label text.
            // `codespan-reporting` emits at most one inline caret line directly below a source line;
            // any subsequent blank-gutter lines are hanging pointers/messages (which may start with `-`).
            let mut found_on_line = false;
            let mut i = 0usize;
            while i < caret_chars.len() {
                let ch = caret_chars[i];
                if ch == ' ' {
                    i += 1;
                    continue;
                }
                if ch == '^' || ch == '-' {
                    let start = i;
                    while i < caret_chars.len() && caret_chars[i] == ch {
                        i += 1;
                    }
                    // A genuine underline run ends at space, another caret marker, or EOL —
                    // never glued directly to prose/numbers (e.g. `-1` in a hanging message).
                    let boundary_ok =
                        i == caret_chars.len() || matches!(caret_chars[i], ' ' | '^' | '-');
                    if !boundary_ok {
                        break;
                    }
                    let (col, end) = visual_range_to_char_range(src, start, i);
                    inline_spans.push((user_line, col, end));
                    found_on_line = true;
                } else {
                    break;
                }
            }
            if found_on_line || caret_chars.iter().any(|&c| c != ' ') {
                seen_single_caret_or_text = true;
            }
            continue;
        }

        // Broken border (`·`), note (`=`), or empty line ends attachment to the previous source line.
        current_user_line = None;
        seen_single_caret_or_text = false;
    }

    let mut out: Vec<SurfaceDiagnosticSpan> = Vec::new();
    let mut push_unique = |span: SurfaceDiagnosticSpan| {
        if !out
            .iter()
            .any(|s| s.line == span.line && s.col == span.col && s.end == span.end)
        {
            out.push(span);
        }
    };

    // Filter inline spans: on a single-line function validation error whose merged caret run
    // starts at the exact enclosing function declaration, keep it classified as enclosing.
    let actionable_inline: Vec<(u32, u32, Option<u32>)> = inline_spans
        .iter()
        .copied()
        .filter(|&(line, col, _)| {
            enclosing_loc.is_none_or(|(enc_line, enc_col)| !(line == enc_line && col == enc_col))
        })
        .collect();

    if !actionable_inline.is_empty() {
        for (idx, (line, col, end)) in actionable_inline.into_iter().enumerate() {
            let role = if idx == 0 {
                SurfaceDiagnosticSpanRole::Primary
            } else {
                SurfaceDiagnosticSpanRole::Secondary
            };
            push_unique(SurfaceDiagnosticSpan {
                role,
                line,
                col,
                end,
            });
        }
        if let Some((enc_line, enc_col)) = enclosing_loc {
            let enc_end = inline_spans
                .iter()
                .find(|&&(l, c, _)| l == enc_line && c == enc_col)
                .and_then(|&(_, _, end)| end);
            push_unique(SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                line: enc_line,
                col: enc_col,
                end: enc_end,
            });
        }
        return (out, false);
    }

    // No finer inline expression span found — fall back to remapped header/location spans.
    if let Some((enc_line, enc_col)) = enclosing_loc {
        let enc_end = inline_spans
            .iter()
            .find(|&&(l, c, _)| l == enc_line && c == enc_col)
            .and_then(|&(_, _, end)| end);
        push_unique(SurfaceDiagnosticSpan {
            role: SurfaceDiagnosticSpanRole::EnclosingFunction,
            line: enc_line,
            col: enc_col,
            end: enc_end,
        });
        return (out, true);
    }

    for (idx, &(line, col)) in header_spans.iter().enumerate() {
        let role = if idx == 0 {
            SurfaceDiagnosticSpanRole::Primary
        } else {
            SurfaceDiagnosticSpanRole::Secondary
        };
        push_unique(SurfaceDiagnosticSpan {
            role,
            line,
            col,
            end: None,
        });
    }
    (out, false)
}

/// Rewrites spliced WGSL line numbers inside Naga's pretty-printed error box
/// (`┌─ scrim-surface-shader:<key>:<line>:<col>` headers and `<line> │` gutters)
/// into 1-based snippet-relative line numbers so callers never see internal
/// template offsets.
fn remap_diagnostic_lines(text: &str, snippet_start_line: u32, snippet_line_count: u32) -> String {
    let mut out = String::with_capacity(text.len());
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        // Check `<spaces><digits><spaces>│...` gutter prefixes FIRST so echoed WGSL comments
        // containing `┌─ ...` never hijack line remapping and leak internal template offsets.
        let trimmed = line.trim_start_matches(' ');
        let digit_len = trimmed.bytes().take_while(u8::is_ascii_digit).count();
        if digit_len > 0 {
            let digits = &trimmed[..digit_len];
            let rest = &trimmed[digit_len..];
            let rest_after_space = rest.trim_start_matches(' ');
            if (rest_after_space.starts_with('│') || rest_after_space.starts_with('|'))
                && let Ok(raw_line) = digits.parse::<u32>()
                && let Some(user_line) =
                    remap_spliced_line(raw_line, snippet_start_line, snippet_line_count)
            {
                let leading_spaces = line.len() - trimmed.len();
                let width = leading_spaces + digit_len;
                let mapped = user_line.to_string();
                let pad = width.saturating_sub(mapped.len());
                for _ in 0..pad {
                    out.push(' ');
                }
                out.push_str(&mapped);
                out.push_str(rest);
                continue;
            }
        }
        // Rewrite anchored `┌─ <source>:<line>:<col>` header locations (covers both
        // `wgsl:<line>:<col>` parse diagnostics and `scrim-surface-shader:<key>:<line>:<col>`).
        if let Some((prefix_incl_arrow, source_part, raw_line, _, col_part)) =
            parse_header_locus(line)
            && let Some(user_line) =
                remap_spliced_line(raw_line, snippet_start_line, snippet_line_count)
        {
            out.push_str(prefix_incl_arrow);
            out.push_str(source_part);
            out.push(':');
            out.push_str(&user_line.to_string());
            out.push(':');
            out.push_str(col_part);
            continue;
        }
        out.push_str(line);
    }
    out
}

fn create_surface_pipeline_checked(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    sdr_format: wgpu::TextureFormat,
    shader_key: u64,
    key: SurfacePipelineKey,
) -> Result<wgpu::RenderPipeline, Error> {
    let format = match key.target {
        SurfaceShaderTarget::Sdr => sdr_format,
        SurfaceShaderTarget::Hdr => wgpu::TextureFormat::Rgba16Float,
    };
    let (blend, depth_write) = match key.blend {
        SurfaceShaderBlend::Opaque => (wgpu::BlendState::REPLACE, true),
        SurfaceShaderBlend::Translucent => (
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
            false,
        ),
        SurfaceShaderBlend::TransparentTranslucent => (
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            },
            false,
        ),
    };
    let front_face = if key.reflection_cw {
        wgpu::FrontFace::Cw
    } else {
        wgpu::FrontFace::Ccw
    };
    let static_buffers = [
        Some(skin::vertex_layout_base()),
        Some(skin::vertex_layout_lightmap_uv()),
    ];
    let skin_buffers = [
        Some(skin::vertex_layout_base()),
        Some(skin::vertex_layout_skin()),
        Some(skin::vertex_layout_lightmap_uv()),
    ];
    let (vs_entry, buffers): (&str, &[Option<wgpu::VertexBufferLayout<'_>>]) = if key.skinned {
        ("vs_main_skin", &skin_buffers)
    } else {
        ("vs_main", &static_buffers)
    };
    let label = format!("scrim-surface-pipeline:{shader_key}:{}x", key.sample_count);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: super::msaa::multisample_state(key.sample_count),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(render_err(format!(
            "surface_shaders[{shader_key}] pipeline validation failed: {err}"
        )));
    }
    Ok(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface_shader::parse_surface_diagnostic_spans;

    fn make_loc(line_number: u32, line_position: u32) -> wgpu::SourceLocation {
        wgpu::SourceLocation {
            line_number,
            line_position,
            offset: 0,
            length: 0,
        }
    }

    #[test]
    fn extract_spans_promotes_inner_expression_and_retains_enclosing_function() {
        let snippet = concat!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "    var out = surface_output_from_input(in);\n",
            "    // expected error one line below\n",
            "    out.albedo = vec2f(1.,0.);\n",
            "    return out;\n",
            "}",
        );
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:53:104:1\n",
            "    │\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     var out = surface_output_from_input(in);\n",
            "106 │ │     // expected error one line below\n",
            "107 │ │     out.albedo = vec2f(1.,0.);\n",
            "    │ │     ^^^^^^^^^^ ^^^^^^^^^^^^^ naga::Statement [2]\n",
            "108 │ │     return out;\n",
            "109 │ │ }\n",
            "    │ ╰─^ naga::Function [33]\n",
        );
        let loc = make_loc(104, 1);
        let formatted = format_compilation_error(raw, Some(&loc), snippet, 104, 6);
        assert!(
            formatted.starts_with("line 4, col 5: "),
            "header must point to inner assignment, got:\n{formatted}"
        );
        assert!(!formatted.contains("[enclosing function span only]"));
        assert!(!formatted.contains("107"));
        let spans = parse_surface_diagnostic_spans(&formatted);
        assert_eq!(
            spans,
            vec![
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Primary,
                    line: 4,
                    col: 5,
                    end: Some(15),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Secondary,
                    line: 4,
                    col: 16,
                    end: Some(29),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                    line: 1,
                    col: 1,
                    end: None,
                },
            ]
        );
    }

    #[test]
    fn extract_spans_marks_enclosing_function_only_when_no_inner_span_exists() {
        let snippet = "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n}";
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:53:104:1\n",
            "    │\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     var out = surface_output_from_input(in);\n",
            "106 │ │ }\n",
            "    │ ╰─^ naga::Function [33]\n",
        );
        let loc = make_loc(104, 1);
        let formatted = format_compilation_error(raw, Some(&loc), snippet, 104, 3);
        assert!(
            formatted.starts_with("line 1, col 1 [enclosing function span only]: "),
            "expected explicit enclosing-span marker, got:\n{formatted}"
        );
        let spans = parse_surface_diagnostic_spans(&formatted);
        assert_eq!(
            spans,
            vec![SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                line: 1,
                col: 1,
                end: None,
            }]
        );
    }

    #[test]
    fn extract_spans_ignores_template_lines_and_handles_utf8_prefix() {
        let snippet = concat!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "    /* café */ out.albedo = vec2f(1.,0.);\n",
            "    return surface_output_from_input(in);\n",
            "}",
        );
        // Template line 99 is outside [104, 108) and must never become a snippet span.
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:53:104:1\n",
            "    │\n",
            " 99 │   let internal_template = 0.0;\n",
            "    │       ^^^^^^^^^^^^^^^^^\n",
            "    ·\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     /* café */ out.albedo = vec2f(1.,0.);\n",
            "    │ │                ^^^^^^^^^^^^^^^^^^^^^^^^^^ naga::Statement [2]\n",
            "106 │ │     return surface_output_from_input(in);\n",
            "107 │ │ }\n",
            "    │ ╰─^ naga::Function [33]\n",
        );
        let loc = make_loc(104, 1);
        let formatted = format_compilation_error(raw, Some(&loc), snippet, 104, 4);
        assert!(
            formatted.starts_with("line 2, col 16: "),
            "expected char-accurate col 16 after UTF-8 comment, got:\n{formatted}"
        );
        let spans = parse_surface_diagnostic_spans(&formatted);
        assert_eq!(
            spans,
            vec![
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Primary,
                    line: 2,
                    col: 16,
                    end: Some(42),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                    line: 1,
                    col: 1,
                    end: None,
                },
            ]
        );
    }

    #[test]
    fn hook_contract_mismatch_outside_snippet_emits_no_snippet_spans() {
        let raw = concat!(
            "Shader validation error: Function [40] 'fs_main' is invalid\n",
            "    ┌─ scrim-surface-shader:52:900:12\n",
            "    │\n",
            "900 │     let scrim_hook_out = eval_surface(scrim_hook_in);\n",
            "    │                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
        );
        let loc = make_loc(900, 12);
        let formatted = format_compilation_error(
            raw,
            Some(&loc),
            "fn eval_surface(x: f32) -> f32 { return x; }",
            104,
            1,
        );
        assert!(formatted.starts_with("hook contract mismatch"));
        assert!(parse_surface_diagnostic_spans(&formatted).is_empty());
    }

    #[test]
    fn hanging_label_with_leading_hyphen_is_not_parsed_as_span() {
        let snippet = concat!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "    var out = surface_output_from_input(in);\n",
            "    out.albedo = vec2f(1.,0.);\n",
            "    return out;\n",
            "}",
        );
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:53:104:1\n",
            "    │\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     var out = surface_output_from_input(in);\n",
            "106 │ │     out.albedo = vec2f(1.,0.);\n",
            "    │ │     ^^^^^^^^^^   ^^^^^^^^^^^^ naga::ir::Expression [4]\n",
            "    │ │     │\n",
            "    │ │     -1 or -- invalid stored type\n",
            "107 │ │     return out;\n",
            "108 │ │ }\n",
            "    │ ╰─^ naga::Function [33]\n",
        );
        let loc = make_loc(104, 1);
        let formatted = format_compilation_error(raw, Some(&loc), snippet, 104, 5);
        let spans = parse_surface_diagnostic_spans(&formatted);
        assert_eq!(
            spans,
            vec![
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Primary,
                    line: 3,
                    col: 5,
                    end: Some(15),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Secondary,
                    line: 3,
                    col: 18,
                    end: Some(30),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                    line: 1,
                    col: 1,
                    end: None,
                },
            ]
        );
    }

    #[test]
    fn fallback_inner_gutter_ignores_hanging_pointer_bars() {
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:53:104:1\n",
            "    │\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     out.albedo = vec2f(1.,0.);\n",
            "    │ │     ^^^^^^^^^^   ^^^^^^^^^^^^ naga::ir::Expression [4]\n",
            "    │ │     │\n",
            "    │ │     naga::ir::Expression [5]\n",
            "106 │ │ }\n",
            "    │ ╰─^ naga::Function [33]\n",
        );
        assert_eq!(detect_fallback_inner_gutter_chars(raw), 3);
    }

    #[test]
    fn multiline_inner_expression_span_is_captured_as_primary() {
        let snippet = concat!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "    var out = surface_output_from_input(in);\n",
            "    out.albedo = vec2f(\n",
            "        1.0,\n",
            "        0.0\n",
            "    );\n",
            "    return out;\n",
            "}",
        );
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:57:104:1\n",
            "    │\n",
            "104 │ ╭   fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │       var out = surface_output_from_input(in);\n",
            "106 │ │       out.albedo = vec2f(\n",
            "    │ │ ╭──────────────────^\n",
            "107 │ │ │         1.0,\n",
            "108 │ │ │         0.0\n",
            "109 │ │ │     );\n",
            "    │ │ ╰──────^ naga::ir::Expression [4]\n",
            "110 │ │       return out;\n",
            "111 │ │   }\n",
            "    │ ╰───^ naga::ir::Function [33]\n",
        );
        let loc = make_loc(104, 1);
        let formatted = format_compilation_error(raw, Some(&loc), snippet, 104, 8);
        assert!(
            formatted.starts_with("line 3, col 18: "),
            "multi-line inner expression must be promoted to Primary on line 3 col 18, got:\n{formatted}"
        );
        let spans = parse_surface_diagnostic_spans(&formatted);
        assert_eq!(
            spans,
            vec![
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Primary,
                    line: 3,
                    col: 18,
                    end: None,
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                    line: 1,
                    col: 1,
                    end: None,
                },
            ]
        );
    }

    #[test]
    fn comment_containing_header_locus_cannot_spoof_header_or_leak_template_line() {
        let snippet = concat!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "    // ┌─ fake:104:99\n",
            "    var out = surface_output_from_input(in);\n",
            "    out.albedo = vec2f(1.,0.); // ┌─ fake:104:88\n",
            "    return out;\n",
            "}",
        );
        let raw = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:58:104:1\n",
            "    │\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     // ┌─ fake:104:99\n",
            "106 │ │     var out = surface_output_from_input(in);\n",
            "107 │ │     out.albedo = vec2f(1.,0.); // ┌─ fake:104:88\n",
            "    │ │     ^^^^^^^^^^   ^^^^^^^^^^^^ naga::ir::Expression [4]\n",
            "108 │ │     return out;\n",
            "109 │ │ }\n",
            "    │ ╰─^ naga::ir::Function [33]\n",
        );
        let loc = make_loc(104, 1);
        let formatted = format_compilation_error(raw, Some(&loc), snippet, 104, 6);
        assert!(
            formatted.starts_with("line 4, col 5: "),
            "comment locus must not drop carets or spoof header, got:\n{formatted}"
        );
        assert!(
            formatted.contains("  2 │ │     // ┌─ fake:104:99")
                && formatted.contains("  4 │ │     out.albedo = vec2f(1.,0.); // ┌─ fake:104:88"),
            "numbered gutters must remap while leaving comment text intact, got:\n{formatted}"
        );
        assert!(!formatted.contains("105 │") && !formatted.contains("107 │"));
        let spans = parse_surface_diagnostic_spans(&formatted);
        assert!(!spans.iter().any(|s| s.col == 99 || s.col == 88));
        assert_eq!(spans[0].line, 4);
        assert_eq!(spans[0].col, 5);
    }

    #[test]
    fn column_units_unify_across_tabs_utf8_cjk_and_zero_location() {
        // 1-line function preceded by tab + multi-byte UTF-8: byte_col vs char_col vs visual_col
        // must all resolve to the same 1-based char column so the enclosing span is suppressed.
        let snippet_tab = "\t/* café */ fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }";
        // '\t' (1 byte, 1 char, vis 4) + "/* café */ " (12 bytes, 11 chars, vis 11) -> 'f' is byte 14, char 13, vis 15.
        let raw_tab = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:59:104:13\n",
            "    │\n",
            "104 │     /* café */ fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }\n",
            "    │                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ naga::ir::Function [33]\n",
        );
        let loc_tab = make_loc(104, 14);
        let formatted_tab = format_compilation_error(raw_tab, Some(&loc_tab), snippet_tab, 104, 1);
        assert!(
            formatted_tab.starts_with("line 1, col 13 [enclosing function span only]: "),
            "tab+UTF-8 1-line function must classify as enclosing_only at char col 13, got:\n{formatted_tab}"
        );
        let spans_tab = parse_surface_diagnostic_spans(&formatted_tab);
        assert_eq!(
            spans_tab,
            vec![SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                line: 1,
                col: 13,
                end: Some(103),
            }]
        );

        // Wide CJK + tab prefix before an inner error maps visual columns back to exact char columns.
        let snippet_cjk = concat!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "\t/* 漢字 */\tout.albedo = vec2f(1.,0.);\n",
            "    return surface_output_from_input(in);\n",
            "}",
        );
        // On line 2: '\t' -> vis 0..4 (char 1), "/* " -> vis 4..7 (chars 2..5), "漢字" -> vis 7..11 (chars 5..7),
        // " */" -> vis 11..14 (chars 7..10), '\t' -> vis 14..16 (char 10), "out.albedo" -> vis 16..26 (chars 11..21).
        let raw_cjk = concat!(
            "Shader validation error: Function [33] 'eval_surface' is invalid\n",
            "    ┌─ scrim-surface-shader:60:104:1\n",
            "    │\n",
            "104 │ ╭ fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
            "105 │ │     /* 漢字 */  out.albedo = vec2f(1.,0.);\n",
            "    │ │                 ^^^^^^^^^^ naga::ir::Expression [6]\n",
            "106 │ │     return surface_output_from_input(in);\n",
            "107 │ │ }\n",
            "    │ ╰─^ naga::ir::Function [33]\n",
        );
        let loc_zero = make_loc(104, 0);
        let formatted_cjk = format_compilation_error(raw_cjk, Some(&loc_zero), snippet_cjk, 104, 4);
        assert!(
            formatted_cjk.starts_with("line 2, col 11: "),
            "CJK+tab prefix must map visual col 17 back to char col 11, got:\n{formatted_cjk}"
        );
        let spans_cjk = parse_surface_diagnostic_spans(&formatted_cjk);
        assert_eq!(
            spans_cjk,
            vec![
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Primary,
                    line: 2,
                    col: 11,
                    end: Some(21),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                    line: 1,
                    col: 1,
                    end: None,
                },
            ]
        );
    }
}
