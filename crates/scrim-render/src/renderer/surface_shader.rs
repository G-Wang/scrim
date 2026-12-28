//! Bounded deterministic LRU WGSL `ShaderModule` + `RenderPipeline` cache for
//! opt-in [`crate::SurfaceShaderData`] hooks (`eval_surface`).
//!
//! Zero startup cost when unused; compiles and stages all required shader modules
//! and pipeline variants before mutating cache state so compilation failures return
//! structured `E-RENDER` diagnostics with snippet-relative line numbers without
//! evicting or perturbing prior cached pipelines.

use super::skin;
use crate::ir::{Frame, Instance, render_err};
use crate::surface_shader::{SurfaceShaderData, remap_spliced_line, splice_surface_shader_wgsl};
use scrim_core::Error;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of compiled `SurfaceShader` [`wgpu::RenderPipeline`] entries retained in the
/// renderer's persistent deterministic LRU cache.
pub const MAX_SURFACE_SHADER_CACHE_PIPELINES: usize = 64;

const MAX_SURFACE_SHADER_CACHE_MODULES: usize = 32;

/// Target color attachment format class for a cached `SurfaceShader` pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SurfaceTargetFormat {
    /// Renderer's primary SDR target format (`self.target_format`).
    Sdr,
    /// Linear `Rgba16Float` target (HDR scene pass or planar reflection Pass 0r).
    Hdr,
}

/// Color/alpha blend and depth-write class for a cached `SurfaceShader` pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SurfaceBlendMode {
    Opaque,
    Translucent,
    TransparentTranslucent,
}

/// Deterministic cache key uniquely identifying one compiled `SurfaceShader` pipeline variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SurfacePipelineKey {
    pub(super) shader_hash: [u64; 2],
    pub(super) target: SurfaceTargetFormat,
    pub(super) blend: SurfaceBlendMode,
    pub(super) skinned: bool,
    pub(super) reflection_cw: bool,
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
    needed_keys: BTreeSet<SurfacePipelineKey>,
    new_modules: BTreeMap<[u64; 2], wgpu::ShaderModule>,
    new_pipelines: BTreeMap<SurfacePipelineKey, wgpu::RenderPipeline>,
    staged_skin_pl: Option<wgpu::PipelineLayout>,
    compiled_modules: usize,
    compiled_pipelines: usize,
}

impl SurfaceShaderStage {
    pub(super) fn empty() -> Self {
        Self {
            needed_shaders: BTreeSet::new(),
            needed_keys: BTreeSet::new(),
            new_modules: BTreeMap::new(),
            new_pipelines: BTreeMap::new(),
            staged_skin_pl: None,
            compiled_modules: 0,
            compiled_pipelines: 0,
        }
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
    #[cfg(test)]
    total_module_compiles: usize,
    #[cfg(test)]
    total_pipeline_compiles: usize,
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
            #[cfg(test)]
            total_module_compiles: 0,
            #[cfg(test)]
            total_pipeline_compiles: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn set_caps_for_test(&mut self, max_pipelines: usize, max_modules: usize) {
        self.max_pipelines = max_pipelines.max(1);
        self.max_modules = max_modules.max(1);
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
    ) -> Result<SurfaceShaderStage, Error> {
        let mut needed_shaders: BTreeMap<[u64; 2], (u64, &SurfaceShaderData)> = BTreeMap::new();
        let mut needed_keys: BTreeSet<SurfacePipelineKey> = BTreeSet::new();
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
            needed_shaders.entry(hash).or_insert((shader_key, shader));

            let translucent = super::texture::translucent(frame, &inst.material);
            let skinned = inst.skin_palette.is_some();
            if skinned {
                needs_skinned = true;
            }
            let main_target = if use_hdr {
                SurfaceTargetFormat::Hdr
            } else {
                SurfaceTargetFormat::Sdr
            };
            let main_blend = if !translucent {
                SurfaceBlendMode::Opaque
            } else if !use_hdr && transparent_bg {
                SurfaceBlendMode::TransparentTranslucent
            } else {
                SurfaceBlendMode::Translucent
            };
            needed_keys.insert(SurfacePipelineKey {
                shader_hash: hash,
                target: main_target,
                blend: main_blend,
                skinned,
                reflection_cw: false,
            });
            // Non-reflective casters also render into planar reflection Pass 0r (Rgba16Float, Cw).
            if refl_active && inst.material.reflection_strength <= 0.0 {
                let refl_blend = if translucent {
                    SurfaceBlendMode::Translucent
                } else {
                    SurfaceBlendMode::Opaque
                };
                needed_keys.insert(SurfacePipelineKey {
                    shader_hash: hash,
                    target: SurfaceTargetFormat::Hdr,
                    blend: refl_blend,
                    skinned,
                    reflection_cw: true,
                });
            }
        }

        if needed_keys.is_empty() {
            return Ok(SurfaceShaderStage::empty());
        }

        let mut new_modules = BTreeMap::new();
        for (&hash, &(shader_key, shader)) in &needed_shaders {
            if !self.modules.contains_key(&hash) {
                let module = compile_surface_shader_module(device, shader_key, shader)?;
                new_modules.insert(hash, module);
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
        for &key in &needed_keys {
            if self.pipelines.contains_key(&key) {
                continue;
            }
            let &(shader_key, _) = needed_shaders.get(&key.shader_hash).ok_or_else(|| {
                render_err("internal error: staged surface shader missing metadata")
            })?;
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
            return BTreeMap::new();
        }
        if let Some(pl) = stage.staged_skin_pl {
            self.skin_pl = Some(pl);
        }
        #[cfg(test)]
        {
            self.total_module_compiles += stage.compiled_modules;
            self.total_pipeline_compiles += stage.compiled_pipelines;
        }
        #[cfg(not(test))]
        {
            let _ = (stage.compiled_modules, stage.compiled_pipelines);
        }

        self.use_seq = self.use_seq.saturating_add(1);
        let now = self.use_seq;

        // Touch all hit pipelines and modules first.
        for &key in &stage.needed_keys {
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
                .filter(|(k, _)| !stage.needed_keys.contains(k))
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
}

fn compile_surface_shader_module(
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
    snippet_start_line: u32,
    snippet_line_count: u32,
) -> String {
    let text = remap_diagnostic_lines(raw_message.trim(), snippet_start_line, snippet_line_count);
    match location {
        Some(loc) => {
            if let Some(user_line) =
                remap_spliced_line(loc.line_number, snippet_start_line, snippet_line_count)
            {
                format!("line {user_line}, col {}: {text}", loc.line_position)
            } else {
                format!(
                    "hook contract mismatch (expected 'fn eval_surface(in: SurfaceInput) -> SurfaceOutput'): {text}"
                )
            }
        }
        None => text,
    }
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
        // Rewrite `┌─ <source>:<line>:<col>` header locations (covers both `wgsl:<line>:<col>`
        // parse diagnostics and `scrim-surface-shader:<key>:<line>:<col>` validation diagnostics).
        if let Some(arrow_pos) = line.find("┌─ ") {
            let after_arrow = &line[arrow_pos + "┌─ ".len()..];
            if let Some((prefix_and_line, col_part)) = after_arrow.rsplit_once(':')
                && let Some((source_part, line_part)) = prefix_and_line.rsplit_once(':')
                && let Ok(raw_line) = line_part.parse::<u32>()
                && let Some(user_line) =
                    remap_spliced_line(raw_line, snippet_start_line, snippet_line_count)
            {
                out.push_str(&line[..arrow_pos + "┌─ ".len()]);
                out.push_str(source_part);
                out.push(':');
                out.push_str(&user_line.to_string());
                out.push(':');
                out.push_str(col_part);
                continue;
            }
        }
        // Rewrite `<spaces><digits><spaces>│...` gutter prefixes.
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
        SurfaceTargetFormat::Sdr => sdr_format,
        SurfaceTargetFormat::Hdr => wgpu::TextureFormat::Rgba16Float,
    };
    let (blend, depth_write) = match key.blend {
        SurfaceBlendMode::Opaque => (wgpu::BlendState::REPLACE, true),
        SurfaceBlendMode::Translucent => (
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
        SurfaceBlendMode::TransparentTranslucent => (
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
    let label = format!("scrim-surface-pipeline:{shader_key}");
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
        multisample: wgpu::MultisampleState::default(),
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
