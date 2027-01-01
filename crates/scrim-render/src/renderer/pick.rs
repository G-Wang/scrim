//! Opt-in headless visible-instance pixel picking (`Renderer::pick_visible_instance*`, Issue #257).
//!
//! Renders opaque and alpha-cutout geometry (including custom [`crate::SurfaceShaderData`]
//! `eval_surface` cutouts, `surface_field`, `elapsed_s`, billboards, and GPU skinning) into a
//! lazily allocated `Rg32Uint` + `Depth32Float` target using a `2×2`-aligned scissor rect around
//! `(px, py)` and reads back a single `1×1` texel (`8 B` aligned to `256 B`).
//!
//! Strictly satisfies Rule 3 observer isolation: zero `PickState` GPU allocation until the
//! first validated pick with opaque/cutout geometry (`Renderer::pick` starts `None`), zero
//! normal-frame overhead, zero `Frame::ir_hash()` impact, and zero mutation of `Renderer`'s
//! main render caches, uniform/instance buffers, bind groups, `last_render_stats`,
//! `last_shadow_diagnostics`, `last_surface_shader_misses`, or `last_frame_timing`.

use super::pipelines::{create_frame_bind_group, create_shadow_bind_group};
use super::{
    FrameUniformsGpu, GpuMesh, InstanceGpu, MAX_CACHED_PRIMITIVES, MAX_DIMENSION,
    MAX_SURFACE_SHADER_CACHE_MODULES, MAX_SURFACE_SHADER_CACHE_PIPELINES, MAX_TEXTURE_CACHE_BYTES,
    Renderer, build_instance_gpu, compute_camera_basis, diff_instance_span, frustum, mesh_cache,
    primitive_cache_key, resolve_surface_field, resolve_surface_field_uniforms, skin,
    surface_shader, texture, upload_mesh,
};
use crate::ir::{Camera, Frame, PreparedFrame, Primitive, render_err};
use crate::mesh::{Aabb, generate_primitive};
use crate::surface_shader::SurfaceShaderData;
use bytemuck::Zeroable;
use scrim_core::Error;
use scrim_core::glam::Mat4;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc;

const PICK_READBACK_BYTES: u64 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;

/// Visible opaque or alpha-cutout instance hit at a queried pixel.
///
/// Returned by [`Renderer::pick_visible_instance`], [`Renderer::pick_visible_instance_prepared`],
/// [`Renderer::pick_visible_instance_at`], and [`Renderer::pick_visible_instance_at_prepared`].
#[derive(Clone, Debug, PartialEq)]
pub struct PixelHit {
    /// Zero-based index into [`Frame::instances`] for the winning visible instance.
    pub instance_index: usize,
    /// [`crate::Instance::id`] of the winning instance (may be shared across multiple instances).
    pub id: u64,
    /// [`crate::Instance::label`] of the winning instance.
    pub label: String,
    /// Hardware NDC depth (`[0.0, 1.0]`, smaller is nearer to the camera) written to the
    /// `Depth32Float` attachment by the winning fragment (`-0.0` canonicalized to `0.0`).
    pub depth: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PickSurfaceKey {
    shader_hash: [u64; 2],
    skinned: bool,
}

struct CachedPickModule {
    module: wgpu::ShaderModule,
    last_used: u64,
}

struct CachedPickPipeline {
    pipeline: wgpu::RenderPipeline,
    last_used: u64,
}

struct PickSurfaceStage {
    needed_shaders: BTreeSet<[u64; 2]>,
    needed_keys: BTreeSet<PickSurfaceKey>,
    new_modules: BTreeMap<[u64; 2], wgpu::ShaderModule>,
    new_pipelines: BTreeMap<PickSurfaceKey, wgpu::RenderPipeline>,
}

impl PickSurfaceStage {
    fn empty() -> Self {
        Self {
            needed_shaders: BTreeSet::new(),
            needed_keys: BTreeSet::new(),
            new_modules: BTreeMap::new(),
            new_pipelines: BTreeMap::new(),
        }
    }
}

struct PickSurfaceCache {
    modules: BTreeMap<[u64; 2], CachedPickModule>,
    pipelines: BTreeMap<PickSurfaceKey, CachedPickPipeline>,
    use_seq: u64,
    max_pipelines: usize,
    max_modules: usize,
    #[cfg(test)]
    total_module_compiles: usize,
    #[cfg(test)]
    total_pipeline_compiles: usize,
    #[cfg(test)]
    total_ephemeral_pipelines: usize,
}

impl PickSurfaceCache {
    fn new() -> Self {
        Self {
            modules: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            use_seq: 0,
            max_pipelines: MAX_SURFACE_SHADER_CACHE_PIPELINES,
            max_modules: MAX_SURFACE_SHADER_CACHE_MODULES,
            #[cfg(test)]
            total_module_compiles: 0,
            #[cfg(test)]
            total_pipeline_compiles: 0,
            #[cfg(test)]
            total_ephemeral_pipelines: 0,
        }
    }

    #[cfg(test)]
    fn set_caps_for_test(&mut self, max_pipelines: usize, max_modules: usize) {
        self.max_pipelines = max_pipelines.max(1);
        self.max_modules = max_modules.max(1);
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.modules.len(),
            self.pipelines.len(),
            self.total_module_compiles,
            self.total_pipeline_compiles,
            self.total_ephemeral_pipelines,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stage(
        &self,
        device: &wgpu::Device,
        static_pl: &wgpu::PipelineLayout,
        skin_pl: Option<&wgpu::PipelineLayout>,
        shared_modules: &surface_shader::SurfaceShaderCache,
        frame: &Frame,
        opaque_indices: &[usize],
    ) -> Result<PickSurfaceStage, Error> {
        let mut needed_shaders: BTreeMap<[u64; 2], (u64, &SurfaceShaderData)> = BTreeMap::new();
        let mut needed_keys: BTreeSet<PickSurfaceKey> = BTreeSet::new();

        for &frame_idx in opaque_indices {
            let inst = &frame.instances[frame_idx];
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
            needed_keys.insert(PickSurfaceKey {
                shader_hash: hash,
                skinned: inst.skin_palette.is_some(),
            });
        }

        if needed_keys.is_empty() {
            return Ok(PickSurfaceStage::empty());
        }

        let missing_pipeline_shaders: BTreeSet<[u64; 2]> = needed_keys
            .iter()
            .filter(|k| !self.pipelines.contains_key(k))
            .map(|k| k.shader_hash)
            .collect();
        let mut new_modules = BTreeMap::new();
        for (&hash, &(shader_key, shader)) in &needed_shaders {
            if missing_pipeline_shaders.contains(&hash)
                && !self.modules.contains_key(&hash)
                && shared_modules.module(&hash).is_none()
            {
                let module =
                    surface_shader::compile_surface_shader_module(device, shader_key, shader)?;
                new_modules.insert(hash, module);
            }
        }

        let mut new_pipelines = BTreeMap::new();
        for &key in &needed_keys {
            if self.pipelines.contains_key(&key) {
                continue;
            }
            let &(shader_key, _) = needed_shaders.get(&key.shader_hash).ok_or_else(|| {
                render_err("internal error: staged pick surface shader missing metadata")
            })?;
            let module = self
                .modules
                .get(&key.shader_hash)
                .map(|c| &c.module)
                .or_else(|| shared_modules.module(&key.shader_hash))
                .or_else(|| new_modules.get(&key.shader_hash))
                .ok_or_else(|| {
                    render_err("internal error: staged pick surface shader module missing")
                })?;
            let layout = if key.skinned {
                skin_pl.ok_or_else(|| {
                    render_err("internal error: missing skinned pick pipeline layout")
                })?
            } else {
                static_pl
            };
            let pipeline = create_pick_surface_pipeline_checked(
                device,
                layout,
                module,
                shader_key,
                key.skinned,
            )?;
            new_pipelines.insert(key, pipeline);
        }

        Ok(PickSurfaceStage {
            needed_shaders: needed_shaders.into_keys().collect(),
            needed_keys,
            new_modules,
            new_pipelines,
        })
    }

    fn commit(
        &mut self,
        stage: PickSurfaceStage,
    ) -> BTreeMap<PickSurfaceKey, wgpu::RenderPipeline> {
        if stage.needed_keys.is_empty() {
            return BTreeMap::new();
        }
        #[cfg(test)]
        {
            self.total_module_compiles += stage.new_modules.len();
            self.total_pipeline_compiles += stage.new_pipelines.len();
        }
        self.use_seq = self.use_seq.saturating_add(1);
        let now = self.use_seq;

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

        let total_after = self
            .pipelines
            .len()
            .saturating_add(stage.new_pipelines.len());
        if total_after > self.max_pipelines {
            let to_evict = total_after - self.max_pipelines;
            let mut cold: Vec<(u64, PickSurfaceKey)> = self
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
                    CachedPickPipeline {
                        pipeline,
                        last_used: now,
                    },
                );
            } else {
                #[cfg(test)]
                {
                    self.total_ephemeral_pipelines += 1;
                }
                ephemeral.insert(key, pipeline);
            }
        }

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
                    CachedPickModule {
                        module,
                        last_used: now,
                    },
                );
            }
        }

        ephemeral
    }

    fn get(&self, key: &PickSurfaceKey) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(key).map(|entry| &entry.pipeline)
    }
}

struct PickTargets {
    dims: (u32, u32),
    id_tex: wgpu::Texture,
    id_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
}

impl PickTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let id_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-pick-id-target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Uint,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let id_view = id_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-pick-depth-target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            dims: (width, height),
            id_tex,
            id_view,
            depth_view,
        }
    }
}

struct PickSkinState {
    bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    base_pipe: wgpu::RenderPipeline,
}

impl PickSkinState {
    fn new(
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let bgl = skin::create_skin_bgl(device);
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-pick-skin-layout"),
            bind_group_layouts: &[
                Some(frame_bgl),
                Some(shadow_bgl),
                Some(material_bgl),
                Some(&bgl),
            ],
            immediate_size: 0,
        });
        let base_pipe = create_pick_pipeline(
            device,
            &pl,
            scene_shader,
            "vs_main_skin",
            "fs_pick_base",
            true,
            "scrim-pick-base-skin-pipeline",
        );
        Self { bgl, pl, base_pipe }
    }
}

/// Lazily initialized, completely isolated GPU state for [`Renderer::pick_visible_instance*`].
pub(super) struct PickState {
    targets: Option<PickTargets>,
    readback_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    inst_buf_cap: usize,
    inst_shadow: Vec<InstanceGpu>,
    frame_bg: wgpu::BindGroup,
    shadow_bg: wgpu::BindGroup,
    bound_surface_field_upload_id: Option<u64>,
    textures: texture::TextureCache,
    primitive_cache: BTreeMap<String, GpuMesh>,
    custom_mesh_cache: mesh_cache::CustomMeshCache,
    static_pl: wgpu::PipelineLayout,
    base_static_pipe: wgpu::RenderPipeline,
    skin: Option<PickSkinState>,
    surface_cache: PickSurfaceCache,
}

impl PickState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        shadow_sampler: &wgpu::Sampler,
        pbr_lut_view: &wgpu::TextureView,
        point_shadow_fallback_view: &wgpu::TextureView,
        point_shadow_uniform_buf: &wgpu::Buffer,
        planar_refl_fallback_view: &wgpu::TextureView,
        area_light_uniform_buf: &wgpu::Buffer,
        reflection_probe_fallback_view: &wgpu::TextureView,
    ) -> Self {
        let textures = texture::TextureCache::new(device, queue);
        let static_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-pick-static-layout"),
            bind_group_layouts: &[Some(frame_bgl), Some(shadow_bgl), Some(&textures.layout)],
            immediate_size: 0,
        });
        let base_static_pipe = create_pick_pipeline(
            device,
            &static_pl,
            scene_shader,
            "vs_main",
            "fs_pick_base",
            false,
            "scrim-pick-base-static-pipeline",
        );
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-pick-readback-buf"),
            size: PICK_READBACK_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-pick-frame-uniforms"),
            size: size_of::<FrameUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let inst_buf_cap = 1usize;
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-pick-instances-buf"),
            size: (inst_buf_cap * size_of::<InstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bg = create_frame_bind_group(device, frame_bgl, &uniform_buf, &inst_buf);
        let shadow_bg = create_shadow_bind_group(
            device,
            shadow_bgl,
            point_shadow_fallback_view,
            shadow_sampler,
            pbr_lut_view,
            point_shadow_fallback_view,
            point_shadow_uniform_buf,
            planar_refl_fallback_view,
            textures.black_linear_view(),
            area_light_uniform_buf,
            reflection_probe_fallback_view,
            planar_refl_fallback_view,
            point_shadow_fallback_view,
            textures.white_srgb_view(),
        );
        Self {
            targets: None,
            readback_buf,
            uniform_buf,
            inst_buf,
            inst_buf_cap,
            inst_shadow: Vec::new(),
            frame_bg,
            shadow_bg,
            bound_surface_field_upload_id: None,
            textures,
            primitive_cache: BTreeMap::new(),
            custom_mesh_cache: mesh_cache::CustomMeshCache::new(),
            static_pl,
            base_static_pipe,
            skin: None,
            surface_cache: PickSurfaceCache::new(),
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let needs_new = self
            .targets
            .as_ref()
            .is_none_or(|t| t.dims != (width, height));
        if needs_new {
            self.targets = Some(PickTargets::new(device, width, height));
        }
    }

    #[inline]
    fn lookup_mesh<'a>(
        &'a self,
        item: &PickDrawItem,
        pending: &'a BTreeMap<String, GpuMesh>,
    ) -> Option<&'a GpuMesh> {
        if item.is_custom {
            self.custom_mesh_cache.get(&item.key)
        } else {
            self.primitive_cache
                .get(&item.key)
                .or_else(|| pending.get(&item.key))
        }
    }
}

pub(super) struct PickDrawItem {
    pub(super) slot: u32,
    pub(super) key: String,
    pub(super) is_custom: bool,
    pub(super) skin_palette: Option<u64>,
    pub(super) surface_shader: Option<[u64; 2]>,
    pub(super) mat_key: texture::MaterialTextureKey,
}

fn pick_material_key(
    material: &crate::Material,
    has_surface_shader: bool,
) -> texture::MaterialTextureKey {
    if has_surface_shader {
        let mut key = texture::material_key(material);
        // Pick never samples `lightmap_tex`; keep slot 5 unbound to avoid duplicating lightmap VRAM.
        key[5] = None;
        key
    } else if material.alpha_cutoff.is_some() {
        [material.base_color_texture, None, None, None, None, None]
    } else {
        [None; 6]
    }
}

fn create_pick_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    skinned: bool,
    label: &str,
) -> wgpu::RenderPipeline {
    let static_buffers = [
        Some(skin::vertex_layout_base()),
        Some(skin::vertex_layout_lightmap_uv()),
    ];
    let skin_buffers = [
        Some(skin::vertex_layout_base()),
        Some(skin::vertex_layout_skin()),
        Some(skin::vertex_layout_lightmap_uv()),
    ];
    let buffers: &[Option<wgpu::VertexBufferLayout<'_>>] = if skinned {
        &skin_buffers
    } else {
        &static_buffers
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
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
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rg32Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_pick_surface_pipeline_checked(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    shader_key: u64,
    skinned: bool,
) -> Result<wgpu::RenderPipeline, Error> {
    let vs_entry = if skinned { "vs_main_skin" } else { "vs_main" };
    let label = if skinned {
        format!("scrim-pick-surface-skin-pipeline:{shader_key}")
    } else {
        format!("scrim-pick-surface-static-pipeline:{shader_key}")
    };
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline =
        create_pick_pipeline(device, layout, module, vs_entry, "fs_pick", skinned, &label);
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(render_err(format!(
            "surface_shaders[{shader_key}] pick pipeline validation failed: {err}"
        )));
    }
    Ok(pipeline)
}

fn build_pick_uniforms(
    frame: &Frame,
    camera: &Camera,
    width: u32,
    height: u32,
) -> FrameUniformsGpu {
    let basis = compute_camera_basis(camera, width, height);
    let (surface_field_u_row, surface_field_v_row, surface_field_params) =
        resolve_surface_field_uniforms(frame);

    let mut uniforms = FrameUniformsGpu::zeroed();
    uniforms.view_proj = basis.view_proj.to_cols_array_2d();
    uniforms.camera_pos = [camera.eye.x, camera.eye.y, camera.eye.z, 0.0];
    uniforms.cam_right = [basis.cam_right.x, basis.cam_right.y, basis.cam_right.z, 0.0];
    uniforms.cam_up = [basis.cam_up.x, basis.cam_up.y, basis.cam_up.z, 0.0];
    uniforms.cam_fwd = [basis.cam_fwd.x, basis.cam_fwd.y, basis.cam_fwd.z, 0.0];
    uniforms.refl_params = [0.0; 4];
    uniforms.time_params = [frame.elapsed_s as f32, 0.0, 0.0, 0.0];
    uniforms.surface_field_u_row = surface_field_u_row;
    uniforms.surface_field_v_row = surface_field_v_row;
    uniforms.surface_field_params = surface_field_params;
    uniforms
}

pub(super) fn pick_run_end(items: &[PickDrawItem], visible: &[bool], start: usize) -> usize {
    let first = &items[start];
    let mut j = start + 1;
    while let Some(next) = items.get(j) {
        if !visible[j]
            || next.slot != first.slot + (j - start) as u32
            || next.is_custom != first.is_custom
            || next.key != first.key
            || next.skin_palette != first.skin_palette
            || next.surface_shader != first.surface_shader
            || next.mat_key != first.mat_key
        {
            break;
        }
        j += 1;
    }
    j
}

fn validate_pick_args(
    device: &wgpu::Device,
    camera: &Camera,
    width: u32,
    height: u32,
    px: u32,
    py: u32,
) -> Result<(), Error> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(render_err(format!(
            "pick target dimensions {width}x{height} out of range (1..={MAX_DIMENSION})"
        )));
    }
    let max_tex = device.limits().max_texture_dimension_2d;
    if width > max_tex || height > max_tex {
        return Err(render_err(format!(
            "pick target dimensions {width}x{height} exceed device limit max_texture_dimension_2d={max_tex}"
        )));
    }
    if px >= width || py >= height {
        return Err(render_err(format!(
            "pick pixel ({px}, {py}) out of bounds for {width}x{height} target"
        )));
    }
    camera.validate()?;
    Ok(())
}

impl Renderer {
    #[cfg(test)]
    pub(crate) fn pick_initialized(&self) -> bool {
        self.pick.is_some()
    }

    #[cfg(test)]
    pub(crate) fn pick_surface_cache_stats(&self) -> (usize, usize, usize, usize, usize) {
        self.pick
            .as_ref()
            .map_or((0, 0, 0, 0, 0), |p| p.surface_cache.stats())
    }

    #[cfg(test)]
    pub(crate) fn set_pick_surface_cache_caps_for_test(
        &mut self,
        max_pipelines: usize,
        max_modules: usize,
    ) {
        let pick = self.pick.get_or_insert_with(|| {
            PickState::new(
                &self.device,
                &self.queue,
                &self.scene_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.shadow_sampler,
                &self.pbr_lut_view,
                &self.point_shadow_fallback_view,
                &self.point_shadow_uniform_buf,
                &self.planar_refl_fallback_view,
                &self.area_light_uniform_buf,
                &self.reflection_probe_fallback_view,
            )
        });
        pick.surface_cache
            .set_caps_for_test(max_pipelines, max_modules);
    }

    /// Identifies the nearest visible opaque or alpha-cutout instance at pixel `(px, py)`
    /// (`0 <= px < width`, `0 <= py < height`, top-left origin) using `frame.camera` and
    /// `self.config()` dimensions, after evaluating main-pass `alpha_cutoff` and procedural
    /// [`crate::SurfaceShaderData`] (`eval_surface`) cutouts.
    ///
    /// Returns `Ok(None)` when the pixel shows only background/sky (or only excluded geometry).
    ///
    /// # Semantics & Isolation
    /// - Single-sample (`1×`) pixel-center evaluation with main-pass `Ccw`/`Face::Back` culling
    ///   and a `2×2`-aligned scissor rect so `fwidth`/`dpdx`/`dpdy` and texture mip selection
    ///   match the main pass. Blocks synchronously on the single-pixel GPU readback. When
    ///   `frame.post_fx.msaa_samples == 4`, sub-pixel AA edge coverage is not resolved here; the
    ///   pixel center is sampled directly.
    /// - Accepts valid frames with `post_fx.hdr_pipeline = true` even on SDR-only adapters
    ///   (picking always renders into core WebGPU `Rg32Uint` + `Depth32Float`).
    /// - Excludes alpha-blended/translucent and transmissive instances, sky backdrop, UI overlays,
    ///   post-FX outlines/occluded highlights, and planar-reflection images (a reflective mirror
    ///   reports its own instance, never the reflected object).
    /// - Lazily allocates its isolated `PickState` GPU pipelines/buffers on the first validated
    ///   query containing opaque/cutout geometry (before fallible custom-mesh/surface-shader
    ///   staging; zero `PickState` allocation when unused or on
    ///   empty/all-translucent/rejected-argument frames) and is strictly read-only with respect
    ///   to simulation state, [`Frame::ir_hash`], and all main `Renderer` caches,
    ///   [`Self::last_render_stats`], [`Self::last_shadow_diagnostics`],
    ///   [`Self::last_surface_shader_misses`], and [`Self::last_frame_timing`].
    pub fn pick_visible_instance(
        &mut self,
        frame: &Frame,
        px: u32,
        py: u32,
    ) -> Result<Option<PixelHit>, Error> {
        let prepared = PreparedFrame::prepare(frame)?;
        let camera = &prepared.frame().camera;
        validate_pick_args(
            &self.device,
            camera,
            self.cfg.width,
            self.cfg.height,
            px,
            py,
        )?;
        self.pick_visible_instance_inner(&prepared, camera, self.cfg.width, self.cfg.height, px, py)
    }

    /// Like [`Self::pick_visible_instance`], reusing a [`PreparedFrame`]'s validation and
    /// posed bounds.
    pub fn pick_visible_instance_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
        px: u32,
        py: u32,
    ) -> Result<Option<PixelHit>, Error> {
        let camera = &prepared.frame().camera;
        validate_pick_args(
            &self.device,
            camera,
            self.cfg.width,
            self.cfg.height,
            px,
            py,
        )?;
        self.pick_visible_instance_inner(prepared, camera, self.cfg.width, self.cfg.height, px, py)
    }

    /// Like [`Self::pick_visible_instance`], evaluating an explicit `camera` and viewport
    /// size `(width, height)` against the full [`Frame::instances`] list (unlike
    /// [`crate::MultiviewCapture`], which may isolate an [`crate::InstanceSelection`] subset),
    /// returning indices into [`Frame::instances`].
    pub fn pick_visible_instance_at(
        &mut self,
        frame: &Frame,
        camera: &Camera,
        width: u32,
        height: u32,
        px: u32,
        py: u32,
    ) -> Result<Option<PixelHit>, Error> {
        validate_pick_args(&self.device, camera, width, height, px, py)?;
        let prepared = PreparedFrame::prepare(frame)?;
        self.pick_visible_instance_inner(&prepared, camera, width, height, px, py)
    }

    /// Like [`Self::pick_visible_instance_at`], reusing a [`PreparedFrame`]'s validation and
    /// posed bounds.
    pub fn pick_visible_instance_at_prepared(
        &mut self,
        prepared: &PreparedFrame<'_>,
        camera: &Camera,
        width: u32,
        height: u32,
        px: u32,
        py: u32,
    ) -> Result<Option<PixelHit>, Error> {
        validate_pick_args(&self.device, camera, width, height, px, py)?;
        self.pick_visible_instance_inner(prepared, camera, width, height, px, py)
    }

    fn pick_visible_instance_inner(
        &mut self,
        prepared: &PreparedFrame<'_>,
        camera: &Camera,
        width: u32,
        height: u32,
        px: u32,
        py: u32,
    ) -> Result<Option<PixelHit>, Error> {
        let frame = prepared.frame();
        let limits = self.device.limits();
        texture::device_sizes(frame, limits.max_texture_dimension_2d)?;

        let opaque_indices: Vec<usize> = frame
            .instances
            .iter()
            .enumerate()
            .filter_map(|(i, inst)| (!texture::translucent(frame, &inst.material)).then_some(i))
            .collect();
        if opaque_indices.is_empty() {
            return Ok(None);
        }

        let storage_bytes = opaque_indices.len() * size_of::<InstanceGpu>();
        let max_storage = limits.max_storage_buffer_binding_size;
        let max_buf = limits.max_buffer_size;
        if storage_bytes as u64 > max_storage {
            return Err(render_err(format!(
                "pick instance storage buffer ({storage_bytes} bytes) exceeds device limit max_storage_buffer_binding_size={max_storage}"
            )));
        }
        if storage_bytes as u64 > max_buf {
            return Err(render_err(format!(
                "pick instance storage buffer ({storage_bytes} bytes) exceeds device limit max_buffer_size={max_buf}"
            )));
        }

        let mut referenced_palettes: BTreeSet<u64> = BTreeSet::new();
        let mut referenced_custom: BTreeSet<&str> = BTreeSet::new();
        let mut referenced_skinned_custom: BTreeSet<&str> = BTreeSet::new();
        for &frame_idx in &opaque_indices {
            let inst = &frame.instances[frame_idx];
            if let Some(pal) = inst.skin_palette {
                referenced_palettes.insert(pal);
            }
            if let Primitive::Custom(name) = &inst.mesh {
                referenced_custom.insert(name.as_str());
                if inst.skin_palette.is_some() {
                    referenced_skinned_custom.insert(name.as_str());
                }
            }
        }
        let skin_plan =
            skin::SkinUploadPlan::build_for_palettes(&self.device, frame, referenced_palettes)?;

        let device = &self.device;
        let queue = &self.queue;
        let scene_shader = &self.scene_shader;
        let frame_bgl = &self.frame_bgl;
        let shadow_bgl = &self.shadow_bgl;
        let shadow_sampler = &self.shadow_sampler;
        let pbr_lut_view = &self.pbr_lut_view;
        let point_shadow_fallback_view = &self.point_shadow_fallback_view;
        let point_shadow_uniform_buf = &self.point_shadow_uniform_buf;
        let planar_refl_fallback_view = &self.planar_refl_fallback_view;
        let area_light_uniform_buf = &self.area_light_uniform_buf;
        let reflection_probe_fallback_view = &self.reflection_probe_fallback_view;
        let shared_surface_shaders = &self.surface_shaders;
        let label_passes = self.label_passes;

        let pick = self.pick.get_or_insert_with(|| {
            PickState::new(
                device,
                queue,
                scene_shader,
                frame_bgl,
                shadow_bgl,
                shadow_sampler,
                pbr_lut_view,
                point_shadow_fallback_view,
                point_shadow_uniform_buf,
                planar_refl_fallback_view,
                area_light_uniform_buf,
                reflection_probe_fallback_view,
            )
        });

        let empty_lightmap: BTreeSet<&str> = BTreeSet::new();
        let custom_stage = pick.custom_mesh_cache.stage(
            device,
            prepared,
            &referenced_custom,
            &referenced_skinned_custom,
            &empty_lightmap,
        )?;

        let mut pending = BTreeMap::new();
        let mut instance_gpu: Vec<InstanceGpu> = Vec::with_capacity(opaque_indices.len());
        let mut draw_items: Vec<PickDrawItem> = Vec::with_capacity(opaque_indices.len());
        let mut world_aabbs: Vec<Option<Aabb>> = Vec::with_capacity(opaque_indices.len());

        for (slot, &frame_idx) in opaque_indices.iter().enumerate() {
            let inst = &frame.instances[frame_idx];
            let key = primitive_cache_key(&inst.mesh);
            let is_custom = matches!(inst.mesh, Primitive::Custom(_));
            if !is_custom && !pick.primitive_cache.contains_key(&key) && !pending.contains_key(&key)
            {
                let mesh = generate_primitive(&inst.mesh)?;
                let gpu = upload_mesh(device, &key, &mesh, None, None)?;
                pending.insert(key.clone(), gpu);
            }
            let surface_shader = inst
                .material
                .surface_shader
                .and_then(|k| frame.surface_shaders.get(&k))
                .map(SurfaceShaderData::content_hash);
            let mat_key = pick_material_key(&inst.material, surface_shader.is_some());
            let mut gpu_inst = build_instance_gpu(frame, inst, surface_shader, false);
            // Pick never uploads `lm_vb` or samples lightmaps; zero `lightmap_params` so
            // `vs_main`/`vs_main_skin` never transform raw `vb` fallback bytes into `lightmap_uv`.
            gpu_inst.lightmap_params = [0.0; 4];
            instance_gpu.push(gpu_inst);
            draw_items.push(PickDrawItem {
                slot: slot as u32,
                key: match &inst.mesh {
                    Primitive::Custom(name) => name.clone(),
                    _ => key,
                },
                is_custom,
                skin_palette: inst.skin_palette,
                surface_shader,
                mat_key,
            });
            world_aabbs.push(prepared.instance_world_aabb(frame_idx, inst).ok());
        }

        let staged_skin = if skin_plan.is_some() && pick.skin.is_none() {
            Some(PickSkinState::new(
                device,
                scene_shader,
                frame_bgl,
                shadow_bgl,
                &pick.textures.layout,
            ))
        } else {
            None
        };
        let skin_pl_ref = pick.skin.as_ref().or(staged_skin.as_ref()).map(|s| &s.pl);
        let surface_stage = pick.surface_cache.stage(
            device,
            &pick.static_pl,
            skin_pl_ref,
            shared_surface_shaders,
            frame,
            &opaque_indices,
        )?;

        // All fallible preparation passed. Commit staged pick-local resources.
        if let Some(skin_state) = staged_skin {
            pick.skin = Some(skin_state);
        }
        let ephemeral_surface = pick.surface_cache.commit(surface_stage);
        pick.custom_mesh_cache.commit(custom_stage);
        if pick.primitive_cache.len() == MAX_CACHED_PRIMITIVES && !pending.is_empty() {
            let live: BTreeSet<&str> = draw_items
                .iter()
                .filter(|d| !d.is_custom)
                .map(|d| d.key.as_str())
                .collect();
            pick.primitive_cache
                .retain(|key, _| live.contains(key.as_str()));
        }
        while pick.primitive_cache.len() < MAX_CACHED_PRIMITIVES {
            let Some((key, mesh)) = pending.pop_first() else {
                break;
            };
            pick.primitive_cache.insert(key, mesh);
        }

        let uniforms = build_pick_uniforms(frame, camera, width, height);
        let view_proj = Mat4::from_cols_array_2d(&uniforms.view_proj);
        let view_frustum = frustum::Frustum::from_view_proj(view_proj);
        let mut visible_mask = Vec::with_capacity(draw_items.len());
        let mut visible_count = 0usize;
        for &aabb in &world_aabbs {
            let vis = match (view_frustum, aabb) {
                (Some(f), Some(b)) => f.intersects_aabb(b),
                _ => true,
            };
            if vis {
                visible_count += 1;
            }
            visible_mask.push(vis);
        }
        if visible_count == 0 {
            return Ok(None);
        }

        let skin_upload = skin_plan.map(|plan| {
            let skin_state = pick.skin.as_ref().expect("pick skin state initialized");
            plan.upload(device, queue, &skin_state.bgl, frame)
        });
        let has_surface_shader = draw_items.iter().any(|d| d.surface_shader.is_some());
        pick.textures.prepare_for_keys(
            device,
            queue,
            frame,
            draw_items.iter().map(|d| d.mat_key),
            texture::TexturePrepareOpts {
                include_sun_filter: false,
                include_surface_field: has_surface_shader,
                byte_limit: MAX_TEXTURE_CACHE_BYTES,
            },
        );
        let surface_field_tex_key = if has_surface_shader {
            resolve_surface_field(frame).map(|(k, _)| k)
        } else {
            None
        };
        let (surface_field_view, surface_field_upload_id) =
            pick.textures.view_and_id_or_black(surface_field_tex_key);
        if surface_field_upload_id != pick.bound_surface_field_upload_id {
            pick.shadow_bg = create_shadow_bind_group(
                device,
                shadow_bgl,
                point_shadow_fallback_view,
                shadow_sampler,
                pbr_lut_view,
                point_shadow_fallback_view,
                point_shadow_uniform_buf,
                planar_refl_fallback_view,
                surface_field_view,
                area_light_uniform_buf,
                reflection_probe_fallback_view,
                planar_refl_fallback_view,
                point_shadow_fallback_view,
                pick.textures.white_srgb_view(),
            );
            pick.bound_surface_field_upload_id = surface_field_upload_id;
        }

        if instance_gpu.len() > pick.inst_buf_cap {
            let max_slots = (max_storage.min(max_buf) / (size_of::<InstanceGpu>() as u64)) as usize;
            let new_cap = instance_gpu
                .len()
                .next_power_of_two()
                .min(max_slots)
                .max(instance_gpu.len());
            pick.inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scrim-pick-instances-buf"),
                size: (new_cap * size_of::<InstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            pick.inst_buf_cap = new_cap;
            pick.frame_bg =
                create_frame_bind_group(device, frame_bgl, &pick.uniform_buf, &pick.inst_buf);
            pick.inst_shadow.clear();
        }
        if let Some((first, last)) = diff_instance_span(&pick.inst_shadow, &instance_gpu) {
            let dirty_slice = bytemuck::cast_slice(&instance_gpu[first..=last]);
            let byte_offset = (first * size_of::<InstanceGpu>()) as u64;
            queue.write_buffer(&pick.inst_buf, byte_offset, dirty_slice);
            if pick.inst_shadow.len() < instance_gpu.len() {
                pick.inst_shadow
                    .resize(instance_gpu.len(), InstanceGpu::zeroed());
            }
            pick.inst_shadow[first..=last].copy_from_slice(&instance_gpu[first..=last]);
        }
        queue.write_buffer(&pick.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        pick.ensure_targets(device, width, height);
        let targets = pick.targets.as_ref().expect("pick targets initialized");

        // Align scissor to the hardware 2x2 fragment quad containing (px, py) so
        // screen-space derivatives (fwidth/dpdx/dpdy) and texture mip selection match main pass.
        let x0 = px & !1;
        let y0 = py & !1;
        let sw = (width - x0).min(2);
        let sh = (height - y0).min(2);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scrim-pick-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: label_passes.then_some("scrim-pick-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.id_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            pass.set_scissor_rect(x0, y0, sw, sh);

            let mut bound_pipeline: Option<(bool, Option<[u64; 2]>)> = None;
            let mut bound_mat: Option<texture::MaterialTextureKey> = None;
            let mut bound_skin_off: Option<u32> = None;
            let skin_base_pipe = pick.skin.as_ref().map(|s| &s.base_pipe);

            let mut i = 0usize;
            while i < draw_items.len() {
                if !visible_mask[i] {
                    i += 1;
                    continue;
                }
                let item = &draw_items[i];
                let j = pick_run_end(&draw_items, &visible_mask, i);
                let start = item.slot;
                let end = draw_items[j - 1].slot + 1;
                if let Some(mesh) = pick.lookup_mesh(item, &pending) {
                    let skinned = item.skin_palette.is_some();
                    let pipe = if let Some(hash) = item.surface_shader {
                        let key = PickSurfaceKey {
                            shader_hash: hash,
                            skinned,
                        };
                        pick.surface_cache
                            .get(&key)
                            .or_else(|| ephemeral_surface.get(&key))
                    } else if skinned {
                        skin_base_pipe
                    } else {
                        Some(&pick.base_static_pipe)
                    };
                    if let Some(pipe) = pipe {
                        let desired = (skinned, item.surface_shader);
                        if bound_pipeline != Some(desired) {
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, &pick.frame_bg, &[]);
                            pass.set_bind_group(1, &pick.shadow_bg, &[]);
                            bound_pipeline = Some(desired);
                            bound_mat = None;
                            bound_skin_off = None;
                        }
                        if bound_mat != Some(item.mat_key) {
                            pass.set_bind_group(2, pick.textures.group(item.mat_key), &[]);
                            bound_mat = Some(item.mat_key);
                        }
                        if let Some(pal_key) = item.skin_palette {
                            if let (Some(upload), Some(skin_vb)) =
                                (skin_upload.as_ref(), mesh.skin_vb.as_ref())
                                && let Some(&off) = upload.offsets.get(&pal_key)
                            {
                                if bound_skin_off != Some(off) {
                                    pass.set_bind_group(3, &upload.bind_group, &[off]);
                                    bound_skin_off = Some(off);
                                }
                                pass.set_vertex_buffer(0, mesh.vb.slice(..));
                                pass.set_vertex_buffer(1, skin_vb.slice(..));
                                pass.set_vertex_buffer(
                                    2,
                                    mesh.lm_vb.as_ref().unwrap_or(&mesh.vb).slice(..),
                                );
                                pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                                pass.draw_indexed(0..mesh.index_count, 0, start..end);
                            } else {
                                debug_assert!(
                                    false,
                                    "skinned pick draw missing prepared upload/skin_vb/offset"
                                );
                            }
                        } else {
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_vertex_buffer(
                                1,
                                mesh.lm_vb.as_ref().unwrap_or(&mesh.vb).slice(..),
                            );
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..mesh.index_count, 0, start..end);
                        }
                    } else {
                        debug_assert!(false, "pick draw missing prepared pipeline");
                    }
                }
                i = j;
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.id_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &pick.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        let submitted = queue.submit([encoder.finish()]);
        #[cfg(not(target_family = "wasm"))]
        if submitted.is_none() && device.as_core().is_some() {
            return Err(render_err(
                "wgpu queue submission failed during pixel pick without returning a submission index",
            ));
        }

        struct UnmapGuard<'a>(&'a wgpu::Buffer);
        impl Drop for UnmapGuard<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }

        let slice = pick.readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _unmap_guard = UnmapGuard(&pick.readback_buf);

        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| render_err(format!("wgpu device poll failed during pixel pick: {e}")))?;
        rx.recv()
            .map_err(|_| render_err("pixel pick readback channel closed before GPU map completed"))?
            .map_err(|e| render_err(format!("GPU pixel pick map_async failed: {e}")))?;

        let words: [u32; 2] = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| render_err(format!("GPU pixel pick get_mapped_range failed: {e}")))?;
            *bytemuck::from_bytes(&mapped[..8])
        };
        drop(_unmap_guard);

        let raw_id = words[0];
        let depth_bits = words[1];
        if raw_id == 0 {
            return Ok(None);
        }
        let slot = (raw_id - 1) as usize;
        let Some(&instance_index) = opaque_indices.get(slot) else {
            return Err(render_err(format!(
                "pixel pick returned out-of-range instance slot {slot} (opaque count {})",
                opaque_indices.len()
            )));
        };
        let inst = &frame.instances[instance_index];
        let raw_depth = f32::from_bits(depth_bits);
        Ok(Some(PixelHit {
            instance_index,
            id: inst.id,
            label: inst.label.clone(),
            depth: if raw_depth == 0.0 { 0.0 } else { raw_depth },
        }))
    }
}
