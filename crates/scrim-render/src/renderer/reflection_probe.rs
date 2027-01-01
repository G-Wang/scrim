//! GPU cache, fallback texture, and caller-owned non-recursive 6-face baker for
//! stateless 2D octahedral HDR reflection probes (Issue #146).

use super::pipelines::{create_frame_bind_group, make_depth};
use super::{
    DrawItem, InstanceGpu, MAX_CACHED_PRIMITIVES, MAX_TEXTURE_CACHE_BYTES, RenderConfig, Renderer,
    area_light, build_frame_uniforms, build_instance_gpu, build_sun_shadow_projection,
    cull_view_instances, diff_instance_span, frustum, needs_world_overflow_check, point_shadow,
    post_fx, primitive_cache_key, resolve_sun_light_filter, resolve_surface_field, skin,
    surface_shader, texture, upload_mesh,
};
use crate::ir::{
    PostFxConfig, PreparedFrame, Primitive, ReflectionProbeBakeSpec, ReflectionProbeData,
    cube_face_cameras, f16_bits_to_f32, render_err, srgb_to_linear_channel,
};
use crate::mesh::{Aabb, generate_primitive};
use bytemuck::Zeroable;
use scrim_core::Error;
use scrim_core::glam::{Mat4, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc;

/// Content-hash-keyed resident GPU octahedral mip-chain texture bound at `@group(1) @binding(8)`.
///
/// Pure cache: never carries live frame-history state; rendering semantics depend solely on
/// the current [`crate::ir::Frame`]'s `reflection_probe` payload.
pub(super) struct ReflectionProbeGpuCache {
    pub(super) content_hash: [u64; 2],
    pub(super) base_size: u32,
    pub(super) mip_levels: u32,
    pub(super) view: wgpu::TextureView,
}

impl ReflectionProbeGpuCache {
    pub(super) fn matches(&self, data: &ReflectionProbeData) -> bool {
        self.content_hash == data.content_hash()
            && self.base_size == data.base_size()
            && self.mip_levels == data.mip_levels()
    }

    pub(super) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &ReflectionProbeData,
    ) -> Self {
        let base_size = data.base_size();
        let mip_levels = data.mip_levels();
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-reflection-probe"),
            size: wgpu::Extent3d {
                width: base_size,
                height: base_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        for mip in 0..mip_levels {
            let Some((dim, bytes)) = data.mip_slice(mip) else {
                break;
            };
            let copy = wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            };
            queue.write_texture(
                copy,
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(dim * 8),
                    rows_per_image: Some(dim),
                },
                wgpu::Extent3d {
                    width: dim,
                    height: dim,
                    depth_or_array_layers: 1,
                },
            );
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("scrim-reflection-probe-all-mips"),
            base_mip_level: 0,
            mip_level_count: Some(mip_levels),
            ..wgpu::TextureViewDescriptor::default()
        });
        Self {
            content_hash: data.content_hash(),
            base_size,
            mip_levels,
            view,
        }
    }
}

/// Creates a `1×1` zeroed `Rgba16Float` fallback view bound at `@group(1) @binding(8)`
/// whenever no reflection probe has been uploaded yet.
pub(super) fn make_fallback_probe_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-reflection-probe-fallback"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        tex.as_image_copy(),
        &[0u8; 8],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(1),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Renderer {
    /// Explicitly bakes a stateless, content-hashed 2D octahedral HDR [`ReflectionProbeData`]
    /// from `frame` at `spec.position` with deterministic CPU GGX roughness prefiltering.
    ///
    /// To forbid recursive reflections and hidden renderer history by construction:
    /// - Captures all 6 cube faces with `reflection_probe = None`, `planar_reflection = None`,
    ///   `occluded_highlight = None`, `sun.shadow_cascade = None`, opaque sky
    ///   (`transparent_background = false`), and `spec.exclude_ids` omitted from the capture.
    /// - Renders in linear HDR (`Rgba16Float`, skipping bloom/tonemapping) whenever the device
    ///   supports both HDR render targets and `Rgba16Float` `COPY_SRC` readback (`hdr_caps.supported && copy_src_hdr`);
    ///   otherwise falls back cleanly to SDR rendering (ACES-tonemapped and linear-decoded from
    ///   sRGB, compressing radiance `> 1.0` into `[0, 1]`).
    /// - Post-FX (`bloom`, `depth_fog`, `fog_max_distance`, `local_fog_volumes`) is disabled
    ///   during capture, so any non-zero `environment.fog_density` evaluates inline exponential
    ///   distance fog directly in the cube-face pass.
    /// - Preserves [`Self::last_render_stats`], [`Self::last_shadow_diagnostics`],
    ///   [`Self::last_surface_shader_misses`], and [`Self::last_frame_timing`] untouched.
    pub fn bake_reflection_probe(
        &mut self,
        frame: &crate::ir::Frame,
        spec: &ReflectionProbeBakeSpec,
    ) -> Result<ReflectionProbeData, Error> {
        spec.validate()?;
        frame.validate()?;

        let limits = self.device.limits();
        if spec.face_size > limits.max_texture_dimension_2d {
            return Err(render_err(format!(
                "reflection probe bake face_size={} exceeds device limit max_texture_dimension_2d={}",
                spec.face_size, limits.max_texture_dimension_2d
            )));
        }
        if spec.probe_size > limits.max_texture_dimension_2d {
            return Err(render_err(format!(
                "reflection probe bake probe_size={} exceeds device limit max_texture_dimension_2d={}",
                spec.probe_size, limits.max_texture_dimension_2d
            )));
        }
        let use_hdr = self.hdr_caps.supported && self.hdr_caps.copy_src_hdr;
        let bytes_per_pixel: u32 = if use_hdr { 8 } else { 4 };
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let unpadded_bytes_per_row = spec.face_size * bytes_per_pixel;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let readback_bytes = u64::from(padded_bytes_per_row) * u64::from(spec.face_size);
        if readback_bytes > limits.max_buffer_size {
            return Err(render_err(format!(
                "reflection probe bake readback buffer ({readback_bytes} bytes) exceeds device limit max_buffer_size={}",
                limits.max_buffer_size
            )));
        }

        let cameras = cube_face_cameras(spec.position, spec.near, spec.far)?;
        let exclude_set: BTreeSet<u64> = spec.exclude_ids.iter().copied().collect();

        let mut bake_frame = frame.clone();
        if !exclude_set.is_empty() {
            bake_frame
                .instances
                .retain(|inst| !exclude_set.contains(&inst.id));
        }
        bake_frame.camera = cameras[0].clone();
        bake_frame.reflection_probe = None;
        bake_frame.planar_reflection = None;
        bake_frame.occluded_highlight = None;
        bake_frame.environment.transparent_background = false;
        bake_frame.sun.shadow_cascade = None;
        bake_frame.post_fx = PostFxConfig {
            hdr_pipeline: use_hdr,
            ..PostFxConfig::default()
        };

        let prepared = PreparedFrame::prepare(&bake_frame)?;
        let instances = &bake_frame.instances;
        texture::device_sizes(&bake_frame, limits.max_texture_dimension_2d)?;

        let mut world_aabbs: Vec<Option<Aabb>> = Vec::with_capacity(instances.len());
        let mut caster_bounds = None::<Aabb>;
        let mut all_bounds = None::<Aabb>;
        let mut first_all_err = None::<Error>;
        for (idx, inst) in instances.iter().enumerate() {
            let is_caster = inst.cast_shadow && !texture::translucent(&bake_frame, &inst.material);
            match prepared.instance_world_aabb(idx, inst) {
                Ok(b) => {
                    world_aabbs.push(Some(b));
                    all_bounds = Some(all_bounds.map_or(b, |a| a.union(b)));
                    if is_caster {
                        caster_bounds = Some(caster_bounds.map_or(b, |a| a.union(b)));
                    }
                }
                Err(e) => {
                    let required_for_shadow = match bake_frame.sun.shadow_bounds {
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
        let shadow_aabb = match bake_frame.sun.shadow_bounds {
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
        let sun_shadow =
            build_sun_shadow_projection(&bake_frame.sun, shadow_aabb, self.cfg.shadow_size)?;
        let point_shadow_plan = point_shadow::PointShadowPlan::prepare(
            &bake_frame,
            sun_shadow.light_vp,
            limits.max_texture_dimension_2d,
        )?;

        let storage_bytes = instances.len().max(1) * size_of::<InstanceGpu>();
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
        let skin_plan = skin::SkinUploadPlan::build(&self.device, &bake_frame, instances)?;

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
                    && bake_frame.lightmap_uvs.contains_key(name.as_str())
                {
                    referenced_lightmap_custom.insert(name.as_str());
                }
            }
        }
        let custom_stage = self.custom_mesh_cache.stage(
            &self.device,
            &prepared,
            &referenced_custom,
            &referenced_skinned_custom,
            &referenced_lightmap_custom,
        )?;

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
            let translucent = texture::translucent(&bake_frame, &inst.material);
            let alpha_masked = inst.material.alpha_cutoff.is_some();
            let mat_key = texture::material_key(&inst.material);
            let surface_shader = inst
                .material
                .surface_shader
                .and_then(|key| bake_frame.surface_shaders.get(&key))
                .map(crate::surface_shader::SurfaceShaderData::content_hash);
            instance_gpu.push(build_instance_gpu(
                &bake_frame,
                inst,
                surface_shader,
                translucent,
            ));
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
                refractive: inst.material.transmission.is_active(),
            });
        }
        if instance_gpu.is_empty() {
            instance_gpu.push(InstanceGpu::zeroed());
        }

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
            &bake_frame,
            instances,
            use_hdr,
            false,
            false,
            1,
        )?;

        // All fallible preparation passed; commit transparent GPU caches and run the 6-face bake.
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
        let mut need_shadow_bg_rebuild =
            self.ensure_shadow_atlas([self.cfg.shadow_size, self.cfg.shadow_size]);
        if use_hdr && self.hdr.is_none() {
            self.hdr = Some(post_fx::HdrState::new(
                &self.device,
                &self.queue,
                &self.scene_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.textures.layout,
                &self.shadow_view,
                &self.shadow_sampler,
                self.target_format,
                self.hdr_caps,
                self.cfg.width,
                self.cfg.height,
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
                let _ = skin_state.ensure_hdr_pipelines(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                );
            }
            Some(plan.upload(&self.device, &self.queue, &skin_state.bgl, &bake_frame))
        } else {
            None
        };
        self.textures.prepare(
            &self.device,
            &self.queue,
            &bake_frame,
            instances,
            MAX_TEXTURE_CACHE_BYTES,
        );
        let sun_filter_tex_key = resolve_sun_light_filter(&bake_frame.sun)
            .ok()
            .flatten()
            .map(|(k, _)| k);
        if self.textures.view_and_id(sun_filter_tex_key).1 != self.bound_sun_filter_upload_id {
            need_shadow_bg_rebuild = true;
        }
        let surface_field_tex_key = resolve_surface_field(&bake_frame).map(|(k, _)| k);
        if self.textures.view_and_id_or_black(surface_field_tex_key).1
            != self.bound_surface_field_upload_id
        {
            need_shadow_bg_rebuild = true;
        }
        self.custom_mesh_cache.commit(custom_stage);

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
        }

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
                bytemuck::cast_slice(&point_shadow::ZERO_HEADER_WORDS),
            );
            self.point_shadow_active_last_frame = false;
        }

        if area_light::active_area_light_count(&bake_frame.area_lights) > 0 {
            let area_uniforms = area_light::build_area_light_uniforms(&bake_frame.area_lights);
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
        if need_shadow_bg_rebuild {
            self.rebuild_shadow_bind_groups(sun_filter_tex_key, surface_field_tex_key);
        }

        // Allocate temporary square face targets + readback buffer (dropped before return).
        let face_size = spec.face_size;
        let face_cfg = RenderConfig {
            width: face_size,
            height: face_size,
            ..self.cfg
        };
        let face_format = if use_hdr {
            wgpu::TextureFormat::Rgba16Float
        } else {
            self.target_format
        };
        let face_color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-probe-bake-color"),
            size: wgpu::Extent3d {
                width: face_size,
                height: face_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: face_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let face_color_view = face_color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let face_depth_view = make_depth(&self.device, face_cfg);

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-probe-bake-readback"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut visible_mask = Vec::with_capacity(instances.len());
        let mut face_pixels: Vec<Vec<[f32; 3]>> = Vec::with_capacity(6);
        let mut no_timing = None;

        for (face_idx, camera) in cameras.iter().enumerate() {
            let mut uniforms = build_frame_uniforms(
                &bake_frame,
                camera,
                face_cfg,
                sun_shadow,
                None,
                false,
                self.shadow_atlas_dims,
            );
            uniforms.ground_color[3] = if use_hdr {
                0.0
            } else {
                f32::from(self.target_format.has_srgb_suffix())
            };
            let main_vp = Mat4::from_cols_array_2d(&uniforms.view_proj);
            let view_frustum = frustum::Frustum::from_view_proj(main_vp);
            let _ = cull_view_instances(view_frustum, &draw_items, &world_aabbs, &mut visible_mask);
            self.queue
                .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("scrim-probe-bake-encoder"),
                });
            if face_idx == 0 {
                let _ = self.encode_sun_shadow_pass(
                    &mut encoder,
                    &mut no_timing,
                    0,
                    bake_frame.sun.casts_shadow,
                    false,
                    false,
                    self.cfg.shadow_size,
                    &draw_items,
                    &pending,
                    skin_upload.as_ref(),
                );
                let _ = self.encode_point_shadow_passes(
                    &mut encoder,
                    &mut no_timing,
                    0,
                    &point_shadow_plan,
                    &draw_items,
                    &world_aabbs,
                    &pending,
                    skin_upload.as_ref(),
                );
            }

            {
                let (sky_pipe, opaque_pipe, translucent_pipe) = if use_hdr {
                    let hdr = self.hdr.as_ref().expect("HDR state initialized above");
                    (
                        &hdr.hdr_sky_pipeline,
                        &hdr.hdr_opaque_pipeline,
                        &hdr.hdr_translucent_pipeline,
                    )
                } else {
                    (
                        &self.sky_pipeline,
                        &self.opaque_pipeline,
                        &self.translucent_pipeline,
                    )
                };
                let (skin_opaque, skin_translucent) = match (self.skin.as_ref(), use_hdr) {
                    (Some(s), true) => (
                        s.hdr_opaque_pipeline.as_ref(),
                        s.hdr_translucent_pipeline.as_ref(),
                    ),
                    (Some(s), false) => (Some(&s.opaque_pipeline), Some(&s.translucent_pipeline)),
                    (None, _) => (None, None),
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: self.label_passes.then_some("scrim-probe-bake-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &face_color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &face_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(sky_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.draw(0..3, 0..1);

                let target_fmt = if use_hdr {
                    surface_shader::SurfaceShaderTarget::Hdr
                } else {
                    surface_shader::SurfaceShaderTarget::Sdr
                };
                let face_fwd = Vec3::new(
                    uniforms.cam_fwd[0],
                    uniforms.cam_fwd[1],
                    uniforms.cam_fwd[2],
                );
                let _ = self.encode_scene_draws(
                    &mut pass,
                    opaque_pipe,
                    translucent_pipe,
                    skin_opaque,
                    skin_translucent,
                    &ephemeral_surface_pipelines,
                    target_fmt,
                    surface_shader::SurfaceShaderBlend::Translucent,
                    false,
                    1,
                    &self.shadow_bind_group,
                    &draw_items,
                    &pending,
                    skin_upload.as_ref(),
                    instances,
                    &world_aabbs,
                    camera.eye,
                    face_fwd,
                    &visible_mask,
                );
            }

            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &face_color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bytes_per_row),
                        rows_per_image: Some(face_size),
                    },
                },
                wgpu::Extent3d {
                    width: face_size,
                    height: face_size,
                    depth_or_array_layers: 1,
                },
            );
            self.submit_encoder(encoder)?;

            struct UnmapGuard<'a>(&'a wgpu::Buffer);
            impl Drop for UnmapGuard<'_> {
                fn drop(&mut self) {
                    self.0.unmap();
                }
            }

            let slice = readback_buf.slice(..);
            let (tx, rx) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _unmap_guard = UnmapGuard(&readback_buf);

            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| {
                    render_err(format!(
                        "wgpu device poll failed during reflection probe bake face {face_idx}: {e}"
                    ))
                })?;
            rx.recv()
                .map_err(|_| {
                    render_err(format!(
                        "reflection probe bake face {face_idx} readback channel closed"
                    ))
                })?
                .map_err(|e| {
                    render_err(format!(
                        "reflection probe bake face {face_idx} map_async failed: {e}"
                    ))
                })?;

            let mapped = slice.get_mapped_range().map_err(|e| {
                render_err(format!(
                    "reflection probe bake face {face_idx} get_mapped_range failed: {e}"
                ))
            })?;
            let padded = padded_bytes_per_row as usize;
            let unpadded = unpadded_bytes_per_row as usize;
            let mut linear = Vec::with_capacity((face_size as usize) * (face_size as usize));
            if use_hdr {
                for row in 0..face_size as usize {
                    let row_bytes = &mapped[row * padded..row * padded + unpadded];
                    for px in row_bytes.as_chunks::<8>().0 {
                        let r = f16_bits_to_f32(u16::from_le_bytes([px[0], px[1]]));
                        let g = f16_bits_to_f32(u16::from_le_bytes([px[2], px[3]]));
                        let b = f16_bits_to_f32(u16::from_le_bytes([px[4], px[5]]));
                        linear.push([r, g, b]);
                    }
                }
            } else {
                let is_bgra =
                    self.target_format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm;
                for row in 0..face_size as usize {
                    let row_bytes = &mapped[row * padded..row * padded + unpadded];
                    for px in row_bytes.as_chunks::<4>().0 {
                        let (r8, g8, b8) = if is_bgra {
                            (px[2], px[1], px[0])
                        } else {
                            (px[0], px[1], px[2])
                        };
                        linear.push([
                            srgb_to_linear_channel(f32::from(r8) / 255.0),
                            srgb_to_linear_channel(f32::from(g8) / 255.0),
                            srgb_to_linear_channel(f32::from(b8) / 255.0),
                        ]);
                    }
                }
            }
            drop(mapped);
            drop(_unmap_guard);
            face_pixels.push(linear);
        }

        let face_refs: [&[[f32; 3]]; 6] = [
            &face_pixels[0],
            &face_pixels[1],
            &face_pixels[2],
            &face_pixels[3],
            &face_pixels[4],
            &face_pixels[5],
        ];
        ReflectionProbeData::from_cube_faces_linear(
            face_size,
            &face_refs,
            spec.probe_size,
            spec.mip_levels,
        )
    }
}
