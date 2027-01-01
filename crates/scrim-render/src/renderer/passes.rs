//! Per-frame resource staging, pass recording (directional shadows, point-light
//! cube shadows, planar reflections, main sky/opaque/translucent PBR, post-FX,
//! occluded highlight), queue submission, and offscreen pixel readback for [`Renderer`].

use super::pipelines::create_frame_bind_group;
use super::warm::{PassSetupRecorder, plan_sun_shadow_for_views};
use super::{
    CpuTimingBreakdown, DrawItem, FrameRenderStats, FrameTimingReport, FrameUniformsGpu, GpuMesh,
    InstanceGpu, LIGHT_VIEW_PROJ_OFFSET, MAX_CACHED_PRIMITIVES, MAX_TEXTURE_CACHE_BYTES,
    RenderConfig, Renderer, RunEmitter, ShadowDrawRange, SurfacePipelineResolver,
    SurfaceShaderWarmStats, ViewRenderStats, ViewShadowDiagnostics, area_light,
    build_frame_uniforms, build_instance_gpu, collect_shadow_runs, cull_shadow_runs_into,
    cull_view_instances, diff_instance_span, filter_shadow_runs_for_light, frustum,
    planar_reflection, point_shadow, primitive_cache_key, reflection_probe,
    resolve_sun_light_filter, resolve_surface_field, same_shadow_run, skin, surface_shader,
    texture, timing, upload_mesh,
};
use crate::image::RenderedImage;
use crate::ir::{
    Camera, Frame, Instance, OccludedHighlightConfig, PlanarReflectionConfig, PreparedFrame,
    Primitive, render_err,
};
use crate::mesh::{Aabb, generate_primitive};
use bytemuck::Zeroable;
use scrim_core::Error;
use scrim_core::glam::{Mat4, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc;

type EphemeralSurfacePipelines = BTreeMap<surface_shader::SurfacePipelineKey, wgpu::RenderPipeline>;

impl Renderer {
    #[inline]
    pub(super) fn lookup_mesh<'a>(
        &'a self,
        item: &DrawItem,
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

    pub(super) fn validate_pipeline_mode(&self, frame: &Frame) -> Result<(bool, bool), Error> {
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
        Ok((transparent_bg, use_hdr))
    }

    pub(super) fn warm_surface_shaders_inner(
        &mut self,
        frame: &Frame,
    ) -> Result<SurfaceShaderWarmStats, Error> {
        let (transparent_bg, use_hdr) = self.validate_pipeline_mode(frame)?;
        let has_refl_receiver = frame
            .instances
            .iter()
            .any(|inst| inst.material.reflection_strength > 0.0);
        let refl_active =
            frame.planar_reflection.is_some() && self.hdr_caps.supported && has_refl_receiver;
        let main_sample_count =
            if frame.post_fx.msaa_samples == 4 && self.msaa_4x_supported(use_hdr) {
                4
            } else {
                1
            };
        let needs_skinned = frame
            .instances
            .iter()
            .any(|inst| inst.material.surface_shader.is_some() && inst.skin_palette.is_some());
        let staged_skin_bgl = if needs_skinned && self.skin_bgl.is_none() {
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
            &frame.instances,
            use_hdr,
            transparent_bg,
            refl_active,
            main_sample_count,
        )?;
        let referenced_modules = surface_stage.referenced_modules();
        let referenced_pipelines = surface_stage.referenced_pipelines();
        let compiled_modules = surface_stage.compiled_modules();
        let compiled_pipelines = surface_stage.compiled_pipelines();
        if let Some(bgl) = staged_skin_bgl {
            self.skin_bgl = Some(bgl);
        }
        let overflow_pipelines = self.surface_shaders.commit(surface_stage).len();
        let (cached_modules, cached_pipelines) = self.surface_shaders.cached_counts();
        Ok(SurfaceShaderWarmStats {
            referenced_modules,
            referenced_pipelines,
            compiled_modules,
            compiled_pipelines,
            overflow_pipelines,
            cached_modules,
            cached_pipelines,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_views(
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
        let (transparent_bg, use_hdr) = self.validate_pipeline_mode(frame)?;
        texture::device_sizes(frame, self.device.limits().max_texture_dimension_2d)?;
        if let Some(probe_cfg) = frame
            .reflection_probe
            .as_ref()
            .filter(|p| p.intensity > 0.0)
        {
            let max_tex = self.device.limits().max_texture_dimension_2d;
            if probe_cfg.data.base_size() > max_tex {
                return Err(render_err(format!(
                    "reflection_probe base_size={} exceeds device limit max_texture_dimension_2d={max_tex}",
                    probe_cfg.data.base_size()
                )));
            }
        }

        let bounds_sw = timing_on.then(scrim_core::time::StopWatch::start);
        let limits = self.device.limits();
        let sun_plan = plan_sun_shadow_for_views(
            prepared,
            instances,
            cameras,
            cfg,
            limits.max_texture_dimension_2d,
        )?;
        let world_aabbs = sun_plan.world_aabbs;
        let sun_shadow = sun_plan.sun_shadow;
        let near_cascades = sun_plan.near_cascades;
        let two_split_active = sun_plan.two_split_active;
        let split_size = sun_plan.split_size;
        let desired_shadow_dims = sun_plan.desired_shadow_dims;
        let light_vp = sun_shadow.light_vp;
        let storage_bytes = instances.len().max(1) * size_of::<InstanceGpu>();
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
            instance_gpu.push(build_instance_gpu(frame, inst, surface_shader, translucent));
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
            // Keep storage buffer non-zero so bind group validation always succeeds on empty scenes.
            instance_gpu.push(InstanceGpu::zeroed());
        }

        debug_assert_eq!(instance_gpu.len() * size_of::<InstanceGpu>(), storage_bytes);

        let has_refl_receiver = draw_items.iter().any(|d| d.reflective_receiver);
        let refl_enabled = frame
            .planar_reflection
            .filter(|_| self.hdr_caps.supported && has_refl_receiver);
        let has_refractive_instance = draw_items.iter().any(|d| d.refractive);
        let refraction_enabled =
            use_hdr && self.hdr_caps.refraction_supported() && has_refractive_instance;
        let msaa_active = frame.post_fx.msaa_samples == 4 && self.msaa_4x_supported(use_hdr);
        let main_sample_count = if msaa_active { 4 } else { 1 };
        let staged_skin_bgl = if skin_plan.is_some() && self.skin_bgl.is_none() {
            Some(skin::create_skin_bgl(&self.device))
        } else {
            None
        };
        let skin_bgl_ref = self.skin_bgl.as_ref().or(staged_skin_bgl.as_ref());
        let ss_sw = timing_on.then(scrim_core::time::StopWatch::start);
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
            main_sample_count,
        )?;

        // All fallible preparation passed. Commit staged shader/mesh/primitive resources
        // and promote staged misses. Under pressure retain this frame's hits and draw
        // excess primitives or surface pipelines from the temporary frame-local maps.
        if let Some(bgl) = staged_skin_bgl {
            self.skin_bgl = Some(bgl);
        }
        let surface_shader_module_misses = surface_stage.compiled_modules();
        let surface_shader_pipeline_misses = surface_stage.compiled_pipelines();
        if (surface_shader_module_misses > 0 || surface_shader_pipeline_misses > 0)
            && let Some(sw) = ss_sw
        {
            cpu_timing.surface_shader_compile_ms += sw.elapsed_ms();
        }
        let surface_shader_misses =
            surface_stage.miss_report(self.surface_shaders.max_miss_diagnostics());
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
        let mut setup_rec = PassSetupRecorder::new(timing_on);
        let mut need_builtin_bg_rebuild =
            self.ensure_sun_shadow_pass(desired_shadow_dims, two_split_active, &mut setup_rec);
        let mut need_resource_bg_rebuild = false;
        if use_hdr {
            if self.ensure_hdr_pass(
                cfg,
                &frame.post_fx,
                refl_enabled.is_some(),
                !msaa_active,
                &mut setup_rec,
            ) {
                need_builtin_bg_rebuild = true;
            }
        } else {
            self.ensure_sdr_depth_pass(cfg, cue.is_some(), &mut setup_rec);
        }
        let has_static_translucent = draw_items
            .iter()
            .any(|d| d.translucent && d.skin_palette.is_none());
        let has_skinned_translucent = draw_items
            .iter()
            .any(|d| d.translucent && d.skin_palette.is_some());
        self.ensure_msaa_pass(
            cfg,
            use_hdr,
            transparent_bg,
            has_static_translucent,
            msaa_active,
            &mut setup_rec,
        );
        if transparent_bg && has_static_translucent && !msaa_active {
            self.ensure_transparent_translucent_pass(&mut setup_rec);
        }
        let skin_upload = if let Some(plan) = skin_plan {
            self.ensure_skin_pass(
                use_hdr,
                transparent_bg,
                has_skinned_translucent,
                refl_enabled.is_some(),
                msaa_active,
                &mut setup_rec,
            );
            let skin_state = self.skin.as_ref().expect("skin state initialized");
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
        let sun_filter_tex_key = resolve_sun_light_filter(&frame.sun)
            .ok()
            .flatten()
            .map(|(k, _)| k);
        if self.textures.view_and_id(sun_filter_tex_key).1 != self.bound_sun_filter_upload_id {
            need_resource_bg_rebuild = true;
        }
        let surface_field_tex_key = resolve_surface_field(frame).map(|(k, _)| k);
        if self.textures.view_and_id_or_black(surface_field_tex_key).1
            != self.bound_surface_field_upload_id
        {
            need_resource_bg_rebuild = true;
        }
        if cue.is_some() {
            let skinned = selected
                .iter()
                .any(|(i, _)| draw_items[*i].skin_palette.is_some());
            self.ensure_highlight_pass(cfg, skinned, msaa_active, &mut setup_rec);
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

        if point_shadow_plan.active_count > 0 {
            if self.ensure_point_shadow_pass(point_shadow_plan.face_size, &mut setup_rec) {
                need_builtin_bg_rebuild = true;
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

        if let Some(probe_cfg) = frame
            .reflection_probe
            .as_ref()
            .filter(|p| p.intensity > 0.0)
        {
            let matches = self
                .reflection_probe_cache
                .as_ref()
                .is_some_and(|c| c.matches(&probe_cfg.data));
            if !matches {
                self.reflection_probe_cache =
                    Some(reflection_probe::ReflectionProbeGpuCache::upload(
                        &self.device,
                        &self.queue,
                        &probe_cfg.data,
                    ));
                need_resource_bg_rebuild = true;
            }
        }

        if let Some(refl_cfg) = refl_enabled
            && self.ensure_planar_reflection_pass(
                cfg,
                refl_cfg,
                sun_filter_tex_key,
                surface_field_tex_key,
                &mut setup_rec,
            )
        {
            need_builtin_bg_rebuild = true;
        }
        if refraction_enabled
            && (self.refraction_shadow_bind_group.is_none()
                || self.hdr.as_ref().is_none_or(|hdr| {
                    hdr.refraction_color_view.is_none() || hdr.refraction_depth_view.is_none()
                }))
        {
            let any_view_sees_refractive = cameras.iter().any(|camera| {
                let frustum =
                    frustum::Frustum::from_view_proj(camera.view_projection(cfg.width, cfg.height));
                draw_items.iter().zip(&world_aabbs).any(|(item, &aabb)| {
                    item.refractive
                        && match (frustum, aabb) {
                            (Some(f), Some(b)) => f.intersects_aabb(b),
                            _ => true,
                        }
                })
            });
            if any_view_sees_refractive
                && self.ensure_refraction_pass(
                    sun_filter_tex_key,
                    surface_field_tex_key,
                    false,
                    &mut setup_rec,
                )
            {
                need_builtin_bg_rebuild = true;
            }
        }
        if need_builtin_bg_rebuild || need_resource_bg_rebuild {
            self.rebuild_shadow_bind_groups_with_setup(
                sun_filter_tex_key,
                surface_field_tex_key,
                need_builtin_bg_rebuild,
                &mut setup_rec,
            );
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
        let prev_latest_gpu = timing_on
            .then(|| self.timing.latest_gpu_report.clone())
            .flatten();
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
            surface_shader_module_misses,
            surface_shader_pipeline_misses,
            per_view: Vec::with_capacity(cameras.len()),
            ..FrameRenderStats::default()
        };
        let mut shadow_diagnostics = Vec::with_capacity(cameras.len());
        let mut images = Vec::new();
        let mut submission: Option<wgpu::SubmissionIndex> = None;
        let mut visible_mask = Vec::with_capacity(instances.len());
        let mut refl_visible_mask = Vec::with_capacity(instances.len());
        for (view, camera) in cameras.iter().enumerate() {
            #[cfg(test)]
            {
                self.passes.views += 1;
            }
            let near_cascade = near_cascades[view];
            let view_upload_sw = timing_on.then(scrim_core::time::StopWatch::start);
            let mut uniforms = build_frame_uniforms(
                frame,
                camera,
                cfg,
                sun_shadow,
                near_cascade,
                two_split_active,
                self.shadow_atlas_dims,
            );
            uniforms.ground_color[3] = f32::from(self.target_format.has_srgb_suffix());
            let main_view_proj = Mat4::from_cols_array_2d(&uniforms.view_proj);
            if let Some(sw) = view_upload_sw {
                cpu_timing.upload_prep_ms += sw.elapsed_ms();
            }

            let cull_sw = timing_on.then(scrim_core::time::StopWatch::start);
            let frustum = frustum::Frustum::from_view_proj(main_view_proj);
            let (view_visible, view_has_refl_receiver, view_has_refractive) =
                cull_view_instances(frustum, &draw_items, &world_aabbs, &mut visible_mask);
            let view_culled = instances.len() - view_visible;
            if let Some(sw) = cull_sw {
                cpu_timing.bounds_and_cull_ms += sw.elapsed_ms();
            }

            let view_upload_sw = timing_on.then(scrim_core::time::StopWatch::start);
            let refraction_active_for_view = if refraction_enabled && view_has_refractive {
                let _ = self.ensure_refraction_pass(
                    sun_filter_tex_key,
                    surface_field_tex_key,
                    true,
                    &mut setup_rec,
                );
                self.refraction_shadow_bind_group.is_some()
            } else {
                false
            };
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
            // Enable Pass 1b screen-space refraction in main uniforms AFTER building the mirrored
            // camera plan (so Pass 0r always sees `refraction_params.x == 0.0`) and BEFORE staging
            // `[plan.uniforms, uniforms]` so the post-Pass-0r uniform restore preserves `x == 1.0`.
            uniforms.refraction_params[0] = f32::from(refraction_active_for_view);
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
            if let (Some(plan), Some(staging)) =
                (near_cascade, self.sun_cascade_vp_staging_buf.as_ref())
            {
                let staged_vps = [
                    plan.projection.light_vp.to_cols_array_2d(),
                    sun_shadow.light_vp.to_cols_array_2d(),
                ];
                self.queue
                    .write_buffer(staging, 0, bytemuck::cast_slice(&staged_vps));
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
            let mut reflection_prime_draws = 0;

            // Pass 0a: Directional sun shadow map (view 0 always populates Split 1; under 2-split
            // CSM, secondary views only re-render when they have an active camera-fitted Split 0,
            // otherwise reusing Split 1 already populated in the right atlas half).
            if view == 0 || (two_split_active && near_cascade.is_some()) {
                let (sun_draws, sun_passes) = self.encode_sun_shadow_pass(
                    &mut encoder,
                    &mut gpu_rec,
                    view,
                    frame.sun.casts_shadow,
                    two_split_active,
                    near_cascade.is_some(),
                    split_size,
                    &draw_items,
                    &pending,
                    skin_upload.as_ref(),
                );
                view_shadow_draws += sun_draws;
                frame_stats.shadow_passes += sun_passes;
                #[cfg(test)]
                {
                    self.passes.shadows += sun_passes;
                }
            }
            // Pass 0b: Point-light 6-face cube atlas (camera-independent, view 0 only).
            if view == 0 {
                let (pt_draws, pt_passes) = self.encode_point_shadow_passes(
                    &mut encoder,
                    &mut gpu_rec,
                    view,
                    &point_shadow_plan,
                    &draw_items,
                    &world_aabbs,
                    &pending,
                    skin_upload.as_ref(),
                );
                view_shadow_draws += pt_draws;
                frame_stats.point_shadow_passes += pt_passes;
            }

            // Pass 0r: Per-camera horizontal planar reflection into lazy Rgba16Float target
            if let (Some(refl_cfg), Some(plan)) = (refl_enabled, refl_plan.as_ref()) {
                let (refl_draws, primed, refl_passes) = self.encode_planar_reflection_pass(
                    &mut encoder,
                    &mut gpu_rec,
                    view,
                    use_hdr,
                    refl_cfg,
                    plan,
                    &draw_items,
                    &world_aabbs,
                    &mut refl_visible_mask,
                    &pending,
                    skin_upload.as_ref(),
                    &ephemeral_surface_pipelines,
                    instances,
                );
                view_refl_draws += refl_draws + primed;
                reflection_prime_draws = primed;
                frame_stats.reflection_passes += refl_passes;
            }

            let final_color_view = target.unwrap_or(&self.color_view);
            let hdr_state = if use_hdr { self.hdr.as_ref() } else { None };
            let main_depth_view = hdr_state.map_or(&self.depth_view, |hdr| &hdr.scene_depth_view);

            // Pass 1: Sky backdrop -> Opaque PBR -> Back-to-front Translucent PBR
            // (split into Pass 1a opaque -> color+depth snapshot -> Pass 1b refraction when active).
            let camera_fwd = Vec3::new(
                uniforms.cam_fwd[0],
                uniforms.cam_fwd[1],
                uniforms.cam_fwd[2],
            );
            let (
                color_draws,
                view_translucent_draws,
                depth_prime_draws,
                view_refraction_passes,
                view_msaa_resolves,
            ) = self.encode_main_scene_pass(
                &mut encoder,
                &mut gpu_rec,
                view,
                use_hdr,
                msaa_active,
                main_sample_count,
                cue.is_some(),
                transparent_bg,
                has_static_translucent,
                has_skinned_translucent,
                refraction_active_for_view,
                final_color_view,
                &ephemeral_surface_pipelines,
                &draw_items,
                &pending,
                skin_upload.as_ref(),
                instances,
                camera.eye,
                camera_fwd,
                &visible_mask,
                &world_aabbs,
            );
            frame_stats.refraction_passes += view_refraction_passes;
            frame_stats.msaa_depth_resolves += view_msaa_resolves;
            #[cfg(test)]
            {
                self.passes.msaa_depth_resolves += view_msaa_resolves;
            }

            let view_opaque_draws = color_draws + depth_prime_draws;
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

            // Optional occluded highlight silhouette depth + composite
            if let Some(cue) = cue
                && let Some(hl_resolves) = self.encode_highlight_pass(
                    &mut encoder,
                    &mut gpu_rec,
                    view,
                    msaa_active,
                    main_depth_view,
                    final_color_view,
                    camera,
                    cue,
                    &selected,
                    &draw_items,
                    &pending,
                    skin_upload.as_ref(),
                )
            {
                frame_stats.msaa_depth_resolves += hl_resolves;
                #[cfg(test)]
                {
                    self.passes.highlight_passes += 2;
                    self.passes.msaa_depth_resolves += hl_resolves;
                }
            }
            if let Some(rec) = gpu_rec.as_ref() {
                self.timing.encode_resolve(rec, &mut encoder);
            }
            if let Some(sw) = encode_sw {
                cpu_timing.encode_ms += sw.elapsed_ms();
            }

            let view_res: Result<(), Error> = if target.is_some() {
                let submit_sw = timing_on.then(scrim_core::time::StopWatch::start);
                match self.submit_encoder(encoder) {
                    Ok(submitted) => {
                        if let Some(sw) = submit_sw {
                            cpu_timing.submit_ms += sw.elapsed_ms();
                        }
                        if let Some(rec) = gpu_rec {
                            self.timing.finish_submit(rec.into_submitted());
                        }
                        if timing_on {
                            self.timing.poll_harvest(&self.device);
                        }
                        submission = submitted;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                match self
                    .readback_timed(encoder, gpu_rec, timing_on, &mut cpu_timing)
                    .map_err(|e| {
                        render_err(format!("camera index {view} (zero-based): {}", e.message))
                    }) {
                    Ok(img) => {
                        images.push(img);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            };
            if let Err(e) = view_res {
                if timing_on {
                    self.timing
                        .rollback_aborted_frame(next_frame_seq, prev_latest_gpu);
                }
                return Err(e);
            }

            frame_stats.main_draws += view_main_draws;
            frame_stats.opaque_draws += view_opaque_draws;
            frame_stats.translucent_draws += view_translucent_draws;
            frame_stats.shadow_draws += view_shadow_draws;
            frame_stats.reflection_draws += view_refl_draws;
            frame_stats.depth_prime_draws += depth_prime_draws;
            frame_stats.reflection_prime_draws += reflection_prime_draws;
            frame_stats.per_view.push(ViewRenderStats {
                instance_count: instances.len(),
                visible_instances: view_visible,
                culled_instances: view_culled,
                main_draws: view_main_draws,
                opaque_draws: view_opaque_draws,
                translucent_draws: view_translucent_draws,
                shadow_draws: view_shadow_draws,
                reflection_draws: view_refl_draws,
                depth_prime_draws,
                reflection_prime_draws,
            });
            shadow_diagnostics.push(ViewShadowDiagnostics {
                active_cascades: if !frame.sun.casts_shadow {
                    0
                } else if near_cascade.is_some() {
                    2
                } else {
                    1
                },
                atlas_size: self.shadow_atlas_dims,
                near_split_end_m: near_cascade.map(|p| p.near_split_end_m),
                blend_start_m: near_cascade.map(|p| p.blend_start_m),
                near_split: near_cascade.map(|p| p.projection.diagnostics()),
                far_split: frame.sun.casts_shadow.then(|| sun_shadow.diagnostics()),
            });
        }
        let (pass_setup_counts, pass_setup_timings) = setup_rec.finish();
        frame_stats.pass_setup = pass_setup_counts;
        self.last_stats = Some(frame_stats);
        self.last_shadow_diagnostics = shadow_diagnostics;
        self.last_surface_shader_misses = Some(surface_shader_misses);
        if let Some(sw) = outer_sw {
            cpu_timing.pass_setup_ms = pass_setup_timings.total_ms;
            cpu_timing.pass_setup_breakdown = pass_setup_timings;
            let setup_and_compile = cpu_timing.pass_setup_ms + cpu_timing.surface_shader_compile_ms;
            if setup_and_compile > cpu_timing.upload_prep_ms {
                cpu_timing.upload_prep_ms = setup_and_compile;
            }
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_sun_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu_rec: &mut Option<timing::ActiveSubmitTiming>,
        view: usize,
        casts_shadow: bool,
        two_split_active: bool,
        near_active: bool,
        split_size: u32,
        draw_items: &[DrawItem],
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
    ) -> (usize, usize) {
        if two_split_active {
            let mut draws = 0usize;
            let mut passes = 0usize;
            let mat_bytes = size_of::<[[f32; 4]; 4]>() as u64;
            let mut cleared = false;
            if near_active && let Some(staging) = self.sun_cascade_vp_staging_buf.as_ref() {
                encoder.copy_buffer_to_buffer(
                    staging,
                    0,
                    &self.uniform_buf,
                    LIGHT_VIEW_PROJ_OFFSET,
                    mat_bytes,
                );
                let timestamp_writes = gpu_rec
                    .as_mut()
                    .and_then(|t| t.next_pass_writes("sun_shadow_near", view));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: self.label_passes.then_some("scrim-shadow-near-pass"),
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
                pass.set_viewport(0.0, 0.0, split_size as f32, split_size as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, split_size, split_size);
                draws += self.encode_shadow_draws(&mut pass, draw_items, pending, skin_upload);
                drop(pass);
                cleared = true;
                passes += 1;
                // Restore Split 1 `light_view_proj` for Split 1, Pass 0b, Pass 0r, Pass 1, and Pass 3.
                encoder.copy_buffer_to_buffer(
                    staging,
                    mat_bytes,
                    &self.uniform_buf,
                    LIGHT_VIEW_PROJ_OFFSET,
                    mat_bytes,
                );
            }
            let timestamp_writes = gpu_rec
                .as_mut()
                .and_then(|t| t.next_pass_writes("sun_shadow_far", view));
            let load = if cleared {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(1.0)
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: self.label_passes.then_some("scrim-shadow-far-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(
                split_size as f32,
                0.0,
                split_size as f32,
                split_size as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(split_size, 0, split_size, split_size);
            draws += self.encode_shadow_draws(&mut pass, draw_items, pending, skin_upload);
            passes += 1;
            return (draws, passes);
        }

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
        let draws = if casts_shadow {
            self.encode_shadow_draws(&mut pass, draw_items, pending, skin_upload)
        } else {
            0
        };
        (draws, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_point_shadow_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu_rec: &mut Option<timing::ActiveSubmitTiming>,
        view: usize,
        point_shadow_plan: &point_shadow::PointShadowPlan,
        draw_items: &[DrawItem],
        world_aabbs: &[Option<Aabb>],
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
    ) -> (usize, usize) {
        if point_shadow_plan.active_count == 0 {
            return (0, 0);
        }
        let Some(atlas) = self.point_shadow_atlas.as_ref() else {
            return (0, 0);
        };
        let mut draws = 0usize;
        let mut passes = 0usize;
        let (solid_runs, masked_runs) = collect_shadow_runs(draw_items, world_aabbs);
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
                        draw_items,
                        world_aabbs,
                        light.position,
                        light.range,
                        atlas.face_size,
                        light.face_frustums[face],
                        &mut solid_ranges,
                    );
                    cull_shadow_runs_into(
                        &masked_runs,
                        &light_masked_runs,
                        draw_items,
                        world_aabbs,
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
                    let (tx, ty, tw, th) = point_shadow::tile_rect(slot, face, atlas.face_size);
                    let timestamp_writes = gpu_rec.as_mut().and_then(|t| {
                        t.next_pass_writes(format!("point_shadow_s{slot}_f{face}"), view)
                    });
                    let load = if !atlas_cleared {
                        atlas_cleared = true;
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    };
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: self.label_passes.then_some("scrim-point-shadow-pass"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &atlas.view,
                            depth_ops: Some(wgpu::Operations {
                                load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_viewport(tx as f32, ty as f32, tw as f32, th as f32, 0.0, 1.0);
                    pass.set_scissor_rect(tx, ty, tw, th);
                    draws += self.encode_shadow_ranges(
                        &mut pass,
                        draw_items,
                        &solid_ranges,
                        &masked_ranges,
                        pending,
                        skin_upload,
                    );
                    passes += 1;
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
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &atlas.view,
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
            passes += 1;
        }
        (draws, passes)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_planar_reflection_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu_rec: &mut Option<timing::ActiveSubmitTiming>,
        view: usize,
        use_hdr: bool,
        refl_cfg: PlanarReflectionConfig,
        plan: &planar_reflection::MirroredCameraPlan,
        draw_items: &[DrawItem],
        world_aabbs: &[Option<Aabb>],
        refl_visible_mask: &mut Vec<bool>,
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
        ephemeral_surface_pipelines: &EphemeralSurfacePipelines,
        instances: &[Instance],
    ) -> (usize, usize, usize) {
        let Some(refl) = self.planar_reflection.as_ref() else {
            return (0, 0, 0);
        };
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
        for (item, &aabb) in draw_items.iter().zip(world_aabbs) {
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
        let primed;
        let refl_draws = {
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

            primed = if use_hdr {
                self.prime_depth(
                    &mut pass,
                    draw_items,
                    refl_visible_mask,
                    pending,
                    world_aabbs,
                    Some(super::depth_priming::Mirror {
                        plane_y: refl_cfg.plane_y,
                        side: plan.clip_side,
                        bias: refl_cfg.clip_bias,
                    }),
                )
            } else {
                0
            };
            let refl_fwd = Vec3::new(
                plan.uniforms.cam_fwd[0],
                plan.uniforms.cam_fwd[1],
                plan.uniforms.cam_fwd[2],
            );
            let (ro, rt) = self.encode_scene_draws(
                &mut pass,
                &refl.opaque_pipeline,
                &refl.translucent_pipeline,
                refl_skin_opaque,
                refl_skin_translucent,
                ephemeral_surface_pipelines,
                surface_shader::SurfaceShaderTarget::Hdr,
                surface_shader::SurfaceShaderBlend::Translucent,
                true,
                1,
                &refl.reflection_pass_shadow_bg,
                draw_items,
                pending,
                skin_upload,
                instances,
                world_aabbs,
                plan.eye,
                refl_fwd,
                refl_visible_mask,
            );
            ro + rt
        };
        refl.encode_filter_mips(encoder, gpu_rec, view, self.label_passes);
        // Restore main camera uniforms before Pass 1.
        encoder.copy_buffer_to_buffer(
            &refl.uniform_staging_buf,
            uniform_bytes,
            &self.uniform_buf,
            0,
            uniform_bytes,
        );
        (refl_draws, primed, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_main_scene_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu_rec: &mut Option<timing::ActiveSubmitTiming>,
        view: usize,
        use_hdr: bool,
        msaa_active: bool,
        main_sample_count: u32,
        cue_active: bool,
        transparent_bg: bool,
        has_static_translucent: bool,
        has_skinned_translucent: bool,
        refraction_active_for_view: bool,
        final_color_view: &wgpu::TextureView,
        ephemeral_surface_pipelines: &EphemeralSurfacePipelines,
        draw_items: &[DrawItem],
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
        instances: &[Instance],
        camera_eye: Vec3,
        camera_fwd: Vec3,
        visible_mask: &[bool],
        world_aabbs: &[Option<Aabb>],
    ) -> (usize, usize, usize, usize, usize) {
        let hdr_state = if use_hdr { self.hdr.as_ref() } else { None };
        let msaa_state = if msaa_active {
            self.msaa.as_ref()
        } else {
            None
        };
        let (main_color_view, main_depth_view, sky_pipe, opaque_pipe, translucent_pipe) =
            if let Some(hdr) = hdr_state {
                if msaa_active {
                    let mp = hdr
                        .msaa_pipelines
                        .as_ref()
                        .expect("hdr msaa pipelines initialized");
                    (
                        &hdr.scene_hdr_view,
                        &hdr.scene_depth_view,
                        &mp.sky_pipeline,
                        &mp.opaque_pipeline,
                        &mp.translucent_pipeline,
                    )
                } else {
                    (
                        &hdr.scene_hdr_view,
                        &hdr.scene_depth_view,
                        &hdr.hdr_sky_pipeline,
                        &hdr.hdr_opaque_pipeline,
                        &hdr.hdr_translucent_pipeline,
                    )
                }
            } else if msaa_active {
                let mp = self
                    .msaa_sdr
                    .as_ref()
                    .expect("sdr msaa pipelines initialized");
                debug_assert!(
                    !transparent_bg
                        || !has_static_translucent
                        || mp.transparent_translucent_pipeline.is_some()
                );
                let translucent = if transparent_bg {
                    mp.transparent_translucent_pipeline
                        .as_ref()
                        .unwrap_or(&mp.translucent_pipeline)
                } else {
                    &mp.translucent_pipeline
                };
                (
                    final_color_view,
                    &self.depth_view,
                    &mp.sky_pipeline,
                    &mp.opaque_pipeline,
                    translucent,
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
        let (skin_opaque_pipe, skin_translucent_pipe) =
            match (self.skin.as_ref(), use_hdr, msaa_active) {
                (Some(s), true, true) => (
                    s.msaa_hdr_opaque_pipeline.as_ref(),
                    s.msaa_hdr_translucent_pipeline.as_ref(),
                ),
                (Some(s), true, false) => (
                    s.hdr_opaque_pipeline.as_ref(),
                    s.hdr_translucent_pipeline.as_ref(),
                ),
                (Some(s), false, true) => {
                    debug_assert!(
                        !transparent_bg
                            || !has_skinned_translucent
                            || s.msaa_transparent_translucent_pipeline.is_some()
                    );
                    let translucent = if transparent_bg {
                        s.msaa_transparent_translucent_pipeline
                            .as_ref()
                            .or(s.msaa_translucent_pipeline.as_ref())
                    } else {
                        s.msaa_translucent_pipeline.as_ref()
                    };
                    (s.msaa_opaque_pipeline.as_ref(), translucent)
                }
                (Some(s), false, false) => {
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
                (None, _, _) => (None, None),
            };
        let clear_color = if transparent_bg {
            wgpu::Color::TRANSPARENT
        } else {
            wgpu::Color::BLACK
        };
        let main_target = if use_hdr {
            surface_shader::SurfaceShaderTarget::Hdr
        } else {
            surface_shader::SurfaceShaderTarget::Sdr
        };
        let main_translucent_blend = if !use_hdr && transparent_bg {
            surface_shader::SurfaceShaderBlend::TransparentTranslucent
        } else {
            surface_shader::SurfaceShaderBlend::Translucent
        };
        let need_depth_resolve = msaa_active && (use_hdr || cue_active);

        if refraction_active_for_view
            && let (Some(hdr), Some(refr_shadow_bg)) =
                (hdr_state, self.refraction_shadow_bind_group.as_ref())
            && let (Some(refr_color_view), Some(refr_depth_view)) = (
                hdr.refraction_color_view.as_ref(),
                hdr.refraction_depth_view.as_ref(),
            )
        {
            let (
                p1a_color_view,
                p1a_resolve_target,
                p1a_depth_view,
                p1b_color_store,
                p1b_depth_store,
            ) = if let Some(msaa) = msaa_state {
                (
                    msaa.color_view(),
                    Some(main_color_view),
                    msaa.depth_view(),
                    wgpu::StoreOp::Discard,
                    wgpu::StoreOp::Discard,
                )
            } else {
                (
                    main_color_view,
                    None,
                    main_depth_view,
                    wgpu::StoreOp::Store,
                    wgpu::StoreOp::Store,
                )
            };

            // Pass 1a: Sky backdrop + Opaque PBR into linear HDR scene color + depth targets.
            // Under 4x MSAA, both attachments use `StoreOp::Store` so Pass 1b can resume them.
            let primed;
            let (opaque_draws, mut translucent_order) = {
                let timestamp_writes = gpu_rec
                    .as_mut()
                    .and_then(|t| t.next_pass_writes("main", view));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: self.label_passes.then_some("scrim-main-opaque-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: p1a_color_view,
                        depth_slice: None,
                        resolve_target: p1a_resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_color),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: p1a_depth_view,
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

                if !transparent_bg {
                    pass.set_pipeline(sky_pipe);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    pass.draw(0..3, 0..1);
                }

                // Skip Pass 1a depth priming under 4x MSAA: the primer is 1x and pixel-center
                // `@builtin(frag_depth)` cannot safely upper-bound sloped per-subsample depths.
                primed = if !msaa_active {
                    self.prime_depth(
                        &mut pass,
                        draw_items,
                        visible_mask,
                        pending,
                        world_aabbs,
                        None,
                    )
                } else {
                    0
                };
                self.encode_opaque_draws(
                    &mut pass,
                    opaque_pipe,
                    skin_opaque_pipe,
                    ephemeral_surface_pipelines,
                    main_target,
                    false,
                    main_sample_count,
                    &self.shadow_bind_group,
                    draw_items,
                    pending,
                    skin_upload,
                    instances,
                    world_aabbs,
                    camera_eye,
                    camera_fwd,
                    visible_mask,
                )
            };

            let mut msaa_depth_resolves = 0usize;
            if let Some(msaa) = msaa_state {
                // Resolve scene depth ONCE after Pass 1a (Pass 1b never writes depth).
                let timestamp_writes = gpu_rec
                    .as_mut()
                    .and_then(|t| t.next_pass_writes("msaa_depth_resolve", view));
                msaa.encode_scene_depth_resolve(
                    encoder,
                    &hdr.scene_depth_view,
                    self.label_passes,
                    timestamp_writes,
                );
                msaa_depth_resolves = 1;
            }

            // Snapshot the completed opaque HDR color & depth targets for read-only sampling in Pass 1b.
            let color_tex = hdr.scene_hdr_view.texture();
            let extent = wgpu::Extent3d {
                width: color_tex.width(),
                height: color_tex.height(),
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                color_tex.as_image_copy(),
                refr_color_view.texture().as_image_copy(),
                extent,
            );
            encoder.copy_texture_to_texture(
                hdr.scene_depth_view.texture().as_image_copy(),
                refr_depth_view.texture().as_image_copy(),
                extent,
            );

            // Pass 1b: Back-to-front Translucent + Refractive PBR with LoadOp::Load and
            // read-only opaque color/depth snapshots bound at @group(1) @binding(9..10).
            let translucent_draws = {
                let timestamp_writes = gpu_rec
                    .as_mut()
                    .and_then(|t| t.next_pass_writes("refraction", view));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: self.label_passes.then_some("scrim-refraction-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: p1a_color_view,
                        depth_slice: None,
                        resolve_target: p1a_resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: p1b_color_store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: p1a_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: p1b_depth_store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                self.encode_translucent_draws(
                    &mut pass,
                    translucent_pipe,
                    skin_translucent_pipe,
                    ephemeral_surface_pipelines,
                    main_target,
                    main_translucent_blend,
                    false,
                    main_sample_count,
                    refr_shadow_bg,
                    draw_items,
                    &mut translucent_order,
                    pending,
                    skin_upload,
                )
            };
            return (
                opaque_draws,
                translucent_draws,
                primed,
                1,
                msaa_depth_resolves,
            );
        }

        let (
            pass_color_view,
            pass_resolve_target,
            pass_color_store,
            pass_depth_view,
            pass_depth_store,
        ) = if let Some(msaa) = msaa_state {
            (
                msaa.color_view(),
                Some(main_color_view),
                wgpu::StoreOp::Discard,
                msaa.depth_view(),
                if need_depth_resolve {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            )
        } else {
            (
                main_color_view,
                None,
                wgpu::StoreOp::Store,
                main_depth_view,
                wgpu::StoreOp::Store,
            )
        };

        let primed;
        let (opaque_draws, translucent_draws) = {
            let timestamp_writes = gpu_rec
                .as_mut()
                .and_then(|t| t.next_pass_writes("main", view));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: self.label_passes.then_some("scrim-main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: pass_color_view,
                    depth_slice: None,
                    resolve_target: pass_resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: pass_color_store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: pass_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: pass_depth_store,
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

            // Skip Pass 1 depth priming under 4x MSAA: the primer is 1x and pixel-center
            // `@builtin(frag_depth)` cannot safely upper-bound sloped per-subsample depths.
            primed = if use_hdr && !msaa_active {
                self.prime_depth(
                    &mut pass,
                    draw_items,
                    visible_mask,
                    pending,
                    world_aabbs,
                    None,
                )
            } else {
                0
            };
            self.encode_scene_draws(
                &mut pass,
                opaque_pipe,
                translucent_pipe,
                skin_opaque_pipe,
                skin_translucent_pipe,
                ephemeral_surface_pipelines,
                main_target,
                main_translucent_blend,
                false,
                main_sample_count,
                &self.shadow_bind_group,
                draw_items,
                pending,
                skin_upload,
                instances,
                world_aabbs,
                camera_eye,
                camera_fwd,
                visible_mask,
            )
        };

        let mut msaa_depth_resolves = 0usize;
        if need_depth_resolve && let Some(msaa) = msaa_state {
            let timestamp_writes = gpu_rec
                .as_mut()
                .and_then(|t| t.next_pass_writes("msaa_depth_resolve", view));
            msaa.encode_scene_depth_resolve(
                encoder,
                main_depth_view,
                self.label_passes,
                timestamp_writes,
            );
            msaa_depth_resolves = 1;
        }
        (
            opaque_draws,
            translucent_draws,
            primed,
            0,
            msaa_depth_resolves,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_highlight_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu_rec: &mut Option<timing::ActiveSubmitTiming>,
        view: usize,
        msaa_active: bool,
        main_depth_view: &wgpu::TextureView,
        final_color_view: &wgpu::TextureView,
        camera: &Camera,
        cue: &OccludedHighlightConfig,
        selected: &[(usize, u32)],
        draw_items: &[DrawItem],
        pending: &BTreeMap<String, GpuMesh>,
        skin_upload: Option<&skin::SkinFrameUpload>,
    ) -> Option<usize> {
        let h = self.highlight.as_ref()?;
        let (depth_view, rigid_pipe, skinned_pipe) = if msaa_active {
            (
                &h.selected_msaa
                    .as_ref()
                    .expect("highlight msaa target initialized")
                    .2,
                h.rigid_msaa
                    .as_ref()
                    .expect("highlight msaa rigid pipeline initialized"),
                h.skinned_msaa.as_ref(),
            )
        } else {
            (&h.selected, &h.rigid, h.skinned.as_ref())
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: self.label_passes.then_some("scrim-highlight-depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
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
            rigid_pipe,
            skinned_pipe,
            None,
            &self.frame_bg,
            Some(&self.shadow_bind_group),
            &self.textures,
            skin_upload,
            Some(2),
            3,
            true,
        );
        for &(idx, end) in selected {
            let d = &draw_items[idx];
            if let Some(mesh) = self.lookup_mesh(d, pending) {
                silhouette.emit(&mut pass, mesh, d.skin_palette, None, d.mat_key, d.idx, end);
            }
        }
        drop(pass);
        let mut msaa_resolves = 0usize;
        if msaa_active {
            let msaa = self.msaa.as_ref().expect("msaa state initialized");
            let resolve_bg = h
                .selected_msaa_resolve_bg
                .as_ref()
                .expect("highlight msaa resolve bind group initialized");
            let resolve_ts = gpu_rec
                .as_mut()
                .and_then(|r| r.next_pass_writes("highlight_depth_resolve", view));
            msaa.encode_depth_resolve_bg(
                encoder,
                resolve_bg,
                &h.selected,
                self.label_passes,
                "scrim-highlight-depth-resolve",
                resolve_ts,
            );
            msaa_resolves = 1;
        }
        let comp_ts = gpu_rec
            .as_mut()
            .and_then(|r| r.next_pass_writes("highlight_composite", view));
        h.composite(
            self,
            encoder,
            main_depth_view,
            final_color_view,
            camera,
            cue,
            comp_ts,
        );
        Some(msaa_resolves)
    }

    // Native wgpu-core can reject a submit under a validation error scope.
    // Check before queuing timestamps or mapping a previous frame's bytes.
    pub(super) fn submit_encoder(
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
            self.timing.poll_harvest(&self.device);
        }

        RenderedImage::new(self.cfg.width, self.cfg.height, rgba)
    }

    #[cfg(test)]
    pub(super) fn readback(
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
            if let Some(m) = self.lookup_mesh(item, pending) {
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
                if let Some(m) = self.lookup_mesh(item, pending) {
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
                if let Some(m) = self.lookup_mesh(item, pending) {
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
                if let Some(m) = self.lookup_mesh(item, pending) {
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

    #[allow(clippy::too_many_arguments)]
    fn encode_opaque_draws<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'a>,
        opaque_pipe: &'a wgpu::RenderPipeline,
        skin_opaque_pipe: Option<&'a wgpu::RenderPipeline>,
        ephemeral_surface_pipelines: &'a EphemeralSurfacePipelines,
        surface_target: surface_shader::SurfaceShaderTarget,
        reflection_cw: bool,
        sample_count: u32,
        shadow_bg: &'a wgpu::BindGroup,
        draw_items: &'a [DrawItem],
        pending: &'a BTreeMap<String, GpuMesh>,
        skin_upload: Option<&'a skin::SkinFrameUpload>,
        instances: &[Instance],
        world_aabbs: &[Option<Aabb>],
        sort_eye: Vec3,
        sort_fwd: Vec3,
        visible_mask: &[bool],
    ) -> (usize, Vec<(f64, usize)>)
    where
        Self: 'a,
    {
        debug_assert_eq!(world_aabbs.len(), instances.len());
        let mut opaque = RunEmitter::new(
            opaque_pipe,
            skin_opaque_pipe,
            Some(SurfacePipelineResolver {
                cache: &self.surface_shaders,
                ephemeral: ephemeral_surface_pipelines,
                target: surface_target,
                blend: surface_shader::SurfaceShaderBlend::Opaque,
                reflection_cw,
                sample_count,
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
                let idx = item.idx as usize;
                let depth = translucent_sort_depth(
                    world_aabbs[idx],
                    instances[idx].position,
                    sort_eye,
                    sort_fwd,
                );
                translucent_order.push((depth, i));
                i += 1;
                continue;
            }
            let start = item.idx;
            let j = super::depth_priming::opaque_end(draw_items, visible_mask, i);
            let end = draw_items[j - 1].idx + 1;
            if let Some(m) = self.lookup_mesh(item, pending) {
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
        (opaque.draws, translucent_order)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_translucent_draws<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'a>,
        translucent_pipe: &'a wgpu::RenderPipeline,
        skin_translucent_pipe: Option<&'a wgpu::RenderPipeline>,
        ephemeral_surface_pipelines: &'a EphemeralSurfacePipelines,
        surface_target: surface_shader::SurfaceShaderTarget,
        translucent_blend: surface_shader::SurfaceShaderBlend,
        reflection_cw: bool,
        sample_count: u32,
        shadow_bg: &'a wgpu::BindGroup,
        draw_items: &'a [DrawItem],
        translucent_order: &mut [(f64, usize)],
        pending: &'a BTreeMap<String, GpuMesh>,
        skin_upload: Option<&'a skin::SkinFrameUpload>,
    ) -> usize
    where
        Self: 'a,
    {
        if translucent_order.is_empty() {
            return 0;
        }
        translucent_order.sort_by(|&(da, ia), &(db, ib)| {
            db.total_cmp(&da)
                .then_with(|| draw_items[ia].idx.cmp(&draw_items[ib].idx))
        });
        let mut translucent = RunEmitter::new(
            translucent_pipe,
            skin_translucent_pipe,
            Some(SurfacePipelineResolver {
                cache: &self.surface_shaders,
                ephemeral: ephemeral_surface_pipelines,
                target: surface_target,
                blend: translucent_blend,
                reflection_cw,
                sample_count,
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
            let item = &draw_items[translucent_order[i].1];
            let start = item.idx;
            let mut end = start + 1;
            let mut j = i + 1;
            while j < translucent_order.len() {
                let next = &draw_items[translucent_order[j].1];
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
            if let Some(m) = self.lookup_mesh(item, pending) {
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
        translucent.draws
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_scene_draws<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'a>,
        opaque_pipe: &'a wgpu::RenderPipeline,
        translucent_pipe: &'a wgpu::RenderPipeline,
        skin_opaque_pipe: Option<&'a wgpu::RenderPipeline>,
        skin_translucent_pipe: Option<&'a wgpu::RenderPipeline>,
        ephemeral_surface_pipelines: &'a EphemeralSurfacePipelines,
        surface_target: surface_shader::SurfaceShaderTarget,
        translucent_blend: surface_shader::SurfaceShaderBlend,
        reflection_cw: bool,
        sample_count: u32,
        shadow_bg: &'a wgpu::BindGroup,
        draw_items: &'a [DrawItem],
        pending: &'a BTreeMap<String, GpuMesh>,
        skin_upload: Option<&'a skin::SkinFrameUpload>,
        instances: &[Instance],
        world_aabbs: &[Option<Aabb>],
        sort_eye: Vec3,
        sort_fwd: Vec3,
        visible_mask: &[bool],
    ) -> (usize, usize)
    where
        Self: 'a,
    {
        let (opaque_draws, mut translucent_order) = self.encode_opaque_draws(
            pass,
            opaque_pipe,
            skin_opaque_pipe,
            ephemeral_surface_pipelines,
            surface_target,
            reflection_cw,
            sample_count,
            shadow_bg,
            draw_items,
            pending,
            skin_upload,
            instances,
            world_aabbs,
            sort_eye,
            sort_fwd,
            visible_mask,
        );
        let translucent_draws = self.encode_translucent_draws(
            pass,
            translucent_pipe,
            skin_translucent_pipe,
            ephemeral_surface_pipelines,
            surface_target,
            translucent_blend,
            reflection_cw,
            sample_count,
            shadow_bg,
            draw_items,
            &mut translucent_order,
            pending,
            skin_upload,
        );
        (opaque_draws, translucent_draws)
    }
}

/// Computes a deterministic back-to-front view-plane depth key (`f64`) for a translucent
/// draw item from its transformed world-space AABB center (falling back to `instance_pos`
/// when world bounds are unavailable) projected along the active view's unit forward axis.
#[inline]
pub(super) fn translucent_sort_depth(
    world_aabb: Option<Aabb>,
    instance_pos: Vec3,
    sort_eye: Vec3,
    sort_fwd: Vec3,
) -> f64 {
    let (cx, cy, cz) = match world_aabb {
        Some(b) if b.min.is_finite() && b.max.is_finite() => (
            (f64::from(b.min.x) + f64::from(b.max.x)) * 0.5,
            (f64::from(b.min.y) + f64::from(b.max.y)) * 0.5,
            (f64::from(b.min.z) + f64::from(b.max.z)) * 0.5,
        ),
        _ => (
            f64::from(instance_pos.x),
            f64::from(instance_pos.y),
            f64::from(instance_pos.z),
        ),
    };
    let depth = (cx - f64::from(sort_eye.x)) * f64::from(sort_fwd.x)
        + (cy - f64::from(sort_eye.y)) * f64::from(sort_fwd.y)
        + (cz - f64::from(sort_eye.z)) * f64::from(sort_fwd.z);
    if depth == 0.0 { 0.0 } else { depth }
}
