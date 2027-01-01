//! Shared built-in pass setup helpers, setup counters/timing recording, and opt-in
//! pre-frame built-in pass warming (`Renderer::warm_passes*`, Issue #236).
//!
//! Both [`Renderer::draw_views`] and [`Renderer::warm_passes_for_size_prepared`] route
//! through the exact same `ensure_*_pass` helpers so pipeline keys, render-target
//! dimensions, and `@group(1)` bind-group refresh rules never drift between pre-warming
//! and live drawing.

use super::pipelines::{
    create_opaque_pipeline, create_shadow_bind_group, create_sky_pipeline,
    create_translucent_pipeline, make_depth,
};
use super::{
    BuiltInPassSetupCounts, BuiltInPassSetupTimings, NearCascadePlan, PassWarmStats, RenderConfig,
    Renderer, SunShadowProjection, build_near_cascade_projection, build_sun_shadow_projection,
    msaa, needs_world_overflow_check, planar_reflection, point_shadow, post_fx,
    resolve_sun_light_filter, resolve_surface_field, skin, texture,
};
use crate::ir::{
    Camera, Instance, PlanarReflectionConfig, PostFxConfig, PreparedFrame, render_err,
};
use crate::mesh::Aabb;
use scrim_core::Error;
use scrim_core::time::StopWatch;

/// Per-frame or per-warm recorder for built-in pass pipeline builds, target resizes,
/// and optional per-family CPU wall-clock timings.
///
/// When `record_timing == false`, performs zero wall-clock syscalls while still
/// recording exact deterministic [`BuiltInPassSetupCounts`].
pub(super) struct PassSetupRecorder {
    counts: BuiltInPassSetupCounts,
    timings: BuiltInPassSetupTimings,
    record_timing: bool,
}

impl PassSetupRecorder {
    #[inline]
    pub(super) fn new(record_timing: bool) -> Self {
        Self {
            counts: BuiltInPassSetupCounts::default(),
            timings: BuiltInPassSetupTimings::default(),
            record_timing,
        }
    }

    #[inline]
    pub(super) fn start_timer(&self) -> Option<StopWatch> {
        self.record_timing.then(StopWatch::start)
    }

    #[inline]
    pub(super) fn finish(mut self) -> (BuiltInPassSetupCounts, BuiltInPassSetupTimings) {
        if self.record_timing {
            self.timings.total_ms = self.timings.hdr_ms
                + self.timings.msaa_ms
                + self.timings.refraction_ms
                + self.timings.planar_reflection_ms
                + self.timings.shadow_atlas_ms
                + self.timings.skin_pipelines_ms
                + self.timings.highlight_ms
                + self.timings.other_ms;
        }
        (self.counts, self.timings)
    }
}

/// Shared directional sun shadow planning output used by both `draw_views` and `warm_passes`.
pub(super) struct SunShadowViewPlan {
    pub(super) world_aabbs: Vec<Option<Aabb>>,
    pub(super) sun_shadow: SunShadowProjection,
    pub(super) near_cascades: Vec<Option<NearCascadePlan>>,
    pub(super) two_split_active: bool,
    pub(super) split_size: u32,
    pub(super) desired_shadow_dims: [u32; 2],
}

pub(super) fn plan_sun_shadow_for_views(
    prepared: &PreparedFrame<'_>,
    instances: &[Instance],
    cameras: &[Camera],
    cfg: RenderConfig,
    max_tex: u32,
) -> Result<SunShadowViewPlan, Error> {
    let frame = prepared.frame();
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
    let cascade_requested = frame.sun.casts_shadow && frame.sun.shadow_cascade.is_some();
    let candidate_split_size = if cascade_requested {
        cfg.shadow_size.min(max_tex / 2).max(1)
    } else {
        cfg.shadow_size
    };
    let mut sun_shadow =
        build_sun_shadow_projection(&frame.sun, shadow_aabb, candidate_split_size)?;
    let near_cascades: Vec<Option<NearCascadePlan>> =
        if let Some(cascade_cfg) = frame.sun.shadow_cascade.filter(|_| frame.sun.casts_shadow) {
            let mut plans = Vec::with_capacity(cameras.len());
            for camera in cameras {
                plans.push(build_near_cascade_projection(
                    &frame.sun,
                    cascade_cfg,
                    camera,
                    cfg.width,
                    cfg.height,
                    shadow_aabb,
                    sun_shadow,
                    candidate_split_size,
                )?);
            }
            plans
        } else {
            vec![None; cameras.len()]
        };
    let two_split_active = cascade_requested && near_cascades.iter().any(Option::is_some);
    let split_size = if two_split_active {
        candidate_split_size
    } else {
        if candidate_split_size != cfg.shadow_size {
            sun_shadow = build_sun_shadow_projection(&frame.sun, shadow_aabb, cfg.shadow_size)?;
        }
        cfg.shadow_size
    };
    let desired_shadow_dims = if two_split_active {
        [split_size * 2, split_size]
    } else {
        [cfg.shadow_size, cfg.shadow_size]
    };
    Ok(SunShadowViewPlan {
        world_aabbs,
        sun_shadow,
        near_cascades,
        two_split_active,
        split_size,
        desired_shadow_dims,
    })
}

impl Renderer {
    pub(super) fn ensure_sun_shadow_pass(
        &mut self,
        desired_shadow_dims: [u32; 2],
        two_split_active: bool,
        rec: &mut PassSetupRecorder,
    ) -> bool {
        let need_atlas = self.shadow_atlas_dims != desired_shadow_dims;
        let need_staging = two_split_active && self.sun_cascade_vp_staging_buf.is_none();
        if !need_atlas && !need_staging {
            return false;
        }
        let sw = rec.start_timer();
        let resized = self.ensure_shadow_atlas(desired_shadow_dims);
        if need_staging {
            self.sun_cascade_vp_staging_buf =
                Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("scrim-sun-cascade-vp-staging"),
                    size: (2 * size_of::<[[f32; 4]; 4]>()) as u64,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
        }
        if let Some(sw) = sw {
            rec.timings.shadow_atlas_ms += sw.elapsed_ms();
        }
        if resized {
            rec.counts.sun_shadow_targets_resized += 1;
        }
        resized
    }

    pub(super) fn ensure_hdr_pass(
        &mut self,
        cfg: RenderConfig,
        post_fx: &PostFxConfig,
        with_reflection: bool,
        prime_main: bool,
        rec: &mut PassSetupRecorder,
    ) -> bool {
        // Prepare by pass family, independent of culling. An object entering
        // the view later must not trigger hidden pipeline compilation.
        let need_main = prime_main && self.priming.main.is_none();
        let need_mirror = with_reflection && self.priming.mirror.is_none();
        if self.priming.enabled && (need_main || need_mirror) {
            let sw = rec.start_timer();
            if need_main {
                self.priming.main = Some(self.depth_bound_pipeline(false));
                rec.counts.depth_prime_pipelines_built += 1;
            }
            if need_mirror {
                self.priming.mirror = Some(self.depth_bound_pipeline(true));
                rec.counts.depth_prime_pipelines_built += 1;
            }
            if let Some(sw) = sw {
                rec.timings.hdr_ms += sw.elapsed_ms();
            }
        }
        if let Some(hdr) = self.hdr.as_mut() {
            let sw = rec.start_timer();
            let change = hdr.ensure_targets(&self.device, cfg.width, cfg.height, post_fx);
            if change.targets_changed {
                if let Some(sw) = sw {
                    rec.timings.hdr_ms += sw.elapsed_ms();
                }
                rec.counts.hdr_targets_resized += 1;
            }
            change.refraction_cleared
        } else {
            let sw = rec.start_timer();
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
                self.hdr_caps,
                cfg.width,
                cfg.height,
            );
            let _ = hdr.ensure_targets(&self.device, cfg.width, cfg.height, post_fx);
            self.hdr = Some(hdr);
            if let Some(sw) = sw {
                rec.timings.hdr_ms += sw.elapsed_ms();
            }
            rec.counts.hdr_pipelines_built += 1;
            rec.counts.hdr_targets_resized += 1;
            false
        }
    }

    pub(super) fn ensure_sdr_depth_pass(
        &mut self,
        cfg: RenderConfig,
        need_sampleable_depth: bool,
        rec: &mut PassSetupRecorder,
    ) {
        let depth = self.depth_view.texture();
        let resized = depth.width() != cfg.width || depth.height() != cfg.height;
        if need_sampleable_depth {
            // Upgrade only on demand. Reuse this attachment when the
            // selection clears instead of caching a second SDR depth.
            if resized || !depth.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) {
                let sw = rec.start_timer();
                self.depth_view =
                    post_fx::make_sampleable_depth(&self.device, cfg.width, cfg.height);
                if let Some(sw) = sw {
                    rec.timings.other_ms += sw.elapsed_ms();
                }
                rec.counts.sdr_depth_resized += 1;
            }
        } else if resized {
            let sw = rec.start_timer();
            self.depth_view = make_depth(&self.device, cfg);
            if let Some(sw) = sw {
                rec.timings.other_ms += sw.elapsed_ms();
            }
            rec.counts.sdr_depth_resized += 1;
        }
    }

    pub(super) fn ensure_msaa_pass(
        &mut self,
        cfg: RenderConfig,
        use_hdr: bool,
        transparent_bg: bool,
        has_static_translucent: bool,
        msaa_active: bool,
        rec: &mut PassSetupRecorder,
    ) {
        if !msaa_active {
            if let Some(msaa_state) = self.msaa.as_mut() {
                msaa_state.release_targets();
            }
            if let Some(h) = self.highlight.as_mut() {
                h.release_msaa_targets();
            }
            return;
        }
        let mut pipelines_built = 0usize;
        let mut targets_resized = 0usize;
        let sw = rec.start_timer();
        if self.msaa.is_none() {
            self.msaa = Some(msaa::MsaaState::new(&self.device));
            pipelines_built += 1;
        }
        let color_format = if use_hdr {
            wgpu::TextureFormat::Rgba16Float
        } else {
            self.target_format
        };
        let msaa_state = self.msaa.as_mut().expect("msaa state initialized");
        if msaa_state.ensure_targets(&self.device, cfg.width, cfg.height, color_format) {
            targets_resized += 1;
        }
        if use_hdr {
            if self
                .hdr
                .as_mut()
                .expect("hdr initialized")
                .ensure_msaa_pipelines(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                )
            {
                pipelines_built += 1;
            }
        } else {
            if self.msaa_sdr.is_none() {
                self.msaa_sdr = Some(msaa::MsaaSdrPipelines {
                    sky_pipeline: create_sky_pipeline(
                        &self.device,
                        &self.sky_pl,
                        &self.scene_shader,
                        self.target_format,
                        4,
                    ),
                    opaque_pipeline: create_opaque_pipeline(
                        &self.device,
                        &self.main_pl,
                        &self.scene_shader,
                        self.target_format,
                        4,
                    ),
                    translucent_pipeline: create_translucent_pipeline(
                        &self.device,
                        &self.main_pl,
                        &self.scene_shader,
                        self.target_format,
                        false,
                        4,
                    ),
                    transparent_translucent_pipeline: None,
                });
                pipelines_built += 1;
            }
            if transparent_bg
                && has_static_translucent
                && let Some(msaa_sdr) = self.msaa_sdr.as_mut()
                && msaa_sdr.transparent_translucent_pipeline.is_none()
            {
                msaa_sdr.transparent_translucent_pipeline = Some(create_translucent_pipeline(
                    &self.device,
                    &self.main_pl,
                    &self.scene_shader,
                    self.target_format,
                    true,
                    4,
                ));
                pipelines_built += 1;
            }
        }
        if pipelines_built > 0 || targets_resized > 0 {
            if let Some(sw) = sw {
                rec.timings.msaa_ms += sw.elapsed_ms();
            }
            rec.counts.msaa_pipelines_built += pipelines_built;
            rec.counts.msaa_targets_resized += targets_resized;
        }
    }

    pub(super) fn ensure_transparent_translucent_pass(&mut self, rec: &mut PassSetupRecorder) {
        if self.transparent_translucent_pipeline.is_some() {
            return;
        }
        let sw = rec.start_timer();
        self.transparent_translucent_pipeline = Some(create_translucent_pipeline(
            &self.device,
            &self.main_pl,
            &self.scene_shader,
            self.target_format,
            true,
            1,
        ));
        if let Some(sw) = sw {
            rec.timings.other_ms += sw.elapsed_ms();
        }
        rec.counts.transparent_translucent_pipelines_built += 1;
    }

    pub(super) fn ensure_skin_pass(
        &mut self,
        use_hdr: bool,
        transparent_bg: bool,
        has_skinned_translucent: bool,
        refl_active: bool,
        msaa_active: bool,
        rec: &mut PassSetupRecorder,
    ) {
        let need_work = match self.skin.as_ref() {
            None => true,
            Some(skin_state) => {
                (use_hdr
                    && !msaa_active
                    && (skin_state.hdr_opaque_pipeline.is_none()
                        || skin_state.hdr_translucent_pipeline.is_none()))
                    || (use_hdr
                        && msaa_active
                        && (skin_state.msaa_hdr_opaque_pipeline.is_none()
                            || skin_state.msaa_hdr_translucent_pipeline.is_none()))
                    || (!use_hdr
                        && msaa_active
                        && (skin_state.msaa_opaque_pipeline.is_none()
                            || skin_state.msaa_translucent_pipeline.is_none()))
                    || (transparent_bg
                        && has_skinned_translucent
                        && !msaa_active
                        && skin_state.transparent_translucent_pipeline.is_none())
                    || (transparent_bg
                        && has_skinned_translucent
                        && msaa_active
                        && skin_state.msaa_transparent_translucent_pipeline.is_none())
                    || (refl_active
                        && (skin_state.refl_hdr_opaque_pipeline.is_none()
                            || skin_state.refl_hdr_translucent_pipeline.is_none()))
            }
        };
        if !need_work {
            return;
        }
        let mut built = 0usize;
        let sw = rec.start_timer();
        let bgl = self
            .skin_bgl
            .get_or_insert_with(|| skin::create_skin_bgl(&self.device))
            .clone();
        if self.skin.is_none() {
            self.skin = Some(skin::SkinState::new(
                &self.device,
                bgl,
                &self.scene_shader,
                &self.shadow_mask_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.textures.layout,
                self.target_format,
            ));
            built += 1;
        }
        let skin_state = self.skin.as_mut().expect("skin state initialized");
        if use_hdr {
            if msaa_active {
                if skin_state.ensure_msaa_hdr_pipelines(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                ) {
                    built += 1;
                }
            } else if skin_state.ensure_hdr_pipelines(
                &self.device,
                &self.scene_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.textures.layout,
            ) {
                built += 1;
            }
        } else if msaa_active {
            if skin_state.ensure_msaa_sdr_pipelines(
                &self.device,
                &self.scene_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.textures.layout,
                self.target_format,
            ) {
                built += 1;
            }
            if transparent_bg
                && has_skinned_translucent
                && skin_state.ensure_msaa_transparent_translucent_pipeline(
                    &self.device,
                    &self.scene_shader,
                    &self.frame_bgl,
                    &self.shadow_bgl,
                    &self.textures.layout,
                    self.target_format,
                )
            {
                built += 1;
            }
        } else if transparent_bg
            && has_skinned_translucent
            && skin_state.ensure_transparent_translucent_pipeline(
                &self.device,
                &self.scene_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.textures.layout,
                self.target_format,
            )
        {
            built += 1;
        }
        if refl_active
            && skin_state.ensure_reflection_pipelines(
                &self.device,
                &self.scene_shader,
                &self.frame_bgl,
                &self.shadow_bgl,
                &self.textures.layout,
            )
        {
            built += 1;
        }
        if built > 0 {
            if let Some(sw) = sw {
                rec.timings.skin_pipelines_ms += sw.elapsed_ms();
            }
            rec.counts.skin_pipelines_built += built;
        }
    }

    pub(super) fn ensure_point_shadow_pass(
        &mut self,
        face_size: u32,
        rec: &mut PassSetupRecorder,
    ) -> bool {
        let need_atlas = self
            .point_shadow_atlas
            .as_ref()
            .is_none_or(|a| a.face_size != face_size);
        if !need_atlas {
            return false;
        }
        let sw = rec.start_timer();
        let atlas = point_shadow::PointShadowAtlas::new(&self.device, face_size);
        self.point_shadow_atlas = Some(atlas);
        if let Some(sw) = sw {
            rec.timings.shadow_atlas_ms += sw.elapsed_ms();
        }
        rec.counts.point_shadow_targets_resized += 1;
        true
    }

    pub(super) fn ensure_planar_reflection_pass(
        &mut self,
        cfg: RenderConfig,
        refl_cfg: PlanarReflectionConfig,
        sun_filter_tex_key: Option<u64>,
        surface_field_tex_key: Option<u64>,
        rec: &mut PassSetupRecorder,
    ) -> bool {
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
            let sw = rec.start_timer();
            let change = refl.ensure_size(
                &self.device,
                refl_w,
                refl_h,
                refl_mip_levels,
                self.hdr_caps.filterable_hdr,
            );
            if change.targets_resized || change.blur_pipeline_built {
                if let Some(sw) = sw {
                    rec.timings.planar_reflection_ms += sw.elapsed_ms();
                }
                if change.blur_pipeline_built {
                    rec.counts.planar_reflection_pipelines_built += 1;
                }
                if change.targets_resized {
                    rec.counts.planar_reflection_targets_resized += 1;
                }
            }
            change.targets_resized
        } else {
            let sw = rec.start_timer();
            let point_view = self
                .point_shadow_atlas
                .as_ref()
                .map_or(&self.point_shadow_fallback_view, |a| &a.view);
            let probe_view = self
                .reflection_probe_cache
                .as_ref()
                .map_or(&self.reflection_probe_fallback_view, |c| &c.view);
            let (sun_filter_view, _) = self.textures.view_and_id(sun_filter_tex_key);
            let (surface_field_view, _) = self.textures.view_and_id_or_black(surface_field_tex_key);
            let refl_shadow_bg = create_shadow_bind_group(
                &self.device,
                &self.shadow_bgl,
                &self.shadow_view,
                &self.shadow_sampler,
                &self.pbr_lut_view,
                point_view,
                &self.point_shadow_uniform_buf,
                &self.planar_refl_fallback_view,
                surface_field_view,
                &self.area_light_uniform_buf,
                probe_view,
                &self.planar_refl_fallback_view,
                &self.point_shadow_fallback_view,
                sun_filter_view,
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
            if let Some(sw) = sw {
                rec.timings.planar_reflection_ms += sw.elapsed_ms();
            }
            rec.counts.planar_reflection_pipelines_built += if refl_mip_levels > 1 { 2 } else { 1 };
            rec.counts.planar_reflection_targets_resized += 1;
            true
        }
    }

    pub(super) fn ensure_refraction_pass(
        &mut self,
        sun_filter_tex_key: Option<u64>,
        surface_field_tex_key: Option<u64>,
        rebuild_bg_now: bool,
        rec: &mut PassSetupRecorder,
    ) -> bool {
        let targets_ready = self.hdr.as_ref().is_some_and(|hdr| {
            hdr.refraction_color_view.is_some() && hdr.refraction_depth_view.is_some()
        });
        let mut need_bg = self.refraction_shadow_bind_group.is_none();
        if targets_ready && !need_bg {
            return false;
        }
        if !targets_ready {
            let sw = rec.start_timer();
            let allocated = self
                .hdr
                .as_mut()
                .is_some_and(|hdr| hdr.ensure_refraction_targets(&self.device));
            if allocated {
                if let Some(sw) = sw {
                    rec.timings.refraction_ms += sw.elapsed_ms();
                }
                need_bg = true;
                rec.counts.refraction_targets_resized += 1;
            }
        }
        if rebuild_bg_now && need_bg {
            self.rebuild_shadow_bind_groups_with_setup(
                sun_filter_tex_key,
                surface_field_tex_key,
                true,
                rec,
            );
        }
        need_bg
    }

    pub(super) fn ensure_highlight_pass(
        &mut self,
        cfg: RenderConfig,
        skinned: bool,
        msaa_active: bool,
        rec: &mut PassSetupRecorder,
    ) {
        let sw = rec.start_timer();
        let (pipelines_built, targets_resized) = self.prepare_highlight(cfg, skinned, msaa_active);
        if pipelines_built > 0 || targets_resized > 0 {
            if let Some(sw) = sw {
                rec.timings.highlight_ms += sw.elapsed_ms();
            }
            rec.counts.highlight_pipelines_built += pipelines_built;
            rec.counts.highlight_targets_resized += targets_resized;
        }
    }

    pub(super) fn rebuild_shadow_bind_groups_with_setup(
        &mut self,
        sun_filter_tex_key: Option<u64>,
        surface_field_tex_key: Option<u64>,
        builtin_triggered: bool,
        rec: &mut PassSetupRecorder,
    ) {
        let sw = builtin_triggered.then(|| rec.start_timer()).flatten();
        self.rebuild_shadow_bind_groups(sun_filter_tex_key, surface_field_tex_key);
        if builtin_triggered {
            if let Some(sw) = sw {
                rec.timings.other_ms += sw.elapsed_ms();
            }
            rec.counts.shadow_bind_group_rebuilds += 1;
        }
    }

    pub(super) fn warm_passes_for_size_inner(
        &mut self,
        prepared: &PreparedFrame<'_>,
        width: u32,
        height: u32,
    ) -> Result<PassWarmStats, Error> {
        let frame = prepared.frame();
        let cfg = RenderConfig {
            width,
            height,
            ..self.cfg
        };
        cfg.validate()?;
        let limits = self.device.limits();
        let max_tex = limits.max_texture_dimension_2d;
        if width > max_tex || height > max_tex {
            return Err(render_err(format!(
                "target {width}x{height} exceeds device limit max_texture_dimension_2d={max_tex}"
            )));
        }

        // Phase 1: Fallible validation & planning BEFORE mutating any GPU state.
        let (transparent_bg, use_hdr) = self.validate_pipeline_mode(frame)?;
        let sun_plan = plan_sun_shadow_for_views(
            prepared,
            &frame.instances,
            std::slice::from_ref(&frame.camera),
            cfg,
            max_tex,
        )?;
        let point_shadow_plan =
            point_shadow::PointShadowPlan::prepare(frame, sun_plan.sun_shadow.light_vp, max_tex)?;
        let skin_plan = skin::SkinUploadPlan::build(&self.device, frame, &frame.instances)?;

        let mut has_refl_receiver = false;
        let mut has_refractive_instance = false;
        let mut has_static_translucent = false;
        let mut has_skinned_translucent = false;
        let mut cue_active = false;
        let mut cue_skinned = false;
        let cue_cfg = frame
            .occluded_highlight
            .as_ref()
            .filter(|cue| cue.opacity > 0.0);
        for inst in &frame.instances {
            let translucent = texture::translucent(frame, &inst.material);
            if inst.material.reflection_strength > 0.0 {
                has_refl_receiver = true;
            }
            if inst.material.transmission.is_active() {
                has_refractive_instance = true;
            }
            if translucent {
                if inst.skin_palette.is_some() {
                    has_skinned_translucent = true;
                } else {
                    has_static_translucent = true;
                }
            } else if let Some(cue) = cue_cfg
                && cue.ids.contains(&inst.id)
            {
                cue_active = true;
                if inst.skin_palette.is_some() {
                    cue_skinned = true;
                }
            }
        }
        let refl_enabled = frame
            .planar_reflection
            .filter(|_| self.hdr_caps.supported && has_refl_receiver);
        let refraction_enabled =
            use_hdr && self.hdr_caps.refraction_supported() && has_refractive_instance;
        let msaa_active = frame.post_fx.msaa_samples == 4 && self.msaa_4x_supported(use_hdr);
        let sun_filter_tex_key = resolve_sun_light_filter(&frame.sun)
            .ok()
            .flatten()
            .map(|(k, _)| k);
        let surface_field_tex_key = resolve_surface_field(frame).map(|(k, _)| k);

        // Phase 2: Infallible built-in pass setup using the exact same ensure_* helpers
        // as `draw_views`, with zero GPU draw submissions, zero uniform/mesh/texture
        // uploads, and zero mutation of `last_stats` / `last_shadow_diagnostics` /
        // `last_surface_shader_misses` / `timing`.
        let mut rec = PassSetupRecorder::new(true);
        let mut need_builtin_bg_rebuild = self.ensure_sun_shadow_pass(
            sun_plan.desired_shadow_dims,
            sun_plan.two_split_active,
            &mut rec,
        );
        if use_hdr {
            if self.ensure_hdr_pass(
                cfg,
                &frame.post_fx,
                refl_enabled.is_some(),
                !msaa_active,
                &mut rec,
            ) {
                need_builtin_bg_rebuild = true;
            }
        } else {
            self.ensure_sdr_depth_pass(cfg, cue_active, &mut rec);
        }
        self.ensure_msaa_pass(
            cfg,
            use_hdr,
            transparent_bg,
            has_static_translucent,
            msaa_active,
            &mut rec,
        );
        if transparent_bg && has_static_translucent && !msaa_active {
            self.ensure_transparent_translucent_pass(&mut rec);
        }
        if skin_plan.is_some() {
            self.ensure_skin_pass(
                use_hdr,
                transparent_bg,
                has_skinned_translucent,
                refl_enabled.is_some(),
                msaa_active,
                &mut rec,
            );
        }
        if cue_active {
            self.ensure_highlight_pass(cfg, cue_skinned, msaa_active, &mut rec);
        }
        if point_shadow_plan.active_count > 0
            && self.ensure_point_shadow_pass(point_shadow_plan.face_size, &mut rec)
        {
            need_builtin_bg_rebuild = true;
        }
        if let Some(refl_cfg) = refl_enabled
            && self.ensure_planar_reflection_pass(
                cfg,
                refl_cfg,
                sun_filter_tex_key,
                surface_field_tex_key,
                &mut rec,
            )
        {
            need_builtin_bg_rebuild = true;
        }
        if refraction_enabled
            && self.ensure_refraction_pass(
                sun_filter_tex_key,
                surface_field_tex_key,
                false,
                &mut rec,
            )
        {
            need_builtin_bg_rebuild = true;
        }
        if need_builtin_bg_rebuild {
            self.rebuild_shadow_bind_groups_with_setup(
                sun_filter_tex_key,
                surface_field_tex_key,
                true,
                &mut rec,
            );
        }
        let (counts, cpu_ms) = rec.finish();
        Ok(PassWarmStats {
            target_size: [width, height],
            counts,
            cpu_ms,
        })
    }
}
