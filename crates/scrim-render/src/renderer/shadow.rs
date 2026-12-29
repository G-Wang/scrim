//! Per-view instance culling, directional shadow projection & bias calculation,
//! and point-shadow contiguous run batching/culling.

use super::{frustum, point_shadow, texture};
use crate::ir::render_err;
#[cfg(test)]
use crate::ir::{Instance, PreparedFrame};
use crate::mesh::Aabb;
use scrim_core::Error;
use scrim_core::glam::{Mat4, Vec3, Vec4};
use scrim_math::dmath;

pub(super) struct DrawItem {
    pub(super) idx: u32,
    pub(super) key: String,
    pub(super) is_custom: bool,
    pub(super) skin_palette: Option<u64>,
    pub(super) surface_shader: Option<[u64; 2]>,
    pub(super) mat_key: texture::MaterialTextureKey,
    pub(super) cast_shadow: bool,
    pub(super) alpha_masked: bool,
    pub(super) translucent: bool,
    pub(super) reflective_receiver: bool,
}

/// Maximal contiguous run of batchable shadow casters (`draw_items[item_start..item_end]`).
pub(super) struct ShadowRun {
    pub(super) item_start: usize,
    pub(super) item_end: usize,
    /// Union world AABB of all instances in `item_start..item_end`, or `None` if any
    /// instance in the run lacks a finite world AABB (forces per-instance fail-open check).
    pub(super) union_aabb: Option<Aabb>,
}

/// Shadow run that survived per-light range-sphere filtering for a single shadowed point light.
#[derive(Clone, Copy)]
pub(super) struct LightShadowRun {
    pub(super) run_idx: usize,
    pub(super) sphere_class: frustum::CullClass,
}

/// Contiguous visible sub-run of shadow casters emitted for a single point-shadow cube face.
#[derive(Clone, Copy)]
pub(super) struct ShadowDrawRange {
    pub(super) first_item: usize,
    pub(super) start_idx: u32,
    pub(super) end_idx: u32,
}

/// Populates `visible_mask` for a single camera view and returns
/// `(visible_count, has_visible_reflective_receiver)`.
///
/// Missing world bounds (`None`) or a degenerate frustum (`None`) fail open (`true`)
/// so culling stays conservative for both main-pass visibility and planar-reflection gating.
pub(super) fn cull_view_instances(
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

pub(super) fn same_shadow_run(
    first: &DrawItem,
    next: &DrawItem,
    expected_idx: u32,
    masked: bool,
) -> bool {
    next.cast_shadow
        && next.alpha_masked == masked
        && next.idx == expected_idx
        && next.is_custom == first.is_custom
        && next.key == first.key
        && next.skin_palette == first.skin_palette
        && (!masked || next.mat_key == first.mat_key)
}

pub(super) fn collect_shadow_runs(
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

pub(super) fn filter_shadow_runs_for_light(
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
pub(super) fn cull_shadow_runs_into(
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

#[cfg(test)]
pub(super) fn shadow_caster_aabb(
    prepared: &PreparedFrame<'_>,
    instances: &[Instance],
) -> Result<Aabb, Error> {
    let bounds = prepared.bounds_for(instances, |i| {
        i.cast_shadow && !texture::translucent(prepared.frame(), &i.material)
    })?;
    match bounds {
        Some(b) => Ok(b),
        None => prepared.instances_aabb(instances),
    }
}

pub(super) const LEGACY_SUN_SHADOW_NORMAL_BIAS: f32 = 0.02;
pub(super) const LEGACY_SUN_SHADOW_DEPTH_BIAS: f32 = 0.0015;

#[derive(Clone, Copy, Debug)]
pub(super) struct SunShadowProjection {
    pub(super) light_vp: Mat4,
    pub(super) normal_bias: f32,
    pub(super) depth_bias: f32,
}

impl SunShadowProjection {
    #[cfg(test)]
    pub(super) const fn legacy(light_vp: Mat4) -> Self {
        Self {
            light_vp,
            normal_bias: LEGACY_SUN_SHADOW_NORMAL_BIAS,
            depth_bias: LEGACY_SUN_SHADOW_DEPTH_BIAS,
        }
    }
}

pub(super) fn build_sun_shadow_projection(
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
pub(super) fn build_light_view_proj(sun_direction: Vec3, bounds: Aabb) -> Result<Mat4, Error> {
    let sun = crate::ir::DirectionalLight {
        direction: sun_direction,
        ..Default::default()
    };
    Ok(build_sun_shadow_projection(&sun, bounds, 1024)?.light_vp)
}
