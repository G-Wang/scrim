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
    pub(super) refractive: bool,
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
/// `(visible_count, has_visible_reflective_receiver, has_visible_refractive)`.
///
/// Missing world bounds (`None`) or a degenerate frustum (`None`) fail open (`true`)
/// so culling stays conservative for main-pass visibility, planar-reflection gating,
/// and opaque refraction snapshot gating.
pub(super) fn cull_view_instances(
    frustum: Option<frustum::Frustum>,
    draw_items: &[DrawItem],
    world_aabbs: &[Option<Aabb>],
    visible_mask: &mut Vec<bool>,
) -> (usize, bool, bool) {
    debug_assert_eq!(draw_items.len(), world_aabbs.len());
    visible_mask.clear();
    let mut visible = 0usize;
    let mut has_refl_receiver = false;
    let mut has_refractive = false;
    for (item, &aabb) in draw_items.iter().zip(world_aabbs) {
        let vis = match (frustum, aabb) {
            (Some(f), Some(b)) => f.intersects_aabb(b),
            _ => true,
        };
        visible_mask.push(vis);
        visible += usize::from(vis);
        if vis {
            if item.reflective_receiver {
                has_refl_receiver = true;
            }
            if item.refractive {
                has_refractive = true;
            }
        }
    }
    (visible, has_refl_receiver, has_refractive)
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

const LEGACY_SUN_SHADOW_NORMAL_BIAS: f32 = 0.02;
const LEGACY_SUN_SHADOW_DEPTH_BIAS: f32 = 0.0015;

#[derive(Clone, Copy, Debug)]
pub(super) struct SunShadowProjection {
    pub(super) light_vp: Mat4,
    pub(super) normal_bias: f32,
    pub(super) depth_bias: f32,
    pub(super) radius: f32,
    pub(super) depth_range: f32,
    pub(super) world_texel: f32,
    pub(super) resolution: u32,
}

impl SunShadowProjection {
    #[cfg(test)]
    pub(super) const fn legacy(light_vp: Mat4) -> Self {
        Self {
            light_vp,
            normal_bias: LEGACY_SUN_SHADOW_NORMAL_BIAS,
            depth_bias: LEGACY_SUN_SHADOW_DEPTH_BIAS,
            radius: 4.0,
            depth_range: 17.9,
            world_texel: 8.0 / 1024.0,
            resolution: 1024,
        }
    }

    pub(super) const fn diagnostics(self) -> super::SunShadowSplitDiagnostics {
        super::SunShadowSplitDiagnostics {
            resolution: self.resolution,
            radius_m: self.radius,
            depth_range_m: self.depth_range,
            world_texel_m: self.world_texel,
            normal_bias_m: self.normal_bias,
            depth_bias: self.depth_bias,
        }
    }
}

/// Camera-fitted, texel-snapped Split 0 near cascade projection and blend band.
#[derive(Clone, Copy, Debug)]
pub(super) struct NearCascadePlan {
    pub(super) projection: SunShadowProjection,
    pub(super) near_split_end_m: f32,
    pub(super) blend_start_m: f32,
}

fn sun_light_basis(sun_direction: Vec3) -> (Vec3, Vec3, Vec3) {
    let to_sun = -sun_direction.normalize();
    let up = if to_sun.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let f = -to_sun;
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    (s, u, f)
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

    let (s, u, f) = sun_light_basis(sun.direction);
    let to_sun = -f;
    let eye = center + to_sun * (radius * 2.0);

    // Use `-to_sun` directly so huge `center` coordinates never suffer `center - eye == 0` cancellation.
    let view = Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    );

    // Orthographic projection into right-handed WebGPU NDC (z in [0, 1]).
    let inv_r = 1.0 / radius;
    let far = radius * 4.5;
    let depth_range = far - near;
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

    let resolution = shadow_size.max(1);
    let world_texel = (2.0 * radius) / (resolution as f32);
    let (normal_bias, depth_bias) = match sun.shadow_bias {
        None => (LEGACY_SUN_SHADOW_NORMAL_BIAS, LEGACY_SUN_SHADOW_DEPTH_BIAS),
        Some(crate::ir::DirectionalShadowBias::TexelScaled {
            normal_texels,
            depth_texels,
        }) => (
            normal_texels * world_texel,
            (depth_texels * world_texel) / depth_range,
        ),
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
        radius,
        depth_range,
        world_texel,
        resolution,
    })
}

/// Builds the camera-fitted, light-space texel-snapped Split 0 near cascade projection
/// with off-camera caster pull-back over all 8 corners of `shadow_aabb`.
///
/// Returns `Ok(None)` (graceful fallback to Split 1) when the active near depth span is
/// empty (`camera.near >= near_split_distance_m`) or when Split 0's enclosing radius would
/// not improve resolution over Split 1 (`radius >= far_proj.radius`).
#[allow(clippy::too_many_arguments)]
pub(super) fn build_near_cascade_projection(
    sun: &crate::ir::DirectionalLight,
    cascade: crate::ir::DirectionalShadowCascadeConfig,
    camera: &crate::ir::Camera,
    view_width: u32,
    view_height: u32,
    shadow_aabb: Aabb,
    far_proj: SunShadowProjection,
    split_size: u32,
) -> Result<Option<NearCascadePlan>, Error> {
    let z0 = camera.near;
    let z1 = dmath::min(cascade.near_split_distance_m, camera.far);
    if !z0.is_finite() || !z1.is_finite() || z1 <= z0 + 1e-4 {
        return Ok(None);
    }

    let cam_f = (camera.target - camera.eye).normalize();
    let aspect = (view_width.max(1) as f32) / (view_height.max(1) as f32);
    let half_rad = (camera.fov_y_deg * 0.5) * (std::f32::consts::PI / 180.0);
    let (sin_h, cos_h) = dmath::sin_cos(half_rad);
    let tan_y = sin_h / cos_h;
    let tan_x = tan_y * aspect;
    let k2 = tan_x * tan_x + tan_y * tan_y;

    // Exact minimal enclosing sphere of symmetric perspective frustum slice [z0, z1]:
    // depends only on (z0, z1, fov_y, aspect), keeping texel size strictly rotation-invariant.
    let d_eq = 0.5 * (z0 + z1) * (1.0 + k2);
    let d = dmath::min(d_eq, z1);
    let dz = z1 - d;
    let sphere_radius = (dz * dz + z1 * z1 * k2).sqrt();
    if !sphere_radius.is_finite() || sphere_radius <= 0.0 {
        return Ok(None);
    }

    // Reserve >= 2 full shadow texels of margin so centered texel snapping (+/- 0.5 texel)
    // plus the shader's 1.5-texel `near_margin` inset never fall back early at frustum corners.
    let resolution = split_size.max(1);
    let denom = dmath::max(1.0 - 4.0 / (resolution.max(8) as f32), 0.5);
    let radius = dmath::max((sphere_radius * 1.01) / denom, 0.01);
    if !radius.is_finite() || radius >= far_proj.radius {
        return Ok(None);
    }

    let (s, u, f) = sun_light_basis(sun.direction);
    let s64 = [f64::from(s.x), f64::from(s.y), f64::from(s.z)];
    let u64 = [f64::from(u.x), f64::from(u.y), f64::from(u.z)];
    let f64_vec = [f64::from(f.x), f64::from(f.y), f64::from(f.z)];
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    let raw_center = [
        f64::from(camera.eye.x) + f64::from(cam_f.x) * f64::from(d),
        f64::from(camera.eye.y) + f64::from(cam_f.y) * f64::from(d),
        f64::from(camera.eye.z) + f64::from(cam_f.z) * f64::from(d),
    ];
    let world_texel_f64 = (2.0 * f64::from(radius)) / f64::from(resolution);
    let cs = dot3(raw_center, s64);
    let cu = dot3(raw_center, u64);
    let cf = dot3(raw_center, f64_vec);
    let snapped_cs = (cs / world_texel_f64 + 0.5).floor() * world_texel_f64;
    let snapped_cu = (cu / world_texel_f64 + 0.5).floor() * world_texel_f64;

    // Pull the sunward near plane back over all 8 corners of `shadow_aabb` so off-camera
    // upstream casters (e.g., a window frame behind/above a close-up workbench camera) are
    // never clipped before rasterizing into Split 0, capped by Split 1's bounded depth range
    // so extreme `shadow_bounds` never collapse Depth32Float precision or depth_bias ULP.
    let mut aabb_min_f = f64::INFINITY;
    for ix in 0..2 {
        let x = if ix == 0 {
            shadow_aabb.min.x
        } else {
            shadow_aabb.max.x
        };
        for iy in 0..2 {
            let y = if iy == 0 {
                shadow_aabb.min.y
            } else {
                shadow_aabb.max.y
            };
            for iz in 0..2 {
                let z = if iz == 0 {
                    shadow_aabb.min.z
                } else {
                    shadow_aabb.max.z
                };
                let pf = dot3([f64::from(x), f64::from(y), f64::from(z)], f64_vec);
                aabb_min_f = dmath::min_f64(aabb_min_f, pf);
            }
        }
    }
    let pad_f = f64::from(radius) * 0.05;
    let max_pullback = dmath::max_f64(f64::from(far_proj.depth_range), 2.0 * f64::from(radius));
    let min_z_start = cf - max_pullback;
    let clamped_min_f = dmath::max_f64(
        dmath::min_f64(aabb_min_f, cf - f64::from(radius)),
        min_z_start,
    );
    let z_start = clamped_min_f - pad_f;
    let z_end = cf + f64::from(radius) + pad_f;
    let depth_range_f64 = z_end - z_start;
    let depth_range = depth_range_f64 as f32;
    if !depth_range_f64.is_finite() || depth_range_f64 <= 1e-6 || !depth_range.is_finite() {
        return Err(render_err(
            "near shadow cascade depth range overflowed to non-finite values",
        ));
    }

    let inv_r = 1.0 / f64::from(radius);
    let inv_d = 1.0 / depth_range_f64;
    let light_vp = Mat4::from_cols(
        Vec4::new(
            (s64[0] * inv_r) as f32,
            (u64[0] * inv_r) as f32,
            (f64_vec[0] * inv_d) as f32,
            0.0,
        ),
        Vec4::new(
            (s64[1] * inv_r) as f32,
            (u64[1] * inv_r) as f32,
            (f64_vec[1] * inv_d) as f32,
            0.0,
        ),
        Vec4::new(
            (s64[2] * inv_r) as f32,
            (u64[2] * inv_r) as f32,
            (f64_vec[2] * inv_d) as f32,
            0.0,
        ),
        Vec4::new(
            (-snapped_cs * inv_r) as f32,
            (-snapped_cu * inv_r) as f32,
            (-z_start * inv_d) as f32,
            1.0,
        ),
    );
    if !light_vp.to_cols_array().iter().all(|v| v.is_finite()) {
        return Err(render_err(
            "near shadow cascade view-projection matrix overflowed to non-finite values",
        ));
    }

    let world_texel = world_texel_f64 as f32;
    let bias_policy = sun
        .shadow_bias
        .unwrap_or_else(crate::ir::DirectionalShadowBias::texel_default);
    let (normal_bias, depth_bias) = match bias_policy {
        crate::ir::DirectionalShadowBias::TexelScaled {
            normal_texels,
            depth_texels,
        } => (
            normal_texels * world_texel,
            (depth_texels * world_texel) / depth_range,
        ),
        crate::ir::DirectionalShadowBias::Fixed {
            normal_bias,
            depth_bias,
        } => (normal_bias, depth_bias),
    };
    if !normal_bias.is_finite() || !depth_bias.is_finite() {
        return Err(render_err(
            "near shadow cascade bias overflowed to non-finite values",
        ));
    }

    let blend_start_m = dmath::clamp(z1 - (z1 - z0) * cascade.blend_fraction, z0, z1);
    Ok(Some(NearCascadePlan {
        projection: SunShadowProjection {
            light_vp,
            normal_bias,
            depth_bias,
            radius,
            depth_range,
            world_texel,
            resolution,
        },
        near_split_end_m: z1,
        blend_start_m,
    }))
}

#[cfg(test)]
pub(super) fn build_light_view_proj(sun_direction: Vec3, bounds: Aabb) -> Result<Mat4, Error> {
    let sun = crate::ir::DirectionalLight {
        direction: sun_direction,
        ..Default::default()
    };
    Ok(build_sun_shadow_projection(&sun, bounds, 1024)?.light_vp)
}
