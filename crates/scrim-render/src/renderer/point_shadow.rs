//! Selected point-light 6-face rectilinear cube-atlas shadows (`Issue #64` Phase 1).
//!
//! Locks `@group(1)` bindings `3` (`point_shadow_atlas: texture_depth_2d`) and `4`
//! (`point_shadows: var<uniform> PointShadowUniforms`) while reserving `@binding(5)`
//! for planar reflections (`Issue #66`), strictly within WebGPU `downlevel_defaults()`
//! (`max_bind_groups = 4`, `max_storage_buffers = 1`, `Features::empty()`).
//!
//! Each active shadowed point light occupies a `3 × 2` face block inside a single
//! `6 × 4` tile atlas (4 lights max × 6 faces = 24 tiles; `1536 × 1024` at 256 px
//! per face, fitting within the `2048` downlevel 2D texture dimension cap). All four
//! existing directional shadow pipelines (`shadow`, `shadow_skin`, `shadow_mask`,
//! `shadow_mask_skin`) are reused verbatim by copying each face's `mat4x4<f32>` into
//! `FrameUniformsGpu::light_view_proj` (byte offset `64`) via `copy_buffer_to_buffer`
//! and restoring the sun's `light_view_proj` before Pass 1.

use super::frustum::{CullClass, Frustum};
use crate::ir::{Frame, MAX_SHADOWED_POINT_LIGHTS, render_err};
use crate::mesh::Aabb;
use bytemuck::{Pod, Zeroable};
use scrim_core::Error;
use scrim_core::glam::{Mat4, Vec3, Vec4};
use scrim_math::dmath;
use std::mem::size_of;

/// Default resolution (in texels) of each cube face in the point-light shadow atlas.
pub(super) const DEFAULT_POINT_SHADOW_FACE_SIZE: u32 = 256;
/// Minimum supported per-face resolution on tightly constrained test devices.
pub(super) const MIN_POINT_SHADOW_FACE_SIZE: u32 = 16;
/// Total face columns in the `6 × 4` atlas (`2` light blocks × `3` faces wide).
pub(super) const POINT_SHADOW_ATLAS_COLS: u32 = 6;
/// Total face rows in the `6 × 4` atlas (`2` light blocks × `2` faces tall).
pub(super) const POINT_SHADOW_ATLAS_ROWS: u32 = 4;
/// Default world-space normal offset applied before cube-face projection (meters).
const POINT_SHADOW_NORMAL_BIAS_WORLD: f32 = 0.02;

/// Number of `mat4x4<f32>` matrices staged per frame: `MAX_SHADOWED_POINT_LIGHTS * 6`
/// cube faces plus `1` trailing slot holding the directional sun's `light_view_proj`
/// to restore `FrameUniformsGpu::light_view_proj` before Pass 1.
pub(super) const POINT_SHADOW_VP_SLOTS: usize = MAX_SHADOWED_POINT_LIGHTS * 6 + 1;

/// Per-shadowed-point-light GPU descriptor (`416 B`, 16-byte aligned for std140 UBOs).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct PointShadowLightGpu {
    /// View-projection matrices for the 6 cube faces: `+X, -X, +Y, -Y, +Z, -Z`.
    pub(super) face_vp: [[[f32; 4]; 4]; 6],
    /// `xy` = atlas UV origin of this light's `3 × 2` block; `zw` = single-face UV size.
    pub(super) block_uv: [f32; 4],
    /// `x` = index into `frame.point_lights`, `y` = light range,
    /// `z` = shadow weight (`1.0` in Phase 1; fade weight in Phase 2), `w` = near clip.
    pub(super) params: [f32; 4],
}
const _: () = assert!(size_of::<PointShadowLightGpu>() == 416);

const _: () = assert!(crate::ir::MAX_POINT_LIGHTS <= 32);
const _: () = assert!(MAX_SHADOWED_POINT_LIGHTS <= 4);

/// Zeroed 32-byte prefix (`atlas_params` + `slot_table`) written to `point_shadow_uniform_buf`
/// when transitioning back to zero active shadowed point lights.
pub(super) const ZERO_HEADER_WORDS: [u32; 8] = [0u32; 8];

/// Uniform buffer bound at `@group(1) @binding(4)` (`1,696 B`, 10.35% of `downlevel_defaults()` 16 KiB UBO cap).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct PointShadowUniformsGpu {
    /// `x` = active shadowed light count (`0..=4`), `y` = `1.0 / atlas_w`,
    /// `z` = `1.0 / atlas_h`, `w` = world-space normal bias (meters).
    pub(super) atlas_params: [f32; 4],
    /// Direct `O(1)` lookup table mapping `frame.point_lights[i]` (`i ∈ 0..32`) to its atlas slot (`0..4`):
    /// - `[0]` (`x`): 32-bit bitmask; bit `i` is `1` iff light `i` has an active shadow slot.
    /// - `[1]` (`y`): packed 2-bit slot indices (`0..=3`) for lights `0..16` at bits `2 * i .. 2 * i + 2`.
    /// - `[2]` (`z`): packed 2-bit slot indices (`0..=3`) for lights `16..32` at bits `2 * (i - 16) .. 2 * (i - 16) + 2`.
    /// - `[3]` (`w`): reserved (`0`).
    pub(super) slot_table: [u32; 4],
    pub(super) lights: [PointShadowLightGpu; MAX_SHADOWED_POINT_LIGHTS],
}
const _: () = assert!(std::mem::offset_of!(PointShadowUniformsGpu, slot_table) == 16);
const _: () = assert!(std::mem::offset_of!(PointShadowUniformsGpu, lights) == 32);
const _: () = assert!(size_of::<PointShadowUniformsGpu>() == 1_696);

/// Lazily allocated 2D depth atlas + VP staging buffer for point-light shadows.
pub(super) struct PointShadowAtlas {
    _tex: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
    pub(super) face_size: u32,
    pub(super) vp_staging_buf: wgpu::Buffer,
}

impl PointShadowAtlas {
    pub(super) fn new(device: &wgpu::Device, face_size: u32) -> Self {
        let atlas_w = face_size * POINT_SHADOW_ATLAS_COLS;
        let atlas_h = face_size * POINT_SHADOW_ATLAS_ROWS;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-point-shadow-atlas"),
            size: wgpu::Extent3d {
                width: atlas_w,
                height: atlas_h,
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
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let vp_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-point-shadow-vp-staging"),
            size: (POINT_SHADOW_VP_SLOTS * size_of::<[[f32; 4]; 4]>()) as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            _tex: tex,
            view,
            face_size,
            vp_staging_buf,
        }
    }
}

/// Creates a minimal `1 × 1` `Depth32Float` fallback texture view bound at `@group(1) @binding(3)`
/// whenever no shadowed point lights have allocated the full atlas yet.
pub(super) fn make_fallback_depth_view(device: &wgpu::Device) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-point-shadow-fallback"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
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
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Chooses the largest power-of-two per-face resolution `<= DEFAULT_POINT_SHADOW_FACE_SIZE`
/// whose `6 × 4` atlas fits within `max_texture_dimension_2d`.
pub(super) fn choose_face_size(max_texture_dimension_2d: u32) -> Result<u32, Error> {
    let max_face = max_texture_dimension_2d / POINT_SHADOW_ATLAS_COLS;
    if max_face < MIN_POINT_SHADOW_FACE_SIZE {
        return Err(render_err(format!(
            "point-light shadow atlas requires max_texture_dimension_2d >= {}, got {max_texture_dimension_2d}",
            MIN_POINT_SHADOW_FACE_SIZE * POINT_SHADOW_ATLAS_COLS
        )));
    }
    let capped = max_face.min(DEFAULT_POINT_SHADOW_FACE_SIZE);
    let mut pow2 = MIN_POINT_SHADOW_FACE_SIZE;
    while pow2.saturating_mul(2) <= capped {
        pow2 *= 2;
    }
    Ok(pow2)
}

/// Computes the exact pixel viewport/scissor `(x, y, w, h)` for `(slot, face)` in the `6 × 4` atlas.
pub(super) fn tile_rect(slot: usize, face: usize, face_size: u32) -> (u32, u32, u32, u32) {
    debug_assert!(slot < MAX_SHADOWED_POINT_LIGHTS && face < 6);
    let block_col = (slot as u32) % 2;
    let block_row = (slot as u32) / 2;
    let local_col = (face as u32) % 3;
    let local_row = (face as u32) / 3;
    let x = (block_col * 3 + local_col) * face_size;
    let y = (block_row * 2 + local_row) * face_size;
    (x, y, face_size, face_size)
}

/// Right-handed `(forward, right, up)` orthonormal bases for the 6 cube faces
/// (`+X, -X, +Y, -Y, +Z, -Z`), matching `Camera::view_matrix` (`det == +1`, CCW winding).
const CUBE_FACE_BASES: [(Vec3, Vec3, Vec3); 6] = [
    // +X: f=(1,0,0), up=(0,1,0) => s=f×up=(0,0,1), u=s×f=(0,1,0)
    (Vec3::X, Vec3::Z, Vec3::Y),
    // -X: f=(-1,0,0), up=(0,1,0) => s=(0,0,-1), u=(0,1,0)
    (Vec3::NEG_X, Vec3::NEG_Z, Vec3::Y),
    // +Y: f=(0,1,0), up=(0,0,-1) => s=(-1,0,0), u=(0,0,-1)
    (Vec3::Y, Vec3::NEG_X, Vec3::NEG_Z),
    // -Y: f=(0,-1,0), up=(0,0,1) => s=(-1,0,0), u=(0,0,1)
    (Vec3::NEG_Y, Vec3::NEG_X, Vec3::Z),
    // +Z: f=(0,0,1), up=(0,1,0) => s=(-1,0,0), u=(0,1,0)
    (Vec3::Z, Vec3::NEG_X, Vec3::Y),
    // -Z: f=(0,0,-1), up=(0,1,0) => s=(1,0,0), u=(0,1,0)
    (Vec3::NEG_Z, Vec3::X, Vec3::Y),
];

/// Computes the deterministic near clip plane for a point light of `range > 0`.
pub(super) fn point_shadow_near(range: f32) -> f32 {
    dmath::min(dmath::clamp(range * 0.02, 0.05, 0.25), range * 0.25)
}

/// Conservatively classifies `aabb` against a point light's influence sphere `(center, range)`
/// in `f64` arithmetic so large world coordinates and `f32::MAX` ranges never overflow.
///
/// The outer cull radius expands past `range` to cover both `sample_point_shadow_pcf`'s
/// world-space normal offset (`POINT_SHADOW_NORMAL_BIAS_WORLD + 0.005 * dist`) and its
/// `3 × 3` bilinear PCF footprint (`±1.5` texels on a `face_size × face_size` cube face,
/// i.e. `3 * sqrt(2) / face_size <= 4.25 / face_size` lateral reach per unit depth), while
/// the inner containment radius stays strictly inside `range`. Any non-finite input, inverted
/// AABB, non-positive range, or zero `face_size` fails open as [`CullClass::Intersecting`].
pub(super) fn classify_aabb_sphere(
    aabb: Aabb,
    center: Vec3,
    range: f32,
    face_size: u32,
) -> CullClass {
    if !aabb.min.is_finite()
        || !aabb.max.is_finite()
        || !center.is_finite()
        || !range.is_finite()
        || range <= 0.0
        || face_size == 0
        || aabb.min.x > aabb.max.x
        || aabb.min.y > aabb.max.y
        || aabb.min.z > aabb.max.z
    {
        return CullClass::Intersecting;
    }

    let axis_bounds = |c: f32, lo: f32, hi: f32| -> (f64, f64) {
        let c = f64::from(c);
        let lo = f64::from(lo);
        let hi = f64::from(hi);
        let d_min = if c < lo {
            lo - c
        } else if c > hi {
            c - hi
        } else {
            0.0
        };
        let d_max = dmath::max_f64((c - lo).abs(), (hi - c).abs());
        (d_min, d_max)
    };

    let (dx_min, dx_max) = axis_bounds(center.x, aabb.min.x, aabb.max.x);
    let (dy_min, dy_max) = axis_bounds(center.y, aabb.min.y, aabb.max.y);
    let (dz_min, dz_max) = axis_bounds(center.z, aabb.min.z, aabb.max.z);

    let min_dist_sq = dx_min * dx_min + dy_min * dy_min + dz_min * dz_min;
    let max_dist_sq = dx_max * dx_max + dy_max * dy_max + dz_max * dz_max;

    let r = f64::from(range);
    let eps = r * 1e-5 + 1e-5;
    // Matches `shader.wgsl::sample_point_shadow_pcf`:
    //   bias_scale = POINT_SHADOW_NORMAL_BIAS_WORLD + 0.005 * dist
    // plus `3 × 3` bilinear PCF (`±1.5` texels = `±3 / face_size` in NDC, diagonal `3*sqrt(2) < 4.25`).
    let bias_max = f64::from(POINT_SHADOW_NORMAL_BIAS_WORLD) + 0.005 * r;
    let r_biased = r + bias_max;
    let pcf_pad = (4.25 / f64::from(face_size)) * r_biased;
    let r_outer = r_biased + pcf_pad + eps;
    let r_inner = dmath::max_f64(r - eps, 0.0);

    if !min_dist_sq.is_finite() || !max_dist_sq.is_finite() || !r_outer.is_finite() {
        return CullClass::Intersecting;
    }
    if min_dist_sq > r_outer * r_outer {
        CullClass::Outside
    } else if r_inner > 0.0 && max_dist_sq < r_inner * r_inner {
        CullClass::Inside
    } else {
        CullClass::Intersecting
    }
}

/// Returns `true` if `aabb` intersects (or conservatively grazes) the padded shadow influence
/// sphere `(center, range, face_size)`.
pub(super) fn aabb_intersects_sphere(aabb: Aabb, center: Vec3, range: f32, face_size: u32) -> bool {
    classify_aabb_sphere(aabb, center, range, face_size) != CullClass::Outside
}

/// Per-shadowed-point-light culling volumes derived from the exact face matrices
/// uploaded into [`PointShadowUniformsGpu`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PointShadowLightCull {
    pub(super) position: Vec3,
    pub(super) range: f32,
    pub(super) face_frustums: [Option<Frustum>; 6],
}

/// Builds the right-handed WebGPU (`z ∈ [0, 1]`, 90° FOV, aspect 1:1) view-projection
/// matrix for `face ∈ 0..6` of a point light at `eye` with radius `range`.
///
/// Uses exact axis bases directly (zero trig calls, zero `target - eye` cancellation at
/// large world offsets).
pub(super) fn point_face_view_proj(eye: Vec3, range: f32, face: usize) -> Result<Mat4, Error> {
    let (f, s, u) = CUBE_FACE_BASES[face];
    let view = Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    );
    let near = point_shadow_near(range);
    let far = range;
    let inv_range = 1.0 / (near - far);
    // 90-degree vertical and horizontal FOV: cot(45 deg) = 1.0 exactly.
    let proj = Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far * inv_range, -1.0),
        Vec4::new(0.0, 0.0, near * far * inv_range, 0.0),
    );
    let vp = proj * view;
    if !vp.to_cols_array().iter().all(|v| v.is_finite()) {
        return Err(render_err(format!(
            "point-light shadow view-projection matrix overflowed on face {face}"
        )));
    }
    Ok(vp)
}

/// Validated, precomputed point-shadow state for a single frame submission.
/// Built completely before any GPU state mutation so rejected frames stay atomic.
pub(super) struct PointShadowPlan {
    pub(super) active_count: usize,
    pub(super) face_size: u32,
    pub(super) uniforms: PointShadowUniformsGpu,
    pub(super) vp_staging: Vec<[[f32; 4]; 4]>,
    pub(super) lights: Vec<PointShadowLightCull>,
}

impl PointShadowPlan {
    pub(super) fn prepare(
        frame: &Frame,
        sun_light_vp: Mat4,
        max_texture_dimension_2d: u32,
    ) -> Result<Self, Error> {
        let shadowed_indices: Vec<usize> = frame
            .point_lights
            .iter()
            .enumerate()
            .filter_map(|(idx, pl)| pl.casts_shadow.then_some(idx))
            .collect();

        if shadowed_indices.is_empty() {
            return Ok(Self {
                active_count: 0,
                face_size: 0,
                uniforms: PointShadowUniformsGpu::zeroed(),
                vp_staging: Vec::new(),
                lights: Vec::new(),
            });
        }

        if shadowed_indices.len() > MAX_SHADOWED_POINT_LIGHTS {
            return Err(render_err(format!(
                "frame has {} shadowed point lights (maximum is {MAX_SHADOWED_POINT_LIGHTS})",
                shadowed_indices.len()
            )));
        }

        let face_size = choose_face_size(max_texture_dimension_2d)?;
        let atlas_w = (face_size * POINT_SHADOW_ATLAS_COLS) as f32;
        let atlas_h = (face_size * POINT_SHADOW_ATLAS_ROWS) as f32;

        let mut uniforms = PointShadowUniformsGpu::zeroed();
        uniforms.atlas_params = [
            shadowed_indices.len() as f32,
            1.0 / atlas_w,
            1.0 / atlas_h,
            POINT_SHADOW_NORMAL_BIAS_WORLD,
        ];

        let mut vp_staging = Vec::with_capacity(shadowed_indices.len() * 6 + 1);
        let mut lights = Vec::with_capacity(shadowed_indices.len());
        for (slot, &pl_idx) in shadowed_indices.iter().enumerate() {
            if pl_idx >= crate::ir::MAX_POINT_LIGHTS {
                return Err(render_err(format!(
                    "shadowed point light index {pl_idx} exceeds MAX_POINT_LIGHTS ({})",
                    crate::ir::MAX_POINT_LIGHTS
                )));
            }
            let pl = &frame.point_lights[pl_idx];
            let near = point_shadow_near(pl.range);
            let mut face_vp = [[[0.0f32; 4]; 4]; 6];
            let mut face_frustums = [None; 6];
            for (face, dst) in face_vp.iter_mut().enumerate() {
                let m = point_face_view_proj(pl.position, pl.range, face)?;
                face_frustums[face] = Frustum::from_view_proj(m);
                let cols = m.to_cols_array_2d();
                *dst = cols;
                vp_staging.push(cols);
            }
            lights.push(PointShadowLightCull {
                position: pl.position,
                range: pl.range,
                face_frustums,
            });
            uniforms.slot_table[0] |= 1u32 << pl_idx;
            let slot_bits = (slot as u32) & 0x3;
            if pl_idx < 16 {
                uniforms.slot_table[1] |= slot_bits << (pl_idx * 2);
            } else {
                uniforms.slot_table[2] |= slot_bits << ((pl_idx - 16) * 2);
            }
            let block_col = (slot % 2) as f32;
            let block_row = (slot / 2) as f32;
            uniforms.lights[slot] = PointShadowLightGpu {
                face_vp,
                block_uv: [
                    block_col * (3.0 / POINT_SHADOW_ATLAS_COLS as f32),
                    block_row * (2.0 / POINT_SHADOW_ATLAS_ROWS as f32),
                    1.0 / POINT_SHADOW_ATLAS_COLS as f32,
                    1.0 / POINT_SHADOW_ATLAS_ROWS as f32,
                ],
                params: [pl_idx as f32, pl.range, 1.0, near],
            };
        }
        // Trailing slot restores `FrameUniformsGpu::light_view_proj` for Pass 1.
        vp_staging.push(sun_light_vp.to_cols_array_2d());

        Ok(Self {
            active_count: shadowed_indices.len(),
            face_size,
            uniforms,
            vp_staging,
            lights,
        })
    }
}
