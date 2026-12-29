//! Opt-in frame-level world-space linear simulation field (`SurfaceFieldConfig`)
//! exposed to `eval_surface(in: SurfaceInput)` hooks via `in.field` (Issue #224).

use super::helpers::vec3_finite;
use super::render_err;
use scrim_core::Error;
use scrim_core::glam::Vec3;
use scrim_math::dmath;
use serde::{Deserialize, Serialize};

/// Minimum cross-product area (`|u_axis × v_axis|`, in square world units)
/// required for a non-degenerate [`SurfaceFieldConfig`] planar domain.
pub const MIN_SURFACE_FIELD_AREA: f64 = 1e-6;

const MIN_SURFACE_FIELD_SPAN: f64 = 1e-4;
const MIN_SURFACE_FIELD_SIN_ANGLE: f64 = 1e-3;

#[inline]
fn canon_f32(v: f64) -> f32 {
    let f = v as f32;
    if f == 0.0 { 0.0 } else { f }
}

/// Precomputed GPU-ready linear rows projecting any world position `P`
/// orthogonally onto a [`SurfaceFieldConfig`] planar parallelogram.
///
/// Computed in `f64` from the exact dual basis of `[u_axis, v_axis]` so the
/// fragment shader evaluates `(u, v)` in two `dot(vec4(P, 1.0), row)`
/// instructions with zero divisions, matching CPU evaluation via
/// [`Self::eval_uv`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceFieldProjection {
    /// `u = dot(u_row.xyz, P) + u_row.w` (`0` at `origin`, `1` at `origin + u_axis`).
    pub u_row: [f32; 4],
    /// `v = dot(v_row.xyz, P) + v_row.w` (`0` at `origin`, `1` at `origin + v_axis`).
    pub v_row: [f32; 4],
}

impl SurfaceFieldProjection {
    /// Evaluates unclamped `(u, v)` coordinates for `world_pos` using the exact
    /// same linear dot products executed by the fragment shader.
    #[inline]
    #[must_use]
    pub fn eval_uv(&self, world_pos: Vec3) -> [f32; 2] {
        let dot4 =
            |r: [f32; 4]| r[0] * world_pos.x + r[1] * world_pos.y + r[2] * world_pos.z + r[3];
        [dot4(self.u_row), dot4(self.v_row)]
    }

    /// Evaluates clamped `[u, v]` in `[0.0, 1.0]^2` matching the shader's
    /// `ClampToEdge` bilinear lookup, or returns `None` if `world_pos` yields
    /// non-finite coordinates.
    #[inline]
    #[must_use]
    pub fn sample_uv_clamped(&self, world_pos: Vec3) -> Option<[f32; 2]> {
        let [u, v] = self.eval_uv(world_pos);
        if u.is_finite() && v.is_finite() {
            Some([dmath::clamp(u, 0.0, 1.0), dmath::clamp(v, 0.0, 1.0)])
        } else {
            None
        }
    }
}

/// Opt-in frame-level linear RGBA simulation field projected into world space
/// and exposed to every `eval_surface(in: SurfaceInput)` hook via `in.field`.
///
/// Projects any fragment's `world_pos` orthogonally onto the planar parallelogram
/// `Q(u, v) = origin + u * u_axis + v * v_axis` (`u, v ∈ [0, 1]`), clamps `(u, v)`
/// to `[0, 1]^2` with bilinear `ClampToEdge` filtering (texel `(ix, iy)` center
/// sits at `((ix + 0.5) / width, (iy + 0.5) / height)`), and delivers the raw
/// linear `vec4<f32>` texel to `SurfaceInput.field` independently of each
/// instance's mesh UVs, rotation, or material textures.
///
/// # Contracts
/// - [`Self::texture`] MUST reference a [`crate::TextureColorSpace::Linear`]
///   texture registered in [`crate::Frame::textures`] (`Srgb` textures are
///   rejected with `E-RENDER`).
/// - All four channels (`R, G, B, A`) carry raw linear simulation data in
///   `[0, 1]`; alpha values `< 1.0` never classify opaque meshes as translucent
///   or alter shadow casting.
/// - Updating the texture pixels under the same [`Self::texture`] key across
///   frames never invalidates cached material bind groups (`@group(2)`), keeping
///   instanced draw batching intact.
/// - When [`crate::Frame::surface_field`] is `None`, `SurfaceInput.field`
///   evaluates to `vec4<f32>(0.0)` and [`crate::Frame::ir_hash`] is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceFieldConfig {
    /// Stable key in [`crate::Frame::textures`] (must use [`crate::TextureColorSpace::Linear`]).
    pub texture: u64,
    /// World-space corner corresponding to field UV `(0.0, 0.0)`.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub origin: Vec3,
    /// Full world-space span vector from `u = 0.0` to `u = 1.0`.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub u_axis: Vec3,
    /// Full world-space span vector from `v = 0.0` to `v = 1.0`.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub v_axis: Vec3,
}

impl SurfaceFieldConfig {
    /// Constructs a world-space surface field mapping referencing `texture` in
    /// [`crate::Frame::textures`].
    #[inline]
    #[must_use]
    pub const fn new(texture: u64, origin: Vec3, u_axis: Vec3, v_axis: Vec3) -> Self {
        Self {
            texture,
            origin,
            u_axis,
            v_axis,
        }
    }

    /// Convenience constructor for an axis-aligned world-XZ simulation grid.
    ///
    /// Maps `(world_pos.x, world_pos.z)` linearly from `min_xz` (`u = 0, v = 0`)
    /// to `max_xz` (`u = 1, v = 1`), projecting orthogonally along world `Y` so
    /// height variations sample the same XZ column. Reversed bounds (for example
    /// `min_xz[1] > max_xz[1]` to place `+Z` at image row `0`) are valid as long
    /// as both spans satisfy `|max - min| >= 1e-4`.
    #[inline]
    #[must_use]
    pub fn world_xz(texture: u64, min_xz: [f32; 2], max_xz: [f32; 2]) -> Self {
        Self {
            texture,
            origin: Vec3::new(min_xz[0], 0.0, min_xz[1]),
            u_axis: Vec3::new(max_xz[0] - min_xz[0], 0.0, 0.0),
            v_axis: Vec3::new(0.0, 0.0, max_xz[1] - min_xz[1]),
        }
    }

    /// Validates finiteness, non-zero spans, non-collinear area, numerical
    /// conditioning, and `f32` projection coefficient finiteness.
    pub fn validate(&self) -> Result<(), Error> {
        self.projection_rows().map(drop)
    }

    /// Computes exact `f64`-derived GPU projection rows for orthogonal planar
    /// projection onto `Q(u, v) = origin + u * u_axis + v * v_axis`.
    pub fn projection_rows(&self) -> Result<SurfaceFieldProjection, Error> {
        if !vec3_finite(self.origin) {
            return Err(render_err(
                "surface_field.origin contains non-finite component",
            ));
        }
        if !vec3_finite(self.u_axis) {
            return Err(render_err(
                "surface_field.u_axis contains non-finite component",
            ));
        }
        if !vec3_finite(self.v_axis) {
            return Err(render_err(
                "surface_field.v_axis contains non-finite component",
            ));
        }
        let u = self.u_axis.as_dvec3();
        let v = self.v_axis.as_dvec3();
        let o = self.origin.as_dvec3();
        let u_len = u.length();
        let v_len = v.length();
        if !u_len.is_finite() || u_len < MIN_SURFACE_FIELD_SPAN {
            return Err(render_err(format!(
                "surface_field.u_axis length = {u_len} must be finite and >= {MIN_SURFACE_FIELD_SPAN}"
            )));
        }
        if !v_len.is_finite() || v_len < MIN_SURFACE_FIELD_SPAN {
            return Err(render_err(format!(
                "surface_field.v_axis length = {v_len} must be finite and >= {MIN_SURFACE_FIELD_SPAN}"
            )));
        }
        let n = u.cross(v);
        let area = n.length();
        if !area.is_finite() || area < MIN_SURFACE_FIELD_AREA {
            return Err(render_err(format!(
                "surface_field domain area |u_axis x v_axis| = {area} must be finite and >= {MIN_SURFACE_FIELD_AREA}"
            )));
        }
        let sin_angle = area / (u_len * v_len);
        if !sin_angle.is_finite() || sin_angle < MIN_SURFACE_FIELD_SIN_ANGLE {
            return Err(render_err(format!(
                "surface_field u_axis and v_axis are too collinear (sin(angle) = {sin_angle} < {MIN_SURFACE_FIELD_SIN_ANGLE})"
            )));
        }
        // Unit plane normal n_hat = (u x v) / |u x v|.
        // Dual basis in span(u, v):
        //   row_u = (v x n_hat) / area  => row_u.u = 1, row_u.v = 0, row_u.n_hat = 0
        //   row_v = (n_hat x u) / area  => row_v.u = 0, row_v.v = 1, row_v.n_hat = 0
        let n_hat = n / area;
        let row_u = v.cross(n_hat) / area;
        let row_v = n_hat.cross(u) / area;
        let min_norm = f64::from(f32::MIN_POSITIVE);
        let ru_norm = row_u.length();
        let rv_norm = row_v.length();
        if !ru_norm.is_finite() || ru_norm < min_norm || !rv_norm.is_finite() || rv_norm < min_norm
        {
            return Err(render_err(
                "surface_field span is too large (projection row norm underflows f32 normal range)",
            ));
        }
        let u_row = [
            canon_f32(row_u.x),
            canon_f32(row_u.y),
            canon_f32(row_u.z),
            canon_f32(-row_u.dot(o)),
        ];
        let v_row = [
            canon_f32(row_v.x),
            canon_f32(row_v.y),
            canon_f32(row_v.z),
            canon_f32(-row_v.dot(o)),
        ];
        if !u_row.iter().all(|c| c.is_finite()) || !v_row.iter().all(|c| c.is_finite()) {
            return Err(render_err(
                "surface_field projection coefficients overflowed f32 (origin too far from span)",
            ));
        }
        Ok(SurfaceFieldProjection { u_row, v_row })
    }
}
