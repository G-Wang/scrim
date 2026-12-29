//! Shared validation and canonical hashing helper functions for the Render IR.

use super::render_err;
use crate::mesh::Aabb;
use scrim_core::Error;
use scrim_core::glam::{Mat4, Quat, Vec3, Vec4};
use scrim_math::hash::Fnv1a64;

pub(super) fn is_false(v: &bool) -> bool {
    !*v
}

#[inline]
pub(super) fn vec3_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
pub(super) fn vec4_finite(v: Vec4) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite() && v.w.is_finite()
}

#[inline]
pub(super) fn quat_finite(q: Quat) -> bool {
    q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()
}

#[inline]
pub(super) fn mat4_finite(m: Mat4) -> bool {
    m.to_cols_array().iter().all(|v| v.is_finite())
}

#[inline]
pub(super) fn aabb_finite(b: Aabb) -> bool {
    vec3_finite(b.min) && vec3_finite(b.max)
}

pub(super) fn validate_rgb(ctx: &str, rgb: [f32; 3]) -> Result<(), Error> {
    for (c, &v) in rgb.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(render_err(format!(
                "{ctx}[{c}] = {v} must be finite and >= 0.0"
            )));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn hash_vec3(h: &mut Fnv1a64, v: Vec3) {
    h.write_f32(v.x);
    h.write_f32(v.y);
    h.write_f32(v.z);
}

#[inline]
pub(super) fn hash_f32_slice(h: &mut Fnv1a64, vals: &[f32]) {
    for &v in vals {
        h.write_f32(v);
    }
}
