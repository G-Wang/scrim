//! Conservative WebGPU (`z ∈ [0, 1]`) view-frustum culling for world-space AABBs.
//!
//! Planes are extracted directly from the view-projection matrix rows and tested
//! against each AABB's positive vertex (p-vertex) with a scale-invariant tolerance
//! and fail-open finiteness guards, guaranteeing zero false culls on near-plane
//! straddlers, camera-enclosing rooms, or large world coordinates.

use crate::mesh::Aabb;
use scrim_core::glam::Mat4;

/// Three-way conservative containment classification for an AABB against a bounding
/// volume (frustum or light range sphere).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CullClass {
    /// Proven strictly outside the volume; safe to skip entirely.
    Outside,
    /// Intersects or conservatively grazes the volume boundary (or non-finite fail-open).
    Intersecting,
    /// Proven strictly inside the volume; any child AABB contained in this box is also inside.
    Inside,
}

/// Six inward-pointing clip-space frustum planes (`a*x + b*y + c*z + d >= 0` is inside)
/// matching WebGPU's right-handed `[−w, w] × [−w, w] × [0, w]` clip volume.
#[derive(Clone, Copy, Debug)]
pub(super) struct Frustum {
    planes: [[f32; 4]; 6],
}

impl Frustum {
    /// Relative tolerance used to guard against floating-point boundary cancellation.
    const REL_EPS: f32 = 1e-5;

    /// Extracts the six WebGPU (`z ∈ [0, 1]`) frustum planes from `view_proj`.
    ///
    /// Returns `None` if `view_proj` contains any non-finite element so callers
    /// fail open (keep all instances) instead of falsely culling geometry.
    pub(super) fn from_view_proj(view_proj: Mat4) -> Option<Self> {
        let m = view_proj.to_cols_array();
        if !m.iter().all(|v| v.is_finite()) {
            return None;
        }
        let row = |r: usize| [m[r], m[4 + r], m[8 + r], m[12 + r]];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);

        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        let sanitize = |p: [f32; 4]| {
            if p.iter().all(|v| v.is_finite()) {
                p
            } else {
                // Fail-open plane: always satisfied for finite coordinates.
                [0.0, 0.0, 0.0, 1.0]
            }
        };

        Some(Self {
            planes: [
                sanitize(add(r3, r0)), // Left:   x >= -w
                sanitize(sub(r3, r0)), // Right:  x <=  w
                sanitize(add(r3, r1)), // Bottom: y >= -w
                sanitize(sub(r3, r1)), // Top:    y <=  w
                sanitize(r2),          // Near:   z >=  0 (WebGPU NDC, NOT OpenGL r3 + r2)
                sanitize(sub(r3, r2)), // Far:    z <=  w
            ],
        })
    }

    /// Returns `true` if `aabb` intersects (or conservatively grazes) this frustum.
    ///
    /// Never falsely culls a box that overlaps the frustum: by linearity of the
    /// dot product, if any point `q ∈ aabb` satisfies `plane · q >= 0`, the box's
    /// p-vertex satisfies `plane · p_max >= plane · q >= 0`. Any non-finite or
    /// inverted AABB fails open (`true`).
    pub(super) fn intersects_aabb(&self, aabb: Aabb) -> bool {
        if !aabb.min.is_finite()
            || !aabb.max.is_finite()
            || aabb.min.x > aabb.max.x
            || aabb.min.y > aabb.max.y
            || aabb.min.z > aabb.max.z
        {
            return true;
        }
        for &[a, b, c, d] in &self.planes {
            let px = if a >= 0.0 { aabb.max.x } else { aabb.min.x };
            let py = if b >= 0.0 { aabb.max.y } else { aabb.min.y };
            let pz = if c >= 0.0 { aabb.max.z } else { aabb.min.z };

            let t0 = a * px;
            let t1 = b * py;
            let t2 = c * pz;
            let dist = t0 + t1 + t2 + d;
            let scale = t0.abs() + t1.abs() + t2.abs() + d.abs();
            if !dist.is_finite() || !scale.is_finite() {
                continue;
            }
            if dist < -Self::REL_EPS * scale {
                return false;
            }
        }
        true
    }

    /// Conservatively classifies `aabb` as [`CullClass::Outside`],
    /// [`CullClass::Intersecting`], or [`CullClass::Inside`] this frustum.
    ///
    /// Uses the p-vertex (maximum dot product) to prove `Outside` with tolerance
    /// `-REL_EPS * scale`, and the n-vertex (minimum dot product) to prove `Inside`
    /// with strict positive margin `+REL_EPS * scale`. Any non-finite or inverted
    /// input fails open as `Intersecting`.
    pub(super) fn classify_aabb(&self, aabb: Aabb) -> CullClass {
        if !aabb.min.is_finite()
            || !aabb.max.is_finite()
            || aabb.min.x > aabb.max.x
            || aabb.min.y > aabb.max.y
            || aabb.min.z > aabb.max.z
        {
            return CullClass::Intersecting;
        }
        let mut all_inside = true;
        for &[a, b, c, d] in &self.planes {
            let (px, nx) = if a >= 0.0 {
                (aabb.max.x, aabb.min.x)
            } else {
                (aabb.min.x, aabb.max.x)
            };
            let (py, ny) = if b >= 0.0 {
                (aabb.max.y, aabb.min.y)
            } else {
                (aabb.min.y, aabb.max.y)
            };
            let (pz, nz) = if c >= 0.0 {
                (aabb.max.z, aabb.min.z)
            } else {
                (aabb.min.z, aabb.max.z)
            };

            let pt0 = a * px;
            let pt1 = b * py;
            let pt2 = c * pz;
            let p_dist = pt0 + pt1 + pt2 + d;
            let p_scale = pt0.abs() + pt1.abs() + pt2.abs() + d.abs();
            if !p_dist.is_finite() || !p_scale.is_finite() {
                all_inside = false;
                continue;
            }
            if p_dist < -Self::REL_EPS * p_scale {
                return CullClass::Outside;
            }

            if all_inside {
                let nt0 = a * nx;
                let nt1 = b * ny;
                let nt2 = c * nz;
                let n_dist = nt0 + nt1 + nt2 + d;
                let n_scale = nt0.abs() + nt1.abs() + nt2.abs() + d.abs();
                if !n_dist.is_finite() || !n_scale.is_finite() || n_dist <= Self::REL_EPS * n_scale
                {
                    all_inside = false;
                }
            }
        }
        if all_inside {
            CullClass::Inside
        } else {
            CullClass::Intersecting
        }
    }
}
