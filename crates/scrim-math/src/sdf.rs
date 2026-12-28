//! Exact, deterministic analytical signed distance fields (SDFs) and segment
//! closest-point geometry (`scrim-math::sdf`).
//!
//! All computations run in pure scalar `f64` arrays (`[f64; 3]` / `[f64; 4]`)
//! without `libm`, `mul_add`, `HashMap`, or `glam::DVec*`/`DQuat`/`DMat*`,
//! guaranteeing 4-way cross-platform (`x86_64 == arm64 == macOS == Windows`,
//! `dev == release`) bit-exact reproducibility.
//!
//! Segment–segment closest points follow Christer Ericson, *Real-Time Collision
//! Detection* (Morgan Kaufmann, 2004, §5.1.9) with scale-relative parallel
//! guards; analytic primitives and rigid SDF trees serve `scrim-anim` and
//! `scrim-physics` without introducing any Cargo coupling between them.

use core::fmt;

use glam::Vec3;

use crate::bits::{canonical_f32, canonical_f64};
use crate::dmath::{clamp_f64, max_f64, min_f64};

/// Maximum recursive nesting depth for [`SdfNode`] trees.
pub const MAX_SDF_DEPTH: usize = 32;

/// Maximum number of direct children in a single [`SdfNode::Union`] or [`SdfNode::SmoothUnion`].
pub const MAX_SDF_UNION_CHILDREN: usize = 256;

/// Maximum total number of nodes across an entire [`SdfNode`] tree (DoS bound).
pub const MAX_SDF_NODES: usize = 1024;

/// Prescriptive `E-MATH` validation/domain error for [`crate::sdf`] queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdfError {
    pub message: String,
}

impl SdfError {
    #[inline]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for SdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "E-MATH: {}", self.message)
    }
}

impl std::error::Error for SdfError {}

/// Result of an exact segment–segment closest-point query in `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestSegmentPoints {
    /// Closest point on segment 1 (`p1 + s * (q1 - p1)`).
    pub c1: [f64; 3],
    /// Closest point on segment 2 (`p2 + t * (q2 - p2)`).
    pub c2: [f64; 3],
    /// Normalized parameter along segment 1 (`[0.0, 1.0]`).
    pub s: f64,
    /// Normalized parameter along segment 2 (`[0.0, 1.0]`).
    pub t: f64,
    /// Squared Euclidean distance `||c1 - c2||^2`.
    pub dist_sq: f64,
    /// Euclidean distance `||c1 - c2||`.
    pub dist: f64,
}

/// Exact result of querying an analytical SDF at a point `p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfQuery {
    /// Signed distance (`> 0` outside, `0` on surface, `< 0` inside).
    pub signed_distance: f64,
    /// Outward unit surface normal at the closest point.
    pub normal: [f64; 3],
    /// Closest point on the zero-isosurface (`p - signed_distance * normal`).
    pub closest_point: [f64; 3],
    /// Local minimum radius of curvature at the closest point (`f64::INFINITY`
    /// on flat faces/planes, `0.0` on sharp box edges/corners or cylinder rims,
    /// positive radius on spheres, capsules, cylinder barrels, and rounded edges).
    pub min_curvature_radius: f64,
}

/// Exact differential evaluation `(φ(p), ∇φ(p), ∇²φ(p))` of an [`SdfNode`] at point `p`.
///
/// For exact Euclidean primitives, rigid transforms, and hard [`SdfNode::Union`],
/// `gradient` is unit-length and equals [`SdfQuery::normal`]. For cubic $C^2$ smooth
/// blends ([`SdfNode::SmoothUnion`], [`SdfNode::SmoothSubtract`]), the blended field
/// is a smooth pseudo-SDF with `||gradient|| <= 1` inside the blend band; this struct
/// preserves the exact unnormalized `gradient` and exact symmetric `hessian` for
/// finite-difference-consistent Newton and L-BFGS solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfDifferential {
    /// Field value `φ(p)` (`> 0` outside, `0` on surface, `< 0` inside).
    pub value: f64,
    /// Exact unnormalized spatial gradient `∇φ(p)`.
    pub gradient: [f64; 3],
    /// Exact symmetric 3×3 spatial Hessian `∇²φ(p)`.
    pub hessian: [[f64; 3]; 3],
}

/// Prop-agnostic analytical primitive centered at the origin in its local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SdfPrimitive {
    /// Sphere centered at origin with `radius > 0`.
    Sphere { radius: f64 },
    /// Capsule swept along segment `a..=b` with `radius > 0` (`a == b` degrades cleanly to a sphere).
    Capsule {
        a: [f64; 3],
        b: [f64; 3],
        radius: f64,
    },
    /// Axis-aligned box centered at origin with positive `half_extents`.
    Box { half_extents: [f64; 3] },
    /// Minkowski-rounded box with positive inner `half_extents` and `radius >= 0`
    /// (outer extent equals `half_extents[i] + radius`).
    RoundedBox { half_extents: [f64; 3], radius: f64 },
    /// Capped cylinder centered at origin along local `+Y` with `half_height > 0` and `radius > 0`.
    Cylinder { half_height: f64, radius: f64 },
    /// Infinite half-space plane `{ x : dot(normal, x) <= offset }` with unit `normal`.
    Plane { normal: [f64; 3], offset: f64 },
}

/// Composable analytical SDF tree supporting exact Euclidean primitives, rigid SE(3)
/// transforms, hard set-union, and cubic $C^2$ smooth union/subtraction.
#[derive(Clone, Debug, PartialEq)]
pub enum SdfNode {
    /// Leaf analytical primitive.
    Primitive(SdfPrimitive),
    /// Rigid SE(3) transform (unit quaternion `[x, y, z, w]` + translation; no non-uniform scale).
    Transform {
        child: Box<SdfNode>,
        rotation_xyzw: [f64; 4],
        translation: [f64; 3],
    },
    /// Exact set-union (`min` signed distance; ties break deterministically by lowest child index).
    Union(Vec<SdfNode>),
    /// Cubic $C^2$-continuous polynomial smooth union (`smin_3`, Quilez) with smoothing radius
    /// `k > 0`, folded deterministically in child index order (`children[0]`, `children[1]`, ...).
    ///
    /// Produces a $C^2$ smooth pseudo-SDF (`||∇φ|| <= 1` in the blend band) with exact analytic
    /// gradient and Hessian via [`SdfNode::query_differential`] and [`SdfNode::query_with_hessian`].
    SmoothUnion { k: f64, children: Vec<SdfNode> },
    /// Cubic $C^2$-continuous smooth subtraction (`base \ subtract`, i.e. `-smin_3(-base, subtract, k)`)
    /// with smoothing radius `k > 0`.
    SmoothSubtract {
        k: f64,
        base: Box<SdfNode>,
        subtract: Box<SdfNode>,
    },
}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn is_finite4(v: [f64; 4]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite() && v[3].is_finite()
}

#[inline]
fn canon3(v: [f64; 3]) -> [f64; 3] {
    [
        canonical_f64(v[0]),
        canonical_f64(v[1]),
        canonical_f64(v[2]),
    ]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3_sq(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    let peak = max_f64(a[0].abs(), max_f64(a[1].abs(), a[2].abs()));
    if peak == 0.0 || !peak.is_finite() {
        return peak;
    }
    if peak > 1e150 || peak < 1e-150 {
        let s = [a[0] / peak, a[1] / peak, a[2] / peak];
        peak * len3_sq(s).sqrt()
    } else {
        len3_sq(a).sqrt()
    }
}

#[inline]
fn normalize3_checked(a: [f64; 3]) -> Option<[f64; 3]> {
    if !is_finite3(a) {
        return None;
    }
    let peak = max_f64(a[0].abs(), max_f64(a[1].abs(), a[2].abs()));
    if peak == 0.0 || !peak.is_finite() {
        return None;
    }
    let (v, l) = if peak > 1e150 || peak < 1e-150 {
        let s = [a[0] / peak, a[1] / peak, a[2] / peak];
        (s, len3_sq(s).sqrt())
    } else {
        (a, len3_sq(a).sqrt())
    };
    if !l.is_finite() || l <= 0.0 {
        return None;
    }
    let out = [v[0] / l, v[1] / l, v[2] / l];
    if is_finite3(out) {
        Some(canon3(out))
    } else {
        None
    }
}

/// Deterministic unit vector perpendicular to `axis` when `axis` is nonzero,
/// or `[0.0, 1.0, 0.0]` when `axis` is zero (sphere fallback).
fn perp_axis_fallback(axis: [f64; 3]) -> [f64; 3] {
    let Some(u) = normalize3_checked(axis) else {
        return [0.0, 1.0, 0.0];
    };
    let ref_v = if u[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    normalize3_checked(cross3(ref_v, u)).unwrap_or([1.0, 0.0, 0.0])
}

#[inline]
fn dot4_f64(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])
}

#[inline]
fn normalize_quat_f64(q: [f64; 4]) -> Result<[f64; 4], SdfError> {
    if !is_finite4(q) {
        return Err(SdfError::new(
            "transform rotation quaternion must be finite",
        ));
    }
    let l2 = dot4_f64(q, q);
    if !l2.is_finite() || (l2 - 1.0).abs() > 1e-5 {
        return Err(SdfError::new(format!(
            "transform rotation quaternion must be unit length (||q||^2 = {l2})"
        )));
    }
    let inv = 1.0 / l2.sqrt();
    Ok([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

#[inline]
fn quat_rotate_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[0], q[1], q[2]];
    let qw = q[3];
    let t = scale3(cross3(qv, v), 2.0);
    add3(add3(v, scale3(t, qw)), cross3(qv, t))
}

#[inline]
fn quat_rotate_inv_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    quat_rotate_f64([-q[0], -q[1], -q[2], q[3]], v)
}

#[inline]
fn sign_nonneg(x: f64) -> f64 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

/// Computes the exact closest point on closed segment `a..=b` to point `p` in `f64`,
/// returning `(closest_point, t)` with `t ∈ [0.0, 1.0]`.
pub fn closest_point_on_segment_f64(
    a: [f64; 3],
    b: [f64; 3],
    p: [f64; 3],
) -> Result<([f64; 3], f64), SdfError> {
    if !is_finite3(a) || !is_finite3(b) || !is_finite3(p) {
        return Err(SdfError::new(
            "closest_point_on_segment_f64: inputs must be finite",
        ));
    }
    let d = sub3(b, a);
    let pa = sub3(p, a);
    if !is_finite3(d) || !is_finite3(pa) {
        return Err(SdfError::new(
            "closest_point_on_segment_f64: segment or query difference overflowed f64",
        ));
    }
    let len_d = len3(d);
    if !len_d.is_finite() {
        return Err(SdfError::new(
            "closest_point_on_segment_f64: segment length overflowed f64",
        ));
    }
    let Some(u) = normalize3_checked(d) else {
        return Ok((canon3(a), 0.0));
    };
    let proj = dot3(pa, u);
    if !proj.is_finite() {
        return Err(SdfError::new(
            "closest_point_on_segment_f64: projection overflowed f64",
        ));
    }
    let ratio = proj / len_d;
    let t = if ratio.is_nan() {
        return Err(SdfError::new(
            "closest_point_on_segment_f64: projection produced NaN",
        ));
    } else {
        clamp_f64(ratio, 0.0, 1.0)
    };
    let c = add3(a, scale3(d, t));
    if !is_finite3(c) {
        return Err(SdfError::new(
            "closest_point_on_segment_f64: closest point overflowed f64",
        ));
    }
    Ok((canon3(c), canonical_f64(t)))
}

/// Computes the exact closest pair of points between two closed 3D line segments
/// `p1..=q1` and `p2..=q2` in `f64` (Ericson §5.1.9) with independent per-segment
/// unit-tangent normalization, scale-relative parallel guards, and subnormal safety.
pub fn closest_points_segment_segment_f64(
    p1: [f64; 3],
    q1: [f64; 3],
    p2: [f64; 3],
    q2: [f64; 3],
) -> Result<ClosestSegmentPoints, SdfError> {
    if !is_finite3(p1) || !is_finite3(q1) || !is_finite3(p2) || !is_finite3(q2) {
        return Err(SdfError::new(
            "closest_points_segment_segment_f64: inputs must be finite",
        ));
    }
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    if !is_finite3(d1) || !is_finite3(d2) || !is_finite3(r) {
        return Err(SdfError::new(
            "closest_points_segment_segment_f64: segment difference overflowed f64",
        ));
    }

    // Normalize each segment independently so a huge separation `||r|| >> ||d1||`
    // never collapses a non-degenerate segment into a point.
    let len1 = len3(d1);
    let len2 = len3(d2);
    if !len1.is_finite() || !len2.is_finite() {
        return Err(SdfError::new(
            "closest_points_segment_segment_f64: segment length overflowed f64",
        ));
    }
    let u1_opt = normalize3_checked(d1);
    let u2_opt = normalize3_checked(d2);

    let (s, t) = match (u1_opt, u2_opt) {
        (None, None) => (0.0, 0.0),
        (None, Some(u2)) => {
            let f_u = dot3(u2, r);
            if !f_u.is_finite() {
                return Err(SdfError::new(
                    "closest_points_segment_segment_f64: projection overflowed f64",
                ));
            }
            (0.0, clamp_f64(f_u / len2, 0.0, 1.0))
        }
        (Some(u1), None) => {
            let c_u = dot3(u1, r);
            if !c_u.is_finite() {
                return Err(SdfError::new(
                    "closest_points_segment_segment_f64: projection overflowed f64",
                ));
            }
            (clamp_f64(-c_u / len1, 0.0, 1.0), 0.0)
        }
        (Some(u1), Some(u2)) => {
            let c_u = dot3(u1, r);
            let f_u = dot3(u2, r);
            if !c_u.is_finite() || !f_u.is_finite() {
                return Err(SdfError::new(
                    "closest_points_segment_segment_f64: projection overflowed f64",
                ));
            }
            let b_unit = clamp_f64(dot3(u1, u2), -1.0, 1.0);
            let denom = 1.0 - b_unit * b_unit;
            let mut s = if denom > 1e-12 {
                let alpha = (b_unit * f_u - c_u) / denom;
                if alpha.is_nan() {
                    return Err(SdfError::new(
                        "closest_points_segment_segment_f64: linear solve produced NaN",
                    ));
                }
                clamp_f64(alpha / len1, 0.0, 1.0)
            } else {
                0.0
            };

            let beta_raw = b_unit * (s * len1) + f_u;
            let t = if beta_raw < 0.0 {
                s = clamp_f64(-c_u / len1, 0.0, 1.0);
                0.0
            } else if beta_raw > len2 {
                s = clamp_f64((b_unit * len2 - c_u) / len1, 0.0, 1.0);
                1.0
            } else {
                clamp_f64(beta_raw / len2, 0.0, 1.0)
            };
            (s, t)
        }
    };

    let c1 = add3(p1, scale3(d1, s));
    let c2 = add3(p2, scale3(d2, t));
    let diff = sub3(c1, c2);
    let dist = len3(diff);
    let dist_sq = dist * dist;
    if !is_finite3(c1) || !is_finite3(c2) || !dist.is_finite() || !dist_sq.is_finite() {
        return Err(SdfError::new(
            "closest_points_segment_segment_f64: result overflowed f64",
        ));
    }
    Ok(ClosestSegmentPoints {
        c1: canon3(c1),
        c2: canon3(c2),
        s: canonical_f64(s),
        t: canonical_f64(t),
        dist_sq: canonical_f64(dist_sq),
        dist: canonical_f64(dist),
    })
}

/// Convenience `f32` wrapper over [`closest_points_segment_segment_f64`] that
/// canonicalizes `-0.0 -> +0.0` on every output lane.
pub fn closest_points_segment_segment_f32(
    p1: Vec3,
    q1: Vec3,
    p2: Vec3,
    q2: Vec3,
) -> Result<(Vec3, Vec3), SdfError> {
    let res = closest_points_segment_segment_f64(
        [f64::from(p1.x), f64::from(p1.y), f64::from(p1.z)],
        [f64::from(q1.x), f64::from(q1.y), f64::from(q1.z)],
        [f64::from(p2.x), f64::from(p2.y), f64::from(p2.z)],
        [f64::from(q2.x), f64::from(q2.y), f64::from(q2.z)],
    )?;
    let to_v3 = |v: [f64; 3]| -> Result<Vec3, SdfError> {
        let out = Vec3::new(
            canonical_f32(v[0] as f32),
            canonical_f32(v[1] as f32),
            canonical_f32(v[2] as f32),
        );
        if !out.is_finite() {
            return Err(SdfError::new(
                "closest_points_segment_segment_f32: output overflowed f32",
            ));
        }
        Ok(out)
    };
    Ok((to_v3(res.c1)?, to_v3(res.c2)?))
}

impl SdfPrimitive {
    /// Validates finite positive parameters and unit plane normals.
    pub fn validate(&self) -> Result<(), SdfError> {
        match *self {
            Self::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(SdfError::new(format!(
                        "Sphere radius={radius} must be finite and > 0"
                    )));
                }
            }
            Self::Capsule { a, b, radius } => {
                if !is_finite3(a) || !is_finite3(b) || !is_finite3(sub3(b, a)) {
                    return Err(SdfError::new(
                        "Capsule endpoints must be finite with finite difference",
                    ));
                }
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(SdfError::new(format!(
                        "Capsule radius={radius} must be finite and > 0"
                    )));
                }
            }
            Self::Box { half_extents } => {
                for (axis, h) in half_extents.into_iter().enumerate() {
                    if !h.is_finite() || h <= 0.0 {
                        return Err(SdfError::new(format!(
                            "Box half_extents[{axis}]={h} must be finite and > 0"
                        )));
                    }
                }
            }
            Self::RoundedBox {
                half_extents,
                radius,
            } => {
                for (axis, h) in half_extents.into_iter().enumerate() {
                    if !h.is_finite() || h <= 0.0 {
                        return Err(SdfError::new(format!(
                            "RoundedBox half_extents[{axis}]={h} must be finite and > 0"
                        )));
                    }
                }
                if !radius.is_finite() || radius < 0.0 {
                    return Err(SdfError::new(format!(
                        "RoundedBox radius={radius} must be finite and >= 0"
                    )));
                }
            }
            Self::Cylinder {
                half_height,
                radius,
            } => {
                if !half_height.is_finite() || half_height <= 0.0 {
                    return Err(SdfError::new(format!(
                        "Cylinder half_height={half_height} must be finite and > 0"
                    )));
                }
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(SdfError::new(format!(
                        "Cylinder radius={radius} must be finite and > 0"
                    )));
                }
            }
            Self::Plane { normal, offset } => {
                if !is_finite3(normal) || !offset.is_finite() {
                    return Err(SdfError::new("Plane normal and offset must be finite"));
                }
                let l2 = len3_sq(normal);
                if !l2.is_finite() || (l2 - 1.0).abs() > 1e-6 {
                    return Err(SdfError::new(format!(
                        "Plane normal must be unit length (||n||^2 = {l2})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Evaluates exact signed distance, outward unit normal, closest surface point,
    /// and local minimum radius of curvature at `p`.
    pub fn query(&self, p: [f64; 3]) -> Result<SdfQuery, SdfError> {
        self.validate()?;
        self.query_validated(p)
    }

    /// Evaluates both [`SdfQuery`] and the exact symmetric 3×3 Hessian `H_phi = ∇(∇φ(p))`
    /// in a single pass.
    pub fn query_with_hessian(&self, p: [f64; 3]) -> Result<(SdfQuery, [[f64; 3]; 3]), SdfError> {
        self.validate()?;
        self.query_with_hessian_validated(p)
    }

    /// Evaluates the exact symmetric 3×3 Hessian `H_phi = ∇(∇φ(p))` at `p`.
    pub fn hessian(&self, p: [f64; 3]) -> Result<[[f64; 3]; 3], SdfError> {
        Ok(self.query_with_hessian(p)?.1)
    }

    fn query_validated(&self, p: [f64; 3]) -> Result<SdfQuery, SdfError> {
        Ok(self.eval_validated(p, false)?.0)
    }

    fn query_with_hessian_validated(
        &self,
        p: [f64; 3],
    ) -> Result<(SdfQuery, [[f64; 3]; 3]), SdfError> {
        self.eval_validated(p, true)
    }

    fn eval_validated(
        &self,
        p: [f64; 3],
        want_hessian: bool,
    ) -> Result<(SdfQuery, [[f64; 3]; 3]), SdfError> {
        if !is_finite3(p) {
            return Err(SdfError::new("SdfPrimitive::query: point must be finite"));
        }
        let (q, h_mat) = match *self {
            Self::Sphere { radius } => {
                let d = len3(p);
                let (normal, h_mat) = if d > 1e-12 * radius {
                    let n = [p[0] / d, p[1] / d, p[2] / d];
                    let h = if want_hessian {
                        proj_tangent_hessian(n, None, d)
                    } else {
                        [[0.0; 3]; 3]
                    };
                    (n, h)
                } else {
                    ([0.0, 1.0, 0.0], [[0.0; 3]; 3])
                };
                let sd = d - radius;
                let cp = scale3(normal, radius);
                (
                    SdfQuery {
                        signed_distance: sd,
                        normal,
                        closest_point: cp,
                        min_curvature_radius: radius,
                    },
                    h_mat,
                )
            }
            Self::Capsule { a, b, radius } => {
                let (c_axis, s_param) = closest_point_on_segment_f64(a, b, p)?;
                let v = sub3(p, c_axis);
                let d = len3(v);
                let axis_vec = sub3(b, a);
                let (normal, h_mat) = if d > 1e-12 * radius {
                    let n = [v[0] / d, v[1] / d, v[2] / d];
                    let h = if want_hessian {
                        let barrel_axis = if s_param > 0.0 && s_param < 1.0 {
                            normalize3_checked(axis_vec)
                        } else {
                            None
                        };
                        proj_tangent_hessian(n, barrel_axis, d)
                    } else {
                        [[0.0; 3]; 3]
                    };
                    (n, h)
                } else {
                    (perp_axis_fallback(axis_vec), [[0.0; 3]; 3])
                };
                let sd = d - radius;
                let cp = add3(c_axis, scale3(normal, radius));
                (
                    SdfQuery {
                        signed_distance: sd,
                        normal,
                        closest_point: cp,
                        min_curvature_radius: radius,
                    },
                    h_mat,
                )
            }
            Self::Box { half_extents: h } => query_box_with_hessian(p, h, want_hessian),
            Self::RoundedBox {
                half_extents: h,
                radius: r,
            } => {
                let (inner, h_mat) = query_box_with_hessian(p, h, want_hessian);
                let sd = inner.signed_distance - r;
                let cp = add3(inner.closest_point, scale3(inner.normal, r));
                let cur = if inner.min_curvature_radius.is_infinite() {
                    f64::INFINITY
                } else {
                    r
                };
                (
                    SdfQuery {
                        signed_distance: sd,
                        normal: inner.normal,
                        closest_point: cp,
                        min_curvature_radius: cur,
                    },
                    h_mat,
                )
            }
            Self::Cylinder {
                half_height: hh,
                radius: r,
            } => {
                let rho = len3([p[0], 0.0, p[2]]);
                let dx = rho - r;
                let dy = p[1].abs() - hh;
                let has_rad = rho > 1e-12 * r;
                let rad_dir = if has_rad {
                    [p[0] / rho, 0.0, p[2] / rho]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let e_theta = [-rad_dir[2], 0.0, rad_dir[0]];
                let sy = sign_nonneg(p[1]);
                if dx > 0.0 && dy > 0.0 {
                    let sd = len3([dx, dy, 0.0]);
                    let nx = dx / sd;
                    let ny = dy / sd;
                    let mut h_mat = [[0.0; 3]; 3];
                    if want_hessian {
                        let scale_ref = max_f64(r, hh);
                        if sd > 1e-12 * scale_ref {
                            let e_m = [-ny * rad_dir[0], sy * nx, -ny * rad_dir[2]];
                            add_rank1_hessian(&mut h_mat, e_m, 1.0 / sd);
                        }
                        if has_rad {
                            add_rank1_hessian(&mut h_mat, e_theta, nx / rho);
                        }
                    }
                    (
                        SdfQuery {
                            signed_distance: sd,
                            normal: [nx * rad_dir[0], sy * ny, nx * rad_dir[2]],
                            closest_point: [r * rad_dir[0], sy * hh, r * rad_dir[2]],
                            min_curvature_radius: 0.0,
                        },
                        h_mat,
                    )
                } else if dx > 0.0 {
                    let mut h_mat = [[0.0; 3]; 3];
                    if want_hessian && has_rad {
                        add_rank1_hessian(&mut h_mat, e_theta, 1.0 / rho);
                    }
                    (
                        SdfQuery {
                            signed_distance: dx,
                            normal: rad_dir,
                            closest_point: [r * rad_dir[0], p[1], r * rad_dir[2]],
                            min_curvature_radius: r,
                        },
                        h_mat,
                    )
                } else if dy > 0.0 {
                    (
                        SdfQuery {
                            signed_distance: dy,
                            normal: [0.0, sy, 0.0],
                            closest_point: [p[0], sy * hh, p[2]],
                            min_curvature_radius: f64::INFINITY,
                        },
                        [[0.0; 3]; 3],
                    )
                } else if dx >= dy {
                    let mut h_mat = [[0.0; 3]; 3];
                    if want_hessian && has_rad {
                        add_rank1_hessian(&mut h_mat, e_theta, 1.0 / rho);
                    }
                    (
                        SdfQuery {
                            signed_distance: dx,
                            normal: rad_dir,
                            closest_point: [r * rad_dir[0], p[1], r * rad_dir[2]],
                            min_curvature_radius: r,
                        },
                        h_mat,
                    )
                } else {
                    (
                        SdfQuery {
                            signed_distance: dy,
                            normal: [0.0, sy, 0.0],
                            closest_point: [p[0], sy * hh, p[2]],
                            min_curvature_radius: f64::INFINITY,
                        },
                        [[0.0; 3]; 3],
                    )
                }
            }
            Self::Plane { normal, offset } => {
                let n = normalize3_checked(normal)
                    .ok_or_else(|| SdfError::new("Plane normal is degenerate"))?;
                let sd = dot3(n, p) - offset;
                let cp = sub3(p, scale3(n, sd));
                (
                    SdfQuery {
                        signed_distance: sd,
                        normal: n,
                        closest_point: cp,
                        min_curvature_radius: f64::INFINITY,
                    },
                    [[0.0; 3]; 3],
                )
            }
        };
        let q_out = finalize_query(q)?;
        let h_out = if want_hessian {
            finalize_hessian(h_mat)?
        } else {
            [[0.0; 3]; 3]
        };
        Ok((q_out, h_out))
    }

    /// Convenience signed-distance query.
    pub fn signed_distance(&self, p: [f64; 3]) -> Result<f64, SdfError> {
        Ok(self.query(p)?.signed_distance)
    }
}

#[inline]
fn add_rank1_hessian(h: &mut [[f64; 3]; 3], v: [f64; 3], scale: f64) {
    for r in 0..3 {
        let sr = scale * v[r];
        for c in 0..3 {
            h[r][c] += sr * v[c];
        }
    }
}

#[inline]
fn proj_tangent_hessian(n: [f64; 3], axis: Option<[f64; 3]>, dist: f64) -> [[f64; 3]; 3] {
    let mut h = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let delta = if r == c { 1.0 } else { 0.0 };
            let mut val = delta - n[r] * n[c];
            if let Some(u) = axis {
                val -= u[r] * u[c];
            }
            h[r][c] = val / dist;
        }
    }
    h
}

fn rotate_hessian_f64(q: [f64; 4], h_local: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    // Columns of rotation matrix R are R*e_0, R*e_1, R*e_2; rows are R_row[i][k] = (R*e_k)[i].
    let c0 = quat_rotate_f64(q, [1.0, 0.0, 0.0]);
    let c1 = quat_rotate_f64(q, [0.0, 1.0, 0.0]);
    let c2 = quat_rotate_f64(q, [0.0, 0.0, 1.0]);
    let r_mat = [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ];
    let mut tmp = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tmp[i][j] = (r_mat[i][0] * h_local[0][j] + r_mat[i][1] * h_local[1][j])
                + r_mat[i][2] * h_local[2][j];
        }
    }
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] =
                (tmp[i][0] * r_mat[j][0] + tmp[i][1] * r_mat[j][1]) + tmp[i][2] * r_mat[j][2];
        }
    }
    // Symmetrize exactly to eliminate any 1-ULP off-diagonal asymmetry.
    for i in 0..3 {
        for j in (i + 1)..3 {
            let avg = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = avg;
            out[j][i] = avg;
        }
    }
    out
}

fn finalize_hessian(h: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], SdfError> {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            if !h[r][c].is_finite() {
                return Err(SdfError::new("SDF Hessian overflowed to non-finite result"));
            }
            out[r][c] = canonical_f64(h[r][c]);
        }
    }
    Ok(out)
}

fn query_box_with_hessian(
    p: [f64; 3],
    h: [f64; 3],
    want_hessian: bool,
) -> (SdfQuery, [[f64; 3]; 3]) {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let out = [max_f64(q[0], 0.0), max_f64(q[1], 0.0), max_f64(q[2], 0.0)];
    let out_len = len3(out);
    if out_len > 0.0 {
        let normal = [
            sign_nonneg(p[0]) * (out[0] / out_len),
            sign_nonneg(p[1]) * (out[1] / out_len),
            sign_nonneg(p[2]) * (out[2] / out_len),
        ];
        let cp = [
            clamp_f64(p[0], -h[0], h[0]),
            clamp_f64(p[1], -h[1], h[1]),
            clamp_f64(p[2], -h[2], h[2]),
        ];
        let active_mask = [out[0] > 0.0, out[1] > 0.0, out[2] > 0.0];
        let active =
            usize::from(active_mask[0]) + usize::from(active_mask[1]) + usize::from(active_mask[2]);
        let cur = if active == 1 { f64::INFINITY } else { 0.0 };
        let mut h_mat = [[0.0; 3]; 3];
        if want_hessian {
            let max_ext = max_f64(h[0], max_f64(h[1], h[2]));
            if active >= 2 && out_len > 1e-12 * max_ext {
                for r in 0..3 {
                    if !active_mask[r] {
                        continue;
                    }
                    for c in 0..3 {
                        if !active_mask[c] {
                            continue;
                        }
                        let delta = if r == c { 1.0 } else { 0.0 };
                        h_mat[r][c] = (delta - normal[r] * normal[c]) / out_len;
                    }
                }
            }
        }
        (
            SdfQuery {
                signed_distance: out_len,
                normal,
                closest_point: cp,
                min_curvature_radius: cur,
            },
            h_mat,
        )
    } else {
        // Interior / boundary: pick closest face (tie-break X -> Y -> Z).
        let mut axis = 0usize;
        if q[1] > q[axis] {
            axis = 1;
        }
        if q[2] > q[axis] {
            axis = 2;
        }
        let s = sign_nonneg(p[axis]);
        let mut normal = [0.0; 3];
        normal[axis] = s;
        let mut cp = p;
        cp[axis] = s * h[axis];
        (
            SdfQuery {
                signed_distance: q[axis],
                normal,
                closest_point: cp,
                min_curvature_radius: f64::INFINITY,
            },
            [[0.0; 3]; 3],
        )
    }
}

fn finalize_query(q: SdfQuery) -> Result<SdfQuery, SdfError> {
    if !q.signed_distance.is_finite()
        || !is_finite3(q.normal)
        || !is_finite3(q.closest_point)
        || q.min_curvature_radius.is_nan()
        || q.min_curvature_radius < 0.0
    {
        return Err(SdfError::new("SDF query overflowed to non-finite result"));
    }
    Ok(SdfQuery {
        signed_distance: canonical_f64(q.signed_distance),
        normal: canon3(q.normal),
        closest_point: canon3(q.closest_point),
        min_curvature_radius: canonical_f64(q.min_curvature_radius),
    })
}

/// Internal core for cubic $C^2$ smooth minimum. When `want_d2` is `false`, avoids
/// computing `-h / k` so plain `query()` succeeds even at subnormal `k`, while
/// `want_d2 == true` validates finiteness of `d2_dd2 = -h / k`.
fn smin_cubic_core(
    a: f64,
    b: f64,
    k: f64,
    want_d2: bool,
) -> Result<(f64, f64, f64, bool), SdfError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(SdfError::new(
            "smin_cubic_f64: inputs a and b must be finite",
        ));
    }
    if !k.is_finite() || k <= 0.0 {
        return Err(SdfError::new(format!(
            "smin_cubic_f64: smoothing radius k={k} must be finite and > 0"
        )));
    }
    let diff = a - b;
    if !diff.is_finite() {
        // |a - b| overflowed f64, so |a - b| > k unambiguously.
        return if a <= b {
            Ok((canonical_f64(a), 1.0, 0.0, false))
        } else {
            Ok((canonical_f64(b), 0.0, 0.0, false))
        };
    }
    let u = diff.abs();
    if u >= k {
        return if a <= b {
            Ok((canonical_f64(a), 1.0, 0.0, false))
        } else {
            Ok((canonical_f64(b), 0.0, 0.0, false))
        };
    }
    let h = (k - u) / k;
    let h2 = h * h;
    let base_min = if a <= b { a } else { b };
    // Multiply h^3 ∈ [0, 1] by (k / 6.0) to avoid intermediate overflow at large k.
    let phi = base_min - (h2 * h) * (k / 6.0);
    let half_h2 = 0.5 * h2;
    let alpha = if a <= b { 1.0 - half_h2 } else { half_h2 };
    let d2_dd2 = if want_d2 { -h / k } else { 0.0 };
    if !phi.is_finite() || !alpha.is_finite() || !d2_dd2.is_finite() {
        return Err(SdfError::new(
            "smin_cubic_f64: smooth minimum evaluation overflowed f64",
        ));
    }
    Ok((
        canonical_f64(phi),
        canonical_f64(alpha),
        canonical_f64(d2_dd2),
        true,
    ))
}

/// Evaluates Inigo Quilez's cubic $C^2$-continuous polynomial smooth minimum
/// `smin_3(a, b, k) = min(a, b) - k * h^3 / 6` where `h = max(k - |a - b|, 0) / k`.
///
/// Returns `E-MATH` if `a` or `b` is non-finite, or if `k` is non-finite or `<= 0.0`.
#[inline]
pub fn smin_cubic_f64(a: f64, b: f64, k: f64) -> Result<f64, SdfError> {
    Ok(smin_cubic_core(a, b, k, false)?.0)
}

/// Evaluates cubic $C^2$ smooth minimum and its exact first and second scalar derivatives:
/// returns `(phi, alpha, d2_dd2)` where:
/// - `phi = smin_3(a, b, k)`
/// - `alpha = ∂phi / ∂a ∈ [0.0, 1.0]` and `∂phi / ∂b = 1.0 - alpha`
/// - `d2_dd2 = ∂²phi / ∂(a - b)² = -h / k <= 0.0`
///
/// The spatial gradient and symmetric Hessian of `phi(x) = smin_3(a(x), b(x), k)` are:
/// - `∇phi = alpha * ∇a + (1 - alpha) * ∇b`
/// - `∇²phi = alpha * ∇²a + (1 - alpha) * ∇²b + d2_dd2 * (∇a - ∇b)(∇a - ∇b)^T`
pub fn smin_cubic_with_derivs_f64(a: f64, b: f64, k: f64) -> Result<(f64, f64, f64), SdfError> {
    let (phi, alpha, d2_dd2, _) = smin_cubic_core(a, b, k, true)?;
    Ok((phi, alpha, d2_dd2))
}

#[derive(Clone, Copy)]
struct RawEval {
    value: f64,
    grad: [f64; 3],
    fallback_normal: [f64; 3],
    closest_point: [f64; 3],
    min_curvature_radius: f64,
    hessian: [[f64; 3]; 3],
    is_smooth: bool,
}

#[inline]
fn negate_mat3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [-m[0][0], -m[0][1], -m[0][2]],
        [-m[1][0], -m[1][1], -m[1][2]],
        [-m[2][0], -m[2][1], -m[2][2]],
    ]
}

#[inline]
fn negate_raw_eval(e: RawEval) -> RawEval {
    RawEval {
        value: -e.value,
        grad: scale3(e.grad, -1.0),
        fallback_normal: scale3(e.fallback_normal, -1.0),
        closest_point: e.closest_point,
        min_curvature_radius: e.min_curvature_radius,
        hessian: negate_mat3(e.hessian),
        is_smooth: e.is_smooth,
    }
}

fn combine_smooth_min(
    a: RawEval,
    b: RawEval,
    k: f64,
    want_hessian: bool,
) -> Result<RawEval, SdfError> {
    let (phi, alpha, d2_dd2, in_band) = smin_cubic_core(a.value, b.value, k, want_hessian)?;
    if !in_band {
        // Strictly outside blend band: preserve exact winning child untouched.
        return if alpha == 1.0 { Ok(a) } else { Ok(b) };
    }
    let beta = 1.0 - alpha;
    let grad = add3(scale3(a.grad, alpha), scale3(b.grad, beta));
    if !is_finite3(grad) {
        return Err(SdfError::new("SmoothUnion gradient overflowed f64"));
    }
    let fallback_normal = if a.value <= b.value {
        a.fallback_normal
    } else {
        b.fallback_normal
    };
    let min_curvature_radius = min_f64(min_f64(a.min_curvature_radius, b.min_curvature_radius), k);
    let mut hessian = [[0.0; 3]; 3];
    if want_hessian {
        let dg = sub3(a.grad, b.grad);
        if !is_finite3(dg) {
            return Err(SdfError::new(
                "SmoothUnion gradient difference overflowed f64",
            ));
        }
        for r in 0..3 {
            for c in 0..3 {
                hessian[r][c] =
                    (alpha * a.hessian[r][c] + beta * b.hessian[r][c]) + d2_dd2 * (dg[r] * dg[c]);
            }
        }
        // Symmetrize exactly to avoid 1-ULP off-diagonal drift.
        for r in 0..3 {
            for c in (r + 1)..3 {
                let avg = 0.5 * (hessian[r][c] + hessian[c][r]);
                hessian[r][c] = avg;
                hessian[c][r] = avg;
            }
        }
    }
    Ok(RawEval {
        value: phi,
        grad,
        fallback_normal,
        closest_point: if a.value <= b.value {
            a.closest_point
        } else {
            b.closest_point
        },
        min_curvature_radius,
        hessian,
        is_smooth: true,
    })
}

fn raw_to_query(raw: RawEval, p_full: [f64; 3]) -> Result<SdfQuery, SdfError> {
    if !raw.is_smooth {
        return finalize_query(SdfQuery {
            signed_distance: raw.value,
            normal: raw.grad,
            closest_point: raw.closest_point,
            min_curvature_radius: raw.min_curvature_radius,
        });
    }
    let normal = normalize3_checked(raw.grad).unwrap_or(raw.fallback_normal);
    let closest_point = sub3(p_full, scale3(normal, raw.value));
    finalize_query(SdfQuery {
        signed_distance: raw.value,
        normal,
        closest_point,
        min_curvature_radius: raw.min_curvature_radius,
    })
}

fn finalize_differential(raw: RawEval) -> Result<SdfDifferential, SdfError> {
    if !raw.value.is_finite() || !is_finite3(raw.grad) {
        return Err(SdfError::new(
            "SDF differential evaluation overflowed to non-finite result",
        ));
    }
    Ok(SdfDifferential {
        value: canonical_f64(raw.value),
        gradient: canon3(raw.grad),
        hessian: finalize_hessian(raw.hessian)?,
    })
}

/// Borrowed handle to an [`SdfNode`] tree that has already passed [`SdfNode::validate`].
///
/// Inner solver loops should construct this once via [`SdfNode::prepare`] to avoid
/// re-validating the entire tree on every query point.
#[derive(Clone, Copy, Debug)]
pub struct ValidatedSdf<'a> {
    node: &'a SdfNode,
}

impl<'a> ValidatedSdf<'a> {
    /// Returns the underlying validated [`SdfNode`].
    #[inline]
    pub const fn node(&self) -> &'a SdfNode {
        self.node
    }

    /// Evaluates exact signed distance, outward unit normal, closest surface point,
    /// and minimum radius of curvature at `p` without re-validating tree structure.
    #[inline]
    pub fn query(&self, p: [f64; 3]) -> Result<SdfQuery, SdfError> {
        if !is_finite3(p) {
            return Err(SdfError::new("ValidatedSdf::query: point must be finite"));
        }
        let raw = self.node.eval_raw_validated(p, None, false, 0)?;
        raw_to_query(raw, p)
    }

    /// Query at `origin + offset`, keeping the displacement separate across
    /// transforms until the query reaches a primitive. This preserves small
    /// offsets when the point and the SDF share a large translation. The
    /// returned witness is still a world-space point with ordinary f64
    /// precision. Use [`Self::query`] for an already composed point.
    pub fn query_with_offset(
        &self,
        origin: [f64; 3],
        offset: [f64; 3],
    ) -> Result<SdfQuery, SdfError> {
        let p_full = add3(origin, offset);
        if !is_finite3(origin) || !is_finite3(offset) || !is_finite3(p_full) {
            return Err(SdfError::new(
                "ValidatedSdf::query_with_offset: origin, offset and sum must be finite",
            ));
        }
        let raw = self
            .node
            .eval_raw_validated(origin, Some(offset), false, 0)?;
        raw_to_query(raw, p_full)
    }

    /// Evaluates both [`SdfQuery`] and the exact symmetric 3×3 Hessian `H_phi = ∇(∇φ(p))`
    /// in a single traversal without re-validating tree structure.
    #[inline]
    pub fn query_with_hessian(&self, p: [f64; 3]) -> Result<(SdfQuery, [[f64; 3]; 3]), SdfError> {
        if !is_finite3(p) {
            return Err(SdfError::new(
                "ValidatedSdf::query_with_hessian: point must be finite",
            ));
        }
        let raw = self.node.eval_raw_validated(p, None, true, 0)?;
        Ok((raw_to_query(raw, p)?, finalize_hessian(raw.hessian)?))
    }

    /// Evaluates the exact value, unnormalized gradient `∇φ(p)`, and symmetric 3×3 Hessian
    /// `∇²φ(p)` in a single traversal without re-validating tree structure.
    #[inline]
    pub fn query_differential(&self, p: [f64; 3]) -> Result<SdfDifferential, SdfError> {
        if !is_finite3(p) {
            return Err(SdfError::new(
                "ValidatedSdf::query_differential: point must be finite",
            ));
        }
        let raw = self.node.eval_raw_validated(p, None, true, 0)?;
        finalize_differential(raw)
    }

    /// Evaluates the exact symmetric 3×3 Hessian `H_phi = ∇(∇φ(p))` on a pre-validated tree.
    #[inline]
    pub fn hessian(&self, p: [f64; 3]) -> Result<[[f64; 3]; 3], SdfError> {
        Ok(self.query_with_hessian(p)?.1)
    }

    /// Convenience signed-distance query on a pre-validated tree.
    #[inline]
    pub fn signed_distance(&self, p: [f64; 3]) -> Result<f64, SdfError> {
        Ok(self.query(p)?.signed_distance)
    }
}

impl SdfNode {
    /// Recursively validates the entire SDF tree (primitives, unit rotations,
    /// finite translations, non-empty unions, positive smoothing radii `k > 0`,
    /// nesting depth, child fan-out, and total node budget [`MAX_SDF_NODES`]).
    pub fn validate(&self) -> Result<(), SdfError> {
        let mut total_nodes = 0usize;
        self.validate_depth(0, &mut total_nodes)
    }

    /// Validates this tree once and returns a zero-overhead [`ValidatedSdf`] handle
    /// for repeated inner-loop queries.
    pub fn prepare(&self) -> Result<ValidatedSdf<'_>, SdfError> {
        self.validate()?;
        Ok(ValidatedSdf { node: self })
    }

    fn validate_depth(&self, depth: usize, total_nodes: &mut usize) -> Result<(), SdfError> {
        if depth > MAX_SDF_DEPTH {
            return Err(SdfError::new(format!(
                "SdfNode nesting depth exceeds MAX_SDF_DEPTH={MAX_SDF_DEPTH}"
            )));
        }
        *total_nodes += 1;
        if *total_nodes > MAX_SDF_NODES {
            return Err(SdfError::new(format!(
                "SdfNode total node count exceeds MAX_SDF_NODES={MAX_SDF_NODES}"
            )));
        }
        match self {
            Self::Primitive(p) => p.validate(),
            Self::Transform {
                child,
                rotation_xyzw,
                translation,
            } => {
                normalize_quat_f64(*rotation_xyzw)?;
                if !is_finite3(*translation) {
                    return Err(SdfError::new(
                        "SdfNode::Transform translation must be finite",
                    ));
                }
                child.validate_depth(depth + 1, total_nodes)
            }
            Self::Union(children) => {
                if children.is_empty() {
                    return Err(SdfError::new(
                        "SdfNode::Union must contain at least one child",
                    ));
                }
                if children.len() > MAX_SDF_UNION_CHILDREN {
                    return Err(SdfError::new(format!(
                        "SdfNode::Union child count {} exceeds MAX_SDF_UNION_CHILDREN={MAX_SDF_UNION_CHILDREN}",
                        children.len()
                    )));
                }
                for child in children {
                    child.validate_depth(depth + 1, total_nodes)?;
                }
                Ok(())
            }
            Self::SmoothUnion { k, children } => {
                if !k.is_finite() || *k <= 0.0 {
                    return Err(SdfError::new(format!(
                        "SdfNode::SmoothUnion smoothing radius k={k} must be finite and > 0"
                    )));
                }
                if children.is_empty() {
                    return Err(SdfError::new(
                        "SdfNode::SmoothUnion must contain at least one child",
                    ));
                }
                if children.len() > MAX_SDF_UNION_CHILDREN {
                    return Err(SdfError::new(format!(
                        "SdfNode::SmoothUnion child count {} exceeds MAX_SDF_UNION_CHILDREN={MAX_SDF_UNION_CHILDREN}",
                        children.len()
                    )));
                }
                for child in children {
                    child.validate_depth(depth + 1, total_nodes)?;
                }
                Ok(())
            }
            Self::SmoothSubtract { k, base, subtract } => {
                if !k.is_finite() || *k <= 0.0 {
                    return Err(SdfError::new(format!(
                        "SdfNode::SmoothSubtract smoothing radius k={k} must be finite and > 0"
                    )));
                }
                base.validate_depth(depth + 1, total_nodes)?;
                subtract.validate_depth(depth + 1, total_nodes)
            }
        }
    }

    /// Evaluates the SDF tree at `p`, returning exact signed distance, outward unit
    /// normal, closest surface point, and minimum radius of curvature.
    pub fn query(&self, p: [f64; 3]) -> Result<SdfQuery, SdfError> {
        self.prepare()?.query(p)
    }

    /// Evaluates both [`SdfQuery`] and the exact symmetric 3×3 Hessian `H_phi = ∇(∇φ(p))`
    /// in a single traversal.
    pub fn query_with_hessian(&self, p: [f64; 3]) -> Result<(SdfQuery, [[f64; 3]; 3]), SdfError> {
        self.prepare()?.query_with_hessian(p)
    }

    /// Evaluates the exact value, unnormalized gradient `∇φ(p)`, and symmetric 3×3 Hessian
    /// `∇²φ(p)` in a single traversal.
    pub fn query_differential(&self, p: [f64; 3]) -> Result<SdfDifferential, SdfError> {
        self.prepare()?.query_differential(p)
    }

    /// Evaluates the exact symmetric 3×3 Hessian `H_phi = ∇(∇φ(p))` at `p`.
    pub fn hessian(&self, p: [f64; 3]) -> Result<[[f64; 3]; 3], SdfError> {
        Ok(self.query_with_hessian(p)?.1)
    }

    /// Convenience signed-distance query.
    pub fn signed_distance(&self, p: [f64; 3]) -> Result<f64, SdfError> {
        Ok(self.query(p)?.signed_distance)
    }

    fn eval_raw_validated(
        &self,
        p: [f64; 3],
        offset: Option<[f64; 3]>,
        want_hessian: bool,
        depth: usize,
    ) -> Result<RawEval, SdfError> {
        if depth > MAX_SDF_DEPTH {
            return Err(SdfError::new(format!(
                "SdfNode nesting depth exceeds MAX_SDF_DEPTH={MAX_SDF_DEPTH}"
            )));
        }
        match self {
            Self::Primitive(prim) => {
                let pt = offset.map_or(p, |v| add3(p, v));
                let (q, h) = prim.eval_validated(pt, want_hessian)?;
                Ok(RawEval {
                    value: q.signed_distance,
                    grad: q.normal,
                    fallback_normal: q.normal,
                    closest_point: q.closest_point,
                    min_curvature_radius: q.min_curvature_radius,
                    hessian: h,
                    is_smooth: false,
                })
            }
            Self::Transform {
                child,
                rotation_xyzw,
                translation,
            } => {
                let q = normalize_quat_f64(*rotation_xyzw)?;
                let shifted = sub3(p, *translation);
                if !is_finite3(shifted) {
                    return Err(SdfError::new(
                        "SdfNode::Transform query point subtraction overflowed f64",
                    ));
                }
                let p_local = quat_rotate_inv_f64(q, shifted);
                let local_offset = offset.map(|v| quat_rotate_inv_f64(q, v));
                let local =
                    child.eval_raw_validated(p_local, local_offset, want_hessian, depth + 1)?;
                let grad_world = quat_rotate_f64(q, local.grad);
                let fallback_world = quat_rotate_f64(q, local.fallback_normal);
                let cp_world = add3(quat_rotate_f64(q, local.closest_point), *translation);
                let h_world = if want_hessian {
                    rotate_hessian_f64(q, local.hessian)
                } else {
                    [[0.0; 3]; 3]
                };
                if !local.is_smooth {
                    let q_fin = finalize_query(SdfQuery {
                        signed_distance: local.value,
                        normal: grad_world,
                        closest_point: cp_world,
                        min_curvature_radius: local.min_curvature_radius,
                    })?;
                    let h_fin = if want_hessian {
                        finalize_hessian(h_world)?
                    } else {
                        [[0.0; 3]; 3]
                    };
                    Ok(RawEval {
                        value: q_fin.signed_distance,
                        grad: q_fin.normal,
                        fallback_normal: q_fin.normal,
                        closest_point: q_fin.closest_point,
                        min_curvature_radius: q_fin.min_curvature_radius,
                        hessian: h_fin,
                        is_smooth: false,
                    })
                } else {
                    if !is_finite3(grad_world) || !is_finite3(fallback_world) {
                        return Err(SdfError::new("SdfNode::Transform gradient overflowed f64"));
                    }
                    Ok(RawEval {
                        value: local.value,
                        grad: grad_world,
                        fallback_normal: fallback_world,
                        closest_point: cp_world,
                        min_curvature_radius: local.min_curvature_radius,
                        hessian: h_world,
                        is_smooth: true,
                    })
                }
            }
            Self::Union(children) => {
                let mut best =
                    children[0].eval_raw_validated(p, offset, want_hessian, depth + 1)?;
                for child in &children[1..] {
                    let cand = child.eval_raw_validated(p, offset, want_hessian, depth + 1)?;
                    if cand.value < best.value {
                        best = cand;
                    }
                }
                Ok(best)
            }
            Self::SmoothUnion { k, children } => {
                let mut acc = children[0].eval_raw_validated(p, offset, want_hessian, depth + 1)?;
                for child in &children[1..] {
                    let cand = child.eval_raw_validated(p, offset, want_hessian, depth + 1)?;
                    acc = combine_smooth_min(acc, cand, *k, want_hessian)?;
                }
                Ok(acc)
            }
            Self::SmoothSubtract { k, base, subtract } => {
                let a = base.eval_raw_validated(p, offset, want_hessian, depth + 1)?;
                let b = subtract.eval_raw_validated(p, offset, want_hessian, depth + 1)?;
                let comb = combine_smooth_min(negate_raw_eval(a), b, *k, want_hessian)?;
                let mut out = negate_raw_eval(comb);
                // Smooth subtraction flips the sign of `subtract` even outside the blend band;
                // mark `is_smooth` so `closest_point` projects along the subtracted outward normal.
                out.is_smooth = true;
                Ok(out)
            }
        }
    }
}
