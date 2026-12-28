//! Rig-agnostic anatomical/mechanical joint limits and linear tendon/synergy
//! couplings (`scrim-anim::retarget::constraints`).
//!
//! Provides data-driven per-joint rotation parameterizations (`Hinge1`,
//! `Condyloid2` with flexion-dependent abduction narrowing, `ObliqueSaddle2`
//! with exact convex `Box ∩ Slab` projection, and `SphericalSwingTwist3`),
//! exact analytical parent-space rotation Jacobians in `f64`, geodesic
//! local-rotation projection, and unilateral/contact-overridable linear DOF
//! couplings.
//!
//! All computations are stateless, `#![forbid(unsafe_code)]`, and bit-exact
//! across `x86_64`, `arm64`, `macos-arm64`, and `windows-x86_64` (`dev == release`).

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::bits::canonical_f64;
use scrim_math::dmath::{self, clamp_f64, max_f64, min_f64};
use scrim_math::glam::{Mat3, Quat, Vec3};
use scrim_math::spatial::{
    dot4, is_normalized4, normalize4, orthonormalized, quat_from_axis_angle, quat_mul,
};

use crate::angle_qa::JointFrame;
use crate::anim_err;
use crate::skeleton::{
    LocalPose, ModelPose, Skeleton, quat_conjugate, vec3_cross, vec3_dot, vec3_len,
};
use crate::types::{canon_f32, canon_quat};

/// Maximum total active DOFs in a single coupled constraint island.
pub const MAX_ACTIVE_DOFS: usize = 32;

/// Maximum linear coupling rows in a single coupled constraint island.
pub const MAX_COUPLING_ROWS: usize = 64;

/// Maximum `|dot(axis_1, axis_2)|` for [`JointAxisKind::ObliqueSaddle2`]
/// (`cos(20°) ≈ 0.93969`), guaranteeing obliquity `γ ∈ (20°, 160°)`.
const OBLIQUE_MAX_ABS_DOT: f32 = 0.93969;

const PI_F32: f32 = std::f32::consts::PI;
const PI_F64: f64 = std::f64::consts::PI;

/// Axis topology for an articulated bone relative to its parent and `neutral_offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointAxisKind {
    /// 1-DOF hinge about `frame.flex_axis` (e.g., interphalangeal hinge, claw curl, robotic jaw).
    Hinge1,
    /// 2-DOF orthogonal condyloid joint (`frame.flex_axis`, then `frame.lateral_axis`)
    /// with flexion-dependent abduction narrowing.
    Condyloid2 {
        /// Abduction narrowing factor `k ∈ [0.0, 1.0]`:
        /// `s = 1 - k * clamp((q0 - abd_neutral_flex_rad) / max(primary_hi - abd_neutral_flex_rad, 1e-6), 0, 1)`.
        abd_narrow_k: f32,
        /// Flexion angle (`rad`) defining `u_flex = 0.0` (must lie in `primary_rad`).
        abd_neutral_flex_rad: f32,
    },
    /// 2-DOF non-orthogonal saddle joint (e.g., thumb CMC, oblique wrist/ankle axes).
    ObliqueSaddle2 {
        /// First unit rotation axis in the neutral local frame.
        axis_1: Vec3,
        /// Second unit rotation axis in the neutral local frame (`|dot(axis_1, axis_2)| <= 0.93969`).
        axis_2: Vec3,
        /// Optional diagonal slab constraint `lo <= n1 * q0 + n2 * q1 <= hi` as `[n1, n2, lo, hi]`.
        diag_slab: Option<[f32; 4]>,
    },
    /// 3-DOF spherical joint parameterized by ordered intrinsic exponentials
    /// `(frame.flex_axis, frame.lateral_axis, frame.long_axis)`.
    SphericalSwingTwist3 {
        /// Twist angle bounds `[min, max]` in radians (`-PI <= min <= max <= PI`).
        twist_rad: [f32; 2],
        /// Lateral swing narrowing factor `k ∈ [0.0, 1.0]`.
        abd_narrow_k: f32,
        /// Flexion angle (`rad`) defining `u_flex = 0.0` (must lie in `primary_rad`).
        abd_neutral_flex_rad: f32,
    },
}

/// Rig-agnostic anatomical or mechanical joint limit specification for one skeleton bone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimitSpec {
    /// Index into `Skeleton::bones()`.
    pub bone_idx: u16,
    /// Right-handed orthonormal joint frame (`long_axis × flex_axis = lateral_axis`).
    pub frame: JointFrame,
    /// Child rest orientation in the parent bone's frame (unit quaternion).
    pub neutral_offset: Quat,
    /// Axis topology and cross-axis coupling parameters.
    pub kind: JointAxisKind,
    /// Primary DOF (`q0`: flex / `axis_1`) inclusive bounds `[min, max]` in radians (`[-PI, PI]`).
    pub primary_rad: [f32; 2],
    /// Secondary DOF (`q1`: lateral / `axis_2`) inclusive bounds `[min, max]` in radians (`[-PI, PI]`).
    pub secondary_rad: [f32; 2],
    /// Preferred rest angles `[q0, q1, q2]` in radians (`[-PI, PI]`).
    pub preferred_rad: [f32; 3],
}

/// Exact analytical parent-space instantaneous rotation axes `∂R_local/∂q_k` in `f64`.
///
/// For any child-attached point `p` with parent model rotation `R_parent` and joint
/// model-space pivot `o`, the model-space instantaneous axis is
/// `a_k^(w) = R_parent * axes_parent[k]`, and `∂p/∂q_k = a_k^(w) × (p - o)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalRotationJacobian {
    /// Number of active DOFs (`1`, `2`, or `3`).
    pub dof_count: u8,
    /// Instantaneous unit rotation axes in parent-bone local frame (`[0.0; 3]` for slots `>= dof_count`).
    pub axes_parent: [[f64; 3]; 3],
}

/// Enforcement mode for a [`LinearJointCoupling`] constraint row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CouplingMode {
    /// Bilateral linear coupling (`q_dst ≈ target`).
    Hard,
    /// One-sided lower-bound tendon coupling (`q_dst >= target`, slack when `q_dst >= target`).
    UnilateralAtLeast,
    /// One-sided lower-bound tendon coupling whose stiffness smoothly decays as
    /// `override_pad` engages in contact (`w_eff = weight * (eta + (1 - eta) * (1 - alpha))`).
    UnilateralContactOverride {
        /// Index of the contact pad that overrides this coupling when engaged.
        override_pad: u16,
        /// Residual weight fraction `eta ∈ [0.0, 1.0]` retained at full engagement (`alpha = 1`).
        blocked_weight_fraction: f32,
    },
}

/// Weighted linear tendon or synergy coupling between active DOFs on a skeleton:
/// `q_dst ≈ bias_rad + sum((bone_j, slot_j) * coeff_j)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearJointCoupling {
    /// Dependent DOF `(bone_idx, dof_slot in 0..3)`.
    pub dst: (u16, u8),
    /// Constant angle offset (`rad`).
    pub bias_rad: f32,
    /// Source DOF terms `((bone_idx, dof_slot), coeff)` strictly sorted by `(bone_idx, dof_slot)`
    /// with no duplicates and no self-reference to `dst`.
    pub terms: Vec<((u16, u8), f32)>,
    /// Free-space stiffness weight (`>= 0.0`).
    pub weight: f32,
    /// Bilateral, unilateral, or contact-overridable enforcement mode.
    pub mode: CouplingMode,
}

#[inline]
fn validate_angle_range(label: &str, range: [f32; 2]) -> Result<(), Error> {
    let [lo, hi] = range;
    if !lo.is_finite() || !hi.is_finite() || !(-PI_F32 <= lo && lo <= hi && hi <= PI_F32) {
        return Err(anim_err(format!(
            "{label}=[{lo}, {hi}] must satisfy -PI <= lo <= hi <= PI"
        )));
    }
    Ok(())
}

#[inline]
fn validate_narrowing(
    label: &str,
    abd_narrow_k: f32,
    abd_neutral_flex_rad: f32,
    primary_rad: [f32; 2],
) -> Result<(), Error> {
    if !abd_narrow_k.is_finite() || !(0.0..=1.0).contains(&abd_narrow_k) {
        return Err(anim_err(format!(
            "{label}: abd_narrow_k={abd_narrow_k} must be finite and in [0.0, 1.0]"
        )));
    }
    if !abd_neutral_flex_rad.is_finite()
        || !(primary_rad[0]..=primary_rad[1]).contains(&abd_neutral_flex_rad)
    {
        return Err(anim_err(format!(
            "{label}: abd_neutral_flex_rad={abd_neutral_flex_rad} must be finite and inside primary_rad={primary_rad:?}"
        )));
    }
    Ok(())
}

#[inline]
fn normalize_f64_3(v: [f64; 3]) -> [f64; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 <= 0.0 || !l2.is_finite() {
        return [0.0, 0.0, 0.0];
    }
    let inv = 1.0 / l2.sqrt();
    [
        canonical_f64(v[0] * inv),
        canonical_f64(v[1] * inv),
        canonical_f64(v[2] * inv),
    ]
}

#[inline]
fn quat_to_f64_unit(q: Quat) -> [f64; 4] {
    let x = f64::from(q.x);
    let y = f64::from(q.y);
    let z = f64::from(q.z);
    let w = f64::from(q.w);
    let l2 = (x * x + y * y) + (z * z + w * w);
    if l2 <= 0.0 || !l2.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / l2.sqrt();
    [x * inv, y * inv, z * inv, w * inv]
}

#[inline]
fn quat_mul_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn quat_conj_f64(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline]
fn quat_rotate_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let tx = 2.0 * (q[1] * v[2] - q[2] * v[1]);
    let ty = 2.0 * (q[2] * v[0] - q[0] * v[2]);
    let tz = 2.0 * (q[0] * v[1] - q[1] * v[0]);
    [
        v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
        v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
        v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
    ]
}

#[inline]
fn quat_from_axis_angle_f64(axis: [f64; 3], angle_f32: f32) -> [f64; 4] {
    let (s, c) = dmath::sin_cos(angle_f32 * 0.5);
    let sf = f64::from(s);
    let cf = f64::from(c);
    let q = [axis[0] * sf, axis[1] * sf, axis[2] * sf, cf];
    let l2 = (q[0] * q[0] + q[1] * q[1]) + (q[2] * q[2] + q[3] * q[3]);
    let inv = 1.0 / l2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_to_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[inline]
fn wrap_pi_f32(a: f32) -> f32 {
    let mut x = f64::from(a);
    let two_pi = 2.0 * PI_F64;
    while x > PI_F64 {
        x -= two_pi;
    }
    while x < -PI_F64 {
        x += two_pi;
    }
    canon_f32(x as f32)
}

/// Computes exact Euclidean projection of 2D point `(x, y)` onto the non-empty
/// convex polygon `Box([p0, p1] × [s0, s1]) ∩ Slab(lo <= n1*x + n2*y <= hi)`.
fn project_box_slab_2d(
    x: f64,
    y: f64,
    primary: [f32; 2],
    secondary: [f32; 2],
    slab: [f32; 4],
) -> [f32; 2] {
    let p0 = f64::from(primary[0]);
    let p1 = f64::from(primary[1]);
    let s0 = f64::from(secondary[0]);
    let s1 = f64::from(secondary[1]);
    let n1 = f64::from(slab[0]);
    let n2 = f64::from(slab[1]);
    let lo = f64::from(slab[2]);
    let hi = f64::from(slab[3]);

    let val = n1 * x + n2 * y;
    if (p0..=p1).contains(&x) && (s0..=s1).contains(&y) && (lo..=hi).contains(&val) {
        return [canon_f32(x as f32), canon_f32(y as f32)];
    }

    let mut best_d2 = f64::INFINITY;
    let mut best = [0.0_f64, 0.0_f64];

    let mut consider = |cx: f64, cy: f64| {
        let dx = cx - x;
        let dy = cy - y;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = [cx, cy];
        }
    };

    // Helper: clip scalar interval `[a_lo, a_hi]` by `rhs_lo <= coeff * t <= rhs_hi`.
    let clip_1d = |mut a_lo: f64,
                   mut a_hi: f64,
                   coeff: f64,
                   rhs_lo: f64,
                   rhs_hi: f64|
     -> Option<(f64, f64)> {
        if coeff.abs() <= 1e-15 {
            if rhs_lo <= 1e-12 && -1e-12 <= rhs_hi {
                Some((a_lo, a_hi))
            } else {
                None
            }
        } else {
            let t0 = rhs_lo / coeff;
            let t1 = rhs_hi / coeff;
            let (c_lo, c_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            a_lo = max_f64(a_lo, c_lo);
            a_hi = min_f64(a_hi, c_hi);
            if a_lo <= a_hi + 1e-12 {
                let mid = 0.5 * (a_lo + a_hi);
                if a_lo > a_hi {
                    Some((mid, mid))
                } else {
                    Some((a_lo, a_hi))
                }
            } else {
                None
            }
        }
    };

    // 1–2. Horizontal box edges `y = s0` and `y = s1`.
    for ey in [s0, s1] {
        if let Some((x_lo, x_hi)) = clip_1d(p0, p1, n1, lo - n2 * ey, hi - n2 * ey) {
            consider(clamp_f64(x, x_lo, x_hi), ey);
        }
    }

    // 3–4. Vertical box edges `x = p0` and `x = p1`.
    for ex in [p0, p1] {
        if let Some((y_lo, y_hi)) = clip_1d(s0, s1, n2, lo - n1 * ex, hi - n1 * ex) {
            consider(ex, clamp_f64(y, y_lo, y_hi));
        }
    }

    // 5–6. Slab boundary lines `n1*x + n2*y = c` for `c in {lo, hi}` clipped to Box.
    let n2_sq = n1 * n1 + n2 * n2;
    if n2_sq > 1e-12 {
        let inv_n = 1.0 / n2_sq.sqrt();
        // Unit tangent direction along line `n1*x + n2*y = c`.
        let dx = -n2 * inv_n;
        let dy = n1 * inv_n;
        for c in [lo, hi] {
            let bx = n1 * c / n2_sq;
            let by = n2 * c / n2_sq;
            if let Some((t_lo_x, t_hi_x)) = clip_1d(-1e12, 1e12, dx, p0 - bx, p1 - bx)
                && let Some((t_lo, t_hi)) = clip_1d(t_lo_x, t_hi_x, dy, s0 - by, s1 - by)
            {
                let t_proj = (x - bx) * dx + (y - by) * dy;
                let t_clamped = clamp_f64(t_proj, t_lo, t_hi);
                consider(bx + t_clamped * dx, by + t_clamped * dy);
            }
        }
    }

    // Defensive fallback for razor-thin tangent intersections: pick the box corner
    // with minimum slab violation (breaking ties by closest Euclidean distance).
    if !best_d2.is_finite() {
        let mut best_viol = f64::INFINITY;
        for &cx in &[p0, p1] {
            for &cy in &[s0, s1] {
                let v = n1 * cx + n2 * cy;
                let viol = if v < lo {
                    lo - v
                } else if v > hi {
                    v - hi
                } else {
                    0.0
                };
                let d2 = (cx - x) * (cx - x) + (cy - y) * (cy - y);
                if viol < best_viol || (viol == best_viol && d2 < best_d2) {
                    best_viol = viol;
                    best_d2 = d2;
                    best = [cx, cy];
                }
            }
        }
    }

    // Final box clamp ensures zero 1-ULP overshoot outside the axis-aligned box after
    // f64 -> f32 cast (the diagonal slab bound holds to within <= 1 ULP of f32).
    let q0 = dmath::clamp(best[0] as f32, primary[0], primary[1]);
    let q1 = dmath::clamp(best[1] as f32, secondary[0], secondary[1]);
    [canon_f32(q0), canon_f32(q1)]
}

/// Expresses relative rotation `r_rel` as a 3×3 rotation matrix in the right-handed
/// orthonormal joint basis `(e0 = flex, e1 = lateral, e2 = long)`.
fn rot_matrix_in_joint_basis(r_rel: Quat, e0: Vec3, e1: Vec3, e2: Vec3) -> [[f32; 3]; 3] {
    // Columns of R_rel applied to basis vectors e0, e1, e2, then projected onto (e0, e1, e2).
    let basis = [e0, e1, e2];
    let mut m = [[0.0_f32; 3]; 3];
    for col in 0..3 {
        let rotated = scrim_math::spatial::quat_rotate_vec3(r_rel, basis[col]);
        for row in 0..3 {
            m[row][col] = vec3_dot(basis[row], rotated);
        }
    }
    m
}

impl JointLimitSpec {
    /// Number of active rotational DOFs for this joint (`1`, `2`, or `3`).
    #[inline]
    pub const fn dof_count(&self) -> u8 {
        match self.kind {
            JointAxisKind::Hinge1 => 1,
            JointAxisKind::Condyloid2 { .. } | JointAxisKind::ObliqueSaddle2 { .. } => 2,
            JointAxisKind::SphericalSwingTwist3 { .. } => 3,
        }
    }

    /// Validates all bone bounds, right-handed orthonormal joint frame, unit
    /// `neutral_offset`, angle bounds, obliquity, and non-empty `Box ∩ Slab` feasibility.
    pub fn validate(&self, bone_count: usize) -> Result<(), Error> {
        if (self.bone_idx as usize) >= bone_count {
            return Err(anim_err(format!(
                "JointLimitSpec: bone_idx={} out of bounds for skeleton with {bone_count} bones",
                self.bone_idx
            )));
        }

        let JointFrame {
            long_axis: a,
            flex_axis: b,
            lateral_axis: c,
        } = self.frame;
        if ![a, b, c]
            .into_iter()
            .all(|v| v.is_finite() && (vec3_dot(v, v) - 1.0).abs() <= 1e-4)
            || vec3_dot(a, b).abs() > 1e-4
            || vec3_len(vec3_cross(a, b) - c) > 1e-4
        {
            return Err(anim_err(format!(
                "JointLimitSpec bone {}: frame axes must form a right-handed orthonormal basis",
                self.bone_idx
            )));
        }

        let n = self.neutral_offset;
        if !n.x.is_finite()
            || !n.y.is_finite()
            || !n.z.is_finite()
            || !n.w.is_finite()
            || !is_normalized4(n)
        {
            return Err(anim_err(format!(
                "JointLimitSpec bone {}: neutral_offset={n:?} must be a finite unit quaternion",
                self.bone_idx
            )));
        }

        validate_angle_range("JointLimitSpec.primary_rad", self.primary_rad)?;
        validate_angle_range("JointLimitSpec.secondary_rad", self.secondary_rad)?;
        for (slot, &pref) in self.preferred_rad.iter().enumerate() {
            if !pref.is_finite() || !(-PI_F32..=PI_F32).contains(&pref) {
                return Err(anim_err(format!(
                    "JointLimitSpec bone {}: preferred_rad[{slot}]={pref} must be finite and in [-PI, PI]",
                    self.bone_idx
                )));
            }
        }

        match self.kind {
            JointAxisKind::Hinge1 => {}
            JointAxisKind::Condyloid2 {
                abd_narrow_k,
                abd_neutral_flex_rad,
            } => {
                validate_narrowing(
                    "JointAxisKind::Condyloid2",
                    abd_narrow_k,
                    abd_neutral_flex_rad,
                    self.primary_rad,
                )?;
            }
            JointAxisKind::ObliqueSaddle2 {
                axis_1,
                axis_2,
                diag_slab,
            } => {
                if !axis_1.is_finite() || (vec3_dot(axis_1, axis_1) - 1.0).abs() > 1e-4 {
                    return Err(anim_err(format!(
                        "JointLimitSpec bone {}: ObliqueSaddle2.axis_1={axis_1:?} must be a finite unit vector",
                        self.bone_idx
                    )));
                }
                if !axis_2.is_finite() || (vec3_dot(axis_2, axis_2) - 1.0).abs() > 1e-4 {
                    return Err(anim_err(format!(
                        "JointLimitSpec bone {}: ObliqueSaddle2.axis_2={axis_2:?} must be a finite unit vector",
                        self.bone_idx
                    )));
                }
                let cos_gamma = vec3_dot(axis_1, axis_2).abs();
                if cos_gamma > OBLIQUE_MAX_ABS_DOT {
                    return Err(anim_err(format!(
                        "JointLimitSpec bone {}: ObliqueSaddle2 axes are too collinear (|dot|={cos_gamma} > {OBLIQUE_MAX_ABS_DOT})",
                        self.bone_idx
                    )));
                }
                if let Some([n1, n2, lo, hi]) = diag_slab {
                    if !n1.is_finite() || !n2.is_finite() || !lo.is_finite() || !hi.is_finite() {
                        return Err(anim_err(format!(
                            "JointLimitSpec bone {}: diag_slab=[{n1}, {n2}, {lo}, {hi}] must be finite",
                            self.bone_idx
                        )));
                    }
                    let n_sq = f64::from(n1) * f64::from(n1) + f64::from(n2) * f64::from(n2);
                    if n_sq <= 1e-6 {
                        return Err(anim_err(format!(
                            "JointLimitSpec bone {}: diag_slab normal ({n1}, {n2}) must satisfy n1^2 + n2^2 > 1e-6",
                            self.bone_idx
                        )));
                    }
                    if lo > hi {
                        return Err(anim_err(format!(
                            "JointLimitSpec bone {}: diag_slab requires lo ({lo}) <= hi ({hi})",
                            self.bone_idx
                        )));
                    }
                    // Verify Box ∩ Slab is non-empty.
                    let p0 = f64::from(self.primary_rad[0]);
                    let p1 = f64::from(self.primary_rad[1]);
                    let s0 = f64::from(self.secondary_rad[0]);
                    let s1 = f64::from(self.secondary_rad[1]);
                    let n1f = f64::from(n1);
                    let n2f = f64::from(n2);
                    let box_min = min_f64(n1f * p0, n1f * p1) + min_f64(n2f * s0, n2f * s1);
                    let box_max = max_f64(n1f * p0, n1f * p1) + max_f64(n2f * s0, n2f * s1);
                    if f64::from(hi) < box_min || f64::from(lo) > box_max {
                        return Err(anim_err(format!(
                            "JointLimitSpec bone {}: diag_slab [{lo}, {hi}] has empty intersection with box range [{box_min}, {box_max}]",
                            self.bone_idx
                        )));
                    }
                }
            }
            JointAxisKind::SphericalSwingTwist3 {
                twist_rad,
                abd_narrow_k,
                abd_neutral_flex_rad,
            } => {
                validate_angle_range("JointAxisKind::SphericalSwingTwist3.twist_rad", twist_rad)?;
                validate_narrowing(
                    "JointAxisKind::SphericalSwingTwist3",
                    abd_narrow_k,
                    abd_neutral_flex_rad,
                    self.primary_rad,
                )?;
            }
        }

        Ok(())
    }

    /// Returns the orthonormalized `(flex, lateral, long)` unit axes matching `angle_qa`.
    #[inline]
    fn ortho_axes(&self) -> (Vec3, Vec3, Vec3) {
        let m = orthonormalized(Mat3::from_cols(
            self.frame.long_axis,
            self.frame.flex_axis,
            self.frame.lateral_axis,
        ));
        // x_axis = long, y_axis = flex, z_axis = lateral -> return (flex, lateral, long).
        (m.y_axis, m.z_axis, m.x_axis)
    }

    /// Computes flexion-narrowed secondary bounds `[sec_lo, sec_hi]` given clamped `q0`.
    ///
    /// Narrows toward `center = clamp(0.0, secondary_rad[0], secondary_rad[1])` so standard
    /// zero-containing bounds scale symmetrically (`[lo * s, hi * s]`), while offset ranges
    /// that exclude `0.0` never escape `secondary_rad`.
    #[inline]
    fn narrowed_secondary_bounds(
        &self,
        q0: f32,
        abd_narrow_k: f32,
        abd_neutral_flex_rad: f32,
    ) -> [f32; 2] {
        let denom = max_f64(
            f64::from(self.primary_rad[1]) - f64::from(abd_neutral_flex_rad),
            1e-6,
        );
        let u_flex = clamp_f64(
            (f64::from(q0) - f64::from(abd_neutral_flex_rad)) / denom,
            0.0,
            1.0,
        );
        let scale = 1.0 - f64::from(abd_narrow_k) * u_flex;
        let s_lo = f64::from(self.secondary_rad[0]);
        let s_hi = f64::from(self.secondary_rad[1]);
        let center = clamp_f64(0.0, s_lo, s_hi);
        let lo = (center + (s_lo - center) * scale) as f32;
        let hi = (center + (s_hi - center) * scale) as f32;
        [
            dmath::clamp(
                dmath::min(lo, hi),
                self.secondary_rad[0],
                self.secondary_rad[1],
            ),
            dmath::clamp(
                dmath::max(lo, hi),
                self.secondary_rad[0],
                self.secondary_rad[1],
            ),
        ]
    }

    /// Projects generalized coordinates `q = [q0, q1, q2]` onto this joint's feasible
    /// bounds, including flexion-dependent abduction narrowing and `ObliqueSaddle2`
    /// `Box ∩ Slab` projection (box bounds are exact in `f32`; diagonal slab bounds hold
    /// to within `<= 1 ULP` after `f64 -> f32` rounding). Unused DOF slots are clamped to `0.0`.
    pub fn clamp_q(&self, q: [f32; 3]) -> [f32; 3] {
        match self.kind {
            JointAxisKind::Hinge1 => [
                canon_f32(dmath::clamp(q[0], self.primary_rad[0], self.primary_rad[1])),
                0.0,
                0.0,
            ],
            JointAxisKind::Condyloid2 {
                abd_narrow_k,
                abd_neutral_flex_rad,
            } => {
                let q0 = dmath::clamp(q[0], self.primary_rad[0], self.primary_rad[1]);
                let [s_lo, s_hi] =
                    self.narrowed_secondary_bounds(q0, abd_narrow_k, abd_neutral_flex_rad);
                let q1 = dmath::clamp(q[1], s_lo, s_hi);
                [canon_f32(q0), canon_f32(q1), 0.0]
            }
            JointAxisKind::ObliqueSaddle2 { diag_slab, .. } => {
                if let Some(slab) = diag_slab {
                    let [q0, q1] = project_box_slab_2d(
                        f64::from(q[0]),
                        f64::from(q[1]),
                        self.primary_rad,
                        self.secondary_rad,
                        slab,
                    );
                    [q0, q1, 0.0]
                } else {
                    [
                        canon_f32(dmath::clamp(q[0], self.primary_rad[0], self.primary_rad[1])),
                        canon_f32(dmath::clamp(
                            q[1],
                            self.secondary_rad[0],
                            self.secondary_rad[1],
                        )),
                        0.0,
                    ]
                }
            }
            JointAxisKind::SphericalSwingTwist3 {
                twist_rad,
                abd_narrow_k,
                abd_neutral_flex_rad,
            } => {
                let q0 = dmath::clamp(q[0], self.primary_rad[0], self.primary_rad[1]);
                let [s_lo, s_hi] =
                    self.narrowed_secondary_bounds(q0, abd_narrow_k, abd_neutral_flex_rad);
                let q1 = dmath::clamp(q[1], s_lo, s_hi);
                let q2 = dmath::clamp(q[2], twist_rad[0], twist_rad[1]);
                [canon_f32(q0), canon_f32(q1), canon_f32(q2)]
            }
        }
    }

    /// Evaluates the child's local rotation `R_neutral * R_0(q0) * R_1(q1) * R_2(q2)`
    /// without pre-clamping `q` (allowing unconstrained finite-difference probes).
    pub fn eval_local_rotation(&self, q: [f32; 3]) -> Quat {
        let r_n = normalize4(self.neutral_offset);
        let r_rel = match self.kind {
            JointAxisKind::Hinge1 => {
                let (flex, _, _) = self.ortho_axes();
                quat_from_axis_angle(flex, q[0])
            }
            JointAxisKind::Condyloid2 { .. } => {
                let (flex, lateral, _) = self.ortho_axes();
                let r0 = quat_from_axis_angle(flex, q[0]);
                let r1 = quat_from_axis_angle(lateral, q[1]);
                quat_mul(r0, r1)
            }
            JointAxisKind::ObliqueSaddle2 { axis_1, axis_2, .. } => {
                let u1 = normalize_f64_3(vec3_to_f64(axis_1));
                let u2 = normalize_f64_3(vec3_to_f64(axis_2));
                let r0 =
                    quat_from_axis_angle(Vec3::new(u1[0] as f32, u1[1] as f32, u1[2] as f32), q[0]);
                let r1 =
                    quat_from_axis_angle(Vec3::new(u2[0] as f32, u2[1] as f32, u2[2] as f32), q[1]);
                quat_mul(r0, r1)
            }
            JointAxisKind::SphericalSwingTwist3 { .. } => {
                let (flex, lateral, long) = self.ortho_axes();
                let r0 = quat_from_axis_angle(flex, q[0]);
                let r1 = quat_from_axis_angle(lateral, q[1]);
                let r2 = quat_from_axis_angle(long, q[2]);
                quat_mul(quat_mul(r0, r1), r2)
            }
        };
        canon_quat(normalize4(quat_mul(r_n, r_rel)))
    }

    /// Computes exact analytical parent-space instantaneous rotation axes `∂R_local/∂q_k`
    /// in `f64` for `k ∈ 0..self.dof_count()`.
    pub fn local_rotation_jacobian(&self, q: [f32; 3]) -> LocalRotationJacobian {
        let qn = quat_to_f64_unit(self.neutral_offset);
        match self.kind {
            JointAxisKind::Hinge1 => {
                let (flex, _, _) = self.ortho_axes();
                let u0 = normalize_f64_3(vec3_to_f64(flex));
                let a0 = normalize_f64_3(quat_rotate_f64(qn, u0));
                LocalRotationJacobian {
                    dof_count: 1,
                    axes_parent: [a0, [0.0; 3], [0.0; 3]],
                }
            }
            JointAxisKind::Condyloid2 { .. } => {
                let (flex, lateral, _) = self.ortho_axes();
                let u0 = normalize_f64_3(vec3_to_f64(flex));
                let u1 = normalize_f64_3(vec3_to_f64(lateral));
                let r0 = quat_from_axis_angle_f64(u0, q[0]);
                let a0 = normalize_f64_3(quat_rotate_f64(qn, u0));
                let a1 = normalize_f64_3(quat_rotate_f64(quat_mul_f64(qn, r0), u1));
                LocalRotationJacobian {
                    dof_count: 2,
                    axes_parent: [a0, a1, [0.0; 3]],
                }
            }
            JointAxisKind::ObliqueSaddle2 { axis_1, axis_2, .. } => {
                let u0 = normalize_f64_3(vec3_to_f64(axis_1));
                let u1 = normalize_f64_3(vec3_to_f64(axis_2));
                let r0 = quat_from_axis_angle_f64(u0, q[0]);
                let a0 = normalize_f64_3(quat_rotate_f64(qn, u0));
                let a1 = normalize_f64_3(quat_rotate_f64(quat_mul_f64(qn, r0), u1));
                LocalRotationJacobian {
                    dof_count: 2,
                    axes_parent: [a0, a1, [0.0; 3]],
                }
            }
            JointAxisKind::SphericalSwingTwist3 { .. } => {
                let (flex, lateral, long) = self.ortho_axes();
                let u0 = normalize_f64_3(vec3_to_f64(flex));
                let u1 = normalize_f64_3(vec3_to_f64(lateral));
                let u2 = normalize_f64_3(vec3_to_f64(long));
                let r0 = quat_from_axis_angle_f64(u0, q[0]);
                let r1 = quat_from_axis_angle_f64(u1, q[1]);
                let qn_r0 = quat_mul_f64(qn, r0);
                let qn_r0_r1 = quat_mul_f64(qn_r0, r1);
                let a0 = normalize_f64_3(quat_rotate_f64(qn, u0));
                let a1 = normalize_f64_3(quat_rotate_f64(qn_r0, u1));
                let a2 = normalize_f64_3(quat_rotate_f64(qn_r0_r1, u2));
                LocalRotationJacobian {
                    dof_count: 3,
                    axes_parent: [a0, a1, a2],
                }
            }
        }
    }

    /// Projects an arbitrary child local rotation `local_rot` onto this joint's
    /// parameterization and feasible limits, returning `(q_clamped, eval_local_rotation(q_clamped))`.
    pub fn project_local_rotation(&self, local_rot: Quat) -> Result<([f32; 3], Quat), Error> {
        if !local_rot.x.is_finite()
            || !local_rot.y.is_finite()
            || !local_rot.z.is_finite()
            || !local_rot.w.is_finite()
        {
            return Err(anim_err(format!(
                "project_local_rotation bone {}: local_rot={local_rot:?} must be finite",
                self.bone_idx
            )));
        }
        let l2 = dot4(local_rot, local_rot);
        if !l2.is_finite() || l2 < 1e-6 {
            return Err(anim_err(format!(
                "project_local_rotation bone {}: local_rot={local_rot:?} has degenerate zero length",
                self.bone_idx
            )));
        }
        let target = normalize4(local_rot);
        let r_n = normalize4(self.neutral_offset);
        let mut r_rel = normalize4(quat_mul(quat_conjugate(r_n), target));
        if r_rel.w < 0.0 {
            r_rel = Quat::from_xyzw(-r_rel.x, -r_rel.y, -r_rel.z, -r_rel.w);
        }

        let pick_best = |candidates: &[[f32; 3]]| -> ([f32; 3], Quat) {
            let mut best_q = self.clamp_q(candidates[0]);
            let mut best_rot = self.eval_local_rotation(best_q);
            let mut best_score = dot4(best_rot, target).abs();
            for &cand in &candidates[1..] {
                let q_c = self.clamp_q(cand);
                let rot_c = self.eval_local_rotation(q_c);
                let score = dot4(rot_c, target).abs();
                if score > best_score + 1e-7 {
                    best_score = score;
                    best_q = q_c;
                    best_rot = rot_c;
                }
            }
            (best_q, best_rot)
        };

        match self.kind {
            JointAxisKind::Hinge1 => {
                let (flex, _, _) = self.ortho_axes();
                let axial = vec3_dot(Vec3::new(r_rel.x, r_rel.y, r_rel.z), flex);
                let mag = dmath::hypot(axial, r_rel.w);
                let q0 = if mag > 1e-7 {
                    wrap_pi_f32(2.0 * dmath::atan2(axial, r_rel.w))
                } else {
                    self.preferred_rad[0]
                };
                let q_clamped = self.clamp_q([q0, 0.0, 0.0]);
                Ok((q_clamped, self.eval_local_rotation(q_clamped)))
            }
            JointAxisKind::Condyloid2 { .. } => {
                let (flex, lateral, long) = self.ortho_axes();
                let m = rot_matrix_in_joint_basis(r_rel, flex, lateral, long);
                // Given q0, the exact geodesic-optimal q1 maximizing tr((Rx(q0) Ry(q1))^T M) is:
                let optimal_q1 = |q0: f32| -> f32 {
                    let (s0, c0) = dmath::sin_cos(q0);
                    let num = m[0][2] + s0 * m[1][0] - c0 * m[2][0];
                    let den = m[0][0] - s0 * m[1][2] + c0 * m[2][2];
                    if dmath::hypot(num, den) > 1e-7 {
                        dmath::atan2(num, den)
                    } else {
                        0.0
                    }
                };
                // Candidate 1: from col 1 `[0, cos(q0), sin(q0)]` (singularity-free across all q1).
                let q0_a = if dmath::hypot(m[2][1], m[1][1]) > 1e-6 {
                    dmath::atan2(m[2][1], m[1][1])
                } else {
                    0.0
                };
                let cand_a = [q0_a, optimal_q1(q0_a), 0.0];
                // Candidate 2: from col 2 `[sin(q1), -sin(q0)cos(q1), cos(q0)cos(q1)]` (handles ±90° twist).
                let q0_b = if dmath::hypot(m[1][2], m[2][2]) > 1e-6 {
                    dmath::atan2(-m[1][2], m[2][2])
                } else {
                    0.0
                };
                let cand_b = [q0_b, optimal_q1(q0_b), 0.0];
                Ok(pick_best(&[cand_a, cand_b]))
            }
            JointAxisKind::ObliqueSaddle2 { axis_1, axis_2, .. } => {
                let u0 = normalize_f64_3(vec3_to_f64(axis_1));
                let u1 = normalize_f64_3(vec3_to_f64(axis_2));
                let q_target = quat_to_f64_unit(r_rel);

                // Fixed-iteration damped 2×2 Gauss–Newton on SO(3) from two deterministic seeds.
                let solve_gn = |init: [f32; 2]| -> [f32; 3] {
                    let mut q0 = f64::from(init[0]);
                    let mut q1 = f64::from(init[1]);
                    const GN_ITERS: usize = 8;
                    const DAMP: f64 = 1e-6;
                    for _ in 0..GN_ITERS {
                        let r0 = quat_from_axis_angle_f64(u0, q0 as f32);
                        let r1 = quat_from_axis_angle_f64(u1, q1 as f32);
                        let r_cur = quat_mul_f64(r0, r1);
                        let mut dr = quat_mul_f64(q_target, quat_conj_f64(r_cur));
                        if dr[3] < 0.0 {
                            dr = [-dr[0], -dr[1], -dr[2], -dr[3]];
                        }
                        let sin_half = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                        let e_rot = if sin_half > 1e-12 {
                            let theta =
                                2.0 * f64::from(dmath::atan2(sin_half as f32, dr[3] as f32));
                            let s = theta / sin_half;
                            [dr[0] * s, dr[1] * s, dr[2] * s]
                        } else {
                            [2.0 * dr[0], 2.0 * dr[1], 2.0 * dr[2]]
                        };

                        let a0 = u0;
                        let a1 = normalize_f64_3(quat_rotate_f64(r0, u1));
                        let h00 = dot3_f64(a0, a0) + DAMP;
                        let h01 = dot3_f64(a0, a1);
                        let h11 = dot3_f64(a1, a1) + DAMP;
                        let g0 = dot3_f64(a0, e_rot);
                        let g1 = dot3_f64(a1, e_rot);
                        let det = h00 * h11 - h01 * h01;
                        if det <= 1e-12 {
                            break;
                        }
                        let dq0 = clamp_f64((h11 * g0 - h01 * g1) / det, -1.0, 1.0);
                        let dq1 = clamp_f64((h00 * g1 - h01 * g0) / det, -1.0, 1.0);
                        q0 = f64::from(wrap_pi_f32((q0 + dq0) as f32));
                        q1 = f64::from(wrap_pi_f32((q1 + dq1) as f32));
                    }
                    [q0 as f32, q1 as f32, 0.0]
                };

                let cand_zero = solve_gn([0.0, 0.0]);
                let cand_pref = solve_gn([self.preferred_rad[0], self.preferred_rad[1]]);
                Ok(pick_best(&[cand_zero, cand_pref]))
            }
            JointAxisKind::SphericalSwingTwist3 { .. } => {
                let (flex, lateral, long) = self.ortho_axes();
                let m = rot_matrix_in_joint_basis(r_rel, flex, lateral, long);
                let sin_q1 = dmath::clamp(m[0][2], -1.0, 1.0);
                if sin_q1.abs() >= 0.9999 {
                    // Gimbal singularity fallback: deterministically hold q2 = 0.
                    let q1 = if sin_q1 >= 0.0 {
                        std::f32::consts::FRAC_PI_2
                    } else {
                        -std::f32::consts::FRAC_PI_2
                    };
                    let q0 = dmath::atan2(m[2][1], m[1][1]);
                    let q_clamped = self.clamp_q([q0, q1, 0.0]);
                    Ok((q_clamped, self.eval_local_rotation(q_clamped)))
                } else {
                    let q1_a = dmath::asin_clamped(sin_q1);
                    let q0_a = dmath::atan2(-m[1][2], m[2][2]);
                    let q2_a = dmath::atan2(-m[0][1], m[0][0]);
                    let cand_a = [q0_a, q1_a, q2_a];
                    // Equivalent second Euler branch (recovers exact angles when |q1| > PI/2).
                    let cand_b = [
                        wrap_pi_f32(q0_a + PI_F32),
                        wrap_pi_f32(PI_F32 - q1_a),
                        wrap_pi_f32(q2_a + PI_F32),
                    ];
                    Ok(pick_best(&[cand_a, cand_b]))
                }
            }
        }
    }
}

/// Validates a set of joint limits and linear couplings for a skeleton with `bone_count`
/// bones, returning the deterministic `(bone_idx, dof_slot) -> flat_q_index` map.
pub fn validate_coupling_system(
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    bone_count: usize,
) -> Result<BTreeMap<(u16, u8), usize>, Error> {
    let mut seen_bones = BTreeSet::new();
    let mut dof_map = BTreeMap::new();
    let mut next_dof = 0usize;

    for spec in specs {
        spec.validate(bone_count)?;
        if !seen_bones.insert(spec.bone_idx) {
            return Err(anim_err(format!(
                "validate_coupling_system: duplicate JointLimitSpec for bone_idx={}",
                spec.bone_idx
            )));
        }
        let count = spec.dof_count();
        if next_dof + (count as usize) > MAX_ACTIVE_DOFS {
            return Err(anim_err(format!(
                "validate_coupling_system: total active DOFs exceeds MAX_ACTIVE_DOFS ({MAX_ACTIVE_DOFS})"
            )));
        }
        for slot in 0..count {
            dof_map.insert((spec.bone_idx, slot), next_dof);
            next_dof += 1;
        }
    }

    if couplings.len() > MAX_COUPLING_ROWS {
        return Err(anim_err(format!(
            "validate_coupling_system: {} coupling rows exceeds MAX_COUPLING_ROWS ({MAX_COUPLING_ROWS})",
            couplings.len()
        )));
    }

    for (row_idx, c) in couplings.iter().enumerate() {
        if !dof_map.contains_key(&c.dst) {
            return Err(anim_err(format!(
                "validate_coupling_system: coupling[{row_idx}] dst={:?} is not an active DOF",
                c.dst
            )));
        }
        if !c.bias_rad.is_finite() {
            return Err(anim_err(format!(
                "validate_coupling_system: coupling[{row_idx}] bias_rad={} must be finite",
                c.bias_rad
            )));
        }
        if !c.weight.is_finite() || c.weight < 0.0 {
            return Err(anim_err(format!(
                "validate_coupling_system: coupling[{row_idx}] weight={} must be finite and >= 0.0",
                c.weight
            )));
        }
        if let CouplingMode::UnilateralContactOverride {
            blocked_weight_fraction,
            ..
        } = c.mode
            && (!blocked_weight_fraction.is_finite()
                || !(0.0..=1.0).contains(&blocked_weight_fraction))
        {
            return Err(anim_err(format!(
                "validate_coupling_system: coupling[{row_idx}] blocked_weight_fraction={blocked_weight_fraction} must be finite and in [0.0, 1.0]"
            )));
        }
        if c.terms.len() > MAX_ACTIVE_DOFS {
            return Err(anim_err(format!(
                "validate_coupling_system: coupling[{row_idx}] has {} terms (max {MAX_ACTIVE_DOFS})",
                c.terms.len()
            )));
        }
        let mut prev_key: Option<(u16, u8)> = None;
        for &(key, coeff) in &c.terms {
            if let Some(prev) = prev_key
                && key <= prev
            {
                return Err(anim_err(format!(
                    "validate_coupling_system: coupling[{row_idx}] terms must be strictly sorted and unique (got {key:?} after {prev:?})"
                )));
            }
            if key == c.dst {
                return Err(anim_err(format!(
                    "validate_coupling_system: coupling[{row_idx}] cannot self-reference dst={:?}",
                    c.dst
                )));
            }
            if !dof_map.contains_key(&key) {
                return Err(anim_err(format!(
                    "validate_coupling_system: coupling[{row_idx}] term key={key:?} is not an active DOF"
                )));
            }
            if !coeff.is_finite() {
                return Err(anim_err(format!(
                    "validate_coupling_system: coupling[{row_idx}] term {key:?} coeff={coeff} must be finite"
                )));
            }
            prev_key = Some(key);
        }
    }

    Ok(dof_map)
}

/// Applies joint limit clamping and linear couplings to flat generalized coordinates `q`
/// via 4 fixed deterministic Gauss–Seidel passes (re-clamping to joint limits after each pass).
///
/// Passing an empty `couplings` slice (`&[]`) is explicitly supported and performs pure
/// per-joint limit projection across the packed variable-width coordinate slice — including
/// flexion-dependent secondary abduction narrowing (`JointAxisKind::Condyloid2`) and convex
/// `Box ∩ Slab` projection (`JointAxisKind::ObliqueSaddle2`) — without cross-joint couplings.
/// Note that [`CouplingMode::UnilateralContactOverride`] rows have no pad-engagement input
/// here and are therefore enforced as unblocked [`CouplingMode::UnilateralAtLeast`].
///
/// To also unpack projected `q` directly into bone rotations and forward kinematics without
/// running IK or contact fitting, see [`apply_q_to_pose`].
///
/// Atomic on error: if validation fails, `q` is not modified.
pub fn apply_couplings_q(
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    bone_count: usize,
    q: &mut [f32],
) -> Result<(), Error> {
    let dof_map = validate_coupling_system(specs, couplings, bone_count)?;
    if q.len() != dof_map.len() {
        return Err(anim_err(format!(
            "apply_couplings_q: q.len()={} does not match total active DOFs ({})",
            q.len(),
            dof_map.len()
        )));
    }
    for (idx, &val) in q.iter().enumerate() {
        if !val.is_finite() {
            return Err(anim_err(format!(
                "apply_couplings_q: q[{idx}]={val} must be finite"
            )));
        }
    }

    let mut work = q.to_vec();
    const PASSES: usize = 4;

    let clamp_all = |buf: &mut [f32]| {
        let mut offset = 0usize;
        for spec in specs {
            let n = spec.dof_count() as usize;
            let mut local = [0.0_f32; 3];
            local[..n].copy_from_slice(&buf[offset..offset + n]);
            let clamped = spec.clamp_q(local);
            buf[offset..offset + n].copy_from_slice(&clamped[..n]);
            offset += n;
        }
    };

    for _ in 0..PASSES {
        for c in couplings {
            if c.weight <= 0.0 {
                continue;
            }
            let dst_idx = dof_map[&c.dst];
            let mut target = f64::from(c.bias_rad);
            for &(key, coeff) in &c.terms {
                let src_idx = dof_map[&key];
                target += f64::from(coeff) * f64::from(work[src_idx]);
            }
            match c.mode {
                CouplingMode::Hard => {
                    work[dst_idx] = canon_f32(target as f32);
                }
                CouplingMode::UnilateralAtLeast
                | CouplingMode::UnilateralContactOverride { .. } => {
                    if f64::from(work[dst_idx]) < target {
                        work[dst_idx] = canon_f32(target as f32);
                    }
                }
            }
        }
        clamp_all(&mut work);
    }

    q.copy_from_slice(&work);
    Ok(())
}

/// Shared internal helper writing pre-validated packed joint coordinates `q` into
/// `local_pose` bone rotations (preserving untouched bones and all translations/scales)
/// and updating `model_pose` via forward kinematics.
pub(crate) fn write_q_to_pose_unchecked(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    q: &mut [f32],
    local_pose: &mut LocalPose,
    model_pose: &mut ModelPose,
    clamp: bool,
) {
    let mut offset = 0usize;
    for spec in specs {
        let n = spec.dof_count() as usize;
        let mut local = [0.0_f32; 3];
        local[..n].copy_from_slice(&q[offset..offset + n]);
        let used = if clamp { spec.clamp_q(local) } else { local };
        if clamp {
            q[offset..offset + n].copy_from_slice(&used[..n]);
        }
        local_pose.bones[spec.bone_idx as usize].rotation = spec.eval_local_rotation(used);
        offset += n;
    }
    skeleton.eval_model_pose(local_pose, model_pose);
}

/// Projects a packed generalized-coordinate slice `q` through joint limits and optional
/// linear couplings, writes the resulting bone rotations into `local_pose`, and evaluates
/// forward kinematics into `model_pose` without running IK or contact fitting.
///
/// Designed for deterministic playback of recorded or blended motor trajectories:
/// - Pass `couplings = &[]` (same empty-coupling projection mode supported by
///   [`apply_couplings_q`]) when only per-joint bounds (including flexion-dependent
///   `Condyloid2` splay narrowing and `ObliqueSaddle2` slabs) are needed.
/// - Non-empty `couplings` follow [`apply_couplings_q`] semantics (including treating
///   [`CouplingMode::UnilateralContactOverride`] as unblocked
///   [`CouplingMode::UnilateralAtLeast`] when no pad-engagement state is supplied).
/// - Untouched bones keep their exact existing `local_pose` [`crate::Trs`], and **all**
///   bone translations and scales (including non-uniform positive scales) are preserved.
/// - **Strictly atomic on error:** validates `local_pose` length/transforms, `specs`,
///   `couplings`, `q.len()`, and finiteness before mutating `q`, `local_pose`, or
///   `model_pose`.
pub fn apply_q_to_pose(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    q: &mut [f32],
    local_pose: &mut LocalPose,
    model_pose: &mut ModelPose,
) -> Result<(), Error> {
    let bone_count = skeleton.bone_count();
    if local_pose.bones.len() != bone_count {
        return Err(anim_err(format!(
            "apply_q_to_pose: local_pose has {} bones, skeleton has {bone_count}",
            local_pose.bones.len()
        )));
    }
    for (idx, trs) in local_pose.bones.iter().enumerate() {
        let _ = trs.validated(&format!("apply_q_to_pose local_pose.bones[{idx}]"))?;
    }

    // Atomically validates specs, couplings, q.len(), and finiteness before mutating q.
    apply_couplings_q(specs, couplings, bone_count, q)?;
    write_q_to_pose_unchecked(skeleton, specs, q, local_pose, model_pose, false);
    Ok(())
}

/// Evaluates the signed coupling residual `r = q_dst - (bias + sum(coeff_j * q_j))`
/// and effective stiffness weight `w_eff` in `f64`, applying unilateral slack and
/// smooth contact-pad override decay for coupled optimizers.
pub fn coupling_residual_and_weight(
    coupling: &LinearJointCoupling,
    dof_map: &BTreeMap<(u16, u8), usize>,
    q: &[f32],
    pad_engagement: &[f32],
) -> Result<(f64, f64), Error> {
    if !coupling.bias_rad.is_finite() {
        return Err(anim_err(format!(
            "coupling_residual_and_weight: bias_rad={} must be finite",
            coupling.bias_rad
        )));
    }
    if !coupling.weight.is_finite() || coupling.weight < 0.0 {
        return Err(anim_err(format!(
            "coupling_residual_and_weight: weight={} must be finite and >= 0.0",
            coupling.weight
        )));
    }
    let &dst_idx = dof_map.get(&coupling.dst).ok_or_else(|| {
        anim_err(format!(
            "coupling_residual_and_weight: dst={:?} missing from dof_map",
            coupling.dst
        ))
    })?;
    let q_dst = *q.get(dst_idx).ok_or_else(|| {
        anim_err(format!(
            "coupling_residual_and_weight: dst index {dst_idx} out of bounds for q.len()={}",
            q.len()
        ))
    })?;
    if !q_dst.is_finite() {
        return Err(anim_err(format!(
            "coupling_residual_and_weight: q[{dst_idx}]={q_dst} must be finite"
        )));
    }

    let mut target = f64::from(coupling.bias_rad);
    for &(key, coeff) in &coupling.terms {
        if !coeff.is_finite() {
            return Err(anim_err(format!(
                "coupling_residual_and_weight: term {key:?} coeff={coeff} must be finite"
            )));
        }
        let &src_idx = dof_map.get(&key).ok_or_else(|| {
            anim_err(format!(
                "coupling_residual_and_weight: term {key:?} missing from dof_map"
            ))
        })?;
        let q_src = *q.get(src_idx).ok_or_else(|| {
            anim_err(format!(
                "coupling_residual_and_weight: src index {src_idx} out of bounds for q.len()={}",
                q.len()
            ))
        })?;
        if !q_src.is_finite() {
            return Err(anim_err(format!(
                "coupling_residual_and_weight: q[{src_idx}]={q_src} must be finite"
            )));
        }
        target += f64::from(coeff) * f64::from(q_src);
    }

    let residual = f64::from(q_dst) - target;
    let w_free = f64::from(coupling.weight);
    let w_eff = match coupling.mode {
        CouplingMode::Hard => w_free,
        CouplingMode::UnilateralAtLeast => {
            if residual < 0.0 {
                w_free
            } else {
                0.0
            }
        }
        CouplingMode::UnilateralContactOverride {
            override_pad,
            blocked_weight_fraction,
        } => {
            if !blocked_weight_fraction.is_finite()
                || !(0.0..=1.0).contains(&blocked_weight_fraction)
            {
                return Err(anim_err(format!(
                    "coupling_residual_and_weight: blocked_weight_fraction={blocked_weight_fraction} must be finite and in [0.0, 1.0]"
                )));
            }
            let alpha_f32 = *pad_engagement.get(override_pad as usize).ok_or_else(|| {
                anim_err(format!(
                    "coupling_residual_and_weight: override_pad={override_pad} out of bounds for pad_engagement.len()={}",
                    pad_engagement.len()
                ))
            })?;
            if !alpha_f32.is_finite() || !(0.0..=1.0).contains(&alpha_f32) {
                return Err(anim_err(format!(
                    "coupling_residual_and_weight: pad_engagement[{override_pad}]={alpha_f32} must be finite and in [0.0, 1.0]"
                )));
            }
            if residual < 0.0 {
                let eta = f64::from(blocked_weight_fraction);
                let alpha = f64::from(alpha_f32);
                w_free * (eta + (1.0 - eta) * (1.0 - alpha))
            } else {
                0.0
            }
        }
    };

    Ok((canonical_f64(residual), canonical_f64(w_eff)))
}
