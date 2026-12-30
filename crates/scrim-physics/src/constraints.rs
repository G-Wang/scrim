//! Deterministic `f64` distance, rope/tether, rod/strut, and 3-DOF ball-socket pin constraints,
//! plus the opt-in hash-invisible [`ConstraintTrace`] observer (`Issue #240`).
//!
//! All constraint solver math runs in IEEE-754 `f64` (`+`, `-`, `*`, `/`, scalar `sqrt`) using
//! [`scrim_math::dmath`] for `min`/`max` comparisons so constraint impulses, Cholesky pin solves,
//! and ill-conditioned fallbacks agree bit-for-bit across `x86_64`, `arm64`, `macos-arm64`, and
//! `windows-x86_64`.

use crate::angular::{
    ZERO_MAT3, add3, canon_f32, cross3, dot3, len3, mat3_mul_vec3, point_velocity_f64,
    quat_rotate_f64, scale3, sub3, tangent_basis_f64, v3_to_f64,
};
use crate::physics_err;
use crate::trace::canon_vec3_zero;
use scrim_core::glam::Vec3;
use scrim_core::{Entity, Error, Sim, reflect, reflect_enum};
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use std::cell::{Ref, RefMut};
use std::collections::VecDeque;

/// Default maximum number of buffered [`ConstraintSample`] records retained by
/// [`ConstraintTrace`] before oldest entries are evicted.
pub const MAX_CONSTRAINT_TRACE_SAMPLES: usize = 65_536;

/// Maximum allowed square-root spectral condition bound (`sqrt(κ_2(K))`) for the 3-DOF pin
/// Delassus solve (`PIN_CONDITION_LIMIT^2 = 1e14`).
///
/// `cholesky_solve_3x3` scales `K_hat = K / max_diag(K)` and enforces both the relative
/// Schur-complement pivot guard (`d_i > kh_ii * 1e-12`) and the universal Frobenius spectral upper
/// bound `tr(K_hat) * ||L_hat^{-1}||_F^2 <= PIN_CONDITION_LIMIT^2` (which satisfies
/// `κ_2(K) <= tr(K_hat) * ||L_hat^{-1}||_F^2 <= 9 * κ_2(K)` for every 3×3 SPD matrix). The 3-DOF
/// pin solver also runs a cancellation-free lever-arm Rayleigh pre-check before assembly loss.
/// Rejected or non-SPD matrices fall back deterministically to sequential decoupled 1-DOF updates
/// along an orthonormal basis.
pub const PIN_CONDITION_LIMIT: f64 = 1.0e7;

/// Upper bound (`N`) on [`DistanceConstraint::last_tension`].
pub const MAX_CONSTRAINT_TENSION: f32 = 1_000_000_000.0;

#[inline]
fn vec3_in_range(v: Vec3, lo: f32, hi: f32) -> bool {
    v.is_finite()
        && (lo..=hi).contains(&v.x)
        && (lo..=hi).contains(&v.y)
        && (lo..=hi).contains(&v.z)
}

#[inline]
fn check_vec3_range(owner: Entity, field: &str, v: Vec3, lo: f32, hi: f32) -> Result<(), Error> {
    if !vec3_in_range(v, lo, hi) {
        return Err(physics_err(format!(
            "entity {owner:?} DistanceConstraint {field}={v:?} must be finite and in [{lo}, {hi}]"
        )));
    }
    Ok(())
}

#[inline]
fn check_f32_range(owner: Entity, field: &str, v: f32, lo: f32, hi: f32) -> Result<(), Error> {
    if !v.is_finite() || !(lo..=hi).contains(&v) {
        return Err(physics_err(format!(
            "entity {owner:?} DistanceConstraint {field}={v} must be finite and in [{lo}, {hi}]"
        )));
    }
    Ok(())
}

reflect_enum! {
    /// Enforcement polarity for a [`DistanceConstraint`] when `target_length > 0.0`.
    ///
    /// When `target_length == 0.0`, the constraint becomes a bilateral 3-DOF ball-socket pin
    /// regardless of `mode`.
    pub enum DistanceMode {
        /// Unilateral tether/rope: resists `distance > target_length` and goes slack when shorter.
        MaxLength,
        /// Bilateral rod/strut: enforces `distance == target_length` in both tension and compression.
        FixedLength,
    }
}

reflect! {
    /// Deterministic distance, tether/rope, rod/strut, or 3-DOF ball-socket pin constraint
    /// attached to an owner entity (paired with `Transform` and `RigidBody`).
    ///
    /// When `target_entity` is `Some(target)`, the opposing anchor is attached to `target` at
    /// `target_anchor_local`; when `None`, the opposing anchor is a world point moving from
    /// `target_point` at `target_velocity`. Target length ramps linearly over the tick's substeps
    /// from `length_start` to `length_end`. When `target_length == 0.0`, the constraint solves as
    /// a coupled 3-DOF pin (with Cholesky condition guard [`PIN_CONDITION_LIMIT`] and decoupled
    /// orthonormal fallback).
    pub struct DistanceConstraint {
        /// Enables or disables enforcement for this constraint.
        pub enabled: bool = true,
        /// Unilateral (`MaxLength`) or bilateral (`FixedLength`) mode when `target_length > 0.0`.
        pub mode: DistanceMode = DistanceMode::MaxLength,
        /// Optional counterpart entity (`None` targets world-space `target_point` + `target_velocity`).
        pub target_entity: Option<Entity> = None,
        /// Anchor offset in the owner entity's local frame (`m`).
        pub anchor_local: Vec3 ["m"] [-10_000.0..=10_000.0] = Vec3::ZERO,
        /// Anchor offset in `target_entity`'s local frame (`m`; ignored when `target_entity` is `None`).
        pub target_anchor_local: Vec3 ["m"] [-10_000.0..=10_000.0] = Vec3::ZERO,
        /// World-space target anchor position at the start of the tick when `target_entity` is `None` (`m`).
        /// `physics::step` extrapolates `target_point + target_velocity * t` within each tick and does
        /// not mutate `target_point`; gameplay must advance `target_point += target_velocity * dt` per tick.
        pub target_point: Vec3 ["m"] [-10_000.0..=10_000.0] = Vec3::ZERO,
        /// Constant world-space velocity of `target_point` when `target_entity` is `None` (`m/s`).
        /// `physics::step` extrapolates `target_point + target_velocity * t` within each tick and does
        /// not mutate `target_point`; gameplay must advance `target_point += target_velocity * dt` per tick.
        pub target_velocity: Vec3 ["m/s"] [-10_000.0..=10_000.0] = Vec3::ZERO,
        /// Target distance at the start of the tick (`m`); ramps linearly to `length_end` across substeps.
        pub length_start: f32 ["m"] [0.0..=10_000.0] = 0.0,
        /// Target distance at the end of the tick (`m`); `0.0` produces a 3-DOF ball-socket pin.
        pub length_end: f32 ["m"] [0.0..=10_000.0] = 0.0,
        /// XPBD inverse stiffness (`m/N`); `0.0` solves as a rigid constraint with split-impulse velocity solving and linear position projection.
        pub compliance: f32 ["m/N"] [0.0..=1_000.0] = 0.0,
        /// Viscous damping (`N*s/m`); applied only when `compliance > 0.0` (`gamma = compliance * damping / h`).
        pub damping: f32 ["N*s/m"] [0.0..=1_000.0] = 0.0,
        /// Peak per-substep constraint force magnitude in Newtons (`N`), computed as `max_s (|J_s| / sub_dt)` over the tick's substeps (clamped to `[0.0, 1e9]`, canonicalized `-0.0 -> +0.0`), `0.0` when slack or disabled on a live tick (`dt > 0`), and unchanged when paused (`dt == 0`). Compliant (`compliance > 0`) equilibrium tension follows Hooke's law (`C / compliance`) and is substep-count invariant; rigid (`compliance == 0`) uses split-impulse velocity solving + linear `2e` position projection so steady hanging/swinging tension (`m * g`, centripetal load) stays substep-count invariant without phantom `C / sub_dt^2` initial-stretch spikes, while viscous `damping` applies only when `compliance > 0` (`gamma = compliance * damping / h`).
        pub last_tension: f32 ["N"] [0.0..=1_000_000_000.0] = 0.0,
    }
}

impl DistanceConstraint {
    /// Creates a unilateral [`DistanceMode::MaxLength`] tether/rope constraint with fixed rest `length` (`m`).
    #[must_use]
    pub fn new_max_length(length: f32) -> Self {
        Self {
            mode: DistanceMode::MaxLength,
            length_start: length,
            length_end: length,
            ..Self::default()
        }
    }

    /// Creates a bilateral [`DistanceMode::FixedLength`] rod/strut constraint with fixed rest `length` (`m`).
    #[must_use]
    pub fn new_fixed_length(length: f32) -> Self {
        Self {
            mode: DistanceMode::FixedLength,
            length_start: length,
            length_end: length,
            ..Self::default()
        }
    }

    /// Creates a 3-DOF ball-socket pin joining `anchor_local` on the owner to `target_anchor_local` on `target`.
    #[must_use]
    pub fn pin_to_entity(target: Entity, anchor_local: Vec3, target_anchor_local: Vec3) -> Self {
        Self {
            mode: DistanceMode::FixedLength,
            target_entity: Some(target),
            anchor_local,
            target_anchor_local,
            length_start: 0.0,
            length_end: 0.0,
            ..Self::default()
        }
    }

    /// Creates a 3-DOF ball-socket pin joining `anchor_local` on the owner to world-space `target_point`.
    #[must_use]
    pub fn pin_to_point(target_point: Vec3, anchor_local: Vec3) -> Self {
        Self {
            mode: DistanceMode::FixedLength,
            target_entity: None,
            anchor_local,
            target_point,
            length_start: 0.0,
            length_end: 0.0,
            ..Self::default()
        }
    }

    /// Sets `target_entity` to `Some(target)`.
    #[must_use]
    pub fn with_target_entity(mut self, target: Entity) -> Self {
        self.target_entity = Some(target);
        self
    }

    /// Clears `target_entity` and targets world-space `target_point` (`m`).
    #[must_use]
    pub fn with_target_point(mut self, target_point: Vec3) -> Self {
        self.target_entity = None;
        self.target_point = target_point;
        self
    }

    /// Sets the constant world-space velocity (`m/s`) used when `target_entity` is `None`.
    #[must_use]
    pub fn with_target_velocity(mut self, target_velocity: Vec3) -> Self {
        self.target_velocity = target_velocity;
        self
    }

    /// Sets the owner entity's local anchor offset (`m`).
    #[must_use]
    pub fn with_anchor_local(mut self, anchor_local: Vec3) -> Self {
        self.anchor_local = anchor_local;
        self
    }

    /// Sets the target entity's local anchor offset (`m`).
    #[must_use]
    pub fn with_target_anchor_local(mut self, target_anchor_local: Vec3) -> Self {
        self.target_anchor_local = target_anchor_local;
        self
    }

    /// Sets both `length_start` and `length_end` to `length` (`m`).
    #[must_use]
    pub fn with_length(mut self, length: f32) -> Self {
        self.length_start = length;
        self.length_end = length;
        self
    }

    /// Sets a linear per-tick target length ramp from `length_start` to `length_end` (`m`).
    #[must_use]
    pub fn with_length_ramp(mut self, length_start: f32, length_end: f32) -> Self {
        self.length_start = length_start;
        self.length_end = length_end;
        self
    }

    /// Sets XPBD compliance (`m/N`; `0.0` selects the rigid split-impulse path).
    #[must_use]
    pub fn with_compliance(mut self, compliance: f32) -> Self {
        self.compliance = compliance;
        self
    }

    /// Sets viscous damping (`N*s/m`; active only when `compliance > 0.0`).
    #[must_use]
    pub fn with_damping(mut self, damping: f32) -> Self {
        self.damping = damping;
        self
    }

    /// Enables or disables this constraint.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Validates all numeric fields strictly against declared `reflect!` `[lo..=hi]` bounds.
    pub fn validate(&self, owner: Entity) -> Result<(), Error> {
        check_vec3_range(
            owner,
            "anchor_local",
            self.anchor_local,
            -10_000.0,
            10_000.0,
        )?;
        check_vec3_range(
            owner,
            "target_anchor_local",
            self.target_anchor_local,
            -10_000.0,
            10_000.0,
        )?;
        check_vec3_range(
            owner,
            "target_point",
            self.target_point,
            -10_000.0,
            10_000.0,
        )?;
        check_vec3_range(
            owner,
            "target_velocity",
            self.target_velocity,
            -10_000.0,
            10_000.0,
        )?;
        check_f32_range(owner, "length_start", self.length_start, 0.0, 10_000.0)?;
        check_f32_range(owner, "length_end", self.length_end, 0.0, 10_000.0)?;
        check_f32_range(owner, "compliance", self.compliance, 0.0, 1_000.0)?;
        check_f32_range(owner, "damping", self.damping, 0.0, 1_000.0)?;
        check_f32_range(
            owner,
            "last_tension",
            self.last_tension,
            0.0,
            MAX_CONSTRAINT_TENSION,
        )?;
        Ok(())
    }
}

/// Precomputed per-substep constraint state consumed by the PGS velocity and position passes.
#[derive(Clone, Debug)]
pub(crate) struct PreparedConstraint {
    pub owner_idx: usize,
    pub target_idx: Option<usize>,
    pub owner: Entity,
    pub target: Option<Entity>,
    pub mode: DistanceMode,
    pub is_pin: bool,
    pub active: bool,
    pub used_fallback: bool,
    pub compliance: f64,
    pub target_length: f64,
    pub target_length_end: f64,
    pub target_length_vel: f64,
    pub distance: f64,
    pub dir: [f64; 3],
    pub err_vec: [f64; 3],
    pub anchor_local_a: [f64; 3],
    pub target_anchor_local_b: [f64; 3],
    pub anchor_a: [f64; 3],
    pub anchor_b: [f64; 3],
    pub anchor_b_end: [f64; 3],
    pub r_a: [f64; 3],
    pub r_b: [f64; 3],
    pub target_vel: [f64; 3],
    pub alpha_imp: f64,
    pub gamma: f64,
    pub acc_lambda_1: f64,
    pub acc_lambda_3: [f64; 3],
}

/// Solves a symmetric positive-definite 3×3 linear system `k * x = rhs` via scale-normalized
/// lower-triangular Cholesky factorization `K_hat = k / scale = L * L^T`, where
/// `scale = max(k[0][0], k[1][1], k[2][2])`.
///
/// Returns `None` if any diagonal entry is non-positive or non-finite, if any off-diagonal or
/// `rhs` entry is non-finite, if off-diagonal cancellation reduces a Schur-complement pivot to
/// `d_i <= kh_ii * 1e-12`, if the universal Frobenius spectral upper bound
/// `tr(K_hat) * ||L^{-1}||_F^2 > PIN_CONDITION_LIMIT^2` (`1e14`, which bounds `κ_2(K)` from
/// above for every 3×3 SPD matrix), or if any output component is non-finite.
pub(crate) fn cholesky_solve_3x3(k: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    if k[0][0] <= 0.0
        || !k[0][0].is_finite()
        || k[1][1] <= 0.0
        || !k[1][1].is_finite()
        || k[2][2] <= 0.0
        || !k[2][2].is_finite()
        || !k[0][1].is_finite()
        || !k[0][2].is_finite()
        || !k[1][0].is_finite()
        || !k[1][2].is_finite()
        || !k[2][0].is_finite()
        || !k[2][1].is_finite()
        || !rhs[0].is_finite()
        || !rhs[1].is_finite()
        || !rhs[2].is_finite()
    {
        return None;
    }

    let scale = dmath::max_f64(k[0][0], dmath::max_f64(k[1][1], k[2][2]));
    let kh = [
        [k[0][0] / scale, k[0][1] / scale, k[0][2] / scale],
        [k[1][0] / scale, k[1][1] / scale, k[1][2] / scale],
        [k[2][0] / scale, k[2][1] / scale, k[2][2] / scale],
    ];
    let rh = [rhs[0] / scale, rhs[1] / scale, rhs[2] / scale];

    const REL_PIVOT_EPS: f64 = 1.0e-12;

    let d0 = kh[0][0];
    if d0 <= 0.0 || !d0.is_finite() {
        return None;
    }
    let l00 = d0.sqrt();
    let l10 = kh[1][0] / l00;
    let l20 = kh[2][0] / l00;

    let d1 = kh[1][1] - l10 * l10;
    if d1 <= kh[1][1] * REL_PIVOT_EPS || !d1.is_finite() {
        return None;
    }
    let l11 = d1.sqrt();
    let l21 = (kh[2][1] - l20 * l10) / l11;

    let d2 = kh[2][2] - l20 * l20 - l21 * l21;
    if d2 <= kh[2][2] * REL_PIVOT_EPS || !d2.is_finite() {
        return None;
    }
    let l22 = d2.sqrt();

    // Exact inverse of lower-triangular Cholesky factor L (K_hat = L * L^T).
    let inv00 = 1.0 / l00;
    let inv11 = 1.0 / l11;
    let inv22 = 1.0 / l22;
    let inv10 = -l10 * inv00 * inv11;
    let inv21 = -l21 * inv11 * inv22;
    let inv20 = -(l20 * inv00 + l21 * inv10) * inv22;

    // Universal Frobenius spectral bound:
    // κ_2(K) = λ_max / λ_min <= tr(K_hat) * tr(K_hat^-1) = tr(K_hat) * ||L^-1||_F^2 <= 9 * κ_2(K).
    let tr_kh = kh[0][0] + kh[1][1] + kh[2][2];
    let tr_kh_inv = inv00 * inv00
        + inv10 * inv10
        + inv11 * inv11
        + inv20 * inv20
        + inv21 * inv21
        + inv22 * inv22;
    let cond_sq = PIN_CONDITION_LIMIT * PIN_CONDITION_LIMIT;
    let kappa_bound = tr_kh * tr_kh_inv;
    if !kappa_bound.is_finite() || kappa_bound > cond_sq {
        return None;
    }

    // Forward substitution: L * y = rh (K * x = rhs <=> (K / scale) * x = rhs / scale).
    let y0 = rh[0] / l00;
    let y1 = (rh[1] - l10 * y0) / l11;
    let y2 = (rh[2] - l20 * y0 - l21 * y1) / l22;

    // Backward substitution: L^T * x = y
    let x2 = y2 / l22;
    let x1 = (y1 - l21 * x2) / l11;
    let x0 = (y0 - l10 * x1 - l20 * x2) / l00;

    if !x0.is_finite() || !x1.is_finite() || !x2.is_finite() {
        return None;
    }
    Some([x0, x1, x2])
}

/// Builds the manifestly symmetric 3×3 Delassus matrix for a coupled 3-DOF pin constraint:
/// `K = damp_scale * ((inv_ma + inv_mb) * I - [ra]_x I_a^-1 [ra]_x - [rb]_x I_b^-1 [rb]_x) + alpha_imp * I`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn symmetric_pin_delassus(
    inv_ma: f64,
    inv_mb: f64,
    inv_ia: [[f64; 3]; 3],
    inv_ib: [[f64; 3]; 3],
    ra: [f64; 3],
    rb: [f64; 3],
    alpha_imp: f64,
    damp_scale: f64,
) -> [[f64; 3]; 3] {
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let va = [
        cross3(axes[0], ra),
        cross3(axes[1], ra),
        cross3(axes[2], ra),
    ];
    let vb = [
        cross3(axes[0], rb),
        cross3(axes[1], rb),
        cross3(axes[2], rb),
    ];
    let ia_va = [
        mat3_mul_vec3(inv_ia, va[0]),
        mat3_mul_vec3(inv_ia, va[1]),
        mat3_mul_vec3(inv_ia, va[2]),
    ];
    let ib_vb = [
        mat3_mul_vec3(inv_ib, vb[0]),
        mat3_mul_vec3(inv_ib, vb[1]),
        mat3_mul_vec3(inv_ib, vb[2]),
    ];
    let inv_m_sum = inv_ma + inv_mb;
    let mut k = ZERO_MAT3;
    for i in 0..3 {
        for j in i..3 {
            let diag_m = if i == j { inv_m_sum } else { 0.0 };
            let diag_a = if i == j { alpha_imp } else { 0.0 };
            let mass_ij = diag_m + dot3(va[i], ia_va[j]) + dot3(vb[i], ib_vb[j]);
            let val = damp_scale * mass_ij + diag_a;
            k[i][j] = val;
            k[j][i] = val;
        }
    }
    k
}

/// Evaluates world anchors, target length ramp, pin classification, and XPBD parameters for
/// one constraint at substep `step_idx` of `substeps`.
///
/// Compliant constraints (`compliance > 0.0`) evaluate their constraint error and lever arms at
/// start-of-substep poses (`pre_pos_*`, `pre_rot_*`, `t_k = step_idx * sub_dt`) for exact implicit
/// backward-Euler equilibrium (`C_k = m * g * compliance`, `v_rest = 0.0`), while also checking
/// post-`2a` free distance so `MaxLength` tethers activate immediately when crossing taut
/// mid-substep. Rigid constraints (`compliance == 0.0`) use post-`2a` poses (`pos_*`, `rot_*`,
/// `t_{k+1} = (step_idx + 1) * sub_dt`) with split-impulse velocity solving and live `2e` linear
/// position projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_constraint_substep(
    con: &DistanceConstraint,
    owner: Entity,
    owner_idx: usize,
    target_idx: Option<usize>,
    pre_pos_a: [f64; 3],
    pre_rot_a: [f64; 4],
    pre_pos_b: [f64; 3],
    pre_rot_b: [f64; 4],
    pos_a: [f64; 3],
    rot_a: [f64; 4],
    pos_b: [f64; 3],
    rot_b: [f64; 4],
    step_idx: u32,
    substeps: u32,
    dt_f64: f64,
    sub_dt_f64: f64,
) -> PreparedConstraint {
    let anchor_local_a = v3_to_f64(con.anchor_local);
    let target_anchor_local_b = if target_idx.is_some() {
        v3_to_f64(con.target_anchor_local)
    } else {
        [0.0; 3]
    };
    let target_vel = if target_idx.is_some() {
        [0.0; 3]
    } else {
        v3_to_f64(con.target_velocity)
    };

    let r_a_end = quat_rotate_f64(rot_a, anchor_local_a);
    let anchor_a_end = add3(pos_a, r_a_end);
    let (r_b_end, anchor_b_end) = if target_idx.is_some() {
        let r_b = quat_rotate_f64(rot_b, target_anchor_local_b);
        (r_b, add3(pos_b, r_b))
    } else {
        let s = f64::from(step_idx + 1);
        let anchor_b = add3(
            v3_to_f64(con.target_point),
            scale3(target_vel, s * sub_dt_f64),
        );
        ([0.0; 3], anchor_b)
    };

    let alpha_k = if substeps > 0 {
        f64::from(step_idx) / f64::from(substeps)
    } else {
        0.0
    };
    let alpha_end = if substeps > 0 {
        f64::from(step_idx + 1) / f64::from(substeps)
    } else {
        1.0
    };
    let l_start = f64::from(con.length_start);
    let l_end = f64::from(con.length_end);
    let target_length_k = l_start + (l_end - l_start) * alpha_k;
    let target_length_end = l_start + (l_end - l_start) * alpha_end;
    let target_length_vel = if dt_f64 > 0.0 {
        (l_end - l_start) / dt_f64
    } else {
        0.0
    };

    let err_vec_end = sub3(anchor_b_end, anchor_a_end);
    let dist_free = len3(err_vec_end);

    let compliance = f64::from(con.compliance);
    let damping = f64::from(con.damping);
    let alpha_imp = if sub_dt_f64 > 0.0 {
        compliance / (sub_dt_f64 * sub_dt_f64)
    } else {
        0.0
    };
    let gamma = if compliance > 0.0 && sub_dt_f64 > 0.0 {
        (compliance * damping) / sub_dt_f64
    } else {
        0.0
    };

    let is_pin = target_length_end == 0.0;
    let (active, target_length, distance, dir, err_vec, anchor_a, anchor_b, r_a, r_b) =
        if compliance > 0.0 {
            let r_a_k = quat_rotate_f64(pre_rot_a, anchor_local_a);
            let anchor_a_k = add3(pre_pos_a, r_a_k);
            let (r_b_k, anchor_b_k) = if target_idx.is_some() {
                let r_b = quat_rotate_f64(pre_rot_b, target_anchor_local_b);
                (r_b, add3(pre_pos_b, r_b))
            } else {
                let s = f64::from(step_idx);
                let anchor_b = add3(
                    v3_to_f64(con.target_point),
                    scale3(target_vel, s * sub_dt_f64),
                );
                ([0.0; 3], anchor_b)
            };
            let err_vec_k = sub3(anchor_b_k, anchor_a_k);
            let dist_k = len3(err_vec_k);
            let dir = if con.mode == DistanceMode::MaxLength
                && dist_k < target_length_k
                && dist_free >= target_length_end
                && dist_free > 1.0e-12
            {
                scale3(err_vec_end, 1.0 / dist_free)
            } else if dist_k > 1.0e-12 {
                scale3(err_vec_k, 1.0 / dist_k)
            } else if dist_free > 1.0e-12 {
                scale3(err_vec_end, 1.0 / dist_free)
            } else {
                [0.0, 1.0, 0.0]
            };
            let active = is_pin
                || con.mode == DistanceMode::FixedLength
                || dist_k >= target_length_k
                || dist_free >= target_length_end;
            (
                active,
                target_length_k,
                dist_k,
                dir,
                err_vec_k,
                anchor_a_k,
                anchor_b_k,
                r_a_k,
                r_b_k,
            )
        } else {
            let dir = if dist_free > 1.0e-12 {
                scale3(err_vec_end, 1.0 / dist_free)
            } else {
                [0.0, 1.0, 0.0]
            };
            let active =
                is_pin || con.mode == DistanceMode::FixedLength || dist_free >= target_length_end;
            (
                active,
                target_length_end,
                dist_free,
                dir,
                err_vec_end,
                anchor_a_end,
                anchor_b_end,
                r_a_end,
                r_b_end,
            )
        };

    PreparedConstraint {
        owner_idx,
        target_idx,
        owner,
        target: con.target_entity,
        mode: con.mode,
        is_pin,
        active,
        used_fallback: false,
        compliance,
        target_length,
        target_length_end,
        target_length_vel,
        distance,
        dir,
        err_vec,
        anchor_local_a,
        target_anchor_local_b,
        anchor_a,
        anchor_b,
        anchor_b_end,
        r_a,
        r_b,
        target_vel,
        alpha_imp,
        gamma,
        acc_lambda_1: 0.0,
        acc_lambda_3: [0.0; 3],
    }
}

/// Executes one PGS velocity-level impulse update for `c`, updating its accumulated Lagrange
/// multiplier (`acc_lambda_1` or `acc_lambda_3`) and returning the incremental world-space
/// linear impulse `dJ` to apply to the owner entity at `c.r_a` (the target entity receives `-dJ`
/// at `c.r_b`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_constraint_velocity_f64(
    c: &mut PreparedConstraint,
    va: [f64; 3],
    omega_a: [f64; 3],
    inv_ma: f64,
    inv_ia: [[f64; 3]; 3],
    vb: [f64; 3],
    omega_b: [f64; 3],
    inv_mb: f64,
    inv_ib: [[f64; 3]; 3],
    sub_dt_f64: f64,
) -> [f64; 3] {
    if !c.active || (inv_ma == 0.0 && inv_mb == 0.0) {
        return [0.0; 3];
    }

    let v_a_pt = point_velocity_f64(va, omega_a, c.r_a);
    let v_b_pt = if c.target_idx.is_some() {
        point_velocity_f64(vb, omega_b, c.r_b)
    } else {
        c.target_vel
    };
    let v_rel = sub3(v_b_pt, v_a_pt);
    let damp_scale = 1.0 + c.gamma;

    if c.is_pin {
        let k = symmetric_pin_delassus(
            inv_ma,
            inv_mb,
            inv_ia,
            inv_ib,
            c.r_a,
            c.r_b,
            c.alpha_imp,
            damp_scale,
        );
        let rhs = if c.compliance > 0.0 {
            sub3(
                add3(
                    scale3(c.err_vec, 1.0 / sub_dt_f64),
                    scale3(v_rel, damp_scale),
                ),
                scale3(c.acc_lambda_3, c.alpha_imp),
            )
        } else {
            v_rel
        };
        let mut ray_min = dmath::min_f64(k[0][0], dmath::min_f64(k[1][1], k[2][2]));
        let mut test_ray = |dir: [f64; 3]| {
            let dl = len3(dir);
            if dl > 1.0e-12 {
                let u = scale3(dir, 1.0 / dl);
                // Compute u^T K u directly to avoid catastrophic cancellation from large lever arms.
                let ua_x_ra = cross3(u, c.r_a);
                let ub_x_rb = cross3(u, c.r_b);
                let rq = damp_scale
                    * (inv_ma
                        + inv_mb
                        + dot3(ua_x_ra, mat3_mul_vec3(inv_ia, ua_x_ra))
                        + dot3(ub_x_rb, mat3_mul_vec3(inv_ib, ub_x_rb)))
                    + c.alpha_imp;
                ray_min = dmath::min_f64(ray_min, rq);
            }
        };
        let rl_a = len3(c.r_a);
        let rl_b = len3(c.r_b);
        if rl_a > 1.0e-12 {
            test_ray(c.r_a);
        }
        if rl_b > 1.0e-12 {
            test_ray(c.r_b);
        }
        if rl_a > 1.0e-12 && rl_b > 1.0e-12 {
            let u_a = scale3(c.r_a, 1.0 / rl_a);
            let u_b = scale3(c.r_b, 1.0 / rl_b);
            test_ray(cross3(u_a, u_b));
            let wa = rl_a * rl_a * (inv_ia[0][0] + inv_ia[1][1] + inv_ia[2][2]);
            let wb = rl_b * rl_b * (inv_ib[0][0] + inv_ib[1][1] + inv_ib[2][2]);
            if wa.is_finite() && wb.is_finite() && wa >= 0.0 && wb >= 0.0 && (wa > 0.0 || wb > 0.0)
            {
                let w_max = dmath::max_f64(wa, wb);
                let sa = wa / w_max;
                let sb = wb / w_max;
                test_ray(add3(scale3(u_a, sa), scale3(u_b, sb)));
                test_ray(sub3(scale3(u_a, sa), scale3(u_b, sb)));
            } else {
                test_ray(add3(u_a, u_b));
                test_ray(sub3(u_a, u_b));
            }
        }
        let k_diag_max = dmath::max_f64(k[0][0], dmath::max_f64(k[1][1], k[2][2]));
        let cond_sq = PIN_CONDITION_LIMIT * PIN_CONDITION_LIMIT;
        let ray_ok = ray_min.is_finite()
            && ray_min > 0.0
            && k_diag_max.is_finite()
            && (k_diag_max / ray_min) <= cond_sq;
        if ray_ok && let Some(dj) = cholesky_solve_3x3(k, rhs) {
            c.acc_lambda_3 = add3(c.acc_lambda_3, dj);
            return dj;
        }

        // Deterministic ill-conditioned fallback: decoupled 1-DOF updates along [n, t1, t2].
        c.used_fallback = true;
        let n = if c.distance > 1.0e-15 {
            scale3(c.err_vec, 1.0 / c.distance)
        } else {
            [0.0, 1.0, 0.0]
        };
        let (t1, t2) = tangent_basis_f64(n);
        let mut va_cur = va;
        let mut omega_a_cur = omega_a;
        let mut vb_cur = vb;
        let mut omega_b_cur = omega_b;
        let mut dj_total = [0.0; 3];
        for axis in [n, t1, t2] {
            let ra_x_u = cross3(c.r_a, axis);
            let rb_x_u = cross3(c.r_b, axis);
            let inv_ia_ra = mat3_mul_vec3(inv_ia, ra_x_u);
            let inv_ib_rb = mat3_mul_vec3(inv_ib, rb_x_u);
            let w_u = inv_ma + inv_mb + dot3(ra_x_u, inv_ia_ra) + dot3(rb_x_u, inv_ib_rb);
            let denom = damp_scale * w_u + c.alpha_imp;
            if !denom.is_finite() {
                c.acc_lambda_3 = [f64::NAN; 3];
                return [f64::NAN; 3];
            }
            if denom <= 1.0e-30 {
                continue;
            }
            let v_a_cur = point_velocity_f64(va_cur, omega_a_cur, c.r_a);
            let v_b_cur = if c.target_idx.is_some() {
                point_velocity_f64(vb_cur, omega_b_cur, c.r_b)
            } else {
                c.target_vel
            };
            let v_rel_cur = sub3(v_b_cur, v_a_cur);
            let rhs_u = if c.compliance > 0.0 {
                dot3(c.err_vec, axis) / sub_dt_f64 + damp_scale * dot3(v_rel_cur, axis)
                    - c.alpha_imp * dot3(c.acc_lambda_3, axis)
            } else {
                dot3(v_rel_cur, axis)
            };
            let delta_u = rhs_u / denom;
            if !delta_u.is_finite() {
                c.acc_lambda_3 = [f64::NAN; 3];
                return [f64::NAN; 3];
            }
            let dj_u = scale3(axis, delta_u);
            c.acc_lambda_3 = add3(c.acc_lambda_3, dj_u);
            dj_total = add3(dj_total, dj_u);
            if inv_ma > 0.0 {
                va_cur = add3(va_cur, scale3(dj_u, inv_ma));
                omega_a_cur = add3(omega_a_cur, scale3(inv_ia_ra, delta_u));
            }
            if c.target_idx.is_some() && inv_mb > 0.0 {
                vb_cur = add3(vb_cur, scale3(dj_u, -inv_mb));
                omega_b_cur = add3(omega_b_cur, scale3(inv_ib_rb, -delta_u));
            }
        }
        return dj_total;
    }

    let ra_x_d = cross3(c.r_a, c.dir);
    let rb_x_d = cross3(c.r_b, c.dir);
    let w_eff = inv_ma
        + inv_mb
        + dot3(ra_x_d, mat3_mul_vec3(inv_ia, ra_x_d))
        + dot3(rb_x_d, mat3_mul_vec3(inv_ib, rb_x_d));
    let denom = damp_scale * w_eff + c.alpha_imp;
    if !denom.is_finite() {
        c.acc_lambda_1 = f64::NAN;
        return [f64::NAN; 3];
    }
    if denom <= 1.0e-30 {
        return [0.0; 3];
    }

    let v_n = dot3(v_rel, c.dir);
    let c_err = c.distance - c.target_length;
    let rhs = if c.compliance > 0.0 {
        c_err / sub_dt_f64 + damp_scale * (v_n - c.target_length_vel) - c.alpha_imp * c.acc_lambda_1
    } else {
        v_n - c.target_length_vel
    };
    let delta = rhs / denom;
    if !delta.is_finite() {
        c.acc_lambda_1 = f64::NAN;
        return [f64::NAN; 3];
    }
    let new_lambda = match c.mode {
        DistanceMode::MaxLength => dmath::max_f64(c.acc_lambda_1 + delta, 0.0),
        DistanceMode::FixedLength => c.acc_lambda_1 + delta,
    };
    let applied = new_lambda - c.acc_lambda_1;
    c.acc_lambda_1 = new_lambda;
    scale3(c.dir, applied)
}

/// Returns the total converged world-space impulse vector (`N*s`) applied to the owner entity
/// during the current substep (the target entity receives the negated vector).
#[inline]
pub(crate) fn constraint_impulse_a(c: &PreparedConstraint) -> [f64; 3] {
    if c.is_pin {
        c.acc_lambda_3
    } else {
        scale3(c.dir, c.acc_lambda_1)
    }
}

/// Returns the instantaneous substep constraint force magnitude `|J| / sub_dt` (`N`), or `0.0`
/// when inactive or `sub_dt_f64 <= 0.0`.
#[inline]
pub(crate) fn constraint_tension(c: &PreparedConstraint, sub_dt_f64: f64) -> f64 {
    if !c.active || sub_dt_f64 <= 0.0 {
        return 0.0;
    }
    len3(constraint_impulse_a(c)) / sub_dt_f64
}

/// Computes live linear mass-weighted position projection deltas `(corr_a, corr_b)` for rigid
/// (`compliance == 0.0`) constraints using the current body poses `(pos_a, rot_a, pos_b, rot_b)`.
///
/// Compliant constraints resolve position error implicitly inside the backward-Euler velocity
/// solve and return `([0.0; 3], [0.0; 3])`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn constraint_pos_correction_live_f64(
    c: &PreparedConstraint,
    pos_a: [f64; 3],
    rot_a: [f64; 4],
    pos_b: [f64; 3],
    rot_b: [f64; 4],
    inv_ma: f64,
    inv_mb: f64,
) -> ([f64; 3], [f64; 3]) {
    if c.compliance != 0.0 {
        return ([0.0; 3], [0.0; 3]);
    }
    let w_sum = inv_ma + inv_mb;
    if w_sum <= 0.0 || !w_sum.is_finite() {
        return ([0.0; 3], [0.0; 3]);
    }
    let anchor_a = add3(pos_a, quat_rotate_f64(rot_a, c.anchor_local_a));
    let anchor_b = if c.target_idx.is_some() {
        add3(pos_b, quat_rotate_f64(rot_b, c.target_anchor_local_b))
    } else {
        c.anchor_b_end
    };
    let err_vec = sub3(anchor_b, anchor_a);
    let dist = len3(err_vec);
    let wa = inv_ma / w_sum;
    let wb = inv_mb / w_sum;
    if c.is_pin {
        (scale3(err_vec, wa), scale3(err_vec, -wb))
    } else {
        let c_err = dist - c.target_length_end;
        if c.mode == DistanceMode::MaxLength && c_err <= 0.0 {
            return ([0.0; 3], [0.0; 3]);
        }
        if c_err.abs() <= 1.0e-15 {
            return ([0.0; 3], [0.0; 3]);
        }
        let dir = if dist > 1.0e-12 {
            scale3(err_vec, 1.0 / dist)
        } else {
            [0.0, 1.0, 0.0]
        };
        (scale3(dir, c_err * wa), scale3(dir, -c_err * wb))
    }
}

/// One solved distance/pin constraint sample recorded immediately after PGS convergence in a
/// substep (before rigid position projection).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintSample {
    /// Simulation tick (`ctx.tick()`) during which this substep ran.
    pub tick: u64,
    /// Zero-based substep index in `0..PhysicsConfig::substeps`.
    pub substep: u32,
    /// Entity owning the [`DistanceConstraint`] component.
    pub owner: Entity,
    /// Counterpart entity (`None` for world-space `target_point` constraints).
    pub target: Option<Entity>,
    /// Enforcement polarity ([`DistanceMode::MaxLength`] or [`DistanceMode::FixedLength`]).
    pub mode: DistanceMode,
    /// `true` when end-of-substep `target_length_end == 0.0` (solved as a coupled 3-DOF pin).
    pub is_pin: bool,
    /// `true` when this constraint participated in the substep solve.
    pub active: bool,
    /// Interpolated target distance (`m`): start-of-substep (`t_k`) for compliant
    /// (`compliance > 0.0`) constraints, or end-of-substep (`t_{k+1}`) for rigid
    /// (`compliance == 0.0`) constraints.
    pub target_length: f32,
    /// Pre-projection world distance between anchors (`m`), evaluated at start-of-substep (`t_k`)
    /// for compliant constraints or post-`2a` (`t_{k+1}`) for rigid constraints.
    pub distance: f32,
    /// World-space anchor position on the owner entity (`m`): start-of-substep (`t_k`) for
    /// compliant constraints, post-`2a` (`t_{k+1}`) for rigid constraints.
    pub anchor_a: Vec3,
    /// World-space anchor position on the target entity or world point (`m`): start-of-substep
    /// (`t_k`) for compliant constraints, post-`2a` (`t_{k+1}`) for rigid constraints.
    pub anchor_b: Vec3,
    /// World-space lever arm from the owner center of mass to `anchor_a` (`m`): start-of-substep
    /// (`t_k`) for compliant constraints, post-`2a` (`t_{k+1}`) for rigid constraints.
    pub r_a: Vec3,
    /// World-space lever arm from the target center of mass to `anchor_b` (`m`; `Vec3::ZERO` for
    /// world points): start-of-substep (`t_k`) for compliant constraints, post-`2a` (`t_{k+1}`)
    /// for rigid constraints.
    pub r_b: Vec3,
    /// Converged world-space substep impulse vector applied to the owner entity (`N*s`).
    pub impulse_a: Vec3,
    /// Substep constraint force magnitude `|impulse_a| / sub_dt` (`N`), clamped to `[0.0, MAX_CONSTRAINT_TENSION]` and canonicalized (`-0.0 -> +0.0`), matching [`DistanceConstraint::last_tension`].
    pub tension: f32,
    /// `true` when a 3-DOF pin fell back from Cholesky to sequential decoupled 1-DOF updates.
    pub used_fallback: bool,
}

impl ConstraintSample {
    /// Hashes this sample deterministically into `h`, canonicalizing `-0.0` to `+0.0` and `NaN`
    /// payloads via `Fnv1a64`.
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.tick);
        h.write_u32(self.substep);
        h.write_u32(self.owner.index);
        h.write_u32(self.owner.generation);
        match self.target {
            Some(target) => {
                h.write_u8(1);
                h.write_u32(target.index);
                h.write_u32(target.generation);
            }
            None => h.write_u8(0),
        }
        h.write_u32(self.mode.discriminant());
        h.write_bool(self.is_pin);
        h.write_bool(self.active);
        h.write_f32(canon_f32(self.target_length));
        h.write_f32(canon_f32(self.distance));
        h.write_vec3(canon_vec3_zero(self.anchor_a));
        h.write_vec3(canon_vec3_zero(self.anchor_b));
        h.write_vec3(canon_vec3_zero(self.r_a));
        h.write_vec3(canon_vec3_zero(self.r_b));
        h.write_vec3(canon_vec3_zero(self.impulse_a));
        h.write_f32(canon_f32(self.tension));
        h.write_bool(self.used_fallback);
    }
}

/// Bounded, hash-invisible per-substep constraint observer attached to a [`Sim`].
///
/// Automatically cleared on successful [`Sim::restore`](scrim_core::Sim::restore) so stale
/// post-rollback samples never leak across restores, while leaving `Sim::hash()` and
/// `Sim::snapshot()` bit-identical to an untraced simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintTrace {
    samples: VecDeque<ConstraintSample>,
    staged: Vec<ConstraintSample>,
    staged_tick: Option<u64>,
    staged_dropped: u64,
    max_samples: usize,
    last_tick: Option<u64>,
    last_tick_count: usize,
    dropped: u64,
}

impl Default for ConstraintTrace {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstraintTrace {
    /// Creates an empty trace bounded to [`MAX_CONSTRAINT_TRACE_SAMPLES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_samples(MAX_CONSTRAINT_TRACE_SAMPLES)
    }

    /// Creates an empty trace bounded to at most `max_samples` buffered samples.
    ///
    /// When the buffer is full, pushing a new sample evicts the oldest entry and increments
    /// [`Self::dropped`].
    #[must_use]
    pub fn with_max_samples(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            staged: Vec::new(),
            staged_tick: None,
            staged_dropped: 0,
            max_samples,
            last_tick: None,
            last_tick_count: 0,
            dropped: 0,
        }
    }

    /// Configured maximum buffered sample count.
    #[inline]
    #[must_use]
    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// All currently retained samples in deterministic chronological/canonical order.
    #[inline]
    #[must_use]
    pub fn samples(&self) -> &VecDeque<ConstraintSample> {
        &self.samples
    }

    /// Tick index of the most recent `physics::step` invocation (`None` before stepping or after
    /// [`Self::clear`] / `Sim::restore`).
    #[inline]
    #[must_use]
    pub fn last_tick(&self) -> Option<u64> {
        self.last_tick
    }

    /// Iterator over the retained samples recorded during the most recent `physics::step` tick.
    #[inline]
    pub fn last_tick_samples(&self) -> std::collections::vec_deque::Iter<'_, ConstraintSample> {
        let start = self.samples.len().saturating_sub(self.last_tick_count);
        self.samples.range(start..)
    }

    /// Number of oldest samples evicted due to [`Self::max_samples`] since creation or last
    /// [`Self::clear`].
    #[inline]
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Drains all currently buffered samples into a `Vec` and resets the last-tick slice count.
    pub fn drain(&mut self) -> Vec<ConstraintSample> {
        self.last_tick_count = 0;
        self.samples.drain(..).collect()
    }

    /// Clears all buffered samples, tick metadata, and the dropped counter.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.staged.clear();
        self.staged_tick = None;
        self.staged_dropped = 0;
        self.last_tick = None;
        self.last_tick_count = 0;
        self.dropped = 0;
    }

    pub(crate) fn commit_empty_tick(&mut self, tick: u64) {
        self.staged.clear();
        self.staged_tick = None;
        self.staged_dropped = 0;
        self.last_tick = Some(tick);
        self.last_tick_count = 0;
    }

    pub(crate) fn begin_staged(&mut self, tick: u64) {
        self.staged.clear();
        self.staged_tick = Some(tick);
        self.staged_dropped = 0;
    }

    /// Stages one substep's samples sorted canonically by `(owner, target)`.
    ///
    /// Returns immediately without invoking `f` when `max_samples == 0`, recording
    /// `sample_count` dropped entries.
    pub(crate) fn stage_substep_with(
        &mut self,
        sample_count: usize,
        f: impl FnOnce(&mut Vec<ConstraintSample>),
    ) {
        if self.max_samples == 0 {
            self.staged_dropped = self.staged_dropped.saturating_add(sample_count as u64);
            return;
        }
        let start = self.staged.len();
        f(&mut self.staged);
        self.staged[start..].sort_by_key(|s| (s.owner, s.target));
    }

    pub(crate) fn commit_staged(&mut self) {
        let Some(tick) = self.staged_tick.take() else {
            return;
        };
        self.last_tick = Some(tick);
        self.last_tick_count = 0;
        if self.staged_dropped > 0 {
            self.dropped = self.dropped.saturating_add(self.staged_dropped);
            self.staged_dropped = 0;
        }
        for sample in self.staged.drain(..) {
            if self.max_samples == 0 {
                self.dropped = self.dropped.saturating_add(1);
                continue;
            }
            if self.samples.len() == self.max_samples {
                if self.last_tick_count == self.samples.len() {
                    self.last_tick_count = self.last_tick_count.saturating_sub(1);
                }
                self.samples.pop_front();
                self.dropped = self.dropped.saturating_add(1);
            }
            self.samples.push_back(sample);
            self.last_tick_count = (self.last_tick_count + 1).min(self.samples.len());
        }
    }
}

/// Attaches a default-bounded ([`MAX_CONSTRAINT_TRACE_SAMPLES`]) hash-invisible
/// [`ConstraintTrace`] observer to `sim`, returning any previously attached trace.
///
/// Enabling or disabling this observer never perturbs `sim.hash()` or `sim.snapshot()`, and
/// successful `sim.restore()` calls automatically clear buffered samples.
pub fn attach_constraint_trace(sim: &mut Sim) -> Option<ConstraintTrace> {
    attach_constraint_trace_with_limit(sim, MAX_CONSTRAINT_TRACE_SAMPLES)
}

/// Attaches a hash-invisible [`ConstraintTrace`] bounded to `max_samples` to `sim`, returning
/// any previously attached trace.
pub fn attach_constraint_trace_with_limit(
    sim: &mut Sim,
    max_samples: usize,
) -> Option<ConstraintTrace> {
    sim.world
        .attach_observer(ConstraintTrace::with_max_samples(max_samples), |trace| {
            trace.clear();
        })
}

/// Detaches and returns the [`ConstraintTrace`] observer from `sim`, if attached.
pub fn detach_constraint_trace(sim: &mut Sim) -> Option<ConstraintTrace> {
    sim.world.detach_observer::<ConstraintTrace>()
}

/// Borrows the attached [`ConstraintTrace`] read-only from `sim` (`None` if not attached).
pub fn constraint_trace(sim: &Sim) -> Option<Ref<'_, ConstraintTrace>> {
    sim.world.observer::<ConstraintTrace>()
}

/// Borrows the attached [`ConstraintTrace`] mutably from `sim` (`None` if not attached), e.g. to
/// call [`ConstraintTrace::drain`] or [`ConstraintTrace::clear`].
pub fn constraint_trace_mut(sim: &mut Sim) -> Option<RefMut<'_, ConstraintTrace>> {
    sim.world.observer_mut::<ConstraintTrace>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diag_mat3(d: [f64; 3]) -> [[f64; 3]; 3] {
        [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
    }

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn approx_vec3(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        approx_eq(a[0], b[0], tol) && approx_eq(a[1], b[1], tol) && approx_eq(a[2], b[2], tol)
    }

    #[test]
    fn cholesky_solves_spd_and_rejects_bad_matrices() {
        let k = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let rhs = [1.0, -2.0, 3.5];
        let x = cholesky_solve_3x3(k, rhs).expect("well-conditioned SPD should solve");
        let check = mat3_mul_vec3(k, x);
        assert!(approx_vec3(check, rhs, 1.0e-12));

        // Zero / negative diagonal pivots.
        assert!(cholesky_solve_3x3(diag_mat3([0.0, 1.0, 1.0]), rhs).is_none());
        assert!(cholesky_solve_3x3(diag_mat3([1.0, -0.5, 1.0]), rhs).is_none());

        // Non-finite entry.
        assert!(cholesky_solve_3x3(diag_mat3([f64::NAN, 1.0, 1.0]), rhs).is_none());
        assert!(cholesky_solve_3x3(diag_mat3([1.0, f64::INFINITY, 1.0]), rhs).is_none());

        // Ill-conditioned diagonal matrix: l_max / l_min = 1e8 > PIN_CONDITION_LIMIT (1e7).
        assert!(cholesky_solve_3x3(diag_mat3([1.0, 1.0, 1.0e16]), rhs).is_none());

        // Just within limit: l_max / l_min = 1e6 <= PIN_CONDITION_LIMIT (1e7).
        let ok = cholesky_solve_3x3(diag_mat3([1.0, 1.0, 1.0e12]), [2.0, 3.0, 4.0e12])
            .expect("ratio 1e6 should succeed");
        assert!(approx_vec3(ok, [2.0, 3.0, 4.0], 1.0e-12));
    }

    #[test]
    fn symmetric_pin_delassus_is_symmetric_and_psd() {
        let inv_ia = [[2.0, 0.3, -0.1], [0.3, 1.5, 0.2], [-0.1, 0.2, 3.0]];
        let inv_ib = [[0.5, -0.1, 0.05], [-0.1, 0.8, 0.0], [0.05, 0.0, 0.4]];
        let k = symmetric_pin_delassus(
            0.25,
            0.5,
            inv_ia,
            inv_ib,
            [1.2, -0.4, 0.7],
            [-0.3, 0.9, -0.2],
            0.01,
            1.5,
        );
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(k[i][j], k[j][i], "Delassus must be bit-symmetric");
            }
            assert!(k[i][i] > 0.0);
        }
        let u = [0.6, -0.7, 0.4];
        assert!(dot3(u, mat3_mul_vec3(k, u)) > 0.0);
    }

    #[test]
    fn pin_ill_conditioned_triggers_deterministic_fallback() {
        let owner = Entity::new(1, 0);
        let con = DistanceConstraint::pin_to_point(Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0));
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let mut c = prepare_constraint_substep(
            &con,
            owner,
            0,
            None,
            [0.0, 0.0, 0.0],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0, 0.0, 0.0],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            2,
            2.0 * sub_dt,
            sub_dt,
        );
        assert!(c.is_pin);
        assert!(c.active);
        assert!(!c.used_fallback);

        // m = 1e6 -> inv_m = 1e-6, I = 1e-9 -> inv_I = 1e9, r = 100 -> κ >> 1e14.
        let inv_m = 1.0e-6;
        let inv_i = diag_mat3([1.0e9, 1.0e9, 1.0e9]);
        let dj = solve_constraint_velocity_f64(
            &mut c,
            [1.0, -2.0, 3.0],
            [0.0, 0.0, 0.0],
            inv_m,
            inv_i,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(c.used_fallback);
        assert!(dj.iter().all(|v| v.is_finite()));
        assert!(c.acc_lambda_3.iter().all(|v| v.is_finite()));
        assert_eq!(dj, c.acc_lambda_3);
    }

    #[test]
    fn cholesky_rejects_off_diagonal_cancellation_and_triggers_fallback() {
        let inv_ma = 2.0e-5;
        let inv_ia = diag_mat3([1.0e9, 1.0e9, 1.0e9]);
        let r_a = [10_000.0, 1.0, 0.0];
        let k = symmetric_pin_delassus(inv_ma, 0.0, inv_ia, ZERO_MAT3, r_a, [0.0; 3], 0.0, 1.0);
        assert!(cholesky_solve_3x3(k, [1.0, -2.0, 3.0]).is_none());

        let owner = Entity::new(1, 0);
        let con = DistanceConstraint::pin_to_point(Vec3::ZERO, Vec3::new(10_000.0, 1.0, 0.0));
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let mut c = prepare_constraint_substep(
            &con,
            owner,
            0,
            None,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            2,
            2.0 * sub_dt,
            sub_dt,
        );
        let dj = solve_constraint_velocity_f64(
            &mut c,
            [1.0, -2.0, 3.0],
            [0.0; 3],
            inv_ma,
            inv_ia,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(c.used_fallback);
        assert!(dj.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn one_dof_max_length_slack_taut_and_ramp() {
        let owner = Entity::new(1, 0);
        let target = Entity::new(2, 0);
        let sub_dt = 1.0 / 120.0;
        let dt = 2.0 * sub_dt;
        let id_rot = [0.0, 0.0, 0.0, 1.0];

        // Slack: distance (1.0) < target_length (2.0).
        let slack_con = DistanceConstraint::new_max_length(2.0).with_target_entity(target);
        let mut slack = prepare_constraint_substep(
            &slack_con,
            owner,
            0,
            Some(1),
            [0.0, 0.0, 0.0],
            id_rot,
            [1.0, 0.0, 0.0],
            id_rot,
            [0.0, 0.0, 0.0],
            id_rot,
            [1.0, 0.0, 0.0],
            id_rot,
            0,
            2,
            dt,
            sub_dt,
        );
        assert!(!slack.is_pin);
        assert!(!slack.active);
        let dj_slack = solve_constraint_velocity_f64(
            &mut slack,
            [-5.0, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert_eq!(dj_slack, [0.0; 3]);
        assert_eq!(constraint_tension(&slack, sub_dt), 0.0);
        assert_eq!(
            constraint_pos_correction_live_f64(
                &slack,
                [0.0; 3],
                id_rot,
                [1.0, 0.0, 0.0],
                id_rot,
                1.0,
                0.0
            ),
            ([0.0; 3], [0.0; 3])
        );

        // Coincident anchors with positive target_length must NOT be classified as a pin.
        let coincident = prepare_constraint_substep(
            &slack_con,
            owner,
            0,
            Some(1),
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            2,
            dt,
            sub_dt,
        );
        assert!(!coincident.is_pin);
        assert!(!coincident.active);

        // Taut MaxLength: separating velocity gets arrested, approaching velocity goes slack.
        let mut taut = prepare_constraint_substep(
            &slack_con,
            owner,
            0,
            Some(1),
            [0.0, 0.0, 0.0],
            id_rot,
            [2.0, 0.0, 0.0],
            id_rot,
            [0.0, 0.0, 0.0],
            id_rot,
            [2.0, 0.0, 0.0],
            id_rot,
            0,
            2,
            dt,
            sub_dt,
        );
        assert!(taut.active);
        let dj_inward = solve_constraint_velocity_f64(
            &mut taut,
            [3.0, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert_eq!(dj_inward, [0.0; 3]);
        assert_eq!(taut.acc_lambda_1, 0.0);

        let dj_out = solve_constraint_velocity_f64(
            &mut taut,
            [-3.0, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(approx_vec3(dj_out, [3.0, 0.0, 0.0], 1.0e-12));
        assert!(approx_eq(
            constraint_tension(&taut, sub_dt),
            3.0 / sub_dt,
            1.0e-9
        ));

        // Ramp reeling inward pulls a stationary owner toward target.
        let ramp_con = DistanceConstraint::new_max_length(2.0)
            .with_target_entity(target)
            .with_length_ramp(2.0, 1.0);
        let mut ramp = prepare_constraint_substep(
            &ramp_con,
            owner,
            0,
            Some(1),
            [0.0, 0.0, 0.0],
            id_rot,
            [2.0, 0.0, 0.0],
            id_rot,
            [0.0, 0.0, 0.0],
            id_rot,
            [2.0, 0.0, 0.0],
            id_rot,
            0,
            2,
            dt,
            sub_dt,
        );
        assert!(approx_eq(ramp.target_length, 1.5, 1.0e-12));
        assert!(approx_eq(ramp.target_length_vel, -1.0 / dt, 1.0e-12));
        assert!(ramp.active);
        let dj_ramp = solve_constraint_velocity_f64(
            &mut ramp, [0.0; 3], [0.0; 3], 1.0, ZERO_MAT3, [0.0; 3], [0.0; 3], 0.0, ZERO_MAT3,
            sub_dt,
        );
        assert!(approx_vec3(dj_ramp, [1.0 / dt, 0.0, 0.0], 1.0e-12));
    }

    #[test]
    fn fixed_length_bilateral_compliance_damping_and_pos_correction() {
        let owner = Entity::new(1, 0);
        let sub_dt = 1.0 / 60.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let con = DistanceConstraint::new_fixed_length(2.0)
            .with_target_point(Vec3::new(1.5, 0.0, 0.0))
            .with_damping(10.0);

        // Rigid ignores damping and emits linear mass-weighted position correction.
        let mut rigid = prepare_constraint_substep(
            &con, owner, 0, None, [0.0; 3], id_rot, [0.0; 3], id_rot, [0.0; 3], id_rot, [0.0; 3],
            id_rot, 0, 1, sub_dt, sub_dt,
        );
        assert_eq!(rigid.gamma, 0.0);
        assert!(rigid.active);
        // Compressed (distance 1.5 < target_length 2.0): pushes owner along -dir (-X).
        let (ca, cb) = constraint_pos_correction_live_f64(
            &rigid, [0.0; 3], id_rot, [0.0; 3], id_rot, 1.0, 1.0,
        );
        assert!(approx_vec3(ca, [-0.25, 0.0, 0.0], 1.0e-12));
        assert!(approx_vec3(cb, [0.25, 0.0, 0.0], 1.0e-12));

        let dj_comp = solve_constraint_velocity_f64(
            &mut rigid,
            [2.0, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(approx_vec3(dj_comp, [-2.0, 0.0, 0.0], 1.0e-12));
        assert!(approx_eq(
            constraint_tension(&rigid, sub_dt),
            2.0 / sub_dt,
            1.0e-9
        ));

        // Compliant enables gamma, returns zero pos correction, and is PGS-idempotent on iter 2.
        let soft_con = con.with_compliance(0.05);
        let mut soft = prepare_constraint_substep(
            &soft_con, owner, 0, None, [0.0; 3], id_rot, [0.0; 3], id_rot, [0.0; 3], id_rot,
            [0.0; 3], id_rot, 0, 1, sub_dt, sub_dt,
        );
        assert!(soft.gamma > 0.0);
        assert_eq!(
            constraint_pos_correction_live_f64(&soft, [0.0; 3], id_rot, [0.0; 3], id_rot, 1.0, 1.0),
            ([0.0; 3], [0.0; 3])
        );
        let dj1 = solve_constraint_velocity_f64(
            &mut soft,
            [1.0, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        let va2 = add3([1.0, 0.0, 0.0], dj1);
        let dj2 = solve_constraint_velocity_f64(
            &mut soft, va2, [0.0; 3], 1.0, ZERO_MAT3, [0.0; 3], [0.0; 3], 0.0, ZERO_MAT3, sub_dt,
        );
        assert!(approx_vec3(dj2, [0.0; 3], 1.0e-12));
    }

    #[test]
    fn three_dof_pin_moving_target_and_pgs_idempotence() {
        let owner = Entity::new(1, 0);
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let con =
            DistanceConstraint::pin_to_point(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 0.0, 0.0))
                .with_target_velocity(Vec3::new(6.0, 0.0, 0.0))
                .with_compliance(0.02)
                .with_damping(5.0);
        let mut c = prepare_constraint_substep(
            &con,
            owner,
            0,
            None,
            [0.4, 2.0, 3.0],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.4, 2.0, 3.0],
            id_rot,
            [0.0; 3],
            id_rot,
            1,
            2,
            2.0 * sub_dt,
            sub_dt,
        );
        assert!(c.is_pin);
        assert!(c.active);
        let expected_b_k = [1.0 + 6.0 * sub_dt, 2.0, 3.0];
        let expected_b_end = [1.0 + 6.0 * (2.0 * sub_dt), 2.0, 3.0];
        assert!(approx_vec3(c.anchor_b, expected_b_k, 1.0e-12));
        assert!(approx_vec3(c.anchor_b_end, expected_b_end, 1.0e-12));

        let inv_m = 0.5;
        let inv_i = diag_mat3([2.0, 2.0, 2.0]);
        let va0 = [0.5, -1.0, 0.25];
        let om0 = [0.1, 0.2, -0.3];
        let dj1 = solve_constraint_velocity_f64(
            &mut c, va0, om0, inv_m, inv_i, [0.0; 3], [0.0; 3], 0.0, ZERO_MAT3, sub_dt,
        );
        assert!(!c.used_fallback);
        let va1 = add3(va0, scale3(dj1, inv_m));
        let om1 = add3(om0, mat3_mul_vec3(inv_i, cross3(c.r_a, dj1)));
        let dj2 = solve_constraint_velocity_f64(
            &mut c, va1, om1, inv_m, inv_i, [0.0; 3], [0.0; 3], 0.0, ZERO_MAT3, sub_dt,
        );
        assert!(approx_vec3(dj2, [0.0; 3], 1.0e-11));
    }

    #[test]
    fn validate_checks_all_fields() {
        let e = Entity::new(7, 1);
        assert!(DistanceConstraint::default().validate(e).is_ok());

        let cases = [
            DistanceConstraint::default().with_anchor_local(Vec3::new(f32::NAN, 0.0, 0.0)),
            DistanceConstraint::default().with_anchor_local(Vec3::new(10_000.1, 0.0, 0.0)),
            DistanceConstraint::default().with_target_anchor_local(Vec3::new(0.0, -10_000.1, 0.0)),
            DistanceConstraint::default().with_target_point(Vec3::new(0.0, 0.0, f32::INFINITY)),
            DistanceConstraint::default().with_target_velocity(Vec3::new(10_001.0, 0.0, 0.0)),
            DistanceConstraint::default().with_length_ramp(-0.1, 1.0),
            DistanceConstraint::default().with_length_ramp(0.0, 10_000.1),
            DistanceConstraint::default().with_compliance(-0.001),
            DistanceConstraint::default().with_compliance(1_000.1),
            DistanceConstraint::default().with_damping(-0.001),
            DistanceConstraint::default().with_damping(1_000.1),
            DistanceConstraint {
                last_tension: MAX_CONSTRAINT_TENSION + 1000.0,
                ..DistanceConstraint::default()
            },
            DistanceConstraint {
                last_tension: -1.0,
                ..DistanceConstraint::default()
            },
        ];
        for bad in cases {
            let err = bad
                .validate(e)
                .expect_err("expected E-PHYSICS validation error");
            assert_eq!(err.code, "E-PHYSICS");
        }
    }

    #[test]
    fn constraint_trace_capacity_sorting_and_hash_canonicalization() {
        let sample = |owner: Entity, target: Option<Entity>, tension: f32| ConstraintSample {
            tick: 1,
            substep: 0,
            owner,
            target,
            mode: DistanceMode::MaxLength,
            is_pin: false,
            active: true,
            target_length: -0.0,
            distance: 1.0,
            anchor_a: Vec3::new(-0.0, 0.0, 0.0),
            anchor_b: Vec3::new(1.0, -0.0, 0.0),
            r_a: Vec3::ZERO,
            r_b: Vec3::ZERO,
            impulse_a: Vec3::new(0.0, -0.0, 0.0),
            tension,
            used_fallback: false,
        };

        let s_neg = sample(Entity::new(2, 0), Some(Entity::new(1, 0)), -0.0);
        let mut s_pos = s_neg;
        s_pos.target_length = 0.0;
        s_pos.anchor_a = Vec3::ZERO;
        s_pos.anchor_b = Vec3::new(1.0, 0.0, 0.0);
        s_pos.impulse_a = Vec3::ZERO;
        s_pos.tension = 0.0;

        let mut h1 = Fnv1a64::new();
        let mut h2 = Fnv1a64::new();
        s_neg.hash_into(&mut h1);
        s_pos.hash_into(&mut h2);
        assert_eq!(h1, h2);

        // Zero-capacity trace drops everything early without invoking the closure.
        let mut zero_trace = ConstraintTrace::with_max_samples(0);
        let mut called = false;
        zero_trace.begin_staged(3);
        zero_trace.stage_substep_with(2, |_out| {
            called = true;
        });
        assert!(!called);
        zero_trace.commit_staged();
        assert_eq!(zero_trace.last_tick(), Some(3));
        assert!(zero_trace.samples().is_empty());
        assert_eq!(zero_trace.dropped(), 2);

        // Bounded trace sorts by (owner, target) and evicts oldest entries.
        let mut trace = ConstraintTrace::with_max_samples(2);
        let e1 = Entity::new(1, 0);
        let e2 = Entity::new(2, 0);
        let e3 = Entity::new(3, 0);
        trace.begin_staged(1);
        trace.stage_substep_with(3, |out| {
            out.push(sample(e2, Some(e3), 2.0));
            out.push(sample(e1, None, 1.0));
            out.push(sample(e1, Some(e2), 1.5));
        });
        trace.commit_staged();
        assert_eq!(trace.dropped(), 1);
        assert_eq!(trace.samples().len(), 2);
        let retained: Vec<_> = trace.last_tick_samples().collect();
        assert_eq!((retained[0].owner, retained[0].target), (e1, Some(e2)));
        assert_eq!((retained[1].owner, retained[1].target), (e2, Some(e3)));

        trace.commit_empty_tick(2);
        assert_eq!(trace.last_tick(), Some(2));
        assert_eq!(trace.last_tick_samples().count(), 0);
        assert_eq!(trace.drain().len(), 2);
        trace.clear();
        assert_eq!(trace.last_tick(), None);
        assert_eq!(trace.dropped(), 0);
    }

    #[test]
    fn cholesky_overflow_safe_and_rayleigh_quotient_guard() {
        // Overflow-safe guard on huge entries: diag([1e300, 1e300, 1e308]) has ratio 1e8 <= 1e14.
        let x = cholesky_solve_3x3(
            diag_mat3([1.0e300, 1.0e300, 1.0e308]),
            [1.0e300, 1.0e300, 1.0e308],
        )
        .expect("overflow-safe condition guard should accept ratio 1e8");
        assert!(approx_vec3(x, [1.0, 1.0, 1.0], 1.0e-12));
        assert!(
            cholesky_solve_3x3(
                diag_mat3([1.0e292, 1.0e292, 1.0e308]),
                [1.0e292, 1.0e292, 1.0e308],
            )
            .is_none()
        );

        let owner = Entity::new(1, 0);
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];

        // Nearly-collinear massive+light-inertia pins must hit Rayleigh guard -> fallback.
        for anchor in [
            Vec3::new(10_000.0, 0.03, 0.0),
            Vec3::new(10_000.0, 0.01, 0.0),
        ] {
            let con = DistanceConstraint::pin_to_point(Vec3::ZERO, anchor);
            let mut c = prepare_constraint_substep(
                &con,
                owner,
                0,
                None,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                0,
                2,
                2.0 * sub_dt,
                sub_dt,
            );
            let dj = solve_constraint_velocity_f64(
                &mut c,
                [1.0, -2.0, 3.0],
                [0.0; 3],
                1.0e-6,
                diag_mat3([1.0e9, 1.0e9, 1.0e9]),
                [0.0; 3],
                [0.0; 3],
                0.0,
                ZERO_MAT3,
                sub_dt,
            );
            assert!(
                c.used_fallback,
                "anchor {anchor:?} must trigger Rayleigh-quotient fallback"
            );
            assert!(dj.iter().all(|v| v.is_finite()));
            assert!(c.acc_lambda_3.iter().all(|v| v.is_finite()));
        }

        // Well-conditioned unit-mass control with large lever arm stays on Cholesky (2e8 <= 1e14).
        let ctrl_con =
            DistanceConstraint::pin_to_point(Vec3::ZERO, Vec3::new(10_000.0, 10_000.0, 0.0));
        let mut ctrl = prepare_constraint_substep(
            &ctrl_con,
            owner,
            0,
            None,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            2,
            2.0 * sub_dt,
            sub_dt,
        );
        let dj_ctrl = solve_constraint_velocity_f64(
            &mut ctrl,
            [1.0, -2.0, 3.0],
            [0.0; 3],
            1.0,
            diag_mat3([1.0, 1.0, 1.0]),
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(!ctrl.used_fallback);
        assert!(dj_ctrl.iter().all(|v| v.is_finite()));

        // P2-4: 1-DOF non-finite denom poisons acc_lambda_1 and returns NaN, while finite tiny
        // denom <= 1e-30 returns zero cleanly.
        let one_dof_con = DistanceConstraint::new_fixed_length(1.0).with_target_point(Vec3::X);
        let mut inf_c = prepare_constraint_substep(
            &one_dof_con,
            owner,
            0,
            None,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            1,
            sub_dt,
            sub_dt,
        );
        let dj_inf = solve_constraint_velocity_f64(
            &mut inf_c,
            [1.0, 0.0, 0.0],
            [0.0; 3],
            f64::MAX,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            f64::MAX,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(inf_c.acc_lambda_1.is_nan());
        assert!(dj_inf.iter().all(|v| v.is_nan()));

        let mut tiny_c = prepare_constraint_substep(
            &one_dof_con,
            owner,
            0,
            None,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            1,
            sub_dt,
            sub_dt,
        );
        let dj_tiny = solve_constraint_velocity_f64(
            &mut tiny_c,
            [1.0, 0.0, 0.0],
            [0.0; 3],
            1.0e-32,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert_eq!(dj_tiny, [0.0; 3]);
        assert_eq!(tiny_c.acc_lambda_1, 0.0);
    }

    #[test]
    fn compliant_max_length_coincident_and_transverse_crossing() {
        let owner = Entity::new(1, 0);
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let con = DistanceConstraint::new_max_length(1.0)
            .with_target_point(Vec3::ZERO)
            .with_compliance(0.01);

        // Coincident start (dist_k == 0.0) crossing taut along -X -> dir must use err_vec_end (+X).
        let mut coinc = prepare_constraint_substep(
            &con,
            owner,
            0,
            None,
            [0.0; 3],
            id_rot,
            [0.0; 3],
            id_rot,
            [-1.2, 0.0, 0.0],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            1,
            sub_dt,
            sub_dt,
        );
        assert!(coinc.active);
        assert_eq!(coinc.distance, 0.0);
        assert!(approx_vec3(coinc.dir, [1.0, 0.0, 0.0], 1.0e-12));
        let dj_coinc = solve_constraint_velocity_f64(
            &mut coinc,
            [-1.2 / sub_dt, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(coinc.acc_lambda_1 > 0.0);
        assert!(dj_coinc[0] > 0.0);

        // Pure transverse slack-to-taut crossing: (0.5, 0, 0) -> (0.5, 1.2, 0), dist_free = 1.3.
        let mut trans = prepare_constraint_substep(
            &con,
            owner,
            0,
            None,
            [0.5, 0.0, 0.0],
            id_rot,
            [0.0; 3],
            id_rot,
            [0.5, 1.2, 0.0],
            id_rot,
            [0.0; 3],
            id_rot,
            0,
            1,
            sub_dt,
            sub_dt,
        );
        assert!(trans.active);
        assert!(approx_vec3(
            trans.dir,
            [-0.5 / 1.3, -1.2 / 1.3, 0.0],
            1.0e-12
        ));
        let dj_trans = solve_constraint_velocity_f64(
            &mut trans,
            [0.0, 1.2 / sub_dt, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(trans.acc_lambda_1 > 0.0);
        assert!(dj_trans[1] < 0.0);
    }

    #[test]
    fn two_body_pin_rayleigh_plane_normal_and_bisector_counterexamples() {
        let owner = Entity::new(1, 0);
        let target = Entity::new(2, 0);
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let pin_con = DistanceConstraint::pin_to_entity(target, Vec3::ZERO, Vec3::ZERO);

        let principal_mat3 = |axis: [f64; 3], diag: [f64; 3]| -> [[f64; 3]; 3] {
            let u0 = scale3(axis, 1.0 / len3(axis));
            let (u1, u2) = tangent_basis_f64(u0);
            let mut m = ZERO_MAT3;
            for (u, d) in [(u0, diag[0]), (u1, diag[1]), (u2, diag[2])] {
                if d == 0.0 {
                    continue;
                }
                for r in 0..3 {
                    for col in 0..3 {
                        m[r][col] += d * u[r] * u[col];
                    }
                }
            }
            m
        };

        let make_pin = |r_a: [f64; 3], r_b: [f64; 3]| {
            let mut c = prepare_constraint_substep(
                &pin_con,
                owner,
                0,
                Some(1),
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                0,
                2,
                2.0 * sub_dt,
                sub_dt,
            );
            c.r_a = r_a;
            c.r_b = r_b;
            c
        };

        // Counterexample A1: valid anisotropic AngularBody (m=1e6, I=[1e-9, 1e6, 1e6])
        // with low-inertia axis w = normalize([1, 1e-6, 1e-6]) == normalize(u_a x u_b).
        let inv_i_a1 = principal_mat3([1.0, 1.0e-6, 1.0e-6], [1.0e9, 1.0e-6, 1.0e-6]);
        let mut c_a1 = make_pin(
            [0.0, 7071.0678, -7071.0678],
            [-0.014_142_136, 7071.0678, 7071.0678],
        );
        let dj_a1 = solve_constraint_velocity_f64(
            &mut c_a1,
            [1.0, -2.0, 3.0],
            [0.0; 3],
            1.0e-6,
            inv_i_a1,
            [0.0; 3],
            [0.0; 3],
            1.0e-6,
            inv_i_a1,
            sub_dt,
        );
        assert!(
            c_a1.used_fallback,
            "Counterexample A (anisotropic) must trigger plane-normal Rayleigh fallback"
        );
        assert!(dj_a1.iter().all(|v| v.is_finite()));
        assert!(c_a1.acc_lambda_3.iter().all(|v| v.is_finite()));

        // Counterexample A2: rank-deficient diag(1e9, 0.0, 0.0) aligned with w = normalize([1, 1e-4, 1e-4]).
        let inv_i_a2 = principal_mat3([1.0, 1.0e-4, 1.0e-4], [1.0e9, 0.0, 0.0]);
        let mut c_a2 = make_pin(
            [0.0, 7071.0678, -7071.0678],
            [-std::f64::consts::SQRT_2, 7071.0678, 7071.0678],
        );
        let dj_a2 = solve_constraint_velocity_f64(
            &mut c_a2,
            [1.0, -2.0, 3.0],
            [0.0; 3],
            1.0e-6,
            inv_i_a2,
            [0.0; 3],
            [0.0; 3],
            1.0e-6,
            inv_i_a2,
            sub_dt,
        );
        assert!(
            c_a2.used_fallback,
            "Counterexample A (rank-deficient) must trigger plane-normal Rayleigh fallback"
        );
        assert!(dj_a2.iter().all(|v| v.is_finite()));
        assert!(c_a2.acc_lambda_3.iter().all(|v| v.is_finite()));

        // Counterexample B: isotropic m=1e6, I=splat(1e-9), tiny-angle lever arms caught by bisector.
        let inv_i_b = diag_mat3([1.0e9, 1.0e9, 1.0e9]);
        let mut c_b = make_pin([10_000.0, 0.0, 0.0], [10_000.0, 0.0015, 0.0]);
        let dj_b = solve_constraint_velocity_f64(
            &mut c_b,
            [0.0, 0.0, 1.0],
            [0.0; 3],
            1.0e-6,
            inv_i_b,
            [0.0; 3],
            [0.0; 3],
            1.0e-6,
            inv_i_b,
            sub_dt,
        );
        assert!(
            c_b.used_fallback,
            "Counterexample B must trigger bisector Rayleigh fallback"
        );
        assert!(dj_b.iter().all(|v| v.is_finite()));
        assert!(c_b.acc_lambda_3.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn one_dof_max_length_non_finite_delta_poisons_lambda() {
        let owner = Entity::new(1, 0);
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let con = DistanceConstraint::new_max_length(1.0).with_target_point(Vec3::ZERO);

        let make_taut = || {
            prepare_constraint_substep(
                &con,
                owner,
                0,
                None,
                [1.5, 0.0, 0.0],
                id_rot,
                [0.0; 3],
                id_rot,
                [1.5, 0.0, 0.0],
                id_rot,
                [0.0; 3],
                id_rot,
                0,
                1,
                sub_dt,
                sub_dt,
            )
        };

        // rhs = NaN -> delta = NaN must poison acc_lambda_1 and return NaN (not 0.0).
        let mut c_nan = make_taut();
        let dj_nan = solve_constraint_velocity_f64(
            &mut c_nan,
            [f64::NAN, 0.0, 0.0],
            [0.0; 3],
            1.0,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(c_nan.acc_lambda_1.is_nan());
        assert!(dj_nan.iter().all(|v| v.is_nan()));

        // rhs = -MAX, denom = 1e-3 -> delta = NEG_INFINITY must poison acc_lambda_1 (not clamp to 0.0).
        let mut c_neginf = make_taut();
        let dj_neginf = solve_constraint_velocity_f64(
            &mut c_neginf,
            [f64::MAX, 0.0, 0.0],
            [0.0; 3],
            1.0e-3,
            ZERO_MAT3,
            [0.0; 3],
            [0.0; 3],
            0.0,
            ZERO_MAT3,
            sub_dt,
        );
        assert!(c_neginf.acc_lambda_1.is_nan());
        assert!(dj_neginf.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn universal_cholesky_spectral_bound_catches_counterexample_c_p2_1_and_bad_inputs() {
        let owner = Entity::new(1, 0);
        let target = Entity::new(2, 0);
        let sub_dt = 1.0 / 120.0;
        let id_rot = [0.0, 0.0, 0.0, 1.0];
        let pin_con = DistanceConstraint::pin_to_entity(target, Vec3::ZERO, Vec3::ZERO);

        let rotate_diag_mat3 = |q: [f64; 4], diag: [f64; 3]| -> [[f64; 3]; 3] {
            let axes = [
                quat_rotate_f64(q, [1.0, 0.0, 0.0]),
                quat_rotate_f64(q, [0.0, 1.0, 0.0]),
                quat_rotate_f64(q, [0.0, 0.0, 1.0]),
            ];
            let mut m = ZERO_MAT3;
            for (u, d) in axes.iter().zip(diag) {
                for r in 0..3 {
                    for col in 0..3 {
                        m[r][col] += d * u[r] * u[col];
                    }
                }
            }
            m
        };

        let make_pin = |r_a: [f64; 3], r_b: [f64; 3]| {
            let mut c = prepare_constraint_substep(
                &pin_con,
                owner,
                0,
                Some(1),
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                [0.0; 3],
                id_rot,
                0,
                2,
                2.0 * sub_dt,
                sub_dt,
            );
            c.r_a = r_a;
            c.r_b = r_b;
            c
        };

        // Counterexample C: m=1e6, I=[1e-9, 1e6, 1e6], theta=1e-4 and theta=0.04,
        // r_a=[0, 0, 10_000], r_b=[0, 10_000, 0].
        let inv_i_local = [1.0e9, 1.0e-6, 1.0e-6];
        let inv_ib_c = diag_mat3(inv_i_local);
        let r_a_c = [0.0, 0.0, 10_000.0];
        let r_b_c = [0.0, 10_000.0, 0.0];
        for theta in [1.0e-4_f32, 0.04_f32] {
            let q_a = crate::angular::quat_to_f64(scrim_math::spatial::quat_from_rotation_z(theta));
            let inv_ia_c = rotate_diag_mat3(q_a, inv_i_local);
            let k =
                symmetric_pin_delassus(1.0e-6, 1.0e-6, inv_ia_c, inv_ib_c, r_a_c, r_b_c, 0.0, 1.0);
            assert!(
                cholesky_solve_3x3(k, [1.0, -2.0, 3.0]).is_none(),
                "Counterexample C (theta={theta}) must be rejected by cholesky_solve_3x3"
            );
            let mut c = make_pin(r_a_c, r_b_c);
            let dj = solve_constraint_velocity_f64(
                &mut c,
                [1.0, -2.0, 3.0],
                [0.0; 3],
                1.0e-6,
                inv_ia_c,
                [0.0; 3],
                [0.0; 3],
                1.0e-6,
                inv_ib_c,
                sub_dt,
            );
            assert!(
                c.used_fallback,
                "Counterexample C (theta={theta}) must set used_fallback=true"
            );
            assert!(dj.iter().all(|v| v.is_finite()));
            assert!(c.acc_lambda_3.iter().all(|v| v.is_finite()));
        }

        // P2-1: m=1e6, I_a=1e-9, I_b=1.5e-9, r_a=[10_000, 0, 0], r_b=[10_000, 0.0020, 0].
        let inv_ia_p21 = diag_mat3([1.0e9, 1.0e9, 1.0e9]);
        let inv_ib_p21 = diag_mat3([1.0 / 1.5e-9, 1.0 / 1.5e-9, 1.0 / 1.5e-9]);
        let r_a_p21 = [10_000.0, 0.0, 0.0];
        let r_b_p21 = [10_000.0, 0.0020, 0.0];
        let k_p21 = symmetric_pin_delassus(
            1.0e-6, 1.0e-6, inv_ia_p21, inv_ib_p21, r_a_p21, r_b_p21, 0.0, 1.0,
        );
        assert!(
            cholesky_solve_3x3(k_p21, [0.0, 0.0, 1.0]).is_none(),
            "P2-1 must be rejected by cholesky_solve_3x3"
        );
        let mut c_p21 = make_pin(r_a_p21, r_b_p21);
        let dj_p21 = solve_constraint_velocity_f64(
            &mut c_p21,
            [0.0, 0.0, 1.0],
            [0.0; 3],
            1.0e-6,
            inv_ia_p21,
            [0.0; 3],
            [0.0; 3],
            1.0e-6,
            inv_ib_p21,
            sub_dt,
        );
        assert!(c_p21.used_fallback, "P2-1 must set used_fallback=true");
        assert!(dj_p21.iter().all(|v| v.is_finite()));
        assert!(c_p21.acc_lambda_3.iter().all(|v| v.is_finite()));

        // Tiny-scale normalization without underflow, plus non-finite off-diagonal / rhs guards.
        let x_tiny = cholesky_solve_3x3(
            diag_mat3([1.0e-300, 1.0e-300, 1.0e-288]),
            [1.0e-300, 2.0e-300, 3.0e-288],
        )
        .expect("tiny-scale ratio 1e12 should solve cleanly");
        assert!(approx_vec3(x_tiny, [1.0, 2.0, 3.0], 1.0e-12));
        assert!(
            cholesky_solve_3x3(
                diag_mat3([1.0e-300, 1.0e-300, 1.0e-284]),
                [1.0e-300, 1.0e-300, 1.0e-284],
            )
            .is_none()
        );
        assert!(
            cholesky_solve_3x3(
                [[2.0, f64::NAN, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                [1.0, 1.0, 1.0],
            )
            .is_none()
        );
        assert!(
            cholesky_solve_3x3(
                [[2.0, 0.0, 0.0], [f64::INFINITY, 2.0, 0.0], [0.0, 0.0, 2.0]],
                [1.0, 1.0, 1.0],
            )
            .is_none()
        );
        assert!(cholesky_solve_3x3(diag_mat3([2.0, 2.0, 2.0]), [1.0, f64::NAN, 1.0]).is_none());
    }
}
