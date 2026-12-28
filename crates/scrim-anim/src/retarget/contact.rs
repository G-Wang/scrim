//! Coupled multi-contact Levenberg–Marquardt (LM) grasp/contact optimizer,
//! Coulomb friction-cone force solver, and Ferrari–Canny force-closure QA
//! (`scrim-anim::retarget::contact`).
//!
//! Solves directly in reduced rotational generalized coordinates `q ∈ ℝ^d`
//! (`d <= MAX_ACTIVE_DOFS = 32`) so every bone length is preserved to machine
//! precision (zero bone stretch), with:
//! - Coarse-to-fine SDF radius smoothing and leaky approach gradients;
//! - Asymmetric pad target seating depth & one-sided non-pad guard barriers;
//! - Pad outward-normal alignment with optional exact analytical `SdfNode::hessian`;
//! - C^1 anti-release-gated quasi-static wrench-balance opposition surrogate;
//! - Pairwise bone-capsule non-penetration via [`closest_points_segment_segment_f64`];
//! - Unilateral contact-overridable linear tendon/synergy couplings;
//! - Fixed-order `f64` normal equations and unpivoted in-place `LDL^T` factorization;
//! - 8-step block projected Gauss–Seidel Coulomb friction-cone post-pass emitting physical
//!   normal/tangential pad forces ready for Layer 3a soft-pad mechanics;
//! - Exact deterministic `f64` Ferrari–Canny `ε` force-closure evaluation.
//!
//! Purely stateless across timeline seeking and `Sim::snapshot`/`restore`,
//! `#![forbid(unsafe_code)]`, zero `HashMap`/`HashSet`, zero Cargo coupling with
//! `scrim-physics` or `scrim-render`.

use std::collections::BTreeMap;

use scrim_core::Error;
use scrim_math::bits::canonical_f64;
use scrim_math::dmath::{self, clamp_f64, max_f64, min_f64};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::rng::SplitMix;
use scrim_math::sdf::{SdfNode, ValidatedSdf, closest_points_segment_segment_f64};

use crate::anim_err;
use crate::retarget::constraints::{
    CouplingMode, JointLimitSpec, LinearJointCoupling, MAX_ACTIVE_DOFS,
    coupling_residual_and_weight, validate_coupling_system,
};
use crate::retarget::fit::{
    BoneCapsuleSpec, LeverArmSeatConfig, MAX_CAPSULE_SPECS, MAX_SELF_COLLISION_PAIRS,
    seat_chain_lever_arm_sdf,
};
use crate::skeleton::{LocalPose, ModelPose, Skeleton};
use crate::types::{MAX_ANIM_COORD, canon_f32, canon_vec3, vec3_in_range};

/// Maximum contact pads per coupled solve island.
pub const MAX_CONTACT_PADS: usize = 64;

/// Maximum Levenberg–Marquardt outer iterations.
pub const MAX_LM_ITERS: u32 = 16;

/// Maximum Levenberg–Marquardt damping retries per iteration.
pub const MAX_LM_RETRIES: u32 = 4;

/// Maximum projected-gradient iterations for the Coulomb friction-cone post-pass.
pub const MAX_FRICTION_ITERS: u32 = 16;

/// Maximum unit probe directions in [`evaluate_ferrari_canny_epsilon`].
pub const MAX_FORCE_CLOSURE_DIRECTIONS: usize = 512;

/// Minimum characteristic object radius (`m`) for torque normalization.
const MIN_CHAR_RADIUS: f32 = 1e-3;

/// Maximum per-axis magnitude for external force (`N`) / torque (`N·m`) loads so `f32`
/// post-solve force diagnostics cannot overflow to infinity.
const MAX_EXTERNAL_LOAD: f32 = 1e9;

/// Precomputed `cos(k * pi / 4)` for 8-sided Coulomb friction-cone linearization.
const COS8: [f64; 8] = [
    1.0,
    std::f64::consts::FRAC_1_SQRT_2,
    0.0,
    -std::f64::consts::FRAC_1_SQRT_2,
    -1.0,
    -std::f64::consts::FRAC_1_SQRT_2,
    0.0,
    std::f64::consts::FRAC_1_SQRT_2,
];

/// Precomputed `sin(k * pi / 4)` for 8-sided Coulomb friction-cone linearization.
const SIN8: [f64; 8] = [
    0.0,
    std::f64::consts::FRAC_1_SQRT_2,
    1.0,
    std::f64::consts::FRAC_1_SQRT_2,
    0.0,
    -std::f64::consts::FRAC_1_SQRT_2,
    -1.0,
    -std::f64::consts::FRAC_1_SQRT_2,
];

/// Rig-agnostic contact pad or dorsal non-penetration guard attached to one bone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPadSpec {
    /// Index into `Skeleton::bones()`.
    pub bone_idx: u16,
    /// Sample point in bone-local coordinates (`m`).
    pub local_point: Vec3,
    /// Unit outward pad normal in bone-local coordinates.
    pub local_normal: Vec3,
    /// Desired signed SDF value (`m`): `0.0` rigid jaw, negative (`-0.0015..-0.003`)
    /// soft fingertip/palm seating depth, positive (`+0.001`) non-pad dorsal guard.
    pub target_depth: f32,
    /// Seating pull stiffness (`>= 0.0`; set `0.0` for pure one-sided non-penetration guard).
    pub seat_weight: f32,
    /// Over-penetration stiffness (`>= 0.0`, applied when `e_i < 0`).
    pub pen_weight: f32,
    /// Contact normal alignment stiffness (`>= 0.0`; `0.0` for guards).
    pub align_weight: f32,
    /// Coulomb friction coefficient (`>= 0.0`, default `0.7`).
    pub friction_mu: f32,
    /// Relative nominal inward push strength `s_i >= 0.0` in the wrench-opposition surrogate.
    pub opposition_strength: f32,
    /// When `false`, this pad is disengaged (contributes zero contact/wrench/override energy).
    pub contact_enabled: bool,
}

/// Configuration parameters for [`solve_multi_contact_lm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSolverConfig {
    /// Outer LM iterations (`0..=MAX_LM_ITERS`, default `8`; `0` runs read-only diagnostics).
    pub max_iters: u32,
    /// Damping retries per iteration on rejected trial steps (`0..=MAX_LM_RETRIES`, default `3`).
    pub max_retries: u32,
    /// Coarse-to-fine SDF smoothing radius `r_0 >= 0.0` (`m`, default `0.008`; ramps linearly
    /// to `0.0` over the first half of `max_iters`, leaving the second half on the exact surface).
    pub coarse_start_radius: f32,
    /// Near-surface band `delta_near > 0.0` (`m`, default `0.015`) for full `seat_weight`.
    pub near_band: f32,
    /// Leaky approach gradient multiplier `alpha_leak ∈ [0.0, 1.0]` beyond `near_band` (default `0.1`).
    pub leaky_alpha: f32,
    /// Signed distance (`m`) at which smoothstep engagement starts (`> -sat_depth`, default `0.004`).
    pub engage_dist: f32,
    /// Penetration depth (`m >= 0.0`) at which engagement saturates at `1.0` (default `0.002`).
    pub sat_depth: f32,
    /// Wrench net-force balance weight (`>= 0.0`, default `0.02`).
    pub wrench_force_weight: f32,
    /// Wrench net-torque balance weight (`>= 0.0`, default `0.02`).
    pub wrench_torque_weight: f32,
    /// Pairwise bone-capsule self-collision barrier weight (`>= 0.0`, default `20_000.0`,
    /// scaled for meter-squared barrier residuals so `1 mm` overlap outweighs prior/alignment terms).
    pub self_collision_weight: f32,
    /// Extra pairwise self-collision separation clearance (`m >= 0.0`, default `0.0`).
    pub self_clearance: f32,
    /// Soft pose prior weight pulling `q` toward `q_ref` (`>= 0.0`, default `1e-3`).
    pub pose_prior_weight: f32,
    /// Characteristic object radius `L_char > 1e-3` (`m`, default `0.05`) normalizing torque.
    pub characteristic_radius: f32,
    /// Object center of mass in model space (`m`) for torque lever arms.
    pub com_world: Vec3,
    /// Net external force load (e.g. gravity `[0, -m*g, 0]`, default `Vec3::ZERO`).
    pub ext_force: Vec3,
    /// Net external torque load (default `Vec3::ZERO`).
    pub ext_torque: Vec3,
    /// Initial LM damping `lambda ∈ [1e-6, 1e6]` (default `1e-2`).
    pub lm_lambda_init: f32,
    /// Early-exit `L_inf` angular tolerance (`rad >= 0.0`, default `1e-4`, only when `r_t == 0`).
    pub step_tol_rad: f32,
    /// Include exact analytical `SdfNode::hessian` in alignment & wrench Jacobians (default `true`).
    pub use_sdf_hessian: bool,
    /// Projected-gradient iterations for Coulomb friction-cone post-pass (`0..=MAX_FRICTION_ITERS`, default `8`).
    pub friction_cone_iters: u32,
    /// Optional stateless lever-arm SDF seating warm-start before LM (default `None`).
    pub warm_start_lever_arm: Option<LeverArmSeatConfig>,
}

impl Default for ContactSolverConfig {
    fn default() -> Self {
        Self {
            max_iters: 8,
            max_retries: 3,
            coarse_start_radius: 0.008,
            near_band: 0.015,
            leaky_alpha: 0.1,
            engage_dist: 0.004,
            sat_depth: 0.002,
            wrench_force_weight: 0.02,
            wrench_torque_weight: 0.02,
            self_collision_weight: 20_000.0,
            self_clearance: 0.0,
            pose_prior_weight: 1e-3,
            characteristic_radius: 0.05,
            com_world: Vec3::ZERO,
            ext_force: Vec3::ZERO,
            ext_torque: Vec3::ZERO,
            lm_lambda_init: 1e-2,
            step_tol_rad: 1e-4,
            use_sdf_hessian: true,
            friction_cone_iters: 8,
            warm_start_lever_arm: None,
        }
    }
}

/// Per-pad post-solve geometry, alignment, engagement, curvature, and contact force report.
///
/// Designed as a plain value struct so Layer 3a (`soft_pad`) consumes contact mechanics
/// directly with zero Cargo coupling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadContactDiagnostic {
    /// Index into the caller's `pads` slice.
    pub pad_idx: u16,
    /// Owning bone index in `Skeleton::bones()`.
    pub bone_idx: u16,
    /// Whether this pad was enabled during the solve.
    pub enabled: bool,
    /// Exact SDF signed distance `φ(p_i)` (`m`).
    pub signed_distance: f32,
    /// Non-negative air gap `max(0, φ(p_i))` (`m`).
    pub gap: f32,
    /// Non-negative indentation depth `max(0, -φ(p_i))` (`m`).
    pub penetration: f32,
    /// Signed offset from desired target depth `φ(p_i) - target_depth` (`m`).
    pub target_error: f32,
    /// Angle (`deg`) between outward pad normal `n_i` and inward prop normal `-∇φ(p_i)`.
    pub normal_alignment_deg: f32,
    /// Smoothstep engagement `α_i ∈ [0.0, 1.0]` (`0.0` when disabled).
    pub engagement_alpha: f32,
    /// Final model-space pad sample position (`m`).
    pub world_point: Vec3,
    /// Final model-space outward pad unit normal.
    pub world_normal: Vec3,
    /// Outward prop SDF unit normal `∇φ(p_i)`.
    pub sdf_normal: Vec3,
    /// Prop local minimum curvature radius at `p_i` (`f32::INFINITY` on planes/flat faces).
    pub min_curvature_radius: f32,
    /// Solved contact force vector applied by this pad onto the prop (friction-cone post-pass).
    pub force_world: Vec3,
    /// Normal inward push component `f_n >= 0.0`.
    pub normal_force: f32,
    /// Tangential shear force component `f_t` obeying `||f_t|| <= mu * f_n`.
    pub tangent_force: Vec3,
}

/// Summary report emitted by [`solve_multi_contact_lm`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContactSolveReport {
    /// Outer LM iterations executed.
    pub iterations: u32,
    /// Number of accepted LM steps.
    pub accepted_steps: u32,
    /// Number of rejected damping trials.
    pub rejected_steps: u32,
    /// Exact objective energy at `r_t = 0.0` before LM.
    pub initial_energy: f64,
    /// Exact objective energy at `r_t = 0.0` after LM.
    pub final_energy: f64,
    /// Energy trace recorded at the active iteration's `r_t` (monotone non-increasing
    /// whenever `coarse_start_radius == 0.0` or across `r_t == 0.0` polish steps).
    pub energy_trace: Vec<f64>,
    /// Worst `|φ(p_i) - target_depth|` across enabled seating pads (`seat_weight > 0`).
    pub max_seat_error: f32,
    /// Worst penetration beyond `target_depth` (`max(0, target_depth - φ(p_i))`) across
    /// enabled non-pad guards (`seat_weight == 0`).
    pub max_guard_penetration: f32,
    /// Worst pairwise bone-capsule self-penetration (`m`).
    pub max_self_penetration: f32,
    /// Worst bone length deviation across the skeleton (`<= 1e-5` m; pure rotation solve).
    pub max_bone_stretch: f32,
    /// Final net force balance residual `||Σ f_i + ext_force||` from the friction-cone pass.
    pub wrench_force_residual: f32,
    /// Final normalized net torque balance residual `||Σ r_i × f_i + ext_torque|| / L_char`.
    pub wrench_torque_residual: f32,
    /// Per-pad post-solve diagnostics (ordered identically to input `pads`).
    pub pads: Vec<PadContactDiagnostic>,
}

/// Ferrari–Canny `L_2` wrench-space force-closure diagnostic report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceClosureReport {
    /// `true` iff the origin lies strictly inside the convex hull of linearized contact wrenches.
    pub is_force_closure: bool,
    /// Minimum Euclidean distance from `0` to `conv(W)` (`<= 1e-4` when `is_force_closure`).
    pub origin_simplex_distance: f64,
    /// Ferrari–Canny inscribed 6D ball radius `ε = min_{||u||=1} max_{w ∈ W} u^T w`
    /// (`> 0.0` iff force closure).
    pub epsilon: f64,
    /// Unit 6D wrench direction achieving the minimum support `ε`.
    pub worst_direction: [f64; 6],
    /// Number of linearized 6D primitive wrenches evaluated.
    pub wrench_count: usize,
}

/// Analytical objective evaluation snapshot for Oracle #1 FD parity verification.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactObjectiveSample {
    /// Total scalar objective energy `E(q)` at `sdf_radius_offset`.
    pub energy: f64,
    /// Exact analytical gradient `∇_q E(q)` (`len == d`, `f64`).
    pub gradient: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Small f64 scalar vector/matrix helpers (zero DVec*/DQuat/DMat*, zero mul_add)
// ---------------------------------------------------------------------------

#[inline]
fn v3_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[inline]
fn f64_to_v3(v: [f64; 3]) -> Vec3 {
    canon_vec3(Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32))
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
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-12 && l.is_finite() {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        fallback
    }
}

#[inline]
fn mat3_mul_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        (m[0][0] * v[0] + m[0][1] * v[1]) + m[0][2] * v[2],
        (m[1][0] * v[0] + m[1][1] * v[1]) + m[1][2] * v[2],
        (m[2][0] * v[0] + m[2][1] * v[1]) + m[2][2] * v[2],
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
fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    ((a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])) + (a[4] * b[4] + a[5] * b[5])
}

#[inline]
fn smoothstep_engage(phi: f64, engage_dist: f64, sat_depth: f64) -> (f64, f64) {
    // Maps phi in [engage_dist, -sat_depth] -> alpha in [0, 1].
    let den = -sat_depth - engage_dist; // strictly < 0
    let u = clamp_f64((phi - engage_dist) / den, 0.0, 1.0);
    let alpha = u * u * (3.0 - 2.0 * u);
    let dalpha = if u > 0.0 && u < 1.0 {
        6.0 * u * (1.0 - u) / den
    } else {
        0.0
    };
    (alpha, dalpha)
}

#[inline]
fn smoothstep_01(x: f64) -> (f64, f64) {
    let u = clamp_f64(x, 0.0, 1.0);
    let val = u * u * (3.0 - 2.0 * u);
    let deriv = if u > 0.0 && u < 1.0 {
        6.0 * u * (1.0 - u)
    } else {
        0.0
    };
    (val, deriv)
}

#[inline]
fn tangent_basis_from_normal(n_in: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if n_in[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t1 = normalize3_or(cross3(ref_v, n_in), [1.0, 0.0, 0.0]);
    let t2 = normalize3_or(cross3(n_in, t1), [0.0, 0.0, 1.0]);
    (t1, t2)
}

#[inline]
fn world_capsule(cap: &BoneCapsuleSpec, model: &ModelPose) -> ([f64; 3], [f64; 3], f64) {
    let trs = model.bones[cap.bone_idx as usize];
    let a = v3_f64(trs.transform_point(cap.local_a));
    let b = v3_f64(trs.transform_point(cap.local_b));
    let scale_max = dmath::max(trs.scale.x, dmath::max(trs.scale.y, trs.scale.z));
    let eff_r = f64::from(cap.radius) * f64::from(scale_max);
    (a, b, eff_r)
}

fn sync_pose_from_q(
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

fn measure_bone_lengths(skeleton: &Skeleton, model: &ModelPose) -> Vec<f64> {
    let bones = skeleton.bones();
    let mut lens = vec![0.0_f64; bones.len()];
    for (idx, b) in bones.iter().enumerate() {
        if let Some(p) = b.parent {
            let d = sub3(
                v3_f64(model.bones[idx].translation),
                v3_f64(model.bones[p as usize].translation),
            );
            lens[idx] = len3(d);
        }
    }
    lens
}

/// Validates all inputs for [`solve_multi_contact_lm`] and [`evaluate_contact_objective`]
/// atomically before any pose mutation.
struct ValidatedProblem<'a> {
    dof_map: BTreeMap<(u16, u8), usize>,
    capsule_map: BTreeMap<u16, usize>,
    validated_sdf: ValidatedSdf<'a>,
    spec_offsets: Vec<usize>,
    bone_dof_mask: Vec<u32>,
    work_local_bones: Vec<crate::skeleton::Trs>,
    unit_pad_normals: Vec<[f64; 3]>,
    override_pad_mask: u64,
}

#[allow(clippy::too_many_arguments)]
fn validate_problem<'a>(
    label: &str,
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    pads: &[ContactPadSpec],
    capsules: &[BoneCapsuleSpec],
    self_collision_pairs: &[(u16, u16)],
    target_sdf: &'a SdfNode,
    config: &ContactSolverConfig,
    q_ref: &[f32],
    local_pose: &LocalPose,
    q: &[f32],
) -> Result<ValidatedProblem<'a>, Error> {
    let bone_count = skeleton.bone_count();
    if local_pose.bones.len() != bone_count {
        return Err(anim_err(format!(
            "{label}: local_pose has {} bones, skeleton has {bone_count}",
            local_pose.bones.len()
        )));
    }
    let mut work_local_bones = Vec::with_capacity(bone_count);
    for (idx, trs) in local_pose.bones.iter().enumerate() {
        let clean = trs.validated(&format!("{label} local_pose.bones[{idx}]"))?;
        let s = clean.scale;
        let max_s = dmath::max(s.x, dmath::max(s.y, s.z));
        let min_s = dmath::min(s.x, dmath::min(s.y, s.z));
        if (max_s - min_s) / max_s > 1e-4 {
            return Err(anim_err(format!(
                "{label}: local_pose.bones[{idx}].scale={s:?} must be uniform"
            )));
        }
        work_local_bones.push(clean);
    }

    let dof_map = validate_coupling_system(specs, couplings, bone_count)?;
    let d = dof_map.len();
    if q.len() != d || q_ref.len() != d {
        return Err(anim_err(format!(
            "{label}: q.len()={} and q_ref.len()={} must both match total active DOFs ({d})",
            q.len(),
            q_ref.len()
        )));
    }
    for (idx, (&v, &vr)) in q.iter().zip(q_ref.iter()).enumerate() {
        if !v.is_finite() || !vr.is_finite() {
            return Err(anim_err(format!(
                "{label}: q[{idx}]={v} and q_ref[{idx}]={vr} must be finite"
            )));
        }
    }

    if pads.len() > MAX_CONTACT_PADS {
        return Err(anim_err(format!(
            "{label}: {} pads exceeds MAX_CONTACT_PADS ({MAX_CONTACT_PADS})",
            pads.len()
        )));
    }
    let mut unit_pad_normals = Vec::with_capacity(pads.len());
    for (idx, pad) in pads.iter().enumerate() {
        if (pad.bone_idx as usize) >= bone_count {
            return Err(anim_err(format!(
                "{label}: pads[{idx}].bone_idx={} out of bounds ({bone_count})",
                pad.bone_idx
            )));
        }
        if !vec3_in_range(pad.local_point, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
            return Err(anim_err(format!(
                "{label}: pads[{idx}].local_point={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                pad.local_point
            )));
        }
        let n_f64 = v3_f64(pad.local_normal);
        let n_l2 = dot3(n_f64, n_f64);
        if !pad.local_normal.is_finite() || !n_l2.is_finite() || (n_l2 - 1.0).abs() > 1e-4 {
            return Err(anim_err(format!(
                "{label}: pads[{idx}].local_normal={:?} must be a finite unit vector",
                pad.local_normal
            )));
        }
        let inv_n = 1.0 / n_l2.sqrt();
        unit_pad_normals.push([n_f64[0] * inv_n, n_f64[1] * inv_n, n_f64[2] * inv_n]);

        if !pad.target_depth.is_finite() || pad.target_depth.abs() > MAX_ANIM_COORD {
            return Err(anim_err(format!(
                "{label}: pads[{idx}].target_depth={} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                pad.target_depth
            )));
        }
        for (field, val) in [
            ("seat_weight", pad.seat_weight),
            ("pen_weight", pad.pen_weight),
            ("align_weight", pad.align_weight),
            ("friction_mu", pad.friction_mu),
            ("opposition_strength", pad.opposition_strength),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(anim_err(format!(
                    "{label}: pads[{idx}].{field}={val} must be finite and >= 0.0"
                )));
            }
        }
    }

    let mut override_pad_mask = 0u64;
    for (row_idx, c) in couplings.iter().enumerate() {
        if let CouplingMode::UnilateralContactOverride { override_pad, .. } = c.mode {
            if (override_pad as usize) >= pads.len() {
                return Err(anim_err(format!(
                    "{label}: coupling[{row_idx}] override_pad={override_pad} out of bounds for pads.len()={}",
                    pads.len()
                )));
            }
            override_pad_mask |= 1u64 << override_pad;
        }
    }

    if capsules.len() > MAX_CAPSULE_SPECS {
        return Err(anim_err(format!(
            "{label}: {} capsules exceeds MAX_CAPSULE_SPECS ({MAX_CAPSULE_SPECS})",
            capsules.len()
        )));
    }
    let mut capsule_map = BTreeMap::new();
    for (idx, cap) in capsules.iter().enumerate() {
        if (cap.bone_idx as usize) >= bone_count {
            return Err(anim_err(format!(
                "{label}: capsules[{idx}].bone_idx={} out of bounds ({bone_count})",
                cap.bone_idx
            )));
        }
        if !vec3_in_range(cap.local_a, -MAX_ANIM_COORD, MAX_ANIM_COORD)
            || !vec3_in_range(cap.local_b, -MAX_ANIM_COORD, MAX_ANIM_COORD)
        {
            return Err(anim_err(format!(
                "{label}: capsules[{idx}] endpoints must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]"
            )));
        }
        if !cap.radius.is_finite() || cap.radius <= 0.0 || cap.radius > MAX_ANIM_COORD {
            return Err(anim_err(format!(
                "{label}: capsules[{idx}].radius={} must be finite and in (0.0, {MAX_ANIM_COORD}]",
                cap.radius
            )));
        }
        if capsule_map.insert(cap.bone_idx, idx).is_some() {
            return Err(anim_err(format!(
                "{label}: duplicate BoneCapsuleSpec for bone_idx={}",
                cap.bone_idx
            )));
        }
    }

    if self_collision_pairs.len() > MAX_SELF_COLLISION_PAIRS {
        return Err(anim_err(format!(
            "{label}: {} self_collision_pairs exceeds MAX_SELF_COLLISION_PAIRS ({MAX_SELF_COLLISION_PAIRS})",
            self_collision_pairs.len()
        )));
    }
    let mut prev_pair: Option<(u16, u16)> = None;
    for &(a, b) in self_collision_pairs {
        if a >= b {
            return Err(anim_err(format!(
                "{label}: self_collision pair ({a}, {b}) must satisfy a < b"
            )));
        }
        if let Some(prev) = prev_pair
            && (a, b) <= prev
        {
            return Err(anim_err(format!(
                "{label}: self_collision_pairs must be strictly sorted and unique (got ({a}, {b}) after {prev:?})"
            )));
        }
        if !capsule_map.contains_key(&a) || !capsule_map.contains_key(&b) {
            return Err(anim_err(format!(
                "{label}: self_collision pair ({a}, {b}) references a bone without a BoneCapsuleSpec"
            )));
        }
        prev_pair = Some((a, b));
    }

    let validated_sdf = target_sdf
        .prepare()
        .map_err(|e| anim_err(format!("{label}: invalid target_sdf ({e})")))?;

    if config.max_iters > MAX_LM_ITERS {
        return Err(anim_err(format!(
            "{label}: max_iters={} exceeds MAX_LM_ITERS ({MAX_LM_ITERS})",
            config.max_iters
        )));
    }
    if config.max_retries > MAX_LM_RETRIES {
        return Err(anim_err(format!(
            "{label}: max_retries={} exceeds MAX_LM_RETRIES ({MAX_LM_RETRIES})",
            config.max_retries
        )));
    }
    if config.friction_cone_iters > MAX_FRICTION_ITERS {
        return Err(anim_err(format!(
            "{label}: friction_cone_iters={} exceeds MAX_FRICTION_ITERS ({MAX_FRICTION_ITERS})",
            config.friction_cone_iters
        )));
    }
    if !config.coarse_start_radius.is_finite() || config.coarse_start_radius < 0.0 {
        return Err(anim_err(format!(
            "{label}: coarse_start_radius={} must be finite and >= 0.0",
            config.coarse_start_radius
        )));
    }
    if !config.near_band.is_finite() || config.near_band <= 0.0 {
        return Err(anim_err(format!(
            "{label}: near_band={} must be finite and > 0.0",
            config.near_band
        )));
    }
    if !config.leaky_alpha.is_finite() || !(0.0..=1.0).contains(&config.leaky_alpha) {
        return Err(anim_err(format!(
            "{label}: leaky_alpha={} must be finite and in [0.0, 1.0]",
            config.leaky_alpha
        )));
    }
    if !config.sat_depth.is_finite() || config.sat_depth < 0.0 {
        return Err(anim_err(format!(
            "{label}: sat_depth={} must be finite and >= 0.0",
            config.sat_depth
        )));
    }
    if !config.engage_dist.is_finite() || config.engage_dist <= -config.sat_depth + 1e-6 {
        return Err(anim_err(format!(
            "{label}: engage_dist={} must satisfy engage_dist > -sat_depth ({})",
            config.engage_dist, -config.sat_depth
        )));
    }
    for (field, val) in [
        ("wrench_force_weight", config.wrench_force_weight),
        ("wrench_torque_weight", config.wrench_torque_weight),
        ("self_collision_weight", config.self_collision_weight),
        ("self_clearance", config.self_clearance),
        ("pose_prior_weight", config.pose_prior_weight),
        ("step_tol_rad", config.step_tol_rad),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(anim_err(format!(
                "{label}: config.{field}={val} must be finite and >= 0.0"
            )));
        }
    }
    if !config.characteristic_radius.is_finite() || config.characteristic_radius <= MIN_CHAR_RADIUS
    {
        return Err(anim_err(format!(
            "{label}: characteristic_radius={} must be finite and > {MIN_CHAR_RADIUS}",
            config.characteristic_radius
        )));
    }
    if !vec3_in_range(config.com_world, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
        return Err(anim_err(format!(
            "{label}: com_world={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
            config.com_world
        )));
    }
    if !vec3_in_range(config.ext_force, -MAX_EXTERNAL_LOAD, MAX_EXTERNAL_LOAD)
        || !vec3_in_range(config.ext_torque, -MAX_EXTERNAL_LOAD, MAX_EXTERNAL_LOAD)
    {
        return Err(anim_err(format!(
            "{label}: ext_force and ext_torque must be finite and in [-{MAX_EXTERNAL_LOAD}, {MAX_EXTERNAL_LOAD}]"
        )));
    }
    if !config.lm_lambda_init.is_finite() || !(1e-6..=1e6).contains(&config.lm_lambda_init) {
        return Err(anim_err(format!(
            "{label}: lm_lambda_init={} must be finite and in [1e-6, 1e6]",
            config.lm_lambda_init
        )));
    }

    let mut spec_offsets = Vec::with_capacity(specs.len());
    let mut bone_to_spec = BTreeMap::new();
    let mut off = 0usize;
    for (s_idx, spec) in specs.iter().enumerate() {
        spec_offsets.push(off);
        bone_to_spec.insert(spec.bone_idx, s_idx);
        off += spec.dof_count() as usize;
    }

    let bones = skeleton.bones();
    let mut bone_dof_mask = vec![0u32; bone_count];
    for (b_idx, mask_slot) in bone_dof_mask.iter_mut().enumerate() {
        let mut mask = 0u32;
        let mut cur = Some(b_idx as u16);
        while let Some(bi) = cur {
            if let Some(&s_idx) = bone_to_spec.get(&bi) {
                let start = spec_offsets[s_idx];
                let n = specs[s_idx].dof_count() as usize;
                for slot in 0..n {
                    mask |= 1u32 << (start + slot);
                }
            }
            cur = bones[bi as usize].parent;
        }
        *mask_slot = mask;
    }

    Ok(ValidatedProblem {
        dof_map,
        capsule_map,
        validated_sdf,
        spec_offsets,
        bone_dof_mask,
        work_local_bones,
        unit_pad_normals,
        override_pad_mask,
    })
}

/// Evaluates objective energy, optional analytical `H = J^T W J` (lower triangle) and
/// `grad = J^T W r`, in strictly canonical `f64` order with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn eval_energy_and_normal_eqs(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    pads: &[ContactPadSpec],
    capsules: &[BoneCapsuleSpec],
    self_collision_pairs: &[(u16, u16)],
    prob: &ValidatedProblem<'_>,
    config: &ContactSolverConfig,
    q_ref: &[f32],
    q: &[f32],
    model: &ModelPose,
    r_t: f64,
    out_hess: Option<&mut [[f64; MAX_ACTIVE_DOFS]; MAX_ACTIVE_DOFS]>,
    out_grad: Option<&mut [f64; MAX_ACTIVE_DOFS]>,
) -> Result<f64, Error> {
    let d = q.len();
    let need_derivs = out_hess.is_some() || out_grad.is_some();

    let mut hess = out_hess;
    let mut grad = out_grad;
    if let Some(h) = hess.as_deref_mut() {
        for row in h.iter_mut().take(d) {
            for cell in row.iter_mut().take(d) {
                *cell = 0.0;
            }
        }
    }
    if let Some(g) = grad.as_deref_mut() {
        for cell in g.iter_mut().take(d) {
            *cell = 0.0;
        }
    }

    // Precompute model-space instantaneous rotation axis and pivot for every active DOF.
    let mut axis_w = [[0.0_f64; 3]; MAX_ACTIVE_DOFS];
    let mut pivot_dof = [[0.0_f64; 3]; MAX_ACTIVE_DOFS];
    if need_derivs {
        let bones = skeleton.bones();
        for (s_idx, spec) in specs.iter().enumerate() {
            let q_off = prob.spec_offsets[s_idx];
            let n = spec.dof_count() as usize;
            let mut local_q = [0.0_f32; 3];
            local_q[..n].copy_from_slice(&q[q_off..q_off + n]);
            let jac = spec.local_rotation_jacobian(local_q);
            let parent_rot = match bones[spec.bone_idx as usize].parent {
                None => [0.0, 0.0, 0.0, 1.0],
                Some(p) => quat_to_f64_unit(model.bones[p as usize].rotation),
            };
            let piv = v3_f64(model.bones[spec.bone_idx as usize].translation);
            for (slot, &ax_local) in jac.axes_parent.iter().enumerate().take(n) {
                axis_w[q_off + slot] = quat_rotate_f64(parent_rot, ax_local);
                pivot_dof[q_off + slot] = piv;
            }
        }
    }

    let mut energy = 0.0_f64;

    // Accumulate one scalar residual row `r` with weight `w` and row Jacobian `j_row[0..d]`.
    let mut accum_row = |w: f64, r: f64, j_row: &[f64; MAX_ACTIVE_DOFS]| {
        if w <= 0.0 {
            return;
        }
        energy += 0.5 * w * r * r;
        if let Some(g) = grad.as_deref_mut() {
            let wr = w * r;
            for i in 0..d {
                let ji = j_row[i];
                if ji != 0.0 {
                    g[i] += wr * ji;
                }
            }
        }
        if let Some(h) = hess.as_deref_mut() {
            for i in 0..d {
                let ji = j_row[i];
                if ji == 0.0 {
                    continue;
                }
                let wji = w * ji;
                for j in 0..=i {
                    let jj = j_row[j];
                    if jj != 0.0 {
                        h[i][j] += wji * jj;
                    }
                }
            }
        }
    };

    let near_band = f64::from(config.near_band);
    let leaky_alpha = f64::from(config.leaky_alpha);
    let engage_dist = f64::from(config.engage_dist);
    let sat_depth = f64::from(config.sat_depth);
    let l_char = f64::from(config.characteristic_radius);
    let com = v3_f64(config.com_world);
    let ext_f = v3_f64(config.ext_force);
    let ext_tau = v3_f64(config.ext_torque);

    let mut pad_alpha_f32 = [0.0_f32; MAX_CONTACT_PADS];
    let mut pad_dalpha_dq = [[0.0_f64; MAX_ACTIVE_DOFS]; MAX_CONTACT_PADS];

    // Wrench accumulators across all enabled pads.
    let need_wrench = config.wrench_force_weight > 0.0 || config.wrench_torque_weight > 0.0;
    let mut sum_f = ext_f;
    let mut sum_tau = ext_tau;
    let mut sum_s = 0.0_f64;
    let mut df_dq = [[0.0_f64; 3]; MAX_ACTIVE_DOFS];
    let mut dtau_dq = [[0.0_f64; 3]; MAX_ACTIVE_DOFS];
    let mut ds_dq = [0.0_f64; MAX_ACTIVE_DOFS];

    // Terms 1, 2, and wrench pre-accumulation across pads in canonical index order.
    for (p_idx, pad) in pads.iter().enumerate() {
        if !pad.contact_enabled {
            continue;
        }
        let b_idx = pad.bone_idx as usize;
        let trs = model.bones[b_idx];
        let p_w = v3_f64(trs.transform_point(pad.local_point));
        let (q_sdf, h_phi) = if config.use_sdf_hessian && need_derivs {
            prob.validated_sdf
                .query_with_hessian(p_w)
                .map_err(|e| anim_err(format!("solve_multi_contact_lm: {e}")))?
        } else {
            (
                prob.validated_sdf
                    .query(p_w)
                    .map_err(|e| anim_err(format!("solve_multi_contact_lm: {e}")))?,
                [[0.0; 3]; 3],
            )
        };
        let g_i = q_sdf.normal;
        // Engagement intentionally evaluates un-inflated `q_sdf.signed_distance` even while
        // `r_t > 0` during coarse-to-fine approach so normal alignment, wrench opposition, and
        // unilateral contact overrides activate only near the true object surface.
        let (alpha_i, dalpha_i) = smoothstep_engage(q_sdf.signed_distance, engage_dist, sat_depth);
        pad_alpha_f32[p_idx] = canon_f32(alpha_i as f32);

        let mask = prob.bone_dof_mask[b_idx];

        // Precompute jp_k = axis_w[k] × (p_w - pivot_dof[k]) for ancestor DOFs.
        let mut jp = [[0.0_f64; 3]; MAX_ACTIVE_DOFS];
        let mut dphi = [0.0_f64; MAX_ACTIVE_DOFS];
        if need_derivs && mask != 0 {
            let record_override_da =
                ((prob.override_pad_mask >> p_idx) & 1) != 0 && dalpha_i != 0.0;
            for k in 0..d {
                if ((mask >> k) & 1) != 0 {
                    let v = cross3(axis_w[k], sub3(p_w, pivot_dof[k]));
                    jp[k] = v;
                    let dp = dot3(g_i, v);
                    dphi[k] = dp;
                    if record_override_da {
                        pad_dalpha_dq[p_idx][k] = dalpha_i * dp;
                    }
                }
            }
        }

        // Term 1: Asymmetric SDF seating / non-penetration barrier.
        let e_i = (q_sdf.signed_distance - r_t) - f64::from(pad.target_depth);
        let w_sdf = if e_i < 0.0 {
            f64::from(pad.pen_weight)
        } else if e_i <= near_band {
            f64::from(pad.seat_weight)
        } else {
            leaky_alpha * f64::from(pad.seat_weight)
        };
        if w_sdf > 0.0 {
            accum_row(w_sdf, e_i, &dphi);
        }

        // Term 2: Smooth C^1 contact normal alignment (`r_align = alpha_i * (n_i + g_i)`).
        let w_align = f64::from(pad.align_weight);
        if w_align > 0.0 && alpha_i > 0.0 {
            let n_w = normalize3_or(
                quat_rotate_f64(quat_to_f64_unit(trs.rotation), prob.unit_pad_normals[p_idx]),
                [0.0, 1.0, 0.0],
            );
            let raw_align = add3(n_w, g_i);
            let r_align = scale3(raw_align, alpha_i);
            let mut j_rows = [[0.0_f64; MAX_ACTIVE_DOFS]; 3];
            if need_derivs && mask != 0 {
                for k in 0..d {
                    if ((mask >> k) & 1) != 0 {
                        let jn = cross3(axis_w[k], n_w);
                        let dg = if config.use_sdf_hessian {
                            mat3_mul_vec3(h_phi, jp[k])
                        } else {
                            [0.0; 3]
                        };
                        let da = dalpha_i * dphi[k];
                        j_rows[0][k] = da * raw_align[0] + alpha_i * (jn[0] + dg[0]);
                        j_rows[1][k] = da * raw_align[1] + alpha_i * (jn[1] + dg[1]);
                        j_rows[2][k] = da * raw_align[2] + alpha_i * (jn[2] + dg[2]);
                    }
                }
            }
            for axis in 0..3 {
                accum_row(w_align, r_align[axis], &j_rows[axis]);
            }
        }

        // Term 3 pre-accumulation: quasi-static soft-opposition wrench surrogate.
        let s_i = f64::from(pad.opposition_strength);
        if need_wrench && s_i > 0.0 {
            let f_i = scale3(g_i, -s_i * alpha_i);
            let r_arm = sub3(p_w, com);
            sum_f = add3(sum_f, f_i);
            sum_tau = add3(sum_tau, cross3(r_arm, f_i));
            sum_s += s_i * alpha_i;

            if need_derivs && mask != 0 {
                for k in 0..d {
                    if ((mask >> k) & 1) != 0 {
                        let dg = if config.use_sdf_hessian {
                            mat3_mul_vec3(h_phi, jp[k])
                        } else {
                            [0.0; 3]
                        };
                        let coeff_g = -s_i * dalpha_i * dphi[k];
                        let coeff_h = -s_i * alpha_i;
                        let df_k = [
                            coeff_g * g_i[0] + coeff_h * dg[0],
                            coeff_g * g_i[1] + coeff_h * dg[1],
                            coeff_g * g_i[2] + coeff_h * dg[2],
                        ];
                        df_dq[k] = add3(df_dq[k], df_k);
                        let dtau_k = add3(cross3(jp[k], f_i), cross3(r_arm, df_k));
                        dtau_dq[k] = add3(dtau_dq[k], scale3(dtau_k, 1.0 / l_char));
                        ds_dq[k] += s_i * dalpha_i * dphi[k];
                    }
                }
            }
        }
    }

    // Term 3: Emit C^1 anti-release-gated wrench balance rows.
    if need_wrench {
        let (g_opp, dg_opp) = smoothstep_01(sum_s);
        let raw_f = sum_f;
        let raw_tau = scale3(sum_tau, 1.0 / l_char);
        let wf = f64::from(config.wrench_force_weight);
        let wt = f64::from(config.wrench_torque_weight);
        if wf > 0.0 && g_opp > 0.0 {
            for axis in 0..3 {
                let mut row = [0.0_f64; MAX_ACTIVE_DOFS];
                if need_derivs {
                    for k in 0..d {
                        row[k] = dg_opp * ds_dq[k] * raw_f[axis] + g_opp * df_dq[k][axis];
                    }
                }
                accum_row(wf, g_opp * raw_f[axis], &row);
            }
        }
        if wt > 0.0 && g_opp > 0.0 {
            for axis in 0..3 {
                let mut row = [0.0_f64; MAX_ACTIVE_DOFS];
                if need_derivs {
                    for k in 0..d {
                        row[k] = dg_opp * ds_dq[k] * raw_tau[axis] + g_opp * dtau_dq[k][axis];
                    }
                }
                accum_row(wt, g_opp * raw_tau[axis], &row);
            }
        }
    }

    // Term 4: Pairwise bone-capsule self-collision barrier.
    let w_self = f64::from(config.self_collision_weight);
    let self_clear = f64::from(config.self_clearance);
    if w_self > 0.0 {
        for &(ba, bb) in self_collision_pairs {
            let cap_a = &capsules[prob.capsule_map[&ba]];
            let cap_b = &capsules[prob.capsule_map[&bb]];
            let (a0, a1, ra) = world_capsule(cap_a, model);
            let (b0, b1, rb) = world_capsule(cap_b, model);
            let cp = closest_points_segment_segment_f64(a0, a1, b0, b1)
                .map_err(|e| anim_err(format!("solve_multi_contact_lm: {e}")))?;
            let pen = (ra + rb + self_clear) - cp.dist;
            if pen <= 0.0 {
                continue;
            }
            let sep = if cp.dist > 1e-9 {
                let diff = sub3(cp.c1, cp.c2);
                [diff[0] / cp.dist, diff[1] / cp.dist, diff[2] / cp.dist]
            } else {
                let oa = v3_f64(model.bones[ba as usize].translation);
                let ob = v3_f64(model.bones[bb as usize].translation);
                normalize3_or(sub3(oa, ob), [0.0, 1.0, 0.0])
            };
            let mask_a = prob.bone_dof_mask[ba as usize];
            let mask_b = prob.bone_dof_mask[bb as usize];
            let mut row = [0.0_f64; MAX_ACTIVE_DOFS];
            if need_derivs && (mask_a | mask_b) != 0 {
                for k in 0..d {
                    let is_a = ((mask_a >> k) & 1) != 0;
                    let is_b = ((mask_b >> k) & 1) != 0;
                    if !is_a && !is_b {
                        continue;
                    }
                    let va = if is_a {
                        cross3(axis_w[k], sub3(cp.c1, pivot_dof[k]))
                    } else {
                        [0.0; 3]
                    };
                    let vb = if is_b {
                        cross3(axis_w[k], sub3(cp.c2, pivot_dof[k]))
                    } else {
                        [0.0; 3]
                    };
                    row[k] = -dot3(sep, sub3(va, vb));
                }
            }
            accum_row(w_self, pen, &row);
        }
    }

    // Term 5: Linear joint couplings (with unilateral & contact-override weights).
    let pad_alphas = &pad_alpha_f32[..pads.len()];
    let mut override_grad_extra = [0.0_f64; MAX_ACTIVE_DOFS];
    let mut has_override_extra = false;
    for c in couplings {
        let (r_c, w_c) = coupling_residual_and_weight(c, &prob.dof_map, q, pad_alphas)?;
        if w_c <= 0.0 {
            continue;
        }
        let mut row = [0.0_f64; MAX_ACTIVE_DOFS];
        if need_derivs {
            row[prob.dof_map[&c.dst]] = 1.0;
            for &(key, coeff) in &c.terms {
                row[prob.dof_map[&key]] = -f64::from(coeff);
            }
        }
        accum_row(w_c, r_c, &row);
        // Exact analytical weight derivative `0.5 * r_c^2 * (dw_c / dq)` for
        // `UnilateralContactOverride` while keeping `hess` strictly PSD Gauss–Newton.
        if need_derivs
            && let CouplingMode::UnilateralContactOverride {
                override_pad,
                blocked_weight_fraction,
            } = c.mode
            && r_c < 0.0
        {
            let p_idx = override_pad as usize;
            let coeff =
                -0.5 * r_c * r_c * f64::from(c.weight) * (1.0 - f64::from(blocked_weight_fraction));
            if coeff != 0.0 {
                for k in 0..d {
                    let da_k = pad_dalpha_dq[p_idx][k];
                    if da_k != 0.0 {
                        override_grad_extra[k] += coeff * da_k;
                        has_override_extra = true;
                    }
                }
            }
        }
    }
    drop(accum_row);
    if has_override_extra && let Some(g) = grad.as_deref_mut() {
        for k in 0..d {
            g[k] += override_grad_extra[k];
        }
    }

    // Term 6: Soft pose prior toward `q_ref`.
    let w_prior = f64::from(config.pose_prior_weight);
    if w_prior > 0.0 {
        for k in 0..d {
            let r_k = f64::from(q[k]) - f64::from(q_ref[k]);
            energy += 0.5 * w_prior * r_k * r_k;
            if let Some(g) = grad.as_deref_mut() {
                g[k] += w_prior * r_k;
            }
            if let Some(h) = hess.as_deref_mut() {
                h[k][k] += w_prior;
            }
        }
    }

    Ok(canonical_f64(energy))
}

/// Deterministic fixed-order `f64` unpivoted `LDL^T` solve of `(H + lambda * diag) * dq = -grad`.
fn solve_damped_ldlt(
    d: usize,
    h_lower: &[[f64; MAX_ACTIVE_DOFS]; MAX_ACTIVE_DOFS],
    grad: &[f64; MAX_ACTIVE_DOFS],
    lambda: f64,
    out_dq: &mut [f64; MAX_ACTIVE_DOFS],
) -> Result<(), Error> {
    let mut l_mat = [[0.0_f64; MAX_ACTIVE_DOFS]; MAX_ACTIVE_DOFS];
    let mut diag = [0.0_f64; MAX_ACTIVE_DOFS];

    for j in 0..d {
        let mut sum = 0.0_f64;
        for s in 0..j {
            let ljs = l_mat[j][s];
            sum += ljs * ljs * diag[s];
        }
        let h_jj = h_lower[j][j] + lambda * max_f64(h_lower[j][j], 1e-4);
        let d_j = max_f64(h_jj - sum, 1e-10);
        diag[j] = d_j;
        l_mat[j][j] = 1.0;

        for i in (j + 1)..d {
            let mut s_ij = 0.0_f64;
            for s in 0..j {
                s_ij += l_mat[i][s] * l_mat[j][s] * diag[s];
            }
            l_mat[i][j] = (h_lower[i][j] - s_ij) / d_j;
        }
    }

    // Forward solve: L * y = -grad.
    let mut y = [0.0_f64; MAX_ACTIVE_DOFS];
    for i in 0..d {
        let mut sum = 0.0_f64;
        for j in 0..i {
            sum += l_mat[i][j] * y[j];
        }
        y[i] = -grad[i] - sum;
    }

    // Diagonal scaling + back solve: L^T * dq = D^-1 * y.
    for i in (0..d).rev() {
        let mut sum = 0.0_f64;
        for j in (i + 1)..d {
            sum += l_mat[j][i] * out_dq[j];
        }
        let v = (y[i] / diag[i]) - sum;
        if !v.is_finite() {
            return Err(anim_err(
                "solve_multi_contact_lm: LDL^T step produced non-finite delta",
            ));
        }
        out_dq[i] = v;
    }
    Ok(())
}

/// Evaluates the exact coupled multi-contact objective energy and analytical gradient
/// at `(q, sdf_radius_offset)` without modifying `local_pose` or `q`.
///
/// Primarily intended for Oracle #1 analytical-vs-finite-difference verification and
/// external gradient diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_contact_objective(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    pads: &[ContactPadSpec],
    capsules: &[BoneCapsuleSpec],
    self_collision_pairs: &[(u16, u16)],
    target_sdf: &SdfNode,
    config: &ContactSolverConfig,
    q_ref: &[f32],
    local_pose: &LocalPose,
    q: &[f32],
    sdf_radius_offset: f64,
) -> Result<ContactObjectiveSample, Error> {
    if !sdf_radius_offset.is_finite() || sdf_radius_offset < 0.0 {
        return Err(anim_err(format!(
            "evaluate_contact_objective: sdf_radius_offset={sdf_radius_offset} must be finite and >= 0.0"
        )));
    }
    let prob = validate_problem(
        "evaluate_contact_objective",
        skeleton,
        specs,
        couplings,
        pads,
        capsules,
        self_collision_pairs,
        target_sdf,
        config,
        q_ref,
        local_pose,
        q,
    )?;
    let mut work_local = LocalPose {
        bones: prob.work_local_bones.clone(),
    };
    let mut work_q = q.to_vec();
    let mut model = ModelPose::default();
    // Do NOT pre-clamp q so callers can probe exact finite differences at interior points.
    sync_pose_from_q(
        skeleton,
        specs,
        &mut work_q,
        &mut work_local,
        &mut model,
        false,
    );

    let mut grad = [0.0_f64; MAX_ACTIVE_DOFS];
    let energy = eval_energy_and_normal_eqs(
        skeleton,
        specs,
        couplings,
        pads,
        capsules,
        self_collision_pairs,
        &prob,
        config,
        q_ref,
        &work_q,
        &model,
        sdf_radius_offset,
        None,
        Some(&mut grad),
    )?;

    Ok(ContactObjectiveSample {
        energy,
        gradient: grad[..work_q.len()]
            .iter()
            .map(|&v| canonical_f64(v))
            .collect(),
    })
}

/// Projects a single pad force `(fn_val, ft1, ft2)` onto the Coulomb second-order cone
/// `sqrt(ft1^2 + ft2^2) <= mu * fn_val, fn_val >= 0.0`.
#[inline]
fn project_coulomb_cone(fn_val: f64, ft1: f64, ft2: f64, mu: f64) -> (f64, f64, f64) {
    if mu <= 0.0 {
        return (max_f64(fn_val, 0.0), 0.0, 0.0);
    }
    let t_norm = (ft1 * ft1 + ft2 * ft2).sqrt();
    if t_norm <= mu * fn_val {
        (fn_val, ft1, ft2)
    } else if t_norm <= -fn_val / mu {
        (0.0, 0.0, 0.0)
    } else {
        let s = (mu * t_norm + fn_val) / (1.0 + mu * mu);
        if s <= 0.0 || t_norm <= 1e-18 {
            (0.0, 0.0, 0.0)
        } else {
            let scale = (mu * s) / t_norm;
            (s, ft1 * scale, ft2 * scale)
        }
    }
}

/// Deterministic block projected Gauss–Seidel Coulomb friction-cone force equilibrium solver
/// (holding contact geometry fixed).
///
/// Minimizes `0.5 ||Σ f_i + ext_force||^2 + 0.5 / L_char^2 ||Σ (p_i - com) × f_i + ext_torque||^2`
/// subject to `||f_{t,i}|| <= mu_i * f_{n,i}`, `f_{n,i} >= 0` across active pads
/// (`enabled && engagement_alpha > 0.0`). When external wrench is zero, normalizes
/// `Σ f_{n,i} = 1.0` after projection so trivial zero forces cannot win.
///
/// Returns `(forces_world_f64, force_residual, torque_residual)`.
pub fn solve_friction_cone_forces(
    pads: &[PadContactDiagnostic],
    friction_mu: &[f32],
    com_world: Vec3,
    char_radius: f32,
    ext_force: Vec3,
    ext_torque: Vec3,
    iters: u32,
) -> Result<(Vec<[f64; 3]>, f64, f64), Error> {
    if pads.len() != friction_mu.len() {
        return Err(anim_err(format!(
            "solve_friction_cone_forces: pads.len()={} != friction_mu.len()={}",
            pads.len(),
            friction_mu.len()
        )));
    }
    if pads.len() > MAX_CONTACT_PADS {
        return Err(anim_err(format!(
            "solve_friction_cone_forces: {} pads exceeds MAX_CONTACT_PADS ({MAX_CONTACT_PADS})",
            pads.len()
        )));
    }
    if iters > MAX_FRICTION_ITERS {
        return Err(anim_err(format!(
            "solve_friction_cone_forces: iters={iters} exceeds MAX_FRICTION_ITERS ({MAX_FRICTION_ITERS})"
        )));
    }
    if !char_radius.is_finite() || char_radius <= MIN_CHAR_RADIUS {
        return Err(anim_err(format!(
            "solve_friction_cone_forces: char_radius={char_radius} must be finite and > {MIN_CHAR_RADIUS}"
        )));
    }
    if !vec3_in_range(com_world, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
        return Err(anim_err(format!(
            "solve_friction_cone_forces: com_world={com_world:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]"
        )));
    }
    if !vec3_in_range(ext_force, -MAX_EXTERNAL_LOAD, MAX_EXTERNAL_LOAD)
        || !vec3_in_range(ext_torque, -MAX_EXTERNAL_LOAD, MAX_EXTERNAL_LOAD)
    {
        return Err(anim_err(format!(
            "solve_friction_cone_forces: ext_force and ext_torque must be finite and in [-{MAX_EXTERNAL_LOAD}, {MAX_EXTERNAL_LOAD}]"
        )));
    }
    for (idx, &mu) in friction_mu.iter().enumerate() {
        if !mu.is_finite() || mu < 0.0 {
            return Err(anim_err(format!(
                "solve_friction_cone_forces: friction_mu[{idx}]={mu} must be finite and >= 0.0"
            )));
        }
    }

    let l_char = f64::from(char_radius);
    let com = v3_f64(com_world);
    let f_ext = v3_f64(ext_force);
    let tau_ext = scale3(v3_f64(ext_torque), 1.0 / l_char);
    let pure_opposition = len3(f_ext) <= 1e-6 && len3(tau_ext) <= 1e-6;

    struct FrictionPadFrame {
        n_in: [f64; 3],
        t1: [f64; 3],
        t2: [f64; 3],
        r_norm: [f64; 3],
        mu: f64,
    }

    // Collect active pad local frames `(n_in, t1, t2)` and normalized lever arms.
    let mut active_indices = Vec::new();
    let mut frames: Vec<FrictionPadFrame> = Vec::new();
    for (idx, pad) in pads.iter().enumerate() {
        if !pad.enabled || pad.engagement_alpha <= 0.0 {
            continue;
        }
        let n_in = normalize3_or(scale3(v3_f64(pad.sdf_normal), -1.0), [0.0, 1.0, 0.0]);
        let (t1, t2) = tangent_basis_from_normal(n_in);
        let r_norm = scale3(sub3(v3_f64(pad.world_point), com), 1.0 / l_char);
        active_indices.push(idx);
        frames.push(FrictionPadFrame {
            n_in,
            t1,
            t2,
            r_norm,
            mu: f64::from(friction_mu[idx]),
        });
    }

    let mut forces = vec![[0.0_f64; 3]; pads.len()];
    let m = active_indices.len();
    if m == 0 {
        return Ok((
            forces,
            canonical_f64(len3(f_ext)),
            canonical_f64(len3(tau_ext)),
        ));
    }

    // Initialize normal forces proportional to engagement (sum = 1 for pure opposition,
    // or ||f_ext|| / m under external load).
    let init_scale = if pure_opposition {
        1.0 / (m as f64)
    } else {
        max_f64(len3(f_ext), 1.0) / (m as f64)
    };
    let mut fn_arr = vec![init_scale; m];
    let mut ft1_arr = vec![0.0_f64; m];
    let mut ft2_arr = vec![0.0_f64; m];

    // Per-pad Block Projected Gauss–Seidel using each pad's exact 3×3 block spectral norm
    // `||I + [r_i]_x^T [r_i]_x||_2 = 1 + ||r_norm||^2` (orders of magnitude tighter than
    // global Frobenius `||G||_F^2`, guaranteeing rapid monotonic descent in <= 8..16 sweeps).
    for _ in 0..iters {
        let mut r_f = f_ext;
        let mut r_tau = tau_ext;
        for i in 0..m {
            let fr = &frames[i];
            let f_i = add3(
                add3(scale3(fr.n_in, fn_arr[i]), scale3(fr.t1, ft1_arr[i])),
                scale3(fr.t2, ft2_arr[i]),
            );
            r_f = add3(r_f, f_i);
            r_tau = add3(r_tau, cross3(fr.r_norm, f_i));
        }

        let mut sum_n = 0.0_f64;
        for i in 0..m {
            let fr = &frames[i];
            let eta_i = 1.0 / (1.0 + dot3(fr.r_norm, fr.r_norm) + 1e-9);
            // Gradient w.r.t. f_i is r_f + r_tau × r_norm = r_f - r_norm × r_tau.
            let g_f = add3(r_f, cross3(r_tau, fr.r_norm));
            let gn = dot3(g_f, fr.n_in);
            let gt1 = dot3(g_f, fr.t1);
            let gt2 = dot3(g_f, fr.t2);
            let (pn, pt1, pt2) = project_coulomb_cone(
                fn_arr[i] - eta_i * gn,
                ft1_arr[i] - eta_i * gt1,
                ft2_arr[i] - eta_i * gt2,
                fr.mu,
            );
            let dn = pn - fn_arr[i];
            let dt1 = pt1 - ft1_arr[i];
            let dt2 = pt2 - ft2_arr[i];
            let df_i = add3(
                add3(scale3(fr.n_in, dn), scale3(fr.t1, dt1)),
                scale3(fr.t2, dt2),
            );
            r_f = add3(r_f, df_i);
            r_tau = add3(r_tau, cross3(fr.r_norm, df_i));
            fn_arr[i] = pn;
            ft1_arr[i] = pt1;
            ft2_arr[i] = pt2;
            sum_n += pn;
        }

        if pure_opposition && sum_n > 1e-9 {
            let inv_s = 1.0 / sum_n;
            for i in 0..m {
                fn_arr[i] *= inv_s;
                ft1_arr[i] *= inv_s;
                ft2_arr[i] *= inv_s;
            }
        }
    }

    let mut final_rf = f_ext;
    let mut final_rtau = tau_ext;
    for i in 0..m {
        let fr = &frames[i];
        let f_i = add3(
            add3(scale3(fr.n_in, fn_arr[i]), scale3(fr.t1, ft1_arr[i])),
            scale3(fr.t2, ft2_arr[i]),
        );
        forces[active_indices[i]] = [
            canonical_f64(f_i[0]),
            canonical_f64(f_i[1]),
            canonical_f64(f_i[2]),
        ];
        final_rf = add3(final_rf, f_i);
        final_rtau = add3(final_rtau, cross3(fr.r_norm, f_i));
    }

    Ok((
        forces,
        canonical_f64(len3(final_rf)),
        canonical_f64(len3(final_rtau)),
    ))
}

/// Solves a coupled multi-contact grasp/contact pose strictly in rotational generalized
/// coordinates `q` via damped Levenberg–Marquardt (`d <= 32`) with coarse-to-fine SDF
/// smoothing, analytical Jacobians, unpivoted `f64` `LDL^T`, and Coulomb friction-cone
/// post-pass.
///
/// # Keeping a pad on the intended face of a thin prop
///
/// A coin can have two equally good seats. [`ContactSolveReport::max_seat_error`]
/// is the worst absolute deviation from target depth on the fitting field
/// over enabled seating pads. It does not identify the face.
///
/// 1. Seed the pad on the approach side. Near the mid-plane, use a fitting
///    shape that extends only the opposite face. For a cylinder of half-height
///    `h` and desired outward cap normal `n`, increase half-height to `h + d`
///    and shift the centre by `-d * n`. Choose `d` large enough to keep the
///    opposite cap away from the approach. The desired cap stays in place.
///    Near the rim the nearest surface can still be the curved wall.
///    The example uses zero target depth. Keep any indent shallower than
///    `h` with room for error to avoid crossing the original mid-plane.
/// 2. Each call takes one model-space field. Fit opposite sides in turn,
///    seeding from the previous result. Disable pads for the other side
///    with `contact_enabled = false`. Zero seating weight alone still
///    permits other terms, including penetration penalties. Keep the
///    self-collision capsules and pairs active. As the prop turns, ramp
///    down the outgoing grip, release it and ramp up the receiving grip.
/// 3. After **all** fits, blending and smoothing, sample each engaged point
///    on the original shape with [`crate::MotionAnalyzer::attachment_sdf_clearance`].
///    Use the prop's world-space field and one zero-radius probe per
///    intended contact per frame to get each witness separately. Check
///    signed clearance against the expected depth. Query the original
///    field at the probe centre and compare the outward normal to the
///    intended face normal in the same space. During an edge transfer use
///    the expected rim normal or wait for the next cap contact.
///
/// See `tests/thin_prop_contact.rs` for a single-hinge example with both seeds
/// and both faces. Run `cargo test -p scrim-anim --test thin_prop_contact`.
///
/// Purely stateless across timeline seeking and atomic on error (no mutation of
/// `local_pose` or `q` if validation fails). Bone translations and scales are never modified.
#[allow(clippy::too_many_arguments)]
pub fn solve_multi_contact_lm(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    pads: &[ContactPadSpec],
    capsules: &[BoneCapsuleSpec],
    self_collision_pairs: &[(u16, u16)],
    target_sdf: &SdfNode,
    config: &ContactSolverConfig,
    q_ref: &[f32],
    local_pose: &mut LocalPose,
    q: &mut [f32],
) -> Result<ContactSolveReport, Error> {
    let prob = validate_problem(
        "solve_multi_contact_lm",
        skeleton,
        specs,
        couplings,
        pads,
        capsules,
        self_collision_pairs,
        target_sdf,
        config,
        q_ref,
        local_pose,
        q,
    )?;

    let mut work_local = LocalPose {
        bones: prob.work_local_bones.clone(),
    };
    let mut work_q = q.to_vec();
    let mut model = ModelPose::default();
    let d = work_q.len();

    // Optional lever-arm warm start (note: only pass non-contact-override couplings or empty
    // couplings to lever-arm warm start because override_pad indexes `pads` here, not `capsules`).
    if let Some(warm_cfg) = config.warm_start_lever_arm {
        let non_override_couplings: Vec<LinearJointCoupling> = couplings
            .iter()
            .filter(|c| !matches!(c.mode, CouplingMode::UnilateralContactOverride { .. }))
            .cloned()
            .collect();
        seat_chain_lever_arm_sdf(
            skeleton,
            specs,
            &non_override_couplings,
            capsules,
            self_collision_pairs,
            target_sdf,
            warm_cfg,
            &mut work_local,
            &mut work_q,
        )?;
    }

    sync_pose_from_q(
        skeleton,
        specs,
        &mut work_q,
        &mut work_local,
        &mut model,
        true,
    );
    let init_bone_lengths = measure_bone_lengths(skeleton, &model);

    let initial_energy = eval_energy_and_normal_eqs(
        skeleton,
        specs,
        couplings,
        pads,
        capsules,
        self_collision_pairs,
        &prob,
        config,
        q_ref,
        &work_q,
        &model,
        0.0,
        None,
        None,
    )?;

    let mut energy_trace = Vec::with_capacity((config.max_iters as usize) + 1);
    let mut iterations = 0u32;
    let mut accepted_steps = 0u32;
    let mut rejected_steps = 0u32;

    if d > 0 && config.max_iters > 0 {
        let mut lambda = f64::from(config.lm_lambda_init);
        let r0 = f64::from(config.coarse_start_radius);
        let mut hess = [[0.0_f64; MAX_ACTIVE_DOFS]; MAX_ACTIVE_DOFS];
        let mut grad = [0.0_f64; MAX_ACTIVE_DOFS];
        let mut dq = [0.0_f64; MAX_ACTIVE_DOFS];
        let mut trial_q = vec![0.0_f32; d];
        let mut trial_local = work_local.clone();
        let mut trial_model = ModelPose::default();

        for iter in 0..config.max_iters {
            iterations += 1;
            let coarse_iters = config.max_iters / 2;
            let r_t = if r0 == 0.0 || coarse_iters == 0 || iter >= coarse_iters {
                0.0
            } else {
                r0 * (1.0 - (iter as f64) / (coarse_iters as f64))
            };

            let cur_energy = eval_energy_and_normal_eqs(
                skeleton,
                specs,
                couplings,
                pads,
                capsules,
                self_collision_pairs,
                &prob,
                config,
                q_ref,
                &work_q,
                &model,
                r_t,
                Some(&mut hess),
                Some(&mut grad),
            )?;
            if iter == 0 {
                energy_trace.push(cur_energy);
            }

            let mut step_accepted = false;
            let mut max_step_inf = 0.0_f64;
            let mut accepted_energy = cur_energy;

            for _retry in 0..=config.max_retries {
                solve_damped_ldlt(d, &hess, &grad, lambda, &mut dq)?;

                for k in 0..d {
                    trial_q[k] = (f64::from(work_q[k]) + dq[k]) as f32;
                }
                trial_local.bones.copy_from_slice(&work_local.bones);
                sync_pose_from_q(
                    skeleton,
                    specs,
                    &mut trial_q,
                    &mut trial_local,
                    &mut trial_model,
                    true,
                );

                // Measure live trial energy at `r_t` so trust-region acceptance guarantees
                // strict true-objective descent (and monotonic `energy_trace` whenever `r_0 == 0`).
                let trial_energy = eval_energy_and_normal_eqs(
                    skeleton,
                    specs,
                    couplings,
                    pads,
                    capsules,
                    self_collision_pairs,
                    &prob,
                    config,
                    q_ref,
                    &trial_q,
                    &trial_model,
                    r_t,
                    None,
                    None,
                )?;

                if trial_energy < cur_energy {
                    max_step_inf = 0.0;
                    for k in 0..d {
                        let diff = (f64::from(trial_q[k]) - f64::from(work_q[k])).abs();
                        if diff > max_step_inf {
                            max_step_inf = diff;
                        }
                    }
                    work_q.copy_from_slice(&trial_q);
                    work_local.bones.copy_from_slice(&trial_local.bones);
                    model.bones.copy_from_slice(&trial_model.bones);
                    accepted_energy = trial_energy;
                    accepted_steps += 1;
                    step_accepted = true;
                    lambda = max_f64(lambda * 0.5, 1e-6);
                    break;
                } else {
                    rejected_steps += 1;
                    lambda = min_f64(lambda * 4.0, 1e6);
                }
            }

            if step_accepted {
                energy_trace.push(accepted_energy);
                if r_t == 0.0 && max_step_inf < f64::from(config.step_tol_rad) {
                    break;
                }
            } else if r_t == 0.0 && lambda >= 1e6 {
                break;
            }
        }
    } else {
        energy_trace.push(initial_energy);
    }

    let final_energy = eval_energy_and_normal_eqs(
        skeleton,
        specs,
        couplings,
        pads,
        capsules,
        self_collision_pairs,
        &prob,
        config,
        q_ref,
        &work_q,
        &model,
        0.0,
        None,
        None,
    )?;

    // Build per-pad post-solve diagnostics (before friction-cone forces).
    let engage_dist = f64::from(config.engage_dist);
    let sat_depth = f64::from(config.sat_depth);
    let mut pad_diags = Vec::with_capacity(pads.len());
    let mut friction_mus = Vec::with_capacity(pads.len());
    let mut max_seat_error = 0.0_f64;
    let mut max_guard_pen = 0.0_f64;

    for (idx, pad) in pads.iter().enumerate() {
        let trs = model.bones[pad.bone_idx as usize];
        let p_w = v3_f64(trs.transform_point(pad.local_point));
        let q_sdf = prob
            .validated_sdf
            .query(p_w)
            .map_err(|e| anim_err(format!("solve_multi_contact_lm: {e}")))?;
        let n_w = normalize3_or(
            quat_rotate_f64(quat_to_f64_unit(trs.rotation), prob.unit_pad_normals[idx]),
            [0.0, 1.0, 0.0],
        );
        let sd = q_sdf.signed_distance;
        let target_err = sd - f64::from(pad.target_depth);
        let (alpha, _) = if pad.contact_enabled {
            smoothstep_engage(sd, engage_dist, sat_depth)
        } else {
            (0.0, 0.0)
        };
        if pad.contact_enabled {
            if pad.seat_weight > 0.0 {
                max_seat_error = max_f64(max_seat_error, target_err.abs());
            } else {
                max_guard_pen = max_f64(max_guard_pen, max_f64(0.0, -target_err));
            }
        }
        let cos_align = clamp_f64(-dot3(n_w, q_sdf.normal), -1.0, 1.0);
        let align_deg = dmath::acos_clamped(cos_align as f32).to_degrees();

        let cur_f32 = if q_sdf.min_curvature_radius.is_infinite() {
            f32::INFINITY
        } else {
            canon_f32(q_sdf.min_curvature_radius as f32)
        };
        pad_diags.push(PadContactDiagnostic {
            pad_idx: idx as u16,
            bone_idx: pad.bone_idx,
            enabled: pad.contact_enabled,
            signed_distance: canon_f32(sd as f32),
            gap: canon_f32(max_f64(0.0, sd) as f32),
            penetration: canon_f32(max_f64(0.0, -sd) as f32),
            target_error: canon_f32(target_err as f32),
            normal_alignment_deg: canon_f32(align_deg),
            engagement_alpha: canon_f32(alpha as f32),
            world_point: f64_to_v3(p_w),
            world_normal: f64_to_v3(n_w),
            sdf_normal: f64_to_v3(q_sdf.normal),
            min_curvature_radius: cur_f32,
            force_world: Vec3::ZERO,
            normal_force: 0.0,
            tangent_force: Vec3::ZERO,
        });
        friction_mus.push(pad.friction_mu);
    }

    // Run 8-step Coulomb friction-cone force equilibrium post-pass.
    let (solved_forces, force_res, torque_res) = solve_friction_cone_forces(
        &pad_diags,
        &friction_mus,
        config.com_world,
        config.characteristic_radius,
        config.ext_force,
        config.ext_torque,
        config.friction_cone_iters,
    )?;
    for (diag, f_w) in pad_diags.iter_mut().zip(solved_forces.iter()) {
        let n_in = normalize3_or(scale3(v3_f64(diag.sdf_normal), -1.0), [0.0, 1.0, 0.0]);
        let fn_mag = max_f64(0.0, dot3(*f_w, n_in));
        let ft = sub3(*f_w, scale3(n_in, fn_mag));
        let fw_v3 = f64_to_v3(*f_w);
        let fn_f32 = canon_f32(fn_mag as f32);
        let ft_v3 = f64_to_v3(ft);
        if !fw_v3.is_finite() || !fn_f32.is_finite() || !ft_v3.is_finite() {
            return Err(anim_err(
                "solve_multi_contact_lm: friction-cone pad force overflowed f32",
            ));
        }
        diag.force_world = fw_v3;
        diag.normal_force = fn_f32;
        diag.tangent_force = ft_v3;
    }

    // Measure final pairwise self-collision penetration and bone stretch.
    let self_clear = f64::from(config.self_clearance);
    let mut max_self_pen = 0.0_f64;
    for &(ba, bb) in self_collision_pairs {
        let cap_a = &capsules[prob.capsule_map[&ba]];
        let cap_b = &capsules[prob.capsule_map[&bb]];
        let (a0, a1, ra) = world_capsule(cap_a, &model);
        let (b0, b1, rb) = world_capsule(cap_b, &model);
        let cp = closest_points_segment_segment_f64(a0, a1, b0, b1)
            .map_err(|e| anim_err(format!("solve_multi_contact_lm: {e}")))?;
        let pen = (ra + rb + self_clear) - cp.dist;
        if pen > max_self_pen {
            max_self_pen = pen;
        }
    }

    let final_bone_lengths = measure_bone_lengths(skeleton, &model);
    let mut max_stretch = 0.0_f64;
    for (&l0, &l1) in init_bone_lengths.iter().zip(final_bone_lengths.iter()) {
        max_stretch = max_f64(max_stretch, (l1 - l0).abs());
    }

    let max_seat_f32 = canon_f32(max_seat_error as f32);
    let max_guard_f32 = canon_f32(max_guard_pen as f32);
    let max_self_f32 = canon_f32(max_self_pen as f32);
    let max_stretch_f32 = canon_f32(max_stretch as f32);
    let force_res_f32 = canon_f32(force_res as f32);
    let torque_res_f32 = canon_f32(torque_res as f32);
    if !initial_energy.is_finite()
        || !final_energy.is_finite()
        || !max_seat_f32.is_finite()
        || !max_guard_f32.is_finite()
        || !max_self_f32.is_finite()
        || !max_stretch_f32.is_finite()
        || !force_res_f32.is_finite()
        || !torque_res_f32.is_finite()
    {
        return Err(anim_err(
            "solve_multi_contact_lm: solver report produced non-finite diagnostic",
        ));
    }

    // Commit atomically after all computations succeed.
    q.copy_from_slice(&work_q);
    local_pose.bones.copy_from_slice(&work_local.bones);

    Ok(ContactSolveReport {
        iterations,
        accepted_steps,
        rejected_steps,
        initial_energy,
        final_energy,
        energy_trace,
        max_seat_error: max_seat_f32,
        max_guard_penetration: max_guard_f32,
        max_self_penetration: max_self_f32,
        max_bone_stretch: max_stretch_f32,
        wrench_force_residual: force_res_f32,
        wrench_torque_residual: torque_res_f32,
        pads: pad_diags,
    })
}

/// Solves a 6×6 linear system `A x = b` in `f64` with deterministic partial pivoting
/// (returns `None` if singular).
fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot = col;
        let mut max_abs = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..6 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..6 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0_f64; 6];
    for row in (0..6).rev() {
        let mut sum = b[row];
        for k in (row + 1)..6 {
            sum -= a[row][k] * x[k];
        }
        let v = sum / a[row][row];
        if !v.is_finite() {
            return None;
        }
        x[row] = v;
    }
    Some(x)
}

/// Evaluates the Ferrari–Canny `L_2` wrench-space force-closure metric
/// `ε = min_{||u||=1} max_{w ∈ W} u^T w` over an 8-sided Coulomb pyramid per active pad.
///
/// 1. Tests `0 ∈ conv(W)` via deterministic 256-step `f64` Away-Step Frank–Wolfe with
///    certified convex separation.
/// 2. Evaluates support `s(u)` over 200 canonical `S^5` directions (12 coordinate axes,
///    60 axis pairs, 128 seeded `SplitMix` unit vectors).
/// 3. Refines the 8 lowest-support directions with exact 6-wrench hyperplane facet solves
///    (`W_6 v = 1`), yielding machine-exact `ε` on convex polytopes (e.g. `1/√6` on the
///    6D cross-polytope).
pub fn evaluate_ferrari_canny_epsilon(
    pads: &[PadContactDiagnostic],
    friction_mu: &[f32],
    com_world: Vec3,
    char_radius: f32,
    engage_sd_tol: f32,
) -> Result<ForceClosureReport, Error> {
    if pads.len() != friction_mu.len() {
        return Err(anim_err(format!(
            "evaluate_ferrari_canny_epsilon: pads.len()={} != friction_mu.len()={}",
            pads.len(),
            friction_mu.len()
        )));
    }
    if pads.len() > MAX_CONTACT_PADS {
        return Err(anim_err(format!(
            "evaluate_ferrari_canny_epsilon: {} pads exceeds MAX_CONTACT_PADS ({MAX_CONTACT_PADS})",
            pads.len()
        )));
    }
    if !char_radius.is_finite() || char_radius <= MIN_CHAR_RADIUS {
        return Err(anim_err(format!(
            "evaluate_ferrari_canny_epsilon: char_radius={char_radius} must be finite and > {MIN_CHAR_RADIUS}"
        )));
    }
    if !com_world.is_finite() {
        return Err(anim_err(
            "evaluate_ferrari_canny_epsilon: com_world must be finite",
        ));
    }
    if !engage_sd_tol.is_finite() || engage_sd_tol < 0.0 {
        return Err(anim_err(format!(
            "evaluate_ferrari_canny_epsilon: engage_sd_tol={engage_sd_tol} must be finite and >= 0.0"
        )));
    }
    for (idx, &mu) in friction_mu.iter().enumerate() {
        if !mu.is_finite() || mu < 0.0 {
            return Err(anim_err(format!(
                "evaluate_ferrari_canny_epsilon: friction_mu[{idx}]={mu} must be finite and >= 0.0"
            )));
        }
    }

    let l_char = f64::from(char_radius);
    let com = v3_f64(com_world);
    let mut wrenches: Vec<[f64; 6]> = Vec::new();

    for (pad, &mu_f32) in pads.iter().zip(friction_mu.iter()) {
        if !pad.enabled || f64::from(pad.signed_distance) > f64::from(engage_sd_tol) {
            continue;
        }
        let n_in = normalize3_or(scale3(v3_f64(pad.sdf_normal), -1.0), [0.0, 1.0, 0.0]);
        let r_norm = scale3(sub3(v3_f64(pad.world_point), com), 1.0 / l_char);
        let mu = f64::from(mu_f32);
        if mu == 0.0 {
            let tau = cross3(r_norm, n_in);
            wrenches.push([n_in[0], n_in[1], n_in[2], tau[0], tau[1], tau[2]]);
        } else {
            let (t1, t2) = tangent_basis_from_normal(n_in);
            let inv_norm = 1.0 / (1.0 + mu * mu).sqrt();
            for k in 0..8 {
                let d_vec = [
                    (n_in[0] + mu * (COS8[k] * t1[0] + SIN8[k] * t2[0])) * inv_norm,
                    (n_in[1] + mu * (COS8[k] * t1[1] + SIN8[k] * t2[1])) * inv_norm,
                    (n_in[2] + mu * (COS8[k] * t1[2] + SIN8[k] * t2[2])) * inv_norm,
                ];
                let tau = cross3(r_norm, d_vec);
                wrenches.push([d_vec[0], d_vec[1], d_vec[2], tau[0], tau[1], tau[2]]);
            }
        }
    }

    let wrench_count = wrenches.len();
    if wrench_count == 0 {
        return Ok(ForceClosureReport {
            is_force_closure: false,
            origin_simplex_distance: 0.0,
            epsilon: 0.0,
            worst_direction: [0.0; 6],
            wrench_count: 0,
        });
    }

    // 1. Feasibility: minimize 0.5 ||x||^2 over conv(W) via deterministic 256-step
    //    Away-Step Frank–Wolfe (linear convergence on polytopes, eliminating vanilla FW O(1/k) stalls).
    let mut weights = vec![0.0_f64; wrench_count];
    weights[0] = 1.0;
    let mut x = wrenches[0];
    for iter in 0..256 {
        let xx = dot6(x, x);
        if xx <= 1e-20 {
            break;
        }
        let mut fw_idx = 0usize;
        let mut fw_dot = f64::INFINITY;
        let mut aw_idx = 0usize;
        let mut aw_dot = f64::NEG_INFINITY;
        let mut has_aw = false;
        for (idx, &w) in wrenches.iter().enumerate() {
            let d = dot6(x, w);
            if d < fw_dot {
                fw_dot = d;
                fw_idx = idx;
            }
            if weights[idx] > 1e-15 && d > aw_dot {
                aw_dot = d;
                aw_idx = idx;
                has_aw = true;
            }
        }
        let g_fw = xx - fw_dot;
        if g_fw <= 1e-12 {
            break;
        }
        let g_aw = if has_aw { aw_dot - xx } else { -1.0 };
        let use_away = has_aw && g_aw > g_fw && weights[aw_idx] < 1.0 - 1e-15;

        if use_away {
            let w_aw = wrenches[aw_idx];
            let dir = [
                x[0] - w_aw[0],
                x[1] - w_aw[1],
                x[2] - w_aw[2],
                x[3] - w_aw[3],
                x[4] - w_aw[4],
                x[5] - w_aw[5],
            ];
            let dd = dot6(dir, dir);
            if dd <= 1e-20 {
                break;
            }
            let alpha_aw = weights[aw_idx];
            let gamma_max = alpha_aw / (1.0 - alpha_aw);
            let gamma = clamp_f64(g_aw / dd, 0.0, gamma_max);
            let scale = 1.0 + gamma;
            for slot in &mut weights {
                *slot *= scale;
            }
            if gamma >= gamma_max * (1.0 - 1e-12) {
                weights[aw_idx] = 0.0;
            } else {
                weights[aw_idx] = max_f64(0.0, weights[aw_idx] - gamma);
            }
            for k in 0..6 {
                x[k] += gamma * dir[k];
            }
        } else {
            let w_fw = wrenches[fw_idx];
            let dir = [
                w_fw[0] - x[0],
                w_fw[1] - x[1],
                w_fw[2] - x[2],
                w_fw[3] - x[3],
                w_fw[4] - x[4],
                w_fw[5] - x[5],
            ];
            let dd = dot6(dir, dir);
            if dd <= 1e-20 {
                break;
            }
            let gamma = clamp_f64(g_fw / dd, 0.0, 1.0);
            let keep = 1.0 - gamma;
            for slot in &mut weights {
                *slot *= keep;
            }
            weights[fw_idx] += gamma;
            for k in 0..6 {
                x[k] += gamma * dir[k];
            }
        }

        // Periodically recompute x from exact convex weights to prevent cumulative drift.
        if (iter & 31) == 31 {
            let mut sum_w = 0.0_f64;
            for &wi in &weights {
                sum_w += wi;
            }
            if sum_w > 1e-15 {
                let inv_sw = 1.0 / sum_w;
                let mut x_acc = [0.0_f64; 6];
                for (slot, &w) in weights.iter_mut().zip(wrenches.iter()) {
                    *slot *= inv_sw;
                    let wi = *slot;
                    if wi > 0.0 {
                        for k in 0..6 {
                            x_acc[k] += wi * w[k];
                        }
                    }
                }
                x = x_acc;
            }
        }
    }
    let origin_dist = dot6(x, x).sqrt();
    let mut min_sep_dot = f64::INFINITY;
    for &w in &wrenches {
        let d = dot6(x, w);
        if d < min_sep_dot {
            min_sep_dot = d;
        }
    }
    // Strict convex separation proof: if x^T w > 0 for all w in W, then u = -x / ||x||
    // separates 0 from conv(W) with support(-x / ||x||) = -min_sep_dot / ||x|| < 0.
    if origin_dist > 1e-6 && min_sep_dot > 1e-9 {
        let inv = 1.0 / origin_dist;
        let worst = [
            canonical_f64(-x[0] * inv),
            canonical_f64(-x[1] * inv),
            canonical_f64(-x[2] * inv),
            canonical_f64(-x[3] * inv),
            canonical_f64(-x[4] * inv),
            canonical_f64(-x[5] * inv),
        ];
        return Ok(ForceClosureReport {
            is_force_closure: false,
            origin_simplex_distance: canonical_f64(origin_dist),
            epsilon: 0.0,
            worst_direction: worst,
            wrench_count,
        });
    }

    // 2. Build canonical unit directions on S^5 (optional FW residual + 12 axes + 60 pairs + 128 seeded).
    let mut dirs: Vec<[f64; 6]> = Vec::with_capacity(201);
    if origin_dist > 1e-12 {
        let inv = 1.0 / origin_dist;
        dirs.push([
            -x[0] * inv,
            -x[1] * inv,
            -x[2] * inv,
            -x[3] * inv,
            -x[4] * inv,
            -x[5] * inv,
        ]);
    }
    for a in 0..6 {
        let mut pos = [0.0_f64; 6];
        let mut neg = [0.0_f64; 6];
        pos[a] = 1.0;
        neg[a] = -1.0;
        dirs.push(pos);
        dirs.push(neg);
    }
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    for a in 0..6 {
        for b in (a + 1)..6 {
            for sa in [-inv_s2, inv_s2] {
                for sb in [-inv_s2, inv_s2] {
                    let mut v = [0.0_f64; 6];
                    v[a] = sa;
                    v[b] = sb;
                    dirs.push(v);
                }
            }
        }
    }
    let mut sm = SplitMix::new(0x5343_5249_4d5f_4643);
    while dirs.len() < 200 && dirs.len() < MAX_FORCE_CLOSURE_DIRECTIONS {
        let mut v = [0.0_f64; 6];
        for slot in &mut v {
            // Sum of 4 centered uniforms gives isotropic smooth density on S^5 without trig.
            let mut acc = 0.0_f64;
            for _ in 0..4 {
                let u = ((sm.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                acc += 2.0 * u - 1.0;
            }
            *slot = acc;
        }
        let n = dot6(v, v).sqrt();
        if n > 1e-9 {
            for slot in &mut v {
                *slot /= n;
            }
            dirs.push(v);
        }
    }

    let support = |u: [f64; 6]| -> f64 {
        let mut best = f64::NEG_INFINITY;
        for &w in &wrenches {
            let d = dot6(u, w);
            if d > best {
                best = d;
            }
        }
        best
    };

    let mut scored: Vec<(f64, [f64; 6])> = dirs.into_iter().map(|u| (support(u), u)).collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_eps = scored[0].0;
    let mut best_dir = scored[0].1;

    // 3. Refine the 8 lowest-support directions with exact 6-wrench facet hyperplane solves
    //    and fixed-step subgradient descent on S^5.
    let refine_count = scored.len().min(8);
    let mut wrench_scores: Vec<(f64, usize)> = Vec::with_capacity(wrench_count);
    for &(init_s, init_u) in scored.iter().take(refine_count) {
        let mut u = init_u;
        let mut cur_s = init_s;
        for step in 0..12 {
            // Exact 6-wrench active-facet solve: pick 6 distinct top wrenches with linear independence.
            wrench_scores.clear();
            for (wi, &w) in wrenches.iter().enumerate() {
                wrench_scores.push((dot6(u, w), wi));
            }
            wrench_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            if wrench_scores.len() >= 6 {
                let mut mat = [[0.0_f64; 6]; 6];
                let mut basis = [[0.0_f64; 6]; 6];
                let mut basis_len = 0usize;
                for &(_, wi) in &wrench_scores {
                    let w = wrenches[wi];
                    let mut v = w;
                    for b in basis.iter().take(basis_len) {
                        let proj = dot6(v, *b);
                        for k in 0..6 {
                            v[k] -= proj * b[k];
                        }
                    }
                    let vn = dot6(v, v).sqrt();
                    if vn > 1e-9 {
                        let inv_vn = 1.0 / vn;
                        for k in 0..6 {
                            basis[basis_len][k] = v[k] * inv_vn;
                        }
                        mat[basis_len] = w;
                        basis_len += 1;
                        if basis_len == 6 {
                            break;
                        }
                    }
                }
                if basis_len == 6
                    && let Some(v) = solve_6x6(mat, [1.0; 6])
                {
                    let vn = dot6(v, v).sqrt();
                    if vn > 1e-12 && vn.is_finite() {
                        let u_facet = [
                            v[0] / vn,
                            v[1] / vn,
                            v[2] / vn,
                            v[3] / vn,
                            v[4] / vn,
                            v[5] / vn,
                        ];
                        let s_facet = support(u_facet);
                        if s_facet < best_eps {
                            best_eps = s_facet;
                            best_dir = u_facet;
                        }
                        if s_facet < cur_s {
                            cur_s = s_facet;
                            u = u_facet;
                        }
                    }
                }
            }

            // Projected subgradient step on S^5 away from the maximizing wrench.
            let w_max = wrenches[wrench_scores[0].1];
            let proj = dot6(w_max, u);
            let mut g_tan = [0.0_f64; 6];
            for k in 0..6 {
                g_tan[k] = w_max[k] - proj * u[k];
            }
            let gn = dot6(g_tan, g_tan).sqrt();
            if gn <= 1e-12 {
                break;
            }
            let alpha = 0.25 / ((step + 1) as f64);
            let mut u_next = [0.0_f64; 6];
            for k in 0..6 {
                u_next[k] = u[k] - alpha * (g_tan[k] / gn);
            }
            let un = dot6(u_next, u_next).sqrt();
            if un > 1e-12 {
                for slot in &mut u_next {
                    *slot /= un;
                }
                let s_next = support(u_next);
                if s_next < best_eps {
                    best_eps = s_next;
                    best_dir = u_next;
                }
                if s_next < cur_s {
                    cur_s = s_next;
                    u = u_next;
                }
            }
        }
    }

    let is_fc = best_eps > 1e-6;
    let eps_out = if is_fc { best_eps } else { 0.0 };
    Ok(ForceClosureReport {
        is_force_closure: is_fc,
        origin_simplex_distance: canonical_f64(origin_dist),
        epsilon: canonical_f64(eps_out),
        worst_direction: [
            canonical_f64(best_dir[0]),
            canonical_f64(best_dir[1]),
            canonical_f64(best_dir[2]),
            canonical_f64(best_dir[3]),
            canonical_f64(best_dir[4]),
            canonical_f64(best_dir[5]),
        ],
        wrench_count,
    })
}
