//! Clean-room deterministic skeleton retargeting, hemisphere continuity, and
//! multi-chain contact fitting (`scrim-anim::retarget`).
//!
//! Adapted clean-room from MIT-licensed patterns in `kevintngo/handcraft`
//! (`retarget/adapter.js`, Copyright (c) 2026 Kevin Ngo; see `THIRD_PARTY.md`),
//! written strictly in `#![forbid(unsafe_code)]` Rust using `scrim-math`
//! (`dmath` + `spatial`) for 4-way cross-platform bit-exact determinism.

pub mod adapter;
pub mod constraints;
pub mod contact;
pub mod contact_qa;
pub mod fit;
pub mod soft_pad;

pub use adapter::{
    AmbiguousBoneMatch, BoneFrameHint, BoneMatchConfig, BoneMatchReport, BoneSide, RetargetAdapter,
    RetargetClipConfig, RetargetConfig, match_bone_names,
};
pub use constraints::{
    CouplingMode, JointAxisKind, JointLimitSpec, LinearJointCoupling, LocalRotationJacobian,
    MAX_ACTIVE_DOFS, MAX_COUPLING_ROWS, apply_couplings_q, apply_q_to_pose,
    coupling_residual_and_weight, validate_coupling_system,
};
pub use contact::{
    ContactObjectiveSample, ContactPadSpec, ContactSolveReport, ContactSolverConfig,
    ForceClosureReport, MAX_CONTACT_PADS, MAX_FORCE_CLOSURE_DIRECTIONS, MAX_FRICTION_ITERS,
    MAX_LM_ITERS, MAX_LM_RETRIES, PadContactDiagnostic, evaluate_contact_objective,
    evaluate_ferrari_canny_epsilon, solve_friction_cone_forces, solve_multi_contact_lm,
};
pub use contact_qa::{
    BoneStitchMismatch, ClipStitchReport, DEFAULT_STITCH_DOT_TOL, MAX_QA_FRAMES,
    QUARTER_FRAME_OFFSETS, QuarterFrameContactReport, QuarterFrameSample,
    check_clip_stitch_continuity, require_chain_bones, sample_quarter_frame_contacts,
};
pub use fit::{
    BoneCapsuleSpec, FittedCapsule, LeverArmSeatConfig, LeverArmSeatReport, MAX_CAPSULE_SPECS,
    MAX_LEVER_ARM_ITERS, MAX_SELF_COLLISION_PAIRS, MAX_SMOOTH_HALF_WINDOW, SmoothingKernel,
    WindowEdgeMode, WindowSmoothConfig, fit_capsule_from_samples, seat_chain_lever_arm_sdf,
    smooth_quat_window, smooth_vec3_window,
};
pub use soft_pad::{
    ContactShadingChannels, HC_BISECTION_ITERS, HC_MIN_RESTITUTION_FLOOR, HILL_MAX_PENNATION_SIN,
    HILL_MAX_REST_PENNATION_RAD, HillMuscleEval, HillMusclePathPoint, HillMuscleSpec,
    MAX_HILL_ITERS, MAX_MUSCLES, MAX_SOFT_PADS, MAX_VIA_POINTS, MuscleShadingChannel,
    PadShadingChannel, SoftPadEvalInput, SoftPadEvalOutput, SoftPadMaterial, SoftPadMaterialSpec,
    build_contact_shading_channels, eval_hill_mtu_length, evaluate_hill_muscles, evaluate_soft_pad,
    evaluate_soft_pad_clip_step, evaluate_soft_pads, hill_active_force_length, hill_force_velocity,
    hill_passive_force_length, hill_tendon_force_strain, pad_annular_bulge_profile,
    pad_palmar_mask, solve_hill_mtu_equilibrium,
};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Mat3, Quat, Vec3};
use scrim_math::spatial::{dot4, normalize4, orthonormalized, rotation};

use crate::anim_err;
use crate::skeleton::{try_normalize_vec3, vec3_cross, vec3_dot, vec3_len};
use crate::types::{canon_f32, canon_quat};

/// Enforces deterministic shortest-arc quaternion hemisphere continuity across a
/// sequence of rotations so temporal filters, finite-difference derivatives, and
/// spline resamplers never jump across the `q` / `-q` double-cover seam.
///
/// Validates all quaternions up front (finite and non-zero length `dot4 >= 1e-6`),
/// returning `E-ANIM` without mutating `rotations` on error. Canonicalizes `-0.0`
/// lanes on every output entry.
pub fn enforce_hemisphere_continuity(rotations: &mut [Quat]) -> Result<(), Error> {
    let mut normalized = Vec::with_capacity(rotations.len());
    for (idx, &q) in rotations.iter().enumerate() {
        if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
            return Err(anim_err(format!(
                "enforce_hemisphere_continuity: rotations[{idx}]={q:?} must be finite"
            )));
        }
        let l2 = dot4(q, q);
        if !l2.is_finite() || l2 < 1e-6 {
            return Err(anim_err(format!(
                "enforce_hemisphere_continuity: rotations[{idx}]={q:?} has degenerate zero length"
            )));
        }
        let unit = normalize4(q);
        normalized.push(Quat::from_xyzw(
            canon_f32(unit.x),
            canon_f32(unit.y),
            canon_f32(unit.z),
            canon_f32(unit.w),
        ));
    }

    if let Some(first) = normalized.first_mut() {
        *first = canon_quat(*first);
    }
    for i in 1..normalized.len() {
        let d = dot4(normalized[i - 1], normalized[i]);
        if d < 0.0 {
            let q = normalized[i];
            normalized[i] = Quat::from_xyzw(
                canon_f32(-q.x),
                canon_f32(-q.y),
                canon_f32(-q.z),
                canon_f32(-q.w),
            );
        } else if d == 0.0 {
            normalized[i] = canon_quat(normalized[i]);
        }
    }
    rotations.copy_from_slice(&normalized);
    Ok(())
}

/// Overflow-safe vector normalization that scales extreme finite magnitudes before
/// squaring so very large hint vectors never overflow `f32::MAX`.
pub(crate) fn safe_normalize_vec3(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let peak = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
    if peak <= 1e-30 {
        return None;
    }
    let scaled = if peak > 1e18 || peak < 1e-18 {
        v / peak
    } else {
        v
    };
    try_normalize_vec3(scaled)
}

/// Constructs a right-handed orthonormal canonical bone frame (`Mat3` -> unit `Quat`)
/// with `+X` aligned to `primary_dir`.
///
/// Uses `fwd_hint` to anchor `+Z` (`Y = Z × X`) whenever `primary_dir` is not
/// collinear with `fwd_hint`, keeping rest-pose transitions in the coronal `XY`
/// plane (T-pose <-> A-pose <-> relaxed arms) completely free of 90° axial roll
/// discontinuities. When `primary_dir` is collinear with `fwd_hint`, falls back
/// cleanly to anchoring `+Y` from `up_hint` (`Z = X × Y`).
pub(crate) fn canonical_frame_quat(
    label: &str,
    primary_dir: Vec3,
    up_hint: Vec3,
    fwd_hint: Vec3,
) -> Result<Quat, Error> {
    let x = safe_normalize_vec3(primary_dir).ok_or_else(|| {
        anim_err(format!(
            "{label}: primary_dir={primary_dir:?} must be finite and non-zero"
        ))
    })?;

    let try_fwd = |hint: Vec3| -> Option<(Vec3, Vec3)> {
        let h = safe_normalize_vec3(hint)?;
        let z_raw = h - x * vec3_dot(h, x);
        if vec3_len(z_raw) <= 1e-4 {
            return None;
        }
        let z = try_normalize_vec3(z_raw)?;
        let y = try_normalize_vec3(vec3_cross(z, x))?;
        let z_ortho = try_normalize_vec3(vec3_cross(x, y))?;
        Some((y, z_ortho))
    };

    let try_up = |hint: Vec3| -> Option<(Vec3, Vec3)> {
        let h = safe_normalize_vec3(hint)?;
        let y_raw = h - x * vec3_dot(h, x);
        if vec3_len(y_raw) <= 1e-4 {
            return None;
        }
        let y = try_normalize_vec3(y_raw)?;
        let z = try_normalize_vec3(vec3_cross(x, y))?;
        let y_ortho = try_normalize_vec3(vec3_cross(z, x))?;
        Some((y_ortho, z))
    };

    let (y, z) = try_fwd(fwd_hint)
        .or_else(|| try_up(up_hint))
        .ok_or_else(|| {
            anim_err(format!(
                "{label}: both fwd_hint={fwd_hint:?} and up_hint={up_hint:?} are degenerate or collinear with primary_dir={primary_dir:?}"
            ))
        })?;

    let basis = orthonormalized(Mat3::from_cols(x, y, z));
    let q = rotation(basis).to_glam();
    Ok(canon_quat(normalize4(q)))
}
