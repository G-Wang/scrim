//! Deterministic quantile bone-capsule fitting, stateless lever-arm SDF seating
//! with inter-limb self-collision clearance, and windowed temporal smoothing
//! (`scrim-anim::retarget::fit`).
//!
//! Adapted clean-room from MIT-licensed patterns in
//! `gokayfem/conceptual-smooth-rigging` (quantile capsule fitting) and
//! `kevintngo/handcraft` (`retarget/fit.js` lever-arm seating; see `THIRD_PARTY.md`),
//! rewritten strictly in `#![forbid(unsafe_code)]` Rust over `scrim-math::sdf`,
//! `scrim-math::stats::percentile`, and `scrim-math::dmath` for 4-way cross-platform
//! bit-exact determinism.

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::dmath::{self, clamp_f64, max_f64};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::sdf::{SdfNode, ValidatedSdf, closest_points_segment_segment_f64};
use scrim_math::stats::percentile;

use crate::anim_err;
use crate::retarget::constraints::{
    CouplingMode, JointLimitSpec, LinearJointCoupling, validate_coupling_system,
};
use crate::retarget::enforce_hemisphere_continuity;
use crate::skeleton::{LocalPose, MAX_SKELETON_BONES, ModelPose, Skeleton};
use crate::types::{MAX_ANIM_COORD, canon_f32, canon_quat, canon_vec3, vec3_in_range};

/// Maximum outer iteration sweeps permitted by [`seat_chain_lever_arm_sdf`].
pub const MAX_LEVER_ARM_ITERS: u32 = 16;

/// Maximum half-window radius permitted by [`smooth_vec3_window`] and [`smooth_quat_window`].
pub const MAX_SMOOTH_HALF_WINDOW: usize = 64;

/// Maximum bone capsules accepted by [`seat_chain_lever_arm_sdf`].
pub const MAX_CAPSULE_SPECS: usize = MAX_SKELETON_BONES;

/// Maximum pairwise self-collision pairs accepted by [`seat_chain_lever_arm_sdf`].
pub const MAX_SELF_COLLISION_PAIRS: usize = 512;

const PI_F32: f32 = std::f32::consts::PI;

/// Five uniform capsule stations along `local_a..=local_b`.
const CAPSULE_STATIONS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// Result of quantile-based capsule fitting from vertex/surface samples around a bone axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FittedCapsule {
    /// Proximal capsule endpoint along the bone axis (`origin + t_lo * axis`).
    pub a: Vec3,
    /// Distal capsule endpoint along the bone axis (`origin + t_hi * axis`).
    pub b: Vec3,
    /// Fitted positive capsule radius (`>= min_radius`).
    pub radius: f32,
    /// Number of samples processed.
    pub sample_count: usize,
}

/// Capsule collision volume attached in a bone's local coordinate frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneCapsuleSpec {
    /// Index into `Skeleton::bones()`.
    pub bone_idx: u16,
    /// Local-space start endpoint of the capsule spine.
    pub local_a: Vec3,
    /// Local-space end endpoint of the capsule spine.
    pub local_b: Vec3,
    /// Positive capsule radius in meters.
    pub radius: f32,
}

/// Configuration parameters for [`seat_chain_lever_arm_sdf`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeverArmSeatConfig {
    /// Number of fixed outer sweeps (`1..=MAX_LEVER_ARM_ITERS`, default `8`).
    pub max_iters: u32,
    /// Desired clearance outside the target SDF zero-isosurface (`>= 0.0`, default `0.0`).
    pub target_clearance: f32,
    /// Damping factor `∈ (0.0, 1.0]` applied to lever-arm angular updates (default `0.65`).
    pub step_damping: f32,
    /// Maximum absolute angular update per DOF per step in radians (`(0.0, PI]`, default `0.35`).
    pub max_step_rad: f32,
    /// Positive denominator regularization added to squared leverage (`> 0.0`, default `1e-4`).
    pub lever_regularization: f32,
    /// Extra pairwise self-collision separation clearance in meters (`>= 0.0`, default `0.0`).
    pub self_clearance: f32,
}

impl Default for LeverArmSeatConfig {
    fn default() -> Self {
        Self {
            max_iters: 8,
            target_clearance: 0.0,
            step_damping: 0.65,
            max_step_rad: 0.35,
            lever_regularization: 1e-4,
            self_clearance: 0.0,
        }
    }
}

/// Summary metrics emitted by [`seat_chain_lever_arm_sdf`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeverArmSeatReport {
    /// Number of outer seating sweeps executed.
    pub iterations: u32,
    /// Peak SDF penetration (`max(0, eff_r + target_clearance - signed_distance)`) before seating.
    pub initial_max_sdf_penetration: f32,
    /// Peak SDF penetration after seating.
    pub final_max_sdf_penetration: f32,
    /// Peak pairwise bone-capsule self-penetration before seating.
    pub initial_max_self_penetration: f32,
    /// Peak pairwise bone-capsule self-penetration after seating.
    pub final_max_self_penetration: f32,
}

/// Symmetric finite-impulse-response smoothing kernel for stateless windowed filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmoothingKernel {
    /// Uniform boxcar weights (`w(d) = 1.0`).
    Box,
    /// Linear tent weights (`w(d) = 1.0 - |d| / (half_window + 1)`).
    Triangular,
    /// Discrete Gaussian weights (`w(d) = exp(-0.5 * (d / sigma_samples)^2)` via `dmath::exp`).
    Gaussian {
        /// Positive finite standard deviation in sample units.
        sigma_samples: f32,
    },
}

/// Boundary extension policy when the symmetric smoothing window exceeds `[0, len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowEdgeMode {
    /// Replicate boundary samples (`0` and `len - 1`).
    Clamp,
    /// Mirror-reflect indices around boundary samples without duplicating the endpoint.
    Reflect,
}

/// Configuration for [`smooth_vec3_window`] and [`smooth_quat_window`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowSmoothConfig {
    /// Half-width of the symmetric window (`0..=MAX_SMOOTH_HALF_WINDOW`).
    pub half_window: usize,
    /// Non-negative symmetric kernel weights.
    pub kernel: SmoothingKernel,
    /// Boundary indexing policy.
    pub edge_mode: WindowEdgeMode,
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sub3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn lerp3_f64(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let s = 1.0 - t;
    [
        a[0] * s + b[0] * t,
        a[1] * s + b[1] * t,
        a[2] * s + b[2] * t,
    ]
}

#[inline]
fn vec3_to_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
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
fn normalize_f64_3_checked(v: [f64; 3]) -> Option<[f64; 3]> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return None;
    }
    let peak = max_f64(v[0].abs(), max_f64(v[1].abs(), v[2].abs()));
    if peak <= 1e-30 {
        return None;
    }
    let scaled = if peak > 1e150 || peak < 1e-150 {
        [v[0] / peak, v[1] / peak, v[2] / peak]
    } else {
        v
    };
    let len = (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        return None;
    }
    let inv = 1.0 / len;
    Some([scaled[0] * inv, scaled[1] * inv, scaled[2] * inv])
}

/// Fits a robust outlier-resistant capsule around `(origin, axis_dir)` using deterministic
/// `f64` nearest-rank quantiles ([`scrim_math::stats::percentile`]).
///
/// - Axial span `[t_lo, t_hi]` is taken at `[axial_trim_quantile, 1.0 - axial_trim_quantile]`.
/// - Radial thickness is taken at `radius_quantile` clamped from below by `min_radius`.
pub fn fit_capsule_from_samples(
    origin: Vec3,
    axis_dir: Vec3,
    samples: &[Vec3],
    radius_quantile: f64,
    axial_trim_quantile: f64,
    min_samples: usize,
    min_radius: f32,
) -> Result<FittedCapsule, Error> {
    if !origin.is_finite() {
        return Err(anim_err(format!(
            "fit_capsule_from_samples: origin={origin:?} must be finite"
        )));
    }
    let Some(u) = normalize_f64_3_checked(vec3_to_f64(axis_dir)) else {
        return Err(anim_err(format!(
            "fit_capsule_from_samples: axis_dir={axis_dir:?} must be finite and non-zero"
        )));
    };
    if min_samples == 0 {
        return Err(anim_err(
            "fit_capsule_from_samples: min_samples must be >= 1",
        ));
    }
    if samples.len() < min_samples {
        return Err(anim_err(format!(
            "fit_capsule_from_samples: sample count {} is below min_samples ({min_samples})",
            samples.len()
        )));
    }
    if !radius_quantile.is_finite() || !(radius_quantile > 0.0 && radius_quantile <= 1.0) {
        return Err(anim_err(format!(
            "fit_capsule_from_samples: radius_quantile={radius_quantile} must be finite and in (0.0, 1.0]"
        )));
    }
    if !axial_trim_quantile.is_finite() || !(0.0..0.5).contains(&axial_trim_quantile) {
        return Err(anim_err(format!(
            "fit_capsule_from_samples: axial_trim_quantile={axial_trim_quantile} must be finite and in [0.0, 0.5)"
        )));
    }
    if !min_radius.is_finite() || min_radius <= 0.0 {
        return Err(anim_err(format!(
            "fit_capsule_from_samples: min_radius={min_radius} must be finite and > 0.0"
        )));
    }

    let orig = vec3_to_f64(origin);
    let mut axial = Vec::with_capacity(samples.len());
    let mut radial = Vec::with_capacity(samples.len());

    for (idx, &s) in samples.iter().enumerate() {
        if !s.is_finite() {
            return Err(anim_err(format!(
                "fit_capsule_from_samples: samples[{idx}]={s:?} must be finite"
            )));
        }
        let d = sub3_f64(vec3_to_f64(s), orig);
        let t = dot3_f64(d, u);
        let perp = [d[0] - t * u[0], d[1] - t * u[1], d[2] - t * u[2]];
        let r = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
        axial.push(t);
        radial.push(r);
    }

    axial.sort_by(f64::total_cmp);
    radial.sort_by(f64::total_cmp);

    let t_lo = percentile(&axial, axial_trim_quantile).ok_or_else(|| {
        anim_err("fit_capsule_from_samples: failed to compute lower axial quantile")
    })?;
    let t_hi = percentile(&axial, 1.0 - axial_trim_quantile).ok_or_else(|| {
        anim_err("fit_capsule_from_samples: failed to compute upper axial quantile")
    })?;
    let r_q = percentile(&radial, radius_quantile)
        .ok_or_else(|| anim_err("fit_capsule_from_samples: failed to compute radial quantile"))?;

    let a_f64 = [
        orig[0] + t_lo * u[0],
        orig[1] + t_lo * u[1],
        orig[2] + t_lo * u[2],
    ];
    let b_f64 = [
        orig[0] + t_hi * u[0],
        orig[1] + t_hi * u[1],
        orig[2] + t_hi * u[2],
    ];
    let radius_f64 = max_f64(r_q, f64::from(min_radius));

    let a = Vec3::new(a_f64[0] as f32, a_f64[1] as f32, a_f64[2] as f32);
    let b = Vec3::new(b_f64[0] as f32, b_f64[1] as f32, b_f64[2] as f32);
    let radius = radius_f64 as f32;

    if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return Err(anim_err(
            "fit_capsule_from_samples: fitted capsule coordinates overflowed finite f32 range",
        ));
    }

    Ok(FittedCapsule {
        a: canon_vec3(a),
        b: canon_vec3(b),
        radius: canon_f32(radius),
        sample_count: samples.len(),
    })
}

/// Evaluates world-space capsule segment endpoints and effective radius for `cap` under `model`.
#[inline]
fn world_capsule(cap: &BoneCapsuleSpec, model: &ModelPose) -> ([f64; 3], [f64; 3], f64) {
    let trs = model.bones[cap.bone_idx as usize];
    let a = vec3_to_f64(trs.transform_point(cap.local_a));
    let b = vec3_to_f64(trs.transform_point(cap.local_b));
    let scale_max = dmath::max(trs.scale.x, dmath::max(trs.scale.y, trs.scale.z));
    let eff_r = f64::from(cap.radius) * f64::from(scale_max);
    (a, b, eff_r)
}

/// Measures maximum SDF penetration across all capsules (5 stations each) and maximum
/// pairwise self-collision penetration across `self_collision_pairs`.
fn measure_penetrations(
    capsules: &[BoneCapsuleSpec],
    capsule_map: &BTreeMap<u16, usize>,
    self_collision_pairs: &[(u16, u16)],
    target_sdf: ValidatedSdf<'_>,
    model: &ModelPose,
    target_clearance: f64,
    self_clearance: f64,
) -> Result<(f64, f64), Error> {
    let mut max_sdf = 0.0_f64;
    for cap in capsules {
        let (wa, wb, eff_r) = world_capsule(cap, model);
        for &u in &CAPSULE_STATIONS {
            let p = lerp3_f64(wa, wb, u);
            let q = target_sdf
                .query(p)
                .map_err(|e| anim_err(format!("seat_chain_lever_arm_sdf: {e}")))?;
            let pen = eff_r + target_clearance - q.signed_distance;
            if pen > max_sdf {
                max_sdf = pen;
            }
        }
    }

    let mut max_self = 0.0_f64;
    for &(ba, bb) in self_collision_pairs {
        let cap_a = &capsules[capsule_map[&ba]];
        let cap_b = &capsules[capsule_map[&bb]];
        let (a0, a1, ra) = world_capsule(cap_a, model);
        let (b0, b1, rb) = world_capsule(cap_b, model);
        let cp = closest_points_segment_segment_f64(a0, a1, b0, b1)
            .map_err(|e| anim_err(format!("seat_chain_lever_arm_sdf: {e}")))?;
        let pen = (ra + rb + self_clearance) - cp.dist;
        if pen > max_self {
            max_self = pen;
        }
    }

    Ok((max_sdf, max_self))
}

/// Writes clamped `q` values into `local_pose` rotations (never modifying bone translations
/// or scales) and recomputes `model_pose` via forward kinematics.
fn sync_pose_from_q(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    q: &mut [f32],
    local_pose: &mut LocalPose,
    model_pose: &mut ModelPose,
) {
    let mut offset = 0usize;
    for spec in specs {
        let n = spec.dof_count() as usize;
        let mut local = [0.0_f32; 3];
        local[..n].copy_from_slice(&q[offset..offset + n]);
        let clamped = spec.clamp_q(local);
        q[offset..offset + n].copy_from_slice(&clamped[..n]);
        local_pose.bones[spec.bone_idx as usize].rotation = spec.eval_local_rotation(clamped);
        offset += n;
    }
    skeleton.eval_model_pose(local_pose, model_pose);
}

/// Stateless lever-arm SDF seating and pairwise inter-limb self-collision clearance.
///
/// Operates purely in rotational generalized coordinates `q` (preserving all bone
/// translations and lengths to machine precision) over fixed deterministic sweeps:
/// 1. Validates all inputs atomically (no mutation on error), including uniform positive
///    bone scales (required for exact rotational lever-arm Jacobians), bounded capsule
///    geometry, and pre-validated `target_sdf` ([`SdfNode::prepare`]).
/// 2. Applies linear couplings; for [`CouplingMode::UnilateralContactOverride`],
///    `override_pad` indexes into `capsules` (`< capsules.len()`) and scales unilateral
///    pull by `blocked_weight_fraction` whenever that capsule penetrates `target_sdf`
///    (`pen > 1e-7`).
/// 3. Evaluates 5 stations along each [`BoneCapsuleSpec`] against `target_sdf` and
///    pushes penetrating stations outward using exact ancestor joint lever-arms
///    `a_k^(w) × (p - o_k^(w))`.
/// 4. Separates penetrating `self_collision_pairs` using exact segment–segment closest
///    points ([`closest_points_segment_segment_f64`]) and relative ancestor lever-arms.
/// 5. Re-clamps `q` to [`JointLimitSpec`] bounds and tracks the lowest-penetration pose
///    across sweeps so peak combined penetration never increases.
#[allow(clippy::too_many_arguments)]
pub fn seat_chain_lever_arm_sdf(
    skeleton: &Skeleton,
    specs: &[JointLimitSpec],
    couplings: &[LinearJointCoupling],
    capsules: &[BoneCapsuleSpec],
    self_collision_pairs: &[(u16, u16)],
    target_sdf: &SdfNode,
    config: LeverArmSeatConfig,
    local_pose: &mut LocalPose,
    q: &mut [f32],
) -> Result<LeverArmSeatReport, Error> {
    let bone_count = skeleton.bone_count();
    if local_pose.bones.len() != bone_count {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: local_pose has {} bones, skeleton has {bone_count}",
            local_pose.bones.len()
        )));
    }
    let mut work_local_bones = Vec::with_capacity(bone_count);
    for (idx, trs) in local_pose.bones.iter().enumerate() {
        let clean = trs.validated(&format!("seat_chain_lever_arm_sdf local_pose.bones[{idx}]"))?;
        let min_s = dmath::min(clean.scale.x, dmath::min(clean.scale.y, clean.scale.z));
        let max_s = dmath::max(clean.scale.x, dmath::max(clean.scale.y, clean.scale.z));
        if max_s <= 0.0 || (max_s - min_s) / max_s > 1e-4 {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: local_pose.bones[{idx}].scale={:?} must be uniform",
                clean.scale
            )));
        }
        work_local_bones.push(clean);
    }

    let dof_map = validate_coupling_system(specs, couplings, bone_count)?;
    if q.len() != dof_map.len() {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: q.len()={} does not match total active DOFs ({})",
            q.len(),
            dof_map.len()
        )));
    }
    for (idx, &v) in q.iter().enumerate() {
        if !v.is_finite() {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: q[{idx}]={v} must be finite"
            )));
        }
    }

    let validated_sdf = target_sdf.prepare().map_err(|e| {
        anim_err(format!(
            "seat_chain_lever_arm_sdf: invalid target_sdf ({e})"
        ))
    })?;

    if config.max_iters == 0 || config.max_iters > MAX_LEVER_ARM_ITERS {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: max_iters={} must be in 1..={MAX_LEVER_ARM_ITERS}",
            config.max_iters
        )));
    }
    if !config.target_clearance.is_finite() || config.target_clearance < 0.0 {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: target_clearance={} must be finite and >= 0.0",
            config.target_clearance
        )));
    }
    if !config.step_damping.is_finite()
        || !(config.step_damping > 0.0 && config.step_damping <= 1.0)
    {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: step_damping={} must be finite and in (0.0, 1.0]",
            config.step_damping
        )));
    }
    if !config.max_step_rad.is_finite()
        || !(config.max_step_rad > 0.0 && config.max_step_rad <= PI_F32)
    {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: max_step_rad={} must be finite and in (0.0, PI]",
            config.max_step_rad
        )));
    }
    if !config.lever_regularization.is_finite() || config.lever_regularization <= 0.0 {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: lever_regularization={} must be finite and > 0.0",
            config.lever_regularization
        )));
    }
    if !config.self_clearance.is_finite() || config.self_clearance < 0.0 {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: self_clearance={} must be finite and >= 0.0",
            config.self_clearance
        )));
    }

    if capsules.len() > MAX_CAPSULE_SPECS {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: {} capsules exceeds MAX_CAPSULE_SPECS ({MAX_CAPSULE_SPECS})",
            capsules.len()
        )));
    }
    let mut capsule_map = BTreeMap::new();
    for (idx, cap) in capsules.iter().enumerate() {
        if (cap.bone_idx as usize) >= bone_count {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: capsules[{idx}].bone_idx={} out of bounds ({bone_count})",
                cap.bone_idx
            )));
        }
        if !vec3_in_range(cap.local_a, -MAX_ANIM_COORD, MAX_ANIM_COORD)
            || !vec3_in_range(cap.local_b, -MAX_ANIM_COORD, MAX_ANIM_COORD)
        {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: capsules[{idx}] endpoints must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]"
            )));
        }
        if !cap.radius.is_finite() || cap.radius <= 0.0 || cap.radius > MAX_ANIM_COORD {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: capsules[{idx}].radius={} must be finite and in (0.0, {MAX_ANIM_COORD}]",
                cap.radius
            )));
        }
        if capsule_map.insert(cap.bone_idx, idx).is_some() {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: duplicate BoneCapsuleSpec for bone_idx={}",
                cap.bone_idx
            )));
        }
    }

    for (row_idx, c) in couplings.iter().enumerate() {
        if let CouplingMode::UnilateralContactOverride { override_pad, .. } = c.mode
            && (override_pad as usize) >= capsules.len()
        {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: coupling[{row_idx}] override_pad={override_pad} out of bounds for capsules.len()={}",
                capsules.len()
            )));
        }
    }

    if self_collision_pairs.len() > MAX_SELF_COLLISION_PAIRS {
        return Err(anim_err(format!(
            "seat_chain_lever_arm_sdf: {} self_collision_pairs exceeds MAX_SELF_COLLISION_PAIRS ({MAX_SELF_COLLISION_PAIRS})",
            self_collision_pairs.len()
        )));
    }
    let mut prev_pair: Option<(u16, u16)> = None;
    for &(a, b) in self_collision_pairs {
        if a >= b {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: self_collision pair ({a}, {b}) must satisfy a < b"
            )));
        }
        if let Some(prev) = prev_pair
            && (a, b) <= prev
        {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: self_collision_pairs must be strictly sorted and unique (got ({a}, {b}) after {prev:?})"
            )));
        }
        if !capsule_map.contains_key(&a) || !capsule_map.contains_key(&b) {
            return Err(anim_err(format!(
                "seat_chain_lever_arm_sdf: self_collision pair ({a}, {b}) references a bone without a BoneCapsuleSpec"
            )));
        }
        prev_pair = Some((a, b));
    }

    // Precompute spec offsets and topological ancestor spec lists per bone.
    let mut spec_offsets = Vec::with_capacity(specs.len());
    let mut bone_to_spec = BTreeMap::new();
    let mut offset = 0usize;
    for (s_idx, spec) in specs.iter().enumerate() {
        spec_offsets.push(offset);
        bone_to_spec.insert(spec.bone_idx, s_idx);
        offset += spec.dof_count() as usize;
    }

    let bones = skeleton.bones();
    let mut bone_ancestor_specs: Vec<Vec<usize>> = Vec::with_capacity(bone_count);
    for b_idx in 0..bone_count {
        let mut chain = Vec::new();
        let mut cur = Some(b_idx as u16);
        while let Some(bi) = cur {
            if let Some(&s_idx) = bone_to_spec.get(&bi) {
                chain.push(s_idx);
            }
            cur = bones[bi as usize].parent;
        }
        chain.reverse();
        bone_ancestor_specs.push(chain);
    }

    // Canonical capsule iteration order: ascending by bone_idx (topological order).
    let sorted_cap_indices: Vec<usize> = capsule_map.values().copied().collect();

    let mut work_local = LocalPose {
        bones: work_local_bones,
    };
    let mut work_q = q.to_vec();
    let mut model_pose = ModelPose::default();
    sync_pose_from_q(
        skeleton,
        specs,
        &mut work_q,
        &mut work_local,
        &mut model_pose,
    );

    let target_clearance = f64::from(config.target_clearance);
    let self_clearance = f64::from(config.self_clearance);
    let step_damping = f64::from(config.step_damping);
    let max_step = f64::from(config.max_step_rad);
    let reg = f64::from(config.lever_regularization);

    let (init_sdf_pen, init_self_pen) = measure_penetrations(
        capsules,
        &capsule_map,
        self_collision_pairs,
        validated_sdf,
        &model_pose,
        target_clearance,
        self_clearance,
    )?;

    let mut best_q = work_q.clone();
    let mut best_local = work_local.clone();
    let mut best_sdf_pen = init_sdf_pen;
    let mut best_self_pen = init_self_pen;

    let mut iters_run = 0u32;
    let mut capsule_alpha = vec![0.0_f64; capsules.len()];
    for _ in 0..config.max_iters {
        iters_run += 1;

        // 1. Apply couplings before clearance sweeps, honoring override_pad and blocked_weight_fraction.
        if !couplings.is_empty() {
            capsule_alpha.fill(0.0);
            for (cap_idx, cap) in capsules.iter().enumerate() {
                let (wa, wb, eff_r) = world_capsule(cap, &model_pose);
                for &u in &CAPSULE_STATIONS {
                    let p = lerp3_f64(wa, wb, u);
                    let query = validated_sdf
                        .query(p)
                        .map_err(|e| anim_err(format!("seat_chain_lever_arm_sdf: {e}")))?;
                    if eff_r + target_clearance - query.signed_distance > 1e-7 {
                        capsule_alpha[cap_idx] = 1.0;
                        break;
                    }
                }
            }

            for c in couplings {
                if c.weight <= 0.0 {
                    continue;
                }
                let dst_idx = dof_map[&c.dst];
                let mut target = f64::from(c.bias_rad);
                for &(key, coeff) in &c.terms {
                    target += f64::from(coeff) * f64::from(work_q[dof_map[&key]]);
                }
                match c.mode {
                    CouplingMode::Hard => {
                        work_q[dst_idx] = canon_f32(target as f32);
                    }
                    CouplingMode::UnilateralAtLeast => {
                        if f64::from(work_q[dst_idx]) < target {
                            work_q[dst_idx] = canon_f32(target as f32);
                        }
                    }
                    CouplingMode::UnilateralContactOverride {
                        override_pad,
                        blocked_weight_fraction,
                    } => {
                        let cur = f64::from(work_q[dst_idx]);
                        if cur < target {
                            let alpha = capsule_alpha[override_pad as usize];
                            let eta = f64::from(blocked_weight_fraction);
                            let blend = eta + (1.0 - eta) * (1.0 - alpha);
                            work_q[dst_idx] = canon_f32((cur + blend * (target - cur)) as f32);
                        }
                    }
                }
            }
            sync_pose_from_q(
                skeleton,
                specs,
                &mut work_q,
                &mut work_local,
                &mut model_pose,
            );
        }

        // 2. Per-capsule SDF lever-arm seating sweep in canonical topological order.
        for &cap_idx in &sorted_cap_indices {
            let cap = &capsules[cap_idx];
            let (wa, wb, eff_r) = world_capsule(cap, &model_pose);

            let mut worst_pen = 0.0_f64;
            let mut worst_point = [0.0_f64; 3];
            let mut worst_normal = [0.0_f64; 3];
            for &u in &CAPSULE_STATIONS {
                let p = lerp3_f64(wa, wb, u);
                let query = validated_sdf
                    .query(p)
                    .map_err(|e| anim_err(format!("seat_chain_lever_arm_sdf: {e}")))?;
                let pen = eff_r + target_clearance - query.signed_distance;
                if pen > worst_pen {
                    worst_pen = pen;
                    worst_point = p;
                    worst_normal = query.normal;
                }
            }

            if worst_pen <= 1e-7 {
                continue;
            }

            let ancestors = &bone_ancestor_specs[cap.bone_idx as usize];
            if ancestors.is_empty() {
                continue;
            }

            let mut dof_levers: Vec<(usize, f64)> = Vec::new();
            let mut denom = reg;
            for &s_idx in ancestors {
                let spec = &specs[s_idx];
                let q_off = spec_offsets[s_idx];
                let n = spec.dof_count() as usize;
                let mut local_q = [0.0_f32; 3];
                local_q[..n].copy_from_slice(&work_q[q_off..q_off + n]);

                let jac = spec.local_rotation_jacobian(local_q);
                let parent_rot = match bones[spec.bone_idx as usize].parent {
                    None => [0.0, 0.0, 0.0, 1.0],
                    Some(p) => quat_to_f64_unit(model_pose.bones[p as usize].rotation),
                };
                let pivot = vec3_to_f64(model_pose.bones[spec.bone_idx as usize].translation);
                let arm = sub3_f64(worst_point, pivot);

                for (slot, &axis_local) in jac.axes_parent.iter().enumerate().take(n) {
                    let axis_w = quat_rotate_f64(parent_rot, axis_local);
                    let vel = cross3_f64(axis_w, arm);
                    let lever = dot3_f64(vel, worst_normal);
                    denom += lever * lever;
                    dof_levers.push((q_off + slot, lever));
                }
            }

            for &(q_idx, lever) in &dof_levers {
                let dq = clamp_f64(
                    step_damping * (worst_pen * lever / denom),
                    -max_step,
                    max_step,
                );
                work_q[q_idx] = canon_f32((f64::from(work_q[q_idx]) + dq) as f32);
            }
            sync_pose_from_q(
                skeleton,
                specs,
                &mut work_q,
                &mut work_local,
                &mut model_pose,
            );
        }

        // 3. Pairwise self-collision capsule separation sweep in canonical sorted pair order.
        for &(ba, bb) in self_collision_pairs {
            let cap_a = &capsules[capsule_map[&ba]];
            let cap_b = &capsules[capsule_map[&bb]];
            let (a0, a1, ra) = world_capsule(cap_a, &model_pose);
            let (b0, b1, rb) = world_capsule(cap_b, &model_pose);
            let cp = closest_points_segment_segment_f64(a0, a1, b0, b1)
                .map_err(|e| anim_err(format!("seat_chain_lever_arm_sdf: {e}")))?;
            let pen = (ra + rb + self_clearance) - cp.dist;
            if pen <= 1e-7 {
                continue;
            }

            // Unit normal pointing from B to A.
            let sep = if cp.dist > 1e-9 {
                let d = sub3_f64(cp.c1, cp.c2);
                [d[0] / cp.dist, d[1] / cp.dist, d[2] / cp.dist]
            } else {
                let oa = vec3_to_f64(model_pose.bones[ba as usize].translation);
                let ob = vec3_to_f64(model_pose.bones[bb as usize].translation);
                normalize_f64_3_checked(sub3_f64(oa, ob)).unwrap_or([0.0, 1.0, 0.0])
            };

            let anc_a = &bone_ancestor_specs[ba as usize];
            let anc_b = &bone_ancestor_specs[bb as usize];
            let mut union_specs = BTreeSet::new();
            for &s in anc_a {
                union_specs.insert(s);
            }
            for &s in anc_b {
                union_specs.insert(s);
            }
            if union_specs.is_empty() {
                continue;
            }

            let mut dof_levers: Vec<(usize, f64)> = Vec::new();
            let mut denom = reg;
            for &s_idx in &union_specs {
                let is_a = anc_a.contains(&s_idx);
                let is_b = anc_b.contains(&s_idx);
                let spec = &specs[s_idx];
                let q_off = spec_offsets[s_idx];
                let n = spec.dof_count() as usize;
                let mut local_q = [0.0_f32; 3];
                local_q[..n].copy_from_slice(&work_q[q_off..q_off + n]);

                let jac = spec.local_rotation_jacobian(local_q);
                let parent_rot = match bones[spec.bone_idx as usize].parent {
                    None => [0.0, 0.0, 0.0, 1.0],
                    Some(p) => quat_to_f64_unit(model_pose.bones[p as usize].rotation),
                };
                let pivot = vec3_to_f64(model_pose.bones[spec.bone_idx as usize].translation);
                let arm_a = sub3_f64(cp.c1, pivot);
                let arm_b = sub3_f64(cp.c2, pivot);

                for (slot, &axis_local) in jac.axes_parent.iter().enumerate().take(n) {
                    let axis_w = quat_rotate_f64(parent_rot, axis_local);
                    let va = if is_a {
                        cross3_f64(axis_w, arm_a)
                    } else {
                        [0.0; 3]
                    };
                    let vb = if is_b {
                        cross3_f64(axis_w, arm_b)
                    } else {
                        [0.0; 3]
                    };
                    let lever = dot3_f64(sub3_f64(va, vb), sep);
                    denom += lever * lever;
                    dof_levers.push((q_off + slot, lever));
                }
            }

            for &(q_idx, lever) in &dof_levers {
                let dq = clamp_f64(step_damping * (pen * lever / denom), -max_step, max_step);
                work_q[q_idx] = canon_f32((f64::from(work_q[q_idx]) + dq) as f32);
            }
            sync_pose_from_q(
                skeleton,
                specs,
                &mut work_q,
                &mut work_local,
                &mut model_pose,
            );
        }

        let (cur_sdf_pen, cur_self_pen) = measure_penetrations(
            capsules,
            &capsule_map,
            self_collision_pairs,
            validated_sdf,
            &model_pose,
            target_clearance,
            self_clearance,
        )?;
        if cur_sdf_pen + cur_self_pen <= best_sdf_pen + best_self_pen {
            best_sdf_pen = cur_sdf_pen;
            best_self_pen = cur_self_pen;
            best_q.clone_from(&work_q);
            best_local.clone_from(&work_local);
        }
        if cur_sdf_pen <= 1e-6 && cur_self_pen <= 1e-6 {
            break;
        }
    }

    let report = LeverArmSeatReport {
        iterations: iters_run,
        initial_max_sdf_penetration: canon_f32(init_sdf_pen as f32),
        final_max_sdf_penetration: canon_f32(best_sdf_pen as f32),
        initial_max_self_penetration: canon_f32(init_self_pen as f32),
        final_max_self_penetration: canon_f32(best_self_pen as f32),
    };
    if !report.initial_max_sdf_penetration.is_finite()
        || !report.final_max_sdf_penetration.is_finite()
        || !report.initial_max_self_penetration.is_finite()
        || !report.final_max_self_penetration.is_finite()
    {
        return Err(anim_err(
            "seat_chain_lever_arm_sdf: penetration metric overflowed finite f32 range",
        ));
    }

    q.copy_from_slice(&best_q);
    local_pose.bones.copy_from_slice(&best_local.bones);

    Ok(report)
}

fn validate_smooth_config(label: &str, config: WindowSmoothConfig) -> Result<(), Error> {
    if config.half_window > MAX_SMOOTH_HALF_WINDOW {
        return Err(anim_err(format!(
            "{label}: half_window={} exceeds MAX_SMOOTH_HALF_WINDOW ({MAX_SMOOTH_HALF_WINDOW})",
            config.half_window
        )));
    }
    if let SmoothingKernel::Gaussian { sigma_samples } = config.kernel
        && (!sigma_samples.is_finite() || sigma_samples <= 0.0)
    {
        return Err(anim_err(format!(
            "{label}: Gaussian sigma_samples={sigma_samples} must be finite and > 0.0"
        )));
    }
    Ok(())
}

fn build_kernel_weights(config: WindowSmoothConfig) -> (Vec<f64>, f64) {
    let half = config.half_window as isize;
    let mut weights = Vec::with_capacity(config.half_window * 2 + 1);
    let mut sum = 0.0_f64;
    for d in -half..=half {
        let w = match config.kernel {
            SmoothingKernel::Box => 1.0_f64,
            SmoothingKernel::Triangular => {
                1.0_f64 - (d.unsigned_abs() as f64) / ((config.half_window + 1) as f64)
            }
            SmoothingKernel::Gaussian { sigma_samples } => {
                let r = (d as f32) / sigma_samples;
                f64::from(dmath::exp(-0.5 * r * r))
            }
        };
        weights.push(w);
        sum += w;
    }
    (weights, sum)
}

#[inline]
fn resolve_window_index(idx: isize, len: usize, mode: WindowEdgeMode) -> usize {
    if len <= 1 {
        return 0;
    }
    match mode {
        WindowEdgeMode::Clamp => {
            if idx <= 0 {
                0
            } else if (idx as usize) >= len {
                len - 1
            } else {
                idx as usize
            }
        }
        WindowEdgeMode::Reflect => {
            let period = (2 * (len - 1)) as isize;
            let r = idx.rem_euclid(period) as usize;
            if r < len { r } else { (period as usize) - r }
        }
    }
}

/// Stateless symmetric windowed FIR smoothing over a sequence of 3D vectors.
///
/// Validates all samples up front (`E-ANIM` on non-finite entries), accumulates in
/// fixed-order `f64`, and canonicalizes `-0.0` lanes.
pub fn smooth_vec3_window(
    samples: &[Vec3],
    config: WindowSmoothConfig,
) -> Result<Vec<Vec3>, Error> {
    validate_smooth_config("smooth_vec3_window", config)?;
    for (idx, &v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(anim_err(format!(
                "smooth_vec3_window: samples[{idx}]={v:?} must be finite"
            )));
        }
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if config.half_window == 0 {
        return Ok(samples.iter().map(|&v| canon_vec3(v)).collect());
    }

    let (weights, w_sum) = build_kernel_weights(config);
    let half = config.half_window as isize;
    let n = samples.len();
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sz = 0.0_f64;
        for (k, &w) in weights.iter().enumerate() {
            let offset = (k as isize) - half;
            let j = resolve_window_index((i as isize) + offset, n, config.edge_mode);
            let s = samples[j];
            sx += w * f64::from(s.x);
            sy += w * f64::from(s.y);
            sz += w * f64::from(s.z);
        }
        let inv = 1.0 / w_sum;
        let v = Vec3::new((sx * inv) as f32, (sy * inv) as f32, (sz * inv) as f32);
        if !v.is_finite() {
            return Err(anim_err(format!(
                "smooth_vec3_window: filtered sample[{i}] overflowed finite f32 range"
            )));
        }
        out.push(canon_vec3(v));
    }

    Ok(out)
}

/// Stateless symmetric windowed FIR smoothing over a sequence of unit quaternions.
///
/// Enforces shortest-arc hemisphere continuity ([`enforce_hemisphere_continuity`]) before
/// and after filtering, aligns every neighbor to the center sample's hemisphere in `f64`,
/// and produces bit-identical output regardless of input double-cover (`q` vs `-q`) sign flips.
pub fn smooth_quat_window(
    samples: &[Quat],
    config: WindowSmoothConfig,
) -> Result<Vec<Quat>, Error> {
    validate_smooth_config("smooth_quat_window", config)?;
    if samples.is_empty() {
        return Ok(Vec::new());
    }

    let mut aligned = samples.to_vec();
    enforce_hemisphere_continuity(&mut aligned)?;

    if config.half_window == 0 {
        return Ok(aligned);
    }

    let (weights, _) = build_kernel_weights(config);
    let half = config.half_window as isize;
    let n = aligned.len();
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let q_ref = aligned[i];
        let rx = f64::from(q_ref.x);
        let ry = f64::from(q_ref.y);
        let rz = f64::from(q_ref.z);
        let rw = f64::from(q_ref.w);

        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sz = 0.0_f64;
        let mut sw = 0.0_f64;

        for (k, &w) in weights.iter().enumerate() {
            let offset = (k as isize) - half;
            let j = resolve_window_index((i as isize) + offset, n, config.edge_mode);
            let mut q = aligned[j];
            let dot = (rx * f64::from(q.x) + ry * f64::from(q.y))
                + (rz * f64::from(q.z) + rw * f64::from(q.w));
            if dot < 0.0 {
                q = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
            } else if dot == 0.0 {
                q = canon_quat(q);
            }
            sx += w * f64::from(q.x);
            sy += w * f64::from(q.y);
            sz += w * f64::from(q.z);
            sw += w * f64::from(q.w);
        }

        let norm = ((sx * sx + sy * sy) + (sz * sz + sw * sw)).sqrt();
        let q_out = if norm > 1e-12 && norm.is_finite() {
            let inv = 1.0 / norm;
            Quat::from_xyzw(
                canon_f32((sx * inv) as f32),
                canon_f32((sy * inv) as f32),
                canon_f32((sz * inv) as f32),
                canon_f32((sw * inv) as f32),
            )
        } else {
            q_ref
        };
        out.push(q_out);
    }

    enforce_hemisphere_continuity(&mut out)?;
    Ok(out)
}
