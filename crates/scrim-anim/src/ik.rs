//! Clean-room deterministic analytical 2-bone IK, clamped yaw/pitch look-at,
//! and fixed-substep secondary-motion spring-bone solvers.

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{DVec3, Quat, Vec3};
use scrim_math::spatial::{
    dot4, normalize4, quat_from_axis_angle, quat_from_rotation_arc, quat_mul, quat_rotate_vec3,
    slerp,
};

use crate::anim_err;
use crate::metrics::MAX_POSE_COORD;
use crate::skeleton::{
    LocalPose, ModelPose, Skeleton, quat_conjugate, try_normalize_vec3, vec3_cross, vec3_dot,
    vec3_len,
};
use crate::types::{AnimSpringBone, MAX_ANIM_COORD, canon_vec3, vec3_in_range};

mod socket;
pub use socket::{
    EndSwingLimit, SocketIkResult, SocketIkTarget, SocketSwingIkResult, TwoSocketIkResult,
    WristTwistLimit, solve_two_bone_paired_socket_ik, solve_two_bone_socket_ik,
    solve_two_bone_socket_pivot_ik, solve_two_bone_socket_swing_ik,
};

/// Exact post-solve metrics returned by [`solve_two_bone_ik`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IkSolveResult {
    /// Post-solve Euclidean distance (`m`) from the end-effector bone to `target_model`.
    pub target_error: f32,
    /// Post-solve total bone-length conservation deviation (`|L_a' - L_a| + |L_b' - L_b|`, `m`).
    pub stretch_error: f32,
}

// Standalone callers supply both buffers. Checking just the bone index
// against the rig does not make it safe to index either pose.
fn check_poses(
    solver: &str,
    skeleton: &Skeleton,
    local: &LocalPose,
    model: &ModelPose,
) -> Result<(), Error> {
    let n = skeleton.bone_count();
    if local.bones.len() != n || model.bones.len() != n {
        return Err(anim_err(format!(
            "{solver}: expected {n} bones in each pose for skeleton `{}`, got local={}, model={}. \
             Start with Skeleton::bind_local_pose and call Skeleton::eval_model_pose before solving.",
            skeleton.name(),
            local.bones.len(),
            model.bones.len()
        )));
    }
    Ok(())
}

/// Solves clean-room analytical 2-bone IK on `root -> mid -> end_bone_idx` using the exact
/// law of cosines in the bend plane spanned by `target_model - p_root` and `pole_model`.
///
/// When `max_stretch == 1.0`, only local bone rotations are modified so bone lengths are
/// strictly conserved (`stretch_error ~ 0.0`). Re-evaluates `model` after updating `local`.
///
/// Both poses must match the skeleton. Evaluate `model` from `local`
/// with [`Skeleton::eval_model_pose`] before the first solve. Mismatched
/// bone counts return `E-ANIM` before any state is changed.
#[allow(clippy::too_many_arguments)]
pub fn solve_two_bone_ik(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_idx: usize,
    target_model: Vec3,
    pole_model: Vec3,
    weight: f32,
    max_stretch: f32,
) -> Result<IkSolveResult, Error> {
    solve_point(
        skeleton,
        local,
        model,
        end_bone_idx,
        target_model,
        pole_model,
        weight,
        max_stretch,
        1e-4,
    )
    .map(|(report, _)| report)
}

// Also return the unweighted, reach-clamped point. Socket refinement must
// distinguish a reach shortfall from a deliberately partial pose blend.
#[allow(clippy::too_many_arguments)]
fn solve_point(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_idx: usize,
    target_model: Vec3,
    pole_model: Vec3,
    weight: f32,
    max_stretch: f32,
    inset: f32,
) -> Result<(IkSolveResult, Vec3), Error> {
    check_poses("solve_two_bone_ik", skeleton, local, model)?;
    let bones = skeleton.bones();
    if end_bone_idx >= bones.len() {
        return Err(anim_err(format!(
            "solve_two_bone_ik: end_bone_idx={end_bone_idx} out of range (bones={})",
            bones.len()
        )));
    }
    let Some(mid_u16) = bones[end_bone_idx].parent else {
        return Err(anim_err(format!(
            "solve_two_bone_ik: end bone `{}` has no parent (requires 3-bone chain)",
            bones[end_bone_idx].name
        )));
    };
    let mid_idx = mid_u16 as usize;
    let Some(root_u16) = bones[mid_idx].parent else {
        return Err(anim_err(format!(
            "solve_two_bone_ik: mid bone `{}` has no parent (requires 3-bone chain)",
            bones[mid_idx].name
        )));
    };
    let root_idx = root_u16 as usize;

    let p_root = model.bones[root_idx].translation;
    let p_mid = model.bones[mid_idx].translation;
    let p_end = model.bones[end_bone_idx].translation;

    let len_a = vec3_len(p_mid - p_root);
    let len_b = vec3_len(p_end - p_mid);
    if len_a < 1e-4 || len_b < 1e-4 {
        return Err(anim_err(format!(
            "solve_two_bone_ik: degenerate bone chain lengths len_a={len_a}, len_b={len_b} for `{}`",
            bones[end_bone_idx].name
        )));
    }

    let w = dmath::clamp(weight, 0.0, 1.0);
    if w <= 0.0 {
        return Ok((
            IkSolveResult {
                target_error: vec3_len(p_end - target_model),
                stretch_error: 0.0,
            },
            p_end,
        ));
    }

    let to_target = target_model - p_root;
    let raw_dist = vec3_len(to_target);
    let dir = try_normalize_vec3(to_target)
        .or_else(|| try_normalize_vec3(p_end - p_root))
        .unwrap_or(Vec3::NEG_Y);

    let min_reach = (len_a - len_b).abs() + inset;
    let max_rigid = dmath::max(min_reach, (len_a + len_b) - inset);

    let (len_a_eff, len_b_eff, reach_d, stretch_factor) =
        if max_stretch > 1.0 + 1e-6 && raw_dist > max_rigid {
            let sf = dmath::clamp(raw_dist / (len_a + len_b), 1.0, max_stretch);
            let la = len_a * sf;
            let lb = len_b * sf;
            let d = dmath::clamp(
                raw_dist,
                min_reach,
                dmath::max(min_reach, (la + lb) - inset),
            );
            (la, lb, d, sf)
        } else {
            let d = dmath::clamp(raw_dist, min_reach, max_rigid);
            (len_a, len_b, d, 1.0_f32)
        };

    // Law of cosines for upper-bone angle `alpha` from `dir` toward the pole bend axis.
    let cos_alpha = dmath::clamp(
        (len_a_eff * len_a_eff + reach_d * reach_d - len_b_eff * len_b_eff)
            / (2.0 * len_a_eff * reach_d),
        -1.0,
        1.0,
    );
    let sin_alpha = dmath::max(0.0, 1.0 - cos_alpha * cos_alpha).sqrt();

    // Orthonormal pole direction perpendicular to `dir`, with deterministic fallbacks.
    let raw_pole = pole_model - p_root;
    // A distant collinear pole can leave an above-threshold f32
    // cancellation residual pointing *along* the reach. Only normalize
    // a usable bend direction. Preserve well-conditioned pose bits.
    let perpendicular = |v: Vec3| {
        // Standalone callers can supply finite poles whose squares
        // overflow f32. Scale only that tail of the range, before the
        // cross and dot products too. At 1024 the relative test below
        // still dominates try_normalize_vec3's absolute cutoff.
        if !v.is_finite() {
            return None;
        }
        let peak = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
        let v = if peak > 1e18 { v / (peak / 1024.) } else { v };
        // Roundoff at the scale of the pole cannot define a bend plane.
        // Decide this before the fast path, even for an orthogonal residual.
        let cross = vec3_cross(dir, v);
        if vec3_len(cross) <= 4.0 * f32::EPSILON * vec3_len(v) {
            return None;
        }
        let projection = v - dir * vec3_dot(v, dir);
        if let Some(unit) = try_normalize_vec3(projection)
            && vec3_dot(unit, dir).abs() <= 1e-5
        {
            return Some(unit);
        }
        // Resolving a nearly parallel vector with a second projection
        // can amplify the same residual. Use the plane normal instead.
        try_normalize_vec3(vec3_cross(cross, dir))
    };
    let pole_perp = perpendicular(raw_pole)
        .or_else(|| perpendicular(p_mid - p_root))
        .or_else(|| try_normalize_vec3(vec3_cross(dir, Vec3::Y)))
        .or_else(|| try_normalize_vec3(vec3_cross(dir, Vec3::X)))
        .unwrap_or(Vec3::Z);

    let solved_mid = p_root + (dir * cos_alpha + pole_perp * sin_alpha) * len_a_eff;
    let solved_end = p_root + dir * reach_d;

    // 1. Rotate upper bone (`root_idx`) to align `root -> mid` with `root -> solved_mid`.
    let cur_u = try_normalize_vec3(p_mid - p_root).unwrap_or(dir);
    let des_u = try_normalize_vec3(solved_mid - p_root).unwrap_or(dir);
    let dq_root = quat_from_rotation_arc(cur_u, des_u);
    let root_model_rot_des = normalize4(quat_mul(dq_root, model.bones[root_idx].rotation));
    let root_parent_rot = bones[root_idx]
        .parent
        .map_or(Quat::IDENTITY, |p| model.bones[p as usize].rotation);
    let root_local_rot_des = normalize4(quat_mul(
        quat_conjugate(root_parent_rot),
        root_model_rot_des,
    ));
    local.bones[root_idx].rotation = slerp(local.bones[root_idx].rotation, root_local_rot_des, w);

    if stretch_factor > 1.0 + 1e-6 {
        let s_blend = 1.0 + (stretch_factor - 1.0) * w;
        local.bones[mid_idx].translation *= s_blend;
        local.bones[end_bone_idx].translation *= s_blend;
    }

    // Recompute chain model transforms after updating `root_idx`.
    skeleton.eval_model_pose(local, model);

    // 2. Rotate lower bone (`mid_idx`) to align `mid -> end` with `mid -> solved_end`.
    let p_mid_after = model.bones[mid_idx].translation;
    let p_end_after = model.bones[end_bone_idx].translation;
    let cur_l = try_normalize_vec3(p_end_after - p_mid_after).unwrap_or(dir);
    let des_l = try_normalize_vec3(solved_end - p_mid_after).unwrap_or(dir);
    let dq_mid = quat_from_rotation_arc(cur_l, des_l);
    let mid_model_rot_des = normalize4(quat_mul(dq_mid, model.bones[mid_idx].rotation));
    let mid_local_rot_des = normalize4(quat_mul(
        quat_conjugate(model.bones[root_idx].rotation),
        mid_model_rot_des,
    ));
    local.bones[mid_idx].rotation = slerp(local.bones[mid_idx].rotation, mid_local_rot_des, w);

    // Final forward kinematics refresh across full skeleton so descendants stay exact.
    skeleton.eval_model_pose(local, model);

    let f_root = model.bones[root_idx].translation;
    let f_mid = model.bones[mid_idx].translation;
    let f_end = model.bones[end_bone_idx].translation;
    let target_error = vec3_len(f_end - target_model);
    let stretch_error =
        (vec3_len(f_mid - f_root) - len_a).abs() + (vec3_len(f_end - f_mid) - len_b).abs();

    Ok((
        IkSolveResult {
            target_error,
            stretch_error,
        },
        solved_end,
    ))
}

/// Applies a clean-room clamped yaw/pitch look-at constraint to `bone_idx`, rotating the bone
/// relative to its animated orientation within `[-max_yaw_deg, max_yaw_deg]` and
/// `[-max_pitch_deg, max_pitch_deg]`, then refreshes `model`.
///
/// Both poses must match the skeleton. Evaluate `model` from `local`
/// with [`Skeleton::eval_model_pose`] before the first solve. Mismatched
/// bone counts return `E-ANIM` before any state is changed.
#[allow(clippy::too_many_arguments)]
pub fn solve_look_at(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    bone_idx: usize,
    target_model: Vec3,
    forward_axis: Vec3,
    up_axis: Vec3,
    max_yaw_deg: f32,
    max_pitch_deg: f32,
    weight: f32,
) -> Result<(), Error> {
    check_poses("solve_look_at", skeleton, local, model)?;
    let bones = skeleton.bones();
    if bone_idx >= bones.len() {
        return Err(anim_err(format!(
            "solve_look_at: bone_idx={bone_idx} out of range (bones={})",
            bones.len()
        )));
    }
    let w = dmath::clamp(weight, 0.0, 1.0);
    if w <= 0.0 {
        return Ok(());
    }

    let fwd = try_normalize_vec3(forward_axis)
        .ok_or_else(|| anim_err("solve_look_at: forward_axis must be non-zero"))?;
    let right = try_normalize_vec3(vec3_cross(up_axis, fwd))
        .ok_or_else(|| anim_err("solve_look_at: up_axis and forward_axis must not be collinear"))?;
    let up = try_normalize_vec3(vec3_cross(fwd, right))
        .ok_or_else(|| anim_err("solve_look_at: degenerate orthonormal basis"))?;

    let bone_model = model.bones[bone_idx];
    let to_target_model = target_model - bone_model.translation;
    let Some(dir_model) = try_normalize_vec3(to_target_model) else {
        return Ok(());
    };

    // Express target direction in the bone's current animated local frame.
    let dir_local = quat_rotate_vec3(quat_conjugate(bone_model.rotation), dir_model);
    let f_comp = vec3_dot(dir_local, fwd);
    let r_comp = vec3_dot(dir_local, right);
    let u_comp = vec3_dot(dir_local, up);

    let deg_to_rad = std::f32::consts::PI / 180.0;
    let max_yaw = max_yaw_deg * deg_to_rad;
    let max_pitch = max_pitch_deg * deg_to_rad;

    let yaw = dmath::clamp(dmath::atan2(r_comp, f_comp), -max_yaw, max_yaw);
    let horiz = (f_comp * f_comp + r_comp * r_comp).sqrt();
    let pitch = dmath::clamp(dmath::atan2(u_comp, horiz), -max_pitch, max_pitch);

    // Local delta rotation: yaw about `up`, then pitch up about `right` (`-pitch` lifts `+fwd` toward `+up`).
    let q_yaw = quat_from_axis_angle(up, yaw);
    let q_pitch = quat_from_axis_angle(right, -pitch);
    let delta_local = normalize4(quat_mul(q_yaw, q_pitch));
    let blended_delta = slerp(Quat::IDENTITY, delta_local, w);

    // Apply local delta on the right of `local.rotation` (`R_new = R_cur * delta_local`).
    local.bones[bone_idx].rotation =
        normalize4(quat_mul(local.bones[bone_idx].rotation, blended_delta));
    skeleton.eval_model_pose(local, model);
    Ok(())
}

/// Steps a deterministic fixed-substep secondary-motion spring bone and applies its
/// cone-clamped swing rotation to `bone_idx`, refreshing `model`.
///
/// The rod-length velocity projection accounts for moving-pivot velocity
/// `v_pivot = clamp((origin_w - spring.prev_origin) / dt, 500.0)` so the inextensible constraint
/// enforces `(tip_vel - v_pivot) · dir == 0` (up to the `500 m/s` velocity saturation cap),
/// preserving axial and transverse world-space velocity when translating and stopping cleanly on
/// sudden halt. Integration operates in pivot-relative `f64` coordinates (`spring.tip_rel`) so rod
/// length, cone limits, and stationary velocity remain accurate even at large world coordinates
/// (`|origin_w| <= MAX_POSE_COORD - tip_len`). `tip_offset` is interpreted in unscaled bone-local
/// meters, and `substeps` is clamped to `1..=8`.
///
/// When `dt == 0.0`, an uninitialized spring is left untouched (`initialized` remains `false`); an
/// already-initialized spring preserves `tip_pos`, `tip_vel`, `tip_rel`, and `prev_origin` intact
/// while re-applying its cone-clamped orientation to `local` and `model`. Reset `spring.initialized
/// = false` across teleports or disable/re-enable gaps to avoid single-tick pivot-velocity spikes.
///
/// Both poses must match the skeleton. Evaluate `model` from `local` with
/// [`Skeleton::eval_model_pose`] before the first solve. Mismatched bone counts, non-finite or
/// degenerate quaternions (including `bone_idx`'s parent rotation), out-of-range coordinates, or
/// invalid scalar parameters return `E-ANIM` before any state is changed.
#[allow(clippy::too_many_arguments)]
pub fn step_spring_bone(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    bone_idx: usize,
    body_pos: Vec3,
    body_rot: Quat,
    spring: &mut AnimSpringBone,
    dt: f32,
    substeps: u32,
) -> Result<(), Error> {
    check_poses("step_spring_bone", skeleton, local, model)?;
    let bones = skeleton.bones();
    if bone_idx >= bones.len() {
        return Err(anim_err(format!(
            "step_spring_bone: bone_idx={bone_idx} out of range (bones={})",
            bones.len()
        )));
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err(anim_err(format!(
            "step_spring_bone: dt={dt} must be finite and >= 0"
        )));
    }
    if !spring.stiffness.is_finite() || spring.stiffness < 0.0 {
        return Err(anim_err(format!(
            "step_spring_bone: stiffness={} must be finite and >= 0",
            spring.stiffness
        )));
    }
    if !spring.damping.is_finite() || spring.damping < 0.0 {
        return Err(anim_err(format!(
            "step_spring_bone: damping={} must be finite and >= 0",
            spring.damping
        )));
    }
    if !spring.max_angle_deg.is_finite() || !(0.0..=180.0).contains(&spring.max_angle_deg) {
        return Err(anim_err(format!(
            "step_spring_bone: max_angle_deg={} must be finite in [0, 180]",
            spring.max_angle_deg
        )));
    }
    if !vec3_is_finite(spring.gravity)
        || !vec3_is_finite(spring.tip_offset)
        || !vec3_is_finite(body_pos)
    {
        return Err(anim_err(
            "step_spring_bone: gravity, tip_offset, and body_pos must be finite",
        ));
    }
    let Some(body_rot_n) = validate_unit_quat(body_rot) else {
        return Err(anim_err(
            "step_spring_bone: body_rot must be a finite non-zero quaternion",
        ));
    };

    let tip_len_d = dvec3_len(spring.tip_offset.as_dvec3());
    let max_pose_d = f64::from(MAX_POSE_COORD);
    if !tip_len_d.is_finite() || (tip_len_d as f32) < 1e-4 || tip_len_d > max_pose_d {
        return Err(anim_err(
            "step_spring_bone: tip_offset must be finite with length in [1e-4, MAX_POSE_COORD]",
        ));
    }

    let bone_model = model.bones[bone_idx];
    if !vec3_is_finite(bone_model.translation) {
        return Err(anim_err(
            "step_spring_bone: model bone translation must be finite",
        ));
    }
    let Some(bone_rot_n) = validate_unit_quat(bone_model.rotation) else {
        return Err(anim_err(
            "step_spring_bone: model bone rotation must be a finite non-zero quaternion",
        ));
    };
    let parent_rot_model = match bones[bone_idx].parent {
        Some(p) => {
            let Some(pq_n) = validate_unit_quat(model.bones[p as usize].rotation) else {
                return Err(anim_err(
                    "step_spring_bone: parent model bone rotation must be a finite non-zero quaternion",
                ));
            };
            pq_n
        }
        None => Quat::IDENTITY,
    };
    if spring.initialized
        && (!vec3_in_range(spring.tip_pos, -MAX_POSE_COORD, MAX_POSE_COORD)
            || !vec3_in_range(spring.prev_origin, -MAX_POSE_COORD, MAX_POSE_COORD)
            || !vec3_is_finite(spring.tip_vel)
            || !vec3_is_finite(spring.tip_rel))
    {
        return Err(anim_err(
            "step_spring_bone: initialized tip_pos/prev_origin must be within MAX_POSE_COORD and tip_vel/tip_rel must be finite",
        ));
    }

    let origin_w = body_pos + quat_rotate_vec3(body_rot_n, bone_model.translation);
    let anim_rot_w = normalize4(quat_mul(body_rot_n, bone_rot_n));
    let rest_offset_w = quat_rotate_vec3(anim_rot_w, spring.tip_offset);
    let rest_tip_w = origin_w + rest_offset_w;
    let max_origin_coord_d = max_pose_d - tip_len_d;
    let origin_in_bounds = vec3_is_finite(origin_w)
        && f64::from(origin_w.x).abs() <= max_origin_coord_d
        && f64::from(origin_w.y).abs() <= max_origin_coord_d
        && f64::from(origin_w.z).abs() <= max_origin_coord_d;
    if !origin_in_bounds || !vec3_in_range(rest_tip_w, -MAX_POSE_COORD, MAX_POSE_COORD) {
        return Err(anim_err(
            "step_spring_bone: world-space bone origin or rest tip exceeds MAX_POSE_COORD bounds",
        ));
    }
    let rest_dir_w = try_normalize_vec3(rest_offset_w).unwrap_or(Vec3::NEG_Y);
    let rest_offset_d = rest_offset_w.as_dvec3();
    let rest_dir_d = try_normalize_dvec3(rest_offset_d).unwrap_or(rest_dir_w.as_dvec3());

    if !spring.initialized {
        if dt == 0.0 {
            return Ok(());
        }
        spring.tip_rel = canon_vec3(rest_offset_w);
        spring.tip_pos = canon_vec3(rest_tip_w);
        spring.tip_vel = Vec3::ZERO;
        spring.prev_origin = canon_vec3(origin_w);
        spring.initialized = true;
        return Ok(());
    }

    let max_angle = spring.max_angle_deg * (std::f32::consts::PI / 180.0);
    let cos_max_d = f64::from(dmath::cos(max_angle));
    let sin_max_d = f64::from(dmath::sin(max_angle));

    let origin_d = origin_w.as_dvec3();
    let prev_origin_d = spring.prev_origin.as_dvec3();
    let mut rel_d = if dvec3_len(spring.tip_rel.as_dvec3()) > 1e-12 {
        spring.tip_rel.as_dvec3()
    } else {
        spring.tip_pos.as_dvec3() - prev_origin_d
    };

    if dt > 0.0 {
        let n_sub = substeps.clamp(1, 8);
        let dt_d = f64::from(dt);
        let sub_dt_d = dt_d / f64::from(n_sub);

        let disp_d = origin_d - prev_origin_d;
        let disp_len = dvec3_len(disp_d);
        let v_pivot_d = if disp_len > 0.0 {
            if disp_len > 500.0 * dt_d {
                (disp_d / disp_len) * 500.0
            } else {
                disp_d / dt_d
            }
        } else {
            DVec3::ZERO
        };

        let step_disp_d = disp_d / f64::from(n_sub);
        let stiffness_d = f64::from(spring.stiffness);
        let damping_d = f64::from(spring.damping);
        let gravity_d = spring.gravity.as_dvec3();

        let mut vel_d = spring.tip_vel.as_dvec3();

        for _ in 0..n_sub {
            // Advance pivot by `step_disp_d`: relative to the new substep pivot, the prior tip
            // offset is `rel_before = rel_d - step_disp_d`, preserving full sub-micron precision
            // without subtracting large world origins.
            let rel_before = rel_d - step_disp_d;

            // Unconditionally A-stable backward-Euler spring-damper (`denom >= 1.0` for all
            // `stiffness, damping, sub_dt >= 0`), preventing oscillation or blow-up at low tick rates.
            let force_d = (rest_offset_d - rel_before) * stiffness_d + gravity_d;
            let denom_d = 1.0 + damping_d * sub_dt_d + stiffness_d * sub_dt_d * sub_dt_d;
            vel_d = clamp_dvec3_len((vel_d + force_d * sub_dt_d) / denom_d, 500.0);
            rel_d = rel_before + vel_d * sub_dt_d;

            // Enforce constant bone length `tip_len_d` and cone half-angle `max_angle` around `rest_dir_d`.
            let raw_dir_d = try_normalize_dvec3(rel_d).unwrap_or(rest_dir_d);
            let (dir_d, cone_out_d, lock_cone_tangent) =
                clamp_dir_to_cone(raw_dir_d, rest_dir_d, max_angle, cos_max_d, sin_max_d);
            rel_d = dir_d * tip_len_d;

            // Project tip velocity relative to the moving pivot onto the tangent plane of the
            // inextensible rod constraint sphere (`(tip_vel - v_pivot) · dir == 0`), and cancel
            // outward relative velocity into an active cone boundary.
            let mut rel_vel_d = vel_d - v_pivot_d;
            if lock_cone_tangent {
                rel_vel_d = DVec3::ZERO;
            } else {
                let radial = dvec3_dot(rel_vel_d, dir_d);
                rel_vel_d -= dir_d * radial;
                if let Some(out_n) = cone_out_d {
                    let outward = dvec3_dot(rel_vel_d, out_n);
                    if outward > 0.0 {
                        rel_vel_d -= out_n * outward;
                    }
                }
            }
            vel_d = clamp_dvec3_len(v_pivot_d + rel_vel_d, 500.0);
        }

        spring.tip_rel = canon_vec3(rel_d.as_vec3());
        spring.tip_pos = clamp_vec3(
            canon_vec3((origin_d + rel_d).as_vec3()),
            -MAX_POSE_COORD,
            MAX_POSE_COORD,
        );
        spring.tip_vel = clamp_vec3(canon_vec3(vel_d.as_vec3()), -500.0, 500.0);
        spring.prev_origin = canon_vec3(origin_w);
    }

    // Clamp final pose direction to the cone even on `dt == 0.0` (e.g. if `body_rot` changed while paused).
    let raw_cur_dir_d = try_normalize_dvec3(rel_d).unwrap_or(rest_dir_d);
    let (cur_dir_d, _, _) =
        clamp_dir_to_cone(raw_cur_dir_d, rest_dir_d, max_angle, cos_max_d, sin_max_d);
    let cur_dir_w = try_normalize_vec3(cur_dir_d.as_vec3()).unwrap_or(rest_dir_w);

    let dq_world = quat_from_rotation_arc(rest_dir_w, cur_dir_w);
    let target_rot_w = normalize4(quat_mul(dq_world, anim_rot_w));
    let target_rot_model = normalize4(quat_mul(quat_conjugate(body_rot_n), target_rot_w));
    local.bones[bone_idx].rotation =
        normalize4(quat_mul(quat_conjugate(parent_rot_model), target_rot_model));

    skeleton.eval_model_pose(local, model);
    Ok(())
}

#[inline]
fn clamp_dir_to_cone(
    dir_d: DVec3,
    rest_dir_d: DVec3,
    max_angle: f32,
    cos_max_d: f64,
    sin_max_d: f64,
) -> (DVec3, Option<DVec3>, bool) {
    if max_angle <= 1e-6 {
        return (rest_dir_d, None, true);
    }
    let d = dmath::clamp_f64(dvec3_dot(dir_d, rest_dir_d), -1.0, 1.0);
    if d < cos_max_d {
        let perp = dir_d - rest_dir_d * d;
        if let Some(p_unit) = try_normalize_dvec3(perp) {
            let clamped = try_normalize_dvec3(rest_dir_d * cos_max_d + p_unit * sin_max_d)
                .unwrap_or(rest_dir_d);
            let cone_out = try_normalize_dvec3(p_unit * cos_max_d - rest_dir_d * sin_max_d);
            (clamped, cone_out, false)
        } else {
            (rest_dir_d, None, false)
        }
    } else {
        (dir_d, None, false)
    }
}

#[inline]
fn validate_unit_quat(q: Quat) -> Option<Quat> {
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return None;
    }
    let len_sq = dot4(q, q);
    if !len_sq.is_finite() || len_sq < 1e-6 {
        return None;
    }
    let unit = if (len_sq - 1.0).abs() <= 2e-6 {
        q
    } else {
        normalize4(q)
    };
    (unit.x.is_finite()
        && unit.y.is_finite()
        && unit.z.is_finite()
        && unit.w.is_finite()
        && dot4(unit, unit) >= 0.5)
        .then_some(unit)
}

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn dvec3_dot(a: DVec3, b: DVec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[inline]
fn dvec3_len(v: DVec3) -> f64 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

#[inline]
fn try_normalize_dvec3(v: DVec3) -> Option<DVec3> {
    let l = dvec3_len(v);
    if !l.is_finite() || l <= 1e-12 {
        None
    } else {
        Some(v / l)
    }
}

#[inline]
fn clamp_dvec3_len(v: DVec3, max_len: f64) -> DVec3 {
    let l = dvec3_len(v);
    if !l.is_finite() || l <= 0.0 {
        return DVec3::ZERO;
    }
    if l > max_len { v * (max_len / l) } else { v }
}

#[inline]
fn clamp_vec3(v: Vec3, lo: f32, hi: f32) -> Vec3 {
    Vec3::new(
        dmath::clamp(v.x, lo, hi),
        dmath::clamp(v.y, lo, hi),
        dmath::clamp(v.z, lo, hi),
    )
}
