//! A rigid attachment is a point and a frame offset from an existing bone.
//! Retain the underlying chain, even when the socket lies beyond the wrist.
use super::*;
use crate::{
    MAX_POSE_COORD, MAX_POSE_SCALE, MIN_POSE_SCALE, Trs,
    types::{canon_f32, canon_quat, vec3_in_range},
};
use core::f32::consts::PI;
use scrim_math::spatial::{is_normalized4, wrap};

/// Limit the signed axial component of the end bone's rotation relative
/// to the mid bone. Swing stays free. The interval wraps through ±π.
/// As in the offline angle checks, an axial pair of length at most
/// 1e-6 has no reliable twist. A singular swing keeps its rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WristTwistLimit {
    /// Nonzero twist axis in the end bone's neutral local coordinates.
    pub axis_local: Vec3,
    /// Permitted deviation from the preferred twist, in [0, π].
    pub max_angle_rad: f32,
    /// Centre of the permitted interval, in [-π, π].
    pub preferred_angle_rad: f32,
}

/// All targets are in model space except the rigid end-bone attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocketIkTarget {
    /// Rigid transform from the end bone to the contact.
    pub socket_local: Trs,
    /// Desired rigid contact, e.g. a handle on a model-space prop.
    pub target_model: Trs,
    /// Bend preference point, as in [`solve_two_bone_ik`].
    pub pole_model: Vec3,
    /// Weight for the two supporting joints, including stretch, in [0, 1].
    pub pos_weight: f32,
    /// Blend of the model-space end orientation toward the goal, in [0, 1].
    pub rot_weight: f32,
    /// Maximum length ratio relative to the input pose, in [1, 1.5].
    pub max_stretch: f32,
    /// Optional hard limit applied after weighting.
    pub twist_limit: Option<WristTwistLimit>,
}

/// Final measurements against the original unweighted target. Position
/// and stretch errors are in metres. Angular error is in [0, π].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocketIkResult {
    /// Rigid attachment. Bone scale affects the offset, never the attached
    /// prop's scale. A second arm can target a grip
    /// relative to this transform via [`Trs::compose`].
    pub reachable_socket: Trs,
    pub position_error: f32,
    pub angle_error_rad: f32,
    pub stretch_error: f32,
    /// The full compensated wrist lies outside the arm's range or the
    /// twist-constrained link cannot span the requested contact.
    pub reach_limited: bool,
    /// The attempted end rotation exceeded the authored twist interval.
    pub twist_limited: bool,
}

fn rigid(t: Trs, name: &str) -> Result<Trs, Error> {
    if !vec3_in_range(t.translation, -MAX_ANIM_COORD, MAX_ANIM_COORD)
        || !is_normalized4(t.rotation)
        || !vec3_in_range(t.scale - Vec3::ONE, -1e-4, 1e-4)
    {
        return Err(anim_err(format!(
            "{name} requires bounded finite translation, unit rotation and unit scale"
        )));
    }
    Ok(Trs::from_tr(
        t.translation,
        canon_quat(normalize4(t.rotation)),
    ))
}

impl SocketIkTarget {
    fn validated(mut self) -> Result<Self, Error> {
        self.socket_local = rigid(self.socket_local, "socket_local")?;
        self.target_model = rigid(self.target_model, "target_model")?;
        if !vec3_in_range(self.pole_model, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
            return Err(anim_err(
                "pole_model must be finite and within the animation coordinate bounds",
            ));
        }
        for (name, w) in [
            ("pos_weight", self.pos_weight),
            ("rot_weight", self.rot_weight),
        ] {
            if !(0.0..=1.).contains(&w) {
                return Err(anim_err(format!("{name} must be finite and in [0, 1]")));
            }
        }
        if !(1.0..=1.5).contains(&self.max_stretch) {
            return Err(anim_err("max_stretch must be in [1, 1.5]"));
        }
        if let Some(l) = &mut self.twist_limit {
            let v = l.axis_local;
            let peak = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
            if !v.is_finite() || peak == 0. {
                return Err(anim_err("axis_local must be a finite nonzero direction"));
            }
            // Componentwise division also supports subnormal direction
            // vectors whose reciprocal would overflow before multiplication.
            l.axis_local = try_normalize_vec3(Vec3::new(v.x / peak, v.y / peak, v.z / peak))
                .ok_or_else(|| anim_err("axis_local must be a finite nonzero direction"))?;
            if !(0.0..=PI).contains(&l.max_angle_rad)
                || !(-PI..=PI).contains(&l.preferred_angle_rad)
            {
                return Err(anim_err(
                    "twist limit needs max_angle_rad in [0, pi] and preferred_angle_rad in [-pi, pi]",
                ));
            }
        }
        Ok(self)
    }
}

fn check_transform(t: Trs) -> Result<(), Error> {
    if !is_normalized4(t.rotation) {
        return Err(anim_err("expected a unit rotation"));
    }
    t.validated_with_bounds(MAX_POSE_COORD, MIN_POSE_SCALE, MAX_POSE_SCALE, "pose")?;
    Ok(())
}

// Limit the axial pair directly. Multiplying the entire quaternion by
// an axial correction instead rotates its perpendicular part, which can
// flip the hand even for a tiny weight near a 180° perpendicular swing.
fn limit_twist(relative: Quat, limit: WristTwistLimit) -> (Quat, bool) {
    let q = canon_quat(relative);
    let k = limit.axis_local;
    let v = Vec3::new(q.x, q.y, q.z);
    let axial = vec3_dot(v, k);
    let r = dmath::hypot(axial, q.w);
    if r <= 1e-6 {
        // No defined twist at an orthogonal half-turn.
        return (q, false);
    }
    let angle = 2. * dmath::atan2(axial, q.w);
    let error = wrap(angle - limit.preferred_angle_rad, -PI, PI);
    if error.abs() <= limit.max_angle_rad {
        return (q, false);
    }
    // On an oblique axis the dot may be a difference of large terms.
    // Leave enough room inside the bound for a rounded dot after storage.
    let cancellation = dmath::max(0., vec3_dot(v.abs(), k.abs()) - axial.abs());
    let margin = 4. * f32::EPSILON * cancellation / r;
    let bound = dmath::max(0., limit.max_angle_rad - margin);
    let half = 0.5 * (angle + (dmath::clamp(error, -bound, bound) - error));
    let (s, c) = dmath::sin_cos(half);
    // At a very tight bound a tiny axial pair cannot encode even
    // the centre reliably. Preserve its direction while allowing the
    // least radius implied by the same rounding budget (1e-5 rad).
    let radius = dmath::max(
        r,
        4. * f32::EPSILON * cancellation / (limit.max_angle_rad + 1e-5),
    );
    let xyz = v + k * (radius * s - axial);
    (
        canon_quat(normalize4(Quat::from_xyzw(xyz.x, xyz.y, xyz.z, radius * c))),
        true,
    )
}

fn angle_error(actual: Quat, goal: Quat) -> f32 {
    let delta = quat_mul(quat_conjugate(actual), goal);
    let v = Vec3::new(delta.x, delta.y, delta.z);
    2. * dmath::atan2(vec3_len(v), delta.w.abs())
}

// Only the physical segments may stretch. The palm remains rigid.
// Search the one scalar, never the IK pose. The sublevel set of
// extent is an interval (the sum of a linear and a convex function).
// If 1 is inside and max is outside, a bisection brackets the crossing
// even when the palm offset points back up the arm.
fn link_stretch(a: f32, lower: Vec3, palm: Vec3, distance: f32, max: f32) -> (f32, bool) {
    let extent = |s| a * s + vec3_len(lower * s + palm);
    if extent(1.) >= distance {
        return (1., false);
    }
    if extent(max) < distance {
        return (if extent(max) > extent(1.) { max } else { 1. }, true);
    }
    let (mut lo, mut hi) = (1., max);
    // 16 halvings bound scale error by 0.5 / 65536.
    for _ in 0..16 {
        let mid = (lo + hi) * 0.5;
        if extent(mid) < distance {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (hi, false)
}

/// Fit a rigid socket by rotating the original root → mid → end chain.
///
/// Supply a model evaluated from this local pose with [`Skeleton::eval_model_pose`].
/// Both socket transforms must have unit scale and unit quaternion rotations.
/// Position weight zero leaves the two supporting bones alone. Rotation
/// weight zero preserves the original model-space orientation subject to the
/// twist limit. Both zero return the current contact without writing either
/// pose, including when the current wrist is outside the limit.
///
/// The unconstrained solution subtracts the rotated socket offset before
/// solving. When twist binds, one further point solve treats the offset
/// and lower bone as a single rigid link. This keeps the local wrist
/// angle fixed. Incompatible reach, pole and angle requests can leave
/// contact error. The solver prioritizes contact over matching the prop
/// orientation. Use the reported socket to place the prop. A socket
/// almost coincident with the elbow (under 0.1 mm) has no usable second
/// link, so it keeps the point solution and reports the residual.
/// Invalid inputs return `E-ANIM` without pose writes.
pub fn solve_two_bone_socket_ik(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_idx: usize,
    target: &SocketIkTarget,
) -> Result<SocketIkResult, Error> {
    check_poses("solve_two_bone_socket_ik", skeleton, local, model)?;
    let end = end_bone_idx;
    let parent = |i: usize| {
        skeleton
            .bones()
            .get(i)
            .and_then(|b| b.parent)
            .map(usize::from)
            .ok_or_else(|| anim_err(format!("bone {i} needs a parent in a three-bone chain")))
    };
    let mid = parent(end)?;
    let root = parent(mid)?;
    let t = target.validated()?;
    for (kind, pose) in [("local", &local.bones), ("model", &model.bones)] {
        for (i, &bone) in pose.iter().enumerate() {
            check_transform(bone)
                .map_err(|e| anim_err(format!("{kind} bone {i}: {}", e.message)))?;
        }
    }
    let p = model.bones[root].translation;
    let wrist = model.bones[end];
    let a = vec3_len(model.bones[mid].translation - p);
    let b = vec3_len(wrist.translation - model.bones[mid].translation);
    if a < 1e-4 || b < 1e-4 {
        return Err(anim_err("degenerate socket IK chain lengths"));
    }
    let goal = t.target_model;
    let offset = wrist.scale * t.socket_local.translation;
    let wanted = canon_quat(normalize4(quat_mul(
        goal.rotation,
        quat_conjugate(t.socket_local.rotation),
    )));
    let rot = slerp(canon_quat(wrist.rotation), wanted, t.rot_weight);
    let report = |pose: &ModelPose, stretch: f32, limited: bool| {
        let achieved = pose.bones[end];
        let mut socket = Trs::compose(achieved, t.socket_local).canonicalized();
        socket.scale = Vec3::ONE;
        let distance = vec3_len(goal.translation - quat_rotate_vec3(achieved.rotation, offset) - p);
        let lo = (a - b).abs() + 1e-4;
        let hi = dmath::max(lo, (a + b) * t.max_stretch - 1e-4);
        SocketIkResult {
            reachable_socket: socket,
            position_error: canon_f32(vec3_len(goal.translation - socket.translation)),
            angle_error_rad: canon_f32(angle_error(socket.rotation, goal.rotation)),
            stretch_error: canon_f32(stretch),
            reach_limited: distance < lo || distance > hi,
            twist_limited: limited,
        }
    };
    if t.pos_weight == 0. && t.rot_weight == 0. {
        let limited = t
            .twist_limit
            .is_some_and(|l| limit_twist(local.bones[end].rotation, l).1);
        return Ok(report(model, 0., limited));
    }
    // Solve on scratch so no error path can write a partial result.
    let mut trial = local.clone();
    let mut fk = model.clone();
    let origin = goal.translation - quat_rotate_vec3(rot, offset);
    solve_two_bone_ik(
        skeleton,
        &mut trial,
        &mut fk,
        end,
        origin,
        t.pole_model,
        t.pos_weight,
        t.max_stretch,
    )?;
    let relative = canon_quat(normalize4(quat_mul(
        quat_conjugate(fk.bones[mid].rotation),
        rot,
    )));
    let (rotation, limited) = t
        .twist_limit
        .map_or((relative, false), |l| limit_twist(relative, l));
    trial.bones[end].rotation = rotation;

    let mut link_limited = false;
    if limited && t.pos_weight > 0. && offset != Vec3::ZERO {
        // Hold the bounded end rotation in mid space. The vector from
        // elbow to contact now has a fixed shape. Temporarily aim that
        // link directly rather than iterating a guess for wrist rotation.
        let scale = fk.bones[mid].scale;
        let palm = quat_rotate_vec3(rotation, offset);
        let lower = scale * local.bones[end].translation;
        let distance = vec3_len(goal.translation - p);
        let (needed, short) = link_stretch(a, lower, palm, distance, t.max_stretch);
        link_limited = short;
        // Keep the larger of the two requirements. Apply position
        // weight once from the input lengths, including on release.
        let mut physical = trial.bones[end].translation;
        if needed > 1. {
            let weighted = 1. + (needed - 1.) * t.pos_weight;
            if b * weighted > vec3_len(scale * physical) {
                trial.bones[mid].translation = local.bones[mid].translation * weighted;
                physical = local.bones[end].translation * weighted;
            }
        }
        let link = scale * physical + palm;
        let link_len = vec3_len(link);
        if t.pos_weight == 1. {
            let upper = vec3_len(fk.bones[root].scale * trial.bones[mid].translation);
            link_limited |= distance < (upper - link_len).abs() + 1e-4;
        }
        if link_len >= 1e-4 {
            // Carry forward the actual elbow as the bend preference.
            // Reapplying the original pole to a different reach line
            // would pop the elbow at the first frame of clamping.
            let pole = fk.bones[mid].translation;
            let tip = fk.bones[end].translation + quat_rotate_vec3(fk.bones[mid].rotation, palm);
            let desired = fk.bones[end].translation + quat_rotate_vec3(rot, offset);
            trial.bones[end].translation = link / scale;
            skeleton.eval_model_pose(&trial, &mut fk);

            // Only compensate the part of the offset moved by the
            // clamp. Do not apply the full positional target twice.
            let corrected = tip + (desired - tip) * t.pos_weight;
            solve_two_bone_ik(skeleton, &mut trial, &mut fk, end, corrected, pole, 1., 1.)?;
            trial.bones[end].translation = physical;
        }
    }
    for h in [root, mid, end] {
        check_transform(trial.bones[h])?;
    }
    skeleton.eval_model_pose(&trial, &mut fk);
    for &bone in &fk.bones {
        check_transform(bone)?;
    }
    let elbow = fk.bones[mid].translation;
    let stretch =
        (vec3_len(elbow - p) - a).abs() + (vec3_len(fk.bones[end].translation - elbow) - b).abs();
    let mut result = report(&fk, stretch, limited);
    result.reach_limited |= link_limited;
    for h in [root, mid, end] {
        local.bones[h] = trial.bones[h];
    }
    model.bones.copy_from_slice(&fk.bones);
    Ok(result)
}
