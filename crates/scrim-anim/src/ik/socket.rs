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
    /// The target wrist at the achieved orientation lies outside the arm's
    /// range, or the locked link cannot span the requested contact.
    /// At partial weight this checks outer reach against the full stretch
    /// budget and inner reach against the current, weighted lengths.
    /// A residual from deliberately blending only partway is not a limit.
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
                return Err(anim_err(format!("{name}={w} must be finite and in [0, 1]")));
            }
        }
        if !(1.0..=1.5).contains(&self.max_stretch) {
            return Err(anim_err(format!(
                "max_stretch={} must be in [1, 1.5]",
                self.max_stretch
            )));
        }
        if let Some(l) = &mut self.twist_limit {
            let v = l.axis_local;
            let peak = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
            if !v.is_finite() || peak == 0. {
                return Err(anim_err(format!(
                    "axis_local={v:?} must be a finite nonzero direction"
                )));
            }
            // Componentwise division also supports subnormal direction
            // vectors whose reciprocal would overflow before multiplication.
            l.axis_local = try_normalize_vec3(Vec3::new(v.x / peak, v.y / peak, v.z / peak))
                .ok_or_else(|| anim_err("axis_local must be a finite nonzero direction"))?;
            if !(0.0..=PI).contains(&l.max_angle_rad)
                || !(-PI..=PI).contains(&l.preferred_angle_rad)
            {
                return Err(anim_err(format!(
                    "twist limit needs max_angle_rad={} in [0, pi] and preferred_angle_rad={} in [-pi, pi]",
                    l.max_angle_rad, l.preferred_angle_rad
                )));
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
fn link_stretch(a: f32, lower: Vec3, palm: Vec3, distance: f32, max: f32) -> f32 {
    let extent = |s| a * s + vec3_len(lower * s + palm);
    if extent(1.) >= distance {
        return 1.;
    }
    if extent(max) < distance {
        return if extent(max) > extent(1.) { max } else { 1. };
    }
    let (mut lo, mut hi) = (1., max);
    // 24 halvings resolve the f32 stretch interval [1, 1.5].
    for _ in 0..24 {
        let mid = (lo + hi) * 0.5;
        if extent(mid) < distance {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

#[inline]
fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len64(v: [f64; 3]) -> f64 {
    dot64(v, v).sqrt()
}

#[inline]
fn normalize64(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = len64(v);
    if !l.is_finite() || l <= 1e-12 {
        return None;
    }
    Some([v[0] / l, v[1] / l, v[2] / l])
}

// Cancellation-free unit vector strictly perpendicular to unit `axis`, pointing in the same
// half-plane as `v` via BAC-CAB: `(axis x v) x axis = v - axis * (axis . v)`.
fn perp_unit64(axis: [f64; 3], v: [f64; 3]) -> Option<[f64; 3]> {
    let vl = len64(v);
    if !vl.is_finite() || vl <= 1e-12 {
        return None;
    }
    let c = cross64(axis, v);
    if len64(c) <= 1e-9 * vl {
        return None;
    }
    normalize64(cross64(c, axis))
}

#[derive(Clone, Copy)]
struct PivotResult {
    /// Full-weight pivoted model-space wrist rotation (`rot_pref` when already feasible).
    rot_full: Quat,
    /// `pos_weight`-blended model-space wrist rotation (`rot_pref` at `0.0`, `rot_full` at `1.0`).
    rot_weighted: Quat,
    /// True iff `rot_pref` lay outside `[lo, hi]` and a swing projection was computed.
    did_pivot: bool,
    /// True iff the contact point lies outside the combined arm `[lo, hi]` + rigid tool span.
    contact_unreachable: bool,
}

/// Projects the preferred model-space wrist rotation `rot_pref` by the minimum geodesic swing
/// needed to place the implied wrist `goal_pos - rot * offset` inside the arm's feasible reach
/// shell `[lo, hi]` around `shoulder`, smoothly scaled by `pos_weight`.
///
/// - If the preferred wrist already lies inside `[lo, hi]`, returns `did_pivot = false` and
///   `rot_pref` untouched so already-feasible poses stay bit-identical to
///   [`solve_two_bone_socket_ik`].
/// - If the contact point itself lies outside the combined arm + tool span (`|D - L| > hi` or
///   `D + L < lo`), aligns the shaft along `±(goal_pos - shoulder)` to minimize tip residual and
///   reports `contact_unreachable = true`.
/// - When `u_pref` is collinear with `goal_pos - shoulder`, chooses a deterministic swing plane
///   from `pole_model - shoulder`, then `mid_pos - shoulder`, then `+Y` / `+X` / `+Z`.
#[allow(clippy::too_many_arguments)]
fn pivot_wrist_rotation_into_reach(
    shoulder: Vec3,
    mid_pos: Vec3,
    pole_model: Vec3,
    goal_pos: Vec3,
    offset: Vec3,
    rot_pref: Quat,
    lo: f32,
    hi: f32,
    pos_weight: f32,
) -> PivotResult {
    let unchanged = |contact_unreachable| PivotResult {
        rot_full: rot_pref,
        rot_weighted: rot_pref,
        did_pivot: false,
        contact_unreachable,
    };

    let offset_f64 = [
        f64::from(offset.x),
        f64::from(offset.y),
        f64::from(offset.z),
    ];
    let l = len64(offset_f64);
    if l < 1e-6 {
        let dist = vec3_len(goal_pos - shoulder);
        return unchanged(dist < lo || dist > hi);
    }

    let lo64 = f64::from(lo);
    let hi64 = f64::from(hi);
    let v = [
        f64::from(goal_pos.x) - f64::from(shoulder.x),
        f64::from(goal_pos.y) - f64::from(shoulder.y),
        f64::from(goal_pos.z) - f64::from(shoulder.z),
    ];
    let d = len64(v);
    let shaft_pref = quat_rotate_vec3(rot_pref, offset);
    let dist_pref = len64([
        v[0] - f64::from(shaft_pref.x),
        v[1] - f64::from(shaft_pref.y),
        v[2] - f64::from(shaft_pref.z),
    ]);
    if dist_pref >= lo64 && dist_pref <= hi64 {
        return unchanged(false);
    }
    // Exact combined arm + tool reachability check:
    // `|W - S| = sqrt(D^2 + L^2 - 2 D L (u . axis))` spans `[|D - L|, D + L]`.
    let contact_unreachable = (d - l).abs() > hi64 || (d + l) < lo64;
    if d <= 1e-9 {
        // Contact coincides with shoulder: `|W - S| == L` for every shaft direction.
        return unchanged(contact_unreachable);
    }

    let axis = [v[0] / d, v[1] / d, v[2] / d];
    let Some(u_pref) = normalize64([
        f64::from(shaft_pref.x),
        f64::from(shaft_pref.y),
        f64::from(shaft_pref.z),
    ]) else {
        return unchanged(contact_unreachable);
    };

    // Cancellation-free factored law of cosines for `c = u . axis in [c_lo, c_hi]`:
    //   c_lo = (D^2 + L^2 - hi^2) / (2 D L) = 1 + ((D - L) - hi)((D - L) + hi) / (2 D L)
    //   c_hi = (D^2 + L^2 - lo^2) / (2 D L) = -1 + ((D + L) - lo)((D + L) + lo) / (2 D L)
    let denom = 2.0 * d * l;
    let c_lo = dmath::clamp_f64(1.0 + ((d - l) - hi64) * ((d - l) + hi64) / denom, -1.0, 1.0);
    let c_hi = dmath::clamp_f64(
        -1.0 + ((d + l) - lo64) * ((d + l) + lo64) / denom,
        -1.0,
        1.0,
    );
    let c_hi = dmath::max_f64(c_lo, c_hi);

    let c_pref = dmath::clamp_f64(dot64(u_pref, axis), -1.0, 1.0);
    let c_target = dmath::clamp_f64(c_pref, c_lo, c_hi);
    let sin_target = dmath::max_f64(0.0, (1.0 - c_target) * (1.0 + c_target)).sqrt();

    // Orthonormal tangent perpendicular to `axis`: prefer the plane of `(axis, u_pref)` for exact
    // geodesic minimum-angle swing; fall back deterministically when `u_pref` is collinear.
    let perp_raw = [
        u_pref[0] - axis[0] * c_pref,
        u_pref[1] - axis[1] * c_pref,
        u_pref[2] - axis[2] * c_pref,
    ];
    let perp_len = len64(perp_raw);
    let (tangent, sin_pref) = if perp_len > 1e-6 {
        let t = perp_unit64(axis, u_pref).unwrap_or([
            perp_raw[0] / perp_len,
            perp_raw[1] / perp_len,
            perp_raw[2] / perp_len,
        ]);
        (t, dmath::max_f64(0.0, dot64(u_pref, t)))
    } else {
        let pole_v = [
            f64::from(pole_model.x) - f64::from(shoulder.x),
            f64::from(pole_model.y) - f64::from(shoulder.y),
            f64::from(pole_model.z) - f64::from(shoulder.z),
        ];
        let mid_v = [
            f64::from(mid_pos.x) - f64::from(shoulder.x),
            f64::from(mid_pos.y) - f64::from(shoulder.y),
            f64::from(mid_pos.z) - f64::from(shoulder.z),
        ];
        let t = perp_unit64(axis, pole_v)
            .or_else(|| perp_unit64(axis, mid_v))
            .or_else(|| normalize64(cross64(axis, [0.0, 1.0, 0.0])))
            .or_else(|| normalize64(cross64(axis, [1.0, 0.0, 0.0])))
            .unwrap_or([0.0, 0.0, 1.0]);
        (t, 0.0)
    };

    // Exact transcendental-free half-angle swing in `span(axis, tangent)` around `axis x tangent`.
    // Preserves authored axial roll around the tool shaft and handles exact 180-degree flips cleanly.
    let Some(rot_axis) = normalize64(cross64(axis, tangent)) else {
        return unchanged(contact_unreachable);
    };
    let cos_delta = dmath::clamp_f64(c_pref * c_target + sin_pref * sin_target, -1.0, 1.0);
    let sin_delta = c_pref * sin_target - sin_pref * c_target;
    let (sin_half, cos_half) = if cos_delta >= 0.0 {
        let ch = ((1.0 + cos_delta) * 0.5).sqrt();
        let sh = if ch > 0.0 {
            sin_delta / (2.0 * ch)
        } else {
            0.0
        };
        (sh, ch)
    } else {
        let sh_abs = ((1.0 - cos_delta) * 0.5).sqrt();
        let sh = if sin_delta < 0.0 { -sh_abs } else { sh_abs };
        let ch = if sh_abs > 0.0 {
            sin_delta.abs() / (2.0 * sh_abs)
        } else {
            0.0
        };
        (sh, ch)
    };

    // Keep `w >= +0.0` before `slerp(IDENTITY, dq_full_raw, pos_weight)` so even an exact
    // 180-degree flip (`w == +0.0`) interpolates monotonically around `+rot_axis`.
    let dq_full_raw = normalize4(Quat::from_xyzw(
        (rot_axis[0] * sin_half) as f32,
        (rot_axis[1] * sin_half) as f32,
        (rot_axis[2] * sin_half) as f32,
        canon_f32(cos_half as f32),
    ));
    let rot_full = canon_quat(normalize4(quat_mul(dq_full_raw, rot_pref)));
    let rot_weighted = if pos_weight <= 0.0 {
        rot_pref
    } else if pos_weight >= 1.0 {
        rot_full
    } else {
        let dq_w = slerp(Quat::IDENTITY, dq_full_raw, pos_weight);
        canon_quat(normalize4(quat_mul(dq_w, rot_pref)))
    };

    PivotResult {
        rot_full,
        rot_weighted,
        did_pivot: true,
        contact_unreachable,
    }
}

/// Returns `true` when the fixed-orientation candidate strictly improves reachability, contact
/// residual, or (on reachable contact ties) orientation error over the pivoted candidate.
fn fixed_beats_pivoted(fixed: &SocketIkResult, pivoted: &SocketIkResult) -> bool {
    if pivoted.reach_limited && !fixed.reach_limited {
        return true;
    }
    if !pivoted.reach_limited && fixed.reach_limited {
        return false;
    }
    if fixed.position_error + 1e-4 < pivoted.position_error {
        return true;
    }
    !fixed.reach_limited
        && fixed.position_error < 1e-4
        && pivoted.position_error < 1e-4
        && (fixed.position_error - pivoted.position_error).abs() <= 1e-4
        && fixed.angle_error_rad + 1e-4 < pivoted.angle_error_rad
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
/// angle fixed. If the first wrist target was clipped, recover up to
/// the displacement caused by the clamp. A vanishing correction must
/// not suddenly apply the entire reach deficit to the blended arm.
/// Incompatible reach, pole and angle requests can leave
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
    solve_socket_inner(
        "solve_two_bone_socket_ik",
        skeleton,
        local,
        model,
        end_bone_idx,
        target,
        false,
    )
}

/// Fit a rigid socket onto a target contact point while preferring the authored orientation,
/// swinging the rigid shaft by the minimum feasible angle when preserving that orientation would
/// push the wrist outside the arm's reach shell.
///
/// Shares the exact validation, bone-length conservation (`max_stretch`), pole-plane, and
/// [`WristTwistLimit`] semantics of [`solve_two_bone_socket_ik`] without modifying [`SocketIkTarget`]:
/// - When the preferred orientation already places the wrist within the arm's reachable shell
///   `[|a - b| + 1e-4, (a + b) * max_stretch - 1e-4]`, the output is bit-identical to
///   [`solve_two_bone_socket_ik`].
/// - When the preferred orientation would over-extend or under-fold the arm while the contact
///   point itself lies within the combined arm + tool span, the solver applies the exact minimum
///   geodesic swing (preserving axial roll around the shaft, with a deterministic `pole_model`
///   fallback plane for collinear preferred shafts) scaled smoothly by `pos_weight`. At full
///   weight (`pos_weight == 1.0`), rigid reaches (`max_stretch == 1.0`) land within `< 0.1 mm`
///   with zero arm stretch, while stretched reaches (`max_stretch > 1.0`) preserve
///   [`solve_two_bone_ik`]'s `1e-4 m` anti-straight-lock elbow inset.
/// - When [`WristTwistLimit`] is active and post-pivot twist clamping degrades reachability,
///   contact residual, or (on reachable contact ties) orientation error relative to
///   fixed-orientation twist recovery, the solver falls back to the fixed-orientation candidate
///   (chosen at full weight so partial `pos_weight` blends and `reach_limited` stay invariant
///   across `pos_weight ∈ [0, 1]`).
/// - [`SocketIkResult::angle_error_rad`] always reports the achieved angular deviation from the
///   original `target_model.rotation`, and [`SocketIkResult::position_error`] /
///   [`SocketIkResult::reach_limited`] report the remaining residual whenever even the contact
///   point lies outside the combined span or the twist-clamped link cannot reach it.
/// - When the wrist-scaled offset `wrist.scale * socket_local.translation` is near zero
///   (`< 1e-6 m`), delegates directly to fixed-orientation socket fitting. Invalid inputs return
///   `E-ANIM` without writing either pose.
pub fn solve_two_bone_socket_pivot_ik(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_idx: usize,
    target: &SocketIkTarget,
) -> Result<SocketIkResult, Error> {
    solve_socket_inner(
        "solve_two_bone_socket_pivot_ik",
        skeleton,
        local,
        model,
        end_bone_idx,
        target,
        true,
    )
}

#[derive(Clone, Copy)]
enum ReachMode {
    /// Fixed-orientation reach check (`dist < lo || dist > hi || link_limited`).
    Fixed,
    /// Full-weight pivoted reach check (`contact_unreachable || link_limited`).
    ContactOrLink(bool),
    /// Exact full-weight reachability pinned across partial `pos_weight` blends.
    Exact(bool),
}

struct CandidateSolve {
    trial: LocalPose,
    fk: ModelPose,
    result: SocketIkResult,
}

fn solve_socket_inner(
    solver: &str,
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_idx: usize,
    target: &SocketIkTarget,
    allow_pivot: bool,
) -> Result<SocketIkResult, Error> {
    check_poses(solver, skeleton, local, model)?;
    let end = end_bone_idx;
    let parent = |i: usize| {
        skeleton
            .bones()
            .get(i)
            .and_then(|b| b.parent)
            .map(usize::from)
            .ok_or_else(|| {
                anim_err(format!(
                    "{solver}: bone {i} needs a parent in a three-bone chain"
                ))
            })
    };
    let mid = parent(end)?;
    let root = parent(mid)?;
    let t = target
        .validated()
        .map_err(|e| anim_err(format!("{solver}: end bone {end}: {}", e.message)))?;
    for (kind, pose) in [("local", &local.bones), ("model", &model.bones)] {
        for (i, &bone) in pose.iter().enumerate() {
            check_transform(bone)
                .map_err(|e| anim_err(format!("{solver}: {kind} bone {i}: {}", e.message)))?;
        }
    }
    let p = model.bones[root].translation;
    let mid_pos = model.bones[mid].translation;
    let wrist = model.bones[end];
    let a = vec3_len(mid_pos - p);
    let b = vec3_len(wrist.translation - mid_pos);
    if a < 1e-4 || b < 1e-4 {
        return Err(anim_err(format!(
            "{solver}: degenerate chain lengths {a}, {b} at end bone {end}"
        )));
    }
    let goal = t.target_model;
    let offset = wrist.scale * t.socket_local.translation;
    let lo = (a - b).abs() + 1e-4;
    let hi = dmath::max(lo, (a + b) * t.max_stretch - 1e-4);
    let wanted = canon_quat(normalize4(quat_mul(
        goal.rotation,
        quat_conjugate(t.socket_local.rotation),
    )));
    let rot_pref = slerp(canon_quat(wrist.rotation), wanted, t.rot_weight);
    let report = |pose: &ModelPose,
                  stretch: f32,
                  limited: bool,
                  reach_mode: ReachMode,
                  link_limited: bool| {
        let achieved = pose.bones[end];
        let mut socket = Trs::compose(achieved, t.socket_local).canonicalized();
        socket.scale = Vec3::ONE;
        let reach_limited = match reach_mode {
            ReachMode::Fixed => {
                let distance =
                    vec3_len(goal.translation - quat_rotate_vec3(achieved.rotation, offset) - p);
                distance < lo || distance > hi || link_limited
            }
            ReachMode::ContactOrLink(contact_unreachable) => contact_unreachable || link_limited,
            ReachMode::Exact(flag) => flag,
        };
        SocketIkResult {
            reachable_socket: socket,
            position_error: canon_f32(vec3_len(goal.translation - socket.translation)),
            angle_error_rad: canon_f32(angle_error(socket.rotation, goal.rotation)),
            stretch_error: canon_f32(stretch),
            reach_limited,
            twist_limited: limited,
        }
    };

    // Solve on scratch so no error path can write a partial result.
    let solve_candidate =
        |rot: Quat, pos_weight: f32, reach_mode: ReachMode| -> Result<CandidateSolve, Error> {
            let mut trial = local.clone();
            let mut fk = model.clone();
            let origin = goal.translation - quat_rotate_vec3(rot, offset);
            let (_, projected) = solve_point(
                skeleton,
                &mut trial,
                &mut fk,
                end,
                origin,
                t.pole_model,
                pos_weight,
                t.max_stretch,
                1e-4,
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
            if limited && pos_weight > 0. && offset != Vec3::ZERO {
                // Hold the bounded end rotation in mid space. The vector from
                // elbow to contact now has a fixed shape. Temporarily aim that
                // link directly rather than iterating a guess for wrist rotation.
                let scale = fk.bones[mid].scale;
                let palm = quat_rotate_vec3(rotation, offset);
                let lower = scale * local.bones[end].translation;
                // Retain the original bend and roll about the forearm. A fresh
                // solve from bind would move a partially blended elbow even as
                // the clamp tends to zero. The wrist is already weighted.
                let pole = fk.bones[mid].translation;
                let bounded = quat_rotate_vec3(fk.bones[mid].rotation, palm);
                let tip = fk.bones[end].translation + bounded;
                let shift = quat_rotate_vec3(rot, offset) - bounded;
                // The point solver may have clipped the wrist. Recover lost
                // reach as the clamp displaces the palm, without jumping by the
                // entire reach deficit on the first constrained frame.
                let mut lost = origin - projected;
                let gap = vec3_len(lost);
                let budget = vec3_len(shift);
                if gap > budget {
                    lost *= budget / gap;
                }
                let corrected = tip + (shift + lost) * pos_weight;
                // The corrected contact already contains the weight. Only
                // widen the first-pass lengths enough to reach this contact.
                let max = 1. + (t.max_stretch - 1.) * pos_weight;
                let needed = link_stretch(a, lower, palm, vec3_len(corrected - p), max);
                let mut physical = trial.bones[end].translation;
                if needed > 1. && b * needed > vec3_len(scale * physical) {
                    trial.bones[mid].translation = local.bones[mid].translation * needed;
                    physical = local.bones[end].translation * needed;
                }
                let link = scale * physical + palm;
                let link_len = vec3_len(link);
                let upper = vec3_len(fk.bones[root].scale * trial.bones[mid].translation);
                let distance = vec3_len(goal.translation - p);
                let longest = dmath::max(
                    a + vec3_len(lower + palm),
                    a * t.max_stretch + vec3_len(lower * t.max_stretch + palm),
                );
                link_limited = distance < (upper - link_len).abs() + 1e-4 || distance > longest;
                if link_len >= 1e-4 && corrected != tip {
                    trial.bones[end].translation = link / scale;
                    skeleton.eval_model_pose(&trial, &mut fk);
                    // An offset almost cancelling the lower bone can round
                    // below the IK minimum when evaluated in model space.
                    if vec3_len(fk.bones[end].translation - fk.bones[mid].translation) >= 1e-4 {
                        // A fixed radial inset bends an almost straight arm
                        // by several millimetres even for a sub-micron nudge.
                        // Keep it positive at a folded target (cosine denominator).
                        let inset = dmath::clamp(vec3_len(corrected - tip), 1e-8, 1e-4);
                        solve_point(
                            skeleton, &mut trial, &mut fk, end, corrected, pole, 1., 1., inset,
                        )?;
                    }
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
            let stretch = (vec3_len(elbow - p) - a).abs()
                + (vec3_len(fk.bones[end].translation - elbow) - b).abs();
            let result = report(&fk, stretch, limited, reach_mode, link_limited);
            Ok(CandidateSolve { trial, fk, result })
        };

    let pivot = allow_pivot.then(|| {
        pivot_wrist_rotation_into_reach(
            p,
            mid_pos,
            t.pole_model,
            goal.translation,
            offset,
            rot_pref,
            lo,
            hi,
            t.pos_weight,
        )
    });

    // Unified full-weight pivot vs. fixed decision when twist limits apply so branch selection,
    // `reach_limited`, and error handling stay invariant across `pos_weight ∈ [0, 1]`.
    let decide_twist_full = |pv: PivotResult| -> Result<(bool, CandidateSolve), Error> {
        match solve_candidate(
            pv.rot_full,
            1.0,
            ReachMode::ContactOrLink(pv.contact_unreachable),
        ) {
            Ok(fp) => {
                if fp.result.twist_limited || fp.result.reach_limited {
                    match solve_candidate(rot_pref, 1.0, ReachMode::Fixed) {
                        Ok(ff) if fixed_beats_pivoted(&ff.result, &fp.result) => Ok((true, ff)),
                        _ => Ok((false, fp)),
                    }
                } else {
                    Ok((false, fp))
                }
            }
            Err(err) => match solve_candidate(rot_pref, 1.0, ReachMode::Fixed) {
                Ok(ff) => Ok((true, ff)),
                Err(_) => Err(err),
            },
        }
    };

    if t.pos_weight == 0. && t.rot_weight == 0. {
        let limited = t
            .twist_limit
            .is_some_and(|l| limit_twist(local.bones[end].rotation, l).1);
        let reach_mode = match pivot {
            Some(pv) if pv.did_pivot => {
                if t.twist_limit.is_some() {
                    let full_reach = decide_twist_full(pv)
                        .map_or(pv.contact_unreachable, |(_, c)| c.result.reach_limited);
                    ReachMode::Exact(full_reach)
                } else {
                    ReachMode::Exact(pv.contact_unreachable)
                }
            }
            _ => ReachMode::Fixed,
        };
        return Ok(report(model, 0., limited, reach_mode, false));
    }

    let chosen = match pivot {
        Some(pv) if pv.did_pivot => {
            if t.twist_limit.is_some() {
                if t.pos_weight >= 1.0 {
                    decide_twist_full(pv)?.1
                } else {
                    let (use_fixed, full_reach) = match decide_twist_full(pv) {
                        Ok((use_fixed, full_chosen)) => {
                            (use_fixed, full_chosen.result.reach_limited)
                        }
                        Err(_) => (false, pv.contact_unreachable),
                    };
                    let rot = if use_fixed { rot_pref } else { pv.rot_weighted };
                    solve_candidate(rot, t.pos_weight, ReachMode::Exact(full_reach))?
                }
            } else {
                solve_candidate(
                    pv.rot_weighted,
                    t.pos_weight,
                    ReachMode::Exact(pv.contact_unreachable),
                )?
            }
        }
        _ => solve_candidate(rot_pref, t.pos_weight, ReachMode::Fixed)?,
    };

    for h in [root, mid, end] {
        local.bones[h] = chosen.trial.bones[h];
    }
    model.bones.copy_from_slice(&chosen.fk.bones);
    Ok(chosen.result)
}
