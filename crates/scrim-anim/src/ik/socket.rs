//! A rigid attachment is a point and a frame offset from an existing bone.
//! Retain the underlying chain, even when the socket lies beyond the wrist.
use super::*;
use crate::{
    MAX_POSE_COORD, MAX_POSE_SCALE, MIN_POSE_SCALE, Trs,
    types::{canon_f32, canon_quat, canon_vec3, vec3_in_range},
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

/// Post-solve results and shell diagnostics returned by [`solve_two_bone_paired_socket_ik`].
///
/// Boundary-projected intersecting solves (`1-active` / `2-active`) place `common_translation` on
/// the exact `f64` shell boundary without nudging inward (preserving exact `f64` KKT optimality and
/// zero-thickness `lo == hi` shells), so `f32` rounding of `target + common_translation` can set
/// `first.reach_limited` or `second.reach_limited` to `true` despite sub-micron `position_error`.
/// Callers gating grip release should check `!reach_sets_intersect`, `position_error`, or
/// `spacing_error_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoSocketIkResult {
    /// Common model-space translation (`m`) added to both targets before solving.
    pub common_translation: Vec3,
    /// Post-solve result for `end_bone_a` measured against its shifted target.
    pub first: SocketIkResult,
    /// Post-solve result for `end_bone_b` measured against its shifted target.
    pub second: SocketIkResult,
    /// Whether the two active spherical reach shells intersect (`true` when fewer than two arms
    /// have `pos_weight > 0.0`).
    pub reach_sets_intersect: bool,
    /// Minimum Euclidean gap (`m`) between the two reach shells (`0.0` when intersecting).
    pub reach_gap_m: f32,
    /// Euclidean error (`m`) between the achieved and requested socket separation vector:
    /// `|(second.reachable_socket.translation - first.reachable_socket.translation)
    ///   - (target_b.target_model.translation - target_a.target_model.translation)|`.
    pub spacing_error_m: f32,
}

/// Caller-supplied angular cone bounding an end bone's local axis relative to the
/// incoming second link (`model[end].translation - model[mid].translation`).
///
/// Policy-free: callers specify both `axis_local` and `max_angle_rad` in `[0, π]`
/// with no built-in anatomical assumptions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndSwingLimit {
    /// Nonzero local axis on the end bone whose model-space direction
    /// `model[end].rotation * normalize(axis_local)` is bounded against the
    /// incoming link direction `normalize(model[end].translation - model[mid].translation)`.
    pub axis_local: Vec3,
    /// Maximum allowed bend angle in radians, in `[0, π]`.
    pub max_angle_rad: f32,
}

/// Post-solve diagnostics returned by [`solve_two_bone_socket_swing_ik`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocketSwingIkResult {
    /// Standard socket IK metrics (`reachable_socket`, `position_error`,
    /// `angle_error_rad`, `stretch_error`, `reach_limited`, `twist_limited`).
    pub socket: SocketIkResult,
    /// Achieved angle (radians, in `[0, π]`) between the incoming second-link
    /// direction `normalize(model[end].translation - model[mid].translation)` and
    /// the achieved model-space end-link axis `model[end].rotation * normalize(axis_local)`.
    pub swing_angle_rad: f32,
    /// `true` iff the preferred/unconstrained socket orientation exceeded
    /// [`EndSwingLimit::max_angle_rad`] (or, when both weights are `0`, the
    /// untouched input pose already exceeded it).
    pub swing_limited: bool,
}

impl EndSwingLimit {
    fn validated(self) -> Result<Self, Error> {
        let v = self.axis_local;
        let peak = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
        if !v.is_finite() || peak == 0.0 {
            return Err(anim_err(format!(
                "swing limit axis_local={v:?} must be a finite nonzero direction"
            )));
        }
        let axis_local = try_normalize_vec3(Vec3::new(v.x / peak, v.y / peak, v.z / peak))
            .ok_or_else(|| anim_err("swing limit axis_local must be a finite nonzero direction"))?;
        if !self.max_angle_rad.is_finite() || !(0.0..=PI).contains(&self.max_angle_rad) {
            return Err(anim_err(format!(
                "swing limit needs max_angle_rad={} in [0, pi]",
                self.max_angle_rad
            )));
        }
        Ok(Self {
            axis_local: canon_vec3(axis_local),
            max_angle_rad: canon_f32(self.max_angle_rad),
        })
    }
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
///   `[lo, max(lo, hi_raw - 1e-4)]` (`lo = |a - b| + 1e-4`, `hi_raw = (a + b) * max_stretch` when
///   `max_stretch > 1.0 + 1e-6`, else `a + b`), the output is bit-identical to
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

struct PreparedChain {
    p: Vec3,
    mid_pos: Vec3,
    a: f32,
    b: f32,
    offset: Vec3,
    lo: f32,
    hi: f32,
    rot_pref: Quat,
}

fn resolve_chain(
    solver: &str,
    skeleton: &Skeleton,
    end: usize,
) -> Result<(usize, usize, usize), Error> {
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
    Ok((root, mid, end))
}

fn prepare_chain(
    solver: &str,
    model: &ModelPose,
    chain: (usize, usize, usize),
    t: &SocketIkTarget,
) -> Result<PreparedChain, Error> {
    let (root, mid, end) = chain;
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
    let hi_raw = if t.max_stretch > 1.0 + 1e-6 {
        (a + b) * t.max_stretch
    } else {
        a + b
    };
    let hi = dmath::max(lo, hi_raw - 1e-4);
    let wanted = canon_quat(normalize4(quat_mul(
        goal.rotation,
        quat_conjugate(t.socket_local.rotation),
    )));
    let rot_pref = slerp(canon_quat(wrist.rotation), wanted, t.rot_weight);
    Ok(PreparedChain {
        p,
        mid_pos,
        a,
        b,
        offset,
        lo,
        hi,
        rot_pref,
    })
}

fn check_chains_disjoint(
    solver: &str,
    skeleton: &Skeleton,
    chain_a: (usize, usize, usize),
    chain_b: (usize, usize, usize),
) -> Result<(), Error> {
    if chain_a.2 == chain_b.2 {
        return Err(anim_err(format!(
            "{solver}: chains share the same end bone {}",
            chain_a.2
        )));
    }
    let bones_a = [chain_a.0, chain_a.1, chain_a.2];
    let bones_b = [chain_b.0, chain_b.1, chain_b.2];
    for &ba in &bones_a {
        if bones_b.contains(&ba) {
            return Err(anim_err(format!("{solver}: chains overlap on bone {ba}")));
        }
    }
    let is_ancestor = |anc: usize, desc: usize| -> bool {
        let mut cur = skeleton.bones()[desc].parent;
        while let Some(idx) = cur {
            let i = usize::from(idx);
            if i == anc {
                return true;
            }
            cur = skeleton.bones()[i].parent;
        }
        false
    };
    if is_ancestor(chain_a.0, chain_b.0) || is_ancestor(chain_b.0, chain_a.0) {
        return Err(anim_err(format!(
            "{solver}: chains have an ancestor-descendant dependency ({} vs {})",
            chain_a.2, chain_b.2
        )));
    }
    Ok(())
}

#[inline]
fn canon_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn canon_vec64(v: [f64; 3]) -> [f64; 3] {
    [canon_f64(v[0]), canon_f64(v[1]), canon_f64(v[2])]
}

#[derive(Clone, Copy)]
struct ReachShell {
    o: [f64; 3],
    lo: f64,
    hi: f64,
}

impl ReachShell {
    fn from_chain(chain: &PreparedChain, target: &SocketIkTarget) -> Self {
        let shaft = quat_rotate_vec3(chain.rot_pref, chain.offset);
        let t_pos = target.target_model.translation;
        let o = canon_vec64([
            f64::from(chain.p.x) - f64::from(t_pos.x) + f64::from(shaft.x),
            f64::from(chain.p.y) - f64::from(t_pos.y) + f64::from(shaft.y),
            f64::from(chain.p.z) - f64::from(t_pos.z) + f64::from(shaft.z),
        ]);
        Self {
            o,
            lo: canon_f64(f64::from(chain.lo)),
            hi: canon_f64(f64::from(chain.hi)),
        }
    }

    fn dist_from(self, d: [f64; 3]) -> f64 {
        len64([d[0] - self.o[0], d[1] - self.o[1], d[2] - self.o[2]])
    }
}

fn cmp_shell(a: &ReachShell, b: &ReachShell) -> core::cmp::Ordering {
    a.o[0]
        .total_cmp(&b.o[0])
        .then_with(|| a.o[1].total_cmp(&b.o[1]))
        .then_with(|| a.o[2].total_cmp(&b.o[2]))
        .then_with(|| a.lo.total_cmp(&b.lo))
        .then_with(|| a.hi.total_cmp(&b.hi))
}

fn cmp_vec64(a: [f64; 3], b: [f64; 3]) -> core::cmp::Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

/// Projects `0` onto a single spherical shell `[lo, hi]` around `shell.o` in `f64`, returning
/// `[0.0; 3]` when already feasible and breaking the near-zero `||o|| <= 1e-14 * scale` tie
/// along `+X`.
fn project_single_shell(shell: ReachShell) -> [f64; 3] {
    let c_len = len64(shell.o);
    if c_len >= shell.lo && c_len <= shell.hi {
        return [0.0, 0.0, 0.0];
    }
    let r = if c_len < shell.lo { shell.lo } else { shell.hi };
    let scale = dmath::max_f64(1.0, dmath::max_f64(shell.hi, c_len));
    if c_len > 1e-14 * scale {
        let k = (c_len - r) / c_len;
        canon_vec64([shell.o[0] * k, shell.o[1] * k, shell.o[2] * k])
    } else {
        canon_vec64([r, 0.0, 0.0])
    }
}

/// Projects the origin `0` onto the intersection of two spherical shells in `f64`, or returns
/// the balanced minimum-gap midpoint when the shells are disjoint.
///
/// Canonicalizes `(shell_a, shell_b)` before projecting so swapping the two arguments yields
/// bit-identical `(common_translation, reach_sets_intersect, reach_gap_m)` even on degenerate
/// collinear circle ties and concentric (`D == 0`) shells.
fn project_two_shells(
    shell_a: ReachShell,
    shell_b: ReachShell,
) -> Result<([f64; 3], bool, f64), Error> {
    let (s0, s1) = if cmp_shell(&shell_a, &shell_b).is_le() {
        (shell_a, shell_b)
    } else {
        (shell_b, shell_a)
    };

    let v = [s1.o[0] - s0.o[0], s1.o[1] - s0.o[1], s1.o[2] - s0.o[2]];
    let dist = len64(v);
    // Sterbenz-exact ordered subtractions avoid losing small residuals across all cancellation regimes.
    let ordered_sub = |a: f64, b: f64, c: f64| (dmath::max_f64(a, b) - c) + dmath::min_f64(a, b);
    let gap_outer = (dist - dmath::max_f64(s0.hi, s1.hi)) - dmath::min_f64(s0.hi, s1.hi);
    let gap_0_in_1 = (s1.lo - dmath::max_f64(s0.hi, dist)) - dmath::min_f64(s0.hi, dist);
    let gap_1_in_0 = (s0.lo - dmath::max_f64(s1.hi, dist)) - dmath::min_f64(s1.hi, dist);

    // Disjoint regimes: return the exact symmetric minimum-gap midpoint (`~gap / 2` per arm).
    if gap_outer > 0.0 || gap_0_in_1 > 0.0 || gap_1_in_0 > 0.0 {
        let gap = dmath::max_f64(gap_outer, dmath::max_f64(gap_0_in_1, gap_1_in_0));
        let d = if gap_outer > 0.0 {
            let u = normalize64(v).unwrap_or([1.0, 0.0, 0.0]);
            let p0 = [
                s0.o[0] + u[0] * s0.hi,
                s0.o[1] + u[1] * s0.hi,
                s0.o[2] + u[2] * s0.hi,
            ];
            let p1 = [
                s1.o[0] - u[0] * s1.hi,
                s1.o[1] - u[1] * s1.hi,
                s1.o[2] - u[2] * s1.hi,
            ];
            [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ]
        } else if gap_0_in_1 > 0.0 {
            // For concentric shells (`dist <= 1e-12`), point from the shared center toward `0`
            // so the midpoint sphere sample also minimizes `||d||`.
            let w = normalize64(v).map_or_else(
                || normalize64([-s0.o[0], -s0.o[1], -s0.o[2]]).unwrap_or([1.0, 0.0, 0.0]),
                |u| [-u[0], -u[1], -u[2]],
            );
            let p0 = [
                s0.o[0] + w[0] * s0.hi,
                s0.o[1] + w[1] * s0.hi,
                s0.o[2] + w[2] * s0.hi,
            ];
            let p1 = [
                s1.o[0] + w[0] * s1.lo,
                s1.o[1] + w[1] * s1.lo,
                s1.o[2] + w[2] * s1.lo,
            ];
            [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ]
        } else {
            let w = normalize64(v).unwrap_or_else(|| {
                normalize64([-s0.o[0], -s0.o[1], -s0.o[2]]).unwrap_or([1.0, 0.0, 0.0])
            });
            let p1 = [
                s1.o[0] + w[0] * s1.hi,
                s1.o[1] + w[1] * s1.hi,
                s1.o[2] + w[2] * s1.hi,
            ];
            let p0 = [
                s0.o[0] + w[0] * s0.lo,
                s0.o[1] + w[1] * s0.lo,
                s0.o[2] + w[2] * s0.lo,
            ];
            [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ]
        };
        return Ok((canon_vec64(d), false, canon_f64(gap)));
    }

    // 0-active: preserve already-feasible poses with exact zero translation.
    let d0_origin = len64(s0.o);
    let d1_origin = len64(s1.o);
    if d0_origin >= s0.lo && d0_origin <= s0.hi && d1_origin >= s1.lo && d1_origin <= s1.hi {
        return Ok(([0.0, 0.0, 0.0], true, 0.0));
    }

    let scale = dmath::max_f64(
        1.0,
        dmath::max_f64(
            dmath::max_f64(s0.hi, s1.hi),
            dmath::max_f64(d0_origin, d1_origin),
        ),
    );
    let tol = 1e-12 * scale;
    let in_shell = |d: [f64; 3], s: ReachShell| -> bool {
        let r = s.dist_from(d);
        r.is_finite() && r >= s.lo - tol && r <= s.hi + tol
    };

    let mut best: Option<([f64; 3], f64)> = None;
    let mut consider = |cand: [f64; 3]| {
        let c = canon_vec64(cand);
        if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
            return;
        }
        if !in_shell(c, s0) || !in_shell(c, s1) {
            return;
        }
        let n2 = dot64(c, c);
        if !n2.is_finite() {
            return;
        }
        let replace = match best {
            None => true,
            Some((prev, prev_n2)) => n2 < prev_n2 || (n2 == prev_n2 && cmp_vec64(c, prev).is_lt()),
        };
        if replace {
            best = Some((c, n2));
        }
    };

    // 1-active: project `0` onto each of the 4 boundary spheres.
    for (shell, other) in [(s0, s1), (s1, s0)] {
        let c_len = len64(shell.o);
        for r in [shell.lo, shell.hi] {
            if c_len > 1e-14 * scale {
                let k = (c_len - r) / c_len;
                consider([shell.o[0] * k, shell.o[1] * k, shell.o[2] * k]);
            } else {
                // Origin coincides with sphere center: test closest and farthest poles toward
                // the other shell center (and `+X` when concentric around `0`).
                let u = normalize64(other.o).unwrap_or([1.0, 0.0, 0.0]);
                consider([u[0] * r, u[1] * r, u[2] * r]);
                consider([-u[0] * r, -u[1] * r, -u[2] * r]);
            }
        }
    }

    // 2-active: minimum-norm point on each intersecting sphere-sphere circle (or tangent point).
    if dist > 0.25 * tol {
        let axis = [v[0] / dist, v[1] / dist, v[2] / dist];
        for r0 in [s0.lo, s0.hi] {
            for r1 in [s1.lo, s1.hi] {
                let pair_tol = 1e-12 * dmath::max_f64(scale, dist);
                let f1 = ordered_sub(r0, r1, dist);
                let f2 = ordered_sub(r1, dist, r0);
                let f3 = ordered_sub(r0, dist, r1);
                if f1 < -pair_tol || f2 < -pair_tol || f3 < -pair_tol {
                    continue;
                }
                let f4 = r0 + r1 + dist;
                // Compute circle center from the smaller sphere using cancellation-free factored
                // difference `(r_small - r_large) * (r_small + r_large)`.
                let m = if r0 <= r1 {
                    let t0 = 0.5 * (dist + (r0 - r1) * (r0 + r1) / dist);
                    [
                        s0.o[0] + axis[0] * t0,
                        s0.o[1] + axis[1] * t0,
                        s0.o[2] + axis[2] * t0,
                    ]
                } else {
                    let t1 = 0.5 * (dist + (r1 - r0) * (r1 + r0) / dist);
                    [
                        s1.o[0] - axis[0] * t1,
                        s1.o[1] - axis[1] * t1,
                        s1.o[2] - axis[2] * t1,
                    ]
                };
                // Heron factored circle radius avoids `r0^2 - t^2` cancellation and overflow.
                let h = dmath::max_f64(0.0, f1).sqrt()
                    * dmath::max_f64(0.0, f2).sqrt()
                    * dmath::max_f64(0.0, f3).sqrt()
                    * dmath::max_f64(0.0, f4).sqrt()
                    / (2.0 * dist);
                if h <= 0.0 {
                    consider(m);
                } else {
                    let q = perp_unit64(axis, [-m[0], -m[1], -m[2]])
                        .or_else(|| perp_unit64(axis, [1.0, 0.0, 0.0]))
                        .or_else(|| perp_unit64(axis, [0.0, 1.0, 0.0]))
                        .unwrap_or([0.0, 0.0, 1.0]);
                    consider([m[0] + q[0] * h, m[1] + q[1] * h, m[2] + q[2] * h]);
                }
            }
        }
    }

    best.map(|(d, _)| (d, true, 0.0)).ok_or_else(|| {
        anim_err(
            "solve_two_bone_paired_socket_ik: failed to project onto intersecting reach shells",
        )
    })
}

/// Fit two rigid sockets on independent three-bone chains by applying the minimum-norm rigid
/// `common_translation` (`δ ∈ ℝ³`) to both targets before solving each chain with
/// [`solve_two_bone_socket_ik`].
///
/// Supply a model evaluated from this local pose with [`Skeleton::eval_model_pose`]. Shifting a
/// fixed-orientation prop by `δ` shifts both targets by the exact same `δ` while keeping both
/// `pole_model` points fixed in model space. Each active chain (`pos_weight > 0.0`) defines a
/// spherical reach shell `[lo_i, hi_i]` matching [`solve_two_bone_socket_ik`] (`rot_pref_i`,
/// `wrist.scale * socket_local.translation`, `lo_i = |a_i - b_i| + 1e-4`,
/// `hi_i = max(lo_i, hi_raw_i - 1e-4)` where `hi_raw_i = (a_i + b_i) * max_stretch_i` if
/// `max_stretch_i > 1.0 + 1e-6`, else `a_i + b_i`).
///
/// - An arm with `pos_weight == 0.0` imposes no position reach constraint on `common_translation`
///   (its feasible displacement set is all of `ℝ³`), still applies its own `rot_weight`, and still
///   receives `common_translation` on its `target_model.translation` (validated atomically against
///   `MAX_ANIM_COORD`, returning `E-ANIM` on overflow): both zero returns
///   `common_translation == Vec3::ZERO`, `reach_sets_intersect = true`, `reach_gap_m = 0.0`;
///   exactly one active arm projects `0` onto that arm's shell only (canonical `+X` tie-break when
///   `||o|| <= 1e-14 * scale`), returning `reach_sets_intersect = true`, `reach_gap_m = 0.0`.
/// - When both arms are active and the shells intersect, solves the exact closed-form
///   `{0, 1, 2}`-active minimum-norm projection in `f64` (returning `Vec3::ZERO` bit-identically
///   when already feasible). When disjoint, returns `Ok(...)` with `reach_sets_intersect = false`,
///   exact `reach_gap_m > 0.0`, and the symmetric minimum-gap midpoint (`~gap / 2` per arm).
/// - Canonicalizes the two shells lexicographically before projecting so swapping
///   `(end_bone_a, target_a)` and `(end_bone_b, target_b)` yields bit-identical outputs and
///   swapped `first`/`second` results (including collinear circle ties, `D == 0`, and single-active
///   `pos_weight == 0.0` pairs).
/// - Shared ancestors strictly above both chain roots (such as `chest`) are permitted; identical,
///   overlapping, or ancestor-descendant chains and post-shift `MAX_ANIM_COORD` overflows fail
///   atomically with `E-ANIM` without modifying `local` or `model`.
/// - Boundary-projected intersecting solves (`1-active` / `2-active`) place `common_translation`
///   on the exact `f64` shell boundary without nudging inward (preserving exact `f64` KKT
///   optimality and zero-thickness `lo == hi` shells), so `f32` rounding of
///   `target + common_translation` can set `first.reach_limited` or `second.reach_limited` to
///   `true` despite sub-micron `position_error`. Callers gating grip release should check
///   `!reach_sets_intersect`, `position_error`, or `spacing_error_m`. Binding [`WristTwistLimit`]
///   post-solve recovery or `pos_weight < 1.0` likewise reports honest residuals.
pub fn solve_two_bone_paired_socket_ik(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_a: usize,
    target_a: &SocketIkTarget,
    end_bone_b: usize,
    target_b: &SocketIkTarget,
) -> Result<TwoSocketIkResult, Error> {
    const SOLVER: &str = "solve_two_bone_paired_socket_ik";
    check_poses(SOLVER, skeleton, local, model)?;
    let chain_a = resolve_chain(SOLVER, skeleton, end_bone_a)?;
    let chain_b = resolve_chain(SOLVER, skeleton, end_bone_b)?;
    check_chains_disjoint(SOLVER, skeleton, chain_a, chain_b)?;
    let ta = target_a
        .validated()
        .map_err(|e| anim_err(format!("{SOLVER}: end bone {end_bone_a}: {}", e.message)))?;
    let tb = target_b
        .validated()
        .map_err(|e| anim_err(format!("{SOLVER}: end bone {end_bone_b}: {}", e.message)))?;
    for (kind, pose) in [("local", &local.bones), ("model", &model.bones)] {
        for (i, &bone) in pose.iter().enumerate() {
            check_transform(bone)
                .map_err(|e| anim_err(format!("{SOLVER}: {kind} bone {i}: {}", e.message)))?;
        }
    }

    let prep_a = prepare_chain(SOLVER, model, chain_a, &ta)?;
    let prep_b = prepare_chain(SOLVER, model, chain_b, &tb)?;
    let shell_a = ReachShell::from_chain(&prep_a, &ta);
    let shell_b = ReachShell::from_chain(&prep_b, &tb);
    let (delta64, reach_sets_intersect, reach_gap_f64) =
        match (ta.pos_weight > 0.0, tb.pos_weight > 0.0) {
            (false, false) => ([0.0, 0.0, 0.0], true, 0.0),
            (true, false) => (project_single_shell(shell_a), true, 0.0),
            (false, true) => (project_single_shell(shell_b), true, 0.0),
            (true, true) => project_two_shells(shell_a, shell_b)?,
        };
    let common_translation = canon_vec3(Vec3::new(
        delta64[0] as f32,
        delta64[1] as f32,
        delta64[2] as f32,
    ));

    let shift_target = |end_bone: usize, mut t: SocketIkTarget| -> Result<SocketIkTarget, Error> {
        if common_translation != Vec3::ZERO {
            t.target_model.translation += common_translation;
            if !vec3_in_range(t.target_model.translation, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
                return Err(anim_err(format!(
                    "{SOLVER}: end bone {end_bone}: shifted target_model {:?} (common_translation={common_translation:?}) exceeds MAX_ANIM_COORD={MAX_ANIM_COORD}",
                    t.target_model.translation
                )));
            }
        }
        Ok(t)
    };
    let shifted_a = shift_target(end_bone_a, ta)?;
    let shifted_b = shift_target(end_bone_b, tb)?;

    // Solve both chains on scratch buffers so any post-shift validation/overflow error leaves
    // caller poses bit-identical.
    let mut trial = local.clone();
    let mut fk = model.clone();
    let first = solve_socket_inner(
        SOLVER, skeleton, &mut trial, &mut fk, end_bone_a, &shifted_a, false,
    )?;
    let second = solve_socket_inner(
        SOLVER, skeleton, &mut trial, &mut fk, end_bone_b, &shifted_b, false,
    )?;

    let spacing_err = len64([
        (f64::from(second.reachable_socket.translation.x)
            - f64::from(first.reachable_socket.translation.x))
            - (f64::from(tb.target_model.translation.x) - f64::from(ta.target_model.translation.x)),
        (f64::from(second.reachable_socket.translation.y)
            - f64::from(first.reachable_socket.translation.y))
            - (f64::from(tb.target_model.translation.y) - f64::from(ta.target_model.translation.y)),
        (f64::from(second.reachable_socket.translation.z)
            - f64::from(first.reachable_socket.translation.z))
            - (f64::from(tb.target_model.translation.z) - f64::from(ta.target_model.translation.z)),
    ]);

    for h in [
        chain_a.0, chain_a.1, chain_a.2, chain_b.0, chain_b.1, chain_b.2,
    ] {
        local.bones[h] = trial.bones[h];
    }
    model.bones.copy_from_slice(&fk.bones);

    Ok(TwoSocketIkResult {
        common_translation,
        first,
        second,
        reach_sets_intersect,
        reach_gap_m: canon_f32(reach_gap_f64 as f32),
        spacing_error_m: canon_f32(spacing_err as f32),
    })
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
    let chain = resolve_chain(solver, skeleton, end_bone_idx)?;
    let (root, mid, end) = chain;
    let t = target
        .validated()
        .map_err(|e| anim_err(format!("{solver}: end bone {end}: {}", e.message)))?;
    for (kind, pose) in [("local", &local.bones), ("model", &model.bones)] {
        for (i, &bone) in pose.iter().enumerate() {
            check_transform(bone)
                .map_err(|e| anim_err(format!("{solver}: {kind} bone {i}: {}", e.message)))?;
        }
    }
    let prepared = prepare_chain(solver, model, chain, &t)?;
    let PreparedChain {
        p,
        mid_pos,
        a,
        b,
        offset,
        lo,
        hi,
        rot_pref,
        ..
    } = prepared;
    let goal = t.target_model;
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

#[inline]
fn measure_swing_between_f64(fore: [f64; 3], hand: [f64; 3]) -> f32 {
    let (Some(f), Some(h)) = (normalize64(fore), normalize64(hand)) else {
        return 0.0;
    };
    let sin_phi = len64(cross64(f, h));
    let cos_phi = dmath::clamp_f64(dot64(f, h), -1.0, 1.0);
    canon_f32(dmath::clamp(
        dmath::atan2(sin_phi as f32, cos_phi as f32),
        0.0,
        PI,
    ))
}

fn measure_swing_model(model: &ModelPose, mid: usize, end: usize, axis_local: Vec3) -> f32 {
    let fore = model.bones[end].translation - model.bones[mid].translation;
    let hand = quat_rotate_vec3(model.bones[end].rotation, axis_local);
    measure_swing_between_f64(
        [f64::from(fore.x), f64::from(fore.y), f64::from(fore.z)],
        [f64::from(hand.x), f64::from(hand.y), f64::from(hand.z)],
    )
}

fn measure_swing_local(q_rel: Quat, f_mid: [f64; 3], axis_local: Vec3) -> f32 {
    let hand = quat_rotate_vec3(q_rel, axis_local);
    measure_swing_between_f64(
        f_mid,
        [f64::from(hand.x), f64::from(hand.y), f64::from(hand.z)],
    )
}

/// Clamps `q_rel` by the shortest geodesic swing rotation in `mid`-local space so
/// `angle(f_mid, q_out * axis_local) <= max_rad` (leaving an inward `swing_margin` safety margin
/// scaled to `f32` model-translation quantization so post-FK `measure_swing_model` stays inside
/// `max_rad` even far from the origin).
fn limit_swing_local(
    q_rel: Quat,
    f_mid: [f64; 3],
    axis_local: Vec3,
    max_rad: f32,
    swing_margin: f32,
    fallback_axis: [f64; 3],
) -> (Quat, bool) {
    let q = canon_quat(normalize4(q_rel));
    let phi = measure_swing_local(q, f_mid, axis_local);
    let bound = if max_rad <= 0.0 {
        0.0
    } else {
        dmath::max(0.0, max_rad - swing_margin)
    };
    if phi <= bound {
        return (q, false);
    }
    let hand_f32 = quat_rotate_vec3(q, axis_local);
    let h = normalize64([
        f64::from(hand_f32.x),
        f64::from(hand_f32.y),
        f64::from(hand_f32.z),
    ])
    .unwrap_or(f_mid);

    let (sin_b, cos_b) = if bound <= 0.0 {
        (0.0_f64, 1.0_f64)
    } else {
        let (sb32, cb32) = dmath::sin_cos(bound);
        let sb = f64::from(sb32);
        let cb = f64::from(cb32);
        let norm = (sb * sb + cb * cb).sqrt();
        if norm > 0.0 {
            (sb / norm, cb / norm)
        } else {
            (0.0, 1.0)
        }
    };

    let cos_phi = dmath::clamp_f64(dot64(f_mid, h), -1.0, 1.0);
    let cross = cross64(f_mid, h);
    let sin_phi = len64(cross);
    let axis_n = if sin_phi > 1e-9 {
        [cross[0] / sin_phi, cross[1] / sin_phi, cross[2] / sin_phi]
    } else {
        perp_unit64(f_mid, fallback_axis)
            .or_else(|| perp_unit64(f_mid, [1.0, 0.0, 0.0]))
            .or_else(|| perp_unit64(f_mid, [0.0, 1.0, 0.0]))
            .unwrap_or([0.0, 0.0, 1.0])
    };

    // Exact transcendental-free half-angle swing moving `h` back toward `f_mid` around `axis_n`.
    let cos_d = dmath::clamp_f64(cos_phi * cos_b + sin_phi * sin_b, -1.0, 1.0);
    let sin_d = sin_b * cos_phi - cos_b * sin_phi;
    let (sin_half, cos_half) = if cos_d >= 0.0 {
        let ch = ((1.0 + cos_d) * 0.5).sqrt();
        let sh = if ch > 0.0 { sin_d / (2.0 * ch) } else { 0.0 };
        (sh, ch)
    } else {
        let sh_abs = ((1.0 - cos_d) * 0.5).sqrt();
        let sh = if sin_d < 0.0 { -sh_abs } else { sh_abs };
        let ch = if sh_abs > 0.0 {
            sin_d.abs() / (2.0 * sh_abs)
        } else {
            0.0
        };
        (sh, ch)
    };

    let dq = normalize4(Quat::from_xyzw(
        (axis_n[0] * sin_half) as f32,
        (axis_n[1] * sin_half) as f32,
        (axis_n[2] * sin_half) as f32,
        canon_f32(cos_half as f32),
    ));
    (canon_quat(normalize4(quat_mul(dq, q))), true)
}

/// Projects `q_ideal` in `mid`-local space onto the intersection of [`EndSwingLimit`] and
/// optional [`WristTwistLimit`], keeping [`WristTwistLimit`] hard when non-collinear limits
/// conflict.
fn project_local_constraints(
    q_ideal: Quat,
    f_mid: [f64; 3],
    axis_local: Vec3,
    max_rad: f32,
    swing_margin: f32,
    twist_limit: Option<WristTwistLimit>,
    fallback_axis: [f64; 3],
) -> (Quat, bool) {
    let (q_sw, _) = limit_swing_local(
        q_ideal,
        f_mid,
        axis_local,
        max_rad,
        swing_margin,
        fallback_axis,
    );
    let Some(tl) = twist_limit else {
        return (q_sw, false);
    };
    let (q_tw, tw_hit) = limit_twist(q_sw, tl);
    let bound = dmath::max(0.0, max_rad - swing_margin);
    let target_bound = bound + 1e-6;
    if !tw_hit || measure_swing_local(q_tw, f_mid, axis_local) <= target_bound {
        return (q_tw, tw_hit);
    }

    // Non-collinear twist and swing axes interacted: alternate closed-set projections from both
    // `q_tw` and the twist-center rotation, always ending on `limit_twist` so hard twist holds.
    let alternate = |start: Quat| -> Quat {
        let mut q = start;
        for _ in 0..16 {
            let (qs, _) =
                limit_swing_local(q, f_mid, axis_local, max_rad, swing_margin, fallback_axis);
            let (qt, _) = limit_twist(qs, tl);
            let step = angle_error(q, qt);
            q = qt;
            if measure_swing_local(q, f_mid, axis_local) <= target_bound || step < 1e-6 {
                break;
            }
        }
        q
    };
    let q_a = alternate(q_tw);
    let q_center = canon_quat(normalize4(quat_from_axis_angle(
        tl.axis_local,
        tl.preferred_angle_rad,
    )));
    let q_b = alternate(q_center);
    let ex_a = dmath::max(0.0, measure_swing_local(q_a, f_mid, axis_local) - bound);
    let ex_b = dmath::max(0.0, measure_swing_local(q_b, f_mid, axis_local) - bound);
    let best = if ex_b + 1e-6 < ex_a
        || ((ex_b - ex_a).abs() <= 1e-6 && angle_error(q_b, q_ideal) < angle_error(q_a, q_ideal))
    {
        q_b
    } else {
        q_a
    };
    (best, true)
}

#[derive(Clone, Copy)]
struct CompositeReach {
    needed: f32,
    link_len: f32,
    reachable: bool,
    reach_gap: f32,
}

fn composite_reach_params(
    a: f32,
    lower: Vec3,
    palm: Vec3,
    dist_goal: f32,
    max_stretch: f32,
) -> CompositeReach {
    let eval_at_s = |s: f32| -> CompositeReach {
        let upper = a * s;
        let link_len = vec3_len(lower * s + palm);
        let shortest = (upper - link_len).abs() + 1e-4;
        let eff_longest = dmath::max(shortest, upper + link_len - 1e-4);
        let reachable = link_len >= 1e-4 && dist_goal >= shortest && dist_goal <= eff_longest;
        let base_gap = if dist_goal < shortest {
            shortest - dist_goal
        } else if dist_goal > eff_longest {
            dist_goal - eff_longest
        } else {
            0.0
        };
        let reach_gap = if link_len < 1e-4 {
            1.0 + (1e-4 - link_len) + base_gap
        } else {
            base_gap
        };
        CompositeReach {
            needed: s,
            link_len,
            reachable,
            reach_gap,
        }
    };

    let at_one = eval_at_s(1.0);
    let can_stretch = max_stretch > 1.0 + 1e-6;
    if at_one.reachable || !can_stretch {
        return at_one;
    }

    let rigid_ext = a + at_one.link_len;
    let mut s_out_opt = None;
    if dist_goal > rigid_ext - 1e-4 {
        let s_out = link_stretch(a, lower, palm, dist_goal + 1e-4, max_stretch);
        let r_out = eval_at_s(s_out);
        if r_out.reachable {
            return r_out;
        }
        s_out_opt = Some(s_out);
    }

    // Collect every critical stretch point and reach-boundary crossing in `[1.0, max_stretch]`:
    // - endpoints `1.0` and `max_stretch`, plus outer-reach bisection `s_out`,
    // - minimizer `s_min` of `r(s) = ||lower * s + palm||` and its `r(s) = 1e-4` thresholds,
    // - exact Citardauq `f64` roots of `a * s = r(s)` and the unique interior minimum `s_stat`
    //   of strictly convex `shortest(s) = r(s) - a * s + 1e-4` when `||lower|| > a`,
    // - exact Citardauq `f64` boundary roots of `r(s)^2 = (a * s ± (d - 1e-4))^2` and
    //   `r(s)^2 = ((d + 1e-4) - a * s)^2` so every connected reachable sub-interval is bracketed.
    let mut pts = [0.0_f32; 16];
    pts[0] = 1.0;
    let mut n_pts = 1usize;
    let mut push_pt = |s: f32| {
        if s.is_finite() && s > 1.0 && s < max_stretch && n_pts + 1 < pts.len() {
            pts[n_pts] = s;
            n_pts += 1;
        }
    };
    if let Some(s_out) = s_out_opt {
        push_pt(s_out);
    }

    let l64 = [f64::from(lower.x), f64::from(lower.y), f64::from(lower.z)];
    let p64 = [f64::from(palm.x), f64::from(palm.y), f64::from(palm.z)];
    let ll = dot64(l64, l64);
    let lp = dot64(l64, p64);
    let pp = dot64(p64, p64);
    let cp = cross64(l64, p64);
    let cp_sq = dot64(cp, cp);
    let a64 = f64::from(a);
    let scale_q = a64 * a64 + ll;
    let diff_la = ll - a64 * a64;

    if ll > 1e-18 {
        let s_min = -lp / ll;
        push_pt(s_min as f32);
        let r_min_sq = cp_sq / ll;
        if r_min_sq < 1e-8 {
            let half_span = ((1e-8 - r_min_sq) / ll).sqrt();
            push_pt((s_min - half_span) as f32);
            push_pt((s_min + half_span) as f32);
        }
        if diff_la > 1e-18 && cp_sq > 0.0 {
            push_pt(((-lp + a64 * (cp_sq / diff_la).sqrt()) / ll) as f32);
        }
    }

    let mut push_quad = |c2: f64, c1: f64, c0: f64, scale: f64| {
        if c2.abs() <= 1e-12 * scale {
            if c1.abs() > 1e-12 * (scale + c0.abs()) {
                push_pt((-c0 / c1) as f32);
            }
            return;
        }
        let disc = c1 * c1 - 4.0 * c2 * c0;
        if disc >= 0.0 {
            let root = disc.sqrt();
            let q = -0.5 * (c1 + if c1 >= 0.0 { root } else { -root });
            if q.abs() > 1e-18 {
                push_pt((q / c2) as f32);
                push_pt((c0 / q) as f32);
            } else {
                push_pt(((-c1 - root) / (2.0 * c2)) as f32);
                push_pt(((-c1 + root) / (2.0 * c2)) as f32);
            }
        }
    };

    push_quad(diff_la, 2.0 * lp, pp, scale_q);
    let d64 = f64::from(dist_goal);
    let d_in = d64 - 1e-4;
    if d_in >= 0.0 {
        let c0_in = pp - d_in * d_in;
        push_quad(diff_la, 2.0 * (lp - a64 * d_in), c0_in, scale_q);
        push_quad(diff_la, 2.0 * (lp + a64 * d_in), c0_in, scale_q);
    }
    let d_out = d64 + 1e-4;
    push_quad(
        diff_la,
        2.0 * (lp + a64 * d_out),
        pp - d_out * d_out,
        scale_q,
    );

    pts[n_pts] = max_stretch;
    n_pts += 1;

    // Deterministic insertion sort ascending so we bisect the smallest feasible stretch bracket.
    for i in 1..n_pts {
        let key = pts[i];
        let mut j = i;
        while j > 0 && pts[j - 1] > key {
            pts[j] = pts[j - 1];
            j -= 1;
        }
        pts[j] = key;
    }

    let bisect_first_reachable = |mut lo_s: f32, mut hi_s: f32, mut best_r: CompositeReach| {
        for _ in 0..24 {
            let mid_s = 0.5 * (lo_s + hi_s);
            let rm = eval_at_s(mid_s);
            if rm.reachable {
                hi_s = mid_s;
                best_r = rm;
            } else {
                lo_s = mid_s;
            }
        }
        best_r
    };

    let mut best_unreach = at_one;
    for i in 0..n_pts - 1 {
        let lo_s = pts[i];
        let hi_s = pts[i + 1];
        if hi_s <= lo_s {
            continue;
        }
        let mid_s = 0.5 * (lo_s + hi_s);
        let r_mid = eval_at_s(mid_s);
        if r_mid.reachable {
            return bisect_first_reachable(lo_s, mid_s, r_mid);
        }
        if r_mid.reach_gap + 1e-7 < best_unreach.reach_gap {
            best_unreach = r_mid;
        }
        let r_hi = eval_at_s(hi_s);
        if r_hi.reachable {
            return bisect_first_reachable(mid_s, hi_s, r_hi);
        }
        if r_hi.reach_gap + 1e-7 < best_unreach.reach_gap {
            best_unreach = r_hi;
        }
    }
    best_unreach
}

/// Solves a rigid composite 2-bone chain `(root -> mid -> mid + R_mid * link)` directly in model
/// space without dividing `link` by `model[mid].scale`, using cancellation-free `f64` law of
/// cosines so large offsets and tiny non-uniform bone scales stay accurate and overflow-free.
fn solve_composite_chain(
    skeleton: &Skeleton,
    trial: &mut LocalPose,
    fk: &mut ModelPose,
    chain: (usize, usize, usize),
    link: Vec3,
    goal_pos: Vec3,
    pole_model: Vec3,
) {
    let (root, mid, _) = chain;
    let p_root = fk.bones[root].translation;
    let p_mid = fk.bones[mid].translation;
    let len_a = vec3_len(p_mid - p_root);
    let len_b = vec3_len(link);
    if len_a < 1e-4 || len_b < 1e-4 {
        return;
    }

    let cur_tip = p_mid + quat_rotate_vec3(fk.bones[mid].rotation, link);
    let to_target = goal_pos - p_root;
    let raw_dist = vec3_len(to_target);
    let dir = try_normalize_vec3(to_target)
        .or_else(|| try_normalize_vec3(cur_tip - p_root))
        .unwrap_or(Vec3::NEG_Y);

    let min_reach = (len_a - len_b).abs() + 1e-4;
    let max_rigid = dmath::max(min_reach, (len_a + len_b) - 1e-4);
    let reach_d = dmath::clamp(raw_dist, min_reach, max_rigid);

    let la64 = f64::from(len_a);
    let lb64 = f64::from(len_b);
    let rd64 = f64::from(reach_d);
    let cos_alpha64 = dmath::clamp_f64(
        ((rd64 - lb64) * (rd64 + lb64) + la64 * la64) / (2.0 * la64 * rd64),
        -1.0,
        1.0,
    );
    let sin_alpha64 = dmath::max_f64(0.0, 1.0 - cos_alpha64 * cos_alpha64).sqrt();
    let cos_alpha = cos_alpha64 as f32;
    let sin_alpha = sin_alpha64 as f32;

    let perpendicular = |v: Vec3| {
        if !v.is_finite() {
            return None;
        }
        let peak = dmath::max(v.x.abs(), dmath::max(v.y.abs(), v.z.abs()));
        let v = if peak > 1e18 { v / (peak / 1024.0) } else { v };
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
        try_normalize_vec3(vec3_cross(cross, dir))
    };
    let pole_perp = perpendicular(pole_model - p_root)
        .or_else(|| perpendicular(p_mid - p_root))
        .or_else(|| try_normalize_vec3(vec3_cross(dir, Vec3::Y)))
        .or_else(|| try_normalize_vec3(vec3_cross(dir, Vec3::X)))
        .unwrap_or(Vec3::Z);

    let solved_mid = p_root + (dir * cos_alpha + pole_perp * sin_alpha) * len_a;
    let solved_end = p_root + dir * reach_d;

    // 1. Rotate `root` so `root -> mid` aligns with `root -> solved_mid`.
    let cur_u = try_normalize_vec3(p_mid - p_root).unwrap_or(dir);
    let des_u = try_normalize_vec3(solved_mid - p_root).unwrap_or(dir);
    let dq_root = quat_from_rotation_arc(cur_u, des_u);
    let root_model_rot_des = normalize4(quat_mul(dq_root, fk.bones[root].rotation));
    let root_parent_rot = skeleton.bones()[root]
        .parent
        .map_or(Quat::IDENTITY, |pi| fk.bones[pi as usize].rotation);
    trial.bones[root].rotation = canon_quat(normalize4(quat_mul(
        quat_conjugate(root_parent_rot),
        root_model_rot_des,
    )));
    skeleton.eval_model_pose(trial, fk);

    // 2. Rotate `mid` so `R_mid * link` aligns with `mid -> solved_end`.
    let p_mid_after = fk.bones[mid].translation;
    let cur_l = try_normalize_vec3(quat_rotate_vec3(fk.bones[mid].rotation, link)).unwrap_or(dir);
    let des_l = try_normalize_vec3(solved_end - p_mid_after).unwrap_or(dir);
    let dq_mid = quat_from_rotation_arc(cur_l, des_l);
    let mid_model_rot_des = normalize4(quat_mul(dq_mid, fk.bones[mid].rotation));
    trial.bones[mid].rotation = canon_quat(normalize4(quat_mul(
        quat_conjugate(fk.bones[root].rotation),
        mid_model_rot_des,
    )));
}

#[derive(Clone, Copy)]
struct ScalarProbe {
    r: f32,
    psi: f32,
    q: Quat,
    tw: bool,
    sw_ex: f32,
    reach: CompositeReach,
    hint: f32,
}

fn scalar_probe_beats(cand: &ScalarProbe, prev: &ScalarProbe) -> bool {
    let ok_c = cand.sw_ex <= 1e-5;
    let ok_p = prev.sw_ex <= 1e-5;
    if ok_c != ok_p {
        return ok_c;
    }
    if !ok_c && (cand.sw_ex - prev.sw_ex).abs() > 1e-5 {
        return cand.sw_ex < prev.sw_ex;
    }
    if cand.reach.reachable != prev.reach.reachable {
        return cand.reach.reachable;
    }
    if !cand.reach.reachable && (cand.reach.reach_gap - prev.reach.reach_gap).abs() > 1e-7 {
        return cand.reach.reach_gap < prev.reach.reach_gap;
    }
    if (cand.reach.needed - prev.reach.needed).abs() > 1e-6 {
        return cand.reach.needed < prev.reach.needed;
    }
    cand.hint + 1e-6 < prev.hint
}

struct SwingCandidate {
    trial: LocalPose,
    fk: ModelPose,
    result: SocketIkResult,
    swing_angle_rad: f32,
    pref_angle_err: f32,
    q_rel: Quat,
}

fn swing_candidate_beats(
    cand: &SwingCandidate,
    prev: &SwingCandidate,
    max_rad: f32,
    enforce_strict_unreach: bool,
) -> bool {
    let tol_sw = 1e-5;
    let ex_c = dmath::max(0.0, cand.swing_angle_rad - max_rad);
    let ex_p = dmath::max(0.0, prev.swing_angle_rad - max_rad);
    let ok_c = ex_c <= tol_sw;
    let ok_p = ex_p <= tol_sw;
    if ok_c && !ok_p {
        return true;
    }
    if !ok_c && ok_p {
        return false;
    }
    if !ok_c && !ok_p && (ex_c - ex_p).abs() > 1e-5 {
        return ex_c < ex_p;
    }
    if !cand.result.reach_limited && prev.result.reach_limited {
        return true;
    }
    if cand.result.reach_limited && !prev.result.reach_limited {
        return false;
    }
    let strict_c = ex_c == 0.0;
    let strict_p = ex_p == 0.0;
    if (enforce_strict_unreach || !cand.result.reach_limited) && strict_c != strict_p {
        return strict_c;
    }
    if cand.result.position_error + 1e-5 < prev.result.position_error {
        return true;
    }
    if prev.result.position_error + 1e-5 < cand.result.position_error {
        return false;
    }
    if cand.result.stretch_error + 1e-5 < prev.result.stretch_error {
        return true;
    }
    if prev.result.stretch_error + 1e-5 < cand.result.stretch_error {
        return false;
    }
    if strict_c != strict_p {
        return strict_c;
    }
    if cand.pref_angle_err + 1e-5 < prev.pref_angle_err {
        return true;
    }
    if prev.pref_angle_err + 1e-5 < cand.pref_angle_err {
        return false;
    }
    cand.swing_angle_rad + 1e-6 < prev.swing_angle_rad
        || ((cand.swing_angle_rad - prev.swing_angle_rad).abs() <= 1e-6
            && cand.result.position_error < prev.result.position_error)
}

/// Fit a rigid socket onto a target contact while bounding the end bone's swing angle relative to
/// the incoming second link (`model[end].translation - model[mid].translation`).
///
/// Policy-free opt-in counterpart to [`solve_two_bone_socket_ik`]: the caller supplies both
/// [`EndSwingLimit::axis_local`] and [`EndSwingLimit::max_angle_rad`] in `[0, π]`, with no
/// built-in anatomical rules. Pass a `model` pose evaluated from `local` via
/// [`Skeleton::eval_model_pose`].
///
/// - **Preserves swing-feasible poses bit-identically:** first evaluates the standard
///   [`solve_two_bone_socket_ik`] solution. When its achieved swing angle already satisfies
///   `swing_angle_rad <= swing_limit.max_angle_rad` (even when `solve_two_bone_socket_ik` reports
///   `reach_limited == true`), commits it unchanged and returns `swing_limited = false`.
/// - **Cone-bounded composite-link fitting:** when the preferred orientation violates the cone,
///   searches for an end-bone orientation inside [`EndSwingLimit`] (and [`WristTwistLimit`], when
///   authored) that retains the requested contact point, `pole_model` bend plane, and bone lengths
///   (`max_stretch`) while minimizing deviation from the weighted preferred orientation. In exact
///   arithmetic, the model-space angle between `model[end].rotation * axis_local` and the incoming
///   forearm `model[mid].rotation * (model[mid].scale * local[end].translation)` equals the
///   `mid`-local angle between `normalize(model[mid].scale * local[end].translation)` and
///   `local[end].rotation * axis_local`; an inward safety margin scaled to `f32` translation
///   quantization (`max(4e-6, atan2(2 * max_arm_coord * f32::EPSILON, b))`) keeps post-FK
///   `measure_swing_model` inside `max_angle_rad` even far from the origin whenever `max_angle_rad`
///   exceeds that `f32` angular quantization floor (clamping to `0.0` local swing below it). Each
///   candidate solves the rigid composite link `(reach.needed * lower + q_rel * offset)` (where
///   `lower = model[mid].scale * local[end].translation`) directly in model space via
///   cancellation-free `f64` law of cosines (avoiding `/ scale_mid` overflows), combining
///   zero-swing and baseline-projected fixed-point refinement with interior-reach probing,
///   reach/stretch-boundary bisection, and a deterministic multi-radius × 16-azimuth scalar scan
///   with 2D coordinate refinement (plus axial twist-offset seeds under non-collinear
///   [`WristTwistLimit`]) when needed.
/// - **Weights (`pos_weight`, `rot_weight`):**
///   - When `pos_weight == 0.0 && rot_weight == 0.0`, writes neither `local` nor `model` and
///     reports the untouched pose's `swing_angle_rad`, `swing_limited`, `socket.twist_limited`,
///     and `socket.reach_limited`.
///   - When `pos_weight == 0.0 && rot_weight > 0.0`, leaves `root` and `mid` untouched, projects
///     only `local[end].rotation` into `(EndSwingLimit, WristTwistLimit)` toward the weighted
///     preferred orientation, and sets `socket.reach_limited` from the full-weight cone-bounded
///     reachability check.
///   - For partial `pos_weight ∈ (0, 1)`, smoothly blends the supporting joints toward the
///     full-weight cone-feasible pose while enforcing `(EndSwingLimit, WristTwistLimit)` on the
///     end bone and pinning `socket.reach_limited` to the full-weight reachability check.
/// - **Honest diagnostics & atomic errors:** reports `swing_angle_rad`, `swing_limited`,
///   `socket.twist_limited`, `socket.reach_limited`, and remaining `socket.position_error`
///   whenever the target lies outside the cone-constrained reach or non-collinear twist/swing
///   limits conflict (keeping [`WristTwistLimit`] hard and reporting the resulting
///   `swing_angle_rad` honestly). Invalid inputs or post-solve pose bound overflows return
///   `E-ANIM` atomically without modifying `local` or `model`.
pub fn solve_two_bone_socket_swing_ik(
    skeleton: &Skeleton,
    local: &mut LocalPose,
    model: &mut ModelPose,
    end_bone_idx: usize,
    target: &SocketIkTarget,
    swing_limit: EndSwingLimit,
) -> Result<SocketSwingIkResult, Error> {
    const SOLVER: &str = "solve_two_bone_socket_swing_ik";
    check_poses(SOLVER, skeleton, local, model)?;
    let chain = resolve_chain(SOLVER, skeleton, end_bone_idx)?;
    let (root, mid, end) = chain;
    let t = target
        .validated()
        .map_err(|e| anim_err(format!("{SOLVER}: end bone {end}: {}", e.message)))?;
    let sw = swing_limit
        .validated()
        .map_err(|e| anim_err(format!("{SOLVER}: end bone {end}: {}", e.message)))?;
    for (kind, pose) in [("local", &local.bones), ("model", &model.bones)] {
        for (i, &bone) in pose.iter().enumerate() {
            check_transform(bone)
                .map_err(|e| anim_err(format!("{SOLVER}: {kind} bone {i}: {}", e.message)))?;
        }
    }
    let prepared = prepare_chain(SOLVER, model, chain, &t)?;
    let PreparedChain {
        p,
        a,
        b,
        offset,
        lo,
        hi,
        rot_pref,
        ..
    } = prepared;
    let goal = t.target_model;
    let scale_mid = model.bones[mid].scale;
    let lower = scale_mid * local.bones[end].translation;
    let f_mid = normalize64([f64::from(lower.x), f64::from(lower.y), f64::from(lower.z)])
        .ok_or_else(|| anim_err(format!("{SOLVER}: degenerate lower link at end bone {end}")))?;
    let pole_in_mid = quat_rotate_vec3(quat_conjugate(model.bones[mid].rotation), t.pole_model - p);
    let fallback_axis = normalize64([
        f64::from(pole_in_mid.x),
        f64::from(pole_in_mid.y),
        f64::from(pole_in_mid.z),
    ])
    .unwrap_or([1.0, 0.0, 0.0]);
    let max_arm_coord = dmath::max(
        dmath::max(p.x.abs(), dmath::max(p.y.abs(), p.z.abs())),
        dmath::max(
            model.bones[mid].translation.x.abs(),
            dmath::max(
                model.bones[mid].translation.y.abs(),
                model.bones[mid].translation.z.abs(),
            ),
        ),
    ) + (a + b) * t.max_stretch;
    let swing_margin = dmath::max(4e-6, dmath::atan2(2.0 * max_arm_coord * f32::EPSILON, b));

    let make_socket_report =
        |pose: &ModelPose, stretch: f32, twist_limited: bool, reach_limited: bool| {
            let achieved = pose.bones[end];
            let mut socket = Trs::compose(achieved, t.socket_local).canonicalized();
            socket.scale = Vec3::ONE;
            SocketIkResult {
                reachable_socket: socket,
                position_error: canon_f32(vec3_len(goal.translation - socket.translation)),
                angle_error_rad: canon_f32(angle_error(socket.rotation, goal.rotation)),
                stretch_error: canon_f32(stretch),
                reach_limited,
                twist_limited,
            }
        };

    if t.pos_weight == 0.0 && t.rot_weight == 0.0 {
        let twist_limited = t
            .twist_limit
            .is_some_and(|l| limit_twist(local.bones[end].rotation, l).1);
        let achieved = model.bones[end];
        let dist = vec3_len(goal.translation - quat_rotate_vec3(achieved.rotation, offset) - p);
        let reach_limited = dist < lo || dist > hi;
        let swing_angle_rad = measure_swing_model(model, mid, end, sw.axis_local);
        return Ok(SocketSwingIkResult {
            socket: make_socket_report(model, 0.0, twist_limited, reach_limited),
            swing_angle_rad,
            swing_limited: swing_angle_rad > sw.max_angle_rad,
        });
    }

    // 1. Evaluate the standard fixed-orientation socket solution first; keep already-feasible
    //    poses bit-identical to `solve_two_bone_socket_ik`.
    let mut base_local = local.clone();
    let mut base_model = model.clone();
    let base_res = solve_socket_inner(
        SOLVER,
        skeleton,
        &mut base_local,
        &mut base_model,
        end,
        &t,
        false,
    )?;
    let base_swing = measure_swing_model(&base_model, mid, end, sw.axis_local);
    if base_swing <= sw.max_angle_rad {
        for h in [root, mid, end] {
            local.bones[h] = base_local.bones[h];
        }
        model.bones.copy_from_slice(&base_model.bones);
        return Ok(SocketSwingIkResult {
            socket: base_res,
            swing_angle_rad: base_swing,
            swing_limited: false,
        });
    }

    let dist_goal = vec3_len(goal.translation - p);
    let reach_of = |q_rel: Quat| -> CompositeReach {
        let palm = quat_rotate_vec3(q_rel, offset);
        composite_reach_params(a, lower, palm, dist_goal, t.max_stretch)
    };

    let eval_composite_full = |q_rel: Quat, twist_hit: bool| -> Result<SwingCandidate, Error> {
        let q_rel = canon_quat(normalize4(q_rel));
        let mut trial = local.clone();
        let mut fk = model.clone();
        let palm = quat_rotate_vec3(q_rel, offset);
        let reach = composite_reach_params(a, lower, palm, dist_goal, t.max_stretch);
        let mut link_limited = !reach.reachable;

        trial.bones[end].rotation = q_rel;
        let stretched_mid_t = if reach.needed > 1.0 {
            canon_vec3(local.bones[mid].translation * reach.needed)
        } else {
            local.bones[mid].translation
        };
        let stretched_end_t = if reach.needed > 1.0 {
            canon_vec3(local.bones[end].translation * reach.needed)
        } else {
            local.bones[end].translation
        };
        let link = scale_mid * stretched_end_t + palm;
        let mut solved_composite = false;
        if reach.link_len >= 1e-4 && vec3_len(link) >= 1e-4 {
            let mut valid_upper = true;
            if reach.needed > 1.0 {
                trial.bones[mid].translation = stretched_mid_t;
                trial.bones[end].translation = stretched_end_t;
                skeleton.eval_model_pose(&trial, &mut fk);
                valid_upper =
                    vec3_len(fk.bones[mid].translation - fk.bones[root].translation) >= 1e-4;
                if !valid_upper {
                    trial.bones[mid].translation = local.bones[mid].translation;
                    trial.bones[end].translation = local.bones[end].translation;
                    fk.bones.copy_from_slice(&model.bones);
                }
            }
            if valid_upper {
                solve_composite_chain(
                    skeleton,
                    &mut trial,
                    &mut fk,
                    chain,
                    link,
                    goal.translation,
                    t.pole_model,
                );
                solved_composite = true;
            }
        }
        if !solved_composite {
            link_limited = true;
            // Offset cancels the lower link (`link_len < 1e-4`, including after `f32` quantization)
            // even after stretch; keep `trial` unstretched matching `fk` so `solve_point` applies
            // `max_stretch` at most once and uniformly across both segments, reporting honest
            // residuals + `reach_limited = true`.
            solve_point(
                skeleton,
                &mut trial,
                &mut fk,
                end,
                goal.translation,
                t.pole_model,
                1.0,
                t.max_stretch,
                1e-4,
            )?;
            trial.bones[mid].translation = canon_vec3(trial.bones[mid].translation);
            trial.bones[end].translation = canon_vec3(trial.bones[end].translation);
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
        let result = make_socket_report(&fk, stretch, twist_hit, link_limited);
        let swing_angle_rad = measure_swing_model(&fk, mid, end, sw.axis_local);
        let pref_angle_err = canon_f32(angle_error(fk.bones[end].rotation, rot_pref));
        Ok(SwingCandidate {
            trial,
            fk,
            result,
            swing_angle_rad,
            pref_angle_err,
            q_rel,
        })
    };

    let find_best_full = || -> Result<SwingCandidate, Error> {
        let enforce_strict_unreach = sw.max_angle_rad > swing_margin;
        let mut best: Option<SwingCandidate> = None;
        let consider = |best: &mut Option<SwingCandidate>, cand: SwingCandidate| -> bool {
            let replace = match best.as_ref() {
                None => true,
                Some(prev) => {
                    swing_candidate_beats(&cand, prev, sw.max_angle_rad, enforce_strict_unreach)
                }
            };
            if replace {
                *best = Some(cand);
            }
            replace
        };

        let refine_from = |best: &mut Option<SwingCandidate>,
                           seed_q: Quat,
                           seed_tw: bool,
                           max_iters: usize|
         -> Result<(), Error> {
            let cur = eval_composite_full(seed_q, seed_tw)?;
            let mut cur_q = cur.q_rel;
            let mut cur_mid_rot = cur.fk.bones[mid].rotation;
            let mut cur_reach = !cur.result.reach_limited;
            consider(best, cur);
            for _ in 0..max_iters {
                let q_ideal =
                    canon_quat(normalize4(quat_mul(quat_conjugate(cur_mid_rot), rot_pref)));
                let (q_next, tw_next) = project_local_constraints(
                    q_ideal,
                    f_mid,
                    sw.axis_local,
                    sw.max_angle_rad,
                    swing_margin,
                    t.twist_limit,
                    fallback_axis,
                );
                if angle_error(q_next, cur_q) < 1e-6 {
                    break;
                }
                let cur_cr = reach_of(cur_q);
                let next_cr = reach_of(q_next);
                let bisect_require_rigid = if cur_reach
                    && cur_cr.needed <= 1.0
                    && (!next_cr.reachable || next_cr.needed > 1.0)
                {
                    Some(true)
                } else if cur_reach && !next_cr.reachable {
                    Some(false)
                } else {
                    None
                };
                if let Some(require_rigid) = bisect_require_rigid {
                    // Reaching the cone boundary lost arm reach (or required bone stretch):
                    // bisect along `cur_q -> q_next` to land on the closest reachable orientation
                    // inside the cone.
                    let (mut lo_l, mut hi_l) = (0.0_f32, 1.0_f32);
                    let mut best_q = cur_q;
                    let mut best_tw = tw_next;
                    for _ in 0..14 {
                        let mid_l = 0.5 * (lo_l + hi_l);
                        let (q_try, tw_try) = project_local_constraints(
                            slerp(cur_q, q_next, mid_l),
                            f_mid,
                            sw.axis_local,
                            sw.max_angle_rad,
                            swing_margin,
                            t.twist_limit,
                            fallback_axis,
                        );
                        let cr_try = reach_of(q_try);
                        if cr_try.reachable && (!require_rigid || cr_try.needed <= 1.0) {
                            lo_l = mid_l;
                            best_q = q_try;
                            best_tw = tw_try;
                        } else {
                            hi_l = mid_l;
                        }
                    }
                    let step_ang = angle_error(best_q, cur_q);
                    if step_ang >= 1e-6 {
                        let next = eval_composite_full(best_q, best_tw)?;
                        cur_q = next.q_rel;
                        cur_mid_rot = next.fk.bones[mid].rotation;
                        cur_reach = !next.result.reach_limited;
                        consider(best, next);
                    }
                    if step_ang < 1e-4 {
                        break;
                    }
                    continue;
                }
                if !cur_reach && !next_cr.reachable && angle_error(cur_q, q_next) > 0.1 {
                    let mut found_interior = None;
                    for lambda in [0.5_f32, 0.25, 0.75] {
                        let (q_try, tw_try) = project_local_constraints(
                            slerp(cur_q, q_next, lambda),
                            f_mid,
                            sw.axis_local,
                            sw.max_angle_rad,
                            swing_margin,
                            t.twist_limit,
                            fallback_axis,
                        );
                        if reach_of(q_try).reachable {
                            found_interior = Some((q_try, tw_try));
                            break;
                        }
                    }
                    if let Some((q_in, tw_in)) = found_interior {
                        let next = eval_composite_full(q_in, tw_in)?;
                        cur_q = next.q_rel;
                        cur_mid_rot = next.fk.bones[mid].rotation;
                        cur_reach = !next.result.reach_limited;
                        consider(best, next);
                        continue;
                    }
                }
                let next = eval_composite_full(q_next, tw_next)?;
                cur_q = next.q_rel;
                cur_mid_rot = next.fk.bones[mid].rotation;
                cur_reach = !next.result.reach_limited;
                consider(best, next);
            }
            Ok(())
        };

        // Seed A: zero-swing straight-link alignment (closest twist to `rot_pref`).
        let q_zero_raw = canon_quat(normalize4(quat_mul(
            quat_conjugate(model.bones[mid].rotation),
            rot_pref,
        )));
        let (q_zero, tw_zero) = project_local_constraints(
            q_zero_raw,
            f_mid,
            sw.axis_local,
            0.0,
            0.0,
            t.twist_limit,
            fallback_axis,
        );
        refine_from(&mut best, q_zero, tw_zero, 12)?;

        // Seed B: project the unconstrained full-weight baseline into `(EndSwingLimit, WristTwistLimit)`.
        let base_full_mid_rot = if t.pos_weight >= 1.0 {
            base_model.bones[mid].rotation
        } else {
            let mut fl = local.clone();
            let mut fm = model.clone();
            let mut tf = t;
            tf.pos_weight = 1.0;
            solve_socket_inner(SOLVER, skeleton, &mut fl, &mut fm, end, &tf, false)?;
            fm.bones[mid].rotation
        };
        let q_base_ideal = canon_quat(normalize4(quat_mul(
            quat_conjugate(base_full_mid_rot),
            rot_pref,
        )));
        let (q_base_proj, tw_base_proj) = project_local_constraints(
            q_base_ideal,
            f_mid,
            sw.axis_local,
            sw.max_angle_rad,
            swing_margin,
            t.twist_limit,
            fallback_axis,
        );
        refine_from(&mut best, q_base_proj, tw_base_proj, 12)?;

        // Seed C: when Seeds A & B are still reach-limited, off-target, or stretched (e.g. wide
        // cones `max_angle_rad > π/2` where peak reach lies strictly inside the cone, or narrow
        // sideways-offset azimuth windows), run a cheap zero-FK multi-radius × 16-azimuth scalar
        // pre-search plus 2D `(radius, azimuth)` coordinate refinement before committing FK.
        let need_cone_scan = best.as_ref().is_none_or(|c| {
            c.result.reach_limited
                || c.result.position_error > 1e-4
                || c.result.stretch_error > 1e-4
        });
        if need_cone_scan && sw.max_angle_rad > 1e-4 && vec3_len(offset) >= 1e-6 {
            let e1 = perp_unit64(f_mid, fallback_axis)
                .or_else(|| perp_unit64(f_mid, [1.0, 0.0, 0.0]))
                .or_else(|| perp_unit64(f_mid, [0.0, 1.0, 0.0]))
                .unwrap_or([0.0, 0.0, 1.0]);
            let e2 = normalize64(cross64(f_mid, e1)).unwrap_or([0.0, 0.0, 1.0]);
            let tilt_angle = dmath::max(0.0, sw.max_angle_rad - swing_margin);
            let f_mid_vec = Vec3::new(f_mid[0] as f32, f_mid[1] as f32, f_mid[2] as f32);

            let eval_scalar_base = |q_base: Quat, r: f32, psi: f32| -> Option<ScalarProbe> {
                let (sp, cp) = dmath::sin_cos(psi);
                let tilt_axis = try_normalize_vec3(Vec3::new(
                    (f64::from(cp) * e1[0] + f64::from(sp) * e2[0]) as f32,
                    (f64::from(cp) * e1[1] + f64::from(sp) * e2[1]) as f32,
                    (f64::from(cp) * e1[2] + f64::from(sp) * e2[2]) as f32,
                ))?;
                let dq = normalize4(quat_from_axis_angle(tilt_axis, r));
                let q_seed = canon_quat(normalize4(quat_mul(dq, q_base)));
                let (q_proj, tw_proj) = project_local_constraints(
                    q_seed,
                    f_mid,
                    sw.axis_local,
                    sw.max_angle_rad,
                    swing_margin,
                    t.twist_limit,
                    fallback_axis,
                );
                let sw_ex = dmath::max(
                    0.0,
                    measure_swing_local(q_proj, f_mid, sw.axis_local) - sw.max_angle_rad,
                );
                let reach = reach_of(q_proj);
                let hint = angle_error(q_proj, q_base_proj);
                Some(ScalarProbe {
                    r,
                    psi,
                    q: q_proj,
                    tw: tw_proj,
                    sw_ex,
                    reach,
                    hint,
                })
            };

            let mut radii = [0.0_f32; 7];
            let mut n_radii = 0usize;
            for frac in [0.25_f32, 0.5, 0.75, 1.0] {
                radii[n_radii] = tilt_angle * frac;
                n_radii += 1;
            }
            if core::f32::consts::FRAC_PI_2 < tilt_angle {
                radii[n_radii] = core::f32::consts::FRAC_PI_2;
                n_radii += 1;
            }
            let alpha = measure_swing_between_f64(
                [
                    f64::from(sw.axis_local.x),
                    f64::from(sw.axis_local.y),
                    f64::from(sw.axis_local.z),
                ],
                [
                    f64::from(offset.x),
                    f64::from(offset.y),
                    f64::from(offset.z),
                ],
            );
            for special in [alpha, PI - alpha] {
                if special > 1e-4 && special < tilt_angle {
                    radii[n_radii] = special;
                    n_radii += 1;
                }
            }

            let step_psi = core::f32::consts::FRAC_PI_8;
            let scan_from_base = |q_base: Quat| -> Option<ScalarProbe> {
                let mut best_probe: Option<ScalarProbe> = None;
                for &r in &radii[..n_radii] {
                    for k in 0..16usize {
                        let psi = (k as f32) * step_psi;
                        if let Some(probe) = eval_scalar_base(q_base, r, psi)
                            && best_probe
                                .as_ref()
                                .is_none_or(|p| scalar_probe_beats(&probe, p))
                        {
                            best_probe = Some(probe);
                        }
                    }
                }
                let mut cur_p = best_probe?;
                if cur_p.sw_ex > 1e-5 || !cur_p.reach.reachable || cur_p.reach.needed > 1.0 {
                    let mut dr = 0.25 * tilt_angle;
                    let mut dpsi = step_psi;
                    for _ in 0..12 {
                        let mut moved_psi = false;
                        for sgn in [-1.0_f32, 1.0] {
                            let psi_try = wrap(cur_p.psi + sgn * dpsi, -PI, PI);
                            if let Some(cand) = eval_scalar_base(q_base, cur_p.r, psi_try)
                                && scalar_probe_beats(&cand, &cur_p)
                            {
                                cur_p = cand;
                                moved_psi = true;
                            }
                        }
                        if !moved_psi {
                            dpsi *= 0.5;
                        }

                        let mut moved_r = false;
                        for sgn in [-1.0_f32, 1.0] {
                            let r_try = dmath::clamp(cur_p.r + sgn * dr, 0.0, tilt_angle);
                            if (r_try - cur_p.r).abs() > 1e-6
                                && let Some(cand) = eval_scalar_base(q_base, r_try, cur_p.psi)
                                && scalar_probe_beats(&cand, &cur_p)
                            {
                                cur_p = cand;
                                moved_r = true;
                            }
                        }
                        if !moved_r {
                            dr *= 0.5;
                        }

                        if cur_p.sw_ex <= 1e-5 && cur_p.reach.reachable && cur_p.reach.needed <= 1.0
                        {
                            break;
                        }
                    }
                }
                Some(cur_p)
            };

            let mut best_scan = scan_from_base(q_zero);
            let non_collinear_twist = t
                .twist_limit
                .is_some_and(|tl| vec3_dot(tl.axis_local, sw.axis_local).abs() < 0.999);
            if non_collinear_twist
                && best_scan
                    .as_ref()
                    .is_none_or(|p| p.sw_ex > 1e-5 || !p.reach.reachable || p.reach.needed > 1.0)
            {
                let (q_zero_unconstrained, _) =
                    limit_swing_local(q_zero_raw, f_mid, sw.axis_local, 0.0, 0.0, fallback_axis);
                for tau in [
                    core::f32::consts::FRAC_PI_2,
                    -core::f32::consts::FRAC_PI_2,
                    PI - 0.02,
                ] {
                    let q_tau = canon_quat(normalize4(quat_mul(
                        quat_from_axis_angle(f_mid_vec, tau),
                        q_zero_unconstrained,
                    )));
                    if let Some(probe) = scan_from_base(q_tau)
                        && best_scan
                            .as_ref()
                            .is_none_or(|p| scalar_probe_beats(&probe, p))
                    {
                        best_scan = Some(probe);
                        if probe.sw_ex <= 1e-5 && probe.reach.reachable && probe.reach.needed <= 1.0
                        {
                            break;
                        }
                    }
                }
            }

            if let Some(cur_p) = best_scan {
                if cur_p.reach.reachable {
                    refine_from(&mut best, cur_p.q, cur_p.tw, 8)?;
                } else {
                    consider(&mut best, eval_composite_full(cur_p.q, cur_p.tw)?);
                }
            }
        }

        best.ok_or_else(|| anim_err(format!("{SOLVER}: failed to produce a swing-bounded pose")))
    };

    if t.pos_weight == 0.0 {
        let mut trial = local.clone();
        let mut fk = model.clone();
        let q_ideal = canon_quat(normalize4(quat_mul(
            quat_conjugate(model.bones[mid].rotation),
            rot_pref,
        )));
        let (q_proj, tw_hit) = project_local_constraints(
            q_ideal,
            f_mid,
            sw.axis_local,
            sw.max_angle_rad,
            swing_margin,
            t.twist_limit,
            fallback_axis,
        );
        trial.bones[end].rotation = q_proj;
        check_transform(trial.bones[end])?;
        skeleton.eval_model_pose(&trial, &mut fk);
        for &bone in &fk.bones {
            check_transform(bone)?;
        }
        let full_reach = find_best_full()?.result.reach_limited;
        let swing_angle_rad = measure_swing_model(&fk, mid, end, sw.axis_local);
        local.bones[end] = trial.bones[end];
        model.bones.copy_from_slice(&fk.bones);
        return Ok(SocketSwingIkResult {
            socket: make_socket_report(&fk, 0.0, tw_hit, full_reach),
            swing_angle_rad,
            swing_limited: true,
        });
    }

    let full = find_best_full()?;
    if t.pos_weight >= 1.0 {
        for h in [root, mid, end] {
            local.bones[h] = full.trial.bones[h];
        }
        model.bones.copy_from_slice(&full.fk.bones);
        return Ok(SocketSwingIkResult {
            socket: full.result,
            swing_angle_rad: full.swing_angle_rad,
            swing_limited: true,
        });
    }

    // Partial `pos_weight ∈ (0, 1)`: blend supporting joints smoothly toward the full-weight
    // cone-feasible pose while keeping the end bone inside `(EndSwingLimit, WristTwistLimit)`
    // and pinning `reach_limited` to the full-weight reachability result.
    let mut trial = local.clone();
    let mut fk = model.clone();
    trial.bones[root].rotation = canon_quat(normalize4(slerp(
        local.bones[root].rotation,
        full.trial.bones[root].rotation,
        t.pos_weight,
    )));
    trial.bones[mid].rotation = canon_quat(normalize4(slerp(
        local.bones[mid].rotation,
        full.trial.bones[mid].rotation,
        t.pos_weight,
    )));
    trial.bones[mid].translation = canon_vec3(
        local.bones[mid]
            .translation
            .lerp(full.trial.bones[mid].translation, t.pos_weight),
    );
    trial.bones[end].translation = canon_vec3(
        local.bones[end]
            .translation
            .lerp(full.trial.bones[end].translation, t.pos_weight),
    );
    skeleton.eval_model_pose(&trial, &mut fk);

    let rot_w = slerp(rot_pref, full.fk.bones[end].rotation, t.pos_weight);
    let q_ideal_w = canon_quat(normalize4(quat_mul(
        quat_conjugate(fk.bones[mid].rotation),
        rot_w,
    )));
    let (q_w, tw_w) = project_local_constraints(
        q_ideal_w,
        f_mid,
        sw.axis_local,
        sw.max_angle_rad,
        swing_margin,
        t.twist_limit,
        fallback_axis,
    );
    trial.bones[end].rotation = q_w;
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
    let swing_angle_rad = measure_swing_model(&fk, mid, end, sw.axis_local);
    let result = make_socket_report(&fk, stretch, tw_w, full.result.reach_limited);
    for h in [root, mid, end] {
        local.bones[h] = trial.bones[h];
    }
    model.bones.copy_from_slice(&fk.bones);
    Ok(SocketSwingIkResult {
        socket: result,
        swing_angle_rad,
        swing_limited: true,
    })
}

#[cfg(test)]
mod swing_unit_tests {
    use super::*;

    fn mk_cand(
        swing_angle_rad: f32,
        position_error: f32,
        stretch_error: f32,
        reach_limited: bool,
    ) -> SwingCandidate {
        SwingCandidate {
            trial: LocalPose::default(),
            fk: ModelPose::default(),
            result: SocketIkResult {
                reachable_socket: Trs::IDENTITY,
                position_error,
                angle_error_rad: 0.0,
                stretch_error,
                reach_limited,
                twist_limited: false,
            },
            swing_angle_rad,
            pref_angle_err: 0.0,
            q_rel: Quat::IDENTITY,
        }
    }

    #[test]
    fn swing_candidate_beats_prioritizes_strict_cone_compliance_over_subtolerance_violation() {
        for (max_rad, enforce_strict_unreach) in [(0.35_f32, true), (1e-7_f32, false), (0.0, false)]
        {
            let strict = mk_cand(max_rad, 1.5e-5, 0.02, false);
            let subtol = mk_cand(max_rad + 8e-6, 0.0, 0.0, false);
            assert!(
                swing_candidate_beats(&strict, &subtol, max_rad, enforce_strict_unreach),
                "strict must beat subtol at max_rad={max_rad}"
            );
            assert!(
                !swing_candidate_beats(&subtol, &strict, max_rad, enforce_strict_unreach),
                "subtol must not beat strict at max_rad={max_rad}"
            );
        }

        // Unreachable cone above `swing_margin`: strict cone compliance still wins over sub-tol.
        let strict_unreach = mk_cand(0.35, 0.05, 0.0, true);
        let subtol_unreach = mk_cand(0.35 + 8e-6, 0.01, 0.0, true);
        assert!(swing_candidate_beats(
            &strict_unreach,
            &subtol_unreach,
            0.35,
            true
        ));
        assert!(!swing_candidate_beats(
            &subtol_unreach,
            &strict_unreach,
            0.35,
            true
        ));

        // Unreachable cone at or below `swing_margin` (`0.0` or `1e-7 <= 4e-6`): do not sacrifice
        // large position reach for 2e-7 rad FK rounding when `bound == 0.0`.
        for max_rad in [0.0_f32, 1e-7_f32] {
            let far_zero = mk_cand(0.0, 0.30, 0.0, true);
            let close_dust = mk_cand(2e-7, 0.02, 0.0, true);
            assert!(
                swing_candidate_beats(&close_dust, &far_zero, max_rad, false),
                "max_rad={max_rad}"
            );
            assert!(
                !swing_candidate_beats(&far_zero, &close_dust, max_rad, false),
                "max_rad={max_rad}"
            );
        }
    }

    #[test]
    fn composite_reach_params_covers_convex_disc_neg_two_island_and_near_linear_roots() {
        // Strictly convex `disc < 0` interior reach (`||lower|| > a`, `s = 1.0` and `1.5` both
        // infeasible while interior `s ∈ (1.12, 1.40)` is reachable).
        let r_convex = composite_reach_params(
            0.25,
            Vec3::new(0.0, -0.50, 0.0),
            Vec3::new(0.35, 0.425, 0.0),
            0.095,
            1.5,
        );
        assert!(r_convex.reachable, "r_convex: needed={}", r_convex.needed);
        assert!(
            r_convex.needed > 1.0 && r_convex.needed < 1.30,
            "expected minimal stretch in (1.0, 1.30), got {}",
            r_convex.needed
        );

        // Unreachable strictly convex `disc < 0` (`dist_goal = 0.0900` so even the `d_in` crossing
        // quadratic has `disc < 0`): exercises `s_stat ≈ 1.254145` directly, cutting `reach_gap`
        // to `< 0.001` vs `0.018` at `s = 1.0` and `0.0127` at `s = 1.5`.
        let r_convex_unreach = composite_reach_params(
            0.25,
            Vec3::new(0.0, -0.50, 0.0),
            Vec3::new(0.35, 0.425, 0.0),
            0.0900,
            1.5,
        );
        assert!(!r_convex_unreach.reachable);
        assert!(
            (r_convex_unreach.needed - 1.254_145).abs() < 1e-3,
            "expected s_stat ≈ 1.254145, got {}",
            r_convex_unreach.needed
        );
        assert!(
            r_convex_unreach.reach_gap < 0.001,
            "expected minimal reach_gap < 0.001 at s_stat, got {}",
            r_convex_unreach.reach_gap
        );

        // Two-island narrow stretch: `1.0`, `s_min = 1.2`, `s_stat ≈ 1.20012`, and `1.5` are ALL
        // infeasible while `[1.09, 1.11]` and `[1.29, 1.31]` are reachable; must pick first island.
        let r_island = composite_reach_params(
            0.01,
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.02, 1.2, 0.0),
            0.10,
            1.5,
        );
        assert!(r_island.reachable, "r_island: needed={}", r_island.needed);
        assert!(
            r_island.needed > 1.08 && r_island.needed < 1.12,
            "expected first island near 1.09, got {}",
            r_island.needed
        );

        // Near-threshold `ll ≈ a^2` (1 `f32` ULP above `a`, so `diff_la ≈ 1.2e-7 * scale_q > 1e-12`)
        // AND exact linear degenerate case (`lower_len == a`, `diff_la == 0.0`): both `s = 1.0`
        // and `s = 1.5` have `shortest ≈ 0.25 > 0.01`, while `s = 1.25` crosses `a * s == link_len`.
        let a = 0.50_f32;
        for (tag, lower_len) in [
            ("citardauq_near_linear", f32::from_bits(a.to_bits() + 1)),
            ("exact_linear_diff_zero", a),
        ] {
            let r_root = composite_reach_params(
                a,
                Vec3::new(0.0, -lower_len, 0.0),
                Vec3::new(0.0, 1.25, 0.0),
                0.01,
                1.5,
            );
            assert!(r_root.reachable, "{tag}: needed={}", r_root.needed);
            assert!(
                r_root.needed > 1.23 && r_root.needed < 1.26,
                "{tag}: expected crossing near 1.24, got needed={}",
                r_root.needed
            );
        }
    }
}
