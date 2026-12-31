//! Offline angular-motion telemetry over sampled [`MotionFrame`] streams.
//!
//! Position-based motion metrics (foot slip, bone translation jerk, and zig-zag
//! jitter) cannot catch an abrupt body or joint orientation snap when feet and
//! joint positions stay fixed. [`MotionAnalyzer::analyze_angular_motion`]
//! complements [`MotionAnalyzer::analyze`] and
//! [`MotionAnalyzer::analyze_joint_angles`] by reporting peak angular speed
//! (`rad/s`), peak angular velocity change (`rad/s`, full vector difference so
//! constant-speed direction reversals measure `2‖ω‖`), and peak angular
//! acceleration (`rad/s²`, exact for fixed-axis constant angular acceleration
//! below the `< π rad/step` Nyquist limit via midpoint spacing) across the
//! actor body plus caller-selected bones in both model (body-relative) and
//! world orientation frames.
//!
//! Threshold budgets belong to the caller.

use super::{MAX_POSE_COORD, MAX_POSE_SCALE, MIN_POSE_SCALE, MotionAnalyzer, MotionFrame, Trs};
use crate::{anim_err, skeleton::MAX_SKELETON_BONES, types::canon_f32};
use scrim_core::Error;
use scrim_math::{
    dmath,
    glam::{DQuat, DVec3, Quat},
    spatial::is_normalized4,
};

const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;

/// Scalar threshold `|dq.w| <= 1e-12` identifying an exact `180°` (`π` rad) half-turn
/// where `+u` and `-u` represent the identical `SO(3)` rotation.
///
/// This absorbs the `~1e-16` `f64` dot-product roundoff of composed `world_bones`
/// exact half-turns (while raw and un-renormalized rotated cardinal half-turns
/// `quat_mul(basis, half_axis)` cancel to exact `0.0` under pairwise reduction) without
/// collapsing any distinguishable `< 180°` `f32` rotation. Note that
/// `quat_from_rotation_*(PI)` / `180.0_f32.to_radians()` (`|w| ≈ 4.37e-8` because
/// `f32::consts::PI` rounds above true `π`) keeps its unique shortest-arc sign, as do
/// `Trs::compose` / `normalize4(quat_mul(basis, half_axis))` and rotated non-cardinal
/// half-turns whenever `f32` re-rounding shifts `|dq.w|` above `1e-12` (typically
/// `~1e-8..1e-7`).
const HALF_TURN_W_EPS: f64 = 1e-12;

/// Small-angle ratio cutoff below which `2 * atan(v / w) / v = 2 / w` to full `f64`
/// precision without `0 / 0` or subnormal cancellation.
const SMALL_SIN_RATIO: f64 = 1e-8;

/// Offending frame and peak value for a body-level angular metric.
///
/// Equal `f64`-ranked peaks retain the first occurrence in frame order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularPeakEvent {
    /// Zero-based index of the frame ending the measured step (`>= 1` for speed, `>= 2` for velocity change / acceleration).
    pub frame_index: usize,
    /// Peak value rounded to `f32` (`rad/s` for speed and velocity change, `rad/s²` for acceleration).
    pub value: f32,
}

/// Offending frame, bone index, and peak value for a bone-level angular metric.
///
/// Equal `f64`-ranked peaks retain the first occurrence in frame order, then caller `bones` input order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneAngularPeakEvent {
    /// Zero-based index of the frame ending the measured step (`>= 1` for speed, `>= 2` for velocity change / acceleration).
    pub frame_index: usize,
    /// Model-space bone index from the caller's `bones` slice.
    pub bone_index: usize,
    /// Peak value rounded to `f32` (`rad/s` for speed and velocity change, `rad/s²` for acceleration).
    pub value: f32,
}

/// Peak angular speed, vector velocity change, and acceleration for the actor body (`body_rot`).
///
/// Fields are `None` when insufficient frames exist (`< 2` for speed, `< 3` for velocity change
/// and acceleration). A measured zero returns `Some(0.0)` alongside its first evaluated event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyAngularSummary {
    /// Peak frame-to-frame shortest-arc angular speed (`rad/s`).
    pub peak_speed_rad_s: Option<f32>,
    /// Peak consecutive angular-velocity vector change `‖ω_i - ω_{i-1}‖` (`rad/s`).
    pub peak_vel_change_rad_s: Option<f32>,
    /// Peak midpoint-divided angular acceleration `‖ω_i - ω_{i-1}‖ / (0.5 * (dt_{i-1} + dt_i))` (`rad/s²`).
    pub peak_accel_rad_s2: Option<f32>,
    /// First frame achieving the `f64`-ranked [`Self::peak_speed_rad_s`].
    pub worst_speed: Option<AngularPeakEvent>,
    /// First frame achieving the `f64`-ranked [`Self::peak_vel_change_rad_s`].
    pub worst_vel_change: Option<AngularPeakEvent>,
    /// First frame achieving the `f64`-ranked [`Self::peak_accel_rad_s2`].
    pub worst_accel: Option<AngularPeakEvent>,
}

/// Peak angular speed, vector velocity change, and acceleration across selected bones.
///
/// Fields are `None` when `bones` is empty or insufficient frames exist (`< 2` for speed,
/// `< 3` for velocity change and acceleration). A measured zero returns `Some(0.0)` alongside
/// its first evaluated `(frame_index, bone_index)` event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoneAngularSummary {
    /// Peak frame-to-frame shortest-arc angular speed (`rad/s`).
    pub peak_speed_rad_s: Option<f32>,
    /// Peak consecutive angular-velocity vector change `‖ω_i - ω_{i-1}‖` (`rad/s`).
    pub peak_vel_change_rad_s: Option<f32>,
    /// Peak midpoint-divided angular acceleration `‖ω_i - ω_{i-1}‖ / (0.5 * (dt_{i-1} + dt_i))` (`rad/s²`).
    pub peak_accel_rad_s2: Option<f32>,
    /// First `(frame_index, bone_index)` achieving the `f64`-ranked [`Self::peak_speed_rad_s`].
    pub worst_speed: Option<BoneAngularPeakEvent>,
    /// First `(frame_index, bone_index)` achieving the `f64`-ranked [`Self::peak_vel_change_rad_s`].
    pub worst_vel_change: Option<BoneAngularPeakEvent>,
    /// First `(frame_index, bone_index)` achieving the `f64`-ranked [`Self::peak_accel_rad_s2`].
    pub worst_accel: Option<BoneAngularPeakEvent>,
}

/// Read-only angular-motion telemetry returned by [`MotionAnalyzer::analyze_angular_motion`].
///
/// Ranking uses `f64` before rounding reported peaks to `f32` (`-0.0` canonicalized to `+0.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AngularMotionReport {
    /// Total frames supplied.
    pub total_frames: usize,
    /// Number of consecutive frame pairs (`total_frames.saturating_sub(1)`).
    pub speed_steps: usize,
    /// Number of consecutive velocity-step pairs (`total_frames.saturating_sub(2)`).
    pub accel_steps: usize,
    /// Actor world orientation (`MotionFrame::body_rot`).
    pub body: BodyAngularSummary,
    /// Selected bones in body-relative model orientation (`MotionFrame::model_bones[b].rotation`).
    pub model_bones: BoneAngularSummary,
    /// Selected bones in world orientation (`body_rot * model_bones[b].rotation`).
    pub world_bones: BoneAngularSummary,
}

#[derive(Clone, Copy)]
struct StepOmega {
    omega: DVec3,
    speed: f64,
    is_half_turn: bool,
}

struct BodyPeakTracker {
    best_speed: f64,
    best_dv: f64,
    best_accel: f64,
    summary: BodyAngularSummary,
}

impl BodyPeakTracker {
    fn new() -> Self {
        Self {
            best_speed: -1.0,
            best_dv: -1.0,
            best_accel: -1.0,
            summary: BodyAngularSummary::default(),
        }
    }

    fn observe_speed(&mut self, frame_index: usize, speed: f64) {
        if speed > self.best_speed {
            self.best_speed = speed;
            let value = canon_f32(speed as f32);
            self.summary.peak_speed_rad_s = Some(value);
            self.summary.worst_speed = Some(AngularPeakEvent { frame_index, value });
        }
    }

    fn observe_change(&mut self, frame_index: usize, dv: f64, accel: f64) {
        if dv > self.best_dv {
            self.best_dv = dv;
            let value = canon_f32(dv as f32);
            self.summary.peak_vel_change_rad_s = Some(value);
            self.summary.worst_vel_change = Some(AngularPeakEvent { frame_index, value });
        }
        if accel > self.best_accel {
            self.best_accel = accel;
            let value = canon_f32(accel as f32);
            self.summary.peak_accel_rad_s2 = Some(value);
            self.summary.worst_accel = Some(AngularPeakEvent { frame_index, value });
        }
    }
}

struct BonePeakTracker {
    best_speed: f64,
    best_dv: f64,
    best_accel: f64,
    summary: BoneAngularSummary,
}

impl BonePeakTracker {
    fn new() -> Self {
        Self {
            best_speed: -1.0,
            best_dv: -1.0,
            best_accel: -1.0,
            summary: BoneAngularSummary::default(),
        }
    }

    fn observe_speed(&mut self, frame_index: usize, bone_index: usize, speed: f64) {
        if speed > self.best_speed {
            self.best_speed = speed;
            let value = canon_f32(speed as f32);
            self.summary.peak_speed_rad_s = Some(value);
            self.summary.worst_speed = Some(BoneAngularPeakEvent {
                frame_index,
                bone_index,
                value,
            });
        }
    }

    fn observe_change(&mut self, frame_index: usize, bone_index: usize, dv: f64, accel: f64) {
        if dv > self.best_dv {
            self.best_dv = dv;
            let value = canon_f32(dv as f32);
            self.summary.peak_vel_change_rad_s = Some(value);
            self.summary.worst_vel_change = Some(BoneAngularPeakEvent {
                frame_index,
                bone_index,
                value,
            });
        }
        if accel > self.best_accel {
            self.best_accel = accel;
            let value = canon_f32(accel as f32);
            self.summary.peak_accel_rad_s2 = Some(value);
            self.summary.worst_accel = Some(BoneAngularPeakEvent {
                frame_index,
                bone_index,
                value,
            });
        }
    }
}

#[inline]
fn canon_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Deterministic first-quadrant `atan2(y, x)` in `f64` for `y >= 0.0`, `x >= 0.0`
/// (with `y > 0.0 || x > 0.0`), using pure IEEE-754 arithmetic and zero platform `libm`.
fn atan2_nonneg_f64(y: f64, x: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        return FRAC_PI_2;
    }
    let (r, flip) = if y > x { (x / y, true) } else { (y / x, false) };
    let mut t = r;
    for _ in 0..2 {
        t /= 1.0 + (1.0 + t * t).sqrt();
    }
    let t2 = t * t;
    let (mut sum, mut term) = (0.0, t);
    for n in 0..14 {
        sum += term / f64::from(2 * n + 1);
        term *= -t2;
    }
    let a = sum * 4.0;
    if flip { FRAC_PI_2 - a } else { a }
}

/// Canonicalizes a validated unit `Quat` onto a single double-cover hemisphere in `f64`
/// before normalization so `q` and `-q` produce bit-identical `DQuat` values.
fn canonical_unit_dquat(q: Quat) -> DQuat {
    let neg = [q.w, q.x, q.y, q.z]
        .into_iter()
        .find(|v| *v != 0.0)
        .is_some_and(|v| v < 0.0);
    let q = if neg { -q } else { q };
    let x = f64::from(canon_f32(q.x));
    let y = f64::from(canon_f32(q.y));
    let z = f64::from(canon_f32(q.z));
    let w = f64::from(canon_f32(q.w));
    let len = ((x * x + y * y) + (z * z + w * w)).sqrt();
    let inv = 1.0 / len;
    DQuat::from_xyzw(
        canon_f64(x * inv),
        canon_f64(y * inv),
        canon_f64(z * inv),
        canon_f64(w * inv),
    )
}

/// Explicit-order unit `DQuat` product canonicalized onto the positive hemisphere.
fn dquat_mul_canonical(a: DQuat, b: DQuat) -> DQuat {
    let x = (a.w * b.x + a.x * b.w) + (a.y * b.z - a.z * b.y);
    let y = (a.w * b.y - a.x * b.z) + (a.y * b.w + a.z * b.x);
    let z = (a.w * b.z + a.x * b.y) + (a.z * b.w - a.y * b.x);
    let w = (a.w * b.w - a.x * b.x) - (a.y * b.y + a.z * b.z);
    let len = ((x * x + y * y) + (z * z + w * w)).sqrt();
    let inv = 1.0 / len;
    let (mut x, mut y, mut z, mut w) = (x * inv, y * inv, z * inv, w * inv);
    let neg = [w, x, y, z]
        .into_iter()
        .find(|v| *v != 0.0)
        .is_some_and(|v| v < 0.0);
    if neg {
        x = -x;
        y = -y;
        z = -z;
        w = -w;
    }
    DQuat::from_xyzw(canon_f64(x), canon_f64(y), canon_f64(z), canon_f64(w))
}

/// Computes the spatial (fixed-frame) shortest-arc angular velocity `ω = (θ / dt) u`
/// taking `prev` to `curr` (`dq = curr * prev⁻¹`).
///
/// Using spatial angular velocity ensures adjacent steps `i - 1` and `i` share the same
/// reference frame at the boundary orientation `q_{i-1}`, where `‖ω_i^s - ω_{i-1}^s‖`
/// equals the body-fixed difference `‖ω_i^b - ω_{i-1}^b‖` identically.
fn step_omega(prev: DQuat, curr: DQuat, dt: f64, label: &str) -> Result<StepOmega, Error> {
    if prev == curr {
        return Ok(StepOmega {
            omega: DVec3::ZERO,
            speed: 0.0,
            is_half_turn: false,
        });
    }
    let mut dx = (curr.x * prev.w - curr.w * prev.x) + (curr.z * prev.y - curr.y * prev.z);
    let mut dy = (curr.y * prev.w - curr.w * prev.y) + (curr.x * prev.z - curr.z * prev.x);
    let mut dz = (curr.z * prev.w - curr.w * prev.z) + (curr.y * prev.x - curr.x * prev.y);
    let w = (curr.x * prev.x + curr.y * prev.y) + (curr.z * prev.z + curr.w * prev.w);

    let is_half_turn = w.abs() <= HALF_TURN_W_EPS;
    let w_pos = if is_half_turn {
        let neg = [dx, dy, dz]
            .into_iter()
            .find(|v| *v != 0.0)
            .is_some_and(|v| v < 0.0);
        if neg {
            dx = -dx;
            dy = -dy;
            dz = -dz;
        }
        w.abs()
    } else if w < 0.0 {
        dx = -dx;
        dy = -dy;
        dz = -dz;
        -w
    } else {
        w
    };

    let v_len = ((dx * dx + dy * dy) + dz * dz).sqrt();
    if v_len == 0.0 {
        return Ok(StepOmega {
            omega: DVec3::ZERO,
            speed: 0.0,
            is_half_turn: false,
        });
    }

    let theta = 2.0 * atan2_nonneg_f64(v_len, w_pos);
    let speed = theta / dt;
    let ratio = if v_len <= SMALL_SIN_RATIO * w_pos {
        2.0 / w_pos
    } else {
        theta / v_len
    };
    let scale = ratio / dt;
    let omega = DVec3::new(dx * scale, dy * scale, dz * scale);
    if !speed.is_finite() || !(speed as f32).is_finite() || !omega.is_finite() {
        return Err(anim_err(format!(
            "analyze_angular_motion {label}: non-finite or f32-overflowing angular speed (dt={dt})"
        )));
    }
    Ok(StepOmega {
        omega,
        speed,
        is_half_turn,
    })
}

/// Computes `‖ω_curr - ω_prev‖` (`rad/s`) and midpoint-divided angular acceleration (`rad/s²`).
///
/// When either step is an exact `180°` half-turn (`|dq.w| <= 1e-12`, where `±ω` represent
/// the identical `SO(3)` rotation), selects the minimal sign pairing
/// `min(‖ω_curr - ω_prev‖, ‖ω_curr + ω_prev‖)` so results stay symmetric under time reversal
/// and axis-sign conventions.
fn step_vel_change_and_accel(
    prev: StepOmega,
    curr: StepOmega,
    dt_prev: f64,
    dt_curr: f64,
    label: &str,
) -> Result<(f64, f64), Error> {
    let dm = curr.omega - prev.omega;
    let norm_minus = ((dm.x * dm.x + dm.y * dm.y) + dm.z * dm.z).sqrt();
    let vel_change = if prev.is_half_turn || curr.is_half_turn {
        let dp = curr.omega + prev.omega;
        let norm_plus = ((dp.x * dp.x + dp.y * dp.y) + dp.z * dp.z).sqrt();
        dmath::min_f64(norm_minus, norm_plus)
    } else {
        norm_minus
    };
    let dt_mid = 0.5 * (dt_prev + dt_curr);
    let accel = vel_change / dt_mid;
    if !vel_change.is_finite()
        || !(vel_change as f32).is_finite()
        || !accel.is_finite()
        || !(accel as f32).is_finite()
    {
        return Err(anim_err(format!(
            "analyze_angular_motion {label}: non-finite or f32-overflowing angular velocity change or acceleration"
        )));
    }
    Ok((vel_change, accel))
}

fn checked_trs(trs: Trs, label: &str) -> Result<(), Error> {
    if !is_normalized4(trs.rotation) {
        return Err(anim_err(format!(
            "{label} rotation must be a finite unit quaternion"
        )));
    }
    trs.validated_with_bounds(MAX_POSE_COORD, MIN_POSE_SCALE, MAX_POSE_SCALE, label)?;
    Ok(())
}

fn validate_frame(frame: &MotionFrame, index: usize, count: usize) -> Result<(), Error> {
    let err = |why: &str| anim_err(format!("analyze_angular_motion frame {index}: {why}"));
    if !frame.dt.is_finite() || frame.dt.is_sign_negative() || (index > 0 && frame.dt == 0.0) {
        return Err(err(&format!(
            "invalid dt={} (frame 0 requires finite dt >= +0.0; frames 1.. require finite dt > 0.0)",
            frame.dt
        )));
    }
    checked_trs(Trs::from_tr(frame.body_pos, frame.body_rot), "body")
        .map_err(|e| err(&e.message))?;
    if frame.model_bones.len() != count {
        return Err(err(&format!(
            "expected {count} model bones, found {}",
            frame.model_bones.len()
        )));
    }
    for (j, bone) in frame.model_bones.iter().enumerate() {
        checked_trs(*bone, "model").map_err(|e| err(&format!("bone {j}: {}", e.message)))?;
    }
    if let Some(local) = frame.local_bones.as_ref() {
        if local.len() != count {
            return Err(err(&format!(
                "expected {count} local bones, found {}",
                local.len()
            )));
        }
        for (j, bone) in local.iter().enumerate() {
            checked_trs(*bone, "local").map_err(|e| err(&format!("bone {j}: {}", e.message)))?;
        }
    }
    Ok(())
}

impl MotionAnalyzer {
    /// Measures peak angular speed (`rad/s`), angular velocity change (`rad/s`), and
    /// midpoint-divided angular acceleration (`rad/s²`) across `frames` for the actor
    /// body (`body_rot`) and caller-selected `bones` in both model (body-relative) and
    /// world (`body_rot * model_bones[b].rotation`) orientation frames.
    ///
    /// # Guarantees & Conventions
    /// - **Quaternion double cover:** Every quaternion is canonicalized onto a single
    ///   hemisphere before differencing or world composition; a constant orientation with
    ///   alternating signs (`q`, `-q`, ...) measures exact `0.0`.
    /// - **Shortest-arc Nyquist limit, reversals & unequal `dt`:** Each step takes the
    ///   shortest geodesic arc (`<= π rad/step`, assuming sampling below the `< π rad/step`
    ///   Nyquist limit). Velocity change uses the full spatial angular-velocity vector
    ///   difference `‖ω_i - ω_{i-1}‖` (catching constant-speed reversals at `2‖ω‖`), and
    ///   acceleration divides by midpoint spacing `0.5 * (dt_{i-1} + dt_i)` (exact for
    ///   fixed-axis constant angular acceleration below `< π rad/step` on arbitrary
    ///   non-uniform time grids).
    /// - **Exact half-turn symmetry:** When either step in an adjacent pair is an exact
    ///   `180°` half-turn (`|dq.w| <= 1e-12`, e.g., raw cardinal half-turns `(±1,0,0,0)`,
    ///   `(0,±1,0,0)`, `(0,0,±1,0)` and their un-renormalized rotated images
    ///   `quat_mul(basis, half_axis)`), the minimal sign pairing
    ///   `min(‖ω_i - ω_{i-1}‖, ‖ω_i + ω_{i-1}‖)` is reported. `quat_from_rotation_*(PI)`
    ///   / `180.0_f32.to_radians()` (`|w| ≈ 4.37e-8`) keeps its unique shortest-arc sign,
    ///   as do `Trs::compose` / `normalize4(quat_mul(basis, half_axis))` and rotated
    ///   non-cardinal half-turns whenever `f32` re-rounding shifts `|dq.w|` above `1e-12`
    ///   (typically `~1e-8..1e-7`).
    /// - **Deterministic `f64` ranking & deduplication:** Peaks are ranked in `f64` before
    ///   rounding to `f32`; duplicate indices in `bones` are deduplicated in
    ///   first-appearance order, and equal `f64`-ranked peaks retain the first occurrence
    ///   in frame order, then `bones` input order.
    /// - **Validation:** Returns `Err` (`E-ANIM`) on malformed frames, invalid `dt`
    ///   (frame 0 requires finite `dt >= +0.0`; frames `1..` require finite `dt > 0.0`),
    ///   out-of-range bone indices (validated against `0..MAX_SKELETON_BONES` when
    ///   `frames` is empty), inconsistent bone counts, invalid transforms/scales, or
    ///   `f32` rate overflow.
    pub fn analyze_angular_motion(
        frames: &[MotionFrame],
        bones: &[usize],
    ) -> Result<AngularMotionReport, Error> {
        let count = frames
            .first()
            .map_or(MAX_SKELETON_BONES, |f| f.model_bones.len());
        if count > MAX_SKELETON_BONES {
            return Err(anim_err(format!(
                "analyze_angular_motion: {count} model bones exceed {MAX_SKELETON_BONES}"
            )));
        }

        let mut seen = vec![false; count];
        let mut unique_bones = Vec::new();
        for (slot, &bone_index) in bones.iter().enumerate() {
            if bone_index >= count {
                return Err(anim_err(format!(
                    "analyze_angular_motion bones[{slot}]: bone {bone_index} outside 0..{count}"
                )));
            }
            if !seen[bone_index] {
                seen[bone_index] = true;
                unique_bones.push(bone_index);
            }
        }

        for (i, frame) in frames.iter().enumerate() {
            validate_frame(frame, i, count)?;
        }

        let mut report = AngularMotionReport {
            total_frames: frames.len(),
            speed_steps: frames.len().saturating_sub(1),
            accel_steps: frames.len().saturating_sub(2),
            ..AngularMotionReport::default()
        };
        if frames.len() < 2 {
            return Ok(report);
        }

        let n_sel = unique_bones.len();
        let mut prev_body = canonical_unit_dquat(frames[0].body_rot);
        let mut prev_model: Vec<DQuat> = Vec::with_capacity(n_sel);
        let mut prev_world: Vec<DQuat> = Vec::with_capacity(n_sel);
        for &b in &unique_bones {
            let mq = canonical_unit_dquat(frames[0].model_bones[b].rotation);
            prev_model.push(mq);
            prev_world.push(dquat_mul_canonical(prev_body, mq));
        }

        let mut prev_body_omega: Option<StepOmega> = None;
        let mut prev_model_omega: Vec<Option<StepOmega>> = vec![None; n_sel];
        let mut prev_world_omega: Vec<Option<StepOmega>> = vec![None; n_sel];
        let mut prev_dt = 0.0_f64;

        let mut body_peaks = BodyPeakTracker::new();
        let mut model_peaks = BonePeakTracker::new();
        let mut world_peaks = BonePeakTracker::new();

        for (frame_index, frame) in frames.iter().enumerate().skip(1) {
            let dt = f64::from(frame.dt);
            let curr_body = canonical_unit_dquat(frame.body_rot);

            let body_step = step_omega(
                prev_body,
                curr_body,
                dt,
                &format!("frame {frame_index} body"),
            )?;
            body_peaks.observe_speed(frame_index, body_step.speed);
            if let Some(prev_step) = prev_body_omega {
                let (dv, accel) = step_vel_change_and_accel(
                    prev_step,
                    body_step,
                    prev_dt,
                    dt,
                    &format!("frame {frame_index} body"),
                )?;
                body_peaks.observe_change(frame_index, dv, accel);
            }
            prev_body = curr_body;
            prev_body_omega = Some(body_step);

            for (slot, &bone_index) in unique_bones.iter().enumerate() {
                let curr_model = canonical_unit_dquat(frame.model_bones[bone_index].rotation);
                let curr_world = dquat_mul_canonical(curr_body, curr_model);

                let model_step = step_omega(
                    prev_model[slot],
                    curr_model,
                    dt,
                    &format!("frame {frame_index} model bone {bone_index}"),
                )?;
                model_peaks.observe_speed(frame_index, bone_index, model_step.speed);
                if let Some(prev_step) = prev_model_omega[slot] {
                    let (dv, accel) = step_vel_change_and_accel(
                        prev_step,
                        model_step,
                        prev_dt,
                        dt,
                        &format!("frame {frame_index} model bone {bone_index}"),
                    )?;
                    model_peaks.observe_change(frame_index, bone_index, dv, accel);
                }
                prev_model[slot] = curr_model;
                prev_model_omega[slot] = Some(model_step);

                let world_step = step_omega(
                    prev_world[slot],
                    curr_world,
                    dt,
                    &format!("frame {frame_index} world bone {bone_index}"),
                )?;
                world_peaks.observe_speed(frame_index, bone_index, world_step.speed);
                if let Some(prev_step) = prev_world_omega[slot] {
                    let (dv, accel) = step_vel_change_and_accel(
                        prev_step,
                        world_step,
                        prev_dt,
                        dt,
                        &format!("frame {frame_index} world bone {bone_index}"),
                    )?;
                    world_peaks.observe_change(frame_index, bone_index, dv, accel);
                }
                prev_world[slot] = curr_world;
                prev_world_omega[slot] = Some(world_step);
            }

            prev_dt = dt;
        }

        report.body = body_peaks.summary;
        report.model_bones = model_peaks.summary;
        report.world_bones = world_peaks.summary;
        Ok(report)
    }
}
