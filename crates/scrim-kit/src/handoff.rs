//! Deterministic skeleton-pose to dynamic rigid-body handoff utilities (`#124`, `#181`).
//!
//! Solves the cross-crate `scrim-anim` -> `scrim-physics` handoff without coupling
//! either Tier-1 crate and without creating any hidden simulation clock or host state:
//! - Every pose history and release guard lives in the reflected [`PropHandoffState`]
//!   ECS component, making `Sim::snapshot`, `Sim::restore`, rollback, and multi-view
//!   rendering bit-exact identical.
//! - [`bone_world_pose`] transforms an off-axis local attachment `(local_offset, local_rotation)`
//!   through a bone's model-space [`Trs`] and a non-identity rotating, translating parent
//!   in `f64` precision.
//! - [`record_attached_sample`] only advances the previous sample when `tick > last_sample_tick`
//!   while `Attached`, so hit-stop frames and multi-camera renders never clobber the
//!   pre-release velocity sample or re-trigger release.
//! - [`release_attached_body`] transitions a kinematic prop to [`BodyKind::Dynamic`]
//!   **at most once**, restoring `mass` and `gravity_scale`, transferring both linear and
//!   angular world velocities (`v + ω × r`), and optionally applying one off-center
//!   world impulse via [`apply_impulse_at_point`].

use scrim_anim::Trs;
use scrim_core::glam::{DQuat, DVec3, Quat, Vec3};
use scrim_core::{Error, Transform, reflect, reflect_enum};
use scrim_math::bits::canonical_f32;
use scrim_physics::{AngularBody, BodyKind, RigidBody, apply_impulse_at_point, velocity_at_point};

/// Maximum finite world coordinate accepted by handoff helpers (`m`).
pub const MAX_HANDOFF_COORD: f32 = 100_000.0;
/// Maximum finite linear speed produced by finite-difference handoff (`m/s`).
pub const MAX_HANDOFF_LINEAR_SPEED: f32 = 10_000.0;
/// Maximum finite angular speed produced by finite-difference handoff (`rad/s`).
pub const MAX_HANDOFF_ANGULAR_SPEED: f32 = 1_000.0;

#[inline]
fn handoff_err(msg: impl Into<String>) -> Error {
    Error::new("E-PHYSICS", msg)
}

#[inline]
fn c0(x: f32) -> f32 {
    canonical_f32(x)
}

#[inline]
fn canon_vec3(v: Vec3) -> Vec3 {
    Vec3::new(c0(v.x), c0(v.y), c0(v.z))
}

/// Deterministic `atan2(y, x)` for `y >= 0.0`, `x >= 0.0`, `(y, x) != (0.0, 0.0)`,
/// using only IEEE-754 correctly-rounded `+`, `-`, `*`, `/`, and `sqrt`.
fn atan2_first_quadrant_f64(y: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return std::f64::consts::FRAC_PI_2;
    }
    if y <= 0.0 {
        return 0.0;
    }
    let (mut t, flip) = if y > x { (x / y, true) } else { (y / x, false) };
    // Halve the angle twice so |t| <= tan(pi/16), giving ~1e-16 accuracy in 14 terms.
    for _ in 0..2 {
        t /= 1.0 + (1.0 + t * t).sqrt();
    }
    let t2 = t * t;
    let (mut sum, mut term) = (0.0_f64, t);
    for n in 0..14_u32 {
        sum += term / f64::from(2 * n + 1);
        term *= -t2;
    }
    let angle = sum * 4.0;
    if flip {
        std::f64::consts::FRAC_PI_2 - angle
    } else {
        angle
    }
}

#[inline]
fn canon_unit_quat_d(q: DQuat) -> Quat {
    let qn = if q.w < 0.0 { -q } else { q };
    Quat::from_xyzw(
        c0(qn.x as f32),
        c0(qn.y as f32),
        c0(qn.z as f32),
        c0(qn.w as f32),
    )
}

fn validate_vec3(v: Vec3, label: &str, max_abs: f32) -> Result<(), Error> {
    if !v.is_finite() || v.x.abs() > max_abs || v.y.abs() > max_abs || v.z.abs() > max_abs {
        return Err(handoff_err(format!(
            "{label} ({v:?}) must be finite within ±{max_abs}"
        )));
    }
    Ok(())
}

fn validate_unit_quat(q: Quat, label: &str) -> Result<DQuat, Error> {
    let dq = q.as_dquat();
    let len_sq = dq.length_squared();
    if !len_sq.is_finite() || (len_sq - 1.0).abs() > 1e-3 {
        return Err(handoff_err(format!(
            "{label} must be finite and unit-length (|q|^2={len_sq})"
        )));
    }
    Ok(dq.normalize())
}

reflect_enum! {
    /// Attachment lifecycle state for a prop handed off from skeletal animation to physics.
    pub enum HandoffMode {
        /// Prop follows a posed skeleton bone kinematically while sampling world-space twist.
        Attached,
        /// Prop has been released once to dynamic rigid-body simulation (idempotent guard).
        Released,
    }
}

reflect! {
    /// Reflected ECS component tracking a prop's last two attached world poses and its
    /// once-only release latch for snapshot/restore-safe skeleton -> physics handoffs.
    ///
    /// Register via `app.component::<PropHandoffState>()` (or insert on the prop entity
    /// alongside `Transform`, `RigidBody`, `AngularBody`, and `Collider`) so `Sim::snapshot`,
    /// `Sim::restore`, rollback, and `Sim::hash` include all handoff history deterministically.
    pub struct PropHandoffState {
        /// Current lifecycle mode (`Attached` or `Released`).
        pub mode: HandoffMode = HandoffMode::Attached,
        /// `true` once at least one attached world pose sample has been recorded.
        pub has_sample: bool = false,
        /// `true` once two distinct-tick attached samples exist for finite-difference twist.
        pub has_prev_sample: bool = false,
        /// Simulation tick of `last_world_pos` / `last_world_rot`.
        pub last_sample_tick: u64 = 0,
        /// Simulation tick of `prev_world_pos` / `prev_world_rot`.
        pub prev_sample_tick: u64 = 0,
        /// Simulation tick on which release occurred (valid when `mode == HandoffMode::Released`).
        pub release_tick: u64 = 0,
        /// Most recent attached world-space prop origin (`m`).
        pub last_world_pos: Vec3 ["m"] [-100_000.0..=100_000.0] = Vec3::ZERO,
        /// Most recent attached world-space prop orientation (unit quaternion).
        pub last_world_rot: Quat = Quat::IDENTITY,
        /// Previous tick's attached world-space prop origin (`m`).
        pub prev_world_pos: Vec3 ["m"] [-100_000.0..=100_000.0] = Vec3::ZERO,
        /// Previous tick's attached world-space prop orientation (unit quaternion).
        pub prev_world_rot: Quat = Quat::IDENTITY,
    }
}

/// Snapshot of a prop's world-space rigid pose at one simulation tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldPoseSample {
    /// Monotonic simulation tick at which this pose was sampled.
    pub tick: u64,
    /// World-space origin (`m`).
    pub translation: Vec3,
    /// Unit world-space orientation quaternion.
    pub rotation: Quat,
}

/// Instantaneous world-space rigid-body twist (`linear`, `angular`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RigidVelocity {
    /// World-space linear velocity of the body origin (`m/s`).
    pub linear: Vec3,
    /// World-space angular velocity vector (`rad/s`, right-hand rule).
    pub angular: Vec3,
}

/// Parameters controlling a one-shot kinematic -> dynamic release via [`release_attached_body`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReleaseConfig {
    /// Dynamic mass (`kg`, must be in `0.001..=1_000_000.0`).
    pub mass: f32,
    /// Dynamic gravity scale restored on release (`-10.0..=10.0`, default `1.0`).
    pub gravity_scale: f32,
    /// Optional single world-space impulse (`N*s`) applied via `apply_impulse_at_point`
    /// at `(world_impulse, world_point)` on the release tick only.
    pub extra_impulse: Option<(Vec3, Vec3)>,
}

impl Default for ReleaseConfig {
    fn default() -> Self {
        Self {
            mass: 1.0,
            gravity_scale: 1.0,
            extra_impulse: None,
        }
    }
}

/// Summary returned on the exact tick a prop transitions from `Attached` to `Released`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReleaseOutcome {
    /// Simulation tick of release.
    pub tick: u64,
    /// World-space position assigned to `Transform::translation` (`m`).
    pub world_pos: Vec3,
    /// Unit world-space orientation assigned to `Transform::rotation`.
    pub world_rot: Quat,
    /// World-space linear & angular velocities transferred to `RigidBody` / `AngularBody`.
    pub velocity: RigidVelocity,
}

/// Computes the exact world-space `(translation, rotation)` of an off-axis attachment
/// `(local_offset, local_rotation)` mounted on a skeleton bone (`bone_model_trs`) under a
/// non-identity rotating, translating parent `(parent_translation, parent_rotation)`.
///
/// Evaluated in `f64` before canonicalizing to `f32` so off-axis anchor and tip poses
/// remain accurate under arbitrary parent rotations and world translations.
pub fn bone_world_pose(
    parent_translation: Vec3,
    parent_rotation: Quat,
    bone_model_trs: Trs,
    local_offset: Vec3,
    local_rotation: Quat,
) -> Result<(Vec3, Quat), Error> {
    validate_vec3(parent_translation, "parent_translation", MAX_HANDOFF_COORD)?;
    let p_rot = validate_unit_quat(parent_rotation, "parent_rotation")?;
    validate_vec3(
        bone_model_trs.translation,
        "bone_model_trs.translation",
        MAX_HANDOFF_COORD,
    )?;
    let b_rot = validate_unit_quat(bone_model_trs.rotation, "bone_model_trs.rotation")?;
    validate_vec3(
        bone_model_trs.scale,
        "bone_model_trs.scale",
        MAX_HANDOFF_COORD,
    )?;
    validate_vec3(local_offset, "local_offset", MAX_HANDOFF_COORD)?;
    let l_rot = validate_unit_quat(local_rotation, "local_rotation")?;

    let scaled_local = DVec3::new(
        f64::from(local_offset.x) * f64::from(bone_model_trs.scale.x),
        f64::from(local_offset.y) * f64::from(bone_model_trs.scale.y),
        f64::from(local_offset.z) * f64::from(bone_model_trs.scale.z),
    );
    let model_pos = bone_model_trs.translation.as_dvec3() + (b_rot * scaled_local);
    let world_pos_d = parent_translation.as_dvec3() + (p_rot * model_pos);
    let world_pos = canon_vec3(world_pos_d.as_vec3());
    validate_vec3(world_pos, "computed world_pos", MAX_HANDOFF_COORD)?;

    let world_rot_d = (p_rot * b_rot * l_rot).normalize();
    let world_rot = canon_unit_quat_d(world_rot_d);
    Ok((world_pos, world_rot))
}

/// Computes deterministic world-space linear and angular velocity (`RigidVelocity`) between
/// two distinct-tick [`WorldPoseSample`]s separated by `(curr.tick - prev.tick) * tick_dt_s`.
///
/// Uses shortest-hemisphere quaternion logarithm via `scrim_math::dmath::atan2` in `f64`
/// (with an exact small-angle branch below `1e-12` rad) for bit-exact cross-arch parity.
pub fn finite_difference_twist(
    prev: &WorldPoseSample,
    curr: &WorldPoseSample,
    tick_dt_s: f64,
) -> Result<RigidVelocity, Error> {
    if !tick_dt_s.is_finite() || tick_dt_s <= 0.0 || tick_dt_s > 1.0 {
        return Err(handoff_err(format!(
            "tick_dt_s={tick_dt_s} must be finite in (0.0, 1.0]"
        )));
    }
    if curr.tick <= prev.tick {
        return Err(handoff_err(format!(
            "finite_difference_twist requires curr.tick ({}) > prev.tick ({})",
            curr.tick, prev.tick
        )));
    }
    validate_vec3(prev.translation, "prev.translation", MAX_HANDOFF_COORD)?;
    validate_vec3(curr.translation, "curr.translation", MAX_HANDOFF_COORD)?;
    let q0 = validate_unit_quat(prev.rotation, "prev.rotation")?;
    let q1 = validate_unit_quat(curr.rotation, "curr.rotation")?;

    let dt = ((curr.tick - prev.tick) as f64) * tick_dt_s;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(handoff_err("elapsed handoff dt overflow"));
    }

    let lin_d = (curr.translation.as_dvec3() - prev.translation.as_dvec3()) / dt;

    // World-space delta rotation: q1 = dq * q0  =>  dq = q1 * q0^{-1}.
    let mut dq = (q1 * q0.conjugate()).normalize();
    if dq.w < 0.0 {
        dq = -dq;
    }
    let v = DVec3::new(dq.x, dq.y, dq.z);
    let v_len_sq = v.length_squared();
    let ang_d = if v_len_sq <= 1e-24 {
        // Exact small-angle limit: 2 * v / dt avoids 0 / 0 normalization noise.
        v * (2.0 / dt)
    } else {
        let sin_half = v_len_sq.sqrt();
        let half_angle = atan2_first_quadrant_f64(sin_half, dq.w);
        let axis = v / sin_half;
        axis * ((2.0 * half_angle) / dt)
    };

    let linear = canon_vec3(lin_d.as_vec3());
    let angular = canon_vec3(ang_d.as_vec3());
    validate_vec3(linear, "computed linear velocity", MAX_HANDOFF_LINEAR_SPEED)?;
    validate_vec3(
        angular,
        "computed angular velocity",
        MAX_HANDOFF_ANGULAR_SPEED,
    )?;
    Ok(RigidVelocity { linear, angular })
}

/// Records an attached world-space pose sample on `state` for simulation `tick`.
///
/// - Returns `Ok(false)` without mutating `state` if `state.mode == HandoffMode::Released`.
/// - Returns `Ok(false)` without mutating `state` if `state.has_sample && tick <= state.last_sample_tick`
///   (protecting the previous pose sample during hit-stop pauses or repeated multi-camera
///   reads on the same simulation tick).
/// - Otherwise shifts `(last -> prev)`, stores `(tick, world_pos, world_rot)`, and returns `Ok(true)`.
pub fn record_attached_sample(
    state: &mut PropHandoffState,
    tick: u64,
    world_pos: Vec3,
    world_rot: Quat,
) -> Result<bool, Error> {
    if state.mode == HandoffMode::Released {
        return Ok(false);
    }
    if state.has_sample && tick <= state.last_sample_tick {
        return Ok(false);
    }
    validate_vec3(world_pos, "world_pos", MAX_HANDOFF_COORD)?;
    let q_unit = validate_unit_quat(world_rot, "world_rot")?;
    let pos_c = canon_vec3(world_pos);
    let rot_c = canon_unit_quat_d(q_unit);

    if state.has_sample {
        state.prev_sample_tick = state.last_sample_tick;
        state.prev_world_pos = state.last_world_pos;
        state.prev_world_rot = state.last_world_rot;
        state.has_prev_sample = true;
    }
    state.last_sample_tick = tick;
    state.last_world_pos = pos_c;
    state.last_world_rot = rot_c;
    state.has_sample = true;
    Ok(true)
}

/// Transitions an attached kinematic prop to [`BodyKind::Dynamic`] **at most once**,
/// transferring its captured world pose and finite-difference linear + angular velocity
/// before any caller animation reset.
///
/// - If `state.mode == HandoffMode::Released`, returns `Ok(None)` immediately (safe across
///   repeated calls, hit-stop draws, and post-release `Sim::snapshot`/`restore` rollbacks).
/// - If only one sample exists (`!state.has_prev_sample`), releases cleanly from
///   `last_world_pos` / `last_world_rot` with zero initial velocity.
/// - Fails with `E-PHYSICS` if `!state.has_sample` or if `cfg` parameters are out of range.
pub fn release_attached_body(
    state: &mut PropHandoffState,
    tick: u64,
    tick_dt_s: f64,
    tf: &mut Transform,
    rb: &mut RigidBody,
    ang: &mut AngularBody,
    cfg: &ReleaseConfig,
) -> Result<Option<ReleaseOutcome>, Error> {
    if state.mode == HandoffMode::Released {
        return Ok(None);
    }
    if !state.has_sample {
        return Err(handoff_err(
            "cannot release PropHandoffState before recording at least one attached pose sample",
        ));
    }
    if !cfg.mass.is_finite() || !(0.001..=1_000_000.0).contains(&cfg.mass) {
        return Err(handoff_err(format!(
            "ReleaseConfig::mass={} must be finite in 0.001..=1_000_000.0",
            cfg.mass
        )));
    }
    if !cfg.gravity_scale.is_finite() || !(-10.0..=10.0).contains(&cfg.gravity_scale) {
        return Err(handoff_err(format!(
            "ReleaseConfig::gravity_scale={} must be finite in -10.0..=10.0",
            cfg.gravity_scale
        )));
    }
    if let Some((imp, pt)) = cfg.extra_impulse {
        validate_vec3(imp, "ReleaseConfig::extra_impulse.0", 1_000_000.0)?;
        validate_vec3(pt, "ReleaseConfig::extra_impulse.1", MAX_HANDOFF_COORD)?;
    }

    let vel = if state.has_prev_sample {
        let prev = WorldPoseSample {
            tick: state.prev_sample_tick,
            translation: state.prev_world_pos,
            rotation: state.prev_world_rot,
        };
        let curr = WorldPoseSample {
            tick: state.last_sample_tick,
            translation: state.last_world_pos,
            rotation: state.last_world_rot,
        };
        finite_difference_twist(&prev, &curr, tick_dt_s)?
    } else {
        RigidVelocity::default()
    };

    let q_unit = validate_unit_quat(state.last_world_rot, "state.last_world_rot")?;
    let world_pos = canon_vec3(state.last_world_pos);
    let world_rot = canon_unit_quat_d(q_unit);

    tf.translation = world_pos;
    tf.rotation = world_rot;
    tf.scale = Vec3::ONE;

    rb.kind = BodyKind::Dynamic;
    rb.mass = c0(cfg.mass);
    rb.gravity_scale = c0(cfg.gravity_scale);
    rb.velocity = vel.linear;
    ang.angular_velocity = vel.angular;

    if let Some((world_impulse, world_point)) = cfg.extra_impulse {
        apply_impulse_at_point(rb, ang, world_pos, world_impulse, world_point);
    }

    state.mode = HandoffMode::Released;
    state.release_tick = tick;

    Ok(Some(ReleaseOutcome {
        tick,
        world_pos,
        world_rot,
        velocity: vel,
    }))
}

/// Evaluates the instantaneous world-space velocity (`m/s`) of a point `world_point`
/// rigidly attached to a body at `body_origin` moving with `vel` (`v + ω × (p - origin)`).
///
/// Useful for checking both anchor and off-axis tip velocities against analytic parent
/// rotation expectations.
#[inline]
#[must_use]
pub fn world_point_velocity(vel: RigidVelocity, body_origin: Vec3, world_point: Vec3) -> Vec3 {
    velocity_at_point(vel.linear, vel.angular, body_origin, world_point)
}
