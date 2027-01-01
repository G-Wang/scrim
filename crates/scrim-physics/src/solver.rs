//! Deterministic sweep-and-prune broadphase, sequential-impulse rigid-body
//! solver, and swept/iterative character controller.
//!
//! Zero `HashMap`/`HashSet`, zero mutable globals, strictly canonical `Entity`
//! and `f32::total_cmp` ordering for `x86_64 == arm64` bit-exact parity.

mod contact_plan;

use crate::angular::{
    self, ZERO_MAT3, add3, clamp_len3, cross3, dot3, f64_to_quat, f64_to_v3,
    integrate_dynamic_angular_substep, mat3_mul_vec3, point_velocity_f64, quat_exp_step_f64,
    quat_to_f64, scale3, sub3, tangent_basis_f64, v3_to_f64, world_tensor_from_principal,
};
use crate::constraints::{
    ConstraintSample, ConstraintTrace, DistanceConstraint, MAX_CONSTRAINT_TENSION,
    PreparedConstraint, constraint_impulse_a, constraint_pos_correction_live_f64,
    constraint_tension, prepare_constraint_substep, solve_constraint_velocity_f64,
};
use crate::geometry::{
    Aabb3, ContactManifold, WorldShape, clamp_vec3_length, collide_shape_floor, collide_shapes,
    try_normalize_vec3, vec3_dot, vec3_len, vec3_len_sq,
};
use crate::physics_err;
use crate::trace::{
    BroadphaseAxis, BroadphasePassKind, BroadphaseSample, BroadphaseTrace, ContactImpulseSample,
    ContactImpulseTrace, canon_vec3_zero,
};
use crate::types::{
    AngularBody, BodyKind, CharacterController, Collider, ContactEvent, PhysicsConfig,
    PhysicsTelemetry, RigidBody, SubstepContactEvent, validate_transform,
};
use scrim_core::glam::{Quat, Vec3};
use scrim_core::{Ctx, Entity, Error, Transform};
use scrim_math::dmath;
use std::collections::BTreeMap;

/// Comparison and pair counts produced by a single adaptive Sweep-and-Prune broadphase sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BroadphaseSweepCounts {
    pub(crate) sweep_axis: BroadphaseAxis,
    pub(crate) body_count: u32,
    pub(crate) interval_checks: u64,
    pub(crate) overlap_checks: u64,
    pub(crate) surviving_pairs: u32,
}

#[inline(always)]
fn axis_coord<const AXIS: usize>(v: Vec3) -> f32 {
    match AXIS {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Deterministically selects the sweep axis (`X`, `Y`, or `Z`) with the highest 5%-winsorized
/// extent-normalized `f64` L1 center spread (`sum |c_w - mean_w| / max(sum_ext_w, 1e-9 * n)`),
/// accumulated strictly in canonical `Entity` order with strict `>` tie-breaking (`X < Y < Z`).
///
/// When `n >= 20`, per-axis centers are winsorized to exact `[q05, q95]` order statistics and
/// per-axis extents to `[0, q95]` before summing in canonical `Entity` order, giving a genuine 5%
/// bounded breakdown point against distant outliers (all the way to `f32::MAX`) and giant trigger
/// AABBs while also selecting the separation axis for stacked flat slabs.
///
/// Trade-off: as a global 1D spread heuristic, symmetric bimodal clusters (e.g. two widely separated
/// parallel rows) can still favor the inter-cluster axis when cluster separation exceeds row length.
///
/// Precondition: `entries` carries finite, well-ordered (`min <= max`) AABBs with unique `Entity`
/// keys (guaranteed by `step_physics_inner` validation). Non-finite inputs fall back safely to `X`.
pub(crate) fn choose_sap_axis(entries: &[(Entity, Aabb3)]) -> BroadphaseAxis {
    let n = entries.len();
    if n < 2 {
        return BroadphaseAxis::X;
    }

    let is_sorted = entries.windows(2).all(|w| w[0].0 <= w[1].0);
    let sorted_idx: Vec<usize> = if is_sorted {
        Vec::new()
    } else {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by_key(|&i| entries[i].0);
        idx
    };

    let n_f64 = n as f64;
    let min_ext = 1.0e-9 * n_f64;
    let mut scores = [0.0_f64; 3];
    let mut scratch: Vec<f64> = if n >= 20 {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };

    for (axis_idx, score_slot) in scores.iter_mut().enumerate() {
        let extract = |aabb: &Aabb3| -> (f64, f64) {
            let (lo, hi) = match axis_idx {
                0 => (f64::from(aabb.min.x), f64::from(aabb.max.x)),
                1 => (f64::from(aabb.min.y), f64::from(aabb.max.y)),
                _ => (f64::from(aabb.min.z), f64::from(aabb.max.z)),
            };
            (0.5 * (lo + hi), dmath::max_f64(hi - lo, 0.0))
        };

        // Determine exact order-statistic winsorization bounds `[c_lo, c_hi]` and `ext_hi` when
        // `n >= 20`. Because `select_nth_unstable_by` returns the unique value at rank `k` under
        // `f64::total_cmp`, the bounds are independent of unstable partitioning and input order.
        let (c_lo, c_hi, ext_hi) = if n >= 20 {
            let trim = n / 20;
            let lo_rank = trim;
            let hi_rank = n - 1 - trim;

            scratch.clear();
            if is_sorted {
                for (_, aabb) in entries {
                    let (c, _) = extract(aabb);
                    if !c.is_finite() {
                        return BroadphaseAxis::X;
                    }
                    scratch.push(c);
                }
            } else {
                for &i in &sorted_idx {
                    let (c, _) = extract(&entries[i].1);
                    if !c.is_finite() {
                        return BroadphaseAxis::X;
                    }
                    scratch.push(c);
                }
            }
            let (_, hi_ref, _) = scratch.select_nth_unstable_by(hi_rank, f64::total_cmp);
            let c_hi_val = *hi_ref;
            let (_, lo_ref, _) =
                scratch[..=hi_rank].select_nth_unstable_by(lo_rank, f64::total_cmp);
            let c_lo_val = *lo_ref;

            scratch.clear();
            if is_sorted {
                for (_, aabb) in entries {
                    let (_, ext) = extract(aabb);
                    if !ext.is_finite() {
                        return BroadphaseAxis::X;
                    }
                    scratch.push(ext);
                }
            } else {
                for &i in &sorted_idx {
                    let (_, ext) = extract(&entries[i].1);
                    if !ext.is_finite() {
                        return BroadphaseAxis::X;
                    }
                    scratch.push(ext);
                }
            }
            let (_, ext_hi_ref, _) = scratch.select_nth_unstable_by(hi_rank, f64::total_cmp);
            let ext_hi_val = *ext_hi_ref;
            (Some(c_lo_val), Some(c_hi_val), Some(ext_hi_val))
        } else {
            (None, None, None)
        };

        let clamp_c = |c: f64| match (c_lo, c_hi) {
            (Some(lo), Some(hi)) => dmath::clamp_f64(c, lo, hi),
            _ => c,
        };
        let clamp_ext = |ext: f64| match ext_hi {
            Some(hi) => dmath::min_f64(ext, hi),
            None => ext,
        };

        let mut sum_c = 0.0_f64;
        let mut sum_ext = 0.0_f64;
        if is_sorted {
            for (_, aabb) in entries {
                let (c, ext) = extract(aabb);
                sum_c += clamp_c(c);
                sum_ext += clamp_ext(ext);
            }
        } else {
            for &i in &sorted_idx {
                let (c, ext) = extract(&entries[i].1);
                sum_c += clamp_c(c);
                sum_ext += clamp_ext(ext);
            }
        }
        let mean = sum_c / n_f64;
        let mut sum_l1 = 0.0_f64;
        if is_sorted {
            for (_, aabb) in entries {
                let (c, _) = extract(aabb);
                sum_l1 += (clamp_c(c) - mean).abs();
            }
        } else {
            for &i in &sorted_idx {
                let (c, _) = extract(&entries[i].1);
                sum_l1 += (clamp_c(c) - mean).abs();
            }
        }

        let score = sum_l1 / dmath::max_f64(sum_ext, min_ext);
        if !score.is_finite() {
            return BroadphaseAxis::X;
        }
        *score_slot = score;
    }

    let mut best_axis = BroadphaseAxis::X;
    let mut best_score = scores[0];
    if scores[1] > best_score {
        best_axis = BroadphaseAxis::Y;
        best_score = scores[1];
    }
    if scores[2] > best_score {
        best_axis = BroadphaseAxis::Z;
    }
    best_axis
}

fn sweep_sap_axis<const AXIS: usize, const O1: usize, const O2: usize>(
    entries: &[(Entity, Aabb3)],
    order: &mut [usize],
) -> (Vec<(usize, usize)>, u64, u64) {
    order.sort_by(|&a, &b| {
        axis_coord::<AXIS>(entries[a].1.min)
            .total_cmp(&axis_coord::<AXIS>(entries[b].1.min))
            .then_with(|| entries[a].0.cmp(&entries[b].0))
    });

    let n = order.len();
    let mut pairs = Vec::new();
    let mut interval_checks = 0u64;
    let mut overlap_checks = 0u64;
    for pos_i in 0..n {
        let idx_a = order[pos_i];
        let aabb_a = entries[idx_a].1;
        let a_max_s = axis_coord::<AXIS>(aabb_a.max);
        let a_min_1 = axis_coord::<O1>(aabb_a.min);
        let a_max_1 = axis_coord::<O1>(aabb_a.max);
        let a_min_2 = axis_coord::<O2>(aabb_a.min);
        let a_max_2 = axis_coord::<O2>(aabb_a.max);
        for &idx_b in &order[(pos_i + 1)..n] {
            interval_checks += 1;
            let aabb_b = entries[idx_b].1;
            if axis_coord::<AXIS>(aabb_b.min) > a_max_s {
                break;
            }
            overlap_checks += 1;
            if a_min_1 <= axis_coord::<O1>(aabb_b.max)
                && a_max_1 >= axis_coord::<O1>(aabb_b.min)
                && a_min_2 <= axis_coord::<O2>(aabb_b.max)
                && a_max_2 >= axis_coord::<O2>(aabb_b.min)
            {
                let pair = if entries[idx_a].0 < entries[idx_b].0 {
                    (idx_a, idx_b)
                } else {
                    (idx_b, idx_a)
                };
                pairs.push(pair);
            }
        }
    }

    pairs.sort_by(|&(a1, b1), &(a2, b2)| {
        entries[a1]
            .0
            .cmp(&entries[a2].0)
            .then_with(|| entries[b1].0.cmp(&entries[b2].0))
    });
    (pairs, interval_checks, overlap_checks)
}

/// Deterministic adaptive-axis sweep-and-prune broadphase returning canonical sorted unique index
/// pairs `(i, j)` (`entries[i].0 < entries[j].0`) alongside exact comparison counts.
///
/// Precondition: `entries` contains finite, valid (`min <= max`) AABBs with unique `Entity` keys.
pub(crate) fn broadphase_sap_with_stats(
    entries: &[(Entity, Aabb3)],
) -> (Vec<(usize, usize)>, BroadphaseSweepCounts) {
    let n = entries.len();
    let body_count = n.min(u32::MAX as usize) as u32;
    if n < 2 {
        return (
            Vec::new(),
            BroadphaseSweepCounts {
                sweep_axis: BroadphaseAxis::X,
                body_count,
                interval_checks: 0,
                overlap_checks: 0,
                surviving_pairs: 0,
            },
        );
    }

    let sweep_axis = choose_sap_axis(entries);
    let mut order: Vec<usize> = (0..n).collect();
    let (pairs, interval_checks, overlap_checks) = match sweep_axis {
        BroadphaseAxis::X => sweep_sap_axis::<0, 1, 2>(entries, &mut order),
        BroadphaseAxis::Y => sweep_sap_axis::<1, 0, 2>(entries, &mut order),
        BroadphaseAxis::Z => sweep_sap_axis::<2, 0, 1>(entries, &mut order),
    };
    let surviving_pairs = pairs.len().min(u32::MAX as usize) as u32;
    (
        pairs,
        BroadphaseSweepCounts {
            sweep_axis,
            body_count,
            interval_checks,
            overlap_checks,
            surviving_pairs,
        },
    )
}

#[derive(Clone, Debug)]
struct BodyState {
    entity: Entity,
    has_rigid_body: bool,
    has_angular: bool,
    is_character_proxy: bool,
    kind: BodyKind,
    pos: Vec3,
    rot: Quat,
    rot_f64: [f64; 4],
    vel: Vec3,
    force: Vec3,
    impulse: Vec3,
    inv_mass: f32,
    restitution: f32,
    friction: f32,
    linear_damping: f32,
    gravity_scale: f32,
    grounded: bool,
    collider: Option<Collider>,
    inertia_frame_f64: [f64; 4],
    inertia_principal: [f64; 3],
    inv_inertia_principal: [f64; 3],
    inv_inertia_world: [[f64; 3]; 3],
    omega: [f64; 3],
    raw_angular_velocity: Vec3,
    torque: [f64; 3],
    raw_torque: Vec3,
    angular_impulse: [f64; 3],
    raw_angular_impulse: Vec3,
    angular_damping: f64,
    max_angular_speed: f64,
}

impl BodyState {
    #[inline]
    fn world_shape(&self) -> Option<WorldShape> {
        self.collider
            .as_ref()
            .map(|c| WorldShape::from_pose(self.pos, self.rot, c))
    }
}

#[derive(Clone, Debug)]
struct SolverContact {
    idx_a: usize,
    idx_b: Option<usize>,
    normal: Vec3,
    point: Vec3,
    depth: f32,
    incoming_rel_vel: Vec3,
    incoming_vn: f32,
    bounce_bias: f32,
    friction: f32,
    acc_normal_impulse: f32,
    acc_tangent_impulse: Vec3,
    acc_normal_f64: f64,
    acc_tangent_f64: [f64; 3],
    sensor: bool,
}

#[derive(Clone, Debug)]
struct CharWork {
    entity: Entity,
    pos: Vec3,
    rot: Quat,
    collider: Collider,
    cc: CharacterController,
}

#[derive(Clone, Copy, Debug)]
struct Obstacle {
    entity: Entity,
    shape: WorldShape,
    aabb: Aabb3,
    layer: u32,
    mask: u32,
    sensor: bool,
}

#[derive(Clone, Debug)]
struct ConstraintSpec {
    owner: Entity,
    owner_idx: usize,
    target_idx: Option<usize>,
    con: DistanceConstraint,
}

/// Main deterministic linear-only physics tick system (`PLUGIN` `physics::step`).
pub(crate) fn step_physics(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    step_physics_inner(ctx, false)
}

/// Deterministic 6-DOF physics tick system (`ANGULAR_PLUGIN` `physics::step`), supporting
/// opt-in [`AngularBody`] rotational dynamics alongside linear-only bodies.
pub(crate) fn step_physics_6dof(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    step_physics_inner(ctx, true)
}

fn step_physics_inner(ctx: &mut Ctx<'_>, angular_enabled: bool) -> Result<(), Error> {
    let cfg = ctx.res::<PhysicsConfig>()?.clone();
    cfg.validate()?;

    let dt = ctx.dt();
    if !dt.is_finite() || dt < 0.0 {
        return Err(physics_err(format!(
            "physics::step received invalid dt={dt}"
        )));
    }

    let constraints_enabled = ctx.can_write::<DistanceConstraint>();

    // 1. Snapshot and validate canonical sorted entities (even when paused so bad state fails fast).
    let (mut bodies, mut chars, active_constraints, disabled_constraint_owners) = {
        let transforms = ctx.read::<Transform>()?;
        let rigid_bodies = ctx.read::<RigidBody>()?;
        let colliders = ctx.read::<Collider>()?;
        let controllers = ctx.read::<CharacterController>()?;
        let angular_bodies = if angular_enabled {
            Some(ctx.read::<AngularBody>()?)
        } else {
            None
        };

        // Validate every CharacterController has Transform + Collider and NO RigidBody or AngularBody.
        let mut char_entities: Vec<Entity> = controllers.entities().to_vec();
        char_entities.sort_unstable();
        let mut chars = Vec::with_capacity(char_entities.len());
        let mut char_map: BTreeMap<Entity, usize> = BTreeMap::new();

        for e in char_entities {
            let cc = controllers.get(e).expect("char exists").clone();
            cc.validate(e)?;
            let tf = transforms.get(e).ok_or_else(|| {
                physics_err(format!(
                    "entity {:?} has CharacterController without Transform",
                    e
                ))
            })?;
            let col = colliders
                .get(e)
                .ok_or_else(|| {
                    physics_err(format!(
                        "entity {:?} has CharacterController without Collider",
                        e
                    ))
                })?
                .clone();
            col.validate(e)?;
            let rot = validate_transform(e, tf)?;
            if rigid_bodies.get(e).is_some() {
                return Err(physics_err(format!(
                    "entity {:?} cannot combine CharacterController with RigidBody (remove RigidBody; CharacterController manages its own motion and already blocks dynamic bodies)",
                    e
                )));
            }
            if angular_bodies
                .as_ref()
                .is_some_and(|ab| ab.get(e).is_some())
            {
                return Err(physics_err(format!(
                    "entity {:?} cannot combine CharacterController with AngularBody",
                    e
                )));
            }
            let idx = chars.len();
            char_map.insert(e, idx);
            chars.push(CharWork {
                entity: e,
                pos: tf.translation,
                rot,
                collider: col,
                cc,
            });
        }

        // Collect all RigidBody, AngularBody, Collider, and CharacterController entities in canonical Entity order.
        let mut body_entities = std::collections::BTreeSet::new();
        for &e in rigid_bodies.entities() {
            body_entities.insert(e);
        }
        if let Some(ab) = angular_bodies.as_ref() {
            for &e in ab.entities() {
                body_entities.insert(e);
            }
        }
        for &e in colliders.entities() {
            body_entities.insert(e);
        }
        for &e in char_map.keys() {
            body_entities.insert(e);
        }

        let mut bodies = Vec::with_capacity(body_entities.len());
        for e in body_entities {
            if let Some(&ci) = char_map.get(&e) {
                // Character proxy participates as an infinite-mass obstacle against Dynamic bodies
                // in step 2; its own Transform and CharacterController are updated in step 3.
                let ch = &chars[ci];
                bodies.push(BodyState {
                    entity: e,
                    has_rigid_body: false,
                    has_angular: false,
                    is_character_proxy: true,
                    kind: BodyKind::Static,
                    pos: ch.pos,
                    rot: ch.rot,
                    rot_f64: quat_to_f64(ch.rot),
                    vel: Vec3::ZERO,
                    force: Vec3::ZERO,
                    impulse: Vec3::ZERO,
                    inv_mass: 0.0,
                    restitution: 0.0,
                    friction: 0.5,
                    linear_damping: 0.0,
                    gravity_scale: 0.0,
                    grounded: false,
                    collider: Some(ch.collider.clone()),
                    inertia_frame_f64: [0.0, 0.0, 0.0, 1.0],
                    inertia_principal: [1.0; 3],
                    inv_inertia_principal: [0.0; 3],
                    inv_inertia_world: ZERO_MAT3,
                    omega: [0.0; 3],
                    raw_angular_velocity: Vec3::ZERO,
                    torque: [0.0; 3],
                    raw_torque: Vec3::ZERO,
                    angular_impulse: [0.0; 3],
                    raw_angular_impulse: Vec3::ZERO,
                    angular_damping: 0.0,
                    max_angular_speed: 0.0,
                });
                continue;
            }
            let tf = transforms.get(e).ok_or_else(|| {
                physics_err(format!(
                    "entity {:?} has RigidBody, AngularBody, or Collider without Transform",
                    e
                ))
            })?;
            let rot = validate_transform(e, tf)?;
            let rot_f64 = quat_to_f64(rot);
            let col = match colliders.get(e) {
                Some(c) => {
                    c.validate(e)?;
                    Some(c.clone())
                }
                None => None,
            };
            let ang_opt = angular_bodies.as_ref().and_then(|ab| ab.get(e));
            if let Some(rb) = rigid_bodies.get(e) {
                rb.validate(e)?;
                let (
                    has_angular,
                    inertia_frame_f64,
                    inertia_principal,
                    inv_inertia_principal,
                    inv_inertia_world,
                    omega,
                    raw_angular_velocity,
                    torque,
                    raw_torque,
                    angular_impulse,
                    raw_angular_impulse,
                    angular_damping,
                    max_angular_speed,
                ) = if let Some(ang) = ang_opt {
                    let valid_frame = ang.validate(e)?;
                    let frame_f64 = quat_to_f64(valid_frame);
                    let principal = v3_to_f64(ang.inertia);
                    let inv_principal = if rb.kind == BodyKind::Dynamic {
                        [1.0 / principal[0], 1.0 / principal[1], 1.0 / principal[2]]
                    } else {
                        [0.0; 3]
                    };
                    let inv_world = if rb.kind == BodyKind::Dynamic {
                        world_tensor_from_principal(rot_f64, frame_f64, inv_principal)
                    } else {
                        ZERO_MAT3
                    };
                    let eff_omega = if rb.kind == BodyKind::Static {
                        [0.0; 3]
                    } else {
                        v3_to_f64(ang.angular_velocity)
                    };
                    (
                        true,
                        frame_f64,
                        principal,
                        inv_principal,
                        inv_world,
                        eff_omega,
                        ang.angular_velocity,
                        v3_to_f64(ang.torque),
                        ang.torque,
                        v3_to_f64(ang.angular_impulse),
                        ang.angular_impulse,
                        f64::from(ang.angular_damping),
                        f64::from(ang.max_angular_speed),
                    )
                } else {
                    (
                        false,
                        [0.0, 0.0, 0.0, 1.0],
                        [1.0; 3],
                        [0.0; 3],
                        ZERO_MAT3,
                        [0.0; 3],
                        Vec3::ZERO,
                        [0.0; 3],
                        Vec3::ZERO,
                        [0.0; 3],
                        Vec3::ZERO,
                        0.0,
                        0.0,
                    )
                };
                bodies.push(BodyState {
                    entity: e,
                    has_rigid_body: true,
                    has_angular,
                    is_character_proxy: false,
                    kind: rb.kind,
                    pos: tf.translation,
                    rot,
                    rot_f64,
                    vel: rb.velocity,
                    force: rb.force,
                    impulse: rb.impulse,
                    inv_mass: rb.inv_mass(),
                    restitution: rb.restitution,
                    friction: rb.friction,
                    linear_damping: rb.linear_damping,
                    gravity_scale: rb.gravity_scale,
                    grounded: false,
                    collider: col,
                    inertia_frame_f64,
                    inertia_principal,
                    inv_inertia_principal,
                    inv_inertia_world,
                    omega,
                    raw_angular_velocity,
                    torque,
                    raw_torque,
                    angular_impulse,
                    raw_angular_impulse,
                    angular_damping,
                    max_angular_speed,
                });
            } else {
                if ang_opt.is_some() {
                    return Err(physics_err(format!(
                        "entity {:?} has AngularBody without RigidBody",
                        e
                    )));
                }
                // Collider without RigidBody acts as a clean static obstacle / sensor.
                bodies.push(BodyState {
                    entity: e,
                    has_rigid_body: false,
                    has_angular: false,
                    is_character_proxy: false,
                    kind: BodyKind::Static,
                    pos: tf.translation,
                    rot,
                    rot_f64,
                    vel: Vec3::ZERO,
                    force: Vec3::ZERO,
                    impulse: Vec3::ZERO,
                    inv_mass: 0.0,
                    restitution: 0.0,
                    friction: 0.5,
                    linear_damping: 0.0,
                    gravity_scale: 0.0,
                    grounded: false,
                    collider: col,
                    inertia_frame_f64: [0.0, 0.0, 0.0, 1.0],
                    inertia_principal: [1.0; 3],
                    inv_inertia_principal: [0.0; 3],
                    inv_inertia_world: ZERO_MAT3,
                    omega: [0.0; 3],
                    raw_angular_velocity: Vec3::ZERO,
                    torque: [0.0; 3],
                    raw_torque: Vec3::ZERO,
                    angular_impulse: [0.0; 3],
                    raw_angular_impulse: Vec3::ZERO,
                    angular_damping: 0.0,
                    max_angular_speed: 0.0,
                });
            }
        }

        let mut active_constraints: Vec<ConstraintSpec> = Vec::new();
        let mut disabled_constraint_owners: Vec<Entity> = Vec::new();
        if constraints_enabled {
            let constraints_col = ctx.read::<DistanceConstraint>()?;
            let mut owner_entities: Vec<Entity> = constraints_col.entities().to_vec();
            owner_entities.sort_unstable();

            for owner in owner_entities {
                let con = constraints_col
                    .get(owner)
                    .expect("constraint exists")
                    .clone();
                con.validate(owner)?;
                if !con.enabled {
                    disabled_constraint_owners.push(owner);
                    continue;
                }
                let Ok(owner_idx) = bodies.binary_search_by_key(&owner, |b| b.entity) else {
                    return Err(physics_err(format!(
                        "entity {:?} has DistanceConstraint without Transform and RigidBody",
                        owner
                    )));
                };
                if !bodies[owner_idx].has_rigid_body || bodies[owner_idx].is_character_proxy {
                    return Err(physics_err(format!(
                        "entity {:?} DistanceConstraint requires a RigidBody owner (not a bare Collider or CharacterController)",
                        owner
                    )));
                }
                let target_idx = match con.target_entity {
                    Some(target_e) => {
                        if target_e == owner {
                            return Err(physics_err(format!(
                                "entity {:?} DistanceConstraint cannot constrain entity to itself",
                                owner
                            )));
                        }
                        let Ok(idx) = bodies.binary_search_by_key(&target_e, |b| b.entity) else {
                            return Err(physics_err(format!(
                                "entity {:?} DistanceConstraint target_entity {:?} does not exist or lacks Transform paired with RigidBody or Collider",
                                owner, target_e
                            )));
                        };
                        if bodies[idx].is_character_proxy {
                            return Err(physics_err(format!(
                                "entity {:?} DistanceConstraint cannot target CharacterController entity {:?}",
                                owner, target_e
                            )));
                        }
                        Some(idx)
                    }
                    None => None,
                };
                active_constraints.push(ConstraintSpec {
                    owner,
                    owner_idx,
                    target_idx,
                    con,
                });
            }
        }

        (
            bodies,
            chars,
            active_constraints,
            disabled_constraint_owners,
        )
    };

    let tick = ctx.tick();
    if dt == 0.0 {
        // Paused: entities validated, queued forces/impulses/torques/jumps preserved, world frozen cleanly.
        ctx.observe::<ContactImpulseTrace>(|trace| trace.commit_empty_tick(tick))?;
        ctx.observe::<ConstraintTrace>(|trace| trace.commit_empty_tick(tick))?;
        ctx.observe::<BroadphaseTrace>(|trace| trace.commit_empty_tick(tick))?;
        return Ok(());
    }

    ctx.observe::<ContactImpulseTrace>(|trace| trace.begin_staged(tick))?;
    ctx.observe::<ConstraintTrace>(|trace| trace.begin_staged(tick))?;
    ctx.observe::<BroadphaseTrace>(|trace| trace.begin_staged(tick))?;
    let substeps = cfg.substeps.max(1);
    let sub_dt = dt / (substeps as f32);
    let dt_f64 = f64::from(dt);
    let sub_dt_f64 = dt_f64 / f64::from(substeps);
    let mut max_tensions = vec![0.0_f64; active_constraints.len()];
    let mut substep_tensions = vec![0.0_f32; active_constraints.len()];
    let mut contact_map: BTreeMap<(Entity, Option<Entity>), ContactEvent> = BTreeMap::new();
    let emit_substep_contacts = ctx.can_emit::<SubstepContactEvent>();
    let mut substep_contacts: Vec<SubstepContactEvent> = Vec::new();
    let mut last_broadphase_pairs = 0u32;
    let mut contact_plan = Vec::new();

    // 2. Step RigidBody + Static/Kinematic Collider world over `cfg.substeps`.
    for step_idx in 0..substeps {
        // Snapshot start-of-substep poses only when constraints exist (for compliant implicit
        // backward-Euler evaluation).
        let (pre_2a_pos, pre_2a_rot) = if !active_constraints.is_empty() {
            (
                bodies.iter().map(|b| v3_to_f64(b.pos)).collect::<Vec<_>>(),
                bodies.iter().map(|b| b.rot_f64).collect::<Vec<_>>(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // 2a. Reset per-substep grounded flag and integrate linear/angular velocity and tentative poses.
        for b in &mut bodies {
            b.grounded = false;
            match b.kind {
                BodyKind::Static => {}
                BodyKind::Kinematic => {
                    b.vel = clamp_vec3_length(b.vel, cfg.max_speed);
                    b.pos += b.vel * sub_dt;
                    if b.has_angular {
                        b.omega = clamp_len3(b.omega, b.max_angular_speed);
                        b.rot_f64 = quat_exp_step_f64(b.rot_f64, b.omega, sub_dt_f64);
                        b.rot = f64_to_quat(b.rot_f64);
                    }
                }
                BodyKind::Dynamic => {
                    let accel = cfg.gravity * b.gravity_scale + b.force * b.inv_mass;
                    b.vel += accel * sub_dt;
                    if step_idx == 0 {
                        b.vel += b.impulse * b.inv_mass;
                    }
                    let damp = 1.0 / (1.0 + b.linear_damping * sub_dt);
                    b.vel *= damp;
                    b.vel = clamp_vec3_length(b.vel, cfg.max_speed);
                    b.pos += b.vel * sub_dt;

                    if b.has_angular {
                        let imp_ang = if step_idx == 0 {
                            b.angular_impulse
                        } else {
                            [0.0; 3]
                        };
                        let (q_next, omega_next, inv_i_next) = integrate_dynamic_angular_substep(
                            b.rot_f64,
                            b.inertia_frame_f64,
                            b.inertia_principal,
                            b.inv_inertia_principal,
                            b.omega,
                            b.torque,
                            imp_ang,
                            b.angular_damping,
                            b.max_angular_speed,
                            sub_dt_f64,
                        );
                        b.rot_f64 = q_next;
                        b.rot = f64_to_quat(q_next);
                        b.omega = omega_next;
                        b.inv_inertia_world = inv_i_next;
                    }
                }
            }
        }

        // 2b. Broadphase over all bodies carrying colliders.
        let mut sap_entries: Vec<(Entity, Aabb3)> = Vec::new();
        let mut sap_to_body: Vec<usize> = Vec::new();
        let mut shapes: Vec<Option<WorldShape>> = Vec::with_capacity(bodies.len());

        for (idx, b) in bodies.iter().enumerate() {
            if let Some(shape) = b.world_shape() {
                sap_entries.push((b.entity, shape.aabb()));
                sap_to_body.push(idx);
                shapes.push(Some(shape));
            } else {
                shapes.push(None);
            }
        }

        let (pairs, bp_counts) = broadphase_sap_with_stats(&sap_entries);
        last_broadphase_pairs = bp_counts.surviving_pairs;
        ctx.observe::<BroadphaseTrace>(|trace| {
            trace.stage_sample(BroadphaseSample {
                tick,
                pass: BroadphasePassKind::Substep(step_idx),
                sweep_axis: bp_counts.sweep_axis,
                body_count: bp_counts.body_count,
                interval_checks: bp_counts.interval_checks,
                overlap_checks: bp_counts.overlap_checks,
                surviving_pairs: bp_counts.surviving_pairs,
            });
        })?;

        // 2c. Narrowphase pair contacts + analytic floor contacts.
        let mut contacts: Vec<SolverContact> = Vec::new();
        for (sa, sb) in pairs {
            let ia = sap_to_body[sa];
            let ib = sap_to_body[sb];
            let ba = &bodies[ia];
            let bb = &bodies[ib];
            let ca = ba.collider.as_ref().expect("sap entry has collider");
            let cb = bb.collider.as_ref().expect("sap entry has collider");
            if !ca.collides_with(cb) {
                continue;
            }
            let is_sensor = ca.sensor || cb.sensor;
            if (!is_sensor || ba.is_character_proxy || bb.is_character_proxy)
                && ba.inv_mass == 0.0
                && bb.inv_mass == 0.0
            {
                continue;
            }
            if is_sensor && (ba.is_character_proxy || bb.is_character_proxy) {
                continue;
            }
            let shape_a = shapes[ia].expect("shape a");
            let shape_b = shapes[ib].expect("shape b");
            if let Some(m) = collide_shapes(shape_a, shape_b) {
                let (incoming_rel_vel, vn) =
                    if angular_enabled && (ba.has_angular || bb.has_angular) {
                        let p = v3_to_f64(m.point);
                        let ra = sub3(p, v3_to_f64(ba.pos));
                        let rb = sub3(p, v3_to_f64(bb.pos));
                        let va = point_velocity_f64(v3_to_f64(ba.vel), ba.omega, ra);
                        let vb = point_velocity_f64(v3_to_f64(bb.vel), bb.omega, rb);
                        let rv = sub3(va, vb);
                        let rel = if emit_substep_contacts {
                            f64_to_v3(rv)
                        } else {
                            Vec3::ZERO
                        };
                        (rel, dot3(rv, v3_to_f64(m.normal)) as f32)
                    } else {
                        let rv = ba.vel - bb.vel;
                        (rv, vec3_dot(rv, m.normal))
                    };
                let bounce_bias = if !is_sensor && vn < -cfg.restitution_threshold {
                    -dmath::max(ba.restitution, bb.restitution) * vn
                } else {
                    0.0
                };
                let fric = (ba.friction * bb.friction).sqrt();
                contacts.push(SolverContact {
                    idx_a: ia,
                    idx_b: Some(ib),
                    normal: m.normal,
                    point: m.point,
                    depth: m.depth,
                    incoming_rel_vel,
                    incoming_vn: vn,
                    bounce_bias,
                    friction: fric,
                    acc_normal_impulse: 0.0,
                    acc_tangent_impulse: Vec3::ZERO,
                    acc_normal_f64: 0.0,
                    acc_tangent_f64: [0.0; 3],
                    sensor: is_sensor,
                });
            }
        }

        if let Some(floor_y) = cfg.floor_y {
            for (ia, ba) in bodies.iter().enumerate() {
                if ba.is_character_proxy {
                    continue;
                }
                let Some(ca) = ba.collider.as_ref() else {
                    continue;
                };
                if ba.inv_mass == 0.0 && !ca.sensor {
                    continue;
                }
                let shape_a = shapes[ia].expect("shape a");
                if let Some(m) = collide_shape_floor(shape_a, floor_y) {
                    let (incoming_rel_vel, vn) = if angular_enabled && ba.has_angular {
                        let p = v3_to_f64(m.point);
                        let ra = sub3(p, v3_to_f64(ba.pos));
                        let va = point_velocity_f64(v3_to_f64(ba.vel), ba.omega, ra);
                        let rel = if emit_substep_contacts {
                            f64_to_v3(va)
                        } else {
                            Vec3::ZERO
                        };
                        (rel, dot3(va, v3_to_f64(m.normal)) as f32)
                    } else {
                        (ba.vel, vec3_dot(ba.vel, m.normal))
                    };
                    let bounce_bias = if !ca.sensor && vn < -cfg.restitution_threshold {
                        -ba.restitution * vn
                    } else {
                        0.0
                    };
                    contacts.push(SolverContact {
                        idx_a: ia,
                        idx_b: None,
                        normal: m.normal,
                        point: m.point,
                        depth: m.depth,
                        incoming_rel_vel,
                        incoming_vn: vn,
                        bounce_bias,
                        friction: ba.friction,
                        acc_normal_impulse: 0.0,
                        acc_tangent_impulse: Vec3::ZERO,
                        acc_normal_f64: 0.0,
                        acc_tangent_f64: [0.0; 3],
                        sensor: ca.sensor,
                    });
                }
            }
        }

        // 2c-constraints. Prepare active distance/pin constraints in canonical owner order.
        let mut prepared_constraints: Vec<PreparedConstraint> =
            Vec::with_capacity(active_constraints.len());
        for spec in &active_constraints {
            let ba = &bodies[spec.owner_idx];
            let (pre_pos_b, pre_rot_b, pos_b, rot_b) = match spec.target_idx {
                Some(ib) => {
                    let bb = &bodies[ib];
                    (
                        pre_2a_pos[ib],
                        pre_2a_rot[ib],
                        v3_to_f64(bb.pos),
                        bb.rot_f64,
                    )
                }
                None => (
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                ),
            };
            prepared_constraints.push(prepare_constraint_substep(
                &spec.con,
                spec.owner,
                spec.owner_idx,
                spec.target_idx,
                pre_2a_pos[spec.owner_idx],
                pre_2a_rot[spec.owner_idx],
                pre_pos_b,
                pre_rot_b,
                v3_to_f64(ba.pos),
                ba.rot_f64,
                pos_b,
                rot_b,
                step_idx,
                substeps,
                dt_f64,
                sub_dt_f64,
            ));
        }

        // 2d. Projected Gauss-Seidel (Sequential Impulse) velocity solver.
        let use_f64_pgs = angular_enabled || !prepared_constraints.is_empty();
        if !use_f64_pgs {
            for _ in 0..cfg.solver_iterations {
                for c in &mut contacts {
                    if c.sensor {
                        continue;
                    }
                    let inv_ma = bodies[c.idx_a].inv_mass;
                    let inv_mb = c.idx_b.map_or(0.0, |ib| bodies[ib].inv_mass);
                    let inv_sum = inv_ma + inv_mb;
                    if inv_sum <= 0.0 {
                        continue;
                    }

                    let va = bodies[c.idx_a].vel;
                    let vb = c.idx_b.map_or(Vec3::ZERO, |ib| bodies[ib].vel);
                    let rv = va - vb;

                    // Normal impulse targeting `vn >= c.bounce_bias` with accumulated clamping (>= 0).
                    let vn = vec3_dot(rv, c.normal);
                    let dj = (c.bounce_bias - vn) / inv_sum;
                    let new_j = dmath::max(c.acc_normal_impulse + dj, 0.0);
                    let delta_j = new_j - c.acc_normal_impulse;
                    c.acc_normal_impulse = new_j;

                    let imp_n = c.normal * delta_j;
                    bodies[c.idx_a].vel += imp_n * inv_ma;
                    if let Some(ib) = c.idx_b {
                        bodies[ib].vel -= imp_n * inv_mb;
                    }

                    // Coulomb tangential friction with cone clamping (unwinds stale tangent impulse if normal unloads to 0).
                    if c.friction > 0.0
                        && (c.acc_normal_impulse > 0.0 || vec3_len_sq(c.acc_tangent_impulse) > 0.0)
                    {
                        let va2 = bodies[c.idx_a].vel;
                        let vb2 = c.idx_b.map_or(Vec3::ZERO, |ib| bodies[ib].vel);
                        let rv2 = va2 - vb2;
                        let vt = rv2 - c.normal * vec3_dot(rv2, c.normal);
                        let dj_t = -vt * (1.0 / inv_sum);
                        let cand_t = c.acc_tangent_impulse + dj_t;
                        let max_t = c.friction * c.acc_normal_impulse;
                        let clamped_t = clamp_vec3_length(cand_t, max_t);
                        let delta_t = clamped_t - c.acc_tangent_impulse;
                        c.acc_tangent_impulse = clamped_t;

                        bodies[c.idx_a].vel += delta_t * inv_ma;
                        if let Some(ib) = c.idx_b {
                            bodies[ib].vel -= delta_t * inv_mb;
                        }
                    }
                }
            }
        } else if prepared_constraints.is_empty() {
            // 6-DOF rotational normal + anisotropic 2x2 Coulomb friction solve strictly in f64
            // so linear velocity and angular velocity share identical f64 precision across all
            // PGS iterations (avoiding sub-ULP f32 linear loss on fast light props).
            let mut vel_f64: Vec<[f64; 3]> = bodies.iter().map(|b| v3_to_f64(b.vel)).collect();
            // With no intervening constraints an unchanged first contact
            // sweep is a fixed point. A joint impulse could wake a quiet row.
            contact_plan::sweep_contacts(
                &mut bodies,
                &mut contacts,
                &mut vel_f64,
                cfg.solver_iterations,
                &mut contact_plan,
            );
            for (b, v) in bodies.iter_mut().zip(vel_f64) {
                if b.kind == BodyKind::Dynamic {
                    b.vel = f64_to_v3(v);
                }
            }
        } else {
            // Joint contact + constraint PGS solve strictly in f64.
            let mut vel_f64: Vec<[f64; 3]> = bodies
                .iter()
                .map(|b| {
                    if b.kind == BodyKind::Static {
                        [0.0; 3]
                    } else {
                        v3_to_f64(b.vel)
                    }
                })
                .collect();
            for _ in 0..cfg.solver_iterations {
                solve_contact_pgs_f64(&mut contacts, &mut bodies, &mut vel_f64);
                for c in &mut prepared_constraints {
                    let ia = c.owner_idx;
                    let (va, omega_a, inv_ma, inv_ia) = (
                        vel_f64[ia],
                        bodies[ia].omega,
                        f64::from(bodies[ia].inv_mass),
                        bodies[ia].inv_inertia_world,
                    );
                    let (vb, omega_b, inv_mb, inv_ib) = match c.target_idx {
                        Some(ib) if bodies[ib].kind == BodyKind::Static => {
                            ([0.0; 3], [0.0; 3], 0.0, ZERO_MAT3)
                        }
                        Some(ib) => (
                            vel_f64[ib],
                            bodies[ib].omega,
                            f64::from(bodies[ib].inv_mass),
                            bodies[ib].inv_inertia_world,
                        ),
                        None => ([0.0; 3], [0.0; 3], 0.0, ZERO_MAT3),
                    };
                    let dj = solve_constraint_velocity_f64(
                        c, va, omega_a, inv_ma, inv_ia, vb, omega_b, inv_mb, inv_ib, sub_dt_f64,
                    );
                    if bodies[ia].kind == BodyKind::Dynamic {
                        vel_f64[ia] = add3(vel_f64[ia], scale3(dj, inv_ma));
                        if bodies[ia].has_angular {
                            bodies[ia].omega =
                                add3(bodies[ia].omega, mat3_mul_vec3(inv_ia, cross3(c.r_a, dj)));
                        }
                    }
                    if let Some(ib) = c.target_idx
                        && bodies[ib].kind == BodyKind::Dynamic
                    {
                        let neg_dj = scale3(dj, -1.0);
                        vel_f64[ib] = add3(vel_f64[ib], scale3(neg_dj, inv_mb));
                        if bodies[ib].has_angular {
                            bodies[ib].omega = add3(
                                bodies[ib].omega,
                                mat3_mul_vec3(inv_ib, cross3(c.r_b, neg_dj)),
                            );
                        }
                    }
                }
            }
            for (b, v) in bodies.iter_mut().zip(vel_f64) {
                if b.kind == BodyKind::Dynamic {
                    b.vel = f64_to_v3(v);
                }
            }
        }

        // 2d-trace. Capture converged substep impulses and exact pre-Baumgarte lever arms
        // into the optional hash-invisible ContactImpulseTrace observer (zero work when detached).
        if !contacts.is_empty() {
            ctx.observe::<ContactImpulseTrace>(|trace| {
                trace.stage_substep_with(contacts.len(), |out| {
                    for c in &contacts {
                        let ent_a = bodies[c.idx_a].entity;
                        let ent_b = c.idx_b.map(|ib| bodies[ib].entity);
                        let raw_ra = c.point - bodies[c.idx_a].pos;
                        let raw_rb = c.idx_b.map(|ib| c.point - bodies[ib].pos);
                        let raw_tangent = if use_f64_pgs {
                            f64_to_v3(c.acc_tangent_f64)
                        } else {
                            c.acc_tangent_impulse
                        };
                        let (a, b, n, r_a, r_b, tangent_a) = match ent_b {
                            Some(eb) if eb < ent_a => (
                                eb,
                                Some(ent_a),
                                -c.normal,
                                raw_rb.expect("idx_b present when ent_b is Some"),
                                Some(raw_ra),
                                -raw_tangent,
                            ),
                            other => (ent_a, other, c.normal, raw_ra, raw_rb, raw_tangent),
                        };
                        let clean_depth = angular::canon_f32(dmath::clamp(c.depth, 0.0, 10_000.0));
                        let clean_normal =
                            angular::canon_f32(dmath::max(c.acc_normal_impulse, 0.0));
                        out.push(ContactImpulseSample {
                            tick,
                            substep: step_idx,
                            a,
                            b,
                            point: canon_vec3_zero(c.point),
                            normal: canon_vec3_zero(n),
                            r_a: canon_vec3_zero(r_a),
                            r_b: r_b.map(canon_vec3_zero),
                            depth: clean_depth,
                            normal_impulse: if c.sensor { 0.0 } else { clean_normal },
                            tangent_impulse_a: if c.sensor {
                                Vec3::ZERO
                            } else {
                                canon_vec3_zero(tangent_a)
                            },
                            sensor: c.sensor,
                        });
                    }
                });
            })?;

            if emit_substep_contacts {
                let start = substep_contacts.len();
                substep_contacts.reserve(contacts.len());
                for c in &contacts {
                    let ent_a = bodies[c.idx_a].entity;
                    let ent_b = c.idx_b.map(|ib| bodies[ib].entity);
                    let (a, b, n, rel_vel) = match ent_b {
                        Some(eb) if eb < ent_a => (eb, Some(ent_a), -c.normal, -c.incoming_rel_vel),
                        other => (ent_a, other, c.normal, c.incoming_rel_vel),
                    };
                    let clean_depth = angular::canon_f32(dmath::clamp(c.depth, 0.0, 10_000.0));
                    let clean_imp = if c.sensor {
                        0.0
                    } else {
                        angular::canon_f32(dmath::clamp(c.acc_normal_impulse, 0.0, 1_000_000.0))
                    };
                    substep_contacts.push(SubstepContactEvent {
                        substep: step_idx,
                        a,
                        b,
                        normal: canon_vec3_zero(n),
                        point: canon_vec3_zero(c.point),
                        depth: clean_depth,
                        relative_velocity: canon_vec3_zero(rel_vel),
                        normal_velocity: angular::canon_f32(c.incoming_vn),
                        normal_impulse: clean_imp,
                        sensor: c.sensor,
                    });
                }
                substep_contacts[start..].sort_by_key(|lhs| (lhs.a, lhs.b));
            }
        }

        if !prepared_constraints.is_empty() {
            for (idx, c) in prepared_constraints.iter().enumerate() {
                let t = constraint_tension(c, sub_dt_f64);
                if !t.is_finite() {
                    return Err(physics_err(format!(
                        "entity {:?} DistanceConstraint produced non-finite tension",
                        c.owner
                    )));
                }
                substep_tensions[idx] = clamp_tension_f32(t);
                max_tensions[idx] = dmath::max_f64(max_tensions[idx], t);
            }
            ctx.observe::<ConstraintTrace>(|trace| {
                trace.stage_substep_with(prepared_constraints.len(), |out| {
                    for (c, &t_f32) in prepared_constraints.iter().zip(&substep_tensions) {
                        out.push(ConstraintSample {
                            tick,
                            substep: step_idx,
                            owner: c.owner,
                            target: c.target,
                            mode: c.mode,
                            is_pin: c.is_pin,
                            active: c.active,
                            target_length: angular::canon_f32(c.target_length as f32),
                            distance: angular::canon_f32(c.distance as f32),
                            anchor_a: canon_vec3_zero(f64_to_v3(c.anchor_a)),
                            anchor_b: canon_vec3_zero(f64_to_v3(c.anchor_b)),
                            r_a: canon_vec3_zero(f64_to_v3(c.r_a)),
                            r_b: canon_vec3_zero(f64_to_v3(c.r_b)),
                            impulse_a: canon_vec3_zero(f64_to_v3(constraint_impulse_a(c))),
                            tension: t_f32,
                            used_fallback: c.used_fallback,
                        });
                    }
                });
            })?;
        }

        // 2e. Baumgarte positional depenetration, constraint projection, ground status, and contact recording.
        if prepared_constraints.is_empty() {
            if let Some(dx) = solve_contact_pos_napgs_f64(
                &contacts,
                None,
                &bodies,
                cfg.baumgarte,
                cfg.slop,
                cfg.solver_iterations,
            ) {
                for (b, d) in bodies.iter_mut().zip(dx) {
                    if b.kind == BodyKind::Dynamic && d != [0.0; 3] {
                        b.pos = f64_to_v3(add3(v3_to_f64(b.pos), d));
                    }
                }
            }

            for c in &contacts {
                let ent_a = bodies[c.idx_a].entity;
                let ent_b = c.idx_b.map(|ib| bodies[ib].entity);

                if !c.sensor {
                    let inv_ma = bodies[c.idx_a].inv_mass;
                    let inv_mb = c.idx_b.map_or(0.0, |ib| bodies[ib].inv_mass);
                    if inv_ma + inv_mb > 0.0 {
                        if inv_ma > 0.0 && c.normal.y >= cfg.min_ground_ny {
                            bodies[c.idx_a].grounded = true;
                        }
                        if let Some(ib) = c.idx_b
                            && inv_mb > 0.0
                            && -c.normal.y >= cfg.min_ground_ny
                        {
                            bodies[ib].grounded = true;
                        }
                    }
                }

                record_contact(
                    &mut contact_map,
                    ent_a,
                    ent_b,
                    c.normal,
                    c.point,
                    c.depth,
                    c.acc_normal_impulse,
                    c.sensor,
                );
            }
        } else {
            // Snapshot post-2a poses before compliant sync and rigid GS projection so live
            // contact penetration accounts for both displacements.
            let pos_post_2a: Vec<[f64; 3]> = bodies.iter().map(|b| v3_to_f64(b.pos)).collect();
            let mut pos_f64 = pos_post_2a.clone();

            // Partition contacts by dynamic island connectivity so dynamic islands coupled to
            // any enabled `DistanceConstraint` keep the interleaved rigid+contact GS pass while
            // unconstrained dynamic stacks/islands receive full NAPGS projection.
            let mut uf_parent: Vec<usize> = (0..bodies.len()).collect();
            let mut uf_rank = vec![0u8; bodies.len()];
            for c in &contacts {
                if c.sensor {
                    continue;
                }
                if let Some(ib) = c.idx_b
                    && bodies[c.idx_a].kind == BodyKind::Dynamic
                    && bodies[ib].kind == BodyKind::Dynamic
                {
                    uf_union(&mut uf_parent, &mut uf_rank, c.idx_a, ib);
                }
            }
            let mut constrained_root = vec![false; bodies.len()];
            for c in &prepared_constraints {
                if bodies[c.owner_idx].kind == BodyKind::Dynamic {
                    let r = uf_find(&mut uf_parent, c.owner_idx);
                    constrained_root[r] = true;
                }
                if let Some(ib) = c.target_idx
                    && bodies[ib].kind == BodyKind::Dynamic
                {
                    let r = uf_find(&mut uf_parent, ib);
                    constrained_root[r] = true;
                }
            }
            let mut unconstrained_contact = vec![false; contacts.len()];
            let mut any_unconstrained_contact = false;
            for (ci, c) in contacts.iter().enumerate() {
                if c.sensor {
                    continue;
                }
                let a_constrained = bodies[c.idx_a].kind == BodyKind::Dynamic
                    && constrained_root[uf_find(&mut uf_parent, c.idx_a)];
                let b_constrained = c.idx_b.is_some_and(|ib| {
                    bodies[ib].kind == BodyKind::Dynamic
                        && constrained_root[uf_find(&mut uf_parent, ib)]
                });
                if !a_constrained && !b_constrained {
                    unconstrained_contact[ci] = true;
                    any_unconstrained_contact = true;
                }
            }

            // Step 1: Apply compliant (`compliance > 0.0`) post-2d implicit-Euler position +
            // rotation sync so `x_next = x_free + h * inv_m * J_compliant = x_k + h * v_next`.
            let mut dv_comp = vec![[0.0_f64; 3]; bodies.len()];
            let mut d_omega_comp = vec![[0.0_f64; 3]; bodies.len()];
            let mut any_comp = false;
            for c in &prepared_constraints {
                if c.compliance <= 0.0 || !c.active {
                    continue;
                }
                let j = constraint_impulse_a(c);
                if j == [0.0; 3] {
                    continue;
                }
                let ia = c.owner_idx;
                if bodies[ia].kind == BodyKind::Dynamic {
                    let inv_ma = f64::from(bodies[ia].inv_mass);
                    dv_comp[ia] = add3(dv_comp[ia], scale3(j, inv_ma));
                    if bodies[ia].has_angular {
                        d_omega_comp[ia] = add3(
                            d_omega_comp[ia],
                            mat3_mul_vec3(bodies[ia].inv_inertia_world, cross3(c.r_a, j)),
                        );
                    }
                    any_comp = true;
                }
                if let Some(ib) = c.target_idx
                    && bodies[ib].kind == BodyKind::Dynamic
                {
                    let neg_j = scale3(j, -1.0);
                    let inv_mb = f64::from(bodies[ib].inv_mass);
                    dv_comp[ib] = add3(dv_comp[ib], scale3(neg_j, inv_mb));
                    if bodies[ib].has_angular {
                        d_omega_comp[ib] = add3(
                            d_omega_comp[ib],
                            mat3_mul_vec3(bodies[ib].inv_inertia_world, cross3(c.r_b, neg_j)),
                        );
                    }
                    any_comp = true;
                }
            }
            if any_comp {
                for (i, b) in bodies.iter_mut().enumerate() {
                    if b.kind != BodyKind::Dynamic {
                        continue;
                    }
                    if dv_comp[i] != [0.0; 3] {
                        pos_f64[i] = add3(pos_f64[i], scale3(dv_comp[i], sub_dt_f64));
                    }
                    if b.has_angular && d_omega_comp[i] != [0.0; 3] {
                        b.rot_f64 = quat_exp_step_f64(b.rot_f64, d_omega_comp[i], sub_dt_f64);
                        b.rot = f64_to_quat(b.rot_f64);
                    }
                }
            }

            // Step 2: Live deterministic Gauss-Seidel rigid projection + contact depenetration
            // for constrained islands.
            const POS_GS_ITERS: usize = 4;
            let slop_f64 = f64::from(cfg.slop);
            let baumgarte_f64 = f64::from(cfg.baumgarte);
            for _ in 0..POS_GS_ITERS {
                for c in &prepared_constraints {
                    if c.compliance != 0.0 {
                        continue;
                    }
                    let ia = c.owner_idx;
                    let inv_ma = if bodies[ia].kind == BodyKind::Dynamic {
                        f64::from(bodies[ia].inv_mass)
                    } else {
                        0.0
                    };
                    let (pos_b, rot_b, inv_mb) = match c.target_idx {
                        Some(ib) => {
                            let imb = if bodies[ib].kind == BodyKind::Dynamic {
                                f64::from(bodies[ib].inv_mass)
                            } else {
                                0.0
                            };
                            (pos_f64[ib], bodies[ib].rot_f64, imb)
                        }
                        None => ([0.0; 3], [0.0, 0.0, 0.0, 1.0], 0.0),
                    };
                    let (dp_a, dp_b) = constraint_pos_correction_live_f64(
                        c,
                        pos_f64[ia],
                        bodies[ia].rot_f64,
                        pos_b,
                        rot_b,
                        inv_ma,
                        inv_mb,
                    );
                    if bodies[ia].kind == BodyKind::Dynamic && dp_a != [0.0; 3] {
                        pos_f64[ia] = add3(pos_f64[ia], dp_a);
                    }
                    if let Some(ib) = c.target_idx
                        && bodies[ib].kind == BodyKind::Dynamic
                        && dp_b != [0.0; 3]
                    {
                        pos_f64[ib] = add3(pos_f64[ib], dp_b);
                    }
                }
                for (ci, c) in contacts.iter().enumerate() {
                    if c.sensor || unconstrained_contact[ci] {
                        continue;
                    }
                    let inv_ma = f64::from(bodies[c.idx_a].inv_mass);
                    let inv_mb = c.idx_b.map_or(0.0, |ib| f64::from(bodies[ib].inv_mass));
                    let inv_sum = inv_ma + inv_mb;
                    if inv_sum <= 0.0 {
                        continue;
                    }
                    let n = v3_to_f64(c.normal);
                    let dp_a = sub3(pos_f64[c.idx_a], pos_post_2a[c.idx_a]);
                    let dp_b = c
                        .idx_b
                        .map_or([0.0; 3], |ib| sub3(pos_f64[ib], pos_post_2a[ib]));
                    // `c.normal` points from b toward a, so `(dp_a - dp_b) · n` increases separation.
                    let sep_delta = dot3(sub3(dp_a, dp_b), n);
                    let pen_live = f64::from(c.depth) - sep_delta;
                    let init_uncorrected =
                        dmath::max_f64(f64::from(c.depth) - slop_f64, 0.0) * (1.0 - baumgarte_f64);
                    let corr_need = (pen_live - slop_f64) - init_uncorrected;
                    if corr_need > 0.0 {
                        let corr_mag = corr_need / inv_sum;
                        let corr = scale3(n, corr_mag);
                        if bodies[c.idx_a].kind == BodyKind::Dynamic {
                            pos_f64[c.idx_a] = add3(pos_f64[c.idx_a], scale3(corr, inv_ma));
                        }
                        if let Some(ib) = c.idx_b
                            && bodies[ib].kind == BodyKind::Dynamic
                        {
                            pos_f64[ib] = sub3(pos_f64[ib], scale3(corr, inv_mb));
                        }
                    }
                }
            }

            if any_unconstrained_contact
                && let Some(dx) = solve_contact_pos_napgs_f64(
                    &contacts,
                    Some(&unconstrained_contact),
                    &bodies,
                    cfg.baumgarte,
                    cfg.slop,
                    cfg.solver_iterations,
                )
            {
                for (i, d) in dx.into_iter().enumerate() {
                    if bodies[i].kind == BodyKind::Dynamic && d != [0.0; 3] {
                        pos_f64[i] = add3(pos_f64[i], d);
                    }
                }
            }

            for ((b, p), orig) in bodies.iter_mut().zip(pos_f64).zip(pos_post_2a) {
                if b.kind == BodyKind::Dynamic && p != orig {
                    b.pos = f64_to_v3(p);
                }
            }

            // Step 3: Ground status flags and contact event recording.
            for c in &contacts {
                let ent_a = bodies[c.idx_a].entity;
                let ent_b = c.idx_b.map(|ib| bodies[ib].entity);
                if !c.sensor {
                    let inv_ma = bodies[c.idx_a].inv_mass;
                    let inv_mb = c.idx_b.map_or(0.0, |ib| bodies[ib].inv_mass);
                    if inv_ma + inv_mb > 0.0 {
                        if inv_ma > 0.0 && c.normal.y >= cfg.min_ground_ny {
                            bodies[c.idx_a].grounded = true;
                        }
                        if let Some(ib) = c.idx_b
                            && inv_mb > 0.0
                            && -c.normal.y >= cfg.min_ground_ny
                        {
                            bodies[ib].grounded = true;
                        }
                    }
                }
                record_contact(
                    &mut contact_map,
                    ent_a,
                    ent_b,
                    c.normal,
                    c.point,
                    c.depth,
                    c.acc_normal_impulse,
                    c.sensor,
                );
            }
        }

        for b in &mut bodies {
            if b.kind == BodyKind::Dynamic {
                b.vel = clamp_vec3_length(b.vel, cfg.max_speed);
                if b.has_angular {
                    b.omega = clamp_len3(b.omega, b.max_angular_speed);
                }
            }
        }
    }

    // 2f. Measure true post-correction residual penetration on final body poses.
    let (mut max_penetration, residual_counts) =
        measure_body_residual_penetration(&bodies, cfg.floor_y);
    ctx.observe::<BroadphaseTrace>(|trace| {
        trace.stage_sample(BroadphaseSample {
            tick,
            pass: BroadphasePassKind::Residual,
            sweep_axis: residual_counts.sweep_axis,
            body_count: residual_counts.body_count,
            interval_checks: residual_counts.interval_checks,
            overlap_checks: residual_counts.overlap_checks,
            surviving_pairs: residual_counts.surviving_pairs,
        });
    })?;

    // 3. Step CharacterControllers against canonically ordered world obstacles (and other characters).
    if !chars.is_empty() {
        let mut obstacles: Vec<Obstacle> = Vec::with_capacity(bodies.len() + chars.len());
        for b in &bodies {
            if b.is_character_proxy {
                continue;
            }
            if let (Some(col), Some(shape)) = (b.collider.as_ref(), b.world_shape()) {
                obstacles.push(Obstacle {
                    entity: b.entity,
                    shape,
                    aabb: shape.aabb(),
                    layer: col.layer,
                    mask: col.mask,
                    sensor: col.sensor,
                });
            }
        }
        for ch in &chars {
            let shape = WorldShape::from_pose(ch.pos, ch.rot, &ch.collider);
            obstacles.push(Obstacle {
                entity: ch.entity,
                shape,
                aabb: shape.aabb(),
                layer: ch.collider.layer,
                mask: ch.collider.mask,
                sensor: ch.collider.sensor,
            });
        }
        // Sort obstacles canonically by Entity so hit tie-breaking is order-independent.
        obstacles.sort_by_key(|o| o.entity);
        let char_obs_idx: Vec<usize> = chars
            .iter()
            .map(|ch| {
                obstacles
                    .binary_search_by_key(&ch.entity, |o| o.entity)
                    .expect("character present in obstacles")
            })
            .collect();

        for ci in 0..chars.len() {
            let pen = step_character(&mut chars[ci], &obstacles, &cfg, dt, &mut contact_map);
            max_penetration = dmath::max(max_penetration, pen);
            // Update this character's obstacle entry so subsequent characters collide against its updated pose.
            let updated_shape =
                WorldShape::from_pose(chars[ci].pos, chars[ci].rot, &chars[ci].collider);
            let oi = char_obs_idx[ci];
            obstacles[oi].shape = updated_shape;
            obstacles[oi].aabb = updated_shape.aabb();
        }
    }

    // 4. Write updated state back to ECS columns in deterministic order and verify finiteness.
    for b in &bodies {
        if !b.pos.is_finite()
            || !b.vel.is_finite()
            || !b.rot.is_finite()
            || !b.omega[0].is_finite()
            || !b.omega[1].is_finite()
            || !b.omega[2].is_finite()
        {
            return Err(physics_err(format!(
                "entity {:?} produced non-finite physics state",
                b.entity
            )));
        }
    }
    for ch in &chars {
        if !ch.pos.is_finite() || !ch.cc.vertical_velocity.is_finite() {
            return Err(physics_err(format!(
                "entity {:?} CharacterController produced non-finite state",
                ch.entity
            )));
        }
    }

    let mut tension_updates: Vec<(Entity, f32)> =
        Vec::with_capacity(active_constraints.len() + disabled_constraint_owners.len());
    for (spec, &t) in active_constraints.iter().zip(&max_tensions) {
        if !t.is_finite() {
            return Err(physics_err(format!(
                "entity {:?} DistanceConstraint produced non-finite tension",
                spec.owner
            )));
        }
        let next_tension = clamp_tension_f32(t);
        if !next_tension.is_finite() {
            return Err(physics_err(format!(
                "entity {:?} DistanceConstraint produced non-finite clamped tension",
                spec.owner
            )));
        }
        tension_updates.push((spec.owner, next_tension));
    }
    for &owner in &disabled_constraint_owners {
        tension_updates.push((owner, 0.0));
    }

    {
        let mut transforms = ctx.write::<Transform>()?;
        let mut rigid_bodies = ctx.write::<RigidBody>()?;
        let mut controllers = ctx.write::<CharacterController>()?;
        let mut angular_bodies = if angular_enabled {
            Some(ctx.write::<AngularBody>()?)
        } else {
            None
        };

        for b in &bodies {
            if b.kind != BodyKind::Static {
                let want_rot = b.has_angular;
                let needs_tf = transforms.get(b.entity).is_some_and(|tf| {
                    tf.translation != b.pos || (want_rot && tf.rotation != b.rot)
                });
                if needs_tf && let Some(mut tf) = transforms.get_mut(b.entity) {
                    tf.translation = b.pos;
                    if want_rot {
                        tf.rotation = b.rot;
                    }
                }
            }
            if b.has_rigid_body {
                let next_vel = clamp_vec3_components(b.vel, 10_000.0);
                let next_force = if b.kind == BodyKind::Dynamic {
                    Vec3::ZERO
                } else {
                    b.force
                };
                let next_impulse = if b.kind == BodyKind::Dynamic {
                    Vec3::ZERO
                } else {
                    b.impulse
                };
                let needs_write = rigid_bodies.get(b.entity).is_some_and(|rb| {
                    rb.velocity != next_vel
                        || rb.force != next_force
                        || rb.impulse != next_impulse
                        || rb.grounded != b.grounded
                });
                if needs_write && let Some(mut rb) = rigid_bodies.get_mut(b.entity) {
                    rb.velocity = next_vel;
                    rb.force = next_force;
                    rb.impulse = next_impulse;
                    rb.grounded = b.grounded;
                }
            }
            if b.has_angular
                && let Some(ang_col) = angular_bodies.as_mut()
            {
                let next_omega = if b.kind == BodyKind::Static {
                    b.raw_angular_velocity
                } else {
                    clamp_vec3_components(f64_to_v3(b.omega), 1_000.0)
                };
                let next_torque = if b.kind == BodyKind::Dynamic {
                    Vec3::ZERO
                } else {
                    b.raw_torque
                };
                let next_ang_imp = if b.kind == BodyKind::Dynamic {
                    Vec3::ZERO
                } else {
                    b.raw_angular_impulse
                };
                let needs_write = ang_col.get(b.entity).is_some_and(|ab| {
                    ab.angular_velocity != next_omega
                        || ab.torque != next_torque
                        || ab.angular_impulse != next_ang_imp
                });
                if needs_write && let Some(mut ab) = ang_col.get_mut(b.entity) {
                    ab.angular_velocity = next_omega;
                    ab.torque = next_torque;
                    ab.angular_impulse = next_ang_imp;
                }
            }
        }

        for ch in &chars {
            if transforms
                .get(ch.entity)
                .is_some_and(|tf| tf.translation != ch.pos)
                && let Some(mut tf) = transforms.get_mut(ch.entity)
            {
                tf.translation = ch.pos;
            }
            if controllers.get(ch.entity).is_some_and(|cc| *cc != ch.cc)
                && let Some(mut cc) = controllers.get_mut(ch.entity)
            {
                *cc = ch.cc.clone();
            }
        }

        if constraints_enabled && !tension_updates.is_empty() {
            let mut constraints_col = ctx.write::<DistanceConstraint>()?;
            for (owner, next_tension) in tension_updates {
                if constraints_col
                    .get(owner)
                    .is_some_and(|con| con.last_tension.to_bits() != next_tension.to_bits())
                    && let Some(mut con) = constraints_col.get_mut(owner)
                {
                    con.last_tension = next_tension;
                }
            }
        }
    }

    // 5. Emit canonical sorted ContactEvents (and opt-in SubstepContactEvents) and update PhysicsTelemetry.
    let contact_count = contact_map.len().min(u32::MAX as usize) as u32;
    for (_key, ev) in contact_map {
        ctx.send(ev)?;
    }
    if emit_substep_contacts {
        for ev in substep_contacts {
            ctx.send(ev)?;
        }
    }

    {
        let mut tel = ctx.res_mut::<PhysicsTelemetry>()?;
        tel.steps = tel.steps.saturating_add(1);
        tel.active_bodies = bodies
            .iter()
            .filter(|b| b.has_rigid_body)
            .count()
            .min(u32::MAX as usize) as u32;
        tel.active_characters = chars.len().min(u32::MAX as usize) as u32;
        tel.broadphase_pairs = last_broadphase_pairs;
        tel.contact_count = contact_count;
        tel.max_penetration = dmath::clamp(max_penetration, 0.0, 10_000.0);
    }

    ctx.observe::<ContactImpulseTrace>(|trace| trace.commit_staged())?;
    ctx.observe::<ConstraintTrace>(|trace| trace.commit_staged())?;
    ctx.observe::<BroadphaseTrace>(|trace| trace.commit_staged())?;
    Ok(())
}

/// One PGS sweep over all non-sensor contacts strictly in `f64` (normal + anisotropic 2x2
/// Coulomb friction), shared between the 6-DOF contact-only path and the joint constraint path.
fn solve_contact_pgs_f64(
    contacts: &mut [SolverContact],
    bodies: &mut [BodyState],
    vel_f64: &mut [[f64; 3]],
) {
    for c in contacts {
        if c.sensor {
            continue;
        }
        let inv_ma = f64::from(bodies[c.idx_a].inv_mass);
        let inv_mb = c.idx_b.map_or(0.0, |ib| f64::from(bodies[ib].inv_mass));
        let inv_ia = bodies[c.idx_a].inv_inertia_world;
        let inv_ib = c.idx_b.map_or(ZERO_MAT3, |ib| bodies[ib].inv_inertia_world);

        let n = v3_to_f64(c.normal);
        let p = v3_to_f64(c.point);
        let ra = sub3(p, v3_to_f64(bodies[c.idx_a].pos));
        let rb = c
            .idx_b
            .map_or([0.0; 3], |ib| sub3(p, v3_to_f64(bodies[ib].pos)));

        let rn_a = cross3(ra, n);
        let rn_b = cross3(rb, n);
        let k_n = inv_ma
            + inv_mb
            + dot3(rn_a, mat3_mul_vec3(inv_ia, rn_a))
            + dot3(rn_b, mat3_mul_vec3(inv_ib, rn_b));
        if k_n <= 0.0 {
            continue;
        }

        let va = point_velocity_f64(vel_f64[c.idx_a], bodies[c.idx_a].omega, ra);
        let vb = c.idx_b.map_or([0.0; 3], |ib| {
            point_velocity_f64(vel_f64[ib], bodies[ib].omega, rb)
        });
        let vn = dot3(sub3(va, vb), n);
        let dj = (f64::from(c.bounce_bias) - vn) / k_n;
        let new_j = dmath::max_f64(c.acc_normal_f64 + dj, 0.0);
        let delta_j = new_j - c.acc_normal_f64;
        c.acc_normal_f64 = new_j;
        c.acc_normal_impulse = angular::canon_f32(new_j as f32);

        if delta_j != 0.0 {
            let imp_n = scale3(n, delta_j);
            vel_f64[c.idx_a] = add3(vel_f64[c.idx_a], scale3(imp_n, inv_ma));
            bodies[c.idx_a].omega = add3(
                bodies[c.idx_a].omega,
                mat3_mul_vec3(inv_ia, cross3(ra, imp_n)),
            );
            if let Some(ib) = c.idx_b {
                vel_f64[ib] = sub3(vel_f64[ib], scale3(imp_n, inv_mb));
                bodies[ib].omega = sub3(bodies[ib].omega, mat3_mul_vec3(inv_ib, cross3(rb, imp_n)));
            }
        }

        if c.friction > 0.0
            && (c.acc_normal_f64 > 0.0 || dot3(c.acc_tangent_f64, c.acc_tangent_f64) > 0.0)
        {
            let (t1, t2) = tangent_basis_f64(n);
            let va2 = point_velocity_f64(vel_f64[c.idx_a], bodies[c.idx_a].omega, ra);
            let vb2 = c.idx_b.map_or([0.0; 3], |ib| {
                point_velocity_f64(vel_f64[ib], bodies[ib].omega, rb)
            });
            let rv2 = sub3(va2, vb2);
            let vt1 = dot3(rv2, t1);
            let vt2 = dot3(rv2, t2);

            let rt1_a = cross3(ra, t1);
            let rt2_a = cross3(ra, t2);
            let rt1_b = cross3(rb, t1);
            let rt2_b = cross3(rb, t2);
            let inv_m_sum = inv_ma + inv_mb;
            let a00 = inv_m_sum
                + dot3(rt1_a, mat3_mul_vec3(inv_ia, rt1_a))
                + dot3(rt1_b, mat3_mul_vec3(inv_ib, rt1_b));
            let a11 = inv_m_sum
                + dot3(rt2_a, mat3_mul_vec3(inv_ia, rt2_a))
                + dot3(rt2_b, mat3_mul_vec3(inv_ib, rt2_b));
            let a01 = dot3(rt1_a, mat3_mul_vec3(inv_ia, rt2_a))
                + dot3(rt1_b, mat3_mul_vec3(inv_ib, rt2_b));
            let det = a00 * a11 - a01 * a01;

            let (dj1, dj2) = if det > 1.0e-24 {
                (
                    -(a11 * vt1 - a01 * vt2) / det,
                    -(-a01 * vt1 + a00 * vt2) / det,
                )
            } else {
                (0.0, 0.0)
            };
            let cand_t = add3(c.acc_tangent_f64, add3(scale3(t1, dj1), scale3(t2, dj2)));
            let max_t = f64::from(c.friction) * c.acc_normal_f64;
            let clamped_t = clamp_len3(cand_t, max_t);
            let delta_t = sub3(clamped_t, c.acc_tangent_f64);
            c.acc_tangent_f64 = clamped_t;

            if dot3(delta_t, delta_t) > 0.0 {
                vel_f64[c.idx_a] = add3(vel_f64[c.idx_a], scale3(delta_t, inv_ma));
                bodies[c.idx_a].omega = add3(
                    bodies[c.idx_a].omega,
                    mat3_mul_vec3(inv_ia, cross3(ra, delta_t)),
                );
                if let Some(ib) = c.idx_b {
                    vel_f64[ib] = sub3(vel_f64[ib], scale3(delta_t, inv_mb));
                    bodies[ib].omega =
                        sub3(bodies[ib].omega, mat3_mul_vec3(inv_ib, cross3(rb, delta_t)));
                }
            }
        }
    }
}

#[inline]
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[inline]
fn uf_union(parent: &mut [usize], rank: &mut [u8], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return;
    }
    if rank[ra] < rank[rb] {
        parent[ra] = rb;
    } else if rank[ra] > rank[rb] {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra] = rank[ra].saturating_add(1);
    }
}

#[derive(Clone, Copy)]
struct PosRow {
    idx_a: usize,
    idx_b: Option<usize>,
    inv_ma: f64,
    inv_mb: f64,
    n: [f64; 3],
    rhs: f64,
    diag: f64,
    inv_diag: f64,
}

#[inline]
fn sweep_pos_row(row: &PosRow, lam_c: &mut f64, dx: &mut [[f64; 3]]) -> f64 {
    let dxa = dx[row.idx_a];
    let dxb = row.idx_b.map_or([0.0; 3], |ib| dx[ib]);
    let sep = dot3(sub3(dxa, dxb), row.n);
    let old = *lam_c;
    let cand = old + (row.rhs - sep) * row.inv_diag;
    let new_lam = dmath::max_f64(cand, 0.0);
    let dl = new_lam - old;
    if dl != 0.0 {
        *lam_c = new_lam;
        let n = row.n;
        if row.inv_ma > 0.0 {
            let s = dl * row.inv_ma;
            dx[row.idx_a][0] += s * n[0];
            dx[row.idx_a][1] += s * n[1];
            dx[row.idx_a][2] += s * n[2];
        }
        if let Some(ib) = row.idx_b
            && row.inv_mb > 0.0
        {
            let s = dl * row.inv_mb;
            dx[ib][0] -= s * n[0];
            dx[ib][1] -= s * n[1];
            dx[ib][2] -= s * n[2];
        }
        dl.abs() * row.diag
    } else {
        0.0
    }
}

#[inline]
fn zero_island_dx(rows: &[PosRow], dx: &mut [[f64; 3]]) {
    for row in rows {
        if row.inv_ma > 0.0 {
            dx[row.idx_a] = [0.0; 3];
        }
        if let Some(ib) = row.idx_b
            && row.inv_mb > 0.0
        {
            dx[ib] = [0.0; 3];
        }
    }
}

#[inline]
fn add_pos_dx(rows: &[PosRow], lam: &[f64], dx: &mut [[f64; 3]]) {
    for (row, &lc) in rows.iter().zip(lam) {
        if lc != 0.0 {
            let n = row.n;
            if row.inv_ma > 0.0 {
                let s = lc * row.inv_ma;
                dx[row.idx_a][0] += s * n[0];
                dx[row.idx_a][1] += s * n[1];
                dx[row.idx_a][2] += s * n[2];
            }
            if let Some(ib) = row.idx_b
                && row.inv_mb > 0.0
            {
                let s = lc * row.inv_mb;
                dx[ib][0] -= s * n[0];
                dx[ib][1] -= s * n[1];
                dx[ib][2] -= s * n[2];
            }
        }
    }
}

/// Stateless `f64` per-island symmetric Nesterov-accelerated projected Gauss-Seidel
/// (NAPGS) positional depenetration solver for linear contact LCPs:
///
/// Solves independently per dynamic contact island for `λ >= 0` satisfying
/// `(J M⁻¹ Jᵀ λ)_c >= rhs_c` and complementarity `λ_c * ((J M⁻¹ Jᵀ λ)_c - rhs_c) = 0`,
/// where `rhs_c = baumgarte * (depth_c - slop)` for `depth_c > slop` and
/// `rhs_c = depth_c - slop <= 0` for `depth_c <= slop`. Sub-slop contacts stay inactive
/// on their own while automatically engaging if coupled neighbors push into them.
///
/// Active rows are partitioned into dynamic-body connected components via `uf_find` so
/// each island runs its own iteration budget, convergence check, O'Donoghue-Candès
/// adaptive momentum restart (in diagonal-scaled displacement units `diag_c * λ_c`),
/// and non-converged symmetric endpoint average `0.5 * (λ_fwd + λ_bwd)`:
/// - Inactive islands (`rhs <= 0` for all rows) take zero iterations.
/// - Single-contact islands solve directly in one exact step (`λ = rhs / diag`).
/// - Unrelated islands (such as a distant infeasible static vise or heavy impact) never
///   perturb another island's restart schedule, convergence, or final `Transform` bits.
fn solve_contact_pos_napgs_f64(
    contacts: &[SolverContact],
    include_mask: Option<&[bool]>,
    bodies: &[BodyState],
    baumgarte: f32,
    slop: f32,
    solver_iterations: u32,
) -> Option<Vec<[f64; 3]>> {
    if baumgarte <= 0.0 || contacts.is_empty() {
        return None;
    }

    let slop_f64 = f64::from(slop);
    let baumgarte_f64 = f64::from(baumgarte);

    let mut rows = Vec::with_capacity(contacts.len());
    let mut any_positive_rhs = false;

    for (ci, c) in contacts.iter().enumerate() {
        if c.sensor {
            continue;
        }
        if let Some(mask) = include_mask
            && !mask[ci]
        {
            continue;
        }
        let inv_ma = if bodies[c.idx_a].kind == BodyKind::Dynamic {
            f64::from(bodies[c.idx_a].inv_mass)
        } else {
            0.0
        };
        let inv_mb = c.idx_b.map_or(0.0, |ib| {
            if bodies[ib].kind == BodyKind::Dynamic {
                f64::from(bodies[ib].inv_mass)
            } else {
                0.0
            }
        });
        let n = v3_to_f64(c.normal);
        let n_sq = dot3(n, n);
        if !n_sq.is_finite() || !(0.25..=4.0).contains(&n_sq) {
            continue;
        }
        let diag = (inv_ma + inv_mb) * n_sq;
        if diag <= 1.0e-18 || !diag.is_finite() {
            continue;
        }
        let depth_minus_slop = f64::from(c.depth) - slop_f64;
        if !depth_minus_slop.is_finite() {
            continue;
        }
        let rhs = if depth_minus_slop > 0.0 {
            depth_minus_slop * baumgarte_f64
        } else {
            depth_minus_slop
        };
        if !rhs.is_finite() {
            continue;
        }
        if rhs > 0.0 {
            any_positive_rhs = true;
        }
        rows.push(PosRow {
            idx_a: c.idx_a,
            idx_b: c.idx_b,
            inv_ma,
            inv_mb,
            n,
            rhs,
            diag,
            inv_diag: 1.0 / diag,
        });
    }

    if !any_positive_rhs {
        return None;
    }

    let n_bodies = bodies.len();

    // Partition rows into dynamic-body connected components in canonical order.
    let mut uf_parent: Vec<usize> = (0..n_bodies).collect();
    let mut uf_rank = vec![0u8; n_bodies];
    for row in &rows {
        if let Some(ib) = row.idx_b
            && row.inv_ma > 0.0
            && row.inv_mb > 0.0
        {
            uf_union(&mut uf_parent, &mut uf_rank, row.idx_a, ib);
        }
    }
    let mut root_to_island = vec![usize::MAX; n_bodies];
    let mut islands: Vec<Vec<usize>> = Vec::new();
    let mut island_has_pos: Vec<bool> = Vec::new();
    for (ri, row) in rows.iter().enumerate() {
        let dyn_idx = if row.inv_ma > 0.0 {
            row.idx_a
        } else {
            row.idx_b.expect("row with diag > 0 has a dynamic body")
        };
        let root = uf_find(&mut uf_parent, dyn_idx);
        let isl = if root_to_island[root] == usize::MAX {
            let id = islands.len();
            root_to_island[root] = id;
            islands.push(Vec::new());
            island_has_pos.push(false);
            id
        } else {
            root_to_island[root]
        };
        islands[isl].push(ri);
        if row.rhs > 0.0 {
            island_has_pos[isl] = true;
        }
    }

    const CONV_TOL: f64 = 1.0e-7;
    let max_iters = (solver_iterations as usize).saturating_mul(4).clamp(1, 64);

    // Dynamic bodies across distinct islands are disjoint, so one shared `dx` vector holds
    // all islands' displacements while per-island zero/rebuild stays O(island_rows).
    let mut dx = vec![[0.0_f64; 3]; n_bodies];
    let mut island_rows: Vec<PosRow> = Vec::new();
    let mut lam: Vec<f64> = Vec::new();
    let mut y: Vec<f64> = Vec::new();
    let mut y_start: Vec<f64> = Vec::new();
    let mut lam_fwd_last: Vec<f64> = Vec::new();

    for (isl_idx, row_indices) in islands.iter().enumerate() {
        if !island_has_pos[isl_idx] {
            continue;
        }
        let m = row_indices.len();
        if m == 1 {
            let row = rows[row_indices[0]];
            let lc = dmath::max_f64(row.rhs * row.inv_diag, 0.0);
            if lc != 0.0 {
                let n = row.n;
                if row.inv_ma > 0.0 {
                    let s = lc * row.inv_ma;
                    dx[row.idx_a][0] += s * n[0];
                    dx[row.idx_a][1] += s * n[1];
                    dx[row.idx_a][2] += s * n[2];
                }
                if let Some(ib) = row.idx_b
                    && row.inv_mb > 0.0
                {
                    let s = lc * row.inv_mb;
                    dx[ib][0] -= s * n[0];
                    dx[ib][1] -= s * n[1];
                    dx[ib][2] -= s * n[2];
                }
            }
            continue;
        }

        island_rows.clear();
        island_rows.reserve(m);
        for &ri in row_indices {
            island_rows.push(rows[ri]);
        }

        lam.clear();
        lam.resize(m, 0.0);
        y.clear();
        y.resize(m, 0.0);
        y_start.clear();
        y_start.resize(m, 0.0);
        lam_fwd_last.clear();

        let mut t = 1.0_f64;
        let mut converged = false;

        for it in 0..max_iters {
            y_start.copy_from_slice(&y);

            for (c, row) in island_rows.iter().enumerate() {
                sweep_pos_row(row, &mut y[c], &mut dx);
            }
            if it + 1 == max_iters {
                lam_fwd_last.extend_from_slice(&y);
            }

            let mut max_back = 0.0_f64;
            for (c, row) in island_rows.iter().enumerate().rev() {
                let change = sweep_pos_row(row, &mut y[c], &mut dx);
                max_back = dmath::max_f64(max_back, change);
            }

            let mut max_step = 0.0_f64;
            let mut restart_dot = 0.0_f64;
            for c in 0..m {
                let diff = y[c] - lam[c];
                let d = island_rows[c].diag;
                let step_disp = diff.abs() * d;
                max_step = dmath::max_f64(max_step, step_disp);
                let grad_disp = (y_start[c] - y[c]) * d;
                restart_dot += grad_disp * (diff * d);
            }

            if max_back <= CONV_TOL && (it == 0 || max_step <= CONV_TOL) {
                lam.copy_from_slice(&y);
                converged = true;
                break;
            }

            if it + 1 == max_iters {
                lam.copy_from_slice(&y);
                break;
            }

            let (t_next, beta) = if restart_dot > 0.0 {
                (1.0_f64, 0.0_f64)
            } else {
                let tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
                (tn, (t - 1.0) / tn)
            };

            if beta > 0.0 {
                for c in 0..m {
                    let lam_new_c = y[c];
                    let yc = lam_new_c + beta * (lam_new_c - lam[c]);
                    lam[c] = lam_new_c;
                    y[c] = dmath::max_f64(yc, 0.0);
                }
                zero_island_dx(&island_rows, &mut dx);
                add_pos_dx(&island_rows, &y, &mut dx);
            } else {
                lam.copy_from_slice(&y);
            }
            t = t_next;
        }

        // Recompute exact canonical-order displacement for this island from final `lam`
        // (averaging forward and backward endpoints when `max_iters` expired without converging).
        if !converged && lam_fwd_last.len() == m {
            for c in 0..m {
                lam[c] = 0.5 * (lam_fwd_last[c] + lam[c]);
            }
        }
        zero_island_dx(&island_rows, &mut dx);
        add_pos_dx(&island_rows, &lam, &mut dx);
    }

    Some(dx)
}

/// Evaluates true post-step residual solid penetration on final rigid-body poses alongside
/// broadphase sweep diagnostics.
fn measure_body_residual_penetration(
    bodies: &[BodyState],
    floor_y: Option<f32>,
) -> (f32, BroadphaseSweepCounts) {
    let mut sap_entries: Vec<(Entity, Aabb3)> = Vec::new();
    let mut sap_to_body: Vec<usize> = Vec::new();
    let mut shapes: Vec<Option<WorldShape>> = Vec::with_capacity(bodies.len());

    for (idx, b) in bodies.iter().enumerate() {
        if let Some(shape) = b.world_shape() {
            sap_entries.push((b.entity, shape.aabb()));
            sap_to_body.push(idx);
            shapes.push(Some(shape));
        } else {
            shapes.push(None);
        }
    }

    let (pairs, bp_counts) = broadphase_sap_with_stats(&sap_entries);
    let mut max_pen = 0.0_f32;
    for (sa, sb) in pairs {
        let ia = sap_to_body[sa];
        let ib = sap_to_body[sb];
        let ba = &bodies[ia];
        let bb = &bodies[ib];
        let ca = ba.collider.as_ref().expect("sap entry has collider");
        let cb = bb.collider.as_ref().expect("sap entry has collider");
        if ca.sensor || cb.sensor || !ca.collides_with(cb) {
            continue;
        }
        if ba.inv_mass == 0.0 && bb.inv_mass == 0.0 {
            continue;
        }
        if let Some(m) = collide_shapes(shapes[ia].expect("shape a"), shapes[ib].expect("shape b"))
        {
            max_pen = dmath::max(max_pen, m.depth);
        }
    }

    if let Some(fy) = floor_y {
        for (ia, ba) in bodies.iter().enumerate() {
            if ba.is_character_proxy || ba.inv_mass == 0.0 {
                continue;
            }
            let Some(ca) = ba.collider.as_ref() else {
                continue;
            };
            if ca.sensor {
                continue;
            }
            if let Some(m) = collide_shape_floor(shapes[ia].expect("shape a"), fy) {
                max_pen = dmath::max(max_pen, m.depth);
            }
        }
    }

    (max_pen, bp_counts)
}

#[allow(clippy::too_many_arguments)]
fn record_contact(
    map: &mut BTreeMap<(Entity, Option<Entity>), ContactEvent>,
    ent_a: Entity,
    ent_b: Option<Entity>,
    normal: Vec3,
    point: Vec3,
    depth: f32,
    normal_impulse: f32,
    sensor: bool,
) {
    let (a, b, n) = match ent_b {
        Some(eb) if eb < ent_a => (eb, Some(ent_a), -normal),
        other => (ent_a, other, normal),
    };
    let clean_depth = dmath::clamp(depth, 0.0, 10_000.0);
    let clean_imp = dmath::clamp(normal_impulse, 0.0, 1_000_000.0);
    map.entry((a, b))
        .and_modify(|ev| {
            ev.normal_impulse = dmath::clamp(ev.normal_impulse + clean_imp, 0.0, 1_000_000.0);
            if clean_depth > ev.depth {
                ev.depth = clean_depth;
                ev.normal = n;
                ev.point = point;
            }
            ev.sensor = ev.sensor || sensor;
        })
        .or_insert(ContactEvent {
            a,
            b,
            normal: n,
            point,
            depth: clean_depth,
            normal_impulse: clean_imp,
            sensor,
        });
}

#[inline]
fn clamp_tension_f32(t: f64) -> f32 {
    if !t.is_finite() {
        return f32::NAN;
    }
    let clamped_f64 = dmath::max_f64(0.0, dmath::min_f64(t, f64::from(MAX_CONSTRAINT_TENSION)));
    angular::canon_f32(dmath::clamp(
        clamped_f64 as f32,
        0.0,
        MAX_CONSTRAINT_TENSION,
    ))
}

#[inline]
fn clamp_vec3_components(v: Vec3, limit: f32) -> Vec3 {
    Vec3::new(
        dmath::clamp(v.x, -limit, limit),
        dmath::clamp(v.y, -limit, limit),
        dmath::clamp(v.z, -limit, limit),
    )
}

type CharHit = (Option<Entity>, ContactManifold, bool);

/// Evaluates collisions for a character shape at `pos` against `obstacles` + `floor_y`.
fn collect_char_hits(
    ch: &CharWork,
    pos: Vec3,
    obstacles: &[Obstacle],
    floor_y: Option<f32>,
    include_sensors: bool,
) -> Vec<CharHit> {
    let shape = WorldShape::from_pose(pos, ch.rot, &ch.collider);
    let aabb = shape.aabb();
    let mut hits = Vec::new();
    for obs in obstacles {
        if obs.entity == ch.entity {
            continue;
        }
        if (ch.collider.layer & obs.mask) == 0 || (obs.layer & ch.collider.mask) == 0 {
            continue;
        }
        let is_sensor = ch.collider.sensor || obs.sensor;
        if is_sensor && !include_sensors {
            continue;
        }
        if !aabb.overlaps(&obs.aabb) {
            continue;
        }
        if let Some(m) = collide_shapes(shape, obs.shape) {
            hits.push((Some(obs.entity), m, is_sensor));
        }
    }
    if (!ch.collider.sensor || include_sensors)
        && let Some(fy) = floor_y
        && let Some(m) = collide_shape_floor(shape, fy)
    {
        hits.push((None, m, ch.collider.sensor));
    }
    hits
}

/// Returns `true` when `outer` completely encloses `inner`.
#[inline]
fn aabb_contains(outer: &Aabb3, inner: &Aabb3) -> bool {
    inner.min.x >= outer.min.x
        && inner.min.y >= outer.min.y
        && inner.min.z >= outer.min.z
        && inner.max.x <= outer.max.x
        && inner.max.y <= outer.max.y
        && inner.max.z <= outer.max.z
}

/// Conservative character broadphase cache backed by the full canonically sorted
/// obstacle list. Whenever a query point or swept segment stays inside `query_aabb`,
/// it queries the pre-filtered `local` slice; if any slide, lift, or depenetration
/// ever leaves `query_aabb`, it transparently falls back to `all` so no wall,
/// ceiling, or sensor can ever be dropped.
struct CharBroadphase<'a> {
    query_aabb: Aabb3,
    local: Vec<Obstacle>,
    all: &'a [Obstacle],
}

impl<'a> CharBroadphase<'a> {
    fn new(ch: &CharWork, full_disp: Vec3, min_ground_ny: f32, all: &'a [Obstacle]) -> Self {
        let start_aabb = WorldShape::from_pose(ch.pos, ch.rot, &ch.collider).aabb();
        let end_aabb = WorldShape::from_pose(ch.pos + full_disp, ch.rot, &ch.collider).aabb();
        let horiz_dist = vec3_len(Vec3::new(full_disp.x, 0.0, full_disp.z));
        // Exact upper bound on uphill ramp lift (`horiz_dist * tan(max_slope)`) and
        // steep-slope falling horizontal deflection (`|sin θ cos θ| <= 0.5`).
        let max_slope_tan = if min_ground_ny > 1e-4 {
            dmath::max(0.0, 1.0 - min_ground_ny * min_ground_ny).sqrt() / min_ground_ny
        } else {
            0.0
        };
        let max_uphill_lift = horiz_dist * max_slope_tan;
        let horiz_pad =
            dmath::max(horiz_dist * 0.5, full_disp.y.abs() * 0.5) + ch.cc.skin_width * 4.0 + 0.5;
        let vert_pad =
            dmath::max(ch.cc.step_height, 0.25) + ch.cc.skin_width * 4.0 + max_uphill_lift + 0.5;
        let base_aabb = start_aabb.union(&end_aabb);
        let query_aabb = Aabb3 {
            min: Vec3::new(
                base_aabb.min.x - horiz_pad,
                base_aabb.min.y - vert_pad,
                base_aabb.min.z - horiz_pad,
            ),
            max: Vec3::new(
                base_aabb.max.x + horiz_pad,
                base_aabb.max.y + vert_pad,
                base_aabb.max.z + horiz_pad,
            ),
        };
        let local: Vec<Obstacle> = all
            .iter()
            .copied()
            .filter(|o| o.entity != ch.entity && query_aabb.overlaps(&o.aabb))
            .collect();
        Self {
            query_aabb,
            local,
            all,
        }
    }

    #[inline]
    fn slice_for_point(&self, ch: &CharWork, pos: Vec3) -> &[Obstacle] {
        let aabb = WorldShape::from_pose(pos, ch.rot, &ch.collider).aabb();
        if aabb_contains(&self.query_aabb, &aabb) {
            &self.local
        } else {
            self.all
        }
    }

    #[inline]
    fn slice_for_segment(&self, ch: &CharWork, from: Vec3, to: Vec3) -> &[Obstacle] {
        let seg_aabb = WorldShape::from_pose(from, ch.rot, &ch.collider)
            .aabb()
            .union(&WorldShape::from_pose(to, ch.rot, &ch.collider).aabb());
        if aabb_contains(&self.query_aabb, &seg_aabb) {
            &self.local
        } else {
            self.all
        }
    }
}

/// Resolves all overlapping solid contacts at `pos` iteratively (up to `max_iters`),
/// returning `(resolved_pos, contacts_hit)`.
fn depenetrate_char(
    ch: &CharWork,
    mut pos: Vec3,
    bp: &CharBroadphase<'_>,
    floor_y: Option<f32>,
    max_iters: usize,
) -> (Vec3, Vec<(Option<Entity>, ContactManifold)>) {
    let mut touched = Vec::new();
    for _ in 0..max_iters {
        let hits = collect_char_hits(ch, pos, bp.slice_for_point(ch, pos), floor_y, false);
        if hits.is_empty() {
            break;
        }
        // Push out along the deepest penetration first for stable corner resolution.
        let mut deepest_idx = 0usize;
        for i in 1..hits.len() {
            if hits[i].1.depth > hits[deepest_idx].1.depth {
                deepest_idx = i;
            }
        }
        let (ent, m, _) = hits[deepest_idx];
        touched.push((ent, m));
        pos += m.normal * (m.depth + ch.cc.skin_width * 0.25);
    }
    (pos, touched)
}

/// Sweeps sensor overlap tests along segment `[from, to]` so fast characters never skip
/// thin sensor tripwires crossed mid-tick.
fn record_char_sensors_along(
    ch: &CharWork,
    from: Vec3,
    to: Vec3,
    bp: &CharBroadphase<'_>,
    floor_y: Option<f32>,
    contact_map: &mut BTreeMap<(Entity, Option<Entity>), ContactEvent>,
) {
    let obstacles = bp.slice_for_segment(ch, from, to);
    let has_any_sensor = ch.collider.sensor || obstacles.iter().any(|o| o.sensor);
    if !has_any_sensor {
        return;
    }
    let disp = to - from;
    let dist = vec3_len(disp);
    let step_size = dmath::max(ch.collider.min_extent() * 0.5, 0.005);
    let samples = if dist <= 1e-6 {
        0u32
    } else {
        dmath::clamp((dist / step_size).ceil(), 1.0, 512.0) as u32
    };
    let inv = if samples > 0 {
        1.0 / (samples as f32)
    } else {
        0.0
    };
    for s in 0..=samples {
        let p = if s == samples {
            to
        } else {
            from + disp * ((s as f32) * inv)
        };
        let shape = WorldShape::from_pose(p, ch.rot, &ch.collider);
        let aabb = shape.aabb();
        for obs in obstacles {
            if obs.entity == ch.entity {
                continue;
            }
            if !(ch.collider.sensor || obs.sensor) {
                continue;
            }
            if (ch.collider.layer & obs.mask) == 0 || (obs.layer & ch.collider.mask) == 0 {
                continue;
            }
            if !aabb.overlaps(&obs.aabb) {
                continue;
            }
            if let Some(m) = collide_shapes(shape, obs.shape) {
                record_contact(
                    contact_map,
                    ch.entity,
                    Some(obs.entity),
                    m.normal,
                    m.point,
                    m.depth,
                    0.0,
                    true,
                );
            }
        }
        if ch.collider.sensor
            && let Some(fy) = floor_y
            && let Some(m) = collide_shape_floor(shape, fy)
        {
            record_contact(
                contact_map,
                ch.entity,
                None,
                m.normal,
                m.point,
                m.depth,
                0.0,
                true,
            );
        }
    }
}

/// Updates the best walkable ground candidate (preferring the flattest surface normal).
#[inline]
fn update_ground(
    grounded: &mut bool,
    best_ny: &mut f32,
    ground_normal: &mut Vec3,
    ground_entity: &mut Option<Entity>,
    ent: Option<Entity>,
    normal: Vec3,
) {
    if !*grounded || normal.y > *best_ny {
        *grounded = true;
        *best_ny = normal.y;
        *ground_normal = normal;
        *ground_entity = ent;
    }
}

/// Deterministic swept character controller step (anti-tunneling linear sweeps,
/// collide-and-slide along walls/ramps/overhangs, walkable slope limit, curb/stair
/// step-up, gravity, jump impulse, ceiling stop, and swept sensor detection).
fn step_character(
    ch: &mut CharWork,
    obstacles: &[Obstacle],
    cfg: &PhysicsConfig,
    dt: f32,
    contact_map: &mut BTreeMap<(Entity, Option<Entity>), ContactEvent>,
) -> f32 {
    let min_ground_ny = ch.cc.min_ground_ny();

    // Consume one-shot jump request at start of tick before reading grounding state.
    if ch.cc.jump_impulse > 0.0 {
        ch.cc.vertical_velocity = dmath::clamp(ch.cc.jump_impulse, -500.0, 500.0);
        ch.cc.jump_impulse = 0.0;
        ch.cc.grounded = false;
        ch.cc.ground_entity = None;
    }
    let was_grounded = ch.cc.grounded;

    // Apply gravity acceleration to vertical velocity.
    ch.cc.vertical_velocity = dmath::clamp(
        ch.cc.vertical_velocity + cfg.gravity.y * ch.cc.gravity_scale * dt,
        -500.0,
        500.0,
    );

    ch.cc.ceiling_hit = false;
    ch.cc.wall_hit = false;
    ch.cc.wall_normal = Vec3::ZERO;

    let horiz_vel = Vec3::new(ch.cc.desired_velocity.x, 0.0, ch.cc.desired_velocity.z);
    let full_disp = Vec3::new(
        horiz_vel.x * dt,
        ch.cc.vertical_velocity * dt,
        horiz_vel.z * dt,
    );

    let bp = CharBroadphase::new(ch, full_disp, min_ground_ny, obstacles);

    // Non-solid sensor CharacterController: move unimpeded and emit swept sensor events only.
    if ch.collider.sensor {
        let start_pos = ch.pos;
        let end_pos = start_pos + full_disp;
        record_char_sensors_along(ch, start_pos, end_pos, &bp, cfg.floor_y, contact_map);
        ch.pos = end_pos;
        ch.cc.grounded = false;
        ch.cc.ground_normal = Vec3::Y;
        ch.cc.ground_entity = None;
        return 0.0;
    }

    let total_disp = vec3_len(full_disp);
    let safe_step = dmath::max(ch.collider.min_extent() * 0.5, 0.05);
    let n_steps = dmath::clamp((total_disp / safe_step).ceil(), 1.0, 64.0) as u32;
    let step_dt = dt / (n_steps as f32);

    let mut prev_substep_grounded = was_grounded;
    let mut final_grounded = false;
    let mut final_ground_normal = Vec3::Y;
    let mut final_ground_entity: Option<Entity> = None;

    for _ in 0..n_steps {
        let mut grounded_now = false;
        let mut best_ground_ny = -1.0_f32;
        let mut ground_normal = Vec3::Y;
        let mut ground_entity: Option<Entity> = None;

        // 1. Resolve any pre-existing solid overlap cleanly.
        let (clean_pos, pre_hits) = depenetrate_char(ch, ch.pos, &bp, cfg.floor_y, 4);
        record_char_sensors_along(ch, ch.pos, clean_pos, &bp, cfg.floor_y, contact_map);
        ch.pos = clean_pos;
        for (ent, m) in pre_hits {
            if m.normal.y >= min_ground_ny {
                update_ground(
                    &mut grounded_now,
                    &mut best_ground_ny,
                    &mut ground_normal,
                    &mut ground_entity,
                    ent,
                    m.normal,
                );
            }
            record_contact(
                contact_map,
                ch.entity,
                ent,
                m.normal,
                m.point,
                m.depth,
                0.0,
                false,
            );
        }

        // Determine the true walkable surface currently beneath the character's feet so
        // stale `prev_ground_normal` can never launch the character off a ramp crest or cliff.
        let mut slide_normal = if grounded_now {
            ground_normal
        } else if prev_substep_grounded && ch.cc.vertical_velocity <= 0.0 {
            let foot_probe = dmath::min(ch.cc.skin_width * 2.0, 0.02);
            let probe_disp = Vec3::new(0.0, -foot_probe, 0.0);
            let (_, foot_hits_opt) = sweep_char_linear(
                ch,
                ch.pos,
                probe_disp,
                bp.slice_for_segment(ch, ch.pos, ch.pos + probe_disp),
                cfg.floor_y,
            );
            let mut foot_n = Vec3::Y;
            let mut foot_best_ny = -1.0_f32;
            if let Some(foot_hits) = foot_hits_opt {
                for (_, m, _) in &foot_hits {
                    if m.normal.y >= min_ground_ny && m.normal.y > foot_best_ny {
                        foot_best_ny = m.normal.y;
                        foot_n = m.normal;
                    }
                }
            }
            foot_n
        } else {
            Vec3::Y
        };

        // 2. Swept horizontal collide-and-slide (handles walkable ramps, overhangs, walls, step-up).
        let mut rem = horiz_vel * step_dt;
        let mut stepped_this_substep = false;
        let mut ramp_lifted_y = 0.0_f32;
        for _slide in 0..6 {
            let rem_len_sq = vec3_len_sq(rem);
            if rem_len_sq <= 1e-10 {
                break;
            }
            let start_pos = ch.pos;

            // When on a walkable slope and moving uphill, lift displacement onto the slope plane
            // so the character glides smoothly up the ramp even while sliding against a side wall.
            let (move_vec, applied_y_lift) = if (prev_substep_grounded || grounded_now)
                && slide_normal.y >= min_ground_ny
                && slide_normal.y < 0.9999
                && ch.cc.vertical_velocity <= 0.0
            {
                let y_lift = -(rem.x * slide_normal.x + rem.z * slide_normal.z) / slide_normal.y;
                if y_lift > 0.0 {
                    (
                        Vec3::new(rem.x, y_lift + 1e-4 * rem_len_sq.sqrt(), rem.z),
                        true,
                    )
                } else {
                    (rem, false)
                }
            } else {
                (rem, false)
            };

            let (swept_pos, hit_opt) = sweep_char_linear(
                ch,
                start_pos,
                move_vec,
                bp.slice_for_segment(ch, start_pos, start_pos + move_vec),
                cfg.floor_y,
            );
            record_char_sensors_along(ch, start_pos, swept_pos, &bp, cfg.floor_y, contact_map);
            let lift_gain = if applied_y_lift {
                dmath::max(0.0, swept_pos.y - start_pos.y)
            } else {
                0.0
            };

            let Some(hits) = hit_opt else {
                ch.pos = swept_pos;
                ramp_lifted_y += lift_gain;
                break;
            };

            let mut ramp_hit: Option<(Option<Entity>, Vec3, f32)> = None;
            let mut wall_hit_n: Option<Vec3> = None;
            let mut overhang_n: Option<Vec3> = None;

            for (ent, m, _) in &hits {
                record_contact(
                    contact_map,
                    ch.entity,
                    *ent,
                    m.normal,
                    m.point,
                    m.depth,
                    0.0,
                    false,
                );
                if m.normal.y >= min_ground_ny {
                    // Pick the walkable surface that most directly opposes horizontal motion
                    // so transitioning from a flat floor (`Vec3::Y`) onto a ramp always adopts
                    // the ramp's slope normal for `slide_normal`.
                    let h_dot = rem.x * m.normal.x + rem.z * m.normal.z;
                    if h_dot < -1e-6 && ramp_hit.is_none_or(|(_, _, prev_d)| h_dot < prev_d) {
                        ramp_hit = Some((*ent, m.normal, h_dot));
                    }
                    update_ground(
                        &mut grounded_now,
                        &mut best_ground_ny,
                        &mut ground_normal,
                        &mut ground_entity,
                        *ent,
                        m.normal,
                    );
                } else if m.normal.y <= -0.5 {
                    overhang_n = Some(m.normal);
                } else if wall_hit_n.is_none() {
                    wall_hit_n = Some(m.normal);
                }
            }

            if overhang_n.is_some() {
                ch.cc.ceiling_hit = true;
            }

            let moved_h = Vec3::new(swept_pos.x - start_pos.x, 0.0, swept_pos.z - start_pos.z);
            let leftover = rem - moved_h;

            if let Some(wall_n) = wall_hit_n {
                // Attempt deterministic stair/curb step-up when grounded and horizontally blocked.
                let can_step = (prev_substep_grounded || grounded_now)
                    && ch.cc.step_height > 0.0
                    && ch.cc.vertical_velocity <= 0.0;
                if can_step
                    && let Some((stepped_pos, step_ent, step_normal)) = try_step_up(
                        ch,
                        start_pos,
                        rem,
                        swept_pos,
                        &bp,
                        cfg.floor_y,
                        min_ground_ny,
                    )
                {
                    record_char_sensors_along(
                        ch,
                        start_pos,
                        stepped_pos,
                        &bp,
                        cfg.floor_y,
                        contact_map,
                    );
                    ch.pos = stepped_pos;
                    update_ground(
                        &mut grounded_now,
                        &mut best_ground_ny,
                        &mut ground_normal,
                        &mut ground_entity,
                        step_ent,
                        step_normal,
                    );
                    stepped_this_substep = true;
                    break;
                }

                ch.cc.wall_hit = true;
                ch.cc.wall_normal = wall_n;
                ch.pos = swept_pos;
                ramp_lifted_y += lift_gain;
                if let Some((_, rn, _)) = ramp_hit {
                    slide_normal = rn;
                }

                // Project remaining horizontal displacement onto the wall plane to slide smoothly.
                if let Some(hn) = try_normalize_vec3(Vec3::new(wall_n.x, 0.0, wall_n.z)) {
                    let vn = vec3_dot(leftover, hn);
                    rem = if vn < 0.0 {
                        leftover - hn * vn
                    } else {
                        Vec3::ZERO
                    };
                } else {
                    rem = Vec3::ZERO;
                }
            } else if let Some(ceil_n) = overhang_n {
                ch.cc.ceiling_hit = true;
                ch.pos = swept_pos;
                ramp_lifted_y += lift_gain;

                // Slide horizontally along the overhang edge if it has a horizontal component.
                if let Some(hn) = try_normalize_vec3(Vec3::new(ceil_n.x, 0.0, ceil_n.z)) {
                    let vn = vec3_dot(leftover, hn);
                    rem = if vn < 0.0 {
                        leftover - hn * vn
                    } else {
                        Vec3::ZERO
                    };
                } else {
                    rem = Vec3::ZERO;
                }
            } else if let Some((_, rn, _)) = ramp_hit {
                // Transitioned onto a walkable ramp: unconditionally adopt `rn` into `slide_normal`
                // so the next slide iteration lifts `leftover` parallel to the ramp even when
                // `ground_normal` was previously `Vec3::Y` from a flat floor.
                slide_normal = rn;
                ch.pos = swept_pos;
                ramp_lifted_y += lift_gain;
                rem = leftover;
            } else {
                ch.pos = swept_pos;
                ramp_lifted_y += lift_gain;
                break;
            }
        }

        // 3. Swept vertical motion (gravity/jump + ceiling stop + walkable ground landing & snap).
        if stepped_this_substep {
            if ch.cc.vertical_velocity < 0.0 {
                ch.cc.vertical_velocity = 0.0;
            }
        } else {
            let post_step2_y = ch.pos.y;
            let vy_disp = ch.cc.vertical_velocity * step_dt;
            let mut hit_ground_this_substep = false;
            if vy_disp.abs() > 1e-7 {
                let v_start = ch.pos;
                let v_disp = Vec3::new(0.0, vy_disp, 0.0);
                let (v_pos, v_hits_opt) = sweep_char_linear(
                    ch,
                    v_start,
                    v_disp,
                    bp.slice_for_segment(ch, v_start, v_start + v_disp),
                    cfg.floor_y,
                );
                record_char_sensors_along(ch, v_start, v_pos, &bp, cfg.floor_y, contact_map);
                ch.pos = v_pos;

                if let Some(v_hits) = v_hits_opt {
                    let mut steep_n: Option<Vec3> = None;
                    for (ent, m, _) in &v_hits {
                        record_contact(
                            contact_map,
                            ch.entity,
                            *ent,
                            m.normal,
                            m.point,
                            m.depth,
                            0.0,
                            false,
                        );
                        if m.normal.y >= min_ground_ny {
                            hit_ground_this_substep = true;
                            update_ground(
                                &mut grounded_now,
                                &mut best_ground_ny,
                                &mut ground_normal,
                                &mut ground_entity,
                                *ent,
                                m.normal,
                            );
                            if ch.cc.vertical_velocity < 0.0 {
                                ch.cc.vertical_velocity = 0.0;
                            }
                        } else if m.normal.y <= -0.5 {
                            ch.cc.ceiling_hit = true;
                            if ch.cc.vertical_velocity > 0.0 {
                                ch.cc.vertical_velocity = 0.0;
                            }
                        } else if vy_disp < 0.0 && m.normal.y > 0.0 {
                            steep_n = Some(m.normal);
                        }
                    }

                    // If falling onto a steep non-walkable slope, slide down along the slope plane
                    // and process any landing/wall hits encountered during the slide immediately.
                    if !hit_ground_this_substep && let Some(sn) = steep_n {
                        let rem_y = vy_disp - (v_pos.y - v_start.y);
                        if rem_y < -1e-6 {
                            let rem_v = Vec3::new(0.0, rem_y, 0.0);
                            let slide_v = rem_v - sn * vec3_dot(rem_v, sn);
                            let (slid_pos, slid_hits_opt) = sweep_char_linear(
                                ch,
                                ch.pos,
                                slide_v,
                                bp.slice_for_segment(ch, ch.pos, ch.pos + slide_v),
                                cfg.floor_y,
                            );
                            record_char_sensors_along(
                                ch,
                                ch.pos,
                                slid_pos,
                                &bp,
                                cfg.floor_y,
                                contact_map,
                            );
                            ch.pos = slid_pos;
                            if let Some(slid_hits) = slid_hits_opt {
                                for (ent, m, _) in &slid_hits {
                                    record_contact(
                                        contact_map,
                                        ch.entity,
                                        *ent,
                                        m.normal,
                                        m.point,
                                        m.depth,
                                        0.0,
                                        false,
                                    );
                                    if m.normal.y >= min_ground_ny {
                                        hit_ground_this_substep = true;
                                        update_ground(
                                            &mut grounded_now,
                                            &mut best_ground_ny,
                                            &mut ground_normal,
                                            &mut ground_entity,
                                            *ent,
                                            m.normal,
                                        );
                                        if ch.cc.vertical_velocity < 0.0 {
                                            ch.cc.vertical_velocity = 0.0;
                                        }
                                    } else if m.normal.y <= -0.5 {
                                        ch.cc.ceiling_hit = true;
                                    } else {
                                        ch.cc.wall_hit = true;
                                        ch.cc.wall_normal = m.normal;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Downward ground-snap probe when grounded or after speculative uphill ramp lift.
            // Adding `ramp_lifted_y` cancels out any crest overshoot cleanly without ever reaching
            // lower than `pre_lift_y - snap_pad`.
            if !hit_ground_this_substep
                && (prev_substep_grounded || grounded_now || ramp_lifted_y > 0.0)
                && ch.cc.vertical_velocity <= 0.0
            {
                let dropped_so_far = dmath::min(0.0, ch.pos.y - post_step2_y);
                let probe_down = dmath::max(
                    0.0,
                    dmath::min(ch.cc.skin_width * 4.0, 0.04) + ramp_lifted_y + dropped_so_far,
                );
                if probe_down > 1e-6 {
                    let probe_disp = Vec3::new(0.0, -probe_down, 0.0);
                    let (probe_pos, probe_hits_opt) = sweep_char_linear(
                        ch,
                        ch.pos,
                        probe_disp,
                        bp.slice_for_segment(ch, ch.pos, ch.pos + probe_disp),
                        cfg.floor_y,
                    );
                    if let Some(probe_hits) = probe_hits_opt {
                        let mut found_walkable = false;
                        for (ent, m, _) in &probe_hits {
                            if m.normal.y >= min_ground_ny {
                                found_walkable = true;
                                update_ground(
                                    &mut grounded_now,
                                    &mut best_ground_ny,
                                    &mut ground_normal,
                                    &mut ground_entity,
                                    *ent,
                                    m.normal,
                                );
                                record_contact(
                                    contact_map,
                                    ch.entity,
                                    *ent,
                                    m.normal,
                                    m.point,
                                    m.depth,
                                    0.0,
                                    false,
                                );
                            }
                        }
                        if found_walkable {
                            record_char_sensors_along(
                                ch,
                                ch.pos,
                                probe_pos,
                                &bp,
                                cfg.floor_y,
                                contact_map,
                            );
                            ch.pos = probe_pos;
                            if ch.cc.vertical_velocity < 0.0 {
                                ch.cc.vertical_velocity = 0.0;
                            }
                        }
                    }
                }
            }
        }

        prev_substep_grounded = grounded_now;
        final_grounded = grounded_now;
        final_ground_normal = if grounded_now { ground_normal } else { Vec3::Y };
        final_ground_entity = if grounded_now { ground_entity } else { None };
    }

    // 4. Record any sensor overlaps at final character pose and measure true solid residual penetration.
    let final_hits = collect_char_hits(
        ch,
        ch.pos,
        bp.slice_for_point(ch, ch.pos),
        cfg.floor_y,
        true,
    );
    let mut max_pen = 0.0_f32;
    for (ent, m, is_sensor) in final_hits {
        if is_sensor {
            record_contact(
                contact_map,
                ch.entity,
                ent,
                m.normal,
                m.point,
                m.depth,
                0.0,
                true,
            );
        } else {
            max_pen = dmath::max(max_pen, m.depth);
        }
    }

    ch.cc.grounded = final_grounded;
    ch.cc.ground_normal = final_ground_normal;
    ch.cc.ground_entity = final_ground_entity;
    max_pen
}

/// Sweeps linearly along `disp` from a clear `origin`, returning
/// `(furthest_clear_pos, Option<first_hit_list>)` without tunneling thin slabs even at
/// full declared character speeds (`±500 m/s`), using `step_size = max(min_extent * 0.45, 0.00045)`
/// (capped at `4096` micro-segments per sweep).
fn sweep_char_linear(
    ch: &CharWork,
    origin: Vec3,
    disp: Vec3,
    obstacles: &[Obstacle],
    floor_y: Option<f32>,
) -> (Vec3, Option<Vec<CharHit>>) {
    let dist = vec3_len(disp);
    if dist <= 1e-6 {
        return (origin, None);
    }
    let step_size = dmath::max(ch.collider.min_extent() * 0.45, 0.00045);
    let segs = dmath::clamp((dist / step_size).ceil(), 1.0, 4096.0) as u32;
    let seg_disp = disp * (1.0 / (segs as f32));

    let mut cur = origin;
    for _ in 0..segs {
        let next = cur + seg_disp;
        let hits = collect_char_hits(ch, next, obstacles, floor_y, false);
        if hits.is_empty() {
            cur = next;
            continue;
        }
        // Binary search [cur, next] (10 iterations) for exact collision-free contact position.
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        let mut hit_list = hits;
        for _ in 0..10 {
            let mid = (lo + hi) * 0.5;
            let p = cur + seg_disp * mid;
            let h = collect_char_hits(ch, p, obstacles, floor_y, false);
            if h.is_empty() {
                lo = mid;
            } else {
                hi = mid;
                hit_list = h;
            }
        }
        return (cur + seg_disp * lo, Some(hit_list));
    }

    (cur, None)
}

/// Deterministic stair/curb step-up attempt: sweep upward up to `step_height`,
/// advance horizontally, sweep straight down to settle on top of the step, and
/// verify a walkable top surface within `step_height` (preventing steep-ramp or
/// tall-wall climbing).
fn try_step_up(
    ch: &CharWork,
    start_pos: Vec3,
    horiz_disp: Vec3,
    flat_resolved: Vec3,
    bp: &CharBroadphase<'_>,
    floor_y: Option<f32>,
    min_ground_ny: f32,
) -> Option<(Vec3, Option<Entity>, Vec3)> {
    let disp_len = vec3_len(horiz_disp);
    let horiz_dir = try_normalize_vec3(Vec3::new(horiz_disp.x, 0.0, horiz_disp.z))?;
    let start_bottom_y = WorldShape::from_pose(start_pos, ch.rot, &ch.collider)
        .lowest_point()
        .y;
    let max_surface_y = start_bottom_y + ch.cc.step_height + ch.cc.skin_width;

    // 1. Sweep upward by `step_height` without tunneling through thin ceilings.
    let up_disp = Vec3::new(0.0, ch.cc.step_height, 0.0);
    let (lifted_pos, _) = sweep_char_linear(
        ch,
        start_pos,
        up_disp,
        bp.slice_for_segment(ch, start_pos, start_pos + up_disp),
        floor_y,
    );
    let lift_gain = lifted_pos.y - start_pos.y;
    if lift_gain <= 0.01 {
        return None;
    }

    // 2. Advance horizontally at the raised height without tunneling.
    let (fwd_pos, _) = sweep_char_linear(
        ch,
        lifted_pos,
        horiz_disp,
        bp.slice_for_segment(ch, lifted_pos, lifted_pos + horiz_disp),
        floor_y,
    );

    // Must achieve strictly more horizontal progress than flat sliding.
    let flat_progress_sq = vec3_len_sq(Vec3::new(
        flat_resolved.x - start_pos.x,
        0.0,
        flat_resolved.z - start_pos.z,
    ));
    let step_progress_sq = vec3_len_sq(Vec3::new(
        fwd_pos.x - start_pos.x,
        0.0,
        fwd_pos.z - start_pos.z,
    ));
    if step_progress_sq <= flat_progress_sq + 1e-6 {
        return None;
    }

    // 3. Sweep straight down from `fwd_pos` (preserving horizontal progress with zero corner knockback).
    let drop_dist = lift_gain + ch.cc.skin_width * 2.0;
    let drop_disp = Vec3::new(0.0, -drop_dist, 0.0);
    let (settled_pos, settle_hits_opt) = sweep_char_linear(
        ch,
        fwd_pos,
        drop_disp,
        bp.slice_for_segment(ch, fwd_pos, fwd_pos + drop_disp),
        floor_y,
    );
    let settle_hits = settle_hits_opt?;
    let max_step_y = start_pos.y + ch.cc.step_height + ch.cc.skin_width * 2.0;
    if settled_pos.y <= start_pos.y + 1e-4 || settled_pos.y > max_step_y {
        return None;
    }

    // 4a. Direct landing on a walkable flat top (boxes, or capsule center over step).
    if let Some((ent, m, _)) = settle_hits
        .iter()
        .find(|(_, m, _)| m.normal.y >= min_ground_ny && m.point.y <= max_surface_y)
    {
        return Some((settled_pos, *ent, m.normal));
    }

    // 4b. Rounded bottom (capsule/sphere) resting on the curb corner (`normal.y > 0.0`):
    // verify the contact edge AND a genuine walkable flat top ahead lie at `<= step_height`,
    // so capsules climb curbs smoothly without cheating up steep slopes or tall walls.
    let lip_hit = settle_hits
        .iter()
        .find(|(_, m, _)| m.normal.y > 0.0 && m.point.y <= max_surface_y)?;
    let probe_dist = dmath::max(disp_len, ch.collider.min_extent() + 0.05);
    let probe_horiz = horiz_dir * probe_dist;
    let (probe_fwd, _) = sweep_char_linear(
        ch,
        lifted_pos,
        probe_horiz,
        bp.slice_for_segment(ch, lifted_pos, lifted_pos + probe_horiz),
        floor_y,
    );
    let (probe_settled, probe_hits_opt) = sweep_char_linear(
        ch,
        probe_fwd,
        drop_disp,
        bp.slice_for_segment(ch, probe_fwd, probe_fwd + drop_disp),
        floor_y,
    );
    let probe_hits = probe_hits_opt?;
    let walkable_top = probe_hits
        .iter()
        .find(|(_, m, _)| m.normal.y >= min_ground_ny && m.point.y <= max_surface_y)?;
    if probe_settled.y <= start_pos.y + 1e-4 || probe_settled.y > max_step_y {
        return None;
    }

    Some((settled_pos, lip_hit.0, walkable_top.1.normal))
}

#[cfg(test)]
mod broadphase_tests {
    use super::*;
    use scrim_math::rng::Rng;

    fn ent(idx: u32) -> Entity {
        Entity {
            index: idx,
            generation: 1,
        }
    }

    fn box_aabb(center: Vec3, half: Vec3) -> Aabb3 {
        Aabb3 {
            min: center - half,
            max: center + half,
        }
    }

    fn brute_force_entity_pairs(entries: &[(Entity, Aabb3)]) -> Vec<(Entity, Entity)> {
        let mut out = Vec::new();
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                if entries[i].1.overlaps(&entries[j].1) {
                    let (ea, eb) = (entries[i].0, entries[j].0);
                    out.push(if ea < eb { (ea, eb) } else { (eb, ea) });
                }
            }
        }
        out.sort();
        out
    }

    fn to_entity_pairs(
        entries: &[(Entity, Aabb3)],
        pairs: &[(usize, usize)],
    ) -> Vec<(Entity, Entity)> {
        pairs
            .iter()
            .map(|&(a, b)| (entries[a].0, entries[b].0))
            .collect()
    }

    #[test]
    fn issue_339_broadphase_axis_selection_exact_touches_permutations_and_brute_force_parity() {
        // 1. Small counts: n = 0, 1, 2
        let (p0, c0) = broadphase_sap_with_stats(&[]);
        assert!(p0.is_empty());
        assert_eq!(c0.sweep_axis, BroadphaseAxis::X);
        assert_eq!(
            (
                c0.body_count,
                c0.interval_checks,
                c0.overlap_checks,
                c0.surviving_pairs
            ),
            (0, 0, 0, 0)
        );

        let one = vec![(ent(0), box_aabb(Vec3::ZERO, Vec3::splat(0.5)))];
        let (p1, c1) = broadphase_sap_with_stats(&one);
        assert!(p1.is_empty());
        assert_eq!(c1.sweep_axis, BroadphaseAxis::X);
        assert_eq!(
            (
                c1.body_count,
                c1.interval_checks,
                c1.overlap_checks,
                c1.surviving_pairs
            ),
            (1, 0, 0, 0)
        );

        let two_disjoint = vec![
            (ent(0), box_aabb(Vec3::ZERO, Vec3::splat(0.5))),
            (ent(1), box_aabb(Vec3::new(0.0, 0.0, 5.0), Vec3::splat(0.5))),
        ];
        let (p2d, c2d) = broadphase_sap_with_stats(&two_disjoint);
        assert!(p2d.is_empty());
        assert_eq!(c2d.sweep_axis, BroadphaseAxis::Z);
        assert_eq!(
            (
                c2d.body_count,
                c2d.interval_checks,
                c2d.overlap_checks,
                c2d.surviving_pairs
            ),
            (2, 1, 0, 0)
        );

        let two_touching = vec![
            (ent(0), box_aabb(Vec3::ZERO, Vec3::splat(0.5))),
            (ent(1), box_aabb(Vec3::new(0.0, 1.0, 0.0), Vec3::splat(0.5))),
        ];
        let (p2t, c2t) = broadphase_sap_with_stats(&two_touching);
        assert_eq!(to_entity_pairs(&two_touching, &p2t), vec![(ent(0), ent(1))]);
        assert_eq!(c2t.sweep_axis, BroadphaseAxis::Y);
        assert_eq!(
            (
                c2t.body_count,
                c2t.interval_checks,
                c2t.overlap_checks,
                c2t.surviving_pairs
            ),
            (2, 1, 1, 1)
        );

        // 2. Exact boundary touches + signed zero (-0.0 / +0.0) + zero-volume point AABBs along all 3 axes.
        for (dir, expected_axis) in [
            (Vec3::X, BroadphaseAxis::X),
            (Vec3::Y, BroadphaseAxis::Y),
            (Vec3::Z, BroadphaseAxis::Z),
        ] {
            let entries = vec![
                // Exact -0.0 / +0.0 zero-volume point touch at origin
                (
                    ent(0),
                    Aabb3 {
                        min: Vec3::new(-0.0, -0.0, -0.0),
                        max: Vec3::new(-0.0, -0.0, -0.0),
                    },
                ),
                (
                    ent(1),
                    Aabb3 {
                        min: Vec3::new(0.0, 0.0, 0.0),
                        max: Vec3::new(0.0, 0.0, 0.0),
                    },
                ),
                // Exact touching intervals [1.0, 2.0] and [2.0, 3.0] along dir
                (ent(2), box_aabb(dir * 1.5, Vec3::splat(0.5))),
                (ent(3), box_aabb(dir * 2.5, Vec3::splat(0.5))),
                // Overlapping pair around 6.0
                (ent(4), box_aabb(dir * 6.0, Vec3::splat(0.4))),
                (ent(5), box_aabb(dir * 6.3, Vec3::splat(0.4))),
                // Distant disjoint anchor to dominate sweep axis
                (ent(6), box_aabb(dir * 20.0, Vec3::splat(0.1))),
            ];
            let expected = brute_force_entity_pairs(&entries);
            assert_eq!(
                expected.len(),
                3,
                "expected 3 pairs (signed-zero, touch, overlap)"
            );

            let (pairs, counts) = broadphase_sap_with_stats(&entries);
            assert_eq!(counts.sweep_axis, expected_axis);
            assert_eq!(counts.surviving_pairs, 3);
            assert_eq!(to_entity_pairs(&entries, &pairs), expected);

            // Permutation invariance: reversed input order must pick identical axis, counts, and pairs.
            let mut rev = entries.clone();
            rev.reverse();
            let (rev_pairs, rev_counts) = broadphase_sap_with_stats(&rev);
            assert_eq!(rev_counts, counts);
            assert_eq!(to_entity_pairs(&rev, &rev_pairs), expected);
        }

        // 3. 5%-bounded outlier resistance: 4,096 spheres along Z plus single outliers at
        //    x = 1_000_000.0 and x = 1e20, plus 100 outliers at x = 1e30 AND a giant Z trigger box.
        //    5%-winsorized extent-normalized L1 spread must still pick Z with bounded checks.
        for outlier_x in [1_000_000.0_f32, 1.0e20_f32] {
            let mut entries = Vec::with_capacity(4097);
            for i in 0..4096u32 {
                entries.push((
                    ent(i),
                    box_aabb(Vec3::new(0.0, 0.0, i as f32 * 0.125), Vec3::splat(0.05)),
                ));
            }
            entries.push((
                ent(4096),
                box_aabb(Vec3::new(outlier_x, 0.0, 0.0), Vec3::splat(0.05)),
            ));
            let (pairs, counts) = broadphase_sap_with_stats(&entries);
            assert!(pairs.is_empty());
            assert_eq!(counts.sweep_axis, BroadphaseAxis::Z);
            assert!(
                counts.overlap_checks <= 1,
                "single outlier at x={outlier_x} must not defeat Z sweep; got {} overlap checks",
                counts.overlap_checks
            );
        }
        {
            let mut entries = Vec::with_capacity(4096 + 101);
            for i in 0..4096u32 {
                entries.push((
                    ent(i),
                    box_aabb(Vec3::new(0.0, 0.0, i as f32 * 0.125), Vec3::splat(0.05)),
                ));
            }
            // 100 extreme X outliers (< 5% of 4,197 = 209) + 1 giant Z trigger box.
            for k in 0..100u32 {
                entries.push((
                    ent(4096 + k),
                    box_aabb(
                        Vec3::new(1.0e30, 0.0, (k as f32 + 1.0) * 1000.0),
                        Vec3::splat(0.05),
                    ),
                ));
            }
            entries.push((
                ent(5000),
                box_aabb(Vec3::new(50.0, 0.0, 256.0), Vec3::new(0.05, 0.05, 50_000.0)),
            ));
            let (pairs, counts) = broadphase_sap_with_stats(&entries);
            assert!(pairs.is_empty());
            assert_eq!(counts.sweep_axis, BroadphaseAxis::Z);
            assert!(
                counts.overlap_checks <= 4200,
                "100 x=1e30 outliers + giant trigger must keep Z sweep; got {} overlap checks",
                counts.overlap_checks
            );
        }

        // 4. Stacked wide flat slabs (100 x 0.01 x 100) along Y with X stagger (±25):
        //    extent normalization must pick Y (0 overlaps) instead of X (all overlapping).
        {
            let mut entries = Vec::with_capacity(512);
            for i in 0..512u32 {
                let stagger_x = if i % 2 == 0 { -25.0 } else { 25.0 };
                entries.push((
                    ent(i),
                    box_aabb(
                        Vec3::new(stagger_x, i as f32 * 0.02, 0.0),
                        Vec3::new(50.0, 0.005, 50.0),
                    ),
                ));
            }
            let (pairs, counts) = broadphase_sap_with_stats(&entries);
            assert!(pairs.is_empty());
            assert_eq!(counts.sweep_axis, BroadphaseAxis::Y);
            assert_eq!(counts.interval_checks, 511);
            assert_eq!(counts.overlap_checks, 0);
        }

        // 5. Randomized 3D mixed-size clusters across all 3 axes + shuffled input order:
        //    must match O(N^2) brute force identically in canonical (Entity, Entity) order.
        let mut rng = Rng::from_seed(0x0339_5eed);
        for (trial, scale) in [
            (0usize, Vec3::new(40.0, 1.0, 1.0)),
            (1, Vec3::new(1.0, 40.0, 1.0)),
            (2, Vec3::new(1.0, 1.0, 40.0)),
            (3, Vec3::new(5.0, 5.0, 5.0)),
        ] {
            let mut entries = Vec::with_capacity(120);
            for i in 0..120u32 {
                let cx = rng.range(-scale.x, scale.x);
                let cy = rng.range(-scale.y, scale.y);
                let cz = rng.range(-scale.z, scale.z);
                let hx = rng.range(0.05, 0.6);
                let hy = rng.range(0.05, 0.6);
                let hz = rng.range(0.05, 0.6);
                entries.push((
                    ent(i),
                    box_aabb(Vec3::new(cx, cy, cz), Vec3::new(hx, hy, hz)),
                ));
            }
            let expected = brute_force_entity_pairs(&entries);
            let (pairs, counts) = broadphase_sap_with_stats(&entries);
            assert_eq!(
                to_entity_pairs(&entries, &pairs),
                expected,
                "trial {trial} adaptive SAP must match brute force"
            );
            assert_eq!(counts.surviving_pairs as usize, expected.len());
            assert!(counts.interval_checks >= counts.overlap_checks);
            assert!(counts.overlap_checks >= u64::from(counts.surviving_pairs));

            // Deterministic Fisher-Yates shuffle must yield identical axis, counts, and pairs.
            let mut shuffled = entries.clone();
            for i in (1..shuffled.len()).rev() {
                let j = rng.below((i + 1) as u32) as usize;
                shuffled.swap(i, j);
            }
            let (shuf_pairs, shuf_counts) = broadphase_sap_with_stats(&shuffled);
            assert_eq!(
                shuf_counts, counts,
                "trial {trial} counts must be permutation-invariant"
            );
            assert_eq!(to_entity_pairs(&shuffled, &shuf_pairs), expected);
        }

        // 6. Non-finite AABB guard falls back cleanly to X without panicking (both n < 20 and n >= 20).
        let non_finite_small = vec![
            (ent(0), box_aabb(Vec3::ZERO, Vec3::splat(0.1))),
            (
                ent(1),
                Aabb3 {
                    min: Vec3::new(0.0, 0.0, f32::INFINITY),
                    max: Vec3::new(1.0, 1.0, f32::INFINITY),
                },
            ),
        ];
        assert_eq!(choose_sap_axis(&non_finite_small), BroadphaseAxis::X);
        let mut non_finite_large = Vec::with_capacity(25);
        for i in 0..24u32 {
            non_finite_large.push((
                ent(i),
                box_aabb(Vec3::new(0.0, 0.0, i as f32), Vec3::splat(0.1)),
            ));
        }
        non_finite_large.push((
            ent(24),
            Aabb3 {
                min: Vec3::new(0.0, f32::NAN, 0.0),
                max: Vec3::new(1.0, f32::NAN, 1.0),
            },
        ));
        assert_eq!(choose_sap_axis(&non_finite_large), BroadphaseAxis::X);

        // 7. Aborted staging atomicity on BroadphaseTrace: `begin_staged` + `stage_sample`
        //    without `commit_staged` leaves all public getters AND `PartialEq` unchanged.
        let mut trace = BroadphaseTrace::with_max_samples(4);
        let committed_sample = BroadphaseSample {
            tick: 0,
            pass: BroadphasePassKind::Substep(0),
            sweep_axis: BroadphaseAxis::Z,
            body_count: 8,
            interval_checks: 7,
            overlap_checks: 0,
            surviving_pairs: 0,
        };
        trace.begin_staged(0);
        trace.stage_sample(committed_sample);
        trace.commit_staged();
        let snapshot = trace.clone();

        trace.begin_staged(1);
        trace.stage_sample(BroadphaseSample {
            tick: 1,
            pass: BroadphasePassKind::Substep(0),
            sweep_axis: BroadphaseAxis::Y,
            body_count: 9,
            interval_checks: 8,
            overlap_checks: 1,
            surviving_pairs: 1,
        });
        assert_eq!(trace, snapshot);
        assert_eq!(trace.last_tick(), Some(0));
        assert_eq!(trace.samples().len(), 1);
        assert_eq!(trace.last_tick_samples().count(), 1);
        assert_eq!(trace.dropped(), 0);
        assert_eq!(trace.last_tick_totals(), snapshot.last_tick_totals());

        // Subsequent committed tick overwrites abandoned staged scratch cleanly.
        let tick2_sample = BroadphaseSample {
            tick: 2,
            pass: BroadphasePassKind::Residual,
            sweep_axis: BroadphaseAxis::X,
            body_count: 8,
            interval_checks: 7,
            overlap_checks: 0,
            surviving_pairs: 0,
        };
        trace.begin_staged(2);
        trace.stage_sample(tick2_sample);
        trace.commit_staged();
        assert_eq!(trace.last_tick(), Some(2));
        assert_eq!(trace.samples().len(), 2);
        assert_eq!(
            trace.last_tick_samples().copied().collect::<Vec<_>>(),
            vec![tick2_sample]
        );
    }

    #[test]
    fn issue_338_pos_napgs_unit_invariants() {
        let make_body = |id: u32, kind: BodyKind, inv_mass: f32| BodyState {
            entity: Entity::new(id, 0),
            has_rigid_body: true,
            has_angular: false,
            is_character_proxy: false,
            kind,
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            rot_f64: [0.0, 0.0, 0.0, 1.0],
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            impulse: Vec3::ZERO,
            inv_mass,
            restitution: 0.0,
            friction: 0.5,
            linear_damping: 0.05,
            gravity_scale: 1.0,
            grounded: false,
            collider: None,
            inertia_frame_f64: [0.0, 0.0, 0.0, 1.0],
            inertia_principal: [1.0; 3],
            inv_inertia_principal: [0.0; 3],
            inv_inertia_world: ZERO_MAT3,
            omega: [0.0; 3],
            raw_angular_velocity: Vec3::ZERO,
            torque: [0.0; 3],
            raw_torque: Vec3::ZERO,
            angular_impulse: [0.0; 3],
            raw_angular_impulse: Vec3::ZERO,
            angular_damping: 0.0,
            max_angular_speed: 0.0,
        };
        let make_contact =
            |idx_a: usize, idx_b: Option<usize>, normal: Vec3, depth: f32, sensor: bool| {
                SolverContact {
                    idx_a,
                    idx_b,
                    normal,
                    point: Vec3::ZERO,
                    depth,
                    incoming_rel_vel: Vec3::ZERO,
                    incoming_vn: 0.0,
                    bounce_bias: 0.0,
                    friction: 0.5,
                    acc_normal_impulse: 0.0,
                    acc_tangent_impulse: Vec3::ZERO,
                    acc_normal_f64: 0.0,
                    acc_tangent_f64: [0.0; 3],
                    sensor,
                }
            };

        // 1. Degenerate/non-unit/non-finite normals, non-finite depths, sensors, static/zero-inv_mass,
        //    and all-false include_mask must be skipped cleanly and return None.
        let bodies_guard = vec![
            make_body(0, BodyKind::Dynamic, 1.0),
            make_body(1, BodyKind::Static, 0.0),
            make_body(2, BodyKind::Dynamic, 0.0),
        ];
        let bad_contacts = vec![
            make_contact(0, None, Vec3::ZERO, 0.1, false),
            make_contact(0, None, Vec3::new(1.0e-6, 0.0, 0.0), 0.1, false),
            make_contact(0, None, Vec3::new(10.0, 0.0, 0.0), 0.1, false),
            make_contact(0, None, Vec3::new(f32::NAN, 1.0, 0.0), 0.1, false),
            make_contact(0, None, Vec3::Y, f32::INFINITY, false),
            make_contact(0, None, Vec3::Y, f32::NAN, false),
            make_contact(0, None, Vec3::Y, 0.1, true),
            make_contact(1, None, Vec3::Y, 0.1, false),
            make_contact(2, None, Vec3::Y, 0.1, false),
        ];
        assert!(
            solve_contact_pos_napgs_f64(&bad_contacts, None, &bodies_guard, 0.25, 0.002, 6)
                .is_none()
        );
        let one_valid = vec![make_contact(0, None, Vec3::Y, 0.1, false)];
        assert!(
            solve_contact_pos_napgs_f64(&one_valid, Some(&[false]), &bodies_guard, 0.25, 0.002, 6)
                .is_none()
        );
        assert!(
            solve_contact_pos_napgs_f64(&one_valid, None, &bodies_guard, 0.0, 0.002, 6).is_none()
        );

        // 2. Finite `f32::MAX` depth stays finite in f64 (no `inf - inf` NaN).
        let huge = vec![make_contact(0, None, Vec3::Y, f32::MAX, false)];
        let dx_huge = solve_contact_pos_napgs_f64(&huge, None, &bodies_guard, 0.25, 0.002, 6)
            .expect("finite f32::MAX depth must solve cleanly");
        assert!(dx_huge[0][1].is_finite() && dx_huge[0][1] > 0.0);

        // 3. Mixed include_mask + inactive sub-slop island alongside active 1-row island.
        let bodies_mixed = vec![
            make_body(0, BodyKind::Dynamic, 1.0),
            make_body(1, BodyKind::Dynamic, 1.0),
            make_body(2, BodyKind::Dynamic, 1.0),
        ];
        let mixed_contacts = vec![
            make_contact(0, None, Vec3::Y, 0.102, false), // active 1-row island -> +0.025
            make_contact(1, None, Vec3::Y, 0.001, false), // sub-slop inactive island -> 0.0
            make_contact(2, None, Vec3::Y, 0.500, false), // masked out -> 0.0
        ];
        let dx_mixed = solve_contact_pos_napgs_f64(
            &mixed_contacts,
            Some(&[true, true, false]),
            &bodies_mixed,
            0.25,
            0.002,
            6,
        )
        .expect("active island present");
        let expected_mixed = (f64::from(0.102_f32) - f64::from(0.002_f32)) * 0.25;
        assert!((dx_mixed[0][1] - expected_mixed).abs() < 1.0e-15);
        assert_eq!(dx_mixed[1], [0.0; 3]);
        assert_eq!(dx_mixed[2], [0.0; 3]);

        // 4. Exact per-island bit-identity: a 6-body vertical stack yields bit-identical `f64`
        //    displacements when solved alone vs. alongside a huge infeasible static vise.
        let mut bodies_iso = Vec::new();
        for i in 0..6u32 {
            bodies_iso.push(make_body(i, BodyKind::Dynamic, 1.0));
        }
        let mut stack_contacts = vec![make_contact(0, None, Vec3::Y, 0.012, false)];
        for i in 0..5 {
            stack_contacts.push(make_contact(i, Some(i + 1), Vec3::NEG_Y, 0.022, false));
        }
        let dx_iso =
            solve_contact_pos_napgs_f64(&stack_contacts, None, &bodies_iso, 0.25, 0.002, 6)
                .expect("stack solves");

        let mut bodies_with_vise = bodies_iso.clone();
        bodies_with_vise.push(make_body(6, BodyKind::Dynamic, 1.0));
        let mut combined_contacts = stack_contacts.clone();
        combined_contacts.push(make_contact(6, None, Vec3::X, 50.0, false));
        combined_contacts.push(make_contact(6, None, Vec3::NEG_X, 50.0, false));
        let dx_comb = solve_contact_pos_napgs_f64(
            &combined_contacts,
            None,
            &bodies_with_vise,
            0.25,
            0.002,
            6,
        )
        .expect("combined solves");

        for i in 0..6 {
            for k in 0..3 {
                assert_eq!(
                    dx_comb[i][k].to_bits(),
                    dx_iso[i][k].to_bits(),
                    "infeasible vise perturbed stack body {i} axis {k}"
                );
            }
        }
        assert_eq!(dx_comb[6], [0.0; 3], "symmetric vise must stay centered");

        // 5. Static A + Dynamic B (`inv_ma == 0.0, inv_mb > 0.0`) exercises the `dyn_idx = idx_b`
        //    branch directly with exact negative normal direction (`-n`).
        let static_a_bodies = vec![
            make_body(0, BodyKind::Static, 0.0),
            make_body(1, BodyKind::Dynamic, 0.5),
        ];
        let static_a_contacts = vec![make_contact(0, Some(1), Vec3::Y, 0.102, false)];
        let dx_sa =
            solve_contact_pos_napgs_f64(&static_a_contacts, None, &static_a_bodies, 0.25, 0.002, 6)
                .expect("Static A + Dynamic B solves");
        assert_eq!(dx_sa[0], [0.0; 3]);
        assert!((dx_sa[1][1] + expected_mixed).abs() < 1.0e-15);

        // 6. Multi-row (`m = 2`) `f32::MAX` depth island stays finite through the full NAPGS loop.
        let huge_pair_bodies = vec![
            make_body(0, BodyKind::Dynamic, 1.0),
            make_body(1, BodyKind::Dynamic, 1.0),
        ];
        let huge_pair_contacts = vec![
            make_contact(0, None, Vec3::Y, f32::MAX, false),
            make_contact(0, Some(1), Vec3::NEG_Y, f32::MAX, false),
        ];
        let dx_huge_pair = solve_contact_pos_napgs_f64(
            &huge_pair_contacts,
            None,
            &huge_pair_bodies,
            0.25,
            0.002,
            6,
        )
        .expect("multi-row f32::MAX solves cleanly");
        assert!(dx_huge_pair[0].iter().all(|v| v.is_finite()));
        assert!(dx_huge_pair[1].iter().all(|v| v.is_finite()));
        assert!(dx_huge_pair[1][1] > dx_huge_pair[0][1] && dx_huge_pair[0][1] > 0.0);

        // 7. Direct unit check of asymmetric non-converged `0.5 * (lam_fwd_last + lam)` averaging
        //    and defensive `solver_iterations = 0` / `1` iteration-cap clamps.
        let vise_body = vec![make_body(0, BodyKind::Dynamic, 1.0)];
        let asym_vise = vec![
            make_contact(0, None, Vec3::X, 0.052, false), // rhs = 0.05 * 0.25 = 0.0125
            make_contact(0, None, Vec3::NEG_X, 0.152, false), // rhs = 0.15 * 0.25 = 0.0375
        ];
        for &iters in &[0u32, 1u32, 6u32] {
            let dx_av =
                solve_contact_pos_napgs_f64(&asym_vise, None, &vise_body, 0.25, 0.002, iters)
                    .expect("asymmetric vise solves");
            let expected_dx = 0.5
                * ((f64::from(0.052_f32) - f64::from(0.002_f32)) * 0.25
                    - (f64::from(0.152_f32) - f64::from(0.002_f32)) * 0.25);
            assert!(
                (dx_av[0][0] - expected_dx).abs() < 1.0e-12,
                "asymmetric vise at iters={iters}: got {}, expected {expected_dx}",
                dx_av[0][0]
            );
        }
    }
}
