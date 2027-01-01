//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic 3D physics crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero GPU/window/audio dependencies, zero
//!   `HashMap`/`HashSet`, and zero mutable process-wide or thread-local globals.
//! - All math flows strictly through `scrim-math` (`dmath`, `spatial`, scalar
//!   `glam`) under the workspace `clippy.toml` bans.
//! - **Plugins (`PLUGIN` vs `ANGULAR_PLUGIN`):**
//!   - [`PLUGIN`] (`"physics"`) registers linear/translational 3D [`RigidBody`]
//!     dynamics (preserving existing store layout and replay digests;
//!     `Transform::rotation` stays fixed unless changed by gameplay code).
//!   - [`ANGULAR_PLUGIN`] (`"physics_angular"`) is a drop-in replacement for
//!     [`PLUGIN`] (do not register both on the same [`App`]) that adds the
//!     reflected [`AngularBody`] component, off-center contact lever-arm impulses,
//!     anisotropic Coulomb friction, angular-momentum-conserving midpoint
//!     orientation integration, and off-center helpers ([`apply_impulse_at_point`],
//!     [`apply_force_at_point`], [`velocity_at_point`]). Entities without
//!     [`AngularBody`] still simulate purely linearly in the same world.
//!   - All physics entities must keep unit `Transform::scale == Vec3::ONE` (size
//!     shapes via [`Collider`] and match [`AngularBody`] inertia parameters;
//!     non-unit scales fail loudly with `E-PHYSICS`). [`CharacterController`]
//!     must not be combined with [`RigidBody`] (`E-PHYSICS`).
//! - **Reflected ECS types ([`types`]):** [`RigidBody`], [`BodyKind`],
//!   [`AngularBody`], [`Collider`], [`ShapeKind`], [`CharacterController`],
//!   [`PhysicsConfig`], [`PhysicsTelemetry`], [`ContactEvent`], opt-in
//!   [`SubstepContactEvent`] (via [`SUBSTEP_CONTACTS_PLUGIN`]), and opt-in
//!   [`DistanceConstraint`] (via [`CONSTRAINTS_PLUGIN`], with hash-invisible
//!   diagnostic [`ConstraintTrace`]) — all
//!   inspectable via `scrim describe`, overridable via `[sim.set]`, and
//!   snapshot/diff safe.
//! - **Exact narrowphase ([`geometry`], [`collide_cylinder_cylinder`]):** All 10 Sphere /
//!   Oriented Box (3D SAT with Sutherland–Hodgman face clipping and closest-edge
//!   contacts) / Capsule (exact exterior & interior box depth) / flat-ended
//!   Cylinder ([`Collider::cylinder`] aligned along local `+Y`, pairing with
//!   [`AngularBody::solid_cylinder_y`] at unit `Transform::scale == Vec3::ONE`)
//!   pairs, cancellation-safe analytic ray intersections ([`ray_cylinder`],
//!   [`raycast_shape`]), and exact continuous moving-capsule-vs-sphere TOI
//!   queries ([`sweep_capsule_sphere`]).
//! - **Deterministic solver ([`solver`]):** Adaptive-axis Sweep-and-Prune
//!   broadphase (with optional hash-invisible [`BroadphaseTrace`] comparison
//!   diagnostics), substepped Projected Gauss–Seidel (Sequential Impulse) rigid
//!   body solver with restitution and Coulomb friction, and a swept
//!   [`CharacterController`] with collide-and-slide, slope limits, curb/stair
//!   step-up, ceiling/overhang handling, and swept sensor detection.
//! - **Spatial queries ([`query`]):** [`raycast_world`], [`overlap_aabb`], and
//!   [`overlap_sphere`] with deterministic `(toi, Entity)` tie-breaking.
//! - **Tier B volumetric soft-tissue FEM ([`soft_tissue`]):** Stateless
//!   quasi-static Stable Neo-Hookean tetrahedral cages (`LbfgsArmijo` and
//!   `ProjectedNewtonPcg` with Chen et al. 2024 abs-eigenvalue filtering),
//!   unilateral `C^2` `scrim-math::sdf` contact + lagged Coulomb friction, and
//!   atomic barycentric delta transfer onto arbitrary surface meshes.
//!
//! # Opt-In 6-DOF Release & Flat-Ended Cylinder Stack Example
//!
//! Register [`ANGULAR_PLUGIN`] instead of [`PLUGIN`], pair [`Collider::cylinder`]
//! with [`AngularBody::solid_cylinder_y`] along local `+Y` (unit scale), and switch
//! a turning kinematic prop to [`BodyKind::Dynamic`] before `"physics::step"` while
//! keeping its solved pose, linear velocity, and angular velocity:
//!
//! ```
//! use scrim_core::glam::{Quat, Vec3};
//! use scrim_core::{App, Config, Ctx, Error, Transform};
//! use scrim_physics::{
//!     ANGULAR_PLUGIN, AngularBody, BodyKind, Collider, PhysicsConfig, RigidBody,
//!     apply_impulse_at_point,
//! };
//!
//! fn release_once(ctx: &mut Ctx<'_>) -> Result<(), Error> {
//!     if ctx.tick() != 1 {
//!         return Ok(());
//!     }
//!     let mut rbs = ctx.write::<RigidBody>()?;
//!     let mut angs = ctx.write::<AngularBody>()?;
//!     let tfs = ctx.read::<Transform>()?;
//!     for (e, mut rb) in rbs.iter_mut() {
//!         if rb.kind == BodyKind::Kinematic {
//!             let tf = tfs.get(e).cloned().unwrap_or_default();
//!             // Preserve the solved pose (`tf`) and both velocities across the handoff.
//!             // `RigidBody::kinematic()` defaults `gravity_scale` to `0.0`, so restore it here.
//!             rb.kind = BodyKind::Dynamic;
//!             rb.mass = 0.5;
//!             rb.gravity_scale = 1.0;
//!             if let Some(mut ang) = angs.get_mut(e) {
//!                 // Queue one off-center impulse at the top cap (+Y lever arm) before `physics::step`.
//!                 apply_impulse_at_point(
//!                     &mut rb,
//!                     &mut ang,
//!                     tf.translation,
//!                     Vec3::new(0.5, 0.0, 0.0),
//!                     tf.translation + Vec3::new(0.0, 0.03, 0.0),
//!                 );
//!             }
//!         }
//!     }
//!     Ok(())
//! }
//!
//! let mut app = App::new();
//! app.tick_hz = 60;
//! app.plugin(&ANGULAR_PLUGIN);
//! app.system("game::release", release_once)
//!     .reads::<Transform>()
//!     .writes::<RigidBody>()
//!     .writes::<AngularBody>();
//! app.schedule(
//!     r#"
//!     [[tick]]
//!     name = "game::release"
//!     before = ["physics::step"]
//!     "#,
//! )?;
//! let mut sim = app.build(&Config::default())?;
//! sim.world.try_resource_mut::<PhysicsConfig>()?.floor_y = Some(0.0);
//!
//! // Stack of two flat-ended cylinders aligned along local +Y (unit scale).
//! let (r, hh, mass) = (0.08, 0.04, 0.25);
//! let mut top_cylinder = None;
//! for level in 0..2 {
//!     let c = sim.world.spawn();
//!     sim.world.insert(
//!         c,
//!         Transform {
//!             translation: Vec3::new(1.0, hh + (level as f32) * (2.0 * hh), 0.0),
//!             ..Transform::default()
//!         },
//!     );
//!     sim.world.insert(c, RigidBody::dynamic(mass).with_friction(0.6));
//!     sim.world.insert(c, AngularBody::solid_cylinder_y(mass, r, hh));
//!     sim.world.insert(c, Collider::cylinder(r, hh));
//!     top_cylinder = Some(c);
//! }
//!
//! // Turning kinematic prop handed off to dynamic physics on tick 1.
//! let prop = sim.world.spawn();
//! sim.world.insert(
//!     prop,
//!     Transform {
//!         translation: Vec3::new(0.0, 0.40, 0.0),
//!         rotation: Quat::IDENTITY,
//!         scale: Vec3::ONE,
//!     },
//! );
//! sim.world.insert(
//!     prop,
//!     RigidBody::kinematic().with_velocity(Vec3::new(2.0, 0.0, 0.0)),
//! );
//! sim.world.insert(
//!     prop,
//!     AngularBody::solid_cylinder_y(0.5, 0.05, 0.03)
//!         .with_angular_velocity(Vec3::new(0.0, 4.0, 0.0)),
//! );
//! sim.world.insert(prop, Collider::cylinder(0.05, 0.03));
//!
//! for _ in 0..6 {
//!     sim.step()?;
//! }
//! let prop_rb = sim.world.try_column::<RigidBody>()?.get(prop).unwrap().clone();
//! let prop_ang = sim.world.try_column::<AngularBody>()?.get(prop).unwrap().clone();
//! let prop_tf = sim.world.try_column::<Transform>()?.get(prop).unwrap().clone();
//! let top_tf = sim
//!     .world
//!     .try_column::<Transform>()?
//!     .get(top_cylinder.unwrap())
//!     .unwrap()
//!     .clone();
//! assert_eq!(prop_rb.kind, BodyKind::Dynamic);
//! assert!(prop_tf.translation.x > 0.15);
//! assert!(prop_tf.translation.y < 0.40);
//! assert!(prop_ang.angular_velocity.z < 0.0);
//! assert!(top_tf.translation.y > 0.10);
//! # Ok::<(), Error>(())
//! ```

#![forbid(unsafe_code)]

mod angular;
pub mod constraints;
mod cylinder;
pub mod geometry;
pub mod query;
pub mod soft_tissue;
pub mod solver;
mod sweep;
pub mod trace;
pub mod types;

pub use constraints::{
    ConstraintSample, ConstraintTrace, DistanceConstraint, DistanceMode,
    MAX_CONSTRAINT_TRACE_SAMPLES, attach_constraint_trace, attach_constraint_trace_with_limit,
    constraint_trace, constraint_trace_mut, detach_constraint_trace,
};
pub use cylinder::{
    MIN_CYLINDER_HALF_HEIGHT, collide_capsule_cylinder, collide_cylinder_box,
    collide_cylinder_cylinder, collide_sphere_cylinder, ray_cylinder,
};
pub use geometry::{
    Aabb3, CapsuleSphereSweepHit, ContactManifold, SWEEP_TANGENT_TOLERANCE, WorldShape,
    closest_point_on_segment, closest_points_segment_segment, collide_box_box, collide_capsule_box,
    collide_capsule_capsule, collide_capsule_sphere, collide_shape_floor, collide_shapes,
    collide_sphere_box, collide_sphere_sphere, ray_box, ray_capsule, ray_sphere, raycast_shape,
    sweep_capsule_sphere,
};
pub use query::{RaycastHit, overlap_aabb, overlap_sphere, raycast_world};
pub use soft_tissue::{
    BarycentricBind, MAX_BINDS, MAX_LBFGS_MEMORY, MAX_LINE_SEARCH_STEPS, MAX_PCG_ITERS,
    MAX_POISSON_RATIO, MAX_SOLVE_ITERS, MAX_TET_VERTS, MAX_TETS, SnhEigensystem,
    SoftTissueMaterial, SoftTissueSolveConfig, SoftTissueSolveReport, SoftTissueSolverKind,
    TetMesh, TetPinConstraint, TetPinKind, apply_barycentric_delta, bind_vertices_to_tet_mesh,
    signed_svd_3x3, snh_energy_and_pk1, snh_hessian_eigensystem, solve_soft_tissue_quasistatic,
};
pub use trace::{
    BroadphaseAxis, BroadphasePassKind, BroadphaseSample, BroadphaseTotals, BroadphaseTrace,
    ContactImpulseSample, ContactImpulseTrace, MAX_BROADPHASE_TRACE_SAMPLES,
    MAX_CONTACT_TRACE_SAMPLES, attach_broadphase_trace, attach_broadphase_trace_with_limit,
    attach_contact_impulse_trace, attach_contact_impulse_trace_with_limit, broadphase_trace,
    broadphase_trace_mut, contact_impulse_trace, contact_impulse_trace_mut,
    detach_broadphase_trace, detach_contact_impulse_trace,
};
pub use types::{
    AngularBody, BodyKind, CharacterController, Collider, ContactEvent, MAX_INERTIA_MOMENT,
    MIN_INERTIA_MOMENT, PhysicsConfig, PhysicsTelemetry, RigidBody, ShapeKind, SubstepContactEvent,
    apply_force_at_point, apply_impulse_at_point, validate_transform, velocity_at_point,
};

use scrim_core::{App, Assertion, Entity, Error, Plugin, Sim, Transform, Value};
use serde_json::json;

/// Constructs a prescriptive `E-PHYSICS` error.
#[inline]
pub fn physics_err(msg: impl Into<String>) -> Error {
    Error::new("E-PHYSICS", msg)
}

fn reject_unknown_params(
    assertion_name: &str,
    params: &Value,
    allowed: &[&str],
) -> Result<(), Error> {
    let Some(obj) = params.as_object() else {
        return Err(Error::path(format!(
            "{assertion_name} params must be a JSON object, got {params}"
        )));
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(Error::path(format!(
                "{assertion_name} received unknown parameter `{key}` (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn assert_max_penetration(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("physics::max_penetration", params, &["max"])?;
    let raw = params
        .get("max")
        .ok_or_else(|| Error::path("physics::max_penetration requires float parameter `max`"))?;
    let max_allowed = raw.as_f64().ok_or_else(|| {
        Error::path(format!(
            "physics::max_penetration `max` must be a number, got {raw}"
        ))
    })? as f32;
    if !max_allowed.is_finite() || max_allowed < 0.0 {
        return Err(Error::path(format!(
            "physics::max_penetration `max` = {max_allowed} must be finite and >= 0.0"
        )));
    }
    let tel = sim.world.try_resource::<PhysicsTelemetry>()?;
    let actors = tel.active_bodies.saturating_add(tel.active_characters);
    let pass = tel.steps > 0 && actors > 0 && tel.max_penetration <= max_allowed;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "actors": actors,
        "max_penetration": tel.max_penetration,
        "max_allowed": max_allowed,
    }))
}

fn assert_all_grounded(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("physics::all_grounded", params, &[])?;
    let tel = sim.world.try_resource::<PhysicsTelemetry>()?;
    let bodies = sim.world.try_column::<RigidBody>()?;
    let controllers = sim.world.try_column::<CharacterController>()?;

    let mut checked = 0usize;
    let mut ungrounded_entities: Vec<Entity> = Vec::new();
    for (e, rb) in bodies.iter() {
        if rb.kind == BodyKind::Dynamic {
            checked += 1;
            if !rb.grounded {
                ungrounded_entities.push(e);
            }
        }
    }
    for (e, cc) in controllers.iter() {
        checked += 1;
        if !cc.grounded {
            ungrounded_entities.push(e);
        }
    }
    ungrounded_entities.sort_unstable();
    let ungrounded: Vec<String> = ungrounded_entities
        .into_iter()
        .map(|e| format!("{}:{}", e.index, e.generation))
        .collect();

    // Fail loudly on zero checked actors or zero physics steps.
    let pass = tel.steps > 0 && checked > 0 && ungrounded.is_empty();
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "checked": checked,
        "ungrounded": ungrounded,
    }))
}

static ASSERTIONS: &[Assertion] = &[
    Assertion {
        name: "max_penetration",
        params: "{ max: f32 }",
        doc: "Assert physics stepped at least once with >= 1 active body/character and true post-step penetration stayed <= `max` meters",
        f: assert_max_penetration,
    },
    Assertion {
        name: "all_grounded",
        params: "{}",
        doc: "Assert physics stepped at least once and every dynamic RigidBody and CharacterController is grounded (fails on 0 actors)",
        f: assert_all_grounded,
    },
];

fn build_plugin(app: &mut App) {
    app.component::<RigidBody>()
        .component::<Collider>()
        .component::<CharacterController>()
        .resource(PhysicsConfig::default())
        .resource(PhysicsTelemetry::default())
        .event::<ContactEvent>();

    app.system("physics::step", solver::step_physics)
        .doc("deterministic substepped rigid-body and character-controller physics tick")
        .reads::<PhysicsConfig>()
        .reads::<Collider>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<CharacterController>()
        .writes::<PhysicsTelemetry>()
        .emits::<ContactEvent>()
        .emits_if_registered::<SubstepContactEvent>()
        .writes_if_registered::<DistanceConstraint>();

    app.schedule(
        r#"
        [[tick]]
        name = "physics::step"
        "#,
    )
    .expect("valid scrim-physics schedule");
}

fn build_angular_plugin(app: &mut App) {
    app.component::<RigidBody>()
        .component::<AngularBody>()
        .component::<Collider>()
        .component::<CharacterController>()
        .resource(PhysicsConfig::default())
        .resource(PhysicsTelemetry::default())
        .event::<ContactEvent>();

    app.system("physics::step", solver::step_physics_6dof)
        .doc("deterministic substepped 6-DOF rigid-body (linear + opt-in AngularBody) and character-controller physics tick")
        .reads::<PhysicsConfig>()
        .reads::<Collider>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<AngularBody>()
        .writes::<CharacterController>()
        .writes::<PhysicsTelemetry>()
        .emits::<ContactEvent>()
        .emits_if_registered::<SubstepContactEvent>()
        .writes_if_registered::<DistanceConstraint>();

    app.schedule(
        r#"
        [[tick]]
        name = "physics::step"
        "#,
    )
    .expect("valid scrim-physics 6-DOF schedule");
}

fn build_substep_contacts_plugin(app: &mut App) {
    app.event::<SubstepContactEvent>();
}

fn build_constraints_plugin(app: &mut App) {
    app.component::<DistanceConstraint>();
}

/// Core `physics` simulation plugin registering reflected linear-only physics types,
/// `physics::step`, and built-in physics assertions (`physics::max_penetration`,
/// `physics::all_grounded`).
///
/// Linear-only scenes using `PLUGIN` keep their exact store layout and replay hashes
/// untouched. For opt-in 6-DOF rigid-body angular dynamics, register [`ANGULAR_PLUGIN`]
/// instead.
pub static PLUGIN: Plugin = Plugin {
    name: "physics",
    doc: "Clean-room deterministic 3D linear rigid-body physics, character controller, and spatial queries",
    build: build_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};

/// Opt-in 6-DOF physics plugin (`"physics_angular"`) extending [`PLUGIN`] with the
/// reflected [`AngularBody`] component, off-center contact lever-arm impulses, anisotropic
/// Coulomb friction, angular-momentum-conserving midpoint orientation integration, and
/// built-in assertions (`physics_angular::max_penetration`, `physics_angular::all_grounded`).
///
/// Use `ANGULAR_PLUGIN` as a drop-in replacement for [`PLUGIN`] (do not register both on
/// the same [`App`]). Entities without [`AngularBody`] still simulate purely linearly in
/// the same world.
pub static ANGULAR_PLUGIN: Plugin = Plugin {
    name: "physics_angular",
    doc: "Clean-room deterministic 3D 6-DOF rigid-body physics (linear + opt-in AngularBody), character controller, and spatial queries",
    build: build_angular_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};

/// Opt-in companion plugin (`"physics_substep_contacts"`) registering the reflected,
/// replay-safe [`SubstepContactEvent`] stream alongside either [`PLUGIN`] or
/// [`ANGULAR_PLUGIN`] (composable in any registration order).
///
/// Unlike host-only [`ContactImpulseTrace`] (which is hash-invisible and excluded from
/// snapshots/replays for diagnostic tooling only), [`SubstepContactEvent`] is hashed into
/// `Sim::hash()`, persisted across `Sim::snapshot()`/`Sim::restore()`, and safe for
/// deterministic gameplay systems (`after = ["physics::step"]`,
/// `.reads::<SubstepContactEvent>()`) that scale break thresholds, sensor hits, sparks,
/// or deterministic audio by pre-impulse substep closing and sliding speeds.
///
/// Worlds that do not register `SUBSTEP_CONTACTS_PLUGIN` (or `App::event::<SubstepContactEvent>()`)
/// incur zero extra event allocations and preserve existing `Sim::hash()` and snapshot bytes
/// bit-for-bit. Simulation systems reading `ctx.events::<SubstepContactEvent>()` within the
/// 2-tick event window never drop events; live presentation `EventCursor` tails retain up to
/// `65_536` events per store (`KEPT_MAX`).
///
/// # Replay-Safe Gameplay Example
///
/// ```
/// use scrim_core::glam::Vec3;
/// use scrim_core::{App, Config, Ctx, Error, Transform, reflect};
/// use scrim_physics::{
///     ANGULAR_PLUGIN, AngularBody, Collider, PhysicsConfig, RigidBody,
///     SUBSTEP_CONTACTS_PLUGIN, SubstepContactEvent,
/// };
///
/// reflect! {
///     pub struct HitLog {
///         pub max_sensor_closing_speed: f32 = 0.0,
///         pub sensor_hits: u32 = 0,
///     }
/// }
///
/// fn record_sensor_hits(ctx: &mut Ctx<'_>) -> Result<(), Error> {
///     let events = ctx.events::<SubstepContactEvent>()?;
///     let mut log = ctx.res_mut::<HitLog>()?;
///     for ev in events {
///         if ev.sensor {
///             let speed = ev.closing_speed();
///             if speed > log.max_sensor_closing_speed {
///                 log.max_sensor_closing_speed = speed;
///             }
///             log.sensor_hits += 1;
///         }
///     }
///     Ok(())
/// }
///
/// let mut app = App::new();
/// app.tick_hz = 60;
/// app.plugin(&ANGULAR_PLUGIN)
///     .plugin(&SUBSTEP_CONTACTS_PLUGIN)
///     .resource(HitLog::default());
/// app.system("game::record_hits", record_sensor_hits)
///     .reads::<SubstepContactEvent>()
///     .writes::<HitLog>();
/// app.schedule(
///     r#"
///     [[tick]]
///     name = "game::record_hits"
///     after = ["physics::step"]
///     "#,
/// )?;
/// let mut sim = app.build(&Config::default())?;
/// *sim.world.try_resource_mut::<PhysicsConfig>()? = PhysicsConfig {
///     gravity: Vec3::ZERO,
///     floor_y: None,
///     substeps: 4,
///     baumgarte: 1.0,
///     ..PhysicsConfig::default()
/// };
/// let ball = sim.world.spawn();
/// sim.world.insert(ball, Transform::default());
/// sim.world.insert(ball, Collider::sphere(0.08));
/// sim.world.insert(ball, AngularBody::solid_sphere(1.0, 0.08));
/// sim.world.insert(
///     ball,
///     RigidBody::dynamic(1.0)
///         .with_velocity(Vec3::X * 12.0)
///         .with_damping(0.0)
///         .with_restitution(1.0),
/// );
/// for x in [0.115_f32, -0.115, -0.087] {
///     let id = sim.world.spawn();
///     sim.world.insert(id, Transform::from_translation(Vec3::X * x));
///     if x == -0.087 {
///         sim.world.insert(id, Collider::cuboid(0.005, 1.0, 1.0).as_sensor());
///     } else {
///         sim.world.insert(id, Collider::cuboid(0.01, 1.0, 1.0));
///         sim.world.insert(id, RigidBody::static_body().with_restitution(1.0));
///     }
/// }
/// let snap = sim.snapshot();
/// sim.step()?;
/// let h1 = sim.hash()?;
/// let log1 = sim.world.try_resource::<HitLog>()?.clone();
/// assert_eq!(log1.sensor_hits, 2);
/// assert!((log1.max_sensor_closing_speed - 12.0).abs() < 1e-4);
/// // Restoring and re-stepping reproduces the exact gameplay state and Sim::hash.
/// sim.restore(&snap)?;
/// sim.step()?;
/// assert_eq!(sim.hash()?, h1);
/// # Ok::<(), Error>(())
/// ```
pub static SUBSTEP_CONTACTS_PLUGIN: Plugin = Plugin {
    name: "physics_substep_contacts",
    doc: "Opt-in replay-safe per-substep rigid-body contact event stream (SubstepContactEvent) with pre-impulse contact-point velocities",
    build: build_substep_contacts_plugin,
    methods: &[],
    assertions: &[],
};

/// Opt-in companion plugin (`"physics_constraints"`) registering the reflected
/// [`DistanceConstraint`] component alongside either [`PLUGIN`] or [`ANGULAR_PLUGIN`]
/// (composable in any registration order).
///
/// Worlds that do not register `CONSTRAINTS_PLUGIN` (or `app.component::<DistanceConstraint>()`)
/// incur zero constraint overhead and preserve existing `Sim::hash()`, snapshot bytes, and
/// store layouts bit-for-bit. When registered, `physics::step` enforces enabled constraints in
/// canonical owner `Entity` order alongside contacts and sparsely updates
/// `DistanceConstraint::last_tension` only when its bit pattern changes. When one or more
/// constraints are enabled (even if slack) under [`PLUGIN`], the tick upgrades its PGS loop to
/// the joint `f64` solver and returns to the bit-exact fast path whenever no constraints are
/// enabled.
///
/// For host-side per-substep diagnostics (hash-invisible, excluded from snapshots/replays, and
/// cleared on `Sim::restore`), attach [`ConstraintTrace`] via [`attach_constraint_trace`] or
/// [`attach_constraint_trace_with_limit`].
///
/// # Example
///
/// ```
/// use scrim_core::glam::Vec3;
/// use scrim_core::{App, Config, Error, Transform};
/// use scrim_physics::{
///     ANGULAR_PLUGIN, AngularBody, CONSTRAINTS_PLUGIN, Collider, DistanceConstraint,
///     PhysicsConfig, RigidBody,
/// };
///
/// let mut app = App::new();
/// app.tick_hz = 60;
/// app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
/// let mut sim = app.build(&Config::default())?;
/// sim.world.try_resource_mut::<PhysicsConfig>()?.floor_y = None;
///
/// let bob = sim.world.spawn();
/// sim.world.insert(bob, Transform::default());
/// sim.world.insert(bob, Collider::sphere(0.1));
/// sim.world.insert(bob, AngularBody::solid_sphere(1.0, 0.1));
/// sim.world.insert(bob, RigidBody::dynamic(1.0).with_damping(0.0));
/// sim.world.insert(
///     bob,
///     DistanceConstraint::new_max_length(1.0)
///         .with_target_point(Vec3::new(0.0, 1.0, 0.0)),
/// );
///
/// for _ in 0..6 {
///     sim.step()?;
/// }
/// let con = sim
///     .world
///     .try_column::<DistanceConstraint>()?
///     .get(bob)
///     .unwrap()
///     .clone();
/// assert!(con.last_tension > 0.0 && con.last_tension.is_finite());
/// # Ok::<(), Error>(())
/// ```
pub static CONSTRAINTS_PLUGIN: Plugin = Plugin {
    name: "physics_constraints",
    doc: "Opt-in deterministic distance/rod/rope/pin constraints (DistanceConstraint) solved in canonical Entity order alongside contacts",
    build: build_constraints_plugin,
    methods: &[],
    assertions: &[],
};
