//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic 3D physics crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero GPU/window/audio dependencies, zero
//!   `HashMap`/`HashSet`, and zero mutable process-wide or thread-local globals.
//! - All math flows strictly through `scrim-math` (`dmath`, `spatial`, scalar
//!   `glam`) under the workspace `clippy.toml` bans.
//! - **Scope (M5a):** [`RigidBody`] simulates **linear/translational** 3D
//!   dynamics (momentum, gravity, forces, impulses, restitution, Coulomb
//!   friction; no angular velocity, torque, or inertia tensor — `Transform::rotation`
//!   stays fixed unless changed by gameplay code). Physics entities must keep
//!   unit `Transform::scale == Vec3::ONE` (size shapes via [`Collider`]; non-unit
//!   scales fail loudly with `E-PHYSICS`). [`CharacterController`] must not be
//!   combined with [`RigidBody`] (`E-PHYSICS`).
//! - **Reflected ECS types ([`types`]):** [`RigidBody`], [`BodyKind`],
//!   [`Collider`], [`ShapeKind`], [`CharacterController`], [`PhysicsConfig`],
//!   [`PhysicsTelemetry`], and [`ContactEvent`] — all inspectable via
//!   `scrim describe`, overridable via `[sim.set]`, and snapshot/diff safe.
//! - **Exact narrowphase ([`geometry`]):** All 6 Sphere / Oriented Box (3D SAT
//!   with Sutherland–Hodgman face clipping and closest-edge contacts) / Capsule
//!   (exact exterior & interior box depth) pairs plus cancellation-safe analytic
//!   ray intersections.
//! - **Deterministic solver ([`solver`]):** Sorted X-axis Sweep-and-Prune
//!   broadphase, substepped Projected Gauss–Seidel (Sequential Impulse) rigid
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

#![forbid(unsafe_code)]

mod angular;
mod cylinder;
pub mod geometry;
pub mod query;
pub mod soft_tissue;
pub mod solver;
pub mod types;

pub use cylinder::{
    MIN_CYLINDER_HALF_HEIGHT, collide_capsule_cylinder, collide_cylinder_box,
    collide_cylinder_cylinder, collide_sphere_cylinder, ray_cylinder,
};
pub use geometry::{
    Aabb3, ContactManifold, WorldShape, closest_point_on_segment, closest_points_segment_segment,
    collide_box_box, collide_capsule_box, collide_capsule_capsule, collide_capsule_sphere,
    collide_shape_floor, collide_shapes, collide_sphere_box, collide_sphere_sphere, ray_box,
    ray_capsule, ray_sphere, raycast_shape,
};
pub use query::{RaycastHit, overlap_aabb, overlap_sphere, raycast_world};
pub use soft_tissue::{
    BarycentricBind, MAX_BINDS, MAX_LBFGS_MEMORY, MAX_LINE_SEARCH_STEPS, MAX_PCG_ITERS,
    MAX_POISSON_RATIO, MAX_SOLVE_ITERS, MAX_TET_VERTS, MAX_TETS, SnhEigensystem,
    SoftTissueMaterial, SoftTissueSolveConfig, SoftTissueSolveReport, SoftTissueSolverKind,
    TetMesh, TetPinConstraint, TetPinKind, apply_barycentric_delta, bind_vertices_to_tet_mesh,
    signed_svd_3x3, snh_energy_and_pk1, snh_hessian_eigensystem, solve_soft_tissue_quasistatic,
};
pub use types::{
    AngularBody, BodyKind, CharacterController, Collider, ContactEvent, MAX_INERTIA_MOMENT,
    MIN_INERTIA_MOMENT, PhysicsConfig, PhysicsTelemetry, RigidBody, ShapeKind,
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
        .emits::<ContactEvent>();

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
        .emits::<ContactEvent>();

    app.schedule(
        r#"
        [[tick]]
        name = "physics::step"
        "#,
    )
    .expect("valid scrim-physics 6-DOF schedule");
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

/// Opt-in 6-DOF physics plugin extending [`PLUGIN`] with the reflected [`AngularBody`]
/// component, off-center contact lever-arm impulses, anisotropic Coulomb friction, and
/// angular-momentum-conserving midpoint orientation integration.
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
