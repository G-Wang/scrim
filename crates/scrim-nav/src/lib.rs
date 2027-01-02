//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic 3D navigation mesh, pathfinding, dynamic obstacle, and local
//! avoidance crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero GPU/window/audio dependencies, zero
//!   `HashMap`/`HashSet`, and zero mutable process-wide or thread-local globals.
//! - All math flows strictly through `scrim-math` (`dmath`, `spatial`, scalar
//!   `glam`) under the workspace `clippy.toml` bans.
//! - **Reflected ECS types ([`types`]):** [`NavAgent`], [`NavAgentStatus`],
//!   [`NavObstacle`], [`ObstacleShape`], [`NavConfig`], [`NavTelemetry`],
//!   [`NavEvent`], and [`NavEventKind`] — all inspectable via `scrim describe`,
//!   overridable via `[sim.set]`, and snapshot/diff safe.
//! - **Snapshot-persisted 3D NavMesh ([`mesh`]):** Stored in Scrim's opaque
//!   `"nav::mesh"` store with a DoS-safe canonical little-endian binary codec
//!   (`NavMesh::to_bytes` / `NavMesh::from_bytes`) so `Sim::snapshot()` /
//!   `Sim::restore()` / `Sim::hash()` capture the full navigation mesh.
//! - **Clean-room 3D voxel heightfield builder ([`builder`]):** [`NavMeshBuilder`]
//!   rasterizes arbitrary triangles and oriented boxes into multi-level open
//!   walkable spans (handling bridges, stairs, ramps, pillars, overhangs, and
//!   custom area/cost volumes), erodes by `agent_radius`, and merges into
//!   T-junction-free convex polygons (`<= 16` vertices).
//! - **Deterministic queries, clearance & pathfinding ([`query`], [`clearance`]):**
//!   [`nearest_point`], [`nearest_clear_point`], [`raycast_nav`], [`move_along_surface`],
//!   [`find_path`], and [`find_path_with_diagnostics`] (deterministic A* with total-order
//!   tie-breaking + exact `O(N)` Lee–Preparata deque funnel string-pulling when
//!   obstacle-free, bounded portal-keyed obstacle-aware A* retaining up to `8`
//!   widest clipped portal gaps (`>= max(1e-3 m, 1e-6 * portal_len)` when
//!   obstacles clip a shared edge—including stepped multi-level risers) with
//!   `48`-candidate intra-polygon detour legs (using exact `f64` zero-trig
//!   tangent-arc corners around direct-blocking cylinders), fan-surface checks
//!   on non-planar polygons, wall-sealing across multi-polygon floors,
//!   coplanar/surface-verified shortcutting when active blocking obstacles
//!   overlap the mesh, bounded connected-layer obstacle-clearance destination
//!   lookup via [`nearest_clear_point`], and exact [`UnreachableReason`] diagnostics).
//! - **Steering, local avoidance & opt-in unreachable tracing ([`steering`], [`trace`]):**
//!   Budgeted per-tick replanning, smooth arrival braking, controlled mid-route
//!   braking ([`NavAgent::request_stop`] / [`NavAgentStatus::Stopping`]),
//!   reciprocal predictive peer avoidance with right-hand symmetry breaking,
//!   dynamic obstacle avoidance with per-agent mutual layer/mask filtering
//!   ([`NavAgent::obstacle_layer`]/[`NavAgent::obstacle_mask`] vs.
//!   [`NavObstacle::agent_layer`]/[`NavObstacle::agent_mask`]), optional surface
//!   clamping, and opt-in
//!   hash-invisible [`NavUnreachableTrace`] (`attach_nav_unreachable_trace`)
//!   recording steering-time [`UnreachableReason`]s and blocking obstacle
//!   entities without affecting `Sim::hash()` / `Sim::snapshot()`.
//!   Navigation entities must keep unit `Transform::scale == Vec3::ONE` (size
//!   footprints via `NavAgent::radius` / `NavObstacle::half_extents`; non-unit
//!   scales fail loudly with `E-NAV`).

#![forbid(unsafe_code)]

pub mod builder;
pub mod clearance;
pub mod mesh;
pub mod query;
pub mod steering;
pub mod trace;
pub mod types;

pub use builder::{NavBuildConfig, NavMeshBuilder};
pub use clearance::nearest_clear_point;
pub use mesh::{
    MAX_COST_MUL, MAX_MESH_POLYS, MAX_MESH_VERTICES, MAX_POLY_VERTS, MIN_COST_MUL, NavMesh,
    NavPoint, NavPoly, PolyInput,
};
pub use query::{
    NavPath, NavRaycastHit, ObstacleFootprint, PathQuery, PathStatus, UnreachableReason, find_path,
    find_path_with_diagnostics, move_along_surface, nearest_point, raycast_nav,
};
pub use trace::{
    MAX_NAV_UNREACHABLE_TRACE_SAMPLES, NavUnreachableSample, NavUnreachableTrace,
    attach_nav_unreachable_trace, attach_nav_unreachable_trace_with_limit,
    detach_nav_unreachable_trace, nav_unreachable_trace, nav_unreachable_trace_mut,
};
pub use types::{
    MAX_AGENT_PATH_LEN, MAX_NAV_COORD, NavAgent, NavAgentStatus, NavConfig, NavEvent, NavEventKind,
    NavObstacle, NavTelemetry, ObstacleShape, validate_nav_transform,
};

use scrim_core::{App, Assertion, Entity, Error, Plugin, Sim, Transform, Value};
use scrim_math::dmath;
use serde_json::json;

/// Constructs a prescriptive `E-NAV` error.
#[inline]
pub fn nav_err(msg: impl Into<String>) -> Error {
    Error::new("E-NAV", msg)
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

fn assert_all_arrived(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("nav::all_arrived", params, &[])?;
    let tel = sim.world.try_resource::<NavTelemetry>()?;
    let agents = sim.world.try_column::<NavAgent>()?;

    let mut targeted = 0usize;
    let mut not_arrived: Vec<Entity> = Vec::new();
    for (e, ag) in agents.iter() {
        if ag.target.is_some() {
            targeted += 1;
            if ag.status != NavAgentStatus::Arrived {
                not_arrived.push(e);
            }
        }
    }
    not_arrived.sort_unstable();
    let pending: Vec<String> = not_arrived
        .into_iter()
        .map(|e| format!("{}:{}", e.index, e.generation))
        .collect();

    let pass = tel.steps > 0 && targeted > 0 && pending.is_empty();
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "targeted": targeted,
        "not_arrived": pending,
    }))
}

fn assert_no_overlap(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("nav::no_overlap", params, &["max"])?;
    let raw = params
        .get("max")
        .ok_or_else(|| Error::path("nav::no_overlap requires float parameter `max`"))?;
    let max_allowed = raw
        .as_f64()
        .ok_or_else(|| Error::path(format!("nav::no_overlap `max` must be a number, got {raw}")))?
        as f32;
    if !max_allowed.is_finite() || max_allowed < 0.0 {
        return Err(Error::path(format!(
            "nav::no_overlap `max` = {max_allowed} must be finite and >= 0.0"
        )));
    }
    let tel = sim.world.try_resource::<NavTelemetry>()?;
    let pass = tel.steps > 0 && tel.active_agents > 0 && tel.peak_agent_overlap <= max_allowed;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_agents": tel.active_agents,
        "peak_agent_overlap": tel.peak_agent_overlap,
        "max_agent_overlap": tel.max_agent_overlap,
        "max_allowed": max_allowed,
    }))
}

fn assert_on_navmesh(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("nav::on_navmesh", params, &["max_dist"])?;
    let raw = params
        .get("max_dist")
        .ok_or_else(|| Error::path("nav::on_navmesh requires float parameter `max_dist`"))?;
    let max_dist = raw.as_f64().ok_or_else(|| {
        Error::path(format!(
            "nav::on_navmesh `max_dist` must be a number, got {raw}"
        ))
    })? as f32;
    if !max_dist.is_finite() || max_dist < 0.0 {
        return Err(Error::path(format!(
            "nav::on_navmesh `max_dist` = {max_dist} must be finite and >= 0.0"
        )));
    }

    let tel = sim.world.try_resource::<NavTelemetry>()?;
    let cfg = sim.world.try_resource::<NavConfig>()?;
    let mesh = sim.world.try_opaque::<NavMesh>()?;
    let agents = sim.world.try_column::<NavAgent>()?;
    let xfs = sim.world.try_column::<Transform>()?;

    let mut checked = 0usize;
    let mut worst_dist: Option<f32> = None;
    let mut off_mesh_entities: Vec<Entity> = Vec::new();

    for (e, ag) in agents.iter() {
        checked += 1;
        let Some(xf) = xfs.get(e) else {
            off_mesh_entities.push(e);
            continue;
        };
        let snapped = nearest_point(&mesh, xf.translation, cfg.max_vertical_snap, ag.mask)?;
        match snapped {
            Some(np) => {
                let d = np.dist_sq.sqrt();
                worst_dist = Some(worst_dist.map_or(d, |w| dmath::max(w, d)));
                if d > max_dist {
                    off_mesh_entities.push(e);
                }
            }
            None => {
                off_mesh_entities.push(e);
            }
        }
    }
    off_mesh_entities.sort_unstable();
    let off_mesh: Vec<String> = off_mesh_entities
        .into_iter()
        .map(|e| format!("{}:{}", e.index, e.generation))
        .collect();

    let pass = tel.steps > 0 && checked > 0 && !mesh.is_empty() && off_mesh.is_empty();
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "checked": checked,
        "worst_dist": worst_dist,
        "max_dist": max_dist,
        "off_mesh": off_mesh,
    }))
}

static ASSERTIONS: &[Assertion] = &[
    Assertion {
        name: "all_arrived",
        params: "{}",
        doc: "Assert nav stepped at least once and every NavAgent with a target reached Arrived (fails on 0 targeted agents)",
        f: assert_all_arrived,
    },
    Assertion {
        name: "no_overlap",
        params: "{ max: f32 }",
        doc: "Assert nav stepped at least once with >= 1 active agent and historical peak post-step peer/matching-obstacle overlap stayed <= `max` meters",
        f: assert_no_overlap,
    },
    Assertion {
        name: "on_navmesh",
        params: "{ max_dist: f32 }",
        doc: "Assert nav stepped at least once with >= 1 active agent on a non-empty NavMesh and every agent lies within `max_dist` meters of a walkable polygon",
        f: assert_on_navmesh,
    },
];

fn build_plugin(app: &mut App) {
    app.component::<NavAgent>()
        .component::<NavObstacle>()
        .resource(NavConfig::default())
        .resource(NavTelemetry::default())
        .event::<NavEvent>()
        .opaque(
            "nav::mesh",
            |_| NavMesh::empty(),
            NavMesh::to_bytes,
            |bytes, _| NavMesh::from_bytes(bytes),
        );

    app.system("nav::step", steering::step_nav)
        .doc("deterministic navmesh pathfinding, dynamic obstacle replanning, and local avoidance tick")
        .reads::<NavConfig>()
        .reads::<NavObstacle>()
        .reads_opaque::<NavMesh>()
        .writes::<Transform>()
        .writes::<NavAgent>()
        .writes::<NavTelemetry>()
        .emits::<NavEvent>();

    app.schedule(
        r#"
        [[tick]]
        name = "nav::step"
        "#,
    )
    .expect("valid scrim-nav schedule");
}

/// Core `nav` simulation plugin registering reflected navigation types, opaque
/// `"nav::mesh"` store, `nav::step`, and built-in assertions (`nav::all_arrived`,
/// `nav::no_overlap`, `nav::on_navmesh`).
pub static PLUGIN: Plugin = Plugin {
    name: "nav",
    doc: "Clean-room deterministic 3D navigation mesh, A* + funnel pathfinding, dynamic obstacles, and local avoidance",
    build: build_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};
