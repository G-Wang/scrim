//! Reflected deterministic navigation components, resources, events, and validators.

use scrim_core::{Entity, Error, Transform, reflect, reflect_enum};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{dot4, normalize4};

use crate::nav_err;

/// Maximum world coordinate magnitude accepted by navigation poses and targets.
pub const MAX_NAV_COORD: f32 = 100_000.0;

/// Maximum waypoints stored on a [`NavAgent`].
pub const MAX_AGENT_PATH_LEN: usize = 65_535;

reflect_enum! {
    /// Execution state of a [`NavAgent`].
    pub enum NavAgentStatus {
        /// No active target (`target == None`).
        Idle,
        /// Actively following a computed path toward `target`.
        Moving,
        /// Reached within `arrival_tolerance` of `target`.
        Arrived,
        /// No valid walkable path could be found from the agent's position to `target`.
        Unreachable,
        /// Path was partially computed or obstructed while awaiting a replan.
        Blocked,
        /// Braking smoothly toward rest (`target == None`) under `max_accel` while keeping
        /// local peer/obstacle avoidance and surface clamping active, before settling to `Idle`.
        Stopping,
    }
}

reflect_enum! {
    /// Footprint geometry of a runtime [`NavObstacle`].
    pub enum ObstacleShape {
        /// Vertical cylinder of radius `half_extents.x` and half-height `half_extents.y`.
        Cylinder,
        /// Oriented box with half-extents `(hx, hy, hz)` projected onto horizontal XZ via the yaw component of `Transform::rotation` (pitch/roll are ignored).
        Box,
    }
}

reflect_enum! {
    /// Semantic kind of a [`NavEvent`] emitted during `nav::step`.
    pub enum NavEventKind {
        /// Initial path successfully computed for a new target.
        PathComputed,
        /// Existing path refreshed due to timer, navmesh version, or dynamic obstacle change.
        Repathed,
        /// Agent transitioned into [`NavAgentStatus::Arrived`].
        Arrived,
        /// No valid path found to the requested target.
        Unreachable,
        /// Agent reached a partial/blocked frontier without reaching the full target.
        Blocked,
    }
}

reflect! {
    /// Deterministic autonomous navigation agent component paired with [`Transform`].
    ///
    /// When [`NavConfig::integrate_transforms`] is `true` (default), `nav::step` updates
    /// both `velocity` and `Transform::translation` (optionally clamping to the navmesh
    /// surface via [`NavConfig::snap_to_surface`]). When `false`, `nav::step` computes
    /// `velocity` only so gameplay code or `scrim-physics` (`CharacterController::desired_velocity`)
    /// can drive movement without fighting over `Transform`.
    pub struct NavAgent {
        /// Active world-space destination (`None` clears path, zeroes velocity, and sets `Idle` unless `status == Stopping` via [`NavAgent::request_stop`]).
        pub target: Option<Vec3> ["m"] [-100_000.0..=100_000.0] = None,
        /// Agent horizontal footprint radius used for peer/obstacle avoidance and portal clearance.
        pub radius: f32 ["m"] [0.05..=50.0] = 0.4,
        /// Hard maximum horizontal cruising speed cap (`m/s`, applied after acceleration clamping; lowering it below current speed clamps immediately).
        pub max_speed: f32 ["m/s"] [0.0..=100.0] = 5.0,
        /// Horizontal steering acceleration limit (`m/s^2`).
        pub max_accel: f32 ["m/s^2"] [0.1..=500.0] = 25.0,
        /// Distance (`m`) to `target` within which the agent transitions to `Arrived`.
        pub arrival_tolerance: f32 ["m"] [0.01..=50.0] = 0.25,
        /// Local reciprocal peer/obstacle avoidance blending weight (`0.0` disables avoidance).
        pub avoidance_weight: f32 [0.0..=5.0] = 1.0,
        /// Predictive lookahead horizon (`s`) for local collision avoidance.
        pub avoidance_horizon: f32 ["s"] [0.05..=10.0] = 1.5,
        /// Periodic replanning interval (`s`; `0.0` replans only on target, mesh, or obstacle changes).
        pub repath_interval: f32 ["s"] [0.0..=30.0] = 0.5,
        /// Deterministic countdown timer (`s`) until the next periodic replan.
        pub repath_timer: f32 ["s"] [0.0..=30.0] = 0.0,
        /// Current steered world-space velocity (`m/s`).
        pub velocity: Vec3 ["m/s"] [-200.0..=200.0] = Vec3::ZERO,
        /// Current navigation lifecycle status.
        pub status: NavAgentStatus = NavAgentStatus::Idle,
        /// Remaining string-pulled world waypoints (`path[waypoint_index..]` are ahead).
        pub path: Vec<Vec3> = Vec::new(),
        /// Active cursor into `path`.
        pub waypoint_index: u32 [0..=65_535] = 0,
        /// Last destination planned against (used to trigger automatic replanning when `target` changes).
        pub cached_target: Option<Vec3> ["m"] [-100_000.0..=100_000.0] = None,
        /// Last `NavMesh::version()` planned against.
        pub cached_mesh_version: u64 = 0,
        /// Last matching path-blocking dynamic-obstacle canonical hash planned against.
        pub cached_obstacle_hash: u64 = 0,
        /// Walkable area bitmask (`(poly.area_mask & agent.mask) != 0` required to traverse a polygon).
        pub mask: u32 = 0xffff_ffff,
        /// Agent layer bitmask matched against [`NavObstacle::agent_mask`] (`0` ignores all dynamic obstacles).
        pub obstacle_layer: u32 = 1,
        /// Obstacle-layer bitmask matched against [`NavObstacle::agent_layer`] (interacts iff `(agent.obstacle_layer & obs.agent_mask) != 0 && (obs.agent_layer & agent.obstacle_mask) != 0`).
        pub obstacle_mask: u32 = 0xffff_ffff,
    }
}

impl NavAgent {
    /// Creates a navigation agent with the given radius (`m`) and cruising speed (`m/s`).
    pub fn new(radius: f32, max_speed: f32) -> Self {
        Self {
            radius,
            max_speed,
            ..Self::default()
        }
    }

    /// Builder setting the initial world-space destination.
    pub fn with_target(mut self, target: Vec3) -> Self {
        self.target = Some(target);
        self
    }

    /// Builder setting the walkable area bitmask.
    pub fn with_mask(mut self, mask: u32) -> Self {
        self.mask = mask;
        self
    }

    /// Builder setting the dynamic-obstacle filtering `obstacle_layer` and `obstacle_mask`
    /// bitmasks (distinct from walkable polygon [`Self::mask`]).
    pub fn with_obstacle_layer_mask(mut self, layer: u32, mask: u32) -> Self {
        self.obstacle_layer = layer;
        self.obstacle_mask = mask;
        self
    }

    /// Returns `true` if `obstacle` is enabled and passes mutual agent/obstacle layer-mask filtering.
    #[inline]
    pub fn interacts_with_obstacle(&self, obstacle: &NavObstacle) -> bool {
        obstacle.affects_agent(self)
    }

    /// Builder setting the arrival tolerance (`m`).
    pub fn with_arrival_tolerance(mut self, tol: f32) -> Self {
        self.arrival_tolerance = tol;
        self
    }

    /// Builder setting the local avoidance weight and lookahead horizon (`s`).
    pub fn with_avoidance(mut self, weight: f32, horizon: f32) -> Self {
        self.avoidance_weight = weight;
        self.avoidance_horizon = horizon;
        self
    }

    /// Sets a new world destination unconditionally (non-finite/out-of-range targets fail loudly
    /// with `E-NAV` on the next `nav::step`). Calling this during [`NavAgentStatus::Stopping`]
    /// resumes navigation immediately with the preserved `max_speed` and current `velocity`.
    pub fn set_target(&mut self, target: Vec3) {
        self.target = Some(target);
    }

    /// Hard-cancels navigation: clears the destination and path, zeroes `velocity` immediately
    /// (zero braking travel), and marks the agent [`NavAgentStatus::Idle`].
    ///
    /// For a deceleration-limited mid-route stop that respects `max_accel` and keeps obstacle/peer
    /// safety active while preserving `max_speed`, use [`Self::request_stop`].
    pub fn clear_target(&mut self) {
        self.target = None;
        self.cached_target = None;
        self.path.clear();
        self.waypoint_index = 0;
        self.velocity = Vec3::ZERO;
        self.status = NavAgentStatus::Idle;
    }

    /// Requests a controlled mid-route stop without modifying `max_speed`.
    ///
    /// Clears `target`, `cached_target`, `path`, `waypoint_index`, and `repath_timer` while
    /// preserving `velocity` and `max_speed`:
    /// - If the agent has non-zero horizontal speed, sets `status` to [`NavAgentStatus::Stopping`]
    ///   so subsequent `nav::step` ticks decelerate smoothly toward rest under `max_accel`
    ///   (unobstructed discrete stopping distance `≈ v² / (2·max_accel) - v·dt/2` when `v / (max_accel·dt)`
    ///   is an integer; any non-zero valid `velocity.y` and any overspeed `‖velocity.xz‖ > max_speed`
    ///   clamp immediately on tick 1), keeping dynamic-obstacle and peer avoidance plus surface
    ///   clamping active before settling to [`NavAgentStatus::Idle`] once `velocity == Vec3::ZERO`.
    /// - If horizontal speed is already zero (and `velocity.y` is valid), zeroes `velocity` and
    ///   transitions directly to [`NavAgentStatus::Idle`].
    ///
    /// Call [`Self::set_target`] at any time during braking to resume without losing `max_speed`
    /// (replanning on the next tick, or continuing smooth braking until a repath slot opens if
    /// `NavConfig::max_repaths_per_tick` is saturated), or [`Self::clear_target`] for an immediate
    /// hard stop.
    pub fn request_stop(&mut self) {
        self.target = None;
        self.cached_target = None;
        self.path.clear();
        self.waypoint_index = 0;
        self.repath_timer = 0.0;
        if self.velocity.x == 0.0
            && self.velocity.z == 0.0
            && self.velocity.y.is_finite()
            && (-200.0..=200.0).contains(&self.velocity.y)
        {
            self.velocity = Vec3::ZERO;
            self.status = NavAgentStatus::Idle;
        } else {
            self.status = NavAgentStatus::Stopping;
        }
    }

    /// Validates all fields strictly against declared `reflect!` ranges and invariants.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if let Some(t) = self.target
            && !vec3_in_range(t, -MAX_NAV_COORD, MAX_NAV_COORD)
        {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.target={t:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
                entity.index, entity.generation
            )));
        }
        if let Some(ct) = self.cached_target
            && !vec3_in_range(ct, -MAX_NAV_COORD, MAX_NAV_COORD)
        {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.cached_target={ct:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
                entity.index, entity.generation
            )));
        }
        if !self.radius.is_finite() || !(0.05..=50.0).contains(&self.radius) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.radius={} must be finite and in [0.05, 50.0]",
                entity.index, entity.generation, self.radius
            )));
        }
        if !self.max_speed.is_finite() || !(0.0..=100.0).contains(&self.max_speed) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.max_speed={} must be finite and in [0.0, 100.0]",
                entity.index, entity.generation, self.max_speed
            )));
        }
        if !self.max_accel.is_finite() || !(0.1..=500.0).contains(&self.max_accel) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.max_accel={} must be finite and in [0.1, 500.0]",
                entity.index, entity.generation, self.max_accel
            )));
        }
        if !self.arrival_tolerance.is_finite() || !(0.01..=50.0).contains(&self.arrival_tolerance) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.arrival_tolerance={} must be finite and in [0.01, 50.0]",
                entity.index, entity.generation, self.arrival_tolerance
            )));
        }
        if !self.avoidance_weight.is_finite() || !(0.0..=5.0).contains(&self.avoidance_weight) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.avoidance_weight={} must be finite and in [0.0, 5.0]",
                entity.index, entity.generation, self.avoidance_weight
            )));
        }
        if !self.avoidance_horizon.is_finite() || !(0.05..=10.0).contains(&self.avoidance_horizon) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.avoidance_horizon={} must be finite and in [0.05, 10.0]",
                entity.index, entity.generation, self.avoidance_horizon
            )));
        }
        if !self.repath_interval.is_finite() || !(0.0..=30.0).contains(&self.repath_interval) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.repath_interval={} must be finite and in [0.0, 30.0]",
                entity.index, entity.generation, self.repath_interval
            )));
        }
        if !self.repath_timer.is_finite() || !(0.0..=30.0).contains(&self.repath_timer) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.repath_timer={} must be finite and in [0.0, 30.0]",
                entity.index, entity.generation, self.repath_timer
            )));
        }
        if !vec3_in_range(self.velocity, -200.0, 200.0) {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.velocity={:?} must be finite and in [-200.0, 200.0]",
                entity.index, entity.generation, self.velocity
            )));
        }
        if self.path.len() > MAX_AGENT_PATH_LEN {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.path length {} exceeds maximum {MAX_AGENT_PATH_LEN}",
                entity.index,
                entity.generation,
                self.path.len()
            )));
        }
        if (self.waypoint_index as usize) > self.path.len() {
            return Err(nav_err(format!(
                "entity {}:{} NavAgent.waypoint_index={} exceeds path length {}",
                entity.index,
                entity.generation,
                self.waypoint_index,
                self.path.len()
            )));
        }
        for (i, wp) in self.path.iter().enumerate() {
            if !vec3_in_range(*wp, -MAX_NAV_COORD, MAX_NAV_COORD) {
                return Err(nav_err(format!(
                    "entity {}:{} NavAgent.path[{i}]={wp:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
                    entity.index, entity.generation
                )));
            }
        }
        Ok(())
    }
}

reflect! {
    /// Dynamic runtime obstacle component paired with [`Transform`].
    ///
    /// When `enabled == true`, agents whose `(obstacle_layer, obstacle_mask)` pass mutual
    /// filtering against `(agent_layer, agent_mask)` steer around the obstacle footprint and
    /// (if `blocks_path == true`) treat portals occluded by the obstacle as blocked in A*.
    pub struct NavObstacle {
        /// Cylindrical or oriented-box footprint shape.
        pub kind: ObstacleShape = ObstacleShape::Cylinder,
        /// Shape half-dimensions (`m`): `Cylinder` uses `x` as radius and `y` as half-height; `Box` uses `(hx, hy, hz)`.
        pub half_extents: Vec3 ["m"] [0.05..=1000.0] = Vec3::new(0.5, 1.0, 0.5),
        /// Whether this obstacle is active (`false` disables both path blocking and avoidance).
        pub enabled: bool = true,
        /// When `true`, A* avoids portals occluded by this obstacle and triggers automatic replanning for matching agents.
        pub blocks_path: bool = true,
        /// Obstacle layer bitmask matched against [`NavAgent::obstacle_mask`] (`0` affects no agents).
        pub agent_layer: u32 = 1,
        /// Agent-layer bitmask matched against [`NavAgent::obstacle_layer`] (interacts iff `(agent.obstacle_layer & obs.agent_mask) != 0 && (obs.agent_layer & agent.obstacle_mask) != 0`).
        pub agent_mask: u32 = 0xffff_ffff,
    }
}

impl NavObstacle {
    /// Creates an active cylindrical dynamic obstacle with radius (`m`) and half-height (`m`).
    pub fn cylinder(radius: f32, half_height: f32) -> Self {
        Self {
            kind: ObstacleShape::Cylinder,
            half_extents: Vec3::new(radius, half_height, radius),
            enabled: true,
            blocks_path: true,
            agent_layer: 1,
            agent_mask: 0xffff_ffff,
        }
    }

    /// Creates an active oriented-box dynamic obstacle with half-extents `(hx, hy, hz)` (`m`).
    pub fn cuboid(hx: f32, hy: f32, hz: f32) -> Self {
        Self {
            kind: ObstacleShape::Box,
            half_extents: Vec3::new(hx, hy, hz),
            enabled: true,
            blocks_path: true,
            agent_layer: 1,
            agent_mask: 0xffff_ffff,
        }
    }

    /// Builder setting the obstacle filtering `agent_layer` and `agent_mask` bitmasks controlling
    /// which [`NavAgent`]s interact with this obstacle across pathfinding, steering, push-out, and
    /// overlap telemetry.
    pub fn with_agent_layer_mask(mut self, layer: u32, mask: u32) -> Self {
        self.agent_layer = layer;
        self.agent_mask = mask;
        self
    }

    /// Returns `true` if this obstacle is enabled and passes mutual layer/mask filtering against `agent`.
    #[inline]
    pub fn affects_agent(&self, agent: &NavAgent) -> bool {
        self.enabled
            && obstacle_filter_matches(
                agent.obstacle_layer,
                agent.obstacle_mask,
                self.agent_layer,
                self.agent_mask,
            )
    }

    /// Validates all obstacle fields against `reflect!` bounds.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if !vec3_in_range(self.half_extents, 0.05, 1000.0) {
            return Err(nav_err(format!(
                "entity {}:{} NavObstacle.half_extents={:?} must be finite and in [0.05, 1000.0]",
                entity.index, entity.generation, self.half_extents
            )));
        }
        Ok(())
    }
}

/// Mutual bitmask filter between a [`NavAgent`] (`obstacle_layer`, `obstacle_mask`) and an enabled
/// [`NavObstacle`] (`agent_layer`, `agent_mask`).
#[inline]
pub(crate) fn obstacle_filter_matches(
    agent_layer: u32,
    agent_mask: u32,
    obs_layer: u32,
    obs_mask: u32,
) -> bool {
    (agent_layer & obs_mask) != 0 && (obs_layer & agent_mask) != 0
}

reflect! {
    /// Global deterministic navigation solver configuration resource.
    pub struct NavConfig {
        /// When `true`, `nav::step` integrates `NavAgent::velocity` into `Transform::translation`.
        pub integrate_transforms: bool = true,
        /// When `true` and a non-empty `NavMesh` is present, activates Step 3c's walkable-LOS
        /// intermediate corner guard (even when `integrate_transforms == false`) and, when
        /// `integrate_transforms == true`, constrains movement strictly to the navmesh surface.
        pub snap_to_surface: bool = true,
        /// Maximum agent paths recomputed per tick (priority-first round-robin via `NavTelemetry::repath_cursor`; events emitted in canonical `Entity` order).
        pub max_repaths_per_tick: u32 [1..=4096] = 64,
        /// Hard A* polygon expansion cap per pathfinding query.
        pub max_astar_expansions: u32 [16..=100_000] = 4096,
        /// Deterministic local-avoidance relaxation passes per tick (`0` skips peer separation).
        pub avoidance_iterations: u32 [0..=8] = 2,
        /// Maximum horizontal neighbor search distance (`m`) for peer avoidance.
        pub neighbor_dist: f32 ["m"] [0.2..=50.0] = 4.0,
        /// Maximum vertical delta (`m`) when snapping an agent/target onto a multi-level navmesh.
        pub max_vertical_snap: f32 ["m"] [0.05..=20.0] = 2.0,
    }
}

impl NavConfig {
    /// Validates all configuration parameters strictly against `reflect!` bounds.
    pub fn validate(&self) -> Result<(), Error> {
        if !(1..=4096).contains(&self.max_repaths_per_tick) {
            return Err(nav_err(format!(
                "NavConfig.max_repaths_per_tick={} must be in 1..=4096",
                self.max_repaths_per_tick
            )));
        }
        if !(16..=100_000).contains(&self.max_astar_expansions) {
            return Err(nav_err(format!(
                "NavConfig.max_astar_expansions={} must be in 16..=100000",
                self.max_astar_expansions
            )));
        }
        if self.avoidance_iterations > 8 {
            return Err(nav_err(format!(
                "NavConfig.avoidance_iterations={} must be in 0..=8",
                self.avoidance_iterations
            )));
        }
        if !self.neighbor_dist.is_finite() || !(0.2..=50.0).contains(&self.neighbor_dist) {
            return Err(nav_err(format!(
                "NavConfig.neighbor_dist={} must be finite and in [0.2, 50.0]",
                self.neighbor_dist
            )));
        }
        if !self.max_vertical_snap.is_finite() || !(0.05..=20.0).contains(&self.max_vertical_snap) {
            return Err(nav_err(format!(
                "NavConfig.max_vertical_snap={} must be finite and in [0.05, 20.0]",
                self.max_vertical_snap
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Per-tick deterministic navigation telemetry resource.
    pub struct NavTelemetry {
        /// Total non-paused `nav::step` executions completed.
        pub steps: u64 = 0,
        /// Number of active [`NavAgent`] entities processed on the latest tick.
        pub active_agents: u32 = 0,
        /// Number of agents currently in [`NavAgentStatus::Moving`].
        pub moving_agents: u32 = 0,
        /// Number of agents currently in [`NavAgentStatus::Arrived`].
        pub arrived_agents: u32 = 0,
        /// Number of agents currently in [`NavAgentStatus::Unreachable`].
        pub unreachable_agents: u32 = 0,
        /// Cumulative count of A* path queries executed across all ticks.
        pub paths_computed: u64 = 0,
        /// Number of enabled [`NavObstacle`] entities on the latest tick.
        pub active_obstacles: u32 = 0,
        /// True post-step worst horizontal overlap (`m`) on the latest tick across agent-agent and matching agent-obstacle pairs.
        pub max_agent_overlap: f32 ["m"] = 0.0,
        /// Historical peak post-step horizontal overlap (`m`) observed across all stepped ticks (asserted by `nav::no_overlap`).
        pub peak_agent_overlap: f32 ["m"] = 0.0,
        /// Deterministic round-robin cursor preventing `max_repaths_per_tick` starvation of higher-index entities.
        pub repath_cursor: u32 = 0,
    }
}

reflect! {
    /// Deterministic navigation lifecycle event emitted by `nav::step`.
    pub struct NavEvent {
        /// Agent entity emitting the event.
        pub agent: Entity,
        /// Semantic transition kind.
        pub kind: NavEventKind,
        /// Target coordinate associated with the transition.
        pub target: Vec3 ["m"] = Vec3::ZERO,
        /// Number of waypoints in the active path (`0` if unreachable/idle).
        pub path_len: u32 = 0,
        /// Remaining straight-line distance (`m`) to `target`.
        pub remaining_distance: f32 ["m"] = 0.0,
    }
}

/// Returns `true` if every component of `v` is finite and lies in `[lo, hi]`.
#[inline]
pub(crate) fn vec3_in_range(v: Vec3, lo: f32, hi: f32) -> bool {
    v.x.is_finite()
        && v.y.is_finite()
        && v.z.is_finite()
        && v.x >= lo
        && v.x <= hi
        && v.y >= lo
        && v.y <= hi
        && v.z >= lo
        && v.z <= hi
}

/// Validates a navigation entity's [`Transform`]: finite translation in
/// `[-MAX_NAV_COORD, MAX_NAV_COORD]`, unit `scale` (`|scale - 1.0| <= 1e-4`),
/// and finite non-zero `rotation`, returning its deterministically normalized quaternion.
pub fn validate_nav_transform(entity: Entity, xf: &Transform, role: &str) -> Result<Quat, Error> {
    if !vec3_in_range(xf.translation, -MAX_NAV_COORD, MAX_NAV_COORD) {
        return Err(nav_err(format!(
            "entity {}:{} ({role}) Transform.translation={:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
            entity.index, entity.generation, xf.translation
        )));
    }
    if !xf.scale.is_finite()
        || (xf.scale.x - 1.0).abs() > 1e-4
        || (xf.scale.y - 1.0).abs() > 1e-4
        || (xf.scale.z - 1.0).abs() > 1e-4
    {
        return Err(nav_err(format!(
            "entity {}:{} ({role}) Transform.scale={:?} must be unit (1, 1, 1); size navigation footprints via NavAgent.radius or NavObstacle.half_extents",
            entity.index, entity.generation, xf.scale
        )));
    }
    let q = xf.rotation;
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return Err(nav_err(format!(
            "entity {}:{} ({role}) Transform.rotation={q:?} must be finite",
            entity.index, entity.generation
        )));
    }
    let len_sq = dot4(q, q);
    if !len_sq.is_finite() || len_sq < 1e-6 {
        return Err(nav_err(format!(
            "entity {}:{} ({role}) Transform.rotation={q:?} has degenerate zero length",
            entity.index, entity.generation
        )));
    }
    Ok(normalize4(q))
}
