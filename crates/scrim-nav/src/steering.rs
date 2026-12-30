//! Deterministic `nav::step` ECS system: budgeted A* replanning, waypoint following,
//! reciprocal predictive local avoidance, dynamic obstacle avoidance, surface-clamped
//! integration, and true post-step overlap telemetry.

mod lanes;
use lanes::Obstacles;

use scrim_core::{Ctx, Entity, Error, Transform};
use scrim_math::dmath;
use scrim_math::glam::Vec3;
use scrim_math::hash::Fnv1a64;

use crate::mesh::{NavMesh, NavPoint, try_normalize_xz, vec3_len_sq};
use crate::nav_err;
use crate::query::{
    ObstacleFootprint, PathQuery, PathStatus, clamp_xz_length, dist_sq_xz, find_path,
    move_along_surface, nearest_point,
};
use crate::types::{
    MAX_AGENT_PATH_LEN, MAX_NAV_COORD, NavAgent, NavAgentStatus, NavConfig, NavEvent, NavEventKind,
    NavObstacle, NavTelemetry, validate_nav_transform, vec3_in_range,
};

struct AgentWork {
    entity: Entity,
    old_pos: Vec3,
    pos: Vec3,
    old_agent: NavAgent,
    agent: NavAgent,
    pref_vel: Vec3,
    steered_vel: Vec3,
    unperturbed_vel: bool,
    nav_point: Option<NavPoint>,
}

/// Tight vertical arrival tolerance so an agent on one floor cannot falsely mark
/// `Arrived` for a target sitting on another deck directly above or below it.
#[inline]
fn arrival_vert_tol(cfg: &NavConfig, agent: &NavAgent) -> f32 {
    dmath::min(
        cfg.max_vertical_snap,
        dmath::max(agent.arrival_tolerance, 0.35),
    )
}

#[inline]
fn clamp_nav_pos(p: Vec3) -> Vec3 {
    Vec3::new(
        dmath::clamp(p.x, -MAX_NAV_COORD, MAX_NAV_COORD),
        dmath::clamp(p.y, -MAX_NAV_COORD, MAX_NAV_COORD),
        dmath::clamp(p.z, -MAX_NAV_COORD, MAX_NAV_COORD),
    )
}

/// Resolves residual dynamic-obstacle penetration in up to 3 passes strictly along the
/// connected navmesh surface (via [`move_along_surface`]) when surface snapping is active,
/// preventing obstacle push-out from teleporting agents across chasms, off bridges, or
/// through static navmesh walls.
fn push_out_obstacles_on_surface(
    mesh: &NavMesh,
    start_np: Option<NavPoint>,
    pos: Vec3,
    radius: f32,
    area_mask: u32,
    candidates: &Obstacles<'_>,
    snap_to_surface: bool,
) -> Result<(Vec3, Option<NavPoint>), Error> {
    let mut cur_pos = clamp_nav_pos(pos);
    let mut cur_np = start_np;

    for _ in 0..3 {
        let mut any_push = false;
        candidates.visit(cur_pos, None, radius, |obs| {
            if let Some((n, pen)) = obs.push_out_xz(cur_pos, radius) {
                any_push = true;
                let desired = clamp_nav_pos(Vec3::new(
                    cur_pos.x + n.x * pen,
                    cur_pos.y,
                    cur_pos.z + n.z * pen,
                ));
                if snap_to_surface && !mesh.is_empty() {
                    if let Some(np) = cur_np {
                        let moved_np = move_along_surface(mesh, np, desired, area_mask)?;
                        cur_pos = moved_np.pos;
                        cur_np = Some(moved_np);
                    } else {
                        cur_pos = desired;
                    }
                } else {
                    cur_pos = desired;
                }
                return Ok(Some(cur_pos));
            }
            Ok(None)
        })?;
        if !any_push {
            break;
        }
    }

    Ok((cur_pos, cur_np))
}

#[inline]
fn occluded_by_same_obstacle(
    obs_footprints: &[ObstacleFootprint],
    wp: Vec3,
    pos: Vec3,
    radius: f32,
) -> bool {
    obs_footprints
        .iter()
        .any(|o| o.push_out_xz(wp, radius).is_some() && o.push_out_xz(pos, radius + 0.15).is_some())
}

/// Minimum horizontal distance (`m`) to an intermediate waypoint or displaced frontier below
/// which steering zeroes preferred velocity.
const STEER_EPS: f32 = 1e-5;

/// Sub-micrometer normalization floor (`m`) used when closing the final micro-step onto a
/// reachable goal endpoint (`endpoint_reaches_target == true`).
const REACHABLE_STEER_EPS: f32 = 1e-12;

/// Returns `true` when `last_wp` lies within the agent's arrival envelope of `target`
/// (meaning reaching `last_wp` satisfies `Arrived` rather than stopping short at a displaced
/// off-mesh or vertically offset frontier).
#[inline]
fn endpoint_reaches_target(last_wp: Vec3, target: Vec3, arrival_tol: f32, vert_tol: f32) -> bool {
    dist_sq_xz(last_wp, target).sqrt() <= arrival_tol && (last_wp.y - target.y).abs() <= vert_tol
}

/// Returns `(reaches_target, reach_tol, steer_eps)` for `last_wp` relative to `target`.
///
/// - When `last_wp` lies outside the arrival envelope of `target` (e.g., an off-mesh target
///   snapped onto the navmesh boundary or a vertically offset target beyond `vert_tol`),
///   `reach_tol = arrival_tol` and `steer_eps = STEER_EPS`.
/// - When `last_wp` lies inside the arrival envelope of `target` (a reachable on-mesh target
///   or a within-tolerance boundary), both `reach_tol` and `steer_eps` tighten to
///   `REACHABLE_STEER_EPS` so steering closes all the way to `last_wp` instead of halting early.
#[inline]
fn frontier_tols(last_wp: Vec3, target: Vec3, arrival_tol: f32, vert_tol: f32) -> (bool, f32, f32) {
    if endpoint_reaches_target(last_wp, target, arrival_tol, vert_tol) {
        (true, REACHABLE_STEER_EPS, REACHABLE_STEER_EPS)
    } else {
        (false, arrival_tol, STEER_EPS)
    }
}

/// Deterministic fixed-timestep navigation system scheduled as `nav::step`.
pub fn step_nav(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    if !dt.is_finite() || dt < 0.0 {
        return Err(nav_err(format!("nav::step received invalid dt={dt}")));
    }

    let cfg = ctx.res::<NavConfig>()?.clone();
    cfg.validate()?;

    // Navigation reads one immutable mesh for the entire planning and movement pass.
    let mesh = ctx.opaque::<NavMesh>()?;

    // 1. Validate and collect active dynamic obstacles in canonical `Entity` order.
    let mut obstacles: Vec<(Entity, ObstacleFootprint)> = Vec::new();
    {
        let obs_col = ctx.read::<NavObstacle>()?;
        let xf_col = ctx.read::<Transform>()?;
        for (ent, obs) in obs_col.iter() {
            obs.validate(ent)?;
            let Some(xf) = xf_col.get(ent) else {
                return Err(nav_err(format!(
                    "entity {}:{} has NavObstacle without Transform",
                    ent.index, ent.generation
                )));
            };
            let rot = validate_nav_transform(ent, xf, "NavObstacle")?;
            if obs.enabled {
                obstacles.push((
                    ent,
                    ObstacleFootprint::from_pose(
                        xf.translation,
                        rot,
                        obs.kind,
                        obs.half_extents,
                        obs.blocks_path,
                    ),
                ));
            }
        }
    }
    obstacles.sort_unstable_by_key(|(e, _)| *e);

    let blocking_obs_hash = hash_blocking_obstacles(&obstacles);
    let obs_footprints: Vec<ObstacleFootprint> = obstacles.iter().map(|(_, f)| *f).collect();

    // 2. Validate and collect all `NavAgent` entities in canonical `Entity` order.
    let mut agents: Vec<AgentWork> = Vec::new();
    {
        let agent_col = ctx.read::<NavAgent>()?;
        let xf_col = ctx.read::<Transform>()?;
        for (ent, ag) in agent_col.iter() {
            ag.validate(ent)?;
            let Some(xf) = xf_col.get(ent) else {
                return Err(nav_err(format!(
                    "entity {}:{} has NavAgent without Transform",
                    ent.index, ent.generation
                )));
            };
            let _rot = validate_nav_transform(ent, xf, "NavAgent")?;
            agents.push(AgentWork {
                entity: ent,
                old_pos: xf.translation,
                pos: xf.translation,
                old_agent: ag.clone(),
                agent: ag.clone(),
                pref_vel: Vec3::ZERO,
                steered_vel: ag.velocity,
                unperturbed_vel: false,
                nav_point: None,
            });
        }
    }
    agents.sort_unstable_by_key(|a| a.entity);

    // Pause preservation: validation already ran above; do not mutate state when `dt == 0.0`.
    if dt == 0.0 {
        return Ok(());
    }

    let mut repath_cursor = ctx.res::<NavTelemetry>()?.repath_cursor as usize;
    let mut events: Vec<NavEvent> = Vec::new();
    let mut repaths_used = 0u32;
    let mut paths_computed_delta = 0u64;
    let mesh_ver = mesh.version();
    let n_agents = agents.len();

    let candidates = Obstacles::new(&obs_footprints, agents.iter().map(|a| a.agent.radius));

    // 3a. Lifecycle transitions, arrival / arrival-hysteresis checks, and repath eligibility.
    #[derive(Clone, Copy)]
    struct RepathNeed {
        target: Vec3,
        horiz_dist_goal: f32,
        target_changed: bool,
        mesh_changed: bool,
        obs_changed: bool,
        priority: bool,
        periodic: bool,
    }
    let mut repath_needs: Vec<Option<RepathNeed>> = vec![None; n_agents];

    for (i, aw) in agents.iter_mut().enumerate() {
        let Some(target) = aw.agent.target else {
            aw.agent.cached_target = None;
            aw.agent.path.clear();
            aw.agent.waypoint_index = 0;
            aw.agent.velocity = Vec3::ZERO;
            aw.agent.repath_timer = 0.0;
            aw.agent.status = NavAgentStatus::Idle;
            aw.pref_vel = Vec3::ZERO;
            aw.steered_vel = Vec3::ZERO;
            continue;
        };

        // Tick down periodic repath timer deterministically.
        if aw.agent.repath_timer > 0.0 {
            aw.agent.repath_timer = dmath::max(0.0, aw.agent.repath_timer - dt);
        }

        let target_changed = aw.agent.cached_target != Some(target);
        let mesh_changed = aw.agent.cached_mesh_version != mesh_ver;
        let obs_changed = aw.agent.cached_obstacle_hash != blocking_obs_hash;

        // Check immediate arrival before running A*, with tight vertical tolerance.
        let horiz_dist_goal = dist_sq_xz(aw.pos, target).sqrt();
        let vert_dist_goal = (aw.pos.y - target.y).abs();
        let vert_tol = arrival_vert_tol(&cfg, &aw.agent);
        if horiz_dist_goal <= aw.agent.arrival_tolerance && vert_dist_goal <= vert_tol {
            let newly_arrived = aw.agent.status != NavAgentStatus::Arrived || target_changed;
            aw.agent.status = NavAgentStatus::Arrived;
            aw.agent.cached_target = Some(target);
            aw.agent.cached_mesh_version = mesh_ver;
            aw.agent.cached_obstacle_hash = blocking_obs_hash;
            aw.agent.path.clear();
            aw.agent.waypoint_index = 0;
            aw.agent.velocity = Vec3::ZERO;
            aw.pref_vel = Vec3::ZERO;
            aw.steered_vel = Vec3::ZERO;
            if newly_arrived {
                events.push(NavEvent {
                    agent: aw.entity,
                    kind: NavEventKind::Arrived,
                    target,
                    path_len: 0,
                    remaining_distance: horiz_dist_goal,
                });
            }
            continue;
        }

        // Arrival hysteresis: once `Arrived`, ignore tiny peer/surface nudges within 1.25x tolerance
        // so settled agents do not oscillate between `Arrived` and `Moving`.
        if aw.agent.status == NavAgentStatus::Arrived
            && !target_changed
            && horiz_dist_goal <= aw.agent.arrival_tolerance * 1.25
            && vert_dist_goal <= vert_tol * 1.25
        {
            aw.agent.cached_mesh_version = mesh_ver;
            aw.agent.cached_obstacle_hash = blocking_obs_hash;
            aw.agent.velocity = Vec3::ZERO;
            aw.pref_vel = Vec3::ZERO;
            aw.steered_vel = Vec3::ZERO;
            continue;
        }

        let priority = target_changed
            || mesh_changed
            || obs_changed
            || matches!(
                aw.agent.status,
                NavAgentStatus::Idle | NavAgentStatus::Arrived
            )
            || (aw.agent.path.is_empty() && aw.agent.status == NavAgentStatus::Moving);
        let periodic = aw.agent.repath_interval > 0.0
            && aw.agent.repath_timer <= 0.0
            && matches!(
                aw.agent.status,
                NavAgentStatus::Moving | NavAgentStatus::Blocked | NavAgentStatus::Unreachable
            );

        if priority || periodic {
            repath_needs[i] = Some(RepathNeed {
                target,
                horiz_dist_goal,
                target_changed,
                mesh_changed,
                obs_changed,
                priority,
                periodic,
            });
        }
    }

    // 3b. Fair round-robin budgeted A* replanning (priority first, then periodic),
    //     emitting transition events in canonical `Entity` order.
    if n_agents > 0 {
        let mut repath_events: Vec<Option<NavEvent>> = vec![None; n_agents];
        let start_idx = repath_cursor % n_agents;
        let mut last_repathed: Option<usize> = None;

        for want_priority in [true, false] {
            for offset in 0..n_agents {
                if repaths_used >= cfg.max_repaths_per_tick {
                    break;
                }
                let idx = (start_idx + offset) % n_agents;
                let Some(need) = repath_needs[idx] else {
                    continue;
                };
                if want_priority {
                    if !need.priority {
                        continue;
                    }
                } else if need.priority || !need.periodic {
                    continue;
                }

                repaths_used += 1;
                paths_computed_delta += 1;
                last_repathed = Some(idx);

                let aw = &mut agents[idx];
                let pq = PathQuery {
                    area_mask: aw.agent.mask,
                    max_vertical_snap: cfg.max_vertical_snap,
                    max_expansions: cfg.max_astar_expansions,
                    agent_radius: aw.agent.radius,
                    obstacles: &obs_footprints,
                };
                let mut res = find_path(&mesh, aw.pos, need.target, &pq)?;
                if res.waypoints.len() > MAX_AGENT_PATH_LEN {
                    res.waypoints.truncate(MAX_AGENT_PATH_LEN);
                    if res.status == PathStatus::Complete {
                        res.status = PathStatus::Partial;
                    }
                }

                let prev_status = aw.agent.status;
                aw.agent.cached_target = Some(need.target);
                aw.agent.cached_mesh_version = mesh_ver;
                aw.agent.cached_obstacle_hash = blocking_obs_hash;
                aw.agent.repath_timer = aw.agent.repath_interval;
                let state_invalidated =
                    need.target_changed || need.mesh_changed || need.obs_changed;

                match res.status {
                    PathStatus::Complete => {
                        // Detect if the snapped navmesh endpoint is already reached (off-mesh target)
                        // or is occluded by an obstacle while the agent is already at its rim.
                        let vert_tol = arrival_vert_tol(&cfg, &aw.agent);
                        // `find_path` (planar same-polygon fast paths and `funnel_string_pull_with_portals`)
                        // collapses `goal_pt.pos` when within `1e-4 m` (`1e-8` squared) of the preceding
                        // waypoint (`start_pt.pos` or an emitted corner). Recover `goal_pt.pos` when
                        // stepping onto it satisfies `Arrived` so slightly off-mesh targets inside
                        // `arrival_tolerance` do not prematurely classify as `Blocked`.
                        if res.waypoints.len() < MAX_AGENT_PATH_LEN
                            && let Some(&last_wp) = res.waypoints.last()
                            && !endpoint_reaches_target(
                                last_wp,
                                need.target,
                                aw.agent.arrival_tolerance,
                                vert_tol,
                            )
                            && {
                                let coord_scale = dmath::max(
                                    dmath::max(
                                        dmath::max(last_wp.x.abs(), last_wp.y.abs()),
                                        last_wp.z.abs(),
                                    ),
                                    dmath::max(
                                        dmath::max(need.target.x.abs(), need.target.y.abs()),
                                        need.target.z.abs(),
                                    ),
                                );
                                let slack = dmath::max(1e-3, coord_scale * 2.0 * f32::EPSILON);
                                dist_sq_xz(last_wp, need.target).sqrt()
                                    <= aw.agent.arrival_tolerance + slack
                                    && (last_wp.y - need.target.y).abs() <= vert_tol + slack
                            }
                            && let Some(goal_np) = nearest_point(
                                &mesh,
                                need.target,
                                cfg.max_vertical_snap,
                                aw.agent.mask,
                            )?
                            && goal_np.pos != last_wp
                            && vec3_len_sq(goal_np.pos - last_wp) <= 1e-8
                            && endpoint_reaches_target(
                                goal_np.pos,
                                need.target,
                                aw.agent.arrival_tolerance,
                                vert_tol,
                            )
                        {
                            res.waypoints.push(goal_np.pos);
                        }
                        let vertical_locked = cfg.integrate_transforms && !cfg.snap_to_surface;
                        let at_snapped_end = res.waypoints.last().is_some_and(|&last_wp| {
                            let (_, reach_tol, steer_eps) = frontier_tols(
                                last_wp,
                                need.target,
                                aw.agent.arrival_tolerance,
                                vert_tol,
                            );
                            let dist_last = dist_sq_xz(aw.pos, last_wp).sqrt();
                            let at_end = dist_last <= reach_tol
                                && ((aw.pos.y - last_wp.y).abs() <= vert_tol
                                    || (vertical_locked && dist_last <= steer_eps));
                            let occluded_rim = occluded_by_same_obstacle(
                                &obs_footprints,
                                last_wp,
                                aw.pos,
                                aw.agent.radius,
                            );
                            at_end || occluded_rim
                        });

                        let keep_stalled_blocked = prev_status == NavAgentStatus::Blocked
                            && !state_invalidated
                            && res.waypoints.last().is_some_and(|&last_wp| {
                                aw.agent.path.last() == Some(&last_wp)
                                    && cfg.integrate_transforms
                                    && cfg.snap_to_surface
                                    && endpoint_reaches_target(
                                        last_wp,
                                        need.target,
                                        aw.agent.arrival_tolerance,
                                        vert_tol,
                                    )
                                    && dist_sq_xz(aw.pos, last_wp).sqrt() <= 2e-4
                                    && (aw.pos.y - last_wp.y).abs() <= vert_tol
                            });

                        let wp_idx = if res.waypoints.len() > 1 { 1 } else { 0 };
                        let plen = res.waypoints.len() as u32;
                        aw.agent.path = res.waypoints;
                        aw.agent.waypoint_index = wp_idx;

                        if at_snapped_end || keep_stalled_blocked {
                            aw.agent.status = NavAgentStatus::Blocked;
                            aw.agent.velocity = Vec3::ZERO;
                            // Preserve `aw.steered_vel` on `keep_stalled_blocked && !at_snapped_end`
                            // so low-accel recovery (`repath_interval <= dt`) can ramp past `1e-5 m/tick`.
                            if at_snapped_end {
                                aw.steered_vel = Vec3::ZERO;
                            }
                            if prev_status != NavAgentStatus::Blocked || state_invalidated {
                                repath_events[idx] = Some(NavEvent {
                                    agent: aw.entity,
                                    kind: NavEventKind::Blocked,
                                    target: need.target,
                                    path_len: plen,
                                    remaining_distance: need.horiz_dist_goal,
                                });
                            }
                        } else {
                            aw.agent.status = NavAgentStatus::Moving;
                            repath_events[idx] = Some(NavEvent {
                                agent: aw.entity,
                                kind: if need.target_changed
                                    || prev_status != NavAgentStatus::Moving
                                {
                                    NavEventKind::PathComputed
                                } else {
                                    NavEventKind::Repathed
                                },
                                target: need.target,
                                path_len: plen,
                                remaining_distance: need.horiz_dist_goal,
                            });
                        }
                    }
                    PathStatus::Partial => {
                        let wp_idx = if res.waypoints.len() > 1 { 1 } else { 0 };
                        let plen = res.waypoints.len() as u32;
                        aw.agent.path = res.waypoints;
                        aw.agent.waypoint_index = wp_idx;
                        aw.agent.status = NavAgentStatus::Blocked;
                        if prev_status != NavAgentStatus::Blocked || state_invalidated {
                            repath_events[idx] = Some(NavEvent {
                                agent: aw.entity,
                                kind: NavEventKind::Blocked,
                                target: need.target,
                                path_len: plen,
                                remaining_distance: need.horiz_dist_goal,
                            });
                        }
                    }
                    PathStatus::Unreachable => {
                        aw.agent.path.clear();
                        aw.agent.waypoint_index = 0;
                        aw.agent.velocity = Vec3::ZERO;
                        aw.steered_vel = Vec3::ZERO;
                        aw.agent.status = NavAgentStatus::Unreachable;
                        if prev_status != NavAgentStatus::Unreachable || state_invalidated {
                            repath_events[idx] = Some(NavEvent {
                                agent: aw.entity,
                                kind: NavEventKind::Unreachable,
                                target: need.target,
                                path_len: 0,
                                remaining_distance: need.horiz_dist_goal,
                            });
                        }
                    }
                }
            }
        }

        if let Some(last) = last_repathed {
            repath_cursor = (last + 1) % n_agents;
        }
        for ev in repath_events.into_iter().flatten() {
            events.push(ev);
        }
    }

    // 3c. Advance intermediate waypoints cleanly and compute desired velocity `pref_vel`.
    for aw in &mut agents {
        if matches!(
            aw.agent.status,
            NavAgentStatus::Moving | NavAgentStatus::Blocked
        ) && !aw.agent.path.is_empty()
        {
            let pass_dist = dmath::max(aw.agent.radius * 0.65, 0.15);
            let pass_dist_sq = pass_dist * pass_dist;
            while (aw.agent.waypoint_index as usize) + 1 < aw.agent.path.len() {
                let wp = aw.agent.path[aw.agent.waypoint_index as usize];
                if dist_sq_xz(aw.pos, wp) <= pass_dist_sq
                    && (aw.pos.y - wp.y).abs() <= cfg.max_vertical_snap
                {
                    aw.agent.waypoint_index += 1;
                } else {
                    break;
                }
            }

            let active_idx = (aw.agent.waypoint_index as usize).min(aw.agent.path.len() - 1);
            let wp = aw.agent.path[active_idx];
            let to_wp = Vec3::new(wp.x - aw.pos.x, 0.0, wp.z - aw.pos.z);
            let dist_wp = (to_wp.x * to_wp.x + to_wp.z * to_wp.z).sqrt();
            let is_last = active_idx + 1 >= aw.agent.path.len();

            // If a `Blocked` agent is already resting at its snapped frontier endpoint OR
            // pinned at an obstacle rim occluding its final waypoint, hold still cleanly.
            let vert_tol = arrival_vert_tol(&cfg, &aw.agent);
            let (_, hold_tol, steer_eps) = if is_last && let Some(target) = aw.agent.target {
                frontier_tols(wp, target, aw.agent.arrival_tolerance, vert_tol)
            } else {
                (false, aw.agent.arrival_tolerance, STEER_EPS)
            };
            let at_occluded_rim = aw.agent.status == NavAgentStatus::Blocked
                && is_last
                && occluded_by_same_obstacle(&obs_footprints, wp, aw.pos, aw.agent.radius);
            if (aw.agent.status == NavAgentStatus::Blocked
                && is_last
                && dist_wp <= hold_tol
                && (aw.pos.y - wp.y).abs() <= vert_tol)
                || at_occluded_rim
            {
                aw.pref_vel = Vec3::ZERO;
            } else if dist_wp > steer_eps && aw.agent.max_speed > 0.0 {
                let dir = Vec3::new(to_wp.x / dist_wp, 0.0, to_wp.z / dist_wp);
                let mut desired_speed = aw.agent.max_speed;
                if is_last {
                    // Smooth kinematic braking on final approach without stalling asymptotically,
                    // keeping target displacement in `[1, 2) ULP` of `coord_scale` at large
                    // coordinates whenever `max_speed` exceeds the directional
                    // `> 0.5 / max(|dir.x|, |dir.z|) ULP/tick` rounding threshold.
                    let brake = (2.0 * aw.agent.max_accel * dist_wp).sqrt();
                    let one_tick = dist_wp / dt;
                    let coord_scale = dmath::max(
                        dmath::max(aw.pos.x.abs(), aw.pos.z.abs()),
                        dmath::max(wp.x.abs(), wp.z.abs()),
                    );
                    let ulp_step = coord_scale * f32::EPSILON;
                    let min_progress_speed = if ulp_step > 0.0 {
                        dmath::min(one_tick, ulp_step / dt)
                    } else {
                        0.0
                    };
                    desired_speed = dmath::min(
                        desired_speed,
                        dmath::min(dmath::max(brake, min_progress_speed), one_tick),
                    );
                }
                aw.pref_vel = Vec3::new(dir.x * desired_speed, 0.0, dir.z * desired_speed);
            } else {
                aw.pref_vel = Vec3::ZERO;
            }
        } else {
            aw.pref_vel = Vec3::ZERO;
        }
    }

    // 4. Deterministic reciprocal predictive local avoidance (peers + dynamic obstacles).
    let mut vel_work: Vec<Vec3> = agents.iter().map(|a| a.pref_vel).collect();
    let avoidance_passes = cfg.avoidance_iterations.max(1);
    let neighbor_dist_sq = cfg.neighbor_dist * cfg.neighbor_dist;

    if cfg.avoidance_iterations > 0 {
        let mut next_vel = vel_work.clone();
        for _ in 0..avoidance_passes {
            for i in 0..n_agents {
                let ai = &agents[i];
                if !matches!(
                    ai.agent.status,
                    NavAgentStatus::Moving | NavAgentStatus::Blocked
                ) || (ai.agent.status == NavAgentStatus::Blocked && ai.pref_vel == Vec3::ZERO)
                    || ai.agent.max_speed <= 0.0
                    || ai.agent.avoidance_weight <= 0.0
                {
                    next_vel[i] = ai.pref_vel;
                    continue;
                }

                let mut steer = Vec3::ZERO;
                let cur_v = vel_work[i];
                let horizon = ai.agent.avoidance_horizon;
                let weight = ai.agent.avoidance_weight;

                // 4a. Reciprocal peer avoidance (predictive CPA + right-hand tie-breaking).
                for j in 0..n_agents {
                    if i == j {
                        continue;
                    }
                    let aj = &agents[j];
                    if (ai.pos.y - aj.pos.y).abs() > 1.5 {
                        continue;
                    }
                    let rel_p = Vec3::new(aj.pos.x - ai.pos.x, 0.0, aj.pos.z - ai.pos.z);
                    let d2 = rel_p.x * rel_p.x + rel_p.z * rel_p.z;
                    if d2 > neighbor_dist_sq {
                        continue;
                    }
                    let dist = d2.sqrt();
                    let min_sep = ai.agent.radius + aj.agent.radius;

                    // Direct overlap push-out.
                    if dist < min_sep + 0.05 {
                        let away = if dist > 1e-5 {
                            Vec3::new(-rel_p.x / dist, 0.0, -rel_p.z / dist)
                        } else if ai.entity < aj.entity {
                            Vec3::X
                        } else {
                            Vec3::NEG_X
                        };
                        let pen = (min_sep + 0.05) - dist;
                        steer += away * (pen / dmath::max(dt, 0.05) * weight * 1.5);
                    }

                    // Predictive time-to-closest-approach avoidance.
                    let rel_v = Vec3::new(cur_v.x - vel_work[j].x, 0.0, cur_v.z - vel_work[j].z);
                    let rv2 = rel_v.x * rel_v.x + rel_v.z * rel_v.z;
                    if rv2 > 1e-6 {
                        let closing = rel_p.x * rel_v.x + rel_p.z * rel_v.z;
                        if closing > 0.0 {
                            let tau = dmath::clamp(closing / rv2, 0.0, horizon);
                            let fut =
                                Vec3::new(rel_p.x - rel_v.x * tau, 0.0, rel_p.z - rel_v.z * tau);
                            let fut_d = (fut.x * fut.x + fut.z * fut.z).sqrt();
                            let safe_sep = min_sep + 0.15;
                            if fut_d < safe_sep {
                                // Determine lateral evasion direction, breaking exact head-on
                                // symmetry consistently to the right (`dir × +Y = (-dz, 0, dx)`).
                                let forward_dir = try_normalize_xz(rel_p).unwrap_or(Vec3::X);
                                let right_dir = Vec3::new(-forward_dir.z, 0.0, forward_dir.x);
                                let avoid_dir = if fut_d > 0.05 {
                                    // Combine future separation normal with right-hand preference.
                                    let sep_n = Vec3::new(-fut.x / fut_d, 0.0, -fut.z / fut_d);
                                    try_normalize_xz(sep_n + right_dir * 0.35).unwrap_or(right_dir)
                                } else {
                                    right_dir
                                };
                                let urgency = (safe_sep - fut_d) / (tau + 0.25);
                                let share = if matches!(
                                    aj.agent.status,
                                    NavAgentStatus::Moving | NavAgentStatus::Blocked
                                ) {
                                    0.65
                                } else {
                                    1.0
                                };
                                steer += avoid_dir * (urgency * weight * share);
                            }
                        }
                    }
                }

                // 4b. Dynamic obstacle avoidance (direct clearance + lookahead deflection).
                let lookahead = dmath::min(horizon * 0.4, 0.6);
                let pred_pos = ai.pos + cur_v * lookahead;
                candidates.visit(ai.pos, Some(pred_pos), ai.agent.radius, |obs| {
                    let broad_r = obs.bound_radius_xz + ai.agent.radius + 1.5;
                    if dist_sq_xz(ai.pos, obs.center) > broad_r * broad_r
                        && dist_sq_xz(pred_pos, obs.center) > broad_r * broad_r
                    {
                        return Ok(None);
                    }
                    if let Some((n, pen)) = obs.push_out_xz(ai.pos, ai.agent.radius + 0.08) {
                        steer += n * (pen / dmath::max(dt, 0.05) * weight * 2.0);
                    } else if let Some((n, pen)) = obs.push_out_xz(pred_pos, ai.agent.radius + 0.12)
                    {
                        // Tangential deflection around obstacle in the direction of preferred motion.
                        let t1 = Vec3::new(-n.z, 0.0, n.x);
                        let t_dir = if t1.x * ai.pref_vel.x + t1.z * ai.pref_vel.z >= 0.0 {
                            t1
                        } else {
                            -t1
                        };
                        let deflect = try_normalize_xz(n + t_dir * 0.85).unwrap_or(n);
                        steer += deflect * ((pen / dmath::max(lookahead, 0.1)) * weight * 1.5);
                    }
                    Ok(None)
                })?;

                next_vel[i] = clamp_xz_length(ai.pref_vel + steer, ai.agent.max_speed);
            }
            vel_work.copy_from_slice(&next_vel);
        }
    }

    // 5. Acceleration-clamped velocity update and optional surface-clamped transform integration.
    for (i, aw) in agents.iter_mut().enumerate() {
        let target_v = if matches!(
            aw.agent.status,
            NavAgentStatus::Moving | NavAgentStatus::Blocked
        ) {
            vel_work[i]
        } else {
            Vec3::ZERO
        };

        let delta_v = Vec3::new(
            target_v.x - aw.steered_vel.x,
            0.0,
            target_v.z - aw.steered_vel.z,
        );
        let max_dv = aw.agent.max_accel * dt;
        let clamped_dv = clamp_xz_length(delta_v, max_dv);
        let mut next_v = clamp_xz_length(
            Vec3::new(
                aw.steered_vel.x + clamped_dv.x,
                0.0,
                aw.steered_vel.z + clamped_dv.z,
            ),
            aw.agent.max_speed,
        );
        let clamped_pref_v = clamp_xz_length(aw.pref_vel, aw.agent.max_speed);
        aw.unperturbed_vel = aw.pref_vel != Vec3::ZERO
            && (target_v == aw.pref_vel || target_v == clamped_pref_v)
            && clamped_dv == delta_v;
        // On a `<= 200 µm` (`dist_last <= 2e-4 m`) reachable final micro-step with unperturbed
        // velocity, compute `next_v` directly from `clamped_pref_v` so `steered_vel + (pref_vel - steered_vel)`
        // cancellation cannot zero out or shrink `next_v` below `move_along_surface`'s `1e-5 m`
        // threshold or skip `exact_micro_snap`.
        let mut micro_target: Option<(Vec3, Vec3, f32, f32)> = None;
        if matches!(
            aw.agent.status,
            NavAgentStatus::Moving | NavAgentStatus::Blocked
        ) && aw.unperturbed_vel
            && (aw.agent.waypoint_index as usize) + 1 >= aw.agent.path.len()
            && let (Some(target), Some(&last_wp)) = (aw.agent.target, aw.agent.path.last())
        {
            let v_tol = arrival_vert_tol(&cfg, &aw.agent);
            if endpoint_reaches_target(last_wp, target, aw.agent.arrival_tolerance, v_tol) {
                let dist_last = dist_sq_xz(aw.pos, last_wp).sqrt();
                if dist_last <= 2e-4 {
                    next_v = clamped_pref_v;
                    micro_target = Some((last_wp, target, v_tol, dist_last));
                }
            }
        }
        aw.steered_vel = next_v;
        aw.agent.velocity = next_v;

        if cfg.integrate_transforms {
            let mut proposed = clamp_nav_pos(Vec3::new(
                aw.pos.x + next_v.x * dt,
                aw.pos.y,
                aw.pos.z + next_v.z * dt,
            ));
            // When closing a `<= 200 µm` (`dist_last <= 2e-4 m`) final 1-tick micro-step onto a
            // reachable goal endpoint with unperturbed velocity, land directly on `last_wp.xz` so
            // 1-ULP `dir * speed * dt` overshoot past a polygon boundary edge cannot trigger
            // `move_along_surface`'s `1e-4 m` inward wall pullback, and bypass `move_along_surface`'s
            // `1e-5 m` (`1e-10` squared) break threshold when `last_wp` lies on the agent's current
            // walkable polygon.
            let mut exact_micro_snap: Option<(Vec3, Vec3, f32)> = None;
            if let Some((last_wp, target, v_tol, dist_last)) = micro_target {
                let step_len = (next_v.x * next_v.x + next_v.z * next_v.z).sqrt() * dt;
                if dist_last <= step_len * (1.0 + 1e-4) + 1e-7 {
                    proposed = clamp_nav_pos(Vec3::new(last_wp.x, aw.pos.y, last_wp.z));
                    exact_micro_snap = Some((last_wp, target, v_tol));
                }
            }
            let (moved_pos, moved_np) = if cfg.snap_to_surface && !mesh.is_empty() {
                if let Some(start_np) =
                    nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?
                {
                    if let Some((last_wp, target, v_tol)) = exact_micro_snap {
                        let (clamped, _) = mesh.closest_point_on_poly(start_np.poly, last_wp);
                        let y_scale = dmath::max(clamped.y.abs(), last_wp.y.abs());
                        let surface_y_eps = dmath::max(1e-4, y_scale * 4.0 * f32::EPSILON);
                        let same_poly_snap = (clamped.y - last_wp.y).abs() <= surface_y_eps
                            && endpoint_reaches_target(
                                clamped,
                                target,
                                aw.agent.arrival_tolerance,
                                v_tol,
                            )
                            && (dist_sq_xz(clamped, last_wp)
                                <= REACHABLE_STEER_EPS * REACHABLE_STEER_EPS
                                || nearest_point(
                                    &mesh,
                                    target,
                                    cfg.max_vertical_snap,
                                    aw.agent.mask,
                                )?
                                .is_some_and(|goal_np| {
                                    goal_np.poly == start_np.poly && goal_np.pos == last_wp
                                }));
                        if same_poly_snap {
                            let np = NavPoint {
                                pos: clamped,
                                poly: start_np.poly,
                                dist_sq: 0.0,
                            };
                            (np.pos, Some(np))
                        } else {
                            let np = move_along_surface(&mesh, start_np, proposed, aw.agent.mask)?;
                            (np.pos, Some(np))
                        }
                    } else {
                        let np = move_along_surface(&mesh, start_np, proposed, aw.agent.mask)?;
                        (np.pos, Some(np))
                    }
                } else {
                    (proposed, None)
                }
            } else {
                (proposed, None)
            };

            // Enforce dynamic-obstacle clearance strictly along the connected surface
            // (never raw `nearest_point` across chasms or static walls).
            let (final_pos, final_np) = push_out_obstacles_on_surface(
                &mesh,
                moved_np,
                moved_pos,
                aw.agent.radius,
                aw.agent.mask,
                &candidates,
                cfg.snap_to_surface,
            )?;
            aw.pos = final_pos;
            aw.nav_point = final_np;
        }
    }

    // 6. Deterministic multi-pass post-integration peer separation when integrating transforms,
    //    routing both peer push-out and obstacle clearance through `move_along_surface`.
    if cfg.integrate_transforms && cfg.avoidance_iterations > 0 && agents.len() > 1 {
        let sep_passes = cfg.avoidance_iterations.min(3);
        let mut corr = vec![Vec3::ZERO; agents.len()];
        for _ in 0..sep_passes {
            corr.fill(Vec3::ZERO);
            let mut any_overlap = false;
            for i in 0..agents.len() {
                for j in (i + 1)..agents.len() {
                    if (agents[i].pos.y - agents[j].pos.y).abs() > 1.5 {
                        continue;
                    }
                    let d = Vec3::new(
                        agents[j].pos.x - agents[i].pos.x,
                        0.0,
                        agents[j].pos.z - agents[i].pos.z,
                    );
                    let dist = (d.x * d.x + d.z * d.z).sqrt();
                    let min_sep = agents[i].agent.radius + agents[j].agent.radius;
                    if dist < min_sep {
                        any_overlap = true;
                        let n = if dist > 1e-5 {
                            Vec3::new(d.x / dist, 0.0, d.z / dist)
                        } else {
                            Vec3::X
                        };
                        let push = (min_sep - dist) * 0.5;
                        corr[i] -= n * push;
                        corr[j] += n * push;
                    }
                }
            }
            if !any_overlap {
                break;
            }
            for (i, aw) in agents.iter_mut().enumerate() {
                if corr[i].x == 0.0 && corr[i].z == 0.0 {
                    continue;
                }
                let target_p = clamp_nav_pos(aw.pos + corr[i]);
                let (next_p, next_np) = if cfg.snap_to_surface && !mesh.is_empty() {
                    let start_np = match aw.nav_point {
                        Some(np) => Some(np),
                        None => nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?,
                    };
                    if let Some(np) = start_np {
                        let moved_np = move_along_surface(&mesh, np, target_p, aw.agent.mask)?;
                        (moved_np.pos, Some(moved_np))
                    } else {
                        (target_p, None)
                    }
                } else {
                    (target_p, None)
                };
                let (final_p, final_np) = push_out_obstacles_on_surface(
                    &mesh,
                    next_np,
                    next_p,
                    aw.agent.radius,
                    aw.agent.mask,
                    &candidates,
                    cfg.snap_to_surface,
                )?;
                aw.pos = final_p;
                aw.nav_point = final_np;
            }
        }
    }

    // 7. Re-check arrival and terminal blocked states (off-mesh / obstacle-occluded targets)
    //    after integration, and compute true post-step overlap & telemetry counters.
    let mut moving_count = 0u32;
    let mut arrived_count = 0u32;
    let mut unreachable_count = 0u32;

    for aw in &mut agents {
        if let Some(target) = aw.agent.target
            && matches!(
                aw.agent.status,
                NavAgentStatus::Moving | NavAgentStatus::Blocked
            )
        {
            let h_dist = dist_sq_xz(aw.pos, target).sqrt();
            let v_dist = (aw.pos.y - target.y).abs();
            let v_tol = arrival_vert_tol(&cfg, &aw.agent);
            if h_dist <= aw.agent.arrival_tolerance && v_dist <= v_tol {
                aw.agent.status = NavAgentStatus::Arrived;
                aw.agent.path.clear();
                aw.agent.waypoint_index = 0;
                aw.agent.velocity = Vec3::ZERO;
                events.push(NavEvent {
                    agent: aw.entity,
                    kind: NavEventKind::Arrived,
                    target,
                    path_len: 0,
                    remaining_distance: h_dist,
                });
            } else if let Some(&last_wp) = aw.agent.path.last() {
                let on_last_wp = (aw.agent.waypoint_index as usize) + 1 >= aw.agent.path.len();
                let (reaches_target, reach_tol, steer_eps) =
                    frontier_tols(last_wp, target, aw.agent.arrival_tolerance, v_tol);
                let dist_last = dist_sq_xz(aw.pos, last_wp).sqrt();
                let old_dist_last = dist_sq_xz(aw.old_pos, last_wp).sqrt();
                let step_len = (aw.agent.velocity.x * aw.agent.velocity.x
                    + aw.agent.velocity.z * aw.agent.velocity.z)
                    .sqrt()
                    * dt;
                let vertical_locked = cfg.integrate_transforms && !cfg.snap_to_surface;
                let reached_snapped_boundary = on_last_wp
                    && dist_last <= reach_tol
                    && ((aw.pos.y - last_wp.y).abs() <= v_tol
                        || (vertical_locked && dist_last <= steer_eps));
                // Detect a stalled final micro-step when `on_last_wp && reaches_target &&
                // cfg.integrate_transforms && cfg.snap_to_surface && dist_last <= 2e-4 &&
                // (pos.y - last_wp.y).abs() <= v_tol && max_speed > 0 && unperturbed_vel &&
                // velocity != Vec3::ZERO && dist_last >= old_dist_last - step_len * 0.25`,
                // including final cross-seam micro-steps or per-tick `step_len <= 1e-5 m` dropped
                // by `move_along_surface`'s `rem_sq <= 1e-10` early-out in `query.rs`. When
                // `desired_speed = min(max_speed, max(brake, min_progress_speed), one_tick) > max_accel * dt`
                // on a permanently stalled agent, an already-`Blocked` agent exhibits a recurring
                // `ceil(desired_speed / (max_accel * dt)) - 1`-tick accel-clamped velocity sawtooth
                // followed by 1 zeroed tick while keeping `status == Blocked` and event counts
                // clean (preserving `blocks_path = false` obstacle recovery without a schema change).
                let stalled_at_boundary_wall = on_last_wp
                    && reaches_target
                    && cfg.integrate_transforms
                    && cfg.snap_to_surface
                    && dist_last <= 2e-4
                    && (aw.pos.y - last_wp.y).abs() <= v_tol
                    && aw.agent.max_speed > 0.0
                    && aw.unperturbed_vel
                    && aw.agent.velocity != Vec3::ZERO
                    && dist_last >= old_dist_last - step_len * 0.25;
                let occluded_at_rim = on_last_wp
                    && occluded_by_same_obstacle(&obs_footprints, last_wp, aw.pos, aw.agent.radius)
                    && dist_sq_xz(aw.pos, last_wp) >= dist_sq_xz(aw.old_pos, last_wp) - 1e-4;
                if aw.agent.status == NavAgentStatus::Moving
                    && (reached_snapped_boundary || stalled_at_boundary_wall || occluded_at_rim)
                {
                    let plen = aw.agent.path.len() as u32;
                    aw.agent.status = NavAgentStatus::Blocked;
                    aw.agent.velocity = Vec3::ZERO;
                    events.push(NavEvent {
                        agent: aw.entity,
                        kind: NavEventKind::Blocked,
                        target,
                        path_len: plen,
                        remaining_distance: h_dist,
                    });
                } else if aw.agent.status == NavAgentStatus::Blocked
                    && (reached_snapped_boundary || stalled_at_boundary_wall || occluded_at_rim)
                {
                    aw.agent.velocity = Vec3::ZERO;
                }
            }
        }
        match aw.agent.status {
            NavAgentStatus::Moving => moving_count += 1,
            NavAgentStatus::Arrived => arrived_count += 1,
            NavAgentStatus::Unreachable => unreachable_count += 1,
            NavAgentStatus::Idle | NavAgentStatus::Blocked => {}
        }
    }

    // Measure true post-step horizontal overlap across all peer pairs and active obstacles.
    let mut max_overlap = 0.0_f32;
    for i in 0..agents.len() {
        for j in (i + 1)..agents.len() {
            if (agents[i].pos.y - agents[j].pos.y).abs() > 1.5 {
                continue;
            }
            let d = dist_sq_xz(agents[i].pos, agents[j].pos).sqrt();
            let sep = agents[i].agent.radius + agents[j].agent.radius;
            if d < sep {
                max_overlap = dmath::max(max_overlap, sep - d);
            }
        }
        candidates.visit(agents[i].pos, None, agents[i].agent.radius, |obs| {
            if let Some((_, pen)) = obs.push_out_xz(agents[i].pos, agents[i].agent.radius) {
                max_overlap = dmath::max(max_overlap, pen);
            }
            Ok(None)
        })?;
    }

    // Verify all computed outputs stayed finite and strictly within validation ranges before committing.
    for aw in &agents {
        if !vec3_in_range(aw.pos, -MAX_NAV_COORD, MAX_NAV_COORD)
            || !vec3_in_range(aw.agent.velocity, -200.0, 200.0)
        {
            return Err(nav_err(format!(
                "entity {}:{} produced out-of-range navigation pose={:?} / velocity={:?}",
                aw.entity.index, aw.entity.generation, aw.pos, aw.agent.velocity
            )));
        }
    }

    drop(mesh);

    // 8. Write back only modified `Transform` and `NavAgent` rows (avoiding spurious change stamps).
    {
        let mut xf_col = ctx.write::<Transform>()?;
        for aw in &agents {
            if aw.pos != aw.old_pos
                && let Some(mut xf) = xf_col.get_mut(aw.entity)
            {
                xf.translation = aw.pos;
            }
        }
    }
    {
        let mut ag_col = ctx.write::<NavAgent>()?;
        for aw in &agents {
            if aw.agent != aw.old_agent
                && let Some(mut dst) = ag_col.get_mut(aw.entity)
            {
                *dst = aw.agent.clone();
            }
        }
    }

    // 9. Update `NavTelemetry` and emit events in canonical order.
    {
        let mut tel = ctx.res_mut::<NavTelemetry>()?;
        let latest_overlap = if max_overlap.is_finite() {
            max_overlap
        } else {
            0.0
        };
        tel.steps = tel.steps.saturating_add(1);
        tel.active_agents = agents.len() as u32;
        tel.moving_agents = moving_count;
        tel.arrived_agents = arrived_count;
        tel.unreachable_agents = unreachable_count;
        tel.paths_computed = tel.paths_computed.saturating_add(paths_computed_delta);
        tel.active_obstacles = obs_footprints.len() as u32;
        tel.max_agent_overlap = latest_overlap;
        tel.peak_agent_overlap = dmath::max(tel.peak_agent_overlap, latest_overlap);
        tel.repath_cursor = repath_cursor as u32;
    }

    for ev in events {
        ctx.send(ev)?;
    }

    Ok(())
}

/// Computes a canonical FNV-1a hash of all active path-blocking obstacles so any
/// obstacle spawn, despawn, toggle, or movement triggers deterministic replanning.
fn hash_blocking_obstacles(obstacles: &[(Entity, ObstacleFootprint)]) -> u64 {
    let mut h = Fnv1a64::new();
    let mut count = 0u64;
    for (ent, obs) in obstacles {
        if !obs.blocks_path {
            continue;
        }
        count += 1;
        h.write_u32(ent.index);
        h.write_u32(ent.generation);
        h.write_u8(obs.kind as u8);
        h.write_f32(obs.center.x);
        h.write_f32(obs.center.y);
        h.write_f32(obs.center.z);
        h.write_f32(obs.half_extents.x);
        h.write_f32(obs.half_extents.y);
        h.write_f32(obs.half_extents.z);
        h.write_f32(obs.axis_x.x);
        h.write_f32(obs.axis_x.z);
    }
    h.write_u64(count);
    h.finish()
}
