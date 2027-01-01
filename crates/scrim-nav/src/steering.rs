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
    move_along_surface, nearest_point, raycast_nav, raycast_nav_checked,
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

/// Returns `(start_speed, brake_speed_cap)` for a [`NavAgentStatus::Stopping`] agent on a tick
/// of length `dt`: `start_speed = min(||steered_vel.xz||, max_speed)` (used for kinematic
/// braking lookahead) and `brake_speed_cap = min(max(0.0, cur_speed - max_accel * dt), max_speed)`
/// (matching Step 5's tick-1 speed ceiling even when `cur_speed > max_speed`).
#[inline]
fn stopping_brake_cap(aw: &AgentWork, dt: f32) -> (f32, f32) {
    let cur_speed =
        (aw.steered_vel.x * aw.steered_vel.x + aw.steered_vel.z * aw.steered_vel.z).sqrt();
    let start_speed = dmath::min(cur_speed, aw.agent.max_speed);
    let cap = dmath::min(
        dmath::max(0.0, cur_speed - aw.agent.max_accel * dt),
        aw.agent.max_speed,
    );
    (start_speed, cap)
}

/// Projects `steer` onto the rear half-disk `{ w : w · u <= 0, ||w|| <= brake_speed_cap }`
/// relative to `u = normalize_xz(steered_vel)` in `f64`, eliminating single-precision
/// Gram–Schmidt forward leaks under large obstacle push-out vectors, treating subnormal
/// (`< f32::MIN_POSITIVE`) magnitudes as zero, canonicalizing `-0.0` to `+0.0`, and enforcing
/// `(out as f64) · u <= 0.0` and `||out||_f64 <= brake_speed_cap` even after casting back to `f32`.
#[inline]
fn project_stopping_steer(steered_vel: Vec3, steer: Vec3, brake_speed_cap: f32) -> Vec3 {
    let min_normal = f32::MIN_POSITIVE as f64;
    let cap = brake_speed_cap as f64;
    let safe_cap = cap * (1.0 - f32::EPSILON as f64);
    if !cap.is_finite() || safe_cap < min_normal {
        return Vec3::ZERO;
    }
    let vx = steered_vel.x as f64;
    let vz = steered_vel.z as f64;
    let vm = if vx.abs() > vz.abs() {
        vx.abs()
    } else {
        vz.abs()
    };
    if !vm.is_finite() || vm <= 1e-12 {
        return Vec3::ZERO;
    }
    let svx = vx / vm;
    let svz = vz / vm;
    let vlen = (svx * svx + svz * svz).sqrt();
    if !vlen.is_finite() || vlen <= 0.0 {
        return Vec3::ZERO;
    }
    let ux = svx / vlen;
    let uz = svz / vlen;

    let sx = steer.x as f64;
    let sz = steer.z as f64;
    if !sx.is_finite() || !sz.is_finite() || (sx == 0.0 && sz == 0.0) {
        return Vec3::ZERO;
    }
    let sm = if sx.abs() > sz.abs() {
        sx.abs()
    } else {
        sz.abs()
    };

    let fwd = sx * ux + sz * uz;
    let (mut wx, mut wz) = if fwd > 0.0 {
        // Project directly onto `u_perp = (-uz, ux)` to avoid subtracting two large parallel
        // terms (`steer - (steer · u) * u`), then bias backward by `2 * f32::EPSILON * |lat|`
        // along `-u` so the final `f32` cast satisfies `w_f32 · u <= 0.0` for every angle.
        // Gate `|lat|` against `max(f32::MIN_POSITIVE, sm * 1e-14)` so exact collinear
        // `steer = k * vel` on non-axis-aligned velocities cannot leak `~1e-10` f64 rounding noise.
        let lat = -sx * uz + sz * ux;
        let lat_eps = if min_normal > sm * 1e-14 {
            min_normal
        } else {
            sm * 1e-14
        };
        if lat.abs() < lat_eps {
            return Vec3::ZERO;
        }
        let lat_clamped = if lat > cap {
            cap
        } else if lat < -cap {
            -cap
        } else {
            lat
        };
        let back_eps = lat_clamped.abs() * (2.0 * f32::EPSILON as f64);
        (
            -lat_clamped * uz - ux * back_eps,
            lat_clamped * ux - uz * back_eps,
        )
    } else {
        let slen = if sm > 0.0 {
            sm * ((sx / sm) * (sx / sm) + (sz / sm) * (sz / sm)).sqrt()
        } else {
            0.0
        };
        let (cx, cz, c_len) = if slen > cap {
            let scale = cap / slen;
            (sx * scale, sz * scale, cap)
        } else {
            (sx, sz, slen)
        };
        if c_len < min_normal {
            return Vec3::ZERO;
        }
        let c_fwd = cx * ux + cz * uz;
        let min_back = c_len * (2.0 * f32::EPSILON as f64);
        if c_fwd > -min_back {
            let nudge = c_fwd + min_back;
            (cx - ux * nudge, cz - uz * nudge)
        } else {
            (cx, cz)
        }
    };

    let wm = if wx.abs() > wz.abs() {
        wx.abs()
    } else {
        wz.abs()
    };
    if wm > 0.0 {
        let wlen = wm * ((wx / wm) * (wx / wm) + (wz / wm) * (wz / wm)).sqrt();
        if wlen > safe_cap {
            let scale = safe_cap / wlen;
            wx *= scale;
            wz *= scale;
        }
    }
    let out_x = wx as f32;
    let out_z = wz as f32;
    let out = Vec3::new(
        if out_x == 0.0 { 0.0 } else { out_x },
        0.0,
        if out_z == 0.0 { 0.0 } else { out_z },
    );
    if !out.is_finite() {
        return Vec3::ZERO;
    }
    let ox = out.x as f64;
    let oz = out.z as f64;
    if ox * ux + oz * uz > 0.0 {
        return Vec3::ZERO;
    }
    let om = if ox.abs() > oz.abs() {
        ox.abs()
    } else {
        oz.abs()
    };
    if om > 0.0 {
        let olen = om * ((ox / om) * (ox / om) + (oz / om) * (oz / om)).sqrt();
        if !olen.is_finite() || olen < min_normal || olen > cap {
            return Vec3::ZERO;
        }
    }
    out
}

/// Computes `(next_v, dv_unclamped)` for Step 5 acceleration- and `max_speed`-clamped velocity
/// integration toward `target_v`. Shared with [`braking_step_vel`] so Step 4's peer/self
/// velocity prediction and Step 5's final integration agree bit-for-bit, including direct
/// canonical zeroing whenever a [`NavAgentStatus::Stopping`] agent reaches `stopping_brake_cap == 0.0`.
#[inline]
fn step_velocity(aw: &AgentWork, target_v: Vec3, dt: f32) -> (Vec3, bool) {
    if aw.agent.status == NavAgentStatus::Stopping
        && target_v == Vec3::ZERO
        && stopping_brake_cap(aw, dt).1 <= 0.0
    {
        return (Vec3::ZERO, false);
    }
    let delta_v = Vec3::new(
        target_v.x - aw.steered_vel.x,
        0.0,
        target_v.z - aw.steered_vel.z,
    );
    let clamped_dv = clamp_xz_length(delta_v, aw.agent.max_accel * dt);
    let next_v = clamp_xz_length(
        Vec3::new(
            aw.steered_vel.x + clamped_dv.x,
            0.0,
            aw.steered_vel.z + clamped_dv.z,
        ),
        aw.agent.max_speed,
    );
    (next_v, clamped_dv == delta_v)
}

/// Computes the exact acceleration- and `max_speed`-clamped velocity that Step 5 produces for
/// `aw` when steering toward `target_v`. Used in Step 4 so [`NavAgentStatus::Stopping`] agents
/// and their peers predict motion from the agent's true braking velocity (including exact
/// `Vec3::ZERO` on final-tick `cap == 0.0` settles) rather than assuming `Vec3::ZERO` or
/// diverging by 1 ULP from Step 5.
#[inline]
fn braking_step_vel(aw: &AgentWork, target_v: Vec3, dt: f32) -> Vec3 {
    step_velocity(aw, target_v, dt).0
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

/// Smooth kinematic braking on waypoint approach without stalling asymptotically at large
/// coordinates, keeping target displacement in `[1, 2) ULP` of `coord_scale` whenever
/// `max_speed` exceeds the directional `> 0.5 / max(|dir.x|, |dir.z|) ULP/tick` rounding
/// threshold.
#[inline]
fn braking_approach_speed(
    pos: Vec3,
    target: Vec3,
    dist_wp: f32,
    max_speed: f32,
    max_accel: f32,
    dt: f32,
) -> f32 {
    let brake = (2.0 * max_accel * dist_wp).sqrt();
    let one_tick = dist_wp / dt;
    let coord_scale = dmath::max(
        dmath::max(pos.x.abs(), pos.z.abs()),
        dmath::max(target.x.abs(), target.z.abs()),
    );
    let ulp_step = coord_scale * f32::EPSILON;
    let min_progress_speed = if ulp_step > 0.0 {
        dmath::min(one_tick, ulp_step / dt)
    } else {
        0.0
    };
    dmath::min(
        max_speed,
        dmath::min(dmath::max(brake, min_progress_speed), one_tick),
    )
}

/// Squared XZ distance in `f64` from point `p` to finite segment `[a, b]`.
#[inline]
fn dist_sq_point_segment_xz(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ax = a.x as f64;
    let az = a.z as f64;
    let ex = b.x as f64 - ax;
    let ez = b.z as f64 - az;
    let len_sq = ex * ex + ez * ez;
    let px = p.x as f64 - ax;
    let pz = p.z as f64 - az;
    let t = if len_sq > 0.0 {
        dmath::clamp_f64((px * ex + pz * ez) / len_sq, 0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - ex * t;
    let dz = pz - ez * t;
    dx * dx + dz * dz
}

/// Returns `Ok(Some(end_np))` iff the XZ segment from `start_np` to `end` remains entirely on
/// walkable polygons matching `agent.mask`, finishes within `cfg.max_vertical_snap` of `end.y`
/// (and when `check_end_deck` is `true`, within [`arrival_vert_tol`] of `end.y` on `hit.poly`
/// or a direct walkable neighbor anchored to the shared stepped portal edge, preventing
/// multi-deck underpass/overpass false shortcuts), and does not penetrate any active
/// path-blocking dynamic obstacle along any crossed polygon surface leg, mid-segment stepped
/// portal riser, or endpoint vertical riser `(hit.point, end)`.
fn segment_is_walkable_and_clear(
    mesh: &NavMesh,
    obs_footprints: &[ObstacleFootprint],
    start_np: NavPoint,
    end: Vec3,
    check_end_deck: bool,
    agent: &NavAgent,
    cfg: &NavConfig,
) -> Result<Option<NavPoint>, Error> {
    let has_blocking_obs = obs_footprints.iter().any(|obs| obs.blocks_path);
    let (hit, obs_blocked) = if !has_blocking_obs {
        (raycast_nav(mesh, start_np, end, agent.mask)?, false)
    } else {
        raycast_nav_checked(mesh, start_np, end, agent.mask, |a, b| {
            obs_footprints.iter().any(|obs| {
                obs.blocks_path
                    && obs
                        .blocked_interval_on_segment(a, b, agent.radius)
                        .is_some()
            })
        })?
    };
    if obs_blocked || hit.hit_wall || (hit.point.y - end.y).abs() > cfg.max_vertical_snap {
        return Ok(None);
    }
    if check_end_deck {
        let vert_tol = arrival_vert_tol(cfg, agent);
        if (hit.point.y - end.y).abs() > vert_tol {
            let polys = mesh.polys();
            let verts = mesh.vertices();
            let poly = &polys[hit.poly as usize];
            let n = poly.verts.len();
            let on_neighbor_step = poly.neighbors.iter().enumerate().any(|(ei, nb_opt)| {
                nb_opt.is_some_and(|nb| {
                    if (polys[nb as usize].area_mask & agent.mask) == 0 {
                        return false;
                    }
                    let va = verts[poly.verts[ei] as usize];
                    let vb = verts[poly.verts[(ei + 1) % n] as usize];
                    if dist_sq_point_segment_xz(end, va, vb) > 1e-4 {
                        return false;
                    }
                    let (clamped, _) = mesh.closest_point_on_poly(nb, end);
                    dist_sq_xz(clamped, end) <= 1e-4 && (clamped.y - end.y).abs() <= vert_tol
                })
            });
            if !on_neighbor_step {
                return Ok(None);
            }
        }
    }
    if check_end_deck
        && has_blocking_obs
        && hit.point != end
        && obs_footprints.iter().any(|obs| {
            obs.blocks_path
                && obs
                    .blocked_interval_on_segment(hit.point, end, agent.radius)
                    .is_some()
        })
    {
        return Ok(None);
    }
    Ok(Some(NavPoint {
        pos: hit.point,
        poly: hit.poly,
        dist_sq: 0.0,
    }))
}

/// Filters `obs_footprints` in one `O(M)` pass into `local_obs` for all candidate queries in
/// [`find_corner_clearance_target`].
///
/// Returns `false` immediately when any active path-blocking obstacle strictly contains
/// `next_wp` (both vertically inside `(min_y - 0.5, max_y + 0.5)` and horizontally inside its
/// inflated open footprint), proving upfront that no corner candidate can reach `next_wp`.
/// Otherwise retains every valid `blocks_path` obstacle whose sound inflated XZ AABB
/// (from [`ObstacleFootprint::conservative_bounds_f64`], retaining unconditionally when the
/// basis is singular/near-singular) overlaps the bounding box of `{start_pos, wp ± pad, next_wp}`.
fn collect_local_blocking_obstacles(
    obs_footprints: &[ObstacleFootprint],
    start_pos: Vec3,
    wp: Vec3,
    next_wp: Vec3,
    max_off: f32,
    agent_radius: f32,
    local_obs: &mut Vec<ObstacleFootprint>,
) -> bool {
    local_obs.clear();
    let wp_scale = dmath::max_f64(wp.x.abs() as f64, wp.z.abs() as f64);
    let pad = max_off as f64 + dmath::max_f64(1e-2, wp_scale * 4.0 * f32::EPSILON as f64);
    let min_x = dmath::min_f64(
        dmath::min_f64(start_pos.x as f64, next_wp.x as f64),
        wp.x as f64 - pad,
    );
    let max_x = dmath::max_f64(
        dmath::max_f64(start_pos.x as f64, next_wp.x as f64),
        wp.x as f64 + pad,
    );
    let min_z = dmath::min_f64(
        dmath::min_f64(start_pos.z as f64, next_wp.z as f64),
        wp.z as f64 - pad,
    );
    let max_z = dmath::max_f64(
        dmath::max_f64(start_pos.z as f64, next_wp.z as f64),
        wp.z as f64 + pad,
    );
    let ny = next_wp.y as f64;

    for obs in obs_footprints {
        if !obs.blocks_path {
            continue;
        }
        let Some((y_lo, y_hi, xz_bounds)) = obs.conservative_bounds_f64(agent_radius) else {
            continue;
        };
        if ny > y_lo && ny < y_hi && obs.push_out_xz(next_wp, agent_radius).is_some() {
            local_obs.clear();
            return false;
        }
        if let Some([obs_min_x, obs_max_x, obs_min_z, obs_max_z]) = xz_bounds
            && (obs_max_x < min_x || obs_min_x > max_x || obs_max_z < min_z || obs_min_z > max_z)
        {
            continue;
        }
        local_obs.push(*obs);
    }
    true
}

/// Searches the open corridor side of an intermediate reflex corner `leg = [prev_wp, wp, next_wp]`
/// for a point within `pass_dist` of `wp` that has unobstructed walkable line-of-sight
/// both from `start_np` and to `next_wp`, preventing pinched shared-vertex corners from leaking
/// agents into adjacent off-route polygons regardless of polygon winding order.
#[allow(clippy::too_many_arguments)]
fn find_corner_clearance_target(
    mesh: &NavMesh,
    obs_footprints: &[ObstacleFootprint],
    local_obs: &mut Vec<ObstacleFootprint>,
    start_np: NavPoint,
    leg: [Vec3; 3],
    pass_dist: f32,
    agent: &NavAgent,
    cfg: &NavConfig,
) -> Result<Option<Vec3>, Error> {
    let [prev_wp, wp, next_wp] = leg;
    let out_vec = Vec3::new(next_wp.x - wp.x, 0.0, next_wp.z - wp.z);
    let out_len = (out_vec.x * out_vec.x + out_vec.z * out_vec.z).sqrt();
    let Some(u_out) = try_normalize_xz(out_vec) else {
        return Ok(None);
    };
    let u_in_prev = try_normalize_xz(Vec3::new(wp.x - prev_wp.x, 0.0, wp.z - prev_wp.z));
    let u_in_cur = try_normalize_xz(Vec3::new(wp.x - start_np.pos.x, 0.0, wp.z - start_np.pos.z));

    let bisector_prev = u_in_prev.and_then(|u_in| try_normalize_xz(u_in - u_out));
    let bisector_cur = u_in_cur.and_then(|u_in| try_normalize_xz(u_in - u_out));
    // Prefer open-corridor bisectors and lateral perpendiculars before collinear `-u_out` so
    // vertex spawns step squarely into the corridor interior rather than grazing a shared seam.
    let dirs = [
        bisector_prev,
        bisector_cur,
        u_in_prev,
        Some(Vec3::new(-u_out.z, 0.0, u_out.x)),
        Some(Vec3::new(u_out.z, 0.0, -u_out.x)),
        Some(-u_out),
    ];

    let max_off = dmath::min(
        dmath::min(pass_dist * 0.65, 0.25),
        dmath::max(out_len * 0.45, 0.002),
    );
    if !collect_local_blocking_obstacles(
        obs_footprints,
        start_np.pos,
        wp,
        next_wp,
        max_off,
        agent.radius,
        local_obs,
    ) {
        return Ok(None);
    }

    let pass_dist_sq = pass_dist * pass_dist;
    let min_move_sq = (STEER_EPS * 2.0) * (STEER_EPS * 2.0);
    let vert_tol = arrival_vert_tol(cfg, agent);
    let offsets = [
        max_off,
        max_off * 0.5,
        max_off * 0.25,
        max_off * 0.125,
        0.008,
        0.002,
        0.0004,
    ];

    for dir in dirs.into_iter().flatten() {
        let mut prev_off = f32::INFINITY;
        for raw_off in offsets {
            let off = dmath::min(raw_off, max_off);
            if off < 3e-4 || off >= prev_off - 1e-5 {
                continue;
            }
            prev_off = off;
            let cand = clamp_nav_pos(Vec3::new(wp.x + dir.x * off, wp.y, wp.z + dir.z * off));
            if let Some(cand_np) =
                segment_is_walkable_and_clear(mesh, local_obs, start_np, cand, false, agent, cfg)?
                && dist_sq_xz(start_np.pos, cand_np.pos) > min_move_sq
                && dist_sq_xz(cand_np.pos, wp) <= pass_dist_sq
                && segment_is_walkable_and_clear(
                    mesh, local_obs, cand_np, next_wp, true, agent, cfg,
                )?
                .is_some()
            {
                // Also verify from the canonical `nearest_point` polygon that next tick's
                // Step 3c will resolve at `cand_np.pos` so shared edges cannot flip LOS.
                let Some(snap_np) =
                    nearest_point(mesh, cand_np.pos, cfg.max_vertical_snap, agent.mask)?
                else {
                    continue;
                };
                if (snap_np.pos.y - cand_np.pos.y).abs() <= vert_tol
                    && (snap_np.poly == cand_np.poly
                        || segment_is_walkable_and_clear(
                            mesh, local_obs, snap_np, next_wp, true, agent, cfg,
                        )?
                        .is_some())
                {
                    return Ok(Some(cand_np.pos));
                }
            }
        }
    }
    Ok(None)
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
            aw.agent.repath_timer = 0.0;
            aw.pref_vel = Vec3::ZERO;
            if aw.agent.status != NavAgentStatus::Stopping {
                aw.agent.velocity = Vec3::ZERO;
                aw.agent.status = NavAgentStatus::Idle;
                aw.steered_vel = Vec3::ZERO;
            }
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
                NavAgentStatus::Idle | NavAgentStatus::Arrived | NavAgentStatus::Stopping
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
    let mut local_obs: Vec<ObstacleFootprint> = Vec::new();
    for aw in &mut agents {
        if matches!(
            aw.agent.status,
            NavAgentStatus::Moving | NavAgentStatus::Blocked
        ) && !aw.agent.path.is_empty()
        {
            let use_surface_corner_guard = cfg.snap_to_surface && !mesh.is_empty();
            let pass_dist = dmath::max(aw.agent.radius * 0.65, 0.15);
            let step_len = dmath::min(
                dmath::max(0.0, aw.agent.max_speed) * dt,
                MAX_NAV_COORD * 2.0,
            );
            let advance_dist = if use_surface_corner_guard {
                dmath::max(pass_dist, step_len)
            } else {
                pass_dist
            };
            let advance_dist_sq = advance_dist * advance_dist;
            let cur_speed = dmath::min(
                (aw.steered_vel.x * aw.steered_vel.x + aw.steered_vel.z * aw.steered_vel.z).sqrt(),
                1e4,
            );
            let turn_dist = if aw.agent.max_accel > 0.0 {
                (cur_speed * cur_speed) / (2.0 * aw.agent.max_accel)
            } else {
                0.0
            };
            let approach_dist = dmath::min(
                dmath::max(
                    advance_dist,
                    dmath::max(step_len * 2.0, dmath::min(pass_dist + turn_dist, 4.0)),
                ),
                MAX_NAV_COORD * 2.0,
            );
            let approach_dist_sq = approach_dist * approach_dist;
            let mut cur_np_cache: Option<Option<NavPoint>> = None;
            let mut next_shortcut_clear: Option<bool> = None;
            let mut cached_corner_target: Option<Option<Vec3>> = None;
            let mut cached_prev_corner_target: Option<Vec3> = None;
            let mut wp_known_clear = false;

            while (aw.agent.waypoint_index as usize) + 1 < aw.agent.path.len() {
                let idx = aw.agent.waypoint_index as usize;
                let wp = aw.agent.path[idx];
                let d2_wp = dist_sq_xz(aw.pos, wp);
                if d2_wp > advance_dist_sq || (aw.pos.y - wp.y).abs() > cfg.max_vertical_snap {
                    break;
                }
                if !use_surface_corner_guard {
                    aw.agent.waypoint_index += 1;
                    wp_known_clear = false;
                    continue;
                }
                let cur_np = match cur_np_cache {
                    Some(cached) => cached,
                    None => {
                        let resolved =
                            nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?;
                        cur_np_cache = Some(resolved);
                        resolved
                    }
                };
                let Some(np) = cur_np else {
                    aw.agent.waypoint_index += 1;
                    wp_known_clear = false;
                    continue;
                };
                let next_wp = aw.agent.path[idx + 1];
                let clear = segment_is_walkable_and_clear(
                    &mesh,
                    &obs_footprints,
                    np,
                    next_wp,
                    true,
                    &aw.agent,
                    &cfg,
                )?
                .is_some();
                if clear {
                    aw.agent.waypoint_index += 1;
                    wp_known_clear = true;
                    next_shortcut_clear = None;
                    cached_corner_target = None;
                    cached_prev_corner_target = None;
                    continue;
                }
                // Direct shortcut to `next_wp` hits a static boundary wall, dead-end crease, or
                // dynamic obstacle. Hold onto `wp` unless the agent has already reached within
                // `fallback_r` of `wp`, no corridor-side clearance target around `wp` exists, AND
                // no pinched-vertex departure around `prev_wp` is still needed.
                let prev_wp = if idx > 0 {
                    aw.agent.path[idx - 1]
                } else {
                    aw.pos
                };
                let wp_scale = dmath::max(
                    dmath::max(aw.pos.x.abs(), aw.pos.z.abs()),
                    dmath::max(wp.x.abs(), wp.z.abs()),
                );
                let fallback_r = dmath::max(2.0 * STEER_EPS, wp_scale * 2.0 * f32::EPSILON);
                if d2_wp <= fallback_r * fallback_r {
                    let corner = find_corner_clearance_target(
                        &mesh,
                        &obs_footprints,
                        &mut local_obs,
                        np,
                        [prev_wp, wp, next_wp],
                        pass_dist,
                        &aw.agent,
                        &cfg,
                    )?;
                    if corner.is_none() {
                        let prev_dep = if idx > 0
                            && dist_sq_xz(aw.pos, prev_wp) <= pass_dist * pass_dist
                            && dist_sq_xz(aw.pos, wp) > STEER_EPS * STEER_EPS
                            && (aw.pos.y - prev_wp.y).abs() <= cfg.max_vertical_snap
                            && segment_is_walkable_and_clear(
                                &mesh,
                                &obs_footprints,
                                np,
                                wp,
                                true,
                                &aw.agent,
                                &cfg,
                            )?
                            .is_none()
                        {
                            find_corner_clearance_target(
                                &mesh,
                                &obs_footprints,
                                &mut local_obs,
                                np,
                                [aw.pos, prev_wp, wp],
                                pass_dist,
                                &aw.agent,
                                &cfg,
                            )?
                        } else {
                            None
                        };
                        if let Some(dep_pt) = prev_dep {
                            cached_prev_corner_target = Some(dep_pt);
                        } else {
                            aw.agent.waypoint_index += 1;
                            wp_known_clear = false;
                            next_shortcut_clear = None;
                            cached_corner_target = None;
                            cached_prev_corner_target = None;
                            continue;
                        }
                    }
                    cached_corner_target = Some(corner);
                }
                next_shortcut_clear = Some(false);
                break;
            }

            let active_idx = (aw.agent.waypoint_index as usize).min(aw.agent.path.len() - 1);
            let wp = aw.agent.path[active_idx];
            let is_last = active_idx + 1 >= aw.agent.path.len();
            let mut steer_wp = wp;
            let mut blocked_corner = false;
            if !is_last && use_surface_corner_guard {
                let d2_wp = dist_sq_xz(aw.pos, wp);
                if d2_wp <= approach_dist_sq && (aw.pos.y - wp.y).abs() <= cfg.max_vertical_snap {
                    let cur_np = match cur_np_cache {
                        Some(cached) => cached,
                        None => {
                            let resolved =
                                nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?;
                            cur_np_cache = Some(resolved);
                            resolved
                        }
                    };
                    if let Some(np) = cur_np {
                        let next_wp = aw.agent.path[active_idx + 1];
                        let blocked = match next_shortcut_clear {
                            Some(clear) => !clear,
                            None => segment_is_walkable_and_clear(
                                &mesh,
                                &obs_footprints,
                                np,
                                next_wp,
                                true,
                                &aw.agent,
                                &cfg,
                            )?
                            .is_none(),
                        };
                        if blocked {
                            blocked_corner = true;
                            let corner = match cached_corner_target {
                                Some(cached) => cached,
                                None => {
                                    let prev_wp = if active_idx > 0 {
                                        aw.agent.path[active_idx - 1]
                                    } else {
                                        aw.pos
                                    };
                                    find_corner_clearance_target(
                                        &mesh,
                                        &obs_footprints,
                                        &mut local_obs,
                                        np,
                                        [prev_wp, wp, next_wp],
                                        pass_dist,
                                        &aw.agent,
                                        &cfg,
                                    )?
                                }
                            };
                            if let Some(corner_pt) = corner {
                                steer_wp = corner_pt;
                            }
                        }
                    }
                }
            }
            if steer_wp == wp && active_idx > 0 && use_surface_corner_guard {
                if let Some(corner_pt) = cached_prev_corner_target {
                    steer_wp = corner_pt;
                    blocked_corner = true;
                } else if !wp_known_clear {
                    let prev_wp = aw.agent.path[active_idx - 1];
                    let pass_dist_sq = pass_dist * pass_dist;
                    if dist_sq_xz(aw.pos, prev_wp) <= pass_dist_sq
                        && dist_sq_xz(aw.pos, wp) > STEER_EPS * STEER_EPS
                        && (aw.pos.y - prev_wp.y).abs() <= cfg.max_vertical_snap
                    {
                        let cur_np = match cur_np_cache {
                            Some(cached) => cached,
                            None => {
                                nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?
                            }
                        };
                        if let Some(np) = cur_np
                            && segment_is_walkable_and_clear(
                                &mesh,
                                &obs_footprints,
                                np,
                                wp,
                                true,
                                &aw.agent,
                                &cfg,
                            )?
                            .is_none()
                            && let Some(corner_pt) = find_corner_clearance_target(
                                &mesh,
                                &obs_footprints,
                                &mut local_obs,
                                np,
                                [aw.pos, prev_wp, wp],
                                pass_dist,
                                &aw.agent,
                                &cfg,
                            )?
                        {
                            steer_wp = corner_pt;
                            blocked_corner = true;
                        }
                    }
                }
            }
            let steering_to_final = is_last && steer_wp == wp;
            let to_wp = Vec3::new(steer_wp.x - aw.pos.x, 0.0, steer_wp.z - aw.pos.z);
            let dist_wp = (to_wp.x * to_wp.x + to_wp.z * to_wp.z).sqrt();

            // If a `Blocked` agent is already resting at its snapped frontier endpoint OR
            // pinned at an obstacle rim occluding its final waypoint, hold still cleanly.
            let vert_tol = arrival_vert_tol(&cfg, &aw.agent);
            let (_, hold_tol, steer_eps) =
                if steering_to_final && let Some(target) = aw.agent.target {
                    frontier_tols(wp, target, aw.agent.arrival_tolerance, vert_tol)
                } else {
                    (false, aw.agent.arrival_tolerance, STEER_EPS)
                };
            let at_occluded_rim = aw.agent.status == NavAgentStatus::Blocked
                && is_last
                && occluded_by_same_obstacle(&obs_footprints, wp, aw.pos, aw.agent.radius);
            if (aw.agent.status == NavAgentStatus::Blocked
                && steering_to_final
                && dist_wp <= hold_tol
                && (aw.pos.y - wp.y).abs() <= vert_tol)
                || at_occluded_rim
            {
                aw.pref_vel = Vec3::ZERO;
            } else if dist_wp > steer_eps && aw.agent.max_speed > 0.0 {
                let dir = Vec3::new(to_wp.x / dist_wp, 0.0, to_wp.z / dist_wp);
                let mut desired_speed = aw.agent.max_speed;
                if steering_to_final {
                    desired_speed = braking_approach_speed(
                        aw.pos,
                        wp,
                        dist_wp,
                        desired_speed,
                        aw.agent.max_accel,
                        dt,
                    );
                } else if blocked_corner {
                    if steer_wp != wp {
                        desired_speed = dmath::min(desired_speed, dist_wp / dt);
                    } else {
                        desired_speed = braking_approach_speed(
                            aw.pos,
                            wp,
                            dist_wp,
                            desired_speed,
                            aw.agent.max_accel,
                            dt,
                        );
                    }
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
                let is_stopping = ai.agent.status == NavAgentStatus::Stopping;
                if !matches!(
                    ai.agent.status,
                    NavAgentStatus::Moving | NavAgentStatus::Blocked | NavAgentStatus::Stopping
                ) || (ai.agent.status == NavAgentStatus::Blocked && ai.pref_vel == Vec3::ZERO)
                    || ai.agent.max_speed <= 0.0
                    || ai.agent.avoidance_weight <= 0.0
                {
                    next_vel[i] = ai.pref_vel;
                    continue;
                }

                let (start_speed, brake_speed_cap) = if is_stopping {
                    let (start_speed, cap) = stopping_brake_cap(ai, dt);
                    if cap <= 0.0
                        || dmath::max(ai.steered_vel.x.abs(), ai.steered_vel.z.abs()) <= 1e-12
                    {
                        next_vel[i] = Vec3::ZERO;
                        continue;
                    }
                    (start_speed, cap)
                } else {
                    (0.0, ai.agent.max_speed)
                };

                let mut steer = Vec3::ZERO;
                let cur_v = if is_stopping {
                    braking_step_vel(ai, vel_work[i], dt)
                } else {
                    vel_work[i]
                };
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
                    let peer_v = if aj.agent.status == NavAgentStatus::Stopping {
                        braking_step_vel(aj, vel_work[j], dt)
                    } else {
                        vel_work[j]
                    };
                    let rel_v = Vec3::new(cur_v.x - peer_v.x, 0.0, cur_v.z - peer_v.z);
                    let rv2 = rel_v.x * rel_v.x + rel_v.z * rel_v.z;
                    if rv2 > 1e-6 {
                        let closing = rel_p.x * rel_v.x + rel_p.z * rel_v.z;
                        if closing > 0.0 {
                            // Against stationary or simultaneously-braking peers, cap a braking
                            // agent's horizon to its kinematic stopping window (`0.5` for
                            // stationary or head-on/crossing braking peers so extrapolated travel
                            // matches `v^2 / (2a)`; `1.0` when overtaking a faster-braking peer
                            // moving in the same direction) so distant peers past stopping
                            // distance cause zero spurious sideways swerve.
                            let peer_horizon = if is_stopping {
                                if peer_v == Vec3::ZERO {
                                    dmath::min(horizon, 0.5 * start_speed / ai.agent.max_accel)
                                } else if aj.agent.status == NavAgentStatus::Stopping {
                                    let peer_start = stopping_brake_cap(aj, dt).0;
                                    let factor = if cur_v.x * peer_v.x + cur_v.z * peer_v.z <= 0.0 {
                                        0.5
                                    } else {
                                        1.0
                                    };
                                    dmath::min(
                                        horizon,
                                        dmath::max(
                                            factor * start_speed / ai.agent.max_accel,
                                            factor * peer_start / aj.agent.max_accel,
                                        ),
                                    )
                                } else {
                                    horizon
                                }
                            } else {
                                horizon
                            };
                            let tau = dmath::clamp(closing / rv2, 0.0, peer_horizon);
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
                                ) || (aj.agent.status == NavAgentStatus::Stopping
                                    && aj.agent.max_speed > 0.0
                                    && aj.agent.avoidance_weight > 0.0
                                    && peer_v != Vec3::ZERO
                                    && stopping_brake_cap(aj, dt).1 > 0.0
                                    && dmath::max(aj.steered_vel.x.abs(), aj.steered_vel.z.abs())
                                        > 1e-12)
                                {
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
                let (obs_lookahead, pred_pos) = if is_stopping {
                    let t_obs = dmath::min(lookahead, start_speed / ai.agent.max_accel);
                    let dist_obs = dmath::max(
                        0.0,
                        start_speed * t_obs - 0.5 * ai.agent.max_accel * t_obs * t_obs,
                    );
                    let dir = try_normalize_xz(cur_v).unwrap_or(Vec3::ZERO);
                    (t_obs, ai.pos + dir * dist_obs)
                } else {
                    (lookahead, ai.pos + cur_v * lookahead)
                };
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
                        // Tangential deflection around obstacle in the direction of preferred
                        // (or current braking) motion.
                        let dir_ref = if is_stopping { cur_v } else { ai.pref_vel };
                        let t1 = Vec3::new(-n.z, 0.0, n.x);
                        let t_dir = if t1.x * dir_ref.x + t1.z * dir_ref.z >= 0.0 {
                            t1
                        } else {
                            -t1
                        };
                        let deflect = try_normalize_xz(n + t_dir * 0.85).unwrap_or(n);
                        steer += deflect * ((pen / dmath::max(obs_lookahead, 0.1)) * weight * 1.5);
                    }
                    Ok(None)
                })?;

                if is_stopping {
                    // Project braking avoidance onto the rear half-disk in `f64` (`w · u <= 0`,
                    // `||w|| <= brake_speed_cap`) so Step 5 preserves `||Δv.xz|| <= max_accel * dt`
                    // (when `||v.xz|| <= max_speed`) and strictly decreases speed by at least
                    // `(sqrt(2)/2) * max_accel * dt` per tick, guaranteeing finite monotonic
                    // termination to `Idle` even under huge obstacle pushes or wall pinning.
                    next_vel[i] = project_stopping_steer(ai.steered_vel, steer, brake_speed_cap);
                } else {
                    next_vel[i] = clamp_xz_length(ai.pref_vel + steer, ai.agent.max_speed);
                }
            }
            vel_work.copy_from_slice(&next_vel);
        }
    }

    // 5. Acceleration-clamped velocity update and optional surface-clamped transform integration.
    for (i, aw) in agents.iter_mut().enumerate() {
        let target_v = if matches!(
            aw.agent.status,
            NavAgentStatus::Moving | NavAgentStatus::Blocked | NavAgentStatus::Stopping
        ) {
            vel_work[i]
        } else {
            Vec3::ZERO
        };

        let (mut next_v, dv_unclamped) = step_velocity(aw, target_v, dt);
        let clamped_pref_v = clamp_xz_length(aw.pref_vel, aw.agent.max_speed);
        aw.unperturbed_vel = aw.pref_vel != Vec3::ZERO
            && (target_v == aw.pref_vel || target_v == clamped_pref_v)
            && dv_unclamped;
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
        } else if aw.agent.status == NavAgentStatus::Stopping && aw.agent.velocity == Vec3::ZERO {
            aw.agent.velocity = Vec3::ZERO;
            aw.agent.status = NavAgentStatus::Idle;
        }
        match aw.agent.status {
            NavAgentStatus::Moving => moving_count += 1,
            NavAgentStatus::Arrived => arrived_count += 1,
            NavAgentStatus::Unreachable => unreachable_count += 1,
            NavAgentStatus::Idle | NavAgentStatus::Blocked | NavAgentStatus::Stopping => {}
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

#[cfg(test)]
mod tests {
    use super::{
        AgentWork, braking_step_vel, project_stopping_steer, step_velocity, stopping_brake_cap,
    };
    use crate::query::clamp_xz_length;
    use crate::types::{NavAgent, NavAgentStatus};
    use scrim_core::Entity;
    use scrim_math::dmath;
    use scrim_math::glam::Vec3;

    fn assert_rear_half_disk(vel: Vec3, steer: Vec3, cap: f32, label: &str) -> Vec3 {
        let out = project_stopping_steer(vel, steer, cap);
        assert!(out.is_finite(), "{label}: non-finite output {out:?}");
        assert_eq!(out.y, 0.0, "{label}: expected zero y");
        assert!(
            out.x != 0.0 || out.x.to_bits() == 0,
            "{label}: negative zero x in {out:?}"
        );
        assert!(
            out.z != 0.0 || out.z.to_bits() == 0,
            "{label}: negative zero z in {out:?}"
        );
        let vx = vel.x as f64;
        let vz = vel.z as f64;
        let vlen = (vx * vx + vz * vz).sqrt();
        if vlen > 0.0 {
            let ux = vx / vlen;
            let uz = vz / vlen;
            let dot = (out.x as f64) * ux + (out.z as f64) * uz;
            assert!(
                dot <= 0.0,
                "{label}: out={out:?} violated rear half-disk (out·u={dot:.3e} > 0)"
            );
        }
        let olen = ((out.x as f64) * (out.x as f64) + (out.z as f64) * (out.z as f64)).sqrt();
        assert!(
            out == Vec3::ZERO || olen >= f32::MIN_POSITIVE as f64,
            "{label}: leaked subnormal output magnitude ||out||={olen:.3e} < f32::MIN_POSITIVE"
        );
        assert!(
            olen <= cap as f64,
            "{label}: ||out||={olen:.3e} exceeded cap={cap:.3e}"
        );
        out
    }

    #[test]
    fn project_stopping_steer_subnormal_extreme_and_rear_half_disk_invariants() {
        let u = f32::from_bits(1);

        // (a) Subnormal steer with normal cap (exact Pass 2 P1 #1 counterexample #1).
        let out_a = project_stopping_steer(
            Vec3::new(3.0, 0.0, 4.0),
            Vec3::new(-2.0 * u, 0.0, 2.0 * u),
            1.0,
        );
        assert_eq!(out_a, Vec3::ZERO);
        assert_rear_half_disk(
            Vec3::new(3.0, 0.0, 4.0),
            Vec3::new(-2.0 * u, 0.0, 2.0 * u),
            1.0,
            "subnormal_steer_fwd_pos",
        );
        assert_rear_half_disk(
            Vec3::new(3.0, 0.0, 4.0),
            Vec3::new(-2.0 * u, 0.0, 1.0 * u),
            1.0,
            "subnormal_steer_fwd_neg",
        );

        // (b) Subnormal cap & `f32::MIN_POSITIVE` cap (whose `safe_cap < f32::MIN_POSITIVE`):
        //     must return exact zero so no subnormal output magnitude ever leaks.
        for tiny_cap in [u, f32::MIN_POSITIVE, f32::MIN_POSITIVE.next_up()] {
            let out_b = project_stopping_steer(
                Vec3::new(3.0, 0.0, 4.0),
                Vec3::new(0.0, 0.0, 1.0),
                tiny_cap,
            );
            assert_eq!(out_b, Vec3::ZERO);
            assert_rear_half_disk(
                Vec3::new(3.0, 0.0, 4.0),
                Vec3::new(0.0, 0.0, 1.0),
                tiny_cap,
                "tiny_cap",
            );
        }

        // (c) Minimum normal-safe cap (`2 * f32::MIN_POSITIVE`) and normal caps across cardinal,
        //     diagonal, and step-7 angles, including non-vacuity checks.
        let mut angles: Vec<i32> = (0..360).step_by(7).collect();
        angles.extend_from_slice(&[45, 90, 135, 180, 225, 270, 315]);
        for deg in angles {
            let rad = (deg as f32) * (std::f32::consts::PI / 180.0);
            let vel = Vec3::new(dmath::cos(rad) * 3.7, 0.0, dmath::sin(rad) * 3.7);
            for cap in [f32::MIN_POSITIVE * 2.0, 1e-6, 0.0301, 1.0, 100.0] {
                for steer in [
                    Vec3::new(f32::MAX, 0.0, f32::MAX),
                    Vec3::new(f32::MAX, 0.0, -f32::MAX),
                    Vec3::new(-f32::MAX, 0.0, 0.0),
                    Vec3::new(vel.x * 1e6, 0.0, vel.z * 1e6),
                ] {
                    assert_rear_half_disk(vel, steer, cap, "angle_sweep_extreme");
                }
                // Saturated pure-lateral steer (fwd == 0 or tiny) must remain non-zero and fill >90% of cap.
                let lat_steer = Vec3::new(-vel.z * 1e4, 0.0, vel.x * 1e4);
                let out_lat = assert_rear_half_disk(vel, lat_steer, cap, "angle_sweep_lat");
                let out_lat_len = ((out_lat.x as f64) * (out_lat.x as f64)
                    + (out_lat.z as f64) * (out_lat.z as f64))
                    .sqrt();
                assert!(
                    out_lat != Vec3::ZERO && out_lat_len > 0.9 * (cap as f64),
                    "deg={deg} cap={cap:.3e}: lateral steer must saturate cap non-vacuously, got {out_lat:?}"
                );
                // Forward+lateral steer (`fwd > 0`) must also project onto the lateral rear-half-disk boundary.
                let fwd_lat_steer =
                    Vec3::new(vel.x * 1e3 - vel.z * 1e4, 0.0, vel.z * 1e3 + vel.x * 1e4);
                let out_fwd_lat =
                    assert_rear_half_disk(vel, fwd_lat_steer, cap, "angle_sweep_fwd_lat");
                let out_fwd_lat_len = ((out_fwd_lat.x as f64) * (out_fwd_lat.x as f64)
                    + (out_fwd_lat.z as f64) * (out_fwd_lat.z as f64))
                    .sqrt();
                assert!(
                    out_fwd_lat != Vec3::ZERO && out_fwd_lat_len > 0.9 * (cap as f64),
                    "deg={deg} cap={cap:.3e}: fwd+lat steer must saturate cap non-vacuously, got {out_fwd_lat:?}"
                );
                // Backward steer (`fwd < 0`) must remain non-zero.
                let back_steer = Vec3::new(-vel.x * 0.5, 0.0, -vel.z * 0.5);
                let out_back = assert_rear_half_disk(vel, back_steer, cap, "angle_sweep_back");
                assert_ne!(
                    out_back,
                    Vec3::ZERO,
                    "deg={deg} cap={cap:.3e}: backward steer must remain non-zero"
                );
            }
        }

        // Exact `f32::MIN_POSITIVE` boundary for `lat` (`fwd > 0`) and `c_len` (`fwd <= 0`).
        let out_min_lat = assert_rear_half_disk(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(f32::MIN_POSITIVE, 0.0, f32::MIN_POSITIVE),
            1.0,
            "min_positive_lat",
        );
        assert_ne!(out_min_lat, Vec3::ZERO);
        let out_min_clen = assert_rear_half_disk(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, f32::MIN_POSITIVE),
            1.0,
            "min_positive_clen",
        );
        assert_ne!(out_min_clen, Vec3::ZERO);

        // Exact collinear `steer = k * vel` on non-axis-aligned velocity must return exact zero
        // (no `~1e-10` f64 normalization rounding leak), while genuine small-angle lateral steers
        // above `sm * 1e-14` (`lat / sm = 1e-10`) remain non-zero.
        assert_eq!(
            project_stopping_steer(Vec3::new(3.0, 0.0, 4.0), Vec3::new(3e5, 0.0, 4e5), 1.0),
            Vec3::ZERO
        );
        assert_eq!(
            project_stopping_steer(Vec3::new(5.0, 0.0, 11.0), Vec3::new(5e6, 0.0, 11e6), 1.0),
            Vec3::ZERO
        );
        let out_small_angle = assert_rear_half_disk(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1e10, 0.0, 1.0),
            1.0,
            "small_angle_non_vacuous",
        );
        assert_ne!(out_small_angle, Vec3::ZERO);

        // (d) NaN / Inf steer and genuine `-0.0` canonicalization hit (`out_z == -0.0 -> +0.0`).
        for bad in [
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(f32::INFINITY, 0.0, 1.0),
            Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
        ] {
            assert_eq!(
                project_stopping_steer(Vec3::new(1.0, 0.0, 0.0), bad, 1.0),
                Vec3::ZERO
            );
        }
        let out_neg0 = assert_rear_half_disk(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, -0.0),
            1.0,
            "neg_zero_z",
        );
        assert!(out_neg0.x < 0.0);
        assert_eq!(out_neg0.z.to_bits(), 0);
        let out_neg0_x = assert_rear_half_disk(
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-0.0, 0.0, -1.0),
            1.0,
            "neg_zero_x",
        );
        assert_eq!(out_neg0_x.x.to_bits(), 0);
        assert!(out_neg0_x.z < 0.0);
    }

    #[test]
    fn braking_step_vel_zeroes_non_axis_aligned_final_tick_boundary() {
        let dt = 1.0_f32 / 30.0_f32;
        let max_accel = 2.4_f32;
        let max_dv = max_accel * dt;
        // Find a genuine non-axis-aligned witness where `stopping_brake_cap == 0.0`
        // (`(vx^2 + vz^2).sqrt() <= max_dv`) yet scaled `clamp_xz_length(-v, max_dv) != -v`.
        let mut witness: Option<Vec3> = None;
        'search: for i in 1..=200_u32 {
            let dx = (i as f32) * 1.13 + 0.37;
            let dz = (i as f32) * 2.71 + 0.19;
            let norm = (dx * dx + dz * dz).sqrt();
            let base_vx = max_dv * (dx / norm);
            let base_vz = max_dv * (dz / norm);
            for dvx in -4_i32..=4 {
                for dvz in -4_i32..=4 {
                    let vx = f32::from_bits(base_vx.to_bits().wrapping_add(dvx as u32));
                    let vz = f32::from_bits(base_vz.to_bits().wrapping_add(dvz as u32));
                    if (vx * vx + vz * vz).sqrt() <= max_dv {
                        let v = Vec3::new(vx, 0.0, vz);
                        let neg_v = Vec3::new(-vx, 0.0, -vz);
                        if clamp_xz_length(neg_v, max_dv) != neg_v {
                            witness = Some(v);
                            break 'search;
                        }
                    }
                }
            }
        }
        let v = witness.expect("expected a non-axis-aligned 1-ULP boundary witness");
        let mut ag = NavAgent::new(0.4, 2.0);
        ag.max_accel = max_accel;
        ag.velocity = v;
        ag.request_stop();
        assert_eq!(ag.status, NavAgentStatus::Stopping);
        let aw = AgentWork {
            entity: Entity {
                index: 0,
                generation: 0,
            },
            old_pos: Vec3::ZERO,
            pos: Vec3::ZERO,
            old_agent: ag.clone(),
            agent: ag,
            pref_vel: Vec3::ZERO,
            steered_vel: v,
            unperturbed_vel: false,
            nav_point: None,
        };
        assert_eq!(stopping_brake_cap(&aw, dt).1, 0.0);
        assert_eq!(braking_step_vel(&aw, Vec3::ZERO, dt), Vec3::ZERO);
        assert_eq!(step_velocity(&aw, Vec3::ZERO, dt).0, Vec3::ZERO);
    }

    #[test]
    fn segment_walkable_deck_riser_and_corner_filter_unit_invariants() {
        use super::{
            NavConfig, NavMesh, ObstacleFootprint, arrival_vert_tol, braking_approach_speed,
            dist_sq_xz, find_corner_clearance_target, nearest_point, raycast_nav,
            segment_is_walkable_and_clear,
        };
        use crate::builder::{NavBuildConfig, NavMeshBuilder};
        use crate::mesh::{PolyInput, RawPolySpec};
        use crate::types::ObstacleShape;
        use scrim_math::glam::Quat;

        // 1. Unconnected multi-deck overpass (`y = 0` directly below `y = 2`) with large
        //    `max_vertical_snap = 3.0`: `raycast_nav` succeeds horizontally on `y = 0` with
        //    `!hit_wall`, yet `check_end_deck = true` MUST reject `end.y = 2.0` (`2.0 > vert_tol`),
        //    while `check_end_deck = false` accepts the same horizontal probe.
        let deck_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 4.0),
                Vec3::new(4.0, 2.0, 4.0),
                Vec3::new(4.0, 2.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // lower deck y = 0
                PolyInput::new(vec![4, 5, 6, 7]), // disconnected upper deck y = 2
            ],
        )
        .unwrap();
        let cfg = NavConfig {
            max_vertical_snap: 3.0,
            ..Default::default()
        };
        let ag = NavAgent::new(0.32, 2.0);
        let start_low = nearest_point(&deck_mesh, Vec3::new(1.0, 0.0, 2.0), 3.0, ag.mask)
            .unwrap()
            .unwrap();
        assert_eq!(start_low.poly, 0);
        let upper_end = Vec3::new(3.0, 2.0, 2.0);
        let raw_hit = raycast_nav(&deck_mesh, start_low, upper_end, ag.mask).unwrap();
        assert!(!raw_hit.hit_wall);
        assert!((raw_hit.point.y - 0.0).abs() < 1e-4);
        assert!(
            segment_is_walkable_and_clear(&deck_mesh, &[], start_low, upper_end, true, &ag, &cfg)
                .unwrap()
                .is_none(),
            "check_end_deck=true must reject unconnected upper deck within max_vertical_snap"
        );
        assert!(
            segment_is_walkable_and_clear(&deck_mesh, &[], start_low, upper_end, false, &ag, &cfg)
                .unwrap()
                .is_some(),
            "check_end_deck=false must accept horizontal surface probe"
        );

        // 2. Connected stepped portal riser (`0.0 -> 1.9 m`, `max_climb = 2.0`,
        //    `max_vertical_snap = 2.0`) AND overlapping connected overhang deck:
        //    - Clear stepped portal edge is accepted via `on_neighbor_step`;
        //    - Endpoint riser blocker rejects (`raw_step_hit` clears it -> proves riser check fired);
        //    - Mid-segment stepped portal (1 cm past stepped edge, where `hit.point == end` and
        //      the 3D chord `(start -> end)` passes completely above the obstacle!) is rejected by
        //      `raycast_nav_checked`'s stepped portal riser walk;
        //    - Connected overhanging upper deck directly above `start` (away from the shared portal
        //      edge) is REJECTED because `on_neighbor_step` anchors to the shared portal edge.
        let mut builder = NavMeshBuilder::new(NavBuildConfig {
            cell_size: 1.0,
            cell_height: 0.1,
            agent_radius: 0.2,
            agent_height: 1.8,
            max_climb: 2.0,
            max_slope_deg: 45.0,
            max_cells: 4096,
        });
        builder.add_ground_plane(0.0, 6.0, 0.0, 4.0, 0.0).unwrap();
        builder
            .add_box(
                Vec3::new(4.5, 0.95, 2.0),
                Vec3::new(1.5, 0.95, 2.0),
                Quat::IDENTITY,
            )
            .unwrap();
        let step_mesh = builder.build().unwrap();
        let cfg_step = NavConfig {
            max_vertical_snap: 2.0,
            ..Default::default()
        };
        let step_start = nearest_point(&step_mesh, Vec3::new(1.0, 0.0, 2.0), 2.0, ag.mask)
            .unwrap()
            .unwrap();
        // Find a point on the stepped portal edge between `step_start.poly` (y ≈ 0) and a direct
        // walkable neighbor `step_nb` at `y > 1.0` (`|y - 0| > vert_tol = 0.35`).
        let mut stepped_info: Option<(Vec3, Vec3)> = None;
        let step_polys = step_mesh.polys();
        for &nb_opt in &step_polys[step_start.poly as usize].neighbors {
            if let Some(nb) = nb_opt {
                let nb_verts = &step_polys[nb as usize].verts;
                let cx: f32 = nb_verts
                    .iter()
                    .map(|&vi| step_mesh.vertices()[vi as usize].x)
                    .sum::<f32>()
                    / nb_verts.len() as f32;
                let cz: f32 = nb_verts
                    .iter()
                    .map(|&vi| step_mesh.vertices()[vi as usize].z)
                    .sum::<f32>()
                    / nb_verts.len() as f32;
                let nb_y = step_mesh.poly_surface_y(nb, cx, cz);
                if (nb_y - step_start.pos.y).abs() > 1.0 {
                    let (p_on_start, _) = step_mesh.closest_point_on_poly(
                        step_start.poly,
                        Vec3::new(cx, step_start.pos.y, cz),
                    );
                    let (p_on_nb, _) = step_mesh.closest_point_on_poly(nb, p_on_start);
                    if dist_sq_xz(p_on_start, p_on_nb) <= 1e-4
                        && (p_on_nb.y - p_on_start.y).abs() > 1.0
                    {
                        stepped_info = Some((p_on_nb, Vec3::new(cx, nb_y, cz)));
                        break;
                    }
                }
            }
        }
        let (stepped_end, nb_center) = stepped_info.expect("expected a >1.0 m stepped portal edge");
        assert!(
            segment_is_walkable_and_clear(
                &step_mesh,
                &[],
                step_start,
                stepped_end,
                true,
                &ag,
                &cfg_step,
            )
            .unwrap()
            .is_some(),
            "clear stepped portal riser must be accepted via on_neighbor_step"
        );
        let riser_blocker = ObstacleFootprint::from_pose(
            Vec3::new(stepped_end.x, stepped_end.y - 0.5, stepped_end.z),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 0.5, 0.5),
            true,
        );
        let raw_step_hit = raycast_nav(&step_mesh, step_start, stepped_end, ag.mask).unwrap();
        assert!(
            riser_blocker
                .blocked_interval_on_segment(step_start.pos, raw_step_hit.point, ag.radius)
                .is_none(),
            "riser_blocker must not intersect the horizontal base segment (non-vacuity proof)"
        );
        assert!(
            segment_is_walkable_and_clear(
                &step_mesh,
                &[riser_blocker],
                step_start,
                stepped_end,
                true,
                &ag,
                &cfg_step,
            )
            .unwrap()
            .is_none(),
            "blocking obstacle covering stepped riser must reject shortcut"
        );
        let mut riser_non_blocking = riser_blocker;
        riser_non_blocking.blocks_path = false;
        assert!(
            segment_is_walkable_and_clear(
                &step_mesh,
                &[riser_non_blocking],
                step_start,
                stepped_end,
                true,
                &ag,
                &cfg_step,
            )
            .unwrap()
            .is_some(),
            "non-blocking riser obstacle control must still pass"
        );

        // 2b. Mid-segment stepped portal (1 cm past the stepped edge onto the upper polygon):
        //     `hit.point == end` (endpoint riser check alone would NOT fire) and the diagonal
        //     3D chord `(step_start -> upper_step_end)` passes completely ABOVE `mid_riser_obs`,
        //     yet the vertical stepped riser at the portal edge passes straight through it.
        let into_nb = Vec3::new(
            nb_center.x - stepped_end.x,
            0.0,
            nb_center.z - stepped_end.z,
        );
        let into_len = (into_nb.x * into_nb.x + into_nb.z * into_nb.z).sqrt();
        let upper_step_end = Vec3::new(
            stepped_end.x + (into_nb.x / into_len) * 0.01,
            stepped_end.y,
            stepped_end.z + (into_nb.z / into_len) * 0.01,
        );
        let raw_upper_hit = raycast_nav(&step_mesh, step_start, upper_step_end, ag.mask).unwrap();
        assert!(!raw_upper_hit.hit_wall);
        assert_ne!(raw_upper_hit.poly, step_start.poly);
        assert!(
            (raw_upper_hit.point.y - upper_step_end.y).abs() < 1e-4,
            "1 cm past stepped edge must already sit on upper deck"
        );
        let mid_riser_obs = ObstacleFootprint::from_pose(
            Vec3::new(stepped_end.x, 0.65, stepped_end.z),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.2, 0.05, 0.2),
            true,
        );
        assert!(
            mid_riser_obs
                .blocked_interval_on_segment(step_start.pos, raw_upper_hit.point, ag.radius)
                .is_none(),
            "3D chord must pass clear of mid_riser_obs so test proves portal-riser walk caught it"
        );
        assert!(
            segment_is_walkable_and_clear(
                &step_mesh,
                &[mid_riser_obs],
                step_start,
                upper_step_end,
                true,
                &ag,
                &cfg_step,
            )
            .unwrap()
            .is_none(),
            "blocking obstacle on mid-segment stepped portal riser must reject shortcut"
        );
        let mut mid_riser_non_blocking = mid_riser_obs;
        mid_riser_non_blocking.blocks_path = false;
        assert!(
            segment_is_walkable_and_clear(
                &step_mesh,
                &[mid_riser_non_blocking],
                step_start,
                upper_step_end,
                true,
                &ag,
                &cfg_step,
            )
            .unwrap()
            .is_some(),
            "non-blocking mid-segment riser control must pass"
        );

        // 2c. Partial stepped-portal anchor (doorway next to solid wall between direct walkable
        //     neighbors): `poly 0` (`y = 0`) and `poly 1` (`y = 2.0`) share a reciprocal stepped
        //     portal ONLY on sub-edge `x = 4, z in [0, 2]`, while `x = 4, z in [2, 4]` is a solid
        //     wall (`neighbors = None`). Targeting `wall_end = (4.0, 2.0, 3.0)` sits on `poly 1`
        //     (`closest_point_on_poly(1, wall_end) == wall_end`), yet 1.0 m away from the shared
        //     portal edge `[0, 2]`: `on_neighbor_step` MUST reject jumping through the solid wall
        //     while accepting stepping up at the doorway `door_end = (4.0, 2.0, 1.0)`.
        let partial_portal_mesh = NavMesh::from_raw_parts(
            vec![
                // Lower poly 0 (`y = 0`): CCW with collinear split at `(4, 0, 2)`.
                Vec3::new(0.0, 0.0, 0.0), // 0
                Vec3::new(0.0, 0.0, 4.0), // 1
                Vec3::new(4.0, 0.0, 4.0), // 2
                Vec3::new(4.0, 0.0, 2.0), // 3
                Vec3::new(4.0, 0.0, 0.0), // 4
                // Upper poly 1 (`y = 2`): CCW with collinear split at `(4, 2, 2)`.
                Vec3::new(4.0, 2.0, 0.0), // 5
                Vec3::new(4.0, 2.0, 2.0), // 6
                Vec3::new(4.0, 2.0, 4.0), // 7
                Vec3::new(8.0, 2.0, 4.0), // 8
                Vec3::new(8.0, 2.0, 0.0), // 9
            ],
            vec![
                RawPolySpec {
                    verts: vec![0, 1, 2, 3, 4],
                    // Edge 2 `(4,4)->(4,2)` is a wall (`None`); edge 3 `(4,2)->(4,0)` is the portal.
                    neighbors: vec![None, None, None, Some(1), None],
                    area_mask: 1,
                    cost_mul: 1.0,
                },
                RawPolySpec {
                    verts: vec![5, 6, 7, 8, 9],
                    // Edge 0 `(4,0)->(4,2)` is the reciprocal portal; edge 1 `(4,2)->(4,4)` is a wall.
                    neighbors: vec![Some(0), None, None, None, None],
                    area_mask: 1,
                    cost_mul: 1.0,
                },
            ],
            1,
        )
        .unwrap();
        let cfg_oh = NavConfig {
            max_vertical_snap: 2.5,
            ..Default::default()
        };
        let wall_start =
            nearest_point(&partial_portal_mesh, Vec3::new(1.0, 0.0, 3.0), 0.5, ag.mask)
                .unwrap()
                .unwrap();
        let wall_end = Vec3::new(4.0, 2.0, 3.0);
        let raw_wall = raycast_nav(&partial_portal_mesh, wall_start, wall_end, ag.mask).unwrap();
        assert!(!raw_wall.hit_wall);
        assert_eq!(raw_wall.poly, 0);
        assert!(
            (raw_wall.point.y - wall_end.y).abs() > arrival_vert_tol(&cfg_oh, &ag),
            "wall_end must exceed arrival_vert_tol so on_neighbor_step runs"
        );
        assert!(
            partial_portal_mesh.polys()[raw_wall.poly as usize]
                .neighbors
                .contains(&Some(1)),
            "poly 1 must be a direct walkable neighbor of poly 0 (non-vacuity proof)"
        );
        let (clamped_wall_nb, _) = partial_portal_mesh.closest_point_on_poly(1, wall_end);
        assert!(
            dist_sq_xz(clamped_wall_nb, wall_end) <= 1e-4
                && (clamped_wall_nb.y - wall_end.y).abs() <= arrival_vert_tol(&cfg_oh, &ag),
            "wall_end must lie on neighbor poly 1 so only the portal-edge anchor can reject it"
        );
        assert!(
            segment_is_walkable_and_clear(
                &partial_portal_mesh,
                &[],
                wall_start,
                wall_end,
                true,
                &ag,
                &cfg_oh,
            )
            .unwrap()
            .is_none(),
            "solid-wall sub-edge away from shared stepped portal must NOT allow vertical jump"
        );
        let door_start =
            nearest_point(&partial_portal_mesh, Vec3::new(1.0, 0.0, 1.0), 0.5, ag.mask)
                .unwrap()
                .unwrap();
        let door_end = Vec3::new(4.0, 2.0, 1.0);
        assert!(
            segment_is_walkable_and_clear(
                &partial_portal_mesh,
                &[],
                door_start,
                door_end,
                true,
                &ag,
                &cfg_oh,
            )
            .unwrap()
            .is_some(),
            "positive control: stepped portal doorway sub-edge must be accepted"
        );

        // 3. `find_corner_clearance_target` & `collect_local_blocking_obstacles`:
        //    - strict-interior `next_wp` early-out (clears `local_obs`) vs `blocks_path = false`;
        //    - `local_obs` parity with 128 distant rotated clutter obstacles;
        //    - sound `M^-1` box AABB retention for large rotated grazing boxes (`1000 m`),
        //      scaled-axis boxes (`axis_x = 0.2`), and near-singular basis boxes;
        //    - exact `hit.point != end` riser parity on sub-`1e-4` vertical bands (bottom & top).
        let spur_verts: Vec<Vec3> = [
            (0.0, 0.0),
            (0.0, 6.0),
            (6.0, 6.0),
            (6.0, 0.0),
            (12.0, 6.0),
            (12.0, 0.0),
            (6.0, -6.0),
            (12.0, -6.0),
            (1.0, -5.0),
            (5.0, -5.0),
        ]
        .into_iter()
        .map(|(x, z)| Vec3::new(x, 0.0, z))
        .collect();
        let spur_mesh = NavMesh::from_polys(
            spur_verts,
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![5, 3, 2, 4]),
                PolyInput::new(vec![8, 0, 3, 9]),
                PolyInput::new(vec![6, 3, 5, 7]),
            ],
        )
        .unwrap();
        let corner_start = nearest_point(&spur_mesh, Vec3::new(6.2, 0.0, 0.02), 2.0, ag.mask)
            .unwrap()
            .unwrap();
        let leg = [
            Vec3::new(9.0, 0.0, 0.04),
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(4.5, 0.0, -4.0),
        ];
        let mut scratch = Vec::new();
        let goal_blocker = ObstacleFootprint::from_pose(
            leg[2],
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.4, 1.0, 0.4),
            true,
        );
        let mut goal_non_blocking = goal_blocker;
        goal_non_blocking.blocks_path = false;
        scratch.push(goal_non_blocking);
        assert!(
            find_corner_clearance_target(
                &spur_mesh,
                &[goal_blocker],
                &mut scratch,
                corner_start,
                leg,
                0.208,
                &ag,
                &NavConfig::default(),
            )
            .unwrap()
            .is_none(),
            "blocking obstacle covering next_wp must fail fast with Ok(None)"
        );
        assert!(
            scratch.is_empty(),
            "next_wp strict-interior early-out must clear local_obs scratch"
        );
        let baseline = find_corner_clearance_target(
            &spur_mesh,
            &[goal_non_blocking],
            &mut scratch,
            corner_start,
            leg,
            0.208,
            &ag,
            &NavConfig::default(),
        )
        .unwrap();
        let baseline_pt = baseline.expect("non-blocking control must find clearance");
        let baseline_np = nearest_point(&spur_mesh, baseline_pt, 2.0, ag.mask)
            .unwrap()
            .unwrap();
        let mut clutter = vec![goal_non_blocking];
        for i in 0..128_u32 {
            let x = 30.0 + (i % 16) as f32 * 4.0;
            let z = 30.0 + (i / 16) as f32 * 4.0;
            let kind = if i % 2 == 0 {
                ObstacleShape::Cylinder
            } else {
                ObstacleShape::Box
            };
            clutter.push(ObstacleFootprint::from_pose(
                Vec3::new(x, 0.0, z),
                scrim_math::spatial::quat_from_rotation_y(0.7),
                kind,
                Vec3::new(0.5, 1.0, 0.8),
                true,
            ));
        }
        let filtered = find_corner_clearance_target(
            &spur_mesh,
            &clutter,
            &mut scratch,
            corner_start,
            leg,
            0.208,
            &ag,
            &NavConfig::default(),
        )
        .unwrap();
        assert_eq!(filtered, baseline);
        assert!(
            scratch.is_empty(),
            "distant clutter must be filtered out of local_obs"
        );

        // 3b. Valid rotated `half_extents = (1000, 1, 1000)` box grazing `~100 µm` across
        //     `(baseline_pt, next_wp)` — verifies `conservative_bounds_f64` retains extreme
        //     large-extent rotated boxes without false culling (Test 3c proves `M^-1` beats naive
        //     bounds beyond `xz_pad`).
        let rot_big = scrim_math::spatial::quat_from_rotation_y(0.7);
        let probe_big = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            rot_big,
            ObstacleShape::Box,
            Vec3::new(1000.0, 1.0, 1000.0),
            true,
        );
        let mid_seg = Vec3::new(
            0.5 * (baseline_pt.x + leg[2].x),
            0.0,
            0.5 * (baseline_pt.z + leg[2].z),
        );
        let ux = probe_big.axis_x.x as f64;
        let uz = probe_big.axis_x.z as f64;
        let wx = probe_big.axis_z.x as f64;
        let wz = probe_big.axis_z.z as f64;
        let det = ux * wz - uz * wx;
        let sx = if wz / det >= 0.0 { 1.0_f64 } else { -1.0_f64 };
        let sz = if -uz / det >= 0.0 { 1.0_f64 } else { -1.0_f64 };
        let hx = 1000.0_f64;
        let hz = 1000.0_f64;
        // World offset from center to the box core's extreme +X corner `(sx*hx, sz*hz)`,
        // then offset by `r - 1e-4` along +X so `mid_seg` sits ~100 µm inside the rounded corner.
        let corner_dx = (wz * (sx * hx) - uz * (sz * hz)) / det + (ag.radius as f64 - 1e-4);
        let corner_dz = (-wx * (sx * hx) + ux * (sz * hz)) / det;
        let big_grazing = ObstacleFootprint::from_pose(
            Vec3::new(
                (mid_seg.x as f64 - corner_dx) as f32,
                0.0,
                (mid_seg.z as f64 - corner_dz) as f32,
            ),
            rot_big,
            ObstacleShape::Box,
            Vec3::new(1000.0, 1.0, 1000.0),
            true,
        );
        assert!(
            big_grazing
                .blocked_interval_on_segment(baseline_pt, leg[2], ag.radius)
                .is_some(),
            "large rotated box must actually graze (baseline_pt, next_wp)"
        );
        assert!(super::collect_local_blocking_obstacles(
            &[big_grazing],
            corner_start.pos,
            leg[1],
            leg[2],
            0.208,
            ag.radius,
            &mut scratch,
        ));
        assert_eq!(
            scratch.len(),
            1,
            "large rotated grazing box must be retained by sound M^-1 AABB filter"
        );

        // 3c. Scaled-axis (`axis_x = 0.2`, `axis_z = 1.0`) and near-singular boxes (`pub` fields):
        //     `center.x ≈ 1.92` puts naive `hypot(1, 1) + r + xz_pad ≈ 1.74` at `max_x ≈ 3.66 < 4.5`
        //     (so any naive bound drops it), while true `M^-1` x-extent `5*(1+r) = 6.6 m` reaches
        //     `baseline_pt` without covering `leg[2]` (`|dz| > 4.0 > 1.32`).
        let scaled_box = ObstacleFootprint {
            center: Vec3::new(baseline_pt.x - 4.0, 0.0, baseline_pt.z),
            half_extents: Vec3::new(1.0, 1.0, 1.0),
            axis_x: Vec3::new(0.2, 0.0, 0.0),
            axis_z: Vec3::new(0.0, 0.0, 1.0),
            min_y: -1.0,
            max_y: 1.0,
            bound_radius_xz: 0.0,
            kind: ObstacleShape::Box,
            blocks_path: true,
        };
        assert!(
            scaled_box
                .blocked_interval_on_segment(corner_start.pos, baseline_pt, ag.radius)
                .is_some(),
            "scaled-axis box must block baseline_pt (world x half-extent = 5*(1+r) = 6.6 m)"
        );
        assert!(super::collect_local_blocking_obstacles(
            &[scaled_box],
            corner_start.pos,
            leg[1],
            leg[2],
            0.208,
            ag.radius,
            &mut scratch,
        ));
        assert_eq!(
            scratch.len(),
            1,
            "scaled-axis box must be retained by M^-1 AABB bound"
        );
        let scaled_res = find_corner_clearance_target(
            &spur_mesh,
            &[scaled_box],
            &mut scratch,
            corner_start,
            leg,
            0.208,
            &ag,
            &NavConfig::default(),
        )
        .unwrap();
        assert_ne!(
            scaled_res,
            Some(baseline_pt),
            "find_corner_clearance_target must not pick baseline_pt blocked by scaled_box"
        );
        let near_singular_box = ObstacleFootprint {
            center: Vec3::new(500.0, 0.0, 500.0),
            half_extents: Vec3::new(1.0, 1.0, 1.0),
            axis_x: Vec3::new(1.0, 0.0, 0.0),
            axis_z: Vec3::new(1.0, 0.0, 1e-8),
            min_y: -1.0,
            max_y: 1.0,
            bound_radius_xz: 0.0,
            kind: ObstacleShape::Box,
            blocks_path: true,
        };
        assert!(super::collect_local_blocking_obstacles(
            &[near_singular_box],
            corner_start.pos,
            leg[1],
            leg[2],
            0.208,
            ag.radius,
            &mut scratch,
        ));
        assert_eq!(
            scratch.len(),
            1,
            "near-singular box basis must be unconditionally retained"
        );

        // 3d. Exact `hit.point != end` riser parity for sub-`1e-4` vertical bands (bottom & top):
        //     `mesh` sits at `y = 0.0`, while `next_wp.y = ±1e-5` lies strictly inside the
        //     obstacle's vertical band `(min_y - 0.5, max_y + 0.5)`. Both
        //     `segment_is_walkable_and_clear` and `find_corner_clearance_target` MUST reject.
        for (label, wp_y, min_y, max_y) in [
            ("bottom_sub_1e4", 1e-5_f32, 0.500_005_f32, 1.5_f32),
            ("top_sub_1e4", -1e-5_f32, -1.5_f32, -0.500_005_f32),
        ] {
            let next_wp_sub = Vec3::new(leg[2].x, wp_y, leg[2].z);
            let sub_obs = ObstacleFootprint {
                center: Vec3::new(leg[2].x, 0.5 * (min_y + max_y), leg[2].z),
                half_extents: Vec3::new(0.4, 0.5 * (max_y - min_y), 0.4),
                axis_x: Vec3::X,
                axis_z: Vec3::Z,
                min_y,
                max_y,
                bound_radius_xz: 0.0,
                kind: ObstacleShape::Cylinder,
                blocks_path: true,
            };
            assert!(
                segment_is_walkable_and_clear(
                    &spur_mesh,
                    &[sub_obs],
                    baseline_np,
                    next_wp_sub,
                    false,
                    &ag,
                    &NavConfig::default(),
                )
                .unwrap()
                .is_some(),
                "{label}: surface-only check_end_deck=false must clear sub_obs (proves only endpoint riser caught it)"
            );
            assert!(
                segment_is_walkable_and_clear(
                    &spur_mesh,
                    &[sub_obs],
                    baseline_np,
                    next_wp_sub,
                    true,
                    &ag,
                    &NavConfig::default(),
                )
                .unwrap()
                .is_none(),
                "{label}: segment_is_walkable_and_clear must reject sub-1e-4 endpoint band"
            );
            assert!(
                find_corner_clearance_target(
                    &spur_mesh,
                    &[sub_obs],
                    &mut scratch,
                    corner_start,
                    [leg[0], leg[1], next_wp_sub],
                    0.208,
                    &ag,
                    &NavConfig::default(),
                )
                .unwrap()
                .is_none(),
                "{label}: find_corner_clearance_target must match segment_is_walkable_and_clear"
            );
            let mut sub_non_blocking = sub_obs;
            sub_non_blocking.blocks_path = false;
            assert!(
                segment_is_walkable_and_clear(
                    &spur_mesh,
                    &[sub_non_blocking],
                    baseline_np,
                    next_wp_sub,
                    true,
                    &ag,
                    &NavConfig::default(),
                )
                .unwrap()
                .is_some(),
                "{label}: non-blocking control must pass"
            );
        }

        // 3e. Sub-millimeter `0.5 mm` L-bend junction (`out_len = 0.05 m`, so `max_off * 0.125 =
        //     2.81 mm` and EVERY rung >= `0.002 m` misses the `0.5 mm × 0.5 mm` junction square
        //     `[-0.0005, 0] × [0, 0.0005]`): proves the `0.0004 m` rung is uniquely required.
        let sub_mm_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-0.0005, 0.0, 0.0),    // 0: junction SW
                Vec3::new(-0.0005, 0.0, 0.0005), // 1: junction NW
                Vec3::new(0.2, 0.0, 0.0005),     // 2: east arm NE
                Vec3::new(0.2, 0.0, 0.0),        // 3: east arm SE
                Vec3::new(0.0, 0.0, 0.0),        // 4: inner reflex corner wp
                Vec3::new(-0.0005, 0.0, -0.2),   // 5: south arm SW
                Vec3::new(0.0, 0.0, -0.2),       // 6: south arm SE
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3, 4]), // 0: east arm + 0.5 mm junction
                PolyInput::new(vec![5, 0, 4, 6]),    // 1: south arm sharing 0.5 mm portal `0-4`
            ],
        )
        .unwrap();
        let sub_mm_start = nearest_point(&sub_mm_mesh, Vec3::new(0.05, 0.0, 0.00025), 0.5, ag.mask)
            .unwrap()
            .unwrap();
        let sub_mm_leg = [
            Vec3::new(0.15, 0.0, 0.00025),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(-0.00025, 0.0, -0.05),
        ];
        let sub_mm_pt = find_corner_clearance_target(
            &sub_mm_mesh,
            &[],
            &mut scratch,
            sub_mm_start,
            sub_mm_leg,
            0.208,
            &ag,
            &NavConfig::default(),
        )
        .unwrap()
        .expect("0.0004 m sub-mm rung must find clearance inside 0.5 mm L-bend junction");
        assert!(
            sub_mm_pt.x >= -0.0005 - 1e-6
                && sub_mm_pt.x <= 1e-6
                && sub_mm_pt.z >= -1e-6
                && sub_mm_pt.z <= 0.0005 + 1e-6
                && (sub_mm_pt.x * sub_mm_pt.x + sub_mm_pt.z * sub_mm_pt.z).sqrt() <= 0.0005,
            "sub-mm clearance must lie inside 0.5 mm junction at offset <= 0.5 mm, got {sub_mm_pt:?}"
        );

        // 4. `braking_approach_speed` guarantees >= 1 ULP/tick progress near MAX_NAV_COORD
        //    so blocked corners with no clearance target never freeze at large coordinates.
        let dt_60 = 1.0_f32 / 60.0_f32;
        let wp_far = Vec3::new(100_000.0, 0.0, 100_000.0);
        let two_ulps = 2.0 * (wp_far.x - wp_far.x.next_down());
        let pos_far = Vec3::new(wp_far.x - two_ulps, 0.0, wp_far.z);
        for accel in [0.1_f32, 1.0_f32] {
            let spd = braking_approach_speed(pos_far, wp_far, two_ulps, 5.0, accel, dt_60);
            let next_x = pos_far.x + spd * dt_60;
            assert!(
                next_x > pos_far.x,
                "accel={accel}: large-coord braking stalled bit-identically at {pos_far:?}"
            );
        }
    }
}
