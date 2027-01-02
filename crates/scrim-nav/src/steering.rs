//! Deterministic `nav::step` ECS system: budgeted A* replanning, waypoint following,
//! reciprocal predictive local avoidance, dynamic obstacle avoidance, surface-clamped
//! integration, and true post-step overlap telemetry.

mod lanes;
use lanes::{ObstacleView, Obstacles};

use std::collections::BTreeSet;

use scrim_core::{Ctx, Entity, Error, Transform};
use scrim_math::dmath;
use scrim_math::glam::Vec3;
use scrim_math::hash::Fnv1a64;

use crate::mesh::{NavMesh, NavPoint, try_normalize_xz, vec3_len_sq};
use crate::nav_err;
use crate::query::{
    ObstacleFootprint, PathQuery, PathStatus, SurfaceLeg, clamp_xz_length, dist_sq_xz,
    find_path_with_diagnostics, move_along_surface, move_along_surface_traced, nearest_point,
    raycast_nav, raycast_nav_checked, segments_intersect_xz_exact,
};
use crate::trace::{NavUnreachableSample, NavUnreachableTrace};
use crate::types::{
    MAX_AGENT_PATH_LEN, MAX_NAV_COORD, NavAgent, NavAgentStatus, NavConfig, NavEvent, NavEventKind,
    NavObstacle, NavTelemetry, ObstacleShape, obstacle_filter_matches, validate_nav_transform,
    vec3_in_range,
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

#[inline]
fn step_f32_toward(v: f32, dir: f32) -> f32 {
    let out = if dir > 0.0 {
        dmath::min(v.next_up(), MAX_NAV_COORD)
    } else if dir < 0.0 {
        dmath::max(v.next_down(), -MAX_NAV_COORD)
    } else {
        v
    };
    if out == 0.0 { 0.0 } else { out }
}

/// Computes a representable `f32` XZ target clear of `obs.push_out_xz(_, radius)` starting from
/// `cur_pos` given initial penetration `(n, pen)`.
///
/// Returns `clamp_nav_pos(cur_pos + n * pen)` unchanged whenever that point already satisfies
/// `obs.push_out_xz(_, radius).is_none()` (preserving bit-exact parity on already-clear steps).
/// Only when `f32` rounding leaves the point strictly inside `obs`'s open interior does this
/// advance outward by minimal representable `f32` steps (exact residual first, then smaller
/// single-axis step, larger single-axis step, then diagonal step) so coordinates of any
/// magnitude up to `MAX_NAV_COORD` — including mixed-magnitude `(1.0, 99_990.0)` — clear the
/// exact boundary predicate accepted by `find_path`.
fn push_out_target_clear(
    obs: &ObstacleFootprint,
    cur_pos: Vec3,
    radius: f32,
    n: Vec3,
    pen: f32,
) -> Vec3 {
    let mut desired = clamp_nav_pos(Vec3::new(
        cur_pos.x + n.x * pen,
        cur_pos.y,
        cur_pos.z + n.z * pen,
    ));
    let Some(mut cur_push) = obs.push_out_xz(desired, radius) else {
        return desired;
    };
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
    for iter in 0..8 {
        let (rn, rpen) = cur_push;
        let direct = clamp_nav_pos(Vec3::new(
            canon(desired.x + rn.x * rpen),
            desired.y,
            canon(desired.z + rn.z * rpen),
        ));
        if direct != desired && obs.push_out_xz(direct, radius).is_none() {
            return direct;
        }
        let base = if direct != desired { direct } else { desired };
        let ux = step_f32_toward(base.x, rn.x);
        let uz = step_f32_toward(base.z, rn.z);
        let dx_abs = (ux - base.x).abs();
        let dz_abs = (uz - base.z).abs();
        let cand_x = Vec3::new(ux, base.y, canon(base.z));
        let cand_z = Vec3::new(canon(base.x), base.y, uz);
        let both = Vec3::new(ux, base.y, uz);
        // Try the smaller non-zero single-axis step first to avoid jumping a large-coordinate
        // axis when a small-coordinate axis already clears, then the other axis, then diagonal.
        let (first_axis, second_axis) = if dx_abs > 0.0 && (dz_abs == 0.0 || dx_abs <= dz_abs) {
            (cand_x, cand_z)
        } else {
            (cand_z, cand_x)
        };
        for cand in [first_axis, second_axis, both] {
            if cand != desired && obs.push_out_xz(cand, radius).is_none() {
                return cand;
            }
        }
        let next = if both != desired {
            both
        } else if second_axis != desired {
            second_axis
        } else if first_axis != desired {
            first_axis
        } else {
            break;
        };
        desired = next;
        if iter + 1 < 8 {
            cur_push = match obs.push_out_xz(desired, radius) {
                None => return desired,
                Some(p) => p,
            };
        }
    }
    desired
}

/// Evaluates `cand` strictly on the connected walkable navmesh surface reachable from `start`
/// along straight XZ segment `[start.pos, cand]` without invoking `move_along_surface`'s
/// `1e-5 m` minimum-step cutoff.
///
/// Succeeds iff `start.poly` is walkable and either `cand` lies inside `start.poly` under exact
/// `is_in_poly_xz_exact`, or a portal traversal crosses only passable shared portal edges
/// intersecting `[start.pos, cand]` into a walkable polygon containing `cand` (using a
/// zero-allocation 16-poly stack fast path and falling back to an `O(K log K)` `BTreeSet`
/// visited set only on `> 16`-poly high-valence vertex fans; closed-endpoint intersection permits
/// straight micro-steps through a connected shared vertex). Never crosses walls, chasms, masked
/// polygons, or disconnected floors/decks.
fn try_connected_surface_point(
    mesh: &NavMesh,
    start: NavPoint,
    cand: Vec3,
    area_mask: u32,
) -> Option<NavPoint> {
    if !cand.is_finite() {
        return None;
    }
    let polys = mesh.polys();
    let start_poly = polys.get(start.poly as usize)?;
    if (start_poly.area_mask & area_mask) == 0 {
        return None;
    }
    let cx = cand.x as f64;
    let cz = cand.z as f64;
    let finish = |poly_idx: u32| -> NavPoint {
        let surf_y = mesh.poly_surface_y(poly_idx, cand.x, cand.z);
        let (clamped, _) = mesh.closest_point_on_poly(poly_idx, Vec3::new(cand.x, surf_y, cand.z));
        NavPoint {
            pos: clamped,
            poly: poly_idx,
            dist_sq: 0.0,
        }
    };
    if mesh.is_in_poly_xz_exact(start.poly, cx, cz) {
        return Some(finish(start.poly));
    }

    let verts = mesh.vertices();
    let p0 = [start.pos.x as f64, start.pos.z as f64];
    let p1 = [cx, cz];
    let mut visited_stack = [u32::MAX; 16];
    let mut queue_stack = [0u32; 16];
    visited_stack[0] = start.poly;
    queue_stack[0] = start.poly;
    let mut stack_len = 1usize;
    let mut head = 0usize;
    let mut overflow_visited: Option<BTreeSet<u32>> = None;
    let mut overflow_queue: Option<Vec<u32>> = None;

    loop {
        let cur_idx = if let Some(ref q) = overflow_queue {
            if head >= q.len() {
                break;
            }
            q[head]
        } else {
            if head >= stack_len {
                break;
            }
            queue_stack[head]
        };
        head += 1;
        let poly = &polys[cur_idx as usize];
        let n = poly.verts.len();
        for ei in 0..n {
            let Some(nb) = poly.neighbors[ei] else {
                continue;
            };
            if (polys[nb as usize].area_mask & area_mask) == 0 {
                continue;
            }
            let already_seen = if let Some(ref v) = overflow_visited {
                v.contains(&nb)
            } else {
                visited_stack[..stack_len].contains(&nb)
            };
            if already_seen {
                continue;
            }
            let va = verts[poly.verts[ei] as usize];
            let vb = verts[poly.verts[(ei + 1) % n] as usize];
            if !segments_intersect_xz_exact(
                p0,
                p1,
                [va.x as f64, va.z as f64],
                [vb.x as f64, vb.z as f64],
            ) {
                continue;
            }
            if mesh.is_in_poly_xz_exact(nb, cx, cz) {
                return Some(finish(nb));
            }
            if let (Some(v), Some(q)) = (&mut overflow_visited, &mut overflow_queue) {
                v.insert(nb);
                q.push(nb);
            } else if stack_len < visited_stack.len() {
                visited_stack[stack_len] = nb;
                queue_stack[stack_len] = nb;
                stack_len += 1;
            } else {
                let mut v = BTreeSet::new();
                v.extend(visited_stack[..stack_len].iter().copied());
                v.insert(nb);
                let mut q = Vec::with_capacity(stack_len * 2);
                q.extend_from_slice(&queue_stack[..stack_len]);
                q.push(nb);
                overflow_visited = Some(v);
                overflow_queue = Some(q);
            }
        }
    }
    None
}

/// Evaluates `cand` on the connected surface near a blocking wall edge whose outward normal is
/// `out_n`, falling back to a 1-ULP inward step along `-out_n` so `0.5 ULP` rounding along
/// oblique/diagonal wall edges never rejects a valid on-edge escape point.
#[inline]
fn try_wall_edge_surface_point(
    mesh: &NavMesh,
    anchor: NavPoint,
    cand: Vec3,
    out_n: Vec3,
    area_mask: u32,
) -> Option<NavPoint> {
    if let Some(np) = try_connected_surface_point(mesh, anchor, cand, area_mask) {
        return Some(np);
    }
    let nudged = Vec3::new(
        step_f32_toward(cand.x, -out_n.x),
        cand.y,
        step_f32_toward(cand.z, -out_n.z),
    );
    if nudged != cand {
        return try_connected_surface_point(mesh, anchor, nudged, area_mask);
    }
    None
}

/// Returns the distance along a sloped edge (`dir_y = dy / ds`) to reach the minimal
/// representable `f32` strictly outside an obstacle's closed vertical band
/// `[y_lo_band, y_hi_band]`, or `None` if already outside, moving away, or if clearing vertically
/// would exceed `±MAX_NAV_COORD`.
#[inline]
fn vertical_band_exit_s(y_cur: f64, y_lo_band: f64, y_hi_band: f64, dir_y: f64) -> Option<f64> {
    if dir_y > 0.0 && y_cur <= y_hi_band {
        let mut y_target = y_hi_band as f32;
        if (y_target as f64) <= y_hi_band {
            y_target = y_target.next_up();
        }
        if y_target.is_finite() && y_target <= MAX_NAV_COORD {
            return Some(((y_target as f64) - y_cur) / dir_y);
        }
    } else if dir_y < 0.0 && y_cur >= y_lo_band {
        let mut y_target = y_lo_band as f32;
        if (y_target as f64) >= y_lo_band {
            y_target = y_target.next_down();
        }
        if y_target.is_finite() && y_target >= -MAX_NAV_COORD {
            return Some((y_cur - (y_target as f64)) / (-dir_y));
        }
    }
    None
}

/// Attempts a bounded single-step tangent escape along any blocking boundary edge of
/// `base_np.poly` that `obs`'s outward normal pushes into obliquely.
///
/// Parameterizes the blocking wall edge `[va, vb]` in `f64` (eliminating stacked `f32` drift off
/// shallow non-45° diagonal walls and large-coordinate `slide_end` collapse), uses
/// `obs.blocked_interval_on_segment` to jump straight to the exact obstacle exit along the
/// outward-aligned tangent direction `sign(rn · t)` (intentionally avoiding reversing toward the
/// obstacle center around a tight corner, and avoiding `move_along_surface`'s `1e-4 m` inward
/// wall pullback or `1e-5 m` early-out), and verifies the landed point via
/// `try_wall_edge_surface_point` + `obs.push_out_xz`. Returns `Some(clear_np)` only when a
/// strictly clear connected-surface point is reached, so head-on pins and genuinely sealed pockets
/// return `None` with zero drift.
fn try_wall_tangent_escape(
    mesh: &NavMesh,
    base_np: NavPoint,
    area_mask: u32,
    obs: &ObstacleFootprint,
    radius: f32,
) -> Option<NavPoint> {
    let (rn, rpen) = obs.push_out_xz(base_np.pos, radius)?;
    let polys = mesh.polys();
    let poly = polys.get(base_np.poly as usize)?;
    if (poly.area_mask & area_mask) == 0 {
        return None;
    }
    let verts = mesh.vertices();
    let n = poly.verts.len();
    let mut best_clear: Option<(f32, NavPoint)> = None;

    // Derive bounding radius directly from `half_extents` rather than trusting cached fields.
    let obs_bound_r = match obs.kind {
        ObstacleShape::Cylinder => dmath::max_f64(obs.half_extents.x as f64, 0.0),
        ObstacleShape::Box => {
            let hx = dmath::max_f64(obs.half_extents.x as f64, 0.0);
            let hz = dmath::max_f64(obs.half_extents.z as f64, 0.0);
            (hx * hx + hz * hz).sqrt()
        }
    };
    let bx = base_np.pos.x as f64;
    let bz = base_np.pos.z as f64;
    let base_ulp = dmath::max_f64(
        (base_np.pos.x.next_up() - base_np.pos.x).abs() as f64,
        (base_np.pos.z.next_up() - base_np.pos.z).abs() as f64,
    );
    let near_wall_tol = dmath::max_f64(dmath::max_f64((rpen as f64) * 1.5, 2e-4), base_ulp * 2.0);
    let max_coord_f64 = MAX_NAV_COORD as f64;
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };

    for ei in 0..n {
        let is_blocking = match poly.neighbors[ei] {
            None => true,
            Some(nb) => (polys[nb as usize].area_mask & area_mask) == 0,
        };
        if !is_blocking {
            continue;
        }
        let va = verts[poly.verts[ei] as usize];
        let vb = verts[poly.verts[(ei + 1) % n] as usize];
        let va_x = va.x as f64;
        let va_z = va.z as f64;
        let ex = vb.x as f64 - va_x;
        let ez = vb.z as f64 - va_z;
        let e_len_sq = ex * ex + ez * ez;
        let e_len = e_len_sq.sqrt();
        if e_len <= 1e-9 {
            continue;
        }
        let tx = ex / e_len;
        let tz = ez / e_len;
        let out_nx = -tz;
        let out_nz = tx;
        let out_n = Vec3::new(out_nx as f32, 0.0, out_nz as f32);
        let push_into_wall = out_nx * (rn.x as f64) + out_nz * (rn.z as f64);
        if push_into_wall <= 1e-6 {
            continue;
        }
        // Only engage wall-tangent escape for walls actually near `base_np.pos` along the push ray.
        let inward_dist = (va_x - bx) * out_nx + (va_z - bz) * out_nz;
        let wall_inward_tol = dmath::min_f64(
            near_wall_tol,
            (rpen as f64) * push_into_wall + dmath::max_f64(2e-4, base_ulp * 2.0),
        );
        if inward_dist > wall_inward_tol {
            continue;
        }
        let dot_t = (rn.x as f64) * tx + (rn.z as f64) * tz;
        if dot_t.abs() <= 1e-6 {
            // Strictly perpendicular wall pin: no oblique escape direction.
            continue;
        }
        let (dir_x, dir_z) = if dot_t > 0.0 { (tx, tz) } else { (-tx, -tz) };

        // Project `base_np.pos` outward onto the blocking wall edge `[va, vb]` in `f64` when
        // strictly closer to the edge, locking the slide line onto `va -> vb` whenever anchored
        // on the wall so single-cast `f32` probes stay within <= 0.5 ULP of arbitrary slopes.
        let u_raw = ((bx - va_x) * ex + (bz - va_z) * ez) / e_len_sq;
        let u_clamped = dmath::clamp_f64(u_raw, 0.0, 1.0);
        let proj_x64 = va_x + ex * u_clamped;
        let proj_z64 = va_z + ez * u_clamped;
        // Require the *finite* blocking edge `[va, vb]` (not merely its infinite line) to lie
        // within `near_wall_tol` of `base_np.pos` so collinear passable portals never hijack a
        // distant blocking edge or teleport onto its far endpoint.
        let seg_dx = bx - proj_x64;
        let seg_dz = bz - proj_z64;
        if seg_dx * seg_dx + seg_dz * seg_dz > near_wall_tol * near_wall_tol {
            continue;
        }
        let span_tol = dmath::max_f64(1e-6, base_ulp) / e_len;
        let on_edge_span = u_raw >= -span_tol && u_raw <= 1.0 + span_tol;
        let mut anchor_np = base_np;
        let mut anchor_pen = rpen;
        let mut line_x0 = bx;
        let mut line_z0 = bz;
        let mut on_wall_line = false;
        if inward_dist > 0.0 && on_edge_span {
            let proj = Vec3::new(
                canon(proj_x64 as f32),
                base_np.pos.y,
                canon(proj_z64 as f32),
            );
            if let Some(proj_np) =
                try_wall_edge_surface_point(mesh, base_np, proj, out_n, area_mask)
            {
                match obs.push_out_xz(proj_np.pos, radius) {
                    None => {
                        let d2 = dist_sq_xz(base_np.pos, proj_np.pos);
                        if best_clear.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
                            best_clear = Some((d2, proj_np));
                        }
                        continue;
                    }
                    Some((_, p)) if p <= rpen => {
                        anchor_np = proj_np;
                        anchor_pen = p;
                        line_x0 = proj_x64;
                        line_z0 = proj_z64;
                        on_wall_line = true;
                    }
                    Some(_) => {}
                }
            }
        } else if inward_dist.abs() <= dmath::max_f64(1e-6, base_ulp) && on_edge_span {
            line_x0 = va_x + ex * u_clamped;
            line_z0 = va_z + ez * u_clamped;
            on_wall_line = true;
        }

        let ax_ulp =
            (step_f32_toward(anchor_np.pos.x, dir_x as f32) - anchor_np.pos.x).abs() as f64;
        let az_ulp =
            (step_f32_toward(anchor_np.pos.z, dir_z as f32) - anchor_np.pos.z).abs() as f64;
        let anchor_ulp = dmath::max_f64(ax_ulp, az_ulp);

        let r_eff = obs_bound_r + dmath::max_f64(radius as f64, 0.0);
        let p_eff = dmath::max_f64(anchor_pen as f64, 0.0);
        let sin_t = dot_t.abs();
        let chord_cap = (2.0 * r_eff * p_eff).sqrt();
        let face_cap = p_eff / sin_t;
        let raw_cap = dmath::min_f64(
            dmath::max_f64(chord_cap, face_cap) * 1.25 + 1e-4,
            dmath::max_f64(p_eff * 8.0, 2.0 * r_eff) + 1.0,
        );
        // Floor `slide_cap` to at least `4 * anchor_ulp` so large-coordinate diagonal walls
        // (e.g. `99_990.0` where `ULP = 7.8e-3 m`) never collapse `slide_end == anchor_np.pos`.
        let slide_cap = dmath::max_f64(raw_cap, anchor_ulp * 4.0);

        let v_end = if dot_t > 0.0 { vb } else { va };
        let end_ulp = dmath::max_f64(
            anchor_ulp,
            dmath::max_f64(
                (v_end.x.next_up() - v_end.x).abs() as f64,
                (v_end.z.next_up() - v_end.z).abs() as f64,
            ),
        );
        let edge_rem = dmath::max_f64(
            ((v_end.x as f64) - line_x0) * dir_x + ((v_end.z as f64) - line_z0) * dir_z,
            0.0,
        );
        let ey = (vb.y as f64) - (va.y as f64);
        let dir_y = if dot_t > 0.0 { ey / e_len } else { -ey / e_len };

        let end_x64 = dmath::clamp_f64(line_x0 + dir_x * slide_cap, -max_coord_f64, max_coord_f64);
        let end_z64 = dmath::clamp_f64(line_z0 + dir_z * slide_cap, -max_coord_f64, max_coord_f64);
        let slide_end = Vec3::new(
            canon(end_x64 as f32),
            anchor_np.pos.y,
            canon(end_z64 as f32),
        );

        // On sloped blocking edges (`dir_y != 0.0`) when anchored on the edge span `[va, vb]`,
        // first test the finite edge segment up to `min(slide_cap, edge_rem)` with its true linear
        // elevation so vertical-band exits (`y > obs.max_y + 0.5` or `y < obs.min_y - 0.5`) stop
        // right at the vertical clearance point instead of overshooting to the horizontal XZ rim
        // (or past a tight corner). If the obstacle still covers the entire finite edge, fall back
        // to the flat XZ segment so portal-split walls continuing onto flat neighbors still clear
        // horizontally.
        let s_exit_edge = if dir_y != 0.0 && edge_rem > 0.0 && on_edge_span {
            let s_edge = dmath::min_f64(slide_cap, edge_rem);
            let edge_end = if s_edge == edge_rem && on_wall_line {
                Vec3::new(canon(v_end.x), v_end.y, canon(v_end.z))
            } else {
                let ex_e =
                    dmath::clamp_f64(line_x0 + dir_x * s_edge, -max_coord_f64, max_coord_f64);
                let ez_e =
                    dmath::clamp_f64(line_z0 + dir_z * s_edge, -max_coord_f64, max_coord_f64);
                let ey_e = dmath::clamp_f64(
                    (anchor_np.pos.y as f64) + dir_y * s_edge,
                    -max_coord_f64,
                    max_coord_f64,
                );
                Vec3::new(canon(ex_e as f32), ey_e as f32, canon(ez_e as f32))
            };
            let seg_edge_s =
                (edge_end.x as f64 - line_x0) * dir_x + (edge_end.z as f64 - line_z0) * dir_z;
            match obs.blocked_interval_on_segment(anchor_np.pos, edge_end, radius) {
                Some((_, t1_y)) if t1_y < 1.0 => {
                    Some(dmath::max_f64(seg_edge_s * (t1_y as f64), 0.0))
                }
                None => Some(0.0),
                Some(_) => {
                    // `round_interval_outward_f32` can widen `t1_f64 < 1.0` up to `1.0_f32` even
                    // when `edge_end` itself is already clear of `obs`'s vertical band.
                    if obs.push_out_xz(edge_end, radius).is_none() {
                        Some(dmath::max_f64(seg_edge_s, 0.0))
                    } else {
                        None
                    }
                }
            }
        } else {
            None
        };

        let seg_s = (slide_end.x as f64 - line_x0) * dir_x + (slide_end.z as f64 - line_z0) * dir_z;
        let s_exit = if let Some(s_e) = s_exit_edge {
            s_e
        } else {
            match obs.blocked_interval_on_segment(anchor_np.pos, slide_end, radius) {
                Some((_, t1)) if t1 < 1.0 => dmath::max_f64(seg_s * (t1 as f64), 0.0),
                None => 0.0,
                Some(_) => continue,
            }
        };

        let dom_dir = dmath::max_f64(dir_x.abs(), dir_z.abs());
        let s_max = slide_cap * 2.0 + anchor_ulp * 16.0;
        let y_lo_band = (obs.min_y as f64) - 0.5;
        let y_hi_band = (obs.max_y as f64) + 0.5;
        let mut s_cand = s_exit;
        let mut step_scale = 1.0_f64;
        let mut last_surface = anchor_np;
        for _ in 0..12 {
            let cx =
                dmath::clamp_f64(line_x0 + dir_x * s_cand, -max_coord_f64, max_coord_f64) as f32;
            let cz =
                dmath::clamp_f64(line_z0 + dir_z * s_cand, -max_coord_f64, max_coord_f64) as f32;
            let cand = Vec3::new(canon(cx), anchor_np.pos.y, canon(cz));
            let (cur_n, cur_pen, stuck_on_surface) = if let Some(stepped) =
                try_wall_edge_surface_point(mesh, anchor_np, cand, out_n, area_mask)
            {
                match obs.push_out_xz(stepped.pos, radius) {
                    None => {
                        let d2 = dist_sq_xz(base_np.pos, stepped.pos);
                        if best_clear.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
                            best_clear = Some((d2, stepped));
                        }
                        break;
                    }
                    Some((n_i, p_i)) => {
                        let progressed = ((stepped.pos.x as f64) - (last_surface.pos.x as f64))
                            * dir_x
                            + ((stepped.pos.z as f64) - (last_surface.pos.z as f64)) * dir_z
                            > 0.0;
                        if !progressed {
                            step_scale = dmath::min_f64(step_scale * 2.0, 512.0);
                            (n_i, p_i, true)
                        } else {
                            last_surface = stepped;
                            step_scale = 1.0;
                            (n_i, p_i, false)
                        }
                    }
                }
            } else {
                // If `s_exit` or a quantized step overshot the finite blocking edge `[va, vb]`
                // past `v_end`, probe `v_end` once before abandoning this edge so clear corner
                // vertices are not missed.
                if edge_rem > 0.0 && s_cand + end_ulp >= edge_rem {
                    let v_end_cand = Vec3::new(canon(v_end.x), v_end.y, canon(v_end.z));
                    if let Some(stepped) =
                        try_wall_edge_surface_point(mesh, anchor_np, v_end_cand, out_n, area_mask)
                        && obs.push_out_xz(stepped.pos, radius).is_none()
                    {
                        let d2 = dist_sq_xz(base_np.pos, stepped.pos);
                        if best_clear.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
                            best_clear = Some((d2, stepped));
                        }
                    }
                }
                break;
            };

            let x_ulp = (step_f32_toward(cand.x, dir_x as f32) - cand.x).abs() as f64;
            let z_ulp = (step_f32_toward(cand.z, dir_z as f32) - cand.z).abs() as f64;
            let xz_step = dmath::max_f64(x_ulp, z_ulp) / dom_dir;
            // Incorporate remaining tangent exit distance so origin-crossing `cand ≈ 0.0` (where
            // `x_ulp` is `1.4e-45`) clears residual overlap directly instead of stalling.
            let cur_dot_t = ((cur_n.x as f64) * dir_x + (cur_n.z as f64) * dir_z).abs();
            let mut pen_step = if cur_pen > 0.0 {
                let cp = cur_pen as f64;
                let flat = cp / dmath::max_f64(cur_dot_t, 1e-3);
                let est = match obs.kind {
                    ObstacleShape::Cylinder => dmath::min_f64(flat, (2.0 * r_eff * cp).sqrt()),
                    ObstacleShape::Box => flat,
                };
                dmath::min_f64(est, slide_cap)
            } else {
                0.0
            };
            // On a sloped edge span approaching `obs`'s closed vertical exit band `[y_lo_band,
            // y_hi_band]`, cap `pen_step` to the distance needed to reach the minimal representable
            // `f32` strictly outside the band (unless that target exceeds `±MAX_NAV_COORD`, where
            // only horizontal escape is possible).
            let last_u = (((last_surface.pos.x as f64) - va_x) * ex
                + ((last_surface.pos.z as f64) - va_z) * ez)
                / e_len_sq;
            let last_on_edge_span = last_surface.poly == base_np.poly
                && last_u >= -span_tol
                && last_u <= 1.0 + span_tol;
            if last_on_edge_span
                && let Some(y_exit_s) =
                    vertical_band_exit_s(last_surface.pos.y as f64, y_lo_band, y_hi_band, dir_y)
            {
                pen_step = dmath::min_f64(pen_step, y_exit_s);
            }
            // Escalate to `y_ulp * 0.5` on sloped polygons only after `closest_point_on_poly`
            // quantized a probe back onto or behind `last_surface.pos`, avoiding jumps past tight
            // corners on nearly-flat high-elevation quads.
            let slope_y_step = if stuck_on_surface
                && polys
                    .get(last_surface.poly as usize)
                    .is_some_and(|p| p.aabb_min.y != p.aabb_max.y)
            {
                let y_ulp = if dir_y < 0.0 {
                    (last_surface.pos.y - last_surface.pos.y.next_down()).abs()
                } else {
                    (last_surface.pos.y.next_up() - last_surface.pos.y).abs()
                };
                (y_ulp as f64) * 0.5
            } else {
                0.0
            };
            let base_step = dmath::max_f64(dmath::max_f64(xz_step, pen_step), slope_y_step);
            let s_next = s_cand + base_step * step_scale;
            let s_next = if s_next == s_cand {
                s_cand.next_up()
            } else {
                s_next
            };
            if !s_next.is_finite() || s_next > s_max {
                break;
            }
            s_cand = s_next;
        }
    }

    best_clear.map(|(_, np)| np)
}

/// Moves `np` toward `desired` strictly along the connected walkable surface while ensuring
/// sub-`1e-5 m` micro-steps, oblique boundary-wall grazing, and sloped-polygon barycentric
/// rounding cannot trap the landed position inside `obs` when adjacent connected surface
/// clearance exists along the push normal or blocking wall tangent.
fn move_along_surface_for_push_out(
    mesh: &NavMesh,
    np: NavPoint,
    desired: Vec3,
    area_mask: u32,
    obs: &ObstacleFootprint,
    radius: f32,
    start_pen: f32,
) -> Result<NavPoint, Error> {
    let landed = move_along_surface(mesh, np, desired, area_mask)?;
    let Some((_, landed_pen)) = obs.push_out_xz(landed.pos, radius) else {
        return Ok(landed);
    };

    // Never commit a fallback move that deepens overlap relative to `np`.
    // When `move_along_surface`'s `1e-4 m` wall pullback or sloped-polygon clamping pushed deeper
    // into `obs` than `np` itself, keep `np` as both the non-regressing fallback and the recovery
    // seed so flush-wall oblique pushes escape cleanly on tick 1 and pinned pockets never deepen.
    let (mut best_return, mut best_pen) = if landed_pen >= start_pen {
        (np, start_pen)
    } else {
        (landed, landed_pen)
    };
    let mut seed_np = best_return;

    // 1) Bypass `move_along_surface`'s `rem_sq <= 1e-10` early-out for sub-10 µm pushes that lie
    //    strictly on `np.poly` or directly across passable portal edges.
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
    let desired_canon = Vec3::new(canon(desired.x), desired.y, canon(desired.z));
    if dist_sq_xz(np.pos, desired_canon) <= 1e-10
        && let Some(stepped) = try_connected_surface_point(mesh, np, desired_canon, area_mask)
    {
        match obs.push_out_xz(stepped.pos, radius) {
            None => return Ok(stepped),
            Some((_, p)) => {
                if p < best_pen {
                    best_return = stepped;
                    best_pen = p;
                    seed_np = stepped;
                }
            }
        }
    }

    // 2) If pushing along `obs`'s outward normal hits a blocking boundary wall obliquely, slide
    //    directly along the wall tangent to the exact obstacle exit without inward pullback.
    if let Some(escaped) = try_wall_tangent_escape(mesh, seed_np, area_mask, obs, radius) {
        return Ok(escaped);
    }

    // 3) Clear residual overlap (e.g. from sloped-polygon 3D triangle reconstruction, including
    //    elevated ramps where `ULP(y) >> ULP(x)`, or sub-ULP rounding at `seed_np`) strictly on
    //    the connected surface. Only probes that strictly reduce penetration (`p < best_pen`)
    //    update `best_return`, so pinned agents never deepen overlap or drift away from walls.
    let mut trial = seed_np;
    let mut probe = seed_np.pos;
    let mut stuck_scale = 1.0_f32;
    for _ in 0..10 {
        let Some((rn, rpen)) = obs.push_out_xz(trial.pos, radius) else {
            return Ok(trial);
        };
        let is_sloped = mesh
            .polys()
            .get(trial.poly as usize)
            .is_some_and(|p| p.aabb_min.y != p.aabb_max.y);
        let direct = clamp_nav_pos(Vec3::new(
            canon(probe.x + rn.x * rpen),
            probe.y,
            canon(probe.z + rn.z * rpen),
        ));
        if direct != probe
            && let Some(stepped) = try_connected_surface_point(mesh, trial, direct, area_mask)
        {
            match obs.push_out_xz(stepped.pos, radius) {
                None => return Ok(stepped),
                Some((_, p)) => {
                    if p < best_pen {
                        best_return = stepped;
                        best_pen = p;
                    }
                }
            }
            let progressed = ((stepped.pos.x as f64) - (trial.pos.x as f64)) * (rn.x as f64)
                + ((stepped.pos.z as f64) - (trial.pos.z as f64)) * (rn.z as f64)
                > 0.0;
            if progressed {
                let stepped_ahead = ((stepped.pos.x as f64) - (direct.x as f64)) * (rn.x as f64)
                    + ((stepped.pos.z as f64) - (direct.z as f64)) * (rn.z as f64)
                    > 0.0;
                trial = stepped;
                probe = if stepped_ahead { stepped.pos } else { direct };
                stuck_scale = 1.0;
                continue;
            }
            // `closest_point_on_poly` on a sloped triangle quantized `direct` back onto or
            // behind `trial.pos`; fall through to escalated outward ULP stepping below.
            probe = direct;
            if is_sloped {
                stuck_scale = dmath::min(stuck_scale * 2.0, 512.0);
            }
        }

        let ux = step_f32_toward(probe.x, rn.x);
        let uz = step_f32_toward(probe.z, rn.z);
        let dx_abs = (ux - probe.x).abs();
        let dz_abs = (uz - probe.z).abs();
        let cand_x = Vec3::new(ux, probe.y, canon(probe.z));
        let cand_z = Vec3::new(canon(probe.x), probe.y, uz);
        let both = Vec3::new(ux, probe.y, uz);
        let (first_axis, second_axis) = if dx_abs > 0.0 && (dz_abs == 0.0 || dx_abs <= dz_abs) {
            (cand_x, cand_z)
        } else {
            (cand_z, cand_x)
        };
        // On elevated sloped polygons (`ULP(y) >> ULP(x)`), include a Y-ULP-scaled probe along
        // `rn` so 3D triangle reconstruction quantization is cleared within a few iterations.
        let sloped_step = if is_sloped {
            let y_ulp = dmath::min(
                (trial.pos.y - trial.pos.y.next_down()).abs(),
                (trial.pos.y.next_up() - trial.pos.y).abs(),
            );
            let base = dmath::max(dmath::max(dx_abs, dz_abs), y_ulp * 0.5);
            let delta = base * stuck_scale;
            clamp_nav_pos(Vec3::new(
                canon(probe.x + rn.x * delta),
                probe.y,
                canon(probe.z + rn.z * delta),
            ))
        } else {
            probe
        };

        let mut next_trial = trial;
        let mut next_probe = probe;
        let mut advanced = false;
        let mut moved_surface = false;
        for cand in [first_axis, second_axis, both, sloped_step] {
            if cand == probe {
                continue;
            }
            if let Some(stepped) = try_connected_surface_point(mesh, trial, cand, area_mask) {
                match obs.push_out_xz(stepped.pos, radius) {
                    None => return Ok(stepped),
                    Some((_, p)) => {
                        if p < best_pen {
                            best_return = stepped;
                            best_pen = p;
                        }
                    }
                }
                let progressed = ((stepped.pos.x as f64) - (trial.pos.x as f64)) * (rn.x as f64)
                    + ((stepped.pos.z as f64) - (trial.pos.z as f64)) * (rn.z as f64)
                    > 0.0;
                if !advanced
                    || (!moved_surface && (progressed || (is_sloped && cand == sloped_step)))
                {
                    advanced = true;
                    next_probe = cand;
                    if progressed {
                        next_trial = stepped;
                        moved_surface = true;
                    }
                }
            }
        }
        if !advanced || next_probe == probe {
            break;
        }
        if is_sloped && !moved_surface {
            stuck_scale = dmath::min(stuck_scale * 2.0, 512.0);
        } else {
            stuck_scale = 1.0;
        }
        trial = next_trial;
        probe = next_probe;
    }

    Ok(best_return)
}

const MAX_MULTI_ESCAPE_ACTIVE: usize = 8;
/// Maximum straight-line distance (`m`) explored by [`try_multi_obstacle_escape`].
/// Strictly below `3.0 m` so `Obstacles::visit(cur_pos, Some(cand), radius, ...)` is guaranteed
/// to cover every indexed cylinder (`r <= 4.0`, `radius <= 2.0`, `6.0 + 1.375 = 7.375 < 7.5 m`
/// Lean-proved truncation-safe stripe reach in `lanes.rs`) with bit-exact indexed-vs-direct
/// parity and zero multi-meter teleports.
const MAX_MULTI_ESCAPE_DIST: f64 = 2.75;

#[inline]
fn same_obstacle_footprint(a: &ObstacleFootprint, b: &ObstacleFootprint) -> bool {
    let bits = |v: f32| if v == 0.0 { 0u32 } else { v.to_bits() };
    a.kind == b.kind
        && bits(a.center.x) == bits(b.center.x)
        && bits(a.center.y) == bits(b.center.y)
        && bits(a.center.z) == bits(b.center.z)
        && bits(a.half_extents.x) == bits(b.half_extents.x)
        && bits(a.half_extents.y) == bits(b.half_extents.y)
        && bits(a.half_extents.z) == bits(b.half_extents.z)
        && bits(a.axis_x.x) == bits(b.axis_x.x)
        && bits(a.axis_x.z) == bits(b.axis_x.z)
        && bits(a.axis_z.x) == bits(b.axis_z.x)
        && bits(a.axis_z.z) == bits(b.axis_z.z)
        && bits(a.min_y) == bits(b.min_y)
        && bits(a.max_y) == bits(b.max_y)
}

#[inline]
fn push_unique_obs(
    list: &mut [ObstacleFootprint; MAX_MULTI_ESCAPE_ACTIVE],
    len: &mut usize,
    obs: ObstacleFootprint,
) -> bool {
    if list[..*len]
        .iter()
        .any(|existing| same_obstacle_footprint(existing, &obs))
    {
        return false;
    }
    if *len < MAX_MULTI_ESCAPE_ACTIVE {
        list[*len] = obs;
        *len += 1;
        return true;
    }
    false
}

/// Records the up to `MAX_MULTI_ESCAPE_ACTIVE` most recently pushed distinct obstacles in LRU
/// order so early-pass contacts cannot evict a late-pass multi-obstacle wedge.
#[inline]
fn push_recent_obs(
    list: &mut [ObstacleFootprint; MAX_MULTI_ESCAPE_ACTIVE],
    len: &mut usize,
    obs: ObstacleFootprint,
) {
    if let Some(pos) = list[..*len]
        .iter()
        .position(|existing| same_obstacle_footprint(existing, &obs))
    {
        list[pos..*len].rotate_left(1);
        return;
    }
    if *len < MAX_MULTI_ESCAPE_ACTIVE {
        list[*len] = obs;
        *len += 1;
    } else {
        list.rotate_left(1);
        list[MAX_MULTI_ESCAPE_ACTIVE - 1] = obs;
    }
}

#[inline]
fn normalize_xz_f64(x: f64, z: f64) -> Option<[f64; 2]> {
    let peak = dmath::max_f64(x.abs(), z.abs());
    if !peak.is_finite() || peak <= 1e-18 {
        return None;
    }
    let sx = x / peak;
    let sz = z / peak;
    let len = (sx * sx + sz * sz).sqrt();
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    let nx = sx / len;
    let nz = sz / len;
    Some([
        if nx == 0.0 { 0.0 } else { nx },
        if nz == 0.0 { 0.0 } else { nz },
    ])
}

/// Finds the unique unit XZ direction maximizing `min_k (w · normals[k])` over `S¹`, returning
/// `Some((w, cos_min))` iff `cos_min > 1e-6`, or `None` when the normals positively span `ℝ²`
/// (including antiparallel head-on pinches).
///
/// Exact comparison with canonical `(x.to_bits(), z.to_bits())` tie-breaking makes the selected
/// unit direction bit-exact invariant under arbitrary permutations of `normals`.
fn escape_cone_bisector_f64(normals: &[[f64; 2]]) -> Option<([f64; 2], f64)> {
    let m = normals.len();
    if m == 0 {
        return None;
    }
    let mut best: Option<([f64; 2], f64)> = None;
    let mut eval_dir = |d: [f64; 2]| {
        let mut min_dot = 2.0_f64;
        for n in normals {
            let dot = d[0] * n[0] + d[1] * n[1];
            if dot < min_dot {
                min_dot = dot;
            }
        }
        if min_dot <= 1e-6 {
            return;
        }
        let beats = match best {
            None => true,
            Some((bd_dir, bd)) => {
                min_dot > bd
                    || (min_dot == bd
                        && (d[0].to_bits(), d[1].to_bits())
                            < (bd_dir[0].to_bits(), bd_dir[1].to_bits()))
            }
        };
        if beats {
            best = Some((d, min_dot));
        }
    };
    for &n in normals {
        let canon_n = [
            if n[0] == 0.0 { 0.0 } else { n[0] },
            if n[1] == 0.0 { 0.0 } else { n[1] },
        ];
        eval_dir(canon_n);
    }
    for i in 0..m {
        for j in (i + 1)..m {
            let sx = normals[i][0] + normals[j][0];
            let sz = normals[i][1] + normals[j][1];
            if sx * sx + sz * sz > 1e-12
                && let Some(bis) = normalize_xz_f64(sx, sz)
            {
                eval_dir(bis);
            }
        }
    }
    best
}

/// Returns the symmetric `f32` ULP magnitude around `v` (`max(|next_up - v|, |v - next_down|)`)
/// so exact negative powers of two (e.g. `-65_536.0_f32`) do not underestimate ULP by 2×.
#[inline]
fn sym_ulp_f32(v: f32) -> f32 {
    dmath::max((v.next_up() - v).abs(), (v - v.next_down()).abs())
}

/// Computes a directional grazing margin along `obs`'s outward normal at `pos` so mixed-magnitude
/// coordinates (e.g. `x ≈ 1, z ≈ 1e5`) do not inflate grazing tolerance along a fine axis by the
/// coarse orthogonal axis ULP.
#[inline]
fn obs_graze_margin(obs: &ObstacleFootprint, pos: Vec3) -> f32 {
    let ulp_x = sym_ulp_f32(pos.x);
    let ulp_z = sym_ulp_f32(pos.z);
    let dir_ulp = match obs.outward_normal_xz_f64(pos.x as f64, pos.z as f64) {
        Some([nx, nz]) => (nx.abs() as f32) * ulp_x + (nz.abs() as f32) * ulp_z,
        None => dmath::min(ulp_x, ulp_z),
    };
    dmath::max(1e-4, dir_ulp * 3.0)
}

/// Computes directional tangent padding along the unit normal perpendicular to supporting tangent
/// ray `[tx, tz]` (matching the obstacle's exact outward normal at the tangency point `T`) so
/// mixed-magnitude coordinates neither over-pad fine-axis tangencies nor under-pad coarse-axis
/// tangencies.
#[inline]
fn tangent_ray_pad([tx, tz]: [f64; 2], pos: Vec3) -> f64 {
    let ulp_x = sym_ulp_f32(pos.x) as f64;
    let ulp_z = sym_ulp_f32(pos.z) as f64;
    let dir_ulp = tz.abs() * ulp_x + tx.abs() * ulp_z;
    dmath::max_f64(1e-4, dir_ulp * 2.0)
}

/// Returns `true` iff `obs` is clear at `pos` yet stepping 1 representable `f32` ULP inward along
/// both axes of `-outward_normal` re-enters `obs.push_out_xz(..., radius)` — matching the exact
/// clearance boundary left by [`push_out_target_clear`] with zero arbitrary meter tolerances
/// (diagonal stepping is intentionally paired with `probe_sole_active_fallback` so mixed-magnitude
/// coordinates cannot falsely trap an open straight or wall-tangent escape).
#[inline]
fn is_one_ulp_grazing(obs: &ObstacleFootprint, pos: Vec3, radius: f32) -> bool {
    let Some([nx, nz]) = obs.outward_normal_xz_f64(pos.x as f64, pos.z as f64) else {
        return false;
    };
    let ix = step_f32_toward(pos.x, (-nx) as f32);
    let iz = step_f32_toward(pos.z, (-nz) as f32);
    obs.push_out_xz(Vec3::new(ix, pos.y, iz), radius).is_some()
}

/// Computes the two exact zero-trig `f64` supporting tangent unit rays from `(bx, bz)` around an
/// inflated circle `(cx, cz, r_infl + eff_pad)` where `eff_pad = min(pad, 0.5 * (d - r_infl))`
/// for any strictly clear circle (`d > r_infl`). Falls back to exact `±90°` perpendicular grazing
/// rays only when `d <= r_infl`.
fn circle_tangent_rays_f64(
    cx: f64,
    cz: f64,
    r_infl: f64,
    bx: f64,
    bz: f64,
    pad: f64,
) -> [Option<[f64; 2]>; 2] {
    let vx = cx - bx;
    let vz = cz - bz;
    let d_sq = vx * vx + vz * vz;
    if !d_sq.is_finite() || d_sq <= 1e-24 {
        return [None, None];
    }
    let d = d_sq.sqrt();
    let ux = vx / d;
    let uz = vz / d;
    let px = -uz;
    let pz = ux;
    let clearance = d - r_infl;
    if clearance > 0.0 {
        let eff_pad = dmath::min_f64(dmath::max_f64(pad, 0.0), clearance * 0.5);
        let r_pad = r_infl + eff_pad;
        if r_pad <= 0.0 {
            let ray = normalize_xz_f64(ux, uz);
            return [ray, ray];
        }
        if d > r_pad {
            let sin_a = r_pad / d;
            let cos_a = dmath::max_f64((d - r_pad) * (d + r_pad), 0.0).sqrt() / d;
            return [
                normalize_xz_f64(cos_a * ux + sin_a * px, cos_a * uz + sin_a * pz),
                normalize_xz_f64(cos_a * ux - sin_a * px, cos_a * uz - sin_a * pz),
            ];
        }
    }
    [normalize_xz_f64(px, pz), normalize_xz_f64(-px, -pz)]
}

/// Computes the exact zero-trig `f64` supporting tangent rays from `(bx, bz)` around a clear
/// obstacle (`Cylinder` or rotated `Box`) inflated by `radius + eff_pad`.
///
/// Modeling clear blockers by their exact tangent cone instead of a `180°` half-plane prevents
/// nearby clear obstacles from falsely closing genuinely open escape cones.
fn blocker_tangent_rays_f64(
    obs: &ObstacleFootprint,
    bx: f64,
    bz: f64,
    radius: f32,
    pad: f64,
) -> [Option<[f64; 2]>; 2] {
    if !bx.is_finite() || !bz.is_finite() || !obs.is_finite_footprint() || obs.min_y > obs.max_y {
        return [None, None];
    }
    let r_ag = dmath::max_f64(radius as f64, 0.0);
    match obs.kind {
        ObstacleShape::Cylinder => {
            let r_infl = dmath::max_f64(obs.half_extents.x as f64, 0.0) + r_ag;
            circle_tangent_rays_f64(
                obs.center.x as f64,
                obs.center.z as f64,
                r_infl,
                bx,
                bz,
                pad,
            )
        }
        ObstacleShape::Box => {
            let hx = dmath::max_f64(obs.half_extents.x as f64, 0.0);
            let hz = dmath::max_f64(obs.half_extents.z as f64, 0.0);
            let ax_x = obs.axis_x.x as f64;
            let ax_z = obs.axis_x.z as f64;
            let az_x = obs.axis_z.x as f64;
            let az_z = obs.axis_z.z as f64;
            let cx0 = obs.center.x as f64;
            let cz0 = obs.center.z as f64;
            let dx = bx - cx0;
            let dz = bz - cz0;
            let lx = dx * ax_x + dz * ax_z;
            let lz = dx * az_x + dz * az_z;
            let qx = dmath::max_f64(lx.abs() - hx, 0.0);
            let qz = dmath::max_f64(lz.abs() - hz, 0.0);
            let dist_box = (qx * qx + qz * qz).sqrt();
            if !dist_box.is_finite() {
                return [None, None];
            }
            let clearance = dist_box - r_ag;
            if clearance <= 0.0 {
                if let Some([nx, nz]) = obs.outward_normal_xz_f64(bx, bz) {
                    return [normalize_xz_f64(-nz, nx), normalize_xz_f64(nz, -nx)];
                }
                return [None, None];
            }
            let eff_pad = dmath::min_f64(dmath::max_f64(pad, 0.0), clearance * 0.5);
            let Some([ucx, ucz]) = normalize_xz_f64(cx0 - bx, cz0 - bz) else {
                return [None, None];
            };
            let mut best_ccw: Option<(f64, [f64; 2])> = None;
            let mut best_cw: Option<(f64, [f64; 2])> = None;
            let mut consider = |t: [f64; 2]| {
                let cross = ucx * t[1] - ucz * t[0];
                let dot = ucx * t[0] + ucz * t[1];
                let ang_key = 1.0 - dot;
                if cross >= 0.0 {
                    if best_ccw.as_ref().is_none_or(|(bk, _)| ang_key > *bk) {
                        best_ccw = Some((ang_key, t));
                    }
                } else if best_cw.as_ref().is_none_or(|(bk, _)| ang_key > *bk) {
                    best_cw = Some((ang_key, t));
                }
            };
            for sx in [-1.0_f64, 1.0_f64] {
                for sz in [-1.0_f64, 1.0_f64] {
                    let vx = cx0 + sx * hx * ax_x + sz * hz * az_x;
                    let vz = cz0 + sx * hx * ax_z + sz * hz * az_z;
                    for t in circle_tangent_rays_f64(vx, vz, r_ag, bx, bz, eff_pad)
                        .into_iter()
                        .flatten()
                    {
                        consider(t);
                    }
                }
            }
            [best_ccw.map(|(_, t)| t), best_cw.map(|(_, t)| t)]
        }
    }
}

/// Computes exact `f64` boundary intersection points of two overlapping inflated cylinders.
fn circle_circle_intersections_f64(
    a: &ObstacleFootprint,
    b: &ObstacleFootprint,
    radius: f32,
) -> [Option<[f64; 2]>; 2] {
    if a.kind != ObstacleShape::Cylinder || b.kind != ObstacleShape::Cylinder {
        return [None, None];
    }
    let r_ag = dmath::max_f64(radius as f64, 0.0);
    let r0 = dmath::max_f64(a.half_extents.x as f64, 0.0) + r_ag;
    let r1 = dmath::max_f64(b.half_extents.x as f64, 0.0) + r_ag;
    if r0 <= 0.0 || r1 <= 0.0 {
        return [None, None];
    }
    let dx = (b.center.x as f64) - (a.center.x as f64);
    let dz = (b.center.z as f64) - (a.center.z as f64);
    let d_sq = dx * dx + dz * dz;
    if !d_sq.is_finite() || d_sq <= 1e-24 {
        return [None, None];
    }
    let d = d_sq.sqrt();
    if d >= r0 + r1 || d <= (r0 - r1).abs() {
        return [None, None];
    }
    let aa = ((r0 - r1) * (r0 + r1) + d_sq) / (2.0 * d);
    let h_sq = (r0 - aa) * (r0 + aa);
    if !h_sq.is_finite() || h_sq <= 0.0 {
        return [None, None];
    }
    let h = h_sq.sqrt();
    let ux = dx / d;
    let uz = dz / d;
    let mx = (a.center.x as f64) + aa * ux;
    let mz = (a.center.z as f64) + aa * uz;
    [
        Some([mx - h * uz, mz + h * ux]),
        Some([mx + h * uz, mz - h * ux]),
    ]
}

#[inline]
fn multi_escape_better(
    cur_pos: Vec3,
    cand_pos: Vec3,
    best: Option<(f64, Vec3, Option<NavPoint>)>,
) -> Option<f64> {
    let dx = (cand_pos.x as f64) - (cur_pos.x as f64);
    let dz = (cand_pos.z as f64) - (cur_pos.z as f64);
    let d2 = dx * dx + dz * dz;
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
    let beats = match best {
        None => true,
        Some((bd, bp, _)) => {
            d2 < bd
                || (d2 == bd
                    && (
                        canon(cand_pos.x).to_bits(),
                        canon(cand_pos.y).to_bits(),
                        canon(cand_pos.z).to_bits(),
                    ) < (
                        canon(bp.x).to_bits(),
                        canon(bp.y).to_bits(),
                        canon(bp.z).to_bits(),
                    ))
        }
    };
    beats.then_some(d2)
}

enum MultiCandCheck {
    Clear(Vec3, Option<NavPoint>),
    OffSurface,
    Blocked {
        landed_pos: Vec3,
        landed_np: Option<NavPoint>,
        worst_active_hit: Option<(ObstacleFootprint, Vec3, f32)>,
        first_new_blocker: Option<ObstacleFootprint>,
    },
}

struct MultiEscapeCtx<'a> {
    mesh: &'a NavMesh,
    cur_np: Option<NavPoint>,
    cur_pos: Vec3,
    radius: f32,
    area_mask: u32,
    candidates: ObstacleView<'a>,
    snap_to_surface: bool,
}

impl<'a> MultiEscapeCtx<'a> {
    fn validate_candidate(
        &self,
        cand_pos: Vec3,
        active: &[ObstacleFootprint],
        known_blockers: &[ObstacleFootprint],
        wall_out_n: Option<Vec3>,
    ) -> Result<MultiCandCheck, Error> {
        let (landed_pos, landed_np) = if self.snap_to_surface && !self.mesh.is_empty() {
            if let Some(anchor_np) = self.cur_np {
                let stepped = match wall_out_n {
                    Some(out_n) => try_wall_edge_surface_point(
                        self.mesh,
                        anchor_np,
                        cand_pos,
                        out_n,
                        self.area_mask,
                    ),
                    None => {
                        try_connected_surface_point(self.mesh, anchor_np, cand_pos, self.area_mask)
                    }
                };
                let Some(np) = stepped else {
                    return Ok(MultiCandCheck::OffSurface);
                };
                (np.pos, Some(np))
            } else {
                (clamp_nav_pos(cand_pos), None)
            }
        } else {
            (clamp_nav_pos(cand_pos), self.cur_np)
        };

        let dx = (landed_pos.x as f64) - (self.cur_pos.x as f64);
        let dz = (landed_pos.z as f64) - (self.cur_pos.z as f64);
        if dx * dx + dz * dz > MAX_MULTI_ESCAPE_DIST * MAX_MULTI_ESCAPE_DIST {
            return Ok(MultiCandCheck::OffSurface);
        }

        // When crossing onto a different polygon, collect the piecewise-linear connected surface
        // legs via `raycast_nav_checked` so non-coplanar crests, dips, and stepped risers check
        // exact surface non-tunneling without heap allocations. Every leg lies on the XZ segment
        // `[cur_pos.xz, landed_pos.xz]`, preserving `lanes.rs` indexed-vs-direct parity.
        let mut surf_legs = [(Vec3::ZERO, Vec3::ZERO); 32];
        let mut n_legs = 0usize;
        let mut use_surf_legs = false;
        if self.snap_to_surface
            && !self.mesh.is_empty()
            && let (Some(anchor_np), Some(np)) = (self.cur_np, landed_np)
            && np.poly != anchor_np.poly
        {
            let start_np = if anchor_np.pos == self.cur_pos {
                anchor_np
            } else {
                NavPoint {
                    pos: self.cur_pos,
                    poly: anchor_np.poly,
                    dist_sq: 0.0,
                }
            };
            let mut last_poly_entry = start_np.pos;
            let mut last_p = start_np.pos;
            let mut legs_overflow = false;
            let (hit, _) =
                raycast_nav_checked(self.mesh, start_np, landed_pos, self.area_mask, |la, lb| {
                    last_poly_entry = la;
                    last_p = lb;
                    if n_legs < surf_legs.len() {
                        surf_legs[n_legs] = (la, lb);
                        n_legs += 1;
                        false
                    } else {
                        legs_overflow = true;
                        true
                    }
                })?;
            if legs_overflow {
                return Ok(MultiCandCheck::OffSurface);
            }
            if hit.hit_wall {
                if hit.poly != np.poly {
                    return Ok(MultiCandCheck::OffSurface);
                }
                if hit.point != last_p {
                    if n_legs >= surf_legs.len() {
                        return Ok(MultiCandCheck::OffSurface);
                    }
                    surf_legs[n_legs] = (last_p, hit.point);
                    n_legs += 1;
                    last_p = hit.point;
                }
            } else if hit.poly != np.poly {
                // `raycast_nav_checked` returned early (`disp_len <= 1e-6` or `t_exit >= 1.0 -
                // 1e-6`) before crossing into `np.poly`. Only allow a direct final riser leg
                // `(last_p, landed_pos)` when an actual portal edge connecting `hit.poly` to
                // `np.poly` intersects the 2D segment `(last_poly_entry, landed_pos)` so 3+
                // polygon chains across a raised intermediate crest are never collapsed into a
                // straight 3D chord.
                let verts = self.mesh.vertices();
                let direct_portal_crossed =
                    self.mesh.polys().get(hit.poly as usize).is_some_and(|p| {
                        let n = p.verts.len();
                        let s0 = [last_poly_entry.x as f64, last_poly_entry.z as f64];
                        let s1 = [landed_pos.x as f64, landed_pos.z as f64];
                        (0..n).any(|ei| {
                            if p.neighbors[ei] != Some(np.poly) {
                                return false;
                            }
                            let va = verts[p.verts[ei] as usize];
                            let vb = verts[p.verts[(ei + 1) % n] as usize];
                            segments_intersect_xz_exact(
                                s0,
                                s1,
                                [va.x as f64, va.z as f64],
                                [vb.x as f64, vb.z as f64],
                            )
                        })
                    });
                if !direct_portal_crossed {
                    return Ok(MultiCandCheck::OffSurface);
                }
            }
            if landed_pos != last_p {
                if n_legs >= surf_legs.len() {
                    return Ok(MultiCandCheck::OffSurface);
                }
                surf_legs[n_legs] = (last_p, landed_pos);
                n_legs += 1;
            }
            if n_legs > 0 {
                use_surf_legs = true;
            }
        }

        let mut any_blocked = false;
        let mut worst_active_hit: Option<(ObstacleFootprint, Vec3, f32)> = None;
        let mut first_new_blocker: Option<ObstacleFootprint> = None;

        self.candidates
            .visit(self.cur_pos, Some(landed_pos), self.radius, |obs| {
                let is_active = active.iter().any(|a| same_obstacle_footprint(a, obs));
                let is_known = is_active
                    || known_blockers
                        .iter()
                        .any(|b| same_obstacle_footprint(b, obs));
                if let Some((n_h, p_h)) = obs.push_out_xz(landed_pos, self.radius) {
                    any_blocked = true;
                    if is_active {
                        if worst_active_hit.as_ref().is_none_or(|(_, _, bp)| p_h > *bp) {
                            worst_active_hit = Some((*obs, n_h, p_h));
                        }
                    } else if !is_known && first_new_blocker.is_none() {
                        first_new_blocker = Some(*obs);
                    }
                } else if obs.push_out_xz(self.cur_pos, self.radius).is_none() {
                    let tunnels = if use_surf_legs {
                        surf_legs[..n_legs].iter().any(|&(la, lb)| {
                            obs.blocked_interval_on_segment(la, lb, self.radius)
                                .is_some()
                        })
                    } else {
                        obs.blocked_interval_on_segment(self.cur_pos, landed_pos, self.radius)
                            .is_some()
                    };
                    if tunnels {
                        any_blocked = true;
                        if !is_known && first_new_blocker.is_none() {
                            first_new_blocker = Some(*obs);
                        }
                    }
                }
                Ok(None)
            })?;

        // On sloped polygons (especially elevated ramps where `ULP(y) >> ULP(x)`), `find_path`
        // calls `nearest_point` -> `closest_point_on_poly`, which projects perpendicular to the
        // 3D triangle plane and can shift `(x, z)` by up to `~0.5 * slope * ULP(y)`. Reject
        // candidates whose re-projection lands back inside or tunnels through any obstacle so
        // `find_path` stays clear and indexed parity stays within `MAX_MULTI_ESCAPE_DIST`.
        if self.snap_to_surface
            && let Some(np) = landed_np
            && self
                .mesh
                .polys()
                .get(np.poly as usize)
                .is_some_and(|p| p.aabb_min.y != p.aabb_max.y)
        {
            let (reproj, _) = self.mesh.closest_point_on_poly(np.poly, landed_pos);
            if reproj != landed_pos {
                let rdx = (reproj.x as f64) - (self.cur_pos.x as f64);
                let rdz = (reproj.z as f64) - (self.cur_pos.z as f64);
                if rdx * rdx + rdz * rdz > MAX_MULTI_ESCAPE_DIST * MAX_MULTI_ESCAPE_DIST {
                    return Ok(MultiCandCheck::OffSurface);
                }
                let seg_a = if use_surf_legs {
                    landed_pos
                } else {
                    self.cur_pos
                };
                self.candidates
                    .visit(seg_a, Some(reproj), self.radius, |obs| {
                        let is_active = active.iter().any(|a| same_obstacle_footprint(a, obs));
                        let is_known = is_active
                            || known_blockers
                                .iter()
                                .any(|b| same_obstacle_footprint(b, obs));
                        if let Some((n_h, p_h)) = obs.push_out_xz(reproj, self.radius) {
                            any_blocked = true;
                            if is_active {
                                if worst_active_hit.as_ref().is_none_or(|(_, _, bp)| p_h > *bp) {
                                    worst_active_hit = Some((*obs, n_h, p_h));
                                }
                            } else if !is_known && first_new_blocker.is_none() {
                                first_new_blocker = Some(*obs);
                            }
                        } else if obs.push_out_xz(self.cur_pos, self.radius).is_none()
                            && obs
                                .blocked_interval_on_segment(seg_a, reproj, self.radius)
                                .is_some()
                        {
                            any_blocked = true;
                            if !is_known && first_new_blocker.is_none() {
                                first_new_blocker = Some(*obs);
                            }
                        }
                        Ok(None)
                    })?;
            }
        }

        if !any_blocked {
            Ok(MultiCandCheck::Clear(landed_pos, landed_np))
        } else {
            Ok(MultiCandCheck::Blocked {
                landed_pos,
                landed_np,
                worst_active_hit,
                first_new_blocker,
            })
        }
    }
}

struct EscapeRay {
    anchor_x: f64,
    anchor_z: f64,
    dir_x: f64,
    dir_z: f64,
    dir_y: f64,
    s_init: f64,
    s_max: f64,
}

struct BlockedSample {
    pos: Vec3,
    np: Option<NavPoint>,
    worst_active: Option<(ObstacleFootprint, Vec3, f32)>,
}

impl<'a> MultiEscapeCtx<'a> {
    fn probe_ray(
        &self,
        ray: EscapeRay,
        active: &[ObstacleFootprint],
        known_blockers: &[ObstacleFootprint],
        wall_out_n: Option<Vec3>,
        record_blocker: &mut Option<ObstacleFootprint>,
    ) -> Result<Option<(Vec3, Option<NavPoint>)>, Error> {
        let mut hit_non_active = false;
        self.probe_ray_inner(
            ray,
            active,
            known_blockers,
            wall_out_n,
            record_blocker,
            &mut hit_non_active,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_ray_inner(
        &self,
        ray: EscapeRay,
        active: &[ObstacleFootprint],
        known_blockers: &[ObstacleFootprint],
        wall_out_n: Option<Vec3>,
        record_blocker: &mut Option<ObstacleFootprint>,
        hit_non_active: &mut bool,
    ) -> Result<Option<(Vec3, Option<NavPoint>)>, Error> {
        let dom_dir = dmath::max_f64(ray.dir_x.abs(), ray.dir_z.abs());
        if dom_dir <= 1e-12 || ray.s_max < 0.0 {
            return Ok(None);
        }
        let max_coord_f64 = MAX_NAV_COORD as f64;
        let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
        let base_y = canon(self.cur_pos.y);
        let polys = self.mesh.polys();
        let from_cur_pos =
            ray.anchor_x == (self.cur_pos.x as f64) && ray.anchor_z == (self.cur_pos.z as f64);
        let mut s_cand = dmath::clamp_f64(ray.s_init, 0.0, ray.s_max);
        let mut step_scale = 1.0_f64;
        let mut non_active_scale = 1.0_f64;
        let mut consecutive_base_non_active = 0usize;
        let mut last_landed = self.cur_pos;

        for iter in 0..16 {
            let cx = dmath::clamp_f64(
                ray.anchor_x + ray.dir_x * s_cand,
                -max_coord_f64,
                max_coord_f64,
            ) as f32;
            let cz = dmath::clamp_f64(
                ray.anchor_z + ray.dir_z * s_cand,
                -max_coord_f64,
                max_coord_f64,
            ) as f32;
            let base = Vec3::new(canon(cx), base_y, canon(cz));
            let ux = step_f32_toward(base.x, ray.dir_x as f32);
            let uz = step_f32_toward(base.z, ray.dir_z as f32);
            let dx_abs = (ux - base.x).abs();
            let dz_abs = (uz - base.z).abs();
            let cand_x = Vec3::new(ux, base.y, base.z);
            let cand_z = Vec3::new(base.x, base.y, uz);
            let both = Vec3::new(ux, base.y, uz);
            let (first_axis, second_axis) = if dx_abs > 0.0 && (dz_abs == 0.0 || dx_abs <= dz_abs) {
                (cand_x, cand_z)
            } else {
                (cand_z, cand_x)
            };

            let mut best_clear: Option<(f64, Vec3, Option<NavPoint>)> = None;
            let mut any_on_surface = false;
            let mut base_hit_non_active = false;
            let mut rep_blocked: Option<BlockedSample> = None;
            for (idx, cand) in [base, first_axis, second_axis, both]
                .into_iter()
                .enumerate()
            {
                if idx > 0 && cand == base {
                    continue;
                }
                match self.validate_candidate(cand, active, known_blockers, wall_out_n)? {
                    MultiCandCheck::Clear(p, np) => {
                        any_on_surface = true;
                        if let Some(d2) = multi_escape_better(self.cur_pos, p, best_clear) {
                            best_clear = Some((d2, p, np));
                        }
                    }
                    MultiCandCheck::OffSurface => {}
                    MultiCandCheck::Blocked {
                        landed_pos,
                        landed_np,
                        worst_active_hit,
                        first_new_blocker,
                    } => {
                        any_on_surface = true;
                        if idx == 0 && worst_active_hit.is_none() {
                            base_hit_non_active = true;
                        }
                        if record_blocker.is_none()
                            && let Some(nb) = first_new_blocker
                        {
                            *record_blocker = Some(nb);
                        }
                        if rep_blocked.is_none() {
                            rep_blocked = Some(BlockedSample {
                                pos: landed_pos,
                                np: landed_np,
                                worst_active: worst_active_hit,
                            });
                        }
                    }
                }
            }
            if let Some((_, p, np)) = best_clear {
                return Ok(Some((p, np)));
            }
            if !any_on_surface {
                break;
            }

            let step_x = if dx_abs > 0.0 && ray.dir_x.abs() > 1e-12 {
                (dx_abs as f64) / ray.dir_x.abs()
            } else {
                f64::INFINITY
            };
            let step_z = if dz_abs > 0.0 && ray.dir_z.abs() > 1e-12 {
                (dz_abs as f64) / ray.dir_z.abs()
            } else {
                f64::INFINITY
            };
            let min_axis_step = dmath::min_f64(step_x, step_z);
            let xz_step = if min_axis_step.is_finite() {
                min_axis_step
            } else {
                dmath::max_f64(dx_abs as f64, dz_abs as f64) / dom_dir
            };

            let mut pen_step = 0.0_f64;
            let mut slope_y_step = 0.0_f64;
            let mut non_active_stride = 0.0_f64;
            if let Some(sample) = rep_blocked {
                if sample.worst_active.is_none() {
                    if from_cur_pos && base_hit_non_active {
                        // Ray originates at `cur_pos` and its on-ray `base` sample cleared all
                        // active obstacles yet hit a non-active blocker. Allow one 1-ULP step in
                        // case `f32` rounding barely grazed a blocker, then stop immediately and
                        // hand the blocker to the outer refinement round.
                        step_scale = 1.0;
                        consecutive_base_non_active += 1;
                        if consecutive_base_non_active >= 2 || s_cand >= ray.s_max {
                            *hit_non_active = true;
                            break;
                        }
                    } else {
                        // Either the ray is anchored off `cur_pos` (Sections 2 & 3, where advancing
                        // `s_cand` rotates segment `[cur_pos, cand]` and can clear a grazing chord
                        // blocker) or only an off-ray ULP neighbor hit a non-active blocker while
                        // `base` was off-surface; sweep geometrically toward `ray.s_max`.
                        consecutive_base_non_active = 0;
                        non_active_stride = dmath::max_f64(1e-3, xz_step) * non_active_scale;
                        non_active_scale = dmath::min_f64(non_active_scale * 2.0, 4096.0);
                    }
                } else {
                    consecutive_base_non_active = 0;
                    non_active_scale = 1.0;
                    if iter == 0 {
                        last_landed = sample.pos;
                    } else {
                        let progressed = ((sample.pos.x as f64) - (last_landed.x as f64))
                            * ray.dir_x
                            + ((sample.pos.z as f64) - (last_landed.z as f64)) * ray.dir_z
                            > 0.0;
                        if !progressed {
                            step_scale = dmath::min_f64(step_scale * 2.0, 512.0);
                            if let Some(np) = sample.np
                                && polys
                                    .get(np.poly as usize)
                                    .is_some_and(|p| p.aabb_min.y != p.aabb_max.y)
                            {
                                let y_ulp = sym_ulp_f32(sample.pos.y);
                                slope_y_step = (y_ulp as f64) * 0.5;
                            }
                        } else {
                            last_landed = sample.pos;
                            step_scale = 1.0;
                        }
                    }
                    if let Some((obs_h, n_h, p_h)) = sample.worst_active
                        && p_h > 0.0
                    {
                        let dot_h = (n_h.x as f64) * ray.dir_x + (n_h.z as f64) * ray.dir_z;
                        let cp = p_h as f64;
                        let mut est = if dot_h > 1e-3 {
                            cp / dot_h
                        } else if obs_h.kind == ObstacleShape::Cylinder {
                            let r_eff = dmath::max_f64(obs_h.half_extents.x as f64, 0.0)
                                + dmath::max_f64(self.radius as f64, 0.0);
                            (2.0 * r_eff * cp).sqrt()
                        } else {
                            cp / 1e-3
                        };
                        if ray.dir_y != 0.0
                            && let Some(v_step) = vertical_band_exit_s(
                                sample.pos.y as f64,
                                (obs_h.min_y as f64) - 0.5,
                                (obs_h.max_y as f64) + 0.5,
                                ray.dir_y,
                            )
                            && v_step > 0.0
                            && v_step < est
                        {
                            est = v_step;
                        }
                        pen_step = dmath::min_f64(est, ray.s_max);
                    }
                }
            }

            let base_step = dmath::max_f64(dmath::max_f64(xz_step, pen_step), slope_y_step);
            let step_advance = dmath::max_f64(base_step * step_scale, non_active_stride);
            let s_next = s_cand + step_advance;
            let s_next = if s_next == s_cand {
                s_cand.next_up()
            } else {
                s_next
            };
            if !s_next.is_finite() {
                break;
            }
            if s_next > ray.s_max {
                if s_cand < ray.s_max {
                    s_cand = ray.s_max;
                    continue;
                }
                break;
            }
            s_cand = s_next;
        }
        Ok(None)
    }

    /// Walks piecewise-linear connected surface legs along `(dir_x, dir_z)` up to `ray_cap` via
    /// `raycast_nav_checked`, probing connected polygon legs that clear every obstacle in `active`
    /// with each leg's true slope `dir_y`. Handles steep-to-flat ramps, crests/peaks, flat-to-steep
    /// transitions, wall-terminated rays, and stepped portal risers without chord collapse.
    #[allow(clippy::too_many_arguments)]
    fn probe_surface_ray(
        &self,
        dir_x: f64,
        dir_z: f64,
        ray_cap: f64,
        grid_ulp: f64,
        active: &[ObstacleFootprint],
        known_blockers: &[ObstacleFootprint],
        record_blocker: &mut Option<ObstacleFootprint>,
    ) -> Result<Option<(Vec3, Option<NavPoint>)>, Error> {
        let bx = self.cur_pos.x as f64;
        let bz = self.cur_pos.z as f64;
        let max_coord_f64 = MAX_NAV_COORD as f64;
        let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
        let end_x = dmath::clamp_f64(bx + dir_x * ray_cap, -max_coord_f64, max_coord_f64) as f32;
        let end_z = dmath::clamp_f64(bz + dir_z * ray_cap, -max_coord_f64, max_coord_f64) as f32;
        let raw_end = Vec3::new(canon(end_x), canon(self.cur_pos.y), canon(end_z));

        if self.snap_to_surface
            && !self.mesh.is_empty()
            && let Some(np) = self.cur_np
        {
            let start_np = if np.pos == self.cur_pos {
                np
            } else {
                NavPoint {
                    pos: self.cur_pos,
                    poly: np.poly,
                    dist_sq: 0.0,
                }
            };
            if dist_sq_xz(start_np.pos, raw_end) > 1e-12 {
                let mut clear_legs = [(0.0_f64, 0.0_f64, 0.0_f64); 16];
                let mut n_clear = 0usize;
                let mut last_p = start_np.pos;
                let mut push_leg = |leg_a: Vec3, leg_b: Vec3| -> bool {
                    if n_clear >= clear_legs.len() {
                        return true;
                    }
                    let s0 = ((leg_a.x as f64) - bx) * dir_x + ((leg_a.z as f64) - bz) * dir_z;
                    let s1 = ((leg_b.x as f64) - bx) * dir_x + ((leg_b.z as f64) - bz) * dir_z;
                    let leg_len = s1 - s0;
                    if leg_len <= 1e-12 {
                        return false;
                    }
                    if let Some((s_rel, s_rel_hi)) = ray_clear_interval_over_active(
                        leg_a,
                        leg_b,
                        dir_x,
                        dir_z,
                        active,
                        self.radius,
                    ) {
                        let s_abs = dmath::clamp_f64(s0 + s_rel, 0.0, ray_cap);
                        let s_hi_abs = dmath::clamp_f64(s0 + s_rel_hi, s_abs, ray_cap);
                        let s_lim = if s_rel_hi < leg_len - 1e-9 {
                            s_hi_abs
                        } else {
                            dmath::min_f64(
                                ray_cap,
                                dmath::max_f64(s_abs, s_hi_abs) + grid_ulp * 8.0,
                            )
                        };
                        let y_ulp = dmath::max_f64(
                            sym_ulp_f32(leg_a.y) as f64,
                            sym_ulp_f32(leg_b.y) as f64,
                        );
                        let leg_dir_y = if leg_len > dmath::max_f64(1e-6, y_ulp * 2.0) {
                            ((leg_b.y as f64) - (leg_a.y as f64)) / leg_len
                        } else {
                            0.0
                        };
                        clear_legs[n_clear] = (s_abs, s_lim, leg_dir_y);
                        n_clear += 1;
                        return n_clear >= clear_legs.len();
                    }
                    false
                };
                let (hit, _) = raycast_nav_checked(
                    self.mesh,
                    start_np,
                    raw_end,
                    self.area_mask,
                    |leg_a, leg_b| {
                        last_p = leg_b;
                        push_leg(leg_a, leg_b)
                    },
                )?;
                if hit.hit_wall {
                    let _ = push_leg(last_p, hit.point);
                }
                for &(s_init, s_max, dir_y) in &clear_legs[..n_clear] {
                    let mut leg_blocker = None;
                    let mut hit_non_active = false;
                    if let Some((p, np)) = self.probe_ray_inner(
                        EscapeRay {
                            anchor_x: bx,
                            anchor_z: bz,
                            dir_x,
                            dir_z,
                            dir_y,
                            s_init,
                            s_max,
                        },
                        active,
                        known_blockers,
                        None,
                        &mut leg_blocker,
                        &mut hit_non_active,
                    )? {
                        return Ok(Some((p, np)));
                    }
                    if let Some(nb) = leg_blocker {
                        if record_blocker.is_none() {
                            *record_blocker = Some(nb);
                        }
                        break;
                    }
                    if hit_non_active {
                        break;
                    }
                }
                return Ok(None);
            }
            let ray_end = if let Some(sp) =
                try_connected_surface_point(self.mesh, start_np, raw_end, self.area_mask)
            {
                sp.pos
            } else {
                raw_end
            };
            if let Some((s_init, s_hi)) = ray_clear_interval_over_active(
                self.cur_pos,
                ray_end,
                dir_x,
                dir_z,
                active,
                self.radius,
            ) {
                let ray_s = ((ray_end.x as f64) - bx) * dir_x + ((ray_end.z as f64) - bz) * dir_z;
                let dir_y = if ray_s > 1e-12 {
                    ((ray_end.y as f64) - (self.cur_pos.y as f64)) / ray_s
                } else {
                    0.0
                };
                return self.probe_ray(
                    EscapeRay {
                        anchor_x: bx,
                        anchor_z: bz,
                        dir_x,
                        dir_z,
                        dir_y,
                        s_init,
                        s_max: dmath::min_f64(ray_cap, dmath::max_f64(s_init, s_hi)),
                    },
                    active,
                    known_blockers,
                    None,
                    record_blocker,
                );
            }
            return Ok(None);
        }

        if let Some((s_init, s_hi)) =
            ray_clear_interval_over_active(self.cur_pos, raw_end, dir_x, dir_z, active, self.radius)
        {
            return self.probe_ray(
                EscapeRay {
                    anchor_x: bx,
                    anchor_z: bz,
                    dir_x,
                    dir_z,
                    dir_y: 0.0,
                    s_init,
                    s_max: dmath::min_f64(ray_cap, dmath::max_f64(s_init, s_hi)),
                },
                active,
                known_blockers,
                None,
                record_blocker,
            );
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_wall_tangents(
        &self,
        normals: &[[f64; 2]],
        max_pen_f64: f64,
        grid_ulp: f64,
        geom_cap: f64,
        active: &[ObstacleFootprint],
        known_blockers: &[ObstacleFootprint],
        record_blocker: &mut Option<ObstacleFootprint>,
    ) -> Result<Option<(Vec3, Option<NavPoint>)>, Error> {
        if !self.snap_to_surface || self.mesh.is_empty() {
            return Ok(None);
        }
        let Some(anchor_np) = self.cur_np else {
            return Ok(None);
        };
        let polys = self.mesh.polys();
        let Some(poly) = polys.get(anchor_np.poly as usize) else {
            return Ok(None);
        };
        if (poly.area_mask & self.area_mask) == 0 {
            return Ok(None);
        }
        let verts = self.mesh.vertices();
        let n = poly.verts.len();
        let bx = self.cur_pos.x as f64;
        let bz = self.cur_pos.z as f64;
        let max_coord_f64 = MAX_NAV_COORD as f64;
        let canon = |v: f32| if v == 0.0 { 0.0 } else { v };
        let near_wall_tol = dmath::max_f64(dmath::max_f64(max_pen_f64 * 1.5, 2e-4), grid_ulp * 2.0);
        let is_sloped_poly = poly.aabb_min.y != poly.aabb_max.y;
        let mut best: Option<(f64, Vec3, Option<NavPoint>)> = None;

        for ei in 0..n {
            let is_blocking = match poly.neighbors[ei] {
                None => true,
                Some(nb) => (polys[nb as usize].area_mask & self.area_mask) == 0,
            };
            if !is_blocking {
                continue;
            }
            let va = verts[poly.verts[ei] as usize];
            let vb = verts[poly.verts[(ei + 1) % n] as usize];
            let va_x = va.x as f64;
            let va_z = va.z as f64;
            let ex = (vb.x as f64) - va_x;
            let ez = (vb.z as f64) - va_z;
            let e_len_sq = ex * ex + ez * ez;
            let e_len = e_len_sq.sqrt();
            if e_len <= 1e-9 {
                continue;
            }
            let tx = ex / e_len;
            let tz = ez / e_len;
            let out_n = Vec3::new((-tz) as f32, 0.0, tx as f32);
            let u_raw = ((bx - va_x) * ex + (bz - va_z) * ez) / e_len_sq;
            let u_clamped = dmath::clamp_f64(u_raw, 0.0, 1.0);
            let proj_x = va_x + ex * u_clamped;
            let proj_z = va_z + ez * u_clamped;
            let seg_dx = bx - proj_x;
            let seg_dz = bz - proj_z;
            let d_perp_sq = seg_dx * seg_dx + seg_dz * seg_dz;
            if d_perp_sq > near_wall_tol * near_wall_tol
                || d_perp_sq >= MAX_MULTI_ESCAPE_DIST * MAX_MULTI_ESCAPE_DIST
            {
                continue;
            }
            let max_along_edge = (MAX_MULTI_ESCAPE_DIST * MAX_MULTI_ESCAPE_DIST - d_perp_sq).sqrt();
            let va_y = va.y as f64;
            let edge_dy = (vb.y as f64) - va_y;
            let proj_y_64 = if is_sloped_poly {
                va_y + edge_dy * u_clamped
            } else {
                self.cur_pos.y as f64
            };
            let proj_y = canon(proj_y_64 as f32);

            for (dir_x, dir_z, edge_sign, v_end) in
                [(tx, tz, 1.0_f64, vb), (-tx, -tz, -1.0_f64, va)]
            {
                let mut min_t_dot = 2.0_f64;
                for nk in normals {
                    let d = dir_x * nk[0] + dir_z * nk[1];
                    if d < min_t_dot {
                        min_t_dot = d;
                    }
                }
                if min_t_dot <= 1e-6 {
                    continue;
                }
                let wall_lin = if min_t_dot > 1e-4 {
                    (max_pen_f64 + grid_ulp * 2.0) / min_t_dot
                } else {
                    max_along_edge
                };
                let wall_cap = dmath::min_f64(
                    max_along_edge,
                    dmath::max_f64(
                        dmath::min_f64(wall_lin * 1.25 + 1e-4, geom_cap),
                        grid_ulp * 16.0,
                    ),
                );
                let w_end_x =
                    dmath::clamp_f64(proj_x + dir_x * wall_cap, -max_coord_f64, max_coord_f64)
                        as f32;
                let w_end_z =
                    dmath::clamp_f64(proj_z + dir_z * wall_cap, -max_coord_f64, max_coord_f64)
                        as f32;
                // Linear edge elevation along `[va, vb]` stays exact on sloped diagonal
                // walls even when `(w_end_x, w_end_z)` rounds 0.5 ULP outside the edge.
                let dir_y = if is_sloped_poly {
                    edge_sign * edge_dy / e_len
                } else {
                    0.0
                };
                let w_end_y = if is_sloped_poly {
                    canon(dmath::clamp_f64(
                        proj_y_64 + dir_y * wall_cap,
                        -max_coord_f64,
                        max_coord_f64,
                    ) as f32)
                } else {
                    proj_y
                };
                let w_start = Vec3::new(canon(proj_x as f32), proj_y, canon(proj_z as f32));
                let w_end = Vec3::new(canon(w_end_x), w_end_y, canon(w_end_z));
                let mut found_on_edge = false;
                if let Some((s_init, s_hi)) = ray_clear_interval_over_active(
                    w_start,
                    w_end,
                    dir_x,
                    dir_z,
                    active,
                    self.radius,
                ) && let Some((p, np)) = self.probe_ray(
                    EscapeRay {
                        anchor_x: proj_x,
                        anchor_z: proj_z,
                        dir_x,
                        dir_z,
                        dir_y,
                        s_init,
                        s_max: dmath::min_f64(wall_cap, dmath::max_f64(s_init, s_hi)),
                    },
                    active,
                    known_blockers,
                    Some(out_n),
                    record_blocker,
                )? {
                    if let Some(d2) = multi_escape_better(self.cur_pos, p, best) {
                        best = Some((d2, p, np));
                    }
                    found_on_edge = true;
                }
                // Also check the finite edge vertex `v_end` if within `wall_cap` (catching
                // tight corner escapes when `s_init` overshoots the edge length).
                if !found_on_edge {
                    let vdx = (v_end.x as f64) - proj_x;
                    let vdz = (v_end.z as f64) - proj_z;
                    if vdx * dir_x + vdz * dir_z > 0.0
                        && vdx * vdx + vdz * vdz <= wall_cap * wall_cap
                    {
                        let v_cand = Vec3::new(canon(v_end.x), canon(v_end.y), canon(v_end.z));
                        if let MultiCandCheck::Clear(p, np) =
                            self.validate_candidate(v_cand, active, known_blockers, Some(out_n))?
                            && let Some(d2) = multi_escape_better(self.cur_pos, p, best)
                        {
                            best = Some((d2, p, np));
                        }
                    }
                }
            }
        }
        Ok(best.map(|(_, p, np)| (p, np)))
    }
}

/// Computes the earliest clear sub-interval `[s_lo, s_hi]` (relative to `start` along `(dir_x,
/// dir_z)`) on the straight segment `[start, ray_end]` that is free of every obstacle in `active`,
/// or `None` if `active` covers the entire segment.
fn ray_clear_interval_over_active(
    start: Vec3,
    ray_end: Vec3,
    dir_x: f64,
    dir_z: f64,
    active: &[ObstacleFootprint],
    radius: f32,
) -> Option<(f64, f64)> {
    let seg_s = ((ray_end.x as f64) - (start.x as f64)) * dir_x
        + ((ray_end.z as f64) - (start.z as f64)) * dir_z;
    if !seg_s.is_finite() || seg_s <= 0.0 || active.len() > MAX_MULTI_ESCAPE_ACTIVE {
        return None;
    }
    let mut intervals = [(0.0_f64, 0.0_f64, false); MAX_MULTI_ESCAPE_ACTIVE];
    let mut n_iv = 0usize;
    for obs in active {
        match obs.blocked_interval_on_segment(start, ray_end, radius) {
            None => {
                if obs.push_out_xz(ray_end, radius).is_some() {
                    if obs.push_out_xz(start, radius).is_some() {
                        return None;
                    }
                    intervals[n_iv] = (1.0, 1.0, true);
                    n_iv += 1;
                }
            }
            Some((t0, t1)) => {
                let a = dmath::clamp_f64(t0 as f64, 0.0, 1.0);
                let b = dmath::clamp_f64(t1 as f64, a, 1.0);
                let blocks_end = b >= 1.0 && obs.push_out_xz(ray_end, radius).is_some();
                if a <= 0.0 && blocks_end {
                    return None;
                }
                intervals[n_iv] = (a, b, blocks_end);
                n_iv += 1;
            }
        }
    }

    let mut t = 0.0_f64;
    for _ in 0..=n_iv {
        let mut advanced = false;
        for &(a, b, blocks_end) in &intervals[..n_iv] {
            if a <= t && (t < b || (blocks_end && t <= 1.0)) {
                if blocks_end {
                    return None;
                }
                if b > t {
                    t = b;
                    advanced = true;
                }
            }
        }
        if !advanced {
            break;
        }
    }
    if intervals[..n_iv]
        .iter()
        .any(|&(a, b, blocks_end)| a <= t && (t < b || (blocks_end && t >= 1.0)))
    {
        return None;
    }
    let mut t_hi = 1.0_f64;
    for &(a, _, _) in &intervals[..n_iv] {
        if a > t && a < t_hi {
            t_hi = a;
        }
    }
    Some((seg_s * t, seg_s * t_hi))
}

/// Resolves simultaneous multi-obstacle contacts left overlapping after the 3 sequential
/// Gauss–Seidel passes (e.g., an acute two-cylinder wedge where resolving the second obstacle
/// quantizes the agent back inside the first at the exact same representable `f32` point).
///
/// Only commits a position strictly clear of **all** obstacles on the connected walkable surface
/// without tunneling along the walkable surface through any obstacle clear at `cur_pos`, so
/// genuinely trapped agents (head-on pinches, closed obstacle pockets, wall traps) never drift or
/// deepen overlap.
fn try_multi_obstacle_escape(
    ctx: &MultiEscapeCtx<'_>,
    initial_active: &[ObstacleFootprint],
    max_pen: f32,
) -> Result<Option<(Vec3, Option<NavPoint>)>, Error> {
    if initial_active.len() < 2 {
        return Ok(None);
    }

    let bx = ctx.cur_pos.x as f64;
    let bz = ctx.cur_pos.z as f64;
    let base_ulp = dmath::max_f64(
        sym_ulp_f32(ctx.cur_pos.x) as f64,
        sym_ulp_f32(ctx.cur_pos.z) as f64,
    );
    let sloped_y_ulp = if ctx.snap_to_surface
        && let Some(np) = ctx.cur_np
        && ctx
            .mesh
            .polys()
            .get(np.poly as usize)
            .is_some_and(|p| p.aabb_min.y != p.aabb_max.y)
    {
        sym_ulp_f32(ctx.cur_pos.y) as f64
    } else {
        0.0
    };
    let grid_ulp = dmath::max_f64(base_ulp, sloped_y_ulp);

    // Separate strictly overlapping obstacles (`active`, genuine 180° half-plane constraints at
    // `cur_pos`) from strictly clear obstacles (`clear_blockers`, modeled via exact zero-trig
    // supporting tangent rays so they never falsely close an open escape cone). When only a single
    // obstacle strictly overlaps `cur_pos` (the post-`push_out_target_clear` stall in `#329`,
    // wall-assisted wedges, and head-on coaxial pinches), promote only exact 1-ULP opposing grazing
    // neighbors (`opposes_sole && is_one_ulp_grazing`) into `active` so clear opposing obstacles
    // (`8e-5 m` at origin or `1.6 cm` at `z = 99_970`) never close an open cone.
    let mut active = [initial_active[0]; MAX_MULTI_ESCAPE_ACTIVE];
    let mut n_active = 0usize;
    let mut clear_blockers = [initial_active[0]; MAX_MULTI_ESCAPE_ACTIVE];
    let mut n_clear_blockers = 0usize;
    for &obs in initial_active {
        if obs.push_out_xz(ctx.cur_pos, ctx.radius).is_some() {
            push_unique_obs(&mut active, &mut n_active, obs);
        }
    }
    if n_active == 0 {
        return Ok(None);
    }
    let promote_one_ulp_graze = n_active == 1;
    let sole_active_normal = if promote_one_ulp_graze {
        active[0].outward_normal_xz_f64(bx, bz)
    } else {
        None
    };
    for &obs in initial_active {
        if obs.push_out_xz(ctx.cur_pos, ctx.radius).is_some() {
            continue;
        }
        let opposes_sole = sole_active_normal.is_some_and(|sn| {
            obs.outward_normal_xz_f64(bx, bz)
                .is_some_and(|on| sn[0] * on[0] + sn[1] * on[1] < -1e-6)
        });
        if promote_one_ulp_graze
            && opposes_sole
            && is_one_ulp_grazing(&obs, ctx.cur_pos, ctx.radius)
        {
            push_unique_obs(&mut active, &mut n_active, obs);
        } else {
            push_unique_obs(&mut clear_blockers, &mut n_clear_blockers, obs);
        }
    }
    let promoted_grazing = promote_one_ulp_graze && n_active > 1;
    if (n_active + n_clear_blockers) < 2 {
        return Ok(None);
    }

    let max_pen_f64 = dmath::max_f64(max_pen as f64, 0.0);
    let max_coord_f64 = MAX_NAV_COORD as f64;
    let canon = |v: f32| if v == 0.0 { 0.0 } else { v };

    // Constrained fallback when `n_active == 1` promoted 1-ULP grazing obstacles that closed either
    // the half-plane cone or a wall-tangent escape: probes ONLY the sole strictly overlapping
    // obstacle's outward normal and wall tangents against `active[..1]` (treating promoted grazing
    // neighbors as `known_blockers` rather than `180°` half-plane walls, with no sideways tangent
    // jumps so coaxial antiparallel pinches remain strictly blocked).
    let probe_sole_active_fallback = |active_slice: &[ObstacleFootprint],
                                      geom_cap: f64|
     -> Result<Option<(Vec3, Option<NavPoint>)>, Error> {
        let Some([snx, snz]) = sole_active_normal else {
            return Ok(None);
        };
        let mut fb_best: Option<(f64, Vec3, Option<NavPoint>)> = None;
        // Intentionally keep `sole_cap` tight to `active[0]`'s own penetration depth (plus ULP
        // margin) so trapped pinches never leapfrog across distant geometry along `sole_normal`.
        let sole_cap = dmath::min_f64(
            MAX_MULTI_ESCAPE_DIST,
            dmath::max_f64(max_pen_f64 * 1.25 + grid_ulp * 4.0 + 1e-4, grid_ulp * 16.0),
        );
        let mut ignored_blocker = None;
        if let Some((p, np)) = ctx.probe_surface_ray(
            snx,
            snz,
            sole_cap,
            grid_ulp,
            &active_slice[..1],
            &active_slice[1..],
            &mut ignored_blocker,
        )? && let Some(d2) = multi_escape_better(ctx.cur_pos, p, fb_best)
        {
            fb_best = Some((d2, p, np));
        }
        if let Some((p, np)) = ctx.probe_wall_tangents(
            &[[snx, snz]],
            max_pen_f64,
            grid_ulp,
            geom_cap,
            &active_slice[..1],
            &active_slice[1..],
            &mut ignored_blocker,
        )? && let Some(d2) = multi_escape_better(ctx.cur_pos, p, fb_best)
        {
            fb_best = Some((d2, p, np));
        }
        Ok(fb_best.map(|(_, p, np)| (p, np)))
    };

    for round in 0..3 {
        let mut normals = [[0.0_f64; 2]; MAX_MULTI_ESCAPE_ACTIVE];
        let mut n_normals = 0usize;
        let mut min_obs_r = f64::INFINITY;
        for obs in &active[..n_active] {
            if let Some(n) = obs.outward_normal_xz_f64(bx, bz) {
                normals[n_normals] = n;
                n_normals += 1;
            }
            let r_i = match obs.kind {
                ObstacleShape::Cylinder => dmath::max_f64(obs.half_extents.x as f64, 0.0),
                ObstacleShape::Box => {
                    let hx = dmath::max_f64(obs.half_extents.x as f64, 0.0);
                    let hz = dmath::max_f64(obs.half_extents.z as f64, 0.0);
                    (hx * hx + hz * hz).sqrt()
                }
            } + dmath::max_f64(ctx.radius as f64, 0.0);
            if r_i < min_obs_r {
                min_obs_r = r_i;
            }
        }
        if !min_obs_r.is_finite() {
            min_obs_r = 0.0;
        }
        let geom_cap = dmath::max_f64(max_pen_f64 * 8.0, min_obs_r * 2.0) + 1.0;

        let Some(([wx, wz], cos_min)) = escape_cone_bisector_f64(&normals[..n_normals]) else {
            if round == 0 && promoted_grazing {
                return probe_sole_active_fallback(&active[..n_active], geom_cap);
            }
            return Ok(None);
        };

        // Include `2 * grid_ulp / cos_min` so acute wedges at large coordinates or elevated
        // sloped ramps widen to at least one full representable grid / re-projection cell.
        let linear_bound = if cos_min > 1e-4 {
            (max_pen_f64 + grid_ulp * 2.0) / cos_min
        } else {
            MAX_MULTI_ESCAPE_DIST
        };
        let ray_cap = dmath::min_f64(
            MAX_MULTI_ESCAPE_DIST,
            dmath::max_f64(
                dmath::min_f64(linear_bound * 1.25 + 1e-4, geom_cap),
                grid_ulp * 16.0,
            ),
        );

        let mut best: Option<(f64, Vec3, Option<NavPoint>)> = None;
        let mut new_blocker: Option<ObstacleFootprint> = None;
        let mut record_clear = |p: Vec3, np: Option<NavPoint>| {
            if let Some(d2) = multi_escape_better(ctx.cur_pos, p, best) {
                best = Some((d2, p, np));
            }
        };

        // 1a) Primary maximum-margin open-cone bisector ray from `cur_pos`, walking piecewise-
        //     linear connected polygon surface legs via `raycast_nav_checked`.
        if let Some((p, np)) = ctx.probe_surface_ray(
            wx,
            wz,
            ray_cap,
            grid_ulp,
            &active[..n_active],
            &clear_blockers[..n_clear_blockers],
            &mut new_blocker,
        )? {
            record_clear(p, np);
        }

        // 1b) Supporting tangent rays around every clear blocker discovered so far, filtered to
        //     stay strictly inside the open escape cone of `active`. Uses directional per-side
        //     tangency-normal padding (`tangent_ray_pad`); when padding pushes a tangent ray past
        //     `active`'s open cone or fails to land clearly, analytically clamps the ray between
        //     the unpadded tangent (`pad = 0`) and the exact active cone boundary (`u_cone`) at
        //     `0.5`, `0.25`, `0.75`, `0.875`, and `0.0` so mixed-magnitude `f32` quantization
        //     preserves positive clearance inside the open cone.
        for blocker in &clear_blockers[..n_clear_blockers] {
            let unpadded_rays = blocker_tangent_rays_f64(blocker, bx, bz, ctx.radius, 0.0);
            let min_active_dot = |[tx, tz]: [f64; 2]| -> f64 {
                let mut md = 2.0_f64;
                for nk in &normals[..n_normals] {
                    let dot = tx * nk[0] + tz * nk[1];
                    if dot < md {
                        md = dot;
                    }
                }
                md
            };
            let mut probe_tangent = |[tx, tz]: [f64; 2]| -> Result<bool, Error> {
                let min_dot = min_active_dot([tx, tz]);
                if min_dot <= 1e-6 {
                    return Ok(false);
                }
                let tan_lin = if min_dot > 1e-4 {
                    (max_pen_f64 + grid_ulp * 2.0) / min_dot
                } else {
                    MAX_MULTI_ESCAPE_DIST
                };
                let tan_cap = dmath::min_f64(
                    MAX_MULTI_ESCAPE_DIST,
                    dmath::max_f64(
                        dmath::min_f64(tan_lin * 1.25 + 1e-4, geom_cap),
                        grid_ulp * 16.0,
                    ),
                );
                if let Some((p, np)) = ctx.probe_surface_ray(
                    tx,
                    tz,
                    tan_cap,
                    grid_ulp,
                    &active[..n_active],
                    &clear_blockers[..n_clear_blockers],
                    &mut new_blocker,
                )? {
                    record_clear(p, np);
                    return Ok(true);
                }
                Ok(false)
            };
            for (side, unpadded) in unpadded_rays.into_iter().enumerate() {
                let Some(lo) = unpadded else {
                    continue;
                };
                let side_pad = tangent_ray_pad(lo, ctx.cur_pos);
                let padded_side =
                    blocker_tangent_rays_f64(blocker, bx, bz, ctx.radius, side_pad)[side];
                let padded_ok = match padded_side {
                    Some(hi) => probe_tangent(hi)?,
                    None => false,
                };
                if padded_ok {
                    continue;
                }
                if min_active_dot(lo) <= 1e-6 {
                    continue;
                }
                if let Some(hi) = padded_side {
                    let mut u_cone = 1.0_f64;
                    for nk in &normals[..n_normals] {
                        let d_lo = lo[0] * nk[0] + lo[1] * nk[1];
                        let d_hi = hi[0] * nk[0] + hi[1] * nk[1];
                        if d_hi < 0.0 && d_lo > 0.0 {
                            let uk = d_lo / (d_lo - d_hi);
                            if uk < u_cone {
                                u_cone = uk;
                            }
                        }
                    }
                    let mut found = false;
                    for frac in [0.5_f64, 0.25_f64, 0.75_f64, 0.875_f64] {
                        let u = frac * u_cone;
                        if let Some(mid) = normalize_xz_f64(
                            (1.0 - u) * lo[0] + u * hi[0],
                            (1.0 - u) * lo[1] + u * hi[1],
                        ) && probe_tangent(mid)?
                        {
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        let _ = probe_tangent(lo)?;
                    }
                } else {
                    let _ = probe_tangent(lo)?;
                }
            }
        }

        // 2) Exact `f64` boundary intersection corners for overlapping cylinder pairs in `active`
        //    (and pairs between `active` and nearby grazing `clear_blockers`, without ever adding
        //    clear blockers to `normals`).
        let corner_s_max = dmath::min_f64(
            ray_cap,
            dmath::max_f64(1e-2, (grid_ulp * 4.0) / dmath::max_f64(cos_min, 1e-3)),
        );
        let cur_poly_sloped = ctx.snap_to_surface
            && ctx.cur_np.is_some_and(|np| {
                ctx.mesh
                    .polys()
                    .get(np.poly as usize)
                    .is_some_and(|p| p.aabb_min.y != p.aabb_max.y)
            });
        let mut corner_obs = [active[0]; MAX_MULTI_ESCAPE_ACTIVE * 2];
        let mut n_corner_obs = n_active;
        corner_obs[..n_active].copy_from_slice(&active[..n_active]);
        for &cb in &clear_blockers[..n_clear_blockers] {
            let gm = obs_graze_margin(&cb, ctx.cur_pos);
            if cb.push_out_xz(ctx.cur_pos, ctx.radius + gm).is_some()
                && n_corner_obs < corner_obs.len()
            {
                corner_obs[n_corner_obs] = cb;
                n_corner_obs += 1;
            }
        }
        for i in 0..n_active {
            for j in (i + 1)..n_corner_obs {
                for corner in
                    circle_circle_intersections_f64(&corner_obs[i], &corner_obs[j], ctx.radius)
                        .into_iter()
                        .flatten()
                {
                    let cdx = corner[0] - bx;
                    let cdz = corner[1] - bz;
                    let c_dist_sq = cdx * cdx + cdz * cdz;
                    if c_dist_sq > ray_cap * ray_cap || cdx * wx + cdz * wz < -1e-6 {
                        continue;
                    }
                    let [cw_x, cw_z] = corner_obs[i]
                        .outward_normal_xz_f64(corner[0], corner[1])
                        .zip(corner_obs[j].outward_normal_xz_f64(corner[0], corner[1]))
                        .and_then(|(ni, nj)| normalize_xz_f64(ni[0] + nj[0], ni[1] + nj[1]))
                        .filter(|d| {
                            active[..n_active].iter().all(|obs| {
                                obs.outward_normal_xz_f64(corner[0], corner[1])
                                    .is_none_or(|nk| d[0] * nk[0] + d[1] * nk[1] > 1e-6)
                            })
                        })
                        .unwrap_or([wx, wz]);
                    let corner_dir_y = if cur_poly_sloped
                        && let Some(np) = ctx.cur_np
                        && let Some(c_start) = try_connected_surface_point(
                            ctx.mesh,
                            np,
                            Vec3::new(
                                canon(dmath::clamp_f64(corner[0], -max_coord_f64, max_coord_f64)
                                    as f32),
                                canon(ctx.cur_pos.y),
                                canon(dmath::clamp_f64(corner[1], -max_coord_f64, max_coord_f64)
                                    as f32),
                            ),
                            ctx.area_mask,
                        )
                        && let Some(c_end) = try_connected_surface_point(
                            ctx.mesh,
                            c_start,
                            Vec3::new(
                                canon(dmath::clamp_f64(
                                    corner[0] + cw_x * corner_s_max,
                                    -max_coord_f64,
                                    max_coord_f64,
                                ) as f32),
                                c_start.pos.y,
                                canon(dmath::clamp_f64(
                                    corner[1] + cw_z * corner_s_max,
                                    -max_coord_f64,
                                    max_coord_f64,
                                ) as f32),
                            ),
                            ctx.area_mask,
                        ) {
                        let cs = ((c_end.pos.x as f64) - (c_start.pos.x as f64)) * cw_x
                            + ((c_end.pos.z as f64) - (c_start.pos.z as f64)) * cw_z;
                        if cs > 1e-12 {
                            ((c_end.pos.y as f64) - (c_start.pos.y as f64)) / cs
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    if let Some((p, np)) = ctx.probe_ray(
                        EscapeRay {
                            anchor_x: corner[0],
                            anchor_z: corner[1],
                            dir_x: cw_x,
                            dir_z: cw_z,
                            dir_y: corner_dir_y,
                            s_init: 0.0,
                            s_max: corner_s_max,
                        },
                        &active[..n_active],
                        &clear_blockers[..n_clear_blockers],
                        None,
                        &mut new_blocker,
                    )? {
                        record_clear(p, np);
                    }
                }
            }
        }

        // 3) Wall-assisted escape along any nearby blocking boundary edge of `cur_np.poly` whose
        //    tangent lies strictly inside the open escape cone of every active obstacle.
        if let Some((p, np)) = ctx.probe_wall_tangents(
            &normals[..n_normals],
            max_pen_f64,
            grid_ulp,
            geom_cap,
            &active[..n_active],
            &clear_blockers[..n_clear_blockers],
            &mut new_blocker,
        )? {
            record_clear(p, np);
        }

        if let Some((_, p, np)) = best {
            return Ok(Some((p, np)));
        }

        if round == 0
            && promoted_grazing
            && let Some((p, np)) = probe_sole_active_fallback(&active[..n_active], geom_cap)?
        {
            return Ok(Some((p, np)));
        }

        if let Some(nb) = new_blocker {
            // Only a blocker strictly overlapping `cur_pos` is a genuine 180° half-plane wall at
            // `cur_pos`; every strictly clear newly discovered blocker enters `clear_blockers` so
            // it generates supporting tangent rays instead of falsely closing the open escape cone.
            let added = if nb.push_out_xz(ctx.cur_pos, ctx.radius).is_some() {
                push_unique_obs(&mut active, &mut n_active, nb)
            } else {
                push_unique_obs(&mut clear_blockers, &mut n_clear_blockers, nb)
            };
            if added {
                continue;
            }
        }
        break;
    }

    Ok(None)
}

/// Classifies whether `legs[k_enter..]` (entering `obs` at `(k_enter, t0_enter)`) crosses
/// `obs` rather than performing a benign shallow near-side/same-face slide.
///
/// Treats the step as a crossing when it exits `obs` after entry, enters on a stepped riser,
/// enters vertically across `y_lo`/`y_hi` into the exact-`Exp` open XZ footprint, crosses a
/// cylinder's far half-space, crosses a box's opposite face, deflects `> 60°` (`dot < 0.5`)
/// between entry and exit outward normals (catching near-`90°` flat-face and corner-cap wraps
/// onto perpendicular faces), enters the solid box core `[-hx, hx] × [-hz, hz]` through one
/// face and exits/pushes out through a mismatched face (`dot < 0.7`), or cuts past the
/// dominant entry-normal box core midline; shallow same-face slides and exterior non-core cap
/// slides within `60°` of the entry normal that do not cross opposite faces remain allowed.
fn surface_legs_cross_obstacle(
    obs: &ObstacleFootprint,
    legs: &[SurfaceLeg],
    k_enter: usize,
    t0_enter: f32,
    exited_after_entry: bool,
    moved_pos: Vec3,
    radius: f32,
) -> bool {
    if exited_after_entry || legs[k_enter].is_riser {
        return true;
    }
    let leg = legs[k_enter];
    let y_lo = obs.min_y as f64 - 0.5;
    let y_hi = obs.max_y as f64 + 0.5;
    let ay = leg.a.y as f64;
    let by = leg.b.y as f64;
    let dy = by - ay;
    let y_entry = if dy == 0.0 && (ay == y_lo || ay == y_hi) {
        Some((leg.a.x as f64, leg.a.z as f64))
    } else if dy > 0.0 && ay <= y_lo && by > y_lo {
        let (_, yx, yz) = crate::query::clip_y_plane(
            [leg.a.x as f64, leg.a.z as f64],
            [leg.b.x as f64, leg.b.z as f64],
            y_lo - ay,
            by - y_lo,
            dy,
        );
        Some((yx, yz))
    } else if dy < 0.0 && ay >= y_hi && by < y_hi {
        let (_, yx, yz) = crate::query::clip_y_plane(
            [leg.a.x as f64, leg.a.z as f64],
            [leg.b.x as f64, leg.b.z as f64],
            ay - y_hi,
            y_hi - by,
            -dy,
        );
        Some((yx, yz))
    } else {
        None
    };
    if y_entry.is_some_and(|(yx, yz)| obs.contains_open_xz_f64(yx, yz, radius as f64)) {
        return true;
    }

    let t0 = t0_enter as f64;
    let ex = leg.a.x as f64 + (leg.b.x as f64 - leg.a.x as f64) * t0;
    let ez = leg.a.z as f64 + (leg.b.z as f64 - leg.a.z as f64) * t0;
    match obs.kind {
        ObstacleShape::Cylinder => {
            let cx = obs.center.x as f64;
            let cz = obs.center.z as f64;
            let is_far_cyl = |pt: Vec3| -> bool {
                if let Some([nx, nz]) = obs.outward_normal_xz_f64(ex, ez) {
                    let ox = pt.x as f64 - cx;
                    let oz = pt.z as f64 - cz;
                    nx * ox + nz * oz <= 0.0
                } else {
                    true
                }
            };
            is_far_cyl(moved_pos) || legs[k_enter..].iter().any(|l| is_far_cyl(l.b))
        }
        ObstacleShape::Box => {
            let ux_raw = obs.axis_x.x as f64;
            let uz_raw = obs.axis_x.z as f64;
            let wx_raw = obs.axis_z.x as f64;
            let wz_raw = obs.axis_z.z as f64;
            let u_len = (ux_raw * ux_raw + uz_raw * uz_raw).sqrt();
            let w_len = (wx_raw * wx_raw + wz_raw * wz_raw).sqrt();
            if !u_len.is_finite() || !w_len.is_finite() || u_len <= 1e-12 || w_len <= 1e-12 {
                return true;
            }
            let hx = obs.half_extents.x as f64;
            let hz = obs.half_extents.z as f64;
            let r_f64 = dmath::max_f64(radius as f64, 0.0);
            let cx = obs.center.x as f64;
            let cz = obs.center.z as f64;
            let (ux, uz) = (ux_raw / u_len, uz_raw / u_len);
            let (wx, wz) = (wx_raw / w_len, wz_raw / w_len);

            // Check actual solid-core `[-hx, hx] × [-hz, hz]` face entry/exit along every
            // post-entry leg clipped to `[y_lo, y_hi]` in `f64` (independent of `t0_enter`
            // 1-ULP rounding and corner-cap Voronoi classification).
            const FACE_NEG_X: u8 = 1;
            const FACE_POS_X: u8 = 2;
            const FACE_NEG_Z: u8 = 4;
            const FACE_POS_Z: u8 = 8;
            let clip_core = |ax: f64, az: f64, bx: f64, bz: f64| -> Option<(f64, u8, u8)> {
                let mut s0 = 0.0_f64;
                let mut s1 = 1.0_f64;
                let mut em = 0u8;
                let mut xm = 0u8;
                let dx = bx - ax;
                if dx == 0.0 {
                    if ax < -hx || ax > hx {
                        return None;
                    }
                } else {
                    let (lo, hi, lb, hb) = if dx > 0.0 {
                        ((-hx - ax) / dx, (hx - ax) / dx, FACE_NEG_X, FACE_POS_X)
                    } else {
                        ((hx - ax) / dx, (-hx - ax) / dx, FACE_POS_X, FACE_NEG_X)
                    };
                    if lo > s0 {
                        s0 = lo;
                        em = lb;
                    } else if lo == s0 && lo > 0.0 {
                        em |= lb;
                    }
                    if hi < s1 {
                        s1 = hi;
                        xm = hb;
                    } else if hi == s1 && hi < 1.0 {
                        xm |= hb;
                    }
                }
                let dz = bz - az;
                if dz == 0.0 {
                    if az < -hz || az > hz {
                        return None;
                    }
                } else {
                    let (lo, hi, lb, hb) = if dz > 0.0 {
                        ((-hz - az) / dz, (hz - az) / dz, FACE_NEG_Z, FACE_POS_Z)
                    } else {
                        ((hz - az) / dz, (-hz - az) / dz, FACE_POS_Z, FACE_NEG_Z)
                    };
                    if lo > s0 {
                        s0 = lo;
                        em = lb;
                    } else if lo == s0 && lo > 0.0 {
                        em |= lb;
                    }
                    if hi < s1 {
                        s1 = hi;
                        xm = hb;
                    } else if hi == s1 && hi < 1.0 {
                        xm |= hb;
                    }
                }
                if s0 > s1 || (s0 == s1 && hx > 0.0 && hz > 0.0) {
                    return None;
                }
                if s0 == 0.0 && em == 0 {
                    if ax == -hx {
                        em |= FACE_NEG_X;
                    }
                    if ax == hx {
                        em |= FACE_POS_X;
                    }
                    if az == -hz {
                        em |= FACE_NEG_Z;
                    }
                    if az == hz {
                        em |= FACE_POS_Z;
                    }
                }
                Some((s0, em, xm))
            };

            let mut first_core_mask = 0u8;
            let mut first_core_leg: Option<usize> = None;
            for (rel_k, l) in legs[k_enter..].iter().enumerate() {
                if !l.a.is_finite() || !l.b.is_finite() {
                    return true;
                }
                let Some((_, sax, saz, _, sbx, sbz, _)) =
                    crate::query::clip_segment_y_band(l.a, l.b, y_lo, y_hi)
                else {
                    continue;
                };
                let aox = sax - cx;
                let aoz = saz - cz;
                let box_x = sbx - cx;
                let box_z = sbz - cz;
                let ax = aox * ux_raw + aoz * uz_raw;
                let az = aox * wx_raw + aoz * wz_raw;
                let bx = box_x * ux_raw + box_z * uz_raw;
                let bz = box_x * wx_raw + box_z * wz_raw;
                if let Some((s0, em, xm)) = clip_core(ax, az, bx, bz) {
                    if first_core_mask == 0 {
                        if em == 0 {
                            // First solid-core leg started strictly inside the XZ core
                            // (e.g. vertical ramp entry or `r == 0` exact-face 1-ULP rounding).
                            return true;
                        }
                        first_core_mask = em;
                        first_core_leg = Some(k_enter + rel_k);
                    } else if s0 > 0.0 && (em & !first_core_mask) != 0 {
                        return true;
                    }
                    if (xm & !first_core_mask) != 0 {
                        return true;
                    }
                }
            }

            let eox = ex - cx;
            let eoz = ez - cz;
            let raw_enter_x = eox * ux_raw + eoz * uz_raw;
            let raw_enter_z = eox * wx_raw + eoz * wz_raw;
            let inflated_cap_entry =
                r_f64 > 0.0 && (raw_enter_x.abs() > hx || raw_enter_z.abs() > hz);
            let corner_r0_normal = if !inflated_cap_entry && first_core_mask.count_ones() > 1 {
                let unit_rev = |a: Vec3, b: Vec3| -> Option<[f64; 2]> {
                    let rx = a.x as f64 - b.x as f64;
                    let rz = a.z as f64 - b.z as f64;
                    let rlen = (rx * rx + rz * rz).sqrt();
                    (rlen > 1e-12).then_some([rx / rlen, rz / rlen])
                };
                // Walk backward over contiguous zero-XZ legs (e.g. vertical risers or
                // zero-length vertex-kiss legs) to recover the true incoming approach normal.
                let prev_normal = if t0_enter == 0.0 {
                    let mut found = None;
                    let mut k = k_enter;
                    while k > 0 && legs[k - 1].b == legs[k].a {
                        k -= 1;
                        if let Some(n) = unit_rev(legs[k].a, legs[k].b) {
                            found = Some(n);
                            break;
                        }
                    }
                    found
                } else {
                    None
                };
                prev_normal.or_else(|| unit_rev(leg.a, leg.b))
            } else {
                None
            };
            if let Some(core_k) = first_core_leg {
                // Whenever the inflated entry lies outside the core (`r > 0`) or the core entry
                // hits an exact corner (`first_core_mask` sets both orthogonal faces), require
                // agreement (`>= 0.7`) with the actual outward entry normal so an approach
                // predominantly from one face cannot wrap a rounded corner cap or tunnel through
                // the corner and eject out the perpendicular face.
                let check_entry_normal = inflated_cap_entry || first_core_mask.count_ones() > 1;
                let entry_normal = if inflated_cap_entry {
                    obs.outward_normal_xz_f64(ex, ez)
                } else {
                    corner_r0_normal
                };
                let core_face_mismatch = |pt: Vec3| -> bool {
                    match obs.outward_normal_xz_f64(pt.x as f64, pt.z as f64) {
                        Some([nx_end, nz_end]) => {
                            if check_entry_normal {
                                let Some([nx_in, nz_in]) = entry_normal else {
                                    return true;
                                };
                                if nx_in * nx_end + nz_in * nz_end < 0.7 {
                                    return true;
                                }
                            }
                            let du = nx_end * ux + nz_end * uz;
                            let dw = nx_end * wx + nz_end * wz;
                            let mut best_dot = -2.0_f64;
                            if (first_core_mask & FACE_NEG_X) != 0 {
                                best_dot = dmath::max_f64(best_dot, -du);
                            }
                            if (first_core_mask & FACE_POS_X) != 0 {
                                best_dot = dmath::max_f64(best_dot, du);
                            }
                            if (first_core_mask & FACE_NEG_Z) != 0 {
                                best_dot = dmath::max_f64(best_dot, -dw);
                            }
                            if (first_core_mask & FACE_POS_Z) != 0 {
                                best_dot = dmath::max_f64(best_dot, dw);
                            }
                            best_dot < 0.7
                        }
                        None => true,
                    }
                };
                if core_face_mismatch(moved_pos)
                    || legs[core_k..].iter().any(|l| core_face_mismatch(l.b))
                {
                    return true;
                }
            }

            let is_far_box = |pt: Vec3| -> bool {
                let ox = pt.x as f64 - cx;
                let oz = pt.z as f64 - cz;
                if ox == 0.0 && oz == 0.0 {
                    return true;
                }
                let Some([nx_enter, nz_enter]) =
                    corner_r0_normal.or_else(|| obs.outward_normal_xz_f64(ex, ez))
                else {
                    return true;
                };
                let Some([nx_end, nz_end]) = obs.outward_normal_xz_f64(pt.x as f64, pt.z as f64)
                else {
                    return true;
                };
                let dot = nx_enter * nx_end + nz_enter * nz_end;
                if dot < 0.5 {
                    return true;
                }
                let raw_end_x = ox * ux_raw + oz * uz_raw;
                let raw_end_z = ox * wx_raw + oz * wz_raw;
                let in_core = raw_end_x.abs() <= hx && raw_end_z.abs() <= hz;
                let crossed_opposite_face = (raw_enter_x <= -hx && raw_end_x > hx)
                    || (raw_enter_x >= hx && raw_end_x < -hx)
                    || (raw_enter_z <= -hz && raw_end_z > hz)
                    || (raw_enter_z >= hz && raw_end_z < -hz);
                if crossed_opposite_face || (in_core && inflated_cap_entry && dot < 0.7) {
                    true
                } else if !in_core {
                    false
                } else {
                    let nl_x = nx_enter * ux + nz_enter * uz;
                    let nl_z = nx_enter * wx + nz_enter * wz;
                    let l_end_x = ox * ux + oz * uz;
                    let l_end_z = ox * wx + oz * wz;
                    if nl_x.abs() > nl_z.abs() + 1e-9 {
                        nl_x * l_end_x <= 0.0
                    } else if nl_z.abs() > nl_x.abs() + 1e-9 {
                        nl_z * l_end_z <= 0.0
                    } else {
                        nl_x * l_end_x <= 0.0 || nl_z * l_end_z <= 0.0
                    }
                }
            };
            is_far_box(moved_pos) || legs[k_enter..].iter().any(|l| is_far_box(l.b))
        }
    }
}

/// Prevents an integrated step from tunneling from a clear start through the interior
/// of any stationary local obstacle (to the clear far side, far rim, far half-space,
/// `> 60°` normal-deflected face/cap wrap, mismatched solid-core face, dominant
/// entry-normal box core midline, or vertical Y-band interior — up to `move_along_surface_traced`'s
/// `<= 1e-4 m` wall-pullback chord offset near boundary walls), while leaving genuine
/// tangents, different vertical decks, already-overlapping starts, and shallow
/// near-side/same-face slides completely unchanged.
#[cfg(test)]
fn clamp_surface_legs_by_obstacles(
    mesh: &NavMesh,
    legs: &[SurfaceLeg],
    moved_pos: Vec3,
    moved_np: Option<NavPoint>,
    radius: f32,
    candidates: &Obstacles<'_>,
    snap_to_surface: bool,
) -> (Vec3, Option<NavPoint>) {
    let (pos, np, _) = clamp_surface_legs_by_obstacles_with_pinch(
        mesh,
        legs,
        moved_pos,
        moved_np,
        radius,
        candidates.unfiltered(),
        snap_to_surface,
    );
    (pos, np)
}

/// Same as [`clamp_surface_legs_by_obstacles`], also returning `step_halted == true` when
/// obstacle clamping (either a single-obstacle crossing or a promoted multi-obstacle non-dominated
/// pinch) stalls a non-zero step (`moved_pos != start_ref`) back to `start_ref`'s exact 3D
/// coordinates so Steps 5 and 6 zero phantom velocity even when local steering avoidance is
/// disabled (`avoidance_weight == 0.0` or `avoidance_iterations == 0`).
fn clamp_surface_legs_by_obstacles_with_pinch(
    mesh: &NavMesh,
    legs: &[SurfaceLeg],
    moved_pos: Vec3,
    moved_np: Option<NavPoint>,
    radius: f32,
    candidates: ObstacleView<'_>,
    snap_to_surface: bool,
) -> (Vec3, Option<NavPoint>, bool) {
    if legs.is_empty() || candidates.is_empty() {
        return (moved_pos, moved_np, false);
    }
    let start_ref = legs[0].a;
    let mut min_x = start_ref.x;
    let mut max_x = start_ref.x;
    let mut min_z = start_ref.z;
    let mut max_z = start_ref.z;
    let mut all_finite = start_ref.is_finite();
    for leg in legs {
        if !leg.a.is_finite() || !leg.b.is_finite() {
            all_finite = false;
            break;
        }
        min_x = dmath::min(min_x, dmath::min(leg.a.x, leg.b.x));
        max_x = dmath::max(max_x, dmath::max(leg.a.x, leg.b.x));
        min_z = dmath::min(min_z, dmath::min(leg.a.z, leg.b.z));
        max_z = dmath::max(max_z, dmath::max(leg.a.z, leg.b.z));
    }
    let (bb_min, bb_max) = if all_finite {
        (Vec3::new(min_x, 0.0, min_z), Vec3::new(max_x, 0.0, max_z))
    } else {
        (Vec3::splat(f32::NAN), Vec3::splat(f32::NAN))
    };

    let mut best: Option<(usize, f32)> = None;
    let mut crossed: Vec<ObstacleFootprint> = Vec::new();
    let mut non_crossing: Vec<(usize, f32, ObstacleFootprint)> = Vec::new();

    candidates.visit_segment(bb_min, bb_max, radius, |obs| {
        // Never freeze an already-overlapping start; let `push_out_obstacles_on_surface` escape it.
        if obs.push_out_xz(start_ref, radius).is_some() {
            return;
        }
        let mut first_entry: Option<(usize, f32)> = None;
        let mut exited_after_entry = false;
        for (k, leg) in legs.iter().enumerate() {
            if first_entry.is_none() {
                if let Some((t0, t1)) = obs.blocked_interval_on_segment(leg.a, leg.b, radius) {
                    first_entry = Some((k, t0));
                    if t1 < 1.0 || obs.push_out_xz(leg.b, radius).is_none() {
                        exited_after_entry = true;
                        break;
                    }
                }
            } else if obs.push_out_xz(leg.b, radius).is_none() {
                exited_after_entry = true;
                break;
            }
        }
        let Some((k_enter, t0_enter)) = first_entry else {
            return;
        };
        if !surface_legs_cross_obstacle(
            obs,
            legs,
            k_enter,
            t0_enter,
            exited_after_entry,
            moved_pos,
            radius,
        ) {
            if obs.push_out_xz(moved_pos, radius).is_some() {
                non_crossing.push((k_enter, t0_enter, *obs));
            }
            return;
        }
        crossed.push(*obs);
        let better = match best {
            None => true,
            Some((bk, bt)) => k_enter < bk || (k_enter == bk && t0_enter < bt),
        };
        if better {
            best = Some((k_enter, t0_enter));
        }
    });

    // When a step from a clear start finishes simultaneously inside >= 2 non-crossing obstacles
    // where at least one pair is not dominated by a shared convex half-space (e.g., an acute
    // pinch or V-wedge rather than flush coplanar composite-wall boxes or duplicate/nested
    // obstacles), or when another obstacle already crossed on the same step, promote all
    // overlapping `non_crossing` obstacles so backoff stops strictly clear of every participating
    // obstacle while preserving single-wall and flush coplanar composite-wall sliding.
    let has_non_parallel_pinch = non_crossing.len() >= 2 && {
        let mut found = false;
        'pair: for i in 0..non_crossing.len() {
            let obs_a = non_crossing[i].2;
            let na = obs_a.outward_normal_xz_f64(moved_pos.x as f64, moved_pos.z as f64);
            for &(_, _, obs_b) in &non_crossing[(i + 1)..] {
                let nb = obs_b.outward_normal_xz_f64(moved_pos.x as f64, moved_pos.z as f64);
                let non_dominated = match (na, nb) {
                    (Some(na), Some(nb)) => !pair_is_dominated_by_halfspace(&obs_a, na, &obs_b, nb),
                    _ => !same_obstacle_footprint(&obs_a, &obs_b),
                };
                if non_dominated {
                    found = true;
                    break 'pair;
                }
            }
        }
        found
    };
    if has_non_parallel_pinch || best.is_some() {
        for (k_nc, t0_nc, obs_nc) in non_crossing {
            crossed.push(obs_nc);
            let better = match best {
                None => true,
                Some((bk, bt)) => k_nc < bk || (k_nc == bk && t0_nc < bt),
            };
            if better {
                best = Some((k_nc, t0_nc));
            }
        }
    }

    let Some((k_best, t0_best)) = best else {
        return (moved_pos, moved_np, false);
    };

    let leg = legs[k_best];
    let make_np = |pos: Vec3, poly: Option<u32>| -> Option<NavPoint> {
        if snap_to_surface {
            poly.map(|p| NavPoint {
                pos,
                poly: p,
                dist_sq: 0.0,
            })
        } else {
            None
        }
    };

    let is_clear_of_crossed = |a: Vec3, cand: Vec3| -> bool {
        crossed.iter().all(|obs| {
            obs.push_out_xz(cand, radius).is_none()
                && obs.blocked_interval_on_segment(a, cand, radius).is_none()
        })
    };

    let canon_vec3 = |v: Vec3| {
        Vec3::new(
            canon_zero_f32(v.x),
            canon_zero_f32(v.y),
            canon_zero_f32(v.z),
        )
    };

    let snap_on_poly = |poly: Option<u32>, raw: Vec3| -> Vec3 {
        let clamped = if snap_to_surface
            && !mesh.is_empty()
            && let Some(p) = poly
        {
            clamp_nav_pos(mesh.closest_point_on_poly(p, raw).0)
        } else {
            clamp_nav_pos(raw)
        };
        canon_vec3(clamped)
    };

    let finish = |pos: Vec3, np: Option<NavPoint>| -> (Vec3, Option<NavPoint>, bool) {
        let step_halted = pos == start_ref && moved_pos != start_ref;
        (pos, np, step_halted)
    };

    let safe_start = || -> (Vec3, Option<NavPoint>, bool) {
        let snapped = snap_on_poly(legs[0].poly, start_ref);
        if is_clear_of_crossed(start_ref, snapped) {
            finish(snapped, make_np(snapped, legs[0].poly))
        } else {
            finish(canon_vec3(clamp_nav_pos(start_ref)), None)
        }
    };

    if leg.is_riser {
        // Vertical stepped riser: stop cleanly on the pre-riser surface point.
        let pos = snap_on_poly(leg.poly, leg.a);
        if is_clear_of_crossed(leg.a, pos) {
            return finish(pos, make_np(pos, leg.poly));
        }
        return safe_start();
    }

    let backoff_on_leg =
        |target_leg: SurfaceLeg, start_t: f64| -> Option<(Vec3, Option<NavPoint>)> {
            let mut t_cand = dmath::clamp_f64(start_t, 0.0, 1.0);
            for step in 0..25u32 {
                let px = (target_leg.a.x as f64
                    + (target_leg.b.x as f64 - target_leg.a.x as f64) * t_cand)
                    as f32;
                let py = (target_leg.a.y as f64
                    + (target_leg.b.y as f64 - target_leg.a.y as f64) * t_cand)
                    as f32;
                let pz = (target_leg.a.z as f64
                    + (target_leg.b.z as f64 - target_leg.a.z as f64) * t_cand)
                    as f32;
                let raw = Vec3::new(canon_zero_f32(px), canon_zero_f32(py), canon_zero_f32(pz));
                let cand = snap_on_poly(target_leg.poly, raw);
                if is_clear_of_crossed(target_leg.a, cand) {
                    return Some((cand, make_np(cand, target_leg.poly)));
                }
                if t_cand == 0.0 {
                    break;
                }
                // Exponentially back off toward `target_leg.a` (from 1e-7 across the full `[0, 1]`
                // range) so 1-ULP `f32` or `closest_point_on_poly` drift never leaves `cand` inside
                // any crossed obstacle.
                let back = if step >= 23 {
                    t_cand
                } else {
                    dmath::max_f64(1e-7, (1u64 << step) as f64 * 1e-7)
                };
                t_cand = dmath::max_f64(0.0, t_cand - back);
            }
            None
        };

    if let Some((pos, np)) = backoff_on_leg(leg, t0_best as f64) {
        return finish(pos, np);
    }

    // When `leg` entered at exact `t0 == 0.0` (e.g. a ramp-to-flat-deck knee at `y == y_lo`),
    // back off smoothly from `t = 1.0` along the preceding non-riser leg before falling back
    // all the way to `start_ref`.
    if k_best > 0 && t0_best == 0.0 {
        let prev = legs[k_best - 1];
        if !prev.is_riser
            && prev.b == leg.a
            && let Some((pos, np)) = backoff_on_leg(prev, 1.0)
        {
            return finish(pos, np);
        }
    }

    // `t_cand == 0.0` (`leg.a`) was already tested on the final backoff step; fall back to
    // `start_ref` (guaranteed clear of all crossed obstacles).
    safe_start()
}

/// Evaluates the translation-invariant `f64` XZ half-extent `max_{x in core(obs)} ((x - center) · n)`
/// of an obstacle's uninflated solid core along unit direction `[nx, nz]`, paired with its extent
/// scale (`hr` for cylinders, `hx + hz` for boxes). Returns `None` for non-finite inputs, negative
/// half-extents, or sheared/non-orthonormal box axes.
#[inline]
fn obstacle_extent_along_xz_f64(obs: &ObstacleFootprint, nx: f64, nz: f64) -> Option<(f64, f64)> {
    if !obs.is_finite_footprint() || !nx.is_finite() || !nz.is_finite() {
        return None;
    }
    match obs.kind {
        ObstacleShape::Cylinder => {
            let hr = obs.half_extents.x as f64;
            if hr < 0.0 {
                return None;
            }
            Some((hr, hr))
        }
        ObstacleShape::Box => {
            let hx = obs.half_extents.x as f64;
            let hz = obs.half_extents.z as f64;
            if hx < 0.0 || hz < 0.0 {
                return None;
            }
            let ux = obs.axis_x.x as f64;
            let uz = obs.axis_x.z as f64;
            let wx = obs.axis_z.x as f64;
            let wz = obs.axis_z.z as f64;
            let u2 = ux * ux + uz * uz;
            let w2 = wx * wx + wz * wz;
            let uw = ux * wx + uz * wz;
            if (u2 - 1.0).abs() > 1e-5 || (w2 - 1.0).abs() > 1e-5 || uw.abs() > 1e-5 {
                return None;
            }
            let ext = (ux * nx + uz * nz).abs() * hx + (wx * nx + wz * nz).abs() * hz;
            let scale = hx + hz;
            (ext.is_finite() && scale.is_finite()).then_some((ext, scale))
        }
    }
}

/// Returns `true` when two obstacles do not form a genuine multi-obstacle pinch because either:
/// 1. they are identical footprints,
/// 2. one obstacle's entire solid core lies behind the other's supporting tangent hyperplane
///    (`(c_B - c_A) · n_A + ext_B(n_A) <= ext_A(n_A) + tol` or symmetrically along `n_B`), or
/// 3. both are orthonormal axis-aligned or rotated `Box` obstacles with aligned local frames
///    sharing a coplanar front face (`|dc · n_face + ext_B(n_face) - ext_A(n_face)| <= tol_n`)
///    and zero gap beyond `f32` placement quantization (`lateral_slit <= slit_tol`), handling
///    `<= 1 ULP` diagonal placement slits between rotated flush composite-wall segments.
///
/// Evaluated in relative coordinates `dc = b.center - a.center` so world-coordinate offsets cancel
/// cleanly, with tolerances derived solely from center `f32` placement rounding (`sym_ulp_f32`)
/// and box extent quantization rather than world-coordinate magnitude. Conservatively returns
/// `false` if either obstacle has sheared/non-orthonormal box axes or non-finite ULP bounds.
#[inline]
fn pair_is_dominated_by_halfspace(
    a: &ObstacleFootprint,
    na: [f64; 2],
    b: &ObstacleFootprint,
    nb: [f64; 2],
) -> bool {
    if same_obstacle_footprint(a, b) {
        return true;
    }
    let (Some(na), Some(nb)) = (
        normalize_2d_f64(na[0], na[1]),
        normalize_2d_f64(nb[0], nb[1]),
    ) else {
        return false;
    };
    let dc_x = b.center.x as f64 - a.center.x as f64;
    let dc_z = b.center.z as f64 - a.center.z as f64;
    if !dc_x.is_finite() || !dc_z.is_finite() {
        return false;
    }
    let ulp_x = sym_ulp_f32(a.center.x) as f64 + sym_ulp_f32(b.center.x) as f64;
    let ulp_z = sym_ulp_f32(a.center.z) as f64 + sym_ulp_f32(b.center.z) as f64;
    if !ulp_x.is_finite() || !ulp_z.is_finite() {
        return false;
    }
    let tol_along = |n: [f64; 2], ext_sum: f64| -> f64 {
        let c_err = 0.5 * (ulp_x * n[0].abs() + ulp_z * n[1].abs());
        dmath::max_f64(1e-6, 1.5 * c_err + 8.0 * (f32::EPSILON as f64) * ext_sum)
    };
    let a_na = obstacle_extent_along_xz_f64(a, na[0], na[1]);
    let b_na = obstacle_extent_along_xz_f64(b, na[0], na[1]);
    if let (Some((ext_aa, scale_a)), Some((ext_ba, scale_b))) = (a_na, b_na) {
        let gap_ba = dc_x * na[0] + dc_z * na[1] + ext_ba - ext_aa;
        let tol = tol_along(na, scale_a + scale_b);
        if tol.is_finite() && gap_ba <= tol {
            return true;
        }
    }
    let b_nb = obstacle_extent_along_xz_f64(b, nb[0], nb[1]);
    let a_nb = obstacle_extent_along_xz_f64(a, nb[0], nb[1]);
    if let (Some((ext_bb, scale_b)), Some((ext_ab, scale_a))) = (b_nb, a_nb) {
        let gap_ab = -dc_x * nb[0] - dc_z * nb[1] + ext_ab - ext_bb;
        let tol = tol_along(nb, scale_a + scale_b);
        if tol.is_finite() && gap_ab <= tol {
            return true;
        }
    }
    // Symmetric `Box`–`Box` coplanar-seam check for frame-aligned flush composite walls whose
    // `f32` center rounding leaves a `<= 1 ULP` seam slit (where both rounded corner-cap normals
    // tilt slightly toward each other and get lever-multiplied by `hx` in `gap_ba`/`gap_ab`).
    if a.kind == ObstacleShape::Box
        && b.kind == ObstacleShape::Box
        && a_na.is_some()
        && b_na.is_some()
    {
        let check_frame =
            |host: &ObstacleFootprint, other: &ObstacleFootprint, rel_x: f64, rel_z: f64| -> bool {
                let (Some(u), Some(w), Some(ou), Some(ow)) = (
                    normalize_2d_f64(host.axis_x.x as f64, host.axis_x.z as f64),
                    normalize_2d_f64(host.axis_z.x as f64, host.axis_z.z as f64),
                    normalize_2d_f64(other.axis_x.x as f64, other.axis_x.z as f64),
                    normalize_2d_f64(other.axis_z.x as f64, other.axis_z.z as f64),
                ) else {
                    return false;
                };
                let aligned = (u[0] * ou[0] + u[1] * ou[1]).abs() >= 1.0 - 1e-5
                    || (u[0] * ow[0] + u[1] * ow[1]).abs() >= 1.0 - 1e-5;
                if !aligned {
                    return false;
                }
                for (nf, tf) in [(u, w), ([-u[0], -u[1]], w), (w, u), ([-w[0], -w[1]], u)] {
                    if na[0] * nf[0] + na[1] * nf[1] <= 0.5 || nb[0] * nf[0] + nb[1] * nf[1] <= 0.5
                    {
                        continue;
                    }
                    let (
                        Some((ext_h_n, scale_h)),
                        Some((ext_o_n, scale_o)),
                        Some((ext_h_t, _)),
                        Some((ext_o_t, _)),
                    ) = (
                        obstacle_extent_along_xz_f64(host, nf[0], nf[1]),
                        obstacle_extent_along_xz_f64(other, nf[0], nf[1]),
                        obstacle_extent_along_xz_f64(host, tf[0], tf[1]),
                        obstacle_extent_along_xz_f64(other, tf[0], tf[1]),
                    )
                    else {
                        continue;
                    };
                    let face_delta = (rel_x * nf[0] + rel_z * nf[1] + ext_o_n - ext_h_n).abs();
                    let face_tol = tol_along(nf, scale_h + scale_o);
                    if !face_tol.is_finite() || face_delta > face_tol {
                        continue;
                    }
                    let lateral_slit = (rel_x * tf[0] + rel_z * tf[1]).abs() - (ext_h_t + ext_o_t);
                    let c_err_t = 0.5 * (ulp_x * tf[0].abs() + ulp_z * tf[1].abs());
                    let slit_tol = dmath::max_f64(
                        1e-6,
                        1.5 * c_err_t + 2.0 * (f32::EPSILON as f64) * (ext_h_t + ext_o_t),
                    );
                    if slit_tol.is_finite() && lateral_slit <= slit_tol {
                        return true;
                    }
                }
                false
            };
        if check_frame(a, b, dc_x, dc_z) || check_frame(b, a, -dc_x, -dc_z) {
            return true;
        }
    }
    false
}

/// Normalizes a 2D `f64` vector safely without overflow/underflow; returns `None` for zero or
/// non-finite inputs.
#[inline]
fn normalize_2d_f64(x: f64, z: f64) -> Option<[f64; 2]> {
    if !x.is_finite() || !z.is_finite() {
        return None;
    }
    let m = dmath::max_f64(x.abs(), z.abs());
    if m == 0.0 {
        return None;
    }
    let sx = x / m;
    let sz = z / m;
    let len = (sx * sx + sz * sz).sqrt();
    if !len.is_finite() || len == 0.0 {
        return None;
    }
    Some([canon_zero_f64(sx / len), canon_zero_f64(sz / len)])
}

/// Projects XZ velocity `(vx, vz)` in `f64` onto the feasible closed convex cone
/// `{ u : u · n >= 0 for all n in normals }` (normalizing each input normal, guarding against
/// non-finite/zero normals and extreme-magnitude overflow, and enforcing an antiparallel-normal
/// slot guard returning `[0.0, 0.0]` when two opposing unit normals satisfy `a · b <= -1.0 + 1e-9`
/// so overlapping corridor walls never permit a phantom tangent slide into an impassable slot).
fn project_vel_onto_cone_f64(vx: f64, vz: f64, normals: &[[f64; 2]]) -> [f64; 2] {
    if !vx.is_finite() || !vz.is_finite() {
        return [0.0, 0.0];
    }
    if normals.is_empty() {
        return [canon_zero_f64(vx), canon_zero_f64(vz)];
    }
    let mut unit_normals: Vec<[f64; 2]> = Vec::with_capacity(normals.len());
    for &[nx, nz] in normals {
        let Some(u) = normalize_2d_f64(nx, nz) else {
            return [0.0, 0.0];
        };
        unit_normals.push(u);
    }
    for i in 0..unit_normals.len() {
        let [ax, az] = unit_normals[i];
        for &[bx, bz] in &unit_normals[(i + 1)..] {
            if ax * bx + az * bz <= -1.0 + 1e-9 {
                return [0.0, 0.0];
            }
        }
    }
    let v_scale = dmath::max_f64(vx.abs(), vz.abs());
    if v_scale == 0.0 {
        return [0.0, 0.0];
    }
    let svx = vx / v_scale;
    let svz = vz / v_scale;
    if unit_normals
        .iter()
        .all(|&[nx, nz]| svx * nx + svz * nz >= 0.0)
    {
        return [canon_zero_f64(vx), canon_zero_f64(vz)];
    }
    let mut best_s = 0.0_f64;
    let mut best_vel: Option<[f64; 2]> = None;
    for &[nx, nz] in &unit_normals {
        for [tx, tz] in [[-nz, nx], [nz, -nx]] {
            if !unit_normals
                .iter()
                .all(|&[mx, mz]| tx * mx + tz * mz >= -1e-12)
            {
                continue;
            }
            let s = svx * tx + svz * tz;
            if s > 0.0 {
                let mag = s * v_scale;
                let mag = if mag.is_finite() { mag } else { f64::MAX };
                let cand = [canon_zero_f64(tx * mag), canon_zero_f64(tz * mag)];
                let better = match best_vel {
                    None => true,
                    Some(prev) => {
                        s > best_s
                            || (s == best_s
                                && (cand[0].to_bits(), cand[1].to_bits())
                                    < (prev[0].to_bits(), prev[1].to_bits()))
                    }
                };
                if better {
                    best_s = s;
                    best_vel = Some(cand);
                }
            }
        }
    }
    best_vel.unwrap_or([0.0, 0.0])
}

/// Projects `vel` onto the convex cone-plus-halfspace `{ u : ∀k u · n_k >= 0, -(u · fwd) <= max(0, max_back) }`
/// in `f64`, then radially clamps magnitude to `max_len = min(||vel||, speed_cap)` (exact Euclidean
/// optimum whenever `speed_cap >= ||vel||`, as at Step 4's pre-clamped callsite, and strictly
/// feasible for any `speed_cap < ||vel||`), returning a representable `f32` velocity strictly
/// verified against all three constraints (`||out||_f64 <= max_len`, `out · n_k >= 0.0`, and
/// `-(out · fwd) <= cap_b`).
///
/// Whenever `f64 -> f32` rounding pushes a boundary solution slightly outside any constraint,
/// nudges minimally into the feasible interior via [`escape_cone_bisector_f64`] (covering both
/// single-normal rim slides and multi-normal escape slides) before falling back to `Vec3::ZERO`.
fn project_vel_onto_cone_capped_f32(
    vel: Vec3,
    normals: &[[f64; 2]],
    speed_cap: f32,
    back_cap: Option<(Vec3, f32)>,
) -> Vec3 {
    if !vel.is_finite() || (vel.x == 0.0 && vel.z == 0.0) || speed_cap.is_nan() || speed_cap <= 0.0
    {
        return Vec3::ZERO;
    }
    if let Some((_, max_back)) = back_cap
        && max_back.is_nan()
    {
        return Vec3::ZERO;
    }
    let mut unit_normals: Vec<[f64; 2]> = Vec::with_capacity(normals.len());
    for &[nx, nz] in normals {
        let Some([ux, uz]) = normalize_2d_f64(nx, nz) else {
            return Vec3::ZERO;
        };
        unit_normals.push([canon_zero_f64(ux), canon_zero_f64(uz)]);
    }
    unit_normals
        .sort_by(|a, b| (a[0].to_bits(), a[1].to_bits()).cmp(&(b[0].to_bits(), b[1].to_bits())));
    unit_normals
        .dedup_by(|a, b| a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits());

    let [mut px, mut pz] = project_vel_onto_cone_f64(vel.x as f64, vel.z as f64, &unit_normals);

    let back_parsed = back_cap.and_then(|(fwd, max_back)| {
        if max_back == f32::INFINITY {
            return None;
        }
        let [fx, fz] = normalize_2d_f64(fwd.x as f64, fwd.z as f64)?;
        let f_len =
            (f64::from(fwd.x) * f64::from(fwd.x) + f64::from(fwd.z) * f64::from(fwd.z)).sqrt();
        if !f_len.is_finite() || f_len <= 0.0 {
            return None;
        }
        // Clamp negative finite values and `-INFINITY` consistently to `0.0`.
        let cap_b = if max_back <= 0.0 {
            0.0
        } else {
            max_back as f64
        };
        let cap_unit = cap_b / f_len;
        Some((fwd, [fx, fz], cap_b, cap_unit))
    });

    if let Some((_, [fx, fz], _, cap_unit)) = back_parsed {
        let back = -(px * fx + pz * fz);
        if back > cap_unit {
            // Because `p = argmin_{u in C} ||u - v||` lies strictly outside the half-space
            // `H = { u : u · f >= -cap_unit }` and `C ∩ H` is convex, the exact global Euclidean
            // projection onto `C ∩ H` must lie on the boundary line `L: u(s) = -cap_unit * f + s * t`.
            let tx = -fz;
            let tz = fx;
            let mut s_lo = f64::NEG_INFINITY;
            let mut s_hi = f64::INFINITY;
            let mut feasible = true;
            for &[nx, nz] in &unit_normals {
                let a = tx * nx + tz * nz;
                let b = cap_unit * (fx * nx + fz * nz);
                if a > 0.0 {
                    let bound = b / a;
                    if bound.is_finite() {
                        s_lo = dmath::max_f64(s_lo, bound);
                    } else if b > 0.0 {
                        feasible = false;
                        break;
                    }
                } else if a < 0.0 {
                    let bound = b / a;
                    if bound.is_finite() {
                        s_hi = dmath::min_f64(s_hi, bound);
                    } else if b > 0.0 {
                        feasible = false;
                        break;
                    }
                } else if b > 0.0 {
                    feasible = false;
                    break;
                }
            }
            if feasible && s_lo <= s_hi {
                let s0 = f64::from(vel.x) * tx + f64::from(vel.z) * tz;
                let s_star = dmath::clamp_f64(s0, s_lo, s_hi);
                px = canon_zero_f64(-cap_unit * fx + s_star * tx);
                pz = canon_zero_f64(-cap_unit * fz + s_star * tz);
            } else {
                let ray_scale = dmath::clamp_f64(cap_unit / back, 0.0, 1.0);
                px = canon_zero_f64(px * ray_scale);
                pz = canon_zero_f64(pz * ray_scale);
            }
        }
    }

    let vel_len =
        (f64::from(vel.x) * f64::from(vel.x) + f64::from(vel.z) * f64::from(vel.z)).sqrt();
    let max_len = if speed_cap.is_finite() {
        dmath::min_f64(vel_len, speed_cap as f64)
    } else {
        vel_len
    };
    let out_len = (px * px + pz * pz).sqrt();
    if out_len > max_len && out_len > 0.0 {
        let sc = max_len / out_len;
        px *= sc;
        pz *= sc;
    }
    if !px.is_finite() || !pz.is_finite() || (px == 0.0 && pz == 0.0) {
        return Vec3::ZERO;
    }

    let all_ok = |ox: f32, oz: f32| -> bool {
        if !ox.is_finite() || !oz.is_finite() {
            return false;
        }
        let x = f64::from(ox);
        let z = f64::from(oz);
        if (x * x + z * z).sqrt() > max_len {
            return false;
        }
        if !unit_normals.iter().all(|&[nx, nz]| x * nx + z * nz >= 0.0) {
            return false;
        }
        if let Some((fwd, _, cap_b, _)) = back_parsed {
            let f32_back = -(x * f64::from(fwd.x) + z * f64::from(fwd.z));
            if f32_back > cap_b {
                return false;
            }
        }
        true
    };

    let ox0 = canon_zero_f32(px as f32);
    let oz0 = canon_zero_f32(pz as f32);
    if all_ok(ox0, oz0) {
        return Vec3::new(ox0, 0.0, oz0);
    }

    let bis_obs_fwd = back_parsed.and_then(|(_, f, _, _)| {
        let mut with_fwd = Vec::with_capacity(unit_normals.len() + 1);
        with_fwd.extend_from_slice(&unit_normals);
        with_fwd.push([canon_zero_f64(f[0]), canon_zero_f64(f[1])]);
        escape_cone_bisector_f64(&with_fwd)
    });
    let bis_obs = escape_cone_bisector_f64(&unit_normals);
    let fwd_dir = back_parsed.map(|(_, f, _, _)| (f, 1.0_f64));
    let p_len = (px * px + pz * pz).sqrt();

    let try_cand = |bx: f64, bz: f64, shrink: f64| -> Option<Vec3> {
        let b_len = (bx * bx + bz * bz).sqrt();
        if !b_len.is_finite() || b_len == 0.0 {
            return None;
        }
        let (nx_f, nz_f) = if b_len > max_len {
            let s = (max_len / b_len) * shrink;
            (bx * s, bz * s)
        } else {
            (bx, bz)
        };
        let ox = canon_zero_f32(nx_f as f32);
        let oz = canon_zero_f32(nz_f as f32);
        ((ox != 0.0 || oz != 0.0) && all_ok(ox, oz)).then_some(Vec3::new(ox, 0.0, oz))
    };

    for mult in [4.0_f64, 16.0, 64.0] {
        let shrink = 1.0 - mult * (f32::EPSILON as f64);
        if let Some(v) = try_cand(px * shrink, pz * shrink, shrink) {
            return v;
        }
        for ([ix, iz], margin) in [bis_obs_fwd, bis_obs, fwd_dir].into_iter().flatten() {
            let eps = dmath::max_f64(
                p_len * mult * (f32::EPSILON as f64) / margin,
                f32::MIN_POSITIVE as f64,
            );
            if let Some(v) = try_cand(px * shrink + ix * eps, pz * shrink + iz * eps, shrink) {
                return v;
            }
        }
    }
    Vec3::ZERO
}

/// Projects `vel` onto the feasible outward-normal cone whenever the horizontal 1-tick segment
/// `[pos, pos + vel * dt]` at `pos.y` (Step 4 operates without `&NavMesh` slope lookups) from a
/// clear pose either:
/// 1. enters the open interior of two or more simultaneously overlapping non-dominated inflated
///    local obstacles (an impassable pinch/wedge; checked via 3 interior probes at `0.25`/`0.5`/`0.75`
///    of the interval intersection so kissing gaps with zero open interior stay untouched), or
/// 2. grazes and exits (`t1 < 1.0`, open interior) an obstacle starting within `1 mm` of `pos`
///    (where Step 5's `#364` swept-crossing clamp would otherwise stall movement at `t0 ≈ 0`
///    instead of letting the agent slide tangentially along the rim/face).
///
/// Obstacles already overlapping `pos` at tick start are excluded so pre-existing penetration
/// escape (Issues #320/#329) is never impeded; kissing passable gaps with no open interior
/// overlap, flush coplanar composite walls, duplicate identical footprints, and Y-disjoint decks
/// are left completely untouched. Enforces `||out||_f64 <= min(||vel||, speed_cap)`,
/// `out · n_k >= 0.0`, and any active stationary-barrier `back_cap = Some((fwd, max_back))`
/// (`-(out · fwd) <= max(0, max_back)`) even after casting back to `f32`.
#[allow(clippy::too_many_arguments)]
fn clamp_vel_by_obstacle_pinch(
    pos: Vec3,
    vel: Vec3,
    dt: f32,
    radius: f32,
    candidates: ObstacleView<'_>,
    speed_cap: f32,
    back_cap: Option<(Vec3, f32)>,
) -> Vec3 {
    if candidates.is_empty()
        || !pos.is_finite()
        || !vel.is_finite()
        || !dt.is_finite()
        || dt <= 0.0
        || !radius.is_finite()
        || (vel.x == 0.0 && vel.z == 0.0)
    {
        return vel;
    }
    let end = clamp_nav_pos(Vec3::new(pos.x + vel.x * dt, pos.y, pos.z + vel.z * dt));
    if end == pos {
        return vel;
    }
    let mut hits: Vec<(ObstacleFootprint, f64, f64)> = Vec::new();
    candidates.visit_segment(pos, end, radius, |obs| {
        if obs.push_out_xz(pos, radius).is_some() {
            return;
        }
        if let Some((t0, t1)) = obs.blocked_interval_on_segment(pos, end, radius) {
            hits.push((*obs, t0 as f64, t1 as f64));
        }
    });
    if hits.is_empty() {
        return vel;
    }
    let r_f64 = dmath::max_f64(radius as f64, 0.0);
    let dx = end.x as f64 - pos.x as f64;
    let dz = end.z as f64 - pos.z as f64;
    let hit_normals: Vec<Option<[f64; 2]>> = hits
        .iter()
        .map(|&(obs, t0, _)| {
            let ex = pos.x as f64 + dx * t0;
            let ez = pos.z as f64 + dz * t0;
            obs.outward_normal_xz_f64(ex, ez)
        })
        .collect();
    let mut participating = vec![false; hits.len()];
    let mut any_participating = false;
    for (i, &(obs_i, t0_i, t1_i)) in hits.iter().enumerate() {
        if t1_i < 1.0 && t0_i < t1_i {
            let ex_d = dx * t0_i;
            let ez_d = dz * t0_i;
            if ex_d * ex_d + ez_d * ez_d <= 1e-6 {
                let span = t1_i - t0_i;
                let is_open = |t: f64| {
                    obs_i.contains_open_xz_f64(pos.x as f64 + dx * t, pos.z as f64 + dz * t, r_f64)
                };
                if is_open(0.5 * (t0_i + t1_i))
                    || is_open(t0_i + 0.25 * span)
                    || is_open(t0_i + 0.75 * span)
                {
                    participating[i] = true;
                    any_participating = true;
                }
            }
        }
    }
    for i in 0..hits.len() {
        for j in (i + 1)..hits.len() {
            let lo = dmath::max_f64(hits[i].1, hits[j].1);
            let hi = dmath::min_f64(hits[i].2, hits[j].2);
            if lo < hi {
                let both_open = |t: f64| -> bool {
                    let mx = pos.x as f64 + dx * t;
                    let mz = pos.z as f64 + dz * t;
                    hits[i].0.contains_open_xz_f64(mx, mz, r_f64)
                        && hits[j].0.contains_open_xz_f64(mx, mz, r_f64)
                };
                let span = hi - lo;
                let open_overlap = both_open(0.5 * (lo + hi))
                    || both_open(lo + 0.25 * span)
                    || both_open(lo + 0.75 * span);
                if open_overlap {
                    let dominated = match (hit_normals[i], hit_normals[j]) {
                        (Some(na), Some(nb)) => {
                            pair_is_dominated_by_halfspace(&hits[i].0, na, &hits[j].0, nb)
                        }
                        _ => same_obstacle_footprint(&hits[i].0, &hits[j].0),
                    };
                    if !dominated {
                        participating[i] = true;
                        participating[j] = true;
                        any_participating = true;
                    }
                }
            }
        }
    }
    if !any_participating {
        return vel;
    }
    let mut normals: Vec<[f64; 2]> = Vec::new();
    for (idx, &n_opt) in hit_normals.iter().enumerate() {
        if !participating[idx] {
            continue;
        }
        let Some(n) = n_opt else {
            return Vec3::ZERO;
        };
        normals.push([canon_zero_f64(n[0]), canon_zero_f64(n[1])]);
    }
    project_vel_onto_cone_capped_f32(vel, &normals, speed_cap, back_cap)
}

/// Resolves residual dynamic-obstacle penetration in up to 3 passes strictly along the
/// connected navmesh surface (via [`push_out_target_clear`] and
/// [`move_along_surface_for_push_out`]) when surface snapping is active, followed by a bounded
/// simultaneous multi-obstacle wedge/corner/wall escape pass whenever sequential resolution still
/// leaves `>= 1` overlapping obstacle alongside `>= 1` other overlapping or grazing recently
/// pushed obstacle.
#[cfg(test)]
fn push_out_obstacles_on_surface(
    mesh: &NavMesh,
    start_np: Option<NavPoint>,
    pos: Vec3,
    radius: f32,
    area_mask: u32,
    candidates: &Obstacles<'_>,
    snap_to_surface: bool,
) -> Result<(Vec3, Option<NavPoint>), Error> {
    let (p, np, _) = push_out_obstacles_on_surface_with_revert(
        mesh,
        start_np,
        pos,
        radius,
        area_mask,
        candidates.unfiltered(),
        snap_to_surface,
        None,
    )?;
    Ok((p, np))
}

/// Same as [`push_out_obstacles_on_surface`], with an optional pre-step pose `revert_clear`.
///
/// When 3 sequential push-out passes still leave `>= 1` overlapping obstacle (`n_active > 0`)
/// and `revert_clear` is strictly clear of every candidate obstacle, reverts to `revert_clear`
/// (returning `reverted == true`) instead of running `try_multi_obstacle_escape` or leaving the
/// agent trapped in a bounce cycle across an impassable wedge/pinch.
#[allow(clippy::too_many_arguments)]
fn push_out_obstacles_on_surface_with_revert(
    mesh: &NavMesh,
    start_np: Option<NavPoint>,
    pos: Vec3,
    radius: f32,
    area_mask: u32,
    candidates: ObstacleView<'_>,
    snap_to_surface: bool,
    revert_clear: Option<(Vec3, Option<NavPoint>)>,
) -> Result<(Vec3, Option<NavPoint>, bool), Error> {
    let mut cur_pos = clamp_nav_pos(pos);
    let mut cur_np = start_np;
    let mut recent_pushed = [ObstacleFootprint::from_pose(
        Vec3::ZERO,
        scrim_math::glam::Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::ZERO,
        false,
    ); MAX_MULTI_ESCAPE_ACTIVE];
    let mut n_recent_pushed = 0usize;
    let mut last_pass_pushed = false;

    for _ in 0..3 {
        let mut any_push = false;
        candidates.visit(cur_pos, None, radius, |obs| {
            if let Some((n, pen)) = obs.push_out_xz(cur_pos, radius) {
                any_push = true;
                push_recent_obs(&mut recent_pushed, &mut n_recent_pushed, *obs);
                let desired = push_out_target_clear(obs, cur_pos, radius, n, pen);
                if snap_to_surface && !mesh.is_empty() {
                    if let Some(np) = cur_np {
                        let start_pen = if cur_pos == np.pos {
                            Some(pen)
                        } else {
                            obs.push_out_xz(np.pos, radius).map(|(_, p)| p)
                        };
                        let moved_np = if let Some(sp) = start_pen {
                            move_along_surface_for_push_out(
                                mesh, np, desired, area_mask, obs, radius, sp,
                            )?
                        } else {
                            np
                        };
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
        last_pass_pushed = any_push;
        if !any_push {
            break;
        }
    }

    if last_pass_pushed {
        let mut active = recent_pushed;
        let mut n_active = 0usize;
        let mut max_pen = 0.0_f32;
        candidates.visit(cur_pos, None, radius, |obs| {
            if let Some((_, pen)) = obs.push_out_xz(cur_pos, radius) {
                push_unique_obs(&mut active, &mut n_active, *obs);
                if pen > max_pen {
                    max_pen = pen;
                }
            }
            Ok(None)
        })?;
        if n_active > 0 {
            if let Some((rev_pos, rev_np)) = revert_clear {
                let mut rev_overlaps = false;
                candidates.visit(rev_pos, None, radius, |obs| {
                    if obs.push_out_xz(rev_pos, radius).is_some() {
                        rev_overlaps = true;
                    }
                    Ok(None)
                })?;
                if !rev_overlaps {
                    return Ok((rev_pos, rev_np, true));
                }
            }
            // Only pull in genuinely grazing `recent_pushed` neighbors along their own outward
            // normal ULP, never distant clear obstacles or coarse-orthogonal-axis false contacts.
            for &obs in &recent_pushed[..n_recent_pushed] {
                let touch_margin = obs_graze_margin(&obs, cur_pos);
                if obs.push_out_xz(cur_pos, radius + touch_margin).is_some() {
                    push_unique_obs(&mut active, &mut n_active, obs);
                }
            }
            if n_active >= 2 {
                let ctx = MultiEscapeCtx {
                    mesh,
                    cur_np,
                    cur_pos,
                    radius,
                    area_mask,
                    candidates,
                    snap_to_surface,
                };
                if let Some((escaped_pos, escaped_np)) =
                    try_multi_obstacle_escape(&ctx, &active[..n_active], max_pen)?
                {
                    cur_pos = escaped_pos;
                    cur_np = escaped_np;
                }
            }
        }
    }

    Ok((cur_pos, cur_np, false))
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

/// Returns `true` when `aw` is genuinely stationary (zero preferred velocity AND either zero
/// horizontal steered velocity or zero `max_speed`) so still-coasting peers in any status
/// (including `Moving`, `Blocked`, `Stopping`, or repath-deferred `Idle`) are never misclassified
/// as stationary barriers.
#[inline]
fn is_stationary_barrier_peer(aw: &AgentWork) -> bool {
    aw.pref_vel == Vec3::ZERO
        && ((aw.steered_vel.x == 0.0 && aw.steered_vel.z == 0.0) || aw.agent.max_speed <= 0.0)
}

#[inline]
fn is_moving_barrier_avoider(aw: &AgentWork) -> bool {
    matches!(
        aw.agent.status,
        NavAgentStatus::Moving | NavAgentStatus::Blocked
    ) && aw.pref_vel != Vec3::ZERO
        && aw.agent.max_speed > 0.0
        && aw.agent.avoidance_weight > 0.0
}

#[inline]
fn canon_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canon_zero_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Strict transitive lexicographic ordering over finite `f64` tuples (with `-0.0 == +0.0`).
#[inline]
fn cmp_f64_key<const N: usize>(a: &[f64; N], b: &[f64; N]) -> std::cmp::Ordering {
    for i in 0..N {
        let ord = canon_zero_f64(a[i]).total_cmp(&canon_zero_f64(b[i]));
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    std::cmp::Ordering::Equal
}

/// Exact zero-trig `f64` intersections of two circles `(ax, az, r0)` and `(bx, bz, r1)`,
/// including tangent contacts.
fn two_circle_intersections_f64(
    ax: f64,
    az: f64,
    r0: f64,
    bx: f64,
    bz: f64,
    r1: f64,
) -> [Option<[f64; 2]>; 2] {
    if r0 <= 0.0 || r1 <= 0.0 {
        return [None, None];
    }
    let dx = bx - ax;
    let dz = bz - az;
    let d_sq = dx * dx + dz * dz;
    if !d_sq.is_finite() || d_sq <= 1e-24 {
        return [None, None];
    }
    let d = d_sq.sqrt();
    let eps = 1e-12 * dmath::max_f64(1.0, r0 + r1);
    if d > r0 + r1 + eps || d < (r0 - r1).abs() - eps {
        return [None, None];
    }
    let aa = ((r0 - r1) * (r0 + r1) + d_sq) / (2.0 * d);
    let h_sq = dmath::max_f64(0.0, (r0 - aa) * (r0 + aa));
    let inv_d = 1.0 / d;
    let mx = ax + aa * dx * inv_d;
    let mz = az + aa * dz * inv_d;
    if h_sq <= 1e-24 {
        return [Some([mx, mz]), None];
    }
    let h = h_sq.sqrt() * inv_d;
    let rx = -dz * h;
    let rz = dx * h;
    [Some([mx + rx, mz + rz]), Some([mx - rx, mz - rz])]
}

/// Returns `true` iff the closed horizontal arrival disk `B(target, tol)` is completely covered
/// by the union of the same-deck barrier members' forbidden overlap disks `B(au, r_i + r_u)`.
///
/// By planar circle-arrangement topology, `B(T, tol) \ ⋃ F_u` is non-empty iff at least one of
/// `{T}`, farthest radial exits on `∂B(T, tol)`, `∂B(T, tol) ∩ ∂F_u`, or `∂F_u ∩ ∂F_v` inside
/// `B(T, tol)` is clear of every `F_u`.
fn arrival_disk_covered_by_members(
    target: Vec3,
    tol_f32: f32,
    r_i: f32,
    members: &[usize],
    agents: &[AgentWork],
) -> bool {
    let tx = f64::from(target.x);
    let tz = f64::from(target.z);
    let tol = dmath::max_f64(0.0, f64::from(tol_f32));
    let mut disks: Vec<(f64, f64, f64)> = Vec::new();
    for &u in members {
        let au = &agents[u];
        if (target.y - au.pos.y).abs() > 1.5 {
            continue;
        }
        let cx = f64::from(au.pos.x);
        let cz = f64::from(au.pos.z);
        let req = f64::from(r_i) + f64::from(au.agent.radius);
        let dx = cx - tx;
        let dz = cz - tz;
        let d = (dx * dx + dz * dz).sqrt();
        if d + tol < req - 1e-6 {
            return true;
        }
        if d < req + tol + 1e-6 {
            disks.push((cx, cz, req));
        }
    }
    if disks.is_empty() {
        return false;
    }

    let tol_lim = tol + 1e-7;
    let tol_lim_sq = tol_lim * tol_lim;
    let point_clear = |px: f64, pz: f64| -> bool {
        let dtx = px - tx;
        let dtz = pz - tz;
        if dtx * dtx + dtz * dtz > tol_lim_sq {
            return false;
        }
        disks.iter().all(|&(cx, cz, req)| {
            let clear_r = dmath::max_f64(0.0, req - 1e-7);
            let dcx = px - cx;
            let dcz = pz - cz;
            dcx * dcx + dcz * dcz >= clear_r * clear_r
        })
    };

    if point_clear(tx, tz) {
        return false;
    }
    if tol <= 1e-7 {
        return true;
    }

    for &(cx, cz, req) in &disks {
        let dx = tx - cx;
        let dz = tz - cz;
        let d = (dx * dx + dz * dz).sqrt();
        let (ux, uz) = if d > 1e-12 {
            (dx / d, dz / d)
        } else {
            (1.0, 0.0)
        };
        if point_clear(tx + ux * tol, tz + uz * tol) {
            return false;
        }
        for pt in two_circle_intersections_f64(tx, tz, tol, cx, cz, req)
            .into_iter()
            .flatten()
        {
            if point_clear(pt[0], pt[1]) {
                return false;
            }
        }
    }
    for a in 0..disks.len() {
        let (ax, az, ra) = disks[a];
        for &(bx, bz, rb) in &disks[(a + 1)..] {
            for pt in two_circle_intersections_f64(ax, az, ra, bx, bz, rb)
                .into_iter()
                .flatten()
            {
                if point_clear(pt[0], pt[1]) {
                    return false;
                }
            }
        }
    }
    true
}

/// Returns `true` if any eligible stationary peer blocks the 3D segment `a -> b`, using the exact
/// surface height interpolated at the closest XZ projection parameter `t ∈ [0, 1]` (or the full
/// `[min(ay, by) - 1.5, max(ay, by) + 1.5]` band on vertical stepped risers where `a.xz == b.xz`)
/// for vertical isolation.
///
/// When `recede_origin` is `Some(origin)`, a peer already overlapping `origin` in 3D
/// (`|qy - origin.y| <= 1.5` and `dist_xz(q, origin) < min_sep`) is exempted on sub-segments
/// starting inside its disk (`dist_xz(q, a) < min_sep`) that move non-approaching (`ap · ab <= 0`),
/// preserving triangulation/split invariance across coplanar portal seams while never exempting
/// upper-deck peers on stepped portal risers or distant non-overlapping flanking members.
#[allow(clippy::too_many_arguments)]
fn segment_stationary_peer_blocked(
    idx: usize,
    agents: &[AgentWork],
    stationary_flags: &[bool],
    a: Vec3,
    b: Vec3,
    r_i: f32,
    recede_origin: Option<Vec3>,
) -> bool {
    let ax = f64::from(a.x);
    let ay = f64::from(a.y);
    let az = f64::from(a.z);
    let bx = f64::from(b.x);
    let by = f64::from(b.y);
    let bz = f64::from(b.z);
    let abx = bx - ax;
    let abz = bz - az;
    let ab_len_sq = abx * abx + abz * abz;
    for (q, aq) in agents.iter().enumerate() {
        if q == idx || !stationary_flags[q] {
            continue;
        }
        let qx = f64::from(aq.pos.x);
        let qy = f64::from(aq.pos.y);
        let qz = f64::from(aq.pos.z);
        let apx = qx - ax;
        let apz = qz - az;
        let t = if ab_len_sq > 1e-24 {
            dmath::clamp_f64((apx * abx + apz * abz) / ab_len_sq, 0.0, 1.0)
        } else {
            0.0
        };
        let y_in_band = if ab_len_sq > 1e-24 {
            let y_at_t = ay + (by - ay) * t;
            (qy - y_at_t).abs() <= 1.5
        } else {
            qy >= dmath::min_f64(ay, by) - 1.5 && qy <= dmath::max_f64(ay, by) + 1.5
        };
        if !y_in_band {
            continue;
        }
        let req = f64::from(r_i) + f64::from(aq.agent.radius);
        let req_sq = req * req;
        let dx = qx - (ax + abx * t);
        let dz = qz - (az + abz * t);
        if dx * dx + dz * dz < req_sq {
            if let Some(origin) = recede_origin {
                let ox = qx - f64::from(origin.x);
                let oz = qz - f64::from(origin.z);
                if (qy - f64::from(origin.y)).abs() <= 1.5
                    && ox * ox + oz * oz < req_sq
                    && apx * apx + apz * apz < req_sq
                    && apx * abx + apz * abz <= 0.0
                {
                    continue;
                }
            }
            return true;
        }
    }
    false
}

struct StationaryBarrierBypass {
    vel: Vec3,
    /// Sorted agent indices in the bypassed stationary peer barrier component.
    members: Vec<usize>,
    /// Optional discrete-Euler stopping or turn-braking speed bound; enforced across Step 4
    /// post-avoidance velocity clamping whenever the agent has no genuine physical overlap so
    /// non-overlapping soft halos never overshoot `p_back`/`p_diag` or starve backward braking.
    max_leg_speed: Option<f32>,
    /// Optional `(fwd, max_back)` backward-component cap set whenever the Step 6 turn-braking
    /// blend `w(α)` fires, preventing non-overlapping moving-peer `-fwd` soft halos from turning
    /// an elevated `w_spd` cap into backward acceleration.
    retreat_back_cap: Option<(Vec3, f32)>,
    /// True only on validated negative-`side_long` / perpendicular retreat legs where every
    /// stationary peer and obstacle along the leg was verified clear by `barrier_segment_probe`.
    /// When no moving peer deflects the agent off `vel`, Step 4a/4b suppresses non-overlapping
    /// stationary-peer and obstacle soft halos/lookahead on that validated retreat leg.
    suppress_retreat_halos: bool,
    #[cfg(test)]
    chosen_side: f32,
}

enum BarrierLegProbe {
    /// Reached `end` cleanly on walkable polygons with zero obstacle or stationary-peer hits.
    Clear(NavPoint),
    /// Hit a navmesh wall at `hit_np` before reaching `end`, with zero obstacle or stationary-peer
    /// hits along every piecewise-linear surface sub-segment up to `hit_np`.
    WallHit(NavPoint),
    /// Blocked by a dynamic obstacle or stationary peer on a surface sub-segment.
    Blocked,
}

/// Probes a local bypass leg from `start_np` to `end` along the exact piecewise-linear navmesh
/// surface via `raycast_nav_checked` (including non-planar fan diagonals, stepped portal risers,
/// and the final segment up to `hit.point` when hitting a wall), checking both dynamic obstacles
/// (regardless of `blocks_path`) and all stationary peers against every individual sub-segment.
#[allow(clippy::too_many_arguments)]
fn barrier_segment_probe(
    mesh: &NavMesh,
    obs_footprints: &[ObstacleFootprint],
    start_np: NavPoint,
    end: Vec3,
    idx: usize,
    agents: &[AgentWork],
    stationary_flags: &[bool],
    allow_start_receding: bool,
) -> Result<BarrierLegProbe, Error> {
    let agent = &agents[idx].agent;
    let recede_origin = allow_start_receding.then_some(start_np.pos);
    let (hit, blocked) = raycast_nav_checked(mesh, start_np, end, agent.mask, |a, b| {
        let obs_hit = obs_footprints.iter().any(|obs| {
            obs.blocked_interval_on_segment(a, b, agent.radius)
                .is_some()
        });
        obs_hit
            || segment_stationary_peer_blocked(
                idx,
                agents,
                stationary_flags,
                a,
                b,
                agent.radius,
                recede_origin,
            )
    })?;
    if blocked {
        return Ok(BarrierLegProbe::Blocked);
    }
    let end_np = NavPoint {
        pos: hit.point,
        poly: hit.poly,
        dist_sq: 0.0,
    };
    if !hit.hit_wall {
        Ok(BarrierLegProbe::Clear(end_np))
    } else {
        Ok(BarrierLegProbe::WallHit(end_np))
    }
}

/// Stateless stationary-peer barrier tangent bypass for Step 4 local avoidance.
///
/// Detects when `>= 2` connected stationary peers form an impassable barrier across agent
/// `idx`'s forward corridor (symmetric `f64` center-to-center distance
/// `< (2 * r_i + 0.08) + (r_u + r_v)`, i.e. clear pairwise gap `< 2 * r_i + 0.08`, bounded within
/// `bfs_reach = max(4 * neighbor_dist, 24.0)`), verifies clear piecewise-linear surface +
/// obstacle + stationary-peer passing lanes around the `+right` and `-right` ends (2-leg L-path,
/// 3-leg corridor wall-hug path, and doorway-funnel diagonal), selects the closer valid end using
/// strict transitive `f64` keys (with canonical `+right` tie-breaking and a small cost penalty for
/// tighter pad tiers so wide lanes beat wall-scraping passes), and returns a smooth tangent/diagonal
/// bypass velocity alongside the sorted barrier member indices. When neither side is passable,
/// emits a cancellation-free Citardauq discrete-Euler kinematic braking approach along `fwd`
/// (`d_stop(v) = v^2 / (2a) + v * dt <= front_clear`) that halts cleanly `0.08 m` in front of
/// genuinely sealed barriers without overshooting or bulldozing idle peers whenever the agent
/// enters `cfg.neighbor_dist` within its stopping envelope (`v_entry <= brake_v(front_clear_entry)`,
/// e.g. `cfg.neighbor_dist >= max_speed^2 / (2 * max_accel) + max_speed * dt + r_i + r_peer + 0.08`).
/// Returns `None` for single peers, passable gaps, or final targets whose arrival disk is
/// completely covered by the barrier peers.
fn compute_stationary_barrier_bypass(
    idx: usize,
    agents: &[AgentWork],
    stationary_flags: &[bool],
    mesh: &NavMesh,
    obs_footprints: &[ObstacleFootprint],
    cfg: &NavConfig,
    dt: f32,
) -> Result<Option<StationaryBarrierBypass>, Error> {
    let ai = &agents[idx];
    if !is_moving_barrier_avoider(ai) {
        return Ok(None);
    }

    let pref_speed = (ai.pref_vel.x * ai.pref_vel.x + ai.pref_vel.z * ai.pref_vel.z).sqrt();
    if pref_speed <= 1e-5 {
        return Ok(None);
    }
    let fwd = Vec3::new(ai.pref_vel.x / pref_speed, 0.0, ai.pref_vel.z / pref_speed);
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);
    let fwd_x64 = f64::from(fwd.x);
    let fwd_z64 = f64::from(fwd.z);
    let right_x64 = f64::from(right.x);
    let right_z64 = f64::from(right.z);

    let wp = ai
        .agent
        .path
        .get(ai.agent.waypoint_index as usize)
        .copied()
        .or(ai.agent.target);
    let seg_len = wp
        .map(|p| dist_sq_xz(ai.pos, p).sqrt())
        .unwrap_or(cfg.neighbor_dist);
    if seg_len <= 1e-4 {
        return Ok(None);
    }

    let on_last_wp = (ai.agent.waypoint_index as usize) + 1 >= ai.agent.path.len();
    let reach_stop = if on_last_wp {
        dmath::max(0.0, seg_len - ai.agent.arrival_tolerance)
    } else {
        seg_len
    };
    let brake_look = (pref_speed * pref_speed) / dmath::max(2.0 * ai.agent.max_accel, 1e-4)
        + pref_speed * dt
        + ai.agent.radius
        + 0.25;
    let look_dist = dmath::min(
        cfg.neighbor_dist,
        dmath::min(
            reach_stop,
            dmath::max(
                pref_speed * ai.agent.avoidance_horizon + ai.agent.radius + 1.0,
                brake_look,
            ),
        ),
    );
    let neighbor_dist_sq = f64::from(cfg.neighbor_dist) * f64::from(cfg.neighbor_dist);

    // 1. Find the closest forward-blocking stationary peer using a strict transitive `f64` key
    //    `(d2, |lat|, -lat, long, y, radius)` so seed selection is 100% spawn-order invariant.
    let mut seed: Option<(usize, [f64; 6])> = None;
    for (j, aj) in agents.iter().enumerate() {
        if j == idx || !stationary_flags[j] || (ai.pos.y - aj.pos.y).abs() > 1.5 {
            continue;
        }
        let rel_x = f64::from(aj.pos.x) - f64::from(ai.pos.x);
        let rel_z = f64::from(aj.pos.z) - f64::from(ai.pos.z);
        let d2 = rel_x * rel_x + rel_z * rel_z;
        if d2 > neighbor_dist_sq {
            continue;
        }
        let min_sep = f64::from(ai.agent.radius) + f64::from(aj.agent.radius);
        let long = rel_x * fwd_x64 + rel_z * fwd_z64;
        let lat = rel_x * right_x64 + rel_z * right_z64;
        if long > -min_sep * 0.25
            && long <= f64::from(look_dist) + min_sep
            && lat.abs() < min_sep + 0.12
        {
            let key = [
                d2,
                lat.abs(),
                -lat,
                long,
                f64::from(aj.pos.y),
                f64::from(aj.agent.radius),
            ];
            let better = match seed {
                None => true,
                Some((_, ref best_key)) => cmp_f64_key(&key, best_key) == std::cmp::Ordering::Less,
            };
            if better {
                seed = Some((j, key));
            }
        }
    }
    let Some((seed_idx, _)) = seed else {
        return Ok(None);
    };

    // 2. Expand connected impassable stationary-peer barrier via BFS from `seed_idx` using a
    //    symmetric `f64` adjacency predicate commutative in `(u, v)`.
    let bfs_reach = dmath::max_f64(f64::from(cfg.neighbor_dist) * 4.0, 24.0);
    let bfs_reach_sq = bfs_reach * bfs_reach;
    let base_gap_f64 = 2.0 * f64::from(ai.agent.radius) + 0.08;
    let mut visited = vec![false; agents.len()];
    let mut members = Vec::new();
    visited[seed_idx] = true;
    members.push(seed_idx);
    let mut head = 0usize;
    while head < members.len() {
        let u = members[head];
        head += 1;
        let au = &agents[u];
        let ux = f64::from(au.pos.x);
        let uz = f64::from(au.pos.z);
        let ur = f64::from(au.agent.radius);
        for (v, av) in agents.iter().enumerate() {
            if v == idx || visited[v] || !stationary_flags[v] {
                continue;
            }
            if (ai.pos.y - av.pos.y).abs() > 1.5 || (au.pos.y - av.pos.y).abs() > 1.5 {
                continue;
            }
            let dax = f64::from(av.pos.x) - f64::from(ai.pos.x);
            let daz = f64::from(av.pos.z) - f64::from(ai.pos.z);
            if dax * dax + daz * daz > bfs_reach_sq {
                continue;
            }
            let duv_x = f64::from(av.pos.x) - ux;
            let duv_z = f64::from(av.pos.z) - uz;
            let gap_limit = base_gap_f64 + (ur + f64::from(av.agent.radius));
            if duv_x * duv_x + duv_z * duv_z < gap_limit * gap_limit {
                visited[v] = true;
                members.push(v);
            }
        }
    }
    if members.len() < 2 {
        return Ok(None);
    }
    members.sort_unstable();

    // 3. Do not orbit a final target whose arrival disk is completely covered by the barrier peers.
    if on_last_wp
        && let Some(target) = ai.agent.target
        && arrival_disk_covered_by_members(
            target,
            ai.agent.arrival_tolerance,
            ai.agent.radius,
            &members,
            agents,
        )
    {
        return Ok(None);
    }

    // 4. Project barrier members into `(fwd, right)` in `f64` using strict transitive keys to
    //    locate both ends and the closest front edge independent of spawn order.
    let mut pos_end = members[0];
    let mut pos_key = [f64::NEG_INFINITY; 4];
    let mut pos_extent = f32::NEG_INFINITY;
    let mut pos_end_long = f32::NEG_INFINITY;
    let mut neg_end = members[0];
    let mut neg_key = [f64::NEG_INFINITY; 4];
    let mut neg_extent = f32::INFINITY;
    let mut neg_end_long = f32::NEG_INFINITY;
    let mut max_long_in_barrier = f32::NEG_INFINITY;
    let mut min_front_edge = f32::INFINITY;

    for &u in &members {
        let au = &agents[u];
        let rel_x = f64::from(au.pos.x) - f64::from(ai.pos.x);
        let rel_z = f64::from(au.pos.z) - f64::from(ai.pos.z);
        let long_u64 = rel_x * fwd_x64 + rel_z * fwd_z64;
        let lat_u64 = rel_x * right_x64 + rel_z * right_z64;
        let r_u64 = f64::from(au.agent.radius);
        let long_u = long_u64 as f32;
        let lat_u = lat_u64 as f32;
        let r_u = au.agent.radius;

        let ext_pos64 = lat_u64 + r_u64;
        let cand_pos = [ext_pos64, long_u64, r_u64, f64::from(au.pos.y)];
        if cmp_f64_key(&cand_pos, &pos_key) == std::cmp::Ordering::Greater {
            pos_key = cand_pos;
            pos_extent = ext_pos64 as f32;
            pos_end = u;
            pos_end_long = long_u;
        }
        let ext_neg64 = lat_u64 - r_u64;
        let cand_neg = [-ext_neg64, long_u64, r_u64, f64::from(au.pos.y)];
        if cmp_f64_key(&cand_neg, &neg_key) == std::cmp::Ordering::Greater {
            neg_key = cand_neg;
            neg_extent = ext_neg64 as f32;
            neg_end = u;
            neg_end_long = long_u;
        }
        max_long_in_barrier = dmath::max(max_long_in_barrier, long_u + r_u);
        if long_u > 0.0 && lat_u.abs() < ai.agent.radius + r_u + 0.16 {
            min_front_edge = dmath::min(min_front_edge, long_u - r_u);
        }
    }

    // 5. Validate `+right` and `-right` bypass lanes against navmesh walls, obstacles, and peers.
    let use_surface = cfg.snap_to_surface && !mesh.is_empty();
    let start_np = if use_surface {
        match nearest_point(mesh, ai.pos, cfg.max_vertical_snap, ai.agent.mask)? {
            Some(np) => Some(np),
            None => return Ok(None),
        }
    } else {
        None
    };

    #[derive(Clone, Copy)]
    struct SideOption {
        side: f32,
        lat_target: f32,
        cost: f32,
        side_long: f32,
        shoulder_long: f32,
        use_diag: bool,
        retreat_perp: bool,
    }

    let seg_clear = |a: Vec3, b: Vec3, allow_receding: bool| -> bool {
        let obs_hit = obs_footprints.iter().any(|obs| {
            obs.blocked_interval_on_segment(a, b, ai.agent.radius)
                .is_some()
        });
        !obs_hit
            && !segment_stationary_peer_blocked(
                idx,
                agents,
                stationary_flags,
                a,
                b,
                ai.agent.radius,
                allow_receding.then_some(ai.pos),
            )
    };

    // Cancellation-free Citardauq discrete-Euler stopping speed `v >= 0` satisfying
    // `v^2 / (2a) + v * dt <= dist` (rounded down in `f32`), guaranteeing `v * dt <= dist`
    // and zero multi-tick overshoot past a validated clearance/leg length `dist`.
    let discrete_euler_brake_speed = |dist: f32| -> f32 {
        if dist <= 0.0 || ai.agent.max_accel <= 0.0 {
            return 0.0;
        }
        let a = f64::from(ai.agent.max_accel);
        let d = f64::from(dist);
        let dt64 = f64::from(dt);
        let dv = a * dt64;
        let denom = (dv * dv + 2.0 * a * d).sqrt() + dv;
        let brake_v64 = if denom > 0.0 {
            (2.0 * a * d) / denom
        } else {
            0.0
        };
        let mut brake_v = brake_v64 as f32;
        while brake_v > 0.0 {
            let v = f64::from(brake_v) * (1.0 + 4.0 * f64::from(f32::EPSILON));
            if v * v / (2.0 * a) + v * dt64 <= d {
                break;
            }
            brake_v = dmath::max(0.0, brake_v.next_down());
        }
        dmath::max(0.0, brake_v)
    };

    let check_side = |side: f32| -> Result<Option<SideOption>, Error> {
        let (end_u, end_extent, long_end) = if side > 0.0 {
            (pos_end, pos_extent, pos_end_long)
        } else {
            (neg_end, neg_extent, neg_end_long)
        };
        let r_end = agents[end_u].agent.radius;
        let shoulder_long = dmath::clamp(long_end, 0.0, seg_len);
        let min_pass = dmath::min(0.25, seg_len);
        let desired_pass = dmath::max(
            dmath::max(
                long_end + ai.agent.radius + r_end,
                max_long_in_barrier + ai.agent.radius,
            ),
            min_pass,
        );
        let pass_long = dmath::clamp(desired_pass, min_pass, seg_len);

        for (pad, pad_penalty) in [
            (0.18_f32, 0.0_f32),
            (0.06_f32, 0.25_f32),
            (0.01_f32, 0.45_f32),
        ] {
            let raw_lat = if side > 0.0 {
                end_extent + ai.agent.radius + pad
            } else {
                end_extent - ai.agent.radius - pad
            };
            // If `side * raw_lat <= 0`, the agent is already laterally clear of this end by at
            // least `pad`, so the lane runs straight ahead along `fwd` (`lat_target = 0`).
            let lat_target = if side > 0.0 {
                dmath::max(0.0, raw_lat)
            } else {
                dmath::min(0.0, raw_lat)
            };
            let p_side = ai.pos + right * lat_target;
            let p_shoulder = ai.pos + fwd * shoulder_long + right * lat_target;
            let p_pass = ai.pos + fwd * pass_long + right * lat_target;
            if !vec3_in_range(p_side, -MAX_NAV_COORD, MAX_NAV_COORD)
                || !vec3_in_range(p_shoulder, -MAX_NAV_COORD, MAX_NAV_COORD)
                || !vec3_in_range(p_pass, -MAX_NAV_COORD, MAX_NAV_COORD)
            {
                continue;
            }

            let mut l_ok = false;
            let mut diag_ok = false;

            if let Some(snp) = start_np {
                let p_side_y = Vec3::new(p_side.x, snp.pos.y, p_side.z);
                match barrier_segment_probe(
                    mesh,
                    obs_footprints,
                    snp,
                    p_side_y,
                    idx,
                    agents,
                    stationary_flags,
                    true,
                )? {
                    BarrierLegProbe::Clear(side_np) => {
                        let p_pass_y = Vec3::new(p_pass.x, side_np.pos.y, p_pass.z);
                        if matches!(
                            barrier_segment_probe(
                                mesh,
                                obs_footprints,
                                side_np,
                                p_pass_y,
                                idx,
                                agents,
                                stationary_flags,
                                false,
                            )?,
                            BarrierLegProbe::Clear(_)
                        ) {
                            l_ok = true;
                        }
                    }
                    BarrierLegProbe::WallHit(wall_np) => {
                        // When `fwd` tilts slightly away from an open wall, `p_side` can poke
                        // past the wall even though hugging the wall
                        // (`snp -> wall_np -> p_shoulder -> p_pass`) fits strictly inside and
                        // clears all obstacles and stationary peers on every surface sub-segment.
                        let lat_prog = ((wall_np.pos.x - snp.pos.x) * right.x
                            + (wall_np.pos.z - snp.pos.z) * right.z)
                            * side;
                        if lat_prog > 1e-3 {
                            let p_sh_y = Vec3::new(p_shoulder.x, wall_np.pos.y, p_shoulder.z);
                            if let BarrierLegProbe::Clear(sh_np) = barrier_segment_probe(
                                mesh,
                                obs_footprints,
                                wall_np,
                                p_sh_y,
                                idx,
                                agents,
                                stationary_flags,
                                false,
                            )? {
                                let p_pass_y = Vec3::new(p_pass.x, sh_np.pos.y, p_pass.z);
                                if matches!(
                                    barrier_segment_probe(
                                        mesh,
                                        obs_footprints,
                                        sh_np,
                                        p_pass_y,
                                        idx,
                                        agents,
                                        stationary_flags,
                                        false,
                                    )?,
                                    BarrierLegProbe::Clear(_)
                                ) {
                                    l_ok = true;
                                }
                            }
                        }
                    }
                    BarrierLegProbe::Blocked => {}
                }
                if !l_ok {
                    let p_sh_y = Vec3::new(p_shoulder.x, snp.pos.y, p_shoulder.z);
                    if let BarrierLegProbe::Clear(sh_np) = barrier_segment_probe(
                        mesh,
                        obs_footprints,
                        snp,
                        p_sh_y,
                        idx,
                        agents,
                        stationary_flags,
                        true,
                    )? {
                        let p_pass_y = Vec3::new(p_pass.x, sh_np.pos.y, p_pass.z);
                        if matches!(
                            barrier_segment_probe(
                                mesh,
                                obs_footprints,
                                sh_np,
                                p_pass_y,
                                idx,
                                agents,
                                stationary_flags,
                                false,
                            )?,
                            BarrierLegProbe::Clear(_)
                        ) {
                            diag_ok = true;
                        }
                    }
                }
            } else {
                if seg_clear(ai.pos, p_side, true) && seg_clear(p_side, p_pass, false) {
                    l_ok = true;
                }
                if !l_ok
                    && seg_clear(ai.pos, p_shoulder, true)
                    && seg_clear(p_shoulder, p_pass, false)
                {
                    diag_ok = true;
                }
            }

            if l_ok {
                return Ok(Some(SideOption {
                    side,
                    lat_target,
                    cost: lat_target.abs() + pad_penalty,
                    side_long: 0.0,
                    shoulder_long,
                    use_diag: false,
                    retreat_perp: false,
                }));
            }
            if diag_ok {
                return Ok(Some(SideOption {
                    side,
                    lat_target,
                    cost: lat_target.abs() + pad_penalty,
                    side_long: 0.0,
                    shoulder_long,
                    use_diag: true,
                    retreat_perp: false,
                }));
            }
        }

        // Fallback: retreat-assisted lane (`start -> p_diag -> p_pass` direct tangent diagonal or
        // 3-leg perpendicular retreat `start -> p_back -> p_side -> p_pass`) when the primary
        // lateral/diagonal chord is clipped by inner or tilted-outward barrier members (e.g.
        // starting close to a wide 4+ peer row, or curving laterally around a finite row where
        // `+right` tilts slightly toward the outer peer). Only runs after the primary loop finds
        // no lane on this side, preserving all direct-lane paths bit-for-bit.
        for (pad, pad_penalty) in [
            (0.18_f32, 0.0_f32),
            (0.06_f32, 0.25_f32),
            (0.01_f32, 0.45_f32),
        ] {
            let raw_lat = if side > 0.0 {
                end_extent + ai.agent.radius + pad
            } else {
                end_extent - ai.agent.radius - pad
            };
            let lat_target = if side > 0.0 {
                dmath::max(0.0, raw_lat)
            } else {
                dmath::min(0.0, raw_lat)
            };
            if lat_target.abs() <= 1e-4 {
                continue;
            }
            let p_pass = ai.pos + fwd * pass_long + right * lat_target;
            if !vec3_in_range(p_pass, -MAX_NAV_COORD, MAX_NAV_COORD) {
                continue;
            }
            let margin = dmath::min_f64(
                dmath::min_f64(f64::from(pad), 0.04),
                dmath::max_f64(1e-3, 0.5 * f64::from(ai.agent.radius)),
            );
            let lat_t64 = f64::from(lat_target);
            let side_f64 = if side > 0.0 { 1.0_f64 } else { -1.0_f64 };
            let lat_t_abs = lat_t64 * side_f64;

            // 1. Bounded fixed-point `f64` 2D ray-circle tangent longitudinal offset `diag_l < 0`
            //    so the direct 2-leg chord `start -> (diag_l, lat_target)` clears every colliding
            //    exit-side barrier member by `req` (commutative `min` over `members`, ignores
            //    trailing members already behind the chord, and works even right against a back
            //    wall where a perpendicular `p_back` corner would step outside the navmesh).
            //    Scan `overlapping_exit_peer` in a dedicated pass first so an early `ty_s <= 1e-6`
            //    exit can never mask an overlapping member later in `members` (spawn-order invariant).
            let overlapping_exit_peer = members.iter().any(|&u| {
                let au = &agents[u];
                let rel_x = f64::from(au.pos.x) - f64::from(ai.pos.x);
                let rel_z = f64::from(au.pos.z) - f64::from(ai.pos.z);
                let long_u = rel_x * fwd_x64 + rel_z * fwd_z64;
                let lat_abs = (rel_x * right_x64 + rel_z * right_z64) * side_f64;
                if lat_abs <= 0.0 {
                    return false;
                }
                let r_sum = f64::from(ai.agent.radius) + f64::from(au.agent.radius);
                long_u * long_u + lat_abs * lat_abs <= r_sum * r_sum
            });
            let mut diag_l = 0.0_f64;
            let mut diag_possible = !overlapping_exit_peer;
            if diag_possible {
                for _ in 0..members.len() {
                    let mut next_d = diag_l;
                    let s2 = diag_l * diag_l + lat_t_abs * lat_t_abs;
                    for &u in &members {
                        let au = &agents[u];
                        let rel_x = f64::from(au.pos.x) - f64::from(ai.pos.x);
                        let rel_z = f64::from(au.pos.z) - f64::from(ai.pos.z);
                        let long_u = rel_x * fwd_x64 + rel_z * fwd_z64;
                        let lat_abs = (rel_x * right_x64 + rel_z * right_z64) * side_f64;
                        if lat_abs <= 0.0 {
                            continue;
                        }
                        let r_sum = f64::from(ai.agent.radius) + f64::from(au.agent.radius);
                        let d2 = long_u * long_u + lat_abs * lat_abs;
                        let req = dmath::min_f64(r_sum + margin, 0.5 * (r_sum + d2.sqrt()));
                        let t = dmath::clamp_f64(
                            (long_u * diag_l + lat_abs * lat_t_abs) / s2,
                            0.0,
                            1.0,
                        );
                        let dx = long_u - t * diag_l;
                        let dy = lat_abs - t * lat_t_abs;
                        if dx * dx + dy * dy >= req * req {
                            continue;
                        }
                        let h = dmath::max_f64(0.0, d2 - req * req).sqrt();
                        let tx = h * long_u - req * lat_abs;
                        let ty_s = h * lat_abs + req * long_u;
                        if ty_s <= 1e-6 {
                            diag_possible = false;
                            break;
                        }
                        let cand_s = lat_t_abs * (tx / ty_s);
                        if cand_s < next_d {
                            next_d = cand_s;
                        }
                    }
                    if !diag_possible || next_d >= diag_l - 1e-6 {
                        break;
                    }
                    diag_l = next_d;
                }
            }

            // 2. Fixed-point backward clearance `back_l < 0` in `f64` for 3-leg perpendicular
            //    retreat (`start -> p_back -> p_side -> p_pass`, strictly commutative `min` over
            //    sorted `members`, guaranteed to converge in `<= members.len()` passes).
            let mut back_l = 0.0_f64;
            for _ in 0..members.len() {
                let mut next_b = back_l;
                for &u in &members {
                    let au = &agents[u];
                    let rel_x = f64::from(au.pos.x) - f64::from(ai.pos.x);
                    let rel_z = f64::from(au.pos.z) - f64::from(ai.pos.z);
                    let long_u = rel_x * fwd_x64 + rel_z * fwd_z64;
                    let lat_u = rel_x * right_x64 + rel_z * right_z64;
                    let req = f64::from(ai.agent.radius) + f64::from(au.agent.radius) + margin;
                    let clamped_lat = if lat_t64 > 0.0 {
                        dmath::clamp_f64(lat_u, 0.0, lat_t64)
                    } else {
                        dmath::clamp_f64(lat_u, lat_t64, 0.0)
                    };
                    let dl = long_u - back_l;
                    let dw = lat_u - clamped_lat;
                    if dl * dl + dw * dw < req * req {
                        let clearance = dmath::max_f64(0.0, req * req - dw * dw).sqrt();
                        let cand = long_u - clearance;
                        if cand < next_b {
                            next_b = cand;
                        }
                    }
                }
                if next_b >= back_l - 1e-6 {
                    break;
                }
                back_l = next_b;
            }

            let diag_cand = if diag_possible && diag_l.is_finite() && diag_l < -1e-4 {
                let s_long = diag_l as f32;
                let cost = dmath::hypot(s_long, lat_target) + (-s_long) + pad_penalty;
                (s_long.is_finite() && s_long < -1e-4 && cost.is_finite()).then_some((s_long, cost))
            } else {
                None
            };
            let perp_cand = if back_l.is_finite() && back_l < -1e-4 {
                let side_long = back_l as f32;
                let cost = lat_target.abs() + pad_penalty + 2.0 * (-side_long);
                (side_long.is_finite() && side_long < -1e-4 && cost.is_finite())
                    .then_some((side_long, cost))
            } else {
                None
            };

            let probe_diag = |s_long: f32, cost: f32| -> Result<Option<SideOption>, Error> {
                let p_diag = ai.pos + fwd * s_long + right * lat_target;
                if !vec3_in_range(p_diag, -MAX_NAV_COORD, MAX_NAV_COORD) {
                    return Ok(None);
                }
                if let Some(snp) = start_np {
                    let p_diag_y = Vec3::new(p_diag.x, snp.pos.y, p_diag.z);
                    match barrier_segment_probe(
                        mesh,
                        obs_footprints,
                        snp,
                        p_diag_y,
                        idx,
                        agents,
                        stationary_flags,
                        true,
                    )? {
                        BarrierLegProbe::Clear(side_np) => {
                            let p_pass_y = Vec3::new(p_pass.x, side_np.pos.y, p_pass.z);
                            if matches!(
                                barrier_segment_probe(
                                    mesh,
                                    obs_footprints,
                                    side_np,
                                    p_pass_y,
                                    idx,
                                    agents,
                                    stationary_flags,
                                    false,
                                )?,
                                BarrierLegProbe::Clear(_)
                            ) {
                                return Ok(Some(SideOption {
                                    side,
                                    lat_target,
                                    cost,
                                    side_long: s_long,
                                    shoulder_long,
                                    use_diag: false,
                                    retreat_perp: false,
                                }));
                            }
                        }
                        BarrierLegProbe::WallHit(wall_np) => {
                            // Tight back-wall glide: when the tangent chord hits a back wall,
                            // snap `p_diag` onto the mesh wall and validate `snp -> wall_np ->
                            // clamped_np -> p_pass` across every surface sub-segment. Always probe
                            // the direct chord `snp -> clamped_np` before preferring it so wall
                            // pullbacks (`<= 1 mm` from `snp`) glide cleanly at full speed without
                            // ever bypassing obstacles, peers, or concave chasms along the chord.
                            if let Some(clamped_np) =
                                nearest_point(mesh, p_diag_y, cfg.max_vertical_snap, ai.agent.mask)?
                            {
                                let wall_dx = wall_np.pos.x - snp.pos.x;
                                let wall_dz = wall_np.pos.z - snp.pos.z;
                                let wall_lat_prog = (wall_dx * right.x + wall_dz * right.z) * side;
                                let clamp_dx = clamped_np.pos.x - snp.pos.x;
                                let clamp_dz = clamped_np.pos.z - snp.pos.z;
                                let clamp_lat_prog =
                                    (clamp_dx * right.x + clamp_dz * right.z) * side;
                                if clamp_lat_prog > 1e-3 && clamp_lat_prog + 1e-4 >= wall_lat_prog {
                                    let allow_receding_wall = dist_sq_xz(wall_np.pos, snp.pos)
                                        <= 1e-6
                                        && (wall_np.pos.y - snp.pos.y).abs() <= 1e-2;
                                    if let BarrierLegProbe::Clear(side_np) = barrier_segment_probe(
                                        mesh,
                                        obs_footprints,
                                        wall_np,
                                        clamped_np.pos,
                                        idx,
                                        agents,
                                        stationary_flags,
                                        allow_receding_wall,
                                    )? {
                                        let p_pass_y = Vec3::new(p_pass.x, side_np.pos.y, p_pass.z);
                                        if matches!(
                                            barrier_segment_probe(
                                                mesh,
                                                obs_footprints,
                                                side_np,
                                                p_pass_y,
                                                idx,
                                                agents,
                                                stationary_flags,
                                                false,
                                            )?,
                                            BarrierLegProbe::Clear(_)
                                        ) {
                                            let use_direct_clamp = matches!(
                                                barrier_segment_probe(
                                                    mesh,
                                                    obs_footprints,
                                                    snp,
                                                    clamped_np.pos,
                                                    idx,
                                                    agents,
                                                    stationary_flags,
                                                    true,
                                                )?,
                                                BarrierLegProbe::Clear(direct_np)
                                                    if direct_np.poly == side_np.poly
                                                        && (direct_np.pos.y - side_np.pos.y).abs()
                                                            <= 1e-3
                                            );
                                            let (leg_dx, leg_dz, path_len) = if use_direct_clamp {
                                                (
                                                    clamp_dx,
                                                    clamp_dz,
                                                    dmath::hypot(clamp_dx, clamp_dz),
                                                )
                                            } else {
                                                let seg1 = dmath::hypot(wall_dx, wall_dz);
                                                let seg2 = dmath::hypot(
                                                    clamped_np.pos.x - wall_np.pos.x,
                                                    clamped_np.pos.z - wall_np.pos.z,
                                                );
                                                (wall_dx, wall_dz, seg1 + seg2)
                                            };
                                            let leg_len = dmath::hypot(leg_dx, leg_dz);
                                            let leg_s_long = leg_dx * fwd.x + leg_dz * fwd.z;
                                            let leg_lat = leg_dx * right.x + leg_dz * right.z;
                                            let clamp_s_long = clamp_dx * fwd.x + clamp_dz * fwd.z;
                                            let wall_cost = path_len
                                                + dmath::max(0.0, -clamp_s_long)
                                                + pad_penalty;
                                            if wall_cost.is_finite() && leg_len > 1e-3 {
                                                if leg_s_long < 0.0 {
                                                    return Ok(Some(SideOption {
                                                        side,
                                                        lat_target: leg_lat,
                                                        cost: wall_cost,
                                                        side_long: leg_s_long,
                                                        shoulder_long,
                                                        use_diag: false,
                                                        retreat_perp: false,
                                                    }));
                                                } else if leg_lat.abs() > 1e-4 {
                                                    return Ok(Some(SideOption {
                                                        side,
                                                        lat_target: leg_lat,
                                                        cost: wall_cost,
                                                        side_long: 0.0,
                                                        shoulder_long: leg_s_long,
                                                        use_diag: true,
                                                        retreat_perp: false,
                                                    }));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        BarrierLegProbe::Blocked => {}
                    }
                    Ok(None)
                } else if seg_clear(ai.pos, p_diag, true) && seg_clear(p_diag, p_pass, false) {
                    Ok(Some(SideOption {
                        side,
                        lat_target,
                        cost,
                        side_long: s_long,
                        shoulder_long,
                        use_diag: false,
                        retreat_perp: false,
                    }))
                } else {
                    Ok(None)
                }
            };

            let probe_perp = |side_long: f32, cost: f32| -> Result<Option<SideOption>, Error> {
                let p_back = ai.pos + fwd * side_long;
                let p_side = p_back + right * lat_target;
                if !vec3_in_range(p_back, -MAX_NAV_COORD, MAX_NAV_COORD)
                    || !vec3_in_range(p_side, -MAX_NAV_COORD, MAX_NAV_COORD)
                {
                    return Ok(None);
                }
                let ok = if let Some(snp) = start_np {
                    let p_back_y = Vec3::new(p_back.x, snp.pos.y, p_back.z);
                    if let BarrierLegProbe::Clear(back_np) = barrier_segment_probe(
                        mesh,
                        obs_footprints,
                        snp,
                        p_back_y,
                        idx,
                        agents,
                        stationary_flags,
                        true,
                    )? {
                        let p_side_y = Vec3::new(p_side.x, back_np.pos.y, p_side.z);
                        if let BarrierLegProbe::Clear(side_np) = barrier_segment_probe(
                            mesh,
                            obs_footprints,
                            back_np,
                            p_side_y,
                            idx,
                            agents,
                            stationary_flags,
                            false,
                        )? {
                            let p_pass_y = Vec3::new(p_pass.x, side_np.pos.y, p_pass.z);
                            matches!(
                                barrier_segment_probe(
                                    mesh,
                                    obs_footprints,
                                    side_np,
                                    p_pass_y,
                                    idx,
                                    agents,
                                    stationary_flags,
                                    false,
                                )?,
                                BarrierLegProbe::Clear(_)
                            )
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    seg_clear(ai.pos, p_back, true)
                        && seg_clear(p_back, p_side, false)
                        && seg_clear(p_side, p_pass, false)
                };
                Ok(ok.then_some(SideOption {
                    side,
                    lat_target,
                    cost,
                    side_long,
                    shoulder_long,
                    use_diag: false,
                    retreat_perp: true,
                }))
            };

            // Probe the lower-cost option first so valid cheaper retreats skip unnecessary probes
            // (including extreme-angle `diag_l` raycasts when a short `perp` retreat is cheaper).
            // Probe `deep_s = -(r_i + 0.55)` before 3-leg `perp_cand` only when already
            // overlapping an exit-side barrier peer (preserving #347's 2-leg receding diagonal);
            // otherwise treat `deep_s` strictly as a backup when tighter candidates are blocked.
            let deep_s = -(ai.agent.radius + 0.55);
            let deep_cost = dmath::hypot(deep_s, lat_target) + (-deep_s) + pad_penalty;
            if overlapping_exit_peer {
                if let Some(opt) = probe_diag(deep_s, deep_cost)? {
                    return Ok(Some(opt));
                }
                if let Some((sl, c)) = perp_cand
                    && let Some(opt) = probe_perp(sl, c)?
                {
                    return Ok(Some(opt));
                }
            } else if let Some((dc_s, dc_c)) = diag_cand {
                let perp_first = perp_cand.is_some_and(|(_, pc)| pc < dc_c);
                if perp_first {
                    if let Some((sl, c)) = perp_cand
                        && let Some(opt) = probe_perp(sl, c)?
                    {
                        return Ok(Some(opt));
                    }
                    if let Some(opt) = probe_diag(dc_s, dc_c)? {
                        return Ok(Some(opt));
                    }
                } else {
                    if let Some(d_opt) = probe_diag(dc_s, dc_c)? {
                        if let Some((sl, pc)) = perp_cand
                            && pc < d_opt.cost
                            && let Some(p_opt) = probe_perp(sl, pc)?
                        {
                            return Ok(Some(p_opt));
                        }
                        return Ok(Some(d_opt));
                    }
                    if let Some((sl, c)) = perp_cand
                        && let Some(opt) = probe_perp(sl, c)?
                    {
                        return Ok(Some(opt));
                    }
                }
                if let Some(opt) = probe_diag(deep_s, deep_cost)? {
                    return Ok(Some(opt));
                }
            } else {
                if let Some((sl, c)) = perp_cand
                    && let Some(opt) = probe_perp(sl, c)?
                {
                    return Ok(Some(opt));
                }
                if let Some(opt) = probe_diag(deep_s, deep_cost)? {
                    return Ok(Some(opt));
                }
            }
        }
        Ok(None)
    };

    let opt_pos = check_side(1.0)?;
    let opt_neg = check_side(-1.0)?;
    let chosen = match (opt_pos, opt_neg) {
        (None, None) => {
            if !min_front_edge.is_finite() {
                return Ok(None);
            }
            // Both sides of the barrier are blocked (e.g., a wall-to-wall sealed corridor or a
            // doorway not yet exited). Approach smoothly along `fwd` using the discrete-Euler
            // stopping envelope `v^2 / (2a) + v * dt <= front_clear`, guaranteeing `v * dt <=
            // front_clear` and zero overshoot past the `0.08 m` standoff whenever the agent enters
            // `cfg.neighbor_dist` within its stopping envelope (`v_entry <= brake_v(front_clear_entry)`).
            let front_clear = min_front_edge - (ai.agent.radius + 0.08);
            let approach_speed = dmath::min(pref_speed, discrete_euler_brake_speed(front_clear));
            let vel = if approach_speed > 0.0 {
                Vec3::new(
                    canon_zero_f32(fwd.x * approach_speed),
                    0.0,
                    canon_zero_f32(fwd.z * approach_speed),
                )
            } else {
                Vec3::ZERO
            };
            return Ok(Some(StationaryBarrierBypass {
                vel,
                members,
                max_leg_speed: None,
                retreat_back_cap: None,
                suppress_retreat_halos: false,
                #[cfg(test)]
                chosen_side: 0.0,
            }));
        }
        (Some(p), None) => p,
        (None, Some(n)) => n,
        (Some(p), Some(n)) => {
            if p.cost <= n.cost + 0.10 {
                p
            } else {
                n
            }
        }
    };

    // 6. Compute smooth tangent/diagonal bypass velocity without cutting across unvalidated
    //    corners, obstacles, or flanking barrier members.
    let mut out_speed = pref_speed;
    let mut max_leg_speed: Option<f32> = None;
    let mut retreat_back_cap: Option<(Vec3, f32)> = None;
    let mut suppress_retreat_halos = false;
    let aim = if chosen.retreat_perp {
        // 3-leg perpendicular retreat: `start -> p_back -> p_side -> p_pass` is validated while
        // the direct diagonal `start -> p_side` is clipped or more expensive; back out along `-fwd`
        // bounded by the discrete-Euler stopping envelope over `-chosen.side_long` so the agent
        // never overshoots past `p_back` into behind peers or obstacles.
        out_speed = dmath::min(out_speed, discrete_euler_brake_speed(-chosen.side_long));
        max_leg_speed = Some(out_speed);
        suppress_retreat_halos = true;
        -fwd
    } else if chosen.side_long < 0.0 {
        let leg_len = dmath::hypot(chosen.side_long, chosen.lat_target);
        out_speed = dmath::min(out_speed, discrete_euler_brake_speed(leg_len));
        max_leg_speed = Some(out_speed);
        suppress_retreat_halos = true;
        fwd * chosen.side_long + right * chosen.lat_target
    } else if chosen.lat_target.abs() <= 1e-4 {
        fwd
    } else if chosen.use_diag {
        fwd * chosen.shoulder_long + right * chosen.lat_target
    } else {
        let mut fwd_step = if min_front_edge.is_finite() {
            let front_clear = min_front_edge - (ai.agent.radius + 0.18);
            if front_clear > 0.0 {
                dmath::min(front_clear, chosen.shoulder_long)
            } else {
                0.0
            }
        } else {
            0.0
        };
        if fwd_step > 1e-4 {
            let p_aim = ai.pos + fwd * fwd_step + right * chosen.lat_target;
            let shortcut_clear = if !vec3_in_range(p_aim, -MAX_NAV_COORD, MAX_NAV_COORD) {
                false
            } else if let Some(snp) = start_np {
                let p_aim_y = Vec3::new(p_aim.x, snp.pos.y, p_aim.z);
                matches!(
                    barrier_segment_probe(
                        mesh,
                        obs_footprints,
                        snp,
                        p_aim_y,
                        idx,
                        agents,
                        stationary_flags,
                        true,
                    )?,
                    BarrierLegProbe::Clear(_)
                )
            } else {
                seg_clear(ai.pos, p_aim, true)
            };
            if !shortcut_clear {
                fwd_step = 0.0;
            }
        }
        fwd * fwd_step + right * chosen.lat_target
    };
    let dir = try_normalize_xz(aim).unwrap_or(right * chosen.side);
    let mut vel = Vec3::new(
        canon_zero_f32(dir.x * out_speed),
        0.0,
        canon_zero_f32(dir.z * out_speed),
    );

    // When exiting a retreat onto a lateral, forward, or shallower diagonal bypass while still
    // carrying excess backward velocity (`v_back > max(0, -vel · fwd)`), isotropic `step_velocity`
    // (`||Δv|| <= max_accel * dt`) would split the acceleration budget into lateral change and
    // bleed `-fwd` velocity past `p_back` into behind peers/obstacles. Whenever `||vel - v|| >
    // safe_dv`, solve the cancellation-free convex blend `w(α) = b_vel + α * (vel - b_vel)` with
    // `||w - v|| == safe_dv` (or pure `+fwd` braking `b_vel` when `||b_vel - v|| >= safe_dv`) and
    // set `max_leg_speed = Some(w_spd)` alongside `retreat_back_cap = Some((fwd, want_b))` so
    // Step 4 passes undeflected `w` through unclamped while preventing non-overlapping `-fwd`
    // soft halos from turning an elevated `w_spd` into backward acceleration (resuming `out_speed`
    // capping on the next tick once `v_back <= want_back`). Skip when `chosen.retreat_perp` is
    // active: a diagonal-to-`retreat_perp` transition intentionally cancels lateral slide along
    // pure `-fwd`.
    if !chosen.retreat_perp && ai.agent.max_accel > 0.0 && dt > 0.0 {
        let vx = f64::from(ai.steered_vel.x);
        let vz = f64::from(ai.steered_vel.z);
        let tx = f64::from(vel.x);
        let tz = f64::from(vel.z);
        let v_back = -(vx * fwd_x64 + vz * fwd_z64);
        let target_back = -(tx * fwd_x64 + tz * fwd_z64);
        let want_back = dmath::max_f64(0.0, target_back);
        let excess_back = v_back - want_back;
        if v_back > 1e-4 && excess_back > 1e-4 {
            let max_spd = f64::from(ai.agent.max_speed);
            let max_dv = f64::from(ai.agent.max_accel) * f64::from(dt);
            let eps = f64::from(f32::EPSILON);
            let safe_dv = dmath::max_f64(0.0, max_dv * (1.0 - 8.0 * eps) - 2.0 * max_spd * eps);
            let dv_full_sq = (tx - vx) * (tx - vx) + (tz - vz) * (tz - vz);
            let r2 = safe_dv * safe_dv;
            if dv_full_sq > r2 {
                let want_b = dmath::min_f64(want_back, max_spd);
                let lat_max = dmath::max_f64(0.0, max_spd * max_spd - want_b * want_b).sqrt();
                let v_lat = vx * right_x64 + vz * right_z64;
                let v_lat_keep = dmath::clamp_f64(v_lat, -lat_max, lat_max);
                let bx = -want_b * fwd_x64 + v_lat_keep * right_x64;
                let bz = -want_b * fwd_z64 + v_lat_keep * right_z64;
                let d0x = bx - vx;
                let d0z = bz - vz;
                let d0_sq = d0x * d0x + d0z * d0z;
                let (wx, wz) = if d0_sq >= r2 {
                    (bx, bz)
                } else {
                    let dux = tx - bx;
                    let duz = tz - bz;
                    let du_sq = dux * dux + duz * duz;
                    if du_sq > 0.0 {
                        let b_half = d0x * dux + d0z * duz;
                        let c = d0_sq - r2;
                        let disc = dmath::max_f64(0.0, b_half * b_half - du_sq * c);
                        let alpha = if b_half >= 0.0 {
                            let denom = b_half + disc.sqrt();
                            if denom > 0.0 { (-c) / denom } else { 0.0 }
                        } else {
                            (-b_half + disc.sqrt()) / du_sq
                        };
                        let a = dmath::clamp_f64(alpha, 0.0, 1.0);
                        (bx + a * dux, bz + a * duz)
                    } else {
                        (bx, bz)
                    }
                };
                vel = Vec3::new(canon_zero_f32(wx as f32), 0.0, canon_zero_f32(wz as f32));
                let w_spd = dmath::hypot(vel.x, vel.z);
                max_leg_speed = Some(w_spd);
                retreat_back_cap = Some((fwd, want_b as f32));
            }
        }
    }

    Ok(Some(StationaryBarrierBypass {
        vel,
        members,
        max_leg_speed,
        retreat_back_cap,
        suppress_retreat_halos,
        #[cfg(test)]
        chosen_side: chosen.side,
    }))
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
    let mut obstacles: Vec<(Entity, ObstacleFootprint, u32, u32)> = Vec::new();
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
                    obs.agent_layer,
                    obs.agent_mask,
                ));
            }
        }
    }
    obstacles.sort_unstable_by_key(|(e, _, _, _)| *e);

    let obs_footprints: Vec<ObstacleFootprint> = obstacles.iter().map(|(_, f, _, _)| *f).collect();
    let obs_filters: Vec<(u32, u32)> = obstacles.iter().map(|(_, _, l, m)| (*l, *m)).collect();
    let obs_all_default = obs_filters.iter().all(|&(l, m)| l == 1 && m == u32::MAX);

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
    let tick = ctx.tick();
    if dt == 0.0 {
        ctx.observe::<NavUnreachableTrace>(|trace| trace.commit_empty_tick(tick))?;
        return Ok(());
    }
    ctx.observe::<NavUnreachableTrace>(|trace| trace.begin_staged(tick))?;

    let mut repath_cursor = ctx.res::<NavTelemetry>()?.repath_cursor as usize;
    let mut events: Vec<NavEvent> = Vec::new();
    let mut repaths_used = 0u32;
    let mut paths_computed_delta = 0u64;
    let mesh_ver = mesh.version();
    let n_agents = agents.len();

    let candidates = Obstacles::new_filtered(
        &obs_footprints,
        &obs_filters,
        agents.iter().map(|a| a.agent.radius),
    );
    let (union_obs_layer, union_obs_mask) = candidates.union_filter();
    let mut obs_hash_cache: std::collections::BTreeMap<(u32, u32), u64> =
        std::collections::BTreeMap::new();
    let agent_obs_hashes: Vec<u64> = agents
        .iter()
        .map(|a| {
            let key = (a.agent.obstacle_layer, a.agent.obstacle_mask);
            *obs_hash_cache
                .entry(key)
                .or_insert_with(|| hash_blocking_obstacles_for_agent(&obstacles, key.0, key.1))
        })
        .collect();
    let mut agent_obs_buf: Vec<ObstacleFootprint> = Vec::new();
    let mut agent_obs_orig_indices: Vec<usize> = Vec::new();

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

        let agent_obs_hash = agent_obs_hashes[i];
        let target_changed = aw.agent.cached_target != Some(target);
        let mesh_changed = aw.agent.cached_mesh_version != mesh_ver;
        let obs_changed = aw.agent.cached_obstacle_hash != agent_obs_hash;

        // Check immediate arrival before running A*, with tight vertical tolerance.
        let horiz_dist_goal = dist_sq_xz(aw.pos, target).sqrt();
        let vert_dist_goal = (aw.pos.y - target.y).abs();
        let vert_tol = arrival_vert_tol(&cfg, &aw.agent);
        if horiz_dist_goal <= aw.agent.arrival_tolerance && vert_dist_goal <= vert_tol {
            let newly_arrived = aw.agent.status != NavAgentStatus::Arrived || target_changed;
            aw.agent.status = NavAgentStatus::Arrived;
            aw.agent.cached_target = Some(target);
            aw.agent.cached_mesh_version = mesh_ver;
            aw.agent.cached_obstacle_hash = agent_obs_hash;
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
            aw.agent.cached_obstacle_hash = agent_obs_hash;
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
                let (agent_obs, is_identity_obs) = filter_agent_obstacles(
                    &obstacles,
                    &obs_footprints,
                    obs_all_default,
                    union_obs_layer,
                    union_obs_mask,
                    aw.agent.obstacle_layer,
                    aw.agent.obstacle_mask,
                    &mut agent_obs_buf,
                    Some(&mut agent_obs_orig_indices),
                );
                let pq = PathQuery {
                    area_mask: aw.agent.mask,
                    max_vertical_snap: cfg.max_vertical_snap,
                    max_expansions: cfg.max_astar_expansions,
                    agent_radius: aw.agent.radius,
                    obstacles: agent_obs,
                };
                let (mut res, unreachable_reason) =
                    find_path_with_diagnostics(&mesh, aw.pos, need.target, &pq)?;
                if res.waypoints.len() > MAX_AGENT_PATH_LEN {
                    res.waypoints.truncate(MAX_AGENT_PATH_LEN);
                    if res.status == PathStatus::Complete {
                        res.status = PathStatus::Partial;
                    }
                }

                let prev_status = aw.agent.status;
                aw.agent.cached_target = Some(need.target);
                aw.agent.cached_mesh_version = mesh_ver;
                aw.agent.cached_obstacle_hash = agent_obs_hashes[idx];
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
                                agent_obs,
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
                        let emitted_event =
                            prev_status != NavAgentStatus::Unreachable || state_invalidated;
                        if emitted_event {
                            repath_events[idx] = Some(NavEvent {
                                agent: aw.entity,
                                kind: NavEventKind::Unreachable,
                                target: need.target,
                                path_len: 0,
                                remaining_distance: need.horiz_dist_goal,
                            });
                        }
                        if let Some(reason) = unreachable_reason {
                            ctx.observe::<NavUnreachableTrace>(|trace| {
                                let obstacle_entity = reason.obstacle_index().and_then(|oi| {
                                    let orig_idx = if is_identity_obs {
                                        oi
                                    } else {
                                        *agent_obs_orig_indices.get(oi)?
                                    };
                                    obstacles.get(orig_idx).map(|(e, _, _, _)| *e)
                                });
                                trace.stage_sample(NavUnreachableSample {
                                    tick,
                                    agent: aw.entity,
                                    start: aw.pos,
                                    target: need.target,
                                    area_mask: aw.agent.mask,
                                    agent_radius: aw.agent.radius,
                                    max_vertical_snap: cfg.max_vertical_snap,
                                    expansions: res.expansions,
                                    emitted_event,
                                    reason,
                                    obstacle_entity,
                                });
                            })?;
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
            let (agent_obs, _) = filter_agent_obstacles(
                &obstacles,
                &obs_footprints,
                obs_all_default,
                union_obs_layer,
                union_obs_mask,
                aw.agent.obstacle_layer,
                aw.agent.obstacle_mask,
                &mut agent_obs_buf,
                None,
            );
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
                    &mesh, agent_obs, np, next_wp, true, &aw.agent, &cfg,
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
                        agent_obs,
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
                                &mesh, agent_obs, np, wp, true, &aw.agent, &cfg,
                            )?
                            .is_none()
                        {
                            find_corner_clearance_target(
                                &mesh,
                                agent_obs,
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
                                &mesh, agent_obs, np, next_wp, true, &aw.agent, &cfg,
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
                                        agent_obs,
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
                                &mesh, agent_obs, np, wp, true, &aw.agent, &cfg,
                            )?
                            .is_none()
                            && let Some(corner_pt) = find_corner_clearance_target(
                                &mesh,
                                agent_obs,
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
                && occluded_by_same_obstacle(agent_obs, wp, aw.pos, aw.agent.radius);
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
        let mut barrier_bypasses: Vec<Option<StationaryBarrierBypass>> = Vec::new();
        let stationary_count = agents
            .iter()
            .filter(|a| is_stationary_barrier_peer(a))
            .count();
        let has_moving_avoider = agents.iter().any(is_moving_barrier_avoider);
        if stationary_count >= 2 && has_moving_avoider {
            let stationary_flags: Vec<bool> =
                agents.iter().map(is_stationary_barrier_peer).collect();
            barrier_bypasses.reserve(n_agents);
            for (i, vel_slot) in vel_work.iter_mut().enumerate() {
                let bypass = if is_moving_barrier_avoider(&agents[i]) {
                    let (agent_obs, _) = filter_agent_obstacles(
                        &obstacles,
                        &obs_footprints,
                        obs_all_default,
                        union_obs_layer,
                        union_obs_mask,
                        agents[i].agent.obstacle_layer,
                        agents[i].agent.obstacle_mask,
                        &mut agent_obs_buf,
                        None,
                    );
                    compute_stationary_barrier_bypass(
                        i,
                        &agents,
                        &stationary_flags,
                        &mesh,
                        agent_obs,
                        &cfg,
                        dt,
                    )?
                } else {
                    None
                };
                if let Some(ref b) = bypass {
                    *vel_slot = b.vel;
                }
                barrier_bypasses.push(bypass);
            }
        }

        let mut next_vel = vel_work.clone();
        let mut soft_obs_terms: Vec<[f64; 3]> = Vec::new();
        let mut lookahead_obs_terms: Vec<[f64; 2]> = Vec::new();
        for pass in 0..avoidance_passes {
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

                let agent_cands =
                    candidates.for_agent(ai.agent.obstacle_layer, ai.agent.obstacle_mask);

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

                let bypass_ref = barrier_bypasses.get(i).and_then(|o| o.as_ref());
                let base_vel = bypass_ref.map_or(ai.pref_vel, |b| b.vel);
                let bypass_members = bypass_ref.map(|b| b.members.as_slice());
                let suppress_retreat_halos = bypass_ref.is_some_and(|b| b.suppress_retreat_halos);

                let mut steer = Vec3::ZERO;
                let mut has_hard_overlap = false;
                let cur_v = if is_stopping {
                    braking_step_vel(ai, vel_work[i], dt)
                } else {
                    vel_work[i]
                };
                let horizon = ai.agent.avoidance_horizon;
                let weight = ai.agent.avoidance_weight;

                // 4a. Reciprocal peer avoidance (predictive CPA + right-hand tie-breaking).
                let process_peer =
                    |j: usize,
                     use_cur_v: Vec3,
                     suppress_stationary: bool,
                     steer: &mut Vec3,
                     has_hard_overlap: &mut bool| {
                        if i == j {
                            return;
                        }
                        let aj = &agents[j];
                        if (ai.pos.y - aj.pos.y).abs() > 1.5 {
                            return;
                        }
                        let rel_p = Vec3::new(aj.pos.x - ai.pos.x, 0.0, aj.pos.z - ai.pos.z);
                        let d2 = rel_p.x * rel_p.x + rel_p.z * rel_p.z;
                        if d2 > neighbor_dist_sq {
                            return;
                        }
                        let dist = d2.sqrt();
                        let min_sep = ai.agent.radius + aj.agent.radius;

                        let is_bypass_member =
                            bypass_members.is_some_and(|m| m.binary_search(&j).is_ok());

                        // Direct overlap push-out (suppress the non-overlapping `+0.05 m` soft halo
                        // symmetrically for stationary peers only on undeflected validated retreat
                        // legs; preserve full push-out on every genuine overlap `dist < min_sep`,
                        // on primary lateral lanes, and whenever a moving peer deflects `steer`).
                        if dist < min_sep + 0.05 {
                            if dist < min_sep {
                                *has_hard_overlap = true;
                            }
                            if dist < min_sep || !suppress_stationary {
                                let away = if dist > 1e-5 {
                                    Vec3::new(-rel_p.x / dist, 0.0, -rel_p.z / dist)
                                } else if ai.entity < aj.entity {
                                    Vec3::X
                                } else {
                                    Vec3::NEG_X
                                };
                                let pen = (min_sep + 0.05) - dist;
                                *steer += away * (pen / dmath::max(dt, 0.05) * weight * 1.5);
                            }
                        }

                        // When routing around a connected stationary-peer barrier (or executing an
                        // undeflected braking-capped retreat leg validated against all stationary
                        // peers), skip conflicting per-peer predictive CPA pushes from those
                        // stationary peers; moving peers and moving-deflected non-members stay active.
                        if is_bypass_member || suppress_stationary {
                            return;
                        }

                        // Predictive time-to-closest-approach avoidance.
                        let peer_v = if aj.agent.status == NavAgentStatus::Stopping {
                            braking_step_vel(aj, vel_work[j], dt)
                        } else {
                            vel_work[j]
                        };
                        let rel_v = Vec3::new(use_cur_v.x - peer_v.x, 0.0, use_cur_v.z - peer_v.z);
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
                                        let factor = if use_cur_v.x * peer_v.x
                                            + use_cur_v.z * peer_v.z
                                            <= 0.0
                                        {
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
                                let fut = Vec3::new(
                                    rel_p.x - rel_v.x * tau,
                                    0.0,
                                    rel_p.z - rel_v.z * tau,
                                );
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
                                        try_normalize_xz(sep_n + right_dir * 0.35)
                                            .unwrap_or(right_dir)
                                    } else {
                                        right_dir
                                    };
                                    let urgency = (safe_sep - fut_d) / (tau + 0.25);
                                    let share = if matches!(
                                        aj.agent.status,
                                        NavAgentStatus::Moving | NavAgentStatus::Blocked
                                    ) || (aj.agent.status
                                        == NavAgentStatus::Stopping
                                        && aj.agent.max_speed > 0.0
                                        && aj.agent.avoidance_weight > 0.0
                                        && peer_v != Vec3::ZERO
                                        && stopping_brake_cap(aj, dt).1 > 0.0
                                        && dmath::max(
                                            aj.steered_vel.x.abs(),
                                            aj.steered_vel.z.abs(),
                                        ) > 1e-12)
                                    {
                                        0.65
                                    } else {
                                        1.0
                                    };
                                    *steer += avoid_dir * (urgency * weight * share);
                                }
                            }
                        }
                    };

                let (obs_cur_v, suppress_obs_halos) = if suppress_retreat_halos {
                    let is_peer_hard_overlap = |j: usize| -> bool {
                        if i == j {
                            return false;
                        }
                        let aj = &agents[j];
                        if (ai.pos.y - aj.pos.y).abs() > 1.5 {
                            return false;
                        }
                        let rel_p = Vec3::new(aj.pos.x - ai.pos.x, 0.0, aj.pos.z - ai.pos.z);
                        let d2 = rel_p.x * rel_p.x + rel_p.z * rel_p.z;
                        if d2 > neighbor_dist_sq {
                            return false;
                        }
                        d2.sqrt() < ai.agent.radius + aj.agent.radius
                    };

                    // 1. Moving peers first (using tick-start stationarity via
                    //    `is_stationary_barrier_peer`, matching #347's classification contract) so
                    //    any moving-peer deflection immediately unsuppresses stationary-peer and
                    //    obstacle soft halos/CPA/lookahead.
                    for (j, aj) in agents.iter().enumerate() {
                        if !is_stationary_barrier_peer(aj) {
                            process_peer(j, cur_v, false, &mut steer, &mut has_hard_overlap);
                        }
                    }
                    let eff_cur_v_moving = if steer != Vec3::ZERO {
                        clamp_xz_length(base_vel + steer, ai.agent.max_speed)
                    } else {
                        cur_v
                    };

                    // 2. Hard-overlapping stationary peers and hard-overlapping obstacles before
                    //    non-overlapping stationary peers so lifting `max_leg_speed` to `max_speed`
                    //    is 100% peer-order invariant and always re-enables downstream stationary
                    //    and obstacle soft halos/CPA/lookahead.
                    for (j, aj) in agents.iter().enumerate() {
                        if is_stationary_barrier_peer(aj) && is_peer_hard_overlap(j) {
                            process_peer(
                                j,
                                eff_cur_v_moving,
                                false,
                                &mut steer,
                                &mut has_hard_overlap,
                            );
                        }
                    }
                    let mut obs_hard_steer = Vec3::ZERO;
                    agent_cands.visit(ai.pos, None, ai.agent.radius, |obs| {
                        if obs.push_out_xz(ai.pos, ai.agent.radius).is_some() {
                            has_hard_overlap = true;
                            if let Some((n, pen)) = obs.push_out_xz(ai.pos, ai.agent.radius + 0.08)
                            {
                                obs_hard_steer += n * (pen / dmath::max(dt, 0.05) * weight * 2.0);
                            }
                        }
                        Ok(None)
                    })?;

                    let unsuppress = steer != Vec3::ZERO || has_hard_overlap;
                    let eff_cur_v = if unsuppress {
                        clamp_xz_length(base_vel + steer + obs_hard_steer, ai.agent.max_speed)
                    } else {
                        cur_v
                    };
                    for (j, aj) in agents.iter().enumerate() {
                        if is_stationary_barrier_peer(aj) && !is_peer_hard_overlap(j) {
                            process_peer(
                                j,
                                eff_cur_v,
                                !unsuppress,
                                &mut steer,
                                &mut has_hard_overlap,
                            );
                        }
                    }
                    let obs_cur_v = if unsuppress {
                        clamp_xz_length(base_vel + steer + obs_hard_steer, ai.agent.max_speed)
                    } else {
                        cur_v
                    };
                    (obs_cur_v, !unsuppress)
                } else {
                    for j in 0..n_agents {
                        process_peer(j, cur_v, false, &mut steer, &mut has_hard_overlap);
                    }
                    (cur_v, false)
                };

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
                    (lookahead, ai.pos + obs_cur_v * lookahead)
                };
                let track_hard_obs =
                    suppress_obs_halos || bypass_ref.is_some_and(|b| b.max_leg_speed.is_some());
                let steer_pre_obs = steer;
                let mut any_soft_hard = false;
                soft_obs_terms.clear();
                lookahead_obs_terms.clear();
                agent_cands.visit(ai.pos, Some(pred_pos), ai.agent.radius, |obs| {
                    let broad_r = obs.bound_radius_xz + ai.agent.radius + 1.5;
                    if dist_sq_xz(ai.pos, obs.center) > broad_r * broad_r
                        && dist_sq_xz(pred_pos, obs.center) > broad_r * broad_r
                    {
                        return Ok(None);
                    }
                    if let Some((n, pen)) = obs.push_out_xz(ai.pos, ai.agent.radius + 0.08) {
                        let hard_hit = if track_hard_obs {
                            obs.push_out_xz(ai.pos, ai.agent.radius).is_some()
                        } else {
                            false
                        };
                        if hard_hit {
                            has_hard_overlap = true;
                        }
                        if hard_hit || !suppress_obs_halos {
                            steer += n * (pen / dmath::max(dt, 0.05) * weight * 2.0);
                            if !is_stopping && !suppress_obs_halos {
                                if hard_hit
                                    || (!track_hard_obs
                                        && obs.push_out_xz(ai.pos, ai.agent.radius).is_some())
                                {
                                    any_soft_hard = true;
                                }
                                soft_obs_terms.push([
                                    canon_zero_f64(n.x as f64),
                                    canon_zero_f64(n.z as f64),
                                    canon_zero_f64(pen as f64),
                                ]);
                            }
                        }
                    } else if !suppress_obs_halos
                        && let Some((n, pen)) = obs.push_out_xz(pred_pos, ai.agent.radius + 0.12)
                    {
                        // Tangential deflection around obstacle in the direction of preferred
                        // (or current braking / barrier-bypass) motion.
                        let dir_ref = if is_stopping {
                            cur_v
                        } else if suppress_retreat_halos {
                            obs_cur_v
                        } else {
                            base_vel
                        };
                        let t1 = Vec3::new(-n.z, 0.0, n.x);
                        let t_dir = if t1.x * dir_ref.x + t1.z * dir_ref.z >= 0.0 {
                            t1
                        } else {
                            -t1
                        };
                        let deflect = try_normalize_xz(n + t_dir * 0.85).unwrap_or(n);
                        let delta =
                            deflect * ((pen / dmath::max(obs_lookahead, 0.1)) * weight * 1.5);
                        steer += delta;
                        if !is_stopping {
                            lookahead_obs_terms.push([
                                canon_zero_f64(delta.x as f64),
                                canon_zero_f64(delta.z as f64),
                            ]);
                        }
                    }
                    Ok(None)
                })?;
                if soft_obs_terms.len() >= 2 && !any_soft_hard {
                    // When strictly clear of all solids yet simultaneously inside >= 2 `+0.08 m`
                    // soft halos (whether opposing walls with `n_a · n_b < 0` or a wide V-wedge
                    // with `n_a · n_b > 0` adding constructively along the bisector), cap the
                    // 1-tick explicit-Euler spring Jacobian spectral radius
                    // `lambda_max(dt * g * sum n_k n_k^T) <= 0.85` so slow walkers and V-wedges
                    // converge cleanly instead of oscillating at 15 Hz.
                    let gain = (1.0_f64 / dmath::max(dt, 0.05) as f64) * (weight as f64) * 2.0;
                    let dt_g = (dt as f64) * gain;
                    soft_obs_terms.sort_by(|a, b| {
                        (a[0].to_bits(), a[1].to_bits(), a[2].to_bits()).cmp(&(
                            b[0].to_bits(),
                            b[1].to_bits(),
                            b[2].to_bits(),
                        ))
                    });
                    let mut mxx = 0.0_f64;
                    let mut mzz = 0.0_f64;
                    let mut mxz = 0.0_f64;
                    let mut sx = 0.0_f64;
                    let mut sz = 0.0_f64;
                    for &[nx, nz, pen] in &soft_obs_terms {
                        mxx += dt_g * nx * nx;
                        mzz += dt_g * nz * nz;
                        mxz += dt_g * nx * nz;
                        let mag = pen * gain;
                        sx += nx * mag;
                        sz += nz * mag;
                    }
                    let diff = mxx - mzz;
                    let lmax = 0.5 * (mxx + mzz + (diff * diff + 4.0 * mxz * mxz).sqrt());
                    if lmax > 0.85 {
                        let scale = 0.85 / lmax;
                        let mut lx = 0.0_f64;
                        let mut lz = 0.0_f64;
                        if !lookahead_obs_terms.is_empty() {
                            lookahead_obs_terms.sort_by(|a, b| {
                                (a[0].to_bits(), a[1].to_bits())
                                    .cmp(&(b[0].to_bits(), b[1].to_bits()))
                            });
                            for &[dx_l, dz_l] in &lookahead_obs_terms {
                                lx += dx_l;
                                lz += dz_l;
                            }
                        }
                        let obs_total = Vec3::new(
                            canon_zero_f32((lx + sx * scale) as f32),
                            0.0,
                            canon_zero_f32((lz + sz * scale) as f32),
                        );
                        steer = steer_pre_obs + obs_total;
                    }
                }

                if is_stopping {
                    // Project braking avoidance onto the rear half-disk in `f64` (`w · u <= 0`,
                    // `||w|| <= brake_speed_cap`) so Step 5 preserves `||Δv.xz|| <= max_accel * dt`
                    // (when `||v.xz|| <= max_speed`) and strictly decreases speed by at least
                    // `(sqrt(2)/2) * max_accel * dt` per tick, guaranteeing finite monotonic
                    // termination to `Idle` even under huge obstacle pushes or wall pinning.
                    next_vel[i] = project_stopping_steer(ai.steered_vel, steer, brake_speed_cap);
                } else {
                    let speed_cap = if has_hard_overlap {
                        ai.agent.max_speed
                    } else {
                        bypass_ref
                            .and_then(|b| b.max_leg_speed)
                            .map_or(ai.agent.max_speed, |cap| {
                                dmath::min(ai.agent.max_speed, cap)
                            })
                    };
                    let back_cap = if !has_hard_overlap {
                        bypass_ref.and_then(|b| b.retreat_back_cap)
                    } else {
                        None
                    };
                    let mut raw_vel = base_vel + steer;
                    if let Some((fwd, max_back)) = back_cap {
                        let back = -(f64::from(raw_vel.x) * f64::from(fwd.x)
                            + f64::from(raw_vel.z) * f64::from(fwd.z));
                        let cap_b = f64::from(max_back);
                        if back > cap_b {
                            let f2 = f64::from(fwd.x) * f64::from(fwd.x)
                                + f64::from(fwd.z) * f64::from(fwd.z);
                            if f2 > 0.0 {
                                let excess = (back - cap_b) / f2;
                                raw_vel = Vec3::new(
                                    canon_zero_f32(
                                        (f64::from(raw_vel.x) + f64::from(fwd.x) * excess) as f32,
                                    ),
                                    0.0,
                                    canon_zero_f32(
                                        (f64::from(raw_vel.z) + f64::from(fwd.z) * excess) as f32,
                                    ),
                                );
                            }
                        }
                    }
                    let mut v_out = clamp_xz_length(raw_vel, speed_cap);
                    if pass + 1 == avoidance_passes
                        && !agent_cands.is_empty()
                        && v_out != Vec3::ZERO
                    {
                        v_out = clamp_vel_by_obstacle_pinch(
                            ai.pos,
                            v_out,
                            dt,
                            ai.agent.radius,
                            agent_cands,
                            speed_cap,
                            back_cap,
                        );
                    }
                    next_vel[i] = v_out;
                }
            }
            vel_work.copy_from_slice(&next_vel);
        }
    }

    // 5. Acceleration-clamped velocity update and optional surface-clamped transform integration.
    let mut surface_legs: Vec<SurfaceLeg> = Vec::new();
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
            let agent_cands = candidates.for_agent(aw.agent.obstacle_layer, aw.agent.obstacle_mask);
            let trace_obs = !agent_cands.is_empty();
            surface_legs.clear();
            let (moved_pos, moved_np, revert_clear) = if cfg.snap_to_surface && !mesh.is_empty() {
                if let Some(start_np) =
                    nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?
                {
                    let rev = Some((start_np.pos, Some(start_np)));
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
                            if trace_obs && clamped != start_np.pos {
                                surface_legs.push(SurfaceLeg {
                                    poly: Some(start_np.poly),
                                    a: start_np.pos,
                                    b: clamped,
                                    is_riser: false,
                                });
                            }
                            (np.pos, Some(np), rev)
                        } else {
                            let np = if trace_obs {
                                move_along_surface_traced(
                                    &mesh,
                                    start_np,
                                    proposed,
                                    aw.agent.mask,
                                    &mut surface_legs,
                                )?
                            } else {
                                move_along_surface(&mesh, start_np, proposed, aw.agent.mask)?
                            };
                            (np.pos, Some(np), rev)
                        }
                    } else {
                        let np = if trace_obs {
                            move_along_surface_traced(
                                &mesh,
                                start_np,
                                proposed,
                                aw.agent.mask,
                                &mut surface_legs,
                            )?
                        } else {
                            move_along_surface(&mesh, start_np, proposed, aw.agent.mask)?
                        };
                        (np.pos, Some(np), rev)
                    }
                } else {
                    if trace_obs && proposed != aw.pos {
                        surface_legs.push(SurfaceLeg {
                            poly: None,
                            a: aw.pos,
                            b: proposed,
                            is_riser: false,
                        });
                    }
                    (proposed, None, Some((clamp_nav_pos(aw.pos), None)))
                }
            } else {
                if trace_obs && proposed != aw.pos {
                    surface_legs.push(SurfaceLeg {
                        poly: None,
                        a: aw.pos,
                        b: proposed,
                        is_riser: false,
                    });
                }
                (proposed, None, Some((clamp_nav_pos(aw.pos), None)))
            };

            let (moved_pos, moved_np, step_halted) = if trace_obs {
                clamp_surface_legs_by_obstacles_with_pinch(
                    &mesh,
                    &surface_legs,
                    moved_pos,
                    moved_np,
                    aw.agent.radius,
                    agent_cands,
                    cfg.snap_to_surface,
                )
            } else {
                (moved_pos, moved_np, false)
            };

            // Enforce dynamic-obstacle clearance strictly along the connected surface
            // (never raw `nearest_point` across chasms or static walls).
            let (final_pos, final_np, reverted) = push_out_obstacles_on_surface_with_revert(
                &mesh,
                moved_np,
                moved_pos,
                aw.agent.radius,
                aw.agent.mask,
                agent_cands,
                cfg.snap_to_surface,
                revert_clear,
            )?;
            aw.pos = final_pos;
            aw.nav_point = final_np;
            if (reverted || step_halted) && aw.agent.status != NavAgentStatus::Stopping {
                aw.agent.velocity = Vec3::ZERO;
                aw.steered_vel = Vec3::ZERO;
            }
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
                let agent_cands =
                    candidates.for_agent(aw.agent.obstacle_layer, aw.agent.obstacle_mask);
                let trace_obs = !agent_cands.is_empty();
                let target_p = clamp_nav_pos(aw.pos + corr[i]);
                surface_legs.clear();
                let (next_p, next_np, revert_clear) = if cfg.snap_to_surface && !mesh.is_empty() {
                    let start_np = match aw.nav_point {
                        Some(np) => Some(np),
                        None => nearest_point(&mesh, aw.pos, cfg.max_vertical_snap, aw.agent.mask)?,
                    };
                    if let Some(np) = start_np {
                        let moved_np = if trace_obs {
                            move_along_surface_traced(
                                &mesh,
                                np,
                                target_p,
                                aw.agent.mask,
                                &mut surface_legs,
                            )?
                        } else {
                            move_along_surface(&mesh, np, target_p, aw.agent.mask)?
                        };
                        (moved_np.pos, Some(moved_np), Some((np.pos, Some(np))))
                    } else {
                        if trace_obs && target_p != aw.pos {
                            surface_legs.push(SurfaceLeg {
                                poly: None,
                                a: aw.pos,
                                b: target_p,
                                is_riser: false,
                            });
                        }
                        (target_p, None, Some((clamp_nav_pos(aw.pos), None)))
                    }
                } else {
                    if trace_obs && target_p != aw.pos {
                        surface_legs.push(SurfaceLeg {
                            poly: None,
                            a: aw.pos,
                            b: target_p,
                            is_riser: false,
                        });
                    }
                    (target_p, None, Some((clamp_nav_pos(aw.pos), None)))
                };
                let (next_p, next_np, step_halted) = if trace_obs {
                    clamp_surface_legs_by_obstacles_with_pinch(
                        &mesh,
                        &surface_legs,
                        next_p,
                        next_np,
                        aw.agent.radius,
                        agent_cands,
                        cfg.snap_to_surface,
                    )
                } else {
                    (next_p, next_np, false)
                };
                let (final_p, final_np, reverted) = push_out_obstacles_on_surface_with_revert(
                    &mesh,
                    next_np,
                    next_p,
                    aw.agent.radius,
                    aw.agent.mask,
                    agent_cands,
                    cfg.snap_to_surface,
                    revert_clear,
                )?;
                aw.pos = final_p;
                aw.nav_point = final_np;
                if (reverted || step_halted)
                    && aw.agent.status != NavAgentStatus::Stopping
                    && f64::from(aw.agent.velocity.x) * f64::from(corr[i].x)
                        + f64::from(aw.agent.velocity.z) * f64::from(corr[i].z)
                        > 0.0
                {
                    aw.agent.velocity = Vec3::ZERO;
                    aw.steered_vel = Vec3::ZERO;
                }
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
                    && dist_sq_xz(aw.pos, last_wp) >= dist_sq_xz(aw.old_pos, last_wp) - 1e-4
                    && {
                        let (agent_obs, _) = filter_agent_obstacles(
                            &obstacles,
                            &obs_footprints,
                            obs_all_default,
                            union_obs_layer,
                            union_obs_mask,
                            aw.agent.obstacle_layer,
                            aw.agent.obstacle_mask,
                            &mut agent_obs_buf,
                            None,
                        );
                        occluded_by_same_obstacle(agent_obs, last_wp, aw.pos, aw.agent.radius)
                    };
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

    // Measure true post-step horizontal overlap across all peer pairs and matching active obstacles.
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
        let agent_cands = candidates.for_agent(
            agents[i].agent.obstacle_layer,
            agents[i].agent.obstacle_mask,
        );
        agent_cands.visit(agents[i].pos, None, agents[i].agent.radius, |obs| {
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

    ctx.observe::<NavUnreachableTrace>(|trace| trace.commit_staged())?;

    Ok(())
}

/// Returns the canonical slice of active obstacle footprints matching `(agent_layer, agent_mask)`,
/// along with `is_identity == true` when the returned slice borrows `obs_footprints` directly
/// without copying (so `orig_indices` is unused and `oi -> oi`). When `is_identity == false` and
/// `orig_indices` is `Some`, populates `orig_indices` with the matching indices into `obstacles`.
#[allow(clippy::too_many_arguments)]
fn filter_agent_obstacles<'a>(
    obstacles: &[(Entity, ObstacleFootprint, u32, u32)],
    obs_footprints: &'a [ObstacleFootprint],
    obs_all_default: bool,
    union_obs_layer: u32,
    union_obs_mask: u32,
    agent_layer: u32,
    agent_mask: u32,
    buf: &'a mut Vec<ObstacleFootprint>,
    orig_indices: Option<&mut Vec<usize>>,
) -> (&'a [ObstacleFootprint], bool) {
    if obs_footprints.is_empty()
        || agent_layer == 0
        || agent_mask == 0
        || (agent_layer & union_obs_mask) == 0
        || (union_obs_layer & agent_mask) == 0
    {
        if let Some(idx_buf) = orig_indices {
            idx_buf.clear();
        }
        return (&[], false);
    }
    if obs_all_default && (agent_mask & 1) != 0 {
        return (obs_footprints, true);
    }
    buf.clear();
    if let Some(idx_buf) = orig_indices {
        idx_buf.clear();
        for (k, &(_, fp, ol, om)) in obstacles.iter().enumerate() {
            if obstacle_filter_matches(agent_layer, agent_mask, ol, om) {
                buf.push(fp);
                idx_buf.push(k);
            }
        }
    } else {
        for &(_, fp, ol, om) in obstacles {
            if obstacle_filter_matches(agent_layer, agent_mask, ol, om) {
                buf.push(fp);
            }
        }
    }
    (buf.as_slice(), false)
}

/// Computes a canonical FNV-1a hash of all active path-blocking obstacles matching
/// `(agent_layer, agent_mask)` so any relevant obstacle spawn, despawn, filter change, toggle, or
/// movement triggers deterministic replanning without perturbing unaffected agents.
fn hash_blocking_obstacles_for_agent(
    obstacles: &[(Entity, ObstacleFootprint, u32, u32)],
    agent_layer: u32,
    agent_mask: u32,
) -> u64 {
    let mut h = Fnv1a64::new();
    let mut count = 0u64;
    if agent_layer != 0 && agent_mask != 0 {
        for &(ent, obs, obs_layer, obs_mask) in obstacles {
            if !obs.blocks_path
                || !obstacle_filter_matches(agent_layer, agent_mask, obs_layer, obs_mask)
            {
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

    #[test]
    fn issue_320_push_out_unit_invariants() {
        use super::{
            MAX_NAV_COORD, NavMesh, NavPoint, ObstacleFootprint, push_out_target_clear,
            step_f32_toward, try_connected_surface_point,
        };
        use crate::mesh::PolyInput;
        use crate::types::ObstacleShape;
        use scrim_math::glam::Quat;

        // 1. `step_f32_toward` canonicalizes `-0.0` to `+0.0`, handles subnormal crossings, and
        //    clamps to `±MAX_NAV_COORD`.
        let pos_sub = f32::from_bits(1);
        let neg_sub = -pos_sub;
        assert_eq!(step_f32_toward(neg_sub, 1.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(step_f32_toward(pos_sub, -1.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(step_f32_toward(-0.0_f32, 0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(step_f32_toward(-0.0_f32, 1.0).to_bits(), pos_sub.to_bits());
        assert_eq!(step_f32_toward(0.0_f32, -1.0).to_bits(), neg_sub.to_bits());
        assert_eq!(step_f32_toward(MAX_NAV_COORD, 1.0), MAX_NAV_COORD);
        assert_eq!(step_f32_toward(-MAX_NAV_COORD, -1.0), -MAX_NAV_COORD);

        // 2. `push_out_target_clear` handles origin crossing (`agent` at `0.0`, `obs` at `-2.3`),
        //    mixed-magnitude coordinates `(1.0, 99_990.0)`, and `MAX_NAV_COORD` clamping.
        let orig_obs = ObstacleFootprint::from_pose(
            Vec3::new(-2.3_f32, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.0, 2.0),
            true,
        );
        let (n0, p0) = orig_obs
            .push_out_xz(Vec3::ZERO, 0.30)
            .expect("sub-ULP inside");
        let cleared0 = push_out_target_clear(&orig_obs, Vec3::ZERO, 0.30, n0, p0);
        assert!(orig_obs.push_out_xz(cleared0, 0.30).is_none());
        assert!(cleared0.x > 0.0 && cleared0.x < 1e-6);

        let mixed_center = Vec3::new(1.0, 0.0, 99_990.0);
        let mixed_obs = ObstacleFootprint::from_pose(
            mixed_center,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.0, 2.0),
            true,
        );
        let mixed_start = Vec3::new(1.0 + 1.5, 0.0, 99_990.0 + 1.5);
        let (nm, pm) = mixed_obs
            .push_out_xz(mixed_start, 0.30)
            .expect("inside mixed-magnitude cylinder");
        let cleared_m = push_out_target_clear(&mixed_obs, mixed_start, 0.30, nm, pm);
        assert!(mixed_obs.push_out_xz(cleared_m, 0.30).is_none());
        assert!(
            (cleared_m - (mixed_start + nm * pm)).length() <= 0.02,
            "mixed-magnitude clear overshot unexpectedly: {cleared_m:?}"
        );

        // Shallow sub-ULP mixed-magnitude push (`dx_abs << dz_abs`): `x ≈ 3.29999` (`ULP = 2.38e-7`)
        // vs `z = 99_990.008` (`ULP = 7.8125e-3`); stepping the smaller-ULP X axis first must clear
        // without jumping `z` by a coarse `7.8e-3 m` ULP.
        let shallow_z = 99_990.0_f32.next_up();
        let shallow_dz = (shallow_z as f64) - 99_990.0_f64;
        let shallow_x_rim =
            (1.0_f64 + (2.30_f64 * 2.30_f64 - shallow_dz * shallow_dz).sqrt()) as f32;
        let shallow_start = Vec3::new(shallow_x_rim.next_down(), 0.0, shallow_z);
        let (ns, ps) = mixed_obs
            .push_out_xz(shallow_start, 0.30)
            .expect("sub-ULP inside mixed-magnitude cylinder rim");
        let cleared_s = push_out_target_clear(&mixed_obs, shallow_start, 0.30, ns, ps);
        assert!(mixed_obs.push_out_xz(cleared_s, 0.30).is_none());
        assert_eq!(
            cleared_s.z, shallow_z,
            "shallow mixed-magnitude push should clear via fine X ULP without jumping coarse Z"
        );

        let edge_obs = ObstacleFootprint::from_pose(
            Vec3::new(MAX_NAV_COORD, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.0, 2.0),
            true,
        );
        let pinned = push_out_target_clear(
            &edge_obs,
            Vec3::new(MAX_NAV_COORD, 0.0, 0.0),
            0.30,
            Vec3::X,
            2.3,
        );
        assert_eq!(pinned.x, MAX_NAV_COORD);

        // 3. `try_connected_surface_point` traverses a 256-wedge high-valence vertex fan
        //    (exceeding the 16-poly stack fast path via `O(K log K)` `BTreeSet` overflow) when
        //    connected around a slit wall, rejects points in the unmeshed gap, and stops cleanly
        //    when a masked middle wedge severs the chain.
        let wedges = 257usize; // 256 triangles (0..255)
        let mut verts = Vec::with_capacity(wedges + 2);
        verts.push(Vec3::ZERO); // vertex 0: shared center
        for i in 0..wedges {
            let ang = (i as f32) * (core::f32::consts::TAU * 0.95 / ((wedges - 1) as f32));
            let (s, c) = dmath::sin_cos(ang);
            // CCW viewed from +Y: `(cos, 0, -sin)` sweeps counter-clockwise in XZ.
            verts.push(Vec3::new(c * 4.0, 0.0, -s * 4.0));
        }
        let mut poly_inputs = Vec::with_capacity(wedges - 1);
        for i in 0..(wedges - 1) {
            poly_inputs.push(PolyInput::new(vec![0, (i + 1) as u32, (i + 2) as u32]));
        }
        let fan_mesh = NavMesh::from_polys(verts.clone(), &poly_inputs).unwrap();
        let start_np = NavPoint {
            pos: Vec3::ZERO,
            poly: 0,
            dist_sq: 0.0,
        };
        let mid_last = (verts[wedges - 1] + verts[wedges]) * 0.25;
        let reached = try_connected_surface_point(&fan_mesh, start_np, mid_last, 1)
            .expect("255-hop high-valence fan must succeed via BTreeSet overflow");
        assert_eq!(reached.poly, (wedges - 2) as u32);
        let gap_ang = core::f32::consts::TAU * 0.975;
        let (gs, gc) = dmath::sin_cos(gap_ang);
        let in_gap = Vec3::new(gc * 1.0, 0.0, -gs * 1.0);
        assert!(
            try_connected_surface_point(&fan_mesh, start_np, in_gap, 1).is_none(),
            "point in unmeshed fan gap must be rejected"
        );

        // Masking out middle wedge 128 must sever the single-sided fan and reject `mid_last`.
        let mut masked_inputs = poly_inputs;
        masked_inputs[128] = masked_inputs[128].clone().with_area(0x2, 1.0);
        let masked_fan = NavMesh::from_polys(verts, &masked_inputs).unwrap();
        assert!(
            try_connected_surface_point(&masked_fan, start_np, mid_last, 0x1).is_none(),
            "masked middle wedge must sever high-valence fan traversal"
        );

        // 4. `try_wall_tangent_escape` derives obstacle radius from `half_extents` rather than
        //    trusting a stale `bound_radius_xz = 0.0`. With `r = 50.0` at `(0, 0, 49.5)` and
        //    `radius = 0.0`, exit distance from `x = 0.1` is `sqrt(50² - 49.5²) - 0.1 ≈ 6.953 m`
        //    while `p_eff ≈ 0.4999 m`; trusting `bound_radius_xz = 0.0` would cap `raw_cap` at
        //    `p_eff * 8.0 + 1.0 ≈ 4.999 m < 6.953 m` and fail with `None`.
        let wide_wall = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, 0.0),
                Vec3::new(-10.0, 0.0, 60.0),
                Vec3::new(20.0, 0.0, 60.0),
                Vec3::new(20.0, 0.0, 0.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut stale_obs = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, 49.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(50.0, 1.0, 50.0),
            true,
        );
        stale_obs.bound_radius_xz = 0.0;
        let stale_start = Vec3::new(0.1, 0.0, 0.0);
        let (_, stale_pen) = stale_obs.push_out_xz(stale_start, 0.0).unwrap();
        assert!(
            (stale_pen as f64) * 8.0 + 1.0 < (50.0_f64 * 50.0 - 49.5 * 49.5).sqrt() - 0.1,
            "precondition: stale bound_radius_xz = 0.0 cap must fall short of true exit"
        );
        let escaped = super::try_wall_tangent_escape(
            &wide_wall,
            NavPoint {
                pos: stale_start,
                poly: 0,
                dist_sq: 0.0,
            },
            1,
            &stale_obs,
            0.0,
        )
        .expect("wall-tangent escape must derive radius from half_extents, ignoring stale bound_radius_xz");
        assert!(stale_obs.push_out_xz(escaped.pos, 0.0).is_none());
        assert!(escaped.pos.x >= 7.05 && escaped.pos.x <= 7.10);

        // Non-vacuous deferred `slope_y_step` check (`stuck_on_surface == false`):
        // At `y_hi = 60_000.0` (strictly inside `[32_768, 65_536)` where `ULP = 1/256 =
        // 0.00390625` on both sides and `0.5 * ULP = 0.001953125`), exact exit along `z = 0.0`
        // is `x_exit ≈ 0.21424339`. With `x_1 = 0.2160` (`0.001757 m < 0.5 * ULP` past `x_exit`),
        // `y_corner = y_hi + 1/256` exact, and `dy/dx = 1.2`, `y_true(x_exit)` rounds down so
        // 3D triangle projection shifts iteration 0 backward inside `hi_obs` while still making
        // forward progress relative to `hi_start` (`stuck_on_surface == false`), letting
        // `pen_step` (with `slope_y_step == 0.0`) clear strictly before corner `x_1 = 0.2160`
        // (whereas unconditional `0.5 * ULP` would jump past `0.2160`).
        let y_hi = 60_000.0_f32;
        let y_corner = y_hi + 1.0 / 256.0;
        assert_ne!(y_corner, y_hi);
        let y_left = y_corner - 1.2 * (0.2160 - (-2.0));
        let high_quad = NavMesh::from_polys(
            vec![
                Vec3::new(-2.0, y_left, 0.0),
                Vec3::new(-2.0, y_left, 4.0),
                Vec3::new(0.2160, y_corner, 4.0),
                Vec3::new(0.2160, y_corner, 0.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let hi_obs = ObstacleFootprint::from_pose(
            Vec3::new(0.0, y_hi, 2.29),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 16.0, 2.0),
            true,
        );
        let x_exit_est = 0.214_243_4_f32;
        let iter0_y = high_quad.poly_surface_y(0, x_exit_est, 0.0);
        let (iter0_proj, _) =
            high_quad.closest_point_on_poly(0, Vec3::new(x_exit_est, iter0_y, 0.0));
        let (hi_start_pos, _) = high_quad.closest_point_on_poly(
            0,
            Vec3::new(0.210, high_quad.poly_surface_y(0, 0.210, 0.0), 0.0),
        );
        let hi_start = NavPoint {
            pos: hi_start_pos,
            poly: 0,
            dist_sq: 0.0,
        };
        assert!(hi_obs.push_out_xz(hi_start.pos, 0.30).is_some());
        assert!(
            hi_obs.push_out_xz(iter0_proj, 0.30).is_some() && iter0_proj.x > hi_start.pos.x,
            "precondition: iter 0 projection {iter0_proj:?} must advance past hi_start while rounding back inside hi_obs"
        );
        let hi_escaped = super::try_wall_tangent_escape(&high_quad, hi_start, 1, &hi_obs, 0.30)
            .expect("deferred slope_y_step must clear before tight corner at x=0.2160");
        assert!(hi_obs.push_out_xz(hi_escaped.pos, 0.30).is_none());
        assert!(
            hi_escaped.pos.x < 0.2158,
            "deferred slope_y_step must land strictly before corner v_end=0.2160, got {:?}",
            hi_escaped.pos
        );

        // Companion `stuck_on_surface == true` escalation check on an elevated 45° ramp
        // (`y = 1000.0 + x`): `closest_point_on_poly` fails to advance forward on a 1-ULP step,
        // forcing `stuck_on_surface == true` slope escalation to clear.
        let y_r = 1000.0_f32;
        let ramp_wall = NavMesh::from_polys(
            vec![
                Vec3::new(-4.0, y_r - 4.0, 0.0),
                Vec3::new(-4.0, y_r - 4.0, 4.0),
                Vec3::new(0.2160, y_r + 0.2160, 4.0),
                Vec3::new(0.2160, y_r + 0.2160, 0.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let ramp_obs = ObstacleFootprint::from_pose(
            Vec3::new(0.0, y_r, 2.29),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 16.0, 2.0),
            true,
        );
        let (r_start_pos, _) = ramp_wall.closest_point_on_poly(
            0,
            Vec3::new(
                x_exit_est,
                ramp_wall.poly_surface_y(0, x_exit_est, 0.0),
                0.0,
            ),
        );
        let (r_1ulp_proj, _) = ramp_wall.closest_point_on_poly(
            0,
            Vec3::new(
                r_start_pos.x.next_up(),
                ramp_wall.poly_surface_y(0, r_start_pos.x.next_up(), 0.0),
                0.0,
            ),
        );
        assert!(
            ramp_obs.push_out_xz(r_start_pos, 0.30).is_some(),
            "precondition: r_start_pos must initially overlap ramp_obs"
        );
        assert!(
            r_1ulp_proj.x <= r_start_pos.x,
            "precondition: 1-ULP step on elevated 45° ramp must fail to advance forward ({r_1ulp_proj:?} vs {r_start_pos:?})"
        );
        let r_escaped = super::try_wall_tangent_escape(
            &ramp_wall,
            NavPoint {
                pos: r_start_pos,
                poly: 0,
                dist_sq: 0.0,
            },
            1,
            &ramp_obs,
            0.30,
        )
        .expect("stuck_on_surface escalation must clear elevated 45° ramp wall");
        assert!(ramp_obs.push_out_xz(r_escaped.pos, 0.30).is_none());
        assert!(r_escaped.pos.x <= 0.2160);

        // 5. Non-vacuous finite blocking-edge vertex probe (`v_end`):
        //    Cylinder `r = 2.0` at `(-2.0, 0.0, 1.0)` with `radius = 0.30` and `corner_start` at
        //    `(-1.9, 0.0, 0.0)` exits `z = 0.0` at `exact_corner_x ≈ +0.0712315` (`ULP = 7.45e-9`),
        //    while `seg_s ≈ 11.36 m` makes `round_interval_outward_f32`'s 1-ULP widening of `t1`
        //    (`~1.7e-7 m`, ~22 ULPs of `0.0712`) overshoot `exact_corner_x`, proving iteration 0
        //    misses `try_wall_edge_surface_point` and the `v_end` fallback recovers `exact_corner_x`.
        let corner_cyl = ObstacleFootprint::from_pose(
            Vec3::new(-2.0, 0.0, 1.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.0, 2.0),
            true,
        );
        let mut exact_corner_x = 0.071_23_f32;
        while corner_cyl
            .push_out_xz(Vec3::new(exact_corner_x, 0.0, 0.0), 0.30)
            .is_some()
        {
            exact_corner_x = exact_corner_x.next_up();
        }
        assert!(
            corner_cyl
                .push_out_xz(Vec3::new(exact_corner_x.next_down(), 0.0, 0.0), 0.30)
                .is_some()
        );
        let corner_quad = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(-5.0, 0.0, 4.0),
                Vec3::new(exact_corner_x, 0.0, 4.0),
                Vec3::new(exact_corner_x, 0.0, 0.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let corner_start = NavPoint {
            pos: Vec3::new(-1.9, 0.0, 0.0),
            poly: 0,
            dist_sq: 0.0,
        };
        let (cn, cpen) = corner_cyl.push_out_xz(corner_start.pos, 0.30).unwrap();
        let r_eff_c = 2.0_f64 + (0.30_f32 as f64);
        let p_eff_c = cpen as f64;
        let slide_cap_c = dmath::min_f64(
            dmath::max_f64(
                (2.0 * r_eff_c * p_eff_c).sqrt(),
                p_eff_c / (cn.x.abs() as f64),
            ) * 1.25
                + 1e-4,
            dmath::max_f64(p_eff_c * 8.0, 2.0 * r_eff_c) + 1.0,
        );
        let slide_end_c = Vec3::new((-1.9_f32 as f64 + slide_cap_c) as f32, 0.0, 0.0);
        let (_, t1_c) = corner_cyl
            .blocked_interval_on_segment(corner_start.pos, slide_end_c, 0.30)
            .unwrap();
        let iter0_x = ((-1.9_f32 as f64)
            + ((slide_end_c.x as f64) - (-1.9_f32 as f64)) * (t1_c as f64))
            as f32;
        assert!(
            iter0_x > exact_corner_x,
            "precondition: iter0_x ({iter0_x}) must overshoot exact_corner_x ({exact_corner_x}) so v_end probe executes"
        );
        let corner_escaped =
            super::try_wall_tangent_escape(&corner_quad, corner_start, 1, &corner_cyl, 0.30)
                .expect("probing finite edge endpoint v_end must recover clear corner");
        assert!(corner_cyl.push_out_xz(corner_escaped.pos, 0.30).is_none());
        assert_eq!(corner_escaped.pos.x, exact_corner_x);

        // 6. Two-quad sloped ramp (`x ∈ [0, 1], y = x`) joined to a flat landing (`x ∈ [1, 8],
        //    y = 1.0`) where `obs.max_y = 0.5_f32.next_down()` causes `t1_y` to round outward to
        //    `1.0_f32` even though `v_end = (1.0, 1.0, 0.0)` is strictly above `y_hi_band`.
        //    `s_exit_edge` must recognize `edge_end` is clear and land at `(1.0, 1.0, 0.0)` rather
        //    than falling back to flat XZ `slide_end` and overshooting to `x ≈ 1.1845` on Poly 1.
        let ramp_to_flat = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 4.0),
                Vec3::new(1.0, 1.0, 4.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(8.0, 1.0, 4.0),
                Vec3::new(8.0, 1.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // Poly 0: 45° ramp
                PolyInput::new(vec![3, 2, 4, 5]), // Poly 1: flat landing y=1.0
            ],
        )
        .unwrap();
        let top_band_cyl = ObstacleFootprint::from_pose(
            Vec3::new(-0.1, 0.0, 8.2),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(8.0, 0.5_f32.next_down(), 8.0),
            true,
        );
        let ramp_start = NavPoint {
            pos: Vec3::ZERO,
            poly: 0,
            dist_sq: 0.0,
        };
        let v_top = Vec3::new(1.0, 1.0, 0.0);
        assert!(top_band_cyl.push_out_xz(ramp_start.pos, 0.30).is_some());
        assert!(top_band_cyl.push_out_xz(v_top, 0.30).is_none());
        assert_eq!(
            top_band_cyl.blocked_interval_on_segment(ramp_start.pos, v_top, 0.30),
            Some((0.0, 1.0)),
            "precondition: outward-rounded t1_y must equal 1.0_f32 even though v_top is clear"
        );
        let top_escaped =
            super::try_wall_tangent_escape(&ramp_to_flat, ramp_start, 1, &top_band_cyl, 0.30)
                .expect("vertical-band exit at v_end must succeed without overshooting");
        assert!(top_band_cyl.push_out_xz(top_escaped.pos, 0.30).is_none());
        assert_eq!(
            top_escaped.pos, v_top,
            "must land right at vertical exit (1.0, 1.0, 0.0) instead of overshooting onto flat Poly 1"
        );

        // 6b. Symmetric downhill mirror: 2m ramp `x ∈ [0, 2], y = 2.0 - x` joined to flat landing
        //     `x ∈ [2, 8], y = 0.0` with `y_lo_band = 2^-24` so `t1_f64 = 1 - 2^-25` rounds outward
        //     to `1.0_f32` even though `v_bot = (2.0, 0.0, 0.0)` is strictly below `y_lo_band`.
        let down_ramp_to_flat = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 4.0),
                Vec3::new(2.0, 0.0, 4.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(8.0, 0.0, 4.0),
                Vec3::new(8.0, 0.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // Poly 0: 45° downhill ramp
                PolyInput::new(vec![3, 2, 4, 5]), // Poly 1: flat landing y=0.0
            ],
        )
        .unwrap();
        let bot_band_cyl = ObstacleFootprint::from_pose(
            Vec3::new(-0.1, 1.5, 7.9),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(8.0, 1.0_f32.next_down(), 8.0),
            true,
        );
        let down_start = NavPoint {
            pos: Vec3::new(0.0, 2.0, 0.0),
            poly: 0,
            dist_sq: 0.0,
        };
        let v_bot = Vec3::new(2.0, 0.0, 0.0);
        assert!(bot_band_cyl.push_out_xz(down_start.pos, 0.30).is_some());
        assert!(bot_band_cyl.push_out_xz(v_bot, 0.30).is_none());
        assert_eq!(
            bot_band_cyl.blocked_interval_on_segment(down_start.pos, v_bot, 0.30),
            Some((0.0, 1.0)),
            "precondition: downhill outward-rounded t1_y must equal 1.0_f32 even though v_bot is clear"
        );
        let bot_escaped =
            super::try_wall_tangent_escape(&down_ramp_to_flat, down_start, 1, &bot_band_cyl, 0.30)
                .expect("downhill vertical-band exit at v_end must succeed without overshooting");
        assert!(bot_band_cyl.push_out_xz(bot_escaped.pos, 0.30).is_none());
        assert_eq!(
            bot_escaped.pos, v_bot,
            "must land right at downhill vertical exit (2.0, 0.0, 0.0) instead of overshooting onto flat Poly 1"
        );

        // 7. Direct unit tests for `vertical_band_exit_s`: strict `next_up`/`next_down` targeting
        //    on closed vertical-band boundaries `[y_lo_band, y_hi_band]`, non-representable band
        //    edges, and `±MAX_NAV_COORD` guards returning `None` when vertical clearance is
        //    unreachable — plus end-to-end ceiling/floor ramp horizontal escapes and `wall_inward_tol`
        //    rejection of a distant near-parallel wall.
        let max_y_f64 = MAX_NAV_COORD as f64;
        assert_eq!(
            super::vertical_band_exit_s(max_y_f64, 0.0, max_y_f64, 1.0 / 128.0),
            None,
            "y_hi_band == MAX_NAV_COORD requires y_target > MAX_NAV_COORD -> None"
        );
        assert_eq!(
            super::vertical_band_exit_s(max_y_f64 - 0.03125, 0.0, max_y_f64, 1.0 / 128.0),
            None
        );
        assert_eq!(
            super::vertical_band_exit_s(-max_y_f64, -max_y_f64, 0.0, -1.0 / 128.0),
            None,
            "y_lo_band == -MAX_NAV_COORD requires y_target < -MAX_NAV_COORD -> None"
        );
        assert_eq!(
            super::vertical_band_exit_s(-max_y_f64 + 0.03125, -max_y_f64, 0.0, -1.0 / 128.0),
            None
        );
        let dir_sh = 1.0_f64 / 128.0;
        let expected_up = ((100.0_f32.next_up() as f64) - 100.0) / dir_sh;
        assert_eq!(
            super::vertical_band_exit_s(100.0, 98.0, 100.0, dir_sh),
            Some(expected_up),
            "closed upper boundary must step strictly to 100.0_f32.next_up()"
        );
        let expected_dn = (100.0 - (100.0_f32.next_down() as f64)) / dir_sh;
        assert_eq!(
            super::vertical_band_exit_s(100.0, 100.0, 102.0, -dir_sh),
            Some(expected_dn),
            "closed lower boundary must step strictly to 100.0_f32.next_down()"
        );
        // Non-representable `y_hi_band` between `100.0_f32` and `100.0_f32.next_up()` must still
        // target `100.0_f32.next_up()` strictly above the band (both at +0.25 ULP and +0.75 ULP).
        let ulp_100 = (100.0_f32.next_up() - 100.0_f32) as f64;
        assert_eq!(
            super::vertical_band_exit_s(100.0, 98.0, 100.0 + 0.25 * ulp_100, dir_sh),
            Some(expected_up)
        );
        assert_eq!(
            super::vertical_band_exit_s(100.0, 98.0, 100.0 + 0.75 * ulp_100, dir_sh),
            Some(expected_up)
        );
        assert_eq!(
            super::vertical_band_exit_s(100.0, 98.0, 100.0, 0.0),
            None,
            "flat edge must return None"
        );
        assert_eq!(
            super::vertical_band_exit_s(100.0_f32.next_up() as f64, 98.0, 100.0, dir_sh),
            None,
            "already strictly above y_hi_band must return None"
        );

        // End-to-end ceiling (`+MAX_NAV_COORD`) and floor (`-MAX_NAV_COORD`) ramp escapes.
        for (sign, label) in [(1.0_f32, "ceil"), (-1.0_f32, "floor")] {
            let ext_y = sign * MAX_NAV_COORD;
            let far_y = ext_y - sign * 0.0625;
            let ext_ramp = NavMesh::from_polys(
                vec![
                    Vec3::new(-4.0, far_y, 0.0),
                    Vec3::new(-4.0, far_y, 4.0),
                    Vec3::new(4.0, ext_y, 4.0),
                    Vec3::new(4.0, ext_y, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let ext_obs = ObstacleFootprint::from_pose(
                Vec3::new(-0.05, ext_y - sign * 1.0, 2.2),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 0.5, 2.0),
                true,
            );
            let ext_start = NavPoint {
                pos: Vec3::new(0.0, ext_ramp.poly_surface_y(0, 0.0, 0.0), 0.0),
                poly: 0,
                dist_sq: 0.0,
            };
            assert!(ext_obs.push_out_xz(ext_start.pos, 0.30).is_some());
            let ext_escaped =
                super::try_wall_tangent_escape(&ext_ramp, ext_start, 1, &ext_obs, 0.30)
                    .unwrap_or_else(|| panic!("{label} ramp horizontal escape must succeed"));
            assert!(ext_obs.push_out_xz(ext_escaped.pos, 0.30).is_none());
            assert!(
                ext_escaped.pos.x > 0.60 && ext_escaped.pos.x < 0.70,
                "{label} ramp expected horizontal escape near x ≈ 0.621, got {:?}",
                ext_escaped.pos
            );
        }

        // `wall_inward_tol` defense-in-depth: a large obstacle (`rpen = 40.0`) pushing nearly
        // parallel to a distant wall (`inward_dist = 51.0 <= near_wall_tol = 60.0`, while
        // `rpen * push_into_wall ≈ 0.70 << 51.0`) must not engage that distant wall.
        let big_room = NavMesh::from_polys(
            vec![
                Vec3::new(-200.0, 0.0, 0.0),
                Vec3::new(-200.0, 0.0, 200.0),
                Vec3::new(200.0, 0.0, 200.0),
                Vec3::new(200.0, 0.0, 0.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let huge_obs = ObstacleFootprint::from_pose(
            Vec3::new(-10.0, 0.0, 51.175),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(50.0, 1.0, 50.0),
            true,
        );
        let mid_room = NavPoint {
            pos: Vec3::new(0.0, 0.0, 51.0),
            poly: 0,
            dist_sq: 0.0,
        };
        let (hn, hpen) = huge_obs.push_out_xz(mid_room.pos, 0.0).unwrap();
        assert!(51.0 <= (hpen as f64) * 1.5);
        assert!(51.0 > (hpen as f64) * ((-hn.z) as f64) + 2e-4);
        assert!(
            super::try_wall_tangent_escape(&big_room, mid_room, 1, &huge_obs, 0.0).is_none(),
            "distant near-parallel wall beyond rpen * push_into_wall must not be engaged"
        );

        // 8. Non-planar pentagon with collinear flat portal `v4=(10,1,0) -> v0=(5,1,0)` and steep
        //    blocking edge `v0=(5,1,0) -> v1=(0,100,0)` (`dir_y = +19.8`).
        //    - 8a (near endpoint `v0`, within `near_wall_tol` while off-span `u_raw = -0.01`):
        //      both `inward_dist == 0.0` (`z = 0.0`) and `inward_dist > 0.0` (`z = 0.0001`) must
        //      escape cleanly without extrapolating `dir_y = +19.8` over the flat portal or
        //      snapping onto `v0` when `v0` is still blocked.
        //    - 8b (distant off-span `x = 7.5`, `seg_dist = 2.5 m >> near_wall_tol`):
        //      both `z = 0.0` and `z = 0.0001` must reject the distant blocking edge `v0 -> v1`
        //      and return `None` (never teleporting `2.5 m` onto `v0 = (5.0, 1.0, 0.0)`).
        let pent_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(5.0, 1.0, 0.0),   // 0: v0
                Vec3::new(0.0, 100.0, 0.0), // 1: v1
                Vec3::new(0.0, 100.0, 4.0), // 2: v2
                Vec3::new(10.0, 1.0, 4.0),  // 3: v3
                Vec3::new(10.0, 1.0, 0.0),  // 4: v4
                Vec3::new(5.0, 1.0, -4.0),  // 5: flat quad corner
                Vec3::new(10.0, 1.0, -4.0), // 6: flat quad corner
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3, 4]), // Poly 0: non-planar pentagon
                PolyInput::new(vec![5, 0, 4, 6]),    // Poly 1: stitched flat quad along v4->v0
            ],
        )
        .unwrap();
        // 8a: near endpoint `v0`, off-span (`u_raw = -0.01 < -span_tol`).
        let near_pent_obs = ObstacleFootprint::from_pose(
            Vec3::new(5.06, 1.0, 2.2),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 0.05, 2.0),
            true,
        );
        for z_off in [0.0_f32, 0.0001_f32] {
            let near_start = NavPoint {
                pos: Vec3::new(5.05, 1.0, z_off),
                poly: 0,
                dist_sq: 0.0,
            };
            let (_, np_pen) = near_pent_obs.push_out_xz(near_start.pos, 0.30).unwrap();
            assert!(
                0.05 < (np_pen as f64) * 1.5,
                "precondition: seg_dist=0.05 must fall inside near_wall_tol"
            );
            let near_escaped =
                super::try_wall_tangent_escape(&pent_mesh, near_start, 1, &near_pent_obs, 0.30)
                    .expect("near-endpoint off-span escape must succeed without false dir_y clamp");
            assert!(near_pent_obs.push_out_xz(near_escaped.pos, 0.30).is_none());
            assert!(
                near_escaped.pos.x < 4.5,
                "expected horizontal escape near x ≈ 4.389 (z_off={z_off}), got {:?}",
                near_escaped.pos
            );
        }
        // 8b: distant collinear off-span (`x = 7.5`, `2.5 m` from `v0`): must return `None` and
        // never jump to clear endpoint `v0 = (5.0, 1.0, 0.0)`.
        let far_pent_obs = ObstacleFootprint::from_pose(
            Vec3::new(7.55, 1.0, 2.2),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 0.05, 2.0),
            true,
        );
        assert!(
            far_pent_obs
                .push_out_xz(Vec3::new(5.0, 1.0, 0.0), 0.30)
                .is_none()
        );
        for z_off in [0.0_f32, 0.0001_f32] {
            let far_start = NavPoint {
                pos: Vec3::new(7.5, 1.0, z_off),
                poly: 0,
                dist_sq: 0.0,
            };
            assert!(far_pent_obs.push_out_xz(far_start.pos, 0.30).is_some());
            assert!(
                super::try_wall_tangent_escape(&pent_mesh, far_start, 1, &far_pent_obs, 0.30)
                    .is_none(),
                "distant off-span collinear blocking edge (z_off={z_off}) must be rejected, never jumping to v0"
            );
        }

        // 9. Defense-in-depth invariants: `try_connected_surface_point` rejects `NaN` candidates,
        //    and `push_out_obstacles_on_surface` short-circuits directly to `np` when `cur_pos !=
        //    np.pos` and `np.pos` is already clear of `obs`.
        assert!(try_connected_surface_point(&wide_wall, stale_start_np(), Vec3::NAN, 1).is_none());
        let short_obs = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.0, 2.0),
            true,
        );
        let clear_np = NavPoint {
            pos: Vec3::new(3.0, 0.0, 1.0),
            poly: 0,
            dist_sq: 0.0,
        };
        assert!(short_obs.push_out_xz(clear_np.pos, 0.30).is_none());
        assert!(
            short_obs
                .push_out_xz(Vec3::new(1.0, 0.0, 1.0), 0.30)
                .is_some()
        );
        let obs_slice = [short_obs];
        let cands = super::Obstacles::new(&obs_slice, [0.30]);
        let (out_pos, out_np) = super::push_out_obstacles_on_surface(
            &wide_wall,
            Some(clear_np),
            Vec3::new(1.0, 0.0, 1.0),
            0.30,
            1,
            &cands,
            true,
        )
        .unwrap();
        assert_eq!(out_pos, clear_np.pos);
        assert_eq!(out_np.map(|p| p.pos), Some(clear_np.pos));

        fn stale_start_np() -> NavPoint {
            NavPoint {
                pos: Vec3::new(0.1, 0.0, 0.0),
                poly: 0,
                dist_sq: 0.0,
            }
        }
    }

    #[test]
    fn issue_329_multi_obstacle_escape_unit_invariants() {
        use crate::mesh::{NavMesh, NavPoint, PolyInput};
        use crate::query::ObstacleFootprint;
        use crate::types::ObstacleShape;
        use scrim_math::glam::Quat;

        // 1. `escape_cone_bisector_f64` invariants: empty, antiparallel, closed 3-normal
        //    triangle -> None; acute wedge -> order-invariant unit bisector.
        assert!(super::escape_cone_bisector_f64(&[]).is_none());
        let (n_single, c_single) = super::escape_cone_bisector_f64(&[[0.0, 1.0]]).unwrap();
        assert!((n_single[0]).abs() < 1e-12 && (n_single[1] - 1.0).abs() < 1e-12);
        assert!((c_single - 1.0).abs() < 1e-12);
        assert!(
            super::escape_cone_bisector_f64(&[[1.0, 0.0], [-1.0, 0.0]]).is_none(),
            "antiparallel head-on pinch must have no open escape cone"
        );
        let s3 = 3.0_f64.sqrt() * 0.5;
        assert!(
            super::escape_cone_bisector_f64(&[[1.0, 0.0], [-0.5, s3], [-0.5, -s3]]).is_none(),
            "closed equilateral normal triad must have no open escape cone"
        );
        let n0 = super::normalize_xz_f64(-0.37, -0.93).unwrap();
        let n1 = super::normalize_xz_f64(-0.072, 0.997).unwrap();
        let (w_ab, c_ab) = super::escape_cone_bisector_f64(&[n0, n1]).unwrap();
        let (w_ba, c_ba) = super::escape_cone_bisector_f64(&[n1, n0]).unwrap();
        assert!(
            w_ab[0] < -0.95 && c_ab > 0.2,
            "expected -X bisector for acute wedge, got {w_ab:?} cos={c_ab}"
        );
        assert!((w_ab[0] - w_ba[0]).abs() < 1e-12 && (w_ab[1] - w_ba[1]).abs() < 1e-12);
        assert!((c_ab - c_ba).abs() < 1e-12);
        let d0 = w_ab[0] * n0[0] + w_ab[1] * n0[1];
        let d1 = w_ab[0] * n1[0] + w_ab[1] * n1[1];
        assert!((d0 - c_ab).abs() < 1e-12 && (d1 - c_ab).abs() < 1e-12);

        // 2. `circle_circle_intersections_f64` invariants: disjoint, nested, box -> [None, None];
        //    overlapping Issue #329 pair -> exact boundary intersections within 1e-12.
        let c0 = ObstacleFootprint::from_pose(
            Vec3::new(1.0, 0.0, 2.6),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.5, 1.0, 2.5),
            true,
        );
        let c1 = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, -0.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.2, 1.0, 0.2),
            true,
        );
        let far = ObstacleFootprint::from_pose(
            Vec3::new(20.0, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            true,
        );
        let nested = ObstacleFootprint::from_pose(
            Vec3::new(1.0, 0.0, 2.6),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            true,
        );
        let box_obs = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, -0.5),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.2, 1.0, 0.2),
            true,
        );
        assert_eq!(
            super::circle_circle_intersections_f64(&c0, &far, 0.3),
            [None, None]
        );
        assert_eq!(
            super::circle_circle_intersections_f64(&c0, &nested, 0.3),
            [None, None]
        );
        assert_eq!(
            super::circle_circle_intersections_f64(&c0, &box_obs, 0.3),
            [None, None]
        );
        let ints = super::circle_circle_intersections_f64(&c0, &c1, 0.3);
        let p_a = ints[0].expect("first intersection");
        let p_b = ints[1].expect("second intersection");
        let r_ag = 0.3_f32 as f64;
        let r0_exact = c0.half_extents.x as f64 + r_ag;
        let r1_exact = c1.half_extents.x as f64 + r_ag;
        for p in [p_a, p_b] {
            let d0x = p[0] - (c0.center.x as f64);
            let d0z = p[1] - (c0.center.z as f64);
            let r0 = ((d0x * d0x + d0z * d0z).sqrt() - r0_exact).abs();
            let d1x = p[0] - (c1.center.x as f64);
            let d1z = p[1] - (c1.center.z as f64);
            let r1 = ((d1x * d1x + d1z * d1z).sqrt() - r1_exact).abs();
            assert!(
                r0 < 1e-12 && r1 < 1e-12,
                "intersection residual too large: r0={r0} r1={r1}"
            );
        }
        let left = if p_a[0] < p_b[0] { p_a } else { p_b };
        assert!((left[0] - (-0.035981603)).abs() < 1e-6);
        assert!((left[1] - (-0.0012963413)).abs() < 1e-6);

        // 3. Direct push-out from Astra's exact stuck coordinate in both orders, non-blocking C1,
        //    and 64+ indexed obstacle parity.
        let floor = NavMesh::from_polys(
            vec![
                Vec3::new(-40.0, 0.0, -40.0),
                Vec3::new(-40.0, 0.0, 40.0),
                Vec3::new(40.0, 0.0, 40.0),
                Vec3::new(40.0, 0.0, -40.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let stuck = Vec3::new(-0.035981603, 0.0, -0.0012963413);
        let stuck_np = NavPoint {
            pos: stuck,
            poly: 0,
            dist_sq: 0.0,
        };
        assert!(
            c0.push_out_xz(stuck, 0.30).is_some(),
            "stuck seed must overlap C0"
        );

        let obs_01 = [c0, c1];
        let cands_01 = super::Obstacles::new(&obs_01, [0.30]);
        let (out_01, np_01) = super::push_out_obstacles_on_surface(
            &floor,
            Some(stuck_np),
            stuck,
            0.30,
            1,
            &cands_01,
            true,
        )
        .unwrap();
        assert!(c0.push_out_xz(out_01, 0.30).is_none());
        assert!(c1.push_out_xz(out_01, 0.30).is_none());
        assert!(
            (out_01 - stuck).length() < 1e-3,
            "escape should stay near the wedge vertex, moved {}",
            (out_01 - stuck).length()
        );
        // Second pass must be an exact fixed point.
        let (out_01_again, _) =
            super::push_out_obstacles_on_surface(&floor, np_01, out_01, 0.30, 1, &cands_01, true)
                .unwrap();
        assert_eq!(out_01_again.x.to_bits(), out_01.x.to_bits());
        assert_eq!(out_01_again.z.to_bits(), out_01.z.to_bits());

        // Reversed obstacle order `(c1, c0)` and non-blocking `c1` must also escape cleanly.
        let obs_10 = [c1, c0];
        let cands_10 = super::Obstacles::new(&obs_10, [0.30]);
        let (out_10, _) = super::push_out_obstacles_on_surface(
            &floor,
            Some(stuck_np),
            stuck,
            0.30,
            1,
            &cands_10,
            true,
        )
        .unwrap();
        assert!(c0.push_out_xz(out_10, 0.30).is_none());
        assert!(c1.push_out_xz(out_10, 0.30).is_none());
        assert!((out_10 - stuck).length() < 1e-3);

        let c1_non_blocking = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, -0.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.2, 1.0, 0.2),
            false,
        );
        let obs_nb = [c0, c1_non_blocking];
        let cands_nb = super::Obstacles::new(&obs_nb, [0.30]);
        let (out_nb, _) = super::push_out_obstacles_on_surface(
            &floor,
            Some(stuck_np),
            stuck,
            0.30,
            1,
            &cands_nb,
            true,
        )
        .unwrap();
        assert!(c0.push_out_xz(out_nb, 0.30).is_none());
        assert!(c1_non_blocking.push_out_xz(out_nb, 0.30).is_none());

        // Indexed (64+ distant fillers) vs direct bit-exact parity.
        let mut indexed_obs = Vec::with_capacity(70);
        indexed_obs.push(c0);
        indexed_obs.push(c1);
        for i in 0..66 {
            indexed_obs.push(ObstacleFootprint::from_pose(
                Vec3::new(500.0 + (i as f32) * 8.0, 0.0, 500.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            ));
        }
        let cands_idx = super::Obstacles::new(&indexed_obs, [0.30; 4]);
        assert!(
            cands_idx.is_indexed(),
            "sparse 68-cylinder set with 4 agents must activate Obstacles stripe index"
        );
        let (out_idx, _) = super::push_out_obstacles_on_surface(
            &floor,
            Some(stuck_np),
            stuck,
            0.30,
            1,
            &cands_idx,
            true,
        )
        .unwrap();
        assert_eq!(out_idx.x.to_bits(), out_01.x.to_bits());
        assert_eq!(out_idx.y.to_bits(), out_01.y.to_bits());
        assert_eq!(out_idx.z.to_bits(), out_01.z.to_bits());

        // 4. Far-origin `(10_000, 10_000)` and mixed-magnitude `(1, 99_990)` acute wedges
        //    (ULP asymmetry > 1000x) must escape cleanly with zero residual overlap.
        for (label, bx, bz) in [
            ("far_origin", 10_000.0_f32, 10_000.0_f32),
            ("mixed_mag", 1.0_f32, 99_970.0_f32),
        ] {
            let mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(bx - 20.0, 0.0, bz - 20.0),
                    Vec3::new(bx - 20.0, 0.0, bz + 20.0),
                    Vec3::new(bx + 20.0, 0.0, bz + 20.0),
                    Vec3::new(bx + 20.0, 0.0, bz - 20.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let o0 = ObstacleFootprint::from_pose(
                Vec3::new(bx + 1.0, 0.0, bz + 2.6),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.5, 1.0, 2.5),
                true,
            );
            let o1 = ObstacleFootprint::from_pose(
                Vec3::new(bx, 0.0, bz - 0.49),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 1.0, 0.2),
                true,
            );
            let seed = Vec3::new(bx - 0.02, 0.0, bz);
            let p0 = o0
                .push_out_xz(seed, 0.30)
                .expect("seed must overlap o0 at all scales")
                .1;
            let p1 = o1
                .push_out_xz(seed, 0.30)
                .expect("seed must overlap o1 at all scales")
                .1;
            let pair = [o0, o1];
            let cands = super::Obstacles::new(&pair, [0.30]);
            let ctx = super::MultiEscapeCtx {
                mesh: &mesh,
                cur_np: Some(NavPoint {
                    pos: seed,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: seed,
                radius: 0.30,
                area_mask: 1,
                candidates: cands.unfiltered(),
                snap_to_surface: true,
            };
            let (direct_out, _) = super::try_multi_obstacle_escape(&ctx, &pair, dmath::max(p0, p1))
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: direct try_multi_obstacle_escape failed"));
            assert!(
                o0.push_out_xz(direct_out, 0.30).is_none()
                    && o1.push_out_xz(direct_out, 0.30).is_none(),
                "{label}: direct escape residual overlap at {direct_out:?}"
            );
            assert!(
                (direct_out - seed).length() < 0.25,
                "{label}: unexpected large direct escape jump {}",
                (direct_out - seed).length()
            );
            let (out, _) = super::push_out_obstacles_on_surface(
                &mesh,
                Some(NavPoint {
                    pos: seed,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                seed,
                0.30,
                1,
                &cands,
                true,
            )
            .unwrap();
            assert!(
                o0.push_out_xz(out, 0.30).is_none() && o1.push_out_xz(out, 0.30).is_none(),
                "{label}: residual overlap at {out:?}"
            );
            assert!(
                (out - seed).length() < 0.25,
                "{label}: unexpected large jump {}",
                (out - seed).length()
            );
        }

        // 5. Genuinely trapped 3-cylinder pocket (zero clear escape without tunneling):
        //    must not tunnel outside the triangle pocket.
        let trap = [
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, 0.9),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.8, 1.0, 0.8),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(-0.8, 0.0, -0.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.8, 1.0, 0.8),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(0.8, 0.0, -0.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.8, 1.0, 0.8),
                true,
            ),
        ];
        let trap_cands = super::Obstacles::new(&trap, [0.30]);
        let trap_seed = Vec3::new(0.0, 0.0, 0.0);
        let trap_ctx = super::MultiEscapeCtx {
            mesh: &floor,
            cur_np: Some(NavPoint {
                pos: trap_seed,
                poly: 0,
                dist_sq: 0.0,
            }),
            cur_pos: trap_seed,
            radius: 0.30,
            area_mask: 1,
            candidates: trap_cands.unfiltered(),
            snap_to_surface: true,
        };
        assert!(
            super::try_multi_obstacle_escape(&trap_ctx, &trap, 0.20)
                .unwrap()
                .is_none(),
            "try_multi_obstacle_escape must return None on a sealed 3-cylinder pocket"
        );
        let (trap_out, trap_np) = super::push_out_obstacles_on_surface(
            &floor,
            Some(NavPoint {
                pos: trap_seed,
                poly: 0,
                dist_sq: 0.0,
            }),
            trap_seed,
            0.30,
            1,
            &trap_cands,
            true,
        )
        .unwrap();
        let trap_out_max_pen = trap
            .iter()
            .filter_map(|o| o.push_out_xz(trap_out, 0.30).map(|(_, p)| p))
            .fold(0.0_f32, dmath::max);
        assert!(
            trap_out.length() < 0.5,
            "trapped 3-cylinder pocket must not tunnel out; landed at {trap_out:?}"
        );
        assert!(
            trap_out_max_pen > 0.0,
            "trapped agent inside sealed pocket must honestly remain overlapping"
        );
        // Verify `try_multi_obstacle_escape` itself returns `None` at `trap_out` too (never
        // perturbing or deepening the pre-existing sequential Gauss-Seidel state), and that
        // repeated push-out calls converge to a bounded stationary point inside the pocket.
        let trap_out_ctx = super::MultiEscapeCtx {
            mesh: &floor,
            cur_np: trap_np,
            cur_pos: trap_out,
            radius: 0.30,
            area_mask: 1,
            candidates: trap_cands.unfiltered(),
            snap_to_surface: true,
        };
        assert!(
            super::try_multi_obstacle_escape(&trap_out_ctx, &trap, trap_out_max_pen)
                .unwrap()
                .is_none(),
            "try_multi_obstacle_escape must also return None at settled trap_out"
        );
        let (mut cur_t, mut cur_tnp) = (trap_out, trap_np);
        for _ in 0..8 {
            let (next_t, next_tnp) = super::push_out_obstacles_on_surface(
                &floor,
                cur_tnp,
                cur_t,
                0.30,
                1,
                &trap_cands,
                true,
            )
            .unwrap();
            cur_t = next_t;
            cur_tnp = next_tnp;
        }
        let (cur_t_next, _) = super::push_out_obstacles_on_surface(
            &floor,
            cur_tnp,
            cur_t,
            0.30,
            1,
            &trap_cands,
            true,
        )
        .unwrap();
        let pen_steady = trap
            .iter()
            .filter_map(|o| o.push_out_xz(cur_t, 0.30).map(|(_, p)| p))
            .fold(0.0_f32, dmath::max);
        let pen_next = trap
            .iter()
            .filter_map(|o| o.push_out_xz(cur_t_next, 0.30).map(|(_, p)| p))
            .fold(0.0_f32, dmath::max);
        assert!(
            cur_t_next.length() < 0.5,
            "trapped 3-cylinder pocket must stay bounded on repeated steps: {cur_t_next:?}"
        );
        assert!(
            (cur_t_next - cur_t).length() < 1e-4 && pen_next <= pen_steady + 1e-4,
            "trapped pocket must settle without drift or deepening: {cur_t:?} -> {cur_t_next:?} ({pen_steady} -> {pen_next})"
        );

        // 6. Pass 2 P0 #1 / Pass 3 P1 #3 regression: `validate_candidate` and
        //    `try_multi_obstacle_escape` must never tunnel through an obstacle strictly clear at
        //    `cur_pos` (even when included in `initial_active`/`known_blockers` or when the
        //    tunneling endpoint is strictly clear and closer than every non-tunneling escape).
        {
            let cur_pos = Vec3::ZERO;
            let p0_c0 = ObstacleFootprint::from_pose(
                Vec3::new(-0.50, 0.0, -0.03),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.73315, 1.0, 0.73315),
                true,
            );
            let p0_c1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.25, 0.0, -0.433),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0479, 1.0, 1.0479),
                true,
            );
            let p0_c2 = ObstacleFootprint::from_pose(
                Vec3::new(-0.30, 0.0, 0.40),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.10, 1.0, 0.10),
                true,
            );
            assert!(p0_c0.push_out_xz(cur_pos, 0.3).is_some());
            assert!(p0_c1.push_out_xz(cur_pos, 0.3).is_some());
            assert!(
                p0_c2.push_out_xz(cur_pos, 0.3).is_none(),
                "p0_c2 must be clear at cur_pos"
            );
            let obs_p0 = [p0_c0, p0_c1, p0_c2];
            let cands_p0 = super::Obstacles::new(&obs_p0, [0.3]);
            let ctx_p0 = super::MultiEscapeCtx {
                mesh: &floor,
                cur_np: Some(NavPoint {
                    pos: cur_pos,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos,
                radius: 0.3,
                area_mask: 1,
                candidates: cands_p0.unfiltered(),
                snap_to_surface: true,
            };
            // Direct check: `(-0.0499, 0.0, 0.9000)` is strictly clear of all 3 obstacles yet
            // tunnels through `p0_c2`, so `validate_candidate` MUST reject it even when `p0_c2`
            // is in `active` or `known_blockers`.
            let tunnel_corner = Vec3::new(-0.0499, 0.0, 0.9000);
            assert!(p0_c0.push_out_xz(tunnel_corner, 0.3).is_none());
            assert!(p0_c1.push_out_xz(tunnel_corner, 0.3).is_none());
            assert!(p0_c2.push_out_xz(tunnel_corner, 0.3).is_none());
            assert!(
                p0_c2
                    .blocked_interval_on_segment(cur_pos, tunnel_corner, 0.3)
                    .is_some()
            );
            assert!(
                matches!(
                    ctx_p0
                        .validate_candidate(tunnel_corner, &[p0_c0, p0_c1], &[p0_c2], None)
                        .unwrap(),
                    super::MultiCandCheck::Blocked { .. }
                ),
                "validate_candidate must reject tunneling through clear known blocker p0_c2"
            );
            assert!(
                matches!(
                    ctx_p0
                        .validate_candidate(tunnel_corner, &obs_p0, &[], None)
                        .unwrap(),
                    super::MultiCandCheck::Blocked { .. }
                ),
                "validate_candidate must reject tunneling through clear active obstacle p0_c2"
            );

            // End-to-end non-vacuous tunneling trap: straight `-X` exit `(-0.874, 0.0)` clears
            // `t_c0/t_c1` AND is strictly clear of `t_c2(-0.42, 0.0, r=0.05)` (`0.454 > 0.35`)
            // while tunneling right through `t_c2`'s center at distance `0.874 m`, strictly
            // shorter than every non-tunneling tangent escape around `t_c2` (`> 1.1 m`).
            let t_c0 = ObstacleFootprint::from_pose(
                Vec3::new(0.8, 0.0, 0.3),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.4, 1.0, 1.4),
                true,
            );
            let t_c1 = ObstacleFootprint::from_pose(
                Vec3::new(0.8, 0.0, -0.3),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.4, 1.0, 1.4),
                true,
            );
            let t_c2 = ObstacleFootprint::from_pose(
                Vec3::new(-0.42, 0.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.05, 1.0, 0.05),
                true,
            );
            let straight_tunnel = Vec3::new(-0.874, 0.0, 0.0);
            assert!(t_c0.push_out_xz(cur_pos, 0.3).is_some());
            assert!(t_c1.push_out_xz(cur_pos, 0.3).is_some());
            assert!(t_c2.push_out_xz(cur_pos, 0.3).is_none());
            assert!(t_c0.push_out_xz(straight_tunnel, 0.3).is_none());
            assert!(t_c1.push_out_xz(straight_tunnel, 0.3).is_none());
            assert!(t_c2.push_out_xz(straight_tunnel, 0.3).is_none());
            assert!(
                t_c2.blocked_interval_on_segment(cur_pos, straight_tunnel, 0.3)
                    .is_some()
            );
            let t_obs = [t_c0, t_c1, t_c2];
            let t_cands = super::Obstacles::new(&t_obs, [0.3]);
            let t_ctx = super::MultiEscapeCtx {
                mesh: &floor,
                cur_np: Some(NavPoint {
                    pos: cur_pos,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos,
                radius: 0.3,
                area_mask: 1,
                candidates: t_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (escaped, _) = super::try_multi_obstacle_escape(&t_ctx, &t_obs, 0.85)
                .unwrap()
                .expect("non-tunneling tangent escape around t_c2 must succeed");
            for (i, o) in t_obs.iter().enumerate() {
                assert!(
                    o.push_out_xz(escaped, 0.3).is_none(),
                    "P0 #1 escape must clear t_obs[{i}], landed at {escaped:?}"
                );
            }
            assert!(
                t_c2.blocked_interval_on_segment(cur_pos, escaped, 0.3)
                    .is_none(),
                "escape must never tunnel through clear blocker t_c2: {escaped:?}"
            );
            assert!(
                escaped.length() > straight_tunnel.length() && escaped.z.abs() > 0.5,
                "must detour around t_c2 instead of picking shorter straight tunnel: {escaped:?}"
            );
        }

        // 7. Pass 2 P1 #3 regressions: (7a) connected multi-polygon sloped ramp vertical exit
        //    across a portal before a cliff; (7b) sloped non-45° diagonal blocking-wall vertical
        //    exit where 0.5 ULP edge rounding leaves `is_in_poly_xz_exact == false`.
        {
            let y_ramp = |x: f32| 2.5 + 0.5 * x;
            let ramp_two_poly = NavMesh::from_polys(
                vec![
                    Vec3::new(-5.0, y_ramp(-5.0), -5.0),
                    Vec3::new(-5.0, y_ramp(-5.0), 5.0),
                    Vec3::new(0.02, y_ramp(0.02), 5.0),
                    Vec3::new(0.02, y_ramp(0.02), -5.0),
                    Vec3::new(0.50, y_ramp(0.50), 5.0),
                    Vec3::new(0.50, y_ramp(0.50), -5.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let rc0 = ObstacleFootprint::from_pose(
                Vec3::new(-0.1, 0.52, 4.2),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.5, 4.0),
                true,
            );
            let rc1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.1, 0.52, -4.2),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.5, 4.0),
                true,
            );
            let r_start = Vec3::new(0.0, 2.5, 0.0);
            assert!(rc0.push_out_xz(r_start, 0.3).is_some());
            assert!(rc1.push_out_xz(r_start, 0.3).is_some());
            let r_obs = [rc0, rc1];
            let r_cands = super::Obstacles::new(&r_obs, [0.3]);
            let r_ctx = super::MultiEscapeCtx {
                mesh: &ramp_two_poly,
                cur_np: Some(NavPoint {
                    pos: r_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: r_start,
                radius: 0.3,
                area_mask: 1,
                candidates: r_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (r_esc, r_np) = super::try_multi_obstacle_escape(&r_ctx, &r_obs, 0.15)
                .unwrap()
                .expect("connected multi-polygon ramp vertical exit must succeed");
            assert!(rc0.push_out_xz(r_esc, 0.3).is_none());
            assert!(rc1.push_out_xz(r_esc, 0.3).is_none());
            assert_eq!(r_np.unwrap().poly, 1, "must climb onto connected poly 1");
            assert!(
                r_esc.x > 0.039 && r_esc.x <= 0.10,
                "expected vertical-band exit near x=0.04 on poly 1, got {r_esc:?}"
            );

            // 7b: Non-45° sloped diagonal blocking edge `[(-1.1, 2.5, -1.0) -> (2.2, 4.0, 2.0)]`
            //     passing through `(0.0, 3.0, 0.0)` with walkable interior on `+X, -Z`.
            let diag_ramp = NavMesh::from_polys(
                vec![
                    Vec3::new(-1.1, 2.5, -1.0),
                    Vec3::new(2.2, 4.0, 2.0),
                    Vec3::new(2.2, 3.0, -2.0),
                ],
                &[PolyInput::new(vec![0, 1, 2])],
            )
            .unwrap();
            let dc0 = ObstacleFootprint::from_pose(
                Vec3::new(2.0, 1.05, -2.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(3.5, 1.5, 3.5),
                true,
            );
            let dc1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 1.05, -3.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(3.5, 1.5, 3.5),
                true,
            );
            let d_start = Vec3::new(0.0, diag_ramp.poly_surface_y(0, 0.0, 0.0), 0.0);
            assert!(dc0.push_out_xz(d_start, 0.3).is_some());
            assert!(dc1.push_out_xz(d_start, 0.3).is_some());
            let d_obs = [dc0, dc1];
            let d_cands = super::Obstacles::new(&d_obs, [0.3]);
            let d_ctx = super::MultiEscapeCtx {
                mesh: &diag_ramp,
                cur_np: Some(NavPoint {
                    pos: d_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: d_start,
                radius: 0.3,
                area_mask: 1,
                candidates: d_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (d_esc, _) = super::try_multi_obstacle_escape(&d_ctx, &d_obs, 0.6)
                .unwrap()
                .expect("diagonal sloped blocking-wall vertical exit must succeed");
            assert!(dc0.push_out_xz(d_esc, 0.3).is_none());
            assert!(dc1.push_out_xz(d_esc, 0.3).is_none());
            assert!(
                d_esc.y > 3.05 && d_esc.x > 0.05 && d_esc.x < 0.35,
                "expected vertical exit climbing diagonal edge, got {d_esc:?}"
            );
        }

        // 8. Pass 2 P1 #4 regression: 8 early-pass contacts before a #329 wedge `[O0..O7, C0, C1]`
        //    must all genuinely push in Pass 0 and not evict `C0`/`C1` from `recent_pushed`
        //    (LRU keeps late-pass wedge active and promotes re-pushed entries to the tail).
        {
            let mut lru_obs = Vec::with_capacity(10);
            // Strictly decreasing `offset_x - R` (`-0.050, -0.055, ..., -0.085`) so EVERY `O0..O7`
            // overlaps the result of the previous push in Pass 0 before `[wc0, wc1]` engage.
            let mut sim_x = 0.0_f32;
            for i in 0..8 {
                let offset_x = 0.45 - (i as f32) * 0.005;
                let oi = ObstacleFootprint::from_pose(
                    Vec3::new(offset_x, 0.0, 0.0),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.20, 1.0, 0.20),
                    true,
                );
                assert!(
                    oi.push_out_xz(Vec3::new(sim_x, 0.0, 0.0), 0.30).is_some(),
                    "O{i} must genuinely overlap sequential push state x={sim_x}"
                );
                sim_x = offset_x - 0.50;
                lru_obs.push(oi);
            }
            // Shift `[c0, c1]` to sit right around `x = -0.085` where `O7` finishes pushing.
            let wedge_x = -0.085_f32;
            let wc0 = ObstacleFootprint::from_pose(
                Vec3::new(wedge_x + 1.0, 0.0, 2.6),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.5, 1.0, 2.5),
                true,
            );
            let wc1 = ObstacleFootprint::from_pose(
                Vec3::new(wedge_x, 0.0, -0.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 1.0, 0.2),
                true,
            );
            lru_obs.push(wc0);
            lru_obs.push(wc1);
            // Directly verify `push_recent_obs` LRU promotion (re-pushing O0 promotes it to tail
            // so inserting wc0 evicts O1 rather than O0) and oldest-entry eviction beyond 8 slots.
            let mut ring = [c0; super::MAX_MULTI_ESCAPE_ACTIVE];
            let mut rlen = 0usize;
            for &o in &lru_obs[..8] {
                super::push_recent_obs(&mut ring, &mut rlen, o);
            }
            assert_eq!(rlen, super::MAX_MULTI_ESCAPE_ACTIVE);
            super::push_recent_obs(&mut ring, &mut rlen, lru_obs[0]);
            super::push_recent_obs(&mut ring, &mut rlen, wc0);
            assert_eq!(rlen, super::MAX_MULTI_ESCAPE_ACTIVE);
            assert!(
                super::same_obstacle_footprint(&ring[rlen - 2], &lru_obs[0]),
                "LRU promotion must preserve re-pushed O0 at tail-1"
            );
            assert!(
                super::same_obstacle_footprint(&ring[rlen - 1], &wc0),
                "newly pushed wc0 must sit at tail"
            );
            assert!(
                !ring[..rlen]
                    .iter()
                    .any(|r| super::same_obstacle_footprint(r, &lru_obs[1])),
                "oldest untouched O1 must be evicted once O0 was promoted"
            );
            super::push_recent_obs(&mut ring, &mut rlen, wc1);
            assert!(super::same_obstacle_footprint(&ring[rlen - 2], &wc0));
            assert!(super::same_obstacle_footprint(&ring[rlen - 1], &wc1));

            let lru_cands = super::Obstacles::new(&lru_obs, [0.30]);
            let lru_seed = Vec3::new(0.0, 0.0, 0.0);
            let (lru_out, _) = super::push_out_obstacles_on_surface(
                &floor,
                Some(NavPoint {
                    pos: lru_seed,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                lru_seed,
                0.30,
                1,
                &lru_cands,
                true,
            )
            .unwrap();
            for (i, o) in lru_obs.iter().enumerate() {
                assert!(
                    o.push_out_xz(lru_out, 0.30).is_none(),
                    "LRU regression: residual overlap with obs[{i}] at {lru_out:?}"
                );
            }
        }

        // 9. Pass 2 P1 #5 / P2 #1 / P2 #2 regressions: bit-exact permutation invariance of
        //    `escape_cone_bisector_f64` at 1e-6 rad separation, `outward_normal_xz_f64` center /
        //    `<= 1e-9` / non-finite guards, `-0.0 == +0.0` in `same_obstacle_footprint`, and
        //    concentric exact-center cylinder paired with offset cylinder escaping cleanly.
        {
            let eps_rad = 1e-6_f64;
            let n_a = [1.0_f64, 0.0_f64];
            let n_b = super::normalize_xz_f64(1.0 - 0.5 * eps_rad * eps_rad, eps_rad).unwrap();
            let res_ab = super::escape_cone_bisector_f64(&[n_a, n_b]).unwrap();
            let res_ba = super::escape_cone_bisector_f64(&[n_b, n_a]).unwrap();
            assert_eq!(res_ab.0[0].to_bits(), res_ba.0[0].to_bits());
            assert_eq!(res_ab.0[1].to_bits(), res_ba.0[1].to_bits());
            assert_eq!(res_ab.1.to_bits(), res_ba.1.to_bits());

            // Concentric C0 at `(0, 0)` + offset C1 at `(+0.5, 0)` with blocking wall at `x <= 0.0`.
            let left_half = NavMesh::from_polys(
                vec![
                    Vec3::new(-10.0, 0.0, -10.0),
                    Vec3::new(-10.0, 0.0, 10.0),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(0.0, 0.0, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let conc_c0 = ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            let conc_c0_neg_zero = ObstacleFootprint::from_pose(
                Vec3::new(-0.0, -0.0, -0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            assert!(
                super::same_obstacle_footprint(&conc_c0, &conc_c0_neg_zero),
                "same_obstacle_footprint must treat -0.0 and +0.0 as equal"
            );
            let conc_c1 = ObstacleFootprint::from_pose(
                Vec3::new(0.5, 0.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            assert!(
                conc_c0.outward_normal_xz_f64(0.0, 0.0).is_none(),
                "exact cylinder center must return None instead of fabricating +X"
            );
            assert!(
                conc_c0.outward_normal_xz_f64(5e-10, 0.0).is_none(),
                "sub-nanometer 0 < dist <= 1e-9 offset must also return None"
            );
            let bad_inf = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(f32::INFINITY, 1.0, 0.5),
                true,
            );
            let bad_nan = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(f32::NAN, 1.0, 0.5),
                true,
            );
            assert!(bad_inf.outward_normal_xz_f64(1.0, 0.0).is_none());
            assert!(bad_nan.outward_normal_xz_f64(1.0, 0.0).is_none());
            let conc_obs = [conc_c0, conc_c1];
            let conc_cands = super::Obstacles::new(&conc_obs, [0.30]);
            let conc_ctx = super::MultiEscapeCtx {
                mesh: &left_half,
                cur_np: Some(NavPoint {
                    pos: Vec3::ZERO,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: Vec3::ZERO,
                radius: 0.30,
                area_mask: 1,
                candidates: conc_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (conc_esc, _) = super::try_multi_obstacle_escape(&conc_ctx, &conc_obs, 0.80)
                .unwrap()
                .expect("concentric C0 + offset C1 must escape along -X");
            assert!(conc_c0.push_out_xz(conc_esc, 0.30).is_none());
            assert!(conc_c1.push_out_xz(conc_esc, 0.30).is_none());
            assert!(conc_esc.x <= -0.80, "expected -X exit, got {conc_esc:?}");
        }

        // 10. Pass 2 P1 #7 regressions: (10a) mixed-magnitude tight gap (`0.002 m < ULP(99_970)`)
        //     where BOTH `mo0` and `mo1` overlap `mm_seed` does not overshoot by `ULP(large_axis)`
        //     into `mm_blocker`; (10b) `probe_ray` clamps `s_next > ray.s_max` to exact `ray.s_max`.
        {
            let bx = 1.0_f32;
            let bz = 99_970.0_f32;
            let mm_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(bx - 20.0, 0.0, bz - 20.0),
                    Vec3::new(bx - 20.0, 0.0, bz + 20.0),
                    Vec3::new(bx + 20.0, 0.0, bz + 20.0),
                    Vec3::new(bx + 20.0, 0.0, bz - 20.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mo0 = ObstacleFootprint::from_pose(
                Vec3::new(bx + 1.0, 0.0, bz + 2.6),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.5, 1.0, 2.5),
                true,
            );
            let mo1 = ObstacleFootprint::from_pose(
                Vec3::new(bx, 0.0, bz - 0.49),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 1.0, 0.2),
                true,
            );
            let mm_seed = Vec3::new(bx - 0.02, 0.0, bz);
            assert!(
                mo0.push_out_xz(mm_seed, 0.30).is_some()
                    && mo1.push_out_xz(mm_seed, 0.30).is_some(),
                "both mo0 and mo1 must genuinely overlap mm_seed"
            );
            // In `f32`, `bz - 0.49` quantizes to `99_969.5078125` (`dz = 0.4921875`), so the
            // exact `-X` exit on `z = bz` is `x = 1.0 - sqrt(0.5^2 - 0.4921875^2) ≈ 0.91195826`.
            // Place `mm_blocker` so its right boundary sits at `0.909958`, leaving a `0.002 m`
            // clear gap — strictly narrower than `ULP(99_970) = 0.0078125 m`.
            let x_exit = 0.911_958_3_f32;
            let mm_blocker = ObstacleFootprint::from_pose(
                Vec3::new(x_exit - 0.502, 0.0, bz),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 1.0, 0.2),
                true,
            );
            assert!(mm_blocker.push_out_xz(mm_seed, 0.30).is_none());
            let mm_obs = [mo0, mo1, mm_blocker];
            let mm_cands = super::Obstacles::new(&mm_obs, [0.30]);
            // Directly probe the `-X` ray starting 0.003 m INSIDE `mo1` (short of the 0.002 m
            // gap) so `probe_ray` MUST advance by the fine X-axis step rather than `ULP(99_970)`.
            let ray_init_x = x_exit + 0.003;
            assert!(
                mo1.push_out_xz(Vec3::new(ray_init_x, 0.0, bz), 0.30)
                    .is_some(),
                "probe_ray s_init must start strictly inside mo1"
            );
            let mm_ctx = super::MultiEscapeCtx {
                mesh: &mm_mesh,
                cur_np: Some(NavPoint {
                    pos: mm_seed,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: mm_seed,
                radius: 0.30,
                area_mask: 1,
                candidates: mm_cands.unfiltered(),
                snap_to_surface: true,
            };
            let mut mm_blk = None;
            let (mm_ray_out, _) = mm_ctx
                .probe_ray(
                    super::EscapeRay {
                        anchor_x: mm_seed.x as f64,
                        anchor_z: mm_seed.z as f64,
                        dir_x: -1.0,
                        dir_z: 0.0,
                        dir_y: 0.0,
                        s_init: (mm_seed.x as f64) - (ray_init_x as f64),
                        s_max: 0.15,
                    },
                    &[mo0, mo1],
                    &[],
                    None,
                    &mut mm_blk,
                )
                .unwrap()
                .expect("probe_ray must land inside the 0.002 m mixed-magnitude gap");
            assert!(
                mm_ray_out.x > x_exit - 0.002 && mm_ray_out.x < x_exit + 1e-5,
                "expected landing inside 0.002 m gap ({}, {}), got {mm_ray_out:?}",
                x_exit - 0.002,
                x_exit
            );
            for (i, o) in mm_obs.iter().enumerate() {
                assert!(
                    o.push_out_xz(mm_ray_out, 0.30).is_none(),
                    "obs[{i}] overlap"
                );
            }
            let (mm_out, _) = super::push_out_obstacles_on_surface(
                &mm_mesh,
                Some(NavPoint {
                    pos: mm_seed,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                mm_seed,
                0.30,
                1,
                &mm_cands,
                true,
            )
            .unwrap();
            for (i, o) in mm_obs.iter().enumerate() {
                assert!(
                    o.push_out_xz(mm_out, 0.30).is_none(),
                    "mixed_mag tight gap must clear obs[{i}] without overshooting: {mm_out:?}"
                );
            }

            // 10b: `probe_ray` where `s_init + pen_step > ray.s_max` (`0.6 + 0.1199 = 0.7199 >
            //      0.715`) MUST clamp to `ray.s_max = 0.715` rather than breaking early.
            let end_obs = [ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, 0.7),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.7, 1.0, 0.7),
                true,
            )];
            let end_cands = super::Obstacles::new(&end_obs, [0.30]);
            let end_ctx = super::MultiEscapeCtx {
                mesh: &floor,
                cur_np: Some(NavPoint {
                    pos: Vec3::ZERO,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: Vec3::ZERO,
                radius: 0.30,
                area_mask: 1,
                candidates: end_cands.unfiltered(),
                snap_to_surface: true,
            };
            let mut blk = None;
            let exact_s_max = 0.715_f64;
            let (ep, _) = end_ctx
                .probe_ray(
                    super::EscapeRay {
                        anchor_x: 0.0,
                        anchor_z: 0.0,
                        dir_x: 1.0,
                        dir_z: 0.0,
                        dir_y: 0.0,
                        s_init: 0.6,
                        s_max: exact_s_max,
                    },
                    &end_obs,
                    &[],
                    None,
                    &mut blk,
                )
                .unwrap()
                .expect("probe_ray must clamp s_next > ray.s_max to probe exact ray.s_max");
            assert!(end_obs[0].push_out_xz(ep, 0.30).is_none());
            assert!(
                (ep.x - 0.715).abs() < 1e-4,
                "expected clamped exact s_max=0.715, got {ep:?}"
            );
        }

        // 11. Pass 2 P1 #6 / P2 #6 regression: near-`MAX_MULTI_ESCAPE_DIST` (`2.60 m <= 2.75 m`)
        //     indexed vs direct bit-exact parity with `radius = 2.0` and a non-active `r = 4.0`
        //     cylinder in an adjacent 8 m stripe cell (`cell_z = 1` vs `cur_pos` in `cell_z = 0`),
        //     plus proof that `sc_blk` genuinely altered the outcome vs running without `sc_blk`.
        {
            let big_floor = NavMesh::from_polys(
                vec![
                    Vec3::new(-200.0, 0.0, -200.0),
                    Vec3::new(-200.0, 0.0, 200.0),
                    Vec3::new(200.0, 0.0, 200.0),
                    Vec3::new(200.0, 0.0, -200.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let start_p = Vec3::new(8.2, 0.0, 2.2);
            let sc0 = ObstacleFootprint::from_pose(
                Vec3::new(8.6, 0.0, 6.2),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(3.0, 1.0, 3.0),
                true,
            );
            let sc1 = ObstacleFootprint::from_pose(
                Vec3::new(8.6, 0.0, -1.8),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(3.0, 1.0, 3.0),
                true,
            );
            // Adjacent-stripe `r = 4.0` blocker: clear at `start_p` (`6.09 > 6.0`) and at straight
            // exit `(5.6, 0, 2.2)` (`6.09 > 6.0`), yet blocks midpoint `(6.9, 0, 2.2)` (`5.95 < 6.0`).
            let sc_blk = ObstacleFootprint::from_pose(
                Vec3::new(6.9, 0.0, 8.15),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.0, 4.0),
                true,
            );
            assert!(sc_blk.push_out_xz(start_p, 2.0).is_none());
            assert!(sc_blk.push_out_xz(Vec3::new(5.6, 0.0, 2.2), 2.0).is_none());
            assert!(
                sc_blk
                    .blocked_interval_on_segment(start_p, Vec3::new(5.6, 0.0, 2.2), 2.0)
                    .is_some()
            );

            let without_blk = [sc0, sc1];
            let direct_list = [sc0, sc1, sc_blk];
            let mut indexed_list = Vec::with_capacity(70);
            indexed_list.extend_from_slice(&direct_list);
            for i in 0..64 {
                indexed_list.push(ObstacleFootprint::from_pose(
                    Vec3::new(
                        -180.0 + ((i % 16) as f32) * 8.0,
                        0.0,
                        -180.0 + ((i / 16) as f32) * 16.0,
                    ),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                ));
            }
            let cands_no_blk = super::Obstacles::new(&without_blk, [2.0; 4]);
            let cands_dir = super::Obstacles::new(&direct_list, [2.0; 4]);
            let cands_idx = super::Obstacles::new(&indexed_list, [2.0; 4]);
            assert!(!cands_dir.is_indexed());
            assert!(cands_idx.is_indexed());

            let run_escape = |cands: &super::Obstacles<'_>| -> Option<Vec3> {
                let ctx = super::MultiEscapeCtx {
                    mesh: &big_floor,
                    cur_np: Some(NavPoint {
                        pos: start_p,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos: start_p,
                    radius: 2.0,
                    area_mask: 1,
                    candidates: cands.unfiltered(),
                    snap_to_surface: true,
                };
                super::try_multi_obstacle_escape(&ctx, &[sc0, sc1], 0.98)
                    .unwrap()
                    .map(|(p, _)| p)
            };
            let out_no_blk = run_escape(&cands_no_blk);
            let out_dir = run_escape(&cands_dir);
            let out_idx = run_escape(&cands_idx);
            assert!(
                out_no_blk.is_some(),
                "without sc_blk the straight -X escape at ~2.60 m must succeed"
            );
            assert_ne!(
                out_dir.map(|v| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits())),
                out_no_blk.map(|v| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits())),
                "adjacent-stripe sc_blk must genuinely alter the escape outcome"
            );
            assert_eq!(
                out_idx.map(|v| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits())),
                out_dir.map(|v| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits())),
                "near-2.75m r=4.0 adjacent-stripe indexed vs direct parity must be bit-exact"
            );
            if let Some(p) = out_dir {
                assert!(sc_blk.push_out_xz(p, 2.0).is_none());
                assert!(
                    sc_blk
                        .blocked_interval_on_segment(start_p, p, 2.0)
                        .is_none()
                );
            }
        }

        // 12. Pass 3 P1 #1a regressions: piecewise-linear multi-polygon non-coplanar ramps
        //     without 3D chord collapse: (12a) steep-to-flat ramp + distant blocker `rc2`,
        //     (12b) up-then-down crest/peak, (12c) descending-leg active re-entry window.
        {
            // 12a: Steep Poly 0 (`x in [-1, 0.1]`, `y = 2.5 + 1.0 * x`) + flat Poly 1 (`x in
            //      [0.1, 5.0]`, `y = 2.6`), `rc0/rc1` clear vertically at `x = 0.05` (`y = 2.55`),
            //      `rc2` blocks flat Poly 1 at `x = 1.5`.
            let steep_flat = NavMesh::from_polys(
                vec![
                    Vec3::new(-1.0, 1.5, -5.0),
                    Vec3::new(-1.0, 1.5, 5.0),
                    Vec3::new(0.1, 2.6, 5.0),
                    Vec3::new(0.1, 2.6, -5.0),
                    Vec3::new(5.0, 2.6, 5.0),
                    Vec3::new(5.0, 2.6, -5.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let sf_c0 = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 1.05, 3.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.0, 4.0),
                true,
            );
            let sf_c1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 1.05, -3.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.0, 4.0),
                true,
            );
            let sf_c2 = ObstacleFootprint::from_pose(
                Vec3::new(1.5, 2.6, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            let sf_start = Vec3::new(0.0, 2.5, 0.0);
            assert!(sf_c0.push_out_xz(sf_start, 0.3).is_some());
            assert!(sf_c1.push_out_xz(sf_start, 0.3).is_some());
            assert!(sf_c2.push_out_xz(sf_start, 0.3).is_none());
            let sf_obs = [sf_c0, sf_c1, sf_c2];
            let sf_cands = super::Obstacles::new(&sf_obs, [0.3]);
            let sf_ctx = super::MultiEscapeCtx {
                mesh: &steep_flat,
                cur_np: Some(NavPoint {
                    pos: sf_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: sf_start,
                radius: 0.3,
                area_mask: 1,
                candidates: sf_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (sf_esc, sf_np) = super::try_multi_obstacle_escape(&sf_ctx, &[sf_c0, sf_c1], 0.8)
                .unwrap()
                .expect("steep-to-flat ramp must exit on Poly 0 before rc2");
            assert_eq!(sf_np.unwrap().poly, 0);
            assert!(
                sf_esc.x > 0.049 && sf_esc.x < 0.10,
                "expected vertical exit near x=0.05 on steep Poly 0, got {sf_esc:?}"
            );
            for (i, o) in sf_obs.iter().enumerate() {
                assert!(o.push_out_xz(sf_esc, 0.3).is_none(), "sf obs[{i}] overlap");
            }

            // 12b: Up-then-down crest (`[-1, 0.5]` slope +1.0 up to `y = 3.0`, `[0.5, 3.0]` slope
            //      -0.2222 back down to `y = 2.4445`): 3D chord `(0, 2.5) -> (2.75, 2.5)` never
            //      exceeds `y_hi_band = 2.7`, yet the crest on Poly 0 clears at `x = 0.20`.
            let crest = NavMesh::from_polys(
                vec![
                    Vec3::new(-1.0, 1.5, -5.0),
                    Vec3::new(-1.0, 1.5, 5.0),
                    Vec3::new(0.5, 3.0, 5.0),
                    Vec3::new(0.5, 3.0, -5.0),
                    Vec3::new(3.0, 2.4445, 5.0),
                    Vec3::new(3.0, 2.4445, -5.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let cr_c0 = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 1.2, 2.8),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.0, 4.0),
                true,
            );
            let cr_c1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 1.2, -2.8),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.0, 4.0),
                true,
            );
            let cr_obs = [cr_c0, cr_c1];
            let cr_cands = super::Obstacles::new(&cr_obs, [0.3]);
            let cr_ctx = super::MultiEscapeCtx {
                mesh: &crest,
                cur_np: Some(NavPoint {
                    pos: sf_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: sf_start,
                radius: 0.3,
                area_mask: 1,
                candidates: cr_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (cr_esc, cr_np) = super::try_multi_obstacle_escape(&cr_ctx, &cr_obs, 1.4)
                .unwrap()
                .expect("up-then-down crest must exit on clear Poly 0 crest");
            assert_eq!(cr_np.unwrap().poly, 0);
            assert!(
                cr_esc.x > 0.199 && cr_esc.x <= 0.50 && cr_esc.y > 2.7,
                "expected clear crest landing on Poly 0, got {cr_esc:?}"
            );

            // 12c: Descending-leg active re-entry window: Poly 0 rises `y = 2.5 -> 3.0` over
            //      `x in [0, 0.5]` (clears `re_c0` vertically at `y = 2.7`, while `re_c1` reaches
            //      `x = 0.65` horizontally and `y = 3.5` vertically); Poly 1 descends `y = 3.0 ->
            //      1.8` over `x in [0.5, 2.0]` (clears `re_c1` at `x = 0.65` while `y = 2.88 >
            //      2.7`, then re-enters `re_c0` at `x = 0.875` where `y = 2.7`).
            let desc_crest = NavMesh::from_polys(
                vec![
                    Vec3::new(-1.0, 1.5, -5.0),
                    Vec3::new(-1.0, 1.5, 5.0),
                    Vec3::new(0.5, 3.0, 5.0),
                    Vec3::new(0.5, 3.0, -5.0),
                    Vec3::new(2.0, 1.8, 5.0),
                    Vec3::new(2.0, 1.8, -5.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let re_c0 = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 1.2, 2.8),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(4.0, 1.0, 4.0),
                true,
            );
            let re_c1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.35, 2.0, -0.30),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.75, 1.0, 0.75),
                true,
            );
            assert!(re_c0.push_out_xz(sf_start, 0.3).is_some());
            assert!(re_c1.push_out_xz(sf_start, 0.3).is_some());
            let re_obs = [re_c0, re_c1];
            let re_cands = super::Obstacles::new(&re_obs, [0.3]);
            let re_ctx = super::MultiEscapeCtx {
                mesh: &desc_crest,
                cur_np: Some(NavPoint {
                    pos: sf_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: sf_start,
                radius: 0.3,
                area_mask: 1,
                candidates: re_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (re_esc, re_np) = super::try_multi_obstacle_escape(&re_ctx, &re_obs, 0.7)
                .unwrap()
                .expect("must find clear window on descending leg before re_c0 re-enters");
            assert_eq!(re_np.unwrap().poly, 1);
            assert!(re_c0.push_out_xz(re_esc, 0.3).is_none());
            assert!(re_c1.push_out_xz(re_esc, 0.3).is_none());
            assert!(
                re_esc.x > 0.60 && re_esc.x < 0.88 && re_esc.y > 2.7,
                "expected clear window on Poly 1 before y drops to 2.7, got {re_esc:?}"
            );
        }

        // 13. Pass 3 P1 #1b regression: `validate_candidate` checks per-polygon surface legs
        //     rather than a single 3D chord `(cur_pos -> landed_pos)`, rejecting a candidate on
        //     Poly 1 whose intermediate crest leg hits a vertically bounded clear obstacle even
        //     when the straight 3D chord passes underneath it.
        {
            let hump = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 2.5, -3.0),
                    Vec3::new(0.0, 2.5, 3.0),
                    Vec3::new(0.5, 3.6, 3.0),
                    Vec3::new(0.5, 3.6, -3.0),
                    Vec3::new(1.0, 2.5, 3.0),
                    Vec3::new(1.0, 2.5, -3.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let h_start = Vec3::new(0.0, hump.poly_surface_y(0, 0.0, 0.0), 0.0);
            let h_target = Vec3::new(1.0, hump.poly_surface_y(1, 1.0, 0.0), 0.0);
            // Crest obstacle at `y = 3.6`, `hy = 0.1` (`y_band = [3.0, 4.2]`): straight 3D chord
            // between `h_start` and `h_target` stays below `y = 3.0`, yet surface crest hits `3.6`.
            let crest_blk = ObstacleFootprint::from_pose(
                Vec3::new(0.5, 3.6, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.15, 0.1, 0.15),
                true,
            );
            assert!(
                crest_blk
                    .blocked_interval_on_segment(h_start, h_target, 0.3)
                    .is_none(),
                "3D chord must pass underneath crest_blk so only surface-leg checking catches it"
            );
            assert!(crest_blk.push_out_xz(h_start, 0.3).is_none());
            assert!(crest_blk.push_out_xz(h_target, 0.3).is_none());
            let h_obs = [crest_blk];
            let h_cands = super::Obstacles::new(&h_obs, [0.3]);
            let h_ctx = super::MultiEscapeCtx {
                mesh: &hump,
                cur_np: Some(NavPoint {
                    pos: h_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: h_start,
                radius: 0.3,
                area_mask: 1,
                candidates: h_cands.unfiltered(),
                snap_to_surface: true,
            };
            match h_ctx.validate_candidate(h_target, &[], &[], None).unwrap() {
                super::MultiCandCheck::Blocked {
                    first_new_blocker, ..
                } => {
                    assert!(
                        first_new_blocker
                            .is_some_and(|b| super::same_obstacle_footprint(&b, &crest_blk)),
                        "crest_blk must be reported as first_new_blocker"
                    );
                }
                super::MultiCandCheck::Clear(p, _) => {
                    panic!("validate_candidate tunneled under crest_blk to {p:?}");
                }
                super::MultiCandCheck::OffSurface => {
                    panic!("h_target on connected Poly 1 must not be OffSurface");
                }
            }
        }

        // 14. Pass 3 P1 #2 regressions: strictly clear blockers must use supporting tangent rays
        //     instead of 180° half-planes that falsely close an open escape cone:
        //     (14a) cylinder clear blocker `C2(-0.45, 0.0, r=0.1)` behind `C0(0.6, 0.05)` +
        //           `C1(0.6, -0.05)`;
        //     (14b) rotated `Box` clear blocker behind `C0/C1` where ±90° grazing rays lie outside
        //           `C0/C1`'s open cone so exact OBB corner tangents must fire;
        //     (14c) deep embed (`max_pen = 1.5 m`) with distant clear `recent_pushed` obstacle.
        {
            let p2_c0 = ObstacleFootprint::from_pose(
                Vec3::new(0.6, 0.0, 0.05),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            let p2_c1 = ObstacleFootprint::from_pose(
                Vec3::new(0.6, 0.0, -0.05),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            let p2_c2 = ObstacleFootprint::from_pose(
                Vec3::new(-0.45, 0.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.1, 1.0, 0.1),
                true,
            );
            assert!(p2_c0.push_out_xz(Vec3::ZERO, 0.3).is_some());
            assert!(p2_c1.push_out_xz(Vec3::ZERO, 0.3).is_some());
            assert!(p2_c2.push_out_xz(Vec3::ZERO, 0.3).is_none());

            // 14a direct + full `push_out_obstacles_on_surface`.
            let p2_obs = [p2_c0, p2_c1, p2_c2];
            let p2_cands = super::Obstacles::new(&p2_obs, [0.3]);
            let p2_ctx = super::MultiEscapeCtx {
                mesh: &floor,
                cur_np: Some(NavPoint {
                    pos: Vec3::ZERO,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: Vec3::ZERO,
                radius: 0.3,
                area_mask: 1,
                candidates: p2_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (esc_a, _) = super::try_multi_obstacle_escape(&p2_ctx, &p2_obs, 0.2)
                .unwrap()
                .expect("clear blocker C2 must not falsely close C0/C1 open cone");
            for (i, o) in p2_obs.iter().enumerate() {
                assert!(o.push_out_xz(esc_a, 0.3).is_none(), "14a obs[{i}] overlap");
            }
            assert!(
                p2_c2
                    .blocked_interval_on_segment(Vec3::ZERO, esc_a, 0.3)
                    .is_none(),
                "14a must not tunnel through clear blocker C2"
            );
            let (po_a, _) = super::push_out_obstacles_on_surface(
                &floor,
                Some(NavPoint {
                    pos: Vec3::ZERO,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                Vec3::ZERO,
                0.3,
                1,
                &p2_cands,
                true,
            )
            .unwrap();
            for (i, o) in p2_obs.iter().enumerate() {
                assert!(
                    o.push_out_xz(po_a, 0.3).is_none(),
                    "14a push_out residual overlap obs[{i}] at {po_a:?}"
                );
            }

            // 14b: Both axis-aligned (`yaw = 0.0`, where `±90°` grazing rays `(0, ±1)` have
            //      negative dot `-0.083` against `C0`/`C1` so ONLY 4-corner OBB tangents can
            //      succeed) and rotated (`yaw = 0.3`) `Box` clear blockers at `(-0.48, 0.0)`.
            for (label, yaw) in [("axis_aligned_box", 0.0_f32), ("rotated_box", 0.3_f32)] {
                let p2_box = ObstacleFootprint::from_pose(
                    Vec3::new(-0.48, 0.0, 0.0),
                    scrim_math::spatial::quat_from_rotation_y(yaw),
                    ObstacleShape::Box,
                    Vec3::new(0.1, 1.0, 0.1),
                    true,
                );
                assert!(p2_box.push_out_xz(Vec3::ZERO, 0.3).is_none(), "{label}");
                let p2b_obs = [p2_c0, p2_c1, p2_box];
                let p2b_cands = super::Obstacles::new(&p2b_obs, [0.3]);
                let p2b_ctx = super::MultiEscapeCtx {
                    mesh: &floor,
                    cur_np: Some(NavPoint {
                        pos: Vec3::ZERO,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos: Vec3::ZERO,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: p2b_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_b, _) = super::try_multi_obstacle_escape(&p2b_ctx, &[p2_c0, p2_c1], 0.2)
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("14b ({label}): Box clear blocker must escape via corner tangents")
                    });
                for (i, o) in p2b_obs.iter().enumerate() {
                    assert!(
                        o.push_out_xz(esc_b, 0.3).is_none(),
                        "14b ({label}) obs[{i}] overlap"
                    );
                }
                assert!(
                    p2_box
                        .blocked_interval_on_segment(Vec3::ZERO, esc_b, 0.3)
                        .is_none(),
                    "14b ({label}) must not tunnel through Box clear blocker"
                );
            }

            // 14c: Deep embed (`max_pen ≈ 1.5 m`) with distant clear obstacle `~2.2 m` away that
            //      an oversized `touch_margin = 2 * max_pen` would have pulled into `active`.
            let deep_c0 = ObstacleFootprint::from_pose(
                Vec3::new(0.6, 0.0, 0.1),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.8, 1.0, 1.8),
                true,
            );
            let deep_c1 = ObstacleFootprint::from_pose(
                Vec3::new(0.6, 0.0, -0.1),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.8, 1.0, 1.8),
                true,
            );
            let far_clear = ObstacleFootprint::from_pose(
                Vec3::new(-2.8, 0.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.3, 1.0, 0.3),
                true,
            );
            assert!(far_clear.push_out_xz(Vec3::ZERO, 0.3).is_none());
            let deep_obs = [deep_c0, deep_c1, far_clear];
            let deep_cands = super::Obstacles::new(&deep_obs, [0.3]);
            let deep_ctx = super::MultiEscapeCtx {
                mesh: &floor,
                cur_np: Some(NavPoint {
                    pos: Vec3::ZERO,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: Vec3::ZERO,
                radius: 0.3,
                area_mask: 1,
                candidates: deep_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (esc_c, _) = super::try_multi_obstacle_escape(&deep_ctx, &deep_obs, 1.5)
                .unwrap()
                .expect("distant clear obstacle must not close deep-embed escape cone");
            for (i, o) in deep_obs.iter().enumerate() {
                assert!(o.push_out_xz(esc_c, 0.3).is_none(), "14c obs[{i}] overlap");
            }
            assert!(
                far_clear
                    .blocked_interval_on_segment(Vec3::ZERO, esc_c, 0.3)
                    .is_none()
            );
        }

        // 15. Direct Section 3 wall-assisted escape test: wall `z <= 0.0` with two rotated boxes
        //     whose open-cone bisector points strictly off the wall (`+Z`, failing Section 1) and
        //     with zero cylinder-cylinder corners (bypassing Section 2), so ONLY Section 3 escapes
        //     along `z = 0.0` to `x <= -0.50`.
        {
            let wall_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(-9.0, 0.0, -7.0),
                    Vec3::new(-9.0, 0.0, 0.0),
                    Vec3::new(9.0, 0.0, 0.0),
                    Vec3::new(9.0, 0.0, -7.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let wb0 = ObstacleFootprint::from_pose(
                Vec3::new(-0.18, 0.0, 0.7332121),
                scrim_math::spatial::quat_from_rotation_y(0.41151684),
                ObstacleShape::Box,
                Vec3::new(2.0, 1.0, 0.5),
                true,
            );
            let wb1 = ObstacleFootprint::from_pose(
                Vec3::new(-0.036, 0.0, -0.7974359),
                scrim_math::spatial::quat_from_rotation_y(-0.0800856),
                ObstacleShape::Box,
                Vec3::new(2.0, 1.0, 0.5),
                true,
            );
            let w_pos = Vec3::new(-0.2338, 0.0, -0.015);
            let wb0_pen = wb0.push_out_xz(w_pos, 0.3).expect("wb0 overlaps w_pos").1;
            let wb1_pen = wb1.push_out_xz(w_pos, 0.3).expect("wb1 overlaps w_pos").1;
            let max_w_pen = dmath::max(wb0_pen, wb1_pen);
            let n0 = wb0
                .outward_normal_xz_f64(w_pos.x as f64, w_pos.z as f64)
                .unwrap();
            let n1 = wb1
                .outward_normal_xz_f64(w_pos.x as f64, w_pos.z as f64)
                .unwrap();
            let (bis, _) = super::escape_cone_bisector_f64(&[n0, n1]).unwrap();
            assert!(
                bis[1] > 0.1,
                "bisector must point strictly off wall z<=0.0 so Section 1 fails, got {bis:?}"
            );
            let w_obs = [wb0, wb1];
            let w_cands = super::Obstacles::new(&w_obs, [0.3]);
            let w_ctx = super::MultiEscapeCtx {
                mesh: &wall_mesh,
                cur_np: Some(NavPoint {
                    pos: w_pos,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: w_pos,
                radius: 0.3,
                area_mask: 1,
                candidates: w_cands.unfiltered(),
                snap_to_surface: true,
            };
            let (w_esc, _) = super::try_multi_obstacle_escape(&w_ctx, &w_obs, max_w_pen)
                .unwrap()
                .expect("Section 3 wall-assisted escape must clear both rotated boxes along z=0.0");
            assert!(wb0.push_out_xz(w_esc, 0.3).is_none());
            assert!(wb1.push_out_xz(w_esc, 0.3).is_none());
            assert!(
                w_esc.z <= 0.0 && w_esc.z >= -1e-4 && w_esc.x <= -0.499,
                "expected wall-tangent landing on z=0.0 at x<=-0.50, got {w_esc:?}"
            );
        }

        // 16. Pass 3 P1 #1 + P2 #3 regressions: mixed-magnitude `(1.0, 0.0, 99_970.0)` where
        //     `ULP(z) = 0.0078125 m` (`8 * ULP(z) = 0.0625 m`, `4 * ULP(z) = 0.03125 m`) must NOT
        //     promote a strictly clear fine-axis blocker `C2` (`0.05 m` or `0.02 m` clear along X)
        //     into `active` or collapse its tangent rays to `±90°`.
        {
            let bx = 1.0_f32;
            let bz = 99_970.0_f32;
            let mm_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(bx - 20.0, 0.0, bz - 20.0),
                    Vec3::new(bx - 20.0, 0.0, bz + 20.0),
                    Vec3::new(bx + 20.0, 0.0, bz + 20.0),
                    Vec3::new(bx + 20.0, 0.0, bz - 20.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let cur_pos = Vec3::new(bx, 0.0, bz);
            let mc0 = ObstacleFootprint::from_pose(
                Vec3::new(bx + 0.6, 0.0, bz + 0.05),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            let mc1 = ObstacleFootprint::from_pose(
                Vec3::new(bx + 0.6, 0.0, bz - 0.05),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.5, 1.0, 0.5),
                true,
            );
            for (label, c2_x) in [("clear_5cm", 0.45_f32), ("clear_2cm", 0.48_f32)] {
                let mc2 = ObstacleFootprint::from_pose(
                    Vec3::new(c2_x, 0.0, bz),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                assert!(mc0.push_out_xz(cur_pos, 0.3).is_some(), "{label}");
                assert!(mc1.push_out_xz(cur_pos, 0.3).is_some(), "{label}");
                assert!(mc2.push_out_xz(cur_pos, 0.3).is_none(), "{label}");
                let obs = [mc0, mc1, mc2];
                let cands = super::Obstacles::new(&obs, [0.3]);
                let ctx = super::MultiEscapeCtx {
                    mesh: &mm_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: cands.unfiltered(),
                    snap_to_surface: true,
                };
                // Both when `mc2` is discovered in Round 0 (`&[mc0, mc1]`) AND when `mc2` is
                // passed in `initial_active` (`&obs`), `mc2` must stay in `clear_blockers` and
                // yield genuine supporting tangent rays.
                for (mode, init) in [("discovered", &[mc0, mc1][..]), ("initial", &obs[..])] {
                    let (esc, _) = super::try_multi_obstacle_escape(&ctx, init, 0.2)
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!("16 ({label}/{mode}): clear blocker at large z must escape")
                        });
                    for (i, o) in obs.iter().enumerate() {
                        assert!(
                            o.push_out_xz(esc, 0.3).is_none(),
                            "16 ({label}/{mode}) obs[{i}] overlap at {esc:?}"
                        );
                    }
                    assert!(
                        mc2.blocked_interval_on_segment(cur_pos, esc, 0.3).is_none(),
                        "16 ({label}/{mode}) tunneled through mc2 to {esc:?}"
                    );
                }
                // Full `push_out_obstacles_on_surface` path (where `mc2` enters `recent_pushed`).
                let (po, _) = super::push_out_obstacles_on_surface(
                    &mm_mesh,
                    Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    0.3,
                    1,
                    &cands,
                    true,
                )
                .unwrap();
                for (i, o) in obs.iter().enumerate() {
                    assert!(
                        o.push_out_xz(po, 0.3).is_none(),
                        "16 ({label}/push_out) obs[{i}] residual overlap at {po:?}"
                    );
                }
                // Sequential Passes 0..2 + multi-obstacle escape curve around `mc2`'s front arc
                // (`x > mc2.center.x`), so `po` must stay on the `+X` side rather than jumping
                // across `mc2`.
                assert!(
                    po.x > mc2.center.x,
                    "16 ({label}/push_out) must curve around mc2's front side without jumping across it: {po:?}"
                );
            }

            // 16b (Pass 4 P1 #1): Opposing strictly clear pair (`mc2`/`mc3` clear by `1.60 cm` at
            //     `z = 99_970` and `8e-5 m` at origin) passed in `initial_active` alongside
            //     overlapping `mc0`/`mc1` must NOT enter `active` and falsely close the `-X` cone.
            {
                let mc2_opp = ObstacleFootprint::from_pose(
                    Vec3::new(0.98, 0.0, bz + 0.515_625),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                let mc3_opp = ObstacleFootprint::from_pose(
                    Vec3::new(0.98, 0.0, bz - 0.515_625),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                assert!(mc2_opp.push_out_xz(cur_pos, 0.3).is_none());
                assert!(mc3_opp.push_out_xz(cur_pos, 0.3).is_none());
                let opp_obs = [mc0, mc1, mc2_opp, mc3_opp];
                let opp_cands = super::Obstacles::new(&opp_obs, [0.3]);
                let opp_ctx = super::MultiEscapeCtx {
                    mesh: &mm_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: opp_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_opp, _) = super::try_multi_obstacle_escape(&opp_ctx, &opp_obs, 0.2)
                    .unwrap()
                    .expect("16b (large_z): opposing 1.6 cm clear pair must not close open cone");
                for (i, o) in opp_obs.iter().enumerate() {
                    assert!(o.push_out_xz(esc_opp, 0.3).is_none(), "16b obs[{i}]");
                }
                assert!(
                    mc2_opp
                        .blocked_interval_on_segment(cur_pos, esc_opp, 0.3)
                        .is_none()
                        && mc3_opp
                            .blocked_interval_on_segment(cur_pos, esc_opp, 0.3)
                            .is_none()
                );

                // Origin variant (`8e-5 m` clear opposing pair).
                let o_c0 = ObstacleFootprint::from_pose(
                    Vec3::new(0.6, 0.0, 0.05),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let o_c1 = ObstacleFootprint::from_pose(
                    Vec3::new(0.6, 0.0, -0.05),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let o_c2 = ObstacleFootprint::from_pose(
                    Vec3::new(-0.02, 0.0, 0.500_08),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                let o_c3 = ObstacleFootprint::from_pose(
                    Vec3::new(-0.02, 0.0, -0.500_08),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                assert!(o_c2.push_out_xz(Vec3::ZERO, 0.3).is_none());
                assert!(o_c3.push_out_xz(Vec3::ZERO, 0.3).is_none());
                let orig_obs = [o_c0, o_c1, o_c2, o_c3];
                let orig_cands = super::Obstacles::new(&orig_obs, [0.3]);
                let orig_ctx = super::MultiEscapeCtx {
                    mesh: &floor,
                    cur_np: Some(NavPoint {
                        pos: Vec3::ZERO,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos: Vec3::ZERO,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: orig_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_orig, _) = super::try_multi_obstacle_escape(&orig_ctx, &orig_obs, 0.2)
                    .unwrap()
                    .expect("16b (origin): opposing 8e-5 m clear pair must not close open cone");
                for (i, o) in orig_obs.iter().enumerate() {
                    assert!(o.push_out_xz(esc_orig, 0.3).is_none(), "16b orig[{i}]");
                }

                // Single strictly overlapping obstacle (`n_active == 1`) with two opposing `< 1
                // ULP(z)` clear corridor cylinders ahead (`bz ± 0.5078125`, `r_infl = 0.50390625`,
                // `3.9 mm` clear on `z = bz` yet re-entered in 1 `ULP(z)`): direct-normal fallback
                // must clear straight through the open corridor without closing the cone.
                let sc0 = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 0.4, 0.0, bz),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let sc1 = ObstacleFootprint::from_pose(
                    Vec3::new(bx - 0.01, 0.0, bz + 0.507_812_5),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.203_906_25, 1.0, 0.203_906_25),
                    true,
                );
                let sc2 = ObstacleFootprint::from_pose(
                    Vec3::new(bx - 0.01, 0.0, bz - 0.507_812_5),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.203_906_25, 1.0, 0.203_906_25),
                    true,
                );
                assert!(sc0.push_out_xz(cur_pos, 0.3).is_some());
                assert!(sc1.push_out_xz(cur_pos, 0.3).is_none());
                assert!(sc2.push_out_xz(cur_pos, 0.3).is_none());
                assert!(super::is_one_ulp_grazing(&sc1, cur_pos, 0.3));
                assert!(super::is_one_ulp_grazing(&sc2, cur_pos, 0.3));
                let sc_obs = [sc0, sc1, sc2];
                let sc_cands = super::Obstacles::new(&sc_obs, [0.3]);
                let sc_ctx = super::MultiEscapeCtx {
                    mesh: &mm_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: sc_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_sc, _) = super::try_multi_obstacle_escape(&sc_ctx, &sc_obs, 0.4)
                    .unwrap()
                    .expect("16b (single-active corridor): sub-ULP opposing pair must not close open straight escape");
                for (i, o) in sc_obs.iter().enumerate() {
                    assert!(o.push_out_xz(esc_sc, 0.3).is_none(), "16b sc[{i}]");
                }
                assert!(
                    sc1.blocked_interval_on_segment(cur_pos, esc_sc, 0.3)
                        .is_none()
                );
                assert!(
                    sc2.blocked_interval_on_segment(cur_pos, esc_sc, 0.3)
                        .is_none()
                );

                // Pass 5 P1 #3: Slanted overlapping `Box` (`sn = (-0.8, +0.6)`) + opposing 1-ULP
                // clear `Cylinder` (`sc1` at `(bx - 0.01, 0, bz + 0.5078125)`) on wall `z >= bz`:
                // promoting `sc1` makes Section 1a point off-wall (`z < bz`) and blocks Section 3's
                // `(-1, 0)` tangent via `sc1`'s normal, so the constrained sole-active fallback
                // must recover the valid wall-tangent escape on `z = bz`.
                let wall_z_mesh = NavMesh::from_polys(
                    vec![
                        Vec3::new(bx - 10.0, 0.0, bz),
                        Vec3::new(bx - 10.0, 0.0, bz + 10.0),
                        Vec3::new(bx + 10.0, 0.0, bz + 10.0),
                        Vec3::new(bx + 10.0, 0.0, bz),
                    ],
                    &[PolyInput::new(vec![0, 1, 2, 3])],
                )
                .unwrap();
                // Rotate `+Z` axis `(sin yaw, cos yaw)` to `(-0.8, +0.6)` (`yaw = -atan2(0.8, 0.6)`):
                // box center offset along `-sn` by `hz + r - pen = 0.5 + 0.3 - 0.03 = 0.77`.
                let wb_yaw = -0.927_295_2_f32;
                let wb_box = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 0.8 * 0.77, 0.0, bz - 0.6 * 0.77),
                    scrim_math::spatial::quat_from_rotation_y(wb_yaw),
                    ObstacleShape::Box,
                    Vec3::new(2.0, 1.0, 0.5),
                    true,
                );
                let (wb_n, wb_p) = wb_box
                    .push_out_xz(cur_pos, 0.3)
                    .expect("16b P1#3: box must strictly overlap cur_pos");
                assert!(
                    wb_n.x < -0.7 && wb_n.z > 0.5 && wb_p > 0.01,
                    "16b P1#3: unexpected box push_out ({wb_n:?}, {wb_p})"
                );
                assert!(sc1.push_out_xz(cur_pos, 0.3).is_none());
                assert!(super::is_one_ulp_grazing(&sc1, cur_pos, 0.3));
                let w_obs = [wb_box, sc1];
                let w_cands = super::Obstacles::new(&w_obs, [0.3]);
                let w_ctx = super::MultiEscapeCtx {
                    mesh: &wall_z_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: w_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_w, _) = super::try_multi_obstacle_escape(&w_ctx, &w_obs, wb_p)
                    .unwrap()
                    .expect("16b (P1#3 wall-tangent): constrained sole-active fallback must escape along z = bz");
                assert!(
                    esc_w.z >= bz && (esc_w.z - bz).abs() <= 1e-4,
                    "16b (P1#3): expected wall landing on z = {bz}, got {esc_w:?}"
                );
                assert!(wb_box.push_out_xz(esc_w, 0.3).is_none());
                assert!(sc1.push_out_xz(esc_w, 0.3).is_none());
                assert!(
                    sc1.blocked_interval_on_segment(cur_pos, esc_w, 0.3)
                        .is_none()
                );
            }

            // 16c (Pass 4 P1 #2 + Pass 5 P1 #5): Tighter active cone (`mc0/mc1` at
            //     `bz ± 0.1484375`, `|n.z| ≈ 0.240`) with `2 cm` clear `mc2(0.48, 0.0, bz)`
            //     (fine-X), its 90°-rotated coarse-Z counterpart (exercising analytical
            //     cone-clamped tangent bisection), AND a far-X (`d = 2.0 m`) clear cylinder at
            //     large `z` whose tangency normal lies mostly along coarse `Z`.
            {
                let tc0 = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 0.6, 0.0, bz + 0.148_437_5),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let tc1 = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 0.6, 0.0, bz - 0.148_437_5),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let tc2 = ObstacleFootprint::from_pose(
                    Vec3::new(0.48, 0.0, bz),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                assert!(tc0.push_out_xz(cur_pos, 0.3).is_some());
                assert!(tc1.push_out_xz(cur_pos, 0.3).is_some());
                assert!(tc2.push_out_xz(cur_pos, 0.3).is_none());
                let t_obs = [tc0, tc1, tc2];
                let t_cands = super::Obstacles::new(&t_obs, [0.3]);
                let t_ctx = super::MultiEscapeCtx {
                    mesh: &mm_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: t_cands.unfiltered(),
                    snap_to_surface: true,
                };
                for (mode, init) in [("discovered", &[tc0, tc1][..]), ("initial", &t_obs[..])] {
                    let (esc_t, _) = super::try_multi_obstacle_escape(&t_ctx, init, 0.2)
                        .unwrap()
                        .unwrap_or_else(|| {
                            panic!("16c ({mode}): directional pad must preserve 2 cm tangent cone")
                        });
                    for (i, o) in t_obs.iter().enumerate() {
                        assert!(o.push_out_xz(esc_t, 0.3).is_none(), "16c ({mode}) obs[{i}]");
                    }
                    assert!(
                        tc2.blocked_interval_on_segment(cur_pos, esc_t, 0.3)
                            .is_none()
                    );
                }

                // 90°-rotated coarse-Z variant where `tangent_ray_pad` along `Z` (`~2 * ULP(z)`)
                // pushes the padded ray past `min_dot <= 1e-6`, proving analytical cone-clamped
                // tangent bisection keeps positive `Z` clearance inside the open cone.
                let rc0 = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 0.148_437_5, 0.0, bz + 0.6),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let rc1 = ObstacleFootprint::from_pose(
                    Vec3::new(bx - 0.148_437_5, 0.0, bz + 0.6),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    true,
                );
                let rc2 = ObstacleFootprint::from_pose(
                    Vec3::new(bx, 0.0, bz - 0.523_437_5),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                assert!(rc0.push_out_xz(cur_pos, 0.3).is_some());
                assert!(rc1.push_out_xz(cur_pos, 0.3).is_some());
                assert!(rc2.push_out_xz(cur_pos, 0.3).is_none());
                let r_obs = [rc0, rc1, rc2];
                let r_cands = super::Obstacles::new(&r_obs, [0.3]);
                let r_ctx = super::MultiEscapeCtx {
                    mesh: &mm_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: r_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_r, _) = super::try_multi_obstacle_escape(&r_ctx, &[rc0, rc1], 0.2)
                    .unwrap()
                    .expect(
                        "16c (coarse_z): cone-clamped tangent bisection must recover clear escape",
                    );
                for (i, o) in r_obs.iter().enumerate() {
                    assert!(o.push_out_xz(esc_r, 0.3).is_none(), "16c coarse_z[{i}]");
                }
                assert!(
                    rc2.blocked_interval_on_segment(cur_pos, esc_r, 0.3)
                        .is_none()
                );

                // Pass 5 P1 #5: Clear cylinder offset `2.0 m` along fine `X` (`(-1.0, 0, bz)`,
                // `r = 0.2`, `r_infl = 0.5`): at `cur_pos = (1.0, 0, bz)` its outward normal is
                // `(+1, 0)` (fine `X`), yet at the tangency point `T` its outward normal is
                // `(+0.25, ±0.96825)` (mostly coarse `Z`). Verify `tangent_ray_pad` uses the
                // tangency-point normal (`>= 2 * dir_ulp_at_T ≈ 0.0151 m`, not `1e-4 m`) and
                // escapes cleanly past a tight active wedge.
                let far_x_blk = ObstacleFootprint::from_pose(
                    Vec3::new(bx - 2.0, 0.0, bz),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.0, 0.2),
                    true,
                );
                let far_unpadded =
                    super::blocker_tangent_rays_f64(&far_x_blk, bx as f64, bz as f64, 0.3, 0.0);
                for ray in far_unpadded.into_iter().flatten() {
                    let pad = super::tangent_ray_pad(ray, cur_pos);
                    assert!(
                        pad > 0.014,
                        "16c (P1#5): tangency-normal pad must reflect coarse Z ULP (~0.0151 m), got {pad}"
                    );
                }
                // Active wedge overlapping `(1.0, 0, bz)` whose straight `-X` exit sits at
                // `x ≈ bx - 1.6866` (`d(far_x_blk) = 0.3134 < 0.5`, strictly inside `far_x_blk`),
                // forcing Round 2 Section 1b to detour via the tangency-normal-padded rays.
                let fx0 = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 1.6, 0.0, bz + 0.30),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(3.0, 1.0, 3.0),
                    true,
                );
                let fx1 = ObstacleFootprint::from_pose(
                    Vec3::new(bx + 1.6, 0.0, bz - 0.30),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(3.0, 1.0, 3.0),
                    true,
                );
                assert!(fx0.push_out_xz(cur_pos, 0.3).is_some());
                assert!(fx1.push_out_xz(cur_pos, 0.3).is_some());
                assert!(
                    far_x_blk
                        .blocked_interval_on_segment(cur_pos, Vec3::new(bx - 1.70, 0.0, bz), 0.3)
                        .is_some(),
                    "16c (P1#5 far_x): straight bisector exit must be blocked by far_x_blk"
                );
                let fx_obs = [fx0, fx1, far_x_blk];
                let fx_cands = super::Obstacles::new(&fx_obs, [0.3]);
                let fx_ctx = super::MultiEscapeCtx {
                    mesh: &mm_mesh,
                    cur_np: Some(NavPoint {
                        pos: cur_pos,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: fx_cands.unfiltered(),
                    snap_to_surface: true,
                };
                let (esc_fx, _) = super::try_multi_obstacle_escape(&fx_ctx, &[fx0, fx1], 1.68)
                    .unwrap()
                    .expect("16c (P1#5 far_x): tangency-normal padding must clear far-X blocker");
                assert!(
                    (esc_fx.z - bz).abs() > 0.2 && esc_fx.x < bx - 1.5,
                    "16c (P1#5 far_x): must detour around far_x_blk via padded Section 1b tangent, got {esc_fx:?}"
                );
                for (i, o) in fx_obs.iter().enumerate() {
                    assert!(o.push_out_xz(esc_fx, 0.3).is_none(), "16c far_x[{i}]");
                }
                assert!(
                    far_x_blk
                        .blocked_interval_on_segment(cur_pos, esc_fx, 0.3)
                        .is_none()
                );

                // Symmetric ULP at negative power of two (Pass 6 P2 #1) and zero-radius unpadded
                // circle tangent ray (Pass 6 P2 #5).
                assert_eq!(super::sym_ulp_f32(-65_536.0_f32), 0.007_812_5_f32);
                assert_eq!(
                    super::circle_tangent_rays_f64(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    [Some([1.0, 0.0]), Some([1.0, 0.0])]
                );
            }
        }

        // 17. Pass 3 P1 #2 regressions: `validate_candidate` must catch stepped-portal vertical
        //     riser obstacles even when `raycast_nav_checked` returns early with `hit_wall ==
        //     false` via `t_exit >= 1.0 - 1e-6` or `disp_len <= 1e-6`.
        {
            let stepped = NavMesh::from_raw_parts(
                vec![
                    Vec3::new(-2.0, 0.0, -2.0),
                    Vec3::new(-2.0, 0.0, 2.0),
                    Vec3::new(0.0, 0.0, 2.0),
                    Vec3::new(0.0, 0.0, -2.0),
                    Vec3::new(0.0, 2.0, -2.0),
                    Vec3::new(0.0, 2.0, 2.0),
                    Vec3::new(2.0, 2.0, 2.0),
                    Vec3::new(2.0, 2.0, -2.0),
                ],
                vec![
                    crate::mesh::RawPolySpec {
                        verts: vec![0, 1, 2, 3],
                        neighbors: vec![None, None, Some(1), None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![4, 5, 6, 7],
                        neighbors: vec![Some(0), None, None, None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                ],
                1,
            )
            .unwrap();
            let riser_obs = ObstacleFootprint::from_pose(
                Vec3::new(0.0, 1.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 0.0, 0.2),
                true,
            );
            let r_obs = [riser_obs];
            let r_cands = super::Obstacles::new(&r_obs, [0.3]);
            for (label, start, target) in [
                (
                    "t_exit_near_one",
                    Vec3::new(-1.0, 0.0, 0.0),
                    Vec3::new(5e-7, 2.0, 0.0),
                ),
                (
                    "disp_len_le_1e6",
                    Vec3::new(-1e-7, 0.0, 0.0),
                    Vec3::new(1e-7, 2.0, 0.0),
                ),
            ] {
                assert!(riser_obs.push_out_xz(start, 0.3).is_none(), "{label}");
                assert!(riser_obs.push_out_xz(target, 0.3).is_none(), "{label}");
                let ctx = super::MultiEscapeCtx {
                    mesh: &stepped,
                    cur_np: Some(NavPoint {
                        pos: start,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    cur_pos: start,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: r_cands.unfiltered(),
                    snap_to_surface: true,
                };
                match ctx.validate_candidate(target, &[], &[], None).unwrap() {
                    super::MultiCandCheck::Blocked {
                        first_new_blocker, ..
                    } => {
                        assert!(
                            first_new_blocker
                                .is_some_and(|b| super::same_obstacle_footprint(&b, &riser_obs)),
                            "17 ({label}): riser_obs must be reported as first_new_blocker"
                        );
                    }
                    super::MultiCandCheck::Clear(p, _) => {
                        panic!("17 ({label}): validate_candidate tunneled through riser to {p:?}");
                    }
                    super::MultiCandCheck::OffSurface => {
                        panic!("17 ({label}): connected stepped target must not be OffSurface");
                    }
                }
            }
        }

        // 18. Pass 4 P1 #3 regression: when `try_connected_surface_point` crosses a collinear
        //     portal onto a raised intermediate polygon (`y = 3.6`) into Poly 2 (`y = 2.5`) while
        //     `raycast_nav_checked` hits a wall on Poly 0 (`hit.hit_wall && hit.poly != np.poly`),
        //     `validate_candidate` MUST return `OffSurface` instead of collapsing the skipped
        //     raised crest into a 3D chord underneath `crest_obs`.
        {
            let bridge = NavMesh::from_raw_parts(
                vec![
                    // Poly 0 (`y = 2.5`): `[0, 0.5] x [-1, 0]` (edge 1 on `z = 0` -> Poly 1; edge 2
                    // on `x = 0.5` is a wall).
                    Vec3::new(0.0, 2.5, -1.0),
                    Vec3::new(0.0, 2.5, 0.0),
                    Vec3::new(0.5, 2.5, 0.0),
                    Vec3::new(0.5, 2.5, -1.0),
                    // Poly 1 (raised crest `y = 3.6`): `[0, 0.7] x [0, 1]` with split bottom
                    // portals `(0.7, 0) -> (0.5, 0)` (to Poly 2) and `(0.5, 0) -> (0, 0)` (to
                    // Poly 0), ending before `x = 0.9` so `b_target` lies exclusively in Poly 2.
                    Vec3::new(0.0, 3.6, 0.0),
                    Vec3::new(0.0, 3.6, 1.0),
                    Vec3::new(0.7, 3.6, 1.0),
                    Vec3::new(0.7, 3.6, 0.0),
                    Vec3::new(0.5, 3.6, 0.0),
                    // Poly 2 (`y = 2.5`): `[0.5, 1] x [-1, 0]` (edge 1 on `z = 0` from `0.5` to
                    // `0.7` -> Poly 1; edge 0 on `x = 0.5` is a wall).
                    Vec3::new(0.5, 2.5, -1.0),
                    Vec3::new(0.5, 2.5, 0.0),
                    Vec3::new(0.7, 2.5, 0.0),
                    Vec3::new(1.0, 2.5, 0.0),
                    Vec3::new(1.0, 2.5, -1.0),
                ],
                vec![
                    crate::mesh::RawPolySpec {
                        verts: vec![0, 1, 2, 3],
                        neighbors: vec![None, Some(1), None, None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![4, 5, 6, 7, 8],
                        neighbors: vec![None, None, None, Some(2), Some(0)],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![9, 10, 11, 12, 13],
                        neighbors: vec![None, Some(1), None, None, None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                ],
                1,
            )
            .unwrap();
            let b_start = Vec3::new(0.1, 2.5, 0.0);
            let b_target = Vec3::new(0.9, 2.5, 0.0);
            let start_np = NavPoint {
                pos: b_start,
                poly: 0,
                dist_sq: 0.0,
            };
            // Verify preconditions: `try_connected_surface_point` reaches Poly 2 across raised
            // Poly 1 via collinear portals on `z = 0`, while `raycast_nav_checked` stops with
            // `hit_wall == true, poly == 0 != 2`.
            let conn = super::try_connected_surface_point(&bridge, start_np, b_target, 1)
                .expect("try_connected_surface_point must reach Poly 2 via collinear portals");
            assert_eq!(conn.poly, 2);
            let (rc_hit, _) =
                crate::query::raycast_nav_checked(&bridge, start_np, b_target, 1, |_, _| false)
                    .unwrap();
            assert!(
                rc_hit.hit_wall && rc_hit.poly == 0,
                "raycast_nav_checked must stop at Poly 0 wall: {rc_hit:?}"
            );

            let crest_obs = ObstacleFootprint::from_pose(
                Vec3::new(0.55, 3.6, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.15, 0.1, 0.15),
                true,
            );
            assert!(
                crest_obs
                    .blocked_interval_on_segment(b_start, b_target, 0.3)
                    .is_none()
            );
            let b_obs = [crest_obs];
            let b_cands = super::Obstacles::new(&b_obs, [0.3]);
            let b_ctx = super::MultiEscapeCtx {
                mesh: &bridge,
                cur_np: Some(start_np),
                cur_pos: b_start,
                radius: 0.3,
                area_mask: 1,
                candidates: b_cands.unfiltered(),
                snap_to_surface: true,
            };
            assert!(
                matches!(
                    b_ctx.validate_candidate(b_target, &[], &[], None).unwrap(),
                    super::MultiCandCheck::OffSurface
                ),
                "validate_candidate must reject cross-poly hit_wall mismatch as OffSurface"
            );

            // 18b (Pass 5 P1 #1): 3-polygon raised-crest mesh where `raycast_nav_checked` returns
            //     `!hit.hit_wall && hit.poly == 0 != np.poly == 2` via BOTH `disp_len <= 1e-6` and
            //     `t_exit >= 1.0 - 1e-6`. Because Poly 0 shares no direct portal edge with Poly 2,
            //     `validate_candidate` MUST return `OffSurface` instead of skipping raised Poly 1.
            let crest3 = NavMesh::from_raw_parts(
                vec![
                    // Poly 0 (`y = 2.5`): `[-1, 0] x [-1, 1]`, edge 2 `(0, 1) -> (0, -1)` -> Poly 1.
                    Vec3::new(-1.0, 2.5, -1.0),
                    Vec3::new(-1.0, 2.5, 1.0),
                    Vec3::new(0.0, 2.5, 1.0),
                    Vec3::new(0.0, 2.5, -1.0),
                    // Poly 1 (`y = 3.6`, raised crest): `(0, 1), (0.5, 0), (0, -1)`, edge 0
                    // `(0, 1) -> (0.5, 0)` -> Poly 2, edge 2 `(0, -1) -> (0, 1)` -> Poly 0.
                    Vec3::new(0.0, 3.6, 1.0),
                    Vec3::new(0.5, 3.6, 0.0),
                    Vec3::new(0.0, 3.6, -1.0),
                    // Poly 2 (`y = 2.5`): `(0, 1), (1, 1), (0.5, 0)`, edge 2
                    // `(0.5, 0) -> (0, 1)` -> Poly 1.
                    Vec3::new(0.0, 2.5, 1.0),
                    Vec3::new(1.0, 2.5, 1.0),
                    Vec3::new(0.5, 2.5, 0.0),
                ],
                vec![
                    crate::mesh::RawPolySpec {
                        verts: vec![0, 1, 2, 3],
                        neighbors: vec![None, None, Some(1), None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![4, 5, 6],
                        neighbors: vec![Some(2), None, Some(0)],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![7, 8, 9],
                        neighbors: vec![None, None, Some(1)],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                ],
                1,
            )
            .unwrap();
            let z_near = 1.0_f32 - 5.960_464_5e-7_f32;
            let c3_target = Vec3::new(5e-7, 2.5, z_near);
            let c3_obs = [ObstacleFootprint::from_pose(
                Vec3::new(0.0, 3.6, 1.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.15, 0.1, 0.15),
                true,
            )];
            let c3_cands = super::Obstacles::new(&c3_obs, [0.3]);
            for (label, c3_start) in [
                ("disp_len_le_1e6", Vec3::new(-1e-7, 2.5, z_near)),
                ("t_exit_near_one", Vec3::new(-1.0, 2.5, z_near)),
            ] {
                let s_np = NavPoint {
                    pos: c3_start,
                    poly: 0,
                    dist_sq: 0.0,
                };
                let conn3 = super::try_connected_surface_point(&crest3, s_np, c3_target, 1)
                    .unwrap_or_else(|| {
                        panic!("18b ({label}): try_connected_surface_point must reach Poly 2")
                    });
                assert_eq!(conn3.poly, 2, "18b ({label})");
                let (rc3, _) =
                    crate::query::raycast_nav_checked(&crest3, s_np, c3_target, 1, |_, _| false)
                        .unwrap();
                assert!(
                    !rc3.hit_wall && rc3.poly == 0,
                    "18b ({label}): expected early !hit_wall on Poly 0, got {rc3:?}"
                );
                let c3_ctx = super::MultiEscapeCtx {
                    mesh: &crest3,
                    cur_np: Some(s_np),
                    cur_pos: c3_start,
                    radius: 0.3,
                    area_mask: 1,
                    candidates: c3_cands.unfiltered(),
                    snap_to_surface: true,
                };
                assert!(
                    matches!(
                        c3_ctx
                            .validate_candidate(c3_target, &[], &[], None)
                            .unwrap(),
                        super::MultiCandCheck::OffSurface
                    ),
                    "18b ({label}): validate_candidate must reject non-adjacent !hit_wall mismatch as OffSurface"
                );
            }
        }

        // 19. Pass 5 P1 #4 regressions: `probe_ray` with `anchor != cur_pos` (Sections 2 & 3)
        //     must NOT abort early on a non-active chord blocker at `s_init`, because advancing
        //     `s_cand` rotates `[cur_pos, cand]` clear of the grazing blocker.
        {
            // Section 2 off-anchor corner ray: `cur_pos = (0, 0)`, `corner = (-1, 0)`,
            // `cw = (0, +1)`, clear blocker at `(-0.5, -0.349)` (`r = 0.05`, `r_infl = 0.35`).
            let s2_blk = ObstacleFootprint::from_pose(
                Vec3::new(-0.5, 0.0, -0.349),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.05, 1.0, 0.05),
                true,
            );
            assert!(s2_blk.push_out_xz(Vec3::ZERO, 0.3).is_none());
            assert!(
                s2_blk
                    .blocked_interval_on_segment(Vec3::ZERO, Vec3::new(-1.0, 0.0, 0.0), 0.3)
                    .is_some()
            );
            let s2_obs = [s2_blk];
            let s2_cands = super::Obstacles::new(&s2_obs, [0.3]);
            let s2_ctx = super::MultiEscapeCtx {
                mesh: &floor,
                cur_np: Some(NavPoint {
                    pos: Vec3::ZERO,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: Vec3::ZERO,
                radius: 0.3,
                area_mask: 1,
                candidates: s2_cands.unfiltered(),
                snap_to_surface: true,
            };
            let mut rec2 = None;
            let (p2, _) = s2_ctx
                .probe_ray(
                    super::EscapeRay {
                        anchor_x: -1.0,
                        anchor_z: 0.0,
                        dir_x: 0.0,
                        dir_z: 1.0,
                        dir_y: 0.0,
                        s_init: 0.0,
                        s_max: 0.2,
                    },
                    &[],
                    &[],
                    None,
                    &mut rec2,
                )
                .unwrap()
                .expect("19 (Sec 2 off-anchor): probe_ray must advance past grazing chord blocker");
            assert!(s2_blk.push_out_xz(p2, 0.3).is_none());
            assert!(
                s2_blk
                    .blocked_interval_on_segment(Vec3::ZERO, p2, 0.3)
                    .is_none()
            );

            // Section 3 off-anchor wall ray: wall `z <= 0`, `cur_pos = (0, -0.0002)`,
            // `anchor = (0, 0)`, `dir = (-1, 0)`, clear blocker just outside the wall at
            // `(-0.4, +0.34988)` (`r_infl = 0.35`: blocks `s = 0.8` chord where `z = -0.00010`,
            // `dz = 0.34998 < 0.35`; clears `s = 1.6` chord where `z = -0.00015`, `dz = 0.35003`).
            let wall_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(-5.0, 0.0, -5.0),
                    Vec3::new(-5.0, 0.0, 0.0),
                    Vec3::new(5.0, 0.0, 0.0),
                    Vec3::new(5.0, 0.0, -5.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let w_cur = Vec3::new(0.0, 0.0, -0.000_2);
            let s3_blk = ObstacleFootprint::from_pose(
                Vec3::new(-0.4, 0.0, 0.349_88),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.05, 1.0, 0.05),
                true,
            );
            assert!(s3_blk.push_out_xz(w_cur, 0.3).is_none());
            assert!(
                s3_blk
                    .blocked_interval_on_segment(w_cur, Vec3::new(-0.8, 0.0, 0.0), 0.3)
                    .is_some()
            );
            let s3_obs = [s3_blk];
            let s3_cands = super::Obstacles::new(&s3_obs, [0.3]);
            let s3_ctx = super::MultiEscapeCtx {
                mesh: &wall_mesh,
                cur_np: Some(NavPoint {
                    pos: w_cur,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                cur_pos: w_cur,
                radius: 0.3,
                area_mask: 1,
                candidates: s3_cands.unfiltered(),
                snap_to_surface: true,
            };
            let mut rec3 = None;
            let (p3, _) = s3_ctx
                .probe_ray(
                    super::EscapeRay {
                        anchor_x: 0.0,
                        anchor_z: 0.0,
                        dir_x: -1.0,
                        dir_z: 0.0,
                        dir_y: 0.0,
                        s_init: 0.8,
                        s_max: 2.0,
                    },
                    &[],
                    &[],
                    Some(Vec3::Z),
                    &mut rec3,
                )
                .unwrap()
                .expect(
                    "19 (Sec 3 off-anchor): probe_ray must advance along wall past chord graze",
                );
            assert!(s3_blk.push_out_xz(p3, 0.3).is_none());
            assert!(s3_blk.blocked_interval_on_segment(w_cur, p3, 0.3).is_none());
        }
    }

    #[test]
    fn issue_347_stationary_barrier_bypass_unit_invariants() {
        use crate::{MAX_NAV_COORD, NavConfig, NavMesh, PolyInput};

        let dt = 1.0_f32 / 30.0;
        let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        let open_quad = NavMesh::from_polys(
            vec![
                p(-10.0, -10.0),
                p(-10.0, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let cfg = NavConfig::default();

        let make_work = |id: u32, pos: Vec3, radius: f32, pref_vel: Vec3, target: Option<Vec3>| {
            let mut ag = NavAgent::new(radius, 2.0);
            if let Some(t) = target {
                ag = ag.with_target(t);
                ag.status = NavAgentStatus::Moving;
                ag.path = vec![t];
                ag.waypoint_index = 0;
            }
            let old_agent = ag.clone();
            super::AgentWork {
                entity: Entity::new(id, 0),
                pos,
                old_pos: pos,
                nav_point: None,
                agent: ag,
                old_agent,
                steered_vel: pref_vel,
                pref_vel,
                unperturbed_vel: false,
            }
        };

        // 1. Single stationary peer never triggers barrier bypass.
        {
            let agents = vec![
                make_work(
                    1,
                    p(-2.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let res = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap();
            assert!(res.is_none(), "single peer must return None");
        }

        // 2. Passable 1.5 m gap between 2 peers returns None (not connected in BFS).
        {
            let agents = vec![
                make_work(
                    1,
                    p(-2.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.75), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.75), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let res = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap();
            assert!(res.is_none(), "1.5 m passable gap must return None");
        }

        // 3. Single-peer and multi-peer union-covered final targets return None; reachable side
        //    target `(0, 0.90)` beside `(0, ±0.40)` returns Some.
        for (r, tol, peer_z, tgt) in [
            (0.34_f32, 0.25_f32, 0.40_f32, p(0.0, 0.0)),
            (0.34, 0.25, 0.40, p(0.0, 0.4)),
            // Multi-peer union coverage (no single peer covers B(T, tol), union does):
            (0.40, 0.25, 0.60, p(0.0, 0.0)),
            (0.34, 0.25, 0.50, p(0.0, 0.0)),
            (0.34, 0.30, 0.40, p(0.0, 0.0)),
        ] {
            let mut w = make_work(1, p(-2.0, 0.0), r, Vec3::new(2.0, 0.0, 0.0), Some(tgt));
            w.agent.arrival_tolerance = tol;
            let agents = vec![
                w,
                make_work(2, p(0.0, -peer_z), r, Vec3::ZERO, None),
                make_work(3, p(0.0, peer_z), r, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let res = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap();
            assert!(
                res.is_none(),
                "union-occupied target (r={r}, tol={tol}, peer_z={peer_z}, tgt={tgt:?}) must return None"
            );
        }
        // Positive control: reachable target `(0, 0.90)` with `tol = 0.25` has clear arrival point `(0, 1.15)`.
        {
            let mut w = make_work(
                1,
                p(-2.0, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(0.0, 0.90)),
            );
            w.agent.arrival_tolerance = 0.25;
            let agents = vec![
                w,
                make_work(2, p(0.0, -0.40), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.40), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let res = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap();
            assert!(
                res.is_some(),
                "partially overlapping but reachable target (0, 0.90) must still bypass"
            );
        }

        // 4. `is_stationary_barrier_peer` rejects still-coasting `Idle`, `Stopping`, `Blocked`,
        //    and `Moving` agents with `pref_vel == ZERO` and non-zero horizontal `steered_vel`,
        //    while accepting resting peers and `max_speed == 0.0`.
        {
            for st in [
                NavAgentStatus::Idle,
                NavAgentStatus::Stopping,
                NavAgentStatus::Blocked,
                NavAgentStatus::Moving,
            ] {
                let mut coasting = make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None);
                coasting.agent.status = st;
                coasting.agent.max_speed = 5.0;
                coasting.steered_vel = Vec3::new(4.0, 0.0, 0.0);
                assert!(
                    !super::is_stationary_barrier_peer(&coasting),
                    "coasting {st:?} agent with steered_vel=(4,0,0) must NOT be stationary"
                );
            }
            let mut zero_speed_blocked = make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None);
            zero_speed_blocked.agent.status = NavAgentStatus::Blocked;
            zero_speed_blocked.agent.max_speed = 0.0;
            zero_speed_blocked.steered_vel = Vec3::new(2.0, 0.0, 0.0);
            assert!(super::is_stationary_barrier_peer(&zero_speed_blocked));

            let mut walker = make_work(
                1,
                p(-2.0, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(5.0, 0.0)),
            );
            walker.agent.status = NavAgentStatus::Stopping;
            let agents = vec![
                walker,
                make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.4), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            assert!(
                super::compute_stationary_barrier_bypass(
                    0,
                    &agents,
                    &flags,
                    &open_quad,
                    &[],
                    &cfg,
                    dt,
                )
                .unwrap()
                .is_none()
            );
        }

        // 5. Sealed wall-to-wall corridor emits exact discrete-Euler kinematic braking standoff
        //    (`v * dt <= front_clear`, exact `Vec3::ZERO` with canonical `+0.0` at/inside `0.08 m`).
        {
            let sealed = NavMesh::from_polys(
                vec![p(-6.0, -1.2), p(-6.0, 1.2), p(6.0, 1.2), p(6.0, -1.2)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            // At x = -0.76, min_front_edge = 0.76 - 0.34 = 0.42 <= r_i + 0.08 = 0.42 -> exact halt.
            let agents = vec![
                make_work(
                    1,
                    p(-0.76, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(4.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.75), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
                make_work(4, p(0.0, 0.75), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &sealed,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("sealed corridor close-range must emit braking standoff");
            assert_eq!(b.vel.to_array().map(f32::to_bits), [0u32, 0u32, 0u32]);
            assert_eq!(b.members, vec![1, 2, 3]);

            // Approaching from +X (`fwd = -X`, `front_clear = 0.0`) must canonicalize `-0.0` to `+0.0`.
            let agents_neg = vec![
                make_work(
                    1,
                    p(0.76, 0.0),
                    0.34,
                    Vec3::new(-2.0, 0.0, 0.0),
                    Some(p(-4.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.75), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
                make_work(4, p(0.0, 0.75), 0.34, Vec3::ZERO, None),
            ];
            let flags_neg: Vec<bool> = agents_neg
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_neg = super::compute_stationary_barrier_bypass(
                0,
                &agents_neg,
                &flags_neg,
                &sealed,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("sealed corridor -X halt");
            assert_eq!(b_neg.vel.to_array().map(f32::to_bits), [0u32, 0u32, 0u32]);

            // At `front_clear = 0.50 m` with `max_speed = 5.0, max_accel = 25.0`, verify discrete
            // stopping envelope `v^2/(2a) + v*dt <= front_clear` (`v * dt <= front_clear`).
            let mut fast = make_work(
                1,
                p(-1.26, 0.0),
                0.34,
                Vec3::new(5.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            );
            fast.agent.max_speed = 5.0;
            fast.agent.max_accel = 25.0;
            let agents_mid = vec![
                fast,
                make_work(2, p(0.0, -0.75), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
                make_work(4, p(0.0, 0.75), 0.34, Vec3::ZERO, None),
            ];
            let flags_mid: Vec<bool> = agents_mid
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_mid = super::compute_stationary_barrier_bypass(
                0,
                &agents_mid,
                &flags_mid,
                &sealed,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("sealed corridor mid-range braking");
            let front_clear_mid = (1.26_f32 - 0.34_f32) - (0.34_f32 + 0.08_f32);
            let v = b_mid.vel.x as f64;
            let stop_d = v * v / (2.0 * 25.0) + v * (dt as f64);
            assert!(
                v > 0.0 && v < 5.0 && stop_d <= f64::from(front_clear_mid),
                "discrete stopping envelope violated: v={v} stop_d={stop_d} fc={front_clear_mid}"
            );
        }

        // 6. Strict transitive spawn-order invariance across all 6 permutations of the adversarial
        //    `pos_end` / `neg_end` and `seed` triples.
        {
            let perms: [[usize; 3]; 6] = [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ];
            // 6a. `pos_end` and `neg_end` epsilon-chain triple: ext_pos = [1.0, 1.000008, 1.000016].
            for sign in [1.0_f32, -1.0_f32] {
                let triples = [
                    p(2.0, sign * 0.660_000),
                    p(1.0, sign * 0.660_008),
                    p(0.0, sign * 0.660_016),
                ];
                let mut baseline: Option<[u32; 3]> = None;
                for perm in perms {
                    let mut agents = vec![make_work(
                        1,
                        p(-2.0, 0.0),
                        0.34,
                        Vec3::new(2.0, 0.0, 0.0),
                        Some(p(5.0, 0.0)),
                    )];
                    // Also include a peer on the centerline so seed always hits this component.
                    agents.push(make_work(2, p(0.0, 0.0), 0.34, Vec3::ZERO, None));
                    for (k, &pi) in perm.iter().enumerate() {
                        agents.push(make_work(3 + k as u32, triples[pi], 0.34, Vec3::ZERO, None));
                    }
                    let flags: Vec<bool> = agents
                        .iter()
                        .map(super::is_stationary_barrier_peer)
                        .collect();
                    let vel = super::compute_stationary_barrier_bypass(
                        0,
                        &agents,
                        &flags,
                        &open_quad,
                        &[],
                        &cfg,
                        dt,
                    )
                    .unwrap()
                    .expect("triple barrier must bypass")
                    .vel
                    .to_array()
                    .map(f32::to_bits);
                    match baseline {
                        None => baseline = Some(vel),
                        Some(b) => assert_eq!(
                            vel, b,
                            "sign={sign} perm={perm:?} diverged on pos_end/neg_end"
                        ),
                    }
                }
            }

            // 6b. `seed` epsilon-chain triple: A (y=-1.4, paired), B (y=+1.4, isolated), C (y=-1.4, paired).
            let seed_specs = [
                (
                    Vec3::new(1.989_974_9, -1.4, 0.20),
                    Some(Vec3::new(1.989_974_9, -1.4, 0.40)),
                ),
                (Vec3::new(1.994_367_2, 1.4, 0.15), None),
                (
                    Vec3::new(1.997_498_9, -1.4, -0.10),
                    Some(Vec3::new(1.997_498_9, -1.4, -0.30)),
                ),
            ];
            let no_snap_cfg = NavConfig {
                snap_to_surface: false,
                ..NavConfig::default()
            };
            let mut seed_baseline: Option<Option<[u32; 3]>> = None;
            for perm in perms {
                let mut agents = vec![make_work(
                    1,
                    p(0.0, 0.0),
                    0.05,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                )];
                let mut next_id = 2u32;
                for &pi in &perm {
                    let (primary, buddy) = seed_specs[pi];
                    agents.push(make_work(next_id, primary, 0.05, Vec3::ZERO, None));
                    next_id += 1;
                    if let Some(bp) = buddy {
                        agents.push(make_work(next_id, bp, 0.05, Vec3::ZERO, None));
                        next_id += 1;
                    }
                }
                let flags: Vec<bool> = agents
                    .iter()
                    .map(super::is_stationary_barrier_peer)
                    .collect();
                let res = super::compute_stationary_barrier_bypass(
                    0,
                    &agents,
                    &flags,
                    &open_quad,
                    &[],
                    &no_snap_cfg,
                    dt,
                )
                .unwrap()
                .map(|b| b.vel.to_array().map(f32::to_bits));
                assert!(
                    res.is_some(),
                    "seed perm={perm:?} must non-vacuously select paired A"
                );
                match seed_baseline {
                    None => seed_baseline = Some(res),
                    Some(b) => assert_eq!(res, b, "seed perm={perm:?} diverged"),
                }
            }
        }

        // 7. Full-lane `segment_stationary_peer_blocked` catches non-member stationary peers on
        //    `[p_side, p_shoulder]`, `[p_shoulder_end, p_pass]`, and steep-ramp surface height.
        {
            // 7a. Non-member peer at `(-1.2, +1.26)` blocks `[p_side, p_shoulder]` on `+Z`, forcing `-Z`.
            let agents = vec![
                make_work(
                    1,
                    p(-3.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.4), 0.34, Vec3::ZERO, None),
                // Distance to (0, 0.4) is sqrt(1.44 + 0.7396) = 1.476 > 1.44 (non-member).
                make_work(4, p(-1.2, 1.26), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("must bypass around -Z when non-member blocks +Z approach lane");
            assert!(
                b.vel.z < 0.0,
                "non-member on [p_side, p_shoulder] must force -Z, got {:?}",
                b.vel
            );

            // 7b. Deep L-shaped barrier with non-member peer blocking `[p_shoulder_end, p_pass]`.
            let deep = vec![
                make_work(
                    1,
                    p(-3.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(6.0, 0.0)),
                ),
                make_work(2, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.5), 0.34, Vec3::ZERO, None),
                make_work(4, p(1.0, -0.4), 0.34, Vec3::ZERO, None),
                make_work(5, p(2.0, -0.4), 0.34, Vec3::ZERO, None),
                // Non-member at (1.8, 1.36): sits directly on `[p_shoulder_end, p_pass]` on +Z.
                make_work(6, p(1.8, 1.36), 0.34, Vec3::ZERO, None),
            ];
            let deep_flags: Vec<bool> =
                deep.iter().map(super::is_stationary_barrier_peer).collect();
            let b_deep = super::compute_stationary_barrier_bypass(
                0,
                &deep,
                &deep_flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("deep L-barrier must bypass via -Z when non-member blocks +Z exit flank");
            assert!(
                b_deep.vel.z < 0.0,
                "non-member on [p_shoulder_end, p_pass] must reject +Z and pick -Z, got {:?}",
                b_deep.vel
            );
        }

        // 8. Tiny radii (`r = 0.005`), heterogeneous radii (`r = 1.5` + `r = 0.34`), and wide-pad
        //    preference over wall-scraping `pad = 0.01`.
        {
            let tiny_agents = vec![
                make_work(
                    1,
                    p(-0.5, 0.0),
                    0.005,
                    Vec3::new(1.0, 0.0, 0.0),
                    Some(p(2.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.01), 0.005, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.01), 0.005, Vec3::ZERO, None),
            ];
            let tiny_flags: Vec<bool> = tiny_agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_tiny = super::compute_stationary_barrier_bypass(
                0,
                &tiny_agents,
                &tiny_flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("tiny-radius barrier must bypass cleanly");
            assert!(b_tiny.vel.z > 0.0 && b_tiny.vel.is_finite());

            let hetero = vec![
                make_work(
                    1,
                    p(-3.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, 1.2), 1.5, Vec3::ZERO, None),
                make_work(3, p(0.0, -0.7), 0.34, Vec3::ZERO, None),
            ];
            let hetero_flags: Vec<bool> = hetero
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_het = super::compute_stationary_barrier_bypass(
                0,
                &hetero,
                &hetero_flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("heterogeneous barrier must bypass");
            assert!(
                b_het.vel.z < 0.0,
                "heterogeneous barrier should pick shorter -Z side around smaller peer, got {:?}",
                b_het.vel
            );

            // Wide-open `-Z` (`pad = 0.18`) beats tight wall-scraping `+Z` (`z_max = 1.11`, `pad = 0.01`).
            let tight_pos_mesh = NavMesh::from_polys(
                vec![p(-8.0, -6.0), p(-8.0, 1.11), p(8.0, 1.11), p(8.0, -6.0)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let agents_pad = vec![
                make_work(
                    1,
                    p(-3.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.4), 0.34, Vec3::ZERO, None),
            ];
            let flags_pad: Vec<bool> = agents_pad
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_pad = super::compute_stationary_barrier_bypass(
                0,
                &agents_pad,
                &flags_pad,
                &tight_pos_mesh,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("should bypass via wide -Z instead of scraping +Z wall");
            assert!(
                b_pad.vel.z < 0.0,
                "wide pad=0.18 -Z lane must beat tight pad=0.01 +Z wall-scrape, got {:?}",
                b_pad.vel
            );
        }

        // 9. Steep 31° sloped ramp: bypasses even when `p_pass` rises above `max_vertical_snap`,
        //    AND surface-interpolated `y_at_t` catches a blocking peer at `Δy_from_walker > 1.5`
        //    while ignoring an upper-deck peer `> 1.5 m` above the ramp surface.
        {
            let ramp = NavMesh::from_polys(
                vec![
                    Vec3::new(-4.0, 0.0, -6.0),
                    Vec3::new(-4.0, 0.0, 6.0),
                    Vec3::new(4.0, 4.8, 6.0),
                    Vec3::new(4.0, 4.8, -6.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let tight_cfg = NavConfig {
                max_vertical_snap: 0.5,
                ..NavConfig::default()
            };
            // Open ramp: walker at (-2, 1.2, 0), peers at (0, 2.4, ±0.4), upper-deck peer at (0.6, 5.5, 1.26) ignored.
            let agents_open = vec![
                make_work(
                    1,
                    Vec3::new(-2.0, 1.2, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(Vec3::new(3.5, 4.5, 0.0)),
                ),
                make_work(2, Vec3::new(0.0, 2.4, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, Vec3::new(0.0, 2.4, 0.4), 0.34, Vec3::ZERO, None),
                make_work(4, Vec3::new(0.6, 5.5, 1.26), 0.34, Vec3::ZERO, None),
            ];
            let flags_open: Vec<bool> = agents_open
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_open = super::compute_stationary_barrier_bypass(
                0,
                &agents_open,
                &flags_open,
                &ramp,
                &[],
                &tight_cfg,
                dt,
            )
            .unwrap()
            .expect("sloped ramp bypass must not be rejected by flat-y max_vertical_snap");
            assert!(
                b_open.vel.z > 0.5,
                "upper-deck peer above ramp must be ignored so canonical +Z wins: {:?}",
                b_open.vel
            );

            // Blocking ramp-surface peer at `(0.6, 2.76, +1.26)` (`Δy_from_walker = 1.56 > 1.5`,
            // `Δy_from_ramp_surface = 0.0`): must reject `+Z` and route via `-Z`.
            let mut agents_blk = agents_open;
            agents_blk[3].pos = Vec3::new(0.6, 2.76, 1.26);
            agents_blk[3].old_pos = agents_blk[3].pos;
            let flags_blk: Vec<bool> = agents_blk
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_blk = super::compute_stationary_barrier_bypass(
                0,
                &agents_blk,
                &flags_blk,
                &ramp,
                &[],
                &tight_cfg,
                dt,
            )
            .unwrap()
            .expect("ramp-surface blocking peer on +Z must redirect to -Z");
            assert!(
                b_blk.vel.z < -0.5,
                "ramp-surface peer at Δy_from_walker=1.56 must block +Z and force -Z: {:?}",
                b_blk.vel
            );
        }

        // 10. World boundary `±MAX_NAV_COORD` is treated as a hard wall (never skewing rays).
        {
            let edge_z = MAX_NAV_COORD - 0.5;
            let no_snap_cfg = NavConfig {
                snap_to_surface: false,
                ..NavConfig::default()
            };
            let agents_edge = vec![
                make_work(
                    1,
                    p(-2.0, edge_z),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(4.0, edge_z)),
                ),
                make_work(2, p(0.0, edge_z - 0.4), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, edge_z + 0.4), 0.34, Vec3::ZERO, None),
            ];
            let flags_edge: Vec<bool> = agents_edge
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_edge = super::compute_stationary_barrier_bypass(
                0,
                &agents_edge,
                &flags_edge,
                &open_quad,
                &[],
                &no_snap_cfg,
                dt,
            )
            .unwrap()
            .expect("world boundary on +Z must redirect to -Z");
            assert!(
                b_edge.vel.z < 0.0,
                "+MAX_NAV_COORD boundary must reject +Z and pick -Z, got {:?}",
                b_edge.vel
            );
        }

        // 11. 2-polygon flat-to-ramp knee: piecewise-linear `barrier_segment_probe` catches a
        //     strictly non-member blocking peer sitting ON the flat floor at the knee
        //     `(-1.5, 0.0, 1.26)` (`dist_xz = 1.5587 > 1.44` from `(-0.2, 1.495, 0.4)`) even though
        //     the straight 3D endpoint chord passes `1.581 m > 1.5 m` above it, and ignores a peer
        //     floating `1.58 m` above the flat knee even though the straight 3D chord grazes it.
        {
            let knee_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(-8.0, 0.0, -6.0),
                    Vec3::new(-8.0, 0.0, 6.0),
                    Vec3::new(-1.5, 0.0, 6.0),
                    Vec3::new(-1.5, 0.0, -6.0),
                    Vec3::new(3.5, 5.75, 6.0),
                    Vec3::new(3.5, 5.75, -6.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let knee_cfg = NavConfig {
                neighbor_dist: 8.0,
                ..NavConfig::default()
            };
            let mut walker = make_work(
                1,
                Vec3::new(-6.0, 0.0, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(Vec3::new(2.5, 4.6, 0.0)),
            );
            walker.agent.avoidance_horizon = 4.0;
            // Strictly non-member peer ON the flat knee at `(-1.5, 0.0, 1.26)` blocks `+Z` -> `-Z`.
            let agents_knee_blk = vec![
                walker,
                make_work(2, Vec3::new(-0.2, 1.495, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, Vec3::new(-0.2, 1.495, 0.4), 0.34, Vec3::ZERO, None),
                make_work(4, Vec3::new(-1.5, 0.0, 1.26), 0.34, Vec3::ZERO, None),
            ];
            let flags_knee_blk: Vec<bool> = agents_knee_blk
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_blk = super::compute_stationary_barrier_bypass(
                0,
                &agents_knee_blk,
                &flags_knee_blk,
                &knee_mesh,
                &[],
                &knee_cfg,
                dt,
            )
            .unwrap()
            .expect("peer on flat knee must redirect to -Z");
            assert_eq!(
                b_blk.members,
                vec![1, 2],
                "knee peer must remain strictly outside BFS members"
            );
            assert!(
                b_blk.vel.z < -0.3,
                "piecewise-linear sub-segment probe must catch flat-knee peer at y=0, got {:?}",
                b_blk.vel
            );

            // Peer floating ABOVE the flat knee at `(-1.5, 1.58, 1.26)` (on the straight 3D chord
            // `y_chord ≈ 1.581`, but `1.58 m > 1.5 m` above the true flat floor `y = 0.0`):
            // must be ignored so canonical `+Z` stays open!
            let mut agents_knee_open = agents_knee_blk;
            agents_knee_open[3].pos = Vec3::new(-1.5, 1.58, 1.26);
            agents_knee_open[3].old_pos = agents_knee_open[3].pos;
            let flags_knee_open: Vec<bool> = agents_knee_open
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_open = super::compute_stationary_barrier_bypass(
                0,
                &agents_knee_open,
                &flags_knee_open,
                &knee_mesh,
                &[],
                &knee_cfg,
                dt,
            )
            .unwrap()
            .expect("off-surface peer above flat knee must leave +Z open");
            assert_eq!(
                b_open.members,
                vec![1, 2],
                "floating knee peer must remain strictly outside BFS members"
            );
            assert!(
                b_open.vel.z > 0.3,
                "off-surface peer above flat knee must NOT falsely block +Z, got {:?}",
                b_open.vel
            );
        }

        // 12. J-shaped flanking barrier arm (`members` checked on `leg1`) AND Step 6 diagonal
        //     `aim` shortcut validation against a corner member.
        {
            let agents_j = vec![
                make_work(
                    1,
                    p(-2.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.4), 0.34, Vec3::ZERO, None),
                // Long +Z flanking arm connected into the same barrier component:
                make_work(4, p(-0.7, 0.8), 0.34, Vec3::ZERO, None),
                make_work(5, p(-1.4, 0.8), 0.34, Vec3::ZERO, None),
                make_work(6, p(-2.1, 0.8), 0.34, Vec3::ZERO, None),
                // Short -Z corner member clear of leg1 (`x = -2.0`) and leg2 (`z = -1.76`),
                // but clipping the unguarded Step 6 diagonal `(-2.0, 0.0) -> (-0.86, -1.76)`.
                make_work(7, p(-1.1, -0.9), 0.34, Vec3::ZERO, None),
            ];
            let flags_j: Vec<bool> = agents_j
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_j = super::compute_stationary_barrier_bypass(
                0,
                &agents_j,
                &flags_j,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("J-shaped barrier must reject +Z flanking arm and bypass via -Z");
            assert_eq!(
                b_j.members.len(),
                6,
                "all 6 J-shaped peers must belong to the same connected barrier component"
            );
            assert!(
                b_j.vel.z < -1.9 && b_j.vel.x.abs() < 1e-4,
                "J-arm must reject +Z and Step 6 shortcut guard must drop to pure validated -Z leg1, got {:?}",
                b_j.vel
            );
        }

        // 13. Direct positive & negative unit tests for the 3-leg wall-hugging branch
        //     (`snp -> wall_np -> p_shoulder -> p_pass`) in a tight corridor `z ∈ [-0.95, 1.10]`
        //     with downward-tilted `fwd` where `p_side` hits the `+Z` wall and `diag_ok` clips `(0, 0.4)`.
        {
            let tight_corr = NavMesh::from_polys(
                vec![p(-6.0, -0.95), p(-6.0, 1.10), p(6.0, 1.10), p(6.0, -0.95)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let fwd_raw = Vec3::new(7.5, 0.0, -0.6).normalize();
            let make_base = || {
                vec![
                    make_work(1, p(-2.5, 0.35), 0.34, fwd_raw * 2.0, Some(p(5.0, -0.25))),
                    make_work(2, p(0.0, -0.40), 0.34, Vec3::ZERO, None),
                    make_work(3, p(0.0, 0.40), 0.34, Vec3::ZERO, None),
                ]
            };
            let base_agents = make_base();
            let base_flags: Vec<bool> = base_agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_wallhug = super::compute_stationary_barrier_bypass(
                0,
                &base_agents,
                &base_flags,
                &tight_corr,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("3-leg wall-hug lane must find open +Z corridor bypass");
            assert!(
                b_wallhug.vel.z > 0.5,
                "3-leg wall-hug branch must steer toward +Z wall, got {:?}",
                b_wallhug.vel
            );

            // Negative 1: stationary peer blocking `wall_np -> p_shoulder` at `(-1.3, 1.09)` must
            // reject the 3-leg wall-hug lane (resulting in sealed-corridor braking along `fwd`).
            let mut blk_mid = make_base();
            blk_mid.push(make_work(4, p(-1.3, 1.09), 0.34, Vec3::ZERO, None));
            let flags_mid: Vec<bool> = blk_mid
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_mid_blk = super::compute_stationary_barrier_bypass(
                0,
                &blk_mid,
                &flags_mid,
                &tight_corr,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("blocked wall-hug corridor must fall back to braking");
            assert_eq!(
                b_mid_blk.members,
                vec![1, 2],
                "Negative 1 blocker must remain strictly outside BFS members"
            );
            assert!(
                b_mid_blk.vel.z <= 0.0,
                "peer on wall_np -> p_shoulder must reject +Z wall-hug lane, got {:?}",
                b_mid_blk.vel
            );

            // Negative 2: extend barrier depth with trailing member `(1.2, -0.40)` so `p_pass`
            // reaches `x ≈ 1.99` while `p_shoulder` stays at `(0.055, 1.088)`; confirm positive
            // wall-hug control succeeds, then place strictly non-member blocking peer `(1.80, 0.95)`
            // (`dist` to `(1.2, -0.40)` is `1.477 > 1.44`, `1.75 m > 0.68 m` past `p_shoulder`,
            // strictly isolating `sh_np -> p_pass`) and verify rejection.
            let mut long_wallhug = make_base();
            long_wallhug.push(make_work(4, p(1.2, -0.40), 0.34, Vec3::ZERO, None));
            let flags_long: Vec<bool> = long_wallhug
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_long_ok = super::compute_stationary_barrier_bypass(
                0,
                &long_wallhug,
                &flags_long,
                &tight_corr,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("extended wall-hug corridor control must still bypass via +Z");
            assert_eq!(
                b_long_ok.members,
                vec![1, 2, 3],
                "extended wall-hug barrier must contain all 3 barrier members"
            );
            assert!(
                b_long_ok.vel.z > 0.5,
                "extended wall-hug control must bypass via +Z, got {:?}",
                b_long_ok.vel
            );

            let mut blk_exit = long_wallhug;
            blk_exit.push(make_work(5, p(1.80, 0.95), 0.34, Vec3::ZERO, None));
            let flags_exit: Vec<bool> = blk_exit
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_exit_blk = super::compute_stationary_barrier_bypass(
                0,
                &blk_exit,
                &flags_exit,
                &tight_corr,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("blocked wall-hug exit must fall back to braking");
            assert_eq!(
                b_exit_blk.members,
                vec![1, 2, 3],
                "Negative 2 exit blocker at (1.80, 0.95) must remain strictly outside BFS members"
            );
            assert!(
                b_exit_blk.vel.z <= 0.0,
                "peer strictly on sh_np -> p_pass must reject +Z wall-hug lane, got {:?}",
                b_exit_blk.vel
            );
        }

        // 14. `arrival_disk_covered_by_members` exact geometry edge cases (`tol == 0`, tangency,
        //     concentric, 3-circle uncovered pocket, `5 µm` gap under `1e-7` tolerance),
        //     asymmetric-radii symmetric BFS commutativity, and Citardauq downward-rounded tiny `d`.
        {
            // 14a. `tol == 0.0`: inside vs outside.
            let peers_zero = vec![
                make_work(1, p(-2.0, 0.0), 0.34, Vec3::new(2.0, 0.0, 0.0), None),
                make_work(2, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
            ];
            assert!(super::arrival_disk_covered_by_members(
                p(0.5, 0.0),
                0.0,
                0.34,
                &[1],
                &peers_zero
            ));
            assert!(!super::arrival_disk_covered_by_members(
                p(0.70, 0.0),
                0.0,
                0.34,
                &[1],
                &peers_zero
            ));

            // 14b. Concentric disk: `req = 0.68 > tol = 0.50` covered; `tol = 0.680_005` (`5 µm`
            //      clear rim) MUST NOT be covered under tightened `1e-7` tolerance.
            assert!(super::arrival_disk_covered_by_members(
                p(0.0, 0.0),
                0.50,
                0.34,
                &[1],
                &peers_zero
            ));
            assert!(!super::arrival_disk_covered_by_members(
                p(0.0, 0.0),
                0.680_005,
                0.34,
                &[1],
                &peers_zero
            ));

            // 14c. External tangency of two peers at `(0, ±0.68)` with `req = 0.68` leaves `B(0, 0.25)`
            //      uncovered on the `±X` wedge (e.g., `(0.25, 0)` is distance `0.724 > 0.68`).
            let peers_tan = vec![
                make_work(1, p(-2.0, 0.0), 0.34, Vec3::new(2.0, 0.0, 0.0), None),
                make_work(2, p(0.0, -0.68), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.68), 0.34, Vec3::ZERO, None),
            ];
            assert!(!super::arrival_disk_covered_by_members(
                p(0.0, 0.0),
                0.25,
                0.34,
                &[1, 2],
                &peers_tan
            ));

            // 14d. 3-circle offset pocket inside `B(T, tol)`: three peers of `req = 1.0` placed at
            //      distance `1.05` on an equilateral triangle around `(0, 0)` leave a tiny uncovered
            //      curved pocket at `(0, 0)` (and shifted to `(0.15, 0.0)` so `T=(0,0)` IS covered
            //      by one circle while the 3-circle pocket at `(0.25, 0.0)` inside `B(0, 0.40)` is
            //      uncovered, exercising the pairwise `disks[a] ∩ disks[b]` check!).
            let s3 = 3.0_f32.sqrt() * 0.5;
            let pocket_center = p(0.25, 0.0);
            let peers_3 = vec![
                make_work(1, p(-3.0, 0.0), 0.5, Vec3::new(2.0, 0.0, 0.0), None),
                make_work(
                    2,
                    p(pocket_center.x - 1.02, pocket_center.z),
                    0.5,
                    Vec3::ZERO,
                    None,
                ),
                make_work(
                    3,
                    p(pocket_center.x + 0.51, pocket_center.z + 1.02 * s3),
                    0.5,
                    Vec3::ZERO,
                    None,
                ),
                make_work(
                    4,
                    p(pocket_center.x + 0.51, pocket_center.z - 1.02 * s3),
                    0.5,
                    Vec3::ZERO,
                    None,
                ),
            ];
            // Center `(0, 0)` is inside circle 2 (`|-0.77| < 1.0`), yet the 3-circle intersection
            // pocket around `(0.25, 0)` lies inside `B((0,0), 0.40)` and is uncovered!
            assert!(!super::arrival_disk_covered_by_members(
                p(0.0, 0.0),
                0.40,
                0.5,
                &[1, 2, 3],
                &peers_3
            ));

            // 14e. Asymmetric-radii symmetric BFS commutativity (`r_i=0.05, r_u=50.0, r_v=0.05`):
            //      both `[u, v]` and `[v, u]` spawn orders must produce bit-identical output.
            let big_quad = NavMesh::from_polys(
                vec![
                    p(-200.0, -200.0),
                    p(-200.0, 200.0),
                    p(200.0, 200.0),
                    p(200.0, -200.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let big_cfg = NavConfig {
                neighbor_dist: 80.0,
                ..NavConfig::default()
            };
            let peer_u = (p(52.0, 0.0), 50.0_f32);
            let peer_v = (p(52.0, 50.22), 0.05_f32); // dist = 50.22 < 2*0.05 + 0.08 + 50.05 = 50.23
            let mut asym_out = Vec::new();
            for pair in [[peer_u, peer_v], [peer_v, peer_u]] {
                let agents_a = vec![
                    make_work(
                        1,
                        p(0.0, 0.0),
                        0.05,
                        Vec3::new(2.0, 0.0, 0.0),
                        Some(p(120.0, 0.0)),
                    ),
                    make_work(2, pair[0].0, pair[0].1, Vec3::ZERO, None),
                    make_work(3, pair[1].0, pair[1].1, Vec3::ZERO, None),
                ];
                let flags_a: Vec<bool> = agents_a
                    .iter()
                    .map(super::is_stationary_barrier_peer)
                    .collect();
                let b = super::compute_stationary_barrier_bypass(
                    0,
                    &agents_a,
                    &flags_a,
                    &big_quad,
                    &[],
                    &big_cfg,
                    dt,
                )
                .unwrap()
                .expect("asymmetric-radii pair must connect symmetrically");
                assert_eq!(b.members.len(), 2);
                asym_out.push(b.vel.to_array().map(f32::to_bits));
            }
            assert_eq!(asym_out[0], asym_out[1]);

            // 14f. Citardauq downward-rounded braking envelope on tiny `front_clear = 1e-6 m`
            //      with huge `max_accel = 1e4`: zero cancellation and `v^2/(2a) + v*dt <= front_clear`.
            let sealed = NavMesh::from_polys(
                vec![p(-6.0, -1.2), p(-6.0, 1.2), p(6.0, 1.2), p(6.0, -1.2)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mut w_tiny = make_work(
                1,
                p(-0.760_001, 0.0),
                0.34,
                Vec3::new(5.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            );
            w_tiny.agent.max_speed = 5.0;
            w_tiny.agent.max_accel = 10_000.0;
            let front_clear = (0.760_001_f32 - 0.34_f32) - (0.34_f32 + 0.08_f32);
            assert!(front_clear > 0.0);
            let agents_tiny = vec![
                w_tiny,
                make_work(2, p(0.0, -0.75), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.0), 0.34, Vec3::ZERO, None),
                make_work(4, p(0.0, 0.75), 0.34, Vec3::ZERO, None),
            ];
            let flags_tiny: Vec<bool> = agents_tiny
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_tiny = super::compute_stationary_barrier_bypass(
                0,
                &agents_tiny,
                &flags_tiny,
                &sealed,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("tiny front_clear must produce non-zero downward-rounded Citardauq velocity");
            let v = f64::from(b_tiny.vel.x);
            let stop_d = v * v / (2.0 * 10_000.0) + v * f64::from(dt);
            assert!(
                v > 0.0 && stop_d <= f64::from(front_clear),
                "Citardauq braking must be positive and strictly <= front_clear: v={v} stop_d={stop_d} fc={front_clear}"
            );
        }

        // 15. 3D origin-anchored receding exemption:
        //     15a. Stepped portal riser (`poly 0: y=0` <-> `poly 1: y=0.5` at `x=0`) with walker
        //          on portal edge `(0, 0, 0)` and upper-deck peer `(0.2, 1.9, 0.0)` (`|1.9-0|=1.9 > 1.5`,
        //          `|1.9-0.5|=1.4 <= 1.5`): MUST return `BarrierLegProbe::Blocked`.
        //     15b. Coplanar portal seam at `x = -0.51` behind overlapping nose-to-nose walker at
        //          `(-0.50, 0, 0)` with tangent peers `(0, ±0.34)`: split quad MUST produce the
        //          exact bit-identical non-zero back-out velocity as the unsplit quad.
        {
            // 15a. Stepped portal riser (built with a shared portal edge on `x = 0`, stepping
            //      up from `y = 0.0` to `y = 0.5`).
            let stepped = NavMesh::from_raw_parts(
                vec![
                    // Poly 0 (`x ∈ [0, 4], z ∈ [-4, 4], y = 0.0`):
                    Vec3::new(0.0, 0.0, -4.0),
                    Vec3::new(0.0, 0.0, 4.0),
                    Vec3::new(4.0, 0.0, 4.0),
                    Vec3::new(4.0, 0.0, -4.0),
                    // Poly 1 (`x ∈ [-4, 0], z ∈ [-4, 4], y = 0.5`):
                    Vec3::new(-4.0, 0.5, -4.0),
                    Vec3::new(-4.0, 0.5, 4.0),
                    Vec3::new(0.0, 0.5, 4.0),
                    Vec3::new(0.0, 0.5, -4.0),
                ],
                vec![
                    crate::mesh::RawPolySpec {
                        verts: vec![0, 1, 2, 3],
                        neighbors: vec![Some(1), None, None, None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![4, 5, 6, 7],
                        neighbors: vec![None, None, Some(0), None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                ],
                1,
            )
            .unwrap();
            // Confirm `poly 0` and `poly 1` are linked across the stepped portal at `x = 0`.
            assert!(
                stepped.polys()[0].neighbors.contains(&Some(1)),
                "stepped test mesh must link poly 0 -> poly 1 across x = 0"
            );
            let agents_step = vec![
                make_work(
                    1,
                    Vec3::new(0.0, 0.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(Vec3::new(3.0, 0.0, 0.0)),
                ),
                make_work(2, Vec3::new(0.2, 1.9, 0.0), 0.34, Vec3::ZERO, None),
            ];
            let flags_step: Vec<bool> = agents_step
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let start_np = crate::NavPoint {
                pos: Vec3::new(0.0, 0.0, 0.0),
                poly: 0,
                dist_sq: 0.0,
            };
            let probe = super::barrier_segment_probe(
                &stepped,
                &[],
                start_np,
                Vec3::new(-0.2, 0.0, 1.5),
                0,
                &agents_step,
                &flags_step,
                true,
            )
            .unwrap();
            assert!(
                matches!(probe, super::BarrierLegProbe::Blocked),
                "upper-deck peer on stepped portal riser must NOT be exempted by origin receding"
            );

            // 15b. Coplanar split quad at `x = -0.51` vs unsplit quad: nose-to-nose back-out parity.
            let split_quad = NavMesh::from_polys(
                vec![
                    p(-10.0, -10.0),
                    p(-10.0, 10.0),
                    p(-0.51, 10.0),
                    p(-0.51, -10.0),
                    p(10.0, 10.0),
                    p(10.0, -10.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let agents_n2n = vec![
                make_work(
                    1,
                    p(-0.50, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.34), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.34), 0.34, Vec3::ZERO, None),
            ];
            let flags_n2n: Vec<bool> = agents_n2n
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_unsplit = super::compute_stationary_barrier_bypass(
                0,
                &agents_n2n,
                &flags_n2n,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("unsplit quad nose-to-nose back-out must succeed");
            let b_split = super::compute_stationary_barrier_bypass(
                0,
                &agents_n2n,
                &flags_n2n,
                &split_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("split quad nose-to-nose back-out must succeed");
            assert!(
                b_unsplit.vel.x < -0.5 && b_unsplit.vel.z > 0.5,
                "unsplit quad must back out diagonally, got {:?}",
                b_unsplit.vel
            );
            assert_eq!(
                b_split.vel.to_array().map(f32::to_bits),
                b_unsplit.vel.to_array().map(f32::to_bits),
                "coplanar portal seam at x=-0.51 must preserve bit-exact back-out velocity"
            );
        }

        // 16. Single non-planar quad (`v0=(-8,0,-8), v1=(-8,0,8), v2=(8,0,8), v3=(8,16,-8)`):
        //     `raycast_nav_checked` splits across internal fan diagonal `x = z` so a strictly
        //     non-member surface peer at `(1.02, 0.0, 1.02)` (`dist_xz = 1.457 > 1.44` from `p3`)
        //     blocks both `leg2` and `diag` on `+right` across all pads (redirecting to `-right`),
        //     while a floating off-surface peer at `(1.02, 1.85, 1.02)` (grazing both unsplit 3D
        //     chords at `y_chord_leg2 ≈ 1.847` and `y_chord_diag ≈ 1.22`) is ignored.
        {
            let nonplanar = NavMesh::from_polys(
                vec![
                    Vec3::new(-8.0, 0.0, -8.0),
                    Vec3::new(-8.0, 0.0, 8.0),
                    Vec3::new(8.0, 0.0, 8.0),
                    Vec3::new(8.0, 16.0, -8.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let np_cfg = NavConfig {
                neighbor_dist: 8.0,
                ..NavConfig::default()
            };
            let inv_s2 = 1.0_f32 / 2.0_f32.sqrt();
            let fwd_np = Vec3::new(inv_s2, 0.0, -inv_s2);
            let right_np = Vec3::new(inv_s2, 0.0, inv_s2);
            let mut w_np = make_work(
                1,
                Vec3::new(-4.0, 0.0, 4.0),
                0.34,
                fwd_np * 2.0,
                Some(Vec3::new(3.0, 6.0, -3.0)),
            );
            w_np.agent.avoidance_horizon = 4.0;
            let p_mid = Vec3::new(0.72, 1.44, -0.72);
            let mut agents_np = vec![
                w_np,
                make_work(2, p_mid - right_np * 0.4, 0.34, Vec3::ZERO, None),
                make_work(3, p_mid + right_np * 0.4, 0.34, Vec3::ZERO, None),
                // Strictly non-member blocking surface peer on the fan diagonal `x = z` at `y = 0.0`:
                make_work(4, Vec3::new(1.02, 0.0, 1.02), 0.34, Vec3::ZERO, None),
            ];
            let flags_np: Vec<bool> = agents_np
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_surf = super::compute_stationary_barrier_bypass(
                0,
                &agents_np,
                &flags_np,
                &nonplanar,
                &[],
                &np_cfg,
                dt,
            )
            .unwrap()
            .expect("non-planar quad surface peer on fan diagonal must redirect to -right");
            assert_eq!(
                b_surf.members,
                vec![1, 2],
                "fan-diagonal surface peer must remain strictly outside BFS members"
            );
            let lat_surf = b_surf.vel.x * right_np.x + b_surf.vel.z * right_np.z;
            assert!(
                lat_surf < -0.3,
                "fan-diagonal surface peer must block +right and force -right, got vel={:?} lat={lat_surf}",
                b_surf.vel
            );

            // Floating off-surface peer at `y = 1.85` (`1.85 m > 1.5 m` above true `y = 0.0`,
            // yet inside `1.5 m` of both unsplit 3D chords): must be ignored so `+right` stays open.
            agents_np[3].pos = Vec3::new(1.02, 1.85, 1.02);
            agents_np[3].old_pos = agents_np[3].pos;
            let b_float = super::compute_stationary_barrier_bypass(
                0,
                &agents_np,
                &flags_np,
                &nonplanar,
                &[],
                &np_cfg,
                dt,
            )
            .unwrap()
            .expect("floating peer above non-planar fan diagonal must leave +right open");
            assert_eq!(
                b_float.members,
                vec![1, 2],
                "floating fan-diagonal peer must remain strictly outside BFS members"
            );
            let lat_float = b_float.vel.x * right_np.x + b_float.vel.z * right_np.z;
            assert!(
                lat_float > 0.3,
                "floating peer above fan diagonal must NOT falsely block +right, got vel={:?} lat={lat_float}",
                b_float.vel
            );
        }

        // 17. Zero-overlap J-barrier corner member at distance `0.6634 m < min_sep = 0.680 m`
        //     from Step 6's `p_aim` diagonal MUST be rejected without member-graze shrinkage.
        {
            let agents_j2 = vec![
                make_work(
                    1,
                    p(-2.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(5.0, 0.0)),
                ),
                make_work(2, p(0.0, -0.4), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.0, 0.4), 0.34, Vec3::ZERO, None),
                make_work(4, p(-0.7, 0.8), 0.34, Vec3::ZERO, None),
                make_work(5, p(-1.4, 0.8), 0.34, Vec3::ZERO, None),
                make_work(6, p(-2.1, 0.8), 0.34, Vec3::ZERO, None),
                make_work(7, p(0.1, -1.1), 0.34, Vec3::ZERO, None),
                make_work(8, p(-0.68, -0.95), 0.34, Vec3::ZERO, None),
            ];
            let flags_j2: Vec<bool> = agents_j2
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_j2 = super::compute_stationary_barrier_bypass(
                0,
                &agents_j2,
                &flags_j2,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("zero-overlap J-barrier must exit cleanly via -Z");
            assert!(
                b_j2.vel.x.abs() < 1e-4 && b_j2.vel.z < -1.9,
                "Step 6 shortcut guard must reject 0.6634 m < 0.680 m corner graze and drop to pure -Z, got {:?}",
                b_j2.vel
            );
        }

        // 18. Direct negative & positive tests for `raycast_nav_checked` returning
        //     `hit.hit_wall == true && blocked == true` (locking down `query.rs` final-segment
        //     wall-hit validation on both planar and non-planar polygons):
        {
            // 18a. Planar wall hit: corridor `z ∈ [-1.5, 1.5]`, ray from `(-2.0, 0.0, 0.0)` to
            //      `(-2.0, 0.0, 3.0)` hits wall at `(-2.0, 0.0, 1.5)`. Interior peer at
            //      `(-2.0, 0.0, 0.75)` is strictly clear of both `start` (`0.75 > 0.68`) and
            //      `wall_np` (`0.75 > 0.68`), so only the wall-hit leg check catches it.
            let corr = NavMesh::from_polys(
                vec![p(-6.0, -1.5), p(-6.0, 1.5), p(6.0, 1.5), p(6.0, -1.5)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let start_np = crate::NavPoint {
                pos: p(-2.0, 0.0),
                poly: 0,
                dist_sq: 0.0,
            };
            let agents_wall_blk = vec![
                make_work(
                    1,
                    p(-2.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(4.0, 0.0)),
                ),
                make_work(2, p(-2.0, 0.75), 0.34, Vec3::ZERO, None),
            ];
            let flags_wall_blk: Vec<bool> = agents_wall_blk
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let (rc_hit, rc_blocked) = crate::query::raycast_nav_checked(
                &corr,
                start_np,
                p(-2.0, 3.0),
                u32::MAX,
                |a, b| {
                    super::segment_stationary_peer_blocked(
                        0,
                        &agents_wall_blk,
                        &flags_wall_blk,
                        a,
                        b,
                        0.34,
                        Some(start_np.pos),
                    )
                },
            )
            .unwrap();
            assert!(
                rc_hit.hit_wall && rc_blocked,
                "planar raycast_nav_checked must report hit_wall && blocked on interior wall-hit peer: {rc_hit:?} blocked={rc_blocked}"
            );
            let probe_blk = super::barrier_segment_probe(
                &corr,
                &[],
                start_np,
                p(-2.0, 3.0),
                0,
                &agents_wall_blk,
                &flags_wall_blk,
                true,
            )
            .unwrap();
            assert!(
                matches!(probe_blk, super::BarrierLegProbe::Blocked),
                "barrier_segment_probe must return Blocked when peer blocks final leg before wall"
            );
            // Positive control without interior peer: returns WallHit at z ≈ 1.5.
            let probe_wall = super::barrier_segment_probe(
                &corr,
                &[],
                start_np,
                p(-2.0, 3.0),
                0,
                &agents_wall_blk[..1],
                &flags_wall_blk[..1],
                true,
            )
            .unwrap();
            assert!(
                matches!(probe_wall, super::BarrierLegProbe::WallHit(wp) if (wp.pos.z - 1.5).abs() < 1e-4),
                "unobstructed planar wall ray must return WallHit at z=1.5"
            );

            // 18b. Non-planar wall hit: single non-planar quad (`y = 0` on `(v0,v1,v2)`,
            //      `y = x - z` on `(v0,v2,v3)`). Ray from `(-4, 0, 4)` toward `(10, 0, -10)`
            //      crosses internal fan diagonal `x = z` at `(0, 0, 0)` before hitting the wall
            //      at `(8, 16, -8)` (`y_chord(0,0) = 5.33 m`, `y_true(0,0) = 0.0`).
            let nonplanar = NavMesh::from_polys(
                vec![
                    Vec3::new(-8.0, 0.0, -8.0),
                    Vec3::new(-8.0, 0.0, 8.0),
                    Vec3::new(8.0, 0.0, 8.0),
                    Vec3::new(8.0, 16.0, -8.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let np_start = crate::NavPoint {
                pos: Vec3::new(-4.0, 0.0, 4.0),
                poly: 0,
                dist_sq: 0.0,
            };
            let mut agents_np_wall = vec![
                make_work(
                    1,
                    Vec3::new(-4.0, 0.0, 4.0),
                    0.34,
                    Vec3::new(2.0, 0.0, -2.0),
                    Some(Vec3::new(10.0, 0.0, -10.0)),
                ),
                make_work(2, Vec3::new(0.0, 0.0, 0.0), 0.34, Vec3::ZERO, None),
            ];
            let flags_np_wall: Vec<bool> = agents_np_wall
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let (np_hit_blk, np_blk) = crate::query::raycast_nav_checked(
                &nonplanar,
                np_start,
                Vec3::new(10.0, 0.0, -10.0),
                u32::MAX,
                |a, b| {
                    super::segment_stationary_peer_blocked(
                        0,
                        &agents_np_wall,
                        &flags_np_wall,
                        a,
                        b,
                        0.34,
                        Some(np_start.pos),
                    )
                },
            )
            .unwrap();
            assert!(
                np_hit_blk.hit_wall && np_blk,
                "non-planar wall-hit ray must catch surface peer at fan diagonal (0,0,0): {np_hit_blk:?} blocked={np_blk}"
            );
            assert!(matches!(
                super::barrier_segment_probe(
                    &nonplanar,
                    &[],
                    np_start,
                    Vec3::new(10.0, 0.0, -10.0),
                    0,
                    &agents_np_wall,
                    &flags_np_wall,
                    true,
                )
                .unwrap(),
                super::BarrierLegProbe::Blocked
            ));

            // Floating control peer at `(0.0, 5.33, 0.0)` (on the unsplit 3D chord, `5.33 m`
            // above true fan-diagonal floor `y = 0.0`): must report `hit_wall && !blocked`.
            agents_np_wall[1].pos = Vec3::new(0.0, 5.33, 0.0);
            agents_np_wall[1].old_pos = agents_np_wall[1].pos;
            let (np_hit_ok, np_ok_blk) = crate::query::raycast_nav_checked(
                &nonplanar,
                np_start,
                Vec3::new(10.0, 0.0, -10.0),
                u32::MAX,
                |a, b| {
                    super::segment_stationary_peer_blocked(
                        0,
                        &agents_np_wall,
                        &flags_np_wall,
                        a,
                        b,
                        0.34,
                        Some(np_start.pos),
                    )
                },
            )
            .unwrap();
            assert!(
                np_hit_ok.hit_wall && !np_ok_blk,
                "non-planar wall-hit ray must ignore floating peer above fan diagonal: {np_hit_ok:?} blocked={np_ok_blk}"
            );
            assert!(matches!(
                super::barrier_segment_probe(
                    &nonplanar,
                    &[],
                    np_start,
                    Vec3::new(10.0, 0.0, -10.0),
                    0,
                    &agents_np_wall,
                    &flags_np_wall,
                    true,
                )
                .unwrap(),
                super::BarrierLegProbe::WallHit(_)
            ));
        }
    }

    #[test]
    fn issue_360_stationary_barrier_retreat_unit_invariants() {
        use crate::{NavConfig, NavMesh, PolyInput};

        let dt = 1.0_f32 / 30.0;
        let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        let open_quad = NavMesh::from_polys(
            vec![
                p(-10.0, -10.0),
                p(-10.0, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let cfg = NavConfig::default();

        let make_work = |id: u32, pos: Vec3, radius: f32, pref_vel: Vec3, target: Option<Vec3>| {
            let mut ag = NavAgent::new(radius, 2.0);
            if let Some(t) = target {
                ag = ag.with_target(t);
                ag.status = NavAgentStatus::Moving;
                ag.path = vec![t];
                ag.waypoint_index = 0;
            }
            let old_agent = ag.clone();
            super::AgentWork {
                entity: Entity::new(id, 0),
                pos,
                old_pos: pos,
                nav_point: None,
                agent: ag,
                old_agent,
                steered_vel: pref_vel,
                pref_vel,
                unperturbed_vel: false,
            }
        };

        let four_row = [p(0.0, -1.8), p(0.0, -0.6), p(0.0, 0.6), p(0.0, 1.8)];

        // 1. Close start `x = -0.5` behind 4-peer row takes 3-leg perpendicular retreat (`-X`).
        {
            let mut agents = vec![make_work(
                1,
                p(-0.5, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            )];
            for (k, &pos) in four_row.iter().enumerate() {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("close 4-peer start must emit perpendicular retreat bypass");
            assert!(
                b.vel.x < -1.9 && b.vel.z.abs() < 1e-4,
                "expected pure -X retreat from (-0.5, 0), got {:?}",
                b.vel
            );
        }

        // 2. Curved position `(-0.744, +0.461)` (the exact #360 -0.6 limit-cycle corner) retains
        //    `+right` (`vel.z > 0.0`) instead of flipping 180 degrees to `-right`.
        {
            let start = p(-0.744, 0.461);
            let to_goal = p(4.0, 0.0) - start;
            let pref = to_goal.normalize() * 2.0;
            let mut agents = vec![make_work(1, start, 0.34, pref, Some(p(4.0, 0.0)))];
            for (k, &pos) in four_row.iter().enumerate() {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("curved position must keep bypassing");
            let fwd_dir = to_goal.normalize();
            let vel_fwd = b.vel.x * fwd_dir.x + b.vel.z * fwd_dir.z;
            assert!(
                b.chosen_side > 0.0 && vel_fwd < -0.05 && b.vel.z > 1.9,
                "curved (-0.744, +0.461) must stay on +right via tangent diagonal instead of flipping to -right, got chosen_side={} vel_fwd={} vel={:?}",
                b.chosen_side,
                vel_fwd,
                b.vel
            );

            // On a 6-peer row from `(-0.85, +0.46)`, primary `side_long = 0` grazes the outer
            // peer `(0, 3.0)` (`long_u = 0.606 < 0.68`) while `lat_abs / lat_target = 0.75`, so
            // the 2-leg tangent diagonal (`diag_cost ≈ 3.624`) beats 3-leg perpendicular retreat
            // (`perp_cost ≈ 3.696`) on geometric detour length and emits strong `+Z` motion.
            let six_row = [
                p(0.0, -3.0),
                p(0.0, -1.8),
                p(0.0, -0.6),
                p(0.0, 0.6),
                p(0.0, 1.8),
                p(0.0, 3.0),
            ];
            let diag_start = p(-0.85, 0.46);
            let diag_pref = (p(4.0, 0.0) - diag_start).normalize() * 2.0;
            let mut diag_agents =
                vec![make_work(1, diag_start, 0.34, diag_pref, Some(p(4.0, 0.0)))];
            for (k, &pos) in six_row.iter().enumerate() {
                diag_agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let diag_flags: Vec<bool> = diag_agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_diag = super::compute_stationary_barrier_bypass(
                0,
                &diag_agents,
                &diag_flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("2-leg tangent diagonal must win on 6-peer row at (-0.85, +0.46)");
            assert!(
                b_diag.vel.z > 1.5,
                "expected smooth +Z 2-leg tangent diagonal on 6-peer row, got {:?}",
                b_diag.vel
            );
        }

        // 3. Against tight back wall `x = -0.70`, `(-0.70, +0.46)` uses the exact 2-leg tangent
        //    diagonal (moving along `+Z` parallel to the wall without stepping outside `x = -0.70`).
        {
            let tight_quad = NavMesh::from_polys(
                vec![
                    p(-0.70, -10.0),
                    p(-0.70, 10.0),
                    p(10.0, 10.0),
                    p(10.0, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let start = p(-0.70, 0.46);
            let pref = (p(4.0, 0.0) - start).normalize() * 2.0;
            let mut agents = vec![make_work(1, start, 0.34, pref, Some(p(4.0, 0.0)))];
            for (k, &pos) in four_row.iter().enumerate() {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &tight_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("tight back wall (-0.70, +0.46) must find 2-leg tangent diagonal");
            assert!(
                b.vel.z > 1.5 && b.vel.x >= -0.2,
                "expected smooth wall-parallel +Z tangent diagonal, got {:?}",
                b.vel
            );
        }

        // 4. Distant trailing member at `(-5.0, +1.0)` chained into `members` around the `-Z` side
        //    (with `-Z` wall-sealed at `z = -2.2` so only `+right` can pass) must NOT poison
        //    `+right`'s `diag_l` fixed-point (must still pick the 2-leg tangent diagonal `vel.z > 1.5`).
        {
            let south_sealed = NavMesh::from_polys(
                vec![p(-10.0, -2.2), p(-10.0, 10.0), p(10.0, 10.0), p(10.0, -2.2)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let start = p(-0.85, 0.46);
            let pref = (p(4.0, 0.0) - start).normalize() * 2.0;
            let mut agents = vec![make_work(1, start, 0.34, pref, Some(p(4.0, 0.0)))];
            let tail_peers = [
                p(0.0, -1.8),
                p(0.0, -0.6),
                p(0.0, 0.6),
                p(0.0, 1.8),
                p(0.0, 3.0),
                p(-1.1, -1.8),
                p(-2.2, -1.8),
                p(-3.3, -1.8),
                p(-4.4, -1.8),
                p(-5.0, -1.0),
                p(-5.0, 0.0),
                p(-5.0, 1.0),
            ];
            for (k, &pos) in tail_peers.iter().enumerate() {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let tail_tip_idx = agents.len() - 1;
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &south_sealed,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("trailing barrier tail must still produce +right 2-leg tangent diagonal");
            assert!(
                b.members.contains(&tail_tip_idx),
                "trailing tip (-5.0, +1.0) must be a connected BFS barrier member"
            );
            assert!(
                b.chosen_side > 0.0 && b.vel.z > 1.5,
                "trailing tip (-5.0, +1.0) must not poison +right diag_l, got side={} vel={:?}",
                b.chosen_side,
                b.vel
            );
        }

        // 5. Zero-radius walker (`r = 0.0`) close behind 4 stationary peers (`r = 0.34`) retreats
        //    cleanly along `-X`.
        {
            let mut agents = vec![make_work(
                1,
                p(-0.20, 0.0),
                0.0,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            )];
            for (k, &pos) in [p(0.0, -0.9), p(0.0, -0.3), p(0.0, 0.3), p(0.0, 0.9)]
                .iter()
                .enumerate()
            {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("zero-radius close start must retreat");
            let speed_r0 = -b.vel.x;
            let a_r0 = agents[0].agent.max_accel;
            assert!(
                speed_r0 > 1.5 && speed_r0 < 2.0 && b.vel.z.abs() < 1e-4,
                "expected brake-capped -X retreat for r=0.0 walker (leg_len=0.141 m), got {:?}",
                b.vel
            );
            assert!(
                speed_r0 * speed_r0 / (2.0 * a_r0) + speed_r0 * dt <= 0.141 + 1e-5,
                "r=0.0 retreat must stay within discrete-Euler stopping envelope for 0.141 m leg, speed={speed_r0}"
            );
        }

        // 6. Trapped back wall (`x = -0.60`, < 0.68 m clearance) and boxed-in behind peer walls
        //    emit exact `+0.0` standoff, while a single behind peer at `(-1.25, 0.0)` still allows
        //    an oblique 2-leg diagonal escape around it.
        {
            let trapped = NavMesh::from_polys(
                vec![
                    p(-0.60, -10.0),
                    p(-0.60, 10.0),
                    p(10.0, 10.0),
                    p(10.0, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mut agents = vec![make_work(
                1,
                p(-0.5, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            )];
            for (k, &pos) in four_row.iter().enumerate() {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &trapped,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("trapped back wall must emit safe standoff");
            assert_eq!(b.vel.to_array().map(f32::to_bits), [0u32, 0u32, 0u32]);

            // Single behind non-member peer at `(-1.25, 0.0)` blocks straight `-X` retreat, so
            // the 2-leg tangent diagonal escapes obliquely around it rather than colliding.
            agents.push(make_work(6, p(-1.25, 0.0), 0.34, Vec3::ZERO, None));
            let flags_b: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_peer = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags_b,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("single behind peer still allows oblique 2-leg diagonal escape");
            assert!(
                b_peer.vel.x < -0.3 && b_peer.vel.z > 1.0,
                "expected oblique diagonal escape around single behind peer, got {:?}",
                b_peer.vel
            );

            // Adding flanking behind peers seals both diagonal and perpendicular retreat -> exact
            // `+0.0` standoff halt.
            for (k, &pos) in [p(-1.25, -0.8), p(-1.25, 0.8), p(-1.25, -1.6), p(-1.25, 1.6)]
                .iter()
                .enumerate()
            {
                agents.push(make_work(7 + k as u32, pos, 0.34, Vec3::ZERO, None));
            }
            let flags_box: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_box = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags_box,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("boxed-in peer walls must emit safe zero standoff");
            assert_eq!(b_box.vel.to_array().map(f32::to_bits), [0u32, 0u32, 0u32]);
        }

        // 7. Steering-only mode (`snap_to_surface = false` / empty mesh) exercises both 3-leg
        //    retreat (`x = -0.5`) and 2-leg tangent diagonal (`(-0.85, +0.46)` on 6-peer row).
        let six_row = [
            p(0.0, -3.0),
            p(0.0, -1.8),
            p(0.0, -0.6),
            p(0.0, 0.6),
            p(0.0, 1.8),
            p(0.0, 3.0),
        ];
        {
            let empty_mesh = NavMesh::empty();
            let mut no_surf_cfg = cfg.clone();
            no_surf_cfg.snap_to_surface = false;
            let mut agents_back = vec![make_work(
                1,
                p(-0.5, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            )];
            for (k, &pos) in four_row.iter().enumerate() {
                agents_back.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents_back
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_back = super::compute_stationary_barrier_bypass(
                0,
                &agents_back,
                &flags,
                &empty_mesh,
                &[],
                &no_surf_cfg,
                dt,
            )
            .unwrap()
            .expect("steering-only close start must retreat");
            assert!(b_back.vel.x < -1.9 && b_back.vel.z.abs() < 1e-4);

            let start = p(-0.85, 0.46);
            let pref = (p(4.0, 0.0) - start).normalize() * 2.0;
            let mut agents_diag = vec![make_work(1, start, 0.34, pref, Some(p(4.0, 0.0)))];
            for (k, &pos) in six_row.iter().enumerate() {
                agents_diag.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags_diag: Vec<bool> = agents_diag
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_diag = super::compute_stationary_barrier_bypass(
                0,
                &agents_diag,
                &flags_diag,
                &empty_mesh,
                &[],
                &no_surf_cfg,
                dt,
            )
            .unwrap()
            .expect("steering-only curved start must take 2-leg tangent diagonal");
            assert!(b_diag.vel.z > 1.5, "got {:?}", b_diag.vel);
        }

        // 8. Spawn-order permutation invariance across all `4! = 24` permutations of the peers
        //    on all three branches (`retreat`, `curved-retreat`, and 6-peer `diag`), asserting
        //    both bit-exact velocity parity and non-vacuous branch direction.
        {
            let mut perm = [0usize, 1, 2, 3];
            let mut all_perms = Vec::with_capacity(24);
            fn gen_perms(k: usize, arr: &mut [usize; 4], out: &mut Vec<[usize; 4]>) {
                if k == 4 {
                    out.push(*arr);
                    return;
                }
                for i in k..4 {
                    arr.swap(k, i);
                    gen_perms(k + 1, arr, out);
                    arr.swap(k, i);
                }
            }
            gen_perms(0, &mut perm, &mut all_perms);
            assert_eq!(all_perms.len(), 24);

            for (start, label) in [
                (p(-0.5, 0.0), "retreat"),
                (p(-0.744, 0.461), "curved-retreat"),
            ] {
                let pref = (p(4.0, 0.0) - start).normalize() * 2.0;
                let mut ref_bits: Option<[u32; 3]> = None;
                for prm in &all_perms {
                    let mut agents = vec![make_work(1, start, 0.34, pref, Some(p(4.0, 0.0)))];
                    for (slot, &idx_p) in prm.iter().enumerate() {
                        agents.push(make_work(
                            slot as u32 + 2,
                            four_row[idx_p],
                            0.34,
                            Vec3::ZERO,
                            None,
                        ));
                    }
                    let flags: Vec<bool> = agents
                        .iter()
                        .map(super::is_stationary_barrier_peer)
                        .collect();
                    let b = super::compute_stationary_barrier_bypass(
                        0,
                        &agents,
                        &flags,
                        &open_quad,
                        &[],
                        &cfg,
                        dt,
                    )
                    .unwrap()
                    .unwrap();
                    if label == "retreat" {
                        assert!(b.vel.x < -1.9 && b.vel.z.abs() < 1e-4, "got {:?}", b.vel);
                    } else {
                        let fwd_dir = pref.normalize();
                        let vel_fwd = b.vel.x * fwd_dir.x + b.vel.z * fwd_dir.z;
                        assert!(
                            b.chosen_side > 0.0 && vel_fwd < -0.05 && b.vel.z > 1.9,
                            "got chosen_side={} vel_fwd={} vel={:?}",
                            b.chosen_side,
                            vel_fwd,
                            b.vel
                        );
                    }
                    let bits = b.vel.to_array().map(f32::to_bits);
                    match ref_bits {
                        None => ref_bits = Some(bits),
                        Some(expected) => assert_eq!(
                            bits, expected,
                            "permutation {prm:?} diverged on {label} case"
                        ),
                    }
                }
            }

            // 24 permutations of the 4 inner peers in the 6-peer row at `(-0.85, +0.46)` (`diag`).
            let diag_start = p(-0.85, 0.46);
            let diag_pref = (p(4.0, 0.0) - diag_start).normalize() * 2.0;
            let mut diag_ref_bits: Option<[u32; 3]> = None;
            for prm in &all_perms {
                let mut agents = vec![make_work(1, diag_start, 0.34, diag_pref, Some(p(4.0, 0.0)))];
                agents.push(make_work(2, six_row[0], 0.34, Vec3::ZERO, None));
                for (slot, &idx_p) in prm.iter().enumerate() {
                    agents.push(make_work(
                        slot as u32 + 3,
                        six_row[idx_p + 1],
                        0.34,
                        Vec3::ZERO,
                        None,
                    ));
                }
                agents.push(make_work(7, six_row[5], 0.34, Vec3::ZERO, None));
                let flags: Vec<bool> = agents
                    .iter()
                    .map(super::is_stationary_barrier_peer)
                    .collect();
                let b = super::compute_stationary_barrier_bypass(
                    0,
                    &agents,
                    &flags,
                    &open_quad,
                    &[],
                    &cfg,
                    dt,
                )
                .unwrap()
                .unwrap();
                assert!(b.vel.z > 1.5, "6-peer diag must emit +Z, got {:?}", b.vel);
                let bits = b.vel.to_array().map(f32::to_bits);
                match diag_ref_bits {
                    None => diag_ref_bits = Some(bits),
                    Some(expected) => assert_eq!(
                        bits, expected,
                        "permutation {prm:?} diverged on 6-peer diag case"
                    ),
                }
            }
        }

        // 9. Short-retreat discrete-Euler braking cap: with only `0.02 m` validated behind `ai`
        //    at `(-0.67, 0.0)` before a non-member peer at `(-1.38, 0.0)` and non-overlapping
        //    `blocks_path=false` flanking cylinders at `(-1.38, ±0.70)`, speed is capped to
        //    `v^2/(2a) + v*dt <= 0.02` even when `max_speed = 10.0`.
        {
            use crate::query::ObstacleFootprint;
            use crate::types::ObstacleShape;
            use scrim_core::glam::Quat;

            let obs = [
                ObstacleFootprint::from_pose(
                    p(-1.38, 0.70),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.34, 1.0, 0.34),
                    false,
                ),
                ObstacleFootprint::from_pose(
                    p(-1.38, -0.70),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.34, 1.0, 0.34),
                    false,
                ),
            ];
            let mut fast = make_work(
                1,
                p(-0.67, 0.0),
                0.34,
                Vec3::new(10.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            );
            fast.agent.max_speed = 10.0;
            let mut agents = vec![fast];
            for (k, &pos) in four_row.iter().enumerate() {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            agents.push(make_work(6, p(-1.38, 0.0), 0.34, Vec3::ZERO, None));
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0, &agents, &flags, &open_quad, &obs, &cfg, dt,
            )
            .unwrap()
            .expect("0.02 m retreat via pad=0.01 must succeed");
            assert!(
                b.vel.x < 0.0 && b.vel.z.abs() < 1e-4,
                "expected pure -X capped retreat, got {:?}",
                b.vel
            );
            let speed = -b.vel.x;
            let a = agents[0].agent.max_accel;
            assert!(
                speed * dt <= 0.02 + 1e-6 && speed * speed / (2.0 * a) + speed * dt <= 0.02 + 1e-5,
                "short retreat must satisfy discrete-Euler stopping envelope <= 0.02 m, speed={speed}"
            );
        }

        // 10. Consistent negative-`side_long` detour cost across primary (`nose_to_nose = true`)
        //     and fallback (`nose_to_nose = false`): asymmetric 6-peer barrier stays on shorter
        //     `+right` on BOTH sides of `min_front_edge == r_i + 0.04` with zero 180-degree flip.
        {
            let asym_peers = [
                p(0.71, 0.0),
                p(0.71, 1.0),
                p(0.05, 1.5),
                p(0.67, -1.0),
                p(0.67, -2.0),
                p(0.67, -2.9),
            ];
            for (start, label) in [
                (p(0.0, 0.0), "nose_to_nose_true"),
                (p(-0.015, -0.065), "nose_to_nose_false"),
            ] {
                let pref = (p(4.0, 0.0) - start).normalize() * 2.0;
                let mut agents = vec![make_work(1, start, 0.34, pref, Some(p(4.0, 0.0)))];
                for (k, &pos) in asym_peers.iter().enumerate() {
                    agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
                }
                let flags: Vec<bool> = agents
                    .iter()
                    .map(super::is_stationary_barrier_peer)
                    .collect();
                let b = super::compute_stationary_barrier_bypass(
                    0,
                    &agents,
                    &flags,
                    &open_quad,
                    &[],
                    &cfg,
                    dt,
                )
                .unwrap()
                .expect("asymmetric barrier must find shorter +right retreat");
                assert!(
                    b.chosen_side > 0.0 && b.vel.x < -1.5 && b.vel.z >= -0.1,
                    "{label} must pick +right retreat instead of flipping to -right, got side={} vel={:?}",
                    b.chosen_side,
                    b.vel
                );
            }
        }

        // 11. Sloped ramp retreat & multi-deck overpass isolation (a hovering upper-deck peer
        //     directly behind at `y = +4.0` must NOT block lower-deck retreat at `y = 0.0`).
        {
            let slope_y = |x: f32| 0.25 * x;
            let ramp = NavMesh::from_polys(
                vec![
                    Vec3::new(-10.0, slope_y(-10.0), -10.0),
                    Vec3::new(-10.0, slope_y(-10.0), 10.0),
                    Vec3::new(10.0, slope_y(10.0), 10.0),
                    Vec3::new(10.0, slope_y(10.0), -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mut agents = vec![make_work(
                1,
                Vec3::new(-0.5, slope_y(-0.5), 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(Vec3::new(4.0, slope_y(4.0), 0.0)),
            )];
            for (k, &z) in [-1.8_f32, -0.6, 0.6, 1.8].iter().enumerate() {
                agents.push(make_work(
                    k as u32 + 2,
                    Vec3::new(0.0, 0.0, z),
                    0.34,
                    Vec3::ZERO,
                    None,
                ));
            }
            // Hovering upper-deck peer directly behind at `(-0.85, 4.0, 0.0)`: outside `|dy| <= 1.5`.
            agents.push(make_work(
                6,
                Vec3::new(-0.85, 4.0, 0.0),
                0.34,
                Vec3::ZERO,
                None,
            ));
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b =
                super::compute_stationary_barrier_bypass(0, &agents, &flags, &ramp, &[], &cfg, dt)
                    .unwrap()
                    .expect("sloped ramp retreat with hovering upper-deck peer must succeed");
            assert!(
                b.vel.x < -1.9 && b.vel.z.abs() < 1e-4,
                "expected pure -X retreat on sloped ramp, got {:?}",
                b.vel
            );
        }

        // 12. Extreme coordinates near `±MAX_NAV_COORD`: valid retreat inside bounds succeeds
        //     without NaN/Inf, while a retreat pushing `p_back` past `-MAX_NAV_COORD` is rejected
        //     safely into zero-velocity standoff.
        {
            use crate::MAX_NAV_COORD;

            let base_x = MAX_NAV_COORD - 50.0;
            let far_quad = NavMesh::from_polys(
                vec![
                    p(base_x - 10.0, -10.0),
                    p(base_x - 10.0, 10.0),
                    p(base_x + 10.0, 10.0),
                    p(base_x + 10.0, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mut far_agents = vec![make_work(
                1,
                p(base_x - 0.5, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(base_x + 4.0, 0.0)),
            )];
            for (k, &z) in [-1.8_f32, -0.6, 0.6, 1.8].iter().enumerate() {
                far_agents.push(make_work(
                    k as u32 + 2,
                    p(base_x, z),
                    0.34,
                    Vec3::ZERO,
                    None,
                ));
            }
            let far_flags: Vec<bool> = far_agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_far = super::compute_stationary_barrier_bypass(
                0,
                &far_agents,
                &far_flags,
                &far_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("far-coordinate close retreat must succeed");
            assert!(
                b_far.vel.x < -1.9 && b_far.vel.z.abs() < 1e-4,
                "far-coordinate retreat got {:?}",
                b_far.vel
            );

            // At `-MAX_NAV_COORD + 0.05`, `p_back` falls below `-MAX_NAV_COORD` -> safe halt.
            let edge_x = -MAX_NAV_COORD;
            let edge_quad = NavMesh::from_polys(
                vec![
                    p(edge_x, -10.0),
                    p(edge_x, 10.0),
                    p(edge_x + 10.0, 10.0),
                    p(edge_x + 10.0, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let mut edge_agents = vec![make_work(
                1,
                p(edge_x + 0.05, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(edge_x + 4.5, 0.0)),
            )];
            for (k, &z) in [-1.8_f32, -0.6, 0.6, 1.8].iter().enumerate() {
                edge_agents.push(make_work(
                    k as u32 + 2,
                    p(edge_x + 0.55, z),
                    0.34,
                    Vec3::ZERO,
                    None,
                ));
            }
            let edge_flags: Vec<bool> = edge_agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_edge = super::compute_stationary_barrier_bypass(
                0,
                &edge_agents,
                &edge_flags,
                &edge_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("boundary-clamped retreat must halt cleanly");
            assert_eq!(b_edge.vel.to_array().map(f32::to_bits), [0u32, 0u32, 0u32]);
        }

        // 13. `probe_diag` `WallHit` with `move_along_surface`'s `1e-4 m` wall pullback
        //     (`x = -0.6999` next to `x = -0.70` wall, `r = 0.80` peers at `(0.445, ±2.0), (0.445, 0)`):
        //     validates direct `snp -> clamped_np` so wall-parallel speed stays at `max_speed`
        //     (avoiding millimeter-leg crawl) across both `leg_s_long < 0.0` (`(-0.6999, 0.20)` ->
        //     `(4, 0)`) and `leg_s_long >= 0.0` (`use_diag: true`, `(-0.6999, 0.5)` -> `(4.0, 0.9)`).
        {
            let tight_quad = NavMesh::from_polys(
                vec![
                    p(-0.70, -10.0),
                    p(-0.70, 10.0),
                    p(10.0, 10.0),
                    p(10.0, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let big_peers = [p(0.445, -2.0), p(0.445, 0.0), p(0.445, 2.0)];

            // 13a. Curved `(-0.6999, 0.20)` -> `(4, 0)`: primary tilts `+X` into `(0.445, 2.0)`,
            //      `probe_diag` hits `x = -0.70` (`wall_lat_prog > 1e-3`, `leg_s_long < 0.0`), and
            //      direct `snp -> clamped_np` glides at full speed instead of crawling.
            let start_a = p(-0.6999, 0.20);
            let pref_a = (p(4.0, 0.0) - start_a).normalize() * 2.0;
            let mut agents_a = vec![make_work(1, start_a, 0.34, pref_a, Some(p(4.0, 0.0)))];
            agents_a[0].agent.max_accel = 25.0;
            for (k, &pos) in big_peers.iter().enumerate() {
                agents_a.push(make_work(k as u32 + 2, pos, 0.80, Vec3::ZERO, None));
            }
            let flags_a: Vec<bool> = agents_a
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_a = super::compute_stationary_barrier_bypass(
                0,
                &agents_a,
                &flags_a,
                &tight_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("x=-0.6999 pullback wall glide must succeed");
            assert!(
                b_a.vel.z > 1.9 && b_a.vel.x.abs() < 0.05,
                "x=-0.6999 wall pullback must glide at full speed instead of crawling, got {:?}",
                b_a.vel
            );

            // 13b. Gentle tilted goal `(4, 0.9)` from `(-0.6999, +0.5)` with south wall `z = -0.5`:
            //      `fwd.z > 0` makes `WallHit`'s direct `snp -> clamped_np` chord have
            //      `leg_s_long > 0` (`use_diag: true`), emitting full-speed `+Z` with
            //      `suppress_retreat_halos == false`.
            let south_wall_quad = NavMesh::from_polys(
                vec![p(-0.70, -0.5), p(-0.70, 10.0), p(10.0, 10.0), p(10.0, -0.5)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let start_b = p(-0.6999, 0.5);
            let pref_b = (p(4.0, 0.9) - start_b).normalize() * 2.0;
            let mut agents_b = vec![make_work(1, start_b, 0.34, pref_b, Some(p(4.0, 0.9)))];
            agents_b[0].agent.max_accel = 25.0;
            for (k, &pos) in [p(0.445, 0.0), p(0.445, 1.8)].iter().enumerate() {
                agents_b.push(make_work(k as u32 + 2, pos, 0.80, Vec3::ZERO, None));
            }
            let flags_b: Vec<bool> = agents_b
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_b = super::compute_stationary_barrier_bypass(
                0,
                &agents_b,
                &flags_b,
                &south_wall_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("tilted x=-0.6999 wall glide must succeed");
            assert!(
                b_b.vel.z > 1.9 && b_b.vel.x.abs() < 0.05 && !b_b.suppress_retreat_halos,
                "tilted wall glide must emit full-speed use_diag without suppressing halos, got vel={:?} suppress={}",
                b_b.vel,
                b_b.suppress_retreat_halos
            );
        }

        // 14. Generalized retreat-to-lateral / retreat-to-diagonal turn braking guard: verifies
        //     `step_velocity` cancels excess backward speed within `max_accel * dt` across:
        //     (a) `retreat_perp` residual -> shallow `side_long < 0.0` diagonal (`(-0.744, +0.461)`),
        //     (b) diagonal retreat `(-1.0, +1.01)` (`v_back <= |v_lat|`, `v_back >= safe_dv`) -> `side_long = 0`,
        //     (c) `v_back = 1.2 >= safe_dv` pure `+fwd` brake -> `side_long = 0`,
        //     (d) side-flip `(-0.30, -0.49)` (`v_back < safe_dv`) -> `side_long = 0`.
        {
            // 14a. Residual `-fwd` velocity transitioning onto shallow `side_long < 0.0` diagonal.
            let start_a = p(-0.744, 0.461);
            let fwd_a = (p(4.0, 0.0) - start_a).normalize();
            let pref_a = fwd_a * 2.0;
            let mut agents_a = vec![make_work(1, start_a, 0.34, pref_a, Some(p(4.0, 0.0)))];
            agents_a[0].agent.max_accel = 25.0;
            for (k, &pos) in four_row.iter().enumerate() {
                agents_a.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags_a: Vec<bool> = agents_a
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let baseline_a = super::compute_stationary_barrier_bypass(
                0,
                &agents_a,
                &flags_a,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            let want_back_a = dmath::max(
                0.0,
                -(baseline_a.vel.x * fwd_a.x + baseline_a.vel.z * fwd_a.z),
            );
            agents_a[0].steered_vel = -fwd_a * 0.60;
            let b_a = super::compute_stationary_barrier_bypass(
                0,
                &agents_a,
                &flags_a,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            let stepped_a = super::step_velocity(&agents_a[0], b_a.vel, dt).0;
            let stepped_back_a = -(stepped_a.x * fwd_a.x + stepped_a.z * fwd_a.z);
            assert!(
                stepped_back_a <= want_back_a + 1e-4 && stepped_a.z > 0.3,
                "14a shallow diagonal turn brake leaked backward velocity: stepped={stepped_a:?} back={stepped_back_a} want={want_back_a}"
            );

            // 14b/14c/14d. Transition onto `side_long == 0.0` at `(-0.72, 0.0)` (`fwd = +X`, `max_dv = 25/30 = 0.8333`).
            let make_lat_agents = |steered: Vec3| {
                let mut a = vec![make_work(
                    1,
                    p(-0.72, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(4.0, 0.0)),
                )];
                a[0].agent.max_accel = 25.0;
                a[0].steered_vel = steered;
                for (k, &pos) in four_row.iter().enumerate() {
                    a.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
                }
                a
            };

            // 14b. `v = (-1.0, +1.01)` (`v_back <= |v_lat|`, `v_back >= safe_dv`): full `max_dv` along `+X`.
            let agents_b = make_lat_agents(Vec3::new(-1.0, 0.0, 1.01));
            let flags_b: Vec<bool> = agents_b
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b_b = super::compute_stationary_barrier_bypass(
                0,
                &agents_b,
                &flags_b,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            assert!(!b_b.suppress_retreat_halos);
            let stepped_b = super::step_velocity(&agents_b[0], b_b.vel, dt).0;
            assert!(
                stepped_b.x >= -1.0 + 25.0 * dt - 1e-4 && (stepped_b.z - 1.01).abs() < 1e-4,
                "14b v_back <= |v_lat| must spend full max_dv canceling -X: stepped={stepped_b:?}"
            );

            // 14c. `v = (-1.2, 0.0)` (`v_back >= safe_dv`): pure `+X` brake toward `Vec3::ZERO`.
            let agents_c = make_lat_agents(Vec3::new(-1.2, 0.0, 0.0));
            let b_c = super::compute_stationary_barrier_bypass(
                0,
                &agents_c,
                &flags_b,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            assert_eq!(b_c.vel, Vec3::ZERO);
            let stepped_c = super::step_velocity(&agents_c[0], b_c.vel, dt).0;
            assert!(
                stepped_c.x >= -1.2 + 25.0 * dt - 1e-4 && stepped_c.z.abs() < 1e-5,
                "14c v_back >= safe_dv must brake purely along +X: stepped={stepped_c:?}"
            );

            // 14d. Side-flip `v = (-0.30, -0.49)` (`v_back < safe_dv`): cancels `-X` in 1 tick while turning `+Z`.
            let agents_d = make_lat_agents(Vec3::new(-0.30, 0.0, -0.49));
            let b_d = super::compute_stationary_barrier_bypass(
                0,
                &agents_d,
                &flags_b,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            let stepped_d = super::step_velocity(&agents_d[0], b_d.vel, dt).0;
            assert!(
                stepped_d.x >= -1e-5 && stepped_d.z > 0.25,
                "14d side-flip turn brake must zero -X in 1 tick while advancing +Z: stepped={stepped_d:?}"
            );

            // 14e. High-speed, low-accel coord-scale rounding (`max_speed = 100.0, max_accel = 0.1,
            //      dt = 1/60`, `v = (-0.001, 0, 99.99)`): `2 * max_speed * eps` slack prevents `f32`
            //      rounding of `w(α)` from overshooting `max_dv` and leaking backward velocity.
            let dt60 = 1.0_f32 / 60.0_f32;
            let mut agents_e = make_lat_agents(Vec3::new(-0.001, 0.0, 99.99));
            agents_e[0].agent.max_speed = 100.0;
            agents_e[0].agent.max_accel = 0.1;
            agents_e[0].pref_vel = Vec3::new(100.0, 0.0, 0.0);
            let b_e = super::compute_stationary_barrier_bypass(
                0,
                &agents_e,
                &flags_b,
                &open_quad,
                &[],
                &cfg,
                dt60,
            )
            .unwrap()
            .unwrap();
            let stepped_e = super::step_velocity(&agents_e[0], b_e.vel, dt60).0;
            assert!(
                stepped_e.x >= 0.0,
                "14e high-speed/low-accel safe_dv slack must eliminate -X completely in 1 tick: stepped={stepped_e:?}"
            );

            // 14f. `chosen.side_long < 0.0` with `out_speed < w_spd` (`max_speed = 10.0,
            //      max_accel = 15.0`, `max_dv = 0.50`, `steered_vel = -0.60 * fwd + 8.5 * right`):
            //      setting `max_leg_speed = Some(w_spd)` lets `w(α)` pass through Step 4's speed
            //      cap unclamped so `step_velocity` eliminates backward excess in 1 tick.
            let right_a = Vec3::new(-fwd_a.z, 0.0, fwd_a.x);
            let mut agents_f = vec![make_work(1, start_a, 0.34, fwd_a * 10.0, Some(p(4.0, 0.0)))];
            agents_f[0].agent.max_speed = 10.0;
            agents_f[0].agent.max_accel = 15.0;
            for (k, &pos) in four_row.iter().enumerate() {
                agents_f.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let baseline_f = super::compute_stationary_barrier_bypass(
                0,
                &agents_f,
                &flags_a,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            let out_speed_f = baseline_f
                .max_leg_speed
                .expect("diagonal must be speed-capped");
            let want_back_f = dmath::max(
                0.0,
                -(baseline_f.vel.x * fwd_a.x + baseline_f.vel.z * fwd_a.z),
            );
            assert!(
                out_speed_f < 8.0,
                "14f precondition: baseline out_speed ({out_speed_f}) must lie below lateral speed 8.5"
            );
            agents_f[0].steered_vel = -fwd_a * (want_back_f + 0.25) + right_a * 8.5;
            let b_f = super::compute_stationary_barrier_bypass(
                0,
                &agents_f,
                &flags_a,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .unwrap();
            let w_spd_f = super::dmath::hypot(b_f.vel.x, b_f.vel.z);
            assert!(
                w_spd_f > out_speed_f + 0.1,
                "14f precondition: w_spd ({w_spd_f}) must exceed out_speed ({out_speed_f})"
            );
            let step4_capped =
                super::clamp_xz_length(b_f.vel, b_f.max_leg_speed.expect("w_spd cap"));
            let stepped_f = super::step_velocity(&agents_f[0], step4_capped, dt).0;
            let stepped_back_f = -(stepped_f.x * fwd_a.x + stepped_f.z * fwd_a.z);
            assert!(
                stepped_back_f <= want_back_f + 1e-4,
                "14f out_speed < w_spd must not clobber w(α) turn brake: stepped_back={stepped_back_f} want={want_back_f} cap={:?} w_spd={w_spd_f} out_speed={out_speed_f}",
                b_f.max_leg_speed
            );
        }

        // 15. Non-overlapping `diag_cand == None` (`diag_l == 0.0`, `overlapping_exit_peer == false`)
        //     must probe cheaper `perp_cand` BEFORE `deep_s = -(r_i + 0.55)`: peers at `(0.70, 0.0)`
        //     and `(0.70, -0.68)` (none with `lat_abs > 0` on `+right`, so `diag_l == 0.0`), while
        //     a non-member cylinder at `(0.53, 0.30)` (`r = 0.20`, `r_sum = 0.54`) blocks primary
        //     `side_long == 0.0` (`0.53 < 0.54`) and `p_shoulder` on `+right` while clearing both
        //     `perp_cand` (`x = -0.02 -> 0.55 > 0.54`, `z = 0.86 -> 0.56 > 0.54`) and `deep_s`,
        //     and a south wall at `z = -0.35` seals `-right`. Short `perp_cand` (`back_l = -0.02`)
        //     must win with pure `-X` retreat instead of backing diagonally by `-0.89`.
        {
            let south_sealed = NavMesh::from_polys(
                vec![
                    p(-10.0, -0.35),
                    p(-10.0, 10.0),
                    p(10.0, 10.0),
                    p(10.0, -0.35),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let agents = vec![
                make_work(
                    1,
                    p(0.0, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(4.0, 0.0)),
                ),
                make_work(2, p(0.70, 0.0), 0.34, Vec3::ZERO, None),
                make_work(3, p(0.70, -0.68), 0.34, Vec3::ZERO, None),
            ];
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let obs = vec![crate::query::ObstacleFootprint::from_pose(
                p(0.53, 0.30),
                scrim_core::glam::Quat::IDENTITY,
                crate::types::ObstacleShape::Cylinder,
                Vec3::new(0.20, 1.0, 0.20),
                false,
            )];
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &south_sealed,
                &obs,
                &cfg,
                dt,
            )
            .unwrap()
            .expect("non-overlapping diag_l==0 fallback must pick short perp_cand");
            assert!(
                b.vel.x < -0.3 && b.vel.z.abs() < 1e-4,
                "non-overlapping diag_l==0 must prefer short perp_cand (-X) over deep_s diagonal, got {:?}",
                b.vel
            );
        }

        // 16. `probe_diag` `WallHit` must ALWAYS probe `snp -> clamped_np` (even when a steep
        //     back-wall ray hits far behind `snp` with `wall_lat_prog <= 1e-3`): verifies
        //     (16a) an obstacle `O_perp` blocking `snp -> clamped_np` and `perp_cand`,
        //     (16b) a concave chasm hole blocking `snp -> clamped_np`, and
        //     (16c) a multi-deck split-portal `(poly, y)` mismatch on `direct_np` all fall back
        //     to the validated `snp -> wall_np` leg rather than emitting an unvalidated direct chord.
        {
            let steep_peers = [p(0.0, -0.6), p(0.0, 0.6), p(-1.20, 0.7202)];
            let make_steep_agents = || {
                let mut a = vec![make_work(
                    1,
                    p(-0.5, 0.0),
                    0.34,
                    Vec3::new(2.0, 0.0, 0.0),
                    Some(p(4.0, 0.0)),
                )];
                for (k, &pos) in steep_peers.iter().enumerate() {
                    a.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
                }
                a
            };
            let agents_16 = make_steep_agents();
            let flags_16: Vec<bool> = agents_16
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();

            // 16a. Obstacle `O_perp` at `(-1.92, 0.80)` blocks both `perp_cand` and the direct
            //      chord `snp (-0.5, 0) -> clamped_np (-3.5, 1.58)` while leaving `snp -> wall_np
            //      (-3.5, ~0.00086) -> clamped_np -> p_pass` clear.
            let back_wall_quad = NavMesh::from_polys(
                vec![p(-3.5, -0.35), p(-3.5, 10.0), p(10.0, 10.0), p(10.0, -0.35)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let obs_16a = vec![crate::query::ObstacleFootprint::from_pose(
                p(-1.92, 0.80),
                scrim_core::glam::Quat::IDENTITY,
                crate::types::ObstacleShape::Cylinder,
                Vec3::new(0.34, 1.0, 0.34),
                false,
            )];
            let b_16a = super::compute_stationary_barrier_bypass(
                0,
                &agents_16,
                &flags_16,
                &back_wall_quad,
                &obs_16a,
                &cfg,
                dt,
            )
            .unwrap()
            .expect("16a steep WallHit must emit validated snp -> wall_np leg");
            assert!(
                b_16a.vel.x < -1.95 && b_16a.vel.z.abs() < 0.05,
                "16a must follow validated snp -> wall_np (-X), not blocked snp -> clamped_np diagonal, got {:?}",
                b_16a.vel
            );

            // 16b. Concave C-shaped navmesh with an unwalkable chasm at `x ∈ (-2.5, -1.3) ×
            //      z ∈ (0.45, 1.30)`: `snp -> wall_np (-3.5, ~0.00086) -> clamped_np -> p_pass`
            //      stays on walkable polygons while `snp -> clamped_np` crosses the chasm.
            let chasm_mesh = NavMesh::from_polys(
                vec![
                    // Left vertical bridge `x ∈ [-3.5, -2.5], z ∈ [-0.35, 10.0]`
                    p(-3.5, -0.35), // 0
                    p(-3.5, 10.0),  // 1
                    p(-2.5, 10.0),  // 2
                    p(-2.5, 1.30),  // 3
                    p(-2.5, 0.45),  // 4
                    p(-2.5, -0.35), // 5
                    // Right upper/lower corridors around chasm `(-2.5, -1.3) × (0.45, 1.30)`
                    p(-1.3, 1.30),  // 6
                    p(-1.3, 0.45),  // 7
                    p(-1.3, -0.35), // 8
                    p(-1.3, 10.0),  // 9
                    p(10.0, 10.0),  // 10
                    p(10.0, -0.35), // 11
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3, 4, 5]),   // left corridor
                    PolyInput::new(vec![5, 4, 7, 8]),         // bottom corridor below chasm
                    PolyInput::new(vec![3, 2, 9, 6]),         // top corridor above chasm
                    PolyInput::new(vec![8, 7, 6, 9, 10, 11]), // right arena
                ],
            )
            .unwrap();
            let b_16b = super::compute_stationary_barrier_bypass(
                0,
                &agents_16,
                &flags_16,
                &chasm_mesh,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("16b steep WallHit around concave chasm must succeed");
            assert!(
                b_16b.vel.x < -1.95 && b_16b.vel.z.abs() < 0.05,
                "16b must retreat along validated snp -> wall_np (-X) rather than crossing chasm, got {:?}",
                b_16b.vel
            );

            // 16c. Multi-deck split-portal mesh where `wall_np (-1.95, 0, 2.037) -> clamped_np
            //      (-1.945, +0.05, 2.21) -> p_pass` traverses the upper deck (`poly_high` at
            //      y=+0.05) while direct `snp (-0.5, 0, 0) -> clamped_np` clears all peers and
            //      obstacles and crosses the `x > -1.90` portal onto the unvalidated lower deck
            //      (`poly_low` at y=-1.5): `use_direct_clamp` must reject the `(poly, y)` deck
            //      mismatch and emit `snp -> wall_np` (`vel.x / vel.z ≈ -0.712 < -0.69`, not
            //      `snp -> clamped_np`'s `-0.654`).
            let multi_deck_mesh = NavMesh::from_polys(
                vec![
                    // poly_0a (x ∈ [-1.95, -1.90], z ∈ [-0.35, 2.05], y = 0.0)
                    // & poly_0b (x ∈ [-1.90, 10.0], z ∈ [-0.35, 2.05], y = 0.0)
                    Vec3::new(-1.95, 0.0, -0.35), // 0
                    Vec3::new(-1.95, 0.0, 2.05),  // 1
                    Vec3::new(-1.90, 0.0, 2.05),  // 2
                    Vec3::new(-1.90, 0.0, -0.35), // 3
                    Vec3::new(10.0, 0.0, 2.05),   // 4
                    Vec3::new(10.0, 0.0, -0.35),  // 5
                    // upper ramp & deck (y = +0.05 for z ∈ [2.09, 2.60], west wall tilts +X inward)
                    Vec3::new(-1.95, 0.05, 2.09), // 6
                    Vec3::new(-1.90, 0.05, 2.09), // 7
                    Vec3::new(-1.93, 0.05, 2.60), // 8
                    Vec3::new(-1.90, 0.05, 2.60), // 9
                    Vec3::new(10.0, 0.05, 2.60),  // 10
                    Vec3::new(10.0, 0.05, 2.09),  // 11
                    // lower ramp & deck (y = -1.5 for z ∈ [2.09, 2.60])
                    Vec3::new(-1.95, -1.5, 2.09), // 12
                    Vec3::new(10.0, -1.5, 2.09),  // 13
                    Vec3::new(-1.95, -1.5, 2.60), // 14
                    Vec3::new(10.0, -1.5, 2.60),  // 15
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),     // poly_0a
                    PolyInput::new(vec![3, 2, 4, 5]),     // poly_0b
                    PolyInput::new(vec![1, 6, 7, 2]),     // poly_high_ramp
                    PolyInput::new(vec![6, 8, 9, 7]),     // poly_high_a
                    PolyInput::new(vec![7, 9, 10, 11]),   // poly_high_b
                    PolyInput::new(vec![2, 12, 13, 4]),   // poly_low_ramp
                    PolyInput::new(vec![12, 14, 15, 13]), // poly_low
                ],
            )
            .unwrap();
            let deck_peers = [p(0.0, -0.6), p(0.0, 0.6), p(-0.15, 0.75), p(0.0, 1.35)];
            let mut agents_16c = vec![make_work(
                1,
                p(-0.5, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            )];
            for (k, &pos) in deck_peers.iter().enumerate() {
                agents_16c.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags_16c: Vec<bool> = agents_16c
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            // Low cylinder on `poly_0b` (`y ∈ [0, 0.2]`) blocks `perp_cand` (`x = -0.87`) while
            // leaving `snp -> wall_np`, `wall_np -> clamped_np -> p_pass`, and `snp -> clamped_np`
            // strictly clear so ONLY the `(direct_np.poly, direct_np.pos.y)` deck check rejects it.
            let obs_16c = vec![crate::query::ObstacleFootprint::from_pose(
                p(-0.87, 1.65),
                scrim_core::glam::Quat::IDENTITY,
                crate::types::ObstacleShape::Cylinder,
                Vec3::new(0.05, 0.20, 0.05),
                false,
            )];
            let snp_16c =
                crate::nearest_point(&multi_deck_mesh, p(-0.5, 0.0), cfg.max_vertical_snap, 1)
                    .unwrap()
                    .unwrap();
            let clamped_16c =
                crate::nearest_point(&multi_deck_mesh, p(-2.073, 2.21), cfg.max_vertical_snap, 1)
                    .unwrap()
                    .unwrap();
            assert!((clamped_16c.pos.y - 0.05).abs() < 1e-4);
            let direct_16c = super::barrier_segment_probe(
                &multi_deck_mesh,
                &obs_16c,
                snp_16c,
                clamped_16c.pos,
                0,
                &agents_16c,
                &flags_16c,
                true,
            )
            .unwrap();
            assert!(
                matches!(
                    direct_16c,
                    super::BarrierLegProbe::Clear(dnp)
                        if dnp.poly != clamped_16c.poly && (dnp.pos.y - (-1.5)).abs() < 1e-3
                ),
                "16c precondition: direct chord snp -> clamped_np must return Clear on poly_low (y=-1.5)"
            );
            let b_16c = super::compute_stationary_barrier_bypass(
                0,
                &agents_16c,
                &flags_16c,
                &multi_deck_mesh,
                &obs_16c,
                &cfg,
                dt,
            )
            .unwrap()
            .expect("16c multi-deck WallHit must fall back to snp -> wall_np");
            assert!(
                b_16c.vel.z > 1.5 && (b_16c.vel.x / b_16c.vel.z) < -0.69,
                "16c must reject lower-deck direct chord (-0.654) and emit snp -> wall_np (-0.712), got vel={:?} ratio={}",
                b_16c.vel,
                b_16c.vel.x / b_16c.vel.z
            );
        }

        // 17. Spawn-order invariance when one barrier member hits `ty_s <= 1e-6` (`u_A = (-0.71, 0.69)`)
        //     and another overlaps on the exit side (`u_B = (0.49, 0.01)`), connected to a `+Z` wall
        //     `u_C` at `(0.85, 1.0..=21.0)` so `deep_s` clears `u_A` and emits a `+Z` receding
        //     diagonal (`vel.z > 1.9`) whereas `perp_cand` would emit pure `-X`: dedicated pre-scan
        //     for `overlapping_exit_peer` guarantees both `(u_A, u_B)` and `(u_B, u_A)` spawn orders
        //     pick the exact same `deep_s` receding diagonal bit-for-bit.
        {
            let south_sealed = NavMesh::from_polys(
                vec![
                    p(-10.0, -0.35),
                    p(-10.0, 30.0),
                    p(10.0, 30.0),
                    p(10.0, -0.35),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let u_a = p(-0.71, 0.69);
            let u_b = p(0.49, 0.01);
            let mut ref_bits: Option<[u32; 3]> = None;
            for order in [[u_a, u_b], [u_b, u_a]] {
                let mut agents = vec![
                    make_work(
                        1,
                        p(0.0, 0.0),
                        0.34,
                        Vec3::new(2.0, 0.0, 0.0),
                        Some(p(4.0, 0.0)),
                    ),
                    make_work(2, order[0], 0.34, Vec3::ZERO, None),
                    make_work(3, order[1], 0.34, Vec3::ZERO, None),
                ];
                for k in 0..=20 {
                    agents.push(make_work(
                        k as u32 + 4,
                        p(0.85, (k + 1) as f32),
                        0.34,
                        Vec3::ZERO,
                        None,
                    ));
                }
                let flags: Vec<bool> = agents
                    .iter()
                    .map(super::is_stationary_barrier_peer)
                    .collect();
                let b = super::compute_stationary_barrier_bypass(
                    0,
                    &agents,
                    &flags,
                    &south_sealed,
                    &[],
                    &cfg,
                    dt,
                )
                .unwrap()
                .expect("overlapping_exit_peer + ty_s <= 1e-6 must find receding diagonal");
                assert!(
                    b.vel.x < -0.05 && b.vel.z > 1.9,
                    "expected deep_s receding diagonal regardless of spawn order, got {:?}",
                    b.vel
                );
                let bits = b.vel.to_array().map(f32::to_bits);
                match ref_bits {
                    None => ref_bits = Some(bits),
                    Some(expected) => assert_eq!(
                        bits, expected,
                        "overlapping_exit_peer choice depended on member spawn order"
                    ),
                }
            }
        }

        // 18. Non-vacuousness check for integration test `11c`'s exact hard-overlap soft-halo
        //     geometry (`ai = (-0.66, 0)`, `steered_vel = ZERO`, front peers `(0.01, 0),
        //     (0.01, ±0.68)`, behind soft-halo peer `(-1.362, 0)`): confirms
        //     `compute_stationary_barrier_bypass` emits a validated `diag_cand` retreat with
        //     `suppress_retreat_halos == true` so Step 4a executes the Group 2/3 hard-overlap path.
        {
            let mut agents = vec![make_work(
                1,
                p(-0.66, 0.0),
                0.34,
                Vec3::new(2.0, 0.0, 0.0),
                Some(p(4.0, 0.0)),
            )];
            agents[0].agent.max_accel = 100.0;
            agents[0].steered_vel = Vec3::ZERO;
            for (k, &pos) in [p(0.01, 0.0), p(0.01, -0.68), p(0.01, 0.68), p(-1.362, 0.0)]
                .iter()
                .enumerate()
            {
                agents.push(make_work(k as u32 + 2, pos, 0.34, Vec3::ZERO, None));
            }
            let flags: Vec<bool> = agents
                .iter()
                .map(super::is_stationary_barrier_peer)
                .collect();
            let b = super::compute_stationary_barrier_bypass(
                0,
                &agents,
                &flags,
                &open_quad,
                &[],
                &cfg,
                dt,
            )
            .unwrap()
            .expect("11c geometry must return a validated retreat bypass");
            assert!(
                b.suppress_retreat_halos && b.vel.x < -0.02 && b.vel.z > 1.0,
                "11c geometry must enter suppress_retreat_halos=true diag_cand retreat, got suppress={} vel={:?}",
                b.suppress_retreat_halos,
                b.vel
            );
        }
    }

    #[test]
    fn issue_364_swept_obstacle_clamp_unit_invariants() {
        use crate::query::{SurfaceLeg, move_along_surface, move_along_surface_traced};
        use crate::{NavMesh, NavPoint, ObstacleFootprint, ObstacleShape, PolyInput};
        use scrim_math::glam::Quat;
        use scrim_math::spatial::quat_from_rotation_y;

        let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        let quad = NavMesh::from_polys(
            vec![
                p(-20.0, -20.0),
                p(-20.0, 20.0),
                p(20.0, 20.0),
                p(20.0, -20.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();

        // 1. `move_along_surface_traced` matches `move_along_surface` bit-for-bit across
        //    single wall-slide, multi-wall 90-degree corner, non-planar warped quad fan splits,
        //    and a 2-poly stepped vertical riser, emitting continuous polylines throughout.
        {
            let assert_traced_parity =
                |mesh: &NavMesh, start: NavPoint, target: Vec3| -> (NavPoint, Vec<SurfaceLeg>) {
                    let plain = move_along_surface(mesh, start, target, u32::MAX).unwrap();
                    let mut legs = Vec::new();
                    let traced =
                        move_along_surface_traced(mesh, start, target, u32::MAX, &mut legs)
                            .unwrap();
                    assert_eq!(traced.poly, plain.poly);
                    assert_eq!(
                        traced.pos.to_array().map(f32::to_bits),
                        plain.pos.to_array().map(f32::to_bits)
                    );
                    assert!(!legs.is_empty());
                    assert_eq!(legs[0].a, start.pos);
                    assert_eq!(legs.last().unwrap().b, traced.pos);
                    for w in legs.windows(2) {
                        assert_eq!(
                            w[0].b, w[1].a,
                            "traced legs must be continuous without synthetic gaps: {legs:?}"
                        );
                    }
                    (traced, legs)
                };

            // 1a. Single wall-slide.
            let (_, legs_1a) = assert_traced_parity(
                &quad,
                NavPoint {
                    pos: p(0.0, 20.0),
                    poly: 0,
                    dist_sq: 0.0,
                },
                p(2.0, 21.0),
            );
            assert!(
                legs_1a.len() >= 2,
                "single wall-slide should emit >= 2 legs: {legs_1a:?}"
            );
            assert!(
                legs_1a
                    .iter()
                    .all(|l| !((l.b.x - l.a.x).abs() < 1e-5 && (l.b.z - l.a.z) < -1e-5)),
                "single wall-slide must not emit a synthetic inward -Z wall-pullback spike leg: {legs_1a:?}"
            );
            // 1b. Multi-wall 90-degree corner (hits +Z wall, slides into +X wall).
            let (_, legs_1b) = assert_traced_parity(
                &quad,
                NavPoint {
                    pos: p(19.0, 19.0),
                    poly: 0,
                    dist_sq: 0.0,
                },
                p(23.0, 22.0),
            );
            assert!(
                legs_1b.len() >= 2,
                "multi-wall corner slide should emit >= 2 legs: {legs_1b:?}"
            );
            assert!(
                legs_1b[..legs_1b.len() - 1].iter().all(|l| {
                    let dx = l.b.x - l.a.x;
                    let dz = l.b.z - l.a.z;
                    !((dx.abs() < 1e-5 && dz < -1e-5) || (dz.abs() < 1e-5 && dx < -1e-5))
                }),
                "multi-wall corner slide must not emit a synthetic intermediate inward perpendicular pullback spike leg: {legs_1b:?}"
            );
            // 1c. Non-planar warped quad (splits across internal fan diagonal) fed into clamp.
            let warped = NavMesh::from_polys(
                vec![
                    Vec3::new(-5.0, 0.0, -5.0),
                    Vec3::new(-5.0, 0.0, 5.0),
                    Vec3::new(5.0, 1.5, 5.0),
                    Vec3::new(5.0, 0.0, -5.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let (warped_np, warped_legs) = assert_traced_parity(
                &warped,
                NavPoint {
                    pos: Vec3::new(-4.0, 0.0, 4.0),
                    poly: 0,
                    dist_sq: 0.0,
                },
                Vec3::new(4.0, 0.0, -4.0),
            );
            assert!(
                warped_legs.len() >= 2,
                "non-planar quad crossing fan diagonal should emit >= 2 sub-legs: {warped_legs:?}"
            );
            let warped_post = [ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.25, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 1.0, 0.2),
                false,
            )];
            let warped_cands = super::lanes::Obstacles::new(&warped_post, [0.1]);
            let (warped_clamped, _) = super::clamp_surface_legs_by_obstacles(
                &warped,
                &warped_legs,
                warped_np.pos,
                Some(warped_np),
                0.1,
                &warped_cands,
                true,
            );
            assert!(
                warped_clamped.x < 0.0 && warped_clamped.z > 0.0,
                "warped-quad fan legs must clamp on near side of post: {warped_clamped:?}"
            );
            assert!(warped_post[0].push_out_xz(warped_clamped, 0.1).is_none());
            // 1d. 2-poly stepped vertical riser (`y = 0` -> `y = 2` across portal at `x = 0`).
            let stepped = NavMesh::from_raw_parts(
                vec![
                    Vec3::new(-5.0, 0.0, -5.0),
                    Vec3::new(-5.0, 0.0, 5.0),
                    Vec3::new(0.0, 0.0, 5.0),
                    Vec3::new(0.0, 0.0, -5.0),
                    Vec3::new(0.0, 2.0, -5.0),
                    Vec3::new(0.0, 2.0, 5.0),
                    Vec3::new(5.0, 2.0, 5.0),
                    Vec3::new(5.0, 2.0, -5.0),
                ],
                vec![
                    crate::mesh::RawPolySpec {
                        verts: vec![0, 1, 2, 3],
                        neighbors: vec![None, None, Some(1), None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                    crate::mesh::RawPolySpec {
                        verts: vec![4, 5, 6, 7],
                        neighbors: vec![Some(0), None, None, None],
                        area_mask: 1,
                        cost_mul: 1.0,
                    },
                ],
                1,
            )
            .unwrap();
            let (stepped_np, stepped_legs) = assert_traced_parity(
                &stepped,
                NavPoint {
                    pos: Vec3::new(-1.0, 0.0, 0.0),
                    poly: 0,
                    dist_sq: 0.0,
                },
                Vec3::new(2.0, 0.0, 0.0),
            );
            assert!(
                stepped_legs.iter().any(|l| l.is_riser),
                "stepped portal walk must emit a riser leg: {stepped_legs:?}"
            );
            // Feeding real `move_along_surface_traced` stepped legs into `clamp_surface_legs_by_obstacles`
            // stops cleanly on pre-riser poly 0 both when exiting the upper post AND when ending
            // inside the near half-space of an upper-deck post right after the riser.
            let upper_post = [ObstacleFootprint::from_pose(
                Vec3::new(0.0, 2.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.25, 0.4, 0.25),
                false,
            )];
            let upper_cands = super::lanes::Obstacles::new(&upper_post, [0.1]);
            let (clamped_step, clamped_step_np) = super::clamp_surface_legs_by_obstacles(
                &stepped,
                &stepped_legs,
                stepped_np.pos,
                Some(stepped_np),
                0.1,
                &upper_cands,
                true,
            );
            assert_eq!(clamped_step, Vec3::new(0.0, 0.0, 0.0));
            assert_eq!(clamped_step_np.unwrap().poly, 0);

            let (near_step_np, near_step_legs) = assert_traced_parity(
                &stepped,
                NavPoint {
                    pos: Vec3::new(-0.5, 0.0, 0.0),
                    poly: 0,
                    dist_sq: 0.0,
                },
                Vec3::new(0.05, 0.0, 0.0),
            );
            let near_upper = [ObstacleFootprint::from_pose(
                Vec3::new(0.20, 2.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.25, 0.4, 0.25),
                false,
            )];
            let near_upper_cands = super::lanes::Obstacles::new(&near_upper, [0.1]);
            let (clamped_near_step, clamped_near_np) = super::clamp_surface_legs_by_obstacles(
                &stepped,
                &near_step_legs,
                near_step_np.pos,
                Some(near_step_np),
                0.1,
                &near_upper_cands,
                true,
            );
            assert_eq!(clamped_near_step, Vec3::new(0.0, 0.0, 0.0));
            assert_eq!(clamped_near_np.unwrap().poly, 0);
        }

        // 2. Cylinder crossing regimes: clear-to-clear, center landing, far-hemisphere landing,
        //    exact-rim start, near-hemisphere grazing slide (untouched), and already-overlapping
        //    start (untouched so push-out escapes).
        let cyl = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.05, 1.0, 0.05),
            false,
        );
        let cyl_obs = [cyl];
        let cyl_cands = super::lanes::Obstacles::new(&cyl_obs, [0.1]);
        let r = 0.1_f32;
        for (label, a, b, expect_clamped) in [
            ("clear_to_clear", p(-0.25, 0.0), p(0.25, 0.0), true),
            ("exact_center", p(-0.25, 0.0), p(0.0, 0.0), true),
            ("far_hemisphere", p(-0.25, 0.0), p(0.04, 0.0), true),
            ("exact_rim_start", p(-0.15, 0.0), p(0.25, 0.0), true),
            ("near_hemisphere_graze", p(-0.25, 0.0), p(-0.12, 0.0), false),
            ("already_overlapping", p(-0.08, 0.0), p(0.25, 0.0), false),
            ("genuine_tangent", p(-0.25, 0.15), p(0.25, 0.15), false),
        ] {
            let legs = [SurfaceLeg {
                poly: Some(0),
                a,
                b,
                is_riser: false,
            }];
            let moved_np = Some(NavPoint {
                pos: b,
                poly: 0,
                dist_sq: 0.0,
            });
            let (out, out_np) = super::clamp_surface_legs_by_obstacles(
                &quad, &legs, b, moved_np, r, &cyl_cands, true,
            );
            assert!(out_np.is_some());
            if expect_clamped {
                assert!(
                    out.x <= -0.15 + 1e-5,
                    "{label}: expected clamp on near side <= -0.15, got {out:?}"
                );
                assert!(
                    cyl.push_out_xz(out, r).is_none(),
                    "{label}: clamped point must be clear: {out:?}"
                );
                assert!(
                    cyl.blocked_interval_on_segment(a, out, r).is_none(),
                    "{label}: clamped sub-segment must never enter cylinder: a={a:?} out={out:?}"
                );
            } else {
                assert_eq!(out, b, "{label}: should leave moved_pos untouched");
            }
        }

        // 3. Box crossing regimes: rotated thin box clear-to-clear, square box perpendicular-zone
        //    core crossing (`(-0.25, 0.02) -> (+0.02, 0.03)`), and skinny-box rounded-corner
        //    near-side graze (must NOT false-positive).
        {
            let rot_box = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.8),
                false,
            );
            let obs = [rot_box];
            let cands = super::lanes::Obstacles::new(&obs, [0.1]);
            let a = p(-0.5, 0.0);
            let b = p(0.5, 0.0);
            let legs = [SurfaceLeg {
                poly: Some(0),
                a,
                b,
                is_riser: false,
            }];
            let (out, _) =
                super::clamp_surface_legs_by_obstacles(&quad, &legs, b, None, r, &cands, false);
            assert!(
                out.x < 0.0,
                "rotated thin box must clamp near side: {out:?}"
            );
            assert!(rot_box.push_out_xz(out, r).is_none());
            assert!(rot_box.blocked_interval_on_segment(a, out, r).is_none());

            let sq_box = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.05),
                false,
            );
            let sq_obs = [sq_box];
            let sq_cands = super::lanes::Obstacles::new(&sq_obs, [0.1]);
            let a = p(-0.25, 0.02);
            let b = p(0.02, 0.03);
            let legs = [SurfaceLeg {
                poly: Some(0),
                a,
                b,
                is_riser: false,
            }];
            let (out, _) =
                super::clamp_surface_legs_by_obstacles(&quad, &legs, b, None, r, &sq_cands, false);
            assert!(
                out.x <= -0.15 + 1e-5,
                "box core perpendicular-Voronoi midline crossing must clamp: {out:?}"
            );
            assert!(sq_box.push_out_xz(out, r).is_none());

            let skinny_box = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 5.0),
                false,
            );
            let sk_obs = [skinny_box];
            let sk_cands = super::lanes::Obstacles::new(&sk_obs, [0.1]);
            for (label, a, b) in [
                ("flat_corner_graze", p(-0.16, 5.04), p(-0.14, -4.90)),
                ("steep_corner_graze", p(-0.125, 5.075), p(-0.14, -4.90)),
            ] {
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) = super::clamp_surface_legs_by_obstacles(
                    &quad, &legs, b, None, r, &sk_cands, false,
                );
                assert_eq!(
                    out, b,
                    "{label}: shallow near-side graze along skinny box from rounded corner must not clamp"
                );
            }

            // Near-corner midline crossings & corner-to-far-corner opposite-face crossings
            // (thin wall, wide box, square box, plus 45-degree rotated equivalents).
            let thin_wall = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.50),
                false,
            );
            let wide_box = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(5.0, 1.0, 0.50),
                false,
            );
            let tw_obs = [thin_wall];
            let tw_cands = super::lanes::Obstacles::new(&tw_obs, [0.1]);
            let wb_obs = [wide_box];
            let wb_cands = super::lanes::Obstacles::new(&wb_obs, [0.1]);
            for (label, obs_fp, cands, a, b, max_near_x) in [
                (
                    "thin_wall_core_midline",
                    &thin_wall,
                    &tw_cands,
                    p(-0.16, 0.5005),
                    p(0.049, 0.4995),
                    -0.1499_f32,
                ),
                (
                    "thin_wall_cap_midline",
                    &thin_wall,
                    &tw_cands,
                    p(-0.16, 0.5005),
                    p(0.049, 0.505),
                    -0.1499_f32,
                ),
                (
                    "sq_box_near_corner_core",
                    &sq_box,
                    &sq_cands,
                    p(-0.16, 0.0505),
                    p(0.049, 0.0495),
                    -0.1499_f32,
                ),
                (
                    "thin_wall_a2_far_corner",
                    &thin_wall,
                    &tw_cands,
                    p(-0.13, 0.565),
                    p(0.065, 0.585),
                    -0.05_f32,
                ),
                (
                    "thin_wall_b_far_corner",
                    &thin_wall,
                    &tw_cands,
                    p(-0.125, 0.580),
                    p(0.10, 0.57),
                    -0.05_f32,
                ),
                (
                    "thin_wall_c_45deg_far_corner",
                    &thin_wall,
                    &tw_cands,
                    p(-0.125, 0.57071068),
                    p(0.08, 0.57071068),
                    -0.05_f32,
                ),
                (
                    "wide_box_a2_far_corner",
                    &wide_box,
                    &wb_cands,
                    p(-5.08, 0.565),
                    p(5.015, 0.585),
                    -5.0_f32,
                ),
                (
                    "wide_box_b_far_corner",
                    &wide_box,
                    &wb_cands,
                    p(-5.075, 0.580),
                    p(5.05, 0.57),
                    -5.0_f32,
                ),
            ] {
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) =
                    super::clamp_surface_legs_by_obstacles(&quad, &legs, b, None, r, cands, false);
                assert!(
                    out.x <= max_near_x + 1e-4,
                    "{label}: crossing must clamp on near side (<= {max_near_x}), got {out:?}"
                );
                assert!(obs_fp.push_out_xz(out, r).is_none());
                assert!(obs_fp.blocked_interval_on_segment(a, out, r).is_none());
            }

            // Rotated 45-degree variants of A2, B, and C opposite-face corner crossings.
            let q45 = quat_from_rotation_y(std::f32::consts::FRAC_PI_4);
            let rot_thin = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                q45,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.50),
                false,
            );
            let rot_thin_obs = [rot_thin];
            let rot_thin_cands = super::lanes::Obstacles::new(&rot_thin_obs, [0.1]);
            for (label, a_loc, b_loc) in [
                ("rot45_a2", p(-0.13, 0.565), p(0.065, 0.585)),
                ("rot45_b", p(-0.125, 0.580), p(0.10, 0.57)),
                ("rot45_c", p(-0.125, 0.57071068), p(0.08, 0.57071068)),
            ] {
                let a = q45 * a_loc;
                let b = q45 * b_loc;
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &legs,
                    b,
                    None,
                    r,
                    &rot_thin_cands,
                    false,
                );
                let out_local_x = out.x * rot_thin.axis_x.x + out.z * rot_thin.axis_x.z;
                assert!(
                    out_local_x <= -0.05 + 1e-4,
                    "{label}: rotated opposite-face crossing must clamp on near side, got out={out:?} local_x={out_local_x}"
                );
                assert!(rot_thin.push_out_xz(out, r).is_none());
                assert!(rot_thin.blocked_interval_on_segment(a, out, r).is_none());
            }

            // Flat-face (+Z) entries cutting diagonally through the solid core and exiting onto
            // a perpendicular (±X) face (`dot == 0.0`), both `!in_core` and `in_core`, plus a
            // 45-degree rotated variant and a same-face `in_core` control that remains allowed.
            let unit_sq_box = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 0.5),
                false,
            );
            let usq_obs = [unit_sq_box];
            let usq_cands = super::lanes::Obstacles::new(&usq_obs, [0.1]);
            for (label, obs_fp, cands, a, b, min_near_z) in [
                (
                    "wide_box_flat_to_perp_outside_core",
                    &wide_box,
                    &wb_cands,
                    p(-4.99, 0.601),
                    p(5.09, 0.001),
                    0.60_f32,
                ),
                (
                    "wide_box_flat_to_perp_in_core",
                    &wide_box,
                    &wb_cands,
                    p(-4.99, 0.601),
                    p(4.99, 0.001),
                    0.60_f32,
                ),
                (
                    "sq_box_flat_to_perp",
                    &unit_sq_box,
                    &usq_cands,
                    p(-0.49, 0.601),
                    p(0.59, 0.001),
                    0.60_f32,
                ),
                (
                    "sq_box_flat_to_perp_in_core",
                    &unit_sq_box,
                    &usq_cands,
                    p(-0.49, 0.601),
                    p(0.49, 0.001),
                    0.60_f32,
                ),
                (
                    "thin_wall_flat_to_perp",
                    &thin_wall,
                    &tw_cands,
                    p(-0.049, 0.601),
                    p(0.14, 0.001),
                    0.60_f32,
                ),
                (
                    "thin_wall_flat_to_perp_in_core",
                    &thin_wall,
                    &tw_cands,
                    p(-0.049, 0.601),
                    p(0.04, 0.001),
                    0.60_f32,
                ),
                // Corner-cap entries cutting through the flat `+Z` solid face into the core
                // and ending in the `+X` Voronoi zone (Pass 4 P1-1).
                (
                    "unit_sq_corner_cap_to_core_perp",
                    &unit_sq_box,
                    &usq_cands,
                    p(0.501, 0.6005),
                    p(0.01, 0.001),
                    0.599_f32,
                ),
                (
                    "wide_box_corner_cap_to_core_perp",
                    &wide_box,
                    &wb_cands,
                    p(5.001, 0.6005),
                    p(4.51, 0.001),
                    0.599_f32,
                ),
                (
                    "thin_wall_corner_cap_to_core_perp",
                    &thin_wall,
                    &tw_cands,
                    p(0.051, 0.6005),
                    p(0.001, 0.001),
                    0.599_f32,
                ),
                (
                    "skinny_box_corner_cap_to_core_perp",
                    &skinny_box,
                    &sk_cands,
                    p(0.051, 5.1005),
                    p(0.001, 4.90),
                    5.099_f32,
                ),
            ] {
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) =
                    super::clamp_surface_legs_by_obstacles(&quad, &legs, b, None, r, cands, false);
                assert!(
                    out.z >= min_near_z - 1e-4,
                    "{label}: crossing must clamp on near +Z side (>= {min_near_z}), got {out:?}"
                );
                assert!(obs_fp.push_out_xz(out, r).is_none());
                assert!(obs_fp.blocked_interval_on_segment(a, out, r).is_none());
            }

            // 1-ULP `t0_enter` downward rounding pushing a strictly flat `+Z` entry past `hx`
            // on `wide_box` with `r = 0.125` (Pass 4 P1-1 Case 2).
            {
                let a = p(6.72_f32.next_down().next_down(), 2.875);
                let b = p(4.57_f32, 0.0625);
                let r125 = 0.125_f32;
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) = super::clamp_surface_legs_by_obstacles(
                    &quad, &legs, b, None, r125, &wb_cands, false,
                );
                assert!(
                    out.z >= 0.625 - 1e-4,
                    "1-ULP t0_enter flat-face core plunge must clamp on +Z side, got {out:?}"
                );
                assert!(wide_box.push_out_xz(out, r125).is_none());
                assert!(wide_box.blocked_interval_on_segment(a, out, r125).is_none());
            }

            // Multi-leg `move_along_surface_traced` slanted-wall slides slicing across two
            // solid-core faces of `wide_box` (Pass 4 P1-2 Counterexamples A and B).
            {
                // Counterexample A: leg 0 enters `+Z` core to `(4.50, 0.20)`, leg 1 slices out
                // the solid `+X` face into the `NE` corner cap `(5.085, 0.538)`.
                let wall_a = NavMesh::from_polys(
                    vec![
                        p(-10.0, -8.171_579),
                        p(-10.0, 10.0),
                        p(10.0, 10.0),
                        p(10.0, 3.375_426),
                    ],
                    &[PolyInput::new(vec![0, 1, 2, 3])],
                )
                .unwrap();
                let start_a = NavPoint {
                    pos: p(4.099, 0.601),
                    poly: 0,
                    dist_sq: 0.0,
                };
                let target_a = p(4.099 + 2.2465, 0.601 - 2.2465);
                let mut legs_a = Vec::new();
                let moved_a =
                    move_along_surface_traced(&wall_a, start_a, target_a, u32::MAX, &mut legs_a)
                        .unwrap();
                assert!(
                    legs_a.len() >= 2 && moved_a.pos.x > 5.0,
                    "Counterexample A precondition must slide past x=5.0: moved={moved_a:?} legs={legs_a:?}"
                );
                let (out_a, _) = super::clamp_surface_legs_by_obstacles(
                    &wall_a,
                    &legs_a,
                    moved_a.pos,
                    Some(moved_a),
                    r,
                    &wb_cands,
                    true,
                );
                assert!(
                    out_a.z >= 0.60 - 1e-4,
                    "Counterexample A must clamp on +Z entry before slicing out +X face: out={out_a:?}"
                );
                assert!(wide_box.push_out_xz(out_a, r).is_none());
                assert!(
                    wide_box
                        .blocked_interval_on_segment(start_a.pos, out_a, r)
                        .is_none()
                );

                // Counterexample B: leg 0 hits slanted wall at `(5.085, 0.45)` (`!in_core`), leg 1
                // slices straight across the `[+X -> +Z]` solid corner to `(4.50, 0.53)` (`!in_core`).
                let wall_b = NavMesh::from_polys(
                    vec![
                        p(-10.0, 2.512_906),
                        p(-10.0, 10.0),
                        p(10.0, 10.0),
                        p(10.0, -0.222_137),
                    ],
                    &[PolyInput::new(vec![0, 1, 2, 3])],
                )
                .unwrap();
                let start_b = NavPoint {
                    pos: p(5.105, 0.53),
                    poly: 0,
                    dist_sq: 0.0,
                };
                let target_b = p(5.105 - 1.3356, 0.53 - 5.3424);
                let mut legs_b = Vec::new();
                let moved_b =
                    move_along_surface_traced(&wall_b, start_b, target_b, u32::MAX, &mut legs_b)
                        .unwrap();
                assert!(
                    legs_b.len() >= 2 && moved_b.pos.x < 4.7 && moved_b.pos.z > 0.5,
                    "Counterexample B precondition must slice core corner to +Z slab: moved={moved_b:?} legs={legs_b:?}"
                );
                let (out_b, _) = super::clamp_surface_legs_by_obstacles(
                    &wall_b,
                    &legs_b,
                    moved_b.pos,
                    Some(moved_b),
                    r,
                    &wb_cands,
                    true,
                );
                assert!(
                    out_b.x >= 5.095,
                    "Counterexample B must clamp at NE entry before slicing [+X -> +Z] corner: out={out_b:?}"
                );
                assert!(wide_box.push_out_xz(out_b, r).is_none());
                assert!(
                    wide_box
                        .blocked_interval_on_segment(start_b.pos, out_b, r)
                        .is_none()
                );
            }

            // 45-degree rotated `unit_sq_box` flat-face-to-perp-face crossing.
            let rot_sq = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                q45,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 0.5),
                false,
            );
            let rot_sq_obs = [rot_sq];
            let rot_sq_cands = super::lanes::Obstacles::new(&rot_sq_obs, [0.1]);
            {
                let a = q45 * p(-0.49, 0.601);
                let b = q45 * p(0.59, 0.001);
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &legs,
                    b,
                    None,
                    r,
                    &rot_sq_cands,
                    false,
                );
                let out_local_z = out.x * rot_sq.axis_z.x + out.z * rot_sq.axis_z.z;
                assert!(
                    out_local_z >= 0.60 - 1e-4,
                    "rot45 sq_box flat-to-perp must clamp on near local +Z side, got out={out:?} local_z={out_local_z}"
                );
                assert!(rot_sq.push_out_xz(out, r).is_none());
                assert!(rot_sq.blocked_interval_on_segment(a, out, r).is_none());
            }

            // Same-face `in_core` shallow dip (`dot == 1.0`) remains allowed for smooth push-out.
            {
                let a = p(-0.01, 0.601);
                let b = p(0.01, 0.49);
                let legs = [SurfaceLeg {
                    poly: Some(0),
                    a,
                    b,
                    is_riser: false,
                }];
                let (out, _) = super::clamp_surface_legs_by_obstacles(
                    &quad, &legs, b, None, r, &tw_cands, false,
                );
                assert_eq!(
                    out, b,
                    "same-face shallow in_core dip must remain allowed for smooth push-out"
                );
            }

            // Pass 5 P1 regressions: vertical `y_lo`/`y_hi` sloped-ramp entries into Box and
            // Cylinder interiors, 2-leg ramp knee ending at exact `y == y_lo`, and `r == 0.0`
            // rotated-box face boundary start.
            {
                // Counterexample 1: ascending `y_lo = -1.5` and descending `y_hi = +1.5` ramp
                // entries on both `unit_sq_box` and `wide_box`.
                for (label, obs_fp, cands, a, b, expect_below) in [
                    (
                        "unit_sq_y_lo_asc",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(-0.40, -1.52, 0.45),
                        Vec3::new(0.55, -1.425, 0.45),
                        true,
                    ),
                    (
                        "unit_sq_y_hi_desc",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(-0.40, 1.52, 0.45),
                        Vec3::new(0.55, 1.425, 0.45),
                        false,
                    ),
                    (
                        "wide_box_y_lo_asc",
                        &wide_box,
                        &wb_cands,
                        Vec3::new(-2.0, -1.52, 0.45),
                        Vec3::new(5.05, -1.425, 0.45),
                        true,
                    ),
                    // Pass 6 P1 #1: `leg.a` outside `[-hx, hx] × [-hz, hz]` in XZ entering
                    // vertically through `y_lo`/`y_hi` straight into the solid core.
                    (
                        "unit_sq_y_lo_outside_core_asc",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(0.0, -1.535, 0.55),
                        Vec3::new(0.0, -1.481, 0.01),
                        true,
                    ),
                    (
                        "unit_sq_y_hi_outside_core_desc",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(0.0, 1.535, 0.55),
                        Vec3::new(0.0, 1.481, 0.01),
                        false,
                    ),
                    (
                        "unit_sq_y_lo_clear_y_and_xz_asc",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(0.0, -1.59, 0.62),
                        Vec3::new(0.0, -1.482, 0.01),
                        true,
                    ),
                    (
                        "wide_box_y_lo_outside_core_diag",
                        &wide_box,
                        &wb_cands,
                        Vec3::new(-0.5, -1.535, 0.55),
                        Vec3::new(0.5, -1.481, 0.01),
                        true,
                    ),
                ] {
                    let legs = [SurfaceLeg {
                        poly: None,
                        a,
                        b,
                        is_riser: false,
                    }];
                    let (out, _) = super::clamp_surface_legs_by_obstacles(
                        &quad, &legs, b, None, r, cands, false,
                    );
                    if expect_below {
                        assert!(
                            out.y < -1.5,
                            "{label}: y_lo entry must clamp strictly below -1.5: out={out:?}"
                        );
                    } else {
                        assert!(
                            out.y > 1.5,
                            "{label}: y_hi entry must clamp strictly above +1.5: out={out:?}"
                        );
                    }
                    assert!(obs_fp.push_out_xz(out, r).is_none());
                    assert!(obs_fp.blocked_interval_on_segment(a, out, r).is_none());
                }

                // Counterexample 2: 2-leg ramp knee ending at exact `y == y_lo = -1.50`.
                let knee_legs = [
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(-0.40, -1.52, 0.45),
                        b: Vec3::new(-0.40, -1.50, 0.45),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(-0.40, -1.50, 0.45),
                        b: Vec3::new(0.55, -1.49, 0.45),
                        is_riser: false,
                    },
                ];
                let (out_knee, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &knee_legs,
                    knee_legs[1].b,
                    None,
                    r,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_knee.y < -1.5,
                    "2-leg knee at exact y==y_lo must clamp clear below -1.5: out={out_knee:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_knee, r).is_none());

                // Counterexample 3: `r == 0.0` rotated-box exact/near-face start crossing into
                // the `+Z` Voronoi zone (explicitly asserting clear start precondition).
                let mut a_rot_face = q45 * p(-0.5, 0.495);
                if rot_sq.push_out_xz(a_rot_face, 0.0).is_some() {
                    a_rot_face -= rot_sq.axis_x * 1e-6;
                }
                assert!(
                    rot_sq.push_out_xz(a_rot_face, 0.0).is_none(),
                    "Counterexample 3 precondition: start must be clear at r==0"
                );
                let b_rot_face = q45 * p(-0.49, 0.495);
                let legs_r0 = [SurfaceLeg {
                    poly: None,
                    a: a_rot_face,
                    b: b_rot_face,
                    is_riser: false,
                }];
                let (out_r0, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &legs_r0,
                    b_rot_face,
                    None,
                    0.0,
                    &rot_sq_cands,
                    false,
                );
                let out_r0_lx = out_r0.x * rot_sq.axis_x.x + out_r0.z * rot_sq.axis_x.z;
                assert!(
                    out_r0_lx <= -0.5 + 1e-5,
                    "r==0 rotated box face entry must not penetrate into +Z Voronoi zone: out={out_r0:?} lx={out_r0_lx}"
                );
                assert!(rot_sq.push_out_xz(out_r0, 0.0).is_none());
                assert!(
                    rot_sq
                        .blocked_interval_on_segment(a_rot_face, out_r0, 0.0)
                        .is_none()
                );

                // Symmetric Cylinder vertical `y_lo` interior ramp entry (standard + tiny `pen=5e-5`
                // sub-`1e-4` exact `f64` entry).
                let wide_cyl = ObstacleFootprint::from_pose(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    false,
                );
                let wc_obs = [wide_cyl];
                let wc_cands = super::lanes::Obstacles::new(&wc_obs, [0.1]);
                let a_cyl = Vec3::new(-0.30, -1.52, 0.40);
                let b_cyl = Vec3::new(0.30, -1.42, 0.40);
                let cyl_legs = [SurfaceLeg {
                    poly: None,
                    a: a_cyl,
                    b: b_cyl,
                    is_riser: false,
                }];
                let (out_cyl, _) = super::clamp_surface_legs_by_obstacles(
                    &quad, &cyl_legs, b_cyl, None, r, &wc_cands, false,
                );
                assert!(
                    out_cyl.y < -1.5,
                    "Cylinder y_lo vertical ramp entry must clamp strictly below -1.5: out={out_cyl:?}"
                );
                assert!(wide_cyl.push_out_xz(out_cyl, r).is_none());
                assert!(
                    wide_cyl
                        .blocked_interval_on_segment(a_cyl, out_cyl, r)
                        .is_none()
                );

                let a_tiny = Vec3::new(-0.09995, -1.52, 0.0);
                let b_tiny = Vec3::new(-0.09995, -1.48, 0.0);
                let tiny_legs = [SurfaceLeg {
                    poly: None,
                    a: a_tiny,
                    b: b_tiny,
                    is_riser: false,
                }];
                let (out_tiny, _) = super::clamp_surface_legs_by_obstacles(
                    &quad, &tiny_legs, b_tiny, None, 0.05, &cyl_cands, false,
                );
                assert!(
                    out_tiny.y < -1.5,
                    "tiny cylinder exact f64 y_lo entry (pen=5e-5) must clamp strictly below -1.5: out={out_tiny:?}"
                );
                assert!(cyl.push_out_xz(out_tiny, 0.05).is_none());
                assert!(
                    cyl.blocked_interval_on_segment(a_tiny, out_tiny, 0.05)
                        .is_none()
                );

                // Steep long leg (`d_q << d_p`) must match `query::clip_y_plane` precision without
                // `a + t * (b - a)` cancellation when entering `y_lo = -1.5`.
                let a_steep_cyl = Vec3::new(0.0, -100_000.0, 100_000.0);
                let b_steep_cyl = Vec3::new(-0.1499999, -1.499999, 0.0);
                assert!(cyl.push_out_xz(a_steep_cyl, r).is_none());
                assert!(
                    cyl.blocked_interval_on_segment(a_steep_cyl, b_steep_cyl, r)
                        .is_some()
                );
                let steep_cyl_legs = [SurfaceLeg {
                    poly: None,
                    a: a_steep_cyl,
                    b: b_steep_cyl,
                    is_riser: false,
                }];
                let (out_steep_cyl, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &steep_cyl_legs,
                    b_steep_cyl,
                    None,
                    r,
                    &cyl_cands,
                    false,
                );
                assert!(
                    out_steep_cyl.y < -1.5,
                    "steep long-leg cylinder y_lo entry must clamp strictly below -1.5: out={out_steep_cyl:?}"
                );
                assert!(cyl.push_out_xz(out_steep_cyl, r).is_none());
                assert!(
                    cyl.blocked_interval_on_segment(a_steep_cyl, out_steep_cyl, r)
                        .is_none()
                );

                let a_steep_box = Vec3::new(0.0, -100_000.0, 100_000.0);
                let b_steep_box = Vec3::new(0.0, -1.499999, 0.49999);
                assert!(unit_sq_box.push_out_xz(a_steep_box, 0.0).is_none());
                assert!(
                    unit_sq_box
                        .blocked_interval_on_segment(a_steep_box, b_steep_box, 0.0)
                        .is_some()
                );
                let steep_box_legs = [SurfaceLeg {
                    poly: None,
                    a: a_steep_box,
                    b: b_steep_box,
                    is_riser: false,
                }];
                let (out_steep_box, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &steep_box_legs,
                    b_steep_box,
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_steep_box.y < -1.5,
                    "steep long-leg box y_lo entry must clamp strictly below -1.5: out={out_steep_box:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_steep_box, 0.0).is_none());
                assert!(
                    unit_sq_box
                        .blocked_interval_on_segment(a_steep_box, out_steep_box, 0.0)
                        .is_none()
                );
            }

            // Pass 7 exact-corner solid-core tie regressions (`first_core_mask` sets both
            // orthogonal faces): approaches predominantly from one face must clamp instead of
            // tunneling through the corner and ejecting out the perpendicular face (both `r > 0`
            // and `r == 0`, axis-aligned and rotated), while shallow 45-degree corner dips and
            // same-face 2-leg corner slides stay unclamped.
            {
                let r_exact = 0.125_f32;
                let wide_2 = ObstacleFootprint::from_pose(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(2.0, 1.0, 0.5),
                    false,
                );
                let wide_2_obs = [wide_2];
                let wide_2_cands = super::lanes::Obstacles::new(&wide_2_obs, [r_exact]);

                let wide_4 = ObstacleFootprint::from_pose(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(4.0, 1.0, 0.5),
                    false,
                );
                let wide_4_obs = [wide_4];
                let wide_4_cands = super::lanes::Obstacles::new(&wide_4_obs, [r_exact]);

                // Exact dyadic `lo_x == lo_z` corner ties (`ce1a_unit_sq`, `ce1b_wide_2`) and
                // near-tie 31-deg corner entries (`ce3_wide_4_31deg` + `0.65_f32.next_up()` twin
                // flipping `clip_core` from `FACE_POS_X` to `FACE_POS_Z`), plus single-leg rounded
                // corner-cap crossings into the perpendicular `+Z` face (`wide_box` & `r=0.05`
                // `unit_sq_box`) and `s0 == s1 == 1.0` core-boundary landing (`clip_core == None`).
                for (label, obs_fp, cands, rad, a, b, min_x) in [
                    (
                        "ce1a_unit_sq_exact_tie",
                        unit_sq_box,
                        &usq_cands,
                        r_exact,
                        p(0.75, 0.50390625),
                        p(0.25, 0.49609375),
                        0.62,
                    ),
                    (
                        "ce1b_wide_2_exact_tie",
                        wide_2,
                        &wide_2_cands,
                        r_exact,
                        p(2.25, 0.50390625),
                        p(0.25, 0.47265625),
                        2.12,
                    ),
                    (
                        "ce3_wide_4_31deg_near_tie_x",
                        wide_4,
                        &wide_4_cands,
                        r_exact,
                        p(4.25, 0.65),
                        p(3.3, 0.08),
                        4.05,
                    ),
                    (
                        "ce3_wide_4_31deg_near_tie_z_next_up",
                        wide_4,
                        &wide_4_cands,
                        r_exact,
                        p(4.25, 0.65_f32.next_up()),
                        p(3.3, 0.08),
                        4.05,
                    ),
                    (
                        "p8_wide_box_85deg_cap_to_z",
                        wide_box,
                        &wb_cands,
                        r_exact,
                        p(5.125, 0.51),
                        p(4.125, 0.49),
                        5.12,
                    ),
                    (
                        "p8_unit_sq_r005_cap_to_z",
                        unit_sq_box,
                        &usq_cands,
                        0.05_f32,
                        p(0.55, 0.51),
                        p(0.25, 0.49),
                        0.545,
                    ),
                    (
                        "p8_wide_box_boundary_s0_eq_s1_eq_1",
                        wide_box,
                        &wb_cands,
                        r_exact,
                        p(5.125, 0.51),
                        p(4.99, 0.50),
                        5.12,
                    ),
                ] {
                    assert!(
                        obs_fp.push_out_xz(a, rad).is_none(),
                        "{label}: start must be clear"
                    );
                    let legs = [SurfaceLeg {
                        poly: None,
                        a,
                        b,
                        is_riser: false,
                    }];
                    let (out, _) = super::clamp_surface_legs_by_obstacles(
                        &quad, &legs, b, None, rad, cands, false,
                    );
                    assert!(
                        out.x >= min_x,
                        "{label}: corner/cap +X entry must clamp on +X side: out={out:?}"
                    );
                    assert!(obs_fp.push_out_xz(out, rad).is_none());
                    assert!(obs_fp.blocked_interval_on_segment(a, out, rad).is_none());
                }

                // Pass 8 2-leg wall-slide wrapping NE corner cap into perpendicular `+Z` core face.
                let p8_wrap_legs = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.625, 0.51),
                        b: p(0.51, 0.61),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.51, 0.61),
                        b: p(0.25, 0.49),
                        is_riser: false,
                    },
                ];
                assert!(
                    unit_sq_box
                        .push_out_xz(p8_wrap_legs[0].a, r_exact)
                        .is_none()
                );
                let (out_p8_wrap, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &p8_wrap_legs,
                    p(0.25, 0.49),
                    None,
                    r_exact,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_p8_wrap.x >= 0.62,
                    "p8 2-leg corner-cap wrap into +Z must clamp on +X side: out={out_p8_wrap:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_p8_wrap, r_exact).is_none());
                assert!(
                    unit_sq_box
                        .blocked_interval_on_segment(p8_wrap_legs[0].a, out_p8_wrap, r_exact)
                        .is_none()
                );

                // Counterexample 2: 2-leg exact `dot == 0.0` (`legs[1]` starts at corner `(0.5, 0.5)`).
                let ce2_legs = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.75, 0.50),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.25, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_ce2, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &ce2_legs,
                    p(0.25, 0.49),
                    None,
                    r_exact,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_ce2.x >= 0.62,
                    "ce2 2-leg exact-corner +X entry must clamp on +X side: out={out_ce2:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_ce2, r_exact).is_none());
                assert!(
                    unit_sq_box
                        .blocked_interval_on_segment(ce2_legs[0].a, out_ce2, r_exact)
                        .is_none()
                );

                // `r == 0.0` exact-corner dyadic ties (both +Z -> +X and +X -> +Z):
                // `outward_normal_xz_f64` tie-breaks X on `(hx, hz)`, so the incoming ray normal
                // must guard against perpendicular-face ejection symmetrically.
                for (label, a, b, expect_z_side) in [
                    (
                        "r0_pos_z_to_pos_x",
                        p(0.50390625, 0.75),
                        p(0.49609375, 0.25),
                        true,
                    ),
                    (
                        "r0_pos_x_to_pos_z",
                        p(0.75, 0.50390625),
                        p(0.25, 0.49609375),
                        false,
                    ),
                ] {
                    assert!(unit_sq_box.push_out_xz(a, 0.0).is_none());
                    let legs = [SurfaceLeg {
                        poly: None,
                        a,
                        b,
                        is_riser: false,
                    }];
                    let (out, _) = super::clamp_surface_legs_by_obstacles(
                        &quad, &legs, b, None, 0.0, &usq_cands, false,
                    );
                    if expect_z_side {
                        assert!(
                            out.z >= 0.5,
                            "{label}: r==0 exact-corner +Z entry must clamp on +Z side: out={out:?}"
                        );
                    } else {
                        assert!(
                            out.x >= 0.5,
                            "{label}: r==0 exact-corner +X entry must clamp on +X side: out={out:?}"
                        );
                    }
                    assert!(unit_sq_box.push_out_xz(out, 0.0).is_none());
                    assert!(
                        unit_sq_box
                            .blocked_interval_on_segment(a, out, 0.0)
                            .is_none()
                    );
                }

                // Rotated 45-degree `r == 0.0` near-corner `+local_Z -> +local_X` entry.
                let rot_sq_box = ObstacleFootprint::from_pose(
                    Vec3::ZERO,
                    q45,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 1.0, 0.5),
                    false,
                );
                let rot_sq_obs = [rot_sq_box];
                let rot_sq_cands = super::lanes::Obstacles::new(&rot_sq_obs, [0.0]);
                let a_rot_r0 = q45 * p(0.50390625, 0.75);
                let b_rot_r0 = q45 * p(0.49609375, 0.25);
                assert!(rot_sq_box.push_out_xz(a_rot_r0, 0.0).is_none());
                let rot_r0_legs = [SurfaceLeg {
                    poly: None,
                    a: a_rot_r0,
                    b: b_rot_r0,
                    is_riser: false,
                }];
                let (out_rot_r0, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &rot_r0_legs,
                    b_rot_r0,
                    None,
                    0.0,
                    &rot_sq_cands,
                    false,
                );
                let out_rot_local_z =
                    out_rot_r0.x * rot_sq_box.axis_z.x + out_rot_r0.z * rot_sq_box.axis_z.z;
                assert!(
                    out_rot_local_z >= 0.5 - 1e-4,
                    "rotated r==0 near-corner +local_Z entry must clamp on +local_Z side: out={out_rot_r0:?}, local_z={out_rot_local_z}"
                );
                assert!(rot_sq_box.push_out_xz(out_rot_r0, 0.0).is_none());
                assert!(
                    rot_sq_box
                        .blocked_interval_on_segment(a_rot_r0, out_rot_r0, 0.0)
                        .is_none()
                );

                // Controls: 45-degree shallow corner dip and same-face 2-leg corner slide stay
                // unclamped so normal push-out slides cleanly along the approached face.
                let a_dip = p(0.60, 0.60);
                let b_dip = p(0.49, 0.49);
                assert!(unit_sq_box.push_out_xz(a_dip, r_exact).is_none());
                let dip_legs = [SurfaceLeg {
                    poly: None,
                    a: a_dip,
                    b: b_dip,
                    is_riser: false,
                }];
                let (out_dip, _) = super::clamp_surface_legs_by_obstacles(
                    &quad, &dip_legs, b_dip, None, r_exact, &usq_cands, false,
                );
                assert_eq!(
                    out_dip, b_dip,
                    "45-degree shallow corner dip must remain unclamped: out={out_dip:?}"
                );

                let corner_slide_2leg = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.60, 0.60),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.25, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_cs2, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &corner_slide_2leg,
                    p(0.25, 0.49),
                    None,
                    r_exact,
                    &usq_cands,
                    false,
                );
                assert_eq!(
                    out_cs2,
                    p(0.25, 0.49),
                    "2-leg 45-degree corner slide must remain unclamped: out={out_cs2:?}"
                );

                let same_face_2leg = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.49, 0.75),
                        b: p(0.49, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.49, 0.50),
                        b: p(0.25, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_sf2, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &same_face_2leg,
                    p(0.25, 0.49),
                    None,
                    r_exact,
                    &usq_cands,
                    false,
                );
                assert_eq!(
                    out_sf2,
                    p(0.25, 0.49),
                    "2-leg same-face +Z slide must remain unclamped: out={out_sf2:?}"
                );

                // Pass 9 P1 regressions: non-core corner-cap and flat-face wraps with `dot < 0.5`
                // (`1A`: 1-ULP above solid core face, `1B`: deep 89.999-deg slide, `1C`: flat `+Z`
                // face wrapping 89.4 deg onto `+X` cap) must clamp on the approached side, while
                // genuine shallow exterior grazes (`dot >= 0.5`) remain unclamped.
                for (label, a, b, expect_x_ge, expect_z_ge) in [
                    (
                        "p9_1a_next_up_above_core",
                        p(5.125, 0.51),
                        p(4.99, 0.50_f32.next_up()),
                        Some(5.12_f32),
                        None,
                    ),
                    (
                        "p9_1b_deep_89_999deg_slide",
                        p(5.125, 0.500002),
                        p(0.01, 0.500001),
                        Some(5.12_f32),
                        None,
                    ),
                    (
                        "p9_1c_flat_z_wrap_to_x_cap",
                        p(4.99, 0.6251),
                        p(5.10, 0.501),
                        None,
                        Some(0.62_f32),
                    ),
                ] {
                    assert!(
                        wide_box.push_out_xz(a, r_exact).is_none(),
                        "{label}: start must be clear"
                    );
                    let legs = [SurfaceLeg {
                        poly: None,
                        a,
                        b,
                        is_riser: false,
                    }];
                    let (out, _) = super::clamp_surface_legs_by_obstacles(
                        &quad, &legs, b, None, r_exact, &wb_cands, false,
                    );
                    if let Some(min_x) = expect_x_ge {
                        assert!(
                            out.x >= min_x,
                            "{label}: must clamp on approached +X side: out={out:?}"
                        );
                    }
                    if let Some(min_z) = expect_z_ge {
                        assert!(
                            out.z >= min_z,
                            "{label}: must clamp on approached +Z side: out={out:?}"
                        );
                    }
                    assert!(wide_box.push_out_xz(out, r_exact).is_none());
                    assert!(
                        wide_box
                            .blocked_interval_on_segment(a, out, r_exact)
                            .is_none()
                    );
                }

                // Exterior-graze controls (`dot >= 0.5`, `!in_core`) remain unclamped.
                for (label, a, b) in [
                    ("p9_ctrl_exterior_graze_1", p(5.05, 0.62), p(4.0, 0.60)),
                    ("p9_ctrl_exterior_graze_2", p(6.0, 0.58), p(4.0, 0.58)),
                ] {
                    assert!(wide_box.push_out_xz(a, r_exact).is_none());
                    let legs = [SurfaceLeg {
                        poly: None,
                        a,
                        b,
                        is_riser: false,
                    }];
                    let (out, _) = super::clamp_surface_legs_by_obstacles(
                        &quad, &legs, b, None, r_exact, &wb_cands, false,
                    );
                    assert_eq!(
                        out, b,
                        "{label}: shallow exterior graze (dot >= 0.5) must stay unclamped: out={out:?}"
                    );
                }

                // Pass 9 P2 #1: 2-leg `r == 0.0` exact-corner incoming ray uses `legs[k_enter - 1]`
                // when `t0_enter == 0.0` (`+Z -> (0.49, 0.49)` clamps on `+Z` instead of tie-breaking
                // out `+X`, while `+X -> (0.49, 0.49)` stays unclamped on `+X`).
                let r0_2leg_z = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.75),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.49, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_r0_2z, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &r0_2leg_z,
                    p(0.49, 0.49),
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_r0_2z.z >= 0.50,
                    "2-leg r==0 +Z approach to exact corner must clamp on +Z side: out={out_r0_2z:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_r0_2z, 0.0).is_none());

                let r0_2leg_x = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.75, 0.50),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.49, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_r0_2x, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &r0_2leg_x,
                    p(0.49, 0.49),
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert_eq!(
                    out_r0_2x,
                    p(0.49, 0.49),
                    "2-leg r==0 +X approach matching +X push-out normal must remain unclamped: out={out_r0_2x:?}"
                );

                // Pass 9 P2 #2: tiny positive `r = 5e-10` still enables `inflated_cap_entry`
                // (`r_f64 > 0.0`) and clamps a 2-leg cap wrap into the perpendicular `+Z` core face.
                let tiny_box = ObstacleFootprint::from_pose(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(1e-8, 1.0, 1e-8),
                    false,
                );
                let tiny_obs = [tiny_box];
                let tiny_r = 5e-10_f32;
                let tiny_cands = super::lanes::Obstacles::new(&tiny_obs, [tiny_r]);
                let tiny_wrap = [
                    SurfaceLeg {
                        poly: None,
                        a: p(1.05e-8, 1.01e-8),
                        b: p(1.01e-8, 1.04e-8),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(1.01e-8, 1.04e-8),
                        b: p(0.5e-8, 0.99e-8),
                        is_riser: false,
                    },
                ];
                assert!(tiny_box.push_out_xz(tiny_wrap[0].a, tiny_r).is_none());
                let (out_tiny_r, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &tiny_wrap,
                    p(0.5e-8, 0.99e-8),
                    None,
                    tiny_r,
                    &tiny_cands,
                    false,
                );
                assert!(
                    out_tiny_r.x >= 1.045e-8,
                    "tiny r=5e-10 2-leg cap wrap must clamp on +X side: out={out_tiny_r:?}"
                );
                assert!(tiny_box.push_out_xz(out_tiny_r, tiny_r).is_none());
                assert!(
                    tiny_box
                        .blocked_interval_on_segment(tiny_wrap[0].a, out_tiny_r, tiny_r)
                        .is_none()
                );

                // Pass 9 P2 #3: exact Shewchuk `Exp` `contains_open_xz_f64` at 1-ULP diagonal
                // cylinder rim and rotated box face.
                let infl_exact = (cyl.half_extents.x as f64) + (r as f64);
                let diag = infl_exact / 2.0_f64.sqrt();
                assert!(
                    cyl.contains_open_xz_f64(diag.next_down(), diag.next_down(), r as f64),
                    "exact Exp contains_open_xz_f64 must include 1-ULP inside diagonal cylinder rim"
                );
                assert!(
                    !cyl.contains_open_xz_f64(diag.next_up(), diag.next_up(), r as f64),
                    "exact Exp contains_open_xz_f64 must exclude 1-ULP outside diagonal cylinder rim"
                );
                let rot_wx = rot_sq_box.axis_z.x as f64;
                let rot_wz = rot_sq_box.axis_z.z as f64;
                let t_face = 0.5_f64 / (rot_wx * rot_wx + rot_wz * rot_wz);
                assert!(
                    rot_sq_box.contains_open_xz_f64(
                        t_face.next_down() * rot_wx,
                        t_face.next_down() * rot_wz,
                        0.0
                    ),
                    "exact Exp contains_open_xz_f64 must include 1-ULP inside rotated box face"
                );
                assert!(
                    !rot_sq_box.contains_open_xz_f64(
                        t_face.next_up() * rot_wx,
                        t_face.next_up() * rot_wz,
                        0.0
                    ),
                    "exact Exp contains_open_xz_f64 must exclude 1-ULP outside rotated box face"
                );
                let rot_face_pt = q45 * p(0.0, 0.5);
                assert_eq!(
                    rot_sq_box.contains_open_xz_f64(
                        rot_face_pt.x as f64,
                        rot_face_pt.z as f64,
                        0.0
                    ),
                    rot_sq_box.push_out_xz(rot_face_pt, 0.0).is_some()
                );

                // Pass 10 P1-1 regressions: 2-leg vertical `y_lo`/`y_hi` ramp entry leveling off
                // onto an exact `y == y_lo` or `y == y_hi` horizontal deck (`dy == 0.0` on
                // `legs[1]`) must clamp strictly outside `[y_lo, y_hi]` for both cylinders and
                // inflated box margins, while a purely horizontal step starting outside XZ on
                // `y == y_lo` stays unclamped as a shallow near-side dip.
                let wide_cyl_p10 = ObstacleFootprint::from_pose(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.5, 1.0, 0.5),
                    false,
                );
                let wc_p10_obs = [wide_cyl_p10];
                let wc_p10_cands = super::lanes::Obstacles::new(&wc_p10_obs, [r]);
                for (label, obs_fp, cands, a0, mid, b1, expect_below) in [
                    (
                        "p10_cyl_y_lo_flat_deck",
                        &wide_cyl_p10,
                        &wc_p10_cands,
                        Vec3::new(-0.50, -1.53125, 0.40),
                        Vec3::new(-0.40, -1.50, 0.40),
                        Vec3::new(-0.39, -1.50, 0.40),
                        true,
                    ),
                    (
                        "p10_cyl_y_hi_flat_deck",
                        &wide_cyl_p10,
                        &wc_p10_cands,
                        Vec3::new(-0.50, 1.53125, 0.40),
                        Vec3::new(-0.40, 1.50, 0.40),
                        Vec3::new(-0.39, 1.50, 0.40),
                        false,
                    ),
                    (
                        "p10_box_margin_y_lo_flat_deck",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(-0.65, -1.55, 0.45),
                        Vec3::new(-0.55, -1.50, 0.45),
                        Vec3::new(-0.54, -1.50, 0.45),
                        true,
                    ),
                    (
                        "p10_box_margin_y_hi_flat_deck",
                        &unit_sq_box,
                        &usq_cands,
                        Vec3::new(-0.65, 1.55, 0.45),
                        Vec3::new(-0.55, 1.50, 0.45),
                        Vec3::new(-0.54, 1.50, 0.45),
                        false,
                    ),
                ] {
                    assert!(obs_fp.push_out_xz(a0, r).is_none(), "{label}: start clear");
                    let legs = [
                        SurfaceLeg {
                            poly: None,
                            a: a0,
                            b: mid,
                            is_riser: false,
                        },
                        SurfaceLeg {
                            poly: None,
                            a: mid,
                            b: b1,
                            is_riser: false,
                        },
                    ];
                    let (out, _) = super::clamp_surface_legs_by_obstacles(
                        &quad, &legs, b1, None, r, cands, false,
                    );
                    if expect_below {
                        assert!(
                            out.y < -1.5,
                            "{label}: flat-deck y_lo knee must clamp strictly below -1.5: out={out:?}"
                        );
                    } else {
                        assert!(
                            out.y > 1.5,
                            "{label}: flat-deck y_hi knee must clamp strictly above +1.5: out={out:?}"
                        );
                    }
                    assert!(obs_fp.push_out_xz(out, r).is_none());
                    assert!(obs_fp.blocked_interval_on_segment(a0, out, r).is_none());
                }

                // Real 2-poly ramp-to-flat-deck `NavMesh` via `move_along_surface_traced`.
                let ramp_to_flat = NavMesh::from_polys(
                    vec![
                        Vec3::new(-1.0, -1.6875, -1.0),
                        Vec3::new(-1.0, -1.6875, 1.0),
                        Vec3::new(-0.40, -1.50, 1.0),
                        Vec3::new(-0.40, -1.50, -1.0),
                        Vec3::new(1.0, -1.50, 1.0),
                        Vec3::new(1.0, -1.50, -1.0),
                    ],
                    &[
                        PolyInput::new(vec![0, 1, 2, 3]),
                        PolyInput::new(vec![3, 2, 4, 5]),
                    ],
                )
                .unwrap();
                let start_rf = NavPoint {
                    pos: Vec3::new(-0.50, -1.53125, 0.40),
                    poly: 0,
                    dist_sq: 0.0,
                };
                let mut rf_legs = Vec::new();
                let rf_np = crate::query::move_along_surface_traced(
                    &ramp_to_flat,
                    start_rf,
                    Vec3::new(-0.39, -1.50, 0.40),
                    u32::MAX,
                    &mut rf_legs,
                )
                .unwrap();
                assert!(
                    rf_legs.len() >= 2,
                    "2-poly ramp-to-flat-deck move must emit >= 2 legs: {rf_legs:?}"
                );
                let (out_rf, _) = super::clamp_surface_legs_by_obstacles(
                    &ramp_to_flat,
                    &rf_legs,
                    rf_np.pos,
                    Some(rf_np),
                    r,
                    &wc_p10_cands,
                    true,
                );
                assert!(
                    out_rf.y < -1.5,
                    "2-poly ramp-to-flat-deck move must clamp strictly below y_lo=-1.5: out={out_rf:?}"
                );
                assert!(wide_cyl_p10.push_out_xz(out_rf, r).is_none());
                assert!(
                    wide_cyl_p10
                        .blocked_interval_on_segment(start_rf.pos, out_rf, r)
                        .is_none()
                );

                // Control: horizontal 2-leg step entirely on `y == -1.50` starting outside XZ
                // stays unclamped as a shallow near-side dip.
                let flat_ctrl_legs = [
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(-0.70, -1.50, 0.45),
                        b: Vec3::new(-0.55, -1.50, 0.45),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(-0.55, -1.50, 0.45),
                        b: Vec3::new(-0.54, -1.50, 0.45),
                        is_riser: false,
                    },
                ];
                let (out_flat_ctrl, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &flat_ctrl_legs,
                    Vec3::new(-0.54, -1.50, 0.45),
                    None,
                    r,
                    &usq_cands,
                    false,
                );
                assert_eq!(
                    out_flat_ctrl,
                    Vec3::new(-0.54, -1.50, 0.45),
                    "horizontal 2-leg step entirely on y==y_lo starting clear in XZ must remain unclamped: out={out_flat_ctrl:?}"
                );

                // Pass 10 P2-1 control: 2-leg `r == 0.0` `+Z` approach dipping shallowly into `+Z`
                // stays unclamped (`is_far_box` reuses `corner_r0_normal` instead of X tie-break).
                let r0_2leg_z_shallow = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.75),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.49, 0.499),
                        is_riser: false,
                    },
                ];
                let (out_r0_zs, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &r0_2leg_z_shallow,
                    p(0.49, 0.499),
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert_eq!(
                    out_r0_zs,
                    p(0.49, 0.499),
                    "2-leg r==0 +Z approach dipping shallowly into +Z must remain unclamped: out={out_r0_zs:?}"
                );

                // Pass 10 P2-2: `safe_start()` must check `is_clear_of_crossed(start_ref, snapped)`,
                // rejecting a poly snap on the far side of a thin obstacle even when `push_out_xz == None`.
                let far_poly = NavMesh::from_polys(
                    vec![p(0.25, -1.0), p(0.25, 1.0), p(2.0, 1.0), p(2.0, -1.0)],
                    &[PolyInput::new(vec![0, 1, 2, 3])],
                )
                .unwrap();
                let straddle_legs = [SurfaceLeg {
                    poly: Some(0),
                    a: p(-0.25, 0.0),
                    b: p(0.25, 0.0),
                    is_riser: false,
                }];
                let (out_straddle, out_straddle_np) = super::clamp_surface_legs_by_obstacles(
                    &far_poly,
                    &straddle_legs,
                    p(0.25, 0.0),
                    Some(NavPoint {
                        pos: p(0.25, 0.0),
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                    r,
                    &cyl_cands,
                    true,
                );
                assert_eq!(
                    out_straddle,
                    p(-0.25, 0.0),
                    "safe_start must reject poly snap straddling crossed obstacle and fall back to start_ref: out={out_straddle:?}"
                );
                assert!(
                    out_straddle_np.is_none(),
                    "unsnapped safe_start fallback must return None NavPoint: {out_straddle_np:?}"
                );

                // Pass 11 P1-1 regressions: 3-leg `r == 0.0` exact-corner sequences with an
                // intervening vertical riser or zero-length vertex-kiss leg must walk backward
                // over contiguous zero-XZ legs to recover the true incoming `+Z` approach normal
                // (clamping on `+Z`), while the symmetric `+X` stepped-riser control stays unclamped.
                let r0_riser_z = [
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(0.50, 0.0, 0.75),
                        b: Vec3::new(0.50, 0.0, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(0.50, 0.0, 0.50),
                        b: Vec3::new(0.50, 0.1, 0.50),
                        is_riser: true,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(0.50, 0.1, 0.50),
                        b: Vec3::new(0.49, 0.1, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_r0_rz, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &r0_riser_z,
                    Vec3::new(0.49, 0.1, 0.49),
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_r0_rz.z >= 0.50,
                    "3-leg r==0 stepped-riser +Z corner approach must clamp on +Z side: out={out_r0_rz:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_r0_rz, 0.0).is_none());
                assert!(
                    unit_sq_box
                        .blocked_interval_on_segment(r0_riser_z[0].a, out_r0_rz, 0.0)
                        .is_none()
                );

                let r0_kiss_z = [
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.75),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.50, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: p(0.50, 0.50),
                        b: p(0.49, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_r0_kz, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &r0_kiss_z,
                    p(0.49, 0.49),
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert!(
                    out_r0_kz.z >= 0.50,
                    "3-leg r==0 zero-length kiss +Z corner approach must clamp on +Z side: out={out_r0_kz:?}"
                );
                assert!(unit_sq_box.push_out_xz(out_r0_kz, 0.0).is_none());
                assert!(
                    unit_sq_box
                        .blocked_interval_on_segment(r0_kiss_z[0].a, out_r0_kz, 0.0)
                        .is_none()
                );

                let r0_riser_x = [
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(0.75, 0.0, 0.50),
                        b: Vec3::new(0.50, 0.0, 0.50),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(0.50, 0.0, 0.50),
                        b: Vec3::new(0.50, 0.1, 0.50),
                        is_riser: true,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(0.50, 0.1, 0.50),
                        b: Vec3::new(0.49, 0.1, 0.49),
                        is_riser: false,
                    },
                ];
                let (out_r0_rx, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &r0_riser_x,
                    Vec3::new(0.49, 0.1, 0.49),
                    None,
                    0.0,
                    &usq_cands,
                    false,
                );
                assert_eq!(
                    out_r0_rx,
                    Vec3::new(0.49, 0.1, 0.49),
                    "3-leg r==0 stepped-riser +X corner approach matching +X normal must remain unclamped: out={out_r0_rx:?}"
                );

                // Pass 11 P2-3: 10 m ramp-to-flat-deck knee at exact `y == y_lo = -1.50` backs off
                // smoothly along `legs[k_best - 1]` right below the knee instead of rewinding 10 m.
                let long_ramp_knee = [
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(-10.0, -1.55, 0.40),
                        b: Vec3::new(-0.40, -1.50, 0.40),
                        is_riser: false,
                    },
                    SurfaceLeg {
                        poly: None,
                        a: Vec3::new(-0.40, -1.50, 0.40),
                        b: Vec3::new(-0.39, -1.50, 0.40),
                        is_riser: false,
                    },
                ];
                let (out_long_knee, _) = super::clamp_surface_legs_by_obstacles(
                    &quad,
                    &long_ramp_knee,
                    Vec3::new(-0.39, -1.50, 0.40),
                    None,
                    r,
                    &wc_p10_cands,
                    false,
                );
                assert!(
                    out_long_knee.y < -1.5 && out_long_knee.x > -0.50 && out_long_knee.x <= -0.40,
                    "10 m ramp-to-flat-deck knee must stop just below knee rather than rewinding 10 m: out={out_long_knee:?}"
                );
                assert!(wide_cyl_p10.push_out_xz(out_long_knee, r).is_none());
                assert!(
                    wide_cyl_p10
                        .blocked_interval_on_segment(long_ramp_knee[0].a, out_long_knee, r)
                        .is_none()
                );
            }
        }

        // 4. Multi-leg slanted-wall rebound inside far half-space & earliest-of-two obstacles.
        {
            let legs = [
                SurfaceLeg {
                    poly: Some(0),
                    a: p(-0.25, 0.0),
                    b: p(0.05, 0.0),
                    is_riser: false,
                },
                SurfaceLeg {
                    poly: Some(0),
                    a: p(0.05, 0.0),
                    b: p(-0.02, 0.12),
                    is_riser: false,
                },
            ];
            let (out, _) = super::clamp_surface_legs_by_obstacles(
                &quad,
                &legs,
                p(-0.02, 0.12),
                None,
                r,
                &cyl_cands,
                false,
            );
            assert!(
                out.x <= -0.15 + 1e-5,
                "wall rebound after crossing far half-space must still clamp at entry: {out:?}"
            );
            assert!(cyl.push_out_xz(out, r).is_none());
            assert!(cyl.blocked_interval_on_segment(legs[0].a, out, r).is_none());

            let obs_pair = [
                ObstacleFootprint::from_pose(
                    p(2.0, 0.0),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.05, 1.0, 0.05),
                    false,
                ),
                cyl,
            ];
            let pair_cands = super::lanes::Obstacles::new(&obs_pair, [0.1]);
            let legs = [SurfaceLeg {
                poly: Some(0),
                a: p(-0.25, 0.0),
                b: p(3.0, 0.0),
                is_riser: false,
            }];
            let (out, _) = super::clamp_surface_legs_by_obstacles(
                &quad,
                &legs,
                p(3.0, 0.0),
                None,
                r,
                &pair_cands,
                false,
            );
            assert!(
                out.x <= -0.15 + 1e-5,
                "must stop at earliest crossed obstacle regardless of obstacle order: {out:?}"
            );
            assert!(obs_pair[1].push_out_xz(out, r).is_none());
            assert!(
                obs_pair[1]
                    .blocked_interval_on_segment(legs[0].a, out, r)
                    .is_none()
            );
        }
    }

    #[test]
    fn issue_356_pinch_cone_and_revert_unit_invariants() {
        use crate::query::SurfaceLeg;
        use crate::{NavMesh, NavPoint, ObstacleFootprint, ObstacleShape, PolyInput};
        use scrim_math::glam::Quat;
        let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        let quad = NavMesh::from_polys(
            vec![
                p(-20.0, -20.0),
                p(-20.0, 20.0),
                p(20.0, 20.0),
                p(20.0, -20.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();

        // 1. `project_vel_onto_cone_f64`: empty, non-finite, zero normal, non-unit normals,
        //    extreme-magnitude overflow, antiparallel boundary, single-wall slide, polar cone halt,
        //    escape slide, 3-way closed cone, duplicate/collinear normals, permutation invariance,
        //    -0.0 canonicalization, and strict `||out|| <= ||v||`.
        {
            assert_eq!(
                super::project_vel_onto_cone_f64(3.0, -4.0, &[]),
                [3.0, -4.0]
            );
            assert_eq!(
                super::project_vel_onto_cone_f64(f64::NAN, 1.0, &[[0.0, 1.0]]),
                [0.0, 0.0]
            );
            assert_eq!(
                super::project_vel_onto_cone_f64(1.0, 0.0, &[[f64::INFINITY, 0.0]]),
                [0.0, 0.0]
            );
            assert_eq!(
                super::project_vel_onto_cone_f64(1.0, 2.0, &[[0.0, 0.0]]),
                [0.0, 0.0]
            );
            // Non-unit single normal must normalize so `||out|| <= ||v||` (never amplified).
            let non_unit = super::project_vel_onto_cone_f64(-1.0, 3.0, &[[2.0, 0.0]]);
            assert_eq!(non_unit[0].to_bits(), 0.0_f64.to_bits());
            assert!((non_unit[1] - 3.0).abs() < 1e-12);
            // Non-unit antiparallel opposing normals still trigger the antiparallel slot guard.
            assert_eq!(
                super::project_vel_onto_cone_f64(5.0, -1.0, &[[0.0, 2.0], [0.0, -0.4]]),
                [0.0, 0.0]
            );
            // Extreme velocity magnitude `f64::MAX` must stay finite (never `±INFINITY`).
            let extreme = super::project_vel_onto_cone_f64(
                f64::MAX,
                f64::MAX,
                &[[
                    std::f64::consts::FRAC_1_SQRT_2,
                    -std::f64::consts::FRAC_1_SQRT_2,
                ]],
            );
            assert!(extreme[0].is_finite() && extreme[1].is_finite());
            assert!(
                extreme[0] * std::f64::consts::FRAC_1_SQRT_2
                    + extreme[1] * (-std::f64::consts::FRAC_1_SQRT_2)
                    >= -1e-12
            );
            // Exact boundary around `-1.0 + 1e-9`: inside guard halts, outside guard allows escape ray.
            let n_up = [0.0_f64, 1.0];
            let dot_in = -1.0 + 0.5e-9_f64;
            let n_in = [-(1.0 - dot_in * dot_in).sqrt(), dot_in];
            assert_eq!(
                super::project_vel_onto_cone_f64(-5.0, 0.0, &[n_up, n_in]),
                [0.0, 0.0]
            );
            let dot_out = -1.0 + 2.0e-9_f64;
            let n_out = [-(1.0 - dot_out * dot_out).sqrt(), dot_out];
            let out_ray = super::project_vel_onto_cone_f64(-5.0, 0.0, &[n_up, n_out]);
            assert!(
                out_ray[0] < -4.99
                    && out_ray[0] * out_ray[0] + out_ray[1] * out_ray[1] <= 25.0 + 1e-9,
                "outside antiparallel guard must preserve outward escape ray: {out_ray:?}"
            );
            // Single wall `n = (0, -1)` & duplicate collinear normals: oblique forward slides cleanly.
            let slide = super::project_vel_onto_cone_f64(3.0, 4.0, &[[0.0, -1.0]]);
            let slide_dup = super::project_vel_onto_cone_f64(3.0, 4.0, &[[0.0, -1.0], [0.0, -3.5]]);
            assert!((slide[0] - 3.0).abs() < 1e-12 && slide[1] == 0.0);
            assert_eq!(slide[1].to_bits(), 0.0_f64.to_bits());
            assert_eq!(slide, slide_dup);
            // Already feasible velocity is preserved bit-for-bit (canonicalizing -0.0).
            let keep = super::project_vel_onto_cone_f64(-0.0, -2.0, &[[0.0, -1.0]]);
            assert_eq!(keep[0].to_bits(), 0.0_f64.to_bits());
            assert_eq!(keep[1], -2.0);
            // Antiparallel opposing corridor normals always return [0, 0] (even for tangent v).
            assert_eq!(
                super::project_vel_onto_cone_f64(5.0, 0.0, &[[0.0, 1.0], [0.0, -1.0]]),
                [0.0, 0.0]
            );
            // Issue #356 exact cusp normals `n_A = (-0.2292, +0.9734)` and `n_B = (-0.1693, -0.9856)`.
            let na_len = (0.2292_f64 * 0.2292 + 0.9734 * 0.9734).sqrt();
            let nb_len = (0.1693_f64 * 0.1693 + 0.9856 * 0.9856).sqrt();
            let na = [-0.2292 / na_len, 0.9734 / na_len];
            let nb = [-0.1693 / nb_len, -0.9856 / nb_len];
            assert_eq!(
                super::project_vel_onto_cone_f64(5.32, -0.60, &[na, nb]),
                [0.0, 0.0]
            );
            assert_eq!(
                super::project_vel_onto_cone_f64(5.32, -0.60, &[nb, na]),
                [0.0, 0.0]
            );
            let esc_ab = super::project_vel_onto_cone_f64(0.5, -5.0, &[na, nb]);
            let esc_ba = super::project_vel_onto_cone_f64(0.5, -5.0, &[nb, na]);
            assert_eq!(esc_ab[0].to_bits(), esc_ba[0].to_bits());
            assert_eq!(esc_ab[1].to_bits(), esc_ba[1].to_bits());
            assert!(esc_ab[0] < 0.0 && esc_ab[1] < 0.0);
            assert!(esc_ab[0] * esc_ab[0] + esc_ab[1] * esc_ab[1] <= 0.5 * 0.5 + 5.0 * 5.0 + 1e-12);
            assert!(esc_ab[0] * na[0] + esc_ab[1] * na[1] >= -1e-12);
            assert!(esc_ab[0] * nb[0] + esc_ab[1] * nb[1] >= -1e-12);
            // 3 normals at 120° span R^2 -> feasible cone is {0}.
            let s3 = 3.0_f64.sqrt() * 0.5;
            let tri = [[1.0, 0.0], [-0.5, s3], [-0.5, -s3]];
            assert_eq!(super::project_vel_onto_cone_f64(2.0, 1.0, &tri), [0.0, 0.0]);
            assert_eq!(
                super::project_vel_onto_cone_f64(-2.0, -1.0, &tri),
                [0.0, 0.0]
            );
        }

        // 2. `clamp_vel_by_obstacle_pinch`: cylinder pinch halts, permutation & indexed parity
        //    (`is_indexed() == true`), kissing passable gap untouched, duplicate identical obstacles
        //    untouched, flush coplanar composite-wall seams untouched, already-overlapping start
        //    untouched, Y-disjoint untouched, and `retreat_back_cap` + `speed_cap` respected.
        {
            let r = 0.38_f32;
            let dt = 1.0_f32 / 30.0;
            let cyl_a = ObstacleFootprint::from_pose(
                p(0.0, -1.30),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.92, 1.0, 0.92),
                false,
            );
            let cyl_b = ObstacleFootprint::from_pose(
                p(0.0, 1.70),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.38, 1.0, 1.38),
                false,
            );
            let obs_ab = [cyl_a, cyl_b];
            let obs_ba = [cyl_b, cyl_a];
            let cands_ab = super::lanes::Obstacles::new(&obs_ab, [r]);
            let cands_ba = super::lanes::Obstacles::new(&obs_ba, [r]);
            let cusp_pos = p(-0.305, -0.035);
            assert!(cyl_a.push_out_xz(cusp_pos, r).is_none());
            assert!(cyl_b.push_out_xz(cusp_pos, r).is_none());
            let fwd_v = Vec3::new(5.32, 0.0, -0.60);
            let clamped_ab = super::clamp_vel_by_obstacle_pinch(
                cusp_pos,
                fwd_v,
                dt,
                r,
                cands_ab.unfiltered(),
                10.0,
                None,
            );
            let clamped_ba = super::clamp_vel_by_obstacle_pinch(
                cusp_pos,
                fwd_v,
                dt,
                r,
                cands_ba.unfiltered(),
                10.0,
                None,
            );
            assert_eq!(clamped_ab, Vec3::ZERO);
            assert_eq!(clamped_ba, Vec3::ZERO);

            // Direct `pair_is_dominated_by_halfspace` unit tests:
            // - 9.375 cm protruding step-corner at `MAX_NAV_COORD` (not dominated)
            // - Rotated flush composite walls with actual `<= 1 ULP` outward placement slits at
            //   `hx = 32 m`, `hx = 500 m`, and `hx = 2 m` near `99_000 m`, evaluating ACTUAL
            //   `outward_normal_xz_f64` at the `f32`-rounded seam midpoint (dominated, symmetric)
            // - Real `1 mm` lateral gap at origin (not dominated)
            // - Unequal width/depth flush wall (dominated), sheared (`uw = 9e-5`) & `f32::MAX`
            //   centers (conservatively not dominated), and opposing cylinders (not dominated).
            {
                let step_a = ObstacleFootprint::from_pose(
                    p(99_998.0, 99_999.5),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(1.0, 1.0, 0.5),
                    false,
                );
                let step_b = ObstacleFootprint::from_pose(
                    p(99_999.5, 99_999.5),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 1.0, 0.59375),
                    false,
                );
                assert!(
                    !super::pair_is_dominated_by_halfspace(
                        &step_a,
                        [0.0, -1.0],
                        &step_b,
                        [-0.376, -0.927]
                    ),
                    "9.375 cm protruding step-corner at 99_999 m must NOT be marked dominated"
                );
                assert!(
                    !super::pair_is_dominated_by_halfspace(
                        &step_b,
                        [-0.376, -0.927],
                        &step_a,
                        [0.0, -1.0]
                    ),
                    "dominance check must be symmetric at 99_999 m"
                );
                for (origin, hx, yaw, slit_f64) in [
                    (p(0.0, 0.0), 32.0_f32, 0.5_f32, 8.0e-6_f64),
                    (p(0.0, 0.0), 500.0_f32, 0.53_f32, 1.5e-4_f64),
                    (p(99_000.0, 99_000.0), 2.0_f32, 0.53_f32, 8.0e-3_f64),
                ] {
                    let q_rot = scrim_math::spatial::quat_from_rotation_y(yaw);
                    let w0 = ObstacleFootprint::from_pose(
                        origin,
                        q_rot,
                        ObstacleShape::Box,
                        Vec3::new(hx, 1.0, 0.5),
                        false,
                    );
                    let u = super::normalize_2d_f64(w0.axis_x.x as f64, w0.axis_x.z as f64)
                        .expect("unit axis_x");
                    let v = super::normalize_2d_f64(w0.axis_z.x as f64, w0.axis_z.z as f64)
                        .expect("unit axis_z");
                    let span = 2.0 * f64::from(hx) + slit_f64;
                    let c1 = p(
                        (f64::from(w0.center.x) + u[0] * span) as f32,
                        (f64::from(w0.center.z) + u[1] * span) as f32,
                    );
                    let w1 = ObstacleFootprint::from_pose(
                        c1,
                        q_rot,
                        ObstacleShape::Box,
                        Vec3::new(hx, 1.0, 0.5),
                        false,
                    );
                    let actual_slit = ((f64::from(w1.center.x) - f64::from(w0.center.x)) * u[0]
                        + (f64::from(w1.center.z) - f64::from(w0.center.z)) * u[1])
                        - 2.0 * f64::from(hx);
                    assert!(
                        actual_slit > 0.0,
                        "precondition: rotated hx={hx} origin={origin:?} must have an actual positive slit after f32 placement, got {actual_slit}"
                    );
                    let half_span = f64::from(hx) + 0.5 * actual_slit;
                    let mid_x = f64::from(w0.center.x) + u[0] * half_span - v[0] * 0.85;
                    let mid_z = f64::from(w0.center.z) + u[1] * half_span - v[1] * 0.85;
                    let na = w0.outward_normal_xz_f64(mid_x, mid_z).unwrap();
                    let nb = w1.outward_normal_xz_f64(mid_x, mid_z).unwrap();
                    assert!(
                        (na[0] - nb[0]).abs() + (na[1] - nb[1]).abs() > 1e-5,
                        "precondition: seam normals must tilt inward across slit={actual_slit}: na={na:?} nb={nb:?}"
                    );
                    assert!(
                        super::pair_is_dominated_by_halfspace(&w0, na, &w1, nb)
                            && super::pair_is_dominated_by_halfspace(&w1, nb, &w0, na),
                        "rotated flush composite wall hx={hx} origin={origin:?} slit={actual_slit} must be dominated symmetrically"
                    );
                }
                // Real `1 mm` gap at origin between two `hx = 1 m` boxes must NOT be dominated.
                let gap_l = ObstacleFootprint::from_pose(
                    p(-1.0005, 0.5),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(1.0, 1.0, 0.5),
                    false,
                );
                let gap_r = ObstacleFootprint::from_pose(
                    p(1.0005, 0.5),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(1.0, 1.0, 0.5),
                    false,
                );
                let gap_mid = p(0.0, -0.35);
                let g_na = gap_l
                    .outward_normal_xz_f64(gap_mid.x as f64, gap_mid.z as f64)
                    .unwrap();
                let g_nb = gap_r
                    .outward_normal_xz_f64(gap_mid.x as f64, gap_mid.z as f64)
                    .unwrap();
                assert!(
                    !super::pair_is_dominated_by_halfspace(&gap_l, g_na, &gap_r, g_nb),
                    "real 1 mm gap at origin must NOT be treated as a flush seam"
                );
                let tall_l = ObstacleFootprint::from_pose(
                    p(-1.5, 0.8),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(1.5, 1.0, 0.8), // front face z = 0.0
                    false,
                );
                let thin_r = ObstacleFootprint::from_pose(
                    p(0.75, 0.25),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.75, 1.0, 0.25), // front face z = 0.0
                    false,
                );
                assert!(
                    super::pair_is_dominated_by_halfspace(
                        &tall_l,
                        [0.0, -1.0],
                        &thin_r,
                        [-0.2, -0.98]
                    ),
                    "unequal width/depth flush wall must be dominated"
                );
                // Slightly non-orthonormal (`uw = 9e-5 > 1e-5`) box must conservatively return false.
                let mut sheared = tall_l;
                sheared.axis_x = Vec3::new(1.0, 0.0, 9e-5);
                assert!(
                    !super::pair_is_dominated_by_halfspace(
                        &sheared,
                        [0.0, -1.0],
                        &thin_r,
                        [0.0, -1.0]
                    ),
                    "non-orthonormal box (uw=9e-5) must conservatively return false"
                );
                // Extreme `f32::MAX` center (`sym_ulp_f32 == INF`) must conservatively return false.
                let mut max_box = tall_l;
                max_box.center = p(f32::MAX, 0.0);
                assert!(
                    !super::pair_is_dominated_by_halfspace(
                        &max_box,
                        [0.0, -1.0],
                        &thin_r,
                        [0.0, -1.0]
                    ),
                    "f32::MAX center with infinite ULP must conservatively return false"
                );
                assert!(
                    !super::pair_is_dominated_by_halfspace(
                        &cyl_a,
                        [-0.23, 0.97],
                        &cyl_b,
                        [-0.17, -0.98]
                    ),
                    "opposing pinch cylinders must NOT be dominated"
                );
            }

            // Direct `project_vel_onto_cone_capped_f32` unit tests:
            // - Counterexample A (`max_back = 0.5`): exact affine-line optimum `(-0.5, 0, -5.0)`
            // - Counterexample B (`max_back = 0.0`): preserves full `5.0 m/s` lateral slide
            // - Counterexample C (`n = normalize(-0.99, 0.141)`, `max_back = 0.5`, diagonal
            //   `max_back = 0.0`, and `speed_cap < ||vel||` with `back > cap_unit`)
            // - Defensive bounds (`NaN`/`-inf` `max_back`, negative/`NaN` `speed_cap`)
            // - Non-vacuous multi-normal (`len == 2`) outward `f32` guard where raw `px as f32`
            //   actually violates `n_a` before `escape_cone_bisector_f64` nudges it strictly clear.
            {
                let ca = super::project_vel_onto_cone_capped_f32(
                    Vec3::new(-1.0, 0.0, -5.0),
                    &[[-0.8, -0.6]],
                    10.0,
                    Some((Vec3::X, 0.5)),
                );
                assert!(
                    (ca.x - (-0.5)).abs() < 1e-4 && (ca.z - (-5.0)).abs() < 1e-4,
                    "Counterexample A must hit exact affine-line optimum (-0.5, 0, -5.0): {ca:?}"
                );
                assert!(-(ca.x as f64) <= 0.5);
                assert!(f64::from(ca.x) * (-0.8) + f64::from(ca.z) * (-0.6) >= 0.0);

                // `speed_cap < ||vel||` with `back > cap_unit`: strictly feasible on all 3 bounds.
                let ca_small = super::project_vel_onto_cone_capped_f32(
                    Vec3::new(-1.0, 0.0, -10.0),
                    &[[-0.8, -0.6]],
                    2.0,
                    Some((Vec3::X, 0.5)),
                );
                assert!(ca_small.length() > 1.9);
                assert!(
                    (f64::from(ca_small.x) * f64::from(ca_small.x)
                        + f64::from(ca_small.z) * f64::from(ca_small.z))
                    .sqrt()
                        <= 2.0
                );
                assert!(-(ca_small.x as f64) <= 0.5);
                assert!(f64::from(ca_small.x) * (-0.8) + f64::from(ca_small.z) * (-0.6) >= 0.0);

                // Defensive out-of-contract caps: `-inf` clamps to `0.0`; `NaN` or negative `speed_cap` halts.
                let neg_inf_back = super::project_vel_onto_cone_capped_f32(
                    Vec3::new(-1.0, 0.0, -5.0),
                    &[[-0.8, -0.6]],
                    10.0,
                    Some((Vec3::X, f32::NEG_INFINITY)),
                );
                assert!(-(neg_inf_back.x as f64) <= 0.0 && neg_inf_back.z < -4.9);
                assert_eq!(
                    super::project_vel_onto_cone_capped_f32(
                        Vec3::new(-1.0, 0.0, -5.0),
                        &[[-0.8, -0.6]],
                        10.0,
                        Some((Vec3::X, f32::NAN)),
                    ),
                    Vec3::ZERO
                );
                assert_eq!(
                    super::project_vel_onto_cone_capped_f32(
                        Vec3::new(1.0, 0.0, 1.0),
                        &[[1.0, 0.0]],
                        -1.0,
                        None,
                    ),
                    Vec3::ZERO
                );
                assert_eq!(
                    super::project_vel_onto_cone_capped_f32(
                        Vec3::new(1.0, 0.0, 1.0),
                        &[[1.0, 0.0]],
                        f32::NAN,
                        None,
                    ),
                    Vec3::ZERO
                );

                let cb = super::project_vel_onto_cone_capped_f32(
                    Vec3::new(-1e-11, 0.0, 5.0),
                    &[[1.0, 5e-13]],
                    10.0,
                    Some((Vec3::X, 0.0)),
                );
                assert!(
                    cb.z > 4.99 && -(cb.x as f64) <= 0.0,
                    "Counterexample B must preserve full 5.0 m/s lateral slide: {cb:?}"
                );
                let cb_n = super::normalize_2d_f64(1.0, 5e-13).unwrap();
                assert!(f64::from(cb.x) * cb_n[0] + f64::from(cb.z) * cb_n[1] >= 0.0);

                let cc_n = super::normalize_2d_f64(-0.99, 0.141).unwrap();
                let cc = super::project_vel_onto_cone_capped_f32(
                    Vec3::new(-0.5, 0.0, -3.51),
                    &[cc_n],
                    3.55,
                    Some((Vec3::X, 0.5)),
                );
                assert!(
                    cc.length() > 3.0,
                    "Counterexample C must stay non-zero: {cc:?}"
                );
                assert!(-(cc.x as f64) <= 0.5);
                assert!(f64::from(cc.x) * cc_n[0] + f64::from(cc.z) * cc_n[1] >= 0.0);
                assert!(
                    (f64::from(cc.x) * f64::from(cc.x) + f64::from(cc.z) * f64::from(cc.z)).sqrt()
                        <= 3.55_f64
                );

                // Diagonal `max_back = 0.0` where raw `f32` cast can round slightly backward.
                let diag_fwd = Vec3::new(1.0, 0.0, 1.0);
                let diag_n = [
                    -std::f64::consts::FRAC_1_SQRT_2,
                    std::f64::consts::FRAC_1_SQRT_2,
                ];
                let c_diag = super::project_vel_onto_cone_capped_f32(
                    Vec3::new(-3.6, 0.0, 3.4),
                    &[diag_n],
                    10.0,
                    Some((diag_fwd, 0.0)),
                );
                assert!(
                    c_diag.length() > 4.5,
                    "diagonal max_back=0 must preserve slide: {c_diag:?}"
                );
                assert!(-(f64::from(c_diag.x) + f64::from(c_diag.z)) <= 0.0);
                assert!(f64::from(c_diag.x) * diag_n[0] + f64::from(c_diag.z) * diag_n[1] >= 0.0);

                // Non-vacuous multi-normal (`len == 2`) outward `f32` guard: find a velocity whose
                // raw `f64 -> f32` boundary projection strictly violates `n_a`, then verify
                // `project_vel_onto_cone_capped_f32` nudges it cleanly inside BOTH `n_a` and `n_b`.
                let mn_a = super::normalize_2d_f64(-0.99, 0.141).unwrap();
                let mn_b = super::normalize_2d_f64(-0.141, 0.99).unwrap();
                let mut found_raw_violation = false;
                for k in 0..32u32 {
                    let v_try = Vec3::new(1.0, 0.0, 4.9 + (k as f32) * 0.013);
                    let raw_p = super::project_vel_onto_cone_f64(
                        v_try.x as f64,
                        v_try.z as f64,
                        &[mn_a, mn_b],
                    );
                    let rx = raw_p[0] as f32;
                    let rz = raw_p[1] as f32;
                    if f64::from(rx) * mn_a[0] + f64::from(rz) * mn_a[1] < 0.0
                        || f64::from(rx) * mn_b[0] + f64::from(rz) * mn_b[1] < 0.0
                    {
                        found_raw_violation = true;
                        let c_multi = super::project_vel_onto_cone_capped_f32(
                            v_try,
                            &[mn_a, mn_b],
                            10.0,
                            None,
                        );
                        assert!(
                            c_multi.length() > 4.0,
                            "2-normal escape must stay non-zero: {c_multi:?}"
                        );
                        assert!(
                            f64::from(c_multi.x) * mn_a[0] + f64::from(c_multi.z) * mn_a[1] >= 0.0
                        );
                        assert!(
                            f64::from(c_multi.x) * mn_b[0] + f64::from(c_multi.z) * mn_b[1] >= 0.0
                        );
                        break;
                    }
                }
                assert!(
                    found_raw_violation,
                    "precondition: must exercise at least one raw f32 boundary rounding violation"
                );
            }

            // 6-way 3-obstacle bit-exact permutation invariance on `clamp_vel_by_obstacle_pinch`
            // for BOTH a full halt (`Vec3::ZERO`) AND a genuine non-zero 3-obstacle escape slide
            // where all 3 cylinders strictly overlap `end` and the projected ray stays strictly
            // clear of all 3 (`out · n_k >= 0.0` and `blocked_interval_on_segment == None`).
            let cyl_c = ObstacleFootprint::from_pose(
                p(0.50, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.42, 1.0, 0.42),
                false,
            );
            let tri_halt_base = [cyl_a, cyl_b, cyl_c];
            // 3 non-dominated cylinders with outward normals at 150°, 165°, 180° (`5 mm` clear at
            // origin, inflated R = 1.0): `vel = (5.0, 0, 4.0)` enters all 3 and projects cleanly
            // to `≈ (0.0, 0.0, +4.0)` along the upper cone boundary ray `(0, +1)`.
            let esc_dirs = [
                (-0.866_025_4_f32, 0.5_f32),
                (-0.965_925_8_f32, 0.258_819_04_f32),
                (-1.0_f32, 0.0_f32),
            ];
            let tri_esc_base: [ObstacleFootprint; 3] = std::array::from_fn(|k| {
                let (nx, nz) = esc_dirs[k];
                ObstacleFootprint::from_pose(
                    p(-nx * 1.005, -nz * 1.005),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.62, 1.0, 0.62), // inflated R = 1.0
                    false,
                )
            });
            let esc_pos = p(0.0, 0.0);
            let esc_vel = Vec3::new(5.0, 0.0, 4.0);
            let esc_end = esc_pos + esc_vel * dt;
            for obs in &tri_esc_base {
                assert!(obs.push_out_xz(esc_pos, r).is_none());
                assert!(
                    obs.push_out_xz(esc_end, r).is_some(),
                    "precondition: all 3 escape cylinders must strictly overlap end"
                );
            }
            let mut ref_tri_halt: Option<(u32, u32, u32)> = None;
            let mut ref_tri_esc: Option<(u32, u32, u32)> = None;
            for perm in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let tri_h = [
                    tri_halt_base[perm[0]],
                    tri_halt_base[perm[1]],
                    tri_halt_base[perm[2]],
                ];
                let tri_h_cands = super::lanes::Obstacles::new(&tri_h, [r]);
                let h = super::clamp_vel_by_obstacle_pinch(
                    cusp_pos,
                    fwd_v,
                    dt,
                    r,
                    tri_h_cands.unfiltered(),
                    10.0,
                    None,
                );
                assert_eq!(h, Vec3::ZERO);
                let hb = (h.x.to_bits(), h.y.to_bits(), h.z.to_bits());
                if let Some(exp) = ref_tri_halt {
                    assert_eq!(hb, exp);
                } else {
                    ref_tri_halt = Some(hb);
                }

                let tri_e = [
                    tri_esc_base[perm[0]],
                    tri_esc_base[perm[1]],
                    tri_esc_base[perm[2]],
                ];
                let tri_e_cands = super::lanes::Obstacles::new(&tri_e, [r]);
                let esc = super::clamp_vel_by_obstacle_pinch(
                    esc_pos,
                    esc_vel,
                    dt,
                    r,
                    tri_e_cands.unfiltered(),
                    10.0,
                    None,
                );
                assert!(
                    esc.length() > 3.5 && esc.z > 3.5,
                    "3-way escape must be non-zero along +Z cone boundary across {perm:?}: {esc:?}"
                );
                for obs in &tri_e {
                    let (t0, _) = obs
                        .blocked_interval_on_segment(esc_pos, esc_end, r)
                        .unwrap();
                    let ex = esc_pos.x as f64 + (esc_end.x as f64 - esc_pos.x as f64) * t0 as f64;
                    let ez = esc_pos.z as f64 + (esc_end.z as f64 - esc_pos.z as f64) * t0 as f64;
                    let nk = obs.outward_normal_xz_f64(ex, ez).unwrap();
                    assert!(
                        f64::from(esc.x) * nk[0] + f64::from(esc.z) * nk[1] >= 0.0,
                        "3-way escape must satisfy out · n_k >= 0 in f64: {esc:?}"
                    );
                    assert!(
                        obs.blocked_interval_on_segment(esc_pos, esc_pos + esc * dt, r)
                            .is_none(),
                        "3-way escape 1-tick ray must clear every obstacle: {esc:?}"
                    );
                }
                let eb = (esc.x.to_bits(), esc.y.to_bits(), esc.z.to_bits());
                if let Some(exp) = ref_tri_esc {
                    assert_eq!(
                        eb, exp,
                        "3-way escape must match bit-for-bit across {perm:?}"
                    );
                } else {
                    ref_tri_esc = Some(eb);
                }
            }

            // Immediate `<= 1 mm` rim-graze crossing (`t1 < 1.0`, exact `30Hz_w5.0_v5.35` pose):
            // projects `vel` cleanly onto the cylinder's outward tangent half-space with an outward
            // `f32` guard so the resulting ray never re-enters `cyl_b` and never stalls on Step 5's
            // `#364` `exited_after_entry` clamp (both alone and with disjoint `cyl_a` ahead).
            let rim_pos = p(-0.371_485_92, -0.020_348_225);
            let rim_vel = Vec3::new(4.905_751, 0.0, -1.057_020_9);
            assert!(cyl_b.push_out_xz(rim_pos, r).is_none());
            let rim_end = rim_pos + rim_vel * dt;
            let (rim_t0, rim_t1) = cyl_b
                .blocked_interval_on_segment(rim_pos, rim_end, r)
                .expect("precondition: grazing chord must hit cyl_b");
            let rim_dx = (rim_end.x as f64 - rim_pos.x as f64) * rim_t0 as f64;
            let rim_dz = (rim_end.z as f64 - rim_pos.z as f64) * rim_t0 as f64;
            assert!(
                rim_t0 < rim_t1 && rim_t1 < 1.0 && rim_dx * rim_dx + rim_dz * rim_dz <= 1e-6,
                "precondition: grazing chord must enter within 1 mm and exit within 1 tick: ({rim_t0}, {rim_t1})"
            );
            let solo_b = [cyl_b];
            let solo_b_cands = super::lanes::Obstacles::new(&solo_b, [r]);
            let slid_solo = super::clamp_vel_by_obstacle_pinch(
                rim_pos,
                rim_vel,
                dt,
                r,
                solo_b_cands.unfiltered(),
                10.0,
                None,
            );
            let slid_pair = super::clamp_vel_by_obstacle_pinch(
                rim_pos,
                rim_vel,
                dt,
                r,
                cands_ab.unfiltered(),
                10.0,
                None,
            );
            assert_eq!(
                slid_pair, slid_solo,
                "disjoint cyl_a ahead must not distort cyl_b's immediate rim-graze slide"
            );
            let nb = cyl_b
                .outward_normal_xz_f64(rim_pos.x as f64, rim_pos.z as f64)
                .unwrap();
            assert!(
                slid_solo.x > 4.5 && slid_solo.length() <= rim_vel.length() + 1e-6,
                "rim-graze slide must preserve forward tangent speed: {slid_solo:?}"
            );
            assert!(
                f64::from(slid_solo.x) * nb[0] + f64::from(slid_solo.z) * nb[1] >= 0.0,
                "projected f32 velocity must satisfy u · n_b >= 0 in f64: {slid_solo:?}"
            );
            assert!(
                cyl_b
                    .blocked_interval_on_segment(rim_pos, rim_pos + slid_solo * dt, r)
                    .is_none(),
                "projected 1-tick ray must stay strictly outside cyl_b: {slid_solo:?}"
            );

            // Non-vacuous indexed broadphase check (`>= 64` obstacles + `>= 4` agents with r <= 2.0).
            let mut indexed_obs = vec![cyl_b, cyl_a];
            for k in 0..64 {
                indexed_obs.push(ObstacleFootprint::from_pose(
                    p(120.0 + (k as f32) * 3.0, 120.0 + ((k % 8) as f32) * 3.0),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.4, 1.0, 0.4),
                    false,
                ));
            }
            let cands_idx = super::lanes::Obstacles::new(&indexed_obs, [r, r, r, r]);
            assert!(
                cands_idx.is_indexed(),
                "66-obstacle + 4-agent layout must activate indexed broadphase"
            );
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    cusp_pos,
                    fwd_v,
                    dt,
                    r,
                    cands_idx.unfiltered(),
                    10.0,
                    None
                ),
                clamped_ab
            );

            // Departure velocity away from cusp is completely untouched.
            let back_v = Vec3::new(-5.0, 0.0, 0.0);
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    cusp_pos,
                    back_v,
                    dt,
                    r,
                    cands_ab.unfiltered(),
                    10.0,
                    None
                ),
                back_v
            );

            // Passable kissing gap:
            // (a) Original pair with `r = 0.35` (`0.92 + 0.35 + 1.38 + 0.35 == 3.00`) along `z = -0.03`:
            let r_kiss = 0.35_f32;
            let cands_kiss = super::lanes::Obstacles::new(&obs_ab, [r_kiss]);
            let kiss_pos = p(-0.08, -0.03);
            assert!(cyl_a.push_out_xz(kiss_pos, r_kiss).is_none());
            assert!(cyl_b.push_out_xz(kiss_pos, r_kiss).is_none());
            let pass_v = Vec3::new(5.0, 0.0, 0.0);
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    kiss_pos,
                    pass_v,
                    dt,
                    r_kiss,
                    cands_kiss.unfiltered(),
                    10.0,
                    None
                ),
                pass_v
            );
            // (b) Exact binary-dyadic kissing cylinders (`z = +/-1.5`, `r_obs = 1.0`, `r_agent = 0.5`,
            //     `R_0 = R_1 = 1.5` kissing at `(0.0, 0.0)` with zero `f32` rounding shift):
            //     zero open-interior overlap at `(0.0, 0.0)` -> velocity untouched even on a diagonal
            //     segment that intersects BOTH inflated circles across the kissing point.
            let cyl_k0 = ObstacleFootprint::from_pose(
                p(0.0, -1.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 1.0, 1.0),
                false,
            );
            let cyl_k1 = ObstacleFootprint::from_pose(
                p(0.0, 1.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 1.0, 1.0),
                false,
            );
            let r_dk = 0.5_f32;
            assert!(!cyl_k0.contains_open_xz_f64(0.0, 0.0, f64::from(r_dk)));
            assert!(!cyl_k1.contains_open_xz_f64(0.0, 0.0, f64::from(r_dk)));
            let obs_dk = [cyl_k0, cyl_k1];
            let cands_dk = super::lanes::Obstacles::new(&obs_dk, [r_dk]);
            let kiss_diag_pos = p(-0.15, 0.005);
            let kiss_diag_v = Vec3::new(9.0, 0.0, -0.3);
            let kiss_diag_end = kiss_diag_pos + kiss_diag_v * dt;
            assert!(cyl_k0.push_out_xz(kiss_diag_pos, r_dk).is_none());
            assert!(cyl_k1.push_out_xz(kiss_diag_pos, r_dk).is_none());
            let (ka0, ka1) = cyl_k0
                .blocked_interval_on_segment(kiss_diag_pos, kiss_diag_end, r_dk)
                .expect("precondition: diagonal must intersect cyl_k0");
            let (kb0, kb1) = cyl_k1
                .blocked_interval_on_segment(kiss_diag_pos, kiss_diag_end, r_dk)
                .expect("precondition: diagonal must intersect cyl_k1");
            assert!(
                kb0 < kb1 && kb1 <= ka0 + 1e-6 && ka0 < ka1,
                "precondition: intervals must only kiss at midpoint without open overlap: a=({ka0},{ka1}) b=({kb0},{kb1})"
            );
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    kiss_diag_pos,
                    kiss_diag_v,
                    dt,
                    r_dk,
                    cands_dk.unfiltered(),
                    10.0,
                    None
                ),
                kiss_diag_v
            );

            // Duplicate identical cylinder or wall box must NOT trigger pinch projection.
            let dup_cyls = [cyl_a, cyl_a];
            let dup_cands = super::lanes::Obstacles::new(&dup_cyls, [r]);
            let dup_pos = p(-1.32, -1.30);
            assert!(cyl_a.push_out_xz(dup_pos, r).is_none());
            let dup_v = Vec3::new(5.0, 0.0, 1.0);
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    dup_pos,
                    dup_v,
                    dt,
                    r,
                    dup_cands.unfiltered(),
                    10.0,
                    None
                ),
                dup_v,
                "duplicate identical cylinders must behave identically to a single cylinder"
            );
            let wall_l = ObstacleFootprint::from_pose(
                p(-1.0, 0.5),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(1.0, 1.0, 0.5),
                false,
            );
            let wall_r = ObstacleFootprint::from_pose(
                p(1.0, 0.5),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(1.0, 1.0, 0.5),
                false,
            );
            let dup_walls = [wall_l, wall_l];
            let dup_wall_cands = super::lanes::Obstacles::new(&dup_walls, [r]);
            let w_slide_v = Vec3::new(3.0, 0.0, 1.5);
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    p(-0.10, -0.40),
                    w_slide_v,
                    dt,
                    r,
                    dup_wall_cands.unfiltered(),
                    10.0,
                    None
                ),
                w_slide_v,
                "duplicate identical wall boxes must leave velocity untouched"
            );

            // Flush coplanar composite wall (`wall_l = [-2, 0] x [0, 1]`, `wall_r = [0, 2] x [0, 1]`):
            // neither diagonal seam approach nor shallow 2.3° wall slide may kick backward.
            let flush_walls = [wall_l, wall_r];
            let flush_cands = super::lanes::Obstacles::new(&flush_walls, [r]);
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    p(-0.10, -0.40),
                    Vec3::new(3.0, 0.0, 1.5),
                    dt,
                    r,
                    flush_cands.unfiltered(),
                    10.0,
                    None
                ),
                Vec3::new(3.0, 0.0, 1.5),
                "flush coplanar composite-wall diagonal approach must not kick backward"
            );
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    p(-0.20, -0.381),
                    Vec3::new(5.0, 0.0, 0.2),
                    dt,
                    r,
                    flush_cands.unfiltered(),
                    10.0,
                    None
                ),
                Vec3::new(5.0, 0.0, 0.2),
                "flush coplanar composite-wall shallow slide must not kick backward"
            );

            // Already-overlapping start (`#329` escape): excluded so escape is never frozen.
            let inside_pos = p(-0.20, -0.03);
            assert!(cyl_a.push_out_xz(inside_pos, r).is_some());
            assert!(cyl_b.push_out_xz(inside_pos, r).is_some());
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    inside_pos,
                    fwd_v,
                    dt,
                    r,
                    cands_ab.unfiltered(),
                    10.0,
                    None
                ),
                fwd_v
            );

            // Y-disjoint obstacle on another deck does not form a pinch.
            let mut cyl_b_high = cyl_b;
            cyl_b_high.min_y = 5.0;
            cyl_b_high.max_y = 7.0;
            let obs_y = [cyl_a, cyl_b_high];
            let cands_y = super::lanes::Obstacles::new(&obs_y, [r]);
            assert_eq!(
                super::clamp_vel_by_obstacle_pinch(
                    cusp_pos,
                    fwd_v,
                    dt,
                    r,
                    cands_y.unfiltered(),
                    10.0,
                    None
                ),
                fwd_v
            );

            // `retreat_back_cap` & `speed_cap` enforcement on an angled 2-box pinch:
            // `fwd = (+1, 0, 0)`, `vel = (0.1, 0, -4.0)` entering two angled wall faces with
            // outward normals `n_1 ≈ (-0.7071, +0.7071)` and `n_2 ≈ (-0.99, +0.141)`. Without
            // `back_cap`, cone projection emits `≈ (-1.95, 0, -1.95)` (`back = +1.95`); with
            // `max_back = 0.0` it halts (`back <= 0.0`), with `max_back = 0.5` and `speed_cap = 0.6`
            // it emits a non-zero capped vector satisfying `u · n_1 >= 0 && u · n_2 >= 0`, and with
            // a `+Z`-biased velocity + `max_back = 0.0` it preserves a non-zero `+Z` lateral slide.
            let q_b1 = scrim_math::spatial::quat_from_rotation_y(-std::f32::consts::FRAC_PI_4);
            let n1 = Vec3::new(
                -std::f32::consts::FRAC_1_SQRT_2,
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
            );
            let b1_center = p(0.001, -0.04) - n1 * (0.5 + r);
            let b1 = ObstacleFootprint::from_pose(
                b1_center,
                q_b1,
                ObstacleShape::Box,
                Vec3::new(3.0, 1.0, 0.5),
                false,
            );
            let yaw2 = scrim_math::dmath::atan2(-0.99_f32, 0.141_f32);
            let q_b2 = scrim_math::spatial::quat_from_rotation_y(yaw2);
            let n2_axis = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                q_b2,
                ObstacleShape::Box,
                Vec3::new(3.0, 1.0, 0.5),
                false,
            )
            .axis_z;
            let b2_center = p(0.002, -0.08) - n2_axis * (0.5 + r);
            let b2 = ObstacleFootprint::from_pose(
                b2_center,
                q_b2,
                ObstacleShape::Box,
                Vec3::new(3.0, 1.0, 0.5),
                false,
            );
            let ang_obs = [b1, b2];
            let ang_cands = super::lanes::Obstacles::new(&ang_obs, [r]);
            let ang_pos = p(0.0, 0.0);
            let ang_vel = Vec3::new(0.1, 0.0, -4.0);
            assert!(b1.push_out_xz(ang_pos, r).is_none());
            assert!(b2.push_out_xz(ang_pos, r).is_none());
            let uncapped = super::clamp_vel_by_obstacle_pinch(
                ang_pos,
                ang_vel,
                dt,
                r,
                ang_cands.unfiltered(),
                10.0,
                None,
            );
            assert!(
                uncapped.x < -1.0,
                "uncapped angled pinch should project backward along feasible tangent: {uncapped:?}"
            );
            let cap0 = super::clamp_vel_by_obstacle_pinch(
                ang_pos,
                ang_vel,
                dt,
                r,
                ang_cands.unfiltered(),
                10.0,
                Some((Vec3::X, 0.0)),
            );
            assert!(
                -cap0.x <= 0.0,
                "retreat_back_cap=0.0 must forbid backward projection: {cap0:?}"
            );
            let cap05 = super::clamp_vel_by_obstacle_pinch(
                ang_pos,
                ang_vel,
                dt,
                r,
                ang_cands.unfiltered(),
                0.6,
                Some((Vec3::X, 0.5)),
            );
            assert!(
                cap05.length() > 0.4,
                "retreat_back_cap=0.5 must stay non-zero (not collapse to zero): {cap05:?}"
            );
            assert!(
                -(cap05.x as f64) <= 0.5,
                "retreat_back_cap=0.5 must hold strictly: {cap05:?}"
            );
            assert!(
                (cap05.x as f64) * (cap05.x as f64) + (cap05.z as f64) * (cap05.z as f64)
                    <= 0.6_f64 * 0.6_f64,
                "speed_cap=0.6 must hold strictly in f64: {cap05:?}"
            );
            assert!(
                f64::from(cap05.x) * f64::from(n1.x) + f64::from(cap05.z) * f64::from(n1.z) >= 0.0
                    && f64::from(cap05.x) * f64::from(n2_axis.x)
                        + f64::from(cap05.z) * f64::from(n2_axis.z)
                        >= 0.0,
                "cap05 must satisfy both obstacle cone half-spaces in f64: {cap05:?}"
            );
            // Non-zero `max_back = 0.0` lateral slide on the same 2-box geometry when `vel` has a
            // `+Z` component entering both boxes (`pos` close to both faces, `vel = (4.0, 0, 2.0)`).
            let b1_near = ObstacleFootprint::from_pose(
                p(0.005, 0.0) - n1 * (0.5 + r),
                q_b1,
                ObstacleShape::Box,
                Vec3::new(3.0, 1.0, 0.5),
                false,
            );
            let b2_near = ObstacleFootprint::from_pose(
                p(0.005, 0.0) - n2_axis * (0.5 + r),
                q_b2,
                ObstacleShape::Box,
                Vec3::new(3.0, 1.0, 0.5),
                false,
            );
            let near_obs = [b1_near, b2_near];
            let near_cands = super::lanes::Obstacles::new(&near_obs, [r]);
            let lat_vel = Vec3::new(4.0, 0.0, 2.0);
            assert!(b1_near.push_out_xz(ang_pos, r).is_none());
            assert!(b2_near.push_out_xz(ang_pos, r).is_none());
            assert!(b1_near.push_out_xz(ang_pos + lat_vel * dt, r).is_some());
            assert!(b2_near.push_out_xz(ang_pos + lat_vel * dt, r).is_some());
            let cap0_lat = super::clamp_vel_by_obstacle_pinch(
                ang_pos,
                lat_vel,
                dt,
                r,
                near_cands.unfiltered(),
                10.0,
                Some((Vec3::X, 0.0)),
            );
            assert!(
                cap0_lat.z > 1.5 && -(cap0_lat.x as f64) <= 0.0,
                "max_back=0.0 with +Z velocity must preserve non-zero +Z lateral slide: {cap0_lat:?}"
            );
            assert!(
                f64::from(cap0_lat.x) * f64::from(n1.x) + f64::from(cap0_lat.z) * f64::from(n1.z)
                    >= 0.0
                    && f64::from(cap0_lat.x) * f64::from(n2_axis.x)
                        + f64::from(cap0_lat.z) * f64::from(n2_axis.z)
                        >= 0.0,
                "cap0_lat must satisfy both obstacle cone half-spaces: {cap0_lat:?}"
            );
        }

        // 3. Piece 1 (`clamp_surface_legs_by_obstacles_with_pinch`): non-dominated pinch promotion,
        //    `pinch_halted` (including pure vertical riser distinction), `best.is_some()` promotion,
        //    90° L-corner promotion, and flush coplanar composite-wall sliding across the full seam.
        {
            let r = 0.38_f32;
            let cyl_a = ObstacleFootprint::from_pose(
                p(0.0, -1.30),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.92, 1.0, 0.92),
                false,
            );
            let cyl_b = ObstacleFootprint::from_pose(
                p(0.0, 1.70),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.38, 1.0, 1.38),
                false,
            );
            let pinch_obs = [cyl_a, cyl_b];
            let pinch_cands = super::lanes::Obstacles::new(&pinch_obs, [r]);
            let start = p(-0.305, -0.035);
            let into_wedge = p(-0.24, -0.035);
            assert!(cyl_a.push_out_xz(into_wedge, r).is_some());
            assert!(cyl_b.push_out_xz(into_wedge, r).is_some());
            let legs = [SurfaceLeg {
                poly: Some(0),
                a: start,
                b: into_wedge,
                is_riser: false,
            }];
            let (out, _, _) = super::clamp_surface_legs_by_obstacles_with_pinch(
                &quad,
                &legs,
                into_wedge,
                None,
                r,
                pinch_cands.unfiltered(),
                false,
            );
            assert!(cyl_a.push_out_xz(out, r).is_none());
            assert!(cyl_b.push_out_xz(out, r).is_none());

            // Starting right on the boundary (`out == start`) sets `pinch_halted == true`.
            let legs_at_rim = [SurfaceLeg {
                poly: Some(0),
                a: out,
                b: into_wedge,
                is_riser: false,
            }];
            let (out2, _, halted) = super::clamp_surface_legs_by_obstacles_with_pinch(
                &quad,
                &legs_at_rim,
                into_wedge,
                None,
                r,
                pinch_cands.unfiltered(),
                false,
            );
            assert_eq!(out2, out);
            assert!(
                halted,
                "zero-progress non-dominated pinch backoff must report step_halted"
            );

            // Single-obstacle `t0 == 0` swept-crossing stall (e.g. grazing/crossing a single
            // obstacle from its exact rim) also reports `step_halted == true`.
            let solo_thin = ObstacleFootprint::from_pose(
                p(0.50, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 1.0), // inflated x in [0.07, 0.93]
                false,
            );
            let solo_thin_obs = [solo_thin];
            let solo_thin_cands = super::lanes::Obstacles::new(&solo_thin_obs, [r]);
            let solo_start = p(0.07, 0.0);
            let solo_across = p(1.20, 0.0);
            assert!(solo_thin.push_out_xz(solo_start, r).is_none());
            assert!(solo_thin.push_out_xz(solo_across, r).is_none());
            let solo_legs = [SurfaceLeg {
                poly: Some(0),
                a: solo_start,
                b: solo_across,
                is_riser: false,
            }];
            let (solo_out, _, solo_halted) = super::clamp_surface_legs_by_obstacles_with_pinch(
                &quad,
                &solo_legs,
                solo_across,
                None,
                r,
                solo_thin_cands.unfiltered(),
                false,
            );
            assert_eq!(solo_out, solo_start);
            assert!(
                solo_halted,
                "single-obstacle t0 == 0 crossing stall must report step_halted"
            );

            // Pure vertical riser followed by an upper-deck pinch at `t0 == 0`: clamping onto the
            // riser top (`y == 1.0 != start_ref.y == 0.0`) moved vertically so `pinch_halted == false`.
            let mut cyl_a_hi = cyl_a;
            cyl_a_hi.min_y = 0.8;
            cyl_a_hi.max_y = 2.0;
            let mut cyl_b_hi = cyl_b;
            cyl_b_hi.min_y = 0.8;
            cyl_b_hi.max_y = 2.0;
            let hi_obs = [cyl_a_hi, cyl_b_hi];
            let hi_cands = super::lanes::Obstacles::new(&hi_obs, [r]);
            let riser_top = Vec3::new(out.x, 1.0, out.z);
            let riser_legs = [
                SurfaceLeg {
                    poly: None,
                    a: Vec3::new(out.x, 0.0, out.z),
                    b: riser_top,
                    is_riser: true,
                },
                SurfaceLeg {
                    poly: None,
                    a: riser_top,
                    b: Vec3::new(into_wedge.x, 1.0, into_wedge.z),
                    is_riser: false,
                },
            ];
            let (r_out, _, r_halted) = super::clamp_surface_legs_by_obstacles_with_pinch(
                &quad,
                &riser_legs,
                Vec3::new(into_wedge.x, 1.0, into_wedge.z),
                None,
                r,
                hi_cands.unfiltered(),
                false,
            );
            assert_eq!(r_out, riser_top);
            assert!(
                !r_halted,
                "vertical riser climb to upper deck must not falsely report zero-progress pinch_halted"
            );

            // `best.is_some()` promotion: earlier shallow `non_crossing` obstacle B (`t0 ≈ 0.25`)
            // combined with a later genuinely-crossed obstacle C (`t0 ≈ 0.50`) must promote B so
            // backoff stops clear of BOTH B and C.
            let near_shallow = ObstacleFootprint::from_pose(
                p(0.5, 0.90),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.60, 1.0, 0.60),
                false,
            );
            let far_cross = ObstacleFootprint::from_pose(
                p(1.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.15, 1.0, 0.15),
                false,
            );
            let mix_obs = [far_cross, near_shallow];
            let mix_cands = super::lanes::Obstacles::new(&mix_obs, [r]);
            let mix_legs = [SurfaceLeg {
                poly: Some(0),
                a: p(-1.0, 0.0),
                b: p(1.6, 0.0),
                is_riser: false,
            }];
            let (mix_out, _, _) = super::clamp_surface_legs_by_obstacles_with_pinch(
                &quad,
                &mix_legs,
                p(1.6, 0.0),
                None,
                r,
                mix_cands.unfiltered(),
                false,
            );
            assert!(near_shallow.push_out_xz(mix_out, r).is_none());
            assert!(far_cross.push_out_xz(mix_out, r).is_none());

            // 90° L-corner of two boxes (`[-2, 0] x [0, 1]` and `[0, 1] x [-2, 0]`) is non-dominated
            // and clamps cleanly outside both boxes.
            let wall_l = ObstacleFootprint::from_pose(
                p(-1.0, 0.5),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(1.0, 1.0, 0.5),
                false,
            );
            let wall_r = ObstacleFootprint::from_pose(
                p(1.0, 0.5),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(1.0, 1.0, 0.5),
                false,
            );
            let wall_perp = ObstacleFootprint::from_pose(
                p(0.5, -1.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 1.0),
                false,
            );
            let corner_obs = [wall_l, wall_perp];
            let corner_cands = super::lanes::Obstacles::new(&corner_obs, [r]);
            let c_start = p(-0.45, -0.45);
            let c_end = p(-0.30, -0.30);
            assert!(wall_l.push_out_xz(c_start, r).is_none());
            assert!(wall_perp.push_out_xz(c_start, r).is_none());
            assert!(wall_l.push_out_xz(c_end, r).is_some());
            assert!(wall_perp.push_out_xz(c_end, r).is_some());
            let c_legs = [SurfaceLeg {
                poly: Some(0),
                a: c_start,
                b: c_end,
                is_riser: false,
            }];
            let (c_out, _, _) = super::clamp_surface_legs_by_obstacles_with_pinch(
                &quad,
                &c_legs,
                c_end,
                None,
                r,
                corner_cands.unfiltered(),
                false,
            );
            assert!(wall_l.push_out_xz(c_out, r).is_none());
            assert!(wall_perp.push_out_xz(c_out, r).is_none());

            // Flush coplanar composite wall (`[-2, 0] x [0, 1]` and `[0, 2] x [0, 1]`): shallow slides
            // at dead-center `(0, -0.35)`, off-seam left `(-0.05, -0.35)`, off-seam right `(+0.05, -0.35)`,
            // and resting on the flat wall `(-0.05, -0.38) -> (+0.05, -0.35)` must ALL stay unblocked!
            let walls = [wall_l, wall_r];
            let wall_cands = super::lanes::Obstacles::new(&walls, [r]);
            for (w_start, w_end) in [
                (p(-0.10, -0.40), p(0.0, -0.35)),
                (p(-0.10, -0.40), p(-0.05, -0.35)),
                (p(0.10, -0.40), p(0.05, -0.35)),
                (p(-0.05, -0.38), p(0.05, -0.35)),
            ] {
                assert!(wall_l.push_out_xz(w_start, r).is_none());
                assert!(wall_r.push_out_xz(w_start, r).is_none());
                assert!(wall_l.push_out_xz(w_end, r).is_some());
                assert!(wall_r.push_out_xz(w_end, r).is_some());
                let wall_legs = [SurfaceLeg {
                    poly: Some(0),
                    a: w_start,
                    b: w_end,
                    is_riser: false,
                }];
                let (w_out, _, w_halted) = super::clamp_surface_legs_by_obstacles_with_pinch(
                    &quad,
                    &wall_legs,
                    w_end,
                    None,
                    r,
                    wall_cands.unfiltered(),
                    false,
                );
                assert_eq!(
                    w_out, w_end,
                    "coplanar flush two-box wall slide ({w_start:?} -> {w_end:?}) must not be blocked"
                );
                assert!(!w_halted);
            }
        }

        // 4. Piece 2 (`push_out_obstacles_on_surface_with_revert`):
        //    (a) Clear start pushed into a stuck wedge reverts (`reverted == true`).
        //    (b) Overlapping start (`#329`) does NOT revert and runs multi-obstacle escape.
        //    (c) Single-obstacle push resolving cleanly on pass 1 does NOT revert.
        //    (d) 3-pass push finishing strictly clear (`last_pass_pushed && n_active == 0`) does NOT revert.
        //    (e) Stuck single-obstacle + static navmesh wall (`n_active == 1`) reverts cleanly.
        //    (f) `rev_pos` clear of pinching pair but overlapping an unrelated 3rd obstacle does NOT revert.
        //    (g) `rev_np` on a different polygon restores both position and consistent `poly`.
        {
            let r = 0.38_f32;
            let cyl_a = ObstacleFootprint::from_pose(
                p(0.0, -1.30),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.92, 1.0, 0.92),
                false,
            );
            let cyl_b = ObstacleFootprint::from_pose(
                p(0.0, 1.70),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.38, 1.0, 1.38),
                false,
            );
            let pinch_obs = [cyl_a, cyl_b];
            let pinch_cands = super::lanes::Obstacles::new(&pinch_obs, [r]);
            let clear_rev = p(-0.35, -0.04);
            let clear_np = Some(NavPoint {
                pos: clear_rev,
                poly: 0,
                dist_sq: 0.0,
            });
            let stuck_pos = p(-0.10, -0.03);
            let stuck_np = Some(NavPoint {
                pos: stuck_pos,
                poly: 0,
                dist_sq: 0.0,
            });
            // (a) Clear start -> reverts cleanly instead of bouncing/teleporting.
            let (out_a, _, rev_a) = super::push_out_obstacles_on_surface_with_revert(
                &quad,
                stuck_np,
                stuck_pos,
                r,
                u32::MAX,
                pinch_cands.unfiltered(),
                true,
                Some((clear_rev, clear_np)),
            )
            .unwrap();
            assert!(rev_a, "stuck wedge with clear revert pose must revert");
            assert_eq!(out_a, clear_rev);

            // (b) Overlapping revert pose (`#329`) -> does NOT revert; escapes via multi-obstacle escape.
            let (out_b, _, rev_b) = super::push_out_obstacles_on_surface_with_revert(
                &quad,
                stuck_np,
                stuck_pos,
                r,
                u32::MAX,
                pinch_cands.unfiltered(),
                true,
                Some((stuck_pos, stuck_np)),
            )
            .unwrap();
            assert!(!rev_b, "overlapping start must never revert");
            assert!(cyl_a.push_out_xz(out_b, r).is_none());
            assert!(cyl_b.push_out_xz(out_b, r).is_none());

            // (c) Single-obstacle push clears cleanly without reverting.
            let one_obs = [cyl_a];
            let one_cands = super::lanes::Obstacles::new(&one_obs, [r]);
            let one_in = p(-1.25, -1.30);
            let one_rev = p(-1.40, -1.30);
            let (out_c, _, rev_c) = super::push_out_obstacles_on_surface_with_revert(
                &quad,
                Some(NavPoint {
                    pos: one_in,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                one_in,
                r,
                u32::MAX,
                one_cands.unfiltered(),
                true,
                Some((
                    one_rev,
                    Some(NavPoint {
                        pos: one_rev,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                )),
            )
            .unwrap();
            assert!(!rev_c, "resolved single-obstacle push must not revert");
            assert!(cyl_a.push_out_xz(out_c, r).is_none());
            assert!(
                out_c.x > one_rev.x,
                "push-out should stay at rim, not jump back to revert"
            );

            // (d) 3-pass push finishing strictly clear (`last_pass_pushed == true && n_active == 0`)
            //     must NOT revert: chain 3 nested-leftward disks in reverse slice order `[d0, d1, d2]`
            //     so pass 1 starts strictly inside `d2` only (`x = +2.80`) and pushes past `d1`'s center
            //     (`x = -0.10`) to `x = -0.40 - eps`, pass 2 pushes out of `d1` past `d0`'s center
            //     (`x = -2.00`) to `x = -2.10 - eps`, and pass 3 pushes out of `d0` to `x = -2.90 - eps`
            //     (`last_pass_pushed == true`, `n_active == 0`).
            let d0 = ObstacleFootprint::from_pose(
                p(-2.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.52, 1.0, 0.52), // inflated R = 0.90 -> [-2.90, -1.10]
                false,
            );
            let d1 = ObstacleFootprint::from_pose(
                p(-0.10, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.62, 1.0, 1.62), // inflated R = 2.00 -> [-2.10, +1.90]
                false,
            );
            let d2 = ObstacleFootprint::from_pose(
                p(3.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(3.02, 1.0, 3.02), // inflated R = 3.40 -> [-0.40, +6.40]
                false,
            );
            let chain_obs = [d0, d1, d2];
            let chain_cands = super::lanes::Obstacles::new(&chain_obs, [r]);
            let chain_start = p(2.80, 0.0);
            let chain_rev = p(7.0, 0.0);
            assert!(d0.push_out_xz(chain_start, r).is_none());
            assert!(d1.push_out_xz(chain_start, r).is_none());
            assert!(d2.push_out_xz(chain_start, r).is_some());
            for obs in &chain_obs {
                assert!(obs.push_out_xz(chain_rev, r).is_none());
            }
            let (out_d, _, rev_d) = super::push_out_obstacles_on_surface_with_revert(
                &quad,
                Some(NavPoint {
                    pos: chain_start,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                chain_start,
                r,
                u32::MAX,
                chain_cands.unfiltered(),
                true,
                Some((
                    chain_rev,
                    Some(NavPoint {
                        pos: chain_rev,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                )),
            )
            .unwrap();
            assert!(
                !rev_d,
                "3-pass push finishing clear (n_active == 0) must never revert"
            );
            assert!(out_d.x < -2.89, "should land cleanly outside d0: {out_d:?}");
            for obs in &chain_obs {
                assert!(obs.push_out_xz(out_d, r).is_none());
            }

            // (e) Stuck single-obstacle + static navmesh boundary wall (`n_active == 1`) reverts cleanly.
            let thin_strip = NavMesh::from_polys(
                vec![p(-1.0, -0.3), p(-1.0, 0.3), p(1.0, 0.3), p(1.0, -0.3)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let blocker = ObstacleFootprint::from_pose(
                p(0.50, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.40, 1.0, 2.0), // inflated x in [-0.28, +1.28] — pushes x=0.95 +X into wall at x=1.0
                false,
            );
            let wall_pinch_obs = [blocker];
            let wall_pinch_cands = super::lanes::Obstacles::new(&wall_pinch_obs, [r]);
            let strip_rev = p(-0.5, 0.0);
            let strip_stuck = p(0.95, 0.0); // right of blocker center 0.50 -> +X push hits static right wall at x = 1.0
            assert!(blocker.push_out_xz(strip_rev, r).is_none());
            assert!(
                blocker
                    .push_out_xz(strip_stuck, r)
                    .is_some_and(|(n, _)| n.x > 0.5)
            );
            let (out_e, _, rev_e) = super::push_out_obstacles_on_surface_with_revert(
                &thin_strip,
                Some(NavPoint {
                    pos: strip_stuck,
                    poly: 0,
                    dist_sq: 0.0,
                }),
                strip_stuck,
                r,
                u32::MAX,
                wall_pinch_cands.unfiltered(),
                true,
                Some((
                    strip_rev,
                    Some(NavPoint {
                        pos: strip_rev,
                        poly: 0,
                        dist_sq: 0.0,
                    }),
                )),
            )
            .unwrap();
            assert!(
                rev_e,
                "stuck single-obstacle + static navmesh wall must revert to clear start"
            );
            assert_eq!(out_e, strip_rev);

            // (f) `rev_pos` clear of the pinching pair `(cyl_a, cyl_b)` but overlapping an unrelated
            //     3rd obstacle must NOT revert (must run multi-obstacle escape instead).
            let third_obs = ObstacleFootprint::from_pose(
                clear_rev,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.10, 1.0, 0.10),
                false,
            );
            let three_obs = [cyl_a, cyl_b, third_obs];
            let three_cands = super::lanes::Obstacles::new(&three_obs, [r]);
            let (out_f, _, rev_f) = super::push_out_obstacles_on_surface_with_revert(
                &quad,
                stuck_np,
                stuck_pos,
                r,
                u32::MAX,
                three_cands.unfiltered(),
                true,
                Some((clear_rev, clear_np)),
            )
            .unwrap();
            assert!(
                !rev_f,
                "revert_clear overlapping an unrelated 3rd obstacle must not revert"
            );
            assert!(cyl_a.push_out_xz(out_f, r).is_none());
            assert!(cyl_b.push_out_xz(out_f, r).is_none());
            assert!(third_obs.push_out_xz(out_f, r).is_none());

            // (g) Cross-polygon revert restores both `rev_pos` and its own `rev_np.poly`.
            let two_poly = NavMesh::from_polys(
                vec![
                    p(-20.0, -20.0),
                    p(-20.0, 20.0),
                    p(-0.20, 20.0),
                    p(-0.20, -20.0),
                    p(20.0, 20.0),
                    p(20.0, -20.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]), // poly 0: x <= -0.20
                    PolyInput::new(vec![3, 2, 4, 5]), // poly 1: x >= -0.20
                ],
            )
            .unwrap();
            let rev_poly0 = NavPoint {
                pos: clear_rev,
                poly: 0,
                dist_sq: 0.0,
            };
            let stuck_poly1 = NavPoint {
                pos: stuck_pos,
                poly: 1,
                dist_sq: 0.0,
            };
            let (out_g, out_g_np, rev_g) = super::push_out_obstacles_on_surface_with_revert(
                &two_poly,
                Some(stuck_poly1),
                stuck_pos,
                r,
                u32::MAX,
                pinch_cands.unfiltered(),
                true,
                Some((clear_rev, Some(rev_poly0))),
            )
            .unwrap();
            assert!(rev_g);
            assert_eq!(out_g, clear_rev);
            assert_eq!(out_g_np.map(|np| np.poly), Some(0));
        }
    }

    #[test]
    fn issue_358_obstacle_filter_unit_invariants() {
        use crate::mesh::NavMesh;
        use crate::query::{ObstacleFootprint, SurfaceLeg};
        use crate::types::{NavObstacle, ObstacleShape};
        use scrim_math::glam::Quat;

        let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);

        // 1. Builder defaults, symmetry, disabled guard, and zero-bitmask behavior.
        let a_def = NavAgent::new(0.34, 2.0);
        let o_def = NavObstacle::cuboid(0.25, 1.0, 4.0);
        assert_eq!((a_def.obstacle_layer, a_def.obstacle_mask), (1, u32::MAX));
        assert_eq!((o_def.agent_layer, o_def.agent_mask), (1, u32::MAX));
        assert!(a_def.interacts_with_obstacle(&o_def));
        assert!(o_def.affects_agent(&a_def));

        let a_l1 = NavAgent::new(0.34, 2.0).with_obstacle_layer_mask(1, u32::MAX);
        let a_l2 = NavAgent::new(0.34, 2.0).with_obstacle_layer_mask(2, u32::MAX);
        let o_only_l1 = NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(1, 1);
        assert!(a_l1.interacts_with_obstacle(&o_only_l1));
        assert!(!a_l2.interacts_with_obstacle(&o_only_l1));

        let mut o_off = o_only_l1.clone();
        o_off.enabled = false;
        assert!(!a_l1.interacts_with_obstacle(&o_off));
        assert!(!o_off.affects_agent(&a_l1));

        let a_no_layer4 = NavAgent::new(0.34, 2.0).with_obstacle_layer_mask(1, !4);
        let o_layer4 = NavObstacle::cylinder(0.5, 1.0).with_agent_layer_mask(4, u32::MAX);
        assert!(!a_no_layer4.interacts_with_obstacle(&o_layer4));
        assert!(a_no_layer4.interacts_with_obstacle(&o_def));
        assert!(a_def.interacts_with_obstacle(&o_layer4));

        // 2. `hash_blocking_obstacles_for_agent` ignores non-matching and `blocks_path = false`
        //    obstacles, and changes immediately when a matching blocking obstacle toggles or moves.
        let e0 = Entity {
            index: 1,
            generation: 0,
        };
        let e1 = Entity {
            index: 2,
            generation: 0,
        };
        let fp_blk_a = ObstacleFootprint::from_pose(
            p(0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            true,
        );
        let fp_blk_b = ObstacleFootprint::from_pose(
            p(3.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            true,
        );
        let fp_local = ObstacleFootprint::from_pose(
            p(1.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            false,
        );
        let h_empty = super::hash_blocking_obstacles_for_agent(&[], 2, u32::MAX);
        let obs_l1_only = [(e0, fp_blk_a, 1u32, 1u32), (e1, fp_local, 1u32, 2u32)];
        assert_eq!(
            super::hash_blocking_obstacles_for_agent(&obs_l1_only, 2, u32::MAX),
            h_empty,
            "non-matching blocking obstacle and matching local-only obstacle must keep layer-2 hash equal to empty"
        );
        let obs_both = [(e0, fp_blk_a, 1u32, 1u32), (e1, fp_blk_b, 1u32, 2u32)];
        let h_l2_with_b = super::hash_blocking_obstacles_for_agent(&obs_both, 2, u32::MAX);
        assert_ne!(h_l2_with_b, h_empty);
        assert_eq!(
            super::hash_blocking_obstacles_for_agent(&obs_both, 1, u32::MAX),
            super::hash_blocking_obstacles_for_agent(&[(e0, fp_blk_a, 1, 1)], 1, u32::MAX),
            "layer-1 hash must be completely unaffected by layer-2 blocking obstacle"
        );

        // 3. `filter_agent_obstacles` fast paths and exact `orig_indices` remapping.
        let fps = [fp_blk_a, fp_blk_b];
        let mut buf = Vec::new();
        let mut orig = Vec::new();
        let (sl_empty, id_empty) = super::filter_agent_obstacles(
            &obs_both,
            &fps,
            false,
            1,
            3,
            4,
            u32::MAX,
            &mut buf,
            Some(&mut orig),
        );
        assert!(sl_empty.is_empty() && !id_empty && orig.is_empty());

        let (sl_l2, id_l2) = super::filter_agent_obstacles(
            &obs_both,
            &fps,
            false,
            1,
            3,
            2,
            u32::MAX,
            &mut buf,
            Some(&mut orig),
        );
        assert!(!id_l2);
        assert_eq!(sl_l2.len(), 1);
        assert_eq!(sl_l2[0].center, fp_blk_b.center);
        assert_eq!(orig, vec![1]);

        let obs_def = [
            (e0, fp_blk_a, 1u32, u32::MAX),
            (e1, fp_blk_b, 1u32, u32::MAX),
        ];
        let (sl_id, id_def) = super::filter_agent_obstacles(
            &obs_def,
            &fps,
            true,
            1,
            u32::MAX,
            1,
            u32::MAX,
            &mut buf,
            Some(&mut orig),
        );
        assert!(id_def);
        assert_eq!(sl_id.len(), 2);
        // Non-matching agents against `obs_all_default == true` must return `(&[], false)` with cleared `orig`.
        for (al, am) in [(0u32, u32::MAX), (1, 0), (1, 2), (2, 2)] {
            orig.push(99);
            let (sl_none, id_none) = super::filter_agent_obstacles(
                &obs_def,
                &fps,
                true,
                1,
                u32::MAX,
                al,
                am,
                &mut buf,
                Some(&mut orig),
            );
            assert!(
                !id_none,
                "obs_all_default must not match ({al:#x}, {am:#x})"
            );
            assert!(sl_none.is_empty());
            assert!(orig.is_empty());
        }
        // Any non-zero `al` paired with `(am & 1) != 0` matches `obs_all_default == true` via zero-copy identity.
        let (sl_hi, id_hi) = super::filter_agent_obstacles(
            &obs_def,
            &fps,
            true,
            1,
            u32::MAX,
            1 << 31,
            1 | (1 << 30),
            &mut buf,
            Some(&mut orig),
        );
        assert!(id_hi);
        assert_eq!(sl_hi.len(), 2);
        assert!(orig.is_empty());
        // Empty obstacle set with `obs_all_default == true` returns `(&[], false)`.
        let (sl_empty, id_empty) = super::filter_agent_obstacles(
            &[],
            &[],
            true,
            0,
            0,
            1,
            u32::MAX,
            &mut buf,
            Some(&mut orig),
        );
        assert!(!id_empty);
        assert!(sl_empty.is_empty());
        assert!(orig.is_empty());

        // 4. Direct filtered `clamp_vel_by_obstacle_pinch`, `clamp_surface_legs_by_obstacles_with_pinch`,
        //    and `push_out_obstacles_on_surface_with_revert`: excluded agent ignores pinch completely,
        //    while matching agent halts/reverts identically to unfiltered behavior.
        let r = 0.38_f32;
        let dt = 1.0_f32 / 30.0;
        let cyl_a = ObstacleFootprint::from_pose(
            p(0.0, -1.30),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.92, 1.0, 0.92),
            false,
        );
        let cyl_b = ObstacleFootprint::from_pose(
            p(0.0, 1.70),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(1.38, 1.0, 1.38),
            false,
        );
        let pinch_obs = [cyl_a, cyl_b];
        let pinch_filters = [(1u32, 1u32), (1u32, 1u32)];
        let cands = super::lanes::Obstacles::new_filtered(&pinch_obs, &pinch_filters, [r]);
        let cusp = p(-0.305, -0.035);
        let fwd_v = Vec3::new(5.32, 0.0, -0.60);
        assert_eq!(
            super::clamp_vel_by_obstacle_pinch(
                cusp,
                fwd_v,
                dt,
                r,
                cands.for_agent(2, u32::MAX),
                10.0,
                None
            ),
            fwd_v,
            "excluded agent must bypass pinch velocity projection"
        );
        assert_eq!(
            super::clamp_vel_by_obstacle_pinch(
                cusp,
                fwd_v,
                dt,
                r,
                cands.for_agent(1, u32::MAX),
                10.0,
                None
            ),
            Vec3::ZERO,
            "matching agent must halt on pinch velocity projection"
        );

        let deep = p(-0.18, -0.03);
        let legs = [SurfaceLeg {
            poly: None,
            a: cusp,
            b: deep,
            is_riser: false,
        }];
        let (ex_pos, _, ex_halt) = super::clamp_surface_legs_by_obstacles_with_pinch(
            &NavMesh::empty(),
            &legs,
            deep,
            None,
            r,
            cands.for_agent(2, u32::MAX),
            false,
        );
        assert_eq!(ex_pos, deep);
        assert!(!ex_halt);

        let (m_pos, _, _) = super::clamp_surface_legs_by_obstacles_with_pinch(
            &NavMesh::empty(),
            &legs,
            deep,
            None,
            r,
            cands.for_agent(1, u32::MAX),
            false,
        );
        let (unflt_pos, _, _) = super::clamp_surface_legs_by_obstacles_with_pinch(
            &NavMesh::empty(),
            &legs,
            deep,
            None,
            r,
            cands.unfiltered(),
            false,
        );
        assert_eq!(m_pos, unflt_pos);
        assert!(cyl_a.push_out_xz(m_pos, r).is_none());
        assert!(cyl_b.push_out_xz(m_pos, r).is_none());
        let halt_legs = [SurfaceLeg {
            poly: None,
            a: m_pos,
            b: deep,
            is_riser: false,
        }];
        let (m_pos2, _, m_halt2) = super::clamp_surface_legs_by_obstacles_with_pinch(
            &NavMesh::empty(),
            &halt_legs,
            deep,
            None,
            r,
            cands.for_agent(1, u32::MAX),
            false,
        );
        assert_eq!(m_pos2, m_pos);
        assert!(m_halt2);

        let (ex_po, _, ex_rev) = super::push_out_obstacles_on_surface_with_revert(
            &NavMesh::empty(),
            None,
            deep,
            r,
            u32::MAX,
            cands.for_agent(2, u32::MAX),
            false,
            Some((cusp, None)),
        )
        .unwrap();
        assert_eq!(ex_po, deep);
        assert!(!ex_rev);

        let (m_po, _, m_rev) = super::push_out_obstacles_on_surface_with_revert(
            &NavMesh::empty(),
            None,
            deep,
            r,
            u32::MAX,
            cands.for_agent(1, u32::MAX),
            false,
            Some((cusp, None)),
        )
        .unwrap();
        assert_eq!(m_po, cusp);
        assert!(m_rev);
    }
}
