//! Only matching local contacts can brake a route. No cached state across ticks.
use super::{
    AgentWork, Error, NavConfig, NavMesh, ObstacleFootprint, ObstacleShape, Vec3, arrival_vert_tol,
    circle_circle_intersections_f64, clamp_xz_length, cmp_f64_key, dist_sq_point_segment_xz,
    dist_sq_xz, dmath, nearest_point, raycast_nav_checked, step_velocity,
    try_connected_surface_point,
};
use crate::query::crosses_local_gap;

/// Deepest cylinder contact on each side of the preferred direction. Use a
/// geometry tie-break so candidate selection is independent of insertion order.
#[derive(Default)]
pub(super) struct LocalGap<'a> {
    sides: [Option<(f32, &'a ObstacleFootprint)>; 2],
}

impl<'a> LocalGap<'a> {
    pub(super) fn contact(&mut self, a: &AgentWork, obs: &'a ObstacleFootprint, depth: f32) {
        if obs.blocks_path || obs.kind != ObstacleShape::Cylinder {
            return;
        }
        let x = f64::from(obs.center.x) - f64::from(a.pos.x);
        let z = f64::from(obs.center.z) - f64::from(a.pos.z);
        let cross = f64::from(a.pref_vel.x) * z - f64::from(a.pref_vel.z) * x;
        if cross == 0.0 {
            return;
        }
        let key = |d: f32, post: &ObstacleFootprint| {
            [
                d,
                post.center.x,
                post.center.z,
                post.half_extents.x,
                post.min_y,
                post.max_y,
            ]
            .map(f64::from)
        };
        let slot = &mut self.sides[usize::from(cross > 0.0)];
        if slot.is_none_or(|(old, post)| cmp_f64_key(&key(depth, obs), &key(old, post)).is_gt()) {
            *slot = Some((depth, obs));
        }
    }

    pub(super) fn closed_ahead(
        &self,
        a: &AgentWork,
        steered: Vec3,
        mesh: &NavMesh,
        cfg: &NavConfig,
        dt: f32,
    ) -> Result<bool, Error> {
        let [Some((_, left)), Some((_, right))] = self.sides else {
            return Ok(false);
        };
        // Only opposing faces. Use the true opening without the steering skin.
        let lx = f64::from(left.center.x) - f64::from(a.pos.x);
        let lz = f64::from(left.center.z) - f64::from(a.pos.z);
        let rx = f64::from(right.center.x) - f64::from(a.pos.x);
        let rz = f64::from(right.center.z) - f64::from(a.pos.z);
        let required = f64::from(left.half_extents.x)
            + f64::from(right.half_extents.x)
            + 2.0 * f64::from(a.agent.radius);
        let dx = lx - rx;
        let dz = lz - rz;
        if lx * rx + lz * rz >= 0.0 || dx * dx + dz * dz >= required * required {
            return Ok(false);
        }
        // Preserve outward steering and momentum after a retarget.
        // A route receding from one post can slide around the other
        // unless its step would cross the row before push-out can respond.
        let receding = |v: Vec3| {
            let vx = f64::from(v.x);
            let vz = f64::from(v.z);
            lx * vx + lz * vz <= 0. || rx * vx + rz * vz <= 0.
        };
        let across = |v: Vec3| dx * f64::from(v.z) - dz * f64::from(v.x);
        let desired = clamp_xz_length(steered, a.agent.max_speed);
        let (step, _) = step_velocity(a, desired, dt);
        if across(desired) <= 0.0 || across(step) <= 0.0 {
            return Ok(false);
        }
        // Let an actual step headed around an end of the row continue
        // in the requested lateral direction. A correction that alternates
        // between the two faces is not a slide.
        let end = a.pos + step * dt;
        let misses_row = (f64::from(step.x) * lz - f64::from(step.z) * lx)
            * (f64::from(step.x) * rz - f64::from(step.z) * rx)
            > 0.;
        let along = |v: Vec3| dx * f64::from(v.x) + dz * f64::from(v.z);
        let slide = misses_row
            && along(a.pref_vel) * along(step) > 0.0
            && along(a.steered_vel) * along(step) >= 0.0;
        if receding(a.pref_vel) || (receding(step) && slide) {
            // A step can emerge on the far side of a post itself. Its
            // endpoint push would then complete the crossing.
            if across(step) * f64::from(dt) < dx * lz - dz * lx
                || [left, right].iter().all(|post| {
                    post.blocked_interval_on_segment(a.pos, end, a.agent.radius)
                        .is_none()
                })
            {
                return Ok(false);
            }
        }
        let agent = &a.agent;
        let i = agent.waypoint_index as usize;
        let Some(&wp) = agent.path.get(i) else {
            return Ok(false);
        };
        let start = if cfg.snap_to_surface && !mesh.is_empty() {
            let Some(np) = nearest_point(mesh, a.pos, cfg.max_vertical_snap, agent.mask)? else {
                return Ok(false);
            };
            Some(np)
        } else {
            None
        };
        let mut goal = agent.target.filter(|_| i + 1 == agent.path.len());
        // A walker can recenter at the near corner of the two clearance
        // circles even when the straight chord to its goal grazes a post.
        // Left and right are ordered by the preferred heading, so the first
        // (left-hand) intersection is always on the approach side.
        if let Some(target) = goal
            && let Some([x, z]) = circle_circle_intersections_f64(left, right, agent.radius)[0]
        {
            let corner = Vec3::new(x as f32, a.pos.y, z as f32);
            if dist_sq_xz(corner, target).sqrt() <= agent.arrival_tolerance {
                let reachable = match start {
                    Some(np) => {
                        try_connected_surface_point(mesh, np, corner, agent.mask).map(|p| p.pos)
                    }
                    None => Some(corner),
                };
                if reachable.is_some_and(|p| (p.y - target.y).abs() <= arrival_vert_tol(cfg, agent))
                {
                    return Ok(false);
                }
            }
        }
        // Check the actual arrival disk, even for a displaced final waypoint.
        // Its near edge has to be reachable *before* the first solid contact.
        let mut reachable = false;
        let mut crosses = |u: Vec3, v: Vec3| {
            if let Some(target) = goal {
                let mut until = 1.;
                for post in [left, right] {
                    if let Some((entry, _)) = post.blocked_interval_on_segment(u, v, agent.radius) {
                        until = dmath::min(until, entry);
                        goal = None;
                    }
                }
                if reaches_disk(
                    u,
                    u.lerp(v, until),
                    target,
                    agent.arrival_tolerance,
                    arrival_vert_tol(cfg, agent),
                ) {
                    reachable = true;
                    return true;
                }
            }
            crosses_local_gap(u, v, left, right)
        };
        let hit = if let Some(np) = start {
            raycast_nav_checked(mesh, np, wp, agent.mask, crosses)?.1
        } else {
            crosses(a.pos, Vec3::new(wp.x, a.pos.y, wp.z))
        };
        Ok(hit && !reachable)
    }
}

// Clip to the target's deck first. On ramps the closest XZ point may still
// be outside the vertical arrival band.
fn reaches_disk(u: Vec3, v: Vec3, goal: Vec3, tol: f32, vertical: f32) -> bool {
    let (low, high) = if u.y <= v.y { (u, v) } else { (v, u) };
    let bottom = goal.y - vertical;
    let top = goal.y + vertical;
    if low.y > top || high.y < bottom {
        return false;
    }
    let at = |y| low.lerp(high, (y - low.y) / (high.y - low.y));
    let a = if low.y < bottom { at(bottom) } else { low };
    let b = if high.y > top { at(top) } else { high };
    dist_sq_point_segment_xz(goal, a, b) <= f64::from(tol) * f64::from(tol)
}

#[cfg(test)]
#[test]
fn arrival_requires_simultaneous_horizontal_and_vertical_reach() {
    let top = Vec3::new(2., 2., 0.);
    for (u, v) in [(Vec3::ZERO, top), (top, Vec3::ZERO)] {
        assert!(reaches_disk(u, v, Vec3::new(1., 1., 0.), 0.25, 0.35));
        assert!(!reaches_disk(u, v, Vec3::new(1., 0., 0.), 0.25, 0.35));
    }
}
