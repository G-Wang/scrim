//! Clear-to-clear crossings during integration (#364). Ordinary glancing
//! contacts, endpoint overlaps and initial penetration retain their response.
use super::{
    Error, NavAgent, NavMesh, NavPoint, ObstacleFootprint, Obstacles, Vec3, raycast_nav,
    raycast_nav_checked,
};
use crate::query::{MAX_SURFACE_LEGS, move_along_surface_traced};

#[cfg(test)]
mod tests;

impl Obstacles<'_> {
    pub(super) fn sweep_on_surface(
        &self,
        mesh: &NavMesh,
        start: NavPoint,
        target: Vec3,
        agent: &NavAgent,
    ) -> Result<NavPoint, Error> {
        if !self.has_local {
            return super::move_along_surface(mesh, start, target, agent.mask);
        }
        let mut legs = [(start, start); MAX_SURFACE_LEGS];
        let mut n = 0;
        let end = move_along_surface_traced(mesh, start, target, agent.mask, |a, b| {
            legs[n] = (a, b);
            n += 1;
        })?;
        clip(
            &legs[..n],
            end,
            agent.radius,
            self,
            Some((mesh, agent.mask)),
        )
    }

    pub(super) fn sweep_flat(&self, a: Vec3, b: Vec3, radius: f32) -> Result<Vec3, Error> {
        if !self.has_local {
            return Ok(b);
        }
        // No polygon lookup when the caller has disabled surface snapping.
        let point = |pos| NavPoint {
            pos,
            poly: 0,
            dist_sq: 0.,
        };
        Ok(clip(&[(point(a), point(b))], point(b), radius, self, None)?.pos)
    }
}

fn distance_sq(a: Vec3, b: Vec3) -> f64 {
    let x = f64::from(a.x) - f64::from(b.x);
    let z = f64::from(a.z) - f64::from(b.z);
    x * x + z * z
}

type Surface<'a> = Option<(&'a NavMesh, u32)>;

fn clip(
    legs: &[(NavPoint, NavPoint)],
    end: NavPoint,
    radius: f32,
    obstacles: &Obstacles<'_>,
    surface: Surface<'_>,
) -> Result<NavPoint, Error> {
    let Some(&(start, _)) = legs.first() else {
        return Ok(end);
    };
    // On level ground a clear start needs at least one radius of travel
    // to reach the bare footprint. A ramp, riser or slide needs a full test.
    if legs.len() == 1
        && distance_sq(start.pos, end.pos) < f64::from(radius) * f64::from(radius)
        && surface.is_none_or(|(mesh, _)| {
            let poly = &mesh.polys()[start.poly as usize];
            start.poly == end.poly && poly.aabb_min.y == poly.aabb_max.y
        })
    {
        return Ok(end);
    }
    let mut best = None;
    for (i, &(a, b)) in legs.iter().enumerate() {
        obstacles.visit_leg(a.pos, b.pos, radius, |post| {
            if post.blocks_path {
                return Ok(());
            }
            // The planar projection is cheap. For a potential hit verify
            // the actual height on every polygon, fan triangle and riser.
            let xz = |p: Vec3| Vec3::new(p.x, post.center.y, p.z);
            if post
                .blocked_interval_on_segment(xz(a.pos), xz(b.pos), 0.)
                .is_none()
                || post.push_out_xz(start.pos, radius).is_some()
                || post.push_out_xz(end.pos, radius).is_some()
                || entry(a, b, post, 0., surface)?.is_none()
            {
                return Ok(());
            }
            // A wall slide can enter the margin on an earlier leg. Resolve
            // the first inflated entry, not the first entity encountered.
            for (j, &(u, v)) in legs[..=i].iter().enumerate() {
                if let Some(q) = entry(u, v, post, radius, surface)? {
                    let stop = clear_prefix(u, q, post, radius, surface)?;
                    let key = (
                        j,
                        distance_sq(u.pos, stop.pos).to_bits(),
                        stop.pos.x.to_bits(),
                        stop.pos.z.to_bits(),
                    );
                    if best.is_none_or(|(prev, _)| key < prev) {
                        best = Some((key, stop));
                    }
                    break;
                }
            }
            Ok(())
        })?;
    }
    Ok(best.map_or(end, |(_, stop)| stop))
}

fn entry(
    a: NavPoint,
    b: NavPoint,
    post: &ObstacleFootprint,
    r: f32,
    surface: Surface<'_>,
) -> Result<Option<Vec3>, Error> {
    let contact = |u: Vec3, v: Vec3| {
        post.blocked_interval_on_segment(u, v, r)
            .map(|(t, _)| u.as_dvec3().lerp(v.as_dvec3(), f64::from(t)).as_vec3())
    };
    let Some((mesh, mask)) = surface else {
        return Ok(contact(a.pos, b.pos));
    };
    let mut hit = None;
    raycast_nav_checked(mesh, a, b.pos, mask, |u, v| {
        hit = contact(u, v);
        hit.is_some()
    })?;
    Ok(hit)
}

fn clear_prefix(
    start: NavPoint,
    entry: Vec3,
    post: &ObstacleFootprint,
    r: f32,
    surface: Surface<'_>,
) -> Result<NavPoint, Error> {
    // Re-walk to the clipped XZ. At a vertical portal this stays on the
    // approach deck instead of inventing a foothold partway up the riser.
    let sample = |pos| -> Result<NavPoint, Error> {
        if let Some((mesh, mask)) = surface {
            let hit = raycast_nav(mesh, start, pos, mask)?;
            Ok(NavPoint {
                pos: hit.point,
                poly: hit.poly,
                dist_sq: 0.,
            })
        } else {
            Ok(NavPoint { pos, ..start })
        }
    };
    let q = sample(entry)?;
    if post.push_out_xz(q.pos, r).is_none() {
        return Ok(q);
    }
    // The outward-rounded parameter can round back inside when converted
    // to world coordinates or reprojected onto a ramp. Bisect only then.
    let mut safe = start;
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..f32::MANTISSA_DIGITS {
        let mid = (lo + hi) * 0.5;
        let q = sample(start.pos.lerp(entry, mid))?;
        if post.push_out_xz(q.pos, r).is_none() {
            lo = mid;
            safe = q;
        } else {
            hi = mid;
        }
    }
    Ok(safe)
}
