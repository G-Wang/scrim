//! Deterministic 3D navigation spatial queries: nearest polygon lookup, polygon-walk
//! navmesh raycasting, wall-sliding surface clamping, dynamic obstacle footprint checks,
//! deterministic A* corridor search, and exact funnel string-pulling.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::quat_rotate_vec3;

use crate::mesh::{NavMesh, NavPoint, tri_area_xz, try_normalize_xz, vec3_len, vec3_len_sq};
use crate::nav_err;
use crate::types::{MAX_NAV_COORD, ObstacleShape, vec3_in_range};

/// Runtime geometric footprint of a dynamic [`NavObstacle`](crate::NavObstacle)
/// used during A* portal blocking and local steering avoidance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObstacleFootprint {
    /// World center of the obstacle.
    pub center: Vec3,
    /// Footprint kind (`Cylinder` or oriented `Box`).
    pub kind: ObstacleShape,
    /// Half-extents `(hx, hy, hz)` (`Cylinder` uses `x` = radius, `y` = half-height).
    pub half_extents: Vec3,
    /// Horizontal local `+X` axis (unit XZ vector derived from `Transform::rotation`).
    pub axis_x: Vec3,
    /// Horizontal local `+Z` axis (unit XZ vector perpendicular to `axis_x`).
    pub axis_z: Vec3,
    /// Bounding XZ radius for fast broadphase rejection.
    pub bound_radius_xz: f32,
    /// World Y span `(min_y, max_y)`.
    pub min_y: f32,
    pub max_y: f32,
    /// Whether this obstacle blocks A* portals.
    pub blocks_path: bool,
}

impl ObstacleFootprint {
    /// Builds a runtime footprint from validated obstacle pose & shape parameters.
    pub fn from_pose(
        center: Vec3,
        rotation: Quat,
        kind: ObstacleShape,
        half_extents: Vec3,
        blocks_path: bool,
    ) -> Self {
        let rx = quat_rotate_vec3(rotation, Vec3::X);
        let axis_x = try_normalize_xz(rx).unwrap_or(Vec3::X);
        // Right-handed local +Z in XZ: `axis_x × (+Y) = (-axis_x.z, 0, axis_x.x)`.
        let axis_z = Vec3::new(-axis_x.z, 0.0, axis_x.x);
        let bound_radius_xz = match kind {
            ObstacleShape::Cylinder => half_extents.x,
            ObstacleShape::Box => {
                (half_extents.x * half_extents.x + half_extents.z * half_extents.z).sqrt()
            }
        };
        Self {
            center,
            kind,
            half_extents,
            axis_x,
            axis_z,
            bound_radius_xz,
            min_y: center.y - half_extents.y,
            max_y: center.y + half_extents.y,
            blocks_path,
        }
    }

    /// Returns `true` if `y` lies within the obstacle's vertical height band (with margin).
    #[inline]
    pub fn overlaps_y(&self, y: f32, margin: f32) -> bool {
        y >= self.min_y - margin && y <= self.max_y + margin
    }

    /// Computes exact horizontal penetration of circle `(point, radius)` against this obstacle,
    /// returning `Some((outward_unit_normal_xz, penetration_depth))` if overlapping.
    pub fn push_out_xz(&self, point: Vec3, radius: f32) -> Option<(Vec3, f32)> {
        if !self.overlaps_y(point.y, 0.5) {
            return None;
        }
        let d = Vec3::new(point.x - self.center.x, 0.0, point.z - self.center.z);
        match self.kind {
            ObstacleShape::Cylinder => {
                let sum_r = self.half_extents.x + radius;
                let dist_sq = d.x * d.x + d.z * d.z;
                if dist_sq >= sum_r * sum_r {
                    return None;
                }
                let dist = dist_sq.sqrt();
                let normal = if dist > 1e-6 {
                    Vec3::new(d.x / dist, 0.0, d.z / dist)
                } else {
                    Vec3::X
                };
                Some((normal, sum_r - dist))
            }
            ObstacleShape::Box => {
                let lx = d.x * self.axis_x.x + d.z * self.axis_x.z;
                let lz = d.x * self.axis_z.x + d.z * self.axis_z.z;
                let hx = self.half_extents.x;
                let hz = self.half_extents.z;
                let cx = dmath::clamp(lx, -hx, hx);
                let cz = dmath::clamp(lz, -hz, hz);
                let dx = lx - cx;
                let dz = lz - cz;
                let dist_sq = dx * dx + dz * dz;
                if dist_sq > 1e-12 {
                    if dist_sq >= radius * radius {
                        return None;
                    }
                    let dist = dist_sq.sqrt();
                    let ln_x = dx / dist;
                    let ln_z = dz / dist;
                    let wn = self.axis_x * ln_x + self.axis_z * ln_z;
                    let wn = try_normalize_xz(wn).unwrap_or(self.axis_x);
                    Some((wn, radius - dist))
                } else {
                    // Point center is strictly inside the box footprint: push out along nearest face.
                    let pen_x = hx - lx.abs();
                    let pen_z = hz - lz.abs();
                    if pen_x <= pen_z {
                        let sign = if lx >= 0.0 { 1.0 } else { -1.0 };
                        Some((self.axis_x * sign, pen_x + radius))
                    } else {
                        let sign = if lz >= 0.0 { 1.0 } else { -1.0 };
                        Some((self.axis_z * sign, pen_z + radius))
                    }
                }
            }
        }
    }

    /// Computes the exact parameter interval `(t0, t1) ⊆ [0.0, 1.0]` along horizontal
    /// segment `p(t) = a + t * (b - a)` where a disk of `radius` centered at `p(t)`
    /// overlaps this obstacle's footprint (and vertical band).
    ///
    /// Returns `None` when the segment is completely disjoint from the inflated obstacle.
    pub fn blocked_interval_on_segment(&self, a: Vec3, b: Vec3, radius: f32) -> Option<(f32, f32)> {
        let y_lo = self.min_y - 0.5;
        let y_hi = self.max_y + 0.5;
        let dy = b.y - a.y;
        let (yt0, yt1) = if dy.abs() <= 1e-12 {
            if a.y < y_lo || a.y > y_hi {
                return None;
            }
            (0.0_f32, 1.0_f32)
        } else {
            let inv_dy = 1.0 / dy;
            let t_a = (y_lo - a.y) * inv_dy;
            let t_b = (y_hi - a.y) * inv_dy;
            let lo = dmath::max(0.0, dmath::min(t_a, t_b));
            let hi = dmath::min(1.0, dmath::max(t_a, t_b));
            if lo > hi {
                return None;
            }
            (lo, hi)
        };

        let r = dmath::max(radius, 0.0);
        let dx = b.x - a.x;
        let dz = b.z - a.z;
        let len_sq = dx * dx + dz * dz;
        if len_sq <= 1e-12 {
            let mid_y = Vec3::new(a.x, self.center.y, a.z);
            return self.push_out_xz(mid_y, r).map(|_| (yt0, yt1));
        }
        let xz_iv = match self.kind {
            ObstacleShape::Cylinder => segment_circle_interval(
                a.x,
                a.z,
                dx,
                dz,
                self.center.x,
                self.center.z,
                self.half_extents.x + r,
            ),
            ObstacleShape::Box => {
                // Transform segment into the box's horizontal local frame `(axis_x, axis_z)`.
                // The Minkowski sum `[-hx, hx]×[-hz, hz] ⊕ Disk(r)` is the exact convex union
                // of two axis-aligned rectangles and four corner disks of radius `r`, so its
                // intersection with the segment is a single contiguous interval `[min t0, max t1]`.
                let ox = a.x - self.center.x;
                let oz = a.z - self.center.z;
                let px = ox * self.axis_x.x + oz * self.axis_x.z;
                let pz = ox * self.axis_z.x + oz * self.axis_z.z;
                let vx = dx * self.axis_x.x + dz * self.axis_x.z;
                let vz = dx * self.axis_z.x + dz * self.axis_z.z;
                let hx = self.half_extents.x;
                let hz = self.half_extents.z;

                let mut union: Option<(f32, f32)> = None;
                let mut merge = |iv: Option<(f32, f32)>| {
                    if let Some((a0, a1)) = iv {
                        union = Some(match union {
                            None => (a0, a1),
                            Some((u0, u1)) => (dmath::min(u0, a0), dmath::max(u1, a1)),
                        });
                    }
                };
                merge(segment_aabb_2d_interval(px, pz, vx, vz, hx + r, hz));
                merge(segment_aabb_2d_interval(px, pz, vx, vz, hx, hz + r));
                if r > 0.0 {
                    for &(cx, cz) in &[(-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz)] {
                        merge(segment_circle_interval(px, pz, vx, vz, cx, cz, r));
                    }
                }
                union
            }
        }?;
        let t0 = dmath::max(xz_iv.0, yt0);
        let t1 = dmath::min(xz_iv.1, yt1);
        if t0 <= t1 { Some((t0, t1)) } else { None }
    }

    /// Returns `true` if segment `[left, right]` is completely occluded by this obstacle
    /// such that an agent of `agent_radius` cannot pass through cleanly.
    pub fn blocks_portal(&self, left: Vec3, right: Vec3, agent_radius: f32) -> bool {
        if !self.blocks_path {
            return false;
        }
        match self.blocked_interval_on_segment(left, right, agent_radius) {
            Some((t0, t1)) => t0 <= 1e-4 && t1 >= 1.0 - 1e-4,
            None => false,
        }
    }
}

/// Cancellation-free exact intersection of 2D segment `p + t * v` (`t in [0, 1]`)
/// with closed disk `(c, r)`.
fn segment_circle_interval(
    px: f32,
    pz: f32,
    vx: f32,
    vz: f32,
    cx: f32,
    cz: f32,
    r: f32,
) -> Option<(f32, f32)> {
    let vv = vx * vx + vz * vz;
    if vv <= 1e-12 {
        let fx = px - cx;
        let fz = pz - cz;
        return if fx * fx + fz * fz <= r * r {
            Some((0.0, 1.0))
        } else {
            None
        };
    }
    let fx = px - cx;
    let fz = pz - cz;
    let t_mid = -(fx * vx + fz * vz) / vv;
    let mx = fx + t_mid * vx;
    let mz = fz + t_mid * vz;
    let d2 = mx * mx + mz * mz;
    let r2 = r * r;
    if d2 > r2 {
        return None;
    }
    let half_dt = (dmath::max(0.0, r2 - d2) / vv).sqrt();
    let t0 = dmath::max(0.0, t_mid - half_dt);
    let t1 = dmath::min(1.0, t_mid + half_dt);
    if t0 <= t1 { Some((t0, t1)) } else { None }
}

/// Exact 2D slab intersection of segment `p + t * v` (`t in [0, 1]`) with `[-hx, hx] × [-hz, hz]`.
fn segment_aabb_2d_interval(
    px: f32,
    pz: f32,
    vx: f32,
    vz: f32,
    hx: f32,
    hz: f32,
) -> Option<(f32, f32)> {
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for &(p, v, h) in &[(px, vx, hx), (pz, vz, hz)] {
        if v.abs() <= 1e-12 {
            if p < -h || p > h {
                return None;
            }
        } else {
            let inv = 1.0 / v;
            let a = (-h - p) * inv;
            let b = (h - p) * inv;
            t0 = dmath::max(t0, dmath::min(a, b));
            t1 = dmath::min(t1, dmath::max(a, b));
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Sweeps the exact union of blocked parameter intervals across ALL path-blocking obstacles
/// along portal `[left, right]` and returns the widest uncovered passable sub-portal
/// `(sub_left, sub_right, pass_mid)`, or `None` if the combined obstacles completely seal it.
pub(crate) fn portal_clear_subsegment(
    obstacles: &[ObstacleFootprint],
    left: Vec3,
    right: Vec3,
    agent_radius: f32,
) -> Option<(Vec3, Vec3, Vec3)> {
    let mut blocked: Vec<(f32, f32)> = Vec::new();
    for obs in obstacles {
        if !obs.blocks_path {
            continue;
        }
        if let Some((t0, t1)) = obs.blocked_interval_on_segment(left, right, agent_radius) {
            blocked.push((t0, t1));
        }
    }
    if blocked.is_empty() {
        return Some((left, right, (left + right) * 0.5));
    }

    blocked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    // Find the widest uncovered gap `[g0, g1] ⊆ [0.0, 1.0]` (deterministic tie-break: smaller g0).
    let mut cursor = 0.0_f32;
    let mut best_gap: Option<(f32, f32)> = None;
    let mut consider = |g0: f32, g1: f32| {
        let w = g1 - g0;
        if w > 0.0 {
            let replace = match best_gap {
                None => true,
                Some((b0, b1)) => w > (b1 - b0),
            };
            if replace {
                best_gap = Some((g0, g1));
            }
        }
    };

    for (t0, t1) in blocked {
        if t0 > cursor {
            consider(cursor, t0);
        }
        if t1 > cursor {
            cursor = t1;
        }
        if cursor >= 1.0 {
            break;
        }
    }
    if cursor < 1.0 {
        consider(cursor, 1.0);
    }

    let (g0, g1) = best_gap?;
    let portal_len = dist_sq_xz(left, right).sqrt();
    let min_gap_t = if portal_len > 1e-4 {
        dmath::max(1e-4, 1e-3 / portal_len)
    } else {
        1e-4
    };
    if g1 - g0 < min_gap_t {
        return None;
    }

    let edge = right - left;
    let sub_left = left + edge * g0;
    let sub_right = left + edge * g1;
    let pass_mid = left + edge * (0.5 * (g0 + g1));
    Some((sub_left, sub_right, pass_mid))
}

/// Returns `true` if segment `[a, b]` intersects any active path-blocking obstacle
/// inflated by `agent_radius`.
fn segment_blocked_by_obstacles(
    obstacles: &[ObstacleFootprint],
    a: Vec3,
    b: Vec3,
    agent_radius: f32,
) -> bool {
    obstacles.iter().any(|obs| {
        obs.blocks_path
            && obs
                .blocked_interval_on_segment(a, b, agent_radius)
                .is_some()
    })
}

/// Result of [`raycast_nav`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavRaycastHit {
    /// `true` if the ray hit a navmesh boundary wall or unwalkable area before reaching `end`.
    pub hit_wall: bool,
    /// Normalized ray fraction `t in [0.0, 1.0]` (`1.0` when unobstructed).
    pub toi: f32,
    /// Exact 3D surface point where the ray stopped.
    pub point: Vec3,
    /// Outward 2D XZ unit wall normal (`Vec3::ZERO` if `hit_wall == false`).
    pub normal: Vec3,
    /// Final polygon index containing `point`.
    pub poly: u32,
}

/// Outcome status of [`find_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathStatus {
    /// Full optimal path found from `start` to `goal`.
    Complete,
    /// A* reached its expansion cap; `waypoints` leads to the closest reached frontier polygon.
    Partial,
    /// No walkable path exists (disconnected islands, masked area, empty mesh, or blocked goal).
    Unreachable,
}

/// Query configuration for [`find_path`].
#[derive(Clone, Debug)]
pub struct PathQuery<'a> {
    /// Walkable polygon area bitmask (`(poly.area_mask & area_mask) != 0`).
    pub area_mask: u32,
    /// Maximum vertical snap distance (`m`) when locating start/goal on multi-level meshes.
    pub max_vertical_snap: f32,
    /// Maximum A* polygon expansions before terminating with `Partial`.
    pub max_expansions: u32,
    /// Agent footprint radius (`m`) used for dynamic-obstacle portal clearance checks.
    pub agent_radius: f32,
    /// Dynamic obstacles active during this path query.
    pub obstacles: &'a [ObstacleFootprint],
}

impl Default for PathQuery<'static> {
    fn default() -> Self {
        Self {
            area_mask: 0xffff_ffff,
            max_vertical_snap: 2.0,
            max_expansions: 4096,
            agent_radius: 0.4,
            obstacles: &[],
        }
    }
}

/// Result returned by [`find_path`].
#[derive(Clone, Debug, PartialEq)]
pub struct NavPath {
    /// Whether a complete, partial, or unreachable result was found.
    pub status: PathStatus,
    /// String-pulled 3D world waypoints from snapped start to snapped goal/frontier.
    pub waypoints: Vec<Vec3>,
    /// Sequence of polygon indices traversed by the A* corridor.
    pub poly_corridor: Vec<u32>,
    /// Number of A* polygon nodes expanded during the query.
    pub expansions: u32,
}

/// Finds the exact nearest walkable [`NavPoint`] on `mesh` within `max_vertical_snap`
/// of `point` (matching `(poly.area_mask & area_mask) != 0`), with deterministic
/// `(dist_sq, poly_index)` tie-breaking.
pub fn nearest_point(
    mesh: &NavMesh,
    point: Vec3,
    max_vertical_snap: f32,
    area_mask: u32,
) -> Result<Option<NavPoint>, Error> {
    if !vec3_in_range(point, -MAX_NAV_COORD, MAX_NAV_COORD) {
        return Err(nav_err(format!(
            "nearest_point: point={point:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]"
        )));
    }
    if !max_vertical_snap.is_finite() || max_vertical_snap < 0.0 {
        return Err(nav_err(format!(
            "nearest_point: max_vertical_snap={max_vertical_snap} must be finite and >= 0.0"
        )));
    }
    if mesh.is_empty() || area_mask == 0 {
        return Ok(None);
    }

    let polys = mesh.polys();
    let grid = mesh.grid();
    let mut cands = Vec::with_capacity(32);

    // Try fast local spatial-grid rings first; accept immediately once we prove no polygon
    // outside the queried XZ search radius could possibly beat `best.dist_sq`.
    let mut best: Option<NavPoint> = None;
    let mut radius = dmath::max(2.0, 1.0 / grid.inv_cell);
    let (bmin, bmax) = mesh.bounds();
    let max_span = dmath::max(
        dmath::max((bmax.x - point.x).abs(), (point.x - bmin.x).abs()),
        dmath::max((bmax.z - point.z).abs(), (point.z - bmin.z).abs()),
    ) + 1.0;

    loop {
        grid.query_aabb_xz(
            polys,
            point.x - radius,
            point.z - radius,
            point.x + radius,
            point.z + radius,
            &mut cands,
        );
        for &pi in &cands {
            let poly = &polys[pi as usize];
            if (poly.area_mask & area_mask) == 0 {
                continue;
            }
            if point.y < poly.aabb_min.y - max_vertical_snap - 1e-4
                || point.y > poly.aabb_max.y + max_vertical_snap + 1e-4
            {
                continue;
            }
            let (closest, d2) = mesh.closest_point_on_poly(pi, point);
            if (closest.y - point.y).abs() > max_vertical_snap + 1e-4 {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => d2 < b.dist_sq || (d2 == b.dist_sq && pi < b.poly),
            };
            if better {
                best = Some(NavPoint {
                    pos: closest,
                    poly: pi,
                    dist_sq: d2,
                });
            }
        }

        // Exact stopping condition: any polygon outside `[point - radius, point + radius]` has
        // horizontal squared distance >= radius^2. Strict `<` ensures any exact-tie polygon
        // sitting on the ring boundary with a smaller `poly` index is also inspected.
        if let Some(b) = best
            && b.dist_sq < radius * radius
        {
            return Ok(Some(b));
        }
        if radius >= max_span {
            break;
        }
        radius = dmath::min(radius * 2.5, max_span);
    }

    Ok(best)
}

/// Walks polygon-to-polygon along the XZ segment from `start` to `end`, stopping at
/// the exact boundary wall or unwalkable area edge if blocked.
pub fn raycast_nav(
    mesh: &NavMesh,
    start: NavPoint,
    end: Vec3,
    area_mask: u32,
) -> Result<NavRaycastHit, Error> {
    let polys = mesh.polys();
    if (start.poly as usize) >= polys.len() {
        return Err(nav_err(format!(
            "raycast_nav: start.poly={} out of bounds (polys len={})",
            start.poly,
            polys.len()
        )));
    }
    if !vec3_in_range(start.pos, -MAX_NAV_COORD, MAX_NAV_COORD)
        || !vec3_in_range(end, -MAX_NAV_COORD, MAX_NAV_COORD)
    {
        return Err(nav_err(format!(
            "raycast_nav: start={:?} and end={:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
            start.pos, end
        )));
    }

    if (polys[start.poly as usize].area_mask & area_mask) == 0 {
        let (clamped, _) = mesh.closest_point_on_poly(start.poly, start.pos);
        return Ok(NavRaycastHit {
            hit_wall: true,
            toi: 0.0,
            point: clamped,
            normal: Vec3::ZERO,
            poly: start.poly,
        });
    }

    let dx = end.x - start.pos.x;
    let dz = end.z - start.pos.z;
    let disp_len = (dx * dx + dz * dz).sqrt();
    if disp_len <= 1e-6 {
        let y = mesh.poly_surface_y(start.poly, start.pos.x, start.pos.z);
        return Ok(NavRaycastHit {
            hit_wall: false,
            toi: 1.0,
            point: Vec3::new(start.pos.x, y, start.pos.z),
            normal: Vec3::ZERO,
            poly: start.poly,
        });
    }

    let verts = mesh.vertices();
    let mut cur_poly = start.poly;
    let mut prev_poly: Option<u32> = None;
    let mut t_cur = 0.0_f32;
    let max_steps = polys.len() + 2;

    for _ in 0..max_steps {
        let poly = &polys[cur_poly as usize];
        let n = poly.verts.len();

        // Cyrus–Beck exit test over every outward-facing edge (`denom > 1e-6 * disp_len`)
        // of convex `cur_poly`. Even when `num - t_cur * denom < 0` (grazing/slightly
        // outside an exiting edge), clamping `t` to `t_cur` triggers an immediate wall hit
        // instead of tunneling outside the navmesh.
        //
        // Merged polygons can have multiple collinear sub-edges along the same side (e.g. a
        // wall segment adjacent to a portal segment). Comparing `(t_clamped, seg_err, passable)`
        // ensures we always select the exact sub-segment `[va, vb]` crossed by the ray.
        let mut best_exit: Option<(f32, f32, bool, usize, Vec3)> = None;
        for ei in 0..n {
            let va = verts[poly.verts[ei] as usize];
            let vb = verts[poly.verts[(ei + 1) % n] as usize];
            // Edge vector `e = vb - va`. For CCW polygon viewed from +Y, outward normal is `e × (+Y) = (-e.z, 0, e.x)`.
            let ex = vb.x - va.x;
            let ez = vb.z - va.z;
            let e_len_sq = ex * ex + ez * ez;
            let Some(out_n) = try_normalize_xz(Vec3::new(-ez, 0.0, ex)) else {
                continue;
            };
            let denom = out_n.x * dx + out_n.z * dz;
            if denom <= 1e-6 * disp_len {
                // Parallel or entering edge.
                continue;
            }
            let num = (va.x - start.pos.x) * out_n.x + (va.z - start.pos.z) * out_n.z;
            let t = num / denom;
            let t_clamped = dmath::clamp(t, t_cur, 1.0 + 1e-5);

            // Distance (in meters) from the intersection point `p(t_clamped)` to the finite sub-edge `[va, vb]`.
            let ix = start.pos.x + dx * t_clamped;
            let iz = start.pos.z + dz * t_clamped;
            let e_len = e_len_sq.sqrt();
            let u = ((ix - va.x) * ex + (iz - va.z) * ez) / e_len_sq;
            let seg_err = if u < 0.0 {
                (-u) * e_len
            } else if u > 1.0 {
                (u - 1.0) * e_len
            } else {
                0.0
            };
            let passable = poly.neighbors[ei].is_some_and(|nb| {
                (polys[nb as usize].area_mask & area_mask) != 0 && Some(nb) != prev_poly
            });

            let is_better = match best_exit {
                None => true,
                Some((bt, berr, bpass, _, _)) => {
                    if (t_clamped - bt).abs() * disp_len > 1e-4 {
                        t_clamped < bt
                    } else if (seg_err - berr).abs() > 1e-5 {
                        seg_err < berr
                    } else {
                        passable && !bpass
                    }
                }
            };
            if is_better {
                best_exit = Some((t_clamped, seg_err, passable, ei, out_n));
            }
        }

        let Some((t_exit, _, _, exit_edge, wall_n)) = best_exit else {
            // Segment remains inside `cur_poly` all the way to `end`.
            let y = mesh.poly_surface_y(cur_poly, end.x, end.z);
            return Ok(NavRaycastHit {
                hit_wall: false,
                toi: 1.0,
                point: Vec3::new(end.x, y, end.z),
                normal: Vec3::ZERO,
                poly: cur_poly,
            });
        };

        if t_exit >= 1.0 - 1e-6 {
            let y = mesh.poly_surface_y(cur_poly, end.x, end.z);
            return Ok(NavRaycastHit {
                hit_wall: false,
                toi: 1.0,
                point: Vec3::new(end.x, y, end.z),
                normal: Vec3::ZERO,
                poly: cur_poly,
            });
        }

        if let Some(nb) = poly.neighbors[exit_edge]
            && (polys[nb as usize].area_mask & area_mask) != 0
            && Some(nb) != prev_poly
        {
            prev_poly = Some(cur_poly);
            cur_poly = nb;
            t_cur = dmath::max(t_cur, t_exit);
            continue;
        }

        let toi = dmath::clamp(t_exit, 0.0, 1.0);
        let hx = start.pos.x + dx * toi;
        let hz = start.pos.z + dz * toi;
        let hy = mesh.poly_surface_y(cur_poly, hx, hz);
        return Ok(NavRaycastHit {
            hit_wall: true,
            toi,
            point: Vec3::new(hx, hy, hz),
            normal: wall_n,
            poly: cur_poly,
        });
    }

    let toi = dmath::clamp(t_cur, 0.0, 1.0);
    let hx = start.pos.x + dx * toi;
    let hz = start.pos.z + dz * toi;
    let hy = mesh.poly_surface_y(cur_poly, hx, hz);
    Ok(NavRaycastHit {
        hit_wall: true,
        toi,
        point: Vec3::new(hx, hy, hz),
        normal: Vec3::ZERO,
        poly: cur_poly,
    })
}

/// Moves `start` along the walkable navmesh surface toward `target`, sliding cleanly
/// along boundary walls (up to 4 slide iterations) so the returned [`NavPoint`] never
/// leaves the navmesh.
pub fn move_along_surface(
    mesh: &NavMesh,
    start: NavPoint,
    target: Vec3,
    area_mask: u32,
) -> Result<NavPoint, Error> {
    let polys = mesh.polys();
    if (start.poly as usize) >= polys.len() {
        return Err(nav_err(format!(
            "move_along_surface: start.poly={} out of bounds (polys len={})",
            start.poly,
            polys.len()
        )));
    }
    if !vec3_in_range(start.pos, -MAX_NAV_COORD, MAX_NAV_COORD)
        || !vec3_in_range(target, -MAX_NAV_COORD, MAX_NAV_COORD)
    {
        return Err(nav_err(format!(
            "move_along_surface: start={:?} and target={target:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]",
            start.pos
        )));
    }
    if (polys[start.poly as usize].area_mask & area_mask) == 0 {
        let (clamped, _) = mesh.closest_point_on_poly(start.poly, start.pos);
        return Ok(NavPoint {
            pos: clamped,
            poly: start.poly,
            dist_sq: 0.0,
        });
    }

    let mut cur = start;
    let mut rem = Vec3::new(target.x - start.pos.x, 0.0, target.z - start.pos.z);

    for _ in 0..4 {
        if rem.x * rem.x + rem.z * rem.z <= 1e-10 {
            break;
        }
        let dest = Vec3::new(
            dmath::clamp(cur.pos.x + rem.x, -MAX_NAV_COORD, MAX_NAV_COORD),
            dmath::clamp(cur.pos.y, -MAX_NAV_COORD, MAX_NAV_COORD),
            dmath::clamp(cur.pos.z + rem.z, -MAX_NAV_COORD, MAX_NAV_COORD),
        );
        let hit = raycast_nav(mesh, cur, dest, area_mask)?;
        let moved = Vec3::new(hit.point.x - cur.pos.x, 0.0, hit.point.z - cur.pos.z);
        cur = NavPoint {
            pos: hit.point,
            poly: hit.poly,
            dist_sq: 0.0,
        };
        if !hit.hit_wall {
            break;
        }
        let leftover = rem - moved;
        if let Some(wn) = try_normalize_xz(hit.normal) {
            // Pull back a tiny epsilon inward from the wall edge so the slide ray starts cleanly inside.
            let nudged = cur.pos - wn * 1e-4;
            let (inward_pos, _) = mesh.closest_point_on_poly(cur.poly, nudged);
            cur.pos = inward_pos;
            let vn = leftover.x * wn.x + leftover.z * wn.z;
            rem = if vn > 0.0 {
                Vec3::new(leftover.x - wn.x * vn, 0.0, leftover.z - wn.z * vn)
            } else {
                Vec3::ZERO
            };
        } else {
            break;
        }
    }

    // Clamp strictly onto `cur.poly` so floating-point rounding never drifts outside.
    let (clamped, _) = mesh.closest_point_on_poly(cur.poly, cur.pos);
    Ok(NavPoint {
        pos: clamped,
        poly: cur.poly,
        dist_sq: 0.0,
    })
}

/// Deterministic ordered A* priority queue entry (min-heap via reversed `Ord`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenNode {
    /// Ordered IEEE-754 sortable bits of `f = g + h`.
    f_ord: u32,
    /// Ordered IEEE-754 sortable bits of `g` (tie-breaker).
    g_ord: u32,
    /// Polygon index (final canonical tie-breaker).
    poly: u32,
}

#[inline]
fn f32_total_order_key(x: f32) -> u32 {
    let bits = if x == 0.0 { 0u32 } else { x.to_bits() };
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

impl Ord for OpenNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for `BinaryHeap` (min-heap).
        other
            .f_ord
            .cmp(&self.f_ord)
            .then_with(|| other.g_ord.cmp(&self.g_ord))
            .then_with(|| other.poly.cmp(&self.poly))
    }
}

impl PartialOrd for OpenNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Attempts a deterministic 1- or 2-corner detour strictly inside `poly` when a
/// same-polygon segment `[start, goal]` is obstructed by one or more dynamic obstacles.
fn same_poly_obstacle_detour(
    mesh: &NavMesh,
    poly_idx: u32,
    start: Vec3,
    goal: Vec3,
    obstacles: &[ObstacleFootprint],
    agent_radius: f32,
) -> Option<Vec<Vec3>> {
    // If the goal itself lies inside a blocking obstacle, no collision-free path can terminate there.
    if obstacles
        .iter()
        .any(|obs| obs.blocks_path && obs.push_out_xz(goal, agent_radius).is_some())
    {
        return None;
    }

    let seg_dir = try_normalize_xz(goal - start).unwrap_or(Vec3::X);
    let seg_perp = Vec3::new(-seg_dir.z, 0.0, seg_dir.x);
    let margin = agent_radius + 0.15;

    let mut candidates: Vec<Vec3> = Vec::new();
    for obs in obstacles {
        if !obs.blocks_path {
            continue;
        }
        if obs
            .blocked_interval_on_segment(start, goal, agent_radius)
            .is_none()
        {
            continue;
        }
        let raw_pts: [Vec3; 4] = match obs.kind {
            ObstacleShape::Box => {
                let ex = obs.axis_x * (obs.half_extents.x + margin);
                let ez = obs.axis_z * (obs.half_extents.z + margin);
                [
                    obs.center - ex - ez,
                    obs.center + ex - ez,
                    obs.center + ex + ez,
                    obs.center - ex + ez,
                ]
            }
            ObstacleShape::Cylinder => {
                let r = obs.half_extents.x + margin;
                let s = seg_perp * r;
                let f = seg_dir * r;
                [
                    obs.center + s - f,
                    obs.center + s + f,
                    obs.center - s - f,
                    obs.center - s + f,
                ]
            }
        };
        for raw in raw_pts {
            let p = Vec3::new(raw.x, mesh.poly_surface_y(poly_idx, raw.x, raw.z), raw.z);
            if mesh.point_in_poly_xz(poly_idx, p.x, p.z)
                && !obstacles
                    .iter()
                    .any(|o| o.blocks_path && o.push_out_xz(p, agent_radius).is_some())
            {
                candidates.push(p);
                if candidates.len() >= 32 {
                    break;
                }
            }
        }
        if candidates.len() >= 32 {
            break;
        }
    }

    let mut best: Option<(f32, Vec<Vec3>)> = None;

    // 1-corner detours `[start, c, goal]`.
    for &c in &candidates {
        if !segment_blocked_by_obstacles(obstacles, start, c, agent_radius)
            && !segment_blocked_by_obstacles(obstacles, c, goal, agent_radius)
        {
            let cost = vec3_len(c - start) + vec3_len(goal - c);
            if best.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                best = Some((cost, vec![start, c, goal]));
            }
        }
    }

    // 2-corner detours `[start, c1, c2, goal]` (handles wide/long boxes inside a single polygon).
    for (i, &c1) in candidates.iter().enumerate() {
        if segment_blocked_by_obstacles(obstacles, start, c1, agent_radius) {
            continue;
        }
        let d1 = vec3_len(c1 - start);
        for (j, &c2) in candidates.iter().enumerate() {
            if i == j {
                continue;
            }
            if !segment_blocked_by_obstacles(obstacles, c1, c2, agent_radius)
                && !segment_blocked_by_obstacles(obstacles, c2, goal, agent_radius)
            {
                let cost = d1 + vec3_len(c2 - c1) + vec3_len(goal - c2);
                if best.as_ref().is_none_or(|(bc, _)| cost < *bc) {
                    best = Some((cost, vec![start, c1, c2, goal]));
                }
            }
        }
    }

    best.map(|(_, path)| path)
}

/// Computes a deterministic optimal path on `mesh` from `start` to `goal` using
/// A* over the polygon adjacency graph followed by exact `O(N)` deque funnel string-pulling.
pub fn find_path(
    mesh: &NavMesh,
    start: Vec3,
    goal: Vec3,
    query: &PathQuery<'_>,
) -> Result<NavPath, Error> {
    if !vec3_in_range(start, -MAX_NAV_COORD, MAX_NAV_COORD)
        || !vec3_in_range(goal, -MAX_NAV_COORD, MAX_NAV_COORD)
    {
        return Err(nav_err(format!(
            "find_path: start={start:?} and goal={goal:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]"
        )));
    }
    if !query.max_vertical_snap.is_finite() || query.max_vertical_snap < 0.0 {
        return Err(nav_err(format!(
            "find_path: max_vertical_snap={} must be finite and >= 0.0",
            query.max_vertical_snap
        )));
    }
    if !query.agent_radius.is_finite() || query.agent_radius < 0.0 {
        return Err(nav_err(format!(
            "find_path: agent_radius={} must be finite and >= 0.0",
            query.agent_radius
        )));
    }
    if query.max_expansions == 0 {
        return Err(nav_err("find_path: max_expansions must be >= 1"));
    }

    if mesh.is_empty() || query.area_mask == 0 {
        return Ok(NavPath {
            status: PathStatus::Unreachable,
            waypoints: Vec::new(),
            poly_corridor: Vec::new(),
            expansions: 0,
        });
    }

    let Some(start_pt) = nearest_point(mesh, start, query.max_vertical_snap, query.area_mask)?
    else {
        return Ok(NavPath {
            status: PathStatus::Unreachable,
            waypoints: Vec::new(),
            poly_corridor: Vec::new(),
            expansions: 0,
        });
    };
    let Some(goal_pt) = nearest_point(mesh, goal, query.max_vertical_snap, query.area_mask)? else {
        return Ok(NavPath {
            status: PathStatus::Unreachable,
            waypoints: Vec::new(),
            poly_corridor: Vec::new(),
            expansions: 0,
        });
    };

    let polys = mesh.polys();
    let verts = mesh.vertices();
    let n_polys = polys.len();
    let min_cost = mesh.min_cost_mul();

    // Same-polygon path: verify segment `[start_pt.pos, goal_pt.pos]` against dynamic
    // blocking obstacles; if blocked, attempt an interior tangent detour, or else try
    // routing out through unblocked neighbor portals back around the obstacle.
    let same_poly_bypass = if start_pt.poly == goal_pt.poly {
        if !segment_blocked_by_obstacles(
            query.obstacles,
            start_pt.pos,
            goal_pt.pos,
            query.agent_radius,
        ) {
            let mut waypoints = Vec::with_capacity(2);
            waypoints.push(start_pt.pos);
            if vec3_len_sq(goal_pt.pos - start_pt.pos) > 1e-8 {
                waypoints.push(goal_pt.pos);
            }
            return Ok(NavPath {
                status: PathStatus::Complete,
                waypoints,
                poly_corridor: vec![start_pt.poly],
                expansions: 1,
            });
        }
        if let Some(detour) = same_poly_obstacle_detour(
            mesh,
            start_pt.poly,
            start_pt.pos,
            goal_pt.pos,
            query.obstacles,
            query.agent_radius,
        ) {
            return Ok(NavPath {
                status: PathStatus::Complete,
                waypoints: detour,
                poly_corridor: vec![start_pt.poly],
                expansions: 1,
            });
        }
        true
    } else {
        false
    };

    let mut g_score = vec![f32::INFINITY; n_polys];
    let mut parent = vec![u32::MAX; n_polys];
    let mut entry_pos = vec![Vec3::ZERO; n_polys];
    let mut closed = vec![false; n_polys];

    let mut open = BinaryHeap::new();
    let mut bypass_goal_neighbors: Vec<bool> = Vec::new();

    if same_poly_bypass {
        // Seed A* with walkable neighbors reachable via an unobstructed portal from `start_pt.pos`,
        // and mark neighbors whose portal reaches `goal_pt.pos` unobstructed as valid exit targets.
        bypass_goal_neighbors.resize(n_polys, false);
        closed[start_pt.poly as usize] = true;
        entry_pos[start_pt.poly as usize] = start_pt.pos;
        g_score[start_pt.poly as usize] = 0.0;

        let sp = &polys[start_pt.poly as usize];
        let edge_count = sp.verts.len();
        for ei in 0..edge_count {
            let Some(nb) = sp.neighbors[ei] else {
                continue;
            };
            let nb_idx = nb as usize;
            let nb_poly = &polys[nb_idx];
            if (nb_poly.area_mask & query.area_mask) == 0 {
                continue;
            }
            let v_right = verts[sp.verts[ei] as usize];
            let v_left = verts[sp.verts[(ei + 1) % edge_count] as usize];
            let Some((_, _, pass_mid)) =
                portal_clear_subsegment(query.obstacles, v_left, v_right, query.agent_radius)
            else {
                continue;
            };
            if !segment_blocked_by_obstacles(
                query.obstacles,
                pass_mid,
                goal_pt.pos,
                query.agent_radius,
            ) {
                bypass_goal_neighbors[nb_idx] = true;
            }
            if !segment_blocked_by_obstacles(
                query.obstacles,
                start_pt.pos,
                pass_mid,
                query.agent_radius,
            ) {
                let edge_cost =
                    vec3_len(pass_mid - start_pt.pos) * (0.5 * (sp.cost_mul + nb_poly.cost_mul));
                if edge_cost < g_score[nb_idx] {
                    g_score[nb_idx] = edge_cost;
                    parent[nb_idx] = start_pt.poly;
                    entry_pos[nb_idx] = pass_mid;
                    let h = vec3_len(goal_pt.pos - pass_mid) * min_cost;
                    open.push(OpenNode {
                        f_ord: f32_total_order_key(edge_cost + h),
                        g_ord: f32_total_order_key(edge_cost),
                        poly: nb,
                    });
                }
            }
        }
    } else {
        g_score[start_pt.poly as usize] = 0.0;
        entry_pos[start_pt.poly as usize] = start_pt.pos;
        let h0 = vec3_len(goal_pt.pos - start_pt.pos) * min_cost;
        open.push(OpenNode {
            f_ord: f32_total_order_key(h0),
            g_ord: f32_total_order_key(0.0),
            poly: start_pt.poly,
        });
    }

    let mut expansions = 0u32;
    let mut reached_goal = false;
    let mut reached_bypass_poly: Option<u32> = None;
    let mut best_frontier = start_pt.poly;
    // Always track unscaled Euclidean distance matching `cur_h` (independent of `min_cost`).
    let mut best_frontier_h = vec3_len(goal_pt.pos - start_pt.pos);

    while let Some(node) = open.pop() {
        let cur = node.poly as usize;
        if closed[cur] {
            continue;
        }
        closed[cur] = true;
        expansions += 1;

        if same_poly_bypass {
            if bypass_goal_neighbors[cur] {
                reached_goal = true;
                reached_bypass_poly = Some(node.poly);
                break;
            }
        } else if node.poly == goal_pt.poly {
            reached_goal = true;
            break;
        }

        let cur_h = vec3_len(goal_pt.pos - entry_pos[cur]);
        if cur_h < best_frontier_h || (cur_h == best_frontier_h && node.poly < best_frontier) {
            best_frontier_h = cur_h;
            best_frontier = node.poly;
        }

        if expansions >= query.max_expansions {
            break;
        }

        let cur_poly = &polys[cur];
        let cur_g = g_score[cur];
        let cur_pos = entry_pos[cur];
        let edge_count = cur_poly.verts.len();

        for ei in 0..edge_count {
            let Some(nb) = cur_poly.neighbors[ei] else {
                continue;
            };
            let nb_idx = nb as usize;
            if closed[nb_idx] {
                continue;
            }
            let nb_poly = &polys[nb_idx];
            if (nb_poly.area_mask & query.area_mask) == 0 {
                continue;
            }

            let v_right = verts[cur_poly.verts[ei] as usize];
            let v_left = verts[cur_poly.verts[(ei + 1) % edge_count] as usize];

            // Exact interval-union obstacle clearance across ALL blocking obstacles.
            let Some((_, _, pass_mid)) =
                portal_clear_subsegment(query.obstacles, v_left, v_right, query.agent_radius)
            else {
                continue;
            };

            let step_dist = vec3_len(pass_mid - cur_pos);
            let edge_cost = step_dist * (0.5 * (cur_poly.cost_mul + nb_poly.cost_mul));
            let tentative_g = cur_g + edge_cost;

            if tentative_g < g_score[nb_idx] {
                g_score[nb_idx] = tentative_g;
                parent[nb_idx] = node.poly;
                entry_pos[nb_idx] = pass_mid;
                let h = vec3_len(goal_pt.pos - pass_mid) * min_cost;
                let f = tentative_g + h;
                open.push(OpenNode {
                    f_ord: f32_total_order_key(f),
                    g_ord: f32_total_order_key(tentative_g),
                    poly: nb,
                });
            }
        }
    }

    let (status, end_poly, end_pos) = if reached_goal {
        if let Some(bp) = reached_bypass_poly {
            (PathStatus::Complete, bp, goal_pt.pos)
        } else {
            (PathStatus::Complete, goal_pt.poly, goal_pt.pos)
        }
    } else if expansions >= query.max_expansions {
        let pos = if best_frontier == start_pt.poly {
            start_pt.pos
        } else {
            polys[best_frontier as usize].center
        };
        (PathStatus::Partial, best_frontier, pos)
    } else {
        return Ok(NavPath {
            status: PathStatus::Unreachable,
            waypoints: Vec::new(),
            poly_corridor: Vec::new(),
            expansions,
        });
    };

    // Reconstruct polygon corridor from `start_pt.poly` to `end_poly`.
    let mut corridor = Vec::new();
    let mut trace = end_poly;
    while trace != u32::MAX {
        corridor.push(trace);
        if trace == start_pt.poly {
            break;
        }
        trace = parent[trace as usize];
    }
    corridor.reverse();
    if reached_bypass_poly.is_some() {
        corridor.push(goal_pt.poly);
    }

    let waypoints = funnel_string_pull(
        mesh,
        &corridor,
        start_pt.pos,
        end_pos,
        query.obstacles,
        query.agent_radius,
    );
    Ok(NavPath {
        status,
        waypoints,
        poly_corridor: corridor,
        expansions,
    })
}

/// Exact deterministic `O(N)` Lee–Preparata double-ended funnel string-pulling algorithm
/// over a connected polygon corridor.
///
/// Uses our verified CCW `+Y` winding convention where `tri_area_xz(p, q, r) > 0` means
/// `p -> q -> r` turns strictly LEFT (CCW from `+Y`) and `tri_area_xz(p, q, r) < 0` turns
/// strictly RIGHT (CW from `+Y`).
///
/// Invariant:
/// - `left_chain` (`apex -> L_0 -> L_1 -> ...`) bends strictly LEFT (`tri_area_xz > 1e-6`).
/// - `right_chain` (`apex -> R_0 -> R_1 -> ...`) bends strictly RIGHT (`tri_area_xz < -1e-6`).
///
/// Each portal endpoint is pushed at most once and popped at most once, guaranteeing linear
/// `O(corridor.len())` time with zero truncation and zero wall shortcuts.
fn funnel_string_pull(
    mesh: &NavMesh,
    corridor: &[u32],
    start: Vec3,
    end: Vec3,
    obstacles: &[ObstacleFootprint],
    agent_radius: f32,
) -> Vec<Vec3> {
    if corridor.len() <= 1 {
        let mut out = vec![start];
        if vec3_len_sq(end - start) > 1e-8 {
            out.push(end);
        }
        return out;
    }

    const AREA_EPS: f32 = 1e-6;

    // Build portal sequence `[(L_1, R_1), ..., (L_{k-1}, R_{k-1}), (end, end)]`, trimming
    // any portal partially occluded by dynamic blocking obstacles to its widest clear gap.
    let mut portals: Vec<(Vec3, Vec3)> = Vec::with_capacity(corridor.len());
    for w in corridor.windows(2) {
        if let Some((left, right)) = mesh.portal_vertices(w[0], w[1]) {
            if let Some((sub_l, sub_r, _)) =
                portal_clear_subsegment(obstacles, left, right, agent_radius)
            {
                portals.push((sub_l, sub_r));
            } else {
                portals.push((left, right));
            }
        } else {
            let mid =
                (mesh.polys()[w[0] as usize].center + mesh.polys()[w[1] as usize].center) * 0.5;
            portals.push((mid, mid));
        }
    }
    portals.push((end, end));

    let mut out: Vec<Vec3> = Vec::with_capacity(8);
    out.push(start);

    let mut apex = start;
    let mut left_chain: VecDeque<Vec3> = VecDeque::with_capacity(16);
    let mut right_chain: VecDeque<Vec3> = VecDeque::with_capacity(16);

    for (new_left, new_right) in portals {
        // 1. Advance left funnel chain with `new_left`.
        let left_tip = left_chain.back().copied().unwrap_or(apex);
        if !same_xz(left_tip, new_left) {
            while let Some(&cur) = left_chain.back() {
                let prev = if left_chain.len() >= 2 {
                    left_chain[left_chain.len() - 2]
                } else {
                    apex
                };
                if tri_area_xz(prev, cur, new_left) <= AREA_EPS {
                    left_chain.pop_back();
                } else {
                    break;
                }
            }
            if left_chain.is_empty() {
                while let Some(&r_front) = right_chain.front() {
                    if tri_area_xz(apex, r_front, new_left) <= AREA_EPS {
                        push_unique_waypoint(&mut out, r_front);
                        apex = r_front;
                        right_chain.pop_front();
                    } else {
                        break;
                    }
                }
            }
            if !same_xz(apex, new_left) {
                left_chain.push_back(new_left);
            }
        }

        // 2. Advance right funnel chain with `new_right`.
        let right_tip = right_chain.back().copied().unwrap_or(apex);
        if !same_xz(right_tip, new_right) {
            while let Some(&cur) = right_chain.back() {
                let prev = if right_chain.len() >= 2 {
                    right_chain[right_chain.len() - 2]
                } else {
                    apex
                };
                if tri_area_xz(prev, cur, new_right) >= -AREA_EPS {
                    right_chain.pop_back();
                } else {
                    break;
                }
            }
            if right_chain.is_empty() {
                while let Some(&l_front) = left_chain.front() {
                    if tri_area_xz(apex, l_front, new_right) >= -AREA_EPS {
                        push_unique_waypoint(&mut out, l_front);
                        apex = l_front;
                        left_chain.pop_front();
                    } else {
                        break;
                    }
                }
            }
            if !same_xz(apex, new_right) {
                right_chain.push_back(new_right);
            }
        }
    }

    push_unique_waypoint(&mut out, end);
    out
}

#[inline]
fn same_xz(a: Vec3, b: Vec3) -> bool {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    dx * dx + dz * dz <= 1e-10
}

#[inline]
fn push_unique_waypoint(out: &mut Vec<Vec3>, wp: Vec3) {
    if let Some(&last) = out.last()
        && vec3_len_sq(wp - last) <= 1e-8
    {
        return;
    }
    out.push(wp);
}

/// Computes horizontal distance squared in XZ (`y` ignored).
#[inline]
pub fn dist_sq_xz(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    dx * dx + dz * dz
}

/// Scalar clamp of horizontal XZ vector length (preserving `NaN`/`Inf` and subnormals cleanly).
#[inline]
pub fn clamp_xz_length(v: Vec3, max_len: f32) -> Vec3 {
    let h = Vec3::new(v.x, 0.0, v.z);
    if !h.is_finite() {
        return h;
    }
    if max_len.is_nan() {
        return Vec3::splat(f32::NAN);
    }
    if max_len <= 0.0 {
        return Vec3::ZERO;
    }
    if !max_len.is_finite() {
        return h;
    }
    let m = dmath::max(h.x.abs(), h.z.abs());
    if m == 0.0 {
        return Vec3::ZERO;
    }
    let sx = h.x / m;
    let sz = h.z / m;
    let slen = (sx * sx + sz * sz).sqrt();
    if !slen.is_finite() || slen <= 0.0 {
        return h;
    }
    if slen > max_len / m {
        let f = max_len / slen;
        Vec3::new(sx * f, 0.0, sz * f)
    } else {
        h
    }
}
