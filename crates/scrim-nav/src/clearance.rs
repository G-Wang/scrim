//! Bounded deterministic obstacle-clearance destination query ([`nearest_clear_point`]).
//!
//! Given a desired world point, horizontal displacement bound, and [`PathQuery`], finds the
//! closest unobstructed walkable [`NavPoint`] on the connected navmesh component containing
//! the snapped anchor, preserving already-clear points with no extra heap allocation in
//! `nearest_clear_point` itself.

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::Vec3;

use crate::mesh::{NavMesh, NavPoint, NavPoly};
use crate::nav_err;
use crate::query::{ObstacleFootprint, PathQuery, f32_total_order_key, nearest_point};
use crate::types::{MAX_NAV_COORD, ObstacleShape, vec3_in_range};

/// Maximum pairwise obstacle boundary intersections evaluated in a single query.
const MAX_PAIRWISE_CHECKS: usize = 4096;

/// Maximum polygon-edge × obstacle intersection pairs evaluated in a single query.
const MAX_EDGE_OBS_CHECKS: usize = 4096;

/// Maximum sloped-polygon vertical-band contour slices evaluated in a single query.
const MAX_CONTOUR_SLICES: usize = 4096;

/// Maximum sloped-polygon vertical-band contour × obstacle intersections evaluated in a single query.
const MAX_CONTOUR_CHECKS: usize = 4096;

/// Maximum local active obstacles considered for pairwise, polygon-edge, and contour intersections
/// (ranked closest to `base` in 3D canonical order, and filtered per polygon vertical band in
/// Type 3); all active obstacles are still enforced by the strict post-snap validator.
const MAX_PAIRWISE_OBS: usize = 96;

#[inline]
fn canon_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canon_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        canon_zero_f32(v.x),
        canon_zero_f32(v.y),
        canon_zero_f32(v.z),
    )
}

#[inline]
fn f64_total_order_key(x: f64) -> u64 {
    let bits = if x == 0.0 { 0u64 } else { x.to_bits() };
    if (bits & 0x8000_0000_0000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

#[inline]
fn dist_sq_xz_f64(a: Vec3, b: Vec3) -> f64 {
    let dx = (a.x as f64) - (b.x as f64);
    let dz = (a.z as f64) - (b.z as f64);
    dx * dx + dz * dz
}

#[inline]
fn dist_sq_3d_f32(a: Vec3, b: Vec3) -> f32 {
    let dx = (a.x as f64) - (b.x as f64);
    let dy = (a.y as f64) - (b.y as f64);
    let dz = (a.z as f64) - (b.z as f64);
    canon_zero_f32((dx * dx + dy * dy + dz * dz) as f32)
}

#[inline]
fn ulp_f32(v: f32) -> f64 {
    let a = v.abs();
    let step = (a.next_up() as f64) - (a as f64);
    dmath::max_f64(step, f32::MIN_POSITIVE as f64)
}

#[inline]
fn step_f32_toward(v: f32, dir: f64) -> f32 {
    if dir > 0.0 {
        canon_zero_f32(v.next_up())
    } else if dir < 0.0 {
        canon_zero_f32(v.next_down())
    } else {
        canon_zero_f32(v)
    }
}

/// Exact smallest finite `f32` strictly greater than `y_hi` (returned as `f64`), matching
/// [`ObstacleFootprint::push_out_xz`]'s closed-inclusive upper vertical band `py <= max_y + 0.5`.
#[inline]
fn first_clear_f32_above(y_hi: f64) -> f64 {
    let mut y = y_hi as f32;
    if !y.is_finite() {
        return y_hi;
    }
    while (y as f64) <= y_hi && y.is_finite() {
        y = y.next_up();
    }
    if y.is_finite() { y as f64 } else { y_hi }
}

/// Exact largest finite `f32` strictly less than `y_lo` (returned as `f64`), matching
/// [`ObstacleFootprint::push_out_xz`]'s closed-inclusive lower vertical band `py >= min_y - 0.5`.
#[inline]
fn first_clear_f32_below(y_lo: f64) -> f64 {
    let mut y = y_lo as f32;
    if !y.is_finite() {
        return y_lo;
    }
    while (y as f64) >= y_lo && y.is_finite() {
        y = y.next_down();
    }
    if y.is_finite() { y as f64 } else { y_lo }
}

#[inline]
fn poly_aabb_dist_sq_xz(poly: &NavPoly, px: f64, pz: f64) -> f64 {
    let cx = dmath::clamp_f64(px, poly.aabb_min.x as f64, poly.aabb_max.x as f64);
    let cz = dmath::clamp_f64(pz, poly.aabb_min.z as f64, poly.aabb_max.z as f64);
    let dx = px - cx;
    let dz = pz - cz;
    dx * dx + dz * dz
}

#[inline]
fn xz_bounds_overlap(a: Option<[f64; 4]>, b: Option<[f64; 4]>) -> bool {
    match (a, b) {
        (Some(ab), Some(bb)) => {
            ab[1] >= bb[0] && bb[1] >= ab[0] && ab[3] >= bb[2] && bb[3] >= ab[2]
        }
        _ => true,
    }
}

#[inline]
fn xz_bounds_dist_sq_to_point(bounds: Option<[f64; 4]>, px: f64, pz: f64) -> f64 {
    match bounds {
        Some([min_x, max_x, min_z, max_z]) => {
            let cx = dmath::clamp_f64(px, min_x, max_x);
            let cz = dmath::clamp_f64(pz, min_z, max_z);
            let dx = px - cx;
            let dz = pz - cz;
            dx * dx + dz * dz
        }
        None => 0.0,
    }
}

/// Canonical total-order key for [`ObstacleFootprint`] guaranteeing bit-exact permutation and
/// duplicate invariance of [`nearest_clear_point`] with respect to `query.obstacles`.
#[inline]
fn obstacle_canonical_key(o: &ObstacleFootprint) -> [u32; 15] {
    let kind_tag = match o.kind {
        ObstacleShape::Cylinder => 0u32,
        ObstacleShape::Box => 1u32,
    };
    [
        kind_tag,
        f32_total_order_key(o.center.x),
        f32_total_order_key(o.center.y),
        f32_total_order_key(o.center.z),
        f32_total_order_key(o.half_extents.x),
        f32_total_order_key(o.half_extents.y),
        f32_total_order_key(o.half_extents.z),
        f32_total_order_key(o.axis_x.x),
        f32_total_order_key(o.axis_x.y),
        f32_total_order_key(o.axis_x.z),
        f32_total_order_key(o.axis_z.x),
        f32_total_order_key(o.axis_z.y),
        f32_total_order_key(o.axis_z.z),
        f32_total_order_key(o.min_y),
        f32_total_order_key(o.max_y),
    ]
}

#[derive(Clone, Copy)]
struct ActiveClearanceObs {
    obs: ObstacleFootprint,
    key: [u32; 15],
    y_lo: f64,
    y_hi: f64,
    xz_bounds: Option<[f64; 4]>,
    dist_sq_to_base: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BfsPolyNode {
    dist_ord: u64,
    poly: u32,
}

impl Ord for BfsPolyNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for min-heap.
        other
            .dist_ord
            .cmp(&self.dist_ord)
            .then_with(|| other.poly.cmp(&self.poly))
    }
}

impl PartialOrd for BfsPolyNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Elementary 2D boundary primitives of an inflated [`ObstacleFootprint`].
#[derive(Clone, Copy)]
struct BoundarySeg {
    a: [f64; 2],
    b: [f64; 2],
    out_n: [f64; 2],
}

#[derive(Clone, Copy)]
struct BoundaryCircle {
    c: [f64; 2],
    r: f64,
}

struct ObsBoundary {
    segs: [BoundarySeg; 4],
    n_segs: usize,
    circles: [BoundaryCircle; 4],
    n_circles: usize,
    extra_pts: [([f64; 2], [f64; 2]); 8],
    n_extra: usize,
}

impl ObsBoundary {
    fn empty() -> Self {
        Self {
            segs: [BoundarySeg {
                a: [0.0, 0.0],
                b: [0.0, 0.0],
                out_n: [0.0, 0.0],
            }; 4],
            n_segs: 0,
            circles: [BoundaryCircle {
                c: [0.0, 0.0],
                r: 0.0,
            }; 4],
            n_circles: 0,
            extra_pts: [([0.0, 0.0], [0.0, 0.0]); 8],
            n_extra: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.n_segs == 0 && self.n_circles == 0 && self.n_extra == 0
    }

    fn from_obstacle(obs: &ObstacleFootprint, agent_radius: f32, base_xz: [f64; 2]) -> Self {
        let mut out = Self::empty();
        let r = dmath::max_f64(agent_radius as f64, 0.0);
        let cx = obs.center.x as f64;
        let cz = obs.center.z as f64;

        match obs.kind {
            ObstacleShape::Cylinder => {
                let hr = obs.half_extents.x as f64;
                let rad = hr + r;
                if hr >= 0.0 && rad > 0.0 && rad.is_finite() {
                    out.circles[0] = BoundaryCircle {
                        c: [cx, cz],
                        r: rad,
                    };
                    out.n_circles = 1;
                }
            }
            ObstacleShape::Box => {
                let hx = obs.half_extents.x as f64;
                let hz = obs.half_extents.z as f64;
                if hx < 0.0 || hz < 0.0 || (r == 0.0 && (hx == 0.0 || hz == 0.0)) {
                    return out;
                }
                let ux = obs.axis_x.x as f64;
                let uz = obs.axis_x.z as f64;
                let wx = obs.axis_z.x as f64;
                let wz = obs.axis_z.z as f64;
                let det = ux * wz - uz * wx;
                let det_mag = (ux * wz).abs() + (uz * wx).abs();
                if !det.is_finite() || det.abs() <= 1e-6 || det.abs() <= 1e-12 * det_mag {
                    return out;
                }
                let inv_det = 1.0 / det;
                let to_world = |lx: f64, lz: f64| -> [f64; 2] {
                    [
                        cx + (wz * lx - uz * lz) * inv_det,
                        cz + (-wx * lx + ux * lz) * inv_det,
                    ]
                };
                let norm_pair = |nx: f64, nz: f64| -> [f64; 2] {
                    let len = (nx * nx + nz * nz).sqrt();
                    if len > 1e-12 && len.is_finite() {
                        [nx / len, nz / len]
                    } else {
                        [0.0, 0.0]
                    }
                };
                // Outward world normals of `lx = ±(hx+r)` and `lz = ±(hz+r)` are `±axis_x` and
                // `±axis_z` (gradient of `(p - c)·axis_x` is `axis_x` even for sheared bases!).
                let nx_pos = norm_pair(ux, uz);
                let nx_neg = [-nx_pos[0], -nx_pos[1]];
                let nz_pos = norm_pair(wx, wz);
                let nz_neg = [-nz_pos[0], -nz_pos[1]];

                let hxr = hx + r;
                let hzr = hz + r;

                // Emit non-degenerate flat sides of the rounded box (skipping zero-length sides
                // when `hx == 0` or `hz == 0` so thin/point boxes do not waste intersection slots).
                if hz > 0.0 {
                    out.segs[out.n_segs] = BoundarySeg {
                        a: to_world(hxr, -hz),
                        b: to_world(hxr, hz),
                        out_n: nx_pos,
                    };
                    out.n_segs += 1;
                    out.segs[out.n_segs] = BoundarySeg {
                        a: to_world(-hxr, -hz),
                        b: to_world(-hxr, hz),
                        out_n: nx_neg,
                    };
                    out.n_segs += 1;
                }
                if hx > 0.0 {
                    out.segs[out.n_segs] = BoundarySeg {
                        a: to_world(-hx, hzr),
                        b: to_world(hx, hzr),
                        out_n: nz_pos,
                    };
                    out.n_segs += 1;
                    out.segs[out.n_segs] = BoundarySeg {
                        a: to_world(-hx, -hzr),
                        b: to_world(hx, -hzr),
                        out_n: nz_neg,
                    };
                    out.n_segs += 1;
                }

                if r > 0.0 {
                    let u_len2 = ux * ux + uz * uz;
                    let w_len2 = wx * wx + wz * wz;
                    let uw_dot = ux * wx + uz * wz;
                    let orthonormal = (u_len2 - 1.0).abs() <= 2e-6
                        && (w_len2 - 1.0).abs() <= 2e-6
                        && uw_dot.abs() <= 2e-6;
                    let mut corners = [(0.0_f64, 0.0_f64); 4];
                    let n_corners = match (hx > 0.0, hz > 0.0) {
                        (true, true) => {
                            corners = [(-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz)];
                            4
                        }
                        (true, false) => {
                            corners[0] = (-hx, 0.0);
                            corners[1] = (hx, 0.0);
                            2
                        }
                        (false, true) => {
                            corners[0] = (0.0, -hz);
                            corners[1] = (0.0, hz);
                            2
                        }
                        (false, false) => {
                            corners[0] = (0.0, 0.0);
                            1
                        }
                    };
                    if orthonormal {
                        for (idx, &(kx, kz)) in corners[..n_corners].iter().enumerate() {
                            out.circles[idx] = BoundaryCircle {
                                c: to_world(kx, kz),
                                r,
                            };
                        }
                        out.n_circles = n_corners;
                    } else {
                        // Non-orthonormal basis: local corner boundary is `dx^2 + dz^2 = r^2`
                        // in `(lx, lz)` space (an ellipse in world XZ). Project `base_xz` in
                        // local coordinates onto each distinct corner circle + emit outer corners.
                        let ox = base_xz[0] - cx;
                        let oz = base_xz[1] - cz;
                        let blx = ox * ux + oz * uz;
                        let blz = ox * wx + oz * wz;
                        for &(kx, kz) in &corners[..n_corners] {
                            let dlx = blx - kx;
                            let dlz = blz - kz;
                            let sx = if kx > 0.0 || (kx == 0.0 && dlx >= 0.0) {
                                1.0
                            } else {
                                -1.0
                            };
                            let sz = if kz > 0.0 || (kz == 0.0 && dlz >= 0.0) {
                                1.0
                            } else {
                                -1.0
                            };
                            let corner_hint = norm_pair(
                                sx * nx_pos[0] + sz * nz_pos[0],
                                sx * nx_pos[1] + sz * nz_pos[1],
                            );
                            let d = (dlx * dlx + dlz * dlz).sqrt();
                            let (plx, plz, pt_hint) = if d > 1e-12 && d.is_finite() {
                                let dx = dlx * (r / d);
                                let dz = dlz * (r / d);
                                let g_hint = norm_pair(dx * ux + dz * wx, dx * uz + dz * wz);
                                (kx + dx, kz + dz, g_hint)
                            } else {
                                let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
                                (kx + sx * r * inv_s2, kz + sz * r * inv_s2, corner_hint)
                            };
                            let pt = to_world(plx, plz);
                            if out.n_extra < out.extra_pts.len() {
                                out.extra_pts[out.n_extra] = (pt, pt_hint);
                                out.n_extra += 1;
                            }
                            let corner_pt = to_world(sx * hxr, sz * hzr);
                            if out.n_extra < out.extra_pts.len() {
                                out.extra_pts[out.n_extra] = (corner_pt, corner_hint);
                                out.n_extra += 1;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// 2D candidate point paired with a unit outward escape hint vector.
type HintPt = ([f64; 2], [f64; 2]);

#[inline]
fn normalize_2d(v: [f64; 2]) -> [f64; 2] {
    let len = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if len > 1e-12 && len.is_finite() {
        [v[0] / len, v[1] / len]
    } else {
        [0.0, 0.0]
    }
}

#[inline]
fn closest_point_on_segment_2d(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> [f64; 2] {
    let vx = b[0] - a[0];
    let vz = b[1] - a[1];
    let vv = vx * vx + vz * vz;
    if !vv.is_finite() || vv <= 1e-24 {
        return a;
    }
    let t = dmath::clamp_f64(((p[0] - a[0]) * vx + (p[1] - a[1]) * vz) / vv, 0.0, 1.0);
    [a[0] + t * vx, a[1] + t * vz]
}

/// Exact zero-trig `f64` intersections of two circles `(c1, r1)` and `(c2, r2)`, returning up to
/// 2 `(point, outward_bisector_hint)` pairs.
fn circle_circle_intersections(
    c1: [f64; 2],
    r1: f64,
    c2: [f64; 2],
    r2: f64,
) -> ([HintPt; 2], usize) {
    let mut out = [([0.0, 0.0], [0.0, 0.0]); 2];
    if !(r1 > 0.0 && r2 > 0.0 && r1.is_finite() && r2.is_finite()) {
        return (out, 0);
    }
    let dx = c2[0] - c1[0];
    let dz = c2[1] - c1[1];
    let d2 = dx * dx + dz * dz;
    let d = d2.sqrt();
    if !d.is_finite() || d <= 1e-12 {
        return (out, 0);
    }
    let sum = r1 + r2;
    let diff = (r1 - r2).abs();
    let tol = 1e-9 * dmath::max_f64(1.0, sum);
    if d > sum + tol || d < diff - tol {
        return (out, 0);
    }
    let a = (d2 + (r1 - r2) * sum) / (2.0 * d);
    let h2 = (r1 - a) * (r1 + a);
    let ux = dx / d;
    let uz = dz / d;
    let px = -uz;
    let pz = ux;
    let mx = c1[0] + a * ux;
    let mz = c1[1] + a * uz;
    if !mx.is_finite() || !mz.is_finite() {
        return (out, 0);
    }
    if h2 <= 0.0 {
        // Tangent contact: probe both perpendicular escape hints.
        out[0] = ([mx, mz], [px, pz]);
        out[1] = ([mx, mz], [-px, -pz]);
        return (out, 2);
    }
    let h = h2.sqrt();
    for (idx, sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
        let ix = mx + sign * h * px;
        let iz = mz + sign * h * pz;
        let n1 = [(ix - c1[0]) / r1, (iz - c1[1]) / r1];
        let n2 = [(ix - c2[0]) / r2, (iz - c2[1]) / r2];
        let mut hint = normalize_2d([n1[0] + n2[0], n1[1] + n2[1]]);
        if hint == [0.0, 0.0] {
            hint = [sign * px, sign * pz];
        }
        out[idx] = ([ix, iz], hint);
    }
    (out, 2)
}

/// Exact zero-trig `f64` intersections of segment `[a, b]` with circle `(c, r)`.
///
/// When `seg_out_n` is `Some(n)` (an obstacle side with outward normal `n`), the escape hint is
/// the bisector of `n` and the circle's outward normal. When `seg_out_n` is `None` (a navmesh
/// polygon edge), the hint points along `[a, b]` away from the circle center so quantization
/// nudges stay on the polygon edge.
fn segment_circle_intersections(
    a: [f64; 2],
    b: [f64; 2],
    seg_out_n: Option<[f64; 2]>,
    c: [f64; 2],
    r: f64,
) -> ([HintPt; 2], usize) {
    let mut out = [([0.0, 0.0], [0.0, 0.0]); 2];
    if !(r > 0.0 && r.is_finite()) {
        return (out, 0);
    }
    let vx = b[0] - a[0];
    let vz = b[1] - a[1];
    let vv = vx * vx + vz * vz;
    if !vv.is_finite() || vv <= 1e-24 {
        return (out, 0);
    }
    let v_len = vv.sqrt();
    let fx = a[0] - c[0];
    let fz = a[1] - c[1];
    let t_mid = -(fx * vx + fz * vz) / vv;
    let qx = fx + t_mid * vx;
    let qz = fz + t_mid * vz;
    let q_len = (qx * qx + qz * qz).sqrt();
    let tol = 1e-9 * dmath::max_f64(1.0, r);
    if !q_len.is_finite() || q_len > r + tol {
        return (out, 0);
    }
    let half_sq = (r - q_len) * (r + q_len);
    let dt = if half_sq <= 0.0 {
        0.0
    } else {
        (half_sq / vv).sqrt()
    };
    let tx = vx / v_len;
    let tz = vz / v_len;
    if dt == 0.0 {
        if !t_mid.is_finite() || t_mid < -1e-9 || t_mid > 1.0 + 1e-9 {
            return (out, 0);
        }
        let t = dmath::clamp_f64(t_mid, 0.0, 1.0);
        let ix = a[0] + t * vx;
        let iz = a[1] + t * vz;
        let nc = normalize_2d([ix - c[0], iz - c[1]]);
        match seg_out_n {
            Some(ns) => {
                let ns_dot_nc = ns[0] * nc[0] + ns[1] * nc[1];
                if ns_dot_nc <= -1.0 + 1e-12 {
                    // External tangency (`ns ≈ -nc`): escape tangentially in either direction
                    // along the segment rather than pushing into the circle interior.
                    out[0] = ([ix, iz], [tx, tz]);
                    out[1] = ([ix, iz], [-tx, -tz]);
                    return (out, 2);
                }
                let b_hint = normalize_2d([ns[0] + nc[0], ns[1] + nc[1]]);
                out[0] = ([ix, iz], b_hint);
                return (out, 1);
            }
            None => {
                let dot = nc[0] * tx + nc[1] * tz;
                if dot.abs() <= 1e-6 {
                    out[0] = ([ix, iz], [tx, tz]);
                    out[1] = ([ix, iz], [-tx, -tz]);
                    return (out, 2);
                }
                let dir = if dot > 0.0 { [tx, tz] } else { [-tx, -tz] };
                out[0] = ([ix, iz], dir);
                return (out, 1);
            }
        }
    }
    let mut count = 0usize;
    for t_raw in [t_mid - dt, t_mid + dt] {
        if !t_raw.is_finite() || t_raw < -1e-9 || t_raw > 1.0 + 1e-9 {
            continue;
        }
        let t = dmath::clamp_f64(t_raw, 0.0, 1.0);
        let ix = a[0] + t * vx;
        let iz = a[1] + t * vz;
        let nc = normalize_2d([ix - c[0], iz - c[1]]);
        let hint = match seg_out_n {
            Some(ns) => {
                let ns_dot_nc = ns[0] * nc[0] + ns[1] * nc[1];
                if ns_dot_nc <= -1.0 + 1e-12 {
                    if t_raw < t_mid { [-tx, -tz] } else { [tx, tz] }
                } else {
                    normalize_2d([ns[0] + nc[0], ns[1] + nc[1]])
                }
            }
            None => {
                let dot = nc[0] * tx + nc[1] * tz;
                if dot > 1e-9 || (dot >= -1e-9 && t_raw >= t_mid) {
                    [tx, tz]
                } else {
                    [-tx, -tz]
                }
            }
        };
        out[count] = ([ix, iz], hint);
        count += 1;
    }
    (out, count)
}

/// Exact `f64` intersection of two 2D segments `[a1, b1]` and `[a2, b2]`.
fn segment_segment_intersection(
    a1: [f64; 2],
    b1: [f64; 2],
    n1: Option<[f64; 2]>,
    a2: [f64; 2],
    b2: [f64; 2],
    n2: Option<[f64; 2]>,
) -> Option<([f64; 2], [f64; 2])> {
    let d1 = [b1[0] - a1[0], b1[1] - a1[1]];
    let d2 = [b2[0] - a2[0], b2[1] - a2[1]];
    let len1 = (d1[0] * d1[0] + d1[1] * d1[1]).sqrt();
    let len2 = (d2[0] * d2[0] + d2[1] * d2[1]).sqrt();
    if !len1.is_finite() || !len2.is_finite() || len1 <= 1e-12 || len2 <= 1e-12 {
        return None;
    }
    let det = d1[0] * d2[1] - d1[1] * d2[0];
    if !det.is_finite() || det.abs() <= 1e-12 * dmath::max_f64(1.0, len1 * len2) {
        return None;
    }
    let rx = a2[0] - a1[0];
    let rz = a2[1] - a1[1];
    let t = (rx * d2[1] - rz * d2[0]) / det;
    let u = (rx * d1[1] - rz * d1[0]) / det;
    if !t.is_finite()
        || !u.is_finite()
        || t < -1e-9
        || t > 1.0 + 1e-9
        || u < -1e-9
        || u > 1.0 + 1e-9
    {
        return None;
    }
    let tc = dmath::clamp_f64(t, 0.0, 1.0);
    let pt = [a1[0] + tc * d1[0], a1[1] + tc * d1[1]];
    let hint = match (n1, n2) {
        (Some(o1), Some(o2)) => normalize_2d([o1[0] + o2[0], o1[1] + o2[1]]),
        (None, Some(o2)) => {
            let t1 = [d1[0] / len1, d1[1] / len1];
            if t1[0] * o2[0] + t1[1] * o2[1] >= 0.0 {
                t1
            } else {
                [-t1[0], -t1[1]]
            }
        }
        (Some(o1), None) => {
            let t2 = [d2[0] / len2, d2[1] / len2];
            if t2[0] * o1[0] + t2[1] * o1[1] >= 0.0 {
                t2
            } else {
                [-t2[0], -t2[1]]
            }
        }
        (None, None) => [0.0, 0.0],
    };
    Some((pt, hint))
}

/// Sloped-triangle horizontal slice `(sa, sb, exit_hint, |grad_xz(y)|)`.
type ContourSlice = ([f64; 2], [f64; 2], [f64; 2], f64);

/// Intersects a 3D triangle `(v0, v1, v2)` with horizontal plane `y = y_plane`, returning the
/// intersection segment `[p0, p1]` in XZ (if non-empty), the uphill/downhill XZ exit hint
/// pointing strictly out of the obstacle's vertical band (`above == true` means `y > y_plane`),
/// and the horizontal slope gradient magnitude `|grad_xz(y)|`.
fn triangle_y_plane_slice_xz(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    y_plane: f64,
    above: bool,
) -> Option<ContourSlice> {
    let ys = [v0.y as f64, v1.y as f64, v2.y as f64];
    let min_y = dmath::min_f64(ys[0], dmath::min_f64(ys[1], ys[2]));
    let max_y = dmath::max_f64(ys[0], dmath::max_f64(ys[1], ys[2]));
    if max_y - min_y <= 1e-9 || y_plane < min_y || y_plane > max_y {
        return None;
    }
    let vs = [v0, v1, v2];
    let mut pts = [[0.0_f64; 2]; 3];
    let mut count = 0usize;
    for &(ia, ib) in &[(0usize, 1usize), (1, 2), (2, 0)] {
        let da = ys[ia] - y_plane;
        let db = ys[ib] - y_plane;
        if da == 0.0 {
            let p = [vs[ia].x as f64, vs[ia].z as f64];
            if count < 3 && !pts[..count].contains(&p) {
                pts[count] = p;
                count += 1;
            }
        } else if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
            let t = dmath::clamp_f64(da / (da - db), 0.0, 1.0);
            let px = (vs[ia].x as f64) + t * ((vs[ib].x as f64) - (vs[ia].x as f64));
            let pz = (vs[ia].z as f64) + t * ((vs[ib].z as f64) - (vs[ia].z as f64));
            let p = [px, pz];
            if count < 3 && !pts[..count].contains(&p) {
                pts[count] = p;
                count += 1;
            }
        }
    }
    if count < 2 {
        return None;
    }
    // Compute horizontal gradient of `y(x, z)` across the triangle: `n = (v1 - v0) × (v2 - v0)`
    // satisfies `n.x * dx + n.y * dy + n.z * dz = 0`, so `grad_xz(y) = (-n.x / n.y, -n.z / n.y)`.
    let e1x = (v1.x as f64) - (v0.x as f64);
    let e1y = (v1.y as f64) - (v0.y as f64);
    let e1z = (v1.z as f64) - (v0.z as f64);
    let e2x = (v2.x as f64) - (v0.x as f64);
    let e2y = (v2.y as f64) - (v0.y as f64);
    let e2z = (v2.z as f64) - (v0.z as f64);
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    let (hint, grad_mag) = if ny.abs() > 1e-12 && ny.is_finite() {
        let gx = -nx / ny;
        let gz = -nz / ny;
        let mag = (gx * gx + gz * gz).sqrt();
        let sign = if above { 1.0 } else { -1.0 };
        (normalize_2d([sign * gx, sign * gz]), mag)
    } else {
        ([0.0, 0.0], 0.0)
    };
    Some((pts[0], pts[1], hint, grad_mag))
}

#[derive(Clone, Copy)]
struct BestCandidate {
    d2_xz_ord: u64,
    x_ord: u32,
    y_ord: u32,
    z_ord: u32,
    nav: NavPoint,
}

impl BestCandidate {
    fn from_point(d2_xz: f64, nav: NavPoint) -> Self {
        Self {
            d2_xz_ord: f64_total_order_key(d2_xz),
            x_ord: f32_total_order_key(nav.pos.x),
            y_ord: f32_total_order_key(nav.pos.y),
            z_ord: f32_total_order_key(nav.pos.z),
            nav,
        }
    }

    fn is_better_than(&self, other: &Self) -> bool {
        (
            self.d2_xz_ord,
            self.x_ord,
            self.y_ord,
            self.z_ord,
            self.nav.poly,
        ) < (
            other.d2_xz_ord,
            other.x_ord,
            other.y_ord,
            other.z_ord,
            other.nav.poly,
        )
    }
}

struct ClearanceSearch<'a> {
    mesh: &'a NavMesh,
    point: Vec3,
    base: NavPoint,
    max_disp: f64,
    max_disp_sq: f64,
    query: &'a PathQuery<'a>,
    reachable_polys: Vec<u32>,
    reachable_set: BTreeSet<u32>,
    active_obs: Vec<ActiveClearanceObs>,
    best: Option<BestCandidate>,
}

#[derive(Clone, Copy, Debug)]
enum AcceptOutcome {
    Accepted,
    Blocked { normal: Vec3, depth: f32 },
    Rejected,
}

impl<'a> ClearanceSearch<'a> {
    #[inline]
    fn first_blocker(&self, pos: Vec3) -> Option<(usize, Vec3, f32)> {
        let px = pos.x as f64;
        let py = pos.y as f64;
        let pz = pos.z as f64;
        for (i, ao) in self.active_obs.iter().enumerate() {
            if py < ao.y_lo || py > ao.y_hi {
                continue;
            }
            if let Some([min_x, max_x, min_z, max_z]) = ao.xz_bounds
                && (px < min_x || px > max_x || pz < min_z || pz > max_z)
            {
                continue;
            }
            if let Some((n, depth)) = ao.obs.push_out_xz(pos, self.query.agent_radius) {
                return Some((i, n, depth));
            }
        }
        None
    }

    #[inline]
    fn is_connected_poly(&self, poly_idx: u32, dist_sq: f32, pos: Vec3) -> bool {
        if self.reachable_set.contains(&poly_idx) {
            return true;
        }
        let ulp = dmath::max_f64(
            ulp_f32(pos.x),
            dmath::max_f64(ulp_f32(pos.y), ulp_f32(pos.z)),
        );
        let seam_tol = dmath::max_f64(1e-10, 4.0 * ulp * ulp);
        if (dist_sq as f64) > seam_tol {
            return false;
        }
        let polys = self.mesh.polys();
        let poly = &polys[poly_idx as usize];
        if (poly.area_mask & self.query.area_mask) == 0 {
            return false;
        }
        poly.neighbors
            .iter()
            .flatten()
            .any(|nb| self.reachable_set.contains(nb))
    }

    /// Strict post-snap feasibility validator matching [`find_path`](crate::find_path)'s exact
    /// goal snapping contract.
    ///
    /// Returns [`AcceptOutcome::Accepted`] if `poly_pt` yielded a valid clear candidate (whether
    /// or not it beat `self.best`), [`AcceptOutcome::Blocked`] with the failing blocker's outward
    /// normal and penetration depth if `poly_pt` or its post-snap/idempotency projection was
    /// obstructed, or [`AcceptOutcome::Rejected`] if out of range / disconnected.
    fn try_accept_surface_point(&mut self, poly_pt: Vec3) -> Result<AcceptOutcome, Error> {
        let p = canon_vec3(poly_pt);
        if !vec3_in_range(p, -MAX_NAV_COORD, MAX_NAV_COORD) {
            return Ok(AcceptOutcome::Rejected);
        }
        // Fast reject if clearly outside search disk before calling `nearest_point`.
        let pre_d2 = dist_sq_xz_f64(p, self.base.pos);
        let p_ulp = dmath::max_f64(ulp_f32(p.x), ulp_f32(p.z));
        let pre_lim =
            self.max_disp + dmath::max_f64(1e-3, dmath::max_f64(self.max_disp * 1e-5, 4.0 * p_ulp));
        if !pre_d2.is_finite() || pre_d2 > pre_lim * pre_lim {
            return Ok(AcceptOutcome::Rejected);
        }
        if let Some((_, normal, depth)) = self.first_blocker(p) {
            return Ok(AcceptOutcome::Blocked { normal, depth });
        }

        // Verify that `nearest_point` (used identically by `find_path`) keeps the point inside
        // the reachable connected component, within `max_displacement`, and unobstructed.
        let Some(mut snapped) = nearest_point(
            self.mesh,
            p,
            self.query.max_vertical_snap,
            self.query.area_mask,
        )?
        else {
            return Ok(AcceptOutcome::Rejected);
        };
        snapped.pos = canon_vec3(snapped.pos);
        if !self.is_connected_poly(snapped.poly, snapped.dist_sq, snapped.pos) {
            return Ok(AcceptOutcome::Rejected);
        }
        let d2_xz = dist_sq_xz_f64(snapped.pos, self.base.pos);
        if !d2_xz.is_finite() || d2_xz > self.max_disp_sq {
            return Ok(AcceptOutcome::Rejected);
        }
        if let Some((_, normal, depth)) = self.first_blocker(snapped.pos) {
            return Ok(AcceptOutcome::Blocked { normal, depth });
        }

        // On sloped polygons or diagonal flat edges where `closest_point_on_poly` can shift by
        // <= 1 ULP on re-snap, confirm idempotency so `find_path(mesh, start, result.pos, query)`
        // can never hit `GoalObstructed` on re-projection.
        if snapped.pos != p {
            let Some(mut resnapped) = nearest_point(
                self.mesh,
                snapped.pos,
                self.query.max_vertical_snap,
                self.query.area_mask,
            )?
            else {
                return Ok(AcceptOutcome::Rejected);
            };
            resnapped.pos = canon_vec3(resnapped.pos);
            if !self.is_connected_poly(resnapped.poly, resnapped.dist_sq, resnapped.pos) {
                return Ok(AcceptOutcome::Rejected);
            }
            let rd2 = dist_sq_xz_f64(resnapped.pos, self.base.pos);
            if !rd2.is_finite() || rd2 > self.max_disp_sq {
                return Ok(AcceptOutcome::Rejected);
            }
            if let Some((_, normal, depth)) = self.first_blocker(resnapped.pos) {
                return Ok(AcceptOutcome::Blocked { normal, depth });
            }
            // Keep `snapped` (guaranteed clear both as returned and upon `find_path`'s re-snap).
        }

        let nav = NavPoint {
            pos: snapped.pos,
            poly: snapped.poly,
            dist_sq: dist_sq_3d_f32(snapped.pos, self.point),
        };
        let cand = BestCandidate::from_point(d2_xz, nav);
        if self.best.is_none_or(|b| cand.is_better_than(&b)) {
            self.best = Some(cand);
        }
        Ok(AcceptOutcome::Accepted)
    }

    fn eval_raw_on_poly(&mut self, poly_idx: u32, cx: f32, cz: f32) -> Result<bool, Error> {
        if !cx.is_finite()
            || !cz.is_finite()
            || cx.abs() > MAX_NAV_COORD
            || cz.abs() > MAX_NAV_COORD
        {
            return Ok(false);
        }
        let y = self.mesh.poly_surface_y(poly_idx, cx, cz);
        if !y.is_finite() || y.abs() > MAX_NAV_COORD {
            return Ok(false);
        }
        let (surf, _) = self
            .mesh
            .closest_point_on_poly(poly_idx, Vec3::new(cx, y, cz));
        if !surf.is_finite() {
            return Ok(false);
        }
        match self.try_accept_surface_point(surf)? {
            AcceptOutcome::Accepted => return Ok(true),
            AcceptOutcome::Rejected => return Ok(false),
            AcceptOutcome::Blocked { normal: n, depth } => {
                // Single-step tiny penetration polish (handles sloped-plane / flat-diagonal
                // post-snap drift even when `surf` itself was clear, as well as non-orthonormal
                // box corner rounding within `max(1 mm, 4 * ulp)`).
                let ulp = dmath::max_f64(ulp_f32(surf.x), ulp_f32(surf.z));
                if (depth as f64) <= dmath::max_f64(1e-3, 4.0 * ulp) {
                    let step = (depth as f64) + 4.0 * ulp;
                    let nx = canon_zero_f32(((surf.x as f64) + (n.x as f64) * step) as f32);
                    let nz = canon_zero_f32(((surf.z as f64) + (n.z as f64) * step) as f32);
                    if nx.abs() <= MAX_NAV_COORD && nz.abs() <= MAX_NAV_COORD {
                        let ny = self.mesh.poly_surface_y(poly_idx, nx, nz);
                        if ny.is_finite() && ny.abs() <= MAX_NAV_COORD {
                            let (surf2, _) = self
                                .mesh
                                .closest_point_on_poly(poly_idx, Vec3::new(nx, ny, nz));
                            if surf2.is_finite()
                                && matches!(
                                    self.try_accept_surface_point(surf2)?,
                                    AcceptOutcome::Accepted
                                )
                            {
                                return Ok(true);
                            }
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    /// Evaluates an `f64` XZ candidate on a specific reachable polygon with enclosing `f32` cell
    /// corners, exact `f32` grid-line exits for acute/near-tangent circle cusps (`O(sqrt(R * ulp))`
    /// resolved to 1-ULP optimality), and bounded geometric doubling + bisection along `hint`.
    ///
    /// When `halfspace_n` is `Some(yn)` (for closed-inclusive sloped vertical-band exit contours
    /// where staying on `y = y_plane` remains blocked), uphill grid columns/rows along `yn` are
    /// always included and tangent doubling steps maintain a positive `yn` offset scaled to the
    /// local `f32` binade ULP.
    fn eval_candidate_on_poly_ex(
        &mut self,
        poly_idx: u32,
        pt: [f64; 2],
        hint: [f64; 2],
        cusp_circles: &[BoundaryCircle],
        halfspace_n: Option<[f64; 2]>,
    ) -> Result<(), Error> {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Ok(());
        }
        let max_c = MAX_NAV_COORD as f64;
        if pt[0].abs() > max_c + 1.0 || pt[1].abs() > max_c + 1.0 {
            return Ok(());
        }
        let dx = pt[0] - (self.base.pos.x as f64);
        let dz = pt[1] - (self.base.pos.z as f64);
        let x0 = canon_zero_f32(dmath::clamp_f64(pt[0], -max_c, max_c) as f32);
        let z0 = canon_zero_f32(dmath::clamp_f64(pt[1], -max_c, max_c) as f32);
        let grid_ulp = dmath::max_f64(ulp_f32(x0), ulp_f32(z0));
        let pad = dmath::max_f64(1e-3, dmath::max_f64(self.max_disp * 1e-4, 4.0 * grid_ulp));
        let lim = self.max_disp + pad;
        if dx * dx + dz * dz > lim * lim {
            return Ok(());
        }

        let x1 = if (x0 as f64) < pt[0] {
            canon_zero_f32(x0.next_up())
        } else if (x0 as f64) > pt[0] {
            canon_zero_f32(x0.next_down())
        } else if hint[0] != 0.0 {
            step_f32_toward(x0, hint[0])
        } else if let Some(yn) = halfspace_n {
            step_f32_toward(x0, yn[0])
        } else {
            x0
        };
        let z1 = if (z0 as f64) < pt[1] {
            canon_zero_f32(z0.next_up())
        } else if (z0 as f64) > pt[1] {
            canon_zero_f32(z0.next_down())
        } else if hint[1] != 0.0 {
            step_f32_toward(z0, hint[1])
        } else if let Some(yn) = halfspace_n {
            step_f32_toward(z0, yn[1])
        } else {
            z0
        };

        let mut x_vals = [x0, f32::NAN, f32::NAN];
        let mut nx_vals = 1usize;
        if x1 != x0 {
            x_vals[nx_vals] = x1;
            nx_vals += 1;
        }
        let mut z_vals = [z0, f32::NAN, f32::NAN];
        let mut nz_vals = 1usize;
        if z1 != z0 {
            z_vals[nz_vals] = z1;
            nz_vals += 1;
        }
        if let Some(yn) = halfspace_n {
            let x_up = step_f32_toward(x0, yn[0]);
            if !x_vals[..nx_vals].contains(&x_up) {
                x_vals[nx_vals] = x_up;
                nx_vals += 1;
            }
            let z_up = step_f32_toward(z0, yn[1]);
            if !z_vals[..nz_vals].contains(&z_up) {
                z_vals[nz_vals] = z_up;
                nz_vals += 1;
            }
        }

        let mut any_accepted = false;
        for &cx in &x_vals[..nx_vals] {
            for &cz in &z_vals[..nz_vals] {
                if self.eval_raw_on_poly(poly_idx, cx, cz)? {
                    any_accepted = true;
                }
            }
        }
        if any_accepted {
            return Ok(());
        }

        // Exact O(1) f32 grid-column / grid-row exits along any participating circles: resolves
        // axis-aligned near-tangent cusps (and closed-band sloped contour tangencies) where
        // clearance requires O(sqrt(R * ulp)) transverse travel to exact 1-ULP optimality.
        for &cir in cusp_circles {
            for &x_col in &x_vals[..nx_vals] {
                let cdx = ((x_col as f64) - cir.c[0]).abs();
                if cdx <= cir.r {
                    let dz_c = ((cir.r - cdx) * (cir.r + cdx)).sqrt();
                    if dz_c.is_finite() {
                        for sign in [1.0_f64, -1.0_f64] {
                            let z_exact = cir.c[1] + sign * dz_c;
                            if z_exact.is_finite() && z_exact.abs() <= max_c {
                                let zf = canon_zero_f32(z_exact as f32);
                                let z_out = step_f32_toward(zf, sign);
                                if self.eval_raw_on_poly(poly_idx, x_col, zf)? {
                                    any_accepted = true;
                                }
                                if z_out != zf && self.eval_raw_on_poly(poly_idx, x_col, z_out)? {
                                    any_accepted = true;
                                }
                            }
                        }
                    }
                }
            }
            for &z_row in &z_vals[..nz_vals] {
                let cdz = ((z_row as f64) - cir.c[1]).abs();
                if cdz <= cir.r {
                    let dx_c = ((cir.r - cdz) * (cir.r + cdz)).sqrt();
                    if dx_c.is_finite() {
                        for sign in [1.0_f64, -1.0_f64] {
                            let x_exact = cir.c[0] + sign * dx_c;
                            if x_exact.is_finite() && x_exact.abs() <= max_c {
                                let xf = canon_zero_f32(x_exact as f32);
                                let x_out = step_f32_toward(xf, sign);
                                if self.eval_raw_on_poly(poly_idx, xf, z_row)? {
                                    any_accepted = true;
                                }
                                if x_out != xf && self.eval_raw_on_poly(poly_idx, x_out, z_row)? {
                                    any_accepted = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if any_accepted {
            return Ok(());
        }

        // Bounded geometric doubling + bisection along the escape hint (handles rotated acute
        // cusps, ultra-acute segment×segment / wall×circle wedges, and diagonal closed-band
        // sloped contours across all coordinates including the origin).
        let hlen2 = hint[0] * hint[0] + hint[1] * hint[1];
        if hlen2 > 1e-18 && hlen2.is_finite() {
            let hlen = hlen2.sqrt();
            let hx = hint[0] / hlen;
            let hz = hint[1] / hlen;
            let need_halfspace_shift = match halfspace_n {
                Some(yn) if (hx * yn[0] + hz * yn[1]) <= 1e-3 => Some(yn),
                _ => None,
            };
            let snap_step = |s: f64, yn_mult: f64| -> (f32, f32) {
                let mut px = pt[0] + hx * s;
                let mut pz = pt[1] + hz * s;
                if let Some(yn) = need_halfspace_shift {
                    let cur_x = canon_zero_f32(dmath::clamp_f64(px, -max_c, max_c) as f32);
                    let cur_z = canon_zero_f32(dmath::clamp_f64(pz, -max_c, max_c) as f32);
                    let cur_ulp = dmath::max_f64(ulp_f32(cur_x), ulp_f32(cur_z));
                    px += yn[0] * yn_mult * cur_ulp;
                    pz += yn[1] * yn_mult * cur_ulp;
                }
                (
                    canon_zero_f32(dmath::clamp_f64(px, -max_c, max_c) as f32),
                    canon_zero_f32(dmath::clamp_f64(pz, -max_c, max_c) as f32),
                )
            };

            let mut prev_step = 0.0_f64;
            let mut step = grid_ulp;
            let max_step = lim * 2.0;
            let mut last_snap = (f32::NAN, f32::NAN);
            for iter in 0..48 {
                if !step.is_finite() || step > max_step {
                    break;
                }
                let (nx, nz) = snap_step(step, 4.0);
                let hit = if (nx, nz) != last_snap {
                    last_snap = (nx, nz);
                    self.eval_raw_on_poly(poly_idx, nx, nz)?
                } else {
                    false
                };
                if hit {
                    // Refine `(prev_step, step)` with bounded bisection to tighten optimality.
                    let mut lo = prev_step;
                    let mut hi = step;
                    for _ in 0..10 {
                        let stop_tol = dmath::max_f64(grid_ulp, hi * 1e-6);
                        if hi - lo <= stop_tol {
                            break;
                        }
                        let mid = 0.5 * (lo + hi);
                        let (mx, mz) = snap_step(mid, 4.0);
                        if self.eval_raw_on_poly(poly_idx, mx, mz)? {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    if need_halfspace_shift.is_some() {
                        for mult in [2.0_f64, 1.0_f64] {
                            let (tx, tz) = snap_step(hi, mult);
                            let _ = self.eval_raw_on_poly(poly_idx, tx, tz)?;
                        }
                    }
                    break;
                }
                prev_step = step;
                step = if iter == 0 {
                    let jump = if self.max_disp > 0.0 {
                        dmath::min_f64(1e-8, dmath::max_f64(self.max_disp * 0.25, grid_ulp * 2.0))
                    } else {
                        grid_ulp * 2.0
                    };
                    dmath::max_f64(step * 2.0, jump)
                } else {
                    step * 2.0
                };
            }
        }
        Ok(())
    }

    #[inline]
    fn eval_candidate_on_poly_with_circles(
        &mut self,
        poly_idx: u32,
        pt: [f64; 2],
        hint: [f64; 2],
        cusp_circles: &[BoundaryCircle],
    ) -> Result<(), Error> {
        self.eval_candidate_on_poly_ex(poly_idx, pt, hint, cusp_circles, None)
    }

    #[inline]
    fn eval_candidate_on_poly(
        &mut self,
        poly_idx: u32,
        pt: [f64; 2],
        hint: [f64; 2],
    ) -> Result<(), Error> {
        self.eval_candidate_on_poly_ex(poly_idx, pt, hint, &[], None)
    }

    /// Evaluates an `f64` XZ candidate on every reachable polygon whose XZ AABB contains it.
    fn eval_candidate_xz_with_circles(
        &mut self,
        pt: [f64; 2],
        hint: [f64; 2],
        cusp_circles: &[BoundaryCircle],
    ) -> Result<(), Error> {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Ok(());
        }
        let max_c = MAX_NAV_COORD as f64;
        let dx = pt[0] - (self.base.pos.x as f64);
        let dz = pt[1] - (self.base.pos.z as f64);
        let pt_ulp = dmath::max_f64(
            ulp_f32(dmath::clamp_f64(pt[0], -max_c, max_c) as f32),
            ulp_f32(dmath::clamp_f64(pt[1], -max_c, max_c) as f32),
        );
        let pad = dmath::max_f64(1e-3, dmath::max_f64(self.max_disp * 1e-4, 4.0 * pt_ulp));
        let lim = self.max_disp + pad;
        if dx * dx + dz * dz > lim * lim {
            return Ok(());
        }
        let polys = self.mesh.polys();
        let aabb_pad = dmath::max_f64(1e-3, dmath::max_f64(pt[0].abs(), pt[1].abs()) * 1e-5);
        let n_reach = self.reachable_polys.len();
        for idx in 0..n_reach {
            let pi = self.reachable_polys[idx];
            let poly = &polys[pi as usize];
            if pt[0] < (poly.aabb_min.x as f64) - aabb_pad
                || pt[0] > (poly.aabb_max.x as f64) + aabb_pad
                || pt[1] < (poly.aabb_min.z as f64) - aabb_pad
                || pt[1] > (poly.aabb_max.z as f64) + aabb_pad
            {
                continue;
            }
            self.eval_candidate_on_poly_ex(pi, pt, hint, cusp_circles, None)?;
        }
        Ok(())
    }

    #[inline]
    fn eval_candidate_xz(&mut self, pt: [f64; 2], hint: [f64; 2]) -> Result<(), Error> {
        self.eval_candidate_xz_with_circles(pt, hint, &[])
    }
}

/// Finds a deterministic unobstructed walkable [`NavPoint`] within `max_displacement` meters
/// horizontally (XZ) of the snapped anchor for `point`, respecting `query.area_mask`,
/// `query.max_vertical_snap`, `query.agent_radius`, `query.max_expansions`, and all
/// `blocks_path == true` obstacles in `query.obstacles`.
///
/// # Semantics & Guarantees
/// - **Clear-point preservation:** If `base = nearest_point(mesh, point, query.max_vertical_snap,
///   query.area_mask)` is already clear of all path-blocking obstacles (and remains clear upon
///   re-snapping whenever `base` lies on a sloped polygon or `base.pos != point`), returns
///   `Ok(Some(base))` directly with no extra heap allocation in `nearest_clear_point` itself
///   (calling [`nearest_point`] once on flat exact anchors, or twice when sloped or shifted).
/// - **Connected-layer safety:** Searches only walkable polygons connected to `base.poly` via
///   walkable portals matching `query.area_mask` whose XZ bounds overlap the search disk
///   `B_xz(base.pos, max_displacement)` (up to `query.max_expansions` closest polygons, plus an
///   adjacent walkable portal neighbor when `nearest_point` tie-breaks onto the shared seam), so
///   disconnected upper/lower decks or islands are never jumped to.
/// - **Exact zero-trig boundary candidates + strict post-snap verification:** Evaluates exact `f64`
///   single-obstacle exits, pairwise obstacle intersections (`∂O_i ∩ ∂O_j` across cylinders and
///   orthonormal boxes plus flat sides of non-orthonormal/sheared boxes, bounded to the
///   `MAX_PAIRWISE_OBS = 96` closest active obstacles in 3D and `MAX_PAIRWISE_CHECKS = 4096` pairs),
///   polygon edge/vertex and edge × obstacle intersections (per-polygon Y/XZ filter up to
///   `MAX_PAIRWISE_OBS = 96`, bounded to `MAX_EDGE_OBS_CHECKS = 4096` total pairs), and
///   sloped-triangle vertical-band contour exits (bounded to `MAX_CONTOUR_SLICES = 4096` slices
///   and `MAX_CONTOUR_CHECKS = 4096` contour × obstacle pairs), validating every candidate through
///   [`nearest_point`] and exact [`ObstacleFootprint::push_out_xz`] against all path-blocking
///   obstacles so the returned position is immediately usable as a [`find_path`](crate::find_path)
///   goal without `GoalObstructed`.
/// - **Order invariance & deterministic tie-breaking:** Canonicalizes active obstacles before
///   solving, so permuting or duplicating `query.obstacles` produces bit-for-bit identical output.
///   Candidates are ordered lexicographically by `(d2_xz_f64_from_base, x, y, z, poly)` using
///   canonicalized IEEE total order (`-0.0` normalized to `+0.0`).
/// - **Returned `dist_sq`:** Matches [`NavPoint::dist_sq`] — squared 3D Euclidean distance from
///   the caller's input `point` to the returned `pos`.
/// - **Validation (`E-NAV`):** Returns `Err(E-NAV)` if `point` is non-finite or outside
///   `[-MAX_NAV_COORD, MAX_NAV_COORD]`, `max_displacement` / `max_vertical_snap` / `agent_radius`
///   is non-finite or negative, or `max_expansions == 0`. Returns `Ok(None)` if the mesh is empty,
///   `area_mask == 0`, `point` does not snap onto the mesh, or no clear point exists within
///   `max_displacement` on the connected component.
pub fn nearest_clear_point(
    mesh: &NavMesh,
    point: Vec3,
    max_displacement: f32,
    query: &PathQuery<'_>,
) -> Result<Option<NavPoint>, Error> {
    let mut stats = ClearanceStats::default();
    nearest_clear_point_impl(mesh, point, max_displacement, query, &mut stats)
}

#[derive(Default)]
struct ClearanceStats {
    edge_obs_checks: usize,
    contour_slices: usize,
    contour_checks: usize,
}

fn nearest_clear_point_impl(
    mesh: &NavMesh,
    point: Vec3,
    max_displacement: f32,
    query: &PathQuery<'_>,
    stats: &mut ClearanceStats,
) -> Result<Option<NavPoint>, Error> {
    if !vec3_in_range(point, -MAX_NAV_COORD, MAX_NAV_COORD) {
        return Err(nav_err(format!(
            "nearest_clear_point: point={point:?} must be finite and in [-{MAX_NAV_COORD}, {MAX_NAV_COORD}]"
        )));
    }
    if !max_displacement.is_finite() || max_displacement < 0.0 {
        return Err(nav_err(format!(
            "nearest_clear_point: max_displacement={max_displacement} must be finite and >= 0.0"
        )));
    }
    if !query.max_vertical_snap.is_finite() || query.max_vertical_snap < 0.0 {
        return Err(nav_err(format!(
            "nearest_clear_point: max_vertical_snap={} must be finite and >= 0.0",
            query.max_vertical_snap
        )));
    }
    if !query.agent_radius.is_finite() || query.agent_radius < 0.0 {
        return Err(nav_err(format!(
            "nearest_clear_point: agent_radius={} must be finite and >= 0.0",
            query.agent_radius
        )));
    }
    if query.max_expansions == 0 {
        return Err(nav_err("nearest_clear_point: max_expansions must be >= 1"));
    }

    if mesh.is_empty() || query.area_mask == 0 {
        return Ok(None);
    }

    let Some(mut base) = nearest_point(mesh, point, query.max_vertical_snap, query.area_mask)?
    else {
        return Ok(None);
    };
    base.pos = canon_vec3(base.pos);
    base.dist_sq = canon_zero_f32(base.dist_sq);

    let is_blocked_raw = |pos: Vec3| -> bool {
        query
            .obstacles
            .iter()
            .any(|o| o.blocks_path && o.push_out_xz(pos, query.agent_radius).is_some())
    };

    // Fast path: preserve already-clear anchor with no extra heap allocation in
    // `nearest_clear_point` itself. Whenever `base` lies on a sloped polygon OR
    // `base.pos != canon_vec3(point)` (including off-mesh flat diagonal-edge projections where
    // `f32` rounding can land 1 ULP outside `is_in_flat_poly_xz`), verify `find_path`'s exact
    // re-snap stays connected and clear.
    if !is_blocked_raw(base.pos) {
        let base_poly = &mesh.polys()[base.poly as usize];
        let mut clear_after_resnap = true;
        if base_poly.aabb_min.y != base_poly.aabb_max.y || base.pos != canon_vec3(point) {
            clear_after_resnap =
                match nearest_point(mesh, base.pos, query.max_vertical_snap, query.area_mask)? {
                    Some(resnap) => {
                        let same_comp = resnap.poly == base.poly
                            || base_poly.neighbors.contains(&Some(resnap.poly));
                        same_comp && !is_blocked_raw(canon_vec3(resnap.pos))
                    }
                    None => false,
                };
        }
        if clear_after_resnap {
            return Ok(Some(base));
        }
    }

    if max_displacement == 0.0 {
        return Ok(None);
    }

    let base_xz = [base.pos.x as f64, base.pos.z as f64];
    let max_disp = max_displacement as f64;
    let max_disp_sq = max_disp * max_disp;

    // 1. Deterministic min-heap BFS over connected walkable polygons overlapping `B_xz(base, max_disp)`.
    let polys = mesh.polys();
    let max_exp = query.max_expansions as usize;
    let max_xz_coord = dmath::min_f64(
        dmath::max_f64(base_xz[0].abs(), base_xz[1].abs()) + max_disp,
        MAX_NAV_COORD as f64,
    );
    let search_ulp = ulp_f32(max_xz_coord as f32);
    let bfs_pad = dmath::max_f64(1e-3, dmath::max_f64(max_disp * 1e-5, 4.0 * search_ulp));
    let bfs_lim_sq = (max_disp + bfs_pad) * (max_disp + bfs_pad);

    let mut heap = BinaryHeap::new();
    let mut visited = BTreeSet::new();
    let mut reachable_polys = Vec::new();
    visited.insert(base.poly);
    heap.push(BfsPolyNode {
        dist_ord: f64_total_order_key(0.0),
        poly: base.poly,
    });

    let mut reach_min_y = polys[base.poly as usize].aabb_min.y as f64;
    let mut reach_max_y = polys[base.poly as usize].aabb_max.y as f64;
    let mut reach_max_abs_coord = dmath::max_f64(
        (base.pos.x as f64).abs(),
        dmath::max_f64((base.pos.y as f64).abs(), (base.pos.z as f64).abs()),
    );

    while let Some(node) = heap.pop() {
        reachable_polys.push(node.poly);
        let poly = &polys[node.poly as usize];
        reach_min_y = dmath::min_f64(reach_min_y, poly.aabb_min.y as f64);
        reach_max_y = dmath::max_f64(reach_max_y, poly.aabb_max.y as f64);
        let poly_max_abs = dmath::max_f64(
            dmath::max_f64(
                (poly.aabb_min.x as f64).abs(),
                (poly.aabb_max.x as f64).abs(),
            ),
            dmath::max_f64(
                dmath::max_f64(
                    (poly.aabb_min.y as f64).abs(),
                    (poly.aabb_max.y as f64).abs(),
                ),
                dmath::max_f64(
                    (poly.aabb_min.z as f64).abs(),
                    (poly.aabb_max.z as f64).abs(),
                ),
            ),
        );
        reach_max_abs_coord = dmath::max_f64(reach_max_abs_coord, poly_max_abs);
        if reachable_polys.len() >= max_exp {
            break;
        }
        for nb_opt in &poly.neighbors {
            let Some(nb) = *nb_opt else {
                continue;
            };
            let nb_poly = &polys[nb as usize];
            if (nb_poly.area_mask & query.area_mask) == 0 {
                continue;
            }
            if visited.contains(&nb) {
                continue;
            }
            let d2 = poly_aabb_dist_sq_xz(nb_poly, base_xz[0], base_xz[1]);
            if d2 > bfs_lim_sq {
                continue;
            }
            visited.insert(nb);
            heap.push(BfsPolyNode {
                dist_ord: f64_total_order_key(d2),
                poly: nb,
            });
        }
    }

    // 2. Collect, canonically sort, and deduplicate active blocking obstacles overlapping the
    //    search cylinder so results are 100% invariant to `query.obstacles` ordering/duplicates.
    //    Pad `[reach_min_y, reach_max_y]` by `reach_seam_y_pad` so obstacles blocking a stepped
    //    portal neighbor admitted by `is_connected_poly` (`dist_sq <= 4 * ulp^2`) across up to
    //    two snap hops (`p -> snapped -> resnapped`) are never culled.
    let reach_ulp = ulp_f32(dmath::min_f64(reach_max_abs_coord, MAX_NAV_COORD as f64) as f32);
    let reach_seam_y_pad = dmath::max_f64(1e-3, 8.0 * reach_ulp);
    let search_xz = Some([
        base_xz[0] - (max_disp + bfs_pad),
        base_xz[0] + (max_disp + bfs_pad),
        base_xz[1] - (max_disp + bfs_pad),
        base_xz[1] + (max_disp + bfs_pad),
    ]);
    let base_y = base.pos.y as f64;
    let mut active_obs = Vec::new();
    for obs in query.obstacles {
        if !obs.blocks_path {
            continue;
        }
        let Some((y_lo, y_hi, xz_bounds)) = obs.conservative_bounds_f64(query.agent_radius) else {
            continue;
        };
        let y_pad = dmath::max_f64(1e-3, dmath::max_f64(y_lo.abs(), y_hi.abs()) * 1e-6);
        let y_lo_p = y_lo - y_pad;
        let y_hi_p = y_hi + y_pad;
        if reach_max_y + reach_seam_y_pad < y_lo_p || reach_min_y - reach_seam_y_pad > y_hi_p {
            continue;
        }
        if !xz_bounds_overlap(xz_bounds, search_xz) {
            continue;
        }
        let d2_xz = xz_bounds_dist_sq_to_point(xz_bounds, base_xz[0], base_xz[1]);
        if d2_xz > bfs_lim_sq {
            continue;
        }
        let dy_y = if base_y < y_lo_p {
            y_lo_p - base_y
        } else if base_y > y_hi_p {
            base_y - y_hi_p
        } else {
            0.0
        };
        active_obs.push(ActiveClearanceObs {
            obs: *obs,
            key: obstacle_canonical_key(obs),
            y_lo: y_lo_p,
            y_hi: y_hi_p,
            xz_bounds,
            dist_sq_to_base: d2_xz + dy_y * dy_y,
        });
    }
    active_obs.sort_unstable_by_key(|a| a.key);
    active_obs.dedup_by(|a, b| a.key == b.key);

    // Precompute elementary boundary decompositions in canonical order.
    let boundaries: Vec<ObsBoundary> = active_obs
        .iter()
        .map(|ao| ObsBoundary::from_obstacle(&ao.obs, query.agent_radius, base_xz))
        .collect();

    let reachable_set: BTreeSet<u32> = reachable_polys.iter().copied().collect();
    let mut search = ClearanceSearch {
        mesh,
        point,
        base,
        max_disp,
        max_disp_sq,
        query,
        reachable_polys,
        reachable_set,
        active_obs,
        best: None,
    };

    // 3. Direct polygon projections of `base.pos` onto every visited polygon (immediately catches
    //    adjacent stepped/elevated portals clear of an obstacle's vertical band).
    let n_reach = search.reachable_polys.len();
    for idx in 0..n_reach {
        let pi = search.reachable_polys[idx];
        let (pt, _) = mesh.closest_point_on_poly(pi, base.pos);
        if pt.is_finite() {
            let _ = search.try_accept_surface_point(pt)?;
        }
    }

    // 4. Type 1: Single-obstacle closest boundary exits from `base.pos` (circles, flat box faces,
    //    segment endpoints, and non-orthonormal corner projections).
    for b in &boundaries {
        for &cir in &b.circles[..b.n_circles] {
            let dx = base_xz[0] - cir.c[0];
            let dz = base_xz[1] - cir.c[1];
            let d = (dx * dx + dz * dz).sqrt();
            if d > 1e-12 && d.is_finite() {
                let ux = dx / d;
                let uz = dz / d;
                search
                    .eval_candidate_xz([cir.c[0] + ux * cir.r, cir.c[1] + uz * cir.r], [ux, uz])?;
            } else {
                // Concentric anchor: zero-trig cardinal boundary exits.
                for dir in [[1.0_f64, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
                    search.eval_candidate_xz(
                        [cir.c[0] + dir[0] * cir.r, cir.c[1] + dir[1] * cir.r],
                        dir,
                    )?;
                }
            }
        }
        for &seg in &b.segs[..b.n_segs] {
            let cp = closest_point_on_segment_2d(seg.a, seg.b, base_xz);
            search.eval_candidate_xz(cp, seg.out_n)?;
            search.eval_candidate_xz(seg.a, seg.out_n)?;
            search.eval_candidate_xz(seg.b, seg.out_n)?;
        }
        for &(pt, hint) in &b.extra_pts[..b.n_extra] {
            search.eval_candidate_xz(pt, hint)?;
        }
    }

    // 5. Type 2: Pairwise obstacle boundary intersections `∂O_i ∩ ∂O_j`, prioritizing non-empty
    //    obstacles closest to `base.pos` in 3D canonical order so dense clusters and multi-deck
    //    levels evaluate local pairs first without upper-deck/singular obstacles starving the cap.
    let mut sorted_non_empty_obs: Vec<usize> = (0..search.active_obs.len())
        .filter(|&i| !boundaries[i].is_empty())
        .collect();
    sorted_non_empty_obs.sort_unstable_by(|&i, &j| {
        f64_total_order_key(search.active_obs[i].dist_sq_to_base)
            .cmp(&f64_total_order_key(search.active_obs[j].dist_sq_to_base))
            .then_with(|| search.active_obs[i].key.cmp(&search.active_obs[j].key))
    });
    let pair_len = sorted_non_empty_obs.len().min(MAX_PAIRWISE_OBS);
    let pair_order = &sorted_non_empty_obs[..pair_len];

    let mut pair_checks = 0usize;
    'pairs: for a_idx in 0..pair_order.len() {
        let i = pair_order[a_idx];
        let bi = &boundaries[i];
        let xi = search.active_obs[i].xz_bounds;
        let yi_lo = search.active_obs[i].y_lo;
        let yi_hi = search.active_obs[i].y_hi;
        for &j in &pair_order[(a_idx + 1)..] {
            let aj = &search.active_obs[j];
            if yi_hi < aj.y_lo || aj.y_hi < yi_lo || !xz_bounds_overlap(xi, aj.xz_bounds) {
                continue;
            }
            if pair_checks >= MAX_PAIRWISE_CHECKS {
                break 'pairs;
            }
            pair_checks += 1;
            let bj = &boundaries[j];

            // Circle × Circle
            for &c1 in &bi.circles[..bi.n_circles] {
                for &c2 in &bj.circles[..bj.n_circles] {
                    let (hits, n_hits) = circle_circle_intersections(c1.c, c1.r, c2.c, c2.r);
                    for &(pt, hint) in &hits[..n_hits] {
                        search.eval_candidate_xz_with_circles(pt, hint, &[c1, c2])?;
                    }
                }
            }
            // Segment × Circle (both orientations)
            for &s1 in &bi.segs[..bi.n_segs] {
                for &c2 in &bj.circles[..bj.n_circles] {
                    let (hits, n_hits) =
                        segment_circle_intersections(s1.a, s1.b, Some(s1.out_n), c2.c, c2.r);
                    for &(pt, hint) in &hits[..n_hits] {
                        search.eval_candidate_xz_with_circles(pt, hint, &[c2])?;
                    }
                }
            }
            for &s2 in &bj.segs[..bj.n_segs] {
                for &c1 in &bi.circles[..bi.n_circles] {
                    let (hits, n_hits) =
                        segment_circle_intersections(s2.a, s2.b, Some(s2.out_n), c1.c, c1.r);
                    for &(pt, hint) in &hits[..n_hits] {
                        search.eval_candidate_xz_with_circles(pt, hint, &[c1])?;
                    }
                }
            }
            // Segment × Segment
            for &s1 in &bi.segs[..bi.n_segs] {
                for &s2 in &bj.segs[..bj.n_segs] {
                    if let Some((pt, hint)) = segment_segment_intersection(
                        s1.a,
                        s1.b,
                        Some(s1.out_n),
                        s2.a,
                        s2.b,
                        Some(s2.out_n),
                    ) {
                        search.eval_candidate_xz(pt, hint)?;
                    }
                }
            }
        }
    }

    // 6. Type 3: Reachable polygon edges, vertices, edge-obstacle intersections (capped at
    //    `MAX_EDGE_OBS_CHECKS`), and sloped polygon vertical-band contour exits (capped at
    //    `MAX_CONTOUR_SLICES` slices and `MAX_CONTOUR_CHECKS` contour × obstacle pairs), with
    //    per-polygon Y/XZ filtering up to `MAX_PAIRWISE_OBS`.
    let verts = mesh.vertices();
    let max_c = MAX_NAV_COORD as f64;
    let mut poly_obs: Vec<usize> = Vec::with_capacity(MAX_PAIRWISE_OBS);
    for idx in 0..n_reach {
        let pi = search.reachable_polys[idx];
        let poly = &polys[pi as usize];
        let n = poly.verts.len();
        let poly_min_y = poly.aabb_min.y as f64;
        let poly_max_y = poly.aabb_max.y as f64;
        let poly_xz = Some([
            poly.aabb_min.x as f64,
            poly.aabb_max.x as f64,
            poly.aabb_min.z as f64,
            poly.aabb_max.z as f64,
        ]);

        // Filter `sorted_non_empty_obs` to obstacles actually overlapping `poly` in Y and XZ
        // (preserving closest-first 3D canonical order) so vertically disjoint deck obstacles
        // never evict active floor obstacles.
        poly_obs.clear();
        for &oi in &sorted_non_empty_obs {
            let ao = &search.active_obs[oi];
            if poly_max_y < ao.y_lo || poly_min_y > ao.y_hi {
                continue;
            }
            if !xz_bounds_overlap(poly_xz, ao.xz_bounds) {
                continue;
            }
            poly_obs.push(oi);
            if poly_obs.len() >= MAX_PAIRWISE_OBS {
                break;
            }
        }

        for ei in 0..n {
            let va = verts[poly.verts[ei] as usize];
            let vb = verts[poly.verts[(ei + 1) % n] as usize];
            let ea = [va.x as f64, va.z as f64];
            let eb = [vb.x as f64, vb.z as f64];

            // Polygon vertex + closest edge projection.
            search.eval_candidate_on_poly(pi, ea, [0.0, 0.0])?;
            let cp = closest_point_on_segment_2d(ea, eb, base_xz);
            search.eval_candidate_on_poly(pi, cp, [0.0, 0.0])?;

            if stats.edge_obs_checks >= MAX_EDGE_OBS_CHECKS || poly_obs.is_empty() {
                continue;
            }
            // Intersect edge `[ea, eb]` with active obstacle boundaries overlapping `poly`.
            let edge_xz = Some([
                dmath::min_f64(ea[0], eb[0]),
                dmath::max_f64(ea[0], eb[0]),
                dmath::min_f64(ea[1], eb[1]),
                dmath::max_f64(ea[1], eb[1]),
            ]);
            for &oi in &poly_obs {
                if !xz_bounds_overlap(edge_xz, search.active_obs[oi].xz_bounds) {
                    continue;
                }
                if stats.edge_obs_checks >= MAX_EDGE_OBS_CHECKS {
                    break;
                }
                stats.edge_obs_checks += 1;
                let bo = &boundaries[oi];
                for &cir in &bo.circles[..bo.n_circles] {
                    let (hits, n_hits) = segment_circle_intersections(ea, eb, None, cir.c, cir.r);
                    for &(pt, hint) in &hits[..n_hits] {
                        search.eval_candidate_on_poly_with_circles(pi, pt, hint, &[cir])?;
                    }
                }
                for &seg in &bo.segs[..bo.n_segs] {
                    if let Some((pt, hint)) =
                        segment_segment_intersection(ea, eb, None, seg.a, seg.b, Some(seg.out_n))
                    {
                        search.eval_candidate_on_poly(pi, pt, hint)?;
                    }
                }
            }
        }

        // Sloped polygons: vertical-band exit contours `y = obs.max_y + 0.5` and `obs.min_y - 0.5`.
        if poly.aabb_min.y != poly.aabb_max.y
            && stats.contour_slices < MAX_CONTOUR_SLICES
            && !poly_obs.is_empty()
        {
            let v0 = verts[poly.verts[0] as usize];
            'poly_contours: for &oi in &poly_obs {
                let obs = search.active_obs[oi].obs;
                let planes = [
                    (first_clear_f32_above((obs.max_y as f64) + 0.5), true),
                    (first_clear_f32_below((obs.min_y as f64) - 0.5), false),
                ];
                for &(y_plane, above) in &planes {
                    if y_plane < poly_min_y || y_plane > poly_max_y {
                        continue;
                    }
                    let y_ulp = ulp_f32(dmath::clamp_f64(y_plane, -max_c, max_c) as f32);
                    for ti in 1..(n - 1) {
                        if stats.contour_slices >= MAX_CONTOUR_SLICES {
                            break 'poly_contours;
                        }
                        let va = verts[poly.verts[ti] as usize];
                        let vb = verts[poly.verts[ti + 1] as usize];
                        let Some((sa, sb, y_hint, grad_mag)) =
                            triangle_y_plane_slice_xz(v0, va, vb, y_plane, above)
                        else {
                            continue;
                        };
                        stats.contour_slices += 1;
                        let cp = closest_point_on_segment_2d(sa, sb, base_xz);
                        search.eval_candidate_on_poly_ex(pi, cp, y_hint, &[], Some(y_hint))?;
                        search.eval_candidate_on_poly_ex(pi, sa, y_hint, &[], Some(y_hint))?;
                        search.eval_candidate_on_poly_ex(pi, sb, y_hint, &[], Some(y_hint))?;

                        if stats.contour_checks >= MAX_CONTOUR_CHECKS {
                            continue;
                        }
                        // Intersect this vertical-band exit contour with other active obstacles
                        // overlapping `y_plane` and `slice_xz` (capped by `MAX_CONTOUR_CHECKS`),
                        // preserving `Some(y_hint)` closed-halfspace uphill bias.
                        let slice_xz = Some([
                            dmath::min_f64(sa[0], sb[0]),
                            dmath::max_f64(sa[0], sb[0]),
                            dmath::min_f64(sa[1], sb[1]),
                            dmath::max_f64(sa[1], sb[1]),
                        ]);
                        let contour_t = normalize_2d([sb[0] - sa[0], sb[1] - sa[1]]);
                        let y_ulp_xz = if grad_mag > 1e-9 && grad_mag.is_finite() {
                            y_ulp / grad_mag
                        } else {
                            0.0
                        };
                        for &oj in &poly_obs {
                            if oj == oi {
                                continue;
                            }
                            let aoj = &search.active_obs[oj];
                            if y_plane < aoj.y_lo
                                || y_plane > aoj.y_hi
                                || !xz_bounds_overlap(slice_xz, aoj.xz_bounds)
                            {
                                continue;
                            }
                            if stats.contour_checks >= MAX_CONTOUR_CHECKS {
                                break;
                            }
                            stats.contour_checks += 1;
                            let bo = &boundaries[oj];
                            for &cir in &bo.circles[..bo.n_circles] {
                                let (hits, n_hits) = segment_circle_intersections(
                                    sa,
                                    sb,
                                    Some(y_hint),
                                    cir.c,
                                    cir.r,
                                );
                                for &(pt, hint) in &hits[..n_hits] {
                                    search.eval_candidate_on_poly_ex(
                                        pi,
                                        pt,
                                        hint,
                                        &[cir],
                                        Some(y_hint),
                                    )?;
                                }
                            }
                            for &seg in &bo.segs[..bo.n_segs] {
                                if let Some((pt, hint)) = segment_segment_intersection(
                                    sa,
                                    sb,
                                    Some(y_hint),
                                    seg.a,
                                    seg.b,
                                    Some(seg.out_n),
                                ) {
                                    search.eval_candidate_on_poly_ex(
                                        pi,
                                        pt,
                                        hint,
                                        &[],
                                        Some(y_hint),
                                    )?;
                                } else if contour_t != [0.0, 0.0] {
                                    // Collinear obstacle face lying directly on the vertical-band
                                    // exit contour (e.g. sheared box or `agent_radius == 0.0` box
                                    // face): probe endpoints tangentially with ULP/slope-scaled
                                    // distance tolerance while staying uphill of `y_plane`.
                                    for ep in [seg.a, seg.b] {
                                        let proj = closest_point_on_segment_2d(sa, sb, ep);
                                        let ep_ulp = dmath::max_f64(
                                            dmath::max_f64(
                                                ulp_f32(
                                                    dmath::clamp_f64(ep[0], -max_c, max_c) as f32
                                                ),
                                                ulp_f32(
                                                    dmath::clamp_f64(ep[1], -max_c, max_c) as f32
                                                ),
                                            ),
                                            dmath::max_f64(
                                                ulp_f32(
                                                    dmath::clamp_f64(proj[0], -max_c, max_c) as f32
                                                ),
                                                ulp_f32(
                                                    dmath::clamp_f64(proj[1], -max_c, max_c) as f32
                                                ),
                                            ),
                                        );
                                        let tol = dmath::max_f64(
                                            1e-6,
                                            4.0 * dmath::max_f64(ep_ulp, y_ulp_xz),
                                        );
                                        let ddx = ep[0] - proj[0];
                                        let ddz = ep[1] - proj[1];
                                        if ddx * ddx + ddz * ddz <= tol * tol {
                                            for t_dir in [contour_t, [-contour_t[0], -contour_t[1]]]
                                            {
                                                search.eval_candidate_on_poly_ex(
                                                    pi,
                                                    proj,
                                                    t_dir,
                                                    &[],
                                                    Some(y_hint),
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(best) = search.best {
        debug_assert!(
            !is_blocked_raw(best.nav.pos),
            "nearest_clear_point returned a point blocked by a query obstacle"
        );
        Ok(Some(best.nav))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use scrim_math::glam::{Quat, Vec3};

    use super::*;
    use crate::mesh::{PolyInput, RawPolySpec};
    use crate::query::{PathStatus, find_path_with_diagnostics};

    fn p(x: f32, z: f32) -> Vec3 {
        Vec3::new(x, 0.0, z)
    }

    fn flat_quad(half: f32) -> NavMesh {
        NavMesh::from_polys(
            vec![
                p(-half, -half),
                p(-half, half),
                p(half, half),
                p(half, -half),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap()
    }

    fn cyl(pos: Vec3, radius: f32, half_h: f32, blocks_path: bool) -> ObstacleFootprint {
        ObstacleFootprint::from_pose(
            pos,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(radius, half_h, radius),
            blocks_path,
        )
    }

    fn box_obs(pos: Vec3, rot: Quat, half: Vec3, blocks_path: bool) -> ObstacleFootprint {
        ObstacleFootprint::from_pose(pos, rot, ObstacleShape::Box, half, blocks_path)
    }

    #[test]
    fn issue_349_exact_two_post_repro_and_permutation_invariance() {
        let mesh = flat_quad(5.0);
        let a = cyl(p(-0.7, 0.0), 0.5, 1.0, true);
        let b = cyl(p(0.7, 0.0), 0.5, 1.0, true);

        // Single posts clear at ~0.10 m (< 0.2 m).
        for single in [&[a][..], &[b][..]] {
            let q = PathQuery {
                obstacles: single,
                agent_radius: 0.3,
                ..Default::default()
            };
            let res = nearest_clear_point(&mesh, Vec3::ZERO, 0.2, &q)
                .unwrap()
                .expect("single post must clear within 0.2 m");
            let disp = Vec3::new(res.pos.x, 0.0, res.pos.z).length();
            assert!(disp <= 0.105, "unexpected displacement {disp}");
            let (path, why) = find_path_with_diagnostics(&mesh, p(0.0, 3.0), res.pos, &q).unwrap();
            assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
        }

        // Both posts: optimal intersection at (0, ±sqrt(0.15) ≈ ±0.3873 m).
        let q_ab = PathQuery {
            obstacles: &[a, b],
            agent_radius: 0.3,
            ..Default::default()
        };
        let q_ba = PathQuery {
            obstacles: &[b, a],
            agent_radius: 0.3,
            ..Default::default()
        };
        let q_dup = PathQuery {
            obstacles: &[b, a, b, a],
            agent_radius: 0.3,
            ..Default::default()
        };

        // 0.2 m budget must reject both orderings.
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 0.2, &q_ab).unwrap(),
            None
        );
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 0.2, &q_ba).unwrap(),
            None
        );

        // 0.5 m budget must find the exact same bit-for-bit point regardless of order/duplication.
        let r_ab = nearest_clear_point(&mesh, Vec3::ZERO, 0.5, &q_ab)
            .unwrap()
            .expect("must clear within 0.5 m");
        let r_ba = nearest_clear_point(&mesh, Vec3::ZERO, 0.5, &q_ba)
            .unwrap()
            .expect("must clear within 0.5 m");
        let r_dup = nearest_clear_point(&mesh, Vec3::ZERO, 0.5, &q_dup)
            .unwrap()
            .expect("must clear within 0.5 m");

        assert_eq!(r_ab.poly, r_ba.poly);
        assert_eq!(r_ab.pos.x.to_bits(), r_ba.pos.x.to_bits());
        assert_eq!(r_ab.pos.y.to_bits(), r_ba.pos.y.to_bits());
        assert_eq!(r_ab.pos.z.to_bits(), r_ba.pos.z.to_bits());
        assert_eq!(r_ab.dist_sq.to_bits(), r_ba.dist_sq.to_bits());
        assert_eq!(r_ab.pos.z.to_bits(), r_dup.pos.z.to_bits());

        // Exact tie-break selects -Z (-sqrt(0.15) ≈ -0.3873) over +Z.
        assert!(r_ab.pos.x.abs() <= 1e-5, "pos={:?}", r_ab.pos);
        assert!(
            (r_ab.pos.z + 0.15_f32.sqrt()).abs() <= 1e-4,
            "expected -sqrt(0.15), got {:?}",
            r_ab.pos
        );
        assert!(a.push_out_xz(r_ab.pos, 0.3).is_none());
        assert!(b.push_out_xz(r_ab.pos, 0.3).is_none());

        for q in [&q_ab, &q_ba] {
            let (path, why) = find_path_with_diagnostics(&mesh, p(0.0, 3.0), r_ab.pos, q).unwrap();
            assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
            assert!(why.is_none());
        }
    }

    #[test]
    fn preserves_already_clear_point_even_with_zero_displacement() {
        let mesh = flat_quad(5.0);
        let post = cyl(p(2.0, 0.0), 0.5, 1.0, true);
        let q = PathQuery {
            obstacles: &[post],
            agent_radius: 0.3,
            ..Default::default()
        };
        let target = Vec3::new(-1.25, 0.4, 0.75);
        let expected = nearest_point(&mesh, target, q.max_vertical_snap, q.area_mask)
            .unwrap()
            .unwrap();
        let got = nearest_clear_point(&mesh, target, 0.0, &q)
            .unwrap()
            .unwrap();
        assert_eq!(got.poly, expected.poly);
        assert_eq!(got.pos.x.to_bits(), expected.pos.x.to_bits());
        assert_eq!(got.pos.y.to_bits(), expected.pos.y.to_bits());
        assert_eq!(got.pos.z.to_bits(), expected.pos.z.to_bits());
        assert_eq!(got.dist_sq.to_bits(), expected.dist_sq.to_bits());
    }

    #[test]
    fn ignores_non_blocking_obstacles_matching_find_path() {
        let mesh = flat_quad(5.0);
        let local_only = cyl(Vec3::ZERO, 1.0, 1.0, false);
        let q = PathQuery {
            obstacles: &[local_only],
            agent_radius: 0.3,
            ..Default::default()
        };
        let got = nearest_clear_point(&mesh, Vec3::ZERO, 0.0, &q)
            .unwrap()
            .unwrap();
        assert_eq!(got.pos, Vec3::ZERO);
    }

    #[test]
    fn respects_disconnected_height_layers() {
        // Two disconnected overlapping quads at y=0.0 and y=1.0 (within max_vertical_snap=2.0).
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, 0.0, -5.0),
                Vec3::new(-5.0, 0.0, 5.0),
                Vec3::new(5.0, 0.0, 5.0),
                Vec3::new(5.0, 0.0, -5.0),
                Vec3::new(-5.0, 1.0, -5.0),
                Vec3::new(-5.0, 1.0, 5.0),
                Vec3::new(5.0, 1.0, 5.0),
                Vec3::new(5.0, 1.0, -5.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![4, 5, 6, 7]),
            ],
        )
        .unwrap();

        // Large cylinder covers only the lower layer (y=0.0, band [-0.7, 0.7]) across radius 3.0;
        // upper deck at y=1.0 is completely clear right above (0, 0, 0).
        let blocker = cyl(Vec3::new(0.0, 0.0, 0.0), 3.0, 0.2, true);
        let q = PathQuery {
            obstacles: &[blocker],
            agent_radius: 0.3,
            max_vertical_snap: 2.0,
            ..Default::default()
        };

        // Must NOT jump up to the disconnected y=1.0 deck when max_displacement=1.0 cannot exit
        // the 3.3 m cylinder on the y=0.0 layer!
        let none_res = nearest_clear_point(&mesh, Vec3::new(0.0, 0.0, 0.0), 1.0, &q).unwrap();
        assert_eq!(none_res, None);

        // With max_displacement=4.0, finds exit on poly 0 (y=0.0), still NOT jumping to poly 1.
        let lower_res = nearest_clear_point(&mesh, Vec3::new(0.0, 0.0, 0.0), 4.0, &q)
            .unwrap()
            .expect("must exit on lower deck");
        assert_eq!(lower_res.poly, 0);
        assert_eq!(lower_res.pos.y, 0.0);
    }

    #[test]
    fn mixed_rotated_box_and_cylinder_intersection_and_wall_clip() {
        // Corridor x in [-1.0, 1.0], z in [-5.0, 5.0].
        let mesh = NavMesh::from_polys(
            vec![p(-1.0, -5.0), p(-1.0, 5.0), p(1.0, 5.0), p(1.0, -5.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();

        // 45-degree rotated box on the left and cylinder on the right blocking the origin.
        let rot45 = Quat::from_xyzw(0.0, 0.382_683_43, 0.0, 0.923_879_5);
        let b = box_obs(p(-0.6, 0.0), rot45, Vec3::new(0.5, 1.0, 0.5), true);
        let c = cyl(p(0.6, 0.1), 0.5, 1.0, true);
        let q1 = PathQuery {
            obstacles: &[b, c],
            agent_radius: 0.3,
            ..Default::default()
        };
        let q2 = PathQuery {
            obstacles: &[c, b],
            agent_radius: 0.3,
            ..Default::default()
        };
        let r1 = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &q1)
            .unwrap()
            .expect("must find clear spot between box, cylinder, and corridor walls");
        let r2 = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &q2)
            .unwrap()
            .unwrap();
        assert_eq!(r1.pos.x.to_bits(), r2.pos.x.to_bits());
        assert_eq!(r1.pos.z.to_bits(), r2.pos.z.to_bits());
        assert!(r1.pos.x >= -1.0 && r1.pos.x <= 1.0);
        assert!(b.push_out_xz(r1.pos, 0.3).is_none());
        assert!(c.push_out_xz(r1.pos, 0.3).is_none());
        let (path, why) = find_path_with_diagnostics(&mesh, p(0.0, -4.0), r1.pos, &q1).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
    }

    #[test]
    fn wall_clipped_single_obstacle_exits_along_polygon_edge() {
        // Corridor x in [-0.5, 0.5], z in [-4.0, 4.0].
        // Cylinder centered at (0, 0) with R = 0.8 covers the full corridor width across
        // |z| < sqrt(0.39) ≈ 0.6245. Querying at (0.45, 0.0) puts the radial exit (0.8, 0.0)
        // outside the +X wall, so the strictly closest clear points are the wall-circle
        // intersections (0.5, ±sqrt(0.39)) at distance sqrt(0.05^2 + 0.39) ≈ 0.6265 m
        // (whereas (0.0, ±0.8) is 0.9179 m away).
        let mesh = NavMesh::from_polys(
            vec![p(-0.5, -4.0), p(-0.5, 4.0), p(0.5, 4.0), p(0.5, -4.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let post = cyl(Vec3::ZERO, 0.5, 1.0, true);
        let q = PathQuery {
            obstacles: &[post],
            agent_radius: 0.3,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, p(0.45, 0.0), 0.60, &q).unwrap(),
            None
        );
        let r = nearest_clear_point(&mesh, p(0.45, 0.0), 0.65, &q)
            .unwrap()
            .expect("must exit at wall-circle intersection");
        // Tie-break between (0.5, -sqrt(0.39)) and (0.5, +sqrt(0.39)) selects -Z.
        assert!((r.pos.x - 0.5).abs() <= 1e-4, "pos={:?}", r.pos);
        assert!((r.pos.z + 0.39_f32.sqrt()).abs() <= 1e-4, "pos={:?}", r.pos);
        assert!(post.push_out_xz(r.pos, 0.3).is_none());
        let (path, why) = find_path_with_diagnostics(&mesh, p(0.0, -3.0), r.pos, &q).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
        assert!(why.is_none());
    }

    #[test]
    fn sloped_ramp_vertical_band_exit_and_stepped_portal() {
        // Sloped ramp rising y = x for x in [0, 4], z in [-2, 2].
        let ramp = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(4.0, 4.0, 2.0),
                Vec3::new(4.0, 4.0, -2.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        // Huge low-lying cylinder covering all of x in [0, 4] horizontally, but only y <= 1.0
        // (center y=0.0, half_h=0.5 -> vertical band [-1.0, 1.0]).
        let low_block = cyl(Vec3::new(2.0, 0.0, 0.0), 10.0, 0.5, true);
        let q = PathQuery {
            obstacles: &[low_block],
            agent_radius: 0.3,
            ..Default::default()
        };
        let got = nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 1.0, &q)
            .unwrap()
            .expect("must climb ramp above obstacle vertical band y=1.0");
        assert!(got.pos.y > 1.0, "got={:?}", got.pos);
        assert!((got.pos.x - 1.0).abs() <= 1e-3, "got={:?}", got.pos);
        assert!(low_block.push_out_xz(got.pos, 0.3).is_none());

        // Second tall obstacle centered right on the contour's closest point (1.0, 1.0, 0.0):
        // contour ∩ ∂O_2 must yield (1.0, 1.0+, -0.6) (inflated R = 0.3 + 0.3 = 0.6).
        let tall_post = cyl(Vec3::new(1.0, 1.0, 0.0), 0.3, 2.0, true);
        let q_both = PathQuery {
            obstacles: &[low_block, tall_post],
            agent_radius: 0.3,
            ..Default::default()
        };
        let got2 = nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 1.0, &q_both)
            .unwrap()
            .expect("must find contour ∩ ∂O_2 clear point on ramp");
        assert!(got2.pos.y > 1.0, "got2={:?}", got2.pos);
        assert!(low_block.push_out_xz(got2.pos, 0.3).is_none());
        assert!(tall_post.push_out_xz(got2.pos, 0.3).is_none());
        let (path, why) =
            find_path_with_diagnostics(&ramp, Vec3::new(3.5, 3.5, 0.0), got2.pos, &q_both).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");

        // Stepped portal: poly 0 at y=0 (x in [-2, 0]) connected across x=0 to poly 1 at y=1.6.
        let stepped = NavMesh::from_raw_parts(
            vec![
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(-2.0, 0.0, 2.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(0.0, 0.0, -2.0),
                Vec3::new(0.0, 1.6, -2.0),
                Vec3::new(0.0, 1.6, 2.0),
                Vec3::new(2.0, 1.6, 2.0),
                Vec3::new(2.0, 1.6, -2.0),
            ],
            vec![
                RawPolySpec {
                    verts: vec![0, 1, 2, 3],
                    neighbors: vec![None, None, Some(1), None],
                    area_mask: 1,
                    cost_mul: 1.0,
                },
                RawPolySpec {
                    verts: vec![4, 5, 6, 7],
                    neighbors: vec![Some(0), None, None, None],
                    area_mask: 1,
                    cost_mul: 1.0,
                },
            ],
            1,
        )
        .unwrap();
        let got_step = nearest_clear_point(&stepped, Vec3::new(-0.3, 0.0, 0.0), 0.5, &q)
            .unwrap()
            .expect("must cross stepped portal onto clear upper poly 1");
        assert_eq!(got_step.poly, 1);
        assert_eq!(got_step.pos.y, 1.6);
        assert!(low_block.push_out_xz(got_step.pos, 0.3).is_none());
    }

    #[test]
    fn multi_poly_area_mask_and_max_expansions_bound() {
        // Three adjacent strips:
        // poly 0: x in [0, 1], area=1 (covered by obstacle)
        // poly 1: x in [1, 2], area=2 (disallowed for mask=1)
        // poly 2: x in [-1, 0], area=1 (allowed, clear at x <= -0.2)
        let mesh = NavMesh::from_polys(
            vec![
                p(-1.0, -2.0),
                p(-1.0, 2.0),
                p(0.0, 2.0),
                p(0.0, -2.0),
                p(1.0, 2.0),
                p(1.0, -2.0),
                p(2.0, 2.0),
                p(2.0, -2.0),
            ],
            &[
                PolyInput::new(vec![3, 2, 4, 5]).with_area(1, 1.0), // poly 0: [0, 1]
                PolyInput::new(vec![5, 4, 6, 7]).with_area(2, 1.0), // poly 1: [1, 2]
                PolyInput::new(vec![0, 1, 2, 3]).with_area(1, 1.0), // poly 2: [-1, 0]
            ],
        )
        .unwrap();
        let obs = box_obs(p(0.5, 0.0), Quat::IDENTITY, Vec3::new(0.4, 1.0, 2.5), true);
        // Inflated x-span of obs for agent_radius=0.3 is [-0.2, 1.2], covering all of poly 0!
        let q_exp1 = PathQuery {
            area_mask: 1,
            agent_radius: 0.3,
            max_expansions: 1,
            obstacles: &[obs],
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, p(0.5, 0.0), 1.0, &q_exp1).unwrap(),
            None
        );

        let q_mask1 = PathQuery {
            area_mask: 1,
            agent_radius: 0.3,
            max_expansions: 8,
            obstacles: &[obs],
            ..Default::default()
        };
        let got = nearest_clear_point(&mesh, p(0.5, 0.0), 1.0, &q_mask1)
            .unwrap()
            .expect("must cross portal into poly 2 (mask=1), ignoring poly 1 (mask=2)");
        assert_eq!(got.poly, 2);
        assert!(got.pos.x <= -0.199, "pos={:?}", got.pos);
        assert!(obs.push_out_xz(got.pos, 0.3).is_none());
    }

    #[test]
    fn three_obstacles_zero_radius_and_non_orthonormal_box_and_elevated_dist_sq() {
        let mesh = flat_quad(6.0);
        let rot30 = Quat::from_xyzw(0.0, 0.258_819_04, 0.0, 0.965_925_8);
        let rot60 = Quat::from_xyzw(0.0, 0.5, 0.0, 0.866_025_4);
        let o1 = box_obs(p(-0.5, -0.2), rot30, Vec3::new(0.6, 1.0, 0.3), true);
        let o2 = box_obs(p(0.5, -0.2), rot60, Vec3::new(0.5, 1.0, 0.4), true);
        let o3 = cyl(p(0.0, 0.6), 0.55, 1.0, true);

        let q1 = PathQuery {
            obstacles: &[o1, o2, o3],
            agent_radius: 0.25,
            ..Default::default()
        };
        let q2 = PathQuery {
            obstacles: &[o3, o1, o2],
            agent_radius: 0.25,
            ..Default::default()
        };
        // Elevated query point (y=0.6) verifies `dist_sq` is 3D distance to input `point`.
        let query_pt = Vec3::new(0.0, 0.6, 0.0);
        let r1 = nearest_clear_point(&mesh, query_pt, 2.0, &q1)
            .unwrap()
            .expect("must clear 3 overlapping obstacles");
        let r2 = nearest_clear_point(&mesh, query_pt, 2.0, &q2)
            .unwrap()
            .unwrap();
        assert_eq!(r1.pos.x.to_bits(), r2.pos.x.to_bits());
        assert_eq!(r1.pos.z.to_bits(), r2.pos.z.to_bits());
        assert_eq!(r1.dist_sq.to_bits(), r2.dist_sq.to_bits());
        let expected_d2 = r1.pos.distance_squared(query_pt);
        assert!(
            (r1.dist_sq - expected_d2).abs() <= 1e-5,
            "dist_sq={} expected={expected_d2}",
            r1.dist_sq
        );
        for o in [o1, o2, o3] {
            assert!(o.push_out_xz(r1.pos, 0.25).is_none());
        }
        let (p3, w3) = find_path_with_diagnostics(&mesh, p(0.0, 5.0), r1.pos, &q1).unwrap();
        assert_eq!(p3.status, PathStatus::Complete, "why={w3:?}");

        // Zero agent_radius against oriented box + manually sheared non-orthonormal box (single
        // and pairwise flat-side × cylinder).
        let sheared = ObstacleFootprint {
            center: Vec3::ZERO,
            kind: ObstacleShape::Box,
            half_extents: Vec3::new(0.4, 1.0, 0.4),
            axis_x: Vec3::new(1.0, 0.0, 0.35),
            axis_z: Vec3::new(0.25, 0.0, 1.0),
            bound_radius_xz: 2.0,
            min_y: -1.0,
            max_y: 1.0,
            blocks_path: true,
        };
        for rad in [0.0_f32, 0.3_f32] {
            let qs = PathQuery {
                obstacles: &[sheared],
                agent_radius: rad,
                ..Default::default()
            };
            let rs = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &qs)
                .unwrap()
                .expect("sheared box must clear");
            assert!(sheared.push_out_xz(rs.pos, rad).is_none());
            let (ps, ws) = find_path_with_diagnostics(&mesh, p(0.0, 5.0), rs.pos, &qs).unwrap();
            assert_eq!(ps.status, PathStatus::Complete, "why={ws:?}");
        }
        let c_pair = cyl(p(0.55, 0.2), 0.5, 1.0, true);
        let qsp = PathQuery {
            obstacles: &[sheared, c_pair],
            agent_radius: 0.15,
            ..Default::default()
        };
        let rsp = nearest_clear_point(&mesh, p(0.2, 0.1), 2.0, &qsp)
            .unwrap()
            .expect("sheared box flat side × cylinder must clear");
        assert!(sheared.push_out_xz(rsp.pos, 0.15).is_none());
        assert!(c_pair.push_out_xz(rsp.pos, 0.15).is_none());
        let (psp, wsp) = find_path_with_diagnostics(&mesh, p(0.0, 5.0), rsp.pos, &qsp).unwrap();
        assert_eq!(psp.status, PathStatus::Complete, "why={wsp:?}");
    }

    #[test]
    fn flat_diagonal_edge_resnap_never_returns_goal_obstructed() {
        // Exact IEEE-754 counterexample: off-mesh point projecting onto diagonal edge `b -> c`
        // of a flat triangle rounds 1 ULP outside `is_in_flat_poly_xz`, so `find_path`'s re-snap
        // shifts `z` down by 1 ULP into a grazing cylinder. Fast path MUST re-snap check!
        let mesh = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 1.0), p(3.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let point = p(1.5, 1.5);
        let obs = cyl(Vec3::new(1.2_f32, 0.0, 0.6_f32 - 0.5_f32), 0.5, 1.0, true);
        let q = PathQuery {
            obstacles: &[obs],
            agent_radius: 0.0,
            ..Default::default()
        };

        // Zero displacement must reject because re-snap lands strictly inside `obs`.
        assert_eq!(nearest_clear_point(&mesh, point, 0.0, &q).unwrap(), None);

        // Tiny positive displacement must find a point that `find_path_with_diagnostics` accepts.
        let res = nearest_clear_point(&mesh, point, 0.01, &q)
            .unwrap()
            .expect("must find clear edge point within 0.01 m");
        assert!(obs.push_out_xz(res.pos, 0.0).is_none());
        let (path, why) = find_path_with_diagnostics(&mesh, p(0.2, 0.2), res.pos, &q).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
        assert!(why.is_none());
    }

    #[test]
    fn post_snap_drift_polish_recovers_zero_hint_edge_projection() {
        // Regression for P1-2: `surf` on the diagonal edge `(0,1)-(3,0)` is itself unobstructed
        // (`first_blocker(surf) == None`), while `nearest_point(surf)` drifts 1 ULP into `obs`.
        // `try_accept_surface_point` must surface `AcceptOutcome::Blocked` so `eval_raw_on_poly`'s
        // 1-step polish recovers cleanly even when `hint == [0.0, 0.0]`.
        let mesh = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 1.0), p(3.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let obs = cyl(Vec3::new(1.2_f32, 0.0, 0.6_f32 - 0.5_f32), 0.5, 1.0, true);
        let q = PathQuery {
            obstacles: &[obs],
            agent_radius: 0.0,
            ..Default::default()
        };
        let base = nearest_point(&mesh, p(1.5, 1.5), q.max_vertical_snap, q.area_mask)
            .unwrap()
            .unwrap();
        // Verify precondition: `base.pos` itself is clear, but `nearest_point(base.pos)` drifts
        // into `obs`.
        assert!(obs.push_out_xz(base.pos, 0.0).is_none());
        let resnap = nearest_point(&mesh, base.pos, q.max_vertical_snap, q.area_mask)
            .unwrap()
            .unwrap();
        assert!(obs.push_out_xz(resnap.pos, 0.0).is_some());

        let (y_lo, y_hi, xz_bounds) = obs.conservative_bounds_f64(0.0).unwrap();
        let mut reachable_set = BTreeSet::new();
        reachable_set.insert(0);
        let mut search = ClearanceSearch {
            mesh: &mesh,
            point: p(1.5, 1.5),
            base,
            max_disp: 0.01,
            max_disp_sq: 1e-4,
            query: &q,
            reachable_polys: vec![0],
            reachable_set,
            active_obs: vec![ActiveClearanceObs {
                obs,
                key: obstacle_canonical_key(&obs),
                y_lo: y_lo - 1e-3,
                y_hi: y_hi + 1e-3,
                xz_bounds,
                dist_sq_to_base: 0.0,
            }],
            best: None,
        };
        assert!(search.first_blocker(base.pos).is_none());
        assert!(matches!(
            search.try_accept_surface_point(base.pos).unwrap(),
            AcceptOutcome::Blocked { .. }
        ));
        assert!(
            search.eval_raw_on_poly(0, base.pos.x, base.pos.z).unwrap(),
            "1-step polish must recover from post-snap drift when surf itself is clear"
        );
        let best = search.best.expect("polished candidate recorded").nav;
        assert!(obs.push_out_xz(best.pos, 0.0).is_none());
        let (path, why) = find_path_with_diagnostics(&mesh, p(0.2, 0.2), best.pos, &q).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");

        // Large-coordinate P1-1 regression at `|x|, |z| >= 32_768.0` where `ulp = 0.00390625 m > 1e-3`:
        // verify 1-ULP post-snap drift with `depth > 1e-3` is still polished cleanly.
        let big = 32_768.0_f32;
        let big_mesh = NavMesh::from_polys(
            vec![p(big, big), p(big, big + 10.0), p(big + 30.0, big)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let mut found_large_drift = false;
        for step in 1..40 {
            let probe = p(big + (step as f32) * 0.7 + 10.0, big + 12.0);
            let b = nearest_point(&big_mesh, probe, 2.0, u32::MAX)
                .unwrap()
                .unwrap();
            let r = nearest_point(&big_mesh, b.pos, 2.0, u32::MAX)
                .unwrap()
                .unwrap();
            let dz = b.pos.z - r.pos.z;
            if dz > 1e-3 {
                let big_obs = box_obs(
                    p(b.pos.x, b.pos.z - 1.0),
                    Quat::IDENTITY,
                    Vec3::new(1.0, 1.0, 1.0),
                    true,
                );
                if big_obs.push_out_xz(b.pos, 0.0).is_none()
                    && let Some((_, d)) = big_obs.push_out_xz(r.pos, 0.0)
                    && d > 1e-3
                {
                    let q_big = PathQuery {
                        obstacles: &[big_obs],
                        agent_radius: 0.0,
                        ..Default::default()
                    };
                    let (y_lo_b, y_hi_b, xz_b) = big_obs.conservative_bounds_f64(0.0).unwrap();
                    let mut rset = BTreeSet::new();
                    rset.insert(0);
                    let mut s_big = ClearanceSearch {
                        mesh: &big_mesh,
                        point: probe,
                        base: b,
                        max_disp: 0.1,
                        max_disp_sq: 0.01,
                        query: &q_big,
                        reachable_polys: vec![0],
                        reachable_set: rset,
                        active_obs: vec![ActiveClearanceObs {
                            obs: big_obs,
                            key: obstacle_canonical_key(&big_obs),
                            y_lo: y_lo_b - 1e-3,
                            y_hi: y_hi_b + 1e-3,
                            xz_bounds: xz_b,
                            dist_sq_to_base: 0.0,
                        }],
                        best: None,
                    };
                    assert!(s_big.first_blocker(b.pos).is_none());
                    assert!(matches!(
                        s_big.try_accept_surface_point(b.pos).unwrap(),
                        AcceptOutcome::Blocked { depth, .. } if depth > 1e-3
                    ));
                    assert!(
                        s_big.eval_raw_on_poly(0, b.pos.x, b.pos.z).unwrap(),
                        "ULP-scaled polish must recover when depth={d} > 1e-3 at x={big}"
                    );
                    let got = s_big.best.expect("polished large-coord candidate").nav;
                    assert!(big_obs.push_out_xz(got.pos, 0.0).is_none());
                    let (pb, wb) = find_path_with_diagnostics(
                        &big_mesh,
                        p(big + 1.0, big + 1.0),
                        got.pos,
                        &q_big,
                    )
                    .unwrap();
                    assert_eq!(pb.status, PathStatus::Complete, "why={wb:?}");
                    found_large_drift = true;
                    break;
                }
            }
        }
        assert!(
            found_large_drift,
            "expected to exercise >1 mm post-snap drift at x={big}"
        );
    }

    #[test]
    fn acute_near_tangent_circle_cusp_and_rotated_cusp_resolve_cleanly() {
        let mesh = flat_quad(20.0);

        // Axis-aligned near-tangent cusp: `R = 5.0` vs `5.0.next_up()` needs O(sqrt(R * ulp))
        // (~0.00218 m >> 256 * ulp) transverse travel; exact column-exit resolves to 1-ULP optimum.
        let c1 = cyl(p(1.0, 0.0), 5.0, 1.0, true);
        let c2 = cyl(p(11.0, 0.0), 5.0_f32.next_up(), 1.0, true);
        let q = PathQuery {
            obstacles: &[c1, c2],
            agent_radius: 0.0,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, p(6.0, 0.0), 0.0, &q).unwrap(),
            None
        );
        let res = nearest_clear_point(&mesh, p(6.0, 0.0), 0.01, &q)
            .unwrap()
            .expect("acute cusp must resolve well inside 0.01 m");
        assert!(res.pos.z.abs() <= 0.0022, "pos={:?}", res.pos);
        assert!(c1.push_out_xz(res.pos, 0.0).is_none());
        assert!(c2.push_out_xz(res.pos, 0.0).is_none());
        let (path, why) = find_path_with_diagnostics(&mesh, p(6.0, -5.0), res.pos, &q).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
        assert!(why.is_none());

        // 45-degree rotated near-tangent cusps at `(6.0, 0.0)`, exact origin `(0.0, 0.0)`, and
        // near-origin `(1e-4, -1e-4)` — verifies geometric doubling never collapses near zero.
        let s = 5.0 * std::f32::consts::FRAC_1_SQRT_2;
        for center in [p(6.0, 0.0), Vec3::ZERO, p(1e-4, -1e-4)] {
            let r1 = cyl(p(center.x - s, center.z - s), 5.0, 1.0, true);
            let r2 = cyl(p(center.x + s, center.z + s), 5.0_f32.next_up(), 1.0, true);
            let qr = PathQuery {
                obstacles: &[r1, r2],
                agent_radius: 0.0,
                ..Default::default()
            };
            assert_eq!(
                nearest_clear_point(&mesh, center, 0.0, &qr).unwrap(),
                None,
                "center={center:?} must start obstructed"
            );
            let res_r = nearest_clear_point(&mesh, center, 0.01, &qr)
                .unwrap()
                .expect("rotated acute cusp must resolve cleanly within 0.01 m");
            let disp = dmath::hypot(res_r.pos.x - center.x, res_r.pos.z - center.z) as f64;
            assert!(
                disp <= 0.0035,
                "center={center:?} disp={disp} pos={:?} should stay near optimal ~0.0022 m",
                res_r.pos
            );
            assert!(r1.push_out_xz(res_r.pos, 0.0).is_none());
            assert!(r2.push_out_xz(res_r.pos, 0.0).is_none());
            let (pr, wr) = find_path_with_diagnostics(
                &mesh,
                p(center.x - 5.0, center.z + 5.0),
                res_r.pos,
                &qr,
            )
            .unwrap();
            assert_eq!(pr.status, PathStatus::Complete, "why={wr:?}");
        }
    }

    #[test]
    fn externally_tangent_rotated_box_and_cylinder_and_box_box_intersections() {
        let mesh = flat_quad(10.0);

        // Exact dyadic externally tangent axis-aligned box face (`x = 0.0`, `ns = (+1, 0)`) ×
        // cylinder (`(1.0, 0.0)`, `r = 1.0.next_up()`): guaranteed obstructed at origin, escapes
        // tangentially along ±Z within ~0.0005 m.
        let b_exact = box_obs(p(-1.0, 0.0), Quat::IDENTITY, Vec3::new(1.0, 1.0, 2.0), true);
        let c_exact = cyl(p(1.0, 0.0), 1.0_f32.next_up(), 1.0, true);
        let qe = PathQuery {
            obstacles: &[b_exact, c_exact],
            agent_radius: 0.0,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 0.0, &qe).unwrap(),
            None
        );
        let re = nearest_clear_point(&mesh, Vec3::ZERO, 0.005, &qe)
            .unwrap()
            .expect("dyadic externally tangent box×cylinder must escape tangentially");
        assert!(
            dmath::hypot(re.pos.x, re.pos.z) <= 0.001,
            "pos={:?}",
            re.pos
        );
        assert!(b_exact.push_out_xz(re.pos, 0.0).is_none());
        assert!(c_exact.push_out_xz(re.pos, 0.0).is_none());
        let (pe, we) = find_path_with_diagnostics(&mesh, p(0.0, 4.0), re.pos, &qe).unwrap();
        assert_eq!(pe.status, PathStatus::Complete, "why={we:?}");

        // Externally tangent 45°-rotated box side × cylinder:
        // Rotating by +45 deg around +Y maps +axis_z -> (+inv_s2, 0, +inv_s2) and
        // +axis_x -> (+inv_s2, 0, -inv_s2). With center (-inv_s2, -inv_s2) and half_extents
        // (2.0, 1.0, 1.0), the +axis_z face passes through (0, 0) facing (+inv_s2, +inv_s2).
        let rot45 = Quat::from_xyzw(0.0, 0.382_683_43, 0.0, 0.923_879_5);
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let b_tan = box_obs(p(-inv_s2, -inv_s2), rot45, Vec3::new(2.0, 1.0, 1.0), true);
        let c_tan = cyl(p(inv_s2, inv_s2), 1.0_f32.next_up(), 1.0, true);
        let qt = PathQuery {
            obstacles: &[b_tan, c_tan],
            agent_radius: 0.0,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 0.0, &qt).unwrap(),
            None
        );
        let rt = nearest_clear_point(&mesh, Vec3::ZERO, 0.01, &qt)
            .unwrap()
            .expect("externally tangent rotated box×cylinder must escape tangentially");
        assert!(
            dmath::hypot(rt.pos.x, rt.pos.z) <= 0.002,
            "pos={:?}",
            rt.pos
        );
        assert!(b_tan.push_out_xz(rt.pos, 0.0).is_none());
        assert!(c_tan.push_out_xz(rt.pos, 0.0).is_none());
        let (pt, wt) = find_path_with_diagnostics(&mesh, p(-4.0, 4.0), rt.pos, &qt).unwrap();
        assert_eq!(pt.status, PathStatus::Complete, "why={wt:?}");

        // Rotated box × rotated box pairwise intersection + permutation invariance.
        let rot25 = Quat::from_xyzw(0.0, 0.216_439_62, 0.0, 0.976_296);
        let rot55 = Quat::from_xyzw(0.0, 0.461_748_6, 0.0, 0.887_010_8);
        let bx1 = box_obs(p(-0.65, 0.0), rot25, Vec3::new(0.6, 1.0, 0.5), true);
        let bx2 = box_obs(p(0.65, 0.0), rot55, Vec3::new(0.6, 1.0, 0.5), true);
        let qb1 = PathQuery {
            obstacles: &[bx1, bx2],
            agent_radius: 0.3,
            ..Default::default()
        };
        let qb2 = PathQuery {
            obstacles: &[bx2, bx1],
            agent_radius: 0.3,
            ..Default::default()
        };
        let rb1 = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &qb1)
            .unwrap()
            .expect("rotated box×box must clear");
        let rb2 = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &qb2)
            .unwrap()
            .unwrap();
        assert_eq!(rb1.pos.x.to_bits(), rb2.pos.x.to_bits());
        assert_eq!(rb1.pos.z.to_bits(), rb2.pos.z.to_bits());
        assert!(bx1.push_out_xz(rb1.pos, 0.3).is_none());
        assert!(bx2.push_out_xz(rb1.pos, 0.3).is_none());
        let (pb, wb) = find_path_with_diagnostics(&mesh, p(0.0, 5.0), rb1.pos, &qb1).unwrap();
        assert_eq!(pb.status, PathStatus::Complete, "why={wb:?}");
    }

    #[test]
    fn sloped_contour_externally_tangent_cylinder_box_and_diagonal_ramp() {
        // Exact dyadic P0-1 regression: closed-inclusive vertical band `y <= 1.0` on ramp `y = x`
        // meets an externally tangent obstacle at `x = 1.0` (`dt == 0.0`, `ns_dot_nc == -1.0`).
        // The uphill halfspace bias `y_hint` MUST be preserved so the exit clears both obstacles.
        let ramp = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(4.0, 4.0, 2.0),
                Vec3::new(4.0, 4.0, -2.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let low_block = cyl(Vec3::new(2.0, 0.0, 0.0), 10.0, 0.5, true); // closed band [-1.0, 1.0]

        // 1. Exact externally tangent cylinder (`R_inflated = 0.5`, center `(1.5, 1.0, 0.0)`).
        let tall_post = cyl(Vec3::new(1.5, 1.0, 0.0), 0.25, 2.0, true);
        let qc = PathQuery {
            obstacles: &[low_block, tall_post],
            agent_radius: 0.25,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 0.0, &qc).unwrap(),
            None
        );
        let rc = nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 0.8, &qc)
            .unwrap()
            .expect("sloped contour × externally tangent cylinder must clear");
        let dc = dmath::hypot(rc.pos.x - 0.5, rc.pos.z);
        assert!(dc <= 0.501, "pos={:?} dist_xz={dc}", rc.pos);
        assert!(rc.pos.y > 1.0, "must exit strictly uphill: {:?}", rc.pos);
        assert!(low_block.push_out_xz(rc.pos, 0.25).is_none());
        assert!(tall_post.push_out_xz(rc.pos, 0.25).is_none());
        let (pc, wc) =
            find_path_with_diagnostics(&ramp, Vec3::new(3.5, 3.5, 1.5), rc.pos, &qc).unwrap();
        assert_eq!(pc.status, PathStatus::Complete, "why={wc:?}");

        // 2. Exact externally tangent / collinear box for both `agent_radius = 0.25` (rounded
        //    corner tangent) and `agent_radius = 0.0` (exact collinear face on `x = 1.0`).
        let tall_box_r = box_obs(
            Vec3::new(1.5, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.25, 2.0, 0.25),
            true,
        );
        let qbr = PathQuery {
            obstacles: &[low_block, tall_box_r],
            agent_radius: 0.25,
            ..Default::default()
        };
        let rbr = nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 0.8, &qbr)
            .unwrap()
            .expect("sloped contour × rounded box corner tangent must clear");
        assert!(
            dmath::hypot(rbr.pos.x - 0.5, rbr.pos.z) <= 0.56,
            "pos={:?}",
            rbr.pos
        );
        assert!(low_block.push_out_xz(rbr.pos, 0.25).is_none());
        assert!(tall_box_r.push_out_xz(rbr.pos, 0.25).is_none());
        let (pbr, wbr) =
            find_path_with_diagnostics(&ramp, Vec3::new(1.0005, 1.0005, -1.5), rbr.pos, &qbr)
                .unwrap();
        assert_eq!(pbr.status, PathStatus::Complete, "why={wbr:?}");

        let tall_box_0 = box_obs(
            Vec3::new(1.5, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.5, 2.0, 0.25),
            true,
        );
        let qb0 = PathQuery {
            obstacles: &[low_block, tall_box_0],
            agent_radius: 0.0,
            ..Default::default()
        };
        let rb0 = nearest_clear_point(&ramp, Vec3::new(0.5, 0.5, 0.0), 0.8, &qb0)
            .unwrap()
            .expect("sloped contour × collinear zero-radius box face must clear");
        assert!(
            dmath::hypot(rb0.pos.x - 0.5, rb0.pos.z) <= 0.56,
            "pos={:?}",
            rb0.pos
        );
        assert!(low_block.push_out_xz(rb0.pos, 0.0).is_none());
        assert!(tall_box_0.push_out_xz(rb0.pos, 0.0).is_none());
        let (pb0, wb0) =
            find_path_with_diagnostics(&ramp, Vec3::new(1.0005, 1.0005, -1.5), rb0.pos, &qb0)
                .unwrap();
        assert_eq!(pb0.status, PathStatus::Complete, "why={wb0:?}");

        // 3. Diagonal ramp `y = x + z`: contour `x + z = 1.0` externally tangent to cylinder at
        //    `(0.5, 1.0, 0.5)`.
        let diag_ramp = NavMesh::from_polys(
            vec![
                Vec3::new(-2.0, -4.0, -2.0),
                Vec3::new(-2.0, 0.0, 2.0),
                Vec3::new(2.0, 4.0, 2.0),
                Vec3::new(2.0, 0.0, -2.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let diag_post = cyl(
            Vec3::new(0.5 + 0.5 * inv_s2, 1.0, 0.5 + 0.5 * inv_s2),
            0.25,
            2.0,
            true,
        );
        let qd = PathQuery {
            obstacles: &[low_block, diag_post],
            agent_radius: 0.25,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&diag_ramp, Vec3::new(0.25, 0.5, 0.25), 0.0, &qd).unwrap(),
            None
        );
        let rd = nearest_clear_point(&diag_ramp, Vec3::new(0.25, 0.5, 0.25), 0.6, &qd)
            .unwrap()
            .expect("diagonal ramp contour × externally tangent cylinder must clear");
        let dd = dmath::hypot(rd.pos.x - 0.25, rd.pos.z - 0.25);
        assert!(dd <= 0.37, "pos={:?} dist_xz={dd}", rd.pos);
        assert!(low_block.push_out_xz(rd.pos, 0.25).is_none());
        assert!(diag_post.push_out_xz(rd.pos, 0.25).is_none());
        let (pd, wd) =
            find_path_with_diagnostics(&diag_ramp, Vec3::new(1.5, 3.0, 1.5), rd.pos, &qd).unwrap();
        assert_eq!(pd.status, PathStatus::Complete, "why={wd:?}");

        // 4. P1-2 regression: sheared/non-orthonormal box (`n_circles == 0`) collinear with
        //    vertical-band exit contour at `x = 16.0` (`y_ulp = 1.907e-6`, `ddx^2 = 3.64e-12 > 1e-12`)
        //    on 1:1 ramp `y = x`.
        let ramp16 = NavMesh::from_polys(
            vec![
                Vec3::new(14.0, 14.0, -2.0),
                Vec3::new(14.0, 14.0, 2.0),
                Vec3::new(18.0, 18.0, 2.0),
                Vec3::new(18.0, 18.0, -2.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let low16 = cyl(Vec3::new(16.0, 15.0, 0.0), 10.0, 0.5, true); // closed band [14.0, 16.0]
        let sheared16 = ObstacleFootprint {
            center: Vec3::new(16.5, 16.0, 0.0),
            kind: ObstacleShape::Box,
            half_extents: Vec3::new(0.25, 2.0, 0.25),
            axis_x: Vec3::new(1.0, 0.0, 0.0),
            axis_z: Vec3::new(0.0, 0.0, 1.2),
            bound_radius_xz: 2.0,
            min_y: 14.0,
            max_y: 18.0,
            blocks_path: true,
        };
        let q16 = PathQuery {
            obstacles: &[low16, sheared16],
            agent_radius: 0.25,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&ramp16, Vec3::new(15.5, 15.5, 0.0), 0.0, &q16).unwrap(),
            None
        );
        let r16 = nearest_clear_point(&ramp16, Vec3::new(15.5, 15.5, 0.0), 0.8, &q16)
            .unwrap()
            .expect("x=16 sheared box collinear with ramp contour must clear");
        let d16 = dmath::hypot(r16.pos.x - 15.5, r16.pos.z);
        assert!(d16 <= 0.56, "pos={:?} dist_xz={d16}", r16.pos);
        assert!(r16.pos.y > 16.0, "must exit uphill: {:?}", r16.pos);
        assert!(low16.push_out_xz(r16.pos, 0.25).is_none());
        assert!(sheared16.push_out_xz(r16.pos, 0.25).is_none());
        let (p16, w16) =
            find_path_with_diagnostics(&ramp16, Vec3::new(16.001, 16.001, -1.5), r16.pos, &q16)
                .unwrap();
        assert_eq!(p16.status, PathStatus::Complete, "why={w16:?}");

        // 5. P1-2 shallow 1:10 ramp (`y = 0.1 * x`, `x in [8.0, 12.0]`, contour at `x = 10.0` where
        //    `y_ulp / grad_mag = 1.192e-6`, `ddx^2 = 1.42e-12 > 1e-12`).
        let shallow = NavMesh::from_polys(
            vec![
                Vec3::new(8.0, 0.8, -2.0),
                Vec3::new(8.0, 0.8, 2.0),
                Vec3::new(12.0, 1.2, 2.0),
                Vec3::new(12.0, 1.2, -2.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let low10 = cyl(Vec3::new(10.0, 0.0, 0.0), 10.0, 0.5, true); // closed band [-1.0, 1.0]
        let sheared10 = ObstacleFootprint {
            center: Vec3::new(10.5, 1.0, 0.0),
            kind: ObstacleShape::Box,
            half_extents: Vec3::new(0.25, 2.0, 0.25),
            axis_x: Vec3::new(1.0, 0.0, 0.0),
            axis_z: Vec3::new(0.0, 0.0, 1.2),
            bound_radius_xz: 2.0,
            min_y: -1.0,
            max_y: 3.0,
            blocks_path: true,
        };
        let q10 = PathQuery {
            obstacles: &[low10, sheared10],
            agent_radius: 0.25,
            ..Default::default()
        };
        let r10 = nearest_clear_point(&shallow, Vec3::new(9.5, 0.95, 0.0), 0.8, &q10)
            .unwrap()
            .expect("shallow 1:10 ramp sheared box collinear contour must clear");
        let d10 = dmath::hypot(r10.pos.x - 9.5, r10.pos.z);
        assert!(d10 <= 0.56, "pos={:?} dist_xz={d10}", r10.pos);
        assert!(r10.pos.y > 1.0, "must exit uphill: {:?}", r10.pos);
        assert!(low10.push_out_xz(r10.pos, 0.25).is_none());
        assert!(sheared10.push_out_xz(r10.pos, 0.25).is_none());
        let (p10, w10) =
            find_path_with_diagnostics(&shallow, Vec3::new(10.01, 1.001, -1.5), r10.pos, &q10)
                .unwrap();
        assert_eq!(p10.status, PathStatus::Complete, "why={w10:?}");
    }

    #[test]
    fn connected_two_deck_hovering_obstacles_do_not_evict_floor_pairs() {
        // Non-vacuous P1-3 regression: lower deck (`y = 0`, `x in [-4, 0.9]`) connects via a ramp
        // (`x in [0.9, 1.9]`, `y: 0 -> 8`) inside `max_displacement = 1.0`, so `reach_max_y = 8.0`
        // pulls all 96 hovering upper-deck obstacles (`d2_xz == 0`) into `active_obs`. Every poly
        // edge and ramp point within `1.0 m` is blocked by `f1`/`f2`, so ONLY the pairwise
        // intersection `(0.3 - sqrt(0.9), 0.0) ≈ (-0.6487, 0.0)` clears within `1.0 m`.
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(0.9, 0.0, 4.0),
                Vec3::new(0.9, 0.0, -4.0),
                Vec3::new(1.9, 8.0, 4.0),
                Vec3::new(1.9, 8.0, -4.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // lower deck y = 0
                PolyInput::new(vec![3, 2, 4, 5]), // connected ramp y = 0 -> 8
            ],
        )
        .unwrap();

        let mut obs = Vec::with_capacity(98);
        // 96 hovering obstacles at y = 8 directly above base (0, 0, 0) (`d2_xz == 0`).
        for k in 0..96 {
            obs.push(cyl(
                Vec3::new(0.0, 8.0, (k as f32) * 0.002),
                0.25,
                0.4,
                true,
            ));
        }
        // Floor two-post pair (`R = 1.05` at `(0.3, 0, ±0.45)`) whose sole clear exit within
        // `max_displacement = 1.0 m` is their exact pairwise intersection `(-0.6487, 0.0)`.
        let f1 = cyl(Vec3::new(0.3, 0.0, -0.45), 0.75, 0.5, true);
        let f2 = cyl(Vec3::new(0.3, 0.0, 0.45), 0.75, 0.5, true);
        obs.push(f1);
        obs.push(f2);

        let mut obs_rev = obs.clone();
        obs_rev.reverse();
        let q1 = PathQuery {
            obstacles: &obs,
            agent_radius: 0.3,
            ..Default::default()
        };
        let q2 = PathQuery {
            obstacles: &obs_rev,
            agent_radius: 0.3,
            ..Default::default()
        };
        let r1 = nearest_clear_point(&mesh, Vec3::ZERO, 1.0, &q1)
            .unwrap()
            .expect("hovering upper-deck obstacles must not evict floor pair");
        let r2 = nearest_clear_point(&mesh, Vec3::ZERO, 1.0, &q2)
            .unwrap()
            .unwrap();
        assert_eq!(r1.pos.x.to_bits(), r2.pos.x.to_bits());
        assert_eq!(r1.pos.y.to_bits(), r2.pos.y.to_bits());
        assert_eq!(r1.pos.z.to_bits(), r2.pos.z.to_bits());
        assert_eq!(r1.poly, 0);
        let expected_x = 0.3_f32 - 0.9_f32.sqrt();
        assert!(
            (r1.pos.x - expected_x).abs() <= 1e-3 && r1.pos.z.abs() <= 1e-3,
            "expected pairwise intersection ({expected_x}, 0.0), got {:?}",
            r1.pos
        );
        assert!(f1.push_out_xz(r1.pos, 0.3).is_none());
        assert!(f2.push_out_xz(r1.pos, 0.3).is_none());
        let (path, why) = find_path_with_diagnostics(&mesh, p(-3.0, 0.0), r1.pos, &q1).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
    }

    #[test]
    fn large_sloped_multi_poly_mesh_over_cap_is_bounded_and_invariant() {
        // Non-vacuous P1-4 regression: 16x16 = 256 connected sloped quads (`y = 0.5 * x + 4.0`)
        // with 120 broad, thin, height-staggered obstacles so `MAX_EDGE_OBS_CHECKS`,
        // `MAX_CONTOUR_SLICES`, and `MAX_CONTOUR_CHECKS` ALL actually saturate at 4096 while
        // staying fast, clear, and bit-exact under obstacle permutation.
        let nx = 16usize;
        let nz = 16usize;
        let mut verts = Vec::with_capacity((nx + 1) * (nz + 1));
        for iz in 0..=nz {
            for ix in 0..=nx {
                let x = (ix as f32) - 8.0;
                let z = (iz as f32) - 8.0;
                verts.push(Vec3::new(x, 0.5 * x + 4.0, z));
            }
        }
        let mut polys = Vec::with_capacity(nx * nz);
        for iz in 0..nz {
            for ix in 0..nx {
                let v00 = (iz * (nx + 1) + ix) as u32;
                let v10 = v00 + 1;
                let v01 = ((iz + 1) * (nx + 1) + ix) as u32;
                let v11 = v01 + 1;
                polys.push(PolyInput::new(vec![v00, v01, v11, v10]));
            }
        }
        let mesh = NavMesh::from_polys(verts, &polys).unwrap();

        let mut obs = Vec::with_capacity(120);
        for k in 0..120 {
            let gx = ((k % 12) as f32 - 5.5) * 0.35;
            let gz = ((k / 12) as f32 - 4.5) * 0.35;
            // Thin `half_h = 0.1` (`y_hi = cy + 0.6`) with broad `r = 4.2` staggered so upper
            // exit contours slice across hundreds of sloped triangles and saturate all 3 caps.
            let cy = 0.5 * gx + 3.45 + ((k % 5) as f32 - 2.0) * 0.2;
            obs.push(cyl(Vec3::new(gx, cy, gz), 4.2, 0.1, true));
        }
        let mut obs_rev = obs.clone();
        obs_rev.reverse();

        let q1 = PathQuery {
            obstacles: &obs,
            agent_radius: 0.2,
            ..Default::default()
        };
        let q2 = PathQuery {
            obstacles: &obs_rev,
            agent_radius: 0.2,
            ..Default::default()
        };
        let mut s1 = ClearanceStats::default();
        let r1 = nearest_clear_point_impl(&mesh, Vec3::new(0.0, 4.0, 0.0), 7.5, &q1, &mut s1)
            .unwrap()
            .expect("256-poly sloped grid with 120 obstacles must resolve within caps");
        let mut s2 = ClearanceStats::default();
        let r2 = nearest_clear_point_impl(&mesh, Vec3::new(0.0, 4.0, 0.0), 7.5, &q2, &mut s2)
            .unwrap()
            .unwrap();
        assert_eq!(s1.edge_obs_checks, MAX_EDGE_OBS_CHECKS);
        assert_eq!(s1.contour_slices, MAX_CONTOUR_SLICES);
        assert_eq!(s1.contour_checks, MAX_CONTOUR_CHECKS);
        assert_eq!(s2.edge_obs_checks, MAX_EDGE_OBS_CHECKS);
        assert_eq!(s2.contour_slices, MAX_CONTOUR_SLICES);
        assert_eq!(s2.contour_checks, MAX_CONTOUR_CHECKS);
        assert_eq!(r1.pos.x.to_bits(), r2.pos.x.to_bits());
        assert_eq!(r1.pos.y.to_bits(), r2.pos.y.to_bits());
        assert_eq!(r1.pos.z.to_bits(), r2.pos.z.to_bits());
        for o in &obs {
            assert!(o.push_out_xz(r1.pos, 0.2).is_none());
        }
        let (path, why) =
            find_path_with_diagnostics(&mesh, Vec3::new(-7.5, 0.25, -7.5), r1.pos, &q1).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
    }

    #[test]
    fn stepped_seam_neighbor_at_max_nav_coord_never_culls_blocking_obstacle() {
        // Exact P0-1 regression at `MAX_NAV_COORD = 100_000.0`:
        // `poly 0` (`y = 0.0`) shares a stepped portal with `poly 1` (`y = -0.0019`).
        // With `max_expansions = 1`, `reachable_polys = [0]`, yet `nearest_point` snaps onto
        // `poly 1` within `seam_tol = 4 * ulp^2`. `obs_bot` (`y_hi = -0.0015`) must NOT be culled
        // from `active_obs`, preventing a debug_assert panic / release `GoalObstructed`.
        let verts = vec![
            Vec3::new(99_998.0, 0.0, 0.0),
            Vec3::new(99_998.0, 0.0, 2.0),
            Vec3::new(100_000.0, 0.0, 2.0),
            Vec3::new(99_998.0, -0.0019, 0.0),
            Vec3::new(100_000.0, -0.0019, 2.0),
            Vec3::new(100_000.0, -0.0019, 0.0),
        ];
        let specs = vec![
            RawPolySpec {
                verts: vec![0, 1, 2],
                neighbors: vec![None, None, Some(1)],
                area_mask: 1,
                cost_mul: 1.0,
            },
            RawPolySpec {
                verts: vec![3, 4, 5],
                neighbors: vec![Some(0), None, None],
                area_mask: 1,
                cost_mul: 1.0,
            },
        ];
        let mesh = NavMesh::from_raw_parts(verts, specs, 1).unwrap();
        let x_far = 99_999.0_f32 + 1.0_f32 / 64.0_f32;
        let z_obs2 = 1.0_f32 / 128.0_f32;
        let z_bot = 1.0_f32 + 3.0_f32 / 256.0_f32;
        let obs_top = cyl(Vec3::new(x_far, 0.75, 1.02), 0.005, 0.25, true);
        let obs_2 = cyl(Vec3::new(x_far, 0.75, z_obs2), 1.0, 0.25, true);
        let obs_bot = cyl(Vec3::new(x_far, -1.0015, z_bot), 1.0, 0.5, true);
        let q = PathQuery {
            obstacles: &[obs_top, obs_2, obs_bot],
            agent_radius: 0.0,
            max_expansions: 1,
            ..Default::default()
        };
        let res = nearest_clear_point(&mesh, Vec3::new(x_far, 0.0, 1.02), 0.015, &q)
            .expect("must not error or panic on stepped seam at MAX_NAV_COORD");
        if let Some(np) = res {
            for o in [obs_top, obs_2, obs_bot] {
                assert!(
                    o.push_out_xz(np.pos, 0.0).is_none(),
                    "returned point {:?} obstructed by {:?}",
                    np.pos,
                    o
                );
            }
            let (_path, why) =
                find_path_with_diagnostics(&mesh, Vec3::new(99_998.2, 0.0, 1.8), np.pos, &q)
                    .unwrap();
            assert!(
                !matches!(why, Some(crate::UnreachableReason::GoalObstructed { .. })),
                "must never trigger GoalObstructed: why={why:?}"
            );
        }
    }

    #[test]
    fn sheared_zero_extent_box_negative_quadrant_and_tiny_origin_disp() {
        let mesh = flat_quad(5.0);

        // P2-1 regression: non-orthonormal zero-extent box (`hx == 0, hz == 0`) with query in
        // negative quadrant `(-0.05, -0.05)` must push outward cleanly without turning inward.
        let sheared_pt = ObstacleFootprint {
            center: Vec3::ZERO,
            kind: ObstacleShape::Box,
            half_extents: Vec3::new(0.0, 1.0, 0.0),
            axis_x: Vec3::new(1.0, 0.0, 0.35),
            axis_z: Vec3::new(0.25, 0.0, 1.0),
            bound_radius_xz: 2.0,
            min_y: -1.0,
            max_y: 1.0,
            blocks_path: true,
        };
        let qs = PathQuery {
            obstacles: &[sheared_pt],
            agent_radius: 0.4,
            ..Default::default()
        };
        let rs = nearest_clear_point(&mesh, p(-0.05, -0.05), 1.0, &qs)
            .unwrap()
            .expect("zero-extent sheared box negative quadrant must clear");
        assert!(
            rs.pos.x < 0.0 && rs.pos.z < 0.0,
            "must exit negative quadrant: {:?}",
            rs.pos
        );
        assert!(sheared_pt.push_out_xz(rs.pos, 0.4).is_none());
        let (ps, ws) = find_path_with_diagnostics(&mesh, p(-3.0, -3.0), rs.pos, &qs).unwrap();
        assert_eq!(ps.status, PathStatus::Complete, "why={ws:?}");

        // P2-3 regression: tiny sub-1e-8 `max_displacement` at exact origin `(0, 0)`.
        let tiny_cyl = cyl(Vec3::ZERO, 1e-11, 1.0, true);
        let qt = PathQuery {
            obstacles: &[tiny_cyl],
            agent_radius: 0.0,
            ..Default::default()
        };
        let rt = nearest_clear_point(&mesh, Vec3::ZERO, 1e-9, &qt)
            .unwrap()
            .expect("tiny origin obstacle must clear within 1e-9 m");
        assert!(dmath::hypot(rt.pos.x, rt.pos.z) <= 1e-9, "pos={:?}", rt.pos);
        assert!(tiny_cyl.push_out_xz(rt.pos, 0.0).is_none());
    }

    #[test]
    fn sloped_16_vert_poly_over_cap_obstacles_is_bounded_and_permutation_invariant() {
        // Convex 16-vertex sloped polygon (`y = 0.25 * x + 2.0`), radius 8 m.
        let mut verts = Vec::with_capacity(16);
        let step_rad = (2.0 * std::f32::consts::PI) / 16.0;
        for k in 0..16 {
            let ang = -(k as f32) * step_rad; // CCW from +Y
            let x = 8.0 * scrim_math::dmath::cos(ang);
            let z = 8.0 * scrim_math::dmath::sin(ang);
            let y = 0.25 * x + 2.0;
            verts.push(Vec3::new(x, y, z));
        }
        let mesh = NavMesh::from_polys(verts, &[PolyInput::new((0..16).collect())]).unwrap();

        // 120 overlapping obstacles (> MAX_PAIRWISE_OBS = 96) with mixed heights + singular boxes.
        let mut obs = Vec::with_capacity(120);
        for k in 0..116 {
            let gx = ((k % 10) as f32 - 4.5) * 0.35;
            let gz = ((k / 10) as f32 - 5.5) * 0.35;
            let cy = 1.6 + (k % 5) as f32 * 0.15;
            obs.push(cyl(Vec3::new(gx, cy, gz), 0.32, 0.4, true));
        }
        // Add singular/empty boxes that must not starve `pair_order` slots.
        for k in 0..4 {
            obs.push(ObstacleFootprint {
                center: Vec3::new(0.0, 2.0, k as f32 * 0.1),
                kind: ObstacleShape::Box,
                half_extents: Vec3::new(0.5, 1.0, 0.5),
                axis_x: Vec3::X,
                axis_z: Vec3::X, // singular det == 0
                bound_radius_xz: 1.0,
                min_y: 1.0,
                max_y: 3.0,
                blocks_path: true,
            });
        }
        let mut obs_rev = obs.clone();
        obs_rev.reverse();

        let q1 = PathQuery {
            obstacles: &obs,
            agent_radius: 0.2,
            ..Default::default()
        };
        let q2 = PathQuery {
            obstacles: &obs_rev,
            agent_radius: 0.2,
            ..Default::default()
        };
        let r1 = nearest_clear_point(&mesh, Vec3::new(0.0, 2.0, 0.0), 6.0, &q1)
            .unwrap()
            .expect("must clear dense 120-obstacle pile on sloped 16-gon");
        let r2 = nearest_clear_point(&mesh, Vec3::new(0.0, 2.0, 0.0), 6.0, &q2)
            .unwrap()
            .unwrap();
        assert_eq!(r1.pos.x.to_bits(), r2.pos.x.to_bits());
        assert_eq!(r1.pos.y.to_bits(), r2.pos.y.to_bits());
        assert_eq!(r1.pos.z.to_bits(), r2.pos.z.to_bits());
        assert_eq!(r1.poly, r2.poly);
        for o in &obs {
            assert!(o.push_out_xz(r1.pos, 0.2).is_none());
        }
        let (path, why) =
            find_path_with_diagnostics(&mesh, Vec3::new(-7.0, 0.25, 0.0), r1.pos, &q1).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
    }

    #[test]
    fn malformed_footprints_zero_extent_boxes_and_boundary_inputs() {
        let mesh = flat_quad(5.0);

        // Malformed obstacles (NaN center, negative half-extents, inverted min_y > max_y) are
        // ignored cleanly matching `find_path` / `push_out_xz`.
        let nan_obs = ObstacleFootprint {
            center: Vec3::new(f32::NAN, 0.0, 0.0),
            ..cyl(Vec3::ZERO, 1.0, 1.0, true)
        };
        let neg_ext = cyl(Vec3::ZERO, -0.5, 1.0, true);
        let inv_y = ObstacleFootprint {
            min_y: 2.0,
            max_y: -2.0,
            ..cyl(Vec3::ZERO, 1.0, 1.0, true)
        };
        let q_mal = PathQuery {
            obstacles: &[nan_obs, neg_ext, inv_y],
            agent_radius: 0.3,
            ..Default::default()
        };
        let got_mal = nearest_clear_point(&mesh, Vec3::new(-0.0, -0.0, -0.0), -0.0, &q_mal)
            .unwrap()
            .expect("malformed footprints must not block clear anchor");
        assert_eq!(got_mal.pos.x.to_bits(), 0.0_f32.to_bits());
        assert_eq!(got_mal.pos.y.to_bits(), 0.0_f32.to_bits());
        assert_eq!(got_mal.pos.z.to_bits(), 0.0_f32.to_bits());
        assert_eq!(got_mal.dist_sq.to_bits(), 0.0_f32.to_bits());

        // Zero-extent point box (`hx == 0, hz == 0, r > 0`) and thin-wall box (`hx == 0, hz > 0`).
        let pt_box = box_obs(Vec3::ZERO, Quat::IDENTITY, Vec3::new(0.0, 1.0, 0.0), true);
        let wall_box = box_obs(p(0.2, 0.0), Quat::IDENTITY, Vec3::new(0.0, 1.0, 1.5), true);
        let q_thin = PathQuery {
            obstacles: &[pt_box, wall_box],
            agent_radius: 0.3,
            ..Default::default()
        };
        let r_thin = nearest_clear_point(&mesh, Vec3::ZERO, f32::MAX, &q_thin)
            .unwrap()
            .expect("thin/point boxes with f32::MAX displacement must resolve without overflow");
        assert!(pt_box.push_out_xz(r_thin.pos, 0.3).is_none());
        assert!(wall_box.push_out_xz(r_thin.pos, 0.3).is_none());

        // Unsnappable point (exceeds max_vertical_snap) -> Ok(None).
        let q_snap = PathQuery {
            max_vertical_snap: 0.5,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::new(0.0, 5.0, 0.0), 1.0, &q_snap).unwrap(),
            None
        );

        // Exact MAX_NAV_COORD boundary query succeeds cleanly.
        let far = MAX_NAV_COORD - 2.0;
        let far_mesh = NavMesh::from_polys(
            vec![
                p(far - 2.0, -2.0),
                p(far - 2.0, 2.0),
                p(MAX_NAV_COORD, 2.0),
                p(MAX_NAV_COORD, -2.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let far_obs = cyl(p(MAX_NAV_COORD, 0.0), 0.5, 1.0, true);
        let q_far = PathQuery {
            obstacles: &[far_obs],
            agent_radius: 0.3,
            ..Default::default()
        };
        let r_far = nearest_clear_point(&far_mesh, p(MAX_NAV_COORD, 0.0), 1.5, &q_far)
            .unwrap()
            .expect("MAX_NAV_COORD boundary query must succeed");
        assert!(r_far.pos.x <= MAX_NAV_COORD);
        assert!(far_obs.push_out_xz(r_far.pos, 0.3).is_none());
    }

    #[test]
    fn validates_invalid_inputs_with_e_nav() {
        let mesh = flat_quad(5.0);
        let q = PathQuery::default();

        assert_eq!(
            nearest_clear_point(&mesh, Vec3::new(f32::NAN, 0.0, 0.0), 1.0, &q)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::new(MAX_NAV_COORD + 1.0, 0.0, 0.0), 1.0, &q)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, -0.1, &q)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, f32::NAN, &q)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, f32::INFINITY, &q)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        let bad_snap = PathQuery {
            max_vertical_snap: -1.0,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 1.0, &bad_snap)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        let bad_rad = PathQuery {
            agent_radius: f32::NAN,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 1.0, &bad_rad)
                .unwrap_err()
                .code,
            "E-NAV"
        );
        let bad_exp = PathQuery {
            max_expansions: 0,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 1.0, &bad_exp)
                .unwrap_err()
                .code,
            "E-NAV"
        );

        // Empty mesh & zero area_mask return Ok(None).
        assert_eq!(
            nearest_clear_point(&NavMesh::empty(), Vec3::ZERO, 1.0, &q).unwrap(),
            None
        );
        let zero_mask = PathQuery {
            area_mask: 0,
            ..Default::default()
        };
        assert_eq!(
            nearest_clear_point(&mesh, Vec3::ZERO, 1.0, &zero_mask).unwrap(),
            None
        );
    }
}
