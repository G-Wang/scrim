//! Deterministic `f64` flat-ended circular cylinder (and thin disk) collision
//! geometry, exact narrowphase solvers, and analytic ray intersection.
//!
//! A [`crate::ShapeKind::Cylinder`] is symmetric about its local `+Y` axis with
//! circular cross-section `radius` and flat end caps at `y = ±half_height`.
//! Unlike a capsule, its circular rims are sharp — preserving rim-pinch,
//! flat-face stacking, and edge-tipping lever arms for coins, pucks, and
//! thin props under [`crate::ANGULAR_PLUGIN`].
//!
//! All computations use pure IEEE-754 `f64` scalar arithmetic (`+`, `-`, `*`,
//! `/`, `sqrt`) and [`scrim_math::dmath`] min/max/clamp helpers for 4-way
//! cross-OS bit-exact determinism (`x86_64`, `arm64`, `macos-arm64`,
//! `windows-x86_64`).

use crate::angular::{
    add3, canon_f32, cross3, dot3, f64_to_v3, len3, quat_basis_columns, quat_inv_rotate_f64,
    quat_rotate_f64, quat_to_f64, scale3, sub3, v3_to_f64,
};
use crate::geometry::{Aabb3, ContactManifold};
use scrim_core::glam::{Quat, Vec3};
use scrim_math::dmath;

/// Minimum allowed `half_height` (`0.1 mm`) for [`crate::ShapeKind::Cylinder`] so
/// flat-ended disks always have strictly positive volume and anti-tunneling extent.
pub const MIN_CYLINDER_HALF_HEIGHT: f32 = 1e-4;

/// Exact 16-vertex regular unit circle coordinates (`k * pi / 8`) for symmetric
/// flat-cap polygon clipping without runtime transcendentals.
const COS_PI_8: f64 = 0.923_879_532_511_286_7;
const SIN_PI_8: f64 = 0.382_683_432_365_089_8;
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

const UNIT_CIRCLE_16: [(f64, f64); 16] = [
    (1.0, 0.0),
    (COS_PI_8, SIN_PI_8),
    (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    (SIN_PI_8, COS_PI_8),
    (0.0, 1.0),
    (-SIN_PI_8, COS_PI_8),
    (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    (-COS_PI_8, SIN_PI_8),
    (-1.0, 0.0),
    (-COS_PI_8, -SIN_PI_8),
    (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    (-SIN_PI_8, -COS_PI_8),
    (0.0, -1.0),
    (SIN_PI_8, -COS_PI_8),
    (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    (COS_PI_8, -SIN_PI_8),
];

#[inline]
fn try_norm3(v: [f64; 3]) -> Option<[f64; 3]> {
    let l2 = dot3(v, v);
    if l2 <= 1e-24 || !l2.is_finite() {
        return None;
    }
    let inv = 1.0 / l2.sqrt();
    let out = scale3(v, inv);
    (out[0].is_finite() && out[1].is_finite() && out[2].is_finite()).then_some(out)
}

#[inline]
fn canonical_toi(t: f32) -> f32 {
    if t == 0.0 { 0.0 } else { t }
}

/// Computes the exact tight world-space [`Aabb3`] of a flat-ended cylinder.
///
/// Precondition: `half_height >= 0.0` and `radius >= 0.0`.
pub(crate) fn cylinder_aabb(center: Vec3, half_height: f32, radius: f32, rotation: Quat) -> Aabb3 {
    let q = quat_to_f64(rotation);
    let [_, ay, _] = quat_basis_columns(q);
    let hh = f64::from(half_height);
    let r = f64::from(radius);
    let ext = [
        ay[0].abs() * hh + (ay[1] * ay[1] + ay[2] * ay[2]).sqrt() * r,
        ay[1].abs() * hh + (ay[0] * ay[0] + ay[2] * ay[2]).sqrt() * r,
        ay[2].abs() * hh + (ay[0] * ay[0] + ay[1] * ay[1]).sqrt() * r,
    ];
    let c = v3_to_f64(center);
    Aabb3 {
        min: f64_to_v3(sub3(c, ext)),
        max: f64_to_v3(add3(c, ext)),
    }
}

/// Computes the lowest world-space contact point on a flat-ended cylinder (`min y`, matching
/// [`cylinder_aabb`]'s `min.y` bit-for-bit).
///
/// Precondition: `half_height >= 0.0` and `radius >= 0.0`.
///
/// - When the cylinder axis is nearly vertical (`sin(tilt) <= 1e-3` and `2 * r * sin(tilt) <= 1e-4`),
///   projects `center` straight down onto the bottom flat cap (exact `(center.x, center.z)` when
///   `hh * sin(tilt) <= r * |ay.y|`, clamping to the low rim for overhanging slender needles).
/// - When the cylinder axis is nearly horizontal (`|ay.y| <= 1e-3` and `2 * hh * |ay.y| <= 1e-4`),
///   projects `center` onto the bottom cylindrical generator segment (exact `(center.x, center.z)`
///   when `r * |ay.y| / sin(tilt) <= hh`, clamping to the end rim for overhanging thin disks).
/// - Otherwise returns the exact lowest point on the sharp circular rim.
pub(crate) fn cylinder_lowest_point(
    center: Vec3,
    half_height: f32,
    radius: f32,
    rotation: Quat,
) -> Vec3 {
    let q = quat_to_f64(rotation);
    let [_, ay, _] = quat_basis_columns(q);
    let c = v3_to_f64(center);
    let hh = f64::from(half_height);
    let r = f64::from(radius);

    let flat_h = f64::from(crate::geometry::FLOOR_FLAT_HEIGHT_EPS);
    let flat_s = f64::from(crate::geometry::FLOOR_FLAT_SIN_EPS);

    // Cancellation-free `sin(tilt)` from world vertical; identical to `cylinder_aabb().min.y`.
    let horiz_len = (ay[0] * ay[0] + ay[2] * ay[2]).sqrt();
    let min_y = c[1] - (ay[1].abs() * hh + horiz_len * r);

    let upright_flat = horiz_len <= flat_s && 2.0 * horiz_len * r <= flat_h;
    let sideways_flat = ay[1].abs() <= flat_s && 2.0 * ay[1].abs() * hh <= flat_h;

    let (dx, dz) = if upright_flat {
        if hh * horiz_len <= r * ay[1].abs() || horiz_len <= 1e-15 {
            (0.0, 0.0)
        } else {
            let cap_sign = if ay[1] > 0.0 { -1.0 } else { 1.0 };
            let hx = ay[0] / horiz_len;
            let hz = ay[2] / horiz_len;
            (
                ay[0] * (cap_sign * hh) + hx * (ay[1] * r),
                ay[2] * (cap_sign * hh) + hz * (ay[1] * r),
            )
        }
    } else if sideways_flat {
        if horiz_len <= 1e-15 {
            (0.0, 0.0)
        } else {
            let u_star = -r * ay[1] / horiz_len;
            if u_star.abs() <= hh {
                (0.0, 0.0)
            } else {
                let u = dmath::clamp_f64(u_star, -hh, hh);
                let hx = ay[0] / horiz_len;
                let hz = ay[2] / horiz_len;
                (ay[0] * u + hx * (ay[1] * r), ay[2] * u + hz * (ay[1] * r))
            }
        }
    } else {
        let cap_sign = if ay[1] > 0.0 { -1.0 } else { 1.0 };
        if horiz_len > 1e-15 {
            let hx = ay[0] / horiz_len;
            let hz = ay[2] / horiz_len;
            (
                ay[0] * (cap_sign * hh) + hx * (ay[1] * r),
                ay[2] * (cap_sign * hh) + hz * (ay[1] * r),
            )
        } else {
            (ay[0] * (cap_sign * hh), ay[2] * (cap_sign * hh))
        }
    };
    f64_to_v3([c[0] + dx, min_y, c[2] + dz])
}

// ---------------------------------------------------------------------------
// 1. Sphere vs. Flat-Ended Cylinder (normal from Cylinder B toward Sphere A)
// ---------------------------------------------------------------------------

/// Exact closed-form narrowphase between Sphere `A` and Flat-Ended Cylinder `B`.
///
/// Returns `normal` pointing from Cylinder `B` toward Sphere `A` and the exact
/// surface contact point on Cylinder `B` (flat cap, cylindrical wall, or sharp rim).
pub fn collide_sphere_cylinder(
    sphere_center: Vec3,
    sphere_radius: f32,
    cyl_center: Vec3,
    cyl_radius: f32,
    cyl_half_height: f32,
    cyl_rot: Quat,
) -> Option<ContactManifold> {
    let sc = v3_to_f64(sphere_center);
    let sr = f64::from(sphere_radius);
    let cc = v3_to_f64(cyl_center);
    let cr = f64::from(cyl_radius);
    let chh = f64::from(cyl_half_height);
    let q = quat_to_f64(cyl_rot);

    let local = quat_inv_rotate_f64(q, sub3(sc, cc));
    let rho_sq = local[0] * local[0] + local[2] * local[2];
    let rho = rho_sq.sqrt();

    let cy = dmath::clamp_f64(local[1], -chh, chh);
    let (cx, cz) = if rho > cr {
        let s = cr / rho;
        (local[0] * s, local[2] * s)
    } else {
        (local[0], local[2])
    };

    let diff = [local[0] - cx, local[1] - cy, local[2] - cz];
    let dist_sq = dot3(diff, diff);

    if dist_sq > 1e-24 {
        if dist_sq >= sr * sr {
            return None;
        }
        let dist = dist_sq.sqrt();
        let local_n = scale3(diff, 1.0 / dist);
        let depth = sr - dist;
        if depth <= 0.0 || !depth.is_finite() {
            return None;
        }
        let normal = quat_rotate_f64(q, local_n);
        let point = add3(cc, quat_rotate_f64(q, [cx, cy, cz]));
        return Some(ContactManifold {
            normal: f64_to_v3(normal),
            point: f64_to_v3(point),
            depth: canon_f32(depth as f32),
        });
    }

    // Sphere center lies inside (or exactly on boundary of) the cylinder: push out
    // along the closest surface (top cap, bottom cap, or cylindrical side wall).
    let d_top = chh - local[1];
    let d_bot = chh + local[1];
    let d_side = cr - rho;
    let (d_cap, cap_sign) = if d_top <= d_bot {
        (d_top, 1.0)
    } else {
        (d_bot, -1.0)
    };

    let (local_n, local_pt, surface_dist) = if d_cap <= d_side {
        (
            [0.0, cap_sign, 0.0],
            [local[0], cap_sign * chh, local[2]],
            d_cap,
        )
    } else {
        let (ux, uz) = if rho > 1e-12 {
            (local[0] / rho, local[2] / rho)
        } else {
            (1.0, 0.0)
        };
        ([ux, 0.0, uz], [ux * cr, local[1], uz * cr], d_side)
    };

    let depth = surface_dist + sr;
    if depth <= 0.0 || !depth.is_finite() {
        return None;
    }
    Some(ContactManifold {
        normal: f64_to_v3(quat_rotate_f64(q, local_n)),
        point: f64_to_v3(add3(cc, quat_rotate_f64(q, local_pt))),
        depth: canon_f32(depth as f32),
    })
}

// ---------------------------------------------------------------------------
// 2. Capsule vs. Flat-Ended Cylinder (normal from Cylinder B toward Capsule A)
// ---------------------------------------------------------------------------

#[inline]
fn cyl_local_dist_sq(p: [f64; 3], r: f64, hh: f64) -> f64 {
    let dy = dmath::max_f64(0.0, p[1].abs() - hh);
    let rho = (p[0] * p[0] + p[2] * p[2]).sqrt();
    let dr = dmath::max_f64(0.0, rho - r);
    dy * dy + dr * dr
}

#[inline]
fn cyl_local_interior_depth(p: [f64; 3], r: f64, hh: f64) -> f64 {
    let d_cap = dmath::min_f64(hh - p[1], hh + p[1]);
    let d_side = r - (p[0] * p[0] + p[2] * p[2]).sqrt();
    dmath::min_f64(d_cap, d_side)
}

/// Exact convex-optimal narrowphase between Capsule `A` and Flat-Ended Cylinder `B`.
///
/// Minimizes the strictly convex 1D squared distance `f(t) = dist_sq(p(t), Cylinder)`
/// over exact axial (`y = ±hh`) and radial (`x^2 + z^2 = r^2`) regime breakpoints in
/// `f64`, with deterministic bisection on rim intervals and exact concave clearance
/// maximization when the capsule core segment penetrates the cylinder interior.
pub fn collide_capsule_cylinder(
    cap_a: Vec3,
    cap_b: Vec3,
    cap_radius: f32,
    cyl_center: Vec3,
    cyl_radius: f32,
    cyl_half_height: f32,
    cyl_rot: Quat,
) -> Option<ContactManifold> {
    let cc = v3_to_f64(cyl_center);
    let q = quat_to_f64(cyl_rot);
    let cr = f64::from(cyl_radius);
    let chh = f64::from(cyl_half_height);

    let wa = v3_to_f64(cap_a);
    let wb = v3_to_f64(cap_b);
    let la = quat_inv_rotate_f64(q, sub3(wa, cc));
    let lb = quat_inv_rotate_f64(q, sub3(wb, cc));
    let d = sub3(lb, la);

    // Degenerate zero-length capsule -> sphere.
    if dot3(d, d) <= 1e-24 {
        return collide_sphere_cylinder(
            cap_a,
            cap_radius,
            cyl_center,
            cyl_radius,
            cyl_half_height,
            cyl_rot,
        );
    }

    // Collect exact breakpoints in [0, 1]: endpoints + y(t) = ±hh + rho(t) = r.
    let mut breaks = [0.0_f64; 8];
    let mut n_breaks = 2usize;
    breaks[0] = 0.0;
    breaks[1] = 1.0;

    let mut push_break = |t: f64| {
        if t.is_finite() && t > 1e-12 && t < 1.0 - 1e-12 && n_breaks < breaks.len() {
            breaks[n_breaks] = t;
            n_breaks += 1;
        }
    };

    if d[1].abs() > 1e-12 {
        push_break((-chh - la[1]) / d[1]);
        push_break((chh - la[1]) / d[1]);
    }
    let qa = d[0] * d[0] + d[2] * d[2];
    if qa > 1e-24 {
        let qb = la[0] * d[0] + la[2] * d[2];
        let qc = la[0] * la[0] + la[2] * la[2] - cr * cr;
        let disc = qb * qb - qa * qc;
        if disc > 0.0 {
            let s = disc.sqrt();
            push_break((-qb - s) / qa);
            push_break((-qb + s) / qa);
        }
    }

    // Deterministic insertion sort.
    for i in 1..n_breaks {
        let key = breaks[i];
        let mut j = i;
        while j > 0 && breaks[j - 1] > key {
            breaks[j] = breaks[j - 1];
            j -= 1;
        }
        breaks[j] = key;
    }

    let point_at = |t: f64| -> [f64; 3] { add3(la, scale3(d, t)) };
    let dist_sq_at = |t: f64| -> f64 { cyl_local_dist_sq(point_at(t), cr, chh) };

    let mut best_t = 0.0_f64;
    let mut best_dist_sq = dist_sq_at(0.0);
    let mut best_is_flat_mid = false;

    for seg in 0..(n_breaks - 1) {
        let t0 = breaks[seg];
        let t1 = breaks[seg + 1];
        if t1 - t0 <= 1e-14 {
            continue;
        }
        let tm = 0.5 * (t0 + t1);
        let pm = point_at(tm);
        let rho_m = (pm[0] * pm[0] + pm[2] * pm[2]).sqrt();
        let out_y = pm[1].abs() > chh;
        let out_r = rho_m > cr;

        if !out_y && !out_r {
            // Segment penetrates cylinder interior on [t0, t1].
            best_dist_sq = 0.0;
            best_t = tm;
            break;
        } else if out_y && !out_r {
            // Cap-only region: f(t) = (|y(t)| - hh)^2.
            if d[1].abs() <= 1e-12 {
                let dsq = dist_sq_at(tm);
                if dsq + 1e-18 < best_dist_sq
                    || (!best_is_flat_mid && (dsq - best_dist_sq).abs() <= 1e-18)
                {
                    best_dist_sq = dsq;
                    best_t = tm;
                    best_is_flat_mid = true;
                }
            } else {
                for tc in [t0, t1] {
                    let dsq = dist_sq_at(tc);
                    if dsq < best_dist_sq {
                        best_dist_sq = dsq;
                        best_t = tc;
                        best_is_flat_mid = false;
                    }
                }
            }
        } else if !out_y && out_r {
            // Side-wall-only region: minimized where rho(t)^2 is minimized.
            if qa <= 1e-24 {
                let dsq = dist_sq_at(tm);
                if dsq + 1e-18 < best_dist_sq
                    || (!best_is_flat_mid && (dsq - best_dist_sq).abs() <= 1e-18)
                {
                    best_dist_sq = dsq;
                    best_t = tm;
                    best_is_flat_mid = true;
                }
            } else {
                let qb = la[0] * d[0] + la[2] * d[2];
                let t_star = dmath::clamp_f64(-qb / qa, t0, t1);
                for tc in [t0, t_star, t1] {
                    let dsq = dist_sq_at(tc);
                    if dsq < best_dist_sq {
                        best_dist_sq = dsq;
                        best_t = tc;
                        best_is_flat_mid = false;
                    }
                }
            }
        } else {
            // Rim region (|y| > hh && rho > r): strictly convex & smooth on (t0, t1).
            let sy = if pm[1] >= 0.0 { 1.0 } else { -1.0 };
            let deriv = |t: f64| -> f64 {
                let p = point_at(t);
                let dy_term = (sy * p[1] - chh) * sy * d[1];
                let rho = (p[0] * p[0] + p[2] * p[2]).sqrt();
                let dr_term = if rho > 1e-15 {
                    (rho - cr) * (p[0] * d[0] + p[2] * d[2]) / rho
                } else {
                    0.0
                };
                dy_term + dr_term
            };
            let g0 = deriv(t0);
            let g1 = deriv(t1);
            let cand_t = if g0 >= 0.0 {
                t0
            } else if g1 <= 0.0 {
                t1
            } else {
                let mut lo = t0;
                let mut hi = t1;
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if deriv(mid) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            };
            for tc in [t0, cand_t, t1] {
                let dsq = dist_sq_at(tc);
                if dsq < best_dist_sq {
                    best_dist_sq = dsq;
                    best_t = tc;
                    best_is_flat_mid = false;
                }
            }
        }
    }

    // If the capsule core segment enters the cylinder interior, maximize the concave
    // clearance `min(hh - y, hh + y, r - rho)` over the exact interior interval `[t_enter, t_exit]`.
    if best_dist_sq <= 1e-24 {
        let mut t_enter = 0.0_f64;
        let mut t_exit = 1.0_f64;
        if d[1].abs() <= 1e-12 {
            if la[1].abs() > chh {
                t_enter = 1.0;
                t_exit = 0.0;
            }
        } else {
            let mut y0 = (-chh - la[1]) / d[1];
            let mut y1 = (chh - la[1]) / d[1];
            if y0 > y1 {
                core::mem::swap(&mut y0, &mut y1);
            }
            t_enter = dmath::max_f64(t_enter, y0);
            t_exit = dmath::min_f64(t_exit, y1);
        }
        if qa <= 1e-24 {
            if la[0] * la[0] + la[2] * la[2] > cr * cr {
                t_enter = 1.0;
                t_exit = 0.0;
            }
        } else {
            let qb = la[0] * d[0] + la[2] * d[2];
            let qc = la[0] * la[0] + la[2] * la[2] - cr * cr;
            let disc = qb * qb - qa * qc;
            if disc < 0.0 {
                t_enter = 1.0;
                t_exit = 0.0;
            } else {
                let s = disc.sqrt();
                let r0 = (-qb - s) / qa;
                let r1 = (-qb + s) / qa;
                t_enter = dmath::max_f64(t_enter, r0);
                t_exit = dmath::min_f64(t_exit, r1);
            }
        }

        if t_enter <= t_exit {
            let t_mid = 0.5 * (t_enter + t_exit);
            let mut best_in_t = t_mid;
            let mut best_in_depth = cyl_local_interior_depth(point_at(t_mid), cr, chh);

            // Deterministic golden-section maximization of concave `depth(t)` on `[t_enter, t_exit]`.
            let inv_phi = 0.618_033_988_749_894_9_f64;
            let mut lo = t_enter;
            let mut hi = t_exit;
            let mut c = hi - inv_phi * (hi - lo);
            let mut e = lo + inv_phi * (hi - lo);
            let mut fc = cyl_local_interior_depth(point_at(c), cr, chh);
            let mut fe = cyl_local_interior_depth(point_at(e), cr, chh);
            for _ in 0..48 {
                if fc < fe {
                    lo = c;
                    c = e;
                    fc = fe;
                    e = lo + inv_phi * (hi - lo);
                    fe = cyl_local_interior_depth(point_at(e), cr, chh);
                } else {
                    hi = e;
                    e = c;
                    fe = fc;
                    c = hi - inv_phi * (hi - lo);
                    fc = cyl_local_interior_depth(point_at(c), cr, chh);
                }
            }
            let t_gs = 0.5 * (lo + hi);
            let d_gs = cyl_local_interior_depth(point_at(t_gs), cr, chh);
            // Prefer midpoint on flat plateaus (within 1e-12) so symmetric overlaps stay centered.
            if d_gs > best_in_depth + 1e-12 {
                best_in_depth = d_gs;
                best_in_t = t_gs;
            }
            for tc in [t_enter, t_exit] {
                let dt = cyl_local_interior_depth(point_at(tc), cr, chh);
                if dt > best_in_depth + 1e-12 {
                    best_in_depth = dt;
                    best_in_t = tc;
                }
            }
            best_t = best_in_t;
        }
    }

    let world_closest = f64_to_v3(add3(wa, scale3(sub3(wb, wa), best_t)));
    collide_sphere_cylinder(
        world_closest,
        cap_radius,
        cyl_center,
        cyl_radius,
        cyl_half_height,
        cyl_rot,
    )
}

// ---------------------------------------------------------------------------
// 3 & 4. Cylinder vs. Box and Cylinder vs. Cylinder (Deterministic f64 GJK+EPA)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ConvexPrim {
    Cylinder {
        center: [f64; 3],
        radius: f64,
        half_height: f64,
        rot: [f64; 4],
    },
    Box {
        center: [f64; 3],
        half_extents: [f64; 3],
        rot: [f64; 4],
    },
}

impl ConvexPrim {
    fn center(&self) -> [f64; 3] {
        match *self {
            Self::Cylinder { center, .. } | Self::Box { center, .. } => center,
        }
    }

    fn max_extent(&self) -> f64 {
        match *self {
            Self::Cylinder {
                radius,
                half_height,
                ..
            } => dmath::max_f64(radius, half_height),
            Self::Box { half_extents, .. } => dmath::max_f64(
                half_extents[0],
                dmath::max_f64(half_extents[1], half_extents[2]),
            ),
        }
    }

    fn min_extent(&self) -> f64 {
        match *self {
            Self::Cylinder {
                radius,
                half_height,
                ..
            } => dmath::min_f64(radius, half_height),
            Self::Box { half_extents, .. } => dmath::min_f64(
                half_extents[0],
                dmath::min_f64(half_extents[1], half_extents[2]),
            ),
        }
    }

    /// Exact analytical Minkowski support point along `dir` in `f64`.
    fn support(&self, dir: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Cylinder {
                center,
                radius,
                half_height,
                rot,
            } => {
                let ld = quat_inv_rotate_f64(rot, dir);
                let sy = if ld[1] >= 0.0 {
                    half_height
                } else {
                    -half_height
                };
                let rho = (ld[0] * ld[0] + ld[2] * ld[2]).sqrt();
                let (sx, sz) = if rho > 1e-15 {
                    (radius * ld[0] / rho, radius * ld[2] / rho)
                } else {
                    (0.0, 0.0)
                };
                add3(center, quat_rotate_f64(rot, [sx, sy, sz]))
            }
            Self::Box {
                center,
                half_extents: he,
                rot,
            } => {
                let ld = quat_inv_rotate_f64(rot, dir);
                let lp = [
                    if ld[0] >= 0.0 { he[0] } else { -he[0] },
                    if ld[1] >= 0.0 { he[1] } else { -he[1] },
                    if ld[2] >= 0.0 { he[2] } else { -he[2] },
                ];
                add3(center, quat_rotate_f64(rot, lp))
            }
        }
    }
}

#[derive(Clone, Copy)]
struct MinkVert {
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
}

#[inline]
fn mink_support(a: &ConvexPrim, b: &ConvexPrim, dir: [f64; 3]) -> MinkVert {
    let pa = a.support(dir);
    let pb = b.support(scale3(dir, -1.0));
    MinkVert {
        p: sub3(pa, pb),
        a: pa,
        b: pb,
    }
}

#[inline]
fn same_dir(a: [f64; 3], b: [f64; 3]) -> bool {
    dot3(a, b) > 0.0
}

#[inline]
fn triple_cross(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    cross3(cross3(a, b), c)
}

#[inline]
fn any_perp(v: [f64; 3]) -> [f64; 3] {
    let ref_axis = if v[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    try_norm3(cross3(v, ref_axis)).unwrap_or([0.0, 1.0, 0.0])
}

struct GjkSimplex {
    verts: [MinkVert; 4],
    len: usize,
}

impl GjkSimplex {
    fn push_front(&mut self, v: MinkVert) {
        let copy_n = if self.len >= 3 { 3 } else { self.len };
        for i in (0..copy_n).rev() {
            self.verts[i + 1] = self.verts[i];
        }
        self.verts[0] = v;
        self.len = (self.len + 1).min(4);
    }

    /// Updates the simplex toward the origin and returns `true` when the origin is enclosed.
    fn update(&mut self, dir: &mut [f64; 3]) -> bool {
        match self.len {
            2 => self.line(dir),
            3 => self.triangle(dir),
            4 => self.tetrahedron(dir),
            _ => false,
        }
    }

    fn line(&mut self, dir: &mut [f64; 3]) -> bool {
        let a = self.verts[0].p;
        let b = self.verts[1].p;
        let ab = sub3(b, a);
        let ao = scale3(a, -1.0);
        if same_dir(ab, ao) {
            let d = triple_cross(ab, ao, ab);
            if dot3(d, d) <= 1e-24 {
                // Origin lies directly on segment AB.
                return true;
            }
            *dir = d;
        } else {
            self.len = 1;
            *dir = ao;
        }
        false
    }

    fn triangle(&mut self, dir: &mut [f64; 3]) -> bool {
        let a = self.verts[0];
        let b = self.verts[1];
        let c = self.verts[2];
        let ab = sub3(b.p, a.p);
        let ac = sub3(c.p, a.p);
        let ao = scale3(a.p, -1.0);
        let abc = cross3(ab, ac);

        if same_dir(cross3(abc, ac), ao) {
            if same_dir(ac, ao) {
                self.verts[0] = a;
                self.verts[1] = c;
                self.len = 2;
                let d = triple_cross(ac, ao, ac);
                if dot3(d, d) <= 1e-24 {
                    return true;
                }
                *dir = d;
            } else {
                self.verts[0] = a;
                self.verts[1] = b;
                self.len = 2;
                return self.line(dir);
            }
        } else if same_dir(cross3(ab, abc), ao) {
            self.verts[0] = a;
            self.verts[1] = b;
            self.len = 2;
            return self.line(dir);
        } else {
            let n_len = len3(abc);
            let dn = dot3(abc, ao);
            if n_len <= 1e-14 || dn.abs() <= 1e-12 * n_len {
                // Origin lies directly on triangle ABC.
                return true;
            }
            if dn > 0.0 {
                *dir = abc;
            } else {
                self.verts[1] = c;
                self.verts[2] = b;
                *dir = scale3(abc, -1.0);
            }
        }
        false
    }

    fn tetrahedron(&mut self, dir: &mut [f64; 3]) -> bool {
        let a = self.verts[0];
        let mut b = self.verts[1];
        let mut c = self.verts[2];
        let d = self.verts[3];

        let ab = sub3(b.p, a.p);
        let ac = sub3(c.p, a.p);
        let ad = sub3(d.p, a.p);
        if dot3(cross3(ab, ac), ad) > 0.0 {
            core::mem::swap(&mut b, &mut c);
            self.verts[1] = b;
            self.verts[2] = c;
        }

        let ab = sub3(b.p, a.p);
        let ac = sub3(c.p, a.p);
        let ad = sub3(d.p, a.p);
        let ao = scale3(a.p, -1.0);

        let n_abc = cross3(ab, ac);
        let n_acd = cross3(ac, ad);
        let n_adb = cross3(ad, ab);

        if same_dir(n_abc, ao) {
            self.verts[0] = a;
            self.verts[1] = b;
            self.verts[2] = c;
            self.len = 3;
            return self.triangle(dir);
        }
        if same_dir(n_acd, ao) {
            self.verts[0] = a;
            self.verts[1] = c;
            self.verts[2] = d;
            self.len = 3;
            return self.triangle(dir);
        }
        if same_dir(n_adb, ao) {
            self.verts[0] = a;
            self.verts[1] = d;
            self.verts[2] = b;
            self.len = 3;
            return self.triangle(dir);
        }

        let n_bdc = cross3(sub3(d.p, b.p), sub3(c.p, b.p));
        if same_dir(n_bdc, scale3(b.p, -1.0)) {
            self.verts[0] = b;
            self.verts[1] = d;
            self.verts[2] = c;
            self.len = 3;
            return self.triangle(dir);
        }

        true
    }
}

#[derive(Clone, Copy)]
struct EpaFace {
    idx: [usize; 3],
    normal: [f64; 3],
    dist: f64,
}

/// Builds an initial polytope face oriented consistently CCW outward away from `interior`,
/// verifying that the origin lies on or behind the face within `coplanar_tol`.
fn make_initial_epa_face(
    verts: &[MinkVert],
    i0: usize,
    mut i1: usize,
    mut i2: usize,
    interior: [f64; 3],
    area_tol: f64,
    coplanar_tol: f64,
) -> Option<EpaFace> {
    let v0 = verts[i0].p;
    let v1 = verts[i1].p;
    let v2 = verts[i2].p;
    let raw = cross3(sub3(v1, v0), sub3(v2, v0));
    let area = len3(raw);
    if !area.is_finite() || area <= area_tol {
        return None;
    }
    let mut n = scale3(raw, 1.0 / area);
    if dot3(n, sub3(v0, interior)) < 0.0 {
        core::mem::swap(&mut i1, &mut i2);
        n = scale3(n, -1.0);
    }
    let dist = dot3(n, v0);
    if !dist.is_finite() || dist < -coplanar_tol {
        return None;
    }
    Some(EpaFace {
        idx: [i0, i1, i2],
        normal: n,
        dist: dmath::max_f64(0.0, dist),
    })
}

/// Builds a newly stitched EPA horizon face `(u, v, idx_w)` strictly preserving CCW
/// winding (never flipping `(v, idx_w)`). Returns `None` if the face is degenerate or
/// faces inward behind the origin beyond `coplanar_tol`.
fn make_horizon_epa_face(
    verts: &[MinkVert],
    u: usize,
    v: usize,
    idx_w: usize,
    area_tol: f64,
    coplanar_tol: f64,
) -> Option<EpaFace> {
    let vu = verts[u].p;
    let vv = verts[v].p;
    let vw = verts[idx_w].p;
    let raw = cross3(sub3(vv, vu), sub3(vw, vu));
    let area = len3(raw);
    if !area.is_finite() || area <= area_tol {
        return None;
    }
    let n = scale3(raw, 1.0 / area);
    let dist = dot3(n, vu);
    if !dist.is_finite() || dist < -coplanar_tol {
        return None;
    }
    Some(EpaFace {
        idx: [u, v, idx_w],
        normal: n,
        dist: dmath::max_f64(0.0, dist),
    })
}

/// Computes clamped barycentric coordinates `(u, v, w)` of `p` on triangle `(a, b, c)`.
fn barycentric_clamped(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let v0 = sub3(b, a);
    let v1 = sub3(c, a);
    let v2 = sub3(p, a);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1e-24 || !denom.is_finite() {
        return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
    }
    let inv = 1.0 / denom;
    let mut v = (d11 * d20 - d01 * d21) * inv;
    let mut w = (d00 * d21 - d01 * d20) * inv;
    let mut u = 1.0 - v - w;
    u = dmath::clamp_f64(u, 0.0, 1.0);
    v = dmath::clamp_f64(v, 0.0, 1.0);
    w = dmath::clamp_f64(w, 0.0, 1.0);
    let sum = u + v + w;
    if sum > 1e-12 {
        [u / sum, v / sum, w / sum]
    } else {
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    }
}

/// Returns `true` iff the origin lies within `tol` of the current 1-, 2-, or 3-simplex.
fn origin_on_simplex(simplex: &GjkSimplex, tol: f64) -> bool {
    let tol_sq = tol * tol;
    match simplex.len {
        1 => dot3(simplex.verts[0].p, simplex.verts[0].p) <= tol_sq,
        2 => {
            let a = simplex.verts[0].p;
            let b = simplex.verts[1].p;
            let ab = sub3(b, a);
            let ab_sq = dot3(ab, ab);
            let closest = if ab_sq <= 1e-24 {
                a
            } else {
                let t = dmath::clamp_f64(-dot3(a, ab) / ab_sq, 0.0, 1.0);
                add3(a, scale3(ab, t))
            };
            dot3(closest, closest) <= tol_sq
        }
        3 => {
            let a = simplex.verts[0].p;
            let b = simplex.verts[1].p;
            let c = simplex.verts[2].p;
            let [u, v, w] = barycentric_clamped([0.0, 0.0, 0.0], a, b, c);
            let closest = add3(add3(scale3(a, u), scale3(b, v)), scale3(c, w));
            dot3(closest, closest) <= tol_sq
        }
        _ => false,
    }
}

/// Builds a closed 5-vertex, 6-face bipyramid around triangle `(a, b, c)` enclosing the origin.
#[allow(clippy::too_many_arguments)]
fn build_bipyramid_polytope(
    prim_a: &ConvexPrim,
    prim_b: &ConvexPrim,
    a: MinkVert,
    b: MinkVert,
    c: MinkVert,
    coplanar_tol: f64,
    area_tol: f64,
    verts: &mut Vec<MinkVert>,
    faces: &mut Vec<EpaFace>,
) -> bool {
    let Some(n) = try_norm3(cross3(sub3(b.p, a.p), sub3(c.p, a.p))) else {
        return false;
    };
    let d1 = mink_support(prim_a, prim_b, n);
    let d2 = mink_support(prim_a, prim_b, scale3(n, -1.0));
    if dot3(sub3(d1.p, a.p), n) <= coplanar_tol
        || dot3(sub3(d2.p, a.p), scale3(n, -1.0)) <= coplanar_tol
    {
        return false;
    }
    verts.clear();
    faces.clear();
    verts.extend_from_slice(&[a, b, c, d1, d2]);
    let interior = scale3(add3(add3(add3(a.p, b.p), add3(c.p, d1.p)), d2.p), 0.2);
    for &(i0, i1, i2) in &[
        (0, 1, 3),
        (1, 2, 3),
        (2, 0, 3),
        (0, 2, 4),
        (2, 1, 4),
        (1, 0, 4),
    ] {
        let Some(f) = make_initial_epa_face(verts, i0, i1, i2, interior, area_tol, coplanar_tol)
        else {
            return false;
        };
        faces.push(f);
    }
    true
}

/// Runs deterministic `f64` GJK + EPA on convex primitives `(prim_a, prim_b)`.
///
/// Returns `(normal_b_to_a, depth, default_contact_point)` when strictly overlapping.
fn gjk_epa(prim_a: &ConvexPrim, prim_b: &ConvexPrim) -> Option<([f64; 3], f64, [f64; 3])> {
    let scale = dmath::max_f64(
        1e-4,
        dmath::max_f64(prim_a.max_extent(), prim_b.max_extent()),
    );
    let fine_scale = dmath::max_f64(
        1e-4,
        dmath::min_f64(prim_a.min_extent(), prim_b.min_extent()),
    );
    let sep_tol = 1e-12 * scale;
    let dup_tol = 1e-11 * scale;
    let dup_sq = dup_tol * dup_tol;
    let coplanar_tol = 1e-11 * scale;
    let vis_tol = 1e-10 * scale;
    let area_tol = 1e-14 * scale * fine_scale;
    let vol_tol = 1e-15 * scale * scale * fine_scale;
    let min_depth = dmath::max_f64(1e-12 * scale, 1e-6 * fine_scale);

    let mut dir = sub3(prim_a.center(), prim_b.center());
    if dot3(dir, dir) <= dup_sq {
        dir = [1.0, 0.0, 0.0];
    }

    let first = mink_support(prim_a, prim_b, dir);
    let mut simplex = GjkSimplex {
        verts: [first; 4],
        len: 1,
    };
    if dot3(first.p, first.p) <= dup_sq {
        dir = [0.0, 1.0, 0.0];
    } else {
        dir = scale3(first.p, -1.0);
    }

    let mut enclosed = false;
    for _ in 0..64 {
        let Some(unit_dir) = try_norm3(dir) else {
            enclosed = origin_on_simplex(&simplex, coplanar_tol);
            break;
        };
        let support = mink_support(prim_a, prim_b, unit_dir);
        if dot3(support.p, unit_dir) < -sep_tol {
            return None;
        }
        // Check for stalling on an existing simplex vertex (only enclosed if origin actually lies
        // on the stalled simplex; otherwise GJK converged to the separated closest feature).
        let mut duplicate = false;
        for v in simplex.verts.iter().take(simplex.len) {
            let diff = sub3(support.p, v.p);
            if dot3(diff, diff) <= dup_sq {
                duplicate = true;
                break;
            }
        }
        if duplicate {
            if origin_on_simplex(&simplex, coplanar_tol) {
                enclosed = true;
                break;
            }
            return None;
        }

        simplex.push_front(support);
        if simplex.update(&mut dir) {
            enclosed = true;
            break;
        }
    }

    if !enclosed {
        return None;
    }

    // Build an initial closed polytope strictly enclosing the origin for EPA.
    let mut verts: Vec<MinkVert> = Vec::with_capacity(64);
    let mut faces: Vec<EpaFace> = Vec::with_capacity(128);

    // Promote 1-simplex or 2-simplex containing the origin up to a 3-simplex triangle.
    if simplex.len == 1 {
        let axes = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let min_edge_sq = (1e-8 * fine_scale) * (1e-8 * fine_scale);
        for &ax in &axes {
            let v = mink_support(prim_a, prim_b, ax);
            let diff = sub3(v.p, simplex.verts[0].p);
            if dot3(diff, diff) > min_edge_sq {
                simplex.verts[1] = v;
                simplex.len = 2;
                break;
            }
        }
    }

    if simplex.len == 2 {
        let ab = sub3(simplex.verts[1].p, simplex.verts[0].p);
        let u = any_perp(ab);
        let v = try_norm3(cross3(ab, u)).unwrap_or([0.0, 0.0, 1.0]);
        let cands = [u, scale3(u, -1.0), v, scale3(v, -1.0)];
        for &cd in &cands {
            let sv = mink_support(prim_a, prim_b, cd);
            let area = cross3(ab, sub3(sv.p, simplex.verts[0].p));
            if len3(area) > area_tol {
                simplex.verts[2] = sv;
                simplex.len = 3;
                break;
            }
        }
    }

    if simplex.len == 3 {
        if !build_bipyramid_polytope(
            prim_a,
            prim_b,
            simplex.verts[0],
            simplex.verts[1],
            simplex.verts[2],
            coplanar_tol,
            area_tol,
            &mut verts,
            &mut faces,
        ) {
            return None;
        }
    } else if simplex.len == 4 {
        let a = simplex.verts[0];
        let mut b = simplex.verts[1];
        let mut c = simplex.verts[2];
        let d = simplex.verts[3];
        let vol = dot3(cross3(sub3(b.p, a.p), sub3(c.p, a.p)), sub3(d.p, a.p));
        if vol.abs() <= vol_tol {
            if !build_bipyramid_polytope(
                prim_a,
                prim_b,
                a,
                b,
                c,
                coplanar_tol,
                area_tol,
                &mut verts,
                &mut faces,
            ) {
                return None;
            }
        } else {
            if vol > 0.0 {
                core::mem::swap(&mut b, &mut c);
            }
            verts.extend_from_slice(&[a, b, c, d]);
            let interior = scale3(add3(add3(a.p, b.p), add3(c.p, d.p)), 0.25);
            for &(i0, i1, i2) in &[(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)] {
                let f =
                    make_initial_epa_face(&verts, i0, i1, i2, interior, area_tol, coplanar_tol)?;
                faces.push(f);
            }
        }
    }

    if faces.len() < 4 {
        return None;
    }

    // Expand polytope iteratively toward the closest Minkowski boundary face while strictly
    // preserving closed CCW manifold topology (never flipping or dropping individual faces).
    let mut best_face = faces[0];
    let mut horizon: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut visible_edges: Vec<(usize, usize)> = Vec::with_capacity(96);
    let mut new_faces: Vec<EpaFace> = Vec::with_capacity(64);

    for _ in 0..64 {
        let mut min_idx = 0usize;
        for (i, f) in faces.iter().enumerate().skip(1) {
            if f.dist < faces[min_idx].dist {
                min_idx = i;
            }
        }
        best_face = faces[min_idx];

        let w = mink_support(prim_a, prim_b, best_face.normal);
        let s_dist = dot3(w.p, best_face.normal);
        let conv_tol = dmath::max_f64(1e-11 * scale, 1e-7 * best_face.dist);
        if s_dist - best_face.dist <= conv_tol || verts.len() >= 120 {
            break;
        }

        let idx_w = verts.len();
        verts.push(w);

        visible_edges.clear();
        let mut kept: Vec<EpaFace> = Vec::with_capacity(faces.len());
        for &f in &faces {
            if dot3(sub3(w.p, verts[f.idx[0]].p), f.normal) > vis_tol {
                visible_edges.push((f.idx[0], f.idx[1]));
                visible_edges.push((f.idx[1], f.idx[2]));
                visible_edges.push((f.idx[2], f.idx[0]));
            } else {
                kept.push(f);
            }
        }

        // An edge `(u, v)` belongs to the horizon iff `(v, u)` is NOT also a visible edge.
        horizon.clear();
        for &(u, v) in &visible_edges {
            let has_reverse = visible_edges.iter().any(|&(ru, rv)| ru == v && rv == u);
            if !has_reverse {
                horizon.push((u, v));
            }
        }

        if horizon.is_empty() {
            verts.pop();
            break;
        }

        new_faces.clear();
        let mut all_valid = true;
        for &(u, v) in &horizon {
            if let Some(nf) = make_horizon_epa_face(&verts, u, v, idx_w, area_tol, coplanar_tol) {
                new_faces.push(nf);
            } else {
                all_valid = false;
                break;
            }
        }
        if !all_valid || kept.len() + new_faces.len() < 4 {
            // Reject this expansion step cleanly rather than creating a hole or inverted face.
            verts.pop();
            break;
        }
        kept.extend_from_slice(&new_faces);
        faces = kept;
    }

    if !best_face.dist.is_finite() || best_face.dist <= min_depth {
        return None;
    }

    let va = verts[best_face.idx[0]];
    let vb = verts[best_face.idx[1]];
    let vc = verts[best_face.idx[2]];
    let proj = scale3(best_face.normal, best_face.dist);
    let [u, v, w] = barycentric_clamped(proj, va.p, vb.p, vc.p);
    let pt_a = add3(add3(scale3(va.a, u), scale3(vb.a, v)), scale3(vc.a, w));
    let pt_b = add3(add3(scale3(va.b, u), scale3(vb.b, v)), scale3(vc.b, w));
    let point = scale3(add3(pt_a, pt_b), 0.5);

    // Outward normal of `A - B` points from A toward B; negate so normal points B -> A.
    let normal_b_to_a = scale3(best_face.normal, -1.0);
    Some((normal_b_to_a, best_face.dist, point))
}

/// Clips a 2D convex polygon (`input`) against half-plane `nx * x + ny * y <= d`.
fn clip_poly_2d(
    input: &[[f64; 2]],
    output: &mut [[f64; 2]; 24],
    nx: f64,
    ny: f64,
    d: f64,
) -> usize {
    if input.is_empty() {
        return 0;
    }
    let mut out_len = 0usize;
    let mut s = input[input.len() - 1];
    let mut ds = nx * s[0] + ny * s[1] - d;
    for &e in input {
        let de = nx * e[0] + ny * e[1] - d;
        let s_in = ds <= 0.0;
        let e_in = de <= 0.0;
        if s_in && e_in {
            if out_len < output.len() {
                output[out_len] = e;
                out_len += 1;
            }
        } else if s_in && !e_in {
            let denom = ds - de;
            let t = if denom.abs() > 1e-14 {
                dmath::clamp_f64(ds / denom, 0.0, 1.0)
            } else {
                0.0
            };
            if out_len < output.len() {
                output[out_len] = [s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t];
                out_len += 1;
            }
        } else if !s_in && e_in {
            let denom = ds - de;
            let t = if denom.abs() > 1e-14 {
                dmath::clamp_f64(ds / denom, 0.0, 1.0)
            } else {
                0.0
            };
            if out_len < output.len() {
                output[out_len] = [s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t];
                out_len += 1;
            }
            if out_len < output.len() {
                output[out_len] = e;
                out_len += 1;
            }
        }
        s = e;
        ds = de;
    }
    out_len
}

/// Exact deterministic narrowphase between Flat-Ended Cylinder `A` and Oriented Box `B`.
///
/// Normal points from Box `B` toward Cylinder `A`. When a flat cylinder cap rests
/// parallel to a box face, clips a symmetric 16-gon of the cap disk against the
/// box face so centered coins receive zero spurious tipping torque while overhanging
/// coins receive an accurate tipping lever arm.
pub fn collide_cylinder_box(
    cyl_center: Vec3,
    cyl_radius: f32,
    cyl_half_height: f32,
    cyl_rot: Quat,
    box_center: Vec3,
    box_half_extents: Vec3,
    box_rot: Quat,
) -> Option<ContactManifold> {
    let cc = v3_to_f64(cyl_center);
    let cr = f64::from(cyl_radius);
    let chh = f64::from(cyl_half_height);
    let cq = quat_to_f64(cyl_rot);

    let bc = v3_to_f64(box_center);
    let bh = v3_to_f64(box_half_extents);
    let bq = quat_to_f64(box_rot);

    let prim_a = ConvexPrim::Cylinder {
        center: cc,
        radius: cr,
        half_height: chh,
        rot: cq,
    };
    let prim_b = ConvexPrim::Box {
        center: bc,
        half_extents: bh,
        rot: bq,
    };

    let (normal, depth, default_pt) = gjk_epa(&prim_a, &prim_b)?;

    // Check for flat cylinder cap resting parallel to a box face (`|dot| > 0.9995`).
    let [_, cyl_ay, _] = quat_basis_columns(cq);
    let box_axes = quat_basis_columns(bq);
    let mut point = default_pt;

    if dot3(cyl_ay, normal).abs() > 0.9995 {
        let mut best_k = 0usize;
        let mut best_abs = 0.0_f64;
        let mut best_dot = 0.0_f64;
        for (k, &ax) in box_axes.iter().enumerate() {
            let d = dot3(ax, normal);
            if d.abs() > best_abs {
                best_abs = d.abs();
                best_dot = d;
                best_k = k;
            }
        }
        if best_abs > 0.9995 {
            let u_idx = (best_k + 1) % 3;
            let v_idx = (best_k + 2) % 3;
            let ax_n = box_axes[best_k];
            let ax_u = box_axes[u_idx];
            let ax_v = box_axes[v_idx];
            let face_sign = if best_dot >= 0.0 { 1.0 } else { -1.0 };

            let rel = sub3(cc, bc);
            let cu = dot3(rel, ax_u);
            let cv = dot3(rel, ax_v);

            let mut poly_a = [[0.0_f64; 2]; 24];
            let mut poly_b = [[0.0_f64; 2]; 24];
            for (i, &(rx, ry)) in UNIT_CIRCLE_16.iter().enumerate() {
                poly_a[i] = [cu + rx * cr, cv + ry * cr];
            }
            let mut len = 16usize;
            let planes = [
                (1.0, 0.0, bh[u_idx]),
                (-1.0, 0.0, bh[u_idx]),
                (0.0, 1.0, bh[v_idx]),
                (0.0, -1.0, bh[v_idx]),
            ];
            for &(nx, ny, d) in &planes {
                len = clip_poly_2d(&poly_a[..len], &mut poly_b, nx, ny, d);
                if len == 0 {
                    break;
                }
                poly_a[..len].copy_from_slice(&poly_b[..len]);
            }

            if len > 0 {
                // Exact 2D polygon area centroid (shoelace) avoids arc-vertex clustering bias
                // on overhanging coins while staying exact for centered disks.
                let mut area2 = 0.0_f64;
                let mut cu_sum = 0.0_f64;
                let mut cv_sum = 0.0_f64;
                for i in 0..len {
                    let p0 = poly_a[i];
                    let p1 = poly_a[(i + 1) % len];
                    let cross = p0[0] * p1[1] - p1[0] * p0[1];
                    area2 += cross;
                    cu_sum += (p0[0] + p1[0]) * cross;
                    cv_sum += (p0[1] + p1[1]) * cross;
                }
                let (mu, mv) = if area2.abs() > 1e-18 {
                    let inv3a = 1.0 / (3.0 * area2);
                    (cu_sum * inv3a, cv_sum * inv3a)
                } else {
                    let mut su = 0.0_f64;
                    let mut sv = 0.0_f64;
                    for p in &poly_a[..len] {
                        su += p[0];
                        sv += p[1];
                    }
                    let inv = 1.0 / (len as f64);
                    (su * inv, sv * inv)
                };
                let mn = face_sign * (bh[best_k] - 0.5 * depth);
                point = add3(
                    bc,
                    add3(add3(scale3(ax_u, mu), scale3(ax_v, mv)), scale3(ax_n, mn)),
                );
            }
        }
    }

    Some(ContactManifold {
        normal: f64_to_v3(normal),
        point: f64_to_v3(point),
        depth: canon_f32(depth as f32),
    })
}

/// Deterministic canonical ordering key so `collide_cylinder_cylinder(A, B)` and
/// `collide_cylinder_cylinder(B, A)` always solve the same canonical pair and flip
/// cleanly for exact bit-for-bit swap symmetry.
#[allow(clippy::too_many_arguments)]
fn cylinder_should_swap(
    ca: Vec3,
    ra: f32,
    hha: f32,
    qa: Quat,
    cb: Vec3,
    rb: f32,
    hhb: f32,
    qb: Quat,
) -> bool {
    let key_a = [ca.x, ca.y, ca.z, ra, hha, qa.x, qa.y, qa.z, qa.w];
    let key_b = [cb.x, cb.y, cb.z, rb, hhb, qb.x, qb.y, qb.z, qb.w];
    for i in 0..key_a.len() {
        match key_a[i].total_cmp(&key_b[i]) {
            core::cmp::Ordering::Less => return false,
            core::cmp::Ordering::Greater => return true,
            core::cmp::Ordering::Equal => {}
        }
    }
    false
}

/// Exact deterministic narrowphase between Flat-Ended Cylinder `A` and Flat-Ended Cylinder `B`.
///
/// Normal points from Cylinder `B` toward Cylinder `A`. Guarantees exact swap symmetry
/// and centered lens-overlap contact points when flat caps stack coaxially or with offset.
#[allow(clippy::too_many_arguments)]
pub fn collide_cylinder_cylinder(
    ca: Vec3,
    ra: f32,
    hha: f32,
    qa: Quat,
    cb: Vec3,
    rb: f32,
    hhb: f32,
    qb: Quat,
) -> Option<ContactManifold> {
    if cylinder_should_swap(ca, ra, hha, qa, cb, rb, hhb, qb) {
        return collide_cylinder_cylinder_ordered(cb, rb, hhb, qb, ca, ra, hha, qa)
            .map(ContactManifold::flipped);
    }
    collide_cylinder_cylinder_ordered(ca, ra, hha, qa, cb, rb, hhb, qb)
}

#[allow(clippy::too_many_arguments)]
fn collide_cylinder_cylinder_ordered(
    ca: Vec3,
    ra: f32,
    hha: f32,
    qa: Quat,
    cb: Vec3,
    rb: f32,
    hhb: f32,
    qb: Quat,
) -> Option<ContactManifold> {
    let cca = v3_to_f64(ca);
    let rra = f64::from(ra);
    let hh_a = f64::from(hha);
    let qqa = quat_to_f64(qa);

    let ccb = v3_to_f64(cb);
    let rrb = f64::from(rb);
    let hh_b = f64::from(hhb);
    let qqb = quat_to_f64(qb);

    let prim_a = ConvexPrim::Cylinder {
        center: cca,
        radius: rra,
        half_height: hh_a,
        rot: qqa,
    };
    let prim_b = ConvexPrim::Cylinder {
        center: ccb,
        radius: rrb,
        half_height: hh_b,
        rot: qqb,
    };

    let (normal, depth, default_pt) = gjk_epa(&prim_a, &prim_b)?;

    let [_, ay_a, _] = quat_basis_columns(qqa);
    let [_, ay_b, _] = quat_basis_columns(qqb);
    let mut point = default_pt;

    // Flat cap-on-cap stacking: center contact point on the exact 2D overlap lens midpoint.
    if dot3(ay_a, normal).abs() > 0.9995 && dot3(ay_b, normal).abs() > 0.9995 {
        let cap_a = add3(cca, scale3(normal, -hh_a));
        let cap_b = add3(ccb, scale3(normal, hh_b));
        let plane_d = 0.5 * (dot3(cap_a, normal) + dot3(cap_b, normal));
        let pa = add3(cap_a, scale3(normal, plane_d - dot3(cap_a, normal)));
        let pb = add3(cap_b, scale3(normal, plane_d - dot3(cap_b, normal)));

        let delta = sub3(pb, pa);
        let sep = len3(delta);
        if sep <= 1e-12 || sep + rra <= rrb {
            point = pa;
        } else if sep + rrb <= rra {
            point = pb;
        } else {
            let s_mid = 0.5 * ((sep - rrb) + rra);
            point = add3(pa, scale3(delta, s_mid / sep));
        }
    }

    Some(ContactManifold {
        normal: f64_to_v3(normal),
        point: f64_to_v3(point),
        depth: canon_f32(depth as f32),
    })
}

// ---------------------------------------------------------------------------
// 5. Analytic Ray vs. Flat-Ended Cylinder
// ---------------------------------------------------------------------------

/// Analytic ray intersection against a flat-ended finite cylinder (`t ∈ [0, max_dist]`).
///
/// Precondition: `dir` is a unit vector and `rot` is a unit quaternion.
/// Intersects the local `y ∈ [-half_height, +half_height]` slab with the radial
/// cylinder `x^2 + z^2 <= radius^2` in `f64`, returning exact flat-cap or curved-wall
/// unit normals (and `t = 0.0` when the origin starts inside and `max_dist >= 0.0`).
pub fn ray_cylinder(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    center: Vec3,
    radius: f32,
    half_height: f32,
    rot: Quat,
) -> Option<(f32, Vec3)> {
    let max_d = f64::from(max_dist);
    if !max_d.is_finite() || max_d < 0.0 {
        return None;
    }
    let q = quat_to_f64(rot);
    let cc = v3_to_f64(center);
    let cr = f64::from(radius);
    let chh = f64::from(half_height);

    let lo = quat_inv_rotate_f64(q, sub3(v3_to_f64(origin), cc));
    let ld = quat_inv_rotate_f64(q, v3_to_f64(dir));

    // Inside-start check: return t = 0.0 with nearest surface outward normal.
    let rho0_sq = lo[0] * lo[0] + lo[2] * lo[2];
    if lo[1].abs() <= chh && rho0_sq <= cr * cr {
        let rho0 = rho0_sq.sqrt();
        let d_top = chh - lo[1];
        let d_bot = chh + lo[1];
        let d_side = cr - rho0;
        let (d_cap, cap_sign) = if d_top <= d_bot {
            (d_top, 1.0)
        } else {
            (d_bot, -1.0)
        };
        let local_n = if d_cap <= d_side {
            [0.0, cap_sign, 0.0]
        } else if rho0 > 1e-12 {
            [lo[0] / rho0, 0.0, lo[2] / rho0]
        } else {
            scale3(ld, -1.0)
        };
        let world_n =
            try_norm3(quat_rotate_f64(q, local_n)).unwrap_or(scale3(v3_to_f64(dir), -1.0));
        return Some((0.0, f64_to_v3(world_n)));
    }

    // 1. Intersect Y slab `[-chh, +chh]`.
    let mut t_min = 0.0_f64;
    let mut t_max = max_d;
    let mut cap_entry_sign: Option<f64> = None;

    if ld[1].abs() <= 1e-12 {
        if lo[1] < -chh || lo[1] > chh {
            return None;
        }
    } else {
        let inv_dy = 1.0 / ld[1];
        let mut ty0 = (-chh - lo[1]) * inv_dy;
        let mut ty1 = (chh - lo[1]) * inv_dy;
        let mut n_sign = -1.0_f64;
        if ty0 > ty1 {
            core::mem::swap(&mut ty0, &mut ty1);
            n_sign = 1.0;
        }
        if ty0 > t_min {
            t_min = ty0;
            cap_entry_sign = Some(n_sign);
        }
        t_max = dmath::min_f64(t_max, ty1);
        if t_min > t_max {
            return None;
        }
    }

    // 2. Intersect infinite radial cylinder `x^2 + z^2 <= cr^2` (cancellation-safe).
    let qa = ld[0] * ld[0] + ld[2] * ld[2];
    if qa <= 1e-24 {
        if rho0_sq > cr * cr {
            return None;
        }
    } else {
        let d_len = qa.sqrt();
        let ux = ld[0] / d_len;
        let uz = ld[2] / d_len;
        let s_ca = -(lo[0] * ux + lo[2] * uz);
        let px = lo[0] + ux * s_ca;
        let pz = lo[2] + uz * s_ca;
        let perp_sq = px * px + pz * pz;
        let r_sq = cr * cr;
        if perp_sq > r_sq {
            return None;
        }
        let s_hc = dmath::max_f64(r_sq - perp_sq, 0.0).sqrt();
        let tr0 = (s_ca - s_hc) / d_len;
        let tr1 = (s_ca + s_hc) / d_len;
        if tr0 > t_min {
            t_min = tr0;
            cap_entry_sign = None;
        }
        t_max = dmath::min_f64(t_max, tr1);
        if t_min > t_max {
            return None;
        }
    }

    if !t_min.is_finite() || t_min < 0.0 || t_min > max_d {
        return None;
    }

    let local_n = if let Some(sign) = cap_entry_sign {
        [0.0, sign, 0.0]
    } else {
        let hx = lo[0] + ld[0] * t_min;
        let hz = lo[2] + ld[2] * t_min;
        let rho = (hx * hx + hz * hz).sqrt();
        if rho > 1e-12 {
            [hx / rho, 0.0, hz / rho]
        } else {
            scale3(ld, -1.0)
        }
    };

    let world_n = try_norm3(quat_rotate_f64(q, local_n)).unwrap_or(scale3(v3_to_f64(dir), -1.0));
    Some((canonical_toi(t_min as f32), f64_to_v3(world_n)))
}
