//! Continuous (swept) first-contact narrowphase queries.
//!
//! All solvers execute strictly in portable IEEE-754 `f64` scalar arithmetic
//! (`+`, `-`, `*`, `/`, `sqrt`, and `scrim_math::dmath::{min_f64, max_f64, clamp_f64}`)
//! with zero platform `libm`, hardware FMA, transcendentals, or SIMD reductions so
//! results match bit-for-bit across `x86_64` and `arm64` (`dev == release`).

use scrim_core::glam::Vec3;
use scrim_math::{bits::canonical_f32, dmath};

/// Minimum grazing-tangent distance tolerance (in meters) used by
/// [`sweep_capsule_sphere`] when no exact `dist(t) <= cap_r + sphere_r` contact
/// exists on `t ∈ [0.0, 1.0]`.
///
/// The effective tangent band is
/// `max(SWEEP_TANGENT_TOLERANCE, 4 * f32::EPSILON * (cap_r + sphere_r))`,
/// absorbing `f32` input rounding on rotated or summed-radius tangents without
/// biasing transverse first-contact times.
pub const SWEEP_TANGENT_TOLERANCE: f32 = 1e-6;

/// First-contact witness returned by [`sweep_capsule_sphere`].
///
/// At normalized time `t ∈ [0.0, 1.0]`, the linearly interpolated capsule
/// endpoints are `a(t) = cap_a0 + (cap_a1 - cap_a0) * t` and
/// `b(t) = cap_b0 + (cap_b1 - cap_b0) * t`, and the closest centerline point on
/// the segment is `segment_point = a(t) + (b(t) - a(t)) * u` (`u ∈ [0.0, 1.0]`).
///
/// Convention matches [`crate::geometry::ContactManifold`]: `normal` is a unit
/// vector pointing from the sphere (`B`) toward the capsule (`A`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleSphereSweepHit {
    /// Earliest normalized contact time in `[0.0, 1.0]`.
    pub t: f32,
    /// Normalized segment parameter in `[0.0, 1.0]` along `[a(t), b(t)]`.
    pub u: f32,
    /// World-space contact witness point (`sphere_c + normal * (sphere_r - 0.5 * depth)`).
    /// On surface first contact (`depth == 0.0`), this lies on the sphere surface at
    /// `sphere_c + normal * sphere_r`.
    pub point: Vec3,
    /// Closest point on the swept capsule centerline `[a(t), b(t)]` at time `t`.
    pub segment_point: Vec3,
    /// Unit contact normal pointing from the sphere toward the capsule.
    pub normal: Vec3,
    /// Penetration depth (`>= 0.0`): `0.0` for surface first contact (`t > 0.0` or
    /// grazing tangent), `> 0.0` when already overlapping at `t == 0.0`.
    pub depth: f32,
}

/// Computes the earliest continuous contact between a linearly moving capsule
/// segment and a stationary sphere over normalized time `t ∈ [0.0, 1.0]`.
///
/// Each capsule endpoint moves linearly and independently over the interval:
/// `a(t) = cap_a0 + (cap_a1 - cap_a0) * t` and
/// `b(t) = cap_b0 + (cap_b1 - cap_b0) * t`, which naturally models translating,
/// rotating (tip-sweeping), stretching, and degenerate zero-length tools.
///
/// # Moving Target Sphere Recipe
/// For a sphere moving linearly from `sphere_c0` to `sphere_c1`, transform into
/// the sphere's rest frame by subtracting `dv = sphere_c1 - sphere_c0` from
/// `cap_a1` and `cap_b1`, query against `sphere_c0`, and shift the returned
/// `point` and `segment_point` back into world space by `+ dv * hit.t`.
///
/// # Tolerance & Tie-Breaking Contract
/// - **Invalid inputs:** Returns `None` if any coordinate or radius is non-finite,
///   if `cap_r < 0.0` or `sphere_r < 0.0`, if `cap_r + sphere_r` overflows `f32`,
///   or if the reconstructed world witness point overflows `f32`.
/// - **Zero-bias exact contact first:** Solves exact `dist(t) <= cap_r + sphere_r`
///   in scale-normalized `f64` algebra (endpoint quadratics at `u = 0` and
///   `u = 1` plus the exact interior quartic
///   `Q(t) = |A(t) × D(t)|² - R² |D(t)|²` partitioned by all roots of
///   `N(t) = -A(t)·D(t)`, `M(t) = B(t)·D(t)`, and `Q'(t)`). Transverse and
///   penetrating hits incur zero radius inflation bias; initial overlap returns
///   `t = 0.0` with `depth >= 0.0`.
/// - **Grazing tangent fallback:** Only when no exact `dist(t) <= R` contact
///   exists on `[0.0, 1.0]`, finds the earliest connected grazing encounter
///   `[t_enter, t_exit]` where `dist(t) <= R + tol`
///   (`tol = max(SWEEP_TANGENT_TOLERANCE, 4 * f32::EPSILON * R)`), and returns
///   the exact closest-approach minimizer within that earliest grazing encounter
///   (solving all exact critical points of `dist²(t) = |A×D|² / |D|²`, degree 5,
///   plus endpoint vertices and boundary transitions) with `depth = 0.0`.
/// - **Deterministic ties:** Ties break by smallest `t`, then smallest `u`
///   (`u = 0.0` when the scaled segment length squared `<= 1e-300`). When the
///   capsule centerline passes through the sphere center within
///   `min(1e-12 * scale, 1e-6 * R)` (or `1e-12 * scale` when `R == 0`), `normal`
///   falls back to normalized `-vel_at_u` (opposing local sweep motion at `u`),
///   and finally to `Vec3::Y` when stationary.
#[must_use]
pub fn sweep_capsule_sphere(
    cap_a0: Vec3,
    cap_b0: Vec3,
    cap_a1: Vec3,
    cap_b1: Vec3,
    cap_r: f32,
    sphere_c: Vec3,
    sphere_r: f32,
) -> Option<CapsuleSphereSweepHit> {
    if !vec3_finite(cap_a0)
        || !vec3_finite(cap_b0)
        || !vec3_finite(cap_a1)
        || !vec3_finite(cap_b1)
        || !vec3_finite(sphere_c)
        || !cap_r.is_finite()
        || !sphere_r.is_finite()
        || cap_r < 0.0
        || sphere_r < 0.0
        || !(cap_r + sphere_r).is_finite()
    {
        return None;
    }

    let sc = to_f64(sphere_c);
    let a0_w = sub(to_f64(cap_a0), sc);
    let b0_w = sub(to_f64(cap_b0), sc);
    let va_w = sub(to_f64(cap_a1), to_f64(cap_a0));
    let vb_w = sub(to_f64(cap_b1), to_f64(cap_b0));
    let d0_w = sub(to_f64(cap_b0), to_f64(cap_a0));
    let vd_w = sub(vb_w, va_w);
    let r_sum = f64::from(cap_r) + f64::from(sphere_r);

    let scale = max_abs_all(&[a0_w, b0_w, va_w, vb_w, d0_w, vd_w], r_sum);
    if scale == 0.0 {
        return Some(CapsuleSphereSweepHit {
            t: 0.0,
            u: 0.0,
            point: canonical_vec3(sphere_c),
            segment_point: canonical_vec3(sphere_c),
            normal: Vec3::Y,
            depth: 0.0,
        });
    }

    let inv_s = 1.0 / scale;
    let problem = ScaledSweep {
        a0: mul(a0_w, inv_s),
        b0: mul(b0_w, inv_s),
        va: mul(va_w, inv_s),
        vb: mul(vb_w, inv_s),
        d0: mul(d0_w, inv_s),
        vd: mul(vd_w, inv_s),
    };
    let r_s = r_sum * inv_s;
    let r_sq_s = r_s * r_s;

    // Stage 1: exact inclusive contact `dist(t) <= R` (zero radius bias).
    if let Some(t_hit) = problem.earliest_exact_contact(r_sq_s) {
        return build_hit(
            t_hit, scale, sc, a0_w, va_w, d0_w, vd_w, r_sum, sphere_r, false,
        );
    }

    // Stage 2: earliest grazing tangent encounter within `tol` of `R`.
    let tol_w = dmath::max_f64(
        f64::from(SWEEP_TANGENT_TOLERANCE),
        4.0 * f64::from(f32::EPSILON) * r_sum,
    );
    let r_tol_s = (r_sum + tol_w) * inv_s;
    let r_tol_sq_s = r_tol_s * r_tol_s;
    if let Some(t_tangent) = problem.earliest_tangent_minimum(r_tol_sq_s) {
        return build_hit(
            t_tangent, scale, sc, a0_w, va_w, d0_w, vd_w, r_sum, sphere_r, true,
        );
    }

    None
}

#[derive(Clone, Copy)]
struct ScaledSweep {
    a0: [f64; 3],
    b0: [f64; 3],
    va: [f64; 3],
    vb: [f64; 3],
    d0: [f64; 3],
    vd: [f64; 3],
}

impl ScaledSweep {
    /// Evaluates `(u, dist_sq)` of the closest point on `[A(t), B(t)]` to the origin.
    #[inline]
    fn eval_closest(&self, t: f64) -> (f64, f64) {
        let a = add_scaled(self.a0, self.va, t);
        let d = add_scaled(self.d0, self.vd, t);
        let d_sq = dot(d, d);
        if d_sq <= 1e-300 {
            return (0.0, dot(a, a));
        }
        let u = dmath::clamp_f64(-dot(a, d) / d_sq, 0.0, 1.0);
        let p = add_scaled(a, d, u);
        (u, dot(p, p))
    }

    /// Evaluates `N(t) = -(A(t) · D(t))` and `M(t) = B(t) · D(t)` directly.
    #[inline]
    fn eval_nm(&self, t: f64) -> (f64, f64) {
        let a = add_scaled(self.a0, self.va, t);
        let b = add_scaled(self.b0, self.vb, t);
        let d = add_scaled(self.d0, self.vd, t);
        (-dot(a, d), dot(b, d))
    }

    /// Computes `(P, S)` where `P(t) = |A(t) × D(t)|²` (degree 4) and
    /// `S(t) = |D(t)|²` (degree 2).
    fn ps_polys(&self) -> ([f64; 5], [f64; 3]) {
        let c0 = cross(self.a0, self.d0);
        let c1 = add(cross(self.a0, self.vd), cross(self.va, self.d0));
        let c2 = cross(self.va, self.vd);

        let p = [
            dot(c0, c0),
            2.0 * dot(c0, c1),
            dot(c1, c1) + 2.0 * dot(c0, c2),
            2.0 * dot(c1, c2),
            dot(c2, c2),
        ];
        let s = [
            dot(self.d0, self.d0),
            2.0 * dot(self.d0, self.vd),
            dot(self.vd, self.vd),
        ];
        (p, s)
    }

    /// Computes quartic coefficients `[k0, k1, k2, k3, k4]` of
    /// `Q(t) = |A(t) × D(t)|² - r_sq * |D(t)|²`.
    fn quartic_coeffs(&self, r_sq: f64) -> [f64; 5] {
        let (p, s) = self.ps_polys();
        [
            p[0] - r_sq * s[0],
            p[1] - r_sq * s[1],
            p[2] - r_sq * s[2],
            p[3],
            p[4],
        ]
    }

    /// Computes degree-5 numerator `R(t) = P'(t) S(t) - P(t) S'(t)` of
    /// `d/dt [|A(t) × D(t)|² / |D(t)|²]`, whose roots in `(0, 1)` contain every
    /// interior critical point of the true squared distance `dist²(t)`.
    fn interior_dist_deriv_poly(&self) -> [f64; 6] {
        let (q, s) = self.ps_polys();
        [
            q[1] * s[0] - q[0] * s[1],
            2.0 * (q[2] * s[0] - q[0] * s[2]),
            3.0 * q[3] * s[0] + q[2] * s[1] - q[1] * s[2],
            4.0 * q[4] * s[0] + 2.0 * q[3] * s[1],
            3.0 * q[4] * s[1] + q[3] * s[2],
            2.0 * q[4] * s[2],
        ]
    }

    /// Collects all sorted, deduplicated breakpoints in `[0.0, 1.0]` partitioning
    /// the sweep into smooth intervals where:
    /// - the interior domain indicators `N(t)` and `M(t)` do not change sign,
    /// - `|D(t)|²`, `|A(t)|²`, and `|B(t)|²` are monotonic, and
    /// - the interior quartic `Q(t)` is monotonic.
    fn collect_breakpoints(&self, r_sq: f64) -> ([f64; 24], usize) {
        let mut pts = [0.0_f64; 24];
        let mut len = 0usize;
        let mut push = |t: f64| {
            if t.is_finite() && (0.0..=1.0).contains(&t) && len < pts.len() {
                pts[len] = t;
                len += 1;
            }
        };

        push(0.0);
        push(1.0);

        // Endpoint distance vertices (monotonic split for |A(t)|² and |B(t)|²).
        let va_sq = dot(self.va, self.va);
        if va_sq > 1e-300 {
            push(-dot(self.a0, self.va) / va_sq);
        }
        let vb_sq = dot(self.vb, self.vb);
        if vb_sq > 1e-300 {
            push(-dot(self.b0, self.vb) / vb_sq);
        }
        // Segment length minimizer (catches degenerate collapse |D(t)| == 0).
        let vd_sq = dot(self.vd, self.vd);
        if vd_sq > 1e-300 {
            push(-dot(self.d0, self.vd) / vd_sq);
        }

        // Roots of N(t) = -(A(t) · D(t)) = n2 t² + n1 t + n0.
        let n0 = -dot(self.a0, self.d0);
        let n1 = -(dot(self.a0, self.vd) + dot(self.va, self.d0));
        let n2 = -dot(self.va, self.vd);
        let (n_roots, n_cnt) = solve_quadratic_in_unit(n2, n1, n0);
        for &r in &n_roots[..n_cnt] {
            push(r);
        }

        // Roots of M(t) = B(t) · D(t) = m2 t² + m1 t + m0.
        let m0 = dot(self.b0, self.d0);
        let m1 = dot(self.b0, self.vd) + dot(self.vb, self.d0);
        let m2 = dot(self.vb, self.vd);
        let (m_roots, m_cnt) = solve_quadratic_in_unit(m2, m1, m0);
        for &r in &m_roots[..m_cnt] {
            push(r);
        }

        // Roots of Q'(t) = 0 and Q''(t) = 0 (makes Q monotonic on every subinterval).
        let q = self.quartic_coeffs(r_sq);
        let qp = [q[1], 2.0 * q[2], 3.0 * q[3], 4.0 * q[4]];
        let (q_roots, q_cnt) = solve_poly_roots_in_unit(&qp);
        for &r in &q_roots[..q_cnt] {
            push(r);
        }
        let (q_inf, inf_cnt) = solve_quadratic_in_unit(12.0 * q[4], 6.0 * q[3], 2.0 * q[2]);
        for &r in &q_inf[..inf_cnt] {
            push(r);
        }

        let out_len = sort_and_dedup(&mut pts, len);
        if out_len > 0 {
            pts[0] = 0.0;
            pts[out_len - 1] = 1.0;
        }
        (pts, out_len)
    }

    /// Returns the earliest `t ∈ [0.0, 1.0]` with `eval_closest(t).1 <= r_sq`.
    fn earliest_exact_contact(&self, r_sq: f64) -> Option<f64> {
        // Immediate check at t = 0.0 (initial overlap / initial touch).
        if self.eval_closest(0.0).1 <= r_sq {
            return Some(0.0);
        }

        // Exact cancellation-free endpoint entry times at u = 0 and u = 1.
        let mut best: Option<f64> = None;
        for (p0, vp) in [(self.a0, self.va), (self.b0, self.vb)] {
            if let Some(t_ep) = earliest_point_sphere_contact(p0, vp, r_sq) {
                best = Some(match best {
                    Some(b) => dmath::min_f64(b, t_ep),
                    None => t_ep,
                });
            }
        }

        // Scan interior intervals in strict ascending time order.
        let (pts, count) = self.collect_breakpoints(r_sq);
        for idx in 0..count.saturating_sub(1) {
            let lo = pts[idx];
            let hi = pts[idx + 1];
            if let Some(b) = best
                && lo >= b
            {
                break;
            }
            if self.eval_closest(lo).1 <= r_sq {
                best = Some(match best {
                    Some(b) => dmath::min_f64(b, lo),
                    None => lo,
                });
                break;
            }
            let mid = 0.5 * (lo + hi);
            let (n_mid, m_mid) = self.eval_nm(mid);
            if n_mid <= 0.0 || m_mid <= 0.0 {
                continue;
            }
            if self.eval_closest(hi).1 <= r_sq {
                let mut a = lo;
                let mut b = hi;
                for _ in 0..64 {
                    let m = 0.5 * (a + b);
                    if self.eval_closest(m).1 <= r_sq {
                        b = m;
                    } else {
                        a = m;
                    }
                }
                best = Some(match best {
                    Some(prev) => dmath::min_f64(prev, b),
                    None => b,
                });
                break;
            }
        }

        if best.is_none() && self.eval_closest(1.0).1 <= r_sq {
            return Some(1.0);
        }
        best
    }

    /// Finds the earliest connected grazing encounter `[t_enter, t_exit]` where
    /// `eval_closest(t).1 <= r_tol_sq` and returns the exact earliest minimizer
    /// of `eval_closest(t).1` within `[t_enter, t_exit]` by evaluating every
    /// algebraic critical point of `dist²(t)` inside that interval (endpoints,
    /// `u = 0` / `u = 1` vertices, `N = 0` / `M = 0` / `|D|²` transitions, and
    /// all real roots of the degree-5 rational derivative `P'(t) S(t) - P(t) S'(t) = 0`).
    fn earliest_tangent_minimum(&self, r_tol_sq: f64) -> Option<f64> {
        let t_enter = self.earliest_exact_contact(r_tol_sq)?;
        let (pts, count) = self.collect_breakpoints(r_tol_sq);

        // Locate the exact exit time `t_exit` of the earliest connected component
        // `[t_enter, t_exit]` staying inside `eval_closest(t).1 <= r_tol_sq`.
        let mut t_exit = t_enter;
        for idx in 0..count.saturating_sub(1) {
            let mut lo = pts[idx];
            let hi = pts[idx + 1];
            if hi <= t_enter {
                continue;
            }
            if lo < t_enter {
                lo = t_enter;
            }
            if self.eval_closest(hi).1 <= r_tol_sq {
                t_exit = hi;
            } else {
                // `eval_closest(t).1 - r_tol_sq` crosses monotonically from `<= 0` to `> 0` on `[lo, hi]`.
                let mut a = lo;
                let mut b = hi;
                for _ in 0..64 {
                    let m = 0.5 * (a + b);
                    if self.eval_closest(m).1 <= r_tol_sq {
                        a = m;
                    } else {
                        b = m;
                    }
                }
                t_exit = a;
                break;
            }
        }

        // Gather every exact candidate minimizer in `[t_enter, t_exit]`:
        // boundary endpoints, all sweep breakpoints (including `|A|²`, `|B|²`, `|D|²`
        // vertices and `N=0`/`M=0` switches), plus all real roots of `P'S - PS' = 0`.
        let mut candidates = [0.0_f64; 44];
        let mut c_len = 0usize;
        let mut push_cand = |t: f64| {
            if t.is_finite() && t >= t_enter && t <= t_exit && c_len < candidates.len() {
                candidates[c_len] = t;
                c_len += 1;
            }
        };
        push_cand(t_enter);
        push_cand(t_exit);
        for &p in &pts[..count] {
            push_cand(p);
        }
        let deriv_poly = self.interior_dist_deriv_poly();
        let (deriv_roots, d_cnt) = solve_poly_roots_in_unit(&deriv_poly);
        for &r in &deriv_roots[..d_cnt] {
            push_cand(r);
        }

        let c_count = sort_and_dedup(&mut candidates, c_len);
        // Evaluate in strict ascending time order so equal-distance ties keep smallest `t`.
        let mut best_t = candidates[0];
        let mut best_d2 = self.eval_closest(best_t).1;
        for &t in &candidates[1..c_count] {
            let d2 = self.eval_closest(t).1;
            if d2 < best_d2 {
                best_d2 = d2;
                best_t = t;
            }
        }
        Some(best_t)
    }
}

/// Exact cancellation-free earliest `t ∈ [0.0, 1.0]` where `|p0 + t * vp|² <= r_sq`.
fn earliest_point_sphere_contact(p0: [f64; 3], vp: [f64; 3], r_sq: f64) -> Option<f64> {
    let p0_sq = dot(p0, p0);
    if p0_sq <= r_sq {
        return Some(0.0);
    }
    let vp_sq = dot(vp, vp);
    if vp_sq <= 1e-300 {
        return None;
    }
    let b_half = -dot(p0, vp);
    let t_closest = b_half / vp_sq;
    if !t_closest.is_finite() {
        return None;
    }
    let t_clamped = dmath::clamp_f64(t_closest, 0.0, 1.0);
    let p_min = add_scaled(p0, vp, t_clamped);
    if dot(p_min, p_min) > r_sq {
        return None;
    }
    // `p0_sq > r_sq` and `dot(p_min, p_min) <= r_sq`, so `b_half > 0.0` and `t_closest > 0.0`.
    // Use the Citardauq conjugate `(p0_sq - r_sq) / (b_half + sqrt(vp_sq * max(r_sq - perp_sq, 0)))`
    // so both denominator terms are non-negative (zero cancellation even when `t_closest >> 1`).
    let p_vertex = add_scaled(p0, vp, t_closest);
    let perp_sq = dot(p_vertex, p_vertex);
    let disc_sqrt = (vp_sq * dmath::max_f64(r_sq - perp_sq, 0.0)).sqrt();
    let denom = b_half + disc_sqrt;
    let t_hit = if denom > 1e-300 {
        dmath::clamp_f64((p0_sq - r_sq) / denom, 0.0, 1.0)
    } else {
        t_clamped
    };
    Some(t_hit)
}

/// Solves `c2 t² + c1 t + c0 = 0` for real roots strictly in `(0.0, 1.0)`,
/// sorted ascending, using the cancellation-free Citardauq formula.
fn solve_quadratic_in_unit(c2: f64, c1: f64, c0: f64) -> ([f64; 2], usize) {
    let mut out = [0.0_f64; 2];
    let mut cnt = 0usize;
    let mag = dmath::max_f64(dmath::max_f64(c2.abs(), c1.abs()), c0.abs());
    if mag == 0.0 {
        return (out, 0);
    }
    if c2.abs() <= 1e-14 * mag {
        if c1.abs() > 1e-14 * mag {
            let r = -c0 / c1;
            if r > 0.0 && r < 1.0 {
                out[0] = r;
                cnt = 1;
            }
        }
        return (out, cnt);
    }

    let disc = c1 * c1 - 4.0 * c2 * c0;
    if disc < 0.0 {
        // Near-zero negative discriminant: still emit the vertex as a safe breakpoint.
        if disc >= -1e-12 * mag * mag {
            let r = -c1 / (2.0 * c2);
            if r > 0.0 && r < 1.0 {
                out[0] = r;
                cnt = 1;
            }
        }
        return (out, cnt);
    }

    let s = disc.sqrt();
    let q = -0.5 * (c1 + if c1 >= 0.0 { s } else { -s });
    let (r1, r2) = if q.abs() > 0.0 {
        (q / c2, c0 / q)
    } else {
        (0.0, 0.0)
    };

    for r in [r1, r2] {
        if r.is_finite() && r > 0.0 && r < 1.0 && (cnt == 0 || (r - out[0]).abs() > 1e-15) {
            out[cnt] = r;
            cnt += 1;
        }
    }
    if cnt == 2 && out[0] > out[1] {
        out.swap(0, 1);
    }
    (out, cnt)
}

/// Evaluates `coeffs[0] + coeffs[1] t + ... + coeffs[n-1] t^{n-1}` via Horner's rule.
#[inline]
fn eval_poly(coeffs: &[f64], t: f64) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * t + c;
    }
    acc
}

/// Finds all real roots strictly inside `(0.0, 1.0)` of a polynomial
/// `p(t) = c[0] + c[1] t + ... + c[deg] t^deg` (`deg <= 5`) using an exact
/// recursive derivative-Rolle isolation cascade + 64-iteration `f64` bisection.
///
/// Sign-changing brackets are bisected first (guaranteed `<= deg <= 5`) so
/// genuine simple roots can never be evicted by clustered critical points;
/// interior critical points are appended afterwards only when `p(c) == 0.0` or
/// when `|p(c)| <= 1e-13 * mag` with neither adjacent bracket changing sign
/// (even-multiplicity tangent roots).
fn solve_poly_roots_in_unit(coeffs: &[f64]) -> ([f64; 16], usize) {
    let mut out = [0.0_f64; 16];
    let mut mag = 0.0_f64;
    for &c in coeffs {
        mag = dmath::max_f64(mag, c.abs());
    }
    if mag == 0.0 {
        return (out, 0);
    }

    // Trim negligible leading terms to find effective degree.
    let mut deg = coeffs.len().saturating_sub(1);
    while deg > 0 && coeffs[deg].abs() <= 1e-14 * mag {
        deg -= 1;
    }
    if deg == 0 {
        return (out, 0);
    }
    if deg == 1 {
        let r = -coeffs[0] / coeffs[1];
        if r.is_finite() && r > 0.0 && r < 1.0 {
            out[0] = r;
            return (out, 1);
        }
        return (out, 0);
    }
    if deg == 2 {
        let (q_roots, q_cnt) = solve_quadratic_in_unit(coeffs[2], coeffs[1], coeffs[0]);
        out[..q_cnt].copy_from_slice(&q_roots[..q_cnt]);
        return (out, q_cnt);
    }

    // Derivative p'(t) has degree `deg - 1 <= 4`.
    let mut deriv = [0.0_f64; 5];
    for i in 0..deg {
        deriv[i] = ((i + 1) as f64) * coeffs[i + 1];
    }
    let (crit, crit_cnt) = solve_poly_roots_in_unit(&deriv[..deg]);

    // Partition [0, 1] by all critical points of p(t) so p is strictly monotonic on each bracket.
    let mut brackets = [0.0_f64; 18];
    let mut b_len = 0usize;
    brackets[b_len] = 0.0;
    b_len += 1;
    for &c in &crit[..crit_cnt] {
        if b_len + 1 < brackets.len() {
            brackets[b_len] = c;
            b_len += 1;
        }
    }
    brackets[b_len] = 1.0;
    b_len += 1;

    let p_slice = &coeffs[..=deg];
    let mut vals = [0.0_f64; 18];
    for i in 0..b_len {
        vals[i] = eval_poly(p_slice, brackets[i]);
    }

    let mut out_len = 0usize;
    let mut push_root = |r: f64| {
        if r.is_finite() && r > 0.0 && r < 1.0 && out_len < out.len() {
            out[out_len] = r;
            out_len += 1;
        }
    };

    // Pass 1: bisect every sign-changing monotonic bracket first so simple roots cannot be evicted.
    let mut bracket_changed = [false; 17];
    for idx in 0..b_len - 1 {
        let fa = vals[idx];
        let fb = vals[idx + 1];
        if (fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0) {
            bracket_changed[idx] = true;
            let mut lo = brackets[idx];
            let mut hi = brackets[idx + 1];
            let mut flo = fa;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                let fmid = eval_poly(p_slice, mid);
                if (flo < 0.0) == (fmid < 0.0) {
                    lo = mid;
                    flo = fmid;
                } else {
                    hi = mid;
                }
            }
            push_root(0.5 * (lo + hi));
        }
    }

    // Pass 2: emit interior critical points only for exact zeros or genuine same-sign tangent touches.
    for i in 1..b_len - 1 {
        let fc = vals[i];
        if fc == 0.0 || (fc.abs() <= 1e-13 * mag && !bracket_changed[i - 1] && !bracket_changed[i])
        {
            push_root(brackets[i]);
        }
    }

    let final_len = sort_and_dedup(&mut out, out_len);
    (out, final_len)
}

/// Deterministic in-place insertion sort and `1e-15` deduplication on `pts[..len]`.
fn sort_and_dedup(pts: &mut [f64], len: usize) -> usize {
    for i in 1..len {
        let key = pts[i];
        let mut j = i;
        while j > 0 && pts[j - 1] > key {
            pts[j] = pts[j - 1];
            j -= 1;
        }
        pts[j] = key;
    }
    let mut out_len = 0usize;
    for i in 0..len {
        if out_len == 0 || pts[i] - pts[out_len - 1] > 1e-15 {
            pts[out_len] = pts[i];
            out_len += 1;
        }
    }
    out_len
}

#[allow(clippy::too_many_arguments)]
fn build_hit(
    t_hit: f64,
    scale: f64,
    sphere_c: [f64; 3],
    a0_w: [f64; 3],
    va_w: [f64; 3],
    d0_w: [f64; 3],
    vd_w: [f64; 3],
    r_sum: f64,
    sphere_r: f32,
    is_tangent_fallback: bool,
) -> Option<CapsuleSphereSweepHit> {
    let t_clamped = dmath::clamp_f64(t_hit, 0.0, 1.0);
    let a_t = add_scaled(a0_w, va_w, t_clamped);
    let d_t = add_scaled(d0_w, vd_w, t_clamped);
    let d_sq = dot(d_t, d_t);
    let inv_s = 1.0 / scale;
    let u = if d_sq * inv_s * inv_s <= 1e-300 {
        0.0
    } else {
        dmath::clamp_f64(-dot(a_t, d_t) / d_sq, 0.0, 1.0)
    };
    let delta = add_scaled(a_t, d_t, u);
    let dist = dot(delta, delta).sqrt();
    let center_eps = if r_sum > 0.0 {
        dmath::min_f64(1e-12 * scale, 1e-6 * r_sum)
    } else {
        1e-12 * scale
    };

    let normal_f64 = if dist > center_eps {
        mul(delta, 1.0 / dist)
    } else {
        let vel_u = add_scaled(va_w, vd_w, u);
        let vel_len = dot(vel_u, vel_u).sqrt();
        if vel_len > 1e-30 {
            mul(vel_u, -1.0 / vel_len)
        } else {
            [0.0, 1.0, 0.0]
        }
    };

    let depth_f64 = if !is_tangent_fallback && t_clamped == 0.0 {
        dmath::max_f64(r_sum - dist, 0.0)
    } else {
        0.0
    };

    let seg_pt_f64 = add(sphere_c, delta);
    let pt_f64 = add_scaled(sphere_c, normal_f64, f64::from(sphere_r) - 0.5 * depth_f64);

    let point = to_canonical_vec3(pt_f64);
    let segment_point = to_canonical_vec3(seg_pt_f64);
    let normal = to_canonical_vec3(normal_f64);
    let depth = canonical_f32(depth_f64 as f32);
    if !vec3_finite(point)
        || !vec3_finite(segment_point)
        || !vec3_finite(normal)
        || !depth.is_finite()
    {
        return None;
    }

    Some(CapsuleSphereSweepHit {
        t: canonical_f32(t_clamped as f32),
        u: canonical_f32(u as f32),
        point,
        segment_point,
        normal,
        depth,
    })
}

#[inline]
fn vec3_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn to_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[inline]
fn canonical_vec3(v: Vec3) -> Vec3 {
    Vec3::new(canonical_f32(v.x), canonical_f32(v.y), canonical_f32(v.z))
}

#[inline]
fn to_canonical_vec3(v: [f64; 3]) -> Vec3 {
    Vec3::new(
        canonical_f32(v[0] as f32),
        canonical_f32(v[1] as f32),
        canonical_f32(v[2] as f32),
    )
}

#[inline]
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn add_scaled(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn max_abs_all(vecs: &[[f64; 3]], extra: f64) -> f64 {
    let mut m = extra.abs();
    for v in vecs {
        m = dmath::max_f64(m, v[0].abs());
        m = dmath::max_f64(m, v[1].abs());
        m = dmath::max_f64(m, v[2].abs());
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poly_roots_preserves_isolated_simple_root_alongside_tight_quartic_cluster() {
        // Degree-5 polynomial with 4 clustered roots near 0.087578..0.087579 and an
        // isolated simple root at 0.7163509934798008: Pass 1 must never drop 0.716351.
        let coeffs = [
            -4.214_247_643_730_088e-5,
            0.001_983_611_142_695_783_7,
            -0.035_653_529_468_758_08,
            0.296_968_568_207_988_7,
            -1.066_665_835_391_716_4,
            1.0,
        ];
        let (roots, count) = solve_poly_roots_in_unit(&coeffs);
        assert!(
            roots[..count]
                .iter()
                .any(|&r| (r - 0.716_350_993_479_800_8).abs() < 1e-12),
            "isolated simple root 0.716351 was dropped: {:?}",
            &roots[..count]
        );
        assert!(
            count <= 5,
            "degree-5 polynomial emitted spurious extra roots ({count}): {:?}",
            &roots[..count]
        );

        // Even-multiplicity tangent root (t - 0.3)^2 * (t - 0.7) = -0.063 + 0.51 t - 1.3 t^2 + t^3.
        let tangent_coeffs = [-0.063, 0.51, -1.3, 1.0];
        let (t_roots, t_count) = solve_poly_roots_in_unit(&tangent_coeffs);
        assert_eq!(
            t_count,
            2,
            "expected [0.3, 0.7], got {:?}",
            &t_roots[..t_count]
        );
        assert!((t_roots[0] - 0.3).abs() < 1e-12);
        assert!((t_roots[1] - 0.7).abs() < 1e-12);
    }
}
