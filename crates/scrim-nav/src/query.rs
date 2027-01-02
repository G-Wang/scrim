//! Deterministic 3D navigation spatial queries: nearest polygon lookup, polygon-walk
//! navmesh raycasting, wall-sliding surface clamping, dynamic obstacle footprint checks,
//! deterministic A* corridor search, and exact funnel string-pulling.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::hash::Fnv1a64;
use scrim_math::spatial::quat_rotate_vec3;

use crate::mesh::{
    MAX_POLY_VERTS, NavMesh, NavPoint, NavPoly, tri_area_xz, try_normalize_xz, vec3_len,
    vec3_len_sq,
};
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

struct BoxLocalExact {
    ux: f64,
    uz: f64,
    wx: f64,
    wz: f64,
    shift_a: i32,
    lx: Exp,
    lz: Exp,
    lx_over: Exp,
    lx_under: Exp,
    lz_over: Exp,
    lz_under: Exp,
    dx_out: Exp,
    dz_out: Exp,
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

    #[inline]
    fn vertical_band_f64(&self, margin: f64) -> Option<(f64, f64)> {
        if self.min_y > self.max_y {
            return None;
        }
        let y_lo = self.min_y as f64 - margin;
        let y_hi = self.max_y as f64 + margin;
        (y_lo <= y_hi).then_some((y_lo, y_hi))
    }

    /// Returns `true` if `y` lies within the obstacle's vertical height band (with margin).
    #[inline]
    pub fn overlaps_y(&self, y: f32, margin: f32) -> bool {
        if !y.is_finite()
            || !margin.is_finite()
            || !self.min_y.is_finite()
            || !self.max_y.is_finite()
        {
            return false;
        }
        let Some((y_lo, y_hi)) = self.vertical_band_f64(margin as f64) else {
            return false;
        };
        let yf = y as f64;
        yf >= y_lo && yf <= y_hi
    }

    #[inline]
    pub(crate) fn is_finite_footprint(&self) -> bool {
        self.center.is_finite()
            && self.half_extents.is_finite()
            && self.axis_x.is_finite()
            && self.axis_z.is_finite()
            && self.min_y.is_finite()
            && self.max_y.is_finite()
    }

    /// Provably sound `f64` fast-reject for horizontal point containment against this obstacle's
    /// inflated open footprint (`f32`-derived coordinate domain: all finite inputs lie in
    /// `[-f32::MAX, f32::MAX]`, so intermediate `f64` products stay well below `f64::MAX`).
    /// Returns `true` ONLY when `(px, pz)` is strictly outside the inflated open footprint (or
    /// when an input is non-finite / has negative half-extents / zero-thickness with `r == 0`,
    /// which also yields `None` in the exact fallback). Never trusts `bound_radius_xz` or assumes
    /// unit / orthogonal axes.
    #[inline]
    fn fast_reject_xz_point(&self, px: f64, pz: f64, r_raw: f64) -> bool {
        // Sound even if `r_raw` is `NaN`: `dmath::max_f64(NaN, 0.0) == 0.0`, and any `true`
        // fast-reject returns `None`, matching the exact fallback's non-finite -> `None` contract.
        let r = dmath::max_f64(r_raw, 0.0);
        match self.kind {
            ObstacleShape::Cylinder => {
                let hr = self.half_extents.x as f64;
                if hr < 0.0 || (hr == 0.0 && r == 0.0) {
                    return true;
                }
                let dx = px - self.center.x as f64;
                let dz = pz - self.center.z as f64;
                let r_hi = (hr + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                if dx.abs() > r_hi || dz.abs() > r_hi {
                    return true;
                }
                r_hi >= 1e-150 && dx * dx + dz * dz > r_hi * r_hi * (1.0 + 1e-12)
            }
            ObstacleShape::Box => {
                let hx = self.half_extents.x as f64;
                let hz = self.half_extents.z as f64;
                if hx < 0.0 || hz < 0.0 || (r == 0.0 && (hx == 0.0 || hz == 0.0)) {
                    return true;
                }
                // Sound binary64 forward error bound (no FMA, `f32`-derived domain):
                // `|lx* - lx| <= 5*u*(|px_u| + |pz_u|) + 5*η << 1e-12*(|px_u| + |pz_u|) + f64::MIN_POSITIVE`.
                let ox = px - self.center.x as f64;
                let oz = pz - self.center.z as f64;
                let px_u = ox * (self.axis_x.x as f64);
                let pz_u = oz * (self.axis_x.z as f64);
                let lx = px_u + pz_u;
                let ex = 1e-12 * (px_u.abs() + pz_u.abs()) + f64::MIN_POSITIVE;
                let hx_hi = (hx + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                let lx_lo = lx.abs() - ex;
                if lx_lo > hx_hi {
                    return true;
                }
                let px_w = ox * (self.axis_z.x as f64);
                let pz_w = oz * (self.axis_z.z as f64);
                let lz = px_w + pz_w;
                let ez = 1e-12 * (px_w.abs() + pz_w.abs()) + f64::MIN_POSITIVE;
                let hz_hi = (hz + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                let lz_lo = lz.abs() - ez;
                if lz_lo > hz_hi {
                    return true;
                }
                if r > 0.0 {
                    let dx_lo = lx_lo - (hx * (1.0 + 1e-12) + f64::MIN_POSITIVE);
                    let dz_lo = lz_lo - (hz * (1.0 + 1e-12) + f64::MIN_POSITIVE);
                    if dx_lo > 0.0 && dz_lo > 0.0 {
                        let r_hi = r * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                        if r_hi >= 1e-150
                            && dx_lo * dx_lo + dz_lo * dz_lo > r_hi * r_hi * (1.0 + 1e-12)
                        {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }

    /// Provably sound `f64` fast-reject for horizontal segment `[(sa_x, sa_z), (sb_x, sb_z)]`
    /// against this obstacle's inflated open footprint (`f32`-derived coordinate domain, including
    /// post-`clip_y_plane` `f64` endpoints bounded in `[-f32::MAX, f32::MAX]`). Returns `true`
    /// ONLY when every point on the segment is strictly outside the inflated open footprint (or
    /// when an input is non-finite / has negative half-extents / zero-thickness with `r == 0`,
    /// which also yields `None` in the exact fallback). Never trusts `bound_radius_xz` or assumes
    /// unit / orthogonal axes.
    #[inline]
    fn fast_reject_xz_segment(
        &self,
        sa_x: f64,
        sa_z: f64,
        sb_x: f64,
        sb_z: f64,
        r_raw: f64,
    ) -> bool {
        // Sound even if any input is `NaN`: `dmath::{min_f64, max_f64}` suppressing a single `NaN`
        // can only cause `true` (early `None`), which agrees with the exact fallback's non-finite
        // -> `None` contract.
        let r = dmath::max_f64(r_raw, 0.0);
        match self.kind {
            ObstacleShape::Cylinder => {
                let hr = self.half_extents.x as f64;
                if hr < 0.0 || (hr == 0.0 && r == 0.0) {
                    return true;
                }
                let cx = self.center.x as f64;
                let cz = self.center.z as f64;
                // Stage 1: Sound AABB slab reject (`r_hi >= hr + r` in real arithmetic, and every
                // `1e-12 * sum + f64::MIN_POSITIVE` below exceeds `10*u * sum + 10*η` with no FMA).
                let r_hi = (hr + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                let min_x = dmath::min_f64(sa_x, sb_x);
                let max_x = dmath::max_f64(sa_x, sb_x);
                if min_x - cx > r_hi || max_x - cx < -r_hi {
                    return true;
                }
                let min_z = dmath::min_f64(sa_z, sb_z);
                let max_z = dmath::max_f64(sa_z, sb_z);
                if min_z - cz > r_hi || max_z - cz < -r_hi {
                    return true;
                }
                // Stage 2: Sound Cauchy-Schwarz separating-normal reject for diagonal off-route
                // segments whose AABB overlaps the cylinder.
                let fx = sa_x - cx;
                let fz = sa_z - cz;
                let ex = sb_x - cx;
                let ez = sb_z - cz;
                let vx = sb_x - sa_x;
                let vz = sb_z - sa_z;
                let vv = vx * vx + vz * vz;
                if vv > 0.0 && vv.is_finite() {
                    let t = dmath::clamp_f64(-(fx * vx + fz * vz) / vv, 0.0, 1.0);
                    let nx = fx + t * vx;
                    let nz = fz + t * vz;
                    let n_len_sq = nx * nx + nz * nz;
                    if n_len_sq > 0.0 && n_len_sq.is_finite() {
                        let n_len = n_len_sq.sqrt();
                        let ux = nx / n_len;
                        let uz = nz / n_len;
                        let u_len_hi =
                            (ux * ux + uz * uz).sqrt() * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                        let rhs = r_hi * u_len_hi;
                        let da_p = fx * ux;
                        let da_q = fz * uz;
                        let da_lo =
                            (da_p + da_q) - (1e-12 * (da_p.abs() + da_q.abs()) + f64::MIN_POSITIVE);
                        let db_p = ex * ux;
                        let db_q = ez * uz;
                        let db_lo =
                            (db_p + db_q) - (1e-12 * (db_p.abs() + db_q.abs()) + f64::MIN_POSITIVE);
                        if rhs.is_finite() && da_lo > rhs && db_lo > rhs {
                            return true;
                        }
                    }
                }
                false
            }
            ObstacleShape::Box => {
                let hx = self.half_extents.x as f64;
                let hz = self.half_extents.z as f64;
                if hx < 0.0 || hz < 0.0 || (r == 0.0 && (hx == 0.0 || hz == 0.0)) {
                    return true;
                }
                let cx = self.center.x as f64;
                let cz = self.center.z as f64;
                let ux = self.axis_x.x as f64;
                let uz = self.axis_x.z as f64;

                let dax = sa_x - cx;
                let daz = sa_z - cz;
                let dbx = sb_x - cx;
                let dbz = sb_z - cz;

                // Stage 1: Sound local X slab reject (works for arbitrary finite axes; forward error
                // bound `|l* - l| <= 5*u*(|p_x| + |p_z|) + 5*η << 1e-12*(|p_x| + |p_z|) + MIN_POSITIVE`).
                let pa_ux = dax * ux;
                let pa_uz = daz * uz;
                let lxa = pa_ux + pa_uz;
                let ex_a = 1e-12 * (pa_ux.abs() + pa_uz.abs()) + f64::MIN_POSITIVE;
                let pb_ux = dbx * ux;
                let pb_uz = dbz * uz;
                let lxb = pb_ux + pb_uz;
                let ex_b = 1e-12 * (pb_ux.abs() + pb_uz.abs()) + f64::MIN_POSITIVE;
                let hx_hi = (hx + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                if (lxa - ex_a > hx_hi && lxb - ex_b > hx_hi)
                    || (lxa + ex_a < -hx_hi && lxb + ex_b < -hx_hi)
                {
                    return true;
                }

                // Stage 2: Sound local Z slab reject.
                let wx = self.axis_z.x as f64;
                let wz = self.axis_z.z as f64;
                let pa_wx = dax * wx;
                let pa_wz = daz * wz;
                let lza = pa_wx + pa_wz;
                let ez_a = 1e-12 * (pa_wx.abs() + pa_wz.abs()) + f64::MIN_POSITIVE;
                let pb_wx = dbx * wx;
                let pb_wz = dbz * wz;
                let lzb = pb_wx + pb_wz;
                let ez_b = 1e-12 * (pb_wx.abs() + pb_wz.abs()) + f64::MIN_POSITIVE;
                let hz_hi = (hz + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                if (lza - ez_a > hz_hi && lzb - ez_b > hz_hi)
                    || (lza + ez_a < -hz_hi && lzb + ez_b < -hz_hi)
                {
                    return true;
                }

                // Stage 3: Sound Minkowski support-function reject along the local segment normal
                // (`h(n) = hx*|nx| + hz*|nz| + r*||n||`) for diagonal off-route segments whose
                // local X and Z slabs both overlap the rounded box.
                let dvx = lxb - lxa;
                let dvz = lzb - lza;
                let dv_sq = dvx * dvx + dvz * dvz;
                if dv_sq > 0.0 && dv_sq.is_finite() {
                    let dv_len = dv_sq.sqrt();
                    let nx = -dvz / dv_len;
                    let nz = dvx / dv_len;
                    let n_len_hi = (nx * nx + nz * nz).sqrt() * (1.0 + 1e-12) + f64::MIN_POSITIVE;
                    let h_raw = (hx * nx.abs() + hz * nz.abs()) + r * n_len_hi;
                    let h_hi = h_raw * (1.0 + 1e-12) + f64::MIN_POSITIVE;

                    let sa_x_n = lxa * nx;
                    let sa_z_n = lza * nz;
                    let sa_dot = sa_x_n + sa_z_n;
                    let sa_err = (ex_a * nx.abs() + ez_a * nz.abs()) * (1.0 + 1e-12)
                        + 1e-12 * (sa_x_n.abs() + sa_z_n.abs())
                        + f64::MIN_POSITIVE;

                    let sb_x_n = lxb * nx;
                    let sb_z_n = lzb * nz;
                    let sb_dot = sb_x_n + sb_z_n;
                    let sb_err = (ex_b * nx.abs() + ez_b * nz.abs()) * (1.0 + 1e-12)
                        + 1e-12 * (sb_x_n.abs() + sb_z_n.abs())
                        + f64::MIN_POSITIVE;

                    if h_hi.is_finite()
                        && sa_err.is_finite()
                        && sb_err.is_finite()
                        && ((sa_dot - sa_err > h_hi && sb_dot - sb_err > h_hi)
                            || (sa_dot + sa_err < -h_hi && sb_dot + sb_err < -h_hi))
                    {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Computes exact horizontal penetration of circle `(point, radius)` against this obstacle,
    /// returning `Some((outward_unit_normal_xz, penetration_depth))` if strictly overlapping
    /// (depth is computed cancellation-free as `(R² - d²) / (R + d)` for disk/rounded-corner
    /// contacts and linear `pen + r` inside a box core, so it only rounds to `0.0` in `f32` when
    /// the exact depth is below `0.5 * f32::MIN_SUBNORMAL`).
    ///
    /// Negative radii are clamped to `0.0` (matching [`Self::blocked_interval_on_segment`]);
    /// non-finite inputs, negative horizontal half-extents, or inverted `min_y > max_y`
    /// return `None`.
    #[inline]
    pub fn push_out_xz(&self, point: Vec3, radius: f32) -> Option<(Vec3, f32)> {
        let y_lo = self.min_y as f64 - 0.5;
        let y_hi = self.max_y as f64 + 0.5;
        let py = point.y as f64;
        if py < y_lo || py > y_hi {
            return None;
        }
        if self.fast_reject_xz_point(point.x as f64, point.z as f64, radius as f64) {
            return None;
        }
        self.push_out_xz_exact(point, radius)
    }

    #[cold]
    #[inline(never)]
    fn push_out_xz_exact(&self, point: Vec3, radius: f32) -> Option<(Vec3, f32)> {
        if !point.is_finite() || !radius.is_finite() || !self.is_finite_footprint() {
            return None;
        }
        if !self.overlaps_y(point.y, 0.5) {
            return None;
        }
        let r = dmath::max_f64(radius as f64, 0.0);
        match self.kind {
            ObstacleShape::Cylinder => self.push_out_cylinder_exact(point.x, point.z, r),
            ObstacleShape::Box => self.push_out_box_exact(point.x, point.z, r),
        }
    }

    #[inline]
    fn push_out_xz_unchecked_y(&self, x: f32, z: f32, radius: f32) -> Option<(Vec3, f32)> {
        if self.fast_reject_xz_point(x as f64, z as f64, radius as f64) {
            return None;
        }
        let r = dmath::max_f64(radius as f64, 0.0);
        match self.kind {
            ObstacleShape::Cylinder => self.push_out_cylinder_exact(x, z, r),
            ObstacleShape::Box => self.push_out_box_exact(x, z, r),
        }
    }

    #[cold]
    #[inline(never)]
    fn push_out_cylinder_exact(&self, x: f32, z: f32, r: f64) -> Option<(Vec3, f32)> {
        let hr = self.half_extents.x as f64;
        if hr < 0.0 {
            return None;
        }
        let r_exp = Exp::from_two_sum(hr, r);
        if r_exp.sign() <= 0 {
            return None;
        }
        let dx = Exp::from_two_sum(x as f64, -(self.center.x as f64));
        let dz = Exp::from_two_sum(z as f64, -(self.center.z as f64));
        let (neg_margin, shift_r) = exp_open_disk_margin(&dx, &dz, &r_exp)?;
        if let Some((dnx, dnz, shift_d)) = Exp::normalize_pair(&dx, &dz) {
            let fx = dnx.approx();
            let fz = dnz.approx();
            let dist_n = (fx * fx + fz * fz).sqrt();
            let dist = scale_by_pow2(dist_n, shift_d);
            let normal = if dist > 1e-9 {
                Vec3::new((fx / dist_n) as f32, 0.0, (fz / dist_n) as f32)
            } else {
                Vec3::X
            };
            let denom = r_exp.approx() + dist;
            let depth = if denom > 0.0 {
                dmath::max_f64(0.0, scale_by_pow2(-neg_margin, 2 * shift_r) / denom)
            } else {
                0.0
            };
            Some((normal, depth as f32))
        } else {
            Some((Vec3::X, r_exp.approx() as f32))
        }
    }

    #[inline]
    fn project_box_local_exact(&self, px: f64, pz: f64) -> Option<BoxLocalExact> {
        let hx = self.half_extents.x as f64;
        let hz = self.half_extents.z as f64;
        if hx < 0.0 || hz < 0.0 {
            return None;
        }
        let ux = self.axis_x.x as f64;
        let uz = self.axis_x.z as f64;
        let wx = self.axis_z.x as f64;
        let wz = self.axis_z.z as f64;
        let max_axis = dmath::max_f64(
            dmath::max_f64(ux.abs(), uz.abs()),
            dmath::max_f64(wx.abs(), wz.abs()),
        );
        let shift_a = if max_axis == 0.0 {
            0
        } else {
            unbiased_exp_f64(max_axis).clamp(-450, 450)
        };
        let ux_s = scale_by_pow2(ux, -shift_a);
        let uz_s = scale_by_pow2(uz, -shift_a);
        let wx_s = scale_by_pow2(wx, -shift_a);
        let wz_s = scale_by_pow2(wz, -shift_a);
        let hx_s = scale_by_pow2(hx, -shift_a);
        let hz_s = scale_by_pow2(hz, -shift_a);

        let ox = two_sum(px, -(self.center.x as f64));
        let oz = two_sum(pz, -(self.center.z as f64));
        let lx = Exp::dot2_pairs(ox, ux_s, oz, uz_s);
        let lz = Exp::dot2_pairs(ox, wx_s, oz, wz_s);

        let mut lx_over = lx;
        lx_over.add_scalar(-hx_s);
        lx_over.compress();
        let mut lx_under = lx.negated();
        lx_under.add_scalar(-hx_s);
        lx_under.compress();
        let mut lz_over = lz;
        lz_over.add_scalar(-hz_s);
        lz_over.compress();
        let mut lz_under = lz.negated();
        lz_under.add_scalar(-hz_s);
        lz_under.compress();

        let dx_out = if lx_over.sign() > 0 {
            lx_over
        } else if lx_under.sign() > 0 {
            lx_under.negated()
        } else {
            Exp::zero()
        };
        let dz_out = if lz_over.sign() > 0 {
            lz_over
        } else if lz_under.sign() > 0 {
            lz_under.negated()
        } else {
            Exp::zero()
        };

        Some(BoxLocalExact {
            ux,
            uz,
            wx,
            wz,
            shift_a,
            lx,
            lz,
            lx_over,
            lx_under,
            lz_over,
            lz_under,
            dx_out,
            dz_out,
        })
    }

    #[cold]
    #[inline(never)]
    fn push_out_box_exact(&self, x: f32, z: f32, r: f64) -> Option<(Vec3, f32)> {
        let b = self.project_box_local_exact(x as f64, z as f64)?;
        let r_s = scale_by_pow2(r, -b.shift_a);

        if !b.dx_out.is_zero() || !b.dz_out.is_zero() {
            let r_exp = Exp::from_scalar(r_s);
            let (neg_margin, shift_r) = exp_open_disk_margin(&b.dx_out, &b.dz_out, &r_exp)?;
            let (dnx, dnz, shift_d) = Exp::normalize_pair(&b.dx_out, &b.dz_out)?;
            let fx = dnx.approx();
            let fz = dnz.approx();
            let dist_n = (fx * fx + fz * fz).sqrt();
            let ln_x = fx / dist_n;
            let ln_z = fz / dist_n;
            let wn = Vec3::new(
                (b.ux * ln_x + b.wx * ln_z) as f32,
                0.0,
                (b.uz * ln_x + b.wz * ln_z) as f32,
            );
            let wn = try_normalize_xz(wn).unwrap_or(self.axis_x);
            let dist_s = scale_by_pow2(dist_n, shift_d);
            let denom = r_s + dist_s;
            let depth_s = if denom > 0.0 {
                dmath::max_f64(0.0, scale_by_pow2(-neg_margin, 2 * shift_r) / denom)
            } else {
                0.0
            };
            Some((wn, scale_by_pow2(depth_s, b.shift_a) as f32))
        } else {
            // Point center lies inside or on the core box `[-hx, hx] × [-hz, hz]`.
            let pen_x = if b.lx.sign() >= 0 {
                b.lx_over.negated()
            } else {
                b.lx_under.negated()
            };
            let pen_z = if b.lz.sign() >= 0 {
                b.lz_over.negated()
            } else {
                b.lz_under.negated()
            };
            if r == 0.0 && (pen_x.sign() <= 0 || pen_z.sign() <= 0) {
                return None;
            }
            let mut pen_diff = pen_x;
            pen_diff.sub_exp(&pen_z);
            if pen_diff.sign() <= 0 {
                let sign = if b.lx.sign() >= 0 { 1.0 } else { -1.0 };
                let depth = scale_by_pow2(pen_x.approx() + r_s, b.shift_a);
                Some((self.axis_x * sign, depth as f32))
            } else {
                let sign = if b.lz.sign() >= 0 { 1.0 } else { -1.0 };
                let depth = scale_by_pow2(pen_z.approx() + r_s, b.shift_a);
                Some((self.axis_z * sign, depth as f32))
            }
        }
    }

    /// Returns `true` iff `(px, pz)` lies strictly inside this obstacle's inflated open XZ
    /// footprint (`radius = max(r, 0.0)`) using the exact same Shewchuk `Exp` predicates as
    /// [`Self::push_out_xz`] and [`Self::blocked_interval_on_segment`].
    pub(crate) fn contains_open_xz_f64(&self, px: f64, pz: f64, r: f64) -> bool {
        if !px.is_finite() || !pz.is_finite() || !r.is_finite() || !self.is_finite_footprint() {
            return false;
        }
        let r = dmath::max_f64(r, 0.0);
        match self.kind {
            ObstacleShape::Cylinder => {
                let hr = self.half_extents.x as f64;
                if hr < 0.0 {
                    return false;
                }
                let r_exp = Exp::from_two_sum(hr, r);
                if r_exp.sign() <= 0 {
                    return false;
                }
                let dx = Exp::from_two_sum(px, -(self.center.x as f64));
                let dz = Exp::from_two_sum(pz, -(self.center.z as f64));
                exp_open_disk_margin(&dx, &dz, &r_exp).is_some()
            }
            ObstacleShape::Box => {
                let Some(b) = self.project_box_local_exact(px, pz) else {
                    return false;
                };
                if !b.dx_out.is_zero() || !b.dz_out.is_zero() {
                    let r_s = scale_by_pow2(r, -b.shift_a);
                    let r_exp = Exp::from_scalar(r_s);
                    exp_open_disk_margin(&b.dx_out, &b.dz_out, &r_exp).is_some()
                } else if r > 0.0 {
                    true
                } else {
                    let pen_x = if b.lx.sign() >= 0 {
                        b.lx_over.negated()
                    } else {
                        b.lx_under.negated()
                    };
                    let pen_z = if b.lz.sign() >= 0 {
                        b.lz_over.negated()
                    } else {
                        b.lz_under.negated()
                    };
                    pen_x.sign() > 0 && pen_z.sign() > 0
                }
            }
        }
    }

    /// Computes the exact `f64` unit XZ outward normal from this obstacle's footprint at
    /// `(px, pz)` using the same error-free `Exp` projections as [`Self::push_out_xz`].
    ///
    /// Returns `None` when inputs are non-finite, half-extents are negative, the vertical band is
    /// inverted, or `(px, pz)` sits concentrically at a cylinder center (`dist <= 1e-9`, matching
    /// `push_out_cylinder_exact`) or degenerate zero-extent box center so callers do not fabricate
    /// an arbitrary half-plane normal.
    pub(crate) fn outward_normal_xz_f64(&self, px: f64, pz: f64) -> Option<[f64; 2]> {
        if !px.is_finite()
            || !pz.is_finite()
            || !self.is_finite_footprint()
            || self.min_y > self.max_y
        {
            return None;
        }
        let canon = |v: f64| if v == 0.0 { 0.0 } else { v };
        match self.kind {
            ObstacleShape::Cylinder => {
                if self.half_extents.x < 0.0 {
                    return None;
                }
                let dx = Exp::from_two_sum(px, -(self.center.x as f64));
                let dz = Exp::from_two_sum(pz, -(self.center.z as f64));
                let (dnx, dnz, shift_d) = Exp::normalize_pair(&dx, &dz)?;
                let fx = dnx.approx();
                let fz = dnz.approx();
                let dist_n = (fx * fx + fz * fz).sqrt();
                let dist = scale_by_pow2(dist_n, shift_d);
                if !dist.is_finite() || dist <= 1e-9 || dist_n <= 0.0 {
                    return None;
                }
                Some([canon(fx / dist_n), canon(fz / dist_n)])
            }
            ObstacleShape::Box => {
                let b = self.project_box_local_exact(px, pz)?;
                let (raw_x, raw_z) = if !b.dx_out.is_zero() || !b.dz_out.is_zero() {
                    let (dnx, dnz, _) = Exp::normalize_pair(&b.dx_out, &b.dz_out)?;
                    let fx = dnx.approx();
                    let fz = dnz.approx();
                    let dist_n = (fx * fx + fz * fz).sqrt();
                    if !dist_n.is_finite() || dist_n <= 0.0 {
                        return None;
                    }
                    let ln_x = fx / dist_n;
                    let ln_z = fz / dist_n;
                    (b.ux * ln_x + b.wx * ln_z, b.uz * ln_x + b.wz * ln_z)
                } else {
                    let pen_x = if b.lx.sign() >= 0 {
                        b.lx_over.negated()
                    } else {
                        b.lx_under.negated()
                    };
                    let pen_z = if b.lz.sign() >= 0 {
                        b.lz_over.negated()
                    } else {
                        b.lz_under.negated()
                    };
                    if pen_x.sign() <= 0 && pen_z.sign() <= 0 && b.lx.is_zero() && b.lz.is_zero() {
                        return None;
                    }
                    let mut pen_diff = pen_x;
                    pen_diff.sub_exp(&pen_z);
                    if pen_diff.sign() <= 0 {
                        let sign = if b.lx.sign() >= 0 { 1.0 } else { -1.0 };
                        (b.ux * sign, b.uz * sign)
                    } else {
                        let sign = if b.lz.sign() >= 0 { 1.0 } else { -1.0 };
                        (b.wx * sign, b.wz * sign)
                    }
                };
                let len = (raw_x * raw_x + raw_z * raw_z).sqrt();
                if !len.is_finite() || len <= 1e-12 {
                    return None;
                }
                Some([canon(raw_x / len), canon(raw_z / len)])
            }
        }
    }

    /// Computes the exact parameter interval `(t0, t1) ⊆ [0.0, 1.0]` (`t0 < t1`) along segment
    /// `p(t) = a + t * (b - a)` where a disk of `radius` centered at `p(t)` strictly
    /// penetrates this obstacle's inflated footprint (and vertical band).
    ///
    /// Returns `None` when any input is non-finite, horizontal half-extents are negative,
    /// `min_y > max_y`, or the segment is disjoint from or only grazes the boundary of the
    /// inflated obstacle (matching [`Self::push_out_xz`]'s open-interior contract; negative
    /// radii are clamped to `0.0`, sloped Y-band clipping runs in `f64`, clearly disjoint
    /// queries reject early via a sound `f64` separating-slab / support-function filter,
    /// ambiguous and intersecting queries fall back to error-free binary64 expansion
    /// arithmetic — exact whenever intermediate products stay in normal `f64` range, e.g.
    /// per-query dynamic range `<= 2^160` for cylinders including post-`clip_y_plane` `f64`
    /// endpoints and `<= 2^64` for rotated boxes including small `axis_x`/`axis_z` components —
    /// and returned `f32` bounds round outward to enclose the `f64` crossing with strict
    /// `0.0 <= t0 < t1 <= 1.0`).
    #[inline]
    pub fn blocked_interval_on_segment(&self, a: Vec3, b: Vec3, radius: f32) -> Option<(f32, f32)> {
        let y_lo = self.min_y as f64 - 0.5;
        let y_hi = self.max_y as f64 + 0.5;
        let ay = a.y as f64;
        let by = b.y as f64;
        if (ay > y_hi && by > y_hi) || (ay < y_lo && by < y_lo) {
            return None;
        }
        // When both endpoints lie inside the vertical band, `clip_y_plane` is bypassed (`sa == a`,
        // `sb == b` bit-for-bit), so any sound XZ fast-reject returning `None` matches exact
        // behavior (including on non-finite fields, `min_y > max_y`, or negative half-extents).
        if ay >= y_lo
            && ay <= y_hi
            && by >= y_lo
            && by <= y_hi
            && self.fast_reject_xz_segment(
                a.x as f64,
                a.z as f64,
                b.x as f64,
                b.z as f64,
                radius as f64,
            )
        {
            return None;
        }
        self.blocked_interval_on_segment_exact(a, b, radius)
    }

    #[cold]
    #[inline(never)]
    fn blocked_interval_on_segment_exact(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f32,
    ) -> Option<(f32, f32)> {
        self.blocked_interval_on_segment_core(a, b, radius, true)
    }

    #[cfg(test)]
    fn blocked_interval_on_segment_unfiltered(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f32,
    ) -> Option<(f32, f32)> {
        self.blocked_interval_on_segment_core(a, b, radius, false)
    }

    #[inline(always)]
    fn blocked_interval_on_segment_core(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f32,
        use_fast_reject: bool,
    ) -> Option<(f32, f32)> {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || !self.is_finite_footprint() {
            return None;
        }
        let (y_lo, y_hi) = self.vertical_band_f64(0.5)?;
        let (yt0, sa_x, sa_z, yt1, sb_x, sb_z, y_clipped) = clip_segment_y_band(a, b, y_lo, y_hi)?;

        let r = dmath::max_f64(radius as f64, 0.0);
        if a.x == b.x && a.z == b.z {
            let hit = if use_fast_reject {
                self.push_out_xz_unchecked_y(a.x, a.z, radius).is_some()
            } else {
                match self.kind {
                    ObstacleShape::Cylinder => self.push_out_cylinder_exact(a.x, a.z, r).is_some(),
                    ObstacleShape::Box => self.push_out_box_exact(a.x, a.z, r).is_some(),
                }
            };
            return hit.then(|| round_interval_outward_f32(yt0, yt1));
        }
        if use_fast_reject && y_clipped && self.fast_reject_xz_segment(sa_x, sa_z, sb_x, sb_z, r) {
            return None;
        }

        let sub_iv = match self.kind {
            ObstacleShape::Cylinder => self.blocked_cylinder_exact(sa_x, sa_z, sb_x, sb_z, r),
            ObstacleShape::Box => self.blocked_box_exact(sa_x, sa_z, sb_x, sb_z, r),
        }?;
        let span = yt1 - yt0;
        let mut t0 = if sub_iv.0 == 0.0 {
            yt0
        } else if sub_iv.0 == 1.0 {
            yt1
        } else {
            yt0 + sub_iv.0 * span
        };
        let mut t1 = if sub_iv.1 == 1.0 {
            yt1
        } else if sub_iv.1 == 0.0 {
            yt0
        } else {
            yt0 + sub_iv.1 * span
        };
        if span > 0.0 {
            if sub_iv.0 == 0.0 && sub_iv.1 > 0.0 && t1 <= yt0 {
                t1 = dmath::min_f64(yt1, yt0.next_up());
            }
            if sub_iv.1 == 1.0 && sub_iv.0 < 1.0 && t0 >= yt1 {
                t0 = dmath::max_f64(yt0, yt1.next_down());
            }
        }
        if t0 <= t1 {
            Some(round_interval_outward_f32(t0, t1))
        } else {
            None
        }
    }

    #[cold]
    #[inline(never)]
    fn blocked_cylinder_exact(
        &self,
        sa_x: f64,
        sa_z: f64,
        sb_x: f64,
        sb_z: f64,
        r: f64,
    ) -> Option<(f64, f64)> {
        let hr = self.half_extents.x as f64;
        if hr < 0.0 || (hr == 0.0 && r == 0.0) {
            return None;
        }
        let cx = self.center.x as f64;
        let cz = self.center.z as f64;
        let seg = Segment2dExp {
            px: Exp::from_scalar(sa_x),
            pz: Exp::from_scalar(sa_z),
            qx: Exp::from_scalar(sb_x),
            qz: Exp::from_scalar(sb_z),
            vx: Exp::from_two_sum(sb_x, -sa_x),
            vz: Exp::from_two_sum(sb_z, -sa_z),
        };
        exact_exp_open_disk_interval(&seg, [cx, cz], [hr, r])
    }

    #[cold]
    #[inline(never)]
    fn blocked_box_exact(
        &self,
        sa_x: f64,
        sa_z: f64,
        sb_x: f64,
        sb_z: f64,
        r: f64,
    ) -> Option<(f64, f64)> {
        // Transform the clipped segment into the box's horizontal local frame
        // `(axis_x, axis_z)` using exact binary64 expansions so `sa - center` and
        // rotation dot products never pre-round before open-interior SAT or disk checks.
        // For `r > 0`, the open Minkowski sum `int([-hx, hx]×[-hz, hz] ⊕ Disk(r))` is
        // identically the convex union of the two open padded rectangles and the four
        // open corner disks of radius `r`.
        let hx = self.half_extents.x as f64;
        let hz = self.half_extents.z as f64;
        if hx < 0.0 || hz < 0.0 {
            return None;
        }
        let cx = self.center.x as f64;
        let cz = self.center.z as f64;
        let ux = self.axis_x.x as f64;
        let uz = self.axis_x.z as f64;
        let wx = self.axis_z.x as f64;
        let wz = self.axis_z.z as f64;
        let max_axis = dmath::max_f64(
            dmath::max_f64(ux.abs(), uz.abs()),
            dmath::max_f64(wx.abs(), wz.abs()),
        );
        let shift_a = if max_axis == 0.0 {
            0
        } else {
            unbiased_exp_f64(max_axis).clamp(-450, 450)
        };
        let ux_s = scale_by_pow2(ux, -shift_a);
        let uz_s = scale_by_pow2(uz, -shift_a);
        let wx_s = scale_by_pow2(wx, -shift_a);
        let wz_s = scale_by_pow2(wz, -shift_a);
        let hx_s = scale_by_pow2(hx, -shift_a);
        let hz_s = scale_by_pow2(hz, -shift_a);
        let r_s = scale_by_pow2(r, -shift_a);

        let dx_a = two_sum(sa_x, -cx);
        let dz_a = two_sum(sa_z, -cz);
        let dx_b = two_sum(sb_x, -cx);
        let dz_b = two_sum(sb_z, -cz);
        let dx_v = two_sum(sb_x, -sa_x);
        let dz_v = two_sum(sb_z, -sa_z);

        let seg = Segment2dExp {
            px: Exp::dot2_pairs(dx_a, ux_s, dz_a, uz_s),
            pz: Exp::dot2_pairs(dx_a, wx_s, dz_a, wz_s),
            qx: Exp::dot2_pairs(dx_b, ux_s, dz_b, uz_s),
            qz: Exp::dot2_pairs(dx_b, wx_s, dz_b, wz_s),
            vx: Exp::dot2_pairs(dx_v, ux_s, dz_v, uz_s),
            vz: Exp::dot2_pairs(dx_v, wx_s, dz_v, wz_s),
        };

        if r == 0.0 {
            exact_exp_open_aabb_interval(&seg, [hx_s, hz_s], [0.0, 0.0])
        } else {
            let mut union: Option<(f64, f64)> = None;
            let mut merge = |iv: Option<(f64, f64)>| {
                if let Some((a0, a1)) = iv {
                    union = Some(match union {
                        None => (a0, a1),
                        Some((u0, u1)) => (dmath::min_f64(u0, a0), dmath::max_f64(u1, a1)),
                    });
                }
            };
            merge(exact_exp_open_aabb_interval(&seg, [hx_s, hz_s], [r_s, 0.0]));
            merge(exact_exp_open_aabb_interval(&seg, [hx_s, hz_s], [0.0, r_s]));
            for &(kx, kz) in &[(-hx_s, -hz_s), (hx_s, -hz_s), (hx_s, hz_s), (-hx_s, hz_s)] {
                merge(exact_exp_open_disk_interval(&seg, [kx, kz], [r_s, 0.0]));
            }
            union
        }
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

/// Computes a Y-plane crossing parameter `t in [0.0, 1.0]` and its interpolated XZ point
/// directly from whichever endpoint is closer (`d_p < d_q` from `a`, `d_p > d_q` from `b`,
/// and commutative midpoint `0.5 * (a + b)` on exact `d_p == d_q` ties), avoiding
/// `1.0 - (1.0 - s)` double rounding so `(a, b)` and `(b, a)` agree bit-for-bit.
#[inline]
pub(crate) fn clip_y_plane(
    a: [f64; 2],
    b: [f64; 2],
    d_p: f64,
    d_q: f64,
    dy_abs: f64,
) -> (f64, f64, f64) {
    if d_p < d_q {
        let t = dmath::clamp_f64(d_p / dy_abs, 0.0, 1.0);
        (t, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    } else if d_p > d_q {
        let s = dmath::clamp_f64(d_q / dy_abs, 0.0, 1.0);
        (
            dmath::clamp_f64(1.0 - s, 0.0, 1.0),
            b[0] + s * (a[0] - b[0]),
            b[1] + s * (a[1] - b[1]),
        )
    } else {
        (0.5, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
    }
}

/// Clips segment `[a, b]` to vertical band `[y_lo, y_hi]` in `f64` using [`clip_y_plane`],
/// returning `(yt0, sa_x, sa_z, yt1, sb_x, sb_z, y_clipped)` or `None` when outside the band.
///
/// Precondition: `a`, `b`, `y_lo`, and `y_hi` are finite with `y_lo <= y_hi`.
#[inline]
pub(crate) fn clip_segment_y_band(
    a: Vec3,
    b: Vec3,
    y_lo: f64,
    y_hi: f64,
) -> Option<(f64, f64, f64, f64, f64, f64, bool)> {
    let ax = a.x as f64;
    let az = a.z as f64;
    let bx = b.x as f64;
    let bz = b.z as f64;
    let ay = a.y as f64;
    let by = b.y as f64;
    let dy = by - ay;
    if dy == 0.0 {
        if ay < y_lo || ay > y_hi {
            return None;
        }
        return Some((0.0_f64, ax, az, 1.0_f64, bx, bz, false));
    }
    if (ay > y_hi && by > y_hi) || (ay < y_lo && by < y_lo) {
        return None;
    }
    let clipped = ay < y_lo || ay > y_hi || by < y_lo || by > y_hi;
    let (mut t0, mut x0, mut z0) = if dy > 0.0 && ay < y_lo {
        clip_y_plane([ax, az], [bx, bz], y_lo - ay, by - y_lo, dy)
    } else if dy < 0.0 && ay > y_hi {
        clip_y_plane([ax, az], [bx, bz], ay - y_hi, y_hi - by, -dy)
    } else {
        (0.0_f64, ax, az)
    };
    let (mut t1, mut x1, mut z1) = if dy > 0.0 && by > y_hi {
        clip_y_plane([ax, az], [bx, bz], y_hi - ay, by - y_hi, dy)
    } else if dy < 0.0 && by < y_lo {
        clip_y_plane([ax, az], [bx, bz], ay - y_lo, y_lo - by, -dy)
    } else {
        (1.0_f64, bx, bz)
    };
    let y_enters_open = dmath::min_f64(ay, by) < y_hi && dmath::max_f64(ay, by) > y_lo;
    if t0 > t1 {
        if !y_enters_open {
            return None;
        }
        std::mem::swap(&mut t0, &mut t1);
        std::mem::swap(&mut x0, &mut x1);
        std::mem::swap(&mut z0, &mut z1);
    } else if t0 == t1 && !y_enters_open {
        return None;
    }
    Some((t0, x0, z0, t1, x1, z1, clipped))
}

/// Computes `t in [0.0, 1.0]` from complementary non-negative distances `d_p + d_q == va_abs`
/// using the smaller side (`< 0.5`, with exact `0.5` on `d_p == d_q` ties) so `t` stays
/// accurate to `<= 0.5` ULP of `min(t, 1 - t)` and symmetric under `(a, b) <-> (b, a)`.
#[inline]
fn t_from_dists(d_p: f64, d_q: f64, va_abs: f64) -> f64 {
    let t = if d_p < d_q {
        d_p / va_abs
    } else if d_p > d_q {
        1.0 - d_q / va_abs
    } else {
        0.5
    };
    dmath::clamp_f64(t, 0.0, 1.0)
}

/// Rounds a non-empty `f64` sub-interval `[t0, t1] ⊆ [0.0, 1.0]` (`t0 <= t1`) outward to
/// `f32` so `0.0 <= lo <= t0 <= t1 <= hi <= 1.0` and `lo < hi` strictly (if a proven-interior
/// sub-ULP chord collapsed to `t0 == t1`, widens each endpoint by `<= 1` `f32` ULP within
/// `[0.0, 1.0]`, up to `2` ULPs total width for strictly interior points).
#[inline]
fn round_interval_outward_f32(t0: f64, t1: f64) -> (f32, f32) {
    let mut lo = t0 as f32;
    let mut hi = t1 as f32;
    if lo == 0.0 {
        lo = 0.0;
    }
    if (lo as f64) > t0 {
        lo = lo.next_down();
    }
    if (hi as f64) < t1 {
        hi = hi.next_up();
    }
    if lo == hi {
        if lo > 0.0 {
            lo = lo.next_down();
        }
        if hi < 1.0 {
            hi = hi.next_up();
        }
    }
    (lo, hi)
}

/// Returns the unbiased binary exponent of a positive finite `f64` (including subnormals).
#[inline]
fn unbiased_exp_f64(val: f64) -> i32 {
    let a = val.abs();
    if a >= f64::MIN_POSITIVE {
        ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023
    } else {
        let lifted = a * ((1_u64 << 54) as f64);
        ((lifted.to_bits() >> 52) & 0x7ff) as i32 - 1023 - 54
    }
}

/// Multiplies `val` by the exact power of two `2^exp` without rounding error in normal range
/// (zero `powi`, zero `unsafe`, exact across all `i32` exponents in `±512`-step shifts).
#[inline]
fn scale_by_pow2(mut val: f64, mut exp: i32) -> f64 {
    if val == 0.0 || !val.is_finite() || exp == 0 {
        return val;
    }
    const POW2_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);
    const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);
    while exp > 512 {
        val *= POW2_512;
        exp -= 512;
        if !val.is_finite() {
            return val;
        }
    }
    while exp < -512 {
        val *= POW2_NEG_512;
        exp += 512;
        if val == 0.0 {
            return val;
        }
    }
    val * f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Knuth error-free `TwoSum`: returns `(s, e)` with exact real sum `s + e == a + b`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virt = s - a;
    let a_virt = s - b_virt;
    let b_err = b - b_virt;
    let a_err = a - a_virt;
    (s, a_err + b_err)
}

/// Dekker exact binary64 split (`2^27 + 1`): returns `(hi, lo)` with `hi + lo == a`.
#[inline]
fn split_f64(a: f64) -> (f64, f64) {
    let c = 134_217_729.0 * a;
    let big = c - a;
    let hi = c - big;
    let lo = a - hi;
    (hi, lo)
}

/// Dekker error-free `TwoProd` (zero FMA / `mul_add`): returns `(p, e)` with exact `p + e == a * b`
/// whenever `p` and all intermediate split/low products stay in normal `f64` range
/// (`-916 <= exp(a) + exp(b) <= 1021` and `max(exp(a), exp(b)) <= 995`). Wider dynamic ranges
/// (such as mixing `MAX_NAV_COORD` with `f32::MIN_POSITIVE` / `~2^-124` rotations, `f32::MAX`-scale
/// Y clipping, or subnormal `f32`) may underflow degree-4 trailing error terms cleanly to `0.0`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (a_hi, a_lo) = split_f64(a);
    let (b_hi, b_lo) = split_f64(b);
    let err1 = p - a_hi * b_hi;
    let err2 = err1 - a_lo * b_hi;
    let err3 = err2 - a_hi * b_lo;
    (p, a_lo * b_lo - err3)
}

/// Fixed stack capacity for compressed non-overlapping binary64 expansions.
/// Because IEEE-754 `f64` spans 2,098 binary exponents and Shewchuk compression guarantees
/// `>= 52` bits between adjacent components, any compressed finite expansion has `<= 41 < 64` terms.
const EXP_CAP: usize = 64;

/// Zero-allocation, zero-FMA, zero-`unsafe` exact binary64 floating-point expansion
/// maintained in non-overlapping increasing-magnitude order via Shewchuk's `grow_expansion`
/// and `compress`.
///
/// Exactness precondition: intermediate `two_prod` terms must stay within normal `f64` range —
/// airtight sufficient per-query dynamic-range bound after per-vector normalization is `<= 2^160`
/// for cylinders (including 53-bit post-`clip_y_plane` `f64` endpoints) and `<= 2^64` for rotated
/// boxes (including small `axis_x`/`axis_z` components). Wider ranges (even normal `f32` inputs in
/// `[-MAX_NAV_COORD, MAX_NAV_COORD]`, where `100_000 / f32::MIN_POSITIVE ≈ 2^142.6 > 2^64`,
/// paired with `~2^-124` rotations, `f32::MAX`-scale Y clipping, subnormal `f32`, or mutated
/// non-unit axes) may underflow trailing degree-4 error terms cleanly to `0.0` without panic
/// or `NaN`.
#[derive(Clone, Copy)]
struct Exp {
    terms: [f64; EXP_CAP],
    len: usize,
}

impl Exp {
    #[inline]
    fn zero() -> Self {
        Self {
            terms: [0.0; EXP_CAP],
            len: 0,
        }
    }

    #[inline]
    fn from_scalar(v: f64) -> Self {
        let mut e = Self::zero();
        if v != 0.0 {
            e.terms[0] = v;
            e.len = 1;
        }
        e
    }

    #[inline]
    fn from_two_sum(a: f64, b: f64) -> Self {
        let (s, err) = two_sum(a, b);
        let mut out = Self::zero();
        if err != 0.0 {
            out.terms[out.len] = err;
            out.len += 1;
        }
        if s != 0.0 {
            out.terms[out.len] = s;
            out.len += 1;
        }
        out
    }

    #[inline]
    fn dot2_pairs(dx: (f64, f64), ux: f64, dz: (f64, f64), uz: f64) -> Self {
        let mut out = Self::zero();
        out.add_prod(dx.0, ux);
        out.add_prod(dx.1, ux);
        out.add_prod(dz.0, uz);
        out.add_prod(dz.1, uz);
        out.compress();
        out
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn sign(&self) -> i8 {
        if self.len == 0 {
            0
        } else if self.terms[self.len - 1] > 0.0 {
            1
        } else {
            -1
        }
    }

    #[inline]
    fn approx(&self) -> f64 {
        let mut sum = 0.0;
        for &t in &self.terms[..self.len] {
            sum += t;
        }
        sum
    }

    #[inline]
    fn negated(&self) -> Self {
        let mut out = *self;
        for t in &mut out.terms[..out.len] {
            *t = -*t;
        }
        out
    }

    fn add_scalar(&mut self, val: f64) {
        if val == 0.0 {
            return;
        }
        if self.len == EXP_CAP {
            self.compress();
        }
        let mut q = val;
        let mut out = 0usize;
        for idx in 0..self.len {
            let (s, e) = two_sum(q, self.terms[idx]);
            q = s;
            if e != 0.0 {
                self.terms[out] = e;
                out += 1;
            }
        }
        if q != 0.0 {
            debug_assert!(
                out < EXP_CAP,
                "compressed binary64 expansion cannot exceed EXP_CAP"
            );
            if out < EXP_CAP {
                self.terms[out] = q;
                out += 1;
            }
        }
        self.len = out;
    }

    #[inline]
    fn add_prod(&mut self, a: f64, b: f64) {
        if a == 0.0 || b == 0.0 {
            return;
        }
        let (p, e) = two_prod(a, b);
        self.add_scalar(p);
        self.add_scalar(e);
    }

    #[inline]
    fn sub_exp(&mut self, other: &Self) {
        for &v in &other.terms[..other.len] {
            self.add_scalar(-v);
        }
    }

    fn add_mul(&mut self, a: &Self, b: &Self, sign: f64) {
        for &x in &a.terms[..a.len] {
            for &y in &b.terms[..b.len] {
                self.add_prod(x, sign * y);
            }
        }
    }

    fn add_sq(&mut self, a: &Self, sign: f64) {
        for i in 0..a.len {
            let xi = a.terms[i];
            self.add_prod(xi, sign * xi);
            for &xj in &a.terms[(i + 1)..a.len] {
                self.add_prod(2.0 * xi, sign * xj);
            }
        }
    }

    /// Shewchuk top-down + bottom-up compression preserving the exact real sum while shrinking
    /// the expansion to strongly non-overlapping form (`<= 41` components in binary64).
    fn compress(&mut self) {
        if self.len <= 1 {
            return;
        }
        let mut bottom = self.len - 1;
        let mut q = self.terms[bottom];
        for i in (0..self.len - 1).rev() {
            let (s, e) = two_sum(q, self.terms[i]);
            if e != 0.0 {
                self.terms[bottom] = s;
                bottom -= 1;
                q = e;
            } else {
                q = s;
            }
        }
        self.terms[bottom] = q;

        let mut top = 0usize;
        q = self.terms[bottom];
        for i in (bottom + 1)..self.len {
            let (s, e) = two_sum(self.terms[i], q);
            if e != 0.0 {
                self.terms[top] = e;
                top += 1;
            }
            q = s;
        }
        if q != 0.0 {
            self.terms[top] = q;
            top += 1;
        }
        self.len = top;
    }

    fn scale_pow2(&mut self, shift: i32) {
        if shift == 0 || self.len == 0 {
            return;
        }
        let mut out = 0usize;
        for idx in 0..self.len {
            let v = scale_by_pow2(self.terms[idx], shift);
            if v != 0.0 {
                self.terms[out] = v;
                out += 1;
            }
        }
        self.len = out;
    }

    fn leading_exp(&self) -> Option<i32> {
        let a = self.approx().abs();
        if a == 0.0 || !a.is_finite() {
            None
        } else {
            Some(unbiased_exp_f64(a))
        }
    }

    /// Scales a non-zero expansion by exact `2^(-shift)` so its magnitude lies in `[1.0, 2.0)`.
    fn normalize_one(&self) -> Option<(Self, i32)> {
        let raw = self.leading_exp()?;
        let shift = raw.clamp(-900, 900);
        let mut out = *self;
        out.scale_pow2(-shift);
        out.compress();
        if out.is_zero() {
            None
        } else {
            Some((out, shift))
        }
    }

    /// Scales a 2D vector `(a, b)` together by exact `2^(-shift)` so `max(|a|, |b|) ∈ [1.0, 2.0)`.
    fn normalize_pair(a: &Self, b: &Self) -> Option<(Self, Self, i32)> {
        let raw = match (a.leading_exp(), b.leading_exp()) {
            (Some(ea), Some(eb)) => ea.max(eb),
            (Some(ea), None) => ea,
            (None, Some(eb)) => eb,
            (None, None) => return None,
        };
        let shift = raw.clamp(-900, 900);
        let mut an = *a;
        let mut bn = *b;
        an.scale_pow2(-shift);
        bn.scale_pow2(-shift);
        an.compress();
        bn.compress();
        if an.is_zero() && bn.is_zero() {
            None
        } else {
            Some((an, bn, shift))
        }
    }
}

/// 2D segment `[p, q]` with exact expansion endpoints and direction `v = q - p`.
struct Segment2dExp {
    px: Exp,
    pz: Exp,
    qx: Exp,
    qz: Exp,
    vx: Exp,
    vz: Exp,
}

#[inline]
fn orient2d_sign_fast(p: [f64; 2], q: [f64; 2], c: [f64; 2]) -> Option<i8> {
    let vx = q[0] - p[0];
    let vz = q[1] - p[1];
    let dx = c[0] - p[0];
    let dz = c[1] - p[1];
    let lhs = vx * dz;
    let rhs = vz * dx;
    let det = lhs - rhs;
    let det_sum = lhs.abs() + rhs.abs();
    // Sound binary64 forward error bound (no FMA):
    // `|D_exact - det| <= 8*u * det_sum + 17*η <= 1e-12 * det_sum + f64::MIN_POSITIVE`
    // whenever `det_sum` is finite (which also guarantees all differences/products are finite).
    if det_sum.is_finite() {
        let err = 1e-12 * det_sum + f64::MIN_POSITIVE;
        if det > err {
            return Some(1);
        }
        if det < -err {
            return Some(-1);
        }
    }
    None
}

/// Exact real-number sign (`-1`, `0`, `+1`) of the 2D determinant
/// `(q.x - p.x) * (c.z - p.z) - (q.z - p.z) * (c.x - p.x)` (opposite in sign to the `+Y`
/// cross-product component `mesh::tri_area_xz`) using a provably sound `f64` adaptive filter
/// with exact `TwoSum` / Dekker `TwoProd` / Shewchuk expansion fallback on near-collinear or
/// extreme-scale inputs (zero FMA, zero `unsafe`, bit-exact across platforms).
///
/// Precondition: callers pass finite coordinates bounded so `q - p` and `c - p` stay finite
/// (satisfied for all finite `f32`-derived inputs).
#[inline]
pub(crate) fn orient2d_sign(p: [f64; 2], q: [f64; 2], c: [f64; 2]) -> i8 {
    if let Some(sign) = orient2d_sign_fast(p, q, c) {
        return sign;
    }
    orient2d_sign_exact(p, q, c)
}

#[cold]
#[inline(never)]
fn orient2d_sign_exact(p: [f64; 2], q: [f64; 2], c: [f64; 2]) -> i8 {
    let vx = Exp::from_two_sum(q[0], -p[0]);
    let vz = Exp::from_two_sum(q[1], -p[1]);
    let dx = Exp::from_two_sum(c[0], -p[0]);
    let dz = Exp::from_two_sum(c[1], -p[1]);
    let Some((vx_n, vz_n, _)) = Exp::normalize_pair(&vx, &vz) else {
        return 0;
    };
    let Some((dx_n, dz_n, _)) = Exp::normalize_pair(&dx, &dz) else {
        return 0;
    };
    let mut cross = Exp::zero();
    cross.add_mul(&vx_n, &dz_n, 1.0);
    cross.add_mul(&vz_n, &dx_n, -1.0);
    cross.sign()
}

/// Signed 2× triangle area `(q.z - p.z) * (c.x - p.x) - (q.x - p.x) * (c.z - p.z)` computed via
/// a sound `f64` adaptive filter (`|det| > 1e-7 * det_sum + f64::MIN_POSITIVE`, guaranteeing
/// `>= 27` bits of relative precision — exceeding `f32`'s 24-bit significand) with an exact
/// Shewchuk `Exp` fallback on cancelling or extreme-dynamic-range inputs (zero FMA, zero `unsafe`).
///
/// Precondition: callers pass finite `f32`-derived coordinates so `q - p` and `c - p` stay finite.
#[inline]
pub(crate) fn tri_area_xz_exact_f64(p: [f64; 2], q: [f64; 2], c: [f64; 2]) -> f64 {
    let lhs = (q[1] - p[1]) * (c[0] - p[0]);
    let rhs = (q[0] - p[0]) * (c[1] - p[1]);
    let det = lhs - rhs;
    let det_sum = lhs.abs() + rhs.abs();
    if det_sum.is_finite() && det.abs() > 1e-7 * det_sum + f64::MIN_POSITIVE {
        return det;
    }
    tri_area_xz_exact_exp(p, q, c)
}

#[cold]
#[inline(never)]
fn tri_area_xz_exact_exp(p: [f64; 2], q: [f64; 2], c: [f64; 2]) -> f64 {
    let vx = Exp::from_two_sum(q[0], -p[0]);
    let vz = Exp::from_two_sum(q[1], -p[1]);
    let dx = Exp::from_two_sum(c[0], -p[0]);
    let dz = Exp::from_two_sum(c[1], -p[1]);
    let Some((vx_n, vz_n, shift_v)) = Exp::normalize_pair(&vx, &vz) else {
        return 0.0;
    };
    let Some((dx_n, dz_n, shift_d)) = Exp::normalize_pair(&dx, &dz) else {
        return 0.0;
    };
    let mut cross = Exp::zero();
    cross.add_mul(&vz_n, &dx_n, 1.0);
    cross.add_mul(&vx_n, &dz_n, -1.0);
    cross.compress();
    if cross.is_zero() {
        return 0.0;
    }
    scale_by_pow2(cross.approx(), shift_v + shift_d)
}

/// Compares exact `dx^2 + dz^2` against `r^2` (requiring `r > 0`).
/// Returns `Some((neg_margin_scaled, shift_r))` iff `dx^2 + dz^2 < r^2` strictly, where
/// `(dx^2 + dz^2 - r^2) == neg_margin_scaled * 2^(2 * shift_r)` with `neg_margin_scaled < 0.0`
/// and zero catastrophic cancellation.
fn exp_open_disk_margin(dx: &Exp, dz: &Exp, r: &Exp) -> Option<(f64, i32)> {
    if r.sign() <= 0 {
        return None;
    }
    let (r_n, shift_r) = r.normalize_one()?;
    let mut r2_n = Exp::zero();
    r2_n.add_sq(&r_n, 1.0);
    r2_n.compress();
    let Some((dx_n, dz_n, shift_d)) = Exp::normalize_pair(dx, dz) else {
        return Some((-r2_n.approx(), shift_r));
    };
    let mut d2_n = Exp::zero();
    d2_n.add_sq(&dx_n, 1.0);
    d2_n.add_sq(&dz_n, 1.0);
    d2_n.compress();

    let delta = 2 * (shift_d - shift_r);
    if delta >= 3 {
        return None;
    }
    if delta <= -60 {
        return Some((-r2_n.approx(), shift_r));
    }
    let mut diff = d2_n;
    diff.scale_pow2(delta);
    diff.sub_exp(&r2_n);
    diff.compress();
    if diff.sign() >= 0 {
        None
    } else {
        Some((diff.approx(), shift_r))
    }
}

/// Solves the unique positive root `u in (0, 1]` of `u^2 + 2*B*u + C = 0` (`C < 0`)
/// cancellation-free via Vieta without overflowing `B^2` at extreme aspect ratios.
#[inline]
fn solve_single_interior_disk_root(b_over_vv: f64, c_over_vv: f64) -> f64 {
    if !b_over_vv.is_finite() || !c_over_vv.is_finite() || c_over_vv >= 0.0 {
        return 0.0;
    }
    let b_abs = b_over_vv.abs();
    let root = if b_abs > 1.0 {
        let ratio = (-c_over_vv / b_abs) / b_abs;
        b_abs * (1.0 + ratio).sqrt()
    } else {
        (b_over_vv * b_over_vv - c_over_vv).sqrt()
    };
    let u = if b_over_vv <= 0.0 {
        -b_over_vv + root
    } else {
        -c_over_vv / (b_over_vv + root)
    };
    if u.is_finite() {
        dmath::clamp_f64(u, 0.0, 1.0)
    } else {
        0.0
    }
}

/// Exact expansion-backed 2D intersection of segment `[p, q]` (`t in [0, 1]`) with the
/// strict **open disk** `||x - center|| < r_terms[0] + r_terms[1]`.
///
/// Immune to `p - center` cancellation, `hr + r` radius absorption, `cross = fx*vz - fz*vx`
/// rounding, and `proj >= vv` `(a, b) <-> (b, a)` asymmetry.
fn exact_exp_open_disk_interval(
    seg: &Segment2dExp,
    center: [f64; 2],
    r_terms: [f64; 2],
) -> Option<(f64, f64)> {
    let r_exp = Exp::from_two_sum(r_terms[0], r_terms[1]);
    if r_exp.sign() <= 0 {
        return None;
    }
    let mut fx = seg.px;
    fx.add_scalar(-center[0]);
    fx.compress();
    let mut fz = seg.pz;
    fz.add_scalar(-center[1]);
    fz.compress();
    let mut ex = seg.qx;
    ex.add_scalar(-center[0]);
    ex.compress();
    let mut ez = seg.qz;
    ez.add_scalar(-center[1]);
    ez.compress();

    let start_margin = exp_open_disk_margin(&fx, &fz, &r_exp);
    let end_margin = exp_open_disk_margin(&ex, &ez, &r_exp);
    if start_margin.is_some() && end_margin.is_some() {
        // Disk convexity: both endpoints strictly inside implies all of `[0, 1]` is inside.
        return Some((0.0, 1.0));
    }
    let Some((vx_n, vz_n, shift_v)) = Exp::normalize_pair(&seg.vx, &seg.vz) else {
        return if start_margin.is_some() {
            Some((0.0, 1.0))
        } else {
            None
        };
    };
    let mut vv_n = Exp::zero();
    vv_n.add_sq(&vx_n, 1.0);
    vv_n.add_sq(&vz_n, 1.0);
    vv_n.compress();
    let vv_val = vv_n.approx();

    // Single-endpoint interior: solve the unique root in `(0, 1]` cancellation-free via Vieta.
    if let Some((neg_margin, shift_r)) = start_margin {
        let c_over_vv = scale_by_pow2(neg_margin / vv_val, 2 * (shift_r - shift_v));
        let b_over_vv = if let Some((fx_n, fz_n, shift_f)) = Exp::normalize_pair(&fx, &fz) {
            let mut b_half = Exp::zero();
            b_half.add_mul(&fx_n, &vx_n, 1.0);
            b_half.add_mul(&fz_n, &vz_n, 1.0);
            scale_by_pow2(b_half.approx() / vv_val, shift_f - shift_v)
        } else {
            0.0
        };
        let t1 = solve_single_interior_disk_root(b_over_vv, c_over_vv);
        return Some((0.0, t1));
    }
    if let Some((neg_margin, shift_r)) = end_margin {
        let c_over_vv = scale_by_pow2(neg_margin / vv_val, 2 * (shift_r - shift_v));
        let e_over_vv = if let Some((ex_n, ez_n, shift_e)) = Exp::normalize_pair(&ex, &ez) {
            let mut e_half = Exp::zero();
            e_half.add_mul(&ex_n, &vx_n, -1.0);
            e_half.add_mul(&ez_n, &vz_n, -1.0);
            scale_by_pow2(e_half.approx() / vv_val, shift_e - shift_v)
        } else {
            0.0
        };
        let s = solve_single_interior_disk_root(e_over_vv, c_over_vv);
        return Some((dmath::max_f64(0.0, 1.0 - s), 1.0));
    }

    // Both endpoints are outside or on the rim: strict open-disk penetration occurs iff
    // both symmetric endpoint projections `proj_p = (c - p)·(q - p)` and `proj_q = (q - c)·(q - p)`
    // are strictly positive AND exact `cross^2 < r^2 * vv`.
    let (fx_n, fz_n, shift_f) = Exp::normalize_pair(&fx, &fz)?;
    let (ex_n, ez_n, shift_e) = Exp::normalize_pair(&ex, &ez)?;

    let mut proj_p = Exp::zero();
    proj_p.add_mul(&fx_n, &vx_n, -1.0);
    proj_p.add_mul(&fz_n, &vz_n, -1.0);
    if proj_p.sign() <= 0 {
        return None;
    }
    let mut proj_q = Exp::zero();
    proj_q.add_mul(&ex_n, &vx_n, 1.0);
    proj_q.add_mul(&ez_n, &vz_n, 1.0);
    if proj_q.sign() <= 0 {
        return None;
    }

    let (r_n, shift_r) = r_exp.normalize_one()?;
    let mut r2_n = Exp::zero();
    r2_n.add_sq(&r_n, 1.0);
    r2_n.compress();
    let mut r2_vv = Exp::zero();
    r2_vv.add_mul(&r2_n, &vv_n, 1.0);
    r2_vv.compress();

    let mut cross_n = Exp::zero();
    cross_n.add_mul(&fz_n, &vx_n, 1.0);
    cross_n.add_mul(&fx_n, &vz_n, -1.0);
    cross_n.compress();

    let diff_val = if let Some((cn, shift_c)) = cross_n.normalize_one() {
        let delta = 2 * (shift_f + shift_c - shift_r);
        if delta >= 6 {
            return None;
        }
        if delta <= -60 {
            r2_vv.approx()
        } else {
            let mut c2 = Exp::zero();
            c2.add_sq(&cn, 1.0);
            c2.compress();
            c2.scale_pow2(delta);
            let mut diff = r2_vv;
            diff.sub_exp(&c2);
            diff.compress();
            if diff.sign() <= 0 {
                return None;
            }
            diff.approx()
        }
    } else {
        r2_vv.approx()
    };

    let half_dt = dmath::clamp_f64(
        scale_by_pow2(diff_val.sqrt() / vv_val, shift_r - shift_v),
        0.0,
        1.0,
    );
    let t_p = dmath::clamp_f64(
        scale_by_pow2(proj_p.approx() / vv_val, shift_f - shift_v),
        0.0,
        1.0,
    );
    let t_q = dmath::clamp_f64(
        scale_by_pow2(proj_q.approx() / vv_val, shift_e - shift_v),
        0.0,
        1.0,
    );
    let (t0, t1) = if t_p < t_q {
        (
            dmath::max_f64(0.0, t_p - half_dt),
            dmath::min_f64(1.0, t_p + half_dt),
        )
    } else if t_p > t_q {
        (
            dmath::max_f64(0.0, 1.0 - (t_q + half_dt)),
            dmath::min_f64(1.0, 1.0 - dmath::max_f64(0.0, t_q - half_dt)),
        )
    } else {
        (
            dmath::max_f64(0.0, 0.5 - half_dt),
            dmath::min_f64(1.0, 0.5 + half_dt),
        )
    };
    if t0 <= t1 {
        Some((t0, t1))
    } else {
        let mid = dmath::clamp_f64(0.5 * (t0 + t1), 0.0, 1.0);
        Some((mid, mid))
    }
}

/// Exact per-axis slab interval `[lo, hi]` using non-cancelling exact endpoint differences.
#[inline]
fn exact_slab_axis_interval(
    p_over: &Exp,
    p_under: &Exp,
    q_over: &Exp,
    q_under: &Exp,
    v: &Exp,
) -> (f64, f64) {
    let v_sign = v.sign();
    if v_sign == 0 {
        return (0.0, 1.0);
    }
    let v_abs = v.approx().abs();
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    if v_sign > 0 {
        if p_under.sign() > 0 {
            lo = t_from_dists(p_under.approx(), -q_under.approx(), v_abs);
        }
        if q_over.sign() > 0 {
            hi = t_from_dists(-p_over.approx(), q_over.approx(), v_abs);
        }
    } else {
        if p_over.sign() > 0 {
            lo = t_from_dists(p_over.approx(), -q_over.approx(), v_abs);
        }
        if q_under.sign() > 0 {
            hi = t_from_dists(-p_under.approx(), q_under.approx(), v_abs);
        }
    }
    if lo > hi {
        std::mem::swap(&mut lo, &mut hi);
    }
    (lo, hi)
}

/// Exact expansion-backed 2D intersection of segment `[p, q]` (`t in [0, 1]`) with the
/// strict **open rectangle** `(-(half[0] + pad[0]), half[0] + pad[0]) ×
/// (-(half[1] + pad[1]), half[1] + pad[1])`.
///
/// Decides strict open-interior intersection via exact error-free SAT (immune to `sa - center`
/// pre-rounding, rotation dot-product rounding, `half + pad` absorption, and `p × q` rounding),
/// then returns the enclosing `[t0, t1]` via exact complementary-distance slab bounds (with
/// guaranteed midpoint fallback when proven-interior cross-axis bounds differ by `<= 1` ULP).
fn exact_exp_open_aabb_interval(
    seg: &Segment2dExp,
    half: [f64; 2],
    pad: [f64; 2],
) -> Option<(f64, f64)> {
    let ex_h = Exp::from_two_sum(half[0], pad[0]);
    let ez_h = Exp::from_two_sum(half[1], pad[1]);
    if ex_h.sign() <= 0 || ez_h.sign() <= 0 {
        return None;
    }

    let mut px_over = seg.px;
    px_over.sub_exp(&ex_h);
    px_over.compress();
    let mut qx_over = seg.qx;
    qx_over.sub_exp(&ex_h);
    qx_over.compress();
    if px_over.sign() >= 0 && qx_over.sign() >= 0 {
        return None;
    }

    let mut px_under = seg.px.negated();
    px_under.sub_exp(&ex_h);
    px_under.compress();
    let mut qx_under = seg.qx.negated();
    qx_under.sub_exp(&ex_h);
    qx_under.compress();
    if px_under.sign() >= 0 && qx_under.sign() >= 0 {
        return None;
    }

    let mut pz_over = seg.pz;
    pz_over.sub_exp(&ez_h);
    pz_over.compress();
    let mut qz_over = seg.qz;
    qz_over.sub_exp(&ez_h);
    qz_over.compress();
    if pz_over.sign() >= 0 && qz_over.sign() >= 0 {
        return None;
    }

    let mut pz_under = seg.pz.negated();
    pz_under.sub_exp(&ez_h);
    pz_under.compress();
    let mut qz_under = seg.qz.negated();
    qz_under.sub_exp(&ez_h);
    qz_under.compress();
    if pz_under.sign() >= 0 && qz_under.sign() >= 0 {
        return None;
    }

    let p_in =
        px_over.sign() < 0 && px_under.sign() < 0 && pz_over.sign() < 0 && pz_under.sign() < 0;
    let q_in =
        qx_over.sign() < 0 && qx_under.sign() < 0 && qz_over.sign() < 0 && qz_under.sign() < 0;
    let open_hit = if p_in || q_in {
        true
    } else if let Some((vx_n, vz_n, _)) = Exp::normalize_pair(&seg.vx, &seg.vz) {
        // Test the 4 open-box corners `(±ex_h, ±ez_h)` against directed line `p -> q`.
        // Note: `(+ex_h) - px = -px_over` and `(-ex_h) - px = px_under`.
        let cx_pos = px_over.negated();
        let cz_pos = pz_over.negated();
        let mut has_pos = false;
        let mut has_neg = false;
        for (cx_rel, cz_rel) in [
            (&px_under, &pz_under),
            (&cx_pos, &pz_under),
            (&cx_pos, &cz_pos),
            (&px_under, &cz_pos),
        ] {
            if let Some((dx_n, dz_n, _)) = Exp::normalize_pair(cx_rel, cz_rel) {
                let mut orient = Exp::zero();
                orient.add_mul(&vx_n, &dz_n, 1.0);
                orient.add_mul(&vz_n, &dx_n, -1.0);
                let s = orient.sign();
                if s > 0 {
                    has_pos = true;
                } else if s < 0 {
                    has_neg = true;
                }
                if has_pos && has_neg {
                    break;
                }
            }
        }
        has_pos && has_neg
    } else {
        false
    };
    if !open_hit {
        return None;
    }

    let (x0, x1) = exact_slab_axis_interval(&px_over, &px_under, &qx_over, &qx_under, &seg.vx);
    let (z0, z1) = exact_slab_axis_interval(&pz_over, &pz_under, &qz_over, &qz_under, &seg.vz);
    let t0 = dmath::max_f64(x0, z0);
    let t1 = dmath::min_f64(x1, z1);
    if t0 <= t1 {
        Some((t0, t1))
    } else {
        let mid = dmath::clamp_f64(0.5 * (t0 + t1), 0.0, 1.0);
        Some((mid, mid))
    }
}

/// Maximum distinct passable sub-portal gaps tracked per shared polygon edge in obstacle-aware A*.
const MAX_PORTAL_GAPS: usize = 8;

/// Conservative `f64` AABB broadphase entry for one active, valid path-blocking obstacle.
///
/// Computed solely from exact geometric fields (`center`, `half_extents`, `axis_x`, `axis_z`,
/// `min_y`, `max_y`, and `agent_radius`) — never trusts `bound_radius_xz` or assumes unit/orthogonal
/// axes (`xz_bounds == None` disables XZ culling for degenerate/singular mutated box axes).
#[derive(Clone, Copy, Debug)]
struct ActiveObstacle {
    idx: usize,
    y_lo: f64,
    y_hi: f64,
    /// `[min_x, max_x, min_z, max_z]`, or `None` when conservative XZ bounds are unbounded.
    xz_bounds: Option<[f64; 4]>,
}

impl ActiveObstacle {
    #[inline]
    fn overlaps_aabb(&self, aabb_min: Vec3, aabb_max: Vec3) -> bool {
        if (aabb_max.y as f64) < self.y_lo || (aabb_min.y as f64) > self.y_hi {
            return false;
        }
        if let Some([ox0, ox1, oz0, oz1]) = self.xz_bounds
            && ((aabb_max.x as f64) < ox0
                || (aabb_min.x as f64) > ox1
                || (aabb_max.z as f64) < oz0
                || (aabb_min.z as f64) > oz1)
        {
            return false;
        }
        true
    }

    #[inline]
    fn overlaps_segment_aabb(&self, a: Vec3, b: Vec3) -> bool {
        let ay = a.y as f64;
        let by = b.y as f64;
        if dmath::max_f64(ay, by) < self.y_lo || dmath::min_f64(ay, by) > self.y_hi {
            return false;
        }
        if let Some([ox0, ox1, oz0, oz1]) = self.xz_bounds {
            let ax = a.x as f64;
            let bx = b.x as f64;
            if dmath::max_f64(ax, bx) < ox0 || dmath::min_f64(ax, bx) > ox1 {
                return false;
            }
            let az = a.z as f64;
            let bz = b.z as f64;
            if dmath::max_f64(az, bz) < oz0 || dmath::min_f64(az, bz) > oz1 {
                return false;
            }
        }
        true
    }
}

impl ObstacleFootprint {
    /// Conservative sound vertical band `(y_lo, y_hi)` and inflated XZ AABB
    /// `[min_x, max_x, min_z, max_z]` for this obstacle inflated by `radius >= 0`, matching
    /// [`ObstacleFootprint::blocked_interval_on_segment`].
    ///
    /// Returns:
    /// - `None` if the obstacle has invalid/non-finite fields, inverted `min_y > max_y`,
    ///   negative half-extents, non-finite `radius`, or an empty interior (`r == 0` with zero
    ///   extent) — i.e., it can never block any segment.
    /// - `Some((y_lo, y_hi, None))` if the obstacle is valid but its XZ extent cannot be soundly
    ///   bounded (e.g., singular/near-singular box basis or floating-point overflow), so callers
    ///   MUST retain it without XZ culling.
    /// - `Some((y_lo, y_hi, Some([min_x, max_x, min_z, max_z])))` for a guaranteed conservative
    ///   superset of all XZ points that can penetrate the inflated obstacle.
    pub(crate) fn conservative_bounds_f64(
        &self,
        radius: f32,
    ) -> Option<(f64, f64, Option<[f64; 4]>)> {
        if !self.is_finite_footprint() || !radius.is_finite() {
            return None;
        }
        let (y_lo, y_hi) = self.vertical_band_f64(0.5)?;
        let r = dmath::max_f64(radius as f64, 0.0);
        let cx = self.center.x as f64;
        let cz = self.center.z as f64;
        let xz_pad = dmath::max_f64(1e-3, dmath::max_f64(cx.abs(), cz.abs()) * 1e-6);
        let bounds = match self.kind {
            ObstacleShape::Cylinder => {
                let hr = self.half_extents.x as f64;
                if hr < 0.0 || (hr == 0.0 && r == 0.0) {
                    return None;
                }
                let ext = (hr + r) * (1.0 + 1e-6) + xz_pad;
                if ext.is_finite() {
                    let min_x = cx - ext;
                    let max_x = cx + ext;
                    let min_z = cz - ext;
                    let max_z = cz + ext;
                    if min_x.is_finite()
                        && max_x.is_finite()
                        && min_z.is_finite()
                        && max_z.is_finite()
                    {
                        Some([min_x, max_x, min_z, max_z])
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            ObstacleShape::Box => {
                let hx = self.half_extents.x as f64;
                let hz = self.half_extents.z as f64;
                if hx < 0.0 || hz < 0.0 || (r == 0.0 && (hx == 0.0 || hz == 0.0)) {
                    return None;
                }
                let hx_r = hx + r;
                let hz_r = hz + r;
                let ux = self.axis_x.x as f64;
                let uz = self.axis_x.z as f64;
                let wx = self.axis_z.x as f64;
                let wz = self.axis_z.z as f64;
                // Invert `M = [[ux, uz], [wx, wz]]`: `|lx| <= hx + r, |lz| <= hz + r` implies
                // `|dx| <= (|wz|*hx_r + |uz|*hz_r) / |det|`, `|dz| <= (|wx|*hx_r + |ux|*hz_r) / |det|`.
                // When `M` is singular/near-singular or suffers catastrophic cancellation, fall back
                // to `None` (no XZ cull), and divide by a sound lower bound on `|det|`.
                let det_abs = (ux * wz - uz * wx).abs();
                let det_mag = (ux * wz).abs() + (uz * wx).abs();
                let det_err = 1e-12 * det_mag;
                if det_abs > 1e-6 && det_abs > det_err && det_abs.is_finite() {
                    let inv_det = 1.0 / (det_abs - det_err);
                    let ext_x =
                        (wz.abs() * hx_r + uz.abs() * hz_r) * inv_det * (1.0 + 1e-6) + xz_pad;
                    let ext_z =
                        (wx.abs() * hx_r + ux.abs() * hz_r) * inv_det * (1.0 + 1e-6) + xz_pad;
                    let min_x = cx - ext_x;
                    let max_x = cx + ext_x;
                    let min_z = cz - ext_z;
                    let max_z = cz + ext_z;
                    if min_x.is_finite()
                        && max_x.is_finite()
                        && min_z.is_finite()
                        && max_z.is_finite()
                    {
                        Some([min_x, max_x, min_z, max_z])
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        Some((y_lo, y_hi, bounds))
    }
}

/// Collects valid path-blocking obstacles whose conservative inflated bounds overlap the mesh AABB.
fn build_active_obstacles(
    obstacles: &[ObstacleFootprint],
    agent_radius: f32,
    mesh_min: Vec3,
    mesh_max: Vec3,
) -> Vec<ActiveObstacle> {
    let mut out = Vec::new();
    for (idx, obs) in obstacles.iter().enumerate() {
        if !obs.blocks_path {
            continue;
        }
        let Some((y_lo_raw, y_hi_raw, xz_bounds)) = obs.conservative_bounds_f64(agent_radius)
        else {
            continue;
        };
        let y_pad = dmath::max_f64(1e-3, dmath::max_f64(y_lo_raw.abs(), y_hi_raw.abs()) * 1e-6);
        let entry = ActiveObstacle {
            idx,
            y_lo: y_lo_raw - y_pad,
            y_hi: y_hi_raw + y_pad,
            xz_bounds,
        };
        if entry.overlaps_aabb(mesh_min, mesh_max) {
            out.push(entry);
        }
    }
    out
}

/// Returns `(t0, t1, closed_lo, closed_hi)` for the sub-interval `⊆ [0.0, 1.0]` where linear
/// function `f(t) = y0 + t*(y1 - y0)` satisfies `f(t) > bound` (`gt == true`) or `f(t) < bound`
/// (`gt == false`). Strict crossings are open (`false`); endpoints `0.0`/`1.0` where the strict
/// inequality already holds are closed (`true`).
#[inline]
fn linear_strict_halfspace_t(
    y0: f64,
    y1: f64,
    bound: f64,
    gt: bool,
) -> Option<(f64, f64, bool, bool)> {
    let d0 = if gt { y0 - bound } else { bound - y0 };
    let d1 = if gt { y1 - bound } else { bound - y1 };
    if d0 > 0.0 && d1 > 0.0 {
        Some((0.0, 1.0, true, true))
    } else if d0 <= 0.0 && d1 <= 0.0 {
        None
    } else {
        let denom = if gt { y0 - y1 } else { y1 - y0 };
        let t = dmath::clamp_f64(d0 / denom, 0.0, 1.0);
        if d0 > 0.0 {
            Some((0.0, t, true, false))
        } else {
            Some((t, 1.0, false, true))
        }
    }
}

/// Exact closed parameter sub-intervals `⊆ [0.0, 1.0]` (at most 2 disjoint intervals) where the
/// vertical riser connecting `y_cur(t) = y_cl + t*(y_cr - y_cl)` to `y_nb(t) = y_nl + t*(y_nr - y_nl)`
/// overlaps `[y_lo, y_hi]` (`y_lo <= y_hi`).
///
/// Handles flat, parallel-sloped, crossed-slope (interior split into `[0, e0]` and `[e1, 1]`),
/// and exact single-point touching (`ty0 == ty1`) stepped portals.
fn riser_y_overlap_t(
    y_cl: f64,
    y_cr: f64,
    y_nl: f64,
    y_nr: f64,
    y_lo: f64,
    y_hi: f64,
) -> ([(f64, f64); 2], usize) {
    type HalfIv = (f64, f64, bool, bool);
    let intersect = |a: Option<HalfIv>, b: Option<HalfIv>| -> Option<HalfIv> {
        let (a0, a1, al, ar) = a?;
        let (b0, b1, bl, br) = b?;
        let (lo, cl) = if a0 > b0 {
            (a0, al)
        } else if b0 > a0 {
            (b0, bl)
        } else {
            (a0, al && bl)
        };
        let (hi, cr) = if a1 < b1 {
            (a1, ar)
        } else if b1 < a1 {
            (b1, br)
        } else {
            (a1, ar && br)
        };
        (lo < hi || (lo == hi && cl && cr)).then_some((lo, hi, cl, cr))
    };
    let mut ivs = [(0.0_f64, 1.0_f64), (0.0_f64, 0.0_f64)];
    let mut count = 1usize;
    for (e0, e1, ec0, ec1) in [
        intersect(
            linear_strict_halfspace_t(y_cl, y_cr, y_hi, true),
            linear_strict_halfspace_t(y_nl, y_nr, y_hi, true),
        ),
        intersect(
            linear_strict_halfspace_t(y_cl, y_cr, y_lo, false),
            linear_strict_halfspace_t(y_nl, y_nr, y_lo, false),
        ),
    ]
    .into_iter()
    .flatten()
    {
        let mut next = [(0.0_f64, 0.0_f64); 2];
        let mut next_count = 0usize;
        for &(lo, hi) in &ivs[..count] {
            let disjoint = e1 < lo || (e1 == lo && !ec1) || e0 > hi || (e0 == hi && !ec0);
            if disjoint {
                if next_count < 2 {
                    next[next_count] = (lo, hi);
                    next_count += 1;
                }
                continue;
            }
            if (e0 > lo || (e0 == lo && !ec0)) && next_count < 2 {
                next[next_count] = (lo, dmath::min_f64(hi, e0));
                next_count += 1;
            }
            if (e1 < hi || (e1 == hi && !ec1)) && next_count < 2 {
                next[next_count] = (dmath::max_f64(lo, e1), hi);
                next_count += 1;
            }
        }
        ivs = next;
        count = next_count;
        if count == 0 {
            break;
        }
    }
    (ivs, count)
}

/// Sweeps the exact union of blocked parameter intervals across `cur_obs` along portal
/// `[left, right]` (plus optional `stepped_riser` obstacles covering the full vertical riser
/// between `cur_poly` and `nb_poly` on stepped multi-level portals) and writes up to
/// [`MAX_PORTAL_GAPS`] uncovered passable sub-portals `(sub_left, sub_right, pass_mid)`
/// into `out_gaps`, sorted by `(width DESC, g0 ASC)`.
fn portal_clear_gaps_into(
    obstacles: &[ObstacleFootprint],
    cur_obs: &[usize],
    stepped_riser: Option<(&[usize], f32, f32)>,
    portal: (Vec3, Vec3),
    agent_radius: f32,
    blocked_buf: &mut Vec<(f32, f32)>,
    out_gaps: &mut Vec<(Vec3, Vec3, Vec3)>,
) {
    let (left, right) = portal;
    out_gaps.clear();
    if cur_obs.is_empty() && stepped_riser.as_ref().is_none_or(|(r, _, _)| r.is_empty()) {
        out_gaps.push((left, right, (left + right) * 0.5));
        return;
    }
    blocked_buf.clear();
    for &oi in cur_obs {
        let obs = &obstacles[oi];
        if !obs.blocks_path {
            continue;
        }
        if let Some((t0, t1)) = obs.blocked_interval_on_segment(left, right, agent_radius) {
            blocked_buf.push((t0, t1));
        }
    }
    if let Some((riser_obs, nb_y_l, nb_y_r)) = stepped_riser {
        let y_cl = left.y as f64;
        let y_cr = right.y as f64;
        let y_nl = nb_y_l as f64;
        let y_nr = nb_y_r as f64;
        for &oi in riser_obs {
            let obs = &obstacles[oi];
            if !obs.blocks_path {
                continue;
            }
            let Some((y_lo, y_hi)) = obs.vertical_band_f64(0.5) else {
                continue;
            };
            let (y_ivs, y_iv_count) = riser_y_overlap_t(y_cl, y_cr, y_nl, y_nr, y_lo, y_hi);
            if y_iv_count == 0 {
                continue;
            }
            // Clamping the f64 midpoint to `[obs.min_y, obs.max_y]` guarantees `y_probe` lies
            // within `[obs.min_y, obs.max_y] ⊆ [y_lo, y_hi]` for every finite `min_y <= max_y`.
            let y_probe = dmath::clamp(
                (0.5 * (obs.min_y as f64 + obs.max_y as f64)) as f32,
                obs.min_y,
                obs.max_y,
            );
            let p_a = Vec3::new(left.x, y_probe, left.z);
            let p_b = Vec3::new(right.x, y_probe, right.z);
            if let Some((t0, t1)) = obs.blocked_interval_on_segment(p_a, p_b, agent_radius) {
                for &(ty0, ty1) in &y_ivs[..y_iv_count] {
                    let c0 = dmath::max_f64(t0 as f64, ty0);
                    let c1 = dmath::min_f64(t1 as f64, ty1);
                    if c0 < c1
                        || (ty0 == ty1
                            && ((ty0 > t0 as f64 && ty0 < t1 as f64)
                                || (ty0 == 0.0 && t0 == 0.0)
                                || (ty0 == 1.0 && t1 == 1.0)))
                    {
                        blocked_buf.push(round_interval_outward_f32(c0, c1));
                    }
                }
            }
        }
    }
    if blocked_buf.is_empty() {
        out_gaps.push((left, right, (left + right) * 0.5));
        return;
    }

    blocked_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let portal_len = dist_sq_xz(left, right).sqrt();
    let min_gap_t = if portal_len > 1e-3 {
        dmath::max(1e-6, 1e-3 / portal_len)
    } else {
        2.0
    };

    let mut cursor = 0.0_f32;
    let mut raw_gaps: [(f32, f32); MAX_PORTAL_GAPS] = [(0.0, 0.0); MAX_PORTAL_GAPS];
    let mut gap_count = 0usize;
    let mut push_gap = |g0: f32, g1: f32| {
        if g1 - g0 < min_gap_t {
            return;
        }
        let mut slot = gap_count;
        if slot == MAX_PORTAL_GAPS {
            // Keep top `MAX_PORTAL_GAPS` by `(width DESC, g0 ASC)`.
            let w_new = g1 - g0;
            let (last0, last1) = raw_gaps[MAX_PORTAL_GAPS - 1];
            let w_last = last1 - last0;
            if w_new < w_last || (w_new == w_last && g0 >= last0) {
                return;
            }
            slot = MAX_PORTAL_GAPS - 1;
        } else {
            gap_count += 1;
        }
        raw_gaps[slot] = (g0, g1);
        // Insertion-sort descending by width, ascending by `g0`.
        let mut k = slot;
        while k > 0 {
            let (a0, a1) = raw_gaps[k - 1];
            let (b0, b1) = raw_gaps[k];
            let wa = a1 - a0;
            let wb = b1 - b0;
            if wb > wa || (wb == wa && b0 < a0) {
                raw_gaps.swap(k - 1, k);
                k -= 1;
            } else {
                break;
            }
        }
    };

    for &(t0, t1) in blocked_buf.iter() {
        if t0 > cursor {
            push_gap(cursor, t0);
        }
        if t1 > cursor {
            cursor = t1;
        }
        if cursor >= 1.0 {
            break;
        }
    }
    if cursor < 1.0 {
        push_gap(cursor, 1.0);
    }

    let edge = right - left;
    for &(g0, g1) in &raw_gaps[..gap_count] {
        let sub_left = left + edge * g0;
        let sub_right = left + edge * g1;
        let pass_mid = left + edge * (0.5 * (g0 + g1));
        out_gaps.push((sub_left, sub_right, pass_mid));
    }
}

#[inline]
fn first_blocking_obs_index(
    obstacles: &[ObstacleFootprint],
    obs_indices: &[usize],
    point: Vec3,
    agent_radius: f32,
) -> Option<usize> {
    obs_indices.iter().copied().find(|&oi| {
        let obs = &obstacles[oi];
        obs.blocks_path && obs.push_out_xz(point, agent_radius).is_some()
    })
}

#[inline]
fn point_blocked_by_obs_indices(
    obstacles: &[ObstacleFootprint],
    obs_indices: &[usize],
    point: Vec3,
    agent_radius: f32,
) -> bool {
    first_blocking_obs_index(obstacles, obs_indices, point, agent_radius).is_some()
}

#[inline]
fn segment_blocked_by_obs_indices(
    obstacles: &[ObstacleFootprint],
    obs_indices: &[usize],
    a: Vec3,
    b: Vec3,
    agent_radius: f32,
) -> bool {
    obs_indices.iter().any(|&oi| {
        let obs = &obstacles[oi];
        obs.blocks_path
            && obs
                .blocked_interval_on_segment(a, b, agent_radius)
                .is_some()
    })
}

#[inline]
fn segment_blocked_by_active_obs(
    active_obs: &[ActiveObstacle],
    obstacles: &[ObstacleFootprint],
    a: Vec3,
    b: Vec3,
    agent_radius: f32,
) -> bool {
    active_obs.iter().any(|ao| {
        ao.overlaps_segment_aabb(a, b)
            && obstacles[ao.idx]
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
    /// Full obstacle-free walkable path found from `start` to `goal` (optimal on obstacle-free
    /// meshes when `max_expansions` is not reached; dynamic-obstacle queries may use bounded
    /// portal-gap sampling, clean-polygon collapses, and greedy shortcutting).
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

/// Diagnostic reason identifying which failure branch caused [`find_path_with_diagnostics`]
/// (or `nav::step` via [`NavUnreachableTrace`](crate::NavUnreachableTrace)) to return
/// [`PathStatus::Unreachable`].
///
/// Returned as `Some(reason)` if and only if `path.status == PathStatus::Unreachable`
/// (`None` for [`PathStatus::Complete`] and [`PathStatus::Partial`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnreachableReason {
    /// The navigation mesh contains zero polygons (`mesh.is_empty()`).
    EmptyMesh,
    /// `query.area_mask` was `0`, so no polygon can match `(poly.area_mask & area_mask) != 0`.
    EmptyAreaMask,
    /// [`nearest_point`] found no walkable polygon matching `query.area_mask` within
    /// `query.max_vertical_snap` of `start`.
    StartSnapFailed,
    /// `start` snapped to `start_point`, but [`nearest_point`] found no walkable polygon
    /// matching `query.area_mask` within `query.max_vertical_snap` of `goal`.
    GoalSnapFailed {
        /// Snapped walkable start point on `mesh`.
        start_point: NavPoint,
    },
    /// Both endpoints snapped onto `mesh`, but `start_point.pos` lies strictly inside active
    /// path-blocking obstacle `query.obstacles[obstacle_index]` (lowest canonical index when
    /// multiple blocking obstacles cover `start_point.pos`).
    StartObstructed {
        /// Snapped walkable start point on `mesh`.
        start_point: NavPoint,
        /// Snapped walkable goal point on `mesh`.
        goal_point: NavPoint,
        /// Stable index into [`PathQuery::obstacles`] (`blocks_path == true`) of the first
        /// canonical obstacle covering `start_point.pos`.
        obstacle_index: usize,
    },
    /// Both endpoints snapped onto `mesh` and `start_point.pos` is clear, but `goal_point.pos`
    /// lies strictly inside active path-blocking obstacle `query.obstacles[obstacle_index]`
    /// (lowest canonical index when multiple blocking obstacles cover `goal_point.pos`).
    GoalObstructed {
        /// Snapped walkable start point on `mesh`.
        start_point: NavPoint,
        /// Snapped walkable goal point on `mesh`.
        goal_point: NavPoint,
        /// Stable index into [`PathQuery::obstacles`] (`blocks_path == true`) of the first
        /// canonical obstacle covering `goal_point.pos`.
        obstacle_index: usize,
    },
    /// Both endpoints snapped onto `mesh` and were unobstructed, but A* exhausted its open set
    /// without reaching `goal_point` (disconnected mesh components, area-mask barrier, or
    /// dynamic obstacles sealing all candidate corridors).
    NoRoute {
        /// Snapped walkable start point on `mesh`.
        start_point: NavPoint,
        /// Snapped walkable goal point on `mesh`.
        goal_point: NavPoint,
        /// Polygon index of the closest reached A* frontier node (`start_point.poly` if no
        /// neighbor transition was passable).
        best_frontier_poly: u32,
        /// Surface entry position on `best_frontier_poly` of the closest reached A* frontier node.
        best_frontier_pos: Vec3,
        /// Number of active path-blocking obstacles whose conservative bounds overlapped the mesh
        /// (`0` when the obstacle-free A* fast path ran).
        active_obstacle_count: usize,
    },
}

impl UnreachableReason {
    /// Returns the snapped start point when `start` successfully snapped onto `mesh`.
    #[inline]
    #[must_use]
    pub fn start_point(&self) -> Option<NavPoint> {
        match *self {
            Self::EmptyMesh | Self::EmptyAreaMask | Self::StartSnapFailed => None,
            Self::GoalSnapFailed { start_point }
            | Self::StartObstructed { start_point, .. }
            | Self::GoalObstructed { start_point, .. }
            | Self::NoRoute { start_point, .. } => Some(start_point),
        }
    }

    /// Returns the snapped goal point when both `start` and `goal` snapped onto `mesh`.
    #[inline]
    #[must_use]
    pub fn goal_point(&self) -> Option<NavPoint> {
        match *self {
            Self::EmptyMesh
            | Self::EmptyAreaMask
            | Self::StartSnapFailed
            | Self::GoalSnapFailed { .. } => None,
            Self::StartObstructed { goal_point, .. }
            | Self::GoalObstructed { goal_point, .. }
            | Self::NoRoute { goal_point, .. } => Some(goal_point),
        }
    }

    /// Returns the stable [`PathQuery::obstacles`] index when an endpoint was directly
    /// obstructed (`StartObstructed` or `GoalObstructed`).
    #[inline]
    #[must_use]
    pub fn obstacle_index(&self) -> Option<usize> {
        match *self {
            Self::StartObstructed { obstacle_index, .. }
            | Self::GoalObstructed { obstacle_index, .. } => Some(obstacle_index),
            Self::EmptyMesh
            | Self::EmptyAreaMask
            | Self::StartSnapFailed
            | Self::GoalSnapFailed { .. }
            | Self::NoRoute { .. } => None,
        }
    }

    /// Hashes this reason deterministically into `h` (cross-arch identical across
    /// `wasm32 == x86_64 == arm64`, canonicalizing `-0.0` and `NaN` via `Fnv1a64`).
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        let hash_np = |h: &mut Fnv1a64, np: NavPoint| {
            h.write_vec3(np.pos);
            h.write_u32(np.poly);
            h.write_f32(np.dist_sq);
        };
        match *self {
            Self::EmptyMesh => h.write_u8(0),
            Self::EmptyAreaMask => h.write_u8(1),
            Self::StartSnapFailed => h.write_u8(2),
            Self::GoalSnapFailed { start_point } => {
                h.write_u8(3);
                hash_np(h, start_point);
            }
            Self::StartObstructed {
                start_point,
                goal_point,
                obstacle_index,
            } => {
                h.write_u8(4);
                hash_np(h, start_point);
                hash_np(h, goal_point);
                h.write_u64(obstacle_index as u64);
            }
            Self::GoalObstructed {
                start_point,
                goal_point,
                obstacle_index,
            } => {
                h.write_u8(5);
                hash_np(h, start_point);
                hash_np(h, goal_point);
                h.write_u64(obstacle_index as u64);
            }
            Self::NoRoute {
                start_point,
                goal_point,
                best_frontier_poly,
                best_frontier_pos,
                active_obstacle_count,
            } => {
                h.write_u8(6);
                hash_np(h, start_point);
                hash_np(h, goal_point);
                h.write_u32(best_frontier_poly);
                h.write_vec3(best_frontier_pos);
                h.write_u64(active_obstacle_count as u64);
            }
        }
    }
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
    let (hit, _) = raycast_nav_walk::<false, _>(mesh, start, end, area_mask, |_, _, _, _| false)?;
    Ok(hit)
}

/// Same polygon-to-polygon XZ walk as [`raycast_nav`], additionally testing every piecewise-linear
/// surface sub-segment inside each traversed polygon (splitting non-planar `>= 4`-vertex polygons
/// along crossed internal fan diagonals via `poly_surface_segment_points`, including the final
/// segment up to `hit.point` when hitting a wall) and every stepped-portal vertical riser
/// `(exit_cur -> enter_nb)` with `segment_blocked`. Returns `(hit, blocked_by_segment)`.
pub(crate) fn raycast_nav_checked<F>(
    mesh: &NavMesh,
    start: NavPoint,
    end: Vec3,
    area_mask: u32,
    mut segment_blocked: F,
) -> Result<(NavRaycastHit, bool), Error>
where
    F: FnMut(Vec3, Vec3) -> bool,
{
    raycast_nav_walk::<true, _>(mesh, start, end, area_mask, |_, a, b, _| {
        segment_blocked(a, b)
    })
}

/// One piecewise-linear 3D leg traced during [`move_along_surface_traced`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfaceLeg {
    /// Walkable polygon containing this leg (or the pre-riser polygon when `is_riser == true`).
    pub poly: Option<u32>,
    pub a: Vec3,
    pub b: Vec3,
    /// `true` for a vertical stepped-portal riser connecting two distinct polygon heights at the
    /// same XZ position (`a.xz == b.xz`, `a.y != b.y`).
    pub is_riser: bool,
}

#[inline(always)]
fn raycast_nav_walk<const CHECK_SEGMENTS: bool, F>(
    mesh: &NavMesh,
    start: NavPoint,
    end: Vec3,
    area_mask: u32,
    mut segment_blocked: F,
) -> Result<(NavRaycastHit, bool), Error>
where
    F: FnMut(u32, Vec3, Vec3, bool) -> bool,
{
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
        return Ok((
            NavRaycastHit {
                hit_wall: true,
                toi: 0.0,
                point: clamped,
                normal: Vec3::ZERO,
                poly: start.poly,
            },
            false,
        ));
    }

    let dx = end.x - start.pos.x;
    let dz = end.z - start.pos.z;
    let disp_len = (dx * dx + dz * dz).sqrt();
    if disp_len <= 1e-6 {
        let y = mesh.poly_surface_y(start.poly, start.pos.x, start.pos.z);
        let point = Vec3::new(start.pos.x, y, start.pos.z);
        let blocked = CHECK_SEGMENTS && segment_blocked(start.poly, start.pos, point, false);
        return Ok((
            NavRaycastHit {
                hit_wall: false,
                toi: 1.0,
                point,
                normal: Vec3::ZERO,
                poly: start.poly,
            },
            blocked,
        ));
    }

    let verts = mesh.vertices();
    let check_poly_leg = |poly_idx: u32, a: Vec3, b: Vec3, cb: &mut F| -> bool {
        if !CHECK_SEGMENTS {
            return false;
        }
        let poly = &polys[poly_idx as usize];
        if poly_is_planar(verts, poly) {
            return cb(poly_idx, a, b, false);
        }
        let mut pts = [Vec3::ZERO; MAX_POLY_VERTS];
        let count = poly_surface_segment_points(mesh, poly_idx, false, a, b, &mut pts);
        if count <= 1 {
            return cb(poly_idx, a, b, false);
        }
        for w in pts[..count].windows(2) {
            if cb(poly_idx, w[0], w[1], false) {
                return true;
            }
        }
        false
    };
    let mut cur_poly = start.poly;
    let mut prev_poly: Option<u32> = None;
    let mut t_cur = 0.0_f32;
    let mut cur_p = start.pos;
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
            let point = Vec3::new(end.x, y, end.z);
            let blocked = check_poly_leg(cur_poly, cur_p, point, &mut segment_blocked);
            return Ok((
                NavRaycastHit {
                    hit_wall: false,
                    toi: 1.0,
                    point,
                    normal: Vec3::ZERO,
                    poly: cur_poly,
                },
                blocked,
            ));
        };

        if t_exit >= 1.0 - 1e-6 {
            let y = mesh.poly_surface_y(cur_poly, end.x, end.z);
            let point = Vec3::new(end.x, y, end.z);
            let blocked = check_poly_leg(cur_poly, cur_p, point, &mut segment_blocked);
            return Ok((
                NavRaycastHit {
                    hit_wall: false,
                    toi: 1.0,
                    point,
                    normal: Vec3::ZERO,
                    poly: cur_poly,
                },
                blocked,
            ));
        }

        if let Some(nb) = poly.neighbors[exit_edge]
            && (polys[nb as usize].area_mask & area_mask) != 0
            && Some(nb) != prev_poly
        {
            let next_t = dmath::max(t_cur, t_exit);
            if CHECK_SEGMENTS {
                let t_step = dmath::clamp(next_t, 0.0, 1.0);
                let ex = start.pos.x + dx * t_step;
                let ez = start.pos.z + dz * t_step;
                let ey_cur = mesh.poly_surface_y(cur_poly, ex, ez);
                let exit_cur = Vec3::new(ex, ey_cur, ez);
                if check_poly_leg(cur_poly, cur_p, exit_cur, &mut segment_blocked) {
                    return Ok((
                        NavRaycastHit {
                            hit_wall: false,
                            toi: t_step,
                            point: exit_cur,
                            normal: Vec3::ZERO,
                            poly: cur_poly,
                        },
                        true,
                    ));
                }
                let ey_nb = mesh.poly_surface_y(nb, ex, ez);
                let enter_nb = Vec3::new(ex, ey_nb, ez);
                if ey_nb != ey_cur && segment_blocked(cur_poly, exit_cur, enter_nb, true) {
                    return Ok((
                        NavRaycastHit {
                            hit_wall: false,
                            toi: t_step,
                            point: enter_nb,
                            normal: Vec3::ZERO,
                            poly: nb,
                        },
                        true,
                    ));
                }
                cur_p = enter_nb;
            }
            prev_poly = Some(cur_poly);
            cur_poly = nb;
            t_cur = next_t;
            continue;
        }

        let toi = dmath::clamp(t_exit, 0.0, 1.0);
        let hx = start.pos.x + dx * toi;
        let hz = start.pos.z + dz * toi;
        let hy = mesh.poly_surface_y(cur_poly, hx, hz);
        let point = Vec3::new(hx, hy, hz);
        let blocked = check_poly_leg(cur_poly, cur_p, point, &mut segment_blocked);
        return Ok((
            NavRaycastHit {
                hit_wall: true,
                toi,
                point,
                normal: wall_n,
                poly: cur_poly,
            },
            blocked,
        ));
    }

    let toi = dmath::clamp(t_cur, 0.0, 1.0);
    let hx = start.pos.x + dx * toi;
    let hz = start.pos.z + dz * toi;
    let hy = mesh.poly_surface_y(cur_poly, hx, hz);
    let point = Vec3::new(hx, hy, hz);
    let blocked = check_poly_leg(cur_poly, cur_p, point, &mut segment_blocked);
    Ok((
        NavRaycastHit {
            hit_wall: true,
            toi,
            point,
            normal: Vec3::ZERO,
            poly: cur_poly,
        },
        blocked,
    ))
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
    let mut unused = Vec::new();
    move_along_surface_core::<false>(mesh, start, target, area_mask, &mut unused)
}

/// Bit-identical to [`move_along_surface`], additionally recording every traversed 3D
/// surface leg (including non-planar fan sub-segments, stepped risers, continuous wall-slide
/// legs — bridging the `1e-4 m` inward wall-pullback with a single chord from the wall hit
/// so flush wall slides follow the true boundary without synthetic perpendicular spikes, at
/// the trade-off of `<= 1e-4 m` lateral chord offset near the wall — and final polygon
/// projection) into `legs`.
pub(crate) fn move_along_surface_traced(
    mesh: &NavMesh,
    start: NavPoint,
    target: Vec3,
    area_mask: u32,
    legs: &mut Vec<SurfaceLeg>,
) -> Result<NavPoint, Error> {
    legs.clear();
    move_along_surface_core::<true>(mesh, start, target, area_mask, legs)
}

#[inline(always)]
fn move_along_surface_core<const TRACE: bool>(
    mesh: &NavMesh,
    start: NavPoint,
    target: Vec3,
    area_mask: u32,
    legs: &mut Vec<SurfaceLeg>,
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
        if TRACE && clamped != start.pos {
            legs.push(SurfaceLeg {
                poly: Some(start.poly),
                a: start.pos,
                b: clamped,
                is_riser: false,
            });
        }
        return Ok(NavPoint {
            pos: clamped,
            poly: start.poly,
            dist_sq: 0.0,
        });
    }

    let mut cur = start;
    let mut rem = Vec3::new(target.x - start.pos.x, 0.0, target.z - start.pos.z);
    let mut pending_wall_start: Option<Vec3> = None;

    for _ in 0..4 {
        if rem.x * rem.x + rem.z * rem.z <= 1e-10 {
            break;
        }
        let dest = Vec3::new(
            dmath::clamp(cur.pos.x + rem.x, -MAX_NAV_COORD, MAX_NAV_COORD),
            dmath::clamp(cur.pos.y, -MAX_NAV_COORD, MAX_NAV_COORD),
            dmath::clamp(cur.pos.z + rem.z, -MAX_NAV_COORD, MAX_NAV_COORD),
        );
        let hit = if TRACE {
            let (h, _) =
                raycast_nav_walk::<true, _>(mesh, cur, dest, area_mask, |poly, a, b, is_riser| {
                    let leg_a = if is_riser {
                        a
                    } else {
                        pending_wall_start.take().unwrap_or(a)
                    };
                    legs.push(SurfaceLeg {
                        poly: Some(poly),
                        a: leg_a,
                        b,
                        is_riser,
                    });
                    false
                })?;
            h
        } else {
            raycast_nav(mesh, cur, dest, area_mask)?
        };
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
            let prev_pos = pending_wall_start.take().unwrap_or(cur.pos);
            let nudged = cur.pos - wn * 1e-4;
            let (inward_pos, _) = mesh.closest_point_on_poly(cur.poly, nudged);
            cur.pos = inward_pos;
            if TRACE && inward_pos != prev_pos {
                pending_wall_start = Some(prev_pos);
            }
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
    if TRACE {
        let tail_start = pending_wall_start.take().unwrap_or(cur.pos);
        if clamped != tail_start {
            legs.push(SurfaceLeg {
                poly: Some(cur.poly),
                a: tail_start,
                b: clamped,
                is_riser: false,
            });
        }
    }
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
pub(crate) fn f32_total_order_key(x: f32) -> u32 {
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

/// Maximum interior detour candidate points considered per intra-polygon obstacle leg.
const MAX_DETOUR_CANDIDATES: usize = 48;
/// Maximum graph nodes (`start + MAX_DETOUR_CANDIDATES + end`) in `poly_obstacle_leg`.
const MAX_LEG_NODES: usize = MAX_DETOUR_CANDIDATES + 2;

/// Maximum lookahead window during bounded greedy shortcutting of a safe polyline.
const SHORTCUT_WINDOW: usize = 16;

/// Special `entry_edge` tag for the start state in portal-keyed obstacle-aware A*.
const START_EDGE: u8 = u8::MAX - 2;
/// Special `entry_edge` tag for clean polygons (empty local obstacle set) entered from any edge.
const CLEAN_EDGE: u8 = u8::MAX - 1;
/// Special `entry_edge` tag for the virtual goal state `(goal_pt.poly, GOAL_EDGE, 0)`.
const GOAL_EDGE: u8 = u8::MAX;

/// Deterministic ordered priority queue entry for portal-keyed obstacle-aware A*.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenState {
    f_ord: u32,
    g_ord: u32,
    poly: u32,
    entry_edge: u8,
    gap_idx: u8,
    state_idx: u32,
}

impl Ord for OpenState {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for `BinaryHeap` (min-heap).
        other
            .f_ord
            .cmp(&self.f_ord)
            .then_with(|| other.g_ord.cmp(&self.g_ord))
            .then_with(|| other.poly.cmp(&self.poly))
            .then_with(|| other.entry_edge.cmp(&self.entry_edge))
            .then_with(|| other.gap_idx.cmp(&self.gap_idx))
            .then_with(|| other.state_idx.cmp(&self.state_idx))
    }
}

impl PartialOrd for OpenState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct SearchState {
    poly: u32,
    entry_edge: u8,
    gap_idx: u8,
    g_score: f32,
    parent: Option<usize>,
    /// Recorded clear sub-portal `(sub_left, sub_right)` crossed to enter this state (if any).
    portal: Option<(Vec3, Vec3)>,
    /// Portal exit point on parent polygon's edge (equals `entry_pos` on contiguous edges;
    /// differs in `y` on stepped multi-level voxel portals).
    step_pos: Vec3,
    /// Point on `self.poly` where the agent starts traversing `self.poly`.
    entry_pos: Vec3,
    /// `true` if the crossed portal between `parent.poly` and `self.poly` has differing endpoint
    /// elevations (`stepped_portal`), even if `pass_mid` happens to cross at `dy == 0`.
    stepped_portal: bool,
    /// Intermediate obstacle-detour corners inside `parent.poly` between `parent.entry_pos`
    /// and `self.step_pos`.
    leg_corners: Vec<Vec3>,
    closed: bool,
}

/// Generates 4 inflated detour corners around `obs` with `extra_world` meters of perpendicular
/// world-space clearance outside `obs`'s `agent_radius`-inflated footprint in XZ.
///
/// For `Box`, uses the exact local-to-world inverse of `[[axis_x.x, axis_x.z], [axis_z.x, axis_z.z]]`
/// and scales `extra_world` by `||axis_x||` / `||axis_z||` so rotated, scaled, and sheared boxes
/// receive accurate world-space clearance (returns `None` on singular axes).
fn obstacle_detour_corners_xz(
    obs: &ObstacleFootprint,
    seg_dir: Vec3,
    seg_perp: Vec3,
    agent_radius: f32,
    extra_world: f32,
) -> Option<[(f32, f32); 4]> {
    let cx = obs.center.x as f64;
    let cz = obs.center.z as f64;
    let r = dmath::max_f64(agent_radius as f64, 0.0);
    let ew = dmath::max_f64(extra_world as f64, 0.0);
    match obs.kind {
        ObstacleShape::Box => {
            let ux = obs.axis_x.x as f64;
            let uz = obs.axis_x.z as f64;
            let wx = obs.axis_z.x as f64;
            let wz = obs.axis_z.z as f64;
            let det = ux * wz - uz * wx;
            let det_mag = (ux * wz).abs() + (uz * wx).abs();
            if det.abs() <= 1e-6 || det.abs() <= 1e-12 * det_mag || !det.is_finite() {
                return None;
            }
            let inv_det = 1.0 / det;
            let ax_len = (ux * ux + uz * uz).sqrt();
            let az_len = (wx * wx + wz * wz).sqrt();
            let lx0 = obs.half_extents.x as f64 + r;
            let lz0 = obs.half_extents.z as f64 + r;
            let span_x = (wz.abs() * lx0 + uz.abs() * lz0) * inv_det.abs();
            let span_z = (wx.abs() * lx0 + ux.abs() * lz0) * inv_det.abs();
            let world_scale =
                dmath::max_f64(1.0, dmath::max_f64(cx.abs() + span_x, cz.abs() + span_z));
            let extra = dmath::max_f64(ew, (2.0 * f32::EPSILON as f64) * world_scale);
            let lx = lx0 + extra * ax_len;
            let lz = lz0 + extra * az_len;
            if !lx.is_finite() || !lz.is_finite() {
                return None;
            }
            let signs = [(-1.0_f64, -1.0_f64), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
            let mut out = [(0.0_f32, 0.0_f32); 4];
            for (dst, (sx, sz)) in out.iter_mut().zip(signs) {
                let clx = sx * lx;
                let clz = sz * lz;
                let rx = (cx + (wz * clx - uz * clz) * inv_det) as f32;
                let rz = (cz + (-wx * clx + ux * clz) * inv_det) as f32;
                if !rx.is_finite() || !rz.is_finite() {
                    return None;
                }
                *dst = (rx, rz);
            }
            Some(out)
        }
        ObstacleShape::Cylinder => {
            let r0 = obs.half_extents.x as f64 + r;
            let world_scale = dmath::max_f64(1.0, dmath::max_f64(cx.abs() + r0, cz.abs() + r0));
            let extra = dmath::max_f64(ew, (2.0 * f32::EPSILON as f64) * world_scale);
            let rad = r0 + extra;
            if !rad.is_finite() {
                return None;
            }
            let sdx = seg_dir.x as f64;
            let sdz = seg_dir.z as f64;
            let spx = seg_perp.x as f64;
            let spz = seg_perp.z as f64;
            let signs = [(1.0_f64, -1.0_f64), (1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0)];
            let mut out = [(0.0_f32, 0.0_f32); 4];
            for (dst, (ss, sf)) in out.iter_mut().zip(signs) {
                let rx = (cx + (ss * spx + sf * sdx) * rad) as f32;
                let rz = (cz + (ss * spz + sf * sdz) * rad) as f32;
                if !rx.is_finite() || !rz.is_finite() {
                    return None;
                }
                *dst = (rx, rz);
            }
            Some(out)
        }
    }
}

/// Intersects two outward-normal tangent lines `{ x : (x - c) · a = r_tan }` and
/// `{ x : (x - c) · b = r_tan }` in `f64` for unit normals with `1 + a · b >= 0.5`
/// (`a · b >= -0.5`, angle `<= 120°`), nudging the intersection outward along the unit bisector by
/// `3 * f32::EPSILON * coord_scale` (giving `>= 1.5 * f32::EPSILON * coord_scale` outward
/// projection along both normals at `denom = 0.5` and `>= 2.12 * f32::EPSILON * coord_scale`
/// for `a · b >= 0`, strictly dominating worst-case `0.7071 * f32::EPSILON * coord_scale` `f32`
/// cast rounding) so `f32` rounding can never dip inside the blocking disk even at exact grazing
/// rim contact `||start - c|| == R` or near `MAX_NAV_COORD`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn tangent_intersection_xz(
    cx: f64,
    cz: f64,
    r_tan: f64,
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
) -> Option<(f32, f32)> {
    let denom = 1.0 + (ax * bx + az * bz);
    if !denom.is_finite() || denom < 0.5 {
        return None;
    }
    let mx = ax + bx;
    let mz = az + bz;
    let mlen = (mx * mx + mz * mz).sqrt();
    if !mlen.is_finite() || mlen <= 1e-12 {
        return None;
    }
    let base_scale = r_tan / denom;
    let raw_x = cx + mx * base_scale;
    let raw_z = cz + mz * base_scale;
    if !raw_x.is_finite() || !raw_z.is_finite() {
        return None;
    }
    let coord_scale = dmath::max_f64(1.0, dmath::max_f64(raw_x.abs(), raw_z.abs()));
    let pad = (3.0 * f32::EPSILON as f64) * coord_scale;
    let scale = base_scale + pad / mlen;
    let rx = (cx + mx * scale) as f32;
    let rz = (cz + mz * scale) as f32;
    if rx.is_finite() && rz.is_finite() {
        Some((rx, rz))
    } else {
        None
    }
}

/// Returns `true` if `pt` lies inside the closed XZ bounding box of `[a, b]`.
#[inline]
fn on_segment_bbox_xz(pt: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let min_x = dmath::min_f64(a[0], b[0]);
    let max_x = dmath::max_f64(a[0], b[0]);
    let min_z = dmath::min_f64(a[1], b[1]);
    let max_z = dmath::max_f64(a[1], b[1]);
    pt[0] >= min_x && pt[0] <= max_x && pt[1] >= min_z && pt[1] <= max_z
}

/// Center-to-center XZ segment and overlapping 3D vertical band for a `< 1e-3 m` pinched pair
/// of blocking cylinders inside a polygon.
#[derive(Clone, Copy)]
struct PinchSeg {
    a: [f64; 2],
    b: [f64; 2],
    y_lo: f64,
    y_hi: f64,
}

/// Exact closed XZ segment-segment intersection via `orient2d_sign` (adaptive `f64` + Shewchuk
/// expansion fallback), shared by Dijkstra `< 1e-3 m` pinched two-cylinder rejection and
/// `steering::try_connected_surface_point`'s passable portal-edge crossing checks.
///
/// Closed-endpoint touches (`o1 == 0` / `o2 == 0` inside `[a, b]`) return `true` so two-hop
/// detours cannot step across a pinched segment `[c_a, c_b]` and portal-edge traversal cleanly
/// handles straight micro-steps touching a shared polygon vertex.
#[inline]
pub(crate) fn segments_intersect_xz_exact(
    p: [f64; 2],
    q: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
) -> bool {
    if dmath::max_f64(p[0], q[0]) < dmath::min_f64(a[0], b[0])
        || dmath::max_f64(a[0], b[0]) < dmath::min_f64(p[0], q[0])
        || dmath::max_f64(p[1], q[1]) < dmath::min_f64(a[1], b[1])
        || dmath::max_f64(a[1], b[1]) < dmath::min_f64(p[1], q[1])
    {
        return false;
    }
    let o1 = orient2d_sign(a, b, p);
    let o2 = orient2d_sign(a, b, q);
    let o3 = orient2d_sign(p, q, a);
    let o4 = orient2d_sign(p, q, b);
    if ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0)) {
        return true;
    }
    (o1 == 0 && on_segment_bbox_xz(p, a, b))
        || (o2 == 0 && on_segment_bbox_xz(q, a, b))
        || (o3 == 0 && on_segment_bbox_xz(a, p, q))
        || (o4 == 0 && on_segment_bbox_xz(b, p, q))
}

/// Tests whether planar 3D surface segment `[u, v]` intersects `pinch`'s 3D vertical slab
/// `[y_lo, y_hi]` across `[a, b]` in XZ.
///
/// Endpoints are canonically ordered (`u.y <= v.y`) so results are bit-identical under
/// `(u, v) <-> (v, u)`. Horizontal segments inside `[y_lo, y_hi]` test `[u, v]` directly with zero
/// divisions; sloped segments clip `[u, v]` linearly to `[y_lo, y_hi]` before testing
/// `segments_intersect_xz_exact`, avoiding false-positive pinch rejection on open under-cylinder
/// or over-cylinder ramp lanes.
#[inline]
fn segment_crosses_pinch_3d(u: Vec3, v: Vec3, pinch: &PinchSeg) -> bool {
    let (u, v) = if (
        f32_total_order_key(u.y),
        f32_total_order_key(u.x),
        f32_total_order_key(u.z),
    ) <= (
        f32_total_order_key(v.y),
        f32_total_order_key(v.x),
        f32_total_order_key(v.z),
    ) {
        (u, v)
    } else {
        (v, u)
    };
    let y0 = u.y as f64;
    let y1 = v.y as f64;
    if y1 < pinch.y_lo || y0 > pinch.y_hi {
        return false;
    }
    let p = [u.x as f64, u.z as f64];
    let q = [v.x as f64, v.z as f64];
    if dmath::max_f64(p[0], q[0]) < dmath::min_f64(pinch.a[0], pinch.b[0])
        || dmath::max_f64(pinch.a[0], pinch.b[0]) < dmath::min_f64(p[0], q[0])
        || dmath::max_f64(p[1], q[1]) < dmath::min_f64(pinch.a[1], pinch.b[1])
        || dmath::max_f64(pinch.a[1], pinch.b[1]) < dmath::min_f64(p[1], q[1])
    {
        return false;
    }
    if y0 >= pinch.y_lo && y1 <= pinch.y_hi {
        return segments_intersect_xz_exact(p, q, pinch.a, pinch.b);
    }
    let dy = y1 - y0;
    let dy_tol = 1e-12 * dmath::max_f64(1.0, y0.abs() + y1.abs());
    if dy <= dy_tol {
        return segments_intersect_xz_exact(p, q, pinch.a, pinch.b);
    }
    let t_lo = dmath::max_f64(0.0, (pinch.y_lo - y0) / dy - 4.0 * f64::EPSILON);
    let t_hi = dmath::min_f64(1.0, (pinch.y_hi - y0) / dy + 4.0 * f64::EPSILON);
    if t_lo > t_hi {
        return false;
    }
    let ps = if t_lo == 0.0 {
        p
    } else {
        [p[0] + t_lo * (q[0] - p[0]), p[1] + t_lo * (q[1] - p[1])]
    };
    let qs = if t_hi == 1.0 {
        q
    } else {
        [p[0] + t_hi * (q[0] - p[0]), p[1] + t_hi * (q[1] - p[1])]
    };
    segments_intersect_xz_exact(ps, qs, pinch.a, pinch.b)
}

#[inline]
fn segment_crosses_any_pinch_3d(u: Vec3, v: Vec3, pinched_segments: &[PinchSeg]) -> bool {
    pinched_segments
        .iter()
        .any(|pinch| segment_crosses_pinch_3d(u, v, pinch))
}

/// Collects center-to-center pinch segments [`PinchSeg`] via X-axis sweep-and-prune for every pair
/// of blocking cylinders in `local_obs` whose inflated clear gap lies in `[gap_lo, 1e-3)` meters
/// (with `gap_lo = -max(1e-12, 16 * f64::EPSILON * (dist + ra + rb))` so `f64` rounding near
/// `MAX_NAV_COORD` cannot miss a sub-millimeter open gap), whose overlapping vertical band touches
/// `poly_idx`'s Y span, and whose gap midpoint lies within `poly_idx`'s padded XZ AABB.
///
/// Any obstacle-clear planar surface sub-segment inside `poly_idx` that crosses `[c_a, c_b]` while
/// inside `[y_lo, y_hi]` must thread the `< 1e-3 m` gap between the two open disks `B(c_a, ra)` and
/// `B(c_b, rb)` (every other point of `[c_a, c_b]` inside `[y_lo, y_hi]` lies strictly inside one
/// of the 3D cylinders). Caching this list per polygon in `find_path_with_obstacles` enforces
/// `#265`'s `1e-3 m` two-cylinder pinch floor across all local cylinders and every Dijkstra pass
/// without truncating dense scenes or false-blocking open sides or sloped under-/over-cylinder lanes.
fn collect_pinched_cylinder_segments(
    mesh: &NavMesh,
    poly_idx: u32,
    obstacles: &[ObstacleFootprint],
    local_obs: &[usize],
    agent_radius: f32,
) -> Vec<PinchSeg> {
    let poly = &mesh.polys()[poly_idx as usize];
    let poly_min_x = poly.aabb_min.x as f64;
    let poly_max_x = poly.aabb_max.x as f64;
    let poly_min_y = poly.aabb_min.y as f64;
    let poly_max_y = poly.aabb_max.y as f64;
    let poly_min_z = poly.aabb_min.z as f64;
    let poly_max_z = poly.aabb_max.z as f64;
    let r = dmath::max_f64(agent_radius as f64, 0.0);

    struct CylEntry {
        min_x: f64,
        max_x: f64,
        cx: f64,
        cz: f64,
        ra: f64,
        y_lo: f64,
        y_hi: f64,
    }
    let mut cyls: Vec<CylEntry> = Vec::new();
    for &oi in local_obs {
        let o = &obstacles[oi];
        if o.kind != ObstacleShape::Cylinder
            || !o.blocks_path
            || o.half_extents.x < 0.0
            || !o.is_finite_footprint()
        {
            continue;
        }
        let Some((y_lo, y_hi)) = o.vertical_band_f64(0.5) else {
            continue;
        };
        if y_hi < poly_min_y || y_lo > poly_max_y {
            continue;
        }
        let cx = o.center.x as f64;
        let cz = o.center.z as f64;
        let ra = o.half_extents.x as f64 + r;
        if !cx.is_finite() || !cz.is_finite() || !ra.is_finite() || ra <= 0.0 {
            continue;
        }
        cyls.push(CylEntry {
            min_x: cx - ra,
            max_x: cx + ra,
            cx,
            cz,
            ra,
            y_lo,
            y_hi,
        });
    }
    if cyls.len() < 2 {
        return Vec::new();
    }

    cyls.sort_unstable_by(|a, b| {
        a.min_x
            .total_cmp(&b.min_x)
            .then_with(|| a.cx.total_cmp(&b.cx))
            .then_with(|| a.cz.total_cmp(&b.cz))
            .then_with(|| a.ra.total_cmp(&b.ra))
            .then_with(|| a.y_lo.total_cmp(&b.y_lo))
            .then_with(|| a.y_hi.total_cmp(&b.y_hi))
    });

    let mut out = Vec::new();
    for i in 0..cyls.len() {
        let ca = &cyls[i];
        let x_limit = ca.max_x + 1e-3 + 16.0 * f64::EPSILON * (1.0 + ca.cx.abs() + ca.ra);
        for cb in &cyls[(i + 1)..] {
            if cb.min_x > x_limit {
                break;
            }
            let pair_y_lo = dmath::max_f64(ca.y_lo, cb.y_lo);
            let pair_y_hi = dmath::min_f64(ca.y_hi, cb.y_hi);
            if pair_y_lo > pair_y_hi || pair_y_hi < poly_min_y || pair_y_lo > poly_max_y {
                continue;
            }
            let dx = cb.cx - ca.cx;
            let dz = cb.cz - ca.cz;
            let dist_sq = dx * dx + dz * dz;
            if !dist_sq.is_finite() || dist_sq == 0.0 {
                continue;
            }
            let dist = dist_sq.sqrt();
            if !dist.is_finite() || dist == 0.0 {
                continue;
            }
            let gap = dist - (ca.ra + cb.ra);
            let gap_lo = -dmath::max_f64(1e-12, 16.0 * f64::EPSILON * (dist + ca.ra + cb.ra));
            if !(gap >= gap_lo && gap < 1e-3) {
                continue;
            }
            let mid_x = ca.cx + (dx / dist) * (ca.ra + 0.5 * dmath::max_f64(gap, 0.0));
            let mid_z = ca.cz + (dz / dist) * (ca.ra + 0.5 * dmath::max_f64(gap, 0.0));
            let mid_scale =
                dmath::max_f64(mid_x.abs() + mid_z.abs(), ca.cx.abs() + ca.cz.abs() + ca.ra);
            let mid_pad = 1e-3 + 16.0 * f64::EPSILON * (1.0 + mid_scale);
            if !mid_x.is_finite()
                || !mid_z.is_finite()
                || mid_x < poly_min_x - mid_pad
                || mid_x > poly_max_x + mid_pad
                || mid_z < poly_min_z - mid_pad
                || mid_z > poly_max_z + mid_pad
            {
                continue;
            }
            out.push(PinchSeg {
                a: [ca.cx, ca.cz],
                b: [cb.cx, cb.cz],
                y_lo: pair_y_lo,
                y_hi: pair_y_hi,
            });
        }
    }
    out
}

/// Short-side (`θ_side <= 180°`, at most 2 corners per side) and deferred far-wrap
/// (`θ_side > 180°`, up to 4 corners) exact `f64` tangent detour corners for a direct-blocking
/// cylinder.
struct CylinderTangentCorners {
    /// `true` when `obs` is a valid cylinder with both endpoints on/outside `B(c, r0)`.
    eligible: bool,
    short: [(f32, f32); 4],
    short_len: usize,
    long: [(f32, f32); 4],
    long_len: usize,
}

impl CylinderTangentCorners {
    #[inline]
    fn ineligible() -> Self {
        Self {
            eligible: false,
            short: [(0.0, 0.0); 4],
            short_len: 0,
            long: [(0.0, 0.0); 4],
            long_len: 0,
        }
    }

    #[inline]
    fn short_slice(&self) -> &[(f32, f32)] {
        &self.short[..self.short_len]
    }

    #[inline]
    fn long_slice(&self) -> &[(f32, f32)] {
        &self.long[..self.long_len]
    }
}

/// Generates exact `f64` tangent-arc detour corners around a direct-blocking
/// [`ObstacleShape::Cylinder`] for `(start, end)` with up to `extra_world` meters of radial
/// clearance outside the `agent_radius`-inflated disk `B(c, R)` (clamped to `[R, min(d_s, d_e)]`
/// when an endpoint already lies inside `R + extra_world`), split into short-side (`θ_side <= 180°`)
/// and deferred far-wrap (`θ_side > 180°`) chains so far-side wraps never starve closer blockers or
/// polygon vertices out of `MAX_DETOUR_CANDIDATES`.
///
/// Precondition: intended for direct-blocking chords whose straight XZ segment `(start, end)`
/// passes inside `B(c, r_tan)` (so `Δφ >= 0`); non-blocking far chords with `s_se < -1e-9` on the
/// short side safely emit 0 corners for that side without panicking.
///
/// Unlike a fixed 4-corner circumscribed square (whose `45°` visibility cone creates rim blind
/// spots that force periodic replanning backward around the cylinder shoulder, #293), anchoring
/// each side's polygonal chain to `start`'s and `end`'s true tangent rays guarantees a strictly
/// forward, obstacle-clear tangent waypoint for every endpoint down to exact rim contact
/// (`||start - c|| == R`) with zero trigonometric calls.
fn cylinder_tangent_detour_corners_xz(
    obs: &ObstacleFootprint,
    start: Vec3,
    end: Vec3,
    agent_radius: f32,
    extra_world: f32,
) -> CylinderTangentCorners {
    if obs.kind != ObstacleShape::Cylinder
        || !start.x.is_finite()
        || !start.z.is_finite()
        || !end.x.is_finite()
        || !end.z.is_finite()
        || !obs.center.x.is_finite()
        || !obs.center.z.is_finite()
        || !agent_radius.is_finite()
        || !extra_world.is_finite()
    {
        return CylinderTangentCorners::ineligible();
    }
    let hr = obs.half_extents.x as f64;
    if !hr.is_finite() || hr < 0.0 {
        return CylinderTangentCorners::ineligible();
    }
    let cx = obs.center.x as f64;
    let cz = obs.center.z as f64;
    let r = dmath::max_f64(agent_radius as f64, 0.0);
    let r0 = hr + r;
    if !r0.is_finite() || r0 <= 1e-12 {
        return CylinderTangentCorners::ineligible();
    }
    let px = start.x as f64 - cx;
    let pz = start.z as f64 - cz;
    let qx = end.x as f64 - cx;
    let qz = end.z as f64 - cz;
    let ds = (px * px + pz * pz).sqrt();
    let de = (qx * qx + qz * qz).sqrt();
    // Skip if either endpoint projects strictly inside the 2D XZ disk (e.g. passing vertically
    // over/under a cylinder on a multi-level ramp/bridge); allow `16 * f64::EPSILON` slack so
    // exact rim points `px^2 + pz^2 == r0^2` whose `f64::sqrt` rounded down by 1 ULP stay eligible.
    let rim_tol = 16.0 * f64::EPSILON * dmath::max_f64(1.0, r0);
    if !ds.is_finite()
        || !de.is_finite()
        || ds + rim_tol < r0
        || de + rim_tol < r0
        || ds <= 1e-12
        || de <= 1e-12
    {
        return CylinderTangentCorners::ineligible();
    }

    let ew = dmath::max_f64(extra_world as f64, 0.0);
    let world_scale = dmath::max_f64(1.0, dmath::max_f64(cx.abs() + r0 + ew, cz.abs() + r0 + ew));
    let r_eff = r0 + dmath::max_f64(ew, (2.0 * f32::EPSILON as f64) * world_scale);
    let r_tan = dmath::max_f64(r0, dmath::min_f64(r_eff, dmath::min_f64(ds, de)));
    if !r_tan.is_finite() || r_tan <= 0.0 {
        return CylinderTangentCorners::ineligible();
    }

    let upx = px / ds;
    let upz = pz / ds;
    let uqx = qx / de;
    let uqz = qz / de;
    let dot_pq = upx * uqx + upz * uqz;
    let cos_a = dmath::clamp_f64(r_tan / ds, 0.0, 1.0);
    let sin_a = dmath::max_f64(0.0, 1.0 - cos_a * cos_a).sqrt();
    let cos_b = dmath::clamp_f64(r_tan / de, 0.0, 1.0);
    let sin_b = dmath::max_f64(0.0, 1.0 - cos_b * cos_b).sqrt();

    let mut res = CylinderTangentCorners {
        eligible: true,
        short: [(0.0, 0.0); 4],
        short_len: 0,
        long: [(0.0, 0.0); 4],
        long_len: 0,
    };

    // Emit `+Z`/left side (`side = -1.0`) first, then `-Z`/right side (`side = +1.0`),
    // matching `obstacle_detour_corners_xz`'s deterministic symmetry tie-break handedness.
    for side in [-1.0_f64, 1.0_f64] {
        let tpx = -side * upz;
        let tpz = side * upx;
        let nsx = cos_a * upx + sin_a * tpx;
        let nsz = cos_a * upz + sin_a * tpz;
        let dirx = -side * nsz;
        let dirz = side * nsx;

        let tqx = side * uqz;
        let tqz = -side * uqx;
        let nex = cos_b * uqx + sin_b * tqx;
        let nez = cos_b * uqz + sin_b * tqz;

        let c_se = nsx * nex + nsz * nez;
        let s_se = dirx * nex + dirz * nez;
        // Signed sine of the central sweep `θ_side` from `u_p` to `u_q` along `side`.
        // Treat both sides of opposite-side collinear endpoints (`dot_pq < 0`, `|cross_pq| <= 1e-12`)
        // symmetrically as `short` so unequal-distance diagonal collinear endpoints never flip one
        // `180°` side into `long` on `±1e-16` rounding, while keeping near-`360°` same-side wraps
        // (`dot_pq >= 0`, `cross_pq < 0`) strictly in `long`.
        let cross_pq = tpx * uqx + tpz * uqz;
        let is_short_side = cross_pq >= 0.0 || (dot_pq < 0.0 && cross_pq >= -1e-12);

        let mut arcs = [(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); 4];
        let n_arcs = if is_short_side {
            if c_se >= 0.0 {
                // `Δφ <= 90°` (including near-zero grazing): single exact tangent intersection.
                arcs[0] = (nsx, nsz, nex, nez);
                1
            } else if s_se >= -1e-9 {
                // `is_short_side` guarantees `θ_side <= π + 1e-12`, hence `Δφ <= π + 1e-12` on
                // direct-blocking chords: bisect into two `<= 90°` sub-arcs via unit midpoint
                // normal (`-1e-9` provides 1000× margin over `±1e-12` rounding while returning 0
                // without panicking if called directly on a non-blocking chord).
                let mx = nsx + nex;
                let mz = nsz + nez;
                let mlen = (mx * mx + mz * mz).sqrt();
                let (midx, midz) = if mlen > 1e-6 {
                    (mx / mlen, mz / mlen)
                } else {
                    (dirx, dirz)
                };
                arcs[0] = (nsx, nsz, midx, midz);
                arcs[1] = (midx, midz, nex, nez);
                2
            } else {
                0
            }
        } else if s_se >= 0.0 && c_se >= 0.0 {
            // `0° <= Δφ <= 90°` on the `θ_side > 180°` branch: single exact tangent intersection.
            arcs[0] = (nsx, nsz, nex, nez);
            1
        } else if s_se >= -1e-12 && c_se < 0.0 {
            // `90° < Δφ <= 180°`: bisect into two `<= 90°` sub-arcs via unit midpoint normal
            // (restricting the `-1e-12` slack to `c_se < 0`, never near `360°`).
            let mx = nsx + nex;
            let mz = nsz + nez;
            let mlen = (mx * mx + mz * mz).sqrt();
            let (midx, midz) = if mlen > 1e-6 {
                (mx / mlen, mz / mlen)
            } else {
                (dirx, dirz)
            };
            arcs[0] = (nsx, nsz, midx, midz);
            arcs[1] = (midx, midz, nex, nez);
            2
        } else if c_se <= 0.0 {
            // `180° < Δφ <= 270°` (long wrap around opposite side if short side is wall-blocked):
            // split into 3 `<= 90°` sub-arcs `n_s -> dir_s -> -n_s -> n_e`.
            arcs[0] = (nsx, nsz, dirx, dirz);
            arcs[1] = (dirx, dirz, -nsx, -nsz);
            arcs[2] = (-nsx, -nsz, nex, nez);
            3
        } else {
            // `270° < Δφ < 360°`: split into 4 `<= 90°` sub-arcs
            // `n_s -> dir_s -> -n_s -> -dir_s -> n_e`.
            arcs[0] = (nsx, nsz, dirx, dirz);
            arcs[1] = (dirx, dirz, -nsx, -nsz);
            arcs[2] = (-nsx, -nsz, -dirx, -dirz);
            arcs[3] = (-dirx, -dirz, nex, nez);
            4
        };

        let (dst, dst_len) = if is_short_side {
            (&mut res.short, &mut res.short_len)
        } else {
            (&mut res.long, &mut res.long_len)
        };
        for &(ax, az, bx, bz) in &arcs[..n_arcs] {
            if let Some(p) = tangent_intersection_xz(cx, cz, r_tan, ax, az, bx, bz)
                && *dst_len < dst.len()
            {
                dst[*dst_len] = p;
                *dst_len += 1;
            }
        }
    }

    res
}

/// Maximum perpendicular distance (meters) from a reference plane for a polygon to be treated
/// as coplanar with that plane (tight enough to catch shallow multi-poly curves, long shallow
/// hinges, and warped/saddle quads, while tolerating `f32` vertex quantization on flat ramps).
const COPLANAR_PLANE_DIST_EPS: f64 = 1e-5;
/// Maximum squared unit-normal deviation (`||Δn||^2 <= 1e-10`, i.e. `||Δn|| <= 1e-5 rad`) for
/// coplanar polygons.
const COPLANAR_NORMAL_DIFF_SQ_EPS: f64 = 1e-10;

/// Computes the unit Newell normal of `poly` in `f64`, shifted relative to `poly.verts[0]` to
/// avoid `O(|v|^2)` cancellation at `MAX_NAV_COORD`.
fn poly_newell_normal_f64(verts: &[Vec3], poly: &NavPoly) -> Option<[f64; 3]> {
    let n = poly.verts.len();
    let v0 = verts[poly.verts[0] as usize];
    let v0x = v0.x as f64;
    let v0y = v0.y as f64;
    let v0z = v0.z as f64;
    let mut nx = 0.0_f64;
    let mut ny = 0.0_f64;
    let mut nz = 0.0_f64;
    for i in 0..n {
        let a = verts[poly.verts[i] as usize];
        let b = verts[poly.verts[(i + 1) % n] as usize];
        let ax = a.x as f64 - v0x;
        let ay = a.y as f64 - v0y;
        let az = a.z as f64 - v0z;
        let bx = b.x as f64 - v0x;
        let by = b.y as f64 - v0y;
        let bz = b.z as f64 - v0z;
        nx += (ay - by) * (az + bz);
        ny += (az - bz) * (ax + bx);
        nz += (ax - bx) * (ay + by);
    }
    let len_sq = nx * nx + ny * ny + nz * nz;
    if !(len_sq > 1e-24 && len_sq.is_finite()) {
        return None;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    Some([nx * inv_len, ny * inv_len, nz * inv_len])
}

/// Core coplanarity test assuming `poly_n = poly_newell_normal_f64(verts, poly)` was already
/// computed and the caller verified `ref_normal[1] > 0.0 && ref_normal[1].is_finite()`.
#[inline]
fn poly_coplanar_with_plane_given_normal(
    verts: &[Vec3],
    poly: &NavPoly,
    poly_n: [f64; 3],
    ref_pt: [f64; 3],
    ref_normal: [f64; 3],
) -> bool {
    debug_assert!(ref_normal[1] > 0.0 && ref_normal[1].is_finite());
    let dnx = poly_n[0] - ref_normal[0];
    let dny = poly_n[1] - ref_normal[1];
    let dnz = poly_n[2] - ref_normal[2];
    if dnx * dnx + dny * dny + dnz * dnz > COPLANAR_NORMAL_DIFF_SQ_EPS {
        return false;
    }
    let max_perp_cap = COPLANAR_PLANE_DIST_EPS * ref_normal[1];
    let nx_abs = ref_normal[0].abs();
    let ny_abs = ref_normal[1].abs();
    let nz_abs = ref_normal[2].abs();
    let ref_mag = ref_pt[0].abs() * nx_abs + ref_pt[1].abs() * ny_abs + ref_pt[2].abs() * nz_abs;
    for &vi in &poly.verts {
        let v = verts[vi as usize];
        let vx = v.x as f64;
        let vy = v.y as f64;
        let vz = v.z as f64;
        let dist = (vx - ref_pt[0]) * ref_normal[0]
            + (vy - ref_pt[1]) * ref_normal[1]
            + (vz - ref_pt[2]) * ref_normal[2];
        // Bound vertex plane error by `f32` vertex quantization (capped by `max_perp_cap`) so
        // near-origin micro-warps (e.g. `19 µm` at `y = 0`) are never classified as planar.
        let v_mag = vx.abs() * nx_abs + vy.abs() * ny_abs + vz.abs() * nz_abs;
        let quant_tol = (4.0 * f32::EPSILON as f64) * (v_mag + ref_mag);
        let max_perp_dist = dmath::min_f64(max_perp_cap, quant_tol);
        if dist.abs() > max_perp_dist {
            return false;
        }
    }
    true
}

/// Returns `true` iff `poly`'s unit `f64` Newell normal agrees with `ref_normal` AND every vertex
/// of `poly` lies within vertical deviation `COPLANAR_PLANE_DIST_EPS` (`|dist| <= eps * ref_normal.y`)
/// of the global plane `(ref_pt, ref_normal)`.
fn poly_coplanar_with_plane(
    verts: &[Vec3],
    poly: &NavPoly,
    ref_pt: [f64; 3],
    ref_normal: [f64; 3],
) -> bool {
    if !(ref_normal[1] > 0.0 && ref_normal[1].is_finite()) {
        return false;
    }
    let Some(n) = poly_newell_normal_f64(verts, poly) else {
        return false;
    };
    poly_coplanar_with_plane_given_normal(verts, poly, n, ref_pt, ref_normal)
}

/// Returns `true` iff `poly` is planar within vertical deviation `COPLANAR_PLANE_DIST_EPS`
/// using a precomputed `poly_newell_normal_f64(verts, poly)` result.
#[inline]
fn poly_is_planar_given_normal(verts: &[Vec3], poly: &NavPoly, normal: Option<[f64; 3]>) -> bool {
    if poly.verts.len() <= 3 || poly.aabb_min.y == poly.aabb_max.y {
        return true;
    }
    let Some(ref_normal) = normal else {
        return false;
    };
    if !(ref_normal[1] > 0.0 && ref_normal[1].is_finite()) {
        return false;
    }
    let v0 = verts[poly.verts[0] as usize];
    poly_coplanar_with_plane_given_normal(
        verts,
        poly,
        ref_normal,
        [v0.x as f64, v0.y as f64, v0.z as f64],
        ref_normal,
    )
}

/// Returns `true` iff `poly` is planar within vertical deviation `COPLANAR_PLANE_DIST_EPS`
/// (triangles and horizontal polygons are always planar).
#[inline]
fn poly_is_planar(verts: &[Vec3], poly: &NavPoly) -> bool {
    if poly.verts.len() <= 3 || poly.aabb_min.y == poly.aabb_max.y {
        return true;
    }
    poly_is_planar_given_normal(verts, poly, poly_newell_normal_f64(verts, poly))
}

/// Returns `poly.center` bit-identically for planar polygons, or projects `(center.x, center.z)`
/// onto `NavMesh::poly_surface_y` for non-planar polygons so `Partial` frontier endpoints never
/// float above/below the walkable fan surface.
#[inline]
fn poly_surface_center(mesh: &NavMesh, poly_idx: u32) -> Vec3 {
    let poly = &mesh.polys()[poly_idx as usize];
    let c = poly.center;
    if poly_is_planar(mesh.vertices(), poly) {
        c
    } else {
        Vec3::new(
            c.x,
            dmath::clamp(
                mesh.poly_surface_y(poly_idx, c.x, c.z),
                poly.aabb_min.y,
                poly.aabb_max.y,
            ),
            c.z,
        )
    }
}

/// Evaluates the exact piecewise-linear breakpoints of segment `[a, b]` on `poly_idx`'s
/// fan-triangulated walkable surface (`NavMesh::poly_surface_y`).
///
/// For planar polygons (`poly_planar == true`), returns `2` (`[a, b]`).
/// For non-planar polygons (`verts.len() >= 4`), splits `[a, b]` at every crossed internal fan
/// diagonal `(v0, v_k)` (`k = 2..n-1`) so every consecutive sub-segment lies on a single flat
/// fan triangle.
fn poly_surface_segment_points(
    mesh: &NavMesh,
    poly_idx: u32,
    poly_planar: bool,
    a: Vec3,
    b: Vec3,
    out: &mut [Vec3; MAX_POLY_VERTS],
) -> usize {
    if poly_planar {
        out[0] = a;
        if b != a {
            out[1] = b;
            return 2;
        }
        return 1;
    }
    let poly = &mesh.polys()[poly_idx as usize];
    let verts = mesh.vertices();
    let n = poly.verts.len();
    let v0 = verts[poly.verts[0] as usize];
    let pv0 = [v0.x as f64, v0.z as f64];
    let v0y = v0.y as f64;
    let pa = [a.x as f64, a.z as f64];
    let pb = [b.x as f64, b.z as f64];
    let dx = pb[0] - pa[0];
    let dz = pb[1] - pa[1];

    // `(order_ratio = d_a / d_b, t = d_a / (d_a + d_b), y_diag)` for every strictly straddled
    // internal fan diagonal `(v0, v_k)` (`k = 2..n-1`). Sorting by `d_a / d_b` preserves exact
    // monotonic order along `[a, b]` even when `t` saturates at `1.0`.
    let mut hits: [(f64, f64, f64); MAX_POLY_VERTS] = [(0.0, 0.0, 0.0); MAX_POLY_VERTS];
    let mut hit_count = 0usize;

    if dx != 0.0 || dz != 0.0 {
        for k in 2..(n - 1) {
            let vk = verts[poly.verts[k] as usize];
            let pvk = [vk.x as f64, vk.z as f64];
            let s_a = orient2d_sign(pv0, pvk, pa);
            let s_b = orient2d_sign(pv0, pvk, pb);
            if s_a == 0 || s_b == 0 || s_a == s_b {
                continue;
            }
            let s_0 = orient2d_sign(pa, pb, pv0);
            let s_k = orient2d_sign(pa, pb, pvk);
            if (s_0 > 0 && s_k > 0) || (s_0 < 0 && s_k < 0) {
                continue;
            }
            let d_a = tri_area_xz_exact_f64(pv0, pvk, pa).abs();
            let d_b = tri_area_xz_exact_f64(pv0, pvk, pb).abs();
            let sum_ab = d_a + d_b;
            if !(sum_ab > 0.0 && sum_ab.is_finite()) {
                continue;
            }
            let t = dmath::clamp_f64(d_a / sum_ab, 0.0, 1.0);
            let order_ratio = if d_b > 0.0 { d_a / d_b } else { f64::INFINITY };
            let d_0 = tri_area_xz_exact_f64(pa, pb, pv0).abs();
            let d_k = tri_area_xz_exact_f64(pa, pb, pvk).abs();
            let sum_0k = d_0 + d_k;
            let u = if sum_0k > 0.0 && sum_0k.is_finite() {
                dmath::clamp_f64(d_0 / sum_0k, 0.0, 1.0)
            } else {
                0.0
            };
            let y_diag = v0y + (vk.y as f64 - v0y) * u;
            if hit_count < MAX_POLY_VERTS - 2 {
                hits[hit_count] = (order_ratio, t, y_diag);
                hit_count += 1;
            }
        }
    }
    hits[..hit_count].sort_unstable_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.total_cmp(&y.1))
            .then_with(|| x.2.total_cmp(&y.2))
    });

    out[0] = a;
    let mut out_len = 1usize;
    for &(_, t, y_diag) in &hits[..hit_count] {
        let x = (pa[0] + dx * t) as f32;
        let y = dmath::clamp(y_diag as f32, poly.aabb_min.y, poly.aabb_max.y);
        let z = (pa[1] + dz * t) as f32;
        // Skip only when the quantized 3D `(x, y, z)` point coincides with the previous emitted
        // point or `b`, preserving steep vertical diagonal drops even when `t` rounds to `0.0`/`1.0`.
        let prev = out[out_len - 1];
        if (x == prev.x && y == prev.y && z == prev.z) || (x == b.x && y == b.y && z == b.z) {
            continue;
        }
        out[out_len] = Vec3::new(x, y, z);
        out_len += 1;
    }
    if b != out[out_len - 1] {
        out[out_len] = b;
        out_len += 1;
    }
    out_len
}

/// Returns `Some(surface_3d_len)` iff segment `[a, b]` along `poly_idx`'s exact walkable surface
/// clears every obstacle in `obs_indices` and crosses no `< 1e-3 m` 3D pinch in `pinched_segments`,
/// or `None` if any planar sub-segment is blocked.
#[allow(clippy::too_many_arguments)]
fn poly_surface_segment_clear_len_with_pinches(
    mesh: &NavMesh,
    poly_idx: u32,
    poly_planar: bool,
    obstacles: &[ObstacleFootprint],
    obs_indices: &[usize],
    a: Vec3,
    b: Vec3,
    agent_radius: f32,
    pinched_segments: &[PinchSeg],
) -> Option<f32> {
    if poly_planar {
        if !pinched_segments.is_empty() && segment_crosses_any_pinch_3d(a, b, pinched_segments) {
            return None;
        }
        return (!segment_blocked_by_obs_indices(obstacles, obs_indices, a, b, agent_radius))
            .then(|| vec3_len(b - a));
    }
    let mut pts = [Vec3::ZERO; MAX_POLY_VERTS];
    let m = poly_surface_segment_points(mesh, poly_idx, false, a, b, &mut pts);
    let mut total = 0.0_f32;
    for seg in pts[..m].windows(2) {
        if !pinched_segments.is_empty()
            && segment_crosses_any_pinch_3d(seg[0], seg[1], pinched_segments)
        {
            return None;
        }
        if segment_blocked_by_obs_indices(obstacles, obs_indices, seg[0], seg[1], agent_radius) {
            return None;
        }
        total += vec3_len(seg[1] - seg[0]);
    }
    Some(total)
}

/// Runs deterministic `O(V^2)` Dijkstra over `[start, candidates..., end]` (`V <= MAX_LEG_NODES`)
/// inside a single convex polygon, verifying each edge along `poly_idx`'s walkable surface against
/// `local_obs`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn solve_leg_dijkstra(
    mesh: &NavMesh,
    poly_idx: u32,
    poly_planar: bool,
    start: Vec3,
    end: Vec3,
    candidates: &[Vec3],
    local_obs: &[usize],
    obstacles: &[ObstacleFootprint],
    agent_radius: f32,
) -> Option<(Vec<Vec3>, f32)> {
    solve_leg_dijkstra_with_pinches(
        mesh,
        poly_idx,
        poly_planar,
        start,
        end,
        candidates,
        local_obs,
        obstacles,
        agent_radius,
        &[],
    )
}

/// Runs deterministic `O(V^2)` Dijkstra over `[start, candidates..., end]` (`V <= MAX_LEG_NODES`)
/// inside a single convex polygon, verifying each edge along `poly_idx`'s walkable surface against
/// `local_obs` and rejecting any planar surface sub-segment that crosses a `< 1e-3 m` 3D pinched
/// two-cylinder slab in `pinched_segments`.
#[allow(clippy::too_many_arguments)]
fn solve_leg_dijkstra_with_pinches(
    mesh: &NavMesh,
    poly_idx: u32,
    poly_planar: bool,
    start: Vec3,
    end: Vec3,
    candidates: &[Vec3],
    local_obs: &[usize],
    obstacles: &[ObstacleFootprint],
    agent_radius: f32,
    pinched_segments: &[PinchSeg],
) -> Option<(Vec<Vec3>, f32)> {
    if candidates.is_empty() {
        return None;
    }
    let n_nodes = candidates.len() + 2;
    let end_idx = n_nodes - 1;
    let mut nodes = [Vec3::ZERO; MAX_LEG_NODES];
    nodes[0] = start;
    for (i, &c) in candidates.iter().enumerate() {
        nodes[i + 1] = c;
    }
    nodes[end_idx] = end;

    let mut dist = [f32::INFINITY; MAX_LEG_NODES];
    let mut prev = [u8::MAX; MAX_LEG_NODES];
    let mut visited = [false; MAX_LEG_NODES];
    dist[0] = 0.0;

    for _ in 0..n_nodes {
        let mut best_u: Option<usize> = None;
        let mut best_key = (u32::MAX, usize::MAX);
        for u in 0..n_nodes {
            if visited[u] || !dist[u].is_finite() {
                continue;
            }
            let key = (f32_total_order_key(dist[u]), u);
            if key < best_key {
                best_key = key;
                best_u = Some(u);
            }
        }
        let Some(u) = best_u else {
            break;
        };
        if u == end_idx {
            break;
        }
        visited[u] = true;
        let du = dist[u];
        let pu = nodes[u];
        for v in 1..n_nodes {
            if visited[v] || u == v {
                continue;
            }
            // Sound triangle-inequality lower bound avoids obstacle checks on non-improving edges.
            if du + vec3_len(nodes[v] - pu) >= dist[v] {
                continue;
            }
            let Some(edge_len) = poly_surface_segment_clear_len_with_pinches(
                mesh,
                poly_idx,
                poly_planar,
                obstacles,
                local_obs,
                pu,
                nodes[v],
                agent_radius,
                pinched_segments,
            ) else {
                continue;
            };
            let cand_d = du + edge_len;
            if cand_d < dist[v] {
                dist[v] = cand_d;
                prev[v] = u as u8;
            }
        }
    }

    if !dist[end_idx].is_finite() {
        return None;
    }

    let mut raw_corners = Vec::new();
    let mut cur = prev[end_idx] as usize;
    let mut guard = 0usize;
    while cur != 0 && cur < end_idx && guard < MAX_LEG_NODES {
        raw_corners.push(nodes[cur]);
        cur = prev[cur] as usize;
        guard += 1;
    }
    raw_corners.reverse();

    if poly_planar {
        return Some((raw_corners, dist[end_idx]));
    }

    // For non-planar polygons, expand every segment crossing internal fan diagonals with its
    // exact crease waypoints so every consecutive output segment lies on a single flat triangle.
    let mut expanded = Vec::with_capacity(raw_corners.len() * 2);
    let mut seg_start = start;
    let mut pts = [Vec3::ZERO; MAX_POLY_VERTS];
    for &corner in &raw_corners {
        let m = poly_surface_segment_points(mesh, poly_idx, false, seg_start, corner, &mut pts);
        if m > 2 {
            expanded.extend_from_slice(&pts[1..(m - 1)]);
        }
        expanded.push(corner);
        seg_start = corner;
    }
    let m = poly_surface_segment_points(mesh, poly_idx, false, seg_start, end, &mut pts);
    if m > 2 {
        expanded.extend_from_slice(&pts[1..(m - 1)]);
    }
    Some((expanded, dist[end_idx]))
}

/// Squared XZ distance from point `p` to segment `[a, b]` computed in `f64` so extreme
/// obstacle coordinates (e.g. `1e35` on singular-axis mutated boxes) never overflow to `NaN`.
#[inline]
fn point_segment_dist_sq_xz(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ax = a.x as f64;
    let az = a.z as f64;
    let abx = b.x as f64 - ax;
    let abz = b.z as f64 - az;
    let len_sq = abx * abx + abz * abz;
    let px = p.x as f64;
    let pz = p.z as f64;
    let t = if len_sq > 1e-18 {
        dmath::clamp_f64(((px - ax) * abx + (pz - az) * abz) / len_sq, 0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + abx * t);
    let dz = pz - (az + abz * t);
    dx * dx + dz * dz
}

/// Finds a deterministic shortest unobstructed polyline strictly inside convex polygon `poly_idx`
/// from `start` to `end` around all obstacles in `local_obs`.
///
/// Returns `Some((intermediate_corners, total_3d_len))` where
/// `[start, intermediate_corners..., end]` lies wholly inside `poly_idx` and has zero strict
/// penetrations with any obstacle in `local_obs` along `poly_idx`'s exact walkable surface, or
/// `None` if `local_obs` seals `start` from `end` within `poly_idx` (or either endpoint lies
/// strictly inside an obstacle).
#[allow(clippy::too_many_arguments)]
fn poly_obstacle_leg(
    mesh: &NavMesh,
    poly_idx: u32,
    start: Vec3,
    end: Vec3,
    local_obs: &[usize],
    obstacles: &[ObstacleFootprint],
    agent_radius: f32,
    pinch_cache: &mut BTreeMap<u32, Vec<PinchSeg>>,
) -> Option<(Vec<Vec3>, f32)> {
    if local_obs.is_empty() {
        return Some((Vec::new(), vec3_len(end - start)));
    }
    if point_blocked_by_obs_indices(obstacles, local_obs, start, agent_radius)
        || point_blocked_by_obs_indices(obstacles, local_obs, end, agent_radius)
    {
        return None;
    }
    let poly = &mesh.polys()[poly_idx as usize];
    let poly_planar = poly_is_planar(mesh.vertices(), poly);
    let mut direct_pts = [Vec3::ZERO; MAX_POLY_VERTS];
    let direct_m =
        poly_surface_segment_points(mesh, poly_idx, poly_planar, start, end, &mut direct_pts);
    let mut direct_blocked = false;
    let mut direct_len = 0.0_f32;
    for seg in direct_pts[..direct_m].windows(2) {
        if segment_blocked_by_obs_indices(obstacles, local_obs, seg[0], seg[1], agent_radius) {
            direct_blocked = true;
            break;
        }
        direct_len += vec3_len(seg[1] - seg[0]);
    }
    if !direct_blocked {
        let mut corners = Vec::new();
        if !poly_planar && direct_m > 2 {
            corners.extend_from_slice(&direct_pts[1..(direct_m - 1)]);
        }
        return Some((corners, direct_len));
    }

    let seg_dir = try_normalize_xz(end - start).unwrap_or(Vec3::X);
    let seg_perp = Vec3::new(-seg_dir.z, 0.0, seg_dir.x);

    let mut direct_flags = vec![false; local_obs.len()];
    for (slot, &oi) in local_obs.iter().enumerate() {
        let obs = &obstacles[oi];
        if direct_pts[..direct_m].windows(2).any(|seg| {
            obs.blocked_interval_on_segment(seg[0], seg[1], agent_radius)
                .is_some()
        }) {
            direct_flags[slot] = true;
        }
    }

    // Order local obstacle slots with direct blockers first, then by `f64` proximity to
    // `[start, end]`, so large direct blockers always enter the bounded cylinder-pair and
    // detour-corner passes ahead of closer non-direct clutter sharing a polygon's AABB.
    let mut ordered_slots: Vec<usize> = (0..local_obs.len()).collect();
    if ordered_slots.len() > 1 {
        ordered_slots.sort_unstable_by(|&a, &b| {
            (!direct_flags[a])
                .cmp(&!direct_flags[b])
                .then_with(|| {
                    let da = point_segment_dist_sq_xz(obstacles[local_obs[a]].center, start, end);
                    let db = point_segment_dist_sq_xz(obstacles[local_obs[b]].center, start, end);
                    da.total_cmp(&db)
                })
                .then_with(|| a.cmp(&b))
        });
    }

    let mut candidates: Vec<Vec3> = Vec::with_capacity(16);
    let try_push_candidate = |candidates: &mut Vec<Vec3>, rx: f32, rz: f32| -> bool {
        if candidates.len() >= MAX_DETOUR_CANDIDATES || !rx.is_finite() || !rz.is_finite() {
            return false;
        }
        let raw_y = mesh.poly_surface_y(poly_idx, rx, rz);
        let (p, _) = mesh.closest_point_on_poly(poly_idx, Vec3::new(rx, raw_y, rz));
        if !p.is_finite() || point_blocked_by_obs_indices(obstacles, local_obs, p, agent_radius) {
            return false;
        }
        if (p.x == start.x && p.z == start.z)
            || (p.x == end.x && p.z == end.z)
            || candidates.iter().any(|&c| c.x == p.x && c.z == p.z)
        {
            return false;
        }
        candidates.push(p);
        true
    };
    let pinched_segments: &[PinchSeg] = if local_obs.len() >= 2 {
        pinch_cache
            .entry(poly_idx)
            .or_insert_with(|| {
                collect_pinched_cylinder_segments(
                    mesh,
                    poly_idx,
                    obstacles,
                    local_obs,
                    agent_radius,
                )
            })
            .as_slice()
    } else {
        &[]
    };
    let mut deferred_long_wide: Vec<(f32, f32)> = Vec::new();
    let mut deferred_long_tight: Vec<(f32, f32)> = Vec::new();
    let push_obs_pass = |candidates: &mut Vec<Vec3>,
                         want_direct: bool,
                         extra_world: f32,
                         prefer_cylinder_tangents: bool,
                         mut deferred_long: Option<&mut Vec<(f32, f32)>>,
                         mut eligible_cyl_slots: Option<&mut Vec<usize>>| {
        for &slot in &ordered_slots {
            if direct_flags[slot] != want_direct {
                continue;
            }
            if candidates.len() >= MAX_DETOUR_CANDIDATES {
                break;
            }
            let obs = &obstacles[local_obs[slot]];
            if prefer_cylinder_tangents && obs.kind == ObstacleShape::Cylinder {
                let tc =
                    cylinder_tangent_detour_corners_xz(obs, start, end, agent_radius, extra_world);
                if tc.eligible {
                    if let Some(slots) = eligible_cyl_slots.as_deref_mut() {
                        slots.push(slot);
                    }
                    for &(rx, rz) in tc.short_slice() {
                        try_push_candidate(candidates, rx, rz);
                        if candidates.len() >= MAX_DETOUR_CANDIDATES {
                            break;
                        }
                    }
                    if let Some(long_buf) = deferred_long.as_deref_mut() {
                        long_buf.extend_from_slice(tc.long_slice());
                    }
                    continue;
                }
            }
            if let Some(corners) =
                obstacle_detour_corners_xz(obs, seg_dir, seg_perp, agent_radius, extra_world)
            {
                for &(rx, rz) in &corners {
                    try_push_candidate(candidates, rx, rz);
                    if candidates.len() >= MAX_DETOUR_CANDIDATES {
                        break;
                    }
                }
            }
        }
    };
    let push_poly_verts = |candidates: &mut Vec<Vec3>| {
        if candidates.len() >= MAX_DETOUR_CANDIDATES {
            return;
        }
        let verts = mesh.vertices();
        for &vi in &poly.verts {
            if candidates.len() >= MAX_DETOUR_CANDIDATES {
                break;
            }
            let v = verts[vi as usize];
            try_push_candidate(candidates, v.x, v.z);
        }
    };

    // Strict candidate priority:
    //   Pass 1: wide (`+0.15 m`) short-side exact `f64` tangent corners for direct cylinders
    //           (<= 2 corners per side; immediate 4-corner fallback only on 3D overpasses where
    //           `d_s < r0 || d_e < r0`) interleaved with 4-corner direct boxes in `ordered_slots`
    //           proximity order
    //   Pass 2: unblocked vertices of `poly_idx` (never starved by far-side wraps or distant pillars)
    //   Pass 3: wide (`+0.15 m`) corners of nearest non-direct local obstacles (chicanes / S-curves)
    //   Pass 4: tight (`+0.02 m`) short-side direct + non-direct corners, followed by deferred
    //           far-wrap (`θ_side > 180°`) cylinder tangent chains (`+0.15 m`, then `+0.02 m`)
    //           for wall-blocked `>180°`/`>270°` routes
    let mut eligible_direct_cyl_slots: Vec<usize> = Vec::new();
    push_obs_pass(
        &mut candidates,
        true,
        0.15,
        true,
        Some(&mut deferred_long_wide),
        Some(&mut eligible_direct_cyl_slots),
    );
    push_poly_verts(&mut candidates);
    push_obs_pass(&mut candidates, false, 0.15, false, None, None);
    push_obs_pass(
        &mut candidates,
        true,
        0.02,
        true,
        Some(&mut deferred_long_tight),
        None,
    );
    push_obs_pass(&mut candidates, false, 0.02, false, None, None);
    for &(rx, rz) in deferred_long_wide.iter().chain(deferred_long_tight.iter()) {
        if candidates.len() >= MAX_DETOUR_CANDIDATES {
            break;
        }
        try_push_candidate(&mut candidates, rx, rz);
    }

    if let Some(found) = solve_leg_dijkstra_with_pinches(
        mesh,
        poly_idx,
        poly_planar,
        start,
        end,
        &candidates,
        local_obs,
        obstacles,
        agent_radius,
        pinched_segments,
    ) {
        return Some(found);
    }

    // Secondary 4-corner fallback for eligible direct cylinders (only if primary Dijkstra failed
    // and candidate budget remains — zero extra Dijkstra work on normal open/single-cylinder legs
    // and never duplicates 3D-overpass squares already emitted in Pass 1).
    if !eligible_direct_cyl_slots.is_empty() && candidates.len() < MAX_DETOUR_CANDIDATES {
        let prev_len = candidates.len();
        for extra_world in [0.15_f32, 0.02_f32] {
            for &slot in &eligible_direct_cyl_slots {
                if candidates.len() >= MAX_DETOUR_CANDIDATES {
                    break;
                }
                let obs = &obstacles[local_obs[slot]];
                if let Some(corners) =
                    obstacle_detour_corners_xz(obs, seg_dir, seg_perp, agent_radius, extra_world)
                {
                    for &(rx, rz) in &corners {
                        try_push_candidate(&mut candidates, rx, rz);
                        if candidates.len() >= MAX_DETOUR_CANDIDATES {
                            break;
                        }
                    }
                }
            }
        }
        if candidates.len() > prev_len
            && let Some(found) = solve_leg_dijkstra_with_pinches(
                mesh,
                poly_idx,
                poly_planar,
                start,
                end,
                &candidates,
                local_obs,
                obstacles,
                agent_radius,
                pinched_segments,
            )
        {
            return Some(found);
        }
    }

    // Narrow-gap fallback pass (only when primary `wide`/`tight` detours found no route):
    // reserves polygon vertices first, pre-filters up to `MAX_THROAT_CYLINDERS = 64` blocking
    // cylinders whose inflated XZ disk overlaps `poly_idx` and whose vertical band overlaps the
    // local surface (the polygon's global plane when planar, or at least one exact-XZ-overlapping
    // fan triangle's local plane when non-planar, so boxes, exterior bollards, and under-/above-ramp
    // bollards never crowd out genuine doorway cylinders), collects pairs whose clear gap lies in
    // `[1e-3 m, max(0.08, (sqrt(2) - 1) * max(ra, rb) + slack)]` with an exact-in-polygon,
    // surface-Y-overlapping, unblocked midpoint, sorts them narrowest-gap-first, injects atomic
    // (`candidates.len() + 3 <= throat_cap`) throat-aligned waypoint triples, and fills remaining
    // capacity with `2.5e-4 m` corners of direct then non-direct obstacles. (Whereas
    // `portal_clear_gaps_into` enforces a strict `max(1e-3 m, 1e-6 * portal_len)` floor across
    // shared portals, intra-polygon legs keep open-interior direct chords passable and allow
    // `>= 5e-4 m` interior two-box corridors near the origin via `2.5e-4 m` corners while blocking
    // zero-clearance pinches.)
    candidates.clear();
    push_poly_verts(&mut candidates);
    const MAX_THROAT_CYLINDERS: usize = 64;
    let throat_cap = MAX_DETOUR_CANDIDATES / 2;
    let r = dmath::max_f64(agent_radius as f64, 0.0);
    let poly_min_y = poly.aabb_min.y as f64;
    let poly_max_y = poly.aabb_max.y as f64;
    let verts = mesh.vertices();
    let poly_plane = if poly_planar {
        poly_newell_normal_f64(verts, poly).and_then(|[nx, ny, nz]| {
            if ny > 1e-6 {
                let v0 = verts[poly.verts[0] as usize];
                let slope_mag = (nx * nx + nz * nz).sqrt() / ny;
                Some((
                    [v0.x as f64, v0.y as f64, v0.z as f64],
                    nx,
                    ny,
                    nz,
                    slope_mag,
                ))
            } else {
                None
            }
        })
    } else {
        None
    };
    struct ThroatCylinder {
        rank: usize,
        obs_idx: usize,
        ra: f64,
        y_lo: f64,
        y_hi: f64,
    }
    let mut cyl_candidates: Vec<ThroatCylinder> = Vec::new();
    for (rank, &slot) in ordered_slots.iter().enumerate() {
        let obs_idx = local_obs[slot];
        let o = &obstacles[obs_idx];
        if o.kind != ObstacleShape::Cylinder || !o.blocks_path || o.half_extents.x < 0.0 {
            continue;
        }
        let Some((y_lo, y_hi)) = o.vertical_band_f64(0.5) else {
            continue;
        };
        if y_hi < poly_min_y || y_lo > poly_max_y {
            continue;
        }
        let ra = o.half_extents.x as f64 + r;
        let cx = o.center.x as f64;
        let cz = o.center.z as f64;
        let ra_pad = ra * (1.0 + 1e-6) + 1e-4;
        let ra_pad_sq = ra_pad * ra_pad;
        let n_verts = poly.verts.len();
        let disk_overlaps_poly_xz = mesh.is_in_poly_xz_exact(poly_idx, cx, cz)
            || (0..n_verts).any(|ei| {
                let va = verts[poly.verts[ei] as usize];
                let vb = verts[poly.verts[(ei + 1) % n_verts] as usize];
                point_segment_dist_sq_xz(o.center, va, vb) <= ra_pad_sq
            });
        if !disk_overlaps_poly_xz {
            continue;
        }
        if let Some((ref_pt, nx, ny, nz, slope_mag)) = poly_plane {
            let y_center = ref_pt[1] - (nx * (cx - ref_pt[0]) + nz * (cz - ref_pt[2])) / ny;
            let ra_slope = ra * slope_mag;
            let y_pad = dmath::max_f64(1e-3, 1e-4 * (y_center.abs() + ra_slope));
            if y_hi < y_center - ra_slope - y_pad || y_lo > y_center + ra_slope + y_pad {
                continue;
            }
        } else {
            let v0 = verts[poly.verts[0] as usize];
            let p0 = [v0.x as f64, v0.z as f64];
            let c_xz = [cx, cz];
            let mut touches_fan = false;
            for k in 2..n_verts {
                let v1 = verts[poly.verts[k - 1] as usize];
                let v2 = verts[poly.verts[k] as usize];
                let p1 = [v1.x as f64, v1.z as f64];
                let p2 = [v2.x as f64, v2.z as f64];
                if orient2d_sign(p0, p1, p2) >= 0 {
                    continue;
                }
                let tri_min_x = dmath::min_f64(p0[0], dmath::min_f64(p1[0], p2[0]));
                let tri_max_x = dmath::max_f64(p0[0], dmath::max_f64(p1[0], p2[0]));
                let tri_min_z = dmath::min_f64(p0[1], dmath::min_f64(p1[1], p2[1]));
                let tri_max_z = dmath::max_f64(p0[1], dmath::max_f64(p1[1], p2[1]));
                if cx + ra_pad < tri_min_x
                    || cx - ra_pad > tri_max_x
                    || cz + ra_pad < tri_min_z
                    || cz - ra_pad > tri_max_z
                {
                    continue;
                }
                // Exact disk-vs-triangle XZ overlap so bollards strictly outside a fan
                // triangle (even inside its XZ AABB) never extrapolate that triangle's plane.
                let disk_overlaps_tri_xz = (orient2d_sign(p0, p1, c_xz) <= 0
                    && orient2d_sign(p1, p2, c_xz) <= 0
                    && orient2d_sign(p2, p0, c_xz) <= 0)
                    || point_segment_dist_sq_xz(o.center, v0, v1) <= ra_pad_sq
                    || point_segment_dist_sq_xz(o.center, v1, v2) <= ra_pad_sq
                    || point_segment_dist_sq_xz(o.center, v2, v0) <= ra_pad_sq;
                if !disk_overlaps_tri_xz {
                    continue;
                }
                let tri_min_y =
                    dmath::min_f64(v0.y as f64, dmath::min_f64(v1.y as f64, v2.y as f64));
                let tri_max_y =
                    dmath::max_f64(v0.y as f64, dmath::max_f64(v1.y as f64, v2.y as f64));
                if y_hi < tri_min_y - 1e-3 || y_lo > tri_max_y + 1e-3 {
                    continue;
                }
                let e1x = v1.x as f64 - v0.x as f64;
                let e1y = v1.y as f64 - v0.y as f64;
                let e1z = v1.z as f64 - v0.z as f64;
                let e2x = v2.x as f64 - v0.x as f64;
                let e2y = v2.y as f64 - v0.y as f64;
                let e2z = v2.z as f64 - v0.z as f64;
                let tnx = e1y * e2z - e1z * e2y;
                let tny = e1z * e2x - e1x * e2z;
                let tnz = e1x * e2y - e1y * e2x;
                let n_len = (tnx * tnx + tny * tny + tnz * tnz).sqrt();
                if tny > 1e-6 * n_len && n_len.is_finite() {
                    let y_center =
                        v0.y as f64 - (tnx * (cx - v0.x as f64) + tnz * (cz - v0.z as f64)) / tny;
                    let ra_slope = ra * (tnx * tnx + tnz * tnz).sqrt() / tny;
                    let y_pad = dmath::max_f64(1e-3, 1e-4 * (y_center.abs() + ra_slope));
                    let lo_y = dmath::max_f64(tri_min_y - 1e-3, y_center - ra_slope - y_pad);
                    let hi_y = dmath::min_f64(tri_max_y + 1e-3, y_center + ra_slope + y_pad);
                    if y_hi >= lo_y && y_lo <= hi_y {
                        touches_fan = true;
                        break;
                    }
                } else {
                    touches_fan = true;
                    break;
                }
            }
            if !touches_fan {
                continue;
            }
        }
        cyl_candidates.push(ThroatCylinder {
            rank,
            obs_idx,
            ra,
            y_lo,
            y_hi,
        });
        if cyl_candidates.len() >= MAX_THROAT_CYLINDERS {
            break;
        }
    }
    struct CylThroatPair {
        gap: f64,
        a_rank: usize,
        b_rank: usize,
        mid_p: Vec3,
        mid_x: f64,
        mid_z: f64,
        px: f64,
        pz: f64,
        throat_off: f64,
    }
    let mut throat_pairs: Vec<CylThroatPair> = Vec::new();
    for a_i in 0..cyl_candidates.len() {
        let ca = &cyl_candidates[a_i];
        let oa = &obstacles[ca.obs_idx];
        for cb in &cyl_candidates[(a_i + 1)..] {
            if ca.y_hi < cb.y_lo || cb.y_hi < ca.y_lo {
                continue;
            }
            let ob = &obstacles[cb.obs_idx];
            let dx = ob.center.x as f64 - oa.center.x as f64;
            let dz = ob.center.z as f64 - oa.center.z as f64;
            let dist_sq = dx * dx + dz * dz;
            if dist_sq <= 1e-12 || !dist_sq.is_finite() {
                continue;
            }
            let dist = dist_sq.sqrt();
            let gap = dist - (ca.ra + cb.ra);
            let max_r = dmath::max_f64(ca.ra, cb.ra);
            let world_scale = dmath::max_f64(
                dmath::max_f64(oa.center.x.abs() as f64, oa.center.z.abs() as f64),
                dmath::max_f64(ob.center.x.abs() as f64, ob.center.z.abs() as f64),
            ) + max_r;
            let slack = dmath::max_f64(0.05, 4.0 * f32::EPSILON as f64 * world_scale);
            let max_throat_gap =
                dmath::max_f64(0.08, (std::f64::consts::SQRT_2 - 1.0) * max_r + slack);
            if !(1e-3..=max_throat_gap).contains(&gap) {
                continue;
            }
            let ux = dx / dist;
            let uz = dz / dist;
            let mid_x = oa.center.x as f64 + ux * (ca.ra + 0.5 * gap);
            let mid_z = oa.center.z as f64 + uz * (ca.ra + 0.5 * gap);
            let mid_x_f32 = mid_x as f32;
            let mid_z_f32 = mid_z as f32;
            if !mid_x_f32.is_finite()
                || !mid_z_f32.is_finite()
                || !mesh.is_in_poly_xz_exact(poly_idx, mid_x_f32 as f64, mid_z_f32 as f64)
            {
                continue;
            }
            let mid_raw_y = mesh.poly_surface_y(poly_idx, mid_x_f32, mid_z_f32);
            let mid_y = mid_raw_y as f64;
            let pair_y_lo = dmath::max_f64(ca.y_lo, cb.y_lo);
            let pair_y_hi = dmath::min_f64(ca.y_hi, cb.y_hi);
            if !mid_y.is_finite() || mid_y < pair_y_lo || mid_y > pair_y_hi {
                continue;
            }
            let mid_p = Vec3::new(mid_x_f32, mid_raw_y, mid_z_f32);
            if point_blocked_by_obs_indices(obstacles, local_obs, mid_p, agent_radius) {
                continue;
            }
            throat_pairs.push(CylThroatPair {
                gap,
                a_rank: ca.rank,
                b_rank: cb.rank,
                mid_p,
                mid_x,
                mid_z,
                px: -uz,
                pz: ux,
                throat_off: max_r + 0.05,
            });
        }
    }
    throat_pairs.sort_unstable_by(|x, y| {
        x.gap
            .total_cmp(&y.gap)
            .then_with(|| x.a_rank.cmp(&y.a_rank))
            .then_with(|| x.b_rank.cmp(&y.b_rank))
    });
    for pair in throat_pairs {
        if candidates.len() + 3 > throat_cap {
            break;
        }
        let mp = pair.mid_p;
        if candidates.len() < MAX_DETOUR_CANDIDATES
            && !(mp.x == start.x && mp.z == start.z)
            && !(mp.x == end.x && mp.z == end.z)
            && !candidates.iter().any(|&c| c.x == mp.x && c.z == mp.z)
        {
            candidates.push(mp);
        }
        try_push_candidate(
            &mut candidates,
            (pair.mid_x + pair.px * pair.throat_off) as f32,
            (pair.mid_z + pair.pz * pair.throat_off) as f32,
        );
        try_push_candidate(
            &mut candidates,
            (pair.mid_x - pair.px * pair.throat_off) as f32,
            (pair.mid_z - pair.pz * pair.throat_off) as f32,
        );
    }
    push_obs_pass(&mut candidates, true, 2.5e-4, false, None, None);
    push_obs_pass(&mut candidates, false, 2.5e-4, false, None, None);
    solve_leg_dijkstra_with_pinches(
        mesh,
        poly_idx,
        poly_planar,
        start,
        end,
        &candidates,
        local_obs,
        obstacles,
        agent_radius,
        pinched_segments,
    )
}

/// Finds the reciprocal edge index `eb` on `nb_poly` that links back to `cur_poly`.
///
/// Prefers exact reversed shared-vertex match (handles manifold shared edges) and falls back
/// to closest portal midpoint among `nb_poly.neighbors[eb] == Some(cur_poly)` (handles stepped
/// multi-level voxel portals whose vertex indices differ across elevation steps).
fn find_reciprocal_edge(
    mesh: &NavMesh,
    cur_poly_idx: u32,
    cur_edge: usize,
    nb_poly_idx: u32,
) -> u8 {
    let polys = mesh.polys();
    let verts = mesh.vertices();
    let cur = &polys[cur_poly_idx as usize];
    let nb = &polys[nb_poly_idx as usize];
    let cn = cur.verts.len();
    let nn = nb.verts.len();
    let cur_v0 = cur.verts[cur_edge];
    let cur_v1 = cur.verts[(cur_edge + 1) % cn];

    for eb in 0..nn {
        if nb.neighbors[eb] == Some(cur_poly_idx)
            && nb.verts[eb] == cur_v1
            && nb.verts[(eb + 1) % nn] == cur_v0
        {
            return eb as u8;
        }
    }

    let cur_mid = (verts[cur_v0 as usize] + verts[cur_v1 as usize]) * 0.5;
    let mut best_eb = 0usize;
    let mut best_d2 = f32::INFINITY;
    for eb in 0..nn {
        if nb.neighbors[eb] == Some(cur_poly_idx) {
            let nb_mid =
                (verts[nb.verts[eb] as usize] + verts[nb.verts[(eb + 1) % nn] as usize]) * 0.5;
            let d2 = dist_sq_xz(cur_mid, nb_mid);
            if d2 < best_d2 {
                best_d2 = d2;
                best_eb = eb;
            }
        }
    }
    best_eb as u8
}

/// Lazily computes and caches indices of active blocking obstacles overlapping `poly_idx`'s AABB.
fn poly_local_obs<'a>(
    mesh: &NavMesh,
    active_obs: &[ActiveObstacle],
    cache: &'a mut BTreeMap<u32, Vec<usize>>,
    poly_idx: u32,
) -> &'a [usize] {
    cache
        .entry(poly_idx)
        .or_insert_with(|| {
            let poly = &mesh.polys()[poly_idx as usize];
            let mut local = Vec::new();
            for ao in active_obs {
                if ao.overlaps_aabb(poly.aabb_min, poly.aabb_max) {
                    local.push(ao.idx);
                }
            }
            local
        })
        .as_slice()
}

/// Computes a deterministic optimal path on `mesh` from `start` to `goal` using
/// A* over the polygon adjacency graph followed by exact `O(N)` deque funnel string-pulling
/// (with portal-keyed intra-polygon obstacle routing when dynamic blocking obstacles overlap the mesh).
///
/// For diagnostic attribution when [`NavPath::status`] is [`PathStatus::Unreachable`], call
/// [`find_path_with_diagnostics`].
pub fn find_path(
    mesh: &NavMesh,
    start: Vec3,
    goal: Vec3,
    query: &PathQuery<'_>,
) -> Result<NavPath, Error> {
    Ok(find_path_inner(mesh, start, goal, query)?.0)
}

/// Computes the exact same deterministic [`NavPath`] as [`find_path`] alongside an optional
/// [`UnreachableReason`] identifying which failure branch caused [`PathStatus::Unreachable`].
///
/// Returns `(path, Some(reason))` if and only if `path.status == PathStatus::Unreachable`, and
/// `(path, None)` for [`PathStatus::Complete`] and [`PathStatus::Partial`]. Input validation and
/// the returned [`NavPath`] (`status`, `waypoints`, `poly_corridor`, `expansions`) are bit-for-bit
/// identical to [`find_path`].
pub fn find_path_with_diagnostics(
    mesh: &NavMesh,
    start: Vec3,
    goal: Vec3,
    query: &PathQuery<'_>,
) -> Result<(NavPath, Option<UnreachableReason>), Error> {
    find_path_inner(mesh, start, goal, query)
}

fn find_path_inner(
    mesh: &NavMesh,
    start: Vec3,
    goal: Vec3,
    query: &PathQuery<'_>,
) -> Result<(NavPath, Option<UnreachableReason>), Error> {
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

    if mesh.is_empty() {
        return Ok((
            NavPath {
                status: PathStatus::Unreachable,
                waypoints: Vec::new(),
                poly_corridor: Vec::new(),
                expansions: 0,
            },
            Some(UnreachableReason::EmptyMesh),
        ));
    }
    if query.area_mask == 0 {
        return Ok((
            NavPath {
                status: PathStatus::Unreachable,
                waypoints: Vec::new(),
                poly_corridor: Vec::new(),
                expansions: 0,
            },
            Some(UnreachableReason::EmptyAreaMask),
        ));
    }

    let Some(start_pt) = nearest_point(mesh, start, query.max_vertical_snap, query.area_mask)?
    else {
        return Ok((
            NavPath {
                status: PathStatus::Unreachable,
                waypoints: Vec::new(),
                poly_corridor: Vec::new(),
                expansions: 0,
            },
            Some(UnreachableReason::StartSnapFailed),
        ));
    };
    let Some(goal_pt) = nearest_point(mesh, goal, query.max_vertical_snap, query.area_mask)? else {
        return Ok((
            NavPath {
                status: PathStatus::Unreachable,
                waypoints: Vec::new(),
                poly_corridor: Vec::new(),
                expansions: 0,
            },
            Some(UnreachableReason::GoalSnapFailed {
                start_point: start_pt,
            }),
        ));
    };

    let (mesh_min, mesh_max) = mesh.bounds();
    let active_obs =
        build_active_obstacles(query.obstacles, query.agent_radius, mesh_min, mesh_max);
    if !active_obs.is_empty() {
        return Ok(find_path_with_obstacles(
            mesh,
            start_pt,
            goal_pt,
            query,
            &active_obs,
        ));
    }

    // Fast path: no active blocking obstacles overlap the mesh bounds at all.
    if start_pt.poly == goal_pt.poly {
        let mut waypoints = Vec::with_capacity(2);
        waypoints.push(start_pt.pos);
        if vec3_len_sq(goal_pt.pos - start_pt.pos) > 1e-8 {
            waypoints.push(goal_pt.pos);
        }
        return Ok((
            NavPath {
                status: PathStatus::Complete,
                waypoints,
                poly_corridor: vec![start_pt.poly],
                expansions: 1,
            },
            None,
        ));
    }

    let polys = mesh.polys();
    let verts = mesh.vertices();
    let n_polys = polys.len();
    let min_cost = mesh.min_cost_mul();

    let mut g_score = vec![f32::INFINITY; n_polys];
    let mut parent = vec![u32::MAX; n_polys];
    let mut entry_pos = vec![Vec3::ZERO; n_polys];
    let mut closed = vec![false; n_polys];

    let mut open = BinaryHeap::new();
    g_score[start_pt.poly as usize] = 0.0;
    entry_pos[start_pt.poly as usize] = start_pt.pos;
    let h0 = vec3_len(goal_pt.pos - start_pt.pos) * min_cost;
    open.push(OpenNode {
        f_ord: f32_total_order_key(h0),
        g_ord: f32_total_order_key(0.0),
        poly: start_pt.poly,
    });

    let mut expansions = 0u32;
    let mut reached_goal = false;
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

        if node.poly == goal_pt.poly {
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
            let pass_mid = (v_left + v_right) * 0.5;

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
        (PathStatus::Complete, goal_pt.poly, goal_pt.pos)
    } else if expansions >= query.max_expansions {
        let pos = if best_frontier == start_pt.poly {
            start_pt.pos
        } else {
            poly_surface_center(mesh, best_frontier)
        };
        (PathStatus::Partial, best_frontier, pos)
    } else {
        return Ok((
            NavPath {
                status: PathStatus::Unreachable,
                waypoints: Vec::new(),
                poly_corridor: Vec::new(),
                expansions,
            },
            Some(UnreachableReason::NoRoute {
                start_point: start_pt,
                goal_point: goal_pt,
                best_frontier_poly: best_frontier,
                best_frontier_pos: entry_pos[best_frontier as usize],
                active_obstacle_count: 0,
            }),
        ));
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

    let mut portals: Vec<(Vec3, Vec3)> = Vec::with_capacity(corridor.len());
    for w in corridor.windows(2) {
        if let Some((left, right)) = mesh.portal_vertices(w[0], w[1]) {
            portals.push((left, right));
        } else {
            let mid = (polys[w[0] as usize].center + polys[w[1] as usize].center) * 0.5;
            portals.push((mid, mid));
        }
    }
    let waypoints = funnel_string_pull_with_portals(start_pt.pos, end_pos, &portals);
    Ok((
        NavPath {
            status,
            waypoints,
            poly_corridor: corridor,
            expansions,
        },
        None,
    ))
}

/// Portal-keyed obstacle-aware A* over `(poly, entry_edge, gap_idx)` with intra-polygon detour
/// verification, multi-gap portal selection, and verified funnel / corridor-shortcutted output.
fn find_path_with_obstacles(
    mesh: &NavMesh,
    start_pt: NavPoint,
    goal_pt: NavPoint,
    query: &PathQuery<'_>,
    active_obs: &[ActiveObstacle],
) -> (NavPath, Option<UnreachableReason>) {
    let polys = mesh.polys();
    let verts = mesh.vertices();
    let min_cost = mesh.min_cost_mul();
    let mut local_obs_cache: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut pinch_cache: BTreeMap<u32, Vec<PinchSeg>> = BTreeMap::new();

    // Early reject if start or goal itself lies strictly inside an active blocking obstacle.
    {
        let start_obs = poly_local_obs(mesh, active_obs, &mut local_obs_cache, start_pt.poly);
        if let Some(obstacle_index) =
            first_blocking_obs_index(query.obstacles, start_obs, start_pt.pos, query.agent_radius)
        {
            return (
                NavPath {
                    status: PathStatus::Unreachable,
                    waypoints: Vec::new(),
                    poly_corridor: Vec::new(),
                    expansions: 0,
                },
                Some(UnreachableReason::StartObstructed {
                    start_point: start_pt,
                    goal_point: goal_pt,
                    obstacle_index,
                }),
            );
        }
        // Fast direct same-polygon path when `[start_pt.pos, goal_pt.pos]` is completely clear.
        if start_pt.poly == goal_pt.poly {
            if let Some(obstacle_index) = first_blocking_obs_index(
                query.obstacles,
                start_obs,
                goal_pt.pos,
                query.agent_radius,
            ) {
                return (
                    NavPath {
                        status: PathStatus::Unreachable,
                        waypoints: Vec::new(),
                        poly_corridor: Vec::new(),
                        expansions: 0,
                    },
                    Some(UnreachableReason::GoalObstructed {
                        start_point: start_pt,
                        goal_point: goal_pt,
                        obstacle_index,
                    }),
                );
            }
            let start_planar = poly_is_planar(verts, &polys[start_pt.poly as usize]);
            let mut pts = [Vec3::ZERO; MAX_POLY_VERTS];
            let m = poly_surface_segment_points(
                mesh,
                start_pt.poly,
                start_planar,
                start_pt.pos,
                goal_pt.pos,
                &mut pts,
            );
            let direct_clear = pts[..m].windows(2).all(|seg| {
                !segment_blocked_by_obs_indices(
                    query.obstacles,
                    start_obs,
                    seg[0],
                    seg[1],
                    query.agent_radius,
                )
            });
            if direct_clear {
                let mut waypoints =
                    Vec::with_capacity(if start_planar { 2 } else { MAX_POLY_VERTS });
                if start_planar {
                    waypoints.push(start_pt.pos);
                    // Planar same-poly fast path matches obstacle-free collapse within `1e-4 m`,
                    // whereas non-planar polygons preserve distinct `b != a` endpoints (and any
                    // internal fan-diagonal crease points) to retain micro vertical drops.
                    if vec3_len_sq(goal_pt.pos - start_pt.pos) > 1e-8 {
                        waypoints.push(goal_pt.pos);
                    }
                } else {
                    waypoints.extend_from_slice(&pts[..m]);
                }
                return (
                    NavPath {
                        status: PathStatus::Complete,
                        waypoints,
                        poly_corridor: vec![start_pt.poly],
                        expansions: 1,
                    },
                    None,
                );
            }
        } else {
            let goal_obs = poly_local_obs(mesh, active_obs, &mut local_obs_cache, goal_pt.poly);
            if let Some(obstacle_index) =
                first_blocking_obs_index(query.obstacles, goal_obs, goal_pt.pos, query.agent_radius)
            {
                return (
                    NavPath {
                        status: PathStatus::Unreachable,
                        waypoints: Vec::new(),
                        poly_corridor: Vec::new(),
                        expansions: 0,
                    },
                    Some(UnreachableReason::GoalObstructed {
                        start_point: start_pt,
                        goal_point: goal_pt,
                        obstacle_index,
                    }),
                );
            }
        }
    }

    let mut states: Vec<SearchState> = Vec::with_capacity(64);
    let mut state_map: BTreeMap<(u32, u8, u8), usize> = BTreeMap::new();
    let mut open: BinaryHeap<OpenState> = BinaryHeap::new();

    let start_key = (start_pt.poly, START_EDGE, 0);
    states.push(SearchState {
        poly: start_pt.poly,
        entry_edge: START_EDGE,
        gap_idx: 0,
        g_score: 0.0,
        parent: None,
        portal: None,
        step_pos: start_pt.pos,
        entry_pos: start_pt.pos,
        stepped_portal: false,
        leg_corners: Vec::new(),
        closed: false,
    });
    state_map.insert(start_key, 0);
    let h0 = vec3_len(goal_pt.pos - start_pt.pos) * min_cost;
    open.push(OpenState {
        f_ord: f32_total_order_key(h0),
        g_ord: f32_total_order_key(0.0),
        poly: start_pt.poly,
        entry_edge: START_EDGE,
        gap_idx: 0,
        state_idx: 0,
    });

    let goal_key = (goal_pt.poly, GOAL_EDGE, 0);
    let mut expansions = 0u32;
    let mut reached_goal_state: Option<usize> = None;
    let mut best_frontier_state = 0usize;
    let mut best_frontier_h = vec3_len(goal_pt.pos - start_pt.pos);
    let mut cur_local_buf: Vec<usize> = Vec::with_capacity(16);
    let mut riser_obs_buf: Vec<usize> = Vec::with_capacity(16);
    let mut blocked_buf: Vec<(f32, f32)> = Vec::with_capacity(16);
    let mut gaps_buf: Vec<(Vec3, Vec3, Vec3)> = Vec::with_capacity(MAX_PORTAL_GAPS);

    while let Some(node) = open.pop() {
        let cur_idx = node.state_idx as usize;
        if states[cur_idx].closed {
            continue;
        }
        states[cur_idx].closed = true;

        if states[cur_idx].entry_edge == GOAL_EDGE {
            reached_goal_state = Some(cur_idx);
            break;
        }

        expansions += 1;
        let cur_poly_idx = states[cur_idx].poly;
        let cur_g = states[cur_idx].g_score;
        let cur_pos = states[cur_idx].entry_pos;
        let cur_poly = &polys[cur_poly_idx as usize];

        let cur_h = vec3_len(goal_pt.pos - cur_pos);
        let cur_frontier_key = (
            f32_total_order_key(cur_h),
            cur_poly_idx,
            states[cur_idx].entry_edge,
            states[cur_idx].gap_idx,
        );
        let best_st = &states[best_frontier_state];
        let best_frontier_key = (
            f32_total_order_key(best_frontier_h),
            best_st.poly,
            best_st.entry_edge,
            best_st.gap_idx,
        );
        if cur_frontier_key < best_frontier_key {
            best_frontier_h = cur_h;
            best_frontier_state = cur_idx;
        }

        // Copy cached local obstacles into a reusable buffer so `local_obs_cache` remains free for neighbors.
        cur_local_buf.clear();
        cur_local_buf.extend_from_slice(poly_local_obs(
            mesh,
            active_obs,
            &mut local_obs_cache,
            cur_poly_idx,
        ));

        // If we are inside `goal_pt.poly`, verify an unobstructed leg to `goal_pt.pos` and relax
        // the virtual goal state `(goal_pt.poly, GOAL_EDGE, 0)` so A* picks the true shortest entry.
        if cur_poly_idx == goal_pt.poly
            && let Some((leg_corners, leg_len)) = poly_obstacle_leg(
                mesh,
                cur_poly_idx,
                cur_pos,
                goal_pt.pos,
                &cur_local_buf,
                query.obstacles,
                query.agent_radius,
                &mut pinch_cache,
            )
        {
            relax_search_state(
                &mut states,
                &mut state_map,
                &mut open,
                RelaxTransition {
                    key: goal_key,
                    tentative_g: cur_g + leg_len * cur_poly.cost_mul,
                    h_score: 0.0,
                    parent: cur_idx,
                    portal: None,
                    step_pos: goal_pt.pos,
                    entry_pos: goal_pt.pos,
                    stepped_portal: false,
                    leg_corners,
                },
            );
        }

        if expansions >= query.max_expansions {
            if let Some(&goal_idx) = state_map.get(&goal_key)
                && states[goal_idx].g_score.is_finite()
            {
                reached_goal_state = Some(goal_idx);
            }
            break;
        }

        let edge_count = cur_poly.verts.len();
        for ei in 0..edge_count {
            let Some(nb) = cur_poly.neighbors[ei] else {
                continue;
            };
            let nb_poly = &polys[nb as usize];
            if (nb_poly.area_mask & query.area_mask) == 0 {
                continue;
            }

            let v_right = verts[cur_poly.verts[ei] as usize];
            let v_left = verts[cur_poly.verts[(ei + 1) % edge_count] as usize];

            let nb_local = poly_local_obs(mesh, active_obs, &mut local_obs_cache, nb);
            let nb_dirty = !nb_local.is_empty();
            let nb_edge = if nb_dirty {
                find_reciprocal_edge(mesh, cur_poly_idx, ei, nb)
            } else {
                CLEAN_EDGE
            };

            let nb_y_l = dmath::clamp(
                mesh.poly_surface_y(nb, v_left.x, v_left.z),
                nb_poly.aabb_min.y,
                nb_poly.aabb_max.y,
            );
            let nb_y_r = dmath::clamp(
                mesh.poly_surface_y(nb, v_right.x, v_right.z),
                nb_poly.aabb_min.y,
                nb_poly.aabb_max.y,
            );
            let stepped_portal =
                (nb_y_l - v_left.y).abs() > 1e-4 || (nb_y_r - v_right.y).abs() > 1e-4;
            riser_obs_buf.clear();
            if stepped_portal {
                let riser_min = Vec3::new(
                    dmath::min(v_left.x, v_right.x),
                    dmath::min(dmath::min(v_left.y, v_right.y), dmath::min(nb_y_l, nb_y_r)),
                    dmath::min(v_left.z, v_right.z),
                );
                let riser_max = Vec3::new(
                    dmath::max(v_left.x, v_right.x),
                    dmath::max(dmath::max(v_left.y, v_right.y), dmath::max(nb_y_l, nb_y_r)),
                    dmath::max(v_left.z, v_right.z),
                );
                for ao in active_obs {
                    if ao.overlaps_aabb(riser_min, riser_max) {
                        riser_obs_buf.push(ao.idx);
                    }
                }
            }
            let stepped_riser = if !riser_obs_buf.is_empty() {
                Some((riser_obs_buf.as_slice(), nb_y_l, nb_y_r))
            } else {
                None
            };

            // Fast path when `cur_poly` is clean and no active obstacles overlap a stepped riser.
            if cur_local_buf.is_empty() && stepped_riser.is_none() {
                let pass_mid = (v_left + v_right) * 0.5;
                let nb_y = if stepped_portal {
                    dmath::clamp(
                        mesh.poly_surface_y(nb, pass_mid.x, pass_mid.z),
                        nb_poly.aabb_min.y,
                        nb_poly.aabb_max.y,
                    )
                } else {
                    pass_mid.y
                };
                let nb_entry_pos = if (nb_y - pass_mid.y).abs() > 1e-4 {
                    Vec3::new(pass_mid.x, nb_y, pass_mid.z)
                } else {
                    pass_mid
                };
                if nb_dirty
                    && point_blocked_by_obs_indices(
                        query.obstacles,
                        nb_local,
                        nb_entry_pos,
                        query.agent_radius,
                    )
                {
                    continue;
                }
                if (nb_entry_pos.y - pass_mid.y).abs() > 1e-4
                    && segment_blocked_by_active_obs(
                        active_obs,
                        query.obstacles,
                        pass_mid,
                        nb_entry_pos,
                        query.agent_radius,
                    )
                {
                    continue;
                }

                let step_len = vec3_len(pass_mid - cur_pos) + (nb_entry_pos.y - pass_mid.y).abs();
                relax_search_state(
                    &mut states,
                    &mut state_map,
                    &mut open,
                    RelaxTransition {
                        key: (nb, nb_edge, 0),
                        tentative_g: cur_g + step_len * cur_poly.cost_mul,
                        h_score: vec3_len(goal_pt.pos - nb_entry_pos) * min_cost,
                        parent: cur_idx,
                        portal: Some((v_left, v_right)),
                        step_pos: pass_mid,
                        entry_pos: nb_entry_pos,
                        stepped_portal,
                        leg_corners: Vec::new(),
                    },
                );
                continue;
            }

            // Dirty `cur_poly` or obstacle-overlapping stepped riser: sweep all passable portal
            // gaps and verify intra-polygon reachability.
            portal_clear_gaps_into(
                query.obstacles,
                &cur_local_buf,
                stepped_riser,
                (v_left, v_right),
                query.agent_radius,
                &mut blocked_buf,
                &mut gaps_buf,
            );
            for (gap_i, &(sub_l, sub_r, pass_mid)) in gaps_buf.iter().enumerate() {
                let nb_gap_idx = if nb_dirty { gap_i as u8 } else { 0 };
                let nb_key = (nb, nb_edge, nb_gap_idx);
                if let Some(&existing_idx) = state_map.get(&nb_key)
                    && states[existing_idx].closed
                {
                    continue;
                }

                let nb_y = if stepped_portal {
                    dmath::clamp(
                        mesh.poly_surface_y(nb, pass_mid.x, pass_mid.z),
                        nb_poly.aabb_min.y,
                        nb_poly.aabb_max.y,
                    )
                } else {
                    pass_mid.y
                };
                let nb_entry_pos = if (nb_y - pass_mid.y).abs() > 1e-4 {
                    Vec3::new(pass_mid.x, nb_y, pass_mid.z)
                } else {
                    pass_mid
                };
                if nb_dirty
                    && point_blocked_by_obs_indices(
                        query.obstacles,
                        nb_local,
                        nb_entry_pos,
                        query.agent_radius,
                    )
                {
                    continue;
                }
                if (nb_entry_pos.y - pass_mid.y).abs() > 1e-4
                    && segment_blocked_by_active_obs(
                        active_obs,
                        query.obstacles,
                        pass_mid,
                        nb_entry_pos,
                        query.agent_radius,
                    )
                {
                    continue;
                }

                let Some((leg_corners, leg_len)) = poly_obstacle_leg(
                    mesh,
                    cur_poly_idx,
                    cur_pos,
                    pass_mid,
                    &cur_local_buf,
                    query.obstacles,
                    query.agent_radius,
                    &mut pinch_cache,
                ) else {
                    continue;
                };

                let step_len = leg_len + (nb_entry_pos.y - pass_mid.y).abs();
                relax_search_state(
                    &mut states,
                    &mut state_map,
                    &mut open,
                    RelaxTransition {
                        key: nb_key,
                        tentative_g: cur_g + step_len * cur_poly.cost_mul,
                        h_score: vec3_len(goal_pt.pos - nb_entry_pos) * min_cost,
                        parent: cur_idx,
                        portal: Some((sub_l, sub_r)),
                        step_pos: pass_mid,
                        entry_pos: nb_entry_pos,
                        stepped_portal,
                        leg_corners,
                    },
                );
            }
        }
    }

    let (status, end_state_idx) = if let Some(goal_idx) = reached_goal_state {
        (PathStatus::Complete, goal_idx)
    } else if expansions >= query.max_expansions {
        (PathStatus::Partial, best_frontier_state)
    } else {
        let best_st = &states[best_frontier_state];
        return (
            NavPath {
                status: PathStatus::Unreachable,
                waypoints: Vec::new(),
                poly_corridor: Vec::new(),
                expansions,
            },
            Some(UnreachableReason::NoRoute {
                start_point: start_pt,
                goal_point: goal_pt,
                best_frontier_poly: best_st.poly,
                best_frontier_pos: best_st.entry_pos,
                active_obstacle_count: active_obs.len(),
            }),
        );
    };

    // Reconstruct state chain from start (`0`) to `end_state_idx`.
    let mut state_chain: Vec<usize> = Vec::new();
    let mut trace = Some(end_state_idx);
    let mut guard = 0usize;
    while let Some(s_idx) = trace {
        state_chain.push(s_idx);
        if s_idx == 0 || guard >= states.len() {
            break;
        }
        trace = states[s_idx].parent;
        guard += 1;
    }
    state_chain.reverse();

    // Build deduplicated polygon corridor, recorded sub-portals, planarity, and coplanarity flags
    // (computing each polygon's Newell normal at most once per `state_chain` entry).
    let mut corridor: Vec<u32> = Vec::with_capacity(state_chain.len());
    let mut portals: Vec<(Vec3, Vec3)> = Vec::with_capacity(state_chain.len());
    let mut has_revisited_poly = false;
    let mut chain_planar: Vec<bool> = Vec::with_capacity(state_chain.len());
    let mut corridor_ref_plane: Option<([f64; 3], [f64; 3])> = None;
    let mut has_non_coplanar_edge = false;
    let mut seen_corridor_polys: BTreeSet<u32> = BTreeSet::new();
    let mut edge_coplanar_flags: Vec<bool> = vec![true; state_chain.len()];
    let mut prev_poly_normal: Option<[f64; 3]> = None;

    for (pos_i, &s_idx) in state_chain.iter().enumerate() {
        let st = &states[s_idx];
        if corridor.last().copied() != Some(st.poly) {
            if !seen_corridor_polys.insert(st.poly) {
                has_revisited_poly = true;
            }
            corridor.push(st.poly);
        }
        let cur_poly_ref = &polys[st.poly as usize];
        let cur_normal = poly_newell_normal_f64(verts, cur_poly_ref);
        let cur_planar = poly_is_planar_given_normal(verts, cur_poly_ref, cur_normal);
        chain_planar.push(cur_planar);

        if pos_i == 0 {
            if cur_planar && let Some(rn) = cur_normal {
                let v0 = verts[cur_poly_ref.verts[0] as usize];
                corridor_ref_plane = Some(([v0.x as f64, v0.y as f64, v0.z as f64], rn));
            } else {
                has_non_coplanar_edge = true;
            }
        } else {
            let parent_poly = states[state_chain[pos_i - 1]].poly;
            if let Some(portal) = st.portal {
                portals.push(portal);
            }
            let parent_poly_ref = &polys[parent_poly as usize];
            let parent_planar = chain_planar[pos_i - 1];
            let stepped = st.entry_pos != st.step_pos;
            if let Some((ref_pt, ref_n)) = corridor_ref_plane {
                let coplanar_with_ref = ref_n[1] > 0.0
                    && ref_n[1].is_finite()
                    && cur_normal.is_some_and(|cn| {
                        poly_coplanar_with_plane_given_normal(
                            verts,
                            cur_poly_ref,
                            cn,
                            ref_pt,
                            ref_n,
                        )
                    });
                if !coplanar_with_ref {
                    has_non_coplanar_edge = true;
                }
            } else {
                has_non_coplanar_edge = true;
            }
            let edge_coplanar = parent_planar
                && prev_poly_normal.is_some_and(|pn| {
                    pn[1] > 0.0
                        && pn[1].is_finite()
                        && cur_normal.is_some_and(|cn| {
                            let pv0 = verts[parent_poly_ref.verts[0] as usize];
                            poly_coplanar_with_plane_given_normal(
                                verts,
                                cur_poly_ref,
                                cn,
                                [pv0.x as f64, pv0.y as f64, pv0.z as f64],
                                pn,
                            )
                        })
                });
            edge_coplanar_flags[pos_i] = edge_coplanar;
            if st.stepped_portal || stepped || !edge_coplanar {
                has_non_coplanar_edge = true;
            }
        }
        prev_poly_normal = cur_normal;
    }

    // For `Partial` paths on a non-start frontier polygon, advance to the frontier polygon center
    // ONLY when an unobstructed intra-polygon leg exists; otherwise stop safely at `entry_pos`.
    let mut end_pos = states[end_state_idx].entry_pos;
    let mut partial_tail: Option<(u32, Vec<Vec3>, Vec3)> = None;
    if status == PathStatus::Partial && end_state_idx != 0 {
        let f_poly = states[end_state_idx].poly;
        let center = poly_surface_center(mesh, f_poly);
        let f_local: Vec<usize> =
            poly_local_obs(mesh, active_obs, &mut local_obs_cache, f_poly).to_vec();
        if let Some((leg_corners, _)) = poly_obstacle_leg(
            mesh,
            f_poly,
            end_pos,
            center,
            &f_local,
            query.obstacles,
            query.agent_radius,
            &mut pinch_cache,
        ) {
            end_pos = center;
            partial_tail = Some((f_poly, leg_corners, center));
        }
    }

    // Try exact recorded-portal funnel string-pulling on globally coplanar simple corridors first;
    // accept it iff every pulled chord clears all active blocking obstacles. Stepped portals,
    // curved/hinged slopes, and non-planar saddle polygons bypass 3D funnel pulling because a
    // straight 3D chord across non-coplanar geometry can dip beneath an upper-deck obstacle or
    // fly above a ramp/trough obstacle while cutting through it on the walkable surface; instead,
    // `refine_state_chain_portals` refines crossing coordinates strictly along each recorded clear
    // sub-portal while verifying every intra-polygon walkable surface leg, stepped vertical riser,
    // obstacle clearance, and weighted traversal cost before `shortcut_safe_chain`.
    let mut funnel_waypoints: Option<Vec<Vec3>> = None;
    if !has_revisited_poly && !has_non_coplanar_edge && corridor.len() > 1 {
        let pulled = funnel_string_pull_with_portals(start_pt.pos, end_pos, &portals);
        let funnel_clear = pulled.first().copied() == Some(start_pt.pos)
            && pulled.last().copied() == Some(end_pos)
            && (pulled.len() >= 2 || start_pt.pos == end_pos)
            && pulled.windows(2).all(|ab| {
                !segment_blocked_by_active_obs(
                    active_obs,
                    query.obstacles,
                    ab[0],
                    ab[1],
                    query.agent_radius,
                )
            });
        if funnel_clear {
            funnel_waypoints = Some(pulled);
        }
    }

    let waypoints = if let Some(pulled) = funnel_waypoints {
        pulled
    } else {
        let mut refined_steps: Vec<(Vec3, Vec3)> = state_chain
            .iter()
            .map(|&s_idx| (states[s_idx].step_pos, states[s_idx].entry_pos))
            .collect();
        refine_state_chain_portals(
            mesh,
            &states,
            &state_chain,
            &chain_planar,
            &mut refined_steps,
            partial_tail.as_ref().map(|(_, c, p)| (c.as_slice(), *p)),
            has_revisited_poly,
            active_obs,
            &mut local_obs_cache,
            query,
        );
        let safe_chain = build_safe_chain(
            &states,
            &state_chain,
            &refined_steps,
            &edge_coplanar_flags,
            partial_tail.as_ref(),
        );
        shortcut_safe_chain(mesh, &safe_chain, active_obs, query)
    };

    (
        NavPath {
            status,
            waypoints,
            poly_corridor: corridor,
            expansions,
        },
        None,
    )
}

fn build_safe_chain(
    states: &[SearchState],
    state_chain: &[usize],
    refined_steps: &[(Vec3, Vec3)],
    edge_coplanar_flags: &[bool],
    partial_tail: Option<&(u32, Vec<Vec3>, Vec3)>,
) -> Vec<(Vec3, u32, bool)> {
    let mut safe_chain: Vec<(Vec3, u32, bool)> = Vec::with_capacity(state_chain.len() * 2 + 2);
    for (pos_i, &s_idx) in state_chain.iter().enumerate() {
        let st = &states[s_idx];
        let (step_pos, entry_pos) = refined_steps[pos_i];
        if pos_i == 0 {
            safe_chain.push((entry_pos, st.poly, false));
        } else {
            let parent_poly = states[state_chain[pos_i - 1]].poly;
            for &corner in &st.leg_corners {
                push_safe_chain_point(&mut safe_chain, corner, parent_poly, false);
            }
            let stepped = entry_pos != step_pos;
            let non_coplanar = st.stepped_portal || stepped || !edge_coplanar_flags[pos_i];
            let step_poly = if stepped { parent_poly } else { st.poly };
            push_safe_chain_point(&mut safe_chain, step_pos, step_poly, non_coplanar);
            if stepped {
                push_safe_chain_point(&mut safe_chain, entry_pos, st.poly, true);
            }
        }
    }
    if let Some((f_poly, leg_corners, center)) = partial_tail {
        for &corner in leg_corners {
            push_safe_chain_point(&mut safe_chain, corner, *f_poly, false);
        }
        push_safe_chain_point(&mut safe_chain, *center, *f_poly, false);
    }
    safe_chain
}

#[inline]
fn dist_3d_f64(a: Vec3, b: Vec3) -> f64 {
    let dx = f64::from(b.x) - f64::from(a.x);
    let dy = f64::from(b.y) - f64::from(a.y);
    let dz = f64::from(b.z) - f64::from(a.z);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn dist_sq_xz_f64(a: Vec3, b: Vec3) -> f64 {
    let dx = f64::from(b.x) - f64::from(a.x);
    let dz = f64::from(b.z) - f64::from(a.z);
    dx * dx + dz * dz
}

#[inline]
fn same_xz_f64(a: Vec3, b: Vec3) -> bool {
    dist_sq_xz_f64(a, b) <= 1e-12
}

/// Evaluates the exact walkable-surface length of segment `[a, b]` on `poly_idx` in `f64`
/// without obstacle checks (used for already-verified segments in cost comparison).
fn poly_surface_segment_len_f64(
    mesh: &NavMesh,
    poly_idx: u32,
    poly_planar: bool,
    a: Vec3,
    b: Vec3,
) -> f64 {
    if poly_planar {
        return dist_3d_f64(a, b);
    }
    let mut pts = [Vec3::ZERO; MAX_POLY_VERTS];
    let m = poly_surface_segment_points(mesh, poly_idx, false, a, b, &mut pts);
    let mut total = 0.0_f64;
    for seg in pts[..m].windows(2) {
        total += dist_3d_f64(seg[0], seg[1]);
    }
    total
}

/// Evaluates whether segment `[a, b]` traced along `poly_idx`'s true walkable surface
/// clears every obstacle in `obs_indices`, returning its `f64` surface length if clear.
#[allow(clippy::too_many_arguments)]
fn poly_surface_segment_clear_len_f64(
    mesh: &NavMesh,
    poly_idx: u32,
    poly_planar: bool,
    obstacles: &[ObstacleFootprint],
    obs_indices: &[usize],
    a: Vec3,
    b: Vec3,
    agent_radius: f32,
) -> Option<f64> {
    if poly_planar {
        return (!segment_blocked_by_obs_indices(obstacles, obs_indices, a, b, agent_radius))
            .then(|| dist_3d_f64(a, b));
    }
    let mut pts = [Vec3::ZERO; MAX_POLY_VERTS];
    let m = poly_surface_segment_points(mesh, poly_idx, false, a, b, &mut pts);
    let mut total = 0.0_f64;
    for seg in pts[..m].windows(2) {
        if segment_blocked_by_obs_indices(obstacles, obs_indices, seg[0], seg[1], agent_radius) {
            return None;
        }
        total += dist_3d_f64(seg[0], seg[1]);
    }
    Some(total)
}

#[inline]
fn canon_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canon_vec3_zero(v: Vec3) -> Vec3 {
    Vec3::new(
        canon_zero_f32(v.x),
        canon_zero_f32(v.y),
        canon_zero_f32(v.z),
    )
}

#[inline]
fn vec3_lex_le(a: Vec3, b: Vec3) -> bool {
    let a = canon_vec3_zero(a);
    let b = canon_vec3_zero(b);
    (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()) <= (b.x.to_bits(), b.y.to_bits(), b.z.to_bits())
}

#[inline]
fn lerp_portal_f64(l: Vec3, r: Vec3, u: f64) -> Vec3 {
    if !u.is_finite() || u <= 0.0 {
        return canon_vec3_zero(l);
    }
    if u >= 1.0 {
        return canon_vec3_zero(r);
    }
    let om = 1.0 - u;
    let x = if l.x == r.x {
        canon_zero_f32(l.x)
    } else {
        canon_zero_f32((f64::from(l.x) * om + f64::from(r.x) * u) as f32)
    };
    let y = if l.y == r.y {
        canon_zero_f32(l.y)
    } else {
        canon_zero_f32((f64::from(l.y) * om + f64::from(r.y) * u) as f32)
    };
    let z = if l.z == r.z {
        canon_zero_f32(l.z)
    } else {
        canon_zero_f32((f64::from(l.z) * om + f64::from(r.z) * u) as f32)
    };
    Vec3::new(x, y, z)
}

#[inline]
fn portal_entry_pos(mesh: &NavMesh, child_poly: u32, stepped_portal: bool, q_step: Vec3) -> Vec3 {
    if stepped_portal {
        let nb_poly = &mesh.polys()[child_poly as usize];
        let nb_y = dmath::clamp(
            mesh.poly_surface_y(child_poly, q_step.x, q_step.z),
            nb_poly.aabb_min.y,
            nb_poly.aabb_max.y,
        );
        if (nb_y - q_step.y).abs() > 1e-4 {
            Vec3::new(q_step.x, canon_zero_f32(nb_y), q_step.z)
        } else {
            q_step
        }
    } else {
        q_step
    }
}

#[inline]
fn portal_crossing_clear(
    active_obs: &[ActiveObstacle],
    query: &PathQuery<'_>,
    parent_local: &[usize],
    child_local: &[usize],
    q_step: Vec3,
    q_entry: Vec3,
) -> bool {
    if !parent_local.is_empty()
        && point_blocked_by_obs_indices(query.obstacles, parent_local, q_step, query.agent_radius)
    {
        return false;
    }
    if !child_local.is_empty()
        && point_blocked_by_obs_indices(query.obstacles, child_local, q_entry, query.agent_radius)
    {
        return false;
    }
    if (q_entry.y - q_step.y).abs() > 1e-4
        && segment_blocked_by_active_obs(
            active_obs,
            query.obstacles,
            q_step,
            q_entry,
            query.agent_radius,
        )
    {
        return false;
    }
    true
}

#[inline]
fn closest_param_on_segment_3d_f64(l: Vec3, r: Vec3, p: Vec3) -> f64 {
    let ex = f64::from(r.x) - f64::from(l.x);
    let ey = f64::from(r.y) - f64::from(l.y);
    let ez = f64::from(r.z) - f64::from(l.z);
    let len_sq = ex * ex + ey * ey + ez * ez;
    if len_sq <= 1e-24 {
        return 0.5;
    }
    let px = f64::from(p.x) - f64::from(l.x);
    let py = f64::from(p.y) - f64::from(l.y);
    let pz = f64::from(p.z) - f64::from(l.z);
    dmath::clamp_f64((px * ex + py * ey + pz * ez) / len_sq, 0.0, 1.0)
}

/// Computes the crossing parameter `u in [0.0, 1.0]` along portal `(l, r)` for 2D XZ segment `(a, b)`.
fn intersect_segment_portal_xz_f64(a: Vec3, b: Vec3, l: Vec3, r: Vec3) -> f64 {
    let (ax, az) = (f64::from(a.x), f64::from(a.z));
    let (bx, bz) = (f64::from(b.x), f64::from(b.z));
    let (lx, lz) = (f64::from(l.x), f64::from(l.z));
    let (rx, rz) = (f64::from(r.x), f64::from(r.z));

    let ex = rx - lx;
    let ez = rz - lz;
    let e_len_sq = ex * ex + ez * ez;
    if e_len_sq <= 1e-24 {
        return 0.5;
    }

    let a_l_sq = (ax - lx) * (ax - lx) + (az - lz) * (az - lz);
    let a_r_sq = (ax - rx) * (ax - rx) + (az - rz) * (az - rz);
    let b_l_sq = (bx - lx) * (bx - lx) + (bz - lz) * (bz - lz);
    let b_r_sq = (bx - rx) * (bx - rx) + (bz - rz) * (bz - rz);
    let snap_sq = dmath::max_f64(1e-18, e_len_sq * 1e-14);
    let touch_l = a_l_sq <= snap_sq || b_l_sq <= snap_sq;
    let touch_r = a_r_sq <= snap_sq || b_r_sq <= snap_sq;
    if touch_l && !touch_r {
        return 0.0;
    }
    if touch_r && !touch_l {
        return 1.0;
    }
    if touch_l && touch_r {
        return 0.5;
    }

    let dx = bx - ax;
    let dz = bz - az;
    let d_len_sq = dx * dx + dz * dz;
    if d_len_sq <= 1e-24 {
        let proj = ((ax - lx) * ex + (az - lz) * ez) / e_len_sq;
        return dmath::clamp_f64(proj, 0.0, 1.0);
    }

    let denom = dx * ez - dz * ex;
    let scale_sq = d_len_sq * e_len_sq;
    if denom * denom > 1e-20 * scale_sq {
        let wx = lx - ax;
        let wz = lz - az;
        let t = (wx * ez - wz * ex) / denom;
        if t.is_finite() && (-1e-6..=1.0 + 1e-6).contains(&t) {
            let u = (wx * dz - wz * dx) / denom;
            if u.is_finite() {
                return dmath::clamp_f64(u, 0.0, 1.0);
            }
        }
    }

    let mx = 0.5 * (ax + bx);
    let mz = 0.5 * (az + bz);
    let proj = ((mx - lx) * ex + (mz - lz) * ez) / e_len_sq;
    dmath::clamp_f64(proj, 0.0, 1.0)
}

/// Runs an exact `f64`/expansion 2D XZ funnel over `portals` from `start` to `end`, returning one
/// crossing parameter `u_k in [0.0, 1.0]` per portal in order.
fn funnel_portal_crossings_xz(start: Vec3, end: Vec3, portals: &[(Vec3, Vec3)]) -> Vec<f64> {
    if portals.is_empty() {
        return Vec::new();
    }

    let area = |a: Vec3, b: Vec3, c: Vec3| -> f64 {
        tri_area_xz_exact_f64(
            [f64::from(a.x), f64::from(a.z)],
            [f64::from(b.x), f64::from(b.z)],
            [f64::from(c.x), f64::from(c.z)],
        )
    };

    let mut funnel_pts: Vec<(Vec3, Option<usize>)> = Vec::with_capacity(8);
    funnel_pts.push((start, None));

    let mut apex = start;
    let mut left_chain: VecDeque<(Vec3, usize)> = VecDeque::with_capacity(16);
    let mut right_chain: VecDeque<(Vec3, usize)> = VecDeque::with_capacity(16);

    for (p_idx, (new_left, new_right)) in portals
        .iter()
        .copied()
        .enumerate()
        .chain(std::iter::once((portals.len(), (end, end))))
    {
        let is_end = p_idx == portals.len();
        let left_tip = left_chain.back().map_or(apex, |&(p, _)| p);
        if !same_xz_f64(left_tip, new_left) {
            while let Some(&(cur, _)) = left_chain.back() {
                let prev = if left_chain.len() >= 2 {
                    left_chain[left_chain.len() - 2].0
                } else {
                    apex
                };
                if area(prev, cur, new_left) <= 0.0 {
                    left_chain.pop_back();
                } else {
                    break;
                }
            }
            if left_chain.is_empty() {
                while let Some(&(r_front, r_portal)) = right_chain.front() {
                    let a = area(apex, r_front, new_left);
                    let crossed = if is_end { a < 0.0 } else { a <= 0.0 };
                    if crossed {
                        if !same_xz_f64(funnel_pts.last().expect("non-empty").0, r_front) {
                            funnel_pts.push((r_front, Some(r_portal)));
                        }
                        apex = r_front;
                        right_chain.pop_front();
                    } else {
                        break;
                    }
                }
            }
            if !is_end && !same_xz_f64(apex, new_left) {
                left_chain.push_back((new_left, p_idx));
            }
        }

        let right_tip = right_chain.back().map_or(apex, |&(p, _)| p);
        if !same_xz_f64(right_tip, new_right) {
            while let Some(&(cur, _)) = right_chain.back() {
                let prev = if right_chain.len() >= 2 {
                    right_chain[right_chain.len() - 2].0
                } else {
                    apex
                };
                if area(prev, cur, new_right) >= 0.0 {
                    right_chain.pop_back();
                } else {
                    break;
                }
            }
            if right_chain.is_empty() {
                while let Some(&(l_front, l_portal)) = left_chain.front() {
                    let a = area(apex, l_front, new_right);
                    let crossed = if is_end { a > 0.0 } else { a >= 0.0 };
                    if crossed {
                        if !same_xz_f64(funnel_pts.last().expect("non-empty").0, l_front) {
                            funnel_pts.push((l_front, Some(l_portal)));
                        }
                        apex = l_front;
                        left_chain.pop_front();
                    } else {
                        break;
                    }
                }
            }
            if !is_end && !same_xz_f64(apex, new_right) {
                right_chain.push_back((new_right, p_idx));
            }
        }
    }

    funnel_pts.push((end, None));

    let mut crossings = vec![0.5_f64; portals.len()];
    let mut next_k = 0usize;
    for seg in funnel_pts.windows(2) {
        let (a, _) = seg[0];
        let (b, opt_pb) = seg[1];
        let k_to = opt_pb.unwrap_or(portals.len());
        while next_k < k_to {
            let (l, r) = portals[next_k];
            crossings[next_k] = intersect_segment_portal_xz_f64(a, b, l, r);
            next_k += 1;
        }
        if let Some(pi) = opt_pb
            && next_k == pi
        {
            let (l, r) = portals[pi];
            crossings[pi] = if dist_sq_xz_f64(b, l) <= dist_sq_xz_f64(b, r) {
                0.0
            } else {
                1.0
            };
            next_k = pi + 1;
        }
    }
    crossings
}

#[cfg(test)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct PortalRefineStats {
    pass1_runs_skipped_unchanged: usize,
    pass1_runs_verified: usize,
    pass2_portals_skipped_optimal: usize,
    pass2_portals_golden_searched: usize,
    pass2_passes_run: usize,
}

/// Returns `true` iff the exact 3D weighted Euclidean objective
/// `F(u) = cost_a * ||q(u) - prev_pt||_2 + cost_b * ||q(u) - next_pt||_2` on the planar,
/// non-stepped portal segment `q(u) = (1 - u) * p0 + u * p1` (`u in [0, 1]`) cannot improve
/// upon `cur_cost` by more than `improve_eps` at any `u in [0, 1]` (accounting for
/// `lerp_portal_f64` per-axis `f32` quantization and `f64` rounding).
///
/// Because `F(u)` is convex on `[0, 1]`, at any differentiable `u0 in [0, 1]`,
/// `F(u) >= F(u0) + F'(u0) * (u - u0)` for all `u in [0, 1]`, so the maximum real-valued
/// decrease on `[0, 1]` is bounded above by `max(0, F'(u0) * u0, -F'(u0) * (1 - u0))`.
#[allow(clippy::too_many_arguments)]
fn planar_portal_already_optimal(
    p0: Vec3,
    p1: Vec3,
    portal_len: f64,
    prev_pt: Vec3,
    next_pt: Vec3,
    cur_step: Vec3,
    cur_la: f64,
    cur_lb: f64,
    cost_a: f64,
    cost_b: f64,
    cur_cost: f64,
    improve_eps: f64,
) -> bool {
    if !(cost_a > 0.0 && cost_b > 0.0 && cost_a.is_finite() && cost_b.is_finite()) {
        return false;
    }
    let p0x = f64::from(p0.x);
    let p0y = f64::from(p0.y);
    let p0z = f64::from(p0.z);
    let p1x = f64::from(p1.x);
    let p1y = f64::from(p1.y);
    let p1z = f64::from(p1.z);
    let ax = f64::from(prev_pt.x);
    let ay = f64::from(prev_pt.y);
    let az = f64::from(prev_pt.z);
    let bx = f64::from(next_pt.x);
    let by = f64::from(next_pt.y);
    let bz = f64::from(next_pt.z);

    let ex = p1x - p0x;
    let ey = p1y - p0y;
    let ez = p1z - p0z;
    let len_sq = ex * ex + ey * ey + ez * ez;
    if !(len_sq > 1e-24 && len_sq.is_finite()) {
        return false;
    }

    let csx = f64::from(cur_step.x);
    let csy = f64::from(cur_step.y);
    let csz = f64::from(cur_step.z);
    let u0 = dmath::clamp_f64(
        ((csx - p0x) * ex + (csy - p0y) * ey + (csz - p0z) * ez) / len_sq,
        0.0,
        1.0,
    );
    let om0 = 1.0 - u0;
    let q0x = if p0.x == p1.x {
        p0x
    } else {
        p0x * om0 + p1x * u0
    };
    let q0y = if p0.y == p1.y {
        p0y
    } else {
        p0y * om0 + p1y * u0
    };
    let q0z = if p0.z == p1.z {
        p0z
    } else {
        p0z * om0 + p1z * u0
    };

    let vax = q0x - ax;
    let vay = q0y - ay;
    let vaz = q0z - az;
    let vbx = q0x - bx;
    let vby = q0y - by;
    let vbz = q0z - bz;

    // Reuse already-computed `cur_la` / `cur_lb` when `q0 == cur_step` (zero extra `sqrt`s).
    let (r_a, r_b, f_u0) = if q0x == csx && q0y == csy && q0z == csz {
        (cur_la, cur_lb, cur_cost)
    } else {
        let ra = (vax * vax + vay * vay + vaz * vaz).sqrt();
        let rb = (vbx * vbx + vby * vby + vbz * vbz).sqrt();
        (ra, rb, ra * cost_a + rb * cost_b)
    };

    let max_p0 = dmath::max_f64(dmath::max_f64(p0x.abs(), p0y.abs()), p0z.abs());
    let max_p1 = dmath::max_f64(dmath::max_f64(p1x.abs(), p1y.abs()), p1z.abs());
    let max_a = dmath::max_f64(dmath::max_f64(ax.abs(), ay.abs()), az.abs());
    let max_b = dmath::max_f64(dmath::max_f64(bx.abs(), by.abs()), bz.abs());
    let coord_scale = dmath::max_f64(
        1.0,
        dmath::max_f64(
            dmath::max_f64(dmath::max_f64(max_p0, max_p1), dmath::max_f64(max_a, max_b)),
            portal_len,
        ),
    );

    // Stay clear of the non-differentiable kinks at `q(u0) == prev_pt` or `next_pt`.
    let min_r = 1e-6 * coord_scale;
    if !(r_a > min_r && r_b > min_r && r_a.is_finite() && r_b.is_finite()) {
        return false;
    }

    let grad = cost_a * ((vax * ex + vay * ey + vaz * ez) / r_a)
        + cost_b * ((vbx * ex + vby * ey + vbz * ez) / r_b);
    let max_real_drop = if grad > 0.0 { grad * u0 } else { (-grad) * om0 };

    // Per-axis upper bound on `||lerp_portal_f64(p0, p1, u) - q(u)||_2` over all `u in [0, 1]`.
    // Constant axes (`p0.c == p1.c`) copy verbatim with 0 rounding error in `lerp_portal_f64`;
    // varying axes round to nearest `f32` (`<= 0.5 * max(|p0.c|, |p1.c|) * f32::EPSILON` for
    // normals, `< 1e-44` for subnormals). `0.55` + `1e-30` keeps >10% margin, and L1 bounds L2.
    let q_err_x = if p0.x == p1.x {
        0.0
    } else {
        0.55 * dmath::max_f64(p0x.abs(), p1x.abs()) * f64::from(f32::EPSILON) + 1e-30
    };
    let q_err_y = if p0.y == p1.y {
        0.0
    } else {
        0.55 * dmath::max_f64(p0y.abs(), p1y.abs()) * f64::from(f32::EPSILON) + 1e-30
    };
    let q_err_z = if p0.z == p1.z {
        0.0
    } else {
        0.55 * dmath::max_f64(p0z.abs(), p1z.abs()) * f64::from(f32::EPSILON) + 1e-30
    };
    let cost_sum = cost_a + cost_b;
    let quant_cost_err = cost_sum * (q_err_x + q_err_y + q_err_z);

    // Conservative `f64` rounding slack covering `q0`, `cur_cost`, `f_u0`, `grad`, and `eval_obj`.
    let fp_err = 128.0
        * f64::EPSILON
        * (cur_cost
            + f_u0
            + cost_sum * (coord_scale + portal_len * (coord_scale / r_a + coord_scale / r_b)));

    let max_possible_gain =
        dmath::max_f64(0.0, cur_cost - f_u0) + max_real_drop + quant_cost_err + fp_err;
    max_possible_gain.is_finite() && max_possible_gain < improve_eps
}

/// Deterministically refines portal crossings in `refined_steps` strictly along each transition's
/// recorded clear sub-portal `(sub_l, sub_r)`, accepting a move only when every affected
/// intra-polygon walkable-surface leg, stepped vertical riser, obstacle clearance check, and
/// weighted traversal cost improves without violating `#265` non-coplanar / non-planar guarantees.
#[allow(clippy::too_many_arguments)]
fn refine_state_chain_portals(
    mesh: &NavMesh,
    states: &[SearchState],
    state_chain: &[usize],
    chain_planar: &[bool],
    refined_steps: &mut [(Vec3, Vec3)],
    partial_tail: Option<(&[Vec3], Vec3)>,
    has_revisited_poly: bool,
    active_obs: &[ActiveObstacle],
    local_obs_cache: &mut BTreeMap<u32, Vec<usize>>,
    query: &PathQuery<'_>,
) {
    refine_state_chain_portals_inner(
        mesh,
        states,
        state_chain,
        chain_planar,
        refined_steps,
        partial_tail,
        has_revisited_poly,
        active_obs,
        local_obs_cache,
        query,
        #[cfg(test)]
        true,
        #[cfg(test)]
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn refine_state_chain_portals_inner(
    mesh: &NavMesh,
    states: &[SearchState],
    state_chain: &[usize],
    chain_planar: &[bool],
    refined_steps: &mut [(Vec3, Vec3)],
    partial_tail: Option<(&[Vec3], Vec3)>,
    has_revisited_poly: bool,
    active_obs: &[ActiveObstacle],
    local_obs_cache: &mut BTreeMap<u32, Vec<usize>>,
    query: &PathQuery<'_>,
    #[cfg(test)] use_fast_paths: bool,
    #[cfg(test)] mut stats: Option<&mut PortalRefineStats>,
) {
    let n = state_chain.len();
    if n < 2 {
        return;
    }

    let polys = mesh.polys();

    // Populate `local_obs_cache` upfront for every polygon in `state_chain` and pre-index
    // per-step obstacle slices so Pass 1 and Pass 2 avoid repeated `BTreeMap` lookups.
    for &s_idx in state_chain {
        let _ = poly_local_obs(mesh, active_obs, local_obs_cache, states[s_idx].poly);
    }
    let chain_local_obs: Vec<&[usize]> = state_chain
        .iter()
        .map(|&s_idx| {
            local_obs_cache
                .get(&states[s_idx].poly)
                .map_or(&[][..], Vec::as_slice)
        })
        .collect();

    let is_movable_portal = |pos_i: usize| -> bool {
        if pos_i == 0 || pos_i >= n {
            return false;
        }
        if states[state_chain[pos_i]].portal.is_none() {
            return false;
        }
        pos_i + 1 < n || partial_tail.is_some()
    };

    let prev_anchor_for = |steps: &[(Vec3, Vec3)], pos_i: usize| -> Vec3 {
        let st = &states[state_chain[pos_i]];
        st.leg_corners.last().copied().unwrap_or(steps[pos_i - 1].1)
    };

    let next_anchor_for = |steps: &[(Vec3, Vec3)], pos_i: usize| -> Option<Vec3> {
        if pos_i + 1 < n {
            let next_st = &states[state_chain[pos_i + 1]];
            Some(
                next_st
                    .leg_corners
                    .first()
                    .copied()
                    .unwrap_or(steps[pos_i + 1].0),
            )
        } else {
            partial_tail.map(|(corners, center)| corners.first().copied().unwrap_or(center))
        }
    };

    // Pass 1: Global O(R) 2D XZ funnel proposal across each maximal contiguous cornerless run
    // of movable portals, followed by per-leg surface/obstacle verification (eliminates multi-quad
    // curved-ramp/rolling-terrain midpoint bowing in one pass when unobstructed).
    if !has_revisited_poly {
        let mut run_portals: Vec<(Vec3, Vec3)> = Vec::new();
        let mut cand_steps: Vec<(Vec3, Vec3)> = Vec::new();
        let mut i = 1usize;
        while i < n {
            if !is_movable_portal(i) {
                i += 1;
                continue;
            }
            let r_start = i;
            let mut r_end = i;
            while r_end + 1 < n
                && is_movable_portal(r_end + 1)
                && states[state_chain[r_end + 1]].leg_corners.is_empty()
            {
                r_end += 1;
            }
            let anchor_a = prev_anchor_for(refined_steps, r_start);
            let Some(anchor_b) = next_anchor_for(refined_steps, r_end) else {
                i = r_end + 1;
                continue;
            };

            run_portals.clear();
            for pos_k in r_start..=r_end {
                run_portals.push(states[state_chain[pos_k]].portal.expect("movable portal"));
            }
            let crossings = funnel_portal_crossings_xz(anchor_a, anchor_b, &run_portals);

            cand_steps.clear();
            let mut any_changed = false;
            for (offset, pos_k) in (r_start..=r_end).enumerate() {
                let st = &states[state_chain[pos_k]];
                let (sub_l, sub_r) = run_portals[offset];
                let q_step = lerp_portal_f64(sub_l, sub_r, crossings[offset]);
                let q_entry = portal_entry_pos(mesh, st.poly, st.stepped_portal, q_step);
                if (q_step, q_entry) != refined_steps[pos_k] {
                    any_changed = true;
                }
                cand_steps.push((q_step, q_entry));
            }

            #[cfg(test)]
            let skip_unchanged = use_fast_paths && !any_changed;
            #[cfg(not(test))]
            let skip_unchanged = !any_changed;

            if skip_unchanged {
                #[cfg(test)]
                if let Some(st_out) = stats.as_deref_mut() {
                    st_out.pass1_runs_skipped_unchanged += 1;
                }
                i = r_end + 1;
                continue;
            }

            #[cfg(test)]
            if let Some(st_out) = stats.as_deref_mut() {
                st_out.pass1_runs_verified += 1;
            }

            let mut all_valid = true;
            let mut orig_cost = 0.0_f64;
            let mut cand_cost = 0.0_f64;
            let mut prev_orig = anchor_a;
            let mut prev_cand = anchor_a;

            for (offset, pos_k) in (r_start..=r_end).enumerate() {
                let parent_poly = states[state_chain[pos_k - 1]].poly;
                let parent_planar = chain_planar[pos_k - 1];
                let parent_cost = f64::from(polys[parent_poly as usize].cost_mul);
                let parent_local = chain_local_obs[pos_k - 1];
                let child_local = chain_local_obs[pos_k];

                let (orig_step, orig_entry) = refined_steps[pos_k];
                let orig_leg = poly_surface_segment_len_f64(
                    mesh,
                    parent_poly,
                    parent_planar,
                    prev_orig,
                    orig_step,
                );
                let orig_riser = (f64::from(orig_entry.y) - f64::from(orig_step.y)).abs();
                orig_cost += (orig_leg + orig_riser) * parent_cost;
                prev_orig = orig_entry;

                let (q_step, q_entry) = cand_steps[offset];
                if !portal_crossing_clear(
                    active_obs,
                    query,
                    parent_local,
                    child_local,
                    q_step,
                    q_entry,
                ) {
                    all_valid = false;
                    break;
                }
                let Some(cand_leg) = poly_surface_segment_clear_len_f64(
                    mesh,
                    parent_poly,
                    parent_planar,
                    query.obstacles,
                    parent_local,
                    prev_cand,
                    q_step,
                    query.agent_radius,
                ) else {
                    all_valid = false;
                    break;
                };
                let cand_riser = (f64::from(q_entry.y) - f64::from(q_step.y)).abs();
                cand_cost += (cand_leg + cand_riser) * parent_cost;
                prev_cand = q_entry;
            }

            if all_valid {
                let last_poly = states[state_chain[r_end]].poly;
                let last_planar = chain_planar[r_end];
                let last_cost = f64::from(polys[last_poly as usize].cost_mul);
                let last_local = chain_local_obs[r_end];
                orig_cost +=
                    poly_surface_segment_len_f64(mesh, last_poly, last_planar, prev_orig, anchor_b)
                        * last_cost;
                if let Some(cand_tail_leg) = poly_surface_segment_clear_len_f64(
                    mesh,
                    last_poly,
                    last_planar,
                    query.obstacles,
                    last_local,
                    prev_cand,
                    anchor_b,
                    query.agent_radius,
                ) {
                    cand_cost += cand_tail_leg * last_cost;
                    let improve_eps = 1e-6 * dmath::max_f64(1.0, orig_cost);
                    if cand_cost + improve_eps < orig_cost {
                        for (offset, pos_k) in (r_start..=r_end).enumerate() {
                            refined_steps[pos_k] = cand_steps[offset];
                        }
                    }
                }
            }

            i = r_end + 1;
        }
    }

    // Pass 2: Up to two alternating Gauss–Seidel local passes minimizing exact 3D weighted
    // walkable-surface cost (handles heterogeneous `cost_mul` refraction, steep 3D slopes,
    // non-planar saddles, revisited polygons, and obstacle-adjacent bisection backoff whenever
    // the unconstrained optimum is blocked).
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    const INV_PHI2: f64 = 0.381_966_011_250_105_1;

    let pass_count = if n <= 2 { 1 } else { 2 };
    for pass in 0..pass_count {
        #[cfg(test)]
        if let Some(st_out) = stats.as_deref_mut() {
            st_out.pass2_passes_run += 1;
        }
        let mut pass_changed = false;
        let mut idx = if pass == 0 { 1 } else { n - 1 };
        loop {
            if is_movable_portal(idx)
                && let Some(next_pt) = next_anchor_for(refined_steps, idx)
            {
                let st = &states[state_chain[idx]];
                let (sub_l, sub_r) = st.portal.expect("movable portal");
                let portal_len = dist_3d_f64(sub_l, sub_r);
                if portal_len > 1e-6 {
                    // Canonicalize portal endpoint order so exact golden-section tie-breaks match
                    // bit-for-bit across forward and reversed queries.
                    let (p0, p1) = if vec3_lex_le(sub_l, sub_r) {
                        (sub_l, sub_r)
                    } else {
                        (sub_r, sub_l)
                    };
                    let prev_pt = prev_anchor_for(refined_steps, idx);
                    let parent_poly = states[state_chain[idx - 1]].poly;
                    let child_poly = st.poly;
                    let parent_planar = chain_planar[idx - 1];
                    let child_planar = chain_planar[idx];
                    let cost_a = f64::from(polys[parent_poly as usize].cost_mul);
                    let cost_b = f64::from(polys[child_poly as usize].cost_mul);
                    let parent_local = chain_local_obs[idx - 1];
                    let child_local = chain_local_obs[idx];

                    let (cur_step, cur_entry) = refined_steps[idx];
                    let cur_la = poly_surface_segment_len_f64(
                        mesh,
                        parent_poly,
                        parent_planar,
                        prev_pt,
                        cur_step,
                    );
                    let cur_riser = (f64::from(cur_entry.y) - f64::from(cur_step.y)).abs();
                    let cur_lb = poly_surface_segment_len_f64(
                        mesh,
                        child_poly,
                        child_planar,
                        cur_entry,
                        next_pt,
                    );
                    let cur_cost = (cur_la + cur_riser) * cost_a + cur_lb * cost_b;
                    let improve_eps = 1e-6 * dmath::max_f64(1.0, cur_cost);

                    let skip_optimal = {
                        #[cfg(test)]
                        let enabled = use_fast_paths;
                        #[cfg(not(test))]
                        let enabled = true;
                        enabled
                            && parent_planar
                            && child_planar
                            && !st.stepped_portal
                            && cur_entry == cur_step
                            && planar_portal_already_optimal(
                                p0,
                                p1,
                                portal_len,
                                prev_pt,
                                next_pt,
                                cur_step,
                                cur_la,
                                cur_lb,
                                cost_a,
                                cost_b,
                                cur_cost,
                                improve_eps,
                            )
                    };

                    if skip_optimal {
                        #[cfg(test)]
                        if let Some(st_out) = stats.as_deref_mut() {
                            st_out.pass2_portals_skipped_optimal += 1;
                        }
                    } else {
                        #[cfg(test)]
                        if let Some(st_out) = stats.as_deref_mut() {
                            st_out.pass2_portals_golden_searched += 1;
                        }
                        let eval_obj = |u: f64| -> f64 {
                            let qs = lerp_portal_f64(p0, p1, u);
                            let qe = portal_entry_pos(mesh, child_poly, st.stepped_portal, qs);
                            let la = poly_surface_segment_len_f64(
                                mesh,
                                parent_poly,
                                parent_planar,
                                prev_pt,
                                qs,
                            );
                            let riser = (f64::from(qe.y) - f64::from(qs.y)).abs();
                            let lb = poly_surface_segment_len_f64(
                                mesh,
                                child_poly,
                                child_planar,
                                qe,
                                next_pt,
                            );
                            (la + riser) * cost_a + lb * cost_b
                        };

                        // 34-step golden-section search on [0, 1] (bracket width <= 8e-8).
                        let mut lo = 0.0_f64;
                        let mut hi = 1.0_f64;
                        let mut m1 = lo + INV_PHI2 * (hi - lo);
                        let mut m2 = lo + INV_PHI * (hi - lo);
                        let mut f1 = eval_obj(m1);
                        let mut f2 = eval_obj(m2);
                        for _ in 0..34 {
                            if f1 <= f2 {
                                hi = m2;
                                m2 = m1;
                                f2 = f1;
                                m1 = lo + INV_PHI2 * (hi - lo);
                                f1 = eval_obj(m1);
                            } else {
                                lo = m1;
                                m1 = m2;
                                f1 = f2;
                                m2 = lo + INV_PHI * (hi - lo);
                                f2 = eval_obj(m2);
                            }
                        }
                        let u_gs = 0.5 * (lo + hi);
                        let u_xz = intersect_segment_portal_xz_f64(prev_pt, next_pt, p0, p1);
                        let mut u_opt = u_gs;
                        let mut f_opt = eval_obj(u_gs);
                        for u_cand in [u_xz, 0.0_f64, 1.0_f64] {
                            let fc = eval_obj(u_cand);
                            if fc < f_opt {
                                f_opt = fc;
                                u_opt = u_cand;
                            }
                        }

                        let try_cand = |u: f64| -> Option<(Vec3, Vec3, f64)> {
                            let qs = lerp_portal_f64(p0, p1, u);
                            let qe = portal_entry_pos(mesh, child_poly, st.stepped_portal, qs);
                            if !portal_crossing_clear(
                                active_obs,
                                query,
                                parent_local,
                                child_local,
                                qs,
                                qe,
                            ) {
                                return None;
                            }
                            let la = poly_surface_segment_clear_len_f64(
                                mesh,
                                parent_poly,
                                parent_planar,
                                query.obstacles,
                                parent_local,
                                prev_pt,
                                qs,
                                query.agent_radius,
                            )?;
                            let lb = poly_surface_segment_clear_len_f64(
                                mesh,
                                child_poly,
                                child_planar,
                                query.obstacles,
                                child_local,
                                qe,
                                next_pt,
                                query.agent_radius,
                            )?;
                            let riser = (f64::from(qe.y) - f64::from(qs.y)).abs();
                            let cost = (la + riser) * cost_a + lb * cost_b;
                            Some((qs, qe, cost))
                        };

                        match try_cand(u_opt) {
                            Some((qs, qe, cost)) => {
                                if cost + improve_eps < cur_cost {
                                    refined_steps[idx] = (qs, qe);
                                    pass_changed = true;
                                }
                            }
                            None if f_opt + improve_eps < cur_cost => {
                                // Optimal crossing was blocked by an obstacle; bisect deterministically
                                // from the known-clear current parameter toward `u_opt`.
                                let u_cur = closest_param_on_segment_3d_f64(p0, p1, cur_step);
                                let mut b_lo = u_cur;
                                let mut b_hi = u_opt;
                                let mut best: Option<(Vec3, Vec3, f64)> = None;
                                for _ in 0..5 {
                                    let mid = 0.5 * (b_lo + b_hi);
                                    if let Some((qs, qe, cost)) = try_cand(mid) {
                                        let beats = match best {
                                            None => cost + improve_eps < cur_cost,
                                            Some((_, _, best_cost)) => cost < best_cost,
                                        };
                                        if beats {
                                            best = Some((qs, qe, cost));
                                        }
                                        b_lo = mid;
                                    } else {
                                        b_hi = mid;
                                    }
                                }
                                if let Some((qs, qe, _)) = best {
                                    refined_steps[idx] = (qs, qe);
                                    pass_changed = true;
                                }
                            }
                            None => {}
                        }
                    }
                }
            }

            if pass == 0 {
                if idx + 1 >= n {
                    break;
                }
                idx += 1;
            } else {
                if idx <= 1 {
                    break;
                }
                idx -= 1;
            }
        }
        #[cfg(test)]
        let break_unchanged = use_fast_paths && !pass_changed;
        #[cfg(not(test))]
        let break_unchanged = !pass_changed;
        if break_unchanged {
            break;
        }
    }
}

struct RelaxTransition {
    key: (u32, u8, u8),
    tentative_g: f32,
    h_score: f32,
    parent: usize,
    portal: Option<(Vec3, Vec3)>,
    step_pos: Vec3,
    entry_pos: Vec3,
    stepped_portal: bool,
    leg_corners: Vec<Vec3>,
}

fn relax_search_state(
    states: &mut Vec<SearchState>,
    state_map: &mut BTreeMap<(u32, u8, u8), usize>,
    open: &mut BinaryHeap<OpenState>,
    tr: RelaxTransition,
) {
    let (poly, entry_edge, gap_idx) = tr.key;
    let state_idx = match state_map.get(&tr.key).copied() {
        Some(idx) => {
            if states[idx].closed || tr.tentative_g >= states[idx].g_score {
                return;
            }
            idx
        }
        None => {
            let idx = states.len();
            states.push(SearchState {
                poly,
                entry_edge,
                gap_idx,
                g_score: f32::INFINITY,
                parent: None,
                portal: None,
                step_pos: tr.step_pos,
                entry_pos: tr.entry_pos,
                stepped_portal: tr.stepped_portal,
                leg_corners: Vec::new(),
                closed: false,
            });
            state_map.insert(tr.key, idx);
            idx
        }
    };
    let st = &mut states[state_idx];
    st.g_score = tr.tentative_g;
    st.parent = Some(tr.parent);
    st.portal = tr.portal;
    st.step_pos = tr.step_pos;
    st.entry_pos = tr.entry_pos;
    st.stepped_portal = tr.stepped_portal;
    st.leg_corners = tr.leg_corners;
    open.push(OpenState {
        f_ord: f32_total_order_key(tr.tentative_g + tr.h_score),
        g_ord: f32_total_order_key(tr.tentative_g),
        poly,
        entry_edge,
        gap_idx,
        state_idx: state_idx as u32,
    });
}

#[inline]
fn push_safe_chain_point(
    chain: &mut Vec<(Vec3, u32, bool)>,
    pt: Vec3,
    poly: u32,
    is_step_boundary: bool,
) {
    if let Some(last) = chain.last_mut()
        && last.0 == pt
    {
        // Preserve the outgoing polygon ownership and step-boundary status when points coincide.
        last.1 = poly;
        last.2 |= is_step_boundary;
        return;
    }
    chain.push((pt, poly, is_step_boundary));
}

/// Checks whether straight segment `[a, b]` stays strictly inside globally coplanar allowed
/// corridor polygons (Cyrus–Beck polygon walk constrained to `allowed_slice`) and arrives at `b`
/// on an expected polygon.
fn raycast_in_allowed_polys(
    mesh: &NavMesh,
    a: Vec3,
    start_poly: u32,
    b: Vec3,
    allowed_slice: &[(Vec3, u32, bool)],
    end_polys: [u32; 2],
    area_mask: u32,
) -> bool {
    let polys = mesh.polys();
    let verts = mesh.vertices();
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let disp_len = (dx * dx + dz * dz).sqrt();
    if disp_len <= 1e-6 {
        return true;
    }
    let start_poly_ref = &polys[start_poly as usize];
    if !poly_is_planar(verts, start_poly_ref) {
        return false;
    }
    let Some(start_plane_n) = poly_newell_normal_f64(verts, start_poly_ref) else {
        return false;
    };
    let sv0 = verts[start_poly_ref.verts[0] as usize];
    let start_plane_pt = [sv0.x as f64, sv0.y as f64, sv0.z as f64];

    let mut cur_poly = start_poly;
    let mut prev_poly: Option<u32> = None;
    let mut t_cur = 0.0_f32;
    let max_steps = allowed_slice.len() + 2;
    let arrive_eps = dmath::max(2.0 * f32::EPSILON, dmath::min(1e-6, 1e-4 / disp_len));

    for _ in 0..max_steps {
        let poly = &polys[cur_poly as usize];
        let n = poly.verts.len();
        let mut best_exit: Option<(f32, f32, bool, usize)> = None;
        for ei in 0..n {
            let va = verts[poly.verts[ei] as usize];
            let vb = verts[poly.verts[(ei + 1) % n] as usize];
            let ex = vb.x - va.x;
            let ez = vb.z - va.z;
            let e_len_sq = ex * ex + ez * ez;
            let Some(out_n) = try_normalize_xz(Vec3::new(-ez, 0.0, ex)) else {
                continue;
            };
            let denom = out_n.x * dx + out_n.z * dz;
            if denom <= 1e-6 * disp_len {
                continue;
            }
            let num = (va.x - a.x) * out_n.x + (va.z - a.z) * out_n.z;
            let t = num / denom;
            let t_clamped = dmath::clamp(t, t_cur, 1.0 + 1e-5);
            let ix = a.x + dx * t_clamped;
            let iz = a.z + dz * t_clamped;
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
                let nb_poly = &polys[nb as usize];
                if (nb_poly.area_mask & area_mask) == 0
                    || Some(nb) == prev_poly
                    || (nb != end_polys[0]
                        && nb != end_polys[1]
                        && !allowed_slice.iter().any(|&(_, p, _)| p == nb))
                {
                    return false;
                }
                // Only shortcut across contiguous polygons globally coplanar with `start_poly` so
                // a shortcut can never jump a stepped seam, curved ramp, shallow hinge, or saddle.
                if !poly_coplanar_with_plane(verts, nb_poly, start_plane_pt, start_plane_n) {
                    return false;
                }
                let nb_ya = dmath::clamp(
                    mesh.poly_surface_y(nb, va.x, va.z),
                    nb_poly.aabb_min.y,
                    nb_poly.aabb_max.y,
                );
                let nb_yb = dmath::clamp(
                    mesh.poly_surface_y(nb, vb.x, vb.z),
                    nb_poly.aabb_min.y,
                    nb_poly.aabb_max.y,
                );
                (nb_ya - va.y).abs() <= 1e-4 && (nb_yb - vb.y).abs() <= 1e-4
            });
            let is_better = match best_exit {
                None => true,
                Some((bt, berr, bpass, _)) => {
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
                best_exit = Some((t_clamped, seg_err, passable, ei));
            }
        }

        let arrived = match best_exit {
            None => true,
            Some((t_exit, _, _, _)) => t_exit >= 1.0 - arrive_eps,
        };
        if arrived {
            if (cur_poly != end_polys[0] && cur_poly != end_polys[1])
                || !mesh.point_in_poly_xz(cur_poly, b.x, b.z)
            {
                return false;
            }
            let y = mesh.poly_surface_y(cur_poly, b.x, b.z);
            let hit_pt = Vec3::new(b.x, y, b.z);
            return vec3_len_sq(hit_pt - b) <= 1e-6;
        }

        let Some((t_exit, _, passable, exit_edge)) = best_exit else {
            return false;
        };
        if !passable {
            return false;
        }
        let Some(nb) = poly.neighbors[exit_edge] else {
            return false;
        };
        prev_poly = Some(cur_poly);
        cur_poly = nb;
        t_cur = dmath::max(t_cur, t_exit);
    }

    false
}

/// Applies bounded greedy shortcutting (`window <= SHORTCUT_WINDOW`) to a verified obstacle-free
/// polyline while preserving corridor containment, vertical terrain inflections, non-planar
/// polygon creases, stepped portal transitions, area traversal cost weights, and obstacle
/// clearance.
fn shortcut_safe_chain(
    mesh: &NavMesh,
    chain: &[(Vec3, u32, bool)],
    active_obs: &[ActiveObstacle],
    query: &PathQuery<'_>,
) -> Vec<Vec3> {
    shortcut_safe_chain_inner(
        mesh,
        chain,
        active_obs,
        query,
        #[cfg(test)]
        true,
    )
}

fn shortcut_safe_chain_inner(
    mesh: &NavMesh,
    chain: &[(Vec3, u32, bool)],
    active_obs: &[ActiveObstacle],
    query: &PathQuery<'_>,
    #[cfg(test)] use_fast_clamp: bool,
) -> Vec<Vec3> {
    let n = chain.len();
    if n <= 2 {
        let mut out = Vec::with_capacity(n);
        for &(pt, _, _) in chain {
            if out.last().copied() != Some(pt) {
                out.push(pt);
            }
        }
        return out;
    }

    let polys = mesh.polys();
    let verts = mesh.vertices();
    let mut out = Vec::with_capacity(n);
    out.push(chain[0].0);

    let mut i = 0usize;
    while i + 1 < n {
        let a = chain[i].0;
        let poly_a = chain[i].1;
        let base_cost = polys[poly_a as usize].cost_mul;
        // Any intermediate vertex `k in (i + 1)..j` with `is_step_boundary` or a different
        // traversal cost disqualifies every shortcut `j > k`; clamp `max_j` upfront so
        // non-coplanar hinges skip both `poly_is_planar` and the candidate window in O(1).
        let mut max_j = (n - 1).min(i.saturating_add(SHORTCUT_WINDOW));
        #[cfg(test)]
        let do_clamp = use_fast_clamp;
        #[cfg(not(test))]
        let do_clamp = true;
        if do_clamp {
            for (offset, item) in chain[(i + 1)..max_j].iter().enumerate() {
                if item.2 || (polys[item.1 as usize].cost_mul - base_cost).abs() > 1e-5 {
                    max_j = i + 1 + offset;
                    break;
                }
            }
        }
        let mut chosen = i + 1;

        if max_j >= i + 2 && poly_is_planar(verts, &polys[poly_a as usize]) {
            for j in ((i + 2)..=max_j).rev() {
                let b = chain[j].0;
                let ab_xz_sq = dist_sq_xz(a, b);
                if ab_xz_sq <= 1e-10 {
                    continue;
                }
                // Keep coplanar Y across all skipped vertices so shortcuts never shave off
                // elevation inflections (step boundaries and cost changes were bounded by `max_j`
                // when `do_clamp` is active).
                let mut y_ok = true;
                for item in &chain[(i + 1)..j] {
                    if !do_clamp
                        && (item.2 || (polys[item.1 as usize].cost_mul - base_cost).abs() > 1e-5)
                    {
                        y_ok = false;
                        break;
                    }
                    let pk = item.0;
                    let t = dmath::clamp(
                        ((pk.x - a.x) * (b.x - a.x) + (pk.z - a.z) * (b.z - a.z)) / ab_xz_sq,
                        0.0,
                        1.0,
                    );
                    let y_line = a.y + (b.y - a.y) * t;
                    if (pk.y - y_line).abs() > 1e-3 {
                        y_ok = false;
                        break;
                    }
                }
                if !y_ok {
                    continue;
                }
                if segment_blocked_by_active_obs(
                    active_obs,
                    query.obstacles,
                    a,
                    b,
                    query.agent_radius,
                ) {
                    continue;
                }
                let end_poly_b = if (polys[chain[j].1 as usize].cost_mul - base_cost).abs() <= 1e-5
                {
                    chain[j].1
                } else {
                    chain[j - 1].1
                };
                let same_poly = chain[i..=j].iter().all(|&(_, p, _)| p == poly_a);
                let surface_ok = same_poly
                    || raycast_in_allowed_polys(
                        mesh,
                        a,
                        poly_a,
                        b,
                        &chain[i..j],
                        [chain[j - 1].1, end_poly_b],
                        query.area_mask,
                    );
                if surface_ok {
                    chosen = j;
                    break;
                }
            }
        }

        let next_pt = chain[chosen].0;
        if out.last().copied() != Some(next_pt) {
            out.push(next_pt);
        }
        i = chosen;
    }

    out
}

/// Exact deterministic `O(N)` Lee–Preparata double-ended funnel string-pulling algorithm
/// over a precomputed sequence of `(left, right)` corridor portals.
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
/// `O(portals.len())` time with zero truncation and zero wall shortcuts.
fn funnel_string_pull_with_portals(
    start: Vec3,
    end: Vec3,
    corridor_portals: &[(Vec3, Vec3)],
) -> Vec<Vec3> {
    if corridor_portals.is_empty() {
        let mut out = vec![start];
        if vec3_len_sq(end - start) > 1e-8 {
            out.push(end);
        }
        return out;
    }

    const AREA_EPS: f32 = 1e-6;

    let mut out: Vec<Vec3> = Vec::with_capacity(8);
    out.push(start);

    let mut apex = start;
    let mut left_chain: VecDeque<Vec3> = VecDeque::with_capacity(16);
    let mut right_chain: VecDeque<Vec3> = VecDeque::with_capacity(16);

    for &(new_left, new_right) in corridor_portals.iter().chain(std::iter::once(&(end, end))) {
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

#[cfg(test)]
mod tests {
    use super::{
        EXP_CAP, Exp, Segment2dExp, exact_exp_open_aabb_interval, exact_exp_open_disk_interval,
        orient2d_sign, round_interval_outward_f32, scale_by_pow2,
    };

    fn seg_from_f64(p: [f64; 2], q: [f64; 2]) -> Segment2dExp {
        Segment2dExp {
            px: Exp::from_scalar(p[0]),
            pz: Exp::from_scalar(p[1]),
            qx: Exp::from_scalar(q[0]),
            qz: Exp::from_scalar(q[1]),
            vx: Exp::from_two_sum(q[0], -p[0]),
            vz: Exp::from_two_sum(q[1], -p[1]),
        }
    }

    #[test]
    fn round_interval_outward_f32_encloses_and_strictly_orders_edge_cases() {
        for (t0, t1) in [
            (0.0, 0.0),
            (-0.0, -0.0),
            (0.0, -0.0),
            (1.0, 1.0),
            (0.5, 0.5),
            (0.0, 1e-46),
            (1e-46, 1e-46),
            (1.0 - 1e-46, 1.0 - 1e-46),
            (1.0 - f64::EPSILON, 1.0),
            (0.5 - 1e-17, 0.5 + 1e-17),
        ] {
            let (lo, hi) = round_interval_outward_f32(t0, t1);
            assert!(
                0.0 <= lo
                    && lo < hi
                    && hi <= 1.0
                    && (lo as f64) <= t0
                    && (hi as f64) >= t1
                    && !lo.is_sign_negative()
                    && !hi.is_sign_negative(),
                "failed for ({t0}, {t1}) -> ({lo}, {hi})"
            );
        }
        assert_eq!(
            round_interval_outward_f32(0.0, 0.0),
            (0.0, 0.0_f32.next_up())
        );
        let neg_zero = round_interval_outward_f32(-0.0, -0.0);
        assert_eq!(neg_zero.0.to_bits(), 0.0_f32.to_bits());
        assert_eq!(neg_zero.1.to_bits(), 0.0_f32.next_up().to_bits());
        let mixed_zero = round_interval_outward_f32(0.0, -0.0);
        assert_eq!(mixed_zero.0.to_bits(), 0.0_f32.to_bits());
        assert_eq!(mixed_zero.1.to_bits(), 0.0_f32.next_up().to_bits());
        assert_eq!(
            round_interval_outward_f32(1.0, 1.0),
            (1.0_f32.next_down(), 1.0)
        );
        assert_eq!(
            round_interval_outward_f32(0.5, 0.5),
            (0.5_f32.next_down(), 0.5_f32.next_up())
        );
        assert_eq!(
            round_interval_outward_f32(0.0, 1e-46),
            (0.0, 0.0_f32.next_up())
        );
    }

    #[test]
    fn exp_compress_and_exact_predicates_eliminate_cancellation_and_asymmetry() {
        // Stress `Exp::add_scalar` + `Exp::compress` with 200 wide-range canceling terms.
        let mut wide = Exp::zero();
        for k in 0..100 {
            let e = -800 + k * 16;
            let v = scale_by_pow2(1.0, e);
            wide.add_scalar(v);
        }
        wide.add_scalar(scale_by_pow2(1.0, -900));
        for k in 0..100 {
            let e = -800 + k * 16;
            let v = scale_by_pow2(1.0, e);
            wide.add_scalar(-v);
        }
        wide.compress();
        const {
            assert!(41 < EXP_CAP);
        }
        assert!(wide.len <= 41);
        assert_eq!(wide.sign(), 1);
        assert_eq!(wide.approx(), scale_by_pow2(1.0, -900));

        // Exact `orient2d_sign` on Pass 10 P2-2 flat-polygon half-plane counterexample.
        let p_m38 = scale_by_pow2(1.0, -38);
        assert_eq!(
            orient2d_sign([65_536.0, 65_536.0], [0.0, p_m38], [32_768.0, 32_768.0]),
            1
        );

        // Pass 8 P1 #1: cross-axis corner grazing near `t ≈ 3 / 90_112` (both `va > 0` and `va < 0`).
        let eps = 4.0_f64 - (4.0_f64 - 1e-12_f64);
        let t_x = (3.0 - eps) / (90_112.0 - eps);
        let t_z = 3.0 / 90_112.0;
        for (p, q) in [
            ([4.0 - 1e-12, -2.0], [-90_108.0, 90_110.0]),
            ([-4.0 + 1e-12, 2.0], [90_108.0, -90_110.0]),
        ] {
            let seg = seg_from_f64(p, q);
            let (lo, hi) = exact_exp_open_aabb_interval(&seg, [1.0, 1.0], [0.0, 0.0])
                .expect("strict corner crossing near t ~ 3/90112 must not return None");
            assert!(
                lo <= hi && (lo - t_x).abs() <= 1e-19 && (hi - t_z).abs() <= 1e-19,
                "expected [{t_x}, {t_z}], got [{lo}, {hi}]"
            );
        }

        // Pass 8 P1 #1 (2): single-axis `pa_under && qa_in` precision without `1.0 - ...` cancellation.
        let p_near = (-1000.0_f64).next_down();
        let seg_near = seg_from_f64([p_near, 0.0], [1000.0, 0.0]);
        let (lo, hi) = exact_exp_open_aabb_interval(&seg_near, [1000.0, 1.0], [0.0, 0.0])
            .expect("entry just below -1000 must intersect");
        let expected_lo = (-1000.0_f64 - p_near) / (1000.0_f64 - p_near);
        assert!(
            lo > 0.0 && hi == 1.0 && (lo - expected_lo).abs() <= 1e-30,
            "expected lo={expected_lo:e}, got ({lo:e}, {hi})"
        );

        // Pass 8 P2 #1: RHS small-term absorption in open-AABB SAT.
        assert!(
            exact_exp_open_aabb_interval(
                &seg_from_f64([-1e17, 2.0], [1e17, 0.0]),
                [1.0, 1.0],
                [0.0, 0.0]
            )
            .is_some()
        );
        assert!(
            exact_exp_open_aabb_interval(
                &seg_from_f64([-100_000.0, 2.0], [100_000.0, 0.0]),
                [1e-11, 1.0],
                [0.0, 0.0]
            )
            .is_some()
        );

        // Pass 9 P0 #1: exact open-AABB SAT eliminates LHS `p × q` rounding false negatives & positives.
        let p52 = (1_u64 << 52) as f64;
        let m3p51 = -3.0 * ((1_u64 << 51) as f64);
        assert!(
            exact_exp_open_aabb_interval(
                &seg_from_f64([p52, p52 + 1.0], [m3p51, m3p51 + 1.0]),
                [0.5625, 0.5625],
                [0.0, 0.0],
            )
            .is_some()
        );
        let p_m36 = 1.0 / ((1_u64 << 36) as f64);
        let p_m37 = 1.0 / ((1_u64 << 37) as f64);
        let h_m40 = 9.0 / ((1_u64 << 40) as f64);
        assert!(
            exact_exp_open_aabb_interval(
                &seg_from_f64([65_536.0, 65_536.0 + p_m36], [-81_920.0, -81_920.0 + p_m36]),
                [p_m37, p_m37],
                [0.0, 0.0],
            )
            .is_none()
        );
        assert!(
            exact_exp_open_aabb_interval(
                &seg_from_f64([65_536.0, 65_536.0 + p_m36], [-98_304.0, -98_304.0 + p_m36]),
                [h_m40, h_m40],
                [0.0, 0.0],
            )
            .is_some()
        );

        // Pass 10 P0-2 & P0-3: exact open-disk crossing with sub-ULP `p - c` offset and
        // symmetric `proj_p`/`proj_q` endpoints plus extreme `2^127` vs `2^-149` dynamic range.
        let p_m39 = scale_by_pow2(1.0, -39);
        let p_m40 = scale_by_pow2(1.0, -40);
        let seg_diag = seg_from_f64([65_536.0, 65_536.0], [-65_536.0, -65_536.0]);
        assert!(
            exact_exp_open_disk_interval(&seg_diag, [0.0, 3.0 * p_m38], [9.0 * p_m40, 0.0])
                .is_some()
        );
        assert!(exact_exp_open_disk_interval(&seg_diag, [0.0, p_m38], [p_m39, 0.0]).is_none());

        let seg_fwd = seg_from_f64([65_536.0, 65_536.0], [0.0, 0.0]);
        let seg_rev = seg_from_f64([0.0, 0.0], [65_536.0, 65_536.0]);
        let iv_fwd = exact_exp_open_disk_interval(&seg_fwd, [0.0, p_m38], [p_m38, 0.0])
            .expect("P0-3 forward crossing must block");
        let iv_rev = exact_exp_open_disk_interval(&seg_rev, [0.0, p_m38], [p_m38, 0.0])
            .expect("P0-3 reverse crossing must block");
        assert!((iv_fwd.0 - (1.0 - iv_rev.1)).abs() <= 1e-16 && iv_fwd.1 == 1.0 && iv_rev.0 == 0.0);

        // Extreme `2^127` vs `f32::MIN_SUBNORMAL` (`2^-149`) disk crossing (independent scaling).
        let big_x = scale_by_pow2(1.0, 127);
        let tiny = scale_by_pow2(1.0, -149);
        let seg_tiny = seg_from_f64([big_x, tiny], [big_x, -tiny]);
        assert_eq!(
            exact_exp_open_disk_interval(&seg_tiny, [big_x, 0.0], [tiny, 0.0]),
            Some((0.0, 1.0))
        );

        // `scale_by_pow2` boundary exponents across all `i32` (Pass 11 P2 #1).
        for exp in 1021..=1023 {
            assert_eq!(
                scale_by_pow2(1.0, exp),
                f64::from_bits(((1023 + exp) as u64) << 52)
            );
        }
        assert_eq!(
            scale_by_pow2(scale_by_pow2(1.0, -100), 1021),
            scale_by_pow2(1.0, 921)
        );
        assert_eq!(
            scale_by_pow2(scale_by_pow2(1.0, 100), -1075),
            scale_by_pow2(1.0, -975)
        );
        assert!(scale_by_pow2(1.0, i32::MAX).is_infinite());
        assert_eq!(scale_by_pow2(1.0, i32::MIN), 0.0);

        // Pass 11 P1 #1 extreme subnormal-plus-huge mixes: panic-free, NaN-free, symmetric.
        use super::{ObstacleFootprint, ObstacleShape};
        use scrim_math::glam::{Quat, Vec3};
        let p127 = f32::from_bits(0x7F00_0000);
        let p125 = f32::from_bits(0x7E00_0000);
        let ce1_cyl = ObstacleFootprint::from_pose(
            Vec3::new(-f32::from_bits(2), 0.0, -p127),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(p127, 1.0, p127),
            true,
        );
        let ce1_b = Vec3::new(p125, 0.0, -f32::from_bits(1));
        assert!(
            ce1_cyl
                .blocked_interval_on_segment(Vec3::ZERO, ce1_b, 0.0)
                .is_none()
        );
        assert!(
            ce1_cyl
                .blocked_interval_on_segment(ce1_b, Vec3::ZERO, 0.0)
                .is_none()
        );

        let ce2_cyl = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, -p127),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(p127, 1.0, p127),
            true,
        );
        let ce2_a = Vec3::new(-p127, 0.0, f32::from_bits(1));
        let ce2_b = Vec3::new(p127, 0.0, 0.0);
        assert!(
            ce2_cyl
                .blocked_interval_on_segment(ce2_a, ce2_b, f32::from_bits(1))
                .is_some()
        );
        assert!(
            ce2_cyl
                .blocked_interval_on_segment(ce2_b, ce2_a, f32::from_bits(1))
                .is_some()
        );

        let ce3_box = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::from_xyzw(0.0, f32::from_bits(1), 0.0, 1.0),
            ObstacleShape::Box,
            Vec3::new(0.0, 1.0, 0.0),
            true,
        );
        let ce3_a = Vec3::new(f32::from_bits(1), 0.0, 65_536.0);
        let ce3_b = Vec3::new(65_536.0, 0.0, f32::from_bits(1));
        assert!(
            ce3_box
                .blocked_interval_on_segment(ce3_a, ce3_b, 46_340.0)
                .is_none()
        );
        assert!(
            ce3_box
                .blocked_interval_on_segment(ce3_b, ce3_a, 46_340.0)
                .is_none()
        );

        // Pass 12 P1 #1 rotated-box normal-f32 dynamic-range (> 2^110) case: symmetric Some enclosing 0.5.
        let p12_rot = Quat::from_xyzw(0.0, -f32::from_bits(0x0100_0001), 0.0, 1.0);
        let p12_box = ObstacleFootprint::from_pose(
            Vec3::new(f32::MIN_POSITIVE, 0.0, 32_868.0),
            p12_rot,
            ObstacleShape::Box,
            Vec3::new(100.0, 1.0, 100.0),
            true,
        );
        let p12_sa = Vec3::new(65_536.0, 0.0, f32::MIN_POSITIVE);
        let p12_sb = Vec3::new(-65_536.0, 0.0, 65_536.0);
        let p12_fwd = p12_box
            .blocked_interval_on_segment(p12_sa, p12_sb, 50.0)
            .expect("Pass 12 rotated box (fwd) must block");
        let p12_rev = p12_box
            .blocked_interval_on_segment(p12_sb, p12_sa, 50.0)
            .expect("Pass 12 rotated box (rev) must block");
        assert!(
            0.0 <= p12_fwd.0
                && p12_fwd.0 < p12_fwd.1
                && p12_fwd.1 <= 1.0
                && p12_fwd.0 <= 0.5
                && p12_fwd.1 >= 0.5
        );
        assert!(
            0.0 <= p12_rev.0
                && p12_rev.0 < p12_rev.1
                && p12_rev.1 <= 1.0
                && p12_rev.0 <= 0.5
                && p12_rev.1 >= 0.5
        );

        // Pass 13 P2 #1 & P1 #1: `two_prod` exactness at `exp(a) + exp(b) == 1021`, plus panic-free,
        // NaN-free behavior on the `D = 2^220` cylinder and `D = 2^110` rotated box.
        let tp_a = scale_by_pow2(2.0 - scale_by_pow2(1.0, -27), 511);
        let tp_b = scale_by_pow2(2.0 - scale_by_pow2(1.0, -27), 510);
        let (tp_p, tp_e) = super::two_prod(tp_a, tp_b);
        assert_eq!(tp_p, scale_by_pow2(1.0, 1023) - scale_by_pow2(1.0, 996));
        assert_eq!(tp_e, scale_by_pow2(1.0, 967));

        let mut p13_cyl = ObstacleFootprint::from_pose(
            Vec3::new(
                scale_by_pow2(1.0, 118) as f32,
                0.0,
                scale_by_pow2(1.0, 117) as f32,
            ),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(
                scale_by_pow2(1.0 + scale_by_pow2(1.0, -23), 117) as f32,
                1.0,
                scale_by_pow2(1.0 + scale_by_pow2(1.0, -23), 117) as f32,
            ),
            true,
        );
        p13_cyl.min_y = 0.5;
        p13_cyl.max_y = scale_by_pow2(1.0, 118) as f32;
        let p13_ca = Vec3::new(
            scale_by_pow2(1.0, -100) as f32,
            -(scale_by_pow2(1.0, -100) as f32),
            0.0,
        );
        let p13_cb = Vec3::new(
            scale_by_pow2(1.0, 120) as f32,
            (3.0 * scale_by_pow2(1.0, 118)) as f32,
            scale_by_pow2(1.0, 120) as f32,
        );
        let p13_cr = scale_by_pow2(1.0 + scale_by_pow2(1.0, -23), -100) as f32;
        let (f0, f1) = p13_cyl
            .blocked_interval_on_segment(p13_ca, p13_cb, p13_cr)
            .expect("Pass 13 D=2^220 cylinder (fwd) must block");
        let (r0, r1) = p13_cyl
            .blocked_interval_on_segment(p13_cb, p13_ca, p13_cr)
            .expect("Pass 13 D=2^220 cylinder (rev) must block");
        assert!(0.0 <= f0 && f0 < f1 && f1 <= 1.0);
        assert!(0.0 <= r0 && r0 < r1 && r1 <= 1.0);

        let eps_axis = scale_by_pow2(1.0 + scale_by_pow2(1.0, -23), -110) as f32;
        let one_ulp = (1.0 + scale_by_pow2(1.0, -23)) as f32;
        let mut p13_box = ObstacleFootprint::from_pose(
            Vec3::new(one_ulp, 0.0, one_ulp),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(1.0, 1.0, 1.0),
            true,
        );
        p13_box.axis_x = Vec3::new(1.0, 0.0, eps_axis);
        p13_box.axis_z = Vec3::new(-eps_axis, 0.0, 1.0);
        let p13_ba = Vec3::new(
            scale_by_pow2(1.0, 110) as f32,
            0.0,
            scale_by_pow2(1.0, 110) as f32,
        );
        let p13_bb = Vec3::new(-one_ulp, 0.0, -(scale_by_pow2(1.0, 110) as f32));
        let p13_br = scale_by_pow2(1.0, 109) as f32;
        let p13_b_fwd = p13_box
            .blocked_interval_on_segment(p13_ba, p13_bb, p13_br)
            .expect("Pass 13 D=2^110 rotated box (fwd) must block");
        let p13_b_rev = p13_box
            .blocked_interval_on_segment(p13_bb, p13_ba, p13_br)
            .expect("Pass 13 D=2^110 rotated box (rev) must block");
        assert!(0.0 <= p13_b_fwd.0 && p13_b_fwd.0 < p13_b_fwd.1 && p13_b_fwd.1 <= 1.0);
        assert!(0.0 <= p13_b_rev.0 && p13_b_rev.0 < p13_b_rev.1 && p13_b_rev.1 <= 1.0);
    }

    #[test]
    fn adaptive_f64_filters_match_unfiltered_exact_exp_bit_for_bit() {
        use super::{ObstacleFootprint, ObstacleShape, Quat, Vec3, dmath, scale_by_pow2};
        use scrim_math::spatial::quat_from_yaw;

        // Deterministic SplitMix64 generator (zero external crate deps, bit-exact across platforms).
        struct SplitMix(u64);
        impl SplitMix {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn next_unit(&mut self) -> f64 {
                ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
            }
            fn next_signed(&mut self, scale: f64) -> f64 {
                (2.0 * self.next_unit() - 1.0) * scale
            }
        }
        let mut rng = SplitMix(0x5c21_9d3a_7f4b_10e9);

        // 1. `orient2d_sign` vs `orient2d_sign_exact`: general, near-collinear, exact zero, `-0.0`,
        //    subnormal / `f64::MIN_POSITIVE`, `det_sum` overflow (`2^511`, `2^512`, `f64::MAX`),
        //    and adversarial triples straddling the `1e-12 * det_sum + f64::MIN_POSITIVE` threshold.
        for case in 0..1000 {
            let scale = match case % 4 {
                0 => 10.0,
                1 => 100_000.0,
                2 => scale_by_pow2(1.0, 40),
                _ => scale_by_pow2(1.0, -40),
            };
            let p = [rng.next_signed(scale), rng.next_signed(scale)];
            let q = [rng.next_signed(scale), rng.next_signed(scale)];
            let c = if case % 3 == 0 {
                let t = rng.next_unit();
                let mut cx = p[0] + t * (q[0] - p[0]);
                let mut cz = p[1] + t * (q[1] - p[1]);
                match case % 5 {
                    1 => cx = cx.next_up(),
                    2 => cx = cx.next_down(),
                    3 => cz = cz.next_up(),
                    4 => cz = cz.next_down(),
                    _ => {}
                }
                [cx, cz]
            } else {
                [rng.next_signed(scale), rng.next_signed(scale)]
            };
            assert_eq!(
                super::orient2d_sign(p, q, c),
                super::orient2d_sign_exact(p, q, c),
                "orient2d_sign filter mismatch at case {case}: p={p:?} q={q:?} c={c:?}"
            );
        }
        let p_m1050 = scale_by_pow2(1.0, -1050);
        let p_511 = scale_by_pow2(1.0, 511);
        let p_512 = scale_by_pow2(1.0, 512);
        let orient_edges: [([f64; 2], [f64; 2], [f64; 2]); 15] = [
            // Exact collinearity and signed zero
            ([0.0, 0.0], [10.0, 10.0], [5.0, 5.0]),
            ([-0.0, -0.0], [1.0, -0.0], [0.5, 0.0]),
            // Subnormals and `f64::MIN_POSITIVE`
            (
                [0.0, 0.0],
                [f64::MIN_POSITIVE, 0.0],
                [0.0, f64::MIN_POSITIVE],
            ),
            ([0.0, 0.0], [p_m1050, 0.0], [0.0, p_m1050]),
            ([0.0, 0.0], [f64::MIN_POSITIVE, 0.0], [0.0, 2.0]),
            ([0.0, 0.0], [f64::MIN_POSITIVE, 0.0], [0.0, -2.0]),
            // Huge coordinates: near-overflow (`2^1022`), `det_sum`-only overflow (both with
            // finite `det` and overflowing `det`), and product overflow (`2^512`, `MAX`)
            ([0.0, 0.0], [p_511, 0.0], [0.0, p_511]),
            (
                [0.0, 0.0],
                [1.5 * p_511, 1.5 * p_511],
                [1.25 * p_511, 1.5 * p_511],
            ),
            (
                [0.0, 0.0],
                [1.5 * p_511, 1.5 * p_511],
                [1.5 * p_511, -1.5 * p_511],
            ),
            ([0.0, 0.0], [p_512, 0.0], [0.0, p_512]),
            ([0.0, 0.0], [f64::MAX, 0.0], [0.0, f64::MAX]),
            // Straddling `det = ±(1e-12 * det_sum + f64::MIN_POSITIVE)` on `p=(0,0), q=(1,1)`
            ([0.0, 0.0], [1.0, 1.0], [1.0, 1.0 + 1.5e-12]),
            ([0.0, 0.0], [1.0, 1.0], [1.0, 1.0 - 1.5e-12]),
            ([0.0, 0.0], [1.0, 1.0], [1.0, 1.0 + 2.5e-12]),
            ([0.0, 0.0], [1.0, 1.0], [1.0, 1.0 - 2.5e-12]),
        ];
        for (p, q, c) in orient_edges {
            assert_eq!(
                super::orient2d_sign(p, q, c),
                super::orient2d_sign_exact(p, q, c),
                "orient2d_sign edge mismatch: p={p:?} q={q:?} c={c:?}"
            );
        }

        // 2. Full `push_out_xz` (including Y-band precheck) and `blocked_interval_on_segment`
        //    (flat, sloped `dy != 0.0` crossing `y_lo`/`y_hi`, and degenerate `ax==bx && az==bz`)
        //    against their unfiltered exact oracles across cylinders, rotated boxes, mutated
        //    non-unit/sheared/zero axes (2/3 of boxes), stale `bound_radius_xz = 0.0`, and
        //    zero/tiny/large radii.
        for case in 0..600 {
            let kind = if case % 2 == 0 {
                ObstacleShape::Cylinder
            } else {
                ObstacleShape::Box
            };
            let scale = match case % 5 {
                0 => 8.0,
                1 => 1000.0,
                2 => 90_000.0,
                3 => 1e-4,
                _ => 25.0,
            };
            let cx = rng.next_signed(scale) as f32;
            let cz = rng.next_signed(scale) as f32;
            let hx = (rng.next_unit() * scale * 0.25) as f32;
            let hz = (rng.next_unit() * scale * 0.25) as f32;
            let angle = (rng.next_unit() * std::f64::consts::TAU) as f32;
            let mut obs = ObstacleFootprint::from_pose(
                Vec3::new(cx, 0.0, cz),
                quat_from_yaw(angle),
                kind,
                Vec3::new(hx, 2.0, hz),
                true,
            );
            // Deliberately poison `bound_radius_xz` to prove filters never depend on it.
            obs.bound_radius_xz = 0.0;
            // Mutate axes on 2/3 of boxes (`case % 2 == 1` with `case % 6 in {1, 3}`) to test
            // non-unit, sheared, and zero-axis soundness.
            if kind == ObstacleShape::Box && case % 6 == 1 {
                obs.axis_x = Vec3::new(
                    rng.next_signed(3.0) as f32,
                    0.0,
                    rng.next_signed(3.0) as f32,
                );
                obs.axis_z = Vec3::new(
                    rng.next_signed(3.0) as f32,
                    0.0,
                    rng.next_signed(3.0) as f32,
                );
            } else if kind == ObstacleShape::Box && case % 6 == 3 {
                obs.axis_x = Vec3::ZERO;
                obs.axis_z = Vec3::ZERO;
            }
            let r_f32 = match case % 7 {
                0 => 0.0,
                1 => f32::MIN_POSITIVE,
                2 => -0.25,
                _ => (rng.next_unit() * scale * 0.1) as f32,
            };
            let r_f64 = dmath::max_f64(r_f32 as f64, 0.0);

            // `push_out_xz` vs unfiltered `push_out_xz_exact` across Y inside/boundary/outside band.
            for pt_idx in 0..4 {
                let (px, py, pz) = match pt_idx {
                    0 => (
                        rng.next_signed(scale) as f32,
                        0.0,
                        rng.next_signed(scale) as f32,
                    ),
                    1 => {
                        let reach = hx as f64 + r_f64;
                        let px = (cx as f64 + (rng.next_unit() * 2.2 - 1.1) * reach) as f32;
                        let pz = (cz as f64 + (rng.next_unit() * 2.2 - 1.1) * reach) as f32;
                        let py = if case % 2 == 0 { -2.5 } else { 2.5 }; // exact y_lo / y_hi
                        (px, py, pz)
                    }
                    2 => {
                        let reach = (hx as f64 + r_f64) as f32;
                        (cx + obs.axis_x.x * reach, 0.0, cz + obs.axis_x.z * reach)
                    }
                    _ => (cx, 3.5, cz), // outside Y band
                };
                let pt = Vec3::new(px, py, pz);
                assert_eq!(
                    obs.push_out_xz(pt, r_f32),
                    obs.push_out_xz_exact(pt, r_f32),
                    "push_out_xz filter mismatch at case {case} pt {pt_idx}: obs={obs:?} pt={pt:?} r={r_f32}"
                );
            }

            // `blocked_interval_on_segment` vs `blocked_interval_on_segment_unfiltered`:
            // flat, near-field, rotated corner/tangent skim, sloped Y-clipping, and vertical/point.
            for seg_idx in 0..5 {
                let (a, b) = match seg_idx {
                    0 => (
                        Vec3::new(
                            rng.next_signed(scale) as f32,
                            0.0,
                            rng.next_signed(scale) as f32,
                        ),
                        Vec3::new(
                            rng.next_signed(scale) as f32,
                            0.0,
                            rng.next_signed(scale) as f32,
                        ),
                    ),
                    1 => {
                        let reach = dmath::max_f64(hx as f64, hz as f64) + r_f64 + 1e-6 * scale;
                        let ax = (cx as f64 + (rng.next_unit() * 4.0 - 2.0) * reach) as f32;
                        let az = (cz as f64 + (rng.next_unit() * 4.0 - 2.0) * reach) as f32;
                        let bx = (cx as f64 + (rng.next_unit() * 4.0 - 2.0) * reach) as f32;
                        let bz = (cz as f64 + (rng.next_unit() * 4.0 - 2.0) * reach) as f32;
                        (Vec3::new(ax, 0.0, az), Vec3::new(bx, 0.0, bz))
                    }
                    2 => {
                        // Rotated segment aligned with `obs.axis_x` skimming the `+axis_z` face/corner.
                        let off_z = (hz as f64 + r_f64) as f32;
                        let span_x = ((hx as f64 + r_f64) * 2.0 + 1e-3) as f32;
                        let center_pt = Vec3::new(cx, 0.0, cz) + obs.axis_z * off_z;
                        (
                            center_pt - obs.axis_x * span_x,
                            center_pt + obs.axis_x * span_x,
                        )
                    }
                    3 => {
                        // Sloped segment (`dy != 0.0`) crossing both `y_lo` and `y_hi`.
                        let reach = (dmath::max_f64(hx as f64, hz as f64) + r_f64) as f32;
                        let ax = cx - reach * 1.5;
                        let az = cz - reach * 0.5;
                        let bx = cx + reach * 1.5;
                        let bz = cz + reach * 0.5;
                        let (ay, by) = match case % 3 {
                            0 => (-5.0, 5.0),
                            1 => (4.0, -4.0),
                            _ => (3.0, 6.0), // strictly above Y band
                        };
                        (Vec3::new(ax, ay, az), Vec3::new(bx, by, bz))
                    }
                    _ => {
                        // Degenerate zero-length XZ segment (`ax == bx && az == bz`, vertical sweep).
                        let px = (cx as f64 + (rng.next_unit() - 0.5) * (hx as f64 + r_f64)) as f32;
                        let pz = (cz as f64 + (rng.next_unit() - 0.5) * (hz as f64 + r_f64)) as f32;
                        (Vec3::new(px, -3.5, pz), Vec3::new(px, 3.5, pz))
                    }
                };
                assert_eq!(
                    obs.blocked_interval_on_segment(a, b, r_f32),
                    obs.blocked_interval_on_segment_unfiltered(a, b, r_f32),
                    "blocked_interval_on_segment filter mismatch at case {case} seg {seg_idx}: obs={obs:?} a={a:?} b={b:?} r={r_f32}"
                );
            }
        }

        // 3. Explicit post-`clip_y_plane` fast-reject coverage (both symmetric two-plane and
        //    asymmetric single-plane sloped clips, plus converse hits) for Cylinder, axis-aligned
        //    Box, and 45-degree rotated Box (`min_y = 3.0, max_y = 4.0` -> `y_lo = 2.5, y_hi = 4.5`).
        let sloped_shapes = [
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 3.5, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 0.5, 1.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 3.5, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(1.0, 0.5, 1.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 3.5, 0.0),
                quat_from_yaw(std::f32::consts::FRAC_PI_4),
                ObstacleShape::Box,
                Vec3::new(1.0, 0.5, 1.0),
                true,
            ),
        ];
        for obs in sloped_shapes {
            // Unclipped XZ crosses `(0, 0)`, while post-`clip_y_plane` `[sa, sb]` lands at
            // `x in [2.5, 4.5]` (two-plane) or `[2.5, 3.5]` (single-plane), strictly outside `1.4`.
            for (a, b, post_x0, post_x1) in [
                (
                    Vec3::new(-5.0, -5.0, 0.0),
                    Vec3::new(5.0, 5.0, 0.0),
                    2.5,
                    4.5,
                ),
                (
                    Vec3::new(-5.0, -5.0, 0.0),
                    Vec3::new(3.5, 3.5, 0.0),
                    2.5,
                    3.5,
                ),
            ] {
                assert!(
                    !obs.fast_reject_xz_segment(
                        a.x as f64, a.z as f64, b.x as f64, b.z as f64, 0.4
                    ),
                    "unclipped XZ crosses origin and must not pre-reject: obs={obs:?}"
                );
                assert!(
                    obs.fast_reject_xz_segment(post_x0, 0.0, post_x1, 0.0, 0.4),
                    "post-clip_y_plane sub-segment must trigger fast_reject_xz_segment: obs={obs:?}"
                );
                assert_eq!(obs.blocked_interval_on_segment(a, b, 0.4), None);
                assert_eq!(obs.blocked_interval_on_segment_unfiltered(a, b, 0.4), None);
                assert_eq!(obs.blocked_interval_on_segment(b, a, 0.4), None);
                assert_eq!(obs.blocked_interval_on_segment_unfiltered(b, a, 0.4), None);
            }
            // Converse sloped clips where post-`clip_y_plane` `[sa, sb]` lands at `x in [-1.0, 1.0]`
            // (two-plane) or `[-1.0, 0.0]` (single-plane), strictly inside the obstacle.
            for (a, b, post_x0, post_x1) in [
                (
                    Vec3::new(-5.0, -1.5, 0.0),
                    Vec3::new(5.0, 8.5, 0.0),
                    -1.0,
                    1.0,
                ),
                (
                    Vec3::new(-5.0, -1.5, 0.0),
                    Vec3::new(0.0, 3.5, 0.0),
                    -1.0,
                    0.0,
                ),
            ] {
                assert!(
                    !obs.fast_reject_xz_segment(post_x0, 0.0, post_x1, 0.0, 0.4),
                    "post-clip_y_plane interior sub-segment must NOT fast-reject: obs={obs:?}"
                );
                let fwd = obs.blocked_interval_on_segment(a, b, 0.4);
                assert!(fwd.is_some());
                assert_eq!(fwd, obs.blocked_interval_on_segment_unfiltered(a, b, 0.4));
                let rev = obs.blocked_interval_on_segment(b, a, 0.4);
                assert!(rev.is_some());
                assert_eq!(rev, obs.blocked_interval_on_segment_unfiltered(b, a, 0.4));
            }
        }

        // 4. Explicit adversarial matrix: NaN, ±Inf across every footprint field, negative extents,
        //    inverted `min_y > max_y` (including `min_y = 1.0, max_y = 0.5` where `y_lo <= y_hi`),
        //    `f32::MAX`, `-f32::MAX`, subnormal `f32::from_bits(1)`, zero-thickness boxes (both
        //    `hx == 0` and `hz == 0`), and extreme mutated Box axes.
        let sub_f32 = f32::from_bits(1);
        let base_cyl = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(1.0, 1.0, 1.0),
            true,
        );
        let base_box = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(1.0, 1.0, 1.0),
            true,
        );
        let mut adversarial_obs = Vec::new();
        for mut o in [base_cyl, base_box] {
            // Inverted Y band where `min_y - 0.5 <= max_y + 0.5`!
            let mut inv_y = o;
            inv_y.min_y = 1.0;
            inv_y.max_y = 0.5;
            adversarial_obs.push(inv_y);

            // Negative half-extents and zero-thickness shapes (`hx == 0` and `hz == 0`)
            let mut neg_h = o;
            neg_h.half_extents = Vec3::new(-0.5, 1.0, 1.0);
            adversarial_obs.push(neg_h);
            let mut zero_hx = o;
            zero_hx.half_extents = Vec3::new(0.0, 1.0, 1.0);
            adversarial_obs.push(zero_hx);
            let mut zero_hz = o;
            zero_hz.half_extents = Vec3::new(1.0, 1.0, 0.0);
            adversarial_obs.push(zero_hz);

            // Non-finite values (`NaN`, `+Inf`, `-Inf`) in every footprint field
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bad_cx = o;
                bad_cx.center.x = bad;
                adversarial_obs.push(bad_cx);
                let mut bad_cy = o;
                bad_cy.center.y = bad;
                adversarial_obs.push(bad_cy);
                let mut bad_cz = o;
                bad_cz.center.z = bad;
                adversarial_obs.push(bad_cz);
                let mut bad_miny = o;
                bad_miny.min_y = bad;
                adversarial_obs.push(bad_miny);
                let mut bad_maxy = o;
                bad_maxy.max_y = bad;
                adversarial_obs.push(bad_maxy);
                let mut bad_hx = o;
                bad_hx.half_extents.x = bad;
                adversarial_obs.push(bad_hx);
                let mut bad_hy = o;
                bad_hy.half_extents.y = bad;
                adversarial_obs.push(bad_hy);
                let mut bad_hz = o;
                bad_hz.half_extents.z = bad;
                adversarial_obs.push(bad_hz);
                let mut bad_axx = o;
                bad_axx.axis_x.x = bad;
                adversarial_obs.push(bad_axx);
                let mut bad_axy = o;
                bad_axy.axis_x.y = bad;
                adversarial_obs.push(bad_axy);
                let mut bad_axz = o;
                bad_axz.axis_x.z = bad;
                adversarial_obs.push(bad_axz);
                let mut bad_azx = o;
                bad_azx.axis_z.x = bad;
                adversarial_obs.push(bad_azx);
                let mut bad_azy = o;
                bad_azy.axis_z.y = bad;
                adversarial_obs.push(bad_azy);
                let mut bad_azz = o;
                bad_azz.axis_z.z = bad;
                adversarial_obs.push(bad_azz);
                let mut bad_br = o;
                bad_br.bound_radius_xz = bad;
                adversarial_obs.push(bad_br);
            }

            // Extreme finite coordinates, Y-band extremes, & subnormals
            let mut huge_o = o;
            huge_o.center = Vec3::new(f32::MAX, 0.0, -f32::MAX);
            huge_o.half_extents = Vec3::new(f32::MAX, 1.0, sub_f32);
            adversarial_obs.push(huge_o);
            let mut max_y_o = o;
            max_y_o.min_y = f32::MAX;
            max_y_o.max_y = f32::MAX;
            adversarial_obs.push(max_y_o);
            let mut min_y_o = o;
            min_y_o.min_y = -f32::MAX;
            min_y_o.max_y = -f32::MAX;
            adversarial_obs.push(min_y_o);
            let mut tiny_o = o;
            tiny_o.half_extents = Vec3::new(sub_f32, 1.0, sub_f32);
            adversarial_obs.push(tiny_o);

            // Extreme mutated Box axes (`f32::MAX`, subnormal, mixed)
            if o.kind == ObstacleShape::Box {
                o.axis_x = Vec3::new(f32::MAX, 0.0, sub_f32);
                o.axis_z = Vec3::new(sub_f32, 0.0, f32::MAX);
                adversarial_obs.push(o);
            }
        }
        let segs = [
            (Vec3::new(-5.0, 0.75, 0.0), Vec3::new(5.0, 0.75, 0.0)),
            (Vec3::new(-5.0, 0.75, 2.0), Vec3::new(5.0, 0.75, -2.0)),
            (Vec3::new(-5.0, -2.0, 0.0), Vec3::new(5.0, 2.0, 0.0)),
            (Vec3::new(0.0, 0.75, 0.0), Vec3::new(0.0, 0.75, 0.0)),
            (
                Vec3::new(f32::MAX, 0.0, 0.0),
                Vec3::new(-f32::MAX, 0.0, 0.0),
            ),
            (Vec3::new(f32::NAN, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, f32::NAN)),
            (Vec3::new(0.0, f32::INFINITY, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            // Straddling `y_lo = -1.5` and `y_hi = 1.5` of `base_cyl`/`base_box` (`min_y=-1, max_y=1`)
            (
                Vec3::new(-2.0, -1.5_f32.next_down(), 0.0),
                Vec3::new(2.0, -1.5_f32.next_up(), 0.0),
            ),
            (
                Vec3::new(-2.0, 1.5_f32.next_down(), 0.0),
                Vec3::new(2.0, 1.5_f32.next_up(), 0.0),
            ),
        ];
        for obs in &adversarial_obs {
            for r in [
                0.0,
                -1.0,
                sub_f32,
                0.4,
                f32::MAX,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                for &(a, b) in &segs {
                    assert_eq!(
                        obs.push_out_xz(a, r),
                        obs.push_out_xz_exact(a, r),
                        "adversarial push_out_xz mismatch: obs={obs:?} a={a:?} r={r}"
                    );
                    assert_eq!(
                        obs.blocked_interval_on_segment(a, b, r),
                        obs.blocked_interval_on_segment_unfiltered(a, b, r),
                        "adversarial blocked_interval mismatch: obs={obs:?} a={a:?} b={b:?} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_f64_filters_actually_reject_each_fast_path_stage() {
        use super::{ObstacleFootprint, ObstacleShape, Quat, Vec3, scale_by_pow2};
        use scrim_math::spatial::quat_from_yaw;

        // 1. `orient2d_sign_fast` directly fires on clear triangles and falls back on ambiguous/overflow.
        assert_eq!(
            super::orient2d_sign_fast([0.0, 0.0], [4.0, 0.0], [2.0, 3.0]),
            Some(1)
        );
        assert_eq!(
            super::orient2d_sign_fast([0.0, 0.0], [4.0, 0.0], [2.0, -3.0]),
            Some(-1)
        );
        assert_eq!(
            super::orient2d_sign_fast([0.0, 0.0], [4.0, 4.0], [2.0, 2.0]),
            None,
            "collinear triple must fall back to exact"
        );
        assert_eq!(
            super::orient2d_sign_fast([0.0, 0.0], [1.0, 1.0], [1.0, 1.0 + 1e-13]),
            None,
            "positive within 1e-12 error margin must fall back to exact"
        );
        assert_eq!(
            super::orient2d_sign_fast([0.0, 0.0], [1.0, 1.0], [1.0, 1.0 - 1e-13]),
            None,
            "negative within 1e-12 error margin must fall back to exact"
        );
        let p_511 = scale_by_pow2(1.0, 511);
        assert_eq!(
            super::orient2d_sign_fast(
                [0.0, 0.0],
                [1.5 * p_511, 1.5 * p_511],
                [1.25 * p_511, 1.5 * p_511],
            ),
            None,
            "det_sum-only overflow with finite lhs/rhs/det must fall back to exact"
        );
        assert_eq!(
            super::orient2d_sign_fast(
                [0.0, 0.0],
                [1.5 * p_511, 1.5 * p_511],
                [1.5 * p_511, -1.5 * p_511],
            ),
            None,
            "det_sum overflow with finite lhs/rhs and overflowing det must fall back to exact"
        );
        assert_eq!(
            super::orient2d_sign_fast(
                [0.0, 0.0],
                [scale_by_pow2(1.0, 512), 0.0],
                [0.0, scale_by_pow2(1.0, 512)],
            ),
            None,
            "product-overflowing det_sum must fall back to exact"
        );

        // 2. Cylinder fast-reject stages (with poisoned `bound_radius_xz = 0.0`).
        let mut cyl = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(1.0, 1.0, 1.0),
            true,
        );
        cyl.bound_radius_xz = 0.0;
        // Stage 1 isolated from Stage 2 (`vv == 0.0` skips Stage 2): all four AABB sides (`±X`, `±Z`).
        assert!(cyl.fast_reject_xz_segment(5.0, 0.0, 5.0, 0.0, 0.4));
        assert!(cyl.fast_reject_xz_segment(-5.0, 0.0, -5.0, 0.0, 0.4));
        assert!(cyl.fast_reject_xz_segment(0.0, 5.0, 0.0, 5.0, 0.4));
        assert!(cyl.fast_reject_xz_segment(0.0, -5.0, 0.0, -5.0, 0.4));
        // Stage 2 (Cauchy-Schwarz separating normal) on BOTH sides: AABB `[-5, 5]×[-5, 5]`
        // overlaps cylinder `[-1.4, 1.4]^2`, yet the diagonal segment stays `~2.12 m > 1.4 m` away.
        assert!(cyl.fast_reject_xz_segment(-5.0, -2.0, 2.0, 5.0, 0.4));
        assert!(cyl.fast_reject_xz_segment(5.0, 2.0, -2.0, -5.0, 0.4));
        // Exact boundary graze and strict interior must NOT be fast-rejected (must defer to exact).
        assert!(!cyl.fast_reject_xz_segment(-5.0, 1.4, 5.0, 1.4, 0.4));
        assert!(!cyl.fast_reject_xz_segment(-5.0, 0.0, 5.0, 0.0, 0.4));
        // Cylinder point filter: AABB slab reject (`±X`/`±Z`) and AABB-corner squared-distance reject.
        assert!(cyl.fast_reject_xz_point(5.0, 0.0, 0.4));
        assert!(cyl.fast_reject_xz_point(0.0, -5.0, 0.4));
        assert!(cyl.fast_reject_xz_point(1.2, 1.2, 0.4)); // corner of AABB: dist=1.697 > 1.4
        assert!(!cyl.fast_reject_xz_point(1.4, 0.0, 0.4)); // exact rim graze -> exact fallback
        // Zero-radius cylinder with `r == 0.0` fast-rejects immediately.
        let zero_cyl = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.0, 1.0, 0.0),
            true,
        );
        assert!(zero_cyl.fast_reject_xz_point(0.0, 0.0, 0.0));
        assert!(zero_cyl.fast_reject_xz_segment(-1.0, 0.0, 1.0, 0.0, 0.0));

        // 3. Rotated Box fast-reject stages (45-degree box, poisoned `bound_radius_xz = 0.0`).
        let mut rbox = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            quat_from_yaw(std::f32::consts::FRAC_PI_4),
            ObstacleShape::Box,
            Vec3::new(1.0, 1.0, 1.0),
            true,
        );
        rbox.bound_radius_xz = 0.0;
        let ax = rbox.axis_x;
        let az = rbox.axis_z;
        // Stage 1 isolated from Stage 2 (`lz == 0`) & Stage 3 (`n = (0, ±1)` => `dot == 0`):
        // radial segments strictly outside `+axis_x` and `-axis_x` slabs.
        for sign in [1.0_f32, -1.0_f32] {
            let p0 = ax * (3.0 * sign);
            let p1 = ax * (5.0 * sign);
            assert!(rbox.fast_reject_xz_segment(
                p0.x as f64,
                p0.z as f64,
                p1.x as f64,
                p1.z as f64,
                0.4,
            ));
            assert!(rbox.fast_reject_xz_point(p0.x as f64, p0.z as f64, 0.4));
        }
        // Stage 2 isolated from Stage 1 (`lx == 0`) & Stage 3 (`n = (±1, 0)` => `dot == 0`):
        // radial segments strictly outside `+axis_z` and `-axis_z` slabs.
        for sign in [1.0_f32, -1.0_f32] {
            let p0 = az * (3.0 * sign);
            let p1 = az * (5.0 * sign);
            assert!(rbox.fast_reject_xz_segment(
                p0.x as f64,
                p0.z as f64,
                p1.x as f64,
                p1.z as f64,
                0.4,
            ));
            assert!(rbox.fast_reject_xz_point(p0.x as f64, p0.z as f64, 0.4));
        }
        // Stage 3 (Minkowski support function) on BOTH `+h_hi` and `-h_hi` branches across opposite
        // quadrants: in local coords, `(0, 3) -> (3, 0)` and `(0, -3) -> (-3, 0)` give `dot = +3/√2 > +h_hi`,
        // while reversing the segment direction (`(3, 0) -> (0, 3)` and `(-3, 0) -> (0, -3)`) flips `n`
        // without flipping position, giving `dot = -3/√2 < -h_hi` (directly exercising the `-h_hi` branch).
        let d_a = az * 3.0;
        let d_b = ax * 3.0;
        for (p0, p1) in [(d_a, d_b), (d_b, d_a), (-d_a, -d_b), (-d_b, -d_a)] {
            assert!(rbox.fast_reject_xz_segment(
                p0.x as f64,
                p0.z as f64,
                p1.x as f64,
                p1.z as f64,
                0.4,
            ));
        }
        // Rounded-corner exterior point (`lx = 1.35, lz = 1.35`, both inside `hx+r = 1.4`,
        // `dx_lo = 0.35, dz_lo = 0.35`, corner dist `~0.495 > 0.4`) must fast-reject!
        let corner_out = ax * 1.35 + az * 1.35;
        assert!(rbox.fast_reject_xz_point(corner_out.x as f64, corner_out.z as f64, 0.4));
        // Interior / face graze must NOT fast-reject.
        let face_graze = ax * 1.4;
        assert!(!rbox.fast_reject_xz_point(face_graze.x as f64, face_graze.z as f64, 0.4));
        assert!(!rbox.fast_reject_xz_segment(-3.0, 0.0, 3.0, 0.0, 0.4));

        // Zero-thickness boxes (`hx == 0` and `hz == 0`) with `r == 0.0` fast-reject immediately.
        for half_extents in [Vec3::new(0.0, 1.0, 1.0), Vec3::new(1.0, 1.0, 0.0)] {
            let thin_box = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                ObstacleShape::Box,
                half_extents,
                true,
            );
            assert!(thin_box.fast_reject_xz_point(0.0, 0.0, 0.0));
            assert!(thin_box.fast_reject_xz_segment(-1.0, 0.0, 1.0, 0.0, 0.0));
        }
    }

    #[test]
    fn riser_y_overlap_t_crossed_slopes_and_edge_cases() {
        use super::*;
        let eps = 1e-12;
        // 1. Crossed-slope strictly interior E_hi exclusion:
        //    y_c(t) = 4 - 4t, y_n(t) = 4t; obstacle y_lo = 0.3, y_hi = 1.7.
        //    Both > 1.7 on (0.425, 0.575) -> exact overlap is [0.0, 0.425] U [0.575, 1.0].
        let (ivs, n) = riser_y_overlap_t(4.0, 0.0, 0.0, 4.0, 0.3, 1.7);
        assert_eq!(n, 2);
        assert!((ivs[0].0 - 0.0).abs() < eps && (ivs[0].1 - 0.425).abs() < eps);
        assert!((ivs[1].0 - 0.575).abs() < eps && (ivs[1].1 - 1.0).abs() < eps);

        // 2. Crossed-slope strictly interior E_lo exclusion:
        //    y_c(t) = 4 - 4t, y_n(t) = 4t; obstacle y_lo = 2.3, y_hi = 3.7.
        //    Both < 2.3 on (0.425, 0.575) -> exact overlap is [0.0, 0.425] U [0.575, 1.0].
        let (ivs, n) = riser_y_overlap_t(4.0, 0.0, 0.0, 4.0, 2.3, 3.7);
        assert_eq!(n, 2);
        assert!((ivs[0].0 - 0.0).abs() < eps && (ivs[0].1 - 0.425).abs() < eps);
        assert!((ivs[1].0 - 0.575).abs() < eps && (ivs[1].1 - 1.0).abs() < eps);

        // 3. Flat decks: full overlap vs strictly disjoint above/below.
        let (ivs, n) = riser_y_overlap_t(0.0, 0.0, 1.4, 1.4, 0.1, 1.3);
        assert_eq!(n, 1);
        assert_eq!(ivs[0], (0.0, 1.0));
        assert_eq!(riser_y_overlap_t(0.0, 0.0, 1.4, 1.4, 1.5, 2.5).1, 0);
        assert_eq!(riser_y_overlap_t(0.0, 0.0, 1.4, 1.4, -2.0, -0.1).1, 0);

        // 4. Parallel ascending and descending stepped ramps trimmed at one end.
        let (ivs, n) = riser_y_overlap_t(0.0, 4.0, 1.0, 5.0, 1.5, 3.5);
        assert_eq!(n, 1);
        // Both < 1.5 for t < (1.5 - 1.0)/4 = 0.125; both > 3.5 for t > 3.5/4 = 0.875.
        assert!((ivs[0].0 - 0.125).abs() < eps && (ivs[0].1 - 0.875).abs() < eps);
        let (ivs, n) = riser_y_overlap_t(4.0, 0.0, 5.0, 1.0, 1.5, 3.5);
        assert_eq!(n, 1);
        assert!((ivs[0].0 - 0.125).abs() < eps && (ivs[0].1 - 0.875).abs() < eps);

        // 5. Exact single-point touching (`ty0 == ty1` at interior `0.5`, `0.0`, and `1.0`).
        let (ivs, n) = riser_y_overlap_t(0.0, 4.0, 0.0, 4.0, 2.0, 2.0);
        assert_eq!(n, 1);
        assert!((ivs[0].0 - 0.5).abs() < eps && (ivs[0].1 - 0.5).abs() < eps);
        let (ivs, n) = riser_y_overlap_t(0.0, 4.0, 0.0, 4.0, -1.0, 0.0);
        assert_eq!(n, 1);
        assert_eq!(ivs[0], (0.0, 0.0));
        let (ivs, n) = riser_y_overlap_t(0.0, 4.0, 0.0, 4.0, 4.0, 5.0);
        assert_eq!(n, 1);
        assert_eq!(ivs[0], (1.0, 1.0));

        // 6. Negative-Y and large-Y (`MAX_NAV_COORD`-scale) precision check.
        let (ivs, n) = riser_y_overlap_t(-10.0, -6.0, -6.0, -10.0, -9.7, -8.3);
        assert_eq!(n, 2);
        assert!((ivs[0].0 - 0.0).abs() < eps && (ivs[0].1 - 0.425).abs() < eps);
        assert!((ivs[1].0 - 0.575).abs() < eps && (ivs[1].1 - 1.0).abs() < eps);

        let base = 99_990.0;
        let (ivs, n) =
            riser_y_overlap_t(base + 4.0, base, base, base + 4.0, base + 0.3, base + 1.7);
        assert_eq!(n, 2);
        assert!((ivs[0].0 - 0.0).abs() < 1e-9 && (ivs[0].1 - 0.425).abs() < 1e-9);
        assert!((ivs[1].0 - 0.575).abs() < 1e-9 && (ivs[1].1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn crossed_slope_and_stepped_upper_deck_find_path_regressions() {
        use super::*;
        use crate::mesh::{PolyInput, RawPolySpec};

        // 1. Pass 2 P1 #2 exact crossed-slope stepped portal counterexample:
        //    cur_poly: [-4, 0] x [0, 4] with y = 4 - z (CCW from +Y: (-4,4,0), (-4,0,4), (0,0,4), (0,4,0))
        //    nb_poly:  [0, 4]  x [0, 4] with y = z     (CCW from +Y: (0,0,0), (0,4,4), (4,4,4), (4,0,0))
        let crossed_verts = vec![
            Vec3::new(-4.0, 4.0, 0.0), // 0
            Vec3::new(-4.0, 0.0, 4.0), // 1
            Vec3::new(0.0, 0.0, 4.0),  // 2
            Vec3::new(0.0, 4.0, 0.0),  // 3
            Vec3::new(0.0, 0.0, 0.0),  // 4
            Vec3::new(0.0, 4.0, 4.0),  // 5
            Vec3::new(4.0, 4.0, 4.0),  // 6
            Vec3::new(4.0, 0.0, 0.0),  // 7
        ];
        let crossed_mesh = NavMesh::from_raw_parts(
            crossed_verts,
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
        let side_south = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 2.0, 0.95),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 3.0, 0.95), // seals z in [0.0, 1.9]
            true,
        );
        let side_north = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 2.0, 3.05),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 3.0, 0.95), // seals z in [2.1, 4.0]
            true,
        );
        // Center gap z in [1.9, 2.1] has y_c, y_n in [1.9, 2.1].
        // E_hi obstacle at y=1.0 (y_lo=0.3, y_hi=1.7 < 1.9) and E_lo obstacle at y=3.0 (y_lo=2.3 > 2.1)
        // must BOTH leave the center gap open (`Complete`), while an obstacle at y=2.0 seals it (`Unreachable`).
        for open_y in [1.0_f32, 3.0_f32] {
            let obs_open = ObstacleFootprint::from_pose(
                Vec3::new(0.0, open_y, 2.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 0.2, 0.1),
                true,
            );
            let obs = [side_south, side_north, obs_open];
            let res = find_path(
                &crossed_mesh,
                Vec3::new(-2.0, 2.0, 2.0),
                Vec3::new(2.0, 2.0, 2.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                res.status,
                PathStatus::Complete,
                "crossed-slope open center gap with obstacle at y={open_y} must be Complete"
            );
        }
        let obs_sealing = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 2.0, 2.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 0.2, 0.15),
            true,
        );
        let sealed_obs = [side_south, side_north, obs_sealing];
        let sealed = find_path(
            &crossed_mesh,
            Vec3::new(-2.0, 2.0, 2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &PathQuery {
                agent_radius: 0.0,
                obstacles: &sealed_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            sealed.status,
            PathStatus::Unreachable,
            "crossed-slope obstacle spanning y=2.0 must seal the center gap"
        );

        // 2. Pass 2 P1 #1 exact stepped upper-deck underpass counterexample:
        //    poly 0: [0,5]x[0,10] at y=0.0; poly 1: [5,10]x[0,10] at y=1.4.
        //    obs at (5.6, 1.5, 5.0), half_extents=(0.5, 0.1, 1.5) (`y_lo=0.9, y_hi=2.1`).
        let step_verts = vec![
            Vec3::new(0.0, 0.0, 0.0),   // 0
            Vec3::new(0.0, 0.0, 10.0),  // 1
            Vec3::new(5.0, 0.0, 10.0),  // 2
            Vec3::new(5.0, 0.0, 0.0),   // 3
            Vec3::new(5.0, 1.4, 0.0),   // 4
            Vec3::new(5.0, 1.4, 10.0),  // 5
            Vec3::new(10.0, 1.4, 10.0), // 6
            Vec3::new(10.0, 1.4, 0.0),  // 7
        ];
        let step_mesh = NavMesh::from_raw_parts(
            step_verts,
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
        let upper_obs = ObstacleFootprint::from_pose(
            Vec3::new(5.6, 1.5, 5.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 0.1, 1.5),
            true,
        );
        let path = find_path(
            &step_mesh,
            Vec3::new(2.0, 0.0, 5.0),
            Vec3::new(8.5, 1.4, 5.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &[upper_obs],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(path.status, PathStatus::Complete);
        for ab in path.waypoints.windows(2) {
            assert!(
                upper_obs
                    .blocked_interval_on_segment(ab[0], ab[1], 0.4)
                    .is_none(),
                "3D segment {:?} -> {:?} penetrated upper obstacle",
                ab[0],
                ab[1]
            );
            if dist_sq_xz(ab[0], ab[1]) > 1e-8 {
                for s in 0..=32 {
                    let t = s as f32 / 32.0;
                    let pt = ab[0].lerp(ab[1], t);
                    let deck_y = if pt.x < 5.0 { 0.0 } else { 1.4 };
                    let surf_pt = Vec3::new(pt.x, deck_y, pt.z);
                    assert!(
                        upper_obs.push_out_xz(surf_pt, 0.4).is_none(),
                        "walkable-surface point {surf_pt:?} along {:?} -> {:?} penetrated upper obstacle",
                        ab[0],
                        ab[1]
                    );
                }
            }
        }

        // 3. Pass 3 P1 #1(a): Crossed-slope stepped portal where `pass_mid = (0, 2, 2)` crosses at
        //    `dy == 0`, with an obstacle on `poly 1` at `(0.5, 3.8, 3.8)` (`y_lo = 3.2`):
        //    must NOT accept a 3D funnel chord dipping under `y = 3.2`!
        let cross_obs = ObstacleFootprint::from_pose(
            Vec3::new(0.5, 3.8, 3.8),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.4, 0.1, 0.3),
            true,
        );
        let cross_path = find_path(
            &crossed_mesh,
            Vec3::new(-2.0, 0.2, 3.8),
            Vec3::new(2.0, 3.8, 3.8),
            &PathQuery {
                agent_radius: 0.0,
                obstacles: &[cross_obs],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cross_path.status, PathStatus::Complete);
        for ab in cross_path.waypoints.windows(2) {
            assert!(
                cross_obs
                    .blocked_interval_on_segment(ab[0], ab[1], 0.0)
                    .is_none(),
                "crossed-slope 3D segment {:?} -> {:?} penetrated obstacle",
                ab[0],
                ab[1]
            );
            for s in 0..=32 {
                let pt = ab[0].lerp(ab[1], s as f32 / 32.0);
                let poly_idx = if pt.x < 0.0 { 0 } else { 1 };
                let surf_y = crossed_mesh.poly_surface_y(poly_idx, pt.x, pt.z);
                let surf_pt = Vec3::new(pt.x, surf_y, pt.z);
                assert!(
                    cross_obs.push_out_xz(surf_pt, 0.0).is_none(),
                    "crossed-slope walkable point {surf_pt:?} along {:?} -> {:?} penetrated obstacle",
                    ab[0],
                    ab[1]
                );
            }
        }

        // 4. Pass 3 P1 #1(b): Contiguous flat-to-ramp slope hinge (`poly 0` flat y=0, `poly 1`
        //    ramp y=x-5) with obstacle at `(5.6, 0.6, 5.0)` (`y_hi = 1.2`):
        //    must NOT accept a 3D funnel chord flying above `y = 1.2` over the ramp obstacle!
        let hinge_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
                Vec3::new(5.0, 0.0, 10.0),
                Vec3::new(5.0, 0.0, 0.0),
                Vec3::new(10.0, 5.0, 10.0),
                Vec3::new(10.0, 5.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let ramp_obs = ObstacleFootprint::from_pose(
            Vec3::new(5.6, 0.6, 5.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.1, 0.1, 1.5),
            true,
        );
        let hinge_path = find_path(
            &hinge_mesh,
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(10.0, 5.0, 5.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &[ramp_obs],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hinge_path.status, PathStatus::Complete);
        for ab in hinge_path.waypoints.windows(2) {
            assert!(
                ramp_obs
                    .blocked_interval_on_segment(ab[0], ab[1], 0.4)
                    .is_none(),
                "slope-hinge 3D segment {:?} -> {:?} penetrated ramp obstacle",
                ab[0],
                ab[1]
            );
            for s in 0..=32 {
                let pt = ab[0].lerp(ab[1], s as f32 / 32.0);
                let poly_idx = if pt.x < 5.0 { 0 } else { 1 };
                let surf_y = hinge_mesh.poly_surface_y(poly_idx, pt.x, pt.z);
                let surf_pt = Vec3::new(pt.x, surf_y, pt.z);
                assert!(
                    ramp_obs.push_out_xz(surf_pt, 0.4).is_none(),
                    "slope-hinge walkable point {surf_pt:?} along {:?} -> {:?} penetrated ramp obstacle",
                    ab[0],
                    ab[1]
                );
            }
        }

        // 5. Pass 3 P2 #2: `point_segment_dist_sq_xz` stays finite (never NaN) even on extreme
        //    `1e35` coordinates from singular-axis mutated obstacles.
        let extreme_d2 = point_segment_dist_sq_xz(
            Vec3::new(1e35, 0.0, -1e35),
            Vec3::ZERO,
            Vec3::new(1e5, 0.0, 1e5),
        );
        assert!(extreme_d2.is_finite() && extreme_d2 > 0.0);
    }

    #[test]
    fn curved_ramp_shallow_hinge_and_saddle_quad_regressions() {
        use super::*;
        use crate::mesh::PolyInput;

        let segment_clears_surface = |mesh: &NavMesh,
                                      a: Vec3,
                                      b: Vec3,
                                      obs: &[ObstacleFootprint],
                                      r: f32,
                                      poly_at: &dyn Fn(f32, f32) -> u32|
         -> bool {
            for o in obs {
                if o.blocked_interval_on_segment(a, b, r).is_some() {
                    return false;
                }
                // Exact XZ overlap probe (independent of 3D chord Y): if `[a, b]` crosses `o`'s
                // inflated XZ footprint at all, test `t0`, `0.5*(t0+t1)`, and `t1` projected onto
                // the true walkable surface `poly_surface_y` so a sparse grid can never jump over
                // a narrow obstacle on a long segment.
                let a_xz = Vec3::new(a.x, o.center.y, a.z);
                let b_xz = Vec3::new(b.x, o.center.y, b.z);
                if let Some((t0, t1)) = o.blocked_interval_on_segment(a_xz, b_xz, r) {
                    let tm = 0.5 * (t0 + t1);
                    for t in [t0, tm, t1] {
                        let x = a.x + (b.x - a.x) * t;
                        let z = a.z + (b.z - a.z) * t;
                        let pi = poly_at(x, z);
                        let surf_y = mesh.poly_surface_y(pi, x, z);
                        if o.push_out_xz(Vec3::new(x, surf_y, z), r).is_some() {
                            return false;
                        }
                    }
                }
            }
            for s in 0..=32 {
                let pt = a.lerp(b, s as f32 / 32.0);
                let pi = poly_at(pt.x, pt.z);
                let surf_y = mesh.poly_surface_y(pi, pt.x, pt.z);
                let surf_pt = Vec3::new(pt.x, surf_y, pt.z);
                for o in obs {
                    if o.push_out_xz(surf_pt, r).is_some() {
                        return false;
                    }
                }
            }
            true
        };

        let verify_clear_on_surface = |mesh: &NavMesh,
                                       path: &NavPath,
                                       obs: &[ObstacleFootprint],
                                       r: f32,
                                       poly_at: &dyn Fn(f32, f32) -> u32,
                                       label: &str| {
            assert!(
                path.waypoints.len() >= 2,
                "{label}: expected >= 2 waypoints, got {:?}",
                path.waypoints
            );
            for ab in path.waypoints.windows(2) {
                assert!(
                    segment_clears_surface(mesh, ab[0], ab[1], obs, r, poly_at),
                    "{label}: segment {:?} -> {:?} penetrated obstacle in 3D or on walkable surface",
                    ab[0],
                    ab[1]
                );
            }
        };

        // 1. Pass 4 P1 #1(a): 100-poly curved ramp (`dx = 1 m`, slope step `0.00095` rad/poly ->
        //    pairwise `||Δn||^2 ~ 9e-7` bypassed the superseded Pass 3 `1e-6` check, cumulative
        //    rise `~4.71 m`) with obstacle at `(51.5, surf_y - 0.50, 5.0)` (`hy = 0.05` -> `y_hi`
        //    just above surface while straight chord flies at `~2.43 m`).
        {
            let n_steps = 100usize;
            let mut verts = Vec::with_capacity((n_steps + 1) * 2);
            let mut y = 0.0_f64;
            for k in 0..=n_steps {
                let x = k as f32;
                verts.push(Vec3::new(x, y as f32, 0.0));
                verts.push(Vec3::new(x, y as f32, 10.0));
                y += (k as f64) * 0.00095;
            }
            let mut polys = Vec::with_capacity(n_steps);
            for k in 0..n_steps {
                let b = (k * 2) as u32;
                polys.push(PolyInput::new(vec![b, b + 1, b + 3, b + 2]));
            }
            let curved = NavMesh::from_polys(verts, &polys).unwrap();
            let surf_y_51 = curved.poly_surface_y(51, 51.5, 5.0);
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(51.5, surf_y_51 - 0.50, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.2, 0.05, 1.5),
                true,
            )];
            let end_y = curved.poly_surface_y((n_steps - 1) as u32, 99.5, 5.0);
            let start = Vec3::new(0.5, 0.0, 5.0);
            let goal = Vec3::new(99.5, end_y, 5.0);
            let poly_at =
                |x: f32, _z: f32| (x.floor() as i32).clamp(0, (n_steps - 1) as i32) as u32;
            // Prove the helper non-vacuously rejects the flying direct chord `[start, goal]`.
            assert!(
                !segment_clears_surface(&curved, start, goal, &obs, 0.4, &poly_at),
                "sanity: flying 3D chord on 100-poly curved ramp must fail surface check"
            );
            let path = find_path(
                &curved,
                start,
                goal,
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &obs,
                    max_expansions: 512,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(path.status, PathStatus::Complete);
            assert!(
                path.waypoints.len() >= 3,
                "100-poly curved ramp must detour around surface obstacle, got {:?}",
                path.waypoints
            );
            verify_clear_on_surface(&curved, &path, &obs, 0.4, &poly_at, "100-poly curved ramp");
        }

        // 2. Pass 4 P1 #1(b): Single shallow `1250 m` hinge (both upward `+0.00096` and downward
        //    `-0.00096` -> `||Δn||^2 ~ 9.2e-7`, far elevation `±1.2 m`) with obstacle at
        //    `(1251.0, ∓0.5, 5.0)` (`hy = 0.05`), where a straight chord flies `0.55 m` above/below.
        for sign in [1.0_f32, -1.0_f32] {
            let far_y = sign * 1.2;
            let hinge = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(1250.0, 0.0, 10.0),
                    Vec3::new(1250.0, 0.0, 0.0),
                    Vec3::new(2500.0, far_y, 10.0),
                    Vec3::new(2500.0, far_y, 0.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(1251.0, -sign * 0.5, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.2, 0.05, 1.5),
                true,
            )];
            let start = Vec3::new(1.0, 0.0, 5.0);
            let goal = Vec3::new(2499.0, far_y, 5.0);
            let poly_at = |x: f32, _z: f32| if x < 1250.0 { 0 } else { 1 };
            assert!(
                !segment_clears_surface(&hinge, start, goal, &obs, 0.4, &poly_at),
                "sanity: flying 3D chord on 1250 m hinge must fail surface check"
            );
            let path = find_path(
                &hinge,
                start,
                goal,
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(path.status, PathStatus::Complete);
            assert!(
                path.waypoints.len() >= 3,
                "1250 m shallow hinge must detour around surface obstacle, got {:?}",
                path.waypoints
            );
            verify_clear_on_surface(
                &hinge,
                &path,
                &obs,
                0.4,
                &poly_at,
                if sign > 0.0 {
                    "1250m upward shallow hinge"
                } else {
                    "1250m downward shallow hinge"
                },
            );
        }

        // 3. Pass 4 P1 #1(c): Identical-normal twisted/saddle quads (`poly 0` and `poly 1` both
        //    have exact Newell normal `(0, 1, 0)`, while `poly 0`'s fan diagonal `v0-v2` drops
        //    to `y = 0.0`). Verify single-quad detour, two-quad detour, full-diagonal sealing,
        //    and overhead-above-trough underpass (emitting exact diagonal crease waypoints).
        {
            let saddle_verts = vec![
                Vec3::new(0.0, 0.0, 0.0),   // 0
                Vec3::new(0.0, 2.0, 10.0),  // 1
                Vec3::new(10.0, 0.0, 10.0), // 2
                Vec3::new(10.0, 2.0, 0.0),  // 3
                Vec3::new(20.0, 2.0, 10.0), // 4
                Vec3::new(20.0, 0.0, 0.0),  // 5
            ];
            let saddle_one = NavMesh::from_polys(
                saddle_verts[..4].to_vec(),
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let saddle_two = NavMesh::from_polys(
                saddle_verts,
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            let trough_obs = [ObstacleFootprint::from_pose(
                Vec3::new(5.0, -0.2, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 0.05, 1.5),
                true,
            )];

            // 3a. Single saddle quad detour around trough obstacle.
            let p_single = find_path(
                &saddle_one,
                Vec3::new(1.0, 0.8, 5.0),
                Vec3::new(9.0, 0.8, 5.0),
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &trough_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_single.status, PathStatus::Complete);
            verify_clear_on_surface(
                &saddle_one,
                &p_single,
                &trough_obs,
                0.4,
                &|_x, _z| 0,
                "single saddle quad trough detour",
            );

            // 3b. Two identical-normal saddle quads detour around trough obstacle on poly 0.
            let p_two = find_path(
                &saddle_two,
                Vec3::new(1.0, 0.8, 5.0),
                Vec3::new(19.0, 1.2, 5.0),
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &trough_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_two.status, PathStatus::Complete);
            verify_clear_on_surface(
                &saddle_two,
                &p_two,
                &trough_obs,
                0.4,
                &|x, _z| if x < 10.0 { 0 } else { 1 },
                "two saddle quads trough detour",
            );

            // 3c. Full-diagonal sealing wall along `x = z` trough (`y = -0.2, hy = 0.05 => y_hi = 0.35`)
            //     must return `Unreachable` even though the 3D straight chord at `y = 0.8` clears `0.35`.
            let diag_seal = [ObstacleFootprint::from_pose(
                Vec3::new(5.0, -0.2, 5.0),
                scrim_math::spatial::quat_from_rotation_y(-core::f32::consts::FRAC_PI_4),
                ObstacleShape::Box,
                Vec3::new(8.0, 0.05, 0.4),
                true,
            )];
            let p_sealed = find_path(
                &saddle_two,
                Vec3::new(1.0, 0.8, 5.0),
                Vec3::new(19.0, 1.2, 5.0),
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &diag_seal,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                p_sealed.status,
                PathStatus::Unreachable,
                "full-diagonal trough wall on saddle quad must seal the walkable surface"
            );

            // 3d. Overhead obstacle hovering at `y = 1.2` (`y_lo = 0.65`) strictly above the
            //     `y = 0.0` diagonal trough: path drops to crease `(5, 0, 5)` and stays clear in 3D.
            let overhead_obs = [ObstacleFootprint::from_pose(
                Vec3::new(5.0, 1.2, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 0.05, 1.5),
                true,
            )];
            let p_under = find_path(
                &saddle_one,
                Vec3::new(1.0, 0.8, 5.0),
                Vec3::new(9.0, 0.8, 5.0),
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &overhead_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_under.status, PathStatus::Complete);
            verify_clear_on_surface(
                &saddle_one,
                &p_under,
                &overhead_obs,
                0.4,
                &|_x, _z| 0,
                "single saddle quad overhead underpass",
            );
        }

        // 4. Pass 4 P2 #2: Sloped polygon where `start` and `end` both sit at `y = 0.0` (`z = 0`),
        //    while a narrow `0.015 m` two-cylinder throat sits uphill at `z = 6.0` (`y = 3.0`)
        //    behind a sealing downhill wall: `cyl_pairs` must filter against `poly.aabb_min/max.y`
        //    (not `[start.y, end.y]`) so the uphill cylinder throat is discovered.
        {
            let slope = NavMesh::from_polys(
                vec![
                    Vec3::new(-5.0, 0.0, 0.0),
                    Vec3::new(-5.0, 5.0, 10.0),
                    Vec3::new(5.0, 5.0, 10.0),
                    Vec3::new(5.0, 0.0, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            // Two cylinders at `x = 0`, `z = 6.0 ± 1.4075` (`r_obs = 1.0, r = 0.4 => ra = 1.4`,
            // gap `= 0.015 m`) with `y = 3.0` (`y_lo = 2.0, y_hi = 4.0`, completely disjoint from
            // `start.y = end.y = 0.0`!), flanked by boxes sealing `z in [0, 4.6]` and `[7.4, 10]`.
            let slope_obs = [
                ObstacleFootprint::from_pose(
                    Vec3::new(0.0, 1.0, 2.0),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 3.0, 2.8),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    Vec3::new(0.0, 4.5, 9.5),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 2.0, 2.5),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    Vec3::new(0.0, 2.3, 4.5925),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(1.0, 0.5, 1.0),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    Vec3::new(0.0, 3.7, 7.4075),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(1.0, 0.5, 1.0),
                    true,
                ),
            ];
            let p_slope = find_path(
                &slope,
                Vec3::new(-4.0, 0.25, 0.5),
                Vec3::new(4.0, 0.25, 0.5),
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &slope_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                p_slope.status,
                PathStatus::Complete,
                "uphill 0.015 m cylinder throat on sloped polygon must not be filtered out by start/end Y"
            );
            verify_clear_on_surface(
                &slope,
                &p_slope,
                &slope_obs,
                0.4,
                &|_x, _z| 0,
                "sloped uphill cylinder throat",
            );
        }

        // 5. Pass 5 P1 #1: `Partial` frontier advance on a non-planar saddle polygon must project
        //    `poly.center` onto `poly_surface_y` instead of terminating at floating `(5, 1, 5)`
        //    directly above an obstacle covering `(5, 0, 5)` on the diagonal trough.
        {
            let partial_saddle = NavMesh::from_polys(
                vec![
                    Vec3::new(-5.0, 0.0, 0.0),  // 0
                    Vec3::new(-5.0, 2.0, 10.0), // 1
                    Vec3::new(0.0, 2.0, 10.0),  // 2
                    Vec3::new(0.0, 0.0, 0.0),   // 3
                    Vec3::new(10.0, 0.0, 10.0), // 4
                    Vec3::new(10.0, 2.0, 0.0),  // 5
                    Vec3::new(20.0, 0.0, 10.0), // 6
                    Vec3::new(20.0, 2.0, 0.0),  // 7
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                    PolyInput::new(vec![5, 4, 6, 7]),
                ],
            )
            .unwrap();
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(5.0, -0.3, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 0.05, 0.5),
                true,
            )];
            let p_part = find_path(
                &partial_saddle,
                Vec3::new(-4.0, 1.0, 5.0),
                Vec3::new(19.0, 1.0, 5.0),
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &obs,
                    max_expansions: 2,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_part.status, PathStatus::Partial);
            verify_clear_on_surface(
                &partial_saddle,
                &p_part,
                &obs,
                0.4,
                &|x, _z| {
                    if x < 0.0 {
                        0
                    } else if x < 10.0 {
                        1
                    } else {
                        2
                    }
                },
                "Partial frontier on non-planar saddle",
            );
        }

        // 6. Pass 5 P1 #2: Large `100_000 m` saddle quad where `start` sits one `f32` ULP before
        //    the diagonal (`t ~ 7.8e-8 < 1e-7`): must NOT drop the diagonal crease breakpoint.
        {
            let huge_saddle = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 100_000.0, 100_000.0),
                    Vec3::new(100_000.0, 0.0, 100_000.0),
                    Vec3::new(100_000.0, 100_000.0, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let start_x = 50_000.0_f32.next_down();
            let start_y = huge_saddle.poly_surface_y(0, start_x, 50_000.0);
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(50_000.0, -0.497, 50_000.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.002, 0.0, 1.0),
                true,
            )];
            let p_huge = find_path(
                &huge_saddle,
                Vec3::new(start_x, start_y, 50_000.0),
                Vec3::new(100_000.0, 50_000.0, 50_000.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_huge.status, PathStatus::Complete);
            // Verify the direct chord `[start, goal]` was NOT accepted across the crease obstacle.
            assert!(
                p_huge.waypoints.len() >= 3,
                "100_000 m saddle diagonal crease must trigger detour, got {:?}",
                p_huge.waypoints
            );
            verify_clear_on_surface(
                &huge_saddle,
                &p_huge,
                &obs,
                0.0,
                &|_x, _z| 0,
                "100_000 m saddle diagonal crease",
            );
        }

        // 7. Pass 5 P1 #3: Steep twisted quad (`normal.y ~ 0.001 >= 1e-3`, `v3.y = 999.019`)
        //    has perpendicular vertex error `9.5e-6 <= 1e-5` yet `9.5 mm` vertical deviation:
        //    `poly_is_planar` must reject it and `find_path` must not fly over a thin trough obstacle.
        {
            let steep_quad = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(1.0, 999.0, 10.0),
                    Vec3::new(1.0, 999.019, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            assert!(
                !poly_is_planar(steep_quad.vertices(), &steep_quad.polys()[0]),
                "steep twisted quad with 9.5 mm vertical deviation must not classify as planar"
            );
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(0.5, 499.002, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(2e-6, 0.0, 1.0),
                true,
            )];
            let p_steep = find_path(
                &steep_quad,
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(1.0, 999.0095, 5.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_steep.status, PathStatus::Complete);
            verify_clear_on_surface(
                &steep_quad,
                &p_steep,
                &obs,
                0.0,
                &|_x, _z| 0,
                "steep twisted quad vertical deviation",
            );
        }

        // 8. Pass 6 P1 #1: `< 0.5 ULP` steep vertical diagonal crease at `50_000 m` where
        //    quantized `(x, z)` rounds onto `a` (forward) or `b` (reverse) while `y` drops `0.976 m`.
        //    Must preserve the vertical drop and detour around the surface obstacle in BOTH directions.
        {
            let cliff_quad = NavMesh::from_polys(
                vec![
                    Vec3::new(50_000.0, 0.0, 50_000.0),
                    Vec3::new(50_000.0, 0.0, 60_000.0),
                    Vec3::new(50_001.0_f32.next_up(), 0.0, 60_000.0),
                    Vec3::new(50_001.0, 500.0, 50_000.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            assert!(!poly_is_planar(
                cliff_quad.vertices(),
                &cliff_quad.polys()[0]
            ));
            let ax = 50_000.5_f32 + 1.0 / 256.0;
            let az = 55_000.0_f32 + 3.0 / 256.0;
            let a_y = cliff_quad.poly_surface_y(0, ax, az);
            assert!(
                a_y > 0.5,
                "expected point a on steep upper triangle (y > 0.5), got {a_y}"
            );
            let a = Vec3::new(ax, a_y, az);
            let b = Vec3::new(50_000.0, 0.0, az);
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(50_000.25, -0.3, az),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.1, 0.0, 1.0),
                true,
            )];
            for (label, s_pt, e_pt) in [
                ("<0.5 ULP steep diagonal drop forward", a, b),
                ("<0.5 ULP steep diagonal drop reverse", b, a),
            ] {
                assert!(
                    !segment_clears_surface(&cliff_quad, s_pt, e_pt, &obs, 0.0, &|_x, _z| 0),
                    "sanity: flying direct chord for {label} must fail surface check"
                );
                let p_cliff = find_path(
                    &cliff_quad,
                    s_pt,
                    e_pt,
                    &PathQuery {
                        agent_radius: 0.0,
                        obstacles: &obs,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(p_cliff.status, PathStatus::Complete, "{label}");
                assert!(
                    p_cliff.waypoints.len() >= 3,
                    "{label}: must detour around surface obstacle, got {:?}",
                    p_cliff.waypoints
                );
                verify_clear_on_surface(&cliff_quad, &p_cliff, &obs, 0.0, &|_x, _z| 0, label);
            }
        }

        // 9. Pass 6 P2 #1: Near-origin `19 µm` warped quad (`v3.y = 1.9e-5`) must NOT classify
        //    as planar under quantization-scaled `poly_coplanar_with_plane`.
        {
            let micro_warp = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 10.0),
                    Vec3::new(10.0, 1.9e-5, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            assert!(
                !poly_is_planar(micro_warp.vertices(), &micro_warp.polys()[0]),
                "near-origin 19 um warped quad must not classify as planar"
            );
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(5.0, -0.499_998, 5.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.1, 0.0, 1.0),
                true,
            )];
            let p_micro = find_path(
                &micro_warp,
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(10.0, 9.5e-6, 5.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_micro.status, PathStatus::Complete);
            verify_clear_on_surface(
                &micro_warp,
                &p_micro,
                &obs,
                0.0,
                &|_x, _z| 0,
                "near-origin 19 um warped quad",
            );
        }

        // 10. Pass 7 P1 #1: `10 m` quad with `v0.z = 1e-16` where unguarded `f64` subtraction
        //     cancelled `wx * ez - wz * ex == 0.0` and dropped the diagonal crease drop from
        //     `y = 5.0` to `y = 0.0`. Exact `orient2d_sign` + `tri_area_xz_exact_f64` must
        //     preserve the crease and detour around `(7.4, -0.4, 7.5)` in BOTH directions.
        {
            let cancel_quad = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 1e-16),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 10.0),
                    Vec3::new(5.0, 10.0, 5.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let a = Vec3::new(7.5, 5.0, 7.5);
            let b = Vec3::new(2.5, 0.0, 7.5);
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(7.4, -0.4, 7.5),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 0.0, 1.0),
                true,
            )];
            for (label, s_pt, e_pt) in [
                ("10m 1e-16 cancellation diagonal forward", a, b),
                ("10m 1e-16 cancellation diagonal reverse", b, a),
            ] {
                assert!(
                    !segment_clears_surface(&cancel_quad, s_pt, e_pt, &obs, 0.0, &|_x, _z| 0),
                    "sanity: flying direct chord for {label} must fail surface check"
                );
                let p_cancel = find_path(
                    &cancel_quad,
                    s_pt,
                    e_pt,
                    &PathQuery {
                        agent_radius: 0.0,
                        obstacles: &obs,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(p_cancel.status, PathStatus::Complete, "{label}");
                assert!(
                    p_cancel.waypoints.len() >= 3,
                    "{label}: must detour around blocking wall, got {:?}",
                    p_cancel.waypoints
                );
                verify_clear_on_surface(&cancel_quad, &p_cancel, &obs, 0.0, &|_x, _z| 0, label);
            }
        }

        // 11. Pass 7 P2 #3 (non-vacuous): Non-planar `poly 0` stitched along flat `x = 10` to
        //     planar `poly 1`, sealed across `x in [4.0, 9.9998]` by south/north walls with a
        //     `0.0012 m` gap (`z in (4.9998, 5.001)`) plus a tiny exit lip (`x in [9.998, 9.9999]`,
        //     `z in [4.99978, 5.00002]`). The lip blocks the straight chord from the west entry to
        //     `st.step_pos = (10.0, 0.0, 5.0)`, forcing a turn at the south wall's clamped narrow
        //     NE corner `(10.0, 0.0, 5.00005)` (`5e-5 m`, `len_sq = 2.5e-9 <= 1e-8` from `st.step_pos`).
        //     When `poly 1` is open, portal refinement aligns the crossing directly at `~5.00005`;
        //     when a 4th blocker in `poly 1` blocks that exit, BOTH distinct sub-100µm waypoints
        //     must be preserved without merging away the safe portal crossing.
        {
            let stitched = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.5, 10.0),
                    Vec3::new(10.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 0.0),
                    Vec3::new(20.0, 0.0, 10.0),
                    Vec3::new(20.0, 0.0, 0.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            assert!(!poly_is_planar(stitched.vertices(), &stitched.polys()[0]));
            assert!(poly_is_planar(stitched.vertices(), &stitched.polys()[1]));
            let obs = [
                // South wall: `x in [4.0, 9.9998], z in [-1.0, 4.9998]` -> narrow `+2.5e-4` NE
                // corner `(10.00005, 5.00005)` clamps to `(10.0, 0.0, 5.00005)`.
                ObstacleFootprint::from_pose(
                    Vec3::new(6.9999, 0.0, 1.9999),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(2.9999, 1.0, 2.9999),
                    true,
                ),
                // North wall: `x in [4.0, 9.9998], z in [5.001, 11.0]` (`0.0012 m` gap).
                ObstacleFootprint::from_pose(
                    Vec3::new(6.9999, 0.0, 8.0005),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(2.9999, 1.0, 2.9995),
                    true,
                ),
                // Exit lip: `x in [9.998, 9.9999], z in [4.99978, 5.00002]` blocks direct line
                // from `(3.99975, 5.00005)` to `(10.0, 5.0)` while leaving `(10.0, 5.00005)` and
                // `(10.0, 5.0)` clear.
                ObstacleFootprint::from_pose(
                    Vec3::new(9.99895, 0.0, 4.9999),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.00095, 1.0, 0.00012),
                    true,
                ),
            ];
            let p_stitch = find_path(
                &stitched,
                Vec3::new(1.0, stitched.poly_surface_y(0, 1.0, 2.0), 2.0),
                Vec3::new(19.0, 0.0, 5.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_stitch.status, PathStatus::Complete);
            let has_near_portal_corner = p_stitch
                .waypoints
                .iter()
                .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z > 5.00002 && w.z < 5.0001);
            assert!(
                has_near_portal_corner,
                "expected refined portal crossing at (10.0, 0, ~5.00005) clearing the exit lip, got {:?}",
                p_stitch.waypoints
            );
            verify_clear_on_surface(
                &stitched,
                &p_stitch,
                &obs,
                0.0,
                &|x, _z| if x < 10.0 { 0 } else { 1 },
                "non-planar poly 0 near-portal detour stitched to planar poly 1",
            );

            // When a 4th blocker in `poly 1` blocks the refined crossing at `(10.0, 0, 5.00005)`,
            // portal refinement must reject the blocked candidate and preserve BOTH the `5e-5 m`
            // corner `(10.0, 0.0, 5.00005)` and the safe portal midpoint `(10.0, 0.0, 5.0)`.
            let obs_stitched_blocked = [
                obs[0],
                obs[1],
                obs[2],
                ObstacleFootprint::from_pose(
                    Vec3::new(10.00105, 0.0, 5.00011),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.00095, 1.0, 0.00009),
                    true,
                ),
            ];
            let p_stitch_blocked = find_path(
                &stitched,
                Vec3::new(1.0, stitched.poly_surface_y(0, 1.0, 2.0), 2.0),
                Vec3::new(19.0, 0.0, 5.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs_stitched_blocked,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_stitch_blocked.status, PathStatus::Complete);
            assert!(
                p_stitch_blocked
                    .waypoints
                    .iter()
                    .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z > 5.00002 && w.z < 5.0001)
                    && p_stitch_blocked
                        .waypoints
                        .iter()
                        .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z >= 5.0 - 1e-6 && w.z <= 5.00002),
                "expected both near-portal corner (10.0, 0, ~5.00005) and south-of-blocker crossing (10.0, 0, z <= 5.00002), got {:?}",
                p_stitch_blocked.waypoints
            );
            verify_clear_on_surface(
                &stitched,
                &p_stitch_blocked,
                &obs_stitched_blocked,
                0.0,
                &|x, _z| if x < 10.0 { 0 } else { 1 },
                "non-planar poly 0 near-portal detour with poly 1 blocker",
            );

            // 11b. Pass 9 P0 #1 Counterexample 1: Single flat planar polygon with the exact same
            //      3 walls, queried in reverse from `(10.0, 0.0, 5.0)` to `(1.0, 0.0, 5.0)`:
            //      the `5e-5 m` corner `(10.0, 0.0, 5.00005)` (`len_sq = 2.5e-9 <= 1e-8`) must NOT
            //      be dropped by `push_safe_chain_point` or `shortcut_safe_chain`.
            let flat_single = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            assert!(poly_is_planar(
                flat_single.vertices(),
                &flat_single.polys()[0]
            ));
            let p_flat_rev = find_path(
                &flat_single,
                Vec3::new(10.0, 0.0, 5.0),
                Vec3::new(1.0, 0.0, 5.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_flat_rev.status, PathStatus::Complete);
            assert!(
                p_flat_rev
                    .waypoints
                    .iter()
                    .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z > 5.00002 && w.z < 5.0001)
                    && p_flat_rev
                        .waypoints
                        .iter()
                        .any(|w| (w.x - 10.0).abs() <= 1e-6 && (w.z - 5.0).abs() <= 1e-6),
                "expected both start (10, 0, 5) and near corner (10, 0, ~5.00005), got {:?}",
                p_flat_rev.waypoints
            );
            verify_clear_on_surface(
                &flat_single,
                &p_flat_rev,
                &obs,
                0.0,
                &|_x, _z| 0,
                "single flat planar poly reversed near-start detour",
            );

            // 11c. Pass 9 P0 #1 Counterexample 2: Flat planar `poly 0` stitched to sloped planar
            //      `poly 1` (`y = 0.1 * (x - 10)`) with a 4th blocker in `poly 1` whose west face
            //      at `z in [5.00002, 5.0002]` would be penetrated if `st.step_pos = (10, 0, 5)`
            //      were merged into `(10, 0, 5.00005)`.
            let planar_hinge = NavMesh::from_polys(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 10.0),
                    Vec3::new(10.0, 0.0, 0.0),
                    Vec3::new(20.0, 1.0, 10.0),
                    Vec3::new(20.0, 1.0, 0.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![3, 2, 4, 5]),
                ],
            )
            .unwrap();
            assert!(poly_is_planar(
                planar_hinge.vertices(),
                &planar_hinge.polys()[0]
            ));
            assert!(poly_is_planar(
                planar_hinge.vertices(),
                &planar_hinge.polys()[1]
            ));
            let obs_hinge = [
                obs[0],
                obs[1],
                obs[2],
                ObstacleFootprint::from_pose(
                    Vec3::new(10.00105, 0.0, 5.00011),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.00095, 1.0, 0.00009),
                    true,
                ),
            ];
            let p_hinge = find_path(
                &planar_hinge,
                Vec3::new(1.0, 0.0, 2.0),
                Vec3::new(19.0, 0.9, 5.0),
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs_hinge,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_hinge.status, PathStatus::Complete);
            assert!(
                p_hinge
                    .waypoints
                    .iter()
                    .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z > 5.00002 && w.z < 5.0001)
                    && p_hinge
                        .waypoints
                        .iter()
                        .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z >= 5.0 - 1e-6 && w.z <= 5.00002),
                "expected both near-portal corner (10, 0, ~5.00005) and south-of-blocker crossing (10, 0, z <= 5.00002), got {:?}",
                p_hinge.waypoints
            );
            verify_clear_on_surface(
                &planar_hinge,
                &p_hinge,
                &obs_hinge,
                0.0,
                &|x, _z| if x < 10.0 { 0 } else { 1 },
                "planar hinged two-poly near-portal detour",
            );

            // 11d. Pass 10 P1 #1: Valid `2.5e-4 m` detour corner landing `< 1e-5 m` (`~5.72e-6 m`)
            //      from `start = (10.0, 0.0, 5.0)` must NOT be dropped by `try_push_candidate`.
            {
                let z_lip_lo = 5.0_f32 - 1.0 / 4096.0 + 1.0 / 32768.0;
                let z_lip_hi = 5.0_f32 + 1.0 / 262_144.0;
                let obs_sub10um = [
                    ObstacleFootprint::from_pose(
                        Vec3::new(7.0, 0.0, 2.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(3.0, 1.0, 3.0 - 1.0 / 4096.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(7.0, 0.0, 8.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(3.0, 1.0, 3.0 - 1.0 / 4096.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(9.99895, 0.0, 0.5 * (z_lip_lo + z_lip_hi)),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(0.00095, 1.0, 0.5 * (z_lip_hi - z_lip_lo)),
                        true,
                    ),
                ];
                let p_sub10um = find_path(
                    &flat_single,
                    Vec3::new(10.0, 0.0, 5.0),
                    Vec3::new(1.0, 0.0, 5.0),
                    &PathQuery {
                        agent_radius: 0.0,
                        obstacles: &obs_sub10um,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(
                    p_sub10um.status,
                    PathStatus::Complete,
                    "488 um clear corridor with ~5.72e-6 m start-adjacent detour corner must remain Complete"
                );
                assert!(
                    p_sub10um
                        .waypoints
                        .iter()
                        .any(|w| (w.x - 10.0).abs() <= 1e-6 && w.z > z_lip_hi && w.z < 5.00001),
                    "expected sub-10um corner near (10.0, 0, ~5.0000057), got {:?}",
                    p_sub10um.waypoints
                );
                verify_clear_on_surface(
                    &flat_single,
                    &p_sub10um,
                    &obs_sub10um,
                    0.0,
                    &|_x, _z| 0,
                    "sub-10um detour corner preservation",
                );
            }

            // 11e. Pass 10 P1 #2: Two-cylinder doorway split-invariance across the `sqrt(2)`
            //      bounding-square blind spot (`r = 1.0 m, gap = 0.09 m` and `r = 10.0 m, gap = 1.0 m`).
            {
                let cyl_split_mesh = |x_min: f32, x_split: f32, x_max: f32, z_half: f32| {
                    NavMesh::from_polys(
                        vec![
                            Vec3::new(x_min, 0.0, -z_half),
                            Vec3::new(x_min, 0.0, z_half),
                            Vec3::new(x_split, 0.0, z_half),
                            Vec3::new(x_split, 0.0, -z_half),
                            Vec3::new(x_max, 0.0, z_half),
                            Vec3::new(x_max, 0.0, -z_half),
                        ],
                        &[
                            PolyInput::new(vec![0, 1, 2, 3]),
                            PolyInput::new(vec![3, 2, 4, 5]),
                        ],
                    )
                    .unwrap()
                };
                // Case A: `r = 1.0, agent_radius = 0.4` (`ra = rb = 1.4`), `gap = 0.09 m`.
                let obs_med = [
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, -1.445),
                        Quat::IDENTITY,
                        ObstacleShape::Cylinder,
                        Vec3::new(1.0, 1.0, 1.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, 1.445),
                        Quat::IDENTITY,
                        ObstacleShape::Cylinder,
                        Vec3::new(1.0, 1.0, 1.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, -4.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(0.5, 1.0, 2.5),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, 4.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(0.5, 1.0, 2.5),
                        true,
                    ),
                ];
                for (x_split, label) in [
                    (3.0_f32, "r=1.0 gap=0.09m interior doorway"),
                    (0.0_f32, "r=1.0 gap=0.09m portal doorway"),
                ] {
                    let mesh = cyl_split_mesh(-5.0, x_split, 7.0, 5.0);
                    let path = find_path(
                        &mesh,
                        Vec3::new(-4.0, 0.0, -3.0),
                        Vec3::new(6.0, 0.0, 3.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_med,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(path.status, PathStatus::Complete, "{label}");
                    verify_clear_on_surface(
                        &mesh,
                        &path,
                        &obs_med,
                        0.4,
                        &|x, _z| if x < x_split { 0 } else { 1 },
                        label,
                    );
                }

                // Case B: `r = 10.0, agent_radius = 0.4` (`ra = rb = 10.4`), `gap = 1.0 m`.
                let obs_silo = [
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, -10.9),
                        Quat::IDENTITY,
                        ObstacleShape::Cylinder,
                        Vec3::new(10.0, 1.0, 10.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, 10.9),
                        Quat::IDENTITY,
                        ObstacleShape::Cylinder,
                        Vec3::new(10.0, 1.0, 10.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, -19.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(2.0, 1.0, 10.0),
                        true,
                    ),
                    ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, 19.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(2.0, 1.0, 10.0),
                        true,
                    ),
                ];
                for (x_split, label) in [
                    (15.0_f32, "r=10.0 gap=1.0m interior doorway"),
                    (0.0_f32, "r=10.0 gap=1.0m portal doorway"),
                ] {
                    let mesh = cyl_split_mesh(-25.0, x_split, 25.0, 25.0);
                    let path = find_path(
                        &mesh,
                        Vec3::new(-20.0, 0.0, -15.0),
                        Vec3::new(20.0, 0.0, 15.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_silo,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(path.status, PathStatus::Complete, "{label}");
                    verify_clear_on_surface(
                        &mesh,
                        &path,
                        &obs_silo,
                        0.4,
                        &|x, _z| if x < x_split { 0 } else { 1 },
                        label,
                    );
                }
                // 11f. Pass 11 P1 #1 (provably non-vacuous): Cluttered wide-open small cylinders
                //      (`r = 0.05, agent_radius = 0.4 => ra = 0.45`, `max_throat_gap ≈ 0.236 m`,
                //      `gap ∈ [0.30, 0.353] m`) closer to `[start, pass_mid]` must NOT starve a
                //      genuine `0.015 m` doorway (`r = 1.0 => ra = 1.4`) whose Pass 1–4 corners
                //      all fail (`solve_leg_dijkstra == None`).
                {
                    let obs_clutter = [
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, 5.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 3.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, -5.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 3.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, 1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, -1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        // 5 small clutter cylinders (`ra = 0.45`, gaps `0.30..0.353 m > 0.236 m`)
                        // clustered near `[(-5, -3.5), (6, 0)]` at `z <= -2.2` so they precede
                        // the doorway in proximity order without aligning corners with `z = 0`.
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.4, 0.0, -2.2),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-3.2, 0.0, -2.2),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-3.8, 0.0, -3.3),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-2.6, 0.0, -3.3),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-3.2, 0.0, -4.4),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                    ];
                    let start_c = Vec3::new(-5.0, 0.0, -3.5);
                    let goal_c = Vec3::new(7.0, 0.0, 2.0);
                    // Non-vacuous check: verify neither Pass 1–3 (`+0.15` + poly verts) nor Pass 4
                    // (`+0.02` + poly verts) nor the combined `MAX_DETOUR_CANDIDATES` Pass 1–4 set
                    // can open the `0.015 m` interior doorway on `poly 0` without `throat_pairs`.
                    {
                        let interior_mesh = cyl_split_mesh(-10.0, 6.0, 10.0, 7.0);
                        let end_mid = Vec3::new(6.0, 0.0, 0.0);
                        let seg_dir = try_normalize_xz(end_mid - start_c).unwrap_or(Vec3::X);
                        let seg_perp = Vec3::new(-seg_dir.z, 0.0, seg_dir.x);
                        let all_local: Vec<usize> = (0..obs_clutter.len()).collect();
                        for extras in [
                            &[0.15_f32][..],
                            &[0.02_f32][..],
                            &[0.15_f32, 0.02_f32][..],
                            &[2.5e-4_f32][..],
                        ] {
                            let mut pass14 = Vec::new();
                            for &vi in &interior_mesh.polys()[0].verts {
                                let v = interior_mesh.vertices()[vi as usize];
                                if !point_blocked_by_obs_indices(&obs_clutter, &all_local, v, 0.4)
                                    && pass14.len() < MAX_DETOUR_CANDIDATES
                                {
                                    pass14.push(v);
                                }
                            }
                            for &extra in extras {
                                for o in &obs_clutter {
                                    if let Some(cs) =
                                        obstacle_detour_corners_xz(o, seg_dir, seg_perp, 0.4, extra)
                                    {
                                        for (rx, rz) in cs {
                                            if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                                break;
                                            }
                                            let (p, _) = interior_mesh
                                                .closest_point_on_poly(0, Vec3::new(rx, 0.0, rz));
                                            if !point_blocked_by_obs_indices(
                                                &obs_clutter,
                                                &all_local,
                                                p,
                                                0.4,
                                            ) && !pass14
                                                .iter()
                                                .any(|&c| c.x == p.x && c.z == p.z)
                                            {
                                                pass14.push(p);
                                            }
                                        }
                                    }
                                }
                            }
                            assert!(
                                solve_leg_dijkstra(
                                    &interior_mesh,
                                    0,
                                    true,
                                    start_c,
                                    end_mid,
                                    &pass14,
                                    &all_local,
                                    &obs_clutter,
                                    0.4,
                                )
                                .is_none(),
                                "11f must genuinely require narrow-gap throat_pairs (Pass 1-4 extras={extras:?} must fail)"
                            );
                        }
                    }
                    for (x_split, label) in [
                        (6.0_f32, "cluttered 0.015m doorway (interior)"),
                        (0.0_f32, "cluttered 0.015m doorway (portal)"),
                    ] {
                        let mesh = cyl_split_mesh(-10.0, x_split, 10.0, 7.0);
                        let path = find_path(
                            &mesh,
                            start_c,
                            goal_c,
                            &PathQuery {
                                agent_radius: 0.4,
                                obstacles: &obs_clutter,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                        assert_eq!(path.status, PathStatus::Complete, "{label}");
                        verify_clear_on_surface(
                            &mesh,
                            &path,
                            &obs_clutter,
                            0.4,
                            &|x, _z| if x < x_split { 0 } else { 1 },
                            label,
                        );
                    }
                }

                // 11h. Pass 12 P1 #2: On a 16-vertex convex polygon (`candidates.len() == 16` after
                //      `push_poly_verts`), wall-embedded bollard pairs whose throat midpoints lie
                //      inside the wall (`gap = 0.005 m`) must NOT burn `throat_cap = 24` flank slots
                //      and starve a genuine `0.015 m` doorway.
                {
                    let poly16_mesh = NavMesh::from_polys(
                        vec![
                            Vec3::new(-10.5, 0.0, -1.5), // 0
                            Vec3::new(-10.5, 0.0, 1.5),  // 1
                            Vec3::new(-10.2, 0.0, 4.0),  // 2
                            Vec3::new(-9.3, 0.0, 6.0),   // 3
                            Vec3::new(-7.5, 0.0, 7.1),   // 4
                            Vec3::new(-4.5, 0.0, 7.6),   // 5
                            Vec3::new(-1.2, 0.0, 7.8),   // 6
                            Vec3::new(2.0, 0.0, 7.6),    // 7
                            Vec3::new(6.0, 0.0, 7.0),    // 8 (portal north)
                            Vec3::new(6.0, 0.0, -7.0),   // 9 (portal south)
                            Vec3::new(2.0, 0.0, -7.6),   // 10
                            Vec3::new(-1.2, 0.0, -7.8),  // 11
                            Vec3::new(-4.5, 0.0, -7.6),  // 12
                            Vec3::new(-7.5, 0.0, -7.1),  // 13
                            Vec3::new(-9.3, 0.0, -6.0),  // 14
                            Vec3::new(-10.2, 0.0, -4.0), // 15
                            Vec3::new(10.0, 0.0, 7.0),   // 16
                            Vec3::new(10.0, 0.0, -7.0),  // 17
                        ],
                        &[
                            PolyInput::new((0..16).collect()),
                            PolyInput::new(vec![9, 8, 16, 17]),
                        ],
                    )
                    .unwrap();
                    assert_eq!(poly16_mesh.polys()[0].verts.len(), 16);
                    let obs_bollards = [
                        // Flanking boxes sealing `|z| in [1.1, 8.9]` at `x in [-0.9, 0.9]`.
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, 5.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 3.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, -5.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 3.5),
                            true,
                        ),
                        // Genuine `0.015 m` doorway cylinders (`r = 1.0, agent_radius = 0.4 => ra = 1.4`).
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, 1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(0.0, 0.0, -1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        // Wall box embedding 4 bollards (`gap = 0.005 m` between adjacent bollards,
                        // every midpoint sealed inside `wall_box`).
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.0, 0.0, 4.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(3.0, 1.0, 0.04),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-5.0, 0.0, 4.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.095, 0.0, 4.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-3.19, 0.0, 4.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-2.285, 0.0, 4.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 1.0, 0.05),
                            true,
                        ),
                    ];
                    let all_local: Vec<usize> = (0..obs_bollards.len()).collect();
                    let unblocked_verts = poly16_mesh.polys()[0]
                        .verts
                        .iter()
                        .filter(|&&vi| {
                            !point_blocked_by_obs_indices(
                                &obs_bollards,
                                &all_local,
                                poly16_mesh.vertices()[vi as usize],
                                0.4,
                            )
                        })
                        .count();
                    assert_eq!(
                        unblocked_verts, 16,
                        "all 16 vertices of poly 0 must be unblocked so 3 sealed bollard pairs would overflow throat_cap=24"
                    );
                    let start_b = Vec3::new(-5.0, 0.0, -3.5);
                    let end_mid = Vec3::new(6.0, 0.0, 0.0);
                    let seg_dir = try_normalize_xz(end_mid - start_b).unwrap_or(Vec3::X);
                    let seg_perp = Vec3::new(-seg_dir.z, 0.0, seg_dir.x);
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &poly16_mesh.polys()[0].verts {
                            pass14.push(poly16_mesh.vertices()[vi as usize]);
                        }
                        for &extra in extras {
                            for o in &obs_bollards {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, seg_dir, seg_perp, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let (p, _) = poly16_mesh
                                            .closest_point_on_poly(0, Vec3::new(rx, 0.0, rz));
                                        if !point_blocked_by_obs_indices(
                                            &obs_bollards,
                                            &all_local,
                                            p,
                                            0.4,
                                        ) && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &poly16_mesh,
                                0,
                                true,
                                start_b,
                                end_mid,
                                &pass14,
                                &all_local,
                                &obs_bollards,
                                0.4,
                            )
                            .is_none(),
                            "11h must genuinely require narrow-gap throat_pairs (Pass 1-4 extras={extras:?} must fail)"
                        );
                    }
                    let path_b = find_path(
                        &poly16_mesh,
                        start_b,
                        Vec3::new(7.0, 0.0, 2.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_bollards,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_b.status,
                        PathStatus::Complete,
                        "wall-embedded bollard pairs must not starve genuine 0.015m doorway on 16-vertex poly"
                    );
                    verify_clear_on_surface(
                        &poly16_mesh,
                        &path_b,
                        &obs_bollards,
                        0.4,
                        &|x, _z| if x < 6.0 { 0 } else { 1 },
                        "16-vertex wall-embedded bollards with 0.015m doorway",
                    );
                }

                // 11i & 11j. Pass 13 P1 #1 & #2: Off-polygon exterior bollard pairs (whose
                //            midpoints would clamp onto the boundary edge) AND under-ramp
                //            bollard pairs (overlapping `poly.aabb_y` but strictly below the
                //            local ramp surface `poly_surface_y`) must BOTH be filtered out
                //            before burning `throat_cap = 24` slots on a 16-vertex polygon.
                {
                    let poly16_xz: [(f32, f32); 16] = [
                        (-15.0, 7.8),
                        (6.0, 7.8),
                        (6.0, -7.8),
                        (3.0, -8.2),
                        (0.0, -8.5),
                        (-3.0, -8.7),
                        (-6.0, -8.75),
                        (-9.0, -8.6),
                        (-11.5, -8.1),
                        (-13.5, -7.1),
                        (-14.7, -5.5),
                        (-15.3, -3.5),
                        (-15.6, -1.0),
                        (-15.6, 1.5),
                        (-15.4, 4.0),
                        (-15.2, 6.0),
                    ];
                    // 11i: Flat 16-gon with exterior wall-embedded bollard array north of `z = 7.8`.
                    let mut ext_verts: Vec<Vec3> = poly16_xz
                        .iter()
                        .map(|&(x, z)| Vec3::new(x, 0.0, z))
                        .collect();
                    ext_verts.push(Vec3::new(10.0, 0.0, 7.8)); // 16
                    ext_verts.push(Vec3::new(10.0, 0.0, -7.8)); // 17
                    let ext_mesh = NavMesh::from_polys(
                        ext_verts,
                        &[
                            PolyInput::new((0..16).collect()),
                            PolyInput::new(vec![2, 1, 16, 17]),
                        ],
                    )
                    .unwrap();
                    assert_eq!(ext_mesh.polys()[0].verts.len(), 16);
                    let obs_ext = [
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, 5.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 3.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, -5.5),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 4.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, 1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, -1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        // Standalone exterior bollards (`z = 9.0 > 7.8`, `ra = 1.4` overlaps the
                        // north boundary edge so all 4 pass `cyl_candidates` pre-filtering, while
                        // their three `0.005 m` pair midpoints at `z = 9.0` and boundary clamps at
                        // `z = 7.8` are unblocked and ONLY rejected by `is_in_poly_xz_exact`).
                        ObstacleFootprint::from_pose(
                            Vec3::new(-12.0, 0.0, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-9.195, 0.0, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-6.39, 0.0, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-3.585, 0.0, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                    ];
                    let all_ext: Vec<usize> = (0..obs_ext.len()).collect();
                    for mx in [-10.5975_f32, -7.7925, -4.9875] {
                        assert!(
                            !ext_mesh.is_in_poly_xz_exact(0, mx as f64, 9.0),
                            "11i exterior midpoint ({mx}, 9.0) must lie outside poly 0"
                        );
                        assert!(
                            !point_blocked_by_obs_indices(
                                &obs_ext,
                                &all_ext,
                                Vec3::new(mx, 0.0, 9.0),
                                0.4,
                            ),
                            "11i exterior midpoint ({mx}, 9.0) must be unblocked so is_in_poly_xz_exact is non-vacuous"
                        );
                        assert!(
                            !point_blocked_by_obs_indices(
                                &obs_ext,
                                &all_ext,
                                Vec3::new(mx, 0.0, 7.8),
                                0.4,
                            ),
                            "11i clamped exterior midpoint ({mx}, 7.8) must be unblocked"
                        );
                    }
                    assert_eq!(
                        ext_mesh.polys()[0]
                            .verts
                            .iter()
                            .filter(|&&vi| {
                                !point_blocked_by_obs_indices(
                                    &obs_ext,
                                    &all_ext,
                                    ext_mesh.vertices()[vi as usize],
                                    0.4,
                                )
                            })
                            .count(),
                        16
                    );
                    let start_ext = Vec3::new(-5.0, 0.0, -3.5);
                    let end_ext = Vec3::new(6.0, 0.0, 0.0);
                    let dir_ext = try_normalize_xz(end_ext - start_ext).unwrap_or(Vec3::X);
                    let perp_ext = Vec3::new(-dir_ext.z, 0.0, dir_ext.x);
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &ext_mesh.polys()[0].verts {
                            pass14.push(ext_mesh.vertices()[vi as usize]);
                        }
                        for &extra in extras {
                            for o in &obs_ext {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_ext, perp_ext, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let (p, _) = ext_mesh
                                            .closest_point_on_poly(0, Vec3::new(rx, 0.0, rz));
                                        if !point_blocked_by_obs_indices(&obs_ext, &all_ext, p, 0.4)
                                            && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &ext_mesh, 0, true, start_ext, end_ext, &pass14, &all_ext,
                                &obs_ext, 0.4,
                            )
                            .is_none(),
                            "11i Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_ext = find_path(
                        &ext_mesh,
                        start_ext,
                        Vec3::new(8.0, 0.0, 2.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_ext,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_ext.status,
                        PathStatus::Complete,
                        "exterior standalone bollards must not clamp into poly 0 and starve throat_cap"
                    );
                    verify_clear_on_surface(
                        &ext_mesh,
                        &path_ext,
                        &obs_ext,
                        0.4,
                        &|x, _z| if x < 6.0 { 0 } else { 1 },
                        "16-vertex exterior bollards with 0.015m doorway",
                    );

                    // 11j: Sloped planar ramp `y = x` stitched to flat `y = 6.0` with under-ramp
                    //      bollard row at `y = -8.0` strictly below surface `y = -4.0`.
                    let mut ramp_verts: Vec<Vec3> =
                        poly16_xz.iter().map(|&(x, z)| Vec3::new(x, x, z)).collect();
                    ramp_verts.push(Vec3::new(10.0, 6.0, 7.8)); // 16
                    ramp_verts.push(Vec3::new(10.0, 6.0, -7.8)); // 17
                    let ramp_mesh = NavMesh::from_polys(
                        ramp_verts,
                        &[
                            PolyInput::new((0..16).collect()),
                            PolyInput::new(vec![2, 1, 16, 17]),
                        ],
                    )
                    .unwrap();
                    assert!(poly_is_planar(ramp_mesh.vertices(), &ramp_mesh.polys()[0]));
                    let obs_ramp = [
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, 5.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 3.0, 3.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, -5.5),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 3.0, 4.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, 1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 3.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, -1.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 3.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.0, -8.0, -1.3575),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 0.5, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.0, -8.0, -0.4525),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 0.5, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.0, -8.0, 0.4525),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 0.5, 0.05),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.0, -8.0, 1.3575),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(0.05, 0.5, 0.05),
                            true,
                        ),
                    ];
                    let all_ramp: Vec<usize> = (0..obs_ramp.len()).collect();
                    assert_eq!(
                        ramp_mesh.polys()[0]
                            .verts
                            .iter()
                            .filter(|&&vi| {
                                !point_blocked_by_obs_indices(
                                    &obs_ramp,
                                    &all_ramp,
                                    ramp_mesh.vertices()[vi as usize],
                                    0.4,
                                )
                            })
                            .count(),
                        16
                    );
                    let start_ramp = Vec3::new(-5.0, -5.0, -3.5);
                    let end_ramp = Vec3::new(6.0, 6.0, 0.0);
                    let dir_ramp = try_normalize_xz(end_ramp - start_ramp).unwrap_or(Vec3::X);
                    let perp_ramp = Vec3::new(-dir_ramp.z, 0.0, dir_ramp.x);
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &ramp_mesh.polys()[0].verts {
                            pass14.push(ramp_mesh.vertices()[vi as usize]);
                        }
                        for &extra in extras {
                            for o in &obs_ramp {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_ramp, perp_ramp, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let ry = ramp_mesh.poly_surface_y(0, rx, rz);
                                        let (p, _) = ramp_mesh
                                            .closest_point_on_poly(0, Vec3::new(rx, ry, rz));
                                        if !point_blocked_by_obs_indices(
                                            &obs_ramp, &all_ramp, p, 0.4,
                                        ) && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &ramp_mesh, 0, true, start_ramp, end_ramp, &pass14, &all_ramp,
                                &obs_ramp, 0.4,
                            )
                            .is_none(),
                            "11j Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_ramp = find_path(
                        &ramp_mesh,
                        start_ramp,
                        Vec3::new(8.0, 6.0, 2.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_ramp,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_ramp.status,
                        PathStatus::Complete,
                        "under-ramp bollard pairs must not burn throat_cap ahead of genuine doorway"
                    );
                    verify_clear_on_surface(
                        &ramp_mesh,
                        &path_ramp,
                        &obs_ramp,
                        0.4,
                        &|x, _z| if x < 6.0 { 0 } else { 1 },
                        "16-vertex sloped ramp under-ramp bollards with 0.015m doorway",
                    );
                }

                // 11k & 11l. Pass 14 P1 #1 (non-vacuous against `MAX_THROAT_CYLINDERS = 64`):
                //            64 closer non-direct boxes (11k) OR 64 closer under-ramp bollards on
                //            a planar `y = x` ramp (11l) must NEVER saturate `cyl_candidates` and
                //            evict non-direct doorway cylinders.
                {
                    let quad_mesh = cyl_split_mesh(-10.0, 6.0, 10.0, 10.0);
                    let mut obs_boxes = vec![
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, -3.5),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 7.7),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 1.0, 1.2),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, 4.5925),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 0.0, 7.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                    ];
                    // 64 boxes strictly south of `[start_k, end_k]` (dist <= 4.11 m < 6.12 m to
                    // `cyl_s`, inflated max z = -6.65 < -6.0 so none are direct blockers).
                    for col in 0..8 {
                        for row in 0..8 {
                            obs_boxes.push(ObstacleFootprint::from_pose(
                                Vec3::new(-6.0 + col as f32 * 0.6, 0.0, -8.5 + row as f32 * 0.2),
                                Quat::IDENTITY,
                                ObstacleShape::Box,
                                Vec3::new(0.05, 1.0, 0.05),
                                true,
                            ));
                        }
                    }
                    let start_k = Vec3::new(-8.0, 0.0, -7.0);
                    let end_k = Vec3::new(6.0, 0.0, 0.0);
                    let dir_k = try_normalize_xz(end_k - start_k).unwrap_or(Vec3::X);
                    let perp_k = Vec3::new(-dir_k.z, 0.0, dir_k.x);
                    let all_k: Vec<usize> = (0..obs_boxes.len()).collect();
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &quad_mesh.polys()[0].verts {
                            let v = quad_mesh.vertices()[vi as usize];
                            if !point_blocked_by_obs_indices(&obs_boxes, &all_k, v, 0.4) {
                                pass14.push(v);
                            }
                        }
                        for &extra in extras {
                            for o in &obs_boxes {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_k, perp_k, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let (p, _) = quad_mesh
                                            .closest_point_on_poly(0, Vec3::new(rx, 0.0, rz));
                                        if !point_blocked_by_obs_indices(&obs_boxes, &all_k, p, 0.4)
                                            && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &quad_mesh, 0, true, start_k, end_k, &pass14, &all_k, &obs_boxes,
                                0.4,
                            )
                            .is_none(),
                            "11k Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_k = find_path(
                        &quad_mesh,
                        start_k,
                        Vec3::new(8.0, 0.0, 5.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_boxes,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_k.status,
                        PathStatus::Complete,
                        "64 closer non-direct boxes must not crowd doorway cylinders out of throat_pairs"
                    );
                    verify_clear_on_surface(
                        &quad_mesh,
                        &path_k,
                        &obs_boxes,
                        0.4,
                        &|x, _z| if x < 6.0 { 0 } else { 1 },
                        "64 closer boxes with non-direct 0.015m cylinder doorway",
                    );

                    // 11l: Sloped planar `y = x` ramp with 64 closer under-ramp bollards (`y = -8.0`).
                    let ramp_quad = NavMesh::from_polys(
                        vec![
                            Vec3::new(-10.0, -10.0, -10.0),
                            Vec3::new(-10.0, -10.0, 10.0),
                            Vec3::new(6.0, 6.0, 10.0),
                            Vec3::new(6.0, 6.0, -10.0),
                            Vec3::new(10.0, 6.0, 10.0),
                            Vec3::new(10.0, 6.0, -10.0),
                        ],
                        &[
                            PolyInput::new(vec![0, 1, 2, 3]),
                            PolyInput::new(vec![3, 2, 4, 5]),
                        ],
                    )
                    .unwrap();
                    assert!(poly_is_planar(ramp_quad.vertices(), &ramp_quad.polys()[0]));
                    let mut obs_under = vec![
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, -3.5),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 10.0, 7.7),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 10.0, 1.2),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, 4.5925),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 10.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(1.5, 1.5, 7.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 10.0, 1.0),
                            true,
                        ),
                    ];
                    for col in 0..8 {
                        for row in 0..8 {
                            obs_under.push(ObstacleFootprint::from_pose(
                                Vec3::new(-6.0 + col as f32 * 0.6, -8.0, -8.5 + row as f32 * 0.2),
                                Quat::IDENTITY,
                                ObstacleShape::Cylinder,
                                Vec3::new(0.05, 0.5, 0.05),
                                true,
                            ));
                        }
                    }
                    let start_l = Vec3::new(-8.0, -8.0, -7.0);
                    let end_l = Vec3::new(6.0, 6.0, 0.0);
                    let all_l: Vec<usize> = (0..obs_under.len()).collect();
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &ramp_quad.polys()[0].verts {
                            let v = ramp_quad.vertices()[vi as usize];
                            if !point_blocked_by_obs_indices(&obs_under, &all_l, v, 0.4) {
                                pass14.push(v);
                            }
                        }
                        for &extra in extras {
                            for o in &obs_under {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_k, perp_k, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let ry = ramp_quad.poly_surface_y(0, rx, rz);
                                        let (p, _) = ramp_quad
                                            .closest_point_on_poly(0, Vec3::new(rx, ry, rz));
                                        if !point_blocked_by_obs_indices(&obs_under, &all_l, p, 0.4)
                                            && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &ramp_quad, 0, true, start_l, end_l, &pass14, &all_l, &obs_under,
                                0.4,
                            )
                            .is_none(),
                            "11l Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_l = find_path(
                        &ramp_quad,
                        start_l,
                        Vec3::new(8.0, 6.0, 5.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_under,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_l.status,
                        PathStatus::Complete,
                        "64 closer under-ramp bollards must not crowd doorway cylinders out of throat_pairs"
                    );
                    verify_clear_on_surface(
                        &ramp_quad,
                        &path_l,
                        &obs_under,
                        0.4,
                        &|x, _z| if x < 6.0 { 0 } else { 1 },
                        "64 closer under-ramp bollards with non-direct 0.015m cylinder doorway",
                    );

                    // 11m. Pass 15 P1 #1 Counterexample A: 1 mm perturbed non-planar ramp
                    //      (`v3.y = 6.001`) + 64 closer under-ramp bollards (`y = -8.0`) must NOT
                    //      saturate `MAX_THROAT_CYLINDERS = 64` and evict the `0.015 m` doorway.
                    let warped_ramp = NavMesh::from_polys(
                        vec![
                            Vec3::new(-10.0, -10.0, -10.0),
                            Vec3::new(-10.0, -10.0, 10.0),
                            Vec3::new(6.0, 6.0, 10.0),
                            Vec3::new(6.0, 6.001, -10.0),
                            Vec3::new(10.0, 6.0, 10.0),
                            Vec3::new(10.0, 6.001, -10.0),
                        ],
                        &[
                            PolyInput::new(vec![0, 1, 2, 3]),
                            PolyInput::new(vec![3, 2, 4, 5]),
                        ],
                    )
                    .unwrap();
                    assert!(!poly_is_planar(
                        warped_ramp.vertices(),
                        &warped_ramp.polys()[0]
                    ));
                    let mut obs_m = obs_under[..4].to_vec();
                    for col in 0..8 {
                        for row in 0..8 {
                            obs_m.push(ObstacleFootprint::from_pose(
                                Vec3::new(-6.0 + col as f32 * 0.6, -8.0, -7.5 + row as f32 * 0.2),
                                Quat::IDENTITY,
                                ObstacleShape::Cylinder,
                                Vec3::new(0.05, 0.5, 0.05),
                                true,
                            ));
                        }
                    }
                    let all_m: Vec<usize> = (0..obs_m.len()).collect();
                    let start_m = Vec3::new(-8.0, warped_ramp.poly_surface_y(0, -8.0, -7.0), -7.0);
                    let end_m = Vec3::new(6.0, warped_ramp.poly_surface_y(0, 6.0, 0.0), 0.0);
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &warped_ramp.polys()[0].verts {
                            let v = warped_ramp.vertices()[vi as usize];
                            if !point_blocked_by_obs_indices(&obs_m, &all_m, v, 0.4) {
                                pass14.push(v);
                            }
                        }
                        for &extra in extras {
                            for o in &obs_m {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_k, perp_k, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let ry = warped_ramp.poly_surface_y(0, rx, rz);
                                        let (p, _) = warped_ramp
                                            .closest_point_on_poly(0, Vec3::new(rx, ry, rz));
                                        if !point_blocked_by_obs_indices(&obs_m, &all_m, p, 0.4)
                                            && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &warped_ramp,
                                0,
                                false,
                                start_m,
                                end_m,
                                &pass14,
                                &all_m,
                                &obs_m,
                                0.4,
                            )
                            .is_none(),
                            "11m Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_m = find_path(
                        &warped_ramp,
                        start_m,
                        Vec3::new(8.0, warped_ramp.poly_surface_y(1, 8.0, 5.0), 5.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_m,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_m.status,
                        PathStatus::Complete,
                        "64 under-ramp bollards on non-planar ramp must not evict doorway cylinders"
                    );
                    verify_clear_on_surface(
                        &warped_ramp,
                        &path_m,
                        &obs_m,
                        0.4,
                        &|x, _z| if x < 6.0 { 0 } else { 1 },
                        "64 under-ramp bollards on non-planar ramp with 0.015m doorway",
                    );

                    // 11n. Pass 15 P1 #1 Counterexample B: Planar right triangle `poly 0` (`x < z`)
                    //      + 64 closer off-polygon bollards sitting in the empty SE corner of
                    //      `poly 0`'s XZ AABB must NOT saturate `MAX_THROAT_CYLINDERS = 64`.
                    let tri_mesh = NavMesh::from_polys(
                        vec![
                            Vec3::new(-10.0, 0.0, -10.0), // 0
                            Vec3::new(-10.0, 0.0, 10.0),  // 1
                            Vec3::new(10.0, 0.0, 10.0),   // 2
                            Vec3::new(-10.0, 0.0, 14.0),  // 3
                            Vec3::new(10.0, 0.0, 14.0),   // 4
                        ],
                        &[
                            PolyInput::new(vec![0, 1, 2]),
                            PolyInput::new(vec![2, 1, 3, 4]),
                        ],
                    )
                    .unwrap();
                    let mut obs_n = vec![
                        ObstacleFootprint::from_pose(
                            Vec3::new(-4.5, 0.0, 7.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(6.0, 1.0, 0.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(8.0, 0.0, 7.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(2.0, 1.0, 0.5),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(2.5925, 0.0, 7.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(5.4075, 0.0, 7.0),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 1.0, 1.0),
                            true,
                        ),
                    ];
                    // 64 off-triangle bollards (`x - z >= 1.4 => dist >= 0.99 m > 0.45 m` outside
                    // the hypotenuse `x = z`), all inside `poly 0`'s XZ AABB and strictly closer
                    // to `[start_n, end_n]` (`<= 3.22 m`) than `cyl_w` (`3.67 m`).
                    for col in 0..8 {
                        for row in 0..8 {
                            obs_n.push(ObstacleFootprint::from_pose(
                                Vec3::new(-6.8 + col as f32 * 0.1, 0.0, -8.9 + row as f32 * 0.1),
                                Quat::IDENTITY,
                                ObstacleShape::Cylinder,
                                Vec3::new(0.05, 1.0, 0.05),
                                true,
                            ));
                        }
                    }
                    let all_n: Vec<usize> = (0..obs_n.len()).collect();
                    let start_n = Vec3::new(-9.0, 0.0, -7.5);
                    let end_n = Vec3::new(0.0, 0.0, 10.0);
                    let dir_n = try_normalize_xz(end_n - start_n).unwrap_or(Vec3::X);
                    let perp_n = Vec3::new(-dir_n.z, 0.0, dir_n.x);
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &tri_mesh.polys()[0].verts {
                            let v = tri_mesh.vertices()[vi as usize];
                            if !point_blocked_by_obs_indices(&obs_n, &all_n, v, 0.4) {
                                pass14.push(v);
                            }
                        }
                        for &extra in extras {
                            for o in &obs_n {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_n, perp_n, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let (p, _) = tri_mesh
                                            .closest_point_on_poly(0, Vec3::new(rx, 0.0, rz));
                                        if !point_blocked_by_obs_indices(&obs_n, &all_n, p, 0.4)
                                            && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &tri_mesh, 0, true, start_n, end_n, &pass14, &all_n, &obs_n, 0.4,
                            )
                            .is_none(),
                            "11n Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_n = find_path(
                        &tri_mesh,
                        start_n,
                        Vec3::new(0.0, 0.0, 12.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_n,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_n.status,
                        PathStatus::Complete,
                        "64 off-triangle AABB-corner bollards must not evict doorway cylinders"
                    );
                    verify_clear_on_surface(
                        &tri_mesh,
                        &path_n,
                        &obs_n,
                        0.4,
                        &|_x, z| if z < 10.0 { 0 } else { 1 },
                        "64 off-triangle AABB-corner bollards with 0.015m doorway",
                    );

                    // 11o. Pass 16 P1 #1: Non-planar fold quad (`T1` flat `y = 0` for `x <= z`,
                    //      `T2` sloped `y = x - z` for `x >= z`) + 64 bollards strictly underneath
                    //      `T2` (`y = 0`, `surface_y >= 6.66 m`, `>= 5.16 m` outside `T1` in XZ
                    //      but inside `T1`'s XZ AABB) must NOT saturate `MAX_THROAT_CYLINDERS = 64`
                    //      via `T1`'s extrapolated plane and evict the `0.015 m` doorway at `x = 6`.
                    let fold_mesh = NavMesh::from_polys(
                        vec![
                            Vec3::new(-10.0, 0.0, -10.0), // 0
                            Vec3::new(-10.0, 0.0, 10.0),  // 1
                            Vec3::new(10.0, 0.0, 10.0),   // 2
                            Vec3::new(10.0, 20.0, -10.0), // 3
                            Vec3::new(14.0, 0.0, 10.0),   // 4
                            Vec3::new(14.0, 20.0, -10.0), // 5
                        ],
                        &[
                            PolyInput::new(vec![0, 1, 2, 3]),
                            PolyInput::new(vec![3, 2, 4, 5]),
                        ],
                    )
                    .unwrap();
                    assert!(!poly_is_planar(fold_mesh.vertices(), &fold_mesh.polys()[0]));
                    let mut obs_o = vec![
                        ObstacleFootprint::from_pose(
                            Vec3::new(6.0, 0.0, -3.5),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 16.0, 7.7),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(6.0, 0.0, 9.0),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(0.5, 16.0, 1.2),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(6.0, 0.0, 4.5925),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 16.0, 1.0),
                            true,
                        ),
                        ObstacleFootprint::from_pose(
                            Vec3::new(6.0, 0.0, 7.4075),
                            Quat::IDENTITY,
                            ObstacleShape::Cylinder,
                            Vec3::new(1.0, 16.0, 1.0),
                            true,
                        ),
                    ];
                    for col in 0..8 {
                        for row in 0..8 {
                            obs_o.push(ObstacleFootprint::from_pose(
                                Vec3::new(1.0 + col as f32 * 0.1, 0.0, -7.0 + row as f32 * 0.1),
                                Quat::IDENTITY,
                                ObstacleShape::Cylinder,
                                Vec3::new(0.05, 0.5, 0.05),
                                true,
                            ));
                        }
                    }
                    let all_o: Vec<usize> = (0..obs_o.len()).collect();
                    let start_o = Vec3::new(-1.0, 8.0, -9.0);
                    let end_o = Vec3::new(10.0, 10.0, 0.0);
                    let dir_o = try_normalize_xz(end_o - start_o).unwrap_or(Vec3::X);
                    let perp_o = Vec3::new(-dir_o.z, 0.0, dir_o.x);
                    for extras in [
                        &[0.15_f32][..],
                        &[0.02_f32][..],
                        &[0.15_f32, 0.02_f32][..],
                        &[2.5e-4_f32][..],
                    ] {
                        let mut pass14 = Vec::new();
                        for &vi in &fold_mesh.polys()[0].verts {
                            let v = fold_mesh.vertices()[vi as usize];
                            if !point_blocked_by_obs_indices(&obs_o, &all_o, v, 0.4) {
                                pass14.push(v);
                            }
                        }
                        for &extra in extras {
                            for o in &obs_o {
                                if let Some(cs) =
                                    obstacle_detour_corners_xz(o, dir_o, perp_o, 0.4, extra)
                                {
                                    for (rx, rz) in cs {
                                        if pass14.len() >= MAX_DETOUR_CANDIDATES {
                                            break;
                                        }
                                        let ry = fold_mesh.poly_surface_y(0, rx, rz);
                                        let (p, _) = fold_mesh
                                            .closest_point_on_poly(0, Vec3::new(rx, ry, rz));
                                        if !point_blocked_by_obs_indices(&obs_o, &all_o, p, 0.4)
                                            && !pass14.iter().any(|&c| c.x == p.x && c.z == p.z)
                                        {
                                            pass14.push(p);
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            solve_leg_dijkstra(
                                &fold_mesh, 0, false, start_o, end_o, &pass14, &all_o, &obs_o, 0.4,
                            )
                            .is_none(),
                            "11o Pass 1-4 extras={extras:?} must fail"
                        );
                    }
                    let path_o = find_path(
                        &fold_mesh,
                        start_o,
                        Vec3::new(12.0, 10.0, 0.0),
                        &PathQuery {
                            agent_radius: 0.4,
                            obstacles: &obs_o,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        path_o.status,
                        PathStatus::Complete,
                        "64 under-T2 bollards inside T1 XZ AABB must not saturate MAX_THROAT_CYLINDERS"
                    );
                    verify_clear_on_surface(
                        &fold_mesh,
                        &path_o,
                        &obs_o,
                        0.4,
                        &|x, _z| if x < 10.0 { 0 } else { 1 },
                        "64 under-T2 bollards on non-planar fold quad with 0.015m doorway",
                    );
                }

                // 11g. Pass 11 P1 #2: Sub-100 um start/goal across a thin portal wall must NOT
                //      pass `funnel_clear` vacuously (`pulled.len() == 1`) or truncate `goal`.
                {
                    let portal_mesh = cyl_split_mesh(-5.0, 0.0, 5.0, 5.0);
                    let thin_wall = [ObstacleFootprint::from_pose(
                        Vec3::new(0.0, 0.0, 0.0),
                        Quat::IDENTITY,
                        ObstacleShape::Box,
                        Vec3::new(1e-5, 1.0, 5e-5),
                        true,
                    )];
                    // Counterexample A: both `start` and `goal` within `< 1e-4 m` across `x = 0`.
                    let start_a = Vec3::new(-3e-5, 0.0, 0.0);
                    let goal_a = Vec3::new(3e-5, 0.0, 0.0);
                    let path_a = find_path(
                        &portal_mesh,
                        start_a,
                        goal_a,
                        &PathQuery {
                            agent_radius: 0.0,
                            obstacles: &thin_wall,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(path_a.status, PathStatus::Complete);
                    assert_eq!(path_a.waypoints.first().copied(), Some(start_a));
                    assert_eq!(path_a.waypoints.last().copied(), Some(goal_a));
                    assert!(
                        path_a.waypoints.len() >= 3,
                        "expected detour around thin portal wall, got {:?}",
                        path_a.waypoints
                    );
                    verify_clear_on_surface(
                        &portal_mesh,
                        &path_a,
                        &thin_wall,
                        0.0,
                        &|x, _z| if x < 0.0 { 0 } else { 1 },
                        "sub-100um funnel collapse counterexample A",
                    );

                    // Counterexample B: distant `start`, sub-100 um `goal` behind wall + pin.
                    let thin_wall_and_pin = [
                        thin_wall[0],
                        ObstacleFootprint::from_pose(
                            Vec3::new(2e-5, 0.0, -2e-5),
                            Quat::IDENTITY,
                            ObstacleShape::Box,
                            Vec3::new(5e-6, 1.0, 5e-6),
                            true,
                        ),
                    ];
                    let start_b = Vec3::new(-5.0, 0.0, 0.0);
                    let goal_b = Vec3::new(3e-5, 0.0, 0.0);
                    let path_b = find_path(
                        &portal_mesh,
                        start_b,
                        goal_b,
                        &PathQuery {
                            agent_radius: 0.0,
                            obstacles: &thin_wall_and_pin,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(path_b.status, PathStatus::Complete);
                    assert_eq!(path_b.waypoints.first().copied(), Some(start_b));
                    assert_eq!(path_b.waypoints.last().copied(), Some(goal_b));
                    verify_clear_on_surface(
                        &portal_mesh,
                        &path_b,
                        &thin_wall_and_pin,
                        0.0,
                        &|x, _z| if x < 0.0 { 0 } else { 1 },
                        "sub-100um funnel truncation counterexample B",
                    );
                }
            }

            // Pass 10 P2 #1: Non-planar `start == goal` returns a single waypoint (matching planar).
            let same_pt = Vec3::new(2.0, stitched.poly_surface_y(0, 2.0, 2.0), 2.0);
            let p_same = find_path(
                &stitched,
                same_pt,
                same_pt,
                &PathQuery {
                    agent_radius: 0.0,
                    obstacles: &obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p_same.status, PathStatus::Complete);
            assert_eq!(p_same.waypoints, vec![same_pt]);
        }

        // 12. Pass 8 P2 #1: Direct `tri_area_xz_exact_f64` fast-filter vs `tri_area_xz_exact_exp`
        //     accuracy check (`rel_err < 2^-27` on fast path, exact on sub-filter cancellation).
        {
            let p_a = [0.0_f64, 0.0];
            let p_b = [100_000.0_f64, 100_000.0];
            // Just above `1e-7 * 1e10 = 1000` (fast path), just below, 10x below, and deep cancellation (Exp fallback).
            for dz in [0.011_f64, 0.00999_f64, 0.00101_f64, 1e-10_f64] {
                let p_c = [50_000.0_f64, 50_000.0 + dz];
                let adaptive = tri_area_xz_exact_f64(p_a, p_b, p_c);
                let exact = tri_area_xz_exact_exp(p_a, p_b, p_c);
                assert!(
                    exact.abs() > 0.0,
                    "tri_area_xz_exact_exp should be non-zero for dz={dz}"
                );
                let rel_err = (adaptive - exact).abs() / exact.abs();
                assert!(
                    rel_err < 1.0e-8,
                    "tri_area_xz_exact_f64 dz={dz}: adaptive={adaptive} exact={exact} rel_err={rel_err}"
                );
            }
            // Sub-ULP offset at `p_a.z = 5e-12`: in plain `f64`, `b.z - a.z` rounds to `100_000.0`
            // while `c.z - a.z` rounds to `50_000.0 - 2^-37`, giving a ~2.91x wrong naive det
            // (`~7.28e-7`), whereas `Exp::from_two_sum` recovers the exact `|det| = 2.5e-7`.
            let sub_a = [0.0_f64, 5e-12_f64];
            let sub_b = [100_000.0_f64, 100_000.0];
            let sub_c = [50_000.0_f64, 50_000.0];
            let adaptive_sub = tri_area_xz_exact_f64(sub_a, sub_b, sub_c);
            let exact_sub = tri_area_xz_exact_exp(sub_a, sub_b, sub_c);
            assert!(
                (exact_sub.abs() - 2.5e-7_f64).abs() < 1.0e-18,
                "expected exact |det| = 2.5e-7, got {exact_sub}"
            );
            assert_eq!(
                adaptive_sub.to_bits(),
                exact_sub.to_bits(),
                "sub-filter adaptive tri_area_xz_exact_f64 must match exact Exp bit-for-bit"
            );
        }
    }

    #[test]
    fn planar_portal_already_optimal_matches_dense_oracle_and_boundaries() {
        use super::*;
        let eval_planar_oracle = |p0: Vec3,
                                  p1: Vec3,
                                  prev_pt: Vec3,
                                  next_pt: Vec3,
                                  cost_a: f64,
                                  cost_b: f64|
         -> (f64, f64) {
            let eval = |u: f64| -> f64 {
                let q = lerp_portal_f64(p0, p1, u);
                dist_3d_f64(prev_pt, q) * cost_a + dist_3d_f64(q, next_pt) * cost_b
            };
            let mut best_u = 0.0_f64;
            let mut best_f = eval(0.0);
            for k in 1..=512u32 {
                let u = f64::from(k) / 512.0;
                let f = eval(u);
                if f < best_f {
                    best_f = f;
                    best_u = u;
                }
            }
            // Refine around best grid bracket with 40-step golden section.
            let mut lo = dmath::max_f64(0.0, best_u - 1.0 / 256.0);
            let mut hi = dmath::min_f64(1.0, best_u + 1.0 / 256.0);
            const INV_PHI: f64 = 0.618_033_988_749_894_9;
            const INV_PHI2: f64 = 0.381_966_011_250_105_1;
            let mut m1 = lo + INV_PHI2 * (hi - lo);
            let mut m2 = lo + INV_PHI * (hi - lo);
            let mut f1 = eval(m1);
            let mut f2 = eval(m2);
            for _ in 0..40 {
                if f1 <= f2 {
                    hi = m2;
                    m2 = m1;
                    f2 = f1;
                    m1 = lo + INV_PHI2 * (hi - lo);
                    f1 = eval(m1);
                } else {
                    lo = m1;
                    m1 = m2;
                    f1 = f2;
                    m2 = lo + INV_PHI * (hi - lo);
                    f2 = eval(m2);
                }
            }
            let u_mid = 0.5 * (lo + hi);
            let f_mid = eval(u_mid);
            if f_mid < best_f {
                best_f = f_mid;
                best_u = u_mid;
            }
            let u_xz = intersect_segment_portal_xz_f64(prev_pt, next_pt, p0, p1);
            let f_xz = eval(u_xz);
            if f_xz < best_f {
                best_f = f_xz;
                best_u = u_xz;
            }
            (best_u, best_f)
        };

        let check_case = |label: &str,
                          p0: Vec3,
                          p1: Vec3,
                          prev_pt: Vec3,
                          next_pt: Vec3,
                          cur_step: Vec3,
                          cost_a: f64,
                          cost_b: f64|
         -> bool {
            let portal_len = dist_3d_f64(p0, p1);
            let cur_la = dist_3d_f64(prev_pt, cur_step);
            let cur_lb = dist_3d_f64(cur_step, next_pt);
            let cur_cost = cur_la * cost_a + cur_lb * cost_b;
            let improve_eps = 1e-6 * dmath::max_f64(1.0, cur_cost);
            let skipped = planar_portal_already_optimal(
                p0,
                p1,
                portal_len,
                prev_pt,
                next_pt,
                cur_step,
                cur_la,
                cur_lb,
                cost_a,
                cost_b,
                cur_cost,
                improve_eps,
            );
            if skipped {
                let (best_u, best_f) = eval_planar_oracle(p0, p1, prev_pt, next_pt, cost_a, cost_b);
                assert!(
                    best_f.is_finite() && best_f + improve_eps >= cur_cost,
                    "{label}: FALSE SKIP! cur_cost={cur_cost:.12} best_f={best_f:.12} at u={best_u:.8} (drop={:.3e} > improve_eps={improve_eps:.3e})",
                    cur_cost - best_f,
                );
            }
            skipped
        };

        // 1. Symmetric rolling-strip portal at exact midpoint -> MUST skip.
        assert!(check_case(
            "rolling_mid",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::new(7.0, 0.07, 0.0),
            1.0,
            1.0,
        ));

        // 2. Endpoint-clamped optima: u = 0 with grad > 0 skips; u = 1 with grad < 0 skips;
        //    suboptimal endpoint u = 0 with grad < 0 MUST NOT skip.
        assert!(check_case(
            "clamped_u0_opt",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, -8.0),
            Vec3::new(14.0, 0.0, -8.0),
            Vec3::new(7.0, 0.07, -3.5),
            1.0,
            1.0,
        ));
        assert!(check_case(
            "clamped_u1_opt",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 8.0),
            Vec3::new(14.0, 0.0, 8.0),
            Vec3::new(7.0, 0.07, 3.5),
            1.0,
            1.0,
        ));
        assert!(!check_case(
            "clamped_u0_subopt",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 8.0),
            Vec3::new(14.0, 0.0, 8.0),
            Vec3::new(7.0, 0.07, -3.5),
            1.0,
            1.0,
        ));

        // 3. Tight certificate threshold bracketing right around `max_possible_gain == improve_eps`:
        //    on `rolling_mid`, `improve_eps = 1.40007e-5`, `quant_cost_err = 4.59e-7`, and
        //    `max_real_drop ≈ z`, placing the certificate cutoff at `z ≈ 1.354e-5`.
        assert!(check_case(
            "cert_just_below_threshold",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::new(7.0, 0.07, 1.2e-5),
            1.0,
            1.0,
        ));
        assert!(!check_case(
            "cert_just_above_threshold",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::new(7.0, 0.07, 1.5e-5),
            1.0,
            1.0,
        ));
        // True cost improvement also above `improve_eps` (z = 0.011 -> drop ~1.73e-5 > 1.4e-5).
        assert!(!check_case(
            "true_drop_above_eps",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::new(7.0, 0.07, 0.011),
            1.0,
            1.0,
        ));

        // 4. Off-segment `cur_step` MUST NOT skip in either direction:
        //    (a) `cur_cost > f_u0` (farther from endpoints than portal segment);
        //    (b) `cur_cost < f_u0` (closer to endpoints than portal segment, where a negative
        //        `cur_cost - f_u0` would mask `max_real_drop` if `max_f64(0.0, ...)` were dropped!).
        assert!(!check_case(
            "off_segment_cur_cost_gt_fu0",
            Vec3::new(7.0, 0.07, -3.5),
            Vec3::new(7.0, 0.07, 3.5),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::new(7.0, 0.5, 0.0),
            1.0,
            1.0,
        ));
        assert!(!check_case(
            "off_segment_cur_cost_lt_fu0",
            Vec3::new(7.0, 0.0, -3.5),
            Vec3::new(7.0, 0.0, 3.5),
            Vec3::new(0.0, 2.0, 0.02),
            Vec3::new(14.0, 2.0, 0.02),
            Vec3::new(7.0, 0.25, 0.0), // cur_cost - f_u0 ≈ -0.13 < 0, while max_real_drop ≈ 0.02 >> improve_eps
            1.0,
            1.0,
        ));

        // 5. Large-coordinate axis-aligned vs diagonal, opposite-sign ±50_000, signed zero,
        //    and extreme NavMesh domain bounds (`MAX_NAV_COORD = 100_000`, `100_000:1` cost_mul).
        assert!(check_case(
            "large_coord_axis_aligned",
            Vec3::new(50_000.0, 0.07, -3.5),
            Vec3::new(50_000.0, 0.07, 3.5),
            Vec3::new(49_993.0, 0.0, 0.0),
            Vec3::new(50_007.0, 0.0, 0.0),
            Vec3::new(50_000.0, 0.07, 0.0),
            1.0,
            1.0,
        ));
        assert!(!check_case(
            "large_coord_diagonal_quant_guard",
            Vec3::new(49_998.0, 0.07, -3.5),
            Vec3::new(50_002.0, 0.07, 3.5),
            Vec3::new(49_993.0, 0.0, 0.0),
            Vec3::new(50_007.0, 0.0, 0.0),
            Vec3::new(50_000.0, 0.07, 0.0),
            1.0,
            1.0,
        ));
        assert!(!check_case(
            "opposite_sign_50k_quant_guard",
            Vec3::new(-50_000.0, 0.0, 0.0),
            Vec3::new(50_000.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -50.0),
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::new(0.0, 0.0, 0.0),
            1.0,
            1.0,
        ));
        assert!(check_case(
            "signed_zero_constant_axes",
            Vec3::new(-0.0, -0.0, -3.5),
            Vec3::new(0.0, 0.0, 3.5),
            Vec3::new(-7.0, 0.0, 0.0),
            Vec3::new(7.0, 0.0, 0.0),
            Vec3::new(-0.0, 0.0, -0.0),
            1.0,
            1.0,
        ));
        assert!(check_case(
            "max_nav_coord_extreme_cost_ratio_opt",
            Vec3::new(100_000.0, 0.0, -3.5),
            Vec3::new(100_000.0, 0.0, 3.5),
            Vec3::new(99_993.0, 0.0, 0.0),
            Vec3::new(99_993.0, 0.0, 0.0),
            Vec3::new(100_000.0, 0.0, 0.0),
            1000.0,
            0.01,
        ));
        assert!(!check_case(
            "max_nav_coord_extreme_cost_ratio_subopt",
            Vec3::new(100_000.0, 0.0, -3.5),
            Vec3::new(100_000.0, 0.0, 3.5),
            Vec3::new(99_993.0, 0.0, -2.0),
            Vec3::new(99_993.0, 0.0, 2.0),
            Vec3::new(100_000.0, 0.0, 0.0),
            1000.0,
            0.01,
        ));

        // 6. Near-kink (`r_a <= min_r` vs `r_a = 1.01 * min_r`), `len_sq <= 1e-24` vs
        //    `portal_len = 1.01e-6`, and non-positive / non-finite guards.
        assert!(!check_case(
            "kink_prev_on_portal",
            Vec3::new(7.0, 0.0, -3.5),
            Vec3::new(7.0, 0.0, 3.5),
            Vec3::new(7.0, 0.0, 0.0),
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::new(7.0, 0.0, 0.0),
            1.0,
            1.0,
        ));
        // For `p0 = (0,0,-0.5), p1 = (0,0,0.5), next = (1,0,0)`, `coord_scale = 1.0`, `min_r = 1e-6`.
        // Note: `-1e-6_f32 as f64 = -9.99999997e-7 < 1e-6` and `5e-13_f32 as f64` gives
        // `len_sq = 9.99999957e-25 < 1e-24`, bracketing just below vs. just above each guard.
        assert!(!check_case(
            "kink_ra_just_below_min_r",
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(-1e-6, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::ZERO,
            1.0,
            1.0,
        ));
        assert!(check_case(
            "kink_ra_just_above_min_r",
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(-1.01e-6, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::ZERO,
            1.0,
            1.0,
        ));
        assert!(!check_case(
            "tiny_portal_len_sq_just_below_1e_24",
            Vec3::new(0.0, 0.0, -5e-13),
            Vec3::new(0.0, 0.0, 5e-13),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::ZERO,
            1.0,
            1.0,
        ));
        assert!(check_case(
            "tiny_portal_len_1_01e_6",
            Vec3::new(0.0, 0.0, -5.05e-7),
            Vec3::new(0.0, 0.0, 5.05e-7),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::ZERO,
            1.0,
            1.0,
        ));
        for (cur_s, ca, cb, cc, eps) in [
            (Vec3::ZERO, 0.0, 1.0, 7.0, 1e-5),
            (Vec3::ZERO, -1.0, 1.0, 7.0, 1e-5),
            (Vec3::ZERO, f64::INFINITY, 1.0, 14.0, 1e-5),
            (Vec3::ZERO, f64::NAN, 1.0, 14.0, 1e-5),
            (Vec3::ZERO, 1.0, 1.0, f64::INFINITY, 1e-5),
            (Vec3::ZERO, 1.0, 1.0, f64::NAN, 1e-5),
            (Vec3::ZERO, 1.0, 1.0, 14.0, 0.0),
            (Vec3::ZERO, 1.0, 1.0, 14.0, f64::NAN),
            (Vec3::NAN, 1.0, 1.0, 14.0, 1e-5),
            (Vec3::splat(f32::INFINITY), 1.0, 1.0, 14.0, 1e-5),
        ] {
            assert!(!planar_portal_already_optimal(
                Vec3::new(0.0, 0.0, -3.5),
                Vec3::new(0.0, 0.0, 3.5),
                7.0,
                Vec3::new(-7.0, 0.0, 0.0),
                Vec3::new(7.0, 0.0, 0.0),
                cur_s,
                7.0,
                7.0,
                ca,
                cb,
                cc,
                eps,
            ));
        }

        // 7. Deterministic 600-case randomized stress sweep against dense + golden-section oracle
        //    covering scales up to `MAX_NAV_COORD` and full `MIN_COST_MUL..=MAX_COST_MUL`.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut next_f = |lo: f64, hi: f64| -> f64 {
            let u = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            lo + (hi - lo) * u
        };
        const COST_DECADES: [f64; 5] = [0.01, 0.1, 1.0, 10.0, 100.0];

        let mut skipped_count = 0usize;
        for case_idx in 0..600usize {
            let scale = match case_idx % 5 {
                0 => 10.0,
                1 => 200.0,
                2 => 1000.0,
                3 => 50_000.0,
                _ => 50.0,
            };
            let cx = next_f(-scale, scale);
            let cy = next_f(-20.0, 20.0);
            let cz = next_f(-scale, scale);
            let (p0, p1) = if case_idx % 3 == 0 {
                // Axis-aligned portal (common in grid/strip meshes).
                let hz = next_f(0.5, 10.0);
                (
                    Vec3::new(cx as f32, cy as f32, (cz - hz) as f32),
                    Vec3::new(cx as f32, cy as f32, (cz + hz) as f32),
                )
            } else {
                // General tilted 3D portal.
                let dx = next_f(-8.0, 8.0);
                let dy = next_f(-3.0, 3.0);
                let dz = next_f(-8.0, 8.0);
                (
                    Vec3::new((cx - dx) as f32, (cy - dy) as f32, (cz - dz) as f32),
                    Vec3::new((cx + dx) as f32, (cy + dy) as f32, (cz + dz) as f32),
                )
            };
            if dist_3d_f64(p0, p1) <= 1e-3 {
                continue;
            }
            let prev_pt = Vec3::new(
                (cx + next_f(-15.0, 15.0)) as f32,
                (cy + next_f(-5.0, 5.0)) as f32,
                (cz + next_f(-15.0, 15.0)) as f32,
            );
            let next_pt = Vec3::new(
                (cx + next_f(-15.0, 15.0)) as f32,
                (cy + next_f(-5.0, 5.0)) as f32,
                (cz + next_f(-15.0, 15.0)) as f32,
            );
            let cost_a = dmath::clamp_f64(
                COST_DECADES[case_idx % COST_DECADES.len()] * next_f(1.0, 10.0),
                0.01,
                1000.0,
            );
            let cost_b = if case_idx % 2 == 0 {
                cost_a
            } else {
                dmath::clamp_f64(
                    COST_DECADES[(case_idx / 2) % COST_DECADES.len()] * next_f(1.0, 10.0),
                    0.01,
                    1000.0,
                )
            };
            // Mix oracle-optimal, slightly perturbed, endpoint, and random `cur_step` candidates.
            let (opt_u, _) = eval_planar_oracle(p0, p1, prev_pt, next_pt, cost_a, cost_b);
            let cur_step = match case_idx % 5 {
                0 => lerp_portal_f64(p0, p1, opt_u),
                1 => lerp_portal_f64(
                    p0,
                    p1,
                    dmath::clamp_f64(opt_u + next_f(-1e-4, 1e-4), 0.0, 1.0),
                ),
                2 => lerp_portal_f64(
                    p0,
                    p1,
                    dmath::clamp_f64(opt_u + next_f(-0.02, 0.02), 0.0, 1.0),
                ),
                3 => lerp_portal_f64(p0, p1, next_f(0.0, 1.0)),
                _ => {
                    let base = lerp_portal_f64(p0, p1, opt_u);
                    Vec3::new(
                        base.x + next_f(-0.05, 0.05) as f32,
                        base.y + next_f(-0.05, 0.05) as f32,
                        base.z + next_f(-0.05, 0.05) as f32,
                    )
                }
            };
            let label = format!("random_sweep[{case_idx}]");
            if check_case(&label, p0, p1, prev_pt, next_pt, cur_step, cost_a, cost_b) {
                skipped_count += 1;
            }
        }
        assert!(
            skipped_count >= 100,
            "expected >= 100 fast-path skips across 600 randomized cases (got {skipped_count})"
        );
    }

    #[test]
    fn refine_state_chain_portals_fast_paths_bit_identical_to_reference_oracle() {
        use super::*;
        use crate::{NavObstacle, PolyInput};
        let assert_steps_bit_eq = |label: &str, fast: &[(Vec3, Vec3)], ref_out: &[(Vec3, Vec3)]| {
            assert_eq!(fast.len(), ref_out.len(), "{label}: length mismatch");
            for (k, (&(fs, fe), &(rs, re))) in fast.iter().zip(ref_out.iter()).enumerate() {
                assert_eq!(
                    (
                        fs.x.to_bits(),
                        fs.y.to_bits(),
                        fs.z.to_bits(),
                        fe.x.to_bits(),
                        fe.y.to_bits(),
                        fe.z.to_bits(),
                    ),
                    (
                        rs.x.to_bits(),
                        rs.y.to_bits(),
                        rs.z.to_bits(),
                        re.x.to_bits(),
                        re.y.to_bits(),
                        re.z.to_bits(),
                    ),
                    "{label}: step {k} diverged: fast=({fs:?},{fe:?}) ref=({rs:?},{re:?})"
                );
            }
        };

        let run_differential = |label: &str,
                                mesh: &NavMesh,
                                states: &[SearchState],
                                state_chain: &[usize],
                                partial_tail: Option<(&[Vec3], Vec3)>,
                                has_revisited_poly: bool,
                                obs: &[ObstacleFootprint],
                                agent_radius: f32|
         -> (PortalRefineStats, Vec<(Vec3, Vec3)>) {
            let polys = mesh.polys();
            let verts = mesh.vertices();
            let chain_planar: Vec<bool> = state_chain
                .iter()
                .map(|&s_idx| poly_is_planar(verts, &polys[states[s_idx].poly as usize]))
                .collect();
            let (m_min, m_max) = mesh.bounds();
            let active_obs = build_active_obstacles(obs, agent_radius, m_min, m_max);
            let q = PathQuery {
                agent_radius,
                obstacles: obs,
                ..Default::default()
            };
            let initial: Vec<(Vec3, Vec3)> = state_chain
                .iter()
                .map(|&s_idx| (states[s_idx].step_pos, states[s_idx].entry_pos))
                .collect();

            let mut fast_steps = initial.clone();
            let mut fast_cache = BTreeMap::new();
            let mut stats = PortalRefineStats::default();
            refine_state_chain_portals_inner(
                mesh,
                states,
                state_chain,
                &chain_planar,
                &mut fast_steps,
                partial_tail,
                has_revisited_poly,
                &active_obs,
                &mut fast_cache,
                &q,
                true,
                Some(&mut stats),
            );

            let mut ref_steps = initial;
            let mut ref_cache = BTreeMap::new();
            refine_state_chain_portals_inner(
                mesh,
                states,
                state_chain,
                &chain_planar,
                &mut ref_steps,
                partial_tail,
                has_revisited_poly,
                &active_obs,
                &mut ref_cache,
                &q,
                false,
                None,
            );

            assert_steps_bit_eq(label, &fast_steps, &ref_steps);
            (stats, fast_steps)
        };

        // Helper building a simple linear search state chain along an N-quad strip.
        let build_strip_chain = |mesh: &NavMesh, start: Vec3, goal: Vec3| {
            let n = mesh.polys().len();
            let mut states = Vec::with_capacity(n + 1);
            states.push(SearchState {
                poly: 0,
                entry_edge: u8::MAX,
                gap_idx: 0,
                g_score: 0.0,
                parent: None,
                portal: None,
                step_pos: start,
                entry_pos: start,
                stepped_portal: false,
                leg_corners: Vec::new(),
                closed: true,
            });
            for i in 1..n {
                let (sub_l, sub_r) = mesh.portal_vertices((i - 1) as u32, i as u32).unwrap();
                let mid = lerp_portal_f64(sub_l, sub_r, 0.5);
                states.push(SearchState {
                    poly: i as u32,
                    entry_edge: 0,
                    gap_idx: 0,
                    g_score: i as f32,
                    parent: Some(i - 1),
                    portal: Some((sub_l, sub_r)),
                    step_pos: mid,
                    entry_pos: mid,
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                });
            }
            states.push(SearchState {
                poly: (n - 1) as u32,
                entry_edge: u8::MAX,
                gap_idx: 0,
                g_score: n as f32,
                parent: Some(n - 1),
                portal: None,
                step_pos: goal,
                entry_pos: goal,
                stepped_portal: false,
                leg_corners: Vec::new(),
                closed: true,
            });
            let chain: Vec<usize> = (0..states.len()).collect();
            (states, chain)
        };

        // Case A: Exact #288 48-quad rolling strip (already optimal -> Pass 1 & Pass 2 fast paths fire).
        {
            let n = 48u32;
            let rise = 0.07_f32;
            let p = |i: u32, z: f32| Vec3::new(7.0 * i as f32, rise * (i % 2) as f32, z);
            let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
            let polys: Vec<_> = (0..n)
                .map(|i| PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]))
                .collect();
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let c = NavObstacle::cylinder(0.26, 1.0);
            let obs = [ObstacleFootprint::from_pose(
                p(n - 1, -2.4) + Vec3::X * 2.5,
                Quat::IDENTITY,
                c.kind,
                c.half_extents,
                true,
            )];
            let a = p(0, 0.0).lerp(p(1, 0.0), 0.4);
            let b = p(n, 0.0).lerp(p(n - 1, 0.0), 0.4);
            let (states, chain) = build_strip_chain(&mesh, a, b);
            let (stats, _) = run_differential(
                "rolling_48_optimal",
                &mesh,
                &states,
                &chain,
                None,
                false,
                &obs,
                0.34,
            );
            assert_eq!(stats.pass1_runs_skipped_unchanged, 1);
            assert_eq!(stats.pass1_runs_verified, 0);
            assert_eq!(stats.pass2_portals_skipped_optimal, 47);
            assert_eq!(stats.pass2_portals_golden_searched, 0);
            assert_eq!(stats.pass2_passes_run, 1);
        }

        // Case B: Off-center endpoints on rolling 12-quad strip (Pass 1 moves portals; Pass 2 skips).
        {
            let n = 12u32;
            let rise = 0.07_f32;
            let p = |i: u32, z: f32| Vec3::new(7.0 * i as f32, rise * (i % 2) as f32, z);
            let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
            let polys: Vec<_> = (0..n)
                .map(|i| PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]))
                .collect();
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let a = p(0, -2.5).lerp(p(1, -2.5), 0.4);
            let b = p(n, 2.5).lerp(p(n - 1, 2.5), 0.4);
            let (states, chain) = build_strip_chain(&mesh, a, b);
            let (stats, _) = run_differential(
                "rolling_12_offcenter",
                &mesh,
                &states,
                &chain,
                None,
                false,
                &[],
                0.34,
            );
            assert_eq!(stats.pass1_runs_verified, 1);
            assert_eq!(stats.pass2_portals_skipped_optimal, 11);
            assert_eq!(stats.pass2_portals_golden_searched, 0);
            assert_eq!(stats.pass2_passes_run, 1);
        }

        // Case C: Heterogeneous cost_mul Snell refraction (Pass 2 MUST run golden-section).
        {
            let n = 8u32;
            let rise = 0.07_f32;
            let p = |i: u32, z: f32| Vec3::new(7.0 * i as f32, rise * (i % 2) as f32, z);
            let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
            let polys: Vec<_> = (0..n)
                .map(|i| {
                    let mut pi = PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]);
                    pi.cost_mul = if i % 2 == 0 { 1.0 } else { 4.0 };
                    pi
                })
                .collect();
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let a = p(0, -2.5).lerp(p(1, -2.5), 0.4);
            let b = p(n, 2.5).lerp(p(n - 1, 2.5), 0.4);
            let (states, chain) = build_strip_chain(&mesh, a, b);
            let (stats, _) = run_differential(
                "snell_weighted_8",
                &mesh,
                &states,
                &chain,
                None,
                false,
                &[],
                0.34,
            );
            assert!(stats.pass2_portals_golden_searched > 0);
            assert_eq!(stats.pass2_passes_run, 2);
        }

        // Case D: Genuinely stepped 2-deck mesh (`poly 1` at y = 0.0, `poly 2` tilted in Z from
        // y = 0.65 at z = -3.5 down to y = 0.15 at z = +3.5) so `portal_entry_pos` preserves a
        // true non-zero vertical riser into Pass 2 and golden-section shifts the crossing toward +Z.
        {
            let verts = vec![
                // Lower deck: poly 0 (x in [0, 7]), poly 1 (x in [7, 14]), flat y = 0.0
                Vec3::new(0.0, 0.0, -3.5),
                Vec3::new(0.0, 0.0, 3.5),
                Vec3::new(7.0, 0.0, -3.5),
                Vec3::new(7.0, 0.0, 3.5),
                Vec3::new(14.0, 0.0, -3.5),
                Vec3::new(14.0, 0.0, 3.5),
                // Upper deck: poly 2 (x in [14, 21]) and poly 3 (x in [21, 28]), tilted in Z
                Vec3::new(14.0, 0.65, -3.5),
                Vec3::new(14.0, 0.15, 3.5),
                Vec3::new(21.0, 0.65, -3.5),
                Vec3::new(21.0, 0.15, 3.5),
                Vec3::new(28.0, 0.65, -3.5),
                Vec3::new(28.0, 0.15, 3.5),
            ];
            let polys = vec![
                PolyInput::new(vec![0, 1, 3, 2]),
                PolyInput::new(vec![2, 3, 5, 4]),
                PolyInput::new(vec![6, 7, 9, 8]),
                PolyInput::new(vec![8, 9, 11, 10]),
            ];
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let p1 = (Vec3::new(7.0, 0.0, 3.5), Vec3::new(7.0, 0.0, -3.5));
            let p2 = (Vec3::new(14.0, 0.0, 3.5), Vec3::new(14.0, 0.0, -3.5));
            let p3 = (Vec3::new(21.0, 0.15, 3.5), Vec3::new(21.0, 0.65, -3.5));
            let mut states = vec![
                SearchState {
                    poly: 0,
                    entry_edge: u8::MAX,
                    gap_idx: 0,
                    g_score: 0.0,
                    parent: None,
                    portal: None,
                    step_pos: Vec3::new(2.8, 0.0, 0.0),
                    entry_pos: Vec3::new(2.8, 0.0, 0.0),
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                },
                SearchState {
                    poly: 1,
                    entry_edge: 0,
                    gap_idx: 0,
                    g_score: 1.0,
                    parent: Some(0),
                    portal: Some(p1),
                    step_pos: Vec3::new(7.0, 0.0, 0.0),
                    entry_pos: Vec3::new(7.0, 0.0, 0.0),
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                },
                SearchState {
                    poly: 2,
                    entry_edge: 0,
                    gap_idx: 0,
                    g_score: 2.0,
                    parent: Some(1),
                    portal: Some(p2),
                    step_pos: Vec3::new(14.0, 0.0, 0.0),
                    entry_pos: Vec3::new(14.0, 0.40, 0.0),
                    stepped_portal: true,
                    leg_corners: Vec::new(),
                    closed: true,
                },
                SearchState {
                    poly: 3,
                    entry_edge: 0,
                    gap_idx: 0,
                    g_score: 3.0,
                    parent: Some(2),
                    portal: Some(p3),
                    step_pos: Vec3::new(21.0, 0.40, 0.0),
                    entry_pos: Vec3::new(21.0, 0.40, 0.0),
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                },
                SearchState {
                    poly: 3,
                    entry_edge: u8::MAX,
                    gap_idx: 0,
                    g_score: 4.0,
                    parent: Some(3),
                    portal: None,
                    step_pos: Vec3::new(25.2, 0.40, 0.0),
                    entry_pos: Vec3::new(25.2, 0.40, 0.0),
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                },
            ];
            let chain: Vec<usize> = (0..states.len()).collect();
            let (stats, out) = run_differential(
                "stepped_two_deck_tilted_riser",
                &mesh,
                &states,
                &chain,
                None,
                false,
                &[],
                0.34,
            );
            // Stepped portal retained a real non-zero riser and shifted toward +Z (lower riser).
            assert!(
                (out[2].1.y - out[2].0.y).abs() > 0.1,
                "expected stepped portal riser preserved, got {:?}",
                out[2]
            );
            assert!(
                out[2].0.z > 0.05,
                "expected stepped portal to shift toward lower +Z riser, got {:?}",
                out[2]
            );
            assert!(stats.pass2_portals_golden_searched >= 1);
            assert_eq!(stats.pass2_passes_run, 2);

            // Case D2: Direct check of the `cur_entry == cur_step` guard in Pass 2 when
            // `stepped_portal == false` and Pass 1 is bypassed (`has_revisited_poly = true`).
            states[2].stepped_portal = false;
            let (stats_d2, out_d2) = run_differential(
                "cur_entry_ne_cur_step_guard",
                &mesh,
                &states,
                &chain,
                None,
                true,
                &[],
                0.34,
            );
            assert!(stats_d2.pass2_portals_golden_searched >= 1);
            assert_eq!(out_d2[2].0, out_d2[2].1);

            // Case D3: Independent check of the `!st.stepped_portal` guard when
            // `cur_entry == cur_step` (crossed-slope stepped portal where `grad == 0.0` at z = 0,
            // yet moving toward +Z lowers the heavy child-polygon leg by > 1,100x `improve_eps`).
            let verts_d3 = vec![
                // poly 0 (flat, y = 0.40, cost_mul = 1.0): x in [7, 14], z in [-3.5, 3.5]
                Vec3::new(7.0, 0.40, -3.5),
                Vec3::new(7.0, 0.40, 3.5),
                Vec3::new(14.0, 0.40, -3.5),
                Vec3::new(14.0, 0.40, 3.5),
                // poly 1 (planar crossed slope, cost_mul = 100.0): y(14, 0) = 0.40, tilted in X and Z
                Vec3::new(14.0, 0.90, -3.5),
                Vec3::new(14.0, -0.10, 3.5),
                Vec3::new(14.5, -0.50, 3.5),
                Vec3::new(14.5, 0.50, -3.5),
            ];
            let mut p1_d3 = PolyInput::new(vec![4, 5, 6, 7]);
            p1_d3.cost_mul = 100.0;
            let mesh_d3 =
                NavMesh::from_polys(verts_d3, &[PolyInput::new(vec![0, 1, 3, 2]), p1_d3]).unwrap();
            assert!(poly_is_planar(mesh_d3.vertices(), &mesh_d3.polys()[0]));
            assert!(poly_is_planar(mesh_d3.vertices(), &mesh_d3.polys()[1]));
            let states_d3 = vec![
                SearchState {
                    poly: 0,
                    entry_edge: u8::MAX,
                    gap_idx: 0,
                    g_score: 0.0,
                    parent: None,
                    portal: None,
                    step_pos: Vec3::new(7.0, 0.40, 0.0),
                    entry_pos: Vec3::new(7.0, 0.40, 0.0),
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                },
                SearchState {
                    poly: 1,
                    entry_edge: 0,
                    gap_idx: 0,
                    g_score: 7.0,
                    parent: Some(0),
                    portal: Some((Vec3::new(14.0, 0.40, 3.5), Vec3::new(14.0, 0.40, -3.5))),
                    step_pos: Vec3::new(14.0, 0.40, 0.0),
                    entry_pos: Vec3::new(14.0, 0.40, 0.0),
                    stepped_portal: true,
                    leg_corners: Vec::new(),
                    closed: true,
                },
                SearchState {
                    poly: 1,
                    entry_edge: u8::MAX,
                    gap_idx: 0,
                    g_score: 10.0,
                    parent: Some(1),
                    portal: None,
                    step_pos: Vec3::new(14.5, 0.0, 0.0),
                    entry_pos: Vec3::new(14.5, 0.0, 0.0),
                    stepped_portal: false,
                    leg_corners: Vec::new(),
                    closed: true,
                },
            ];
            let chain_d3: Vec<usize> = vec![0, 1, 2];
            let (stats_d3, out_d3) = run_differential(
                "stepped_portal_zero_initial_riser_guard",
                &mesh_d3,
                &states_d3,
                &chain_d3,
                None,
                true,
                &[],
                0.34,
            );
            assert_eq!(stats_d3.pass2_portals_skipped_optimal, 0);
            assert!(stats_d3.pass2_portals_golden_searched >= 1);
            assert!(
                out_d3[1].0.z > 0.05 && out_d3[1].1.y < out_d3[1].0.y,
                "expected crossed-slope stepped portal to shift toward +Z and descend, got {:?}",
                out_d3[1]
            );
        }

        // Case E: Twisted non-planar saddle quads (and mixed planar/non-planar boundary) MUST NOT
        // take the planar fast path, and still hit `!pass_changed` early exit after sweep 0 when
        // golden-section makes zero moves.
        {
            let n = 4u32;
            let mut verts = Vec::new();
            for i in 0..=n {
                let y_lo = if i % 2 == 0 { 0.0 } else { 0.3 };
                let y_hi = if i % 2 == 0 { 0.3 } else { 0.0 };
                verts.push(Vec3::new(7.0 * i as f32, y_lo, -3.5));
                verts.push(Vec3::new(7.0 * i as f32, y_hi, 3.5));
            }
            let polys: Vec<_> = (0..n)
                .map(|i| PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]))
                .collect();
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let a = Vec3::new(2.8, 0.15, 0.0);
            let b = Vec3::new(7.0 * n as f32 - 2.8, 0.15, 0.0);
            let (mut states, chain) = build_strip_chain(&mesh, a, b);
            let (stats, out_e) = run_differential(
                "saddle_nonplanar_4",
                &mesh,
                &states,
                &chain,
                None,
                false,
                &[],
                0.34,
            );
            assert_eq!(stats.pass2_portals_skipped_optimal, 0);
            assert_eq!(stats.pass2_portals_golden_searched, 6);
            assert_eq!(stats.pass2_passes_run, 2);

            // Re-running from the already-converged saddle crossings still golden-searches all 3
            // non-planar portals on sweep 0 (`0` skips) and exits early via `!pass_changed`.
            for (st, &(sp, ep)) in states.iter_mut().zip(out_e.iter()) {
                st.step_pos = sp;
                st.entry_pos = ep;
            }
            let (stats_conv, _) = run_differential(
                "saddle_nonplanar_4_converged",
                &mesh,
                &states,
                &chain,
                None,
                false,
                &[],
                0.34,
            );
            assert_eq!(stats_conv.pass2_portals_skipped_optimal, 0);
            assert_eq!(stats_conv.pass2_portals_golden_searched, 3);
            assert_eq!(stats_conv.pass2_passes_run, 1);

            // Mixed planarity: flat poly 0 -> twisted saddle poly 1 -> flat poly 2.
            let mixed_verts = vec![
                Vec3::new(0.0, 0.0, -3.5),
                Vec3::new(0.0, 0.0, 3.5),
                Vec3::new(7.0, 0.0, -3.5),
                Vec3::new(7.0, 0.0, 3.5),
                Vec3::new(14.0, 0.3, -3.5),
                Vec3::new(14.0, -0.3, 3.5),
                Vec3::new(21.0, 0.3, -3.5),
                Vec3::new(21.0, -0.3, 3.5),
            ];
            let mixed_mesh = NavMesh::from_polys(
                mixed_verts,
                &[
                    PolyInput::new(vec![0, 1, 3, 2]),
                    PolyInput::new(vec![2, 3, 5, 4]),
                    PolyInput::new(vec![4, 5, 7, 6]),
                ],
            )
            .unwrap();
            assert!(poly_is_planar(
                mixed_mesh.vertices(),
                &mixed_mesh.polys()[0]
            ));
            assert!(!poly_is_planar(
                mixed_mesh.vertices(),
                &mixed_mesh.polys()[1]
            ));
            assert!(poly_is_planar(
                mixed_mesh.vertices(),
                &mixed_mesh.polys()[2]
            ));
            let (m_states, m_chain) = build_strip_chain(
                &mixed_mesh,
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(19.0, 0.0, 0.0),
            );
            let (m_stats, _) = run_differential(
                "mixed_planar_nonplanar",
                &mixed_mesh,
                &m_states,
                &m_chain,
                None,
                false,
                &[],
                0.34,
            );
            assert_eq!(m_stats.pass2_portals_skipped_optimal, 0);
            assert!(m_stats.pass2_portals_golden_searched >= 2);
        }

        // Case F: Obstacle blocking optimal crossing (triggers bisection backoff) + revisited poly.
        {
            let n = 4u32;
            let rise = 0.07_f32;
            let p = |i: u32, z: f32| Vec3::new(7.0 * i as f32, rise * (i % 2) as f32, z);
            let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
            let polys: Vec<_> = (0..n)
                .map(|i| PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]))
                .collect();
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let c = NavObstacle::cylinder(0.6, 1.0);
            let obs = [ObstacleFootprint::from_pose(
                Vec3::new(14.0, 0.0, 1.2),
                Quat::IDENTITY,
                c.kind,
                c.half_extents,
                true,
            )];
            let a = p(0, 2.5).lerp(p(1, 2.5), 0.4);
            let b = p(n, 2.5).lerp(p(n - 1, 2.5), 0.4);
            let (states, chain) = build_strip_chain(&mesh, a, b);
            let initial_z2 = states[2].step_pos.z;
            let (stats, out) = run_differential(
                "obstructed_bisect_revisited",
                &mesh,
                &states,
                &chain,
                None,
                true,
                &obs,
                0.34,
            );
            assert_eq!(stats.pass1_runs_skipped_unchanged, 0);
            assert_eq!(stats.pass1_runs_verified, 0);
            assert!(stats.pass2_portals_golden_searched > 0);
            assert_eq!(stats.pass2_passes_run, 2);
            assert!(
                (out[2].0.z - initial_z2).abs() > 0.05 && out[2].0.z < 1.2 - 0.6 - 0.34,
                "expected portal 2 to advance via bisection backoff while respecting radius+obstacle clearance, got {:?}",
                out[2]
            );
        }

        // Case G: `partial_tail = Some(...)` makes the final chain entry movable (`pos_i + 1 == n`).
        {
            let n = 4u32;
            let rise = 0.07_f32;
            let p = |i: u32, z: f32| Vec3::new(7.0 * i as f32, rise * (i % 2) as f32, z);
            let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
            let polys: Vec<_> = (0..n)
                .map(|i| PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]))
                .collect();
            let mesh = NavMesh::from_polys(verts, &polys).unwrap();
            let a_opt = p(0, 0.0).lerp(p(1, 0.0), 0.4);
            let tail_opt = p(n, 0.0).lerp(p(n - 1, 0.0), 0.4);
            let (mut states_opt, _) = build_strip_chain(&mesh, a_opt, tail_opt);
            states_opt.pop(); // Final state is now the last portal (`pos_i + 1 == n`).
            let chain_opt: Vec<usize> = (0..states_opt.len()).collect();
            let (stats_opt, _) = run_differential(
                "partial_tail_optimal",
                &mesh,
                &states_opt,
                &chain_opt,
                Some((&[], tail_opt)),
                false,
                &[],
                0.34,
            );
            assert_eq!(stats_opt.pass1_runs_skipped_unchanged, 1);
            assert_eq!(stats_opt.pass2_portals_skipped_optimal, 3);
            assert_eq!(stats_opt.pass2_portals_golden_searched, 0);
            assert_eq!(stats_opt.pass2_passes_run, 1);

            let a_off = p(0, -2.0).lerp(p(1, -2.0), 0.4);
            let tail_off = p(n, 2.0).lerp(p(n - 1, 2.0), 0.4);
            let (mut states_off, _) = build_strip_chain(&mesh, a_off, tail_off);
            states_off.pop();
            let chain_off: Vec<usize> = (0..states_off.len()).collect();
            let (stats_off, out_off) = run_differential(
                "partial_tail_offcenter",
                &mesh,
                &states_off,
                &chain_off,
                Some((&[], tail_off)),
                false,
                &[],
                0.34,
            );
            assert_eq!(stats_off.pass1_runs_verified, 1);
            assert!(
                out_off.last().unwrap().0.z > 0.5,
                "expected final portal to shift toward off-center partial_tail, got {:?}",
                out_off.last()
            );
        }
    }

    #[test]
    fn shortcut_safe_chain_max_j_clamp_bit_identical_to_reference_and_boundaries() {
        use super::*;
        use crate::PolyInput;

        let build_flat_strip = |n: u32, cost_at: &dyn Fn(u32) -> f32| -> NavMesh {
            let p = |i: u32, z: f32| Vec3::new(4.0 * i as f32, 0.0, z);
            let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
            let polys: Vec<_> = (0..n)
                .map(|i| {
                    let mut pi = PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]);
                    pi.cost_mul = cost_at(i);
                    pi
                })
                .collect();
            NavMesh::from_polys(verts, &polys).unwrap()
        };

        let assert_vec_bit_eq = |label: &str, fast: &[Vec3], ref_out: &[Vec3]| {
            assert_eq!(fast.len(), ref_out.len(), "{label}: len mismatch");
            for (k, (&f, &r)) in fast.iter().zip(ref_out.iter()).enumerate() {
                assert_eq!(
                    (f.x.to_bits(), f.y.to_bits(), f.z.to_bits()),
                    (r.x.to_bits(), r.y.to_bits(), r.z.to_bits()),
                    "{label}: pt {k} mismatch fast={f:?} ref={r:?}"
                );
            }
        };

        let check = |label: &str, mesh: &NavMesh, chain: &[(Vec3, u32, bool)]| -> Vec<Vec3> {
            let q = PathQuery::default();
            let fast = shortcut_safe_chain_inner(mesh, chain, &[], &q, true);
            let ref_out = shortcut_safe_chain_inner(mesh, chain, &[], &q, false);
            assert_vec_bit_eq(label, &fast, &ref_out);
            fast
        };

        // Helper building a collinear chain of length `n + 1` along `z = 0`.
        let make_chain = |n: usize, boundary_at: Option<usize>| -> Vec<(Vec3, u32, bool)> {
            let mut ch = Vec::with_capacity(n + 1);
            ch.push((Vec3::new(1.0, 0.0, 0.0), 0, false));
            for k in 1..n {
                ch.push((
                    Vec3::new(4.0 * k as f32, 0.0, 0.0),
                    k as u32,
                    boundary_at == Some(k),
                ));
            }
            ch.push((
                Vec3::new(4.0 * (n - 1) as f32 + 3.0, 0.0, 0.0),
                (n - 1) as u32,
                boundary_at == Some(n),
            ));
            ch
        };

        // (a) k* = i + 1 (step boundary AND cost_mul change) -> cannot shortcut past index 1.
        {
            let mesh_step = build_flat_strip(5, &|_| 1.0);
            let out_step = check("k_star_i_plus_1_step", &mesh_step, &make_chain(5, Some(1)));
            assert_eq!(out_step[1], Vec3::new(4.0, 0.0, 0.0));

            let mesh_cost = build_flat_strip(5, &|idx| if idx == 1 { 3.0 } else { 1.0 });
            let out_cost = check("k_star_i_plus_1_cost", &mesh_cost, &make_chain(5, None));
            assert_eq!(out_cost[1], Vec3::new(4.0, 0.0, 0.0));
        }

        // (b) k* = i + 2 (step boundary AND cost_mul change) -> MUST shortcut straight to index 2
        //     (skipping index 1) while blocking index 3! Catches off-by-one `max_j = i + offset`.
        {
            let mesh_step = build_flat_strip(5, &|_| 1.0);
            let out_step = check("k_star_i_plus_2_step", &mesh_step, &make_chain(5, Some(2)));
            assert_eq!(out_step[0], Vec3::new(1.0, 0.0, 0.0));
            assert_eq!(out_step[1], Vec3::new(8.0, 0.0, 0.0));

            let mesh_cost = build_flat_strip(5, &|idx| if idx == 2 { 3.0 } else { 1.0 });
            let out_cost = check("k_star_i_plus_2_cost", &mesh_cost, &make_chain(5, None));
            assert_eq!(out_cost[0], Vec3::new(1.0, 0.0, 0.0));
            assert_eq!(out_cost[1], Vec3::new(8.0, 0.0, 0.0));
        }

        // (c) k* = orig_max_j (step boundary AND cost_mul change on the window's final endpoint)
        //     -> MUST still shortcut straight from 0 to `orig_max_j`, guarding against erroneously
        //     shrinking `max_j` when `chain[orig_max_j]` is a boundary or cost transition.
        {
            let n = SHORTCUT_WINDOW;
            let mesh_step = build_flat_strip(n as u32, &|_| 1.0);
            let chain_step = make_chain(n, Some(n));
            let out_step = check("k_star_orig_max_j_step", &mesh_step, &chain_step);
            assert_eq!(out_step.len(), 2);
            assert_eq!(out_step[0], chain_step[0].0);
            assert_eq!(out_step[1], chain_step[n].0);

            let mesh_cost = build_flat_strip(n as u32, &|idx| {
                if idx == (n - 1) as u32 { 3.0 } else { 1.0 }
            });
            // Place `chain_cost[n]` on the shared boundary portal entering high-cost poly `n - 1`
            // (with `chain_cost[0..n]` strictly inside cost-1.0 polys `0..=(n - 2)`).
            let mut chain_cost = Vec::with_capacity(n + 1);
            chain_cost.push((Vec3::new(1.0, 0.0, 0.0), 0, false));
            chain_cost.push((Vec3::new(2.0, 0.0, 0.0), 0, false));
            for k in 2..n {
                chain_cost.push((
                    Vec3::new(4.0 * (k - 1) as f32, 0.0, 0.0),
                    (k - 1) as u32,
                    false,
                ));
            }
            chain_cost.push((
                Vec3::new(4.0 * (n - 1) as f32, 0.0, 0.0),
                (n - 1) as u32,
                false,
            ));
            let out_cost = check("k_star_orig_max_j_cost", &mesh_cost, &chain_cost);
            assert_eq!(out_cost.len(), 2);
            assert_eq!(out_cost[0], chain_cost[0].0);
            assert_eq!(out_cost[1], chain_cost[n].0);
        }

        // (d) `orig_max_j == i + 1` (final 2-vertex tail) for both step boundary and cost change.
        {
            let mesh_step = build_flat_strip(3, &|_| 1.0);
            let out_step = check(
                "orig_max_j_eq_i_plus_1_step",
                &mesh_step,
                &make_chain(2, Some(1)),
            );
            assert_eq!(out_step.len(), 3);

            let mesh_cost = build_flat_strip(3, &|idx| if idx == 1 { 3.0 } else { 1.0 });
            let out_cost = check(
                "orig_max_j_eq_i_plus_1_cost",
                &mesh_cost,
                &make_chain(2, None),
            );
            assert_eq!(out_cost.len(), 3);
        }
    }

    #[test]
    fn issue_288_rolling_strip_repro_complete_and_symmetric() {
        use super::*;
        use crate::{NavObstacle, PolyInput};
        for rise in [0.0_f32, 0.07_f32] {
            for n in [2u32, 12, 48] {
                let p = |i: u32, z: f32| Vec3::new(7.0 * i as f32, rise * (i % 2) as f32, z);
                let verts: Vec<Vec3> = (0..=n).flat_map(|i| [p(i, -3.5), p(i, 3.5)]).collect();
                let polys: Vec<_> = (0..n)
                    .map(|i| PolyInput::new(vec![i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2]))
                    .collect();
                let mesh = NavMesh::from_polys(verts, &polys).unwrap();
                let c = NavObstacle::cylinder(0.26, 1.0);
                let obs = [ObstacleFootprint::from_pose(
                    p(n - 1, -2.4) + Vec3::X * 2.5,
                    Quat::IDENTITY,
                    c.kind,
                    c.half_extents,
                    true,
                )];
                let q = PathQuery {
                    agent_radius: 0.34,
                    obstacles: &obs,
                    ..Default::default()
                };
                let a = p(0, 0.0).lerp(p(1, 0.0), 0.4);
                let b = p(n, 0.0).lerp(p(n - 1, 0.0), 0.4);

                let fwd = find_path(&mesh, a, b, &q).unwrap();
                let rev = find_path(&mesh, b, a, &q).unwrap();
                assert_eq!(fwd.status, PathStatus::Complete);
                assert_eq!(rev.status, PathStatus::Complete);
                if rise == 0.0 {
                    assert_eq!(fwd.waypoints, vec![a, b]);
                } else {
                    assert_eq!(fwd.waypoints.len(), n as usize + 1);
                    for (k, wp) in fwd.waypoints.iter().enumerate() {
                        assert!(
                            wp.z.abs() < 1e-6,
                            "rise={rise} n={n} wp[{k}]={wp:?} drifted off z=0"
                        );
                        if k > 0 && k < n as usize {
                            let expected_y = rise * (k as u32 % 2) as f32;
                            assert!(
                                (wp.y - expected_y).abs() < 1e-6,
                                "rise={rise} n={n} wp[{k}]={wp:?} expected y={expected_y}"
                            );
                        }
                    }
                }
                let mut rev_flipped = rev.waypoints;
                rev_flipped.reverse();
                assert_eq!(
                    fwd.waypoints, rev_flipped,
                    "rise={rise} n={n}: forward and reversed paths must match exactly"
                );
            }
        }
    }

    #[test]
    fn cylinder_tangent_detour_corners_and_edge_cases() {
        use super::*;
        use crate::PolyInput;
        let obs = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        );
        let r_agent = 0.35_f32;
        let r0 = 2.0_f64 + r_agent as f64;
        let verify_chain_clear = |o: &ObstacleFootprint,
                                  r: f32,
                                  start: Vec3,
                                  corners: &[(f32, f32)],
                                  end: Vec3,
                                  label: &str| {
            let mut prev = start;
            for &(rx, rz) in corners {
                let p = Vec3::new(rx, 0.0, rz);
                assert!(
                    o.push_out_xz(p, r).is_none(),
                    "{label}: emitted corner {p:?} penetrated B(c, r0)"
                );
                assert!(
                    o.blocked_interval_on_segment(prev, p, r).is_none(),
                    "{label}: chain leg {prev:?} -> {p:?} penetrated B(c, r0)"
                );
                prev = p;
            }
            assert!(
                o.blocked_interval_on_segment(prev, end, r).is_none(),
                "{label}: closing leg {prev:?} -> {end:?} penetrated B(c, r0)"
            );
        };

        // 1. Direct `tangent_intersection_xz` guards (`denom < 0.5`, `0.51`, zero, NaN)
        //    and extreme coordinates / radii (`MAX_NAV_COORD`, `50_000 m`, `1e-5 m`).
        assert!(tangent_intersection_xz(0.0, 0.0, 2.35, 1.0, 0.0, -1.0, 0.0).is_none());
        // `denom = 1 + (-0.51) = 0.49 < 0.5` rejected; `denom = 1 + (-0.49) = 0.51 >= 0.5` accepted.
        let s49 = (1.0_f64 - 0.51 * 0.51).sqrt();
        let s51 = (1.0_f64 - 0.49 * 0.49).sqrt();
        assert!(tangent_intersection_xz(0.0, 0.0, 2.35, 1.0, 0.0, -0.51, s49).is_none());
        assert!(tangent_intersection_xz(0.0, 0.0, 2.35, 1.0, 0.0, -0.49, s51).is_some());
        assert!(tangent_intersection_xz(0.0, 0.0, 2.35, 0.0, 0.0, 0.0, 0.0).is_none());
        assert!(tangent_intersection_xz(f64::NAN, 0.0, 2.35, 1.0, 0.0, 0.0, 1.0).is_none());
        let big_pt = tangent_intersection_xz(99_000.0, -99_000.0, 2.35, 0.0, 1.0, 1.0, 0.0)
            .expect("90-deg intersection at 99 km");
        assert!(big_pt.0 as f64 - 99_000.0 > 2.35);
        assert!(big_pt.1 as f64 - (-99_000.0) > 2.35);
        let huge_obs = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(50_000.0, 1.5, 50_000.0),
            true,
        );
        let huge_tc = cylinder_tangent_detour_corners_xz(
            &huge_obs,
            Vec3::new(0.0, 0.0, 50_000.5),
            Vec3::new(90_000.0, 0.0, 0.0),
            0.5,
            0.15,
        );
        assert!(huge_tc.eligible && huge_tc.short_len == 1);
        verify_chain_clear(
            &huge_obs,
            0.5,
            Vec3::new(0.0, 0.0, 50_000.5),
            huge_tc.short_slice(),
            Vec3::new(90_000.0, 0.0, 0.0),
            "r_obs=50_000m",
        );
        let tiny_obs = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(1e-5, 1.5, 1e-5),
            true,
        );
        let tiny_tc = cylinder_tangent_detour_corners_xz(
            &tiny_obs,
            Vec3::new(-1e-4, 0.0, 0.0),
            Vec3::new(1e-4, 0.0, 0.0),
            0.0,
            0.0,
        );
        assert!(tiny_tc.eligible && tiny_tc.short_len == 2);
        verify_chain_clear(
            &tiny_obs,
            0.0,
            Vec3::new(-1e-4, 0.0, 0.0),
            &tiny_tc.short_slice()[..1],
            Vec3::new(1e-4, 0.0, 0.0),
            "r_obs=1e-5m agent_radius=0 +Z",
        );
        verify_chain_clear(
            &tiny_obs,
            0.0,
            Vec3::new(-1e-4, 0.0, 0.0),
            &tiny_tc.short_slice()[1..2],
            Vec3::new(1e-4, 0.0, 0.0),
            "r_obs=1e-5m agent_radius=0 -Z",
        );

        // 2. Non-cylinder, negative half-extent, tiny `r0 <= 1e-12`, all NaN inputs, and interior
        //    XZ overpass (`ds < r0` or `de < r0`) return ineligible; `zero_cyl` with positive
        //    `agent_radius`, `agent_radius = 0`, and negative `extra_world` remain valid.
        let box_obs = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &box_obs,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                0.15,
            )
            .eligible
        );
        let mut neg_cyl = obs;
        neg_cyl.half_extents.x = -0.1;
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &neg_cyl,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                0.15,
            )
            .eligible
        );
        let mut zero_cyl = obs;
        zero_cyl.half_extents.x = 0.0;
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &zero_cyl,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                0.0,
                0.15,
            )
            .eligible
        );
        let zero_cyl_r = cylinder_tangent_detour_corners_xz(
            &zero_cyl,
            Vec3::new(-5.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            0.5,
            0.15,
        );
        assert!(zero_cyl_r.eligible && zero_cyl_r.short_len == 2 && zero_cyl_r.long_len == 0);
        verify_chain_clear(
            &zero_cyl,
            0.5,
            Vec3::new(-5.0, 0.0, 0.0),
            &zero_cyl_r.short_slice()[..1],
            Vec3::new(5.0, 0.0, 0.0),
            "zero_cyl r=0.5 +Z",
        );
        verify_chain_clear(
            &zero_cyl,
            0.5,
            Vec3::new(-5.0, 0.0, 0.0),
            &zero_cyl_r.short_slice()[1..2],
            Vec3::new(5.0, 0.0, 0.0),
            "zero_cyl r=0.5 -Z",
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &obs,
                Vec3::new(f32::NAN, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                0.15,
            )
            .eligible
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &obs,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, f32::NAN),
                r_agent,
                0.15,
            )
            .eligible
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &obs,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                f32::NAN,
                0.15,
            )
            .eligible
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &obs,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                f32::NAN,
            )
            .eligible
        );
        let mut nan_center_cyl = obs;
        nan_center_cyl.center.x = f32::NAN;
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &nan_center_cyl,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                0.15,
            )
            .eligible
        );
        let mut nan_radius_cyl = obs;
        nan_radius_cyl.half_extents.x = f32::NAN;
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &nan_radius_cyl,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                0.15,
            )
            .eligible
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &obs,
                Vec3::new(0.5, 5.0, 0.5),
                Vec3::new(5.0, 0.0, 0.0),
                r_agent,
                0.15,
            )
            .eligible
        );
        assert!(
            !cylinder_tangent_detour_corners_xz(
                &obs,
                Vec3::new(-5.0, 0.0, 0.0),
                Vec3::new(0.5, 5.0, 0.5),
                r_agent,
                0.15,
            )
            .eligible
        );
        let neg_extra = cylinder_tangent_detour_corners_xz(
            &obs,
            Vec3::new(-5.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            0.0,
            -0.5,
        );
        assert!(neg_extra.eligible && neg_extra.short_len == 2);
        verify_chain_clear(
            &obs,
            0.0,
            Vec3::new(-5.0, 0.0, 0.0),
            &neg_extra.short_slice()[..1],
            Vec3::new(5.0, 0.0, 0.0),
            "negative extra_world + agent_radius=0 +Z",
        );
        verify_chain_clear(
            &obs,
            0.0,
            Vec3::new(-5.0, 0.0, 0.0),
            &neg_extra.short_slice()[1..2],
            Vec3::new(5.0, 0.0, 0.0),
            "negative extra_world + agent_radius=0 -Z",
        );

        // 3. Symmetry handedness (`(-9, 0) -> (+9, 0)` emits `+Z` first then `-Z` in `short`)
        //    plus unequal-distance diagonal collinear endpoints (`(-3, -7) -> (9, 21)` and
        //    `(-5, -11) -> (15, 33)`) staying symmetric in `short` (`long_len == 0`) despite
        //    `±1e-16` normalization rounding.
        let sym = cylinder_tangent_detour_corners_xz(
            &obs,
            Vec3::new(-9.0, 0.0, 0.0),
            Vec3::new(9.0, 0.0, 0.0),
            r_agent,
            0.15,
        );
        assert!(sym.eligible && sym.short_len == 2 && sym.long_len == 0);
        let sym_pts = sym.short_slice();
        assert!(sym_pts[0].1 > 0.0 && sym_pts[1].1 < 0.0);
        assert!((sym_pts[0].0).abs() < 1e-5 && (sym_pts[1].0).abs() < 1e-5);
        assert!((sym_pts[0].1 + sym_pts[1].1).abs() < 1e-5);
        for (diag_s, diag_e) in [
            (Vec3::new(-3.0, 0.0, -7.0), Vec3::new(9.0, 0.0, 21.0)),
            (Vec3::new(-5.0, 0.0, -11.0), Vec3::new(15.0, 0.0, 33.0)),
        ] {
            let diag = cylinder_tangent_detour_corners_xz(&obs, diag_s, diag_e, r_agent, 0.15);
            assert!(
                diag.eligible && diag.short_len == 2 && diag.long_len == 0,
                "unequal-distance diagonal collinear endpoints ({diag_s:?} -> {diag_e:?}) must keep both 180-deg sides in short: {:?}",
                (diag.short_len, diag.long_len)
            );
            verify_chain_clear(
                &obs,
                r_agent,
                diag_s,
                &diag.short_slice()[..1],
                diag_e,
                "diag collinear side 0",
            );
            verify_chain_clear(
                &obs,
                r_agent,
                diag_s,
                &diag.short_slice()[1..2],
                diag_e,
                "diag collinear side 1",
            );
        }

        // 4. All 4 angular regimes + near-zero grazing guard + full segment clearance on EVERY leg:
        //    Note `2.35_f32 < (2.0_f32 as f64) + (0.35_f32 as f64)` by 8.9e-8, so `r_rim` is the
        //    exact tightest unblocked `f32` rim coordinate outside `B(0, 2.0 + 0.35)`.
        let r_rim = 2.35_f32.next_up();
        assert!(
            obs.push_out_xz(Vec3::new(0.0, 0.0, r_rim), r_agent)
                .is_none()
        );
        //    4a. Grazing `(0, r_rim) -> (9, r_rim ± 1e-5)`: short side emits 1 corner (not 4),
        //        deferred long side emits 3 corners (`209°` wrap), every chain segment clear.
        let g_start = Vec3::new(0.0, 0.0, r_rim);
        let g_clear_end = Vec3::new(9.0, 0.0, r_rim + 1e-5);
        let graze = cylinder_tangent_detour_corners_xz(&obs, g_start, g_clear_end, r_agent, 0.0);
        assert_eq!((graze.short_len, graze.long_len), (1, 3));
        assert!(
            graze.short[0].0.abs() < 1e-4 && graze.short[0].1 > r_rim,
            "slightly-clear grazing corner must stay at +Z rim: {:?}",
            graze.short[0]
        );
        verify_chain_clear(
            &obs,
            r_agent,
            g_start,
            graze.short_slice(),
            g_clear_end,
            "4a clear short",
        );
        verify_chain_clear(
            &obs,
            r_agent,
            g_start,
            graze.long_slice(),
            g_clear_end,
            "4a clear long",
        );

        let g_blk_end = Vec3::new(9.0, 0.0, r_rim - 1e-5);
        let blk_graze = cylinder_tangent_detour_corners_xz(&obs, g_start, g_blk_end, r_agent, 0.0);
        assert_eq!((blk_graze.short_len, blk_graze.long_len), (1, 3));
        assert!(
            blk_graze.short[0].0 > 0.0 && blk_graze.short[0].1 > r_rim,
            "slightly-blocked grazing corner must advance strictly in +X: {:?}",
            blk_graze.short[0]
        );
        verify_chain_clear(
            &obs,
            r_agent,
            g_start,
            blk_graze.short_slice(),
            g_blk_end,
            "4a blk short",
        );
        verify_chain_clear(
            &obs,
            r_agent,
            g_start,
            blk_graze.long_slice(),
            g_blk_end,
            "4a blk long",
        );

        //    4a'. Close-rim `(0, r_rim) -> (0.5, r_rim)` (`Δφ_long > 270°`): 1 short + 4 long.
        let w4_end = Vec3::new(0.5, 0.0, r_rim);
        let wrap4 = cylinder_tangent_detour_corners_xz(&obs, g_start, w4_end, r_agent, 0.0);
        assert_eq!((wrap4.short_len, wrap4.long_len), (1, 4));
        verify_chain_clear(
            &obs,
            r_agent,
            g_start,
            wrap4.short_slice(),
            w4_end,
            "4a' short",
        );
        verify_chain_clear(
            &obs,
            r_agent,
            g_start,
            wrap4.long_slice(),
            w4_end,
            "4a' long",
        );

        //    4b. Exact antipodal rim `(-r_rim, 0) -> (+r_rim, 0)`: `Δφ == 180°` on both sides
        //        emits 2 + 2 = 4 corners in `short` (both sides have `cross_pq == 0.0`), 0 in `long`.
        let anti_s = Vec3::new(-r_rim, 0.0, 0.0);
        let anti_e = Vec3::new(r_rim, 0.0, 0.0);
        let anti = cylinder_tangent_detour_corners_xz(&obs, anti_s, anti_e, r_agent, 0.0);
        assert_eq!((anti.short_len, anti.long_len), (4, 0));
        verify_chain_clear(&obs, r_agent, anti_s, &anti.short[0..2], anti_e, "4b +Z");
        verify_chain_clear(&obs, r_agent, anti_s, &anti.short[2..4], anti_e, "4b -Z");

        //    4c. `90°` short + `270°` long: `(-r_rim, 0) -> (0, r_rim)` emits 1 short + 3 long,
        //        with every corner and chain leg verified clear.
        let q_end = Vec3::new(0.0, 0.0, r_rim);
        let q = cylinder_tangent_detour_corners_xz(&obs, anti_s, q_end, r_agent, 0.0);
        assert_eq!((q.short_len, q.long_len), (1, 3));
        assert!(
            q.short[0].0 < -r_rim && q.short[0].1 > r_rim,
            "short 90° corner must sit in NW quadrant: {:?}",
            q.short[0]
        );
        verify_chain_clear(&obs, r_agent, anti_s, q.short_slice(), q_end, "4c short");
        verify_chain_clear(&obs, r_agent, anti_s, q.long_slice(), q_end, "4c long");

        //    4d. Exact closed-rim points (`3-4-5` Pythagorean triple on `r0 = 2.5` + non-dyadic
        //        `next_up` rim point) stay eligible and emit clear chains.
        let r_exact_agent = 0.5_f32;
        let p_rim = Vec3::new(1.5, 0.0, 2.0);
        let rim_goal = Vec3::new(-9.0, 0.0, 0.0);
        assert!(obs.push_out_xz(p_rim, r_exact_agent).is_none());
        let rim = cylinder_tangent_detour_corners_xz(&obs, p_rim, rim_goal, r_exact_agent, 0.15);
        assert!(rim.eligible && rim.short_len == 1 && rim.long_len == 2);
        verify_chain_clear(
            &obs,
            r_exact_agent,
            p_rim,
            rim.short_slice(),
            rim_goal,
            "4d pythagorean short",
        );
        verify_chain_clear(
            &obs,
            r_exact_agent,
            p_rim,
            rim.long_slice(),
            rim_goal,
            "4d pythagorean long",
        );

        let rx_rim = 1.41_f32;
        let mut rz_rim = ((r0 * r0 - (rx_rim as f64) * (rx_rim as f64)).sqrt()) as f32;
        while obs
            .push_out_xz(Vec3::new(rx_rim, 0.0, rz_rim), r_agent)
            .is_some()
        {
            rz_rim = rz_rim.next_up();
        }
        let p_rim2 = Vec3::new(rx_rim, 0.0, rz_rim);
        let rim2 = cylinder_tangent_detour_corners_xz(&obs, p_rim2, rim_goal, r_agent, 0.15);
        assert!(rim2.eligible && rim2.short_len == 1 && rim2.long_len == 2);
        verify_chain_clear(
            &obs,
            r_agent,
            p_rim2,
            rim2.short_slice(),
            rim_goal,
            "4d rim2 short",
        );
        verify_chain_clear(
            &obs,
            r_agent,
            p_rim2,
            rim2.long_slice(),
            rim_goal,
            "4d rim2 long",
        );

        //    4e. `!is_short_side` 1-arc branch (`0° <= Δφ <= 90°`) + near-`360°` guard
        //        (`s_se ≈ -4e-13 ∈ (-1e-12, 0.0)` with `c_se ≈ +1.0` must emit 4 long arcs, not 1 or 2).
        let long1_s = Vec3::new(-10.0, 0.0, 0.5);
        let long1_e = Vec3::new(10.0, 0.0, 0.5);
        let long1 = cylinder_tangent_detour_corners_xz(&obs, long1_s, long1_e, r_agent, 0.0);
        assert_eq!((long1.short_len, long1.long_len), (1, 1));
        verify_chain_clear(
            &obs,
            r_agent,
            long1_s,
            long1.short_slice(),
            long1_e,
            "4e long1 short",
        );
        verify_chain_clear(
            &obs,
            r_agent,
            long1_s,
            long1.long_slice(),
            long1_e,
            "4e long1 long",
        );

        let n360_s = Vec3::new(0.0, 0.0, 2.5);
        let n360_e = Vec3::new(1e-12_f32, 0.0, 2.5);
        let n360 = cylinder_tangent_detour_corners_xz(&obs, n360_s, n360_e, r_exact_agent, 0.0);
        assert_eq!(
            (n360.short_len, n360.long_len),
            (1, 4),
            "near-360-deg wrap (s_se ≈ -4e-13, c_se ≈ +1) must emit 4 long arcs"
        );
        verify_chain_clear(
            &obs,
            r_exact_agent,
            n360_s,
            n360.short_slice(),
            n360_e,
            "4e n360 short",
        );
        verify_chain_clear(
            &obs,
            r_exact_agent,
            n360_s,
            n360.long_slice(),
            n360_e,
            "4e n360 long",
        );

        // 5a. Narrow `0.005 m` corridor between cylinder and polygon wall (`z = 2.355`, south sealed):
        //     Pass 1's rim-clamped tangent corner (clamped to `z = 2.355`) + Pass 2 polygon vertices
        //     solve the shoulder strictly forward without backtracking.
        let narrow_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -4.0),
                Vec3::new(-10.0, 0.0, 2.355),
                Vec3::new(10.0, 0.0, 2.355),
                Vec3::new(10.0, 0.0, -4.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let south_seal = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, -3.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        );
        let narrow_obs = [obs, south_seal];
        let narrow_path = find_path(
            &narrow_mesh,
            Vec3::new(-0.15, 0.0, 2.352),
            Vec3::new(9.0, 0.0, 0.0),
            &PathQuery {
                agent_radius: r_agent,
                obstacles: &narrow_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(narrow_path.status, PathStatus::Complete);
        assert!(narrow_path.waypoints.len() >= 2);
        assert!(
            narrow_path.waypoints[1].x > -0.15,
            "narrow cylinder-wall shoulder must move strictly forward: {:?}",
            narrow_path.waypoints
        );
        for seg in narrow_path.waypoints.windows(2) {
            for o in &narrow_obs {
                assert!(
                    o.blocked_interval_on_segment(seg[0], seg[1], r_agent)
                        .is_none(),
                    "narrow corridor leg {seg:?} intersected obstacle"
                );
            }
        }

        // 5b. Two-cylinder `< 1e-3 m` pinch floor consistency (#265 + Pass 1/Pass 2 P1s):
        //     exact dyadic gap `1/2048 = 0.00048828125 m < 1e-3 m` between `obs_south` and
        //     `obs_north` (`r = 2.0, agent_radius = 0.5 -> r0 = 2.5`) remains `Unreachable` across
        //     all tangent legs, far-wraps, secondary 4-corner fallback, and narrow-gap passes,
        //     while widening to `0.002 m >= 1e-3 m`, routing around open south, or navigating
        //     behind `obs_north` all succeed with zero false positives.
        let pinch_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -4.0),
                Vec3::new(-10.0, 0.0, 4.0),
                Vec3::new(10.0, 0.0, 4.0),
                Vec3::new(10.0, 0.0, -4.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let half_sub_mm = 1.0_f32 / 4096.0; // gap = 1/2048 = 0.00048828125 m < 1e-3 m
        let z_off = 2.5 + half_sub_mm;
        let pinch_obs = [
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, -z_off),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 1.5, 2.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, z_off),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 1.5, 2.0),
                true,
            ),
        ];
        let pinch_goal = Vec3::new(9.0, 0.0, -z_off);
        let pinch_cases = [
            ("distant", Vec3::new(-0.5, 0.0, 0.0), pinch_goal),
            ("rim-hug", Vec3::new(-0.02, 0.0, -0.00005), pinch_goal),
            ("throat-edge", Vec3::new(-0.0001, 0.0, 0.0), pinch_goal),
            // Exact tangent-leg bypass regressions (`(u_p, n_s)` / `(n_e, u_q)` + secondary 4-corner):
            (
                "short-tangent-leg",
                Vec3::new(-0.1, 0.0, 0.0),
                Vec3::new(2.0, 0.0, -z_off + 1.5),
            ),
            (
                "short-tangent-leg-rev",
                Vec3::new(2.0, 0.0, -z_off + 1.5),
                Vec3::new(-0.1, 0.0, 0.0),
            ),
            (
                "secondary-4-corner-fallback",
                Vec3::new(-0.1, 0.0, 0.0),
                Vec3::new(9.0, 0.0, -0.5012),
            ),
        ];
        for (label, start, goal) in pinch_cases {
            assert!(
                pinch_obs
                    .iter()
                    .all(|o| o.push_out_xz(start, 0.5).is_none()
                        && o.push_out_xz(goal, 0.5).is_none()),
                "{label}: test endpoints must lie outside both inflated cylinders"
            );
            let res = find_path(
                &pinch_mesh,
                start,
                goal,
                &PathQuery {
                    agent_radius: 0.5,
                    obstacles: &pinch_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                res.status,
                PathStatus::Unreachable,
                "0.488 mm two-cylinder pinch ({label}) must remain Unreachable, got {:?}",
                res.waypoints
            );
        }
        // West-sealed `long`-branch pinch bypass: sealing the short west arc around `obs_south`
        // forces Dijkstra to try the `long` east wrap through the 0.488 mm pinch, which must fail.
        let open_south_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -10.0),
                Vec3::new(-10.0, 0.0, 4.0),
                Vec3::new(10.0, 0.0, 4.0),
                Vec3::new(10.0, 0.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let west_seal = ObstacleFootprint::from_pose(
            Vec3::new(-5.5, 0.0, -5.5),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(4.5, 1.5, 4.5),
            true,
        );
        let west_sealed_obs = [pinch_obs[0], pinch_obs[1], west_seal];
        let long_start = Vec3::new(-0.1, 0.0, 0.0);
        let long_goal = Vec3::new(0.0, 0.0, -(5.0 + half_sub_mm));
        assert!(
            west_sealed_obs
                .iter()
                .all(|o| o.push_out_xz(long_start, 0.5).is_none()
                    && o.push_out_xz(long_goal, 0.5).is_none())
        );
        let long_pinch = find_path(
            &open_south_mesh,
            long_start,
            long_goal,
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &west_sealed_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            long_pinch.status,
            PathStatus::Unreachable,
            "west-sealed long-branch pinch must stay Unreachable, got {:?}",
            long_pinch.waypoints
        );
        // Widening the gap to 0.002 m >= 1e-3 m restores passability cleanly.
        let wide_gap_obs = [
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, -2.501),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 1.5, 2.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, 2.501),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 1.5, 2.0),
                true,
            ),
        ];
        let wide_res = find_path(
            &pinch_mesh,
            Vec3::new(-0.02, 0.0, -0.00005),
            Vec3::new(9.0, 0.0, -2.501),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &wide_gap_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(wide_res.status, PathStatus::Complete);
        // Opening the south wall while keeping the 0.488 mm north pinch routes around open south.
        let south_wrap = find_path(
            &open_south_mesh,
            Vec3::new(-0.02, 0.0, -0.00005),
            pinch_goal,
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &pinch_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(south_wrap.status, PathStatus::Complete);
        assert!(
            south_wrap.waypoints.iter().any(|w| w.z < -5.0),
            "pinched north side must force wrap around open south: {:?}",
            south_wrap.waypoints
        );
        // Zero false positives on the open side behind `obs_north` while `pinched_segments` is active.
        let open_both_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -10.0),
                Vec3::new(-10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        for (start, goal) in [
            (Vec3::new(0.0, 0.0, 7.0), Vec3::new(5.0, 0.0, 4.0)),
            (Vec3::new(-3.0, 0.0, 4.8), Vec3::new(3.0, 0.0, 4.8)),
        ] {
            let open_res = find_path(
                &open_both_mesh,
                start,
                goal,
                &PathQuery {
                    agent_radius: 0.5,
                    obstacles: &pinch_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                open_res.status,
                PathStatus::Complete,
                "open side behind obs_north ({start:?} -> {goal:?}) must have zero pinch false positives"
            );
            assert!(
                open_res.waypoints.iter().all(|w| w.z > 2.5),
                "open-side route must stay north of obs_north: {:?}",
                open_res.waypoints
            );
        }

        // 5c. Sloped ramp with an overhead cylinder whose vertical band overlaps the polygon's Y
        //     AABB and the ground pillar's tall band, yet sits strictly above the local surface at
        //     the gap midpoint (`mid_y = 5.0 < pair_y_lo = 7.0`): must NOT trigger a false pinch.
        let ramp_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -10.0),
                Vec3::new(-10.0, 0.0, 10.0),
                Vec3::new(10.0, 10.0, 10.0),
                Vec3::new(10.0, 10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let ramp_obs = [
            // Ground pillar blocking the ramp at `(0, 5, 0)`.
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 5.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 5.0, 2.0),
                true,
            ),
            // Overhead cylinder `0.0004 m` in XZ from the pillar, but hovering at `y ∈ [7.5, 9.5]`
            // (`vertical_band_f64(0.5) = [7.0, 10.0]`) well above `poly_surface_y(0, 0, 2.5) = 5.0`.
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 8.5, 5.0004),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.0, 1.0, 2.0),
                true,
            ),
            // Seal the south lane (`z <= 0`) so the route MUST pass north under the overhead cylinder.
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 5.0, -5.5),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(2.0, 5.0, 5.0),
                true,
            ),
        ];
        let ramp_path = find_path(
            &ramp_mesh,
            Vec3::new(-5.0, 2.5, 2.0),
            Vec3::new(5.0, 7.5, 2.0),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &ramp_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            ramp_path.status,
            PathStatus::Complete,
            "overhead cylinder above sloped ramp must not trigger a false pinch"
        );
        assert!(
            ramp_path.waypoints.iter().all(|w| w.z > 0.0),
            "ramp detour must pass cleanly on the open north lane: {:?}",
            ramp_path.waypoints
        );
        for seg in ramp_path.waypoints.windows(2) {
            for o in &ramp_obs {
                assert!(
                    o.blocked_interval_on_segment(seg[0], seg[1], 0.5).is_none(),
                    "ramp leg {seg:?} intersected obstacle"
                );
            }
        }

        // 5d. Sloped 45° ramp (`y = x + 5.0`) with thin pinched cylinders A & B at `(±2.5002, 5.0, 0.0)`
        //     (`y_band = [4.3, 5.7]`, `gap = 0.0004 < 1e-3`): open lanes strictly underneath Cylinder A
        //     (`x ∈ (-2.5, -0.8), y < 4.3`) and strictly above Cylinder B (`x ∈ (0.8, 2.5), y > 5.7`)
        //     must remain `Complete` even when edges cross `[c_a, c_b]` in 2D XZ, while the true
        //     on-ramp `< 1e-3 m` pinch at `(0, 5.0, 0)` stays `Unreachable`.
        let ramp45 = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, -5.0, -10.0),
                Vec3::new(-10.0, -5.0, 10.0),
                Vec3::new(10.0, 15.0, 10.0),
                Vec3::new(10.0, 15.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let thin_cyl_a = ObstacleFootprint::from_pose(
            Vec3::new(-2.5002, 5.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 0.2, 2.0),
            true,
        );
        let thin_cyl_b = ObstacleFootprint::from_pose(
            Vec3::new(2.5002, 5.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 0.2, 2.0),
            true,
        );
        // Under Cylinder A open lane (`x ∈ (-2.5, -0.8), y ∈ (2.5, 4.2) < 4.3`):
        let under_obs = [
            thin_cyl_a,
            thin_cyl_b,
            ObstacleFootprint::from_pose(
                Vec3::new(-6.5, 1.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(3.5, 10.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(4.85, 9.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(5.15, 10.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(-1.6, 3.4, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.05),
                true,
            ),
        ];
        let under_path = find_path(
            &ramp45,
            Vec3::new(-1.6, 3.4, -5.0),
            Vec3::new(-1.6, 3.4, 5.0),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &under_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            under_path.status,
            PathStatus::Complete,
            "open ramp lane strictly under Cylinder A must not be false-blocked by 2D pinch segment"
        );
        for seg in under_path.waypoints.windows(2) {
            for o in &under_obs {
                assert!(o.blocked_interval_on_segment(seg[0], seg[1], 0.5).is_none());
            }
        }
        // Over Cylinder B open lane (`x ∈ (0.8, 2.5), y ∈ (5.8, 7.5) > 5.7`):
        let over_obs = [
            thin_cyl_a,
            thin_cyl_b,
            ObstacleFootprint::from_pose(
                Vec3::new(-4.85, 1.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(5.15, 10.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(6.5, 9.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(3.5, 10.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(1.6, 6.6, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.05),
                true,
            ),
        ];
        let over_path = find_path(
            &ramp45,
            Vec3::new(1.6, 6.6, -5.0),
            Vec3::new(1.6, 6.6, 5.0),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &over_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            over_path.status,
            PathStatus::Complete,
            "open ramp lane strictly above Cylinder B must not be false-blocked by 2D pinch segment"
        );
        for seg in over_path.waypoints.windows(2) {
            for o in &over_obs {
                assert!(o.blocked_interval_on_segment(seg[0], seg[1], 0.5).is_none());
            }
        }
        // True on-ramp pinch at `(0.0, 5.0, 0.0)` with `x <= -0.5` and `x >= 0.5` sealed (so the
        // entire unsealed band `x ∈ [-0.5, 0.5]` has `y ∈ [4.5, 5.5] ⊂ [4.3, 5.7]`) stays
        // `Unreachable` for any direct-blocked query entering `poly_obstacle_leg` Dijkstra:
        let ramp_pinch_obs = [
            thin_cyl_a,
            thin_cyl_b,
            ObstacleFootprint::from_pose(
                Vec3::new(-5.75, 5.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(4.75, 12.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(5.75, 5.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(4.75, 12.0, 10.5),
                true,
            ),
        ];
        for (start, goal) in [
            (Vec3::new(-0.2, 4.8, -5.0), Vec3::new(0.2, 5.2, 5.0)),
            (Vec3::new(-0.02, 4.98, -0.5), Vec3::new(0.02, 5.02, 0.5)),
        ] {
            assert!(
                ramp_pinch_obs
                    .iter()
                    .any(|o| o.blocked_interval_on_segment(start, goal, 0.5).is_some()),
                "ramp pinch query {start:?} -> {goal:?} must enter Dijkstra"
            );
            let ramp_pinch = find_path(
                &ramp45,
                start,
                goal,
                &PathQuery {
                    agent_radius: 0.5,
                    obstacles: &ramp_pinch_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                ramp_pinch.status,
                PathStatus::Unreachable,
                "true on-ramp 0.4 mm pinch ({start:?} -> {goal:?}) at y = 5.0 ∈ [4.3, 5.7] must remain Unreachable, got {:?}",
                ramp_pinch.waypoints
            );
        }
        // Z-sloped ramp (`y = z + 5.0`) straddling `[y_lo, y_hi] = [4.3, 5.7]` from `y0 = 4.0 < 4.3`
        // to `y1 = 6.0 > 5.7` in BOTH directions (`dy > 0` and `dy < 0`) genuinely exercises the
        // linear Y-slab clipping branch of `segment_crosses_pinch_3d` and stays `Unreachable`:
        let ramp_z = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, -5.0, -10.0),
                Vec3::new(-10.0, 15.0, 10.0),
                Vec3::new(10.0, 15.0, 10.0),
                Vec3::new(10.0, -5.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        for (start, goal) in [
            (Vec3::new(-0.2, 4.0, -1.0), Vec3::new(0.2, 6.0, 1.0)),
            (Vec3::new(0.2, 6.0, 1.0), Vec3::new(-0.2, 4.0, -1.0)),
        ] {
            assert!(
                ramp_pinch_obs
                    .iter()
                    .any(|o| o.blocked_interval_on_segment(start, goal, 0.5).is_some()),
                "Z-sloped straddling pinch {start:?} -> {goal:?} must enter Dijkstra"
            );
            let z_pinch = find_path(
                &ramp_z,
                start,
                goal,
                &PathQuery {
                    agent_radius: 0.5,
                    obstacles: &ramp_pinch_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                z_pinch.status,
                PathStatus::Unreachable,
                "Z-sloped straddling 0.4 mm pinch ({start:?} -> {goal:?}) must remain Unreachable, got {:?}",
                z_pinch.waypoints
            );
        }
        // Two-leg ramp route on `ramp45` whose overall trajectory straddles `y_lo = 4.3` (crossing
        // `z = 0` strictly under Cylinder A before climbing to `y = 4.4 > 4.3`, while single-edge
        // straddling-miss clipping is verified directly by `"straddle-lo-miss"` below):
        let straddle_pass_obs = [
            thin_cyl_a,
            thin_cyl_b,
            ObstacleFootprint::from_pose(
                Vec3::new(-6.5, 1.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(3.5, 10.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(5.3, 9.0, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(4.7, 10.0, 10.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(-1.1, 3.9, 0.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.05, 1.0, 0.05),
                true,
            ),
        ];
        let straddle_pass = find_path(
            &ramp45,
            Vec3::new(-1.6, 3.4, -5.0),
            Vec3::new(-0.6, 4.4, 5.0),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &straddle_pass_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            straddle_pass.status,
            PathStatus::Complete,
            "ramp route crossing z=0 below y_lo before climbing above y_lo must stay Complete"
        );
        for seg in straddle_pass.waypoints.windows(2) {
            for o in &straddle_pass_obs {
                assert!(o.blocked_interval_on_segment(seg[0], seg[1], 0.5).is_none());
            }
        }
        // Direct unit checks on `segment_crosses_pinch_3d` covering `dy > 0`, `dy < 0`, `dy == 0`,
        // `|dy| <= dy_tol`, `t_lo == 0`, `t_hi == 1`, grazing `y == y_lo` / `y == y_hi`, straddling
        // pass-below / pass-above misses, and bit-exact `(u, v) <-> (v, u)` symmetry:
        let slab_pinch = PinchSeg {
            a: [-2.5002, 0.0],
            b: [2.5002, 0.0],
            y_lo: 4.3,
            y_hi: 5.7,
        };
        let slab_cases = [
            // Straddling both bounds across `(0, 5.0, 0)` -> true
            (
                "straddle-both-hit",
                Vec3::new(-0.2, 4.0, -1.0),
                Vec3::new(0.2, 6.0, 1.0),
                true,
            ),
            // Straddling `y_lo` (`t_hi == 1`), crossing `z = 0` at `y = 3.9 < 4.3` -> false
            (
                "straddle-lo-miss",
                Vec3::new(-1.6, 3.4, -5.0),
                Vec3::new(-0.6, 4.4, 5.0),
                false,
            ),
            // Straddling `y_lo` (`t_hi == 1`), crossing `z = 0` at `y = 4.5 ∈ [4.3, 5.7]` -> true
            (
                "straddle-lo-hit",
                Vec3::new(-1.0, 4.0, -1.0),
                Vec3::new(0.0, 5.0, 1.0),
                true,
            ),
            // Straddling `y_hi` (`t_lo == 0`), crossing `z = 0` at `y = 6.1 > 5.7` -> false
            (
                "straddle-hi-miss",
                Vec3::new(0.6, 5.6, -5.0),
                Vec3::new(1.6, 6.6, 5.0),
                false,
            ),
            // Straddling `y_hi` (`t_lo == 0`), crossing `z = 0` at `y = 5.5 ∈ [4.3, 5.7]` -> true
            (
                "straddle-hi-hit",
                Vec3::new(0.0, 5.0, -1.0),
                Vec3::new(1.0, 6.0, 1.0),
                true,
            ),
            // Grazing right at `y == y_lo` and `y == y_hi` at `z = 0` -> true
            (
                "graze-y-lo",
                Vec3::new(0.0, 3.3, -1.0),
                Vec3::new(0.0, 5.3, 1.0),
                true,
            ),
            (
                "graze-y-hi",
                Vec3::new(0.0, 4.7, -1.0),
                Vec3::new(0.0, 6.7, 1.0),
                true,
            ),
            // Horizontal `dy == 0` inside vs outside slab
            (
                "horiz-inside",
                Vec3::new(0.0, 5.0, -1.0),
                Vec3::new(0.0, 5.0, 1.0),
                true,
            ),
            (
                "horiz-below",
                Vec3::new(0.0, 4.2, -1.0),
                Vec3::new(0.0, 4.2, 1.0),
                false,
            ),
            // Two-ULP linear clip straddling `y_lo = 4.3` (`dy ≈ 9.54e-7 > dy_tol`)
            (
                "two-ulp-linear-clip",
                Vec3::new(0.0, 4.3_f32.next_down(), -1.0),
                Vec3::new(0.0, 4.3_f32.next_up(), 1.0),
                true,
            ),
        ];
        for (label, u, v, expected) in slab_cases {
            let fwd = segment_crosses_pinch_3d(u, v, &slab_pinch);
            let rev = segment_crosses_pinch_3d(v, u, &slab_pinch);
            assert_eq!(
                fwd, expected,
                "segment_crosses_pinch_3d ({label}) fwd mismatch"
            );
            assert_eq!(
                fwd, rev,
                "segment_crosses_pinch_3d ({label}) symmetry mismatch"
            );
        }
        // True `dy <= dy_tol` (`4e-13 <= 1e-12`) straddling `y_lo = 0.0` against a diagonal
        // `PinchSeg` whose XZ AABB strictly encloses both segments so the miss genuinely reaches
        // `if dy <= dy_tol { return segments_intersect_xz_exact(...) }`:
        let diag_zero_slab = PinchSeg {
            a: [-2.0, -2.0],
            b: [2.0, 2.0],
            y_lo: 0.0,
            y_hi: 1.0,
        };
        assert!((2e-13_f32 as f64 - (-2e-13_f32 as f64)) <= 1e-12);
        for (label, u, v, expected) in [
            (
                "tiny-dy-diag-hit",
                Vec3::new(-1.0, -2e-13, 1.0),
                Vec3::new(1.0, 2e-13, -1.0),
                true,
            ),
            (
                "tiny-dy-diag-miss",
                Vec3::new(-1.0, -2e-13, 1.0),
                Vec3::new(-0.5, 2e-13, 1.5),
                false,
            ),
            (
                "tiny-dy-aabb-reject",
                Vec3::new(5.0, -2e-13, -1.0),
                Vec3::new(5.0, 2e-13, 1.0),
                false,
            ),
        ] {
            let fwd = segment_crosses_pinch_3d(u, v, &diag_zero_slab);
            let rev = segment_crosses_pinch_3d(v, u, &diag_zero_slab);
            assert_eq!(
                fwd, expected,
                "segment_crosses_pinch_3d ({label}) fwd mismatch"
            );
            assert_eq!(
                fwd, rev,
                "segment_crosses_pinch_3d ({label}) symmetry mismatch"
            );
        }

        // 5e. Scaled `gap_lo` lower tolerance near `MAX_NAV_COORD`: two large diagonal cylinders
        //     whose exact real-arithmetic gap is strictly positive (`+6.07e-14 m`) while `f64`
        //     `dist - (ra + rb)` rounds down to `-2.91e-11 < -1e-12` must still be collected as
        //     pinched and remain `Unreachable` (Pass 3 P1 #3).
        {
            let ca = ObstacleFootprint::from_pose(
                Vec3::new(-90_000.0, 0.0, -90_000.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(102_635.52, 1.5, 102_635.52),
                true,
            );
            let cb = ObstacleFootprint::from_pose(
                Vec3::new(0.015_719_f32, 0.0, 90_000.0),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(98_610.6, 1.5, 98_610.6),
                true,
            );
            let r_ag = 2.366_091_6e-6_f32;
            let dx = cb.center.x as f64 - ca.center.x as f64;
            let dz = cb.center.z as f64 - ca.center.z as f64;
            let dist_f64 = (dx * dx + dz * dz).sqrt();
            let ra = ca.half_extents.x as f64 + r_ag as f64;
            let rb = cb.half_extents.x as f64 + r_ag as f64;
            let gap_f64 = dist_f64 - (ra + rb);
            assert!(
                gap_f64 < -1e-12,
                "witness must have f64 gap < -1e-12, got {gap_f64:e}"
            );
            let mx = (ca.center.x as f64 + (dx / dist_f64) * ra) as f32;
            let mz = (ca.center.z as f64 + (dz / dist_f64) * ra) as f32;
            let huge_pinch_mesh = NavMesh::from_polys(
                vec![
                    Vec3::new(mx - 20.0, 0.0, mz - 20.0),
                    Vec3::new(mx - 20.0, 0.0, mz + 20.0),
                    Vec3::new(mx + 20.0, 0.0, mz + 20.0),
                    Vec3::new(mx + 20.0, 0.0, mz - 20.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let pair_obs = [ca, cb];
            let pinches =
                collect_pinched_cylinder_segments(&huge_pinch_mesh, 0, &pair_obs, &[0, 1], r_ag);
            assert_eq!(
                pinches.len(),
                1,
                "scaled gap_lo must capture gap_f64={gap_f64:e} < -1e-12"
            );
            let start = Vec3::new(mx - 10.0, 0.0, mz + 5.0);
            let goal = Vec3::new(mx + 10.0, 0.0, mz - 5.0);
            assert!(pair_obs.iter().all(
                |o| o.push_out_xz(start, r_ag).is_none() && o.push_out_xz(goal, r_ag).is_none()
            ));
            assert!(
                pair_obs
                    .iter()
                    .any(|o| o.blocked_interval_on_segment(start, goal, r_ag).is_some())
            );
            let res = find_path(
                &huge_pinch_mesh,
                start,
                goal,
                &PathQuery {
                    agent_radius: r_ag,
                    obstacles: &pair_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                res.status,
                PathStatus::Unreachable,
                "large-coord diagonal pinch (gap_f64={gap_f64:e}) must remain Unreachable, got {:?}",
                res.waypoints
            );
        }

        // 5f. Dense scene (`N = 100` cylinders) with 98 filler cylinders placed strictly BEFORE
        //     the `0.488 mm` pinched pair in BOTH input order (indices `0..98`) AND X-sorted sweep
        //     order (`x < -10.0`): sweep-and-prune must not truncate or miss the pinch past index 64.
        let dense_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-140.0, 0.0, -4.0),
                Vec3::new(-140.0, 0.0, 4.0),
                Vec3::new(10.0, 0.0, 4.0),
                Vec3::new(10.0, 0.0, -4.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut dense_obs: Vec<ObstacleFootprint> = (0..98)
            .map(|i| {
                ObstacleFootprint::from_pose(
                    Vec3::new(-135.0 + i as f32 * 1.25, 0.0, 3.2),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.2, 1.5, 0.2),
                    true,
                )
            })
            .collect();
        dense_obs.push(pinch_obs[0]);
        dense_obs.push(pinch_obs[1]);
        let dense_res = find_path(
            &dense_mesh,
            Vec3::new(-0.1, 0.0, 0.0),
            Vec3::new(9.0, 0.0, -z_off),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &dense_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            dense_res.status,
            PathStatus::Unreachable,
            "pinched pair at indices 98..100 must remain Unreachable in dense 100-cylinder scene, got {:?}",
            dense_res.waypoints
        );

        // 6. Sloped non-planar warped quad + `MAX_NAV_COORD = 100_000 m` shoulder query.
        let warped = NavMesh::from_polys(
            vec![
                Vec3::new(-12.0, 0.0, -12.0),
                Vec3::new(-12.0, 0.0, 12.0),
                Vec3::new(12.0, 4.0, 12.0),
                Vec3::new(12.0, 4.05, -12.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        assert!(!poly_is_planar(warped.vertices(), &warped.polys()[0]));
        let slope_obs = [ObstacleFootprint::from_pose(
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 5.0, 2.0),
            true,
        )];
        let s_start = Vec3::new(-0.15, warped.poly_surface_y(0, -0.15, 2.38), 2.38);
        let s_goal = Vec3::new(9.0, warped.poly_surface_y(0, 9.0, 0.0), 0.0);
        let s_path = find_path(
            &warped,
            s_start,
            s_goal,
            &PathQuery {
                agent_radius: r_agent,
                obstacles: &slope_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s_path.status, PathStatus::Complete);
        assert!(s_path.waypoints.len() >= 2);
        assert!(
            s_path.waypoints[1].x > s_start.x,
            "sloped warped shoulder must move strictly forward: {:?}",
            s_path.waypoints
        );
        for seg in s_path.waypoints.windows(2) {
            assert!(
                slope_obs[0]
                    .blocked_interval_on_segment(seg[0], seg[1], r_agent)
                    .is_none()
            );
        }
        // `MAX_NAV_COORD` boundary (`cx = 99_980, cz = -99_980`, polygon right up to `±100_000`).
        let max_c = 99_980.0_f32;
        let max_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(max_c - 15.0, 0.0, -max_c - 15.0),
                Vec3::new(max_c - 15.0, 0.0, -max_c + 15.0),
                Vec3::new(max_c + 15.0, 0.0, -max_c + 15.0),
                Vec3::new(max_c + 15.0, 0.0, -max_c - 15.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let max_obs = [ObstacleFootprint::from_pose(
            Vec3::new(max_c, 0.0, -max_c),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        )];
        let mut max_z = -max_c + 2.35;
        while max_obs[0]
            .push_out_xz(Vec3::new(max_c, 0.0, max_z), r_agent)
            .is_some()
        {
            max_z = max_z.next_up();
        }
        let max_path = find_path(
            &max_mesh,
            Vec3::new(max_c, 0.0, max_z),
            Vec3::new(max_c + 10.0, 0.0, -max_c),
            &PathQuery {
                agent_radius: r_agent,
                obstacles: &max_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(max_path.status, PathStatus::Complete);
        assert!(max_path.waypoints.len() >= 2);
        assert!(max_path.waypoints[1].x > max_c);
        for seg in max_path.waypoints.windows(2) {
            assert!(
                max_obs[0]
                    .blocked_interval_on_segment(seg[0], seg[1], r_agent)
                    .is_none()
            );
        }

        // 7a. Non-vacuous deferred far-wrap symmetry & non-starvation (Pass 1 P1 #2 + Pass 3 P1 #1):
        //     16 direct cylinders of radius 49.65 m (`r0 = 50.0 m`) centered at `(-4.5 + 0.6*i, ±49.9)`
        //     produce strictly `>= MAX_DETOUR_CANDIDATES (48)` distinct unblocked far-side `long`
        //     corners (asserted directly below). A non-direct chicane box (`|z| ∈ [0.05, 7.95]`)
        //     blocks all 16 short-side tangent corners and narrow-gap south chords, a thin far-side
        //     divider seals `x = 0` on the far side (`|z| >= 29.65`) without touching the far-side
        //     `long` corners, and 4 corner caps seal `poly_verts` at `(±200, ±200)`. Reverting
        //     `deferred_long` fills all 48 Pass 1 slots with `long` corners and starves the Pass 3/4b
        //     chicane box to `Unreachable`.
        let big_arena = NavMesh::from_polys(
            vec![
                Vec3::new(-200.0, 0.0, -200.0),
                Vec3::new(-200.0, 0.0, 200.0),
                Vec3::new(200.0, 0.0, 200.0),
                Vec3::new(200.0, 0.0, -200.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut sym_lens = [0.0_f64; 2];
        for (si, &sign) in [1.0_f32, -1.0_f32].iter().enumerate() {
            let mut obs_16 = Vec::new();
            for i in 0..16 {
                obs_16.push(ObstacleFootprint::from_pose(
                    Vec3::new(-4.5 + i as f32 * 0.6, 0.0, sign * 49.9),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(49.65, 1.5, 49.65),
                    true,
                ));
            }
            // Non-direct chicane box (`|0 - (-4.0)| = 4.0 > 3.6 + 0.35 = 3.95`): Pass 3 (`+0.15 m`)
            // corners sit at `(±5.50, -sign * 8.10)` and Pass 4b (`+0.02 m`) at `(±5.37, -sign * 7.97)`.
            obs_16.push(ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, -sign * 4.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(5.0, 1.5, 3.6),
                true,
            ));
            // Far-side vertical divider sealing `x = 0` on the `+sign` half-plane (`|z| >= 29.65`).
            obs_16.push(ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.0, sign * 120.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(2.0, 1.5, 90.0),
                true,
            ));
            // Seal all four `poly_verts` so only non-direct chicane corners can route the leg.
            for (vx, vz) in [
                (-200.0_f32, -200.0_f32),
                (-200.0, 200.0),
                (200.0, 200.0),
                (200.0, -200.0),
            ] {
                obs_16.push(ObstacleFootprint::from_pose(
                    Vec3::new(vx, 0.0, vz),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(1.0, 1.5, 1.0),
                    true,
                ));
            }
            // Explicit non-vacuity guard: confirm distinct unblocked far-side `long` corners alone
            // exceed `MAX_DETOUR_CANDIDATES = 48` so reverting `deferred_long` starves Pass 3 & 4b.
            let mut long_unblocked: Vec<(f32, f32)> = Vec::new();
            for o in &obs_16[..16] {
                let tc = cylinder_tangent_detour_corners_xz(
                    o,
                    Vec3::new(-10.0, 0.0, 0.0),
                    Vec3::new(10.0, 0.0, 0.0),
                    r_agent,
                    0.15,
                );
                assert!(tc.eligible);
                for &(rx, rz) in tc.long_slice() {
                    let p = Vec3::new(rx, 0.0, rz);
                    if !obs_16.iter().any(|ob| ob.push_out_xz(p, r_agent).is_some())
                        && !long_unblocked.iter().any(|&(qx, qz)| qx == rx && qz == rz)
                    {
                        long_unblocked.push((rx, rz));
                    }
                }
            }
            assert!(
                long_unblocked.len() >= MAX_DETOUR_CANDIDATES,
                "sign={sign}: vacuity guard failed — only {} unblocked long corners (< {MAX_DETOUR_CANDIDATES})",
                long_unblocked.len()
            );
            let res = find_path(
                &big_arena,
                Vec3::new(-10.0, 0.0, 0.0),
                Vec3::new(10.0, 0.0, 0.0),
                &PathQuery {
                    agent_radius: r_agent,
                    obstacles: &obs_16,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(res.status, PathStatus::Complete, "sign={sign}");
            let mut path_len = 0.0_f64;
            for seg in res.waypoints.windows(2) {
                let dx = seg[1].x as f64 - seg[0].x as f64;
                let dz = seg[1].z as f64 - seg[0].z as f64;
                path_len += (dx * dx + dz * dz).sqrt();
                for o in &obs_16 {
                    assert!(
                        o.blocked_interval_on_segment(seg[0], seg[1], r_agent)
                            .is_none()
                    );
                }
            }
            assert_eq!(
                res.waypoints
                    .iter()
                    .filter(|w| (w.z - (-sign * 7.97)).abs() < 0.05)
                    .count(),
                2,
                "sign={sign}: must route via both Pass 4b (+0.02 m) non-direct chicane corners at z ≈ -sign * 7.97: {:?}",
                res.waypoints
            );
            assert!(
                res.waypoints.iter().all(|w| w.z.abs() < 10.0),
                "sign={sign}: far-wraps starved Pass 3/4b chicane corners: {:?}",
                res.waypoints
            );
            sym_lens[si] = path_len;
        }
        assert!(
            (sym_lens[0] - sym_lens[1]).abs() < 1e-4,
            "±49.9 clusters must be symmetric: {sym_lens:?}"
        );

        // 7b. Non-vacuous `MAX_DETOUR_CANDIDATES = 48` direct-blocker `ordered_slots` interleaving:
        //     48 offset direct-blocking cylinders (`48 * 1 = 48` short corners alone fill the
        //     entire Pass 1 budget!) placed before a centered direct-blocking box (`x = -2.0,
        //     z = 0.0`, `dist_sq = 0.0 < 0.25`, Pass 1 corner `|z| = 4.50` vs Pass 4 `4.37`) with
        //     north/south walls sealing `poly_verts` (`z = ±6.0`). Because Pass 1 saturates all
        //     48 slots, Pass 4 gets 0 slots and ONLY interleaved `ordered_slots` lets the centered
        //     box claim its Pass 1 `+0.15 m` (`|z| = 4.50`) corners.
        let sealed_hall = NavMesh::from_polys(
            vec![
                Vec3::new(-12.0, 0.0, -6.0),
                Vec3::new(-12.0, 0.0, 6.0),
                Vec3::new(75.0, 0.0, 6.0),
                Vec3::new(75.0, 0.0, -6.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut mixed_obs = Vec::new();
        for i in 0..48 {
            mixed_obs.push(ObstacleFootprint::from_pose(
                Vec3::new(8.0 + i as f32 * 1.25, 0.0, -0.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.4, 1.5, 0.4),
                true,
            ));
        }
        // Closer direct-blocking box at `x = -2.0, z = 0.0` (`dist_sq = 0.0 < 0.25`, appended
        // AFTER all 48 cylinders so only true `ordered_slots` interleaving puts it in Pass 1).
        mixed_obs.push(ObstacleFootprint::from_pose(
            Vec3::new(-2.0, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(1.0, 1.5, 4.0),
            true,
        ));
        // Seal `poly_verts` at `z = ±6.0` (inflated inner edge `|z| = 5.45 > 4.50`, so `z = ±6`
        // vertices are blocked while Pass 1 box corners at `|z| = 4.50` stay clear).
        for side_z in [-6.0_f32, 6.0_f32] {
            mixed_obs.push(ObstacleFootprint::from_pose(
                Vec3::new(31.5, 0.0, side_z),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(45.0, 1.5, 0.2),
                true,
            ));
        }
        let mixed_path = find_path(
            &sealed_hall,
            Vec3::new(-8.0, 0.0, 0.0),
            Vec3::new(73.0, 0.0, 0.0),
            &PathQuery {
                agent_radius: r_agent,
                obstacles: &mixed_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(mixed_path.status, PathStatus::Complete);
        assert!(
            mixed_path
                .waypoints
                .iter()
                .any(|w| (w.z.abs() - 4.50).abs() < 0.02),
            "closer box must take its Pass 1 (+0.15 m -> |z| == 4.50) corner ahead of 48 distant cylinders: {:?}",
            mixed_path.waypoints
        );
        for seg in mixed_path.waypoints.windows(2) {
            for o in &mixed_obs {
                assert!(
                    o.blocked_interval_on_segment(seg[0], seg[1], r_agent)
                        .is_none()
                );
            }
        }
    }
}
