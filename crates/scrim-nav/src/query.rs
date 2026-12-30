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
    fn is_finite_footprint(&self) -> bool {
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

    #[cold]
    #[inline(never)]
    fn push_out_box_exact(&self, x: f32, z: f32, r: f64) -> Option<(Vec3, f32)> {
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
        let r_s = scale_by_pow2(r, -shift_a);

        let ox = two_sum(x as f64, -(self.center.x as f64));
        let oz = two_sum(z as f64, -(self.center.z as f64));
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

        if !dx_out.is_zero() || !dz_out.is_zero() {
            let r_exp = Exp::from_scalar(r_s);
            let (neg_margin, shift_r) = exp_open_disk_margin(&dx_out, &dz_out, &r_exp)?;
            let (dnx, dnz, shift_d) = Exp::normalize_pair(&dx_out, &dz_out)?;
            let fx = dnx.approx();
            let fz = dnz.approx();
            let dist_n = (fx * fx + fz * fz).sqrt();
            let ln_x = fx / dist_n;
            let ln_z = fz / dist_n;
            let wn = Vec3::new(
                (ux * ln_x + wx * ln_z) as f32,
                0.0,
                (uz * ln_x + wz * ln_z) as f32,
            );
            let wn = try_normalize_xz(wn).unwrap_or(self.axis_x);
            let dist_s = scale_by_pow2(dist_n, shift_d);
            let denom = r_s + dist_s;
            let depth_s = if denom > 0.0 {
                dmath::max_f64(0.0, scale_by_pow2(-neg_margin, 2 * shift_r) / denom)
            } else {
                0.0
            };
            Some((wn, scale_by_pow2(depth_s, shift_a) as f32))
        } else {
            // Point center lies inside or on the core box `[-hx, hx] × [-hz, hz]`.
            let pen_x = if lx.sign() >= 0 {
                lx_over.negated()
            } else {
                lx_under.negated()
            };
            let pen_z = if lz.sign() >= 0 {
                lz_over.negated()
            } else {
                lz_under.negated()
            };
            if r == 0.0 && (pen_x.sign() <= 0 || pen_z.sign() <= 0) {
                return None;
            }
            let mut pen_diff = pen_x;
            pen_diff.sub_exp(&pen_z);
            if pen_diff.sign() <= 0 {
                let sign = if lx.sign() >= 0 { 1.0 } else { -1.0 };
                let depth = scale_by_pow2(pen_x.approx() + r_s, shift_a);
                Some((self.axis_x * sign, depth as f32))
            } else {
                let sign = if lz.sign() >= 0 { 1.0 } else { -1.0 };
                let depth = scale_by_pow2(pen_z.approx() + r_s, shift_a);
                Some((self.axis_z * sign, depth as f32))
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
        let ax = a.x as f64;
        let az = a.z as f64;
        let bx = b.x as f64;
        let bz = b.z as f64;
        let ay = a.y as f64;
        let by = b.y as f64;
        let dy = by - ay;
        let (yt0, sa_x, sa_z, yt1, sb_x, sb_z, y_clipped) = if dy == 0.0 {
            if ay < y_lo || ay > y_hi {
                return None;
            }
            (0.0_f64, ax, az, 1.0_f64, bx, bz, false)
        } else {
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
            (t0, x0, z0, t1, x1, z1, clipped)
        };

        let r = dmath::max_f64(radius as f64, 0.0);
        if ax == bx && az == bz {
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
fn clip_y_plane(a: [f64; 2], b: [f64; 2], d_p: f64, d_q: f64, dy_abs: f64) -> (f64, f64, f64) {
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
}
