//! Per-substep coefficient preparation for angular contact sweeps.
//! Positions and world-space inverse inertias are fixed between velocity
//! sweeps. Every contact reads the latest velocities and accumulated impulses.
use super::*;

pub(super) struct ContactPlan {
    n: [f64; 3],
    ra: [f64; 3],
    rb: [f64; 3],
    k_n: f64,
    tangents: Option<Tangents>,
}

#[derive(Clone, Copy)]
struct Tangents {
    t1: [f64; 3],
    t2: [f64; 3],
    a00: f64,
    a11: f64,
    a01: f64,
    det: f64,
}

impl ContactPlan {
    #[inline]
    fn prepare(c: &SolverContact, bodies: &[BodyState]) -> Self {
        let inv_ma = f64::from(bodies[c.idx_a].inv_mass);
        let inv_mb = c.idx_b.map_or(0.0, |ib| f64::from(bodies[ib].inv_mass));
        let inv_ia = bodies[c.idx_a].inv_inertia_world;
        let inv_ib = c.idx_b.map_or(ZERO_MAT3, |ib| bodies[ib].inv_inertia_world);

        let n = v3_to_f64(c.normal);
        let p = v3_to_f64(c.point);
        let ra = sub3(p, v3_to_f64(bodies[c.idx_a].pos));
        let rb = c
            .idx_b
            .map_or([0.0; 3], |ib| sub3(p, v3_to_f64(bodies[ib].pos)));

        let rn_a = cross3(ra, n);
        let rn_b = cross3(rb, n);
        let k_n = inv_ma
            + inv_mb
            + dot3(rn_a, mat3_mul_vec3(inv_ia, rn_a))
            + dot3(rn_b, mat3_mul_vec3(inv_ib, rn_b));

        Self {
            n,
            ra,
            rb,
            k_n,
            tangents: None,
        }
    }

    #[inline]
    fn visit(
        &mut self,
        c: &mut SolverContact,
        bodies: &mut [BodyState],
        vel_f64: &mut [[f64; 3]],
    ) -> bool {
        let ContactPlan { n, ra, rb, k_n, .. } = *self;
        if k_n <= 0.0 {
            return false;
        }
        let inv_ma = f64::from(bodies[c.idx_a].inv_mass);
        let inv_mb = c.idx_b.map_or(0.0, |ib| f64::from(bodies[ib].inv_mass));
        let inv_ia = bodies[c.idx_a].inv_inertia_world;
        let inv_ib = c.idx_b.map_or(ZERO_MAT3, |ib| bodies[ib].inv_inertia_world);

        let va = point_velocity_f64(vel_f64[c.idx_a], bodies[c.idx_a].omega, ra);
        let vb = c.idx_b.map_or([0.0; 3], |ib| {
            point_velocity_f64(vel_f64[ib], bodies[ib].omega, rb)
        });
        let vn = dot3(sub3(va, vb), n);
        let dj = (f64::from(c.bounce_bias) - vn) / k_n;
        let new_j = dmath::max_f64(c.acc_normal_f64 + dj, 0.0);
        let delta_j = new_j - c.acc_normal_f64;
        let mut touched = delta_j != 0.0
            || new_j.to_bits() != c.acc_normal_f64.to_bits()
            || angular::canon_f32(new_j as f32).to_bits() != c.acc_normal_impulse.to_bits();
        c.acc_normal_f64 = new_j;
        c.acc_normal_impulse = angular::canon_f32(new_j as f32);

        if delta_j != 0.0 {
            let imp_n = scale3(n, delta_j);
            vel_f64[c.idx_a] = add3(vel_f64[c.idx_a], scale3(imp_n, inv_ma));
            bodies[c.idx_a].omega = add3(
                bodies[c.idx_a].omega,
                mat3_mul_vec3(inv_ia, cross3(ra, imp_n)),
            );
            if let Some(ib) = c.idx_b {
                vel_f64[ib] = sub3(vel_f64[ib], scale3(imp_n, inv_mb));
                bodies[ib].omega = sub3(bodies[ib].omega, mat3_mul_vec3(inv_ib, cross3(rb, imp_n)));
            }
        }

        if c.friction > 0.0
            && (c.acc_normal_f64 > 0.0 || dot3(c.acc_tangent_f64, c.acc_tangent_f64) > 0.0)
        {
            // Conservative: a friction visit may write even an imperceptible
            // tangent correction. Never stop based on a tolerance.
            touched = true;
            let Tangents {
                t1,
                t2,
                a00,
                a11,
                a01,
                det,
            } = *self.tangents.get_or_insert_with(|| {
                // These depend only on the fixed lever arms, surface normal,
                // inverse masses and inertia tensors, even on a late first use.
                let (t1, t2) = tangent_basis_f64(n);
                let rt1_a = cross3(ra, t1);
                let rt2_a = cross3(ra, t2);
                let rt1_b = cross3(rb, t1);
                let rt2_b = cross3(rb, t2);
                let inv_m_sum = inv_ma + inv_mb;
                let a00 = inv_m_sum
                    + dot3(rt1_a, mat3_mul_vec3(inv_ia, rt1_a))
                    + dot3(rt1_b, mat3_mul_vec3(inv_ib, rt1_b));
                let a11 = inv_m_sum
                    + dot3(rt2_a, mat3_mul_vec3(inv_ia, rt2_a))
                    + dot3(rt2_b, mat3_mul_vec3(inv_ib, rt2_b));
                let a01 = dot3(rt1_a, mat3_mul_vec3(inv_ia, rt2_a))
                    + dot3(rt1_b, mat3_mul_vec3(inv_ib, rt2_b));
                let det = a00 * a11 - a01 * a01;

                Tangents {
                    t1,
                    t2,
                    a00,
                    a11,
                    a01,
                    det,
                }
            });
            let va2 = point_velocity_f64(vel_f64[c.idx_a], bodies[c.idx_a].omega, ra);
            let vb2 = c.idx_b.map_or([0.0; 3], |ib| {
                point_velocity_f64(vel_f64[ib], bodies[ib].omega, rb)
            });
            let rv2 = sub3(va2, vb2);
            let vt1 = dot3(rv2, t1);
            let vt2 = dot3(rv2, t2);

            let (dj1, dj2) = if det > 1.0e-24 {
                (
                    -(a11 * vt1 - a01 * vt2) / det,
                    -(-a01 * vt1 + a00 * vt2) / det,
                )
            } else {
                (0.0, 0.0)
            };
            let cand_t = add3(c.acc_tangent_f64, add3(scale3(t1, dj1), scale3(t2, dj2)));
            let max_t = f64::from(c.friction) * c.acc_normal_f64;
            let clamped_t = clamp_len3(cand_t, max_t);
            let delta_t = sub3(clamped_t, c.acc_tangent_f64);
            c.acc_tangent_f64 = clamped_t;

            if dot3(delta_t, delta_t) > 0.0 {
                vel_f64[c.idx_a] = add3(vel_f64[c.idx_a], scale3(delta_t, inv_ma));
                bodies[c.idx_a].omega = add3(
                    bodies[c.idx_a].omega,
                    mat3_mul_vec3(inv_ia, cross3(ra, delta_t)),
                );
                if let Some(ib) = c.idx_b {
                    vel_f64[ib] = sub3(vel_f64[ib], scale3(delta_t, inv_mb));
                    bodies[ib].omega =
                        sub3(bodies[ib].omega, mat3_mul_vec3(inv_ib, cross3(rb, delta_t)));
                }
            }
        }
        touched
    }
}

pub(super) fn sweep_contacts(
    bodies: &mut [BodyState],
    contacts: &mut [SolverContact],
    vel_f64: &mut [[f64; 3]],
    iterations: u32,
    rows: &mut Vec<ContactPlan>,
) {
    rows.clear();
    // Mixed sensor and solid lists can be large. Skip the same no-op
    // rows in every sweep and keep only one packet per solid contact.
    let count = contacts.iter().filter(|c| !c.sensor).count();
    if count == 0 {
        return;
    }

    // For one or two visits, keep the coefficient packet on the stack.
    if iterations <= 2 {
        for _ in 0..iterations {
            for c in contacts.iter_mut().filter(|c| !c.sensor) {
                ContactPlan::prepare(c, bodies).visit(c, bodies, vel_f64);
            }
        }
        return;
    }

    // Reuse capacity only. Geometry can change at the next substep.
    rows.reserve(count);
    let mut touched = false;
    for c in contacts.iter_mut().filter(|c| !c.sensor) {
        let mut row = ContactPlan::prepare(c, bodies);
        touched |= row.visit(c, bodies, vel_f64);
        rows.push(row);
    }
    // A negative flag from every row of this complete first sweep means
    // the shared velocities and all impulse bits are unchanged. A later
    // sweep would see identical inputs. See proofs/ContactPlan.lean.
    if !touched {
        return;
    }
    for _ in 1..iterations {
        for (c, row) in contacts
            .iter_mut()
            .filter(|c| !c.sensor)
            .zip(rows.iter_mut())
        {
            row.visit(c, bodies, vel_f64);
        }
    }
}

#[cfg(test)]
mod tests;
