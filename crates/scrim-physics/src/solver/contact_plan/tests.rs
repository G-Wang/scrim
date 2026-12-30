//! Bit-level regression against the pre-staging velocity loop.
use super::*;
type Input = (Vec<BodyState>, Vec<SolverContact>, Vec<[f64; 3]>);

fn fixture(n: usize, mode: usize) -> Input {
    let mut bodies = Vec::new();
    let mut contacts = Vec::new();
    let mut velocity = Vec::new();
    let id = [0.0, 0.0, 0.0, 1.0];
    for i in 0..n {
        let r = (i % 7) as f64;
        let fixed = mode == 3 || (mode == 0 && i % 13 == 12);
        let mass = if fixed { 0.0 } else { (r + 1.0) as f32 * 0.5 };
        let matrix = if fixed {
            ZERO_MAT3
        } else {
            [
                [r + 1.0, 0.1, -0.04],
                [0.1, 0.8 + 0.3 * r, 0.17],
                [-0.04, 0.17, 2.2],
            ]
        };
        bodies.push(BodyState {
            entity: Entity::new(i as u32, 0),
            has_rigid_body: true,
            has_angular: true,
            is_character_proxy: false,
            kind: if fixed {
                BodyKind::Kinematic
            } else {
                BodyKind::Dynamic
            },
            pos: Vec3::new((r * 0.125) as f32, (r * 0.25) as f32, 0.0),
            rot: Quat::IDENTITY,
            rot_f64: id,
            vel: Vec3::ZERO,
            force: Vec3::ZERO,
            impulse: Vec3::ZERO,
            inv_mass: mass,
            restitution: 0.0,
            friction: 0.1,
            linear_damping: 0.0,
            gravity_scale: 1.0,
            grounded: false,
            collider: None,
            inertia_frame_f64: id,
            inertia_principal: [1.0; 3],
            inv_inertia_principal: [1.0; 3],
            inv_inertia_world: matrix,
            omega: [0.13 * r, -0.37, 0.08],
            raw_angular_velocity: Vec3::ZERO,
            torque: [0.0; 3],
            raw_torque: Vec3::ZERO,
            angular_impulse: [0.0; 3],
            raw_angular_impulse: Vec3::ZERO,
            angular_damping: 0.0,
            max_angular_speed: 100.0,
        });
        velocity.push([
            0.7 + 0.13 * r,
            if mode == 4 { 4.0 } else { -3.0 + 0.29 * r },
            0.1 - 0.7 * r,
        ]);
        let floor = mode == 4 || i == 0 || (mode == 0 && i % 5 == 4);
        let normal = if floor {
            Vec3::Y
        } else {
            match i % 3 {
                0 => Vec3::X,
                1 => Vec3::new(0.6, 0.8, 0.0),
                _ => Vec3::new(0.0, -0.8, 0.6),
            }
        };
        contacts.push(SolverContact {
            idx_a: i,
            idx_b: if floor { None } else { Some(i - 1) },
            normal,
            point: Vec3::new(-0.11, 0.12, 0.2 + 0.11 * r as f32),
            depth: 0.03,
            incoming_rel_vel: Vec3::ZERO,
            incoming_vn: 0.0,
            bounce_bias: (r * 0.014) as f32,
            friction: if mode == 2 || (mode == 0 && i % 7 == 6) {
                0.0
            } else {
                0.38
            },
            acc_normal_impulse: 0.0,
            acc_tangent_impulse: Vec3::ZERO,
            acc_normal_f64: 0.0,
            acc_tangent_f64: if mode == 0 && i % 11 == 3 {
                [0.01, 0.0, 0.0]
            } else {
                [0.0; 3]
            },
            sensor: mode == 5 || (mode == 0 && i % 9 == 8),
        });
    }
    (bodies, contacts, velocity)
}

fn bits((b, c, v): &Input) -> Vec<u64> {
    let mut out = Vec::new();
    for i in 0..v.len() {
        out.extend(v[i].map(f64::to_bits));
        out.extend(b[i].omega.map(f64::to_bits));
    }
    for row in c {
        out.push(row.acc_normal_f64.to_bits());
        out.push(u64::from(row.acc_normal_impulse.to_bits()));
        out.extend(row.acc_tangent_f64.map(f64::to_bits));
    }
    out
}

#[test]
fn contact_plan_preserves_the_serial_sweeps() {
    let mut rows = Vec::new();
    let mut exercised = false;
    let mut cases = 0;
    for n in [37, 0, 1, 2, 11, 33] {
        for mode in 0..6 {
            let input = fixture(n, mode);
            for count in [1, 2, 3, 6, 10, 32] {
                let mut left = input.clone();
                let mut right = input.clone();
                serial(&mut left.0, &mut left.1, &mut left.2, count);
                sweep_contacts(&mut right.0, &mut right.1, &mut right.2, count, &mut rows);
                assert_eq!(
                    bits(&left),
                    bits(&right),
                    "n={n} mode={mode} sweeps={count}"
                );
                let staged = if count > 2 {
                    input.1.iter().filter(|c| !c.sensor).count()
                } else {
                    0
                };
                assert_eq!(rows.len(), staged);
                if mode == 5 {
                    assert_eq!(bits(&left), bits(&input));
                }
                if mode == 1 && count > 1 {
                    exercised |= left.0.iter().zip(&input.0).any(|(a, b)| a.omega != b.omega)
                        && left
                            .1
                            .iter()
                            .any(|c| c.acc_normal_f64 > 0.0 && c.acc_tangent_f64 != [0.0; 3]);
                }
                cases += 1;
            }
        }
    }
    assert!(exercised);
    assert_eq!(cases, 216);
}

#[test]
fn a_shared_contact_reads_updated_velocity_and_changed_geometry() {
    let mut rows = Vec::new();
    let mut f = fixture(4, 1);
    let mut expected = f.clone();
    let mut stale = f.clone();
    serial(&mut expected.0, &mut expected.1, &mut expected.2, 6);
    sweep_contacts(&mut f.0, &mut f.1, &mut f.2, 6, &mut rows);
    assert_eq!(bits(&f), bits(&expected));
    stale.1.reverse();
    serial(&mut stale.0, &mut stale.1, &mut stale.2, 6);
    stale.1.reverse();
    assert_ne!(
        bits(&f),
        bits(&stale),
        "must exercise order-sensitive contacts"
    );
    for data in [&mut f, &mut expected] {
        data.1[0].normal = Vec3::X;
        data.0[0].pos += Vec3::Z;
        data.2[0][0] = -4.0;
    }
    serial(&mut expected.0, &mut expected.1, &mut expected.2, 7);
    sweep_contacts(&mut f.0, &mut f.1, &mut f.2, 7, &mut rows);
    assert_eq!(bits(&f), bits(&expected));
}

// Frozen from the in-loop equations, recomputing all coefficients on every visit.
fn serial(
    bodies: &mut [BodyState],
    contacts: &mut [SolverContact],
    vel_f64: &mut [[f64; 3]],
    iterations: u32,
) {
    for _ in 0..iterations {
        for c in contacts.iter_mut() {
            if c.sensor {
                continue;
            }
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
            if k_n <= 0.0 {
                continue;
            }

            let va = point_velocity_f64(vel_f64[c.idx_a], bodies[c.idx_a].omega, ra);
            let vb = c.idx_b.map_or([0.0; 3], |ib| {
                point_velocity_f64(vel_f64[ib], bodies[ib].omega, rb)
            });
            let vn = dot3(sub3(va, vb), n);
            let dj = (f64::from(c.bounce_bias) - vn) / k_n;
            let new_j = dmath::max_f64(c.acc_normal_f64 + dj, 0.0);
            let delta_j = new_j - c.acc_normal_f64;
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
                    bodies[ib].omega =
                        sub3(bodies[ib].omega, mat3_mul_vec3(inv_ib, cross3(rb, imp_n)));
                }
            }

            if c.friction > 0.0
                && (c.acc_normal_f64 > 0.0 || dot3(c.acc_tangent_f64, c.acc_tangent_f64) > 0.0)
            {
                let (t1, t2) = tangent_basis_f64(n);
                let va2 = point_velocity_f64(vel_f64[c.idx_a], bodies[c.idx_a].omega, ra);
                let vb2 = c.idx_b.map_or([0.0; 3], |ib| {
                    point_velocity_f64(vel_f64[ib], bodies[ib].omega, rb)
                });
                let rv2 = sub3(va2, vb2);
                let vt1 = dot3(rv2, t1);
                let vt2 = dot3(rv2, t2);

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
        }
    }
}

#[test]
#[ignore = "manual release benchmark of the angular solver only"]
fn angular_sweeps_bench() {
    use std::hint::black_box;
    use std::time::Instant;
    // Fresh storage per solve includes the first substep's allocation
    // and release. A later substep of that tick can reuse capacity.
    println!("plan_bytes={}", size_of::<ContactPlan>());
    for (mode, n, k) in [
        (0, 1, 6),
        (0, 8, 6),
        (0, 256, 1),
        (0, 256, 2),
        (0, 256, 6),
        (0, 256, 10),
        (1, 256, 6),
        (1, 256, 32),
        (2, 256, 6),
        (3, 256, 6),
        (4, 256, 6),
        (5, 256, 6),
        (0, 4096, 10),
    ] {
        let seed = fixture(n, mode);
        let repeat = (32000 / (n * k as usize)).max(1);
        let mut state = seed.clone();
        let mut timed = |planned: bool| {
            let mut duration = std::time::Duration::ZERO;
            for _ in 0..repeat {
                state.0.clone_from(&seed.0);
                state.1.clone_from(&seed.1);
                state.2.clone_from(&seed.2);
                let start = Instant::now();
                let input = black_box(&mut state);
                if planned {
                    sweep_contacts(&mut input.0, &mut input.1, &mut input.2, k, &mut Vec::new());
                } else {
                    serial(&mut input.0, &mut input.1, &mut input.2, k);
                }
                duration += start.elapsed();
                black_box(&state);
            }
            (duration.as_secs_f64() * 1e6 / repeat as f64, bits(&state))
        };
        for i in 0..=12 {
            let first = i % 2 == 1;
            let (a, x) = timed(first);
            let (b, y) = timed(!first);
            assert_eq!(x, y);
            if i > 0 {
                let (before, after) = if first { (b, a) } else { (a, b) };
                println!(
                    "sweeps mode={mode} rows={n} iterations={k} pair={i} reps={repeat} serial_us={before:.6} planned_us={after:.6}"
                );
            }
        }
    }
}

// A row for each body, floor first. Equal masses approach the floor at 1 m/s.
// Centered contacts, zero restitution and no lateral motion. The simultaneous
// inelastic solution has zero velocity throughout. Finite sweeps leave some
// downward speed, including a closing velocity at the floor.
fn stacks(height: usize, count: usize) -> Input {
    let mut data = fixture(height * count, 1);
    for (i, (b, c)) in data.0.iter_mut().zip(&mut data.1).enumerate() {
        let j = i % height;
        b.pos = Vec3::new((i / height) as f32 * 2.0, j as f32 + 0.5, 0.0);
        b.inv_mass = 1.0;
        b.inv_inertia_world = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
        b.inertia_principal = [1.0 / 6.0; 3];
        b.inv_inertia_principal = [6.0; 3];
        b.omega = [0.0; 3];
        c.idx_b = if j == 0 { None } else { Some(i - 1) };
        c.normal = Vec3::Y;
        c.point = b.pos - Vec3::Y * 0.5;
        c.bounce_bias = 0.0;
        c.friction = 0.38; // Active friction calculation, no lateral motion.
        c.depth = 0.0;
        data.2[i] = [0.0, -1.0, 0.0];
    }
    data
}

// The floor is unloaded on its first visit. The next contact drives
// the bottom mass into it, activating friction only on the second sweep.
#[test]
fn late_friction_sees_the_impulse_from_the_other_row() {
    let mut data = stacks(2, 1);
    data.2[0] = [1.0, 0.0, 0.0];
    data.2[1] = [1.0, -1.0, 0.0];
    let mut expected = data.clone();
    serial(&mut expected.0, &mut expected.1, &mut expected.2, 1);
    assert_eq!(expected.1[0].acc_normal_f64, 0.0);
    assert_eq!(expected.1[0].acc_tangent_f64, [0.0; 3]);
    assert!(expected.2[0][1] < 0.0);
    serial(&mut expected.0, &mut expected.1, &mut expected.2, 1);
    assert!(expected.1[0].acc_normal_f64 > 0.0);
    assert_ne!(expected.1[0].acc_tangent_f64, [0.0; 3]);
    serial(&mut expected.0, &mut expected.1, &mut expected.2, 4);
    let mut rows = Vec::new();
    sweep_contacts(&mut data.0, &mut data.1, &mut data.2, 6, &mut rows);
    assert!(rows[0].tangents.is_some());
    assert_eq!(bits(&data), bits(&expected));
}

#[test]
fn a_single_solid_contact_does_not_allocate_a_plan_per_sensor() {
    let mut data = fixture(1024, 5);
    data.1[511].sensor = false;
    let mut expected = data.clone();
    let mut rows = Vec::new();
    serial(&mut expected.0, &mut expected.1, &mut expected.2, 6);
    sweep_contacts(&mut data.0, &mut data.1, &mut data.2, 6, &mut rows);
    assert_eq!(bits(&data), bits(&expected));
    assert_eq!(rows.len(), 1);
    assert!(rows.capacity() < data.1.len());
}

#[test]
fn quiet_requires_all_observable_impulse_bits_to_stay_fixed() {
    let (mut bodies, mut contacts, mut vel) = stacks(1, 1);
    vel[0][1] = 1.0;
    let c = &mut contacts[0];
    let mut row = ContactPlan::prepare(c, &bodies);
    assert!(!row.visit(c, &mut bodies, &mut vel));
    // The f64 impulse stays zero, but its public f32 mirror is noncanonical.
    c.acc_normal_impulse = -0.0;
    assert!(row.visit(c, &mut bodies, &mut vel));
    assert_eq!(c.acc_normal_impulse.to_bits(), 0);
    assert!(!row.visit(c, &mut bodies, &mut vel));
    // A zero normal impulse can still require a tangent release.
    c.acc_tangent_f64 = [0.25, 0.0, 0.0];
    assert!(row.visit(c, &mut bodies, &mut vel));
    assert_eq!(c.acc_tangent_f64, [0.0; 3]);
    assert_eq!(vel[0][0], -0.25);
}

#[test]
fn two_equal_masses_match_the_dyadic_reference_for_every_iteration_count() {
    let mut rows = Vec::new();
    let mut residual = 1.0;
    for k in 1..=32 {
        let mut s = stacks(2, 1);
        sweep_contacts(&mut s.0, &mut s.1, &mut s.2, k, &mut rows);
        residual *= 0.5;
        // Independent exact solution after k sweeps. These dyadic quantities
        // fit in f64 for all supported k. The f32 reported impulse can round.
        assert_eq!(s.2, vec![[0.0, -residual, 0.0]; 2]);
        assert_eq!(s.1[0].acc_normal_f64, 2.0 * (1.0 - residual));
        assert_eq!(s.1[1].acc_normal_f64, 1.0 - residual);
    }
}

#[test]
#[ignore = "manual comparison of time and residual against a known inelastic solution"]
fn stacked_contact_budget() {
    use std::hint::black_box;
    use std::time::Instant;
    const REPEATS: usize = 24;
    for height in [2, 4, 8] {
        let seed = stacks(height, 256 / height);
        // Compare like-for-like results before timing unlike budgets.
        for k in [6, 8, 10, 12, 16, 24, 32] {
            let mut expected = seed.clone();
            let mut got = seed.clone();
            serial(&mut expected.0, &mut expected.1, &mut expected.2, k);
            sweep_contacts(&mut got.0, &mut got.1, &mut got.2, k, &mut Vec::new());
            assert_eq!(bits(&expected), bits(&got), "height={height} k={k}");
        }
        let mut data = seed.clone();
        let mut run = |planned: bool, k: u32| {
            let mut elapsed = std::time::Duration::ZERO;
            for _ in 0..REPEATS {
                data.0.clone_from(&seed.0);
                data.1.clone_from(&seed.1);
                data.2.clone_from(&seed.2);
                let t = Instant::now();
                let (b, c, v) = black_box(&mut data);
                if planned {
                    sweep_contacts(b, c, v, k, &mut Vec::new());
                } else {
                    serial(b, c, v, k);
                }
                elapsed += t.elapsed();
                black_box(&data);
            }
            let worst = data
                .2
                .iter()
                .map(|v| v[1].abs())
                .max_by(f64::total_cmp)
                .unwrap();
            let closing = data
                .1
                .iter()
                .map(|c| {
                    let below = c.idx_b.map_or(0.0, |i| data.2[i][1]);
                    below - data.2[c.idx_a][1]
                })
                .max_by(f64::total_cmp)
                .unwrap();
            assert!(worst > 0.0 && worst <= 1.0 && closing > 0.0);
            (elapsed.as_secs_f64() * 1e6 / REPEATS as f64, worst, closing)
        };
        for i in 0..=12 {
            let mut counts = [6, 8, 10, 12, 16, 24, 32];
            if i % 2 == 0 {
                counts.reverse();
            }
            for k in counts {
                let first = i % 2 == 0;
                let (a, b) = if first {
                    let next = run(true, k);
                    (run(false, 6), next)
                } else {
                    (run(false, 6), run(true, k))
                };
                if i > 0 {
                    println!(
                        "stack height={height} pair={i} iters={k} base_us={:.6} plan_us={:.6} base_residual={:.12} plan_residual={:.12} base_closing={:.12} plan_closing={:.12}",
                        a.0, b.0, a.1, b.1, a.2, b.2
                    );
                }
            }
        }
    }
}
