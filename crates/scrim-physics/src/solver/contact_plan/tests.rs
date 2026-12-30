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

// Compare all live state with repeated calls to the independent joint solver.
fn serial((b, c, v): &mut Input, count: u32) {
    for _ in 0..count {
        solve_contact_pgs_f64(c, b, v);
    }
}

#[track_caller]
fn parity(seed: &Input, k: u32, rows: &mut Vec<ContactPlan>) -> Input {
    let mut expected = seed.clone();
    let mut actual = seed.clone();
    serial(&mut expected, k);
    sweep_contacts(&mut actual.0, &mut actual.1, &mut actual.2, k, rows);
    assert_eq!(bits(&actual), bits(&expected), "sweeps={k}");
    actual
}

#[test]
fn contact_plan_preserves_the_serial_sweeps() {
    let mut rows = Vec::new();
    let mut exercised = false;
    let mut cases = 0;
    for n in [37, 0, 1, 2, 11, 33] {
        for mode in 0..6 {
            let input = fixture(n, mode);
            for count in [1, 2, 3, 6, 10, 32, 0] {
                let actual = parity(&input, count, &mut rows);
                if count > 2 {
                    assert_eq!(rows.len(), input.1.iter().filter(|c| !c.sensor).count());
                } else {
                    assert!(rows.is_empty());
                }
                if mode == 5 || count == 0 {
                    assert_eq!(bits(&actual), bits(&input));
                }
                if mode == 1 && count > 2 {
                    let (b, c, _) = actual;
                    exercised |= b.iter().zip(&input.0).any(|(a, b)| a.omega != b.omega)
                        && c.iter()
                            .any(|row| row.acc_normal_f64 > 0.0 && row.acc_tangent_f64 != [0.0; 3]);
                }
                cases += 1;
            }
        }
    }
    assert!(exercised);
    assert_eq!(cases, 252);
}

#[test]
fn a_shared_contact_reads_updated_velocity_and_changed_geometry() {
    let mut rows = Vec::new();
    let mut stale = fixture(4, 1);
    let mut f = parity(&stale, 6, &mut rows);
    assert!(rows[0].tangents.is_some());
    stale.1.reverse();
    serial(&mut stale, 6);
    stale.1.reverse();
    assert_ne!(
        bits(&f),
        bits(&stale),
        "must exercise order-sensitive contacts"
    );
    f.1[0].normal = Vec3::X;
    f.0[0].pos += Vec3::Z;
    f.2[0][0] = -4.0;
    parity(&f, 7, &mut rows);
}

#[test]
fn exceptional_accumulator_and_normal_denominator_match_serial() {
    // Internal guard parity, independent of validation on public inputs.
    for (bad_mass, impulse) in [(false, f64::NAN), (true, 0.0), (true, 5.0)] {
        let mut seed = stacks(1, 1);
        if bad_mass {
            seed.0[0].inv_inertia_world[0][0] = f64::NAN;
        }
        seed.1[0].acc_normal_f64 = impulse;
        seed.1[0].acc_normal_impulse = -0.0;
        let mut rows = Vec::new();
        let actual = parity(&seed, 3, &mut rows);
        assert_eq!(rows[0].k_n.is_nan(), bad_mass);
        assert_eq!(actual.1[0].acc_normal_f64.to_bits(), 0);
        assert_eq!(actual.1[0].acc_normal_impulse.to_bits(), 0);
    }
}

#[test]
fn singular_and_nearly_singular_friction_match_serial() {
    // r = Y + Z, n = Z gives k_n = 1 and tangent matrix diag(1, det).
    for det in [0.0, 1.0e-26, 1.0e-24, 1.0e-24_f64.next_up()] {
        let mut seed = stacks(1, 1);
        let b = &mut seed.0[0];
        b.inv_mass = 0.0;
        b.inv_inertia_world = ZERO_MAT3;
        b.inv_inertia_world[0][0] = 1.0;
        b.inv_inertia_world[1][1] = det;
        seed.1[0].point = b.pos + Vec3::Y + Vec3::Z;
        seed.1[0].normal = Vec3::Z;
        seed.2[0] = [1.0, 0.0, -1.0];
        let mut rows = Vec::new();
        let actual = parity(&seed, 3, &mut rows);
        assert!(rows[0].k_n > 0.0 && actual.1[0].acc_normal_f64 > 0.0);
        assert_eq!(rows[0].tangents.unwrap().det, det);
        assert_eq!(actual.1[0].acc_tangent_f64 != [0.0; 3], det > 1.0e-24);
    }
}

// Reset outside the timer. Include plan allocation and release in each solve.
fn timed(seed: &Input, planned: bool, k: u32, repeats: usize) -> (f64, Input) {
    use std::hint::black_box;
    let mut data = seed.clone();
    let mut elapsed = std::time::Duration::ZERO;
    for _ in 0..repeats {
        data.0.clone_from(&seed.0);
        data.1.clone_from(&seed.1);
        data.2.clone_from(&seed.2);
        let start = std::time::Instant::now();
        let input = black_box(&mut data);
        if planned {
            let (b, c, v) = input;
            sweep_contacts(b, c, v, k, &mut Vec::new());
        } else {
            serial(input, k);
        }
        elapsed += start.elapsed();
        black_box(&data);
    }
    (elapsed.as_secs_f64() * 1e6 / repeats as f64, data)
}

#[test]
#[ignore = "manual release benchmark of the angular solver only"]
fn angular_sweeps_bench() {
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
        for i in 0..=12 {
            let first = i % 2 == 1;
            let (a, x) = timed(&seed, first, k, repeat);
            let (b, y) = timed(&seed, !first, k, repeat);
            assert_eq!(bits(&x), bits(&y));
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
    serial(&mut expected, 1);
    assert_eq!(expected.1[0].acc_normal_f64, 0.0);
    assert_eq!(expected.1[0].acc_tangent_f64, [0.0; 3]);
    assert!(expected.2[0][1] < 0.0);
    serial(&mut expected, 1);
    assert!(expected.1[0].acc_normal_f64 > 0.0);
    assert_ne!(expected.1[0].acc_tangent_f64, [0.0; 3]);
    serial(&mut expected, 4);
    let mut rows = Vec::new();
    sweep_contacts(&mut data.0, &mut data.1, &mut data.2, 6, &mut rows);
    assert!(rows[0].tangents.is_some());
    assert_eq!(bits(&data), bits(&expected));
}

#[test]
fn a_single_solid_contact_does_not_allocate_a_plan_per_sensor() {
    let mut data = fixture(1024, 5);
    data.1[511].sensor = false;
    let mut rows = Vec::new();
    parity(&data, 6, &mut rows);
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
    c.acc_normal_f64 = -0.0;
    assert!(row.visit(c, &mut bodies, &mut vel));
    assert_eq!(c.acc_normal_f64.to_bits(), 0);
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
    for height in [2, 4, 8] {
        let seed = stacks(height, 256 / height);
        let counts = [6, 8, 10, 12, 16, 24, 32];
        for k in counts {
            parity(&seed, k, &mut Vec::new());
        }
        let run = |planned, k| {
            let (us, data) = timed(&seed, planned, k, 24);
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
            (us, worst, closing)
        };
        for i in 0..=12 {
            let mut counts = counts;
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
