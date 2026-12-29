//! Comprehensive non-vacuous tests for Issue #135 opt-in, hash-invisible per-substep
//! contact impulse tracing across both `PLUGIN` (linear f32) and `ANGULAR_PLUGIN` (6-DOF f64).

#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_core::{App, Config, Entity, Sim, Time, Transform};
use scrim_math::hash::Fnv1a64;
use scrim_physics::{
    ANGULAR_PLUGIN, AngularBody, CharacterController, Collider, ContactEvent, ContactImpulseSample,
    ContactImpulseTrace, PLUGIN, PhysicsConfig, RigidBody, attach_contact_impulse_trace,
    attach_contact_impulse_trace_with_limit, contact_impulse_trace, contact_impulse_trace_mut,
    detach_contact_impulse_trace,
};

fn hash_samples(samples: &[ContactImpulseSample]) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_u64(samples.len() as u64);
    for s in samples {
        s.hash_into(&mut h);
    }
    h.finish()
}

fn build_spinning_disk_sim(omega_z: f32, mu: f32, angular: bool) -> (Sim, Entity) {
    let mut app = App::new();
    app.tick_hz = 120;
    if angular {
        app.plugin(&ANGULAR_PLUGIN);
    } else {
        app.plugin(&PLUGIN);
    }
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        substeps: 4,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };

    let disk = sim.world.spawn();
    let r = 0.2_f32;
    let m = 1.0_f32;
    sim.world.insert(
        disk,
        Transform::from_translation(Vec3::new(0.0, r - 0.002, 0.0)),
    );
    let mut rb = RigidBody::dynamic(m)
        .with_friction(mu)
        .with_restitution(0.0)
        .with_damping(0.0);
    if !angular {
        rb.velocity = Vec3::new(omega_z * r, 0.0, 0.0);
    }
    sim.world.insert(disk, rb);
    if angular {
        let mut ab = AngularBody::solid_sphere(m, r).with_angular_damping(0.0);
        ab.angular_velocity = Vec3::new(0.0, 0.0, omega_z);
        sim.world.insert(disk, ab);
    }
    sim.world.insert(disk, Collider::sphere(r));
    (sim, disk)
}

#[test]
fn hash_and_snapshot_are_bit_identical_between_traced_and_untraced_sims() {
    for angular in [false, true] {
        let (mut untraced, _) = build_spinning_disk_sim(25.0, 0.6, angular);
        let (mut traced, _) = build_spinning_disk_sim(25.0, 0.6, angular);
        assert!(attach_contact_impulse_trace(&mut traced).is_none());

        let mut total_observed = 0usize;
        for _ in 0..20 {
            untraced.step().unwrap();
            traced.step().unwrap();
            assert_eq!(
                traced.hash().unwrap(),
                untraced.hash().unwrap(),
                "observer must be strictly hash-invisible (angular={angular})"
            );
            assert_eq!(
                traced.snapshot(),
                untraced.snapshot(),
                "observer must be strictly snapshot-invisible (angular={angular})"
            );
            total_observed += contact_impulse_trace(&traced)
                .unwrap()
                .last_tick_samples()
                .len();
        }
        assert!(
            total_observed >= 80,
            "non-vacuous check: expected >= 80 substep samples across 20 ticks x 4 substeps, got {total_observed}"
        );

        // Cross-restore: untraced snapshot restores cleanly into traced sim (clearing trace),
        // and traced snapshot restores cleanly into untraced sim.
        let snap_untraced = untraced.snapshot();
        traced.restore(&snap_untraced).unwrap();
        assert!(contact_impulse_trace(&traced).unwrap().samples().is_empty());
        assert_eq!(contact_impulse_trace(&traced).unwrap().last_tick(), None);

        traced.step().unwrap();
        untraced.step().unwrap();
        assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());

        let snap_traced = traced.snapshot();
        untraced.restore(&snap_traced).unwrap();
        assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());

        let detached = detach_contact_impulse_trace(&mut traced).unwrap();
        assert!(!detached.samples().is_empty());
        assert!(contact_impulse_trace(&traced).is_none());
    }
}

#[test]
fn mirrored_spin_and_multi_substep_newton_euler_balance_hold_across_both_plugins() {
    // 1. 6-DOF mirrored spin (±25 rad/s) flips tangent impulse symmetrically and satisfies exact
    // multi-substep Newton-Euler linear & angular impulse conservation via pre-Baumgarte r_a.
    let (mut sim_pos, body_pos) = build_spinning_disk_sim(25.0, 0.5, true);
    let (mut sim_neg, body_neg) = build_spinning_disk_sim(-25.0, 0.5, true);
    attach_contact_impulse_trace(&mut sim_pos);
    attach_contact_impulse_trace(&mut sim_neg);

    let g = Vec3::new(0.0, -9.81, 0.0);
    let dt = sim_pos.dt() as f32;
    let m = 1.0_f32;
    let i_sphere = sim_pos
        .world
        .column::<AngularBody>()
        .get(body_pos)
        .unwrap()
        .inertia
        .x;

    for tick in 0..10 {
        let v0 = sim_pos
            .world
            .column::<RigidBody>()
            .get(body_pos)
            .unwrap()
            .velocity;
        let w0 = sim_pos
            .world
            .column::<AngularBody>()
            .get(body_pos)
            .unwrap()
            .angular_velocity;

        sim_pos.step().unwrap();
        sim_neg.step().unwrap();

        let v1 = sim_pos
            .world
            .column::<RigidBody>()
            .get(body_pos)
            .unwrap()
            .velocity;
        let w1 = sim_pos
            .world
            .column::<AngularBody>()
            .get(body_pos)
            .unwrap()
            .angular_velocity;

        let trace_pos = contact_impulse_trace(&sim_pos).unwrap();
        let trace_neg = contact_impulse_trace(&sim_neg).unwrap();
        let (n_pos, t_pos) = trace_pos.last_tick_pair_totals(body_pos, None);
        let (n_neg, t_neg) = trace_neg.last_tick_pair_totals(body_neg, None);

        assert!(n_pos > 0.0, "tick {tick}: expected positive normal impulse");
        assert!(
            (n_pos - n_neg).abs() < 1e-5,
            "tick {tick}: mirrored normal impulses must match ({n_pos} vs {n_neg})"
        );
        assert!(
            t_pos.x < -1e-4 && t_neg.x > 1e-4,
            "tick {tick}: mirrored spin must flip tangent impulse sign (pos={t_pos:?}, neg={t_neg:?})"
        );
        assert!(
            (t_pos.x + t_neg.x).abs() < 1e-5 && t_pos.y.abs() < 1e-5 && t_pos.z.abs() < 1e-5,
            "tick {tick}: mirrored tangent impulses must cancel symmetrically (pos={t_pos:?}, neg={t_neg:?})"
        );

        // Multi-substep (4 substeps/tick) Newton-Euler check using stored pre-Baumgarte lever arm r_a
        // (caller never has to guess substep COM positions).
        let mut total_lin = Vec3::ZERO;
        let mut total_ang = Vec3::ZERO;
        let mut count = 0usize;
        for s in trace_pos.last_tick_samples() {
            let (jn, jt) = s.impulse_for(body_pos).unwrap();
            total_lin += jn + jt;
            total_ang += s.angular_impulse_for(body_pos).unwrap();
            count += 1;
        }
        assert_eq!(count, 4);
        let expected_dv = g * dt + total_lin / m;
        assert!(
            ((v1 - v0) - expected_dv).length() < 1e-4,
            "tick {tick}: 4-substep linear balance mismatch: actual={:?} expected={:?}",
            v1 - v0,
            expected_dv
        );
        let expected_dw = total_ang / i_sphere;
        assert!(
            ((w1 - w0) - expected_dw).length() < 1e-3,
            "tick {tick}: 4-substep angular balance mismatch: actual={:?} expected={:?}",
            w1 - w0,
            expected_dw
        );
    }

    // 2. Linear-only `PLUGIN` mirrored sliding velocity (±5 m/s) flips tangent impulse sign and
    // satisfies exact 4-substep Newton linear momentum balance.
    let (mut lin_pos, lin_body_pos) = build_spinning_disk_sim(25.0, 0.5, false);
    let (mut lin_neg, lin_body_neg) = build_spinning_disk_sim(-25.0, 0.5, false);
    attach_contact_impulse_trace(&mut lin_pos);
    attach_contact_impulse_trace(&mut lin_neg);
    let v0_lin = lin_pos
        .world
        .column::<RigidBody>()
        .get(lin_body_pos)
        .unwrap()
        .velocity;
    lin_pos.step().unwrap();
    lin_neg.step().unwrap();
    let v1_lin = lin_pos
        .world
        .column::<RigidBody>()
        .get(lin_body_pos)
        .unwrap()
        .velocity;
    let trace_lp = contact_impulse_trace(&lin_pos).unwrap();
    let trace_ln = contact_impulse_trace(&lin_neg).unwrap();
    let (ln_p, lt_p) = trace_lp.last_tick_pair_totals(lin_body_pos, None);
    let (ln_n, lt_n) = trace_ln.last_tick_pair_totals(lin_body_neg, None);
    assert!(ln_p > 0.0 && (ln_p - ln_n).abs() < 1e-5);
    // Sliding +X produces opposing -X friction; sliding -X produces opposing +X friction.
    assert!(lt_p.x < -1e-4 && lt_n.x > 1e-4);
    assert!((lt_p.x + lt_n.x).abs() < 1e-5);
    let lin_total: Vec3 = trace_lp
        .last_tick_samples()
        .map(|s| s.total_impulse_a())
        .sum();
    let expected_lin_dv = g * (lin_pos.dt() as f32) + lin_total / m;
    assert!(
        ((v1_lin - v0_lin) - expected_lin_dv).length() < 1e-4,
        "PLUGIN linear balance mismatch: actual={:?} expected={:?}",
        v1_lin - v0_lin,
        expected_lin_dv
    );
}

#[test]
fn heavy_impact_above_one_million_preserves_newton_balance_and_coulomb_cone() {
    for angular in [false, true] {
        let mut app = App::new();
        app.tick_hz = 60;
        if angular {
            app.plugin(&ANGULAR_PLUGIN);
        } else {
            app.plugin(&PLUGIN);
        }
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: Some(0.0),
            substeps: 1,
            solver_iterations: 16,
            max_speed: 500.0,
            ..PhysicsConfig::default()
        };
        attach_contact_impulse_trace(&mut sim);

        let heavy = sim.world.spawn();
        let mass = 1_000_000.0_f32;
        sim.world.insert(
            heavy,
            Transform::from_translation(Vec3::new(0.0, 0.49, 0.0)),
        );
        sim.world.insert(
            heavy,
            RigidBody::dynamic(mass)
                .with_velocity(Vec3::new(10.0, -10.0, 0.0))
                .with_friction(1.0)
                .with_restitution(0.0)
                .with_damping(0.0),
        );
        sim.world.insert(heavy, Collider::sphere(0.5));

        let v0 = sim.world.column::<RigidBody>().get(heavy).unwrap().velocity;
        let mut ev_cursor = sim.world.events::<ContactEvent>().next_seq();
        sim.step().unwrap();
        let v1 = sim.world.column::<RigidBody>().get(heavy).unwrap().velocity;

        let trace = contact_impulse_trace(&sim).unwrap();
        let samples: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(samples.len(), 1);
        let s = samples[0];
        assert!(
            s.normal_impulse > 9_000_000.0,
            "heavy impact normal_impulse must remain unclamped (got {}, angular={angular})",
            s.normal_impulse
        );
        // Coulomb cone must hold (`|J_t| <= mu * J_n` with tiny float slack).
        assert!(
            s.tangent_impulse_a.length() <= s.normal_impulse * (1.0 + 1e-5),
            "Coulomb cone violated: |J_t|={} > J_n={}",
            s.tangent_impulse_a.length(),
            s.normal_impulse
        );
        // Exact Newton momentum conservation (`m * dv == J_n + J_t`).
        let (jn, jt) = s.impulse_for(heavy).unwrap();
        let expected_dv = (jn + jt) / mass;
        assert!(
            ((v1 - v0) - expected_dv).length() < 1e-3,
            "heavy impact Newton balance mismatch (angular={angular}): actual={:?} expected={:?}",
            v1 - v0,
            expected_dv
        );
        // Reflected ContactEvent independently clamps at 1_000_000.0.
        let evs = sim.world.events::<ContactEvent>().read_from(&mut ev_cursor);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].normal_impulse, 1_000_000.0);
    }
}

#[test]
fn zero_friction_sensors_unrelated_entity_and_hash_canonicalization() {
    for angular in [false, true] {
        // 1. Zero friction (mu = 0.0): positive normal impulse, strictly zero tangent impulse.
        let (mut sim_mu0, disk) = build_spinning_disk_sim(25.0, 0.0, angular);
        let unrelated = sim_mu0.world.spawn();
        attach_contact_impulse_trace(&mut sim_mu0);
        sim_mu0.step().unwrap();
        let trace = contact_impulse_trace(&sim_mu0).unwrap();
        let samples: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(samples.len(), 4, "expected 4 substep samples");
        for (i, s) in samples.iter().enumerate() {
            assert_eq!(s.substep, i as u32);
            assert_eq!(s.a, disk);
            assert_eq!(s.b, None);
            assert!(!s.sensor);
            assert!(s.normal_impulse > 0.0);
            assert_eq!(s.tangent_impulse_a, Vec3::ZERO);
            assert_eq!(s.impulse_for(unrelated), None);
            assert_eq!(s.angular_impulse_for(unrelated), None);
        }

        // 2. Sensor overlap: recorded with sensor=true and strictly zero normal & tangent impulses.
        let mut app = App::new();
        app.tick_hz = 60;
        if angular {
            app.plugin(&ANGULAR_PLUGIN);
        } else {
            app.plugin(&PLUGIN);
        }
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 2,
            ..PhysicsConfig::default()
        };
        attach_contact_impulse_trace(&mut sim);
        let e1 = sim.world.spawn();
        let e2 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(Vec3::ZERO));
        sim.world.insert(
            e1,
            RigidBody::dynamic(1.0)
                .with_velocity(Vec3::new(3.0, 0.0, 0.0))
                .with_friction(0.9),
        );
        sim.world.insert(e1, Collider::sphere(0.5));
        sim.world
            .insert(e2, Transform::from_translation(Vec3::new(0.2, 0.0, 0.0)));
        sim.world.insert(e2, RigidBody::static_body());
        sim.world.insert(e2, Collider::sphere(0.5).as_sensor());

        sim.step().unwrap();
        let trace = contact_impulse_trace(&sim).unwrap();
        let sensor_samples: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(sensor_samples.len(), 2);
        for s in sensor_samples {
            assert!(s.sensor);
            assert_eq!(s.a, e1);
            assert_eq!(s.b, Some(e2));
            assert_eq!(s.normal_impulse, 0.0);
            assert_eq!(s.tangent_impulse_a, Vec3::ZERO);
        }
    }

    // 3. ContactImpulseSample::hash_into canonicalizes -0.0 and distinct NaN payloads.
    let e = Entity {
        index: 7,
        generation: 1,
    };
    let s_pos = ContactImpulseSample {
        tick: 1,
        substep: 0,
        a: e,
        b: None,
        point: Vec3::new(0.0, f32::from_bits(0x7fc0_0001), 1.0),
        normal: Vec3::new(0.0, 1.0, 0.0),
        r_a: Vec3::new(0.0, -0.2, 0.0),
        r_b: None,
        depth: 0.0,
        normal_impulse: 0.0,
        tangent_impulse_a: Vec3::new(0.0, 0.0, 0.0),
        sensor: false,
    };
    let s_neg = ContactImpulseSample {
        point: Vec3::new(-0.0, f32::from_bits(0xffc0_9999), 1.0),
        normal: Vec3::new(-0.0, 1.0, -0.0),
        r_a: Vec3::new(-0.0, -0.2, -0.0),
        depth: -0.0,
        normal_impulse: -0.0,
        tangent_impulse_a: Vec3::new(-0.0, -0.0, -0.0),
        ..s_pos
    };
    assert_eq!(hash_samples(&[s_pos]), hash_samples(&[s_neg]));
}

#[test]
fn reversed_pair_spawn_order_flips_canonical_sign_and_preserves_entity_impulse() {
    let run_pair = |spawn_slider_first: bool| -> (ContactImpulseSample, Vec3, Vec3) {
        let mut app = App::new();
        app.tick_hz = 120;
        app.plugin(&ANGULAR_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 1,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };
        attach_contact_impulse_trace(&mut sim);

        let spawn_slab = |sim: &mut Sim| {
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(Vec3::new(0.0, -0.5, 0.0)));
            sim.world
                .insert(e, RigidBody::static_body().with_friction(0.7));
            sim.world.insert(e, Collider::cuboid(2.0, 0.5, 2.0));
            e
        };
        let spawn_slider = |sim: &mut Sim| {
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(Vec3::new(0.0, 0.495, 0.0)));
            sim.world.insert(
                e,
                RigidBody::dynamic(1.0)
                    .with_velocity(Vec3::new(2.0, 0.0, 0.0))
                    .with_friction(0.7)
                    .with_damping(0.0),
            );
            sim.world
                .insert(e, AngularBody::solid_box(1.0, Vec3::splat(0.5)));
            sim.world.insert(e, Collider::cuboid(0.5, 0.5, 0.5));
            e
        };

        let (slider, slab) = if spawn_slider_first {
            let sl = spawn_slider(&mut sim);
            let sb = spawn_slab(&mut sim);
            (sl, sb)
        } else {
            let sb = spawn_slab(&mut sim);
            let sl = spawn_slider(&mut sim);
            (sl, sb)
        };

        sim.step().unwrap();
        let trace = contact_impulse_trace(&sim).unwrap();
        let samples: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(samples.len(), 1);
        let s = samples[0];
        assert!(s.a < s.b.unwrap(), "pair must be canonicalized with a < b");
        let (jn_slider, jt_slider) = s.impulse_for(slider).unwrap();
        let (_, jt_slab) = s.impulse_for(slab).unwrap();
        let (_, jt_via_pair_slider) = trace.last_tick_pair_totals(slider, Some(slab));
        let (_, jt_via_pair_slab) = trace.last_tick_pair_totals(slab, Some(slider));
        assert!((jt_slider - jt_via_pair_slider).length() < 1e-6);
        assert!((jt_slab - jt_via_pair_slab).length() < 1e-6);
        assert!((jt_slider + jt_slab).length() < 1e-6);
        (s, jn_slider, jt_slider)
    };

    let (s_first, jn_1, jt_1) = run_pair(true);
    let (s_second, jn_2, jt_2) = run_pair(false);

    // Raw canonical tangent_impulse_a must have opposite signs because a and b swapped roles.
    assert!(s_first.tangent_impulse_a.x < -1e-3);
    assert!(s_second.tangent_impulse_a.x > 1e-3);
    assert!((s_first.tangent_impulse_a + s_second.tangent_impulse_a).length() < 1e-5);
    assert!((s_first.normal + s_second.normal).length() < 1e-5);

    // Physical impulse delivered to the slider must be identical regardless of spawn order.
    assert!((jn_1 - jn_2).length() < 1e-5);
    assert!((jt_1 - jt_2).length() < 1e-5);
}

#[test]
fn two_pad_grip_exposes_opposed_per_pair_friction_and_clears_on_release_and_restore() {
    // Issue #135 exact diagnostic scenario: two opposed pads pinch and lift a disk against -Z gravity.
    let mut app = App::new();
    app.tick_hz = 240;
    app.plugin(&ANGULAR_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::NEG_Z * 9.81,
        floor_y: None,
        substeps: 8,
        solver_iterations: 16,
        slop: 0.000005,
        ..PhysicsConfig::default()
    };
    attach_contact_impulse_trace(&mut sim);

    let disk = sim.world.spawn();
    let (m, r, h) = (0.012_f32, 0.01485_f32, 0.00107_f32);
    sim.world
        .insert(disk, Transform::from_translation(Vec3::ZERO));
    sim.world.insert(
        disk,
        RigidBody::dynamic(m).with_friction(0.9).with_damping(0.0),
    );
    sim.world.insert(
        disk,
        AngularBody::solid_cylinder_y(m, r, h).with_angular_damping(0.0),
    );
    sim.world.insert(disk, Collider::cylinder(r, h));

    let pads = [-1.0_f32, 1.0_f32].map(|sign| {
        let pad = sim.world.spawn();
        let center = Vec3::Y * (sign * (h + 0.008));
        sim.world.insert(pad, Transform::from_translation(center));
        let mut body = RigidBody::dynamic(0.02)
            .with_friction(0.9)
            .with_damping(0.0);
        body.gravity_scale = 0.0;
        sim.world.insert(pad, body);
        sim.world.insert(pad, Collider::sphere(0.008));
        (pad, sign, center)
    });

    let step_tick = |sim: &mut Sim, tick: u32| {
        let t = if tick < 72 { tick as f32 / 72.0 } else { 1.0 };
        let lift = 0.025 * t * t * (3.0 - 2.0 * t);
        let inward = if tick >= 84 { -0.004 } else { 0.0006 };
        for (pad, sign, center) in pads {
            let anchor = center - Vec3::Y * (sign * inward) + Vec3::Z * lift;
            let pos = sim
                .world
                .column::<Transform>()
                .get(pad)
                .unwrap()
                .translation;
            let mut bodies = sim.world.column_mut::<RigidBody>();
            let mut rb = bodies.get_mut(pad).unwrap();
            rb.force = (anchor - pos) * 200.0 - rb.velocity * 3.0;
        }
        sim.step().unwrap();
    };

    for tick in 0..42 {
        step_tick(&mut sim, tick);
    }

    // Mid-run snapshot & restore parity check.
    let saved = sim.snapshot();
    let mut cursor = sim.world.events::<ContactEvent>().next_seq();
    let mut lifted_tangent_z = 0.0_f32;
    let mut total_contact_events_checked = 0usize;
    let mut trace_hashes_first = Vec::new();
    for tick in 42..109 {
        step_tick(&mut sim, tick);
        let trace = contact_impulse_trace(&sim).unwrap();
        let tick_samples: Vec<_> = trace.last_tick_samples().copied().collect();
        trace_hashes_first.push((tick, hash_samples(&tick_samples), sim.hash().unwrap()));

        // Verify ContactEvent normal_impulse equals sum of substep normal_impulses per pair.
        let evs = sim.world.events::<ContactEvent>().read_from(&mut cursor);
        total_contact_events_checked += evs.len();
        for ev in &evs {
            let (n_sum, _) = trace.last_tick_pair_totals(ev.a, ev.b);
            assert!(
                (n_sum - ev.normal_impulse).abs() < 1e-4,
                "tick {tick}: substep normal sum {n_sum} must match ContactEvent::normal_impulse {}",
                ev.normal_impulse
            );
        }

        if tick == 60 {
            assert_eq!(evs.len(), 2, "tick 60 must emit both pad ContactEvents");
            // Both opposed pads must show positive upward (+Z) tangential friction supporting the disk.
            let (n0, t0) = trace.last_tick_pair_totals(disk, Some(pads[0].0));
            let (n1, t1) = trace.last_tick_pair_totals(disk, Some(pads[1].0));
            assert!(n0 > 0.0 && n1 > 0.0, "both pads must clamp the disk");
            assert!(
                t0.z > 0.0 && t1.z > 0.0,
                "both pads must contribute upward +Z friction during lift: t0={t0:?} t1={t1:?}"
            );
            lifted_tangent_z = t0.z + t1.z;
            // Verify 8 distinct substep indices per pad (zero double counting across 16 iterations).
            let substeps_pad0: Vec<u32> = tick_samples
                .iter()
                .filter(|s| s.a == disk && s.b == Some(pads[0].0))
                .map(|s| s.substep)
                .collect();
            assert_eq!(substeps_pad0, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        }
        if tick == 108 {
            // After release, airborne disk has zero contacts: last_tick_samples must be empty.
            assert!(
                tick_samples.is_empty(),
                "airborne tick 108 must have zero last_tick_samples"
            );
        }
    }
    assert!(
        total_contact_events_checked >= 80,
        "non-vacuous check: expected >= 80 ContactEvents compared"
    );
    assert!(
        lifted_tangent_z > 0.0,
        "expected positive combined upward lift friction impulse"
    );

    // Corrupted restore must fail atomically without clearing the observer.
    let pre_bad_len = contact_impulse_trace(&sim).unwrap().samples().len();
    assert!(pre_bad_len > 0);
    assert!(sim.restore(b"not-a-snapshot").is_err());
    assert_eq!(
        contact_impulse_trace(&sim).unwrap().samples().len(),
        pre_bad_len
    );

    // Valid restore clears stale post-rollback samples and replays bit-identical traces & hashes.
    sim.restore(&saved).unwrap();
    assert!(contact_impulse_trace(&sim).unwrap().samples().is_empty());
    assert_eq!(contact_impulse_trace(&sim).unwrap().last_tick(), None);

    let mut trace_hashes_second = Vec::new();
    for tick in 42..109 {
        step_tick(&mut sim, tick);
        let tick_samples: Vec<_> = contact_impulse_trace(&sim)
            .unwrap()
            .last_tick_samples()
            .copied()
            .collect();
        trace_hashes_second.push((tick, hash_samples(&tick_samples), sim.hash().unwrap()));
    }
    assert_eq!(trace_hashes_first, trace_hashes_second);
}

#[test]
fn bounded_ring_intra_tick_wraparound_and_paused_dt_zero_behave_cleanly() {
    let (mut sim, _) = build_spinning_disk_sim(25.0, 0.5, false);
    attach_contact_impulse_trace_with_limit(&mut sim, 5);

    // 2 ticks * 4 substeps = 8 samples pushed into cap 5 -> 3 evicted, 5 retained, 4 on last tick.
    sim.step().unwrap();
    sim.step().unwrap();
    {
        let trace = contact_impulse_trace(&sim).unwrap();
        assert_eq!(trace.max_samples(), 5);
        assert_eq!(trace.samples().len(), 5);
        assert_eq!(trace.dropped(), 3);
        assert_eq!(trace.last_tick(), Some(1));
        assert_eq!(trace.last_tick_samples().len(), 4);
    }

    // Intra-tick wraparound: a single tick pushing 4 substeps into cap 2 evicts 2 within the tick
    // and retains only the last 2 substeps [2, 3].
    attach_contact_impulse_trace_with_limit(&mut sim, 2);
    sim.step().unwrap();
    {
        let trace = contact_impulse_trace(&sim).unwrap();
        assert_eq!(trace.samples().len(), 2);
        assert_eq!(trace.dropped(), 2);
        assert_eq!(trace.last_tick(), Some(2));
        let substeps: Vec<u32> = trace.last_tick_samples().map(|s| s.substep).collect();
        assert_eq!(substeps, vec![2, 3]);
    }

    // Paused tick (`dt == 0.0`) updates last_tick and clears last_tick_samples without erasing history.
    sim.world.try_resource_mut::<Time>().unwrap().paused = true;
    sim.step().unwrap();
    {
        let trace = contact_impulse_trace(&sim).unwrap();
        assert_eq!(trace.samples().len(), 2);
        assert_eq!(trace.last_tick(), Some(3));
        assert_eq!(trace.last_tick_samples().len(), 0);
    }
    sim.world.try_resource_mut::<Time>().unwrap().paused = false;

    // Drain empties buffer and resets last_tick_samples.
    let drained = contact_impulse_trace_mut(&sim).unwrap().drain();
    assert_eq!(drained.len(), 2);
    assert!(contact_impulse_trace(&sim).unwrap().samples().is_empty());
    assert_eq!(
        contact_impulse_trace(&sim)
            .unwrap()
            .last_tick_samples()
            .len(),
        0
    );

    // max_samples = 0 boundary: drops everything cleanly with zero allocations.
    attach_contact_impulse_trace_with_limit(&mut sim, 0);
    sim.step().unwrap();
    {
        let trace = contact_impulse_trace(&sim).unwrap();
        assert!(trace.samples().is_empty());
        assert_eq!(trace.dropped(), 4);
        assert_eq!(trace.last_tick(), Some(4));
        assert_eq!(trace.last_tick_samples().len(), 0);
    }

    // Verify ContactImpulseTrace direct helper defaults.
    let empty = ContactImpulseTrace::default();
    assert_eq!(
        empty.max_samples(),
        scrim_physics::MAX_CONTACT_TRACE_SAMPLES
    );
    assert_eq!(empty.dropped(), 0);
}

#[test]
fn character_controller_proxy_solid_contact_is_traced_while_kinematic_floor_sweep_is_not() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        substeps: 1,
        ..PhysicsConfig::default()
    };
    attach_contact_impulse_trace(&mut sim);

    // Character controller resting on floor (kinematic sweep, not a PGS rigid-body impulse).
    let hero = sim.world.spawn();
    sim.world
        .insert(hero, Transform::from_translation(Vec3::new(0.0, 0.9, 0.0)));
    sim.world.insert(hero, CharacterController::default());
    sim.world.insert(hero, Collider::capsule(0.35, 0.55));

    sim.step().unwrap();
    {
        let trace = contact_impulse_trace(&sim).unwrap();
        assert!(
            trace.last_tick_samples().len() == 0,
            "pure CharacterController vs floor sweep must not emit PGS ContactImpulseSamples"
        );
    }

    // Now place a dynamic crate colliding horizontally with the hero's kinematic proxy.
    let crate_ent = sim.world.spawn();
    sim.world.insert(
        crate_ent,
        Transform::from_translation(Vec3::new(0.65, 0.9, 0.0)),
    );
    sim.world.insert(
        crate_ent,
        RigidBody::dynamic(2.0)
            .with_velocity(Vec3::new(-3.0, 0.0, 0.0))
            .with_friction(0.5),
    );
    sim.world.insert(crate_ent, Collider::sphere(0.35));

    sim.step().unwrap();
    {
        let trace = contact_impulse_trace(&sim).unwrap();
        let (n_imp, _) = trace.last_tick_pair_totals(hero, Some(crate_ent));
        assert!(
            n_imp > 0.0,
            "dynamic rigid body vs CharacterController proxy must record PGS contact impulse"
        );
    }
}
