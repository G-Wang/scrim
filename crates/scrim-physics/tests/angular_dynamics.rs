#![forbid(unsafe_code)]

use scrim_core::glam::{Quat, Vec3};
use scrim_core::{App, Config, Transform};
use scrim_math::dmath;
use scrim_math::spatial::{normalize4, quat_from_axis_angle};
use scrim_physics::{
    ANGULAR_PLUGIN, AngularBody, CharacterController, Collider, PhysicsConfig, RigidBody,
    apply_force_at_point, apply_impulse_at_point, velocity_at_point,
};

fn build_angular_sim(seed: u64, tick_hz: u32, cfg: PhysicsConfig) -> scrim_core::Sim {
    let mut app = App::new();
    app.tick_hz = tick_hz;
    app.plugin(&ANGULAR_PLUGIN);
    let sim = app
        .build(&Config {
            seed,
            ..Config::default()
        })
        .expect("build 6-DOF physics sim");
    *sim.world
        .try_resource_mut::<PhysicsConfig>()
        .expect("PhysicsConfig") = cfg;
    sim
}

fn tf_of(sim: &scrim_core::Sim, e: scrim_core::Entity) -> Transform {
    sim.world
        .try_column::<Transform>()
        .unwrap()
        .get(e)
        .unwrap()
        .clone()
}

fn rb_of(sim: &scrim_core::Sim, e: scrim_core::Entity) -> RigidBody {
    sim.world
        .try_column::<RigidBody>()
        .unwrap()
        .get(e)
        .unwrap()
        .clone()
}

fn ang_of(sim: &scrim_core::Sim, e: scrim_core::Entity) -> AngularBody {
    sim.world
        .try_column::<AngularBody>()
        .unwrap()
        .get(e)
        .unwrap()
        .clone()
}

#[test]
fn disk_12g_off_center_rim_impulse_matches_closed_form() {
    let mass = 0.012_f32;
    let radius = 0.01485_f32;
    let impulse = Vec3::new(0.0, 0.0006, 0.0);
    // Exact axial moment I_z = 0.5 * m * r^2 = 1.323135e-6 kg*m^2
    // => delta_v_y = 0.0006 / 0.012 = +0.05 m/s
    // => delta_omega_z = (r * J_y) / I_z = 2 * J_y / (m * r) = +6.7340067 rad/s.
    let expected_vy = 0.05_f32;
    let expected_wz = (2.0_f64 * 0.0006 / (0.012 * 0.01485)) as f32;

    let cases = [
        ("center", Vec3::ZERO, 0.0_f32),
        ("+X rim", Vec3::new(radius, 0.0, 0.0), expected_wz),
        ("-X rim", Vec3::new(-radius, 0.0, 0.0), -expected_wz),
    ];

    let no_grav_cfg = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: None,
        substeps: 4,
        ..PhysicsConfig::default()
    };

    for (label, rel_pt, expected_spin) in cases {
        let mut sim = build_angular_sim(7, 240, no_grav_cfg.clone());
        let com = Vec3::new(1.2, 0.5, -0.3);
        let mut rb = RigidBody::dynamic(mass).with_damping(0.0);
        let mut ang = AngularBody::solid_disk_z(mass, radius).with_angular_damping(0.0);
        apply_impulse_at_point(&mut rb, &mut ang, com, impulse, com + rel_pt);

        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(com));
        sim.world.insert(e, rb);
        sim.world.insert(e, ang);

        sim.step().expect("step 12g disk");

        let rb_after = rb_of(&sim, e);
        let ang_after = ang_of(&sim, e);
        assert!(
            (rb_after.velocity.y - expected_vy).abs() < 1.0e-5,
            "{label}: expected vy={expected_vy}, got {:?}",
            rb_after.velocity
        );
        assert!(rb_after.velocity.x.abs() < 1.0e-6 && rb_after.velocity.z.abs() < 1.0e-6);
        assert!(
            (ang_after.angular_velocity.z - expected_spin).abs() < 1.0e-3,
            "{label}: expected wz={expected_spin}, got {:?}",
            ang_after.angular_velocity
        );
        assert!(
            ang_after.angular_velocity.x.abs() < 1.0e-5
                && ang_after.angular_velocity.y.abs() < 1.0e-5
        );
        // Queued impulses must clear after stepping.
        assert_eq!(rb_after.impulse, Vec3::ZERO);
        assert_eq!(ang_after.angular_impulse, Vec3::ZERO);

        // Verify contact-point velocity helper at +X rim right after impulse.
        let tf_after = tf_of(&sim, e);
        let rim_v = velocity_at_point(
            rb_after.velocity,
            ang_after.angular_velocity,
            tf_after.translation,
            tf_after.translation + Vec3::new(radius, 0.0, 0.0),
        );
        let expected_rim_vy = expected_vy + expected_spin * radius;
        assert!(
            (rim_v.y - expected_rim_vy).abs() < 1.0e-4,
            "{label}: rim velocity mismatch: got {rim_v:?}, expected y={expected_rim_vy}"
        );
    }

    // Also verify non-identity `inertia_frame`: rotate local principal +Z onto +Y (90° around -X),
    // apply J = (0, 0, 0.0006) at +X rim => r × J = (0, -r * J_z, 0) => omega_y = -6.734 rad/s.
    let mut sim = build_angular_sim(9, 240, no_grav_cfg);
    let mut rb = RigidBody::dynamic(mass).with_damping(0.0);
    let mut ang = AngularBody::solid_disk_z(mass, radius)
        .with_inertia_frame(normalize4(quat_from_axis_angle(
            Vec3::X,
            -std::f32::consts::FRAC_PI_2,
        )))
        .with_angular_damping(0.0);
    apply_impulse_at_point(
        &mut rb,
        &mut ang,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 0.0006),
        Vec3::new(radius, 0.0, 0.0),
    );
    let e = sim.world.spawn();
    sim.world.insert(e, Transform::default());
    sim.world.insert(e, rb);
    sim.world.insert(e, ang);
    sim.step().unwrap();
    let ang_after = ang_of(&sim, e);
    assert!(
        (ang_after.angular_velocity.y + expected_wz).abs() < 1.0e-3,
        "rotated inertia_frame expected wy={}, got {:?}",
        -expected_wz,
        ang_after.angular_velocity
    );
}

#[test]
fn equal_and_opposite_rim_impulses_produce_pure_torque_zero_linear_drift() {
    let mass = 0.012_f32;
    let radius = 0.01485_f32;
    let j = Vec3::new(0.0, 0.0006, 0.0);
    let expected_wz = (4.0_f64 * 0.0006 / (0.012 * 0.01485)) as f32;

    let mut sim = build_angular_sim(
        11,
        240,
        PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        },
    );

    let mut rb = RigidBody::dynamic(mass).with_damping(0.0);
    let mut ang = AngularBody::solid_disk_z(mass, radius).with_angular_damping(0.0);
    apply_impulse_at_point(
        &mut rb,
        &mut ang,
        Vec3::ZERO,
        j,
        Vec3::new(radius, 0.0, 0.0),
    );
    apply_impulse_at_point(
        &mut rb,
        &mut ang,
        Vec3::ZERO,
        -j,
        Vec3::new(-radius, 0.0, 0.0),
    );

    let e = sim.world.spawn();
    sim.world.insert(e, Transform::default());
    sim.world.insert(e, rb);
    sim.world.insert(e, ang);

    for _ in 0..24 {
        sim.step().unwrap();
    }

    let tf = tf_of(&sim, e);
    let rb_after = rb_of(&sim, e);
    let ang_after = ang_of(&sim, e);

    assert_eq!(rb_after.velocity, Vec3::ZERO);
    assert_eq!(tf.translation, Vec3::ZERO);
    assert!(
        (ang_after.angular_velocity.z - expected_wz).abs() < 1.0e-3,
        "pure couple expected wz={expected_wz}, got {:?}",
        ang_after.angular_velocity
    );
    // After 0.1 s at ~13.468 rad/s, body rotated ~1.347 rad about +Z (non-identity orientation).
    assert!(
        (tf.rotation.w - dmath::cos(expected_wz * 0.1 * 0.5)).abs() < 1.0e-3,
        "unexpected rotation after pure couple: {:?}",
        tf.rotation
    );
}

#[test]
fn free_flight_asymmetric_body_conserves_angular_momentum_and_precesses() {
    let mut sim = build_angular_sim(
        21,
        60,
        PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        },
    );

    let init_rot = normalize4(quat_from_axis_angle(
        Vec3::new(1.0, 2.0, 3.0).normalize(),
        0.7,
    ));
    let init_omega = Vec3::new(3.5, 5.2, -4.1);
    let ang = AngularBody::new(Vec3::new(0.02, 0.05, 0.09))
        .with_inertia_frame(normalize4(quat_from_axis_angle(Vec3::Y, 0.4)))
        .with_angular_velocity(init_omega)
        .with_angular_damping(0.0);
    let l0 = ang.world_angular_momentum(init_rot);
    let t0 = 0.5 * init_omega.dot(l0);

    let e = sim.world.spawn();
    sim.world.insert(
        e,
        Transform {
            translation: Vec3::ZERO,
            rotation: init_rot,
            scale: Vec3::ONE,
        },
    );
    sim.world
        .insert(e, RigidBody::dynamic(1.5).with_damping(0.0));
    sim.world.insert(e, ang);

    let mut max_omega_delta = 0.0_f32;
    let mut max_l_rel_err = 0.0_f32;
    let mut max_t_rel_err = 0.0_f32;

    for _ in 0..240 {
        sim.step().unwrap();
        let tf = tf_of(&sim, e);
        let ab = ang_of(&sim, e);
        let l = ab.world_angular_momentum(tf.rotation);
        let t = 0.5 * ab.angular_velocity.dot(l);
        let l_err = (l - l0).length() / l0.length();
        let t_err = (t - t0).abs() / t0.abs();
        if l_err > max_l_rel_err {
            max_l_rel_err = l_err;
        }
        if t_err > max_t_rel_err {
            max_t_rel_err = t_err;
        }
        let d_omega = (ab.angular_velocity - init_omega).length();
        if d_omega > max_omega_delta {
            max_omega_delta = d_omega;
        }
    }

    assert!(
        max_l_rel_err < 1.0e-4,
        "world angular momentum L drifted by rel_err={max_l_rel_err}"
    );
    assert!(
        max_t_rel_err < 2.0e-3,
        "rotational kinetic energy T drifted by rel_err={max_t_rel_err}"
    );
    assert!(
        max_omega_delta > 0.5,
        "asymmetric triaxial body must precess/nutate in free flight (max_omega_delta={max_omega_delta})"
    );
}

#[test]
fn contact_lever_arm_transfers_spin_from_moving_kinematic_and_ignores_separating_contacts() {
    // 1. Moving kinematic brush contacting top of a dynamic sphere transfers clockwise (-Z) spin.
    let mut sim = build_angular_sim(
        33,
        120,
        PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            solver_iterations: 12,
            ..PhysicsConfig::default()
        },
    );

    let r_dyn = 0.25_f32;
    let dyn_e = sim.world.spawn();
    sim.world
        .insert(dyn_e, Transform::from_translation(Vec3::ZERO));
    sim.world.insert(
        dyn_e,
        RigidBody::dynamic(0.5).with_friction(0.9).with_damping(0.0),
    );
    sim.world.insert(
        dyn_e,
        AngularBody::solid_sphere(0.5, r_dyn).with_angular_damping(0.0),
    );
    sim.world.insert(dyn_e, Collider::sphere(r_dyn));

    // Kinematic plate pressing slightly downward (-Y) while sweeping +X across top of sphere (r = +Y).
    let kin_e = sim.world.spawn();
    sim.world.insert(
        kin_e,
        Transform::from_translation(Vec3::new(0.0, r_dyn + 0.095, 0.0)),
    );
    sim.world.insert(
        kin_e,
        RigidBody::kinematic()
            .with_velocity(Vec3::new(2.0, -0.5, 0.0))
            .with_friction(0.9),
    );
    sim.world.insert(kin_e, Collider::cuboid(0.5, 0.1, 0.5));

    sim.step().unwrap();
    let dyn_rb = rb_of(&sim, dyn_e);
    let dyn_ang = ang_of(&sim, dyn_e);
    // Contact at top (+Y) pushed +X gives torque r × J = (+Y) × (+X) = -Z!
    assert!(
        dyn_rb.velocity.x > 0.05,
        "tangential friction must accelerate sphere +X: {:?}",
        dyn_rb.velocity
    );
    assert!(
        dyn_ang.angular_velocity.z < -0.5,
        "tangential contact at +Y pushed +X must impart -Z spin: {:?}",
        dyn_ang.angular_velocity
    );

    // 2. Off-center normal impact: dynamic box hitting a static ledge corner tips and rotates.
    let mut sim_tip = build_angular_sim(
        34,
        120,
        PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        },
    );
    let ledge = sim_tip.world.spawn();
    sim_tip.world.insert(
        ledge,
        Transform::from_translation(Vec3::new(-0.6, 0.0, 0.0)),
    );
    sim_tip.world.insert(ledge, RigidBody::static_body());
    sim_tip.world.insert(ledge, Collider::cuboid(0.5, 0.2, 0.5));

    let plank = sim_tip.world.spawn();
    let he = Vec3::new(0.4, 0.05, 0.2);
    sim_tip.world.insert(
        plank,
        Transform::from_translation(Vec3::new(0.15, 0.26, 0.0)),
    );
    sim_tip
        .world
        .insert(plank, RigidBody::dynamic(1.0).with_friction(0.4));
    sim_tip.world.insert(plank, AngularBody::solid_box(1.0, he));
    sim_tip
        .world
        .insert(plank, Collider::cuboid(he.x, he.y, he.z));

    for _ in 0..20 {
        sim_tip.step().unwrap();
    }
    let plank_ang = ang_of(&sim_tip, plank);
    let plank_tf = tf_of(&sim_tip, plank);
    // Left side (-X) supported by ledge (+Y normal) => torque (-X) × (+Y) = -Z (tips clockwise off ledge).
    assert!(
        plank_ang.angular_velocity.z < -0.5,
        "off-center ledge support must tip plank with -Z spin: {:?}",
        plank_ang.angular_velocity
    );
    assert!(plank_tf.rotation.z.abs() > 0.01);

    // 3. Separating contact (overlapping slightly but moving apart, vn > 0) produces zero velocity/spin pull.
    let mut sim_sep = build_angular_sim(
        35,
        120,
        PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: Some(0.0),
            substeps: 1,
            baumgarte: 0.0, // disable positional push to isolate velocity/impulse behavior
            ..PhysicsConfig::default()
        },
    );
    let sep_e = sim_sep.world.spawn();
    let init_v = Vec3::new(1.5, 2.0, 0.0); // moving UP away from floor (vn = +2.0 > 0)
    let init_w = Vec3::new(0.0, 0.0, 1.0);
    sim_sep.world.insert(
        sep_e,
        Transform::from_translation(Vec3::new(0.0, 0.24, 0.0)),
    );
    sim_sep.world.insert(
        sep_e,
        RigidBody::dynamic(1.0)
            .with_velocity(init_v)
            .with_friction(1.0)
            .with_damping(0.0),
    );
    sim_sep.world.insert(
        sep_e,
        AngularBody::solid_sphere(1.0, 0.25)
            .with_angular_velocity(init_w)
            .with_angular_damping(0.0),
    );
    sim_sep.world.insert(sep_e, Collider::sphere(0.25));

    sim_sep.step().unwrap();
    let sep_rb = rb_of(&sim_sep, sep_e);
    let sep_ang = ang_of(&sim_sep, sep_e);
    assert_eq!(sep_rb.velocity, init_v);
    assert_eq!(sep_ang.angular_velocity, init_w);
}

#[test]
fn invalid_moments_and_malformed_angular_entities_fail_loudly_without_mutation() {
    // 1. Invalid inertia moments (zero, negative, NaN, too small) fail with E-PHYSICS.
    for bad_inertia in [
        Vec3::ZERO,
        Vec3::new(-0.1, 1.0, 1.0),
        Vec3::new(1.0e-12, 1.0, 1.0),
        Vec3::new(f32::NAN, 1.0, 1.0),
        Vec3::new(f32::INFINITY, 1.0, 1.0),
    ] {
        let mut sim = build_angular_sim(40, 60, PhysicsConfig::default());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(e, RigidBody::dynamic(1.0));
        sim.world.insert(e, AngularBody::new(bad_inertia));
        let err = sim.step().expect_err("invalid inertia must fail");
        assert_eq!(err.code, "E-PHYSICS");
    }

    // 2. Non-unit / zero / NaN inertia_frame fails with E-PHYSICS.
    for bad_frame in [
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
        Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
    ] {
        let mut sim = build_angular_sim(41, 60, PhysicsConfig::default());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(e, RigidBody::dynamic(1.0));
        sim.world
            .insert(e, AngularBody::new(Vec3::ONE).with_inertia_frame(bad_frame));
        let err = sim.step().expect_err("invalid inertia_frame must fail");
        assert_eq!(err.code, "E-PHYSICS");
    }

    // 3. Orphan AngularBody without RigidBody fails with E-PHYSICS.
    {
        let mut sim = build_angular_sim(42, 60, PhysicsConfig::default());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(e, AngularBody::new(Vec3::ONE));
        let err = sim.step().expect_err("orphan AngularBody must fail");
        assert_eq!(err.code, "E-PHYSICS");
    }

    // 4. CharacterController combined with AngularBody fails with E-PHYSICS.
    {
        let mut sim = build_angular_sim(43, 60, PhysicsConfig::default());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(e, Collider::capsule(0.3, 0.5));
        sim.world.insert(e, CharacterController::default());
        sim.world.insert(e, AngularBody::new(Vec3::ONE));
        let err = sim
            .step()
            .expect_err("CharacterController + AngularBody must fail");
        assert_eq!(err.code, "E-PHYSICS");
    }

    // 5. Force-at-point helper produces expected torque & linear acceleration.
    {
        let mut sim = build_angular_sim(
            44,
            60,
            PhysicsConfig {
                gravity: Vec3::ZERO,
                floor_y: None,
                substeps: 4,
                ..PhysicsConfig::default()
            },
        );
        let mut rb = RigidBody::dynamic(2.0).with_damping(0.0);
        let mut ang = AngularBody::new(Vec3::splat(0.5)).with_angular_damping(0.0);
        apply_force_at_point(
            &mut rb,
            &mut ang,
            Vec3::ZERO,
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
        );
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(e, rb);
        sim.world.insert(e, ang);
        sim.step().unwrap();
        let dt = 1.0 / 60.0;
        let rb_after = rb_of(&sim, e);
        let ang_after = ang_of(&sim, e);
        // a_y = 6/2 = 3 m/s^2 -> v_y = 3 * dt; tau_z = 0.5 * 6 = 3 N*m -> alpha_z = 3/0.5 = 6 rad/s^2 -> w_z = 6 * dt.
        assert!((rb_after.velocity.y - 3.0 * dt).abs() < 1.0e-5);
        assert!((ang_after.angular_velocity.z - 6.0 * dt).abs() < 1.0e-4);
        assert_eq!(rb_after.force, Vec3::ZERO);
        assert_eq!(ang_after.torque, Vec3::ZERO);
    }
}

#[test]
fn snapshot_restore_and_kinematic_spin_transfer_are_bit_exact() {
    let make_scene = || {
        let mut sim = build_angular_sim(
            77,
            60,
            PhysicsConfig {
                gravity: Vec3::new(0.0, -9.81, 0.0),
                floor_y: Some(0.0),
                substeps: 4,
                ..PhysicsConfig::default()
            },
        );

        // Spinning kinematic turntable at origin.
        let table = sim.world.spawn();
        sim.world
            .insert(table, Transform::from_translation(Vec3::new(0.0, 0.1, 0.0)));
        sim.world
            .insert(table, RigidBody::kinematic().with_friction(0.8));
        sim.world.insert(
            table,
            AngularBody::new(Vec3::ONE).with_angular_velocity(Vec3::new(0.0, 2.5, 0.0)),
        );
        sim.world.insert(table, Collider::cuboid(1.5, 0.1, 1.5));

        // Free-falling off-center tumbling box onto the spinning turntable.
        let box_e = sim.world.spawn();
        let he = Vec3::new(0.18, 0.08, 0.12);
        sim.world.insert(
            box_e,
            Transform {
                translation: Vec3::new(0.45, 0.65, 0.1),
                rotation: normalize4(quat_from_axis_angle(
                    Vec3::new(1.0, 0.3, -0.5).normalize(),
                    0.4,
                )),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(
            box_e,
            RigidBody::dynamic(0.4)
                .with_restitution(0.25)
                .with_friction(0.75),
        );
        sim.world.insert(
            box_e,
            AngularBody::solid_box(0.4, he).with_angular_velocity(Vec3::new(1.2, -0.5, 2.0)),
        );
        sim.world.insert(box_e, Collider::cuboid(he.x, he.y, he.z));

        // Linear-only dynamic sphere coexisting in the same ANGULAR_PLUGIN world.
        let lin_e = sim.world.spawn();
        sim.world.insert(
            lin_e,
            Transform::from_translation(Vec3::new(-0.5, 0.8, 0.0)),
        );
        sim.world.insert(lin_e, RigidBody::dynamic(0.3));
        sim.world.insert(lin_e, Collider::sphere(0.15));

        (sim, table, box_e, lin_e)
    };

    let (mut sim_a, _table_a, box_a, _lin_a) = make_scene();
    for _ in 0..60 {
        sim_a.step().unwrap();
    }
    let snap60 = sim_a.try_snapshot().expect("snapshot at tick 60");
    for _ in 0..60 {
        sim_a.step().unwrap();
    }
    let hash_120_a = sim_a.hash().unwrap();
    let tf_120_a = tf_of(&sim_a, box_a);
    let rb_120_a = rb_of(&sim_a, box_a);
    let ang_120_a = ang_of(&sim_a, box_a);

    // Restore to tick 60 and re-step 60 ticks -> MUST be bit-for-bit identical!
    sim_a.restore(&snap60).expect("restore tick 60");
    for _ in 0..60 {
        sim_a.step().unwrap();
    }
    assert_eq!(sim_a.hash().unwrap(), hash_120_a);
    assert_eq!(tf_of(&sim_a, box_a), tf_120_a);
    assert_eq!(rb_of(&sim_a, box_a), rb_120_a);
    assert_eq!(ang_of(&sim_a, box_a), ang_120_a);

    // Independent fresh run produces identical tick-120 hash.
    let (mut sim_b, _, _, _) = make_scene();
    for _ in 0..120 {
        sim_b.step().unwrap();
    }
    assert_eq!(sim_b.hash().unwrap(), hash_120_a);
}

#[test]
fn fast_light_prop_grazing_impulse_preserves_linear_angular_parity() {
    // Regression for P1: a fast light sphere (`vx = 16.0 m/s`, where 0.5 * f32 ULP ≈ 9.54e-7 m/s)
    // grazing 16 identical static pads simultaneously in one substep. Each contact contributes
    // a tiny horizontal friction delta_vx ≈ -6e-7 m/s (< 0.5 f32 ULP); accumulating linear
    // velocity in f64 across PGS iterations preserves the sum and matches `I * delta_w == r × (m * delta_v)`.
    let mass = 0.012_f32;
    let radius = 0.01485_f32;
    let vx0 = 16.0_f32;
    let vy0 = -0.10_f32;
    let mu = 0.0001_f32; // total horizontal dv_x ≈ -mu * |vy0| = -1.0e-5 m/s across 16 contacts (~6.25e-7 each!)

    let mut sim = build_angular_sim(
        91,
        240,
        PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 1,
            solver_iterations: 16,
            baumgarte: 0.0,
            ..PhysicsConfig::default()
        },
    );

    let prop = sim.world.spawn();
    sim.world.insert(
        prop,
        Transform::from_translation(Vec3::new(0.0, radius, 0.0)),
    );
    sim.world.insert(
        prop,
        RigidBody::dynamic(mass)
            .with_velocity(Vec3::new(vx0, vy0, 0.0))
            .with_friction(mu)
            .with_damping(0.0),
    );
    let ang_spec = AngularBody::solid_sphere(mass, radius).with_angular_damping(0.0);
    let i_sphere = f64::from(ang_spec.inertia.z);
    sim.world.insert(prop, ang_spec);
    sim.world.insert(prop, Collider::sphere(radius));

    // Spawn 16 co-located static thin pads touching the sphere's bottom pole (`r = (0, -radius, 0)`),
    // splitting the total normal impulse across 16 contacts so each single-contact friction update
    // is smaller than 0.5 f32 ULP at 16.0 m/s.
    for _ in 0..16 {
        let pad = sim.world.spawn();
        sim.world.insert(
            pad,
            Transform::from_translation(Vec3::new(vx0 / 240.0, -0.05 + 0.0005, 0.0)),
        );
        sim.world
            .insert(pad, RigidBody::static_body().with_friction(mu));
        sim.world.insert(pad, Collider::cuboid(0.5, 0.05, 0.5));
    }

    sim.step().unwrap();

    let rb_after = rb_of(&sim, prop);
    let ang_after = ang_of(&sim, prop);
    let dv_x = f64::from(rb_after.velocity.x) - f64::from(vx0);
    let expected_dv_x = -f64::from(mu) * f64::from(vy0.abs()); // ≈ -1.0e-5 m/s

    // If vel had been quantized to f32 per contact, dv_x would collapse to 0.0!
    assert!(
        dv_x < -5.0e-6 && (dv_x - expected_dv_x).abs() < 2.5e-6,
        "sub-ULP grazing friction updates must accumulate in f64: dv_x={dv_x}, expected≈{expected_dv_x}"
    );
    // Exact rigid-body impulse parity at bottom pole r = (0, -radius, 0):
    // r × (m * dv_x, 0, 0) = (0, 0, +radius * m * dv_x) == (0, 0, I * omega_z)
    let j_from_lin = f64::from(mass) * dv_x;
    let j_from_ang = (i_sphere * f64::from(ang_after.angular_velocity.z)) / f64::from(radius);
    let rel_diff = (j_from_lin - j_from_ang).abs() / j_from_ang.abs();
    assert!(
        rel_diff < 0.25,
        "linear and angular grazing impulses diverged: j_lin={j_from_lin}, j_ang={j_from_ang}, rel={rel_diff}"
    );
}

#[test]
fn paused_static_and_duplicate_plugin_guards_behave_cleanly() {
    // 1. Paused (`dt == 0.0`) validates AngularBody and preserves queued torque & angular_impulse.
    let mut sim = build_angular_sim(95, 60, PhysicsConfig::default());
    sim.world
        .try_resource_mut::<scrim_core::Time>()
        .unwrap()
        .scale = 0.0;
    let e = sim.world.spawn();
    sim.world.insert(e, Transform::default());
    sim.world.insert(e, RigidBody::dynamic(1.0));
    let mut ang = AngularBody::new(Vec3::ONE);
    ang.apply_torque(Vec3::new(0.0, 2.0, 0.0));
    ang.apply_angular_impulse(Vec3::new(0.0, 0.0, 0.5));
    sim.world.insert(e, ang.clone());

    sim.step().expect("paused step succeeds");
    let ang_paused = ang_of(&sim, e);
    assert_eq!(ang_paused.torque, ang.torque);
    assert_eq!(ang_paused.angular_impulse, ang.angular_impulse);
    assert_eq!(ang_paused.angular_velocity, Vec3::ZERO);

    // Invalid AngularBody still fails loudly even while paused (`dt == 0.0`).
    sim.world
        .try_column_mut::<AngularBody>()
        .unwrap()
        .get_mut(e)
        .unwrap()
        .inertia = Vec3::ZERO;
    assert_eq!(
        sim.step().expect_err("paused bad inertia").code,
        "E-PHYSICS"
    );

    // 2. Static body with AngularBody preserves raw angular_velocity/torque/angular_impulse and stays unrotated.
    let mut sim_static = build_angular_sim(96, 60, PhysicsConfig::default());
    let s = sim_static.world.spawn();
    sim_static.world.insert(s, Transform::default());
    sim_static.world.insert(s, RigidBody::static_body());
    let mut s_ang = AngularBody::new(Vec3::ONE).with_angular_velocity(Vec3::new(1.0, 2.0, 3.0));
    s_ang.apply_torque(Vec3::new(4.0, 5.0, 6.0));
    s_ang.apply_angular_impulse(Vec3::new(7.0, 8.0, 9.0));
    sim_static.world.insert(s, s_ang.clone());
    sim_static.step().unwrap();
    assert_eq!(tf_of(&sim_static, s).rotation, Quat::IDENTITY);
    let s_after = ang_of(&sim_static, s);
    assert_eq!(s_after.angular_velocity, s_ang.angular_velocity);
    assert_eq!(s_after.torque, s_ang.torque);
    assert_eq!(s_after.angular_impulse, s_ang.angular_impulse);

    // 3. Registering both PLUGIN and ANGULAR_PLUGIN on one App fails loudly (duplicate physics::step).
    let mut dup_app = App::new();
    dup_app.plugin(&scrim_physics::PLUGIN);
    dup_app.plugin(&ANGULAR_PLUGIN);
    assert!(
        dup_app.build(&Config::default()).is_err(),
        "registering both PLUGIN and ANGULAR_PLUGIN must fail loudly"
    );
}
