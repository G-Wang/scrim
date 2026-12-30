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

#[test]
fn issue_277_stationary_level_shapes_have_zero_spin_on_analytic_floor() {
    use scrim_math::spatial::{
        quat_from_rotation_x, quat_from_rotation_y, quat_from_rotation_z, quat_mul,
    };
    use scrim_physics::{WorldShape, collide_shape_floor};

    // 1. Exact #277 reproducer matrix: thin box and cube on analytic floor vs static cuboid
    // across substeps {2, 4, 8, 16} at 30 Hz (skip 300 ticks, measure next 300 ticks).
    for (steps, plane, wide) in [
        (4, false, false),
        (4, true, false),
        (4, false, true),
        (4, true, true),
        (2, true, false),
        (8, true, false),
        (16, true, false),
    ] {
        let cfg = PhysicsConfig {
            substeps: steps,
            floor_y: if plane { Some(0.0) } else { None },
            ..PhysicsConfig::default()
        };
        let mut sim = build_angular_sim(277, 30, cfg);
        if !plane {
            let g = sim.world.spawn();
            sim.world
                .insert(g, Transform::from_translation(Vec3::new(0.0, -0.5, 0.0)));
            sim.world.insert(g, Collider::cuboid(5.0, 0.5, 5.0));
            sim.world.insert(g, RigidBody::static_body());
        }
        let h = if wide {
            Vec3::splat(0.14)
        } else {
            Vec3::new(0.17, 0.025, 0.04)
        };
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(Vec3::Y * h.y));
        sim.world.insert(e, Collider::cuboid(h.x, h.y, h.z));
        sim.world.insert(e, RigidBody::dynamic(0.4));
        sim.world.insert(e, AngularBody::solid_box(0.4, h));

        sim.steps(300).expect("warmup 300 ticks");
        let mut lateral = 0.0_f32;
        let mut peak_spin = 0.0_f32;
        let mut mean_spin = 0.0_f32;
        let mut peak_speed = 0.0_f32;
        for _ in 0..300 {
            sim.step().expect("measure tick");
            let q = tf_of(&sim, e).translation;
            let w = ang_of(&sim, e).angular_velocity.length();
            let v = rb_of(&sim, e).velocity.length();
            lateral = dmath::max(lateral, (q.x * q.x + q.z * q.z).sqrt());
            mean_spin += w / 300.0;
            peak_spin = dmath::max(peak_spin, w);
            peak_speed = dmath::max(peak_speed, v);
        }
        assert_eq!(
            peak_spin, 0.0,
            "substeps={steps} plane={plane} cube={wide}: expected zero spin, got mean={mean_spin} max={peak_spin} lateral={lateral} peak_speed={peak_speed}"
        );
        assert_eq!(
            lateral, 0.0,
            "substeps={steps} plane={plane} cube={wide}: expected zero lateral drift, got {lateral}"
        );
        assert_eq!(
            peak_speed, 0.0,
            "substeps={steps} plane={plane} cube={wide}: expected zero linear speed, got {peak_speed}"
        );
    }

    // 2. Yaw-rotated (37°), 90°-rolled, 90°-pitched, and 180°-flipped boxes (where f32 cos(pi/2) = -4.37e-8 != 0)
    // must remain dead still on the analytic floor with zero inverted-pendulum drift over 20 s (600 ticks).
    let box_he = Vec3::new(0.17, 0.025, 0.04);
    let box_cases = [
        (
            "yaw_37",
            normalize4(quat_from_rotation_y(0.645_771_8)),
            box_he.y,
        ),
        (
            "roll_90",
            normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2)),
            box_he.x,
        ),
        (
            "pitch_90",
            normalize4(quat_from_rotation_x(std::f32::consts::FRAC_PI_2)),
            box_he.z,
        ),
        (
            "flip_180",
            normalize4(quat_from_rotation_x(std::f32::consts::PI)),
            box_he.y,
        ),
    ];
    for (label, rot, rest_y) in box_cases {
        let mut sim = build_angular_sim(
            278,
            30,
            PhysicsConfig {
                substeps: 4,
                floor_y: Some(0.0),
                ..PhysicsConfig::default()
            },
        );
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform {
                translation: Vec3::new(0.5, rest_y, -0.3),
                rotation: rot,
                scale: Vec3::ONE,
            },
        );
        sim.world
            .insert(e, Collider::cuboid(box_he.x, box_he.y, box_he.z));
        sim.world.insert(e, RigidBody::dynamic(0.4));
        sim.world.insert(e, AngularBody::solid_box(0.4, box_he));

        sim.steps(600).expect("600 ticks stationary rotated box");
        let ang = ang_of(&sim, e);
        let tf = tf_of(&sim, e);
        assert_eq!(
            ang.angular_velocity,
            Vec3::ZERO,
            "{label}: rotated level box developed spin {:?}",
            ang.angular_velocity
        );
        assert!(
            (tf.translation.x - 0.5).abs() == 0.0 && (tf.translation.z + 0.3).abs() == 0.0,
            "{label}: rotated level box drifted laterally to {:?}",
            tf.translation
        );
    }

    // 3. Horizontal resting Capsule (axis-aligned & yawed), upright (0° & 180°) and sideways
    // horizontal (90° & yawed) Cylinder must all stay dead still with zero lateral drift over 600 ticks.
    {
        let mut sim = build_angular_sim(
            279,
            30,
            PhysicsConfig {
                substeps: 4,
                floor_y: Some(0.0),
                ..PhysicsConfig::default()
            },
        );
        let cap_r = 0.05_f32;
        let cap_hh = 0.2_f32;
        let yaw_37 = normalize4(quat_from_rotation_y(0.645_771_8));
        let roll_90 = normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2));

        let cap = sim.world.spawn();
        sim.world.insert(
            cap,
            Transform {
                translation: Vec3::new(-4.0, cap_r, 0.25),
                rotation: roll_90,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(cap, Collider::capsule(cap_r, cap_hh));
        sim.world.insert(cap, RigidBody::dynamic(0.5));
        sim.world
            .insert(cap, AngularBody::solid_cylinder_y(0.5, cap_r, cap_hh));

        let cap_yaw = sim.world.spawn();
        sim.world.insert(
            cap_yaw,
            Transform {
                translation: Vec3::new(-2.0, cap_r, -0.5),
                rotation: normalize4(quat_mul(yaw_37, roll_90)),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(cap_yaw, Collider::capsule(cap_r, cap_hh));
        sim.world.insert(cap_yaw, RigidBody::dynamic(0.5));
        sim.world
            .insert(cap_yaw, AngularBody::solid_cylinder_y(0.5, cap_r, cap_hh));

        let cyl_r = 0.08_f32;
        let cyl_hh = 0.12_f32;
        let cyl_up_0 = sim.world.spawn();
        sim.world.insert(
            cyl_up_0,
            Transform {
                translation: Vec3::new(0.0, cyl_hh, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        sim.world
            .insert(cyl_up_0, Collider::cylinder(cyl_r, cyl_hh));
        sim.world.insert(cyl_up_0, RigidBody::dynamic(0.5));
        sim.world
            .insert(cyl_up_0, AngularBody::solid_cylinder_y(0.5, cyl_r, cyl_hh));

        let cyl_up_180 = sim.world.spawn();
        sim.world.insert(
            cyl_up_180,
            Transform {
                translation: Vec3::new(2.0, cyl_hh, 0.3),
                rotation: normalize4(quat_from_rotation_x(std::f32::consts::PI)),
                scale: Vec3::ONE,
            },
        );
        sim.world
            .insert(cyl_up_180, Collider::cylinder(cyl_r, cyl_hh));
        sim.world.insert(cyl_up_180, RigidBody::dynamic(0.5));
        sim.world.insert(
            cyl_up_180,
            AngularBody::solid_cylinder_y(0.5, cyl_r, cyl_hh),
        );

        let cyl_side = sim.world.spawn();
        sim.world.insert(
            cyl_side,
            Transform {
                translation: Vec3::new(4.0, cyl_r, -0.2),
                rotation: roll_90,
                scale: Vec3::ONE,
            },
        );
        sim.world
            .insert(cyl_side, Collider::cylinder(cyl_r, cyl_hh));
        sim.world.insert(cyl_side, RigidBody::dynamic(0.5));
        sim.world
            .insert(cyl_side, AngularBody::solid_cylinder_y(0.5, cyl_r, cyl_hh));

        let cyl_side_yaw = sim.world.spawn();
        sim.world.insert(
            cyl_side_yaw,
            Transform {
                translation: Vec3::new(6.0, cyl_r, 0.4),
                rotation: normalize4(quat_mul(yaw_37, roll_90)),
                scale: Vec3::ONE,
            },
        );
        sim.world
            .insert(cyl_side_yaw, Collider::cylinder(cyl_r, cyl_hh));
        sim.world.insert(cyl_side_yaw, RigidBody::dynamic(0.5));
        sim.world.insert(
            cyl_side_yaw,
            AngularBody::solid_cylinder_y(0.5, cyl_r, cyl_hh),
        );

        sim.steps(600).expect("600 ticks capsules & cylinders");
        for (label, ent, exp_x, exp_z) in [
            ("cap_90", cap, -4.0_f32, 0.25_f32),
            ("cap_yaw_90", cap_yaw, -2.0, -0.5),
            ("cyl_up_0", cyl_up_0, 0.0, 0.0),
            ("cyl_up_180", cyl_up_180, 2.0, 0.3),
            ("cyl_side_90", cyl_side, 4.0, -0.2),
            ("cyl_side_yaw_90", cyl_side_yaw, 6.0, 0.4),
        ] {
            assert_eq!(
                ang_of(&sim, ent).angular_velocity,
                Vec3::ZERO,
                "{label}: developed spin {:?}",
                ang_of(&sim, ent).angular_velocity
            );
            let pos = tf_of(&sim, ent).translation;
            assert!(
                (pos.x - exp_x).abs() == 0.0 && (pos.z - exp_z).abs() == 0.0,
                "{label}: drifted laterally from ({exp_x}, {exp_z}) to {pos:?}"
            );
        }
    }

    // 4. Capsule `(a, b)` swap symmetry and scale-safe non-flat thresholds.
    let cap_a = WorldShape::Capsule {
        a: Vec3::new(-0.3, 0.1, 0.2),
        b: Vec3::new(0.7, 0.1, -0.4),
        radius: 0.05,
    };
    let cap_b = WorldShape::Capsule {
        a: Vec3::new(0.7, 0.1, -0.4),
        b: Vec3::new(-0.3, 0.1, 0.2),
        radius: 0.05,
    };
    assert_eq!(cap_a.lowest_point(), cap_b.lowest_point());
    assert!(
        (cap_a.lowest_point() - Vec3::new(0.2, 0.05, -0.1)).length() < 1e-6,
        "got {:?}",
        cap_a.lowest_point()
    );

    // Tiny capsule (5e-5 m) tilted 45° must NOT be classified as flat.
    let tiny_cap = WorldShape::Capsule {
        a: Vec3::new(0.0, 0.0, 0.0),
        b: Vec3::new(3.5e-5, 3.5e-5, 0.0),
        radius: 1e-5,
    };
    assert_eq!(tiny_cap.lowest_point().x, 0.0);

    // Huge capsule (100 m) tilted 0.0005 rad (5 cm drop) must NOT be classified as flat.
    let huge_cap = WorldShape::Capsule {
        a: Vec3::new(-50.0, 1.0, 0.0),
        b: Vec3::new(50.0, 1.05, 0.0),
        radius: 0.5,
    };
    assert_eq!(huge_cap.lowest_point().x, -50.0);

    // 5. Bit-exact `lowest_point().y == aabb().min.y` parity and `-0.0` (x, z) canonicalization
    // across all shapes and orientations (including upright_flat Cylinder, non-flat Capsule, and min_y == -0.0).
    let parity_shapes = [
        WorldShape::Sphere {
            center: Vec3::new(-0.0, 0.3, -0.0),
            radius: 0.3,
        },
        WorldShape::Box {
            center: Vec3::new(-0.0, 0.025, -0.0),
            half_extents: Vec3::new(0.17, 0.025, 0.04),
            rotation: Quat::IDENTITY,
        },
        WorldShape::Box {
            center: Vec3::new(1.0, 0.2, -0.5),
            half_extents: Vec3::new(0.17, 0.025, 0.04),
            rotation: normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2)),
        },
        WorldShape::Box {
            center: Vec3::new(1.0, 0.2, -0.5),
            half_extents: Vec3::new(0.17, 0.025, 0.04),
            rotation: normalize4(quat_from_axis_angle(
                Vec3::new(1.0, 2.0, -0.5).normalize(),
                0.73,
            )),
        },
        WorldShape::Capsule {
            a: Vec3::new(-0.3, 0.1, 0.2),
            b: Vec3::new(0.7, 0.10002, -0.4),
            radius: 0.05,
        },
        WorldShape::Capsule {
            a: Vec3::new(-0.0, 0.05, -0.0),
            b: Vec3::new(0.5, 0.85, 0.3),
            radius: 0.05,
        },
        WorldShape::Cylinder {
            center: Vec3::new(-0.0, 0.12, -0.0),
            half_height: 0.12,
            radius: 0.08,
            rotation: Quat::IDENTITY,
        },
        WorldShape::Cylinder {
            center: Vec3::new(0.4, 0.1, -0.8),
            half_height: 0.12,
            radius: 0.08,
            rotation: normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2)),
        },
        WorldShape::Cylinder {
            center: Vec3::new(0.4, 0.1, -0.8),
            half_height: 0.12,
            radius: 0.08,
            rotation: normalize4(quat_from_axis_angle(
                Vec3::new(0.3, -0.7, 1.0).normalize(),
                0.42,
            )),
        },
    ];
    for (idx, s) in parity_shapes.iter().enumerate() {
        let lp = s.lowest_point();
        assert_eq!(
            lp.y.to_bits(),
            s.aabb().min.y.to_bits(),
            "shape {idx}: lowest_point().y must match aabb().min.y bit-for-bit"
        );
        assert_ne!(
            lp.x.to_bits(),
            (-0.0_f32).to_bits(),
            "shape {idx}: lowest_point().x must canonicalize -0.0"
        );
        assert_ne!(
            lp.z.to_bits(),
            (-0.0_f32).to_bits(),
            "shape {idx}: lowest_point().z must canonicalize -0.0"
        );
    }

    // 6. Scale-safe Box & Cylinder thresholds: tiny shapes tilted sharply and large shapes tilted
    // shallowly must retain exact corner/rim lever arms (NOT flattened), while small-tilt
    // upright_flat / sideways_flat cylinders stay centered.
    let tiny_box_off45 = WorldShape::Box {
        center: Vec3::ZERO,
        half_extents: Vec3::splat(2.5e-5),
        rotation: normalize4(quat_from_rotation_z(0.5)),
    };
    assert_eq!(
        tiny_box_off45.lowest_point().y.to_bits(),
        tiny_box_off45.aabb().min.y.to_bits()
    );
    assert!(
        tiny_box_off45.lowest_point().x < -5.0e-6,
        "tiny 0.5 rad cube must retain corner lever arm, got {:?}",
        tiny_box_off45.lowest_point()
    );
    let tiny_box_asym = WorldShape::Box {
        center: Vec3::ZERO,
        half_extents: Vec3::new(4.0e-5, 1.0e-5, 2.0e-5),
        rotation: normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_4)),
    };
    assert!(
        tiny_box_asym.lowest_point().x.abs() > 1.5e-5,
        "tiny 45° rectangular box must retain corner lever arm, got {:?}",
        tiny_box_asym.lowest_point()
    );
    let huge_slab = WorldShape::Box {
        center: Vec3::ZERO,
        half_extents: Vec3::new(50.0, 0.5, 50.0),
        rotation: normalize4(quat_from_rotation_z(0.0005)),
    };
    assert!(
        huge_slab.lowest_point().x < -49.0,
        "100 m slab tilted 0.0005 rad (5 cm drop) must retain corner contact, got {:?}",
        huge_slab.lowest_point()
    );

    // Cylinder scale-safety & large-radius near-vertical rim regression (P1 #1: no 1e-7 cliff or sign flip!).
    let tiny_cyl = WorldShape::Cylinder {
        center: Vec3::ZERO,
        half_height: 2.5e-5,
        radius: 2.5e-5,
        rotation: normalize4(quat_from_rotation_z(0.5)),
    };
    assert!(
        tiny_cyl.lowest_point().x < -5.0e-6,
        "tiny tilted cylinder must retain rim lever arm, got {:?}",
        tiny_cyl.lowest_point()
    );
    let wide_cyl = WorldShape::Cylinder {
        center: Vec3::ZERO,
        half_height: 0.5,
        radius: 50.0,
        rotation: normalize4(quat_from_rotation_z(5.0e-4)),
    };
    assert!(
        wide_cyl.lowest_point().x < -49.0,
        "wide cylinder tilted 5e-4 rad (5 cm drop) must retain rim lever arm, got {:?}",
        wide_cyl.lowest_point()
    );
    let long_side_cyl = WorldShape::Cylinder {
        center: Vec3::ZERO,
        half_height: 50.0,
        radius: 0.5,
        rotation: normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2 + 5.0e-4)),
    };
    assert!(
        long_side_cyl.lowest_point().x < -49.0,
        "long sideways cylinder tilted 5e-4 rad (5 cm drop) must retain end-rim lever arm, got {:?}",
        long_side_cyl.lowest_point()
    );
    let giant_cyl_5e8 = WorldShape::Cylinder {
        center: Vec3::ZERO,
        half_height: 1.0,
        radius: 10_000.0,
        rotation: normalize4(quat_from_rotation_z(5.0e-8)),
    };
    assert!(
        giant_cyl_5e8.lowest_point().x < -9_999.0,
        "10 km cylinder tilted 5e-8 rad (~0.5 mm drop) must keep exact rim lever arm, got {:?}",
        giant_cyl_5e8.lowest_point()
    );
    assert_eq!(
        giant_cyl_5e8.lowest_point().y.to_bits(),
        giant_cyl_5e8.aabb().min.y.to_bits()
    );
    let km_cyl_8e8 = WorldShape::Cylinder {
        center: Vec3::ZERO,
        half_height: 1.0,
        radius: 1_000.0,
        rotation: normalize4(quat_from_rotation_z(8.0e-8)),
    };
    assert!(
        km_cyl_8e8.lowest_point().x < -999.0,
        "1 km cylinder tilted 8e-8 rad must keep exact rim lever arm, got {:?}",
        km_cyl_8e8.lowest_point()
    );
    // Tiny-angle (5e-9 rad) cancellation-free AABB + lowest_point check.
    let giant_cyl_5e9 = WorldShape::Cylinder {
        center: Vec3::ZERO,
        half_height: 1.0,
        radius: 10_000.0,
        rotation: normalize4(quat_from_rotation_z(5.0e-9)),
    };
    assert_eq!(
        giant_cyl_5e9.lowest_point().y.to_bits(),
        giant_cyl_5e9.aabb().min.y.to_bits()
    );
    assert!(
        giant_cyl_5e9.lowest_point().y < -1.00004,
        "5e-9 rad tilt on 10 km cylinder must not cancel sin(tilt) to 0, got {:?}",
        giant_cyl_5e9.lowest_point()
    );
    // Non-zero tiny-tilt upright_flat and sideways_flat cylinders stay exactly centered under COM.
    let upright_tiny_tilt = WorldShape::Cylinder {
        center: Vec3::new(1.2, 0.12, -0.7),
        half_height: 0.12,
        radius: 0.08,
        rotation: normalize4(quat_from_rotation_z(2.0e-4)),
    };
    assert_eq!(upright_tiny_tilt.lowest_point().x, 1.2);
    assert_eq!(upright_tiny_tilt.lowest_point().z, -0.7);
    let sideways_tiny_tilt = WorldShape::Cylinder {
        center: Vec3::new(1.2, 0.08, -0.7),
        half_height: 0.12,
        radius: 0.08,
        rotation: normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2 + 2.0e-4)),
    };
    assert_eq!(sideways_tiny_tilt.lowest_point().x, 1.2);
    assert_eq!(sideways_tiny_tilt.lowest_point().z, -0.7);

    // 7. Overhanging slender shapes inside the flat angle tolerance (including large coordinates
    // and dual-axis / single-axis clamping) must clamp to their edge/rim with exact lever arm.
    let needle_box = WorldShape::Box {
        center: Vec3::new(0.0, 10.0, 0.0),
        half_extents: Vec3::new(0.001, 10.0, 0.001),
        rotation: normalize4(quat_from_rotation_z(5.0e-4)),
    };
    assert!(
        needle_box.lowest_point().x > 3.0e-3,
        "overhanging needle box must clamp to edge with outward lever arm, got {:?}",
        needle_box.lowest_point()
    );
    // Large-coordinate local-offset grouping regression: center.x = 10_000.0 preserves accurate
    // +0.004 m lever arm without pre-cancellation against center.
    let needle_box_far = WorldShape::Box {
        center: Vec3::new(10_000.0, 10.0, 0.0),
        half_extents: Vec3::new(0.001, 10.0, 0.001),
        rotation: normalize4(quat_from_rotation_z(5.0e-4)),
    };
    let far_dx = needle_box_far.lowest_point().x - 10_000.0;
    assert!(
        (far_dx - 0.004).abs() < 1.0e-3,
        "large-coord overhanging needle box lever arm must stay accurate, got dx={far_dx}"
    );
    let needle_cyl = WorldShape::Cylinder {
        center: Vec3::new(0.0, 10.0, 0.0),
        half_height: 10.0,
        radius: 0.001,
        rotation: normalize4(quat_from_rotation_z(5.0e-4)),
    };
    assert!(
        needle_cyl.lowest_point().x > 3.0e-3,
        "overhanging needle cylinder must clamp to rim with outward lever arm, got {:?}",
        needle_cyl.lowest_point()
    );
    let giant_needle_cyl = WorldShape::Cylinder {
        center: Vec3::new(0.0, 10_000.0, 0.0),
        half_height: 10_000.0,
        radius: 1.0e-4,
        rotation: normalize4(quat_from_rotation_z(5.0e-8)),
    };
    assert!(
        giant_needle_cyl.lowest_point().x > 3.0e-4,
        "overhanging 10 km needle cylinder at 5e-8 rad must keep outward lever arm, got {:?}",
        giant_needle_cyl.lowest_point()
    );
    let razor_disk = WorldShape::Cylinder {
        center: Vec3::new(0.0, 1.0, 0.0),
        half_height: 1.0e-4,
        radius: 1.0,
        rotation: normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2 + 5.0e-4)),
    };
    assert!(
        razor_disk.lowest_point().x > 3.0e-4,
        "overhanging razor-thin sideways disk must clamp to end rim with outward lever arm, got {:?}",
        razor_disk.lowest_point()
    );

    // Dual-axis tiny-tilt Box (`flat_count == 2`): centered when inside face, and single-axis
    // clamped when overhanging only along X while staying centered along Z.
    let dual_rot = normalize4(quat_mul(
        quat_from_rotation_x(3.0e-4),
        quat_from_rotation_z(4.0e-4),
    ));
    let dual_centered = WorldShape::Box {
        center: Vec3::new(2.0, 0.5, -1.5),
        half_extents: Vec3::new(0.05, 0.05, 0.05),
        rotation: dual_rot,
    };
    assert_eq!(dual_centered.lowest_point().x, 2.0);
    assert_eq!(dual_centered.lowest_point().z, -1.5);
    let dual_single_clamped = WorldShape::Box {
        center: Vec3::new(0.0, 10.0, 0.0),
        half_extents: Vec3::new(0.001, 10.0, 0.05),
        rotation: dual_rot,
    };
    let dsc_lp = dual_single_clamped.lowest_point();
    assert!(
        dsc_lp.x > 2.0e-3,
        "single-axis clamped box must retain outward tipping arm on X, got {dsc_lp:?}"
    );
    assert!(
        dsc_lp.z.abs() < 1.0e-4,
        "single-axis clamped box must stay centered on unclamped Z axis, got {dsc_lp:?}"
    );

    // 8. Flush-edge 45° rectangular box (`flat_count == 1`): exact 45° around X, 90°-yawed,
    // plus slight tilt (`5e-4 rad`) along the flush edge axis `au` (both centered and overhanging).
    let edge_rot = normalize4(quat_from_rotation_x(std::f32::consts::FRAC_PI_4));
    let edge_box = WorldShape::Box {
        center: Vec3::new(0.0, 0.14, 0.0),
        half_extents: Vec3::new(0.2, 0.05, 0.15),
        rotation: edge_rot,
    };
    let edge_lp = edge_box.lowest_point();
    assert!(
        edge_lp.x.abs() < 1e-6,
        "flush edge must have zero X lever arm, got {edge_lp:?}"
    );
    assert!(
        edge_lp.z.abs() > 0.06,
        "flush edge on asymmetric box must keep real Z tipping lever arm, got {edge_lp:?}"
    );
    let edge_floor = collide_shape_floor(edge_box, 0.0).expect("flush edge hits floor");
    assert!(edge_floor.point.x.abs() < 1e-6 && edge_floor.point.z.abs() > 0.06);

    // 90°-yawed flush-edge box: flush edge now lies along Z, tipping arm along X.
    let edge_rot_yaw90 = normalize4(quat_mul(
        quat_from_rotation_y(std::f32::consts::FRAC_PI_2),
        edge_rot,
    ));
    let edge_box_yaw90 = WorldShape::Box {
        center: Vec3::new(0.0, 0.14, 0.0),
        half_extents: Vec3::new(0.2, 0.05, 0.15),
        rotation: edge_rot_yaw90,
    };
    let edge_yaw_lp = edge_box_yaw90.lowest_point();
    assert!(
        edge_yaw_lp.z.abs() < 1e-6,
        "90°-yawed flush edge must have zero Z lever arm, got {edge_yaw_lp:?}"
    );
    assert!(
        edge_yaw_lp.x.abs() > 0.06,
        "90°-yawed flush edge must keep real X tipping lever arm, got {edge_yaw_lp:?}"
    );

    // `flat_count == 1` with slight 5e-4 rad tilt along the flush axis `au`:
    // centered when `|raw_u| <= ext[u]`, and clamped with real outward lever arm when overhanging.
    let edge_slight_rot = normalize4(quat_mul(quat_from_rotation_z(5.0e-4), edge_rot));
    let edge_slight_centered = WorldShape::Box {
        center: Vec3::ZERO,
        half_extents: Vec3::new(0.08, 0.05, 0.15),
        rotation: edge_slight_rot,
    };
    assert!(
        edge_slight_centered.lowest_point().x.abs() < 1e-6,
        "slightly tilted flush edge inside extent must cancel X lever arm, got {:?}",
        edge_slight_centered.lowest_point()
    );
    let edge_slight_overhang = WorldShape::Box {
        center: Vec3::ZERO,
        half_extents: Vec3::new(0.0005, 5.0, 5.0),
        rotation: edge_slight_rot,
    };
    assert!(
        edge_slight_overhang.lowest_point().x > 2.5e-3,
        "overhanging slightly tilted flush edge must clamp with outward X lever arm, got {:?}",
        edge_slight_overhang.lowest_point()
    );
}

#[test]
fn issue_277_tilted_shapes_keep_real_torque_and_settle_calmly_on_analytic_floor() {
    use scrim_math::spatial::quat_from_rotation_z;

    // 1. Genuinely tilted boxes (1° and 15°) retain corner lever arms and receive real
    // restoring gravity torque (negative omega.z for positive tilt around +Z).
    // Sample at 240 Hz (1 tick = 4.17 ms) so the 1° thin box (|alpha_z| ≈ 170 rad/s^2)
    // is measured strictly before slamming past level (~14 ms) onto its opposite corner.
    let he = Vec3::new(0.17, 0.025, 0.04);
    for tilt_deg in [1.0_f32, 15.0_f32] {
        let tilt = tilt_deg.to_radians();
        let rot = normalize4(quat_from_rotation_z(tilt));
        let start_y = he.x * dmath::sin(tilt) + he.y * dmath::cos(tilt);
        let mut sim = build_angular_sim(
            280,
            240,
            PhysicsConfig {
                substeps: 4,
                floor_y: Some(0.0),
                ..PhysicsConfig::default()
            },
        );
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform {
                translation: Vec3::new(0.0, start_y, 0.0),
                rotation: rot,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(e, Collider::cuboid(he.x, he.y, he.z));
        sim.world
            .insert(e, RigidBody::dynamic(0.4).with_restitution(0.0));
        sim.world.insert(e, AngularBody::solid_box(0.4, he));

        sim.step().expect("initial tilted tick");
        let w = ang_of(&sim, e).angular_velocity;
        assert!(
            w.z < -0.1,
            "tilt={tilt_deg}° box must receive real restoring torque (omega.z < -0.1), got {w:?}"
        );
        assert!(
            w.x.abs() < 1e-5 && w.y.abs() < 1e-5,
            "tilt={tilt_deg}° box should have zero off-axis spurious wobble, got {w:?}"
        );
    }

    // 2. Genuinely tilted cylinder (15°) retains rim lever arm and develops real restoring torque.
    {
        let r = 0.08_f32;
        let hh = 0.02_f32;
        let tilt = 15.0_f32.to_radians();
        let rot = normalize4(quat_from_rotation_z(tilt));
        let start_y = hh * dmath::cos(tilt) + r * dmath::sin(tilt);
        let mut sim = build_angular_sim(
            281,
            60,
            PhysicsConfig {
                substeps: 4,
                floor_y: Some(0.0),
                ..PhysicsConfig::default()
            },
        );
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform {
                translation: Vec3::new(0.0, start_y, 0.0),
                rotation: rot,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(e, Collider::cylinder(r, hh));
        sim.world
            .insert(e, RigidBody::dynamic(0.4).with_restitution(0.0));
        sim.world
            .insert(e, AngularBody::solid_cylinder_y(0.4, r, hh));

        sim.steps(3).expect("tilted cylinder ticks");
        let w = ang_of(&sim, e).angular_velocity;
        assert!(
            w.z < -0.1,
            "15°-tilted cylinder must receive real restoring torque (omega.z < -0.1), got {w:?}"
        );
    }

    // 3. Dropped level boxes (0° and 90°-rolled), horizontal capsule, and upright/sideways
    // cylinders all land and rest on the analytic floor with exact zero spin.
    for (label, rot) in [
        ("drop_box_0", Quat::IDENTITY),
        (
            "drop_box_roll_90",
            normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2)),
        ),
    ] {
        let mut sim = build_angular_sim(
            282,
            60,
            PhysicsConfig {
                substeps: 4,
                floor_y: Some(0.0),
                ..PhysicsConfig::default()
            },
        );
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform {
                translation: Vec3::new(0.0, 0.35, 0.0),
                rotation: rot,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(e, Collider::cuboid(he.x, he.y, he.z));
        sim.world.insert(
            e,
            RigidBody::dynamic(0.4)
                .with_restitution(0.2)
                .with_friction(0.6),
        );
        sim.world.insert(e, AngularBody::solid_box(0.4, he));

        sim.steps(180).expect("drop and settle box 3 seconds");
        assert_eq!(
            ang_of(&sim, e).angular_velocity,
            Vec3::ZERO,
            "{label}: level dropped box must acquire zero spin upon impact and rest"
        );
    }
    {
        let mut sim = build_angular_sim(
            284,
            60,
            PhysicsConfig {
                substeps: 4,
                floor_y: Some(0.0),
                ..PhysicsConfig::default()
            },
        );
        let roll_90 = normalize4(quat_from_rotation_z(std::f32::consts::FRAC_PI_2));
        let cap = sim.world.spawn();
        sim.world.insert(
            cap,
            Transform {
                translation: Vec3::new(-1.5, 0.35, 0.0),
                rotation: roll_90,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(cap, Collider::capsule(0.05, 0.2));
        sim.world
            .insert(cap, RigidBody::dynamic(0.5).with_restitution(0.2));
        sim.world
            .insert(cap, AngularBody::solid_cylinder_y(0.5, 0.05, 0.2));

        let cyl_up = sim.world.spawn();
        sim.world.insert(
            cyl_up,
            Transform {
                translation: Vec3::new(0.0, 0.35, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(cyl_up, Collider::cylinder(0.08, 0.12));
        sim.world
            .insert(cyl_up, RigidBody::dynamic(0.5).with_restitution(0.2));
        sim.world
            .insert(cyl_up, AngularBody::solid_cylinder_y(0.5, 0.08, 0.12));

        let cyl_side = sim.world.spawn();
        sim.world.insert(
            cyl_side,
            Transform {
                translation: Vec3::new(1.5, 0.35, 0.0),
                rotation: roll_90,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(cyl_side, Collider::cylinder(0.08, 0.12));
        sim.world
            .insert(cyl_side, RigidBody::dynamic(0.5).with_restitution(0.2));
        sim.world
            .insert(cyl_side, AngularBody::solid_cylinder_y(0.5, 0.08, 0.12));

        sim.steps(180)
            .expect("drop and settle capsule & cylinders 3 seconds");
        assert_eq!(ang_of(&sim, cap).angular_velocity, Vec3::ZERO);
        assert_eq!(ang_of(&sim, cyl_up).angular_velocity, Vec3::ZERO);
        assert_eq!(ang_of(&sim, cyl_side).angular_velocity, Vec3::ZERO);
    }

    // 4. Dropped 10°-tilted box levels out onto the analytic floor at least as calmly as on a
    // wide static cuboid (no regression against box-vs-box face contact).
    let mut plane_peak = 0.0_f32;
    let mut cuboid_peak = 0.0_f32;
    for plane in [false, true] {
        let tilt = 10.0_f32.to_radians();
        let rot = normalize4(quat_from_rotation_z(tilt));
        let mut sim = build_angular_sim(
            283,
            60,
            PhysicsConfig {
                substeps: 4,
                floor_y: if plane { Some(0.0) } else { None },
                ..PhysicsConfig::default()
            },
        );
        if !plane {
            let g = sim.world.spawn();
            sim.world
                .insert(g, Transform::from_translation(Vec3::new(0.0, -0.5, 0.0)));
            sim.world.insert(g, Collider::cuboid(5.0, 0.5, 5.0));
            sim.world.insert(g, RigidBody::static_body());
        }
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform {
                translation: Vec3::new(0.0, 0.15, 0.0),
                rotation: rot,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(e, Collider::cuboid(he.x, he.y, he.z));
        sim.world.insert(
            e,
            RigidBody::dynamic(0.4)
                .with_restitution(0.0)
                .with_friction(0.6)
                .with_damping(0.2),
        );
        sim.world
            .insert(e, AngularBody::solid_box(0.4, he).with_angular_damping(2.0));

        sim.steps(240).expect("settle 4 seconds");
        let mut peak_spin = 0.0_f32;
        for _ in 0..60 {
            sim.step().expect("post-settle tick");
            peak_spin = dmath::max(peak_spin, ang_of(&sim, e).angular_velocity.length());
        }
        let final_rot = tf_of(&sim, e).rotation;
        assert!(
            final_rot.z.abs() < 0.01,
            "plane={plane}: dropped 10° box should level out, got rot={final_rot:?}"
        );
        if plane {
            plane_peak = peak_spin;
        } else {
            cuboid_peak = peak_spin;
        }
    }
    assert!(
        plane_peak <= cuboid_peak + 0.05,
        "analytic floor post-settle spin ({plane_peak}) should not exceed static cuboid ({cuboid_peak})"
    );
}
