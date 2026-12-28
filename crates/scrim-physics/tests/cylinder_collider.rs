//! Integration tests for flat-ended [`ShapeKind::Cylinder`] (and thin-disk)
//! narrowphase, raycasting, tight AABBs, validation, and 6-DOF coin/prop dynamics.

use scrim_core::glam::{Quat, Vec3};
use scrim_core::{App, Config, Entity, Sim, Transform};
use scrim_math::spatial;
use scrim_physics::{
    ANGULAR_PLUGIN, AngularBody, Collider, MIN_CYLINDER_HALF_HEIGHT, PhysicsConfig, RigidBody,
    ShapeKind, WorldShape, collide_capsule_cylinder, collide_cylinder_box,
    collide_cylinder_cylinder, collide_shape_floor, collide_shapes, collide_sphere_cylinder,
    ray_cylinder, raycast_world,
};

fn tf_of(sim: &Sim, e: Entity) -> Transform {
    sim.world
        .try_column::<Transform>()
        .expect("Transform column")
        .get(e)
        .expect("Transform")
        .clone()
}

fn rb_of(sim: &Sim, e: Entity) -> RigidBody {
    sim.world
        .try_column::<RigidBody>()
        .expect("RigidBody column")
        .get(e)
        .expect("RigidBody")
        .clone()
}

fn ang_of(sim: &Sim, e: Entity) -> AngularBody {
    sim.world
        .try_column::<AngularBody>()
        .expect("AngularBody column")
        .get(e)
        .expect("AngularBody")
        .clone()
}

fn step_n(sim: &mut Sim, n: usize) {
    for _ in 0..n {
        sim.step().expect("sim.step");
    }
}

fn build_6dof_sim(hz: u32, cfg: PhysicsConfig) -> Sim {
    let mut app = App::new();
    app.tick_hz = hz;
    app.plugin(&ANGULAR_PLUGIN);
    let sim = app.build(&Config::default()).expect("build 6-DOF sim");
    *sim.world
        .try_resource_mut::<PhysicsConfig>()
        .expect("PhysicsConfig") = cfg;
    sim
}

#[test]
fn sphere_vs_cylinder_exact_cap_wall_sharp_rim_and_interior() {
    let r = 0.01485_f32;
    let hh = 0.001_f32;
    let sr = 0.006_f32;

    // 1. Flat top cap hit near the rim (x = 0.012 < r): normal must stay strictly +Y,
    // proving the top cap is flat all the way to `r` (not rounded like a capsule).
    let cap = collide_sphere_cylinder(
        Vec3::new(0.012, hh + sr - 0.0005, 0.0),
        sr,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("flat cap hit");
    assert!((cap.normal - Vec3::Y).length() < 1e-5, "n={:?}", cap.normal);
    assert!((cap.depth - 0.0005).abs() < 1e-5, "depth={}", cap.depth);
    assert!(
        (cap.point - Vec3::new(0.012, hh, 0.0)).length() < 1e-5,
        "pt={:?}",
        cap.point
    );

    // 2. Cylindrical side wall hit: normal strictly +X, contact point on side wall `(r, 0, 0)`.
    let wall = collide_sphere_cylinder(
        Vec3::new(r + sr - 0.001, 0.0, 0.0),
        sr,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("side wall hit");
    assert!(
        (wall.normal - Vec3::X).length() < 1e-5,
        "n={:?}",
        wall.normal
    );
    assert!((wall.depth - 0.001).abs() < 1e-5, "depth={}", wall.depth);
    assert!(
        (wall.point - Vec3::new(r, 0.0, 0.0)).length() < 1e-5,
        "pt={:?}",
        wall.point
    );

    // 3. Sharp circular rim diagonal hit: sphere offset 45 deg outside `(r, hh, 0)`.
    let d_off = 0.003_f32;
    let rim = collide_sphere_cylinder(
        Vec3::new(r + d_off, hh + d_off, 0.0),
        sr,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("sharp rim hit");
    let expected_n = Vec3::new(
        core::f32::consts::FRAC_1_SQRT_2,
        core::f32::consts::FRAC_1_SQRT_2,
        0.0,
    );
    let expected_depth = sr - d_off * 2.0_f32.sqrt();
    assert!(
        (rim.normal - expected_n).length() < 1e-5,
        "rim n={:?}",
        rim.normal
    );
    assert!(
        (rim.depth - expected_depth).abs() < 1e-5,
        "rim depth={} vs {}",
        rim.depth,
        expected_depth
    );
    assert!(
        (rim.point - Vec3::new(r, hh, 0.0)).length() < 1e-5,
        "rim pt={:?}",
        rim.point
    );

    // 4. Strictly separated outside rim -> None.
    assert!(
        collide_sphere_cylinder(
            Vec3::new(r + sr, hh + sr, 0.0),
            sr,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_none()
    );

    // 5. Interior sphere center: closer to top cap than side wall -> pushes +Y.
    let inside = collide_sphere_cylinder(
        Vec3::new(0.002, 0.0006, 0.0),
        sr,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("interior hit");
    assert!((inside.normal - Vec3::Y).length() < 1e-5);
    assert!((inside.depth - (sr + (hh - 0.0006))).abs() < 1e-5);

    // 6. Rotated disk (normal +Z via 90 deg X rotation): rim at +X still hits cleanly.
    let rot_z = spatial::quat_from_rotation_x(core::f32::consts::FRAC_PI_2);
    let cap_z = collide_sphere_cylinder(
        Vec3::new(0.010, 0.0, hh + sr - 0.0004),
        sr,
        Vec3::ZERO,
        r,
        hh,
        rot_z,
    )
    .expect("rotated cap hit");
    assert!(
        (cap_z.normal - Vec3::Z).length() < 1e-5,
        "rot n={:?}",
        cap_z.normal
    );
    assert!((cap_z.depth - 0.0004).abs() < 1e-5);
}

#[test]
fn capsule_vs_cylinder_exact_cap_rim_wall_and_interior() {
    let r = 0.01485_f32;
    let hh = 0.001_f32;
    let cap_r = 0.005_f32;

    // 1. Horizontal capsule resting symmetrically across flat top cap -> centered at x = 0, normal +Y.
    let flat = collide_capsule_cylinder(
        Vec3::new(-0.02, hh + cap_r - 0.0005, 0.0),
        Vec3::new(0.02, hh + cap_r - 0.0005, 0.0),
        cap_r,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("horizontal capsule on cap");
    assert!((flat.normal - Vec3::Y).length() < 1e-5);
    assert!((flat.depth - 0.0005).abs() < 1e-5);
    assert!(flat.point.x.abs() < 1e-5, "centered pt={:?}", flat.point);
    assert!((flat.point.y - hh).abs() < 1e-5);

    // 2. Tilted capsule grazing the sharp +X circular rim.
    let rim = collide_capsule_cylinder(
        Vec3::new(r + 0.004, hh + 0.001, -0.02),
        Vec3::new(r + 0.001, hh + 0.004, 0.02),
        cap_r,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("tilted capsule rim hit");
    assert!(rim.depth > 0.001 && rim.depth < cap_r);
    assert!(rim.normal.x > 0.3 && rim.normal.y > 0.3);
    assert!(
        (rim.point.y - hh).abs() < 1e-4,
        "rim contact should sit on sharp top edge: {:?}",
        rim.point
    );

    // 3. Capsule core penetrating cylinder interior.
    let interior = collide_capsule_cylinder(
        Vec3::new(0.0, 0.0, -0.05),
        Vec3::new(0.0, 0.0, 0.05),
        cap_r,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("capsule interior cylinder");
    assert!((interior.depth - (cap_r + hh)).abs() < 1e-5);
    assert!(interior.normal.y.abs() > 0.999);
    assert!(interior.point.z.abs() < 1e-5);
}

#[test]
fn cylinder_box_and_cylinder_cylinder_centering_and_full_swap_symmetry() {
    // 1. Coin flat & centered on Box table -> centered contact point (zero tipping lever arm).
    let flat_box = collide_cylinder_box(
        Vec3::new(0.0, 0.0008, 0.0),
        0.015,
        0.001,
        Quat::IDENTITY,
        Vec3::new(0.0, -0.05, 0.0),
        Vec3::new(0.2, 0.05, 0.2),
        Quat::IDENTITY,
    )
    .expect("flat coin on box");
    assert!((flat_box.normal - Vec3::Y).length() < 1e-4);
    assert!((flat_box.depth - 0.0002).abs() < 1e-4);
    assert!(
        flat_box.point.x.abs() < 1e-5 && flat_box.point.z.abs() < 1e-5,
        "centered coin contact must have zero XZ offset: {:?}",
        flat_box.point
    );

    // 2. Coin overhanging +X edge of Box ledge -> contact point strictly inside table (x < ledge).
    let overhang = collide_cylinder_box(
        Vec3::new(0.205, 0.0008, 0.0),
        0.015,
        0.001,
        Quat::IDENTITY,
        Vec3::new(0.0, -0.05, 0.0),
        Vec3::new(0.2, 0.05, 0.2),
        Quat::IDENTITY,
    )
    .expect("overhanging coin on ledge");
    assert!((overhang.normal - Vec3::Y).length() < 1e-4);
    assert!(
        overhang.point.x < 0.200 && overhang.point.x > 0.190,
        "overhang contact should lie inside table support region: {:?}",
        overhang.point
    );

    // 3. Coaxial stacked coins -> centered contact point.
    let stack = collide_cylinder_cylinder(
        Vec3::new(0.0, 0.0018, 0.0),
        0.015,
        0.001,
        Quat::IDENTITY,
        Vec3::new(0.0, 0.0, 0.0),
        0.015,
        0.001,
        Quat::IDENTITY,
    )
    .expect("stacked coins");
    assert!((stack.normal - Vec3::Y).length() < 1e-4);
    assert!((stack.depth - 0.0002).abs() < 1e-4);
    assert!(stack.point.x.abs() < 1e-5 && stack.point.z.abs() < 1e-5);

    // 4. Full 4x4 swap symmetry across Sphere, Box, Capsule, and Cylinder (including Cylinder vs Cylinder).
    let shapes = [
        WorldShape::Sphere {
            center: Vec3::new(0.18, 0.25, -0.08),
            radius: 0.55,
        },
        WorldShape::Box {
            center: Vec3::new(-0.15, 0.10, 0.12),
            half_extents: Vec3::new(0.42, 0.35, 0.38),
            rotation: spatial::quat_from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize(), 0.65),
        },
        WorldShape::Capsule {
            a: Vec3::new(0.04, -0.30, 0.0),
            b: Vec3::new(0.20, 0.55, 0.10),
            radius: 0.30,
        },
        WorldShape::Cylinder {
            center: Vec3::new(0.02, 0.05, -0.04),
            half_height: 0.28,
            radius: 0.44,
            rotation: spatial::quat_from_axis_angle(Vec3::new(-0.4, 0.6, 0.7).normalize(), 0.52),
        },
        WorldShape::Cylinder {
            center: Vec3::new(-0.08, 0.22, 0.16),
            half_height: 0.20,
            radius: 0.36,
            rotation: spatial::quat_from_axis_angle(Vec3::new(0.7, -0.3, 0.5).normalize(), 0.91),
        },
    ];

    for (i, &sa) in shapes.iter().enumerate() {
        for (j, &sb) in shapes.iter().enumerate() {
            if i == j {
                continue;
            }
            let mab = collide_shapes(sa, sb).unwrap_or_else(|| panic!("pair ({i}, {j}) overlaps"));
            let mba = collide_shapes(sb, sa).unwrap_or_else(|| panic!("pair ({j}, {i}) overlaps"));
            assert!(
                (mab.depth - mba.depth).abs() < 1e-4,
                "depth asymmetry ({i}, {j}): {} vs {}",
                mab.depth,
                mba.depth
            );
            let ndot = mab.normal.x * mba.normal.x
                + mab.normal.y * mba.normal.y
                + mab.normal.z * mba.normal.z;
            assert!(
                ndot < -0.999,
                "normal not negated ({i}, {j}): {:?} vs {:?}",
                mab.normal,
                mba.normal
            );
        }
    }
}

#[test]
fn cylinder_floor_aabb_and_raycast_are_exact() {
    let r = 0.5_f32;
    let hh = 0.1_f32;

    // Flat floor contact: bottom cap center.
    let flat_floor = collide_shape_floor(
        WorldShape::Cylinder {
            center: Vec3::new(1.0, 0.08, -2.0),
            half_height: hh,
            radius: r,
            rotation: Quat::IDENTITY,
        },
        0.0,
    )
    .expect("flat floor");
    assert!((flat_floor.depth - 0.02).abs() < 1e-5);
    assert!((flat_floor.point - Vec3::new(1.0, 0.0, -2.0)).length() < 1e-5);

    // 45-degree tilted cylinder floor contact: lowest point is exact rim corner
    // height = (hh + r) * sqrt(2) / 2.
    let tilt = spatial::quat_from_rotation_z(core::f32::consts::FRAC_PI_4);
    let expected_low_offset = (hh + r) * core::f32::consts::FRAC_1_SQRT_2;
    let tilted = WorldShape::Cylinder {
        center: Vec3::new(0.0, expected_low_offset - 0.05, 0.0),
        half_height: hh,
        radius: r,
        rotation: tilt,
    };
    let tilt_floor = collide_shape_floor(tilted, 0.0).expect("tilted floor");
    assert!((tilt_floor.depth - 0.05).abs() < 1e-4);
    let aabb = tilted.aabb();
    assert!((aabb.min.y - (-0.05)).abs() < 1e-4, "aabb={:?}", aabb);

    // Analytic ray hits: top cap, side wall, miss, inside-start.
    let (t_cap, n_cap) = ray_cylinder(
        Vec3::new(0.2, 2.0, 0.0),
        Vec3::NEG_Y,
        10.0,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("ray top cap");
    assert!((t_cap - (2.0 - hh)).abs() < 1e-5);
    assert!((n_cap - Vec3::Y).length() < 1e-5);

    let (t_wall, n_wall) = ray_cylinder(
        Vec3::new(-3.0, 0.0, 0.0),
        Vec3::X,
        10.0,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("ray side wall");
    assert!((t_wall - (3.0 - r)).abs() < 1e-5);
    assert!((n_wall - Vec3::NEG_X).length() < 1e-5);

    // Ray misses just above top cap.
    assert!(
        ray_cylinder(
            Vec3::new(-3.0, hh + 0.01, 0.0),
            Vec3::X,
            10.0,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_none()
    );

    // Inside-start returns t = 0.0.
    let (t_in, n_in) = ray_cylinder(
        Vec3::new(0.0, 0.05, 0.0),
        Vec3::X,
        10.0,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("ray inside");
    assert_eq!(t_in, 0.0);
    assert!((n_in - Vec3::Y).length() < 1e-5);

    // World raycast query finds Cylinder entity.
    let mut sim = build_6dof_sim(60, PhysicsConfig::default());
    let cyl = sim.world.spawn();
    sim.world.insert(cyl, Transform::default());
    sim.world.insert(cyl, RigidBody::static_body());
    sim.world.insert(cyl, Collider::cylinder(r, hh));
    let hit = raycast_world(
        &sim.world,
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::NEG_Y,
        5.0,
        u32::MAX,
        false,
    )
    .expect("raycast_world")
    .expect("cylinder world hit");
    assert_eq!(hit.entity, cyl);
    assert!((hit.toi - (1.5 - hh)).abs() < 1e-4);
}

#[test]
fn six_dof_thin_coin_cylinder_rim_spin_flat_rest_ledge_tip_and_snapshot_parity() {
    let mass = 0.012_f32;
    let radius = 0.01485_f32;
    let half_height = 0.001_f32;

    // 1. Flat coin resting on Box table under gravity stays completely level (zero spurious torque).
    let mut flat_sim = build_6dof_sim(
        240,
        PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 4,
            solver_iterations: 12,
            ..PhysicsConfig::default()
        },
    );
    let table = flat_sim.world.spawn();
    flat_sim.world.insert(
        table,
        Transform {
            translation: Vec3::new(0.0, -0.05, 0.0),
            ..Transform::default()
        },
    );
    flat_sim
        .world
        .insert(table, RigidBody::static_body().with_friction(0.6));
    flat_sim
        .world
        .insert(table, Collider::cuboid(0.2, 0.05, 0.2));

    let coin = flat_sim.world.spawn();
    flat_sim.world.insert(
        coin,
        Transform {
            translation: Vec3::new(0.0, half_height, 0.0),
            ..Transform::default()
        },
    );
    flat_sim.world.insert(
        coin,
        RigidBody::dynamic(mass)
            .with_friction(0.6)
            .with_damping(0.0),
    );
    flat_sim.world.insert(
        coin,
        AngularBody::solid_cylinder_y(mass, radius, half_height).with_angular_damping(0.0),
    );
    flat_sim
        .world
        .insert(coin, Collider::cylinder(radius, half_height));

    step_n(&mut flat_sim, 60);
    let ang_flat = ang_of(&flat_sim, coin);
    assert!(
        ang_flat.angular_velocity.length() < 1e-4,
        "flat coin should stay level with zero spurious torque, got {:?}",
        ang_flat.angular_velocity
    );

    // 2. Coin overhanging 65% past table ledge tips off under gravity.
    let mut tip_sim = build_6dof_sim(
        240,
        PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 4,
            solver_iterations: 12,
            ..PhysicsConfig::default()
        },
    );
    let ledge = tip_sim.world.spawn();
    tip_sim.world.insert(
        ledge,
        Transform {
            translation: Vec3::new(0.0, -0.05, 0.0),
            ..Transform::default()
        },
    );
    tip_sim
        .world
        .insert(ledge, RigidBody::static_body().with_friction(0.6));
    tip_sim
        .world
        .insert(ledge, Collider::cuboid(0.2, 0.05, 0.2));

    let overhang_coin = tip_sim.world.spawn();
    tip_sim.world.insert(
        overhang_coin,
        Transform {
            translation: Vec3::new(0.2 + radius * 0.35, half_height, 0.0),
            ..Transform::default()
        },
    );
    tip_sim.world.insert(
        overhang_coin,
        RigidBody::dynamic(mass)
            .with_friction(0.6)
            .with_damping(0.0),
    );
    tip_sim.world.insert(
        overhang_coin,
        AngularBody::solid_cylinder_y(mass, radius, half_height).with_angular_damping(0.0),
    );
    tip_sim
        .world
        .insert(overhang_coin, Collider::cylinder(radius, half_height));

    step_n(&mut tip_sim, 40);
    let ang_tip = ang_of(&tip_sim, overhang_coin);
    assert!(
        ang_tip.angular_velocity.z < -2.0,
        "overhanging coin should tip clockwise (-Z), got {:?}",
        ang_tip.angular_velocity
    );

    // 3. Moving kinematic finger sphere pressing inward & brushing upward on the sharp +X rim
    // of a free +Z-normal coin in zero gravity: produces strong +Z spin AND bit-exact snapshot parity.
    let spin_cfg = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: None,
        slop: 0.0001,
        substeps: 4,
        solver_iterations: 12,
        ..PhysicsConfig::default()
    };
    let mut spin_sim = build_6dof_sim(240, spin_cfg.clone());
    let rot_z = spatial::quat_from_rotation_x(core::f32::consts::FRAC_PI_2);
    let free_coin = spin_sim.world.spawn();
    spin_sim.world.insert(
        free_coin,
        Transform {
            translation: Vec3::ZERO,
            rotation: rot_z,
            scale: Vec3::ONE,
        },
    );
    spin_sim.world.insert(
        free_coin,
        RigidBody::dynamic(mass)
            .with_friction(0.8)
            .with_damping(0.0),
    );
    spin_sim.world.insert(
        free_coin,
        AngularBody::solid_cylinder_y(mass, radius, half_height).with_angular_damping(0.0),
    );
    spin_sim
        .world
        .insert(free_coin, Collider::cylinder(radius, half_height));

    // Kinematic finger sphere pressing into & brushing the +X rim upward (+Y).
    let finger = spin_sim.world.spawn();
    let finger_r = 0.006_f32;
    spin_sim.world.insert(
        finger,
        Transform {
            translation: Vec3::new(radius + finger_r - 0.0004, 0.0, 0.0),
            ..Transform::default()
        },
    );
    spin_sim.world.insert(
        finger,
        RigidBody::kinematic()
            .with_velocity(Vec3::new(-0.08, 0.30, 0.0))
            .with_friction(0.8),
    );
    spin_sim.world.insert(finger, Collider::sphere(finger_r));

    step_n(&mut spin_sim, 6);
    let snap = spin_sim.snapshot();
    let mut cloned = build_6dof_sim(240, spin_cfg);
    cloned.restore(&snap).expect("restore");

    step_n(&mut spin_sim, 12);
    step_n(&mut cloned, 12);
    assert_eq!(spin_sim.hash(), cloned.hash(), "snapshot/restore bit-exact");

    let w_coin = ang_of(&spin_sim, free_coin).angular_velocity;
    let v_coin = rb_of(&spin_sim, free_coin).velocity;
    assert!(
        w_coin.z > 5.0,
        "upward kinematic brush on +X sharp rim must drive +Z spin, got w={:?} v={:?}",
        w_coin,
        v_coin
    );
    let _ = tf_of(&spin_sim, free_coin);

    // 4. Invalid degenerate cylinder half_height fails loudly with E-PHYSICS without mutating
    // any physics state (including a valid sibling entity under gravity).
    let mut bad_sim = build_6dof_sim(60, PhysicsConfig::default());
    let good = bad_sim.world.spawn();
    let good_tf0 = Transform {
        translation: Vec3::new(1.0, 2.0, 0.0),
        ..Transform::default()
    };
    bad_sim.world.insert(good, good_tf0.clone());
    bad_sim.world.insert(good, RigidBody::dynamic(1.0));
    bad_sim.world.insert(good, Collider::sphere(0.1));

    let bad = bad_sim.world.spawn();
    let bad_tf0 = Transform::default();
    bad_sim.world.insert(bad, bad_tf0.clone());
    bad_sim.world.insert(bad, RigidBody::dynamic(1.0));
    bad_sim.world.insert(
        bad,
        Collider {
            shape: ShapeKind::Cylinder,
            half_height: MIN_CYLINDER_HALF_HEIGHT * 0.5,
            radius: 0.02,
            ..Collider::default()
        },
    );
    let err = bad_sim.step().expect_err("degenerate cylinder must fail");
    assert_eq!(err.code, "E-PHYSICS");
    assert_eq!(tf_of(&bad_sim, good), good_tf0);
    assert_eq!(rb_of(&bad_sim, good).velocity, Vec3::ZERO);
    assert_eq!(tf_of(&bad_sim, bad), bad_tf0);
    assert_eq!(rb_of(&bad_sim, bad).velocity, Vec3::ZERO);
    assert_eq!(
        bad_sim
            .world
            .try_resource::<scrim_physics::PhysicsTelemetry>()
            .expect("telemetry")
            .steps,
        0
    );
}

#[test]
fn extreme_scales_slivers_grazing_and_coincident_centers_are_sound() {
    // 1. Thin 2 mm coin vs huge 100 m box: exact shallow overlap and clean separation.
    let coin_r = 0.01485_f32;
    let coin_hh = 0.001_f32;
    let big_box = collide_cylinder_box(
        Vec3::new(0.0, 100.0 + coin_hh - 0.0002, 0.0),
        coin_r,
        coin_hh,
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::splat(100.0),
        Quat::IDENTITY,
    )
    .expect("thin coin on 100 m box");
    assert!((big_box.normal - Vec3::Y).length() < 1e-4);
    assert!(
        (big_box.depth - 0.0002).abs() < 1e-4,
        "depth={}",
        big_box.depth
    );

    // 2. Grazing / shallowly separated thin disk vs rotated box edge -> MUST return None (no phantom hit).
    let rot_edge = spatial::quat_from_rotation_z(core::f32::consts::FRAC_PI_4);
    let box_corner_y = 0.1_f32 * 2.0_f32.sqrt();
    assert!(
        collide_cylinder_box(
            Vec3::new(0.0, box_corner_y + coin_hh + 1e-4, 0.0),
            coin_r,
            coin_hh,
            Quat::IDENTITY,
            Vec3::ZERO,
            Vec3::splat(0.1),
            rot_edge,
        )
        .is_none(),
        "separated disk above rotated box edge must return None"
    );
    let edge_hit = collide_cylinder_box(
        Vec3::new(0.0, box_corner_y + coin_hh - 0.0003, 0.0),
        coin_r,
        coin_hh,
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::splat(0.1),
        rot_edge,
    )
    .expect("shallow overlap on rotated box edge");
    assert!((edge_hit.normal - Vec3::Y).length() < 1e-3);
    assert!((edge_hit.depth - 0.0003).abs() < 1e-4);

    // 3. Minimum-thickness foil cylinder (half_height = 1e-4) with 1e-5 shallow overlap.
    let foil_hh = MIN_CYLINDER_HALF_HEIGHT;
    let foil_box = collide_cylinder_box(
        Vec3::new(0.0, 0.5 + foil_hh - 1e-5, 0.0),
        0.02,
        foil_hh,
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::splat(0.5),
        Quat::IDENTITY,
    )
    .expect("foil on box");
    assert!(
        (foil_box.depth - 1e-5).abs() < 2e-6,
        "foil depth={}",
        foil_box.depth
    );
    assert!((foil_box.normal - Vec3::Y).length() < 1e-4);

    let foil_cyl = collide_cylinder_cylinder(
        Vec3::new(0.0, 2.0 * foil_hh - 1e-5, 0.0),
        0.02,
        foil_hh,
        Quat::IDENTITY,
        Vec3::ZERO,
        0.02,
        foil_hh,
        Quat::IDENTITY,
    )
    .expect("foil on foil");
    assert!(
        (foil_cyl.depth - 1e-5).abs() < 2e-6,
        "foil cyl depth={}",
        foil_cyl.depth
    );
    assert!((foil_cyl.normal - Vec3::Y).length() < 1e-4);

    // 4. Large-scale radius = 100.0 cylinder with shallow 1e-3 overlap.
    let huge_box = collide_cylinder_box(
        Vec3::new(0.0, 150.0 - 1e-3, 0.0),
        100.0,
        50.0,
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::splat(100.0),
        Quat::IDENTITY,
    )
    .expect("huge cylinder on box");
    assert!(
        (huge_box.depth - 1e-3).abs() < 1e-4,
        "huge depth={}",
        huge_box.depth
    );
    assert!((huge_box.normal - Vec3::Y).length() < 1e-4);

    // 5. Side-on-side parallel Cylinder vs Cylinder.
    let side = collide_cylinder_cylinder(
        Vec3::new(0.029, 0.0, 0.0),
        0.015,
        0.001,
        Quat::IDENTITY,
        Vec3::ZERO,
        0.015,
        0.001,
        Quat::IDENTITY,
    )
    .expect("side-on-side parallel cylinders");
    assert!(
        (side.normal - Vec3::X).length() < 1e-3,
        "n={:?}",
        side.normal
    );
    assert!((side.depth - 0.001).abs() < 1e-4, "depth={}", side.depth);

    // 6. Coincident centers across Sphere, Box, and Cylinder.
    let c_sph = collide_sphere_cylinder(Vec3::ZERO, 0.01, Vec3::ZERO, 0.02, 0.005, Quat::IDENTITY)
        .expect("coincident sphere-cylinder");
    assert!(c_sph.normal.length() > 0.999 && c_sph.depth > 0.0);

    let c_box = collide_cylinder_box(
        Vec3::ZERO,
        0.02,
        0.005,
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::new(0.02, 0.01, 0.02),
        Quat::IDENTITY,
    )
    .expect("coincident cylinder-box");
    assert!(c_box.normal.length() > 0.999 && c_box.depth > 0.0);

    let c_cyl = collide_cylinder_cylinder(
        Vec3::ZERO,
        0.02,
        0.005,
        Quat::IDENTITY,
        Vec3::ZERO,
        0.02,
        0.005,
        Quat::IDENTITY,
    )
    .expect("coincident cylinder-cylinder");
    assert!(c_cyl.normal.length() > 0.999 && c_cyl.depth > 0.0);

    // 7. Deterministic tilted thin-disk pose sweep: finite unit normals, positive depth, valid orientation.
    for step in 1..=12 {
        let angle = (step as f32) * 0.13;
        let q = spatial::quat_from_axis_angle(Vec3::new(0.6, 0.2, 0.7746).normalize(), angle);
        let ca = Vec3::new(0.0, 0.004, 0.0);
        let cb = Vec3::ZERO;
        if let Some(m) =
            collide_cylinder_cylinder(ca, coin_r, coin_hh, q, cb, coin_r, coin_hh, Quat::IDENTITY)
        {
            assert!(m.normal.is_finite() && (m.normal.length() - 1.0).abs() < 1e-4);
            assert!(m.depth.is_finite() && m.depth > 0.0);
            assert!(
                m.normal.y >= -0.05,
                "normal should push upper disk A away from lower disk B at step {step}: {:?}",
                m.normal
            );
        }
    }
}

#[test]
fn ray_capsule_spatial_queries_and_character_controller_edge_cases() {
    let r = 0.5_f32;
    let hh = 0.2_f32;

    // 1. ray_cylinder edge cases: axial ray at rho==0, parallel wall inside/outside,
    // max_dist clamping, negative/NaN max_dist on inside-start, canonical +0.0 bits.
    let (t_ax, n_ax) = ray_cylinder(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::NEG_Y,
        10.0,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("axial ray");
    assert!((t_ax - 1.8).abs() < 1e-5);
    assert!((n_ax - Vec3::Y).length() < 1e-5);

    assert!(
        ray_cylinder(
            Vec3::new(r - 1e-4, 1.0, 0.0),
            Vec3::NEG_Y,
            5.0,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_some(),
        "parallel ray just inside radius must hit cap"
    );
    assert!(
        ray_cylinder(
            Vec3::new(r + 1e-4, 1.0, 0.0),
            Vec3::NEG_Y,
            5.0,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_none(),
        "parallel ray just outside radius must miss"
    );
    assert!(
        ray_cylinder(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::NEG_Y,
            1.79,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_none(),
        "short max_dist must miss"
    );
    assert!(
        ray_cylinder(Vec3::ZERO, Vec3::X, -1.0, Vec3::ZERO, r, hh, Quat::IDENTITY).is_none(),
        "negative max_dist inside cylinder must return None"
    );
    assert!(
        ray_cylinder(
            Vec3::ZERO,
            Vec3::X,
            f32::NAN,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_none(),
        "NaN max_dist inside cylinder must return None"
    );
    let (t_zero, _) = ray_cylinder(Vec3::ZERO, Vec3::X, 0.0, Vec3::ZERO, r, hh, Quat::IDENTITY)
        .expect("max_dist == 0.0 inside start");
    assert_eq!(t_zero.to_bits(), 0.0_f32.to_bits(), "canonical +0.0 bits");

    // 2. collide_capsule_cylinder: parallel side wall (qa == 0), rim endpoint branches, epsilon separation.
    let par_wall = collide_capsule_cylinder(
        Vec3::new(r + 0.08, -0.1, 0.0),
        Vec3::new(r + 0.08, 0.1, 0.0),
        0.1,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("parallel capsule against cylinder wall");
    assert!((par_wall.normal - Vec3::X).length() < 1e-5);
    assert!((par_wall.depth - 0.02).abs() < 1e-5);
    assert!(par_wall.point.y.abs() < 1e-5);

    // Rim endpoint branch (segment points diagonally away from rim).
    let rim_ep = collide_capsule_cylinder(
        Vec3::new(r + 0.04, hh + 0.04, 0.0),
        Vec3::new(r + 0.24, hh + 0.24, 0.0),
        0.1,
        Vec3::ZERO,
        r,
        hh,
        Quat::IDENTITY,
    )
    .expect("rim endpoint branch");
    assert!((rim_ep.depth - (0.1 - 0.04 * 2.0_f32.sqrt())).abs() < 1e-5);

    // Separated by 1e-5 epsilon -> None.
    assert!(
        collide_capsule_cylinder(
            Vec3::new(r + 0.1 + 1e-5, -0.1, 0.0),
            Vec3::new(r + 0.1 + 1e-5, 0.1, 0.0),
            0.1,
            Vec3::ZERO,
            r,
            hh,
            Quat::IDENTITY
        )
        .is_none()
    );

    // 3. overlap_aabb, overlap_sphere, and CharacterController colliding with a static Cylinder pillar.
    let mut sim = build_6dof_sim(
        60,
        PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: Some(0.0),
            ..PhysicsConfig::default()
        },
    );
    let pillar = sim.world.spawn();
    sim.world.insert(
        pillar,
        Transform {
            translation: Vec3::new(2.0, 1.0, 0.0),
            ..Transform::default()
        },
    );
    sim.world.insert(pillar, RigidBody::static_body());
    sim.world.insert(pillar, Collider::cylinder(0.5, 1.0));

    let aabb_hits = scrim_physics::overlap_aabb(
        &sim.world,
        scrim_physics::Aabb3 {
            min: Vec3::new(1.4, 0.0, -0.6),
            max: Vec3::new(2.6, 2.0, 0.6),
        },
        u32::MAX,
        false,
    )
    .expect("overlap_aabb");
    assert_eq!(aabb_hits, vec![pillar]);

    let sph_hits =
        scrim_physics::overlap_sphere(&sim.world, Vec3::new(1.3, 1.0, 0.0), 0.25, u32::MAX, false)
            .expect("overlap_sphere");
    assert_eq!(sph_hits, vec![pillar]);

    let hero = sim.world.spawn();
    sim.world.insert(
        hero,
        Transform {
            translation: Vec3::new(0.8, 0.9, 0.0),
            ..Transform::default()
        },
    );
    sim.world.insert(hero, Collider::capsule(0.3, 0.6));
    sim.world.insert(
        hero,
        scrim_physics::CharacterController {
            desired_velocity: Vec3::new(4.0, 0.0, 0.0),
            ..scrim_physics::CharacterController::default()
        },
    );
    step_n(&mut sim, 30);
    let hero_pos = tf_of(&sim, hero).translation;
    assert!(
        hero_pos.x <= 1.22,
        "CharacterController must be blocked by Cylinder pillar at x=1.5 (r=0.5+0.3), got x={}",
        hero_pos.x
    );
}
