#![forbid(unsafe_code)]

use scrim_core::glam::{Quat, Vec3};
use scrim_core::{App, Config, Ctx, Error, Time, Transform};
use scrim_math::spatial::{
    quat_from_axis_angle, quat_from_rotation_x, quat_from_rotation_y, quat_from_rotation_z,
};
use scrim_physics::geometry::{
    Aabb3, WorldShape, clamp_vec3_length, closest_points_segment_segment, collide_box_box,
    collide_capsule_box, collide_capsule_capsule, collide_capsule_sphere, collide_shape_floor,
    collide_shapes, collide_sphere_box, collide_sphere_sphere, ray_box, ray_capsule, ray_sphere,
    try_normalize_vec3, vec3_dot, vec3_len,
};
use scrim_physics::{
    CharacterController, Collider, ContactEvent, PhysicsConfig, PhysicsTelemetry, RigidBody,
    overlap_aabb, overlap_sphere, raycast_world,
};
use serde_json::json;

fn physics_app(tick_hz: u32) -> App {
    let mut app = App::new();
    app.tick_hz = tick_hz;
    app.plugin(&scrim_physics::PLUGIN);
    app
}

fn default_sim(app: &App) -> scrim_core::Sim {
    app.build(&Config {
        seed: 42,
        ..Config::default()
    })
    .expect("build sim")
}

// ---------------------------------------------------------------------------
// 1. Narrowphase geometry (all 6 primitive pairs + swap symmetry + edge cases)
// ---------------------------------------------------------------------------

#[test]
fn narrowphase_all_six_pairs_and_swap_symmetry() {
    // 1. Sphere vs Sphere
    assert!(collide_sphere_sphere(Vec3::ZERO, 0.5, Vec3::new(1.5, 0.0, 0.0), 0.5).is_none());
    let ss = collide_sphere_sphere(Vec3::new(0.8, 0.0, 0.0), 0.5, Vec3::ZERO, 0.5).expect("ss");
    assert!((ss.depth - 0.2).abs() < 1e-5);
    assert!((ss.normal - Vec3::X).length() < 1e-5);
    // Concentric fallback normal +Y
    let ss_same = collide_sphere_sphere(Vec3::ZERO, 0.5, Vec3::ZERO, 0.5).expect("concentric");
    assert_eq!(ss_same.normal, Vec3::Y);
    assert!((ss_same.depth - 1.0).abs() < 1e-5);

    // 2. Sphere vs Rotated Box (exterior + interior)
    let box_rot = quat_from_rotation_y(0.6);
    let sb = collide_sphere_box(
        Vec3::new(0.0, 0.8, 0.0),
        0.5,
        Vec3::ZERO,
        Vec3::splat(0.5),
        box_rot,
    )
    .expect("sphere box top");
    assert!((sb.depth - 0.2).abs() < 1e-5);
    assert!((sb.normal - Vec3::Y).length() < 1e-5);
    // Interior sphere center inside box
    let sb_in = collide_sphere_box(
        Vec3::new(0.0, 0.3, 0.0),
        0.4,
        Vec3::ZERO,
        Vec3::splat(0.5),
        Quat::IDENTITY,
    )
    .expect("sphere inside box");
    assert!((sb_in.depth - 0.6).abs() < 1e-5);
    assert!((sb_in.normal - Vec3::Y).length() < 1e-5);

    // 3. Oriented Box vs Oriented Box (aligned stack + rotated + edge-edge)
    let bb = collide_box_box(
        Vec3::new(0.0, 0.85, 0.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::splat(0.5),
        Quat::IDENTITY,
    )
    .expect("box stack");
    assert!((bb.depth - 0.15).abs() < 1e-5);
    assert!((bb.normal - Vec3::Y).length() < 1e-5);
    assert!(
        collide_box_box(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::splat(0.5),
            quat_from_rotation_z(0.5),
            Vec3::ZERO,
            Vec3::splat(0.5),
            Quat::IDENTITY,
        )
        .is_none()
    );
    // Edge-edge rotated boxes overlapping slightly
    let bb_edge = collide_box_box(
        Vec3::new(0.0, 1.32, 0.0),
        Vec3::new(0.5, 0.5, 0.5),
        quat_from_rotation_z(std::f32::consts::FRAC_PI_4),
        Vec3::ZERO,
        Vec3::new(0.5, 0.5, 0.5),
        quat_from_rotation_x(std::f32::consts::FRAC_PI_4),
    )
    .expect("edge-edge boxes");
    assert!(bb_edge.depth > 0.0 && bb_edge.normal.y > 0.8);

    // 4. Capsule vs Sphere
    let cs = collide_capsule_sphere(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        0.3,
        Vec3::new(0.5, 0.5, 0.0),
        0.3,
    )
    .expect("capsule sphere");
    assert!((cs.depth - 0.1).abs() < 1e-5);
    assert!((cs.normal - Vec3::NEG_X).length() < 1e-5);

    // 5. Capsule vs Capsule (skew + parallel + degenerate)
    let cc = collide_capsule_capsule(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        0.3,
        Vec3::new(0.45, 0.5, -1.0),
        Vec3::new(0.45, 0.5, 1.0),
        0.3,
    )
    .expect("skew capsules");
    assert!((cc.depth - 0.15).abs() < 1e-5);
    assert!((cc.normal - Vec3::NEG_X).length() < 1e-5);
    let (p1, p2) = closest_points_segment_segment(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
    );
    assert!((vec3_len(p1 - p2) - 1.0).abs() < 1e-5);

    // 6. Capsule vs Oriented Box (exterior, tilted, interior)
    let cb = collide_capsule_box(
        Vec3::new(0.0, 0.7, 0.0),
        Vec3::new(0.0, 1.7, 0.0),
        0.3,
        Vec3::ZERO,
        Vec3::new(2.0, 0.5, 2.0),
        Quat::IDENTITY,
    )
    .expect("capsule on box");
    assert!((cb.depth - 0.1).abs() < 1e-5);
    assert!((cb.normal - Vec3::Y).length() < 1e-5);

    // Capsule penetrating box interior
    let cb_in = collide_capsule_box(
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::new(0.0, 1.1, 0.0),
        0.3,
        Vec3::ZERO,
        Vec3::new(2.0, 0.5, 2.0),
        Quat::IDENTITY,
    )
    .expect("capsule interior box");
    assert!((cb_in.depth - 0.7).abs() < 1e-5);
    assert!((cb_in.normal - Vec3::Y).length() < 1e-5);

    // Swap symmetry across all 6 shape pairs
    let shapes = [
        WorldShape::Sphere {
            center: Vec3::new(0.2, 0.3, -0.1),
            radius: 0.65,
        },
        WorldShape::Box {
            center: Vec3::new(-0.25, 0.1, 0.15),
            half_extents: Vec3::new(0.5, 0.4, 0.45),
            rotation: quat_from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize(), 0.7),
        },
        WorldShape::Capsule {
            a: Vec3::new(0.05, -0.35, 0.0),
            b: Vec3::new(0.25, 0.65, 0.1),
            radius: 0.35,
        },
    ];
    for (i, &sa) in shapes.iter().enumerate() {
        for (j, &sb) in shapes.iter().enumerate() {
            if i == j {
                continue;
            }
            let mab = collide_shapes(sa, sb).expect("pair overlaps");
            let mba = collide_shapes(sb, sa).expect("swapped pair overlaps");
            assert!(
                (mab.depth - mba.depth).abs() < 1e-4,
                "depth asymmetry between shapes {i} and {j}: {} vs {}",
                mab.depth,
                mba.depth
            );
            assert!(
                vec3_dot(mab.normal, mba.normal) < -0.999,
                "normal not negated between shapes {i} and {j}: {:?} vs {:?}",
                mab.normal,
                mba.normal
            );
        }
    }

    // Analytic floor check across all 3 shapes
    let floor_s = collide_shape_floor(
        WorldShape::Sphere {
            center: Vec3::new(0.0, 0.3, 0.0),
            radius: 0.5,
        },
        0.0,
    )
    .expect("sphere floor");
    assert!((floor_s.depth - 0.2).abs() < 1e-5);
    let floor_b = collide_shape_floor(
        WorldShape::Box {
            center: Vec3::new(0.0, 0.4, 0.0),
            half_extents: Vec3::splat(0.5),
            rotation: quat_from_rotation_z(std::f32::consts::FRAC_PI_4),
        },
        0.0,
    )
    .expect("rotated box floor");
    assert!((floor_b.depth - (0.5_f32 * 2.0_f32.sqrt() - 0.4)).abs() < 1e-4);
    let floor_c = collide_shape_floor(
        WorldShape::Capsule {
            a: Vec3::new(0.0, 0.2, 0.0),
            b: Vec3::new(0.0, 1.2, 0.0),
            radius: 0.3,
        },
        0.0,
    )
    .expect("capsule floor");
    assert!((floor_c.depth - 0.1).abs() < 1e-5);
}

// ---------------------------------------------------------------------------
// 2. Analytic raycasts & world spatial queries (including tie-breaking & errors)
// ---------------------------------------------------------------------------

#[test]
fn raycasts_and_spatial_queries_are_exact_and_canonical() {
    // Analytic primitive hits
    let (ts, ns) =
        ray_sphere(Vec3::new(-3.0, 0.0, 0.0), Vec3::X, 10.0, Vec3::ZERO, 1.0).expect("ray sphere");
    assert!((ts - 2.0).abs() < 1e-5);
    assert!((ns - Vec3::NEG_X).length() < 1e-5);
    assert!(ray_sphere(Vec3::new(-3.0, 0.0, 0.0), Vec3::X, 1.5, Vec3::ZERO, 1.0).is_none());
    let (ts_in, _) = ray_sphere(Vec3::ZERO, Vec3::X, 10.0, Vec3::ZERO, 1.0).expect("inside sphere");
    assert_eq!(ts_in, 0.0);

    let (tb, nb) = ray_box(
        Vec3::new(-4.0, 0.0, 0.0),
        Vec3::X,
        10.0,
        Vec3::ZERO,
        Vec3::splat(1.0),
        quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
    )
    .expect("ray rotated box");
    assert!((tb - (4.0 - 2.0_f32.sqrt())).abs() < 1e-4);
    assert!(nb.x < -0.7);

    let (tc_side, nc_side) = ray_capsule(
        Vec3::new(-2.0, 0.5, 0.0),
        Vec3::X,
        10.0,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        0.5,
    )
    .expect("ray capsule side");
    assert!((tc_side - 1.5).abs() < 1e-5);
    assert!((nc_side - Vec3::NEG_X).length() < 1e-5);

    let (tc_cap, nc_cap) = ray_capsule(
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::NEG_Y,
        10.0,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        0.5,
    )
    .expect("ray capsule cap");
    assert!((tc_cap - 1.5).abs() < 1e-5);
    assert!((nc_cap - Vec3::Y).length() < 1e-5);

    // World spatial queries with sensor filtering, layer masks, and exact tie-breaking
    let app = physics_app(60);
    let mut sim = default_sim(&app);

    let e0 = sim.world.spawn();
    let e1 = sim.world.spawn();
    let e_sensor = sim.world.spawn();
    let e_layer2 = sim.world.spawn();

    // Put e0 and e1 at identical positions to test canonical tie-breaking (e0 < e1).
    for e in [e0, e1] {
        sim.world
            .insert(e, Transform::from_translation(Vec3::new(5.0, 0.0, 0.0)));
        sim.world.insert(e, Collider::sphere(1.0));
    }
    sim.world.insert(
        e_sensor,
        Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)),
    );
    sim.world
        .insert(e_sensor, Collider::sphere(0.5).as_sensor());
    sim.world.insert(
        e_layer2,
        Transform::from_translation(Vec3::new(3.0, 0.0, 0.0)),
    );
    sim.world
        .insert(e_layer2, Collider::sphere(0.5).with_layer_mask(0b10, 0b10));

    // Without sensors and mask=0b01: must hit e0 (canonical tie-break over e1) at toi=4.0.
    let hit = raycast_world(&sim.world, Vec3::ZERO, Vec3::X, 20.0, 0b01, false)
        .expect("raycast")
        .expect("hit");
    assert_eq!(hit.entity, e0);
    assert!((hit.toi - 4.0).abs() < 1e-5);
    assert!(!hit.toi.is_sign_negative());

    // With sensors enabled: hits e_sensor at toi=1.5 first.
    let hit_s = raycast_world(&sim.world, Vec3::ZERO, Vec3::X, 20.0, 0b01, true)
        .expect("raycast sensor")
        .expect("hit sensor");
    assert_eq!(hit_s.entity, e_sensor);
    assert!((hit_s.toi - 1.5).abs() < 1e-5);

    // Layer 0b10 mask hits only e_layer2.
    let hit_l2 = raycast_world(&sim.world, Vec3::ZERO, Vec3::X, 20.0, 0b10, false)
        .expect("raycast layer2")
        .expect("hit layer2");
    assert_eq!(hit_l2.entity, e_layer2);

    // overlap_aabb vs exact overlap_sphere corner check
    let corner_box = sim.world.spawn();
    sim.world.insert(
        corner_box,
        Transform::from_translation(Vec3::new(10.0, 10.0, 10.0)),
    );
    sim.world
        .insert(corner_box, Collider::cuboid(1.0, 1.0, 1.0));
    // Sphere centered at (11.9, 11.9, 11.9) radius 1.0: AABB overlaps [10.9, 12.9]^3 vs [9, 11]^3,
    // but exact distance to corner (11,11,11) is sqrt(3 * 0.9^2) = 1.5588 > 1.0!
    let aabb_hits = overlap_aabb(
        &sim.world,
        Aabb3 {
            min: Vec3::splat(10.9),
            max: Vec3::splat(12.9),
        },
        0xffff_ffff,
        true,
    )
    .unwrap();
    assert_eq!(aabb_hits, vec![corner_box]);
    let sph_hits = overlap_sphere(&sim.world, Vec3::splat(11.9), 1.0, 0xffff_ffff, true).unwrap();
    assert!(sph_hits.is_empty());

    // Query validation errors -> E-PHYSICS
    assert_eq!(
        raycast_world(&sim.world, Vec3::ZERO, Vec3::ZERO, 10.0, 1, false)
            .unwrap_err()
            .code,
        "E-PHYSICS"
    );
    assert_eq!(
        raycast_world(&sim.world, Vec3::ZERO, Vec3::X, -1.0, 1, false)
            .unwrap_err()
            .code,
        "E-PHYSICS"
    );
    assert_eq!(
        overlap_aabb(
            &sim.world,
            Aabb3 {
                min: Vec3::ONE,
                max: Vec3::ZERO,
            },
            1,
            false
        )
        .unwrap_err()
        .code,
        "E-PHYSICS"
    );
    assert_eq!(
        overlap_sphere(&sim.world, Vec3::ZERO, 0.0, 1, false)
            .unwrap_err()
            .code,
        "E-PHYSICS"
    );
}

// ---------------------------------------------------------------------------
// 3. Rigid body solver: gravity, bounce, friction, stacking, impulse invariance,
//    kinematic pusher, sensors, layers, character proxy, pause semantics
// ---------------------------------------------------------------------------

#[test]
fn rigid_body_bounce_friction_stacking_and_impulse_substep_invariance() {
    // A. Elastic bounce vs inelastic rest on analytic floor_y
    let app = physics_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);

    let bouncy = sim.world.spawn();
    sim.world.insert(
        bouncy,
        Transform::from_translation(Vec3::new(0.0, 2.5, 0.0)),
    );
    sim.world.insert(
        bouncy,
        RigidBody::dynamic(1.0)
            .with_restitution(0.85)
            .with_damping(0.0),
    );
    sim.world.insert(bouncy, Collider::sphere(0.5));

    let dead = sim.world.spawn();
    sim.world
        .insert(dead, Transform::from_translation(Vec3::new(3.0, 2.5, 0.0)));
    sim.world
        .insert(dead, RigidBody::dynamic(1.0).with_restitution(0.0));
    sim.world.insert(dead, Collider::sphere(0.5));

    let mut bounced_up = false;
    for _ in 0..80 {
        sim.step().unwrap();
        let vy = sim
            .world
            .try_column::<RigidBody>()
            .unwrap()
            .get(bouncy)
            .unwrap()
            .velocity
            .y;
        if vy > 2.5 {
            bounced_up = true;
        }
    }
    assert!(bounced_up, "elastic sphere should bounce cleanly upward");
    let dead_rb = sim
        .world
        .try_column::<RigidBody>()
        .unwrap()
        .get(dead)
        .unwrap()
        .clone();
    let dead_tf = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(dead)
        .unwrap()
        .clone();
    assert!(dead_rb.grounded, "inelastic sphere should settle grounded");
    assert!(
        (dead_tf.translation.y - 0.5).abs() < 0.03,
        "inelastic sphere resting height {}",
        dead_tf.translation.y
    );

    // B. Coulomb friction slows sliding box compared to frictionless box
    let mut sim_f = default_sim(&app);
    sim_f
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let rough = sim_f.world.spawn();
    sim_f
        .world
        .insert(rough, Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)));
    sim_f.world.insert(
        rough,
        RigidBody::dynamic(1.0)
            .with_friction(0.9)
            .with_damping(0.0)
            .with_velocity(Vec3::new(5.0, 0.0, 0.0)),
    );
    sim_f.world.insert(rough, Collider::cuboid(0.5, 0.5, 0.5));

    let slick = sim_f.world.spawn();
    sim_f
        .world
        .insert(slick, Transform::from_translation(Vec3::new(0.0, 0.5, 3.0)));
    sim_f.world.insert(
        slick,
        RigidBody::dynamic(1.0)
            .with_friction(0.0)
            .with_damping(0.0)
            .with_velocity(Vec3::new(5.0, 0.0, 0.0)),
    );
    sim_f.world.insert(slick, Collider::cuboid(0.5, 0.5, 0.5));

    for _ in 0..90 {
        sim_f.step().unwrap();
    }
    let vr = sim_f
        .world
        .try_column::<RigidBody>()
        .unwrap()
        .get(rough)
        .unwrap()
        .velocity
        .x;
    let vs = sim_f
        .world
        .try_column::<RigidBody>()
        .unwrap()
        .get(slick)
        .unwrap()
        .velocity
        .x;
    assert!(
        vr.abs() < 0.1,
        "rough box should stop under friction, got {vr}"
    );
    assert!(vs > 4.5, "frictionless box should keep gliding, got {vs}");

    // C. 3-box vertical stack stability
    let mut sim_stack = default_sim(&app);
    {
        let mut cfg = sim_stack.world.try_resource_mut::<PhysicsConfig>().unwrap();
        cfg.floor_y = Some(0.0);
        cfg.substeps = 3;
        cfg.solver_iterations = 8;
    }
    let mut stack = Vec::new();
    for i in 0..3 {
        let e = sim_stack.world.spawn();
        sim_stack.world.insert(
            e,
            Transform::from_translation(Vec3::new(0.0, 0.5 + (i as f32) * 1.0, 0.0)),
        );
        sim_stack
            .world
            .insert(e, RigidBody::dynamic(1.0).with_friction(0.7));
        sim_stack.world.insert(e, Collider::cuboid(0.5, 0.5, 0.5));
        stack.push(e);
    }
    for _ in 0..180 {
        sim_stack.step().unwrap();
    }
    for (i, &e) in stack.iter().enumerate() {
        let tf = sim_stack
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let rb = sim_stack
            .world
            .try_column::<RigidBody>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert!(rb.grounded, "stack box {i} should be grounded");
        let expected_y = 0.5 + (i as f32);
        assert!(
            (tf.translation.y - expected_y).abs() < 0.05,
            "stack box {i} drifted to y={} (expected {expected_y})",
            tf.translation.y
        );
    }
    let max_pen = sim_stack
        .world
        .try_resource::<PhysicsTelemetry>()
        .unwrap()
        .max_penetration;
    assert!(
        max_pen < 0.03,
        "stack residual penetration too high: {max_pen}"
    );

    // D. Impulse substep invariance: substeps=1 vs substeps=4 yield identical velocity
    let run_impulse = |substeps: u32| -> Vec3 {
        let mut s = default_sim(&app);
        {
            let mut cfg = s.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.substeps = substeps;
        }
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        let mut rb = RigidBody::dynamic(2.0).with_damping(0.0);
        rb.apply_impulse(Vec3::new(10.0, -4.0, 6.0));
        s.world.insert(e, rb);
        s.world.insert(e, Collider::sphere(0.5));
        s.step().unwrap();
        let out = s
            .world
            .try_column::<RigidBody>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(out.impulse, Vec3::ZERO);
        out.velocity
    };
    let v1 = run_impulse(1);
    let v4 = run_impulse(4);
    assert_eq!(v1, Vec3::new(5.0, -2.0, 3.0));
    assert_eq!(v1, v4);
}

#[test]
fn kinematic_pusher_sensors_layer_masks_and_pause_preservation() {
    let app = physics_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .gravity = Vec3::ZERO;

    // Kinematic pusher hits dynamic crate on layer 1
    let pusher = sim.world.spawn();
    sim.world.insert(
        pusher,
        Transform::from_translation(Vec3::new(-1.5, 0.0, 0.0)),
    );
    sim.world.insert(
        pusher,
        RigidBody::kinematic().with_velocity(Vec3::new(4.0, 0.0, 0.0)),
    );
    sim.world.insert(pusher, Collider::cuboid(0.5, 0.5, 0.5));

    let crate_e = sim.world.spawn();
    sim.world
        .insert(crate_e, Transform::from_translation(Vec3::ZERO));
    sim.world
        .insert(crate_e, RigidBody::dynamic(1.0).with_damping(0.0));
    sim.world.insert(crate_e, Collider::cuboid(0.5, 0.5, 0.5));

    // Non-blocking sensor right in front of crate
    let sensor = sim.world.spawn();
    sim.world.insert(
        sensor,
        Transform::from_translation(Vec3::new(0.8, 0.0, 0.0)),
    );
    sim.world
        .insert(sensor, Collider::cuboid(0.4, 0.5, 0.5).as_sensor());

    // Ghost body on disjoint layer 0b10 overlapping crate at origin -> must never interact
    let ghost = sim.world.spawn();
    sim.world
        .insert(ghost, Transform::from_translation(Vec3::ZERO));
    sim.world
        .insert(ghost, RigidBody::dynamic(1.0).with_damping(0.0));
    sim.world.insert(
        ghost,
        Collider::cuboid(0.5, 0.5, 0.5).with_layer_mask(0b10, 0b10),
    );

    let mut saw_sensor_event = false;
    for _ in 0..45 {
        sim.step().unwrap();
        let evs = sim.world.try_events::<ContactEvent>().unwrap();
        for ev in evs.iter_window() {
            assert!(
                ev.a != ghost && ev.b != Some(ghost),
                "disjoint layer entity must never emit contact"
            );
            if ev.sensor && (ev.a == sensor || ev.b == Some(sensor)) {
                assert_eq!(ev.normal_impulse, 0.0);
                saw_sensor_event = true;
            }
        }
    }
    assert!(saw_sensor_event, "expected sensor ContactEvent");
    let crate_x = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(crate_e)
        .unwrap()
        .translation
        .x;
    assert!(
        crate_x > 1.0,
        "kinematic pusher should push crate past sensor, got x={crate_x}"
    );
    let ghost_x = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(ghost)
        .unwrap()
        .translation
        .x;
    assert_eq!(ghost_x, 0.0, "disjoint-layer ghost must remain unmoved");

    // Pause preservation: dt == 0 preserves queued force/impulse/jump and freezes steps
    let mut sim_p = default_sim(&app);
    sim_p
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .gravity = Vec3::ZERO;
    sim_p.world.try_resource_mut::<Time>().unwrap().paused = true;
    let e = sim_p.world.spawn();
    sim_p.world.insert(e, Transform::default());
    let mut rb = RigidBody::dynamic(1.0).with_damping(0.0);
    rb.apply_impulse(Vec3::new(3.0, 0.0, 0.0));
    sim_p.world.insert(e, rb);
    sim_p.world.insert(e, Collider::sphere(0.5));

    sim_p.step().unwrap();
    assert_eq!(
        sim_p
            .world
            .try_resource::<PhysicsTelemetry>()
            .unwrap()
            .steps,
        0
    );
    assert_eq!(
        sim_p
            .world
            .try_column::<RigidBody>()
            .unwrap()
            .get(e)
            .unwrap()
            .impulse,
        Vec3::new(3.0, 0.0, 0.0)
    );

    // Unpause -> queued impulse executes cleanly
    sim_p.world.try_resource_mut::<Time>().unwrap().paused = false;
    sim_p.step().unwrap();
    assert_eq!(
        sim_p
            .world
            .try_resource::<PhysicsTelemetry>()
            .unwrap()
            .steps,
        1
    );
    assert_eq!(
        sim_p
            .world
            .try_column::<RigidBody>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity,
        Vec3::new(3.0, 0.0, 0.0)
    );
}

#[test]
fn dynamic_body_collides_with_character_controller_proxy() {
    let app = physics_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);

    // Standing character controller on floor (capsule bottom at y=0, top at y=1.6)
    let hero = sim.world.spawn();
    sim.world
        .insert(hero, Transform::from_translation(Vec3::new(0.0, 0.8, 0.0)));
    sim.world.insert(hero, Collider::capsule(0.3, 0.5));
    sim.world.insert(hero, CharacterController::default());

    // Dynamic ball falling straight onto the character's head
    let ball = sim.world.spawn();
    sim.world
        .insert(ball, Transform::from_translation(Vec3::new(0.0, 2.4, 0.0)));
    sim.world
        .insert(ball, RigidBody::dynamic(1.0).with_restitution(0.0));
    sim.world.insert(ball, Collider::sphere(0.3));

    for _ in 0..90 {
        sim.step().unwrap();
    }
    let ball_y = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(ball)
        .unwrap()
        .translation
        .y;
    assert!(
        ball_y > 1.7,
        "ball should rest on character head (~1.9), not pass through to floor, got y={ball_y}"
    );
}

// ---------------------------------------------------------------------------
// 4. Character controller: landing, wall slide, curb step-up, tall wall block,
//    walkable vs steep ramp, jump + ceiling stop, anti-tunneling
// ---------------------------------------------------------------------------

#[test]
fn character_controller_curb_step_up_tall_wall_block_and_low_ceiling() {
    let app = physics_app(60);

    // A. Capsule climbs 0.24 m curb (<= step_height 0.35 m)
    let mut sim = default_sim(&app);
    let floor = sim.world.spawn();
    sim.world.insert(
        floor,
        Transform::from_translation(Vec3::new(0.0, -0.5, 0.0)),
    );
    sim.world.insert(floor, Collider::cuboid(20.0, 0.5, 20.0));

    let curb = sim.world.spawn();
    sim.world
        .insert(curb, Transform::from_translation(Vec3::new(2.0, 0.12, 0.0)));
    sim.world.insert(curb, Collider::cuboid(1.0, 0.12, 2.0));

    let hero = sim.world.spawn();
    sim.world
        .insert(hero, Transform::from_translation(Vec3::new(0.2, 0.85, 0.0)));
    sim.world.insert(hero, Collider::capsule(0.3, 0.5));
    sim.world.insert(
        hero,
        CharacterController {
            desired_velocity: Vec3::new(3.0, 0.0, 0.0),
            step_height: 0.35,
            ..CharacterController::default()
        },
    );

    for _ in 0..40 {
        sim.step().unwrap();
    }
    let tf = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(hero)
        .unwrap()
        .clone();
    let cc = sim
        .world
        .try_column::<CharacterController>()
        .unwrap()
        .get(hero)
        .unwrap()
        .clone();
    assert!(
        tf.translation.x > 1.5 && tf.translation.x < 2.8,
        "capsule should be atop [1.0, 3.0] curb, got x={}",
        tf.translation.x
    );
    assert!(
        (tf.translation.y - 1.04).abs() < 0.04,
        "capsule should stand atop 0.24m curb (y~1.04), got y={}",
        tf.translation.y
    );
    assert!(cc.grounded);
    assert_eq!(cc.ground_entity, Some(curb));

    // B. Capsule blocked by 0.42 m wall (> step_height 0.35 m; must NOT double-step over it)
    let mut sim_tall = default_sim(&app);
    sim_tall
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let tall = sim_tall.world.spawn();
    sim_tall
        .world
        .insert(tall, Transform::from_translation(Vec3::new(2.0, 0.21, 0.0)));
    sim_tall
        .world
        .insert(tall, Collider::cuboid(1.0, 0.21, 2.0));

    let hero_t = sim_tall.world.spawn();
    sim_tall.world.insert(
        hero_t,
        Transform::from_translation(Vec3::new(0.2, 0.85, 0.0)),
    );
    sim_tall.world.insert(hero_t, Collider::capsule(0.3, 0.5));
    sim_tall.world.insert(
        hero_t,
        CharacterController {
            desired_velocity: Vec3::new(3.0, 0.0, 0.0),
            step_height: 0.35,
            ..CharacterController::default()
        },
    );

    for _ in 0..80 {
        sim_tall.step().unwrap();
    }
    let tf_t = sim_tall
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(hero_t)
        .unwrap()
        .clone();
    let cc_t = sim_tall
        .world
        .try_column::<CharacterController>()
        .unwrap()
        .get(hero_t)
        .unwrap()
        .clone();
    assert!(
        tf_t.translation.x < 0.75,
        "capsule must NOT climb 0.42m wall with step_height=0.35, got x={} y={}",
        tf_t.translation.x,
        tf_t.translation.y
    );
    assert!(cc_t.wall_hit);

    // C. Low ceiling over 0.24 m curb blocks step-up without ceiling tunneling
    let mut sim_ceil = default_sim(&app);
    sim_ceil
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let curb_c = sim_ceil.world.spawn();
    sim_ceil.world.insert(
        curb_c,
        Transform::from_translation(Vec3::new(2.0, 0.12, 0.0)),
    );
    sim_ceil
        .world
        .insert(curb_c, Collider::cuboid(1.0, 0.12, 2.0));
    // Thin low ceiling at y in [1.65, 1.75] (character top is at 1.60 -> only 0.05m headroom!)
    let ceiling = sim_ceil.world.spawn();
    sim_ceil.world.insert(
        ceiling,
        Transform::from_translation(Vec3::new(1.0, 1.70, 0.0)),
    );
    sim_ceil
        .world
        .insert(ceiling, Collider::cuboid(4.0, 0.05, 3.0));

    let hero_c = sim_ceil.world.spawn();
    sim_ceil.world.insert(
        hero_c,
        Transform::from_translation(Vec3::new(0.2, 0.80, 0.0)),
    );
    sim_ceil.world.insert(hero_c, Collider::capsule(0.3, 0.5));
    sim_ceil.world.insert(
        hero_c,
        CharacterController {
            desired_velocity: Vec3::new(3.0, 0.0, 0.0),
            step_height: 0.35,
            ..CharacterController::default()
        },
    );

    for _ in 0..60 {
        sim_ceil.step().unwrap();
    }
    let tf_c = sim_ceil
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(hero_c)
        .unwrap()
        .clone();
    assert!(
        tf_c.translation.y < 1.0 && tf_c.translation.x < 0.78,
        "low ceiling must block curb step-up without tunneling, got {:?}",
        tf_c.translation
    );

    // D. step_height = 0.0 must NOT creep vertically up even a low 0.20 m curb
    let mut sim_zero = default_sim(&app);
    sim_zero
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let low_curb = sim_zero.world.spawn();
    sim_zero.world.insert(
        low_curb,
        Transform::from_translation(Vec3::new(2.0, 0.10, 0.0)),
    );
    sim_zero
        .world
        .insert(low_curb, Collider::cuboid(1.0, 0.10, 2.0));
    let hero_z = sim_zero.world.spawn();
    sim_zero.world.insert(
        hero_z,
        Transform::from_translation(Vec3::new(0.2, 0.80, 0.0)),
    );
    sim_zero.world.insert(hero_z, Collider::capsule(0.3, 0.5));
    sim_zero.world.insert(
        hero_z,
        CharacterController {
            desired_velocity: Vec3::new(3.0, 0.0, 0.0),
            step_height: 0.0,
            ..CharacterController::default()
        },
    );
    for _ in 0..80 {
        sim_zero.step().unwrap();
    }
    let tf_z = sim_zero
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(hero_z)
        .unwrap()
        .clone();
    assert!(
        tf_z.translation.x < 0.75 && tf_z.translation.y < 0.85,
        "step_height=0.0 must not creep up 0.20m curb, got {:?}",
        tf_z.translation
    );
}

#[test]
fn character_vs_character_collision_and_sensor_trigger() {
    let app = physics_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);

    let a = sim.world.spawn();
    sim.world
        .insert(a, Transform::from_translation(Vec3::new(-1.0, 0.8, 0.0)));
    sim.world.insert(a, Collider::capsule(0.3, 0.5));
    sim.world.insert(
        a,
        CharacterController {
            desired_velocity: Vec3::new(3.0, 0.0, 0.0),
            step_height: 0.0,
            ..CharacterController::default()
        },
    );

    let b = sim.world.spawn();
    sim.world
        .insert(b, Transform::from_translation(Vec3::new(1.0, 0.8, 0.0)));
    sim.world.insert(b, Collider::capsule(0.3, 0.5));
    sim.world.insert(
        b,
        CharacterController {
            desired_velocity: Vec3::new(-3.0, 0.0, 0.0),
            step_height: 0.0,
            ..CharacterController::default()
        },
    );

    let zone = sim.world.spawn();
    sim.world
        .insert(zone, Transform::from_translation(Vec3::new(0.0, 0.8, 0.0)));
    sim.world
        .insert(zone, Collider::cuboid(0.5, 0.8, 1.0).as_sensor());

    let mut saw_char_contact = false;
    let mut saw_sensor = false;
    for _ in 0..60 {
        sim.step().unwrap();
        let evs = sim.world.try_events::<ContactEvent>().unwrap();
        for ev in evs.iter_window() {
            if let Some(eb) = ev.b {
                assert!(ev.a < eb, "ContactEvent must enforce canonical a < b order");
            }
            if !ev.sensor && ev.a == a && ev.b == Some(b) {
                saw_char_contact = true;
            }
            if ev.sensor && (ev.a == zone || ev.b == Some(zone)) {
                saw_sensor = true;
            }
        }
    }
    let ax = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(a)
        .unwrap()
        .translation
        .x;
    let bx = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(b)
        .unwrap()
        .translation
        .x;
    assert!(
        saw_char_contact,
        "characters should emit solid ContactEvent"
    );
    assert!(
        saw_sensor,
        "character entering zone should emit sensor ContactEvent"
    );
    assert!(
        bx - ax >= 0.58,
        "characters must block each other (min separation ~0.60), got ax={ax} bx={bx}"
    );
}

#[test]
fn character_controller_wall_slide_slopes_jump_ceiling_and_anti_tunneling() {
    let app = physics_app(60);

    // A. Wall collide-and-slide along angled 45° wall
    let mut sim_wall = default_sim(&app);
    sim_wall
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let wall = sim_wall.world.spawn();
    sim_wall.world.insert(
        wall,
        Transform {
            translation: Vec3::new(1.2, 1.0, 0.0),
            rotation: quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
            scale: Vec3::ONE,
        },
    );
    sim_wall.world.insert(wall, Collider::cuboid(0.2, 1.0, 4.0));

    let hero = sim_wall.world.spawn();
    sim_wall
        .world
        .insert(hero, Transform::from_translation(Vec3::new(0.0, 0.85, 0.0)));
    sim_wall.world.insert(hero, Collider::capsule(0.3, 0.5));
    sim_wall.world.insert(
        hero,
        CharacterController {
            desired_velocity: Vec3::new(3.5, 0.0, 0.0),
            step_height: 0.35,
            ..CharacterController::default()
        },
    );

    let mut saw_wall = false;
    for _ in 0..60 {
        sim_wall.step().unwrap();
        if sim_wall
            .world
            .try_column::<CharacterController>()
            .unwrap()
            .get(hero)
            .unwrap()
            .wall_hit
        {
            saw_wall = true;
        }
    }
    let pos_w = sim_wall
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(hero)
        .unwrap()
        .translation;
    assert!(saw_wall, "expected wall_hit during angled wall contact");
    assert!(
        pos_w.z.abs() > 0.6,
        "character should slide laterally along 45 deg wall, got {:?}",
        pos_w
    );

    // B. Walkable 25 deg ramp vs steep 65 deg ramp
    let test_ramp = |deg: f32| -> Vec3 {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let rad = deg * (std::f32::consts::PI / 180.0);
        let ramp = s.world.spawn();
        s.world.insert(
            ramp,
            Transform {
                translation: Vec3::new(2.2, 0.8, 0.0),
                rotation: quat_from_rotation_z(rad),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(ramp, Collider::cuboid(2.2, 0.15, 2.0));
        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(-0.3, 0.85, 0.0)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(3.0, 0.0, 0.0),
                max_slope_deg: 45.0,
                step_height: 0.35,
                ..CharacterController::default()
            },
        );
        for _ in 0..80 {
            s.step().unwrap();
        }
        s.world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation
    };
    let gentle_pos = test_ramp(25.0);
    let steep_pos = test_ramp(65.0);
    assert!(
        gentle_pos.y > 1.3,
        "character should climb walkable 25 deg ramp, got {:?}",
        gentle_pos
    );
    assert!(
        steep_pos.y < 1.0,
        "character must NOT climb steep 65 deg ramp, got {:?}",
        steep_pos
    );

    // C. Jump + overhead ceiling stop
    let mut sim_jump = default_sim(&app);
    sim_jump
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let ceil = sim_jump.world.spawn();
    sim_jump
        .world
        .insert(ceil, Transform::from_translation(Vec3::new(0.0, 2.5, 0.0)));
    sim_jump.world.insert(ceil, Collider::cuboid(3.0, 0.2, 3.0));

    let jumper = sim_jump.world.spawn();
    sim_jump.world.insert(
        jumper,
        Transform::from_translation(Vec3::new(0.0, 0.8, 0.0)),
    );
    sim_jump.world.insert(jumper, Collider::capsule(0.3, 0.5));
    let mut cc_j = CharacterController::default();
    cc_j.request_jump(8.0);
    sim_jump.world.insert(jumper, cc_j);

    let mut hit_ceil = false;
    let mut max_y = 0.0_f32;
    for _ in 0..40 {
        sim_jump.step().unwrap();
        let cc = sim_jump
            .world
            .try_column::<CharacterController>()
            .unwrap()
            .get(jumper)
            .unwrap()
            .clone();
        let y = sim_jump
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(jumper)
            .unwrap()
            .translation
            .y;
        if y > max_y {
            max_y = y;
        }
        if cc.ceiling_hit {
            hit_ceil = true;
            assert!(cc.vertical_velocity <= 0.0);
        }
    }
    assert!(
        hit_ceil,
        "jumping into overhead slab should set ceiling_hit"
    );
    assert!(
        max_y < 1.6,
        "ceiling at y=2.3 should cap jumper center below 1.55, got max_y={max_y}"
    );

    // D. High-speed anti-tunneling against a thin 0.10m wall
    let mut sim_fast = default_sim(&app);
    sim_fast
        .world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(0.0);
    let thin_wall = sim_fast.world.spawn();
    sim_fast.world.insert(
        thin_wall,
        Transform::from_translation(Vec3::new(1.5, 1.0, 0.0)),
    );
    sim_fast
        .world
        .insert(thin_wall, Collider::cuboid(0.05, 1.5, 3.0));

    let runner = sim_fast.world.spawn();
    sim_fast.world.insert(
        runner,
        Transform::from_translation(Vec3::new(0.0, 0.8, 0.0)),
    );
    sim_fast.world.insert(runner, Collider::capsule(0.3, 0.5));
    sim_fast.world.insert(
        runner,
        CharacterController {
            desired_velocity: Vec3::new(40.0, 0.0, 0.0),
            step_height: 0.0,
            ..CharacterController::default()
        },
    );

    for _ in 0..20 {
        sim_fast.step().unwrap();
    }
    let rx = sim_fast
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(runner)
        .unwrap()
        .translation
        .x;
    assert!(
        rx < 1.45,
        "high-speed character tunneled through thin wall at x=1.5! got x={rx}"
    );
}

// ---------------------------------------------------------------------------
// 5. Reflection schema, snapshot/restore, diff, and built-in assertions
// ---------------------------------------------------------------------------

#[test]
fn reflection_schema_snapshot_roundtrip_diff_and_assertions() {
    fn setup(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.res_mut::<PhysicsConfig>()?.floor_y = Some(0.0);
        let box_e = ctx.spawn()?;
        ctx.insert(box_e, Transform::from_translation(Vec3::new(0.0, 1.2, 0.0)))?;
        ctx.insert(box_e, RigidBody::dynamic(1.5).with_friction(0.6))?;
        ctx.insert(box_e, Collider::cuboid(0.4, 0.4, 0.4))?;

        let hero = ctx.spawn()?;
        ctx.insert(hero, Transform::from_translation(Vec3::new(2.0, 1.2, 0.0)))?;
        ctx.insert(hero, Collider::capsule(0.3, 0.5))?;
        ctx.insert(
            hero,
            CharacterController {
                desired_velocity: Vec3::new(0.5, 0.0, 0.0),
                ..CharacterController::default()
            },
        )?;
        Ok(())
    }

    let mut app = physics_app(60);
    app.system("test::setup", setup)
        .writes::<PhysicsConfig>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<Collider>()
        .writes::<CharacterController>();
    app.schedule(r#"startup = ["test::setup"]"#).unwrap();

    // Schema introspection contains all physics components/resources/events/systems
    let schema = app.describe(&Default::default()).unwrap();
    let schema_str = schema.to_string();
    for needle in [
        "rigid_body",
        "collider",
        "character_controller",
        "physics_config",
        "physics_telemetry",
        "contact_event",
        "physics::step",
    ] {
        assert!(schema_str.contains(needle), "describe missing `{needle}`");
    }

    // Built-in assertions must FAIL loudly on 0 steps
    let mut sim = default_sim(&app);
    let max_pen_assert = app.assertion("physics::max_penetration").expect("max_pen");
    let grounded_assert = app
        .assertion("physics::all_grounded")
        .expect("all_grounded");
    assert_eq!(
        (max_pen_assert.f)(&sim, &json!({ "max": 0.05 })).unwrap()["pass"],
        false
    );
    assert_eq!(
        (grounded_assert.f)(&sim, &json!({})).unwrap()["pass"],
        false
    );
    // Invalid assertion params -> E-PATH
    assert_eq!(
        (max_pen_assert.f)(&sim, &json!({})).unwrap_err().code,
        "E-PATH"
    );
    assert_eq!(
        (max_pen_assert.f)(&sim, &json!({ "max": -0.1 }))
            .unwrap_err()
            .code,
        "E-PATH"
    );

    // Step 40 ticks, snapshot, step 60 more ticks, restore and verify bit-exact parity
    let mut snap = Vec::new();
    for t in 0..100 {
        sim.step().unwrap();
        if t == 39 {
            snap = sim.try_snapshot().unwrap();
        }
    }
    let mut restored = app
        .build(&Config {
            seed: 999,
            ..Config::default()
        })
        .unwrap();
    restored.restore(&snap).unwrap();
    for _ in 40..100 {
        restored.step().unwrap();
    }
    assert_eq!(sim.hash().unwrap(), restored.hash().unwrap());
    assert!(sim.diff(&restored).unwrap().is_none());

    // After settling on floor_y, both built-in assertions pass!
    assert_eq!(
        (max_pen_assert.f)(&sim, &json!({ "max": 0.05 })).unwrap()["pass"],
        true
    );
    assert_eq!((grounded_assert.f)(&sim, &json!({})).unwrap()["pass"], true);

    // Empty world with 0 actors: physics::all_grounded must fail loudly even after stepping
    let empty_app = physics_app(60);
    let mut empty_sim = default_sim(&empty_app);
    empty_sim.step().unwrap();
    assert_eq!(
        (grounded_assert.f)(&empty_sim, &json!({})).unwrap()["pass"],
        false
    );
}

// ---------------------------------------------------------------------------
// 6. Negative validation tests (E-PHYSICS)
// ---------------------------------------------------------------------------

#[test]
fn invalid_physics_configurations_fail_with_e_physics() {
    let app = physics_app(60);

    // 1. CharacterController + Dynamic RigidBody conflict
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, Collider::capsule(0.3, 0.5));
        s.world.insert(e, RigidBody::dynamic(1.0));
        s.world.insert(e, CharacterController::default());
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 2. RigidBody without Transform
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, RigidBody::dynamic(1.0));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 3. Collider without Transform
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Collider::sphere(0.5));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 4. CharacterController without Collider
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, CharacterController::default());
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 5. Non-finite Transform translation & degenerate zero quaternion
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(
            e,
            Transform::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
        );
        s.world.insert(e, Collider::sphere(0.5));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(
            e,
            Transform {
                translation: Vec3::ZERO,
                rotation: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(e, Collider::sphere(0.5));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 6. Zero dynamic mass & negative sphere radius & invalid PhysicsConfig
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, RigidBody::dynamic(0.0));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, Collider::sphere(-0.5));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    {
        let mut s = default_sim(&app);
        s.world
            .try_resource_mut::<PhysicsConfig>()
            .unwrap()
            .substeps = 0;
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(f32::INFINITY);
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 7. CharacterController with negative jump_impulse fails cleanly
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, Collider::capsule(0.3, 0.5));
        s.world.insert(
            e,
            CharacterController {
                jump_impulse: -2.0,
                ..CharacterController::default()
            },
        );
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 8. CharacterController + Kinematic/Static RigidBody both fail cleanly (P1-7)
    for rb in [RigidBody::kinematic(), RigidBody::static_body()] {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, Collider::capsule(0.3, 0.5));
        s.world.insert(e, rb);
        s.world.insert(e, CharacterController::default());
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 9. Overflow-inducing tiny/huge numeric bounds rejected (P0-2)
    for bad_mass in [1e-40_f32, 1e9_f32] {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, RigidBody::dynamic(bad_mass));
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    for bad_col in [
        Collider::sphere(1e20),
        Collider::capsule(0.5, 1e10),
        Collider::cuboid(1e30, 1.0, 1.0),
    ] {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, bad_col);
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    {
        let mut s = default_sim(&app);
        s.world
            .try_resource_mut::<PhysicsConfig>()
            .unwrap()
            .max_speed = 1e30;
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, Collider::capsule(0.3, 0.5));
        s.world.insert(
            e,
            CharacterController {
                step_height: 100.0,
                ..CharacterController::default()
            },
        );
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 10. Non-unit and NaN Transform::scale rejected in both step_physics and raycast_world (P1-6)
    for bad_scale in [Vec3::splat(2.0), Vec3::new(1.0, f32::NAN, 1.0)] {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(
            e,
            Transform {
                translation: Vec3::new(3.0, 0.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: bad_scale,
            },
        );
        s.world.insert(e, Collider::cuboid(0.5, 0.5, 0.5));
        assert_eq!(
            raycast_world(&s.world, Vec3::ZERO, Vec3::X, 10.0, 1, false)
                .unwrap_err()
                .code,
            "E-PHYSICS"
        );
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 11. Invalid physics entity still fails loudly when Time::paused == true (P2-5)
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<Time>().unwrap().paused = true;
        let e = s.world.spawn();
        s.world.insert(e, Collider::sphere(0.5)); // missing Transform
        assert_eq!(s.step().unwrap_err().code, "E-PHYSICS");
    }

    // 12. request_jump(NaN) safely ignored (P2-7)
    let mut cc = CharacterController::default();
    cc.request_jump(5.0);
    cc.request_jump(f32::NAN);
    assert_eq!(cc.jump_impulse, 5.0);
}

#[test]
fn regression_true_post_step_penetration_and_assertion_strictness() {
    let app = physics_app(60);
    let max_pen_assert = app.assertion("physics::max_penetration").expect("max_pen");
    let grounded_assert = app
        .assertion("physics::all_grounded")
        .expect("all_grounded");

    // P0-1: Sandwiched box between two static walls at x=-0.3 and x=+0.3 with baumgarte=1.0 & 0.25
    for baumgarte in [1.0_f32, 0.25_f32] {
        let mut sim = default_sim(&app);
        {
            let mut cfg = sim.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.baumgarte = baumgarte;
        }
        let wall_l = sim.world.spawn();
        sim.world.insert(
            wall_l,
            Transform::from_translation(Vec3::new(-0.8, 0.0, 0.0)),
        );
        sim.world.insert(wall_l, Collider::cuboid(0.5, 1.0, 1.0)); // inner face x = -0.3

        let wall_r = sim.world.spawn();
        sim.world.insert(
            wall_r,
            Transform::from_translation(Vec3::new(0.8, 0.0, 0.0)),
        );
        sim.world.insert(wall_r, Collider::cuboid(0.5, 1.0, 1.0)); // inner face x = +0.3

        let box_e = sim.world.spawn();
        sim.world.insert(box_e, Transform::default());
        sim.world.insert(box_e, RigidBody::dynamic(1.0));
        sim.world.insert(box_e, Collider::cuboid(0.5, 0.5, 0.5)); // faces at -0.5, +0.5 -> 0.2m overlap

        sim.step().unwrap();
        let tel = sim.world.try_resource::<PhysicsTelemetry>().unwrap();
        assert!(
            tel.max_penetration >= 0.19,
            "baumgarte={baumgarte} must measure true residual penetration >= 0.19, got {}",
            tel.max_penetration
        );
        assert_eq!(
            (max_pen_assert.f)(&sim, &json!({ "max": 0.05 })).unwrap()["pass"],
            false
        );
    }

    // P2-1: Unknown JSON keys rejected & empty world fails max_penetration loudly
    let mut empty = default_sim(&app);
    empty.step().unwrap();
    assert_eq!(
        (max_pen_assert.f)(&empty, &json!({ "max": 1.0 })).unwrap()["pass"],
        false
    );
    assert_eq!(
        (max_pen_assert.f)(&empty, &json!({ "max": 1.0, "extra": 2 }))
            .unwrap_err()
            .code,
        "E-PATH"
    );
    assert_eq!(
        (grounded_assert.f)(&empty, &json!({ "extra": true }))
            .unwrap_err()
            .code,
        "E-PATH"
    );
}

#[test]
fn regression_exact_box_clipping_edge_sat_capsule_interior_and_overflow_safe_math() {
    // P0-2 / P2-2: Overflow-safe clamp_vec3_length, try_normalize_vec3, and long-range ray_sphere
    assert_eq!(
        clamp_vec3_length(Vec3::new(1e25, 0.0, 0.0), 500.0),
        Vec3::new(500.0, 0.0, 0.0)
    );
    assert_eq!(try_normalize_vec3(Vec3::new(1e25, 0.0, 0.0)), Some(Vec3::X));
    let (t_far, n_far) = ray_sphere(Vec3::new(-1e4, 0.0, 0.0), Vec3::X, 2e4, Vec3::ZERO, 0.01)
        .expect("long-range ray_sphere must not suffer cancellation");
    assert!((t_far - (1e4 - 0.01)).abs() < 1e-2);
    assert!((n_far - Vec3::NEG_X).length() < 1e-4);

    // P0-3: Small crate (0.5 he) on huge floor (20.0 he) must report centered contact point
    let floor_hit = collide_box_box(
        Vec3::new(0.0, 0.45, 0.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(20.0, 0.5, 20.0),
        Quat::IDENTITY,
    )
    .expect("crate on huge floor");
    assert!(
        floor_hit.point.x.abs() <= 0.5 && floor_hit.point.z.abs() <= 0.5,
        "contact point must lie inside crate footprint, got {:?}",
        floor_hit.point
    );
    assert!((floor_hit.point.y - (-0.025)).abs() < 1e-4);

    // P0-3: Small crate touching a wide 25-deg tilted ramp (10.0 he) -> point stays inside crate!
    let ramp_hit = collide_box_box(
        Vec3::new(0.0, 0.6, 0.0),
        Vec3::splat(0.5),
        Quat::IDENTITY,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.2, 5.0),
        quat_from_rotation_z(0.4363),
    )
    .expect("crate on tilted wide ramp");
    assert!(
        ramp_hit.point.x.abs() <= 0.6
            && ramp_hit.point.y.abs() <= 1.2
            && ramp_hit.point.z.abs() <= 0.6,
        "contact point must stay near crate overlap, not ramp corner: {:?}",
        ramp_hit.point
    );

    // P1-8: Edge-vs-edge SAT chooses the exact shallowest cross-edge axis (`a2 x b0 = +Y`)
    // with exact depth `sqrt(2) - 1.33` and contact point at the crossing edges `(0.08, 0.665, 0.02)`.
    let edge_hit = collide_box_box(
        Vec3::new(0.08, 1.33, 0.02),
        Vec3::splat(0.5),
        quat_from_rotation_z(std::f32::consts::FRAC_PI_4),
        Vec3::ZERO,
        Vec3::splat(0.5),
        quat_from_rotation_x(std::f32::consts::FRAC_PI_4),
    )
    .expect("edge-edge contact");
    let expected_edge_depth = 2.0_f32.sqrt() - 1.33;
    assert!(
        (edge_hit.normal - Vec3::Y).length() < 1e-4,
        "expected cross-edge normal +Y, got {:?}",
        edge_hit.normal
    );
    assert!(
        (edge_hit.depth - expected_edge_depth).abs() < 1e-4,
        "expected edge-edge depth {expected_edge_depth}, got {}",
        edge_hit.depth
    );
    assert!(
        (edge_hit.point - Vec3::new(0.08, 0.665, 0.02)).length() < 0.05,
        "edge-edge contact point must lie at edge crossing (0.08, 0.665, 0.02), got {:?}",
        edge_hit.point
    );

    // P1-3: Exact asymmetric interior capsule-box depth (0.2 + 9.8t == 0.5 - 2.0t -> t=0.3/11.8, depth=0.7491525)
    let cap_in = collide_capsule_box(
        Vec3::new(-9.8, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        0.3,
        Vec3::ZERO,
        Vec3::new(10.0, 0.5, 10.0),
        Quat::IDENTITY,
    )
    .expect("asymmetric interior capsule-box");
    let expected_depth = 0.3 + (0.2 + 9.8 * (0.3 / 11.8));
    assert!(
        (cap_in.depth - expected_depth).abs() < 1e-4,
        "asymmetric interior capsule-box depth={}, expected {expected_depth}",
        cap_in.depth
    );

    // P2-3: Horizontal capsule resting flat parallel on top of box reports midpoint, not endpoint
    let cap_flat = collide_capsule_box(
        Vec3::new(-1.0, 0.7, 0.0),
        Vec3::new(1.0, 0.7, 0.0),
        0.3,
        Vec3::ZERO,
        Vec3::new(5.0, 0.5, 5.0),
        Quat::IDENTITY,
    )
    .expect("horizontal capsule on box");
    assert!(
        cap_flat.point.x.abs() < 1e-4,
        "parallel capsule contact point should be midpoint x=0, got {:?}",
        cap_flat.point
    );
}

#[test]
fn regression_character_high_speed_tunneling_sensors_overhangs_ramps_and_shapes() {
    let app = physics_app(60);

    // P0-4a: r=0.3 capsule at 500 m/s against 0.10 m thin wall -> zero tunneling
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let wall = s.world.spawn();
        s.world
            .insert(wall, Transform::from_translation(Vec3::new(1.5, 1.0, 0.0)));
        s.world.insert(wall, Collider::cuboid(0.05, 2.0, 3.0));
        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(1.0, 0.8, 0.0)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(500.0, 0.0, 0.0),
                step_height: 0.0,
                ..CharacterController::default()
            },
        );
        s.step().unwrap();
        let x = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation
            .x;
        assert!(x < 1.45, "500 m/s capsule tunneled thin wall! x={x}");
    }

    // P0-4b: r=0.05 capsule at 60 m/s against 0.02 m wall -> zero tunneling
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let wall = s.world.spawn();
        s.world
            .insert(wall, Transform::from_translation(Vec3::new(0.5, 0.5, 0.0)));
        s.world.insert(wall, Collider::cuboid(0.01, 1.0, 2.0));
        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(0.2, 0.25, 0.0)));
        s.world.insert(h, Collider::capsule(0.05, 0.15));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(60.0, 0.0, 0.0),
                step_height: 0.0,
                ..CharacterController::default()
            },
        );
        s.step().unwrap();
        let x = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation
            .x;
        assert!(x < 0.49, "60 m/s tiny capsule tunneled 0.02m wall! x={x}");
    }

    // P0-4c: vertical_velocity = -500 m/s onto 0.10 m floor slab -> zero tunneling
    {
        let mut s = default_sim(&app);
        let slab = s.world.spawn();
        s.world
            .insert(slab, Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)));
        s.world.insert(slab, Collider::cuboid(5.0, 0.05, 5.0)); // y in [-0.05, 0.05]
        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                vertical_velocity: -500.0,
                ..CharacterController::default()
            },
        );
        s.step().unwrap();
        let y = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation
            .y;
        assert!(
            y > 0.80,
            "-500 m/s character tunneled 0.10m floor slab! y={y}"
        );
    }

    // P1-1: Sensor CharacterController falls through floor_y while emitting sensor ContactEvent
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let ghost_cc = s.world.spawn();
        s.world.insert(
            ghost_cc,
            Transform::from_translation(Vec3::new(0.0, 0.9, 0.0)),
        );
        s.world
            .insert(ghost_cc, Collider::capsule(0.3, 0.5).as_sensor());
        s.world.insert(ghost_cc, CharacterController::default());

        let mut saw_floor_sensor = false;
        for _ in 0..40 {
            s.step().unwrap();
            let evs = s.world.try_events::<ContactEvent>().unwrap();
            for ev in evs.iter_window() {
                if ev.a == ghost_cc && ev.b.is_none() && ev.sensor {
                    saw_floor_sensor = true;
                }
            }
        }
        let y = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(ghost_cc)
            .unwrap()
            .translation
            .y;
        let cc = s
            .world
            .try_column::<CharacterController>()
            .unwrap()
            .get(ghost_cc)
            .unwrap()
            .clone();
        assert!(
            saw_floor_sensor,
            "sensor CharacterController should emit floor_y sensor event"
        );
        assert!(
            !cc.grounded && y < -0.5,
            "sensor CharacterController must pass through floor_y, got y={y}"
        );
    }

    // P1-5: Fast character (60 m/s) crossing a thin 0.10 m tripwire sensor in 1 tick emits ContactEvent
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let trip = s.world.spawn();
        s.world
            .insert(trip, Transform::from_translation(Vec3::new(0.30, 0.8, 0.0)));
        s.world
            .insert(trip, Collider::cuboid(0.05, 1.0, 2.0).as_sensor());
        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(-0.20, 0.8, 0.0)));
        s.world.insert(h, Collider::capsule(0.1, 0.2));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(60.0, 0.0, 0.0), // 1.0 m in one tick -> leaps across [0.25, 0.35]
                ..CharacterController::default()
            },
        );
        s.step().unwrap();
        let saw_trip = s
            .world
            .try_events::<ContactEvent>()
            .unwrap()
            .iter_window()
            .any(|ev| ev.sensor && (ev.a == trip || ev.b == Some(trip)));
        assert!(
            saw_trip,
            "fast character must trigger thin sensor tripwire crossed mid-tick"
        );
    }

    // P1-4a: Sloped ceiling overhang (-0.8 normal.y) sets ceiling_hit and slides
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let overhang = s.world.spawn();
        s.world.insert(
            overhang,
            Transform {
                translation: Vec3::new(1.5, 1.85, 0.0),
                rotation: quat_from_rotation_z(-0.55), // underside normal points (-sin 0.55, -cos 0.55, 0) ~ (-0.52, -0.85, 0)
                scale: Vec3::ONE,
            },
        );
        s.world.insert(overhang, Collider::cuboid(1.5, 0.15, 2.0));
        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(0.0, 0.8, 0.0)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(3.0, 0.0, 1.5),
                step_height: 0.0,
                ..CharacterController::default()
            },
        );
        let mut saw_ceil = false;
        for _ in 0..50 {
            s.step().unwrap();
            if s.world
                .try_column::<CharacterController>()
                .unwrap()
                .get(h)
                .unwrap()
                .ceiling_hit
            {
                saw_ceil = true;
            }
        }
        let pos = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation;
        assert!(saw_ceil, "sloped overhang should set ceiling_hit");
        assert!(
            pos.z > 0.5,
            "character should still slide in +Z under overhang, got {:?}",
            pos
        );
    }

    // P1-4b: Walking up a 25 deg walkable ramp while pressed against a vertical side wall
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let rad = 25.0_f32 * (std::f32::consts::PI / 180.0);
        let ramp = s.world.spawn();
        s.world.insert(
            ramp,
            Transform {
                translation: Vec3::new(2.2, 0.8, 0.0),
                rotation: quat_from_rotation_z(rad),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(ramp, Collider::cuboid(2.2, 0.15, 2.0));

        let side_wall = s.world.spawn();
        s.world.insert(
            side_wall,
            Transform::from_translation(Vec3::new(1.5, 1.5, 0.65)),
        );
        s.world.insert(side_wall, Collider::cuboid(4.0, 2.0, 0.2)); // wall inner face at z = 0.45

        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(-0.2, 0.85, 0.1)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(3.0, 0.0, 1.5), // pushes into side wall while climbing ramp
                max_slope_deg: 45.0,
                step_height: 0.35,
                ..CharacterController::default()
            },
        );
        for _ in 0..80 {
            s.step().unwrap();
        }
        let pos = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation;
        assert!(
            pos.x > 1.5 && pos.y > 1.3 && pos.z < 0.45,
            "character should climb 25 deg ramp while sliding along side wall, got {:?}",
            pos
        );
    }

    // P1-10: CharacterController works cleanly with Box and Sphere colliders too + Sim::diff detects changes
    for col in [Collider::cuboid(0.3, 0.5, 0.3), Collider::sphere(0.4)] {
        let mut s1 = default_sim(&app);
        let mut s2 = default_sim(&app);
        for s in [&mut s1, &mut s2] {
            s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
            let e = s.world.spawn();
            s.world
                .insert(e, Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)));
            s.world.insert(e, col.clone());
            s.world.insert(
                e,
                CharacterController {
                    desired_velocity: Vec3::new(2.0, 0.0, 0.0),
                    ..CharacterController::default()
                },
            );
        }
        // Perturb s2's desired_velocity slightly so Sim::diff must report a non-empty physics diff
        let e2 = s2
            .world
            .try_column::<CharacterController>()
            .unwrap()
            .entities()[0];
        s2.world
            .try_column_mut::<CharacterController>()
            .unwrap()
            .get_mut(e2)
            .unwrap()
            .desired_velocity
            .x = 3.0;
        for _ in 0..30 {
            s1.step().unwrap();
            s2.step().unwrap();
        }
        assert!(
            s1.diff(&s2).unwrap().is_some(),
            "perturbed physics worlds must produce non-empty diff"
        );
    }
}

#[test]
fn regression_pgs_friction_unwinds_when_contact_unloads() {
    // P1-2: Box sliding right on floor (friction=1.0) while simultaneously hit upward by a fast
    // upward-moving dynamic/kinematic lifter beneath it, unloading the floor contact mid-iteration.
    let app = physics_app(60);
    let mut sim = default_sim(&app);
    {
        let mut cfg = sim.world.try_resource_mut::<PhysicsConfig>().unwrap();
        cfg.gravity = Vec3::ZERO;
        cfg.floor_y = Some(0.0);
        cfg.substeps = 1;
        cfg.solver_iterations = 8;
    }

    let box_e = sim.world.spawn();
    sim.world.insert(
        box_e,
        Transform::from_translation(Vec3::new(0.0, 0.48, 0.0)),
    ); // overlaps floor_y=0.0
    sim.world.insert(
        box_e,
        RigidBody::dynamic(1.0)
            .with_friction(1.0)
            .with_damping(0.0)
            .with_velocity(Vec3::new(4.0, -0.5, 0.0)),
    );
    sim.world.insert(box_e, Collider::cuboid(0.5, 0.5, 0.5));

    // Frictionless kinematic lifter shooting upward through the box to unload floor contact
    let lifter = sim.world.spawn();
    sim.world.insert(
        lifter,
        Transform::from_translation(Vec3::new(0.0, -0.51, 0.0)),
    );
    sim.world.insert(
        lifter,
        RigidBody::kinematic()
            .with_friction(0.0)
            .with_velocity(Vec3::new(0.0, 10.0, 0.0)),
    );
    sim.world.insert(lifter, Collider::cuboid(0.5, 0.5, 0.5));

    sim.step().unwrap();
    let rb = sim
        .world
        .try_column::<RigidBody>()
        .unwrap()
        .get(box_e)
        .unwrap()
        .clone();
    // Because the frictionless lifter completely lifts the box off floor_y (unloading floor normal impulse to 0),
    // the stale floor tangent impulse must unwind completely, leaving vx == 4.0!
    assert!(
        rb.velocity.y > 5.0,
        "lifter should launch box upward, got {:?}",
        rb.velocity
    );
    assert!(
        (rb.velocity.x - 4.0).abs() < 1e-3,
        "unloaded floor contact must unwind stale tangent impulse to keep vx=4.0, got {:?}",
        rb.velocity
    );
}

#[test]
fn regression_pass2_broadphase_ramps_crests_and_clamp_edge_cases() {
    use scrim_core::Reflect;
    use scrim_math::dmath;

    let app = physics_app(60);

    // P1-NEW-3: clamp_vec3_length preserves NaN/Inf and subnormals without masking or flushing
    assert!(
        clamp_vec3_length(Vec3::new(f32::NAN, 0.0, 0.0), 500.0)
            .x
            .is_nan()
    );
    assert!(
        clamp_vec3_length(Vec3::new(f32::INFINITY, 0.0, 0.0), 500.0)
            .x
            .is_infinite()
    );
    assert_eq!(
        clamp_vec3_length(Vec3::new(1e-40, 0.0, 0.0), 500.0),
        Vec3::new(1e-40, 0.0, 0.0)
    );
    assert_eq!(clamp_vec3_length(Vec3::new(3.0, 4.0, 0.0), 0.0), Vec3::ZERO);
    let clamped_big = clamp_vec3_length(Vec3::new(1e25, 0.0, 0.0), 500.0);
    assert!((clamped_big.x - 500.0).abs() < 1e-3 && clamped_big.y == 0.0);

    // P2-5: PhysicsConfig::floor_y declares unit "m" and [-1_000_000..=1_000_000] in reflect!
    let floor_field = PhysicsConfig::fields()
        .iter()
        .find(|f| f.name == "floor_y")
        .expect("floor_y field");
    assert_eq!(floor_field.unit, "m");
    assert_eq!(floor_field.range, Some((-1_000_000.0, 1_000_000.0)));
    let mut cfg_rt = PhysicsConfig::default();
    let err = cfg_rt
        .set("floor_y", &serde_json::json!(2_000_000.0))
        .unwrap_err();
    assert_eq!(err.code, "E-RANGE");

    // P0-NEW-1a: Falling at -500 m/s onto a 46-deg steep ramp with desired_velocity = 0 slides
    // sideways > 2.0 m; wall and sensor at +2.0..+2.6 m MUST NOT be dropped by broadphase.
    {
        let mut s = default_sim(&app);
        let angle = 46.0_f32.to_radians();
        let ramp = s.world.spawn();
        s.world.insert(
            ramp,
            Transform {
                translation: Vec3::new(0.0, 5.0, 0.0),
                rotation: quat_from_rotation_z(-angle),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(ramp, Collider::cuboid(10.0, 0.25, 3.0));

        let sensor = s.world.spawn();
        s.world.insert(
            sensor,
            Transform::from_translation(Vec3::new(2.0, 4.0, 0.0)),
        );
        s.world
            .insert(sensor, Collider::cuboid(0.1, 10.0, 3.0).as_sensor());

        let wall = s.world.spawn();
        s.world
            .insert(wall, Transform::from_translation(Vec3::new(2.6, 4.0, 0.0)));
        s.world.insert(wall, Collider::cuboid(0.2, 10.0, 3.0));

        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(0.0, 6.4, 0.0)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::ZERO,
                vertical_velocity: -500.0,
                max_slope_deg: 45.0,
                step_height: 0.0,
                ..CharacterController::default()
            },
        );

        s.step().unwrap();
        let pos = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation;
        let cc = s
            .world
            .try_column::<CharacterController>()
            .unwrap()
            .get(h)
            .unwrap()
            .clone();
        let saw_sensor = s
            .world
            .try_events::<ContactEvent>()
            .unwrap()
            .iter_window()
            .any(|ev| ev.sensor && (ev.a == sensor || ev.b == Some(sensor)));
        assert!(
            pos.x > 1.5 && pos.x < 2.4,
            "steep-slope falling slide must be blocked by wall at x=2.6 (no broadphase drop), got pos={pos:?}"
        );
        assert!(cc.wall_hit, "steep-slope slide must register wall_hit");
        assert!(
            saw_sensor,
            "steep-slope falling slide must trigger sensor at x=2.0"
        );
    }

    // P0-NEW-1b: Walking up an 85-deg ramp (max_slope_deg=89) at 30 m/s into a ceiling 5 m above
    // must hit the ceiling without broadphase drop or tunneling.
    {
        let mut s = default_sim(&app);
        let angle = 85.0_f32.to_radians();
        let n = Vec3::new(-dmath::sin(angle), dmath::cos(angle), 0.0);
        let ramp = s.world.spawn();
        s.world.insert(
            ramp,
            Transform {
                translation: Vec3::new(0.5, 5.0, 0.0) - n * 0.25,
                rotation: quat_from_rotation_z(angle),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(ramp, Collider::cuboid(15.0, 0.25, 3.0));

        let ceil = s.world.spawn();
        s.world
            .insert(ceil, Transform::from_translation(Vec3::new(0.5, 6.2, 0.0)));
        s.world.insert(ceil, Collider::cuboid(5.0, 0.1, 3.0)); // underside y = 6.1

        let surface_x_at_1_5 = 0.5 - 3.5 * (dmath::cos(angle) / dmath::sin(angle));
        let h = s.world.spawn();
        s.world.insert(
            h,
            Transform::from_translation(Vec3::new(surface_x_at_1_5 - 0.305, 1.0, 0.0)),
        );
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(30.0, 0.0, 0.0),
                max_slope_deg: 89.0,
                step_height: 0.0,
                ..CharacterController::default()
            },
        );

        let mut hit_ceil = false;
        for _ in 0..4 {
            s.step().unwrap();
            let pos = s
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(h)
                .unwrap()
                .translation;
            let cc = s
                .world
                .try_column::<CharacterController>()
                .unwrap()
                .get(h)
                .unwrap()
                .clone();
            if cc.ceiling_hit {
                hit_ceil = true;
            }
            assert!(
                pos.y + 0.8 <= 6.15,
                "85-deg uphill ramp climb tunneled ceiling at y=6.1! pos={pos:?}"
            );
        }
        assert!(
            hit_ceil,
            "85-deg uphill ramp climb at 30 m/s must detect ceiling 5 m above"
        );
    }

    // P1-NEW-1: Transition from floor_y=0.0 (y=0.799 guaranteeing pre_hits overlap) onto 25-deg
    // walkable ramp with step_height=0.0 must climb smoothly without freezing.
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
        let angle = 25.0_f32.to_radians();
        let n = Vec3::new(-dmath::sin(angle), dmath::cos(angle), 0.0);
        let top_mid = Vec3::new(0.5 + 3.0 * dmath::cos(angle), 3.0 * dmath::sin(angle), 0.0);
        let ramp = s.world.spawn();
        s.world.insert(
            ramp,
            Transform {
                translation: top_mid - n * 0.25,
                rotation: quat_from_rotation_z(angle),
                scale: Vec3::ONE,
            },
        );
        s.world.insert(ramp, Collider::cuboid(3.0, 0.25, 3.0));

        let h = s.world.spawn();
        s.world
            .insert(h, Transform::from_translation(Vec3::new(0.0, 0.799, 0.0)));
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(3.0, 0.0, 0.0),
                step_height: 0.0,
                ..CharacterController::default()
            },
        );

        s.steps(60).unwrap();
        let pos = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation;
        assert!(
            pos.y > 1.2 && pos.x > 2.0,
            "character on floor_y=0.0 (y=0.799) must climb 25-deg ramp without freezing, got {pos:?}"
        );
    }

    // P1-NEW-2: Walking across 25-deg and 45-deg ramp crests onto a flat platform at 8.0 m/s
    // stays grounded with zero upward launch spike above crest_y + bottom_offset + skin_width.
    for angle_deg in [25.0_f32, 45.0_f32] {
        let mut s = default_sim(&app);
        let angle = angle_deg.to_radians();
        let crest_y = 1.5_f32;
        let crest_x = crest_y / (dmath::sin(angle) / dmath::cos(angle));
        let ramp_len = crest_y / dmath::sin(angle);
        let n = Vec3::new(-dmath::sin(angle), dmath::cos(angle), 0.0);
        let ramp_mid = Vec3::new(crest_x * 0.5, crest_y * 0.5, 0.0);

        let ramp = s.world.spawn();
        s.world.insert(
            ramp,
            Transform {
                translation: ramp_mid - n * 0.25,
                rotation: quat_from_rotation_z(angle),
                scale: Vec3::ONE,
            },
        );
        s.world
            .insert(ramp, Collider::cuboid(ramp_len * 0.5, 0.25, 3.0));

        let top_plat = s.world.spawn();
        s.world.insert(
            top_plat,
            Transform::from_translation(Vec3::new(crest_x + 3.0, crest_y - 0.25, 0.0)),
        );
        s.world.insert(top_plat, Collider::cuboid(3.0, 0.25, 3.0));

        // Spawn capsule resting right on the ramp midway up toward the crest.
        let start_x = crest_x * 0.4;
        let start_surf_y = start_x * (dmath::sin(angle) / dmath::cos(angle));
        let h = s.world.spawn();
        s.world.insert(
            h,
            Transform::from_translation(Vec3::new(start_x, start_surf_y + 0.8 + 0.05, 0.0)),
        );
        s.world.insert(h, Collider::capsule(0.3, 0.5));
        s.world.insert(
            h,
            CharacterController {
                desired_velocity: Vec3::new(8.0, 0.0, 0.0),
                max_slope_deg: 50.0,
                step_height: 0.0,
                skin_width: 0.005,
                ..CharacterController::default()
            },
        );

        let mut max_y = 0.0_f32;
        for tick in 0..45 {
            s.step().unwrap();
            let pos = s
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(h)
                .unwrap()
                .translation;
            let cc = s
                .world
                .try_column::<CharacterController>()
                .unwrap()
                .get(h)
                .unwrap()
                .clone();
            if pos.y > max_y {
                max_y = pos.y;
            }
            if tick >= 5 {
                assert!(
                    cc.grounded,
                    "{angle_deg}-deg ramp crest lost grounded at tick {tick}, pos={pos:?}"
                );
            }
        }
        let final_pos = s
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(h)
            .unwrap()
            .translation;
        assert!(
            final_pos.x > crest_x + 1.5,
            "{angle_deg}-deg ramp character did not cross crest ({crest_x}), final_pos={final_pos:?}"
        );
        let max_allowed_y = crest_y + 0.8 + 0.01;
        assert!(
            max_y <= max_allowed_y,
            "{angle_deg}-deg ramp crest launched character upward! max_y={max_y}, allowed<={max_allowed_y}"
        );
    }
}

#[test]
fn issue_339_adaptive_broadphase_axis_bounds_comparisons_and_matches_brute_force() {
    use scrim_math::hash::Fnv1a64;
    use scrim_physics::{
        BroadphaseAxis, BroadphasePassKind, BroadphaseSample, BroadphaseTotals,
        attach_broadphase_trace, attach_broadphase_trace_with_limit, broadphase_trace,
        broadphase_trace_mut, detach_broadphase_trace,
    };

    // 1. Exact #339 repro: 4,096 disjoint stationary spheres along X, Y, and Z (spacing 0.125, r 0.05).
    //    Every axis must select its long axis across ALL substeps AND the residual sweep, achieving
    //    exactly N - 1 = 4,095 interval checks, 0 orthogonal overlap checks, and 0 surviving pairs.
    for (dir, expected_axis) in [
        (Vec3::X, BroadphaseAxis::X),
        (Vec3::Y, BroadphaseAxis::Y),
        (Vec3::Z, BroadphaseAxis::Z),
    ] {
        let app = physics_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<PhysicsConfig>()
            .unwrap()
            .gravity = Vec3::ZERO;
        let substeps = sim.world.try_resource::<PhysicsConfig>().unwrap().substeps;
        attach_broadphase_trace(&mut sim);

        let n = 4096usize;
        for i in 0..n {
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(dir * (i as f32 * 0.125)));
            sim.world.insert(e, RigidBody::dynamic(1.0));
            sim.world.insert(e, Collider::sphere(0.05));
        }

        sim.step().unwrap();
        let tel = sim.world.try_resource::<PhysicsTelemetry>().unwrap();
        assert_eq!(
            (tel.active_bodies, tel.broadphase_pairs, tel.contact_count),
            (n as u32, 0, 0),
            "4,096 disjoint bodies along {dir:?} must report zero pairs/contacts"
        );
        drop(tel);

        let trace = broadphase_trace(&sim).expect("broadphase trace attached");
        assert_eq!(trace.last_tick(), Some(0));
        let last: Vec<BroadphaseSample> = trace.last_tick_samples().copied().collect();
        assert_eq!(
            last.len(),
            substeps as usize + 1,
            "expected {substeps} substeps + 1 residual sweep"
        );
        for (idx, s) in last.iter().enumerate() {
            let expected_pass = if idx < substeps as usize {
                BroadphasePassKind::Substep(idx as u32)
            } else {
                BroadphasePassKind::Residual
            };
            assert_eq!(s.tick, 0);
            assert_eq!(s.pass, expected_pass);
            assert_eq!(
                s.sweep_axis, expected_axis,
                "row along {dir:?} must choose {expected_axis:?} on {expected_pass:?}"
            );
            assert_eq!(s.body_count, n as u32);
            assert_eq!(
                s.interval_checks,
                (n - 1) as u64,
                "disjoint 4,096-body row along {dir:?} must break immediately on every neighbor"
            );
            assert_eq!(
                s.overlap_checks, 0,
                "disjoint 4,096-body row along {dir:?} must do zero orthogonal overlap checks"
            );
            assert_eq!(s.surviving_pairs, 0);
        }
        assert_eq!(
            trace.last_tick_totals(),
            BroadphaseTotals {
                sweep_count: substeps as usize + 1,
                interval_checks: ((n - 1) * (substeps as usize + 1)) as u64,
                overlap_checks: 0,
                surviving_pairs: 0,
            }
        );
    }

    // 2. Narrow strip: 8 columns along X × 512 rows along Z (4,096 disjoint spheres).
    //    Adaptive SAP picks Z; exact orthogonal overlap checks per sweep = 512 * (8 * 7 / 2) = 14,336
    //    (>70x below X-axis sweep's >1,046,000 overlap checks).
    {
        let app = physics_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<PhysicsConfig>()
            .unwrap()
            .gravity = Vec3::ZERO;
        attach_broadphase_trace(&mut sim);
        for row in 0..512usize {
            for col in 0..8usize {
                let e = sim.world.spawn();
                sim.world.insert(
                    e,
                    Transform::from_translation(Vec3::new(
                        col as f32 * 0.125,
                        0.0,
                        row as f32 * 0.125,
                    )),
                );
                sim.world.insert(e, RigidBody::dynamic(1.0));
                sim.world.insert(e, Collider::sphere(0.05));
            }
        }
        sim.step().unwrap();
        let trace = broadphase_trace(&sim).unwrap();
        for s in trace.last_tick_samples() {
            assert_eq!(s.sweep_axis, BroadphaseAxis::Z);
            assert_eq!(s.surviving_pairs, 0);
            assert_eq!(s.overlap_checks, 512 * (8 * 7 / 2));
            assert!(
                s.interval_checks <= 20_000,
                "8x512 Z strip interval checks too high: {}",
                s.interval_checks
            );
        }
    }

    // 3. Square 64×64 XZ grid (4,096 disjoint spheres): deterministic X tie-break & exact check count.
    {
        let app = physics_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<PhysicsConfig>()
            .unwrap()
            .gravity = Vec3::ZERO;
        attach_broadphase_trace(&mut sim);
        for row in 0..64usize {
            for col in 0..64usize {
                let e = sim.world.spawn();
                sim.world.insert(
                    e,
                    Transform::from_translation(Vec3::new(
                        col as f32 * 0.125,
                        0.0,
                        row as f32 * 0.125,
                    )),
                );
                sim.world.insert(e, RigidBody::dynamic(1.0));
                sim.world.insert(e, Collider::sphere(0.05));
            }
        }
        sim.step().unwrap();
        let trace = broadphase_trace(&sim).unwrap();
        for s in trace.last_tick_samples() {
            assert_eq!(s.sweep_axis, BroadphaseAxis::X);
            assert_eq!(s.surviving_pairs, 0);
            assert_eq!(s.overlap_checks, 64 * (64 * 63 / 2));
            assert!(
                s.interval_checks <= 135_000,
                "64x64 grid interval_checks too high: {}",
                s.interval_checks
            );
        }
    }

    // 4. Exact boundary touches + overlapping mixed shapes (spheres, rotated cuboids, capsules,
    //    cylinders) elongated along Z: surviving broadphase pair count and ContactEvents must match
    //    independent O(N^2) brute-force AABB + narrowphase verification identically.
    {
        let app = physics_app(60);
        let mut sim = default_sim(&app);
        {
            let mut cfg = sim.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.substeps = 1;
        }
        attach_broadphase_trace(&mut sim);

        let specs: Vec<(Vec3, Quat, Collider)> = vec![
            // Exact touching spheres along Z (dist = 0.2 == r1 + r2)
            (
                Vec3::new(0.0, 0.0, 0.0),
                Quat::IDENTITY,
                Collider::sphere(0.1),
            ),
            (
                Vec3::new(0.0, 0.0, 0.2),
                Quat::IDENTITY,
                Collider::sphere(0.1),
            ),
            // Overlapping rotated cuboid + sphere
            (
                Vec3::new(0.0, 0.0, 2.0),
                quat_from_rotation_y(0.6),
                Collider::cuboid(0.25, 0.15, 0.20),
            ),
            (
                Vec3::new(0.1, 0.0, 2.2),
                Quat::IDENTITY,
                Collider::sphere(0.18),
            ),
            // Overlapping capsule + cylinder
            (
                Vec3::new(0.0, 0.0, 5.0),
                quat_from_rotation_x(0.4),
                Collider::capsule(0.12, 0.25),
            ),
            (
                Vec3::new(0.05, 0.0, 5.12),
                quat_from_rotation_z(0.25),
                Collider::cylinder(0.15, 0.20),
            ),
            // Exact X-axis touching cuboids at z = 10.0
            (
                Vec3::new(-0.25, 0.0, 10.0),
                Quat::IDENTITY,
                Collider::cuboid(0.25, 0.25, 0.25),
            ),
            (
                Vec3::new(0.25, 0.0, 10.0),
                Quat::IDENTITY,
                Collider::cuboid(0.25, 0.25, 0.25),
            ),
            // Isolated distant anchors along Z so Z is unambiguously the chosen sweep axis
            (
                Vec3::new(0.0, 0.0, 25.0),
                Quat::IDENTITY,
                Collider::sphere(0.1),
            ),
            (
                Vec3::new(0.0, 0.0, 40.0),
                Quat::IDENTITY,
                Collider::sphere(0.1),
            ),
        ];

        let mut init_aabbs = Vec::with_capacity(specs.len());
        let mut init_shapes = Vec::with_capacity(specs.len());
        for (pos, rot, col) in &specs {
            let e = sim.world.spawn();
            sim.world.insert(
                e,
                Transform {
                    translation: *pos,
                    rotation: *rot,
                    scale: Vec3::ONE,
                },
            );
            sim.world.insert(e, RigidBody::dynamic(1.0));
            sim.world.insert(e, col.clone());
            let ws = WorldShape::from_pose(*pos, *rot, col);
            init_aabbs.push((e, ws.aabb()));
            init_shapes.push((e, ws));
        }

        // Brute-force AABB pairs & narrowphase contacts on initial static-velocity poses (substep 0).
        let mut brute_pairs = 0u32;
        let mut brute_contacts = Vec::new();
        for i in 0..init_aabbs.len() {
            for j in (i + 1)..init_aabbs.len() {
                if init_aabbs[i].1.overlaps(&init_aabbs[j].1) {
                    brute_pairs += 1;
                    if collide_shapes(init_shapes[i].1, init_shapes[j].1).is_some() {
                        brute_contacts.push((init_shapes[i].0, Some(init_shapes[j].0)));
                    }
                }
            }
        }
        assert!(
            brute_pairs >= 4,
            "expected exact touches + overlapping pairs"
        );

        sim.step().unwrap();
        let trace = broadphase_trace(&sim).unwrap();
        let last: Vec<BroadphaseSample> = trace.last_tick_samples().copied().collect();
        assert_eq!(last.len(), 2);
        assert_eq!(last[0].pass, BroadphasePassKind::Substep(0));
        assert_eq!(last[0].sweep_axis, BroadphaseAxis::Z);
        assert_eq!(
            last[0].surviving_pairs, brute_pairs,
            "Z-axis broadphase surviving pairs must match O(N^2) brute-force AABB count"
        );
        assert_eq!(last[1].pass, BroadphasePassKind::Residual);
        assert_eq!(last[1].sweep_axis, BroadphaseAxis::Z);
        assert_eq!(last[1].body_count, specs.len() as u32);
        drop(trace);

        let tel = sim.world.try_resource::<PhysicsTelemetry>().unwrap();
        assert_eq!(tel.broadphase_pairs, brute_pairs);
        drop(tel);

        let events: Vec<(scrim_core::Entity, Option<scrim_core::Entity>)> = sim
            .world
            .events::<ContactEvent>()
            .iter_window()
            .map(|ev| (ev.a, ev.b))
            .collect();
        assert_eq!(
            events, brute_contacts,
            "canonical ContactEvent entity pairs under Z-axis sweep must match brute force"
        );
    }

    // 5. Hash/snapshot/schema/layout invisibility (both PLUGIN and ANGULAR_PLUGIN), pause,
    //    live mid-tick E-PHYSICS rollback atomicity, Sim::restore() auto-clear, multi-tick ring
    //    eviction (`max_samples = 2` & `0`) with clipped `last_tick_totals()`, drain, clear,
    //    detach, and exhaustive `BroadphaseSample::hash_into` field coverage.
    {
        for use_angular in [false, true] {
            let mut app = App::new();
            app.tick_hz = 60;
            if use_angular {
                app.plugin(&scrim_physics::ANGULAR_PLUGIN);
            } else {
                app.plugin(&scrim_physics::PLUGIN);
            }
            let build_world = || {
                let mut s = default_sim(&app);
                s.world.try_resource_mut::<PhysicsConfig>().unwrap().floor_y = Some(0.0);
                for i in 0..8 {
                    let e = s.world.spawn();
                    s.world.insert(
                        e,
                        Transform::from_translation(Vec3::new(0.0, 0.5, i as f32 * 0.4)),
                    );
                    s.world.insert(e, RigidBody::dynamic(1.0));
                    s.world.insert(e, Collider::sphere(0.15));
                    if use_angular {
                        s.world
                            .insert(e, scrim_physics::AngularBody::solid_sphere(1.0, 0.15));
                    }
                }
                s
            };

            let mut untraced = build_world();
            let mut traced = build_world();
            assert!(broadphase_trace(&traced).is_none());
            assert!(attach_broadphase_trace(&mut traced).is_none());

            assert_eq!(traced.schema_hash(), untraced.schema_hash());
            assert_eq!(traced.layout_id(), untraced.layout_id());

            for _ in 0..3 {
                untraced.step().unwrap();
                traced.step().unwrap();
                assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());
                assert_eq!(traced.snapshot(), untraced.snapshot());
            }
            if use_angular {
                continue;
            }

            let snap_tick3 = traced.snapshot();
            let before_pause_len = broadphase_trace(&traced).unwrap().samples().len();
            assert_eq!(before_pause_len, 3 * 3); // default substeps=2 => 3 sweeps/tick

            // Pause (`dt == 0.0`): commits empty tick, preserves existing samples.
            traced.world.try_resource_mut::<Time>().unwrap().paused = true;
            traced.step().unwrap();
            {
                let t = broadphase_trace(&traced).unwrap();
                assert_eq!(t.last_tick(), Some(3));
                assert_eq!(t.last_tick_samples().count(), 0);
                assert_eq!(t.last_tick_totals(), BroadphaseTotals::default());
                assert_eq!(t.samples().len(), before_pause_len);
            }
            traced.world.try_resource_mut::<Time>().unwrap().paused = false;

            // Live mid-tick E-PHYSICS rollback AFTER `begin_staged` and `stage_sample` execute:
            // placing a dynamic sphere and a 135-degree static box coincident at
            // `(f32::MAX, -f32::MAX, 0.0)` passes step 1 validation and runs substep broadphase
            // staging; step 2e resolves the analytic floor (`+Y`) against the tilted box normal
            // (`+0.707, -0.707, 0`), pushing `pos.x` past `+f32::MAX` into `+inf` so step 4 fails
            // with `produced non-finite physics state` before `commit_staged()`.
            let before_err_trace = broadphase_trace(&traced).unwrap().clone();
            let overflow_pos = Vec3::new(f32::MAX, -f32::MAX, 0.0);
            let overflow_wedge = traced.world.spawn();
            traced.world.insert(
                overflow_wedge,
                Transform {
                    translation: overflow_pos,
                    rotation: scrim_math::spatial::quat_from_rotation_z(-2.356_194_5),
                    scale: Vec3::ONE,
                },
            );
            traced
                .world
                .insert(overflow_wedge, RigidBody::static_body());
            traced
                .world
                .insert(overflow_wedge, Collider::cuboid(1.0, 0.2, 1.0));
            let overflow_body = traced.world.spawn();
            traced
                .world
                .insert(overflow_body, Transform::from_translation(overflow_pos));
            traced.world.insert(overflow_body, RigidBody::dynamic(1.0));
            traced.world.insert(overflow_body, Collider::sphere(0.15));
            let mid_err = traced
                .step()
                .expect_err("mid-tick non-finite overflow must fail E-PHYSICS");
            assert_eq!(mid_err.code, "E-PHYSICS");
            assert!(
                mid_err
                    .message
                    .contains("produced non-finite physics state"),
                "expected mid-tick non-finite failure after staging, got: {mid_err:?}"
            );
            {
                let t = broadphase_trace(&traced).unwrap();
                assert_eq!(*t, before_err_trace);
                assert_eq!(t.samples().len(), before_pause_len);
                assert_eq!(t.last_tick(), Some(3));
                assert_eq!(t.last_tick_samples().count(), 0);
                assert_eq!(t.dropped(), 0);
            }

            // `Sim::restore()` auto-clears buffered samples cleanly.
            traced.restore(&snap_tick3).unwrap();
            {
                let t = broadphase_trace(&traced).unwrap();
                assert!(t.samples().is_empty());
                assert_eq!(t.last_tick(), None);
                assert_eq!(t.dropped(), 0);
            }

            // Multi-tick ring eviction with `max_samples = 2` (each tick emits 3 sweeps):
            // tick A retains last 2 (drops 1); tick B evicts all of tick A + its own Substep(0)
            // (total dropped = 4), and `last_tick_totals()` sums only tick B's 2 retained sweeps.
            let prev = attach_broadphase_trace_with_limit(&mut traced, 2);
            assert!(prev.is_some());
            traced.step().unwrap();
            {
                let t = broadphase_trace(&traced).unwrap();
                assert_eq!(t.max_samples(), 2);
                assert_eq!(t.samples().len(), 2);
                assert_eq!(t.last_tick_samples().count(), 2);
                assert_eq!(t.dropped(), 1);
                let retained: Vec<BroadphasePassKind> =
                    t.last_tick_samples().map(|s| s.pass).collect();
                assert_eq!(
                    retained,
                    vec![BroadphasePassKind::Substep(1), BroadphasePassKind::Residual]
                );
            }
            let tick_after_first = broadphase_trace(&traced).unwrap().last_tick().unwrap();
            traced.step().unwrap();
            {
                let t = broadphase_trace(&traced).unwrap();
                assert_eq!(t.last_tick(), Some(tick_after_first + 1));
                assert_eq!(t.samples().len(), 2);
                assert_eq!(t.last_tick_samples().count(), 2);
                assert_eq!(t.dropped(), 4);
                let retained: Vec<BroadphaseSample> = t.last_tick_samples().copied().collect();
                assert_eq!(retained.len(), 2);
                assert_eq!(retained[0].tick, tick_after_first + 1);
                assert_eq!(retained[0].pass, BroadphasePassKind::Substep(1));
                assert_eq!(retained[1].tick, tick_after_first + 1);
                assert_eq!(retained[1].pass, BroadphasePassKind::Residual);
                assert_eq!(
                    t.last_tick_totals(),
                    BroadphaseTotals {
                        sweep_count: 2,
                        interval_checks: retained[0].interval_checks + retained[1].interval_checks,
                        overlap_checks: retained[0].overlap_checks + retained[1].overlap_checks,
                        surviving_pairs: u64::from(retained[0].surviving_pairs)
                            + u64::from(retained[1].surviving_pairs),
                    }
                );
            }

            let drained = broadphase_trace_mut(&mut traced).unwrap().drain();
            assert_eq!(drained.len(), 2);
            assert_eq!(
                broadphase_trace(&traced)
                    .unwrap()
                    .last_tick_samples()
                    .count(),
                0
            );
            broadphase_trace_mut(&mut traced).unwrap().clear();
            assert_eq!(broadphase_trace(&traced).unwrap().last_tick(), None);

            // `max_samples = 0`: counts drops without storing samples.
            attach_broadphase_trace_with_limit(&mut traced, 0);
            traced.step().unwrap();
            {
                let t = broadphase_trace(&traced).unwrap();
                assert!(t.samples().is_empty());
                assert_eq!(t.dropped(), 3);
                assert_eq!(t.last_tick_totals(), BroadphaseTotals::default());
            }

            // Detach returns observer and leaves simulation detached.
            let detached = detach_broadphase_trace(&mut traced);
            assert!(detached.is_some());
            assert!(broadphase_trace(&traced).is_none());
        }

        // `BroadphaseSample::hash_into` distinguishes every single field and enum variant.
        let hash_of = |s: BroadphaseSample| {
            let mut h = Fnv1a64::new();
            s.hash_into(&mut h);
            h.finish()
        };
        let base = BroadphaseSample {
            tick: 1,
            pass: BroadphasePassKind::Substep(0),
            sweep_axis: BroadphaseAxis::X,
            body_count: 10,
            interval_checks: 9,
            overlap_checks: 0,
            surviving_pairs: 0,
        };
        let variants = [
            BroadphaseSample { tick: 2, ..base },
            BroadphaseSample {
                pass: BroadphasePassKind::Substep(1),
                ..base
            },
            BroadphaseSample {
                pass: BroadphasePassKind::Residual,
                ..base
            },
            BroadphaseSample {
                sweep_axis: BroadphaseAxis::Y,
                ..base
            },
            BroadphaseSample {
                sweep_axis: BroadphaseAxis::Z,
                ..base
            },
            BroadphaseSample {
                body_count: 11,
                ..base
            },
            BroadphaseSample {
                interval_checks: 10,
                ..base
            },
            BroadphaseSample {
                overlap_checks: 1,
                ..base
            },
            BroadphaseSample {
                surviving_pairs: 1,
                ..base
            },
        ];
        let base_h = hash_of(base);
        for (idx, v) in variants.iter().enumerate() {
            assert_ne!(
                base_h,
                hash_of(*v),
                "hash_into variant {idx} collided with base"
            );
        }
        assert_ne!(hash_of(variants[1]), hash_of(variants[2]));
        assert_ne!(hash_of(variants[3]), hash_of(variants[4]));
    }
}

#[test]
fn issue_338_level_stack_and_positional_projection_contracts() {
    use scrim_core::{Entity, Sim};
    use scrim_physics::{
        ANGULAR_PLUGIN, AngularBody, CONSTRAINTS_PLUGIN, DistanceConstraint, PLUGIN,
    };

    let run_level_stack = |n: usize,
                           substeps: u32,
                           solver_iterations: u32,
                           top_mass: f32,
                           ticks: u64,
                           use_angular: bool,
                           add_unrelated_constraint: bool|
     -> (Vec<Vec3>, f32, f32, f32, u32) {
        let mut app = App::new();
        app.tick_hz = 60;
        if use_angular {
            app.plugin(&ANGULAR_PLUGIN);
        } else {
            app.plugin(&PLUGIN);
        }
        if add_unrelated_constraint {
            app.plugin(&CONSTRAINTS_PLUGIN);
        }
        let mut sim = app.build(&Config::default()).unwrap();
        {
            let mut cfg = sim.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.floor_y = Some(0.0);
            cfg.substeps = substeps;
            cfg.solver_iterations = solver_iterations;
        }
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let e = sim.world.spawn();
            let p = Vec3::Y * (0.125 + 0.25 * (i as f32));
            sim.world.insert(e, Transform::from_translation(p));
            sim.world.insert(e, Collider::cuboid(0.25, 0.125, 0.25));
            let mass = if i + 1 == n { top_mass } else { 1.0 };
            sim.world.insert(e, RigidBody::dynamic(mass));
            if use_angular {
                sim.world.insert(
                    e,
                    AngularBody::solid_box(mass, Vec3::new(0.25, 0.125, 0.25)),
                );
            }
            ids.push(e);
        }
        if add_unrelated_constraint {
            let bob = sim.world.spawn();
            sim.world
                .insert(bob, Transform::from_translation(Vec3::new(10.0, 1.0, 0.0)));
            sim.world.insert(bob, Collider::sphere(0.1));
            sim.world.insert(bob, RigidBody::dynamic(1.0));
            sim.world.insert(
                bob,
                DistanceConstraint::new_max_length(0.8)
                    .with_target_point(Vec3::new(10.0, 2.0, 0.0)),
            );
        }

        let mid = ticks / 2;
        sim.steps(mid).unwrap();
        let snap = sim.snapshot();
        sim.steps(ticks - mid).unwrap();
        let final_hash = sim.hash().unwrap();

        let transforms: Vec<Vec3> = {
            let col = sim.world.try_column::<Transform>().unwrap();
            ids.iter()
                .map(|&e| col.get(e).unwrap().translation)
                .collect()
        };
        let top = transforms[n - 1].y + 0.125;
        let base = transforms[0].y - 0.125;
        let tel = sim
            .world
            .try_resource::<PhysicsTelemetry>()
            .unwrap()
            .clone();

        // Every box in a vertical rest stack must stay grounded and strictly ordered.
        {
            let rbs = sim.world.try_column::<RigidBody>().unwrap();
            for (i, &e) in ids.iter().enumerate() {
                assert!(
                    rbs.get(e).unwrap().grounded,
                    "box {i}/{n} should be grounded after {ticks} ticks"
                );
                if i > 0 {
                    let gap = transforms[i].y - transforms[i - 1].y;
                    assert!(
                        gap >= 0.23,
                        "box {i}/{n} collapsed into box {}: dy={gap}",
                        i - 1
                    );
                }
            }
        }

        // Snapshot/restore mid-stack parity must be bit-exact.
        sim.restore(&snap).unwrap();
        sim.steps(ticks - mid).unwrap();
        assert_eq!(
            sim.hash().unwrap(),
            final_hash,
            "mid-stack snapshot/restore hash diverged"
        );

        (
            transforms,
            top,
            base,
            tel.max_penetration,
            tel.contact_count,
        )
    };

    // A. Exact Issue #338 reproducer: 12 x (0.50 x 0.25 x 0.50 m) cuboids at defaults for 600 ticks.
    let (pos_12, top_12, base_12, max_pen_12, contacts_12) =
        run_level_stack(12, 2, 6, 1.0, 600, false, false);
    assert!(
        (2.93..=3.01).contains(&top_12),
        "12-box stack top out of expected range: {top_12}"
    );
    assert!(
        (-0.012..=0.002).contains(&base_12),
        "12-box stack base sunk too far: {base_12}"
    );
    assert!(
        max_pen_12 <= 0.012,
        "12-box stack residual penetration too large: {max_pen_12}"
    );
    assert_eq!(
        contacts_12, 12,
        "12-box stack must retain 12 distinct support contacts (no multi-box overlap)"
    );

    // B. Control table across heights (1, 4, 8, 16), max iterations (32), and heavy top (10:1).
    for &(n, min_top, max_allowed_pen) in &[
        (1usize, 0.244_f32, 0.006_f32),
        (4, 0.980, 0.008),
        (8, 1.960, 0.010),
        (16, 3.880, 0.016),
    ] {
        let (_, top, _, mp, nc) = run_level_stack(n, 2, 6, 1.0, 600, false, false);
        assert!(
            top >= min_top,
            "{n}-box stack sagged below {min_top}: top={top}"
        );
        assert!(
            mp <= max_allowed_pen,
            "{n}-box stack max_penetration={mp} exceeded {max_allowed_pen}"
        );
        assert_eq!(nc, n as u32, "{n}-box stack expected {n} distinct contacts");
    }
    let (_, top_32, _, mp_32, nc_32) = run_level_stack(12, 2, 32, 1.0, 600, false, false);
    assert!(top_32 >= 2.96, "12-box iters=32 top={top_32}");
    assert!(mp_32 <= 0.006, "12-box iters=32 max_pen={mp_32}");
    assert_eq!(nc_32, 12);

    let (_, top_heavy, _, mp_heavy, nc_heavy) = run_level_stack(12, 2, 6, 10.0, 600, false, false);
    assert!(top_heavy >= 2.85, "12-box 10:1 heavy top={top_heavy}");
    assert!(mp_heavy <= 0.020, "12-box 10:1 heavy max_pen={mp_heavy}");
    assert_eq!(nc_heavy, 12);

    // C. ANGULAR_PLUGIN 12-box stack + CONSTRAINTS_PLUGIN unconstrained-island parity.
    let (pos_ang, top_ang, _, mp_ang, nc_ang) = run_level_stack(12, 2, 6, 1.0, 600, true, false);
    assert!(top_ang >= 2.93, "angular 12-box stack top={top_ang}");
    assert!(mp_ang <= 0.012, "angular 12-box stack max_pen={mp_ang}");
    assert_eq!(nc_ang, 12);

    // Under ANGULAR_PLUGIN both worlds use f64 velocity PGS, so an unrelated DistanceConstraint
    // must keep the unconstrained 12-box stack bit-identical.
    let (pos_ang_with_con, _, _, _, _) = run_level_stack(12, 2, 6, 1.0, 600, true, true);
    for (i, (&a, &b)) in pos_ang_with_con.iter().zip(&pos_ang).enumerate() {
        assert_eq!(
            (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()),
            (b.x.to_bits(), b.y.to_bits(), b.z.to_bits()),
            "unrelated DistanceConstraint altered unconstrained angular stack box {i}"
        );
    }

    // Under linear PLUGIN, active constraints promote step 2d velocity PGS from f32 to f64,
    // so stack transforms agree within 10 µm without stack degradation.
    let (pos_12_with_con, top_con, _, mp_con, nc_con) =
        run_level_stack(12, 2, 6, 1.0, 600, false, true);
    assert!(
        top_con >= 2.93,
        "constrained-world linear stack top={top_con}"
    );
    assert!(
        mp_con <= 0.012,
        "constrained-world linear stack mp={mp_con}"
    );
    assert_eq!(nc_con, 12);
    for (i, (&a, &b)) in pos_12_with_con.iter().zip(&pos_12).enumerate() {
        assert!(
            (a - b).length() < 1.0e-5,
            "box {i} drifted with unrelated DistanceConstraint: {a:?} vs {b:?}"
        );
    }

    // D. `baumgarte == 0.0` control and isolated single-contact exact `baumgarte = 0.25` parity.
    let app = physics_app(60);
    {
        let mut s0 = default_sim(&app);
        {
            let mut cfg = s0.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = Some(0.0);
            cfg.substeps = 1;
            cfg.baumgarte = 0.0;
        }
        let b = s0.world.spawn();
        let init_pos = Vec3::new(0.0, 0.398, 0.0); // 0.102m overlap into floor_y=0
        s0.world.insert(b, Transform::from_translation(init_pos));
        s0.world.insert(b, Collider::cuboid(0.5, 0.5, 0.5));
        s0.world.insert(b, RigidBody::dynamic(1.0));
        s0.step().unwrap();
        let after = s0
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(b)
            .unwrap()
            .translation;
        assert_eq!(
            after, init_pos,
            "baumgarte=0.0 must not move overlapping body"
        );
    }
    {
        let mut s1 = default_sim(&app);
        {
            let mut cfg = s1.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = Some(0.0);
            cfg.substeps = 1;
            cfg.baumgarte = 0.25;
            cfg.slop = 0.002;
        }
        let b = s1.world.spawn();
        let init_y = 0.398_f32; // depth = 0.5 - 0.398 = 0.102 -> (depth - slop) * 0.25 = 0.025
        s1.world
            .insert(b, Transform::from_translation(Vec3::new(0.0, init_y, 0.0)));
        s1.world.insert(b, Collider::cuboid(0.5, 0.5, 0.5));
        s1.world.insert(b, RigidBody::dynamic(1.0));
        s1.step().unwrap();
        let after_y = s1
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(b)
            .unwrap()
            .translation
            .y;
        assert!(
            (after_y - (init_y + 0.025)).abs() < 1e-6,
            "isolated contact must honor exact baumgarte fraction: got {after_y}, expected {}",
            init_y + 0.025
        );
    }

    // E. Static vise stability (infeasible opposing contacts): symmetric stays centered,
    //    asymmetric converges smoothly to center without unilateral wall ejection or NaN.
    for &(label, start_x, max_final_abs_x) in &[
        ("symmetric vise", 0.0_f32, 1.0e-6_f32),
        ("asymmetric vise", 0.05_f32, 1.0e-3_f32),
    ] {
        let mut sv = default_sim(&app);
        {
            let mut cfg = sv.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = None;
            cfg.substeps = 2;
            cfg.solver_iterations = 6;
        }
        // Static left wall x in [-1.4, -0.4], static right wall x in [0.4, 1.4] -> gap = 0.8m.
        let wl = sv.world.spawn();
        sv.world
            .insert(wl, Transform::from_translation(Vec3::new(-0.9, 0.0, 0.0)));
        sv.world.insert(wl, Collider::cuboid(0.5, 2.0, 2.0));
        sv.world.insert(wl, RigidBody::static_body());

        let wr = sv.world.spawn();
        sv.world
            .insert(wr, Transform::from_translation(Vec3::new(0.9, 0.0, 0.0)));
        sv.world.insert(wr, Collider::cuboid(0.5, 2.0, 2.0));
        sv.world.insert(wr, RigidBody::static_body());

        // Dynamic 1.0m-wide cuboid crushed inside the 0.8m gap (0.10m overlap per side at x=0).
        let dyn_box = sv.world.spawn();
        sv.world.insert(
            dyn_box,
            Transform::from_translation(Vec3::new(start_x, 0.0, 0.0)),
        );
        sv.world.insert(dyn_box, Collider::cuboid(0.5, 0.5, 0.5));
        sv.world.insert(dyn_box, RigidBody::dynamic(1.0));

        sv.steps(60).unwrap();
        let pos = sv
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(dyn_box)
            .unwrap()
            .translation;
        assert!(pos.is_finite(), "{label} produced non-finite pose: {pos:?}");
        assert!(
            pos.x.abs() <= max_final_abs_x,
            "{label} drifted away from center: pos={pos:?} (limit={max_final_abs_x})"
        );
    }

    // F. 60-degree static wedge exact vertical projection with zero lateral bias.
    {
        let mut sw = default_sim(&app);
        {
            let mut cfg = sw.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = None;
            cfg.substeps = 1;
            cfg.baumgarte = 1.0;
            cfg.slop = 0.0;
        }
        // Two walls tilted +-30 deg from horizontal so inward normals are (+-0.5, sqrt(3)/2, 0).
        let angle = std::f32::consts::FRAC_PI_6;
        let depth = 0.05_f32;
        let half_h = 0.5_f32;
        let radius = 0.5_f32;
        let dist_center = half_h + radius - depth;
        for sign in [-1.0_f32, 1.0_f32] {
            let nx = sign * 0.5_f32;
            let ny = 0.5_f32 * 3.0_f32.sqrt();
            let w = sw.world.spawn();
            sw.world.insert(
                w,
                Transform {
                    translation: Vec3::new(-nx * dist_center, -ny * dist_center, 0.0),
                    rotation: scrim_math::spatial::quat_from_rotation_z(-sign * angle),
                    scale: Vec3::ONE,
                },
            );
            sw.world.insert(w, Collider::cuboid(4.0, half_h, 2.0));
            sw.world.insert(w, RigidBody::static_body());
        }
        let sphere = sw.world.spawn();
        sw.world.insert(sphere, Transform::default());
        sw.world.insert(sphere, Collider::sphere(radius));
        sw.world.insert(sphere, RigidBody::dynamic(1.0));

        sw.step().unwrap();
        let pos = sw
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(sphere)
            .unwrap()
            .translation;
        let expected_y = depth / (0.5_f32 * 3.0_f32.sqrt());
        assert!(
            pos.x.abs() < 1e-5,
            "60-deg wedge should stay centered in X: {pos:?}"
        );
        assert!(
            (pos.y - expected_y).abs() < 1e-4,
            "60-deg wedge lift mismatch: got {}, expected {expected_y}",
            pos.y
        );
    }

    // G. Elastic bounce restitution check (verifies step 2d velocity PGS is unaffected).
    {
        let mut sb = default_sim(&app);
        {
            let mut cfg = sb.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.floor_y = Some(0.0);
        }
        let ball = sb.world.spawn();
        sb.world
            .insert(ball, Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)));
        sb.world.insert(ball, Collider::sphere(0.5));
        sb.world.insert(
            ball,
            RigidBody::dynamic(1.0)
                .with_restitution(0.8)
                .with_damping(0.0),
        );
        let mut hit_bottom = false;
        let mut rebound_peak = 0.0_f32;
        for _ in 0..120 {
            sb.step().unwrap();
            let y = sb
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(ball)
                .unwrap()
                .translation
                .y;
            if y < 0.65 {
                hit_bottom = true;
            } else if hit_bottom && y > rebound_peak {
                rebound_peak = y;
            }
        }
        // Drop from center 2.0 (1.5m above floor) with e=0.8 -> expected rebound peak ~0.5 + 0.64*1.5 = 1.46m.
        assert!(
            hit_bottom && rebound_peak > 1.30 && rebound_peak < 1.60,
            "elastic bounce peak out of range: hit_bottom={hit_bottom}, rebound_peak={rebound_peak}"
        );
    }

    // H. Cross-island bit-identity: distant infeasible static vises (`depth = 0.1` and `5.0`)
    //    and a distant high-depth falling body must not alter a 12-box stack by even 1 ULP
    //    at either `solver_iterations = 6` or `solver_iterations = 32`.
    for &iters in &[6u32, 32u32] {
        let build_stack_sim = |extra_mode: u8| -> (Sim, Vec<Entity>) {
            let mut a = App::new();
            a.tick_hz = 60;
            a.plugin(&PLUGIN);
            let mut s = a.build(&Config::default()).unwrap();
            {
                let mut cfg = s.world.try_resource_mut::<PhysicsConfig>().unwrap();
                cfg.floor_y = Some(0.0);
                cfg.substeps = 2;
                cfg.solver_iterations = iters;
            }
            let mut ids = Vec::with_capacity(12);
            for i in 0..12 {
                let e = s.world.spawn();
                s.world.insert(
                    e,
                    Transform::from_translation(Vec3::Y * (0.125 + 0.25 * (i as f32))),
                );
                s.world.insert(e, Collider::cuboid(0.25, 0.125, 0.25));
                s.world.insert(e, RigidBody::dynamic(1.0));
                ids.push(e);
            }
            if extra_mode == 1 {
                // Two distant infeasible static vises: depth = 0.1m at x=50 and depth = 5.0m at x=80.
                for &(cx, half_w, gap_half) in &[(50.0_f32, 0.5_f32, 0.4_f32), (80.0, 6.0, 1.0)] {
                    for sign in [-1.0_f32, 1.0_f32] {
                        let w = s.world.spawn();
                        s.world.insert(
                            w,
                            Transform::from_translation(Vec3::new(
                                cx + sign * (gap_half + 0.5),
                                10.0,
                                0.0,
                            )),
                        );
                        s.world.insert(w, Collider::cuboid(0.5, 8.0, 2.0));
                        s.world.insert(w, RigidBody::static_body());
                    }
                    let d = s.world.spawn();
                    s.world
                        .insert(d, Transform::from_translation(Vec3::new(cx, 10.0, 0.0)));
                    s.world.insert(d, Collider::cuboid(half_w, 0.5, 0.5));
                    s.world.insert(d, RigidBody::dynamic(1.0));
                }
            } else if extra_mode == 2 {
                // Distant deep-overlapping heavy body at x = 200m.
                let b = s.world.spawn();
                s.world
                    .insert(b, Transform::from_translation(Vec3::new(200.0, -2.0, 0.0)));
                s.world.insert(b, Collider::cuboid(1.0, 1.0, 1.0));
                s.world.insert(b, RigidBody::dynamic(50.0));
            }
            s.steps(180).unwrap();
            (s, ids)
        };

        let (s_iso, ids_iso) = build_stack_sim(0);
        let (s_vise, ids_vise) = build_stack_sim(1);
        let (s_far, ids_far) = build_stack_sim(2);
        let col_iso = s_iso.world.try_column::<Transform>().unwrap();
        let col_vise = s_vise.world.try_column::<Transform>().unwrap();
        let col_far = s_far.world.try_column::<Transform>().unwrap();
        for i in 0..12 {
            let p0 = col_iso.get(ids_iso[i]).unwrap().translation;
            let p1 = col_vise.get(ids_vise[i]).unwrap().translation;
            let p2 = col_far.get(ids_far[i]).unwrap().translation;
            assert_eq!(
                (p1.x.to_bits(), p1.y.to_bits(), p1.z.to_bits()),
                (p0.x.to_bits(), p0.y.to_bits(), p0.z.to_bits()),
                "distant infeasible vise perturbed stack box {i} at iters={iters}: {p1:?} vs {p0:?}"
            );
            assert_eq!(
                (p2.x.to_bits(), p2.y.to_bits(), p2.z.to_bits()),
                (p0.x.to_bits(), p0.y.to_bits(), p0.z.to_bits()),
                "distant heavy body perturbed stack box {i} at iters={iters}: {p2:?} vs {p0:?}"
            );
        }
    }

    // I. Non-trivial mixed CONSTRAINTS_PLUGIN partitioning: live contacting rigid tether,
    //    2-body dynamic-dynamic rod with 2-hop stacked unconstrained riders, Static-owner ->
    //    Dynamic-target constraint with an unconstrained rider, compliant spring constraint,
    //    disabled DistanceConstraint (`enabled = false`) on a stack box, and untouched `-0.0`
    //    dynamic body sharing a world with an unconstrained 12-box stack.
    {
        let build_mixed_con = |include_stack: bool,
                               with_constraints: bool,
                               disabled_con_on_stack: bool|
         -> (Vec<Vec3>, Vec<Vec3>, Option<Vec3>) {
            let mut a = App::new();
            a.tick_hz = 60;
            a.plugin(&ANGULAR_PLUGIN);
            if with_constraints || disabled_con_on_stack {
                a.plugin(&CONSTRAINTS_PLUGIN);
            }
            let mut s = a.build(&Config::default()).unwrap();
            {
                let mut cfg = s.world.try_resource_mut::<PhysicsConfig>().unwrap();
                cfg.floor_y = Some(0.0);
                cfg.substeps = 2;
                cfg.solver_iterations = 6;
            }
            let mut stack_ids = Vec::new();
            let mut neg_zero_body = None;
            if include_stack {
                for i in 0..12 {
                    let e = s.world.spawn();
                    s.world.insert(
                        e,
                        Transform::from_translation(Vec3::Y * (0.125 + 0.25 * (i as f32))),
                    );
                    s.world.insert(e, Collider::cuboid(0.25, 0.125, 0.25));
                    s.world.insert(e, RigidBody::dynamic(1.0));
                    s.world
                        .insert(e, AngularBody::solid_box(1.0, Vec3::new(0.25, 0.125, 0.25)));
                    if disabled_con_on_stack && i == 5 {
                        let mut dc = DistanceConstraint::new_max_length(0.5)
                            .with_target_point(Vec3::new(0.0, 5.0, 0.0));
                        dc.enabled = false;
                        s.world.insert(e, dc);
                    }
                    stack_ids.push(e);
                }
                // Untouched airborne zero-gravity dynamic body at `-0.0` X to verify `-0.0` parity.
                let nz = s.world.spawn();
                s.world
                    .insert(nz, Transform::from_translation(Vec3::new(-0.0, 20.0, 0.0)));
                let mut nz_rb = RigidBody::dynamic(1.0);
                nz_rb.gravity_scale = 0.0;
                s.world.insert(nz, nz_rb);
                s.world.insert(nz, Collider::sphere(0.1));
                neg_zero_body = Some(nz);
            }

            let mut constrained_bodies = Vec::new();
            if with_constraints {
                // 1) Rigid world tether on a floor-contacting sphere.
                let b1 = s.world.spawn();
                s.world
                    .insert(b1, Transform::from_translation(Vec3::new(10.0, 0.08, 0.0)));
                s.world.insert(b1, Collider::sphere(0.12));
                s.world.insert(b1, RigidBody::dynamic(1.0));
                s.world.insert(
                    b1,
                    DistanceConstraint::new_max_length(0.5)
                        .with_target_point(Vec3::new(10.6, 0.4, 0.0)),
                );
                constrained_bodies.push(b1);

                // 2) Dynamic-dynamic rod bridging two floor-contacting dynamic boxes, with a 2-hop
                //    unconstrained dynamic rider stack (`rider_2` -> `rider_2_top`) atop `b2`.
                let b2 = s.world.spawn();
                s.world
                    .insert(b2, Transform::from_translation(Vec3::new(14.0, 0.10, 0.0)));
                s.world.insert(b2, Collider::cuboid(0.2, 0.12, 0.2));
                s.world.insert(b2, RigidBody::dynamic(1.0));
                let b3 = s.world.spawn();
                s.world
                    .insert(b3, Transform::from_translation(Vec3::new(14.8, 0.10, 0.0)));
                s.world.insert(b3, Collider::cuboid(0.2, 0.12, 0.2));
                s.world.insert(b3, RigidBody::dynamic(1.0));
                s.world.insert(
                    b2,
                    DistanceConstraint::new_fixed_length(0.8).with_target_entity(b3),
                );
                let rider_2 = s.world.spawn();
                s.world.insert(
                    rider_2,
                    Transform::from_translation(Vec3::new(14.0, 0.34, 0.0)),
                );
                s.world.insert(rider_2, Collider::cuboid(0.2, 0.12, 0.2));
                s.world.insert(rider_2, RigidBody::dynamic(1.0));
                let rider_2_top = s.world.spawn();
                s.world.insert(
                    rider_2_top,
                    Transform::from_translation(Vec3::new(14.0, 0.58, 0.0)),
                );
                s.world
                    .insert(rider_2_top, Collider::cuboid(0.2, 0.12, 0.2));
                s.world.insert(rider_2_top, RigidBody::dynamic(1.0));
                constrained_bodies.extend([b2, b3, rider_2, rider_2_top]);

                // 3) Static-owner -> Dynamic-target constraint on a floor-contacting box with an
                //    unconstrained dynamic rider stacked directly on top.
                let anchor = s.world.spawn();
                s.world.insert(
                    anchor,
                    Transform::from_translation(Vec3::new(18.0, 0.5, 0.0)),
                );
                s.world.insert(anchor, RigidBody::static_body());
                let b4 = s.world.spawn();
                s.world
                    .insert(b4, Transform::from_translation(Vec3::new(18.6, 0.10, 0.0)));
                s.world.insert(b4, Collider::cuboid(0.2, 0.12, 0.2));
                s.world.insert(b4, RigidBody::dynamic(1.0));
                s.world.insert(
                    anchor,
                    DistanceConstraint::new_max_length(0.8).with_target_entity(b4),
                );
                let rider_4 = s.world.spawn();
                s.world.insert(
                    rider_4,
                    Transform::from_translation(Vec3::new(18.6, 0.34, 0.0)),
                );
                s.world.insert(rider_4, Collider::cuboid(0.2, 0.12, 0.2));
                s.world.insert(rider_4, RigidBody::dynamic(1.0));
                constrained_bodies.extend([b4, rider_4]);

                // 4) Compliant spring constraint on a floor-contacting body.
                let b5 = s.world.spawn();
                s.world
                    .insert(b5, Transform::from_translation(Vec3::new(22.0, 0.08, 0.0)));
                s.world.insert(b5, Collider::sphere(0.12));
                s.world.insert(b5, RigidBody::dynamic(1.0));
                s.world.insert(
                    b5,
                    DistanceConstraint::new_max_length(0.5)
                        .with_target_point(Vec3::new(22.6, 0.4, 0.0))
                        .with_compliance(0.02)
                        .with_damping(1.0),
                );
                constrained_bodies.push(b5);
            }

            s.steps(180).unwrap();
            let col = s.world.try_column::<Transform>().unwrap();
            let con_pos: Vec<Vec3> = constrained_bodies
                .iter()
                .map(|&cb| col.get(cb).unwrap().translation)
                .collect();
            for &p in &con_pos {
                assert!(
                    p.is_finite() && p.y >= 0.05,
                    "constrained body or rider bad pose: {p:?}"
                );
            }
            let stack_pos = stack_ids
                .iter()
                .map(|&e| col.get(e).unwrap().translation)
                .collect();
            let nz_pos = neg_zero_body.map(|nz| col.get(nz).unwrap().translation);
            (stack_pos, con_pos, nz_pos)
        };

        let (st_free, _, nz_free) = build_mixed_con(true, false, false);
        let (st_con, con_mixed, nz_con) = build_mixed_con(true, true, false);
        let (_, con_iso, _) = build_mixed_con(false, true, false);
        let (st_disabled_only, _, _) = build_mixed_con(true, false, true);
        let (st_disabled_and_other, _, _) = build_mixed_con(true, true, true);

        for i in 0..12 {
            let expected = (
                st_free[i].x.to_bits(),
                st_free[i].y.to_bits(),
                st_free[i].z.to_bits(),
            );
            assert_eq!(
                (
                    st_con[i].x.to_bits(),
                    st_con[i].y.to_bits(),
                    st_con[i].z.to_bits()
                ),
                expected,
                "enabled contacting DistanceConstraints perturbed unconstrained stack box {i}"
            );
            assert_eq!(
                (
                    st_disabled_only[i].x.to_bits(),
                    st_disabled_only[i].y.to_bits(),
                    st_disabled_only[i].z.to_bits()
                ),
                expected,
                "disabled DistanceConstraint on stack box altered NAPGS stack box {i}"
            );
            assert_eq!(
                (
                    st_disabled_and_other[i].x.to_bits(),
                    st_disabled_and_other[i].y.to_bits(),
                    st_disabled_and_other[i].z.to_bits()
                ),
                expected,
                "disabled stack DistanceConstraint alongside unrelated enabled constraint altered box {i}"
            );
        }
        assert_eq!(con_mixed.len(), con_iso.len());
        for (i, (&m, &iso)) in con_mixed.iter().zip(&con_iso).enumerate() {
            assert_eq!(
                (m.x.to_bits(), m.y.to_bits(), m.z.to_bits()),
                (iso.x.to_bits(), iso.y.to_bits(), iso.z.to_bits()),
                "unconstrained stack perturbed constrained island body/rider {i}"
            );
        }
        let nz_free = nz_free.unwrap();
        let nz_con = nz_con.unwrap();
        assert_eq!(
            nz_con.x.to_bits(),
            nz_free.x.to_bits(),
            "untouched dynamic body `-0.0` sign bit must match across constraint/non-constraint paths"
        );
        assert!(nz_con.x.is_sign_negative());

        // Direct 2-hop `uf_union` propagation + anti-double-projection tick-1 oracle:
        // `base` has a slack enabled `DistanceConstraint`; `rider_1` and `rider_2` are stacked
        // directly on top with NO constraints. `uf_union` must propagate the constrained island
        // through `(base, rider_1)` -> `(rider_1, rider_2)` so the result is bit-identical to
        // constraining all three directly (and never double-projects `rider_1` or `base`).
        let run_two_hop_oracle = |constrain_riders: bool| -> [Vec3; 3] {
            let mut a = App::new();
            a.tick_hz = 60;
            a.plugin(&PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
            let mut s = a.build(&Config::default()).unwrap();
            {
                let mut cfg = s.world.try_resource_mut::<PhysicsConfig>().unwrap();
                cfg.gravity = Vec3::ZERO;
                cfg.floor_y = Some(0.0);
                cfg.substeps = 1;
                cfg.baumgarte = 0.25;
                cfg.slop = 0.002;
            }
            let base = s.world.spawn();
            s.world.insert(
                base,
                Transform::from_translation(Vec3::new(0.0, 0.105, 0.0)),
            ); // floor depth = 0.020
            s.world.insert(base, Collider::cuboid(0.25, 0.125, 0.25));
            s.world.insert(base, RigidBody::dynamic(1.0));
            s.world.insert(
                base,
                DistanceConstraint::new_max_length(5.0).with_target_point(Vec3::new(0.0, 5.0, 0.0)),
            );

            let rider_1 = s.world.spawn();
            s.world.insert(
                rider_1,
                Transform::from_translation(Vec3::new(0.0, 0.335, 0.0)),
            ); // pair depth = 0.020
            s.world.insert(rider_1, Collider::cuboid(0.25, 0.125, 0.25));
            s.world.insert(rider_1, RigidBody::dynamic(1.0));

            let rider_2 = s.world.spawn();
            s.world.insert(
                rider_2,
                Transform::from_translation(Vec3::new(0.0, 0.543, 0.0)),
            ); // pair depth = 0.042
            s.world.insert(rider_2, Collider::cuboid(0.25, 0.125, 0.25));
            s.world.insert(rider_2, RigidBody::dynamic(1.0));

            if constrain_riders {
                for r in [rider_1, rider_2] {
                    s.world.insert(
                        r,
                        DistanceConstraint::new_max_length(5.0)
                            .with_target_point(Vec3::new(0.0, 5.0, 0.0)),
                    );
                }
            }

            s.step().unwrap();
            let col = s.world.try_column::<Transform>().unwrap();
            [
                col.get(base).unwrap().translation,
                col.get(rider_1).unwrap().translation,
                col.get(rider_2).unwrap().translation,
            ]
        };
        let prop_via_uf = run_two_hop_oracle(false);
        let prop_direct = run_two_hop_oracle(true);
        for i in 0..3 {
            assert_eq!(
                (
                    prop_via_uf[i].x.to_bits(),
                    prop_via_uf[i].y.to_bits(),
                    prop_via_uf[i].z.to_bits()
                ),
                (
                    prop_direct[i].x.to_bits(),
                    prop_direct[i].y.to_bits(),
                    prop_direct[i].z.to_bits()
                ),
                "2-hop uf_union propagation diverged on body {i}: {:?} vs {:?}",
                prop_via_uf[i],
                prop_direct[i]
            );
        }
        // Anti-double-projection & coupled-island bounds: single-pass Step 2 GS lifts `base`
        // by exact `rhs_floor = 0.0045m` to `0.1095m` (double-projection would overshoot ~0.114m),
        // and coupled propagation lifts `rider_2` to `~0.5566m` (without `uf_union`, isolated NAPGS
        // on `(rider_1, rider_2)` would leave `rider_2` near `0.548m`).
        assert!(
            (prop_via_uf[0].y - 0.1095).abs() < 1.0e-4,
            "base double-projected or unprojected: {:?}",
            prop_via_uf[0]
        );
        assert!(
            prop_via_uf[2].y > 0.554 && prop_via_uf[2].y < 0.562,
            "rider_2 did not ride coupled constrained island: {:?}",
            prop_via_uf
        );
    }

    // J. Asymmetric vise tick-1 direction/step check, `baumgarte = 1.0` vise controls,
    //    and 2-box multi-body static vise symmetry.
    {
        // Tick-1 asymmetric vise: start at x = +0.05 -> dL = 0.05, dR = 0.15 -> must step toward 0
        // by exact `0.5 * baumgarte * (dL - dR) = 0.5 * 0.25 * (-0.10) = -0.0125` on substep 1.
        let mut s_asym1 = default_sim(&app);
        {
            let mut cfg = s_asym1.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = None;
            cfg.substeps = 1;
            cfg.baumgarte = 0.25;
            cfg.slop = 0.002;
        }
        for sx in [-0.9_f32, 0.9_f32] {
            let w = s_asym1.world.spawn();
            s_asym1
                .world
                .insert(w, Transform::from_translation(Vec3::new(sx, 0.0, 0.0)));
            s_asym1.world.insert(w, Collider::cuboid(0.5, 2.0, 2.0));
            s_asym1.world.insert(w, RigidBody::static_body());
        }
        let db = s_asym1.world.spawn();
        s_asym1
            .world
            .insert(db, Transform::from_translation(Vec3::new(0.05, 0.0, 0.0)));
        s_asym1.world.insert(db, Collider::cuboid(0.5, 0.5, 0.5));
        s_asym1.world.insert(db, RigidBody::dynamic(1.0));
        s_asym1.step().unwrap();
        let x1 = s_asym1
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(db)
            .unwrap()
            .translation
            .x;
        assert!(
            (x1 - 0.0375).abs() < 1.0e-4,
            "tick-1 asymmetric vise step mismatch: got {x1}, expected 0.0375"
        );

        // `baumgarte = 1.0` symmetric & asymmetric vise stability.
        for &(start_x, tol) in &[(0.0_f32, 1.0e-6_f32), (0.05_f32, 1.0e-5_f32)] {
            let mut sv1 = default_sim(&app);
            {
                let mut cfg = sv1.world.try_resource_mut::<PhysicsConfig>().unwrap();
                cfg.gravity = Vec3::ZERO;
                cfg.floor_y = None;
                cfg.substeps = 2;
                cfg.baumgarte = 1.0;
                cfg.slop = 0.0;
            }
            for sx in [-0.9_f32, 0.9_f32] {
                let w = sv1.world.spawn();
                sv1.world
                    .insert(w, Transform::from_translation(Vec3::new(sx, 0.0, 0.0)));
                sv1.world.insert(w, Collider::cuboid(0.5, 2.0, 2.0));
                sv1.world.insert(w, RigidBody::static_body());
            }
            let b = sv1.world.spawn();
            sv1.world
                .insert(b, Transform::from_translation(Vec3::new(start_x, 0.0, 0.0)));
            sv1.world.insert(b, Collider::cuboid(0.5, 0.5, 0.5));
            sv1.world.insert(b, RigidBody::dynamic(1.0));
            sv1.steps(30).unwrap();
            let p = sv1
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(b)
                .unwrap()
                .translation;
            assert!(
                p.is_finite() && p.x.abs() <= tol,
                "baumgarte=1.0 vise (start_x={start_x}) failed to center: {p:?}"
            );
        }

        // 2-box multi-body static vise: walls at x in [-1.9,-0.9] and [0.9,1.9], gap = 1.8m,
        // two 1.0m boxes crushed symmetrically at x = -0.45 and +0.45.
        let mut s2v = default_sim(&app);
        {
            let mut cfg = s2v.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = None;
            cfg.substeps = 2;
        }
        for sx in [-1.4_f32, 1.4_f32] {
            let w = s2v.world.spawn();
            s2v.world
                .insert(w, Transform::from_translation(Vec3::new(sx, 0.0, 0.0)));
            s2v.world.insert(w, Collider::cuboid(0.5, 2.0, 2.0));
            s2v.world.insert(w, RigidBody::static_body());
        }
        let bl = s2v.world.spawn();
        s2v.world
            .insert(bl, Transform::from_translation(Vec3::new(-0.45, 0.0, 0.0)));
        s2v.world.insert(bl, Collider::cuboid(0.5, 0.5, 0.5));
        s2v.world.insert(bl, RigidBody::dynamic(1.0));
        let br = s2v.world.spawn();
        s2v.world
            .insert(br, Transform::from_translation(Vec3::new(0.45, 0.0, 0.0)));
        s2v.world.insert(br, Collider::cuboid(0.5, 0.5, 0.5));
        s2v.world.insert(br, RigidBody::dynamic(1.0));
        s2v.steps(60).unwrap();
        let col = s2v.world.try_column::<Transform>().unwrap();
        let pl = col.get(bl).unwrap().translation;
        let pr = col.get(br).unwrap().translation;
        assert!(pl.is_finite() && pr.is_finite());
        assert!(
            (pl.x + pr.x).abs() < 1.0e-5 && pl.x < -0.35 && pr.x > 0.35,
            "2-box vise lost symmetry or ejected: left={pl:?}, right={pr:?}"
        );
    }

    // K. Reversed (top-to-bottom) spawn order on the 12-box stack preserves stability.
    {
        let mut s_rev = default_sim(&app);
        {
            let mut cfg = s_rev.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.floor_y = Some(0.0);
            cfg.substeps = 2;
            cfg.solver_iterations = 6;
        }
        let mut ids = Vec::with_capacity(12);
        for i in (0..12).rev() {
            let e = s_rev.world.spawn();
            s_rev.world.insert(
                e,
                Transform::from_translation(Vec3::Y * (0.125 + 0.25 * (i as f32))),
            );
            s_rev.world.insert(e, Collider::cuboid(0.25, 0.125, 0.25));
            s_rev.world.insert(e, RigidBody::dynamic(1.0));
            ids.push(e);
        }
        s_rev.steps(600).unwrap();
        let col = s_rev.world.try_column::<Transform>().unwrap();
        let top_rev = col.get(ids[0]).unwrap().translation.y + 0.125;
        let base_rev = col.get(ids[11]).unwrap().translation.y - 0.125;
        let tel = s_rev.world.try_resource::<PhysicsTelemetry>().unwrap();
        assert!((2.93..=3.01).contains(&top_rev), "rev top={top_rev}");
        assert!((-0.012..=0.002).contains(&base_rev), "rev base={base_rev}");
        assert!(
            tel.max_penetration <= 0.012,
            "rev mp={}",
            tel.max_penetration
        );
        assert_eq!(tel.contact_count, 12);
    }

    // L. Sub-slop neighbor activation: box 0 rests inside `slop` on floor (`depth = 0.001 <= 0.002`)
    //    while overlapping box 1 above (`depth = 0.042`, `rhs = 0.010`); box 0's floor contact
    //    must engage automatically so box 0 does not sink below `-slop` while box 1 lifts.
    {
        let mut s_sub = default_sim(&app);
        {
            let mut cfg = s_sub.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.gravity = Vec3::ZERO;
            cfg.floor_y = Some(0.0);
            cfg.substeps = 1;
            cfg.baumgarte = 0.25;
            cfg.slop = 0.002;
        }
        let b0 = s_sub.world.spawn();
        s_sub
            .world
            .insert(b0, Transform::from_translation(Vec3::new(0.0, 0.124, 0.0))); // floor depth = 0.001 < slop
        s_sub.world.insert(b0, Collider::cuboid(0.25, 0.125, 0.25));
        s_sub.world.insert(b0, RigidBody::dynamic(1.0));

        let b1 = s_sub.world.spawn();
        s_sub
            .world
            .insert(b1, Transform::from_translation(Vec3::new(0.0, 0.332, 0.0))); // pair depth = 0.042 -> rhs = 0.010
        s_sub.world.insert(b1, Collider::cuboid(0.25, 0.125, 0.25));
        s_sub.world.insert(b1, RigidBody::dynamic(1.0));

        s_sub.step().unwrap();
        let col = s_sub.world.try_column::<Transform>().unwrap();
        let y0 = col.get(b0).unwrap().translation.y;
        let y1 = col.get(b1).unwrap().translation.y;
        // Exact LCP: floor allows at most -0.001 sink (to y0 = 0.123 = 0.125 - slop), and pair separates by +0.010.
        assert!(
            (y0 - 0.123).abs() < 1.0e-5,
            "sub-slop floor contact failed to resist neighbor push: y0={y0}"
        );
        assert!(
            ((y1 - y0) - (0.332 - 0.124 + 0.010)).abs() < 1.0e-5,
            "upper box separation mismatch: y0={y0}, y1={y1}"
        );
    }

    // M. Boundary `(baumgarte, slop)` combinations and extreme `1e9:1` allowed mass ratio
    //    (`1_000_000.0 kg` atop `0.001 kg`). Note: `(baumgarte = 1.0, slop = 0.0)` removes 100%
    //    of overlap down to `0.0`, intentionally dropping resting contacts on alternating substeps
    //    (discrete narrowphase requires nonzero overlap), so it is checked for finite/ordered
    //    stability while `(1.0, 0.002)` and `(0.25, 0.0)` verify tight stack holding.
    for &(b_val, s_val, min_top, max_mp) in &[
        (1.0_f32, 0.002_f32, 2.95_f32, 0.008_f32),
        (0.25_f32, 0.0_f32, 2.95_f32, 0.010_f32),
        (1.0_f32, 0.0_f32, 1.50_f32, 0.20_f32),
    ] {
        let mut s_full = default_sim(&app);
        {
            let mut cfg = s_full.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.floor_y = Some(0.0);
            cfg.substeps = 2;
            cfg.solver_iterations = 6;
            cfg.baumgarte = b_val;
            cfg.slop = s_val;
        }
        let mut ids = Vec::with_capacity(12);
        for i in 0..12 {
            let e = s_full.world.spawn();
            s_full.world.insert(
                e,
                Transform::from_translation(Vec3::Y * (0.125 + 0.25 * (i as f32))),
            );
            s_full.world.insert(e, Collider::cuboid(0.25, 0.125, 0.25));
            s_full.world.insert(e, RigidBody::dynamic(1.0));
            ids.push(e);
        }
        s_full.steps(180).unwrap();
        let col = s_full.world.try_column::<Transform>().unwrap();
        for &e in &ids {
            assert!(col.get(e).unwrap().translation.is_finite());
        }
        let top_full = col.get(ids[11]).unwrap().translation.y + 0.125;
        let tel = s_full.world.try_resource::<PhysicsTelemetry>().unwrap();
        assert!(
            (min_top..=3.01).contains(&top_full) && tel.max_penetration <= max_mp,
            "baumgarte={b_val}/slop={s_val} stack out of bounds: top={top_full}, mp={}",
            tel.max_penetration
        );
    }
    {
        let mut s_ext = default_sim(&app);
        {
            let mut cfg = s_ext.world.try_resource_mut::<PhysicsConfig>().unwrap();
            cfg.floor_y = Some(0.0);
            cfg.substeps = 2;
            cfg.solver_iterations = 6;
        }
        let light = s_ext.world.spawn();
        s_ext.world.insert(
            light,
            Transform::from_translation(Vec3::new(0.0, 0.125, 0.0)),
        );
        s_ext
            .world
            .insert(light, Collider::cuboid(0.25, 0.125, 0.25));
        s_ext.world.insert(light, RigidBody::dynamic(0.001));
        let heavy = s_ext.world.spawn();
        s_ext.world.insert(
            heavy,
            Transform::from_translation(Vec3::new(0.0, 0.375, 0.0)),
        );
        s_ext
            .world
            .insert(heavy, Collider::cuboid(0.25, 0.125, 0.25));
        s_ext.world.insert(heavy, RigidBody::dynamic(1_000_000.0));
        s_ext.steps(60).unwrap();
        let col = s_ext.world.try_column::<Transform>().unwrap();
        let p_light = col.get(light).unwrap().translation;
        let p_heavy = col.get(heavy).unwrap().translation;
        assert!(p_light.is_finite() && p_heavy.is_finite());
        assert!(
            p_light.y > -0.25 && p_heavy.y > 0.0,
            "1e9:1 mass-ratio stack sank unexpectedly: light={p_light:?}, heavy={p_heavy:?}"
        );
    }
}
