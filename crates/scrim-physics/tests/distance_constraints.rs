//! Comprehensive deterministic integration tests for opt-in distance, rope/tether, rod/strut,
//! and 3-DOF ball-socket pin constraints (`CONSTRAINTS_PLUGIN`, `DistanceConstraint`,
//! `ConstraintTrace`, Issue #240).

#![forbid(unsafe_code)]

use scrim_core::glam::{Quat, Vec3};
use scrim_core::{
    App, Config, Ctx, Entity, Error, InputRecord, Overrides, Sim, Time, Transform, reflect,
};
use scrim_math::{dmath, spatial};
use scrim_physics::{
    ANGULAR_PLUGIN, AngularBody, CONSTRAINTS_PLUGIN, CharacterController, Collider,
    ConstraintSample, ConstraintTrace, ContactEvent, DistanceConstraint, PLUGIN, PhysicsConfig,
    RigidBody, SUBSTEP_CONTACTS_PLUGIN, attach_constraint_trace,
    attach_constraint_trace_with_limit, constraint_trace, constraint_trace_mut,
    detach_constraint_trace,
};

fn assert_vec3_bits_eq(actual: Vec3, expected: Vec3, label: &str) {
    assert_eq!(
        [actual.x.to_bits(), actual.y.to_bits(), actual.z.to_bits()],
        [
            expected.x.to_bits(),
            expected.y.to_bits(),
            expected.z.to_bits()
        ],
        "{label}: actual={actual:?} expected={expected:?}"
    );
}

fn assert_quat_bits_eq(actual: Quat, expected: Quat, label: &str) {
    assert_eq!(
        [
            actual.x.to_bits(),
            actual.y.to_bits(),
            actual.z.to_bits(),
            actual.w.to_bits()
        ],
        [
            expected.x.to_bits(),
            expected.y.to_bits(),
            expected.z.to_bits(),
            expected.w.to_bits()
        ],
        "{label}: actual={actual:?} expected={expected:?}"
    );
}

fn assert_tf_bits_eq(actual: &Transform, expected: &Transform, label: &str) {
    assert_vec3_bits_eq(
        actual.translation,
        expected.translation,
        &format!("{label}.translation"),
    );
    assert_quat_bits_eq(
        actual.rotation,
        expected.rotation,
        &format!("{label}.rotation"),
    );
    assert_vec3_bits_eq(actual.scale, expected.scale, &format!("{label}.scale"));
}

fn assert_rb_bits_eq(actual: &RigidBody, expected: &RigidBody, label: &str) {
    assert_eq!(actual.kind, expected.kind, "{label}.kind");
    assert_vec3_bits_eq(
        actual.velocity,
        expected.velocity,
        &format!("{label}.velocity"),
    );
    assert_vec3_bits_eq(actual.force, expected.force, &format!("{label}.force"));
    assert_vec3_bits_eq(
        actual.impulse,
        expected.impulse,
        &format!("{label}.impulse"),
    );
    assert_eq!(
        actual.mass.to_bits(),
        expected.mass.to_bits(),
        "{label}.mass"
    );
    assert_eq!(
        actual.restitution.to_bits(),
        expected.restitution.to_bits(),
        "{label}.restitution"
    );
    assert_eq!(
        actual.friction.to_bits(),
        expected.friction.to_bits(),
        "{label}.friction"
    );
    assert_eq!(
        actual.linear_damping.to_bits(),
        expected.linear_damping.to_bits(),
        "{label}.linear_damping"
    );
    assert_eq!(
        actual.gravity_scale.to_bits(),
        expected.gravity_scale.to_bits(),
        "{label}.gravity_scale"
    );
    assert_eq!(actual.grounded, expected.grounded, "{label}.grounded");
}

fn assert_ang_bits_eq(actual: &AngularBody, expected: &AngularBody, label: &str) {
    assert_vec3_bits_eq(
        actual.inertia,
        expected.inertia,
        &format!("{label}.inertia"),
    );
    assert_quat_bits_eq(
        actual.inertia_frame,
        expected.inertia_frame,
        &format!("{label}.inertia_frame"),
    );
    assert_vec3_bits_eq(
        actual.angular_velocity,
        expected.angular_velocity,
        &format!("{label}.angular_velocity"),
    );
    assert_vec3_bits_eq(actual.torque, expected.torque, &format!("{label}.torque"));
    assert_vec3_bits_eq(
        actual.angular_impulse,
        expected.angular_impulse,
        &format!("{label}.angular_impulse"),
    );
    assert_eq!(
        actual.angular_damping.to_bits(),
        expected.angular_damping.to_bits(),
        "{label}.angular_damping"
    );
    assert_eq!(
        actual.max_angular_speed.to_bits(),
        expected.max_angular_speed.to_bits(),
        "{label}.max_angular_speed"
    );
}

fn world_anchor(tf: &Transform, local_anchor: Vec3) -> Vec3 {
    tf.translation + spatial::quat_rotate_vec3(tf.rotation, local_anchor)
}

fn spawn_body(
    sim: &mut Sim,
    pos: Vec3,
    rb: RigidBody,
    ang: Option<AngularBody>,
    col: Collider,
) -> Entity {
    let e = sim.world.spawn();
    sim.world.insert(e, Transform::from_translation(pos));
    sim.world.insert(e, rb);
    if let Some(ab) = ang {
        sim.world.insert(e, ab);
    }
    sim.world.insert(e, col);
    e
}

fn default_zero_g_config(substeps: u32) -> PhysicsConfig {
    PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: None,
        substeps,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    }
}

// -----------------------------------------------------------------------------
// 1. Issue #240 exact scenario: moving kinematic socket + winch payout + floor
//    contact + mid-payout snapshot/restore parity + detach free-step parity.
// -----------------------------------------------------------------------------

reflect! {
    pub struct Issue240Winch {
        pub payload: Entity = Entity { index: 0, generation: 0 },
        pub active: bool = true,
        pub length: f32 = 0.45,
        pub payout_rate: f32 = 0.48,
        pub max_length: f32 = 0.90,
    }
}

fn issue_240_payout_system(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    if dt <= 0.0 {
        return Ok(());
    }
    let mut winch = ctx.res_mut::<Issue240Winch>()?;
    if !winch.active {
        return Ok(());
    }
    let start = winch.length;
    let end = dmath::min(start + winch.payout_rate * dt, winch.max_length);
    winch.length = end;
    let mut cons = ctx.write::<DistanceConstraint>()?;
    if let Some(mut con) = cons.get_mut(winch.payload)
        && con.enabled
    {
        con.length_start = start;
        con.length_end = end;
    }
    Ok(())
}

#[test]
fn issue_240_moving_socket_payout_floor_snapshot_detach_parity() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN)
        .plugin(&CONSTRAINTS_PLUGIN)
        .resource(Issue240Winch::default());
    app.system("winch::payout", issue_240_payout_system)
        .writes::<Issue240Winch>()
        .writes::<DistanceConstraint>();
    app.schedule(
        r#"
        [[tick]]
        name = "winch::payout"
        before = ["physics::step"]
        "#,
    )
    .unwrap();

    let mut sim = app.build(&Config::default()).unwrap();
    let cfg = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        substeps: 4,
        solver_iterations: 16,
        slop: 0.001,
        baumgarte: 0.35,
        ..PhysicsConfig::default()
    };
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = cfg.clone();

    let socket_vel = Vec3::new(2.2, 0.0, 0.0);
    let socket = spawn_body(
        &mut sim,
        Vec3::new(0.0, 1.0, 0.0),
        RigidBody::kinematic().with_velocity(socket_vel),
        None,
        Collider::cuboid(0.05, 0.05, 0.05),
    );
    let sphere_r = 0.15_f32;
    let sphere_m = 2.0_f32;
    let anchor_local = Vec3::new(0.0, sphere_r, 0.0);
    let target_anchor_local = Vec3::new(0.0, -0.05, 0.0);
    let start_len = 0.45_f32;
    let sphere = spawn_body(
        &mut sim,
        Vec3::new(0.0, 0.95 - start_len - sphere_r, 0.0),
        RigidBody::dynamic(sphere_m)
            .with_friction(0.6)
            .with_restitution(0.0)
            .with_damping(0.05),
        Some(AngularBody::solid_sphere(sphere_m, sphere_r).with_angular_damping(0.05)),
        Collider::sphere(sphere_r),
    );
    sim.world.insert(
        sphere,
        DistanceConstraint::new_max_length(start_len)
            .with_target_entity(socket)
            .with_anchor_local(anchor_local)
            .with_target_anchor_local(target_anchor_local),
    );
    sim.world
        .try_resource_mut::<Issue240Winch>()
        .unwrap()
        .payload = sphere;
    sim.world
        .try_resource_mut::<Issue240Winch>()
        .unwrap()
        .length = start_len;

    let mut ce_cursor = sim.world.events::<ContactEvent>().next_seq();
    let mut mid_snapshot: Option<Vec<u8>> = None;
    let mut mid_tick = 0u64;
    let mut floor_and_taut_ticks = 0u32;
    let mut max_floor_penetration = 0.0_f32;
    let mut max_stretch = 0.0_f32;
    let mut saw_spin = false;

    // Phase 1: Winch payout while moving horizontally + floor impact while under tension.
    for _ in 0..55 {
        sim.step().unwrap();
        let evs = sim.world.events::<ContactEvent>().read_from(&mut ce_cursor);
        let floor_hit = evs.iter().any(|e| e.a == sphere && e.b.is_none());

        let tfs = sim.world.column::<Transform>();
        let rbs = sim.world.column::<RigidBody>();
        let angs = sim.world.column::<AngularBody>();
        let cons = sim.world.column::<DistanceConstraint>();
        let s_tf = tfs.get(socket).unwrap();
        let p_tf = tfs.get(sphere).unwrap();
        let p_rb = rbs.get(sphere).unwrap();
        let p_ang = angs.get(sphere).unwrap();
        let con = cons.get(sphere).unwrap();

        let pen = dmath::max(sphere_r - p_tf.translation.y, 0.0);
        max_floor_penetration = dmath::max(max_floor_penetration, pen);

        let a_w = world_anchor(p_tf, anchor_local);
        let b_w = world_anchor(s_tf, target_anchor_local);
        let dist = (b_w - a_w).length();
        let stretch = dmath::max(dist - con.length_end, 0.0);
        max_stretch = dmath::max(max_stretch, stretch);

        if p_ang.angular_velocity.length() > 0.05 {
            saw_spin = true;
        }
        if (floor_hit || p_rb.grounded) && con.last_tension > 1.0 && con.length_end < 0.90 {
            floor_and_taut_ticks += 1;
            if mid_snapshot.is_none() && con.length_start < con.length_end {
                mid_snapshot = Some(sim.snapshot());
                mid_tick = sim.tick();
            }
        }
    }

    let socket_x_end = sim
        .world
        .column::<Transform>()
        .get(socket)
        .unwrap()
        .translation
        .x;
    assert!(
        socket_x_end > 1.8,
        "socket must travel horizontally during payout, got x={socket_x_end}"
    );
    assert!(
        floor_and_taut_ticks >= 3,
        "expected >= 3 ticks simultaneously in floor contact and under tether tension during payout, got {floor_and_taut_ticks}"
    );
    assert!(
        max_floor_penetration < 0.008,
        "sphere penetrated floor excessively under joint solve: {max_floor_penetration}"
    );
    assert!(
        max_stretch < 0.015,
        "tether stretched excessively past length_end under joint solve: {max_stretch}"
    );
    assert!(
        saw_spin,
        "off-center anchor_local + floor contact must induce nonzero spin"
    );

    // Phase 2: Mid-payout snapshot/restore parity while simultaneously grounded & under tension.
    let snap = mid_snapshot.expect("must capture mid-payout grounded+taut snapshot");
    sim.restore(&snap).unwrap();
    assert_eq!(sim.tick(), mid_tick);
    {
        let rb = sim.world.column::<RigidBody>().get(sphere).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(sphere)
            .unwrap()
            .clone();
        assert!(rb.grounded, "restored mid-payout snapshot must be grounded");
        assert!(
            con.last_tension > 1.0,
            "restored mid-payout snapshot must be under tether tension, got {}",
            con.last_tension
        );
        assert!(
            con.length_start < con.length_end,
            "restored snapshot must be mid-payout"
        );
    }

    for _ in 0..15 {
        sim.step().unwrap();
    }
    let hash_first = sim.hash().unwrap();
    let tf_first = sim.world.column::<Transform>().get(sphere).unwrap().clone();
    let rb_first = sim.world.column::<RigidBody>().get(sphere).unwrap().clone();
    let ang_first = sim
        .world
        .column::<AngularBody>()
        .get(sphere)
        .unwrap()
        .clone();
    let tension_first = sim
        .world
        .column::<DistanceConstraint>()
        .get(sphere)
        .unwrap()
        .last_tension;
    assert!(
        tension_first > 1.0,
        "expected active tension 15 ticks past mid-payout snapshot, got {tension_first}"
    );

    sim.restore(&snap).unwrap();
    for _ in 0..15 {
        sim.step().unwrap();
    }
    assert_eq!(sim.hash().unwrap(), hash_first);
    assert_tf_bits_eq(
        sim.world.column::<Transform>().get(sphere).unwrap(),
        &tf_first,
        "phase2.sphere.tf",
    );
    assert_rb_bits_eq(
        sim.world.column::<RigidBody>().get(sphere).unwrap(),
        &rb_first,
        "phase2.sphere.rb",
    );
    assert_ang_bits_eq(
        sim.world.column::<AngularBody>().get(sphere).unwrap(),
        &ang_first,
        "phase2.sphere.ang",
    );
    let tension_second = sim
        .world
        .column::<DistanceConstraint>()
        .get(sphere)
        .unwrap()
        .last_tension;
    assert_eq!(tension_second.to_bits(), tension_first.to_bits());

    // Phase 3: Detach under tension -> bit-exact free-step parity against a clean control sim
    // built with ANGULAR_PLUGIN ONLY (no CONSTRAINTS_PLUGIN registered at all).
    let pre_detach_socket_tf = sim.world.column::<Transform>().get(socket).unwrap().clone();
    let pre_detach_socket_rb = sim.world.column::<RigidBody>().get(socket).unwrap().clone();
    let pre_detach_sphere_tf = sim.world.column::<Transform>().get(sphere).unwrap().clone();
    let pre_detach_sphere_rb = sim.world.column::<RigidBody>().get(sphere).unwrap().clone();
    let pre_detach_sphere_ang = sim
        .world
        .column::<AngularBody>()
        .get(sphere)
        .unwrap()
        .clone();

    // Build clean unconstrained control sim with identical entity IDs and state.
    let mut ctrl_app = App::new();
    ctrl_app.tick_hz = 60;
    ctrl_app.plugin(&ANGULAR_PLUGIN);
    let mut ctrl_sim = ctrl_app.build(&Config::default()).unwrap();
    *ctrl_sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = cfg;
    let ctrl_socket = ctrl_sim.world.spawn();
    assert_eq!(ctrl_socket, socket);
    ctrl_sim.world.insert(ctrl_socket, pre_detach_socket_tf);
    ctrl_sim.world.insert(ctrl_socket, pre_detach_socket_rb);
    ctrl_sim
        .world
        .insert(ctrl_socket, Collider::cuboid(0.05, 0.05, 0.05));
    let ctrl_sphere = ctrl_sim.world.spawn();
    assert_eq!(ctrl_sphere, sphere);
    ctrl_sim.world.insert(ctrl_sphere, pre_detach_sphere_tf);
    ctrl_sim.world.insert(ctrl_sphere, pre_detach_sphere_rb);
    ctrl_sim.world.insert(ctrl_sphere, pre_detach_sphere_ang);
    ctrl_sim
        .world
        .insert(ctrl_sphere, Collider::sphere(sphere_r));

    // Detach in the constrained sim by disabling the constraint and stopping winch ramp.
    sim.world
        .try_resource_mut::<Issue240Winch>()
        .unwrap()
        .active = false;
    sim.world
        .column_mut::<DistanceConstraint>()
        .get_mut(sphere)
        .unwrap()
        .enabled = false;

    for tick in 0..30 {
        sim.step().unwrap();
        ctrl_sim.step().unwrap();

        let detached_tension = sim
            .world
            .column::<DistanceConstraint>()
            .get(sphere)
            .unwrap()
            .last_tension;
        assert_eq!(
            detached_tension.to_bits(),
            0.0_f32.to_bits(),
            "free tick {tick}: detached constraint must report exact +0.0 tension"
        );
        assert_tf_bits_eq(
            sim.world.column::<Transform>().get(sphere).unwrap(),
            ctrl_sim
                .world
                .column::<Transform>()
                .get(ctrl_sphere)
                .unwrap(),
            &format!("phase3.tick{tick}.sphere.tf"),
        );
        assert_rb_bits_eq(
            sim.world.column::<RigidBody>().get(sphere).unwrap(),
            ctrl_sim
                .world
                .column::<RigidBody>()
                .get(ctrl_sphere)
                .unwrap(),
            &format!("phase3.tick{tick}.sphere.rb"),
        );
        assert_ang_bits_eq(
            sim.world.column::<AngularBody>().get(sphere).unwrap(),
            ctrl_sim
                .world
                .column::<AngularBody>()
                .get(ctrl_sphere)
                .unwrap(),
            &format!("phase3.tick{tick}.sphere.ang"),
        );
    }
}

// -----------------------------------------------------------------------------
// 2. Compliant and rigid `last_tension` substep invariance and Newton units.
// -----------------------------------------------------------------------------

#[test]
fn compliant_and_rigid_last_tension_substep_invariance_and_units() {
    let mass = 2.0_f32;
    let g = 9.81_f32;
    let expected_weight = mass * g; // 19.62 N
    let anchor = Vec3::new(0.0, 2.0, 0.0);
    let length = 1.0_f32;

    // 2a. Compliant MaxLength tether (compliance = 0.002 m/N, damping = 4.0 N*s/m).
    let compliance = 0.002_f32;
    let damping = 4.0_f32;
    let eq_stretch = expected_weight * compliance; // 0.03924 m
    let mut compliant_tensions = Vec::new();
    for substeps in [2_u32, 4, 8] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -g, 0.0),
            floor_y: None,
            substeps,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };
        let bob = spawn_body(
            &mut sim,
            Vec3::new(0.0, anchor.y - length - eq_stretch, 0.0),
            RigidBody::dynamic(mass).with_damping(0.0),
            Some(AngularBody::solid_sphere(mass, 0.1).with_angular_damping(0.0)),
            Collider::sphere(0.1),
        );
        sim.world.insert(
            bob,
            DistanceConstraint::new_max_length(length)
                .with_target_point(anchor)
                .with_compliance(compliance)
                .with_damping(damping),
        );
        for _ in 0..360 {
            sim.step().unwrap();
        }
        let tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .clone();
        let actual_stretch = (anchor - tf.translation).length() - length;
        assert!(
            (actual_stretch - eq_stretch).abs() < 1e-4,
            "compliant stretch (substeps={substeps}): got {actual_stretch}, expected exact Hooke equilibrium {eq_stretch}"
        );
        assert!(
            (con.last_tension - expected_weight).abs() < 0.08,
            "compliant last_tension (substeps={substeps}): got {} N, expected {expected_weight} N",
            con.last_tension
        );
        compliant_tensions.push(con.last_tension);
    }
    let c_min = dmath::min(
        compliant_tensions[0],
        dmath::min(compliant_tensions[1], compliant_tensions[2]),
    );
    let c_max = dmath::max(
        compliant_tensions[0],
        dmath::max(compliant_tensions[1], compliant_tensions[2]),
    );
    assert!(
        c_max - c_min < 0.05,
        "compliant last_tension must be substep-count invariant: {compliant_tensions:?}"
    );

    // 2b. Rigid (compliance = 0.0) MaxLength tether: steady hanging == 19.62 N & slack drop == 0.0.
    let mut rigid_tensions = Vec::new();
    for substeps in [2_u32, 4, 8] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -g, 0.0),
            floor_y: None,
            substeps,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };
        let bob = spawn_body(
            &mut sim,
            Vec3::new(0.0, anchor.y - length, 0.0),
            RigidBody::dynamic(mass).with_damping(0.0),
            Some(AngularBody::solid_sphere(mass, 0.1).with_angular_damping(0.0)),
            Collider::sphere(0.1),
        );
        sim.world.insert(
            bob,
            DistanceConstraint::new_max_length(length).with_target_point(anchor),
        );
        for _ in 0..60 {
            sim.step().unwrap();
        }
        let tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .clone();
        assert!(
            ((anchor - tf.translation).length() - length).abs() < 1e-4,
            "rigid tether must hold exact length (substeps={substeps})"
        );
        assert!(
            (con.last_tension - expected_weight).abs() < 0.05,
            "rigid last_tension (substeps={substeps}): got {} N, expected {expected_weight} N",
            con.last_tension
        );
        rigid_tensions.push(con.last_tension);
    }
    let r_min = dmath::min(
        rigid_tensions[0],
        dmath::min(rigid_tensions[1], rigid_tensions[2]),
    );
    let r_max = dmath::max(
        rigid_tensions[0],
        dmath::max(rigid_tensions[1], rigid_tensions[2]),
    );
    assert!(
        r_max - r_min < 0.02,
        "rigid last_tension must be substep-count invariant: {rigid_tensions:?}"
    );

    // Slack drop (d < length) reports exact +0.0 tension until it catches taut.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -g, 0.0),
        floor_y: None,
        substeps: 4,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };
    let slack_bob = spawn_body(
        &mut sim,
        Vec3::new(0.0, anchor.y - 0.3, 0.0),
        RigidBody::dynamic(mass).with_damping(0.0),
        None,
        Collider::sphere(0.1),
    );
    sim.world.insert(
        slack_bob,
        DistanceConstraint::new_max_length(length).with_target_point(anchor),
    );
    let mut saw_slack_zero = false;
    let mut saw_catch_tension = false;
    for _ in 0..45 {
        sim.step().unwrap();
        let d = (anchor
            - sim
                .world
                .column::<Transform>()
                .get(slack_bob)
                .unwrap()
                .translation)
            .length();
        let t = sim
            .world
            .column::<DistanceConstraint>()
            .get(slack_bob)
            .unwrap()
            .last_tension;
        if d < length - 0.05 {
            assert_eq!(
                t.to_bits(),
                0.0_f32.to_bits(),
                "slack MaxLength tether (d={d} < {length}) must report exact +0.0 tension, got {t}"
            );
            saw_slack_zero = true;
        } else if t > 1.0 {
            saw_catch_tension = true;
        }
    }
    assert!(saw_slack_zero, "must observe slack free-fall ticks");
    assert!(
        saw_catch_tension,
        "must observe catch tension after slack drop"
    );
}

// -----------------------------------------------------------------------------
// 3. Moving world-space socket (`target_entity = None`) with `target_point` + `target_velocity`.
// -----------------------------------------------------------------------------

#[test]
fn moving_world_socket_target_point_and_velocity() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    let substeps = 4_u32;
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };
    attach_constraint_trace(&mut sim);

    let start_pt = Vec3::new(0.0, 2.0, 0.0);
    let target_vel = Vec3::new(3.0, 0.0, 0.0);
    let length = 0.5_f32;
    let bob = spawn_body(
        &mut sim,
        start_pt - Vec3::new(0.0, length, 0.0),
        RigidBody::dynamic(1.5).with_damping(0.0),
        Some(AngularBody::solid_sphere(1.5, 0.1).with_angular_damping(0.0)),
        Collider::sphere(0.1),
    );
    sim.world.insert(
        bob,
        DistanceConstraint::new_max_length(length)
            .with_target_point(start_pt)
            .with_target_velocity(target_vel),
    );

    let dt = sim.dt() as f32;
    let sub_dt = dt / (substeps as f32);
    let mut expected_pt = start_pt;

    for tick in 0..60 {
        let pre_pt = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .target_point;
        assert_vec3_bits_eq(pre_pt, expected_pt, &format!("tick{tick}.pre_pt"));

        sim.step().unwrap();

        // `physics::step` MUST NOT mutate `target_point` (no double-advance).
        let post_pt = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .target_point;
        assert_vec3_bits_eq(
            post_pt,
            pre_pt,
            &format!("tick{tick}.physics_must_not_mutate_target_point"),
        );

        // Verify ConstraintTrace anchor_b extrapolates linearly from target_point across substeps.
        let trace = constraint_trace(&sim).unwrap();
        let samples: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(samples.len(), substeps as usize);
        for (s_idx, s) in samples.iter().enumerate() {
            assert_eq!(s.target, None);
            let want_b = pre_pt + target_vel * (((s_idx + 1) as f32) * sub_dt);
            assert!(
                (s.anchor_b - want_b).length() < 1e-4,
                "tick {tick} substep {s_idx}: anchor_b={:?} != expected={want_b:?}",
                s.anchor_b
            );
        }
        drop(trace);

        // Gameplay advances `target_point += target_velocity * dt` for the next tick.
        expected_pt = pre_pt + target_vel * dt;
        sim.world
            .column_mut::<DistanceConstraint>()
            .get_mut(bob)
            .unwrap()
            .target_point = expected_pt;
    }

    let tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
    let rb = sim.world.column::<RigidBody>().get(bob).unwrap().clone();
    let con = sim
        .world
        .column::<DistanceConstraint>()
        .get(bob)
        .unwrap()
        .clone();
    let dist = (expected_pt - tf.translation).length();
    assert!(
        con.last_tension > 1.0,
        "moving world socket must maintain tension, got {}",
        con.last_tension
    );
    assert!(
        (tf.translation.x - expected_pt.x).abs() < 0.55,
        "body must track moving world socket horizontally: body_x={} socket_x={}",
        tf.translation.x,
        expected_pt.x
    );
    assert!(
        dist <= length + 0.05,
        "body drifted beyond tether length: dist={dist} vs length={length}"
    );
    assert!(
        rb.velocity.x > 1.5,
        "body should be pulled along socket velocity +X, got {:?}",
        rb.velocity
    );
}

// -----------------------------------------------------------------------------
// 4. FixedLength bilateral rod: tension + compression, Newton's 3rd law, off-center spin.
// -----------------------------------------------------------------------------

#[test]
fn fixed_length_bilateral_rod_tension_and_compression() {
    for (label, m_a, m_b) in [("equal", 1.0_f32, 1.0_f32), ("unequal", 1.0_f32, 3.0_f32)] {
        for (mode_label, v_a0, v_b0, want_neg_spin) in [
            (
                "tension",
                Vec3::new(-4.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                true,
            ),
            (
                "compression",
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(-2.0, 0.0, 0.0),
                false,
            ),
        ] {
            for compliance in [0.0_f32, 0.01_f32] {
                let mut app = App::new();
                app.tick_hz = 60;
                app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
                let mut sim = app.build(&Config::default()).unwrap();
                *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(4);

                let anchor_a = Vec3::new(0.0, 0.25, 0.0);
                let anchor_b = Vec3::new(0.0, -0.25, 0.0);
                let rod_len = 1.0_f32;
                let body_a = spawn_body(
                    &mut sim,
                    Vec3::new(-0.5, -0.25, 0.0),
                    RigidBody::dynamic(m_a)
                        .with_velocity(v_a0)
                        .with_damping(0.0),
                    Some(AngularBody::solid_sphere(m_a, 0.25).with_angular_damping(0.0)),
                    Collider::sphere(0.25),
                );
                let body_b = spawn_body(
                    &mut sim,
                    Vec3::new(0.5, 0.25, 0.0),
                    RigidBody::dynamic(m_b)
                        .with_velocity(v_b0)
                        .with_damping(0.0),
                    Some(AngularBody::solid_sphere(m_b, 0.25).with_angular_damping(0.0)),
                    Collider::sphere(0.25),
                );
                sim.world.insert(
                    body_a,
                    DistanceConstraint::new_fixed_length(rod_len)
                        .with_target_entity(body_b)
                        .with_anchor_local(anchor_a)
                        .with_target_anchor_local(anchor_b)
                        .with_compliance(compliance),
                );

                let total_angular_momentum = |tf_a: &Transform,
                                              rb_a: &RigidBody,
                                              ang_a: &AngularBody,
                                              tf_b: &Transform,
                                              rb_b: &RigidBody,
                                              ang_b: &AngularBody|
                 -> Vec3 {
                    tf_a.translation.cross(rb_a.velocity * m_a)
                        + ang_a.world_angular_momentum(tf_a.rotation)
                        + tf_b.translation.cross(rb_b.velocity * m_b)
                        + ang_b.world_angular_momentum(tf_b.rotation)
                };
                let p0 = v_a0 * m_a + v_b0 * m_b;
                let l0 = {
                    let tfs = sim.world.column::<Transform>();
                    let rbs = sim.world.column::<RigidBody>();
                    let angs = sim.world.column::<AngularBody>();
                    total_angular_momentum(
                        tfs.get(body_a).unwrap(),
                        rbs.get(body_a).unwrap(),
                        angs.get(body_a).unwrap(),
                        tfs.get(body_b).unwrap(),
                        rbs.get(body_b).unwrap(),
                        angs.get(body_b).unwrap(),
                    )
                };
                let mut max_tension = 0.0_f32;
                let mut peak_spin_a = 0.0_f32;
                let mut peak_spin_b = 0.0_f32;
                let mut max_err = 0.0_f32;

                for tick in 0..30 {
                    sim.step().unwrap();
                    let tfs = sim.world.column::<Transform>();
                    let rbs = sim.world.column::<RigidBody>();
                    let angs = sim.world.column::<AngularBody>();
                    let cons = sim.world.column::<DistanceConstraint>();
                    let con = cons.get(body_a).unwrap();
                    let tf_a = tfs.get(body_a).unwrap();
                    let tf_b = tfs.get(body_b).unwrap();
                    let rb_a = rbs.get(body_a).unwrap();
                    let rb_b = rbs.get(body_b).unwrap();
                    let ang_a = angs.get(body_a).unwrap();
                    let ang_b = angs.get(body_b).unwrap();

                    let p = rb_a.velocity * m_a + rb_b.velocity * m_b;
                    assert!(
                        (p - p0).length() < 1e-3,
                        "{label}/{mode_label}/c={compliance}: linear momentum not conserved: {p:?} vs {p0:?}"
                    );
                    let l = total_angular_momentum(tf_a, rb_a, ang_a, tf_b, rb_b, ang_b);
                    let l_err = (l - l0).length();
                    // The velocity solver (`2c`) and compliant solves conserve total angular
                    // momentum to < 1e-3 (< 1e-6 when contact-free). Rigid `2e` performs
                    // linear-only position projection without angular correction, causing bounded
                    // orbital drift (measured 0.009..0.031 kg*m^2/s over 30 spinning ticks).
                    let l_limit = if compliance > 0.0 || tick == 0 {
                        1e-3
                    } else {
                        0.05
                    };
                    assert!(
                        l_err < l_limit,
                        "{label}/{mode_label}/c={compliance} tick={tick}: angular momentum not conserved: {l:?} vs {l0:?} (err={l_err} >= {l_limit})"
                    );

                    let d = (world_anchor(tf_b, anchor_b) - world_anchor(tf_a, anchor_a)).length();
                    max_err = dmath::max(max_err, (d - rod_len).abs());
                    max_tension = dmath::max(max_tension, con.last_tension);
                    if ang_a.angular_velocity.z.abs() > peak_spin_a.abs() {
                        peak_spin_a = ang_a.angular_velocity.z;
                    }
                    if ang_b.angular_velocity.z.abs() > peak_spin_b.abs() {
                        peak_spin_b = ang_b.angular_velocity.z;
                    }
                }

                let err_limit = if compliance == 0.0 {
                    0.005
                } else {
                    let mu = (m_a * m_b) / (m_a + m_b);
                    let v_rel = (v_b0 - v_a0).length();
                    (mu * compliance).sqrt() * v_rel + 0.05
                };
                assert!(
                    max_err < err_limit,
                    "{label}/{mode_label}/c={compliance}: rod length error {max_err} >= {err_limit}"
                );
                assert!(
                    max_tension > 1.0,
                    "{label}/{mode_label}/c={compliance}: expected nonzero rod force, got {max_tension}"
                );
                if want_neg_spin {
                    assert!(
                        peak_spin_a < -0.1 && peak_spin_b < -0.1,
                        "{label}/{mode_label}/c={compliance}: expected negative Z spin from tension torque, got a={peak_spin_a} b={peak_spin_b}"
                    );
                } else {
                    assert!(
                        peak_spin_a > 0.1 && peak_spin_b > 0.1,
                        "{label}/{mode_label}/c={compliance}: expected positive Z spin from compression torque, got a={peak_spin_a} b={peak_spin_b}"
                    );
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. 3-DOF ball-socket pin pendulum + live ill-conditioned fallback test.
// -----------------------------------------------------------------------------

#[test]
fn three_dof_pin_and_ill_conditioned_fallback_in_live_sim() {
    // 5a. Well-conditioned pin_to_point and pin_to_entity swinging pendulums.
    for to_entity in [false, true] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 4,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };
        attach_constraint_trace(&mut sim);

        let pin_world = Vec3::new(0.0, 2.0, 0.0);
        let lever_local = Vec3::new(-0.5, 0.0, 0.0);
        let target_anchor_local = Vec3::new(0.0, -0.1, 0.0);

        let target_ent = if to_entity {
            Some(spawn_body(
                &mut sim,
                pin_world - target_anchor_local,
                RigidBody::static_body(),
                None,
                Collider::sphere(0.1).with_layer_mask(2, 2),
            ))
        } else {
            None
        };

        let arm = spawn_body(
            &mut sim,
            pin_world - lever_local,
            RigidBody::dynamic(1.0).with_damping(0.0),
            Some(AngularBody::solid_box(1.0, Vec3::new(0.5, 0.05, 0.05)).with_angular_damping(0.0)),
            Collider::cuboid(0.5, 0.05, 0.05).with_layer_mask(1, 1),
        );
        let constraint = if let Some(t) = target_ent {
            DistanceConstraint::pin_to_entity(t, lever_local, target_anchor_local)
        } else {
            DistanceConstraint::pin_to_point(pin_world, lever_local)
        };
        sim.world.insert(arm, constraint);

        let mut max_pin_err = 0.0_f32;
        let mut min_wz = f32::INFINITY;
        let mut max_wz = f32::NEG_INFINITY;
        let mut saw_cholesky_pin = false;

        for _ in 0..120 {
            sim.step().unwrap();
            let tf = sim.world.column::<Transform>().get(arm).unwrap().clone();
            let ang = sim.world.column::<AngularBody>().get(arm).unwrap().clone();
            let a_w = world_anchor(&tf, lever_local);
            max_pin_err = dmath::max(max_pin_err, (a_w - pin_world).length());
            min_wz = dmath::min(min_wz, ang.angular_velocity.z);
            max_wz = dmath::max(max_wz, ang.angular_velocity.z);
            for s in constraint_trace(&sim).unwrap().last_tick_samples() {
                assert!(s.is_pin, "to_entity={to_entity}: expected is_pin=true");
                assert!(
                    !s.used_fallback,
                    "to_entity={to_entity}: well-conditioned pin must use Cholesky, not fallback"
                );
                saw_cholesky_pin = true;
            }
        }

        assert!(saw_cholesky_pin);
        assert!(
            max_pin_err < 1e-3,
            "to_entity={to_entity}: pin anchor drifted by {max_pin_err} m"
        );
        assert!(
            min_wz < -1.0 && max_wz > 1.0,
            "to_entity={to_entity}: pendulum must swing back and forth, wz range [{min_wz}, {max_wz}]"
        );
    }

    // 5b. Live ill-conditioned ANGULAR_PLUGIN entity forces Cholesky fallback cleanly.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps: 2,
        solver_iterations: 8,
        ..PhysicsConfig::default()
    };
    attach_constraint_trace(&mut sim);

    let extreme_lever = Vec3::new(100.0, 0.0, 0.0);
    let extreme = spawn_body(
        &mut sim,
        Vec3::new(-100.0, 0.0, 0.0),
        RigidBody::dynamic(1_000_000.0)
            .with_velocity(Vec3::new(1.0, -2.0, 3.0))
            .with_damping(0.0),
        Some(AngularBody::new(Vec3::splat(1.0e-9)).with_angular_damping(0.0)),
        Collider::sphere(0.1),
    );
    sim.world.insert(
        extreme,
        DistanceConstraint::pin_to_point(Vec3::ZERO, extreme_lever),
    );

    let mut saw_fallback = false;
    let mut saw_nonzero_tension = false;
    let mut saw_nonzero_impulse = false;
    for tick in 0..5 {
        sim.step().unwrap();
        let tf = sim
            .world
            .column::<Transform>()
            .get(extreme)
            .unwrap()
            .clone();
        let rb = sim
            .world
            .column::<RigidBody>()
            .get(extreme)
            .unwrap()
            .clone();
        let ang = sim
            .world
            .column::<AngularBody>()
            .get(extreme)
            .unwrap()
            .clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(extreme)
            .unwrap()
            .clone();
        assert!(
            tf.translation.is_finite() && tf.rotation.is_finite(),
            "tick {tick}: extreme pin Transform must stay finite"
        );
        assert!(
            rb.velocity.is_finite() && ang.angular_velocity.is_finite(),
            "tick {tick}: extreme pin velocities must stay finite"
        );
        assert!(
            con.last_tension.is_finite(),
            "tick {tick}: extreme pin last_tension must stay finite"
        );
        assert!(
            con.last_tension > 0.0,
            "tick {tick}: extreme pin must report nonzero last_tension, got {}",
            con.last_tension
        );
        saw_nonzero_tension = true;
        for s in constraint_trace(&sim).unwrap().last_tick_samples() {
            assert!(s.is_pin);
            assert!(
                s.impulse_a.length() > 0.0 && s.impulse_a.is_finite(),
                "tick {tick} substep {}: extreme pin must apply finite nonzero impulse_a, got {:?}",
                s.substep,
                s.impulse_a
            );
            saw_nonzero_impulse = true;
            if s.used_fallback {
                saw_fallback = true;
            }
        }
    }
    assert!(
        saw_fallback,
        "live extreme mass/inertia ratio pin must trigger deterministic Cholesky fallback"
    );
    assert!(saw_nonzero_tension);
    assert!(saw_nonzero_impulse);
}

// -----------------------------------------------------------------------------
// 6. Plugin composition order across linear & angular plugins + SUBSTEP_CONTACTS_PLUGIN.
// -----------------------------------------------------------------------------

fn run_composition_scene(
    angular: bool,
    mode: u8, // 0: base+constraints, 1: constraints+base, 2: base+component, 3: base+constraints+substep
) -> (
    String,
    Transform,
    RigidBody,
    Option<AngularBody>,
    f32,
    usize,
) {
    let mut app = App::new();
    app.tick_hz = 60;
    let base = if angular { &ANGULAR_PLUGIN } else { &PLUGIN };
    match mode {
        0 => {
            app.plugin(base).plugin(&CONSTRAINTS_PLUGIN);
        }
        1 => {
            app.plugin(&CONSTRAINTS_PLUGIN).plugin(base);
        }
        2 => {
            app.plugin(base).component::<DistanceConstraint>();
        }
        3 => {
            app.plugin(base)
                .plugin(&CONSTRAINTS_PLUGIN)
                .plugin(&SUBSTEP_CONTACTS_PLUGIN);
        }
        _ => unreachable!(),
    }
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        substeps: 4,
        solver_iterations: 12,
        ..PhysicsConfig::default()
    };

    let socket = spawn_body(
        &mut sim,
        Vec3::new(0.0, 0.90, 0.0),
        RigidBody::kinematic().with_velocity(Vec3::new(2.0, 0.0, 0.0)),
        None,
        Collider::sphere(0.05),
    );
    let ang = angular.then(|| AngularBody::solid_sphere(1.0, 0.15));
    let bob = spawn_body(
        &mut sim,
        Vec3::new(0.0, 0.15, 0.0),
        RigidBody::dynamic(1.0).with_friction(0.5),
        ang,
        Collider::sphere(0.15),
    );
    sim.world.insert(
        bob,
        DistanceConstraint::new_max_length(0.82)
            .with_target_entity(socket)
            .with_anchor_local(if angular {
                Vec3::new(0.0, 0.15, 0.0)
            } else {
                Vec3::ZERO
            }),
    );

    let mut substep_event_count = 0usize;
    for _ in 0..25 {
        sim.step().unwrap();
        if mode == 3 {
            substep_event_count += sim
                .events_sent(&["substep_contact_event".to_string()])
                .unwrap()
                .len();
        }
    }
    let tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
    let rb = sim.world.column::<RigidBody>().get(bob).unwrap().clone();
    let ab = angular.then(|| sim.world.column::<AngularBody>().get(bob).unwrap().clone());
    let tension = sim
        .world
        .column::<DistanceConstraint>()
        .get(bob)
        .unwrap()
        .last_tension;
    (
        sim.hash().unwrap(),
        tf,
        rb,
        ab,
        tension,
        substep_event_count,
    )
}

#[test]
fn plugin_composition_order_and_both_linear_and_angular_plugins() {
    for angular in [false, true] {
        let (h0, tf0, rb0, ab0, t0, _) = run_composition_scene(angular, 0);
        let (_, tf1, rb1, ab1, t1, _) = run_composition_scene(angular, 1);
        let (h2, _, _, _, _, _) = run_composition_scene(angular, 2);
        let (_, tf3, rb3, ab3, t3, sub_evs) = run_composition_scene(angular, 3);

        assert!(
            t0 > 0.0,
            "angular={angular}: expected active tether tension"
        );
        // Reversed plugin registration changes World::hash_into store registration order, so
        // compare all solved physics state bit-for-bit.
        assert_tf_bits_eq(&tf1, &tf0, &format!("angular={angular}.reversed.tf"));
        assert_rb_bits_eq(&rb1, &rb0, &format!("angular={angular}.reversed.rb"));
        if let (Some(a1), Some(a0)) = (ab1.as_ref(), ab0.as_ref()) {
            assert_ang_bits_eq(a1, a0, "angular.reversed.ang");
        }
        assert_eq!(t1.to_bits(), t0.to_bits());
        assert_eq!(
            h2, h0,
            "angular={angular}: direct app.component::<DistanceConstraint>() must match bit-for-bit"
        );
        assert!(
            sub_evs > 0,
            "angular={angular}: SUBSTEP_CONTACTS_PLUGIN must emit events alongside constraints"
        );
        assert_tf_bits_eq(&tf3, &tf0, &format!("angular={angular}.substep.tf"));
        assert_rb_bits_eq(&rb3, &rb0, &format!("angular={angular}.substep.rb"));
        if let (Some(a3), Some(a0)) = (ab3.as_ref(), ab0.as_ref()) {
            assert_ang_bits_eq(a3, a0, "angular.substep.ang");
        }
        assert_eq!(t3.to_bits(), t0.to_bits());
    }
}

// -----------------------------------------------------------------------------
// 7. ConstraintTrace hash-invisibility, canonical ordering, bounds, drain, detach, restore.
// -----------------------------------------------------------------------------

fn build_multi_constraint_sim(angular: bool, reverse_insert: bool) -> (Sim, Vec<Entity>) {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(if angular { &ANGULAR_PLUGIN } else { &PLUGIN })
        .plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps: 2,
        solver_iterations: 12,
        ..PhysicsConfig::default()
    };

    let e1 = spawn_body(
        &mut sim,
        Vec3::new(0.0, 0.0, 0.0),
        RigidBody::dynamic(1.0),
        angular.then(|| AngularBody::solid_sphere(1.0, 0.1)),
        Collider::sphere(0.1),
    );
    let e2 = spawn_body(
        &mut sim,
        Vec3::new(1.5, 0.0, 0.0),
        RigidBody::dynamic(1.0),
        angular.then(|| AngularBody::solid_sphere(1.0, 0.1)),
        Collider::sphere(0.1),
    );
    let e3 = spawn_body(
        &mut sim,
        Vec3::new(3.0, 1.0, 0.0),
        RigidBody::static_body(),
        None,
        Collider::sphere(0.1),
    );

    let items = [
        (
            e1,
            DistanceConstraint::new_max_length(1.0).with_target_point(Vec3::new(0.0, 1.0, 0.0)),
        ),
        (
            e2,
            DistanceConstraint::new_max_length(1.5).with_target_entity(e3),
        ),
        (
            e3,
            DistanceConstraint::new_max_length(1.5).with_target_entity(e1),
        ),
    ];
    if reverse_insert {
        for (owner, con) in items.into_iter().rev() {
            sim.world.insert(owner, con);
        }
    } else {
        for (owner, con) in items {
            sim.world.insert(owner, con);
        }
    }
    (sim, vec![e1, e2, e3])
}

#[test]
fn constraint_trace_is_hash_invisible_and_clears_on_restore() {
    for angular in [false, true] {
        let (mut untraced, _) = build_multi_constraint_sim(angular, false);
        let (mut traced, ents) = build_multi_constraint_sim(angular, false);
        let (mut rev_traced, rev_ents) = build_multi_constraint_sim(angular, true);
        assert!(attach_constraint_trace(&mut traced).is_none());
        assert!(attach_constraint_trace(&mut rev_traced).is_none());

        let mut total_samples = 0usize;
        for tick in 0..15 {
            untraced.step().unwrap();
            traced.step().unwrap();
            rev_traced.step().unwrap();
            assert_eq!(
                traced.hash().unwrap(),
                untraced.hash().unwrap(),
                "angular={angular} tick {tick}: ConstraintTrace must be strictly hash-invisible"
            );
            assert_eq!(
                traced.snapshot(),
                untraced.snapshot(),
                "angular={angular} tick {tick}: ConstraintTrace must be strictly snapshot-invisible"
            );
            // Reverse insertion order produces bit-exact identical solved physics state.
            for &e in &ents {
                assert_tf_bits_eq(
                    rev_traced.world.column::<Transform>().get(e).unwrap(),
                    untraced.world.column::<Transform>().get(e).unwrap(),
                    &format!("angular={angular} tick {tick} rev.tf"),
                );
                assert_rb_bits_eq(
                    rev_traced.world.column::<RigidBody>().get(e).unwrap(),
                    untraced.world.column::<RigidBody>().get(e).unwrap(),
                    &format!("angular={angular} tick {tick} rev.rb"),
                );
                assert_eq!(
                    rev_traced
                        .world
                        .column::<DistanceConstraint>()
                        .get(e)
                        .unwrap()
                        .last_tension
                        .to_bits(),
                    untraced
                        .world
                        .column::<DistanceConstraint>()
                        .get(e)
                        .unwrap()
                        .last_tension
                        .to_bits()
                );
            }
            let trace = constraint_trace(&traced).unwrap();
            assert_eq!(trace.last_tick(), Some(tick));
            let tick_samples: Vec<ConstraintSample> = trace.last_tick_samples().copied().collect();
            assert_eq!(tick_samples.len(), 6, "3 constraints x 2 substeps");
            total_samples += tick_samples.len();

            let rev_samples: Vec<ConstraintSample> = constraint_trace(&rev_traced)
                .unwrap()
                .last_tick_samples()
                .copied()
                .collect();
            assert_eq!(rev_samples.len(), 6);

            // Canonical (owner, target) ordering within each substep regardless of insertion order.
            for substep in 0..2_u32 {
                let sub: Vec<_> = tick_samples
                    .iter()
                    .filter(|s| s.substep == substep)
                    .map(|s| (s.owner, s.target))
                    .collect();
                let rev_sub: Vec<_> = rev_samples
                    .iter()
                    .filter(|s| s.substep == substep)
                    .map(|s| (s.owner, s.target))
                    .collect();
                let expected = vec![
                    (ents[0], None),
                    (ents[1], Some(ents[2])),
                    (ents[2], Some(ents[0])),
                ];
                let expected_rev = vec![
                    (rev_ents[0], None),
                    (rev_ents[1], Some(rev_ents[2])),
                    (rev_ents[2], Some(rev_ents[0])),
                ];
                assert_eq!(
                    sub, expected,
                    "angular={angular} tick {tick} substep {substep}: samples must be sorted by (owner, target)"
                );
                assert_eq!(
                    rev_sub, expected_rev,
                    "angular={angular} tick {tick} substep {substep}: reverse-inserted samples must be sorted by (owner, target)"
                );
            }
        }
        assert_eq!(total_samples, 90);

        // Corrupted restore fails atomically without clearing trace.
        let pre_len = constraint_trace(&traced).unwrap().samples().len();
        assert!(traced.restore(b"invalid-snapshot").is_err());
        assert_eq!(constraint_trace(&traced).unwrap().samples().len(), pre_len);

        // Cross-restore clears trace cleanly and keeps hashes identical.
        let snap_untraced = untraced.snapshot();
        traced.restore(&snap_untraced).unwrap();
        assert!(constraint_trace(&traced).unwrap().samples().is_empty());
        assert_eq!(constraint_trace(&traced).unwrap().last_tick(), None);

        traced.step().unwrap();
        untraced.step().unwrap();
        assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());

        // Drain empties buffer and resets last_tick_samples.
        let drained = constraint_trace_mut(&mut traced).unwrap().drain();
        assert_eq!(drained.len(), 6);
        assert!(constraint_trace(&traced).unwrap().samples().is_empty());
        assert_eq!(
            constraint_trace(&traced)
                .unwrap()
                .last_tick_samples()
                .count(),
            0
        );

        // Detach returns trace and removes observer.
        attach_constraint_trace(&mut traced);
        traced.step().unwrap();
        let detached = detach_constraint_trace(&mut traced).unwrap();
        assert_eq!(detached.samples().len(), 6);
        assert!(constraint_trace(&traced).is_none());
    }

    // Bounded capacity, dropped counter, intra-tick wraparound, and max_samples = 0.
    let (mut sim, _) = build_multi_constraint_sim(true, false);
    attach_constraint_trace_with_limit(&mut sim, 5);
    sim.step().unwrap(); // 6 samples into cap 5 -> 1 dropped, 5 retained on last tick
    {
        let trace = constraint_trace(&sim).unwrap();
        assert_eq!(trace.max_samples(), 5);
        assert_eq!(trace.samples().len(), 5);
        assert_eq!(trace.dropped(), 1);
        assert_eq!(trace.last_tick(), Some(0));
        assert_eq!(trace.last_tick_samples().count(), 5);
    }
    sim.step().unwrap(); // another 6 samples -> 6 more dropped
    {
        let trace = constraint_trace(&sim).unwrap();
        assert_eq!(trace.samples().len(), 5);
        assert_eq!(trace.dropped(), 7);
        assert_eq!(trace.last_tick(), Some(1));
        assert_eq!(trace.last_tick_samples().count(), 5);
    }
    attach_constraint_trace_with_limit(&mut sim, 0);
    sim.step().unwrap();
    {
        let trace = constraint_trace(&sim).unwrap();
        assert!(trace.samples().is_empty());
        assert_eq!(trace.dropped(), 6);
        assert_eq!(trace.last_tick(), Some(2));
        assert_eq!(trace.last_tick_samples().count(), 0);
    }
    assert_eq!(
        ConstraintTrace::default().max_samples(),
        scrim_physics::MAX_CONSTRAINT_TRACE_SAMPLES
    );
}

// -----------------------------------------------------------------------------
// 8. Paused tick (`dt = 0.0`) and opt-out zero-impact schema & state parity.
// -----------------------------------------------------------------------------

#[test]
fn paused_dt_zero_and_opt_out_zero_impact() {
    // 8a. Paused tick preserves `last_tension` without ECS mutation and commits empty trace tick.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps: 2,
        ..PhysicsConfig::default()
    };
    attach_constraint_trace(&mut sim);

    let bob = spawn_body(
        &mut sim,
        Vec3::new(0.0, 1.0, 0.0),
        RigidBody::dynamic(2.0).with_damping(0.0),
        None,
        Collider::sphere(0.1),
    );
    sim.world.insert(
        bob,
        DistanceConstraint::new_max_length(1.0).with_target_point(Vec3::new(0.0, 2.0, 0.0)),
    );
    let disabled = spawn_body(
        &mut sim,
        Vec3::new(5.0, 1.0, 0.0),
        RigidBody::dynamic(1.0),
        None,
        Collider::sphere(0.1),
    );
    sim.world.insert(
        disabled,
        DistanceConstraint {
            enabled: false,
            last_tension: 42.5,
            ..DistanceConstraint::default()
        },
    );

    sim.step().unwrap();
    let pre_len = constraint_trace(&sim).unwrap().samples().len();
    assert_eq!(pre_len, 2);
    let pre_bob_tension = sim
        .world
        .column::<DistanceConstraint>()
        .get(bob)
        .unwrap()
        .last_tension;
    assert!(pre_bob_tension > 10.0);
    let pre_bob_tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
    let pre_bob_rb = sim.world.column::<RigidBody>().get(bob).unwrap().clone();

    // Live tick 0 reset the disabled constraint's initial stale tension to +0.0.
    assert_eq!(
        sim.world
            .column::<DistanceConstraint>()
            .get(disabled)
            .unwrap()
            .last_tension
            .to_bits(),
        0.0_f32.to_bits()
    );
    // Inject a stale non-zero tension right before pausing; paused tick (`dt == 0.0`) must leave it untouched.
    sim.world
        .column_mut::<DistanceConstraint>()
        .get_mut(disabled)
        .unwrap()
        .last_tension = 42.5;
    sim.world.try_resource_mut::<Time>().unwrap().paused = true;
    sim.step().unwrap();
    {
        let cons = sim.world.column::<DistanceConstraint>();
        let con_bob = cons.get(bob).unwrap();
        let con_dis = cons.get(disabled).unwrap();
        assert_eq!(
            con_bob.last_tension.to_bits(),
            pre_bob_tension.to_bits(),
            "paused tick must preserve active last_tension unchanged"
        );
        assert_eq!(
            con_dis.last_tension.to_bits(),
            42.5_f32.to_bits(),
            "paused tick must NOT reset disabled constraint last_tension"
        );
        assert_tf_bits_eq(
            sim.world.column::<Transform>().get(bob).unwrap(),
            &pre_bob_tf,
            "paused.bob.tf",
        );
        assert_rb_bits_eq(
            sim.world.column::<RigidBody>().get(bob).unwrap(),
            &pre_bob_rb,
            "paused.bob.rb",
        );
        let trace = constraint_trace(&sim).unwrap();
        assert_eq!(trace.last_tick(), Some(1));
        assert_eq!(trace.last_tick_samples().count(), 0);
        assert_eq!(trace.samples().len(), pre_len);
    }

    // Unpausing resets the disabled constraint's stale last_tension to +0.0.
    sim.world.try_resource_mut::<Time>().unwrap().paused = false;
    sim.step().unwrap();
    assert_eq!(
        sim.world
            .column::<DistanceConstraint>()
            .get(disabled)
            .unwrap()
            .last_tension
            .to_bits(),
        0.0_f32.to_bits()
    );

    // 8b. Opt-out zero impact: omitting CONSTRAINTS_PLUGIN omits schema entries & matches baseline.
    for angular in [false, true] {
        let base_plugin = if angular { &ANGULAR_PLUGIN } else { &PLUGIN };
        let mut app_opt_out = App::new();
        app_opt_out.tick_hz = 60;
        app_opt_out.plugin(base_plugin);
        let desc_out = app_opt_out.describe(&Overrides::default()).unwrap();
        assert!(
            !desc_out["components"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["name"] == "distance_constraint"),
            "angular={angular}: opt-out describe()[components] must omit distance_constraint"
        );
        let writes_out = desc_out["systems"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == "physics::step")
            .unwrap()["writes"]
            .as_array()
            .unwrap();
        assert!(
            !writes_out.iter().any(|w| w == "distance_constraint"),
            "angular={angular}: opt-out physics::step writes must omit distance_constraint"
        );

        let mut app_with = App::new();
        app_with.tick_hz = 60;
        app_with.plugin(base_plugin).plugin(&CONSTRAINTS_PLUGIN);
        let desc_with = app_with.describe(&Overrides::default()).unwrap();
        assert!(
            desc_with["components"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["name"] == "distance_constraint")
        );
        let writes_with = desc_with["systems"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == "physics::step")
            .unwrap()["writes"]
            .as_array()
            .unwrap();
        assert!(writes_with.iter().any(|w| w == "distance_constraint"));

        let run_no_constraints = |app: &App| -> (String, Transform, RigidBody) {
            let mut s = app.build(&Config::default()).unwrap();
            *s.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
                gravity: Vec3::new(0.0, -9.81, 0.0),
                floor_y: Some(0.0),
                substeps: 2,
                ..PhysicsConfig::default()
            };
            let b = spawn_body(
                &mut s,
                Vec3::new(0.0, 1.0, 0.0),
                RigidBody::dynamic(1.0).with_velocity(Vec3::new(2.0, 0.0, 0.0)),
                angular.then(|| AngularBody::solid_sphere(1.0, 0.25)),
                Collider::sphere(0.25),
            );
            for _ in 0..20 {
                s.step().unwrap();
            }
            (
                s.hash().unwrap(),
                s.world.column::<Transform>().get(b).unwrap().clone(),
                s.world.column::<RigidBody>().get(b).unwrap().clone(),
            )
        };
        let (h_base_a, tf_out, rb_out) = run_no_constraints(&app_opt_out);
        let (h_base_b, _, _) = run_no_constraints(&app_opt_out);
        let (_, tf_with, rb_with) = run_no_constraints(&app_with);
        assert_eq!(h_base_a, h_base_b);
        assert_tf_bits_eq(&tf_out, &tf_with, &format!("opt_out.angular={angular}.tf"));
        assert_rb_bits_eq(&rb_out, &rb_with, &format!("opt_out.angular={angular}.rb"));
    }
}

// -----------------------------------------------------------------------------
// 9. Atomic validation errors (`E-PHYSICS`), disabled missing target, `E-ACCESS`, `E-SCHEDULE`.
// -----------------------------------------------------------------------------

fn snapshot_non_event_store_hashes(sim: &Sim) -> Vec<(String, Option<u64>)> {
    sim.world
        .info()
        .iter()
        .enumerate()
        .filter(|(_, info)| info.kind.name() != "event")
        .map(|(idx, info)| (info.name.clone(), sim.world.try_store_hash(idx).unwrap()))
        .collect()
}

fn assert_step_fails_atomically(
    sim: &mut Sim,
    expected_code: &str,
    bystander: Entity,
    label: &str,
) {
    let pre_tick = sim.tick();
    let pre_store_hashes = snapshot_non_event_store_hashes(sim);
    let pre_tf = sim
        .world
        .column::<Transform>()
        .get(bystander)
        .unwrap()
        .clone();
    let pre_rb = sim
        .world
        .column::<RigidBody>()
        .get(bystander)
        .unwrap()
        .clone();
    let pre_trace_len = constraint_trace(sim).map(|t| t.samples().len());
    let pre_trace_tick = constraint_trace(sim).and_then(|t| t.last_tick());

    let err = sim
        .step()
        .expect_err(&format!("{label}: expected {expected_code}"));
    assert_eq!(err.code, expected_code, "{label}: got {err:?}");

    assert_eq!(
        sim.tick(),
        pre_tick,
        "{label}: failed step must leave sim.tick() unchanged"
    );
    assert_eq!(
        snapshot_non_event_store_hashes(sim),
        pre_store_hashes,
        "{label}: failed step must leave all component/resource ECS stores unchanged"
    );
    assert_tf_bits_eq(
        sim.world.column::<Transform>().get(bystander).unwrap(),
        &pre_tf,
        &format!("{label}.bystander.tf"),
    );
    assert_rb_bits_eq(
        sim.world.column::<RigidBody>().get(bystander).unwrap(),
        &pre_rb,
        &format!("{label}.bystander.rb"),
    );
    assert_eq!(
        constraint_trace(sim).map(|t| t.samples().len()),
        pre_trace_len,
        "{label}: failed step must leave trace length unchanged"
    );
    assert_eq!(
        constraint_trace(sim).and_then(|t| t.last_tick()),
        pre_trace_tick,
        "{label}: failed step must leave trace last_tick unchanged"
    );
}

#[test]
fn atomic_validation_errors_e_physics_and_wrong_kind_e_access() {
    let make_sim = || {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: Some(0.0),
            substeps: 2,
            ..PhysicsConfig::default()
        };
        attach_constraint_trace(&mut sim);
        let bystander = spawn_body(
            &mut sim,
            Vec3::new(10.0, 2.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.2),
        );
        (sim, bystander)
    };

    // 9a. Invalid numeric fields (NaN, negative, out-of-range).
    let invalid_fields = [
        (
            "nan_anchor_local",
            DistanceConstraint::default().with_anchor_local(Vec3::new(f32::NAN, 0.0, 0.0)),
        ),
        (
            "nan_length_start",
            DistanceConstraint::default().with_length_ramp(f32::NAN, 1.0),
        ),
        (
            "neg_length_start",
            DistanceConstraint::default().with_length_ramp(-0.01, 1.0),
        ),
        (
            "neg_length_end",
            DistanceConstraint::default().with_length_ramp(1.0, -0.01),
        ),
        (
            "neg_compliance",
            DistanceConstraint::default().with_compliance(-1e-4),
        ),
        (
            "neg_damping",
            DistanceConstraint::default().with_damping(-1e-4),
        ),
        (
            "oob_length_end",
            DistanceConstraint::default().with_length_ramp(0.0, 10_001.0),
        ),
        (
            "oob_compliance",
            DistanceConstraint::default().with_compliance(1_001.0),
        ),
        (
            "oob_damping",
            DistanceConstraint::default().with_damping(1_001.0),
        ),
        (
            "oob_target_point",
            DistanceConstraint::default().with_target_point(Vec3::new(10_001.0, 0.0, 0.0)),
        ),
        (
            "oob_target_velocity",
            DistanceConstraint::default().with_target_velocity(Vec3::new(0.0, -10_001.0, 0.0)),
        ),
        (
            "oob_last_tension",
            DistanceConstraint {
                last_tension: 1_000_001_000.0,
                ..DistanceConstraint::default()
            },
        ),
    ];
    for (label, bad_con) in invalid_fields {
        let (mut sim, bystander) = make_sim();
        let owner = spawn_body(
            &mut sim,
            Vec3::new(0.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(owner, bad_con);
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, label);
    }

    // 9b. Self-target.
    {
        let (mut sim, bystander) = make_sim();
        let owner = spawn_body(
            &mut sim,
            Vec3::new(0.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            owner,
            DistanceConstraint::new_max_length(1.0).with_target_entity(owner),
        );
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "self_target");
    }

    // 9c. Missing and despawned target_entity when enabled == true.
    {
        let (mut sim, bystander) = make_sim();
        let owner = spawn_body(
            &mut sim,
            Vec3::new(0.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            owner,
            DistanceConstraint::new_max_length(1.0).with_target_entity(Entity::new(999, 0)),
        );
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "missing_target");
    }
    {
        let (mut sim, bystander) = make_sim();
        let target = spawn_body(
            &mut sim,
            Vec3::new(0.0, 2.0, 0.0),
            RigidBody::static_body(),
            None,
            Collider::sphere(0.1),
        );
        let owner = spawn_body(
            &mut sim,
            Vec3::new(0.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            owner,
            DistanceConstraint::new_max_length(1.0).with_target_entity(target),
        );
        sim.world.despawn(target);
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "despawned_target");
    }

    // 9d. CharacterController owner and CharacterController target.
    {
        let (mut sim, bystander) = make_sim();
        let hero = sim.world.spawn();
        sim.world
            .insert(hero, Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)));
        sim.world.insert(hero, CharacterController::default());
        sim.world.insert(hero, Collider::capsule(0.3, 0.5));
        sim.world
            .insert(hero, DistanceConstraint::new_max_length(1.0));
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "cc_owner");
    }
    {
        let (mut sim, bystander) = make_sim();
        let hero = sim.world.spawn();
        sim.world
            .insert(hero, Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)));
        sim.world.insert(hero, CharacterController::default());
        sim.world.insert(hero, Collider::capsule(0.3, 0.5));
        let owner = spawn_body(
            &mut sim,
            Vec3::new(2.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            owner,
            DistanceConstraint::new_max_length(1.0).with_target_entity(hero),
        );
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "cc_target");
    }

    // 9e. Non-RigidBody owners (bare Collider, and bare Transform).
    {
        let (mut sim, bystander) = make_sim();
        let bare_col = sim.world.spawn();
        sim.world.insert(
            bare_col,
            Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        sim.world.insert(bare_col, Collider::sphere(0.2));
        sim.world
            .insert(bare_col, DistanceConstraint::new_max_length(1.0));
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "bare_collider_owner");
    }
    {
        let (mut sim, bystander) = make_sim();
        let bare_tf = sim.world.spawn();
        sim.world.insert(
            bare_tf,
            Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        sim.world
            .insert(bare_tf, DistanceConstraint::new_max_length(1.0));
        assert_step_fails_atomically(&mut sim, "E-PHYSICS", bystander, "bare_transform_owner");
    }

    // 9f. Disabled constraint with despawned/missing target succeeds and resets last_tension to +0.0.
    {
        let (mut sim, _) = make_sim();
        let target = spawn_body(
            &mut sim,
            Vec3::new(0.0, 2.0, 0.0),
            RigidBody::static_body(),
            None,
            Collider::sphere(0.1),
        );
        let owner = spawn_body(
            &mut sim,
            Vec3::new(0.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            owner,
            DistanceConstraint {
                enabled: false,
                target_entity: Some(target),
                last_tension: 77.0,
                ..DistanceConstraint::default()
            },
        );
        let neg_zero_owner = spawn_body(
            &mut sim,
            Vec3::new(2.0, 1.0, 0.0),
            RigidBody::dynamic(1.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            neg_zero_owner,
            DistanceConstraint {
                enabled: false,
                target_entity: Some(Entity::new(888, 0)),
                last_tension: -0.0,
                ..DistanceConstraint::default()
            },
        );
        sim.world.despawn(target);
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .column::<DistanceConstraint>()
                .get(owner)
                .unwrap()
                .last_tension
                .to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            sim.world
                .column::<DistanceConstraint>()
                .get(neg_zero_owner)
                .unwrap()
                .last_tension
                .to_bits(),
            0.0_f32.to_bits()
        );
    }

    // 9g. Misregistering DistanceConstraint as a resource or event fails loudly with E-ACCESS.
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&PLUGIN).resource(DistanceConstraint::default());
        let mut sim = app.build(&Config::default()).unwrap();
        let err = sim
            .step()
            .expect_err("resource-registered DistanceConstraint must fail with E-ACCESS");
        assert_eq!(err.code, "E-ACCESS", "got {err:?}");
    }
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&PLUGIN).event::<DistanceConstraint>();
        let mut sim = app.build(&Config::default()).unwrap();
        let err = sim
            .step()
            .expect_err("event-registered DistanceConstraint must fail with E-ACCESS");
        assert_eq!(err.code, "E-ACCESS", "got {err:?}");
    }

    // 9h. Unordered gameplay writer on DistanceConstraint fails loudly with E-SCHEDULE.
    {
        fn bad_writer(ctx: &mut Ctx<'_>) -> Result<(), Error> {
            let _ = ctx.write::<DistanceConstraint>()?;
            Ok(())
        }
        let mut app = App::new();
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        app.system("game::bad_constraint_writer", bad_writer)
            .writes::<DistanceConstraint>();
        app.schedule("[[tick]]\nname = \"game::bad_constraint_writer\"")
            .unwrap();
        let err = app
            .build(&Config::default())
            .expect_err("unordered writer on DistanceConstraint must fail with E-SCHEDULE");
        assert_eq!(err.code, "E-SCHEDULE", "got {err:?}");
    }
}

// -----------------------------------------------------------------------------
// 10. `Sim::replay()` determinism driven by winch commands / `InputRecord`.
// -----------------------------------------------------------------------------

reflect! {
    pub struct SetWinchRate {
        pub rate: f32 [-5.0..=5.0] = 0.0,
    }
}

reflect! {
    pub struct DetachWinch {
        pub detach: bool = false,
    }
}

reflect! {
    pub struct ReplayWinchState {
        pub payload: Entity = Entity { index: 0, generation: 0 },
        pub rate: f32 = 0.0,
        pub length: f32 = 0.5,
        pub detached: bool = false,
    }
}

fn replay_setup_system(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    *ctx.res_mut::<PhysicsConfig>()? = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        substeps: 4,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };
    let socket = ctx.spawn()?;
    ctx.insert(
        socket,
        Transform::from_translation(Vec3::new(0.0, 1.2, 0.0)),
    )?;
    ctx.insert(
        socket,
        RigidBody::kinematic().with_velocity(Vec3::new(1.2, 0.0, 0.0)),
    )?;
    ctx.insert(socket, Collider::cuboid(0.05, 0.05, 0.05))?;

    let payload = ctx.spawn()?;
    ctx.insert(
        payload,
        Transform::from_translation(Vec3::new(0.0, 0.55, 0.0)),
    )?;
    ctx.insert(
        payload,
        RigidBody::dynamic(1.5)
            .with_friction(0.55)
            .with_restitution(0.0),
    )?;
    ctx.insert(payload, AngularBody::solid_sphere(1.5, 0.15))?;
    ctx.insert(payload, Collider::sphere(0.15))?;
    ctx.insert(
        payload,
        DistanceConstraint::new_max_length(0.5)
            .with_target_entity(socket)
            .with_anchor_local(Vec3::new(0.0, 0.15, 0.0)),
    )?;

    *ctx.res_mut::<ReplayWinchState>()? = ReplayWinchState {
        payload,
        rate: 0.0,
        length: 0.5,
        detached: false,
    };
    Ok(())
}

fn replay_winch_system(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let mut state = ctx.res_mut::<ReplayWinchState>()?;
    for cmd in ctx.commands::<SetWinchRate>()? {
        state.rate = cmd.rate;
    }
    for cmd in ctx.commands::<DetachWinch>()? {
        if cmd.detach {
            state.detached = true;
        }
    }
    let mut cons = ctx.write::<DistanceConstraint>()?;
    if let Some(mut con) = cons.get_mut(state.payload) {
        if state.detached {
            con.enabled = false;
        } else if dt > 0.0 {
            let start = state.length;
            let end = dmath::clamp(start + state.rate * dt, 0.25, 2.0);
            con.length_start = start;
            con.length_end = end;
            state.length = end;
        }
    }
    Ok(())
}

#[test]
fn sim_replay_determinism_with_winch_commands() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN)
        .plugin(&CONSTRAINTS_PLUGIN)
        .resource(ReplayWinchState::default())
        .command::<SetWinchRate>("Set winch payout/reel-in speed (m/s)")
        .command::<DetachWinch>("Detach the payload from the winch tether");
    app.system("game::setup", replay_setup_system)
        .writes::<PhysicsConfig>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<AngularBody>()
        .writes::<Collider>()
        .writes::<DistanceConstraint>()
        .writes::<ReplayWinchState>()
        .spawns();
    app.system("game::winch", replay_winch_system)
        .writes::<ReplayWinchState>()
        .writes::<DistanceConstraint>();
    app.schedule(
        r#"
        startup = ["game::setup"]

        [[tick]]
        name = "game::winch"
        before = ["physics::step"]
        "#,
    )
    .unwrap();

    let mut live = app.build(&Config::default()).unwrap();
    attach_constraint_trace(&mut live);
    let payload = live.world.resource::<ReplayWinchState>().payload;

    let mut saw_taut = false;
    let total_ticks = 60_u64;
    for tick in 0..total_ticks {
        match tick {
            2 => live.command(SetWinchRate { rate: 1.5 }).unwrap(),
            20 => live.command(SetWinchRate { rate: -1.2 }).unwrap(),
            32 => live.command(SetWinchRate { rate: 0.8 }).unwrap(),
            45 => live.command(DetachWinch { detach: true }).unwrap(),
            _ => {}
        }
        live.step().unwrap();
        let t = live
            .world
            .column::<DistanceConstraint>()
            .get(payload)
            .unwrap()
            .last_tension;
        if tick < 45 && t > 1.0 {
            saw_taut = true;
        }
        if tick >= 45 {
            assert_eq!(t.to_bits(), 0.0_f32.to_bits());
        }
    }
    assert!(
        saw_taut,
        "payload must experience tension prior to detach command"
    );

    let live_hash = live.hash().unwrap();
    let live_tf = live
        .world
        .column::<Transform>()
        .get(payload)
        .unwrap()
        .clone();
    let live_rb = live
        .world
        .column::<RigidBody>()
        .get(payload)
        .unwrap()
        .clone();
    let live_ang = live
        .world
        .column::<AngularBody>()
        .get(payload)
        .unwrap()
        .clone();
    let live_tension = live
        .world
        .column::<DistanceConstraint>()
        .get(payload)
        .unwrap()
        .last_tension;

    let json = serde_json::to_string(&live.record()).unwrap();
    let parsed = InputRecord::parse(&json).unwrap();
    let replayed = Sim::replay(&app, &parsed, Vec::new(), total_ticks).unwrap();

    assert_eq!(replayed.hash().unwrap(), live_hash);
    assert_tf_bits_eq(
        replayed.world.column::<Transform>().get(payload).unwrap(),
        &live_tf,
        "replay.payload.tf",
    );
    assert_rb_bits_eq(
        replayed.world.column::<RigidBody>().get(payload).unwrap(),
        &live_rb,
        "replay.payload.rb",
    );
    assert_ang_bits_eq(
        replayed.world.column::<AngularBody>().get(payload).unwrap(),
        &live_ang,
        "replay.payload.ang",
    );
    assert_eq!(
        replayed
            .world
            .column::<DistanceConstraint>()
            .get(payload)
            .unwrap()
            .last_tension
            .to_bits(),
        live_tension.to_bits()
    );
}

// -----------------------------------------------------------------------------
// 11. Pass 1 adversarial audit regression tests (P0-1a, P0-1b, P1-1, P1-2,
//     P1-4 items 4, 5, 6).
// -----------------------------------------------------------------------------

#[test]
fn dual_pin_convergence_zero_oscillation() {
    for substeps in [1_u32, 2, 4] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(substeps);

        let a = spawn_body(
            &mut sim,
            Vec3::ZERO,
            RigidBody::static_body(),
            None,
            Collider::sphere(0.1).with_layer_mask(2, 2),
        );
        let b = spawn_body(
            &mut sim,
            Vec3::new(1.0, 0.0, 0.0),
            RigidBody::dynamic(1.0).with_damping(0.0),
            None,
            Collider::sphere(0.1).with_layer_mask(1, 1),
        );
        sim.world.insert(
            b,
            DistanceConstraint::pin_to_entity(a, Vec3::ZERO, Vec3::ZERO),
        );
        sim.world.insert(
            a,
            DistanceConstraint::pin_to_entity(b, Vec3::ZERO, Vec3::ZERO),
        );

        for tick in 0..10 {
            sim.step().unwrap();
            let tf_a = sim.world.column::<Transform>().get(a).unwrap().clone();
            let tf_b = sim.world.column::<Transform>().get(b).unwrap().clone();
            let rb_b = sim.world.column::<RigidBody>().get(b).unwrap().clone();
            assert_vec3_bits_eq(
                tf_a.translation,
                Vec3::ZERO,
                &format!("substeps={substeps} tick {tick}: static A must not move"),
            );
            assert!(
                tf_b.translation.length() < 1e-5,
                "substeps={substeps} tick {tick}: dual-pinned B must converge to origin without oscillation, got {:?} (dist={})",
                tf_b.translation,
                tf_b.translation.length()
            );
            assert!(
                rb_b.velocity.is_finite() && rb_b.velocity.length() < 1e-5,
                "substeps={substeps} tick {tick}: dual-pinned B velocity must remain near zero, got {:?}",
                rb_b.velocity
            );
        }
    }
}

#[test]
fn floor_contact_vs_rigid_tether_and_rod_live_projection() {
    let sphere_r = 0.20_f32;
    let slop = 0.001_f32;
    for baumgarte in [0.25_f32, 0.35, 1.0] {
        for substeps in [1_u32, 4] {
            // Case 1: Rigid MaxLength(0.80) pulling up alongside floor depenetration (no overshoot > 0.201).
            {
                let mut app = App::new();
                app.tick_hz = 60;
                app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
                let mut sim = app.build(&Config::default()).unwrap();
                *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
                    gravity: Vec3::ZERO,
                    floor_y: Some(0.0),
                    slop,
                    baumgarte,
                    substeps,
                    solver_iterations: 16,
                    ..PhysicsConfig::default()
                };

                let anchor = spawn_body(
                    &mut sim,
                    Vec3::new(0.0, 1.0, 0.0),
                    RigidBody::static_body(),
                    None,
                    Collider::sphere(0.05),
                );
                let ball = spawn_body(
                    &mut sim,
                    Vec3::new(0.0, 0.15, 0.0),
                    RigidBody::dynamic(1.0)
                        .with_restitution(0.0)
                        .with_damping(0.0),
                    None,
                    Collider::sphere(sphere_r),
                );
                sim.world.insert(
                    ball,
                    DistanceConstraint::new_max_length(0.80).with_target_entity(anchor),
                );

                sim.step().unwrap();
                let y = sim
                    .world
                    .column::<Transform>()
                    .get(ball)
                    .unwrap()
                    .translation
                    .y;
                let anchor_pos = sim
                    .world
                    .column::<Transform>()
                    .get(anchor)
                    .unwrap()
                    .translation;
                assert_vec3_bits_eq(
                    anchor_pos,
                    Vec3::new(0.0, 1.0, 0.0),
                    "max_length anchor immobile",
                );
                assert!(
                    y <= 0.201,
                    "baumgarte={baumgarte} substeps={substeps} MaxLength(0.80): live 2e must not overshoot above 0.201, got y={y}"
                );
                assert!(
                    y >= 0.198,
                    "baumgarte={baumgarte} substeps={substeps} MaxLength(0.80): floor penetration must stay bounded (y >= 0.198), got y={y}"
                );
            }

            // Case 2: Rigid FixedLength(0.90) pushing down against floor (bounded floor penetration
            // respecting single-application Baumgarte allowance plus 100% live pushback blocking).
            {
                let mut app = App::new();
                app.tick_hz = 60;
                app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
                let mut sim = app.build(&Config::default()).unwrap();
                *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
                    gravity: Vec3::ZERO,
                    floor_y: Some(0.0),
                    slop,
                    baumgarte,
                    substeps,
                    solver_iterations: 16,
                    ..PhysicsConfig::default()
                };

                let anchor = spawn_body(
                    &mut sim,
                    Vec3::new(0.0, 1.0, 0.0),
                    RigidBody::static_body(),
                    None,
                    Collider::sphere(0.05),
                );
                let ball = spawn_body(
                    &mut sim,
                    Vec3::new(0.0, 0.15, 0.0),
                    RigidBody::dynamic(1.0)
                        .with_restitution(0.0)
                        .with_damping(0.0),
                    None,
                    Collider::sphere(sphere_r),
                );
                sim.world.insert(
                    ball,
                    DistanceConstraint::new_fixed_length(0.90).with_target_entity(anchor),
                );

                sim.step().unwrap();
                let y = sim
                    .world
                    .column::<Transform>()
                    .get(ball)
                    .unwrap()
                    .translation
                    .y;
                let anchor_pos = sim
                    .world
                    .column::<Transform>()
                    .get(anchor)
                    .unwrap()
                    .translation;
                assert_vec3_bits_eq(
                    anchor_pos,
                    Vec3::new(0.0, 1.0, 0.0),
                    "fixed_length anchor immobile",
                );
                let expected_first_y = sphere_r - slop - (0.05 - slop) * (1.0 - baumgarte);
                if substeps == 1 {
                    assert!(
                        (y - expected_first_y).abs() < 1e-4,
                        "baumgarte={baumgarte} substeps=1 FixedLength(0.90): expected single-application target y={expected_first_y}, got y={y}"
                    );
                }
                assert!(
                    y.is_finite() && y >= expected_first_y - 1e-3 && y <= 0.201,
                    "baumgarte={baumgarte} substeps={substeps} FixedLength(0.90): live 2e must keep floor penetration bounded (y in [{}, 0.201]), got y={y}",
                    expected_first_y - 1e-3
                );
            }
        }
    }

    // baumgarte = 0.0: leave initial overlap untouched while still blocking 100% of rigid
    // constraint pushback into the floor (including sub-slop initial contacts).
    let zero_slop = 0.002_f32;
    for substeps in [1_u32, 4] {
        for (label, start_y, expected_min_y, expected_max_y) in [
            ("initial overlap y=0.15", 0.15_f32, 0.149_f32, 0.151_f32),
            ("sub-slop y=0.1999", 0.1999_f32, 0.197_f32, 0.201_f32),
        ] {
            let mut app = App::new();
            app.tick_hz = 60;
            app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
            let mut sim = app.build(&Config::default()).unwrap();
            *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
                gravity: Vec3::ZERO,
                floor_y: Some(0.0),
                slop: zero_slop,
                baumgarte: 0.0,
                substeps,
                solver_iterations: 16,
                ..PhysicsConfig::default()
            };

            let anchor = spawn_body(
                &mut sim,
                Vec3::new(0.0, 1.0, 0.0),
                RigidBody::static_body(),
                None,
                Collider::sphere(0.05),
            );
            let ball = spawn_body(
                &mut sim,
                Vec3::new(0.0, start_y, 0.0),
                RigidBody::dynamic(1.0)
                    .with_restitution(0.0)
                    .with_damping(0.0),
                None,
                Collider::sphere(sphere_r),
            );
            sim.world.insert(
                ball,
                DistanceConstraint::new_fixed_length(0.90).with_target_entity(anchor),
            );

            sim.step().unwrap();
            let y = sim
                .world
                .column::<Transform>()
                .get(ball)
                .unwrap()
                .translation
                .y;
            assert!(
                y.is_finite() && y >= expected_min_y && y <= expected_max_y,
                "baumgarte=0.0 substeps={substeps} {label}: expected y in [{expected_min_y}, {expected_max_y}], got y={y}"
            );
        }
    }
}

#[test]
fn high_damping_compliant_spring_hookes_law_and_zero_rest_velocity() {
    let mass = 2.0_f32;
    let g = 9.81_f32;
    let compliance = 0.05_f32;
    let damping = 20.0_f32;
    let expected_weight = mass * g; // 19.62 N
    let eq_stretch = expected_weight * compliance; // 0.981 m
    let anchor = Vec3::new(0.0, 2.0, 0.0);
    let length = 1.0_f32;

    for substeps in [1_u32, 4, 8] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -g, 0.0),
            floor_y: None,
            substeps,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };

        // Start from rest length so the overdamped spring genuinely settles to eq_stretch.
        let bob = spawn_body(
            &mut sim,
            Vec3::new(0.0, anchor.y - length, 0.0),
            RigidBody::dynamic(mass).with_damping(0.0),
            Some(AngularBody::solid_sphere(mass, 0.1).with_angular_damping(0.0)),
            Collider::sphere(0.1),
        );
        sim.world.insert(
            bob,
            DistanceConstraint::new_fixed_length(length)
                .with_target_point(anchor)
                .with_compliance(compliance)
                .with_damping(damping),
        );

        for _ in 0..720 {
            sim.step().unwrap();
        }
        let tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
        let rb = sim.world.column::<RigidBody>().get(bob).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .clone();
        let actual_stretch = (anchor - tf.translation).length() - length;
        assert!(
            (actual_stretch - eq_stretch).abs() < 1e-3,
            "substeps={substeps}: stretch={actual_stretch} != eq_stretch={eq_stretch}"
        );
        assert!(
            rb.velocity.y.abs() < 1e-3,
            "substeps={substeps}: rest velocity.y must settle to 0, got {}",
            rb.velocity.y
        );
        assert!(
            (con.last_tension - expected_weight).abs() < 0.05,
            "substeps={substeps}: last_tension={} != {expected_weight}",
            con.last_tension
        );
    }
}

#[test]
fn off_diagonal_ill_conditioned_pin_fallback_live_sim() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps: 2,
        solver_iterations: 8,
        ..PhysicsConfig::default()
    };
    attach_constraint_trace(&mut sim);

    let anchor_local = Vec3::new(10_000.0, 1.0, 0.0);
    let body = spawn_body(
        &mut sim,
        -anchor_local,
        RigidBody::dynamic(50_000.0).with_damping(0.0),
        Some(AngularBody::new(Vec3::splat(1.0e-9)).with_angular_damping(0.0)),
        Collider::sphere(0.1),
    );
    sim.world.insert(
        body,
        DistanceConstraint::pin_to_point(Vec3::ZERO, anchor_local),
    );

    let mut saw_fallback = false;
    for tick in 0..5 {
        sim.step().unwrap();
        let tf = sim.world.column::<Transform>().get(body).unwrap().clone();
        let rb = sim.world.column::<RigidBody>().get(body).unwrap().clone();
        let ang = sim.world.column::<AngularBody>().get(body).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(body)
            .unwrap()
            .clone();
        assert!(
            tf.translation.is_finite() && tf.rotation.is_finite(),
            "tick {tick}: Transform must stay finite"
        );
        assert!(
            rb.velocity.is_finite() && ang.angular_velocity.is_finite(),
            "tick {tick}: velocities must stay finite"
        );
        assert!(
            con.last_tension.is_finite() && con.last_tension > 0.0,
            "tick {tick}: last_tension must be finite and > 0.0, got {}",
            con.last_tension
        );
        for s in constraint_trace(&sim).unwrap().last_tick_samples() {
            assert!(
                s.is_pin,
                "tick {tick} substep {}: expected is_pin",
                s.substep
            );
            assert!(
                s.impulse_a.is_finite() && s.impulse_a.length() > 0.0,
                "tick {tick} substep {}: impulse_a must be finite and nonzero, got {:?}",
                s.substep,
                s.impulse_a
            );
            if s.used_fallback {
                saw_fallback = true;
            }
        }
    }
    assert!(
        saw_fallback,
        "off-diagonal ill-conditioned 3-DOF pin must trigger Cholesky fallback in live sim"
    );
}

#[test]
fn pre_stretched_rigid_max_length_no_tension_spike() {
    for substeps in [1_u32, 8] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(substeps);

        let bob = spawn_body(
            &mut sim,
            Vec3::new(1.25, 0.0, 0.0),
            RigidBody::dynamic(1.0).with_damping(0.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            bob,
            DistanceConstraint::new_max_length(1.0).with_target_point(Vec3::ZERO),
        );

        sim.step().unwrap();
        let tf = sim.world.column::<Transform>().get(bob).unwrap().clone();
        let rb = sim.world.column::<RigidBody>().get(bob).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .clone();
        let dist = tf.translation.length();
        assert!(
            dist <= 1.001,
            "substeps={substeps}: 2e must pull pre-stretched rigid tether back to <= 1.001 m, got {dist}"
        );
        assert!(
            rb.velocity.length() < 1e-5,
            "substeps={substeps}: pre-stretched rigid tether must not slingshot velocity, got {:?}",
            rb.velocity
        );
        assert_eq!(
            con.last_tension.to_bits(),
            0.0_f32.to_bits(),
            "substeps={substeps}: pre-stretched rigid tether must have exact +0.0 tension (no C/sub_dt^2 spike), got {}",
            con.last_tension
        );
    }
}

#[test]
fn winch_reel_into_pin_mid_tick_transition() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    let substeps = 4_u32;
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };
    attach_constraint_trace(&mut sim);

    let target = Vec3::new(0.0, 1.0, 0.0);
    let anchor_local = Vec3::new(0.0, 0.1, 0.0);
    let payload = spawn_body(
        &mut sim,
        Vec3::new(0.2, 0.9, 0.0),
        RigidBody::dynamic(1.0).with_damping(0.0),
        Some(AngularBody::solid_sphere(1.0, 0.1).with_angular_damping(0.0)),
        Collider::sphere(0.1),
    );
    sim.world.insert(
        payload,
        DistanceConstraint::new_fixed_length(0.2)
            .with_length_ramp(0.2, 0.0)
            .with_target_point(target)
            .with_anchor_local(anchor_local),
    );

    sim.step().unwrap();
    let tf = sim
        .world
        .column::<Transform>()
        .get(payload)
        .unwrap()
        .clone();
    let rb = sim
        .world
        .column::<RigidBody>()
        .get(payload)
        .unwrap()
        .clone();
    let ang = sim
        .world
        .column::<AngularBody>()
        .get(payload)
        .unwrap()
        .clone();
    let con = sim
        .world
        .column::<DistanceConstraint>()
        .get(payload)
        .unwrap()
        .clone();
    assert!(tf.translation.is_finite() && tf.rotation.is_finite());
    assert!(rb.velocity.is_finite() && ang.angular_velocity.is_finite());
    assert!(con.last_tension.is_finite());

    let anchor_err = (world_anchor(&tf, anchor_local) - target).length();
    assert!(
        anchor_err < 1e-4,
        "anchor must converge onto target when reeling into pin, err={anchor_err}"
    );

    let trace = constraint_trace(&sim).unwrap();
    let samples: Vec<_> = trace.last_tick_samples().copied().collect();
    assert_eq!(samples.len(), substeps as usize);
    for (idx, s) in samples.iter().enumerate() {
        assert_eq!(s.substep, idx as u32);
        let expect_pin = idx == 3;
        assert_eq!(
            s.is_pin, expect_pin,
            "substep {idx}: expected is_pin={expect_pin}, got {}",
            s.is_pin
        );
    }
}

#[test]
fn reversed_static_ownership_and_rotating_kinematic_target() {
    // Part A: Static owner constraining a dynamic target_entity under gravity.
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 4,
            solver_iterations: 16,
            ..PhysicsConfig::default()
        };

        let anchor_pos = Vec3::new(0.0, 2.0, 0.0);
        let mass = 2.0_f32;
        let tether_len = 1.0_f32;
        let static_owner = spawn_body(
            &mut sim,
            anchor_pos,
            RigidBody::static_body(),
            None,
            Collider::sphere(0.05),
        );
        let dyn_target = spawn_body(
            &mut sim,
            Vec3::new(0.0, anchor_pos.y - tether_len, 0.0),
            RigidBody::dynamic(mass).with_damping(0.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            static_owner,
            DistanceConstraint::new_max_length(tether_len).with_target_entity(dyn_target),
        );

        let owner_tf0 = sim
            .world
            .column::<Transform>()
            .get(static_owner)
            .unwrap()
            .clone();
        let owner_rb0 = sim
            .world
            .column::<RigidBody>()
            .get(static_owner)
            .unwrap()
            .clone();

        for _ in 0..60 {
            sim.step().unwrap();
        }
        assert_tf_bits_eq(
            sim.world.column::<Transform>().get(static_owner).unwrap(),
            &owner_tf0,
            "static_owner.tf",
        );
        assert_rb_bits_eq(
            sim.world.column::<RigidBody>().get(static_owner).unwrap(),
            &owner_rb0,
            "static_owner.rb",
        );
        let target_pos = sim
            .world
            .column::<Transform>()
            .get(dyn_target)
            .unwrap()
            .translation;
        let dist = (target_pos - anchor_pos).length();
        assert!(
            (dist - tether_len).abs() < 1e-3,
            "dynamic target must be held at tether length, dist={dist}"
        );
        let tension = sim
            .world
            .column::<DistanceConstraint>()
            .get(static_owner)
            .unwrap()
            .last_tension;
        assert!(
            (tension - mass * 9.81).abs() < 0.05,
            "reversed static-owner tether must report hanging weight ~19.62 N, got {tension}"
        );
    }

    // Part B: Rotating kinematic target with nonzero AngularBody.angular_velocity and lever arm.
    {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(4);

        let target_anchor_local = Vec3::new(1.0, 0.0, 0.0);
        let omega = Vec3::new(0.0, 4.0, 0.0);
        // At t = 0, socket is at (1, 2, 0) with tangential velocity omega x r = (0, 0, -4.0) m/s.
        let kin = spawn_body(
            &mut sim,
            Vec3::new(0.0, 2.0, 0.0),
            RigidBody::kinematic(),
            Some(AngularBody::solid_sphere(1.0, 0.5).with_angular_velocity(omega)),
            Collider::sphere(0.1).with_layer_mask(2, 2),
        );
        let bob = spawn_body(
            &mut sim,
            Vec3::new(1.0, 2.0, 0.5),
            RigidBody::dynamic(1.0).with_damping(0.0),
            None,
            Collider::sphere(0.1).with_layer_mask(1, 1),
        );
        sim.world.insert(
            bob,
            DistanceConstraint::new_max_length(0.5)
                .with_target_entity(kin)
                .with_target_anchor_local(target_anchor_local),
        );

        sim.step().unwrap();
        let rb_bob = sim.world.column::<RigidBody>().get(bob).unwrap().clone();
        let tf_kin = sim.world.column::<Transform>().get(kin).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .clone();
        assert!(
            tf_kin.rotation != Quat::IDENTITY,
            "rotating kinematic target must advance its rotation"
        );
        assert!(
            con.last_tension > 0.0,
            "rotating kinematic socket must pull tether taut, tension={}",
            con.last_tension
        );
        assert!(
            rb_bob.velocity.z < -3.0,
            "tethered dynamic body must receive tangential -Z velocity from rotating kinematic lever arm, got {:?}",
            rb_bob.velocity
        );
    }
}

#[test]
fn slack_constraint_preserves_exact_single_step_baumgarte() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    let slop = 0.001_f32;
    let baumgarte = 0.25_f32;
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: Some(0.0),
        slop,
        baumgarte,
        substeps: 1,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };

    let sphere_r = 0.20_f32;
    let start_y = 0.15_f32; // depth = 0.05
    let ball = spawn_body(
        &mut sim,
        Vec3::new(0.0, start_y, 0.0),
        RigidBody::dynamic(1.0)
            .with_restitution(0.0)
            .with_damping(0.0),
        None,
        Collider::sphere(sphere_r),
    );

    // Unrelated enabled-but-slack MaxLength tether elsewhere in the world.
    let other_anchor = spawn_body(
        &mut sim,
        Vec3::new(10.0, 5.0, 0.0),
        RigidBody::static_body(),
        None,
        Collider::sphere(0.05),
    );
    let other_bob = spawn_body(
        &mut sim,
        Vec3::new(10.0, 4.0, 0.0),
        RigidBody::dynamic(1.0).with_damping(0.0),
        None,
        Collider::sphere(0.1),
    );
    sim.world.insert(
        other_bob,
        DistanceConstraint::new_max_length(10.0).with_target_entity(other_anchor),
    );

    sim.step().unwrap();
    let end_y = sim
        .world
        .column::<Transform>()
        .get(ball)
        .unwrap()
        .translation
        .y;
    let lift = end_y - start_y;
    let expected_lift = baumgarte * (0.05 - slop); // 0.01225 m (NOT 0.6836 * 0.049 ≈ 0.0335 m)
    assert!(
        (lift - expected_lift).abs() < 1e-4,
        "unrelated slack constraint must not compound Baumgarte: lift={lift}, expected={expected_lift}"
    );
}

#[test]
fn rayleigh_quotient_pin_fallback_live_sim() {
    let cases = [
        (
            1_000_000.0_f32,
            1.0e-9_f32,
            Vec3::new(10_000.0, 0.03, 0.0),
            true,
        ),
        (
            1_000_000.0_f32,
            1.0e-9_f32,
            Vec3::new(10_000.0, 0.01, 0.0),
            true,
        ),
        (1.0_f32, 1.0_f32, Vec3::new(10_000.0, 10_000.0, 0.0), false),
    ];

    for (mass, inertia, anchor_local, expect_fallback) in cases {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: None,
            substeps: 2,
            solver_iterations: 8,
            ..PhysicsConfig::default()
        };
        attach_constraint_trace(&mut sim);

        let body = spawn_body(
            &mut sim,
            -anchor_local,
            RigidBody::dynamic(mass).with_damping(0.0),
            Some(AngularBody::new(Vec3::splat(inertia)).with_angular_damping(0.0)),
            Collider::sphere(0.1),
        );
        sim.world.insert(
            body,
            DistanceConstraint::pin_to_point(Vec3::ZERO, anchor_local),
        );

        for tick in 0..3 {
            sim.step().unwrap();
            let tf = sim.world.column::<Transform>().get(body).unwrap().clone();
            let rb = sim.world.column::<RigidBody>().get(body).unwrap().clone();
            let ang = sim.world.column::<AngularBody>().get(body).unwrap().clone();
            let con = sim
                .world
                .column::<DistanceConstraint>()
                .get(body)
                .unwrap()
                .clone();
            assert!(
                tf.translation.is_finite() && tf.rotation.is_finite(),
                "m={mass} r={anchor_local:?} tick {tick}: Transform must stay finite"
            );
            assert!(
                rb.velocity.is_finite() && ang.angular_velocity.is_finite(),
                "m={mass} r={anchor_local:?} tick {tick}: velocities must stay finite"
            );
            assert!(
                con.last_tension.is_finite() && con.last_tension > 0.0,
                "m={mass} r={anchor_local:?} tick {tick}: last_tension must be finite and > 0, got {}",
                con.last_tension
            );
            for s in constraint_trace(&sim).unwrap().last_tick_samples() {
                assert!(s.is_pin);
                assert_eq!(
                    s.used_fallback, expect_fallback,
                    "m={mass} I={inertia} r={anchor_local:?} tick {tick} substep {}: expected used_fallback={expect_fallback}",
                    s.substep
                );
                assert!(s.impulse_a.is_finite() && s.impulse_a.length() > 0.0);
            }
        }
    }
}

#[test]
fn compliant_max_length_mid_substep_slack_to_taut_activation() {
    for (start_pos, init_vel) in [
        (Vec3::new(0.85, 0.0, 0.0), Vec3::new(18.0, 0.0, 0.0)), // collinear crossing
        (Vec3::new(0.50, 0.0, 0.0), Vec3::new(0.0, 72.0, 0.0)), // pure transverse crossing
    ] {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(1);
        attach_constraint_trace(&mut sim);

        let bob = spawn_body(
            &mut sim,
            start_pos,
            RigidBody::dynamic(1.0)
                .with_velocity(init_vel)
                .with_damping(0.0),
            None,
            Collider::sphere(0.1),
        );
        sim.world.insert(
            bob,
            DistanceConstraint::new_max_length(1.0)
                .with_target_point(Vec3::ZERO)
                .with_compliance(0.01),
        );

        sim.step().unwrap();
        let rb = sim.world.column::<RigidBody>().get(bob).unwrap().clone();
        let con = sim
            .world
            .column::<DistanceConstraint>()
            .get(bob)
            .unwrap()
            .clone();
        assert!(rb.velocity.is_finite());
        assert!(
            con.last_tension.is_finite() && con.last_tension > 0.0,
            "start={start_pos:?} vel={init_vel:?}: expected immediate taut tension, got {}",
            con.last_tension
        );
        let samples: Vec<_> = constraint_trace(&sim)
            .unwrap()
            .last_tick_samples()
            .copied()
            .collect();
        assert_eq!(samples.len(), 1);
        assert!(samples[0].active);
        assert!(samples[0].tension > 0.0);
        // Velocity along outward end-of-substep direction must be pulled inward (no sign flip).
        let free_end = start_pos + init_vel * (sim.dt() as f32);
        let out_dir = free_end.normalize();
        assert!(
            rb.velocity.dot(out_dir) < init_vel.dot(out_dir),
            "start={start_pos:?} vel={init_vel:?}: outward speed must decrease on catch"
        );
        if start_pos.x > 0.0 && init_vel.y > 0.0 {
            assert!(
                rb.velocity.x < 0.0,
                "start={start_pos:?} vel={init_vel:?}: transverse crossing must pull inward in X, got {}",
                rb.velocity.x
            );
        }
    }
}

#[test]
fn compliant_winch_reel_into_pin_mid_tick_transition() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    let substeps = 4_u32;
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: None,
        substeps,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };
    attach_constraint_trace(&mut sim);

    let target = Vec3::new(0.0, 1.0, 0.0);
    let anchor_local = Vec3::new(0.0, 0.1, 0.0);
    let start_pos = Vec3::new(0.2, 0.9, 0.0);
    let initial_err = (start_pos + anchor_local - target).length();
    let payload = spawn_body(
        &mut sim,
        start_pos,
        RigidBody::dynamic(1.0).with_damping(0.0),
        Some(AngularBody::solid_sphere(1.0, 0.1).with_angular_damping(0.0)),
        Collider::sphere(0.1),
    );
    sim.world.insert(
        payload,
        DistanceConstraint::new_fixed_length(0.2)
            .with_length_ramp(0.2, 0.0)
            .with_target_point(target)
            .with_anchor_local(anchor_local)
            .with_compliance(0.005),
    );

    sim.step().unwrap();
    let tf = sim
        .world
        .column::<Transform>()
        .get(payload)
        .unwrap()
        .clone();
    let rb = sim
        .world
        .column::<RigidBody>()
        .get(payload)
        .unwrap()
        .clone();
    let ang = sim
        .world
        .column::<AngularBody>()
        .get(payload)
        .unwrap()
        .clone();
    let con = sim
        .world
        .column::<DistanceConstraint>()
        .get(payload)
        .unwrap()
        .clone();
    assert!(tf.translation.is_finite() && tf.rotation.is_finite());
    assert!(rb.velocity.is_finite() && ang.angular_velocity.is_finite());
    assert!(con.last_tension.is_finite() && con.last_tension > 0.0);

    let final_err = (world_anchor(&tf, anchor_local) - target).length();
    assert!(
        final_err < initial_err,
        "compliant winch reel-in must pull anchor toward target: initial={initial_err}, final={final_err}"
    );

    let trace = constraint_trace(&sim).unwrap();
    let samples: Vec<_> = trace.last_tick_samples().copied().collect();
    assert_eq!(samples.len(), substeps as usize);
    for (idx, s) in samples.iter().enumerate() {
        assert_eq!(s.substep, idx as u32);
        let expect_pin = idx == 3;
        assert_eq!(
            s.is_pin, expect_pin,
            "compliant substep {idx}: expected is_pin={expect_pin}, got {}",
            s.is_pin
        );
    }
}

#[test]
fn combined_compliant_and_rigid_with_floor_contact_and_snapshot_parity() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        slop: 0.001,
        baumgarte: 0.25,
        substeps: 4,
        solver_iterations: 16,
        ..PhysicsConfig::default()
    };

    let sphere_r = 0.15_f32;
    let body = spawn_body(
        &mut sim,
        Vec3::new(0.0, 0.14, 0.0),
        RigidBody::dynamic(2.0)
            .with_friction(0.5)
            .with_restitution(0.0)
            .with_damping(0.0),
        Some(AngularBody::solid_sphere(2.0, sphere_r).with_angular_damping(0.0)),
        Collider::sphere(sphere_r),
    );
    // Body owns the compliant constraint pulling upward/right toward (0.6, 1.0, 0.0).
    sim.world.insert(
        body,
        DistanceConstraint::new_fixed_length(0.9)
            .with_target_point(Vec3::new(0.6, 1.0, 0.0))
            .with_compliance(0.02)
            .with_damping(4.0),
    );
    // Static anchor owns the rigid constraint tying the same body horizontally toward (-1.0, 0.15, 0.0).
    let rigid_anchor = spawn_body(
        &mut sim,
        Vec3::new(-1.0, 0.15, 0.0),
        RigidBody::static_body(),
        None,
        Collider::sphere(0.05),
    );
    sim.world.insert(
        rigid_anchor,
        DistanceConstraint::new_max_length(1.0).with_target_entity(body),
    );

    let mut saw_both_tensions_and_floor = false;
    let mut snap = None;
    for tick in 0..30 {
        sim.step().unwrap();
        let tf = sim.world.column::<Transform>().get(body).unwrap().clone();
        let rb = sim.world.column::<RigidBody>().get(body).unwrap().clone();
        let ang = sim.world.column::<AngularBody>().get(body).unwrap().clone();
        let c_soft = sim
            .world
            .column::<DistanceConstraint>()
            .get(body)
            .unwrap()
            .clone();
        let c_rigid = sim
            .world
            .column::<DistanceConstraint>()
            .get(rigid_anchor)
            .unwrap()
            .clone();
        assert!(tf.translation.is_finite() && tf.rotation.is_finite());
        assert!(rb.velocity.is_finite() && ang.angular_velocity.is_finite());
        assert!(c_soft.last_tension.is_finite() && c_rigid.last_tension.is_finite());
        let pen = sphere_r - tf.translation.y;
        assert!(
            pen < 0.015,
            "tick {tick}: floor penetration exceeded bound: {pen}"
        );
        if (rb.grounded || pen > 0.0) && c_soft.last_tension > 0.0 && c_rigid.last_tension > 0.0 {
            saw_both_tensions_and_floor = true;
        }
        if tick == 9 {
            snap = Some(sim.snapshot());
        }
    }
    assert!(
        saw_both_tensions_and_floor,
        "expected combined body to experience floor contact alongside both compliant and rigid tensions"
    );

    let snap = snap.expect("captured mid-run snapshot at tick 10");
    let h1 = sim.hash().unwrap();
    let tf1 = sim.world.column::<Transform>().get(body).unwrap().clone();
    let rb1 = sim.world.column::<RigidBody>().get(body).unwrap().clone();
    let ang1 = sim.world.column::<AngularBody>().get(body).unwrap().clone();

    sim.restore(&snap).unwrap();
    for _ in 0..20 {
        sim.step().unwrap();
    }
    assert_eq!(sim.hash().unwrap(), h1);
    assert_tf_bits_eq(
        sim.world.column::<Transform>().get(body).unwrap(),
        &tf1,
        "combined.tf",
    );
    assert_rb_bits_eq(
        sim.world.column::<RigidBody>().get(body).unwrap(),
        &rb1,
        "combined.rb",
    );
    assert_ang_bits_eq(
        sim.world.column::<AngularBody>().get(body).unwrap(),
        &ang1,
        "combined.ang",
    );
}

#[test]
fn two_body_pin_rayleigh_bisector_counterexample_b_live() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(1);
    attach_constraint_trace(&mut sim);

    let r_a = Vec3::new(10_000.0, 0.0, 0.0);
    let r_b = Vec3::new(10_000.0, 0.0015, 0.0);
    let mass = 1_000_000.0_f32;
    let inertia = Vec3::splat(1.0e-9);

    let body_a = spawn_body(
        &mut sim,
        -r_a,
        RigidBody::dynamic(mass)
            .with_velocity(Vec3::new(0.0, 0.0, 1.0))
            .with_damping(0.0),
        Some(AngularBody::new(inertia).with_angular_damping(0.0)),
        Collider::sphere(0.01).as_sensor(),
    );
    let body_b = spawn_body(
        &mut sim,
        -r_b,
        RigidBody::dynamic(mass).with_damping(0.0),
        Some(AngularBody::new(inertia).with_angular_damping(0.0)),
        Collider::sphere(0.01).as_sensor(),
    );
    sim.world
        .insert(body_a, DistanceConstraint::pin_to_entity(body_b, r_a, r_b));

    sim.step().unwrap();

    let con = sim
        .world
        .column::<DistanceConstraint>()
        .get(body_a)
        .unwrap()
        .clone();
    assert!(con.last_tension.is_finite());

    for (label, entity) in [("body_a", body_a), ("body_b", body_b)] {
        let tf = sim.world.column::<Transform>().get(entity).unwrap().clone();
        let rb = sim.world.column::<RigidBody>().get(entity).unwrap().clone();
        let ang = sim
            .world
            .column::<AngularBody>()
            .get(entity)
            .unwrap()
            .clone();
        assert!(
            tf.translation.is_finite() && tf.rotation.is_finite(),
            "{label} transform non-finite: {tf:?}"
        );
        assert!(
            rb.velocity.is_finite() && ang.angular_velocity.is_finite(),
            "{label} velocity non-finite: v={:?} w={:?}",
            rb.velocity,
            ang.angular_velocity
        );
    }

    let samples: Vec<_> = constraint_trace(&sim)
        .unwrap()
        .last_tick_samples()
        .copied()
        .collect();
    assert_eq!(samples.len(), 1);
    assert!(
        samples[0].used_fallback,
        "live Counterexample B must trigger bisector Rayleigh-quotient fallback"
    );
    assert!(samples[0].tension.is_finite());
}

#[test]
fn two_body_pin_counterexample_c_live() {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&CONSTRAINTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = default_zero_g_config(1);
    attach_constraint_trace(&mut sim);

    let r_a = Vec3::new(0.0, 0.0, 10_000.0);
    let r_b = Vec3::new(0.0, 10_000.0, 0.0);
    let mass = 1_000_000.0_f32;
    let inertia = Vec3::new(1.0e-9, 1.0e6, 1.0e6);

    let body_a = sim.world.spawn();
    sim.world.insert(
        body_a,
        Transform {
            translation: -r_a,
            rotation: spatial::quat_from_rotation_z(1.0e-4),
            scale: Vec3::ONE,
        },
    );
    sim.world.insert(
        body_a,
        RigidBody::dynamic(mass)
            .with_velocity(Vec3::new(1.0, -2.0, 3.0))
            .with_damping(0.0),
    );
    sim.world
        .insert(body_a, AngularBody::new(inertia).with_angular_damping(0.0));
    sim.world.insert(body_a, Collider::sphere(0.01).as_sensor());

    let body_b = spawn_body(
        &mut sim,
        -r_b,
        RigidBody::dynamic(mass).with_damping(0.0),
        Some(AngularBody::new(inertia).with_angular_damping(0.0)),
        Collider::sphere(0.01).as_sensor(),
    );
    sim.world
        .insert(body_a, DistanceConstraint::pin_to_entity(body_b, r_a, r_b));

    sim.step().unwrap();

    let con = sim
        .world
        .column::<DistanceConstraint>()
        .get(body_a)
        .unwrap()
        .clone();
    assert!(
        con.last_tension.is_finite() && con.last_tension > 0.0,
        "Counterexample C last_tension must be finite and > 0, got {}",
        con.last_tension
    );

    for (label, entity) in [("body_a", body_a), ("body_b", body_b)] {
        let tf = sim.world.column::<Transform>().get(entity).unwrap().clone();
        let rb = sim.world.column::<RigidBody>().get(entity).unwrap().clone();
        let ang = sim
            .world
            .column::<AngularBody>()
            .get(entity)
            .unwrap()
            .clone();
        assert!(
            tf.translation.is_finite() && tf.rotation.is_finite(),
            "{label} transform non-finite: {tf:?}"
        );
        assert!(
            rb.velocity.is_finite() && ang.angular_velocity.is_finite(),
            "{label} velocity non-finite: v={:?} w={:?}",
            rb.velocity,
            ang.angular_velocity
        );
    }

    let samples: Vec<_> = constraint_trace(&sim)
        .unwrap()
        .last_tick_samples()
        .copied()
        .collect();
    assert_eq!(samples.len(), 1);
    assert!(
        samples[0].used_fallback,
        "live Counterexample C must trigger universal Cholesky spectral fallback"
    );
    assert!(samples[0].tension.is_finite() && samples[0].tension > 0.0);
    assert!(samples[0].impulse_a.is_finite() && samples[0].impulse_a.length() > 0.0);
}
