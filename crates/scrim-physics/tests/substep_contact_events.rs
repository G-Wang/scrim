//! Comprehensive deterministic tests for opt-in, replay-safe [`SubstepContactEvent`]
//! (`SUBSTEP_CONTACTS_PLUGIN`, Issue #233).

#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_core::{
    App, Config, Ctx, Entity, Error, EventCursor, Overrides, Sim, Tail, Time, Transform, reflect,
};
use scrim_math::spatial;
use scrim_physics::{
    ANGULAR_PLUGIN, AngularBody, Collider, ContactEvent, PLUGIN, PhysicsConfig, RigidBody,
    SUBSTEP_CONTACTS_PLUGIN, SubstepContactEvent, attach_contact_impulse_trace,
    contact_impulse_trace,
};

reflect! {
    /// Deterministic gameplay state driven purely from `SubstepContactEvent` to prove
    /// replay-safe breakage & sensor hit scaling without touching host-only traces.
    pub struct GameplayHitRecorder {
        pub broken_on_solid: bool = false,
        pub break_closing_speed: f32 = 0.0,
        pub sensor_hit_count: u32 = 0,
        pub sensor_first_substep: u32 = 999,
        pub sensor_first_closing_speed: f32 = 0.0,
        pub sensor_max_closing_speed: f32 = 0.0,
        pub total_events: u32 = 0,
    }
}

reflect! {
    /// Entity handles for the two-bounce startup fixture.
    pub struct TwoBounceHandles {
        pub ball: Entity = Entity { index: 0, generation: 0 },
        pub right_wall: Entity = Entity { index: 0, generation: 0 },
        pub left_wall: Entity = Entity { index: 0, generation: 0 },
        pub sensor: Entity = Entity { index: 0, generation: 0 },
    }
}

fn record_gameplay_hits(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let events = ctx.events::<SubstepContactEvent>()?;
    let mut rec = ctx.res_mut::<GameplayHitRecorder>()?;
    for ev in events {
        rec.total_events += 1;
        let speed = ev.closing_speed();
        if ev.sensor {
            if rec.sensor_hit_count == 0 {
                rec.sensor_first_substep = ev.substep;
                rec.sensor_first_closing_speed = speed;
            }
            if speed > rec.sensor_max_closing_speed {
                rec.sensor_max_closing_speed = speed;
            }
            rec.sensor_hit_count += 1;
        } else if !rec.broken_on_solid && speed >= 10.0 {
            rec.broken_on_solid = true;
            rec.break_closing_speed = speed;
        }
    }
    Ok(())
}

fn substep_cursor(sim: &Sim) -> EventCursor<SubstepContactEvent> {
    sim.event_cursor::<SubstepContactEvent>(Tail::Seconds(1.0))
        .unwrap()
}

fn drain_substep_events(
    sim: &Sim,
    cursor: &mut EventCursor<SubstepContactEvent>,
) -> Vec<SubstepContactEvent> {
    sim.events_since(cursor)
        .unwrap()
        .into_iter()
        .map(|s| s.event)
        .collect()
}

fn spawn_two_bounce_scene(sim: &mut Sim, angular: bool) -> (Entity, Entity, Entity, Entity) {
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: None,
        substeps: 4,
        baumgarte: 1.0,
        ..PhysicsConfig::default()
    };
    let ball = sim.world.spawn();
    sim.world.insert(ball, Transform::default());
    sim.world.insert(ball, Collider::sphere(0.08));
    if angular {
        sim.world.insert(ball, AngularBody::solid_sphere(1.0, 0.08));
    }
    sim.world.insert(
        ball,
        RigidBody::dynamic(1.0)
            .with_velocity(Vec3::X * 12.0)
            .with_damping(0.0)
            .with_restitution(1.0),
    );
    let right_wall = sim.world.spawn();
    sim.world
        .insert(right_wall, Transform::from_translation(Vec3::X * 0.115));
    sim.world
        .insert(right_wall, Collider::cuboid(0.01, 1.0, 1.0));
    sim.world
        .insert(right_wall, RigidBody::static_body().with_restitution(1.0));

    let left_wall = sim.world.spawn();
    sim.world
        .insert(left_wall, Transform::from_translation(Vec3::X * -0.115));
    sim.world
        .insert(left_wall, Collider::cuboid(0.01, 1.0, 1.0));
    sim.world
        .insert(left_wall, RigidBody::static_body().with_restitution(1.0));

    let sensor = sim.world.spawn();
    sim.world
        .insert(sensor, Transform::from_translation(Vec3::X * -0.087));
    sim.world
        .insert(sensor, Collider::cuboid(0.005, 1.0, 1.0).as_sensor());

    (ball, right_wall, left_wall, sensor)
}

fn startup_two_bounce<const ANGULAR: bool>(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    *ctx.res_mut::<PhysicsConfig>()? = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: None,
        substeps: 4,
        baumgarte: 1.0,
        ..PhysicsConfig::default()
    };
    let ball = ctx.spawn()?;
    ctx.insert(ball, Transform::default())?;
    ctx.insert(ball, Collider::sphere(0.08))?;
    if ANGULAR {
        ctx.insert(ball, AngularBody::solid_sphere(1.0, 0.08))?;
    }
    ctx.insert(
        ball,
        RigidBody::dynamic(1.0)
            .with_velocity(Vec3::X * 12.0)
            .with_damping(0.0)
            .with_restitution(1.0),
    )?;

    let right_wall = ctx.spawn()?;
    ctx.insert(right_wall, Transform::from_translation(Vec3::X * 0.115))?;
    ctx.insert(right_wall, Collider::cuboid(0.01, 1.0, 1.0))?;
    ctx.insert(right_wall, RigidBody::static_body().with_restitution(1.0))?;

    let left_wall = ctx.spawn()?;
    ctx.insert(left_wall, Transform::from_translation(Vec3::X * -0.115))?;
    ctx.insert(left_wall, Collider::cuboid(0.01, 1.0, 1.0))?;
    ctx.insert(left_wall, RigidBody::static_body().with_restitution(1.0))?;

    let sensor = ctx.spawn()?;
    ctx.insert(sensor, Transform::from_translation(Vec3::X * -0.087))?;
    ctx.insert(sensor, Collider::cuboid(0.005, 1.0, 1.0).as_sensor())?;

    *ctx.res_mut::<TwoBounceHandles>()? = TwoBounceHandles {
        ball,
        right_wall,
        left_wall,
        sensor,
    };
    Ok(())
}

#[test]
fn issue_233_two_bounce_sensor_repro_and_replay_parity() {
    for (angular, register_substep_first) in [(false, false), (true, false), (true, true)] {
        let build_app = || {
            let mut app = App::new();
            app.tick_hz = 60;
            if register_substep_first {
                app.plugin(&SUBSTEP_CONTACTS_PLUGIN);
                app.plugin(if angular { &ANGULAR_PLUGIN } else { &PLUGIN });
            } else {
                app.plugin(if angular { &ANGULAR_PLUGIN } else { &PLUGIN });
                app.plugin(&SUBSTEP_CONTACTS_PLUGIN);
            }
            app.resource(GameplayHitRecorder::default());
            app.resource(TwoBounceHandles::default());
            let startup_sys = if angular {
                app.system("game::setup", startup_two_bounce::<true>)
                    .writes::<AngularBody>()
            } else {
                app.system("game::setup", startup_two_bounce::<false>)
            };
            startup_sys
                .writes::<PhysicsConfig>()
                .writes::<Transform>()
                .writes::<Collider>()
                .writes::<RigidBody>()
                .writes::<TwoBounceHandles>()
                .spawns();
            app.system("game::hits", record_gameplay_hits)
                .reads::<SubstepContactEvent>()
                .writes::<GameplayHitRecorder>();
            app.schedule(
                r#"
                startup = ["game::setup"]

                [[tick]]
                name = "game::hits"
                after = ["physics::step"]
                "#,
            )
            .unwrap();
            app
        };

        let app = build_app();
        let mut sim = app.build(&Config::default()).unwrap();
        let TwoBounceHandles {
            ball,
            right_wall,
            left_wall,
            sensor,
        } = sim.world.resource::<TwoBounceHandles>().clone();
        let save = sim.snapshot();

        let mut cursor = substep_cursor(&sim);
        sim.step().unwrap();
        let end_vx = sim
            .world
            .column::<RigidBody>()
            .get(ball)
            .unwrap()
            .velocity
            .x;
        // Both endpoints are +12 m/s, masking the -12 m/s leftward sensor strike.
        assert!(
            (end_vx - 12.0).abs() < 1e-4,
            "expected +12 endpoint vx, got {end_vx}"
        );

        let evs = drain_substep_events(&sim, &mut cursor);
        assert_eq!(
            evs.len(),
            4,
            "expected 4 substep contacts in two-bounce repro (angular={angular}), got {evs:#?}"
        );

        // Substep 0: ball hits right wall while moving +12 -> nx = -1, rv = +12, vn = -12, J = 24.
        assert_eq!(evs[0].substep, 0);
        assert_eq!((evs[0].a, evs[0].b), (ball, Some(right_wall)));
        assert!(!evs[0].sensor);
        assert!((evs[0].normal.x + 1.0).abs() < 1e-5);
        assert!((evs[0].relative_velocity.x - 12.0).abs() < 1e-4);
        assert!((evs[0].normal_velocity + 12.0).abs() < 1e-4);
        assert!((evs[0].closing_speed() - 12.0).abs() < 1e-4);
        assert!(evs[0].tangent_speed() < 1e-5);
        assert!((evs[0].normal_impulse - 24.0).abs() < 1e-3);

        // Substep 1: bounced ball reaches sensor while moving -12 -> nx = +1, rv = -12, vn = -12, J = 0.
        assert_eq!(evs[1].substep, 1);
        assert_eq!((evs[1].a, evs[1].b), (ball, Some(sensor)));
        assert!(evs[1].sensor);
        assert!((evs[1].normal.x - 1.0).abs() < 1e-5);
        assert!((evs[1].relative_velocity.x + 12.0).abs() < 1e-4);
        assert!((evs[1].normal_velocity + 12.0).abs() < 1e-4);
        assert!((evs[1].closing_speed() - 12.0).abs() < 1e-4);
        assert_eq!(evs[1].normal_impulse, 0.0);

        // Substep 2 (canonical order: left_wall < sensor): BOTH contacts see pre-impulse vx = -12!
        assert_eq!(evs[2].substep, 2);
        assert_eq!((evs[2].a, evs[2].b), (ball, Some(left_wall)));
        assert!(!evs[2].sensor);
        assert!((evs[2].normal.x - 1.0).abs() < 1e-5);
        assert!((evs[2].relative_velocity.x + 12.0).abs() < 1e-4);
        assert!((evs[2].normal_velocity + 12.0).abs() < 1e-4);
        assert!((evs[2].normal_impulse - 24.0).abs() < 1e-3);

        assert_eq!(evs[3].substep, 2);
        assert_eq!((evs[3].a, evs[3].b), (ball, Some(sensor)));
        assert!(evs[3].sensor);
        assert!((evs[3].normal.x - 1.0).abs() < 1e-5);
        assert!(
            (evs[3].relative_velocity.x + 12.0).abs() < 1e-4,
            "substep-2 sensor must capture pre-impulse velocity before left wall bounce flips vx to +12"
        );
        assert!((evs[3].normal_velocity + 12.0).abs() < 1e-4);
        assert_eq!(evs[3].normal_impulse, 0.0);

        // Gameplay recorder mutated reflected world state cleanly from SubstepContactEvent.
        let rec = sim.world.resource::<GameplayHitRecorder>().clone();
        assert!(rec.broken_on_solid);
        assert!((rec.break_closing_speed - 12.0).abs() < 1e-4);
        assert_eq!(rec.sensor_hit_count, 2);
        assert_eq!(rec.sensor_first_substep, 1);
        assert!((rec.sensor_first_closing_speed - 12.0).abs() < 1e-4);
        assert!((rec.sensor_max_closing_speed - 12.0).abs() < 1e-4);
        assert_eq!(rec.total_events, 4);

        let hash1 = sim.hash().unwrap();
        let record = sim.record();

        // Snapshot restore + re-step reproduces bit-exact Sim::hash and identical SubstepContactEvents.
        sim.restore(&save).unwrap();
        let mut cursor2 = substep_cursor(&sim);
        sim.step().unwrap();
        assert_eq!(sim.hash().unwrap(), hash1);
        let evs2 = drain_substep_events(&sim, &mut cursor2);
        assert_eq!(evs2, evs);

        // Full Sim::replay (without attaching any host diagnostic trace) matches bit-for-bit.
        let sim_replay = Sim::replay(&app, &record, Vec::new(), 1).unwrap();
        assert_eq!(sim_replay.hash().unwrap(), hash1);
        assert_eq!(
            sim_replay.world.resource::<GameplayHitRecorder>().clone(),
            rec
        );
    }
}

#[test]
fn moving_and_spinning_kinematic_sensor_applies_zero_impulse() {
    // 1. Linearly moving kinematic sensor (`+6 m/s`) vs dynamic ball (`-4 m/s`) -> closing speed 10 m/s.
    let run_linear_sensor = |with_sensor: bool| {
        let mut app = App::new();
        app.tick_hz = 60;
        app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };
        let ball = sim.world.spawn();
        sim.world
            .insert(ball, Transform::from_translation(Vec3::new(0.16, 0.0, 0.0)));
        sim.world.insert(ball, Collider::sphere(0.08));
        sim.world.insert(ball, AngularBody::solid_sphere(1.0, 0.08));
        sim.world.insert(
            ball,
            RigidBody::dynamic(1.0)
                .with_velocity(Vec3::new(-4.0, 0.0, 0.0))
                .with_damping(0.0),
        );
        let sensor = if with_sensor {
            let s = sim.world.spawn();
            sim.world
                .insert(s, Transform::from_translation(Vec3::new(-0.04, 0.0, 0.0)));
            sim.world
                .insert(s, Collider::cuboid(0.05, 0.5, 0.5).as_sensor());
            sim.world.insert(
                s,
                RigidBody::kinematic().with_velocity(Vec3::new(6.0, 0.0, 0.0)),
            );
            Some(s)
        } else {
            None
        };
        let mut cur = substep_cursor(&sim);
        sim.step().unwrap();
        let evs = drain_substep_events(&sim, &mut cur);
        let rb = sim.world.column::<RigidBody>().get(ball).unwrap().clone();
        let tf = sim.world.column::<Transform>().get(ball).unwrap().clone();
        (ball, sensor, evs, rb, tf)
    };

    let (_, _, _, ctrl_rb, ctrl_tf) = run_linear_sensor(false);
    let (ball, sensor, evs, sens_rb, sens_tf) = run_linear_sensor(true);
    let sensor = sensor.unwrap();
    assert!(
        !evs.is_empty(),
        "moving kinematic sensor must emit SubstepContactEvents"
    );
    for ev in &evs {
        assert!(ev.sensor);
        assert_eq!(ev.normal_impulse, 0.0, "sensor must apply zero impulse");
        assert_eq!((ev.a, ev.b), (ball, Some(sensor)));
        assert!(
            (ev.closing_speed() - 10.0).abs() < 1e-3,
            "expected 10.0 m/s closing speed between -4 ball and +6 sensor, got {} (rv={:?}, n={:?})",
            ev.closing_speed(),
            ev.relative_velocity,
            ev.normal
        );
    }
    // Dynamic ball trajectory and velocity must be bit-identical with or without the sensor.
    assert_eq!(sens_rb.velocity, ctrl_rb.velocity);
    assert_eq!(sens_tf.translation, ctrl_tf.translation);

    // 2. Rotating kinematic sensor (`vel = 0`, `omega = +10 rad/s` around +Z) sweeping a stationary
    //    dynamic sphere at `(-0.07, 0.5, 0.0)` -> sensor point velocity = omega x r = (-5, 0, 0).
    let mut app = App::new();
    app.tick_hz = 120;
    app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: None,
        substeps: 4,
        ..PhysicsConfig::default()
    };
    let ball = sim.world.spawn();
    sim.world.insert(
        ball,
        Transform::from_translation(Vec3::new(-0.07, 0.5, 0.0)),
    );
    sim.world.insert(ball, Collider::sphere(0.05));
    sim.world.insert(ball, AngularBody::solid_sphere(1.0, 0.05));
    sim.world
        .insert(ball, RigidBody::dynamic(1.0).with_damping(0.0));

    let arm_sensor = sim.world.spawn();
    sim.world.insert(arm_sensor, Transform::default());
    sim.world
        .insert(arm_sensor, Collider::cuboid(0.04, 0.6, 0.04).as_sensor());
    sim.world.insert(arm_sensor, RigidBody::kinematic());
    sim.world.insert(
        arm_sensor,
        AngularBody::solid_box(1.0, Vec3::new(0.04, 0.6, 0.04))
            .with_angular_velocity(Vec3::new(0.0, 0.0, 10.0)),
    );

    let mut cur = substep_cursor(&sim);
    sim.step().unwrap();
    let spin_evs = drain_substep_events(&sim, &mut cur);
    assert!(
        !spin_evs.is_empty(),
        "spinning kinematic sensor must hit stationary sphere"
    );
    let first = &spin_evs[0];
    assert!(first.sensor);
    assert_eq!(first.normal_impulse, 0.0);
    // Contact point near (-0.04, 0.5, 0) -> |omega x r| ≈ 5.0 m/s along -X.
    assert!(
        (first.closing_speed() - 5.0).abs() < 0.35,
        "expected ~5.0 m/s closing speed from spinning sensor, got {} (rv={:?}, n={:?})",
        first.closing_speed(),
        first.relative_velocity,
        first.normal
    );
    // Stationary dynamic sphere stays completely unperturbed.
    let rbs = sim.world.column::<RigidBody>();
    let ball_rb = rbs.get(ball).unwrap();
    assert_eq!(ball_rb.velocity, Vec3::ZERO);
}

#[test]
fn off_center_angular_strike_and_tangential_scrape_speed() {
    // 1. Spinning dynamic bar (`v_cm == 0`, `omega = (0, 0, -20 rad/s)`) striking a sensor at
    //    lever arm `y ≈ +0.3 m` -> tip velocity `omega x r = (+6.0, 0, 0) m/s`!
    let run_bar = |angular: bool| {
        let mut app = App::new();
        app.tick_hz = 120;
        app.plugin(if angular { &ANGULAR_PLUGIN } else { &PLUGIN })
            .plugin(&SUBSTEP_CONTACTS_PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 4,
            ..PhysicsConfig::default()
        };
        let bar = sim.world.spawn();
        sim.world.insert(bar, Transform::default());
        sim.world.insert(bar, Collider::cuboid(0.02, 0.3, 0.02));
        sim.world
            .insert(bar, RigidBody::dynamic(1.0).with_damping(0.0));
        if angular {
            sim.world.insert(
                bar,
                AngularBody::solid_box(1.0, Vec3::new(0.02, 0.3, 0.02))
                    .with_angular_velocity(Vec3::new(0.0, 0.0, -20.0))
                    .with_angular_damping(0.0),
            );
        }
        let target = sim.world.spawn();
        sim.world.insert(
            target,
            Transform::from_translation(Vec3::new(0.035, 0.29, 0.0)),
        );
        sim.world
            .insert(target, Collider::cuboid(0.01, 0.02, 0.1).as_sensor());
        let mut cur = substep_cursor(&sim);
        sim.step().unwrap();
        drain_substep_events(&sim, &mut cur)
    };

    let ang_evs = run_bar(true);
    assert!(
        !ang_evs.is_empty(),
        "spinning bar tip must strike off-center sensor"
    );
    assert!(
        (ang_evs[0].closing_speed() - 6.0).abs() < 0.4,
        "expected ~6.0 m/s angular tip closing speed (v_cm=0), got {} (rv={:?}, n={:?})",
        ang_evs[0].closing_speed(),
        ang_evs[0].relative_velocity,
        ang_evs[0].normal
    );
    // Linear-only PLUGIN does not rotate the bar, so tip never sweeps into the offset sensor.
    assert!(run_bar(false).is_empty());

    // 2. Oblique floor strike: verify exact normal closing speed + tangential scrape vector/speed.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: Some(0.0),
        substeps: 1,
        ..PhysicsConfig::default()
    };
    let puck = sim.world.spawn();
    sim.world
        .insert(puck, Transform::from_translation(Vec3::new(0.0, 0.09, 0.0)));
    sim.world.insert(puck, Collider::sphere(0.1));
    sim.world.insert(
        puck,
        RigidBody::dynamic(1.0)
            .with_velocity(Vec3::new(5.0, -3.0, 4.0))
            .with_damping(0.0)
            .with_friction(0.5),
    );
    let mut cur = substep_cursor(&sim);
    sim.step().unwrap();
    let evs = drain_substep_events(&sim, &mut cur);
    assert_eq!(evs.len(), 1);
    let ev = &evs[0];
    assert_eq!((ev.a, ev.b), (puck, None));
    assert!(!ev.sensor);
    assert_eq!(ev.normal, Vec3::Y);
    assert!((ev.normal_velocity + 3.0).abs() < 1e-5);
    assert!((ev.closing_speed() - 3.0).abs() < 1e-5);
    assert!((ev.tangent_velocity() - Vec3::new(5.0, 0.0, 4.0)).length() < 1e-5);
    let expected_vt = (41.0_f64).sqrt() as f32;
    assert!((ev.tangent_speed() - expected_vt).abs() < 1e-5);
    assert!(ev.involves(puck));
    assert_eq!(ev.other(puck), Some(None));
    assert_eq!(ev.relative_velocity_of(puck), Some(ev.relative_velocity));
}

#[test]
fn swapped_spawn_order_preserves_canonical_order_and_invariants() {
    // Test both distinct-min_x and equal-min_x tie-break pairs across kinematic sensor (J = 0)
    // and solid dynamic-vs-dynamic (J > 0) contacts!
    for (equal_min_x, solid_dynamic_pair) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let run = |spawn_ball_first: bool| {
            let mut app = App::new();
            app.tick_hz = 60;
            app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
            let mut sim = app.build(&Config::default()).unwrap();
            *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
                gravity: Vec3::ZERO,
                floor_y: None,
                substeps: 2,
                ..PhysicsConfig::default()
            };
            let spawn_ball = |sim: &mut Sim| {
                let b = sim.world.spawn();
                sim.world.insert(
                    b,
                    Transform::from_translation(if equal_min_x {
                        Vec3::new(0.0, 0.08, 0.0)
                    } else {
                        Vec3::new(-0.08, 0.0, 0.0)
                    }),
                );
                sim.world.insert(b, Collider::sphere(0.1));
                sim.world.insert(b, AngularBody::solid_sphere(1.0, 0.1));
                sim.world.insert(
                    b,
                    RigidBody::dynamic(1.0)
                        .with_velocity(if equal_min_x {
                            Vec3::new(3.0, -7.0, 2.0)
                        } else {
                            Vec3::new(7.0, 3.0, 2.0)
                        })
                        .with_damping(0.0)
                        .with_restitution(0.6),
                );
                b
            };
            let spawn_other = |sim: &mut Sim| {
                let s = sim.world.spawn();
                sim.world.insert(
                    s,
                    Transform::from_translation(if equal_min_x {
                        Vec3::new(0.0, -0.08, 0.0)
                    } else {
                        Vec3::new(0.08, 0.0, 0.0)
                    }),
                );
                let vel = if equal_min_x {
                    Vec3::new(-1.0, 2.0, 0.0)
                } else {
                    Vec3::new(-2.0, -1.0, 0.0)
                };
                if solid_dynamic_pair {
                    sim.world.insert(s, Collider::sphere(0.1));
                    sim.world.insert(s, AngularBody::solid_sphere(1.5, 0.1));
                    sim.world.insert(
                        s,
                        RigidBody::dynamic(1.5)
                            .with_velocity(vel)
                            .with_damping(0.0)
                            .with_restitution(0.6),
                    );
                } else {
                    sim.world.insert(s, Collider::sphere(0.1).as_sensor());
                    sim.world
                        .insert(s, RigidBody::kinematic().with_velocity(vel));
                }
                s
            };
            let (ball, other) = if spawn_ball_first {
                let b = spawn_ball(&mut sim);
                let s = spawn_other(&mut sim);
                (b, s)
            } else {
                let s = spawn_other(&mut sim);
                let b = spawn_ball(&mut sim);
                (b, s)
            };
            let mut cur = substep_cursor(&sim);
            sim.step().unwrap();
            let evs = drain_substep_events(&sim, &mut cur);
            (ball, other, evs)
        };

        let (b1, s1, evs1) = run(true);
        let (b2, s2, evs2) = run(false);
        assert!(!evs1.is_empty());
        assert_eq!(evs1.len(), evs2.len());
        if solid_dynamic_pair {
            assert!(
                evs1[0].normal_impulse > 1.0,
                "solid dynamic pair must resolve nonzero impulse, got {}",
                evs1[0].normal_impulse
            );
        } else {
            assert_eq!(evs1[0].normal_impulse, 0.0);
        }
        let unrelated = Entity {
            index: 999,
            generation: 0,
        };
        for (e1, e2) in evs1.iter().zip(&evs2) {
            assert_eq!((e1.a, e1.b), (b1, Some(s1)));
            assert_eq!((e2.a, e2.b), (s2, Some(b2)));
            assert!(e1.a < e1.b.unwrap());
            assert!(e2.a < e2.b.unwrap());
            // Normal and relative_velocity negate cleanly on swap, while signed normal_velocity,
            // closing_speed, tangent_speed, normal_impulse, and relative_velocity_of(ball) match.
            // On substep 0 (and all substeps when sensors apply zero impulse) the match is
            // bit-exact; on substep >= 1 of a solid dynamic pair, broadphase canonicalization
            // swaps narrowphase operand order (1 ULP in contact point feeding through PGS spin).
            if e1.substep == 0 || !solid_dynamic_pair {
                assert_eq!(e1.normal, -e2.normal);
                assert_eq!(e1.relative_velocity, -e2.relative_velocity);
                assert_eq!(e1.normal_velocity.to_bits(), e2.normal_velocity.to_bits());
                assert_eq!(e1.closing_speed().to_bits(), e2.closing_speed().to_bits());
                assert_eq!(e1.tangent_speed().to_bits(), e2.tangent_speed().to_bits());
                assert_eq!(e1.normal_impulse.to_bits(), e2.normal_impulse.to_bits());
                assert_eq!(e1.relative_velocity_of(b1), e2.relative_velocity_of(b2));
            } else {
                assert!((e1.normal + e2.normal).length() < 1e-5);
                assert!((e1.relative_velocity + e2.relative_velocity).length() < 1e-5);
                assert!((e1.normal_velocity - e2.normal_velocity).abs() < 1e-5);
                assert!((e1.closing_speed() - e2.closing_speed()).abs() < 1e-5);
                assert!((e1.tangent_speed() - e2.tangent_speed()).abs() < 1e-5);
                assert!((e1.normal_impulse - e2.normal_impulse).abs() < 1e-5);
                assert!(
                    (e1.relative_velocity_of(b1).unwrap() - e2.relative_velocity_of(b2).unwrap())
                        .length()
                        < 1e-5
                );
            }
            assert_eq!(e1.other(b1), Some(Some(s1)));
            assert_eq!(e2.other(b2), Some(Some(s2)));
            assert!(!e1.involves(unrelated));
            assert_eq!(e1.other(unrelated), None);
            assert_eq!(e1.relative_velocity_of(unrelated), None);
        }
    }
}

#[test]
fn resting_support_and_separating_contacts_have_zero_spurious_impact() {
    // 1. Zero-gravity resting contact -> exact +0.0 normal_velocity & closing_speed.
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&ANGULAR_PLUGIN).plugin(&SUBSTEP_CONTACTS_PLUGIN);
    let mut sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: Some(0.0),
        substeps: 4,
        ..PhysicsConfig::default()
    };
    let rest = sim.world.spawn();
    sim.world.insert(
        rest,
        Transform::from_translation(Vec3::new(0.0, 0.099, 0.0)),
    );
    sim.world.insert(rest, Collider::cuboid(0.1, 0.1, 0.1));
    sim.world
        .insert(rest, RigidBody::dynamic(1.0).with_damping(0.0));

    // Separating body already moving away (+0.1 Y) from floor while slightly overlapped.
    let sep = sim.world.spawn();
    sim.world
        .insert(sep, Transform::from_translation(Vec3::new(2.0, 0.095, 0.0)));
    sim.world.insert(sep, Collider::sphere(0.1));
    sim.world.insert(
        sep,
        RigidBody::dynamic(1.0)
            .with_velocity(Vec3::new(0.0, 0.1, 0.0))
            .with_damping(0.0),
    );

    let mut cur = substep_cursor(&sim);
    sim.step().unwrap();
    let evs = drain_substep_events(&sim, &mut cur);
    let rest_evs: Vec<_> = evs.iter().filter(|e| e.a == rest).collect();
    let sep_evs: Vec<_> = evs.iter().filter(|e| e.a == sep).collect();
    assert_eq!(rest_evs.len(), 4);
    for e in rest_evs {
        assert_eq!(e.relative_velocity, Vec3::ZERO);
        assert_eq!(e.normal_velocity.to_bits(), 0.0_f32.to_bits());
        assert_eq!(e.closing_speed().to_bits(), 0.0_f32.to_bits());
    }
    assert!(!sep_evs.is_empty());
    for e in sep_evs {
        assert!(
            e.normal_velocity > 0.0,
            "separating body must have positive normal_velocity"
        );
        assert_eq!(e.closing_speed().to_bits(), 0.0_f32.to_bits());
    }

    // 2. Gravity-loaded resting sphere: single contact directly under COM -> closing_speed matches
    //    exact gravity * sub_dt (~0.0409 m/s) with zero Baumgarte velocity contamination.
    let mut g_sim = app.build(&Config::default()).unwrap();
    *g_sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::new(0.0, -9.81, 0.0),
        floor_y: Some(0.0),
        substeps: 4,
        ..PhysicsConfig::default()
    };
    let sphere_e = g_sim.world.spawn();
    g_sim.world.insert(
        sphere_e,
        Transform::from_translation(Vec3::new(0.0, 0.1, 0.0)),
    );
    g_sim.world.insert(sphere_e, Collider::sphere(0.1));
    g_sim
        .world
        .insert(sphere_e, AngularBody::solid_sphere(2.0, 0.1));
    g_sim
        .world
        .insert(sphere_e, RigidBody::dynamic(2.0).with_restitution(0.0));

    let box_e = g_sim.world.spawn();
    g_sim.world.insert(
        box_e,
        Transform {
            translation: Vec3::new(2.0, 0.1, 0.0),
            rotation: spatial::quat_from_rotation_y(0.3),
            scale: Vec3::ONE,
        },
    );
    g_sim.world.insert(box_e, Collider::cuboid(0.1, 0.1, 0.1));
    g_sim
        .world
        .insert(box_e, AngularBody::solid_box(2.0, Vec3::splat(0.1)));
    g_sim
        .world
        .insert(box_e, RigidBody::dynamic(2.0).with_restitution(0.0));

    let mut g_cur = substep_cursor(&g_sim);
    for _ in 0..10 {
        g_sim.step().unwrap();
    }
    let settled = drain_substep_events(&g_sim, &mut g_cur);
    let sphere_evs: Vec<_> = settled.iter().filter(|e| e.a == sphere_e).collect();
    let box_evs: Vec<_> = settled.iter().filter(|e| e.a == box_e).collect();
    assert!(!sphere_evs.is_empty());
    assert!(!box_evs.is_empty());
    let g_sub_dt = 9.81_f32 / (60.0 * 4.0);
    for e in sphere_evs {
        assert!(
            e.closing_speed() <= g_sub_dt + 1e-4,
            "resting sphere closing speed must stay <= g*sub_dt ({g_sub_dt}), got {}",
            e.closing_speed()
        );
    }
    for e in box_evs {
        assert!(
            e.closing_speed() < 0.2,
            "resting yawed box closing speed must remain small, got {}",
            e.closing_speed()
        );
    }
}

#[test]
fn opt_in_zero_impact_paused_dag_conflict_and_schema_isolation() {
    // 1. Paused tick (Time::scale == 0.0) emits zero SubstepContactEvents.
    let mut app_p = App::new();
    app_p.tick_hz = 60;
    app_p
        .plugin(&ANGULAR_PLUGIN)
        .plugin(&SUBSTEP_CONTACTS_PLUGIN);
    let mut sim_p = app_p.build(&Config::default()).unwrap();
    let _ = spawn_two_bounce_scene(&mut sim_p, true);
    sim_p.world.resource_mut::<Time>().scale = 0.0;
    let mut cur_p = substep_cursor(&sim_p);
    sim_p.step().unwrap();
    assert!(drain_substep_events(&sim_p, &mut cur_p).is_empty());

    // 2. Opting out preserves exact describe() schema, ContactEvent output, and Sim::hash/snapshot.
    let mut app_default = App::new();
    app_default.tick_hz = 60;
    app_default.plugin(&ANGULAR_PLUGIN);
    let desc_default = app_default.describe(&Overrides::default()).unwrap();
    assert!(
        !desc_default["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["name"] == "substep_contact_event"),
        "default ANGULAR_PLUGIN must NOT register substep_contact_event"
    );
    let default_step_writes = desc_default["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "physics::step")
        .unwrap()["writes"]
        .as_array()
        .unwrap();
    assert!(
        !default_step_writes
            .iter()
            .any(|w| w == "substep_contact_event"),
        "default physics::step writes must NOT include substep_contact_event"
    );
    assert!(
        SubstepContactEvent {
            normal_velocity: f32::NAN,
            ..SubstepContactEvent::default()
        }
        .closing_speed()
        .is_nan()
    );

    let desc_opt = app_p.describe(&Overrides::default()).unwrap();
    assert!(
        desc_opt["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["name"] == "substep_contact_event")
    );
    let step_writes = desc_opt["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "physics::step")
        .unwrap()["writes"]
        .as_array()
        .unwrap();
    assert!(step_writes.iter().any(|w| w == "substep_contact_event"));

    // 3. Tooling-only ContactImpulseTrace attached alongside SUBSTEP_CONTACTS_PLUGIN stays
    //    strictly hash-invisible (`hash(traced) == hash(untraced)`).
    let mut sim_untraced = app_p.build(&Config::default()).unwrap();
    let mut sim_traced = app_p.build(&Config::default()).unwrap();
    let _ = spawn_two_bounce_scene(&mut sim_untraced, true);
    let _ = spawn_two_bounce_scene(&mut sim_traced, true);
    attach_contact_impulse_trace(&mut sim_traced);
    sim_untraced.step().unwrap();
    sim_traced.step().unwrap();
    assert_eq!(sim_untraced.hash().unwrap(), sim_traced.hash().unwrap());
    assert_eq!(sim_untraced.snapshot(), sim_traced.snapshot());
    assert_eq!(
        contact_impulse_trace(&sim_traced)
            .unwrap()
            .last_tick_samples()
            .count(),
        4
    );
    // `events_sent` inspects SubstepContactEvent cleanly as JSON.
    let sent = sim_untraced
        .events_sent(&["substep_contact_event".to_string()])
        .unwrap();
    assert_eq!(sent.len(), 4);
    // ContactEvent deduplication remains unchanged (3 distinct pairs: right wall, left wall, sensor).
    let merged = sim_untraced
        .events_sent(&["contact_event".to_string()])
        .unwrap();
    assert_eq!(merged.len(), 3);

    // 4. Direct `app.event::<SubstepContactEvent>()` produces the exact same behavior as
    //    `SUBSTEP_CONTACTS_PLUGIN`.
    let mut app_direct = App::new();
    app_direct.tick_hz = 60;
    app_direct
        .plugin(&ANGULAR_PLUGIN)
        .event::<SubstepContactEvent>();
    let mut sim_direct = app_direct.build(&Config::default()).unwrap();
    let _ = spawn_two_bounce_scene(&mut sim_direct, true);
    sim_direct.step().unwrap();
    assert_eq!(sim_direct.hash().unwrap(), sim_untraced.hash().unwrap());

    // 5. Negative: unordered reader of `SubstepContactEvent` fails loudly with E-SCHEDULE.
    fn bad_reader(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.events::<SubstepContactEvent>()?;
        Ok(())
    }
    let mut app_unordered = App::new();
    app_unordered
        .plugin(&ANGULAR_PLUGIN)
        .plugin(&SUBSTEP_CONTACTS_PLUGIN);
    app_unordered
        .system("game::bad", bad_reader)
        .reads::<SubstepContactEvent>();
    app_unordered
        .schedule("[[tick]]\nname = \"game::bad\"")
        .unwrap();
    assert_eq!(
        app_unordered.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    // 6. Negative: registering `SubstepContactEvent` as a Component instead of an Event fails loudly.
    let mut app_wrong_kind = App::new();
    app_wrong_kind
        .plugin(&PLUGIN)
        .component::<SubstepContactEvent>();
    assert_eq!(
        app_wrong_kind.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    // Confirm ContactEvent still imports and works cleanly alongside SubstepContactEvent.
    let mut ce_cur = sim_untraced
        .event_cursor::<ContactEvent>(Tail::Seconds(1.0))
        .unwrap();
    assert_eq!(sim_untraced.events_since(&mut ce_cur).unwrap().len(), 3);
}
