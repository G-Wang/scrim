#![forbid(unsafe_code)]

//! Check the two-mass recurrence through an actual simulation tick. Creating
//! the static support first orders its contact before the moving pair. The
//! analytic floor is appended after body pairs and changes the recurrence.

use scrim_core::glam::Vec3;
use scrim_core::{App, Config, Entity, Sim, Transform};
use scrim_physics::{ANGULAR_PLUGIN, AngularBody, Collider, PhysicsConfig, RigidBody};

fn make_sim(k: u32, analytic: bool, plugins: &[&'static scrim_core::Plugin]) -> Sim {
    let mut app = App::new();
    app.tick_hz = 64;
    for plugin in plugins {
        app.plugin(plugin);
    }
    let sim = app.build(&Config::default()).unwrap();
    *sim.world.try_resource_mut::<PhysicsConfig>().unwrap() = PhysicsConfig {
        gravity: Vec3::ZERO,
        floor_y: analytic.then_some(0.0),
        substeps: 1,
        solver_iterations: k,
        baumgarte: 0.0,
        ..PhysicsConfig::default()
    };
    sim
}

fn scene(k: u32, analytic: bool, columns: u32) -> (Sim, Vec<[Entity; 2]>) {
    let mut sim = make_sim(k, analytic, &[&ANGULAR_PLUGIN]);
    let mut pairs = Vec::new();
    for i in 0..columns {
        let x = i as f32 * 2.0;
        let mut ball = |y, fixed| {
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(Vec3::new(x, y, 0.0)));
            let rb = if fixed {
                RigidBody::static_body()
            } else {
                sim.world.insert(
                    e,
                    AngularBody::solid_sphere(1.0, 0.5).with_angular_damping(0.0),
                );
                RigidBody::dynamic(1.0).with_velocity(-Vec3::Y)
            };
            sim.world.insert(
                e,
                rb.with_damping(0.0)
                    .with_friction(0.38)
                    .with_restitution(0.0),
            );
            sim.world.insert(e, Collider::sphere(0.5));
            e
        };
        if !analytic {
            ball(-0.5, true);
        }
        pairs.push([ball(0.484375, false), ball(1.46875, false)]);
    }
    (sim, pairs)
}

fn check(sim: &Sim, pairs: &[[Entity; 2]], k: u32, analytic: bool) {
    assert!(!pairs.is_empty());
    let rb = sim.world.try_column::<RigidBody>().unwrap();
    let mut v = 1.0;
    for _ in 0..k {
        v *= 0.5;
    }
    let expected = if analytic { [0.0, -2.0 * v] } else { [-v, -v] };
    for pair in pairs {
        for i in 0..2 {
            assert_eq!(
                rb.get(pair[i]).unwrap().velocity,
                Vec3::new(0.0, expected[i], 0.0),
                "analytic={analytic}, sweeps={k}, body={i}"
            );
        }
    }
}

#[test]
fn two_contact_orders_follow_their_distinct_exact_solutions() {
    for analytic in [false, true] {
        for k in 1..=32 {
            let (mut sim, pairs) = scene(k, analytic, 1);
            sim.step().unwrap();
            check(&sim, &pairs, k, analytic);
        }
    }
}

#[test]
#[ignore = "manual whole-tick release control, compare both solver revisions"]
fn contact_tick_cost() {
    use scrim_core::time::StopWatch;

    for analytic in [false, true] {
        for k in [2, 6, 8, 10] {
            let (mut sim, pairs) = scene(k, analytic, 128);
            let initial = sim.try_snapshot().unwrap();
            let mut ms = 0.0;
            for i in 0..36 {
                sim.restore(&initial).unwrap();
                let timer = StopWatch::start();
                sim.step().unwrap();
                if i >= 4 {
                    ms += timer.elapsed_ms();
                }
                check(&sim, &pairs, k, analytic);
            }
            let hash = sim.hash().unwrap();
            println!("tick,{analytic},{k},{:.6},{hash:?}", ms / 32.0);
        }
    }
}

// A small impulse in N·s can still change the velocity of a light prop
// substantially. The largest impulse in sweep one is 1/1024 N·s here.
#[test]
fn light_frictionless_contacts_still_transfer_velocity() {
    let mass = 1.0 / 256.0;
    for (analytic, expected) in [(false, [-1.0 / 256.0; 2]), (true, [0.0, -1.0 / 128.0])] {
        let (mut sim, pairs) = scene(6, analytic, 1);
        for e in pairs[0] {
            sim.world.insert(
                e,
                AngularBody::solid_sphere(mass, 0.5).with_angular_damping(0.0),
            );
            sim.world.insert(
                e,
                RigidBody::dynamic(mass)
                    .with_velocity(-Vec3::Y * 0.25)
                    .with_damping(0.0)
                    .with_friction(0.0)
                    .with_restitution(0.0),
            );
        }
        sim.step().unwrap();
        let rb = sim.world.try_column::<RigidBody>().unwrap();
        let speed = pairs[0].map(|e| rb.get(e).unwrap().velocity.y);
        assert_eq!(speed, expected, "analytic={analytic}");
    }
}

// The first floor visit is quiet. The moving pin then loads the floor,
// so merging the contact passes or exiting early loses support impulse.
#[test]
fn moving_pin_wakes_a_quiet_contact() {
    use scrim_physics::{
        CONSTRAINTS_PLUGIN, DistanceConstraint, PLUGIN, attach_contact_impulse_trace,
        contact_impulse_trace,
    };

    for (plugin, angular) in [(&PLUGIN, false), (&ANGULAR_PLUGIN, true)] {
        for sweeps in [1, 2, 3, 6, 32] {
            let mut sim = make_sim(sweeps, true, &[plugin, &CONSTRAINTS_PLUGIN]);
            let e = sim.world.spawn();
            let p = Vec3::Y * 0.484375;
            sim.world.insert(e, Transform::from_translation(p));
            sim.world.insert(
                e,
                RigidBody::dynamic(1.0)
                    .with_friction(0.0)
                    .with_restitution(0.0),
            );
            if angular {
                sim.world.insert(e, AngularBody::solid_sphere(1.0, 0.5));
            }
            sim.world.insert(e, Collider::sphere(0.5));
            sim.world.insert(
                e,
                DistanceConstraint::pin_to_point(p, Vec3::ZERO).with_target_velocity(-Vec3::Y),
            );
            attach_contact_impulse_trace(&mut sim);
            sim.step().unwrap();
            let trace = contact_impulse_trace(&sim).unwrap();
            assert_eq!(trace.samples().len(), 1);
            assert_eq!(trace.samples()[0].normal_impulse, (sweeps - 1) as f32);
            let rb = sim.world.try_column::<RigidBody>().unwrap();
            assert_eq!(rb.get(e).unwrap().velocity, -Vec3::Y);
            if angular {
                let col = sim.world.try_column::<AngularBody>().unwrap();
                assert_eq!(col.get(e).unwrap().angular_velocity, Vec3::ZERO);
            }
        }
    }
}
