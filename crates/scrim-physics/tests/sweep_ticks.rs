#![forbid(unsafe_code)]
//! Matched full-tick probe for the optional sweep-order experiment.
//! Run the same fixture on both revisions. No timing thresholds in CI.

use scrim_core::glam::Vec3;
use scrim_core::{App, Config, Transform};
use scrim_math::{hash::Fnv1a64, rng::Rng};
use scrim_physics::{Collider, ContactEvent, PhysicsConfig, PhysicsTelemetry, RigidBody};
use std::time::Instant;

#[test]
#[ignore = "manual release comparison with the baseline checkout"]
fn sweep_ticks() {
    for scene in ["lane", "grid", "chains"] {
        for seed in [42, 1337, 9001] {
            run(scene, seed, 1024);
        }
    }
    for (scene, count) in [
        ("sensor-128", 128),
        ("sensor-512", 512),
        ("sensor-1024", 1024),
    ] {
        run(scene, 42, count);
    }
}

fn run(scene: &str, seed: u64, count: usize) {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_physics::PLUGIN);
    let mut sim = app
        .build(&Config {
            seed,
            ..Config::default()
        })
        .unwrap();
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .gravity = Vec3::ZERO;
    let sensor = scene.starts_with("sensor-");
    let mut slots: Vec<_> = (0..count).collect();
    if !sensor {
        let mut rng = Rng::from_seed(seed);
        for i in (1..slots.len()).rev() {
            slots.swap(i, rng.next_u32() as usize % (i + 1));
        }
    }
    for slot in slots {
        let e = sim.world.spawn();
        if sensor {
            // Most pairs are static. Scrambling a long canonical output is expensive.
            let z = ((slot * 89) % count) as f32;
            let c = Collider::sphere(8.0625);
            sim.world
                .insert(e, Transform::from_translation(Vec3::new(0.0, 0.0, z)));
            sim.world
                .insert(e, if slot == 0 { c.as_sensor() } else { c });
        } else {
            let grid = scene == "grid";
            let x = if grid { (slot / 32) as f32 * 2.0 } else { 0.0 };
            let col = if grid { slot % 32 } else { slot };
            // In a chain, adjacent contacts share bodies, making solve order observable.
            let group = if scene == "chains" { 4 } else { 2 };
            let z = (col / group * group) as f32 * 1.5 + (col % group) as f32 * 0.95;
            sim.world
                .insert(e, Transform::from_translation(Vec3::new(x, 0.0, z)));
            sim.world.insert(e, Collider::sphere(0.5));
            sim.world.insert(e, RigidBody::dynamic(1.0));
        }
    }

    let mut digest = Fnv1a64::new();
    let mut total_ns = 0;
    let mut contacts = 0u64;
    let mut cursor = 0;
    for tick in 0..20 {
        let start = Instant::now();
        sim.step().unwrap();
        let elapsed = start.elapsed().as_nanos();
        if tick >= 4 {
            total_ns += elapsed;
        }
        let tel = sim.world.try_resource::<PhysicsTelemetry>().unwrap();
        if sensor {
            assert_eq!(tel.broadphase_pairs as usize, 16 * count - 136);
            assert_eq!(tel.contact_count, 16);
        } else if scene != "chains" {
            assert_eq!(tel.broadphase_pairs, 512);
            assert_eq!(tel.contact_count, 512);
        } else if tick == 0 {
            assert!(tel.contact_count > 512);
        }
        contacts += u64::from(tel.contact_count);
        digest.write_u32(tel.broadphase_pairs);
        digest.write_u32(tel.contact_count);
        digest.write_str(&sim.hash().unwrap());
        let events = sim
            .world
            .try_events::<ContactEvent>()
            .unwrap()
            .read_from(&mut cursor);
        assert_eq!(events.len(), tel.contact_count as usize);
        for e in events {
            for id in [e.a, e.b.unwrap()] {
                digest.write_u32(id.index);
                digest.write_u32(id.generation);
            }
            digest.write_vec3(e.normal);
            digest.write_vec3(e.point);
            digest.write_f32(e.depth);
            digest.write_f32(e.normal_impulse);
            digest.write_bool(e.sensor);
        }
    }
    assert!(contacts > 0);
    println!(
        "tick,{scene},{seed},{contacts},{:016x},{total_ns}",
        digest.finish()
    );
}
