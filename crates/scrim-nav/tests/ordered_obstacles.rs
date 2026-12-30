//! Compare the same ordered obstacle queries with and without distant entries.
use scrim_core::{App, Config, Sim, Transform};
use scrim_math::glam::Vec3;
use scrim_nav::{NavAgent, NavMesh, NavObstacle, NavTelemetry, PolyInput};

fn surface() -> Sim {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_nav::PLUGIN);
    let s = app.build(&Config::default()).unwrap();
    let vertices = [(-150., -150.), (-150., 150.), (150., 150.), (150., -150.)]
        .map(|(x, z)| Vec3::new(x, 0., z));
    let mesh = NavMesh::from_polys(vertices.into(), &[PolyInput::new(vec![0, 1, 2, 3])]).unwrap();
    s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
    s
}

fn post(s: &mut Sim, x: f32, z: f32, r: f32) {
    let e = s.world.spawn();
    s.world
        .insert(e, Transform::from_translation(Vec3::new(x, 0., z)));
    let mut o = NavObstacle::cylinder(r, 1.);
    o.blocks_path = false;
    s.world.insert(e, o);
}

#[test]
fn two_pushes_on_a_surface_have_the_same_order_with_distant_fillers() {
    // The first cylinder pushes the agent out of its starting cell and
    // into the second one. Compare with a direct two-obstacle reference.
    for before in [0, 62, 63, 64] {
        let run = |fill: bool| {
            let mut s = surface();
            let mut first = None;
            for z in [0., 32., 64., 96.] {
                let e = s.world.spawn();
                first.get_or_insert(e);
                s.world
                    .insert(e, Transform::from_translation(Vec3::new(7.75, 0., z)));
                s.world.insert(e, NavAgent::new(2., 1.));
            }
            for j in 0..66 {
                if j == before {
                    post(&mut s, 7.5, 0., 4.);
                } else if j == before + 1 {
                    post(&mut s, 16.25, 0., 4.);
                } else if fill {
                    post(&mut s, (j % 16) as f32 * 8., 40., 0.4);
                }
            }
            s.step().unwrap();
            let p = s
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(first.unwrap())
                .unwrap()
                .translation;
            let stats = s.world.try_resource::<NavTelemetry>().unwrap();
            assert_eq!(stats.active_agents, 4);
            assert_eq!(stats.active_obstacles, if fill { 66 } else { 2 });
            (p, stats.max_agent_overlap)
        };
        let direct = run(false);
        assert_eq!(direct, (Vec3::new(10.25, 0., 0.), 3.25));
        assert_eq!(run(true), direct);
    }
}

#[test]
#[ignore = "manual release comparison of complete navigation steps"]
fn ordered_obstacle_steps() {
    use std::time::Instant;
    // Short, threshold, sparse, packed, packed plus one remote post,
    // one periodic alias, then clusters at the old and new thresholds.
    for (agents, posts, cluster, outlier, shifted, radius) in [
        (4, 63, false, None, 0, 0.3),
        (4, 64, false, None, 0, 0.3),
        (32, 512, false, None, 0, 0.3),
        (4, 512, true, None, 0, 0.3),
        (4, 512, true, Some(57.0), 0, 0.3),
        (32, 512, true, Some(137.0), 0, 0.3),
        (4, 512, true, None, 86, 0.3),
        (32, 512, true, None, 86, 0.3),
        (4, 512, true, None, 256, 0.3),
        (32, 512, true, None, 256, 0.3),
        (4, 512, false, None, 0, 2.01),
        (32, 256, false, None, 0, 0.3),
    ] {
        let mut s = surface();
        for i in 0..agents {
            let e = s.world.spawn();
            let p = if outlier.is_some() || shifted > 0 {
                Vec3::new(1. + 1.2 * (i / 10) as f32, 0., 1. + 1.2 * (i % 10) as f32)
            } else {
                Vec3::new(1., 0., 1. + 3. * i as f32)
            };
            s.world.insert(e, Transform::from_translation(p));
            let mut a = NavAgent::new(radius, 0.5).with_target(p + Vec3::X * 80.);
            a.repath_interval = 0.;
            s.world.insert(e, a);
        }
        for i in 0..posts {
            let (x, z) = if let Some(x) = outlier.filter(|_| i + 1 == posts) {
                (x, 1.)
            } else if posts == 256 {
                (-60. + (i % 32) as f32 * 4., 1. + (i / 32) as f32)
            } else if cluster {
                (9. + (i % 16) as f32 * 0.4, 1. + (i / 16) as f32 * 0.4)
            } else {
                (-48. + (i % 23) as f32 * 4.5, -28. + (i / 23) as f32 * 5.)
            };
            let shift = (posts / 2..posts / 2 + shifted).contains(&i);
            post(&mut s, if shift { x + 48. } else { x }, z, 0.18);
        }
        s.steps(20).unwrap();
        let start = Instant::now();
        s.steps(360).unwrap();
        let elapsed = start.elapsed();
        let stats = s.world.try_resource::<NavTelemetry>().unwrap();
        assert_eq!(stats.steps, 380);
        assert_eq!(stats.active_agents, agents);
        assert_eq!(stats.active_obstacles, posts);
        assert_eq!(stats.paths_computed, agents as u64);
        assert!(stats.moving_agents > 0);
        println!(
            "agents={agents} posts={posts} cluster={cluster} outlier={outlier:?} shifted={shifted} radius={radius} ticks=360 ns={} hash={}",
            elapsed.as_nanos(),
            s.hash().unwrap()
        );
    }
}
