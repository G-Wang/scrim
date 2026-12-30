//! Keep an active route while varying the size of the surrounding walkable surface.
use scrim_core::{App, Config, Sim, Time, Transform};
use scrim_math::glam::Vec3;
use scrim_nav::{NavAgent, NavAgentStatus, NavMesh, NavTelemetry, PolyInput};

fn grid(side: u32) -> NavMesh {
    let mut vertices = Vec::new();
    let mut cells = Vec::new();
    for z in 0..=side {
        for x in 0..=side {
            vertices.push(Vec3::new(x as f32 * 8.0, 0.0, z as f32 * 8.0));
            if x < side && z < side {
                let i = (side + 1) * z + x;
                cells.push(PolyInput::new(vec![i, i + side + 1, i + side + 2, i + 1]));
            }
        }
    }
    let mesh = NavMesh::from_polys(vertices, &cells).unwrap();
    assert_eq!(mesh.polys().len(), (side * side) as usize);
    mesh
}

fn walking(side: u32) -> Sim {
    let mut app = App::new();
    app.tick_hz = 60;
    app.plugin(&scrim_nav::PLUGIN);
    let mut s = app.build(&Config::default()).unwrap();
    s.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(grid(side));
    let e = s.world.spawn();
    s.world
        .insert(e, Transform::from_translation(Vec3::new(1.0, 0.0, 2.0)));
    let mut agent = NavAgent::new(0.4, 0.5).with_target(Vec3::new(7.0, 0.0, 2.0));
    agent.repath_interval = 0.0;
    s.world.insert(e, agent);
    s
}

fn agent(s: &Sim) -> NavAgent {
    s.world.try_column::<NavAgent>().unwrap().values()[0].clone()
}

fn mesh_bytes(s: &Sim) -> Vec<u8> {
    s.world.try_opaque::<NavMesh>().unwrap().to_bytes()
}

#[test]
fn a_step_uses_the_current_mesh_and_releases_it_before_the_next_step() {
    let mut s = walking(4);
    let initial = mesh_bytes(&s);
    s.steps(3).unwrap();
    let before = agent(&s);
    assert_eq!(before.status, NavAgentStatus::Moving);
    assert!(before.velocity.x > 0.0);
    assert_eq!(initial, mesh_bytes(&s));
    let snapshot = s.snapshot();

    // A paused step must neither consume the replan nor change the replacement.
    s.world.try_resource_mut::<Time>().unwrap().paused = true;
    s.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(grid(3));
    let replacement = mesh_bytes(&s);
    assert_ne!(initial, replacement);
    let version = s.world.try_opaque::<NavMesh>().unwrap().version();
    assert_ne!(before.cached_mesh_version, version);
    s.step().unwrap();
    assert_eq!(agent(&s), before);
    assert_eq!(mesh_bytes(&s), replacement);
    s.world.try_resource_mut::<Time>().unwrap().paused = false;
    s.step().unwrap();
    assert_eq!(agent(&s).cached_mesh_version, version);
    assert_eq!(
        s.world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed,
        2
    );
    assert_eq!(mesh_bytes(&s), replacement);

    // A restore must put the first mesh and its original agent back together.
    s.restore(&snapshot).unwrap();
    assert_eq!(mesh_bytes(&s), initial);
    assert_eq!(agent(&s), before);
    let mut reference = walking(4);
    reference.steps(15).unwrap();
    s.steps(12).unwrap();
    assert_eq!(s.hash().unwrap(), reference.hash().unwrap());
}

#[test]
#[ignore = "manual release comparison, one moving agent with no replans during measurement"]
fn navigation_step_mesh_size() {
    use std::time::Instant;
    // Compare one, 256 and 9,216 polygons with the same first cell and fixed goal.
    // Exclude construction, the initial plan, snapshot serialization and hashing.
    for side in [1, 16, 96] {
        let mut s = walking(side);
        let before = mesh_bytes(&s);
        s.steps(20).unwrap();
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .paths_computed,
            1
        );
        let start = s.world.try_column::<Transform>().unwrap().values()[0].translation;
        let clock = Instant::now();
        s.steps(480).unwrap();
        let elapsed = clock.elapsed();
        let end = s.world.try_column::<Transform>().unwrap().values()[0].translation;
        assert!(end.x - start.x > 3.5 && end.x < 7.0);
        assert_eq!(agent(&s).status, NavAgentStatus::Moving);
        let stats = s.world.try_resource::<NavTelemetry>().unwrap();
        assert_eq!(stats.steps, 500);
        assert_eq!(stats.paths_computed, 1);
        assert_eq!(before, mesh_bytes(&s));
        println!(
            "polys={} ticks=480 ns={} hash={}",
            side * side,
            elapsed.as_nanos(),
            s.hash().unwrap()
        );
    }
}
