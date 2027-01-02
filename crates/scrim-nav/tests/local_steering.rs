//! Regressions for local steering on an otherwise unobstructed planar mesh.
use scrim_core::{App, Entity, Error, Sim, Transform, glam::Vec3};
use scrim_nav::{
    NavAgent, NavAgentStatus, NavConfig, NavMesh, NavObstacle, NavTelemetry, PolyInput,
};

fn p(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, 0., z)
}

fn scene(left: f32, half_width: f32) -> Result<Sim, Error> {
    scene_hz(left, half_width, 30)
}

fn scene_hz(left: f32, half_width: f32, hz: u32) -> Result<Sim, Error> {
    let mut app = App::new();
    app.tick_hz = hz;
    app.plugin(&scrim_nav::PLUGIN);
    let sim = app.build(&Default::default())?;
    sim.world
        .try_opaque_mut::<NavMesh>()?
        .replace(NavMesh::from_polys(
            vec![
                p(left, -half_width),
                p(left, half_width),
                p(20., half_width),
                p(20., -half_width),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )?);
    Ok(sim)
}

fn spawn(sim: &mut Sim, pos: Vec3, agent: NavAgent) -> Entity {
    let e = sim.world.spawn();
    sim.world.insert(e, Transform::from_translation(pos));
    sim.world.insert(e, agent);
    e
}

fn pos(sim: &Sim, e: Entity) -> Vec3 {
    sim.world.column::<Transform>().get(e).unwrap().translation
}

fn post(sim: &mut Sim, z: f32, radius: f32, blocks_path: bool) -> Entity {
    let e = sim.world.spawn();
    sim.world.insert(e, Transform::from_translation(p(0., z)));
    let mut obs = NavObstacle::cylinder(radius, 1.);
    obs.blocks_path = blocks_path;
    sim.world.insert(e, obs);
    e
}

#[test]
fn closed_local_gap_brakes_then_releases_without_a_replan() -> Result<(), Error> {
    // #356: the 0.70 m opening cannot admit a 0.76 m diameter walker.
    // Also exercise an oblique approach at higher speed and reverse insertion.
    for (spacing, speed, hz) in [(3., 5.35, 30), (3.04, 7., 30), (3.04, 7., 20), (3., 1., 20)] {
        for reverse in [false, true] {
            let mut sim = scene_hz(-20., 20., hz)?;
            let z = spacing - 1.30;
            let upper = if reverse {
                let e = post(&mut sim, z, 1.38, false);
                post(&mut sim, -1.30, 0.92, false);
                e
            } else {
                post(&mut sim, -1.30, 0.92, false);
                post(&mut sim, z, 1.38, false)
            };
            let goal = p(15., -1.8);
            let mut a = NavAgent::new(0.38, speed).with_target(goal);
            a.repath_interval = 0.;
            let walker = spawn(&mut sim, p(-3., 0.), a);
            let mut velocity = Vec3::ZERO;
            let mut rest = None;
            for tick in 1..=900 {
                sim.step()?;
                let q = pos(&sim, walker);
                let v = sim.world.column::<NavAgent>().get(walker).unwrap().velocity;
                assert!(velocity.distance(v) <= 25. / hz as f32 + 1e-5);
                velocity = v;
                assert!(q.x < 0. && q.distance(p(0., z)) >= 1.76 - 1e-5);
                assert!(q.distance(p(0., -1.30)) >= 1.30 - 1e-5);
                if tick >= 120 {
                    assert!(q.x > -1., "walker should approach the gap");
                    assert_eq!(q, *rest.get_or_insert(q));
                    assert_eq!(v, Vec3::ZERO);
                }
            }

            {
                let agent = sim.world.column::<NavAgent>();
                let held = agent.get(walker).unwrap();
                assert_eq!(held.status, NavAgentStatus::Moving);
                assert_eq!(held.path.last(), Some(&goal));
            }
            let planned = sim.world.resource::<NavTelemetry>().paths_computed;
            assert_eq!(planned, 1);
            let snapshot = sim.snapshot();
            // No latch: moving a single local post opens the gap immediately.
            sim.world
                .column_mut::<Transform>()
                .get_mut(upper)
                .unwrap()
                .translation
                .z += 1.;
            sim.steps(420)?;
            assert!(pos(&sim, walker).distance(goal) <= 0.25);
            assert_eq!(sim.world.resource::<NavTelemetry>().paths_computed, planned);

            sim.restore(&snapshot)?;
            sim.step()?;
            assert_eq!(pos(&sim, walker), rest.unwrap());
            let away = p(-4., 0.);
            sim.world
                .column_mut::<NavAgent>()
                .get_mut(walker)
                .unwrap()
                .set_target(away);
            sim.steps(120)?;
            assert!(pos(&sim, walker).distance(away) <= 0.25);
        }
    }
    Ok(())
}

#[test]
fn local_clearance_padding_does_not_close_a_passable_gap() -> Result<(), Error> {
    for (radius, spacing, blocks_path) in [(0.34, 3., false), (0.38, 3.5, false), (0.38, 3., true)]
    {
        let mut sim = scene(-20., 20.)?;
        post(&mut sim, -1.30, 0.92, blocks_path);
        post(&mut sim, spacing - 1.30, 1.38, blocks_path);
        let goal = p(15., -1.8);
        let walker = spawn(
            &mut sim,
            p(-3., 0.),
            NavAgent::new(radius, 5.35).with_target(goal),
        );
        sim.steps(300)?;
        assert_eq!(
            sim.world.column::<NavAgent>().get(walker).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(pos(&sim, walker).distance(goal) <= 0.25);
    }
    Ok(())
}

#[test]
fn exact_diameter_opening_allows_tangent_passage() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    for z in [-1.5, 1.5] {
        post(&mut sim, z, 1.125, false);
    }
    let goal = p(4., 0.);
    let e = spawn(
        &mut sim,
        p(-3., 0.),
        NavAgent::new(0.375, 2.).with_target(goal),
    );
    sim.steps(180)?;
    assert!(pos(&sim, e).distance(goal) <= 0.25);
    Ok(())
}

#[test]
fn near_side_of_the_arrival_disk_is_reachable() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    for z in [-1.379, 1.379] {
        post(&mut sim, z, 1., false);
    }
    // The target center lies beyond the posts, but a step on this side suffices.
    let e = spawn(
        &mut sim,
        p(-0.18, 0.),
        NavAgent::new(0.38, 2.).with_target(p(0.08, 0.)),
    );
    sim.step()?;
    assert!(pos(&sim, e).x < 0.);
    assert_eq!(
        sim.world.column::<NavAgent>().get(e).unwrap().status,
        NavAgentStatus::Arrived
    );
    Ok(())
}

#[test]
fn recentering_can_reach_a_goal_before_the_slot() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    for z in [-1.379, 1.379] {
        post(&mut sim, z, 1., false);
    }
    // The direct chord meets a post before the disk. Sliding to the
    // intersection of both clearance circles still permits arrival.
    let goal = p(0.15, 0.);
    let e = spawn(
        &mut sim,
        p(-0.25, 0.01),
        NavAgent::new(0.38, 2.).with_target(goal),
    );
    sim.steps(30)?;
    assert!(pos(&sim, e).x < 0. && pos(&sim, e).distance(goal) <= 0.25);
    Ok(())
}

#[test]
fn retarget_does_not_cancel_outward_momentum() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    for z in [-0.145, 0.145] {
        post(&mut sim, z, 0.05, false);
    }
    let goal = p(2., 1.84);
    let mut agent = NavAgent::new(0.1, 5.35).with_target(goal);
    agent.velocity = p(-2.6, 4.6);
    let start = p(-0.14, 0.);
    let e = spawn(&mut sim, start, agent);
    sim.step()?;
    assert!(pos(&sim, e).x < start.x);
    sim.steps(90)?;
    assert!(pos(&sim, e).distance(goal) <= 0.25);
    Ok(())
}

#[test]
fn lateral_steering_can_override_a_forward_approach() -> Result<(), Error> {
    for (dz, radius, speed, start, goal) in [
        (0.145, 0.1, 4., -0.1, p(2., 1.9)),
        (0.145, 0.1, 5.35, -0.1, p(0.5, 0.55)),
        (0.20, 0.17, 7., -0.1, p(2., 1.7)),
        (0.149, 0.1, 2., -0.14, p(2., 1.8)),
        (0.095, 0.05, 3., -0.09, p(2., 0.9)),
        (0.20, 0.17, 10., -0.1, p(3.5, 3.85)),
        (0.20, 0.17, 10., -0.1, p(2., 2.1)),
        (0.20, 0.17, 10., -0.1, p(3.5, 3.5 * 1.05)),
    ] {
        let mut sim = scene(-10., 10.)?;
        for z in [-dz, dz] {
            post(&mut sim, z, 0.05, false);
        }
        let e = spawn(
            &mut sim,
            p(start, 0.),
            NavAgent::new(radius, speed).with_target(goal),
        );
        let mut prev = pos(&sim, e);
        for _ in 0..246 {
            sim.step()?;
            let q = pos(&sim, e);
            if prev.x < 0. && q.x >= 0. {
                let crossing = prev.lerp(q, -prev.x / (q.x - prev.x));
                assert!(crossing.z >= dz + 0.05 + radius - 1e-5);
            }
            prev = q;
        }
        assert!(pos(&sim, e).distance(goal) <= 0.25);
    }
    Ok(())
}

#[test]
fn oblique_route_can_slide_around_a_single_face() -> Result<(), Error> {
    // Outward steering can escape even when the unadjusted route crosses the slot.
    for (dz, radius, start, speed, goal) in [
        (1.35, 1., -0.4, 2., p(0.5, 3.)),
        (0.46, 0.1, -0.2, 2., p(0.6, 1.4)),
        (0.46, 0.1, -0.2, 5.35, p(2., 4.)),
        (0.86, 0.5, -0.3, 3.5, p(2., 6.)),
    ] {
        let mut sim = scene(-10., 10.)?;
        for z in [-dz, dz] {
            post(&mut sim, z, radius, false);
        }
        let e = spawn(
            &mut sim,
            p(start, 0.),
            NavAgent::new(0.38, speed).with_target(goal),
        );
        sim.steps(300)?;
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "{dz}"
        );
    }
    Ok(())
}

#[test]
fn peer_separation_still_takes_precedence_in_velocity_only_mode() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    sim.world
        .try_resource_mut::<NavConfig>()?
        .integrate_transforms = false;
    for z in [-1.35, 1.35] {
        post(&mut sim, z, 1., false);
    }
    let start = p(-0.4, 0.);
    let e = spawn(
        &mut sim,
        start,
        NavAgent::new(0.38, 2.).with_target(p(4., 0.)),
    );
    spawn(&mut sim, Vec3::ZERO, NavAgent::new(0.05, 2.));
    sim.step()?;
    assert!(sim.world.column::<NavAgent>().get(e).unwrap().velocity.x < 0.);
    assert_eq!(pos(&sim, e), start);
    Ok(())
}

#[test]
fn arrival_disk_behind_first_contact_does_not_disable_braking() -> Result<(), Error> {
    let mut sim = scene(-20., 20.)?;
    post(&mut sim, -1.30, 0.92, false);
    post(&mut sim, 1.70, 1.38, false);
    let mut a = NavAgent::new(0.38, 5.35).with_target(p(15., -1.8));
    a.arrival_tolerance = 15.30;
    let e = spawn(&mut sim, p(-3., 0.), a);
    sim.steps(120)?;
    let resting = pos(&sim, e);
    assert!(resting.x > -1. && resting.x < 0.);
    for _ in 0..120 {
        sim.step()?;
        assert_eq!(pos(&sim, e), resting);
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().velocity,
            Vec3::ZERO
        );
    }
    Ok(())
}

#[test]
fn snapped_waypoint_can_enter_an_off_mesh_arrival_disk_before_the_gap() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    for z in [-1.379, 1.379] {
        post(&mut sim, 10. + z, 1., false);
    }
    // Route ends at z=10, the target is 0.18 m beyond the mesh edge.
    let goal = p(0.08, 10.18);
    let e = spawn(
        &mut sim,
        p(-0.115, 10.),
        NavAgent::new(0.38, 2.).with_target(goal),
    );
    assert!(pos(&sim, e).distance(goal) > 0.25);
    sim.steps(5)?;
    assert!(pos(&sim, e).x < 0.);
    assert_eq!(
        sim.world.column::<NavAgent>().get(e).unwrap().status,
        NavAgentStatus::Arrived
    );
    Ok(())
}

#[test]
fn ramp_leaves_both_height_bands_before_reaching_the_opening() -> Result<(), Error> {
    let mut sim = scene(-10., 10.)?;
    let ramp = |x, z| Vec3::new(x, 0.5 * (x + 0.5), z);
    sim.world
        .try_opaque_mut::<NavMesh>()?
        .replace(NavMesh::from_polys(
            vec![ramp(-2., -4.), ramp(-2., 4.), ramp(2., 4.), ramp(2., -4.)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )?);
    for z in [-1.35, 1.35] {
        let e = post(&mut sim, z, 1., false);
        sim.world
            .column_mut::<Transform>()
            .get_mut(e)
            .unwrap()
            .translation
            .y = -1.49;
    }
    let goal = ramp(1., 0.);
    let e = spawn(
        &mut sim,
        ramp(-0.5, 0.),
        NavAgent::new(0.38, 2.).with_target(goal),
    );
    sim.steps(90)?;
    assert_eq!(
        sim.world.column::<NavAgent>().get(e).unwrap().status,
        NavAgentStatus::Arrived
    );
    assert!(pos(&sim, e).y > 0.5);
    Ok(())
}
