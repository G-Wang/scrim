//! Local obstacle groups (#358) share walkable polygons, never A* visibility.
use scrim_core::{App, Config, Entity, Sim, Time, Transform};
use scrim_math::glam::Vec3;
use scrim_nav::{
    NavAgent, NavConfig, NavLocalFilter, NavMesh, NavObstacle, NavTelemetry, PolyInput,
};

fn p(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, 0., z)
}

fn world(register: bool) -> Sim {
    let mut app = App::new();
    app.tick_hz = 30;
    app.plugin(&scrim_nav::PLUGIN);
    if register {
        app.component::<NavLocalFilter>();
    }
    let s = app.build(&Config::default()).unwrap();
    let mesh = NavMesh::from_polys(
        vec![p(-8., -8.), p(-8., 8.), p(8., 8.), p(8., -8.)],
        &[PolyInput::new(vec![0, 1, 2, 3]).with_area(3, 1.)],
    )
    .unwrap();
    s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
    s
}

fn group(agent_group: u32) -> NavLocalFilter {
    NavLocalFilter {
        agent_group,
        ..Default::default()
    }
}

fn affects(affected_groups: u32) -> NavLocalFilter {
    NavLocalFilter {
        affected_groups,
        ..Default::default()
    }
}

fn place(s: &mut Sim, pos: Vec3) -> Entity {
    let e = s.world.spawn();
    s.world.insert(e, Transform::from_translation(pos));
    e
}

fn pos(s: &Sim, e: Entity) -> Vec3 {
    s.world.column::<Transform>().get(e).unwrap().translation
}

fn state(s: &Sim, e: Entity) -> (Vec3, NavAgent) {
    (
        pos(s, e),
        s.world.column::<NavAgent>().get(e).unwrap().clone(),
    )
}

fn lanes(enabled: bool, mask: Option<u32>) -> (Sim, Entity, [Entity; 2]) {
    let mut s = world(mask.is_some());
    let gate = place(&mut s, Vec3::ZERO);
    let mut barrier = NavObstacle::cuboid(0.25, 1., 4.);
    barrier.blocks_path = false;
    barrier.enabled = enabled;
    s.world.insert(gate, barrier);
    let walkers = [(1, -2.), (2, 2.)].map(|(area, z)| {
        let e = place(&mut s, p(-4., z));
        s.world.insert(
            e,
            NavAgent::new(0.34, 2.)
                .with_mask(area)
                .with_target(p(4., z)),
        );
        e
    });
    if let Some(m) = mask {
        s.world.insert(gate, affects(m));
        // Leave the first agent untagged. Polygon masks remain 1 and 2.
        s.world.insert(walkers[1], group(31));
    }
    (s, gate, walkers)
}

#[test]
fn either_lane_matches_its_control_every_tick_and_restores_inside() {
    for (bits, pass) in [(1, 1), (1 << 31, 0)] {
        let (mut sim, _, agents) = lanes(true, Some(bits));
        let (mut open, _, _) = lanes(false, None);
        let (mut closed, _, _) = lanes(true, None);
        assert!(open.world.try_column::<NavLocalFilter>().is_err());
        let mut replay = world(true);
        for tick in 1..=90 {
            for s in [&mut sim, &mut open, &mut closed] {
                s.step().unwrap();
            }
            for (i, &e) in agents.iter().enumerate() {
                let control = if pass == i { &open } else { &closed };
                assert_eq!(state(&sim, e), state(control, e), "lane {i} tick {tick}");
            }
            if tick == 61 {
                assert!(pos(&sim, agents[pass]).x.abs() < 0.05);
                replay.restore(&sim.snapshot()).unwrap();
            } else if tick > 61 {
                replay.step().unwrap();
            }
            if tick >= 61 {
                assert_eq!(sim.hash().unwrap(), replay.hash().unwrap());
            }
        }
        assert!(pos(&sim, agents[pass]).x > 1.9);
        assert!(pos(&sim, agents[1 - pass]).x < -0.58);
        let tel = sim.world.try_resource::<NavTelemetry>().unwrap();
        assert_eq!(tel.active_obstacles, 1);
        assert_eq!(tel.peak_agent_overlap, 0.);
    }
}

#[test]
fn edits_apply_immediately_without_replanning_or_changing_polygon_masks() {
    let (mut s, gate, agents) = lanes(true, Some(0));
    for a in s.world.column_mut::<NavAgent>().values_mut() {
        a.repath_interval = 0.;
    }
    s.steps(61).unwrap();
    for e in agents {
        assert!(pos(&s, e).x.abs() < 0.05);
    }
    s.world.insert(gate, affects(1 << 5));
    s.world.insert(agents[0], group(5));
    s.step().unwrap();
    assert!(pos(&s, agents[0]).x.abs() >= 0.59);
    assert!(pos(&s, agents[1]).x.abs() < 0.15);
    // An untagged local obstacle once again affects everyone.
    s.world.column_mut::<NavLocalFilter>().remove(gate);
    s.step().unwrap();
    assert!(pos(&s, agents[1]).x.abs() >= 0.59);
    assert_eq!(state(&s, agents[0]).1.mask, 1);
    assert_eq!(state(&s, agents[1]).1.mask, 2);
    assert_eq!(
        s.world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed,
        2
    );
}

#[test]
fn path_blockers_and_peer_separation_remain_global() {
    let mut s = world(true);
    let gate = place(&mut s, Vec3::ZERO);
    let mut barrier = NavObstacle::cylinder(1., 1.);
    barrier.blocks_path = false;
    s.world.insert(gate, barrier.clone());
    s.world.insert(gate, affects(0));
    let pair = [-0.1, 0.1].map(|x| {
        let e = place(&mut s, p(x, 0.));
        s.world.insert(e, NavAgent::new(0.25, 1.));
        e
    });
    s.world.insert(pair[1], group(31));
    s.step().unwrap();
    // Peer correction executes, and its *second* obstacle pass must also ignore the post.
    assert_eq!(pair.map(|e| pos(&s, e)), [p(-0.25, 0.), p(0.25, 0.)]);
    assert_eq!(
        s.world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap,
        0.
    );
    barrier.blocks_path = true;
    s.world.insert(gate, barrier);
    s.step().unwrap();
    for e in pair {
        assert!(pos(&s, e).x.abs() >= 1.25);
    }
}

#[test]
fn caller_owned_transforms_still_measure_only_eligible_contacts() {
    let (mut s, gate, agents) = lanes(true, Some(0));
    s.world
        .try_resource_mut::<NavConfig>()
        .unwrap()
        .integrate_transforms = false;
    let at = p(-0.1, 2.);
    s.world.insert(agents[1], Transform::from_translation(at));
    s.step().unwrap();
    let first = state(&s, agents[1]).1.velocity;
    assert!(first.x > 0.);
    assert_eq!(
        s.world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap,
        0.
    );
    s.world.insert(gate, NavLocalFilter::default());
    s.step().unwrap();
    assert_eq!(pos(&s, agents[1]), at);
    assert!(
        s.world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap
            > 0.48
    );
    assert!(state(&s, agents[1]).1.velocity.x < first.x);
}

#[test]
fn fast_steps_use_the_same_filter_as_ordinary_steps() {
    for snap in [true, false] {
        let (mut filtered, _, agents) = lanes(true, Some(1));
        let (mut closed, _, _) = lanes(true, None);
        let (mut open, _, _) = lanes(false, None);
        for s in [&mut filtered, &mut closed, &mut open] {
            s.world.resource_mut::<NavConfig>().snap_to_surface = snap;
            for (e, z) in agents.into_iter().zip([-2., 2.]) {
                // Both endpoints clear the expanded box. The step crosses its interior.
                s.world.insert(e, Transform::from_translation(p(-1., z)));
                let mut col = s.world.column_mut::<NavAgent>();
                let mut a = col.get_mut(e).unwrap();
                a.max_speed = 60.;
                a.velocity = p(60., 0.);
            }
            s.step().unwrap();
        }
        assert!(pos(&filtered, agents[1]).x > 0.9);
        assert_eq!(state(&filtered, agents[0]), state(&closed, agents[0]));
        assert_eq!(state(&filtered, agents[1]), state(&open, agents[1]));
    }
}

#[test]
fn filtering_does_not_renumber_the_path_blocker_in_the_trace() {
    let (mut s, _, agents) = lanes(true, Some(1));
    let blocker = place(&mut s, p(4., 2.));
    s.world.insert(blocker, NavObstacle::cylinder(0.5, 1.));
    s.world.insert(blocker, affects(0));
    scrim_nav::attach_nav_unreachable_trace(&mut s);
    s.step().unwrap();
    let trace = scrim_nav::nav_unreachable_trace(&s).unwrap();
    let sample = trace.last_for_agent(agents[1]).unwrap();
    // The ignored gate still occupies slot 0 in the path query.
    assert!(matches!(
        sample.reason,
        scrim_nav::UnreachableReason::GoalObstructed { .. }
    ));
    assert_eq!(sample.reason.obstacle_index(), Some(1));
    assert_eq!(sample.obstacle_entity, Some(blocker));
    assert_eq!(
        state(&s, agents[1]).1.status,
        scrim_nav::NavAgentStatus::Unreachable
    );
}

#[test]
fn all_32_groups_see_their_own_ordered_subset_with_sparse_posts() {
    let mut s = world(true);
    // Force a multi-block sparse scan even after masking out all but one nearby post.
    for n in 0..128 {
        let e = place(&mut s, p((n % 16) as f32 * 8., 40.));
        s.world.insert(e, NavObstacle::cylinder(0.1, 1.));
    }
    let mut rows = Vec::new();
    for i in 0..32 {
        let start = p((i % 8) as f32 * 2. - 7., (i / 8) as f32 * 2. - 3.);
        let a = place(&mut s, start);
        s.world.insert(a, NavAgent::new(0.25, 1.));
        s.world.insert(a, group(i));
        // Four small agents per group reach the sparse index threshold.
        for offset in [p(0., 0.9), p(0.9, 0.), p(0.9, 0.9)] {
            let peer = place(&mut s, start + offset);
            s.world.insert(peer, NavAgent::new(0.1, 1.));
            s.world.insert(peer, group(i));
        }
        let post = place(&mut s, start - Vec3::X * 0.1);
        let mut obs = NavObstacle::cylinder(0.15, 1.);
        obs.blocks_path = false;
        s.world.insert(post, obs);
        s.world.insert(post, affects(1 << ((i + 1) % 32)));
        rows.push((a, post, start));
    }
    s.step().unwrap();
    for (i, &(a, post, start)) in rows.iter().enumerate() {
        assert_eq!(pos(&s, a), start);
        s.world.insert(post, affects(1 << i));
    }
    s.step().unwrap();
    for (a, _, start) in rows {
        assert!(pos(&s, a).x - start.x > 0.29);
    }
}

#[test]
fn ignored_obstacle_does_not_suppress_a_stationary_peer_detour() {
    let setup = |enabled| {
        let mut s = world(true);
        let mover = place(&mut s, p(-5., 0.));
        s.world
            .insert(mover, NavAgent::new(0.34, 2.).with_target(p(5., 0.)));
        for z in [-0.4, 0.4] {
            let peer = place(&mut s, p(0., z));
            s.world.insert(peer, NavAgent::new(0.34, 2.));
        }
        let gate = place(&mut s, Vec3::ZERO);
        let mut obs = NavObstacle::cuboid(0.25, 1., 4.);
        obs.blocks_path = false;
        obs.enabled = enabled;
        s.world.insert(gate, obs);
        s.world.insert(gate, affects(0));
        (s, mover)
    };
    let (mut filtered, mover) = setup(true);
    let (mut control, _) = setup(false);
    let mut detoured = false;
    for _ in 0..250 {
        filtered.step().unwrap();
        control.step().unwrap();
        assert_eq!(state(&filtered, mover), state(&control, mover));
        detoured |= pos(&filtered, mover).z.abs() > 1.;
    }
    assert!(detoured && pos(&filtered, mover).x > 4.7);
}

#[test]
fn a_goal_inside_an_ignored_footprint_does_not_get_stuck_on_its_rim() {
    let (mut s, gate, agents) = lanes(true, Some(1));
    for (e, z) in agents.into_iter().zip([-2., 2.]) {
        let mut col = s.world.column_mut::<NavAgent>();
        let mut agent = col.get_mut(e).unwrap();
        agent.target = Some(p(0., z));
        agent.repath_interval = 0.;
    }
    s.steps(110).unwrap();
    assert!(pos(&s, agents[0]).x < -0.58);
    assert_eq!(
        state(&s, agents[0]).1.status,
        scrim_nav::NavAgentStatus::Blocked
    );
    assert_eq!(
        state(&s, agents[1]).1.status,
        scrim_nav::NavAgentStatus::Arrived
    );
    s.world.insert(gate, affects(0));
    s.steps(25).unwrap();
    assert_eq!(
        state(&s, agents[0]).1.status,
        scrim_nav::NavAgentStatus::Arrived
    );
    assert_eq!(
        s.world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed,
        2
    );
}

#[test]
fn invalid_direct_inserts_fail_before_shift_even_when_paused() {
    for (v, paused) in [(32, false), (u32::MAX, true)] {
        let (mut s, _, agents) = lanes(true, Some(1));
        s.world.insert(agents[1], group(v));
        s.world.try_resource_mut::<Time>().unwrap().paused = paused;
        let err = s.step().unwrap_err();
        assert_eq!(err.code, "E-NAV");
        assert!(err.message.contains("NavLocalFilter.agent_group"));
        assert_eq!(pos(&s, agents[1]), p(-4., 2.));
    }
}
