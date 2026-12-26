use scrim_core::{App, Config, Error, Reflect, Sim, Time, Transform};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::quat_from_rotation_y;
use scrim_nav::query::dist_sq_xz;
use scrim_nav::{
    MAX_NAV_COORD, MAX_POLY_VERTS, NavAgent, NavAgentStatus, NavBuildConfig, NavConfig, NavEvent,
    NavEventKind, NavMesh, NavMeshBuilder, NavObstacle, NavPoint, NavTelemetry, ObstacleFootprint,
    ObstacleShape, PathQuery, PathStatus, PolyInput, find_path, move_along_surface, nearest_point,
    raycast_nav,
};
use serde_json::json;

fn nav_app(tick_hz: u32) -> App {
    let mut app = App::new();
    app.tick_hz = tick_hz;
    app.plugin(&scrim_nav::PLUGIN);
    app
}

fn default_sim(app: &App) -> Sim {
    app.build(&Config::default()).expect("build nav sim")
}

fn run_assertion(
    app: &App,
    name: &str,
    sim: &Sim,
    params: serde_json::Value,
) -> Result<serde_json::Value, Error> {
    let a = app
        .assertion(name)
        .unwrap_or_else(|| panic!("assertion `{name}` not registered on App"));
    (a.f)(sim, &params)
}

#[test]
fn navmesh_direct_build_validation_and_binary_snapshot_roundtrip() {
    // 1. Direct triangle build with mixed CW/CCW winding auto-orients and stitches shared edge.
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(4.0, 1.0, 4.0),
        Vec3::new(4.0, 1.0, 0.0),
    ];
    // Triangle 0 is CCW, triangle 1 is intentionally CW -> from_triangles must auto-orient both.
    let mesh = NavMesh::from_triangles(verts.clone(), &[[0, 1, 2], [0, 3, 2]])
        .expect("build sloped ramp mesh");
    assert_eq!(mesh.polys().len(), 2);
    assert_eq!(mesh.polys()[0].neighbors.iter().flatten().count(), 1);
    assert_eq!(mesh.polys()[1].neighbors.iter().flatten().count(), 1);

    // Exact 3D orthogonal closest point onto the sloped plane (slope 1/4: orthogonal offset from (2,0.6,2)
    // lands at (2 + 0.4/17, 0.5 + 0.1/17, 2)) AND exact vertical surface elevation at (2, 2) == 0.5.
    let np = nearest_point(&mesh, Vec3::new(2.0, 0.6, 2.0), 2.0, 0xffff_ffff)
        .unwrap()
        .expect("snap on ramp");
    let expected_ortho = Vec3::new(2.0 + 0.4 / 17.0, 0.5 + 0.1 / 17.0, 2.0);
    assert!(
        (np.pos - expected_ortho).length() < 1e-4,
        "expected exact 3D orthogonal ramp projection {expected_ortho:?}, got {:?}",
        np.pos
    );
    assert!(
        (mesh.poly_surface_y(np.poly, 2.0, 2.0) - 0.5).abs() < 1e-4,
        "expected exact vertical ramp surface y=0.5"
    );

    // 2. Binary canonical round-trip preserves exact bytes and acceleration behavior.
    let bytes = mesh.to_bytes();
    let rt = NavMesh::from_bytes(&bytes).expect("decode NavMesh");
    assert_eq!(rt, mesh);
    assert_eq!(rt.to_bytes(), bytes);

    // 3. Adversarial snapshot corruption & DoS tests must all fail loudly with E-SNAPSHOT.
    assert_eq!(NavMesh::from_bytes(&[]).unwrap_err().code, "E-SNAPSHOT");
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        NavMesh::from_bytes(&bad_magic).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_ver = bytes.clone();
    bad_ver[4] = 99;
    assert_eq!(
        NavMesh::from_bytes(&bad_ver).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut trailing = bytes.clone();
    trailing.push(0xAA);
    assert_eq!(
        NavMesh::from_bytes(&trailing).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let truncated = &bytes[..bytes.len() - 5];
    assert_eq!(
        NavMesh::from_bytes(truncated).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Tiny crafted buffer claiming 100,000 polygons must reject BEFORE allocating.
    let mut dos = Vec::new();
    dos.extend_from_slice(b"SNVM");
    dos.extend_from_slice(&1u32.to_le_bytes());
    dos.extend_from_slice(&1u64.to_le_bytes());
    dos.extend_from_slice(&100_000u32.to_le_bytes());
    dos.extend_from_slice(&100_000u32.to_le_bytes());
    assert_eq!(NavMesh::from_bytes(&dos).unwrap_err().code, "E-SNAPSHOT");

    // Non-convex polygon rejected with E-NAV.
    let non_convex_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 4.0),
        Vec3::new(1.0, 0.0, 2.0), // concave dent
        Vec3::new(4.0, 0.0, 0.0),
    ];
    let err =
        NavMesh::from_polys(non_convex_verts, &[PolyInput::new(vec![0, 1, 2, 3, 4])]).unwrap_err();
    assert_eq!(err.code, "E-NAV");

    // Area mask 0 and invalid cost_mul rejected with E-NAV.
    assert_eq!(
        NavMesh::from_polys(
            verts.clone(),
            &[PolyInput::new(vec![0, 1, 2]).with_area(0, 1.0)]
        )
        .unwrap_err()
        .code,
        "E-NAV"
    );
    assert_eq!(
        NavMesh::from_polys(verts, &[PolyInput::new(vec![0, 1, 2]).with_area(1, 0.0)])
            .unwrap_err()
            .code,
        "E-NAV"
    );
}

#[test]
fn voxel_builder_courtyard_pillars_bridge_overhang_and_area_costs() {
    let mut builder = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        cell_height: 0.1,
        agent_radius: 0.4,
        agent_height: 1.8,
        max_climb: 0.45,
        max_slope_deg: 45.0,
        max_cells: 65_536,
    });

    // Main courtyard floor [0..20] x [0..18] at y = 0.0.
    builder.add_ground_plane(0.0, 20.0, 0.0, 18.0, 0.0).unwrap();

    // Central solid pillar at x in [8..12], z in [5..9], height 3.0 m.
    builder
        .add_box(
            Vec3::new(10.0, 1.5, 7.0),
            Vec3::new(2.0, 1.5, 2.0),
            Quat::IDENTITY,
        )
        .unwrap();

    // Multi-level overpass bridge at y = 2.4 m (clear headroom beneath = 2.2 m >= 1.8 m)
    // spanning x in [12..19], z in [13..16], approached by a staircase from x = 9..12
    // (leaving a clean 4 m dry corridor at z in [9..13] north of the central pillar).
    for step in 0..6 {
        let sx = 9.0 + (step as f32) * 0.5 + 0.25;
        let top_y = (step as f32 + 1.0) * 0.4;
        builder
            .add_box(
                Vec3::new(sx, top_y * 0.5, 14.5),
                Vec3::new(0.25, top_y * 0.5, 1.5),
                Quat::IDENTITY,
            )
            .unwrap();
    }
    builder
        .add_box(
            Vec3::new(15.5, 2.3, 14.5),
            Vec3::new(3.5, 0.1, 1.5),
            Quat::IDENTITY,
        )
        .unwrap();

    // Low ceiling overhang at x in [1..5], z in [13..16], underside y = 1.0 m (< agent_height 1.8 m).
    builder
        .add_box(
            Vec3::new(3.0, 1.2, 14.5),
            Vec3::new(2.0, 0.2, 1.5),
            Quat::IDENTITY,
        )
        .unwrap();

    // Expensive mud zone south of the pillar: x in [7..13], z in [0..5], cost_mul = 8.0.
    builder
        .add_area_volume(Vec3::new(7.0, -0.5, 0.0), Vec3::new(13.0, 0.5, 5.0), 2, 8.0)
        .unwrap();

    let mesh = builder
        .build()
        .expect("build multi-level courtyard navmesh");
    assert!(!mesh.is_empty());
    // Every merged polygon stays strictly within MAX_POLY_VERTS and merges cells efficiently.
    for p in mesh.polys() {
        assert!(p.verts.len() >= 3 && p.verts.len() <= MAX_POLY_VERTS);
    }
    assert!(
        mesh.polys().len() < 350,
        "4x4 merging should keep poly count compact, got {}",
        mesh.polys().len()
    );

    // 1. Low-headroom area under the 1.0 m ceiling MUST be non-walkable at ground level.
    let low_ceil = nearest_point(&mesh, Vec3::new(3.0, 0.0, 14.5), 0.3, 0xffff_ffff).unwrap();
    assert!(
        low_ceil.is_none_or(|np| dist_sq_xz(np.pos, Vec3::new(3.0, 0.0, 14.5)) > 0.4),
        "ground beneath 1.0m overhang should be excluded for 1.8m tall agent, got {low_ceil:?}"
    );

    // 2. Pillar interior [8..12] x [5..9] + eroded radius clearance must be excluded at y = 0.
    let in_pillar = nearest_point(&mesh, Vec3::new(10.0, 0.0, 7.0), 0.3, 0xffff_ffff).unwrap();
    assert!(
        in_pillar.is_none_or(|np| dist_sq_xz(np.pos, Vec3::new(10.0, 0.0, 7.0)) > 4.0),
        "pillar interior must not have walkable ground polys, got {in_pillar:?}"
    );

    // 3. Multi-level overpass: ground UNDER the bridge (y=0.0) AND deck ON TOP (y=2.4) both exist!
    let under = nearest_point(&mesh, Vec3::new(15.5, 0.0, 14.5), 0.5, 0xffff_ffff)
        .unwrap()
        .expect("walkable ground under 2.4m bridge");
    let over = nearest_point(&mesh, Vec3::new(15.5, 2.4, 14.5), 0.5, 0xffff_ffff)
        .unwrap()
        .expect("walkable deck on 2.4m bridge");
    assert!((under.pos.y - 0.0).abs() < 0.15, "under={under:?}");
    assert!((over.pos.y - 2.4).abs() < 0.15, "over={over:?}");
    assert_ne!(under.poly, over.poly);

    // 4. Path from courtyard floor (6, 0, 14.5) up the staircase onto the bridge deck (17, 2.4, 14.5).
    let bridge_path = find_path(
        &mesh,
        Vec3::new(6.0, 0.0, 14.5),
        Vec3::new(17.0, 2.4, 14.5),
        &PathQuery::default(),
    )
    .unwrap();
    assert_eq!(bridge_path.status, PathStatus::Complete);
    assert!(
        (bridge_path.waypoints.last().unwrap().y - 2.4).abs() < 0.15,
        "bridge path must climb to y=2.4, got {:?}",
        bridge_path.waypoints
    );

    // 5. Area cost routing: from (4, 0, 4) to (16, 0, 4), going straight cuts through 8x mud;
    //    detouring north of the pillar (z ~ 11) is much cheaper -> A* must avoid the mud!
    let dry_path = find_path(
        &mesh,
        Vec3::new(4.0, 0.0, 4.0),
        Vec3::new(16.0, 0.0, 4.0),
        &PathQuery::default(),
    )
    .unwrap();
    assert_eq!(dry_path.status, PathStatus::Complete);
    let touches_mud = dry_path
        .poly_corridor
        .iter()
        .any(|&pi| mesh.polys()[pi as usize].area_mask == 2);
    assert!(
        !touches_mud,
        "A* should detour north around 8x cost mud zone instead of crossing it"
    );
}

#[test]
fn astar_funnel_string_pulling_raycast_and_surface_clamping() {
    // Build a clean L-shaped corridor of 3 square quads:
    // Q0: [0..4] x [0..4], Q1: [4..8] x [0..4], Q2: [4..8] x [4..8].
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0), // 0
        Vec3::new(0.0, 0.0, 4.0), // 1
        Vec3::new(4.0, 0.0, 4.0), // 2
        Vec3::new(4.0, 0.0, 0.0), // 3
        Vec3::new(8.0, 0.0, 4.0), // 4
        Vec3::new(8.0, 0.0, 0.0), // 5
        Vec3::new(4.0, 0.0, 8.0), // 6
        Vec3::new(8.0, 0.0, 8.0), // 7
    ];
    let polys = vec![
        PolyInput::new(vec![0, 1, 2, 3]), // Q0
        PolyInput::new(vec![3, 2, 4, 5]), // Q1
        PolyInput::new(vec![2, 6, 7, 4]), // Q2
    ];
    let mesh = NavMesh::from_polys(verts, &polys).unwrap();

    // 1. Straight segment across Q0 -> Q1 pulls to exact 2 waypoints [start, goal].
    let straight = find_path(
        &mesh,
        Vec3::new(1.0, 0.0, 2.0),
        Vec3::new(7.0, 0.0, 2.0),
        &PathQuery::default(),
    )
    .unwrap();
    assert_eq!(straight.status, PathStatus::Complete);
    assert_eq!(
        straight.waypoints.len(),
        2,
        "straight funnel path should have exactly 2 points, got {:?}",
        straight.waypoints
    );

    // 2. Around L-corner Q0 -> Q1 -> Q2: exact shortest path bends tightly around vertex 2 = (4, 0, 4)!
    let corner = find_path(
        &mesh,
        Vec3::new(1.0, 0.0, 2.0),
        Vec3::new(6.0, 0.0, 7.0),
        &PathQuery::default(),
    )
    .unwrap();
    assert_eq!(corner.status, PathStatus::Complete);
    assert_eq!(
        corner.waypoints.len(),
        3,
        "L-corner funnel path should have exact [start, corner, goal], got {:?}",
        corner.waypoints
    );
    assert!(
        (corner.waypoints[1] - Vec3::new(4.0, 0.0, 4.0)).length() < 1e-4,
        "expected tight inner corner (4, 0, 4), got {:?}",
        corner.waypoints[1]
    );

    // 3. Navmesh raycast: clear ray across Q0->Q1 vs wall hit exiting Q0 at z=4.
    let start_np = nearest_point(&mesh, Vec3::new(2.0, 0.0, 2.0), 1.0, 0xffff_ffff)
        .unwrap()
        .unwrap();
    let clear = raycast_nav(&mesh, start_np, Vec3::new(6.0, 0.0, 2.0), 0xffff_ffff).unwrap();
    assert!(!clear.hit_wall);
    assert!((clear.toi - 1.0).abs() < 1e-5);
    assert_eq!(clear.poly, 1);

    let wall_hit = raycast_nav(&mesh, start_np, Vec3::new(2.0, 0.0, 6.0), 0xffff_ffff).unwrap();
    assert!(wall_hit.hit_wall);
    assert!((wall_hit.toi - 0.5).abs() < 1e-4);
    assert!((wall_hit.point.z - 4.0).abs() < 1e-4);
    assert!(wall_hit.normal.z > 0.99);

    // 4. move_along_surface pushing diagonally into wall z=4 slides smoothly along +X into Q1!
    let slid = move_along_surface(&mesh, start_np, Vec3::new(5.0, 0.0, 6.0), 0xffff_ffff).unwrap();
    assert!(
        slid.pos.x > 4.2 && slid.pos.z <= 4.001,
        "move_along_surface should slide along wall into Q1, got {slid:?}"
    );
    assert!(mesh.point_in_poly_xz(slid.poly, slid.pos.x, slid.pos.z));

    // 5. Partial path when max_expansions = 1 stops before reaching Q2.
    let partial = find_path(
        &mesh,
        Vec3::new(1.0, 0.0, 2.0),
        Vec3::new(6.0, 0.0, 7.0),
        &PathQuery {
            max_expansions: 1,
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert!(matches!(
        partial.status,
        PathStatus::Partial | PathStatus::Unreachable
    ));
}

#[test]
fn dynamic_obstacles_replanning_and_head_on_crowd_avoidance() {
    let app = nav_app(60);

    // Build an open 20m x 12m arena.
    let mut b = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        agent_radius: 0.0,
        ..NavBuildConfig::default()
    });
    b.add_ground_plane(-10.0, 10.0, -6.0, 6.0, 0.0).unwrap();
    let arena = b.build().unwrap();

    // Part A: Head-on crossing of 2 agents + 4-way crossing (zero deadlock, low overlap, all arrive).
    {
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(arena.clone());

        let starts_goals = [
            (Vec3::new(-6.0, 0.0, 0.0), Vec3::new(6.0, 0.0, 0.0)),
            (Vec3::new(6.0, 0.0, 0.0), Vec3::new(-6.0, 0.0, 0.0)),
            (Vec3::new(0.0, 0.0, -4.5), Vec3::new(0.0, 0.0, 4.5)),
            (Vec3::new(0.0, 0.0, 4.5), Vec3::new(0.0, 0.0, -4.5)),
        ];
        for (start, goal) in starts_goals {
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(start));
            sim.world.insert(
                e,
                NavAgent::new(0.4, 4.5)
                    .with_target(goal)
                    .with_arrival_tolerance(0.3),
            );
        }

        let mut worst_overlap = 0.0_f32;
        for _ in 0..300 {
            sim.step().unwrap();
            let tel = sim.world.try_resource::<NavTelemetry>().unwrap();
            if tel.max_agent_overlap > worst_overlap {
                worst_overlap = tel.max_agent_overlap;
            }
        }

        assert!(
            run_assertion(&app, "nav::all_arrived", &sim, json!({})).unwrap()["pass"]
                .as_bool()
                .unwrap(),
            "all 4 head-on crossing agents must arrive cleanly without deadlocking"
        );
        assert!(
            run_assertion(&app, "nav::no_overlap", &sim, json!({ "max": 0.05 })).unwrap()["pass"]
                .as_bool()
                .unwrap(),
            "final overlap should be near zero"
        );
        assert!(
            run_assertion(&app, "nav::on_navmesh", &sim, json!({ "max_dist": 0.05 })).unwrap()["pass"]
                .as_bool()
                .unwrap(),
            "all agents must remain strictly on the navmesh"
        );
        assert!(
            worst_overlap < 0.20,
            "head-on 4-way crossing peak overlap stayed small, got {worst_overlap}"
        );
    }

    // Part B: Dynamic rotated box obstacle dropped across corridor triggers automatic replan & detour.
    {
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(arena);

        let agent = sim.world.spawn();
        sim.world.insert(
            agent,
            Transform::from_translation(Vec3::new(-7.0, 0.0, 0.0)),
        );
        sim.world.insert(
            agent,
            NavAgent::new(0.4, 5.0)
                .with_target(Vec3::new(7.0, 0.0, 0.0))
                .with_arrival_tolerance(0.3),
        );

        sim.steps(10).unwrap();

        // Spawn a rotated box barricade dead-center blocking the straight line.
        let obs = sim.world.spawn();
        sim.world.insert(
            obs,
            Transform {
                translation: Vec3::new(0.0, 0.5, 0.0),
                rotation: quat_from_rotation_y(0.35),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(obs, NavObstacle::cuboid(0.8, 1.5, 2.2));

        let mut saw_repath = false;
        let obs_fp = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.5, 0.0),
            quat_from_rotation_y(0.35),
            ObstacleShape::Box,
            Vec3::new(0.8, 1.5, 2.2),
            true,
        );
        for _ in 0..320 {
            sim.step().unwrap();
            let evs = sim.world.try_events::<NavEvent>().unwrap();
            for ev in evs.iter_window() {
                if ev.agent == agent && ev.kind == NavEventKind::Repathed {
                    saw_repath = true;
                }
            }
            let pos = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(agent)
                .unwrap()
                .translation;
            if let Some((_, pen)) = obs_fp.push_out_xz(pos, 0.4) {
                assert!(
                    pen < 0.05,
                    "agent penetrated dynamic rotated box obstacle by {pen} at {pos:?}"
                );
            }
        }
        assert!(
            saw_repath,
            "spawning a blocking dynamic obstacle must automatically trigger NavEventKind::Repathed"
        );
        assert!(
            run_assertion(&app, "nav::all_arrived", &sim, json!({})).unwrap()["pass"]
                .as_bool()
                .unwrap(),
            "agent must detour around dynamic rotated box obstacle and arrive"
        );
    }
}

#[test]
fn steering_only_mode_budgeted_repath_pause_and_snapshot_parity() {
    let app = nav_app(60);
    let mut b = NavMeshBuilder::new(NavBuildConfig::default());
    b.add_ground_plane(-10.0, 10.0, -10.0, 10.0, 0.0).unwrap();
    let mesh = b.build().unwrap();

    // 1. integrate_transforms = false computes velocity without touching Transform::translation.
    {
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .integrate_transforms = false;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());

        let e = sim.world.spawn();
        let start = Vec3::new(-4.0, 0.0, 0.0);
        sim.world.insert(e, Transform::from_translation(start));
        sim.world.insert(
            e,
            NavAgent::new(0.4, 5.0).with_target(Vec3::new(4.0, 0.0, 0.0)),
        );
        sim.steps(5).unwrap();

        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let ag = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(
            pos, start,
            "integrate_transforms=false must not move Transform"
        );
        assert!(
            ag.velocity.x > 0.5,
            "integrate_transforms=false must still compute positive steered velocity, got {:?}",
            ag.velocity
        );
    }

    // 2. Budgeted max_repaths_per_tick = 1 spreads 3 agent plans across 3 ticks canonically.
    {
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_repaths_per_tick = 1;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());

        for i in 0..3 {
            let e = sim.world.spawn();
            sim.world.insert(
                e,
                Transform::from_translation(Vec3::new(-5.0, 0.0, (i as f32) * 2.0 - 2.0)),
            );
            sim.world.insert(
                e,
                NavAgent::new(0.4, 4.0).with_target(Vec3::new(5.0, 0.0, (i as f32) * 2.0 - 2.0)),
            );
        }

        sim.step().unwrap();
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .paths_computed,
            1
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .paths_computed,
            2
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .paths_computed,
            3
        );
    }

    // 3. Mid-run snapshot / restore (including opaque nav::mesh) is bit-exact against uninterrupted run.
    let setup = |s: &mut Sim| {
        s.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());
        let a = s.world.spawn();
        s.world
            .insert(a, Transform::from_translation(Vec3::new(-6.0, 0.0, -3.0)));
        s.world.insert(
            a,
            NavAgent::new(0.4, 4.5).with_target(Vec3::new(6.0, 0.0, 3.0)),
        );
        let o = s.world.spawn();
        s.world
            .insert(o, Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)));
        s.world.insert(o, NavObstacle::cylinder(1.2, 1.5));
    };

    let mut full = default_sim(&app);
    setup(&mut full);
    full.steps(120).unwrap();

    let mut split = default_sim(&app);
    setup(&mut split);
    split.steps(50).unwrap();
    let snap = split.snapshot();
    let mut restored = default_sim(&app);
    restored.restore(&snap).unwrap();
    assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
    restored.steps(70).unwrap();
    assert_eq!(
        restored.hash().unwrap(),
        full.hash().unwrap(),
        "mid-run snapshot/restore with opaque NavMesh must match uninterrupted run bit-for-bit"
    );

    // 4. Paused tick (Time::paused = true -> dt = 0.0) preserves agent pose, timers, and telemetry.
    let mut paused = default_sim(&app);
    setup(&mut paused);
    paused.steps(5).unwrap();
    let agent_ent = paused
        .world
        .try_column::<NavAgent>()
        .unwrap()
        .iter()
        .next()
        .unwrap()
        .0;
    let xf_before = paused
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(agent_ent)
        .unwrap()
        .clone();
    let ag_before = paused
        .world
        .try_column::<NavAgent>()
        .unwrap()
        .get(agent_ent)
        .unwrap()
        .clone();
    let tel_before = paused.world.try_resource::<NavTelemetry>().unwrap().clone();
    paused.world.try_resource_mut::<Time>().unwrap().paused = true;
    paused.steps(10).unwrap();
    assert_eq!(
        *paused.world.try_resource::<NavTelemetry>().unwrap(),
        tel_before
    );
    assert_eq!(
        *paused
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(agent_ent)
            .unwrap(),
        xf_before
    );
    assert_eq!(
        *paused
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(agent_ent)
            .unwrap(),
        ag_before
    );
    // Unpause -> resumes cleanly.
    paused.world.try_resource_mut::<Time>().unwrap().paused = false;
    paused.steps(5).unwrap();
    assert_eq!(
        paused.world.try_resource::<NavTelemetry>().unwrap().steps,
        tel_before.steps + 5
    );
}

#[test]
fn invalid_nav_inputs_fail_loudly_with_e_nav_and_strict_assertions() {
    let app = nav_app(60);

    // 1. Missing Transform on NavAgent fails with E-NAV even when paused (dt == 0.0).
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<Time>().unwrap().paused = true;
        let e = s.world.spawn();
        s.world.insert(e, NavAgent::default());
        let err = s.step().unwrap_err();
        assert_eq!(err.code, "E-NAV");
    }

    // 2. Non-unit Transform::scale on NavAgent / NavObstacle fails with E-NAV.
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(
            e,
            Transform {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::new(2.0, 1.0, 1.0),
            },
        );
        s.world.insert(e, NavObstacle::cylinder(0.5, 1.0));
        assert_eq!(s.step().unwrap_err().code, "E-NAV");
    }

    // 3. Zero-length quaternion on NavAgent fails with E-NAV.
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
        s.world.insert(e, NavAgent::default());
        assert_eq!(s.step().unwrap_err().code, "E-NAV");
    }

    // 4. NaN target on NavAgent fails with E-NAV.
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(Vec3::ZERO));
        let mut ag = NavAgent::default();
        ag.set_target(Vec3::new(f32::NAN, 0.0, 0.0));
        s.world.insert(e, ag);
        assert_eq!(s.step().unwrap_err().code, "E-NAV");
    }

    // 5. Out-of-range NavConfig fails with E-NAV and reflect! catches E-RANGE.
    {
        let mut cfg = NavConfig::default();
        assert_eq!(
            cfg.set("max_repaths_per_tick", &json!(0)).unwrap_err().code,
            "E-RANGE"
        );
        let mut s = default_sim(&app);
        s.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_repaths_per_tick = 0;
        assert_eq!(s.step().unwrap_err().code, "E-NAV");
    }

    // 6. Grid budget exceeded in NavMeshBuilder fails loudly with E-NAV (no OOM).
    {
        let mut b = NavMeshBuilder::new(NavBuildConfig {
            cell_size: 0.1,
            max_cells: 100,
            ..NavBuildConfig::default()
        });
        b.add_ground_plane(0.0, 50.0, 0.0, 50.0, 0.0).unwrap();
        assert_eq!(b.build().unwrap_err().code, "E-NAV");
    }

    // 7. Strict assertions fail on 0 steps, 0 actors, unknown params, and bad thresholds.
    {
        let s = default_sim(&app);
        assert!(
            !run_assertion(&app, "nav::all_arrived", &s, json!({})).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert!(
            !run_assertion(&app, "nav::no_overlap", &s, json!({ "max": 0.1 })).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert!(
            !run_assertion(&app, "nav::on_navmesh", &s, json!({ "max_dist": 0.1 })).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert_eq!(
            run_assertion(&app, "nav::all_arrived", &s, json!({ "bogus": 1 }))
                .unwrap_err()
                .code,
            "E-PATH"
        );
        assert_eq!(
            run_assertion(&app, "nav::no_overlap", &s, json!({ "max": -1.0 }))
                .unwrap_err()
                .code,
            "E-PATH"
        );
        assert_eq!(
            run_assertion(&app, "nav::on_navmesh", &s, json!({ "max_dist": -0.5 }))
                .unwrap_err()
                .code,
            "E-PATH"
        );
    }

    // 8. Query functions reject NaN inputs cleanly with E-NAV.
    let empty = NavMesh::empty();
    assert_eq!(
        nearest_point(&empty, Vec3::new(f32::NAN, 0.0, 0.0), 1.0, 1)
            .unwrap_err()
            .code,
        "E-NAV"
    );
    assert_eq!(
        find_path(
            &empty,
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::ZERO,
            &PathQuery::default()
        )
        .unwrap_err()
        .code,
        "E-NAV"
    );
}

#[test]
fn p0_1_spatial_grid_dos_and_hybrid_scale_mesh() {
    // 1. 2,000 world-spanning overlapping triangles (would blow up naive grid to >100M refs).
    let mut verts = Vec::with_capacity(2_000 * 3);
    let mut tris = Vec::with_capacity(2_000);
    for i in 0..2_000u32 {
        let base = i * 3;
        let off = (i as f32) * 0.05;
        verts.push(Vec3::new(-10_000.0 + off, 0.0, -10_000.0));
        verts.push(Vec3::new(-10_000.0 + off, 0.0, 10_000.0));
        verts.push(Vec3::new(10_000.0, 0.0, -10_000.0 + off));
        tris.push([base, base + 1, base + 2]);
    }
    let mesh = NavMesh::from_triangles(verts, &tris).expect("build world-spanning mesh");
    let bytes = mesh.to_bytes();
    let rt = NavMesh::from_bytes(&bytes).expect("decode world-spanning mesh without OOM");
    assert_eq!(rt.polys().len(), 2_000);
    let np = nearest_point(&rt, Vec3::new(0.0, 0.0, 0.0), 1.0, 0xffff_ffff)
        .unwrap()
        .expect("snap on world-spanning mesh");
    assert!(np.dist_sq < 1e-4);

    // 2. Hybrid mesh: 1 huge quad (routed to overflow) + 500 tiny 1m quads (indexed in grid).
    let mut h_verts = vec![
        Vec3::new(-5_000.0, 0.0, -5_000.0),
        Vec3::new(-5_000.0, 0.0, 5_000.0),
        Vec3::new(5_000.0, 0.0, 5_000.0),
        Vec3::new(5_000.0, 0.0, -5_000.0),
    ];
    let mut h_polys = vec![PolyInput::new(vec![0, 1, 2, 3])];
    for i in 0..500u32 {
        let x = (i as f32) * 2.0;
        let base = h_verts.len() as u32;
        h_verts.push(Vec3::new(x, 3.0, 0.0));
        h_verts.push(Vec3::new(x, 3.0, 1.0));
        h_verts.push(Vec3::new(x + 1.0, 3.0, 1.0));
        h_verts.push(Vec3::new(x + 1.0, 3.0, 0.0));
        h_polys.push(PolyInput::new(vec![base, base + 1, base + 2, base + 3]));
    }
    let hybrid = NavMesh::from_polys(h_verts, &h_polys).expect("build hybrid scale mesh");
    let on_huge = nearest_point(&hybrid, Vec3::new(-4_000.0, 0.0, -4_000.0), 0.5, 1)
        .unwrap()
        .expect("snap on overflow huge quad");
    assert_eq!(on_huge.poly, 0);
    let on_tiny = nearest_point(&hybrid, Vec3::new(500.5, 3.0, 0.5), 0.5, 1)
        .unwrap()
        .expect("snap on indexed tiny quad");
    assert_eq!(on_tiny.poly, 251);
}

#[test]
fn p0_2_adversarial_polygon_winding_and_portal_validation() {
    // 1. Duplicate vertex index in polygon rejected with E-NAV.
    let v_dup = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 0.0),
    ];
    assert_eq!(
        NavMesh::from_polys(v_dup.clone(), &[PolyInput::new(vec![0, 1, 2, 1, 3])])
            .unwrap_err()
            .code,
        "E-NAV"
    );

    // 2. 720-degree double-wound 5-point pentagram (every local consecutive cross product
    //    is strictly positive in CCW order, yet total exterior turn is 4*PI != 2*PI).
    let mut star_verts = Vec::with_capacity(5);
    for k in 0..5 {
        // Step by 2*2*PI/5 = 144 deg clockwise-in-standard-trig -> CCW from +Y (`+Z -> +X`).
        let ang = (k as f32) * (4.0 * std::f32::consts::PI / 5.0);
        star_verts.push(Vec3::new(
            scrim_math::dmath::sin(ang) * 4.0,
            0.0,
            scrim_math::dmath::cos(ang) * 4.0,
        ));
    }
    assert_eq!(
        NavMesh::from_polys(star_verts, &[PolyInput::new(vec![0, 1, 2, 3, 4])])
            .unwrap_err()
            .code,
        "E-NAV"
    );

    // 3. -0.0 vertex canonicalization produces identical snapshot bytes to +0.0.
    let mut v_neg_zero = v_dup.clone();
    v_neg_zero[0] = Vec3::new(-0.0, -0.0, -0.0);
    let m_pos = NavMesh::from_polys(v_dup, &[PolyInput::new(vec![0, 1, 2, 3])]).unwrap();
    let m_neg = NavMesh::from_polys(v_neg_zero, &[PolyInput::new(vec![0, 1, 2, 3])]).unwrap();
    assert_eq!(m_pos.to_bytes(), m_neg.to_bytes());

    // 4. Crafted binary snapshot with teleporting symmetric neighbor link between two distant quads
    //    (shared XZ endpoints do NOT match) must fail loudly with E-SNAPSHOT.
    let distant_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(50.0, 0.0, 0.0),
        Vec3::new(50.0, 0.0, 4.0),
        Vec3::new(54.0, 0.0, 4.0),
        Vec3::new(54.0, 0.0, 0.0),
    ];
    let clean = NavMesh::from_polys(
        distant_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![4, 5, 6, 7]),
        ],
    )
    .unwrap();
    let mut forged = clean.to_bytes();
    // Locate the two neighbor arrays (4x u32::MAX each) and forge symmetric 0 <-> 1 links.
    // Header: 4 (magic) + 4 (ver) + 8 (mesh_ver) + 4 (vcount=8) + 4 (pcount=2) = 24
    // Verts: 8 * 12 = 96 -> poly 0 starts at byte 120.
    // Poly 0: 1 (n=4) + 4 (mask) + 4 (cost) + 16 (verts) = 25 bytes -> neighbors at 145..161.
    // Poly 1 starts at 161: +25 = 186 -> neighbors at 186..202.
    assert_eq!(
        u32::from_le_bytes(forged[145..149].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(
        u32::from_le_bytes(forged[186..190].try_into().unwrap()),
        u32::MAX
    );
    forged[145..149].copy_from_slice(&1u32.to_le_bytes());
    forged[186..190].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        NavMesh::from_bytes(&forged).unwrap_err().code,
        "E-SNAPSHOT",
        "forged non-adjacent teleporting portal link must be rejected"
    );

    // 5. Crafted binary snapshot with duplicate neighbor links (two edges of poly 0 pointing to poly 1,
    //    while only one edge of poly 1 points back) must fail loudly with E-SNAPSHOT.
    let adj_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(8.0, 0.0, 4.0),
        Vec3::new(8.0, 0.0, 0.0),
    ];
    let adj = NavMesh::from_polys(
        adj_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    let mut dup_nb = adj.to_bytes();
    // Verts: 6 * 12 = 72 -> poly 0 starts at 24 + 72 = 96; n(1) + verts(16) -> neighbors at 113..129.
    // Edge 2 is already Some(1); corrupt edge 0 (bytes 113..117) to also point to 1.
    assert_eq!(
        u32::from_le_bytes(dup_nb[113..117].try_into().unwrap()),
        u32::MAX
    );
    dup_nb[113..117].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        NavMesh::from_bytes(&dup_nb).unwrap_err().code,
        "E-SNAPSHOT",
        "duplicate non-bijective portal link must be rejected"
    );
}

#[test]
fn p0_3_exact_obstacle_portal_union_and_same_poly_blocking() {
    // 1. Same-polygon full-width blocking wall returns Unreachable.
    let single_quad = NavMesh::from_polys(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 20.0),
            Vec3::new(20.0, 0.0, 20.0),
            Vec3::new(20.0, 0.0, 0.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();
    let full_wall = ObstacleFootprint::from_pose(
        Vec3::new(10.0, 0.5, 10.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 1.5, 12.0),
        true,
    );
    let blocked = find_path(
        &single_quad,
        Vec3::new(2.0, 0.0, 10.0),
        Vec3::new(18.0, 0.0, 10.0),
        &PathQuery {
            obstacles: &[full_wall],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(
        blocked.status,
        PathStatus::Unreachable,
        "full-width blocking wall bisecting single quad must be Unreachable"
    );

    // 2. Same-polygon small pillar produces a clean interior detour waypoint clear of pillar.
    let small_pillar = ObstacleFootprint::from_pose(
        Vec3::new(10.0, 0.5, 10.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1.0, 1.5, 1.0),
        true,
    );
    let detour = find_path(
        &single_quad,
        Vec3::new(2.0, 0.0, 10.0),
        Vec3::new(18.0, 0.0, 10.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[small_pillar],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(detour.status, PathStatus::Complete);
    assert!(
        detour.waypoints.len() >= 3,
        "detour around same-poly pillar must include corner waypoint(s), got {:?}",
        detour.waypoints
    );
    for seg in detour.waypoints.windows(2) {
        assert!(
            small_pillar
                .blocked_interval_on_segment(seg[0], seg[1], 0.4)
                .is_none(),
            "detour segment {:?} -> {:?} must clear pillar",
            seg[0],
            seg[1]
        );
    }

    // 3. 10m wide portal with centered 2.2m radius cylinder (agent_radius = 0.4) is PASSABLE
    //    (leaves 2.4m clear on each side!) and funnel routes through the clear gap.
    let two_10m = NavMesh::from_polys(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(10.0, 0.0, 10.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(20.0, 0.0, 10.0),
            Vec3::new(20.0, 0.0, 0.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    let center_cyl = ObstacleFootprint::from_pose(
        Vec3::new(10.0, 0.5, 5.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.2, 1.5, 2.2),
        true,
    );
    let pass_wide = find_path(
        &two_10m,
        Vec3::new(2.0, 0.0, 5.0),
        Vec3::new(18.0, 0.0, 5.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[center_cyl],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(
        pass_wide.status,
        PathStatus::Complete,
        "10m portal with 2.2m center cylinder must remain passable"
    );
    // Funnel must route around the cylinder through the open gap rather than through x=10, z=5.
    assert!(
        pass_wide.waypoints.len() >= 3,
        "funnel should bend through the open sub-portal, got {:?}",
        pass_wide.waypoints
    );

    // 4. 20m wide portal sealed by TWO adjacent 10m wide boxes -> union covers [0, 1] -> Unreachable!
    let two_20m = NavMesh::from_polys(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 20.0),
            Vec3::new(10.0, 0.0, 20.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(20.0, 0.0, 20.0),
            Vec3::new(20.0, 0.0, 0.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    let box_south = ObstacleFootprint::from_pose(
        Vec3::new(10.0, 0.5, 5.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.8, 1.5, 5.0),
        true,
    );
    let box_north = ObstacleFootprint::from_pose(
        Vec3::new(10.0, 0.5, 15.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.8, 1.5, 5.0),
        true,
    );
    let sealed = find_path(
        &two_20m,
        Vec3::new(2.0, 0.0, 10.0),
        Vec3::new(18.0, 0.0, 10.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[box_south, box_north],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(
        sealed.status,
        PathStatus::Unreachable,
        "two adjacent 10m boxes sealing a 20m portal must return Unreachable"
    );

    // 5. Same boxes with blocks_path = false do NOT block A*.
    let mut non_blocking_s = box_south;
    let mut non_blocking_n = box_north;
    non_blocking_s.blocks_path = false;
    non_blocking_n.blocks_path = false;
    let pass_nb = find_path(
        &two_20m,
        Vec3::new(2.0, 0.0, 10.0),
        Vec3::new(18.0, 0.0, 10.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[non_blocking_s, non_blocking_n],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(pass_nb.status, PathStatus::Complete);
}

#[test]
fn p0_4_island_chasm_obstacle_pushout_never_teleports() {
    // Two disconnected 4m x 4m islands separated by a 1.5m chasm (x in [4.0, 5.5]).
    let islands = NavMesh::from_polys(
        vec![
            // Island A: x in [0..4], z in [0..4]
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 0.0),
            // Island B: x in [5.5..9.5], z in [0..4]
            Vec3::new(5.5, 0.0, 0.0),
            Vec3::new(5.5, 0.0, 4.0),
            Vec3::new(9.5, 0.0, 4.0),
            Vec3::new(9.5, 0.0, 0.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![4, 5, 6, 7]),
        ],
    )
    .unwrap();

    let app = nav_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(islands);

    // Agent stands near Island A's eastern chasm edge (x = 3.5).
    let agent = sim.world.spawn();
    sim.world
        .insert(agent, Transform::from_translation(Vec3::new(3.5, 0.0, 2.0)));
    sim.world.insert(
        agent,
        NavAgent::new(0.4, 3.0).with_target(Vec3::new(3.8, 0.0, 2.0)),
    );

    // Dynamic cylinder centered at x = 2.6 with radius 2.5 strongly pushes the agent +X
    // (past x = 5.5 if push-out were applied raw + nearest_point!).
    let obs = sim.world.spawn();
    sim.world
        .insert(obs, Transform::from_translation(Vec3::new(2.6, 0.5, 2.0)));
    sim.world.insert(obs, NavObstacle::cylinder(2.5, 1.5));

    for _ in 0..30 {
        sim.step().unwrap();
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(agent)
            .unwrap()
            .translation;
        assert!(
            pos.x <= 4.001,
            "obstacle push-out teleported agent off Island A across chasm to {pos:?}"
        );
    }
}

#[test]
fn p1_1_deque_funnel_long_curved_corridor_no_wall_shortcuts() {
    // Construct a 16-quad 270-degree curved C-corridor (inner radius 6m, outer radius 10m).
    let segs = 16usize;
    let mut verts = Vec::with_capacity((segs + 1) * 2);
    for i in 0..=segs {
        let ang = (i as f32) * (1.5 * std::f32::consts::PI / (segs as f32));
        let cx = scrim_math::dmath::cos(ang);
        let cz = scrim_math::dmath::sin(ang);
        verts.push(Vec3::new(cx * 6.0, 0.0, cz * 6.0)); // inner: 2*i
        verts.push(Vec3::new(cx * 10.0, 0.0, cz * 10.0)); // outer: 2*i + 1
    }
    let mut polys = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = (2 * i) as u32;
        let b = (2 * i + 1) as u32;
        let c = (2 * i + 3) as u32;
        let d = (2 * i + 2) as u32;
        // Verify CCW from +Y: inner_i -> inner_{i+1} -> outer_{i+1} -> outer_i.
        polys.push(PolyInput::new(vec![a, d, c, b]));
    }
    let mesh = NavMesh::from_polys(verts, &polys).expect("build 16-quad curved corridor");

    let start = Vec3::new(8.0, 0.0, 0.3);
    let end = Vec3::new(-0.3, 0.0, -8.0);
    let path = find_path(&mesh, start, end, &PathQuery::default()).unwrap();
    assert_eq!(path.status, PathStatus::Complete);
    assert!(
        path.waypoints.len() >= 10,
        "curved 270-degree corridor must follow inner curve tightly, got {} waypoints: {:?}",
        path.waypoints.len(),
        path.waypoints
    );

    // Every interpolated sample along every consecutive waypoint segment must stay ON the corridor.
    for seg in path.waypoints.windows(2) {
        for s in 0..=10 {
            let t = (s as f32) * 0.1;
            let p = seg[0] + (seg[1] - seg[0]) * t;
            let np = nearest_point(&mesh, p, 0.5, 0xffff_ffff)
                .unwrap()
                .expect("point on corridor");
            assert!(
                np.dist_sq < 1e-3,
                "funnel segment {:?} -> {:?} cut outside curved corridor at {p:?} (dist_sq={})",
                seg[0],
                seg[1],
                np.dist_sq
            );
        }
    }
}

#[test]
fn p1_2_partial_path_frontier_on_low_and_high_cost_meshes() {
    let build_chain = |cost_mul: f32| {
        let mut verts = Vec::new();
        let mut polys = Vec::new();
        for i in 0..=12usize {
            let x = (i as f32) * 2.0;
            verts.push(Vec3::new(x, 0.0, 0.0));
            verts.push(Vec3::new(x, 0.0, 2.0));
        }
        for i in 0..12usize {
            let a = (2 * i) as u32;
            let b = (2 * i + 1) as u32;
            let c = (2 * i + 3) as u32;
            let d = (2 * i + 2) as u32;
            polys.push(PolyInput::new(vec![a, b, c, d]).with_area(1, cost_mul));
        }
        NavMesh::from_polys(verts, &polys).unwrap()
    };

    for cost_mul in [0.2_f32, 5.0_f32] {
        let mesh = build_chain(cost_mul);
        let res = find_path(
            &mesh,
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(23.0, 0.0, 1.0),
            &PathQuery {
                max_expansions: 4,
                ..PathQuery::default()
            },
        )
        .unwrap();
        assert_eq!(
            res.status,
            PathStatus::Partial,
            "cost_mul={cost_mul} must return Partial on expansion cap"
        );
        assert!(
            res.poly_corridor.len() >= 3,
            "cost_mul={cost_mul} partial corridor should advance toward goal, got {:?}",
            res.poly_corridor
        );

        // Even max_expansions == 1 returns Partial (never misleadingly Unreachable).
        let cap1 = find_path(
            &mesh,
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(23.0, 0.0, 1.0),
            &PathQuery {
                max_expansions: 1,
                ..PathQuery::default()
            },
        )
        .unwrap();
        assert_eq!(cap1.status, PathStatus::Partial);
    }
}

#[test]
fn p1_3_builder_large_coords_and_boundary_clamp() {
    // 1. Ground plane touching MAX_NAV_COORD with coarse cell_size = 10.0 builds without error.
    let mut b1 = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 10.0,
        agent_radius: 0.0,
        ..NavBuildConfig::default()
    });
    b1.add_ground_plane(99_995.0, 100_000.0, 99_995.0, 100_000.0, 0.0)
        .unwrap();
    let m1 = b1.build().expect("build near MAX_NAV_COORD boundary");
    assert!(!m1.is_empty());
    for &v in m1.vertices() {
        assert!(
            v.x.abs() <= MAX_NAV_COORD && v.y.abs() <= MAX_NAV_COORD && v.z.abs() <= MAX_NAV_COORD
        );
    }

    // 2. Thin vertical wall triangle right at x = 10_000.0 is still captured (eps > 0.5 ULP).
    let mut b2 = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        agent_radius: 0.0,
        ..NavBuildConfig::default()
    });
    b2.add_ground_plane(9_995.0, 10_005.0, 9_995.0, 10_005.0, 0.0)
        .unwrap();
    // Solid thin vertical wall bisecting x = 10_000.0 from z = 9995..10005, y = 0..3.
    b2.add_triangle(
        Vec3::new(10_000.0, 0.0, 9_995.0),
        Vec3::new(10_000.0, 3.0, 9_995.0),
        Vec3::new(10_000.0, 3.0, 10_005.0),
    )
    .unwrap();
    b2.add_triangle(
        Vec3::new(10_000.0, 0.0, 9_995.0),
        Vec3::new(10_000.0, 3.0, 10_005.0),
        Vec3::new(10_000.0, 0.0, 10_005.0),
    )
    .unwrap();
    let m2 = b2.build().expect("build large-coord thin wall mesh");
    let across = find_path(
        &m2,
        Vec3::new(9_997.0, 0.0, 10_000.0),
        Vec3::new(10_003.0, 0.0, 10_000.0),
        &PathQuery::default(),
    )
    .unwrap();
    assert_eq!(
        across.status,
        PathStatus::Unreachable,
        "thin vertical wall at x=10000 must block crossing instead of vanishing below ULP"
    );

    // 3. Overflowing quaternion norm in add_box rejected with E-NAV.
    let mut b3 = NavMeshBuilder::new(NavBuildConfig::default());
    assert_eq!(
        b3.add_box(
            Vec3::ZERO,
            Vec3::ONE,
            Quat::from_xyzw(1e25, 1e25, 1e25, 1e25)
        )
        .unwrap_err()
        .code,
        "E-NAV"
    );
}

#[test]
fn p1_4_raycast_grazing_masked_start_and_coord_clamp() {
    let quad = NavMesh::from_polys(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 0.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3]).with_area(2, 1.0)],
    )
    .unwrap();

    // 1. Out-of-bounds start.poly with zero displacement must return Err(E-NAV), never panic.
    let bad_pt = NavPoint {
        pos: Vec3::new(2.0, 0.0, 2.0),
        poly: 99,
        dist_sq: 0.0,
    };
    assert_eq!(
        move_along_surface(&quad, bad_pt, bad_pt.pos, 0xffff_ffff)
            .unwrap_err()
            .code,
        "E-NAV"
    );

    // 2. Masked start.poly fails raycast immediately at toi=0 and halts move_along_surface.
    let valid_pt = NavPoint {
        pos: Vec3::new(2.0, 0.0, 2.0),
        poly: 0,
        dist_sq: 0.0,
    };
    let masked_ray = raycast_nav(&quad, valid_pt, Vec3::new(3.0, 0.0, 2.0), 1).unwrap();
    assert!(masked_ray.hit_wall && masked_ray.toi == 0.0);
    let masked_move = move_along_surface(&quad, valid_pt, Vec3::new(3.0, 0.0, 2.0), 1).unwrap();
    assert_eq!(masked_move.pos, valid_pt.pos);

    // 3. Grazing ray starting slightly outside z=4 wall aiming nearly parallel outward must NOT tunnel.
    let grazing_start = NavPoint {
        pos: Vec3::new(2.0, 0.0, 4.0005),
        poly: 0,
        dist_sq: 0.0,
    };
    let grazing_hit = raycast_nav(
        &quad,
        grazing_start,
        Vec3::new(10.0, 0.0, 4.05),
        0xffff_ffff,
    )
    .unwrap();
    assert!(
        grazing_hit.hit_wall && grazing_hit.toi <= 1e-4,
        "grazing ray must stop at wall immediately instead of tunneling, got {grazing_hit:?}"
    );

    // 4. Sliding along a wall right at MAX_NAV_COORD stays strictly in bounds.
    let edge_quad = NavMesh::from_polys(
        vec![
            Vec3::new(99_996.0, 0.0, 0.0),
            Vec3::new(99_996.0, 0.0, 4.0),
            Vec3::new(100_000.0, 0.0, 4.0),
            Vec3::new(100_000.0, 0.0, 0.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();
    let edge_start = nearest_point(&edge_quad, Vec3::new(99_999.0, 0.0, 2.0), 1.0, 1)
        .unwrap()
        .unwrap();
    let edge_moved = move_along_surface(
        &edge_quad,
        edge_start,
        Vec3::new(100_000.0, 0.0, 4.0),
        0xffff_ffff,
    )
    .unwrap();
    assert!(edge_moved.pos.x <= MAX_NAV_COORD && edge_moved.pos.z <= 4.001);
}

#[test]
fn p1_5_6_7_8_multilevel_arrival_round_robin_blocked_and_peak_overlap() {
    // --- P1-5: Ground agent directly under a y=2.0m bridge deck target must NOT falsely arrive ---
    {
        let mut b = NavMeshBuilder::new(NavBuildConfig {
            cell_size: 0.5,
            cell_height: 0.1,
            agent_radius: 0.4,
            agent_height: 1.8,
            max_climb: 0.45,
            max_slope_deg: 45.0,
            max_cells: 65_536,
        });
        b.add_ground_plane(0.0, 20.0, 10.0, 18.0, 0.0).unwrap();
        for step in 0..5 {
            let sx = 9.0 + (step as f32) * 0.5 + 0.25;
            let top_y = (step as f32 + 1.0) * 0.4;
            b.add_box(
                Vec3::new(sx, top_y * 0.5, 14.5),
                Vec3::new(0.25, top_y * 0.5, 1.5),
                Quat::IDENTITY,
            )
            .unwrap();
        }
        b.add_box(
            Vec3::new(15.0, 1.9, 14.5),
            Vec3::new(3.5, 0.1, 1.5),
            Quat::IDENTITY,
        )
        .unwrap();
        let mesh = b.build().unwrap();

        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_vertical_snap = 2.5;
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);

        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(15.0, 0.0, 14.5)));
        sim.world.insert(
            a,
            NavAgent::new(0.4, 5.0)
                .with_target(Vec3::new(15.0, 2.0, 14.5))
                .with_arrival_tolerance(0.3),
        );

        sim.step().unwrap();
        let status_tick1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(a)
            .unwrap()
            .status;
        assert_ne!(
            status_tick1,
            NavAgentStatus::Arrived,
            "agent at y=0 must NOT falsely mark Arrived for y=2.0 bridge target directly overhead"
        );

        sim.steps(360).unwrap();
        let final_pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(a)
            .unwrap()
            .translation;
        let final_ag = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(a)
            .unwrap()
            .clone();
        assert_eq!(
            final_ag.status,
            NavAgentStatus::Arrived,
            "agent did not arrive on bridge: final_pos={final_pos:?}, wp_idx={}, path={:?}",
            final_ag.waypoint_index,
            final_ag.path
        );
        assert!(
            (final_pos.y - 2.0).abs() < 0.35,
            "agent must climb onto y=2.0 bridge deck, ended at {final_pos:?}"
        );
    }

    // --- P1-6: Fair round-robin repathing (no starvation) & Blocked event de-duplication ---
    {
        let mut b = NavMeshBuilder::new(NavBuildConfig {
            cell_size: 1.0,
            agent_radius: 0.0,
            ..NavBuildConfig::default()
        });
        b.add_ground_plane(0.0, 20.0, 0.0, 20.0, 0.0).unwrap();
        let mesh = b.build().unwrap();

        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_repaths_per_tick = 1;
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);

        let mut ents = Vec::new();
        for i in 0..6 {
            let e = sim.world.spawn();
            sim.world.insert(
                e,
                Transform::from_translation(Vec3::new(2.0, 0.0, 2.0 + (i as f32) * 2.5)),
            );
            let mut ag =
                NavAgent::new(0.4, 3.0).with_target(Vec3::new(18.0, 0.0, 2.0 + (i as f32) * 2.5));
            ag.repath_interval = 0.01; // Every tick periodic repath would starve agent #5 without round-robin!
            sim.world.insert(e, ag);
            ents.push(e);
        }

        sim.steps(6).unwrap();
        for (i, &e) in ents.iter().enumerate() {
            let ag = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            assert_eq!(
                ag.status,
                NavAgentStatus::Moving,
                "agent {i} was starved under max_repaths_per_tick=1"
            );
        }
    }

    // --- P1-7: Off-mesh target & obstacle-occluded target transition cleanly to Blocked ---
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, 0.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();

        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);

        // Agent 1: off-mesh target 5m past the eastern edge.
        let a_off = sim.world.spawn();
        sim.world
            .insert(a_off, Transform::from_translation(Vec3::new(6.0, 0.0, 2.5)));
        let mut ag1 = NavAgent::new(0.4, 5.0).with_target(Vec3::new(15.0, 0.0, 2.5));
        ag1.repath_interval = 0.25;
        sim.world.insert(a_off, ag1);

        // Agent 2: target sitting inside non-path-blocking Obstacle A at (7.0, 7.5),
        // while an UNRELATED non-path-blocking Obstacle B sits right beside Agent 2's start
        // at (1.0, 7.5) (distance 1.0 < 0.5 + 0.4 + 0.15 = 1.05). Must NOT falsely freeze at start!
        let a_occ = sim.world.spawn();
        sim.world
            .insert(a_occ, Transform::from_translation(Vec3::new(2.0, 0.0, 7.5)));
        let mut ag2 = NavAgent::new(0.4, 5.0).with_target(Vec3::new(7.0, 0.0, 7.5));
        ag2.repath_interval = 0.25;
        sim.world.insert(a_occ, ag2);

        let obs_a = sim.world.spawn();
        sim.world
            .insert(obs_a, Transform::from_translation(Vec3::new(7.0, 0.5, 7.5)));
        let mut no_a = NavObstacle::cylinder(1.2, 1.5);
        no_a.blocks_path = false;
        sim.world.insert(obs_a, no_a);

        let obs_b = sim.world.spawn();
        sim.world
            .insert(obs_b, Transform::from_translation(Vec3::new(1.0, 0.5, 7.5)));
        let mut no_b = NavObstacle::cylinder(0.5, 1.5);
        no_b.blocks_path = false;
        sim.world.insert(obs_b, no_b);

        let mut blocked_events_off = 0u32;
        let mut blocked_events_occ = 0u32;
        let mut ev_cursor = 0u64;
        for tick in 0..240 {
            sim.step().unwrap();
            if tick == 0 {
                let st_t0 = sim
                    .world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(a_occ)
                    .unwrap()
                    .status;
                assert_eq!(
                    st_t0,
                    NavAgentStatus::Moving,
                    "brushing unrelated Obstacle B at start must NOT freeze agent as Blocked"
                );
            }
            let evs = sim.world.try_events::<NavEvent>().unwrap();
            for ev in evs.read_from(&mut ev_cursor) {
                if ev.kind == NavEventKind::Blocked {
                    if ev.agent == a_off {
                        blocked_events_off += 1;
                    } else if ev.agent == a_occ {
                        blocked_events_occ += 1;
                    }
                }
            }
        }
        let st_off = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(a_off)
            .unwrap()
            .clone();
        let st_occ = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(a_occ)
            .unwrap()
            .clone();
        let pos_occ = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(a_occ)
            .unwrap()
            .translation;
        assert_eq!(st_off.status, NavAgentStatus::Blocked);
        assert_eq!(st_off.velocity, Vec3::ZERO);
        assert_eq!(
            blocked_events_off, 1,
            "off-mesh Blocked event must emit once, not spam across repath intervals"
        );
        assert!(
            pos_occ.x > 5.0,
            "agent must walk past unrelated Obstacle B to Obstacle A's rim, ended at {pos_occ:?}"
        );
        assert_eq!(st_occ.status, NavAgentStatus::Blocked);
        assert_eq!(st_occ.velocity, Vec3::ZERO);
        assert_eq!(
            blocked_events_occ, 1,
            "obstacle-occluded Blocked event must emit once"
        );
    }

    // --- P1-8 & P2-12: Transient overlap caught by nav::no_overlap; null worst_dist on empty mesh ---
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -10.0),
                Vec3::new(-10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();

        let app = nav_app(60);
        let schema_str = app.describe(&Default::default()).unwrap().to_string();
        for needle in [
            "nav_agent",
            "nav_obstacle",
            "nav_config",
            "nav_telemetry",
            "nav_event",
            "nav::step",
        ] {
            assert!(schema_str.contains(needle), "describe missing `{needle}`");
        }
        assert!(app.assertion("nav::all_arrived").is_some());
        assert!(app.assertion("nav::no_overlap").is_some());
        assert!(app.assertion("nav::on_navmesh").is_some());
        let mut sim = default_sim(&app);

        // Empty mesh: nav::on_navmesh reports worst_dist: null (not misleading 0.0).
        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)));
        sim.world.insert(a, NavAgent::new(0.5, 4.0));
        sim.step().unwrap();
        let empty_res =
            run_assertion(&app, "nav::on_navmesh", &sim, json!({ "max_dist": 0.1 })).unwrap();
        assert!(!empty_res["pass"].as_bool().unwrap());
        assert!(empty_res["worst_dist"].is_null());

        // Install mesh + spawn second agent overlapping `a` with avoidance disabled for 1 tick.
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(0.2, 0.0, 0.0)));
        sim.world.insert(b, NavAgent::new(0.5, 4.0));
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .avoidance_iterations = 0;
        sim.step().unwrap(); // Transient overlap = 0.8 m recorded into peak_agent_overlap!

        // Separate agents cleanly so final tick has 0.0 overlap.
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .avoidance_iterations = 2;
        sim.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(b)
            .unwrap()
            .translation = Vec3::new(5.0, 0.0, 0.0);
        sim.steps(10).unwrap();

        let tel = sim.world.try_resource::<NavTelemetry>().unwrap();
        assert_eq!(tel.max_agent_overlap, 0.0);
        assert!(tel.peak_agent_overlap > 0.7);
        let no_ov = run_assertion(&app, "nav::no_overlap", &sim, json!({ "max": 0.05 })).unwrap();
        assert!(
            !no_ov["pass"].as_bool().unwrap(),
            "nav::no_overlap must fail when transient peak_agent_overlap exceeded max: {no_ov}"
        );
    }
}
