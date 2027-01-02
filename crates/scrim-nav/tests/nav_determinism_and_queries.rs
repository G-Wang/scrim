use scrim_core::{App, Config, Error, Reflect, Sim, Time, Transform};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::quat_from_rotation_y;
use scrim_nav::query::dist_sq_xz;
use scrim_nav::{
    MAX_NAV_COORD, MAX_POLY_VERTS, NavAgent, NavAgentStatus, NavBuildConfig, NavConfig, NavEvent,
    NavEventKind, NavMesh, NavMeshBuilder, NavObstacle, NavPoint, NavTelemetry, ObstacleFootprint,
    ObstacleShape, PathQuery, PathStatus, PolyInput, find_path, find_path_with_diagnostics,
    move_along_surface, nearest_clear_point, nearest_point, raycast_nav,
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

#[test]
fn touching_obstacle_grazing_and_open_interior_segment_regression() {
    use scrim_math::dmath;

    let quad = NavMesh::from_polys(
        vec![
            Vec3::new(-10.0, 0.0, -10.0),
            Vec3::new(-10.0, 0.0, 10.0),
            Vec3::new(10.0, 0.0, 10.0),
            Vec3::new(10.0, 0.0, -10.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();

    // 1. Exact Issue #263 repro ([-5, 5] non-power-of-2 quad AND [-10, 10] quad, plus [-7, 7] fan diagonals).
    let repro_quad = NavMesh::from_polys(
        vec![
            Vec3::new(-5.0, 0.0, -5.0),
            Vec3::new(-5.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, -5.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();
    for shape in [ObstacleShape::Cylinder, ObstacleShape::Box] {
        let obs = ObstacleFootprint::from_pose(Vec3::ZERO, Quat::IDENTITY, shape, Vec3::ONE, true);
        let q = PathQuery {
            agent_radius: 0.5,
            obstacles: &[obs],
            ..PathQuery::default()
        };
        for x in [1.5_f32, 1.501_f32] {
            let s = Vec3::new(x, 0.0, 0.0);
            let g = Vec3::new(4.0, 0.0, 0.0);
            assert!(obs.push_out_xz(s, 0.5).is_none());
            let path = find_path(&repro_quad, s, g, &q).unwrap();
            assert_eq!(path.status, PathStatus::Complete);
            assert_eq!(path.waypoints, vec![s, g]);
        }
    }
    // Non-power-of-2 [-7, 7] quad: points right on the internal fan diagonals (45/135/225/315 deg)
    // must snap bit-identically without drifting 1 ULP into the obstacle.
    let diag_quad = NavMesh::from_polys(
        vec![
            Vec3::new(-7.0, 0.0, -7.0),
            Vec3::new(-7.0, 0.0, 7.0),
            Vec3::new(7.0, 0.0, 7.0),
            Vec3::new(7.0, 0.0, -7.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();
    for deg in [45_i32, 135, 225, 315] {
        let rad = (deg as f32).to_radians();
        let pt = Vec3::new(dmath::cos(rad) * 1.5, 0.0, dmath::sin(rad) * 1.5);
        let (snapped, d2) = diag_quad.closest_point_on_poly(0, pt);
        assert_eq!(snapped, pt);
        assert_eq!(d2, 0.0);
    }
    // Sloped ramp interior point already on the plane must suffer zero tangential drift.
    let slope_mesh = NavMesh::from_triangles(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 6.0),
            Vec3::new(6.0, 1.5, 6.0),
            Vec3::new(6.0, 1.5, 0.0),
        ],
        &[[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let on_slope = Vec3::new(2.0, 0.5, 3.0);
    let (snapped_slope, slope_d2) = slope_mesh.closest_point_on_poly(0, on_slope);
    assert_eq!(snapped_slope, on_slope);
    assert_eq!(slope_d2, 0.0);

    let cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    let r = 0.5_f32;
    let start = Vec3::new(1.5, 0.0, 0.0);
    let goal = Vec3::new(5.0, 0.0, 0.0);
    assert!(cyl.push_out_xz(start, r).is_none());
    assert!(cyl.blocked_interval_on_segment(start, goal, r).is_none());
    assert!(cyl.blocked_interval_on_segment(goal, start, r).is_none());

    let query_cyl = PathQuery {
        agent_radius: r,
        obstacles: &[cyl],
        ..PathQuery::default()
    };
    let direct = find_path(&quad, start, goal, &query_cyl).unwrap();
    assert_eq!(direct.status, PathStatus::Complete);
    assert_eq!(direct.waypoints, vec![start, goal]);

    let reverse = find_path(&quad, goal, start, &query_cyl).unwrap();
    assert_eq!(reverse.status, PathStatus::Complete);
    assert_eq!(reverse.waypoints, vec![goal, start]);

    // Routing AROUND the touching obstacle (both from touching start and to touching goal).
    let far = Vec3::new(-5.0, 0.0, 0.0);
    for (a, b) in [(start, far), (far, start)] {
        let p = find_path(&quad, a, b, &query_cyl).unwrap();
        assert_eq!(
            p.status,
            PathStatus::Complete,
            "detour around touching cylinder ({a:?} -> {b:?}) must succeed"
        );
        assert!(p.waypoints.len() >= 3);
        for seg in p.waypoints.windows(2) {
            assert!(
                cyl.blocked_interval_on_segment(seg[0], seg[1], r).is_none(),
                "detour segment {:?} -> {:?} must not penetrate cylinder",
                seg[0],
                seg[1]
            );
        }
    }

    // 2. 360-degree diagonal Cylinder sweep (catches IEEE-754 `t_mid + half_dt` overshoot).
    let mut cyl_checked = 0usize;
    let mut tang_checked = 0usize;
    for deg in 0..360 {
        let rad = (deg as f32).to_radians();
        let dir = Vec3::new(dmath::cos(rad), 0.0, dmath::sin(rad));
        let mut p = dir * 1.5;
        if cyl.push_out_xz(p, r).is_some() {
            // Nudge 1 ULP outward when sin^2 + cos^2 rounds 1 ULP below 1.0.
            p = dir * 1.5_f32.next_up();
            assert!(cyl.push_out_xz(p, r).is_none());
        }
        let far_out = p + dir * 4.0;
        let tang = Vec3::new(-dir.z, 0.0, dir.x);
        assert!(
            cyl.blocked_interval_on_segment(p, far_out, r).is_none(),
            "outward radial departure at {deg} deg falsely blocked"
        );
        assert!(
            cyl.blocked_interval_on_segment(far_out, p, r).is_none(),
            "inward radial arrival to boundary at {deg} deg falsely blocked"
        );
        // Tangential departure from the exact boundary (both CW and CCW) when `p` stays outside.
        if deg % 15 == 0 {
            for sign in [-1.0_f32, 1.0_f32] {
                let q = p + tang * (sign * 3.0);
                // Ensure the rounded tangent chord points non-inward at `p` (`(p - c)·(q - p) >= 0`).
                let dp = (p.x as f64) * ((q.x - p.x) as f64) + (p.z as f64) * ((q.z - p.z) as f64);
                if dp >= 0.0 {
                    assert!(
                        cyl.blocked_interval_on_segment(p, q, r).is_none(),
                        "tangential cylinder departure at {deg} deg (sign={sign}) falsely blocked"
                    );
                    tang_checked += 1;
                }
            }
        }
        let path = find_path(&quad, p, far_out, &query_cyl).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "angle {deg} deg failed");
        assert_eq!(path.waypoints.len(), 2);
        cyl_checked += 1;
    }
    assert_eq!(cyl_checked, 360);
    assert!(
        tang_checked >= 24,
        "expected >= 24 tangential boundary checks, ran {tang_checked}"
    );
    // Axis-aligned full tangent chord sliding past cylinder at exact x = 1.5.
    assert!(
        cyl.blocked_interval_on_segment(Vec3::new(1.5, 0.0, -3.0), Vec3::new(1.5, 0.0, 3.0), r)
            .is_none()
    );

    // 3. Axis-aligned and rotated Box corner departures + flat-face tangential slides.
    let box_obs = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    let query_box = PathQuery {
        agent_radius: r,
        obstacles: &[box_obs],
        ..PathQuery::default()
    };
    let box_away = find_path(&quad, start, goal, &query_box).unwrap();
    assert_eq!(box_away.status, PathStatus::Complete);
    assert_eq!(box_away.waypoints, vec![start, goal]);

    // Flat-face tangential slides along x = hx + r (and corner transition seam).
    let slide_a = Vec3::new(1.5, 0.0, -3.0);
    let slide_b = Vec3::new(1.5, 0.0, 3.0);
    assert!(
        box_obs
            .blocked_interval_on_segment(slide_a, slide_b, r)
            .is_none()
    );
    let slide_path = find_path(&quad, slide_a, slide_b, &query_box).unwrap();
    assert_eq!(slide_path.status, PathStatus::Complete);
    assert_eq!(slide_path.waypoints, vec![slide_a, slide_b]);

    let mut rot_checked = 0usize;
    for yaw_deg in (0..360).step_by(10) {
        let rot = quat_from_rotation_y((yaw_deg as f32).to_radians());
        let rbox = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            rot,
            ObstacleShape::Box,
            Vec3::new(1.2, 1.0, 0.8),
            true,
        );
        let corner = rbox.axis_x * 1.2 + rbox.axis_z * 0.8;
        // Rotated flat-face tangential slide along the +axis_x face within [-hz, +hz]
        // so `push_out_xz` genuinely measures flat-face clearance at both endpoints.
        let mut face_a = rbox.axis_x * (1.2 + r) - rbox.axis_z * 0.75;
        let mut face_b = rbox.axis_x * (1.2 + r) + rbox.axis_z * 0.75;
        for _ in 0..4 {
            if rbox.push_out_xz(face_a, r).is_none() && rbox.push_out_xz(face_b, r).is_none() {
                break;
            }
            face_a += rbox.axis_x * 2e-7;
            face_b += rbox.axis_x * 2e-7;
        }
        assert!(rbox.push_out_xz(face_a, r).is_none() && rbox.push_out_xz(face_b, r).is_none());
        assert!(
            ((face_a.x * rbox.axis_x.x + face_a.z * rbox.axis_x.z) - (1.2 + r)).abs() < 1.5e-6
                && ((face_b.x * rbox.axis_x.x + face_b.z * rbox.axis_x.z) - (1.2 + r)).abs()
                    < 1.5e-6,
            "rotated flat-face endpoints drifted too far from exact face plane"
        );
        assert!(
            rbox.blocked_interval_on_segment(face_a, face_b, r)
                .is_none(),
            "rotated box flat-face slide yaw={yaw_deg} falsely blocked"
        );

        for c_deg in (0..=90).step_by(5) {
            let ca = (c_deg as f32).to_radians();
            let dir = rbox.axis_x * dmath::cos(ca) + rbox.axis_z * dmath::sin(ca);
            let mut p = corner + dir * r;
            for _ in 0..4 {
                if rbox.push_out_xz(p, r).is_none() {
                    break;
                }
                p += dir * 2e-7;
            }
            assert!(rbox.push_out_xz(p, r).is_none());
            assert!(
                ((p - corner).length() - r).abs() < 1.5e-6,
                "contact point drifted too far from exact corner rim"
            );
            let q = p + dir * 3.0;
            assert!(
                rbox.blocked_interval_on_segment(p, q, r).is_none(),
                "rotated box yaw={yaw_deg} corner_angle={c_deg} falsely blocked"
            );
            assert!(
                rbox.blocked_interval_on_segment(q, p, r).is_none(),
                "rotated box reverse yaw={yaw_deg} corner_angle={c_deg} falsely blocked"
            );
            rot_checked += 1;
        }
    }
    assert_eq!(rot_checked, 36 * 19);

    // 4. Negative & precision invariants: penetration, seams, corner chords, r==0, tiny-r, NaN/Inf, MAX_NAV_COORD.
    assert!(
        cyl.blocked_interval_on_segment(start, Vec3::new(1.49, 0.0, 0.0), r)
            .is_some()
    );
    assert!(
        cyl.blocked_interval_on_segment(start, Vec3::ZERO, r)
            .is_some()
    );
    // Tiny segment (`dx = -9e-7`, `len_sq < 1e-12`) must be symmetric and detect strict penetration at `b`.
    let b_tiny_cyl = Vec3::new(1.5 - 9e-7, 0.0, 0.0);
    assert!(
        cyl.blocked_interval_on_segment(start, b_tiny_cyl, r)
            .is_some()
    );
    assert!(
        cyl.blocked_interval_on_segment(b_tiny_cyl, start, r)
            .is_some()
    );
    let b_tiny_box = Vec3::new(1.0 - 9e-7, 0.0, 0.0);
    let box_face = Vec3::new(1.0, 0.0, 0.0);
    assert!(
        box_obs
            .blocked_interval_on_segment(box_face, b_tiny_box, 0.0)
            .is_some()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(b_tiny_box, box_face, 0.0)
            .is_some()
    );

    // Box with tiny radius `0 < r <= 1e-6` near boundary: exact distance `eps = outside_tiny.x - 1.0`
    // (~9.5367e-7 < 1e-6 in f32), so `5e-7` and `eps` are clear while `1e-6` strictly penetrates.
    let outside_tiny = Vec3::new(1.0 + 1e-6, 0.0, 0.0);
    let exact_gap = outside_tiny.x - 1.0;
    assert!(box_obs.push_out_xz(outside_tiny, 5e-7).is_none());
    assert!(box_obs.push_out_xz(outside_tiny, exact_gap).is_none());
    assert!(box_obs.push_out_xz(outside_tiny, 1e-6).is_some());
    assert!(
        box_obs
            .blocked_interval_on_segment(outside_tiny, outside_tiny, 5e-7)
            .is_none()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(outside_tiny, outside_tiny, exact_gap)
            .is_none()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(outside_tiny, outside_tiny, 1e-6)
            .is_some()
    );
    // Sub-`0.5 * ulp_f64(hx)` Box radii must match `push_out_xz` (never absorbed into `hx + r`).
    for (start_x, end_x) in [(1.0_f32, 2.0_f32), (-1.0_f32, -2.0_f32)] {
        let (t0, t1) = box_obs
            .blocked_interval_on_segment(
                Vec3::new(start_x, 0.0, 0.0),
                Vec3::new(end_x, 0.0, 0.0),
                1e-16,
            )
            .expect("unit box r=1e-16 departure from face must block");
        assert!(t0 == 0.0 && t1 > 0.0, "got ({t0}, {t1})");
    }
    let big_box = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(1000.0, 1.0, 1000.0),
        true,
    );
    let (bt0, bt1) = big_box
        .blocked_interval_on_segment(
            Vec3::new(1000.0, 0.0, 0.0),
            Vec3::new(1001.0, 0.0, 0.0),
            5e-14,
        )
        .expect("hx=1000 box r=5e-14 departure from face must block");
    assert!(bt0 == 0.0 && bt1 > 0.0, "got ({bt0}, {bt1})");

    // Negative radius clamps consistently to 0.0 in both `push_out_xz` and `blocked_interval_on_segment`.
    assert!(cyl.push_out_xz(Vec3::new(0.8, 0.0, 0.0), -0.5).is_some());
    assert!(
        cyl.blocked_interval_on_segment(Vec3::new(0.8, 0.0, 0.0), Vec3::new(0.8, 0.0, 0.0), -0.5)
            .is_some()
    );
    assert!(
        cyl.blocked_interval_on_segment(Vec3::new(0.8, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), -0.5)
            .is_some()
    );
    assert!(
        cyl.blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), -0.5)
            .is_none()
    );
    assert!(
        box_obs
            .push_out_xz(Vec3::new(0.8, 0.0, 0.0), -0.5)
            .unwrap()
            .1
            > 0.0
    );
    assert!(
        box_obs
            .push_out_xz(Vec3::new(1.0, 0.0, 0.0), -0.5)
            .is_none()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(0.8, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), -0.5)
            .is_some()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), -0.5)
            .is_none()
    );
    assert!(cyl.push_out_xz(Vec3::new(1.0, 0.0, 0.0), 0.0).is_none());
    assert!(
        cyl.blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0), 0.0)
            .is_none()
    );
    assert!(
        cyl.blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, 0.0)
            .is_some()
    );

    // Non-finite inputs (`NaN` / `±Inf`) must return `None` (never synthesize `Some((0.0, 1.0))`).
    for obs in [&cyl, &box_obs] {
        for (a, b, rad) in [
            (Vec3::new(f32::NAN, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 0.5),
            (Vec3::new(0.0, f32::NAN, 0.0), Vec3::new(1.0, 0.0, 0.0), 0.5),
            (Vec3::ZERO, Vec3::new(0.0, 0.0, f32::INFINITY), 0.5),
            (Vec3::new(f32::NEG_INFINITY, 0.0, 0.0), Vec3::ZERO, 0.5),
            (Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), f32::NAN),
            (Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), f32::INFINITY),
            (Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), f32::NEG_INFINITY),
        ] {
            assert!(obs.blocked_interval_on_segment(a, b, rad).is_none());
            assert!(!obs.blocks_portal(a, b, rad));
        }
        assert!(
            obs.push_out_xz(Vec3::new(f32::NAN, 0.0, 0.0), 0.5)
                .is_none()
        );
        assert!(
            obs.push_out_xz(Vec3::new(f32::NEG_INFINITY, 0.0, 0.0), 0.5)
                .is_none()
        );
        assert!(obs.push_out_xz(Vec3::ZERO, f32::NAN).is_none());
        assert!(obs.push_out_xz(Vec3::ZERO, f32::NEG_INFINITY).is_none());
        assert!(!obs.overlaps_y(f32::NAN, 0.5));
        assert!(!obs.overlaps_y(f32::NEG_INFINITY, 0.5));
        assert!(!obs.overlaps_y(0.0, f32::NAN));
        assert!(!obs.overlaps_y(0.0, f32::INFINITY));
        assert!(!obs.overlaps_y(0.0, -2.0));
    }

    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(0.9, 0.0, 1.25), Vec3::new(1.1, 0.0, 1.25), r)
            .is_some(),
        "segment crossing internal rounded-box seam inside inflated box must block"
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(1.5, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.5), r)
            .is_some(),
        "chord slicing across rounded box corner must block"
    );

    // r == 0.0 open-interior checks on Box: boundary departure/slide/point clear; inward/1-ULP chord/interior block.
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0), 0.0)
            .is_none()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(1.0, 0.0, -0.5), Vec3::new(1.0, 0.0, 0.5), 0.0)
            .is_none()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 0.0)
            .is_none()
    );
    assert!(box_obs.push_out_xz(Vec3::new(1.0, 0.0, 0.0), 0.0).is_none());
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, 0.0)
            .is_some()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(0.5, 0.0, 1.4), Vec3::new(1.4, 0.0, 0.5), 0.0)
            .is_some()
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(2.0_f32.next_down().next_down(), 0.0, 0.0),
                0.0,
            )
            .is_some(),
        "1-ULP-wide open-box corner crossing at r == 0.0 must block"
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::new(0.0, 0.0, 2.0), Vec3::new(2.0, 0.0, 0.0), 0.0)
            .is_none(),
        "exact external corner touch at r == 0.0 must not block"
    );
    assert!(
        box_obs
            .blocked_interval_on_segment(Vec3::ZERO, Vec3::ZERO, 0.0)
            .is_some()
    );

    // MAX_NAV_COORD (100_000 m) f64 precision regressions: no cancellation false-None on long segments
    // and no false-inside classification in `closest_point_on_poly` / `closest_point_on_triangle_3d`.
    let tiny_cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.05, 1.0, 0.05),
        true,
    );
    assert!(
        tiny_cyl
            .blocked_interval_on_segment(
                Vec3::new(-100_000.0, 0.0, 0.0997),
                Vec3::new(70_000.0, 0.0, 0.0997),
                0.05,
            )
            .is_some(),
        "long MAX_NAV_COORD segment penetrating 0.3mm inside small cylinder must block"
    );
    assert!(
        cyl.blocked_interval_on_segment(
            Vec3::new(-100_000.0, 0.0, 1.49998),
            Vec3::new(70_000.0, 0.0, 1.49998),
            r,
        )
        .is_some(),
        "long MAX_NAV_COORD segment penetrating 20um inside unit cylinder must block"
    );
    let huge_tri = NavMesh::from_triangles(
        vec![
            Vec3::new(-100_000.0, 0.0, -100_000.0),
            Vec3::new(-100_000.0, 0.0, 100_000.0),
            Vec3::new(100_000.0, 0.0, 100_000.0),
        ],
        &[[0, 1, 2]],
    )
    .unwrap();
    let outside_diag = Vec3::new(32_768.0, 0.0, 32_768.0_f32 - 1.0_f32 / 512.0);
    let (snapped_diag, diag_d2) = huge_tri.closest_point_on_poly(0, outside_diag);
    assert!(
        diag_d2 > 0.0 && snapped_diag.x <= snapped_diag.z + 1e-4,
        "1.38mm outside huge diagonal triangle must snap onto edge, got {snapped_diag:?} d2={diag_d2}"
    );
    // Shifted-origin sloped triangle & far off-plane query clamping strictly onto edge `ab` (exercising `vc <= 0`).
    let shift = Vec3::new(1000.3, 0.0, -500.7);
    let shifted_slope = NavMesh::from_triangles(
        vec![
            shift,
            shift + Vec3::new(0.0, 0.0, 6.0),
            shift + Vec3::new(6.0, 1.5, 6.0),
        ],
        &[[0, 1, 2]],
    )
    .unwrap();
    let far_off_edge = shift + Vec3::new(-500.0 - 1e-4, 2000.0, 3.0);
    let (snapped_far, _) = shifted_slope.closest_point_on_poly(0, far_off_edge);
    assert!(
        (snapped_far - (shift + Vec3::new(0.0, 0.0, 3.0))).length() < 1e-4,
        "far off-plane query outside sloped edge ab must clamp to edge midpoint, got {snapped_far:?}"
    );
    // Direct non-finite `closest_point_on_poly` and `closest_point_on_triangle_3d` plus tiny/collinear triangles.
    let (nan_poly_pt, nan_poly_d2) =
        shifted_slope.closest_point_on_poly(0, Vec3::new(0.0, f32::NAN, 0.0));
    assert!(nan_poly_pt.y.is_nan() && nan_poly_d2.is_nan());
    assert!(
        scrim_nav::mesh::closest_point_on_triangle_3d(
            Vec3::new(0.0, f32::NAN, 0.0),
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
        )
        .y
        .is_nan()
    );
    let tiny_p = Vec3::new(0.5e-6, 0.05e-6, 0.0);
    let tiny_snapped = scrim_nav::mesh::closest_point_on_triangle_3d(
        tiny_p,
        Vec3::ZERO,
        Vec3::new(1e-6, 0.0, 0.0),
        Vec3::new(0.5e-6, 1e-7, 0.0),
    );
    assert!(
        (tiny_snapped - tiny_p).length() < 1e-9,
        "valid tiny triangle must project interior point accurately, got {tiny_snapped:?}"
    );
    let col_snapped = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::new(0.5, 1.0, 0.0),
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
    );
    assert!(
        (col_snapped - Vec3::new(0.5, 0.0, 0.0)).length() < 1e-6,
        "collinear triangle projection must land on segment, got {col_snapped:?}"
    );
    // Degenerate triangles: all three duplicate-vertex permutations + all-equal + near-collinear sliver.
    let seg_p0 = Vec3::ZERO;
    let seg_p1 = Vec3::new(10.0, 0.0, 0.0);
    for (ta, tb, tc) in [
        (seg_p0, seg_p0, seg_p1),
        (seg_p0, seg_p1, seg_p0),
        (seg_p1, seg_p0, seg_p0),
    ] {
        let mid =
            scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(5.0, 2.0, 0.0), ta, tb, tc);
        assert!(
            (mid - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-6,
            "duplicate-vertex triangle ({ta:?},{tb:?},{tc:?}) midpoint snapped to {mid:?}"
        );
        let past_p1 =
            scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(15.0, 0.0, 0.0), ta, tb, tc);
        assert!((past_p1 - seg_p1).length() < 1e-6);
        let past_p0 =
            scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(-5.0, 0.0, 0.0), ta, tb, tc);
        assert!((past_p0 - seg_p0).length() < 1e-6);
    }
    assert_eq!(
        scrim_nav::mesh::closest_point_on_triangle_3d(
            Vec3::new(3.0, 4.0, 5.0),
            seg_p0,
            seg_p0,
            seg_p0
        ),
        seg_p0
    );
    let sliver_snapped = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::new(0.5, 1e-9, 0.0),
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 1e-16, 0.0),
    );
    assert!(
        (sliver_snapped - Vec3::new(0.5, 0.0, 0.0)).length() < 1e-6,
        "near-collinear sliver snapped off-edge to {sliver_snapped:?}"
    );
    let collinear_snapped = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::new(0.75, 1.0, 0.0),
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.5, 0.0, 0.0),
    );
    assert!((collinear_snapped - Vec3::new(0.75, 0.0, 0.0)).length() < 1e-6);

    // Pass 2/3/4 regressions: outward f32 interval rounding (`lo <= true_t0 < true_t1 <= hi` and `lo < hi`),
    // shared f64 vertical-band parity, inverted-Y, decoupled center.y, negative/zero half-extents, and stadium.
    let (lo, hi) = cyl
        .blocked_interval_on_segment(
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(1.5_f32.next_down(), 0.0, 0.0),
            r,
        )
        .expect("shallow cylinder end penetration must block");
    let true_t0 = (100.0_f64 - 1.5_f64) / (100.0_f64 - 1.5_f32.next_down() as f64);
    assert!(
        lo < hi && lo >= 0.0 && hi <= 1.0 && (lo as f64) <= true_t0 && (hi as f64) >= 1.0,
        "got ({lo}, {hi}) vs true_t0={true_t0}"
    );
    let (vlo, vhi) = cyl
        .blocked_interval_on_segment(
            Vec3::new(0.0, 100.0, 0.0),
            Vec3::new(0.0, 1.5_f32.next_down(), 0.0),
            r,
        )
        .expect("shallow vertical penetration must block");
    assert!(
        vlo < vhi && vlo >= 0.0 && vhi <= 1.0 && (vlo as f64) <= true_t0 && (vhi as f64) >= 1.0,
        "got ({vlo}, {vhi})"
    );
    let (blo, bhi) = box_obs
        .blocked_interval_on_segment(
            Vec3::new(-10.0, 0.0, 12.0),
            Vec3::new(12.0_f32.next_down(), 0.0, -10.0),
            0.0,
        )
        .expect("sub-ULP box r==0 crossing must block with non-degenerate interval");
    let true_bt1 = 11.0_f64 / (12.0_f32.next_down() as f64 + 10.0_f64);
    assert!(
        blo < bhi && blo >= 0.0 && bhi <= 1.0 && (blo as f64) <= 0.5 && (bhi as f64) >= true_bt1,
        "got ({blo}, {bhi}) vs true_bt1={true_bt1}"
    );
    let mz_pen = 1.499995_f32;
    let (mlo, mhi) = cyl
        .blocked_interval_on_segment(
            Vec3::new(-100_000.0, 0.0, mz_pen),
            Vec3::new(70_000.0, 0.0, mz_pen),
            r,
        )
        .expect("MAX_NAV_COORD shallow penetration must block with t0 < t1");
    let half_chord = (1.5_f64 * 1.5_f64 - (mz_pen as f64) * (mz_pen as f64)).sqrt();
    let true_mt0 = (100_000.0_f64 - half_chord) / 170_000.0_f64;
    let true_mt1 = (100_000.0_f64 + half_chord) / 170_000.0_f64;
    assert!(
        mlo < mhi
            && mlo >= 0.0
            && mhi <= 1.0
            && (mlo as f64) <= true_mt0
            && (mhi as f64) >= true_mt1,
        "got ({mlo}, {mhi}) vs [{true_mt0}, {true_mt1}]"
    );

    // Vertical-band f64 parity (`half_extents.y = 0.1_f32`, `p.y = ±0.6_f32`).
    for shape in [ObstacleShape::Cylinder, ObstacleShape::Box] {
        let thin_y = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            shape,
            Vec3::new(1.0, 0.1, 1.0),
            true,
        );
        for py in [0.6_f32, -0.6_f32] {
            let p = Vec3::new(0.0, py, 0.0);
            assert!(!thin_y.overlaps_y(py, 0.5));
            assert_eq!(
                thin_y.push_out_xz(p, r).is_some(),
                thin_y.blocked_interval_on_segment(p, p, r).is_some(),
                "vertical-band parity mismatch for {shape:?} at y={py}"
            );
        }
    }

    // Inverted vertical band (`min_y > max_y`) must never block even on sloped segments.
    for shape in [ObstacleShape::Cylinder, ObstacleShape::Box] {
        for hy in [-1.0_f32, -0.25_f32] {
            let inv_y = ObstacleFootprint::from_pose(
                Vec3::ZERO,
                Quat::IDENTITY,
                shape,
                Vec3::new(1.0, hy, 1.0),
                true,
            );
            assert!(!inv_y.overlaps_y(0.0, 0.5));
            assert!(inv_y.push_out_xz(Vec3::ZERO, r).is_none());
            assert!(
                inv_y
                    .blocked_interval_on_segment(
                        Vec3::new(-2.0, -2.0, 0.0),
                        Vec3::new(2.0, 2.0, 0.0),
                        r,
                    )
                    .is_none(),
                "inverted vertical band {shape:?} hy={hy} must not block sloped segment"
            );
        }
    }
    // Vertical segment (`dx == 0, dz == 0`) with mutated decoupled `center.y` outside `[min_y, max_y]`.
    let mut decoupled = cyl;
    decoupled.center.y = 0.0;
    decoupled.min_y = 10.0;
    decoupled.max_y = 12.0;
    assert_eq!(
        decoupled.blocked_interval_on_segment(
            Vec3::new(0.0, 9.0, 0.0),
            Vec3::new(0.0, 13.0, 0.0),
            r
        ),
        Some((0.125, 0.875))
    );

    // Negative/zero Box & Cylinder half-extents + stadium + non-finite footprint fields (no panic).
    for bad_he in [Vec3::new(-1.0, 1.0, 1.0), Vec3::new(1.0, 1.0, -1.0)] {
        let neg_box = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Box,
            bad_he,
            true,
        );
        assert!(neg_box.push_out_xz(Vec3::ZERO, 0.0).is_none());
        assert!(neg_box.push_out_xz(Vec3::ZERO, 0.5).is_none());
        assert!(
            neg_box
                .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 0.0)
                .is_none()
        );
        assert!(
            neg_box
                .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 0.5)
                .is_none()
        );
    }
    let neg_cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(-1.0, 1.0, 1.0),
        true,
    );
    assert!(neg_cyl.push_out_xz(Vec3::ZERO, 1.5).is_none());
    assert!(
        neg_cyl
            .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 1.5)
            .is_none()
    );
    let zero_box = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.0, 1.0, 0.0),
        true,
    );
    assert!(zero_box.push_out_xz(Vec3::ZERO, 0.0).is_none());
    assert!(
        zero_box
            .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 0.0)
            .is_none()
    );
    assert!(zero_box.push_out_xz(Vec3::ZERO, 0.5).is_some());
    assert!(
        zero_box
            .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 0.5)
            .is_some()
    );
    let stadium_box = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.0, 1.0, 1.0),
        true,
    );
    assert!(
        stadium_box
            .blocked_interval_on_segment(Vec3::new(0.49, 0.0, 0.8), Vec3::new(2.0, 0.0, 0.8), 0.5)
            .is_some()
    );
    assert!(
        stadium_box
            .blocked_interval_on_segment(Vec3::new(0.5, 0.0, 0.8), Vec3::new(2.0, 0.0, 0.8), 0.5)
            .is_none()
    );
    let zero_cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.0, 1.0, 0.0),
        true,
    );
    assert!(zero_cyl.push_out_xz(Vec3::ZERO, 0.0).is_none());
    assert!(
        zero_cyl
            .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 0.0)
            .is_none()
    );
    for mut bad_obs in [
        {
            let mut o = cyl;
            o.center.x = f32::NAN;
            o
        },
        {
            let mut o = box_obs;
            o.half_extents.x = f32::INFINITY;
            o
        },
        {
            let mut o = box_obs;
            o.axis_x.z = f32::NEG_INFINITY;
            o
        },
        {
            let mut o = box_obs;
            o.axis_z.x = f32::NAN;
            o
        },
        {
            let mut o = cyl;
            o.min_y = f32::NAN;
            o
        },
        {
            let mut o = cyl;
            o.max_y = f32::INFINITY;
            o
        },
    ] {
        assert_eq!(
            bad_obs.overlaps_y(0.0, 0.5),
            bad_obs.min_y.is_finite() && bad_obs.max_y.is_finite()
        );
        assert!(bad_obs.push_out_xz(Vec3::ZERO, 0.5).is_none());
        assert!(
            bad_obs
                .blocked_interval_on_segment(Vec3::ZERO, Vec3::X, 0.5)
                .is_none()
        );
        bad_obs.blocks_path = true;
        assert!(!bad_obs.blocks_portal(Vec3::ZERO, Vec3::X, 0.5));
    }

    // 5. Zero-clearance portal pinch (exact dyadic two cylinders, single obstacle `blocks_portal`, and box pinch).
    let two_quads = NavMesh::from_polys(
        vec![
            Vec3::new(-4.0, 0.0, -2.0),
            Vec3::new(-4.0, 0.0, 2.0),
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(4.0, 0.0, 2.0),
            Vec3::new(4.0, 0.0, -2.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    // Exact dyadic `0.5 + 0.5 == 1.0` so the two inflated disks kiss at `z = 0.0` with zero overlap.
    let pinch_lo = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, -1.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let pinch_hi = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, 1.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let sealed = find_path(
        &two_quads,
        Vec3::new(-3.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        &PathQuery {
            agent_radius: 0.5,
            obstacles: &[pinch_lo, pinch_hi],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(
        sealed.status,
        PathStatus::Unreachable,
        "exact zero-clearance dyadic cylinder portal pinch must stay sealed"
    );
    let full_box_seal = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 1.0, 1.6),
        true,
    );
    assert!(full_box_seal.blocks_portal(Vec3::new(0.0, 0.0, -2.0), Vec3::new(0.0, 0.0, 2.0), 0.4,));
    let box_sealed = find_path(
        &two_quads,
        Vec3::new(-3.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[full_box_seal],
            ..PathQuery::default()
        },
    )
    .unwrap();
    assert_eq!(box_sealed.status, PathStatus::Unreachable);

    // 6. Vertical-band and sloped-ramp grazing vs penetration (Cylinder + Box, top y_hi + bottom y_lo, non-dyadic dy).
    // `cyl` and `box_obs` have min_y = -1.0, max_y = 1.0 -> vertical band [-1.5, 1.5].
    for obs in [&cyl, &box_obs] {
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 3.0, 0.0), r)
                .is_none(),
            "vertical departure upward from y_hi must not block"
        );
        assert!(
            obs.blocked_interval_on_segment(
                Vec3::new(0.0, -1.5, 0.0),
                Vec3::new(0.0, -3.0, 0.0),
                r
            )
            .is_none(),
            "vertical departure downward from y_lo must not block"
        );
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(0.0, 1.5, 0.0), Vec3::new(2.0, 3.0, 0.0), r)
                .is_none(),
            "diagonal upward departure from y_hi must not block"
        );
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(0.0, 3.0, 0.0), Vec3::new(3.0, 0.0, 0.0), r)
                .is_none(),
            "sloped ramp touching obstacle only at top rim (1.5, 1.5, 0) must not block"
        );
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(0.0, -3.0, 0.0), Vec3::new(3.0, 0.0, 0.0), r)
                .is_none(),
            "sloped ramp touching obstacle only at bottom rim (1.5, -1.5, 0) must not block"
        );
        // Non-dyadic dy = -4.5 (t = 1/3 at y = 1.5, x = 1.5 == R -> exact rim touch, must not block).
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(0.0, 3.0, 0.0), Vec3::new(4.5, -1.5, 0.0), r)
                .is_none(),
            "non-dyadic sloped rim grazing must not block"
        );
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(4.5, -1.5, 0.0), Vec3::new(0.0, 3.0, 0.0), r)
                .is_none(),
            "reversed non-dyadic sloped rim grazing must not block"
        );
        // Segment `(0, 3, 0) -> (2, 0, 0)` enters `y = 1.5` at `t = 0.5` (`x = 1.0`) and exits `x = 1.5` at `t = 0.75`.
        let (sl_lo, sl_hi) = obs
            .blocked_interval_on_segment(Vec3::new(0.0, 3.0, 0.0), Vec3::new(2.0, 0.0, 0.0), r)
            .expect("sloped ramp entering obstacle interior below y_hi must block");
        assert!(
            sl_lo < sl_hi && (sl_lo - 0.5).abs() <= 1e-6 && (sl_hi - 0.75).abs() <= 1e-6,
            "expected [0.5, 0.75], got ({sl_lo}, {sl_hi})"
        );
        assert!(
            obs.blocked_interval_on_segment(Vec3::new(-3.0, 1.5, 0.0), Vec3::new(3.0, 1.5, 0.0), r)
                .is_some(),
            "flat segment inside closed vertical band at y_hi crossing interior must still block"
        );
    }

    // 7. Full Sim integration on non-power-of-2 `[-5, 5]` quad: Cylinder, Box, and rotated Box all arrive.
    let app = nav_app(60);
    for (shape_obs, rot, start_pos, goal_pos) in [
        (
            NavObstacle::cylinder(1.0, 1.0),
            Quat::IDENTITY,
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
        ),
        (
            NavObstacle::cuboid(1.0, 1.0, 1.0),
            Quat::IDENTITY,
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
        ),
        (
            NavObstacle::cuboid(1.0, 1.0, 1.0),
            quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
            {
                let d = Vec3::new(
                    dmath::cos(std::f32::consts::FRAC_PI_4),
                    0.0,
                    dmath::sin(std::f32::consts::FRAC_PI_4),
                );
                d * (1.5_f32.next_up())
            },
            Vec3::new(4.0, 0.0, 4.0),
        ),
    ] {
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(repro_quad.clone());
        let obs = sim.world.spawn();
        sim.world.insert(
            obs,
            Transform {
                translation: Vec3::ZERO,
                rotation: rot,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(obs, shape_obs);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(start_pos));
        sim.world.insert(
            agent,
            NavAgent::new(r, 4.0)
                .with_target(goal_pos)
                .with_arrival_tolerance(0.15),
        );
        sim.step().unwrap();
        let st1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(agent)
            .unwrap()
            .status;
        assert_eq!(st1, NavAgentStatus::Moving);
        sim.steps(120).unwrap();
        let st_end = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(agent)
            .unwrap()
            .status;
        assert_eq!(st_end, NavAgentStatus::Arrived);
    }

    // 8. `closest_point_on_poly` contract: OOB `poly_idx` panics even for non-finite `point`,
    // and extreme finite points near `f32::MAX` still select the closest boundary point via `f64` distance.
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = repro_quad.closest_point_on_poly(99, Vec3::splat(f32::NAN));
        }))
        .is_err(),
        "OOB poly_idx must panic even on non-finite point"
    );
    let (far_pt, far_d2) = repro_quad.closest_point_on_poly(0, Vec3::new(f32::MAX, 0.0, 0.0));
    assert!(
        (far_pt.x - 5.0).abs() <= 1e-4 && far_pt.y == 0.0 && far_pt.z.abs() <= 1e-4,
        "extreme finite point should snap to nearest +X boundary, got {far_pt:?}"
    );
    assert!(far_d2.is_infinite() && far_d2.is_sign_positive());

    // 9. Pass 5 regressions: sub-ULP center crossings, disk convexity, far-endpoint cancellation,
    // big/rotated box tiny-r variants, acute needle / obtuse / extreme-ratio triangles, and sloped quad.
    let thin_wall = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(1000.0, 1.0, 0.0),
        true,
    );
    for (name, obs, a, b, rad) in [
        (
            "zero_cyl r=1e-16",
            &zero_cyl,
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            1e-16_f32,
        ),
        (
            "zero_box r=1e-16",
            &zero_box,
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            1e-16_f32,
        ),
        (
            "stadium_box perp r=1e-16",
            &stadium_box,
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            1e-16_f32,
        ),
        (
            "thin_wall r=5e-14",
            &thin_wall,
            Vec3::new(0.0, 0.0, -2000.0),
            Vec3::new(0.0, 0.0, 2000.0),
            5e-14_f32,
        ),
        (
            "cyl long (-4e16, 4e16)",
            &cyl,
            Vec3::new(-4e16, 0.0, 0.0),
            Vec3::new(4e16, 0.0, 0.0),
            r,
        ),
    ] {
        let (lo, hi) = obs
            .blocked_interval_on_segment(a, b, rad)
            .unwrap_or_else(|| panic!("{name}: proven strict-interior crossing must not collapse"));
        assert!(
            0.0 <= lo && lo < hi && hi <= 1.0 && lo <= 0.5 && hi >= 0.5,
            "{name}: expected non-empty interval enclosing 0.5, got ({lo}, {hi})"
        );
    }

    // Disk convexity (`start_in && end_in` near-tangent chord -> exact `(0.0, 1.0)` & `blocks_portal`).
    let chord_r = 1.5_f32.next_down();
    let near_tang_a = Vec3::new(chord_r, 0.0, -1e-4);
    let near_tang_b = Vec3::new(chord_r, 0.0, 1e-4);
    assert!(cyl.push_out_xz(near_tang_a, r).is_some() && cyl.push_out_xz(near_tang_b, r).is_some());
    assert_eq!(
        cyl.blocked_interval_on_segment(near_tang_a, near_tang_b, r),
        Some((0.0, 1.0))
    );
    assert!(cyl.blocks_portal(near_tang_a, near_tang_b, r));

    // Short near-tangent chord on a 45-degree rotated box corner disk (both endpoints strictly inside).
    let rot45_box = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
        ObstacleShape::Box,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    let rot_corner = rot45_box.axis_x + rot45_box.axis_z;
    let c_dir = scrim_nav::mesh::try_normalize_xz(rot45_box.axis_x + rot45_box.axis_z).unwrap();
    let c_tang = Vec3::new(-c_dir.z, 0.0, c_dir.x);
    let corner_in = rot_corner + c_dir * (r - 1e-5);
    let corner_a = corner_in - c_tang * 1e-4;
    let corner_b = corner_in + c_tang * 1e-4;
    assert!(
        rot45_box.push_out_xz(corner_a, r).is_some()
            && rot45_box.push_out_xz(corner_b, r).is_some()
    );
    assert_eq!(
        rot45_box.blocked_interval_on_segment(corner_a, corner_b, r),
        Some((0.0, 1.0))
    );
    assert!(rot45_box.blocks_portal(corner_a, corner_b, r));

    // `MAX_NAV_COORD`-scale segment whose far endpoint sits 1 `f32` ULP inside `cyl` (no `px` cancellation).
    let far_in = Vec3::new(1.5_f32.next_down(), 0.0, 0.0);
    assert!(cyl.push_out_xz(far_in, r).is_some());
    for far_start in [
        Vec3::new(100_000.0, 0.0, 0.0),
        Vec3::new(100_000.0, 0.0, 100_000.0),
    ] {
        let (flo, fhi) = cyl
            .blocked_interval_on_segment(far_start, far_in, r)
            .expect("MAX_NAV_COORD segment ending strictly inside cylinder must block");
        assert!(flo < fhi && fhi == 1.0, "got ({flo}, {fhi})");
    }

    // `big_box` (`hx = 1000, r = 5e-14`) `-X` departure, arrival, tangential slide, and rotated tiny-r.
    let (nlo, nhi) = big_box
        .blocked_interval_on_segment(
            Vec3::new(-1000.0, 0.0, 0.0),
            Vec3::new(-1001.0, 0.0, 0.0),
            5e-14,
        )
        .expect("hx=1000 box -X departure with r=5e-14 must block");
    assert!(nlo == 0.0 && nhi > 0.0);
    let (alo, ahi) = big_box
        .blocked_interval_on_segment(
            Vec3::new(1001.0, 0.0, 0.0),
            Vec3::new(1000.0, 0.0, 0.0),
            5e-14,
        )
        .expect("hx=1000 box +X arrival with r=5e-14 must block");
    assert!(alo < ahi && ahi == 1.0);
    assert_eq!(
        big_box.blocked_interval_on_segment(
            Vec3::new(1000.0, 0.0, -500.0),
            Vec3::new(1000.0, 0.0, 500.0),
            5e-14,
        ),
        Some((0.0, 1.0))
    );
    let big_rot = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
        ObstacleShape::Box,
        Vec3::new(1000.0, 1.0, 1000.0),
        true,
    );
    let rot_face_pt = big_rot.axis_x * 1000.0;
    let rot_in = big_rot.axis_x * (1000.0_f32.next_down());
    assert!(big_rot.push_out_xz(rot_in, 1e-12).is_some());
    assert_eq!(
        big_rot.push_out_xz(rot_face_pt, 1e-12).is_some(),
        big_rot
            .blocked_interval_on_segment(rot_face_pt, rot_face_pt + big_rot.axis_x, 1e-12)
            .is_some()
    );
    let (rlo, rhi) = big_rot
        .blocked_interval_on_segment(rot_in, rot_in + big_rot.axis_x, 1e-12)
        .expect("rotated hx=1000 box strictly inside face with r=1e-12 must block");
    assert!(rlo == 0.0 && rhi > 0.0);

    // Pass 6 P1 #1 regressions: sloped Y-clipping where only one endpoint lies inside `[y_lo, y_hi]`
    // must preserve that endpoint bit-exactly (`push_out_xz` parity + `(a, b) <-> (b, a)` symmetry).
    let p54 = (1_u64 << 54) as f32;
    let p56 = (1_u64 << 56) as f32;
    for obs in [&zero_cyl, &zero_box] {
        let a = Vec3::new(100_000.0, 2.0, 0.0);
        let b = Vec3::new(1e-12, 1.0, 0.0);
        assert!(obs.push_out_xz(b, 1e-12).is_none());
        assert!(obs.blocked_interval_on_segment(a, b, 1e-12).is_none());
        assert!(obs.blocked_interval_on_segment(b, a, 1e-12).is_none());
    }
    for obs in [&cyl, &box_obs] {
        let a = Vec3::new(p54, 2.0, 0.0);
        let b = Vec3::new(1.4, 1.0, 0.0);
        assert!(obs.push_out_xz(b, r).is_some());
        let fwd = obs
            .blocked_interval_on_segment(a, b, r)
            .expect("sloped segment ending strictly inside obstacle at 2^54 scale must block");
        let rev = obs
            .blocked_interval_on_segment(b, a, r)
            .expect("reversed sloped segment starting strictly inside obstacle must block");
        assert!(fwd.0 < fwd.1 && fwd.1 == 1.0);
        assert!(rev.0 == 0.0 && rev.0 < rev.1);
    }
    let far_clear_a = Vec3::new(p56, 2.0, 0.0);
    let far_clear_b = Vec3::new(3.0, 1.0, 0.0);
    assert!(cyl.push_out_xz(far_clear_b, r).is_none());
    assert!(
        cyl.blocked_interval_on_segment(far_clear_a, far_clear_b, r)
            .is_none()
    );
    assert!(
        cyl.blocked_interval_on_segment(far_clear_b, far_clear_a, r)
            .is_none()
    );

    // Vieta single-root precision on extreme segment length (`start_in` barely inside -> tiny `t1`, not `f64::EPSILON`).
    let (v_lo, v_hi) = cyl
        .blocked_interval_on_segment(
            Vec3::new(1.5_f32.next_down(), 0.0, 0.0),
            Vec3::new(f32::MAX, 0.0, 0.0),
            r,
        )
        .expect("start_in departure to f32::MAX must block");
    assert!(v_lo == 0.0 && v_hi > 0.0 && v_hi < 1e-30);

    // Acute needle triangle (`vc`/`vb`/`va` cancellation: interior + outside all 3 edges), obtuse triangle,
    // extreme endpoint ratio, extreme `f32::MAX` vertices, and non-flat sloped 4-vertex quad `closest_point_on_poly`.
    let na = Vec3::ZERO;
    let nb = Vec3::new(100_000.0, 0.0, 0.0);
    let nc = Vec3::new(100_000.0, 0.0, 1e-3);
    let needle_pt =
        scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(50_000.0, 0.0, 1e-4), na, nb, nc);
    assert!(
        (needle_pt.x - 50_000.0).abs() <= 1e-4
            && needle_pt.y == 0.0
            && (needle_pt.z - 1e-4).abs() <= 1e-7,
        "acute needle interior point snapped off-surface to {needle_pt:?}"
    );
    // Outside edge `ab` (`vc <= 0`): snaps cleanly onto `z = 0.0`.
    let needle_ab =
        scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(50_000.0, 0.0, -1e-4), na, nb, nc);
    assert!((needle_ab.x - 50_000.0).abs() <= 1e-4 && needle_ab.z == 0.0);
    // Outside edge `ac` (`vb <= 0`): snaps onto hypotenuse `z ≈ 0.5e-3`.
    let needle_ac =
        scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(50_000.0, 0.0, 1e-3), na, nb, nc);
    assert!((needle_ac.x - 50_000.0).abs() <= 1e-2 && (needle_ac.z - 5e-4).abs() <= 1e-6);
    // Outside edge `bc` (`va <= 0`): snaps onto `x = 100_000, z = 5e-4`.
    let needle_bc =
        scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::new(100_001.0, 0.0, 5e-4), na, nb, nc);
    assert!((needle_bc.x - 100_000.0).abs() <= 1e-4 && (needle_bc.z - 5e-4).abs() <= 1e-7);

    let obtuse_pt = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::new(0.0, 2.0, 0.25),
        Vec3::ZERO,
        Vec3::new(-4.0, 0.0, 1.0),
        Vec3::new(4.0, 0.0, 1.0),
    );
    assert!((obtuse_pt - Vec3::new(0.0, 0.0, 0.25)).length() < 1e-6);
    let ratio_pt = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::ZERO,
        Vec3::new(1e38, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1e38, 0.0, 0.0),
    );
    assert_eq!(ratio_pt, Vec3::new(1.0, 0.0, 0.0));
    let max_vert_pt = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::ZERO,
        Vec3::new(f32::MAX, 0.0, 0.0),
        Vec3::new(0.0, f32::MAX, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    );
    assert!(
        (max_vert_pt - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-6,
        "extreme f32::MAX triangle should snap to nearest vertex (0,0,1), got {max_vert_pt:?}"
    );

    // Non-flat sloped 4-vertex quad exercising the triangle-fan loop (not the flat fast path).
    let sloped_quad = NavMesh::from_polys(
        vec![
            Vec3::new(-7.0, 0.0, -7.0),
            Vec3::new(-7.0, 0.0, 7.0),
            Vec3::new(7.0, 3.5, 7.0),
            Vec3::new(7.0, 3.5, -7.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();
    let sloped_on = Vec3::new(0.0, 1.75, 0.0);
    let (sq_pt, sq_d2) = sloped_quad.closest_point_on_poly(0, sloped_on);
    assert!(
        (sq_pt - sloped_on).length() <= 1e-6 && sq_d2 <= 1e-12,
        "sloped quad interior point drifted to {sq_pt:?} (d2={sq_d2})"
    );
    let (sq_far, sq_far_d2) = sloped_quad.closest_point_on_poly(0, Vec3::new(f32::MAX, 0.0, 0.0));
    assert!(
        (sq_far.x - 7.0).abs() <= 1e-4 && (sq_far.y - 3.5).abs() <= 1e-4 && sq_far.z.abs() <= 1e-4,
        "sloped quad far query snapped to {sq_far:?}"
    );
    assert!(sq_far_d2.is_infinite() && sq_far_d2.is_sign_positive());

    // 10. Pass 7 regressions: opposite-end 1-2 ULP slab inversions, cross-product perpendicular
    // circle distance (non-dyadic `25/39` cancellation), division-free open-AABB SAT, and
    // remaining Vieta / AABB branches (`b_half < 0`, `e_half > 0`, `end_in` at `f32::MAX`, `pa_under && qa_in`).
    let thin_open_box = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(1.0, 1.0, 1e-12),
        true,
    );
    for (name, obs, a, b, rad, expected_t) in [
        (
            "thin_wall 9/11 r=5e-14",
            &thin_wall,
            Vec3::new(0.0, 0.0, -9_000.0),
            Vec3::new(0.0, 0.0, 2_000.0),
            5e-14_f32,
            9.0_f64 / 11.0_f64,
        ),
        (
            "thin_wall 9/11 r=1e-16",
            &thin_wall,
            Vec3::new(0.0, 0.0, -9.0),
            Vec3::new(0.0, 0.0, 2.0),
            1e-16_f32,
            9.0_f64 / 11.0_f64,
        ),
        (
            "box_obs p54 9/11 r=0.5",
            &box_obs,
            Vec3::new(-9.0 * p54, 0.0, 0.0),
            Vec3::new(2.0 * p54, 0.0, 0.0),
            r,
            9.0_f64 / 11.0_f64,
        ),
        (
            "zero_cyl 25/39 r=1e-16",
            &zero_cyl,
            Vec3::new(-51_200.0, 0.0, 0.0),
            Vec3::new(28_672.0, 0.0, 0.0),
            1e-16_f32,
            25.0_f64 / 39.0_f64,
        ),
        (
            "zero_cyl 25/39 r=1e-12",
            &zero_cyl,
            Vec3::new(-51_200.0, 0.0, 0.0),
            Vec3::new(28_672.0, 0.0, 0.0),
            1e-12_f32,
            25.0_f64 / 39.0_f64,
        ),
        (
            "cyl p54 25/39 r=0.5",
            &cyl,
            Vec3::new(-25.0 * p54, 0.0, 0.0),
            Vec3::new(14.0 * p54, 0.0, 0.0),
            r,
            25.0_f64 / 39.0_f64,
        ),
        (
            "box_obs open r=0 (-4e16,4e16)",
            &box_obs,
            Vec3::new(-4e16, 0.0, 0.0),
            Vec3::new(4e16, 0.0, 0.0),
            0.0_f32,
            0.5_f64,
        ),
        (
            "thin_open_box r=0 (-100k,100k)",
            &thin_open_box,
            Vec3::new(0.0, 0.0, -100_000.0),
            Vec3::new(0.0, 0.0, 100_000.0),
            0.0_f32,
            0.5_f64,
        ),
    ] {
        let (lo, hi) = obs
            .blocked_interval_on_segment(a, b, rad)
            .unwrap_or_else(|| panic!("{name} (fwd): must block"));
        assert!(
            0.0 <= lo
                && lo < hi
                && hi <= 1.0
                && (lo as f64) <= expected_t
                && (hi as f64) >= expected_t,
            "{name} (fwd): expected interval enclosing {expected_t}, got ({lo}, {hi})"
        );
        let (rlo, rhi) = obs
            .blocked_interval_on_segment(b, a, rad)
            .unwrap_or_else(|| panic!("{name} (rev): must block"));
        let rev_t = 1.0_f64 - expected_t;
        assert!(
            0.0 <= rlo && rlo < rhi && rhi <= 1.0 && (rlo as f64) <= rev_t && (rhi as f64) >= rev_t,
            "{name} (rev): expected interval enclosing {rev_t}, got ({rlo}, {rhi})"
        );
    }

    // Vieta branches: `start_in && b_half < 0.0` (crossing center from inside),
    // `end_in && e_half > 0.0` (entering across center to inside), and `end_in` from `f32::MAX`.
    let (sb_lo, sb_hi) = cyl
        .blocked_interval_on_segment(Vec3::new(-0.5, 0.0, 0.0), Vec3::new(3.5, 0.0, 0.0), r)
        .expect("start_in crossing center must block");
    assert!(sb_lo == 0.0 && (sb_hi - 0.5).abs() <= 1e-6);
    let (ee_lo, ee_hi) = cyl
        .blocked_interval_on_segment(Vec3::new(-3.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0), r)
        .expect("end_in crossing center must block");
    assert!((ee_lo - 0.5).abs() <= 1e-6 && ee_hi == 1.0);
    let (ef_lo, ef_hi) = cyl
        .blocked_interval_on_segment(
            Vec3::new(f32::MAX, 0.0, 0.0),
            Vec3::new(1.5_f32.next_down(), 0.0, 0.0),
            r,
        )
        .expect("end_in arrival from f32::MAX must block");
    assert!(ef_lo < ef_hi && ef_hi == 1.0 && ef_lo >= 1.0_f32.next_down());

    // `exact_slab_axis_interval` / `exact_exp_open_aabb_interval` branch `v > 0 && p_under && q_in`:
    let (ua_lo, ua_hi) = big_box
        .blocked_interval_on_segment(
            Vec3::new(-1001.0, 0.0, 0.0),
            Vec3::new(-1000.0, 0.0, 0.0),
            5e-14,
        )
        .expect("hx=1000 box -X arrival with r=5e-14 must block");
    assert!(ua_lo < ua_hi && ua_hi == 1.0);

    // Negative miss checks for `zero_box` and `thin_wall` at `r = 1e-16` (offset by `2e-16`)
    // and rotated `box_obs` with asymmetric large coordinates.
    assert!(
        zero_box
            .blocked_interval_on_segment(
                Vec3::new(-2.0, 0.0, 2e-16),
                Vec3::new(2.0, 0.0, 2e-16),
                1e-16,
            )
            .is_none()
    );
    assert!(
        thin_wall
            .blocked_interval_on_segment(
                Vec3::new(-2000.0, 0.0, 2e-16),
                Vec3::new(2000.0, 0.0, 2e-16),
                1e-16,
            )
            .is_none()
    );
    let rot_asym = rot45_box
        .blocked_interval_on_segment(
            Vec3::new(-90_000.0, 0.0, -90_000.0),
            Vec3::new(20_000.0, 0.0, 20_000.0),
            r,
        )
        .expect("asymmetric large-coord diagonal crossing rotated box must block");
    assert!(
        rot_asym.0 < rot_asym.1
            && (rot_asym.0 as f64) <= 9.0 / 11.0
            && (rot_asym.1 as f64) >= 9.0 / 11.0
    );

    // 11. Pass 9 regressions: exact `orient2d_sign` open-AABB SAT counterexamples (eliminating
    // LHS `p × q` rounding false negatives & false positives), `clip_y_plane` exact `d_p == d_q`
    // tie symmetry, sub-ULP vertical-band crossings, and mutated huge `axis_x` overflow guard.
    let p52 = (1_u64 << 52) as f32;
    let m3p51 = -3.0 * ((1_u64 << 51) as f32);
    let p_m36 = 1.0 / ((1_u64 << 36) as f32);
    let p_m37 = 1.0 / ((1_u64 << 37) as f32);
    let h_m40 = 9.0 / ((1_u64 << 40) as f32);

    // Counterexample A: strict interior crossing that previously failed via `p × q` rounding.
    let ce_a_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, -1.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5625, 1.0, 0.5625),
        true,
    );
    let ce_a_p = Vec3::new(p52, 0.0, p52);
    let ce_a_q = Vec3::new(m3p51, 0.0, m3p51);
    assert!(
        ce_a_box
            .blocked_interval_on_segment(ce_a_p, ce_a_q, 0.0)
            .is_some(),
        "Counterexample A (fwd) must block"
    );
    assert!(
        ce_a_box
            .blocked_interval_on_segment(ce_a_q, ce_a_p, 0.0)
            .is_some(),
        "Counterexample A (rev) must block"
    );

    // Counterexample B (false positive): exact corner touch inside `MAX_NAV_COORD` must NOT block.
    let ce_b_fp_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, -p_m36),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(p_m37, 1.0, p_m37),
        true,
    );
    let ce_b_p = Vec3::new(65_536.0, 0.0, 65_536.0);
    let ce_b_q_fp = Vec3::new(-81_920.0, 0.0, -81_920.0);
    assert!(
        ce_b_fp_box
            .blocked_interval_on_segment(ce_b_p, ce_b_q_fp, 0.0)
            .is_none(),
        "Counterexample B exact corner touch (fwd) must not block"
    );
    assert!(
        ce_b_fp_box
            .blocked_interval_on_segment(ce_b_q_fp, ce_b_p, 0.0)
            .is_none(),
        "Counterexample B exact corner touch (rev) must not block"
    );

    // Counterexample B (false negative): scaled Counterexample A inside `MAX_NAV_COORD` must block.
    let ce_b_fn_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, -p_m36),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(h_m40, 1.0, h_m40),
        true,
    );
    let ce_b_q_fn = Vec3::new(-98_304.0, 0.0, -98_304.0);
    assert!(
        ce_b_fn_box
            .blocked_interval_on_segment(ce_b_p, ce_b_q_fn, 0.0)
            .is_some(),
        "Counterexample B scaled strict interior crossing (fwd) must block"
    );
    assert!(
        ce_b_fn_box
            .blocked_interval_on_segment(ce_b_q_fn, ce_b_p, 0.0)
            .is_some(),
        "Counterexample B scaled strict interior crossing (rev) must block"
    );

    // `clip_y_plane` exact `d_p == d_q` tie symmetry: commutative `0.5 * (a + b)` makes
    // `(a, b)` and `(b, a)` agree bit-exactly on both strict interior hits and exact rim touches.
    let tie_cyl = ObstacleFootprint::from_pose(
        Vec3::new(32_767.0, 0.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let tie_a = Vec3::new(65_536.0, 0.0, 0.0);
    let tie_b_hit = Vec3::new(-p_m37, 3.0, 0.0);
    let tie_fwd = tie_cyl
        .blocked_interval_on_segment(tie_a, tie_b_hit, r)
        .expect("exact d_p == d_q tie penetrating by 2^-38 (fwd) must block");
    let tie_rev = tie_cyl
        .blocked_interval_on_segment(tie_b_hit, tie_a, r)
        .expect("exact d_p == d_q tie penetrating by 2^-38 (rev) must block");
    assert_eq!(tie_fwd, (0.5_f32.next_down(), 0.5));
    assert_eq!(tie_rev, (0.5, 0.5_f32.next_up()));
    for tie_b_miss in [Vec3::new(0.0, 3.0, 0.0), Vec3::new(p_m37, 3.0, 0.0)] {
        assert!(
            tie_cyl
                .blocked_interval_on_segment(tie_a, tie_b_miss, r)
                .is_none(),
            "exact d_p == d_q tie grazing/outside rim (fwd) must not block"
        );
        assert!(
            tie_cyl
                .blocked_interval_on_segment(tie_b_miss, tie_a, r)
                .is_none(),
            "exact d_p == d_q tie grazing/outside rim (rev) must not block"
        );
    }

    // Sub-ULP vertical-band crossings (`t0 == t1` or `t0 > t1` in `f64` while `min(ay, by) < y_hi
    // && max(ay, by) > y_lo`) must still block for both Cylinder and Box, while misses stay `None`.
    for (name, obs) in [("cyl", &cyl), ("box", &box_obs)] {
        for (a, b, expected_t) in [
            (
                Vec3::new(0.0, -4e16, 0.0),
                Vec3::new(0.0, 4e16, 0.0),
                0.5_f64,
            ),
            (
                Vec3::new(-1.0, -4e16, 0.0),
                Vec3::new(1.0, 4e16, 0.0),
                0.5_f64,
            ),
            (
                Vec3::new(0.0, -9.0 * p54, 0.0),
                Vec3::new(0.0, 2.0 * p54, 0.0),
                9.0_f64 / 11.0_f64,
            ),
        ] {
            let (lo, hi) = obs
                .blocked_interval_on_segment(a, b, r)
                .unwrap_or_else(|| panic!("{name} sub-ULP Y crossing (fwd) must block"));
            assert!(
                0.0 <= lo
                    && lo < hi
                    && hi <= 1.0
                    && (lo as f64) <= expected_t
                    && (hi as f64) >= expected_t,
                "{name} sub-ULP Y crossing (fwd): expected enclosing {expected_t}, got ({lo}, {hi})"
            );
            let (rlo, rhi) = obs
                .blocked_interval_on_segment(b, a, r)
                .unwrap_or_else(|| panic!("{name} sub-ULP Y crossing (rev) must block"));
            let rev_t = 1.0_f64 - expected_t;
            assert!(
                0.0 <= rlo
                    && rlo < rhi
                    && rhi <= 1.0
                    && (rlo as f64) <= rev_t
                    && (rhi as f64) >= rev_t,
                "{name} sub-ULP Y crossing (rev): expected enclosing {rev_t}, got ({rlo}, {rhi})"
            );
        }
        assert!(
            obs.blocked_interval_on_segment(
                Vec3::new(2.0, -4e16, 0.0),
                Vec3::new(2.0, 4e16, 0.0),
                r,
            )
            .is_none(),
            "{name} sub-ULP Y miss control must not block"
        );
    }

    // Mutated huge `axis_x = (f32::MAX, 0, 0)` stays finite in `f64` (~1.16e77): crossing the
    // origin returns a finite interval enclosing `0.5`, while an outside segment returns `None`
    // (no NaN-to-`Some((0, 1))` leak or panic).
    let mut huge_axis_box = box_obs;
    huge_axis_box.axis_x = Vec3::new(f32::MAX, 0.0, 0.0);
    let (hlo, hhi) = huge_axis_box
        .blocked_interval_on_segment(
            Vec3::new(-f32::MAX, 0.0, 0.0),
            Vec3::new(f32::MAX, 0.0, 0.0),
            r,
        )
        .expect("mutated huge axis_x origin crossing must remain finite and block");
    assert!(0.0 <= hlo && hlo < hhi && hhi <= 1.0 && hlo <= 0.5 && hhi >= 0.5);
    assert!(
        huge_axis_box
            .blocked_interval_on_segment(
                Vec3::new(-f32::MAX, 0.0, 2.0),
                Vec3::new(f32::MAX, 0.0, 2.0),
                r,
            )
            .is_none(),
        "mutated huge axis_x outside segment must return None"
    );
}

#[test]
fn exact_expansion_obstacle_and_surface_precision_regressions() {
    let p54 = (1_u64 << 54) as f32;
    let p55 = (1_u64 << 55) as f32;
    let p_m38 = 1.0 / ((1_u64 << 38) as f32);
    let p_m39 = 1.0 / ((1_u64 << 39) as f32);
    let p_m40 = 1.0 / ((1_u64 << 40) as f32);

    // P0-1: Box local-frame subtraction must not pre-round `sa - center` or rotation dot products
    // before exact open-AABB SAT (both false positive and false negative inside `MAX_NAV_COORD`).
    let diag_a = Vec3::new(65_536.0, 0.0, 65_536.0);
    let diag_b = Vec3::new(-65_536.0, 0.0, -65_536.0);
    let fp_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, -p_m38),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(p_m39, 1.0, p_m39),
        true,
    );
    assert!(
        fp_box
            .blocked_interval_on_segment(diag_a, diag_b, 0.0)
            .is_none()
    );
    assert!(
        fp_box
            .blocked_interval_on_segment(diag_b, diag_a, 0.0)
            .is_none()
    );

    let fn_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, 3.0 * p_m38),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(7.0 * p_m40, 1.0, 7.0 * p_m40),
        true,
    );
    assert!(
        fn_box
            .blocked_interval_on_segment(diag_a, diag_b, 0.0)
            .is_some()
    );
    assert!(
        fn_box
            .blocked_interval_on_segment(diag_b, diag_a, 0.0)
            .is_some()
    );

    // Rotated 45-degree box with sub-ULP center offset along `z`: strict hit vs exact miss control.
    let rot_hit_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, 3.0 * p_m38),
        quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
        ObstacleShape::Box,
        Vec3::new(3.0 * p_m38, 1.0, 3.0 * p_m38),
        true,
    );
    assert!(
        rot_hit_box
            .blocked_interval_on_segment(diag_a, diag_b, 0.0)
            .is_some()
    );
    assert!(
        rot_hit_box
            .blocked_interval_on_segment(diag_b, diag_a, 0.0)
            .is_some()
    );
    let rot_miss_box = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, 3.0 * p_m38),
        quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
        ObstacleShape::Box,
        Vec3::new(p_m39, 1.0, p_m39),
        true,
    );
    assert!(
        rot_miss_box
            .blocked_interval_on_segment(diag_a, diag_b, 0.0)
            .is_none()
    );
    assert!(
        rot_miss_box
            .blocked_interval_on_segment(diag_b, diag_a, 0.0)
            .is_none()
    );

    // P0-2: Exact open-disk predicates eliminate `p - c` cancellation and `cross` rounding
    // false negatives & false positives across Cylinder, zero_cyl, and zero_box.
    let r_hit = 9.0 * p_m40;
    let r_miss = p_m39;
    let hit_center = Vec3::new(0.0, 0.0, 3.0 * p_m38);
    let miss_center = Vec3::new(0.0, 0.0, p_m38);
    for (name, obs, rad) in [
        (
            "cyl hit",
            ObstacleFootprint::from_pose(
                hit_center,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(r_hit, 1.0, r_hit),
                true,
            ),
            0.0_f32,
        ),
        (
            "zero_cyl hit",
            ObstacleFootprint::from_pose(
                hit_center,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.0, 1.0, 0.0),
                true,
            ),
            r_hit,
        ),
        (
            "zero_box hit",
            ObstacleFootprint::from_pose(
                hit_center,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.0, 1.0, 0.0),
                true,
            ),
            r_hit,
        ),
    ] {
        assert!(
            obs.blocked_interval_on_segment(diag_a, diag_b, rad)
                .is_some(),
            "{name} (fwd) must block"
        );
        assert!(
            obs.blocked_interval_on_segment(diag_b, diag_a, rad)
                .is_some(),
            "{name} (rev) must block"
        );
    }
    for (name, obs, rad) in [
        (
            "cyl miss",
            ObstacleFootprint::from_pose(
                miss_center,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(r_miss, 1.0, r_miss),
                true,
            ),
            0.0_f32,
        ),
        (
            "zero_cyl miss",
            ObstacleFootprint::from_pose(
                miss_center,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.0, 1.0, 0.0),
                true,
            ),
            r_miss,
        ),
        (
            "zero_box miss",
            ObstacleFootprint::from_pose(
                miss_center,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.0, 1.0, 0.0),
                true,
            ),
            r_miss,
        ),
    ] {
        assert!(
            obs.blocked_interval_on_segment(diag_a, diag_b, rad)
                .is_none(),
            "{name} (fwd) must not block"
        );
        assert!(
            obs.blocked_interval_on_segment(diag_b, diag_a, rad)
                .is_none(),
            "{name} (rev) must not block"
        );
    }
    // P0-2 Counterexample C: normal-scale cylinder (`hr = 2.0, r = 0.5`) at `p54`.
    let p54_cyl = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, 3.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.0, 1.0, 2.0),
        true,
    );
    let p54_a = Vec3::new(p54, 0.0, p54);
    let p54_b = Vec3::new(-p54, 0.0, -p54);
    assert!(
        p54_cyl
            .blocked_interval_on_segment(p54_a, p54_b, 0.5)
            .is_some()
    );
    assert!(
        p54_cyl
            .blocked_interval_on_segment(p54_b, p54_a, 0.5)
            .is_some()
    );

    // P0-3: Symmetric `proj_p`/`proj_q` checks eliminate `(a, b)` vs `(b, a)` asymmetry.
    for (name, obs, rad) in [
        (
            "cyl p0-3",
            ObstacleFootprint::from_pose(
                miss_center,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(p_m38, 1.0, p_m38),
                true,
            ),
            0.0_f32,
        ),
        (
            "zero_cyl p0-3",
            ObstacleFootprint::from_pose(
                miss_center,
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.0, 1.0, 0.0),
                true,
            ),
            p_m38,
        ),
        (
            "zero_box p0-3",
            ObstacleFootprint::from_pose(
                miss_center,
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.0, 1.0, 0.0),
                true,
            ),
            p_m38,
        ),
    ] {
        let fwd = obs
            .blocked_interval_on_segment(diag_a, Vec3::ZERO, rad)
            .unwrap_or_else(|| panic!("{name} (fwd) must block"));
        let rev = obs
            .blocked_interval_on_segment(Vec3::ZERO, diag_a, rad)
            .unwrap_or_else(|| panic!("{name} (rev) must block"));
        assert!(fwd.0 < fwd.1 && fwd.1 == 1.0, "{name} fwd={fwd:?}");
        assert!(rev.0 == 0.0 && rev.0 < rev.1, "{name} rev={rev:?}");
    }
    let p55_cyl = ObstacleFootprint::from_pose(
        Vec3::new(0.0, 0.0, 1.5),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    let p55_a = Vec3::new(p55, 0.0, p55);
    let p55_fwd = p55_cyl
        .blocked_interval_on_segment(p55_a, Vec3::ZERO, 0.5)
        .expect("p55 cyl (fwd) must block");
    let p55_rev = p55_cyl
        .blocked_interval_on_segment(Vec3::ZERO, p55_a, 0.5)
        .expect("p55 cyl (rev) must block");
    assert!(p55_fwd.0 < p55_fwd.1 && p55_fwd.1 == 1.0);
    assert!(p55_rev.0 == 0.0 && p55_rev.0 < p55_rev.1);

    // P2-1: `big_cyl` (`hr = 1000.0, r = 5e-14`) no longer absorbs tiny `r` into `hr + r`.
    let big_cyl = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1000.0, 1.0, 1000.0),
        true,
    );
    let rim_pt = Vec3::new(1000.0, 0.0, 0.0);
    assert!(big_cyl.push_out_xz(rim_pt, 0.0).is_none());
    let (push_n, push_d) = big_cyl
        .push_out_xz(rim_pt, 5e-14)
        .expect("hr=1000 cylinder must detect 5e-14 radius overlap at rim");
    assert!(push_n.x > 0.99 && push_d > 0.0 && push_d <= 1e-13);
    let (clo, chi) = big_cyl
        .blocked_interval_on_segment(rim_pt, Vec3::new(1001.0, 0.0, 0.0), 5e-14)
        .expect("hr=1000 cylinder departure with r=5e-14 must block");
    assert!(clo == 0.0 && chi > 0.0);

    // P2-2, P2-3, P2-5: Non-vacuous flat-polygon boundary rejection, `-0.0` canonicalization,
    // and `±Inf` / non-finite vertex guards in `closest_point_on_poly` / `closest_point_on_triangle_3d`.
    let thin_edge_mesh = NavMesh::from_triangles(
        vec![
            Vec3::new(0.0, 0.0, p_m38),
            Vec3::new(0.0, 0.0, 65_536.0),
            Vec3::new(65_536.0, 0.0, 65_536.0),
        ],
        &[[0, 1, 2]],
    )
    .unwrap();
    let outside_q = Vec3::new(32_768.0, 0.0, 32_768.0 - 0.0625);
    let (edge_pt, edge_d2) = thin_edge_mesh.closest_point_on_poly(0, outside_q);
    assert!(
        edge_d2 > 0.0 && edge_pt != outside_q && edge_pt.is_finite(),
        "outside diagonal query must project onto boundary edge, got pt={edge_pt:?} d2={edge_d2}"
    );

    for bad_pt in [
        Vec3::new(f32::INFINITY, 0.0, 0.0),
        Vec3::new(f32::NEG_INFINITY, 0.0, 0.0),
    ] {
        let (pt, d2) = thin_edge_mesh.closest_point_on_poly(0, bad_pt);
        assert!(pt.x.is_nan() && pt.y.is_nan() && pt.z.is_nan() && d2.is_nan());
        let tri_pt = scrim_nav::mesh::closest_point_on_triangle_3d(
            bad_pt,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
        );
        assert!(tri_pt.x.is_nan() && tri_pt.y.is_nan() && tri_pt.z.is_nan());
    }
    for (ta, tb, tc) in [
        (
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
        ),
        (
            Vec3::ZERO,
            Vec3::new(0.0, f32::INFINITY, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
        ),
        (
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, f32::NEG_INFINITY),
        ),
    ] {
        let tri_pt = scrim_nav::mesh::closest_point_on_triangle_3d(Vec3::ZERO, ta, tb, tc);
        assert!(tri_pt.x.is_nan() && tri_pt.y.is_nan() && tri_pt.z.is_nan());
    }
    let flat_neg_zero = scrim_nav::mesh::closest_point_on_triangle_3d(
        Vec3::new(0.25, 0.5, 0.25),
        Vec3::new(0.0, -0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
    );
    assert_eq!(flat_neg_zero.y.to_bits(), 0.0_f32.to_bits());
}

fn build_issue_268_corridor(n: u32) -> NavMesh {
    let mut v = Vec::with_capacity((n as usize + 1) * 2);
    for i in 0..=n {
        let x = i as f32 * 128.0 / n as f32;
        v.push(Vec3::new(x, 0.0, 0.0));
        v.push(Vec3::new(x, 0.0, 16.0));
    }
    let polygons = (0..n)
        .map(|i| {
            let a = i * 2;
            PolyInput::new(vec![a, a + 1, a + 3, a + 2])
        })
        .collect::<Vec<_>>();
    NavMesh::from_polys(v, &polygons).expect("corridor NavMesh")
}

fn build_issue_268_clutter(shape: ObstacleShape) -> Vec<ObstacleFootprint> {
    (0..64)
        .map(|i| {
            ObstacleFootprint::from_pose(
                Vec3::new(1.0 + 2.0 * i as f32, 0.0, 2.0 + (i % 3) as f32),
                Quat::IDENTITY,
                shape,
                Vec3::splat(0.48),
                true,
            )
        })
        .collect()
}

#[test]
fn issue_268_clear_corridor_off_route_clutter_matches_unobstructed() {
    let a = Vec3::new(1.0, 0.0, 12.0);
    let b = Vec3::new(127.0, 0.0, 12.0);
    let diag_a = Vec3::new(1.0, 0.0, 6.0);
    let diag_b = Vec3::new(127.0, 0.0, 15.0);
    for n in [1u32, 32] {
        let mesh = build_issue_268_corridor(n);
        for shape in [ObstacleShape::Cylinder, ObstacleShape::Box] {
            let obstacles = build_issue_268_clutter(shape);
            for count in [0usize, 8, 64] {
                let query = PathQuery {
                    obstacles: &obstacles[..count],
                    ..Default::default()
                };
                let path = find_path(&mesh, a, b, &query).expect("find_path");
                assert_eq!(path.status, PathStatus::Complete);
                assert_eq!(path.waypoints, vec![a, b]);
                let diag_path = find_path(&mesh, diag_a, diag_b, &query).expect("diag find_path");
                assert_eq!(diag_path.status, PathStatus::Complete);
                assert_eq!(diag_path.waypoints, vec![diag_a, diag_b]);
            }
            for obs in &obstacles {
                assert!(obs.blocked_interval_on_segment(a, b, 0.4).is_none());
                assert!(
                    obs.blocked_interval_on_segment(diag_a, diag_b, 0.4)
                        .is_none()
                );
                assert!(obs.push_out_xz(a, 0.4).is_none());
            }
        }
    }
}

#[test]
#[ignore = "manual release perf check: cargo test --release -p scrim-nav --test nav_determinism_and_queries issue_268_clear_corridor_release_bench -- --ignored --nocapture"]
fn issue_268_clear_corridor_release_bench() {
    use std::hint::black_box;
    use std::time::Instant;

    let a = Vec3::new(1.0, 0.0, 12.0);
    let b = Vec3::new(127.0, 0.0, 12.0);
    for n in [1u32, 32] {
        let mesh = build_issue_268_corridor(n);
        for shape in [ObstacleShape::Cylinder, ObstacleShape::Box] {
            let obstacles = build_issue_268_clutter(shape);
            for count in [0usize, 8, 64] {
                let query = PathQuery {
                    obstacles: &obstacles[..count],
                    ..Default::default()
                };
                let path = find_path(&mesh, a, b, &query).expect("find_path");
                assert_eq!(path.status, PathStatus::Complete);
                assert_eq!(path.waypoints, vec![a, b]);
                // Warmup batch before timed samples.
                for _ in 0..25 {
                    black_box(
                        find_path(
                            black_box(&mesh),
                            black_box(a),
                            black_box(b),
                            black_box(&query),
                        )
                        .expect("find_path"),
                    );
                }
                let mut samples = Vec::with_capacity(11);
                for _ in 0..11 {
                    let start = Instant::now();
                    for _ in 0..25 {
                        black_box(
                            find_path(
                                black_box(&mesh),
                                black_box(a),
                                black_box(b),
                                black_box(&query),
                            )
                            .expect("find_path"),
                        );
                    }
                    samples.push(start.elapsed().as_nanos() / 25);
                }
                samples.sort_unstable();
                println!(
                    "clear_corridor polygons={n} obstacles={count} kind={shape:?} median_ns={} min_ns={} max_ns={}",
                    samples[5], samples[0], samples[10]
                );
            }
            // Per-call off-route `blocked_interval_on_segment` probe (after warmup).
            for obs in &obstacles {
                black_box(obs.blocked_interval_on_segment(black_box(a), black_box(b), 0.4));
            }
            let mut probe = Vec::with_capacity(11);
            for _ in 0..11 {
                let start = Instant::now();
                for _ in 0..200 {
                    for obs in &obstacles {
                        black_box(obs.blocked_interval_on_segment(black_box(a), black_box(b), 0.4));
                    }
                }
                probe.push(start.elapsed().as_nanos() / (200 * obstacles.len() as u128));
            }
            probe.sort_unstable();
            println!(
                "blocked_interval_probe kind={shape:?} median_ns={} min_ns={} max_ns={}",
                probe[5], probe[0], probe[10]
            );
        }
    }
}

#[test]
fn issue_265_multi_poly_obstacle_routing_and_wall_sealing() {
    let assert_path_clear_and_on_mesh = |mesh: &NavMesh,
                                         path: &scrim_nav::NavPath,
                                         obstacles: &[ObstacleFootprint],
                                         r: f32| {
        assert!(
            path.waypoints.len() >= 2,
            "expected >= 2 waypoints, got {:?}",
            path.waypoints
        );
        for ab in path.waypoints.windows(2) {
            for obs in obstacles {
                if obs.blocks_path {
                    assert!(
                        obs.blocked_interval_on_segment(ab[0], ab[1], r).is_none(),
                        "waypoint segment {:?} -> {:?} penetrated blocking obstacle {obs:?} (full path: {:?})",
                        ab[0],
                        ab[1],
                        path.waypoints
                    );
                }
            }
            let start_np = nearest_point(mesh, ab[0], 0.5, 0xffff_ffff)
                .unwrap()
                .expect("waypoint on mesh");
            assert!(
                start_np.dist_sq <= 1e-4,
                "waypoint {:?} drifted off navmesh (dist_sq={})",
                ab[0],
                start_np.dist_sq
            );
            let hit = raycast_nav(mesh, start_np, ab[1], 0xffff_ffff).unwrap();
            assert!(
                !hit.hit_wall && (hit.point - ab[1]).length_squared() <= 1e-3,
                "segment {:?} -> {:?} left walkable navmesh (hit={hit:?})",
                ab[0],
                ab[1]
            );
        }
    };

    // 1. Exact Issue #265 repro: flat floor [-5, 7] x [-5, 5], 1 poly vs 2 polys split at x = 3,
    //    sealing wall at x = 0 (`half_extents = (0.5, 1.0, 6.0)`), start (-4,0,0), goal (6,0,0).
    let p = |x, z| Vec3::new(x, 0.0, z);
    let v = vec![
        p(-5.0, -5.0),
        p(-5.0, 5.0),
        p(3.0, 5.0),
        p(3.0, -5.0),
        p(7.0, 5.0),
        p(7.0, -5.0),
    ];
    let wall = NavObstacle::cuboid(0.5, 1.0, 6.0);
    let wall_fp = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        wall.kind,
        wall.half_extents,
        wall.blocks_path,
    );
    let single_floor = NavMesh::from_polys(v.clone(), &[PolyInput::new(vec![0, 1, 4, 5])]).unwrap();
    let split_floor = NavMesh::from_polys(
        v.clone(),
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    for mesh in [&single_floor, &split_floor] {
        // Forward (wall in start poly) and reversed (wall in goal poly) must BOTH be Unreachable.
        for (s, g) in [(p(-4.0, 0.0), p(6.0, 0.0)), (p(6.0, 0.0), p(-4.0, 0.0))] {
            let path = find_path(
                mesh,
                s,
                g,
                &PathQuery {
                    agent_radius: 0.4,
                    obstacles: &[wall_fp],
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                path.status,
                PathStatus::Unreachable,
                "sealed wall across floor must return Unreachable for {s:?} -> {g:?}"
            );
            assert!(path.waypoints.is_empty());
        }
    }

    // Exact Issue #265 plugin run at 30 Hz: split-floor agent must become Unreachable (never stuck Moving).
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(split_floor.clone());
        let wall_ent = sim.world.spawn();
        sim.world
            .insert(wall_ent, Transform::from_translation(Vec3::ZERO));
        sim.world.insert(wall_ent, wall);
        let agent_ent = sim.world.spawn();
        sim.world
            .insert(agent_ent, Transform::from_translation(p(-4.0, 0.0)));
        sim.world
            .insert(agent_ent, NavAgent::new(0.4, 3.0).with_target(p(6.0, 0.0)));
        sim.steps(10).unwrap();
        let ag_status = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(agent_ent)
            .unwrap()
            .status;
        assert_eq!(
            ag_status,
            NavAgentStatus::Unreachable,
            "30 Hz split-floor sealed-wall agent must report Unreachable, got {:?}",
            ag_status
        );
    }

    // 2. Exact Issue #265 unit-cylinder variant on split two-poly floor: Complete, detouring cleanly.
    let cyl_fp = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    for (s, g) in [(p(-4.0, 0.0), p(6.0, 0.0)), (p(6.0, 0.0), p(-4.0, 0.0))] {
        let path = find_path(
            &split_floor,
            s,
            g,
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &[cyl_fp],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(path.status, PathStatus::Complete);
        assert!(
            path.waypoints.len() >= 3,
            "split-floor cylinder path must detour around footprint, got {:?}",
            path.waypoints
        );
        assert_path_clear_and_on_mesh(&split_floor, &path, &[cyl_fp], 0.4);
    }

    // 3. Sealing wall wholly inside an intermediate corridor polygon (`poly 1` of 3-poly strip).
    let three_strip = NavMesh::from_polys(
        vec![
            p(-6.0, -4.0),
            p(-6.0, 4.0),
            p(-2.0, 4.0),
            p(-2.0, -4.0),
            p(2.0, 4.0),
            p(2.0, -4.0),
            p(6.0, 4.0),
            p(6.0, -4.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
            PolyInput::new(vec![5, 4, 6, 7]),
        ],
    )
    .unwrap();
    let mid_wall = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 5.0),
        true,
    );
    let mid_blocked = find_path(
        &three_strip,
        p(-5.0, 0.0),
        p(5.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[mid_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        mid_blocked.status,
        PathStatus::Unreachable,
        "sealing wall wholly inside middle corridor polygon must return Unreachable"
    );

    // 4. Partial wall with a narrow north gap (requiring edge-projected corner inside split poly)
    //    AND rotated 45-degree partial wall inside split poly.
    let partial_wall = ObstacleFootprint::from_pose(
        p(0.0, -1.5),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 1.0, 6.0), // z in [-7.5, +4.5] -> inflated z_max = 4.9 inside z_max = 5.0!
        true,
    );
    let narrow_path = find_path(
        &split_floor,
        p(-4.0, 0.0),
        p(6.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[partial_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        narrow_path.status,
        PathStatus::Complete,
        "0.1 m clearance gap at north edge of split poly must remain passable via projected corner"
    );
    assert_path_clear_and_on_mesh(&split_floor, &narrow_path, &[partial_wall], 0.4);

    let rot_wall = ObstacleFootprint::from_pose(
        p(0.0, -1.0),
        quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 2.2),
        true,
    );
    let rot_path = find_path(
        &split_floor,
        p(-4.0, 0.0),
        p(6.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[rot_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rot_path.status, PathStatus::Complete);
    assert_path_clear_and_on_mesh(&split_floor, &rot_path, &[rot_wall], 0.4);

    // 5. Goal strictly inside blocking obstacle on a DIFFERENT polygon (and start inside obstacle).
    let goal_blocker = ObstacleFootprint::from_pose(
        p(6.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let goal_in_obs = find_path(
        &split_floor,
        p(-4.0, 0.0),
        p(6.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[goal_blocker],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(goal_in_obs.status, PathStatus::Unreachable);
    let start_in_obs = find_path(
        &split_floor,
        p(6.0, 0.0),
        p(-4.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[goal_blocker],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(start_in_obs.status, PathStatus::Unreachable);

    // 6. Re-entering a dirty split polygon via a side bypass corridor (`poly 0 -> 1 -> 2 -> 3 -> 0`).
    //    Poly 0 is `[-5, 5] x [-2, 2]`, sealed vertically at x = 0 by a box across z in [-2, 2].
    //    Side corridor loops north: Poly 1 `[-5, -2] x [2, 6]`, Poly 2 `[-2, 2] x [2, 6]`,
    //    Poly 3 `[2, 5] x [2, 6]` connecting back into Poly 0 on the right side of the wall!
    let loop_mesh = NavMesh::from_polys(
        vec![
            p(-5.0, -2.0), // 0
            p(-5.0, 2.0),  // 1
            p(-2.0, 2.0),  // 2
            p(2.0, 2.0),   // 3
            p(5.0, 2.0),   // 4
            p(5.0, -2.0),  // 5
            p(-5.0, 6.0),  // 6
            p(-2.0, 6.0),  // 7
            p(2.0, 6.0),   // 8
            p(5.0, 6.0),   // 9
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3, 4, 5]), // poly 0 (bottom hall, 3 north portals)
            PolyInput::new(vec![1, 6, 7, 2]),       // poly 1 (NW corner)
            PolyInput::new(vec![2, 7, 8, 3]),       // poly 2 (north bridge)
            PolyInput::new(vec![3, 8, 9, 4]),       // poly 3 (NE corner)
        ],
    )
    .unwrap();
    // 6a. Re-entering a dirty split polygon through TWO gaps of the SAME shared portal (`[0, 2, 0]`):
    //     `hall_wall` (`hx=0.4`, inflated `[-0.8, 0.8]`) seals `poly 0` (`z in [-2, 2]`), leaving
    //     west/east gaps on portal `(2, 3)` (`x in [-2, 2]`). Multi-gap portal-keyed A* finds the
    //     strictly shorter `[0, 2, 0]` bypass around the tip of the wall inside `poly 2`!
    let hall_wall = ObstacleFootprint::from_pose(
        p(0.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 2.5),
        true,
    );
    let short_bypass = find_path(
        &loop_mesh,
        p(-4.0, 0.0),
        p(4.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[hall_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(short_bypass.status, PathStatus::Complete);
    assert_eq!(short_bypass.poly_corridor, vec![0, 2, 0]);
    assert_path_clear_and_on_mesh(&loop_mesh, &short_bypass, &[hall_wall], 0.4);

    // 6b. Re-entering a dirty split polygon via the outer side bypass corridor (`[0, 1, 2, 3, 0]`):
    //     `wide_hall_wall` (`hx=2.0`) seals BOTH `poly 0` AND the entire center portal `(2, 3)`,
    //     forcing A* through `poly 1 -> poly 2 -> poly 3` and back into `poly 0` on the far side!
    let wide_hall_wall = ObstacleFootprint::from_pose(
        p(0.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(2.0, 1.0, 2.5),
        true,
    );
    let bypass_path = find_path(
        &loop_mesh,
        p(-4.0, 0.0),
        p(4.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[wide_hall_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        bypass_path.status,
        PathStatus::Complete,
        "portal-keyed A* must exit poly 0 via NW portal, bypass via north corridor, and re-enter poly 0"
    );
    assert_eq!(bypass_path.poly_corridor, vec![0, 1, 2, 3, 0]);
    assert_path_clear_and_on_mesh(&loop_mesh, &bypass_path, &[wide_hall_wall], 0.4);

    // 7. Multi-gap split portal: portal at x = 0 (`z in [-5, 5]`) is split by a pillar at `(0, 0, -1)`
    //    into a WIDER north gap (`z in [0.4, 5.0]`) and a NARROWER south gap (`z in [-5.0, -2.4]`).
    //    A horizontal wall in poly 1 along `z = -1.0` (`x in [0, 5]`) seals the north gap off from
    //    `goal = (4.0, 0.0, -4.0)`! A* must track BOTH gaps and route through the narrower south gap.
    let split_portal_mesh = NavMesh::from_polys(
        vec![
            p(-5.0, -5.0),
            p(-5.0, 5.0),
            p(0.0, 5.0),
            p(0.0, -5.0),
            p(5.0, 5.0),
            p(5.0, -5.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    let portal_pillar = ObstacleFootprint::from_pose(
        p(0.0, -1.0),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    let inner_divider = ObstacleFootprint::from_pose(
        p(2.5, -1.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(2.8, 1.0, 0.4),
        true,
    );
    let multi_gap_obs = [portal_pillar, inner_divider];
    let south_gap_path = find_path(
        &split_portal_mesh,
        p(-4.0, 0.0),
        p(4.0, -4.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &multi_gap_obs,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        south_gap_path.status,
        PathStatus::Complete,
        "A* must route through the narrower south portal gap when the wider north gap is sealed"
    );
    assert_path_clear_and_on_mesh(&split_portal_mesh, &south_gap_path, &multi_gap_obs, 0.4);

    // 8. Multi-obstacle chicane / S-curve inside one polygon of a two-polygon floor.
    let baffle_1 = ObstacleFootprint::from_pose(
        p(-2.0, -1.5),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 3.8), // blocks z in [-5.3, 2.3], leaves north gap z in [2.7, 5.0]
        true,
    );
    let baffle_2 = ObstacleFootprint::from_pose(
        p(0.8, 1.5),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 3.8), // blocks z in [-2.3, 5.3], leaves south gap z in [-5.0, -2.7]
        true,
    );
    let chicane_obs = [baffle_1, baffle_2];
    let chicane_path = find_path(
        &split_floor,
        p(-4.2, -3.5),
        p(6.0, 3.5),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &chicane_obs,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        chicane_path.status,
        PathStatus::Complete,
        "O(V^2) Dijkstra leg solver must navigate 2-baffle S-curve inside poly 0"
    );
    assert_path_clear_and_on_mesh(&split_floor, &chicane_path, &chicane_obs, 0.4);

    // 9. Partial path with obstacle sitting directly on frontier polygon's center must stay obstacle-free.
    let center_blocker = ObstacleFootprint::from_pose(
        p(0.0, 0.0), // exact center of poly 1 (`[-2, 2] x [-4, 4]`)
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(1.0, 1.0, 1.0),
        true,
    );
    let partial_obs_path = find_path(
        &three_strip,
        p(-5.0, 0.0),
        p(5.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            max_expansions: 2,
            obstacles: &[center_blocker],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(partial_obs_path.status, PathStatus::Partial);
    assert_path_clear_and_on_mesh(&three_strip, &partial_obs_path, &[center_blocker], 0.4);

    // 10. Poisoned `bound_radius_xz = 0.0` and scaled/sheared Box axes must never bypass broadphase,
    //     while `blocks_path = false` must not block the split floor.
    let mut poisoned_wall = wall_fp;
    poisoned_wall.bound_radius_xz = 0.0;
    poisoned_wall.axis_x = Vec3::new(0.25, 0.0, 0.0); // non-unit axis -> wider in world X (`±2.0` uninflated, `±3.6` inflated)
    let poisoned_res = find_path(
        &split_floor,
        p(-4.0, 0.0),
        p(6.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[poisoned_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        poisoned_res.status,
        PathStatus::Unreachable,
        "poisoned bound_radius_xz=0 and non-unit box axes must still seal the split floor"
    );

    let mut non_blocking_wall = wall_fp;
    non_blocking_wall.blocks_path = false;
    let non_blocking_res = find_path(
        &split_floor,
        p(-4.0, 0.0),
        p(6.0, 0.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[non_blocking_wall],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(non_blocking_res.status, PathStatus::Complete);
    assert_eq!(non_blocking_res.waypoints, vec![p(-4.0, 0.0), p(6.0, 0.0)]);

    // 11. Stepped multi-level portal (y=0.0 -> y=0.4) with an obstacle resting ONLY on the upper
    //     step (`min_y = 0.6 -> y_lo = 0.1 > 0.0`, so clean on lower poly, dirty on upper poly):
    //     must route through the open side of the step and stay obstacle-free both in 3D AND when
    //     projected onto each deck's walkable surface (`snap_to_surface = true`), even for far goals.
    let mut step_builder = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        cell_height: 0.1,
        agent_radius: 0.4,
        agent_height: 1.8,
        max_climb: 0.45,
        max_slope_deg: 45.0,
        max_cells: 16_384,
    });
    step_builder
        .add_ground_plane(0.0, 10.0, 0.0, 10.0, 0.0)
        .unwrap();
    step_builder
        .add_box(
            Vec3::new(7.5, 0.2, 5.0),
            Vec3::new(2.5, 0.2, 5.0),
            Quat::IDENTITY,
        )
        .unwrap();
    let step_mesh = step_builder.build().unwrap();
    // Obstacle starts at y=0.6 (`y_lo = 0.1 > 0.0`) right at the center of the step seam `x = 5.0, z = 5.0`.
    let mut upper_step_obs = ObstacleFootprint::from_pose(
        Vec3::new(5.2, 1.1, 5.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 0.5, 1.5),
        true,
    );
    upper_step_obs.min_y = 0.6;
    upper_step_obs.max_y = 1.6;
    for goal_x in [8.5_f32, 9.5_f32] {
        let step_path = find_path(
            &step_mesh,
            Vec3::new(2.0, 0.0, 5.0),
            Vec3::new(goal_x, 0.4, 5.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &[upper_step_obs],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            step_path.status,
            PathStatus::Complete,
            "agent must climb around an upper-step obstacle on a stepped portal (goal_x={goal_x})"
        );
        for ab in step_path.waypoints.windows(2) {
            assert!(
                upper_step_obs
                    .blocked_interval_on_segment(ab[0], ab[1], 0.4)
                    .is_none(),
                "stepped portal path segment {:?} -> {:?} penetrated upper-step obstacle",
                ab[0],
                ab[1]
            );
            let dx = ab[1].x - ab[0].x;
            let dz = ab[1].z - ab[0].z;
            if dx * dx + dz * dz > 1e-8 {
                for s in 0..=24 {
                    let pt = ab[0].lerp(ab[1], s as f32 / 24.0);
                    let np = nearest_point(&step_mesh, pt, 2.0, u32::MAX)
                        .unwrap()
                        .expect("stepped path point must project onto navmesh");
                    assert!(
                        upper_step_obs.push_out_xz(np.pos, 0.4).is_none(),
                        "surface-snapped point {:?} (from {:?} -> {:?}) penetrated upper-step obstacle",
                        np.pos,
                        ab[0],
                        ab[1]
                    );
                }
            }
        }
    }

    // 12. Mud-avoidance corridor with an interior obstacle forcing `shortcut_safe_chain`:
    //     Central mud quad `[0, 6] x [0, 4]` has `cost_mul = 20.0`; clean road loops around it
    //     at `z in [4, 8]`, with a pillar at `(3.0, 4.8)` blocking the `z = 4.0` funnel chord so
    //     `shortcut_safe_chain` runs. Shortcutting must stay strictly inside the clean road corridor
    //     and never cut through the mud quad along ANY segment!
    let mud_mesh = NavMesh::from_polys(
        vec![
            p(-4.0, 0.0), // 0
            p(-4.0, 4.0), // 1
            p(0.0, 4.0),  // 2
            p(0.0, 0.0),  // 3
            p(6.0, 4.0),  // 4
            p(6.0, 0.0),  // 5
            p(10.0, 4.0), // 6
            p(10.0, 0.0), // 7
            p(-4.0, 8.0), // 8
            p(0.0, 8.0),  // 9
            p(6.0, 8.0),  // 10
            p(10.0, 8.0), // 11
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),                    // 0: west start
            PolyInput::new(vec![3, 2, 4, 5]).with_area(2, 20.0), // 1: central mud (20x)
            PolyInput::new(vec![5, 4, 6, 7]),                    // 2: east goal
            PolyInput::new(vec![1, 8, 9, 2]),                    // 3: NW road
            PolyInput::new(vec![2, 9, 10, 4]),                   // 4: N road
            PolyInput::new(vec![4, 10, 11, 6]),                  // 5: NE road
        ],
    )
    .unwrap();
    let road_pillar = ObstacleFootprint::from_pose(
        p(3.0, 4.8),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.6, 1.0, 0.6), // inflated z in [3.8, 5.8], forcing funnel fallback
        true,
    );
    let mud_path = find_path(
        &mud_mesh,
        p(-2.0, 2.0),
        p(8.0, 2.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[road_pillar],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mud_path.status, PathStatus::Complete);
    assert!(
        !mud_path.poly_corridor.contains(&1),
        "A* corridor must avoid 20x mud poly 1, got {:?}",
        mud_path.poly_corridor
    );
    assert_path_clear_and_on_mesh(&mud_mesh, &mud_path, &[road_pillar], 0.4);
    for ab in mud_path.waypoints.windows(2) {
        for s in 0..=16 {
            let t = s as f32 / 16.0;
            let pt = ab[0].lerp(ab[1], t);
            if pt.x > 0.05 && pt.x < 5.95 {
                assert!(
                    pt.z >= 3.99,
                    "shortcutted segment {:?} -> {:?} cut into 20x mud quad at {pt:?}",
                    ab[0],
                    ab[1]
                );
            }
        }
    }

    // 12b. Mud-destination shortcut regression: goal lies just inside 20x mud `poly 1` at
    //      `(3.0, 3.8)` while A* routes `0 -> 3 -> 4 -> 1` around a cylinder at `(1.0, 4.4)` so
    //      `shortcut_safe_chain` runs with `chain[j].1 == 1` (mud). Shortcutting must NOT cut
    //      across mud from `poly 0` to `chain[j]`!
    let mud_edge_cyl = ObstacleFootprint::from_pose(
        p(1.0, 4.4),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let mud_goal_path = find_path(
        &mud_mesh,
        p(-1.0, 1.0),
        p(3.0, 3.8),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[mud_edge_cyl],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mud_goal_path.status, PathStatus::Complete);
    assert_eq!(mud_goal_path.poly_corridor, vec![0, 3, 4, 1]);
    assert_path_clear_and_on_mesh(&mud_mesh, &mud_goal_path, &[mud_edge_cyl], 0.4);
    for ab in mud_goal_path.waypoints.windows(2) {
        for s in 0..=16 {
            let t = s as f32 / 16.0;
            let pt = ab[0].lerp(ab[1], t);
            if pt.x > 0.05 && pt.x < 2.75 {
                assert!(
                    pt.z >= 3.99,
                    "mud-destination shortcut cut early across 20x mud poly 1 at {pt:?} in {:?}",
                    mud_goal_path.waypoints
                );
            }
        }
    }

    // 13a. Candidate-budget non-starvation with 5 direct blockers in one polygon (4 pillars +
    //      1 trailing baffle wall): tight corners of the first 4 must never starve the 5th.
    let five_obs = [
        ObstacleFootprint::from_pose(
            p(-3.2, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        ),
        ObstacleFootprint::from_pose(
            p(-2.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        ),
        ObstacleFootprint::from_pose(
            p(-0.8, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        ),
        ObstacleFootprint::from_pose(
            p(0.4, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        ),
        // 5th blocker (baffle wall blocking north/center at x = 1.8, leaving south gap).
        ObstacleFootprint::from_pose(
            p(1.8, 2.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.3, 1.0, 3.2),
            true,
        ),
    ];
    let five_path = find_path(
        &split_floor,
        p(-4.5, 0.0),
        p(6.0, 3.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &five_obs,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        five_path.status,
        PathStatus::Complete,
        "5th obstacle baffle must not be starved by tight corners of first 4 obstacles"
    );
    assert_path_clear_and_on_mesh(&split_floor, &five_path, &five_obs, 0.4);

    // 13b. 12 distant irrelevant pillars inside a large polygon must NOT starve polygon vertices
    //      or a nearby 13th chicane baffle (`poly_obstacle_leg` puts `poly_verts` ahead of
    //      non-direct obstacles and sorts crowded `local_obs` by proximity to `[start, end]`).
    let wide_room = NavMesh::from_polys(
        vec![
            p(-20.0, -20.0),
            p(-20.0, 20.0),
            p(10.0, 20.0),
            p(10.0, -20.0),
            p(20.0, 20.0),
            p(20.0, -20.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    let mut crowded_obs = Vec::new();
    for k in 0..12 {
        crowded_obs.push(ObstacleFootprint::from_pose(
            p(-18.0 + (k as f32) * 2.0, 18.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        ));
    }
    // Two chicane baffles near z = -15 (pushed AFTER the 12 distant north pillars!).
    crowded_obs.push(ObstacleFootprint::from_pose(
        p(-6.0, -17.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 4.0),
        true,
    ));
    crowded_obs.push(ObstacleFootprint::from_pose(
        p(2.0, -11.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.4, 1.0, 4.0),
        true,
    ));
    let crowded_path = find_path(
        &wide_room,
        p(-15.0, -16.0),
        p(15.0, -12.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &crowded_obs,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        crowded_path.status,
        PathStatus::Complete,
        "12 distant irrelevant pillars must not starve nearby chicane baffles or poly vertices"
    );
    assert_path_clear_and_on_mesh(&wide_room, &crowded_path, &crowded_obs, 0.4);

    // 14. Mid-riser obstacle on a high stepped portal (`max_climb = 1.5`, decks at y=0.0 and y=1.4):
    //     cuboid at y=0.7 (`hy=0.1 -> y_lo=0.1 > 0.0, y_hi=1.3 < 1.4`) overlaps NEITHER deck AABB.
    //     A partial mid-riser obstacle must route around the open side of the step; a full-width
    //     mid-riser beam must seal the entire step and return Unreachable!
    let mut high_step_builder = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        cell_height: 0.1,
        agent_radius: 0.4,
        agent_height: 1.8,
        max_climb: 1.5,
        max_slope_deg: 45.0,
        max_cells: 16_384,
    });
    high_step_builder
        .add_ground_plane(0.0, 10.0, 0.0, 10.0, 0.0)
        .unwrap();
    high_step_builder
        .add_box(
            Vec3::new(7.5, 0.7, 5.0),
            Vec3::new(2.5, 0.7, 5.0),
            Quat::IDENTITY,
        )
        .unwrap();
    let high_step_mesh = high_step_builder.build().unwrap();
    let mid_riser_post = ObstacleFootprint::from_pose(
        Vec3::new(5.0, 0.7, 5.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 0.1, 0.5),
        true,
    );
    let mid_riser_path = find_path(
        &high_step_mesh,
        Vec3::new(2.0, 0.0, 5.0),
        Vec3::new(8.5, 1.4, 5.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[mid_riser_post],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        mid_riser_path.status,
        PathStatus::Complete,
        "partial mid-riser obstacle must not falsely seal the entire stepped portal"
    );
    for ab in mid_riser_path.waypoints.windows(2) {
        assert!(
            mid_riser_post
                .blocked_interval_on_segment(ab[0], ab[1], 0.4)
                .is_none(),
            "mid-riser stepped path segment {:?} -> {:?} penetrated mid-riser obstacle",
            ab[0],
            ab[1]
        );
    }
    let mid_riser_beam = ObstacleFootprint::from_pose(
        Vec3::new(5.0, 0.7, 5.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 0.1, 6.0),
        true,
    );
    let sealed_riser = find_path(
        &high_step_mesh,
        Vec3::new(2.0, 0.0, 5.0),
        Vec3::new(8.5, 1.4, 5.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[mid_riser_beam],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        sealed_riser.status,
        PathStatus::Unreachable,
        "full-width mid-riser beam must seal stepped portal"
    );

    // 14b. Upper-deck obstacle on the 1.4 m high step (`y_lo=0.9 > 0.0`): stepped paths must NOT
    //      use 3D funnel pulling that dips beneath `y_lo = 0.9` while penetrating the obstacle
    //      when projected onto the upper deck's walkable surface (`y = 1.4`).
    let high_upper_obs = ObstacleFootprint::from_pose(
        Vec3::new(5.6, 1.5, 5.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.5, 0.1, 1.5),
        true,
    );
    let high_upper_path = find_path(
        &high_step_mesh,
        Vec3::new(2.0, 0.0, 5.0),
        Vec3::new(8.5, 1.4, 5.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &[high_upper_obs],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(high_upper_path.status, PathStatus::Complete);
    for ab in high_upper_path.waypoints.windows(2) {
        assert!(
            high_upper_obs
                .blocked_interval_on_segment(ab[0], ab[1], 0.4)
                .is_none(),
            "high-step 3D segment {:?} -> {:?} penetrated upper-deck obstacle",
            ab[0],
            ab[1]
        );
        let dx = ab[1].x - ab[0].x;
        let dz = ab[1].z - ab[0].z;
        if dx * dx + dz * dz > 1e-8 {
            for s in 0..=24 {
                let pt = ab[0].lerp(ab[1], s as f32 / 24.0);
                let np = nearest_point(&high_step_mesh, pt, 2.0, u32::MAX)
                    .unwrap()
                    .expect("high-step path point must project onto navmesh");
                assert!(
                    high_upper_obs.push_out_xz(np.pos, 0.4).is_none(),
                    "surface-snapped point {:?} along {:?} -> {:?} penetrated upper-deck obstacle",
                    np.pos,
                    ab[0],
                    ab[1]
                );
            }
        }
    }

    // 15. Narrow 0.015 m dual-box gap split-invariance (interior vs on-portal) AND non-unit scaled
    //     Box axes world-clearance scaling. Diagonal start/goal forces `poly_obstacle_leg` detour
    //     corners (not a straight-line pass down z = 0).
    for x_wall in [0.0_f32, 3.0_f32] {
        // Inflated hz = 3.0 + 0.4 = 3.4; centers at ±3.4075 leave a 0.015 m gap at z in [-0.0075, +0.0075]
        // and extend past z = ±6.8 (sealing both outer edges of [-5, 5]).
        let pair_open = [
            ObstacleFootprint::from_pose(
                p(x_wall, -3.4075),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 3.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(x_wall, 3.4075),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 3.0),
                true,
            ),
        ];
        let open_path = find_path(
            &split_floor,
            p(-4.0, -2.0),
            p(6.0, 2.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &pair_open,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            open_path.status,
            PathStatus::Complete,
            "0.015 m dual-box gap at x={x_wall} must be passable (split-invariant)"
        );
        assert_path_clear_and_on_mesh(&split_floor, &open_path, &pair_open, 0.4);

        // Zero-clearance touching boxes at ±3.4 must remain Unreachable both interior and on-portal.
        let pair_sealed = [
            ObstacleFootprint::from_pose(
                p(x_wall, -3.4),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 3.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(x_wall, 3.4),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 3.0),
                true,
            ),
        ];
        let sealed_path = find_path(
            &split_floor,
            p(-4.0, -2.0),
            p(6.0, 2.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &pair_sealed,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            sealed_path.status,
            PathStatus::Unreachable,
            "zero-clearance dual-box pinch at x={x_wall} must return Unreachable"
        );
    }

    // 15b. Non-unit scaled Box axes (`axis_x = (0.25, 0, 0)`, `axis_z = (0, 0, 0.25)`):
    //      local `hz + r = 0.75 + 0.4 = 1.15` => world half-span = `1.15 / 0.25 = 4.6 m`.
    //      Test both a 0.05 m gap (`±4.625`, where unscaled `+0.02` would inflate to `+0.08 m`
    //      and overshoot!) and a 0.015 m gap (`±4.6075`, exercising the narrow-gap fallback).
    for half_gap in [0.025_f32, 0.0075_f32] {
        let mut scaled_south = ObstacleFootprint::from_pose(
            p(0.0, -(4.6 + half_gap)),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.1, 1.0, 0.75),
            true,
        );
        scaled_south.axis_x = Vec3::new(0.25, 0.0, 0.0);
        scaled_south.axis_z = Vec3::new(0.0, 0.0, 0.25);
        let mut scaled_north = scaled_south;
        scaled_north.center = p(0.0, 4.6 + half_gap);
        let scaled_pair = [scaled_south, scaled_north];
        let scaled_gap_path = find_path(
            &split_floor,
            p(-4.0, -2.0),
            p(6.0, 2.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &scaled_pair,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            scaled_gap_path.status,
            PathStatus::Complete,
            "world gap={} m between scaled non-unit Box obstacles must remain passable",
            2.0 * half_gap
        );
        assert_path_clear_and_on_mesh(&split_floor, &scaled_gap_path, &scaled_pair, 0.4);
    }

    // 15c. Diagonal two-cylinder 0.015 m narrow gap with side walls (split-invariant interior vs
    //      on-portal) via throat-aligned cylinder-pair waypoints in narrow-gap fallback.
    for x_wall in [0.0_f32, 3.0_f32] {
        let cyl_gap_obs = [
            ObstacleFootprint::from_pose(
                p(x_wall, -1.4075),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 1.0, 1.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(x_wall, 1.4075),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 1.0, 1.0),
                true,
            ),
            // Side walls sealing outside z in [-1.4075, +1.4075].
            ObstacleFootprint::from_pose(
                p(x_wall, -4.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 2.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(x_wall, 4.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 2.5),
                true,
            ),
        ];
        let cyl_gap_path = find_path(
            &split_floor,
            p(-4.0, -2.0),
            p(6.0, 2.0),
            &PathQuery {
                agent_radius: 0.4,
                obstacles: &cyl_gap_obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            cyl_gap_path.status,
            PathStatus::Complete,
            "0.015 m diagonal two-cylinder gap at x={x_wall} must be passable"
        );
        assert_path_clear_and_on_mesh(&split_floor, &cyl_gap_path, &cyl_gap_obs, 0.4);

        // Exact dyadic zero-clearance pinch (`gap == 0.0`: `agent_radius = 0.5`, `r = 1.0`,
        // centers at `z = ±1.5`) AND sub-mm `0.0005 m` diagonal two-cylinder pinch (`z = ±1.50025`)
        // must BOTH return `Unreachable` at both `x_wall = 0.0` (interior) and `x_wall = 3.0`
        // (on-portal: dropped by `portal_clear_gaps_into`'s `max(1e-3 m, 1e-6 * portal_len)` floor;
        // interior: below `cyl_pairs`' `1e-3 m` minimum throat floor).
        for half_pinch in [0.0_f32, 0.00025_f32] {
            let pinch_obs = [
                ObstacleFootprint::from_pose(
                    p(x_wall, -(1.5 + half_pinch)),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(1.0, 1.0, 1.0),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    p(x_wall, 1.5 + half_pinch),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(1.0, 1.0, 1.0),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    p(x_wall, -4.0),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 1.0, 2.0),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    p(x_wall, 4.0),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 1.0, 2.0),
                    true,
                ),
            ];
            let pinch_path = find_path(
                &split_floor,
                p(-4.0, -2.0),
                p(6.0, 2.0),
                &PathQuery {
                    agent_radius: 0.5,
                    obstacles: &pinch_obs,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                pinch_path.status,
                PathStatus::Unreachable,
                "diagonal two-cylinder pinch gap={} m at x={x_wall} must remain Unreachable",
                2.0 * half_pinch
            );
        }

        // Documented portal-vs-interior sub-mm (`0.0005 m`) contract for two axis-aligned boxes
        // (`agent_radius = 0.5`, `hz = 3.0`, inflated `hz = 3.5`, centers at `z = ±(3.5 + half_gap)`):
        // - Zero-clearance (`half_gap == 0.0`): `Unreachable` both interior and on-portal.
        // - `0.0005 m` (`half_gap == 0.00025`): `Unreachable` on-portal (`< 1e-3 m` portal floor),
        //   while strictly inside `poly 0` (`x = 0.0`) the `2.5e-4 m` fallback corners cleanly
        //   resolve the open-interior corridor without obstacle penetration.
        for half_gap in [0.0_f32, 0.00025_f32] {
            let box_pinch = [
                ObstacleFootprint::from_pose(
                    p(x_wall, -(3.5 + half_gap)),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 1.0, 3.0),
                    true,
                ),
                ObstacleFootprint::from_pose(
                    p(x_wall, 3.5 + half_gap),
                    Quat::IDENTITY,
                    ObstacleShape::Box,
                    Vec3::new(0.5, 1.0, 3.0),
                    true,
                ),
            ];
            let box_pinch_path = find_path(
                &split_floor,
                p(-4.0, -2.0),
                p(6.0, 2.0),
                &PathQuery {
                    agent_radius: 0.5,
                    obstacles: &box_pinch,
                    ..Default::default()
                },
            )
            .unwrap();
            let expect_complete = x_wall == 0.0 && half_gap > 0.0;
            if expect_complete {
                assert_eq!(
                    box_pinch_path.status,
                    PathStatus::Complete,
                    "interior 0.0005 m two-box corridor at x={x_wall} must remain passable via 2.5e-4 m fallback corners"
                );
                assert_path_clear_and_on_mesh(&split_floor, &box_pinch_path, &box_pinch, 0.5);
            } else {
                assert_eq!(
                    box_pinch_path.status,
                    PathStatus::Unreachable,
                    "two-box pinch gap={} m at x={x_wall} must remain Unreachable",
                    2.0 * half_gap
                );
            }
        }
    }

    // Direct open-interior `0.0005 m` two-cylinder chord strictly inside `poly 0` (`x = 0.0`)
    // preserves `#263`'s open-interior contract (straight through `z = 0.0` is strictly clear).
    {
        let aligned_submm = [
            ObstacleFootprint::from_pose(
                p(0.0, -1.50025),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 1.0, 1.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(0.0, 1.50025),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(1.0, 1.0, 1.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(0.0, -4.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 2.0),
                true,
            ),
            ObstacleFootprint::from_pose(
                p(0.0, 4.0),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.5, 1.0, 2.0),
                true,
            ),
        ];
        let aligned_path = find_path(
            &split_floor,
            p(-4.0, 0.0),
            p(6.0, 0.0),
            &PathQuery {
                agent_radius: 0.5,
                obstacles: &aligned_submm,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            aligned_path.status,
            PathStatus::Complete,
            "aligned direct open-interior 0.0005 m two-cylinder chord inside poly 0 must stay passable"
        );
        assert_path_clear_and_on_mesh(&split_floor, &aligned_path, &aligned_submm, 0.5);
    }

    // 15d. Non-vacuous narrow-gap starvation regression: a `3 x 6` grid of 18 tightly packed
    //      cylinders (`gap = 0.02 m` horizontally and vertically; all 18 cylinders entering
    //      `MAX_THROAT_CYLINDERS = 64` form 27 close pairs -> 81 throat points, exceeding
    //      `MAX_DETOUR_CANDIDATES = 48` without `throat_cap = 24`) must NOT starve a sealed
    //      wall's sole `0.015 m` box exit (`z in [1.9925, 2.0075]`).
    {
        let mut packed = Vec::new();
        // With `agent_radius = 0.05`:
        // - South box: center `(0.0, -1.5575)`, `hz = 3.5` -> inflated `z in [-5.1075, 1.9925]`
        //   (completely seals `z = -5.0` and directly blocks `[(-4, -1), (3, 0)]`).
        // - North box: center `(0.0, 5.0575)`, `hz = 3.0` -> inflated `z in [2.0075, 8.1075]`
        //   (completely seals `z = +5.0`, leaving ZERO bypass outside `z in (1.9925, 2.0075)`).
        packed.push(ObstacleFootprint::from_pose(
            p(0.0, -1.5575),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 1.0, 3.5),
            true,
        ));
        packed.push(ObstacleFootprint::from_pose(
            p(0.0, 5.0575),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 1.0, 3.0),
            true,
        ));
        // 3 x 6 grid of tightly packed cylinders (`r_obs = 0.05`, `ra = 0.10`, pitch `0.22 m` =>
        // `0.02 m` gap in both X and Z) parked closer to `[(-4, -1), (3, 0)]` than the north box.
        for row in 0..3 {
            for col in 0..6 {
                packed.push(ObstacleFootprint::from_pose(
                    p(-4.0 + (col as f32) * 0.22, 2.6 + (row as f32) * 0.22),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(0.05, 1.0, 0.05),
                    true,
                ));
            }
        }
        let packed_path = find_path(
            &split_floor,
            p(-4.0, -1.0),
            p(6.0, 0.5),
            &PathQuery {
                agent_radius: 0.05,
                obstacles: &packed,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            packed_path.status,
            PathStatus::Complete,
            "18 tightly packed cylinders must not starve 0.015 m box exit corners in narrow fallback"
        );
        assert_path_clear_and_on_mesh(&split_floor, &packed_path, &packed, 0.05);
        // Verify the returned path genuinely threads the `0.015 m` box exit across `x = 0.0`.
        let threaded_box_gap = packed_path.waypoints.windows(2).any(|ab| {
            let x0 = ab[0].x;
            let x1 = ab[1].x;
            if (x0 <= 0.0 && x1 >= 0.0 && x1 > x0) || (x1 <= 0.0 && x0 >= 0.0 && x0 > x1) {
                let t = (0.0 - x0) / (x1 - x0);
                let z_cross = ab[0].z + (ab[1].z - ab[0].z) * t;
                (1.9925..=2.0075).contains(&z_cross)
            } else {
                false
            }
        });
        assert!(
            threaded_box_gap,
            "expected path {:?} to thread the sole 0.015 m box exit at x=0, z in [1.9925, 2.0075]",
            packed_path.waypoints
        );
    }

    // 16. Large 1000 m portal with a 0.05 m clear gap (`gap_t = 5e-5 < 1e-4`, `> 1e-6`):
    //     must remain passable rather than being dropped by an oversized `min_gap_t` floor.
    let huge_portal_mesh = NavMesh::from_polys(
        vec![
            p(-10.0, -500.0),
            p(-10.0, 500.0),
            p(0.0, 500.0),
            p(0.0, -500.0),
            p(10.0, 500.0),
            p(10.0, -500.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
        ],
    )
    .unwrap();
    // Inflated hz = 250.0 + 0.4 = 250.4; centers at ±250.425 leave a 0.05 m gap at z in [-0.025, 0.025]
    // and extend to ±500.825 (beyond ±500).
    let huge_walls = [
        ObstacleFootprint::from_pose(
            p(0.0, -250.425),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 1.0, 250.0),
            true,
        ),
        ObstacleFootprint::from_pose(
            p(0.0, 250.425),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 1.0, 250.0),
            true,
        ),
    ];
    let huge_gap_path = find_path(
        &huge_portal_mesh,
        p(-5.0, -10.0),
        p(5.0, -10.0),
        &PathQuery {
            agent_radius: 0.4,
            obstacles: &huge_walls,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        huge_gap_path.status,
        PathStatus::Complete,
        "0.05 m clear gap on a 1000 m portal must remain passable"
    );
    assert_path_clear_and_on_mesh(&huge_portal_mesh, &huge_gap_path, &huge_walls, 0.4);
}

#[test]
fn issue_275_small_arrival_tolerance_and_snapped_frontier_regressions() {
    let p = |x, z| Vec3::new(x, 0.0, z);
    let flat_quad = NavMesh::from_polys(
        vec![p(-5.0, -5.0), p(-5.0, 5.0), p(5.0, 5.0), p(5.0, -5.0)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();

    let count_events = |sim: &Sim, agent: scrim_core::Entity, cursor: &mut u64| -> (u32, u32) {
        let mut arrived = 0u32;
        let mut blocked = 0u32;
        let evs = sim.world.try_events::<NavEvent>().unwrap();
        for ev in evs.read_from(cursor) {
            if ev.agent == agent {
                match ev.kind {
                    NavEventKind::Arrived => arrived += 1,
                    NavEventKind::Blocked => blocked += 1,
                    _ => {}
                }
            }
        }
        (arrived, blocked)
    };

    // 1. Exact Issue #275 repro across tolerances from schema minimum (0.01 m) up to 0.25 m.
    for tol in [0.01_f32, 0.04, 0.10, 0.15, 0.25] {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(2.0, 0.0);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(tol)
                .with_target(goal),
        );

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..180 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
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
            ag.status,
            NavAgentStatus::Arrived,
            "reachable on-mesh goal must arrive at tol={tol}, got status={:?} dist={:.5} last={:?}",
            ag.status,
            pos.distance(goal),
            ag.path.last()
        );
        assert!(
            pos.distance(goal) <= tol,
            "arrived agent dist {:.5} exceeded tol={tol}",
            pos.distance(goal)
        );
        assert!(ag.path.is_empty(), "arrived agent must clear path");
        assert_eq!(ag.velocity, Vec3::ZERO);
        assert_eq!(
            arrived_events, 1,
            "expected exactly 1 Arrived for tol={tol}"
        );
        assert_eq!(blocked_events, 0, "unexpected Blocked event for tol={tol}");
    }

    // 2. Starting inside 0.15 m of a reachable on-mesh target AND hitting at least one periodic
    //    repath inside 0.15 m (`paths_computed >= 2`) must not trigger `at_snapped_end` in 3b.
    for tol in [0.01_f32, 0.04] {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(2.0, 0.0);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(1.86, 0.0)));
        let mut agent = NavAgent::new(0.34, 0.3)
            .with_arrival_tolerance(tol)
            .with_target(goal);
        agent.repath_interval = 0.05;
        sim.world.insert(e, agent);

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..90 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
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
        let paths = sim
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert!(
            paths >= 2,
            "periodic repath inside 0.15 m must execute for tol={tol}, got paths_computed={paths}"
        );
        assert_eq!(ag.status, NavAgentStatus::Arrived, "tol={tol}");
        assert!(pos.distance(goal) <= tol, "tol={tol} pos={pos:?}");
        assert_eq!(ag.velocity, Vec3::ZERO, "tol={tol}");
        assert_eq!(arrived_events, 1, "tol={tol}");
        assert_eq!(blocked_events, 0, "tol={tol}");
    }

    // 3. Fast and low-deceleration agents at minimum 0.01 m tolerance arrive cleanly without
    //    oscillating or emitting Blocked.
    for (speed, accel, ticks) in [(10.0_f32, 25.0_f32, 120u32), (5.0, 2.0, 240)] {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(3.5, -1.25);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-3.5, 1.25)));
        let mut ag = NavAgent::new(0.35, speed)
            .with_arrival_tolerance(0.01)
            .with_target(goal);
        ag.max_accel = accel;
        sim.world.insert(e, ag);

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..ticks {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(
            st.status,
            NavAgentStatus::Arrived,
            "speed={speed} accel={accel} dist={:.5}",
            pos.distance(goal)
        );
        assert!(pos.distance(goal) <= 0.01);
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(arrived_events, 1);
        assert_eq!(blocked_events, 0);
    }

    // 4. Multi-polygon sloped L-corridor at 0.01 m tolerance navigates intermediate waypoints and
    //    arrives precisely on the sloped final goal with zero Blocked events.
    {
        let l_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(4.0, 0.0, 2.0),
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(2.0, 1.0, 6.0),
                Vec3::new(4.0, 1.0, 6.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 4, 2, 3]),
                PolyInput::new(vec![4, 5, 6, 2]),
            ],
        )
        .unwrap();
        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(l_mesh);
        let goal = Vec3::new(3.0, 0.75, 5.0);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(Vec3::new(0.5, 0.0, 1.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.3, 3.0)
                .with_arrival_tolerance(0.01)
                .with_target(goal),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..300 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Arrived);
        assert_eq!(st.velocity, Vec3::ZERO);
        let dx = pos.x - goal.x;
        let dz = pos.z - goal.z;
        let h_dist = (dx * dx + dz * dz).sqrt();
        assert!(h_dist <= 0.01, "sloped L-corridor h_dist={h_dist}");
        assert!((pos.y - goal.y).abs() <= 0.05, "sloped y={}", pos.y);
        assert_eq!(arrived_events, 1);
        assert_eq!(blocked_events, 0);
    }

    // 5. Slightly off-mesh targets whose snapped boundary point lies inside `arrival_tolerance`
    //    arrive cleanly for both `< 0.15 m` (`tol=0.04`, `5.02`) and `>= 0.15 m` (`tol=0.25`, `5.20`,
    //    starting inside `0.25 m` of the mesh edge at `4.90`).
    for (tol, start_x, goal_x) in [(0.04_f32, 3.5_f32, 5.02_f32), (0.25, 4.90, 5.20)] {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(goal_x, 0.0);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(start_x, 0.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 2.0)
                .with_arrival_tolerance(tol)
                .with_target(goal),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..120 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(
            st.status,
            NavAgentStatus::Arrived,
            "within-tolerance off-mesh tol={tol} start={start_x} goal={goal_x} pos={pos:?}"
        );
        assert!(pos.distance(goal) <= tol, "pos={pos:?}");
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(arrived_events, 1);
        assert_eq!(blocked_events, 0);
    }

    // 6. `find_path`'s `1e-4 m` same-polygon endpoint collapse (`start=4.99992`, `goal_pt=5.0`,
    //    `target=5.03999`, `tol=0.04`) must recover `goal_pt.pos` and arrive instead of blocking.
    {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(5.03999, 0.0);
        let raw_path_6 =
            find_path(&flat_quad, p(4.99992, 0.0), goal, &PathQuery::default()).unwrap();
        assert_eq!(raw_path_6.status, PathStatus::Complete);
        assert_eq!(
            raw_path_6.waypoints.len(),
            1,
            "Scenario 6 must non-vacuously trigger len==1 find_path collapse: {:?}",
            raw_path_6.waypoints
        );
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(4.99992, 0.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(0.04)
                .with_target(goal),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..10 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Arrived, "pos={pos:?}");
        assert!(pos.distance(goal) <= 0.04, "pos={pos:?}");
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(arrived_events, 1);
        assert_eq!(blocked_events, 0);
    }

    // 7. Exact dyadic boundary tie (`tol = 0.03125 = 1/32`), 1-ULP beyond tie, and 45-degree
    //    diagonal boundary micro-step (`80 um` inside edge, `0.03999 m` past edge at `tol = 0.04`).
    {
        let tol = 0.03125_f32;
        // 7a. Exact tie (`5.0 + 0.03125 - 5.0 == 0.03125` bit-identically): closes 5 um and arrives.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(5.0 - 5e-6, 0.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(tol)
                .with_target(p(5.0 + tol, 0.0)),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..10 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Arrived);
        assert!(pos.distance(p(5.0 + tol, 0.0)) <= tol, "pos={pos:?}");
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(arrived_events, 1);
        assert_eq!(blocked_events, 0);

        // 7b. Strictly 1 ULP beyond exact tie: must transition cleanly to Blocked once.
        let mut sim_over = default_sim(&app);
        sim_over
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e_over = sim_over.world.spawn();
        sim_over
            .world
            .insert(e_over, Transform::from_translation(p(5.0 - 5e-6, 0.0)));
        sim_over.world.insert(
            e_over,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(tol)
                .with_target(p((5.0 + tol).next_up(), 0.0)),
        );
        let mut over_arr = 0u32;
        let mut over_blk = 0u32;
        let mut over_cur = 0u64;
        for _ in 0..10 {
            sim_over.step().unwrap();
            let (a, b) = count_events(&sim_over, e_over, &mut over_cur);
            over_arr += a;
            over_blk += b;
        }
        let st_over = sim_over
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_over)
            .unwrap()
            .clone();
        assert_eq!(st_over.status, NavAgentStatus::Blocked);
        assert_eq!(st_over.velocity, Vec3::ZERO);
        assert_eq!(over_blk, 1);
        assert_eq!(over_arr, 0);

        // 7c. 45-degree diagonal boundary micro-step: snaps directly to edge without 1e-4 pullback.
        let diag_tri = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 5.0), p(5.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let u22 = (1.0_f64 / ((1u64 << 22) as f64)) as f32;
        let edge_pt = p(2.5, 2.5);
        let start_diag = p(2.5 - 238.0 * u22, 2.5 - 238.0 * u22);
        let goal_diag = edge_pt + Vec3::new(inv_s2, 0.0, inv_s2) * 0.03999;
        let start_np_diag = nearest_point(&diag_tri, start_diag, 2.0, u32::MAX)
            .unwrap()
            .unwrap();
        let raw_slide_diag = move_along_surface(&diag_tri, start_np_diag, edge_pt, u32::MAX)
            .unwrap()
            .pos;
        assert!(
            raw_slide_diag.distance(goal_diag) > 0.04,
            "7c must non-vacuously trigger move_along_surface 1e-4 pullback without exact_micro_snap: {raw_slide_diag:?}"
        );
        let mut sim_diag = default_sim(&app);
        sim_diag
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(diag_tri.clone());
        let e_diag = sim_diag.world.spawn();
        sim_diag
            .world
            .insert(e_diag, Transform::from_translation(start_diag));
        sim_diag.world.insert(
            e_diag,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(0.04)
                .with_target(goal_diag),
        );
        let mut diag_arr = 0u32;
        let mut diag_blk = 0u32;
        let mut diag_cur = 0u64;
        for _ in 0..10 {
            sim_diag.step().unwrap();
            let (a, b) = count_events(&sim_diag, e_diag, &mut diag_cur);
            diag_arr += a;
            diag_blk += b;
        }
        let pos_diag = sim_diag
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_diag)
            .unwrap()
            .translation;
        let st_diag = sim_diag
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_diag)
            .unwrap()
            .clone();
        assert_eq!(st_diag.status, NavAgentStatus::Arrived);
        assert!(
            pos_diag.distance(goal_diag) <= 0.04,
            "pos_diag={pos_diag:?}"
        );
        assert_eq!(st_diag.velocity, Vec3::ZERO);
        assert_eq!(diag_arr, 1);
        assert_eq!(diag_blk, 0);

        // 7c-brake: Entering `~1.4e-4 m` from `diag_tri` edge while braking from pre-seeded
        //           `velocity = (0.05, 0.0, 0.05)` (`max_accel = 25.0`, 30 Hz) must trigger
        //           `exact_micro_snap` on tick 1 via `unperturbed_vel` (avoiding verified
        //           diagonal `move_along_surface` wall pullback even when `steered_vel + delta_v`
        //           overshoots `pref_vel` by 1 ULP).
        let mut sim_db = default_sim(&app);
        sim_db
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(diag_tri.clone());
        let e_db = sim_db.world.spawn();
        let dt_30 = 1.0_f32 / 30.0_f32;
        let (start_db, pref_db_x) = (410..560u32)
            .find_map(|m| {
                let st = p(2.5 - (m as f32) * u22, 2.5 - (m as f32) * u22);
                let to_db = Vec3::new(edge_pt.x - st.x, 0.0, edge_pt.z - st.z);
                let dist_db = (to_db.x * to_db.x + to_db.z * to_db.z).sqrt();
                let pref_x = (to_db.x / dist_db) * (dist_db / dt_30);
                let st_np = nearest_point(&diag_tri, st, 2.0, u32::MAX).ok()??;
                let slid = move_along_surface(&diag_tri, st_np, edge_pt, u32::MAX)
                    .ok()?
                    .pos;
                (dist_db <= 2e-4
                    && 0.05_f32 + (pref_x - 0.05_f32) > pref_x
                    && slid.distance(goal_diag) > 0.04)
                    .then_some((st, pref_x))
            })
            .expect(
                "7c-brake must find a start_db exercising both outward 1-ULP rounding and wall pullback",
            );
        assert!(
            0.05_f32 + (pref_db_x - 0.05_f32) > pref_db_x,
            "7c-brake must non-vacuously exercise outward 1-ULP a + (b - a) velocity overshoot"
        );
        let start_np_db = nearest_point(&diag_tri, start_db, 2.0, u32::MAX)
            .unwrap()
            .unwrap();
        assert!(
            move_along_surface(&diag_tri, start_np_db, edge_pt, u32::MAX)
                .unwrap()
                .pos
                .distance(goal_diag)
                > 0.04,
            "7c-brake must non-vacuously trigger move_along_surface pullback without exact_micro_snap"
        );
        sim_db
            .world
            .insert(e_db, Transform::from_translation(start_db));
        let mut ag_db = NavAgent::new(0.34, 0.9)
            .with_arrival_tolerance(0.04)
            .with_target(goal_diag);
        ag_db.max_accel = 25.0;
        ag_db.velocity = Vec3::new(0.05, 0.0, 0.05);
        sim_db.world.insert(e_db, ag_db);
        sim_db.step().unwrap();
        let pos_db = sim_db
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_db)
            .unwrap()
            .translation;
        let st_db = sim_db
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_db)
            .unwrap()
            .clone();
        assert_eq!(
            st_db.status,
            NavAgentStatus::Arrived,
            "braking-entry exact_micro_snap must arrive on tick 1 without 1-ULP delay: {st_db:?}"
        );
        assert_eq!(pos_db, edge_pt);
        assert_eq!(st_db.velocity, Vec3::ZERO);

        // 7c-cancel: 1D axis-aligned deceleration from high speed (`50 m/s` @ 10 Hz and `100 m/s`
        //            @ 1 Hz) from rest into a reachable `<= 200 µm` final micro-step must arrive
        //            on tick 2 without `steered_vel + (pref_vel - steered_vel)` cancellation.
        for (hz, edge_x, start_x, max_speed) in [
            (
                10u32,
                (40.0_f64 / ((1u64 << 28) as f64)) as f32,
                -5.0_f32,
                50.0_f32,
            ),
            (
                1u32,
                (2953.0_f64 / ((1u64 << 28) as f64)) as f32,
                -100.0_f32,
                100.0_f32,
            ),
        ] {
            let cancel_mesh = NavMesh::from_polys(
                vec![
                    p(-150.0, -10.0),
                    p(-150.0, 10.0),
                    p(edge_x, 10.0),
                    p(edge_x, -10.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let app_c = nav_app(hz);
            let mut sim_cn = default_sim(&app_c);
            sim_cn
                .world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(cancel_mesh);
            let goal_cn = p(0.03125 + edge_x, 0.0);
            let e_cn = sim_cn.world.spawn();
            sim_cn
                .world
                .insert(e_cn, Transform::from_translation(p(start_x, 0.0)));
            let mut ag_cn = NavAgent::new(0.34, max_speed)
                .with_arrival_tolerance(0.03125)
                .with_target(goal_cn);
            ag_cn.max_accel = 500.0;
            sim_cn.world.insert(e_cn, ag_cn);
            let mut cn_arr = 0u32;
            let mut cn_blk = 0u32;
            let mut cn_cur = 0u64;
            for _ in 0..2 {
                sim_cn.step().unwrap();
                let (a, b) = count_events(&sim_cn, e_cn, &mut cn_cur);
                cn_arr += a;
                cn_blk += b;
            }
            let st_cn = sim_cn
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_cn)
                .unwrap()
                .clone();
            assert_eq!(
                st_cn.status,
                NavAgentStatus::Arrived,
                "hz={hz} max_speed={max_speed} must arrive on tick 2 without velocity cancellation: {st_cn:?}"
            );
            assert_eq!(st_cn.velocity, Vec3::ZERO);
            assert_eq!(cn_arr, 1, "hz={hz}");
            assert_eq!(cn_blk, 0, "hz={hz}");
        }

        // 7d. Non-dyadic angled edge (`5x + 7z = 35`) where `f32`-rounded `goal_np.pos` is not
        //     idempotent under `closest_point_on_poly`: must still snap on-poly and arrive.
        let skew_tri = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 5.0), p(7.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let n_len = 74.0_f64.sqrt();
        let nx = 5.0_f64 / n_len;
        let nz = 7.0_f64 / n_len;
        let (start_skew, goal_skew) = (0..512u32)
            .find_map(|k| {
                let pz_f64 = 0.5 + (k as f64) * 0.0073;
                let px_f64 = (35.0_f64 - 7.0_f64 * pz_f64) / 5.0_f64;
                let goal = Vec3::new(
                    (px_f64 + nx * 0.03999) as f32,
                    0.0,
                    (pz_f64 + nz * 0.03999) as f32,
                );
                let start = Vec3::new(
                    (px_f64 - nx * 8e-5) as f32,
                    0.0,
                    (pz_f64 - nz * 8e-5) as f32,
                );
                let np = nearest_point(&skew_tri, goal, 2.0, u32::MAX).ok()??;
                let clamped = skew_tri.closest_point_on_poly(np.poly, np.pos).0;
                let st_np = nearest_point(&skew_tri, start, 2.0, u32::MAX).ok()??;
                let slid = move_along_surface(&skew_tri, st_np, np.pos, u32::MAX)
                    .ok()?
                    .pos;
                (np.poly == 0
                    && st_np.poly == 0
                    && clamped != np.pos
                    && clamped.distance(goal) <= 0.04
                    && start.distance(goal) > 0.04
                    && start.distance(np.pos) <= 1e-4
                    && slid.distance(goal) > 0.04)
                    .then_some((start, goal))
            })
            .expect(
                "must find a 1-ULP non-idempotent angled-edge projection on 5x + 7z = 35 with move_along_surface pullback",
            );
        let goal_np_skew = nearest_point(&skew_tri, goal_skew, 2.0, u32::MAX)
            .unwrap()
            .unwrap();
        let start_np_skew = nearest_point(&skew_tri, start_skew, 2.0, u32::MAX)
            .unwrap()
            .unwrap();
        assert_ne!(
            skew_tri.closest_point_on_poly(0, goal_np_skew.pos).0,
            goal_np_skew.pos,
            "7d must non-vacuously exercise 1-ULP non-idempotent angled-edge projection"
        );
        assert!(
            move_along_surface(&skew_tri, start_np_skew, goal_np_skew.pos, u32::MAX)
                .unwrap()
                .pos
                .distance(goal_skew)
                > 0.04,
            "7d must non-vacuously fail arrival via move_along_surface pullback without same_poly_snap branch 2"
        );
        let mut sim_skew = default_sim(&app);
        sim_skew
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(skew_tri);
        let e_skew = sim_skew.world.spawn();
        sim_skew
            .world
            .insert(e_skew, Transform::from_translation(start_skew));
        sim_skew.world.insert(
            e_skew,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(0.04)
                .with_target(goal_skew),
        );
        let mut skew_arr = 0u32;
        let mut skew_blk = 0u32;
        let mut skew_cur = 0u64;
        for _ in 0..10 {
            sim_skew.step().unwrap();
            let (a, b) = count_events(&sim_skew, e_skew, &mut skew_cur);
            skew_arr += a;
            skew_blk += b;
        }
        let pos_skew = sim_skew
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_skew)
            .unwrap()
            .translation;
        let st_skew = sim_skew
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_skew)
            .unwrap()
            .clone();
        assert_eq!(st_skew.status, NavAgentStatus::Arrived);
        assert!(
            pos_skew.distance(goal_skew) <= 0.04,
            "pos_skew={pos_skew:?}"
        );
        assert_eq!(st_skew.velocity, Vec3::ZERO);
        assert_eq!(skew_arr, 1);
        assert_eq!(skew_blk, 0);

        // 7d-neg: Companion negative test for `same_poly_snap` branch 2 (`clamped != last_wp`
        //         on non-dyadic `5x + 7z = 35`): when `last_wp.distance(goal) <= tol` holds but
        //         `clamped.distance(goal) > tol`, `endpoint_reaches_target(clamped, ...)` must
        //         reject `same_poly_snap` and fall back to `move_along_surface` (dropping `5e-6 m`).
        let skew_tri_neg = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 5.0), p(7.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let (start_sneg, goal_sneg, tol_sneg, clamped_sneg) = (0..512u32)
            .find_map(|k| {
                let pz_f64 = 0.5 + (k as f64) * 0.0073;
                let px_f64 = (35.0_f64 - 7.0_f64 * pz_f64) / 5.0_f64;
                let goal = Vec3::new(
                    (px_f64 + nx * 0.03125) as f32,
                    0.0,
                    (pz_f64 + nz * 0.03125) as f32,
                );
                let np = nearest_point(&skew_tri_neg, goal, 2.0, u32::MAX).ok()??;
                let clamped = skew_tri_neg.closest_point_on_poly(np.poly, np.pos).0;
                let tol_exact = np.pos.distance(goal);
                let st = Vec3::new(
                    (np.pos.x as f64 - nx * 5e-6) as f32,
                    0.0,
                    (np.pos.z as f64 - nz * 5e-6) as f32,
                );
                let st_np = nearest_point(&skew_tri_neg, st, 2.0, u32::MAX).ok()??;
                let dist_st_np = st.distance(np.pos);
                (np.poly == 0
                    && st_np.poly == 0
                    && st_np.pos == st
                    && clamped != np.pos
                    && clamped.distance(goal) > tol_exact
                    && st.distance(goal) > tol_exact
                    && dist_st_np > 1e-6
                    && dist_st_np <= 9e-6)
                    .then_some((st, goal, tol_exact, clamped))
            })
            .expect(
                "7d-neg must find a non-idempotent angled-edge point where clamped shifts past tol",
            );
        assert_ne!(start_sneg, clamped_sneg);
        let mut sim_sneg = default_sim(&app);
        sim_sneg
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(skew_tri_neg);
        let e_sneg = sim_sneg.world.spawn();
        sim_sneg
            .world
            .insert(e_sneg, Transform::from_translation(start_sneg));
        sim_sneg.world.insert(
            e_sneg,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(tol_sneg)
                .with_target(goal_sneg),
        );
        sim_sneg.step().unwrap();
        let pos_sneg = sim_sneg
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_sneg)
            .unwrap()
            .translation;
        let st_sneg = sim_sneg
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_sneg)
            .unwrap()
            .clone();
        assert_eq!(
            pos_sneg, start_sneg,
            "7d-neg must reject same_poly_snap branch 2 when clamped exceeds tol (not snap to {clamped_sneg:?})"
        );
        assert_eq!(st_sneg.status, NavAgentStatus::Blocked);

        // 7e. Multi-polygon `funnel_string_pull_with_portals` `1e-4 m` endpoint collapse
        //     (`res.waypoints.len() == 2`, collapsing `end` into corner `(0, 0, 0)`): `3b` must
        //     recover `goal_np.pos` across `len >= 2` paths so the reachable target on `poly 1`
        //     still arrives instead of stopping `Blocked` at `(0, 0, 0)`.
        let corner_mesh = NavMesh::from_polys(
            vec![
                p(0.0, 0.0),
                p(5.0, 0.0),
                p(5.0, -1.0),
                p(-5.0, 1.0),
                p(-5.0, 5.0),
                p(5.0, 5.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2]),
                PolyInput::new(vec![0, 3, 4, 5, 1]),
            ],
        )
        .unwrap();
        let start_c = p(0.05, -0.005);
        let end_c = p(-5.0 / 65_536.0, 1.0 / 65_536.0);
        let n_c = Vec3::new(-1.0, 0.0, -5.0) * (1.0 / 26.0_f32.sqrt());
        let target_c = end_c + n_c * (0.03125 - 5e-8);
        let np_c = nearest_point(&corner_mesh, target_c, 2.0, u32::MAX)
            .unwrap()
            .unwrap();
        assert_eq!(np_c.poly, 1);
        assert!((np_c.pos - end_c).length() <= 1e-6);
        assert!(np_c.pos.distance(target_c) <= 0.03125);
        assert!(p(0.0, 0.0).distance(target_c) > 0.03125);
        let raw_path_c = find_path(&corner_mesh, start_c, target_c, &PathQuery::default()).unwrap();
        assert_eq!(raw_path_c.status, PathStatus::Complete);
        assert_eq!(
            raw_path_c.waypoints.len(),
            2,
            "7e must non-vacuously trigger len==2 funnel endpoint collapse: {:?}",
            raw_path_c.waypoints
        );
        assert_eq!(raw_path_c.waypoints[1], p(0.0, 0.0));

        let mut sim_c = default_sim(&app);
        sim_c
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(corner_mesh);
        let e_c = sim_c.world.spawn();
        sim_c
            .world
            .insert(e_c, Transform::from_translation(start_c));
        sim_c.world.insert(
            e_c,
            NavAgent::new(0.34, 1.5)
                .with_arrival_tolerance(0.03125)
                .with_target(target_c),
        );
        let mut c_arr = 0u32;
        let mut c_blk = 0u32;
        let mut c_cur = 0u64;
        for _ in 0..40 {
            sim_c.step().unwrap();
            let (a, b) = count_events(&sim_c, e_c, &mut c_cur);
            c_arr += a;
            c_blk += b;
        }
        let pos_c = sim_c
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_c)
            .unwrap()
            .translation;
        let st_c = sim_c
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_c)
            .unwrap()
            .clone();
        assert_eq!(
            st_c.status,
            NavAgentStatus::Arrived,
            "len==2 funnel collapse must recover goal_np.pos and arrive: pos={pos_c:?} st={st_c:?}"
        );
        assert!(pos_c.distance(target_c) <= 0.03125, "pos_c={pos_c:?}");
        assert_eq!(st_c.velocity, Vec3::ZERO);
        assert_eq!(c_arr, 1);
        assert_eq!(c_blk, 0);
    }

    // 8. Large-coordinate braking underflow (`x = 99_990 m` and exact power-of-2 `65_536 m`
    //    diagonal, `max_accel = 0.1`, 30 Hz & 60 Hz) must advance >= 1 ULP/tick to `Arrived`.
    {
        let far_quad = NavMesh::from_polys(
            vec![
                p(99_980.0, -10.0),
                p(99_980.0, 10.0),
                p(100_000.0, 10.0),
                p(100_000.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        for (hz, tol, start_x, ticks) in [
            (30u32, 0.01_f32, 99_990.0_f32 - 0.0625_f32, 300u64),
            (60, 0.01, 99_990.0 - 0.0625, 600),
            (60, 0.25, 99_990.0 - 35.0 / 128.0, 600),
        ] {
            let app = nav_app(hz);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(far_quad.clone());
            let goal = p(99_990.0, 0.0);
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(p(start_x, 0.0)));
            let mut ag = NavAgent::new(0.34, 1.5)
                .with_arrival_tolerance(tol)
                .with_target(goal);
            ag.max_accel = 0.1;
            sim.world.insert(e, ag);

            let mut arrived_events = 0u32;
            let mut blocked_events = 0u32;
            let mut ev_cursor = 0u64;
            for _ in 0..ticks {
                sim.step().unwrap();
                let (a, b) = count_events(&sim, e, &mut ev_cursor);
                arrived_events += a;
                blocked_events += b;
            }
            let pos = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation;
            let st = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            assert_eq!(
                st.status,
                NavAgentStatus::Arrived,
                "large-coord hz={hz} tol={tol} pos={pos:?}"
            );
            assert!(pos.distance(goal) <= tol, "pos={pos:?}");
            assert_eq!(st.velocity, Vec3::ZERO);
            assert_eq!(arrived_events, 1);
            assert_eq!(blocked_events, 0);
        }

        // Exact power-of-2 coordinate (`65_536 m`) diagonal 45-degree braking at 60 Hz, tol=0.01 m.
        let pow2_quad = NavMesh::from_polys(
            vec![
                p(65_526.0, 65_526.0),
                p(65_526.0, 65_546.0),
                p(65_546.0, 65_546.0),
                p(65_546.0, 65_526.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(pow2_quad);
        let goal = p(65_536.0, 65_536.0);
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform::from_translation(p(65_536.0 - 0.0625, 65_536.0 - 0.0625)),
        );
        let mut ag = NavAgent::new(0.34, 1.5)
            .with_arrival_tolerance(0.01)
            .with_target(goal);
        ag.max_accel = 0.1;
        sim.world.insert(e, ag);
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..600 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Arrived, "pow2 diag pos={pos:?}");
        assert!(pos.distance(goal) <= 0.01, "pos={pos:?}");
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(arrived_events, 1);
        assert_eq!(blocked_events, 0);
    }

    // 9. Genuine off-mesh targets (far 5.0 m and near 0.10 m past the mesh edge) with
    //    `tol < 0.15 m` walk all the way within `tol` of the mesh boundary, transition cleanly to
    //    `Blocked`, emit exactly one `Blocked` event, and stay stationary across periodic repaths.
    for (tol, off_x) in [(0.04_f32, 10.0_f32), (0.04, 5.10), (0.01, 5.10)] {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(3.0, 0.0)));
        let mut ag = NavAgent::new(0.34, 2.0)
            .with_arrival_tolerance(tol)
            .with_target(p(off_x, 0.0));
        ag.repath_interval = 0.25;
        sim.world.insert(e, ag);

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..180 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let paths = sim
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert_eq!(
            st.status,
            NavAgentStatus::Blocked,
            "off-mesh target x={off_x} tol={tol} must end Blocked"
        );
        assert_eq!(st.velocity, Vec3::ZERO);
        assert!(
            pos.x <= 5.0 && 5.0 - pos.x <= tol,
            "agent must reach within exact tol={tol} inside edge x=5.0, stopped at x={}",
            pos.x
        );
        assert!(
            paths >= 2,
            "periodic repath must run on Blocked off-mesh agent"
        );
        assert_eq!(
            blocked_events, 1,
            "off-mesh Blocked event must fire once for tol={tol}, off_x={off_x}"
        );
        assert_eq!(arrived_events, 0);
    }

    // 10. Vertically unreachable target (1.0 m above mesh, beyond vert_tol=0.35 m) at tol=0.04 m
    //     walks underneath to within exact tol and transitions cleanly to Blocked once.
    {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
        let mut ag = NavAgent::new(0.34, 2.0)
            .with_arrival_tolerance(0.04)
            .with_target(Vec3::new(2.0, 1.0, 0.0));
        ag.repath_interval = 0.25;
        sim.world.insert(e, ag);

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..150 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let paths = sim
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert_eq!(st.status, NavAgentStatus::Blocked);
        assert_eq!(st.velocity, Vec3::ZERO);
        let dx = pos.x - 2.0;
        let dz = pos.z;
        assert!((dx * dx + dz * dz).sqrt() <= 0.04, "pos={pos:?}");
        assert!(paths >= 2);
        assert_eq!(blocked_events, 1);
        assert_eq!(arrived_events, 0);
    }

    // 11. Obstacle-occluded targets at `tol = 0.04 m` block cleanly at the rim, and once the
    //     non-path-blocking obstacle leaves, resume steering all the way to `Arrived` (both
    //     interior on-mesh and 45-degree diagonal boundary-edge `Blocked` micro-snap recovery).
    {
        // 11a. Interior on-mesh target recovery.
        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(2.0, 0.0);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-2.0, 0.0)));
        let mut ag = NavAgent::new(0.35, 3.0)
            .with_arrival_tolerance(0.04)
            .with_target(goal);
        ag.repath_interval = 0.0;
        sim.world.insert(e, ag);

        let obs = sim.world.spawn();
        sim.world
            .insert(obs, Transform::from_translation(Vec3::new(2.0, 0.5, 0.0)));
        let mut no = NavObstacle::cylinder(0.8, 1.5);
        no.blocks_path = false;
        sim.world.insert(obs, no);

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..180 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let st_blocked = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st_blocked.status, NavAgentStatus::Blocked);
        assert_eq!(st_blocked.velocity, Vec3::ZERO);
        assert_eq!(blocked_events, 1);
        assert_eq!(arrived_events, 0);

        // Move the non-blocking obstacle away; hold-still must not freeze the agent at 0.15 m.
        sim.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(obs)
            .unwrap()
            .translation = Vec3::new(-4.0, 0.5, -4.0);
        for _ in 0..180 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos_after = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st_after = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let paths = sim
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert_eq!(st_after.status, NavAgentStatus::Arrived);
        assert_eq!(st_after.velocity, Vec3::ZERO);
        assert!(pos_after.distance(goal) <= 0.04, "pos_after={pos_after:?}");
        assert_eq!(blocked_events, 1);
        assert_eq!(arrived_events, 1);
        assert_eq!(paths, 1);

        // 11b. Diagonal boundary-edge reachable off-mesh target recovery while `status == Blocked`
        //      (`repath_interval == 0.0`): exercises `exact_micro_snap` on `NavAgentStatus::Blocked`.
        let diag_tri = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 5.0), p(5.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let mut sim_b = default_sim(&app);
        sim_b
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(diag_tri);
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let edge_pt = p(2.5, 2.5);
        let goal_diag = edge_pt + Vec3::new(inv_s2, 0.0, inv_s2) * 0.03999;
        let e_b = sim_b.world.spawn();
        sim_b
            .world
            .insert(e_b, Transform::from_translation(p(0.5, 0.5)));
        let mut ag_b = NavAgent::new(0.35, 3.0)
            .with_arrival_tolerance(0.04)
            .with_target(goal_diag);
        ag_b.repath_interval = 0.0;
        sim_b.world.insert(e_b, ag_b);

        let obs_b = sim_b.world.spawn();
        sim_b.world.insert(
            obs_b,
            Transform::from_translation(Vec3::new(edge_pt.x, 0.5, edge_pt.z)),
        );
        let mut no_b = NavObstacle::cylinder(0.6, 1.5);
        no_b.blocks_path = false;
        sim_b.world.insert(obs_b, no_b);

        let mut arr_b = 0u32;
        let mut blk_b = 0u32;
        let mut cur_b = 0u64;
        for _ in 0..180 {
            sim_b.step().unwrap();
            let (a, b) = count_events(&sim_b, e_b, &mut cur_b);
            arr_b += a;
            blk_b += b;
        }
        let pos_b_blocked = sim_b
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_b)
            .unwrap()
            .translation;
        let st_b_blocked = sim_b
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_b)
            .unwrap()
            .clone();
        assert_eq!(st_b_blocked.status, NavAgentStatus::Blocked);
        assert_eq!(st_b_blocked.velocity, Vec3::ZERO);
        assert!(
            pos_b_blocked.distance(goal_diag) > 0.5,
            "agent must block at obstacle rim before recovery, pos={pos_b_blocked:?}"
        );
        assert_eq!(blk_b, 1);
        assert_eq!(arr_b, 0);

        sim_b
            .world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(obs_b)
            .unwrap()
            .translation = Vec3::new(-4.0, 0.5, -4.0);
        for _ in 0..180 {
            sim_b.step().unwrap();
            let (a, b) = count_events(&sim_b, e_b, &mut cur_b);
            arr_b += a;
            blk_b += b;
        }
        let pos_b = sim_b
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_b)
            .unwrap()
            .translation;
        let st_b = sim_b
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_b)
            .unwrap()
            .clone();
        let paths_b = sim_b
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert_eq!(
            st_b.status,
            NavAgentStatus::Arrived,
            "Blocked diagonal edge recovery must reach Arrived, pos={pos_b:?} vel={:?}",
            st_b.velocity
        );
        assert!(pos_b.distance(goal_diag) <= 0.04, "pos_b={pos_b:?}");
        assert_eq!(st_b.velocity, Vec3::ZERO);
        assert_eq!(blk_b, 1);
        assert_eq!(arr_b, 1);
        assert_eq!(paths_b, 1);

        // 11b-micro: Explicitly verify `exact_micro_snap` on `NavAgentStatus::Blocked` by
        //            blocking an agent right inside `(0, 2e-4 m]` of `edge_pt` at a verified
        //            `move_along_surface` wall-pullback position (`m = 301 * 2^-22`) before recovery.
        let diag_tri_bm = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 5.0), p(5.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let u22_bm = (1.0_f64 / ((1u64 << 22) as f64)) as f32;
        let mut sim_bm = default_sim(&app);
        sim_bm
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(diag_tri_bm.clone());
        let e_bm = sim_bm.world.spawn();
        let start_bm = p(2.5 - 301.0 * u22_bm, 2.5 - 301.0 * u22_bm);
        sim_bm
            .world
            .insert(e_bm, Transform::from_translation(start_bm));
        let mut ag_bm = NavAgent::new(0.1, 1.0)
            .with_arrival_tolerance(0.04)
            .with_target(goal_diag);
        ag_bm.repath_interval = 0.0;
        sim_bm.world.insert(e_bm, ag_bm);
        let obs_bm = sim_bm.world.spawn();
        let obs_bm_pos = edge_pt + Vec3::new(inv_s2, 0.0, inv_s2) * (0.25 - 1e-4);
        sim_bm.world.insert(
            obs_bm,
            Transform::from_translation(Vec3::new(obs_bm_pos.x, 0.5, obs_bm_pos.z)),
        );
        let mut no_bm = NavObstacle::cylinder(0.15, 1.5);
        no_bm.blocks_path = false;
        sim_bm.world.insert(obs_bm, no_bm);

        let mut bm_arr = 0u32;
        let mut bm_blk = 0u32;
        let mut bm_cur = 0u64;
        for _ in 0..3 {
            sim_bm.step().unwrap();
            let (a, b) = count_events(&sim_bm, e_bm, &mut bm_cur);
            bm_arr += a;
            bm_blk += b;
        }
        let pos_bm_pre = sim_bm
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_bm)
            .unwrap()
            .translation;
        let st_bm_pre = sim_bm
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_bm)
            .unwrap()
            .clone();
        let pre_dist_bm = pos_bm_pre.distance(edge_pt);
        assert_eq!(st_bm_pre.status, NavAgentStatus::Blocked);
        assert!(
            pre_dist_bm > 0.0 && pre_dist_bm <= 2e-4,
            "11b-micro must start recovery Blocked inside (0, 2e-4 m], dist={pre_dist_bm}"
        );
        let pre_np_bm = nearest_point(&diag_tri_bm, pos_bm_pre, 2.0, u32::MAX)
            .unwrap()
            .unwrap();
        let raw_slide_bm = move_along_surface(&diag_tri_bm, pre_np_bm, edge_pt, u32::MAX)
            .unwrap()
            .pos;
        assert!(
            raw_slide_bm.distance(goal_diag) > 0.04,
            "11b-micro must non-vacuously trigger move_along_surface pullback without Blocked exact_micro_snap: {raw_slide_bm:?}"
        );
        assert_eq!(bm_blk, 1);
        assert_eq!(bm_arr, 0);

        sim_bm
            .world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(obs_bm)
            .unwrap()
            .translation = Vec3::new(-4.0, 0.5, -4.0);
        for _ in 0..5 {
            sim_bm.step().unwrap();
            let (a, b) = count_events(&sim_bm, e_bm, &mut bm_cur);
            bm_arr += a;
            bm_blk += b;
        }
        let pos_bm = sim_bm
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_bm)
            .unwrap()
            .translation;
        let st_bm = sim_bm
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_bm)
            .unwrap()
            .clone();
        let paths_bm = sim_bm
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert_eq!(st_bm.status, NavAgentStatus::Arrived);
        assert_eq!(pos_bm, edge_pt);
        assert_eq!(st_bm.velocity, Vec3::ZERO);
        assert_eq!(bm_blk, 1);
        assert_eq!(bm_arr, 1);
        assert_eq!(paths_bm, 1);

        // 11c. Low-accel `Blocked` recovery inside `2e-4 m` at 120 Hz with `repath_interval <= dt`
        //      (`max_accel = 0.1`, `repath_interval = 0.005`): `keep_stalled_blocked` must not
        //      reset `steered_vel` and freeze velocity ramping below `move_along_surface`'s `1e-5 m`.
        let app120 = nav_app(120);
        let mut sim_r = default_sim(&app120);
        sim_r
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e_r = sim_r.world.spawn();
        sim_r
            .world
            .insert(e_r, Transform::from_translation(p(4.99985, 0.0)));
        let mut ag_r = NavAgent::new(0.1, 0.5)
            .with_arrival_tolerance(0.04)
            .with_target(p(5.03999, 0.0));
        ag_r.max_accel = 0.1;
        ag_r.repath_interval = 0.005;
        sim_r.world.insert(e_r, ag_r);
        let obs_r = sim_r.world.spawn();
        sim_r.world.insert(
            obs_r,
            Transform::from_translation(Vec3::new(5.2499, 0.5, 0.0)),
        );
        let mut no_r = NavObstacle::cylinder(0.15, 1.5);
        no_r.blocks_path = false;
        sim_r.world.insert(obs_r, no_r);

        let mut r_arr = 0u32;
        let mut r_blk = 0u32;
        let mut r_cur = 0u64;
        for _ in 0..3 {
            sim_r.step().unwrap();
            let (a, b) = count_events(&sim_r, e_r, &mut r_cur);
            r_arr += a;
            r_blk += b;
        }
        let st_r_pre = sim_r
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_r)
            .unwrap()
            .clone();
        assert_eq!(st_r_pre.status, NavAgentStatus::Blocked);
        assert_eq!(r_blk, 1);
        assert_eq!(r_arr, 0);

        sim_r
            .world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(obs_r)
            .unwrap()
            .translation = Vec3::new(-4.0, 0.5, -4.0);
        for _ in 0..30 {
            sim_r.step().unwrap();
            let (a, b) = count_events(&sim_r, e_r, &mut r_cur);
            r_arr += a;
            r_blk += b;
        }
        let st_r = sim_r
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_r)
            .unwrap()
            .clone();
        let paths_r = sim_r
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert!(
            paths_r >= 5,
            "11c must exercise periodic repathing during low-accel recovery, paths={paths_r}"
        );
        assert_eq!(
            st_r.status,
            NavAgentStatus::Arrived,
            "11c low-accel recovery must reach Arrived, st={st_r:?}"
        );
        assert_eq!(st_r.velocity, Vec3::ZERO);
        assert_eq!(r_blk, 1);
        assert_eq!(r_arr, 1);
    }

    // 12. `integrate_transforms = false` at `tol = 0.04 m` inside `0.15 m` of a reachable goal
    //     must remain `Moving` with non-zero velocity toward the goal (never `Blocked`).
    {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .integrate_transforms = false;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let goal = p(2.0, 0.0);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(1.92, 0.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(0.04)
                .with_target(goal),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..10 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Moving);
        assert!(
            st.velocity.x > 0.1,
            "steering-only mode must drive toward goal inside 0.15 m, got {:?}",
            st.velocity
        );
        assert_eq!(arrived_events, 0);
        assert_eq!(blocked_events, 0);
    }

    // 13. `PathStatus::Partial` (capped `max_astar_expansions`) with `tol = 0.04 m` walks to
    //     within `0.04 m` of its partial frontier, stops as `Blocked` once, and holds still.
    {
        let mut verts = Vec::new();
        let mut polys = Vec::new();
        for i in 0..=24u32 {
            let x = i as f32 * 2.0;
            verts.push(p(x, 0.0));
            verts.push(p(x, 2.0));
        }
        for i in 0..24u32 {
            let b = i * 2;
            polys.push(PolyInput::new(vec![b, b + 1, b + 3, b + 2]));
        }
        let strip = NavMesh::from_polys(verts, &polys).unwrap();
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_astar_expansions = 16;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(strip);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(1.0, 1.0)));
        let mut ag = NavAgent::new(0.34, 10.0)
            .with_arrival_tolerance(0.04)
            .with_target(p(47.0, 1.0));
        ag.repath_interval = 0.0;
        sim.world.insert(e, ag);

        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..300 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Blocked);
        let last_wp = *st.path.last().expect("partial path retains frontier");
        assert!(
            last_wp.x < 40.0,
            "partial path must stop short of x=47.0, got {last_wp:?}"
        );
        assert!(
            pos.distance(last_wp) <= 0.04,
            "partial agent must settle within tol=0.04 of frontier {last_wp:?}, pos={pos:?}"
        );
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(blocked_events, 1);
        assert_eq!(arrived_events, 0);
    }

    // 14. `max_speed == 0.0` inside `0.15 m` of a reachable on-mesh goal with `tol = 0.04 m`
    //     stays `Moving` with zero velocity rather than falsely marking `Blocked`.
    {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(1.92, 0.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 0.0)
                .with_arrival_tolerance(0.04)
                .with_target(p(2.0, 0.0)),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..30 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(st.status, NavAgentStatus::Moving);
        assert_eq!(st.velocity, Vec3::ZERO);
        assert_eq!(arrived_events, 0);
        assert_eq!(blocked_events, 0);
    }

    // 15. Peer push-out displacing a `Blocked` off-mesh agent back beyond `tol = 0.04 m` lets
    //     it step cleanly back within 0.04 m (full XZ) of `(5.0, 0.0, 0.0)` without event spam.
    {
        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let frontier = p(5.0, 0.0);
        let e_off = sim.world.spawn();
        sim.world
            .insert(e_off, Transform::from_translation(p(4.0, 0.0)));
        let mut ag_off = NavAgent::new(0.35, 3.0)
            .with_arrival_tolerance(0.04)
            .with_target(p(8.0, 0.0));
        ag_off.repath_interval = 0.0;
        sim.world.insert(e_off, ag_off);

        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..90 {
            sim.step().unwrap();
            let (_, b) = count_events(&sim, e_off, &mut ev_cursor);
            blocked_events += b;
        }
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_off)
                .unwrap()
                .status,
            NavAgentStatus::Blocked
        );
        assert_eq!(blocked_events, 1);

        // Spawn an overlapping peer beside `e_off` at `(4.95, 0.0, 0.25)` to displace it > 0.04 m
        // from `(5.0, 0.0, 0.0)`, then let the peer walk away so `e_off` recovers in full XZ.
        let peer = sim.world.spawn();
        sim.world
            .insert(peer, Transform::from_translation(p(4.95, 0.25)));
        sim.world.insert(
            peer,
            NavAgent::new(0.35, 3.0)
                .with_arrival_tolerance(0.1)
                .with_target(p(1.0, 3.0)),
        );
        sim.step().unwrap();
        let (_, b0) = count_events(&sim, e_off, &mut ev_cursor);
        blocked_events += b0;
        let nudged_pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_off)
            .unwrap()
            .translation;
        assert!(
            nudged_pos.distance(frontier) > 0.04,
            "peer must genuinely displace e_off beyond tol=0.04 m, got {nudged_pos:?}"
        );

        for _ in 0..180 {
            sim.step().unwrap();
            let (_, b) = count_events(&sim, e_off, &mut ev_cursor);
            blocked_events += b;
        }
        let pos_off = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_off)
            .unwrap()
            .translation;
        let st_off = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_off)
            .unwrap()
            .clone();
        assert_eq!(st_off.status, NavAgentStatus::Blocked);
        assert!(
            pos_off.distance(frontier) <= 0.04,
            "e_off must recover in full XZ within 0.04 m of {frontier:?}, got {pos_off:?}"
        );
        assert_eq!(st_off.velocity, Vec3::ZERO);
        assert_eq!(blocked_events, 1, "peer nudge must not spam Blocked events");

        // 15b. Low-accel (`max_accel = 0.1`) displaced-frontier recovery while already `Blocked`
        //      must zero velocity immediately upon re-entering `dist <= 0.04` instead of coasting.
        let mut sim_la15 = default_sim(&app);
        sim_la15
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e_la15 = sim_la15.world.spawn();
        sim_la15
            .world
            .insert(e_la15, Transform::from_translation(p(4.99, 0.0)));
        let mut ag_la15 = NavAgent::new(0.34, 0.9)
            .with_arrival_tolerance(0.04)
            .with_target(p(8.0, 0.0));
        ag_la15.max_accel = 0.1;
        ag_la15.repath_interval = 0.0;
        sim_la15.world.insert(e_la15, ag_la15);
        sim_la15.step().unwrap();
        assert_eq!(
            sim_la15
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_la15)
                .unwrap()
                .status,
            NavAgentStatus::Blocked
        );
        // Nudge `e_la15` outside `hold_tol` (`0.04 m`) and let it steer back in with `max_accel = 0.1`.
        sim_la15
            .world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(e_la15)
            .unwrap()
            .translation = p(4.90, 0.0);
        let mut entered_tol_tick = None;
        for tick in 0..300 {
            sim_la15.step().unwrap();
            let pos = sim_la15
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e_la15)
                .unwrap()
                .translation;
            let st = sim_la15
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_la15)
                .unwrap()
                .clone();
            if pos.distance(frontier) <= 0.04 {
                assert_eq!(
                    st.velocity,
                    Vec3::ZERO,
                    "15b must zero velocity immediately on re-entering hold_tol (tick {tick}), pos={pos:?}"
                );
                entered_tol_tick = Some(tick);
                break;
            }
        }
        assert!(
            entered_tol_tick.is_some(),
            "15b low-accel Blocked agent must re-enter hold_tol"
        );
        // Step several more ticks and verify it stays stopped inside `0.04 m` without coasting out.
        for _ in 0..15 {
            sim_la15.step().unwrap();
            let pos = sim_la15
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e_la15)
                .unwrap()
                .translation;
            let st = sim_la15
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_la15)
                .unwrap()
                .clone();
            assert!(pos.distance(frontier) <= 0.04, "15b coasted out: {pos:?}");
            assert_eq!(st.velocity, Vec3::ZERO);
            assert_eq!(st.status, NavAgentStatus::Blocked);
        }
    }

    // 16. Vertical-locked (`integrate_transforms = true, snap_to_surface = false`) agents under an
    //     elevated quad (`y = 1.5`) transition cleanly to `Blocked` both directly under an on-deck
    //     target (16a) and within `(1e-12, 1e-5]` of a displaced off-mesh frontier (16b).
    {
        let high_quad = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, 1.5, -5.0),
                Vec3::new(-5.0, 1.5, 5.0),
                Vec3::new(5.0, 1.5, 5.0),
                Vec3::new(5.0, 1.5, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);

        // 16a. Directly beneath reachable on-deck target (`dist_last == 0.0`).
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .snap_to_surface = false;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(high_quad.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(0.04)
                .with_target(Vec3::new(0.0, 1.5, 0.0)),
        );
        let mut arrived_events = 0u32;
        let mut blocked_events = 0u32;
        let mut ev_cursor = 0u64;
        for _ in 0..30 {
            sim.step().unwrap();
            let (a, b) = count_events(&sim, e, &mut ev_cursor);
            arrived_events += a;
            blocked_events += b;
        }
        let st = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let paths_a = sim
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert_eq!(st.status, NavAgentStatus::Blocked);
        assert_eq!(st.velocity, Vec3::ZERO);
        assert!(paths_a >= 2, "16a periodic repath must execute");
        assert_eq!(blocked_events, 1);
        assert_eq!(arrived_events, 0);

        // 16b. Displaced off-mesh frontier entering `(1e-12, 1e-5]` under `STEER_EPS`.
        let mut sim_disp = default_sim(&app);
        sim_disp
            .world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .snap_to_surface = false;
        sim_disp
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(high_quad);
        let e_disp = sim_disp.world.spawn();
        sim_disp
            .world
            .insert(e_disp, Transform::from_translation(p(4.9998, 0.0)));
        let mut ag_disp = NavAgent::new(0.34, 0.00585)
            .with_arrival_tolerance(0.04)
            .with_target(Vec3::new(5.10, 1.5, 0.0));
        ag_disp.repath_interval = 0.25;
        sim_disp.world.insert(e_disp, ag_disp);
        let mut disp_arr = 0u32;
        let mut disp_blk = 0u32;
        let mut disp_cur = 0u64;
        for _ in 0..30 {
            sim_disp.step().unwrap();
            let (a, b) = count_events(&sim_disp, e_disp, &mut disp_cur);
            disp_arr += a;
            disp_blk += b;
        }
        let pos_disp = sim_disp
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e_disp)
            .unwrap()
            .translation;
        let st_disp = sim_disp
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_disp)
            .unwrap()
            .clone();
        let paths_disp = sim_disp
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        let d_disp = 5.0 - pos_disp.x;
        assert!(
            d_disp > 1e-12 && d_disp <= 1e-5,
            "16b must non-vacuously land inside (1e-12, 1e-5], got d={d_disp}"
        );
        assert!(paths_disp >= 2, "16b periodic repath must execute");
        assert_eq!(st_disp.status, NavAgentStatus::Blocked);
        assert_eq!(st_disp.velocity, Vec3::ZERO);
        assert_eq!(disp_blk, 1);
        assert_eq!(disp_arr, 0);
    }

    // 17. Snapshot/restore determinism parity at tol=0.01 m across a mid-approach (< 0.15 m) snap.
    {
        let app = nav_app(30);
        let mut sim_a = default_sim(&app);
        let mut sim_b = default_sim(&app);
        let goal = p(2.0, 0.0);
        for s in [&mut sim_a, &mut sim_b] {
            s.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_quad.clone());
            let e = s.world.spawn();
            s.world.insert(e, Transform::from_translation(Vec3::ZERO));
            s.world.insert(
                e,
                NavAgent::new(0.34, 0.9)
                    .with_arrival_tolerance(0.01)
                    .with_target(goal),
            );
        }
        sim_a.steps(65).unwrap();
        let mid_e = sim_a.world.try_column::<NavAgent>().unwrap().entities()[0];
        let mid_pos = sim_a
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(mid_e)
            .unwrap()
            .translation;
        let mid_st = sim_a
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(mid_e)
            .unwrap()
            .status;
        assert_eq!(mid_st, NavAgentStatus::Moving);
        assert!(
            mid_pos.distance(goal) < 0.15 && mid_pos.distance(goal) > 0.01,
            "snapshot must capture Moving inside (0.01, 0.15), got dist={:.5}",
            mid_pos.distance(goal)
        );
        let snap = sim_a.snapshot();
        sim_a.steps(115).unwrap();
        sim_b.steps(180).unwrap();
        assert_eq!(sim_a.hash().unwrap(), sim_b.hash().unwrap());
        sim_b.restore(&snap).unwrap();
        sim_b.steps(115).unwrap();
        assert_eq!(sim_a.hash().unwrap(), sim_b.hash().unwrap());
    }

    // 18. Cross-seam `exact_micro_snap -> move_along_surface` `else` fallback,
    //     periodic-repath-stable `stalled_at_boundary_wall`, and slow-agent forward progress.
    {
        let app = nav_app(30);
        let tol = 0.03125_f32;
        let two_quads = NavMesh::from_polys(
            vec![
                p(0.0, 0.0),
                p(0.0, 5.0),
                p(5.0, 5.0),
                p(5.0, 0.0),
                p(10.0, 5.0),
                p(10.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();

        // 18a. `150 um` cross-seam step (`> 1e-5`): `exact_micro_snap` rejects cross-poly snap,
        //      falls back to `move_along_surface`, crosses cleanly onto poly 1, and arrives.
        let mut sim_wide = default_sim(&app);
        sim_wide
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(two_quads);
        let e_wide = sim_wide.world.spawn();
        sim_wide
            .world
            .insert(e_wide, Transform::from_translation(p(4.99995, 5.0)));
        sim_wide.world.insert(
            e_wide,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(tol)
                .with_target(p(5.0001, 5.0 + tol)),
        );
        let mut w_arr = 0u32;
        let mut w_blk = 0u32;
        let mut w_cur = 0u64;
        for _ in 0..10 {
            sim_wide.step().unwrap();
            let (a, b) = count_events(&sim_wide, e_wide, &mut w_cur);
            w_arr += a;
            w_blk += b;
        }
        let st_wide = sim_wide
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_wide)
            .unwrap()
            .clone();
        assert_eq!(st_wide.status, NavAgentStatus::Arrived);
        assert_eq!(st_wide.velocity, Vec3::ZERO);
        assert_eq!(w_arr, 1);
        assert_eq!(w_blk, 0);

        // 18b. `7 um` cross-seam step colinear with outward normal (`<= 1e-5` inside
        //      `move_along_surface`'s `rem_sq <= 1e-10` threshold) run across 60 ticks (past
        //      multiple periodic repaths): stays `Blocked` with zero event flapping.
        let seam_tri = NavMesh::from_polys(
            vec![
                p(0.0, 0.0),
                p(0.0, 5.0),
                p(5.0, 5.0),
                p(5.0, 0.0),
                p(10.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4]),
            ],
        )
        .unwrap();
        let mut sim_thin = default_sim(&app);
        sim_thin
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(seam_tri);
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let last_wp_thin = p(5.000_004, 4.999_996);
        let start_thin = p(4.999_999, 4.999_991);
        let target_thin = last_wp_thin + Vec3::new(inv_s2, 0.0, inv_s2) * (tol - 1e-6);
        let e_thin = sim_thin.world.spawn();
        sim_thin
            .world
            .insert(e_thin, Transform::from_translation(start_thin));
        sim_thin.world.insert(
            e_thin,
            NavAgent::new(0.34, 0.9)
                .with_arrival_tolerance(tol)
                .with_target(target_thin),
        );
        let mut t_arr = 0u32;
        let mut t_blk = 0u32;
        let mut t_computed = 0u32;
        let mut t_cur = 0u64;
        for _ in 0..60 {
            sim_thin.step().unwrap();
            let evs = sim_thin.world.try_events::<NavEvent>().unwrap();
            for ev in evs.read_from(&mut t_cur) {
                if ev.agent == e_thin {
                    match ev.kind {
                        NavEventKind::Arrived => t_arr += 1,
                        NavEventKind::Blocked => t_blk += 1,
                        NavEventKind::PathComputed => t_computed += 1,
                        _ => {}
                    }
                }
            }
        }
        let st_thin = sim_thin
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_thin)
            .unwrap()
            .clone();
        let paths_thin = sim_thin
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert!(paths_thin >= 2, "18b periodic repath must execute");
        assert_eq!(st_thin.status, NavAgentStatus::Blocked);
        assert_eq!(st_thin.velocity, Vec3::ZERO);
        assert_eq!(t_blk, 1, "periodic repath must not flap Blocked events");
        assert_eq!(
            t_computed, 1,
            "periodic repath must not emit PathComputed while stalled Blocked"
        );
        assert_eq!(t_arr, 0);

        // 18c. Very slow valid agent (`max_speed = 0.001 m/s` at 60 Hz, `step_len = 1.67e-5 m`,
        //      above `move_along_surface`'s `1e-5 m` minimum) making 100% of its commanded step
        //      inside `2e-4 m` must remain `Moving` with monotonic progress until `Arrived`.
        let app60 = nav_app(60);
        let mut sim_slow = default_sim(&app60);
        sim_slow
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_quad.clone());
        let e_slow = sim_slow.world.spawn();
        sim_slow
            .world
            .insert(e_slow, Transform::from_translation(p(4.99985, 0.0)));
        sim_slow.world.insert(
            e_slow,
            NavAgent::new(0.34, 0.001)
                .with_arrival_tolerance(0.04)
                .with_target(p(5.03999, 0.0)),
        );
        let mut prev_x = 4.99985_f32;
        let mut slow_arr = 0u32;
        let mut slow_blk = 0u32;
        let mut slow_cur = 0u64;
        for tick in 0..8 {
            sim_slow.step().unwrap();
            let (a, b) = count_events(&sim_slow, e_slow, &mut slow_cur);
            slow_arr += a;
            slow_blk += b;
            let cur_x = sim_slow
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e_slow)
                .unwrap()
                .translation
                .x;
            assert!(
                cur_x > prev_x,
                "slow agent must strictly advance on tick {tick}: prev_x={prev_x}, cur_x={cur_x}"
            );
            let st_mid = sim_slow
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_slow)
                .unwrap()
                .status;
            assert_eq!(
                st_mid,
                NavAgentStatus::Moving,
                "slow agent must remain Moving while closing on tick {tick}"
            );
            prev_x = cur_x;
        }
        for _ in 0..4 {
            sim_slow.step().unwrap();
            let (a, b) = count_events(&sim_slow, e_slow, &mut slow_cur);
            slow_arr += a;
            slow_blk += b;
        }
        let st_slow = sim_slow
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_slow)
            .unwrap()
            .clone();
        assert_eq!(st_slow.status, NavAgentStatus::Arrived);
        assert_eq!(st_slow.velocity, Vec3::ZERO);
        assert_eq!(slow_blk, 0);
        assert_eq!(slow_arr, 1);

        // 18b-low-accel: Low-accel (`max_accel = 0.1` @ 120 Hz) cross-seam micro-stall stays
        //                `Blocked` without flapping `Blocked` or `PathComputed` events.
        let seam_tri_la = NavMesh::from_polys(
            vec![
                p(0.0, 0.0),
                p(0.0, 5.0),
                p(5.0, 5.0),
                p(5.0, 0.0),
                p(10.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4]),
            ],
        )
        .unwrap();
        let app120 = nav_app(120);
        let mut sim_la = default_sim(&app120);
        sim_la
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(seam_tri_la);
        let u = (1.0_f64 / ((1u64 << 21) as f64)) as f32;
        let last_wp_la = p(5.0 + 8.0 * u, 5.0 - 8.0 * u);
        let start_la = p(5.0 - 5.0 * u, 5.0 - 21.0 * u);
        let target_la = last_wp_la + Vec3::new(inv_s2, 0.0, inv_s2) * (tol - 1e-6);
        let e_la = sim_la.world.spawn();
        sim_la
            .world
            .insert(e_la, Transform::from_translation(start_la));
        let mut ag_la = NavAgent::new(0.34, 0.9)
            .with_arrival_tolerance(tol)
            .with_target(target_la);
        ag_la.max_accel = 0.1;
        ag_la.repath_interval = 0.005;
        sim_la.world.insert(e_la, ag_la);
        let mut la_arr = 0u32;
        let mut la_blk = 0u32;
        let mut la_computed = 0u32;
        let mut la_cur = 0u64;
        for _ in 0..40 {
            sim_la.step().unwrap();
            let evs = sim_la.world.try_events::<NavEvent>().unwrap();
            for ev in evs.read_from(&mut la_cur) {
                if ev.agent == e_la {
                    match ev.kind {
                        NavEventKind::Arrived => la_arr += 1,
                        NavEventKind::Blocked => la_blk += 1,
                        NavEventKind::PathComputed => la_computed += 1,
                        _ => {}
                    }
                }
            }
        }
        let st_la_even = sim_la
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_la)
            .unwrap()
            .clone();
        let paths_la = sim_la
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .paths_computed;
        assert!(paths_la >= 2, "18b-low-accel periodic repath must execute");
        assert_eq!(st_la_even.status, NavAgentStatus::Blocked);
        assert_eq!(
            st_la_even.velocity,
            Vec3::ZERO,
            "18b-low-accel even tick must zero velocity after unperturbed stall tick"
        );
        // Step one more tick (odd tick 41): low-accel ramp takes 1 clamped velocity tick while
        // keeping `status == Blocked` and emitting zero duplicate events.
        sim_la.step().unwrap();
        {
            let evs = sim_la.world.try_events::<NavEvent>().unwrap();
            for ev in evs.read_from(&mut la_cur) {
                if ev.agent == e_la {
                    match ev.kind {
                        NavEventKind::Arrived => la_arr += 1,
                        NavEventKind::Blocked => la_blk += 1,
                        NavEventKind::PathComputed => la_computed += 1,
                        _ => {}
                    }
                }
            }
        }
        let st_la_odd = sim_la
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_la)
            .unwrap()
            .clone();
        assert_eq!(st_la_odd.status, NavAgentStatus::Blocked);
        assert!(
            st_la_odd.velocity.length() > 0.0,
            "18b-low-accel odd tick documents the recurring accel-clamped ramp tick"
        );
        sim_la.step().unwrap();
        let st_la_next_zero = sim_la
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e_la)
            .unwrap()
            .clone();
        assert_eq!(st_la_next_zero.status, NavAgentStatus::Blocked);
        assert_eq!(st_la_next_zero.velocity, Vec3::ZERO);
        assert_eq!(la_blk, 1);
        assert_eq!(la_computed, 1);
        assert_eq!(la_arr, 0);

        // 18d. Independent `same_poly_snap` guard isolation (`18d-y` isolates `surface_y_eps`
        //      while `endpoint_reaches_target(clamped, ...)` is `true`; `18d-env` isolates
        //      `endpoint_reaches_target(clamped, ...)` while `surface_y_eps` is `true`). Both
        //      seed the real empty-obstacle hash so Step `3b` does not replan, and place the agent
        //      `5e-6 m` (`<= 1e-5 m`) short so `same_poly_snap == false` leaves `x == start_st_x`
        //      while `same_poly_snap == true` would snap `x` to `2.0`.
        let empty_obs_hash = {
            let mut probe = default_sim(&app);
            probe
                .world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_quad.clone());
            let ep = probe.world.spawn();
            probe
                .world
                .insert(ep, Transform::from_translation(p(0.0, 0.0)));
            probe
                .world
                .insert(ep, NavAgent::new(0.34, 1.5).with_target(p(1.0, 0.0)));
            probe.step().unwrap();
            probe
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(ep)
                .unwrap()
                .cached_obstacle_hash
        };
        assert_ne!(empty_obs_hash, 0);
        let start_st_x = 2.0_f32 - 5e-6_f32;
        for (label, upper_y, target_st) in [
            (
                "18d-y (surface_y_eps alone)",
                0.30_f32,
                Vec3::new(2.0 + 0.03125, 0.30, 2.0),
            ),
            (
                "18d-env (endpoint_reaches_target alone)",
                5e-5_f32,
                Vec3::new(2.0, 0.35002, 2.0),
            ),
        ] {
            let stacked_mesh = NavMesh::from_polys(
                vec![
                    // Lower deck poly 0: y = 0.0, x in [0, 4], z in [0, 4]
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 4.0),
                    Vec3::new(4.0, 0.0, 4.0),
                    Vec3::new(4.0, 0.0, 0.0),
                    // Overhanging upper deck poly 1: y = upper_y, x in [0, 4], z in [0, 4]
                    Vec3::new(0.0, upper_y, 0.0),
                    Vec3::new(0.0, upper_y, 4.0),
                    Vec3::new(4.0, upper_y, 4.0),
                    Vec3::new(4.0, upper_y, 0.0),
                ],
                &[
                    PolyInput::new(vec![0, 1, 2, 3]),
                    PolyInput::new(vec![4, 5, 6, 7]),
                ],
            )
            .unwrap();
            let mut sim_st = default_sim(&app);
            sim_st
                .world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(stacked_mesh);
            let e_st = sim_st.world.spawn();
            sim_st.world.insert(
                e_st,
                Transform::from_translation(Vec3::new(start_st_x, 0.0, 2.0)),
            );
            let mut ag_st = NavAgent::new(0.34, 1.5)
                .with_arrival_tolerance(0.03125)
                .with_target(target_st);
            ag_st.status = NavAgentStatus::Moving;
            ag_st.path = vec![
                Vec3::new(start_st_x, 0.0, 2.0),
                Vec3::new(2.0, upper_y, 2.0),
            ];
            ag_st.waypoint_index = 1;
            ag_st.cached_target = Some(target_st);
            ag_st.cached_mesh_version = sim_st.world.try_opaque::<NavMesh>().unwrap().version();
            ag_st.cached_obstacle_hash = empty_obs_hash;
            ag_st.repath_interval = 0.0;
            sim_st.world.insert(e_st, ag_st);
            let paths_st_before = sim_st
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .paths_computed;
            sim_st.step().unwrap();
            let paths_st_after = sim_st
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .paths_computed;
            let pos_st = sim_st
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e_st)
                .unwrap()
                .translation;
            let st_st = sim_st
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_st)
                .unwrap()
                .clone();
            assert_eq!(
                paths_st_after, paths_st_before,
                "{label}: must not replan in Step 3b so Step 5 same_poly_snap executes"
            );
            assert_eq!(
                pos_st.x, start_st_x,
                "{label}: must reject same_poly_snap and fall back to move_along_surface, pos={pos_st:?}"
            );
            assert!(
                pos_st.y.abs() <= 1e-4,
                "{label}: lower-deck agent must remain on y=0.0, pos={pos_st:?}"
            );
            assert_eq!(
                st_st.status,
                NavAgentStatus::Blocked,
                "{label}: lower-deck agent at y=0.0 must end Blocked (never Arrived or Unreachable), st={st_st:?}"
            );
        }

        // 18e. Non-axis-aligned slow micro-step (`max_speed = 0.0005 m/s` @ 60 Hz,
        //      `step_len = 8.33e-6 m <= 1e-5 m`) where `clamp_xz_length(pref_vel, max_speed) != pref_vel`
        //      by 1 ULP must recognize `unperturbed_vel` and terminate cleanly as `Blocked` across
        //      both avoidance-enabled `(2, 1.0)` and avoidance-disabled `(2, 0.0)` / `(0, 1.0)` modes.
        let max_sp_18e = 0.0005_f32;
        let tol_18e = 0.03125_f32;
        let goal_18e = p(5.03125, 0.0);
        let (start_18e, last_wp_18e) = (1..256u32)
            .find_map(|k| {
                let rx = (k as f32) * 0.037 + 0.11;
                let rz = ((257 - k) as f32) * 0.029 + 0.07;
                let rlen = (rx * rx + rz * rz).sqrt();
                let dx = (rx / rlen) * 1e-4;
                let dz = (rz / rlen) * 1e-4;
                let wp = p(5.0, 0.0);
                let st = p(5.0 - dx, -dz);
                let to_wp = Vec3::new(wp.x - st.x, 0.0, wp.z - st.z);
                let dist = (to_wp.x * to_wp.x + to_wp.z * to_wp.z).sqrt();
                let pref = Vec3::new(
                    (to_wp.x / dist) * max_sp_18e,
                    0.0,
                    (to_wp.z / dist) * max_sp_18e,
                );
                let clamped = scrim_nav::query::clamp_xz_length(pref, max_sp_18e);
                (clamped != pref
                    && st.x < 5.0
                    && st.z.abs() < 4.0
                    && st.distance(goal_18e) > tol_18e)
                    .then_some((st, wp))
            })
            .expect(
                "18e must find a non-axis-aligned direction where clamp_xz_length differs by 1 ULP",
            );
        assert!(start_18e.distance(last_wp_18e) <= 1.5e-4);
        assert!(start_18e.distance(goal_18e) > tol_18e);
        for (avoid_iters, avoid_weight) in [(2u32, 1.0_f32), (2u32, 0.0_f32), (0u32, 1.0_f32)] {
            let mut sim_18e = default_sim(&app60);
            sim_18e
                .world
                .try_resource_mut::<NavConfig>()
                .unwrap()
                .avoidance_iterations = avoid_iters;
            sim_18e
                .world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_quad.clone());
            let e_18e = sim_18e.world.spawn();
            sim_18e
                .world
                .insert(e_18e, Transform::from_translation(start_18e));
            let mut ag_18e = NavAgent::new(0.34, max_sp_18e)
                .with_arrival_tolerance(tol_18e)
                .with_target(goal_18e);
            ag_18e.avoidance_weight = avoid_weight;
            sim_18e.world.insert(e_18e, ag_18e);
            let mut e18_arr = 0u32;
            let mut e18_blk = 0u32;
            let mut e18_cur = 0u64;
            for _ in 0..10 {
                sim_18e.step().unwrap();
                let (a, b) = count_events(&sim_18e, e_18e, &mut e18_cur);
                e18_arr += a;
                e18_blk += b;
            }
            let st_18e = sim_18e
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e_18e)
                .unwrap()
                .clone();
            assert_eq!(
                st_18e.status,
                NavAgentStatus::Blocked,
                "18e (iters={avoid_iters}, weight={avoid_weight}) must terminate as Blocked: {st_18e:?}"
            );
            assert_eq!(
                st_18e.velocity,
                Vec3::ZERO,
                "iters={avoid_iters}, weight={avoid_weight}"
            );
            assert_eq!(e18_blk, 1, "iters={avoid_iters}, weight={avoid_weight}");
            assert_eq!(e18_arr, 0, "iters={avoid_iters}, weight={avoid_weight}");
        }
    }
}

#[test]
fn issue_279_non_coplanar_slope_portal_refinement_and_safety_regressions() {
    use scrim_math::dmath;

    let polyline_len = |wps: &[Vec3]| -> f32 {
        wps.windows(2)
            .map(|ab| (ab[1] - ab[0]).length())
            .sum::<f32>()
    };
    let max_xz_turn_deg = |wps: &[Vec3]| -> f32 {
        let mut worst = 0.0_f32;
        for tri in wps.windows(3) {
            let d0 = Vec3::new(tri[1].x - tri[0].x, 0.0, tri[1].z - tri[0].z);
            let d1 = Vec3::new(tri[2].x - tri[1].x, 0.0, tri[2].z - tri[1].z);
            let l0 = d0.length();
            let l1 = d1.length();
            if l0 > 1e-5 && l1 > 1e-5 {
                let cos_a = dmath::clamp((d0.x * d1.x + d0.z * d1.z) / (l0 * l1), -1.0, 1.0);
                let deg = dmath::acos(cos_a).to_degrees();
                worst = dmath::max(worst, deg);
            }
        }
        worst
    };
    let assert_segments_clear = |wps: &[Vec3], obs: &[ObstacleFootprint], r: f32, label: &str| {
        for ab in wps.windows(2) {
            for o in obs {
                if o.blocks_path {
                    assert!(
                        o.blocked_interval_on_segment(ab[0], ab[1], r).is_none(),
                        "{label}: segment {:?} -> {:?} penetrates obstacle {:?} (wps={wps:?})",
                        ab[0],
                        ab[1],
                        o.center
                    );
                }
            }
        }
    };

    // 1. Exact #279 reproducer matrix: flat (0), gentle rise (+0.01), downward drop (-0.14),
    // with off-route on-mesh obstacle (x=5) and off-mesh obstacle (x=30) across z in {0.0, 2.5}.
    for rise in [0.0_f32, 0.01, -0.14] {
        let p = |x: f32, z: f32| Vec3::new(x, if x > 0.0 { x * rise / 7.0 } else { 0.0 }, z);
        let vertices = vec![
            p(-7.0, -3.5),
            p(-7.0, 3.5),
            p(0.0, 3.5),
            p(0.0, -3.5),
            p(7.0, 3.5),
            p(7.0, -3.5),
        ];
        let mesh = NavMesh::from_polys(
            vertices,
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let tree = NavObstacle::cylinder(0.26, 1.0);
        for (z, x) in [(0.0_f32, 5.0_f32), (2.5, 5.0), (2.5, 30.0)] {
            let obstacles = [ObstacleFootprint::from_pose(
                p(x, -2.4),
                Quat::IDENTITY,
                tree.kind,
                tree.half_extents,
                true,
            )];
            let from = p(-0.6, z);
            let to = p(0.6, z);
            let path = find_path(
                &mesh,
                from,
                to,
                &PathQuery {
                    agent_radius: 0.34,
                    obstacles: &obstacles,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(path.status, PathStatus::Complete);
            let dist = polyline_len(&path.waypoints);
            let edge = p(0.0, z);
            let direct = (edge - from).length() + (to - edge).length();
            assert!(
                (dist - direct).abs() < 1e-4,
                "rise={rise} x={x} z={z}: expected direct length {direct:.5}, got {dist:.5} (wps={:?})",
                path.waypoints
            );
            assert!(
                max_xz_turn_deg(&path.waypoints) < 1.0,
                "rise={rise} x={x} z={z}: unexpected hairpin turn (wps={:?})",
                path.waypoints
            );
            if rise != 0.0 && x < 7.0 {
                assert!(
                    path.waypoints
                        .iter()
                        .any(|w| w.x.abs() <= 1e-5 && (w.z - z).abs() <= 1e-4),
                    "rise={rise} z={z}: expected grade-change surface waypoint at (0, 0, {z}), got {:?}",
                    path.waypoints
                );
            }
            assert_segments_clear(&path.waypoints, &obstacles, 0.34, "repro_279");
        }
    }

    // 2. Multi-quad rolling terrain (12 alternating uphill/downhill quads) with an off-route
    // obstacle on quad 10: global XZ funnel must refine ALL 11 portals in O(R) to z = 2.8.
    {
        let mut verts = Vec::new();
        let mut polys = Vec::new();
        let ys = [
            0.0_f32, 0.12, 0.04, 0.22, 0.10, 0.35, 0.18, 0.40, 0.25, 0.50, 0.32, 0.60, 0.45,
        ];
        for (i, &y) in ys.iter().enumerate() {
            let x = (i as f32) * 2.0;
            verts.push(Vec3::new(x, y, -3.5));
            verts.push(Vec3::new(x, y, 3.5));
        }
        for i in 0..12usize {
            let a = (i * 2) as u32;
            polys.push(PolyInput::new(vec![a, a + 1, a + 3, a + 2]));
        }
        let mesh = NavMesh::from_polys(verts, &polys).unwrap();
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(21.0, 0.4, -2.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.3, 1.0, 0.3),
            true,
        )];
        let from = Vec3::new(0.5, mesh.poly_surface_y(0, 0.5, 2.8), 2.8);
        let to = Vec3::new(23.5, mesh.poly_surface_y(11, 23.5, 2.8), 2.8);
        let path = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.3,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(path.status, PathStatus::Complete);
        for wp in &path.waypoints {
            assert!(
                (wp.z - 2.8).abs() < 1e-3,
                "rolling terrain waypoint bowed off z=2.8: {wp:?} (all={:?})",
                path.waypoints
            );
        }
        assert!(max_xz_turn_deg(&path.waypoints) < 0.5);
        assert_segments_clear(&path.waypoints, &obs, 0.3, "rolling_12");
    }

    // 3. L-shaped non-coplanar corridor with a shared inner-corner vertex across 3 quads
    // (verifies multi-segment XZ funnel apex tracking + shared-vertex fan portals).
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, 0.0), // 0
                Vec3::new(0.0, 0.0, 4.0), // 1
                Vec3::new(4.0, 0.0, 4.0), // 2 (shared inner corner)
                Vec3::new(4.0, 0.0, 0.0), // 3
                Vec3::new(8.0, 0.2, 4.0), // 4 (corner outer)
                Vec3::new(8.0, 0.2, 0.0), // 5
                Vec3::new(4.0, 0.4, 8.0), // 6
                Vec3::new(8.0, 0.4, 8.0), // 7
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // west flat
                PolyInput::new(vec![3, 2, 4, 5]), // elbow ramp
                PolyInput::new(vec![2, 6, 7, 4]), // north ramp
            ],
        )
        .unwrap();
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(7.2, 0.2, 0.8),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        )];
        let from = Vec3::new(1.0, 0.0, 3.6);
        let to = Vec3::new(4.4, mesh.poly_surface_y(2, 4.4, 7.2), 7.2);
        let path = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(path.status, PathStatus::Complete);
        let dist = polyline_len(&path.waypoints);
        // Tight inner-corner wrap around (4, 0, 4): ~3.03 + ~3.23 ≈ 6.26 m (midpoint detour would be > 7.6 m).
        assert!(
            dist < 6.45,
            "L-corridor should wrap tightly around inner corner (4, 0, 4), got dist={dist:.4} wps={:?}",
            path.waypoints
        );
        assert_segments_clear(&path.waypoints, &obs, 0.2, "l_corridor");
    }

    // 4. Partially obstructed 3-quad slope (Pass 1 global XZ funnel blocked -> Pass 2 bisection
    // backoff): pillar on quad 1 sits just south of z=2.5 blocking the straight line, so Pass 2
    // slides portal crossings north/clear around the pillar instead of falling back to z=0.
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-6.0, 0.0, -4.0),
                Vec3::new(-6.0, 0.0, 4.0),
                Vec3::new(-2.0, 0.0, 4.0),
                Vec3::new(-2.0, 0.0, -4.0),
                Vec3::new(2.0, 0.15, 4.0),
                Vec3::new(2.0, 0.15, -4.0),
                Vec3::new(6.0, 0.15, 4.0),
                Vec3::new(6.0, 0.15, -4.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
                PolyInput::new(vec![5, 4, 6, 7]),
            ],
        )
        .unwrap();
        // Pillar centered at (0, 0.075, 2.2) with radius 0.4 + agent 0.3 = 0.7 -> blocks z in [1.5, 2.9] at x=0,
        // while z in [3.0, 4.0] and z in [-4.0, 1.4] remain clear.
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.1, 2.2),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.4, 1.0, 0.4),
            true,
        )];
        let from = Vec3::new(-5.0, 0.0, 2.5);
        let to = Vec3::new(5.0, 0.15, 2.5);
        let path = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.3,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(path.status, PathStatus::Complete);
        assert_segments_clear(&path.waypoints, &obs, 0.3, "partial_obs_backoff");
        let dist = polyline_len(&path.waypoints);
        // Unrefined midpoint detour via (-2, 0, 0) -> (2, 0.15, 0) is ~11.8 m; refined path is < 10.7 m.
        assert!(
            dist < 10.7,
            "partially obstructed slope should beat midpoint detour cleanly, got dist={dist:.4} wps={:?}",
            path.waypoints
        );
    }

    // 5. Heterogeneous `cost_mul` sloped boundary (grass 1.0 -> sloped mud 10.0):
    // Pass 2 must minimize weighted traversal cost (Snell refraction) rather than taking the
    // unweighted XZ straight line (`z = 1.25`) or portal midpoint (`z = 0.0`).
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(0.0, 0.0, 4.0),
                Vec3::new(0.0, 0.0, -4.0),
                Vec3::new(4.0, 0.2, 4.0),
                Vec3::new(4.0, 0.2, -4.0),
            ],
            &[
                PolyInput {
                    cost_mul: 1.0,
                    ..PolyInput::new(vec![0, 1, 2, 3])
                },
                PolyInput {
                    cost_mul: 10.0,
                    ..PolyInput::new(vec![3, 2, 4, 5])
                },
            ],
        )
        .unwrap();
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(3.0, 0.15, -3.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        )];
        let from = Vec3::new(-1.0, 0.0, 0.0);
        let to = Vec3::new(1.0, 0.05, 2.5);
        let path = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(path.status, PathStatus::Complete);
        let portal_wp = path
            .waypoints
            .iter()
            .copied()
            .find(|w| w.x.abs() <= 1e-4)
            .expect("expected portal crossing waypoint at x=0");
        // Straight XZ crossing would be at z=1.25 (weighted cost ~17.6); Snell optimum bends to z > 2.1 (weighted cost ~12.6).
        let straight_pt = Vec3::new(0.0, 0.0, 1.25);
        let straight_cost = (straight_pt - from).length() + 10.0 * (to - straight_pt).length();
        let actual_cost = (portal_wp - from).length() + 10.0 * (to - portal_wp).length();
        assert!(
            portal_wp.z > 2.0 && actual_cost + 2.0 < straight_cost,
            "Snell mud refraction expected z > 2.0 and cost << {straight_cost:.3}, got wp={portal_wp:?} cost={actual_cost:.3}"
        );
        assert_segments_clear(&path.waypoints, &obs, 0.2, "snell_mud");
    }

    // 6. Stepped upper deck portal: (a) clear riser refines cleanly to z=2.2,
    // (b) obstacle hanging on the vertical riser at z=2.2 is strictly rejected!
    {
        let mut builder = NavMeshBuilder::new(NavBuildConfig {
            cell_size: 0.5,
            cell_height: 0.1,
            agent_radius: 0.25,
            agent_height: 1.8,
            max_climb: 0.5,
            max_slope_deg: 45.0,
            max_cells: 16_384,
        });
        builder
            .add_ground_plane(-4.0, 4.0, -3.5, 3.5, 0.0)
            .expect("lower deck");
        builder
            .add_box(
                Vec3::new(2.0, 0.2, 0.0),
                Vec3::new(2.0, 0.2, 3.5),
                Quat::IDENTITY,
            )
            .expect("upper deck");
        let mesh = builder.build().expect("build stepped deck");
        let off_route = [ObstacleFootprint::from_pose(
            Vec3::new(2.5, 0.4, -2.2),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 0.8, 0.25),
            true,
        )];
        let from = Vec3::new(-1.5, 0.0, 2.2);
        let to = Vec3::new(1.5, 0.4, 2.2);
        let p_clear = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.25,
                obstacles: &off_route,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_clear.status, PathStatus::Complete);
        let dist_clear = polyline_len(&p_clear.waypoints);
        // Straight across at z=2.2: 3.0 m horizontal + 0.4 m vertical riser ≈ 3.4 m (midpoint hairpin would be > 5.2 m).
        assert!(
            dist_clear < 3.55,
            "clear stepped riser should refine cleanly to z=2.2 (len~3.4), got {dist_clear:.5} wps={:?}",
            p_clear.waypoints
        );
        assert!(max_xz_turn_deg(&p_clear.waypoints) < 2.0);
        assert_segments_clear(&p_clear.waypoints, &off_route, 0.25, "stepped_clear");

        // Now hang a blocker strictly on the vertical riser at (0, 0.2, 2.2) and verify it
        // genuinely intersects `p_clear` before testing the detour.
        let riser_blocker = [
            off_route[0],
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, 0.2, 2.2),
                Quat::IDENTITY,
                ObstacleShape::Box,
                Vec3::new(0.35, 0.1, 0.4),
                true,
            ),
        ];
        assert!(
            p_clear.waypoints.windows(2).any(|ab| {
                riser_blocker[1]
                    .blocked_interval_on_segment(ab[0], ab[1], 0.25)
                    .is_some()
            }),
            "test setup: riser_blocker must intersect the clear stepped path {:?}",
            p_clear.waypoints
        );
        let p_riser = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.25,
                obstacles: &riser_blocker,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_riser.status, PathStatus::Complete);
        assert_segments_clear(
            &p_riser.waypoints,
            &riser_blocker,
            0.25,
            "stepped_riser_blocked",
        );
        for ab in p_riser.waypoints.windows(2) {
            for s in 0..=16 {
                let t = (s as f32) / 16.0;
                let pt = ab[0] + (ab[1] - ab[0]) * t;
                for (oi, o) in riser_blocker.iter().enumerate() {
                    assert!(
                        o.blocked_interval_on_segment(pt, pt, 0.25).is_none(),
                        "stepped_riser_blocked sample {s} hit obstacle {oi} at {pt:?}"
                    );
                }
            }
        }
    }

    // 7. Non-planar twisted saddle quad stitched to a flat quad:
    // (a) off-route obstacle -> refines cleanly to (0, 0, 2.5);
    // (b) obstacle sitting on the bent internal diagonal along z=2.5 -> rejected cleanly!
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-4.0, 0.0, -3.5),
                Vec3::new(-4.0, 0.0, 3.5),
                Vec3::new(0.0, 0.0, 3.5),
                Vec3::new(0.0, 0.0, -3.5),
                Vec3::new(4.0, 0.8, 3.5),
                Vec3::new(4.0, -0.8, -3.5),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let off_route = [ObstacleFootprint::from_pose(
            Vec3::new(3.0, -0.5, -2.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 0.5, 0.25),
            true,
        )];
        let from = Vec3::new(-0.8, 0.0, 2.5);
        let to = Vec3::new(2.0, mesh.poly_surface_y(1, 2.0, 2.5), 2.5);
        let p_saddle = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &off_route,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_saddle.status, PathStatus::Complete);
        assert_segments_clear(&p_saddle.waypoints, &off_route, 0.2, "twisted_saddle_clear");
        let portal_wp = p_saddle
            .waypoints
            .iter()
            .copied()
            .find(|w| w.x.abs() <= 1e-4)
            .expect("expected saddle portal crossing");
        assert!(
            (portal_wp.z - 2.5).abs() < 0.05,
            "twisted saddle clear crossing should refine near z=2.5, got {portal_wp:?} wps={:?}",
            p_saddle.waypoints
        );

        // Place an obstacle right on the bent saddle surface at (1.0, y_surf, 2.5).
        let y_mid = mesh.poly_surface_y(1, 1.0, 2.5);
        let saddle_blocker = [ObstacleFootprint::from_pose(
            Vec3::new(1.0, y_mid, 2.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.35, 0.15, 0.35),
            true,
        )];
        let p_saddle_blk = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &saddle_blocker,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_saddle_blk.status, PathStatus::Complete);
        assert_segments_clear(
            &p_saddle_blk.waypoints,
            &saddle_blocker,
            0.2,
            "twisted_saddle_blocked_3d",
        );
        // Sample consecutive bent surface segments along the twisted quad to confirm zero penetration.
        for ab in p_saddle_blk.waypoints.windows(2) {
            let mut prev_pt: Option<Vec3> = None;
            for s in 0..=32 {
                let t = (s as f32) / 32.0;
                let x = ab[0].x + (ab[1].x - ab[0].x) * t;
                let z = ab[0].z + (ab[1].z - ab[0].z) * t;
                let poly_i = if x < 0.0 { 0 } else { 1 };
                let pt = Vec3::new(x, mesh.poly_surface_y(poly_i, x, z), z);
                if let Some(pp) = prev_pt {
                    assert!(
                        saddle_blocker[0]
                            .blocked_interval_on_segment(pp, pt, 0.2)
                            .is_none(),
                        "twisted saddle path penetrated surface obstacle between {pp:?} and {pt:?} (wps={:?})",
                        p_saddle_blk.waypoints
                    );
                }
                prev_pt = Some(pt);
            }
        }
    }

    // 8. Large-coordinate (x0 = 99_990 m) sloped quad + non-dyadic Pass 2 Snell forward/reverse symmetry.
    {
        let x0 = 99_990.0_f32;
        let p =
            |dx: f32, z: f32| Vec3::new(x0 + dx, if dx > 0.0 { dx * 0.01 / 7.0 } else { 0.0 }, z);
        let mesh = NavMesh::from_polys(
            vec![
                p(-7.0, -3.5),
                p(-7.0, 3.5),
                p(0.0, 3.5),
                p(0.0, -3.5),
                p(7.0, 3.5),
                p(7.0, -3.5),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let obs = [ObstacleFootprint::from_pose(
            p(5.0, -2.4),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.26, 1.0, 0.26),
            true,
        )];
        let from = p(-0.6, 2.5);
        let to = p(0.6, 2.5);
        let fwd = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.34,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        let rev = find_path(
            &mesh,
            to,
            from,
            &PathQuery {
                agent_radius: 0.34,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fwd.status, PathStatus::Complete);
        assert_eq!(rev.status, PathStatus::Complete);
        let df = polyline_len(&fwd.waypoints);
        let dr = polyline_len(&rev.waypoints);
        let edge = p(0.0, 2.5);
        let direct = (edge - from).length() + (to - edge).length();
        assert!(
            (df - direct).abs() < 1e-4 && (dr - direct).abs() < 1e-4,
            "large-coord direct length mismatch: direct={direct:.5} df={df:.5} dr={dr:.5} fwd={:?} rev={:?}",
            fwd.waypoints,
            rev.waypoints
        );
        let rev_reversed: Vec<Vec3> = rev.waypoints.iter().copied().rev().collect();
        assert_eq!(
            fwd.waypoints, rev_reversed,
            "large-coord forward and reversed waypoints must match bit-for-bit"
        );

        // Non-dyadic Pass 2 Snell refraction forward/reverse symmetry on heterogeneous costs (1.0 vs 3.0).
        let cost_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(0.0, 0.0, 4.0),
                Vec3::new(0.0, 0.0, -4.0),
                Vec3::new(4.0, 1.0, 4.0),
                Vec3::new(4.0, 1.0, -4.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput {
                    cost_mul: 3.0,
                    ..PolyInput::new(vec![3, 2, 4, 5])
                },
            ],
        )
        .unwrap();
        let cost_obs = [ObstacleFootprint::from_pose(
            Vec3::new(-3.0, 0.0, -3.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        )];
        let c_from = Vec3::new(-2.0, 0.0, -1.0);
        let c_to = Vec3::new(2.0, 0.5, 3.0);
        let c_fwd = find_path(
            &cost_mesh,
            c_from,
            c_to,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &cost_obs,
                ..Default::default()
            },
        )
        .unwrap();
        let c_rev = find_path(
            &cost_mesh,
            c_to,
            c_from,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &cost_obs,
                ..Default::default()
            },
        )
        .unwrap();
        let c_rev_rev: Vec<Vec3> = c_rev.waypoints.iter().copied().rev().collect();
        assert_eq!(
            c_fwd.waypoints, c_rev_rev,
            "non-dyadic Pass 2 Snell forward/reverse waypoints must match bit-for-bit"
        );
    }

    // 9. `Partial` path on a sloped 5-quad strip (`max_expansions = 4`): refines earlier portals
    // cleanly while staying obstacle-free and terminating on its frontier polygon surface.
    {
        let mut verts = Vec::new();
        let mut polys = Vec::new();
        let ys = [0.0_f32, 0.0, 0.1, 0.25, 0.15, 0.35];
        for (i, &y) in ys.iter().enumerate() {
            let x = (i as f32) * 2.0;
            verts.push(Vec3::new(x, y, -3.5));
            verts.push(Vec3::new(x, y, 3.5));
        }
        for i in 0..5usize {
            let a = (i * 2) as u32;
            polys.push(PolyInput::new(vec![a, a + 1, a + 3, a + 2]));
        }
        let mesh = NavMesh::from_polys(verts, &polys).unwrap();
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(1.0, 0.0, -2.5),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        )];
        let from = Vec3::new(0.5, 0.0, 2.8);
        let to = Vec3::new(9.5, 0.3, 2.8);
        let p_partial = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.25,
                obstacles: &obs,
                max_expansions: 4,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_partial.status, PathStatus::Partial);
        assert!(p_partial.waypoints.len() >= 2);
        assert_segments_clear(&p_partial.waypoints, &obs, 0.25, "partial_sloped");
        let first_portal = p_partial
            .waypoints
            .iter()
            .find(|w| (w.x - 2.0).abs() <= 1e-4)
            .unwrap_or_else(|| {
                panic!(
                    "partial sloped path should include first portal crossing at x=2, got {:?}",
                    p_partial.waypoints
                )
            });
        assert!(
            first_portal.z > 1.8,
            "partial sloped path should refine intermediate portal above z=1.8, got {first_portal:?} wps={:?}",
            p_partial.waypoints
        );
        let last_wp = *p_partial.waypoints.last().unwrap();
        let last_poly = *p_partial.poly_corridor.last().unwrap();
        let expected_y = mesh.poly_surface_y(last_poly, last_wp.x, last_wp.z);
        assert!(
            (last_wp.y - expected_y).abs() <= 1e-4,
            "partial frontier waypoint {last_wp:?} must lie on frontier polygon {last_poly} surface y={expected_y}"
        );
    }

    // 10. Pass 1 P1 #1 regression: 3-quad strip with a steep non-planar saddle (`poly 2`, diagonal
    //     trough `x = z` at `y = 0`) and a Pass-1 blocker strictly inside `poly 0`. Pass 2 must
    //     minimize exact walkable-surface length (`poly_surface_segment_len_f64`), landing near
    //     `z ~ 2.0` instead of the 3D-chord decoy `z ~ 3.88`.
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, 0.0),   // 0
                Vec3::new(-10.0, 10.0, 10.0), // 1
                Vec3::new(-5.0, 10.0, 10.0),  // 2
                Vec3::new(-5.0, 0.0, 0.0),    // 3
                Vec3::new(0.0, 10.0, 10.0),   // 4
                Vec3::new(0.0, 0.0, 0.0),     // 5
                Vec3::new(10.0, 0.0, 10.0),   // 6
                Vec3::new(10.0, 10.0, 0.0),   // 7
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // poly 0: [-10, -5], planar y = z
                PolyInput::new(vec![3, 2, 4, 5]), // poly 1: [-5, 0], planar y = z
                PolyInput::new(vec![5, 4, 6, 7]), // poly 2: [0, 10], saddle trough x = z at y = 0
            ],
        )
        .unwrap();
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(-6.5, 4.2, 4.2),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.2, 2.0, 0.2),
            true,
        )];
        let from = Vec3::new(-9.0, 5.0, 5.0);
        let to = Vec3::new(5.0, 5.0, 0.0);
        let p = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.0,
                obstacles: &obs,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.status, PathStatus::Complete);
        assert_segments_clear(&p.waypoints, &obs, 0.0, "saddle_trough_pass2");

        // Compute exact walkable-surface length along the returned waypoints (splitting poly 2 on x = z).
        let mut surface_len = 0.0_f64;
        for ab in p.waypoints.windows(2) {
            let a = ab[0];
            let b = ab[1];
            if a.x >= -1e-4 && b.x >= -1e-4 {
                let da = f64::from(a.x) - f64::from(a.z);
                let db = f64::from(b.x) - f64::from(b.z);
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = (-da) / (db - da);
                    let mx = f64::from(a.x) + (f64::from(b.x) - f64::from(a.x)) * t;
                    let mz = f64::from(a.z) + (f64::from(b.z) - f64::from(a.z)) * t;
                    let mid = Vec3::new(
                        mx as f32,
                        mesh.poly_surface_y(2, mx as f32, mz as f32),
                        mz as f32,
                    );
                    surface_len += f64::from((mid - a).length()) + f64::from((b - mid).length());
                } else {
                    surface_len += f64::from((b - a).length());
                }
            } else {
                surface_len += f64::from((b - a).length());
            }
        }
        let saddle_portal = p
            .waypoints
            .iter()
            .copied()
            .find(|w| w.x.abs() <= 1e-4)
            .expect("expected portal crossing at x=0 into saddle poly 2");
        assert!(
            saddle_portal.z < 2.8,
            "Pass 2 exact surface objective should pull saddle crossing near z~2.0 (not 3D chord decoy 3.88), got {saddle_portal:?} surface_len={surface_len:.4} wps={:?}",
            p.waypoints
        );
        assert!(
            surface_len < 19.7,
            "expected saddle surface length < 19.7 m (exact optimum ~19.4 m vs decoy ~20.15 m), got {surface_len:.4} wps={:?}",
            p.waypoints
        );
    }

    // 11. `has_revisited_poly == true` (split polygon forcing exit into sloped poly 1 and re-entry
    //     into poly 0): Pass 1 is skipped cleanly while Pass 2 refines BOTH crossings tightly toward
    //     the wall gap instead of hairpinning through the distant sub-portal midpoints.
    {
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(0.0, 0.0, -5.0),   // 0
                Vec3::new(0.0, 0.0, 5.0),    // 1
                Vec3::new(10.0, 0.0, 5.0),   // 2
                Vec3::new(10.0, 0.0, -5.0),  // 3
                Vec3::new(10.0, 0.5, -10.0), // 4
                Vec3::new(0.0, 0.5, -10.0),  // 5
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // poly 0: flat z in [-5, 5]
                PolyInput::new(vec![0, 3, 4, 5]), // poly 1: sloped z in [-10, -5]
            ],
        )
        .unwrap();
        let wall = [ObstacleFootprint::from_pose(
            Vec3::new(5.0, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 1.5, 5.2),
            true,
        )];
        let from = Vec3::new(3.8, 0.0, 1.0);
        let to = Vec3::new(6.2, 0.0, 1.0);
        let p = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.2,
                obstacles: &wall,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.status, PathStatus::Complete);
        assert_eq!(
            p.poly_corridor,
            vec![0, 1, 0],
            "wall must force revisited-polygon corridor [0, 1, 0]"
        );
        assert_segments_clear(&p.waypoints, &wall, 0.2, "revisited_split_poly");
        let len = polyline_len(&p.waypoints);
        assert!(
            len < 15.8,
            "Pass 2 on revisited-poly corridor should trim midpoint hairpin (len < 15.8 m), got {len:.4} wps={:?}",
            p.waypoints
        );
    }

    // 12. Stepped portal across heterogeneous `cost_mul` (1.0 low deck -> 10.0 upper deck):
    //     Pass 2 refracts the stepped crossing strongly toward the target's Z (Snell's law)
    //     while preserving riser weighting (`riser * cost_a`) and obstacle clearance.
    {
        let mut builder = NavMeshBuilder::new(NavBuildConfig {
            cell_size: 0.5,
            cell_height: 0.1,
            agent_radius: 0.25,
            agent_height: 1.8,
            max_climb: 0.5,
            max_slope_deg: 45.0,
            max_cells: 16_384,
        });
        builder.add_ground_plane(0.0, 4.0, 0.0, 8.0, 0.0).unwrap();
        builder
            .add_box(
                Vec3::new(6.0, 0.2, 4.0),
                Vec3::new(2.0, 0.2, 4.0),
                Quat::IDENTITY,
            )
            .unwrap();
        builder
            .add_area_volume(Vec3::new(4.0, 0.1, 0.0), Vec3::new(8.0, 1.0, 8.0), 2, 10.0)
            .unwrap();
        let mesh = builder.build().unwrap();
        let off_route = [ObstacleFootprint::from_pose(
            Vec3::new(1.0, 0.0, 7.2),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.25, 1.0, 0.25),
            true,
        )];
        let from = Vec3::new(1.0, 0.0, 1.0);
        let to = Vec3::new(7.0, 0.4, 7.0);
        let p = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.25,
                obstacles: &off_route,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.status, PathStatus::Complete);
        assert_segments_clear(&p.waypoints, &off_route, 0.25, "stepped_snell");
        let step_wp = p
            .waypoints
            .iter()
            .copied()
            .find(|w| (w.x - 4.0).abs() <= 0.6 && w.y >= 0.3)
            .unwrap_or_else(|| {
                panic!(
                    "expected stepped upper-deck entry near x=4.0, got {:?}",
                    p.waypoints
                )
            });
        assert!(
            step_wp.z > 5.8,
            "stepped 1x->10x boundary must refract strongly toward z=7.0 (z > 5.8), got {step_wp:?} wps={:?}",
            p.waypoints
        );
    }
}

#[test]
fn issue_286_graceful_mid_route_stop_and_safety_regressions() {
    let assert_nav_pass = |app: &App, name: &str, sim: &Sim, params: serde_json::Value| {
        let res = run_assertion(app, name, sim, params).unwrap();
        assert_eq!(
            res["pass"].as_bool(),
            Some(true),
            "assertion `{name}` failed: {res}"
        );
    };
    let flat_10x10 = || {
        NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, 0.0, -5.0),
                Vec3::new(-5.0, 0.0, 5.0),
                Vec3::new(5.0, 0.0, 5.0),
                Vec3::new(5.0, 0.0, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap()
    };

    let make_repro_sim = || {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
        let mut ag = NavAgent::new(0.34, 1.2).with_target(Vec3::new(4.0, 0.0, 0.0));
        ag.max_accel = 2.4;
        sim.world.insert(e, ag);
        sim.steps(30).unwrap();
        let v = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity;
        assert!(
            (v.x - 1.2).abs() < 1e-5 && v.z == 0.0,
            "expected cruising velocity (1.2, 0, 0) after 30 ticks, got {v:?}"
        );
        (app, sim, e)
    };

    // 1. Exact #286 30 Hz repro comparing clear_target(), max_speed = 0.0, and request_stop().
    {
        // 1a. Hard cancel via clear_target(): 36.0 m/s^2 single-tick drop, 0 m braking travel.
        let (_app, mut sim, e) = make_repro_sim();
        let x0 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        let v_before_clear = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity;
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .clear_target();
        let ag_after_clear = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(ag_after_clear.status, NavAgentStatus::Idle);
        assert_eq!(ag_after_clear.velocity, Vec3::ZERO);
        let peak_clear_accel = (ag_after_clear.velocity - v_before_clear).length() * 30.0;
        assert!(
            (peak_clear_accel - 36.0).abs() < 1e-4,
            "clear_target hard-stop accel expected 36.0 m/s^2, got {peak_clear_accel}"
        );
        for _ in 0..24 {
            sim.step().unwrap();
            let v = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .velocity;
            assert_eq!(v, Vec3::ZERO);
        }
        let x1 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        assert_eq!(
            x1, x0,
            "clear_target must produce zero braking travel (x0={x0}, x1={x1})"
        );

        // 1b. Hard speed cap via max_speed = 0.0: 36.0 m/s^2 drop on next tick, 0 m travel.
        let (_app, mut sim, e) = make_repro_sim();
        let x0 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        let prev_v = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity;
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .max_speed = 0.0;
        sim.step().unwrap();
        let v1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity;
        assert_eq!(v1, Vec3::ZERO);
        assert!(
            ((v1 - prev_v).length() * 30.0 - 36.0).abs() < 1e-4,
            "max_speed=0 hard-cap expected 36.0 m/s^2 single-tick drop"
        );
        sim.steps(23).unwrap();
        let x1 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        assert_eq!(x1, x0, "max_speed=0 hard-cap must produce 0 m travel");

        // 1c. Controlled braking via request_stop(): exact 2.4 m/s^2 peak, 0.28 m travel,
        //     settles to Idle on tick 15, preserves max_speed = 1.2, emits zero spurious events.
        let (app, mut sim, e) = make_repro_sim();
        let x0 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        let mut prev_v = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity;
        {
            let mut col = sim.world.try_column_mut::<NavAgent>().unwrap();
            let mut ag = col.get_mut(e).unwrap();
            ag.request_stop();
            assert_eq!(ag.status, NavAgentStatus::Stopping);
            assert!(ag.target.is_none());
            assert!(ag.cached_target.is_none());
            assert!(ag.path.is_empty());
            assert_eq!(ag.waypoint_index, 0);
            assert_eq!(ag.repath_timer, 0.0);
            assert_eq!(ag.max_speed, 1.2);
            assert_eq!(ag.velocity, prev_v);
        }

        let mut ev_cursor = 0u64;
        let _ = sim
            .world
            .try_events::<NavEvent>()
            .unwrap()
            .read_from(&mut ev_cursor);
        let mut peak_accel = 0.0_f32;
        let mut settled_tick: Option<usize> = None;
        for tick in 1..=24 {
            sim.step().unwrap();
            let ag = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let tel = sim.world.try_resource::<NavTelemetry>().unwrap().clone();
            assert_eq!(
                tel.moving_agents, 0,
                "Stopping/Idle agent must not count as Moving on tick {tick}"
            );
            let evs = sim
                .world
                .try_events::<NavEvent>()
                .unwrap()
                .read_from(&mut ev_cursor);
            assert!(
                evs.is_empty(),
                "request_stop braking must not emit spurious NavEvents, got {evs:?}"
            );
            let accel = (ag.velocity - prev_v).length() * 30.0;
            if accel > peak_accel {
                peak_accel = accel;
            }
            assert!(
                accel <= 2.4 + 1e-4,
                "tick {tick}: accel {accel} exceeded max_accel=2.4"
            );
            assert_eq!(ag.velocity.z, 0.0);
            assert_eq!(ag.velocity.y, 0.0);
            assert_eq!(ag.max_speed, 1.2);
            if tick < 15 {
                assert_eq!(
                    ag.status,
                    NavAgentStatus::Stopping,
                    "tick {tick}: expected Stopping while decelerating (vel={:?})",
                    ag.velocity
                );
                assert!(
                    ag.velocity.x > 0.0 && ag.velocity.x < prev_v.x,
                    "tick {tick}: expected strict positive deceleration, prev={prev_v:?} cur={:?}",
                    ag.velocity
                );
            } else {
                if settled_tick.is_none() {
                    settled_tick = Some(tick);
                }
                assert_eq!(
                    ag.status,
                    NavAgentStatus::Idle,
                    "tick {tick}: expected Idle once settled"
                );
                assert_eq!(ag.velocity, Vec3::ZERO);
                assert_eq!(ag.velocity.x.to_bits(), 0);
                assert_eq!(ag.velocity.y.to_bits(), 0);
                assert_eq!(ag.velocity.z.to_bits(), 0);
            }
            prev_v = ag.velocity;
        }
        assert_eq!(settled_tick, Some(15));
        assert!(
            (peak_accel - 2.4).abs() < 1e-3,
            "expected peak decel ~2.4 m/s^2, got {peak_accel}"
        );
        let pos_end = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        let travel = pos_end.x - x0;
        assert!(
            (travel - 0.28).abs() < 1e-4 && pos_end.z == 0.0,
            "expected exact discrete braking travel 0.28 m along +X, got travel={travel:.6}, pos={pos_end:?}"
        );
        assert_nav_pass(&app, "nav::on_navmesh", &sim, json!({ "max_dist": 0.05 }));
    }

    // 2. Mid-brake set_target() resume (normal, repath-starved, and already-in-tolerance).
    {
        // 2a. Normal mid-brake resume preserves max_speed and accelerates smoothly from braking velocity.
        let (_app, mut sim, e) = make_repro_sim();
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim.steps(6).unwrap();
        let v_before = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .velocity;
        assert!(
            (v_before.x - 0.72).abs() < 1e-3,
            "expected ~0.72 m/s after 6 braking ticks, got {v_before:?}"
        );
        let mut ev_cursor = 0u64;
        let _ = sim
            .world
            .try_events::<NavEvent>()
            .unwrap()
            .read_from(&mut ev_cursor);
        let new_goal = Vec3::new(4.0, 0.0, 2.0);
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .set_target(new_goal);
        sim.step().unwrap();
        let ag1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(ag1.status, NavAgentStatus::Moving);
        assert_eq!(ag1.max_speed, 1.2);
        let dv1 = (ag1.velocity - v_before).length() * 30.0;
        assert!(
            dv1 <= 2.4 + 1e-4,
            "mid-brake resume must respect max_accel=2.4 without velocity snap, got dv1={dv1}"
        );
        assert!(
            sim.world
                .try_events::<NavEvent>()
                .unwrap()
                .read_from(&mut ev_cursor)
                .iter()
                .any(|ev| ev.agent == e && ev.kind == NavEventKind::PathComputed),
            "mid-brake resume must emit PathComputed"
        );
        let mut prev_v = ag1.velocity;
        for _ in 0..240 {
            sim.step().unwrap();
            let ag = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            if ag.status == NavAgentStatus::Arrived {
                break;
            }
            let dv = (ag.velocity - prev_v).length() * 30.0;
            assert!(
                dv <= 2.4 + 1e-3,
                "post-resume steering exceeded max_accel=2.4: dv={dv}"
            );
            prev_v = ag.velocity;
        }
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );

        // 2b. Repath-starved mid-brake resume (`max_repaths_per_tick = 1`): starved agent keeps
        //     braking smoothly until its repath slot opens on the next tick, then reaches goal.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_repaths_per_tick = 1;
        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(-3.0, 0.0, -3.0)));
        sim.world.insert(a, NavAgent::new(0.34, 1.2));
        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(-2.0, 0.0, 3.0)));
        let mut ag_b = NavAgent::new(0.34, 1.2).with_target(Vec3::new(4.0, 0.0, 3.0));
        ag_b.max_accel = 2.4;
        sim.world.insert(b, ag_b);
        sim.steps(20).unwrap();
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(b)
            .unwrap()
            .request_stop();
        sim.steps(2).unwrap();
        // Reset round-robin cursor to 0 so `a` takes the 1 repath slot on the next tick, starving `b`.
        sim.world
            .try_resource_mut::<NavTelemetry>()
            .unwrap()
            .repath_cursor = 0;
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(a)
            .unwrap()
            .set_target(Vec3::new(3.0, 0.0, -3.0));
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(b)
            .unwrap()
            .set_target(Vec3::new(3.0, 0.0, 1.0));
        let vb_pre = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(b)
            .unwrap()
            .velocity;
        sim.step().unwrap();
        let ag_b1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(b)
            .unwrap()
            .clone();
        assert_eq!(
            ag_b1.status,
            NavAgentStatus::Stopping,
            "repath-starved agent must keep Stopping while awaiting repath budget"
        );
        assert!(
            ag_b1.velocity.x < vb_pre.x
                && ((ag_b1.velocity - vb_pre).length() * 30.0) <= 2.4 + 1e-4,
            "repath-starved agent must keep braking smoothly under max_accel"
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .status,
            NavAgentStatus::Moving,
            "starved agent must resume Moving on the next tick once budget frees up"
        );
        sim.steps(240).unwrap();
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(a)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
        assert_nav_pass(&app, "nav::all_arrived", &sim, json!({}));

        // 2c. Calling set_target() with an already-in-tolerance goal during Stopping arrives immediately.
        let (_app, mut sim, e) = make_repro_sim();
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim.steps(3).unwrap();
        let mut ev_cursor = 0u64;
        let _ = sim
            .world
            .try_events::<NavEvent>()
            .unwrap()
            .read_from(&mut ev_cursor);
        let cur_p = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .set_target(cur_p);
        sim.step().unwrap();
        let ag = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(ag.status, NavAgentStatus::Arrived);
        assert_eq!(ag.velocity, Vec3::ZERO);
        assert!(
            sim.world
                .try_events::<NavEvent>()
                .unwrap()
                .read_from(&mut ev_cursor)
                .iter()
                .any(|ev| ev.agent == e && ev.kind == NavEventKind::Arrived)
        );

        // 2d. Repath-starved set_target() on the final braking tick: settles to Idle while
        //     starved, retains target, and resumes Moving -> Arrived once budget opens.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_repaths_per_tick = 1;
        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(-3.0, 0.0, -3.0)));
        sim.world.insert(a, NavAgent::new(0.34, 1.2));
        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(-2.0, 0.0, 3.0)));
        let mut ag_b = NavAgent::new(0.34, 1.2);
        ag_b.max_accel = 2.4;
        ag_b.velocity = Vec3::new(0.05, 0.0, 0.0); // stops in 1 tick (`0.05 <= 2.4 / 30 = 0.08`)
        ag_b.request_stop();
        sim.world.insert(b, ag_b);
        sim.world
            .try_resource_mut::<NavTelemetry>()
            .unwrap()
            .repath_cursor = 0;
        let b_goal = Vec3::new(3.0, 0.0, 2.0);
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(a)
            .unwrap()
            .set_target(Vec3::new(3.0, 0.0, -3.0));
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(b)
            .unwrap()
            .set_target(b_goal);
        sim.step().unwrap();
        let ag_b1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(b)
            .unwrap()
            .clone();
        assert_eq!(ag_b1.status, NavAgentStatus::Idle);
        assert_eq!(ag_b1.velocity, Vec3::ZERO);
        assert_eq!(ag_b1.target, Some(b_goal));
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .status,
            NavAgentStatus::Moving
        );
        sim.steps(240).unwrap();
        assert_nav_pass(&app, "nav::all_arrived", &sim, json!({}));
    }

    // 3. Obstacle safety during Stopping: active deflection inside stopping distance, zero swerve
    //    past stopping distance, guaranteed finite monotonic settling when wall-pinned, and f64
    //    rear-half-disk projection immunity under huge behind-agent obstacle push-out vectors.
    {
        // 3a. Obstacle dead ahead inside stopping distance (`v0 = 2.0`, `max_accel = 0.5` -> 4 m stop).
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(Vec3::new(-3.0, 0.0, 0.0)));
        let mut ag = NavAgent::new(0.4, 2.0);
        ag.max_accel = 0.5;
        ag.velocity = Vec3::new(2.0, 0.0, 0.0);
        ag.request_stop();
        sim.world.insert(e, ag);
        let obs = sim.world.spawn();
        sim.world
            .insert(obs, Transform::from_translation(Vec3::new(-1.4, 0.5, 0.0)));
        sim.world.insert(obs, NavObstacle::cylinder(0.45, 1.0));

        let mut prev_v = Vec3::new(2.0, 0.0, 0.0);
        let mut max_abs_z = 0.0_f32;
        let mut settled = false;
        for tick in 1..=200 {
            sim.step().unwrap();
            let pos = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation;
            let cur = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let dv_rate = (cur.velocity - prev_v).length() * 30.0;
            assert!(
                dv_rate <= 0.5 + 1e-3,
                "tick {tick}: obstacle braking exceeded max_accel=0.5 (dv_rate={dv_rate})"
            );
            assert!(
                cur.velocity.length() <= prev_v.length() + 1e-6,
                "tick {tick}: speed must decrease monotonically while Stopping"
            );
            max_abs_z = scrim_math::dmath::max(max_abs_z, pos.z.abs());
            prev_v = cur.velocity;
            if cur.status == NavAgentStatus::Idle {
                assert_eq!(cur.velocity, Vec3::ZERO);
                settled = true;
                break;
            }
        }
        assert!(
            settled,
            "obstacle-deflecting Stopping agent must settle to Idle"
        );
        assert!(
            max_abs_z > 0.05,
            "Stopping agent heading straight into obstacle inside stopping distance must deflect laterally, got max_abs_z={max_abs_z}"
        );
        let tel = sim.world.try_resource::<NavTelemetry>().unwrap().clone();
        assert!(
            tel.peak_agent_overlap <= 1e-5,
            "Stopping agent must not overlap obstacle beyond 1-ULP rim rounding, got {}",
            tel.peak_agent_overlap
        );
        assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
        assert_nav_pass(&app, "nav::on_navmesh", &sim, json!({ "max_dist": 0.05 }));

        // 3b. Distant obstacle past stopping distance: zero spurious sideways swerve.
        let (_app, mut sim, e) = make_repro_sim();
        let x0 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        let obs = sim.world.spawn();
        // Stopping distance is 0.28 m; obstacle edge is at x0 + 0.90 m (well beyond 0.28 + 0.34 + 0.12).
        sim.world.insert(
            obs,
            Transform::from_translation(Vec3::new(x0 + 1.40, 0.5, 0.0)),
        );
        sim.world.insert(obs, NavObstacle::cylinder(0.5, 1.0));
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim.steps(20).unwrap();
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
        assert_eq!(ag.status, NavAgentStatus::Idle);
        assert_eq!(
            pos.z, 0.0,
            "distant obstacle beyond stopping distance must not cause sideways swerve"
        );
        assert!(
            ((pos.x - x0) - 0.28).abs() < 1e-4,
            "expected exact 0.28 m unobstructed stop with distant obstacle"
        );

        // 3c. Wall-pinned agent with behind-shoulder obstacle inside `radius + 0.08` cushion:
        //     must strictly decrease speed every tick and terminate cleanly in Idle (never loop).
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(Vec3::new(4.85, 0.0, 0.0)));
        let mut ag = NavAgent::new(0.4, 2.0);
        ag.max_accel = 2.4;
        ag.velocity = Vec3::new(1.2, 0.0, 0.0);
        ag.request_stop();
        sim.world.insert(e, ag);
        // Obstacle sits directly behind and slightly offset (`dist = 0.84 < 0.4 + 0.4 + 0.08`),
        // generating a strong forward+sideways push toward the +X navmesh boundary wall.
        let obs = sim.world.spawn();
        sim.world.insert(
            obs,
            Transform::from_translation(Vec3::new(4.02, 0.5, -0.10)),
        );
        sim.world.insert(obs, NavObstacle::cylinder(0.4, 1.0));

        let mut prev_v = Vec3::new(1.2, 0.0, 0.0);
        let mut settled_at: Option<usize> = None;
        for tick in 1..=30 {
            sim.step().unwrap();
            let cur = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let dv_rate = (cur.velocity - prev_v).length() * 30.0;
            assert!(
                dv_rate <= 2.4 + 1e-3,
                "tick {tick}: wall-pinned Stopping exceeded max_accel=2.4 (dv_rate={dv_rate})"
            );
            if prev_v != Vec3::ZERO {
                assert!(
                    cur.velocity.length() < prev_v.length(),
                    "tick {tick}: speed must strictly decrease even when wall-pinned near obstacle, prev={prev_v:?} cur={:?}",
                    cur.velocity
                );
            }
            prev_v = cur.velocity;
            if cur.status == NavAgentStatus::Idle {
                assert_eq!(cur.velocity, Vec3::ZERO);
                settled_at = Some(tick);
                break;
            }
        }
        assert!(
            settled_at.is_some_and(|t| t <= 23),
            "wall-pinned Stopping agent must settle within <= 23 ticks (got {settled_at:?})"
        );
        assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
        assert_nav_pass(&app, "nav::on_navmesh", &sim, json!({ "max_dist": 0.05 }));

        // 3d. Exact Pass 1 P1 #2 counterexample: 45-degree Stopping agent with giant `r = 1000`
        //     behind-agent obstacle + small lateral obstacle must NOT leak forward velocity from
        //     f32 Gram-Schmidt cancellation; speed must drop by >= (sqrt(2)/2) * max_accel * dt
        //     on every non-terminal tick and settle strictly to Idle.
        let app = nav_app(100);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        // Keep agent inside the giant obstacle every tick so Step 4 sees `~197_268 * vel_dir`
        // plus lateral deflection on every single braking tick.
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .integrate_transforms = false;
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
        let mut ag = NavAgent::new(0.4, 0.06);
        ag.max_accel = 0.1;
        ag.avoidance_weight = 5.0;
        ag.velocity = Vec3::new(0.022, 0.0, 0.022);
        ag.request_stop();
        sim.world.insert(e, ag);
        let obs_behind = sim.world.spawn();
        sim.world.insert(
            obs_behind,
            Transform::from_translation(Vec3::new(-10.0, 0.0, -10.0)),
        );
        sim.world
            .insert(obs_behind, NavObstacle::cylinder(1000.0, 10.0));
        let obs_side = sim.world.spawn();
        sim.world.insert(
            obs_side,
            Transform::from_translation(Vec3::new(-0.4, 0.0, 0.4)),
        );
        sim.world.insert(obs_side, NavObstacle::cylinder(0.5, 1.0));

        let min_drop = std::f32::consts::FRAC_1_SQRT_2 * (0.1 * 0.01) - 1e-6;
        let mut prev_v = Vec3::new(0.022, 0.0, 0.022);
        let mut settled_at: Option<usize> = None;
        for tick in 1..=50 {
            sim.step().unwrap();
            let cur = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let dv_rate = (cur.velocity - prev_v).length() * 100.0;
            assert!(
                dv_rate <= 0.1 + 1e-4,
                "tick {tick}: giant-obstacle Stopping exceeded max_accel=0.1 (dv_rate={dv_rate})"
            );
            let prev_speed = prev_v.length();
            let cur_speed = cur.velocity.length();
            if cur_speed > 0.0 {
                let drop = prev_speed - cur_speed;
                assert!(
                    drop >= min_drop,
                    "tick {tick}: speed drop {drop:.7} fell below (sqrt(2)/2)*max_accel*dt ({min_drop:.7}), prev={prev_v:?} cur={:?}",
                    cur.velocity
                );
            }
            prev_v = cur.velocity;
            if cur.status == NavAgentStatus::Idle {
                assert_eq!(cur.velocity, Vec3::ZERO);
                settled_at = Some(tick);
                break;
            }
        }
        assert!(
            settled_at.is_some_and(|t| t <= 45),
            "giant-obstacle Stopping agent must settle within <= 45 ticks (got {settled_at:?})"
        );
    }

    // 4. Peer safety during Stopping: head-on Moving peer, distant Idle peer, Stopping vs Stopping
    //    (colliding & well-separated), and avoidance_weight = 0.0 Stopping peer.
    {
        // 4a. Head-on Moving peer vs Stopping agent: reciprocal evasion, zero overlap, Moving arrives.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(-1.5, 0.0, 0.0)));
        let mut ag_a = NavAgent::new(0.4, 2.0);
        ag_a.max_accel = 1.2;
        ag_a.velocity = Vec3::new(2.0, 0.0, 0.0);
        ag_a.request_stop();
        sim.world.insert(a, ag_a);

        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(2.0, 0.0, 0.0)));
        let mut ag_b = NavAgent::new(0.4, 2.0).with_target(Vec3::new(-3.5, 0.0, 0.0));
        ag_b.max_accel = 6.0;
        sim.world.insert(b, ag_b);

        let mut prev_va = Vec3::new(2.0, 0.0, 0.0);
        let mut max_abs_za = 0.0_f32;
        let mut max_abs_zb = 0.0_f32;
        for tick in 1..=200 {
            sim.step().unwrap();
            let pos_a = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(a)
                .unwrap()
                .translation;
            let pos_b = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(b)
                .unwrap()
                .translation;
            max_abs_za = scrim_math::dmath::max(max_abs_za, pos_a.z.abs());
            max_abs_zb = scrim_math::dmath::max(max_abs_zb, pos_b.z.abs());
            let cur_a = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(a)
                .unwrap()
                .clone();
            let dv_rate = (cur_a.velocity - prev_va).length() * 30.0;
            assert!(
                dv_rate <= 1.2 + 1e-3,
                "tick {tick}: peer-evading Stopping agent exceeded max_accel=1.2 (dv_rate={dv_rate})"
            );
            prev_va = cur_a.velocity;
        }
        let end_a = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(a)
            .unwrap()
            .clone();
        let end_b = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(b)
            .unwrap()
            .clone();
        assert_eq!(end_a.status, NavAgentStatus::Idle);
        assert_eq!(end_a.velocity, Vec3::ZERO);
        assert_eq!(end_b.status, NavAgentStatus::Arrived);
        assert!(
            max_abs_za > 0.05 && max_abs_zb > 0.05,
            "head-on Stopping vs Moving must reciprocally deflect laterally (za={max_abs_za}, zb={max_abs_zb})"
        );
        let tel = sim.world.try_resource::<NavTelemetry>().unwrap().clone();
        assert!(
            tel.peak_agent_overlap <= 1e-5,
            "expected near-zero overlap in head-on evasion, got {}",
            tel.peak_agent_overlap
        );
        assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
        assert_nav_pass(&app, "nav::all_arrived", &sim, json!({}));

        // 4b. Distant stationary Idle peer beyond stopping distance: zero spurious sideways swerve.
        let (_app, mut sim, e) = make_repro_sim();
        let x0 = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation
            .x;
        let idle_peer = sim.world.spawn();
        // Idle peer sits 1.8 m ahead (within neighbor_dist=4.0 and 1.2*1.5=1.8, far past 0.28 m stop).
        sim.world.insert(
            idle_peer,
            Transform::from_translation(Vec3::new(x0 + 1.8, 0.0, 0.0)),
        );
        sim.world.insert(idle_peer, NavAgent::new(0.34, 1.2));
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim.steps(20).unwrap();
        let pos = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        assert_eq!(
            pos.z, 0.0,
            "distant Idle peer beyond stopping distance must not cause sideways swerve"
        );
        assert!(((pos.x - x0) - 0.28).abs() < 1e-4);

        // 4c. Head-on Stopping vs Stopping within collision range: symmetric right-hand evasion,
        //     zero overlap, max_accel respected, both settle cleanly to Idle.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(-1.0, 0.0, 0.0)));
        let mut ag_a = NavAgent::new(0.4, 2.0);
        ag_a.max_accel = 1.5;
        ag_a.velocity = Vec3::new(2.0, 0.0, 0.0);
        ag_a.request_stop();
        sim.world.insert(a, ag_a);

        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)));
        let mut ag_b = NavAgent::new(0.4, 2.0);
        ag_b.max_accel = 1.5;
        ag_b.velocity = Vec3::new(-2.0, 0.0, 0.0);
        ag_b.request_stop();
        sim.world.insert(b, ag_b);

        let mut prev_va = Vec3::new(2.0, 0.0, 0.0);
        let mut prev_vb = Vec3::new(-2.0, 0.0, 0.0);
        for tick in 1..=90 {
            sim.step().unwrap();
            let cur_a = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(a)
                .unwrap()
                .clone();
            let cur_b = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .clone();
            assert!(
                (cur_a.velocity - prev_va).length() * 30.0 <= 1.5 + 1e-3,
                "tick {tick}"
            );
            assert!(
                (cur_b.velocity - prev_vb).length() * 30.0 <= 1.5 + 1e-3,
                "tick {tick}"
            );
            prev_va = cur_a.velocity;
            prev_vb = cur_b.velocity;
        }
        let pa = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(a)
            .unwrap()
            .translation;
        let pb = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(b)
            .unwrap()
            .translation;
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(a)
                .unwrap()
                .status,
            NavAgentStatus::Idle
        );
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .status,
            NavAgentStatus::Idle
        );
        // Right-hand tie-breaking deflects +X agent toward +Z and -X agent toward -Z symmetrically.
        assert!(
            pa.z > 0.05 && pb.z < -0.05 && (pa.z + pb.z).abs() < 1e-4,
            "expected symmetric right-hand Stopping-vs-Stopping evasion, got pa={pa:?} pb={pb:?}"
        );
        assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));

        // 4d. Two Stopping agents 2.0 m apart at 1.0 m/s with max_accel = 10.0 (combined stop
        //     travel ~0.067 m << 1.05 m clearance): zero spurious sideways swerve on either agent.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let a = sim.world.spawn();
        sim.world
            .insert(a, Transform::from_translation(Vec3::new(-1.0, 0.0, 0.0)));
        let mut ag_a = NavAgent::new(0.4, 2.0);
        ag_a.max_accel = 10.0;
        ag_a.velocity = Vec3::new(1.0, 0.0, 0.0);
        ag_a.request_stop();
        sim.world.insert(a, ag_a);
        let b = sim.world.spawn();
        sim.world
            .insert(b, Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)));
        let mut ag_b = NavAgent::new(0.4, 2.0);
        ag_b.max_accel = 10.0;
        ag_b.velocity = Vec3::new(-1.0, 0.0, 0.0);
        ag_b.request_stop();
        sim.world.insert(b, ag_b);
        sim.steps(10).unwrap();
        let pa = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(a)
            .unwrap()
            .translation;
        let pb = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(b)
            .unwrap()
            .translation;
        assert_eq!(
            pa.z, 0.0,
            "well-separated Stopping peers must not swerve (pa={pa:?})"
        );
        assert_eq!(
            pb.z, 0.0,
            "well-separated Stopping peers must not swerve (pb={pb:?})"
        );
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(a)
                .unwrap()
                .status,
            NavAgentStatus::Idle
        );
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .status,
            NavAgentStatus::Idle
        );

        // 4e. Stopping peer with avoidance_weight = 0.0 seen by head-on Moving peer (`share = 1.0`):
        //     Stopping emits zero lateral velocity on every tick while Moving takes full evasion
        //     (strictly stronger tick-1 evasion than when Stopping shares avoidance at `share = 0.65`).
        let run_4e = |a_weight: f32, avoid_iters: u32| {
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            sim.world
                .try_resource_mut::<NavConfig>()
                .unwrap()
                .avoidance_iterations = avoid_iters;
            let a = sim.world.spawn();
            sim.world
                .insert(a, Transform::from_translation(Vec3::new(-1.0, 0.0, 0.0)));
            let mut ag_a = NavAgent::new(0.4, 2.0);
            ag_a.max_accel = 2.0;
            ag_a.avoidance_weight = a_weight;
            ag_a.velocity = Vec3::new(1.5, 0.0, 0.0);
            ag_a.request_stop();
            sim.world.insert(a, ag_a);
            let b = sim.world.spawn();
            sim.world
                .insert(b, Transform::from_translation(Vec3::new(1.5, 0.0, 0.0)));
            let mut ag_b = NavAgent::new(0.4, 2.0).with_target(Vec3::new(-3.5, 0.0, 0.0));
            ag_b.max_accel = 20.0;
            ag_b.velocity = Vec3::new(-2.0, 0.0, 0.0);
            sim.world.insert(b, ag_b);
            sim.step().unwrap();
            let vb1_z = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(b)
                .unwrap()
                .velocity
                .z
                .abs();
            if a_weight == 0.0 {
                assert_eq!(
                    sim.world
                        .try_column::<NavAgent>()
                        .unwrap()
                        .get(a)
                        .unwrap()
                        .velocity
                        .z,
                    0.0,
                    "avoidance_weight=0 Stopping agent must emit zero lateral velocity on tick 1"
                );
            }
            let mut max_abs_zb = 0.0_f32;
            for _ in 1..180 {
                sim.step().unwrap();
                if a_weight == 0.0 {
                    assert_eq!(
                        sim.world
                            .try_column::<NavAgent>()
                            .unwrap()
                            .get(a)
                            .unwrap()
                            .velocity
                            .z,
                        0.0,
                        "avoidance_weight=0 Stopping agent must emit zero lateral velocity"
                    );
                }
                let pb = sim
                    .world
                    .try_column::<Transform>()
                    .unwrap()
                    .get(b)
                    .unwrap()
                    .translation;
                max_abs_zb = scrim_math::dmath::max(max_abs_zb, pb.z.abs());
            }
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(a)
                    .unwrap()
                    .status,
                NavAgentStatus::Idle
            );
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(b)
                    .unwrap()
                    .status,
                NavAgentStatus::Arrived
            );
            assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
            assert_nav_pass(&app, "nav::all_arrived", &sim, json!({}));
            (vb1_z, max_abs_zb)
        };
        let (vb1_z_unshared, _) = run_4e(0.0, 1);
        let (vb1_z_shared, _) = run_4e(1.0, 1);
        assert!(
            vb1_z_unshared > vb1_z_shared + 1e-4,
            "Moving peer must take stronger Pass-0 unshared evasion (`share = 1.0`) against avoidance_weight=0 Stopping peer (unshared={vb1_z_unshared}, shared={vb1_z_shared})"
        );
        let (_, max_zb_default) = run_4e(0.0, 2);
        assert!(
            max_zb_default > 0.3,
            "default 2-pass Moving peer must steer cleanly around avoidance_weight=0 Stopping peer (max_zb={max_zb_default})"
        );

        // 4f. Same-direction overtaking two-Stopping (`cur_v · peer_v > 0.0`, `factor = 1.0`):
        //     trailing slower-braking agent catching a fast-braking leader evades cleanly at close
        //     range, while well-separated same-direction Stopping agents stop with zero sideways swerve.
        {
            // Collision-range overtaking: trailing at x=-2.2 (v=2.0, a=2.0 -> stop travel 1.0 m)
            // behind leader at x=-0.6 (v=1.0, a=10.0 -> stop travel 0.05 m; gap 1.6 m -> 0.65 m < 0.8 m).
            // On tick 1, `braking_step_vel` gives `cur_v = 1.9333 m/s`, `peer_v = 0.6667 m/s`,
            // `rel_v = 1.2667 m/s`. With `factor = 0.5` (`tau = 0.5 s`), `fut_d = 1.6 - 0.6333 = 0.9667 > safe_sep = 0.95`
            // (misses!); `factor = 1.0` (`tau = 1.0 s`) gives `fut_d = 0.3333 < 0.95` (immediate tick-1 evasion!).
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            let trail = sim.world.spawn();
            sim.world.insert(
                trail,
                Transform::from_translation(Vec3::new(-2.2, 0.0, 0.0)),
            );
            let mut ag_t = NavAgent::new(0.4, 2.0);
            ag_t.max_accel = 2.0;
            ag_t.velocity = Vec3::new(2.0, 0.0, 0.0);
            ag_t.request_stop();
            sim.world.insert(trail, ag_t);

            let lead = sim.world.spawn();
            sim.world
                .insert(lead, Transform::from_translation(Vec3::new(-0.6, 0.0, 0.0)));
            let mut ag_l = NavAgent::new(0.4, 2.0);
            ag_l.max_accel = 10.0;
            ag_l.velocity = Vec3::new(1.0, 0.0, 0.0);
            ag_l.request_stop();
            sim.world.insert(lead, ag_l);

            sim.step().unwrap();
            let vt1 = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(trail)
                .unwrap()
                .velocity;
            assert!(
                vt1.z.abs() > 1e-4,
                "overtaking Stopping agent must trigger immediate tick-1 evasion via factor=1.0, got vt1={vt1:?}"
            );
            sim.steps(60).unwrap();
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(trail)
                    .unwrap()
                    .status,
                NavAgentStatus::Idle
            );
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(lead)
                    .unwrap()
                    .status,
                NavAgentStatus::Idle
            );
            assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));

            // Well-separated same-direction Stopping agents (3.0 m gap, stop travels 1.0 m vs 0.05 m):
            // zero spurious sideways swerve on either agent.
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            let trail = sim.world.spawn();
            sim.world.insert(
                trail,
                Transform::from_translation(Vec3::new(-3.0, 0.0, 0.0)),
            );
            let mut ag_t = NavAgent::new(0.4, 2.0);
            ag_t.max_accel = 2.0;
            ag_t.velocity = Vec3::new(2.0, 0.0, 0.0);
            ag_t.request_stop();
            sim.world.insert(trail, ag_t);

            let lead = sim.world.spawn();
            sim.world
                .insert(lead, Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)));
            let mut ag_l = NavAgent::new(0.4, 2.0);
            ag_l.max_accel = 10.0;
            ag_l.velocity = Vec3::new(1.0, 0.0, 0.0);
            ag_l.request_stop();
            sim.world.insert(lead, ag_l);
            sim.steps(40).unwrap();
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(trail)
                    .unwrap()
                    .status,
                NavAgentStatus::Idle
            );
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(lead)
                    .unwrap()
                    .status,
                NavAgentStatus::Idle
            );
            assert_eq!(
                sim.world
                    .try_column::<Transform>()
                    .unwrap()
                    .get(trail)
                    .unwrap()
                    .translation
                    .z,
                0.0
            );
            assert_eq!(
                sim.world
                    .try_column::<Transform>()
                    .unwrap()
                    .get(lead)
                    .unwrap()
                    .translation
                    .z,
                0.0
            );
        }

        // 4g. Moving peer observing an overspeed Stopping peer (`cur_speed = 10.0 > max_speed = 1.0`):
        //     `braking_step_vel` predicts clamped `1.0 m/s` (not raw `10.0 m/s`), avoiding false
        //     swerve at clear range while evading cleanly at close range for both `weight > 0` and `0`.
        {
            // Far clear range: Moving at x=+3.5 heading -X at 0.5 m/s, overspeed Stopping at x=0.0
            // with raw velocity (+10, 0, 0) but max_speed=1.0. Raw 10 m/s would predict collision in
            // ~0.33 s (< horizon 1.5 s), while clamped 1.0 m/s gives rel_v=1.5 -> fut_d=1.25 (clear!).
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            sim.world
                .try_resource_mut::<NavConfig>()
                .unwrap()
                .avoidance_iterations = 1;
            let stop_e = sim.world.spawn();
            sim.world.insert(
                stop_e,
                Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            );
            let mut ag_s = NavAgent::new(0.4, 1.0);
            ag_s.max_accel = 3.0;
            ag_s.velocity = Vec3::new(10.0, 0.0, 0.0);
            ag_s.request_stop();
            sim.world.insert(stop_e, ag_s);

            let mov_e = sim.world.spawn();
            sim.world
                .insert(mov_e, Transform::from_translation(Vec3::new(3.5, 0.0, 0.0)));
            let mut ag_m = NavAgent::new(0.4, 0.5).with_target(Vec3::new(2.8, 0.0, 0.0));
            ag_m.max_accel = 10.0;
            sim.world.insert(mov_e, ag_m);
            sim.step().unwrap();
            let vm1 = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(mov_e)
                .unwrap()
                .velocity;
            assert_eq!(
                vm1.z, 0.0,
                "Moving peer must predict clamped max_speed=1.0 (not raw 10.0 m/s), got vm1={vm1:?}"
            );

            // Close range with both avoidance_weight = 1.0 and 0.0: Moving peer evades cleanly and
            // takes stronger Pass-0 evasion (`share = 1.0`) when overspeed Stopping has weight = 0.0.
            let run_overspeed = |s_weight: f32| {
                let app = nav_app(30);
                let mut sim = default_sim(&app);
                sim.world
                    .try_opaque_mut::<NavMesh>()
                    .unwrap()
                    .replace(flat_10x10());
                sim.world
                    .try_resource_mut::<NavConfig>()
                    .unwrap()
                    .avoidance_iterations = 1;
                let stop_e = sim.world.spawn();
                sim.world.insert(
                    stop_e,
                    Transform::from_translation(Vec3::new(-0.8, 0.0, 0.0)),
                );
                let mut ag_s = NavAgent::new(0.4, 1.0);
                ag_s.max_accel = 3.0;
                ag_s.avoidance_weight = s_weight;
                ag_s.velocity = Vec3::new(10.0, 0.0, 0.0);
                ag_s.request_stop();
                sim.world.insert(stop_e, ag_s);

                let mov_e = sim.world.spawn();
                sim.world
                    .insert(mov_e, Transform::from_translation(Vec3::new(1.2, 0.0, 0.0)));
                let mut ag_m = NavAgent::new(0.4, 1.5).with_target(Vec3::new(-3.5, 0.0, 0.0));
                ag_m.max_accel = 20.0;
                ag_m.velocity = Vec3::new(-1.5, 0.0, 0.0);
                sim.world.insert(mov_e, ag_m);
                sim.step().unwrap();
                let vm1_z = sim
                    .world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(mov_e)
                    .unwrap()
                    .velocity
                    .z
                    .abs();
                sim.steps(180).unwrap();
                assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
                assert_nav_pass(&app, "nav::all_arrived", &sim, json!({}));
                vm1_z
            };
            let vm1_w0 = run_overspeed(0.0);
            let vm1_w1 = run_overspeed(1.0);
            assert!(
                vm1_w0 > vm1_w1 + 1e-4,
                "Moving peer must take stronger unshared evasion against overspeed weight=0 Stopping peer (w0={vm1_w0}, w1={vm1_w1})"
            );
        }

        // 4h. Two-Stopping asymmetric `share = 1.0` & final-tick `braking_step_vel == ZERO` parity:
        //     active Stopping agent takes strictly stronger Pass-0 evasion against both
        //     `avoidance_weight = 0.0` and `cap == 0.0` (final-tick) Stopping peers than against
        //     a sharing (`share = 0.65`) Stopping peer, AND never swerves spuriously against a
        //     non-axis-aligned final-tick `Stopping` peer past its stopping distance.
        {
            let run_4h = |b_weight: f32, b_speed: f32, b_accel: f32| {
                let app = nav_app(30);
                let mut sim = default_sim(&app);
                sim.world
                    .try_opaque_mut::<NavMesh>()
                    .unwrap()
                    .replace(flat_10x10());
                sim.world
                    .try_resource_mut::<NavConfig>()
                    .unwrap()
                    .avoidance_iterations = 1;
                let a = sim.world.spawn();
                sim.world
                    .insert(a, Transform::from_translation(Vec3::new(-0.7, 0.0, 0.0)));
                let mut ag_a = NavAgent::new(0.4, 2.0);
                ag_a.max_accel = 2.0;
                ag_a.velocity = Vec3::new(2.0, 0.0, 0.0);
                ag_a.request_stop();
                sim.world.insert(a, ag_a);

                let b = sim.world.spawn();
                sim.world
                    .insert(b, Transform::from_translation(Vec3::new(0.7, 0.0, 0.0)));
                let mut ag_b = NavAgent::new(0.4, 2.0);
                ag_b.max_accel = b_accel;
                ag_b.avoidance_weight = b_weight;
                ag_b.velocity = Vec3::new(-b_speed, 0.0, 0.0);
                ag_b.request_stop();
                sim.world.insert(b, ag_b);

                sim.step().unwrap();
                let va1_z = sim
                    .world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(a)
                    .unwrap()
                    .velocity
                    .z
                    .abs();
                sim.steps(60).unwrap();
                assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
                va1_z
            };
            // `b_weight = 0.0` vs `1.0` with identical kinematics: `share = 1.0` produces larger steer.
            let va_unshared_w0 = run_4h(0.0, 0.6, 2.0);
            let va_shared_w1 = run_4h(1.0, 0.6, 2.0);
            assert!(
                va_unshared_w0 > va_shared_w1 + 1e-4,
                "Stopping agent must take stronger Pass-0 evasion (`share=1.0`) against weight=0 Stopping peer (w0={va_unshared_w0}, w1={va_shared_w1})"
            );
            // `b` on final braking tick (`cap == 0.0`: `b_speed = 0.05 <= b_accel * dt = 0.08`)
            // vs `b` still actively braking (`cap > 0.0`: `b_speed = 0.05, b_accel = 0.5 -> cap > 0, share = 0.65`):
            // `a` must take strictly stronger `share = 1.0` lateral evasion against the `cap == 0.0` peer.
            let va_cap0 = run_4h(1.0, 0.05, 2.4);
            let va_cap_pos_shared = run_4h(1.0, 0.05, 0.5);
            assert!(
                va_cap0 > va_cap_pos_shared + 1e-4,
                "Stopping agent must take stronger `share=1.0` evasion against final-tick cap==0 peer than sharing peer (cap0={va_cap0}, shared={va_cap_pos_shared})"
            );

            // Exact Pass 3 P1-1 regression: non-axis-aligned final-tick `Stopping` peer `aj` at
            // `(0, 0, 0)` where `(vx^2+vz^2).sqrt() <= max_dv` (`cap == 0.0`) yet unguarded
            // `clamp_xz_length` would leave a strictly positive `+X` residual (`vx + clamped.x > 0`),
            // flipping `cur_v · peer_v > 0` and doubling `factor` from `0.5` to `1.0`. Because
            // `braking_step_vel` shares Step 5's direct zeroing, `ai` at `(-1.7, 0, 0)` (`v = +2.0`,
            // `a = 2.5`, `r = 0.34`, discrete 30 Hz stop at `x ≈ -0.933 m`, gap `0.933 > safe_sep = 0.83`)
            // stays strictly on `z = 0`.
            let dt = 1.0_f32 / 30.0_f32;
            let b_accel = 2.4_f32;
            let max_dv = b_accel * dt;
            let mut boundary_v: Option<Vec3> = None;
            'find_peer: for i in 1..=200_u32 {
                let dx = (i as f32) * 1.13 + 0.37;
                let dz = (i as f32) * 2.71 + 0.19;
                let norm = (dx * dx + dz * dz).sqrt();
                let base_vx = max_dv * (dx / norm);
                let base_vz = max_dv * (dz / norm);
                for dvx in -4_i32..=4 {
                    for dvz in -4_i32..=4 {
                        let vx = f32::from_bits(base_vx.to_bits().wrapping_add(dvx as u32));
                        let vz = f32::from_bits(base_vz.to_bits().wrapping_add(dvz as u32));
                        if vx > 0.0 && vz != 0.0 && (vx * vx + vz * vz).sqrt() <= max_dv {
                            let clamped =
                                scrim_nav::query::clamp_xz_length(Vec3::new(-vx, 0.0, -vz), max_dv);
                            if vx + clamped.x > 0.0 {
                                boundary_v = Some(Vec3::new(vx, 0.0, vz));
                                break 'find_peer;
                            }
                        }
                    }
                }
            }
            let b_vel = boundary_v.expect("expected non-axis-aligned 1-ULP boundary witness");
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            let ai = sim.world.spawn();
            sim.world
                .insert(ai, Transform::from_translation(Vec3::new(-1.7, 0.0, 0.0)));
            let mut ag_i = NavAgent::new(0.34, 2.0);
            ag_i.max_accel = 2.5;
            ag_i.velocity = Vec3::new(2.0, 0.0, 0.0);
            ag_i.request_stop();
            sim.world.insert(ai, ag_i);

            let aj = sim.world.spawn();
            sim.world
                .insert(aj, Transform::from_translation(Vec3::ZERO));
            let mut ag_j = NavAgent::new(0.34, 2.0);
            ag_j.max_accel = b_accel;
            ag_j.velocity = b_vel;
            ag_j.request_stop();
            sim.world.insert(aj, ag_j);

            for tick in 1..=35 {
                sim.step().unwrap();
                let pi = sim
                    .world
                    .try_column::<Transform>()
                    .unwrap()
                    .get(ai)
                    .unwrap()
                    .translation;
                assert_eq!(
                    pi.z, 0.0,
                    "tick {tick}: ai must not swerve against final-tick non-axis-aligned peer aj (pi={pi:?})"
                );
                if tick == 1 {
                    let agj1 = sim
                        .world
                        .try_column::<NavAgent>()
                        .unwrap()
                        .get(aj)
                        .unwrap()
                        .clone();
                    assert_eq!(agj1.status, NavAgentStatus::Idle);
                    assert_eq!(agj1.velocity, Vec3::ZERO);
                }
            }
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(ai)
                    .unwrap()
                    .status,
                NavAgentStatus::Idle
            );
            assert_nav_pass(&app, "nav::no_overlap", &sim, json!({ "max": 0.001 }));
        }
    }

    // 5. Edge cases: stationary/-0.0/vertical/NaN/Inf/OOR request_stop, manual Stopping with stale
    //    path/target, max_speed cap & tick-1 avoidance, integrate_transforms/snap_to_surface modes,
    //    pause preservation, snapshot/restore parity, lifecycle origins, extreme params & subnormals.
    {
        // 5a. Stationary, -0.0, vertical-only, and invalid NaN/Inf/OOR velocities on request_stop().
        let mut ag_zero = NavAgent::new(0.4, 2.0).with_target(Vec3::X);
        ag_zero.request_stop();
        assert_eq!(ag_zero.status, NavAgentStatus::Idle);
        assert_eq!(ag_zero.velocity, Vec3::ZERO);

        let mut ag_neg0 = NavAgent::new(0.4, 2.0).with_target(Vec3::X);
        ag_neg0.velocity = Vec3::new(-0.0, -0.0, -0.0);
        ag_neg0.request_stop();
        assert_eq!(ag_neg0.status, NavAgentStatus::Idle);
        assert_eq!(ag_neg0.velocity.x.to_bits(), 0);
        assert_eq!(ag_neg0.velocity.y.to_bits(), 0);
        assert_eq!(ag_neg0.velocity.z.to_bits(), 0);

        let mut ag_vert = NavAgent::new(0.4, 2.0).with_target(Vec3::X);
        ag_vert.velocity = Vec3::new(0.0, 3.5, 0.0);
        ag_vert.request_stop();
        assert_eq!(ag_vert.status, NavAgentStatus::Idle);
        assert_eq!(ag_vert.velocity, Vec3::ZERO);

        for bad_vel in [
            Vec3::new(0.0, f32::NAN, 0.0),
            Vec3::new(0.0, 500.0, 0.0),
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
            Vec3::new(250.0, 0.0, 0.0),
        ] {
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
            let mut ag = NavAgent::new(0.4, 2.0);
            ag.velocity = bad_vel;
            ag.request_stop();
            assert_eq!(ag.status, NavAgentStatus::Stopping);
            sim.world.insert(e, ag);
            let err = sim
                .step()
                .expect_err("invalid velocity after request_stop must fail loudly with E-NAV");
            assert_eq!(err.code, "E-NAV");
        }

        // 5b. Direct manual `status = Stopping`: zero-XZ velocity, stale path with target=None,
        //     and stale path/cached_target with target=Some(_).
        {
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(flat_10x10());
            let e1 = sim.world.spawn();
            sim.world
                .insert(e1, Transform::from_translation(Vec3::new(-3.0, 0.0, -3.0)));
            let mut ag1_in = NavAgent::new(0.4, 2.0);
            ag1_in.status = NavAgentStatus::Stopping;
            ag1_in.velocity = Vec3::new(0.0, 2.0, 0.0);
            sim.world.insert(e1, ag1_in);

            let e2 = sim.world.spawn();
            sim.world
                .insert(e2, Transform::from_translation(Vec3::new(-3.0, 0.0, 0.0)));
            let mut ag2_in = NavAgent::new(0.4, 2.0);
            ag2_in.max_accel = 2.4;
            ag2_in.status = NavAgentStatus::Stopping;
            ag2_in.velocity = Vec3::new(1.2, 0.0, 0.0);
            ag2_in.cached_target = Some(Vec3::new(4.0, 0.0, 0.0));
            ag2_in.path = vec![Vec3::new(-3.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0)];
            ag2_in.waypoint_index = 1;
            ag2_in.repath_timer = 0.4;
            sim.world.insert(e2, ag2_in);

            let e3 = sim.world.spawn();
            sim.world
                .insert(e3, Transform::from_translation(Vec3::new(-3.0, 0.0, 3.0)));
            let mut ag3_in = NavAgent::new(0.4, 2.0).with_target(Vec3::new(3.0, 0.0, 3.0));
            ag3_in.status = NavAgentStatus::Stopping;
            ag3_in.velocity = Vec3::new(0.5, 0.0, 0.0);
            ag3_in.cached_target = Some(Vec3::new(3.0, 0.0, 3.0));
            ag3_in.path = vec![Vec3::new(-3.0, 0.0, 3.0), Vec3::new(-1.0, 0.0, 3.0)];
            sim.world.insert(e3, ag3_in);

            sim.step().unwrap();
            let r1 = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e1)
                .unwrap()
                .clone();
            assert_eq!(r1.status, NavAgentStatus::Idle);
            assert_eq!(r1.velocity, Vec3::ZERO);

            let r2 = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e2)
                .unwrap()
                .clone();
            assert_eq!(r2.status, NavAgentStatus::Stopping);
            assert!(r2.cached_target.is_none() && r2.path.is_empty() && r2.waypoint_index == 0);
            assert_eq!(r2.repath_timer, 0.0);
            assert!((r2.velocity.x - 1.12).abs() < 1e-4);

            let r3 = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e3)
                .unwrap()
                .clone();
            assert_eq!(
                r3.status,
                NavAgentStatus::Moving,
                "manual Stopping with target==Some(_) must trigger priority replan even when cached_target == target"
            );
            assert_eq!(r3.path.last().copied(), Some(Vec3::new(3.0, 0.0, 3.0)));
        }

        // 5c. Lowering max_speed = 0.0 mid-Stopping hard-caps to Idle immediately;
        //     velocity > max_speed with max_speed <= max_accel * dt still runs tick-1 avoidance
        //     while capping speed to max_speed, then settles to Idle on tick 2.
        let (_app, mut sim, e) = make_repro_sim();
        {
            let mut col = sim.world.try_column_mut::<NavAgent>().unwrap();
            let mut ag = col.get_mut(e).unwrap();
            ag.request_stop();
            ag.max_speed = 0.0;
        }
        sim.step().unwrap();
        let ag_cap0 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(ag_cap0.status, NavAgentStatus::Idle);
        assert_eq!(ag_cap0.velocity, Vec3::ZERO);

        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat_10x10());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(Vec3::new(-4.0, 0.0, 0.0)));
        let mut ag = NavAgent::new(0.4, 1.0);
        ag.max_accel = 30.0; // max_dv = 1.0 == max_speed, while cur_speed = 10.0 > max_speed
        ag.velocity = Vec3::new(10.0, 0.0, 0.0);
        ag.request_stop();
        sim.world.insert(e, ag);
        // Place a lateral obstacle inside `radius + 0.08` cushion on the -Z side to verify tick-1 avoidance runs.
        let obs = sim.world.spawn();
        sim.world.insert(
            obs,
            Transform::from_translation(Vec3::new(-4.0, 0.5, -0.84)),
        );
        sim.world.insert(obs, NavObstacle::cylinder(0.4, 1.0));
        sim.step().unwrap();
        let ag1 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(ag1.status, NavAgentStatus::Stopping);
        assert!(
            (ag1.velocity.length() - 1.0).abs() < 1e-4 && ag1.velocity.z > 0.0,
            "tick 1 must cap speed to max_speed=1.0 AND steer laterally away from -Z obstacle, got {:?}",
            ag1.velocity
        );
        sim.step().unwrap();
        let ag2 = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(ag2.status, NavAgentStatus::Idle);
        assert_eq!(ag2.velocity, Vec3::ZERO);

        // 5d. integrate_transforms = false & avoidance_iterations = 0: velocity brakes cleanly, Transform untouched.
        let (_app, mut sim, e) = make_repro_sim();
        {
            let mut cfg = sim.world.try_resource_mut::<NavConfig>().unwrap();
            cfg.integrate_transforms = false;
            cfg.avoidance_iterations = 0;
        }
        let pos_before = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim.steps(14).unwrap();
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Stopping
        );
        sim.step().unwrap();
        let ag_done = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let pos_after = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        assert_eq!(ag_done.status, NavAgentStatus::Idle);
        assert_eq!(ag_done.velocity, Vec3::ZERO);
        assert_eq!(pos_after, pos_before);

        // 5e. Pause preservation (`Time.paused = true` -> `dt == 0.0`) mid-Stopping.
        let (_app, mut sim, e) = make_repro_sim();
        sim.world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim.steps(5).unwrap();
        let ag_pause = sim
            .world
            .try_column::<NavAgent>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let pos_pause = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .translation;
        assert_eq!(ag_pause.status, NavAgentStatus::Stopping);
        sim.world.try_resource_mut::<Time>().unwrap().paused = true;
        sim.steps(5).unwrap();
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone(),
            ag_pause
        );
        assert_eq!(
            sim.world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation,
            pos_pause
        );
        sim.world.try_resource_mut::<Time>().unwrap().paused = false;
        sim.steps(10).unwrap();
        assert_eq!(
            sim.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Idle
        );

        // 5f. Mid-Stopping Sim::snapshot() / restore() bit-identical parity + reflected schema check.
        let (app, mut sim_a, e) = make_repro_sim();
        sim_a
            .world
            .try_column_mut::<NavAgent>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .request_stop();
        sim_a.steps(7).unwrap();
        assert_eq!(
            sim_a
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Stopping
        );
        let desc = sim_a.world.describe().to_string();
        assert!(
            desc.contains("Stopping"),
            "NavAgentStatus::Stopping must appear in reflected world schema"
        );
        let snap = sim_a.snapshot();
        sim_a.steps(17).unwrap();

        let mut sim_b = default_sim(&app);
        sim_b.restore(&snap).unwrap();
        assert_eq!(
            sim_b
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Stopping
        );
        sim_b.steps(17).unwrap();
        assert_eq!(sim_a.hash().unwrap(), sim_b.hash().unwrap());
        assert_eq!(
            sim_b
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Idle
        );
        assert_eq!(
            sim_a
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation,
            sim_b
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation
        );

        // 5g. Lifecycle origins: request_stop() from Blocked (moving), Unreachable, Arrived, Idle,
        //     repeated request_stop() mid-Stopping, and clear_target() mid-Stopping.
        {
            let (_app, mut sim, e) = make_repro_sim();
            {
                let mut col = sim.world.try_column_mut::<NavAgent>().unwrap();
                let mut ag = col.get_mut(e).unwrap();
                ag.status = NavAgentStatus::Blocked;
                ag.request_stop();
                assert_eq!(ag.status, NavAgentStatus::Stopping);
                assert!(ag.velocity.x > 0.0);
                // Repeated request_stop() while already Stopping is idempotent and preserves velocity.
                let v_mid = ag.velocity;
                ag.request_stop();
                assert_eq!(ag.status, NavAgentStatus::Stopping);
                assert_eq!(ag.velocity, v_mid);
            }
            sim.steps(4).unwrap();
            assert_eq!(
                sim.world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(e)
                    .unwrap()
                    .status,
                NavAgentStatus::Stopping
            );
            // clear_target() mid-Stopping hard-cancels immediately to Idle with zero velocity.
            sim.world
                .try_column_mut::<NavAgent>()
                .unwrap()
                .get_mut(e)
                .unwrap()
                .clear_target();
            let ag_cl = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            assert_eq!(ag_cl.status, NavAgentStatus::Idle);
            assert_eq!(ag_cl.velocity, Vec3::ZERO);

            // From Unreachable, Arrived, and Idle (all stationary) -> immediate Idle.
            for st in [
                NavAgentStatus::Unreachable,
                NavAgentStatus::Arrived,
                NavAgentStatus::Idle,
            ] {
                let mut ag = NavAgent::new(0.4, 2.0).with_target(Vec3::X);
                ag.status = st;
                ag.request_stop();
                assert_eq!(ag.status, NavAgentStatus::Idle);
                assert!(ag.target.is_none());
                assert_eq!(ag.velocity, Vec3::ZERO);
            }
        }

        // 5h. integrate_transforms = true with snap_to_surface = false; high-speed low-accel
        //     at 1000 Hz (`max_speed = 100.0`, `max_accel = 0.1`, axis + diagonal); non-axis-aligned
        //     `cap == 0.0` boundary 1-tick settle; sub-1e-12 & subnormal velocity canonicalization.
        {
            // snap_to_surface = false integrates unconstrained XZ braking cleanly.
            let (_app, mut sim, e) = make_repro_sim();
            sim.world
                .try_resource_mut::<NavConfig>()
                .unwrap()
                .snap_to_surface = false;
            let x0 = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation
                .x;
            sim.world
                .try_column_mut::<NavAgent>()
                .unwrap()
                .get_mut(e)
                .unwrap()
                .request_stop();
            sim.steps(16).unwrap();
            let ag = sim
                .world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let pos = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .translation;
            assert_eq!(ag.status, NavAgentStatus::Idle);
            assert_eq!(ag.velocity, Vec3::ZERO);
            assert!(((pos.x - x0) - 0.28).abs() < 1e-4);

            // Extreme 1000 Hz (`max_speed = 100.0`, `max_accel = 0.1`, `max_dv = 1e-4 >> ULP(100)`):
            // verify strict monotonic speed reduction for both axis-aligned and non-axis-aligned
            // velocities with a lateral obstacle active.
            for (v0, obs_pos) in [
                (Vec3::new(100.0, 0.0, 0.0), Vec3::new(0.0, 0.5, -0.82)),
                (Vec3::new(60.0, 0.0, 80.0), Vec3::new(0.66, 0.5, -0.49)),
            ] {
                let app = nav_app(1000);
                let mut sim = default_sim(&app);
                sim.world
                    .try_opaque_mut::<NavMesh>()
                    .unwrap()
                    .replace(flat_10x10());
                sim.world
                    .try_resource_mut::<NavConfig>()
                    .unwrap()
                    .integrate_transforms = false;
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
                let mut ag = NavAgent::new(0.4, 100.0);
                ag.max_accel = 0.1;
                ag.velocity = v0;
                ag.request_stop();
                sim.world.insert(e, ag);
                let obs = sim.world.spawn();
                sim.world.insert(obs, Transform::from_translation(obs_pos));
                sim.world.insert(obs, NavObstacle::cylinder(0.4, 1.0));
                let mut prev_s = v0.length();
                for tick in 1..=20 {
                    sim.step().unwrap();
                    let cur_s = sim
                        .world
                        .try_column::<NavAgent>()
                        .unwrap()
                        .get(e)
                        .unwrap()
                        .velocity
                        .length();
                    assert!(
                        cur_s < prev_s,
                        "1000 Hz extreme speed (v0={v0:?}) must strictly decrease on tick {tick}: prev={prev_s} cur={cur_s}"
                    );
                    prev_s = cur_s;
                }
            }

            // Non-axis-aligned `cur_speed <= max_accel * dt` (`cap == 0.0`) boundary where
            // scaled `clamp_xz_length` would leave a 1-ULP residual: settles in exactly 1 tick to
            // `Idle` with canonical `+0.0` bits (no 1-ULP extra-tick defer).
            {
                let max_accel = 2.4_f32;
                let max_dv = max_accel * (1.0_f32 / 30.0_f32);
                let mut witnesses = Vec::new();
                for i in 1..=200_u32 {
                    let dx = (i as f32) * 1.13 + 0.37;
                    let dz = (i as f32) * 2.71 + 0.19;
                    let norm = (dx * dx + dz * dz).sqrt();
                    let base_vx = max_dv * (dx / norm);
                    let base_vz = max_dv * (dz / norm);
                    'inner: for dvx in -4_i32..=4 {
                        for dvz in -4_i32..=4 {
                            let vx = f32::from_bits(base_vx.to_bits().wrapping_add(dvx as u32));
                            let vz = f32::from_bits(base_vz.to_bits().wrapping_add(dvz as u32));
                            if vx != 0.0 && vz != 0.0 && (vx * vx + vz * vz).sqrt() <= max_dv {
                                let neg_v = Vec3::new(-vx, 0.0, -vz);
                                if scrim_nav::query::clamp_xz_length(neg_v, max_dv) != neg_v {
                                    witnesses.push((vx, vz));
                                    break 'inner;
                                }
                            }
                        }
                    }
                    if witnesses.len() >= 3 {
                        break;
                    }
                }
                assert!(
                    witnesses.len() >= 3,
                    "expected >= 3 genuine non-axis-aligned 1-ULP clamp_xz_length mismatch witnesses, found {}",
                    witnesses.len()
                );
                for (vx, vz) in witnesses {
                    let app = nav_app(30);
                    let mut sim = default_sim(&app);
                    sim.world
                        .try_opaque_mut::<NavMesh>()
                        .unwrap()
                        .replace(flat_10x10());
                    let e = sim.world.spawn();
                    sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
                    let mut ag = NavAgent::new(0.4, 2.0);
                    ag.max_accel = max_accel;
                    ag.velocity = Vec3::new(vx, 0.0, vz);
                    ag.request_stop();
                    sim.world.insert(e, ag);
                    sim.step().unwrap();
                    let ag1 = sim
                        .world
                        .try_column::<NavAgent>()
                        .unwrap()
                        .get(e)
                        .unwrap()
                        .clone();
                    assert_eq!(
                        ag1.status,
                        NavAgentStatus::Idle,
                        "non-axis-aligned cap==0 boundary ({vx:?}, {vz:?}) must settle in 1 tick"
                    );
                    assert_eq!(ag1.velocity.x.to_bits(), 0);
                    assert_eq!(ag1.velocity.y.to_bits(), 0);
                    assert_eq!(ag1.velocity.z.to_bits(), 0);
                }
            }

            // Sub-1e-12 and subnormal horizontal velocities settle to canonical Idle in 1 tick.
            for tiny in [1e-13_f32, f32::MIN_POSITIVE * 0.5] {
                let app = nav_app(30);
                let mut sim = default_sim(&app);
                sim.world
                    .try_opaque_mut::<NavMesh>()
                    .unwrap()
                    .replace(flat_10x10());
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(Vec3::ZERO));
                let mut ag = NavAgent::new(0.4, 2.0);
                ag.velocity = Vec3::new(tiny, 0.0, 0.0);
                ag.request_stop();
                assert_eq!(ag.status, NavAgentStatus::Stopping);
                sim.world.insert(e, ag);
                sim.step().unwrap();
                let ag1 = sim
                    .world
                    .try_column::<NavAgent>()
                    .unwrap()
                    .get(e)
                    .unwrap()
                    .clone();
                assert_eq!(ag1.status, NavAgentStatus::Idle);
                assert_eq!(ag1.velocity, Vec3::ZERO);
                assert_eq!(ag1.velocity.x.to_bits(), 0);
                assert_eq!(ag1.velocity.y.to_bits(), 0);
                assert_eq!(ag1.velocity.z.to_bits(), 0);
            }
        }
    }
}

#[test]
fn issue_293_periodic_replan_around_cylinder_preserves_forward_progress() {
    use scrim_nav::query::{ObstacleFootprint, PathQuery, PathStatus, find_path};
    use scrim_nav::{ObstacleShape, PolyInput};

    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let quad_mesh = NavMesh::from_polys(
        vec![p(-12.0, -8.0), p(-12.0, 8.0), p(12.0, 8.0), p(12.0, -8.0)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .expect("flat 24x16 quad mesh");

    // 1. Exact Issue #293 standalone reproduction at 30 Hz and 60 Hz across intervals
    //    (including every-tick `1/30 s`, `0.1`, `0.5`, `1.9`, `2.0`, `2.1`, `3.0`, and `0.0` control).
    for (tick_hz, max_ticks_tol) in [(30_u32, 165_u32), (60_u32, 325_u32)] {
        let dt = 1.0_f32 / (tick_hz as f32);
        let intervals = [0.0_f32, dt, 0.1, 0.5, 1.0, 1.5, 1.9, 2.0, 2.1, 3.0];
        let mut control_ticks = 0u32;
        for interval in intervals {
            let app = nav_app(tick_hz);
            let run_once = || {
                let mut s = default_sim(&app);
                s.world
                    .try_opaque_mut::<NavMesh>()
                    .unwrap()
                    .replace(quad_mesh.clone());
                let o = s.world.spawn();
                s.world.insert(o, Transform::from_translation(Vec3::ZERO));
                s.world.insert(o, NavObstacle::cylinder(2.0, 1.5));
                let e = s.world.spawn();
                let mut a = NavAgent::new(0.35, 4.0).with_target(p(9.0, 0.0));
                a.max_accel = 8.0;
                a.repath_interval = interval;
                s.world.insert(e, Transform::from_translation(p(-9.0, 0.0)));
                s.world.insert(e, a);

                let mut prev_x = -9.0_f32;
                let mut prev_v = Vec3::ZERO;
                let mut back = 0.0_f32;
                let mut min_center_dist = f32::MAX;
                let mut peak_accel = 0.0_f32;
                let mut arrived_tick = None;
                let mut ev_cursor = 0u64;
                let mut repath_events = 0usize;
                for k in 1..=500_u32 {
                    s.step().unwrap();
                    repath_events += s
                        .world
                        .try_events::<NavEvent>()
                        .unwrap()
                        .read_from(&mut ev_cursor)
                        .into_iter()
                        .filter(|ev| ev.kind == NavEventKind::Repathed)
                        .count();
                    let pos = s
                        .world
                        .try_column::<Transform>()
                        .unwrap()
                        .get(e)
                        .unwrap()
                        .translation;
                    let ag = s
                        .world
                        .try_column::<NavAgent>()
                        .unwrap()
                        .get(e)
                        .unwrap()
                        .clone();
                    if prev_x > pos.x {
                        back += prev_x - pos.x;
                    }
                    prev_x = pos.x;
                    let d = (pos.x * pos.x + pos.z * pos.z).sqrt();
                    if d < min_center_dist {
                        min_center_dist = d;
                    }
                    if ag.status == NavAgentStatus::Arrived {
                        arrived_tick = Some(k);
                        break;
                    }
                    let dvx = ag.velocity.x - prev_v.x;
                    let dvz = ag.velocity.z - prev_v.z;
                    let acc = (dvx * dvx + dvz * dvz).sqrt() / dt;
                    if acc > peak_accel {
                        peak_accel = acc;
                    }
                    prev_v = ag.velocity;
                }
                let ticks = arrived_tick.expect("agent must arrive within 500 ticks");
                if interval > 0.0 {
                    assert!(
                        repath_events >= 1,
                        "hz={tick_hz} interval={interval}: expected periodic NavEventKind::Repathed to fire"
                    );
                }
                assert_eq!(
                    back, 0.0,
                    "hz={tick_hz} interval={interval}: unexpected backwards travel {back:.4} m (ticks={ticks})"
                );
                assert!(
                    ticks <= max_ticks_tol,
                    "hz={tick_hz} interval={interval}: arrival took {ticks} ticks (> {max_ticks_tol})"
                );
                assert!(
                    min_center_dist >= 2.35 - 1e-4,
                    "hz={tick_hz} interval={interval}: obstacle clearance violated (min_dist={min_center_dist:.5})"
                );
                assert!(
                    peak_accel <= 8.0 + 1e-3,
                    "hz={tick_hz} interval={interval}: acceleration ceiling violated (peak_accel={peak_accel:.4})"
                );
                (ticks, s.hash().unwrap())
            };
            let (ticks_a, hash_a) = run_once();
            let (ticks_b, hash_b) = run_once();
            assert_eq!(ticks_a, ticks_b);
            assert_eq!(hash_a, hash_b, "deterministic replay mismatch");
            if interval == 0.0 {
                control_ticks = ticks_a;
            } else {
                let diff = ticks_a.abs_diff(control_ticks);
                assert!(
                    diff <= (control_ticks / 10) + 4,
                    "hz={tick_hz} interval={interval}: ticks={ticks_a} diverged too far from control={control_ticks}"
                );
            }
        }
    }

    // 2. Direct single-query shoulder & exact grazing-rim sweep: no rim blind spots or backward
    //    waypoints at any shoulder position (including exact #293 tick-123 (-0.15, 2.38) & 2.43).
    {
        let obs = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_core::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        );
        let pq = PathQuery {
            area_mask: u32::MAX,
            max_vertical_snap: 2.0,
            max_expansions: 256,
            agent_radius: 0.35,
            obstacles: std::slice::from_ref(&obs),
        };
        let goal = p(9.0, 0.0);
        // `2.35_f32 < (2.0_f32 as f64) + (0.35_f32 as f64)` by 8.9e-8, so `r_rim` is the exact
        // tightest unblocked `f32` boundary coordinate outside `B(0, 2.0 + 0.35)`.
        let r_rim = 2.35_f32.next_up();
        assert!(obs.push_out_xz(p(0.0, r_rim), 0.35).is_none());

        // Specific #293 shoulder points on both north and south sides.
        for start in [
            p(-0.15, 2.38),
            p(-0.15, 2.43),
            p(-0.15, -2.38),
            p(0.0, r_rim),
            p(-0.5, (r_rim * r_rim - 0.25).sqrt() + 1e-4),
            p(-1.5, (r_rim * r_rim - 2.25).sqrt() + 1e-4),
        ] {
            let res = find_path(&quad_mesh, start, goal, &pq).unwrap();
            assert_eq!(res.status, PathStatus::Complete, "start={start:?}");
            assert!(res.waypoints.len() >= 2);
            let wp1 = res.waypoints[1];
            assert!(
                wp1.x > start.x,
                "start={start:?}: first waypoint {wp1:?} reversed backwards on X"
            );
            for seg in res.waypoints.windows(2) {
                assert!(
                    obs.blocked_interval_on_segment(seg[0], seg[1], 0.35)
                        .is_none(),
                    "start={start:?}: segment {:?}->{:?} penetrated cylinder",
                    seg[0],
                    seg[1]
                );
            }
        }

        // Exact zero-ULP dyadic rim contact (`r = 2.0 + 0.5 = 2.5_f32` exact in binary32 & binary64).
        let pq_exact = PathQuery {
            agent_radius: 0.5,
            ..pq
        };
        for start in [p(0.0, 2.5), p(-1.5, 2.0), p(0.0, -2.5)] {
            assert!(obs.push_out_xz(start, 0.5).is_none());
            let res = find_path(&quad_mesh, start, goal, &pq_exact).unwrap();
            assert_eq!(res.status, PathStatus::Complete, "dyadic start={start:?}");
            assert!(res.waypoints.len() >= 2, "dyadic start={start:?}");
            assert!(res.waypoints[1].x > start.x);
            for seg in res.waypoints.windows(2) {
                assert!(
                    obs.blocked_interval_on_segment(seg[0], seg[1], 0.5)
                        .is_none()
                );
            }
        }

        // Full angular rim & near-rim sweep around the cylinder toward goal=(9, 0).
        let mut sweep_checked = 0usize;
        let mut shoulder_checked = 0usize;
        for deg in (0..360).step_by(10) {
            let rad = (deg as f32) * (std::f32::consts::PI / 180.0);
            let ux = scrim_math::dmath::cos(rad);
            let uz = scrim_math::dmath::sin(rad);
            for extra_d in [0.0_f32, 0.001, 0.03, 0.10, 0.50] {
                let d = r_rim + extra_d;
                let start = p(ux * d, uz * d);
                if obs.push_out_xz(start, 0.35).is_some() {
                    continue;
                }
                sweep_checked += 1;
                let res = find_path(&quad_mesh, start, goal, &pq).unwrap();
                assert_eq!(
                    res.status,
                    PathStatus::Complete,
                    "deg={deg} extra_d={extra_d}: expected Complete"
                );
                for seg in res.waypoints.windows(2) {
                    assert!(
                        obs.blocked_interval_on_segment(seg[0], seg[1], 0.35)
                            .is_none(),
                        "deg={deg} extra_d={extra_d}: segment {:?}->{:?} blocked",
                        seg[0],
                        seg[1]
                    );
                }
                // Whenever start is on the northern or southern shoulder (`|x| < 1.8`), the first
                // waypoint must advance strictly in +X (never backtracking around the back corner).
                if start.x.abs() < 1.8 && start.z.abs() > 0.5 {
                    shoulder_checked += 1;
                    assert!(res.waypoints.len() >= 2);
                    let wp1 = res.waypoints[1];
                    assert!(
                        wp1.x > start.x,
                        "deg={deg} extra_d={extra_d} start={start:?}: wp1={wp1:?} went backwards"
                    );
                }
            }
        }
        assert!(
            sweep_checked >= 140,
            "sweep evaluated too few points: {sweep_checked}"
        );
        assert!(
            shoulder_checked >= 70,
            "shoulder sweep evaluated too few points: {shoulder_checked}"
        );
    }

    // 3. Opposite-rim 180-deg symmetry, wall-blocked far-wrap (>180 deg and >270 deg),
    //    large-coordinate exact grazing rim, and dynamic obstacle move replanning.
    {
        let obs_center = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_core::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        );
        // 3a. Exact opposite-rim 180-deg endpoints (-r_rim, 0) -> (+r_rim, 0).
        let r_rim = 2.35_f32.next_up();
        let pq_180 = PathQuery {
            area_mask: u32::MAX,
            max_vertical_snap: 2.0,
            max_expansions: 256,
            agent_radius: 0.35,
            obstacles: std::slice::from_ref(&obs_center),
        };
        let r180 = find_path(&quad_mesh, p(-r_rim, 0.0), p(r_rim, 0.0), &pq_180).unwrap();
        assert_eq!(r180.status, PathStatus::Complete);
        for seg in r180.waypoints.windows(2) {
            assert!(
                obs_center
                    .blocked_interval_on_segment(seg[0], seg[1], 0.35)
                    .is_none()
            );
        }

        // 3b. Wall-blocked short side forcing >180-deg and >270-deg long-way wrap around cylinder.
        //     Inflated wall covers X in [-0.05, 1.25], Z in [1.85, 8.55], sealing the north lane
        //     against the cylinder (`z = sqrt(2.35^2 - 0.6^2) ≈ 2.27 > 1.85`) while leaving
        //     start/goal outside.
        let wall_north = ObstacleFootprint::from_pose(
            Vec3::new(0.6, 0.0, 5.2),
            scrim_core::glam::Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.3, 1.5, 3.0),
            true,
        );
        let obs_pair = [obs_center, wall_north];
        let pq_wrap = PathQuery {
            area_mask: u32::MAX,
            max_vertical_snap: 2.0,
            max_expansions: 256,
            agent_radius: 0.35,
            obstacles: &obs_pair,
        };
        // >180 deg wrap: north shoulder (-0.15, 2.38) -> (9.0, 0.0) with north passage sealed.
        assert!(
            obs_pair
                .iter()
                .all(|o| o.push_out_xz(p(-0.15, 2.38), 0.35).is_none())
        );
        let r_wrap180 = find_path(&quad_mesh, p(-0.15, 2.38), p(9.0, 0.0), &pq_wrap).unwrap();
        assert_eq!(r_wrap180.status, PathStatus::Complete);
        assert!(
            r_wrap180.waypoints.iter().any(|w| w.z < -2.35),
            "expected south wrap-around when north passage is sealed, got {:?}",
            r_wrap180.waypoints
        );
        // >270 deg wrap: both endpoints on north rim straddling the north sealing wall.
        assert!(
            obs_pair
                .iter()
                .all(|o| o.push_out_xz(p(-0.8, 2.25), 0.35).is_none())
        );
        assert!(
            obs_pair
                .iter()
                .all(|o| o.push_out_xz(p(1.6, 1.80), 0.35).is_none())
        );
        let r_wrap270 = find_path(&quad_mesh, p(-0.8, 2.25), p(1.6, 1.80), &pq_wrap).unwrap();
        assert_eq!(r_wrap270.status, PathStatus::Complete);
        assert!(
            r_wrap270.waypoints.iter().any(|w| w.z < -2.35),
            "expected >270 deg south wrap-around, got {:?}",
            r_wrap270.waypoints
        );
        for res in [&r_wrap180, &r_wrap270] {
            for seg in res.waypoints.windows(2) {
                for o in &obs_pair {
                    assert!(
                        o.blocked_interval_on_segment(seg[0], seg[1], 0.35)
                            .is_none()
                    );
                }
            }
        }

        // 3c. Large-coordinate exact grazing rim (world_scale ~ 10_000 m).
        let base_x = 10_000.0_f32;
        let base_z = -10_000.0_f32;
        let big_mesh = NavMesh::from_polys(
            vec![
                p(base_x - 12.0, base_z - 8.0),
                p(base_x - 12.0, base_z + 8.0),
                p(base_x + 12.0, base_z + 8.0),
                p(base_x + 12.0, base_z - 8.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let big_obs = ObstacleFootprint::from_pose(
            p(base_x, base_z),
            scrim_core::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(2.0, 1.5, 2.0),
            true,
        );
        let pq_big = PathQuery {
            area_mask: u32::MAX,
            max_vertical_snap: 2.0,
            max_expansions: 256,
            agent_radius: 0.35,
            obstacles: std::slice::from_ref(&big_obs),
        };
        let mut big_z = base_z + 2.35;
        while big_obs.push_out_xz(p(base_x, big_z), 0.35).is_some() {
            big_z = big_z.next_up();
        }
        let big_start = p(base_x, big_z);
        let big_goal = p(base_x + 9.0, base_z);
        let r_big = find_path(&big_mesh, big_start, big_goal, &pq_big).unwrap();
        assert_eq!(r_big.status, PathStatus::Complete);
        assert!(r_big.waypoints.len() >= 2);
        assert!(r_big.waypoints[1].x > big_start.x);
        for seg in r_big.waypoints.windows(2) {
            assert!(
                big_obs
                    .blocked_interval_on_segment(seg[0], seg[1], 0.35)
                    .is_none()
            );
        }

        // 3d. Dynamic obstacle shift mid-route still triggers clean replanning to Arrived.
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(quad_mesh.clone());
        let o = s.world.spawn();
        s.world.insert(o, Transform::from_translation(Vec3::ZERO));
        s.world.insert(o, NavObstacle::cylinder(2.0, 1.5));
        let e = s.world.spawn();
        let mut a = NavAgent::new(0.35, 4.0).with_target(p(9.0, 0.0));
        a.max_accel = 8.0;
        a.repath_interval = 2.0;
        s.world.insert(e, Transform::from_translation(p(-9.0, 0.0)));
        s.world.insert(e, a);
        s.steps(45).unwrap();
        // Shift cylinder into the agent's northern lane: must replan cleanly and arrive.
        s.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(o)
            .unwrap()
            .translation = p(3.0, 2.2);
        s.steps(220).unwrap();
        assert_eq!(
            s.world
                .try_column::<NavAgent>()
                .unwrap()
                .get(e)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
        let no_ov = run_assertion(&app, "nav::no_overlap", &s, json!({ "max": 0.001 })).unwrap();
        assert!(
            no_ov["pass"].as_bool().unwrap(),
            "expected no overlap: {no_ov}"
        );
    }
}

#[test]
fn issue_311_pinched_corner_with_dead_end_spur_never_cuts_off_route() {
    let verts = [
        (0.0, 0.0),
        (0.0, 6.0),
        (6.0, 6.0),
        (6.0, 0.0),
        (12.0, 6.0),
        (12.0, 0.0),
        (6.0, -6.0),
        (12.0, -6.0),
        (1.0, -5.0),
        (5.0, -5.0),
    ]
    .map(|(x, z)| Vec3::new(x, 0.0, z))
    .to_vec();

    // 1. Exact Issue #311 reproduction: spur/no-spur × periodic/disabled replanning,
    //    plus rotated vertex winding on Poly 1 (`[5, 3, 2, 4]`, putting the spur edge
    //    before the corridor portal) and spur placed at polygon index 0.
    let configs: [(&str, Vec<Vec<u32>>, bool); 6] = [
        (
            "exact_spur_periodic",
            vec![
                vec![0, 1, 2, 3],
                vec![3, 2, 4, 5],
                vec![8, 0, 3, 9],
                vec![6, 3, 5, 7],
            ],
            true,
        ),
        (
            "exact_spur_no_repath",
            vec![
                vec![0, 1, 2, 3],
                vec![3, 2, 4, 5],
                vec![8, 0, 3, 9],
                vec![6, 3, 5, 7],
            ],
            false,
        ),
        (
            "no_spur_periodic",
            vec![vec![0, 1, 2, 3], vec![3, 2, 4, 5], vec![8, 0, 3, 9]],
            true,
        ),
        (
            "rotated_poly1_spur_first_edge_no_repath",
            vec![
                vec![0, 1, 2, 3],
                vec![5, 3, 2, 4],
                vec![8, 0, 3, 9],
                vec![6, 3, 5, 7],
            ],
            false,
        ),
        (
            "spur_at_poly_index_0_periodic",
            vec![
                vec![6, 3, 5, 7],
                vec![0, 1, 2, 3],
                vec![3, 2, 4, 5],
                vec![8, 0, 3, 9],
            ],
            true,
        ),
        (
            "spur_at_poly_index_0_no_repath",
            vec![
                vec![6, 3, 5, 7],
                vec![0, 1, 2, 3],
                vec![3, 2, 4, 5],
                vec![8, 0, 3, 9],
            ],
            false,
        ),
    ];

    let from = Vec3::new(9.0, 0.0, 0.04);
    let to = Vec3::new(4.5, 0.0, -4.0);
    for (label, cells, periodic) in configs {
        let polys: Vec<PolyInput> = cells.into_iter().map(PolyInput::new).collect();
        let mesh = NavMesh::from_polys(verts.clone(), &polys).expect(label);
        let path = find_path(
            &mesh,
            from,
            to,
            &PathQuery {
                agent_radius: 0.32,
                ..Default::default()
            },
        )
        .expect(label);
        assert_eq!(path.status, PathStatus::Complete, "{label}");
        assert_eq!(path.waypoints.len(), 3, "{label}: {:?}", path.waypoints);

        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(from));
        let mut a = NavAgent::new(0.32, 1.0).with_target(to);
        if !periodic {
            a.repath_interval = 0.0;
        }
        sim.world.insert(e, a);

        let mut arrived_tick = None;
        for tick in 1..=360 {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            // Must NEVER enter the lower-right dead-end spur (`x > 6.0 && z < 0.0`).
            assert!(
                !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                "{label} tick {tick}: agent leaked into dead-end spur at {pos:?}"
            );
            let status = sim.world.column::<NavAgent>().get(e).unwrap().status;
            if status == NavAgentStatus::Arrived {
                arrived_tick = Some(tick);
                break;
            }
        }
        let tick = arrived_tick.unwrap_or_else(|| {
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            let ag_col = sim.world.column::<NavAgent>();
            let ag = ag_col.get(e).unwrap();
            panic!(
                "{label}: failed to arrive within 360 ticks (status={:?}, pos={pos:?}, wp={})",
                ag.status, ag.waypoint_index
            );
        });
        assert!(tick <= 360, "{label}: arrived too late at tick {tick}");
        let final_pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        let dx = final_pos.x - to.x;
        let dz = final_pos.z - to.z;
        assert!(
            (dx * dx + dz * dz).sqrt() <= 0.25,
            "{label}: final pos {final_pos:?} far from goal {to:?}"
        );
    }

    // 2. Mirrored geometry (opposite turn handedness), low-acceleration (`max_accel = 0.4`),
    //    and high-speed (`max_speed = 12.0`, `step_len = 0.4 > pass_dist = 0.208`) variants.
    let spur_mesh = NavMesh::from_polys(
        verts.clone(),
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![5, 3, 2, 4]),
            PolyInput::new(vec![8, 0, 3, 9]),
            PolyInput::new(vec![6, 3, 5, 7]),
        ],
    )
    .unwrap();
    let mirrored_verts: Vec<Vec3> = verts.iter().map(|v| Vec3::new(-v.x, v.y, v.z)).collect();
    let mirrored_mesh = NavMesh::from_polys(
        mirrored_verts,
        &[
            PolyInput::new(vec![3, 2, 1, 0]),
            PolyInput::new(vec![4, 2, 3, 5]),
            PolyInput::new(vec![9, 3, 0, 8]),
            PolyInput::new(vec![7, 5, 3, 6]),
        ],
    )
    .unwrap();

    for (label, mesh, start, goal, max_speed, max_accel, periodic, max_ticks, check_spur) in [
        (
            "mirrored_no_repath",
            &mirrored_mesh,
            Vec3::new(-9.0, 0.0, 0.04),
            Vec3::new(-4.5, 0.0, -4.0),
            1.0_f32,
            8.0_f32,
            false,
            360_u32,
            true,
        ),
        (
            "low_accel_no_repath",
            &spur_mesh,
            from,
            to,
            1.0,
            0.4,
            false,
            420,
            false,
        ),
        (
            "high_speed_no_repath",
            &spur_mesh,
            from,
            to,
            12.0,
            24.0,
            false,
            180,
            false,
        ),
        (
            "high_speed_periodic",
            &spur_mesh,
            from,
            to,
            12.0,
            24.0,
            true,
            180,
            false,
        ),
        (
            "reverse_direction_no_repath",
            &spur_mesh,
            to,
            from,
            1.0,
            8.0,
            false,
            360,
            false,
        ),
    ] {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(start));
        let mut a = NavAgent::new(0.32, max_speed).with_target(goal);
        a.max_accel = max_accel;
        if !periodic {
            a.repath_interval = 0.0;
        }
        sim.world.insert(e, a);
        let mut arrived = false;
        for tick in 1..=max_ticks {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            if check_spur {
                assert!(
                    !(pos.x < -6.0 - 1e-4 && pos.z < -1e-4),
                    "{label} tick {tick}: leaked into mirrored spur at {pos:?}"
                );
            } else {
                assert!(
                    !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                    "{label} tick {tick}: leaked into spur at {pos:?}"
                );
            }
            if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived = true;
                break;
            }
        }
        assert!(
            arrived,
            "{label}: failed to arrive within {max_ticks} ticks"
        );
    }

    // 3. Narrow-slit (0.04 m wide) pinched corner + dead-end spur: offset ladder shrinks below
    //    slit width cleanly and completes without trapping.
    let slit_verts = [
        (5.96, 0.0),  // 0
        (5.96, 0.04), // 1
        (6.0, 0.04),  // 2
        (6.0, 0.0),   // 3 (pinched vertex)
        (10.0, 0.04), // 4
        (10.0, 0.0),  // 5
        (6.0, -4.0),  // 6 (spur bottom-left)
        (10.0, -4.0), // 7 (spur bottom-right)
        (5.92, -4.0), // 8 (goal lane bottom-left)
        (5.99, -4.0), // 9 (goal lane bottom-right, separated from spur x=6)
    ]
    .map(|(x, z)| Vec3::new(x, 0.0, z))
    .to_vec();
    let slit_mesh = NavMesh::from_polys(
        slit_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![5, 3, 2, 4]),
            PolyInput::new(vec![8, 0, 3, 9]),
            PolyInput::new(vec![6, 3, 5, 7]),
        ],
    )
    .unwrap();
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(slit_mesh);
    let e = sim.world.spawn();
    sim.world
        .insert(e, Transform::from_translation(Vec3::new(8.0, 0.0, 0.02)));
    let mut a = NavAgent::new(0.32, 1.0).with_target(Vec3::new(5.96, 0.0, -2.5));
    a.repath_interval = 0.0;
    sim.world.insert(e, a);
    let mut slit_arrived = false;
    for tick in 1..=360 {
        sim.step().unwrap();
        let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
            "slit tick {tick}: leaked into dead-end spur at {pos:?}"
        );
        if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
            slit_arrived = true;
            break;
        }
    }
    assert!(slit_arrived, "narrow-slit agent failed to arrive");

    // 4. Tight hairpin reversal around a thin wall tip at `(6, 0)` separating upper lane
    //    `z in [0, 2]` and lower lane `z in [-2, -0.05]`: agent must round `x < 6.0` cleanly
    //    through the west turnaround room instead of pinning against the wall tip.
    let hairpin_verts = [
        (0.0, -2.0),   // 0
        (0.0, 2.0),    // 1
        (6.0, 2.0),    // 2
        (6.0, 0.0),    // 3 (pinched tip)
        (6.0, -2.0),   // 4
        (10.0, 2.0),   // 5
        (10.0, 0.0),   // 6 (upper lane bottom-right)
        (10.0, -0.05), // 7 (lower lane top-right, disjoint from upper lane along z=0)
        (10.0, -2.0),  // 8
    ]
    .map(|(x, z)| Vec3::new(x, 0.0, z))
    .to_vec();
    let hairpin_mesh = NavMesh::from_polys(
        hairpin_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3, 4]), // west turnaround room
            PolyInput::new(vec![3, 2, 5, 6]),    // upper east lane
            PolyInput::new(vec![4, 3, 7, 8]), // lower east lane (shares only vertex 3 with upper)
        ],
    )
    .unwrap();
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(hairpin_mesh);
    let e = sim.world.spawn();
    sim.world
        .insert(e, Transform::from_translation(Vec3::new(9.0, 0.0, 0.12)));
    let mut a = NavAgent::new(0.32, 2.0).with_target(Vec3::new(9.0, 0.0, -0.35));
    a.repath_interval = 0.0;
    sim.world.insert(e, a);
    let mut hairpin_arrived = false;
    let mut min_hairpin_x = f32::INFINITY;
    for _ in 1..=360 {
        sim.step().unwrap();
        let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        if pos.x < min_hairpin_x {
            min_hairpin_x = pos.x;
        }
        if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
            hairpin_arrived = true;
            break;
        }
    }
    assert!(hairpin_arrived, "hairpin agent failed to arrive");
    assert!(
        min_hairpin_x < 6.0,
        "hairpin agent should round west of wall tip x=6.0, min_x={min_hairpin_x}"
    );

    // 5. Dynamic blocking obstacle sitting beside a pinched corner: agent must clear both the
    //    obstacle (`>= 0.35 + 0.32 = 0.67 m`) and the dead-end spur and arrive cleanly.
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(spur_mesh.clone());
    let obs_pos = Vec3::new(5.2, 0.0, -1.2);
    let obs = sim.world.spawn();
    sim.world.insert(obs, Transform::from_translation(obs_pos));
    sim.world.insert(obs, NavObstacle::cylinder(0.35, 2.0));
    let e = sim.world.spawn();
    sim.world.insert(e, Transform::from_translation(from));
    let a = NavAgent::new(0.32, 1.5).with_target(to);
    sim.world.insert(e, a);
    let mut obs_arrived = false;
    for tick in 1..=360 {
        sim.step().unwrap();
        let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
            "dynamic-obs tick {tick}: leaked into dead-end spur at {pos:?}"
        );
        let odx = pos.x - obs_pos.x;
        let odz = pos.z - obs_pos.z;
        let obs_dist = (odx * odx + odz * odz).sqrt();
        assert!(
            obs_dist >= 0.67 - 1e-3,
            "dynamic-obs tick {tick}: penetrated obstacle clearance ({obs_dist} < 0.67) at {pos:?}"
        );
        if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
            obs_arrived = true;
            break;
        }
    }
    assert!(
        obs_arrived,
        "dynamic-obstacle corner agent failed to arrive"
    );

    // 6. Agent starting directly on the shared pinched vertex `(6, 0)` when the dead-end spur
    //    is polygon index 0 (lowest index returned by `nearest_point`).
    let spur_first_mesh = NavMesh::from_polys(
        verts.clone(),
        &[
            PolyInput::new(vec![6, 3, 5, 7]), // poly 0 = dead-end spur
            PolyInput::new(vec![0, 1, 2, 3]), // poly 1 = corner box
            PolyInput::new(vec![5, 3, 2, 4]), // poly 2 = incoming lane
            PolyInput::new(vec![8, 0, 3, 9]), // poly 3 = goal lane
        ],
    )
    .unwrap();
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(spur_first_mesh.clone());
    let e = sim.world.spawn();
    sim.world
        .insert(e, Transform::from_translation(Vec3::new(6.0, 0.0, 0.0)));
    let mut a = NavAgent::new(0.32, 1.0).with_target(to);
    a.repath_interval = 0.0;
    sim.world.insert(e, a);
    let mut vertex_spawn_arrived = false;
    for tick in 1..=360 {
        sim.step().unwrap();
        let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
            "vertex-spawn tick {tick}: leaked into dead-end spur at {pos:?}"
        );
        if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
            vertex_spawn_arrived = true;
            break;
        }
    }
    assert!(
        vertex_spawn_arrived,
        "agent starting directly on pinched vertex failed to arrive"
    );

    // 7. Multi-deck overpass end-to-end climb with large `max_vertical_snap = 3.0`: verifies
    //    the agent climbs the west ramp to `y = 2.0` (direct `check_end_deck` rejection is
    //    covered non-vacuously by `segment_walkable_deck_riser_and_corner_filter_unit_invariants`).
    let deck_verts = vec![
        Vec3::new(0.0, 0.0, 0.0), // 0
        Vec3::new(0.0, 0.0, 2.0), // 1
        Vec3::new(2.0, 0.0, 2.0), // 2
        Vec3::new(6.0, 0.0, 2.0), // 3
        Vec3::new(6.0, 0.0, 0.0), // 4
        Vec3::new(0.0, 2.0, 6.0), // 5
        Vec3::new(2.0, 2.0, 6.0), // 6
        Vec3::new(0.0, 2.0, 8.0), // 7
        Vec3::new(6.0, 2.0, 8.0), // 8
        Vec3::new(6.0, 2.0, 6.0), // 9
        Vec3::new(4.0, 2.0, 6.0), // 10
        Vec3::new(6.0, 2.0, 0.0), // 11
        Vec3::new(4.0, 2.0, 0.0), // 12
    ];
    let deck_mesh = NavMesh::from_polys(
        deck_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3, 4]),     // lower deck y = 0
            PolyInput::new(vec![1, 5, 6, 2]),        // ramp y: 0 -> 2
            PolyInput::new(vec![5, 7, 8, 9, 10, 6]), // upper bridge y = 2
            PolyInput::new(vec![12, 10, 9, 11]),     // upper east deck y = 2 above lower deck
        ],
    )
    .unwrap();
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world
        .try_resource_mut::<NavConfig>()
        .unwrap()
        .max_vertical_snap = 3.0;
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(deck_mesh);
    let e = sim.world.spawn();
    sim.world
        .insert(e, Transform::from_translation(Vec3::new(5.0, 0.0, 1.0)));
    let mut a = NavAgent::new(0.32, 3.0).with_target(Vec3::new(5.0, 2.0, 1.0));
    a.repath_interval = 0.0;
    sim.world.insert(e, a);
    let mut deck_arrived = false;
    let mut min_deck_x = f32::INFINITY;
    for _ in 1..=360 {
        sim.step().unwrap();
        let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        if pos.x < min_deck_x {
            min_deck_x = pos.x;
        }
        if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
            deck_arrived = true;
            break;
        }
    }
    assert!(deck_arrived, "multi-deck overpass agent failed to arrive");
    assert!(
        min_deck_x <= 2.1,
        "multi-deck agent must traverse west ramp, min_x={min_deck_x}"
    );
    let deck_pos = sim.world.column::<Transform>().get(e).unwrap().translation;
    assert!(
        (deck_pos.y - 2.0).abs() <= 0.1,
        "multi-deck agent arrived on wrong deck: {deck_pos:?}"
    );

    // 8. S-bend with two consecutive pinched dead-end spurs (east spur 1 at `(6, 0)` and south
    //    spur 2 at `(4, -6)`): agent must round both pinched corners cleanly without entering
    //    either dead-end spur.
    let sbend_verts = [
        (0.0, 0.0),    // 0
        (0.0, 4.0),    // 1
        (6.0, 4.0),    // 2
        (6.0, 0.0),    // 3 (pinch 1)
        (10.0, 4.0),   // 4
        (10.0, 0.0),   // 5
        (6.0, -4.0),   // 6 (spur 1 bottom-left)
        (10.0, -4.0),  // 7 (spur 1 bottom-right)
        (0.0, -6.0),   // 8 (lane bottom-left)
        (4.0, -6.0),   // 9 (pinch 2)
        (5.5, -6.0),   // 10 (lane bottom-right, disjoint from spur 1)
        (0.0, -10.0),  // 11 (spur 2 bottom-left)
        (4.0, -10.0),  // 12 (spur 2 bottom-right)
        (4.1, -10.0),  // 13 (exit bottom-left, disjoint from spur 2 along x=4)
        (10.0, -10.0), // 14 (exit bottom-right)
        (10.0, -6.0),  // 15 (exit top-right)
    ]
    .map(|(x, z)| Vec3::new(x, 0.0, z))
    .to_vec();
    let sbend_mesh = NavMesh::from_polys(
        sbend_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3]),        // corner 1
            PolyInput::new(vec![5, 3, 2, 4]),        // incoming east
            PolyInput::new(vec![8, 0, 3, 10, 9]),    // middle south lane
            PolyInput::new(vec![6, 3, 5, 7]),        // dead-end spur 1
            PolyInput::new(vec![11, 8, 9, 12]),      // dead-end spur 2
            PolyInput::new(vec![13, 9, 10, 15, 14]), // exit east lane
        ],
    )
    .unwrap();
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(sbend_mesh);
    let e = sim.world.spawn();
    sim.world
        .insert(e, Transform::from_translation(Vec3::new(9.0, 0.0, 0.05)));
    let mut a = NavAgent::new(0.32, 2.0).with_target(Vec3::new(9.0, 0.0, -8.0));
    a.repath_interval = 0.0;
    sim.world.insert(e, a);
    let mut sbend_arrived = false;
    for tick in 1..=450 {
        sim.step().unwrap();
        let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4 && pos.z > -5.5),
            "s-bend tick {tick}: leaked into spur 1 at {pos:?}"
        );
        assert!(
            !(pos.x < 4.0 - 1e-4 && pos.z < -6.0 - 1e-4),
            "s-bend tick {tick}: leaked into spur 2 at {pos:?}"
        );
        if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
            sbend_arrived = true;
            break;
        }
    }
    assert!(
        sbend_arrived,
        "s-bend double-pinched agent failed to arrive"
    );

    // 9. Mid-corner snapshot/restore parity at tick 85 (exact Issue #311 cut tick):
    //    asserts the agent is genuinely mid-corner at tick 85 and proves zero hidden state.
    let app = nav_app(30);
    let mut full = default_sim(&app);
    full.world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(spur_mesh.clone());
    let ef = full.world.spawn();
    full.world.insert(ef, Transform::from_translation(from));
    let mut af = NavAgent::new(0.32, 1.0).with_target(to);
    af.repath_interval = 0.0;
    full.world.insert(ef, af);
    full.steps(260).unwrap();
    let full_hash = full.state_hash().unwrap();
    assert_eq!(
        full.world.column::<NavAgent>().get(ef).unwrap().status,
        NavAgentStatus::Arrived
    );

    let mut split = default_sim(&app);
    split
        .world
        .try_opaque_mut::<NavMesh>()
        .unwrap()
        .replace(spur_mesh.clone());
    let es = split.world.spawn();
    split.world.insert(es, Transform::from_translation(from));
    let mut as_ = NavAgent::new(0.32, 1.0).with_target(to);
    as_.repath_interval = 0.0;
    split.world.insert(es, as_);
    split.steps(85).unwrap();
    {
        let mid_pos = split
            .world
            .column::<Transform>()
            .get(es)
            .unwrap()
            .translation;
        let ag_col = split.world.column::<NavAgent>();
        let mid_ag = ag_col.get(es).unwrap();
        let cdx = mid_pos.x - 6.0;
        let cdz = mid_pos.z;
        assert_eq!(mid_ag.status, NavAgentStatus::Moving);
        assert_eq!(mid_ag.waypoint_index, 1);
        assert!(
            (cdx * cdx + cdz * cdz).sqrt() <= 0.5,
            "tick 85 must be mid-corner near (6, 0), got {mid_pos:?}"
        );
    }
    let snap = split.try_snapshot().unwrap();
    let mut restored = default_sim(&app);
    restored.restore(&snap).unwrap();
    restored.steps(175).unwrap();
    assert_eq!(
        restored.state_hash().unwrap(),
        full_hash,
        "mid-corner tick-85 snapshot/restore diverged from uninterrupted run"
    );

    // 10. Short 2-waypoint routes starting directly on pinched vertex `(6, 0)` where
    //     `dist(from, target) <= pass_dist` (regression for P0-1): must depart cleanly via
    //     the open corridor instead of sliding south into the dead-end spur.
    for (label, radius, arr_tol, target, repath) in [
        (
            "short_pinched_r08_no_repath",
            0.8_f32,
            0.25_f32,
            Vec3::new(5.7, 0.0, -0.35),
            0.0_f32,
        ),
        (
            "short_pinched_r08_periodic",
            0.8_f32,
            0.25_f32,
            Vec3::new(5.7, 0.0, -0.35),
            0.5_f32,
        ),
        (
            "short_pinched_r04_no_repath",
            0.4_f32,
            0.05_f32,
            Vec3::new(5.8, 0.0, -0.15),
            0.0_f32,
        ),
        (
            "short_pinched_r04_periodic",
            0.4_f32,
            0.05_f32,
            Vec3::new(5.8, 0.0, -0.15),
            0.5_f32,
        ),
    ] {
        let start_v = Vec3::new(6.0, 0.0, 0.0);
        let pass_dist = scrim_math::dmath::max(radius * 0.65, 0.15);
        let dx_t = target.x - start_v.x;
        let dz_t = target.z - start_v.z;
        assert!(
            (dx_t * dx_t + dz_t * dz_t).sqrt() <= pass_dist,
            "{label}: target must lie within pass_dist={pass_dist}"
        );
        let pr = find_path(&spur_first_mesh, start_v, target, &PathQuery::default()).unwrap();
        assert_eq!(pr.status, PathStatus::Complete);
        assert_eq!(
            pr.waypoints.len(),
            2,
            "{label}: expected 2-waypoint short pinched route, got {:?}",
            pr.waypoints
        );
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(spur_first_mesh.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(start_v));
        let mut a = NavAgent::new(radius, 1.0)
            .with_target(target)
            .with_arrival_tolerance(arr_tol);
        a.repath_interval = repath;
        sim.world.insert(e, a);
        let mut arrived = false;
        for tick in 1..=240 {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            assert!(
                !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                "{label} tick {tick}: leaked into dead-end spur at {pos:?}"
            );
            if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived = true;
                break;
            }
        }
        assert!(arrived, "{label}: failed to arrive within 240 ticks");
    }

    // 11. Large-coordinate (`±MAX_NAV_COORD` / `100_000 m`) blocked corner with no clearance
    //     target (`find_corner_clearance_target == None`, `max_accel = 0.1` & `1.0` at 60 Hz):
    //     verifies `braking_approach_speed`'s ULP progress floor prevents permanent freeze.
    let far_origin = Vec3::new(99_985.0, 0.0, 99_985.0);
    let far_verts: Vec<Vec3> = verts.iter().map(|&v| v + far_origin).collect();
    let far_mesh = NavMesh::from_polys(
        far_verts,
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![5, 3, 2, 4]),
            PolyInput::new(vec![8, 0, 3, 9]),
            PolyInput::new(vec![6, 3, 5, 7]),
        ],
    )
    .unwrap();
    let far_wp = Vec3::new(6.0, 0.0, 0.0) + far_origin;
    let far_goal = to + far_origin;
    let two_ulps = 2.0 * (far_wp.x - far_wp.x.next_down());
    // Both offsets lie strictly outside `fallback_r = far_wp.x * 2 * f32::EPSILON ≈ 0.02384 m`
    // while per-axis `(brake / 60) * max(|dir.x|, |dir.z|) < 0.5 ULP` (`0.00390625 m`) so
    // deleting `min_progress_speed` stalls.
    for (accel, start_offset) in [
        (0.1_f32, Vec3::new(4.0 * two_ulps, 0.0, 0.0)),
        (1.0_f32, Vec3::new(2.0 * two_ulps, 0.0, 2.0 * two_ulps)),
    ] {
        let app = nav_app(60);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(far_mesh.clone());
        // Place a blocking obstacle covering `far_goal` so `find_corner_clearance_target` returns
        // `None` and the agent MUST brake onto `far_wp` and cross `fallback_r` to advance.
        let obs = sim.world.spawn();
        sim.world.insert(obs, Transform::from_translation(far_goal));
        sim.world.insert(obs, NavObstacle::cylinder(0.4, 2.0));
        let e = sim.world.spawn();
        let start_p = far_wp + start_offset;
        sim.world.insert(e, Transform::from_translation(start_p));
        let mut a = NavAgent::new(0.32, 5.0).with_target(far_goal);
        a.max_accel = accel;
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        // Step once so `e` records the current `cached_mesh_version` & `cached_obstacle_hash`,
        // then inject the pre-routed 3-waypoint path so Step 3c exercises large-coord blocked
        // braking directly with `find_corner_clearance_target == None`.
        sim.step().unwrap();
        {
            let mut ag_col = sim.world.column_mut::<NavAgent>();
            let mut ag = ag_col.get_mut(e).unwrap();
            ag.path = vec![from + far_origin, far_wp, far_goal];
            ag.waypoint_index = 1;
            ag.status = NavAgentStatus::Moving;
            ag.velocity = Vec3::ZERO;
        }
        sim.world
            .column_mut::<Transform>()
            .get_mut(e)
            .unwrap()
            .translation = start_p;
        let mut moved_before_advance = false;
        let mut advanced = false;
        for tick in 1..=350 {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            let wp_idx = sim
                .world
                .column::<NavAgent>()
                .get(e)
                .unwrap()
                .waypoint_index;
            if tick == 1 {
                assert_eq!(
                    wp_idx, 1,
                    "accel={accel}: start_p must lie outside fallback_r (non-vacuity proof)"
                );
            }
            if wp_idx >= 2 {
                advanced = true;
                break;
            }
            if pos != start_p {
                moved_before_advance = true;
            }
        }
        let end_pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        let ag_col = sim.world.column::<NavAgent>();
        let end_ag = ag_col.get(e).unwrap();
        assert!(
            moved_before_advance,
            "accel={accel}: agent must actually move under braking_approach_speed before advancing"
        );
        assert!(
            advanced,
            "large-coord blocked corner stalled for accel={accel} offset={start_offset:?}: pos={end_pos:?} vel={:?} status={:?} wp={} path={:?}",
            end_ag.velocity, end_ag.status, end_ag.waypoint_index, end_ag.path
        );
    }

    // 12. Mode & edge-case coverage: `dt == 0.0` pause, `snap_to_surface == false`,
    //     `integrate_transforms == false` (steering-only with surface corner guard),
    //     off-mesh frontier (`NavAgentStatus::Blocked`), true `PathStatus::Partial`
    //     (`max_astar_expansions` cap) rounding a pinched corner, and duplicate waypoints.
    {
        // (a) `integrate_transforms == false` with `snap_to_surface == true`: near `(6.2, 0.02)`,
        //     `step_nav` must compute velocity aimed into the open corridor (`z > 0`), NOT south
        //     into the dead-end spur (`z < 0`).
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .integrate_transforms = false;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(spur_mesh.clone());
        let e = sim.world.spawn();
        let near_corner = Vec3::new(6.18, 0.0, 0.02);
        sim.world
            .insert(e, Transform::from_translation(near_corner));
        let mut a = NavAgent::new(0.32, 1.0).with_target(to);
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        sim.step().unwrap();
        let ag_col = sim.world.column::<NavAgent>();
        let ag = ag_col.get(e).unwrap();
        assert_eq!(
            ag.waypoint_index, 1,
            "steering-only with surface guard must hold corner waypoint before clearing spur"
        );
        assert!(
            ag.velocity.z > 0.0 && ag.velocity.x < 0.0,
            "steering-only corner guard should aim strictly northwest into open corridor, got {:?}",
            ag.velocity
        );
        assert_eq!(
            sim.world.column::<Transform>().get(e).unwrap().translation,
            near_corner
        );

        // (b) `snap_to_surface == false`: preserves un-snapped `pass_dist` waypoint advancement.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .snap_to_surface = false;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(spur_mesh.clone());
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(near_corner));
        let mut a = NavAgent::new(0.32, 1.0).with_target(to);
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(e)
                .unwrap()
                .waypoint_index,
            2,
            "snap_to_surface=false must preserve legacy pass_dist advancement"
        );

        // (c) Off-mesh frontier (`NavAgentStatus::Blocked`) rounding a pinched corner:
        //     off-mesh goal south of poly 2 yields `Blocked` with a frontier on poly 2's south
        //     boundary; agent still clears `(6, 0)` without entering the dead-end spur.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(spur_mesh.clone());
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(from));
        let mut a = NavAgent::new(0.32, 1.5).with_target(Vec3::new(3.0, 0.0, -9.0));
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        for tick in 1..=300 {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            assert!(
                !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                "off-mesh-blocked tick {tick}: leaked into dead-end spur at {pos:?}"
            );
        }
        let end_pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Blocked
        );
        assert!(
            end_pos.z < -4.5 && end_pos.x < 5.5,
            "off-mesh-blocked agent should reach poly 2 south frontier, got {end_pos:?}"
        );

        // (d) Consecutive duplicate waypoints `[from, (6, 0), (6, 0), to]` & `dt == 0.0` pause:
        //     pausing at `dt == 0` leaves state unchanged, and duplicate waypoints resolve cleanly.
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(spur_mesh);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(from));
        let mut a = NavAgent::new(0.32, 1.5).with_target(to);
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        sim.step().unwrap();
        {
            let mut ag_col = sim.world.column_mut::<NavAgent>();
            let mut ag = ag_col.get_mut(e).unwrap();
            ag.path = vec![from, Vec3::new(6.0, 0.0, 0.0), Vec3::new(6.0, 0.0, 0.0), to];
            ag.waypoint_index = 1;
            ag.status = NavAgentStatus::Moving;
        }
        sim.world.try_resource_mut::<Time>().unwrap().paused = true;
        let xf_before = sim.world.column::<Transform>().get(e).unwrap().clone();
        let ag_before = sim.world.column::<NavAgent>().get(e).unwrap().clone();
        assert_eq!(ag_before.path.len(), 4);
        sim.step().unwrap();
        assert_eq!(
            sim.world.column::<Transform>().get(e).unwrap().clone(),
            xf_before,
            "dt == 0.0 pause must leave pinched-corner agent Transform untouched"
        );
        assert_eq!(
            *sim.world.column::<NavAgent>().get(e).unwrap(),
            ag_before,
            "dt == 0.0 pause must leave pinched-corner NavAgent untouched"
        );
        sim.world.try_resource_mut::<Time>().unwrap().paused = false;
        let mut dup_arrived = false;
        for tick in 1..=320 {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            assert!(
                !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                "dup-wp tick {tick}: leaked into dead-end spur at {pos:?}"
            );
            if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                dup_arrived = true;
                break;
            }
        }
        assert!(dup_arrived, "duplicate-waypoint agent failed to arrive");

        // (e) True `PathStatus::Partial` via `max_astar_expansions` cap: extend a 20-tile
        //     corridor south of poly 2 so `max_astar_expansions = 16` exhausts A* beyond poly 2,
        //     producing a genuine `PathStatus::Partial` route with `NavAgentStatus::Blocked`
        //     that still rounds pinched corner `(6, 0)` without entering the dead-end spur.
        let mut ext_verts: Vec<Vec3> = verts.clone();
        let mut ext_polys = vec![
            PolyInput::new(vec![0, 1, 2, 3]), // 0: NW
            PolyInput::new(vec![5, 3, 2, 4]), // 1: NE
            PolyInput::new(vec![8, 0, 3, 9]), // 2: SW
            PolyInput::new(vec![6, 3, 5, 7]), // 3: SE dead-end spur
        ];
        // Chain 20 quad tiles heading south from edge `8=(1, -5)` .. `9=(5, -5)`.
        let mut prev_l = 8_u32;
        let mut prev_r = 9_u32;
        for step in 1..=20_u32 {
            let z = -5.0 - step as f32 * 2.0;
            let nl = ext_verts.len() as u32;
            ext_verts.push(Vec3::new(1.0, 0.0, z));
            let nr = ext_verts.len() as u32;
            ext_verts.push(Vec3::new(5.0, 0.0, z));
            ext_polys.push(PolyInput::new(vec![nl, prev_l, prev_r, nr]));
            prev_l = nl;
            prev_r = nr;
        }
        let partial_mesh = NavMesh::from_polys(ext_verts, &ext_polys).unwrap();
        let far_south_goal = Vec3::new(3.0, 0.0, -44.0);
        let partial_check = find_path(
            &partial_mesh,
            from,
            far_south_goal,
            &PathQuery {
                max_expansions: 16,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            partial_check.status,
            PathStatus::Partial,
            "expected genuine PathStatus::Partial under max_expansions=16"
        );
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_astar_expansions = 16;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(partial_mesh);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(from));
        let mut a = NavAgent::new(0.32, 2.0).with_target(far_south_goal);
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        for tick in 1..=450 {
            sim.step().unwrap();
            let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
            assert!(
                !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                "true-partial tick {tick}: leaked into dead-end spur at {pos:?}"
            );
        }
        let p_pos = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Blocked
        );
        assert!(
            p_pos.z < -10.0 && p_pos.x < 5.5,
            "true-partial Blocked agent must clear (6, 0) and reach deep south frontier, got {p_pos:?}"
        );
    }

    // 13. 3-waypoint Complete route starting directly on pinched shared vertex `(6, 0)` (with
    //     dead-end spur at poly index 0) where intermediate corner `wp = (5.8, -0.2)` lies inside
    //     `approach_dist` of `prev_wp = (6, 0)` (regression for `steer_wp == wp` departure guard):
    //     when the `wp` corner guard sets `blocked_corner = true` with no clearance target around
    //     `wp`, the `prev_wp` departure guard MUST still run and steer out through the open
    //     corridor without leaking into the dead-end spur.
    {
        let pinched3_verts = vec![
            Vec3::new(6.0, 0.0, -6.0),  // 0: spur SW
            Vec3::new(6.0, 0.0, 0.0),   // 1: shared pinched vertex
            Vec3::new(12.0, 0.0, 0.0),  // 2: spur NE / NE room SE
            Vec3::new(12.0, 0.0, -6.0), // 3: spur SE
            Vec3::new(0.0, 0.0, 0.0),   // 4: NW room SW
            Vec3::new(0.0, 0.0, 6.0),   // 5: NW room NW
            Vec3::new(6.0, 0.0, 6.0),   // 6: NW/NE top seam
            Vec3::new(12.0, 0.0, 6.0),  // 7: NE room NE
            Vec3::new(5.4, 0.0, -0.2),  // 8: SW trapezoid S-left
            Vec3::new(5.8, 0.0, -0.2),  // 9: SW trapezoid S-right (reflex corner wp)
            Vec3::new(5.4, 0.0, -4.0),  // 10: south lane SW
            Vec3::new(5.95, 0.0, -0.2), // 11: south lane NE
            Vec3::new(5.95, 0.0, -4.0), // 12: south lane SE
        ];
        let pinched3_mesh = NavMesh::from_polys(
            pinched3_verts,
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // 0: dead-end spur (lowest index)
                PolyInput::new(vec![4, 5, 6, 1]), // 1: NW room
                PolyInput::new(vec![2, 1, 6, 7]), // 2: NE room
                PolyInput::new(vec![8, 4, 1, 9]), // 3: SW trapezoid
                PolyInput::new(vec![10, 8, 9, 11, 12]), // 4: south lane (disjoint from spur)
            ],
        )
        .unwrap();
        let start_v = Vec3::new(6.0, 0.0, 0.0);
        let goal_v = Vec3::new(5.92, 0.0, -3.0);
        let pr = find_path(&pinched3_mesh, start_v, goal_v, &PathQuery::default()).unwrap();
        assert_eq!(pr.status, PathStatus::Complete);
        assert_eq!(
            pr.waypoints.len(),
            3,
            "expected 3-waypoint pinched-departure route, got {:?}",
            pr.waypoints
        );
        for (label, repath) in [
            ("pinched3_no_repath", 0.0_f32),
            ("pinched3_periodic", 0.5_f32),
        ] {
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(pinched3_mesh.clone());
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(start_v));
            let mut a = NavAgent::default().with_target(goal_v);
            a.repath_interval = repath;
            sim.world.insert(e, a);
            let mut arrived = false;
            for tick in 1..=240 {
                sim.step().unwrap();
                let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
                assert!(
                    !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                    "{label} tick {tick}: leaked into dead-end spur at {pos:?}"
                );
                if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived
                {
                    arrived = true;
                    break;
                }
            }
            assert!(
                arrived,
                "{label}: 3-waypoint pinched-vertex departure failed to arrive"
            );
        }
    }

    // 14. Sub-1 cm pinched-vertex departure (`d(prev_wp, wp) = 9.055 mm < 1 cm`, 0.5 mm doorway)
    //     AND deferred-replan stale path under `max_repaths_per_tick = 1` when an obstacle moves
    //     onto `next_wp`: verifies the coordinate-scaled deadlock fallback + `prev_dep` /
    //     `cached_prev_corner_target` / `wp_known_clear` guard never discards `prev_wp` or leaks
    //     into dead-end spur `poly 0`.
    {
        // (a) Counterexample A: 9.055 mm pinched departure through a 0.5 mm stepped-down doorway.
        let sub_cm_verts = vec![
            Vec3::new(6.0, 0.0, -6.0),      // 0: spur SW
            Vec3::new(6.0, 0.0, 0.0),       // 1: shared pinched vertex
            Vec3::new(12.0, 0.0, 0.0),      // 2: spur NE
            Vec3::new(12.0, 0.0, -6.0),     // 3: spur SE
            Vec3::new(0.0, 0.0, 0.0),       // 4: NW SW
            Vec3::new(0.0, 0.0, 6.0),       // 5: NW NW
            Vec3::new(6.0, 0.0, 6.0),       // 6: NW/NE top seam
            Vec3::new(12.0, 0.0, 6.0),      // 7: NE NE
            Vec3::new(5.980, 0.0, 0.0),     // 8: NW south split
            Vec3::new(5.999, 0.0, -0.009),  // 9: 0.5 mm doorway left (reflex corner wp)
            Vec3::new(5.9995, 0.0, -0.009), // 10: 0.5 mm doorway right
            Vec3::new(5.980, 0.0, -0.009),  // 11: poly 4 NW
            Vec3::new(5.980, 0.0, -0.020),  // 12: poly 4 SW
            Vec3::new(5.9995, 0.0, -0.020), // 13: poly 4 SE
        ];
        let sub_cm_mesh = NavMesh::from_polys(
            sub_cm_verts,
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // 0: dead-end spur (lowest index)
                PolyInput::new(vec![4, 5, 6, 1, 8]), // 1: NW room
                PolyInput::new(vec![2, 1, 6, 7]), // 2: NE room
                PolyInput::new(vec![9, 8, 1, 10]), // 3: tight 0.5 mm funnel throat
                PolyInput::new(vec![12, 11, 9, 10, 13]), // 4: south pocket
            ],
        )
        .unwrap();
        let start_a = Vec3::new(6.0, 0.0, 0.0);
        let goal_a = Vec3::new(5.981, 0.0, -0.015);
        let pr_a = find_path(&sub_cm_mesh, start_a, goal_a, &PathQuery::default()).unwrap();
        assert_eq!(pr_a.status, PathStatus::Complete);
        assert_eq!(
            pr_a.waypoints.len(),
            3,
            "expected 3-waypoint sub-1cm pinched route, got {:?}",
            pr_a.waypoints
        );
        for (label, repath) in [("sub_cm_no_repath", 0.0_f32), ("sub_cm_periodic", 0.5_f32)] {
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(sub_cm_mesh.clone());
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(start_a));
            let mut a = NavAgent::default()
                .with_target(goal_a)
                .with_arrival_tolerance(0.01);
            a.repath_interval = repath;
            sim.world.insert(e, a);
            let mut arrived = false;
            for tick in 1..=240 {
                sim.step().unwrap();
                let pos = sim.world.column::<Transform>().get(e).unwrap().translation;
                assert!(
                    !(pos.x > 6.0 + 1e-4 && pos.z < -1e-4),
                    "{label} tick {tick}: leaked into dead-end spur at {pos:?}"
                );
                if sim.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived
                {
                    arrived = true;
                    break;
                }
            }
            assert!(
                arrived,
                "{label}: sub-1cm pinched departure failed to arrive"
            );
        }

        // (b) Counterexample B: stale path under `max_repaths_per_tick = 1` when an obstacle
        //     moves onto `next_wp` while `d(prev_wp, wp) <= fallback_r` (at `~100_000 m` where
        //     `fallback_r ≈ 2.38 cm` > `d(start_b, wp_b) = 2.21 cm`, using full-size `spur_first_mesh`
        //     so all polygon edges stay well above ULP). The deferred agent MUST keep
        //     `waypoint_index == 1` via `prev_dep` / `cached_prev_corner_target` and depart
        //     cleanly without leaking into dead-end spur `poly 0`.
        let far_b = Vec3::new(99_985.0, 0.0, 99_985.0);
        let far_spur_verts: Vec<Vec3> = spur_first_mesh
            .vertices()
            .iter()
            .map(|&v| v + far_b)
            .collect();
        let far_spur_mesh = NavMesh::from_polys(
            far_spur_verts,
            &[
                PolyInput::new(vec![6, 3, 5, 7]), // 0: SE dead-end spur (lowest index)
                PolyInput::new(vec![0, 1, 2, 3]), // 1: NW
                PolyInput::new(vec![5, 3, 2, 4]), // 2: NE
                PolyInput::new(vec![8, 0, 3, 9]), // 3: SW
            ],
        )
        .unwrap();
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .max_repaths_per_tick = 1;
        sim.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(far_spur_mesh);
        // Spawn a lower-index decoy agent so it consumes the single repath slot on the obstacle
        // change tick, deferring the pinched-departure agent `e`.
        let decoy = sim.world.spawn();
        sim.world.insert(
            decoy,
            Transform::from_translation(Vec3::new(2.0, 0.0, 4.0) + far_b),
        );
        let mut da = NavAgent::new(0.32, 1.0).with_target(Vec3::new(10.0, 0.0, 4.0) + far_b);
        da.repath_interval = 0.0;
        sim.world.insert(decoy, da);

        let start_b = Vec3::new(6.0, 0.0, 0.0) + far_b;
        let step_2ulp = 2.0 * (start_b.x - start_b.x.next_down()); // 0.015625 m -> diag 0.0221 m <= fallback_r 0.0238 m
        let wp_b = Vec3::new(start_b.x - step_2ulp, 0.0, start_b.z - step_2ulp);
        let goal_b = Vec3::new(4.5, 0.0, -4.0) + far_b;
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(start_b));
        let mut a = NavAgent::default().with_target(goal_b);
        a.repath_interval = 0.0;
        sim.world.insert(e, a);
        // Initial sync ticks so both agents have cached paths and repath_cursor returns to 0.
        sim.step().unwrap();
        sim.step().unwrap();
        // Reset `e` onto the pinched vertex with its 3-waypoint path and spawn an obstacle right
        // on `goal_b` so `decoy` takes the sole repath slot while `e` runs Step 3c on a stale path.
        sim.world
            .column_mut::<Transform>()
            .get_mut(e)
            .unwrap()
            .translation = start_b;
        {
            let mut ag_col = sim.world.column_mut::<NavAgent>();
            let mut ag = ag_col.get_mut(e).unwrap();
            ag.path = vec![start_b, wp_b, goal_b];
            ag.waypoint_index = 1;
            ag.status = NavAgentStatus::Moving;
            ag.velocity = Vec3::ZERO;
        }
        let obs = sim.world.spawn();
        sim.world.insert(obs, Transform::from_translation(goal_b));
        sim.world.insert(obs, NavObstacle::cylinder(0.4, 2.0));
        // Step the deferred tick: `e` must keep its stale path (repath deferred by decoy), hold
        // `waypoint_index == 1`, and depart northwest into `poly 1` without leaking into `poly 0`.
        sim.step().unwrap();
        let pos_b = sim.world.column::<Transform>().get(e).unwrap().translation;
        let ag_col_b = sim.world.column::<NavAgent>();
        let ag_b = ag_col_b.get(e).unwrap();
        assert_eq!(
            ag_b.path,
            vec![start_b, wp_b, goal_b],
            "decoy must have consumed max_repaths_per_tick=1 so e ran on stale path"
        );
        assert_eq!(
            ag_b.waypoint_index, 1,
            "cached_prev_corner_target must hold waypoint_index=1 on deferred-replan pinched departure"
        );
        assert!(
            pos_b.x < start_b.x && pos_b.z > start_b.z,
            "deferred-replan pinched departure must step northwest into poly 1, got {pos_b:?} (start={start_b:?})"
        );
        assert!(
            !(pos_b.x > start_b.x + 1e-4 && pos_b.z < start_b.z - 1e-4),
            "deferred-replan pinched departure leaked into dead-end spur at {pos_b:?} (start={start_b:?})"
        );

        // (c) & (d) Multi-advance post-fallback departure guard (`cached_prev_corner_target` AND
        //     uncached `!wp_known_clear`): iteration 1 advances `waypoint_index` `1 -> 2` via
        //     deadlock fallback (`wp_known_clear = false`), then:
        //     - (c) `wp2 = pt(2.0, 1.0)` (`<= fallback_r`): iteration 2 populates
        //       `cached_prev_corner_target = Some(dep_pt)` before breaking;
        //     - (d) `wp2 = pt(4.0, 1.0)` (`> fallback_r`): iteration 2 breaks without populating
        //       `cached_prev_corner_target`, so post-loop `else if !wp_known_clear` runs
        //       `prev_dep([start_c, wp1, wp2])`.
        //     In both cases, the ray through `dep_pt` ties at `f32` vertex 2 `(-2u, 0.8u)` and
        //     picks portal `1-2` via `passable && !bpass`, driving northwest into `poly 1`.
        let origin_c = Vec3::new(99_991.0, 0.0, 10.0);
        let u = origin_c.x - origin_c.x.next_down(); // 0.0078125 m
        let pt = |ux: f32, uz: f32| Vec3::new(origin_c.x + ux * u, 0.0, origin_c.z + uz * u);
        let multi_adv_mesh = NavMesh::from_polys(
            vec![
                pt(-10.0, 0.2),  // 0: poly 0 SW
                pt(-10.0, 0.8),  // 1: portal W
                pt(-2.0, 0.8),   // 2: portal E (exact ULP)
                pt(0.0, 0.8),    // 3: poly 0 NE (exact ULP wall split)
                pt(0.0, 0.0),    // 4: poly 0 SE (`origin_c`)
                pt(-10.0, 10.0), // 5: poly 1 NW
                pt(60.0, 10.0),  // 6: poly 1 NE
                pt(60.0, 0.8),   // 7: poly 1 SE
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3, 4]), // 0: south pocket with portal 1-2 & wall 2-3
                PolyInput::new(vec![1, 5, 6, 7, 2]), // 1: north hall sharing portal 2-1
            ],
        )
        .unwrap();
        let wp0 = pt(-1.0, 128.0); // 1.0 m north of wp1 (> pass_dist)
        let wp1 = pt(-1.0, 0.0);
        let wp3 = pt(40.0, 1.0); // 0.3125 m east, well clear of wp2 (`>= 0.28 m >> r + obs_r`)
        let start_c = pt(0.0, -1.0); // snaps to `origin_c` on poly 0
        for (label, wp2) in [
            ("14c_cached_prev_corner", pt(2.0, 1.0)),
            ("14d_uncached_post_fallback", pt(4.0, 1.0)),
        ] {
            let app = nav_app(30);
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(multi_adv_mesh.clone());
            let obs_c = sim.world.spawn();
            sim.world.insert(obs_c, Transform::from_translation(wp3));
            sim.world.insert(obs_c, NavObstacle::cylinder(0.05, 2.0));
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(start_c));
            let mut a = NavAgent::new(0.05, 5.0).with_target(wp3);
            a.repath_interval = 0.0;
            sim.world.insert(e, a);
            // Sync cached mesh version & obstacle hash first.
            sim.step().unwrap();
            sim.world
                .column_mut::<Transform>()
                .get_mut(e)
                .unwrap()
                .translation = start_c;
            {
                let mut ag_col = sim.world.column_mut::<NavAgent>();
                let mut ag = ag_col.get_mut(e).unwrap();
                ag.path = vec![wp0, wp1, wp2, wp3];
                ag.waypoint_index = 1;
                ag.status = NavAgentStatus::Moving;
                ag.velocity = Vec3::ZERO;
            }
            sim.step().unwrap();
            let pos_c = sim.world.column::<Transform>().get(e).unwrap().translation;
            let ag_col_c = sim.world.column::<NavAgent>();
            let ag_c = ag_col_c.get(e).unwrap();
            assert_eq!(
                ag_c.waypoint_index, 2,
                "{label}: iteration 1 must advance 1->2 and hold at 2"
            );
            assert!(
                pos_c.x < origin_c.x && pos_c.z > origin_c.z,
                "{label}: post-loop steering must depart northwest through portal, got {pos_c:?} (origin={origin_c:?})"
            );
        }
    }
}

#[test]
fn issue_320_moving_obstacle_pushout_lands_clear_and_preserves_safety() {
    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let fp = |obs: &NavObstacle, center: Vec3, rot: Quat| {
        ObstacleFootprint::from_pose(center, rot, obs.kind, obs.half_extents, obs.blocks_path)
    };

    // 1. Exact Issue #320 repro + non-dyadic radii + negative/large `+X` coordinates
    //    (`x = ±99_990.0`), verifying non-vacuous initial overlap, exact clearance, tight 4-ULP
    //    overshoot bounds on flat surfaces, `max_agent_overlap == 0.0`, and `Arrived`.
    for (x, r, start_dx) in [
        (0.0_f32, 0.30_f32, 2.125_f32),
        (8.0, 0.30, 2.125),
        (0.0, 0.25, 2.125),
        (0.0, 0.10, 1.925),
        (0.0, 0.35, 2.125),
        (0.0, 0.70, 2.125),
        (-3.0, 0.30, 2.125),
        (99_990.0, 0.30, 2.125),
        (-99_990.0, 0.30, 2.125),
    ] {
        let mesh = NavMesh::from_polys(
            vec![
                p(x - 8.0, -6.0),
                p(x - 8.0, 6.0),
                p(x + 8.0, 6.0),
                p(x + 8.0, -6.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world
            .insert(a, Transform::from_translation(p(x + start_dx, 0.0)));
        s.world.insert(a, NavAgent::new(r, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 1.0);
        s.world
            .insert(b, Transform::from_translation(p(x - 1.0, 0.0)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();

        let obs_fp = fp(&obs, p(x, 0.0), Quat::IDENTITY);
        let before = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(before, r).is_some(),
            "x={x} r={r}: precondition failed — agent must overlap moved obstacle before push-out"
        );

        // Move only the cylinder so the idle agent is pushed out in 1 tick.
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = p(x, 0.0);
        s.step().unwrap();

        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, r).is_none(),
            "x={x} r={r}: push-out must land at a representable clear point, got after={after:?}"
        );
        // Overshoot bound: on a flat unobstructed axis-aligned push-out, `after.x` must lie
        // within `<= 4` ULPs past the exact inflated rim `x + 2.0 + r`.
        let exact_rim = (x as f64) + 2.0_f64 + (r as f64);
        let ulp = scrim_math::dmath::max_f64((after.x.next_up() - after.x).abs() as f64, 1e-7);
        let overshoot = (after.x as f64) - exact_rim;
        assert!(
            overshoot >= 0.0 && overshoot <= 4.0 * ulp,
            "x={x} r={r}: overshoot {overshoot:e} exceeded 4 ULPs ({:e})",
            4.0 * ulp
        );
        let max_ov = s
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap;
        assert_eq!(
            max_ov, 0.0,
            "x={x} r={r}: max_agent_overlap must be 0.0 after unobstructed push-out"
        );

        s.world
            .column_mut::<NavAgent>()
            .get_mut(a)
            .unwrap()
            .set_target(p(x + 6.0, 0.0));
        s.steps(600).unwrap();
        let end_status = s.world.column::<NavAgent>().get(a).unwrap().status;
        let end_pos = s.world.column::<Transform>().get(a).unwrap().translation;
        assert_eq!(
            end_status,
            NavAgentStatus::Arrived,
            "x={x} r={r}: agent must arrive after push-out, got {end_status:?} at {end_pos:?}"
        );
    }

    // 1b. Pure `-X`, `+Z`, `-Z`, origin-crossing (`agent` at `0.0`, `obs` at `-2.3_f32`), and
    //     mixed-magnitude `(1.0, 99_990.0)` push-out, with tight 4-ULP overshoot bounds on the
    //     cardinal axes.
    for (label, cx, cz, ax, az, gx, gz, cardinal_axis) in [
        (
            "neg_x",
            0.0_f32,
            0.0_f32,
            -2.125_f32,
            0.0_f32,
            -6.0_f32,
            0.0_f32,
            Some((-1.0_f64, 0.0_f64)),
        ),
        ("pos_z", 0.0, 0.0, 0.0, 2.125, 0.0, 6.0, Some((0.0, 1.0))),
        ("neg_z", 0.0, 0.0, 0.0, -2.125, 0.0, -6.0, Some((0.0, -1.0))),
        (
            "origin_cross",
            -2.3_f32,
            0.0,
            0.0,
            0.0,
            4.0,
            0.0,
            Some((1.0, 0.0)),
        ),
        (
            "mixed_mag",
            1.0,
            99_990.0,
            2.5,
            99_991.5,
            6.0,
            99_995.0,
            None,
        ),
    ] {
        let mesh = NavMesh::from_polys(
            vec![
                p(cx - 8.0, cz - 8.0),
                p(cx - 8.0, cz + 8.0),
                p(cx + 8.0, cz + 8.0),
                p(cx + 8.0, cz - 8.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world.insert(a, Transform::from_translation(p(ax, az)));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 1.0);
        s.world
            .insert(b, Transform::from_translation(p(cx - 5.0, cz)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let obs_fp = fp(&obs, p(cx, cz), Quat::IDENTITY);
        let before = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(before, 0.30).is_some(),
            "{label}: precondition failed — agent must overlap moved obstacle"
        );
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = p(cx, cz);
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, 0.30).is_none(),
            "{label}: push-out must clear obstacle, got after={after:?}"
        );
        if let Some((nx, nz)) = cardinal_axis {
            let signed_dist =
                ((after.x as f64) - (cx as f64)) * nx + ((after.z as f64) - (cz as f64)) * nz;
            let exact_r = 2.0_f64 + (0.30_f32 as f64);
            let axis_val = if nx != 0.0 { after.x } else { after.z };
            let ulp =
                scrim_math::dmath::max_f64((axis_val.next_up() - axis_val).abs() as f64, 1e-7);
            let overshoot = signed_dist - exact_r;
            assert!(
                overshoot >= 0.0 && overshoot <= 4.0 * ulp,
                "{label}: cardinal overshoot {overshoot:e} exceeded 4 ULPs ({:e})",
                4.0 * ulp
            );
        }
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: max_agent_overlap must be 0.0"
        );
        s.world
            .column_mut::<NavAgent>()
            .get_mut(a)
            .unwrap()
            .set_target(p(gx, gz));
        s.steps(600).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Arrived,
            "{label}: agent must arrive after push-out"
        );
    }

    // 2. Diagonal cylinder angles (45°, 30°, -135°), axis-aligned box, rotated OBB flat face,
    //    and rotated OBB rounded Minkowski corner contact.
    let obb_rot = scrim_math::spatial::quat_from_rotation_y(0.65);
    let obb_face_world = scrim_math::spatial::quat_rotate_vec3(obb_rot, Vec3::new(2.125, 0.0, 0.0));
    let obb_face_target = scrim_math::spatial::quat_rotate_vec3(obb_rot, Vec3::new(5.5, 0.0, 0.0));
    let obb_corner_world =
        scrim_math::spatial::quat_rotate_vec3(obb_rot, Vec3::new(2.0 + 0.12, 0.0, 1.5 + 0.12));
    for (label, obs, obs_rot, agent_start, target) in [
        (
            "diag_45_cyl",
            NavObstacle::cylinder(2.0, 1.0),
            Quat::IDENTITY,
            p(1.5, 1.5),
            p(5.0, 5.0),
        ),
        (
            "diag_30_cyl",
            NavObstacle::cylinder(2.0, 1.0),
            Quat::IDENTITY,
            p(1.8, 1.0),
            p(5.4, 3.0),
        ),
        (
            "diag_neg135_cyl",
            NavObstacle::cylinder(2.0, 1.0),
            Quat::IDENTITY,
            p(-1.5, -1.5),
            p(-5.0, -5.0),
        ),
        (
            "aabb_box",
            NavObstacle::cuboid(2.0, 1.0, 2.0),
            Quat::IDENTITY,
            p(2.125, 0.0),
            p(6.0, 0.0),
        ),
        (
            "rotated_obb_face",
            NavObstacle::cuboid(2.0, 1.0, 1.5),
            obb_rot,
            p(obb_face_world.x, obb_face_world.z),
            p(obb_face_target.x, obb_face_target.z),
        ),
        (
            "rotated_obb_corner",
            NavObstacle::cuboid(2.0, 1.0, 1.5),
            obb_rot,
            p(obb_corner_world.x, obb_corner_world.z),
            p(obb_corner_world.x * 2.0, obb_corner_world.z * 2.0),
        ),
    ] {
        let mesh = NavMesh::from_polys(
            vec![p(-8.0, -8.0), p(-8.0, 8.0), p(8.0, 8.0), p(8.0, -8.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world.insert(a, Transform::from_translation(agent_start));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        s.world.insert(
            b,
            Transform {
                translation: p(-6.0, 0.0),
                rotation: obs_rot,
                scale: Vec3::ONE,
            },
        );
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let obs_fp = fp(&obs, p(0.0, 0.0), obs_rot);
        let before = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(before, 0.30).is_some(),
            "{label}: precondition failed — agent at {before:?} must overlap obstacle"
        );
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = p(0.0, 0.0);
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, 0.30).is_none(),
            "{label}: push-out must clear obstacle, got after={after:?}"
        );
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: max_agent_overlap must be 0.0"
        );
        s.world
            .column_mut::<NavAgent>()
            .get_mut(a)
            .unwrap()
            .set_target(target);
        s.steps(600).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Arrived,
            "{label}: agent must arrive after push-out"
        );
    }

    // 3. Sub-10 µm (`<= 1e-5 m`) micro-push across a shared portal seam right at `x = 2.3`
    //    (would be dropped by `move_along_surface`'s `rem_sq <= 1e-10` early-out without
    //    connected-surface portal micro-stepping).
    {
        let seam_x = 2.3_f32;
        let mesh = NavMesh::from_polys(
            vec![
                p(-8.0, -6.0),
                p(-8.0, 6.0),
                p(seam_x, 6.0),
                p(seam_x, -6.0),
                p(8.0, 6.0),
                p(8.0, -6.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // poly 0: [-8, 2.3]
                PolyInput::new(vec![3, 2, 4, 5]), // poly 1: [2.3, 8]
            ],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world
            .insert(a, Transform::from_translation(p(seam_x, 0.0)));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 1.0);
        s.world.insert(b, Transform::from_translation(p(-5.0, 0.0)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let obs_fp = fp(&obs, p(0.0, 0.0), Quat::IDENTITY);
        let before = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(obs_fp.push_out_xz(before, 0.30).is_some());
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = p(0.0, 0.0);
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, 0.30).is_none(),
            "portal-seam sub-ULP push-out must cross seam cleanly, got after={after:?}"
        );
        assert!(after.x > seam_x);
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );
        s.world
            .column_mut::<NavAgent>()
            .get_mut(a)
            .unwrap()
            .set_target(p(6.0, 0.0));
        s.steps(600).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Arrived
        );
    }

    // 4. True 45° ramp (`y = x`), elevated 45° ramp (`y = 1000.0 + x` where `ULP(y) >> ULP(x)`),
    //    AND sub-ULP (`x = 2.3_f32`) start directly on the elevated 45° ramp, plus a genuinely
    //    wall-pinned pocket on an elevated 45° ramp and seam-to-elevated-ramp non-regression check.
    for (label, y_base, start_x) in [
        ("true_45_ramp", 0.0_f32, 2.125_f32),
        ("elevated_45_ramp", 1000.0_f32, 2.125_f32),
        ("elevated_45_ramp_sub_ulp_2p3", 1000.0_f32, 2.3_f32),
    ] {
        let ramp_pt = |x: f32, z: f32| Vec3::new(x, y_base + x, z);
        let mesh = NavMesh::from_polys(
            vec![
                ramp_pt(-8.0, -6.0),
                ramp_pt(-8.0, 6.0),
                ramp_pt(8.0, 6.0),
                ramp_pt(8.0, -6.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world
            .insert(a, Transform::from_translation(ramp_pt(start_x, 0.0)));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 6.0);
        s.world
            .insert(b, Transform::from_translation(ramp_pt(-3.0, 0.0)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let obs_fp = fp(&obs, ramp_pt(0.0, 0.0), Quat::IDENTITY);
        let before = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(before, 0.30).is_some(),
            "{label}: precondition failed — agent at {before:?} must overlap obstacle"
        );
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = ramp_pt(0.0, 0.0);
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, 0.30).is_none(),
            "{label}: push-out must land clear after 3D surface clamp, got after={after:?}"
        );
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: max_agent_overlap must be 0.0"
        );
        s.world
            .column_mut::<NavAgent>()
            .get_mut(a)
            .unwrap()
            .set_target(ramp_pt(6.0, 0.0));
        s.steps(600).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Arrived,
            "{label}: agent must arrive after ramp push-out"
        );
    }

    // 4b. Genuinely wall-pinned pocket on an elevated 45° ramp (`y = 100.0 + x`) AND a
    //     flat-to-elevated-45°-ramp sub-10 µm seam crossing (`y = 100.0`).
    {
        let seam_x = 2.29_f32;
        let end_x = 2.3_f32; // `0.01 m` wide elevated 45° ramp (non-degenerate), still strictly inside `r = 2.30`
        let seam_y = 100.0_f32;
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(1.8, seam_y, -0.2),
                Vec3::new(1.8, seam_y, 0.2),
                Vec3::new(seam_x, seam_y, 0.2),
                Vec3::new(seam_x, seam_y, -0.2),
                Vec3::new(end_x, seam_y + (end_x - seam_x), 0.2),
                Vec3::new(end_x, seam_y + (end_x - seam_x), -0.2),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // flat pocket up to `seam_x = 2.29`
                PolyInput::new(vec![3, 2, 4, 5]), // elevated 45° ramp `[2.29, 2.30]` ending still inside `r = 2.30`
            ],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        let start_x = 2.299995_f32;
        let start_pos = nearest_point(
            &mesh,
            Vec3::new(start_x, seam_y + (start_x - seam_x), 0.0),
            4.0,
            !0,
        )
        .unwrap()
        .unwrap()
        .pos;
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world.insert(a, Transform::from_translation(start_pos));
        s.world.insert(
            a,
            NavAgent::new(0.30, 2.0).with_target(Vec3::new(1.9, seam_y, 0.0)),
        );
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 4.0);
        s.world
            .insert(b, Transform::from_translation(Vec3::new(0.0, seam_y, 0.0)));
        s.world.insert(b, obs.clone());
        let obs_fp = fp(&obs, Vec3::new(0.0, seam_y, 0.0), Quat::IDENTITY);
        let initial_pen = obs_fp.push_out_xz(start_pos, 0.30).unwrap().1;
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        let after_pen = obs_fp.push_out_xz(after, 0.30).unwrap().1;
        assert!(
            after_pen <= initial_pen,
            "pinned elevated-ramp push-out must not deepen overlap ({after_pen} > {initial_pen})"
        );
        assert!(after.x <= end_x && after.x >= 1.8);
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Unreachable
        );

        // Flat-to-elevated-45°-ramp sub-10 µm seam crossing with open room (`[2.29, 8.0]`).
        let open_ramp_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-4.0, seam_y, -4.0),
                Vec3::new(-4.0, seam_y, 4.0),
                Vec3::new(seam_x, seam_y, 4.0),
                Vec3::new(seam_x, seam_y, -4.0),
                Vec3::new(8.0, seam_y + (8.0 - seam_x), 4.0),
                Vec3::new(8.0, seam_y + (8.0 - seam_x), -4.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let mut s_open = default_sim(&app);
        s_open
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(open_ramp_mesh);
        let ao = s_open.world.spawn();
        s_open.world.insert(
            ao,
            Transform::from_translation(Vec3::new(seam_x, seam_y, 0.0)),
        );
        s_open.world.insert(ao, NavAgent::new(0.30, 2.0));
        let bo = s_open.world.spawn();
        // Cylinder centered at `x = -0.009995` so `x_clear ≈ 2.290005` (`5e-6 m` across seam!).
        let obs_c = Vec3::new(-0.009995_f32, seam_y, 0.0);
        s_open.world.insert(
            bo,
            Transform::from_translation(Vec3::new(-3.0, seam_y, 0.0)),
        );
        s_open.world.insert(bo, obs.clone());
        s_open.step().unwrap();
        let obs_open_fp = fp(&obs, obs_c, Quat::IDENTITY);
        let before_o = s_open
            .world
            .column::<Transform>()
            .get(ao)
            .unwrap()
            .translation;
        assert!(obs_open_fp.push_out_xz(before_o, 0.30).is_some());
        s_open
            .world
            .column_mut::<Transform>()
            .get_mut(bo)
            .unwrap()
            .translation = obs_c;
        s_open.step().unwrap();
        let after_o = s_open
            .world
            .column::<Transform>()
            .get(ao)
            .unwrap()
            .translation;
        assert!(
            obs_open_fp.push_out_xz(after_o, 0.30).is_none(),
            "flat-to-elevated-ramp sub-10 µm seam push-out must land clear, got {after_o:?}"
        );
        assert!(after_o.x > seam_x);
        assert_eq!(
            s_open
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );
    }

    // 5. Negative safety checks: genuinely overlapping starts, disconnected floors, stacked
    //    unlinked bridge deck, masked neighbors, wall-pinned starts, and actively pushed sealed
    //    two-cylinder pockets must stay rejected.
    {
        // 5a. Direct `find_path` starting strictly inside an obstacle (even at `2.3_f32` for
        //     `r = 0.30`, `5.96e-8 m` inside) remains `Unreachable`.
        let flat = NavMesh::from_polys(
            vec![p(-8.0, -6.0), p(-8.0, 6.0), p(8.0, 6.0), p(8.0, -6.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let cyl = NavObstacle::cylinder(2.0, 1.0);
        let obs_fp = fp(&cyl, p(0.0, 0.0), Quat::IDENTITY);
        let q_subulp = find_path(
            &flat,
            p(2.3_f32, 0.0),
            p(6.0, 0.0),
            &PathQuery {
                agent_radius: 0.30,
                obstacles: &[obs_fp],
                ..PathQuery::default()
            },
        )
        .unwrap();
        assert_eq!(q_subulp.status, PathStatus::Unreachable);
        let q_deep = find_path(
            &flat,
            p(1.0, 0.0),
            p(6.0, 0.0),
            &PathQuery {
                agent_radius: 0.30,
                obstacles: &[obs_fp],
                ..PathQuery::default()
            },
        )
        .unwrap();
        assert_eq!(q_deep.status, PathStatus::Unreachable);

        // 5b. Steering-only mode (`integrate_transforms = false`): genuinely overlapping start
        //     stays `Unreachable` and is never teleported.
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .integrate_transforms = false;
        s.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(flat.clone());
        let a = s.world.spawn();
        s.world.insert(a, Transform::from_translation(p(1.0, 0.0)));
        s.world
            .insert(a, NavAgent::new(0.30, 2.0).with_target(p(6.0, 0.0)));
        let b = s.world.spawn();
        s.world.insert(b, Transform::from_translation(p(0.0, 0.0)));
        s.world.insert(b, cyl.clone());
        s.steps(10).unwrap();
        assert_eq!(
            s.world.column::<Transform>().get(a).unwrap().translation,
            p(1.0, 0.0)
        );
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Unreachable
        );

        // 5c. Disconnected floors separated by a tiny 1e-4 m chasm: push-out must NEVER jump
        //     from Floor A (`[-8, 2.2999]`) to Floor B (`[2.3, 8]`).
        let chasm_mesh = NavMesh::from_polys(
            vec![
                p(-8.0, -6.0),
                p(-8.0, 6.0),
                p(2.2999, 6.0),
                p(2.2999, -6.0),
                p(2.3, -6.0),
                p(2.3, 6.0),
                p(8.0, 6.0),
                p(8.0, -6.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // Floor A
                PolyInput::new(vec![4, 5, 6, 7]), // Floor B (disconnected)
            ],
        )
        .unwrap();
        let mut s_chasm = default_sim(&app);
        s_chasm
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(chasm_mesh);
        let a_chasm = s_chasm.world.spawn();
        s_chasm
            .world
            .insert(a_chasm, Transform::from_translation(p(2.29985, 0.0)));
        s_chasm.world.insert(a_chasm, NavAgent::new(0.30, 2.0));
        let b_chasm = s_chasm.world.spawn();
        s_chasm
            .world
            .insert(b_chasm, Transform::from_translation(p(0.0, 0.0)));
        s_chasm.world.insert(b_chasm, cyl.clone());
        s_chasm.step().unwrap();
        let pos_chasm = s_chasm
            .world
            .column::<Transform>()
            .get(a_chasm)
            .unwrap()
            .translation;
        assert!(
            pos_chasm.x <= 2.2999,
            "push-out must not jump a 1e-4 m chasm onto disconnected Floor B, got {pos_chasm:?}"
        );
        s_chasm
            .world
            .column_mut::<NavAgent>()
            .get_mut(a_chasm)
            .unwrap()
            .set_target(p(6.0, 0.0));
        s_chasm.steps(20).unwrap();
        assert_eq!(
            s_chasm
                .world
                .column::<NavAgent>()
                .get(a_chasm)
                .unwrap()
                .status,
            NavAgentStatus::Unreachable
        );

        // 5d. Masked-out neighbor polygon (`area_mask = 0x2` across portal at `x = 2.3`):
        //     agent with `mask = 0x1` must NEVER step across into the forbidden polygon.
        let masked_mesh = NavMesh::from_polys(
            vec![
                p(-8.0, -6.0),
                p(-8.0, 6.0),
                p(2.3_f32, 6.0),
                p(2.3_f32, -6.0),
                p(8.0, 6.0),
                p(8.0, -6.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]).with_area(0x1, 1.0),
                PolyInput::new(vec![3, 2, 4, 5]).with_area(0x2, 1.0),
            ],
        )
        .unwrap();
        let mut s_mask = default_sim(&app);
        s_mask
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(masked_mesh);
        let a_mask = s_mask.world.spawn();
        s_mask
            .world
            .insert(a_mask, Transform::from_translation(p(2.3_f32, 0.0)));
        let mut ag_mask = NavAgent::new(0.30, 2.0);
        ag_mask.mask = 0x1;
        s_mask.world.insert(a_mask, ag_mask);
        let b_mask = s_mask.world.spawn();
        s_mask
            .world
            .insert(b_mask, Transform::from_translation(p(0.0, 0.0)));
        s_mask.world.insert(b_mask, cyl.clone());
        let mask_start_pen = obs_fp.push_out_xz(p(2.3_f32, 0.0), 0.30).unwrap().1;
        s_mask.step().unwrap();
        let pos_mask = s_mask
            .world
            .column::<Transform>()
            .get(a_mask)
            .unwrap()
            .translation;
        assert!(
            pos_mask.x <= 2.3_f32 && pos_mask.x >= -8.0,
            "push-out must stay within walkable polygon and not enter masked-out neighbor, got {pos_mask:?}"
        );
        let mask_after_pen = obs_fp
            .push_out_xz(pos_mask, 0.30)
            .map_or(0.0, |(_, pen)| pen);
        assert!(
            mask_after_pen <= mask_start_pen,
            "masked-neighbor pin must not deepen overlap ({mask_after_pen} > {mask_start_pen})"
        );
        s_mask
            .world
            .column_mut::<NavAgent>()
            .get_mut(a_mask)
            .unwrap()
            .set_target(p(6.0, 0.0));
        s_mask.steps(20).unwrap();
        assert_eq!(
            s_mask
                .world
                .column::<NavAgent>()
                .get(a_mask)
                .unwrap()
                .status,
            NavAgentStatus::Unreachable
        );

        // 5e. Sealed wall-pinned pocket (`[1.8, 2.25] × [-0.2, 0.2]`, max corner radius
        //     `sqrt(2.25² + 0.2²) ≈ 2.259 < 2.30`): agent remains strictly inside the pocket
        //     with zero drift once pinned and stays `Unreachable`.
        let pocket_mesh = NavMesh::from_polys(
            vec![p(1.8, -0.2), p(1.8, 0.2), p(2.25, 0.2), p(2.25, -0.2)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s_pocket = default_sim(&app);
        s_pocket
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(pocket_mesh);
        let a_pocket = s_pocket.world.spawn();
        s_pocket
            .world
            .insert(a_pocket, Transform::from_translation(p(2.25, 0.0)));
        s_pocket
            .world
            .insert(a_pocket, NavAgent::new(0.30, 2.0).with_target(p(1.9, 0.0)));
        let b_pocket = s_pocket.world.spawn();
        s_pocket
            .world
            .insert(b_pocket, Transform::from_translation(p(0.0, 0.0)));
        s_pocket.world.insert(b_pocket, cyl.clone());
        s_pocket.step().unwrap();
        let pos_p1 = s_pocket
            .world
            .column::<Transform>()
            .get(a_pocket)
            .unwrap()
            .translation;
        s_pocket.steps(10).unwrap();
        let pos_p2 = s_pocket
            .world
            .column::<Transform>()
            .get(a_pocket)
            .unwrap()
            .translation;
        assert!(pos_p2.x <= 2.25 && pos_p2.x >= 1.8 && pos_p2.z.abs() <= 0.2);
        assert_eq!(
            pos_p1, pos_p2,
            "genuinely wall-pinned agent must not suffer spurious ULP drift"
        );
        assert_eq!(
            s_pocket
                .world
                .column::<NavAgent>()
                .get(a_pocket)
                .unwrap()
                .status,
            NavAgentStatus::Unreachable
        );

        // 5f. Actively pushed sealed two-cylinder pinch: agent sits directly between two opposing
        //     moving cylinders at `(-1.0, 0)` and `(+1.0, 0)` (`r = 1.0`, `agent_r = 0.30`,
        //     combined overlap `0.60 m` inside a narrow `[-0.2, 0.2]` walled slot) so
        //     `push_out_obstacles_on_surface` actively fires on every tick yet the agent stays
        //     inside the sealed pinch and remains `Unreachable`.
        let pinch_mesh = NavMesh::from_polys(
            vec![p(-4.0, -0.2), p(-4.0, 0.2), p(4.0, 0.2), p(4.0, -0.2)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s_seal = default_sim(&app);
        s_seal
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(pinch_mesh);
        let a_seal = s_seal.world.spawn();
        s_seal
            .world
            .insert(a_seal, Transform::from_translation(p(0.0, 0.0)));
        s_seal.world.insert(a_seal, NavAgent::new(0.30, 2.0));
        let ob_l = s_seal.world.spawn();
        s_seal
            .world
            .insert(ob_l, Transform::from_translation(p(-3.0, 0.0)));
        s_seal.world.insert(ob_l, NavObstacle::cylinder(1.0, 1.0));
        let ob_r = s_seal.world.spawn();
        s_seal
            .world
            .insert(ob_r, Transform::from_translation(p(3.0, 0.0)));
        s_seal.world.insert(ob_r, NavObstacle::cylinder(1.0, 1.0));
        s_seal.step().unwrap();
        // Close both cylinders onto the agent simultaneously.
        s_seal
            .world
            .column_mut::<Transform>()
            .get_mut(ob_l)
            .unwrap()
            .translation = p(-1.0, 0.0);
        s_seal
            .world
            .column_mut::<Transform>()
            .get_mut(ob_r)
            .unwrap()
            .translation = p(1.0, 0.0);
        s_seal.step().unwrap();
        assert!(
            s_seal
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap
                > 0.0,
            "actively pinched agent must still report genuine overlap"
        );
        s_seal
            .world
            .column_mut::<NavAgent>()
            .get_mut(a_seal)
            .unwrap()
            .set_target(p(3.5, 0.0));
        s_seal.steps(20).unwrap();
        let seal_pos = s_seal
            .world
            .column::<Transform>()
            .get(a_seal)
            .unwrap()
            .translation;
        assert!(seal_pos.z.abs() <= 0.2 && seal_pos.x.abs() <= 1.3);
        assert_eq!(
            s_seal
                .world
                .column::<NavAgent>()
                .get(a_seal)
                .unwrap()
                .status,
            NavAgentStatus::Unreachable
        );

        // 5g. Stacked unlinked bridge deck directly overhead (`y = 0.0` lower floor ending at
        //     `x = 2.25`, `y = 0.8` unlinked upper bridge spanning `[-8, 8]`): push-out on the
        //     lower floor must NEVER jump vertically onto the unlinked bridge deck.
        let bridge_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-8.0, 0.0, -2.0),
                Vec3::new(-8.0, 0.0, 2.0),
                Vec3::new(2.25, 0.0, 2.0),
                Vec3::new(2.25, 0.0, -2.0),
                Vec3::new(-8.0, 0.8, -2.0),
                Vec3::new(-8.0, 0.8, 2.0),
                Vec3::new(8.0, 0.8, 2.0),
                Vec3::new(8.0, 0.8, -2.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]), // lower deck (y = 0.0, ends at x = 2.25)
                PolyInput::new(vec![4, 5, 6, 7]), // unlinked upper bridge (y = 0.8)
            ],
        )
        .unwrap();
        let mut s_bridge = default_sim(&app);
        s_bridge
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(bridge_mesh);
        let a_br = s_bridge.world.spawn();
        s_bridge
            .world
            .insert(a_br, Transform::from_translation(Vec3::new(2.25, 0.0, 0.0)));
        s_bridge.world.insert(a_br, NavAgent::new(0.30, 2.0));
        let b_br = s_bridge.world.spawn();
        s_bridge
            .world
            .insert(b_br, Transform::from_translation(Vec3::new(0.0, 0.0, 0.0)));
        s_bridge.world.insert(b_br, cyl.clone());
        s_bridge.step().unwrap();
        let pos_br = s_bridge
            .world
            .column::<Transform>()
            .get(a_br)
            .unwrap()
            .translation;
        assert!(
            pos_br.y.abs() < 1e-4 && pos_br.x <= 2.25,
            "push-out must not jump vertically to unlinked overhead bridge, got {pos_br:?}"
        );

        // 5h. Head-on perpendicular wall pin on a flat `y = 0.0` pentagon with a distant
        //     collinear blocking edge `v0=(1,0,0) -> v1=(0,0,0)` separated by a 49 m passable
        //     portal `v4->v0` (Pass 6 P0 Counterexample B): both the finite-segment proximity
        //     check (`seg_dist <= near_wall_tol`, isolated in unit test `8b`) and the
        //     `on_edge_span` projection gate guard this independently so the pinned agent stays
        //     at `x ≈ 50.0` instead of teleporting 49 m backwards through the cylinder to `v0`.
        let pin_start = p(50.0, 5e-5);
        let pin_obs_pos = p(47.702, 0.09);
        let pin_fp = fp(&cyl, pin_obs_pos, Quat::IDENTITY);
        let (pin_rn, pin_start_pen) = pin_fp
            .push_out_xz(pin_start, 0.30)
            .expect("precondition: agent must overlap cylinder");
        // Orient blocking wall `v3 -> v4` strictly perpendicular to `pin_rn` (`|dot_t| <= 1e-6`).
        let v4_x = 50.00005_f32;
        let v3_x = (v4_x as f64 - 10.0 * (pin_rn.z as f64) / (pin_rn.x as f64)) as f32;
        let collinear_pin_mesh = NavMesh::from_polys(
            vec![
                p(1.0, 0.0),   // 0: v0 (distant collinear blocking edge start)
                p(0.0, 0.0),   // 1: v1 (distant collinear blocking edge end)
                p(0.0, 10.0),  // 2: v2
                p(v3_x, 10.0), // 3: v3 (wall v3->v4 perpendicular to pin_rn)
                p(v4_x, 0.0),  // 4: v4
                p(1.0, -4.0),  // 5: stitched Poly 1 corner
                p(49.9, -4.0), // 6: stitched Poly 1 corner
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3, 4]), // Poly 0: flat pentagon
                PolyInput::new(vec![5, 0, 4, 6]),    // Poly 1: stitched along passable v4->v0
            ],
        )
        .unwrap();
        let mut s_pin = default_sim(&app);
        s_pin
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(collinear_pin_mesh);
        let a_pin = s_pin.world.spawn();
        s_pin
            .world
            .insert(a_pin, Transform::from_translation(pin_start));
        s_pin.world.insert(a_pin, NavAgent::new(0.30, 2.0));
        let b_pin = s_pin.world.spawn();
        s_pin
            .world
            .insert(b_pin, Transform::from_translation(pin_obs_pos));
        s_pin.world.insert(b_pin, cyl);
        s_pin.step().unwrap();
        let after_pin = s_pin
            .world
            .column::<Transform>()
            .get(a_pin)
            .unwrap()
            .translation;
        assert!(
            after_pin.x >= 49.999 && after_pin.x <= v3_x,
            "head-on wall pin with distant collinear blocking edge must not teleport to v0=(1,0,0), got {after_pin:?}"
        );
        let after_pin_pen = pin_fp
            .push_out_xz(after_pin, 0.30)
            .map_or(0.0, |(_, pen)| pen);
        assert!(
            after_pin_pen <= pin_start_pen,
            "head-on pin must not deepen overlap ({after_pin_pen} > {pin_start_pen})"
        );
    }

    // 6. `snap_to_surface = false` also produces representable clear push-out with 0 overlap.
    {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world
            .try_resource_mut::<NavConfig>()
            .unwrap()
            .snap_to_surface = false;
        let a = s.world.spawn();
        s.world
            .insert(a, Transform::from_translation(p(2.125, 0.0)));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 1.0);
        let obs_fp = fp(&obs, p(0.0, 0.0), Quat::IDENTITY);
        assert!(obs_fp.push_out_xz(p(2.125, 0.0), 0.30).is_some());
        s.world.insert(b, Transform::from_translation(p(0.0, 0.0)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, 0.30).is_none(),
            "meshless push-out must clear obstacle, got after={after:?}"
        );
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );
    }

    // 7. Flush-wall oblique push-out regressions (Pass 1 P1 #1: Counterexamples 1A, extreme 1A,
    //    1B, diagonal wall, and portal-split wall): all must clear on tick 1 with 0 overlap and
    //    arrive cleanly.
    for (label, obs_pos, agent_start, target) in [
        (
            "counterexample_1a_micro_flush_wall",
            p(0.5, 2.24),
            p(1.021915_f32, 0.0),
            p(6.0, 0.5),
        ),
        (
            "counterexample_1a_extreme_shallow_angle",
            p(0.0, 2.299999_f32),
            p(0.001_f32, 0.0),
            p(6.0, 0.5),
        ),
        (
            "counterexample_1b_wall_pullback_avoided",
            p(0.0, 2.29),
            p(0.214_f32, 0.0),
            p(6.0, 0.5),
        ),
        (
            "slide_iter2_rem_sq_cutoff",
            p(0.0, 2.28),
            p(0.302_f32, 0.00005),
            p(6.0, 0.5),
        ),
    ] {
        let mesh = NavMesh::from_polys(
            vec![p(-8.0, 0.0), p(-8.0, 4.0), p(8.0, 4.0), p(8.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let a = s.world.spawn();
        s.world.insert(a, Transform::from_translation(agent_start));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 1.0);
        s.world.insert(b, Transform::from_translation(p(-6.0, 3.0)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let obs_fp = fp(&obs, obs_pos, Quat::IDENTITY);
        let before = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(before, 0.30).is_some(),
            "{label}: precondition failed — agent must overlap moved obstacle"
        );
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = obs_pos;
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(
            obs_fp.push_out_xz(after, 0.30).is_none(),
            "{label}: flush-wall oblique push-out must clear in 1 tick, got after={after:?}"
        );
        assert!(after.z >= 0.0 && after.z <= 4.0);
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: max_agent_overlap must be 0.0 on tick 1"
        );
        s.world
            .column_mut::<NavAgent>()
            .get_mut(a)
            .unwrap()
            .set_target(target);
        s.steps(600).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Arrived,
            "{label}: agent must arrive after flush-wall escape"
        );
    }

    // 7e. Portal-split flush wall (`x = 0.2141` seam along `z = 0.0` wall) and 45° diagonal wall
    //     oblique escape.
    {
        let seam_x = 0.2141_f32;
        let split_mesh = NavMesh::from_polys(
            vec![
                p(-8.0, 0.0),
                p(-8.0, 4.0),
                p(seam_x, 4.0),
                p(seam_x, 0.0),
                p(8.0, 4.0),
                p(8.0, 0.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(split_mesh);
        let a = s.world.spawn();
        s.world
            .insert(a, Transform::from_translation(p(0.214, 0.0)));
        s.world.insert(a, NavAgent::new(0.30, 2.0));
        let b = s.world.spawn();
        let obs = NavObstacle::cylinder(2.0, 1.0);
        s.world.insert(b, Transform::from_translation(p(-6.0, 3.0)));
        s.world.insert(b, obs.clone());
        s.step().unwrap();
        let obs_fp = fp(&obs, p(0.0, 2.29), Quat::IDENTITY);
        assert!(obs_fp.push_out_xz(p(0.214, 0.0), 0.30).is_some());
        s.world
            .column_mut::<Transform>()
            .get_mut(b)
            .unwrap()
            .translation = p(0.0, 2.29);
        s.step().unwrap();
        let after = s.world.column::<Transform>().get(a).unwrap().translation;
        assert!(obs_fp.push_out_xz(after, 0.30).is_none());
        assert!(after.x > seam_x && after.z >= 0.0);
        assert_eq!(
            s.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );

        // 45° diagonal bottom wall along `z = x` (walkable side `z >= x`).
        let diag_mesh = NavMesh::from_polys(
            vec![p(-4.0, -4.0), p(-4.0, 8.0), p(8.0, 8.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let mut sd = default_sim(&app);
        sd.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(diag_mesh);
        // Cylinder centered at `(-1.6, 1.6)` (distance `1.6 * sqrt(2) = 2.26274 m` from wall
        // `z = x`), leaving a shallow grazing penetration near `(0.0, 0.0)` and clear along `+X/+Z`.
        let ad = sd.world.spawn();
        sd.world
            .insert(ad, Transform::from_translation(p(0.28, 0.28)));
        sd.world.insert(ad, NavAgent::new(0.30, 2.0));
        let bd = sd.world.spawn();
        sd.world
            .insert(bd, Transform::from_translation(p(-3.0, 6.0)));
        sd.world.insert(bd, obs.clone());
        sd.step().unwrap();
        let obs_d = fp(&obs, p(-1.6, 1.6), Quat::IDENTITY);
        assert!(obs_d.push_out_xz(p(0.28, 0.28), 0.30).is_some());
        sd.world
            .column_mut::<Transform>()
            .get_mut(bd)
            .unwrap()
            .translation = p(-1.6, 1.6);
        sd.step().unwrap();
        let after_d = sd.world.column::<Transform>().get(ad).unwrap().translation;
        assert!(
            obs_d.push_out_xz(after_d, 0.30).is_none(),
            "diagonal wall oblique escape must clear in 1 tick, got after={after_d:?}"
        );
        assert!(after_d.z >= after_d.x - 1e-6);
        assert_eq!(
            sd.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );
    }

    // 7f. Pass 2 adversarial flush-wall regressions:
    //     - Rotated-OBB flush-wall oblique push-out.
    //     - Large-coordinate (`99_990.0`) 2:1 diagonal wall where `ULP = 2^-7 m` exceeds `raw_cap`.
    //     - Origin-crossing flush-wall oblique escape (`exit_cand ≈ 0.0`).
    //     - Shallow non-45° (`100:1` and `3:4`) diagonal flush-wall escapes.
    {
        let app = nav_app(30);

        // 7f-1. Rotated-OBB flush-wall oblique push-out against `z = 0.0`.
        let wall_mesh = NavMesh::from_polys(
            vec![p(-8.0, 0.0), p(-8.0, 6.0), p(8.0, 6.0), p(8.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let rot_w = scrim_math::spatial::quat_from_rotation_y(0.35);
        let obb_w = NavObstacle::cuboid(2.0, 1.0, 1.5);
        let obb_w_pos = p(0.0, 1.75);
        let obb_w_fp = fp(&obb_w, obb_w_pos, rot_w);
        assert!(obb_w_fp.push_out_xz(p(0.0, 0.0), 0.30).is_some());
        let mut s_obb = default_sim(&app);
        s_obb
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(wall_mesh.clone());
        let a_obb = s_obb.world.spawn();
        s_obb
            .world
            .insert(a_obb, Transform::from_translation(p(0.0, 0.0)));
        s_obb.world.insert(a_obb, NavAgent::new(0.30, 2.0));
        let b_obb = s_obb.world.spawn();
        s_obb.world.insert(
            b_obb,
            Transform {
                translation: p(5.0, 4.5),
                rotation: rot_w,
                scale: Vec3::ONE,
            },
        );
        s_obb.world.insert(b_obb, obb_w);
        s_obb.step().unwrap();
        s_obb
            .world
            .column_mut::<Transform>()
            .get_mut(b_obb)
            .unwrap()
            .translation = obb_w_pos;
        s_obb.step().unwrap();
        let after_obb = s_obb
            .world
            .column::<Transform>()
            .get(a_obb)
            .unwrap()
            .translation;
        assert!(
            obb_w_fp.push_out_xz(after_obb, 0.30).is_none(),
            "rotated-OBB flush-wall push-out must clear in 1 tick, got after={after_obb:?}"
        );
        assert!(after_obb.z >= 0.0 && after_obb.z <= 6.0);
        assert_eq!(
            s_obb
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );
        s_obb
            .world
            .column_mut::<NavAgent>()
            .get_mut(a_obb)
            .unwrap()
            .set_target(p(-6.0, 0.5));
        s_obb.steps(600).unwrap();
        assert_eq!(
            s_obb.world.column::<NavAgent>().get(a_obb).unwrap().status,
            NavAgentStatus::Arrived
        );

        // 7f-2. Large-coordinate (`99_990.0`) 2:1 diagonal wall where `ULP = 0.0078125 m`
        //       exceeds `raw_cap` (`~0.002 m`).
        let hi_diag_mesh = NavMesh::from_polys(
            vec![
                p(99_986.0, 99_982.0),
                p(99_986.0, 99_998.0),
                p(99_994.0, 99_998.0),
            ],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let hi_cyl = NavObstacle::cylinder(1.9989605_f32, 1.0);
        let hi_obs_pos = p(99_990.0_f32 - 263.0 / 128.0, 99_990.0_f32 + 132.0 / 128.0);
        let hi_start = p(99_990.0_f32, 99_990.0_f32);
        let hi_fp = fp(&hi_cyl, hi_obs_pos, Quat::IDENTITY);
        assert!(hi_fp.push_out_xz(hi_start, 0.30).is_some());
        let mut s_hi = default_sim(&app);
        s_hi.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(hi_diag_mesh);
        let a_hi = s_hi.world.spawn();
        s_hi.world
            .insert(a_hi, Transform::from_translation(hi_start));
        s_hi.world.insert(a_hi, NavAgent::new(0.30, 2.0));
        let b_hi = s_hi.world.spawn();
        s_hi.world
            .insert(b_hi, Transform::from_translation(p(99_986.0, 99_997.0)));
        s_hi.world.insert(b_hi, hi_cyl);
        s_hi.step().unwrap();
        s_hi.world
            .column_mut::<Transform>()
            .get_mut(b_hi)
            .unwrap()
            .translation = hi_obs_pos;
        s_hi.step().unwrap();
        let after_hi = s_hi
            .world
            .column::<Transform>()
            .get(a_hi)
            .unwrap()
            .translation;
        assert!(
            hi_fp.push_out_xz(after_hi, 0.30).is_none(),
            "99_990 2:1 diagonal flush-wall push-out must clear in 1 tick, got after={after_hi:?}"
        );
        assert!(
            (after_hi.z - 99_990.0) >= 2.0 * (after_hi.x - 99_990.0) - 1e-4,
            "99_990 diagonal push-out must stay inside walkable half-plane, got {after_hi:?}"
        );
        assert_eq!(
            s_hi.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );

        // 7f-3. Origin-crossing flush-wall oblique escape (`exit_cand ≈ +1.65e-8` across `x = 0.0`).
        let orig_cyl = NavObstacle::cylinder(2.0, 1.0);
        let orig_pos = p(-2.2999782_f32, 0.01_f32);
        let orig_start = p(-0.5_f32, 0.0_f32);
        let orig_fp = fp(&orig_cyl, orig_pos, Quat::IDENTITY);
        assert!(orig_fp.push_out_xz(orig_start, 0.30).is_some());
        let mut s_orig = default_sim(&app);
        s_orig
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(wall_mesh);
        let a_orig = s_orig.world.spawn();
        s_orig
            .world
            .insert(a_orig, Transform::from_translation(orig_start));
        s_orig.world.insert(a_orig, NavAgent::new(0.30, 2.0));
        let b_orig = s_orig.world.spawn();
        s_orig
            .world
            .insert(b_orig, Transform::from_translation(p(-6.0, 3.0)));
        s_orig.world.insert(b_orig, orig_cyl.clone());
        s_orig.step().unwrap();
        s_orig
            .world
            .column_mut::<Transform>()
            .get_mut(b_orig)
            .unwrap()
            .translation = orig_pos;
        s_orig.step().unwrap();
        let after_orig = s_orig
            .world
            .column::<Transform>()
            .get(a_orig)
            .unwrap()
            .translation;
        assert!(
            orig_fp.push_out_xz(after_orig, 0.30).is_none(),
            "origin-crossing flush-wall push-out must clear past x=0 in 1 tick, got {after_orig:?}"
        );
        assert!(after_orig.x > 0.0 && after_orig.x < 1e-4 && after_orig.z >= 0.0);
        assert_eq!(
            s_orig
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );

        // 7f-4. Shallow non-45° (`100:1` and `3:4`) diagonal flush-wall oblique escapes.
        // 100:1 wall: `va = (100, 1) -> vb = (0, 0)`, walkable side `100 * z >= x`.
        let shallow_mesh = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 10.0), p(100.0, 1.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let sh_obs_pos = p(49.8_f32, 2.79_f32);
        let sh_start = p(50.0_f32, 0.5_f32);
        let sh_fp = fp(&orig_cyl, sh_obs_pos, Quat::IDENTITY);
        assert!(sh_fp.push_out_xz(sh_start, 0.30).is_some());
        let mut s_sh = default_sim(&app);
        s_sh.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(shallow_mesh);
        let a_sh = s_sh.world.spawn();
        s_sh.world
            .insert(a_sh, Transform::from_translation(sh_start));
        s_sh.world.insert(a_sh, NavAgent::new(0.30, 2.0));
        let b_sh = s_sh.world.spawn();
        s_sh.world
            .insert(b_sh, Transform::from_translation(p(5.0, 6.0)));
        s_sh.world.insert(b_sh, orig_cyl.clone());
        s_sh.step().unwrap();
        s_sh.world
            .column_mut::<Transform>()
            .get_mut(b_sh)
            .unwrap()
            .translation = sh_obs_pos;
        s_sh.step().unwrap();
        let after_sh = s_sh
            .world
            .column::<Transform>()
            .get(a_sh)
            .unwrap()
            .translation;
        assert!(
            sh_fp.push_out_xz(after_sh, 0.30).is_none(),
            "100:1 shallow diagonal flush-wall push-out must clear in 1 tick, got {after_sh:?}"
        );
        assert!(
            (after_sh.z as f64) * 100.0 >= (after_sh.x as f64) - 1e-4,
            "100:1 diagonal escape must stay inside walkable half-plane, got {after_sh:?}"
        );
        assert_eq!(
            s_sh.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );

        // 3:4 wall: `va = (8, 6) -> vb = (-4, -3)`, walkable side `4 * z >= 3 * x`.
        let slope34_mesh = NavMesh::from_polys(
            vec![p(-4.0, -3.0), p(-4.0, 8.0), p(8.0, 6.0)],
            &[PolyInput::new(vec![0, 1, 2])],
        )
        .unwrap();
        let s34_obs_pos = p(-1.10_f32, 2.0_f32);
        let s34_start = p(0.4_f32, 0.3_f32);
        let s34_fp = fp(&orig_cyl, s34_obs_pos, Quat::IDENTITY);
        assert!(s34_fp.push_out_xz(s34_start, 0.30).is_some());
        let mut s_34 = default_sim(&app);
        s_34.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(slope34_mesh);
        let a_34 = s_34.world.spawn();
        s_34.world
            .insert(a_34, Transform::from_translation(s34_start));
        s_34.world.insert(a_34, NavAgent::new(0.30, 2.0));
        let b_34 = s_34.world.spawn();
        s_34.world
            .insert(b_34, Transform::from_translation(p(-3.0, 6.0)));
        s_34.world.insert(b_34, orig_cyl);
        s_34.step().unwrap();
        s_34.world
            .column_mut::<Transform>()
            .get_mut(b_34)
            .unwrap()
            .translation = s34_obs_pos;
        s_34.step().unwrap();
        let after_34 = s_34
            .world
            .column::<Transform>()
            .get(a_34)
            .unwrap()
            .translation;
        assert!(
            s34_fp.push_out_xz(after_34, 0.30).is_none(),
            "3:4 diagonal flush-wall push-out must clear in 1 tick, got {after_34:?}"
        );
        assert!(
            (after_34.z as f64) * 4.0 >= (after_34.x as f64) * 3.0 - 1e-4,
            "3:4 diagonal escape must stay inside walkable half-plane, got {after_34:?}"
        );
        assert_eq!(
            s_34.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );

        // 7f-5. Sloped blocking-edge vertical-band exits (Pass 3 P1 #1):
        //       45° ramp `y = x` with a short vertical obstacle (`half_h = 0.1`, band `±0.6 m`),
        //       testing uphill corner-bounded `[0, 1]`, uphill long `[0, 8]` (zero overshoot past
        //       `y_hi = 0.6`), and downhill mirror (`y_lo = 0.4` on `[0, 1]` and `[-6, 1]`).
        for (label, x_min, x_max, obs_pos, expected_x_lo, expected_x_hi) in [
            (
                "uphill_corner_ramp",
                0.0_f32,
                1.0_f32,
                Vec3::new(0.49, 0.0, 2.2),
                0.60_f32,
                0.65_f32,
            ),
            (
                "uphill_long_ramp_no_overshoot",
                0.0,
                8.0,
                Vec3::new(0.49, 0.0, 2.2),
                0.60,
                0.65,
            ),
            (
                "downhill_corner_ramp",
                0.0,
                1.0,
                Vec3::new(0.51, 1.0, 2.2),
                0.35,
                0.40,
            ),
            (
                "downhill_long_ramp_no_overshoot",
                -6.0,
                1.0,
                Vec3::new(0.51, 1.0, 2.2),
                0.35,
                0.40,
            ),
        ] {
            let rpt = |x: f32, z: f32| Vec3::new(x, x, z);
            let ramp_m = NavMesh::from_polys(
                vec![
                    rpt(x_min, 0.0),
                    rpt(x_min, 4.0),
                    rpt(x_max, 4.0),
                    rpt(x_max, 0.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let short_cyl = NavObstacle::cylinder(2.0, 0.1);
            let r_start = rpt(0.5, 0.0);
            let r_fp = fp(&short_cyl, obs_pos, Quat::IDENTITY);
            assert!(
                r_fp.push_out_xz(r_start, 0.30).is_some(),
                "{label}: precondition failed — agent must overlap short cylinder"
            );
            let mut sr = default_sim(&app);
            sr.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(ramp_m);
            let ar = sr.world.spawn();
            sr.world.insert(ar, Transform::from_translation(r_start));
            sr.world.insert(ar, NavAgent::new(0.30, 2.0));
            let br = sr.world.spawn();
            sr.world
                .insert(br, Transform::from_translation(Vec3::new(-4.0, 0.0, 3.0)));
            sr.world.insert(br, short_cyl);
            sr.step().unwrap();
            sr.world
                .column_mut::<Transform>()
                .get_mut(br)
                .unwrap()
                .translation = obs_pos;
            sr.step().unwrap();
            let after_r = sr.world.column::<Transform>().get(ar).unwrap().translation;
            assert!(
                r_fp.push_out_xz(after_r, 0.30).is_none(),
                "{label}: sloped-edge vertical-band exit must clear in 1 tick, got {after_r:?}"
            );
            assert!(
                after_r.x >= expected_x_lo && after_r.x <= expected_x_hi,
                "{label}: must stop right at vertical exit [{expected_x_lo}, {expected_x_hi}], got {after_r:?}"
            );
            assert_eq!(
                sr.world
                    .try_resource::<NavTelemetry>()
                    .unwrap()
                    .max_agent_overlap,
                0.0,
                "{label}: max_agent_overlap must be 0.0"
            );
        }

        // Shallow elevated ramp `y = 100.0 + x / 128.0` where `s_exit_edge` lands directly on the
        // closed vertical-band boundary `y == 100.0_f32` (`y_hi_band == 100.0` uphill and
        // `y_lo_band == 100.0` downhill); `y_exit_s` must target the strict `next_up`/`next_down`
        // representable `f32` outside `[y_lo_band, y_hi_band]` and clear in 1 tick.
        for (label, obs_pos, start_x, expected_x_lo, expected_x_hi) in [
            (
                "shallow_elevated_uphill_closed_band",
                Vec3::new(-0.05, 99.0, 2.2),
                -0.02_f32,
                0.0_f32,
                0.02_f32,
            ),
            (
                "shallow_elevated_downhill_closed_band",
                Vec3::new(0.05, 101.0, 2.2),
                0.02_f32,
                -0.02_f32,
                0.0_f32,
            ),
        ] {
            let spt = |x: f32, z: f32| Vec3::new(x, 100.0 + x / 128.0, z);
            let shallow_m = NavMesh::from_polys(
                vec![spt(-4.0, 0.0), spt(-4.0, 4.0), spt(4.0, 4.0), spt(4.0, 0.0)],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            let band_cyl = NavObstacle::cylinder(2.0, 0.5);
            let sh_start = spt(start_x, 0.0);
            let sh_fp = fp(&band_cyl, obs_pos, Quat::IDENTITY);
            assert!(
                sh_fp.push_out_xz(sh_start, 0.30).is_some(),
                "{label}: precondition failed — agent must overlap obstacle"
            );
            assert!(
                sh_fp.push_out_xz(spt(0.0, 0.0), 0.30).is_some(),
                "{label}: precondition failed — exact closed vertical-band boundary y=100.0 must still block"
            );
            let mut ss = default_sim(&app);
            ss.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(shallow_m);
            let ash = ss.world.spawn();
            ss.world.insert(ash, Transform::from_translation(sh_start));
            ss.world.insert(ash, NavAgent::new(0.30, 2.0));
            let bsh = ss.world.spawn();
            ss.world.insert(
                bsh,
                Transform::from_translation(Vec3::new(-3.5, 100.0, 3.5)),
            );
            ss.world.insert(bsh, band_cyl);
            ss.step().unwrap();
            ss.world
                .column_mut::<Transform>()
                .get_mut(bsh)
                .unwrap()
                .translation = obs_pos;
            ss.step().unwrap();
            let after_sh = ss.world.column::<Transform>().get(ash).unwrap().translation;
            assert!(
                sh_fp.push_out_xz(after_sh, 0.30).is_none(),
                "{label}: shallow elevated closed vertical-band exit must clear in 1 tick, got {after_sh:?}"
            );
            assert!(
                after_sh.x >= expected_x_lo && after_sh.x <= expected_x_hi,
                "{label}: must stop right outside closed vertical band [{expected_x_lo}, {expected_x_hi}], got {after_sh:?}"
            );
            assert_eq!(
                ss.world
                    .try_resource::<NavTelemetry>()
                    .unwrap()
                    .max_agent_overlap,
                0.0,
                "{label}: max_agent_overlap must be 0.0"
            );
        }
    }

    // 8. Multi-obstacle wedge push-out (clear escape) + `Obstacles::visit` indexed-vs-direct
    //    parity with `>= 64` sparse cylinders triggering the #320 sub-ULP round-inward path.
    {
        let mesh = NavMesh::from_polys(
            vec![
                p(-120.0, -120.0),
                p(-120.0, 120.0),
                p(120.0, 120.0),
                p(120.0, -120.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        // 8a. Multi-obstacle wedge: two overlapping cylinders with a clear `+X` escape.
        let mut sw = default_sim(&app);
        sw.world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh.clone());
        let aw = sw.world.spawn();
        sw.world
            .insert(aw, Transform::from_translation(p(2.0, 0.0)));
        sw.world.insert(aw, NavAgent::new(0.30, 2.0));
        let ob_a = sw.world.spawn();
        let ob_b = sw.world.spawn();
        let cyl = NavObstacle::cylinder(2.0, 1.0);
        sw.world
            .insert(ob_a, Transform::from_translation(p(-5.0, 1.0)));
        sw.world.insert(ob_a, cyl.clone());
        sw.world
            .insert(ob_b, Transform::from_translation(p(-5.0, -1.0)));
        sw.world.insert(ob_b, cyl.clone());
        sw.step().unwrap();
        assert!(
            fp(&cyl, p(0.0, 0.4), Quat::IDENTITY)
                .push_out_xz(p(2.0, 0.0), 0.30)
                .is_some()
        );
        assert!(
            fp(&cyl, p(0.0, -0.4), Quat::IDENTITY)
                .push_out_xz(p(2.0, 0.0), 0.30)
                .is_some()
        );
        sw.world
            .column_mut::<Transform>()
            .get_mut(ob_a)
            .unwrap()
            .translation = p(0.0, 0.4);
        sw.world
            .column_mut::<Transform>()
            .get_mut(ob_b)
            .unwrap()
            .translation = p(0.0, -0.4);
        sw.step().unwrap();
        let after_w = sw.world.column::<Transform>().get(aw).unwrap().translation;
        assert!(
            fp(&cyl, p(0.0, 0.4), Quat::IDENTITY)
                .push_out_xz(after_w, 0.30)
                .is_none()
        );
        assert!(
            fp(&cyl, p(0.0, -0.4), Quat::IDENTITY)
                .push_out_xz(after_w, 0.30)
                .is_none()
        );
        assert_eq!(
            sw.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0
        );
        sw.world
            .column_mut::<NavAgent>()
            .get_mut(aw)
            .unwrap()
            .set_target(p(8.0, 0.0));
        sw.steps(600).unwrap();
        assert_eq!(
            sw.world.column::<NavAgent>().get(aw).unwrap().status,
            NavAgentStatus::Arrived
        );

        // 8b. Indexed (`>= 64` sparse cylinders, `>= 4` agents with `r <= 2.0`) vs direct
        //     (`1` cylinder, `1` agent) bit-exact parity on the exact #320 sub-ULP push-out.
        let run_sparse = |with_fillers: bool| -> Vec3 {
            let mut s = default_sim(&app);
            s.world
                .try_opaque_mut::<NavMesh>()
                .unwrap()
                .replace(mesh.clone());
            let target_agent = s.world.spawn();
            s.world
                .insert(target_agent, Transform::from_translation(p(2.125, 0.0)));
            s.world.insert(target_agent, NavAgent::new(0.30, 2.0));
            if with_fillers {
                // 3 extra distant agents so `Obstacles::new` enables its spatial index.
                for i in 0..3 {
                    let extra = s.world.spawn();
                    s.world.insert(
                        extra,
                        Transform::from_translation(p(-100.0 + (i as f32) * 10.0, -100.0)),
                    );
                    s.world.insert(extra, NavAgent::new(0.30, 2.0));
                }
                // 64 distant sparse cylinders (`r <= 4.0`): together with the active cylinder at
                // `x = 0`, the 65 obstacles occupy 8 distinct X stripes (`{0, 3, 4, 6, 7, 9, 10, 13}`
                // mod 16) with peak 4-stripe window `24 <= 32` (`lanes::STRIPES` budget), so
                // `Obstacles::new` enables its spatial index.
                for i in 0..64 {
                    let row = (i / 8) as f32;
                    let col = (i % 8) as f32;
                    let fx = -96.0 + col * 24.0;
                    let fz = 32.0 + row * 12.0;
                    let fe = s.world.spawn();
                    s.world.insert(fe, Transform::from_translation(p(fx, fz)));
                    s.world.insert(fe, NavObstacle::cylinder(1.0, 1.0));
                }
            }
            let b = s.world.spawn();
            s.world.insert(b, Transform::from_translation(p(-1.0, 0.0)));
            s.world.insert(b, NavObstacle::cylinder(2.0, 1.0));
            s.step().unwrap();
            assert!(
                fp(&cyl, p(0.0, 0.0), Quat::IDENTITY)
                    .push_out_xz(p(2.125, 0.0), 0.30)
                    .is_some()
            );
            s.world
                .column_mut::<Transform>()
                .get_mut(b)
                .unwrap()
                .translation = p(0.0, 0.0);
            s.step().unwrap();
            assert_eq!(
                s.world
                    .try_resource::<NavTelemetry>()
                    .unwrap()
                    .max_agent_overlap,
                0.0
            );
            s.world
                .column::<Transform>()
                .get(target_agent)
                .unwrap()
                .translation
        };
        let direct_pos = run_sparse(false);
        let indexed_pos = run_sparse(true);
        assert_eq!(
            indexed_pos, direct_pos,
            "indexed 64+ sparse cylinder push-out must match direct path bit-for-bit"
        );
        assert!(
            fp(&cyl, p(0.0, 0.0), Quat::IDENTITY)
                .push_out_xz(indexed_pos, 0.30)
                .is_none()
        );
    }
}

#[test]
fn issue_329_simultaneous_multi_obstacle_escape_and_trapped_safety() {
    let mut app = App::new();
    app.tick_hz = 30;
    app.plugin(&scrim_nav::PLUGIN);
    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);

    // 1. Exact Issue #329 repro across (x=0, n=1), (x=0, n=2), (x=16, n=2), second cylinder
    //    `blocks_path = false`, reversed spawn order, and both 1-step & 60-step settling.
    for (label, x, count, second_blocks_path, reverse_order, settle_steps) in [
        ("x0_n1", 0.0_f32, 1usize, true, false, 60u32),
        ("x0_n2_60", 0.0, 2, true, false, 60),
        ("x0_n2_1", 0.0, 2, true, false, 1),
        ("x16_n2", 16.0, 2, true, false, 60),
        ("x0_n2_nonblocking_second", 0.0, 2, false, false, 60),
        ("x0_n2_reversed_order", 0.0, 2, true, true, 60),
    ] {
        let mut sim = default_sim(&app);
        let mesh = NavMesh::from_polys(
            vec![
                p(x - 9.0, -7.0),
                p(x - 9.0, 7.0),
                p(x + 9.0, 7.0),
                p(x + 9.0, -7.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(p(x, 0.0)));
        sim.world.insert(agent, NavAgent::new(0.3, 2.0));

        let mut bodies = vec![
            (p(x + 1.0, 2.6), 2.5_f32, true),
            (p(x, -0.5), 0.2_f32, second_blocks_path),
        ];
        bodies.truncate(count);
        if reverse_order {
            bodies.reverse();
        }
        let mut moved = Vec::new();
        let mut obs = Vec::new();
        for &(pos, r, blocks) in &bodies {
            let e = sim.world.spawn();
            let mut cyl = NavObstacle::cylinder(r, 1.0);
            cyl.blocks_path = blocks;
            sim.world
                .insert(e, Transform::from_translation(pos + Vec3::X * 4.0));
            obs.push(ObstacleFootprint::from_pose(
                pos,
                Quat::IDENTITY,
                cyl.kind,
                cyl.half_extents,
                blocks,
            ));
            sim.world.insert(e, cyl);
            moved.push((e, pos));
        }
        sim.step().unwrap();
        for (e, pos) in moved {
            sim.world
                .column_mut::<Transform>()
                .get_mut(e)
                .unwrap()
                .translation = pos;
        }
        sim.steps(u64::from(settle_steps)).unwrap();

        let start = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        for (oi, o) in obs.iter().enumerate() {
            assert!(
                o.push_out_xz(start, 0.3).is_none(),
                "{label}: settled start {start:?} still overlaps obs[{oi}]"
            );
        }
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: nonzero residual overlap after settling"
        );
        // Settled agent must remain stationary across extra idle ticks (zero drift).
        let pos_before_idle = start;
        sim.steps(10).unwrap();
        let pos_after_idle = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        assert_eq!(pos_after_idle, pos_before_idle, "{label}: settled drift");

        let goal = p(x - 5.0, 0.0);
        let mesh_ref = sim.world.try_opaque::<NavMesh>().unwrap();
        let query = PathQuery {
            agent_radius: 0.3,
            obstacles: &obs,
            ..Default::default()
        };
        let path = find_path(&mesh_ref, start, goal, &query).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "{label}: {path:?}");
        // Direct overlapping start queries must STILL be strictly rejected as Unreachable.
        if x == 0.0 && count == 2 && second_blocks_path && !reverse_order {
            let stuck_start = Vec3::new(-0.035_981_603, 0.0, -0.001_296_341_3);
            assert!(obs[0].push_out_xz(stuck_start, 0.3).is_some());
            let bad = find_path(&mesh_ref, stuck_start, goal, &query).unwrap();
            assert_eq!(bad.status, PathStatus::Unreachable);
        }
        drop(mesh_ref);

        sim.world
            .column_mut::<NavAgent>()
            .get_mut(agent)
            .unwrap()
            .set_target(goal);
        sim.steps(600).unwrap();
        let agents_col = sim.world.column::<NavAgent>();
        let ag = agents_col.get(agent).unwrap();
        assert_eq!(ag.status, NavAgentStatus::Arrived, "{label}: {ag:?}");
    }

    // 2. Simultaneous rotated Box–Cylinder and Box–Box wedges settle clear in 1 tick and walk away.
    for (label, shape_a, rot_a, pos_a, shape_b, rot_b, pos_b) in [
        (
            "box_cylinder_wedge",
            NavObstacle::cuboid(1.5, 1.0, 0.6),
            scrim_math::spatial::quat_from_rotation_y(-0.35),
            p(0.6, 1.0),
            NavObstacle::cylinder(0.4, 1.0),
            Quat::IDENTITY,
            p(0.0, -0.65),
        ),
        (
            "box_box_wedge",
            NavObstacle::cuboid(1.5, 1.0, 0.5),
            scrim_math::spatial::quat_from_rotation_y(-0.28),
            p(0.5, 0.9),
            NavObstacle::cuboid(1.5, 1.0, 0.5),
            scrim_math::spatial::quat_from_rotation_y(0.28),
            p(0.5, -0.9),
        ),
    ] {
        let fp_a =
            ObstacleFootprint::from_pose(pos_a, rot_a, shape_a.kind, shape_a.half_extents, true);
        let fp_b =
            ObstacleFootprint::from_pose(pos_b, rot_b, shape_b.kind, shape_b.half_extents, true);
        assert!(
            fp_a.push_out_xz(p(0.0, 0.0), 0.3).is_some(),
            "{label}: precondition failed — shape_a must genuinely overlap (0, 0)"
        );
        assert!(
            fp_b.push_out_xz(p(0.0, 0.0), 0.3).is_some(),
            "{label}: precondition failed — shape_b must genuinely overlap (0, 0)"
        );

        let mut sim = default_sim(&app);
        let mesh = NavMesh::from_polys(
            vec![p(-9.0, -7.0), p(-9.0, 7.0), p(9.0, 7.0), p(9.0, -7.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(p(0.0, 0.0)));
        sim.world.insert(agent, NavAgent::new(0.3, 2.0));
        let ea = sim.world.spawn();
        sim.world.insert(
            ea,
            Transform {
                translation: pos_a + Vec3::X * 5.0,
                rotation: rot_a,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(ea, shape_a.clone());
        let eb = sim.world.spawn();
        sim.world.insert(
            eb,
            Transform {
                translation: pos_b + Vec3::X * 5.0,
                rotation: rot_b,
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(eb, shape_b.clone());
        sim.step().unwrap();
        sim.world
            .column_mut::<Transform>()
            .get_mut(ea)
            .unwrap()
            .translation = pos_a;
        sim.world
            .column_mut::<Transform>()
            .get_mut(eb)
            .unwrap()
            .translation = pos_b;
        // Must resolve both overlapping obstacles in 1 tick.
        sim.step().unwrap();
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: residual overlap after 1 settle tick"
        );
        sim.world
            .column_mut::<NavAgent>()
            .get_mut(agent)
            .unwrap()
            .set_target(p(-5.0, 0.0));
        sim.steps(300).unwrap();
        assert_eq!(
            sim.world.column::<NavAgent>().get(agent).unwrap().status,
            NavAgentStatus::Arrived,
            "{label}"
        );
    }

    // 3. Wall-assisted multi-obstacle escape: wall at `z = 0.0` (`z <= 0.0` walkable) with two
    //    rotated boxes (`wb0` pushing `-Z`, exiting `z = 0.0` at `x = -1.00`; `wb1` pushing `+Z`
    //    into the wall, exiting `z = 0.0` at `x = -0.691`). Pass 0's single-obstacle wall slide on
    //    `wb1` stops at `(-0.691, 0.0)` strictly inside `wb0`, so Passes 0..2 stall overlapping
    //    `wb0` with `wb1` 1-ULP grazing near `(-0.794, -0.008)`. Section 1a's bisector points off
    //    the wall (`+Z`), Section 1b has no clear blockers, and Section 2 has zero circle-circle
    //    corners, so ONLY Section 3's wall-tangent escape along `z = 0.0` clears both in 1 tick
    //    at `x <= -1.00`.
    {
        let mut sim = default_sim(&app);
        let mesh = NavMesh::from_polys(
            vec![p(-9.0, -7.0), p(-9.0, 0.0), p(9.0, 0.0), p(9.0, -7.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(p(0.0, 0.0)));
        sim.world.insert(agent, NavAgent::new(0.3, 2.0));
        let e0 = sim.world.spawn();
        sim.world.insert(
            e0,
            Transform {
                translation: p(5.0, 0.7332121),
                rotation: scrim_math::spatial::quat_from_rotation_y(0.41151684),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(e0, NavObstacle::cuboid(2.0, 1.0, 0.5));
        let e1 = sim.world.spawn();
        sim.world.insert(
            e1,
            Transform {
                translation: p(5.0, -0.75),
                rotation: scrim_math::spatial::quat_from_rotation_y(-0.0800856),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(e1, NavObstacle::cuboid(2.0, 1.0, 0.5));
        sim.step().unwrap();
        sim.world
            .column_mut::<Transform>()
            .get_mut(e0)
            .unwrap()
            .translation = p(-0.68, 0.7332121);
        sim.world
            .column_mut::<Transform>()
            .get_mut(e1)
            .unwrap()
            .translation = p(-0.036, -0.75);
        // Precondition (Pass 5 P1 #2): verify `wb1`'s own Pass-0 wall exit (`x ≈ -0.691, z = 0`)
        // lies strictly inside `wb0` (so sequential passes genuinely stall before Section 3).
        let wb0_fp = ObstacleFootprint::from_pose(
            p(-0.68, 0.7332121),
            scrim_math::spatial::quat_from_rotation_y(0.41151684),
            ObstacleShape::Box,
            Vec3::new(2.0, 1.0, 0.5),
            true,
        );
        assert!(
            wb0_fp.push_out_xz(p(-0.692, 0.0), 0.3).is_some(),
            "wb1's single-obstacle wall exit must stay strictly inside wb0"
        );
        // Must escape strictly along the wall in 1 tick via Section 3 wall-tangent slide.
        sim.step().unwrap();
        let settled = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        assert!(
            settled.z <= 0.0 && settled.z >= -1e-4,
            "expected wall-tangent landing on z=0.0, got {settled:?}"
        );
        assert!(
            settled.x <= -0.999 && settled.x >= -1.05,
            "expected Section 3 wall-tangent exit past wb0 on z=0.0 (x ≈ -1.00), got {settled:?}"
        );
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "wall-assisted multi-obstacle escape must clear in 1 tick"
        );
        sim.world
            .column_mut::<NavAgent>()
            .get_mut(agent)
            .unwrap()
            .set_target(p(-5.0, -1.0));
        sim.steps(300).unwrap();
        assert_eq!(
            sim.world.column::<NavAgent>().get(agent).unwrap().status,
            NavAgentStatus::Arrived
        );
    }

    // 4. Sloped ramps: (4a) elevated sloped ramp (`y = 5000 + 0.1 * x`, `ULP(y) >> ULP(x)`)
    //    clears both cylinders including `closest_point_on_poly` re-projection in 1 settle tick
    //    and immediately reaches the target; (4b) origin-level sloped ramp (`y = 0.15 * x`)
    //    stays clear across 10 settle ticks and reaches the target.
    for (label, y0, slope, settle_ticks) in [
        ("elevated_ramp_y5000", 5000.0_f32, 0.1_f32, 1_u64),
        ("origin_ramp_15pct", 0.0_f32, 0.15_f32, 10_u64),
    ] {
        let mut sim = default_sim(&app);
        let y_at = |x: f32| y0 + slope * x;
        let mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-9.0, y_at(-9.0), -7.0),
                Vec3::new(-9.0, y_at(-9.0), 7.0),
                Vec3::new(9.0, y_at(9.0), 7.0),
                Vec3::new(9.0, y_at(9.0), -7.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(Vec3::new(0.0, y0, 0.0)));
        sim.world.insert(agent, NavAgent::new(0.3, 2.0));
        let e0 = sim.world.spawn();
        sim.world
            .insert(e0, Transform::from_translation(Vec3::new(5.0, y0, 2.6)));
        sim.world.insert(e0, NavObstacle::cylinder(2.5, 4.0));
        let e1 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(Vec3::new(5.0, y0, -0.5)));
        sim.world.insert(e1, NavObstacle::cylinder(0.2, 4.0));
        sim.step().unwrap();
        sim.world
            .column_mut::<Transform>()
            .get_mut(e0)
            .unwrap()
            .translation = Vec3::new(1.0, y0, 2.6);
        sim.world
            .column_mut::<Transform>()
            .get_mut(e1)
            .unwrap()
            .translation = Vec3::new(0.0, y0, -0.5);
        sim.steps(settle_ticks).unwrap();
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "{label}: expected zero overlap after settle"
        );
        let ramp_start = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        let goal = Vec3::new(-5.0, y_at(-5.0), 0.0);
        let ramp_obs = [
            ObstacleFootprint::from_pose(
                Vec3::new(1.0, y0, 2.6),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(2.5, 4.0, 2.5),
                true,
            ),
            ObstacleFootprint::from_pose(
                Vec3::new(0.0, y0, -0.5),
                Quat::IDENTITY,
                ObstacleShape::Cylinder,
                Vec3::new(0.2, 4.0, 0.2),
                true,
            ),
        ];
        let ramp_path = {
            let mesh_ref = sim.world.try_opaque::<NavMesh>().unwrap();
            find_path(
                &mesh_ref,
                ramp_start,
                goal,
                &PathQuery {
                    agent_radius: 0.3,
                    obstacles: &ramp_obs,
                    ..PathQuery::default()
                },
            )
            .unwrap()
        };
        assert_eq!(
            ramp_path.status,
            PathStatus::Complete,
            "{label}: direct find_path from settled ramp_start={ramp_start:?} must be Complete"
        );
        sim.world
            .column_mut::<NavAgent>()
            .get_mut(agent)
            .unwrap()
            .set_target(goal);
        sim.steps(300).unwrap();
        let ramp_end = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        let ramp_agents = sim.world.column::<NavAgent>();
        let ramp_ag = ramp_agents.get(agent).unwrap();
        assert_eq!(
            ramp_ag.status,
            NavAgentStatus::Arrived,
            "{label}: ramp_start={ramp_start:?} ramp_end={ramp_end:?} agent={ramp_ag:?}"
        );
    }

    // 5. Three-obstacle arcs (open escape via Round-2 clear-blocker tangent discovery and P1 #2
    //    cylinder triple) vs closed 3-cylinder trapped pocket (zero drift over 60 ticks, remains
    //    `Unreachable`).
    {
        // 5a-1: Two rotated boxes (`ba0`, `ba1`) form an acute `-X` wedge whose 3 sequential passes
        //       leave the agent overlapping `ba0` near `(-0.658, +0.040)` while clear cylinder
        //       `C2(-0.95, +0.42, r=0.15)` is untouched (`dist = 0.479 > 0.45`) yet blocks the
        //       straight Round-1 bisector exit (`dist = 0.395 < 0.45`). Round 2 must discover `C2`
        //       as a clear blocker and escape downward-left via its supporting tangent in 1 tick.
        let mut sim = default_sim(&app);
        let mesh = NavMesh::from_polys(
            vec![p(-9.0, -7.0), p(-9.0, 7.0), p(9.0, 7.0), p(9.0, -7.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(p(0.0, 0.0)));
        sim.world.insert(agent, NavAgent::new(0.3, 2.0));
        let ba0 = sim.world.spawn();
        sim.world.insert(
            ba0,
            Transform {
                translation: p(5.0, 0.7332121),
                rotation: scrim_math::spatial::quat_from_rotation_y(0.41151684),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(ba0, NavObstacle::cuboid(2.0, 1.0, 0.5));
        let ba1 = sim.world.spawn();
        sim.world.insert(
            ba1,
            Transform {
                translation: p(5.0, -0.7332121),
                rotation: scrim_math::spatial::quat_from_rotation_y(-0.41151684),
                scale: Vec3::ONE,
            },
        );
        sim.world.insert(ba1, NavObstacle::cuboid(2.0, 1.0, 0.5));
        let c2 = sim.world.spawn();
        sim.world
            .insert(c2, Transform::from_translation(p(5.0, 0.42)));
        sim.world.insert(c2, NavObstacle::cylinder(0.15, 1.0));
        sim.step().unwrap();
        sim.world
            .column_mut::<Transform>()
            .get_mut(ba0)
            .unwrap()
            .translation = p(-0.43, 0.7332121);
        sim.world
            .column_mut::<Transform>()
            .get_mut(ba1)
            .unwrap()
            .translation = p(-0.43, -0.7332121);
        sim.world
            .column_mut::<Transform>()
            .get_mut(c2)
            .unwrap()
            .translation = p(-0.95, 0.42);
        sim.step().unwrap();
        let settled_5a = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        assert_eq!(
            sim.world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "Round-2 clear-blocker tangent escape must settle clear in 1 tick (pos={settled_5a:?})"
        );
        assert!(
            settled_5a.x < -0.75 && settled_5a.z < 0.03,
            "expected downward-left tangent exit past wedge around C2, got {settled_5a:?}"
        );
        sim.world
            .column_mut::<NavAgent>()
            .get_mut(agent)
            .unwrap()
            .set_target(p(-5.0, -2.0));
        sim.steps(300).unwrap();
        assert_eq!(
            sim.world.column::<NavAgent>().get(agent).unwrap().status,
            NavAgentStatus::Arrived
        );

        // 5a-2: Pass 2 P1 #2 cylinder triple (`C0(0.6, 0.05, r=0.5)`, `C1(0.6, -0.05, r=0.5)`,
        //       `C2(-0.45, 0.0, r=0.1)`): clear blocker `C2` must not falsely close the open cone.
        let mut sim_p2 = default_sim(&app);
        let mesh_p2 = NavMesh::from_polys(
            vec![p(-9.0, -7.0), p(-9.0, 7.0), p(9.0, 7.0), p(9.0, -7.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim_p2
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh_p2);
        let ap2 = sim_p2.world.spawn();
        sim_p2
            .world
            .insert(ap2, Transform::from_translation(p(0.0, 0.0)));
        sim_p2.world.insert(ap2, NavAgent::new(0.3, 2.0));
        let mut p2_ents = Vec::new();
        for &(pos, r) in &[
            (p(0.6, 0.05), 0.5_f32),
            (p(0.6, -0.05), 0.5),
            (p(-0.45, 0.0), 0.1),
        ] {
            let e = sim_p2.world.spawn();
            sim_p2
                .world
                .insert(e, Transform::from_translation(pos + Vec3::X * 5.0));
            sim_p2.world.insert(e, NavObstacle::cylinder(r, 1.0));
            p2_ents.push((e, pos));
        }
        sim_p2.step().unwrap();
        for (e, pos) in p2_ents {
            sim_p2
                .world
                .column_mut::<Transform>()
                .get_mut(e)
                .unwrap()
                .translation = pos;
        }
        sim_p2.step().unwrap();
        assert_eq!(
            sim_p2
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap,
            0.0,
            "P1 #2 triple must escape cleanly in 1 tick without closing the open cone"
        );
        sim_p2
            .world
            .column_mut::<NavAgent>()
            .get_mut(ap2)
            .unwrap()
            .set_target(p(-5.0, -2.0));
        sim_p2.steps(300).unwrap();
        assert_eq!(
            sim_p2.world.column::<NavAgent>().get(ap2).unwrap().status,
            NavAgentStatus::Arrived
        );

        // 5b: Genuinely trapped 3-cylinder triangle pocket: must not drift or teleport out.
        let mut sim_t = default_sim(&app);
        let mesh_t = NavMesh::from_polys(
            vec![p(-9.0, -7.0), p(-9.0, 7.0), p(9.0, 7.0), p(9.0, -7.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim_t
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh_t);
        let at = sim_t.world.spawn();
        sim_t
            .world
            .insert(at, Transform::from_translation(p(0.0, 0.0)));
        sim_t.world.insert(at, NavAgent::new(0.3, 2.0));
        let trap = [p(0.6, 0.9), p(0.6, -0.9), p(-0.95, 0.0)];
        let mut trap_ents = Vec::new();
        for &pos in &trap {
            let e = sim_t.world.spawn();
            sim_t
                .world
                .insert(e, Transform::from_translation(pos + Vec3::X * 5.0));
            sim_t.world.insert(e, NavObstacle::cylinder(0.85, 1.0));
            trap_ents.push((e, pos));
        }
        sim_t.step().unwrap();
        for (e, pos) in trap_ents {
            sim_t
                .world
                .column_mut::<Transform>()
                .get_mut(e)
                .unwrap()
                .translation = pos;
        }
        sim_t.steps(10).unwrap();
        let trapped_pos = sim_t
            .world
            .column::<Transform>()
            .get(at)
            .unwrap()
            .translation;
        assert!(
            sim_t
                .world
                .try_resource::<NavTelemetry>()
                .unwrap()
                .max_agent_overlap
                > 0.0
        );
        sim_t
            .world
            .column_mut::<NavAgent>()
            .get_mut(at)
            .unwrap()
            .set_target(p(-5.0, 0.0));
        sim_t.steps(60).unwrap();
        let trapped_after = sim_t
            .world
            .column::<Transform>()
            .get(at)
            .unwrap()
            .translation;
        assert_eq!(
            trapped_after, trapped_pos,
            "genuinely trapped agent must not drift"
        );
        assert_eq!(
            sim_t.world.column::<NavAgent>().get(at).unwrap().status,
            NavAgentStatus::Unreachable
        );
    }

    // 6. Chasm isolation: two-cylinder wedge pointing directly off a cliff edge (`x >= 0.0`
    //    walkable, `x <= -0.02` disconnected island across chasm) must NEVER jump the chasm.
    {
        let mut sim = default_sim(&app);
        let mesh = NavMesh::from_polys(
            vec![
                p(0.0, -7.0),
                p(0.0, 7.0),
                p(9.0, 7.0),
                p(9.0, -7.0),
                p(-9.0, -7.0),
                p(-9.0, 7.0),
                p(-0.02, 7.0),
                p(-0.02, -7.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![4, 5, 6, 7]),
            ],
        )
        .unwrap();
        sim.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
        let agent = sim.world.spawn();
        sim.world
            .insert(agent, Transform::from_translation(p(0.0, 0.0)));
        sim.world.insert(agent, NavAgent::new(0.3, 2.0));
        let e0 = sim.world.spawn();
        sim.world
            .insert(e0, Transform::from_translation(p(5.0, 2.6)));
        sim.world.insert(e0, NavObstacle::cylinder(2.5, 1.0));
        let e1 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(p(5.0, -0.5)));
        sim.world.insert(e1, NavObstacle::cylinder(0.2, 1.0));
        sim.step().unwrap();
        sim.world
            .column_mut::<Transform>()
            .get_mut(e0)
            .unwrap()
            .translation = p(1.0, 2.6);
        sim.world
            .column_mut::<Transform>()
            .get_mut(e1)
            .unwrap()
            .translation = p(0.0, -0.5);
        sim.steps(20).unwrap();
        let cliff_pos = sim
            .world
            .column::<Transform>()
            .get(agent)
            .unwrap()
            .translation;
        assert!(
            cliff_pos.x >= 0.0,
            "multi-obstacle escape must never cross a navmesh chasm: {cliff_pos:?}"
        );
    }

    // 7. Indexed 64+ sparse cylinders vs direct path bit-exact parity on the exact #329 pair.
    {
        let run_329_sparse = |with_fillers: bool| -> Vec3 {
            let mut s = default_sim(&app);
            let mesh = NavMesh::from_polys(
                vec![
                    p(-120.0, -120.0),
                    p(-120.0, 120.0),
                    p(120.0, 120.0),
                    p(120.0, -120.0),
                ],
                &[PolyInput::new(vec![0, 1, 2, 3])],
            )
            .unwrap();
            s.world.try_opaque_mut::<NavMesh>().unwrap().replace(mesh);
            let target_agent = s.world.spawn();
            s.world
                .insert(target_agent, Transform::from_translation(p(0.0, 0.0)));
            s.world.insert(target_agent, NavAgent::new(0.3, 2.0));
            if with_fillers {
                for i in 0..3 {
                    let extra = s.world.spawn();
                    s.world.insert(
                        extra,
                        Transform::from_translation(p(-100.0 + (i as f32) * 10.0, -100.0)),
                    );
                    s.world.insert(extra, NavAgent::new(0.3, 2.0));
                }
                for i in 0..64 {
                    let row = (i / 8) as f32;
                    let col = (i % 8) as f32;
                    let fe = s.world.spawn();
                    s.world.insert(
                        fe,
                        Transform::from_translation(p(-96.0 + col * 24.0, 32.0 + row * 12.0)),
                    );
                    s.world.insert(fe, NavObstacle::cylinder(0.4, 1.0));
                }
            }
            let e0 = s.world.spawn();
            s.world.insert(e0, Transform::from_translation(p(5.0, 2.6)));
            s.world.insert(e0, NavObstacle::cylinder(2.5, 1.0));
            let e1 = s.world.spawn();
            s.world
                .insert(e1, Transform::from_translation(p(4.0, -0.5)));
            s.world.insert(e1, NavObstacle::cylinder(0.2, 1.0));
            s.step().unwrap();
            s.world
                .column_mut::<Transform>()
                .get_mut(e0)
                .unwrap()
                .translation = p(1.0, 2.6);
            s.world
                .column_mut::<Transform>()
                .get_mut(e1)
                .unwrap()
                .translation = p(0.0, -0.5);
            s.steps(10).unwrap();
            assert_eq!(
                s.world
                    .try_resource::<NavTelemetry>()
                    .unwrap()
                    .max_agent_overlap,
                0.0
            );
            s.world
                .column::<Transform>()
                .get(target_agent)
                .unwrap()
                .translation
        };
        let direct = run_329_sparse(false);
        let indexed = run_329_sparse(true);
        assert_eq!(
            indexed, direct,
            "indexed 64+ sparse multi-cylinder escape must match direct bit-for-bit"
        );
    }

    // 8. Genuinely trapped 2-cylinder antiparallel head-on pinch and sealed wall+box pocket:
    //    must never drift, teleport, or deepen overlap over 60 ticks, and must stay `Unreachable`.
    {
        // 8a: Coaxial antiparallel 2-cylinder head-on pinch.
        let mut sim_p = default_sim(&app);
        let mesh_p = NavMesh::from_polys(
            vec![p(-9.0, -7.0), p(-9.0, 7.0), p(9.0, 7.0), p(9.0, -7.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim_p
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh_p);
        let ap = sim_p.world.spawn();
        sim_p
            .world
            .insert(ap, Transform::from_translation(p(0.0, 0.0)));
        sim_p.world.insert(ap, NavAgent::new(0.3, 2.0));
        let pa = sim_p.world.spawn();
        sim_p
            .world
            .insert(pa, Transform::from_translation(p(-0.5, 0.0)));
        sim_p.world.insert(pa, NavObstacle::cylinder(0.5, 1.0));
        let pb = sim_p.world.spawn();
        sim_p
            .world
            .insert(pb, Transform::from_translation(p(0.5, 0.0)));
        sim_p.world.insert(pb, NavObstacle::cylinder(0.5, 1.0));
        sim_p.step().unwrap();
        let pos_after_1 = sim_p
            .world
            .column::<Transform>()
            .get(ap)
            .unwrap()
            .translation;
        let overlap_after_1 = sim_p
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap;
        assert!(
            overlap_after_1 > 0.0,
            "antiparallel pinch must remain overlapping"
        );
        sim_p.steps(60).unwrap();
        let pos_after_61 = sim_p
            .world
            .column::<Transform>()
            .get(ap)
            .unwrap()
            .translation;
        let overlap_after_61 = sim_p
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap;
        assert!(
            (pos_after_61 - pos_after_1).length() < 1e-4,
            "antiparallel pinch must not drift: {pos_after_1:?} -> {pos_after_61:?}"
        );
        assert!(
            overlap_after_61 <= overlap_after_1 + 1e-4,
            "antiparallel pinch must not deepen overlap ({overlap_after_61} > {overlap_after_1})"
        );
        sim_p
            .world
            .column_mut::<NavAgent>()
            .get_mut(ap)
            .unwrap()
            .set_target(p(-5.0, 0.0));
        sim_p.steps(30).unwrap();
        assert_eq!(
            sim_p.world.column::<NavAgent>().get(ap).unwrap().status,
            NavAgentStatus::Unreachable
        );

        // 8b: Sealed wall+box corner pocket (`x in [0, 1], z in [0, 1]` with large boxes covering
        //     `[0, 1] × [0, 1]` around the agent at `(0.5, 0.5)`).
        let mut sim_wb = default_sim(&app);
        let mesh_wb = NavMesh::from_polys(
            vec![p(0.0, 0.0), p(0.0, 1.0), p(1.0, 1.0), p(1.0, 0.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        sim_wb
            .world
            .try_opaque_mut::<NavMesh>()
            .unwrap()
            .replace(mesh_wb);
        let awb = sim_wb.world.spawn();
        sim_wb
            .world
            .insert(awb, Transform::from_translation(p(0.5, 0.5)));
        sim_wb.world.insert(awb, NavAgent::new(0.3, 2.0));
        let wb0 = sim_wb.world.spawn();
        sim_wb
            .world
            .insert(wb0, Transform::from_translation(p(0.5, 0.5)));
        sim_wb.world.insert(wb0, NavObstacle::cuboid(2.0, 1.0, 2.0));
        let wb1 = sim_wb.world.spawn();
        sim_wb
            .world
            .insert(wb1, Transform::from_translation(p(0.2, 0.2)));
        sim_wb.world.insert(wb1, NavObstacle::cuboid(2.0, 1.0, 2.0));
        sim_wb.step().unwrap();
        let wb_pos_1 = sim_wb
            .world
            .column::<Transform>()
            .get(awb)
            .unwrap()
            .translation;
        let wb_ov_1 = sim_wb
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap;
        assert!(
            wb_ov_1 > 0.0,
            "sealed wall+box pocket must remain overlapping"
        );
        sim_wb.steps(60).unwrap();
        let wb_pos_61 = sim_wb
            .world
            .column::<Transform>()
            .get(awb)
            .unwrap()
            .translation;
        let wb_ov_61 = sim_wb
            .world
            .try_resource::<NavTelemetry>()
            .unwrap()
            .max_agent_overlap;
        assert!(
            (wb_pos_61 - wb_pos_1).length() < 1e-4,
            "sealed wall+box pocket must not drift: {wb_pos_1:?} -> {wb_pos_61:?}"
        );
        assert!(
            wb_ov_61 <= wb_ov_1 + 1e-4,
            "sealed wall+box pocket must not deepen overlap ({wb_ov_61} > {wb_ov_1})"
        );
        sim_wb
            .world
            .column_mut::<NavAgent>()
            .get_mut(awb)
            .unwrap()
            .set_target(p(0.9, 0.9));
        sim_wb.steps(30).unwrap();
        assert_eq!(
            sim_wb.world.column::<NavAgent>().get(awb).unwrap().status,
            NavAgentStatus::Unreachable
        );
    }
}

#[test]
fn issue_335_unreachable_diagnostics_at_query_and_steering_time() {
    use scrim_math::hash::Fnv1a64;
    use scrim_nav::{
        MAX_NAV_UNREACHABLE_TRACE_SAMPLES, NavUnreachableTrace, UnreachableReason,
        attach_nav_unreachable_trace, attach_nav_unreachable_trace_with_limit,
        detach_nav_unreachable_trace, find_path_with_diagnostics, nav_unreachable_trace,
        nav_unreachable_trace_mut,
    };

    // 1. Exact Issue #335 five-row query reproducer table on a single 10 m square floor.
    let floor = NavMesh::from_polys(
        vec![
            Vec3::new(-5.0, 0.0, -5.0),
            Vec3::new(-5.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, -5.0),
        ],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .expect("build Issue #335 floor");

    let start_ok = Vec3::new(-3.0, 0.0, 0.0);
    let goal_ok = Vec3::new(3.0, 0.0, 0.0);
    let base_query = PathQuery {
        agent_radius: 0.3,
        max_vertical_snap: 2.0,
        ..Default::default()
    };
    let cyl_fp = |center: Vec3, blocks_path: bool| {
        let obs = NavObstacle::cylinder(0.5, 1.0);
        ObstacleFootprint::from_pose(
            center,
            Quat::IDENTITY,
            obs.kind,
            obs.half_extents,
            blocks_path,
        )
    };

    let expected_start_pt = nearest_point(&floor, start_ok, 2.0, base_query.area_mask)
        .unwrap()
        .expect("start snaps");
    let expected_goal_pt = nearest_point(&floor, goal_ok, 2.0, base_query.area_mask)
        .unwrap()
        .expect("goal snaps");

    // Row 1: None -> Complete, expansions = 1, reason = None.
    {
        let p_plain = find_path(&floor, start_ok, goal_ok, &base_query).unwrap();
        let (p_diag, reason) =
            find_path_with_diagnostics(&floor, start_ok, goal_ok, &base_query).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Complete);
        assert_eq!(p_diag.expansions, 1);
        assert_eq!(reason, None);
    }

    // Row 2: Start y = 3 -> StartSnapFailed, expansions = 0.
    {
        let s_high = Vec3::new(-3.0, 3.0, 0.0);
        let p_plain = find_path(&floor, s_high, goal_ok, &base_query).unwrap();
        let (p_diag, reason) =
            find_path_with_diagnostics(&floor, s_high, goal_ok, &base_query).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        assert_eq!(p_diag.expansions, 0);
        assert_eq!(reason, Some(UnreachableReason::StartSnapFailed));
        let r = reason.unwrap();
        assert_eq!(r.start_point(), None);
        assert_eq!(r.goal_point(), None);
        assert_eq!(r.obstacle_index(), None);
    }

    // Row 3: Goal y = 3 -> GoalSnapFailed { start_point }, expansions = 0.
    {
        let g_high = Vec3::new(3.0, 3.0, 0.0);
        let p_plain = find_path(&floor, start_ok, g_high, &base_query).unwrap();
        let (p_diag, reason) =
            find_path_with_diagnostics(&floor, start_ok, g_high, &base_query).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        assert_eq!(p_diag.expansions, 0);
        assert_eq!(
            reason,
            Some(UnreachableReason::GoalSnapFailed {
                start_point: expected_start_pt,
            })
        );
        let r = reason.unwrap();
        assert_eq!(r.start_point(), Some(expected_start_pt));
        assert_eq!(r.goal_point(), None);
        assert_eq!(r.obstacle_index(), None);
    }

    // Row 4: Cylinder at start -> StartObstructed { start_point, goal_point, obstacle_index: 0 }.
    {
        let obs = [cyl_fp(start_ok, true)];
        let q = PathQuery {
            obstacles: &obs,
            ..base_query
        };
        let p_plain = find_path(&floor, start_ok, goal_ok, &q).unwrap();
        let (p_diag, reason) = find_path_with_diagnostics(&floor, start_ok, goal_ok, &q).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        assert_eq!(p_diag.expansions, 0);
        assert_eq!(
            reason,
            Some(UnreachableReason::StartObstructed {
                start_point: expected_start_pt,
                goal_point: expected_goal_pt,
                obstacle_index: 0,
            })
        );
        let r = reason.unwrap();
        assert_eq!(r.start_point(), Some(expected_start_pt));
        assert_eq!(r.goal_point(), Some(expected_goal_pt));
        assert_eq!(r.obstacle_index(), Some(0));
    }

    // Row 5: Cylinder at goal -> GoalObstructed { start_point, goal_point, obstacle_index: 0 }.
    {
        let obs = [cyl_fp(goal_ok, true)];
        let q = PathQuery {
            obstacles: &obs,
            ..base_query
        };
        let p_plain = find_path(&floor, start_ok, goal_ok, &q).unwrap();
        let (p_diag, reason) = find_path_with_diagnostics(&floor, start_ok, goal_ok, &q).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        assert_eq!(p_diag.expansions, 0);
        assert_eq!(
            reason,
            Some(UnreachableReason::GoalObstructed {
                start_point: expected_start_pt,
                goal_point: expected_goal_pt,
                obstacle_index: 0,
            })
        );
        let r = reason.unwrap();
        assert_eq!(r.start_point(), Some(expected_start_pt));
        assert_eq!(r.goal_point(), Some(expected_goal_pt));
        assert_eq!(r.obstacle_index(), Some(0));
    }

    // 2. Remaining query branches, obstacle-index stability, Partial control, and error parity.
    // 2a. EmptyMesh (takes precedence even when area_mask == 0) & EmptyAreaMask.
    let empty_mesh = NavMesh::empty();
    let (p_empty, r_empty) = find_path_with_diagnostics(
        &empty_mesh,
        start_ok,
        goal_ok,
        &PathQuery {
            area_mask: 0,
            ..base_query
        },
    )
    .unwrap();
    assert_eq!(p_empty.status, PathStatus::Unreachable);
    assert_eq!(r_empty, Some(UnreachableReason::EmptyMesh));

    let (p_mask0, r_mask0) = find_path_with_diagnostics(
        &floor,
        start_ok,
        goal_ok,
        &PathQuery {
            area_mask: 0,
            ..base_query
        },
    )
    .unwrap();
    assert_eq!(p_mask0.status, PathStatus::Unreachable);
    assert_eq!(r_mask0, Some(UnreachableReason::EmptyAreaMask));

    // 2b. Multi-obstacle canonical index attribution: non-blocking index 0 (`blocks_path = false`)
    //     and far index 1 are skipped; lowest covering blocking index `2` wins over `3`, and
    //     StartObstructed takes precedence when both start and goal are covered.
    {
        let obs = [
            cyl_fp(start_ok, false),
            cyl_fp(Vec3::new(0.0, 0.0, 4.0), true),
            cyl_fp(start_ok, true),
            cyl_fp(start_ok, true),
            cyl_fp(goal_ok, true),
        ];
        let q = PathQuery {
            obstacles: &obs,
            ..base_query
        };
        let (p_both, r_both) = find_path_with_diagnostics(&floor, start_ok, goal_ok, &q).unwrap();
        assert_eq!(p_both.status, PathStatus::Unreachable);
        assert_eq!(
            r_both,
            Some(UnreachableReason::StartObstructed {
                start_point: expected_start_pt,
                goal_point: expected_goal_pt,
                obstacle_index: 2,
            })
        );
    }

    // 2c. Multi-polygon chain (4 adjacent quads along X): test GoalObstructed on a different
    //     polygon, Partial budget control (both obstacle-free and obstacle-aware -> reason=None),
    //     and obstacle-sealed NoRoute (`active_obstacle_count >= 1`).
    let chain = NavMesh::from_polys(
        vec![
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(2.0, 0.0, -2.0),
            Vec3::new(4.0, 0.0, 2.0),
            Vec3::new(4.0, 0.0, -2.0),
            Vec3::new(6.0, 0.0, 2.0),
            Vec3::new(6.0, 0.0, -2.0),
            Vec3::new(8.0, 0.0, 2.0),
            Vec3::new(8.0, 0.0, -2.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![3, 2, 4, 5]),
            PolyInput::new(vec![5, 4, 6, 7]),
            PolyInput::new(vec![7, 6, 8, 9]),
        ],
    )
    .expect("build 4-poly chain");
    let chain_start = Vec3::new(1.0, 0.0, 0.0);
    let chain_goal = Vec3::new(7.0, 0.0, 0.0);

    // Different-polygon GoalObstructed (non-blocking at index 0, blocking at goal at index 1).
    {
        let obs = [cyl_fp(chain_goal, false), cyl_fp(chain_goal, true)];
        let q = PathQuery {
            obstacles: &obs,
            ..base_query
        };
        let (p_plain, (p_diag, reason)) = (
            find_path(&chain, chain_start, chain_goal, &q).unwrap(),
            find_path_with_diagnostics(&chain, chain_start, chain_goal, &q).unwrap(),
        );
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        match reason {
            Some(UnreachableReason::GoalObstructed {
                start_point,
                goal_point,
                obstacle_index,
            }) => {
                assert_ne!(start_point.poly, goal_point.poly);
                assert_eq!(obstacle_index, 1);
            }
            other => panic!("expected cross-poly GoalObstructed, got {other:?}"),
        }
    }

    // Partial expansion-budget controls (obstacle-free AND obstacle-aware): reason MUST be None.
    {
        let q_part_free = PathQuery {
            max_expansions: 2,
            ..base_query
        };
        let p_plain = find_path(&chain, chain_start, chain_goal, &q_part_free).unwrap();
        let (p_diag, reason) =
            find_path_with_diagnostics(&chain, chain_start, chain_goal, &q_part_free).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Partial);
        assert_eq!(p_diag.expansions, 2);
        assert_eq!(reason, None);

        let far_obs = [cyl_fp(Vec3::new(4.0, 0.0, 1.8), true)];
        let q_part_obs = PathQuery {
            max_expansions: 2,
            obstacles: &far_obs,
            ..base_query
        };
        let p_plain_o = find_path(&chain, chain_start, chain_goal, &q_part_obs).unwrap();
        let (p_diag_o, reason_o) =
            find_path_with_diagnostics(&chain, chain_start, chain_goal, &q_part_obs).unwrap();
        assert_eq!(p_diag_o, p_plain_o);
        assert_eq!(p_diag_o.status, PathStatus::Partial);
        assert_eq!(p_diag_o.expansions, 2);
        assert_eq!(reason_o, None);
    }

    // Obstacle-sealed corridor -> NoRoute with active_obstacle_count == 1 and expansions >= 1.
    let no_route_obs_reason = {
        let wall_obs = NavObstacle::cuboid(0.5, 1.0, 2.5);
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(4.0, 0.0, 0.0),
            Quat::IDENTITY,
            wall_obs.kind,
            wall_obs.half_extents,
            true,
        )];
        let q = PathQuery {
            obstacles: &obs,
            ..base_query
        };
        let p_plain = find_path(&chain, chain_start, chain_goal, &q).unwrap();
        let (p_diag, reason) =
            find_path_with_diagnostics(&chain, chain_start, chain_goal, &q).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        assert!(p_diag.expansions >= 1);
        match reason {
            Some(
                r @ UnreachableReason::NoRoute {
                    start_point,
                    goal_point,
                    best_frontier_poly,
                    best_frontier_pos,
                    active_obstacle_count,
                },
            ) => {
                assert_eq!(start_point.poly, 0);
                assert_eq!(goal_point.poly, 3);
                assert!(best_frontier_poly < 3);
                assert!(best_frontier_pos.is_finite());
                assert_eq!(active_obstacle_count, 1);
                r
            }
            other => panic!("expected obstacle-sealed NoRoute, got {other:?}"),
        }
    };

    // Disconnected two-island mesh -> obstacle-free NoRoute (`active_obstacle_count == 0`).
    let islands = NavMesh::from_polys(
        vec![
            Vec3::new(-6.0, 0.0, -2.0),
            Vec3::new(-6.0, 0.0, 2.0),
            Vec3::new(-2.0, 0.0, 2.0),
            Vec3::new(-2.0, 0.0, -2.0),
            Vec3::new(2.0, 0.0, -2.0),
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(6.0, 0.0, 2.0),
            Vec3::new(6.0, 0.0, -2.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![4, 5, 6, 7]),
        ],
    )
    .expect("build disconnected islands");
    let no_route_free_reason = {
        let s = Vec3::new(-4.0, 0.0, 0.0);
        let g = Vec3::new(4.0, 0.0, 0.0);
        let p_plain = find_path(&islands, s, g, &base_query).unwrap();
        let (p_diag, reason) = find_path_with_diagnostics(&islands, s, g, &base_query).unwrap();
        assert_eq!(p_diag, p_plain);
        assert_eq!(p_diag.status, PathStatus::Unreachable);
        assert_eq!(p_diag.expansions, 1);
        match reason {
            Some(
                r @ UnreachableReason::NoRoute {
                    start_point,
                    goal_point,
                    best_frontier_poly,
                    best_frontier_pos,
                    active_obstacle_count,
                },
            ) => {
                assert_eq!(start_point.poly, 0);
                assert_eq!(goal_point.poly, 1);
                assert_eq!(best_frontier_poly, 0);
                assert_eq!(best_frontier_pos, start_point.pos);
                assert_eq!(active_obstacle_count, 0);
                r
            }
            other => panic!("expected obstacle-free NoRoute, got {other:?}"),
        }
    };

    // Validation error parity between `find_path` and `find_path_with_diagnostics`.
    for (s, g, q) in [
        (Vec3::new(f32::NAN, 0.0, 0.0), goal_ok, base_query.clone()),
        (
            start_ok,
            goal_ok,
            PathQuery {
                max_vertical_snap: -0.1,
                ..base_query
            },
        ),
        (
            start_ok,
            goal_ok,
            PathQuery {
                agent_radius: -0.1,
                ..base_query
            },
        ),
        (
            start_ok,
            goal_ok,
            PathQuery {
                max_expansions: 0,
                ..base_query
            },
        ),
    ] {
        let e1 = find_path(&floor, s, g, &q).unwrap_err();
        let e2 = find_path_with_diagnostics(&floor, s, g, &q).unwrap_err();
        assert_eq!(e1.code, "E-NAV");
        assert_eq!(e1, e2);
    }

    // Distinct cross-arch Fnv1a64 hashes across all UnreachableReason variants.
    let all_reasons = [
        UnreachableReason::EmptyMesh,
        UnreachableReason::EmptyAreaMask,
        UnreachableReason::StartSnapFailed,
        UnreachableReason::GoalSnapFailed {
            start_point: expected_start_pt,
        },
        UnreachableReason::StartObstructed {
            start_point: expected_start_pt,
            goal_point: expected_goal_pt,
            obstacle_index: 0,
        },
        UnreachableReason::GoalObstructed {
            start_point: expected_start_pt,
            goal_point: expected_goal_pt,
            obstacle_index: 0,
        },
        no_route_free_reason,
        no_route_obs_reason,
    ];
    let mut hashes = std::collections::BTreeSet::new();
    for r in all_reasons {
        let mut h = Fnv1a64::new();
        r.hash_into(&mut h);
        assert!(hashes.insert(h.finish()), "duplicate reason hash for {r:?}");
    }

    // 3. Steering-time `NavUnreachableTrace` end-to-end: hash/snapshot/layout_id invisibility,
    //    all failure reasons + obstacle Entity mapping + canonical Entity ordering under non-zero
    //    repath_cursor + periodic repath `emitted_event` flag + pause + restore + ring eviction.
    let build_steering_world = |mesh: NavMesh| {
        let app = nav_app(30);
        let mut sim = default_sim(&app);
        sim.world.opaque_mut::<NavMesh>().replace(mesh);
        {
            let mut cfg = sim.world.resource_mut::<NavConfig>();
            cfg.max_vertical_snap = 2.0;
            cfg.max_repaths_per_tick = 16;
            cfg.max_astar_expansions = 64;
        }
        // Spawn a non-blocking obstacle first so ECS Entity -> obstacle_index mapping is
        // non-trivial (blocking obstacles sit at indices 1, 2, 3 in sorted `obstacles`).
        let obs_non_blocking = sim.world.spawn();
        sim.world.insert(
            obs_non_blocking,
            Transform::from_translation(Vec3::new(-4.0, 0.0, -1.0)),
        );
        let mut nb = NavObstacle::cylinder(0.5, 1.0);
        nb.blocks_path = false;
        sim.world.insert(obs_non_blocking, nb);

        let obs_start_a = sim.world.spawn();
        sim.world.insert(
            obs_start_a,
            Transform::from_translation(Vec3::new(-4.0, 0.0, -1.0)),
        );
        sim.world
            .insert(obs_start_a, NavObstacle::cylinder(0.5, 1.0));

        let obs_start_b = sim.world.spawn();
        sim.world.insert(
            obs_start_b,
            Transform::from_translation(Vec3::new(-4.0, 0.0, -1.0)),
        );
        sim.world
            .insert(obs_start_b, NavObstacle::cylinder(0.5, 1.0));

        let obs_goal = sim.world.spawn();
        sim.world.insert(
            obs_goal,
            Transform::from_translation(Vec3::new(-2.5, 0.0, 1.0)),
        );
        sim.world.insert(obs_goal, NavObstacle::cylinder(0.5, 1.0));

        let spawn_agent = |sim: &mut Sim, pos: Vec3, target: Vec3, mask: u32| {
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(pos));
            let mut ag = NavAgent::new(0.3, 3.0).with_target(target).with_mask(mask);
            ag.repath_interval = 0.05; // triggers steady-state periodic repath within 2 ticks at 30 Hz
            sim.world.insert(e, ag);
            e
        };

        let ag_start_snap = spawn_agent(
            &mut sim,
            Vec3::new(-4.0, 3.0, 0.0),
            Vec3::new(-3.0, 0.0, 0.0),
            0xffff_ffff,
        );
        let ag_goal_snap = spawn_agent(
            &mut sim,
            Vec3::new(-4.5, 0.0, 0.0),
            Vec3::new(-3.0, 3.0, 0.0),
            0xffff_ffff,
        );
        let ag_start_obs = spawn_agent(
            &mut sim,
            Vec3::new(-4.0, 0.0, -1.0),
            Vec3::new(-3.0, 0.0, -1.0),
            0xffff_ffff,
        );
        let ag_goal_obs = spawn_agent(
            &mut sim,
            Vec3::new(-4.5, 0.0, 1.0),
            Vec3::new(-2.5, 0.0, 1.0),
            0xffff_ffff,
        );
        let ag_no_route = spawn_agent(
            &mut sim,
            Vec3::new(-4.5, 0.0, 0.5),
            Vec3::new(4.0, 0.0, 0.0),
            0xffff_ffff,
        );
        let ag_mask0 = spawn_agent(
            &mut sim,
            Vec3::new(-4.5, 0.0, -0.5),
            Vec3::new(-3.0, 0.0, -0.5),
            0,
        );
        let ag_clear = spawn_agent(
            &mut sim,
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            0xffff_ffff,
        );

        // Start with non-zero repath_cursor to prove trace commits in canonical Entity order
        // even under round-robin repathing wrap-around.
        sim.world.resource_mut::<NavTelemetry>().repath_cursor = 4;

        (
            sim,
            [
                ag_start_snap,
                ag_goal_snap,
                ag_start_obs,
                ag_goal_obs,
                ag_no_route,
                ag_mask0,
                ag_clear,
            ],
            [obs_non_blocking, obs_start_a, obs_start_b, obs_goal],
        )
    };

    let (mut sim_untraced, _, _) = build_steering_world(islands.clone());
    let (mut sim_traced, agents, obs_ents) = build_steering_world(islands.clone());
    assert!(nav_unreachable_trace(&sim_traced).is_none());
    assert!(attach_nav_unreachable_trace(&mut sim_traced).is_none());
    assert_eq!(
        nav_unreachable_trace(&sim_traced).unwrap().max_samples(),
        MAX_NAV_UNREACHABLE_TRACE_SAMPLES
    );

    // Schema hash, layout_id, state hash, and snapshot bytes MUST be bit-identical.
    assert_eq!(sim_traced.schema_hash(), sim_untraced.schema_hash());
    assert_eq!(sim_traced.layout_id(), sim_untraced.layout_id());
    assert_eq!(sim_traced.hash(), sim_untraced.hash());
    assert_eq!(sim_traced.snapshot(), sim_untraced.snapshot());

    // Step 1: initial Unreachable transitions for the 6 failing agents; clear agent excluded.
    sim_untraced.step().unwrap();
    sim_traced.step().unwrap();
    assert_eq!(sim_traced.hash(), sim_untraced.hash());
    assert_eq!(sim_traced.snapshot(), sim_untraced.snapshot());

    let unreachable_ev_agents: Vec<_> = sim_traced
        .world
        .events::<NavEvent>()
        .iter_window()
        .filter(|e| e.kind == NavEventKind::Unreachable)
        .map(|e| e.agent)
        .collect();
    assert_eq!(unreachable_ev_agents, agents[0..6].to_vec());

    {
        let trace = nav_unreachable_trace(&sim_traced).unwrap();
        assert_eq!(trace.last_tick(), Some(0));
        let last: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(last.len(), 6);
        // Canonical Entity order despite repath_cursor == 4.
        assert_eq!(
            last.iter().map(|s| s.agent).collect::<Vec<_>>(),
            agents[0..6].to_vec()
        );
        assert!(last.iter().all(|s| s.tick == 0 && s.emitted_event));
        assert!(trace.last_for_agent(agents[6]).is_none());

        assert_eq!(last[0].reason, UnreachableReason::StartSnapFailed);
        assert_eq!(last[0].obstacle_entity, None);

        assert!(matches!(
            last[1].reason,
            UnreachableReason::GoalSnapFailed { .. }
        ));
        assert_eq!(last[1].obstacle_entity, None);

        assert!(matches!(
            last[2].reason,
            UnreachableReason::StartObstructed {
                obstacle_index: 1,
                ..
            }
        ));
        // `obs_ents[0]` has `blocks_path == false`; `obs_ents[1]` is the first blocking entity.
        assert_eq!(last[2].obstacle_entity, Some(obs_ents[1]));

        assert!(matches!(
            last[3].reason,
            UnreachableReason::GoalObstructed {
                obstacle_index: 3,
                ..
            }
        ));
        assert_eq!(last[3].obstacle_entity, Some(obs_ents[3]));

        assert!(matches!(
            last[4].reason,
            UnreachableReason::NoRoute {
                best_frontier_poly: 0,
                active_obstacle_count: 3,
                ..
            }
        ));
        assert_eq!(last[4].obstacle_entity, None);
        assert!(last[4].expansions >= 1);

        assert_eq!(last[5].reason, UnreachableReason::EmptyAreaMask);
        assert_eq!(last[5].obstacle_entity, None);

        // Verify `NavUnreachableSample::hash_into` is deterministic and distinguishes samples.
        let mut sh = std::collections::BTreeSet::new();
        for s in &last {
            let mut h = Fnv1a64::new();
            s.hash_into(&mut h);
            assert!(sh.insert(h.finish()));
        }
    }

    // Step 2 & 3: on tick 0 `push_out_obstacles_on_surface` rescues `ag_start_obs` (`agents[2]`)
    // out of the cylinder onto walkable surface, so on tick 2 (`repath_interval = 0.05s` at 30Hz)
    // it recovers (`Moving`/`Arrived`) while the 5 still-unreachable agents re-evaluate with
    // `emitted_event == false` (no duplicate `NavEventKind::Unreachable`).
    sim_untraced.steps(2).unwrap();
    sim_traced.steps(2).unwrap();
    assert_eq!(sim_traced.hash(), sim_untraced.hash());
    assert_ne!(
        sim_traced
            .world
            .column::<NavAgent>()
            .get(agents[2])
            .unwrap()
            .status,
        NavAgentStatus::Unreachable
    );
    {
        let trace = nav_unreachable_trace(&sim_traced).unwrap();
        assert_eq!(trace.last_tick(), Some(2));
        let last: Vec<_> = trace.last_tick_samples().copied().collect();
        assert_eq!(last.len(), 5);
        assert_eq!(
            last.iter().map(|s| s.agent).collect::<Vec<_>>(),
            vec![agents[0], agents[1], agents[3], agents[4], agents[5]]
        );
        assert!(last.iter().all(|s| !s.emitted_event));
        assert_eq!(trace.samples().len(), 11);
        assert_eq!(trace.last_for_agent(agents[2]).unwrap().tick, 0);
        assert_eq!(trace.last_for_agent(agents[3]).unwrap().tick, 2);
    }

    // Paused tick (`dt == 0.0`): commits empty tick without erasing prior samples.
    sim_untraced.world.resource_mut::<Time>().paused = true;
    sim_traced.world.resource_mut::<Time>().paused = true;
    sim_untraced.step().unwrap();
    sim_traced.step().unwrap();
    assert_eq!(sim_traced.hash(), sim_untraced.hash());
    {
        let trace = nav_unreachable_trace(&sim_traced).unwrap();
        assert_eq!(trace.last_tick(), Some(3));
        assert_eq!(trace.last_tick_samples().count(), 0);
        assert_eq!(trace.samples().len(), 11);
    }
    sim_untraced.world.resource_mut::<Time>().paused = false;
    sim_traced.world.resource_mut::<Time>().paused = false;

    // Failed step atomicity: injecting an invalid NaN agent fails with E-NAV and leaves
    // previously committed trace samples/last_tick/dropped untouched.
    let snap_before_err = sim_traced.snapshot();
    {
        let bad = sim_traced.world.spawn();
        sim_traced.world.insert(
            bad,
            Transform::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
        );
        sim_traced
            .world
            .insert(bad, NavAgent::new(0.3, 3.0).with_target(Vec3::ZERO));
        let err = sim_traced.step().unwrap_err();
        assert_eq!(err.code, "E-NAV");
        let trace = nav_unreachable_trace(&sim_traced).unwrap();
        assert_eq!(trace.last_tick(), Some(3));
        assert_eq!(trace.samples().len(), 11);
        assert_eq!(trace.dropped(), 0);
    }

    // `Sim::restore()` automatically clears the attached observer while preserving hash parity.
    sim_traced.restore(&snap_before_err).unwrap();
    assert_eq!(sim_traced.hash(), sim_untraced.hash());
    {
        let trace = nav_unreachable_trace(&sim_traced).unwrap();
        assert!(trace.samples().is_empty());
        assert_eq!(trace.last_tick(), None);
        assert_eq!(trace.last_tick_samples().count(), 0);
        assert_eq!(trace.dropped(), 0);
    }

    // Bounded capacity eviction (`max_samples = 2`) & `max_samples = 0` zero-retention counter,
    // plus `drain()`, `clear()`, and `detach_nav_unreachable_trace()`.
    let prev = attach_nav_unreachable_trace_with_limit(&mut sim_traced, 2);
    assert!(prev.is_some());
    // Invalidate mesh version so all 5 still-unreachable agents replan immediately on next tick.
    sim_traced
        .world
        .opaque_mut::<NavMesh>()
        .replace(islands.clone());
    sim_traced.step().unwrap();
    {
        let mut trace = nav_unreachable_trace_mut(&mut sim_traced).unwrap();
        assert_eq!(trace.samples().len(), 2);
        assert_eq!(trace.last_tick_samples().count(), 2);
        assert_eq!(trace.dropped(), 3);
        // Retained tail must be the last 2 canonical entities (agents[4], agents[5]).
        assert_eq!(
            trace.samples().iter().map(|s| s.agent).collect::<Vec<_>>(),
            vec![agents[4], agents[5]]
        );
        let drained = trace.drain();
        assert_eq!(drained.len(), 2);
        assert!(trace.samples().is_empty());
        assert_eq!(trace.last_tick_samples().count(), 0);
        trace.clear();
        assert_eq!(trace.dropped(), 0);
        assert_eq!(trace.last_tick(), None);
    }

    // `max_samples == 0` counts dropped samples without storing any.
    attach_nav_unreachable_trace_with_limit(&mut sim_traced, 0);
    sim_traced
        .world
        .opaque_mut::<NavMesh>()
        .replace(islands.clone());
    sim_traced.step().unwrap();
    {
        let trace = nav_unreachable_trace(&sim_traced).unwrap();
        assert!(trace.samples().is_empty());
        assert_eq!(trace.last_tick_samples().count(), 0);
        assert_eq!(trace.dropped(), 5);
    }
    let detached = detach_nav_unreachable_trace(&mut sim_traced);
    assert!(detached.is_some());
    assert!(nav_unreachable_trace(&sim_traced).is_none());

    // Partial steering control (`max_astar_expansions = 16` on a 20-poly chain): status becomes
    // Blocked (`PathStatus::Partial`), NEVER emitting an unreachable trace sample.
    {
        let mut long_verts = Vec::new();
        let mut long_polys = Vec::new();
        for i in 0..=20u32 {
            let x = i as f32 * 2.0;
            long_verts.push(Vec3::new(x, 0.0, -2.0));
            long_verts.push(Vec3::new(x, 0.0, 2.0));
        }
        for i in 0..20u32 {
            let v0 = i * 2;
            let v1 = i * 2 + 1;
            let v2 = (i + 1) * 2 + 1;
            let v3 = (i + 1) * 2;
            long_polys.push(PolyInput::new(vec![v0, v1, v2, v3]));
        }
        let long_chain = NavMesh::from_polys(long_verts, &long_polys).expect("build 20-poly chain");
        let app = nav_app(30);
        let mut sim_p = default_sim(&app);
        sim_p.world.opaque_mut::<NavMesh>().replace(long_chain);
        sim_p.world.resource_mut::<NavConfig>().max_astar_expansions = 16;
        attach_nav_unreachable_trace(&mut sim_p);
        let e = sim_p.world.spawn();
        sim_p
            .world
            .insert(e, Transform::from_translation(Vec3::new(1.0, 0.0, 0.0)));
        sim_p.world.insert(
            e,
            NavAgent::new(0.3, 3.0).with_target(Vec3::new(39.0, 0.0, 0.0)),
        );
        sim_p.step().unwrap();
        assert_eq!(
            sim_p.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Blocked
        );
        let trace = nav_unreachable_trace(&sim_p).unwrap();
        assert_eq!(trace.last_tick(), Some(0));
        assert!(trace.samples().is_empty());
    }

    // Empty-mesh steering control records `UnreachableReason::EmptyMesh`.
    {
        let app = nav_app(30);
        let mut sim_e = default_sim(&app);
        attach_nav_unreachable_trace(&mut sim_e);
        let e = sim_e.world.spawn();
        sim_e.world.insert(e, Transform::from_translation(start_ok));
        sim_e
            .world
            .insert(e, NavAgent::new(0.3, 3.0).with_target(goal_ok));
        sim_e.step().unwrap();
        let trace = nav_unreachable_trace(&sim_e).unwrap();
        assert_eq!(trace.samples().len(), 1);
        assert_eq!(trace.samples()[0].reason, UnreachableReason::EmptyMesh);
        assert_eq!(trace.samples()[0].obstacle_entity, None);
    }

    // Default `NavUnreachableTrace::default()` smoke check.
    let def_trace = NavUnreachableTrace::default();
    assert_eq!(def_trace.max_samples(), MAX_NAV_UNREACHABLE_TRACE_SAMPLES);
    assert!(def_trace.samples().is_empty());
}

#[test]
fn issue_347_stationary_peer_barrier_bypass_and_controls() {
    use scrim_nav::{attach_nav_unreachable_trace, nav_unreachable_trace};

    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let open_quad = || {
        NavMesh::from_polys(
            vec![
                p(-10.0, -10.0),
                p(-10.0, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .expect("build open 20 m quad")
    };

    // 1. Exact Issue #347 minimal reproducer: peers = 0, 1, 2, 3 at spacing = 0.8 m on 20 m quad.
    let mut arrival_ticks = [0u32; 4];
    for (peers, arrival_slot) in arrival_ticks.iter_mut().enumerate() {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        attach_nav_unreachable_trace(&mut s);

        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));

        let mut peer_ids = Vec::with_capacity(peers);
        let mut peer_init = Vec::with_capacity(peers);
        for i in 0..peers {
            let id = s.world.spawn();
            let z = (i as f32 - (peers as f32 - 1.0) * 0.5) * 0.8;
            let pos = p(0.0, z);
            s.world.insert(id, Transform::from_translation(pos));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
            peer_ids.push(id);
            peer_init.push(pos);
        }

        let mut arrived_at = None;
        let mut peak_overlap = 0.0_f32;
        for tick in 1..=900u32 {
            s.step().expect("step repro");
            let tel = s.world.resource::<NavTelemetry>();
            if tel.peak_agent_overlap > peak_overlap {
                peak_overlap = tel.peak_agent_overlap;
            }
            if arrived_at.is_none()
                && s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived
            {
                arrived_at = Some(tick);
            }
        }
        let arrive_step = arrived_at.unwrap_or_else(|| {
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            let st = s.world.column::<NavAgent>().get(e).unwrap().status;
            panic!("peers={peers} failed to arrive within 900 ticks: status={st:?} pos={pos:?}");
        });
        *arrival_slot = arrive_step;

        let mut pos = s.world.column::<Transform>().get(e).unwrap().translation;
        let half = pos;
        let mut travel = 0.0_f32;
        let mut moving = 0u32;
        for _ in 0..900 {
            s.step().expect("step second half");
            let prev = pos;
            pos = s.world.column::<Transform>().get(e).unwrap().translation;
            travel += prev.distance(pos);
            moving += s.world.resource::<NavTelemetry>().moving_agents;
        }
        let state = s.world.column::<NavAgent>().get(e).unwrap().status;
        assert_eq!(state, NavAgentStatus::Arrived, "peers={peers}");
        assert_eq!(
            moving, 0,
            "peers={peers}: expected 0 moving ticks in 2nd half"
        );
        assert_eq!(travel, 0.0, "peers={peers}: expected 0 travel in 2nd half");
        assert_eq!(
            pos.distance(half),
            0.0,
            "peers={peers}: expected 0 displacement in 2nd half"
        );
        assert!(
            peak_overlap <= 1e-4,
            "peers={peers}: expected zero peak overlap, got {peak_overlap}"
        );
        assert!(
            nav_unreachable_trace(&s).unwrap().samples().is_empty(),
            "peers={peers}: unexpected unreachable trace samples"
        );
        for (&id, &init) in peer_ids.iter().zip(peer_init.iter()) {
            let cur = s.world.column::<Transform>().get(id).unwrap().translation;
            let disp = cur.distance(init);
            assert!(
                disp <= 0.005,
                "peers={peers}: idle peer displaced {disp} m (expected <= 0.005 m)"
            );
        }
    }
    // Control parity from Issue #347: 1-peer case arrives at exact step 157.
    assert_eq!(
        arrival_ticks[1], 157,
        "1-peer control must remain untouched (step 157)"
    );
    assert!(
        arrival_ticks[2] < 300 && arrival_ticks[3] < 350,
        "2-peer and 3-peer barriers should bypass smoothly without stalling: {arrival_ticks:?}"
    );

    // 2. Control: 2 peers at 1.5 m spacing still pass straight through at exact step 148.
    {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for z in [-0.75_f32, 0.75_f32] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        let mut step = None;
        for t in 1..=300u32 {
            s.step().unwrap();
            if s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                step = Some(t);
                break;
            }
        }
        assert_eq!(
            step,
            Some(148),
            "2-peer 1.5 m passable gap control must remain step 148"
        );
    }

    // 3. Spawn-order permutation invariance for 2-peer and 3-peer barriers.
    for zs in [vec![-0.4_f32, 0.4], vec![-0.8_f32, 0.0, 0.8]] {
        let run_order = |order: &[f32]| -> (Vec3, u32) {
            let app = nav_app(30);
            let mut s = default_sim(&app);
            s.world.opaque_mut::<NavMesh>().replace(open_quad());
            let e = s.world.spawn();
            s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
            s.world
                .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
            for &z in order {
                let id = s.world.spawn();
                s.world.insert(id, Transform::from_translation(p(0.0, z)));
                s.world.insert(id, NavAgent::new(0.34, 2.0));
            }
            let mut arrived = 0u32;
            for t in 1..=350u32 {
                s.step().unwrap();
                if arrived == 0
                    && s.world.column::<NavAgent>().get(e).unwrap().status
                        == NavAgentStatus::Arrived
                {
                    arrived = t;
                }
            }
            (
                s.world.column::<Transform>().get(e).unwrap().translation,
                arrived,
            )
        };
        let rev: Vec<f32> = zs.iter().copied().rev().collect();
        let fwd_res = run_order(&zs);
        let rev_res = run_order(&rev);
        assert_eq!(
            fwd_res.0.to_array().map(f32::to_bits),
            rev_res.0.to_array().map(f32::to_bits),
            "reversed peer spawn order must produce bit-identical final position"
        );
        assert_eq!(
            fwd_res.1, rev_res.1,
            "reversed peer spawn order must arrive on the exact same tick"
        );
    }

    // 4. Larger 5-peer wall, diagonal 3-peer barrier, and U-shaped pocket barrier.
    {
        // 4a. 5-peer barrier (`z in {-1.6, -0.8, 0.0, 0.8, 1.6}`).
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for i in -2..=2 {
            let id = s.world.spawn();
            s.world
                .insert(id, Transform::from_translation(p(0.0, i as f32 * 0.8)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        s.steps(450).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "5-peer barrier should be bypassed cleanly"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 4b. Asymmetric angled 3-peer barrier: closer on `-right` (-Z), should take -Z and arrive.
        let mut s2 = default_sim(&app);
        s2.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e2 = s2.world.spawn();
        s2.world
            .insert(e2, Transform::from_translation(p(-5.0, 0.0)));
        s2.world
            .insert(e2, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let mut peers2 = Vec::new();
        for pos in [p(0.0, -0.2), p(0.5, 0.5), p(1.0, 1.2)] {
            let id = s2.world.spawn();
            s2.world.insert(id, Transform::from_translation(pos));
            s2.world.insert(id, NavAgent::new(0.34, 2.0));
            peers2.push((id, pos));
        }
        let mut min_z = 0.0_f32;
        for _ in 0..350 {
            s2.step().unwrap();
            let z = s2
                .world
                .column::<Transform>()
                .get(e2)
                .unwrap()
                .translation
                .z;
            if z < min_z {
                min_z = z;
            }
        }
        assert_eq!(
            s2.world.column::<NavAgent>().get(e2).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(
            min_z < -0.5,
            "angled barrier closer on -Z should bypass via -Z, got min_z={min_z}"
        );
        assert!(s2.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (id, init) in peers2 {
            assert!(
                s2.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init)
                    <= 0.005
            );
        }

        // 4c. U-shaped barrier facing the walker (`(-0.7, ±0.8)` arms + `(0, ±0.4)` back) and
        // close-start nose-to-nose spawn (`(-0.56, 0)` right against `(0, ±0.4)`).
        let mut s3 = default_sim(&app);
        s3.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e3 = s3.world.spawn();
        s3.world
            .insert(e3, Transform::from_translation(p(-5.0, 0.0)));
        s3.world
            .insert(e3, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let mut peers3 = Vec::new();
        for pos in [p(0.0, -0.4), p(0.0, 0.4), p(-0.7, -0.8), p(-0.7, 0.8)] {
            let id = s3.world.spawn();
            s3.world.insert(id, Transform::from_translation(pos));
            s3.world.insert(id, NavAgent::new(0.34, 2.0));
            peers3.push((id, pos));
        }
        s3.steps(450).unwrap();
        assert_eq!(
            s3.world.column::<NavAgent>().get(e3).unwrap().status,
            NavAgentStatus::Arrived,
            "U-shaped barrier should be bypassed cleanly"
        );
        assert!(s3.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (id, init) in peers3 {
            assert!(
                s3.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init)
                    <= 0.005
            );
        }

        let mut s4 = default_sim(&app);
        s4.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e4 = s4.world.spawn();
        s4.world
            .insert(e4, Transform::from_translation(p(-0.56, 0.0)));
        s4.world
            .insert(e4, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let mut peers4 = Vec::new();
        for z in [-0.4_f32, 0.4] {
            let id = s4.world.spawn();
            s4.world.insert(id, Transform::from_translation(p(0.0, z)));
            s4.world.insert(id, NavAgent::new(0.34, 2.0));
            peers4.push((id, p(0.0, z)));
        }
        s4.steps(300).unwrap();
        assert_eq!(
            s4.world.column::<NavAgent>().get(e4).unwrap().status,
            NavAgentStatus::Arrived,
            "walker spawned nose-to-nose against 2-peer barrier must still escape and arrive"
        );
        assert!(s4.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (id, init) in peers4 {
            assert!(
                s4.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init)
                    <= 0.005
            );
        }
    }

    // 5. Wall-blocked sides force open bypass across all pad tiers (0.18 m, 0.06 m, and 0.01 m).
    for (z_max, z_min, expect_sign) in [
        (0.95_f32, -6.0_f32, -1.0_f32), // +Z wall blocks +right, open on -Z (pad=0.18)
        (6.0_f32, -0.95_f32, 1.0_f32),  // -Z wall blocks -right, open on +Z (pad=0.18)
        (1.18_f32, -0.95_f32, 1.0_f32), // -Z blocked, +Z fits pad=0.06 (1.14 <= 1.18 < 1.26)
        (1.10_f32, -0.95_f32, 1.0_f32), // -Z blocked, +Z fits only pad=0.01 (1.09 <= 1.10 < 1.14)
    ] {
        let mesh = NavMesh::from_polys(
            vec![p(-8.0, z_min), p(-8.0, z_max), p(8.0, z_max), p(8.0, z_min)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(mesh);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let mut peers = Vec::new();
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
            peers.push((id, p(0.0, z)));
        }
        let mut peak_signed_z = 0.0_f32;
        for _ in 0..400 {
            s.step().unwrap();
            let z = s.world.column::<Transform>().get(e).unwrap().translation.z;
            if z * expect_sign > peak_signed_z {
                peak_signed_z = z * expect_sign;
            }
        }
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "wall corridor ({z_min}, {z_max}) must bypass on open side"
        );
        assert!(
            peak_signed_z > 0.9,
            "expected bypass on side {expect_sign}, got peak_signed_z={peak_signed_z}"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (id, init) in peers {
            assert!(
                s.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init)
                    <= 0.005,
                "wall corridor ({z_min}, {z_max}) displaced idle peer"
            );
        }
    }

    // 6. NavObstacle blocking +right (both blocks_path=true and blocks_path=false) forces -right bypass.
    for blocks_path in [true, false] {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let mut peers = Vec::new();
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
            peers.push((id, p(0.0, z)));
        }
        let obs_e = s.world.spawn();
        s.world
            .insert(obs_e, Transform::from_translation(p(0.0, 1.5)));
        let mut obs = NavObstacle::cylinder(0.6, 1.0);
        obs.blocks_path = blocks_path;
        s.world.insert(obs_e, obs);

        let mut min_z = 0.0_f32;
        for _ in 0..400 {
            s.step().unwrap();
            let z = s.world.column::<Transform>().get(e).unwrap().translation.z;
            if z < min_z {
                min_z = z;
            }
        }
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "blocks_path={blocks_path} obstacle on +Z should force -Z bypass"
        );
        assert!(
            min_z < -0.9,
            "blocks_path={blocks_path}: expected -Z bypass around obstacle, got min_z={min_z}"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (id, init) in peers {
            assert!(
                s.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init)
                    <= 0.005
            );
        }
    }

    // 7. Narrow doorway opening into wide room with 2 peers ahead (exercises diagonal funnel path).
    {
        // Corridor x in [-6, -2], z in [-0.7, 0.7] stitched to room x in [-2, 6], z in [-5, 5].
        let mesh = NavMesh::from_polys(
            vec![
                p(-6.0, -0.7), // 0
                p(-6.0, 0.7),  // 1
                p(-2.0, 0.7),  // 2
                p(-2.0, -0.7), // 3
                p(-2.0, 5.0),  // 4
                p(6.0, 5.0),   // 5
                p(6.0, -5.0),  // 6
                p(-2.0, -5.0), // 7
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5, 6, 7]),
            ],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(mesh);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peers = Vec::new();
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(-0.5, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
            peers.push((id, p(-0.5, z)));
        }
        s.steps(400).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "doorway funnel opening into wide room must bypass peers ahead"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (id, init) in peers {
            assert!(
                s.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init)
                    <= 0.005
            );
        }
    }

    // 8. Control: genuinely sealed wall-to-wall corridor halts cleanly at `>= 0.075 m` standoff
    //    with exact `0.0` overlap and `0.0` idle-peer displacement across slow, default, and fast
    //    agents (including `(10.0, 2.0)` starting outside `neighbor_dist = 28.0` so it reaches
    //    full `10.0 m/s` before braking inside its stopping envelope).
    for (max_speed, max_accel, neighbor_dist, corr_x_min, spawn_x) in [
        (2.0_f32, 25.0_f32, 4.0_f32, -10.0_f32, -8.0_f32),
        (5.0, 25.0, 4.0, -10.0, -8.0),
        (10.0, 25.0, 4.0, -10.0, -8.0),
        (10.0, 2.0, 28.0, -65.0, -62.0),
    ] {
        let sealed = NavMesh::from_polys(
            vec![
                p(corr_x_min, -1.2),
                p(corr_x_min, 1.2),
                p(10.0, 1.2),
                p(10.0, -1.2),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(sealed);
        s.world.resource_mut::<NavConfig>().neighbor_dist = neighbor_dist;
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(spawn_x, 0.0)));
        let mut ag = NavAgent::new(0.34, max_speed).with_target(p(8.0, 0.0));
        ag.max_accel = max_accel;
        s.world.insert(e, ag);
        let mut peers = Vec::new();
        for z in [-0.75_f32, 0.0, 0.75] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
            peers.push((id, p(0.0, z)));
        }
        let mut min_gap = f32::INFINITY;
        let mut peak_speed = 0.0_f32;
        for _ in 0..750 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            let spd = s
                .world
                .column::<NavAgent>()
                .get(e)
                .unwrap()
                .velocity
                .length();
            if spd > peak_speed {
                peak_speed = spd;
            }
            for &(id, _) in &peers {
                let pp = s.world.column::<Transform>().get(id).unwrap().translation;
                let gap = pos.distance(pp) - 0.68;
                if gap < min_gap {
                    min_gap = gap;
                }
            }
        }
        let pos = s.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            peak_speed >= max_speed - 0.05,
            "sealed corridor ({max_speed}, {max_accel}) must actually reach full cruise speed before braking: peak={peak_speed}"
        );
        assert_ne!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "sealed corridor ({max_speed}, {max_accel}) walker must never arrive past guards"
        );
        assert!(
            pos.x < -0.7 && pos.z.abs() <= 1.201,
            "sealed corridor ({max_speed}, {max_accel}) walker must hold behind barrier: {pos:?}"
        );
        assert!(
            min_gap >= 0.075,
            "sealed corridor ({max_speed}, {max_accel}) overshot 0.08 m standoff: min_gap={min_gap}"
        );
        for (id, init) in peers {
            let cur = s.world.column::<Transform>().get(id).unwrap().translation;
            assert_eq!(
                cur.distance(init),
                0.0,
                "sealed corridor ({max_speed}, {max_accel}) displaced idle peer: {}",
                cur.distance(init)
            );
        }
        assert_eq!(
            s.world.resource::<NavTelemetry>().peak_agent_overlap,
            0.0,
            "sealed corridor ({max_speed}, {max_accel}) had non-zero overlap"
        );
    }

    // 9. Control: final target whose arrival disk is covered by 1 or `>= 2` barrier peers settles
    //    without orbiting, whereas a partially-overlapping reachable target `(0, 0.90)` arrives.
    for (r, tol, peer_z) in [
        (0.34_f32, 0.25_f32, 0.40_f32),
        (0.40, 0.25, 0.60), // default NavAgent radius + arrival_tolerance (multi-peer union cover)
        (0.34, 0.25, 0.50),
        (0.34, 0.30, 0.40),
    ] {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        let mut ag = NavAgent::new(r, 2.0).with_target(p(0.0, 0.0));
        ag.arrival_tolerance = tol;
        s.world.insert(e, ag);
        for z in [-peer_z, peer_z] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(r, 2.0));
        }
        s.steps(300).unwrap();
        let mut pos = s.world.column::<Transform>().get(e).unwrap().translation;
        let mut travel = 0.0_f32;
        for _ in 0..300 {
            s.step().unwrap();
            let prev = pos;
            pos = s.world.column::<Transform>().get(e).unwrap().translation;
            travel += prev.distance(pos);
        }
        assert!(
            travel < 0.05,
            "union-covered target (r={r}, tol={tol}, peer_z={peer_z}) orbited: travel={travel}"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
    }
    // Positive control: `target = (0, 0.90)` with `tol = 0.25` beside `(0, ±0.40)` reaches Arrived.
    {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        let mut ag = NavAgent::new(0.34, 2.0).with_target(p(0.0, 0.90));
        ag.arrival_tolerance = 0.25;
        s.world.insert(e, ag);
        for z in [-0.40_f32, 0.40] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        s.steps(350).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "reachable target (0, 0.90) beside barrier must still arrive"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
    }

    // 10. Two opposing moving walkers AND two co-directional moving walkers bypassing 2-peer barrier.
    {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let a = s.world.spawn();
        s.world.insert(a, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(a, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let b = s.world.spawn();
        s.world.insert(b, Transform::from_translation(p(5.0, 0.0)));
        s.world
            .insert(b, NavAgent::new(0.34, 2.0).with_target(p(-5.0, 0.0)));
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        s.steps(350).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(a).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert_eq!(
            s.world.column::<NavAgent>().get(b).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // Co-directional pair behind the same 2-peer barrier.
        let mut s2 = default_sim(&app);
        s2.world.opaque_mut::<NavMesh>().replace(open_quad());
        let c1 = s2.world.spawn();
        s2.world
            .insert(c1, Transform::from_translation(p(-5.0, 0.0)));
        s2.world
            .insert(c1, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let c2 = s2.world.spawn();
        s2.world
            .insert(c2, Transform::from_translation(p(-6.2, 0.0)));
        s2.world
            .insert(c2, NavAgent::new(0.34, 2.0).with_target(p(3.5, 0.0)));
        for z in [-0.4_f32, 0.4] {
            let id = s2.world.spawn();
            s2.world.insert(id, Transform::from_translation(p(0.0, z)));
            s2.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        s2.steps(400).unwrap();
        assert_eq!(
            s2.world.column::<NavAgent>().get(c1).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert_eq!(
            s2.world.column::<NavAgent>().get(c2).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(s2.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
    }

    // 11. Stopping braking agent near 2 idle peers maintains strict monotonic braking.
    {
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        // Advance until moving at full speed inside the lookahead, then issue `request_stop()`.
        s.steps(20).unwrap();
        s.world
            .column_mut::<NavAgent>()
            .get_mut(e)
            .unwrap()
            .request_stop();
        let mut prev_speed = s
            .world
            .column::<NavAgent>()
            .get(e)
            .unwrap()
            .velocity
            .length();
        assert!(prev_speed > 1.0);
        for _ in 0..60 {
            s.step().unwrap();
            let (sp, st) = {
                let col = s.world.column::<NavAgent>();
                let ag = col.get(e).unwrap();
                (ag.velocity.length(), ag.status)
            };
            assert!(
                sp <= prev_speed + 1e-5,
                "Stopping agent speed must decrease monotonically: {sp} > {prev_speed}"
            );
            prev_speed = sp;
            if st == NavAgentStatus::Idle {
                break;
            }
        }
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Idle
        );
    }

    // 12. Multi-level vertical isolation: 2 idle peers on upper deck y=+3.0 are ignored.
    {
        let multi = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -10.0),
                Vec3::new(-10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, 10.0),
                Vec3::new(10.0, 0.0, -10.0),
                Vec3::new(-10.0, 3.0, -10.0),
                Vec3::new(-10.0, 3.0, 10.0),
                Vec3::new(10.0, 3.0, 10.0),
                Vec3::new(10.0, 3.0, -10.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![4, 5, 6, 7]),
            ],
        )
        .unwrap();
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(multi);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world
                .insert(id, Transform::from_translation(Vec3::new(0.0, 3.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        for _ in 0..200 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            assert!(
                pos.z.abs() < 1e-4,
                "upper-deck stationary peers must not deflect lower-deck walker: z={}",
                pos.z
            );
        }
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived
        );
    }

    // 13. Non-surface mode (`!snap_to_surface`), `avoidance_weight == 0.0`,
    //     `avoidance_iterations == 0`, and mid-bypass `Sim::snapshot()` / `Sim::restore()` parity.
    {
        // 13a. `!snap_to_surface` branch resolves 2-peer barrier + obstacle without surface raycasts.
        let app = nav_app(30);
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        s.world.resource_mut::<NavConfig>().snap_to_surface = false;
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-5.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for z in [-0.4_f32, 0.4] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        let obs_e = s.world.spawn();
        s.world
            .insert(obs_e, Transform::from_translation(p(0.0, 1.5)));
        s.world.insert(obs_e, NavObstacle::cylinder(0.6, 1.0));
        let mut min_z = 0.0_f32;
        for _ in 0..400 {
            s.step().unwrap();
            let z = s.world.column::<Transform>().get(e).unwrap().translation.z;
            if z < min_z {
                min_z = z;
            }
        }
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(
            min_z < -0.9,
            "!snap_to_surface should route around +Z obstacle via -Z"
        );

        // 13b. `avoidance_weight == 0.0` and `avoidance_iterations == 0` disable bypass cleanly.
        for disable_iters in [false, true] {
            let mut s_off = default_sim(&app);
            s_off.world.opaque_mut::<NavMesh>().replace(open_quad());
            if disable_iters {
                s_off.world.resource_mut::<NavConfig>().avoidance_iterations = 0;
            }
            let e_off = s_off.world.spawn();
            s_off
                .world
                .insert(e_off, Transform::from_translation(p(-5.0, 0.0)));
            let mut ag = NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0));
            if !disable_iters {
                ag.avoidance_weight = 0.0;
            }
            s_off.world.insert(e_off, ag);
            for z in [-0.4_f32, 0.4] {
                let id = s_off.world.spawn();
                s_off
                    .world
                    .insert(id, Transform::from_translation(p(0.0, z)));
                s_off.world.insert(id, NavAgent::new(0.34, 2.0));
            }
            for _ in 0..160 {
                s_off.step().unwrap();
                let z = s_off
                    .world
                    .column::<Transform>()
                    .get(e_off)
                    .unwrap()
                    .translation
                    .z;
                assert!(
                    z.abs() < 1e-4,
                    "disable_iters={disable_iters}: zero avoidance must keep straight line, z={z}"
                );
            }
        }

        // 13c. Mid-bypass `Sim::snapshot()` / `Sim::restore()` bit-exact parity (stateless).
        let mut s_orig = default_sim(&app);
        s_orig.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e_orig = s_orig.world.spawn();
        s_orig
            .world
            .insert(e_orig, Transform::from_translation(p(-5.0, 0.0)));
        s_orig
            .world
            .insert(e_orig, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for z in [-0.8_f32, 0.0, 0.8] {
            let id = s_orig.world.spawn();
            s_orig
                .world
                .insert(id, Transform::from_translation(p(0.0, z)));
            s_orig.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        s_orig.steps(55).unwrap();
        let mid_z = s_orig
            .world
            .column::<Transform>()
            .get(e_orig)
            .unwrap()
            .translation
            .z;
        assert!(
            mid_z.abs() > 0.25,
            "snapshot must be captured mid-bypass, got z={mid_z}"
        );
        let snap = s_orig.snapshot();
        let mut s_restored = default_sim(&app);
        s_restored
            .world
            .opaque_mut::<NavMesh>()
            .replace(open_quad());
        s_restored.restore(&snap).expect("restore mid-bypass");
        s_orig.steps(250).unwrap();
        s_restored.steps(250).unwrap();
        assert_eq!(
            s_orig.state_hash(),
            s_restored.state_hash(),
            "mid-bypass snapshot/restore must remain bit-exact"
        );
        assert_eq!(
            s_orig
                .world
                .column::<NavAgent>()
                .get(e_orig)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
    }

    // 14. Dynamic unblocking of a sealed corridor, heterogeneous-radius barrier (`r = 1.2 + 0.34`),
    //     30° sloped-ramp bypass, diagonal 45° heading, `Blocked` (partial-path) walker bypass,
    //     non-member lane blocker, 6-permutation invariance, 2-poly flat-to-ramp knee, and
    //     J-shaped flanking-arm barrier.
    {
        let app = nav_app(30);

        // 14a. Sealed corridor unblocks dynamically when center guard walks aside.
        let sealed = NavMesh::from_polys(
            vec![p(-6.0, -1.2), p(-6.0, 1.2), p(6.0, 1.2), p(6.0, -1.2)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(sealed);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-4.0, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut guards = Vec::new();
        for z in [-0.75_f32, 0.0, 0.75] {
            let id = s.world.spawn();
            s.world.insert(id, Transform::from_translation(p(0.0, z)));
            s.world.insert(id, NavAgent::new(0.34, 2.0));
            guards.push((id, p(0.0, z)));
        }
        s.steps(180).unwrap();
        assert!(s.world.column::<Transform>().get(e).unwrap().translation.x < -0.7);
        for &(id, init) in &guards {
            assert_eq!(
                s.world
                    .column::<Transform>()
                    .get(id)
                    .unwrap()
                    .translation
                    .distance(init),
                0.0
            );
        }
        s.world
            .column_mut::<NavAgent>()
            .get_mut(guards[1].0)
            .unwrap()
            .set_target(p(5.0, 0.0));
        s.steps(300).unwrap();
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "walker halted behind sealed guards must resume and arrive once the barrier opens"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14b. Heterogeneous-radius barrier (`r = 1.2` on +Z, `r = 0.34` on -Z): takes shorter -Z side.
        let mut sh = default_sim(&app);
        sh.world.opaque_mut::<NavMesh>().replace(open_quad());
        let eh = sh.world.spawn();
        sh.world
            .insert(eh, Transform::from_translation(p(-5.0, 0.0)));
        sh.world
            .insert(eh, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let g_big = sh.world.spawn();
        sh.world
            .insert(g_big, Transform::from_translation(p(0.0, 1.0)));
        sh.world.insert(g_big, NavAgent::new(1.2, 2.0));
        let g_small = sh.world.spawn();
        sh.world
            .insert(g_small, Transform::from_translation(p(0.0, -0.7)));
        sh.world.insert(g_small, NavAgent::new(0.34, 2.0));
        let mut min_z_h = 0.0_f32;
        for _ in 0..400 {
            sh.step().unwrap();
            let z = sh
                .world
                .column::<Transform>()
                .get(eh)
                .unwrap()
                .translation
                .z;
            if z < min_z_h {
                min_z_h = z;
            }
        }
        assert_eq!(
            sh.world.column::<NavAgent>().get(eh).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(
            min_z_h < -1.0,
            "heterogeneous barrier should bypass around smaller -Z peer, got min_z={min_z_h}"
        );
        assert!(sh.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14c. True 30° sloped ramp (`dy/dx = 0.58`, rise 5.8 m over 10 m) with 2 stationary peers.
        let ramp = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, 0.0, -5.0),
                Vec3::new(-5.0, 0.0, 5.0),
                Vec3::new(5.0, 5.8, 5.0),
                Vec3::new(5.0, 5.8, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut sr = default_sim(&app);
        sr.world.opaque_mut::<NavMesh>().replace(ramp);
        sr.world.resource_mut::<NavConfig>().max_vertical_snap = 0.5;
        let er = sr.world.spawn();
        sr.world
            .insert(er, Transform::from_translation(Vec3::new(-4.0, 0.58, 0.0)));
        sr.world.insert(
            er,
            NavAgent::new(0.34, 2.0).with_target(Vec3::new(4.0, 5.22, 0.0)),
        );
        for z in [-0.4_f32, 0.4] {
            let id = sr.world.spawn();
            sr.world
                .insert(id, Transform::from_translation(Vec3::new(0.0, 2.9, z)));
            sr.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        sr.steps(400).unwrap();
        assert_eq!(
            sr.world.column::<NavAgent>().get(er).unwrap().status,
            NavAgentStatus::Arrived,
            "walker must bypass 2 stationary peers on a 30° sloped ramp"
        );
        assert!(sr.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14d. Non-axis-aligned diagonal 45° heading bypassing a perpendicular 2-peer barrier.
        let mut sd = default_sim(&app);
        sd.world.opaque_mut::<NavMesh>().replace(open_quad());
        let ed = sd.world.spawn();
        sd.world
            .insert(ed, Transform::from_translation(p(-4.0, -4.0)));
        sd.world
            .insert(ed, NavAgent::new(0.34, 2.0).with_target(p(4.0, 4.0)));
        for pos in [p(-0.28, 0.28), p(0.28, -0.28)] {
            let id = sd.world.spawn();
            sd.world.insert(id, Transform::from_translation(pos));
            sd.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        sd.steps(400).unwrap();
        assert_eq!(
            sd.world.column::<NavAgent>().get(ed).unwrap().status,
            NavAgentStatus::Arrived,
            "diagonal 45° walker must bypass perpendicular 2-peer barrier"
        );
        assert!(sd.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14e. `Blocked` (partial-path) walker bypasses 2 idle peers en route to its frontier.
        let mut chain_verts = Vec::new();
        let mut chain_polys = Vec::new();
        for i in 0..=24u32 {
            let x = i as f32 * 2.0;
            chain_verts.push(p(x, -4.0));
            chain_verts.push(p(x, 4.0));
        }
        for i in 0..24u32 {
            let v0 = i * 2;
            chain_polys.push(PolyInput::new(vec![v0, v0 + 1, v0 + 3, v0 + 2]));
        }
        let chain_mesh = NavMesh::from_polys(chain_verts, &chain_polys).unwrap();
        let mut sb = default_sim(&app);
        sb.world.opaque_mut::<NavMesh>().replace(chain_mesh);
        sb.world.resource_mut::<NavConfig>().max_astar_expansions = 16;
        let eb = sb.world.spawn();
        sb.world
            .insert(eb, Transform::from_translation(p(1.0, 0.0)));
        sb.world
            .insert(eb, NavAgent::new(0.34, 2.0).with_target(p(47.0, 0.0)));
        let mut b_peers = Vec::new();
        for z in [-0.4_f32, 0.4] {
            let id = sb.world.spawn();
            let pos = p(5.0, z);
            sb.world.insert(id, Transform::from_translation(pos));
            sb.world.insert(id, NavAgent::new(0.34, 2.0));
            b_peers.push((id, pos));
        }
        sb.step().unwrap();
        assert_eq!(
            sb.world.column::<NavAgent>().get(eb).unwrap().status,
            NavAgentStatus::Blocked,
            "14e must non-vacuously exercise NavAgentStatus::Blocked"
        );
        sb.steps(260).unwrap();
        let pos_b = sb.world.column::<Transform>().get(eb).unwrap().translation;
        assert!(
            pos_b.x > 7.5,
            "Blocked partial-path walker must bypass 2-peer barrier at x=5.0, got pos={pos_b:?}"
        );
        for (id, init) in b_peers {
            let cur = sb.world.column::<Transform>().get(id).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "14e Blocked-walker peer displaced by {}",
                cur.distance(init)
            );
        }
        assert!(sb.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14f. Non-member stationary peer blocking `+Z` approach lane `[p_side, p_shoulder]`
        //      forces clean `-Z` bypass in full simulation.
        let mut sn = default_sim(&app);
        sn.world.opaque_mut::<NavMesh>().replace(open_quad());
        let en = sn.world.spawn();
        sn.world
            .insert(en, Transform::from_translation(p(-5.0, 0.0)));
        sn.world
            .insert(en, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        for pos in [p(0.0, -0.4), p(0.0, 0.4), p(-1.2, 1.26)] {
            let id = sn.world.spawn();
            sn.world.insert(id, Transform::from_translation(pos));
            sn.world.insert(id, NavAgent::new(0.34, 2.0));
        }
        let mut min_z_n = 0.0_f32;
        for _ in 0..400 {
            sn.step().unwrap();
            let z = sn
                .world
                .column::<Transform>()
                .get(en)
                .unwrap()
                .translation
                .z;
            if z < min_z_n {
                min_z_n = z;
            }
        }
        assert_eq!(
            sn.world.column::<NavAgent>().get(en).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert!(
            min_z_n < -0.9,
            "non-member blocking +Z approach lane should force -Z bypass, got min_z={min_z_n}"
        );
        assert!(sn.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14g. All 6 permutations of the adversarial `pos_end` triple produce bit-identical
        //      final position and arrival tick.
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let triple = [p(2.0, 0.660_000), p(1.0, 0.660_008), p(0.0, 0.660_016)];
        let mut baseline_perm: Option<([u32; 3], u32)> = None;
        for perm in perms {
            let mut sp = default_sim(&app);
            sp.world.opaque_mut::<NavMesh>().replace(open_quad());
            let ep = sp.world.spawn();
            sp.world
                .insert(ep, Transform::from_translation(p(-4.0, 0.0)));
            sp.world
                .insert(ep, NavAgent::new(0.34, 2.0).with_target(p(6.0, 0.0)));
            let mid = sp.world.spawn();
            sp.world
                .insert(mid, Transform::from_translation(p(0.0, 0.0)));
            sp.world.insert(mid, NavAgent::new(0.34, 2.0));
            for &pi in &perm {
                let id = sp.world.spawn();
                sp.world.insert(id, Transform::from_translation(triple[pi]));
                sp.world.insert(id, NavAgent::new(0.34, 2.0));
            }
            let mut arrived = 0u32;
            for t in 1..=450u32 {
                sp.step().unwrap();
                if arrived == 0
                    && sp.world.column::<NavAgent>().get(ep).unwrap().status
                        == NavAgentStatus::Arrived
                {
                    arrived = t;
                }
            }
            assert!(arrived > 0, "perm={perm:?} failed to arrive");
            let end_bits = sp
                .world
                .column::<Transform>()
                .get(ep)
                .unwrap()
                .translation
                .to_array()
                .map(f32::to_bits);
            match baseline_perm {
                None => baseline_perm = Some((end_bits, arrived)),
                Some(b) => assert_eq!((end_bits, arrived), b, "perm={perm:?} diverged"),
            }
        }

        // 14h. 2-polygon flat-to-ramp knee: strictly non-member stationary peer sitting on the
        //      flat knee `(-1.5, 0.0, 1.26)` (`dist_xz = 1.5587 > 1.44` from `(-0.2, 1.495, 0.4)`)
        //      is detected via piecewise-linear sub-segment surface height and redirects walker to `-Z`.
        let knee_mesh = NavMesh::from_polys(
            vec![
                Vec3::new(-8.0, 0.0, -6.0),
                Vec3::new(-8.0, 0.0, 6.0),
                Vec3::new(-1.5, 0.0, 6.0),
                Vec3::new(-1.5, 0.0, -6.0),
                Vec3::new(3.5, 5.75, 6.0),
                Vec3::new(3.5, 5.75, -6.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let mut sk = default_sim(&app);
        sk.world.opaque_mut::<NavMesh>().replace(knee_mesh);
        sk.world.resource_mut::<NavConfig>().neighbor_dist = 8.0;
        let ek = sk.world.spawn();
        sk.world
            .insert(ek, Transform::from_translation(Vec3::new(-6.0, 0.0, 0.0)));
        let mut ag_k = NavAgent::new(0.34, 2.0).with_target(Vec3::new(2.5, 4.6, 0.0));
        ag_k.avoidance_horizon = 4.0;
        sk.world.insert(ek, ag_k);
        let mut k_peers = Vec::new();
        for pos in [
            Vec3::new(-0.2, 1.495, -0.4),
            Vec3::new(-0.2, 1.495, 0.4),
            Vec3::new(-1.5, 0.0, 1.26),
        ] {
            let id = sk.world.spawn();
            sk.world.insert(id, Transform::from_translation(pos));
            sk.world.insert(id, NavAgent::new(0.34, 2.0));
            k_peers.push((id, pos));
        }
        let mut min_z_k = 0.0_f32;
        for _ in 0..450 {
            sk.step().unwrap();
            let z = sk
                .world
                .column::<Transform>()
                .get(ek)
                .unwrap()
                .translation
                .z;
            if z < min_z_k {
                min_z_k = z;
            }
        }
        assert_eq!(
            sk.world.column::<NavAgent>().get(ek).unwrap().status,
            NavAgentStatus::Arrived,
            "walker on 2-poly flat-to-ramp knee must arrive cleanly via -Z"
        );
        assert!(
            min_z_k < -0.9,
            "peer sitting on flat knee at (-1.5, 0, 1.26) must force -Z bypass, got min_z={min_z_k}"
        );
        for (id, init) in k_peers {
            let cur = sk.world.column::<Transform>().get(id).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "2-poly flat-to-ramp knee peer displaced by {}",
                cur.distance(init)
            );
        }
        assert!(sk.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

        // 14i. J-shaped barrier with flanking `+Z` arm members: walker rejects `+Z` arm and exits
        //      cleanly via `-Z` with `<= 5 mm` arm peer displacement and `<= 1e-4` peak overlap.
        let mut sj = default_sim(&app);
        sj.world.opaque_mut::<NavMesh>().replace(open_quad());
        let ej = sj.world.spawn();
        sj.world
            .insert(ej, Transform::from_translation(p(-2.0, 0.0)));
        sj.world
            .insert(ej, NavAgent::new(0.34, 2.0).with_target(p(5.0, 0.0)));
        let mut j_peers = Vec::new();
        for pos in [
            p(0.0, -0.4),
            p(0.0, 0.4),
            p(-0.7, 0.8),
            p(-1.4, 0.8),
            p(-2.1, 0.8),
        ] {
            let id = sj.world.spawn();
            sj.world.insert(id, Transform::from_translation(pos));
            sj.world.insert(id, NavAgent::new(0.34, 2.0));
            j_peers.push((id, pos));
        }
        let mut min_z_j = 0.0_f32;
        let mut max_z_j = 0.0_f32;
        for _ in 0..400 {
            sj.step().unwrap();
            let z = sj
                .world
                .column::<Transform>()
                .get(ej)
                .unwrap()
                .translation
                .z;
            if z < min_z_j {
                min_z_j = z;
            }
            if z > max_z_j {
                max_z_j = z;
            }
        }
        assert_eq!(
            sj.world.column::<NavAgent>().get(ej).unwrap().status,
            NavAgentStatus::Arrived,
            "J-shaped barrier walker must exit cleanly via -Z"
        );
        assert!(
            min_z_j < -0.9 && max_z_j < 0.1,
            "J-shaped barrier must exit via -Z without colliding into +Z arm: min_z={min_z_j} max_z={max_z_j}"
        );
        for (id, init) in j_peers {
            let cur = sj.world.column::<Transform>().get(id).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "J-shaped barrier peer displaced by {}",
                cur.distance(init)
            );
        }
        assert!(sj.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
    }
}

#[test]
fn issue_349_nearest_clear_point_end_to_end() {
    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let mesh = NavMesh::from_polys(
        vec![p(-5.0, -5.0), p(-5.0, 5.0), p(5.0, 5.0), p(5.0, -5.0)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )
    .unwrap();
    let post = |x: f32| {
        ObstacleFootprint::from_pose(
            p(x, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            true,
        )
    };
    let a = post(-0.7);
    let b = post(0.7);

    // 1. Exact Issue #349 repro: [a], [b], [a, b], [b, a].
    for obs in [&[a][..], &[b][..]] {
        let q = PathQuery {
            obstacles: obs,
            agent_radius: 0.3,
            ..Default::default()
        };
        let clear = nearest_clear_point(&mesh, Vec3::ZERO, 0.2, &q)
            .unwrap()
            .expect("single post must resolve within 0.2 m");
        let (path, why) = find_path_with_diagnostics(&mesh, p(0.0, 3.0), clear.pos, &q).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
        assert!(why.is_none());
    }

    let q_ab = PathQuery {
        obstacles: &[a, b],
        agent_radius: 0.3,
        ..Default::default()
    };
    let q_ba = PathQuery {
        obstacles: &[b, a],
        agent_radius: 0.3,
        ..Default::default()
    };
    // 0.2 m search radius rejects both orders; 0.5 m succeeds with bit-exact parity.
    assert_eq!(
        nearest_clear_point(&mesh, Vec3::ZERO, 0.2, &q_ab).unwrap(),
        None
    );
    assert_eq!(
        nearest_clear_point(&mesh, Vec3::ZERO, 0.2, &q_ba).unwrap(),
        None
    );
    let c_ab = nearest_clear_point(&mesh, Vec3::ZERO, 0.5, &q_ab)
        .unwrap()
        .expect("[a, b] must resolve within 0.5 m");
    let c_ba = nearest_clear_point(&mesh, Vec3::ZERO, 0.5, &q_ba)
        .unwrap()
        .expect("[b, a] must resolve within 0.5 m");
    assert_eq!(c_ab.poly, c_ba.poly);
    assert_eq!(c_ab.pos.x.to_bits(), c_ba.pos.x.to_bits());
    assert_eq!(c_ab.pos.y.to_bits(), c_ba.pos.y.to_bits());
    assert_eq!(c_ab.pos.z.to_bits(), c_ba.pos.z.to_bits());
    assert_eq!(c_ab.dist_sq.to_bits(), c_ba.dist_sq.to_bits());
    assert!(a.push_out_xz(c_ab.pos, 0.3).is_none());
    assert!(b.push_out_xz(c_ab.pos, 0.3).is_none());
    for q in [&q_ab, &q_ba] {
        let (path, why) = find_path_with_diagnostics(&mesh, p(0.0, 3.0), c_ab.pos, q).unwrap();
        assert_eq!(path.status, PathStatus::Complete, "why={why:?}");
        assert!(why.is_none());
    }

    // 2. Live Sim navigation targeting `c_ab.pos` arrives cleanly with <= 1e-4 peak overlap.
    let app = nav_app(30);
    let mut sim = default_sim(&app);
    sim.world.opaque_mut::<NavMesh>().replace(mesh.clone());
    for x in [-0.7_f32, 0.7_f32] {
        let o = sim.world.spawn();
        sim.world.insert(o, Transform::from_translation(p(x, 0.0)));
        sim.world.insert(o, NavObstacle::cylinder(0.5, 1.0));
    }
    let ag = sim.world.spawn();
    sim.world
        .insert(ag, Transform::from_translation(p(0.0, 3.0)));
    sim.world
        .insert(ag, NavAgent::new(0.3, 2.5).with_target(c_ab.pos));
    sim.steps(180).unwrap();
    assert_eq!(
        sim.world.column::<NavAgent>().get(ag).unwrap().status,
        NavAgentStatus::Arrived
    );
    assert!(sim.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);

    // 3. Preserves already-clear point (including off-mesh XZ snap with max_displacement = 0.0).
    let off_mesh_clear = p(8.0, 3.0);
    let expected = nearest_point(
        &mesh,
        off_mesh_clear,
        q_ab.max_vertical_snap,
        q_ab.area_mask,
    )
    .unwrap()
    .unwrap();
    let got_clear = nearest_clear_point(&mesh, off_mesh_clear, 0.0, &q_ab)
        .unwrap()
        .unwrap();
    assert_eq!(got_clear.poly, expected.poly);
    assert_eq!(got_clear.pos.x.to_bits(), expected.pos.x.to_bits());
    assert_eq!(got_clear.pos.y.to_bits(), expected.pos.y.to_bits());
    assert_eq!(got_clear.pos.z.to_bits(), expected.pos.z.to_bits());
    assert_eq!(got_clear.dist_sq.to_bits(), expected.dist_sq.to_bits());

    // 4. Respects disconnected height layers within max_vertical_snap.
    let two_decks = NavMesh::from_polys(
        vec![
            Vec3::new(-4.0, 0.0, -4.0),
            Vec3::new(-4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, 4.0),
            Vec3::new(4.0, 0.0, -4.0),
            Vec3::new(-4.0, 1.2, -4.0),
            Vec3::new(-4.0, 1.2, 4.0),
            Vec3::new(4.0, 1.2, 4.0),
            Vec3::new(4.0, 1.2, -4.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]),
            PolyInput::new(vec![4, 5, 6, 7]),
        ],
    )
    .unwrap();
    let lower_blocker = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.5, 0.2, 2.5),
        true,
    );
    let q_decks = PathQuery {
        obstacles: &[lower_blocker],
        agent_radius: 0.3,
        max_vertical_snap: 2.0,
        ..Default::default()
    };
    assert_eq!(
        nearest_clear_point(&two_decks, Vec3::ZERO, 1.0, &q_decks).unwrap(),
        None
    );
    let deck0_exit = nearest_clear_point(&two_decks, Vec3::ZERO, 3.0, &q_decks)
        .unwrap()
        .expect("must exit on deck 0 within 3.0 m");
    assert_eq!(deck0_exit.poly, 0);
    assert_eq!(deck0_exit.pos.y, 0.0);

    // 5. Shared-portal edge tie-break under tight max_expansions = 1:
    //    poly 0 = [-2, 0] (lower index), poly 1 = [0, 2]. Query at (0.5, 0) on poly 1 with
    //    obstacle covering x > 0 must still accept the clear point at x = 0.0 even when
    //    `nearest_point` tie-breaks x = 0.0 to lower-indexed portal neighbor poly 0.
    let split_mesh = NavMesh::from_polys(
        vec![
            p(-2.0, -2.0),
            p(-2.0, 2.0),
            p(0.0, 2.0),
            p(0.0, -2.0),
            p(2.0, 2.0),
            p(2.0, -2.0),
        ],
        &[
            PolyInput::new(vec![0, 1, 2, 3]), // poly 0: [-2, 0]
            PolyInput::new(vec![3, 2, 4, 5]), // poly 1: [0, 2]
        ],
    )
    .unwrap();
    let right_wall = ObstacleFootprint::from_pose(
        p(1.0, 0.0),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.7, 1.0, 2.5),
        true,
    );
    // Inflated x-span = [0.0, 2.0] for agent_radius = 0.3; x = 0.0 is exact boundary (clear!).
    let q_exp1 = PathQuery {
        obstacles: &[right_wall],
        agent_radius: 0.3,
        max_expansions: 1,
        ..Default::default()
    };
    let seam = nearest_clear_point(&split_mesh, p(0.5, 0.0), 0.6, &q_exp1)
        .unwrap()
        .expect("shared portal seam x=0 must remain accepted under max_expansions=1");
    assert!(seam.pos.x.abs() <= 1e-4, "seam={:?}", seam.pos);
    assert!(right_wall.push_out_xz(seam.pos, 0.3).is_none());
    let (p_seam, w_seam) =
        find_path_with_diagnostics(&split_mesh, p(-1.5, 0.0), seam.pos, &q_exp1).unwrap();
    assert_eq!(p_seam.status, PathStatus::Complete, "why={w_seam:?}");
    assert!(w_seam.is_none());

    // 6. Rotated box + cylinder in corridor & non-blocking obstacle ignored.
    let local_only = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(2.0, 1.0, 2.0),
        false,
    );
    let q_local = PathQuery {
        obstacles: &[local_only],
        agent_radius: 0.3,
        ..Default::default()
    };
    assert_eq!(
        nearest_clear_point(&mesh, Vec3::ZERO, 0.0, &q_local)
            .unwrap()
            .unwrap()
            .pos,
        Vec3::ZERO
    );

    let rot35 = quat_from_rotation_y(0.610_865_24);
    let b_rot = ObstacleFootprint::from_pose(
        p(-0.5, 0.2),
        rot35,
        ObstacleShape::Box,
        Vec3::new(0.6, 1.0, 0.35),
        true,
    );
    let c_off = ObstacleFootprint::from_pose(
        p(0.55, -0.15),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::new(0.5, 1.0, 0.5),
        true,
    );
    let q_mix1 = PathQuery {
        obstacles: &[b_rot, c_off, local_only],
        agent_radius: 0.3,
        ..Default::default()
    };
    let q_mix2 = PathQuery {
        obstacles: &[local_only, c_off, b_rot],
        agent_radius: 0.3,
        ..Default::default()
    };
    let m1 = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &q_mix1)
        .unwrap()
        .expect("rotated box + cylinder must clear");
    let m2 = nearest_clear_point(&mesh, Vec3::ZERO, 2.0, &q_mix2)
        .unwrap()
        .unwrap();
    assert_eq!(m1.pos.x.to_bits(), m2.pos.x.to_bits());
    assert_eq!(m1.pos.z.to_bits(), m2.pos.z.to_bits());
    assert!(b_rot.push_out_xz(m1.pos, 0.3).is_none());
    assert!(c_off.push_out_xz(m1.pos, 0.3).is_none());
    let (mp, mwhy) = find_path_with_diagnostics(&mesh, p(0.0, 4.0), m1.pos, &q_mix1).unwrap();
    assert_eq!(mp.status, PathStatus::Complete, "why={mwhy:?}");
}

#[test]
fn issue_360_close_start_four_peer_row_retreat_and_controls() {
    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let open_quad = || {
        NavMesh::from_polys(
            vec![
                p(-10.0, -10.0),
                p(-10.0, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap()
    };
    let app = nav_app(30);

    // 1. Exact Issue #360 matrix + close-start sweep (`back` from 0.35 m out to 5.0 m) and
    //    slightly off-center starts (`z = 0.15, 0.10, -0.15`): every non-overlapping start
    //    arrives cleanly well before tick 900 with <= 1e-4 peak overlap and zero post-arrival
    //    cycling.
    let matrix: &[(usize, f32, f32, f32)] = &[
        (2, 0.8, 5.0, 0.0),
        (4, 1.2, 5.0, 0.0),
        (4, 1.2, 0.5, 0.0),
        (4, 1.2, 0.6, 0.0),
        (4, 1.2, 0.35, 0.0),
        (4, 1.2, 0.65, 0.0),
        (4, 1.2, 0.69, 0.0),
        (4, 1.2, 0.70, 0.0),
        (4, 1.2, 0.75, 0.0),
        (4, 1.2, 0.85, 0.0),
        (4, 1.2, 1.0, 0.0),
        (4, 1.2, 1.5, 0.0),
        (4, 1.2, 0.69, 0.15),
        (4, 1.2, 0.60, 0.10),
        (4, 1.2, 0.60, -0.15),
        (6, 1.2, 0.5, 0.0),
        (6, 1.2, 0.6, 0.0),
    ];
    for &(peers, spacing, back, start_z) in matrix {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        let mut prev = p(-back, start_z);
        s.world.insert(e, Transform::from_translation(prev));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::with_capacity(peers);
        for i in 0..peers {
            let a = s.world.spawn();
            let z = spacing * (i as f32 - (peers - 1) as f32 * 0.5);
            let pos = p(0.0, z);
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }

        let mut arrival = None;
        let mut moving_after_900 = 0u32;
        let mut travel_after_900 = 0.0_f32;
        for tick in 1..=1200 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            let status = s.world.column::<NavAgent>().get(e).unwrap().status;
            if status == NavAgentStatus::Arrived {
                arrival.get_or_insert(tick);
            }
            if tick > 900 {
                moving_after_900 += u32::from(status == NavAgentStatus::Moving);
                travel_after_900 += pos.distance(prev);
            }
            prev = pos;
        }
        let nav = s.world.resource::<NavTelemetry>();
        assert!(
            arrival.is_some_and(|t| t <= 450),
            "case ({peers}, {spacing}, {back}, z={start_z}) failed to arrive promptly: arrival={arrival:?} end={prev:?} moving_after_900={moving_after_900} travel_after_900={travel_after_900:.4} overlap={}",
            nav.peak_agent_overlap
        );
        assert_eq!(moving_after_900, 0);
        assert!(travel_after_900 <= 1e-4);
        assert!(
            nav.peak_agent_overlap <= 1e-4,
            "case ({peers}, {spacing}, {back}, z={start_z}) overlapped peers: peak={}",
            nav.peak_agent_overlap
        );
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "case ({peers}, {spacing}, {back}, z={start_z}) displaced stationary peer by {}",
                cur.distance(init)
            );
        }
    }

    // 2. Diagonal 4-peer row from a close start (`start = (-0.5, 0.0)` facing `(4.0, 0.0)`):
    //    walker backs out and routes around cleanly without peer overlap or displacement.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-0.5, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::new();
        for (x, z) in [(0.15, -1.65), (0.05, -0.55), (-0.05, 0.55), (-0.15, 1.65)] {
            let a = s.world.spawn();
            let pos = p(x, z);
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        let mut arrived = None;
        for tick in 1..=500 {
            s.step().unwrap();
            if s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived.get_or_insert(tick);
                break;
            }
        }
        assert!(
            arrived.is_some(),
            "diagonal 4-peer close start must arrive cleanly"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "diagonal 4-peer row displaced stationary peer by {}",
                cur.distance(init)
            );
        }
    }

    // 3. Tight back wall at `x = -0.70` (passable only via `pad = 0.01`, `p_back.x = -0.69`):
    //    walker still retreats and clears the 4-peer row cleanly with zero overlap or displacement.
    {
        let tight_quad = NavMesh::from_polys(
            vec![
                p(-0.70, -10.0),
                p(-0.70, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(tight_quad);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-0.5, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::new();
        for z in [-1.8, -0.6, 0.6, 1.8] {
            let a = s.world.spawn();
            let pos = p(0.0, z);
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        let mut arrived = None;
        for tick in 1..=600 {
            s.step().unwrap();
            if s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived.get_or_insert(tick);
                break;
            }
        }
        assert!(
            arrived.is_some(),
            "tight passable back wall (x = -0.70) must retreat via pad = 0.01 and arrive"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "tight back wall displaced stationary peer by {}",
                cur.distance(init)
            );
        }
    }

    // 4. Truly trapped back wall (`x = -0.60`, < 0.68 m clearance to peers at `x = 0`):
    //    cannot clip peers or walls, holds stationary (`velocity == ZERO`) with zero overlap or
    //    peer displacement.
    {
        let trapped_quad = NavMesh::from_polys(
            vec![
                p(-0.60, -10.0),
                p(-0.60, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(trapped_quad);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-0.5, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::new();
        for z in [-1.8, -0.6, 0.6, 1.8] {
            let a = s.world.spawn();
            let pos = p(0.0, z);
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        for _ in 0..180 {
            s.step().unwrap();
        }
        let nav = s.world.resource::<NavTelemetry>();
        assert!(
            nav.peak_agent_overlap <= 1e-4,
            "trapped back wall must not push through peers: overlap={}",
            nav.peak_agent_overlap
        );
        let pos = s.world.column::<Transform>().get(e).unwrap().translation;
        let ag = s.world.column::<NavAgent>().get(e).unwrap().clone();
        assert!(
            pos.distance(p(-0.5, 0.0)) <= 1e-4,
            "trapped walker must remain stationary at (-0.5, 0), got {pos:?}"
        );
        assert_eq!(ag.velocity, Vec3::ZERO);
        assert_eq!(ag.status, NavAgentStatus::Moving);
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "trapped back wall displaced stationary peer by {}",
                cur.distance(init)
            );
        }
    }

    // 5a. Single non-member stationary peer behind at `(-1.25, 0.0)`: walker takes an oblique
    //     2-leg diagonal escape around it and arrives cleanly with <= 1e-4 overlap and <= 5 mm
    //     displacement on all 5 stationary peers.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-0.5, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::new();
        for pos in [
            p(0.0, -1.8),
            p(0.0, -0.6),
            p(0.0, 0.6),
            p(0.0, 1.8),
            p(-1.25, 0.0),
        ] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        let mut arrived = None;
        for tick in 1..=500 {
            s.step().unwrap();
            if s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived.get_or_insert(tick);
                break;
            }
        }
        assert!(
            arrived.is_some(),
            "single behind non-member peer must allow oblique diagonal escape to arrival"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "single behind peer case displaced stationary peer by {}",
                cur.distance(init)
            );
        }
    }

    // 5b. Boxed-in behind peer wall (`x = -1.25, z = -1.6..=1.6`, 0.8 m non-overlapping spacing)
    //     seals both perpendicular and diagonal retreats: holds stationary (`velocity == ZERO`)
    //     with <= 1e-4 overlap and zero displacement on all 9 stationary peers.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(p(-0.5, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::new();
        for pos in [
            p(0.0, -1.8),
            p(0.0, -0.6),
            p(0.0, 0.6),
            p(0.0, 1.8),
            p(-1.25, -1.6),
            p(-1.25, -0.8),
            p(-1.25, 0.0),
            p(-1.25, 0.8),
            p(-1.25, 1.6),
        ] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        for _ in 0..180 {
            s.step().unwrap();
        }
        let nav = s.world.resource::<NavTelemetry>();
        assert!(
            nav.peak_agent_overlap <= 1e-4,
            "boxed-in behind peer wall must not collide: overlap={}",
            nav.peak_agent_overlap
        );
        let pos = s.world.column::<Transform>().get(e).unwrap().translation;
        let ag = s.world.column::<NavAgent>().get(e).unwrap().clone();
        assert!(
            pos.distance(p(-0.5, 0.0)) <= 1e-4,
            "boxed-in walker must hold at (-0.5, 0), got {pos:?}"
        );
        assert_eq!(ag.velocity, Vec3::ZERO);
        assert_eq!(ag.status, NavAgentStatus::Moving);
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "boxed-in behind peer wall displaced stationary peer by {}",
                cur.distance(init)
            );
        }
    }

    // 6. Mid-retreat `Sim::snapshot()` / `restore()` bit-exact parity for `back = 0.5`.
    {
        let build_close = || {
            let mut s = default_sim(&app);
            s.world.opaque_mut::<NavMesh>().replace(open_quad());
            let e = s.world.spawn();
            s.world.insert(e, Transform::from_translation(p(-0.5, 0.0)));
            s.world
                .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
            for z in [-1.8, -0.6, 0.6, 1.8] {
                let a = s.world.spawn();
                s.world.insert(a, Transform::from_translation(p(0.0, z)));
                s.world.insert(a, NavAgent::new(0.34, 2.0));
            }
            (s, e)
        };
        let (mut s_cont, e_cont) = build_close();
        let (mut s_snap, e_snap) = build_close();
        for _ in 0..8 {
            s_cont.step().unwrap();
            s_snap.step().unwrap();
        }
        let bytes = s_snap.snapshot();
        s_snap.restore(&bytes).unwrap();
        for _ in 8..300 {
            s_cont.step().unwrap();
            s_snap.step().unwrap();
        }
        assert_eq!(s_cont.state_hash(), s_snap.state_hash());
        assert_eq!(
            s_cont
                .world
                .column::<NavAgent>()
                .get(e_cont)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
        assert_eq!(
            s_snap
                .world
                .column::<NavAgent>()
                .get(e_snap)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
    }

    // 7a. Short-retreat (`0.02 m` validated leg) braking-envelope safety under both low avoidance
    //     weight (`max_speed = 2.0, avoidance_weight = 0.2`) and high speed (`max_speed = 10.0,
    //     avoidance_weight = 1.0`): never overshoots `x = -0.69` into behind peer `(-1.38, 0.0)`.
    for (max_speed, avoidance_weight) in [(2.0_f32, 0.2_f32), (10.0_f32, 1.0_f32)] {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.67, 0.0)));
        let mut ag = NavAgent::new(0.34, max_speed).with_target(p(4.0, 0.0));
        ag.avoidance_weight = avoidance_weight;
        s.world.insert(e, ag);
        let mut peer_ids = Vec::new();
        for pos in [
            p(0.0, -1.8),
            p(0.0, -0.6),
            p(0.0, 0.6),
            p(0.0, 1.8),
            p(-1.38, 0.0),
        ] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        for z in [-0.70_f32, 0.70] {
            let o = s.world.spawn();
            s.world.insert(o, Transform::from_translation(p(-1.38, z)));
            let mut obs = NavObstacle::cylinder(0.34, 1.0);
            obs.blocks_path = false;
            s.world.insert(o, obs);
        }
        for tick in 1..=60 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            if tick == 1 {
                assert!(
                    pos.x >= -0.6901,
                    "short-retreat (v={max_speed}, w={avoidance_weight}) overshot p_back (-0.69): pos={pos:?}"
                );
            }
        }
        let nav = s.world.resource::<NavTelemetry>();
        assert!(
            nav.peak_agent_overlap <= 1e-4,
            "short-retreat (v={max_speed}, w={avoidance_weight}) overlapped behind peer: peak={}",
            nav.peak_agent_overlap
        );
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            let tol = if init.x < 0.0 { 1e-4 } else { 0.005 };
            assert!(
                cur.distance(init) <= tol,
                "short-retreat (v={max_speed}, w={avoidance_weight}) displaced stationary peer {init:?} by {}",
                cur.distance(init)
            );
        }
    }

    // 7b. Step 4b non-overlapping soft-halo obstacle push-out (`blocks_path = false` cylinder
    //     `r = 0.32` at `(0, 0)`, `0.67 m > 0.66 m` from walker) must NOT override `max_leg_speed`
    //     and shove a default walker at `(-0.67, 0)` past `p_back = -0.69` into `(-1.372, 0)`.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.67, 0.0)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        let mut peer_ids = Vec::new();
        for pos in [
            p(0.0, -1.87),
            p(0.0, -0.67),
            p(0.0, 0.67),
            p(0.0, 1.87),
            p(-1.372, 0.0),
        ] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        let o = s.world.spawn();
        s.world.insert(o, Transform::from_translation(p(0.0, 0.0)));
        let mut obs = NavObstacle::cylinder(0.32, 1.0);
        obs.blocks_path = false;
        s.world.insert(o, obs);

        for tick in 1..=60 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            if tick == 1 {
                assert!(
                    pos.x >= -0.6901,
                    "7b tick 1 front-obstacle soft halo overshot p_back (-0.69): pos={pos:?}"
                );
                for &(pid, init) in &peer_ids {
                    let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
                    assert!(
                        cur.distance(init) <= 1e-4,
                        "7b tick 1 retreat displaced stationary peer by {}",
                        cur.distance(init)
                    );
                }
            }
        }
        let nav = s.world.resource::<NavTelemetry>();
        assert!(
            nav.peak_agent_overlap <= 1e-4,
            "7b front-obstacle soft halo overlapped behind peer: peak={}",
            nav.peak_agent_overlap
        );
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            let tol = if init.x < 0.0 { 1e-4 } else { 0.005 };
            assert!(
                cur.distance(init) <= tol,
                "7b 60-tick run displaced stationary peer {init:?} by {}",
                cur.distance(init)
            );
        }
    }

    // 7c. Step 4a non-overlapping soft-halo peer push-out (zero obstacles; barrier peers at
    //     `(0, ±0.34), (0, ±1.02)` within `[0.68, 0.73)` of walker at `(-0.63, 0)` with
    //     `avoidance_weight = 5`): covers (i) `(-1.372, 0)` (BFS-connected U-barrier member) and
    //     (ii) `(-1.40, 0)` alone (non-member), both taking `pad = 0.18`'s 2-leg receding diagonal
    //     on tick 1 (`pos.x < -0.63 && pos.z > 0.25`, since `pad = 0.18`'s `p_back = -0.72` is
    //     blocked by the behind peer before the loop reaches `pad = 0.01`), (iii) `(-1.40, 0)`
    //     flanked by `(-1.45, ±0.72)` at extreme `(v=10, a=500, w=5)` forcing exact `0.06 m`
    //     `retreat_perp` on tick 1 (zero behind/flanking peer displacement across all 60 ticks;
    //     post-retreat `side_long = 0.0` ticks move `0.33 m/tick` through a `0.04 m` slot so front
    //     peers are only bounded on tick 1 here), and (iv) the same flanked peer-only
    //     `retreat_perp` at `(v=2, a=12, w=5)` with `<= 1e-4` displacement across every front and
    //     behind peer for all 60 ticks.
    for (label, max_speed, max_accel, extra_peers, expect_perp, check_front_after_60) in [
        (
            "u-barrier-diag",
            10.0_f32,
            500.0_f32,
            vec![p(-1.372, 0.0)],
            false,
            true,
        ),
        (
            "non-member-diag",
            10.0_f32,
            500.0_f32,
            vec![p(-1.40, 0.0)],
            false,
            true,
        ),
        (
            "non-member-retreat-perp-flanked-extreme",
            10.0_f32,
            500.0_f32,
            vec![p(-1.40, 0.0), p(-1.45, -0.72), p(-1.45, 0.72)],
            true,
            false,
        ),
        (
            "non-member-retreat-perp-flanked-default-accel",
            2.0_f32,
            12.0_f32,
            vec![p(-1.40, 0.0), p(-1.45, -0.72), p(-1.45, 0.72)],
            true,
            true,
        ),
    ] {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.63, 0.0)));
        let mut ag = NavAgent::new(0.34, max_speed).with_target(p(4.0, 0.0));
        ag.max_accel = max_accel;
        ag.avoidance_weight = 5.0;
        s.world.insert(e, ag);
        let mut peer_ids = Vec::new();
        for pos in [p(0.0, -1.02), p(0.0, -0.34), p(0.0, 0.34), p(0.0, 1.02)]
            .into_iter()
            .chain(extra_peers)
        {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
            peer_ids.push((a, pos));
        }
        for tick in 1..=60 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            if tick == 1 {
                if expect_perp {
                    assert!(
                        pos.x >= -0.6901 && pos.x < -0.63,
                        "7c ({label}) tick 1 retreat_perp must retreat within [-0.69, -0.63): pos={pos:?}"
                    );
                    assert!(
                        pos.z.abs() <= 1e-4,
                        "7c ({label}) tick 1 retreat_perp must move purely along -X: pos={pos:?}"
                    );
                } else {
                    assert!(
                        pos.x < -0.63 && pos.z > 0.25,
                        "7c ({label}) tick 1 2-leg diagonal must step backward and +Z: pos={pos:?}"
                    );
                }
                for &(pid, init) in &peer_ids {
                    let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
                    assert!(
                        cur.distance(init) <= 1e-4,
                        "7c ({label}) tick 1 displaced stationary peer {init:?} by {}",
                        cur.distance(init)
                    );
                }
            }
        }
        let nav = s.world.resource::<NavTelemetry>();
        assert!(
            nav.peak_agent_overlap <= 1e-4,
            "7c ({label}) peer-only soft halo overlapped behind peer: peak={}",
            nav.peak_agent_overlap
        );
        for (pid, init) in peer_ids {
            if !check_front_after_60 && init.x >= 0.0 {
                continue;
            }
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 1e-4,
                "7c ({label}) displaced stationary peer {init:?} by {}",
                cur.distance(init)
            );
        }
    }

    // 8. End-to-end asymmetric 6-peer barrier starting at `(-0.015, -0.065)`: retreats and routes
    //    consistently around the shorter `+Z` end (`max_z > 1.5 && min_z > -0.5`) to `Arrived`
    //    with `<= 1e-4` peak overlap.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.015, -0.065)));
        s.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0)));
        for pos in [
            p(0.71, 0.0),
            p(0.71, 1.0),
            p(0.05, 1.5),
            p(0.67, -1.0),
            p(0.67, -2.0),
            p(0.67, -2.9),
        ] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
        }
        let mut max_z = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut arrived = None;
        for tick in 1..=500 {
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            if pos.z > max_z {
                max_z = pos.z;
            }
            if pos.z < min_z {
                min_z = pos.z;
            }
            if s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived.get_or_insert(tick);
                break;
            }
        }
        assert!(arrived.is_some(), "asymmetric 6-peer barrier must arrive");
        assert!(
            max_z > 1.5 && min_z > -0.5,
            "asymmetric barrier must route consistently around shorter +Z end: min_z={min_z} max_z={max_z}"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
    }

    // 9. Moving-peer deflection during a validated diagonal retreat (`A` at `(-0.67, 0.20)` ->
    //    `(4.0, 0.20)`, `M` at `(-0.67, 1.40)` moving `(0, -2.0)`, non-member stationary peer `S`
    //    or non-blocking cylinder at `(-1.34, 0.05)`): Step 4a/4b re-enables stationary-peer and
    //    obstacle soft halos/CPA whenever a moving peer deflects `steer`, keeping tick-1
    //    pre-push-out clearance `>= 0.68 - 1e-4` for both cases, `peak_agent_overlap <= 1e-4`,
    //    and `S` displacement `<= 0.005`.
    for use_obstacle in [false, true] {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.67, 0.20)));
        let mut ag = NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.20));
        ag.max_accel = 25.0;
        ag.velocity = Vec3::new(-0.355, 0.0, 1.968);
        s.world.insert(e, ag);
        let m = s.world.spawn();
        s.world
            .insert(m, Transform::from_translation(p(-0.67, 1.40)));
        let mut mag = NavAgent::new(0.34, 2.0).with_target(p(-0.67, -6.0));
        mag.max_accel = 25.0;
        mag.velocity = Vec3::new(0.0, 0.0, -2.0);
        s.world.insert(m, mag);
        for z in [-1.8_f32, -0.6, 0.6, 1.8] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(p(0.0, z)));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
        }
        let s_pos = p(-1.34, 0.05);
        let s_peer = if use_obstacle {
            let o = s.world.spawn();
            s.world.insert(o, Transform::from_translation(s_pos));
            let mut obs = NavObstacle::cylinder(0.34, 1.0);
            obs.blocks_path = false;
            s.world.insert(o, obs);
            None
        } else {
            let sp = s.world.spawn();
            s.world.insert(sp, Transform::from_translation(s_pos));
            s.world.insert(sp, NavAgent::new(0.34, 2.0));
            Some(sp)
        };
        let dt = 1.0_f32 / 30.0_f32;
        for tick in 1..=60 {
            let prev_pos = s.world.column::<Transform>().get(e).unwrap().translation;
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            let vel = s.world.column::<NavAgent>().get(e).unwrap().velocity;
            let pre_push = prev_pos + vel * dt;
            if tick == 1 {
                assert!(
                    pre_push.distance(s_pos) >= 0.68 - 1e-4,
                    "9 (obs={use_obstacle}) tick 1 pre-push-out step entered S (soft halo did not engage): pre_push={pre_push:?} dist={} vel={vel:?}",
                    pre_push.distance(s_pos)
                );
                assert!(
                    pos.distance(pre_push) <= 1e-4,
                    "9 (obs={use_obstacle}) tick 1 relied on Step 5/6 push_out rescue: pos={pos:?} pre_push={pre_push:?}"
                );
            }
            if use_obstacle {
                assert!(
                    pos.distance(s_pos) >= 0.68 - 1e-4,
                    "9 (obstacle) moving-peer deflection pushed walker into cylinder: dist={}",
                    pos.distance(s_pos)
                );
            }
        }
        assert!(
            s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4,
            "9 (obs={use_obstacle}) moving-peer deflection overlapped peers: peak={}",
            s.world.resource::<NavTelemetry>().peak_agent_overlap
        );
        if let Some(sp) = s_peer {
            let cur = s.world.column::<Transform>().get(sp).unwrap().translation;
            assert!(
                cur.distance(s_pos) <= 0.005,
                "9 moving-peer deflection displaced non-member peer S by {}",
                cur.distance(s_pos)
            );
        }
    }

    // 10. Tight back wall `x = -0.70` with `move_along_surface` `1e-4 m` pullback (`x = -0.6999`),
    //     `r = 0.80` peers at `(0.445, -2.0), (0.445, 0.0), (0.445, 2.0)`, starting at `(-0.6999, -0.5)`
    //     toward `(4.0, 1.0)`: glides along the back wall at full speed and arrives promptly
    //     (`<= 300` ticks) without millimeter-leg crawl or peer overlap.
    {
        let tight_quad = NavMesh::from_polys(
            vec![
                p(-0.70, -10.0),
                p(-0.70, 10.0),
                p(10.0, 10.0),
                p(10.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(tight_quad);
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.6999, -0.5)));
        let mut ag = NavAgent::new(0.34, 2.0).with_target(p(4.0, 1.0));
        ag.max_accel = 25.0;
        s.world.insert(e, ag);
        let mut peer_ids = Vec::new();
        for pos in [p(0.445, -2.0), p(0.445, 0.0), p(0.445, 2.0)] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(pos));
            s.world.insert(a, NavAgent::new(0.80, 2.0));
            peer_ids.push((a, pos));
        }
        let mut arrived = None;
        for tick in 1..=300 {
            s.step().unwrap();
            if s.world.column::<NavAgent>().get(e).unwrap().status == NavAgentStatus::Arrived {
                arrived.get_or_insert(tick);
                break;
            }
        }
        assert!(
            arrived.is_some(),
            "10 x=-0.6999 pullback wall glide must arrive promptly (<= 300 ticks)"
        );
        assert!(s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4);
        for (pid, init) in peer_ids {
            let cur = s.world.column::<Transform>().get(pid).unwrap().translation;
            assert!(
                cur.distance(init) <= 0.005,
                "10 pullback wall glide displaced peer {init:?} by {}",
                cur.distance(init)
            );
        }
    }

    // 11. Stationary-peer hard overlap during a validated retreat (`ai = (-0.66, 0.0)` overlapping
    //     front peer `F` with `U1/U2` flanking it, flanking cylinders `(-1.371, ±0.70)`, and behind
    //     obstacle `O_back` or behind stationary peer `P_back` in both spawn orders): lifting
    //     `max_leg_speed` to `max_speed` must immediately re-enable Step 4b obstacle and Step 4a
    //     non-member stationary-peer soft halos/CPA/lookahead in peer-order-invariant fashion so
    //     tick 1's pre-push-out step never accelerates blindly into `O_back`/`P_back`.
    {
        let dt = 1.0_f32 / 30.0_f32;
        let back_pos = p(-1.38, 0.0);

        // 11a. Behind non-blocking obstacle `O_back = (-1.38, 0.0)`: Step 4b soft halo counters
        //      `F`'s hard push-out before Step 5 `push_out_obstacles_on_surface`.
        {
            let mut s = default_sim(&app);
            s.world.opaque_mut::<NavMesh>().replace(open_quad());
            let e = s.world.spawn();
            let prev_pos = p(-0.66, 0.0);
            s.world.insert(e, Transform::from_translation(prev_pos));
            let mut ag = NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0));
            ag.max_accel = 25.0;
            ag.velocity = Vec3::new(-0.64, 0.0, 0.0);
            s.world.insert(e, ag);
            for pos in [p(0.0, 0.0), p(0.0, -0.68), p(0.0, 0.68)] {
                let a = s.world.spawn();
                s.world.insert(a, Transform::from_translation(pos));
                s.world.insert(a, NavAgent::new(0.34, 2.0));
            }
            for pos in [back_pos, p(-1.371, -0.70), p(-1.371, 0.70)] {
                let o = s.world.spawn();
                s.world.insert(o, Transform::from_translation(pos));
                let mut obs = NavObstacle::cylinder(0.34, 1.0);
                obs.blocks_path = false;
                s.world.insert(o, obs);
            }
            s.step().unwrap();
            let pos = s.world.column::<Transform>().get(e).unwrap().translation;
            let vel = s.world.column::<NavAgent>().get(e).unwrap().velocity;
            let pre_push = prev_pos + vel * dt;
            assert!(
                pre_push.distance(back_pos) >= 0.68 - 1e-4,
                "11a hard overlap must unsuppress Step 4b soft halo before Step 5 push_out: pre_push={pre_push:?} dist={} vel={vel:?}",
                pre_push.distance(back_pos)
            );
            assert!(
                pos.distance(pre_push) <= 1e-4,
                "11a relied on Step 5 push_out rescue: pos={pos:?} pre_push={pre_push:?}"
            );
        }

        // 11b. Behind non-member stationary peer `P_back = (-1.45, 0.0)` (`1.45 > 1.44` from `F`,
        //      so outside BFS `members`, outside `+0.05 m` soft halo, inside CPA) spawned before
        //      vs. after `F`: unsuppressed CPA against post-overlap `eff_cur_v` must actively
        //      deflect laterally (`|vel.z| > 0.15`), stay clear, and match bit-for-bit in both orders.
        {
            let non_member_back = p(-1.45, 0.0);
            let mut peer_vel_bits: Option<[u32; 3]> = None;
            for back_first in [true, false] {
                let mut s = default_sim(&app);
                s.world.opaque_mut::<NavMesh>().replace(open_quad());
                let e = s.world.spawn();
                let prev_pos = p(-0.66, 0.0);
                s.world.insert(e, Transform::from_translation(prev_pos));
                let mut ag = NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0));
                ag.max_accel = 25.0;
                ag.velocity = Vec3::new(-0.64, 0.0, 0.0);
                s.world.insert(e, ag);
                let mut p_back_id = None;
                let peer_order: [Vec3; 4] = if back_first {
                    [non_member_back, p(0.0, 0.0), p(0.0, -0.68), p(0.0, 0.68)]
                } else {
                    [p(0.0, 0.0), p(0.0, -0.68), p(0.0, 0.68), non_member_back]
                };
                for pos in peer_order {
                    let a = s.world.spawn();
                    s.world.insert(a, Transform::from_translation(pos));
                    s.world.insert(a, NavAgent::new(0.34, 2.0));
                    if pos == non_member_back {
                        p_back_id = Some(a);
                    }
                }
                for pos in [p(-1.371, -0.70), p(-1.371, 0.70)] {
                    let o = s.world.spawn();
                    s.world.insert(o, Transform::from_translation(pos));
                    let mut obs = NavObstacle::cylinder(0.34, 1.0);
                    obs.blocks_path = false;
                    s.world.insert(o, obs);
                }
                s.step().unwrap();
                let vel = s.world.column::<NavAgent>().get(e).unwrap().velocity;
                let pre_push = prev_pos + vel * dt;
                assert!(
                    vel.z.abs() > 0.15,
                    "11b (back_first={back_first}) hard overlap must unsuppress non-member CPA lateral deflection: vel={vel:?}"
                );
                assert!(
                    pre_push.distance(non_member_back) >= 0.68 - 1e-4,
                    "11b (back_first={back_first}) pre-push-out step entered P_back: pre_push={pre_push:?} dist={}",
                    pre_push.distance(non_member_back)
                );
                let p_back_cur = s
                    .world
                    .column::<Transform>()
                    .get(p_back_id.unwrap())
                    .unwrap()
                    .translation;
                assert!(
                    p_back_cur.distance(non_member_back) <= 1e-4,
                    "11b (back_first={back_first}) displaced P_back by {}",
                    p_back_cur.distance(non_member_back)
                );
                let bits = vel.to_array().map(f32::to_bits);
                match peer_vel_bits {
                    None => peer_vel_bits = Some(bits),
                    Some(expected) => assert_eq!(
                        bits, expected,
                        "11b hard-overlap CPA unsuppression depended on peer spawn order"
                    ),
                }
            }
        }

        // 11c. Behind BFS-member stationary peer inside `+0.05 m` soft halo (`(-1.362, 0.0)`,
        //      `dist = 0.702`, `1.372 < 1.44` from `F`), with front peers at `(0.01, 0),
        //      (0.01, ±0.68)` so `diag_cand` emits a validated receding diagonal
        //      (`suppress_retreat_halos == true`, verified in unit test 18) and `max_accel = 100.0`
        //      reaches `next_vel` in 1 tick: unsuppressed soft halo (`+0.84`) opposes `F`'s `-1.80`
        //      push (`vel.x ≈ -0.97 > -1.25` vs. `-1.40` if suppressed) and matches bit-for-bit
        //      across both spawn orders.
        {
            let halo_back = p(-1.362, 0.0);
            let mut halo_vel_bits: Option<[u32; 3]> = None;
            for back_first in [true, false] {
                let mut s = default_sim(&app);
                s.world.opaque_mut::<NavMesh>().replace(open_quad());
                let e = s.world.spawn();
                let prev_pos = p(-0.66, 0.0);
                s.world.insert(e, Transform::from_translation(prev_pos));
                let mut ag = NavAgent::new(0.34, 2.0).with_target(p(4.0, 0.0));
                ag.max_accel = 100.0;
                s.world.insert(e, ag);
                let peer_order: [Vec3; 4] = if back_first {
                    [halo_back, p(0.01, 0.0), p(0.01, -0.68), p(0.01, 0.68)]
                } else {
                    [p(0.01, 0.0), p(0.01, -0.68), p(0.01, 0.68), halo_back]
                };
                for pos in peer_order {
                    let a = s.world.spawn();
                    s.world.insert(a, Transform::from_translation(pos));
                    s.world.insert(a, NavAgent::new(0.34, 2.0));
                }
                s.step().unwrap();
                let vel = s.world.column::<NavAgent>().get(e).unwrap().velocity;
                assert!(
                    vel.x > -1.25,
                    "11c (back_first={back_first}) hard overlap must unsuppress behind peer soft halo (expected vel.x > -1.25 vs -1.40 suppressed): vel={vel:?}"
                );
                let bits = vel.to_array().map(f32::to_bits);
                match halo_vel_bits {
                    None => halo_vel_bits = Some(bits),
                    Some(expected) => assert_eq!(
                        bits, expected,
                        "11c hard-overlap soft-halo unsuppression depended on peer spawn order"
                    ),
                }
            }
        }
    }

    // 12. Moving-peer `-fwd` soft-halo deflection during a `chosen.side_long < 0.0` turn-brake
    //     tick with `w_spd > out_speed` (`ai = (-0.744, 0.461)` -> `(4.0, 0.0)`, `four_row`,
    //     `max_speed = 10.0`, `max_accel = 15.0`, `avoidance_weight = 5.0`, `steered_vel` carrying
    //     excess `-fwd` + `8.5 m/s` lateral speed, non-overlapping moving peer `M` (`r = 0.05`) at
    //     `ai + fwd * 0.391`): `retreat_back_cap` clamps `-raw_vel · fwd` before `speed_cap` so
    //     `M`'s `-7.35 * fwd` soft halo cannot turn `w_spd` into backward acceleration.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(open_quad());
        let start = p(-0.744, 0.461);
        let goal = p(4.0, 0.0);
        let fwd = (goal - start).normalize();
        let right = Vec3::new(-fwd.z, 0.0, fwd.x);
        let init_v_back = 1.0_f32;
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(start));
        let mut ag = NavAgent::new(0.34, 10.0).with_target(goal);
        ag.max_accel = 15.0;
        ag.avoidance_weight = 5.0;
        ag.velocity = -fwd * init_v_back + right * 8.5;
        s.world.insert(e, ag);
        for z in [-1.8_f32, -0.6, 0.6, 1.8] {
            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(p(0.0, z)));
            s.world.insert(a, NavAgent::new(0.34, 2.0));
        }
        let m_pos = start + fwd * 0.391;
        let m = s.world.spawn();
        s.world.insert(m, Transform::from_translation(m_pos));
        let mut mag = NavAgent::new(0.05, 2.0).with_target(p(4.0, 0.4));
        mag.velocity = fwd * 2.0;
        s.world.insert(m, mag);

        s.step().unwrap();
        assert!(
            s.world.resource::<NavTelemetry>().peak_agent_overlap <= 1e-4,
            "12 precondition: M at dist=0.391 > 0.39 must have zero physical overlap, peak={}",
            s.world.resource::<NavTelemetry>().peak_agent_overlap
        );
        let vel = s.world.column::<NavAgent>().get(e).unwrap().velocity;
        let post_v_back = -(vel.x * fwd.x + vel.z * fwd.z);
        assert!(
            post_v_back < init_v_back - 0.15,
            "12 moving-peer -fwd soft halo must not accelerate backward on w_spd > out_speed turn-brake tick: init_v_back={init_v_back} post_v_back={post_v_back} vel={vel:?}"
        );
    }
}

#[test]
fn issue_364_swept_step_never_crosses_local_obstacle() {
    use scrim_math::dmath;
    use scrim_math::spatial::quat_from_rotation_y;

    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let quad = |half: f32| {
        NavMesh::from_polys(
            vec![
                p(-half, -half),
                p(-half, half),
                p(half, half),
                p(half, -half),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap()
    };
    let min_seg_dist_xz = |a: Vec3, b: Vec3, c: Vec3| -> f64 {
        let abx = b.x as f64 - a.x as f64;
        let abz = b.z as f64 - a.z as f64;
        let acx = c.x as f64 - a.x as f64;
        let acz = c.z as f64 - a.z as f64;
        let len_sq = abx * abx + abz * abz;
        let t = if len_sq > 0.0 {
            dmath::clamp_f64((acx * abx + acz * abz) / len_sq, 0.0, 1.0)
        } else {
            0.0
        };
        let dx = a.x as f64 + abx * t - c.x as f64;
        let dz = a.z as f64 + abz * t - c.z as f64;
        (dx * dx + dz * dz).sqrt()
    };

    let app = nav_app(30);

    // 1. Exact Issue #364 repro + speed sweep across all tunneling regimes (3.0 control,
    //    7.5 exact-center, 9.0 far-hemisphere, 12.0 far-rim, 15.0 clear-to-clear, 30.0 far jump).
    for speed in [3.0_f32, 7.5, 9.0, 12.0, 15.0, 30.0] {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        let post = s.world.spawn();
        s.world.insert(post, Transform::default());
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        let start = p(-0.25, 0.0);
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.1, speed).with_target(p(18.0, 0.0));
        agent.velocity = p(speed, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let min_d = min_seg_dist_xz(start, q, Vec3::ZERO);
        assert!(
            q.x >= -0.15 - 1e-3 && q.x <= -0.15 + 1e-5,
            "speed={speed}: integrated step should advance to near side of post without crossing: start={start:?} end={q:?}"
        );
        assert!(
            min_d >= 0.15 - 1e-5,
            "speed={speed}: step segment penetrated inflated post (min_d={min_d}): start={start:?} end={q:?}"
        );

        // Multi-tick continuation at 15 m/s: agent must never tunnel through the post on any tick.
        if speed == 15.0 {
            let mut prev = q;
            for tick in 1..30 {
                s.step().unwrap();
                let cur = s.world.column::<Transform>().get(e).unwrap().translation;
                let step_d = min_seg_dist_xz(prev, cur, Vec3::ZERO);
                assert!(
                    step_d >= 0.15 - 1e-4,
                    "speed=15 tick={tick}: multi-tick step penetrated post (min_d={step_d}): prev={prev:?} cur={cur:?}"
                );
                prev = cur;
            }
        }
    }

    // 2. Genuine tangent (z = 0.15) and different vertical decks (y = +5.0, y = -5.0) stay unobstructed.
    for (label, start, target, post_y) in [
        ("tangent", p(-0.25, 0.15), p(18.0, 0.15), 0.0_f32),
        ("upper_deck", p(-0.25, 0.0), p(18.0, 0.0), 5.0_f32),
        ("lower_deck", p(-0.25, 0.0), p(18.0, 0.0), -5.0_f32),
    ] {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        let post = s.world.spawn();
        s.world.insert(
            post,
            Transform::from_translation(Vec3::new(0.0, post_y, 0.0)),
        );
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.1, 15.0).with_target(target);
        agent.velocity = p(15.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            q.x > 0.20,
            "{label} must remain unobstructed at speed=15: start={start:?} end={q:?}"
        );
    }

    // 3. Sloped ramp: post on the same ramp blocks a fast step on the near side.
    {
        let ramp = NavMesh::from_polys(
            vec![
                Vec3::new(-10.0, 0.0, -5.0),
                Vec3::new(-10.0, 0.0, 5.0),
                Vec3::new(10.0, 2.0, 5.0),
                Vec3::new(10.0, 2.0, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(ramp);
        let post = s.world.spawn();
        s.world
            .insert(post, Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)));
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(Vec3::new(-0.25, 0.975, 0.0)));
        let mut agent = NavAgent::new(0.1, 15.0).with_target(Vec3::new(9.0, 1.9, 0.0));
        agent.velocity = p(15.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let min_d = min_seg_dist_xz(Vec3::new(-0.25, 0.975, 0.0), q, Vec3::ZERO);
        assert!(
            q.x >= -0.15 - 1e-3 && q.x <= -0.15 + 1e-4 && min_d >= 0.15 - 1e-4,
            "same-deck sloped ramp post must advance to near side without crossing: end={q:?} min_d={min_d}"
        );
    }

    // 4. Rotated thin box (`blocks_path = false`) blocks fast step on near side.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        let post = s.world.spawn();
        s.world.insert(
            post,
            Transform {
                rotation: quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
                ..Transform::default()
            },
        );
        let mut obstacle = NavObstacle::cuboid(0.05, 1.0, 0.8);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        let start = p(-0.5, 0.0);
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.1, 30.0).with_target(p(18.0, 0.0));
        agent.velocity = p(30.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let rot_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            quat_from_rotation_y(std::f32::consts::FRAC_PI_4),
            ObstacleShape::Box,
            Vec3::new(0.05, 1.0, 0.8),
            false,
        );
        assert!(
            q.x > -0.5 && q.x < 0.0,
            "rotated thin box must advance past start and stay on near side: end={q:?}"
        );
        assert!(
            rot_fp.push_out_xz(q, 0.1).is_none(),
            "rotated thin box final position must be clear: end={q:?}"
        );
        assert!(
            rot_fp.blocked_interval_on_segment(start, q, 0.1).is_none(),
            "rotated thin box step segment must not penetrate footprint: start={start:?} end={q:?}"
        );
    }

    // 5. Indexed obstacle path (>= 64 sparse cylinders + >= 4 agents with r <= 2.0), covering
    //    both the 30 Hz local Issue #364 crossing AND a 2 Hz 49 m multi-stripe diagonal jump
    //    (`(-18, -18) -> (+16.65, +16.65)`, stripes 13 -> 2) where endpoint-only `near(start) | near(end)`
    //    strictly misses stripe 0 at `(0, 0)`.
    {
        let spawn_sparse_indexed_posts = |world: &mut scrim_core::World| {
            let spawn_post = |w: &mut scrim_core::World, x: f32, z: f32| {
                let post = w.spawn();
                w.insert(post, Transform::from_translation(p(x, z)));
                let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
                obstacle.blocks_path = false;
                w.insert(post, obstacle);
            };
            // 65 sparse cylinders (triggers indexed path with a partial second 64-item block).
            spawn_post(world, 0.0, 0.0);
            for i in 0..64 {
                let x = -120.0 + (i as f32) * 4.0;
                let z = if i % 2 == 0 { -100.0 } else { 100.0 };
                spawn_post(world, x, z);
            }
        };

        // 5a. 30 Hz indexed local Issue #364 crossing.
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(150.0));
        spawn_sparse_indexed_posts(&mut s.world);
        let e0 = s.world.spawn();
        s.world
            .insert(e0, Transform::from_translation(p(-0.25, 0.0)));
        let mut a0 = NavAgent::new(0.1, 15.0).with_target(p(18.0, 0.0));
        a0.velocity = p(15.0, 0.0);
        s.world.insert(e0, a0);
        for idx in 0..3 {
            let extra = s.world.spawn();
            s.world.insert(
                extra,
                Transform::from_translation(p(-60.0 + idx as f32 * 10.0, -60.0)),
            );
            s.world.insert(extra, NavAgent::new(0.1, 2.0));
        }
        s.step().unwrap();
        let q0 = s.world.column::<Transform>().get(e0).unwrap().translation;
        let center_fp_5a = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_math::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.05, 1.0, 0.05),
            false,
        );
        let min_d0 = min_seg_dist_xz(p(-0.25, 0.0), q0, Vec3::ZERO);
        assert!(
            q0.x >= -0.15 - 1e-3 && q0.x <= -0.15 + 1e-5 && min_d0 >= 0.15 - 1e-5,
            "indexed local crossing must advance to near side without crossing: q0={q0:?} min_d0={min_d0}"
        );
        assert!(center_fp_5a.push_out_xz(q0, 0.1).is_none());
        assert!(
            center_fp_5a
                .blocked_interval_on_segment(p(-0.25, 0.0), q0, 0.1)
                .is_none()
        );

        // 5b. 2 Hz (`dt = 0.5 s`, `speed = 98.0 m/s <= 100.0`, target `(140, 140)` so
        //     `braking_approach_speed = 105.7 > 98.0`) 49 m single-tick diagonal step from
        //     `(-18, -18)` (stripe 13) to `(+16.65, +16.65)` (stripe 2, verified by the
        //     no-center-post control) across `(0, 0)` (stripe 0, disjoint from both endpoint
        //     3-stripe neighborhoods `{12,13,14}` and `{1,2,3}`).
        let app2 = nav_app(2);
        let run_5b = |with_center_post: bool| -> Vec3 {
            let mut s2 = default_sim(&app2);
            s2.world.opaque_mut::<NavMesh>().replace(quad(150.0));
            if with_center_post {
                spawn_sparse_indexed_posts(&mut s2.world);
            } else {
                for i in 0..64 {
                    let x = -120.0 + (i as f32) * 4.0;
                    let z = if i % 2 == 0 { -100.0 } else { 100.0 };
                    let post = s2.world.spawn();
                    s2.world.insert(post, Transform::from_translation(p(x, z)));
                    let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
                    obstacle.blocks_path = false;
                    s2.world.insert(post, obstacle);
                }
            }
            let e1 = s2.world.spawn();
            let start1 = p(-18.0, -18.0);
            s2.world.insert(e1, Transform::from_translation(start1));
            let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut a1 = NavAgent::new(0.1, 98.0).with_target(p(140.0, 140.0));
            a1.velocity = p(98.0 * inv_s2, 98.0 * inv_s2);
            s2.world.insert(e1, a1);
            for idx in 0..3 {
                let extra = s2.world.spawn();
                s2.world.insert(
                    extra,
                    Transform::from_translation(p(-60.0 + idx as f32 * 10.0, -60.0)),
                );
                s2.world.insert(extra, NavAgent::new(0.1, 2.0));
            }
            s2.step().unwrap();
            s2.world.column::<Transform>().get(e1).unwrap().translation
        };

        let q1_control = run_5b(false);
        assert!(
            q1_control.x >= 16.0 && q1_control.z >= 16.0,
            "5b no-center-post control must land in stripe 2 (>= 16.0, disjoint from stripe 0): q1_control={q1_control:?}"
        );
        let start1 = p(-18.0, -18.0);
        let q1 = run_5b(true);
        let min_d1 = min_seg_dist_xz(start1, q1, Vec3::ZERO);
        let center_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_math::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.05, 1.0, 0.05),
            false,
        );
        assert!(
            q1.x > -1.0 && q1.z > -1.0 && q1.x < 0.0 && q1.z < 0.0 && min_d1 >= 0.15 - 1e-5,
            "indexed multi-stripe diagonal step must advance to and clamp before midpoint post (0, 0): q1={q1:?} min_d1={min_d1}"
        );
        assert!(center_fp.push_out_xz(q1, 0.1).is_none());
        assert!(
            center_fp
                .blocked_interval_on_segment(start1, q1, 0.1)
                .is_none()
        );
    }

    // 6. `integrate_transforms = false` retains caller ownership of motion.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        s.world.resource_mut::<NavConfig>().integrate_transforms = false;
        let post = s.world.spawn();
        s.world.insert(post, Transform::default());
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        let start = p(-0.25, 0.0);
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.1, 15.0).with_target(p(18.0, 0.0));
        agent.velocity = p(15.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let vel = s.world.column::<NavAgent>().get(e).unwrap().velocity;
        assert_eq!(
            q.to_array().map(f32::to_bits),
            start.to_array().map(f32::to_bits),
            "integrate_transforms=false must never mutate Transform"
        );
        assert!(vel.is_finite() && vel.x > 0.0, "vel={vel:?}");
    }

    // 7. `snap_to_surface = false` also prevents swept crossing.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        s.world.resource_mut::<NavConfig>().snap_to_surface = false;
        let post = s.world.spawn();
        s.world.insert(post, Transform::default());
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.25, 0.0)));
        let mut agent = NavAgent::new(0.1, 15.0).with_target(p(18.0, 0.0));
        agent.velocity = p(15.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let min_d = min_seg_dist_xz(p(-0.25, 0.0), q, Vec3::ZERO);
        assert!(
            q.x >= -0.15 - 1e-3 && q.x <= -0.15 + 1e-5 && min_d >= 0.15 - 1e-5,
            "snap_to_surface=false must advance to near side without crossing: end={q:?} min_d={min_d}"
        );
    }

    // 8. Already-overlapping start escapes cleanly without freezing.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        let post = s.world.spawn();
        s.world.insert(post, Transform::default());
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        let start = p(-0.08, 0.0);
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.1, 15.0).with_target(p(18.0, 0.0));
        agent.velocity = p(15.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let dist = ((q.x as f64) * (q.x as f64) + (q.z as f64) * (q.z as f64)).sqrt();
        assert!(
            dist >= 0.15 - 1e-4,
            "already-overlapping start must escape cleanly out of post: end={q:?} dist={dist}"
        );
    }

    // 9. Wall-slide second leg into a post flush with a boundary wall stays on the near side.
    {
        let corridor = NavMesh::from_polys(
            vec![p(-5.0, -5.0), p(-5.0, 0.0), p(5.0, 0.0), p(5.0, -5.0)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(corridor);
        let post = s.world.spawn();
        s.world
            .insert(post, Transform::from_translation(p(0.25, 0.0)));
        let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
        obstacle.blocks_path = false;
        s.world.insert(post, obstacle);
        let e = s.world.spawn();
        s.world
            .insert(e, Transform::from_translation(p(-0.15, -0.05)));
        let mut agent = NavAgent::new(0.1, 20.0).with_target(p(4.0, 0.0));
        agent.velocity = p(18.0, 6.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let wall_post_fp = ObstacleFootprint::from_pose(
            p(0.25, 0.0),
            scrim_math::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.05, 1.0, 0.05),
            false,
        );
        assert!(
            q.x >= 0.09 && q.x <= 0.10 + 1e-4 && q.z >= -1e-3 && q.z <= 0.0,
            "wall-slide second leg must slide to near rim without crossing post at x=0.25: end={q:?}"
        );
        assert!(wall_post_fp.push_out_xz(q, 0.1).is_none());
    }

    // 10. Step 6 peer-separation push cannot shove a clear agent across a thin post.
    //     Five stationary peers start strictly clear of the post in Step 5 (`dist >= 1.06 > 1.05`)
    //     and sum to `corr[a].x >= +0.349` in Step 6 pass 1 (verified by the no-post control
    //     landing strictly on the far side `x > 0.35 > 0.30`), so Step 6's swept clamp fires
    //     non-vacuously to keep `a` on the near side `x <= 0.10`.
    {
        let run_step6_push = |with_post: bool| -> Vec3 {
            let mut s = default_sim(&app);
            s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
            if with_post {
                let post = s.world.spawn();
                s.world
                    .insert(post, Transform::from_translation(p(0.20, 0.0)));
                let mut obstacle = NavObstacle::cylinder(0.05, 1.0);
                obstacle.blocks_path = false;
                s.world.insert(post, obstacle);
            }

            let a = s.world.spawn();
            s.world.insert(a, Transform::from_translation(p(0.05, 0.0)));
            s.world.insert(a, NavAgent::new(0.05, 0.0));

            for z in [-0.02_f32, -0.01, 0.0, 0.01, 0.02] {
                let b = s.world.spawn();
                s.world.insert(b, Transform::from_translation(p(-0.86, z)));
                s.world.insert(b, NavAgent::new(1.0, 0.0));
            }

            s.step().unwrap();
            s.world.column::<Transform>().get(a).unwrap().translation
        };

        let qa_no_post = run_step6_push(false);
        assert!(
            qa_no_post.x > 0.35,
            "Step 6 control without post must push agent strictly past the post's far rim (> 0.30): qa_no_post={qa_no_post:?}"
        );
        let qa_with_post = run_step6_push(true);
        let min_d = min_seg_dist_xz(p(0.05, 0.0), qa_with_post, p(0.20, 0.0));
        assert!(
            qa_with_post.x >= 0.09 && qa_with_post.x <= 0.10 + 1e-4 && min_d >= 0.10 - 1e-4,
            "Step 6 peer separation must stop at near rim of post at x=0.20 without freezing or crossing: qa_with_post={qa_with_post:?} min_d={min_d}"
        );
    }

    // 11. Sloped ramp ascending vertically through `y_lo = -1.5` underneath a local cuboid
    //     (`NavObstacle::cuboid(0.5, 1.0, 0.5)`, `blocks_path = false`) stops cleanly below
    //     `y_lo` instead of slicing across the core midline and popping out the `+X` face.
    {
        let ramp_under = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, -1.98, -5.0),
                Vec3::new(-5.0, -1.98, 5.0),
                Vec3::new(5.0, -0.98, 5.0),
                Vec3::new(5.0, -0.98, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(ramp_under);
        let box_e = s.world.spawn();
        s.world.insert(box_e, Transform::default());
        let mut obstacle = NavObstacle::cuboid(0.5, 1.0, 0.5);
        obstacle.blocks_path = false;
        s.world.insert(box_e, obstacle);
        let e = s.world.spawn();
        let start = Vec3::new(-0.40, -1.52, 0.45);
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.1, 28.5).with_target(Vec3::new(4.0, -1.08, 0.45));
        agent.velocity = Vec3::new(28.5, 0.0, 0.0);
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let box_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_math::glam::Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.5, 1.0, 0.5),
            false,
        );
        assert!(
            q.y < -1.5 && q.x > -0.40 && q.x < -0.15,
            "30 Hz sloped-ramp y_lo cuboid entry must advance to and clamp below y_lo=-1.5: q={q:?}"
        );
        assert!(box_fp.push_out_xz(q, 0.1).is_none());
        assert!(box_fp.blocked_interval_on_segment(start, q, 0.1).is_none());

        // 11b. Same cuboid entered along `-Z` from outside the solid core (`start.z = 0.55 > 0.50`,
        //      `y = -1.535 < -1.50`): advances monotonically up the ramp to `y_lo = -1.50`
        //      without plunging into the core or bouncing backward behind `start`.
        let ramp_neg_z = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, -0.98, -5.0),
                Vec3::new(-5.0, -1.98, 5.0),
                Vec3::new(5.0, -1.98, 5.0),
                Vec3::new(5.0, -0.98, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s2 = default_sim(&app);
        s2.world.opaque_mut::<NavMesh>().replace(ramp_neg_z);
        let box_e2 = s2.world.spawn();
        s2.world.insert(box_e2, Transform::default());
        let mut obs2 = NavObstacle::cuboid(0.5, 1.0, 0.5);
        obs2.blocks_path = false;
        s2.world.insert(box_e2, obs2);
        let e2 = s2.world.spawn();
        let start2 = Vec3::new(0.0, -1.535, 0.55);
        s2.world.insert(e2, Transform::from_translation(start2));
        let mut ag2 = NavAgent::new(0.1, 16.2).with_target(Vec3::new(0.0, -0.98, -5.0));
        ag2.velocity = Vec3::new(0.0, 0.0, -16.2);
        s2.world.insert(e2, ag2);

        s2.step().unwrap();
        let q2 = s2.world.column::<Transform>().get(e2).unwrap().translation;
        assert!(
            q2.y < -1.5 && q2.z < start2.z && q2.z >= 0.19,
            "30 Hz outside-core -Z ramp y_lo entry must advance monotonically to y_lo without bouncing backward: q2={q2:?}"
        );
        assert!(box_fp.push_out_xz(q2, 0.1).is_none());
        assert!(
            box_fp
                .blocked_interval_on_segment(start2, q2, 0.1)
                .is_none()
        );

        // 11c. Descending sloped ramp entering `y_hi = +1.50` from above (`y = +1.52 -> +1.425`):
        //      must advance down the ramp and clamp strictly above `y_hi = +1.50`.
        let ramp_desc = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, 1.98, -5.0),
                Vec3::new(-5.0, 1.98, 5.0),
                Vec3::new(5.0, 0.98, 5.0),
                Vec3::new(5.0, 0.98, -5.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let mut s3 = default_sim(&app);
        s3.world.opaque_mut::<NavMesh>().replace(ramp_desc);
        let box_e3 = s3.world.spawn();
        s3.world.insert(box_e3, Transform::default());
        let mut obs3 = NavObstacle::cuboid(0.5, 1.0, 0.5);
        obs3.blocks_path = false;
        s3.world.insert(box_e3, obs3);
        let e3 = s3.world.spawn();
        let start3 = Vec3::new(-0.40, 1.52, 0.45);
        s3.world.insert(e3, Transform::from_translation(start3));
        let mut ag3 = NavAgent::new(0.1, 28.5).with_target(Vec3::new(4.5, 1.03, 0.45));
        ag3.velocity = Vec3::new(28.5, 0.0, 0.0);
        s3.world.insert(e3, ag3);

        s3.step().unwrap();
        let q3 = s3.world.column::<Transform>().get(e3).unwrap().translation;
        assert!(
            q3.y > 1.5 && q3.x > start3.x && q3.x < -0.15,
            "30 Hz descending sloped-ramp y_hi entry must advance to and clamp above y_hi=+1.5: q3={q3:?}"
        );
        assert!(box_fp.push_out_xz(q3, 0.1).is_none());
        assert!(
            box_fp
                .blocked_interval_on_segment(start3, q3, 0.1)
                .is_none()
        );

        // 11d. 2-poly ramp-to-flat-deck knee at exact `y == y_lo = -1.50` in 30 Hz `step_nav`:
        //      agent climbs ramp (`poly 0`) onto horizontal deck (`poly 1`) inside cylinder XZ
        //      and clamps right below the knee (`y < -1.50`) without rewinding far behind start.
        let ramp_to_flat = NavMesh::from_polys(
            vec![
                Vec3::new(-5.0, -2.0, -2.0),
                Vec3::new(-5.0, -2.0, 2.0),
                Vec3::new(-0.40, -1.50, 2.0),
                Vec3::new(-0.40, -1.50, -2.0),
                Vec3::new(5.0, -1.50, 2.0),
                Vec3::new(5.0, -1.50, -2.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]),
                PolyInput::new(vec![3, 2, 4, 5]),
            ],
        )
        .unwrap();
        let mut s4 = default_sim(&app);
        s4.world.opaque_mut::<NavMesh>().replace(ramp_to_flat);
        let cyl_e4 = s4.world.spawn();
        s4.world.insert(cyl_e4, Transform::default());
        let mut obs4 = NavObstacle::cylinder(0.5, 1.0);
        obs4.blocks_path = false;
        s4.world.insert(cyl_e4, obs4);
        let e4 = s4.world.spawn();
        let start4 = Vec3::new(-0.86, -1.55, 0.40);
        s4.world.insert(e4, Transform::from_translation(start4));
        let mut ag4 = NavAgent::new(0.1, 16.0).with_target(Vec3::new(4.0, -1.50, 0.40));
        ag4.velocity = Vec3::new(15.0, 0.0, 0.0);
        s4.world.insert(e4, ag4);

        s4.step().unwrap();
        let q4 = s4.world.column::<Transform>().get(e4).unwrap().translation;
        let cyl_fp4 = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_math::glam::Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            false,
        );
        assert!(
            q4.y < -1.5 && q4.x > -0.50 && q4.x <= -0.40,
            "30 Hz 2-poly ramp-to-flat-deck knee must advance close to knee and clamp below y_lo=-1.5: q4={q4:?}"
        );
        assert!(cyl_fp4.push_out_xz(q4, 0.1).is_none());
        assert!(
            cyl_fp4
                .blocked_interval_on_segment(start4, q4, 0.1)
                .is_none()
        );
    }

    // 12. 30 Hz single-leg `wide_box` rounded corner-cap entry (`r = 0.125`, `a = (5.125, 0.51)`,
    //     approaching ~85.4° predominantly from `+X`) must clamp on the `+X` near side instead of
    //     entering the solid core across `+Z` and ejecting out the perpendicular `+Z` face.
    {
        let mut s = default_sim(&app);
        s.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        let box_e = s.world.spawn();
        s.world.insert(box_e, Transform::default());
        let mut obs = NavObstacle::cuboid(5.0, 1.0, 0.5);
        obs.blocks_path = false;
        s.world.insert(box_e, obs);
        let e = s.world.spawn();
        let start = p(5.125, 0.51);
        let target = p(4.125, 0.49);
        s.world.insert(e, Transform::from_translation(start));
        let mut agent = NavAgent::new(0.125, 31.0).with_target(target);
        agent.velocity = (target - start) * 30.0;
        s.world.insert(e, agent);

        s.step().unwrap();
        let q = s.world.column::<Transform>().get(e).unwrap().translation;
        let wide_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            scrim_math::glam::Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(5.0, 1.0, 0.5),
            false,
        );
        assert!(
            q.x >= 5.12 && q.x <= start.x + 1e-5 && q.z < 0.55,
            "30 Hz wide_box corner-cap +X entry must clamp on near +X side without ejecting out +Z or backing behind start: q={q:?}"
        );
        assert!(wide_fp.push_out_xz(q, 0.125).is_none());
        assert!(
            wide_fp
                .blocked_interval_on_segment(start, q, 0.125)
                .is_none()
        );

        // 12b. Non-core corner-cap wrap onto perpendicular `+Z` face (`target.z = 0.505 > hz`,
        //      `max_speed = 95.0`): `dot ≈ 0.08 < 0.5` clamps on the near `+X` side instead of
        //      sliding `~3.1 m` past `x = 5.0` and ejecting out `+Z`.
        let mut s2 = default_sim(&app);
        s2.world.opaque_mut::<NavMesh>().replace(quad(20.0));
        let box_e2 = s2.world.spawn();
        s2.world.insert(box_e2, Transform::default());
        let mut obs2 = NavObstacle::cuboid(5.0, 1.0, 0.5);
        obs2.blocks_path = false;
        s2.world.insert(box_e2, obs2);
        let e2 = s2.world.spawn();
        let target2 = p(2.0, 0.505);
        s2.world.insert(e2, Transform::from_translation(start));
        let mut agent2 = NavAgent::new(0.125, 95.0).with_target(target2);
        agent2.velocity = (target2 - start) * 30.0;
        s2.world.insert(e2, agent2);

        s2.step().unwrap();
        let q2 = s2.world.column::<Transform>().get(e2).unwrap().translation;
        assert!(
            q2.x >= 5.12 && q2.x <= start.x + 1e-5 && q2.z < 0.55,
            "30 Hz wide_box non-core corner-cap wrap must clamp on near +X side without backing behind start: q2={q2:?}"
        );
        assert!(wide_fp.push_out_xz(q2, 0.125).is_none());
        assert!(
            wide_fp
                .blocked_interval_on_segment(start, q2, 0.125)
                .is_none()
        );
    }
}

/// Issue #356: A single agent navigating toward a target across an impassable narrow gap
/// between two stationary `blocks_path = false` local obstacles must never enter a sustained
/// back-and-forth oscillation cycle, must keep an initially clear start outside all solids,
/// must still arrive on every passable control, and must cleanly depart when retargeted away
/// from the gap.
#[test]
fn issue_356_local_obstacle_pinch_never_oscillates() {
    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let make_arena = || {
        NavMesh::from_polys(
            vec![
                p(-20.0, -20.0),
                p(-20.0, 20.0),
                p(20.0, 20.0),
                p(20.0, -20.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap()
    };

    // 1. Exact Issue #356 matrix (`blocks_path in [false, true]` x 5 `(count, spacing, radius)` rows).
    let mut pinch_end_pos_ab = Vec3::ZERO;
    for blocks_path in [false, true] {
        for (count, spacing, radius) in [
            (0usize, 3.0_f32, 0.38_f32),
            (1, 3.0, 0.38),
            (2, 3.0, 0.38),
            (2, 3.0, 0.34),
            (2, 3.5, 0.38),
        ] {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Default::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            let mut obs_fps = Vec::new();
            for (z, r) in [(-1.30_f32, 0.92_f32), (spacing - 1.30, 1.38)]
                .into_iter()
                .take(count)
            {
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(p(0.0, z)));
                let mut o = NavObstacle::cylinder(r, 1.0);
                o.blocks_path = blocks_path;
                sim.world.insert(e, o);
                obs_fps.push(ObstacleFootprint::from_pose(
                    p(0.0, z),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(r, 1.0, r),
                    blocks_path,
                ));
            }
            let e = sim.world.spawn();
            let a = p(-3.0, 0.0);
            sim.world.insert(e, Transform::from_translation(a));
            sim.world
                .insert(e, NavAgent::new(radius, 5.35).with_target(p(15.0, -1.8)));

            let mut prev = a;
            let mut travel = 0.0_f32;
            let mut far = 0.0_f32;
            let mut reversals = 0u32;
            let mut dir = Vec3::ZERO;
            let mut base = a;
            let mut steer_dist = 0.0_f32;
            let mut states = std::collections::BTreeSet::new();
            for i in 0..900 {
                sim.step().unwrap();
                let q = sim.world.column::<Transform>().get(e).unwrap().translation;
                for fp in &obs_fps {
                    assert!(
                        fp.push_out_xz(q, radius).is_none(),
                        "initially clear agent must stay outside solid at tick {i} \
                         (blocks_path={blocks_path} count={count} spacing={spacing} r={radius}): q={q:?}"
                    );
                }
                if i == 419 {
                    base = q;
                }
                if i >= 420 {
                    let col = sim.world.column::<NavAgent>();
                    let agent = col.get(e).unwrap();
                    states.insert((q.x.to_bits(), q.z.to_bits()));
                    steer_dist += agent.velocity.length() / 30.0;
                    far = scrim_math::dmath::max(far, q.distance(base));
                    travel += q.distance(prev);
                    let v = (q - prev).normalize_or_zero();
                    reversals += u32::from(dir.dot(v) < -0.8);
                    dir = v;
                }
                prev = q;
            }
            let status = sim.world.column::<NavAgent>().get(e).unwrap().status;
            let is_impassable_local =
                !blocks_path && count == 2 && spacing == 3.0 && radius == 0.38;
            if is_impassable_local {
                pinch_end_pos_ab = prev;
                assert_eq!(
                    reversals,
                    0,
                    "impassable local pinch must have zero late-window reversals (walk={travel}, steer={steer_dist}, places={})",
                    states.len()
                );
                assert!(
                    travel < 1e-3,
                    "impassable local pinch must settle instead of jittering (walk={travel}, steer={steer_dist})"
                );
                assert!(
                    steer_dist < 1e-3,
                    "impassable local pinch must not report phantom moving velocity (steer={steer_dist})"
                );
                assert_eq!(
                    states.len(),
                    1,
                    "impassable local pinch must settle to a single bit-exact resting pose"
                );
                assert!(
                    prev.x < 0.0,
                    "agent must stay on the approach side of the pinch: {prev:?}"
                );
                assert!(
                    far < 1e-3,
                    "settled agent must remain at its resting pose (far={far})"
                );
                // Changing the target away from the gap must allow immediate clean departure & arrival.
                for next_target in [p(-5.0, 0.0), p(0.0, -10.0)] {
                    sim.world
                        .column_mut::<NavAgent>()
                        .get_mut(e)
                        .unwrap()
                        .set_target(next_target);
                    for _ in 0..300 {
                        sim.step().unwrap();
                        let q = sim.world.column::<Transform>().get(e).unwrap().translation;
                        for fp in &obs_fps {
                            assert!(
                                fp.push_out_xz(q, radius).is_none(),
                                "departure to {next_target:?} overlapped obstacle at {q:?}"
                            );
                        }
                    }
                    assert_eq!(
                        sim.world.column::<NavAgent>().get(e).unwrap().status,
                        NavAgentStatus::Arrived,
                        "settled agent must depart and arrive cleanly when retargeted to {next_target:?}"
                    );
                }
            } else {
                assert_eq!(
                    status,
                    NavAgentStatus::Arrived,
                    "passable or path-blocking control must arrive (blocks={blocks_path} count={count} sp={spacing} r={radius})"
                );
            }
        }
    }

    // 2. Obstacle insertion-order permutation invariance (B before A) AND non-vacuous indexed
    //    broadphase parity (66 obstacles + 4 agents with r <= 2.0) must match A-before-B per-tick
    //    (both position and velocity) bit-for-bit across all 900 ticks.
    let run_pinch_trace = |order: [(f32, f32); 2], extra_fillers: usize, extra_agents: usize| {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        for (z, r) in order {
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(p(0.0, z)));
            let mut o = NavObstacle::cylinder(r, 1.0);
            o.blocks_path = false;
            sim.world.insert(e, o);
        }
        for k in 0..extra_fillers {
            let e = sim.world.spawn();
            let fx = 120.0 + (k as f32) * 3.0;
            let fz = 120.0 + ((k % 8) as f32) * 3.0;
            sim.world.insert(e, Transform::from_translation(p(fx, fz)));
            let mut o = NavObstacle::cylinder(0.4, 1.0);
            o.blocks_path = false;
            sim.world.insert(e, o);
        }
        for k in 0..extra_agents {
            let dummy = sim.world.spawn();
            sim.world.insert(
                dummy,
                Transform::from_translation(p(-150.0 - (k as f32) * 5.0, -150.0)),
            );
            sim.world.insert(dummy, NavAgent::new(0.38, 2.0));
        }
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-3.0, 0.0)));
        sim.world
            .insert(e, NavAgent::new(0.38, 5.35).with_target(p(15.0, -1.8)));
        let mut trace = Vec::with_capacity(900);
        for _ in 0..900 {
            sim.step().unwrap();
            let q = sim.world.column::<Transform>().get(e).unwrap().translation;
            let v = sim.world.column::<NavAgent>().get(e).unwrap().velocity;
            trace.push((
                q.x.to_bits(),
                q.y.to_bits(),
                q.z.to_bits(),
                v.x.to_bits(),
                v.y.to_bits(),
                v.z.to_bits(),
            ));
        }
        trace
    };
    let trace_ab = run_pinch_trace([(-1.30, 0.92), (1.70, 1.38)], 0, 0);
    assert_eq!(
        (trace_ab[899].0, trace_ab[899].1, trace_ab[899].2),
        (
            pinch_end_pos_ab.x.to_bits(),
            pinch_end_pos_ab.y.to_bits(),
            pinch_end_pos_ab.z.to_bits()
        )
    );
    let trace_ba = run_pinch_trace([(1.70, 1.38), (-1.30, 0.92)], 0, 0);
    assert_eq!(
        trace_ba, trace_ab,
        "swapping A/B spawn order must match per-tick (pos, velocity) bit-for-bit"
    );
    let trace_idx = run_pinch_trace([(1.70, 1.38), (-1.30, 0.92)], 64, 3);
    assert_eq!(
        trace_idx, trace_ab,
        "66-obstacle + 4-agent indexed broadphase must match direct per-tick (pos, velocity) bit-for-bit"
    );

    // 3. Speed, tick-rate, max-weight (`5.0`), symmetric-target, and avoidance-off sweeps.
    for &(label, tick_hz, max_speed, start, target, avoid_weight, avoid_iters) in &[
        (
            "30Hz_v0.5",
            30u32,
            0.5_f32,
            p(-3.0, 0.0),
            p(15.0, -1.8),
            1.0_f32,
            2u32,
        ),
        ("30Hz_v1.0", 30, 1.0, p(-3.0, 0.0), p(15.0, -1.8), 1.0, 2),
        ("30Hz_v2.0", 30, 2.0, p(-3.0, 0.0), p(15.0, -1.8), 1.0, 2),
        ("30Hz_v12.0", 30, 12.0, p(-3.0, 0.0), p(15.0, -1.8), 1.0, 2),
        ("60Hz_v5.35", 60, 5.35, p(-3.0, 0.0), p(15.0, -1.8), 1.0, 2),
        (
            "120Hz_v5.35",
            120,
            5.35,
            p(-3.0, 0.0),
            p(15.0, -1.8),
            1.0,
            2,
        ),
        (
            "30Hz_w5.0_v5.35",
            30,
            5.35,
            p(-3.0, 0.0),
            p(15.0, -1.8),
            5.0,
            2,
        ),
        (
            "120Hz_w5.0_v5.35",
            120,
            5.35,
            p(-3.0, 0.0),
            p(15.0, -1.8),
            5.0,
            2,
        ),
        (
            "30Hz_sym_target",
            30,
            5.35,
            p(-3.0, 0.0),
            p(15.0, 0.0),
            1.0,
            2,
        ),
        (
            "30Hz_avoid_w0",
            30,
            5.35,
            p(-3.0, 0.0),
            p(15.0, -1.8),
            0.0,
            2,
        ),
        (
            "30Hz_avoid_i0",
            30,
            5.35,
            p(-3.0, 0.0),
            p(15.0, -1.8),
            1.0,
            0,
        ),
        (
            "30Hz_cusp_avoid_w0",
            30,
            5.35,
            p(-0.300, -0.035),
            p(15.0, -1.8),
            0.0,
            2,
        ),
    ] {
        let mut app = App::new();
        app.tick_hz = tick_hz;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        sim.world.resource_mut::<NavConfig>().avoidance_iterations = avoid_iters;
        let obs_specs = [(-1.30_f32, 0.92_f32), (1.70, 1.38)];
        let obs_fps: Vec<_> = obs_specs
            .iter()
            .map(|&(z, r)| {
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(p(0.0, z)));
                let mut o = NavObstacle::cylinder(r, 1.0);
                o.blocks_path = false;
                sim.world.insert(e, o);
                ObstacleFootprint::from_pose(
                    p(0.0, z),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(r, 1.0, r),
                    false,
                )
            })
            .collect();
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(start));
        let mut ag = NavAgent::new(0.38, max_speed).with_target(target);
        ag.avoidance_weight = avoid_weight;
        sim.world.insert(e, ag);

        let total_ticks = (tick_hz * 30) as usize;
        let measure_start = (tick_hz * 14) as usize;
        let mut prev = start;
        let mut travel = 0.0_f32;
        let mut steer_dist = 0.0_f32;
        let mut reversals = 0u32;
        let mut dir = Vec3::ZERO;
        let mut states = std::collections::BTreeSet::new();
        for i in 0..total_ticks {
            sim.step().unwrap();
            let q = sim.world.column::<Transform>().get(e).unwrap().translation;
            for fp in &obs_fps {
                assert!(
                    fp.push_out_xz(q, 0.38).is_none(),
                    "{label} tick {i}: overlapped obstacle at {q:?}"
                );
            }
            if i >= measure_start {
                let col = sim.world.column::<NavAgent>();
                let agent = col.get(e).unwrap();
                states.insert((q.x.to_bits(), q.z.to_bits()));
                steer_dist += agent.velocity.length() / (tick_hz as f32);
                travel += q.distance(prev);
                let v = (q - prev).normalize_or_zero();
                reversals += u32::from(dir.dot(v) < -0.8);
                dir = v;
            }
            prev = q;
        }
        assert_eq!(
            reversals,
            0,
            "{label}: must have zero late-window reversals (walk={travel}, steer={steer_dist}, places={})",
            states.len()
        );
        let final_col = sim.world.column::<NavAgent>();
        let final_ag = final_col.get(e).unwrap();
        assert!(
            travel < 1e-3 && steer_dist < 1e-3 && states.len() == 1,
            "{label}: must settle cleanly (walk={travel}, steer={steer_dist}, places={}, pos={prev:?}, vel={:?}, status={:?})",
            states.len(),
            final_ag.velocity,
            final_ag.status
        );
    }

    // 3b. Passable narrow gap controls (`r = 0.34`, 2 cm clear gap): slow (`0.5 m/s`) AND max
    //     `avoidance_weight = 5.0` (`30 Hz` & `120 Hz` at `5.35 m/s`) must traverse with zero
    //     overlap and zero direction reversals and arrive cleanly.
    for &(label, tick_hz, max_speed, avoid_weight, max_ticks) in &[
        ("passable_v0.5", 30u32, 0.5_f32, 1.0_f32, 1400usize),
        ("passable_30Hz_w5.0", 30, 5.35, 5.0, 600),
        ("passable_120Hz_w5.0", 120, 5.35, 5.0, 2400),
    ] {
        let mut app = App::new();
        app.tick_hz = tick_hz;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        for (z, r) in [(-1.30_f32, 0.92_f32), (1.70, 1.38)] {
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(p(0.0, z)));
            let mut o = NavObstacle::cylinder(r, 1.0);
            o.blocks_path = false;
            sim.world.insert(e, o);
        }
        let e = sim.world.spawn();
        let a = p(-3.0, 0.0);
        sim.world.insert(e, Transform::from_translation(a));
        let mut ag = NavAgent::new(0.34, max_speed).with_target(p(15.0, -1.8));
        ag.avoidance_weight = avoid_weight;
        sim.world.insert(e, ag);
        let mut prev = a;
        let mut dir = Vec3::ZERO;
        let mut reversals = 0u32;
        for _ in 0..max_ticks {
            sim.step().unwrap();
            assert_eq!(
                sim.world.resource::<NavTelemetry>().max_agent_overlap,
                0.0,
                "{label}: must remain overlap-free"
            );
            let q = sim.world.column::<Transform>().get(e).unwrap().translation;
            let v = (q - prev).normalize_or_zero();
            if v != Vec3::ZERO {
                reversals += u32::from(dir.dot(v) < -0.8);
                dir = v;
            }
            prev = q;
        }
        assert_eq!(
            reversals, 0,
            "{label}: must traverse gap with zero reversals"
        );
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "{label}: must smoothly traverse the 2 cm clear gap and arrive"
        );
    }

    // 4. Rotated cuboid V-pinch & 3-way cylinder pinch (all 6 permutations bit-exact).
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let yaw = 0.45_f32;
        let q1 = scrim_math::spatial::quat_from_rotation_y(yaw);
        let q2 = scrim_math::spatial::quat_from_rotation_y(-yaw);
        let box_specs = [(p(0.0, -0.95), q1), (p(0.0, 0.95), q2)];
        let fps: Vec<_> = box_specs
            .iter()
            .map(|&(pos, rot)| {
                let e = sim.world.spawn();
                let xf = Transform {
                    translation: pos,
                    rotation: rot,
                    scale: Vec3::ONE,
                };
                let norm_rot = scrim_nav::validate_nav_transform(e, &xf, "NavObstacle").unwrap();
                sim.world.insert(e, xf);
                let mut o = NavObstacle::cuboid(1.0, 1.0, 0.5);
                o.blocks_path = false;
                sim.world.insert(e, o);
                ObstacleFootprint::from_pose(
                    pos,
                    norm_rot,
                    ObstacleShape::Box,
                    Vec3::new(1.0, 1.0, 0.5),
                    false,
                )
            })
            .collect();
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-4.0, 0.0)));
        sim.world
            .insert(e, NavAgent::new(0.38, 5.35).with_target(p(10.0, 0.1)));
        let mut prev = p(-4.0, 0.0);
        let mut travel = 0.0_f32;
        let mut steer_dist = 0.0_f32;
        let mut reversals = 0u32;
        let mut dir = Vec3::ZERO;
        let mut states = std::collections::BTreeSet::new();
        for i in 0..900 {
            sim.step().unwrap();
            let q = sim.world.column::<Transform>().get(e).unwrap().translation;
            assert_eq!(
                sim.world.resource::<NavTelemetry>().max_agent_overlap,
                0.0,
                "rotated cuboid pinch tick {i}: telemetry reported overlap at {q:?}"
            );
            for fp in &fps {
                assert!(
                    fp.push_out_xz(q, 0.38).is_none(),
                    "rotated cuboid pinch tick {i}: overlapped at {q:?}"
                );
            }
            if i >= 420 {
                let col = sim.world.column::<NavAgent>();
                let ag = col.get(e).unwrap();
                states.insert((q.x.to_bits(), q.z.to_bits()));
                steer_dist += ag.velocity.length() / 30.0;
                travel += q.distance(prev);
                let v = (q - prev).normalize_or_zero();
                reversals += u32::from(dir.dot(v) < -0.8);
                dir = v;
            }
            prev = q;
        }
        assert_eq!(reversals, 0, "rotated cuboid pinch must not oscillate");
        assert!(
            travel < 1e-3 && steer_dist < 1e-3 && states.len() == 1,
            "rotated cuboid pinch must settle (walk={travel}, steer={steer_dist}, places={})",
            states.len()
        );
    }

    // 4b. 3-way concave pocket (3 overlapping cylinders meeting at the pinch cusp), verifying
    //     clean settling across all 6 obstacle spawn-order permutations (pre-existing `>= 3`
    //     non-damped `f32` lookahead accumulation during approach can shift the final resting pose
    //     by a few ULPs; bit-exact 6-way permutation invariance of `clamp_vel_by_obstacle_pinch`
    //     itself is verified in unit tests).
    {
        let base_specs = [
            (p(0.0, -1.30), 0.92_f32),
            (p(0.0, 1.70), 1.38_f32),
            (p(0.50, 0.0), 0.42_f32),
        ];
        let mut ref_end: Option<Vec3> = None;
        for perm in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Default::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            for idx in perm {
                let (pos, r) = base_specs[idx];
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(pos));
                let mut o = NavObstacle::cylinder(r, 1.0);
                o.blocks_path = false;
                sim.world.insert(e, o);
            }
            let e = sim.world.spawn();
            let a = p(-3.0, 0.0);
            sim.world.insert(e, Transform::from_translation(a));
            sim.world
                .insert(e, NavAgent::new(0.38, 5.35).with_target(p(15.0, -0.2)));
            let mut prev = a;
            let mut travel = 0.0_f32;
            let mut steer_dist = 0.0_f32;
            let mut reversals = 0u32;
            let mut dir = Vec3::ZERO;
            let mut states = std::collections::BTreeSet::new();
            for i in 0..900 {
                sim.step().unwrap();
                assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
                let q = sim.world.column::<Transform>().get(e).unwrap().translation;
                if i >= 420 {
                    let col = sim.world.column::<NavAgent>();
                    let ag = col.get(e).unwrap();
                    states.insert((q.x.to_bits(), q.z.to_bits()));
                    steer_dist += ag.velocity.length() / 30.0;
                    travel += q.distance(prev);
                    let v = (q - prev).normalize_or_zero();
                    reversals += u32::from(dir.dot(v) < -0.8);
                    dir = v;
                }
                prev = q;
            }
            assert_eq!(reversals, 0, "3-way pinch {perm:?} must not oscillate");
            assert!(
                travel < 1e-3 && steer_dist < 1e-3 && states.len() == 1,
                "3-way pinch {perm:?} must settle (walk={travel}, steer={steer_dist}, places={})",
                states.len()
            );
            if let Some(expected) = ref_end {
                assert!(
                    prev.distance(expected) < 1e-4,
                    "3-way pinch settling pose drifted across permutation {perm:?}: {prev:?} vs {expected:?}"
                );
            } else {
                ref_end = Some(prev);
            }
        }
    }

    // 5. `integrate_transforms = false` (steering-only caller positioned just outside the cusp):
    //    (a) zero initial velocity stays zero;
    //    (b) non-zero forward initial velocity smoothly decelerates to zero;
    //    (c) avoidance disabled (`avoidance_weight == 0.0`) leaves raw preferred velocity untouched.
    {
        for (label, init_v, avoid_w, expect_zero) in [
            ("zero_init", Vec3::ZERO, 1.0_f32, true),
            ("nonzero_init", Vec3::new(5.0, 0.0, 0.0), 1.0, true),
            ("avoid_disabled", Vec3::ZERO, 0.0, false),
        ] {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Default::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            sim.world.resource_mut::<NavConfig>().integrate_transforms = false;
            for (z, r) in [(-1.30_f32, 0.92_f32), (1.70, 1.38)] {
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(p(0.0, z)));
                let mut o = NavObstacle::cylinder(r, 1.0);
                o.blocks_path = false;
                sim.world.insert(e, o);
            }
            let e = sim.world.spawn();
            let cusp_start = p(-0.303, -0.035);
            sim.world.insert(e, Transform::from_translation(cusp_start));
            let mut ag = NavAgent::new(0.38, 5.35).with_target(p(15.0, -1.8));
            ag.velocity = init_v;
            ag.avoidance_weight = avoid_w;
            sim.world.insert(e, ag);
            for _ in 0..30 {
                sim.step().unwrap();
            }
            let v = sim.world.column::<NavAgent>().get(e).unwrap().velocity;
            if expect_zero {
                assert!(
                    v.length() < 1e-4,
                    "integrate_transforms=false ({label}) at pinch cusp must decelerate to zero: {v:?}"
                );
            } else {
                assert!(
                    v.x > 4.0,
                    "integrate_transforms=false with avoidance_weight=0.0 must preserve preferred velocity: {v:?}"
                );
            }
        }
    }

    // 6. Graceful `request_stop()` (`NavAgentStatus::Stopping`) coasting into the pinch must stay
    //    overlap-free, obey `||Δv|| <= max_accel * dt`, and transition cleanly to `Idle`.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        for (z, r) in [(-1.30_f32, 0.92_f32), (1.70, 1.38)] {
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::from_translation(p(0.0, z)));
            let mut o = NavObstacle::cylinder(r, 1.0);
            o.blocks_path = false;
            sim.world.insert(e, o);
        }
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-0.32, -0.035)));
        let mut ag = NavAgent::new(0.38, 5.35);
        ag.velocity = Vec3::new(5.0, 0.0, 0.0);
        ag.request_stop();
        let max_dv = ag.max_accel / 30.0 + 1e-4;
        sim.world.insert(e, ag);
        let mut prev_v = Vec3::new(5.0, 0.0, 0.0);
        for _ in 0..30 {
            sim.step().unwrap();
            assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
            let v = sim.world.column::<NavAgent>().get(e).unwrap().velocity;
            assert!(
                (v - prev_v).length() <= max_dv,
                "Stopping agent hitting pinch must preserve ||Δv|| <= max_accel * dt: prev={prev_v:?} v={v:?}"
            );
            prev_v = v;
        }
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Idle
        );
    }

    // 7. End-to-end flush coplanar composite-wall slide (non-vacuous):
    //    (a) axis-aligned (`[-2, 0] x [0, 1]` + `[0, 2] x [0, 1]`) under both `avoidance_weight = 0.0`
    //        and `1.0`, pressing diagonally INTO the wall across the `x = 0` seam so the 1-tick
    //        segment hits BOTH inflated boxes (`seam_dual_hits > 0`) before sliding around to arrive,
    //    (b) rotated (`yaw = 0.5`, `hx = 32.0`) with an explicit `1.9e-6 m` (`<= 1 ULP`) outward
    //        placement slit under both `avoidance_weight = 0.0` and `1.0`, pressing diagonally INTO
    //        the wall across the seam (`seam_dual_hits > 0`), sliding past the seam without stall,
    //        and arriving cleanly once retargeted past the seam.
    {
        let dt = 1.0_f32 / 30.0;
        let r = 0.38_f32;
        let aa_left = ObstacleFootprint::from_pose(
            p(-1.0, 0.5),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(1.0, 1.0, 0.5),
            false,
        );
        let aa_right = ObstacleFootprint::from_pose(
            p(1.0, 0.5),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(1.0, 1.0, 0.5),
            false,
        );
        for avoid_w in [0.0_f32, 1.0_f32] {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Default::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            for cx in [-1.0_f32, 1.0_f32] {
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(p(cx, 0.5)));
                let mut o = NavObstacle::cuboid(1.0, 1.0, 0.5);
                o.blocks_path = false;
                sim.world.insert(e, o);
            }
            let e = sim.world.spawn();
            let start = p(-0.45, -0.382);
            let goal = p(2.8, 1.4);
            assert!(aa_left.push_out_xz(start, r).is_none());
            assert!(aa_right.push_out_xz(start, r).is_none());
            assert!(aa_left.push_out_xz(goal, r).is_none());
            assert!(aa_right.push_out_xz(goal, r).is_none());
            sim.world.insert(e, Transform::from_translation(start));
            let mut ag = NavAgent::new(r, 4.0).with_target(goal);
            ag.avoidance_weight = avoid_w;
            sim.world.insert(e, ag);
            let mut prev_pos = start;
            let mut seam_dual_hits = 0usize;
            for _ in 0..180 {
                sim.step().unwrap();
                assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
                let q = sim.world.column::<Transform>().get(e).unwrap().translation;
                let v = sim.world.column::<NavAgent>().get(e).unwrap().velocity;
                let raw_end = prev_pos + v * dt;
                if aa_left
                    .blocked_interval_on_segment(prev_pos, raw_end, r)
                    .is_some()
                    && aa_right
                        .blocked_interval_on_segment(prev_pos, raw_end, r)
                        .is_some()
                {
                    seam_dual_hits += 1;
                }
                assert!(
                    q.x >= prev_pos.x - 1e-4,
                    "axis-aligned flush wall (w={avoid_w}) must progress monotonically in +X: prev={prev_pos:?} q={q:?}"
                );
                prev_pos = q;
            }
            assert!(
                seam_dual_hits > 0,
                "axis-aligned flush wall (w={avoid_w}) must non-vacuously hit BOTH boxes across x=0 seam"
            );
            assert_eq!(
                sim.world.column::<NavAgent>().get(e).unwrap().status,
                NavAgentStatus::Arrived,
                "agent sliding along axis-aligned flush wall (w={avoid_w}) must arrive cleanly"
            );
        }

        // Rotated `hx = 32 m` flush composite wall with actual `1.9e-6 m` (`<= 1 ULP`) placement slit.
        let rot_arena = NavMesh::from_polys(
            vec![
                p(-100.0, -100.0),
                p(-100.0, 100.0),
                p(100.0, 100.0),
                p(100.0, -100.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )
        .unwrap();
        let q_rot = scrim_math::spatial::quat_from_rotation_y(0.5);
        let hx_big = 32.0_f32;
        let slit = 8.0e-6_f64;
        let sample_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            q_rot,
            ObstacleShape::Box,
            Vec3::new(hx_big, 1.0, 0.5),
            false,
        );
        let ax = sample_fp.axis_x;
        let az = sample_fp.axis_z;
        let ax_len = (f64::from(ax.x) * f64::from(ax.x) + f64::from(ax.z) * f64::from(ax.z)).sqrt();
        let ux = f64::from(ax.x) / ax_len;
        let uz = f64::from(ax.z) / ax_len;
        let c_left = -ax * hx_big + az * 0.5;
        let span = 2.0 * f64::from(hx_big) + slit;
        let c_right = p(
            (f64::from(c_left.x) + ux * span) as f32,
            (f64::from(c_left.z) + uz * span) as f32,
        );
        let dc = c_right - c_left;
        let actual_slit = (f64::from(dc.x) * ux + f64::from(dc.z) * uz) - 2.0 * f64::from(hx_big);
        assert!(
            actual_slit > 0.0 && actual_slit <= 1.2e-5,
            "precondition: rotated hx=32 boxes must have an actual positive <=2 ULP slit, got {actual_slit}"
        );
        let rot_left = ObstacleFootprint::from_pose(
            c_left,
            q_rot,
            ObstacleShape::Box,
            Vec3::new(hx_big, 1.0, 0.5),
            false,
        );
        let rot_right = ObstacleFootprint::from_pose(
            c_right,
            q_rot,
            ObstacleShape::Box,
            Vec3::new(hx_big, 1.0, 0.5),
            false,
        );
        for avoid_w in [0.0_f32, 1.0_f32] {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Default::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(rot_arena.clone());
            for c in [c_left, c_right] {
                let e = sim.world.spawn();
                sim.world.insert(
                    e,
                    Transform {
                        translation: c,
                        rotation: q_rot,
                        scale: Vec3::ONE,
                    },
                );
                let mut o = NavObstacle::cuboid(hx_big, 1.0, 0.5);
                o.blocks_path = false;
                sim.world.insert(e, o);
            }
            let e = sim.world.spawn();
            let start = -ax * 0.45 - az * 0.382;
            let press_goal = ax * 2.8 + az * 2.0;
            let clear_goal = ax * 2.8 - az * 0.42;
            assert!(rot_left.push_out_xz(start, r).is_none());
            assert!(rot_right.push_out_xz(start, r).is_none());
            assert!(rot_left.push_out_xz(press_goal, r).is_none());
            assert!(rot_right.push_out_xz(press_goal, r).is_none());
            assert!(rot_left.push_out_xz(clear_goal, r).is_none());
            assert!(rot_right.push_out_xz(clear_goal, r).is_none());
            sim.world.insert(e, Transform::from_translation(start));
            let mut ag = NavAgent::new(r, 4.0).with_target(press_goal);
            ag.avoidance_weight = avoid_w;
            sim.world.insert(e, ag);
            let mut prev_pos = start;
            let mut prev_proj = start.x * ax.x + start.z * ax.z;
            let mut seam_dual_hits = 0usize;
            // Phase 1: press diagonally into the rotated flush wall across the `proj = 0` slit.
            for _ in 0..40 {
                sim.step().unwrap();
                assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
                let q = sim.world.column::<Transform>().get(e).unwrap().translation;
                let v = sim.world.column::<NavAgent>().get(e).unwrap().velocity;
                let raw_end = prev_pos + v * dt;
                if rot_left
                    .blocked_interval_on_segment(prev_pos, raw_end, r)
                    .is_some()
                    && rot_right
                        .blocked_interval_on_segment(prev_pos, raw_end, r)
                        .is_some()
                {
                    seam_dual_hits += 1;
                }
                let proj = q.x * ax.x + q.z * ax.z;
                assert!(
                    proj >= prev_proj - 1e-4,
                    "rotated hx=32 flush wall (w={avoid_w}) must progress monotonically along wall: prev={prev_proj} proj={proj}"
                );
                prev_pos = q;
                prev_proj = proj;
            }
            assert!(
                seam_dual_hits > 0,
                "rotated hx=32 flush wall (w={avoid_w}) must non-vacuously hit BOTH boxes across the slit"
            );
            assert!(
                prev_proj > 1.5,
                "rotated hx=32 flush wall (w={avoid_w}) must slide cleanly past seam without stalling: proj={prev_proj}"
            );
            // Phase 2: retarget just outside the wall past the seam and confirm clean arrival.
            sim.world
                .column_mut::<NavAgent>()
                .get_mut(e)
                .unwrap()
                .set_target(clear_goal);
            for _ in 0..60 {
                sim.step().unwrap();
                assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
            }
            assert_eq!(
                sim.world.column::<NavAgent>().get(e).unwrap().status,
                NavAgentStatus::Arrived,
                "agent sliding along rotated hx=32 flush wall (w={avoid_w}) must arrive cleanly"
            );
        }
    }

    // 8. Passable narrowing V-funnel (`0.840 m > 2 * 0.38 = 0.76 m` clear throat, `0.04 m/side < 0.08 m`
    //    soft halo): two angled boxes converging to a tight passable exit inside BOTH `+0.08 m` soft
    //    halos must traverse smoothly with zero overlap, zero reversals, and arrive cleanly.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let yaw = 0.25_f32;
        let mut v_fps = Vec::new();
        for (cz, sign) in [(-1.152_f32, -1.0_f32), (1.152, 1.0)] {
            let rot = scrim_math::spatial::quat_from_rotation_y(sign * yaw);
            let e = sim.world.spawn();
            sim.world.insert(
                e,
                Transform {
                    translation: p(0.0, cz),
                    rotation: rot,
                    scale: Vec3::ONE,
                },
            );
            let mut o = NavObstacle::cuboid(1.0, 1.0, 0.5);
            o.blocks_path = false;
            sim.world.insert(e, o);
            v_fps.push(ObstacleFootprint::from_pose(
                p(0.0, cz),
                rot,
                ObstacleShape::Box,
                Vec3::new(1.0, 1.0, 0.5),
                false,
            ));
        }
        // Non-vacuous precondition: the narrowest throat `p(0.8452, 0.0)` (`0.840 m` clear width)
        // is strictly clear of both solids (`r = 0.38`) yet strictly inside BOTH `+0.08 m` soft
        // halos (`0.04 m/side < 0.08 m`).
        let throat = p(0.8452, 0.0);
        for fp in &v_fps {
            assert!(
                fp.push_out_xz(throat, 0.38).is_none(),
                "precondition: V-funnel throat must be clear for r=0.38"
            );
            assert!(
                fp.push_out_xz(throat, 0.38 + 0.08).is_some(),
                "precondition: V-funnel throat must overlap +0.08 m soft halo on both sides"
            );
        }
        let e = sim.world.spawn();
        let start = p(-4.0, 0.0);
        sim.world.insert(e, Transform::from_translation(start));
        sim.world
            .insert(e, NavAgent::new(0.38, 4.0).with_target(p(6.0, 0.0)));
        let mut prev = start;
        let mut dir = Vec3::ZERO;
        let mut reversals = 0u32;
        for _ in 0..300 {
            sim.step().unwrap();
            assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
            let q = sim.world.column::<Transform>().get(e).unwrap().translation;
            let v = (q - prev).normalize_or_zero();
            if v != Vec3::ZERO {
                reversals += u32::from(dir.dot(v) < -0.8);
                dir = v;
            }
            prev = q;
        }
        assert_eq!(reversals, 0, "passable V-funnel must have zero reversals");
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived,
            "passable 0.84 m V-funnel must let the agent pass through and arrive"
        );
    }

    // 9. Step 6 peer-separation against the `#356` pinch:
    //    (a) Two agents pushing into the pinch stay obstacle-free and settle without sustained
    //        reversals for BOTH `front` and `rear`;
    //    (b) An agent actively departing (`-X`) from the cusp while an overlapping rear peer pushes
    //        it `+X` into the cusp must NOT have its valid `-X` velocity wiped to zero.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Default::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let obs_fps: Vec<_> = [(-1.30_f32, 0.92_f32), (1.70, 1.38)]
            .into_iter()
            .map(|(z, r)| {
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(p(0.0, z)));
                let mut o = NavObstacle::cylinder(r, 1.0);
                o.blocks_path = false;
                sim.world.insert(e, o);
                ObstacleFootprint::from_pose(
                    p(0.0, z),
                    Quat::IDENTITY,
                    ObstacleShape::Cylinder,
                    Vec3::new(r, 1.0, r),
                    false,
                )
            })
            .collect();
        let front = sim.world.spawn();
        sim.world
            .insert(front, Transform::from_translation(p(-0.50, -0.04)));
        sim.world
            .insert(front, NavAgent::new(0.38, 5.35).with_target(p(15.0, -1.8)));
        let rear = sim.world.spawn();
        sim.world
            .insert(rear, Transform::from_translation(p(-1.20, -0.04)));
        sim.world
            .insert(rear, NavAgent::new(0.38, 5.35).with_target(p(15.0, -1.8)));
        let mut prev_f = p(-0.50, -0.04);
        let mut prev_r = p(-1.20, -0.04);
        let mut dir_f = Vec3::ZERO;
        let mut dir_r = Vec3::ZERO;
        let mut rev_f = 0u32;
        let mut rev_r = 0u32;
        let mut max_late_peer_overlap = 0.0_f32;
        for i in 0..900 {
            sim.step().unwrap();
            let qf = sim
                .world
                .column::<Transform>()
                .get(front)
                .unwrap()
                .translation;
            let qr = sim
                .world
                .column::<Transform>()
                .get(rear)
                .unwrap()
                .translation;
            for fp in &obs_fps {
                assert!(
                    fp.push_out_xz(qf, 0.38).is_none(),
                    "front agent overlapped obstacle at tick {i}: {qf:?}"
                );
                assert!(
                    fp.push_out_xz(qr, 0.38).is_none(),
                    "rear agent overlapped obstacle at tick {i}: {qr:?}"
                );
            }
            if i >= 420 {
                let peer_ov = scrim_math::dmath::max(0.76_f32 - qf.distance(qr), 0.0);
                if peer_ov > max_late_peer_overlap {
                    max_late_peer_overlap = peer_ov;
                }
                let vf = (qf - prev_f).normalize_or_zero();
                if vf != Vec3::ZERO {
                    rev_f += u32::from(dir_f.dot(vf) < -0.8);
                    dir_f = vf;
                }
                let vr = (qr - prev_r).normalize_or_zero();
                if vr != Vec3::ZERO {
                    rev_r += u32::from(dir_r.dot(vr) < -0.8);
                    dir_r = vr;
                }
            }
            prev_f = qf;
            prev_r = qr;
        }
        assert!(
            rev_f <= 2 && rev_r <= 2,
            "two-agent pinch bump must not sustain reversals (rev_f={rev_f}, rev_r={rev_r})"
        );
        assert!(
            max_late_peer_overlap < 0.05,
            "settled two-agent pinch must keep bounded peer overlap (ov={max_late_peer_overlap})"
        );

        // (b) Departing agent (`-X`) pushed `+X` into the cusp by an overlapping rear peer must
        //     keep its valid `-X` velocity instead of having Step 6 zero it.
        let mut app_dep = App::new();
        app_dep.tick_hz = 30;
        app_dep.plugin(&scrim_nav::PLUGIN);
        let mut sim_dep = app_dep.build(&Default::default()).unwrap();
        sim_dep.world.opaque_mut::<NavMesh>().replace(make_arena());
        for (z, r) in [(-1.30_f32, 0.92_f32), (1.70, 1.38)] {
            let e = sim_dep.world.spawn();
            sim_dep
                .world
                .insert(e, Transform::from_translation(p(0.0, z)));
            let mut o = NavObstacle::cylinder(r, 1.0);
            o.blocks_path = false;
            sim_dep.world.insert(e, o);
        }
        let dep_front = sim_dep.world.spawn();
        sim_dep
            .world
            .insert(dep_front, Transform::from_translation(p(-0.305, -0.035)));
        let mut ag_f = NavAgent::new(0.38, 5.0).with_target(p(-5.0, -0.035));
        ag_f.velocity = Vec3::new(-3.0, 0.0, 0.0);
        ag_f.avoidance_weight = 0.0; // keep Step 6 peer-push overlap active on tick 1
        sim_dep.world.insert(dep_front, ag_f);
        let dep_rear = sim_dep.world.spawn();
        sim_dep
            .world
            .insert(dep_rear, Transform::from_translation(p(-0.90, -0.035)));
        let mut ag_r = NavAgent::new(0.38, 5.0).with_target(p(-0.90, -0.035));
        ag_r.avoidance_weight = 0.0;
        sim_dep.world.insert(dep_rear, ag_r);
        sim_dep.step().unwrap();
        let vf_after = sim_dep
            .world
            .column::<NavAgent>()
            .get(dep_front)
            .unwrap()
            .velocity;
        assert!(
            vf_after.x < -1.0,
            "Step 6 peer push into cusp must NOT wipe departing agent's -X velocity: {vf_after:?}"
        );
    }
}

#[test]
fn issue_358_per_agent_obstacle_filter_and_snapshot_parity() {
    let p = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let make_arena = || {
        NavMesh::from_polys(
            vec![p(-8.0, -8.0), p(-8.0, 8.0), p(8.0, 8.0), p(8.0, -8.0)],
            &[PolyInput::new(vec![0, 1, 2, 3]).with_area(3, 1.0)],
        )
        .unwrap()
    };

    // 1. Exact Issue #358 two-lane reproduction + lane swap + bit-exact trajectory parity:
    //    Both agents share the same area-3 polygon via distinct walkable masks (1 and 2) while
    //    `NavAgent::obstacle_layer` / `NavObstacle::agent_mask` selectively filters the barrier.
    type LaneTrack = Vec<(Vec3, Vec3)>;
    let run_two_lanes = |enabled: bool,
                         obs_layer: u32,
                         obs_mask: u32,
                         a1_lm: (u32, u32),
                         a2_lm: (u32, u32)|
     -> (LaneTrack, LaneTrack, f32) {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());

        let gate = sim.world.spawn();
        sim.world.insert(gate, Transform::default());
        let mut barrier =
            NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(obs_layer, obs_mask);
        barrier.blocks_path = false;
        barrier.enabled = enabled;
        sim.world.insert(gate, barrier);

        let e1 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(p(-4.0, -2.0)));
        sim.world.insert(
            e1,
            NavAgent::new(0.34, 2.0)
                .with_mask(1)
                .with_obstacle_layer_mask(a1_lm.0, a1_lm.1)
                .with_target(p(4.0, -2.0)),
        );
        let e2 = sim.world.spawn();
        sim.world
            .insert(e2, Transform::from_translation(p(-4.0, 2.0)));
        sim.world.insert(
            e2,
            NavAgent::new(0.34, 2.0)
                .with_mask(2)
                .with_obstacle_layer_mask(a2_lm.0, a2_lm.1)
                .with_target(p(4.0, 2.0)),
        );

        let mut t1 = Vec::with_capacity(90);
        let mut t2 = Vec::with_capacity(90);
        for _ in 0..90 {
            sim.step().unwrap();
            let q1 = sim.world.column::<Transform>().get(e1).unwrap().translation;
            let v1 = sim.world.column::<NavAgent>().get(e1).unwrap().velocity;
            let q2 = sim.world.column::<Transform>().get(e2).unwrap().translation;
            let v2 = sim.world.column::<NavAgent>().get(e2).unwrap().velocity;
            t1.push((q1, v1));
            t2.push((q2, v2));
        }
        let no_overlap =
            run_assertion(&app, "nav::no_overlap", &sim, json!({ "max": 0.0 })).unwrap();
        assert_eq!(
            no_overlap["pass"],
            json!(true),
            "nav::no_overlap must pass for enabled={enabled} obs=({obs_layer:#x},{obs_mask:#x}): {no_overlap}"
        );
        let peak = sim.world.resource::<NavTelemetry>().peak_agent_overlap;
        (t1, t2, peak)
    };

    let (off_1, off_2, peak_off) = run_two_lanes(false, 1, u32::MAX, (1, u32::MAX), (2, u32::MAX));
    let (on_1, on_2, peak_on) = run_two_lanes(true, 1, u32::MAX, (1, u32::MAX), (2, u32::MAX));
    assert_eq!(peak_off, 0.0);
    assert_eq!(peak_on, 0.0);
    assert!(
        (off_1[89].0.x - 1.95).abs() < 0.05 && (off_2[89].0.x - 1.95).abs() < 0.05,
        "disabled baseline expected near x=1.950: l1={:?} l2={:?}",
        off_1[89].0,
        off_2[89].0
    );
    assert!(
        (on_1[89].0.x - (-0.62)).abs() < 0.05 && (on_2[89].0.x - (-0.62)).abs() < 0.05,
        "enabled baseline expected near x=-0.620: l1={:?} l2={:?}",
        on_1[89].0,
        on_2[89].0
    );

    // Enable gate for lane 1 only (`agent_mask = 1`): lane 1 == enabled, lane 2 == disabled bit-for-bit.
    let (f1_l1, f1_l2, peak_f1) = run_two_lanes(true, 1, 1, (1, u32::MAX), (2, u32::MAX));
    assert_eq!(peak_f1, 0.0);
    assert_eq!(
        f1_l1, on_1,
        "lane 1 must match enabled baseline bit-for-bit"
    );
    assert_eq!(
        f1_l2, off_2,
        "lane 2 (excluded) must match disabled baseline bit-for-bit"
    );

    // Swap selection (`agent_mask = 2`): lane 2 == enabled, lane 1 == disabled bit-for-bit.
    let (f2_l1, f2_l2, peak_f2) = run_two_lanes(true, 1, 2, (1, u32::MAX), (2, u32::MAX));
    assert_eq!(peak_f2, 0.0);
    assert_eq!(
        f2_l1, off_1,
        "lane 1 (excluded after swap) must match disabled baseline bit-for-bit"
    );
    assert_eq!(
        f2_l2, on_2,
        "lane 2 (affected after swap) must match enabled baseline bit-for-bit"
    );

    // Dual-direction filtering via obstacle layer (`agent_layer = 4`) + `NavAgent::obstacle_mask`:
    // contact actor sets `obstacle_mask = !4` to ignore reserved-space layer 4 while still avoiding
    // default layer-1 obstacles.
    let (dl_l1, dl_l2, peak_dl) = run_two_lanes(true, 4, u32::MAX, (1, u32::MAX), (1, !4));
    assert_eq!(peak_dl, 0.0);
    assert_eq!(dl_l1, on_1);
    assert_eq!(dl_l2, off_2);

    // Verify contact actor (`obstacle_mask = !4`) STILL avoids a default layer-1 obstacle on its lane.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let g4 = sim.world.spawn();
        sim.world.insert(g4, Transform::default());
        let mut b4 = NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(4, u32::MAX);
        b4.blocks_path = false;
        sim.world.insert(g4, b4);
        let g1 = sim.world.spawn();
        sim.world
            .insert(g1, Transform::from_translation(p(2.0, 2.15)));
        let mut b1 = NavObstacle::cylinder(0.5, 1.0); // default (1, u32::MAX)
        b1.blocks_path = false;
        sim.world.insert(g1, b1);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-4.0, 2.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 2.0)
                .with_obstacle_layer_mask(1, !4)
                .with_target(p(5.0, 2.0)),
        );
        let b1_fp = ObstacleFootprint::from_pose(
            p(2.0, 2.15),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(0.5, 1.0, 0.5),
            false,
        );
        let mut passed_g4_interior = false;
        for _ in 0..180 {
            sim.step().unwrap();
            let q = sim.world.column::<Transform>().get(e).unwrap().translation;
            if q.x.abs() < 0.2 {
                passed_g4_interior = true;
            }
            assert!(
                b1_fp.push_out_xz(q, 0.34).is_none(),
                "contact actor with obstacle_mask=!4 must still avoid layer-1 obstacle: q={q:?}"
            );
            assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
        }
        assert!(passed_g4_interior);
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived
        );
    }

    // 2. Mid-run `Sim::snapshot()` / `Sim::restore()` while excluded agent is ALREADY INSIDE the
    //    obstacle footprint (`|x| < 0.15`): zero overlap, bit-identical continuation after restore.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let gate = sim.world.spawn();
        sim.world.insert(gate, Transform::default());
        let mut barrier = NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(1, 1);
        barrier.blocks_path = false;
        sim.world.insert(gate, barrier);
        let barrier_fp = ObstacleFootprint::from_pose(
            Vec3::ZERO,
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.25, 1.0, 4.0),
            false,
        );

        let e1 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(p(-4.0, -2.0)));
        sim.world.insert(
            e1,
            NavAgent::new(0.34, 2.0)
                .with_mask(1)
                .with_obstacle_layer_mask(1, u32::MAX)
                .with_target(p(4.0, -2.0)),
        );
        let e2 = sim.world.spawn();
        sim.world
            .insert(e2, Transform::from_translation(p(-4.0, 2.0)));
        sim.world.insert(
            e2,
            NavAgent::new(0.34, 2.0)
                .with_mask(2)
                .with_obstacle_layer_mask(2, u32::MAX)
                .with_target(p(4.0, 2.0)),
        );

        let mut snap = None;
        let mut snap_tick = 0usize;
        for step_idx in 0..90 {
            sim.step().unwrap();
            assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
            let q2 = sim.world.column::<Transform>().get(e2).unwrap().translation;
            if snap.is_none() && q2.x.abs() < 0.10 && barrier_fp.push_out_xz(q2, 0.34).is_some() {
                let check_mid =
                    run_assertion(&app, "nav::no_overlap", &sim, json!({ "max": 0.0 })).unwrap();
                assert_eq!(check_mid["pass"], json!(true));
                snap = Some(sim.snapshot());
                snap_tick = step_idx + 1;
            }
        }
        let snap = snap.expect("excluded lane-2 agent must enter barrier footprint mid-run");
        let cont_hash = sim.state_hash().unwrap();
        let cont_q1 = sim.world.column::<Transform>().get(e1).unwrap().translation;
        let cont_q2 = sim.world.column::<Transform>().get(e2).unwrap().translation;
        let cont_a1 = sim.world.column::<NavAgent>().get(e1).unwrap().clone();
        let cont_a2 = sim.world.column::<NavAgent>().get(e2).unwrap().clone();

        sim.restore(&snap).unwrap();
        // Verify restored obstacle/agent filters are preserved while excluded agent sits inside footprint.
        assert_eq!(
            sim.world
                .column::<NavObstacle>()
                .get(gate)
                .unwrap()
                .agent_mask,
            1
        );
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(e2)
                .unwrap()
                .obstacle_layer,
            2
        );
        let q2_restored = sim.world.column::<Transform>().get(e2).unwrap().translation;
        assert!(barrier_fp.push_out_xz(q2_restored, 0.34).is_some());
        sim.steps((90 - snap_tick) as u64).unwrap();
        assert_eq!(sim.state_hash().unwrap(), cont_hash);
        assert_eq!(
            sim.world.column::<Transform>().get(e1).unwrap().translation,
            cont_q1
        );
        assert_eq!(
            sim.world.column::<Transform>().get(e2).unwrap().translation,
            cont_q2
        );
        assert_eq!(sim.world.column::<NavAgent>().get(e1).unwrap(), &cont_a1);
        assert_eq!(sim.world.column::<NavAgent>().get(e2).unwrap(), &cont_a2);
        let check_after =
            run_assertion(&app, "nav::no_overlap", &sim, json!({ "max": 0.0 })).unwrap();
        assert_eq!(check_after["pass"], json!(true));
    }

    // 3. `blocks_path = true` A* filtering, `NavUnreachableTrace::obstacle_entity` index remapping,
    //    automatic priority replanning on runtime filter mutation, and `blocks_path = false`
    //    occluded-rim unlock.
    {
        use scrim_nav::{UnreachableReason, attach_nav_unreachable_trace, nav_unreachable_trace};
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        assert!(attach_nav_unreachable_trace(&mut sim).is_none());

        // Spawn `obs_0` (excluded for layer 2), `obs_local` (matching `blocks_path = false` for
        // layer 2), and `obs_1` (`blocks_path = true` for layer 2, covering `(4.0, 2.0)`).
        // For layer 2, `PathQuery::obstacles` contains `[obs_local, obs_1]`, placing `obs_1` at
        // filtered index `1` while skipping excluded `obs_0` — and `obstacle_entity` must remap to `obs_1`.
        let obs_0 = sim.world.spawn();
        sim.world
            .insert(obs_0, Transform::from_translation(p(4.0, 2.0)));
        sim.world.insert(
            obs_0,
            NavObstacle::cylinder(1.0, 1.0).with_agent_layer_mask(1, 1),
        );
        let obs_local = sim.world.spawn();
        sim.world
            .insert(obs_local, Transform::from_translation(p(-6.0, 6.0)));
        let mut o_loc = NavObstacle::cylinder(0.4, 1.0).with_agent_layer_mask(1, 2);
        o_loc.blocks_path = false;
        sim.world.insert(obs_local, o_loc);
        let obs_1 = sim.world.spawn();
        sim.world
            .insert(obs_1, Transform::from_translation(p(4.0, 2.0)));
        sim.world.insert(
            obs_1,
            NavObstacle::cylinder(1.0, 1.0).with_agent_layer_mask(1, 2),
        );

        // Agent A (layer 1) walks straight through `obs_lane1_ignored` (`agent_mask = 2`).
        let obs_lane1_ignored = sim.world.spawn();
        sim.world
            .insert(obs_lane1_ignored, Transform::from_translation(p(0.0, -2.0)));
        sim.world.insert(
            obs_lane1_ignored,
            NavObstacle::cuboid(0.5, 1.0, 1.5).with_agent_layer_mask(1, 2),
        );

        let a_pass = sim.world.spawn();
        sim.world
            .insert(a_pass, Transform::from_translation(p(-3.0, -2.0)));
        let mut ag_p = NavAgent::new(0.35, 3.0)
            .with_obstacle_layer_mask(1, u32::MAX)
            .with_target(p(3.0, -2.0));
        ag_p.repath_interval = 0.0;
        sim.world.insert(a_pass, ag_p);

        let a_unreach = sim.world.spawn();
        sim.world
            .insert(a_unreach, Transform::from_translation(p(-3.0, 2.0)));
        let mut ag_u = NavAgent::new(0.35, 3.0)
            .with_obstacle_layer_mask(2, u32::MAX)
            .with_target(p(4.0, 2.0));
        ag_u.repath_interval = 0.0; // disable periodic replan so ONLY filter-change hash can wake it
        sim.world.insert(a_unreach, ag_u);

        // Unaffected bystander (layer 4, `repath_interval = 0.0`): must NEVER replan when
        // non-matching `obs_1` toggles filter bits `2 -> 1` or when excluded `obs_0` moves.
        let a_bystander = sim.world.spawn();
        sim.world
            .insert(a_bystander, Transform::from_translation(p(-6.0, -5.0)));
        let mut ag_b = NavAgent::new(0.35, 1.0)
            .with_obstacle_layer_mask(4, u32::MAX)
            .with_target(p(6.0, -5.0));
        ag_b.repath_interval = 0.0;
        sim.world.insert(a_bystander, ag_b);

        sim.step().unwrap();
        let paths_after_init = sim.world.resource::<NavTelemetry>().paths_computed;
        assert_eq!(paths_after_init, 3);
        let bystander_hash_0 = sim
            .world
            .column::<NavAgent>()
            .get(a_bystander)
            .unwrap()
            .cached_obstacle_hash;
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(a_unreach)
                .unwrap()
                .status,
            NavAgentStatus::Unreachable
        );
        let trace = nav_unreachable_trace(&sim).unwrap();
        assert_eq!(trace.samples().len(), 1);
        let sample = trace.samples().front().unwrap();
        assert_eq!(sample.agent, a_unreach);
        assert!(
            matches!(
                sample.reason,
                UnreachableReason::GoalObstructed {
                    obstacle_index: 1,
                    ..
                }
            ),
            "filtered PathQuery::obstacles places obs_local at 0 and obs_1 at 1: {:?}",
            sample.reason
        );
        assert_eq!(
            sample.obstacle_entity,
            Some(obs_1),
            "obstacle_entity must remap filtered index 1 to obs_1 (past excluded obs_0 and local obs_local)"
        );
        drop(trace);

        // Move excluded `obs_0` (affects layer 1 only): only `a_pass` replans (`+1`); neither
        // `a_bystander` (layer 4) nor `a_unreach` (layer 2) replans.
        sim.world
            .column_mut::<Transform>()
            .get_mut(obs_0)
            .unwrap()
            .translation = p(4.25, 2.0);
        sim.step().unwrap();
        assert_eq!(
            sim.world.resource::<NavTelemetry>().paths_computed,
            paths_after_init + 1,
            "moving layer-1 obstacle must only replan matching layer-1 agent, never layer-2/layer-4 bystanders"
        );
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(a_bystander)
                .unwrap()
                .cached_obstacle_hash,
            bystander_hash_0
        );

        // Mutate `obs_1.agent_mask = 1` (now ignores `a_unreach` and starts affecting `a_pass`):
        // `a_unreach` and `a_pass` replan (`+2`), while `a_bystander` (layer 4) stays untouched.
        sim.world
            .column_mut::<NavObstacle>()
            .get_mut(obs_1)
            .unwrap()
            .agent_mask = 1;
        sim.step().unwrap();
        assert_eq!(
            sim.world.resource::<NavTelemetry>().paths_computed,
            paths_after_init + 3,
            "toggling obs_1 agent_mask 2->1 must only replan affected layer-1 and layer-2 agents, not layer-4 bystander"
        );
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(a_bystander)
                .unwrap()
                .cached_obstacle_hash,
            bystander_hash_0
        );
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(a_unreach)
                .unwrap()
                .status,
            NavAgentStatus::Moving,
            "mutating obstacle filter so it no longer blocks agent must immediately trigger replan"
        );
        sim.steps(120).unwrap();
        assert_eq!(
            sim.world.column::<NavAgent>().get(a_pass).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert_eq!(
            sim.world
                .column::<NavAgent>()
                .get(a_unreach)
                .unwrap()
                .status,
            NavAgentStatus::Arrived
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
    }

    // 4. `blocks_path = false` occluded-rim unlock when obstacle filter stops matching the agent.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let cover = sim.world.spawn();
        sim.world
            .insert(cover, Transform::from_translation(p(2.0, 0.0)));
        let mut o = NavObstacle::cylinder(0.8, 1.0).with_agent_layer_mask(1, 1);
        o.blocks_path = false;
        sim.world.insert(cover, o);
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(0.0, 0.0)));
        let mut ag = NavAgent::new(0.35, 3.0)
            .with_obstacle_layer_mask(1, u32::MAX)
            .with_target(p(2.0, 0.0));
        ag.repath_interval = 0.0;
        sim.world.insert(e, ag);
        sim.steps(60).unwrap();
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Blocked
        );
        sim.world
            .column_mut::<NavObstacle>()
            .get_mut(cover)
            .unwrap()
            .agent_mask = 2;
        sim.steps(60).unwrap();
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Arrived
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
    }

    // 5. Walkable polygon `NavAgent::mask` stays strictly independent of obstacle layer/mask:
    //    agent with `mask = 1` and `obstacle_layer = 2` walks straight through an `agent_mask = 1`
    //    obstacle on the `area = 1` polygon yet stops `Blocked` at the `x = 0` seam and never enters
    //    the `area = 2` polygon.
    {
        let two_area = NavMesh::from_polys(
            vec![
                p(-4.0, -2.0),
                p(-4.0, 2.0),
                p(0.0, 2.0),
                p(0.0, -2.0),
                p(4.0, 2.0),
                p(4.0, -2.0),
            ],
            &[
                PolyInput::new(vec![0, 1, 2, 3]).with_area(1, 1.0),
                PolyInput::new(vec![3, 2, 4, 5]).with_area(2, 1.0),
            ],
        )
        .unwrap();
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(two_area);
        let ign = sim.world.spawn();
        sim.world
            .insert(ign, Transform::from_translation(p(-1.0, 0.0)));
        sim.world.insert(
            ign,
            NavObstacle::cuboid(0.25, 1.0, 1.8).with_agent_layer_mask(1, 1),
        );
        let e = sim.world.spawn();
        sim.world
            .insert(e, Transform::from_translation(p(-2.5, 0.0)));
        sim.world.insert(
            e,
            NavAgent::new(0.34, 2.0)
                .with_mask(1)
                .with_obstacle_layer_mask(2, u32::MAX)
                .with_target(p(2.0, 0.0)),
        );
        sim.steps(60).unwrap();
        let q = sim.world.column::<Transform>().get(e).unwrap().translation;
        assert!(
            q.x > -0.5 && q.x <= 1e-4,
            "agent must pass excluded obstacle at x=-1 yet stop at area=1/area=2 boundary x=0: q={q:?}"
        );
        assert_eq!(
            sim.world.column::<NavAgent>().get(e).unwrap().status,
            NavAgentStatus::Blocked,
            "walkable polygon area mask must remain independent of obstacle_layer/obstacle_mask"
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
    }

    // 6. Non-vacuous indexed broadphase (`>= 66` sparse obstacles + `4` agents with `r <= 2.0`)
    //    end-to-end parity: excluded agents pass through matching barrier cleanly with zero overlap.
    {
        let big_arena = NavMesh::from_polys(
            vec![
                p(-10.0, -10.0),
                p(-10.0, 160.0),
                p(160.0, 160.0),
                p(160.0, -10.0),
            ],
            &[PolyInput::new(vec![0, 1, 2, 3]).with_area(3, 1.0)],
        )
        .unwrap();
        let run_indexed = |enabled: bool, barrier_mask: u32| -> Vec<Vec3> {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Config::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(big_arena.clone());
            // 64 distant sparse cylinders (activates indexed SuffixSweep broadphase with 4 agents).
            for k in 0..64 {
                let oe = sim.world.spawn();
                sim.world.insert(
                    oe,
                    Transform::from_translation(p(
                        24.0 + ((k % 16) as f32) * 8.0,
                        40.0 + ((k / 16) as f32) * 24.0,
                    )),
                );
                let mut o = NavObstacle::cylinder(0.4, 1.0);
                o.blocks_path = false;
                sim.world.insert(oe, o);
            }
            // Two lane barriers at `x = 0`, `z = -2` and `z = +2`.
            for bz in [-2.0_f32, 2.0_f32] {
                let be = sim.world.spawn();
                sim.world
                    .insert(be, Transform::from_translation(p(0.0, bz)));
                let mut o = NavObstacle::cylinder(0.6, 1.0).with_agent_layer_mask(1, barrier_mask);
                o.blocks_path = false;
                o.enabled = enabled;
                sim.world.insert(be, o);
            }
            let mut ents = Vec::new();
            for &(z, layer) in &[(-2.0_f32, 1u32), (2.0, 2u32), (6.0, 1u32), (10.0, 2u32)] {
                let e = sim.world.spawn();
                sim.world.insert(e, Transform::from_translation(p(-3.0, z)));
                sim.world.insert(
                    e,
                    NavAgent::new(0.34, 2.0)
                        .with_obstacle_layer_mask(layer, u32::MAX)
                        .with_target(p(3.0, z)),
                );
                ents.push(e);
            }
            sim.steps(60).unwrap();
            assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
            let no_ov =
                run_assertion(&app, "nav::no_overlap", &sim, json!({ "max": 0.0 })).unwrap();
            assert_eq!(no_ov["pass"], json!(true));
            ents.into_iter()
                .map(|e| sim.world.column::<Transform>().get(e).unwrap().translation)
                .collect()
        };
        let off_pos = run_indexed(false, u32::MAX);
        let on_pos = run_indexed(true, u32::MAX);
        let flt_pos = run_indexed(true, 1);
        // Agent 1 (`z = 2.0`, layer 2) ignores the barrier at `(0, 2)` and matches disabled bit-for-bit.
        assert_eq!(flt_pos[1], off_pos[1]);
        // Agent 0 (`z = -2.0`, layer 1) IS affected by the barrier at `(0, -2)` and matches enabled bit-for-bit.
        assert_ne!(flt_pos[0], off_pos[0]);
        assert_eq!(flt_pos[0], on_pos[0]);
    }

    // 7. Stationary-peer barrier bypass (`Step 4`) respects per-agent obstacle filtering:
    //    an obstacle blocking the `+right` bypass lane deflects/halted a matching agent onto `-right`,
    //    while an excluded agent still takes the unobstructed `+right` lane.
    {
        let run_bypass = |agent_layer: u32| -> f32 {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Config::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            // Stationary 2-peer barrier blocking `x = 0, z in [-0.45, +0.45]`.
            for bz in [-0.35_f32, 0.35_f32] {
                let pe = sim.world.spawn();
                sim.world
                    .insert(pe, Transform::from_translation(p(0.0, bz)));
                sim.world.insert(pe, NavAgent::new(0.35, 0.0));
            }
            // Obstacle blocking the `+right` (`+Z`) bypass lane (`z = 1.4`), affecting layer 1 only.
            let oe = sim.world.spawn();
            sim.world
                .insert(oe, Transform::from_translation(p(0.0, 1.4)));
            let mut obs = NavObstacle::cuboid(0.8, 1.0, 0.8).with_agent_layer_mask(1, 1);
            obs.blocks_path = false;
            sim.world.insert(oe, obs);

            let walker = sim.world.spawn();
            sim.world
                .insert(walker, Transform::from_translation(p(-2.0, 0.0)));
            sim.world.insert(
                walker,
                NavAgent::new(0.35, 2.5)
                    .with_obstacle_layer_mask(agent_layer, u32::MAX)
                    .with_target(p(3.0, 0.0)),
            );
            let mut peak_z = 0.0_f32;
            let mut min_z = 0.0_f32;
            for _ in 0..90 {
                sim.step().unwrap();
                let q = sim
                    .world
                    .column::<Transform>()
                    .get(walker)
                    .unwrap()
                    .translation;
                peak_z = scrim_math::dmath::max(peak_z, q.z);
                min_z = scrim_math::dmath::min(min_z, q.z);
            }
            assert_eq!(
                sim.world.column::<NavAgent>().get(walker).unwrap().status,
                NavAgentStatus::Arrived
            );
            if peak_z.abs() >= min_z.abs() {
                peak_z
            } else {
                min_z
            }
        };
        let z_matching = run_bypass(1);
        let z_excluded = run_bypass(2);
        assert!(
            z_matching < -0.5,
            "matching agent must bypass via -Z when +Z lane has matching obstacle: {z_matching}"
        );
        assert!(
            z_excluded > 0.5,
            "excluded agent must bypass via canonical +Z (+right) lane ignoring layer-1 obstacle: {z_excluded}"
        );
    }

    // 8. Live filter mutation on a `blocks_path = false` obstacle takes effect immediately on the
    //    next tick without triggering a redundant A* replan (`paths_computed` stays unchanged) while
    //    keeping `active_obstacles == 1`.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let gate = sim.world.spawn();
        sim.world.insert(gate, Transform::default());
        let mut barrier = NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(1, 0);
        barrier.blocks_path = false;
        sim.world.insert(gate, barrier);
        let e1 = sim.world.spawn();
        sim.world
            .insert(e1, Transform::from_translation(p(-4.0, -2.0)));
        let mut a1 = NavAgent::new(0.34, 2.0)
            .with_obstacle_layer_mask(1 << 5, u32::MAX)
            .with_target(p(4.0, -2.0));
        a1.repath_interval = 0.0;
        sim.world.insert(e1, a1);
        let e2 = sim.world.spawn();
        sim.world
            .insert(e2, Transform::from_translation(p(-4.0, 2.0)));
        let mut a2 = NavAgent::new(0.34, 2.0)
            .with_obstacle_layer_mask(1 << 6, u32::MAX)
            .with_target(p(4.0, 2.0));
        a2.repath_interval = 0.0;
        sim.world.insert(e2, a2);

        sim.steps(61).unwrap();
        assert!(
            sim.world
                .column::<Transform>()
                .get(e1)
                .unwrap()
                .translation
                .x
                .abs()
                < 0.05
        );
        assert!(
            sim.world
                .column::<Transform>()
                .get(e2)
                .unwrap()
                .translation
                .x
                .abs()
                < 0.05
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().active_obstacles, 1);
        assert_eq!(sim.world.resource::<NavTelemetry>().paths_computed, 2);

        // Include only `e1` (`agent_mask = 1 << 5`): immediate push-out for `e1`, none for `e2`, no replan.
        sim.world
            .column_mut::<NavObstacle>()
            .get_mut(gate)
            .unwrap()
            .agent_mask = 1 << 5;
        sim.step().unwrap();
        assert!(
            sim.world
                .column::<Transform>()
                .get(e1)
                .unwrap()
                .translation
                .x
                .abs()
                >= 0.59
        );
        assert!(
            sim.world
                .column::<Transform>()
                .get(e2)
                .unwrap()
                .translation
                .x
                .abs()
                < 0.15
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().paths_computed, 2);

        // Include everyone (`u32::MAX`): `e2` is pushed out on the next tick, still without replanning.
        sim.world
            .column_mut::<NavObstacle>()
            .get_mut(gate)
            .unwrap()
            .agent_mask = u32::MAX;
        sim.step().unwrap();
        assert!(
            sim.world
                .column::<Transform>()
                .get(e2)
                .unwrap()
                .translation
                .x
                .abs()
                >= 0.59
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().paths_computed, 2);
    }

    // 9. Step 6 post-peer-separation second obstacle push-out pass respects per-agent filtering:
    //    overlapping peers seated inside an excluded obstacle still separate cleanly from each other
    //    without being pushed out of the excluded obstacle (`max_agent_overlap == 0.0`).
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        let post = sim.world.spawn();
        sim.world.insert(post, Transform::default());
        let mut obs = NavObstacle::cylinder(1.0, 1.0).with_agent_layer_mask(1, 0);
        obs.blocks_path = false;
        sim.world.insert(post, obs);
        let p0 = sim.world.spawn();
        sim.world
            .insert(p0, Transform::from_translation(p(-0.1, 0.0)));
        sim.world.insert(p0, NavAgent::new(0.25, 1.0));
        let p1 = sim.world.spawn();
        sim.world
            .insert(p1, Transform::from_translation(p(0.1, 0.0)));
        sim.world.insert(
            p1,
            NavAgent::new(0.25, 1.0).with_obstacle_layer_mask(1 << 31, u32::MAX),
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world.column::<Transform>().get(p0).unwrap().translation,
            p(-0.25, 0.0)
        );
        assert_eq!(
            sim.world.column::<Transform>().get(p1).unwrap().translation,
            p(0.25, 0.0)
        );
        assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
    }

    // 10. Caller-owned transforms (`integrate_transforms = false`) steer and measure overlap only
    //     against matching obstacles without moving `Transform`.
    {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&scrim_nav::PLUGIN);
        let mut sim = app.build(&Config::default()).unwrap();
        sim.world.opaque_mut::<NavMesh>().replace(make_arena());
        sim.world.resource_mut::<NavConfig>().integrate_transforms = false;
        let gate = sim.world.spawn();
        sim.world.insert(gate, Transform::default());
        let mut obs = NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(1, 0);
        obs.blocks_path = false;
        sim.world.insert(gate, obs);
        let at = p(-0.1, 2.0);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::from_translation(at));
        sim.world
            .insert(e, NavAgent::new(0.34, 2.0).with_target(p(4.0, 2.0)));
        sim.step().unwrap();
        let excluded_vel = sim.world.column::<NavAgent>().get(e).unwrap().velocity;
        assert!(excluded_vel.x > 0.0);
        assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
        assert_eq!(
            sim.world.column::<Transform>().get(e).unwrap().translation,
            at
        );

        sim.world
            .column_mut::<NavObstacle>()
            .get_mut(gate)
            .unwrap()
            .agent_mask = u32::MAX;
        sim.step().unwrap();
        assert_eq!(
            sim.world.column::<Transform>().get(e).unwrap().translation,
            at
        );
        assert!(sim.world.resource::<NavTelemetry>().max_agent_overlap > 0.48);
        assert!(sim.world.column::<NavAgent>().get(e).unwrap().velocity.x < excluded_vel.x);
    }

    // 11. Fast swept crossing (#364) and local two-cylinder pinch (#356) both respect per-agent
    //     obstacle filtering bit-identically to disabled/enabled controls.
    {
        // 11a. Swept crossing (`speed = 60 m/s` at 30 Hz = 2 m/tick across barrier at x = 0).
        for snap in [true, false] {
            let run_fast = |enabled: bool, obs_mask: u32| -> [(Vec3, Vec3); 2] {
                let mut app = App::new();
                app.tick_hz = 30;
                app.plugin(&scrim_nav::PLUGIN);
                let mut sim = app.build(&Config::default()).unwrap();
                sim.world.opaque_mut::<NavMesh>().replace(make_arena());
                sim.world.resource_mut::<NavConfig>().snap_to_surface = snap;
                let gate = sim.world.spawn();
                sim.world.insert(gate, Transform::default());
                let mut barrier =
                    NavObstacle::cuboid(0.25, 1.0, 4.0).with_agent_layer_mask(1, obs_mask);
                barrier.blocks_path = false;
                barrier.enabled = enabled;
                sim.world.insert(gate, barrier);
                let ents = [(-2.0_f32, 1u32), (2.0, 2u32)].map(|(z, layer)| {
                    let e = sim.world.spawn();
                    sim.world.insert(e, Transform::from_translation(p(-1.0, z)));
                    let mut ag = NavAgent::new(0.34, 60.0)
                        .with_obstacle_layer_mask(layer, u32::MAX)
                        .with_target(p(4.0, z));
                    ag.velocity = p(60.0, 0.0);
                    sim.world.insert(e, ag);
                    e
                });
                sim.step().unwrap();
                assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
                ents.map(|e| {
                    (
                        sim.world.column::<Transform>().get(e).unwrap().translation,
                        sim.world.column::<NavAgent>().get(e).unwrap().velocity,
                    )
                })
            };
            let flt = run_fast(true, 1);
            let on = run_fast(true, u32::MAX);
            let off = run_fast(false, u32::MAX);
            assert!(
                flt[0].0.x <= -0.585,
                "matched lane 0 must clip clear of barrier face -0.59: {:?}",
                flt[0].0
            );
            assert!(flt[1].0.x > 0.9, "excluded lane 1 must cross barrier");
            assert_eq!(flt[0], on[0], "snap={snap} matched lane 0 == enabled");
            assert_eq!(flt[1], off[1], "snap={snap} excluded lane 1 == disabled");
        }

        // 11b. Local two-cylinder pinch gap (#356): layer-1 agent brakes cleanly in front of the
        //      impassable gap while layer-2 agent passes straight through the same gap to arrival.
        let run_pinch = |agent_layer: u32| -> (Vec3, NavAgentStatus) {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Config::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            for cz in [-0.70_f32, 0.70_f32] {
                let pe = sim.world.spawn();
                sim.world
                    .insert(pe, Transform::from_translation(p(0.0, cz)));
                let mut o = NavObstacle::cylinder(0.45, 1.0).with_agent_layer_mask(1, 1);
                o.blocks_path = false;
                sim.world.insert(pe, o);
            }
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(p(-3.0, 0.0)));
            sim.world.insert(
                e,
                NavAgent::new(0.35, 2.0)
                    .with_obstacle_layer_mask(agent_layer, u32::MAX)
                    .with_target(p(3.0, 0.0)),
            );
            sim.steps(120).unwrap();
            assert_eq!(sim.world.resource::<NavTelemetry>().peak_agent_overlap, 0.0);
            (
                sim.world.column::<Transform>().get(e).unwrap().translation,
                sim.world.column::<NavAgent>().get(e).unwrap().status,
            )
        };
        let (q_pinched, st_pinched) = run_pinch(1);
        let (q_clear, st_clear) = run_pinch(2);
        assert!(
            q_pinched.x < -0.2,
            "layer-1 agent must brake before impassable pinch gap: {q_pinched:?}"
        );
        assert_ne!(st_pinched, NavAgentStatus::Arrived);
        assert!(
            q_clear.x >= 2.70 && st_clear == NavAgentStatus::Arrived,
            "layer-2 agent must pass straight through excluded pinch gap: q={q_clear:?} st={st_clear:?}"
        );
    }

    // 12. End-to-end `step_nav` negative checks for `obs_all_default == true` and zero-layer /
    //     zero-mask combinations (both `blocks_path = false` and `blocks_path = true`):
    //     excluded agents walk straight through the obstacle center with `max_agent_overlap == 0.0`.
    {
        let cases: &[(u32, u32, u32, u32, bool)] = &[
            // Default obstacle `(1, u32::MAX)` exercises `obs_all_default == true` fast path:
            (1, u32::MAX, 0, u32::MAX, false),
            (1, u32::MAX, 1, 0, false),
            (1, u32::MAX, 1, 2, false),
            (1, u32::MAX, 0, u32::MAX, true),
            (1, u32::MAX, 1, 0, true),
            (1, u32::MAX, 1, 2, true),
            // Obstacle `agent_layer == 0` vs default agent `(1, u32::MAX)`:
            (0, u32::MAX, 1, u32::MAX, false),
            (0, u32::MAX, 1, u32::MAX, true),
        ];
        for &(ol, om, al, am, blocks_path) in cases {
            let mut app = App::new();
            app.tick_hz = 30;
            app.plugin(&scrim_nav::PLUGIN);
            let mut sim = app.build(&Config::default()).unwrap();
            sim.world.opaque_mut::<NavMesh>().replace(make_arena());
            let gate = sim.world.spawn();
            sim.world.insert(gate, Transform::default());
            let mut barrier = NavObstacle::cuboid(0.4, 1.0, 4.0).with_agent_layer_mask(ol, om);
            barrier.blocks_path = blocks_path;
            sim.world.insert(gate, barrier);
            let e = sim.world.spawn();
            sim.world
                .insert(e, Transform::from_translation(p(-3.0, 0.0)));
            sim.world.insert(
                e,
                NavAgent::new(0.34, 3.0)
                    .with_obstacle_layer_mask(al, am)
                    .with_target(p(3.0, 0.0)),
            );
            let mut passed_center = false;
            for _ in 0..90 {
                sim.step().unwrap();
                assert_eq!(sim.world.resource::<NavTelemetry>().max_agent_overlap, 0.0);
                let q = sim.world.column::<Transform>().get(e).unwrap().translation;
                if q.x.abs() < 0.2 && q.z.abs() < 0.05 {
                    passed_center = true;
                }
            }
            assert!(
                passed_center,
                "excluded agent ({al:#x},{am:#x}) must cross obs ({ol:#x},{om:#x}) blocks_path={blocks_path}"
            );
            assert_eq!(
                sim.world.column::<NavAgent>().get(e).unwrap().status,
                NavAgentStatus::Arrived,
                "excluded agent ({al:#x},{am:#x}) must arrive across obs ({ol:#x},{om:#x}) blocks_path={blocks_path}"
            );
        }
    }
}
