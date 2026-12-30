//! Exhaustive M2.3 integration tests for `scrim-core`:
//! - TOML schedule DAG resolution, overrides (`disable`/`replace`/`add`/`substeps`),
//!   and strict structural `.spawns()` conflict enforcement against EVERY tick system
//! - `App` / `Plugin` / `Method` / `Assertion` / `Config` / `Sim` / `Ctx` runtime access guards
//! - Game-seconds `Time`, `Cooldown`, `Ctx::every`, substeps, and O(N) `core::transforms`
//! - Scalar actions, edges, deltas, typed reflected `Command`s, and TOML `Bindings`
//! - Parallel determinism (`par_each_mut` + `RngKey`), frame-rate independence (`drive_at`),
//!   and `BTreeMap`-backed `Tween`/`Tweens` interpolation

use scrim_core::glam::{Mat4, Quat, Vec2, Vec3};
use scrim_core::scrim_math::dmath;
use scrim_core::{
    App, Assertion, AxisBind, BIG_RESOURCE_BYTES, Bindings, Blend, BoneOffset, Command, Config,
    Cooldown, Ctx, Entity, Error, GlobalTransform, InputEvent, Levels, MAX_SUBSTEPS, Method,
    Overrides, Parent, Plugin, Sim, Sink, Tail, Time, Transform, Tween, Tweens, drive_at, join_mut,
    names_input, reflect,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

reflect! {
    /// Moving body position.
    pub struct BodyPos {
        pub x: f32 ["m"] [-10_000.0..=10_000.0] = 0.0,
        pub y: f32 ["m"] [-10_000.0..=10_000.0] = 0.0,
    }
}

reflect! {
    /// Moving body velocity + fire cooldown.
    pub struct BodyVel {
        pub vx: f32 ["m/s"] [-1000.0..=1000.0] = 0.0,
        pub vy: f32 ["m/s"] [-1000.0..=1000.0] = 0.0,
        pub cd: Cooldown,
    }
}

reflect! {
    /// Marker for spawned projectiles.
    pub struct Projectile {
        pub ttl: Cooldown,
    }
}

reflect! {
    /// Simulation score & step counters.
    pub struct GameScore {
        pub score: u32 [0..=1_000_000] = 0,
        pub sub_runs: u32 = 0,
        pub beats: u32 = 0,
        pub commands_seen: u32 = 0,
        pub log_order: Vec<u32>,
    }
}

reflect! {
    /// Event emitted when a projectile fires.
    pub struct ShotEvent {
        pub shooter: Entity,
        pub speed: f32 [0.0..=500.0] = 10.0,
    }
}

reflect! {
    /// Typed input command instructing the simulation to spawn or toggle pause.
    pub struct OrderCmd {
        pub amount: u32 [1..=100] = 1,
        pub toggle_pause: bool = false,
    }
}

reflect! {
    /// Large reflected table for verifying `W-BIG-REFLECTED-WRITE`.
    pub struct BigTable {
        pub cells: Vec<u32>,
    }
}

fn noop_sys(_ctx: &mut Ctx<'_>) -> Result<(), Error> {
    Ok(())
}

fn spawn_noop(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let e = ctx.spawn()?;
    ctx.despawn(e)?;
    Ok(())
}

fn reader_sys(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let _ = ctx.read::<BodyPos>()?;
    Ok(())
}

fn writer_sys(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let _ = ctx.write::<BodyPos>()?;
    Ok(())
}

fn liveness_only_sys(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let _ = ctx.is_alive(Entity::new(0, 0));
    Ok(())
}

#[test]
fn schedule_enforces_spawns_and_data_conflicts_overrides_and_validation() {
    // 1. Structural `.spawns()` conflict against a ZERO-STORE liveness system (audit/FIXES.md)!
    let mut app = App::new();
    app.component::<BodyPos>();
    app.system("test::spawner", spawn_noop).spawns();
    app.system("test::liveness", liveness_only_sys);
    app.schedule(
        r#"
        [[tick]]
        name = "test::spawner"
        [[tick]]
        name = "test::liveness"
        "#,
    )
    .unwrap();
    let err = app.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("spawns/despawns"));

    // Ordering them resolves the conflict cleanly!
    let mut app_ok = App::new();
    app_ok.component::<BodyPos>();
    app_ok.system("test::spawner", spawn_noop).spawns();
    app_ok.system("test::liveness", liveness_only_sys);
    app_ok
        .schedule(
            r#"
            [[tick]]
            name = "test::spawner"
            [[tick]]
            name = "test::liveness"
            after = ["test::spawner"]
            "#,
        )
        .unwrap();
    let mut sim = app_ok.build(&Config::default()).unwrap();
    sim.steps(3).unwrap();

    // 2. Two `.spawns()` systems unordered -> REJECTED!
    let mut app_two_spawns = App::new();
    app_two_spawns.system("test::s1", spawn_noop).spawns();
    app_two_spawns.system("test::s2", spawn_noop).spawns();
    app_two_spawns
        .schedule(
            r#"
            [[tick]]
            name = "test::s1"
            [[tick]]
            name = "test::s2"
            "#,
        )
        .unwrap();
    assert_eq!(
        app_two_spawns.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    // 3. `.spawns()` system + unrelated store reader unordered -> REJECTED!
    let mut app_spawn_reader = App::new();
    app_spawn_reader.component::<BodyPos>();
    app_spawn_reader.system("test::s1", spawn_noop).spawns();
    app_spawn_reader
        .system("test::r1", reader_sys)
        .reads::<BodyPos>();
    app_spawn_reader
        .schedule(
            r#"
            [[tick]]
            name = "test::s1"
            [[tick]]
            name = "test::r1"
            "#,
        )
        .unwrap();
    assert_eq!(
        app_spawn_reader.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    // 4. Data conflict: unordered read + write rejected; unordered read + read allowed!
    let mut app_rw = App::new();
    app_rw.component::<BodyPos>();
    app_rw.system("test::r1", reader_sys).reads::<BodyPos>();
    app_rw.system("test::r2", reader_sys).reads::<BodyPos>();
    app_rw.system("test::w1", writer_sys).writes::<BodyPos>();
    app_rw
        .schedule(
            r#"
            [[tick]]
            name = "test::r1"
            [[tick]]
            name = "test::r2"
            "#,
        )
        .unwrap();
    app_rw.build(&Config::default()).unwrap(); // read + read unordered is valid!

    // Adding unordered writer via Overrides::add fails with E-SCHEDULE naming both systems and store.
    let cfg_add_conflict = Config {
        overrides: Overrides {
            add: vec![scrim_core::Entry {
                name: "test::w1".into(),
                after: vec![],
                before: vec![],
                substeps: None,
            }],
            ..Overrides::default()
        },
        ..Config::default()
    };
    let err = app_rw.build(&cfg_add_conflict).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("body_pos"));

    // 5. Transitive order through a disabled middle system still orders A before B!
    let mut app_trans = App::new();
    app_trans.component::<BodyPos>();
    app_trans.system("test::a", writer_sys).writes::<BodyPos>();
    app_trans.system("test::mid", noop_sys);
    app_trans.system("test::b", reader_sys).reads::<BodyPos>();
    app_trans
        .schedule(
            r#"
            [[tick]]
            name = "test::a"
            [[tick]]
            name = "test::mid"
            after = ["test::a"]
            [[tick]]
            name = "test::b"
            after = ["test::mid"]
            "#,
        )
        .unwrap();
    let cfg_disable_mid = Config {
        overrides: Overrides {
            disable: vec!["test::mid".into()],
            ..Overrides::default()
        },
        ..Config::default()
    };
    let sim = app_trans.build(&cfg_disable_mid).unwrap();
    assert_eq!(sim.schedule()["disabled"], json!(["test::mid"]));
    assert_eq!(sim.schedule()["tick"].as_array().unwrap().len(), 2);

    // 6. Auto-scheduled `.spawns()` system automatically orders after existing tick systems AND
    // a second auto-scheduled system orders after the first!
    let mut app_auto = App::new();
    app_auto.component::<BodyPos>();
    app_auto.system("test::base", liveness_only_sys);
    app_auto
        .system("test::auto_spawn", spawn_noop)
        .spawns()
        .auto_schedule();
    app_auto
        .system("test::auto_after", liveness_only_sys)
        .auto_schedule();
    app_auto
        .schedule(
            r#"
            [[tick]]
            name = "test::base"
            "#,
        )
        .unwrap();
    let sim = app_auto.build(&Config::default()).unwrap();
    let sched = sim.schedule();
    let tick_names: Vec<&str> = sched["tick"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        tick_names,
        vec!["test::base", "test::auto_spawn", "test::auto_after"]
    );

    // 7. Cycles, self-loops, duplicates, invalid substeps, startup-only substeps, and unregistered stores fail.
    let mut app_cyc = App::new();
    app_cyc.system("test::a", noop_sys);
    app_cyc.system("test::b", noop_sys);
    app_cyc
        .schedule(
            r#"
            startup = ["test::a"]
            [[tick]]
            name = "test::a"
            after = ["test::b"]
            [[tick]]
            name = "test::b"
            after = ["test::a"]
            "#,
        )
        .unwrap();
    assert_eq!(
        app_cyc.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    let mut app_sub = App::new();
    app_sub.system("test::init", noop_sys);
    app_sub.system("test::tick_a", noop_sys);
    app_sub
        .schedule(
            r#"
            startup = ["test::init"]
            [[tick]]
            name = "test::tick_a"
            "#,
        )
        .unwrap();
    // Substeps on startup-only system rejected.
    let cfg_startup_sub = Config {
        overrides: Overrides {
            substeps: BTreeMap::from([("test::init".into(), 2)]),
            ..Overrides::default()
        },
        ..Config::default()
    };
    assert_eq!(
        app_sub.build(&cfg_startup_sub).unwrap_err().code,
        "E-SCHEDULE"
    );
    // Substeps = 0 or MAX_SUBSTEPS + 1 rejected.
    for bad_sub in [0, MAX_SUBSTEPS + 1] {
        let cfg = Config {
            overrides: Overrides {
                substeps: BTreeMap::from([("test::tick_a".into(), bad_sub)]),
                ..Overrides::default()
            },
            ..Config::default()
        };
        assert_eq!(app_sub.build(&cfg).unwrap_err().code, "E-SCHEDULE");
    }

    // Duplicate startup entry rejected.
    let mut app_dup_start = App::new();
    app_dup_start.system("test::init", noop_sys);
    app_dup_start
        .schedule(r#"startup = ["test::init", "test::init"]"#)
        .unwrap();
    assert_eq!(
        app_dup_start.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    // Replace override swaps system and preserves edges.
    let mut app_rep = App::new();
    app_rep.component::<BodyPos>();
    app_rep.system("test::old", writer_sys).writes::<BodyPos>();
    app_rep.system("test::new", writer_sys).writes::<BodyPos>();
    app_rep.system("test::after", reader_sys).reads::<BodyPos>();
    app_rep
        .schedule(
            r#"
            [[tick]]
            name = "test::old"
            [[tick]]
            name = "test::after"
            after = ["test::old"]
            "#,
        )
        .unwrap();
    let cfg_rep = Config {
        overrides: Overrides {
            replace: BTreeMap::from([("test::old".into(), "test::new".into())]),
            ..Overrides::default()
        },
        ..Config::default()
    };
    let sim_rep = app_rep.build(&cfg_rep).unwrap();
    assert_eq!(sim_rep.schedule()["tick"][0]["name"], "test::new");
    assert_eq!(sim_rep.schedule()["tick"][1]["after"], json!(["test::new"]));
}

fn demo_method(sim: &mut Sim, _params: &Value) -> Result<Value, Error> {
    Ok(json!({ "tick": sim.tick() }))
}

fn demo_assert(sim: &Sim, _params: &Value) -> Result<Value, Error> {
    Ok(json!({ "pass": sim.tick() > 0 }))
}

static DEMO_PLUGIN: Plugin = Plugin {
    name: "demo",
    doc: "Demo gameplay plugin",
    build: |app| {
        app.component::<BodyPos>()
            .component::<BodyVel>()
            .resource(GameScore::default())
            .event::<ShotEvent>()
            .action("fire", "Trigger shot")
            .action_delta("look_x", "Horizontal camera delta")
            .command::<OrderCmd>("Order or pause toggle");
    },
    methods: &[Method {
        name: "ping",
        params: "{}",
        doc: "Returns current tick",
        f: demo_method,
    }],
    assertions: &[Assertion {
        name: "advanced",
        params: "{}",
        doc: "Checks sim stepped at least once",
        f: demo_assert,
    }],
};

#[test]
fn app_plugins_opaque_dt_ctx_access_guards_and_range_checks() {
    let mut app = App::new();
    app.plugin(&DEMO_PLUGIN);
    app.plugin(&DEMO_PLUGIN); // idempotent second add!
    assert_eq!(app.plugins().len(), 1);
    assert!(app.method("demo::ping").is_some());
    assert!(app.assertion("demo::advanced").is_some());
    assert!(app.assertion("advanced").is_some());

    // Register opaque BEFORE changing `app.tick_hz` — build must pass final `dt = 1/50`!
    app.opaque(
        "physics::step_dt",
        |dt| dt,
        |v| v.to_le_bytes().to_vec(),
        |b, _dt| {
            if b.len() != 4 {
                return Err(Error::snapshot("expected 4 bytes"));
            }
            Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        },
    );
    app.tick_hz = 50;

    // System that reads BodyPos without declaring it -> E-ACCESS.
    fn bad_read(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.read::<BodyPos>()?;
        Ok(())
    }
    // System that spawns without `.spawns()` -> E-ACCESS.
    fn bad_spawn(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.spawn()?;
        Ok(())
    }
    // System that writes out-of-range value -> E-RANGE.
    fn bad_range(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.res_mut::<GameScore>()?.score = 9_999_999; // max is 1_000_000
        Ok(())
    }
    // System holding `RefMut<Column<BodyPos>>` while calling deferred `ctx.insert`!
    fn borrow_and_insert(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let e = ctx.spawn()?;
        let _guard = ctx.write::<BodyPos>()?;
        ctx.insert(e, BodyPos { x: 3.0, y: 4.0 })?;
        Ok(())
    }

    app.system("demo::bad_read", bad_read);
    app.system("demo::bad_spawn", bad_spawn);
    app.system("demo::bad_range", bad_range)
        .writes::<GameScore>();
    app.system("demo::borrow_and_insert", borrow_and_insert)
        .spawns()
        .writes::<BodyPos>();

    // Check `opaque` got 1/50 = 0.02s!
    let mut sim_ok = app.build(&Config::default()).unwrap();
    assert!((*sim_ok.world.opaque::<f32>() - 0.02).abs() < 1e-7);
    assert_eq!(
        (app.method("demo::ping").unwrap().f)(&mut sim_ok, &json!({})).unwrap(),
        json!({ "tick": 0 })
    );

    // `bad_read` -> E-ACCESS.
    let mut app_r = App::new();
    app_r.plugin(&DEMO_PLUGIN);
    app_r.system("demo::bad_read", bad_read);
    app_r
        .schedule("[[tick]]\nname = \"demo::bad_read\"")
        .unwrap();
    let mut sim_r = app_r.build(&Config::default()).unwrap();
    assert_eq!(sim_r.step().unwrap_err().code, "E-ACCESS");
    assert_eq!(sim_r.tick(), 0); // tick did not advance on error

    // `bad_spawn` -> E-ACCESS.
    let mut app_s = App::new();
    app_s.plugin(&DEMO_PLUGIN);
    app_s.system("demo::bad_spawn", bad_spawn);
    app_s
        .schedule("[[tick]]\nname = \"demo::bad_spawn\"")
        .unwrap();
    let mut sim_s = app_s.build(&Config::default()).unwrap();
    assert_eq!(sim_s.step().unwrap_err().code, "E-ACCESS");

    // `bad_range` -> E-RANGE when range_checks is on; passes when turned off!
    let mut app_rng = App::new();
    app_rng.plugin(&DEMO_PLUGIN);
    app_rng
        .system("demo::bad_range", bad_range)
        .writes::<GameScore>();
    app_rng
        .schedule("[[tick]]\nname = \"demo::bad_range\"")
        .unwrap();
    let mut sim_rng = app_rng.build(&Config::default()).unwrap();
    assert_eq!(sim_rng.step().unwrap_err().code, "E-RANGE");
    sim_rng.set_range_checks(false);
    sim_rng.step().unwrap();
    assert_eq!(sim_rng.tick(), 1);

    // `borrow_and_insert` succeeds without RefCell conflict!
    let mut app_bi = App::new();
    app_bi.plugin(&DEMO_PLUGIN);
    app_bi
        .system("demo::borrow_and_insert", borrow_and_insert)
        .spawns()
        .writes::<BodyPos>();
    app_bi
        .schedule("[[tick]]\nname = \"demo::borrow_and_insert\"")
        .unwrap();
    let mut sim_bi = app_bi.build(&Config::default()).unwrap();
    sim_bi.step().unwrap();
    assert_eq!(sim_bi.world.live_entities(), 1);
    assert_eq!(sim_bi.get("body_pos[0].x").unwrap(), json!(3.0));

    // Duplicate action / system / command / tick_hz == 0 -> E-SCHEDULE at build!
    let mut app_bad = App::new();
    app_bad.action("dup", "first").action("dup", "second");
    assert_eq!(
        app_bad.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    let mut app_hz0 = App::new();
    app_hz0.tick_hz = 0;
    assert_eq!(
        app_hz0.build(&Config::default()).unwrap_err().code,
        "E-SCHEDULE"
    );

    // `describe()` includes all sections cleanly.
    let desc = app_bi.describe(&Overrides::default()).unwrap();
    assert_eq!(desc["tick_hz"], 120);
    assert!(desc["components"].is_array());
    assert!(desc["resources"].is_array());
    assert!(desc["events"].is_array());
    assert!(desc["actions"].is_array());
    assert!(desc["commands"].is_array());
    assert!(desc["systems"].is_array());
    assert!(desc["schedule"]["tick"][0]["spawns"] == true);
}

#[test]
fn core_transforms_hierarchy_cycles_orphans_and_minimal_change_stamps() {
    let mut app = App::new();
    app.schedule("[[tick]]\nname = \"core::transforms\"")
        .unwrap();
    let mut sim = app.build(&Config::default()).unwrap();

    // Create child BEFORE parent so dense order is inverted relative to hierarchy!
    let child = sim.world.spawn();
    let mid = sim.world.spawn();
    let root = sim.world.spawn();
    let independent = sim.world.spawn();

    sim.world
        .insert(child, Transform::from_translation(Vec3::new(0.0, 0.0, 5.0)));
    sim.world.insert(child, Parent { entity: mid });
    sim.world.insert(
        child,
        BoneOffset {
            matrix: Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        },
    );
    sim.world
        .insert(mid, Transform::from_translation(Vec3::new(0.0, 10.0, 0.0)));
    sim.world.insert(mid, Parent { entity: root });
    sim.world.insert(
        root,
        Transform::from_translation(Vec3::new(100.0, 0.0, 0.0)),
    );
    sim.world.insert(
        independent,
        Transform::from_translation(Vec3::new(-7.0, 0.0, 0.0)),
    );

    sim.step().unwrap();
    let child_world = sim
        .world
        .column::<GlobalTransform>()
        .get(child)
        .unwrap()
        .matrix;
    assert_eq!(child_world.w_axis.truncate(), Vec3::new(100.0, 12.0, 5.0));

    // Tick 2: mutate ONLY `root`; `independent`'s GlobalTransform stamp MUST NOT bump!
    let since = *sim
        .world
        .column::<GlobalTransform>()
        .stamps()
        .iter()
        .max()
        .unwrap();
    sim.world
        .column_mut::<Transform>()
        .get_mut(root)
        .unwrap()
        .translation
        .x = 200.0;
    sim.step().unwrap();
    assert_eq!(
        sim.world
            .column::<GlobalTransform>()
            .get(child)
            .unwrap()
            .matrix
            .w_axis
            .truncate(),
        Vec3::new(200.0, 12.0, 5.0)
    );
    assert!(
        sim.world
            .column::<GlobalTransform>()
            .changed_since(child, since)
    );
    assert!(
        !sim.world
            .column::<GlobalTransform>()
            .changed_since(independent, since)
    );

    // Removing `Transform` from `independent` removes its orphaned `GlobalTransform`!
    sim.world.column_mut::<Transform>().remove(independent);
    sim.step().unwrap();
    assert!(!sim.world.column::<GlobalTransform>().contains(independent));

    // Parent cycle detection -> E-SYSTEM!
    sim.world.insert(root, Parent { entity: child });
    assert_eq!(sim.step().unwrap_err().code, "E-SYSTEM");

    // Missing Transform on parent -> E-SYSTEM!
    sim.world.column_mut::<Parent>().remove(root);
    let bare = sim.world.spawn();
    sim.world.insert(root, Parent { entity: bare });
    assert_eq!(sim.step().unwrap_err().code, "E-SYSTEM");

    // Dead parent -> E-SYSTEM!
    sim.world.despawn(bare);
    assert_eq!(sim.step().unwrap_err().code, "E-SYSTEM");
}

#[test]
fn pause_substeps_commands_bindings_query_and_write_costs() {
    fn handle_orders(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut score = ctx.res_mut::<GameScore>()?;
        let mut time = ctx.res_mut::<Time>()?;
        for cmd in ctx.commands::<OrderCmd>()? {
            score.commands_seen += 1;
            score.score += cmd.amount;
            if cmd.toggle_pause {
                time.paused = !time.paused;
            }
        }
        if ctx.every(0.1, 42) {
            score.beats += 1;
        }
        if ctx.pressed("fire") > 0 {
            ctx.send(ShotEvent {
                shooter: Entity::new(0, 0),
                speed: 50.0,
            })?;
        }
        Ok(())
    }

    fn sub_integrator(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let (sub_idx, total) = ctx.substep();
        assert_eq!(total, 4);
        let dt = ctx.dt();
        ctx.res_mut::<GameScore>()?.sub_runs += 1;
        let mut pos = ctx.write::<BodyPos>()?;
        for (e, mut p) in pos.iter_mut() {
            p.x += 10.0 * dt;
            ctx.derive("sub_x", e, p.x + (sub_idx as f32) * 0.0001);
        }
        Ok(())
    }

    fn big_writer(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.res_mut::<BigTable>()?.cells[0] += 1;
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 100;
    app.plugin(&DEMO_PLUGIN);
    app.resource(BigTable {
        cells: vec![0u32; BIG_RESOURCE_BYTES / 4 + 16],
    });
    app.system("demo::orders", handle_orders)
        .writes::<GameScore>()
        .writes::<Time>()
        .emits::<ShotEvent>();
    app.system("demo::sub", sub_integrator)
        .writes::<GameScore>()
        .writes::<BodyPos>();
    app.system("demo::big", big_writer).writes::<BigTable>();
    app.schedule(
        r#"
        [[tick]]
        name = "demo::orders"
        [[tick]]
        name = "demo::sub"
        after = ["demo::orders"]
        substeps = 4
        [[tick]]
        name = "demo::big"
        "#,
    )
    .unwrap();

    let cfg = Config {
        seed: 7,
        sets: vec![("time.paused".into(), json!(true))],
        commands: vec![Command {
            tick: 1,
            from: 0,
            name: "order_cmd".into(),
            data: json!({ "amount": 5, "toggle_pause": true }),
        }],
        ..Config::default()
    };
    let mut sim = app.build(&cfg).unwrap();
    let e0 = sim.world.spawn();
    sim.world.insert(e0, BodyPos { x: 0.0, y: 0.0 });
    sim.world.insert(e0, BodyVel::default());

    let w_id = sim.watch("game_score.score").unwrap();

    // Tick 0: paused! `elapsed` stays 0.0, `BodyPos.x` stays 0.0, `beats == 0`,
    // yet live `OrderCmd` STILL delivers on a paused tick!
    sim.command(OrderCmd {
        amount: 3,
        toggle_pause: false,
    })
    .unwrap();
    // Out-of-range command rejected with E-RANGE!
    assert_eq!(
        sim.command(OrderCmd {
            amount: 0,
            toggle_pause: false
        })
        .unwrap_err()
        .code,
        "E-RANGE"
    );
    sim.step().unwrap();
    assert_eq!(sim.elapsed(), 0.0);
    assert_eq!(sim.get("body_pos[0].x").unwrap(), json!(0.0));
    assert_eq!(sim.get("game_score.score").unwrap(), json!(3));
    assert_eq!(sim.get("game_score.sub_runs").unwrap(), json!(4));

    // Tick 1: scripted command runs at tick 1 and unpauses for tick 2!
    sim.step().unwrap();
    assert_eq!(sim.get("game_score.score").unwrap(), json!(8));
    assert_eq!(sim.get("time.paused").unwrap(), json!(false));

    // Tick 2: now running at 100 Hz (`dt = 0.01`, 4 substeps of `0.0025`).
    // Verify Bindings TOML -> Sim sink (level press + delta wheel + bound command)!
    let mut bindings = Bindings::parse(
        r#"
        [action.fire]
        keys = ["Space", "Pad.South"]
        [action.look_x]
        mouse = "dx"
        scale = 0.5
        axes = [{ input = "Pad.RightX", deadzone = 0.1, curve = 2.0 }]
        rate = 2.0
        [command.order_cmd]
        keys = ["H"]
        data = { amount = 10 }
        "#,
    )
    .unwrap();
    bindings.check(&sim).unwrap();

    // Click and release Space inside the SAME tick -> `pressed("fire") == 1`!
    bindings.press(&mut sim, "Space", true).unwrap();
    bindings.press(&mut sim, "Space", false).unwrap();
    bindings.press(&mut sim, "H", true).unwrap();
    bindings
        .mouse_move(&mut sim, (50.0, 50.0), (10.0, 0.0), (100, 100))
        .unwrap();
    assert_eq!(sim.action("look_x"), 5.0);

    sim.step().unwrap();
    assert!((sim.elapsed() - 0.01).abs() < 1e-12);
    assert!((sim.world.column::<BodyPos>().get(e0).unwrap().x - 0.1).abs() < 1e-5);
    assert_eq!(sim.get("game_score.score").unwrap(), json!(18));
    assert_eq!(sim.action("look_x"), 0.0); // delta reset after tick!
    assert_eq!(sim.events_sent(&["shot".into()]).unwrap().len(), 1);
    assert_eq!(sim.derived().get("sub_x").unwrap().len(), 1); // only final substep kept!

    // Query + entity_json + watch + write_costs + systems!
    let q = sim
        .query(&["body_pos".into(), "body_vel".into()], 10)
        .unwrap();
    assert_eq!(q["count"], 1);
    assert!(sim.entity_json(e0).unwrap().contains_key("body_pos"));
    assert_eq!(sim.recording(w_id).unwrap()["values"], json!([3, 8, 18]));
    let costs = sim.write_costs(false).unwrap();
    assert!(costs.as_array().unwrap().iter().any(|r| {
        r["resource"] == "big_table"
            && r["warning"]
                .as_str()
                .unwrap()
                .contains("W-BIG-REFLECTED-WRITE")
    }));
    assert_eq!(sim.systems().as_array().unwrap().len(), 3);

    // AxisBind half-axis, deadzone, curve, invert, and context switching on Levels sink.
    let ax = AxisBind {
        input: "Pad.LeftX".into(),
        deadzone: Some(0.1),
        outer: Some(1.0),
        curve: Some(2.0),
        scale: Some(1.0),
        range: Some(1.0),
        centre: Some(0.0),
        invert: true,
    };
    assert_eq!(ax.apply(0.05), 0.0);
    assert!((ax.apply(0.55) - (-0.25)).abs() < 1e-5);
    assert_eq!(ax.apply(f32::NAN), 0.0);

    let mut b_ctx = Bindings::parse(
        r#"
        [action.steer]
        context = "driving"
        positive = ["D"]
        negative = ["A"]
        "#,
    )
    .unwrap();
    let mut levels = Levels::default();
    b_ctx
        .set_contexts(&mut levels, Some(&["menu".into()]))
        .unwrap();
    b_ctx.press(&mut levels, "D", true).unwrap();
    assert_eq!(levels.get("steer"), 0.0);
    b_ctx
        .set_contexts(&mut levels, Some(&["driving".into()]))
        .unwrap();
    assert_eq!(levels.get("steer"), 1.0);
    b_ctx.release_all(&mut levels).unwrap();
    assert_eq!(levels.get("steer"), 0.0);
}

#[test]
fn parallel_determinism_frame_rate_independence_and_tweens() {
    fn startup_spawn(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        for i in 0..256u32 {
            let e = ctx.spawn()?;
            ctx.insert(
                e,
                BodyPos {
                    x: (i as f32) * 0.5,
                    y: -((i % 16) as f32),
                },
            )?;
            ctx.insert(
                e,
                BodyVel {
                    vx: 1.5,
                    vy: -0.75,
                    cd: Cooldown::new(0.2 + ((i % 5) as f32) * 0.05),
                },
            )?;
        }
        Ok(())
    }

    fn par_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let dt = ctx.dt();
        let key = ctx.rng_key();
        let mut vels = ctx.write::<BodyVel>()?;
        let (ents, vals) = vels.parts_mut();
        // Force multi-threaded execution on 256 items (`min_chunk = 16`).
        ctx.par_each_mut_min(vals, 16, |idx, vel| {
            let e = ents[idx];
            let mut r = key.entity(e);
            if vel.cd.advance(dt) {
                vel.vx += r.range(-0.5, 0.5);
                vel.vy += r.range(-0.5, 0.5);
                vel.vx = dmath::clamp(vel.vx, -20.0, 20.0);
                vel.vy = dmath::clamp(vel.vy, -20.0, 20.0);
                vel.cd.start(0.15);
            }
        });
        drop(vels);

        let vels = ctx.read::<BodyVel>()?;
        let mut poss = ctx.write::<BodyPos>()?;
        for (_, v, mut p) in join_mut(&vels, &mut poss) {
            p.x += v.vx * dt;
            p.y += v.vy * dt;
        }
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<BodyPos>()
        .component::<BodyVel>()
        .event::<ShotEvent>();
    app.system("sim::init", startup_spawn)
        .writes::<BodyPos>()
        .writes::<BodyVel>();
    app.system("sim::par", par_step)
        .writes::<BodyPos>()
        .writes::<BodyVel>();
    app.schedule(
        r#"
        startup = ["sim::init"]
        [[tick]]
        name = "sim::par"
        "#,
    )
    .unwrap();

    // 1. Serial `steps(120)` vs Parallel `steps(120)` vs `drive_at(144 fps)` vs `drive_at(24 fps)`!
    let mut s_serial = app
        .build(&Config {
            seed: 0x1234_5678,
            parallel: false,
            ..Config::default()
        })
        .unwrap();
    let mut s_par = app
        .build(&Config {
            seed: 0x1234_5678,
            parallel: true,
            ..Config::default()
        })
        .unwrap();
    let mut s_144 = app
        .build(&Config {
            seed: 0x1234_5678,
            parallel: true,
            ..Config::default()
        })
        .unwrap();
    let mut s_24 = app
        .build(&Config {
            seed: 0x1234_5678,
            parallel: false,
            ..Config::default()
        })
        .unwrap();

    // Attach a presentation cursor ONLY to `s_par` to prove hash invariance!
    let _cur = s_par
        .event_cursor::<ShotEvent>(Tail::Seconds(10.0))
        .unwrap();

    s_serial.steps(120).unwrap();
    s_par.steps(120).unwrap();
    let mut seen_144 = 0u64;
    drive_at(&mut s_144, 120, 144.0, &mut |_| seen_144 += 1).unwrap();
    let mut seen_24 = 0u64;
    drive_at(&mut s_24, 120, 24.0, &mut |_| seen_24 += 1).unwrap();

    assert_eq!(seen_144, 120);
    assert_eq!(seen_24, 120);
    let h_serial = s_serial.state_hash().unwrap();
    assert_eq!(h_serial, s_par.state_hash().unwrap());
    assert_eq!(h_serial, s_144.state_hash().unwrap());
    assert_eq!(h_serial, s_24.state_hash().unwrap());

    // 2. Smooth motion via `Tween` & `Tweens` (`BTreeMap`), outright alpha == 1.0,
    // no step-back on first driven frame, shortest-arc Quat blend, and automatic pruning.
    let mut app_m = App::new();
    app_m.tick_hz = 20;
    app_m.resource(BodyPos::default());
    fn move_res(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let dt = ctx.dt();
        ctx.res_mut::<BodyPos>()?.x += 3.0 * dt;
        Ok(())
    }
    app_m.system("t::move", move_res).writes::<BodyPos>();
    app_m.schedule("[[tick]]\nname = \"t::move\"").unwrap();

    let mut sim_t = app_m.build(&Config::default()).unwrap();
    let mut tween = Tween::new(&sim_t, 0.0_f32);
    sim_t.steps(5).unwrap();
    let latest = sim_t.world.resource::<BodyPos>().x;
    assert_eq!(sim_t.alpha(), 1.0);
    assert_eq!(tween.sample(&sim_t, latest), latest);
    assert_eq!(tween.at(f32::NAN), latest);

    // First driven frames after outright `steps` never step backwards!
    let mut prev_shown = latest;
    for _ in 0..12 {
        sim_t.advance(1.0 / 60.0, u64::MAX, &mut |_| {}).unwrap();
        let shown = tween.sample(&sim_t, sim_t.world.resource::<BodyPos>().x);
        assert!(shown >= prev_shown - 1e-6);
        prev_shown = shown;
    }
    assert!(prev_shown > latest + 0.25);

    // Shortest-arc Quat blend.
    let q = Quat::from_xyzw(0.0, 0.0, 0.0, 1.0).blend(&Quat::from_xyzw(0.0, 0.0, 0.0, -1.0), 0.5);
    assert!((q.w.abs() - 1.0).abs() < 1e-6);

    // `Tweens` automatically prunes unseen keys without manual cleanup.
    let mut many: Tweens<u32, f32> = Tweens::default();
    for frame in 0..200u32 {
        sim_t.steps(1).unwrap();
        for k in frame..(frame + 4) {
            let _ = many.sample(&sim_t, k, frame as f32);
        }
        assert!(
            many.len() <= 160,
            "frame {frame}: {} keys retained",
            many.len()
        );
    }
    assert_eq!(many.sample(&sim_t, 99_999, 7.0), 7.0);
}

reflect! {
    /// Command containing a float payload to verify canonical `-0.0 == +0.0` hashing (P0-1).
    pub struct FloatCmd {
        pub amount: f32 [-100.0..=100.0] = 0.0,
    }
}

reflect! {
    /// Zero-sized reflected item for testing `DecodeCtx::max_zero_byte_items` without heap allocation.
    pub struct ZstItem {}
}

reflect! {
    /// Command carrying zero-sized items to exercise `DecodeCtx` limits on `Sim::command`.
    pub struct ZstCmd {
        pub items: Vec<ZstItem>,
    }
}

reflect! {
    /// 1 KiB fixed-size reflected struct (16 × `Mat4`).
    pub struct Block1K {
        pub m0: Mat4,
        pub m1: Mat4,
        pub m2: Mat4,
        pub m3: Mat4,
        pub m4: Mat4,
        pub m5: Mat4,
        pub m6: Mat4,
        pub m7: Mat4,
        pub m8: Mat4,
        pub m9: Mat4,
        pub m10: Mat4,
        pub m11: Mat4,
        pub m12: Mat4,
        pub m13: Mat4,
        pub m14: Mat4,
        pub m15: Mat4,
    }
}

reflect! {
    /// 8 KiB fixed-size reflected struct (8 × `Block1K`).
    pub struct Block8K {
        pub b0: Block1K,
        pub b1: Block1K,
        pub b2: Block1K,
        pub b3: Block1K,
        pub b4: Block1K,
        pub b5: Block1K,
        pub b6: Block1K,
        pub b7: Block1K,
    }
}

reflect! {
    /// Command whose `blocks` vec can exceed `MAX_SNAPSHOT_ALLOC_BYTES` from compact JSON.
    pub struct HugeCmd {
        pub blocks: Vec<Block8K>,
    }
}

#[test]
fn canonical_command_hashing_and_decode_bounds_regression() {
    // P0-1: `-0.0` vs `+0.0` pending commands MUST produce identical `state_hash()`.
    let mut app = App::new();
    app.command::<FloatCmd>("Float payload command")
        .command::<ZstCmd>("ZST payload command")
        .command::<HugeCmd>("Oversized payload command");
    app.system("t::noop", noop_sys);
    app.schedule("[[tick]]\nname = \"t::noop\"").unwrap();

    let mut s_pos = app.build(&Config::default()).unwrap();
    let mut s_neg = app.build(&Config::default()).unwrap();
    s_pos.command(FloatCmd { amount: 0.0 }).unwrap();
    s_neg.command(FloatCmd { amount: -0.0 }).unwrap();
    assert_eq!(s_pos.state_hash().unwrap(), s_neg.state_hash().unwrap());

    // `Sim::command` rejects payload exceeding `DecodeCtx` limits without mutating queue or log.
    let log_before = s_pos.command_log().len();
    let hash_before = s_pos.state_hash().unwrap();
    let err = s_pos
        .command(ZstCmd {
            items: vec![ZstItem {}; (1 << 20) + 1],
        })
        .unwrap_err();
    assert_eq!(err.code, "E-SNAPSHOT");
    assert_eq!(s_pos.command_log().len(), log_before);
    assert_eq!(s_pos.state_hash().unwrap(), hash_before);

    // `Sim::command_check`, `Sim::command_json`, and `App::build` (scripted command) all reject
    // payloads exceeding `DecodeCtx` allocation limits immediately.
    let huge_json = json!({ "blocks": vec![json!({}); 8_193] });
    assert_eq!(
        s_pos
            .command_check("huge_cmd", &huge_json)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    assert_eq!(
        s_pos.command_json("huge_cmd", &huge_json).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(s_pos.command_log().len(), log_before);

    let cfg_huge = Config {
        commands: vec![Command {
            tick: 5_000,
            from: 0,
            name: "huge_cmd".into(),
            data: huge_json,
        }],
        ..Config::default()
    };
    assert_eq!(app.build(&cfg_huge).unwrap_err().code, "E-SNAPSHOT");
}

#[test]
fn schedule_replace_auto_schedule_chained_conflicts_and_substeps_regressions() {
    // P0-2: replacing an `auto_schedule` system must NOT re-inject the old system in tick or startup!
    let mut app = App::new();
    app.component::<BodyPos>();
    app.system("s::auto_old", writer_sys)
        .writes::<BodyPos>()
        .auto_schedule();
    app.system("s::auto_new", writer_sys).writes::<BodyPos>();
    app.system("s::reader", reader_sys).reads::<BodyPos>();
    app.schedule(
        r#"
        startup = ["s::auto_old"]
        [[tick]]
        name = "s::auto_old"
        [[tick]]
        name = "s::reader"
        after = ["s::auto_old"]
        "#,
    )
    .unwrap();
    let cfg = Config {
        overrides: Overrides {
            replace: BTreeMap::from([("s::auto_old".into(), "s::auto_new".into())]),
            substeps: BTreeMap::from([("s::auto_new".into(), 2)]),
            ..Overrides::default()
        },
        ..Config::default()
    };
    let sim = app.build(&cfg).unwrap();
    let sched = sim.schedule();
    assert_eq!(sched["startup"], json!(["s::auto_new"]));
    let tick_names: Vec<&str> = sched["tick"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert_eq!(tick_names, vec!["s::auto_new", "s::reader"]);
    assert_eq!(sched["tick"][0]["substeps"], 2);

    // P1-6: chained and cyclic `ov.replace` must fail with E-SCHEDULE.
    let mut app_chain = App::new();
    app_chain.system("s::a", noop_sys);
    app_chain.system("s::b", noop_sys);
    app_chain.system("s::c", noop_sys);
    app_chain.schedule("[[tick]]\nname = \"s::a\"").unwrap();
    let cfg_chain = Config {
        overrides: Overrides {
            replace: BTreeMap::from([
                ("s::a".into(), "s::b".into()),
                ("s::b".into(), "s::c".into()),
            ]),
            ..Overrides::default()
        },
        ..Config::default()
    };
    assert_eq!(app_chain.build(&cfg_chain).unwrap_err().code, "E-SCHEDULE");

    let cfg_cycle = Config {
        overrides: Overrides {
            replace: BTreeMap::from([
                ("s::a".into(), "s::b".into()),
                ("s::b".into(), "s::a".into()),
            ]),
            ..Overrides::default()
        },
        ..Config::default()
    };
    assert_eq!(app_chain.build(&cfg_cycle).unwrap_err().code, "E-SCHEDULE");

    // P1-6: when all explicit tick systems are disabled, `auto_schedule` must NOT inject into tick!
    let mut app_all_dis = App::new();
    app_all_dis.system("s::only", noop_sys);
    app_all_dis.system("s::auto", noop_sys).auto_schedule();
    app_all_dis
        .schedule("[[tick]]\nname = \"s::only\"")
        .unwrap();
    let sim_dis = app_all_dis
        .build(&Config {
            overrides: Overrides {
                disable: vec!["s::only".into()],
                ..Overrides::default()
            },
            ..Config::default()
        })
        .unwrap();
    assert!(sim_dis.schedule()["tick"].as_array().unwrap().is_empty());

    // P1-9: conflict diagnostic mentions both valid `after` placements without self-loop.
    let mut app_conf = App::new();
    app_conf.component::<BodyPos>();
    app_conf.system("s::alpha", writer_sys).writes::<BodyPos>();
    app_conf.system("s::beta", reader_sys).reads::<BodyPos>();
    app_conf
        .schedule(
            r#"
            [[tick]]
            name = "s::alpha"
            [[tick]]
            name = "s::beta"
            "#,
        )
        .unwrap();
    let err = app_conf.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("`s::alpha`") && err.message.contains("`s::beta`"));
    assert!(err.message.contains("after = [\"s::alpha\"]"));
    assert!(err.message.contains("after = [\"s::beta\"]"));

    // P2 #4: out-of-range substeps on a disabled entry and conflicting pre/post-replace substeps fail.
    let mut app_sub_dis = App::new();
    app_sub_dis.system("s::a", noop_sys);
    app_sub_dis.system("s::b", noop_sys);
    app_sub_dis
        .schedule(
            r#"
            [[tick]]
            name = "s::a"
            substeps = 0
            "#,
        )
        .unwrap();
    let cfg_dis = Config {
        overrides: Overrides {
            disable: vec!["s::a".into()],
            ..Overrides::default()
        },
        ..Config::default()
    };
    assert_eq!(app_sub_dis.build(&cfg_dis).unwrap_err().code, "E-SCHEDULE");

    let cfg_conflict_sub = Config {
        overrides: Overrides {
            replace: BTreeMap::from([("s::auto_old".into(), "s::auto_new".into())]),
            substeps: BTreeMap::from([("s::auto_old".into(), 2), ("s::auto_new".into(), 3)]),
            ..Overrides::default()
        },
        ..Config::default()
    };
    assert_eq!(app.build(&cfg_conflict_sub).unwrap_err().code, "E-SCHEDULE");

    // `App::describe` includes `auto_schedule` flag.
    let desc = app.describe(&Overrides::default()).unwrap();
    let auto_entry = desc["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "s::auto_old")
        .unwrap();
    assert_eq!(auto_entry["auto_schedule"], true);
}

#[test]
fn sim_error_rollback_advance_drive_at_and_action_hash_invariance() {
    reflect! {
        pub struct FailGate {
            pub fail_now: bool = true,
            pub trigger_range: bool = false,
            pub seen_fire: u32 = 0,
            pub seen_orders: u32 = 0,
        }
    }

    fn gated_sys(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut gate = ctx.res_mut::<FailGate>()?;
        if gate.fail_now {
            return Err(Error::system("intentional transient failure"));
        }
        if ctx.pressed("fire") > 0 {
            gate.seen_fire += 1;
        }
        for _ in ctx.commands::<OrderCmd>()? {
            gate.seen_orders += 1;
        }
        ctx.derive("probe", Entity::new(0, 0), 42.0);
        if gate.trigger_range {
            ctx.res_mut::<GameScore>()?.score = 9_999_999; // exceeds 1_000_000
        }
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 100;
    app.resource(FailGate::default())
        .resource(GameScore::default())
        .action("fire", "Fire action")
        .command::<OrderCmd>("Order command");
    app.system("r::gated", gated_sys)
        .writes::<FailGate>()
        .writes::<GameScore>();
    app.schedule("[[tick]]\nname = \"r::gated\"").unwrap();

    // P1-1 & P1-2: `advance()` failure must NOT drop `dt` from accumulator, AND scripted
    // inputs + commands due on tick 0 must rewind completely so retry delivers them exactly once!
    let cfg = Config {
        inputs: vec![InputEvent {
            tick: 0,
            action: "fire".into(),
            value: 1.0,
        }],
        commands: vec![Command {
            tick: 0,
            from: 0,
            name: "order_cmd".into(),
            data: json!({ "amount": 2 }),
        }],
        ..Config::default()
    };
    let mut sim = app.build(&cfg).unwrap();
    assert_eq!(
        sim.advance(0.01, 1, &mut |_| {}).unwrap_err().code,
        "E-SYSTEM"
    );
    assert_eq!(sim.tick(), 0);
    assert_eq!(sim.action("fire"), 0.0);
    assert!(sim.input_log().is_empty());
    assert!(sim.command_log().is_empty());

    // Clear failure and advance by 0.0s — preserved `dt = 0.01s` in accumulator runs tick 0!
    sim.set("fail_gate.fail_now", &json!(false)).unwrap();
    let ran = sim.advance(0.0, 1, &mut |_| {}).unwrap();
    assert_eq!(ran, 1);
    assert_eq!(sim.tick(), 1);
    assert_eq!(sim.get("fail_gate.seen_fire").unwrap(), json!(1));
    assert_eq!(sim.get("fail_gate.seen_orders").unwrap(), json!(1));
    assert_eq!(sim.input_log().len(), 1);
    assert_eq!(sim.command_log().len(), 1);

    // P1-2: `range_checks` failure in `run_tick_system` must NOT pollute `derived()`!
    sim.set("fail_gate.trigger_range", &json!(true)).unwrap();
    assert_eq!(sim.step().unwrap_err().code, "E-RANGE");
    assert!(sim.derived().is_empty());
    assert_eq!(sim.tick(), 1);

    // P1-7: `drive_at` rejects degenerate, non-finite, subnormal, and absurdly high rates cleanly.
    let mut app_n = App::new();
    app_n.action("fire", "Fire action");
    app_n.system("n::noop", noop_sys);
    app_n.schedule("[[tick]]\nname = \"n::noop\"").unwrap();
    let mut sim_d = app_n.build(&Config::default()).unwrap();
    for bad_hz in [
        0.0,
        -60.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        1e20,
        1e12,
        f64::from_bits(1), // subnormal -> 1.0 / rate_hz overflows to +inf
    ] {
        assert_eq!(
            drive_at(&mut sim_d, 1, bad_hz, &mut |_| {})
                .unwrap_err()
                .code,
            "E-PATH",
            "expected drive_at(rate_hz={bad_hz}) to fail"
        );
    }

    // P1-8: setting a level action to 0.0 (or -0.0) removes it from `actions` so `state_hash()`
    // matches an untouched simulation!
    let mut s_clean = app_n.build(&Config::default()).unwrap();
    let mut s_toggled = app_n.build(&Config::default()).unwrap();
    s_clean.steps(2).unwrap();
    s_toggled.input("fire", 1.0).unwrap();
    s_toggled.step().unwrap();
    s_toggled.input("fire", -0.0).unwrap();
    assert_eq!(s_toggled.input_log().last().unwrap().value.to_bits(), 0u32);
    s_toggled.step().unwrap();
    assert_eq!(
        s_clean.state_hash().unwrap(),
        s_toggled.state_hash().unwrap()
    );

    // P2: `Sim::set("action.missing", "wrong_type")` reports unknown action, not float parse error.
    let err = s_clean
        .set("action.does_not_exist", &json!("not-a-float"))
        .unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("no input action"));

    // P2: `Sim::watch` supports virtual paths (`"tick"`, `"action.fire"`).
    let w_tick = s_clean.watch("tick").unwrap();
    let w_act = s_clean.watch("action.fire").unwrap();
    s_clean.input("fire", 0.75).unwrap();
    s_clean.step().unwrap();
    assert_eq!(s_clean.recording(w_tick).unwrap()["values"], json!([3]));
    assert_eq!(s_clean.recording(w_act).unwrap()["values"], json!([0.75]));
}

#[test]
fn bindings_half_axis_cursor_context_and_sink_rollback_regressions() {
    // P1-3: multi-device half-axis bindings project per device so opposite-sign sticks don't cancel.
    let mut b = Bindings::parse(
        r#"
        [action.forward]
        axes = [
            { input = "Pad.LeftY+", deadzone = 0.0 },
        ]
        "#,
    )
    .unwrap();
    let mut levels = Levels::default();
    b.axis(&mut levels, "Pad1.LeftY", 0.8).unwrap();
    b.axis(&mut levels, "Pad2.LeftY", -0.9).unwrap();
    assert!(
        (levels.get("forward") - 0.8).abs() < 1e-5,
        "negative value on Pad2 must not cancel Pad1's positive half-axis: got {}",
        levels.get("forward")
    );

    // P1-4: switching away from a cursor binding's context zeros the cursor action!
    let mut b_cur = Bindings::parse(
        r#"
        [action.aim_x]
        context = "aiming"
        mouse = "x"
        "#,
    )
    .unwrap();
    let mut levels_cur = Levels::default();
    b_cur
        .set_contexts(&mut levels_cur, Some(&["aiming".into()]))
        .unwrap();
    b_cur
        .mouse_move(&mut levels_cur, (80.0, 20.0), (0.0, 0.0), (100, 100))
        .unwrap();
    assert!((levels_cur.get("aim_x") - 0.8).abs() < 1e-5);
    b_cur
        .set_contexts(&mut levels_cur, Some(&["menu".into()]))
        .unwrap();
    assert_eq!(levels_cur.get("aim_x"), 0.0);

    // P1-4: `scale` without `mouse` rejected at parse.
    assert!(
        Bindings::parse("[action.fire]\nkeys = [\"Space\"]\nscale = 2.0\n").is_err(),
        "`scale` without `mouse` must be rejected"
    );

    // P2 #7: empty key/context strings and empty `names_input` prefix rejected.
    assert!(Bindings::parse("[action.fire]\nkeys = [\"\"]\n").is_err());
    assert!(Bindings::parse("[action.fire]\ncontext = \"\"\nkeys = [\"Space\"]\n").is_err());
    assert!(!names_input("Pad.LeftX", ""));

    // P1-5: rollback `held`, `axes`, and `contexts` when `Sink` fails!
    struct FailSink {
        fail: bool,
        inner: Levels,
    }
    impl Sink for FailSink {
        fn set(&mut self, action: &str, value: f32) -> Result<(), Error> {
            if self.fail {
                return Err(Error::path("sink rejected set"));
            }
            self.inner.set(action, value)
        }
        fn add(&mut self, action: &str, delta: f32) -> Result<(), Error> {
            if self.fail {
                return Err(Error::path("sink rejected add"));
            }
            self.inner.add(action, delta)
        }
        fn command(&mut self, name: &str, data: &Value) -> Result<(), Error> {
            if self.fail {
                return Err(Error::path("sink rejected command"));
            }
            self.inner.command(name, data)
        }
        fn level(&self, action: &str) -> f32 {
            self.inner.level(action)
        }
    }

    let mut b_rb = Bindings::parse(
        r#"
        [action.move_x]
        context = "play"
        positive = ["D"]
        axes = [{ input = "Pad.LeftX", deadzone = 0.0 }]
        "#,
    )
    .unwrap();
    let mut sink = FailSink {
        fail: false,
        inner: Levels::default(),
    };
    b_rb.set_contexts(&mut sink, Some(&["play".into()]))
        .unwrap();
    sink.fail = true;
    assert!(b_rb.press(&mut sink, "D", true).is_err());
    assert!(b_rb.axis(&mut sink, "Pad.LeftX", 0.5).is_err());
    // Because both rolled back, re-enabling sink and pressing "D" emits 1.0 (not stuck)!
    sink.fail = false;
    b_rb.press(&mut sink, "D", true).unwrap();
    assert_eq!(sink.inner.get("move_x"), 1.0);
    // Now switching away from "play" while `move_x == 1.0` attempts to zero it -> fails and rolls back!
    sink.fail = true;
    assert!(
        b_rb.set_contexts(&mut sink, Some(&["menu".into()]))
            .is_err()
    );
    // Context stayed "play", so releasing "D" after sink recovers drops `move_x` cleanly to 0.0.
    sink.fail = false;
    b_rb.press(&mut sink, "D", false).unwrap();
    assert_eq!(sink.inner.get("move_x"), 0.0);

    // P2 #7: `Levels::add` rejects non-finite overflow.
    let mut lv = Levels::default();
    lv.add("d", f32::MAX).unwrap();
    assert_eq!(lv.add("d", f32::MAX).unwrap_err().code, "E-PATH");
}

#[test]
fn fallible_sim_accessors_tween_edges_cooldown_and_startup_rng_separation() {
    // P2: `Blend` endpoints never produce NaN on extreme floats; `Tween::at(-INF)` clamps to `prev`.
    assert_eq!((-f32::MAX).blend(&f32::MAX, 0.0), -f32::MAX);
    assert_eq!((-f32::MAX).blend(&f32::MAX, 1.0), f32::MAX);
    assert_eq!((-f64::MAX).blend(&f64::MAX, 0.0), -f64::MAX);
    assert_eq!(
        Vec2::new(-f32::MAX, 0.0).blend(&Vec2::new(f32::MAX, 1.0), 0.0),
        Vec2::new(-f32::MAX, 0.0)
    );
    assert_eq!(
        Vec3::new(-f32::MAX, 0.0, 0.0).blend(&Vec3::new(f32::MAX, 1.0, 2.0), 1.0),
        Vec3::new(f32::MAX, 1.0, 2.0)
    );

    // P2 #8: `Cooldown::advance` handles non-finite `left` safely without firing or masking NaN/INF.
    let mut cd_nan = Cooldown { left: f32::NAN };
    assert!(!cd_nan.advance(0.1));
    assert!(cd_nan.left.is_nan());
    let mut cd_inf = Cooldown {
        left: f32::INFINITY,
    };
    assert!(!cd_inf.advance(0.1));
    assert!(cd_inf.left.is_infinite());

    // P2: `core::transforms` error atomicity — orphaned GlobalTransform is NOT deleted on error!
    let mut app_tf = App::new();
    app_tf
        .schedule("[[tick]]\nname = \"core::transforms\"")
        .unwrap();
    let mut sim_tf = app_tf.build(&Config::default()).unwrap();
    let a = sim_tf.world.spawn();
    let b = sim_tf.world.spawn();
    let orphan = sim_tf.world.spawn();
    sim_tf.world.insert(a, Transform::default());
    sim_tf.world.insert(b, Transform::default());
    sim_tf.world.insert(orphan, Transform::default());
    sim_tf.step().unwrap();
    assert!(sim_tf.world.column::<GlobalTransform>().contains(orphan));
    // Remove Transform from `orphan`, AND simultaneously introduce a cycle `a -> b -> a`.
    sim_tf.world.column_mut::<Transform>().remove(orphan);
    sim_tf.world.insert(a, Parent { entity: b });
    sim_tf.world.insert(b, Parent { entity: a });
    assert_eq!(sim_tf.step().unwrap_err().code, "E-SYSTEM");
    assert!(
        sim_tf.world.column::<GlobalTransform>().contains(orphan),
        "orphaned GlobalTransform must not be mutated before transform validation succeeds"
    );

    // P2: `Time::scale = -0.0` normalizes `ctx.dt()` to `+0.0`, and startup vs tick RNG streams
    // for the SAME system are domain-separated!
    reflect! {
        pub struct RngProbe {
            pub ran_startup: bool = false,
            pub startup_val: u32 = 0,
            pub tick_val: u32 = 0,
            pub dt_bits: u32 = 1,
        }
    }
    fn dual_sys(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut p = ctx.res_mut::<RngProbe>()?;
        let draw = ctx.rng().below(u32::MAX);
        if !p.ran_startup {
            p.ran_startup = true;
            p.startup_val = draw;
        } else {
            p.tick_val = draw;
            p.dt_bits = ctx.dt().to_bits();
        }
        Ok(())
    }
    let mut app_rng = App::new();
    app_rng.resource(RngProbe::default());
    app_rng.system("rng::dual", dual_sys).writes::<RngProbe>();
    app_rng
        .schedule(
            r#"
            startup = ["rng::dual"]
            [[tick]]
            name = "rng::dual"
            "#,
        )
        .unwrap();
    let mut sim_rng = app_rng
        .build(&Config {
            seed: 99,
            ..Config::default()
        })
        .unwrap();
    sim_rng.world.resource_mut::<Time>().scale = -0.0;
    sim_rng.step().unwrap();
    let probe = sim_rng.world.resource::<RngProbe>();
    assert_ne!(probe.startup_val, probe.tick_val);
    assert_eq!(probe.dt_bits, 0u32, "dt must be +0.0, never -0.0");
    drop(probe);

    // `Tween::at(-INFINITY)` clamps to 0.0 (`prev`), not `cur`!
    let mut tw = Tween::new(&sim_rng, 10.0_f32);
    sim_rng.step().unwrap();
    let _ = tw.sample(&sim_rng, 20.0_f32);
    assert_eq!(tw.at(f32::NEG_INFINITY), 10.0);
    assert_eq!(tw.at(f32::INFINITY), 20.0);

    // P1-10: `try_elapsed`, `entity_json`, `query`, `events_sent`, `write_costs` return `Err`
    // cleanly on active mutable borrows instead of panicking or swallowing errors!
    fn touch_score(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.res_mut::<GameScore>()?.score += 1;
        Ok(())
    }
    let mut app_fall = App::new();
    app_fall
        .component::<BodyPos>()
        .resource(GameScore::default())
        .event::<ShotEvent>();
    app_fall
        .system("f::touch", touch_score)
        .writes::<GameScore>();
    app_fall.schedule("[[tick]]\nname = \"f::touch\"").unwrap();
    let mut sim_fall = app_fall.build(&Config::default()).unwrap();
    let e = sim_fall.world.spawn();
    sim_fall.world.insert(e, BodyPos { x: 1.0, y: 2.0 });
    sim_fall.step().unwrap();
    assert_eq!(sim_fall.try_elapsed().unwrap(), sim_fall.elapsed());
    {
        let _guard = sim_fall.world.column_mut::<BodyPos>();
        assert!(sim_fall.entity_json(e).is_err());
        assert!(sim_fall.query(&["body_pos".into()], 10).is_err());
    }
    {
        let _guard = sim_fall.world.resource_mut::<Time>();
        assert!(sim_fall.try_elapsed().is_err());
    }
    {
        let _guard = sim_fall.world.events_mut::<ShotEvent>();
        assert!(sim_fall.events_sent(&[]).is_err());
    }
    {
        let _guard = sim_fall.world.resource_mut::<GameScore>();
        assert!(sim_fall.write_costs(true).is_err());
    }

    // P2: `App::method` and `App::assertion` support `::`-namespaced plugin names!
    static NESTED_PLUGIN: Plugin = Plugin {
        name: "ai::nav",
        doc: "Namespaced plugin",
        build: |_| {},
        methods: &[Method {
            name: "plan",
            params: "{}",
            doc: "Plan path",
            f: demo_method,
        }],
        assertions: &[Assertion {
            name: "reached",
            params: "{}",
            doc: "Target reached",
            f: demo_assert,
        }],
    };
    let mut app_ns = App::new();
    app_ns.plugin(&NESTED_PLUGIN);
    assert!(app_ns.method("ai::nav::plan").is_some());
    assert!(app_ns.assertion("ai::nav::reached").is_some());
    assert!(app_ns.assertion("reached").is_some());
}

#[test]
fn emits_if_registered_optional_event_contract() {
    reflect! {
        pub struct OptPulseEvent {
            pub seq: u32 = 0,
        }
    }
    reflect! {
        pub struct PulseLog {
            pub emitter_saw_enabled: bool = false,
            pub received: u32 = 0,
            pub last_seq: u32 = 0,
        }
    }

    fn opt_emitter(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let enabled = ctx.can_emit::<OptPulseEvent>();
        ctx.res_mut::<PulseLog>()?.emitter_saw_enabled = enabled;
        if enabled {
            ctx.send(OptPulseEvent {
                seq: ctx.tick() as u32 + 1,
            })?;
        }
        Ok(())
    }

    fn opt_reader(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let evs = ctx.events::<OptPulseEvent>()?;
        let mut log = ctx.res_mut::<PulseLog>()?;
        for ev in evs {
            log.received += 1;
            log.last_seq = ev.seq;
        }
        Ok(())
    }

    // 1. Unregistered optional emit leaves stores, describe(), and Sim::hash() untouched.
    let mut app_base = App::new();
    app_base.resource(PulseLog::default());
    app_base
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>();
    app_base.schedule("[[tick]]\nname = \"opt::emit\"").unwrap();

    let mut app_off = App::new();
    app_off.resource(PulseLog::default());
    app_off
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>()
        .emits_if_registered::<OptPulseEvent>();
    app_off.schedule("[[tick]]\nname = \"opt::emit\"").unwrap();

    assert_eq!(
        app_base.describe(&Overrides::default()).unwrap(),
        app_off.describe(&Overrides::default()).unwrap()
    );
    let mut sim_base = app_base.build(&Config::default()).unwrap();
    let mut sim_off = app_off.build(&Config::default()).unwrap();
    sim_base.step().unwrap();
    sim_off.step().unwrap();
    assert_eq!(sim_base.hash().unwrap(), sim_off.hash().unwrap());
    assert!(!sim_off.world.resource::<PulseLog>().emitter_saw_enabled);

    // 2. When registered as an event, unordered reader fails loudly with E-SCHEDULE conflict.
    let mut app_conflict = App::new();
    app_conflict
        .resource(PulseLog::default())
        .event::<OptPulseEvent>();
    app_conflict
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>()
        .emits_if_registered::<OptPulseEvent>();
    app_conflict
        .system("opt::read", opt_reader)
        .reads::<OptPulseEvent>()
        .writes::<PulseLog>();
    app_conflict
        .schedule(
            r#"
            [[tick]]
            name = "opt::emit"
            [[tick]]
            name = "opt::read"
            "#,
        )
        .unwrap();
    let err = app_conflict.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");

    // 3. Auto-scheduled reader automatically orders after optional emitter and receives events;
    //    describe() lists `opt_pulse_event` in both system writes and schedule tick writes.
    let mut app_on = App::new();
    app_on
        .resource(PulseLog::default())
        .event::<OptPulseEvent>();
    app_on
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>()
        .emits_if_registered::<OptPulseEvent>();
    app_on
        .system("opt::read", opt_reader)
        .reads::<OptPulseEvent>()
        .writes::<PulseLog>()
        .auto_schedule();
    app_on.schedule("[[tick]]\nname = \"opt::emit\"").unwrap();

    let desc = app_on.describe(&Overrides::default()).unwrap();
    let emit_sys = desc["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "opt::emit")
        .unwrap();
    assert!(
        emit_sys["writes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "opt_pulse_event")
    );
    let mut sim_on = app_on.build(&Config::default()).unwrap();
    sim_on.step().unwrap();
    sim_on.step().unwrap();
    let log = sim_on.world.resource::<PulseLog>();
    assert!(log.emitter_saw_enabled);
    assert_eq!(log.received, 2);
    assert_eq!(log.last_seq, 2);

    // 4. Negative: registering the optional-emit type as a Component or Resource instead of an
    //    Event fails loudly at build time with E-SCHEDULE.
    let mut app_bad_comp = App::new();
    app_bad_comp
        .resource(PulseLog::default())
        .component::<OptPulseEvent>();
    app_bad_comp
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>()
        .emits_if_registered::<OptPulseEvent>();
    app_bad_comp
        .schedule("[[tick]]\nname = \"opt::emit\"")
        .unwrap();
    let comp_err = app_bad_comp.build(&Config::default()).unwrap_err();
    assert_eq!(comp_err.code, "E-SCHEDULE");
    assert!(comp_err.message.contains("not an event"));

    let mut app_bad_res = App::new();
    app_bad_res
        .resource(PulseLog::default())
        .resource(OptPulseEvent::default());
    app_bad_res
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>()
        .emits_if_registered::<OptPulseEvent>();
    app_bad_res
        .schedule("[[tick]]\nname = \"opt::emit\"")
        .unwrap();
    let res_err = app_bad_res.build(&Config::default()).unwrap_err();
    assert_eq!(res_err.code, "E-SCHEDULE");
    assert!(res_err.message.contains("not an event"));

    // 5. Duplicate `.emits::<T>().emits_if_registered::<T>()` deduplicates in describe() and works;
    //    reverse auto_schedule (auto-scheduled optional emitter) + startup optional emit work cleanly.
    fn startup_opt_emitter(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        if ctx.can_emit::<OptPulseEvent>() {
            ctx.send(OptPulseEvent { seq: 99 })?;
        }
        Ok(())
    }
    let mut app_dup = App::new();
    app_dup
        .resource(PulseLog::default())
        .event::<OptPulseEvent>();
    app_dup
        .system("opt::start", startup_opt_emitter)
        .emits_if_registered::<OptPulseEvent>();
    app_dup
        .system("opt::read", opt_reader)
        .reads::<OptPulseEvent>()
        .writes::<PulseLog>();
    app_dup
        .system("opt::emit", opt_emitter)
        .writes::<PulseLog>()
        .emits::<OptPulseEvent>()
        .emits_if_registered::<OptPulseEvent>()
        .auto_schedule();
    app_dup
        .schedule(
            r#"
            startup = ["opt::start"]
            [[tick]]
            name = "opt::read"
            "#,
        )
        .unwrap();
    let desc_dup = app_dup.describe(&Overrides::default()).unwrap();
    let dup_writes = desc_dup["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "opt::emit")
        .unwrap()["writes"]
        .as_array()
        .unwrap();
    assert_eq!(
        dup_writes
            .iter()
            .filter(|v| *v == "opt_pulse_event")
            .count(),
        1,
        "duplicate emits + emits_if_registered must deduplicate in describe()"
    );
    let tick_names: Vec<&str> = desc_dup["schedule"]["tick"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(tick_names, vec!["opt::read", "opt::emit"]);
    let mut sim_dup = app_dup.build(&Config::default()).unwrap();
    // Startup ran opt::start (seq 99) followed by auto-scheduled opt::emit (seq 1).
    sim_dup.step().unwrap();
    {
        let log = sim_dup.world.resource::<PulseLog>();
        assert_eq!(log.received, 2);
        assert_eq!(log.last_seq, 1);
    }
    // Tick 1: opt::read receives tick-0 opt::emit (seq 1); tick 1 opt::emit sends seq 2.
    sim_dup.step().unwrap();
    {
        let log = sim_dup.world.resource::<PulseLog>();
        assert_eq!(log.received, 3);
        assert_eq!(log.last_seq, 1);
    }
    // Tick 2: opt::read receives tick-1 opt::emit (seq 2).
    sim_dup.step().unwrap();
    {
        let log = sim_dup.world.resource::<PulseLog>();
        assert_eq!(log.received, 4);
        assert_eq!(log.last_seq, 2);
    }
}

#[test]
fn reads_and_writes_if_registered_optional_access_contract() {
    reflect! {
        pub struct OptRes {
            pub count: u32 = 0,
        }
    }
    reflect! {
        pub struct OptComp {
            pub value: i32 = 0,
        }
    }
    reflect! {
        pub struct OptEvt {
            pub code: u32 = 0,
        }
    }
    reflect! {
        pub struct OptCmd {
            pub tag: u32 = 0,
        }
    }
    reflect! {
        pub struct OptOpaque {
            pub raw: u32 = 0,
        }
    }
    reflect! {
        pub struct OptLog {
            pub saw_can_read_res: bool = false,
            pub saw_can_write_res: bool = false,
            pub saw_can_read_comp: bool = false,
            pub saw_can_write_comp: bool = false,
            pub saw_can_read_evt: bool = false,
            pub saw_can_write_evt: bool = false,
            pub saw_can_emit_evt: bool = false,
            pub saw_can_read_cmd: bool = false,
            pub saw_can_write_cmd: bool = false,
            pub observed_res: u32 = 0,
            pub observed_comp: i32 = 0,
            pub observed_evt: u32 = 0,
            pub observed_cmd: u32 = 0,
        }
    }

    fn opt_writer(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let can_rr = ctx.can_read::<OptRes>();
        let can_wr = ctx.can_write::<OptRes>();
        let can_rc = ctx.can_read::<OptComp>();
        let can_wc = ctx.can_write::<OptComp>();
        let can_re = ctx.can_read::<OptEvt>();
        let can_we = ctx.can_write::<OptEvt>();
        let can_ee = ctx.can_emit::<OptEvt>();
        let can_rm = ctx.can_read::<OptCmd>();
        let can_wm = ctx.can_write::<OptCmd>();
        {
            let mut log = ctx.res_mut::<OptLog>()?;
            log.saw_can_read_res = can_rr;
            log.saw_can_write_res = can_wr;
            log.saw_can_read_comp = can_rc;
            log.saw_can_write_comp = can_wc;
            log.saw_can_read_evt = can_re;
            log.saw_can_write_evt = can_we;
            log.saw_can_emit_evt = can_ee;
            log.saw_can_read_cmd = can_rm;
            log.saw_can_write_cmd = can_wm;
        }
        if can_wr {
            ctx.res_mut::<OptRes>()?.count += 10;
        }
        if can_wc {
            let mut col = ctx.write::<OptComp>()?;
            let entries: Vec<_> = col.entities().to_vec();
            for e in entries {
                if let Some(mut c) = col.get_mut(e) {
                    c.value += 5;
                }
            }
        }
        if can_we {
            ctx.send(OptEvt {
                code: ctx.tick() as u32 + 100,
            })?;
        }
        Ok(())
    }

    fn opt_reader(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let res_val = if ctx.can_read::<OptRes>() {
            ctx.res::<OptRes>()?.count
        } else {
            0
        };
        let comp_val = if ctx.can_read::<OptComp>() {
            let col = ctx.read::<OptComp>()?;
            col.entities()
                .iter()
                .filter_map(|&e| col.get(e).map(|c| c.value))
                .sum()
        } else {
            0
        };
        let evt_val = if ctx.can_read::<OptEvt>() {
            ctx.events::<OptEvt>()?.into_iter().map(|e| e.code).sum()
        } else {
            0
        };
        let cmd_val: u32 = ctx
            .commands::<OptCmd>()?
            .into_iter()
            .map(|c| c.command.tag)
            .sum();
        let mut log = ctx.res_mut::<OptLog>()?;
        log.observed_res = res_val;
        log.observed_comp = comp_val;
        log.observed_evt = evt_val;
        log.observed_cmd += cmd_val;
        Ok(())
    }

    fn spawn_opt_comp(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        if ctx.can_write::<OptComp>() {
            let e = ctx.spawn()?;
            ctx.insert(e, OptComp { value: 2 })?;
        }
        Ok(())
    }

    fn add_opaque(app: &mut App) {
        app.opaque(
            "opt::opaque",
            |_| OptOpaque::default(),
            |v| v.raw.to_le_bytes().to_vec(),
            |bytes, _| {
                let raw = u32::from_le_bytes(
                    bytes
                        .try_into()
                        .map_err(|_| Error::snapshot("invalid opt::opaque bytes"))?,
                );
                Ok(OptOpaque { raw })
            },
        );
    }

    // 1. Unregistered optional reads/writes (including a Command type not registered in World)
    //    have zero store/schema/describe()/snapshot/hash impact, and can_read/can_write return false.
    let mut app_base = App::new();
    app_base.resource(OptLog::default());
    app_base.command::<OptCmd>("optional command");
    app_base.system("opt::write", opt_writer).writes::<OptLog>();
    app_base.system("opt::read", opt_reader).writes::<OptLog>();
    app_base
        .schedule(
            r#"
            [[tick]]
            name = "opt::write"
            [[tick]]
            name = "opt::read"
            after = ["opt::write"]
            "#,
        )
        .unwrap();

    let mut app_off = App::new();
    app_off.resource(OptLog::default());
    app_off.command::<OptCmd>("optional command");
    app_off
        .system("opt::write", opt_writer)
        .writes::<OptLog>()
        .writes_if_registered::<OptRes>()
        .writes_if_registered::<OptComp>()
        .writes_if_registered::<OptEvt>()
        .writes_if_registered::<OptCmd>();
    app_off
        .system("opt::read", opt_reader)
        .writes::<OptLog>()
        .reads_if_registered::<OptRes>()
        .reads_if_registered::<OptComp>()
        .reads_if_registered::<OptEvt>()
        .reads_if_registered::<OptCmd>();
    app_off
        .schedule(
            r#"
            [[tick]]
            name = "opt::write"
            [[tick]]
            name = "opt::read"
            after = ["opt::write"]
            "#,
        )
        .unwrap();

    assert_eq!(
        app_base.describe(&Overrides::default()).unwrap(),
        app_off.describe(&Overrides::default()).unwrap()
    );
    let mut sim_base = app_base.build(&Config::default()).unwrap();
    let mut sim_off = app_off.build(&Config::default()).unwrap();
    sim_base.step().unwrap();
    sim_off.step().unwrap();
    assert_eq!(sim_base.hash().unwrap(), sim_off.hash().unwrap());
    assert_eq!(sim_base.snapshot(), sim_off.snapshot());
    let off_log = sim_off.world.resource::<OptLog>();
    assert!(!off_log.saw_can_read_res);
    assert!(!off_log.saw_can_write_res);
    assert!(!off_log.saw_can_read_comp);
    assert!(!off_log.saw_can_write_comp);
    assert!(!off_log.saw_can_read_evt);
    assert!(!off_log.saw_can_write_evt);
    assert!(!off_log.saw_can_emit_evt);
    assert!(!off_log.saw_can_read_cmd);
    assert!(!off_log.saw_can_write_cmd);

    // Accessing unregistered stores via Ctx fails loudly with E-ACCESS.
    fn try_read_res(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.res::<OptRes>()?;
        Ok(())
    }
    fn try_write_res(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.res_mut::<OptRes>()?;
        Ok(())
    }
    fn try_read_comp(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.read::<OptComp>()?;
        Ok(())
    }
    fn try_write_comp(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.write::<OptComp>()?;
        Ok(())
    }
    fn try_read_evt(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.events::<OptEvt>()?;
        Ok(())
    }
    fn try_send_evt(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.send(OptEvt { code: 1 })
    }
    fn try_insert_comp(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.insert(Entity::new(0, 0), OptComp { value: 1 })
    }
    fn try_observe_evt(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut cursor = 0;
        let _ = ctx.observe_events::<OptEvt>(&mut cursor)?;
        Ok(())
    }
    fn try_event_tick_start(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _ = ctx.event_tick_start::<OptEvt>()?;
        Ok(())
    }
    for (name, f, is_write) in [
        (
            "bad::r_res",
            try_read_res as fn(&mut Ctx<'_>) -> Result<(), Error>,
            false,
        ),
        ("bad::w_res", try_write_res, true),
        ("bad::r_comp", try_read_comp, false),
        ("bad::w_comp", try_write_comp, true),
        ("bad::i_comp", try_insert_comp, true),
        ("bad::r_evt", try_read_evt, false),
        ("bad::obs_evt", try_observe_evt, false),
        ("bad::ets_evt", try_event_tick_start, false),
        ("bad::w_evt", try_send_evt, true),
    ] {
        let mut app_err = App::new();
        let decl = app_err.system(name, f);
        if is_write {
            decl.writes_if_registered::<OptRes>()
                .writes_if_registered::<OptComp>()
                .writes_if_registered::<OptEvt>();
        } else {
            decl.reads_if_registered::<OptRes>()
                .reads_if_registered::<OptComp>()
                .reads_if_registered::<OptEvt>();
        }
        app_err
            .schedule(&format!("[[tick]]\nname = \"{name}\""))
            .unwrap();
        let mut sim_err = app_err.build(&Config::default()).unwrap();
        let err = sim_err.step().unwrap_err();
        assert_eq!(err.code, "E-ACCESS", "{name}: {err}");
    }

    // 2. Registered Component, Resource, and Event participate identically to reads/writes:
    //    deterministic mutation, observation, and snapshot/restore parity across ticks.
    //    Command remains outside World (can_read/can_write == false, ctx.commands works).
    let mut app_on = App::new();
    app_on
        .resource(OptLog::default())
        .resource(OptRes::default())
        .component::<OptComp>()
        .event::<OptEvt>()
        .command::<OptCmd>("optional command");
    app_on
        .system("opt::start", spawn_opt_comp)
        .writes_if_registered::<OptComp>();
    app_on
        .system("opt::write", opt_writer)
        .writes::<OptLog>()
        .writes_if_registered::<OptRes>()
        .writes_if_registered::<OptComp>()
        .writes_if_registered::<OptEvt>()
        .writes_if_registered::<OptCmd>();
    app_on
        .system("opt::read", opt_reader)
        .writes::<OptLog>()
        .reads_if_registered::<OptRes>()
        .reads_if_registered::<OptComp>()
        .reads_if_registered::<OptEvt>()
        .reads_if_registered::<OptCmd>()
        .auto_schedule();
    app_on
        .schedule(
            r#"
            startup = ["opt::start"]
            [[tick]]
            name = "opt::write"
            "#,
        )
        .unwrap();

    let cfg = Config {
        commands: vec![Command {
            tick: 0,
            from: 0,
            name: "opt_cmd".into(),
            data: json!({ "tag": 7 }),
        }],
        ..Config::default()
    };
    let mut sim_on = app_on.build(&cfg).unwrap();
    sim_on.step().unwrap();
    let snap = sim_on.snapshot();
    let hash_after_t0 = sim_on.hash().unwrap();
    {
        let log = sim_on.world.resource::<OptLog>();
        assert!(log.saw_can_read_res);
        assert!(log.saw_can_write_res);
        assert!(log.saw_can_read_comp);
        assert!(log.saw_can_write_comp);
        assert!(log.saw_can_read_evt);
        assert!(log.saw_can_write_evt);
        assert!(log.saw_can_emit_evt);
        assert!(!log.saw_can_read_cmd);
        assert!(!log.saw_can_write_cmd);
        assert_eq!(log.observed_res, 10);
        assert_eq!(log.observed_comp, 7);
        assert_eq!(log.observed_evt, 100);
        assert_eq!(log.observed_cmd, 7);
    }
    sim_on.step().unwrap();
    let hash_after_t1 = sim_on.hash().unwrap();
    {
        let log = sim_on.world.resource::<OptLog>();
        assert_eq!(log.observed_res, 20);
        assert_eq!(log.observed_comp, 12);
        assert_eq!(log.observed_evt, 101);
        assert_eq!(log.observed_cmd, 7);
    }
    sim_on.restore(&snap).unwrap();
    assert_eq!(sim_on.hash().unwrap(), hash_after_t0);
    sim_on.step().unwrap();
    assert_eq!(sim_on.hash().unwrap(), hash_after_t1);

    // 3. Kind checks: Event allowed on reads_if_registered & writes_if_registered (matching
    //    reads/writes, since emits aliases writes), while Kind::Opaque is rejected loudly with
    //    E-SCHEDULE for BOTH reads_if_registered and writes_if_registered (including startup,
    //    auto_schedule, and when paired with reads_opaque/writes_opaque).
    fn ev_reader_only(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<OptEvt>());
        assert!(!ctx.can_write::<OptEvt>());
        assert!(!ctx.can_emit::<OptEvt>());
        let _ = ctx.events::<OptEvt>()?;
        let err = ctx.send(OptEvt { code: 1 }).unwrap_err();
        assert_eq!(err.code, "E-ACCESS");
        Ok(())
    }
    fn ev_writer_insert_rejected(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<OptEvt>());
        assert!(ctx.can_write::<OptEvt>());
        assert!(ctx.can_emit::<OptEvt>());
        ctx.send(OptEvt { code: 42 })?;
        let err = ctx
            .insert(Entity::new(0, 0), OptEvt { code: 1 })
            .unwrap_err();
        assert_eq!(err.code, "E-ACCESS");
        assert!(err.message.contains("not a component"));
        Ok(())
    }
    let mut app_ev = App::new();
    app_ev.event::<OptEvt>();
    app_ev
        .system("ev::r", ev_reader_only)
        .reads_if_registered::<OptEvt>();
    app_ev
        .system("ev::w", ev_writer_insert_rejected)
        .writes_if_registered::<OptEvt>();
    app_ev
        .schedule(
            r#"
            [[tick]]
            name = "ev::r"
            [[tick]]
            name = "ev::w"
            after = ["ev::r"]
            "#,
        )
        .unwrap();
    app_ev.build(&Config::default()).unwrap().step().unwrap();

    fn noop(_: &mut Ctx<'_>) -> Result<(), Error> {
        Ok(())
    }
    for case in [
        "read_tick",
        "write_tick",
        "read_paired",
        "write_paired",
        "read_startup",
        "write_startup",
        "read_auto",
        "write_auto",
        "emit_opaque",
    ] {
        let mut app_op = App::new();
        add_opaque(&mut app_op);
        let decl = app_op.system("op::sys", noop);
        match case {
            "read_tick" => {
                decl.reads_if_registered::<OptOpaque>();
                app_op.schedule("[[tick]]\nname = \"op::sys\"").unwrap();
            }
            "write_tick" => {
                decl.writes_if_registered::<OptOpaque>();
                app_op.schedule("[[tick]]\nname = \"op::sys\"").unwrap();
            }
            "read_paired" => {
                decl.reads_opaque::<OptOpaque>()
                    .reads_if_registered::<OptOpaque>();
                app_op.schedule("[[tick]]\nname = \"op::sys\"").unwrap();
            }
            "write_paired" => {
                decl.writes_opaque::<OptOpaque>()
                    .writes_if_registered::<OptOpaque>();
                app_op.schedule("[[tick]]\nname = \"op::sys\"").unwrap();
            }
            "read_startup" => {
                decl.reads_if_registered::<OptOpaque>();
                app_op.schedule("startup = [\"op::sys\"]").unwrap();
            }
            "write_startup" => {
                decl.writes_if_registered::<OptOpaque>();
                app_op.schedule("startup = [\"op::sys\"]").unwrap();
            }
            "read_auto" => {
                decl.reads_if_registered::<OptOpaque>().auto_schedule();
                app_op.system("op::base", noop);
                app_op.schedule("[[tick]]\nname = \"op::base\"").unwrap();
            }
            "write_auto" => {
                decl.writes_if_registered::<OptOpaque>().auto_schedule();
                app_op.system("op::base", noop);
                app_op.schedule("[[tick]]\nname = \"op::base\"").unwrap();
            }
            "emit_opaque" => {
                decl.emits_if_registered::<OptOpaque>();
                app_op.schedule("[[tick]]\nname = \"op::sys\"").unwrap();
            }
            _ => unreachable!(),
        }
        let err = app_op.build(&Config::default()).unwrap_err();
        assert_eq!(err.code, "E-SCHEDULE", "{case}: {err}");
        let desc_err = app_op.describe(&Overrides::default()).unwrap_err();
        assert_eq!(desc_err.code, "E-SCHEDULE", "{case} describe: {desc_err}");
        if case == "emit_opaque" {
            assert!(err.message.contains("not an event"), "{case}: {err}");
            assert!(
                desc_err.message.contains("not an event"),
                "{case} describe: {desc_err}"
            );
        } else {
            assert!(err.message.contains("opaque"), "{case}: {err}");
            assert!(
                desc_err.message.contains("opaque"),
                "{case} describe: {desc_err}"
            );
        }

        // Disabled/unscheduled systems are skipped by resolve(), so describe() succeeds
        // and omits optional opaque declarations from systems[].reads/writes.
        let disable_target = if matches!(case, "read_auto" | "write_auto") {
            "op::base"
        } else {
            "op::sys"
        };
        let ov = Overrides {
            disable: vec![disable_target.into()],
            ..Overrides::default()
        };
        let desc_dis = app_op.describe(&ov).unwrap();
        let sys_op = desc_dis["systems"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == "op::sys")
            .unwrap();
        let reads = sys_op["reads"].as_array().unwrap();
        let writes = sys_op["writes"].as_array().unwrap();
        match case {
            "read_paired" => {
                assert_eq!(reads, &vec![json!("opt::opaque")], "{case}");
                assert!(writes.is_empty(), "{case}");
            }
            "write_paired" => {
                assert!(reads.is_empty(), "{case}");
                assert_eq!(writes, &vec![json!("opt::opaque")], "{case}");
            }
            _ => {
                assert!(reads.is_empty(), "{case}: reads={reads:?}");
                assert!(writes.is_empty(), "{case}: writes={writes:?}");
            }
        }
        assert!(
            !desc_dis["schedule"]["tick"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["name"] == "op::sys"),
            "{case}: op::sys should not be in tick"
        );
        assert!(
            !desc_dis["schedule"]["startup"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s == "op::sys"),
            "{case}: op::sys should not be in startup"
        );
    }

    // 4. Conflict detection: unordered RW/WW via optional declarations (and mixed explicit-vs-
    //    optional declarations) fail with E-SCHEDULE when registered, and succeed when
    //    unregistered; RR is always allowed.
    for is_comp in [false, true] {
        for (register, ww, expect_err) in [
            (false, false, false),
            (false, true, false),
            (true, false, true),
            (true, true, true),
        ] {
            let mut app_c = App::new();
            if register {
                if is_comp {
                    app_c.component::<OptComp>();
                } else {
                    app_c.resource(OptRes::default());
                }
            }
            let a = app_c.system("c::a", noop);
            if is_comp {
                a.writes_if_registered::<OptComp>();
            } else {
                a.writes_if_registered::<OptRes>();
            }
            let b = app_c.system("c::b", noop);
            match (is_comp, ww) {
                (false, false) => {
                    b.reads_if_registered::<OptRes>();
                }
                (false, true) => {
                    b.writes_if_registered::<OptRes>();
                }
                (true, false) => {
                    b.reads_if_registered::<OptComp>();
                }
                (true, true) => {
                    b.writes_if_registered::<OptComp>();
                }
            }
            app_c
                .schedule(
                    r#"
                    [[tick]]
                    name = "c::a"
                    [[tick]]
                    name = "c::b"
                    "#,
                )
                .unwrap();
            let res = app_c.build(&Config::default());
            if expect_err {
                assert_eq!(
                    res.unwrap_err().code,
                    "E-SCHEDULE",
                    "is_comp={is_comp} register={register} ww={ww}"
                );
            } else {
                assert!(res.is_ok(), "is_comp={is_comp} register={register} ww={ww}");
            }
        }

        let mut app_rr = App::new();
        if is_comp {
            app_rr.component::<OptComp>();
            app_rr
                .system("rr::a", noop)
                .reads_if_registered::<OptComp>();
            app_rr
                .system("rr::b", noop)
                .reads_if_registered::<OptComp>();
        } else {
            app_rr.resource(OptRes::default());
            app_rr.system("rr::a", noop).reads_if_registered::<OptRes>();
            app_rr.system("rr::b", noop).reads_if_registered::<OptRes>();
        }
        app_rr
            .schedule(
                r#"
                [[tick]]
                name = "rr::a"
                [[tick]]
                name = "rr::b"
                "#,
            )
            .unwrap();
        app_rr.build(&Config::default()).unwrap();

        for mode in ["exp_w_opt_r", "opt_w_exp_r", "exp_w_opt_w", "exp_r_opt_r"] {
            let mut app_mix = App::new();
            if is_comp {
                app_mix.component::<OptComp>();
            } else {
                app_mix.resource(OptRes::default());
            }
            match (is_comp, mode) {
                (false, "exp_w_opt_r") => {
                    app_mix.system("m::a", noop).writes::<OptRes>();
                    app_mix.system("m::b", noop).reads_if_registered::<OptRes>();
                }
                (false, "opt_w_exp_r") => {
                    app_mix
                        .system("m::a", noop)
                        .writes_if_registered::<OptRes>();
                    app_mix.system("m::b", noop).reads::<OptRes>();
                }
                (false, "exp_w_opt_w") => {
                    app_mix.system("m::a", noop).writes::<OptRes>();
                    app_mix
                        .system("m::b", noop)
                        .writes_if_registered::<OptRes>();
                }
                (false, "exp_r_opt_r") => {
                    app_mix.system("m::a", noop).reads::<OptRes>();
                    app_mix.system("m::b", noop).reads_if_registered::<OptRes>();
                }
                (true, "exp_w_opt_r") => {
                    app_mix.system("m::a", noop).writes::<OptComp>();
                    app_mix
                        .system("m::b", noop)
                        .reads_if_registered::<OptComp>();
                }
                (true, "opt_w_exp_r") => {
                    app_mix
                        .system("m::a", noop)
                        .writes_if_registered::<OptComp>();
                    app_mix.system("m::b", noop).reads::<OptComp>();
                }
                (true, "exp_w_opt_w") => {
                    app_mix.system("m::a", noop).writes::<OptComp>();
                    app_mix
                        .system("m::b", noop)
                        .writes_if_registered::<OptComp>();
                }
                (true, "exp_r_opt_r") => {
                    app_mix.system("m::a", noop).reads::<OptComp>();
                    app_mix
                        .system("m::b", noop)
                        .reads_if_registered::<OptComp>();
                }
                _ => unreachable!(),
            }
            app_mix
                .schedule(
                    r#"
                    [[tick]]
                    name = "m::a"
                    [[tick]]
                    name = "m::b"
                    "#,
                )
                .unwrap();
            let res = app_mix.build(&Config::default());
            if mode == "exp_r_opt_r" {
                assert!(res.is_ok(), "is_comp={is_comp} mode={mode}");
            } else {
                assert_eq!(
                    res.unwrap_err().code,
                    "E-SCHEDULE",
                    "is_comp={is_comp} mode={mode}"
                );
            }
        }
    }

    // 5. auto_schedule edge insertion: zero extra edges when unregistered; exact W->R, R->W,
    //    W->W, and emits_if_registered->reads_if_registered edges when registered; no R->R edge.
    let mut app_auto_off = App::new();
    app_auto_off
        .system("a::first", noop)
        .writes_if_registered::<OptRes>();
    app_auto_off
        .system("a::second", noop)
        .reads_if_registered::<OptRes>()
        .auto_schedule();
    app_auto_off
        .schedule("[[tick]]\nname = \"a::first\"")
        .unwrap();
    let desc_auto_off = app_auto_off.describe(&Overrides::default()).unwrap();
    let second_after_off = desc_auto_off["schedule"]["tick"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "a::second")
        .unwrap()["after"]
        .as_array()
        .unwrap();
    assert!(second_after_off.is_empty());

    let mut app_auto_on = App::new();
    app_auto_on.resource(OptRes::default()).event::<OptEvt>();
    app_auto_on
        .system("a::w_res", noop)
        .writes_if_registered::<OptRes>();
    app_auto_on
        .system("a::r_res", noop)
        .reads_if_registered::<OptRes>();
    app_auto_on
        .system("a::e_evt", noop)
        .emits_if_registered::<OptEvt>();
    app_auto_on
        .system("a::auto_r_res", noop)
        .reads_if_registered::<OptRes>()
        .auto_schedule();
    app_auto_on
        .system("a::auto_w_res", noop)
        .writes_if_registered::<OptRes>()
        .auto_schedule();
    app_auto_on
        .system("a::auto_r_evt", noop)
        .reads_if_registered::<OptEvt>()
        .auto_schedule();
    app_auto_on
        .schedule(
            r#"
            [[tick]]
            name = "a::w_res"
            [[tick]]
            name = "a::r_res"
            after = ["a::w_res"]
            [[tick]]
            name = "a::e_evt"
            "#,
        )
        .unwrap();
    let desc_auto_on = app_auto_on.describe(&Overrides::default()).unwrap();
    let after_of = |name: &str| -> Vec<String> {
        desc_auto_on["schedule"]["tick"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == name)
            .unwrap()["after"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(after_of("a::auto_r_res"), vec!["a::w_res"]);
    assert_eq!(
        after_of("a::auto_w_res"),
        vec!["a::w_res", "a::r_res", "a::auto_r_res"]
    );
    assert_eq!(after_of("a::auto_r_evt"), vec!["a::e_evt"]);

    let mut app_auto_rr = App::new();
    app_auto_rr.resource(OptRes::default());
    app_auto_rr
        .system("rr::first", noop)
        .reads_if_registered::<OptRes>();
    app_auto_rr
        .system("rr::second", noop)
        .reads_if_registered::<OptRes>()
        .auto_schedule();
    app_auto_rr
        .schedule("[[tick]]\nname = \"rr::first\"")
        .unwrap();
    let desc_auto_rr = app_auto_rr.describe(&Overrides::default()).unwrap();
    let rr_after = desc_auto_rr["schedule"]["tick"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "rr::second")
        .unwrap()["after"]
        .as_array()
        .unwrap();
    assert!(
        rr_after.is_empty(),
        "read-read must not insert an auto_schedule edge"
    );

    // 6. describe() deduplication across explicit + optional + namespaced declarations.
    let mut app_dup = App::new();
    app_dup
        .resource(OptRes::default())
        .component_in::<OptComp>("ns")
        .event::<OptEvt>();
    app_dup
        .system("dup::sys", noop)
        .reads::<OptRes>()
        .reads_if_registered::<OptRes>()
        .reads_if_registered::<OptRes>()
        .reads::<OptComp>()
        .reads_if_registered::<OptComp>()
        .writes::<OptRes>()
        .writes_if_registered::<OptRes>()
        .writes_if_registered::<OptRes>()
        .writes::<OptEvt>()
        .emits_if_registered::<OptEvt>()
        .writes_if_registered::<OptEvt>();
    app_dup
        .system("dup::opt_only", noop)
        .reads_if_registered::<OptComp>()
        .writes_if_registered::<OptComp>();
    app_dup
        .schedule(
            r#"
            [[tick]]
            name = "dup::sys"
            [[tick]]
            name = "dup::opt_only"
            after = ["dup::sys"]
            "#,
        )
        .unwrap();
    let desc_dup = app_dup.describe(&Overrides::default()).unwrap();
    let sys_entry = desc_dup["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "dup::sys")
        .unwrap();
    let tick_entry = desc_dup["schedule"]["tick"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "dup::sys")
        .unwrap();
    for entry in [sys_entry, tick_entry] {
        let reads = entry["reads"].as_array().unwrap();
        let writes = entry["writes"].as_array().unwrap();
        assert_eq!(reads, &vec![json!("opt_res"), json!("ns::opt_comp")]);
        assert_eq!(writes, &vec![json!("opt_res"), json!("opt_evt")]);
    }
    let opt_only_sys = desc_dup["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "dup::opt_only")
        .unwrap();
    let opt_only_tick = desc_dup["schedule"]["tick"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "dup::opt_only")
        .unwrap();
    for entry in [opt_only_sys, opt_only_tick] {
        let reads = entry["reads"].as_array().unwrap();
        let writes = entry["writes"].as_array().unwrap();
        assert_eq!(reads, &vec![json!("ns::opt_comp")]);
        assert_eq!(writes, &vec![json!("ns::opt_comp")]);
    }
}

#[test]
fn ctx_can_read_and_can_write_truth_table() {
    reflect! {
        pub struct TRes {
            pub v: u32 = 0,
        }
    }
    reflect! {
        pub struct TComp {
            pub v: u32 = 0,
        }
    }
    reflect! {
        pub struct TUnreg {
            pub v: u32 = 0,
        }
    }
    reflect! {
        pub struct TEv {
            pub v: u32 = 0,
        }
    }
    reflect! {
        pub struct TOpaque {
            pub v: u32 = 0,
        }
    }

    fn expect_none(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(!ctx.can_read::<TRes>());
        assert!(!ctx.can_write::<TRes>());
        assert!(!ctx.can_read::<TComp>());
        assert!(!ctx.can_write::<TComp>());
        assert!(!ctx.can_read::<TUnreg>());
        assert!(!ctx.can_write::<TUnreg>());
        assert!(!ctx.can_read::<TEv>());
        assert!(!ctx.can_write::<TEv>());
        assert!(!ctx.can_emit::<TEv>());
        assert!(!ctx.can_read::<TOpaque>());
        assert!(!ctx.can_write::<TOpaque>());
        Ok(())
    }

    fn expect_read_only(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<TRes>());
        assert!(!ctx.can_write::<TRes>());
        assert!(!ctx.can_read::<TUnreg>());
        assert!(!ctx.can_write::<TUnreg>());
        Ok(())
    }

    fn expect_write_implies_read(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<TRes>());
        assert!(ctx.can_write::<TRes>());
        assert!(!ctx.can_read::<TUnreg>());
        assert!(!ctx.can_write::<TUnreg>());
        Ok(())
    }

    fn expect_comp_read_only(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<TComp>());
        assert!(!ctx.can_write::<TComp>());
        assert!(!ctx.can_emit::<TComp>());
        assert!(!ctx.can_read::<TUnreg>());
        assert!(!ctx.can_write::<TUnreg>());
        Ok(())
    }

    fn expect_comp_write_implies_read(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<TComp>());
        assert!(ctx.can_write::<TComp>());
        assert!(!ctx.can_emit::<TComp>());
        assert!(!ctx.can_read::<TUnreg>());
        assert!(!ctx.can_write::<TUnreg>());
        Ok(())
    }

    fn expect_read_ev(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<TEv>());
        assert!(!ctx.can_write::<TEv>());
        assert!(!ctx.can_emit::<TEv>());
        Ok(())
    }

    fn expect_emit_ev(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(ctx.can_read::<TEv>());
        assert!(ctx.can_write::<TEv>());
        assert!(ctx.can_emit::<TEv>());
        Ok(())
    }

    fn expect_opaque_read_false(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        // Opaque stores are accessed via opaque()/opaque_mut(), never reflected can_read/can_write.
        assert!(!ctx.can_read::<TOpaque>());
        assert!(!ctx.can_write::<TOpaque>());
        assert!(!ctx.can_emit::<TOpaque>());
        let _ = ctx.opaque::<TOpaque>()?.v;
        Ok(())
    }

    fn expect_opaque_write_false(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        assert!(!ctx.can_read::<TOpaque>());
        assert!(!ctx.can_write::<TOpaque>());
        assert!(!ctx.can_emit::<TOpaque>());
        ctx.opaque_mut::<TOpaque>()?.v += 1;
        Ok(())
    }

    let mut app = App::new();
    app.resource(TRes::default())
        .component::<TComp>()
        .event::<TEv>();
    app.opaque(
        "t::opaque",
        |_| TOpaque::default(),
        |v| v.v.to_le_bytes().to_vec(),
        |b, _| {
            Ok(TOpaque {
                v: u32::from_le_bytes(b.try_into().map_err(|_| Error::snapshot("bad bytes"))?),
            })
        },
    );
    app.system("tt::start_none", expect_none);
    app.system("tt::start_opt_w", expect_write_implies_read)
        .writes_if_registered::<TRes>()
        .writes_if_registered::<TUnreg>();
    app.system("tt::none", expect_none);
    app.system("tt::r_req", expect_read_only)
        .reads::<TRes>()
        .reads_if_registered::<TUnreg>();
    app.system("tt::r_opt", expect_read_only)
        .reads_if_registered::<TRes>()
        .reads_if_registered::<TUnreg>();
    app.system("tt::w_req", expect_write_implies_read)
        .writes::<TRes>()
        .writes_if_registered::<TUnreg>();
    app.system("tt::w_opt", expect_write_implies_read)
        .writes_if_registered::<TRes>()
        .writes_if_registered::<TUnreg>();
    app.system("tt::rw_opt", expect_write_implies_read)
        .reads_if_registered::<TRes>()
        .writes_if_registered::<TRes>()
        .reads_if_registered::<TUnreg>()
        .writes_if_registered::<TUnreg>();
    app.system("tt::c_r_req", expect_comp_read_only)
        .reads::<TComp>()
        .reads_if_registered::<TUnreg>();
    app.system("tt::c_r_opt", expect_comp_read_only)
        .reads_if_registered::<TComp>()
        .reads_if_registered::<TUnreg>();
    app.system("tt::c_w_opt", expect_comp_write_implies_read)
        .writes_if_registered::<TComp>()
        .writes_if_registered::<TUnreg>();
    app.system("tt::c_rw_opt", expect_comp_write_implies_read)
        .reads_if_registered::<TComp>()
        .writes_if_registered::<TComp>()
        .reads_if_registered::<TUnreg>()
        .writes_if_registered::<TUnreg>();
    app.system("tt::e_r_req", expect_read_ev).reads::<TEv>();
    app.system("tt::e_w_req", expect_emit_ev).writes::<TEv>();
    app.system("tt::e_e_req", expect_emit_ev).emits::<TEv>();
    app.system("tt::e_opt", expect_emit_ev)
        .emits_if_registered::<TEv>();
    app.system("tt::e_rw_opt", expect_emit_ev)
        .reads_if_registered::<TEv>()
        .writes_if_registered::<TEv>();
    app.system("tt::opaque_r", expect_opaque_read_false)
        .reads_opaque::<TOpaque>();
    app.system("tt::opaque", expect_opaque_write_false)
        .writes_opaque::<TOpaque>();
    app.schedule(
        r#"
        startup = ["tt::start_none", "tt::start_opt_w"]
        [[tick]]
        name = "tt::none"
        [[tick]]
        name = "tt::r_req"
        [[tick]]
        name = "tt::r_opt"
        [[tick]]
        name = "tt::w_req"
        after = ["tt::r_req", "tt::r_opt"]
        [[tick]]
        name = "tt::w_opt"
        after = ["tt::w_req"]
        [[tick]]
        name = "tt::rw_opt"
        after = ["tt::w_opt"]
        [[tick]]
        name = "tt::c_r_req"
        [[tick]]
        name = "tt::c_r_opt"
        [[tick]]
        name = "tt::c_w_opt"
        after = ["tt::c_r_req", "tt::c_r_opt"]
        [[tick]]
        name = "tt::c_rw_opt"
        after = ["tt::c_w_opt"]
        [[tick]]
        name = "tt::e_r_req"
        [[tick]]
        name = "tt::e_w_req"
        after = ["tt::e_r_req"]
        [[tick]]
        name = "tt::e_e_req"
        after = ["tt::e_w_req"]
        [[tick]]
        name = "tt::e_opt"
        after = ["tt::e_e_req"]
        [[tick]]
        name = "tt::e_rw_opt"
        after = ["tt::e_opt"]
        [[tick]]
        name = "tt::opaque_r"
        [[tick]]
        name = "tt::opaque"
        after = ["tt::opaque_r"]
        "#,
    )
    .unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    sim.step().unwrap();
    assert_eq!(sim.world.opaque::<TOpaque>().v, 1);
}

#[test]
fn order_edges_compose_plugins_without_bridge_and_match_inline_after() {
    use scrim_core::OrderEdge;

    fn alpha_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut score = ctx.res_mut::<GameScore>()?;
        score.log_order.push(1);
        let mut xfs = ctx.write::<Transform>()?;
        for (_, mut xf) in xfs.iter_mut() {
            xf.translation.x += 2.0;
        }
        Ok(())
    }

    fn beta_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let seen_x = ctx
            .read::<Transform>()?
            .iter()
            .next()
            .map_or(0.0, |(_, xf)| xf.translation.x);
        let mut score = ctx.res_mut::<GameScore>()?;
        score.log_order.push(2);
        score.score = (seen_x * 10.0) as u32;
        Ok(())
    }

    fn gamma_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.res_mut::<GameScore>()?.log_order.push(3);
        Ok(())
    }

    fn alpha_alt(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        ctx.res_mut::<GameScore>()?.log_order.push(11);
        let mut xfs = ctx.write::<Transform>()?;
        for (_, mut xf) in xfs.iter_mut() {
            xf.translation.x += 5.0;
        }
        Ok(())
    }

    fn beta_alt(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let seen_x = ctx
            .read::<Transform>()?
            .iter()
            .next()
            .map_or(0.0, |(_, xf)| xf.translation.x);
        let mut score = ctx.res_mut::<GameScore>()?;
        score.log_order.push(22);
        score.score = (seen_x * 10.0) as u32;
        Ok(())
    }

    static ALPHA: Plugin = Plugin {
        name: "alpha",
        doc: "Writes Transform",
        build: |app| {
            app.resource(GameScore::default());
            app.system("alpha::step", alpha_step)
                .writes::<Transform>()
                .writes::<GameScore>();
            app.schedule("[[tick]]\nname = \"alpha::step\"\n").unwrap();
        },
        methods: &[],
        assertions: &[],
    };

    static BETA: Plugin = Plugin {
        name: "beta",
        doc: "Reads Transform",
        build: |app| {
            app.system("beta::step", beta_step)
                .reads::<Transform>()
                .writes::<GameScore>();
            app.schedule("[[tick]]\nname = \"beta::step\"\n").unwrap();
        },
        methods: &[],
        assertions: &[],
    };

    let seed_entity = |sim: &mut Sim| {
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
    };

    // 1. Unordered fails with prescriptive E-SCHEDULE pointing to [[order]] / order_tick.
    let mut app_unord = App::new();
    app_unord.plugin(&ALPHA).plugin(&BETA);
    let err = app_unord.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("[[order]]"), "{}", err.message);
    assert!(err.message.contains("order_tick"), "{}", err.message);
    assert!(
        err.message.contains("[[schedule.order]]"),
        "{}",
        err.message
    );
    assert!(
        err.message.contains("[[sim.schedule.order]]"),
        "{}",
        err.message
    );

    // 2. Re-declaring a plugin's [[tick]] entry still fails loudly.
    let mut app_dup = App::new();
    app_dup.plugin(&ALPHA).plugin(&BETA);
    app_dup
        .schedule("[[tick]]\nname = \"beta::step\"\nafter = [\"alpha::step\"]\n")
        .unwrap();
    let err = app_dup.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(
        err.message.contains("in the tick schedule twice"),
        "{}",
        err.message
    );

    // 3. Inline `after = [...]` baseline for bit-exact parity.
    let mut app_inline = App::new();
    app_inline.resource(GameScore::default());
    app_inline
        .system("alpha::step", alpha_step)
        .writes::<Transform>()
        .writes::<GameScore>();
    app_inline
        .system("beta::step", beta_step)
        .reads::<Transform>()
        .writes::<GameScore>();
    app_inline
        .schedule(
            r#"
            [[tick]]
            name = "alpha::step"
            [[tick]]
            name = "beta::step"
            after = ["alpha::step"]
            "#,
        )
        .unwrap();
    let mut sim_inline = app_inline.build(&Config::default()).unwrap();
    seed_entity(&mut sim_inline);
    sim_inline.steps(3).unwrap();
    let inline_hash = sim_inline.state_hash().unwrap();
    assert_eq!(
        sim_inline.world.resource::<GameScore>().log_order,
        vec![1, 2, 1, 2, 1, 2]
    );
    assert_eq!(sim_inline.world.resource::<GameScore>().score, 60);

    // 4. `[[order]]` (with duplicate edge dedup), `Overrides::order`, and `App::order_tick`
    //    all produce bit-identical state_hash(), schedule length, `describe()`, and execution order.
    let mut app_toml = App::new();
    app_toml.plugin(&ALPHA).plugin(&BETA);
    app_toml
        .schedule(
            r#"
            [[order]]
            first = "alpha::step"
            then = "beta::step"
            [[order]]
            first = "alpha::step"
            then = "beta::step"
            "#,
        )
        .unwrap();

    let mut app_api = App::new();
    app_api.plugin(&ALPHA).plugin(&BETA);
    app_api.order_tick("alpha::step", "beta::step");

    let mut app_ov = App::new();
    app_ov.plugin(&ALPHA).plugin(&BETA);
    let cfg_ov = Config {
        overrides: Overrides {
            order: vec![
                OrderEdge {
                    first: "alpha::step".into(),
                    then: "beta::step".into(),
                },
                OrderEdge {
                    first: "alpha::step".into(),
                    then: "beta::step".into(),
                },
            ],
            ..Overrides::default()
        },
        ..Config::default()
    };

    for (label, app, cfg) in [
        ("toml", &app_toml, Config::default()),
        ("api", &app_api, Config::default()),
        ("override", &app_ov, cfg_ov),
    ] {
        let desc = app.describe(&cfg.overrides).unwrap();
        assert_eq!(desc["schedule"]["tick"].as_array().unwrap().len(), 2);
        assert_eq!(desc["schedule"]["tick"][0]["name"], "alpha::step");
        assert_eq!(desc["schedule"]["tick"][1]["name"], "beta::step");
        assert_eq!(
            desc["schedule"]["tick"][1]["after"],
            json!(["alpha::step"]),
            "{label} describe"
        );
        let mut sim = app.build(&cfg).unwrap();
        assert_eq!(sim.schedule(), desc["schedule"]);
        seed_entity(&mut sim);
        sim.steps(3).unwrap();
        assert_eq!(sim.state_hash().unwrap(), inline_hash, "{label} hash");
        assert_eq!(
            sim.world.resource::<GameScore>().log_order,
            vec![1, 2, 1, 2, 1, 2],
            "{label} trace"
        );
        assert_eq!(sim.world.resource::<GameScore>().score, 60, "{label} score");
    }

    // 5. Idempotency alongside inline `after = [...]` (no duplicate predecessor in JSON).
    app_inline.order_tick("alpha::step", "beta::step");
    let sim_idem = app_inline.build(&Config::default()).unwrap();
    assert_eq!(
        sim_idem.schedule()["tick"][1]["after"],
        json!(["alpha::step"])
    );

    // 6. Reverse order works and changes observed Transform on tick 1.
    let mut app_rev = App::new();
    app_rev.plugin(&ALPHA).plugin(&BETA);
    app_rev.order_tick("beta::step", "alpha::step");
    let mut sim_rev = app_rev.build(&Config::default()).unwrap();
    seed_entity(&mut sim_rev);
    sim_rev.steps(3).unwrap();
    assert_eq!(
        sim_rev.world.resource::<GameScore>().log_order,
        vec![2, 1, 2, 1, 2, 1]
    );
    assert_eq!(sim_rev.world.resource::<GameScore>().score, 40);

    // 7. `ov.replace` redirects endpoints; `ov.add` entries can be ordered via `order`.
    let mut app_rep = App::new();
    app_rep.plugin(&ALPHA).plugin(&BETA);
    app_rep
        .system("alpha::alt", alpha_alt)
        .writes::<Transform>()
        .writes::<GameScore>();
    app_rep
        .system("beta::alt", beta_alt)
        .reads::<Transform>()
        .writes::<GameScore>();
    app_rep
        .system("gamma::step", gamma_step)
        .writes::<GameScore>();
    let cfg_rep = Config {
        overrides: Overrides {
            replace: BTreeMap::from([
                ("alpha::step".into(), "alpha::alt".into()),
                ("beta::step".into(), "beta::alt".into()),
            ]),
            add: vec![scrim_core::Entry {
                name: "gamma::step".into(),
                after: vec![],
                before: vec![],
                substeps: None,
            }],
            order: vec![
                OrderEdge {
                    first: "alpha::step".into(),
                    then: "beta::step".into(),
                },
                OrderEdge {
                    first: "beta::alt".into(),
                    then: "gamma::step".into(),
                },
            ],
            ..Overrides::default()
        },
        ..Config::default()
    };
    let mut sim_rep = app_rep.build(&cfg_rep).unwrap();
    seed_entity(&mut sim_rep);
    sim_rep.step().unwrap();
    assert_eq!(
        sim_rep.world.resource::<GameScore>().log_order,
        vec![11, 22, 3]
    );
    assert_eq!(sim_rep.world.resource::<GameScore>().score, 50);

    // 8. `ov.disable` preserves transitive `A -> disabled -> B`.
    let mut app_dis = App::new();
    app_dis.plugin(&ALPHA).plugin(&BETA);
    app_dis.system("mid::step", noop_sys);
    app_dis
        .schedule("[[tick]]\nname = \"mid::step\"\n")
        .unwrap();
    app_dis
        .order_tick("alpha::step", "mid::step")
        .order_tick("mid::step", "beta::step");
    let cfg_dis = Config {
        overrides: Overrides {
            disable: vec!["mid::step".into()],
            ..Overrides::default()
        },
        ..Config::default()
    };
    let mut sim_dis = app_dis.build(&cfg_dis).unwrap();
    seed_entity(&mut sim_dis);
    sim_dis.step().unwrap();
    assert_eq!(sim_dis.schedule()["disabled"], json!(["mid::step"]));
    assert_eq!(sim_dis.world.resource::<GameScore>().log_order, vec![1, 2]);

    // 9. Structural `.spawns()` conflict message points to [[order]] / order_tick,
    //    and [[order]] resolves it cleanly.
    let mut app_sp = App::new();
    app_sp.system("sp::a", spawn_noop).spawns();
    app_sp.system("sp::b", liveness_only_sys);
    app_sp
        .schedule("[[tick]]\nname = \"sp::a\"\n[[tick]]\nname = \"sp::b\"\n")
        .unwrap();
    let sp_err = app_sp.build(&Config::default()).unwrap_err();
    assert_eq!(sp_err.code, "E-SCHEDULE");
    assert!(sp_err.message.contains("[[order]]"), "{}", sp_err.message);
    assert!(sp_err.message.contains("order_tick"), "{}", sp_err.message);
    app_sp
        .schedule("[[order]]\nfirst = \"sp::a\"\nthen = \"sp::b\"\n")
        .unwrap();
    let mut sim_sp = app_sp.build(&Config::default()).unwrap();
    sim_sp.steps(2).unwrap();
    assert_eq!(sim_sp.schedule()["tick"][1]["after"], json!(["sp::a"]));
}

#[test]
fn order_edges_reject_invalid_endpoints_self_edges_cycles_and_unknown_fields() {
    use scrim_core::OrderEdge;

    let base_app = || {
        let mut app = App::new();
        app.system("t::init", noop_sys);
        app.system("t::unsched", noop_sys);
        app.system("t::a", noop_sys);
        app.system("t::b", noop_sys);
        app.system("t::c", noop_sys);
        app.schedule(
            r#"
            startup = ["t::init"]
            [[tick]]
            name = "t::a"
            [[tick]]
            name = "t::b"
            [[tick]]
            name = "t::c"
            "#,
        )
        .unwrap();
        app
    };

    // Unknown `first`, unknown `then`, unscheduled registered system, empty strings.
    for (first, then) in [
        ("t::missing", "t::b"),
        ("t::a", "t::missing"),
        ("t::unsched", "t::b"),
        ("t::a", "t::unsched"),
        ("", "t::b"),
        ("t::a", ""),
    ] {
        let mut app = base_app();
        app.order_tick(first, then);
        let err = app.build(&Config::default()).unwrap_err();
        assert_eq!(err.code, "E-SCHEDULE", "({first}, {then})");
        assert!(
            err.message.contains("not in the tick schedule"),
            "({first}, {then}): {}",
            err.message
        );
    }

    // Startup-only `first` and `then` emit explicit startup-only phase hint.
    for (first, then) in [("t::init", "t::a"), ("t::a", "t::init")] {
        let mut app = base_app();
        app.order_tick(first, then);
        let err = app.build(&Config::default()).unwrap_err();
        assert_eq!(err.code, "E-SCHEDULE");
        assert!(err.message.contains("startup-only"), "{}", err.message);
    }

    // Direct self-edge rejected.
    let mut app_self = base_app();
    app_self.order_tick("t::a", "t::a");
    let err = app_self.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("before itself"), "{}", err.message);

    // Post-`ov.replace` self-edge rejected with original endpoint names.
    let app_rep_self = base_app();
    let cfg_rep_self = Config {
        overrides: Overrides {
            replace: BTreeMap::from([("t::a".into(), "t::unsched".into())]),
            order: vec![OrderEdge {
                first: "t::a".into(),
                then: "t::unsched".into(),
            }],
            ..Overrides::default()
        },
        ..Config::default()
    };
    let err = app_rep_self.build(&cfg_rep_self).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("before itself"), "{}", err.message);
    assert!(err.message.contains("t::a"), "{}", err.message);

    // Reverse-edge cycle against existing `after`.
    let mut app_rev_cyc = base_app();
    app_rev_cyc
        .schedule("[[tick]]\nname = \"t::d\"\nafter = [\"t::a\"]\n")
        .unwrap();
    app_rev_cyc.system("t::d", noop_sys);
    app_rev_cyc.order_tick("t::d", "t::a");
    let err = app_rev_cyc.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("cycle"), "{}", err.message);

    // Multi-hop cycle (a -> b -> c -> a).
    let mut app_3cyc = base_app();
    app_3cyc
        .order_tick("t::a", "t::b")
        .order_tick("t::b", "t::c")
        .order_tick("t::c", "t::a");
    let err = app_3cyc.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("cycle"), "{}", err.message);

    // `auto_schedule` conflict cycle.
    let mut app_auto_cyc = App::new();
    app_auto_cyc.component::<BodyPos>();
    app_auto_cyc
        .system("ac::base", writer_sys)
        .writes::<BodyPos>();
    app_auto_cyc
        .system("ac::auto", reader_sys)
        .reads::<BodyPos>()
        .auto_schedule();
    app_auto_cyc
        .schedule("[[tick]]\nname = \"ac::base\"\n")
        .unwrap();
    app_auto_cyc.order_tick("ac::auto", "ac::base");
    let err = app_auto_cyc.build(&Config::default()).unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("cycle"), "{}", err.message);

    // Unknown field on `[[order]]` rejected by `deny_unknown_fields`.
    let mut app_bad_toml = base_app();
    let err = app_bad_toml
        .schedule("[[order]]\nfirst = \"t::a\"\nthen = \"t::b\"\nextra = true\n")
        .map(|_| ())
        .unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("unknown field"), "{}", err.message);
}
