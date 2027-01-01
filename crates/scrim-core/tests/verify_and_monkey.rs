//! Exhaustive M2.4 integration & negative tests for `scrim-core`:
//! - Single-pass atomic `Sim` snapshots (with & without event tails), streaming
//!   `Sim::hash`, and corruption/limit rollback
//! - Structural `WorldDiff`, `World::first_diff`, `Sim::section_hashes`,
//!   `Sim::diff`, `first_difference`, and `differing_sections`
//! - Compact TOML `Script`, schema-checked `InputRecord`, and `Sim::replay`
//! - `Channel`, binary `Recording`, `Detector`/`Watching`, and `Expect`/`Expecting`
//!   (all enforcing fail on 0 samples)
//! - Built-in `Invariant`/`Checking` catalog including game-seconds `no_stall`
//!   (pause-immune) and CLI `parse_arg`
//! - Seeded `monkey` fuzzer + `ddmin` + `shorten_holds` + `pack` planted-bug shrinker

use scrim_core::glam::{IVec2, Vec2, Vec3};
use scrim_core::monkey::{self, Act, Event as MonkeyEvent, Params, Target};
use scrim_core::scrim_math::dmath;
use scrim_core::{
    App, Channel, Checking, Config, Cooldown, Ctx, DecodeLimits, Detector, Entity, Error, Expect,
    Expecting, InputRecord, Invariant, Recording, Script, Sim, Tail, Transform, Watching,
    differing_sections, first_difference, reflect, reflect_enum,
};
use serde_json::json;
use std::collections::BTreeSet;

reflect_enum! {
    /// Agent locomotion mode for enum channel & detector tests.
    pub enum Mode {
        Idle,
        Move,
        Boost,
    }
}

reflect! {
    /// Moving actor component.
    pub struct Actor {
        pub pos: Vec2 ["m"] [-10_000.0..=10_000.0] = Vec2::ZERO,
        pub vel: Vec2 ["m/s"] [-500.0..=500.0] = Vec2::ZERO,
        pub hp: f32 ["hp"] [0.0..=100.0] = 100.0,
        pub active_order: bool = false,
        pub mode: Mode = Mode::Idle,
        pub grid: IVec2 = IVec2::ZERO,
        pub label: String,
        pub cd: Cooldown,
    }
}

reflect! {
    /// Separate component to verify entity-ID joins (not dense-position joins) in detectors.
    pub struct Tag {
        pub flag: bool = false,
    }
}

reflect! {
    /// Global simulation counters and bug-planting switches.
    pub struct SimStats {
        pub score: u32 [0..=1_000_000] = 0,
        pub armed: bool = false,
        pub boost_held: u32 = 0,
        pub planted_bug: bool = false,
    }
}

reflect! {
    /// Event emitted on actor actions.
    pub struct PulseEvent {
        pub power: f32 [0.0..=1000.0] = 1.0,
    }
}

reflect! {
    /// Typed reflected command with ranged numeric fields and enum variant.
    pub struct ActionCmd {
        pub kind: Mode = Mode::Move,
        pub impulse: f32 [-50.0..=50.0] = 0.0,
        pub arm: bool = false,
    }
}

fn setup_actors(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    for i in 0..4u32 {
        let e = ctx.spawn()?;
        let x = (i as f32) * 2.0;
        ctx.insert(
            e,
            Actor {
                pos: Vec2::new(x, 1.0),
                vel: Vec2::ZERO,
                hp: 100.0,
                active_order: true,
                mode: Mode::Idle,
                grid: IVec2::new(i as i32, 0),
                label: format!("a{i}"),
                cd: Cooldown::new(0.1),
            },
        )?;
        ctx.insert(e, Transform::from_translation(Vec3::new(x, 2.0, 0.0)))?;
    }
    Ok(())
}

fn step_actors(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let steer = ctx.action("steer");
    let boost = ctx.action("boost") > 0.5;
    let delta_x = ctx.action("nudge");
    let fire_edges = ctx.pressed("fire");

    let mut stats = ctx.res_mut::<SimStats>()?;
    let mut cmd_impulse = 0.0_f32;
    let mut cmd_mode = None;
    for cmd in ctx.commands::<ActionCmd>()? {
        cmd_impulse += cmd.impulse;
        cmd_mode = Some(cmd.kind);
        if cmd.arm {
            stats.armed = true;
        }
        stats.score = stats.score.saturating_add(1);
    }

    if boost {
        stats.boost_held = stats.boost_held.saturating_add(1);
    } else {
        stats.boost_held = 0;
    }
    let trip_bug = stats.planted_bug && stats.armed && stats.boost_held >= 15;
    drop(stats);

    let mut actors = ctx.write::<Actor>()?;
    let mut tfs = ctx.write::<Transform>()?;
    for (e, mut a) in actors.iter_mut() {
        if let Some(m) = cmd_mode {
            a.mode = m;
        } else if boost {
            a.mode = Mode::Boost;
        } else if steer.abs() > 0.05 {
            a.mode = Mode::Move;
        } else {
            a.mode = Mode::Idle;
        }
        let jitter = ctx.rng().range(-0.2, 0.2);
        a.vel.x = dmath::clamp(
            steer * 5.0 + cmd_impulse * 0.1 + delta_x + jitter,
            -50.0,
            50.0,
        );
        a.vel.y = dmath::clamp(if boost { 2.0 } else { 0.5 }, -50.0, 50.0);
        a.pos.x = dmath::clamp(a.pos.x + a.vel.x * dt, -9_000.0, 9_000.0);
        a.pos.y = dmath::clamp(a.pos.y + a.vel.y * dt, -9_000.0, 9_000.0);
        if trip_bug {
            // Planted bug drops actor below the `above_floor` floor (`min = -5.0`).
            a.pos.y = -25.0;
        }
        if let Some(mut tf) = tfs.get_mut(e) {
            tf.translation.x = a.pos.x;
            tf.translation.y = a.pos.y;
        }
        ctx.derive("speed_x", e, a.vel.x.abs());
        if a.cd.advance(dt) {
            a.cd.start(0.25);
        }
    }

    for k in 0..fire_edges {
        ctx.send(PulseEvent {
            power: 10.0 + (k as f32) * 5.0,
        })?;
    }
    Ok(())
}

fn demo_app() -> App {
    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<Actor>()
        .component::<Tag>()
        .resource(SimStats::default())
        .event::<PulseEvent>()
        .opaque::<Vec<u8>>(
            "demo::blob",
            |_| vec![1, 2, 3, 4],
            |b| b.clone(),
            |b, _| Ok(b.to_vec()),
        )
        .action("fire", "Pulse button")
        .action("boost", "Boost hold button")
        .action("steer", "Horizontal steering axis")
        .action("aim_x", "Cursor X")
        .action_delta("nudge", "Delta impulse")
        .command::<ActionCmd>("Structured impulse and arm order");
    app.system("demo::init", setup_actors)
        .writes::<Actor>()
        .writes::<Transform>();
    app.system("demo::step", step_actors)
        .writes::<Actor>()
        .writes::<Transform>()
        .writes::<SimStats>()
        .emits::<PulseEvent>();
    app.schedule(
        r#"
        startup = ["demo::init"]
        [[tick]]
        name = "demo::step"
        "#,
    )
    .unwrap();
    app
}

#[test]
fn atomic_sim_snapshots_tails_pending_inputs_and_corruption_rollback() {
    let app = demo_app();
    let mut sim_a = app
        .build(&Config {
            seed: 42,
            ..Config::default()
        })
        .unwrap();
    let mut sim_b = app
        .build(&Config {
            seed: 42,
            ..Config::default()
        })
        .unwrap();

    // Attach a presentation EventCursor ONLY to `sim_a` so `sim_a.snapshot()` carries
    // an unhashed presentation tail (`SCRSNPT2`), while `sim_b.snapshot()` does not (`SCRSNAP2`).
    let mut cursor_a = sim_a
        .event_cursor::<PulseEvent>(Tail::Seconds(5.0))
        .unwrap();

    for t in 0..30u64 {
        if t % 5 == 0 {
            sim_a.input("fire", 1.0).unwrap();
            sim_a.input("fire", 0.0).unwrap();
            sim_b.input("fire", 1.0).unwrap();
            sim_b.input("fire", 0.0).unwrap();
        }
        if t == 12 {
            sim_a.input("steer", 0.6).unwrap();
            sim_b.input("steer", 0.6).unwrap();
            sim_a
                .command(ActionCmd {
                    kind: Mode::Boost,
                    impulse: 12.5,
                    arm: true,
                })
                .unwrap();
            sim_b
                .command(ActionCmd {
                    kind: Mode::Boost,
                    impulse: 12.5,
                    arm: true,
                })
                .unwrap();
        }
        sim_a.step().unwrap();
        sim_b.step().unwrap();
    }

    // Queue pending live inputs AND a pending command right before taking the snapshot!
    for s in [&mut sim_a, &mut sim_b] {
        s.input("fire", 1.0).unwrap();
        s.input("fire", 0.0).unwrap();
        s.input_add("nudge", 2.5).unwrap();
        s.command(ActionCmd {
            kind: Mode::Move,
            impulse: -7.0,
            arm: false,
        })
        .unwrap();
    }

    assert_eq!(sim_a.hash().unwrap(), sim_b.hash().unwrap());
    let snap_with_tail = sim_a.try_snapshot().unwrap();
    let snap_plain = sim_b.try_snapshot().unwrap();
    assert!(snap_with_tail.starts_with(b"SCRSNPT2"));
    assert!(snap_plain.starts_with(b"SCRSNAP2"));

    // Advance `sim_a` and `sim_b` 40 ticks into the future as ground truth.
    sim_a.steps(40).unwrap();
    sim_b.steps(40).unwrap();
    let truth_hash = sim_a.hash().unwrap();
    assert_eq!(truth_hash, sim_b.hash().unwrap());

    // Restore BOTH snapshots into a diverged fresh sim (different seed!) and step 40 ticks:
    // both MUST reproduce `truth_hash` bit-for-bit!
    let mut restored_tail = app
        .build(&Config {
            seed: 999,
            ..Config::default()
        })
        .unwrap();
    restored_tail.steps(5).unwrap();
    restored_tail.restore(&snap_with_tail).unwrap();
    assert_eq!(restored_tail.restores(), 1);
    assert_eq!(restored_tail.seed(), 42);
    assert_eq!(restored_tail.tick(), 30);
    restored_tail.steps(40).unwrap();
    assert_eq!(restored_tail.hash().unwrap(), truth_hash);

    let mut restored_plain = app
        .build(&Config {
            seed: 777,
            ..Config::default()
        })
        .unwrap();
    restored_plain.restore(&snap_plain).unwrap();
    restored_plain.steps(40).unwrap();
    assert_eq!(restored_plain.hash().unwrap(), truth_hash);

    // Restoring onto `sim_a` rotates the event timeline so existing `cursor_a` sees `restored == true`.
    sim_a.restore(&snap_with_tail).unwrap();
    let _ = sim_a.events_since(&mut cursor_a).unwrap();
    assert!(cursor_a.restored);

    // Atomicity under every corruption class: `sim_a` MUST remain 100% untouched on error!
    let pre_hash = sim_a.hash().unwrap();
    let pre_tick = sim_a.tick();
    let pre_restores = sim_a.restores();
    let pre_log_len = sim_a.input_log().len();
    let pre_cmd_len = sim_a.command_log().len();

    // 1. Bad magic
    assert_eq!(sim_a.restore(b"BADMAGIC").unwrap_err().code, "E-SNAPSHOT");
    // 2. Truncation
    assert_eq!(
        sim_a
            .restore(&snap_plain[..snap_plain.len() - 5])
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    // 3. Trailing bytes
    let mut trailing = snap_plain.clone();
    trailing.push(0xAA);
    assert_eq!(sim_a.restore(&trailing).unwrap_err().code, "E-SNAPSHOT");
    // 4. Tight DecodeLimits
    let tiny = DecodeLimits {
        max_depth: 128,
        max_alloc_bytes: 8,
        max_zero_byte_items: 8,
    };
    assert_eq!(
        sim_a
            .restore_with_limits(&snap_plain, tiny)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    // 5. Corrupted tail bytes in SCRSNPT2 must NOT mutate world or state!
    let mut bad_tail = snap_with_tail.clone();
    *bad_tail.last_mut().unwrap() ^= 0xFF;
    assert_eq!(sim_a.restore(&bad_tail).unwrap_err().code, "E-SNAPSHOT");
    // 6. Mismatched tick_hz rejected!
    let mut app_120 = demo_app();
    app_120.tick_hz = 120;
    let mut sim_120 = app_120.build(&Config::default()).unwrap();
    assert_eq!(sim_120.restore(&snap_plain).unwrap_err().code, "E-SNAPSHOT");
    // 7. All-zero Xoshiro256** RNG state rejected!
    let mut zero_rng = snap_plain.clone();
    // Header: 8 (magic) + 8 (tick) + 8 (seed) + 8 (run_counter) + 4 (tick_hz)
    // + 8 (history_digest) + 4 (states_len) + 4 (len "demo::step") + 10 ("demo::step") = 62 -> next 32 bytes are RNG state!
    for b in &mut zero_rng[62..94] {
        *b = 0;
    }
    let rng_err = sim_a.restore(&zero_rng).unwrap_err();
    assert_eq!(rng_err.code, "E-SNAPSHOT");
    assert!(
        rng_err.message.contains("all-zero"),
        "expected all-zero RNG error, got: {}",
        rng_err.message
    );

    // Verify zero state corruption after all 7 rejected restores!
    assert_eq!(sim_a.hash().unwrap(), pre_hash);
    assert_eq!(sim_a.tick(), pre_tick);
    assert_eq!(sim_a.restores(), pre_restores);
    assert_eq!(sim_a.input_log().len(), pre_log_len);
    assert_eq!(sim_a.command_log().len(), pre_cmd_len);
}

#[test]
fn diff_section_hashes_and_first_difference_pinpoint_every_divergence() {
    // JSON `first_difference`
    let ja = json!({ "stats": { "score": 10, "arr": [1, 2] } });
    let mut jb = ja.clone();
    assert!(first_difference(&ja, &jb).is_none());
    jb["stats"]["arr"][1] = json!(9);
    assert_eq!(first_difference(&ja, &jb).unwrap()["path"], "stats.arr[1]");
    jb["stats"]["arr"] = json!([1, 2, 3]);
    assert_eq!(first_difference(&ja, &jb).unwrap()["path"], "stats.arr.len");

    let app = demo_app();
    let mut a = app
        .build(&Config {
            seed: 5,
            ..Config::default()
        })
        .unwrap();
    let mut b = app
        .build(&Config {
            seed: 5,
            ..Config::default()
        })
        .unwrap();
    a.steps(3).unwrap();
    b.steps(3).unwrap();
    assert!(a.diff(&b).unwrap().is_none());

    // 1. Resource field diff
    b.set("sim_stats.score", &json!(77)).unwrap();
    let d = a.diff(&b).unwrap().unwrap();
    assert_eq!(d["first"]["path"], "sim_stats.score");
    assert!(
        d["sections"]
            .as_array()
            .unwrap()
            .contains(&json!("store:sim_stats"))
    );

    // 2. Opaque store diff
    b.set("sim_stats.score", &json!(0)).unwrap();
    *b.world.opaque_mut::<Vec<u8>>() = vec![9, 9, 9];
    let d_op = a.diff(&b).unwrap().unwrap();
    assert_eq!(d_op["first"]["path"], "opaque.demo::blob.hash");

    // 3. Pending command one-sided section diff must also populate `first` (P1-3)!
    *b.world.opaque_mut::<Vec<u8>>() = vec![1, 2, 3, 4];
    b.command(ActionCmd {
        kind: Mode::Move,
        impulse: 1.0,
        arm: false,
    })
    .unwrap();
    let d_cmd = a.diff(&b).unwrap().unwrap();
    assert!(
        d_cmd["sections"]
            .as_array()
            .unwrap()
            .contains(&json!("pending_commands"))
    );
    assert_eq!(d_cmd["first"]["path"], "pending_commands.len");

    // 4. `differing_sections` compares recorded section hashes and rejects malformed/duplicate JSON.
    let sec_a = a.section_hashes().unwrap();
    let sec_b_val = json!(b.section_hashes().unwrap());
    let diffs = differing_sections(&sec_a, &sec_b_val).unwrap();
    assert_eq!(diffs, vec!["pending_commands".to_string()]);
    assert!(differing_sections(&sec_a, &json!({"bad": 1})).is_err());
    assert!(
        differing_sections(&sec_a, &json!([["clock", "0000"], ["clock", "1111"]])).is_err(),
        "duplicate section names must be rejected"
    );

    // 5. `state_json` includes tick, seed, actions, entities, and nested `stores`.
    let sj = a.state_json().unwrap();
    assert_eq!(sj["tick"], 3);
    assert_eq!(sj["seed"], 5);
    assert_eq!(sj["entities"], 4);
    assert!(sj["stores"]["actor"].is_object());
}

#[test]
fn input_scripts_recording_and_replay_parity() {
    #[derive(serde::Deserialize)]
    struct Holder {
        input: Script,
    }

    let ok_toml = r#"
        input = [
            { tick = 10, command = "action_cmd", data = { kind = "Boost", impulse = 5.0, arm = true } },
            { tick = 2, set = { steer = 0.75 }, press = "fire", hold = 2 },
            { tick = 6, press = ["fire", "boost"], hold = 3 },
            { tick = 20, action = "steer", value = 0.0 },
        ]
    "#;
    let parsed: Holder = toml::from_str(ok_toml).unwrap();
    assert_eq!(parsed.input.commands.len(), 1);
    assert!(parsed.input.inputs.len() >= 8);

    // Negative script checks: overlapping holds, hold=0, duplicate press in one line, mixed command+press, overflow!
    for bad in [
        "input = [{ tick = 5, press = \"fire\" }, { tick = 3, press = \"fire\", hold = 2 }]",
        "input = [{ tick = 1, press = [\"fire\", \"fire\"], hold = 1 }]",
        "input = [{ tick = 1, press = \"fire\", hold = 0 }]",
        "input = [{ tick = 1, command = \"action_cmd\", press = \"fire\" }]",
        "input = [{ tick = 1, data = { arm = true } }]",
        "input = [{ tick = 1 }]",
        "input = [{ tick = 1, action = \"fire\" }]",
    ] {
        assert!(
            toml::from_str::<Holder>(bad).is_err(),
            "expected err: {bad}"
        );
    }
    assert!(
        serde_json::from_str::<Script>(
            r#"[{"tick": 18446744073709551615, "press": "fire", "hold": 1}]"#
        )
        .is_err(),
        "u64::MAX + 1 hold must fail with overflow"
    );

    // Live run -> `Sim::record()` -> JSON serialize -> `InputRecord::parse()` -> `Sim::replay()` == bit-exact!
    let app = demo_app();
    let mut live = app
        .build(&Config {
            seed: 1337,
            ..Config::default()
        })
        .unwrap();
    for t in 0..50u64 {
        if t == 5 {
            live.input("steer", -0.8).unwrap();
        }
        if t == 10 {
            live.input("boost", 1.0).unwrap();
            live.command(ActionCmd {
                kind: Mode::Boost,
                impulse: 15.0,
                arm: true,
            })
            .unwrap();
        }
        if t == 25 {
            live.input("boost", 0.0).unwrap();
            live.input("fire", 1.0).unwrap();
            live.input("fire", 0.0).unwrap();
        }
        live.step().unwrap();
    }

    let rec = live.record();
    let rec_text = serde_json::to_string(&rec).unwrap();
    let rec_parsed = InputRecord::parse(&rec_text).unwrap();
    let replayed = Sim::replay(&app, &rec_parsed, Vec::new(), 50).unwrap();
    assert_eq!(live.hash().unwrap(), replayed.hash().unwrap());
    assert!(live.diff(&replayed).unwrap().is_none());

    // Schema / seed / tick_hz mismatch checks!
    let mut bad_seed = rec_parsed.clone();
    bad_seed.seed = 9999;
    assert!(bad_seed.check(&replayed).is_err());

    let mut bad_hz = rec_parsed.clone();
    bad_hz.tick_hz = 120;
    assert!(bad_hz.check(&replayed).is_err());

    let mut bad_schema = rec_parsed.clone();
    bad_schema.schema = "0000000000000000".into();
    assert!(bad_schema.check(&replayed).is_err());

    assert!(InputRecord::parse(r#"{"schema":"ZZZZ","seed":1,"tick_hz":60,"entries":[]}"#).is_err());
    assert!(
        InputRecord::parse(r#"{"schema":"0123456789abcdef","seed":1,"tick_hz":0,"entries":[]}"#)
            .is_err()
    );
}

#[test]
fn flight_recorder_detectors_expects_and_invariants_including_pause_safe_no_stall() {
    let app = demo_app();
    let mut sim = app
        .build(&Config {
            seed: 7,
            ..Config::default()
        })
        .unwrap();

    // Schema validation before tick 0: non-numeric field, missing vector index, OOB index rejected!
    assert!(Channel::resolve(&sim.world, "actor[*].label").is_err());
    assert!(Channel::resolve(&sim.world, "actor[*].pos").is_err());
    assert!(Channel::resolve(&sim.world, "actor[*].pos[5]").is_err());
    assert!(Channel::resolve(&sim.world, "actor[*].missing").is_err());
    assert!(Channel::resolve(&sim.world, "derived.").is_err());
    // Valid channels: scalar, vector element, enum, IVec2 element, derived!
    assert!(Channel::resolve(&sim.world, "actor[*].pos[1]").is_ok());
    assert!(Channel::resolve(&sim.world, "actor[*].mode").is_ok());
    assert!(Channel::resolve(&sim.world, "actor[*].grid[0]").is_ok());
    assert!(Channel::resolve(&sim.world, "derived.speed_x").is_ok());

    // Attach `Tag` ONLY to entity 2 (proving multi-term detector joins by Entity ID, not dense index 0!).
    let e2 = Entity::new(2, 0);
    sim.world.insert(e2, Tag { flag: true });

    let mut rec = Recording::new(
        &[
            "actor[*].pos[1]".into(),
            "actor[0].pos".into(),
            "derived.speed_x".into(),
        ],
        1,
    );
    rec.resolve(&sim.world).unwrap();

    // Detectors:
    // 1) Multi-term entity join (`actor[*].mode == Boost and tag[*].flag == 1`)
    let mut det_join = Watching::new(
        Detector {
            name: "boosted_tagged".into(),
            when: "actor[*].mode == Boost and tag[*].flag == 1".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // 2) Multi-event tick check (2 pulses on same tick: 10.0 and 15.0 -> `power > 12` hits 2nd event!)
    let mut det_ev = Watching::new(
        Detector {
            name: "big_pulse".into(),
            when: "pulse_event.power > 12".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // 3) Unreported derived channel MUST fail on 0 samples!
    let mut det_zero = Watching::new(
        Detector {
            name: "ghost_derived".into(),
            when: "derived.never_emitted > 0".into(),
            budget: 10,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // Invalid detector literals rejected up front!
    assert!(
        Watching::new(
            Detector {
                name: "bad_nan".into(),
                when: "actor[*].hp == NaN".into(),
                budget: 0,
                from_tick: 0,
            },
            &sim,
        )
        .is_err()
    );
    assert!(
        Watching::new(
            Detector {
                name: "bad_enum".into(),
                when: "actor[*].mode == Flying".into(),
                budget: 0,
                from_tick: 0,
            },
            &sim,
        )
        .is_err()
    );

    // Expects: `max`, `at` (game seconds), and validation errors!
    let mut exp_max = Expecting::new(
        Expect {
            channel: "actor[*].pos[1]".into(),
            stat: "max".into(),
            at: None,
            below: Some(100.0),
            above: Some(1.0),
            from_tick: 1,
            name: Some("y_peak".into()),
        },
        &sim,
    )
    .unwrap();
    let mut exp_at = Expecting::new(
        Expect {
            channel: "sim_stats.score".into(),
            stat: "at".into(),
            at: Some(0.1),
            below: Some(5.0),
            above: Some(0.0),
            from_tick: 1,
            name: None,
        },
        &sim,
    )
    .unwrap();
    assert!(
        Expecting::new(
            Expect {
                channel: "sim_stats.score".into(),
                stat: "max".into(),
                at: None,
                below: Some(1.0),
                above: Some(5.0), // inverted!
                from_tick: 0,
                name: None,
            },
            &sim,
        )
        .is_err()
    );

    // Built-in invariants via both struct and CLI `parse_arg`:
    let mut inv_nan = Checking::new(Invariant::parse_arg("no_nan").unwrap(), &sim).unwrap();
    let mut inv_floor = Checking::new(
        Invariant::parse_arg("above_floor:path=actor[*].pos[1],min=0.0").unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_nonneg = Checking::new(
        Invariant::parse_arg("non_negative:paths=actor[*].hp;sim_stats.score").unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_bounds = Checking::new(
        Invariant::parse_arg("in_bounds:path=actor[*].pos[0],min=-100,max=100").unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_ents = Checking::new(
        Invariant::parse_arg("bounded_entities:path=actor,max=10,leak=0").unwrap(),
        &sim,
    )
    .unwrap();
    // `no_stall` with 0.25 game seconds threshold (indexed element path `transform[*].translation[1]`
    // AND whole vector path `actor[*].pos`!).
    let mut inv_stall = Checking::new(
        Invariant::parse_arg(
            "no_stall:when=actor[*].active_order,path=actor[*].pos,seconds=0.25,moved=0.01",
        )
        .unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_stall_elem = Checking::new(
        Invariant::parse_arg(
            "no_stall:when=actor[*].active_order,path=transform[*].translation[1],seconds=0.25,moved=0.01",
        )
        .unwrap(),
        &sim,
    )
    .unwrap();

    // Pause for 60 ticks (1.0 wall-clock second, 0.0 game seconds): `no_stall` MUST NOT fire!
    sim.set("time.paused", &json!(true)).unwrap();
    for _ in 0..60 {
        sim.step().unwrap();
        assert!(!inv_stall.check(&sim).unwrap());
        assert!(!inv_stall_elem.check(&sim).unwrap());
    }
    sim.set("time.paused", &json!(false)).unwrap();

    // Run 15 active ticks (0.25s game time): actors move upward (+0.5 m/s) so `no_stall` stays clean!
    for t in 0..15u64 {
        if t == 5 {
            // Double-click `fire` in one tick -> emits two PulseEvents (power 10.0 and 15.0)!
            sim.input("fire", 1.0).unwrap();
            sim.input("fire", 0.0).unwrap();
            sim.input("fire", 1.0).unwrap();
            sim.input("fire", 0.0).unwrap();
        }
        if t == 8 {
            sim.input("boost", 1.0).unwrap();
        }
        if t == 10 {
            sim.input("boost", 0.0).unwrap();
        }
        sim.step().unwrap();
        rec.capture(&sim).unwrap();
        det_join.check(&sim).unwrap();
        det_ev.check(&sim).unwrap();
        det_zero.check(&sim).unwrap();
        exp_max.check(&sim).unwrap();
        exp_at.check(&sim).unwrap();
        inv_nan.check(&sim).unwrap();
        inv_floor.check(&sim).unwrap();
        inv_nonneg.check(&sim).unwrap();
        inv_bounds.check(&sim).unwrap();
        inv_ents.check(&sim).unwrap();
        inv_stall.check(&sim).unwrap();
        inv_stall_elem.check(&sim).unwrap();
    }

    // Verify detector hits and fail-on-0-samples!
    assert_eq!(det_join.violations, 2); // ticks where boost was active on tagged entity 2
    assert_eq!(det_join.first.as_ref().unwrap()["entity"], 2);
    assert!(!det_join.pass());
    assert_eq!(det_ev.violations, 1); // caught 2nd event (power 15.0 > 12.0)!
    assert_eq!(det_zero.samples, 0);
    assert!(!det_zero.pass()); // 0 samples MUST fail!
    assert!(
        det_zero.report()["why"]
            .as_str()
            .unwrap()
            .contains("never_emitted")
    );

    // Verify expects and invariants!
    assert!(exp_max.report().1["pass"] == true);
    assert!(exp_at.report().1["pass"] == true);
    assert!(inv_nan.pass());
    assert!(inv_floor.pass());
    assert!(inv_nonneg.pass());
    assert!(inv_bounds.pass());
    assert!(inv_ents.pass());
    assert!(inv_stall.pass());
    assert!(inv_stall_elem.pass());

    // Now test actual `no_stall` detection by creating a stationary actor on a fresh sim!
    let mut app_s = App::new();
    app_s.tick_hz = 60;
    app_s.component::<Actor>();
    fn noop(_: &mut Ctx<'_>) -> Result<(), Error> {
        Ok(())
    }
    app_s.system("s::noop", noop);
    app_s.schedule("[[tick]]\nname = \"s::noop\"").unwrap();
    let mut sim_s = app_s.build(&Config::default()).unwrap();
    let stuck = sim_s.world.spawn();
    sim_s.world.insert(
        stuck,
        Actor {
            pos: Vec2::new(3.0, 4.0),
            active_order: true,
            ..Actor::default()
        },
    );
    let mut stall_chk = Checking::new(
        Invariant::parse_arg(
            "no_stall:when=actor[*].active_order,path=actor[*].pos,seconds=0.2,moved=0.05",
        )
        .unwrap(),
        &sim_s,
    )
    .unwrap();
    for _ in 0..20 {
        sim_s.step().unwrap();
        stall_chk.check(&sim_s).unwrap();
    }
    assert!(stall_chk.violations > 0);
    assert!(!stall_chk.pass());

    // Verify `Recording` binary round-trip + stats + security limits!
    let rec_bytes = rec.to_bytes();
    let rec2 = Recording::from_bytes(&rec_bytes).unwrap();
    assert_eq!(rec.channels, rec2.channels);
    assert_eq!(rec.ticks, rec2.ticks);
    assert_eq!(rec2.stats("actor[*].pos[1]").unwrap()["samples"], 60);
    assert!(rec2.series("actor[*].pos[1]", Some(0)).unwrap().is_array());
    // Reject bad format, trailing byte, and forged tick count!
    assert!(
        Recording::from_bytes(
            b"{\"format\":\"wrong\",\"channels\":[],\"from_tick\":0,\"ticks\":0}\n"
        )
        .is_err()
    );
    let mut trail_rec = rec_bytes.clone();
    trail_rec.push(0);
    assert!(Recording::from_bytes(&trail_rec).is_err());
    assert!(
        Recording::from_bytes(
            b"{\"format\":\"scrim-record 1\",\"channels\":[\"a\"],\"from_tick\":0,\"ticks\":999999999}\n"
        )
        .is_err()
    );

    // Invalid invariant configs rejected cleanly!
    assert!(Checking::new(Invariant::parse_arg("unknown_kind").unwrap(), &sim).is_err());
    assert!(Checking::new(Invariant::parse_arg("no_nan:every=0").unwrap(), &sim).is_err());
    assert!(
        Checking::new(
            Invariant::parse_arg("in_bounds:path=actor[*].hp,min=10,max=5").unwrap(),
            &sim,
        )
        .is_err()
    );
    assert!(
        Checking::new(
            Invariant::parse_arg("above_floor:path=derived.speed_x,min=0").unwrap(),
            &sim,
        )
        .is_err()
    );
}

#[test]
fn monkey_fuzzer_ddmin_and_hold_shrinker_minimize_planted_bug() {
    let app = demo_app();
    let desc = app.describe(&Default::default()).unwrap();
    let mut targets = vec![
        Target::Button("fire".into()),
        Target::Button("boost".into()),
        Target::Axis {
            action: "steer".into(),
            lo: -1.0,
            hi: 1.0,
        },
        Target::Cursor("aim_x".into()),
        Target::Delta {
            action: "nudge".into(),
            lo: -2.0,
            hi: 2.0,
        },
    ];
    targets.extend(monkey::targets_from_commands(
        desc["commands"].as_array().unwrap(),
        &BTreeSet::new(),
    ));

    // 1. Seeded generation determinism + TOML `Script` validity (zero overlapping holds!).
    let params = Params {
        ticks: 600,
        tick_hz: 60,
        rate: 8.0,
        burst: 0.15,
    };
    let generated = monkey::generate(&targets, 42, &params);
    assert_eq!(generated, monkey::generate(&targets, 42, &params));
    assert_ne!(generated, monkey::generate(&targets, 43, &params));
    assert!(generated.len() > 30);

    let toml_text = format!(
        "input = {}",
        toml::Value::Array(monkey::to_toml(&generated).unwrap())
    );
    #[derive(serde::Deserialize)]
    struct ScriptDoc {
        #[allow(dead_code)]
        input: Script,
    }
    toml::from_str::<ScriptDoc>(&toml_text).expect("monkey output must parse as valid Script");

    // 2. Planted-bug shrinker proof:
    // Combine a noisy monkey sequence with the bug trigger (`arm` command + 35-tick `boost` hold).
    let mut failing = monkey::generate(
        &targets,
        42,
        &Params {
            ticks: 500,
            tick_hz: 60,
            rate: 12.0,
            burst: 0.15,
        },
    );
    // Ensure our planted trigger occurs cleanly after any existing boost holds.
    failing.retain(|e| !matches!(&e.act, Act::Press { action, .. } if action == "boost"));
    failing.push(MonkeyEvent {
        tick: 120,
        act: Act::Command {
            name: "action_cmd".into(),
            data: json!({ "kind": "Boost", "impulse": 0.0, "arm": true }),
        },
    });
    failing.push(MonkeyEvent {
        tick: 130,
        act: Act::Press {
            action: "boost".into(),
            hold: 35,
        },
    });
    failing.sort_by_key(|e| e.tick);
    assert!(failing.len() > 20, "got {} events", failing.len());

    let horizon = 220u64;
    let mut triggers_bug = |events: &[MonkeyEvent]| -> bool {
        let script = monkey::expand(events);
        let cfg = Config {
            seed: 7,
            sets: vec![("sim_stats.planted_bug".into(), json!(true))],
            inputs: script.inputs,
            commands: script.commands,
            ..Config::default()
        };
        let Ok(mut sim) = app.build(&cfg) else {
            return false;
        };
        let Ok(mut floor) = Checking::new(
            Invariant::parse_arg("above_floor:path=actor[*].pos[1],min=-5.0").unwrap(),
            &sim,
        ) else {
            return false;
        };
        for _ in 0..horizon {
            if sim.step().is_err() {
                return false;
            }
            if floor.check(&sim).unwrap_or(false) {
                return true;
            }
        }
        false
    };

    assert!(triggers_bug(&failing), "initial run must hit planted bug");

    let t0 = std::time::Instant::now();
    let mut budget = 300usize;
    let shrunk = monkey::ddmin(failing, &mut budget, &mut triggers_bug);
    let shortened = monkey::shorten_holds(shrunk, &mut budget, &mut triggers_bug);
    let packed = monkey::pack(&shortened);
    let elapsed_ms = t0.elapsed().as_millis();

    assert!(
        shortened.len() <= 2,
        "ddmin must isolate the 2 causal events (arm + boost), got {shortened:?}"
    );
    let boost_hold = shortened
        .iter()
        .find_map(|e| match &e.act {
            Act::Press { action, hold } if action == "boost" => Some(*hold),
            _ => None,
        })
        .expect("boost hold preserved");
    assert_eq!(
        boost_hold, 15,
        "binary-search hold shrinker must find exact minimal hold (15 ticks)"
    );
    assert!(
        triggers_bug(&packed),
        "packed minimal reproducer must still trigger the planted bug"
    );
    assert!(
        elapsed_ms < 5_000,
        "shrinking must stay fast (< 5s even under debug/CI), took {elapsed_ms} ms"
    );
}

// ============================================================================
// Adversarial Pass 1 Regression Tests (P0-1..P0-3, P1-1..P1-10, P2s)
// ============================================================================

#[test]
fn regression_p0_1_p0_2_p0_3_snapshot_bounds_future_ticks_and_seed_hash() {
    let app = demo_app();

    // P0-3: Distinct seeds on otherwise identical simulations (even at tick 0 with empty schedule!)
    // MUST produce distinct `Sim::hash()` digests!
    let empty_app = App::new();
    let s1 = empty_app
        .build(&Config {
            seed: 1,
            ..Config::default()
        })
        .unwrap();
    let s2 = empty_app
        .build(&Config {
            seed: 2,
            ..Config::default()
        })
        .unwrap();
    assert_ne!(
        s1.hash().unwrap(),
        s2.hash().unwrap(),
        "Sim::hash() must include seed even when no system has drawn RNG"
    );

    // P0-1: Snapshot with forged huge `action_count`, `edge_count`, `now_count`, `pending_cmds`,
    // and oversized pending command payload must fail under `DecodeLimits` cleanly without OOM.
    let mut sim = app.build(&Config::default()).unwrap();
    sim.steps(3).unwrap();
    sim.input("fire", 1.0).unwrap();
    sim.input("fire", 0.0).unwrap();
    sim.command(ActionCmd {
        kind: Mode::Boost,
        impulse: 5.0,
        arm: true,
    })
    .unwrap();
    let good_snap = sim.try_snapshot().unwrap();
    let pre_hash = sim.hash().unwrap();

    // Tight alloc budget smaller than decoded pending command JSON/bytes overhead must reject!
    let tight = DecodeLimits {
        max_depth: 128,
        max_alloc_bytes: 256,
        max_zero_byte_items: 64,
    };
    assert_eq!(
        sim.restore_with_limits(&good_snap, tight).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(sim.hash().unwrap(), pre_hash);

    // P0-2: Snapshot with forged future `sent` tick on a pending command (> sim.tick) must be rejected!
    // After 3 steps (`0, 1, 2`), `pulse_event` has `floor == 2` while the pending `action_cmd`
    // has `sent == 3`. Patching header tick (`SCRSNAP2` + bytes 8..16) to `2` keeps event
    // floors valid (`2 <= 2`) so `CommandState::decode_pending` itself catches `sent > tick`!
    let mut forged_cmd_tick = good_snap.clone();
    forged_cmd_tick[8..16].copy_from_slice(&2u64.to_le_bytes());
    let err_cmd = sim.restore(&forged_cmd_tick).unwrap_err();
    assert_eq!(err_cmd.code, "E-SNAPSHOT");
    assert!(
        err_cmd
            .message
            .contains("has sent tick 3 beyond snapshot tick 2"),
        "expected pending-command sent>tick error, got: {}",
        err_cmd.message
    );
    assert_eq!(sim.hash().unwrap(), pre_hash);

    // Patching header tick to `0` fails earlier on `pulse_event` floor (`2 > 0`).
    let mut forged_event_floor = good_snap.clone();
    forged_event_floor[8..16].copy_from_slice(&0u64.to_le_bytes());
    let err_floor = sim.restore(&forged_event_floor).unwrap_err();
    assert_eq!(err_floor.code, "E-SNAPSHOT");
    assert!(
        err_floor.message.contains("beyond snapshot tick 0"),
        "expected event-floor beyond snapshot tick error, got: {}",
        err_floor.message
    );
    assert_eq!(sim.hash().unwrap(), pre_hash);

    // Also test future event tick directly (world with an event at tick 4, snapshot header forged to tick 1)
    let mut ev_sim = app.build(&Config::default()).unwrap();
    let _cur = ev_sim
        .event_cursor::<PulseEvent>(Tail::Seconds(5.0))
        .unwrap();
    for _ in 0..5 {
        ev_sim.input("fire", 1.0).unwrap();
        ev_sim.input("fire", 0.0).unwrap();
        ev_sim.step().unwrap();
    }
    let tailed = ev_sim.try_snapshot().unwrap();
    assert!(tailed.starts_with(b"SCRSNPT2"));
    let mut forged_tail = tailed.clone();
    // Wrapper: 8 (SCRSNPT2) + 8 (state_len) + 8 (SCRSNAP2) = 24 -> bytes 24..32 are `tick`!
    forged_tail[24..32].copy_from_slice(&1u64.to_le_bytes());
    let pre_ev_hash = ev_sim.hash().unwrap();
    let err_tail_tick = ev_sim.restore(&forged_tail).unwrap_err();
    assert_eq!(err_tail_tick.code, "E-SNAPSHOT");
    assert!(
        err_tail_tick.message.contains("beyond snapshot tick 1"),
        "expected tailed event beyond snapshot tick error, got: {}",
        err_tail_tick.message
    );
    assert_eq!(ev_sim.hash().unwrap(), pre_ev_hash);
}

#[test]
fn regression_p1_1_monkey_to_toml_option_null_and_error_cases() {
    // 1. `Option<T> = None` (JSON null object property) strips cleanly while preserving sibling fields!
    let evs = vec![MonkeyEvent {
        tick: 4,
        act: Act::Command {
            name: "opt_cmd".into(),
            data: json!({
                "opt_val": null,
                "kept": 42,
                "nested": { "a": "ok", "b": null }
            }),
        },
    }];
    let rows = monkey::to_toml(&evs).unwrap();
    assert_eq!(rows.len(), 1);
    let data = rows[0].get("data").unwrap().as_table().unwrap();
    assert!(!data.contains_key("opt_val"));
    assert_eq!(data.get("kept").unwrap().as_integer(), Some(42));
    let nested = data.get("nested").unwrap().as_table().unwrap();
    assert_eq!(nested.get("a").unwrap().as_str(), Some("ok"));
    assert!(!nested.contains_key("b"));

    // 2. Tick > i64::MAX rejected instead of silently clamping to i64::MAX!
    let bad_tick = vec![MonkeyEvent {
        tick: (i64::MAX as u64) + 1,
        act: Act::Press {
            action: "fire".into(),
            hold: 1,
        },
    }];
    assert_eq!(monkey::to_toml(&bad_tick).unwrap_err().code, "E-PATH");

    // 3. `tick + hold > i64::MAX` rejected!
    let bad_end = vec![MonkeyEvent {
        tick: i64::MAX as u64,
        act: Act::Set {
            action: "steer".into(),
            value: 0.5,
            hold: Some(5),
        },
    }];
    assert_eq!(monkey::to_toml(&bad_end).unwrap_err().code, "E-PATH");

    // 4. Non-finite `Set.value`, `null` inside JSON array, and `u64 > i64::MAX` rejected!
    let bad_nan = vec![MonkeyEvent {
        tick: 1,
        act: Act::Set {
            action: "steer".into(),
            value: f32::NAN,
            hold: None,
        },
    }];
    assert_eq!(monkey::to_toml(&bad_nan).unwrap_err().code, "E-PATH");

    let bad_arr_null = vec![MonkeyEvent {
        tick: 1,
        act: Act::Command {
            name: "c".into(),
            data: json!({ "xs": [1, null, 2] }),
        },
    }];
    assert_eq!(monkey::to_toml(&bad_arr_null).unwrap_err().code, "E-PATH");

    let bad_u64 = vec![MonkeyEvent {
        tick: 1,
        act: Act::Command {
            name: "c".into(),
            data: json!({ "big": u64::MAX }),
        },
    }];
    assert_eq!(monkey::to_toml(&bad_u64).unwrap_err().code, "E-PATH");
}

#[test]
fn regression_p1_2_p1_3_p2_6_diff_section_collisions_complete_first_and_generation_diff() {
    reflect! {
        pub struct Clock {
            pub val: u32 = 0,
        }
    }
    reflect! {
        pub struct Tick {
            pub val: u32 = 0,
        }
    }

    let mut app = App::new();
    app.resource(Clock::default())
        .resource(Tick::default())
        .component::<Actor>()
        .action("fire", "fire")
        .command::<ActionCmd>("cmd");

    let a = app.build(&Config::default()).unwrap();
    let mut b = app.build(&Config::default()).unwrap();

    // P1-2: Store named `clock` and store named `tick` must NOT collide in `section_hashes` or `state_json`!
    let secs = a.section_hashes().unwrap();
    let sec_names: Vec<&str> = secs.iter().map(|(n, _)| n.as_str()).collect();
    assert!(sec_names.contains(&"clock"));
    assert!(sec_names.contains(&"store:clock"));
    assert!(sec_names.contains(&"store:tick"));
    let sj = a.state_json().unwrap();
    assert_eq!(sj["tick"], 0);
    assert_eq!(sj["stores"]["tick"]["val"], 0);

    // P1-3: `pending_edges` divergence must populate non-null `first`!
    b.input("fire", 1.0).unwrap();
    b.input("fire", 0.0).unwrap(); // action level back to 0.0, but `pending_edges` differs!
    let d_edge = a.diff(&b).unwrap().unwrap();
    assert!(
        d_edge["first"].is_object(),
        "first must not be null: {d_edge}"
    );
    assert!(
        d_edge["first"]["path"]
            .as_str()
            .unwrap()
            .starts_with("pending_edges")
    );

    // P1-3: Same-length `pending_commands` with differing payload must populate non-null `first`!
    let mut c = app.build(&Config::default()).unwrap();
    let mut d = app.build(&Config::default()).unwrap();
    c.command(ActionCmd {
        kind: Mode::Move,
        impulse: 1.0,
        arm: false,
    })
    .unwrap();
    d.command(ActionCmd {
        kind: Mode::Move,
        impulse: 9.0,
        arm: false,
    })
    .unwrap();
    let d_cmd = c.diff(&d).unwrap().unwrap();
    assert_eq!(d_cmd["first"]["path"], "pending_commands[0].data.impulse");

    // P2 #6: Same entity index with different generation reports `<store>.entities` (not `.stamp`)!
    let mut w1 = app.build(&Config::default()).unwrap();
    let mut w2 = app.build(&Config::default()).unwrap();
    let e1 = w1.world.spawn();
    w1.world.insert(e1, Actor::default());
    let tmp = w2.world.spawn();
    w2.world.despawn(tmp);
    let e2 = w2.world.spawn(); // same index 0, generation 1!
    assert_eq!(e1.index, e2.index);
    assert_ne!(e1.generation, e2.generation);
    w2.world.insert(e2, Actor::default());
    let wd = w1.world.first_diff(&w2.world).unwrap().unwrap();
    assert_eq!(wd.path, "actor.entities");
}

#[test]
fn regression_p1_4_p2_3_p2_4_watching_event_joins_enum_nan_bool_and_duplicate_derived() {
    reflect_enum! {
        pub enum TrickyEnum {
            Ok,
            NaN,
        }
    }
    reflect! {
        pub struct PairEv {
            pub a: f32 = 0.0,
            pub b: u32 = 0,
        }
    }
    reflect! {
        pub struct OtherEv {
            pub z: u32 = 0,
        }
    }
    reflect! {
        pub struct HolderComp {
            pub flag: bool = false,
            pub state: TrickyEnum = TrickyEnum::Ok,
        }
    }

    fn emit_multi(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        // Two PairEvs on the same tick: {a: 20, b: 0} and {a: 5, b: 1}.
        // Neither single event satisfies `a > 10 and b == 1`, while the 2nd satisfies `b == 1`!
        ctx.send(PairEv { a: 20.0, b: 0 })?;
        ctx.send(PairEv { a: 5.0, b: 1 })?;
        ctx.send(OtherEv { z: 99 })?;
        let es = ctx.read::<HolderComp>()?;
        for (e, _) in es.iter() {
            // Emit duplicate derived entries for the same entity (first matches, second does not!).
            ctx.derive("dup", e, 3.0);
            ctx.derive("dup", e, 0.0);
        }
        Ok(())
    }

    let mut app = App::new();
    app.component::<HolderComp>()
        .event::<PairEv>()
        .event::<OtherEv>();
    app.system("t::emit", emit_multi)
        .reads::<HolderComp>()
        .emits::<PairEv>()
        .emits::<OtherEv>();
    app.schedule("[[tick]]\nname = \"t::emit\"").unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    let e = sim.world.spawn();
    sim.world.insert(
        e,
        HolderComp {
            flag: true,
            state: TrickyEnum::NaN,
        },
    );

    // 1. P1-4: Entity + 2nd event join (`flag == true` AND `pair_ev.b == 1`) MUST hit!
    let mut det_ent_ev = Watching::new(
        Detector {
            name: "ent_and_2nd_ev".into(),
            when: "holder_comp[*].flag == true and pair_ev.b == 1".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // 2. P1-4: Same-store multi-field (`pair_ev.a > 10 and pair_ev.b == 1`) MUST NOT cross-match!
    let mut det_same_ev = Watching::new(
        Detector {
            name: "same_ev_no_cross".into(),
            when: "pair_ev.a > 10 and pair_ev.b == 1".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // 3. P1-4: Cross-store multi-event (`pair_ev.b == 1 and other_ev.z == 99`) MUST hit even with len 2 vs len 1!
    let mut det_cross_ev = Watching::new(
        Detector {
            name: "cross_ev".into(),
            when: "pair_ev.b == 1 and other_ev.z == 99".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // 4. P2 #3: Enum variant literally named `"NaN"` matches by name!
    let mut det_enum_nan = Watching::new(
        Detector {
            name: "enum_nan".into(),
            when: "holder_comp[*].state == NaN".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();
    // 5. P2 #4: Duplicate derived entries for same entity preserve earlier `3.0` instead of overwriting with `0.0`!
    let mut det_dup_derived = Watching::new(
        Detector {
            name: "dup_derived".into(),
            when: "derived.dup > 1 and derived.dup < 5".into(),
            budget: 0,
            from_tick: 1,
        },
        &sim,
    )
    .unwrap();

    sim.step().unwrap();
    assert!(det_ent_ev.check(&sim).unwrap());
    assert!(!det_same_ev.check(&sim).unwrap());
    assert_eq!(det_same_ev.samples, 2);
    assert!(det_same_ev.pass());
    assert!(det_cross_ev.check(&sim).unwrap());
    assert!(det_enum_nan.check(&sim).unwrap());
    assert!(det_dup_derived.check(&sim).unwrap());
}

#[test]
fn regression_p1_5_p1_6_p2_invariants_exact_precision_no_stall_and_strict_validation() {
    reflect! {
        pub struct Precise {
            pub big_f64: f64 = 100.000001,
            pub tiny_neg: f64 = -1.0e-46,
            pub big_u64: u64 = 16_777_217,
            pub flag: bool = false,
            pub pos: Vec2 = Vec2::ZERO,
        }
    }
    reflect! {
        pub struct PingEv {
            pub on: bool = true,
        }
    }

    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<Precise>().event::<PingEv>();
    let mut sim = app.build(&Config::default()).unwrap();
    let e = sim.world.spawn();
    sim.world.insert(e, Precise::default());

    // P1-6: Exact `f64` and `u64` precision across Checking, Expecting, and Watching!
    let mut inv_f64 = Checking::new(
        Invariant::parse_arg("in_bounds:path=precise[*].big_f64,max=100.0").unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_tiny = Checking::new(
        Invariant::parse_arg("non_negative:path=precise[*].tiny_neg").unwrap(),
        &sim,
    )
    .unwrap();
    let mut inv_u64 = Checking::new(
        Invariant::parse_arg("in_bounds:path=precise[*].big_u64,max=16777216").unwrap(),
        &sim,
    )
    .unwrap();
    let mut exp_u64 = Expecting::new(
        Expect {
            channel: "precise[*].big_u64".into(),
            stat: "max".into(),
            at: None,
            below: Some(16_777_216.0),
            above: None,
            from_tick: 0,
            name: None,
        },
        &sim,
    )
    .unwrap();
    let mut det_f64 = Watching::new(
        Detector {
            name: "f64_precise".into(),
            when: "precise[*].big_f64 > 100.0".into(),
            budget: 0,
            from_tick: 0,
        },
        &sim,
    )
    .unwrap();

    assert!(inv_f64.check(&sim).unwrap(), "100.000001_f64 > 100.0");
    assert!(inv_tiny.check(&sim).unwrap(), "-1e-46_f64 < 0.0");
    assert!(inv_u64.check(&sim).unwrap(), "16777217_u64 > 16777216");
    exp_u64.check(&sim).unwrap();
    assert_eq!(exp_u64.report().1["pass"], false);
    assert!(det_f64.check(&sim).unwrap());

    // P1-5: `no_stall` with `when` always false must have `samples == 0` and FAIL!
    let mut inv_inactive = Checking::new(
        Invariant::parse_arg(
            "no_stall:when=precise[*].flag,path=precise[*].pos,seconds=0.1,moved=0.01",
        )
        .unwrap(),
        &sim,
    )
    .unwrap();
    for _ in 0..10 {
        sim.step().unwrap();
        assert!(!inv_inactive.check(&sim).unwrap());
    }
    assert_eq!(inv_inactive.samples, 0);
    assert!(!inv_inactive.pass());
    assert!(
        inv_inactive.report()["why"]
            .as_str()
            .unwrap()
            .contains("when")
    );

    // P1-5: `no_stall` rejects bool/enum `path` and event `when`!
    assert!(
        Checking::new(
            Invariant::parse_arg("no_stall:when=precise[*].flag,path=precise[*].flag,seconds=0.1")
                .unwrap(),
            &sim,
        )
        .is_err()
    );
    assert!(
        Checking::new(
            Invariant::parse_arg("no_stall:when=ping_ev.on,path=precise[*].pos,seconds=0.1")
                .unwrap(),
            &sim,
        )
        .is_err()
    );

    // P2 #1: `Expect` with `stat = "at"` rejects `[*]`!
    assert!(
        Expecting::new(
            Expect {
                channel: "precise[*].big_f64".into(),
                stat: "at".into(),
                at: Some(0.1),
                below: Some(200.0),
                above: None,
                from_tick: 0,
                name: None,
            },
            &sim,
        )
        .is_err()
    );

    // P2 #2: Duplicate CLI keys and inapplicable invariant fields rejected!
    assert!(Invariant::parse_arg("above_floor:path=a,path=b,min=0").is_err());
    assert!(
        Checking::new(
            Invariant::parse_arg("above_floor:path=precise[*].big_f64,min=0,max=10").unwrap(),
            &sim,
        )
        .is_err()
    );
    assert!(Checking::new(Invariant::parse_arg("no_nan:min=0").unwrap(), &sim,).is_err());

    // P2 #5: Non-canonical element indices `[01]` and `[+0]` rejected!
    assert!(Channel::resolve(&sim.world, "precise[*].pos[01]").is_err());
    assert!(Channel::resolve(&sim.world, "precise[*].pos[+0]").is_err());

    // P2 #8: Recording rejects unknown header fields and duplicate channels!
    assert!(
        Recording::from_bytes(
            b"{\"format\":\"scrim-record 1\",\"channels\":[],\"from_tick\":0,\"ticks\":0,\"extra\":1}\n"
        )
        .is_err()
    );
    assert!(
        Recording::from_bytes(
            b"{\"format\":\"scrim-record 1\",\"channels\":[\"a\",\"a\"],\"from_tick\":0,\"ticks\":0}\n"
        )
        .is_err()
    );
}

#[test]
fn regression_p1_6_monkey_exact_f64_u64_and_extreme_axis_bounds() {
    reflect! {
        pub struct WideCmd {
            pub tight_f64: f64 [0.0..=0.3] = 0.1,
            pub huge_f64: f64 [1.0e20..=1.0e25] = 1.0e20,
            pub high_u64: u64 [9_223_372_036_854_775_817..=9_223_372_036_854_775_827] = 9_223_372_036_854_775_817,
        }
    }

    let mut app = App::new();
    app.command::<WideCmd>("Wide range command")
        .action("huge_axis", "Extreme f32 axis");
    let desc = app.describe(&Default::default()).unwrap();
    let mut targets =
        monkey::targets_from_commands(desc["commands"].as_array().unwrap(), &BTreeSet::new());
    targets.push(Target::Axis {
        action: "huge_axis".into(),
        lo: 0.0,
        hi: f32::MAX,
    });

    let evs = monkey::generate(
        &targets,
        123,
        &Params {
            ticks: 600,
            tick_hz: 60,
            rate: 30.0,
            burst: 0.2,
        },
    );
    let sim = app.build(&Config::default()).unwrap();
    let mut saw_cmd = false;
    let mut saw_axis = false;
    for ev in &evs {
        match &ev.act {
            Act::Command { name, data } => {
                saw_cmd = true;
                sim.command_check(name, data)
                    .expect("monkey payload must satisfy strict f64 and u64 ranges");
                let hi_u = data["high_u64"].as_u64().unwrap();
                assert!((9_223_372_036_854_775_817..=9_223_372_036_854_775_827).contains(&hi_u));
                let huge = data["huge_f64"].as_f64().unwrap();
                assert!((1.0e20..=1.0e25).contains(&huge));
                let tight = data["tight_f64"].as_f64().unwrap();
                assert!((0.0..=0.3).contains(&tight));
            }
            Act::Set { value, .. } => {
                saw_axis = true;
                assert!(
                    value.is_finite(),
                    "huge axis must stay finite (round3 overflow guard)"
                );
            }
            Act::Press { .. } => {}
        }
    }
    assert!(saw_cmd && saw_axis);
}

#[test]
fn regression_p1_7_p1_8_p1_9_custom_limits_replay_precheck_and_cross_timeline_logs() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // P1-8: `Sim::replay` rejects mismatched `schema` or `tick_hz` BEFORE running startup systems!
    static STARTUP_RUNS: AtomicUsize = AtomicUsize::new(0);
    fn count_startup(_: &mut Ctx<'_>) -> Result<(), Error> {
        STARTUP_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    let mut app_pre = App::new();
    app_pre.tick_hz = 60;
    app_pre.system("pre::start", count_startup);
    app_pre.schedule("startup = [\"pre::start\"]").unwrap();

    let bad_rec = InputRecord {
        schema: "0000000000000000".into(),
        seed: 1,
        tick_hz: 60,
        entries: Vec::new(),
    };
    STARTUP_RUNS.store(0, Ordering::SeqCst);
    assert!(Sim::replay(&app_pre, &bad_rec, Vec::new(), 1).is_err());
    assert_eq!(
        STARTUP_RUNS.load(Ordering::SeqCst),
        0,
        "Sim::replay must check schema/tick_hz before building and running startup systems"
    );

    // P1-9: Cross-timeline restore clears stale pre-`tick` input/command logs, while
    // same-timeline rewind preserves `< tick` history!
    let app = demo_app();
    let mut timeline_a = app
        .build(&Config {
            seed: 10,
            ..Config::default()
        })
        .unwrap();
    timeline_a.input("steer", 0.5).unwrap();
    timeline_a.steps(10).unwrap();
    let snap_a10 = timeline_a.try_snapshot().unwrap();
    timeline_a.input("boost", 1.0).unwrap();
    timeline_a.steps(5).unwrap();
    assert_eq!(timeline_a.input_log().len(), 2);
    // Same-timeline rewind to tick 10: keeps tick-0 `steer`, drops tick-10 `boost`!
    timeline_a.restore(&snap_a10).unwrap();
    assert_eq!(timeline_a.input_log().len(), 1);
    assert_eq!(timeline_a.input_log()[0].action, "steer");

    // Cross-timeline restore onto `timeline_b` (different pre-tick history!): clears stale logs!
    let mut timeline_b = app
        .build(&Config {
            seed: 10,
            ..Config::default()
        })
        .unwrap();
    timeline_b.input("fire", 1.0).unwrap();
    timeline_b
        .command(ActionCmd {
            kind: Mode::Move,
            impulse: 2.0,
            arm: false,
        })
        .unwrap();
    timeline_b.steps(12).unwrap();
    assert!(!timeline_b.input_log().is_empty());
    assert!(!timeline_b.command_log().is_empty());
    timeline_b.restore(&snap_a10).unwrap();
    assert!(
        timeline_b.input_log().is_empty(),
        "cross-timeline restore must clear stale prior-timeline input_log"
    );
    assert!(
        timeline_b.command_log().is_empty(),
        "cross-timeline restore must clear stale prior-timeline command_log"
    );

    // P1-7: Restoring a snapshot with custom wider `DecodeLimits` keeps `hash()`, `diff()`,
    // and `Ctx::commands()` working for the accepted pending commands!
    reflect! {
        pub struct DeepNode {
            pub child: Vec<DeepNode>,
        }
    }
    reflect! {
        pub struct ReceivedDepth {
            pub total: u64 = 0,
        }
    }
    fn node_depth(n: &DeepNode) -> u64 {
        let mut d = 0;
        let mut cur = n;
        while let Some(next) = cur.child.first() {
            d += 1;
            cur = next;
        }
        d
    }
    fn drain_deep(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut cnt = ctx.res_mut::<ReceivedDepth>()?;
        for c in ctx.commands::<DeepNode>()? {
            cnt.total += node_depth(&c.command);
        }
        Ok(())
    }
    let mut app_big = App::new();
    app_big
        .resource(ReceivedDepth::default())
        .command::<DeepNode>("Deeply nested command");
    app_big
        .system("big::drain", drain_deep)
        .writes::<ReceivedDepth>();
    app_big.schedule("[[tick]]\nname = \"big::drain\"").unwrap();

    // 70 nested `DeepNode` levels consume > 140 decode depth steps (> default `MAX_SNAPSHOT_DEPTH = 128`).
    let mut deep = DeepNode::default();
    for _ in 0..70 {
        deep = DeepNode { child: vec![deep] };
    }
    let wide = DecodeLimits {
        max_depth: 512,
        max_alloc_bytes: 64 * 1024 * 1024,
        max_zero_byte_items: 1 << 20,
    };
    let mut src = app_big.build(&Config::default()).unwrap();
    // Default `src.command` rejects depth > 128...
    assert_eq!(src.command(deep.clone()).unwrap_err().code, "E-SNAPSHOT");
    // ...after widening `src` via `restore_with_limits`, `src.command` accepts it!
    let init_snap = src.try_snapshot().unwrap();
    src.restore_with_limits(&init_snap, wide).unwrap();
    src.command(deep).unwrap();
    let big_snap = src.try_snapshot().unwrap();

    let mut dst = app_big.build(&Config::default()).unwrap();
    // Default restore rejects depth > 128...
    assert_eq!(dst.restore(&big_snap).unwrap_err().code, "E-SNAPSHOT");
    // ...while custom `restore_with_limits` accepts it, AND subsequent hash/diff/step all succeed!
    dst.restore_with_limits(&big_snap, wide).unwrap();
    assert_eq!(dst.hash().unwrap(), src.hash().unwrap());
    assert!(dst.diff(&src).unwrap().is_none());
    dst.step().unwrap();
    assert_eq!(dst.world.resource::<ReceivedDepth>().total, 70);
}

#[test]
fn issue_344_monkey_delta_int_and_delta_exact_sampling_and_repro_exactness() {
    let params = Params {
        ticks: 600,
        tick_hz: 30,
        rate: 30.0,
        burst: 0.3,
    };

    let assert_toml_roundtrip = |events: &[monkey::Event]| {
        let toml_rows = monkey::to_toml(events).unwrap();
        let mut tbl = toml::Table::new();
        tbl.insert("input".into(), toml::Value::Array(toml_rows));
        let doc = toml::to_string(&tbl).unwrap();
        #[derive(serde::Deserialize)]
        struct Wrap {
            input: Script,
        }
        let parsed: Wrap = toml::from_str(&doc).unwrap();
        let expanded = monkey::expand(events);
        assert_eq!(parsed.input.inputs.len(), expanded.inputs.len());
        for (got, exp) in parsed.input.inputs.iter().zip(&expanded.inputs) {
            assert_eq!(got.tick, exp.tick);
            assert_eq!(got.action, exp.action);
            assert_eq!(got.value.to_bits(), exp.value.to_bits());
        }
    };

    // 1. Target::DeltaInt samples uniform inclusive integers in [1, 8], hitting every value
    //    exact in f32 and preserving exact values through `expand` + `to_toml`.
    let targets_int = [Target::DeltaInt {
        action: "pick".into(),
        lo: 1,
        hi: 8,
    }];
    let evs = monkey::generate(&targets_int, 42, &params);
    assert!(evs.len() > 200, "expected dense samples, got {}", evs.len());
    let mut seen_rows = BTreeSet::new();
    for e in &evs {
        match &e.act {
            Act::Set {
                action,
                value,
                hold,
            } => {
                assert_eq!(action, "pick");
                assert_eq!(*hold, None);
                assert_eq!(value.fract(), 0.0, "non-integer value {value}");
                let row = *value as i32;
                assert!((1..=8).contains(&row), "out of bounds row {row}");
                seen_rows.insert(row);
            }
            other => panic!("unexpected act {other:?}"),
        }
    }
    assert_eq!(
        seen_rows,
        (1..=8).collect::<BTreeSet<_>>(),
        "uniform inclusive DeltaInt[1, 8] must hit every integer 1..=8"
    );
    assert_toml_roundtrip(&evs);

    // 2. Single-value DeltaInt (lo == hi) emits exact value without advancing RNG, and
    //    extreme exact f32 bounds (-2^24..=2^24) stay lossless and finite.
    let single_int = [Target::DeltaInt {
        action: "pin".into(),
        lo: 0,
        hi: 0,
    }];
    let evs_zero = monkey::generate(&single_int, 7, &params);
    assert!(!evs_zero.is_empty());
    for e in &evs_zero {
        if let Act::Set { value, .. } = e.act {
            assert_eq!(value.to_bits(), 0.0_f32.to_bits());
        }
    }
    let lim = monkey::EXACT_F32_INT_LIMIT;
    let extreme_int = [Target::DeltaInt {
        action: "wide".into(),
        lo: -lim,
        hi: lim,
    }];
    let evs_wide = monkey::generate(&extreme_int, 99, &params);
    assert!(!evs_wide.is_empty());
    for e in &evs_wide {
        if let Act::Set { value, .. } = e.act {
            assert!(value.is_finite());
            assert_eq!(value.fract(), 0.0);
            let iv = value as i32;
            assert!((-lim..=lim).contains(&iv));
            assert_eq!(iv as f32, value);
        }
    }

    // Invalid DeltaInt bounds fall back safely to exact integers in [-1, 1].
    for (lo, hi) in [(5, 1), (-lim - 1, 0), (0, lim + 1), (i32::MIN, i32::MAX)] {
        let fallback = [Target::DeltaInt {
            action: "fb".into(),
            lo,
            hi,
        }];
        let out = monkey::generate(&fallback, 11, &params);
        assert!(!out.is_empty());
        for e in &out {
            if let Act::Set { value, .. } = e.act {
                assert_eq!(
                    value.fract(),
                    0.0,
                    "fallback must be exact integer: {value}"
                );
                assert!(matches!(value as i32, -1..=1));
            }
        }
    }

    // 3. Target::DeltaExact preserves full f32 precision on sub-round3 intervals [0.0001, 0.0002]
    //    and survives `to_toml` -> `Script` roundtrip bit-identically, plus handles [-f32::MAX, f32::MAX]
    //    and degenerate lo == hi (-0.0 -> +0.0) without NaN/Inf.
    let fine_lo = 0.0001_f32;
    let fine_hi = 0.0002_f32;
    let fine_targets = [Target::DeltaExact {
        action: "fine".into(),
        lo: fine_lo,
        hi: fine_hi,
    }];
    let fine_evs = monkey::generate(&fine_targets, 123, &params);
    let mut distinct_fine = BTreeSet::new();
    for e in &fine_evs {
        if let Act::Set { value, hold, .. } = e.act {
            assert_eq!(hold, None);
            assert!(value >= fine_lo && value <= fine_hi, "out of range {value}");
            distinct_fine.insert(value.to_bits());
        }
    }
    assert!(
        distinct_fine.len() > 50,
        "DeltaExact must preserve full f32 precision without round3 collapse (got {} distinct values)",
        distinct_fine.len()
    );
    assert_toml_roundtrip(&fine_evs);

    // Extreme [-f32::MAX, f32::MAX] and single-point -0.0 stay finite, canonical, and TOML-roundtrip bit-identical.
    let max_targets = [Target::DeltaExact {
        action: "max".into(),
        lo: -f32::MAX,
        hi: f32::MAX,
    }];
    let max_evs = monkey::generate(&max_targets, 55, &params);
    assert!(!max_evs.is_empty());
    for e in &max_evs {
        if let Act::Set { value, .. } = e.act {
            assert!(value.is_finite());
        }
    }
    assert_toml_roundtrip(&max_evs);
    let neg_zero_exact = [Target::DeltaExact {
        action: "nz".into(),
        lo: -0.0,
        hi: -0.0,
    }];
    let nz_evs = monkey::generate(&neg_zero_exact, 55, &params);
    assert!(!nz_evs.is_empty());
    for e in &nz_evs {
        if let Act::Set { value, .. } = e.act {
            assert_eq!(value.to_bits(), 0.0_f32.to_bits());
        }
    }

    // 4. Closed inclusive 1-ULP adjacent `f32` pairs split cleanly without collapsing to `lo`
    //    and preserve exact bits through `to_toml` -> `Script`!
    for (label, lo, hi) in [
        (
            "1.0..1.0+1ULP",
            1.0_f32,
            f32::from_bits(1.0_f32.to_bits() + 1),
        ),
        ("0.0..min_subnormal", 0.0_f32, f32::from_bits(1)),
        ("-min_subnormal..0.0", -f32::from_bits(1), 0.0_f32),
    ] {
        let adj = [Target::DeltaExact {
            action: "adj".into(),
            lo,
            hi,
        }];
        let evs_adj = monkey::generate(&adj, 77, &params);
        let mut saw_lo = false;
        let mut saw_hi = false;
        for e in &evs_adj {
            if let Act::Set { value, .. } = e.act {
                assert!(
                    value == lo || value == hi,
                    "{label}: unexpected value {value}"
                );
                if value.to_bits() == lo.to_bits() {
                    saw_lo = true;
                }
                if value.to_bits() == hi.to_bits() {
                    saw_hi = true;
                }
            }
        }
        assert!(
            saw_lo && saw_hi,
            "{label}: closed inclusive DeltaExact must hit BOTH lo and hi (saw_lo={saw_lo}, saw_hi={saw_hi})"
        );
        assert_toml_roundtrip(&evs_adj);
    }

    // 5. `lo == hi` must consume ZERO RNG draws for both `DeltaInt` and `DeltaExact`.
    //    Comparing against a zero-draw `Target::Command` baseline catches any unconditional
    //    RNG draw (which comparing two `lo == hi` deltas against each other could not).
    let int_pinned = monkey::generate(
        &[
            Target::DeltaInt {
                action: "pin".into(),
                lo: 5,
                hi: 5,
            },
            Target::DeltaInt {
                action: "other".into(),
                lo: 1,
                hi: 100,
            },
        ],
        2027,
        &params,
    );
    let int_baseline = monkey::generate(
        &[
            Target::Command {
                name: "pin".into(),
                data: serde_json::json!({}),
            },
            Target::DeltaInt {
                action: "other".into(),
                lo: 1,
                hi: 100,
            },
        ],
        2027,
        &params,
    );
    assert_eq!(int_pinned.len(), int_baseline.len());
    let mut saw_pin = false;
    let mut saw_other = false;
    for (ep, eb) in int_pinned.iter().zip(&int_baseline) {
        assert_eq!(ep.tick, eb.tick);
        match (&ep.act, &eb.act) {
            (
                Act::Set {
                    action: ap,
                    value: vp,
                    ..
                },
                Act::Command { name: nb, .. },
            ) => {
                assert_eq!(ap, "pin");
                assert_eq!(nb, "pin");
                assert_eq!(*vp, 5.0);
                saw_pin = true;
            }
            (
                Act::Set {
                    action: ap,
                    value: vp,
                    ..
                },
                Act::Set {
                    action: ab,
                    value: vb,
                    ..
                },
            ) => {
                assert_eq!(ap, "other");
                assert_eq!(ab, "other");
                assert_eq!(vp.to_bits(), vb.to_bits());
                saw_other = true;
            }
            other => panic!("unexpected act pair {other:?}"),
        }
    }
    assert!(saw_pin && saw_other);

    let ex_pinned = monkey::generate(
        &[
            Target::DeltaExact {
                action: "pin".into(),
                lo: 1.5,
                hi: 1.5,
            },
            Target::DeltaExact {
                action: "other".into(),
                lo: -10.0,
                hi: 10.0,
            },
        ],
        2028,
        &params,
    );
    let ex_baseline = monkey::generate(
        &[
            Target::Command {
                name: "pin".into(),
                data: serde_json::json!({}),
            },
            Target::DeltaExact {
                action: "other".into(),
                lo: -10.0,
                hi: 10.0,
            },
        ],
        2028,
        &params,
    );
    assert_eq!(ex_pinned.len(), ex_baseline.len());
    let mut saw_ex_pin = false;
    let mut saw_ex_other = false;
    for (ep, eb) in ex_pinned.iter().zip(&ex_baseline) {
        assert_eq!(ep.tick, eb.tick);
        match (&ep.act, &eb.act) {
            (
                Act::Set {
                    action: ap,
                    value: vp,
                    ..
                },
                Act::Command { name: nb, .. },
            ) => {
                assert_eq!(ap, "pin");
                assert_eq!(nb, "pin");
                assert_eq!(*vp, 1.5);
                saw_ex_pin = true;
            }
            (
                Act::Set {
                    action: ap,
                    value: vp,
                    ..
                },
                Act::Set {
                    action: ab,
                    value: vb,
                    ..
                },
            ) => {
                assert_eq!(ap, "other");
                assert_eq!(ab, "other");
                assert_eq!(vp.to_bits(), vb.to_bits());
                saw_ex_other = true;
            }
            other => panic!("unexpected act pair {other:?}"),
        }
    }
    assert!(saw_ex_pin && saw_ex_other);

    // 6. Invalid `DeltaExact` bounds fall back safely to `[-1.0, 1.0]` without panicking.
    for (lo, hi) in [
        (1.0_f32, -1.0_f32),
        (f32::NAN, 1.0),
        (0.0, f32::INFINITY),
        (f32::NEG_INFINITY, 0.0),
    ] {
        let fb = [Target::DeltaExact {
            action: "fb_exact".into(),
            lo,
            hi,
        }];
        let out = monkey::generate(&fb, 13, &params);
        assert!(!out.is_empty());
        for e in &out {
            if let Act::Set { value, .. } = e.act {
                assert!(value.is_finite() && (-1.0..=1.0).contains(&value));
            }
        }
    }
}
