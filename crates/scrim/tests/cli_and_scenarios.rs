//! Exhaustive integration and negative tests for `crates/scrim` CLI,
//! zero-global `Game`/`Host`, `game.toml` security validation, TOML scenario
//! execution, determinism checks, `replay`, `diff` (scenarios & snapshots),
//! `fuzz` + `--out-repro`, and error handling.

use scrim::{Game, Host, Verb, exec, load_game, parse_cli_value, replace_file, toml_to_json};
use scrim_core::glam::Vec2;
use scrim_core::{App, Assertion, Ctx, Error, Plugin, Sim, Value, reflect, reflect_enum};
use scrim_math::dmath;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "scrim_cli_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|x| (*x).to_string()).collect()
}

reflect_enum! {
    pub enum Gear {
        Low,
        High,
    }
}

reflect! {
    pub struct Rover {
        pub pos: Vec2 ["m"] [-1000.0..=1000.0] = Vec2::ZERO,
        pub battery: f32 ["pct"] [0.0..=100.0] = 100.0,
        pub gear: Gear = Gear::Low,
        pub active: bool = true,
    }
}

reflect! {
    pub struct Mission {
        pub samples: u32 = 0,
        pub thrust_held: u32 = 0,
        pub armed: bool = false,
        pub fault: bool = false,
    }
}

reflect! {
    pub struct DriveCmd {
        pub gear: Gear = Gear::High,
        pub throttle: f32 [-10.0..=10.0] = 0.0,
        pub arm: bool = false,
    }
}

fn rover_init(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    for i in 0..2u32 {
        let e = ctx.spawn()?;
        ctx.insert(
            e,
            Rover {
                pos: Vec2::new((i as f32) * 2.0, 2.0),
                ..Rover::default()
            },
        )?;
    }
    Ok(())
}

fn rover_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let thrust = ctx.action("thrust") > 0.5;
    let drift = ctx.action("drift");

    let mut m = ctx.res_mut::<Mission>()?;
    let mut throttle = 0.0_f32;
    let mut gear_cmd = None;
    for c in ctx.commands::<DriveCmd>()? {
        throttle = dmath::clamp(throttle + c.throttle, -20.0, 20.0);
        gear_cmd = Some(c.gear);
        if c.arm {
            m.armed = true;
        }
        m.samples = m.samples.saturating_add(1);
    }
    if thrust {
        m.thrust_held = m.thrust_held.saturating_add(1);
    } else {
        m.thrust_held = 0;
    }
    let trip = m.fault && m.armed && m.thrust_held >= 10;
    drop(m);

    let mut rovers = ctx.write::<Rover>()?;
    for (_e, mut r) in rovers.iter_mut() {
        if let Some(g) = gear_cmd {
            r.gear = g;
        }
        let jitter = ctx.rng().range(-0.1, 0.1);
        let speed = if thrust { 3.0 } else { 1.0 };
        r.pos.x = dmath::clamp(
            r.pos.x + (speed + throttle * 0.1 + drift + jitter) * dt,
            -900.0,
            900.0,
        );
        r.pos.y = dmath::clamp(r.pos.y + 0.5 * dt, -900.0, 900.0);
        if trip {
            r.pos.y = -50.0;
        }
        r.battery = dmath::clamp(r.battery - 0.05 * dt, 1.0, 100.0);
    }
    Ok(())
}

fn assert_min_samples(sim: &Sim, params: &Value) -> Result<Value, Error> {
    let min = params.get("min").and_then(Value::as_u64).unwrap_or(1) as u32;
    let got = sim.world.try_resource::<Mission>()?.samples;
    Ok(json!({ "pass": got >= min, "got": got, "min": min }))
}

static ROVER_ASSERTS: &[Assertion] = &[Assertion {
    name: "min_samples",
    params: "{ min: u32 }",
    doc: "Require at least `min` command samples",
    f: assert_min_samples,
}];

fn rover_pre_game(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let _ = ctx.read::<Rover>()?;
    Ok(())
}

fn rover_pre_sc(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let key = ctx.rng_key();
    let rovers = ctx.read::<Rover>()?;
    for (e, _) in rovers.iter() {
        let mut r = key.entity(e);
        let _ = r.next_u64();
    }
    Ok(())
}

fn build_rover(app: &mut App) {
    app.component::<Rover>()
        .resource(Mission::default())
        .action("thrust", "Hold to boost rover speed")
        .action_delta("drift", "Instantaneous lateral drift")
        .command::<DriveCmd>("Set gear, throttle, and arm flag");
    app.system("rover::init", rover_init).writes::<Rover>();
    app.system("rover::pre_game", rover_pre_game)
        .reads::<Rover>();
    app.system("rover::pre_sc", rover_pre_sc).reads::<Rover>();
    app.system("rover::step", rover_step)
        .writes::<Rover>()
        .writes::<Mission>();
    app.schedule(
        r#"
        startup = ["rover::init"]
        [[tick]]
        name = "rover::step"
        "#,
    )
    .unwrap();
}

static ROVER_PLUGIN: Plugin = Plugin {
    name: "rover",
    doc: "Test rover simulation plugin",
    build: build_rover,
    methods: &[],
    assertions: ROVER_ASSERTS,
};

fn build_passive(app: &mut App) {
    app.resource(Mission::default());
    app.system("passive::noop", |_ctx| Ok(()));
    app.schedule("[[tick]]\nname = \"passive::noop\"\n")
        .unwrap();
}

static PASSIVE_PLUGIN: Plugin = Plugin {
    name: "passive",
    doc: "Plugin with zero actions and zero commands",
    build: build_passive,
    methods: &[],
    assertions: &[],
};

static PASSIVE_GAME: Game = Game {
    name: "passive-cli",
    doc: "Game with zero fuzz targets",
    plugins: &[&PASSIVE_PLUGIN],
    verbs: &[],
    root: ".",
};

fn custom_ping(host: &mut Host<'_>, args: &[String]) -> scrim::CmdResult {
    Ok(json!({
        "ok": true,
        "game": host.game().name,
        "echo": args,
    }))
}

static ROVER_VERBS: &[Verb] = &[Verb {
    name: "ping",
    usage: "rover-cli ping [args...]",
    doc: "Custom verb smoke check",
    run: custom_ping,
}];

static ROVER_GAME: Game = Game {
    name: "rover-cli",
    doc: "Test game linking rover plugin",
    plugins: &[&ROVER_PLUGIN],
    verbs: ROVER_VERBS,
    root: ".",
};

#[test]
fn help_describe_topics_custom_verb_and_unknown_flag_rejection() {
    let h = exec(&ROVER_GAME, &s(&[])).unwrap();
    assert_eq!(h["ok"], true);
    assert_eq!(h["game"]["name"], "rover-cli");
    assert_eq!(h["verbs"].as_array().unwrap()[0]["name"], "ping");

    let ping = exec(&ROVER_GAME, &s(&["ping", "hello"])).unwrap();
    assert_eq!(ping["game"], "rover-cli");
    assert_eq!(ping["echo"], json!(["hello"]));

    // `describe` topics
    let api = exec(&ROVER_GAME, &s(&["describe", "api"])).unwrap();
    assert!(!api["items"].as_array().unwrap().is_empty());
    let invs = exec(&ROVER_GAME, &s(&["describe", "invariants"])).unwrap();
    assert_eq!(invs["invariants"].as_array().unwrap().len(), 6);
    let errs = exec(&ROVER_GAME, &s(&["describe", "errors"])).unwrap();
    assert!(errs["errors"].as_array().unwrap().len() >= 10);

    let full = exec(&ROVER_GAME, &s(&["describe"])).unwrap();
    assert!(
        full["schema"]["components"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "rover")
    );

    // Every subcommand strictly rejects unknown flags with E-USAGE!
    for bad in [
        s(&["unknown-verb"]),
        s(&["help", "extra"]),
        s(&["describe", "badtopic"]),
        s(&["describe", "--bogus"]),
        s(&["describe", "api", "--plugin", "rover"]),
        s(&["run", "--timeout", "10", "x.toml"]),
        s(&["test", "--bogus"]),
        s(&["replay", "--bogus", "r.json"]),
        s(&["diff", "--bogus", "a.toml", "b.toml"]),
        s(&["fuzz", "--bogus", "x.toml"]),
        s(&["fuzz", "--seeds", "0", "x.toml"]),
        s(&["fuzz", "--rate", "0", "x.toml"]),
        s(&["fuzz", "--burst", "1.5", "x.toml"]),
    ] {
        let err = exec(&ROVER_GAME, &bad).unwrap_err();
        assert_eq!(
            err.code, "E-USAGE",
            "expected E-USAGE for {bad:?}, got {err:?}"
        );
    }
}

#[test]
fn game_toml_validation_blocks_path_traversal_bad_hz_and_invalid_runners() {
    let dir = TempDir::new("game_toml");

    // Valid game.toml with package runner and local relative runner
    let ok_pkg = dir.0.join("ok_pkg.toml");
    fs::write(
        &ok_pkg,
        "name = \"rover\"\nplugins = [\"rover\"]\nrunner = \"rover-cli\"\ntick_hz = 60\n",
    )
    .unwrap();
    let gf = load_game(&ok_pkg).unwrap();
    assert_eq!(gf.runner.as_deref(), Some("rover-cli"));
    Host::new(&ROVER_GAME)
        .check_game_file(&ok_pkg, Some("rover-cli"))
        .unwrap();

    // Bad game.toml files must all be rejected with E-SCENARIO
    for (name, body) in [
        ("empty_name.toml", "name = \"   \"\n"),
        ("zero_hz.toml", "name = \"r\"\ntick_hz = 0\n"),
        ("huge_hz.toml", "name = \"r\"\ntick_hz = 1001\n"),
        (
            "leading_dash_runner.toml",
            "name = \"r\"\nrunner = \"--evil\"\n",
        ),
        (
            "dotdot_runner.toml",
            "name = \"r\"\nrunner = \"../escape\"\n",
        ),
        ("abs_runner.toml", "name = \"r\"\nrunner = \"/bin/sh\"\n"),
        ("space_runner.toml", "name = \"r\"\nrunner = \"a b\"\n"),
        ("unknown_key.toml", "name = \"r\"\nextra_key = 1\n"),
    ] {
        let p = dir.0.join(name);
        fs::write(&p, body).unwrap();
        let err = load_game(&p).unwrap_err();
        assert_eq!(
            err.code, "E-SCENARIO",
            "expected E-SCENARIO for {name}: {err:?}"
        );
    }

    // `toml_to_json` rejects TOML datetimes and non-finite floats
    let dt: toml::Value = toml::from_str::<toml::Table>("d = 2026-01-01T00:00:00Z")
        .unwrap()
        .remove("d")
        .unwrap();
    assert_eq!(toml_to_json(&dt, "d").unwrap_err().code, "E-SCENARIO");
    assert_eq!(
        toml_to_json(&toml::Value::Float(f64::NAN), "x")
            .unwrap_err()
            .code,
        "E-SCENARIO"
    );

    // `parse_cli_value` handles JSON literals + bare enum variants and rejects malformed JSON containers
    assert_eq!(parse_cli_value("42").unwrap(), json!(42));
    assert_eq!(parse_cli_value("High").unwrap(), json!("High"));
    assert_eq!(parse_cli_value("[1.0, 2.0]").unwrap(), json!([1.0, 2.0]));
    assert_eq!(parse_cli_value("{bad").unwrap_err().code, "E-USAGE");
    assert_eq!(parse_cli_value("   ").unwrap_err().code, "E-USAGE");

    // `replace_file` refuses directory targets
    assert_eq!(replace_file(&dir.0, b"hi").unwrap_err().code, "E-IO");
}

#[test]
fn scenario_run_determinism_replay_snapshot_diff_and_failure_reporting() {
    let dir = TempDir::new("scenarios");
    let game_toml = dir.0.join("game.toml");
    fs::write(
        &game_toml,
        "name = \"rover\"\nplugins = [\"rover\"]\ntick_hz = 60\n",
    )
    .unwrap();

    let good_sc = dir.0.join("good.toml");
    fs::write(
        &good_sc,
        r#"
name = "rover_good"

[sim]
game = "game.toml"
seed = 7
ticks = 60
record_channels = ["rover[*].pos[0]", "mission.samples"]

input = [
  { tick = 5, press = "thrust", hold = 15 },
  { tick = 10, command = "drive_cmd", data = { gear = "High", throttle = 4.0, arm = false } },
]

[sim.determinism]
at = [0, 30, 60]
rates = [30, 60]
parallel = [false, true]
replay = true
snapshot = true

[[sim.invariant]]
kind = "no_nan"

[[sim.invariant]]
kind = "above_floor"
path = "rover[*].pos[1]"
min = 0.0

[[sim.assert]]
name = "rover::min_samples"
params = { min = 1 }
"#,
    )
    .unwrap();

    // 1. `run` with `--det`, `--snapshot`, `--record`, `--record-inputs`, and `--print`
    let snap_a = dir.0.join("a.bin");
    let snap_b = dir.0.join("b.bin");
    let rec_bin = dir.0.join("flight.rec");
    let rec_in = dir.0.join("inputs.json");

    let run_a = exec(
        &ROVER_GAME,
        &s(&[
            "run",
            good_sc.to_str().unwrap(),
            "--det",
            "--snapshot",
            snap_a.to_str().unwrap(),
            "--record",
            rec_bin.to_str().unwrap(),
            "--record-inputs",
            rec_in.to_str().unwrap(),
            "--print",
            "mission.samples",
        ]),
    )
    .unwrap();
    assert_eq!(run_a["ok"], true, "{run_a}");
    assert_eq!(run_a["determinism"]["pass"], true);
    assert_eq!(run_a["printed"]["mission.samples"], 1);
    let hash_a = run_a["hash"].as_str().unwrap().to_string();

    // Verify binary flight recording parses back cleanly
    let flight = scrim_core::Recording::from_bytes(&fs::read(&rec_bin).unwrap()).unwrap();
    assert_eq!(flight.ticks.len(), 60);

    // 2. `run` with `--set mission.samples=99` and `--snapshot b.bin`, then `diff` snapshots!
    let run_b = exec(
        &ROVER_GAME,
        &s(&[
            "run",
            good_sc.to_str().unwrap(),
            "--set",
            "mission.samples=99",
            "--snapshot",
            snap_b.to_str().unwrap(),
            "--hash-only",
        ]),
    )
    .unwrap();
    assert_eq!(run_b["ok"], true);
    assert_ne!(run_b["hash"], hash_a);

    let snap_diff = exec(
        &ROVER_GAME,
        &s(&[
            "diff",
            snap_a.to_str().unwrap(),
            snap_b.to_str().unwrap(),
            "--game",
            game_toml.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(snap_diff["ok"], false);
    assert_eq!(snap_diff["code"], "E-DETERMINISM");
    assert_eq!(snap_diff["identical"], false);
    assert_eq!(snap_diff["first"]["path"], "mission.samples");
    assert!(
        snap_diff["sections"]
            .as_array()
            .unwrap()
            .contains(&json!("store:mission"))
    );

    // 3. `replay` matching hash passes, mismatched `--expect-hash` returns ok=false with sections!
    let rep_ok = exec(
        &ROVER_GAME,
        &s(&[
            "replay",
            rec_in.to_str().unwrap(),
            "--game",
            game_toml.to_str().unwrap(),
            "--ticks",
            "60",
            "--expect-hash",
            &hash_a,
        ]),
    )
    .unwrap();
    assert_eq!(rep_ok["ok"], true);

    let rep_bad = exec(
        &ROVER_GAME,
        &s(&[
            "replay",
            rec_in.to_str().unwrap(),
            "--game",
            game_toml.to_str().unwrap(),
            "--ticks",
            "60",
            "--expect-hash",
            "0000000000000000",
        ]),
    )
    .unwrap();
    assert_eq!(rep_bad["ok"], false);
    assert_eq!(rep_bad["code"], "E-DETERMINISM");
    assert!(rep_bad["sections"].is_array());

    // 4. Vacuous `[sim.determinism]` (duplicate `[60, 60] x [false]` = 1 distinct combo) is rejected!
    let vacuous = dir.0.join("vacuous_det.toml");
    fs::write(
        &vacuous,
        r#"
[sim]
game = "game.toml"
ticks = 10
[sim.determinism]
at = [10]
rates = [60, 60]
parallel = [false]
"#,
    )
    .unwrap();
    assert_eq!(
        exec(
            &ROVER_GAME,
            &s(&["run", vacuous.to_str().unwrap(), "--det"])
        )
        .unwrap_err()
        .code,
        "E-SCENARIO"
    );

    // 5. Failing assertion surfaces `ok: false` and `code: "E-INVARIANT"` in both `run` and `test`!
    let fail_sc = dir.0.join("fail.toml");
    fs::write(
        &fail_sc,
        r#"
[sim]
game = "game.toml"
ticks = 10
[[sim.assert]]
name = "rover::min_samples"
params = { min = 99 }
"#,
    )
    .unwrap();
    let fail_run = exec(&ROVER_GAME, &s(&["run", fail_sc.to_str().unwrap()])).unwrap();
    assert_eq!(fail_run["ok"], false);
    assert_eq!(fail_run["code"], "E-INVARIANT");

    let test_fail = exec(
        &ROVER_GAME,
        &s(&["test", good_sc.to_str().unwrap(), fail_sc.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(test_fail["ok"], false);
    assert_eq!(test_fail["code"], "E-INVARIANT");
    assert_eq!(test_fail["passed"], 1);
    assert_eq!(test_fail["failed"], 1);

    // 6. `test` on empty directory refuses vacuous 0-test pass!
    let empty_dir = dir.0.join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    assert_eq!(
        exec(&ROVER_GAME, &s(&["test", empty_dir.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-SCENARIO"
    );
}

#[test]
fn fuzz_writes_runnable_shrunk_repro_toml_that_reproduces_the_bug() {
    let dir = TempDir::new("fuzz_repro");
    let game_toml = dir.0.join("game.toml");
    fs::write(
        &game_toml,
        "name = \"rover\"\nplugins = [\"rover\"]\ntick_hz = 60\n",
    )
    .unwrap();

    let buggy = dir.0.join("buggy.toml");
    fs::write(
        &buggy,
        r#"
name = "rover_bug"

[sim]
game = "game.toml"
seed = 1
ticks = 240

[sim.set]
"mission.fault" = true

[[sim.invariant]]
kind = "above_floor"
path = "rover[*].pos[1]"
min = -5.0
"#,
    )
    .unwrap();

    let repro_path = dir.0.join("nested").join("repro.toml");
    let fuzz_out = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            buggy.to_str().unwrap(),
            "--seeds",
            "30",
            "--ticks",
            "240",
            "--rate",
            "12.0",
            "--out-repro",
            repro_path.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(fuzz_out["ok"], false, "fuzz must detect planted rover bug");
    assert_eq!(fuzz_out["code"], "E-INVARIANT");
    assert!(fuzz_out["shrunk_events"].as_u64().unwrap() <= 3);
    assert!(repro_path.is_file());

    // Generated `repro.toml` uses a portable relative path (`../game.toml`) rather than an absolute host path.
    let repro_text = fs::read_to_string(&repro_path).unwrap();
    let repro_parsed: toml::Value = toml::from_str(&repro_text).unwrap();
    assert_eq!(repro_parsed["sim"]["game"].as_str(), Some("../game.toml"));

    // `--out-repro` writes a fully self-contained scenario (including `[sim.set]`,
    // relative `game`, invariants, and shrunk inputs) that reproduces with ZERO extra flags
    // and matches `fuzz`'s shrunk `failure.tick`!
    let repro_run = exec(&ROVER_GAME, &s(&["run", repro_path.to_str().unwrap()])).unwrap();
    assert_eq!(
        repro_run["ok"], false,
        "generated repro.toml must reproduce the exact invariant failure directly: {repro_run}"
    );
    assert_eq!(repro_run["code"], "E-INVARIANT");
    assert_eq!(
        fuzz_out["failure"]["tick"], repro_run["invariants"][0]["first"]["tick"],
        "fuzz failure.tick must reflect the shrunk input trace, not the unshrunk trace"
    );
}

#[test]
fn dogfood1_ux_contracts_replay_scenario_diff_world_describe_game_file_and_codes() {
    let dir = TempDir::new("dogfood1_ux");
    let game_toml = dir.0.join("game.toml");
    fs::write(
        &game_toml,
        r#"
name = "rover_game"
doc = "Rover game manifest"
plugins = ["rover"]
tick_hz = 60

[set]
"mission.samples" = 5
"#,
    )
    .unwrap();

    // 1. Dynamic binary name in `help` and `describe`, plus `game_file` metadata on `describe --game`
    let help = exec(&ROVER_GAME, &s(&["help"])).unwrap();
    assert!(
        help["commands"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["usage"].as_str().unwrap().starts_with("rover-cli "))
    );
    assert!(
        help["hint"]
            .as_str()
            .unwrap()
            .contains("rover-cli describe")
    );

    let desc = exec(
        &ROVER_GAME,
        &s(&["describe", "--game", game_toml.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(desc["game_file"]["name"], "rover_game");
    assert_eq!(desc["game_file"]["tick_hz"], 60);
    assert_eq!(desc["game_file"]["set"]["mission.samples"], 5);
    assert!(
        desc["commands"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["usage"].as_str().unwrap().starts_with("rover-cli "))
    );

    // 2. `replay --scenario` reproduces a scenario with `[sim.set]` and default ticks without extra flags
    let sc_path = dir.0.join("with_set.toml");
    fs::write(
        &sc_path,
        r#"
name = "with_set"
[sim]
game = "game.toml"
seed = 11
ticks = 60
input = [
  { tick = 5, press = "thrust", hold = 10 },
  { tick = 10, command = "drive_cmd", data = { gear = "High", throttle = 2.0, arm = false } },
]
[sim.set]
"mission.samples" = 40
"#,
    )
    .unwrap();

    let rec_in = dir.0.join("rec.json");
    let run_out = exec(
        &ROVER_GAME,
        &s(&[
            "run",
            sc_path.to_str().unwrap(),
            "--record-inputs",
            rec_in.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(run_out["ok"], true);
    let expected_hash = run_out["hash"].as_str().unwrap().to_string();

    let replay_sc = exec(
        &ROVER_GAME,
        &s(&[
            "replay",
            rec_in.to_str().unwrap(),
            "--scenario",
            sc_path.to_str().unwrap(),
            "--expect-hash",
            &expected_hash,
        ]),
    )
    .unwrap();
    assert_eq!(replay_sc["ok"], true, "{replay_sc}");
    assert_eq!(replay_sc["ticks"], 60);
    assert_eq!(replay_sc["hash"], expected_hash);

    // Replaying with `--game` (missing scenario's `[sim.set]`) returns ok=false, code=E-DETERMINISM, and hint!
    let replay_mismatch = exec(
        &ROVER_GAME,
        &s(&[
            "replay",
            rec_in.to_str().unwrap(),
            "--game",
            game_toml.to_str().unwrap(),
            "--ticks",
            "60",
            "--expect-hash",
            &expected_hash,
        ]),
    )
    .unwrap();
    assert_eq!(replay_mismatch["ok"], false);
    assert_eq!(replay_mismatch["code"], "E-DETERMINISM");
    assert!(
        replay_mismatch["hint"]
            .as_str()
            .unwrap()
            .contains("--scenario")
    );

    // `--scenario` cannot be combined with `--game` or `--plugin`
    assert_eq!(
        exec(
            &ROVER_GAME,
            &s(&[
                "replay",
                rec_in.to_str().unwrap(),
                "--scenario",
                sc_path.to_str().unwrap(),
                "--game",
                game_toml.to_str().unwrap(),
            ])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );

    // Replaying a 60 Hz record against a 120 Hz game.toml must fail `check_app` with `E-PATH`!
    let game_120 = dir.0.join("game_120.toml");
    fs::write(
        &game_120,
        "name = \"rover_120\"\nplugins = [\"rover\"]\ntick_hz = 120\n",
    )
    .unwrap();
    assert_eq!(
        exec(
            &ROVER_GAME,
            &s(&[
                "replay",
                rec_in.to_str().unwrap(),
                "--game",
                game_120.to_str().unwrap(),
            ])
        )
        .unwrap_err()
        .code,
        "E-PATH"
    );

    // 3. `diff` with different seeds emits `code: "E-DETERMINISM"`, `first.path == "seed"`, AND `first_world_diff`!
    let diff_seeds = exec(
        &ROVER_GAME,
        &s(&[
            "diff",
            sc_path.to_str().unwrap(),
            sc_path.to_str().unwrap(),
            "--seed-a",
            "1",
            "--seed-b",
            "2",
        ]),
    )
    .unwrap();
    assert_eq!(diff_seeds["ok"], false);
    assert_eq!(diff_seeds["code"], "E-DETERMINISM");
    assert_eq!(diff_seeds["first"]["path"], "seed");
    assert!(
        diff_seeds["first_world_diff"]["path"]
            .as_str()
            .unwrap()
            .starts_with("rover["),
        "expected first_world_diff to pinpoint reflected world state, got {diff_seeds}"
    );
}

#[test]
fn skill_md_matches_real_ctx_api_and_parse_cli_value_edge_cases() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let skill_path = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("skills/scrim/SKILL.md");
    let skill = fs::read_to_string(&skill_path).unwrap();
    assert!(
        !skill.contains("ctx.entity("),
        "SKILL.md must not reference nonexistent `ctx.entity(e)`"
    );
    assert!(
        skill.contains("ctx.rng_key().entity(e)"),
        "SKILL.md must document `ctx.rng_key().entity(e)`"
    );

    // P2-4: `parse_cli_value` canonicalizes `-0.0` to `+0.0` and rejects malformed numeric tokens.
    let zero = parse_cli_value("-0.0").unwrap();
    let f = zero.as_f64().unwrap();
    assert_eq!(f.to_bits(), 0.0_f64.to_bits());
    for bad in ["1e309", "-1e999", "NaN", "Infinity", ".5", "+1"] {
        assert_eq!(
            parse_cli_value(bad).unwrap_err().code,
            "E-USAGE",
            "expected E-USAGE for `{bad}`"
        );
    }

    // P2-5: degenerate local runner paths `./` and `./.` rejected as E-SCENARIO.
    let dir = TempDir::new("bad_local_runner");
    for (fname, runner) in [("dot_slash.toml", "./"), ("dot_slash_dot.toml", "./.")] {
        let p = dir.0.join(fname);
        fs::write(&p, format!("name = \"x\"\nrunner = \"{runner}\"\n")).unwrap();
        assert_eq!(load_game(&p).unwrap_err().code, "E-SCENARIO");
    }

    // P2-6: tick-0-only determinism spec and `--record` with empty `record_channels` fail fast.
    let gt = dir.0.join("game.toml");
    fs::write(&gt, "name = \"r\"\nplugins = [\"rover\"]\n").unwrap();
    let det0 = dir.0.join("det0.toml");
    fs::write(
        &det0,
        "[sim]\ngame = \"game.toml\"\nticks = 10\n[sim.determinism]\nat = [0]\nrates = [30, 60]\n",
    )
    .unwrap();
    assert_eq!(
        exec(&ROVER_GAME, &s(&["run", det0.to_str().unwrap(), "--det"]))
            .unwrap_err()
            .code,
        "E-SCENARIO"
    );
    let no_ch = dir.0.join("no_ch.toml");
    fs::write(&no_ch, "[sim]\ngame = \"game.toml\"\nticks = 5\n").unwrap();
    let rec_out = dir.0.join("never.rec");
    assert_eq!(
        exec(
            &ROVER_GAME,
            &s(&[
                "run",
                no_ch.to_str().unwrap(),
                "--record",
                rec_out.to_str().unwrap()
            ])
        )
        .unwrap_err()
        .code,
        "E-SCENARIO"
    );
}

#[test]
fn fuzz_rejects_zero_samples_zero_ticks_zero_targets_and_preserves_repro_errors() {
    let dir = TempDir::new("fuzz_edges");
    let gt = dir.0.join("game.toml");
    fs::write(
        &gt,
        "name = \"rover\"\nplugins = [\"rover\"]\ntick_hz = 60\n",
    )
    .unwrap();
    let base_sc = dir.0.join("base.toml");
    fs::write(&base_sc, "[sim]\ngame = \"game.toml\"\nticks = 20\n").unwrap();

    // P1-2(a): `--invariant` with `from_tick > ticks` records 0 samples -> MUST fail with ok=false, E-INVARIANT!
    let vac = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            base_sc.to_str().unwrap(),
            "--seeds",
            "2",
            "--ticks",
            "20",
            "--invariant",
            "above_floor:path=rover[*].pos[1],min=0.0,from_tick=500",
        ]),
    )
    .unwrap();
    assert_eq!(vac["ok"], false, "{vac}");
    assert_eq!(vac["code"], "E-INVARIANT");
    assert_eq!(vac["failure"]["kind"], "vacuous_invariant");
    assert_eq!(vac["failure"]["report"]["samples"], 0);

    // P1-2(b): `--ticks 0` rejected with E-USAGE; scenario `ticks = 0` rejected with E-SCENARIO.
    assert_eq!(
        exec(
            &ROVER_GAME,
            &s(&["fuzz", base_sc.to_str().unwrap(), "--ticks", "0"])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );
    let zero_sc = dir.0.join("zero_ticks.toml");
    fs::write(&zero_sc, "[sim]\ngame = \"game.toml\"\nticks = 0\n").unwrap();
    assert_eq!(
        exec(&ROVER_GAME, &s(&["fuzz", zero_sc.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-SCENARIO"
    );

    // P1-2(c): app with 0 actions and 0 commands rejected with E-SCENARIO.
    let passive_sc = dir.0.join("passive.toml");
    fs::write(&passive_sc, "[sim]\nplugins = [\"passive\"]\nticks = 10\n").unwrap();
    assert_eq!(
        exec(&PASSIVE_GAME, &s(&["fuzz", passive_sc.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-SCENARIO"
    );

    // P2-1 & P2-2: `--shrink-budget 0` does 0 shrinking, and `--start-seed > i64::MAX` preserves failure report.
    let buggy = dir.0.join("buggy.toml");
    fs::write(
        &buggy,
        r#"
[sim]
game = "game.toml"
ticks = 240
[sim.set]
"mission.fault" = true
[[sim.invariant]]
kind = "above_floor"
path = "rover[*].pos[1]"
min = -5.0
"#,
    )
    .unwrap();
    let no_budget = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            buggy.to_str().unwrap(),
            "--seeds",
            "30",
            "--rate",
            "12.0",
            "--shrink-budget",
            "0",
        ]),
    )
    .unwrap();
    assert_eq!(no_budget["ok"], false);
    assert_eq!(no_budget["original_events"], no_budget["shrunk_events"]);

    let huge_repro = dir.0.join("huge_repro.toml");
    let huge = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            buggy.to_str().unwrap(),
            "--seeds",
            "30",
            "--start-seed",
            "9223372036854775808",
            "--rate",
            "12.0",
            "--out-repro",
            huge_repro.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(huge["ok"], false);
    assert!(huge["failure"].is_object());
    assert!(
        huge["repro_file_error"]
            .as_str()
            .unwrap()
            .contains("i64::MAX")
    );
}

#[test]
fn fuzz_repro_preserves_game_schedule_add_without_duplication_and_keeps_before_edges() {
    let dir = TempDir::new("fuzz_sched_repro");
    let gt = dir.0.join("game.toml");
    fs::write(
        &gt,
        r#"
name = "rover_sched"
plugins = ["rover"]
tick_hz = 60

[[schedule.add]]
name = "rover::pre_game"
before = ["rover::step"]
"#,
    )
    .unwrap();

    let sc = dir.0.join("sc.toml");
    fs::write(
        &sc,
        r#"
name = "sched_bug"
[sim]
game = "game.toml"
ticks = 240

[[sim.schedule.add]]
name = "rover::pre_sc"
before = ["rover::step"]

[sim.set]
"mission.fault" = true

[[sim.invariant]]
kind = "above_floor"
path = "rover[*].pos[1]"
min = -5.0
"#,
    )
    .unwrap();

    let repro = dir.0.join("repro.toml");
    let fuzz_out = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            sc.to_str().unwrap(),
            "--seeds",
            "30",
            "--rate",
            "12.0",
            "--out-repro",
            repro.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(fuzz_out["ok"], false, "{fuzz_out}");
    let repro_text = fs::read_to_string(&repro).unwrap();
    // Must keep `rover::pre_sc` with `before = ["rover::step"]` and MUST NOT duplicate `rover::pre_game`!
    assert!(
        repro_text.contains("rover::pre_sc") && repro_text.contains("before"),
        "{repro_text}"
    );
    assert!(
        !repro_text.contains("rover::pre_game"),
        "game.toml schedule.add must not be duplicated into repro.toml:\n{repro_text}"
    );

    let run_repro = exec(&ROVER_GAME, &s(&["run", repro.to_str().unwrap()])).unwrap();
    assert_eq!(run_repro["ok"], false, "{run_repro}");
    assert_eq!(run_repro["code"], "E-INVARIANT");
}

#[test]
fn diff_rejects_inapplicable_flags_in_scenario_and_snapshot_modes() {
    let dir = TempDir::new("diff_flags");
    let gt = dir.0.join("game.toml");
    fs::write(&gt, "name = \"r\"\nplugins = [\"rover\"]\n").unwrap();
    let sc = dir.0.join("s.toml");
    fs::write(&sc, "[sim]\ngame = \"game.toml\"\nticks = 5\n").unwrap();
    let snap = dir.0.join("s.bin");
    exec(
        &ROVER_GAME,
        &s(&[
            "run",
            sc.to_str().unwrap(),
            "--snapshot",
            snap.to_str().unwrap(),
        ]),
    )
    .unwrap();

    for bad in [
        s(&[
            "diff",
            sc.to_str().unwrap(),
            sc.to_str().unwrap(),
            "--game",
            gt.to_str().unwrap(),
        ]),
        s(&[
            "diff",
            sc.to_str().unwrap(),
            sc.to_str().unwrap(),
            "--plugin",
            "rover",
        ]),
        s(&[
            "diff",
            snap.to_str().unwrap(),
            snap.to_str().unwrap(),
            "--game",
            gt.to_str().unwrap(),
            "--ticks",
            "5",
        ]),
        s(&[
            "diff",
            snap.to_str().unwrap(),
            snap.to_str().unwrap(),
            "--game",
            gt.to_str().unwrap(),
            "--seed-a",
            "1",
        ]),
        s(&[
            "diff",
            snap.to_str().unwrap(),
            snap.to_str().unwrap(),
            "--game",
            gt.to_str().unwrap(),
            "--set-a",
            "mission.samples=1",
        ]),
    ] {
        let err = exec(&ROVER_GAME, &bad).unwrap_err();
        assert_eq!(
            err.code, "E-USAGE",
            "expected E-USAGE for {bad:?}, got {err:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn test_discovery_rejects_symlink_loops() {
    use std::os::unix::fs::symlink;

    // A self-referential link must fail cleanly instead of recursing forever.
    let loop_dir = TempDir::new("sc_symlink_loop");
    fs::write(
        loop_dir.0.join("ok.toml"),
        "[sim]\nplugins = [\"rover\"]\nticks = 3\n",
    )
    .unwrap();
    symlink(&loop_dir.0, loop_dir.0.join("loop")).unwrap();
    let err = exec(&ROVER_GAME, &s(&["test", loop_dir.0.to_str().unwrap()])).unwrap_err();
    assert_eq!(err.code, "E-SCENARIO");
}

#[test]
fn test_discovery_runs_unicode_scenarios() {
    let dir = TempDir::new("sc_unicode");
    fs::write(
        dir.0.join("café 雪.toml"),
        "[sim]\nplugins = [\"rover\"]\nticks = 3\n",
    )
    .unwrap();
    let out = exec(&ROVER_GAME, &s(&["test", dir.0.to_str().unwrap()])).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["total"], 1);
    assert_eq!(out["passed"], 1);
}

#[cfg(unix)]
#[test]
fn test_discovery_runs_non_utf8_scenarios_where_supported() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let dir = TempDir::new("sc_non_utf8");
    let path = dir.0.join(OsString::from_vec(b"\xffweird.toml".to_vec()));
    if let Err(err) = fs::write(&path, "[sim]\nplugins = [\"rover\"]\nticks = 3\n") {
        // APFS rejects invalid UTF-8 at file creation. Still exercise byte
        // paths on volumes that accept them, and fail on any other I/O error.
        #[cfg(target_vendor = "apple")]
        const DARWIN_EILSEQ: i32 = 92;
        #[cfg(target_vendor = "apple")]
        if err.raw_os_error() == Some(DARWIN_EILSEQ) {
            eprintln!("filesystem rejected non-UTF-8 scenario name (Darwin EILSEQ)");
            return;
        }
        panic!("writing non-UTF-8 scenario fixture: {err}");
    }
    let out = exec(&ROVER_GAME, &s(&["test", dir.0.to_str().unwrap()])).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["total"], 1);
    assert_eq!(out["passed"], 1);
}

#[test]
fn runner_delegation_security_loop_guard_and_error_forwarding() {
    let dir = TempDir::new("delegate_sec");
    let game_toml = dir.0.join("game.toml");
    fs::write(
        &game_toml,
        "name = \"missing_runner\"\nplugins = [\"rover\"]\n",
    )
    .unwrap();
    let sc = dir.0.join("s.toml");
    fs::write(&sc, "[sim]\ngame = \"game.toml\"\nticks = 5\n").unwrap();

    // 1. Bare engine binary (`Game::ENGINE`) lacks `rover` plugin and `game.toml` declares no runner -> E-SCENARIO
    let err = exec(&Game::ENGINE, &s(&["run", sc.to_str().unwrap()])).unwrap_err();
    assert_eq!(err.code, "E-SCENARIO");
    assert!(err.message.contains("rover"));

    // 2. Local relative runner that does not exist fails cleanly with E-RUNNER
    let game_bad_local = dir.0.join("game_local.toml");
    fs::write(
        &game_bad_local,
        "name = \"bad_local\"\nplugins = [\"rover\"]\nrunner = \"./does_not_exist\"\n",
    )
    .unwrap();
    let sc_local = dir.0.join("s_local.toml");
    fs::write(&sc_local, "[sim]\ngame = \"game_local.toml\"\nticks = 5\n").unwrap();
    let err_local = exec(&Game::ENGINE, &s(&["run", sc_local.to_str().unwrap()])).unwrap_err();
    assert_eq!(err_local.code, "E-RUNNER");

    // 3. P1-6: named game.toml declares `rover` + runner, but scenario asks for `missing_xyz`
    // -> must fail immediately with E-SCENARIO without invoking runner!
    let sc_missing_plug = dir.0.join("s_missing_plug.toml");
    fs::write(
        &sc_missing_plug,
        "[sim]\ngame = \"game_local.toml\"\nplugins = [\"missing_xyz\"]\nticks = 5\n",
    )
    .unwrap();
    let err_missing = exec(
        &Game::ENGINE,
        &s(&["run", sc_missing_plug.to_str().unwrap()]),
    )
    .unwrap_err();
    assert_eq!(err_missing.code, "E-SCENARIO");
    assert!(err_missing.message.contains("missing_xyz"));

    // 4. Unnamed delegation into enclosing `game.toml` with runtime settings (`tick_hz = 60`) fails E-SCENARIO!
    let unnamed_dir = TempDir::new("unnamed_runtime_settings");
    fs::write(
        unnamed_dir.0.join("game.toml"),
        "name = \"u\"\nplugins = [\"rover\"]\nrunner = \"./fake\"\ntick_hz = 60\n",
    )
    .unwrap();
    let sc_unnamed = unnamed_dir.0.join("s.toml");
    fs::write(&sc_unnamed, "[sim]\nplugins = [\"rover\"]\nticks = 5\n").unwrap();
    let err_unnamed = exec(&Game::ENGINE, &s(&["run", sc_unnamed.to_str().unwrap()])).unwrap_err();
    assert_eq!(err_unnamed.code, "E-SCENARIO");
    assert!(err_unnamed.message.contains("game ="));

    // 5. Directory runner target fails cleanly with E-RUNNER.
    let sub = dir.0.join("subdir");
    fs::create_dir_all(&sub).unwrap();
    let game_dir_runner = dir.0.join("game_dir.toml");
    fs::write(
        &game_dir_runner,
        "name = \"dir_runner\"\nplugins = [\"rover\"]\nrunner = \"./subdir\"\n",
    )
    .unwrap();
    let sc_dir = dir.0.join("s_dir.toml");
    fs::write(&sc_dir, "[sim]\ngame = \"game_dir.toml\"\nticks = 5\n").unwrap();
    assert_eq!(
        exec(&Game::ENGINE, &s(&["run", sc_dir.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-RUNNER"
    );

    // 5b. Portable `game.toml` runner validation rejects Windows backslashes and drive prefixes on ALL OSes,
    //     and direct `Host::resolve_runner` rejects `\` paths cleanly with E-RUNNER (never invoking `cargo`).
    for bad_runner in [
        r".\foo.exe",
        r"..\escape.exe",
        r"C:\Windows\cmd.exe",
        "C:rel/cmd.exe",
    ] {
        let gpath = dir.0.join("bad_runner_win.toml");
        fs::write(
            &gpath,
            format!("name = \"badwin\"\nplugins = [\"rover\"]\nrunner = {bad_runner:?}\n"),
        )
        .unwrap();
        assert_eq!(
            scrim::load_game(&gpath).unwrap_err().code,
            "E-SCENARIO",
            "expected load_game to reject runner {bad_runner:?}"
        );
    }
    let mut direct_host = Host::new(&Game::ENGINE);
    let bs_err = direct_host
        .resolve_runner(&game_toml, r".\missing_bin")
        .unwrap_err();
    assert_eq!(bs_err.code, "E-RUNNER");
    assert!(
        !bs_err.message.contains("cargo build"),
        "resolve_runner must not invoke cargo for backslash path: {bs_err:?}"
    );

    // 5c. `SCRIM_DELEGATE_DEPTH` loop guard and malformed env run on ALL OSes (checked before spawning runner).
    {
        let scrim_exe = env!("CARGO_BIN_EXE_scrim");
        for (depth_val, expected_substr) in [
            ("2", "delegation loop detected"),
            ("not_a_num", "expected non-negative integer"),
        ] {
            let out = std::process::Command::new(scrim_exe)
                .args(["run", sc_dir.to_str().unwrap()])
                .env(scrim::DELEGATE_DEPTH_ENV, depth_val)
                .output()
                .unwrap();
            assert!(!out.status.success());
            let stderr: Value = serde_json::from_slice(&out.stderr).unwrap();
            assert_eq!(stderr["code"], "E-RUNNER");
            assert!(
                stderr["error"].as_str().unwrap().contains(expected_substr),
                "unexpected stderr for depth={depth_val}: {stderr}"
            );
        }
    }

    // 5d. `replace_file` rejects trailing `/` and `\` directory-like paths cleanly with E-IO.
    assert_eq!(
        scrim::replace_file(std::path::Path::new(&format!("{}/", dir.0.display())), b"x")
            .unwrap_err()
            .code,
        "E-IO"
    );
    assert_eq!(
        scrim::replace_file(
            std::path::Path::new(&format!("{}\\", dir.0.display())),
            b"x"
        )
        .unwrap_err()
        .code,
        "E-IO"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};

        // 6. Real symlink escape outside game dir is blocked with E-RUNNER.
        let outside = TempDir::new("outside_target");
        let outside_bin = outside.0.join("escape.sh");
        fs::write(&outside_bin, "#!/bin/sh\necho '{\"ok\":true}'\n").unwrap();
        fs::set_permissions(&outside_bin, fs::Permissions::from_mode(0o755)).unwrap();
        symlink(&outside_bin, dir.0.join("link_escape")).unwrap();
        let game_sym = dir.0.join("game_sym.toml");
        fs::write(
            &game_sym,
            "name = \"sym\"\nplugins = [\"rover\"]\nrunner = \"./link_escape\"\n",
        )
        .unwrap();
        let sc_sym = dir.0.join("s_sym.toml");
        fs::write(&sc_sym, "[sim]\ngame = \"game_sym.toml\"\nticks = 5\n").unwrap();
        let err_sym = exec(&Game::ENGINE, &s(&["run", sc_sym.to_str().unwrap()])).unwrap_err();
        assert_eq!(err_sym.code, "E-RUNNER");
        assert!(err_sym.message.contains("outside game directory"));

        // 7. Symlinked `game.toml` rejected by `load_game_if_present`.
        let sym_game_dir = TempDir::new("sym_game_toml");
        symlink(&game_toml, sym_game_dir.0.join("game.toml")).unwrap();
        assert_eq!(
            scrim::load_game_if_present(&sym_game_dir.0.join("game.toml"))
                .unwrap_err()
                .code,
            "E-SCENARIO"
        );

        // 8. Mock runner returning non-JSON stdout -> E-RUNNER.
        let bad_json_bin = dir.0.join("bad_json.sh");
        fs::write(&bad_json_bin, "#!/bin/sh\necho 'not json at all'\n").unwrap();
        fs::set_permissions(&bad_json_bin, fs::Permissions::from_mode(0o755)).unwrap();
        let game_bad_json = dir.0.join("game_bad_json.toml");
        fs::write(
            &game_bad_json,
            "name = \"bj\"\nplugins = [\"rover\"]\nrunner = \"./bad_json.sh\"\n",
        )
        .unwrap();
        let sc_bj = dir.0.join("s_bj.toml");
        fs::write(&sc_bj, "[sim]\ngame = \"game_bad_json.toml\"\nticks = 5\n").unwrap();
        let err_bj = exec(&Game::ENGINE, &s(&["run", sc_bj.to_str().unwrap()])).unwrap_err();
        assert_eq!(err_bj.code, "E-RUNNER");
        assert!(err_bj.message.contains("non-JSON"));

        // 9. Mock runner returning structured stderr JSON error propagates its exact code (e.g. E-MATH).
        let err_bin = dir.0.join("err_runner.sh");
        fs::write(
            &err_bin,
            "#!/bin/sh\necho '{\"ok\":false,\"code\":\"E-MATH\",\"error\":\"domain boom\"}' >&2\nexit 1\n",
        )
        .unwrap();
        fs::set_permissions(&err_bin, fs::Permissions::from_mode(0o755)).unwrap();
        let game_err_bin = dir.0.join("game_err_bin.toml");
        fs::write(
            &game_err_bin,
            "name = \"eb\"\nplugins = [\"rover\"]\nrunner = \"./err_runner.sh\"\n",
        )
        .unwrap();
        let sc_eb = dir.0.join("s_eb.toml");
        fs::write(&sc_eb, "[sim]\ngame = \"game_err_bin.toml\"\nticks = 5\n").unwrap();
        let err_fwd = exec(&Game::ENGINE, &s(&["run", sc_eb.to_str().unwrap()])).unwrap_err();
        assert_eq!(err_fwd.code, "E-MATH");
        assert_eq!(err_fwd.message, "domain boom");
    }
}

scrim_core::reflect! {
    struct BigBlob {
        data: Vec<u8> = Vec::new(),
        count: u32 = 0,
    }
}

scrim_core::reflect! {
    struct BlobEvent {
        tick_index: u32 = 0,
    }
}

fn big_blob_init(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    ctx.res_mut::<BigBlob>()?.data = vec![7u8; 20 * 1024];
    Ok(())
}

fn big_blob_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut blob = ctx.res_mut::<BigBlob>()?;
    if let Some(first) = blob.data.first_mut() {
        *first = first.wrapping_add(1);
    }
    blob.count = blob.count.saturating_add(1);
    let idx = blob.count;
    drop(blob);
    ctx.send(BlobEvent { tick_index: idx })?;
    Ok(())
}

fn big_blob_build(app: &mut App) {
    app.resource(BigBlob::default()).event::<BlobEvent>();
    app.system("blob::init", big_blob_init).writes::<BigBlob>();
    app.system("blob::step", big_blob_step)
        .writes::<BigBlob>()
        .emits::<BlobEvent>();
    app.schedule(
        r#"
        startup = ["blob::init"]
        [[tick]]
        name = "blob::step"
        "#,
    )
    .unwrap();
}

static BIG_BLOB_PLUGIN: Plugin = Plugin {
    name: "big_blob",
    doc: "Writes a >16 KiB reflected resource and emits BlobEvent every tick.",
    build: big_blob_build,
    methods: &[],
    assertions: &[],
};

static BIG_BLOB_GAME: Game = Game {
    name: "blob-sim",
    doc: "Write-cost and event telemetry test game",
    plugins: &[&BIG_BLOB_PLUGIN],
    verbs: &[],
    root: ".",
};

#[test]
fn run_emits_perf_telemetry_write_costs_and_keeps_hash_only_minimal() {
    let dir = TempDir::new("telemetry_run");
    let sc = dir.0.join("rover.toml");
    fs::write(&sc, "[sim]\nplugins = [\"rover\"]\nseed = 7\nticks = 10\n").unwrap();

    let full = exec(&ROVER_GAME, &s(&["run", sc.to_str().unwrap()])).unwrap();
    assert_eq!(full["ok"], true, "{full}");
    assert!(full["wall_ms"].as_f64().unwrap() >= 0.0);
    assert!(full["ticks_per_s"].as_f64().unwrap() >= 0.0);
    let systems = full["systems"].as_array().unwrap();
    assert!(!systems.is_empty());
    assert_eq!(systems[0]["ticks"], 10);
    assert!(full.get("write_costs").is_none());

    let hash_only = exec(
        &ROVER_GAME,
        &s(&["run", sc.to_str().unwrap(), "--hash-only"]),
    )
    .unwrap();
    assert_eq!(hash_only["ok"], true);
    assert_eq!(hash_only["hash"], full["hash"]);
    assert!(hash_only.get("wall_ms").is_none());
    assert!(hash_only.get("ticks_per_s").is_none());
    assert!(hash_only.get("systems").is_none());
    assert!(hash_only.get("write_costs").is_none());

    let sc_big = dir.0.join("big.toml");
    fs::write(
        &sc_big,
        "[sim]\nplugins = [\"big_blob\"]\nseed = 0\nticks = 4\n",
    )
    .unwrap();
    let big_rep = exec(&BIG_BLOB_GAME, &s(&["run", sc_big.to_str().unwrap()])).unwrap();
    assert_eq!(big_rep["ok"], true, "{big_rep}");
    let wc = big_rep["write_costs"]
        .as_array()
        .expect("large reflected resource must emit write_costs warning");
    assert_eq!(wc.len(), 1);
    assert!(
        wc[0]["warning"]
            .as_str()
            .unwrap()
            .starts_with("W-BIG-REFLECTED-WRITE"),
        "unexpected warning: {wc:?}"
    );
}

#[test]
fn run_multi_seed_events_cadence_and_trace_contracts() {
    let dir = TempDir::new("run_diag");
    let sc = dir.0.join("blob_diag.toml");
    fs::write(
        &sc,
        r#"
name = "diag"
[sim]
plugins = ["big_blob"]
seed = 10
ticks = 9
"#,
    )
    .unwrap();

    // 1. --seeds N runs N consecutive seeds and aggregates counts & wall_ms.
    let sweep = exec(
        &BIG_BLOB_GAME,
        &s(&["run", sc.to_str().unwrap(), "--seed", "10", "--seeds", "3"]),
    )
    .unwrap();
    assert_eq!(sweep["ok"], true, "{sweep}");
    assert_eq!(sweep["start_seed"], 10);
    assert_eq!(sweep["seeds"], 3);
    assert_eq!(sweep["passed"], 3);
    assert_eq!(sweep["failed"], 0);
    let runs = sweep["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 3);
    assert_eq!(runs[0]["seed"], 10);
    assert_eq!(runs[1]["seed"], 11);
    assert_eq!(runs[2]["seed"], 12);

    // 2. --events + --every 3 + --print + --trace captures ALL events and sampled JSONL trace.
    let trace_path = dir.0.join("trace.jsonl");
    let out = exec(
        &BIG_BLOB_GAME,
        &s(&[
            "run",
            sc.to_str().unwrap(),
            "--events",
            "--every",
            "3",
            "--print",
            "big_blob.count",
            "--trace",
            trace_path.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["printed"]["big_blob.count"], 9);
    let samples = out["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 3);
    assert_eq!(samples[0]["tick"], 3);
    assert_eq!(samples[0]["values"]["big_blob.count"], 3);
    assert_eq!(samples[1]["tick"], 6);
    assert_eq!(samples[2]["tick"], 9);
    // Events on ALL 9 ticks are captured even though cadence is 3.
    let events = out["events"].as_array().unwrap();
    assert_eq!(
        events.len(),
        9,
        "expected all 9 BlobEvent entries: {events:?}"
    );
    assert_eq!(events[0]["tick"], 1);
    assert_eq!(events[0]["event"], "blob_event");
    assert_eq!(events[0]["data"]["tick_index"], 1);
    assert_eq!(events[8]["tick"], 9);
    assert_eq!(out["events_total"], 9);
    assert!(out.get("events_truncated").is_none());
    assert_eq!(out["artifacts"]["trace"]["lines"], 3);

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let trace_lines: Vec<Value> = trace_text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(trace_lines.len(), 3);
    assert_eq!(trace_lines[0]["tick"], 3);
    assert_eq!(trace_lines[2]["values"]["big_blob.count"], 9);
    // Every cadence row flushes the full window `(prev_tick, tick]`, so all 9 events appear in trace.jsonl.
    let total_trace_events: usize = trace_lines
        .iter()
        .map(|row| row["events"].as_array().unwrap().len())
        .sum();
    assert_eq!(total_trace_events, 9);
    assert_eq!(trace_lines[0]["events"].as_array().unwrap().len(), 3);
    assert_eq!(trace_lines[0]["events"][0]["tick"], 1);
    assert_eq!(trace_lines[2]["events"][2]["data"]["tick_index"], 9);

    // 3. --trace is still written atomically on E-INVARIANT failure, and --seeds 1 --trace works.
    let sc_fail = dir.0.join("fail.toml");
    fs::write(
        &sc_fail,
        r#"
[sim]
plugins = ["big_blob"]
ticks = 5
[[sim.expect]]
channel = "big_blob.count"
stat = "max"
above = 999.0
"#,
    )
    .unwrap();
    let fail_trace = dir.0.join("fail_trace.jsonl");
    let fail_out = exec(
        &BIG_BLOB_GAME,
        &s(&[
            "run",
            sc_fail.to_str().unwrap(),
            "--trace",
            fail_trace.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(fail_out["ok"], false);
    assert_eq!(fail_out["code"], "E-INVARIANT");
    assert_eq!(fs::read_to_string(&fail_trace).unwrap().lines().count(), 5);

    // --seeds > 1 with failing seeds aggregates ok=false, failed=2, code=E-INVARIANT.
    let fail_sweep = exec(
        &BIG_BLOB_GAME,
        &s(&["run", sc_fail.to_str().unwrap(), "--seeds", "2"]),
    )
    .unwrap();
    assert_eq!(fail_sweep["ok"], false);
    assert_eq!(fail_sweep["code"], "E-INVARIANT");
    assert_eq!(fail_sweep["passed"], 0);
    assert_eq!(fail_sweep["failed"], 2);

    // --seeds 1 with --trace is permitted and writes trace cleanly.
    let one_seed_trace = dir.0.join("one_seed.jsonl");
    let one_seed = exec(
        &BIG_BLOB_GAME,
        &s(&[
            "run",
            sc.to_str().unwrap(),
            "--seeds",
            "1",
            "--trace",
            one_seed_trace.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(one_seed["ok"], true);
    assert_eq!(one_seed["seeds"], 1);
    assert_eq!(
        fs::read_to_string(&one_seed_trace).unwrap().lines().count(),
        9
    );

    // ticks == 0 with --events --every 1 --print --trace emits tick-0 sample and trace line cleanly.
    let t0_trace = dir.0.join("t0.jsonl");
    let t0 = exec(
        &BIG_BLOB_GAME,
        &s(&[
            "run",
            sc.to_str().unwrap(),
            "--ticks",
            "0",
            "--events",
            "--every",
            "1",
            "--print",
            "big_blob.count",
            "--trace",
            t0_trace.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(t0["ok"], true);
    assert_eq!(t0["samples"].as_array().unwrap().len(), 1);
    assert_eq!(t0["samples"][0]["tick"], 0);
    assert_eq!(t0["events_total"], 0);
    assert_eq!(fs::read_to_string(&t0_trace).unwrap().lines().count(), 1);

    // --every N > ticks writes 0 trace lines without error.
    let gt_trace = dir.0.join("gt.jsonl");
    let gt = exec(
        &BIG_BLOB_GAME,
        &s(&[
            "run",
            sc.to_str().unwrap(),
            "--ticks",
            "5",
            "--every",
            "10",
            "--trace",
            gt_trace.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(gt["ok"], true);
    assert_eq!(gt["artifacts"]["trace"]["lines"], 0);

    // 4. Invalid flag combinations and typos fail fast with E-USAGE / E-PATH.
    let sc_s = sc.to_str().unwrap();
    let trace_s = trace_path.to_str().unwrap();
    for bad in [
        s(&["run", sc_s, "--seeds", "0"]),
        s(&[
            "run",
            sc_s,
            "--seed",
            "18446744073709551615",
            "--seeds",
            "2",
        ]),
        s(&["run", sc_s, "--seeds", "2", "--trace", trace_s]),
        s(&["run", sc_s, "--seeds", "2", "--snapshot", trace_s]),
        s(&["run", sc_s, "--every", "0", "--print", "big_blob.count"]),
        s(&["run", sc_s, "--every", "2"]),
        s(&["run", sc_s, "--print", ""]),
        s(&["run", sc_s, "--print", "big_blob.count,,big_blob.count"]),
        s(&["run", sc_s, "--hash-only", "--events"]),
        s(&["run", sc_s, "--hash-only", "--trace", trace_s]),
        s(&[
            "run",
            sc_s,
            "--hash-only",
            "--every",
            "2",
            "--print",
            "big_blob.count",
        ]),
        s(&["run", sc_s, "--trace", &format!("{}/", dir.0.display())]),
    ] {
        let err = exec(&BIG_BLOB_GAME, &bad).unwrap_err();
        assert_eq!(err.code, "E-USAGE", "for {bad:?}, got {err:?}");
    }

    let bad_path = exec(
        &BIG_BLOB_GAME,
        &s(&["run", sc_s, "--print", "big_blob.does_not_exist"]),
    )
    .unwrap_err();
    assert_eq!(bad_path.code, "E-PATH");
}

scrim_core::reflect! {
    struct LateUnit {
        hp: u32 = 10,
    }
}

scrim_core::reflect! {
    struct SpamEvent {
        seq: u32 = 0,
    }
}

fn late_spawn_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    if ctx.tick() == 1 {
        let e = ctx.spawn()?;
        ctx.insert(e, LateUnit { hp: 77 })?;
    }
    for seq in 0..2_501u32 {
        ctx.send(SpamEvent { seq })?;
    }
    Ok(())
}

fn late_spawn_build(app: &mut App) {
    app.component::<LateUnit>().event::<SpamEvent>();
    app.system("late::step", late_spawn_step)
        .writes::<LateUnit>()
        .emits::<SpamEvent>()
        .spawns();
    app.schedule("[[tick]]\nname = \"late::step\"\n").unwrap();
}

static LATE_PLUGIN: Plugin = Plugin {
    name: "late",
    doc: "Spawns LateUnit on tick 1 (not startup) and emits burst events.",
    build: late_spawn_build,
    methods: &[],
    assertions: &[],
};

static LATE_GAME: Game = Game {
    name: "late-sim",
    doc: "Dynamic spawn and event truncation regression game",
    plugins: &[&LATE_PLUGIN],
    verbs: &[],
    root: ".",
};

#[test]
fn run_supports_late_spawned_entity_print_and_enforces_event_truncation_cap() {
    let dir = TempDir::new("late_and_trunc");
    let sc = dir.0.join("late.toml");
    fs::write(&sc, "[sim]\nplugins = [\"late\"]\nticks = 4\n").unwrap();

    // 1. Entity 0 does not exist at tick 0 (spawns on tick 1): `--print late_unit[0].hp` MUST succeed!
    let ok = exec(
        &LATE_GAME,
        &s(&["run", sc.to_str().unwrap(), "--print", "late_unit[0].hp"]),
    )
    .unwrap();
    assert_eq!(ok["ok"], true, "{ok}");
    assert_eq!(ok["printed"]["late_unit[0].hp"], 77);

    // 2. Typo on a dynamically spawned component (`late_unit[0].bogus`) still fails pre-tick-0 with E-PATH.
    let bad = exec(
        &LATE_GAME,
        &s(&["run", sc.to_str().unwrap(), "--print", "late_unit[0].bogus"]),
    )
    .unwrap_err();
    assert_eq!(bad.code, "E-PATH");

    // 3. Burst events exceeding MAX_COLLECTED_EVENTS (4 * 2501 = 10_004 > 10_000) truncate cleanly.
    let trunc = exec(&LATE_GAME, &s(&["run", sc.to_str().unwrap(), "--events"])).unwrap();
    assert_eq!(trunc["ok"], true);
    assert_eq!(
        trunc["events"].as_array().unwrap().len(),
        scrim::MAX_COLLECTED_EVENTS
    );
    assert_eq!(trunc["events_total"], 10_004);
    assert_eq!(trunc["events_truncated"], true);
}

#[test]
fn plot_recording_stats_deterministic_png_and_error_guards() {
    let dir = TempDir::new("plot_cli");
    let sc = dir.0.join("rec_sc.toml");
    fs::write(
        &sc,
        r#"
[sim]
plugins = ["rover"]
seed = 5
ticks = 20
record_channels = ["rover[*].pos[0]", "mission.samples"]
input = [
  { tick = 2, press = "thrust", hold = 12 },
  { tick = 5, command = "drive_cmd", data = { gear = "High", throttle = 1.0, arm = false } },
]
"#,
    )
    .unwrap();
    let rec_path = dir.0.join("flight.rec");
    let run_out = exec(
        &ROVER_GAME,
        &s(&[
            "run",
            sc.to_str().unwrap(),
            "--record",
            rec_path.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(run_out["ok"], true, "{run_out}");

    // 1. Default `scrim plot <rec>` on bare `Game::ENGINE` emits per-channel stats.
    let stats_out = exec(&Game::ENGINE, &s(&["plot", rec_path.to_str().unwrap()])).unwrap();
    assert_eq!(stats_out["ok"], true, "{stats_out}");
    assert_eq!(stats_out["ticks"], 20);
    assert_eq!(stats_out["stats"].as_array().unwrap().len(), 2);
    assert!(stats_out.get("png").is_none());

    // 2. `--png` produces byte-identical RGBA8 PNG across repeated invocations.
    let png_a = dir.0.join("chart_a.png");
    let png_b = dir.0.join("chart_b.png");
    let p_a = exec(
        &Game::ENGINE,
        &s(&[
            "plot",
            rec_path.to_str().unwrap(),
            "--fields",
            "rover[*].pos[0],mission.samples",
            "--stats",
            "--png",
            png_a.to_str().unwrap(),
            "--width",
            "640",
            "--height",
            "320",
        ]),
    )
    .unwrap();
    let p_b = exec(
        &Game::ENGINE,
        &s(&[
            "plot",
            rec_path.to_str().unwrap(),
            "--fields",
            "rover[*].pos[0],mission.samples",
            "--png",
            png_b.to_str().unwrap(),
            "--width",
            "640",
            "--height",
            "320",
        ]),
    )
    .unwrap();
    assert_eq!(p_a["ok"], true, "{p_a}");
    assert_eq!(p_b["ok"], true, "{p_b}");
    assert_eq!(p_a["png"]["series"], 2);
    assert_eq!(p_a["png"]["non_finite_samples"], 0);
    assert!(p_b.get("stats").is_none());
    let bytes_a = fs::read(&png_a).unwrap();
    let bytes_b = fs::read(&png_b).unwrap();
    assert!(bytes_a.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(bytes_a, bytes_b, "scrim plot PNG must be byte-identical");

    // 3. Leading-dash filename works via `--`.
    let dash_rec = dir.0.join("-leading.rec");
    fs::copy(&rec_path, &dash_rec).unwrap();
    let dash_out = exec(
        &Game::ENGINE,
        &s(&["plot", "--", dash_rec.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(dash_out["ok"], true);

    // 4. Corrupt / truncated / trailing-byte recordings fail with E-SNAPSHOT.
    let bad_rec = dir.0.join("corrupt.rec");
    fs::write(&bad_rec, b"not a valid recording\n").unwrap();
    assert_eq!(
        exec(&Game::ENGINE, &s(&["plot", bad_rec.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    let mut with_trail = fs::read(&rec_path).unwrap();
    with_trail.push(0x99);
    let trail_rec = dir.0.join("trail.rec");
    fs::write(&trail_rec, &with_trail).unwrap();
    assert_eq!(
        exec(&Game::ENGINE, &s(&["plot", trail_rec.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 5. Validation guards: unknown field -> E-PATH, bad/duplicate flags/limits -> E-USAGE, dir/symlink -> E-IO.
    let rec_s = rec_path.to_str().unwrap();
    assert_eq!(
        exec(
            &Game::ENGINE,
            &s(&["plot", rec_s, "--fields", "no_such_ch"])
        )
        .unwrap_err()
        .code,
        "E-PATH"
    );
    for bad in [
        s(&["plot"]),
        s(&["plot", rec_s, "--bogus"]),
        s(&["plot", rec_s, "--fields", ""]),
        s(&[
            "plot",
            rec_s,
            "--fields",
            "rover[*].pos[0],,mission.samples",
        ]),
        s(&["plot", rec_s, "--fields", "rover[*].pos[0],rover[*].pos[0]"]),
        s(&["plot", rec_s, "--width", "100"]),
        s(&["plot", rec_s, "--height", "5000"]),
        s(&["plot", rec_s, "--width", "640", "--width", "800"]),
        s(&["plot", rec_s, "--height", "320", "--height", "480"]),
        s(&[
            "plot",
            rec_s,
            "--png",
            png_a.to_str().unwrap(),
            "--png",
            png_b.to_str().unwrap(),
        ]),
        s(&["plot", rec_s, "--png", &format!("{}/", dir.0.display())]),
    ] {
        let err = exec(&Game::ENGINE, &bad).unwrap_err();
        assert_eq!(err.code, "E-USAGE", "for {bad:?}, got {err:?}");
    }
    assert_eq!(
        exec(&Game::ENGINE, &s(&["plot", dir.0.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-IO"
    );

    // > 16 series with --png fails cleanly with E-USAGE advising --fields.
    let many_channels: Vec<String> = (0..17).map(|i| format!("c{i}")).collect();
    let many_rec = scrim_core::Recording::new(&many_channels, 1);
    let many_path = dir.0.join("many.rec");
    fs::write(&many_path, many_rec.to_bytes()).unwrap();
    assert_eq!(
        exec(
            &Game::ENGINE,
            &s(&[
                "plot",
                many_path.to_str().unwrap(),
                "--png",
                png_a.to_str().unwrap(),
            ]),
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );

    #[cfg(unix)]
    {
        let sym_rec = dir.0.join("sym.rec");
        std::os::unix::fs::symlink(&rec_path, &sym_rec).unwrap();
        assert_eq!(
            exec(&Game::ENGINE, &s(&["plot", sym_rec.to_str().unwrap()]))
                .unwrap_err()
                .code,
            "E-IO"
        );
    }
}

#[test]
fn declarative_scene_describe_run_det_replay_diff_and_fuzz_repro() {
    let dir = TempDir::new("scene_cli");
    let scenes_dir = dir.0.join("scenes");
    let scenarios_dir = dir.0.join("scenarios");
    fs::create_dir_all(&scenes_dir).unwrap();
    fs::create_dir_all(&scenarios_dir).unwrap();

    let base_scene = scenes_dir.join("base.toml");
    fs::write(
        &base_scene,
        r#"
name = "base_field"

[resources.mission]
samples = 10

[prefab.scout]
[prefab.scout.components.rover]
battery = 75.0
gear = "High"
"#,
    )
    .unwrap();

    let scene_a = scenes_dir.join("alpha.toml");
    fs::write(
        &scene_a,
        r#"
name = "alpha_field"
extends = "base.toml"

[[entity]]
name = "extra_scout"
prefab = "scout"
[entity.components.rover]
pos = [5.0, 2.0]
"#,
    )
    .unwrap();

    let scene_b = scenes_dir.join("beta.toml");
    fs::write(
        &scene_b,
        r#"
name = "beta_field"
extends = "base.toml"

[[entity]]
name = "extra_scout"
prefab = "scout"
[entity.components.rover]
pos = [9.0, 2.0]
"#,
    )
    .unwrap();

    let bad_scene = scenes_dir.join("bad.toml");
    fs::write(
        &bad_scene,
        "[[entity]]\nname = \"x\"\n[entity.components.nonexistent]\na = 1\n",
    )
    .unwrap();

    // 1. `describe scene` without file -> schema JSON + components/resources
    let d0 = exec(&ROVER_GAME, &s(&["describe", "scene"])).unwrap();
    assert_eq!(d0["ok"], true);
    assert_eq!(d0["topic"], "scene");
    assert_eq!(d0["schema"]["format"], "scrim-scene-v1");
    assert!(d0.get("scene").is_none());

    // 2. `describe scene <scene.toml>` -> validates and emits resolved scene + hash
    let d1 = exec(
        &ROVER_GAME,
        &s(&["describe", "scene", scene_a.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(d1["ok"], true);
    assert_eq!(d1["scene"]["name"], "alpha_field");
    assert_eq!(d1["scene"]["entity_count"], 1);
    assert_eq!(d1["scene"]["resources"]["mission"]["samples"], 10);

    // 3. `describe scene <bad.toml>` -> E-SCENE
    assert_eq!(
        exec(
            &ROVER_GAME,
            &s(&["describe", "scene", bad_scene.to_str().unwrap()]),
        )
        .unwrap_err()
        .code,
        "E-SCENE"
    );

    // 4. `run --det` + `--record-inputs` with `[sim] scene = "../scenes/alpha.toml"`
    let sc_a = scenarios_dir.join("a.toml");
    fs::write(
        &sc_a,
        r#"
name = "scene_a_run"
[sim]
plugins = ["rover"]
scene = "../scenes/alpha.toml"
seed = 5
ticks = 20

[sim.determinism]
at = [0, 10, 20]
rates = [30, 60]
parallel = [false, true]
replay = true
snapshot = true
"#,
    )
    .unwrap();

    let sc_b = scenarios_dir.join("b.toml");
    fs::write(
        &sc_b,
        r#"
name = "scene_b_run"
[sim]
plugins = ["rover"]
scene = "../scenes/beta.toml"
seed = 5
ticks = 20
"#,
    )
    .unwrap();

    let inputs_path = dir.0.join("inputs.json");
    let run_a = exec(
        &ROVER_GAME,
        &s(&[
            "run",
            sc_a.to_str().unwrap(),
            "--det",
            "--print",
            "mission.samples,rover[*].pos",
            "--record-inputs",
            inputs_path.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(run_a["ok"], true, "{run_a}");
    // 1 scene entity (pos starts at [5.0, 2.0]) + 2 startup rovers = 3 rovers total!
    let rover_positions = run_a["printed"]["rover[*].pos"].as_array().unwrap();
    assert_eq!(
        rover_positions.len(),
        3,
        "expected 1 scene rover + 2 startup rovers: {run_a}"
    );
    assert_eq!(run_a["printed"]["mission.samples"], 10); // preserved from base scene [resources.mission]

    // 5. `replay --scenario` reproduces exact run_a hash
    let hash_a = run_a["hash"].as_str().unwrap();
    let rep = exec(
        &ROVER_GAME,
        &s(&[
            "replay",
            inputs_path.to_str().unwrap(),
            "--scenario",
            sc_a.to_str().unwrap(),
            "--expect-hash",
            hash_a,
        ]),
    )
    .unwrap();
    assert_eq!(rep["ok"], true, "{rep}");
    assert_eq!(rep["hash"], hash_a);

    // 6. `diff` across two scenarios pointing at different scenes detects the exact scene delta
    let diff_res = exec(
        &ROVER_GAME,
        &s(&["diff", sc_a.to_str().unwrap(), sc_b.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(diff_res["ok"], false);
    assert_eq!(diff_res["identical"], false);
    assert_ne!(diff_res["hash_a"], diff_res["hash_b"]);

    // 7. `fuzz --out-repro` preserves portable `scene = "..."` and reproduces the failure cleanly
    //    (scene scout starts at battery=75.0 while startup rovers start at 100.0; min=80.0 fails ONLY because of the scene!)
    let sc_fuzz = scenarios_dir.join("fuzz_scene.toml");
    fs::write(
        &sc_fuzz,
        r#"
name = "fuzz_scene_bug"
[sim]
plugins = ["rover"]
scene = "../scenes/alpha.toml"
seed = 0
ticks = 30
[[sim.invariant]]
kind = "in_bounds"
path = "rover[*].battery"
min = 80.0
max = 100.0
"#,
    )
    .unwrap();
    let repro_path = dir.0.join("repro_out.toml");
    let fuzz_res = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            sc_fuzz.to_str().unwrap(),
            "--seeds",
            "2",
            "--out-repro",
            repro_path.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(
        fuzz_res["ok"], false,
        "expected bounds failure from scene scout battery=75.0: {fuzz_res}"
    );
    let repro_text = fs::read_to_string(&repro_path).unwrap();
    assert!(
        repro_text.contains("scene = \"scenes/alpha.toml\""),
        "repro TOML must preserve portable scene path:\n{repro_text}"
    );
    let repro_run = exec(&ROVER_GAME, &s(&["run", repro_path.to_str().unwrap()])).unwrap();
    assert_eq!(
        repro_run["ok"], false,
        "repro scenario must reproduce scene failure"
    );

    // 8. P1 #5: `scrim test <game_dir>/` skips `scenes/` and `prefabs/` during recursive discovery
    //    (put a clean test dir with scenes/, prefabs/, and scenarios/ referencing ../scenes/alpha.toml)
    let test_root = TempDir::new("scene_test_discovery");
    fs::create_dir_all(test_root.0.join("scenes")).unwrap();
    fs::create_dir_all(test_root.0.join("prefabs")).unwrap();
    fs::create_dir_all(test_root.0.join("scenarios")).unwrap();
    fs::write(
        test_root.0.join("scenes/base.toml"),
        "name = \"base\"\n[resources.mission]\nsamples = 10\n",
    )
    .unwrap();
    fs::write(
        test_root.0.join("prefabs/rover.toml"),
        "[prefab.scout]\n[prefab.scout.components.rover]\nbattery = 90.0\n",
    )
    .unwrap();
    fs::write(
        test_root.0.join("scenarios/smoke.toml"),
        "name = \"smoke\"\n[sim]\nplugins = [\"rover\"]\nscene = \"../scenes/base.toml\"\nticks = 5\n",
    )
    .unwrap();
    let test_res = exec(&ROVER_GAME, &s(&["test", test_root.0.to_str().unwrap()])).unwrap();
    assert_eq!(test_res["ok"], true, "{test_res}");
    assert_eq!(
        test_res["total"], 1,
        "must skip scenes/ & prefabs/: {test_res}"
    );

    // 9. P2 #1: `describe scene -- -leading.toml` handles `--` end-of-flags + bare engine hint
    let dash_scene = scenes_dir.join("-dash_scene.toml");
    fs::write(
        &dash_scene,
        "name = \"dash\"\n[resources.mission]\nsamples = 3\n",
    )
    .unwrap();
    let d_dash = exec(
        &ROVER_GAME,
        &s(&["describe", "scene", "--", dash_scene.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(d_dash["ok"], true);
    assert_eq!(d_dash["scene"]["name"], "dash");

    let bare_err = exec(
        &Game::ENGINE,
        &s(&["describe", "scene", scene_a.to_str().unwrap()]),
    )
    .unwrap_err();
    assert_eq!(bare_err.code, "E-SCENE");
    assert!(
        bare_err.message.contains("--game"),
        "bare engine describe scene error should hint `--game`: {bare_err:?}"
    );

    // 10. P1 #1: `[sim] scene` rejects backslashes, drive prefixes, absolute paths, and symlink files/dirs
    for bad_scene_ref in [
        "..\\scenes\\alpha.toml",
        "C:alpha.toml",
        "/abs/alpha.toml",
        "   ",
    ] {
        let bad_sc = scenarios_dir.join("bad_scene_ref.toml");
        fs::write(
            &bad_sc,
            format!("[sim]\nplugins = [\"rover\"]\nscene = {bad_scene_ref:?}\nticks = 5\n"),
        )
        .unwrap();
        assert_eq!(
            exec(&ROVER_GAME, &s(&["run", bad_sc.to_str().unwrap()]))
                .unwrap_err()
                .code,
            "E-SCENE",
            "expected E-SCENE for [sim] scene = {bad_scene_ref:?}"
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        // Symlinked scene file in `[sim] scene` -> E-SCENE
        let sym_file = scenes_dir.join("sym_alpha.toml");
        std::os::unix::fs::symlink(&scene_a, &sym_file).unwrap();
        let sc_sym_file = scenarios_dir.join("sym_file.toml");
        fs::write(
            &sc_sym_file,
            "[sim]\nplugins = [\"rover\"]\nscene = \"../scenes/sym_alpha.toml\"\nticks = 5\n",
        )
        .unwrap();
        assert_eq!(
            exec(&ROVER_GAME, &s(&["run", sc_sym_file.to_str().unwrap()]))
                .unwrap_err()
                .code,
            "E-SCENE"
        );

        // Intermediate symlink directory in `[sim] scene` -> E-SCENE
        let sym_dir = dir.0.join("sym_scenes");
        std::os::unix::fs::symlink(&scenes_dir, &sym_dir).unwrap();
        let sc_sym_dir = scenarios_dir.join("sym_dir.toml");
        fs::write(
            &sc_sym_dir,
            "[sim]\nplugins = [\"rover\"]\nscene = \"../sym_scenes/alpha.toml\"\nticks = 5\n",
        )
        .unwrap();
        assert_eq!(
            exec(&ROVER_GAME, &s(&["run", sc_sym_dir.to_str().unwrap()]))
                .unwrap_err()
                .code,
            "E-SCENE"
        );

        // P1 #6: `describe scene <scene.toml> --game <game.toml>` delegates cleanly via bare `Game::ENGINE`
        let del_dir = TempDir::new("describe_scene_delegate");
        let runner_sh = del_dir.0.join("runner.sh");
        fs::write(
            &runner_sh,
            "#!/bin/sh\nprintf '{\"ok\":true,\"topic\":\"scene\",\"delegated\":true,\"cmd\":\"%s %s\"}\\n' \"$1\" \"$2\"\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&runner_sh).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&runner_sh, perms).unwrap();
        let gtoml = del_dir.0.join("game.toml");
        fs::write(
            &gtoml,
            "name = \"delgame\"\nplugins = [\"rover\"]\nrunner = \"./runner.sh\"\n",
        )
        .unwrap();
        let delegated = exec(
            &Game::ENGINE,
            &s(&[
                "describe",
                "scene",
                scene_a.to_str().unwrap(),
                "--game",
                gtoml.to_str().unwrap(),
            ]),
        )
        .unwrap();
        assert_eq!(delegated["ok"], true);
        assert_eq!(delegated["delegated"], true);
        assert_eq!(delegated["cmd"], "describe scene", "{delegated}");
    }
}

#[test]
fn command_help_preserves_catalog_and_renders_the_current_binary() {
    let catalog = exec(&ROVER_GAME, &[]).unwrap();
    for alias in ["help", "--help", "-h"] {
        assert_eq!(exec(&ROVER_GAME, &s(&[alias])).unwrap(), catalog);
    }
    for spec in catalog["commands"].as_array().unwrap() {
        let name = spec["name"].as_str().unwrap();
        let page = exec(&ROVER_GAME, &s(&["help", name])).unwrap();
        assert_eq!(page["game"], catalog["game"]);
        assert_eq!(page["ok"], true);
        assert_eq!(page["command"]["kind"], "builtin");
        for key in ["name", "usage", "doc"] {
            assert_eq!(page["command"][key], spec[key]);
        }
        for flag in ["--help", "-h"] {
            assert_eq!(exec(&ROVER_GAME, &s(&[name, flag])).unwrap(), page);
        }
    }
    let run = exec(&ROVER_GAME, &s(&["run", "--help"])).unwrap();
    assert!(
        run["command"]["usage"]
            .as_str()
            .unwrap()
            .starts_with("rover-cli run ")
    );
    // A real help flag suppresses execution even if the command line is
    // incomplete. A misspelling by itself still fails normal validation.
    assert_eq!(
        exec(&ROVER_GAME, &s(&["run", "--hlep", "--help"])).unwrap(),
        run
    );
    assert_eq!(
        exec(&ROVER_GAME, &s(&["run", "--hlep"])).unwrap_err().code,
        "E-USAGE"
    );
    let perf = exec(&ROVER_GAME, &s(&["perf", "run", "--help"])).unwrap();
    assert_eq!(perf["command"]["name"], "perf");
    for bad in [
        s(&["help", "nope"]),
        s(&["nope", "--help"]),
        s(&["help", "ping", "extra"]),
        s(&["help", "--unknown"]),
        s(&["help", "perf", "--game"]),
        s(&["ping", "--help", "--game="]),
        s(&["ping", "--game=a", "--game=b", "--help"]),
        s(&["help", "--game=one", "ping", "--game", "two"]),
    ] {
        assert_eq!(
            exec(&ROVER_GAME, &bad).unwrap_err().code,
            "E-USAGE",
            "{bad:?}"
        );
    }
}

#[test]
fn command_help_never_invokes_host_code_and_skips_values_and_literals() {
    let guarded = Game {
        verbs: &[Verb {
            name: "publish",
            usage: "sample publish [--out FILE]",
            doc: "Write the output",
            run: |_, _| panic!("help must not invoke a verb"),
        }],
        ..Game::ENGINE
    };
    let unusual = Game {
        verbs: &[Verb {
            name: "--publish",
            usage: "sample --publish",
            doc: "Option-shaped verb",
            run: |_, _| panic!("help must not invoke an option-shaped verb"),
        }],
        ..Game::ENGINE
    };
    let error = exec(&unusual, &s(&["--publish", "--help"])).unwrap_err();
    assert_eq!(error.code, "E-USAGE");
    let expected = exec(&guarded, &s(&["help", "publish"])).unwrap();
    assert_eq!(expected["command"]["kind"], "verb");
    for args in [
        s(&["publish", "--help"]),
        s(&["publish", "--out", "file", "-h"]),
        s(&["publish", "--set", "name=abc", "--help", "--", "other"]),
        s(&["publish", "--out", "--help", "-h"]),
    ] {
        assert_eq!(exec(&guarded, &args).unwrap(), expected);
    }
    for args in [
        s(&["--", "--help", "b.png"]),
        s(&["--out", "-h"]),
        s(&["--set", "foo=--help"]),
        s(&["--game", "--help"]),
        s(&["--tag", "--help", "--", "-h"]),
    ] {
        let mut call = s(&["ping"]);
        call.extend_from_slice(&args);
        assert_eq!(exec(&ROVER_GAME, &call).unwrap()["echo"], json!(args));
    }
    let dir = TempDir::new("help_value");
    let missing = dir.0.join("missing.toml");
    let result = exec(
        &ROVER_GAME,
        &s(&["run", missing.to_str().unwrap(), "--set", "foo=--help"]),
    );
    assert!(result.is_err(), "run must process its scenario");
}

#[test]
#[cfg(unix)]
fn command_help_delegates_only_the_topic_to_a_game_runner() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("help_delegate");
    let runner = dir.0.join("runner.sh");
    fs::write(
        &runner,
        r#"#!/bin/sh
[ "$#" = 2 ] && [ "$1" = help ] && [ "$2" = ping ] || exit 1
printf '{"ok":true,"delegated":true}'
"#,
    )
    .unwrap();
    fs::set_permissions(&runner, fs::Permissions::from_mode(0o755)).unwrap();
    let file = dir.0.join("game.toml");
    fs::write(
        &file,
        "name = \"test\"\nplugins = [\"rover\"]\nrunner = \"./runner.sh\"\n",
    )
    .unwrap();
    let p = file.to_str().unwrap();
    for args in [
        s(&["help", "ping", "--game", p]),
        s(&["help", "--game", p, "ping"]),
        s(&["ping", "--help", "--game", p]),
        s(&[
            "ping",
            &format!("--game={p}"),
            "--out",
            "unsafe-to-run",
            "-h",
        ]),
    ] {
        let result = exec(&Game::ENGINE, &args).unwrap();
        assert_eq!(result["delegated"], true, "{args:?}");
    }
    let result = exec(&ROVER_GAME, &s(&["help", "--game", p, "ping"])).unwrap();
    assert_eq!(result["command"]["name"], "ping");
}

#[test]
fn command_help_round_trips_through_a_real_runner() {
    use std::io::Write;

    // Use Cargo's already closed executable. A concurrent fork while
    // copying a runner can leave an inherited writer and make exec fail
    // with ETXTBSY. Only create a manifest beside the original binary.
    struct Manifest(PathBuf);
    impl Drop for Manifest {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let runner = std::path::Path::new(env!("CARGO_BIN_EXE_scrim"));
    let name = runner.file_name().unwrap().to_str().unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = runner.with_file_name(format!(".scrim-help-{}-{nonce}.toml", std::process::id()));
    let mut file = fs::File::create_new(&path).unwrap();
    let manifest = Manifest(path);
    writeln!(
        file,
        "name = \"test\"\nplugins = [\"rover\"]\nrunner = \"./{name}\""
    )
    .unwrap();
    drop(file);

    let p = manifest.0.to_str().unwrap();
    let expected = exec(&Game::ENGINE, &s(&["help", "run"])).unwrap();
    let delegated = exec(&Game::ENGINE, &s(&["run", "--help", "--game", p])).unwrap();
    assert_eq!(delegated, expected);
    let bad = exec(&Game::ENGINE, &s(&["help", "nope", "--game", p])).unwrap_err();
    assert_eq!(bad.code, "E-USAGE");
}

#[test]
fn schedule_order_has_runtime_settings_merges_and_repro_preserves_without_dup() {
    use scrim::load_scenario;
    use scrim_core::OrderEdge;

    let dir = TempDir::new("sched_order");
    let game_toml = dir.0.join("game.toml");
    fs::write(
        &game_toml,
        r#"
name = "rover_order"
plugins = ["rover"]

[[schedule.add]]
name = "rover::pre_game"

[[schedule.order]]
first = "rover::pre_game"
then = "rover::step"
"#,
    )
    .unwrap();
    let gf = load_game(&game_toml).unwrap();
    assert!(
        gf.has_runtime_settings(),
        "[[schedule.order]] alone must mark has_runtime_settings() == true"
    );

    // Also verify `[[schedule.order]]` alone (without `add`) sets `has_runtime_settings()`.
    let order_only_toml = dir.0.join("order_only.toml");
    fs::write(
        &order_only_toml,
        r#"
name = "order_only"
plugins = ["rover"]

[[schedule.order]]
first = "rover::pre_game"
then = "rover::step"
"#,
    )
    .unwrap();
    assert!(load_game(&order_only_toml).unwrap().has_runtime_settings());

    let sc = dir.0.join("sc.toml");
    fs::write(
        &sc,
        r#"
name = "order_bug"
[sim]
game = "game.toml"
ticks = 240

[[sim.schedule.add]]
name = "rover::pre_sc"

[[sim.schedule.order]]
first = "rover::pre_game"
then = "rover::step"

[[sim.schedule.order]]
first = "rover::pre_sc"
then = "rover::step"

[sim.set]
"mission.fault" = true

[[sim.invariant]]
kind = "above_floor"
path = "rover[*].pos[1]"
min = -5.0
"#,
    )
    .unwrap();

    // `merge_overrides` combines game.toml + scenario.toml and deduplicates exact matches.
    let loaded = load_scenario(&sc).unwrap();
    assert_eq!(
        loaded.schedule.order,
        vec![
            OrderEdge {
                first: "rover::pre_game".into(),
                then: "rover::step".into(),
            },
            OrderEdge {
                first: "rover::pre_sc".into(),
                then: "rover::step".into(),
            },
        ]
    );

    // `fuzz --out-repro` preserves scenario-local `[[sim.schedule.order]]` without duplicating
    // `game.toml`'s `[[schedule.order]]`.
    let sc_nodup = dir.0.join("sc_nodup.toml");
    fs::write(
        &sc_nodup,
        r#"
name = "order_bug_nodup"
[sim]
game = "game.toml"
ticks = 240

[[sim.schedule.add]]
name = "rover::pre_sc"

[[sim.schedule.order]]
first = "rover::pre_sc"
then = "rover::step"

[sim.set]
"mission.fault" = true

[[sim.invariant]]
kind = "above_floor"
path = "rover[*].pos[1]"
min = -5.0
"#,
    )
    .unwrap();

    let repro = dir.0.join("repro.toml");
    let fuzz_out = exec(
        &ROVER_GAME,
        &s(&[
            "fuzz",
            sc_nodup.to_str().unwrap(),
            "--seeds",
            "30",
            "--rate",
            "12.0",
            "--out-repro",
            repro.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(fuzz_out["ok"], false, "{fuzz_out}");
    let repro_text = fs::read_to_string(&repro).unwrap();
    let repro_loaded = load_scenario(&repro).unwrap();
    assert_eq!(
        repro_loaded.raw_schedule.order,
        vec![OrderEdge {
            first: "rover::pre_sc".into(),
            then: "rover::step".into(),
        }],
        "repro.toml must keep only scenario-local [[sim.schedule.order]]:\n{repro_text}"
    );
    assert!(
        !repro_text.contains("rover::pre_game"),
        "game.toml [[schedule.order]] must not be duplicated into repro.toml:\n{repro_text}"
    );
    assert_eq!(repro_loaded.schedule.order.len(), 2);

    let run_repro = exec(&ROVER_GAME, &s(&["run", repro.to_str().unwrap()])).unwrap();
    assert_eq!(run_repro["ok"], false, "{run_repro}");
    assert_eq!(run_repro["code"], "E-INVARIANT");
}

#[test]
fn issue_344_cli_fuzz_delta_domains_and_action_summary() {
    reflect! {
        pub struct PickerSeen {
            pub row: u32 = 0,
            pub wheel: f32 = 0.0,
            pub fine: f32 = 0.0,
        }
    }
    reflect! {
        pub struct PickerCmd {
            pub slot: u32 [1..=8] = 1,
        }
    }
    fn build_picker(app: &mut App) {
        app.resource(PickerSeen::default())
            .action_delta("pick", "Select row 1..8")
            .action_delta("wheel", "Physical scroll delta")
            .action_delta("fine", "Sub-millimeter fine delta")
            .action("hold_btn", "Level button for non-delta rejection check")
            .command::<PickerCmd>("Typed command for non-delta rejection check");
        app.system("panel::click", |ctx: &mut Ctx<'_>| -> Result<(), Error> {
            let pick = ctx.action("pick");
            let wheel = ctx.action("wheel");
            let fine = ctx.action("fine");
            let mut seen = ctx.res_mut::<PickerSeen>()?;
            seen.row = dmath::max(pick, 0.0) as u32;
            seen.wheel = wheel;
            seen.fine = fine;
            Ok(())
        })
        .writes::<PickerSeen>();
        app.schedule("[[tick]]\nname = \"panel::click\"").unwrap();
    }
    static PICKER_PLUGIN: Plugin = Plugin {
        name: "panel",
        doc: "Discrete delta input check (Issue #344)",
        build: build_picker,
        methods: &[],
        assertions: &[],
    };
    static PICKER_GAME: Game = Game {
        name: "picker",
        doc: "Row selection",
        plugins: &[&PICKER_PLUGIN],
        verbs: &[],
        root: ".",
    };

    // Single-action game matching Issue #344's exact minimal reproduction (`pick` only).
    fn build_picker_solo(app: &mut App) {
        app.resource(PickerSeen::default())
            .action_delta("pick", "Select row 1..8");
        app.system("panel::click", |ctx: &mut Ctx<'_>| -> Result<(), Error> {
            let row = ctx.action("pick") as u32;
            ctx.res_mut::<PickerSeen>()?.row = row;
            Ok(())
        })
        .writes::<PickerSeen>();
        app.schedule("[[tick]]\nname = \"panel::click\"").unwrap();
    }
    static SOLO_PLUGIN: Plugin = Plugin {
        name: "panel",
        doc: "Exact Issue #344 solo delta repro",
        build: build_picker_solo,
        methods: &[],
        assertions: &[],
    };
    static SOLO_GAME: Game = Game {
        name: "picker-solo",
        doc: "Solo row selection",
        plugins: &[&SOLO_PLUGIN],
        verbs: &[],
        root: ".",
    };

    let dir = TempDir::new("issue_344");
    fs::write(
        dir.0.join("game.toml"),
        "name = \"picker-solo\"\nplugins = [\"panel\"]\ntick_hz = 30\n",
    )
    .unwrap();
    let pick_sc = dir.0.join("pick.toml");
    fs::write(
        &pick_sc,
        r#"
name = "pick"
[sim]
game = "game.toml"
ticks = 2000
[[sim.invariant]]
kind = "in_bounds"
path = "picker_seen.row"
max = 1
"#,
    )
    .unwrap();

    // 1. Default behavior preserved: 32 seeds x 2,000 ticks pass in [-1, 1], and `action_summary`
    //    immediately exposes the default [-1, 1] sampling domain and observed min/max/count!
    let base_pass = exec(
        &SOLO_GAME,
        &s(&[
            "fuzz",
            pick_sc.to_str().unwrap(),
            "--start-seed",
            "42",
            "--seeds",
            "32",
            "--rate",
            "30",
            "--burst",
            "0.3",
        ]),
    )
    .unwrap();
    assert_eq!(base_pass["ok"], true, "{base_pass}");
    assert_eq!(base_pass["targets"], 1);
    let pick_sum = &base_pass["action_summary"]["pick"];
    assert_eq!(pick_sum["kind"], "delta");
    assert_eq!(pick_sum["domain"]["kind"], "default");
    assert_eq!(pick_sum["domain"]["min"], -1.0);
    assert_eq!(pick_sum["domain"]["max"], 1.0);
    assert!(pick_sum["count"].as_u64().unwrap() > 1000);
    assert!(pick_sum["min"].as_f64().unwrap() >= -1.0);
    assert!(pick_sum["max"].as_f64().unwrap() <= 1.0);

    // 2. CLI `--domain pick=int:1..8` catches row > 1, shrinks to 1 exact integer event,
    //    emits `action_summary` on failure, and writes a runnable repro scenario that fails identically.
    let cli_repro = dir.0.join("pick_cli_repro.toml");
    let cli_fail = exec(
        &SOLO_GAME,
        &s(&[
            "fuzz",
            pick_sc.to_str().unwrap(),
            "--start-seed",
            "42",
            "--seeds",
            "32",
            "--rate",
            "30",
            "--burst",
            "0.3",
            "--domain",
            "pick=int:1..8",
            "--out-repro",
            cli_repro.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(cli_fail["ok"], false, "{cli_fail}");
    assert_eq!(cli_fail["code"], "E-INVARIANT");
    assert_eq!(cli_fail["shrunk_events"], 1);
    assert_eq!(cli_fail["action_summary"]["pick"]["domain"]["kind"], "int");
    assert_eq!(cli_fail["action_summary"]["pick"]["domain"]["min"], 1);
    assert_eq!(cli_fail["action_summary"]["pick"]["domain"]["max"], 8);
    assert!(
        cli_fail["action_summary"]["pick"]["count"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(cli_fail["action_summary"]["pick"]["min"].as_f64().unwrap() >= 1.0);
    assert!(cli_fail["action_summary"]["pick"]["max"].as_f64().unwrap() <= 8.0);
    let repro_text = fs::read_to_string(&cli_repro).unwrap();
    assert!(
        !repro_text.contains("[sim.fuzz"),
        "repro scenario should use concrete inputs, not [sim.fuzz]:\n{repro_text}"
    );
    let repro_loaded = scrim::load_scenario(&cli_repro).unwrap();
    assert_eq!(repro_loaded.input.inputs.len(), 1);
    let shrunk_val = repro_loaded.input.inputs[0].value;
    assert_eq!(
        shrunk_val.fract(),
        0.0,
        "shrunk row must stay exact integer"
    );
    assert!((2.0..=8.0).contains(&shrunk_val), "got {shrunk_val}");
    let repro_run = exec(&SOLO_GAME, &s(&["test", cli_repro.to_str().unwrap()])).unwrap();
    assert_eq!(repro_run["ok"], false, "{repro_run}");
    assert_eq!(repro_run["failed"], 1);

    // 3. Scenario `[sim.fuzz.domain]` catches the same bug without CLI flags, and CLI `--domain`
    //    overrides scenario `[sim.fuzz.domain]` per action.
    let sc_int = dir.0.join("pick_domain.toml");
    fs::write(
        &sc_int,
        r#"
name = "pick_domain"
[sim]
game = "game.toml"
ticks = 2000
[sim.fuzz.domain]
pick = { kind = "int", min = 1, max = 8 }
[[sim.invariant]]
kind = "in_bounds"
path = "picker_seen.row"
max = 1
"#,
    )
    .unwrap();
    let sc_fail = exec(
        &SOLO_GAME,
        &s(&[
            "fuzz",
            sc_int.to_str().unwrap(),
            "--start-seed",
            "42",
            "--seeds",
            "32",
            "--rate",
            "30",
            "--burst",
            "0.3",
        ]),
    )
    .unwrap();
    assert_eq!(sc_fail["ok"], false, "{sc_fail}");
    assert_eq!(sc_fail["failing_seed"], cli_fail["failing_seed"]);
    assert_eq!(sc_fail["shrunk_events"], 1);
    assert_eq!(sc_fail["repro_input_toml"], cli_fail["repro_input_toml"]);

    // Scenario restricts `pick` to `1..=1` (passes), CLI overrides to `1..=8` (fails).
    let sc_pinned = dir.0.join("pick_pinned.toml");
    fs::write(
        &sc_pinned,
        r#"
name = "pick_pinned"
[sim]
game = "game.toml"
ticks = 200
[sim.fuzz.domain]
pick = { kind = "int", min = 1, max = 1 }
[[sim.invariant]]
kind = "in_bounds"
path = "picker_seen.row"
max = 1
"#,
    )
    .unwrap();
    let pinned_pass = exec(
        &SOLO_GAME,
        &s(&["fuzz", sc_pinned.to_str().unwrap(), "--seeds", "4"]),
    )
    .unwrap();
    assert_eq!(pinned_pass["ok"], true, "{pinned_pass}");
    assert_eq!(pinned_pass["action_summary"]["pick"]["min"], 1.0);
    assert_eq!(pinned_pass["action_summary"]["pick"]["max"], 1.0);

    let override_fail = exec(
        &SOLO_GAME,
        &s(&[
            "fuzz",
            sc_pinned.to_str().unwrap(),
            "--seeds",
            "4",
            "--domain",
            "pick=int:1..8",
        ]),
    )
    .unwrap();
    assert_eq!(override_fail["ok"], false, "{override_fail}");
    assert_eq!(override_fail["action_summary"]["pick"]["domain"]["max"], 8);

    // 4. Multi-action float & sub-round3 domains + integer literals in TOML float domain +
    //    exact shrinking & repro + zero-hit action coverage reporting.
    let multi_sc = dir.0.join("multi_float.toml");
    fs::write(
        &multi_sc,
        r#"
name = "multi_float"
[sim]
plugins = ["panel"]
ticks = 400
tick_hz = 30
[sim.fuzz.domain]
wheel = { kind = "float", min = -120, max = 120 }
fine = { kind = "float", min = 0.0001, max = 0.0002 }
[[sim.invariant]]
kind = "in_bounds"
path = "picker_seen.fine"
max = 0.00015
"#,
    )
    .unwrap();
    let fine_repro = dir.0.join("fine_repro.toml");
    let fine_fail = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            multi_sc.to_str().unwrap(),
            "--seeds",
            "8",
            "--rate",
            "30",
            "--out-repro",
            fine_repro.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(fine_fail["ok"], false, "{fine_fail}");
    assert_eq!(fine_fail["shrunk_events"], 1);
    let fine_sum = &fine_fail["action_summary"]["fine"];
    assert_eq!(fine_sum["domain"]["kind"], "float");
    assert!(fine_sum["min"].as_f64().unwrap() >= fine_sum["domain"]["min"].as_f64().unwrap());
    assert!(fine_sum["max"].as_f64().unwrap() <= fine_sum["domain"]["max"].as_f64().unwrap());
    assert!(fine_sum["max"].as_f64().unwrap() > 0.00015);
    let wheel_sum = &fine_fail["action_summary"]["wheel"];
    assert_eq!(wheel_sum["domain"]["kind"], "float");
    assert_eq!(wheel_sum["domain"]["min"], -120.0);
    assert_eq!(wheel_sum["domain"]["max"], 120.0);
    assert!(
        wheel_sum["max"].as_f64().unwrap().abs() > 1.0
            || wheel_sum["min"].as_f64().unwrap().abs() > 1.0,
        "physical float wheel domain must exceed [-1, 1]: {wheel_sum}"
    );
    let fine_repro_text = fs::read_to_string(&fine_repro).unwrap();
    assert!(
        !fine_repro_text.contains("[sim.fuzz"),
        "float repro scenario should omit [sim.fuzz]:\n{fine_repro_text}"
    );
    let fine_repro_loaded = scrim::load_scenario(&fine_repro).unwrap();
    assert_eq!(fine_repro_loaded.input.inputs.len(), 1);
    let fine_val = fine_repro_loaded.input.inputs[0].value;
    assert!(
        f64::from(fine_val) > 0.00015 && fine_val <= 0.0002_f32,
        "sub-round3 exact float must survive shrink + repro TOML, got {fine_val}"
    );
    let fine_repro_test = exec(&PICKER_GAME, &s(&["test", fine_repro.to_str().unwrap()])).unwrap();
    assert_eq!(fine_repro_test["ok"], false, "{fine_repro_test}");

    // Normal `run` and `test` on a scenario containing `[sim.fuzz.domain]` succeed cleanly.
    let run_with_fuzz_spec = exec(&PICKER_GAME, &s(&["run", multi_sc.to_str().unwrap()])).unwrap();
    assert_eq!(run_with_fuzz_spec["ok"], true, "{run_with_fuzz_spec}");
    let test_with_fuzz_spec =
        exec(&PICKER_GAME, &s(&["test", multi_sc.to_str().unwrap()])).unwrap();
    assert_eq!(test_with_fuzz_spec["ok"], true, "{test_with_fuzz_spec}");

    // Partial multi-delta CLI override: scenario sets both `wheel` and `fine`; CLI overrides ONLY
    // `wheel` -> `fine` retains its scenario domain while `wheel` adopts the CLI domain.
    let partial_override = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            multi_sc.to_str().unwrap(),
            "--seeds",
            "8",
            "--rate",
            "30",
            "--domain",
            "wheel=float:-5.0..5.0",
        ]),
    )
    .unwrap();
    assert_eq!(partial_override["ok"], false, "{partial_override}");
    assert_eq!(
        partial_override["action_summary"]["wheel"]["domain"]["min"],
        -5.0
    );
    assert_eq!(
        partial_override["action_summary"]["wheel"]["domain"]["max"],
        5.0
    );
    assert_eq!(
        partial_override["action_summary"]["fine"]["domain"]["kind"],
        "float"
    );
    assert_eq!(
        partial_override["action_summary"]["fine"]["domain"]["min"]
            .as_f64()
            .unwrap(),
        f64::from(0.0001_f32)
    );
    assert_eq!(
        partial_override["action_summary"]["fine"]["domain"]["max"]
            .as_f64()
            .unwrap(),
        f64::from(0.0002_f32)
    );

    // Zero-hit action coverage: 1 tick with very low rate hits 0 or 1 action -> remaining
    // registered actions still appear with `count: 0, min: null, max: null`.
    let zero_hit_sc = dir.0.join("zero_hit.toml");
    fs::write(
        &zero_hit_sc,
        "[sim]\nplugins = [\"panel\"]\nticks = 1\ntick_hz = 30\n",
    )
    .unwrap();
    let sparse_pass = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            zero_hit_sc.to_str().unwrap(),
            "--seeds",
            "1",
            "--rate",
            "0.1",
            "--burst",
            "0.0",
        ]),
    )
    .unwrap();
    assert_eq!(sparse_pass["ok"], true, "{sparse_pass}");
    let sum_map = sparse_pass["action_summary"].as_object().unwrap();
    assert_eq!(sum_map.len(), 4);
    assert!(
        sum_map
            .values()
            .any(|v| v["count"] == 0 && v["min"].is_null() && v["max"].is_null()),
        "zero-hit actions must appear with count=0, min=null, max=null: {sparse_pass}"
    );
    assert!(
        sum_map["hold_btn"].get("domain").is_none(),
        "level actions omit delta domain metadata"
    );

    // 5. Negative schema & CLI validation checks.
    // Unknown action via CLI -> E-USAGE; via scenario -> E-SCENARIO (including 0-target PASSIVE_GAME).
    let err_cli_unknown = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            zero_hit_sc.to_str().unwrap(),
            "--domain",
            "no_such=int:1..4",
        ]),
    )
    .unwrap_err();
    assert_eq!(err_cli_unknown.code, "E-USAGE");
    assert!(err_cli_unknown.message.contains("unknown action"));

    // Level action via CLI -> E-USAGE; command name via CLI -> E-USAGE with command hint.
    let err_cli_level = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            zero_hit_sc.to_str().unwrap(),
            "--domain",
            "hold_btn=int:0..1",
        ]),
    )
    .unwrap_err();
    assert_eq!(err_cli_level.code, "E-USAGE");
    assert!(err_cli_level.message.contains("delta"));

    let err_cli_cmd = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            zero_hit_sc.to_str().unwrap(),
            "--domain",
            "picker_cmd=int:1..8",
        ]),
    )
    .unwrap_err();
    assert_eq!(err_cli_cmd.code, "E-USAGE");
    assert!(err_cli_cmd.message.contains("command"));

    // Duplicate CLI `--domain` for same action -> E-USAGE.
    let err_cli_dup = exec(
        &PICKER_GAME,
        &s(&[
            "fuzz",
            zero_hit_sc.to_str().unwrap(),
            "--domain",
            "pick=int:1..4",
            "--domain",
            "pick=int:1..8",
        ]),
    )
    .unwrap_err();
    assert_eq!(err_cli_dup.code, "E-USAGE");
    assert!(err_cli_dup.message.contains("duplicate"));

    // Scenario unknown action, level action, command name, and 0-target unknown action -> E-SCENARIO.
    let bad_sc_unknown = dir.0.join("bad_sc_unknown.toml");
    fs::write(
        &bad_sc_unknown,
        "[sim]\nplugins = [\"panel\"]\nticks = 10\n[sim.fuzz.domain]\nghost = { kind = \"int\", min = 1, max = 4 }\n",
    )
    .unwrap();
    assert_eq!(
        exec(
            &PICKER_GAME,
            &s(&["fuzz", bad_sc_unknown.to_str().unwrap()])
        )
        .unwrap_err()
        .code,
        "E-SCENARIO"
    );

    let bad_sc_level = dir.0.join("bad_sc_level.toml");
    fs::write(
        &bad_sc_level,
        "[sim]\nplugins = [\"panel\"]\nticks = 10\n[sim.fuzz.domain]\nhold_btn = { kind = \"int\", min = 0, max = 1 }\n",
    )
    .unwrap();
    assert_eq!(
        exec(&PICKER_GAME, &s(&["fuzz", bad_sc_level.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-SCENARIO"
    );

    let bad_sc_cmd = dir.0.join("bad_sc_cmd.toml");
    fs::write(
        &bad_sc_cmd,
        "[sim]\nplugins = [\"panel\"]\nticks = 10\n[sim.fuzz.domain]\npicker_cmd = { kind = \"int\", min = 1, max = 8 }\n",
    )
    .unwrap();
    let err_sc_cmd = exec(&PICKER_GAME, &s(&["fuzz", bad_sc_cmd.to_str().unwrap()])).unwrap_err();
    assert_eq!(err_sc_cmd.code, "E-SCENARIO");
    assert!(err_sc_cmd.message.contains("command"));

    let bad_sc_passive = dir.0.join("bad_sc_passive.toml");
    fs::write(
        &bad_sc_passive,
        "[sim]\nplugins = [\"passive\"]\nticks = 10\n[sim.fuzz.domain]\nghost = { kind = \"int\", min = 1, max = 4 }\n",
    )
    .unwrap();
    let err_passive = exec(
        &PASSIVE_GAME,
        &s(&["fuzz", bad_sc_passive.to_str().unwrap()]),
    )
    .unwrap_err();
    assert_eq!(err_passive.code, "E-SCENARIO");
    assert!(
        err_passive.message.contains("unknown action"),
        "domain validation must run before empty-target check: {}",
        err_passive.message
    );

    let ok_sc_passive = dir.0.join("ok_sc_passive.toml");
    fs::write(
        &ok_sc_passive,
        "[sim]\nplugins = [\"passive\"]\nticks = 10\n",
    )
    .unwrap();
    let err_cli_passive = exec(
        &PASSIVE_GAME,
        &s(&[
            "fuzz",
            ok_sc_passive.to_str().unwrap(),
            "--domain",
            "ghost=int:1..4",
        ]),
    )
    .unwrap_err();
    assert_eq!(err_cli_passive.code, "E-USAGE");
    assert!(err_cli_passive.message.contains("unknown action"));

    // Exact power-of-two integers above 2^24 (including i64::MIN) in TOML float domains load cleanly.
    let exact_pow2 = dir.0.join("exact_pow2_float.toml");
    fs::write(
        &exact_pow2,
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = -9223372036854775808, max = 2147483648 }\n",
    )
    .unwrap();
    let loaded_pow2 = scrim::load_scenario(&exact_pow2).unwrap();
    assert_eq!(
        loaded_pow2.fuzz.unwrap().domain["wheel"],
        scrim::FuzzDomain::Float {
            min: f64::from(i64::MIN as f32),
            max: 2_147_483_648.0,
        }
    );

    // Malformed scenario `[sim.fuzz]` bounds rejected in `load_scenario` with E-SCENARIO.
    for (idx, body) in [
        "[sim]\n[sim.fuzz.domain]\npick = { kind = \"int\", min = 8, max = 1 }\n",
        "[sim]\n[sim.fuzz.domain]\npick = { kind = \"int\", min = 0, max = 16777217 }\n",
        "[sim]\n[sim.fuzz.domain]\npick = { kind = \"int\", min = 1.5, max = 8 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = nan, max = 1.0 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = 0.0, max = inf }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = 1e40, max = 2e40 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = 1.0, max = 1.0000000001 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = 9007199254740993, max = 9007199254740992 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = 9007199254740992, max = 9007199254740993 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = 9223372036854775807, max = 9223372036854775806 }\n",
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = -9223372036854775807, max = 0 }\n",
        "[sim]\n[sim.fuzz]\nextra = 1\n",
        "[sim]\n[sim.fuzz.domain]\n\"\" = { kind = \"int\", min = 1, max = 2 }\n",
        "[sim]\n[sim.fuzz.domain]\n\" pick\" = { kind = \"int\", min = 1, max = 2 }\n",
    ]
    .into_iter()
    .enumerate()
    {
        let p = dir.0.join(format!("bad_fuzz_toml_{idx}.toml"));
        fs::write(&p, body).unwrap();
        let err = scrim::load_scenario(&p).expect_err(&format!("case {idx} must fail"));
        assert_eq!(err.code, "E-SCENARIO", "case {idx}: {}", err.message);
    }

    // `-0` canonicalization in distinct-bound collapse error message.
    let neg_zero_collapse = dir.0.join("neg_zero_collapse.toml");
    fs::write(
        &neg_zero_collapse,
        "[sim]\n[sim.fuzz.domain]\nwheel = { kind = \"float\", min = -1e-50, max = 0.0 }\n",
    )
    .unwrap();
    let err_nz = scrim::load_scenario(&neg_zero_collapse).unwrap_err();
    assert_eq!(err_nz.code, "E-SCENARIO");
    assert!(
        err_nz.message.ends_with("value 0"),
        "collapse error should print canonical `value 0`, got: {}",
        err_nz.message
    );
}
