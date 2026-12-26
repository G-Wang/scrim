//! Out-of-tree deterministic simulation game (`outpost`) demonstrating how an
//! external Rust crate links `scrim` without living in Scrim's workspace.

#![forbid(unsafe_code)]

use scrim::{CmdResult, Game, Host, Verb, scenario_sim};
use scrim_core::glam::{Vec2, Vec3};
use scrim_core::{
    App, Assertion, Ctx, Error, Method, Plugin, Sim, Transform, Value, reflect, reflect_enum,
};
use scrim_math::dmath;
use serde_json::json;
use std::path::Path;

reflect_enum! {
    /// Autonomous logistics role assigned to an outpost unit.
    pub enum Role {
        Courier,
        Harvester,
        Scout,
    }
}

reflect! {
    /// Moving outpost logistics unit.
    pub struct Unit {
        pub pos: Vec2 ["m"] [-5_000.0..=5_000.0] = Vec2::ZERO,
        pub vel: Vec2 ["m/s"] [-100.0..=100.0] = Vec2::ZERO,
        pub stamina: f32 ["pts"] [0.0..=100.0] = 100.0,
        pub role: Role = Role::Courier,
        pub moving: bool = true,
    }
}

reflect! {
    /// Global outpost economy counters and optional bug-injection switch for fuzz tests.
    pub struct Treasury {
        pub credits: u64 = 100,
        pub supply: u32 [0..=10_000] = 10,
        pub deliveries: u32 = 0,
        pub surge_ticks: u32 = 0,
        pub fault_armed: bool = false,
        pub inject_fault: bool = false,
    }
}

reflect! {
    /// Emitted whenever a unit completes a supply delivery.
    pub struct DeliveryEvent {
        pub credits: u32 = 25,
    }
}

reflect! {
    /// Structured command dispatching a role change and speed boost.
    pub struct DispatchOrder {
        pub role: Role = Role::Courier,
        pub boost: f32 [-20.0..=20.0] = 0.0,
        pub arm_fault: bool = false,
    }
}

fn spawn_outpost(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    for i in 0..4u32 {
        let e = ctx.spawn()?;
        let x = (i as f32) * 3.0;
        let role = match i % 3 {
            0 => Role::Courier,
            1 => Role::Harvester,
            _ => Role::Scout,
        };
        ctx.insert(
            e,
            Unit {
                pos: Vec2::new(x, 2.0),
                vel: Vec2::ZERO,
                stamina: 100.0,
                role,
                moving: true,
            },
        )?;
        ctx.insert(e, Transform::from_translation(Vec3::new(x, 2.0, 0.0)))?;
    }
    Ok(())
}

fn step_outpost(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let surge = ctx.action("surge") > 0.5;
    let wind = ctx.action("wind");

    let mut treasury = ctx.res_mut::<Treasury>()?;
    let mut cmd_boost = 0.0_f32;
    let mut cmd_role: Option<Role> = None;
    for order in ctx.commands::<DispatchOrder>()? {
        cmd_boost = dmath::clamp(cmd_boost + order.boost, -40.0, 40.0);
        cmd_role = Some(order.role);
        if order.arm_fault {
            treasury.fault_armed = true;
        }
        treasury.credits = treasury.credits.saturating_add(5);
    }

    if surge {
        treasury.surge_ticks = treasury.surge_ticks.saturating_add(1);
    } else {
        treasury.surge_ticks = 0;
    }
    let trip_fault = treasury.inject_fault && treasury.fault_armed && treasury.surge_ticks >= 12;
    let mut new_deliveries = 0u32;
    drop(treasury);

    let mut units = ctx.write::<Unit>()?;
    let mut tfs = ctx.write::<Transform>()?;
    for (e, mut u) in units.iter_mut() {
        if let Some(r) = cmd_role {
            u.role = r;
        }
        let jitter = ctx.rng().range(-0.15, 0.15);
        let base_speed = match u.role {
            Role::Courier => 3.5,
            Role::Harvester => 2.0,
            Role::Scout => 5.0,
        };
        let speed_mul = if surge { 1.6 } else { 1.0 };
        u.vel.x = dmath::clamp(
            base_speed * speed_mul + cmd_boost * 0.15 + wind + jitter,
            -80.0,
            80.0,
        );
        u.vel.y = dmath::clamp(if surge { 1.2 } else { 0.4 }, -80.0, 80.0);
        u.pos.x = dmath::clamp(u.pos.x + u.vel.x * dt, -4_000.0, 4_000.0);
        u.pos.y = dmath::clamp(u.pos.y + u.vel.y * dt, -4_000.0, 4_000.0);
        if trip_fault {
            // Deliberate planted bug used to prove `scrim fuzz` + `ddmin` shrinker.
            u.pos.y = -25.0;
        }
        let drain = if surge { 4.0 * dt } else { -2.0 * dt };
        u.stamina = dmath::clamp(u.stamina - drain, 5.0, 100.0);
        u.moving = true;

        if let Some(mut tf) = tfs.get_mut(e) {
            tf.translation.x = u.pos.x;
            tf.translation.y = u.pos.y;
        }
        ctx.derive("unit_speed", e, dmath::hypot(u.vel.x, u.vel.y));
    }

    if ctx.every(0.5, 1) {
        new_deliveries = 1;
        ctx.send(DeliveryEvent { credits: 25 })?;
    }
    if new_deliveries > 0 {
        let mut treasury = ctx.res_mut::<Treasury>()?;
        treasury.deliveries = treasury.deliveries.saturating_add(new_deliveries);
        treasury.credits = treasury
            .credits
            .saturating_add(u64::from(new_deliveries) * 25);
    }
    Ok(())
}

fn method_summary(sim: &mut Sim, _params: &Value) -> Result<Value, Error> {
    let t = sim.world.try_resource::<Treasury>()?;
    Ok(json!({
        "tick": sim.tick(),
        "credits": t.credits,
        "deliveries": t.deliveries,
        "entities": sim.world.live_entities(),
    }))
}

fn assert_min_deliveries(sim: &Sim, params: &Value) -> Result<Value, Error> {
    let raw = params.get("min").ok_or_else(|| {
        Error::path("outpost::min_deliveries requires integer parameter `min` (e.g. `{ min = 3 }`)")
    })?;
    let min_u64 = raw.as_u64().ok_or_else(|| {
        Error::path(format!(
            "outpost::min_deliveries parameter `min` must be a non-negative integer, got {raw}"
        ))
    })?;
    let min = u32::try_from(min_u64).map_err(|_| {
        Error::path(format!(
            "outpost::min_deliveries parameter `min` = {min_u64} exceeds u32::MAX"
        ))
    })?;
    let t = sim.world.try_resource::<Treasury>()?;
    let pass = t.deliveries >= min;
    Ok(json!({
        "pass": pass,
        "deliveries": t.deliveries,
        "min": min,
        "credits": t.credits,
    }))
}

static METHODS: &[Method] = &[Method {
    name: "summary",
    params: "{}",
    doc: "Return current treasury credits, delivery count, and live entities",
    f: method_summary,
}];

static ASSERTIONS: &[Assertion] = &[Assertion {
    name: "min_deliveries",
    params: "{ min: u32 }",
    doc: "Assert that at least `min` supply deliveries completed",
    f: assert_min_deliveries,
}];

fn build_plugin(app: &mut App) {
    app.component::<Unit>()
        .resource(Treasury::default())
        .event::<DeliveryEvent>()
        .action("surge", "Boost unit speed while held")
        .action_delta("wind", "Instantaneous lateral wind impulse")
        .command::<DispatchOrder>("Dispatch a role update and speed boost");
    app.system("outpost::init", spawn_outpost)
        .writes::<Unit>()
        .writes::<Transform>();
    app.system("outpost::step", step_outpost)
        .writes::<Unit>()
        .writes::<Transform>()
        .writes::<Treasury>()
        .emits::<DeliveryEvent>();
    app.schedule(
        r#"
        startup = ["outpost::init"]
        [[tick]]
        name = "outpost::step"
        "#,
    )
    .expect("outpost schedule must be valid");
}

/// Outpost simulation plugin.
pub static PLUGIN: Plugin = Plugin {
    name: "outpost",
    doc: "Deterministic logistics and economy simulation plugin",
    build: build_plugin,
    methods: METHODS,
    assertions: ASSERTIONS,
};

fn verb_status(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let [path] = args else {
        return Err(Error::new(
            "E-USAGE",
            "usage: outpost-scrim status <scenario.toml> (expected exactly 1 scenario path)",
        ));
    };
    if path.starts_with('-') {
        return Err(Error::new(
            "E-USAGE",
            format!(
                "unknown flag `{path}` for `status` (usage: outpost-scrim status <scenario.toml>)"
            ),
        ));
    }
    let (_app, mut sim, ticks) = scenario_sim(host, Path::new(path), &[])?;
    sim.steps(ticks)?;
    let t = sim.world.try_resource::<Treasury>()?;
    Ok(json!({
        "ok": true,
        "scenario": path,
        "ticks": ticks,
        "credits": t.credits,
        "deliveries": t.deliveries,
        "hash": sim.hash()?,
    }))
}

static VERBS: &[Verb] = &[Verb {
    name: "status",
    usage: "outpost-scrim status <scenario.toml>",
    doc: "Run a scenario and print its final treasury summary and hash",
    run: verb_status,
}];

/// Top-level `scrim::Game` descriptor for `outpost-scrim`.
pub static GAME: Game = Game {
    name: "outpost-scrim",
    doc: "Standalone out-of-tree Scrim showcase game",
    plugins: &[&PLUGIN],
    verbs: VERBS,
    root: ".",
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "outpost_scrim_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn manifest_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn game_toml_matches_linked_plugins_and_package_name() {
        let host = Host::new(&GAME);
        host.check_game_file(&manifest_dir().join("game.toml"), Some("outpost-scrim"))
            .unwrap();
    }

    #[test]
    fn describe_run_test_replay_diff_and_custom_verb_all_pass() {
        let root = manifest_dir();
        let smoke = root.join("scenarios/smoke.toml");
        let game_toml = root.join("game.toml");

        // 1. `describe` reflects every store, action, command, method, assertion, and verb.
        let desc = scrim::exec(
            &GAME,
            &s(&["describe", "--game", game_toml.to_str().unwrap()]),
        )
        .unwrap();
        assert_eq!(desc["ok"], true);
        assert!(
            desc["schema"]["components"]
                .as_array()
                .unwrap()
                .iter()
                .any(|st| st["name"] == "unit")
        );
        assert!(
            desc["schema"]["resources"]
                .as_array()
                .unwrap()
                .iter()
                .any(|st| st["name"] == "treasury")
        );
        assert!(
            desc["schema"]["commands"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["name"] == "dispatch_order")
        );

        // 2. `test` runs scenarios/smoke.toml including [sim.determinism]!
        let test_out = scrim::exec(&GAME, &s(&["test", smoke.to_str().unwrap()])).unwrap();
        assert_eq!(test_out["ok"], true, "{test_out}");
        assert_eq!(test_out["passed"], 1);
        assert_eq!(test_out["results"][0]["determinism"]["pass"], true);

        // 3. `run` recording inputs + snapshot, followed by `replay --expect-hash` and `diff`!
        let tmp = TempDir::new("cli");
        let rec_path = tmp.0.join("inputs.json");
        let snap_path = tmp.0.join("snap.bin");

        let run_out = scrim::exec(
            &GAME,
            &s(&[
                "run",
                smoke.to_str().unwrap(),
                "--record-inputs",
                rec_path.to_str().unwrap(),
                "--snapshot",
                snap_path.to_str().unwrap(),
                "--print",
                "treasury.credits,treasury.deliveries",
            ]),
        )
        .unwrap();
        assert_eq!(run_out["ok"], true);
        let hash = run_out["hash"].as_str().unwrap().to_string();

        let rep_out = scrim::exec(
            &GAME,
            &s(&[
                "replay",
                rec_path.to_str().unwrap(),
                "--game",
                game_toml.to_str().unwrap(),
                "--ticks",
                "120",
                "--expect-hash",
                &hash,
            ]),
        )
        .unwrap();
        assert_eq!(rep_out["ok"], true, "{rep_out}");
        assert_eq!(rep_out["hash"], hash);

        // `diff` identical scenarios vs differing seeds
        let diff_same = scrim::exec(
            &GAME,
            &s(&["diff", smoke.to_str().unwrap(), smoke.to_str().unwrap()]),
        )
        .unwrap();
        assert_eq!(diff_same["identical"], true);

        let diff_seed = scrim::exec(
            &GAME,
            &s(&[
                "diff",
                smoke.to_str().unwrap(),
                smoke.to_str().unwrap(),
                "--seed-a",
                "1",
                "--seed-b",
                "2",
            ]),
        )
        .unwrap();
        assert_eq!(diff_seed["identical"], false);
        assert_eq!(diff_seed["first"]["path"], "seed");

        // Custom verb `status` works and strictly rejects extra args / unknown flags
        let st_out = scrim::exec(&GAME, &s(&["status", smoke.to_str().unwrap()])).unwrap();
        assert_eq!(st_out["ok"], true);
        assert_eq!(st_out["hash"], hash);
        assert_eq!(
            scrim::exec(&GAME, &s(&["status", smoke.to_str().unwrap(), "extra"]))
                .unwrap_err()
                .code,
            "E-USAGE"
        );
        assert_eq!(
            scrim::exec(&GAME, &s(&["status", "--bogus"]))
                .unwrap_err()
                .code,
            "E-USAGE"
        );
    }

    #[test]
    fn fuzz_clean_passes_and_planted_bug_shrinks_automatically() {
        let root = manifest_dir();
        let clean = root.join("scenarios/fuzz_clean.toml");
        let buggy = root.join("scenarios/fuzz_planted_bug.toml");

        let clean_out = scrim::exec(
            &GAME,
            &s(&[
                "fuzz",
                clean.to_str().unwrap(),
                "--seeds",
                "4",
                "--ticks",
                "180",
            ]),
        )
        .unwrap();
        assert_eq!(clean_out["ok"], true, "{clean_out}");

        let bug_out = scrim::exec(
            &GAME,
            &s(&[
                "fuzz",
                buggy.to_str().unwrap(),
                "--seeds",
                "25",
                "--ticks",
                "240",
                "--rate",
                "12.0",
            ]),
        )
        .unwrap();
        assert_eq!(bug_out["ok"], false, "fuzz must discover the planted bug");
        let orig = bug_out["original_events"].as_u64().unwrap();
        let shrunk = bug_out["shrunk_events"].as_u64().unwrap();
        assert!(
            shrunk <= 3 && shrunk < orig,
            "expected tight shrink: orig={orig}, shrunk={shrunk}, out={bug_out}"
        );
        assert!(bug_out["repro_input_toml"].is_string());
    }

    #[test]
    fn zero_global_multi_game_concurrent_isolation() {
        // Two completely distinct `Game` definitions running in parallel threads in the same process!
        static OTHER_GAME: Game = Game {
            name: "bare-other",
            doc: "Second concurrent game with no plugins",
            plugins: &[],
            verbs: &[],
            root: ".",
        };
        let smoke = manifest_dir().join("scenarios/smoke.toml");
        let h1 = std::thread::spawn(move || {
            for _ in 0..4 {
                let out = scrim::exec(&GAME, &s(&["run", smoke.to_str().unwrap()])).unwrap();
                assert_eq!(out["ok"], true);
            }
        });
        let h2 = std::thread::spawn(|| {
            for _ in 0..4 {
                let out = scrim::exec(&OTHER_GAME, &s(&["describe"])).unwrap();
                assert_eq!(out["game"]["name"], "bare-other");
                assert_eq!(out["game"]["plugins"].as_array().unwrap().len(), 0);
            }
        });
        h1.join().unwrap();
        h2.join().unwrap();
    }
}
