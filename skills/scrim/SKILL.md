---
name: scrim
description: Build, inspect, test, diff, replay, and fuzz bit-exact cross-architecture deterministic Rust simulations using the Scrim engine (`scrim`, `scrim-core`, `scrim-math`).
---

# Scrim — Agent Skill (v1)

Scrim is a bit-exact, cross-architecture (`x86_64 == arm64`, `dev == release`) deterministic simulation engine in Rust designed for coding agents.

**Output & Exit Code Contract:**
- **stdout (pretty JSON):** Command execution reports — both `"ok": true` (exit `0`) and check/determinism/diff/fuzz failures with `"ok": false` and `"code": "E-INVARIANT" | "E-DETERMINISM" | ...` (exit `1`).
- **stderr (JSON):** CLI usage, I/O, schema, runner, and setup errors as `{"ok": false, "code": "E-*", "error": "..."}` (exit `1`).

## 1. Golden Rules (Non-Negotiable)

1. **Zero nondeterminism in simulation code:**
   - Never use `HashMap` or `HashSet` — always use `BTreeMap` / `BTreeSet` or sorted `Vec`.
   - Never read `SystemTime`, `Instant`, OS RNG, thread IDs, or env vars inside systems.
   - Never use platform `f32`/`f64` transcendentals (`sin`, `cos`, `atan2`, `exp`, `ln`, `powf`, `hypot`, `mul_add`) or native `f32::min`/`max`/`clamp` — always use `scrim_math::dmath::*` and `scrim_math::spatial::*`. Copy Scrim's root `clippy.toml` into your standalone game workspace and enable `[lints.clippy] disallowed_methods = "deny"` in `Cargo.toml` so `cargo clippy --all-targets -- -D warnings` enforces the exact `disallowed-methods` bans.
   - Never use mutable global or thread-local statics (`OnceLock`, `static Mutex`, `thread_local!`). Every `Sim` and `Host` is isolated.
   - Add `#![forbid(unsafe_code)]` to your simulation crate.
2. **Use game seconds, not tick counts:**
   - Read `ctx.dt()` (fixed seconds, `0.0` while paused), `ctx.elapsed()`, `ctx.every(period_s, key)`, and reflected `Cooldown` timers.
3. **Fail on zero samples:**
   - Detectors, expects, and invariants (including `no_stall`) fail automatically if `samples == 0`. Never write vacuous checks.
4. **Always inspect before guessing:**
   - Run `<game-bin> describe --game game.toml` (or `scrim describe --game game.toml`) first to get exact `game_file` settings (`tick_hz`, `[set]`, `runner`), reflected component/resource/event/command names, field types, units, `[lo..=hi]` ranges, enum variants, actions, and schedule order.

## 2. Minimal Standalone Game Workspace (`Cargo.toml` + `game.toml`)

An external game lives in its own Cargo workspace pointing at Scrim's crates (copy Scrim's `clippy.toml` alongside `Cargo.toml` for determinism linting):

```toml
# Cargo.toml
[workspace]

[package]
name = "my-sim"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
scrim = { path = "/path/to/scrim/crates/scrim" }
scrim-core = { path = "/path/to/scrim/crates/scrim-core" }
scrim-math = { path = "/path/to/scrim/crates/scrim-math" }
serde_json = "1"

[lints.clippy]
disallowed_methods = "deny"

[profile.dev]
opt-level = 1
debug = "line-tables-only"

[profile.dev.package."*"]
opt-level = 3
```

```toml
# game.toml
name = "my_game"
doc = "Short description of the simulation"
plugins = ["my_game"]
runner = "my-sim"          # Cargo package name (or relative path `./bin/my-sim`, no `..`)
tick_hz = 60               # Fixed simulation steps per second (1..=1000; default 120)

[set]
# Optional default reflected path overrides applied before scenario [sim.set]
```

## 3. Writing a Reflected Simulation Plugin (`src/lib.rs` + `src/main.rs`)

Declare every component, resource, event, and typed command with `reflect!` / `reflect_enum!`:

```rust
#![forbid(unsafe_code)]

use scrim::Game;
use scrim_core::glam::Vec2;
use scrim_core::{
    App, Assertion, Ctx, Error, Plugin, Sim, Value, reflect, reflect_enum,
};
use scrim_math::dmath;
use serde_json::json;

reflect_enum! {
    pub enum Mode {
        Idle,
        Work,
    }
}

reflect! {
    /// Component with inline unit and inclusive `[lo..=hi]` range.
    pub struct Agent {
        pub pos: Vec2 ["m"] [-1000.0..=1000.0] = Vec2::ZERO,
        pub energy: f32 ["pts"] [0.0..=100.0] = 100.0,
        pub mode: Mode = Mode::Work,
        pub active: bool = true,
    }
}

reflect! {
    /// Global resource (registered via `app.resource(Economy::default())`).
    pub struct Economy {
        pub gold: u64 = 100,
        pub ticks_boosted: u32 = 0,
    }
}

reflect! {
    /// Windowed simulation event (registered via `app.event::<TradeEvent>()`).
    pub struct TradeEvent {
        pub amount: u32 = 10,
    }
}

reflect! {
    /// Typed reflected input command (registered via `app.command::<OrderCmd>(doc)`).
    pub struct OrderCmd {
        pub mode: Mode = Mode::Work,
        pub bonus: f32 [-10.0..=10.0] = 0.0,
    }
}

fn init_world(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    for i in 0..4u32 {
        let e = ctx.spawn()?;
        ctx.insert(e, Agent {
            pos: Vec2::new((i as f32) * 2.0, 1.0),
            ..Agent::default()
        })?;
    }
    Ok(())
}

fn step_world(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let boost = ctx.action("boost") > 0.5;
    let mut econ = ctx.res_mut::<Economy>()?;
    let mut bonus = 0.0_f32;
    for order in ctx.commands::<OrderCmd>()? {
        bonus = dmath::clamp(bonus + order.bonus, -20.0, 20.0);
        econ.gold = econ.gold.saturating_add(5);
    }
    if boost {
        econ.ticks_boosted = econ.ticks_boosted.saturating_add(1);
    }
    drop(econ);

    let mut agents = ctx.write::<Agent>()?;
    for (e, mut a) in agents.iter_mut() {
        let jitter = ctx.rng().range(-0.1, 0.1);
        let speed = if boost { 4.0 } else { 2.0 };
        a.pos.x = dmath::clamp(a.pos.x + (speed + bonus * 0.1 + jitter) * dt, -900.0, 900.0);
        a.pos.y = dmath::clamp(a.pos.y + 0.5 * dt, -900.0, 900.0);
        ctx.derive("pos_x", e, a.pos.x);
    }
    if ctx.every(0.5, 1) {
        ctx.send(TradeEvent { amount: 10 })?;
        ctx.res_mut::<Economy>()?.gold += 10;
    }
    Ok(())
}

fn assert_min_gold(sim: &Sim, params: &Value) -> Result<Value, Error> {
    let raw = params.get("min").ok_or_else(|| {
        Error::path("my_game::min_gold requires integer parameter `min`")
    })?;
    let min = raw.as_u64().ok_or_else(|| {
        Error::path(format!("my_game::min_gold `min` must be a non-negative integer, got {raw}"))
    })?;
    let gold = sim.world.try_resource::<Economy>()?.gold;
    Ok(json!({ "pass": gold >= min, "gold": gold, "min": min }))
}

static ASSERTIONS: &[Assertion] = &[Assertion {
    name: "min_gold",
    params: "{ min: u64 }",
    doc: "Assert treasury gold reached at least `min`",
    f: assert_min_gold,
}];

fn build(app: &mut App) {
    app.component::<Agent>()
        .resource(Economy::default())
        .event::<TradeEvent>()
        .action("boost", "Hold to double movement speed")
        .command::<OrderCmd>("Assign mode and bonus impulse");
    app.system("my_game::init", init_world)
        .writes::<Agent>();
    app.system("my_game::step", step_world)
        .writes::<Agent>()
        .writes::<Economy>()
        .emits::<TradeEvent>();
    app.schedule(r#"
        startup = ["my_game::init"]
        [[tick]]
        name = "my_game::step"
    "#).expect("valid schedule");
}

pub static PLUGIN: Plugin = Plugin {
    name: "my_game",
    doc: "My deterministic simulation",
    build,
    methods: &[],
    assertions: ASSERTIONS,
};

pub static GAME: Game = Game {
    name: "my-sim",
    doc: "My standalone Scrim binary",
    plugins: &[&PLUGIN],
    verbs: &[],
    root: ".",
};
```

And `src/main.rs` is three lines:

```rust
#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    scrim::run(&my_sim::GAME)
}
```

### Important `App`, `Ctx`, and `scrim_math` Quick Reference
- **Manifest access:** Every system must declare `.reads::<T>()`, `.writes::<T>()`, `.reads_opaque::<T>()`, `.writes_opaque::<T>()`, `.emits::<T>()`, or `.spawns()` matching what it accesses in `Ctx` (`.writes::<T>()` implies read access and `ctx.insert` requires `.writes::<T>()`). Startup systems may spawn automatically; tick systems calling `ctx.spawn()` or `ctx.despawn()` MUST declare `.spawns()`.
- **`Ctx` read/write API:**
  - Components & resources: `ctx.read::<C>()`, `ctx.write::<C>()`, `ctx.res::<R>()`, `ctx.res_mut::<R>()`, `ctx.opaque::<T>()`, `ctx.opaque_mut::<T>()`
  - Entities: `ctx.spawn()`, `ctx.insert(e, comp)`, `ctx.despawn(e)`, `ctx.is_alive(e)`
  - Events & commands: `ctx.events::<E>()` (reads events since this system's last run), `ctx.send(ev)`, `ctx.commands::<Cmd>()`
  - Actions & timing: `ctx.action(name) -> f32`, `ctx.pressed(name) -> u32`, `ctx.released(name) -> u32`, `ctx.dt() -> f32`, `ctx.fixed_dt() -> f32`, `ctx.elapsed() -> f64`, `ctx.every(period_s, key) -> bool`, `ctx.tick() -> u64`
  - Determinism & telemetry: `ctx.rng()`, `ctx.rng_key().entity(e)` (`RngKey` is `Copy`, safe to pass into `ctx.par_each_mut`), `ctx.derive("name", e, val)`, `ctx.par_each_mut(slice, |i, x| ...)`
- **Key `scrim_math` functions:**
  - `scrim_math::dmath`: `sin`, `cos`, `sin_cos`, `tan`, `atan`, `atan2`, `asin`, `acos`, `asin_clamped`, `acos_clamped`, `exp`, `exp2`, `ln`, `log2`, `log10`, `powf`, `powi`, `hypot`, `cbrt`, `min`, `max`, `clamp`, `min_f64`, `max_f64`, `clamp_f64`
  - `scrim_math::spatial`: `lerp`, `move_toward`, `move_toward3`, `smoothstep`, `wrap`, `limit2`, `vec2_from_angle`, `quat_from_yaw`, `quat_from_axis_angle`, `quat_mul`, `quat_rotate_vec3`, `nlerp`, `slerp`, `looking_at`
- **Store names are `snake_case`:** `struct Agent` → `"agent"`, `struct Economy` → `"economy"`, `struct TradeEvent` → `"trade_event"`, `struct OrderCmd` → `"order_cmd"`. Use `app.component_in::<T>("ns")` / `app.command_in::<T>("ns", doc)` when disambiguating across plugins (`"ns::agent"`).
- **Drop resource guards before borrowing other stores** if the same system later borrows the same resource again (`drop(econ);`).
- **Verify `game.toml` in a unit test:** `scrim::Host::new(&GAME).check_game_file(Path::new("game.toml"), Some("my-sim")).unwrap();`.

## 4. Writing Declarative TOML Scenarios (`scenarios/*.toml`)

```toml
name = "smoke"
doc = "Determinism, invariants, and economy progression test"

[sim]
game = "../game.toml"
seed = 42
ticks = 120
record_channels = ["agent[*].pos[0]", "economy.gold"]

# Compact scripted inputs (press/hold/set/action/command); overlapping holds are rejected.
input = [
  { tick = 10, press = "boost", hold = 20 },
  { tick = 15, command = "order_cmd", data = { mode = "Work", bonus = 5.0 } },
]

[sim.set]
# Path overrides: resource paths apply before startup; component/action paths apply after startup.
"economy.gold" = 120

[sim.determinism]
at = [0, 60, 120]
rates = [30, 60]             # Render frame rates tested via `drive_at`
parallel = [false, true]     # Serial vs scoped-parallel verification
replay = true                # Verifies `Sim::record()` -> `Sim::replay()` parity
snapshot = true              # Verifies mid-run `Sim::try_snapshot()` -> `Sim::restore()` parity

[[sim.detector]]
name = "low_energy"
when = "agent[*].energy < 1.0"
budget = 0
from_tick = 1

[[sim.expect]]
channel = "economy.gold"
stat = "max"                 # "max" | "min" | "mean" | "at" (with `at = <seconds>`)
above = 150.0
below = 10000.0
from_tick = 1

[[sim.invariant]]
kind = "no_nan"

[[sim.invariant]]
kind = "above_floor"
path = "agent[*].pos[1]"
min = 0.0

[[sim.invariant]]
kind = "non_negative"
paths = ["agent[*].energy", "economy.gold"]

[[sim.invariant]]
kind = "bounded_entities"
path = "agent"               # Omit `path` to bound total live entities
max = 8
leak = 0

[[sim.invariant]]
kind = "no_stall"
when = "agent[*].active"     # Must be component or resource (not event); 0 active samples FAILS
path = "agent[*].pos"        # Numeric vector or scalar component field over `[*]`
seconds = 0.25               # Measured in game seconds (pause-immune)
moved = 0.05

[[sim.assert]]
name = "my_game::min_gold"
params = { min = 150 }
```

### Channel & Path Syntax
- Resource field: `economy.gold`
- Component field across all entities: `agent[*].energy`
- Vector element across all entities: `agent[*].pos[1]` (canonical digits only: `[0]`, `[1]`, not `[01]`)
- Single entity component field: `agent[0].pos[0]`
- Event field (strictly previous completed tick): `trade_event.amount`
- Derived telemetry emitted via `ctx.derive("name", e, val)`: `derived.pos_x` (valid in `Recording`, `Detector`, and `Expect`, not `Invariant`)

## 5. CLI Verification Workflow

Run commands via your game binary (`cargo run -- ...`) OR via the bare `scrim` binary (which automatically reads `game.toml`'s `runner` and delegates!):

| Command | Purpose |
| --- | --- |
| `my-sim describe --game game.toml` | Full JSON schema + `game_file` metadata (`tick_hz`, `[set]`, `runner`), `components`, `resources`, `events`, `opaque`, `actions`, `commands`, `systems`, `schedule`, `invariants`, `errors` |
| `my-sim describe api` | Stable public Rust API reference |
| `my-sim describe invariants` | Built-in invariant catalog + parameter lists |
| `my-sim describe errors` | Machine-readable catalog of all `E-*` error codes |
| `my-sim run scenarios/smoke.toml --det --print economy.gold` | Run one scenario with determinism suite & print paths |
| `my-sim run scenarios/smoke.toml --record-inputs out.json --snapshot snap.bin` | Capture input record and binary snapshot |
| `my-sim test scenarios/` | Discover and run every scenario (with `[sim.determinism]` enabled by default; `--no-det` to skip) |
| `my-sim replay out.json --scenario scenarios/smoke.toml --expect-hash <HEX>` | Replay recorded inputs using the scenario's `game.toml`, `[sim.schedule]`, `[sim.set]`, `tick_hz`, and default `ticks` (or pass `--game game.toml --ticks N --set ...`) |
| `my-sim diff a.toml b.toml --seed-a 1 --seed-b 2 --set-a k=v --set-b k=v` | Compare two runs; returns exit `0` (`ok: true`) when identical or exit `1` (`ok: false, code: "E-DETERMINISM"`) with `first`, `first_world_diff` (when `first` is metadata like `seed`), and differing `sections` |
| `my-sim diff snap_a.bin snap_b.bin --game game.toml` | Structurally diff two binary snapshots |
| `my-sim fuzz scenarios/smoke.toml --seeds 20 --start-seed 0 --ticks 300 --rate 8.0 --burst 0.15 --set k=v --invariant SPEC --shrink-budget 300 --out-repro repro.toml` | Seeded monkey fuzzing across all actions & typed commands; checks runtime errors, `[[sim.detector]]`, and `[[sim.invariant]]` (defaulting to `no_nan`, not `expect`/`assert`); fails on 0 samples, auto-shrinks via `ddmin` + hold shortening, reports shrunk `failure` (+ `original_failure` if changed), and writes a portable runnable `repro.toml` |

You can also invoke every command in-process in Rust tests via `scrim::exec(&GAME, &args)` with zero global state.

## 6. Error Code Recovery Table

| Code | Meaning & Immediate Fix |
| --- | --- |
| `E-USAGE` | Unknown flag or malformed CLI arg — check `my-sim help` (unknown flags are always rejected, never ignored) |
| `E-IO` | Filesystem read/write failure when loading or saving a scenario, `game.toml`, snapshot, or recording — verify path and permissions |
| `E-SCENARIO` | Bad TOML key (`deny_unknown_fields`), missing plugin, invalid `tick_hz`, 0 fuzz targets/ticks, or vacuous `[sim.determinism]` |
| `E-RUNNER` | Delegated `runner` missing, failed to build, symlink-escaped game dir, or looped (`SCRIM_DELEGATE_DEPTH`) |
| `E-PATH` | Typo in store/field/channel/command name or type mismatch — run `describe --game game.toml` to inspect exact names |
| `E-RANGE` | Value outside field's `[lo..=hi]` range — clamp via `scrim_math::dmath::clamp` or widen the declared range |
| `E-ACCESS` | System accessed a store not declared in `.reads::<T>()` / `.writes::<T>()` / `.reads_opaque::<T>()` / `.writes_opaque::<T>()` / `.emits::<T>()` / `.spawns()` |
| `E-SCHEDULE` | Unknown system in schedule, dependency cycle, or parallel read/write/spawn conflict — add `after = [...]` or fix access |
| `E-SNAPSHOT` | Truncated/corrupt/mismatched snapshot or `DecodeLimits` exceeded |
| `E-DETERMINISM` | State diverged across rates, serial/parallel, replay, snapshot, or `diff` — inspect `first`, `first_world_diff`, and `sections` |
| `E-INVARIANT` | Invariant, detector, expect, assertion, or fuzz check failed (check `samples == 0` and `why` for vacuous checks) |
| `E-SYSTEM` | Domain error returned by a user simulation system or plugin method |
| `E-MATH` | Deterministic math domain error or invalid numeric invariant violation |
| `E-IP-CHECK` | Clean-room / IP scanner detected forbidden reference tokens, markers, or symlinks |
