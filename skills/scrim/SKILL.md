---
name: scrim
description: Build, inspect, test, diff, replay, fuzz, simulate 3D physics, navigation, skeletal animation, and spatial chunk streaming, and headlessly render & visually verify bit-exact cross-architecture deterministic Rust 3D simulations using the Scrim engine (`scrim`, `scrim-core`, `scrim-math`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-render`).
---

# Scrim — Agent Skill (v2)

Scrim is a bit-exact, cross-architecture (`x86_64 == arm64`, `dev == release`) deterministic simulation engine in Rust designed for coding agents.

[Find a feature by game task](../../docs/GAME_GUIDE.md) for worked examples and checks across crates.

**Output & Exit Code Contract:**
- **stdout (pretty JSON, or NDJSON on live streaming commands):** Standard commands emit pretty JSON — both `"ok": true` (exit `0`) and check/determinism/diff/fuzz failures with `"ok": false` and `"code": "E-INVARIANT" | "E-DETERMINISM" | ...` (exit `1`). Live streaming commands (`run --serve`, `run --mcp`, `attach`) emit strict single-line NDJSON frames with zero trailing pretty JSON on exit.
- **stderr (JSON):** CLI usage, I/O, schema, control, runner, and setup errors as `{"ok": false, "code": "E-*", "error": "..."}` (exit `1`).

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
scrim-physics = { path = "/path/to/scrim/crates/scrim-physics" } # Optional: deterministic 3D rigid bodies, character controller, spatial queries
scrim-nav = { path = "/path/to/scrim/crates/scrim-nav" }         # Optional: deterministic 3D navmesh builder, A* + funnel pathfinding, obstacles & crowd avoidance
scrim-anim = { path = "/path/to/scrim/crates/scrim-anim" }       # Optional: deterministic 3D skeletal animation, blending, IK, springs & motion telemetry
scrim-stream = { path = "/path/to/scrim/crates/scrim-stream" }   # Optional: deterministic spatial chunk streaming, hysteresis rings, commit/memory budgets & QA telemetry
scrim-render = { path = "/path/to/scrim/crates/scrim-render" }   # Optional: 3D Render IR, headless PBR clip capture, visual invariants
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
- **Manifest access:** Every system must declare `.reads::<T>()`, `.writes::<T>()`, `.reads_opaque::<T>()`, `.writes_opaque::<T>()`, `.emits::<T>()`, their conditional reflected counterparts (`.reads_if_registered::<T>()`, `.writes_if_registered::<T>()`, `.emits_if_registered::<T>()`), or `.spawns()` matching what it accesses in `Ctx` (`.writes::<T>()` implies read access and `ctx.insert` requires `.writes::<T>()`). Startup systems may spawn automatically; tick systems calling `ctx.spawn()` or `ctx.despawn()` MUST declare `.spawns()`.
- **`Ctx` read/write API:**
  - Components & resources: `ctx.read::<C>()`, `ctx.write::<C>()`, `ctx.res::<R>()`, `ctx.res_mut::<R>()`, `ctx.opaque::<T>()`, `ctx.opaque_mut::<T>()`, plus permission probes `ctx.can_read::<T>()`, `ctx.can_write::<T>()`, `ctx.can_emit::<E>()` (`reads_if_registered` / `writes_if_registered` and `can_read` / `can_write` cover **reflected stores only**: `false` for unregistered types, `Command`s, and `Kind::Opaque`; `reads_if_registered`/`writes_if_registered` reject `Kind::Opaque` with `E-SCHEDULE` — use `reads_opaque`/`writes_opaque` for opaque stores)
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
- **Ordering already-scheduled plugins (no bridge system):** When two plugins both self-schedule `[[tick]]` entries touching a shared store (e.g., `nav::step` writing `Transform` and `stream::step` reading `Transform`), do **not** re-declare either `[[tick]]` entry (duplicates fail with `E-SCHEDULE`). Add an ordering edge instead:
  - In Rust: `app.plugin(&scrim_nav::PLUGIN).plugin(&scrim_stream::PLUGIN).order_tick("nav::step", "stream::step");`
  - In a schedule fragment: `[[order]]` with `first = "nav::step"` and `then = "stream::step"`
  - In `game.toml` / scenario overrides: `[[schedule.order]]` / `[[sim.schedule.order]]` with `first` and `then` (also marks `GameFile::has_runtime_settings() == true`, deduplicates across game + scenario, and is preserved by `fuzz --out-repro`).
  - Order edges apply only to `[[tick]]` systems (startup-only systems emit a phase hint; unknown/unscheduled names, self-edges direct or post-`replace`, and cycles fail with `E-SCHEDULE`), redirect across `replace`, preserve transitive chains across `disable`, and produce bit-identical `Sim::state_hash()` to inline `after = [...]`.

**Pause for equipment.** Run `cargo run -p scrim-core --example paused_equipment` for local previews, frozen combat and replayable typed commits. A pause requested this tick applies to the next one.
See `crates/scrim-platform/tests/paused_equipment.rs` for held controls and clock reset. Paused ticks consume taps and age the two-tick event window. Include them in replay length.

**Snapshot compatibility & layout IDs (`SCRSNAP2` / `SCRSNPT2`).** Binary simulation snapshots (`Sim::try_snapshot` / `Sim::snapshot` / `Sim::restore`) and standalone world buffers (`World::to_bytes` / `World::from_bytes` / `World::put_tail` / `World::take_tail_with`) are **same-layout only** in pre-`1.0` alpha — cross-version migration across changed reflected types, store registrations, schedules, substeps, or tick rates is unsupported. Each store and event-tail header embeds its cached recursive 64-bit `StoreInfo::schema_hash()`, each pending-command header embeds its cached recursive 64-bit command schema hash, and `SCRSNAP2` snapshots also verify a trailing `Sim::schema_hash()`, so any top-level or nested `reflect!` / `reflect_enum!` layout change — or registered action/command/schedule/substep drift even when queues are idle — fails atomically with `E-SNAPSHOT` naming the mismatched store, command, or `layout_id` pair (never a misleading truncation or trailing-bytes error), and legacy `SCRSNAP1` / `SCRSNPT1` payloads fail with an explicit unsupported-format-version error. Persist and compare `Sim::layout_id()` (also exposed in live control `status`, `describe`, and the TCP `listening` banner, or `World::layout_id()` for standalone worlds) alongside saved snapshots before calling `restore()`. Doc-comment, unit, range, and default-only edits leave `layout_id()` unchanged; `Kind::Opaque` stores contribute `(name, Kind::Opaque)` and validate their own internal binary codec versions inside `LoadFn`.

**Per-tick desktop observation & catch-up early stop.** For external audio, telemetry, or haptics observers that must see every committed fixed tick even on sub-60 Hz displays or catchup frames without mutating reflected `Sim::world` state, use `LiveSession::step_frame_observing` / `LiveSession::step_with_timed_events_observing` (headless) or `DesktopRunner::new(...).with_tick_observer(|sim| ...)` (combinable with `.with_overlay(...)` behind the `window` feature). To stop a multi-tick catch-up frame right at the first committed tick satisfying a gameplay condition (e.g. freezing on a results screen with identical final tick, `InputRecord`, and `Sim::hash` across 30 Hz and 100 ms slow-draw schedules), use `LiveSession::step_frame_until` or `LiveSession::step_with_timed_events_until` with a read-only `FnMut(&Sim) -> std::ops::ControlFlow<()>` callback: returning `ControlFlow::Break(())` stops immediately, returns the actual committed tick count, leaves timed events after the last executed tick's interval queued in `pending`, zeroes `FixedStepClock::accumulator_s` (`FixedStepClock::alpha() == 0.0`; `ExtractContext::alpha()` is `0.0` when unpaused and `1.0` while `Time::paused == true`), and raises `last_time_dropped()` / `ExtractContext::time_dropped()` for that frame whenever unexecuted ticks or sub-tick remainder (`> fixed_dt_s * 1e-9`) were discarded (without leaking `time_dropped` onto the next frame after resume; set `Time::paused = true` or snap your presentation pose cache on the stop tick if you want identical interpolated presentation across exact and catch-up schedules).

**Smooth sub-tick desktop presentation.** For games that interpolate caller-owned previous/current poses across uneven display refresh rates (`40 / 42 / 45 / 60 / 120 / 144 Hz`) without altering simulation ticks or `Renderer` state, use `DesktopRunner::with_context(sim, bindings, cfg, |ctx: &ExtractContext<'_>| ...)` (combinable with `.with_tick_observer(...)` and `.with_overlay(...)`). `ExtractContext` exposes `sim()`, clamped `alpha() ∈ [0.0, 1.0]` (`1.0` while `Time::paused == true`, `0.0` at startup or immediately after shed/reset/early stop), `ticks_committed()`, `paused()`, and `time_dropped()` (true on stall clamping, anti-spiral shedding, minimize/occlusion resume, or early-stop remainder discard so callers can snap cleanly across discontinuities). Existing `&Sim` call sites (`DesktopRunner::new`, `run_desktop`, `run_desktop_with_overlay`) stay source-compatible with zero automatic blending.

**Opt-in bounded 2-slot overlapped desktop presentation (`scrim-platform` `window` or `ui` feature).** Keep serial `DesktopRunner` as the default for GPU-bound scenes and lowest input-to-submit latency. On CPU-bound scenes where extracting/preparing Frame `N + 1` (`Frame::reset_from_sim`, scene extraction, `OwnedPreparedFrame::prepare_or_return`) overlaps profitably with GPU encoding/submission of Frame `N`, opt into `OverlappedDesktopRunner::new(sim, bindings, cfg, overlap_cfg, |ctx, frame| -> Result<H, Error> { ... })` (combinable with `.with_overlay(|ctx: &SnapshotOverlayContext<'_, H>| ...)`, `.with_tick_observer(...)`, and `.with_metrics_observer(|m: OverlappedFrameMetrics| ...)`) or the display-free `OverlappedRenderPipeline<OffscreenTarget, H>` (reusable under `--features ui` or `--features window`). `OverlappedDesktopRunner` keeps `EventLoop`, `Window`, `Surface`, `Sim`, `get_current_texture()`, `pre_present_notify()`, `queue.present()`, and swapchain reconfiguration strictly on the main thread, recycles strictly `OVERLAP_FRAME_SLOTS = 2` `Frame` slots via `Frame::clear_for_reuse` / `Frame::reset_from_sim`, pairs every rendered `Frame` with its own immutable `Send` overlay snapshot `H` (pair directly with `UiOverlayRenderer::render_snapshot_overlay` when `ui` is enabled) so HUD overlays never desync 1 frame ahead, and exposes `OverlapPacingPolicy::{Immediate, BoundedLatencyWait { margin_ms, max_wait_ms }}` plus `OverlappedFrameMetrics` (`prep_ms`, `render_and_pace_ms`, `pre_sample_wait_ms`, `sample_to_submit_ms`) to verify CPU overlap vs. input age. To lower 3D fill-rate cost while keeping overlays and `LiveSession` input normalization at native surface resolution (with or without the `ui` feature), opt into `.with_scene_scale(scale)` (`scale` finite in `(0.0, 1.0]`, default `1.0`, validated eagerly with `E-USAGE`) on `DesktopRunner`, `OverlappedDesktopRunner`, or `OverlappedRenderPipeline::with_scene_scale`; rounded 1:1 sizes skip intermediate allocation/blit completely (dropping any cached scene target immediately on `0×0` minimize or return-to-native), `Renderer` initializes at resolved `[scene_w, scene_h]` so `with_renderer_init` warms internal targets with zero frame-0 resize, and `*Srgb` targets filter in linear light via hardware decode/encode while `*Unorm` fallback targets interpolate in sRGB-encoded space (`LoadOp::Clear`, `blend: None`, preserving premultiplied alpha for `transparent_background = true`; zero `Sim::hash` / `Frame::ir_hash` / `InputRecord` impact).

**Opt-in relative pointer capture (`scrim-platform` `window` feature, closes #252).** For first-person mouse-look alongside absolute UI/menu cursors, attach `.with_pointer_capture(PointerCapture::new(|sim| ...).with_status_observer(|status: &PointerCaptureStatus| ...))` on `DesktopRunner` or `OverlappedDesktopRunner` (`PointerCaptureMode::{Absolute, Relative}`, `PointerGrabMode::{None, Locked, Confined}`, `PointerCaptureError::{NotSupported, Failed(String)}`). When focused, unoccluded, and non-minimized in `Relative` mode, the runner tries `Locked -> Confined -> None` grab fallback, hides the cursor only on a successful grab, routes raw `DeviceEvent::MouseMotion` exclusively (ignoring `WindowEvent::CursorMoved` so deltas never double-count and keeping the frozen `pos` intact), resets the absolute baseline on every capture/release, focus, `CursorLeft`, occlusion, and `0×0` minimize transition, deduplicates status callbacks (transient `PointerCaptureError::Failed` retries on mode toggle, focus gain, occlusion clear, non-zero resize, and the first presented frame after resume or swapchain-occlusion recovery without per-frame grab storms — after `queue.present()` on `DesktopRunner`, or upon worker dispatch after `get_current_texture()` on `OverlappedDesktopRunner` — while `PointerCaptureError::NotSupported` persists across focus, occlusion, minimize, and swapchain-occlusion toggles and clears only when policy returns to `Absolute`), tracks swapchain occlusion separately from window occlusion (`Focused(true)` and non-zero `Resized` clear `LiveSession` occlusion and request redraw only when swapchain-occluded while the window is unoccluded, deferring capture re-acquisition until a frame presents/dispatches or `WindowEvent::Occluded(false)` clears it; skipped/timed-out redraws only re-evaluate policy), and performs terminal grab release + cursor restoration automatically on `CloseRequested`, runner errors, and `Drop`. `MouseWheel` does not trigger policy sync, tick-processed menu toggles release after the next `RedrawRequested` tick, and headless tests exercise a mock host rather than a live OS window backend. Strictly confined to `scrim-platform`'s `window` feature (zero changes to `scrim-core`, `scrim-render`, `PlatformConfig`, `LiveSession`, `PlatformEvent`, or `xtask/src/hash.rs`).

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

Run commands via your game binary (`cargo run -- ...`) OR via the bare `scrim` binary (`cargo install --path /path/to/scrim/crates/scrim` or `cargo run --manifest-path /path/to/scrim/Cargo.toml -p scrim -- ...`), which automatically reads `game.toml`'s `runner` and delegates!

| Command | Purpose |
| --- | --- |
| `my-sim help [--game game.toml]` | List built-in commands and game-defined `verbs` (`scrim help --game game.toml` delegates to the game's runner) |
| `my-sim help clip`, `my-sim clip --help`, `my-sim clip -h` | Read one command's `name`, `usage`, `doc` and `kind` without executing it. Bare `scrim help clip --game game.toml` asks the configured runner. Help takes precedence over other command arguments. Use `--` before a filename like `--help`. |
| `my-sim describe --game game.toml` | Full JSON schema + `game_file` metadata (`tick_hz`, `[set]`, `runner`), top-level `verbs`, `components`, `resources`, `events`, `opaque`, `actions`, `commands`, `systems`, `schedule`, `invariants`, `errors` |
| `my-sim describe scene [scene.toml] [--game game.toml]` | Declarative TOML scene schema (`extends`, `[resources.*]`, `[prefab.*]`, `[[entity]]`, nested `children`, `{ ref = "<name>" }` links) + valid component/resource stores; when `scene.toml` is given, runs 2-pass validation and emits resolved entities + `scene_hash` |
| `my-sim describe api` | Stable public Rust API reference |
| `my-sim describe invariants` | Built-in invariant catalog + parameter lists |
| `my-sim describe errors` | Machine-readable catalog of all `E-*` error codes |
| `my-sim run scenarios/smoke.toml --det --print economy.gold` | Run one scenario with determinism suite, print paths, and perf telemetry (`wall_ms`, `ticks_per_s`, `systems`, plus `write_costs` when `W-BIG-REFLECTED-WRITE` triggers) |
| `my-sim run scenarios/smoke.toml --seeds 5 --events` | Run multi-seed sweeps (`--seeds N`, cannot combine `N > 1` with single-file output flags) and collect per-tick events (`--events`, capped at `10_000` with `events_total` and `events_truncated`) |
| `my-sim run scenarios/smoke.toml --events --every 10 --print economy.gold --trace trace.jsonl` | Sample `--print` paths every `N` ticks (`--every N`) and write atomic JSONL traces (`--trace`, capped at `64 MiB` `E-IO`, written even on invariant failure; `--events` flushes each sampled window `(prev_tick, tick]` into its trace row) |
| `my-sim run scenarios/smoke.toml --record-inputs out.json --record flight.rec --snapshot snap.bin` | Capture input record, flight recording, and binary snapshot |
| `my-sim run scenarios/smoke.toml --serve [127.0.0.1:PORT]` | Start a loopback-only NDJSON JSON-RPC 2.0 live control server (`127.0.0.0/8` or `[::1]`, prints a single NDJSON `listening` line on stdout; zero threads, per-connection 30 s I/O timeout, file snapshots confined under scenario dir) |
| `my-sim run scenarios/smoke.toml --mcp` | Start an MCP NDJSON stdio server (`2025-06-18` / `2025-03-26` / `2024-11-05`, zero `Content-Length` headers, zero stray stdout) exposing all 13 `scrim_*` live control tools |
| `scrim ctl 127.0.0.1:PORT <method> [--params <json>] [--param k=v]... [--param-str k=v]...` | Send a one-shot JSON-RPC 2.0 control request (`describe`, `status`, `pause`, `resume`, `step`, `get`, `set`, `input`, `command`, `snapshot`, `restore`, `hash`, `quit`) to a running `--serve` session (`--param-str` preserves raw strings such as hex snapshots starting with digits, numeric slot names, and relative paths) |
| `scrim attach 127.0.0.1:PORT [--timeout-ms N]` | Attach an interactive NDJSON REPL to a running `--serve` session |
| `scrim plot flight.rec [--fields a,b] [--stats] [--png chart.png] [--width 1024] [--height 512]` | Inspect a binary `.rec` recording: emit per-channel stats JSON and/or render a pure-Rust deterministic RGBA8 PNG chart (works directly on bare `scrim`) |
| `my-sim perf run scenarios/smoke.toml [--scene scene.toml] [--seed N] [--ticks N] [--warmup 2] [--iters 9] [--parallel|--serial] [--set k=v]... [--measure-snapshot] [--lane advisory|strict] [--budget-ms F] [--max-p95-ms F] [--max-p99-ms F] [--min-ticks-per-s F] [--max-entities N] [--max-snapshot-bytes N] [--out report.json]` | Benchmark fresh `Sim` build & step latency (`median/p95/p99/mad/iqr/stddev/cv`, per-system aggregates); deterministic caps always judge, wall-clock caps judge in `--lane strict` (`--out` writes even on `ok: false`) |
| `my-sim perf ab a.toml [b.toml] [--scene-a s.toml] [--scene-b s.toml] [--seed-a N] [--seed-b N] [--ticks N] [--warmup 2] [--blocks 12] [--parallel-a|--serial-a] [--parallel-b|--serial-b] [--set-a k=v]... [--set-b k=v]... [--alpha 0.05] [--min-effect-pct 5.0] [--max-abs-delta-ms F] [--max-regress-pct F] [--boot-iters 2000] [--stat-seed 0] [--lane advisory|strict] [--require-same-hash] [--measure-snapshot] [--out ab.json]` | Interleaved `AB`/`BA` paired benchmark using exact Wilcoxon signed-rank DP, joint `SplitMix` bootstrap 95% CIs, Cliff's delta, and Welch's `t` (rejects mismatched `ticks`/`tick_hz` & vacuous `ticks = 0`) |
| `my-sim perf sweep scenarios/smoke.toml --axis ticks=50,100,200,400 [--axis parallel=false,true] [--scene s.toml] [--seed N] [--ticks N] [--warmup 1] [--iters 5] [--measure-snapshot] [--plot sweep.svg] [--png sweep.png] [--width W] [--height H] [--out sweep.json]` | 1D/2D parameter sweep over virtual (`ticks`, `seed`, `parallel`, `scene`) or reflected paths with 1D log-log `scaling_exponent` and deterministic SVG/PNG charts |
| `scrim metrics extract artifact.json [--from auto|run|perf|trace|rec|inspect|clip|img-diff] [--fields a,b] [--format json|csv|tsv] [--max k=V]... [--min k=V]... [--out out.csv]` | Extract flat scalar metrics or RFC-4180 CSV/TSV (formula-neutralized on text columns; JSON stdout when `--out` omitted; unknown `--fields` fails `E-PATH`, missing/0-sample bounds fail `E-INVARIANT`) |
| `scrim metrics record store.jsonl artifact.json [--from auto|...] [--label NAME] [--tag k=v]...` | Validate existing JSONL store (`E-SNAPSHOT` with line number on corruption) and atomically append a canonical metrics record (`64 MiB` / `100_000` line cap, TOCTOU-checked) |
| `scrim metrics compare baseline.json|store.jsonl candidate.json [--baseline-label NAME] [--from-baseline auto|...] [--from-candidate auto|...] [--rule key:dir[:abs=F][:rel=F]]... [--max-abs F] [--max-rel-pct F] [--max k=V]... [--min k=V]... [--lane advisory|strict] [--require-same-hash] [--allow-mismatch] [--out report.json]` | Compare baselines with directional tolerances (`lower_is_better`, `higher_is_better`, `exact`, supporting `::`-scoped keys), environment/profile compatibility checks (`E-SCENARIO`), and advisory vs strict gating |
| `my-sim test scenarios/` | Discover and run every scenario (with `[sim.determinism]` enabled by default; `--no-det` to skip; skips `scenes/`, `prefabs/`, `target/`, and dot-dirs during recursive directory discovery) |
| `my-sim replay out.json --scenario scenarios/smoke.toml --expect-hash <HEX>` | Replay recorded inputs using the scenario's `game.toml`, `[sim] scene`, `[sim.schedule]`, `[sim.set]`, `tick_hz`, and default `ticks` (or pass `--game game.toml --ticks N --set ...`) |
| `my-sim diff a.toml b.toml --seed-a 1 --seed-b 2 --set-a k=v --set-b k=v` | Compare two runs; returns exit `0` (`ok: true`) when identical or exit `1` (`ok: false, code: "E-DETERMINISM"`) with `first`, `first_world_diff` (when `first` is metadata like `seed`), and differing `sections` |
| `my-sim diff snap_a.bin snap_b.bin --game game.toml` | Structurally diff two binary snapshots |
| `my-sim fuzz scenarios/smoke.toml --seeds 20 --start-seed 0 --ticks 300 --rate 8.0 --burst 0.15 --domain pick=int:1..8 --domain wheel=float:-120.0..120.0 --set k=v --invariant SPEC --shrink-budget 300 --out-repro repro.toml` | Seeded monkey fuzzing across all actions & typed commands; optional per-`delta`-action inclusive `[min, max]` sampling domains via `[sim.fuzz.domain]` (`{ kind = "int" | "float", min = ..., max = ... }`) or repeatable `--domain <action>=int|float:<min>..<max>` (CLI overrides scenario per action; default `delta` stays `[-1, 1]`); emits deterministic `action_summary` (`kind`, `domain` for `delta` actions only, generated-event `count`, `min`, `max` excluding synthetic `Press`/`Axis` releases) on both pass and fail; checks runtime errors, `[[sim.detector]]`, and `[[sim.invariant]]` (defaulting to `no_nan`, not `expect`/`assert`); fails on 0 samples, auto-shrinks via `ddmin` + hold shortening, reports shrunk `failure` (+ `original_failure` if changed), and writes a portable runnable `repro.toml` preserving exact shrunk values |

You can also invoke every command in-process in Rust tests via `scrim::exec(&GAME, &args)` with zero global state. To populate initial entities/resources declaratively instead of hardcoding startup spawns, point `[sim] scene = "scenes/arena.toml"` at a relative TOML scene file (`extends`, `[resources.*]`, `[prefab.*]` with `extends` & `children`, `[[entity]]` with `parent = "<name>"` or nested `children`, and `{ ref = "<name>" }` symbolic `Entity` links — prefab children qualify recursively as `<instance>/<child>` and `scrim test <game>/` automatically skips `scenes/` and `prefabs/` subdirectories); validation runs atomically before spawning any entity, and `run`, `test`, `replay --scenario`, `diff`, `fuzz`, `inspect`, and `clip` all honor `[sim] scene` identically.

## 6. Visual Verification & 3D Rendering (`scrim-render`)

Scrim enforces a strict `sim -> view` boundary: rendering takes an immutable `&Sim` and produces a strongly-typed Rust [`Frame`] (never mutating simulation state or `Sim::hash()`).

> **Build-speed tip:** The first cold compile of a standalone workspace linking `scrim-render` (`wgpu`/`naga`/`ash` at `opt-level = 3`) takes ~2 minutes; subsequent incremental builds and Lavapipe clip captures take ~1 second. Sharing `CARGO_TARGET_DIR` across standalone workspaces eliminates repeat cold builds.

For rectangular lights, [Horizon Ring](../../docs/HORIZON_RING.md) preserves the directed clipping order. Compare the 0/1/6-panel control and real camera paths before attributing a GPU gain to the shader.

### 6.1 Pure Read-Only Scene Extractor (`ExtractFn`) & `render_verbs!`

Implement `fn(&Sim) -> Result<Frame, Error>` and wire `clip`, `inspect`, and `img-diff` into `Game::verbs` in one line (zero global state):

```rust
use scrim::Verb;
use scrim_core::{Error, Sim};
use scrim_core::glam::{Vec2, Vec3};
use scrim_math::spatial;
use scrim_render::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, PointLight, Primitive,
};

pub fn extract_scene(sim: &Sim) -> Result<Frame, Error> {
    let mut frame = Frame::from_sim(sim)?; // Copies sim.tick() and sim.try_elapsed()?
    let agents = sim.world.try_column::<Agent>()?;

    frame.camera = Camera {
        eye: Vec3::new(0.0, 9.5, 16.0),
        target: Vec3::new(0.0, 1.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 48.0,
        near: 0.1,
        far: 200.0,
    };
    frame.environment = Environment::default();
    frame.sun = DirectionalLight::default();
    // Up to MAX_POINT_LIGHTS (32) local point lights; at most MAX_SHADOWED_POINT_LIGHTS (4) may set casts_shadow = true.
    frame.point_lights.push(PointLight {
        position: Vec3::new(0.0, 4.0, 0.0),
        color: [0.2, 0.9, 1.0],
        intensity: 2.5,
        range: 16.0,
        casts_shadow: false,
    });

    // Checkerboard ground plane at y = 0.0 (checker_scale > 0 enables procedural world-XZ checker).
    frame.instances.push(
        Instance::new(
            1,
            "ground",
            Primitive::Plane { half_extents: Vec2::new(12.0, 12.0), subdivisions: 2 },
            Vec3::ZERO,
            Material {
                albedo: [0.36, 0.39, 0.43, 1.0],
                metallic: 0.04,
                roughness: 0.82,
                emissive: [0.0; 3],
                checker_scale: 0.5,
                ..Default::default()
            },
        )
        .with_cast_shadow(false),
    );

    // Grounded actor: Primitive::cube(hx, hy, hz) centered at y = ground_y + hy gives exact min.y = ground_y.
    for (idx, (_e, a)) in agents.iter().enumerate() {
        frame.instances.push(
            Instance::new(
                100 + idx as u64,
                format!("rover_{idx}"),
                Primitive::cube(0.7, 0.4, 0.9),
                Vec3::new(a.pos.x, 0.4, a.pos.y),
                Material::matte(0.86, 0.30, 0.16, 0.42),
            )
            .with_rotation(spatial::quat_from_yaw(0.0)),
        );
    }
    Ok(frame)
}

pub static VERBS: &[Verb] = scrim_render::render_verbs!(extract_scene);
```

**Render IR Essentials:**
- **Primitives:** `Primitive::cube(hx, hy, hz)`, `Primitive::sphere(r)`, `Primitive::cylinder(r, half_h)`, `Primitive::capsule(r, half_h)`, `Primitive::plane(hx, hz)`, `build_loft(sections, opts)` (default `LoftOptions::cap_mode = LoftCapMode::ConvexFan` emits centroid fans for convex ends; opt-in `LoftCapMode::EarClip` runs deterministic `f64` 2D ear-clipping directly over the `n` rim vertices for simple planar concave profiles up to `MAX_EAR_CLIP_RING_POINTS = 4096` and rejects non-planar, degenerate, or self-intersecting rings with `E-RENDER`), or `Primitive::Custom("name".into())` referencing `frame.custom_meshes.insert("name".into(), MeshData { vertices, indices })` (counter-clockwise outward winding, `Vertex::new(pos, normal, uv)`).
- **Materials & PBR Textures (glTF 2.0 + Surface Realism):** `Material::matte(r, g, b, roughness)` / `Material::matte_srgb(...)`, `Material::metal(...)` / `Material::metal_srgb(...)`, `Material::emissive(r, g, b, strength)`, or struct literal (`..Default::default()`). Register RGBA8 images in `frame.textures` with strict color spaces: `TextureData::from_rgba_srgb` for `.with_base_color_texture(key, uv_scale, uv_offset)` and `.with_emissive_texture(key, emissive_rgb)`; `TextureData::from_rgba_linear` for `.with_normal_texture(key, normal_scale)` (`+X` right / `+∇U`, `+Y` up / `-∇V`), `.with_metallic_roughness_texture(key)` (`G = roughness`, `B = metallic`), world-space triplanar `.with_micro_detail_texture(key, scale, strength)` (`R/G` slopes, `B` cavity, automatic pixel-footprint fade + Toksvig roughness folding, no mesh UVs required), and baked static diffuse lightmaps `.with_lightmap_texture(key, lm_uv_scale, lm_uv_offset)` / `.with_lightmap_uv_transform(...)` / `.with_lightmap_intensity(intensity)` (sampled with dedicated `ClampToEdge` linear filtering independent of `uv_scale`/`uv_offset`, using optional per-vertex UV1 streams from `frame.lightmap_uvs` (`LightmapUvData::new`) for custom meshes or falling back to UV0, preserving single-draw instancing across a shared lightmap atlas); use `.with_uv_transform(uv_scale, uv_offset)` when binding UV maps without `base_color_texture`. Opt in to deterministic CPU mipmap generation and isotropic trilinear filtering for minified material textures via `TextureData::with_mips(true)` (default `false`; inspect `generate_mips()`, `mip_level_count()`, `resident_byte_size()`, and conditional `to_inspect_json()` fields `generate_mips` / `mip_level_count` / `resident_byte_size`): both `Srgb` (in premultiplied linear light, avoiding dark/colored fringes across transparent borders) and `Linear` (per channel independently) downsample down to `1×1` via an exact NPOT polyphase separable box filter, full mip-chain `resident_byte_size()` is charged against `MAX_REGISTERED_TEXTURE_BYTES` / `MAX_FRAME_TEXTURE_BYTES` / `Renderer::cached_texture_bytes()`, and trilinear filtering applies to implicit-derivative `material_sampler` slots (`base_color`, `normal`, `metallic_roughness`, `emissive`, plus cutout shadow / occluded-highlight `base_color`), while explicit-LOD `0.0` slots (`micro_detail`, `lightmap`, `sun.light_filter`, `surface_field`) remain mip-0-only (enabling `with_mips(true)` on them or on unreferenced textures still budgets full `resident_byte_size()` and uploads the full chain when referenced) and anisotropy stays `1×` (alpha-coverage preservation for `alpha_cutoff` cutouts and Toksvig/renormalized normal mips are not performed). Inspect live registered vs. distinct referenced texture capacity across all eight slot sources (`sun.light_filter`, `surface_field`, and all six `Material` slots) anytime—including on unvalidated or over-budget frames—via hash-invisible `Frame::texture_budget() -> TextureBudget` (returning exact registered/referenced counts and `u64` byte totals using `resident_byte_size()`, `over_budget_bytes()`, `over_registered_bytes()`, `over_frame_count()`, `over_registered_count()`, `remaining_*()`, `largest_truncated()`, `missing_truncated()`, `is_within_limits()`, bounded sorted `missing_keys` capped at `MAX_TEXTURE_BUDGET_MISSING_KEYS = 16`, and top `MAX_TEXTURE_BUDGET_LARGEST_KEYS = 16` `largest_referenced: Vec<TextureBudgetEntry>` sorted by `(bytes DESC, key ASC)`); `Frame::validate()`, `Frame::to_inspect_json()`, and `Frame::ir_hash()` also emit complete, traversal-order-independent overage summaries (sampling up to 8 largest/missing keys; call `Frame::texture_budget()` for the full top-16 breakdown) when `MAX_TEXTURES`, `MAX_REGISTERED_TEXTURE_BYTES`, `MAX_FRAME_TEXTURES`, or `MAX_FRAME_TEXTURE_BYTES` is exceeded. Add organic surface shading with `.with_sss(strength, curvature)` (deterministic 129×65 Penner/d'Eon 6-Gaussian skin SSS LUT) and `.with_fuzz(color_rgb, strength)` (grazing sheen). Set `.with_alpha_cutoff(0.5)` for alpha-tested foliage/grating (opaque depth write + perforated shadows, overriding alpha blending); otherwise `albedo[3] < 1.0` or non-opaque base-color alpha routes to back-to-front translucency without shadow casting.
- **Opt-in Linear HDR & Post-FX (`frame.post_fx`):** Default `PostFxConfig { hdr_pipeline: false, msaa_samples: 1, .. }` runs zero-overhead single-pass rendering. Set `frame.post_fx.msaa_samples = 4` (validated `1 | 4`, probe `Renderer::msaa_4x_supported(hdr_pipeline)` / `Renderer::msaa_4x_fallback_reason(hdr_pipeline)`) for opt-in stateless 4× hardware MSAA across both SDR and linear HDR (including `transparent_background`, `SurfaceShader`, skinned meshes, HDR Pass 1a/1b refraction, and `MultiviewCapture`): keeps `alpha_to_coverage_enabled = false` (`alpha_cutoff` cutouts stay standard crisp alpha-tested), resolves `Depth32Float` via nearest covering sample (`min(d0..d3)`) when depth-reading passes are active (sharp silhouettes with slight foreground-coverage preference for depth post-FX), uses target storage-space color resolve on SDR (`*Srgb` linear vs `*Unorm` sRGB-encoded), skips Pass 1 Headroom Z depth priming while keeping `1×` Pass 0r planar reflections/shadows/probes (including `1×` Pass 0r depth priming), runs 4× `occluded_highlight` silhouettes resolved to matching `min`-depth (zero false positives on unoccluded sloped meshes), releases 4× color/depth VRAM immediately on `4× -> 1×` while retaining cached pipelines, and falls back cleanly to `1×` with `FrameRenderingTelemetry::{msaa_samples, msaa_fallback_reason}`. Set `frame.post_fx.hdr_pipeline = true` (probe `Renderer::hdr_supported()`) to preserve linear HDR emissive/specular energy in `Rgba16Float` + sampleable `Depth32Float` across `render()`, `render_to_view()`, and `MultiviewCapture` with multi-level `BloomConfig` (`threshold` in `[0.0, 65504.0]`, `soft_knee`, `intensity`, `mip_levels` `1..=5`), 15-tap depth-buffer `ContactAoConfig`, depth-bilateral trimmed `SsgiConfig` indirect bounce (half-res 12-tap IGN-rotated Vogel gather reading full-res `textureLoad` taps at `round(rot_dir * radius_px)` plus `R = 2.0` tent upsample and full-res orphan fallback, so sweeping `radius_px` or thin emitters across texel boundaries can step by 1 texel), 12-tap Vogel `DofConfig` bokeh with near-field bleed guard, post-pass Euclidean `depth_fog` (sky excluded; leave `false` to preserve inline fog on translucent glass), depth-discontinuity `OutlineConfig` (`depth_threshold` in `[1e-4, 10.0]`; raise on low-res grazing horizon planes), luminance-preserving `tint_key`, `exposure` (`(0.0, 64.0]`), `TonemapMode::{Aces, Reinhard, AgX}` (JSON `"aces"`, `"reinhard"`, `"agx"`), single-pass edge-aware `SpatialAaConfig`, and opt-in deterministic monochrome TPDF ±1-LSB `dither` (all `deny_unknown_fields`, validated via `Frame::validate()` with `E-RENDER`, and hashed canonically via `Frame::ir_hash()`).
- **Opt-in Per-Instance Directional Diffuse Bounce (`Instance::with_diffuse_irradiance`):** Attach `DiffuseIrradianceL1::new(r, g, b)` (three `[nx, ny, nz, constant]` linear RGB rows; negative directional coefficients allowed, non-finite values rejected) directly on moving/rotating `Instance`s so warm/cool room bounce follows them in both main and planar-reflection passes without consuming `surface_params`, polluting `emissive`, or breaking single-draw instancing (`main_draws`). Evaluated on the final perturbed world normal (post normal-map, micro-detail, contact shading, and `eval_surface`) with exact PBR diffuse/AO semantics, zero overhead when `None`, and bit-exact `ir_hash` preservation.
- **Opt-in Bounded Surface Shaders (`frame.surface_shaders`):** Register up to `MAX_SURFACE_SHADERS` (`64`) pure WGSL snippets (each `<= MAX_SURFACE_SHADER_BYTES`, `16 KiB`—an intentional Render IR guardrail bounding retained serde/preflight scanning, Naga/driver compile latency in `scrim-render`'s `32`-module/`64`-pipeline LRU cache, and fragment register pressure; keep hooks focused by splitting distinct materials across separate keys, sharing parameterized finishes via `Material::surface_params`, baking static multi-layer detail into PBR textures/`micro_detail_texture`, driving dynamic world-space grids with `SurfaceFieldConfig`, and enabling `scrim-kit`'s opt-in `surface-authoring` Cargo feature to compact heavily annotated multi-fragment WGSL offline with per-fragment budgets and `SurfaceSourceMap::remap_error_message` for exact `(fragment, line, col)` Naga diagnostic remapping; aggregate `<= MAX_REGISTERED_SURFACE_SHADER_BYTES`, `512 KiB`, including unreferenced persistent catalog entries across clips/pauses/room changes) via `SurfaceShaderData::new(wgsl)` keyed by `u64` in `frame.surface_shaders` and attach up to `MAX_FRAME_SURFACE_SHADERS` (`16`) distinct referenced hooks per frame with `Material::with_surface_shader(key, params)` (`params: [[f32; 4]; 4]`; `Material` stays `Copy` and instances contiguous in `frame.instances` (all visible with the same opacity class; for translucents, still adjacent with ascending index after back-to-front depth sort) sharing `(is_custom, mesh, skin_palette, surface_shader, mat_key)` (keyed by shader content hash) coalesce into one instanced draw—share one parameterized shader across related finishes like room vs. character metals instead of multiplying hooks). Unreferenced registered entries incur zero WGSL splicing, Naga compilation, or GPU pipeline cache pressure. Inspect live registered vs. referenced capacity anytime (even before `validate()`) via `Frame::surface_shader_budget() -> SurfaceShaderBudget`, conditional `to_inspect_json()` (`surface_shader_count`, `referenced_surface_shader_count`, `max_surface_shaders`, `max_frame_surface_shaders`, `surface_shaders`, and per-instance `surface_shader` plus canonicalized `surface_params` whenever an instance binds a shader or carries non-zero `surface_params`), and `FrameRenderingTelemetry::{surface_shaders, surface_shaders_registered}`; `Frame::validate()` budget errors report registered/referenced/unreferenced counts plus a bounded sample of unreferenced keys. Call explicit opt-in `Frame::retain_referenced_surface_shaders(&mut self) -> usize` to trim unreferenced keys before serialization or canonical hashing (never pruned silently; removing unused keys intentionally changes `Frame::ir_hash()`, and persistent-`Frame` callers should re-populate from their catalog via cheap `Arc`-backed `SurfaceShaderData::clone()` if needed later). Pre-compile all expected `(shader, target, blend, skinned, reflection_cw, sample_count)` variants before frame 0 via `Renderer::warm_surface_shaders(&frame)` / `Renderer::warm_surface_shaders_prepared(&prepared)` -> `SurfaceShaderWarmStats` (zero GPU submissions, zero `Sim` advancement, atomic on WGSL errors, preserving `last_render_stats()` / `last_shadow_diagnostics()` / `last_surface_shader_misses()` / `last_frame_timing()` / `frame_seq`; retains up to `MAX_SURFACE_SHADER_CACHE_PIPELINES` (`64`) pipelines without recompiling evicted `MAX_SURFACE_SHADER_CACHE_MODULES` (`32`) modules; in live desktop apps wire it into `DesktopRunner::with_renderer_init(|renderer, sim| ...)` or `OverlappedDesktopRunner::with_renderer_init(...)`), and inspect live per-frame compilation misses via `FrameRenderStats::{surface_shader_module_misses, surface_shader_pipeline_misses}` plus exact per-variant attribution (`shader_key`, `shader_hash`, `target`, `blend`, `skinned`, `reflection_cw`, `sample_count`, `module_compiled`, bounded to `MAX_SURFACE_SHADER_MISS_DIAGNOSTICS = 64` with `overflow_pipelines`, zero heap allocation on warm renders, preserved across rejected frames and `warm_*`/`pick_*`/`bake_reflection_probe`) via `Renderer::last_surface_shader_misses() -> Option<&SurfaceShaderMissReport>`. Implement `fn eval_surface(in: SurfaceInput) -> SurfaceOutput` (call `surface_output_from_input(in)` to inherit base PBR/texture values; `in` provides `world_pos`, `local_pos`, `world_normal`, `view_dir`, `uv`, `elapsed_s`, `base_albedo`, `base_roughness`, `base_metallic`, `base_emissive`, `base_alpha`, `params[4]`, and `field: vec4<f32>`). Pure helpers and `fwidth`/`dpdx`/`dpdy` derivatives are allowed; attributes, module-scope globals, WGSL/Naga texture types & built-in ops (ordinary identifiers like `texture_weight` are allowed), samplers, `discard`, barriers, atomic/subgroup built-ins, internal Scrim symbols, and module-scope declarations (`fn`/`struct`/`const`) shadowing WGSL/Naga predeclared built-ins or types (e.g. `inverseSqrt`, `normalize`, `vec3f`) are rejected at preflight, Naga compile/validation errors remap to 1-based snippet lines, lead with the innermost offending expression span (or `[enclosing function span only]` when no finer span exists), emit typed snippet-relative spans parseable via `parse_surface_diagnostic_spans(&err.message)` (`SurfaceDiagnosticSpan` / `SurfaceDiagnosticSpanRole`) with atomic cache preservation, and outputs are NaN/Inf/range sanitized before feeding Scrim's lighting, shadows, LTC area lights, planar reflections, skinning, billboards, and HDR post-FX (`eval_surface` runs in the main color pass, planar-reflection pass, `Renderer::bake_reflection_probe`, and `Renderer::pick_visible_instance*` / `fs_pick` for opaque/alpha-cutout instances; directional/point shadow-map and occluded-highlight cutouts follow base `albedo[3] * base_color_texture.a`, so set `cast_shadow = false` for procedural dissolves). Zero overhead and bit-exact `ir_hash` invariance when empty.
- **HDR depth priming.** [Headroom Z](../../docs/HEADROOM_Z.md) starts off everywhere. After profiling a workload with substantial opaque overdraw, call `renderer.set_depth_priming_enabled(true)` inside either desktop runner’s `with_renderer_init` before warming. Pass 1 depth priming is automatically skipped while `msaa_samples == 4` is active (while `1×` Pass 0r planar reflection priming still runs). Check `renderer.depth_priming_enabled()` to read the setting. Count `depth_prime_draws` and `reflection_prime_draws` within their respective draw totals. Verify final images separately from simulation and IR hashes. Leave it off for reference captures or measured slowdowns.
- **Pre-Frame Built-In Pass Warming & Setup Attribution (`Renderer::warm_passes*`):** Alongside `warm_surface_shaders`, eliminate first-frame or first-feature-enable stalls for Scrim's lazy built-in passes before frame 0 via `Renderer::warm_passes(&frame)` / `Renderer::warm_passes_prepared(&prepared)` (at `renderer.config()`) or `Renderer::warm_passes_for_size(&frame, width, height)` / `Renderer::warm_passes_for_size_prepared(&prepared, width, height)` (for explicit `render_to_view` swapchain dimensions) -> `PassWarmStats` (`target_size`, `counts: BuiltInPassSetupCounts`, `cpu_ms: BuiltInPassSetupTimings`). Shares the exact `ensure_*_pass` builders with live drawing to pre-create HDR/post-FX pipelines & bloom/SSGI targets, 4× MSAA pipelines & color/depth/resolve targets (`msaa_pipelines_built`, `msaa_targets_resized`, `msaa_ms`), HDR screen-space refraction targets, planar-reflection + blur pipelines (`filter_mips`) & targets, 2-split sun CSM atlas/staging, point-shadow atlas, skinning pipelines, SDR `transparent_background` translucent pipeline, SDR depth resize/upgrade, `occluded_highlight` pipelines/targets, and `@group(1)` shadow bind groups — with zero GPU draw submissions, zero frame mesh/texture/uniform uploads, atomic validation on errors, and zero mutation of `last_render_stats()` / `last_shadow_diagnostics()` / `last_surface_shader_misses()` / `last_frame_timing()` / `frame_seq`. In live desktop apps, call `renderer.warm_passes(&frame)?; renderer.warm_surface_shaders(&frame)?;` inside `DesktopRunner::with_renderer_init(|renderer, sim| ...)` or `OverlappedDesktopRunner::with_renderer_init(...)` (where `renderer.config()` already matches the initial physical swapchain size and `target_format()`). On live frames, inspect built-in setup counts via `FrameRenderStats::pass_setup` (`BuiltInPassSetupCounts`: per-family `*_pipelines_built` / `*_targets_resized` + `shadow_bind_group_rebuilds`, `is_empty()`, `total_pipelines_built()`, `total_targets_resized()`), depth resolves via `FrameRenderStats::msaa_depth_resolves`, and isolate built-in pass setup vs. custom `SurfaceShader` compilation inside `CpuTimingBreakdown::upload_prep_ms` via `CpuTimingBreakdown::{pass_setup_ms, surface_shader_compile_ms, pass_setup_breakdown}` (exact `0.0` when warm; zero wall-clock syscalls when timing is disabled).
- **Opt-In CPU & Non-Blocking GPU Pass Timings (`Renderer::set_timing_enabled`):** Enable opt-in CPU timing breakdown on any renderer (including `Renderer::new(...)`); hardware GPU pass timestamps additionally require `Renderer::new_with_gpu_timestamps(...)` (or `from_device` with `TIMESTAMP_QUERY`). `Renderer::last_frame_timing()` returns the latest CPU breakdown + monotonic newest `GpuTimingReport` snapshot, while `Renderer::poll_gpu_timings()` non-blockingly harvests and drains every completed GPU report buffered across internal slot recycles (bounded 64-report queue evicting oldest by `(frame_seq, view_index)`, sorted monotonically by `(frame_seq, view_index)`, remaining drainable after `set_timing_enabled(false)` including Metal's two-stage deferred resolve). Check `Renderer::gpu_timing_dropped_count()` for queue evictions (caller polled slower than 64 view reports) and `Renderer::gpu_timing_skipped_count()` for views skipped because all 4 in-flight query slots were occupied.
- **Opt-in Shared World-Space Linear Surface Field (`frame.surface_field`):** To feed a dynamic 2D linear RGBA simulation grid (water depth/flow, wetness, heat, scorch, snow) into `eval_surface(in: SurfaceInput)` via `in.field` independently of per-mesh UVs, rotation, and repeating material textures, register a `TextureData::from_rgba_linear` image in `frame.textures` and attach `frame.surface_field = Some(SurfaceFieldConfig::world_xz(tex_key, min_xz, max_xz))` (or arbitrary 3D planar `SurfaceFieldConfig::new(tex_key, origin, u_axis, v_axis)`). `Frame::validate()` enforces `TextureColorSpace::Linear` (rejecting `Srgb`), non-degenerate area `>= MIN_SURFACE_FIELD_AREA`, non-collinearity, finite `f32` projection rows, and shared `MAX_FRAME_TEXTURES`/`MAX_FRAME_TEXTURE_BYTES` budgets. All 4 channels (`R, G, B, A`) are raw linear `[0, 1]` data — `A < 1.0` NEVER classifies opaque meshes as translucent or alters shadow casting. Bound at `@group(1) @binding(6)` (`surface_field_tex`, reclaimed by packing the static `129×65` SSS LUT and `64×128` GGX LTC LUT into one `129×193` `Rgba16Float` `pbr_lut_tex` at `@group(1) @binding(2)`, keeping base `shader.wgsl` at `14 / 16` and spliced `SurfaceShader` pipelines at `15 / 16` fragment sampled textures — `1` slot still free under WebGPU `downlevel_defaults()`, `+0` samplers reusing `ClampToEdge` `lightmap_sampler`, `+0` bind groups, `+0` extra passes), so updating the grid under the same texture key each tick never invalidates cached `@group(2)` material bind groups and preserves single-draw instancing. Evaluates identically across main pass, Pass 0r planar mirrors, Pass 1b HDR refraction, baked reflection probes, and `MultiviewCapture`; default `None` delivers `in.field == vec4<f32>(0.0)` and preserves `ir_hash()` bit-identically. Inspect via `FrameRenderingTelemetry::surface_field_active` and `to_inspect_json()["surface_field"]`.
- **Opt-in Small-Scale Directional Shadow Bias (`frame.sun.shadow_bias`):** Default `None` preserves the legacy `0.02` normal offset, `0.0015` clip depth bias, and `4.0` m orthographic floor; for 1:1 metre tabletop props or close-up tools, set `frame.sun.shadow_bias = Some(DirectionalShadowBias::texel_default())` (scale-invariant `1.5` normal / `2.0` depth shadow texels, lifting the radius floor down to `0.01` m with `near = radius * 0.025`) or `DirectionalShadowBias::fixed(normal_bias, depth_bias)`.
- **Opt-in 2-Split Directional CSM (`frame.sun.shadow_cascade`):** For scenes switching between whole-room and close-up cameras sharing one `Frame` (e.g. a 12 m room + 22 cm workbench), set `frame.sun.shadow_cascade = Some(DirectionalShadowCascadeConfig::new(near_split_distance_m).with_blend_fraction(0.15))` (`near_split_distance_m` in `0.05..=200.0`, `blend_fraction` in `0.0..=0.5`, default `0.15`). Packs a camera-fitted, light-space texel-snapped Split 0 (with off-camera caster near-plane pull-back over `shadow_bounds`/scene AABB) side-by-side with whole-room Split 1 inside the existing `shadow_map` depth atlas (`[2 * split_size, split_size]`, `+0` fragment texture slots, `+0` samplers, `+0` bind groups; planar reflections and HDR `sun_shafts` sample Split 1 cleanly). Default `None` keeps single-map rendering and `ir_hash()` bit-identical; inspect per-view `world_texel_m`, `radius_m`, `depth_range_m`, and effective bias via `Renderer::last_shadow_diagnostics()` (`ViewShadowDiagnostics` / `SunShadowSplitDiagnostics`, hash-invisible observer) and `FrameRenderingTelemetry::sun_shadow_cascades`.
- **Opt-in Stateless Baked 2D Octahedral HDR Reflection Probe (`frame.reflection_probe`):** For curved metallic surfaces or multi-height glossy props that need local reflected room color alongside (or without) horizontal `planar_reflection`, explicitly bake an immutable, content-hashed `ReflectionProbeData` (`base_size` power of 2 in `16..=256`, `mip_levels` in `1..=6`, smallest mip `>= 4`, tightly packed `Rgba16Float` with deterministic CPU Hammersley GGX roughness prefiltering) via `Renderer::bake_reflection_probe(&frame, &ReflectionProbeBakeSpec::new(pos).with_exclude_ids([...]))` (or pure-CPU `ReflectionProbeData::from_linear_env_fn` / `from_cube_faces_linear`) and attach `frame.reflection_probe = Some(ReflectionProbeConfig::new(pos, data).with_box_bounds(room_aabb).with_intensity(1.0))`. Sampling binds `@group(1) @binding(8)` (`+1` fragment texture, `+0` samplers, `+0` bind groups) using seamless `+Y`-up octahedral border wrapping and manual 4-tap `textureLoad` trilinear interpolation with optional Lagarde box-projected parallax correction (gracefully falling back to unprojected directions outside `box_bounds`). Baking is strictly caller-owned and non-recursive (strips any existing `reflection_probe`/`planar_reflection`/`occluded_highlight`, preserves `last_render_stats()`/`last_shadow_diagnostics()`/`last_surface_shader_misses()`/`last_frame_timing()`); default `None` (or `intensity == 0.0`) keeps legacy sky IBL and `ir_hash()` bit-identical. Inspect via `FrameRenderingTelemetry::{reflection_probe_active, reflection_probe_size}` and `to_inspect_json()["reflection_probe"]`.
- **Opt-in Depth-Aware HDR Screen-Space Refraction & Beer–Lambert Depth Absorption (`Material::transmission`):** For refracting water streams, rippled glass, or transparent props without exposing raw scene textures to `eval_surface`, attach `Material::with_transmission(TransmissionConfig::new(factor, ior, thickness).with_attenuation_color(rgb))` (optionally chaining `.with_attenuation_distance(distance_m)` for opt-in Beer–Lambert depth-based absorption; `factor` in `0.0..=1.0`, `ior` in `1.0..=3.0`, `thickness` in `0.0..=16.0` world metres, `attenuation_color` in `[0.0, 1.0]^3`, `attenuation_distance` `None` or finite in `[MIN_TRANSMISSION_ATTENUATION_DISTANCE, MAX_TRANSMISSION_ATTENUATION_DISTANCE]` = `[1e-4, 10_000.0]` m; combining active transmission with `alpha_cutoff.is_some()` is rejected with `E-RENDER`). Requires `frame.post_fx.hdr_pipeline = true` (gracefully falls back to dielectric Fresnel alpha transparency in SDR, Pass 0r planar reflections, and reflection probe bakes, with explicit `FrameRenderingTelemetry::refraction_fallback_reason` in SDR). When at least one active transmissive instance (`factor > 0.0`) is visible in a camera view, the renderer splits Pass 1 into Pass 1a (`"main"` sky + opaque PBR) -> lazy full-res linear HDR color (`@group(1) @binding(9)`) and depth (`@group(1) @binding(10)`) snapshot copies -> Pass 1b (`"refraction"` back-to-front translucent + refractive PBR, timed under `"refraction"` in `FrameTimingReport` and counted in `FrameRenderStats::refraction_passes`; single-opaque-snapshot approximation — only opaque scene geometry enters the refraction snapshot). World-space Snell projection uses the final evaluated normal (including `SurfaceOutput.normal_offset` and normal maps) with `C¹` per-axis viewport-edge displacement shortening (exact interior for `headroom >= 3 * |delta|`, `>= 0.5×` border sampling slope for fixed `delta` so edge rows never stretch into flat bands) and final half-texel UV clamping, 4-tap `textureLoad` view-space linearized depth foreground rejection (zero foreground bleed across near and far depths), exact dielectric Fresnel energy conservation (respecting `metallic` and active `planar_reflection`), zero double-tonemapping (single Pass 3 tonemap), and zero copies/passes/allocations when unused, `factor == 0.0`, or culled (`ir_hash()` stays bit-identical at `TransmissionConfig::DEFAULT` and when `attenuation_distance == None`). With `attenuation_distance = Some(distance_m)`, each accepted opaque tap evaluates `T(path) = attenuation_color ^ (path / distance_m)` (log-product clamped at `-80.0`) on transmitted radiance only (leaving specular and planar reflections unabsorbed), where `path = min(max(z_bg - z_frag, 0), 1e15) / max(dot(-v, cam_fwd), 0.05)` is the bounded view-ray path estimate from the water surface to the accepted opaque hit (exact along the camera ray at `base_coord` and reusing the fragment's `cos_view` across Snell-displaced taps when `thickness > 1e-6 && ior > 1.0001`, working on both refracted and zero-displacement surfaces, respecting foreground rejection and `base_coord` fallback, feeding effective transmittance into inline fog inscatter, and treating off-screen refraction via smooth per-axis edge shortening + half-texel border clamp and no-opaque-hit sky depth `1.0` as `camera.far` — to avoid streaming-seabed pops when distant chunks evict, choose `attenuation_distance` / `attenuation_color` so `T(stream_out_radius) < 0.01` or place a deep abyss plane beneath the water). Inspect via `FrameRenderingTelemetry::{refraction_active, refractive_instances, refraction_fallback_reason}`, `FrameRenderStats::refraction_passes`, and `to_inspect_json()["transmission_instances"]`.
- **Opt-in Directional Sun Light Filter / Cookie (`frame.sun.light_filter`):** To project colored stained-glass sunlight or canopy/window gobos across static and moving receivers without per-receiver shaders or UV tricks, register an `Srgb` or `Linear` RGBA8 image in `frame.textures` and attach `frame.sun = frame.sun.with_light_filter(DirectionalLightFilter::new(tex_key, center, u_axis, v_axis).with_one_sided(true))` (`+u_axis` spans left `u = 0` to right `u = 1`, `+v_axis` spans bottom `v = 1` to top `v = 0` so top-down PNG row `0` maps to the top edge of upright `+Y` windows; validated non-degenerate area `>= MIN_LIGHT_FILTER_AREA` and non-collinearity, counted toward `MAX_FRAME_TEXTURES` / `MAX_FRAME_TEXTURE_BYTES`). The CPU computes exact `f64`-derived linear projection rows (`DirectionalLightFilter::projection_rows`) and the fragment shader samples `@group(1) @binding(11)` (`sun_light_filter_tex`, `15 / 16` fragment sampled textures total across spliced pipelines after packing SSS+LTC into `pbr_lut_tex` — `1` slot still remains under WebGPU `downlevel_defaults()`; `+0` samplers reusing `ClampToEdge` `lightmap_sampler`, `+0` bind groups, `+0` extra render passes) to modulate direct sun radiance (PBR diffuse/specular, skin SSS, sun grazing fuzz) and the shadowed direct-sun specular glint while leaving opaque depth shadows (mullions/pillars), ambient/probe IBL, point/area lights, and emissive untouched. Works automatically on moving receivers, `SurfaceShader` materials, Pass 0r planar mirrors, Pass 1b refractive surfaces, baked reflection probes, 2-split CSM, and `MultiviewCapture`; grazing/parallel sun (`|cos| < MIN_LIGHT_FILTER_COS`) falls back cleanly to unfiltered white `(1, 1, 1)` with telemetry `FrameRenderingTelemetry::{sun_light_filter_active, sun_light_filter_fallback_reason}`; default `None` preserves pixels and `ir_hash()` bit-identically. Inspect via `to_inspect_json()["sun"]["light_filter"]`.
- **Label selector matching:** Visual check `<label>` selectors match **exact** instance labels unless they end with a trailing `*` prefix wildcard (`grounded:rover*:0.0` matches `rover_0`, `rover_1`, whereas `grounded:rover:0.0` matches only exact label `"rover"`). Give elevated child attachments distinct prefixes (e.g. `turret_0`, `visor_0`) so `grounded:rover*:0.0` targets only grounded hulls.
- **Changing mesh cost.** Inspect `FrameRenderStats::custom_mesh_rehash_bytes` alongside CPU preparation time. Use `PreparedMesh` for immutable geometry. Scrim interleaves both cache digests for changing vertex and index data. See [mesh cache keys](../../docs/MESH_KEYS.md) for the benchmark and scope of the proof.
- **Custom mesh budgets & opt-in geometry/stream trimming (`Frame::custom_mesh_budget` / `Frame::retain_referenced_custom_meshes`):** Combined `frame.custom_meshes` + `frame.prepared_meshes` registrations are capped at `MAX_CUSTOM_MESHES` (`1_024`). Inspect live capacity anytime (including before `Frame::validate()` on over-cap, duplicate-key, missing-key, or orphan-stream frames) via hash-invisible `Frame::custom_mesh_budget() -> CustomMeshBudget` (`registered_raw`, `registered_prepared`, `registered_total`, `max_registered`, `referenced`, `unused_raw`/`unused_prepared`/`unused_total`, `missing_count`/`missing_names` & `duplicate_count`/`duplicate_names` sorted and capped at `MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES = 16`, `skin_influence_count`/`unused_skin_influence_count`/`orphan_skin_influence_count`, `lightmap_uv_count`/`unused_lightmap_uv_count`/`orphan_lightmap_uv_count`, plus `remaining_registered()`, `over_registered()`, `missing_truncated()`, `duplicate_truncated()`, `is_within_limits()`). `Frame::validate()` cap errors emit a raw/prepared/referenced/unused breakdown (plus up to 8 sorted `duplicate`/`missing` names) when custom meshes exceed `MAX_CUSTOM_MESHES`, and an unused/orphan breakdown (plus up to 8 sorted offending `orphan` keys from that stream map) when `skin_influences` or `lightmap_uvs` exceed `MAX_CUSTOM_MESHES`, suggesting `Frame::retain_referenced_custom_meshes()` only when unused entries exist (and noting additional merge/duplicate/orphan remediation whenever trimming alone still leaves the frame over cap). When rendering subsets of a large immutable geometry catalog, call explicit opt-in `Frame::retain_referenced_custom_meshes(&mut self) -> CustomMeshTrim` (`custom_meshes`, `prepared_meshes`, `skin_influences`, `lightmap_uvs`, `meshes_removed()`, `total_removed()`, `is_empty()`) to retain every `Primitive::Custom(name)` across all `Frame::instances` (including offscreen shadow casters and secondary views) while trimming unused raw/prepared geometry and parallel `skin_influences`/`lightmap_uvs` streams consistently in-place (preserving shared `PreparedMesh` `Arc`s, never masking missing or ambiguous duplicate referenced names, intentionally updating `Frame::ir_hash()` to match manual pruning bit-for-bit, and acting as a no-op on a second call).
- **Opt-In Headless Visible-Instance Pixel Picking (`Renderer::pick_visible_instance*`):** To query which opaque or alpha-cutout `Instance` is actually visible at a pixel `(px, py)` (top-left origin) after main-pass `alpha_cutoff` and procedural `SurfaceShader` (`eval_surface`) cutouts—without building CPU shader evaluators or fragile color-hacking passes—call `Renderer::pick_visible_instance(&frame, px, py)` / `pick_visible_instance_prepared(&prepared, px, py)` (at `frame.camera` and `renderer.config()`) or `pick_visible_instance_at(&frame, &camera, width, height, px, py)` / `pick_visible_instance_at_prepared(&prepared, &camera, width, height, px, py)` (evaluating the full `frame.instances`, not a `MultiviewCapture` subset) -> `Result<Option<PixelHit>, Error>` (`PixelHit { instance_index, id, label, depth }`, `None` on background). Lazily allocates its isolated `PickState` (`Rg32Uint` + `Depth32Float` within `downlevel_defaults()` `1` color attachment, `8 B/sample`, `Features::empty()`) only on the first validated query with opaque/cutout geometry (zero `PickState` GPU allocation until used, zero normal-frame overhead, zero `Frame::ir_hash()` impact, and accepts valid frames with `post_fx.hdr_pipeline = true` even on SDR-only adapters) using a `2×2`-aligned scissor rect so `fwidth`/`dpdx`/`dpdy`, texture mip selection, `in.field` (`surface_field`), `elapsed_s`, billboards, and GPU skinning match `fs_main` via shared `eval_main_surface`. Evaluates at single-sample (`1×`) pixel center (even when `post_fx.msaa_samples == 4`), excludes alpha-blended/transmissive instances, sky, UI overlays, post-FX/highlights, and planar-reflection images (mirrors return their own instance), and never mutates `last_render_stats()` / `last_shadow_diagnostics()` / `last_surface_shader_misses()` / `last_frame_timing()` or main renderer caches (Rule 3 observer isolation).
- **CPU-only builds & prevalidated skin preparation:** `scrim-render-ir` provides the zero-GPU, zero-PNG, `wasm32`-clean Render IR, procedural/lofted meshes, CPU LBS/DQS skinning, `ir_hash`, projection, and `SurfaceShaderData` preflight validation (re-exported identically from `scrim-render`). Reusing immutable `PreparedMesh` + `SkinInfluenceData` (cached `max_referenced_joint()`) + `SkinPaletteData` across skinned actors skips redundant bind-vertex/palette scans while keeping exact per-pose determinant, normal, and deformed `Aabb` validation; for large crowds with many independent `(mesh, palette)` pairs in one frame, opt into `PreparedFrame::prepare_with_workers(&frame, max_workers)` or `OwnedPreparedFrame::{prepare_with_workers, prepare_or_return_with_workers}` (`max_workers` clamped to `1..=MAX_PREPARE_WORKERS = 64`, automatically falling back to the zero-thread serial fast path for `<= 1` worker, `<= 1` distinct pair, `< MIN_PARALLEL_SKIN_VERTICES = 32_768` total skin vertices, or `wasm32`, while preserving bit-exact AABBs, `PreparedSkinStats`, `ir_hash`, culling, and frame-order error selection); inspect `PreparedFrame::skin_stats()` (`PreparedSkinStats`: `distinct_posed_pairs`, `skinned_instances`, `posed_vertices_walked`, `influence_blends_computed`, `normal_cofactor_fallbacks`) or run `cargo run --release -p scrim-render-ir --example skin_prepare_bench` for scaling diagnostics. `scrim-render` additionally supports `default-features = false` (adding PNG/contact-sheet and invariants) and `features = ["cli"]` (`inspect` and `img-diff` without GPU/wgpu); default features are `["gpu", "cli"]`.

### 6.2 Visual CLI Verbs (`inspect`, `clip`, `img-diff`)

All three verbs run through `<game-bin>` OR through bare `scrim` (which delegates via the scenario's `game.toml`, `./game.toml` in the current directory, or `--game <game.toml>`):

| Command | Purpose |
| --- | --- |
| `my-sim inspect <scenario.toml> [--at N] [--seed N] [--set path=val]... [--width W] [--height H] [--out inspect.json]` | **CPU-only (instant):** steps to tick `N`, verifies extractor never perturbs `Sim::hash()` and returns `frame.tick == N`, and emits `sim_hash`, `ir_hash`, camera, `scene_aabb`, and per-instance `world_aabb`, `on_screen`, `clipped`, `screen_bbox`, `coverage_pct`. |
| `my-sim clip <scenario.toml> [--out sheet.png] [--frames-dir dir] [--inspect-out inspect.json] [--seed N] [--ticks N] [--set path=val]... [--frames N \| --at t0,t1,...] [--width W] [--height H] [--shadow-size S] [--cols C] [--pad P] [--backend auto\|hardware\|software] [--check SPEC]...` | Renders a headless multi-frame PBR clip (`--backend software` selects Mesa Lavapipe with zero hardware GPU), emits per-frame `rendering` active-path/fallback telemetry (`backend`, `hdr_active`, `hdr_fallback_reason`, `msaa_samples`, `msaa_fallback_reason`, `bloom`, `contact_ao`, `ssgi`, `dof`, `spatial_aa`, `dither`, `sss_lut`, `shadows`, `sun_shadow_cascades`, `sun_light_filter_active`, `sun_light_filter_fallback_reason`, `surface_field_active`, `reflection_probe_active`, `reflection_probe_size`, `refraction_active`, `refractive_instances`, `refraction_fallback_reason`, `surface_shaders`, `surface_shaders_registered`), writes labeled contact sheet / individual PNGs / inspect JSON **even when visual checks fail**, and evaluates all `--check` invariants (each `checks[]` entry includes its exact CLI `"spec"`). |
| `my-sim img-diff <a.png> <b.png> [--out heatmap.png] [--amplify 1..=32] [--tolerance 0..=255] [--max-mae 0..=1] [--min-psnr >=0] [--max-diff-fraction 0..=1] [--max-contiguous-pixels N] [--exact] [--game game.toml]` | Compares two PNG renders, emits `exact_match`, `max_channel_diff`, `mean_abs_error`, `rmse`, `psnr_db`, `diff_pixels`, `diff_fraction`, and 8-connected `largest_diff_region` (`{"pixels": N, "bbox": [x0, y0, x1, y1]}` or `null`; `--tolerance` thresholds per-channel diffs for `diff_pixels`/`diff_fraction`/`largest_diff_region`), writes an optional amplified diff heatmap PNG, and enforces thresholds including `--max-contiguous-pixels` (exit `1`, `E-INVARIANT` on failure). Works identically on `<game-bin>` and bare `scrim` (auto-discovers `./game.toml` or accepts `--game <game.toml>`). Note: on Apple Silicon Metal, densely overlapping thin primitives using screen-space derivatives (`fwidth`/`dpdx`/`dpdy`, `normal_texture`, or `micro_detail_texture`) can vary by a few silhouette pixels across identical renders (`docs/GPU_WORKFLOW.md`); keep strict exact checks on `Sim::hash()`, `Frame::ir_hash()`, shader diagnostics, or derivative-free controls, and bound derivative-driven Metal visual gates with `--tolerance` / `--max-diff-fraction`. |

### 6.3 `--check <SPEC>` Visual Invariant Grammar

Every check fails loudly on zero samples or zero matched instances (`"ok": false, "code": "E-INVARIANT"`). Selectors (`<label>`) match exact labels, or prefix-match when ending with `*` (e.g. `rover*`):

- `not_blank` or `not_blank:<min_luma_std>,<min_mean_luma>` — rejects solid-color / all-black frames.
- `motion` or `motion:<min_diff_fraction>,<min_mean_abs_error>` — requires visible pixel change across consecutive clip frames (needs at least 2 frames).
- `visible:<label>` or `visible:<label>:<min_coverage_pct>` or `visible:<label>:<min_coverage_pct>:unclipped` (or `:clipped_ok`) — asserts matched instances project on-screen with at least `<min_coverage_pct>`% viewport coverage (and optionally zero edge/near-plane clipping).
- `grounded:<label>:<ground_y>[:<max_gap>[:<max_penetration>]]` — asserts `world_aabb.min.y` rests on `<ground_y>` within `[ground_y - max_penetration, ground_y + max_gap]` (default `0.05` m; catches floating and sinking).
- `no_overlap:<label_a>:<label_b>[:<margin>]` — asserts distinct matched instances have non-overlapping world AABBs expanded by `<margin>` (catches clipping/interpenetration; supports prefix wildcards such as `no_overlap:rover*:rover*:0.1`).

### 6.4 Agent Visual Closed-Loop Workflow

1. **Triage geometry on CPU first (`inspect`):**
   ```bash
   my-sim inspect scenarios/courtyard.toml --at 0
   ```
   Check `world_aabb.min[1]` (grounding), `on_screen` / `clipped` / `coverage_pct` (camera framing), and `ir_hash`.
2. **Capture contact sheet & machine-check visual invariants (`clip`):**
   ```bash
   my-sim clip scenarios/courtyard.toml \
     --frames 4 --width 320 --height 180 --cols 2 --backend software \
     --out before.png --inspect-out inspect.json \
     --check not_blank --check motion \
     --check visible:rover_0:0.5:unclipped \
     --check grounded:rover_0:0.0:0.02 \
     --check no_overlap:rover_0:beacon_pillar:0.1
   ```
   If any check fails, inspect the exact `first_failed_tick` + `detail` JSON AND open `before.png` (saved even on failure).
3. **Fix Rust sim or extractor code, re-clip, and diff:**
   Re-run `clip ... --out after.png --check ...` until `"ok": true`, run `my-sim img-diff before.png after.png --out diff.png` to confirm the exact visual delta, and run `my-sim test scenarios/` to prove simulation determinism and domain invariants stay green.

## 7. Deterministic 3D Physics (`scrim-physics`)

[Contact Plan](../../docs/CONTACT_PLAN.md) reuses geometry for angular contact-only solves with `solver_iterations > 2`. An active distance constraint keeps both physics plugins on the serial `f64` path. Profile at a fixed iteration count to preserve motion and hashes.

Choose **one** physics plugin depending on whether your scene needs 6-DOF rotation (never register both on the same `App`; both schedule the same `"physics::step"` system):

- **Linear-only scenes (preserves existing store layout & replay hashes):** add `&scrim_physics::PLUGIN` to `Game::plugins` and `"physics"` to `game.toml`'s `plugins = ["physics", "my_game"]` (or `app.plugin(&scrim_physics::PLUGIN)` in standalone Rust). `RigidBody` simulates translational dynamics only (`Transform::rotation` stays fixed unless modified by gameplay).
- **6-DOF angular scenes (drop-in replacement):** add `&scrim_physics::ANGULAR_PLUGIN` to `Game::plugins` and `"physics_angular"` to `game.toml`'s `plugins = ["physics_angular", "my_game"]` (or `app.plugin(&scrim_physics::ANGULAR_PLUGIN)`). Registers the reflected `AngularBody` component, off-center contact lever-arm impulses, anisotropic Coulomb friction, and angular-momentum-conserving midpoint orientation integration. Entities **without** `AngularBody` still simulate purely linearly in the same world.

- **Shared constraints:** All physics entities must use unit `Transform::scale == Vec3::ONE` (size shapes via `Collider` dimensions and match `AngularBody` inertia dimensions to them; non-unit scale fails loudly with `E-PHYSICS`). Never attach a `RigidBody` (Static, Dynamic, or Kinematic) to an entity with `CharacterController` (`E-PHYSICS`).
- **Components (all paired with `Transform`):**
  - `RigidBody` (`BodyKind::Static | Dynamic | Kinematic`, `velocity`, `force`, `impulse`, `mass`, `restitution`, `friction`, `linear_damping`, `gravity_scale`, `grounded`; builders `RigidBody::dynamic(mass)`, `static_body()`, `kinematic()`, `.with_restitution()`, `.with_friction()`, `.with_velocity()`, `.apply_force()`, `.apply_impulse()`). Pair contacts combine via `max(restitution_a, restitution_b)` and `sqrt(friction_a * friction_b)`.
  - `AngularBody` *(opt-in with `ANGULAR_PLUGIN`, paired with `Transform` + `RigidBody` + optional `Collider`)*: `inertia`, `inertia_frame`, `angular_velocity`, `torque`, `angular_impulse`, `angular_damping`, `max_angular_speed`; builders `AngularBody::solid_cylinder_y(mass, radius, half_height)`, `solid_sphere(mass, radius)`, `solid_box(mass, half_extents)`, `solid_disk_z(mass, radius)` *(symmetry axis along local `+Z`)*, `new(inertia)`, `.with_inertia_frame()`, `.with_angular_velocity()`, `.with_angular_damping()`, `.with_max_angular_speed()`, `.apply_torque()`, `.apply_angular_impulse()`.
  - `Collider` (`ShapeKind::Sphere | Box | Capsule | Cylinder` — all 10 analytical narrowphase pairs; `half_extents`, `radius`, `half_height`, `offset`, `layer`, `mask`, `sensor`; builders `Collider::sphere(r)`, `cuboid(hx, hy, hz)`, `capsule(r, half_h)`, `cylinder(radius, half_height)`, `.with_offset()`, `.with_layer_mask()`, `.as_sensor()`). Flat-ended cylinders/disks (`Collider::cylinder(r, hh)`, `hh >= MIN_CYLINDER_HALF_HEIGHT`, total height `2 * hh`) have their circular symmetry axis along **local `+Y`**, matching `AngularBody::solid_cylinder_y(mass, r, hh)` with unit `Transform::scale == Vec3::ONE` (orient flat-lying or tilted cylinders via `Transform::rotation`, never via non-unit scale). Entities with `Collider` + `Transform` alone act as immovable static obstacles/sensors.
  - `CharacterController` (`desired_velocity`, `vertical_velocity`, `max_slope_deg`, `step_height`, `skin_width`, `gravity_scale`, `jump_impulse`, `grounded`, `ground_normal`, `ground_entity`, `ceiling_hit`, `wall_hit`, `wall_normal`; call `cc.request_jump(speed)` — applies unconditionally on next step, so gate on `cc.grounded` in gameplay if air-jumps are undesired).
- **Kinematic-to-dynamic handoff & off-center impulses (`ANGULAR_PLUGIN`):** While a prop is held or driven by animation, keep `rb.kind = BodyKind::Kinematic` and write its solved pose into `Transform` (unit `scale == Vec3::ONE`, unit `rotation`) plus its solved velocities into `rb.velocity` and `ang.angular_velocity`. On the release tick — in a system ordered `before = ["physics::step"]` — keep that solved `Transform`, switch `rb.kind = BodyKind::Dynamic` (setting `rb.mass` in `[0.001, 1_000_000.0]`, restoring `rb.gravity_scale = 1.0` since `RigidBody::kinematic()` defaults `gravity_scale` to `0.0`, and clearing stale `force`/`impulse`/`torque`/`angular_impulse` if any were queued while kinematic), keep both `rb.velocity` and `ang.angular_velocity`, and call `apply_impulse_at_point(&mut rb, &mut ang, tf.translation, world_impulse, world_point)` **once** (adds linear impulse `J` and angular impulse `(world_point - com_pos) × J` for that tick's `physics::step`; see also `apply_force_at_point` and `velocity_at_point`). Compiled references: crate-root doctest in `crates/scrim-physics/src/lib.rs`, `crates/scrim-physics/tests/angular_dynamics.rs`, and `crates/scrim-physics/tests/cylinder_collider.rs`.
- **Resources & Events:** `PhysicsConfig` (`gravity`, `substeps`, `solver_iterations`, `baumgarte`, `slop`, `max_speed`, `min_ground_ny`, `restitution_threshold`, `floor_y`), `PhysicsTelemetry` (`steps`, `active_bodies`, `active_characters`, `broadphase_pairs`, `contact_count`, `max_penetration` measured on final poses), and `ContactEvent` (`a`, `b`, `normal`, `point`, `depth`, `normal_impulse`, `sensor` in canonical `a < b` order, deduplicated per tick).
- **Opt-In Replay-Safe Per-Substep Contact Events (`SubstepContactEvent` / `SUBSTEP_CONTACTS_PLUGIN`):** For deterministic gameplay systems that branch on per-substep incoming impact speeds or sensor strikes (breakage, damage, spark scaling, deterministic audio), compose `&scrim_physics::SUBSTEP_CONTACTS_PLUGIN` (`"physics_substep_contacts"` in `game.toml`, or `app.event::<SubstepContactEvent>()`) alongside either `PLUGIN` or `ANGULAR_PLUGIN` (registration order independent; zero schema/hash/overhead impact when omitted, backed by `SystemDecl::emits_if_registered` / `Ctx::can_emit`). Emits `SubstepContactEvent` (`substep`, canonical `a < b`, `normal`, `point`, `depth`, pre-impulse `relative_velocity = (v_a + ω_a × r_a) - (v_b + ω_b × r_b)`, signed `normal_velocity = dot(relative_velocity, normal)`, converged substep `normal_impulse` with `0.0` for sensors, `sensor`; plus helpers `.closing_speed()`, `.tangent_velocity()`, `.tangent_speed()`, `.involves(e)`, `.other(e)`, `.relative_velocity_of(e)`) in chronological canonical `(substep, a, b)` order for every rigid-body substep contact evaluated in step 2 (including moving/spinning kinematic sensors and analytic `floor_y` contacts). Read from a tick system ordered `after = ["physics::step"]` with `.reads::<SubstepContactEvent>()`; hashed into `Sim::hash()` and preserved across `Sim::snapshot()`/`Sim::restore()` and `Sim::replay()`.
- **Opt-In Hash-Invisible Tooling Contact Impulse Trace (`ContactImpulseTrace`):** Strictly for host-side diagnostics/QA (never for replay-critical gameplay branching — excluded from snapshots/hashes and cleared atomically on `Sim::restore`). Call `attach_contact_impulse_trace(&mut sim)` (or `attach_contact_impulse_trace_with_limit(&mut sim, max_samples)`) and read via `contact_impulse_trace(&sim)` / `contact_impulse_trace_mut(&mut sim)` / `detach_contact_impulse_trace(&mut sim)` to record per-substep `ContactImpulseSample` records (`tick`, `substep`, canonical `a < b`, `point`, `normal`, pre-Baumgarte lever arms `r_a` / `r_b`, `depth`, unclamped `normal_impulse`, signed `tangent_impulse_a`, `sensor`, plus `.tangent_impulse_b()`, `.impulse_for(entity)`, `.angular_impulse_for(entity)`, `.last_tick_samples()`, `.last_tick_pair_totals(a, b)` over retained last-tick samples). Backed by `scrim_core::World::attach_observer` / diagnostic `Ctx::observe`: strictly hash-invisible (`hash(traced) == hash(untraced)`), snapshot-excluded, zero overhead when detached, and cleared atomically on `Sim::restore`.
- **Opt-In Hash-Invisible Broadphase Comparison Trace (`BroadphaseTrace`):** `scrim-physics`'s Sweep-and-Prune broadphase deterministically selects the highest 5%-winsorized extent-normalized L1 center-spread axis (`X`/`Y`/`Z`, `X < Y < Z` tie-break) while keeping canonical `(Entity, Entity)` pair output bit-identical. Attach `attach_broadphase_trace(&mut sim)` (or `attach_broadphase_trace_with_limit(&mut sim, max_samples)`) and inspect via `broadphase_trace(&sim)` / `broadphase_trace_mut(&mut sim)` / `detach_broadphase_trace(&mut sim)` to read per-sweep `BroadphaseSample` records (`tick`, `pass: BroadphasePassKind::{Substep(u32), Residual}`, `sweep_axis: BroadphaseAxis`, `body_count`, `interval_checks`, `overlap_checks`, `surviving_pairs`) and per-tick `BroadphaseTrace::last_tick_totals()` without altering `Sim::hash`, `Sim::snapshot`, `PhysicsTelemetry`, or reflected schemas (auto-cleared on `Sim::restore`).
- **Opt-In Deterministic Distance, Rope, Rod & Pin Constraints (`DistanceConstraint` / `CONSTRAINTS_PLUGIN`):** Compose `&scrim_physics::CONSTRAINTS_PLUGIN` (`"physics_constraints"` in `game.toml`, or `app.component::<DistanceConstraint>()`) alongside either `PLUGIN` or `ANGULAR_PLUGIN` in any order (zero store/hash/overhead impact when omitted, backed by `SystemDecl::writes_if_registered` / `Ctx::can_write`). Attach `DistanceConstraint` (`enabled`, `mode: DistanceMode::{MaxLength, FixedLength}`, `target_entity: Option<Entity>` vs. world `target_point` + `target_velocity`, `anchor_local`, `target_anchor_local`, linear substep ramp `length_start` → `length_end`, `compliance` in `m/N`, `damping` in `N*s/m` active only when `compliance > 0.0`, `last_tension` in `N`; builders `new_max_length`, `new_fixed_length`, `pin_to_entity`, `pin_to_point`, `.with_*`) to a `Transform + RigidBody` owner entity; solved in canonical owner `Entity` order alongside contacts in `f64` PGS. Validation fails with `E-PHYSICS` if `target_entity` equals the owner (no self-target), if either owner or target carries a `CharacterController`, or if `target_entity` lacks `Transform` paired with `RigidBody` or `Collider`. For world-space sockets (`target_entity = None`), `physics::step` extrapolates `target_point + target_velocity * t` within each tick and does **not** mutate `target_point` (gameplay must advance `target_point += target_velocity * dt` per tick). When one or more `DistanceConstraint`s are enabled (even if slack) under `PLUGIN`, contact + constraint PGS upgrades to the `f64` joint solver (returning to the bit-exact fast path whenever no constraints are enabled). When `target_length == 0.0`, the constraint solves as a coupled 3-DOF ball-socket pin via scale-normalized symmetric 3×3 Cholesky factorization with deterministic decoupled orthonormal fallback, enforcing relative pivot cancellation (`d_i > kh_ii * 1e-12`), the universal Frobenius spectral upper bound `tr(K_hat) * ||L_hat^{-1}||_F^2 <= 1e14` (`>= κ_2(K)` for all 3×3 SPD matrices, with `PIN_CONDITION_LIMIT = 1e7`), and a cancellation-free lever-arm Rayleigh pre-check. `last_tension` reports peak per-substep force magnitude `max_s (|J_s| / sub_dt)` in `N` (clamped to `[0.0, 1e9]`, `-0.0 -> +0.0`, sparsely written only on bit changes; compliant `compliance > 0` uses exact implicit backward-Euler Hooke equilibrium with zero damping sag and zero rest velocity, and rigid `compliance == 0` uses split-impulse velocity solving + linear-only (no angular correction) live Gauss-Seidel `2e` contact+constraint position projection so steady hanging/swinging tension stays substep-count invariant; cleared to `0.0` when slack/disabled on a live tick `dt > 0`, and unchanged when paused `dt == 0`). Setting `enabled = false` detaches cleanly with bit-exact free-step parity. For host-side per-substep diagnostics (strictly hash-invisible, snapshot-excluded, cleared on `Sim::restore`), attach `ConstraintTrace` via `attach_constraint_trace(&mut sim)` / `attach_constraint_trace_with_limit(&mut sim, max_samples)` and inspect/detach via `constraint_trace(&sim)` / `constraint_trace_mut(&mut sim)` / `detach_constraint_trace(&mut sim)` (`ConstraintSample` with `hash_into`, `used_fallback`).
- **Schedule:** `physics::step` is scheduled automatically as a `[[tick]]` system by both `PLUGIN` and `ANGULAR_PLUGIN`. Order gameplay force/input/handoff/controller-driving systems with `before = ["physics::step"]`, and if using `core::transforms`, order `core::transforms` with `after = ["physics::step"]`.
- **Spatial & continuous queries:** Read-only `&World` queries `raycast_world(&world, origin, dir, max_dist, mask, include_sensors)`, `overlap_aabb(&world, aabb, mask, include_sensors)`, `overlap_sphere(&world, center, radius, mask, include_sensors)`; plus stateless continuous moving-segment-vs-sphere TOI `scrim_physics::geometry::sweep_capsule_sphere(cap_a0, cap_b0, cap_a1, cap_b1, cap_r, sphere_c, sphere_r) -> Option<CapsuleSphereSweepHit>` (`t`, `u`, `point`, `segment_point`, `normal`, `depth`) solved via exact scale-normalized `f64` algebra (zero transcendentals, zero bias on transverse/penetrating hits, `SWEEP_TANGENT_TOLERANCE = 1e-6` grazing-tangent fallback, smallest-`t` / smallest-`u` ties; for a moving sphere `c0 -> c1`, subtract `dv = c1 - c0` from `cap_a1`/`cap_b1`, query `c0`, and shift `point`/`segment_point` by `+ dv * hit.t`).
- **Built-in scenario assertions (`[[sim.assert]]` — prefix with `physics::` under `PLUGIN`, or `physics_angular::` under `ANGULAR_PLUGIN`):**
  - `name = "physics::max_penetration"` (or `"physics_angular::max_penetration"`), `params = { max = 0.02 }` — fails if `steps == 0`, 0 active bodies/characters exist, or true post-step `max_penetration > max`.
  - `name = "physics::all_grounded"` (or `"physics_angular::all_grounded"`), `params = {}` — fails if `steps == 0`, 0 dynamic bodies/characters exist, or any is ungrounded.

## 8. Deterministic 3D Navigation (`scrim-nav`)

To enable navigation in a CLI/scenario game, add `&scrim_nav::PLUGIN` to `Game::plugins` **and** include `"nav"` in `game.toml`'s `plugins = ["nav", "my_game"]` (in standalone Rust tests using `App` directly, call `app.plugin(&scrim_nav::PLUGIN)`):

- **Opaque `NavMesh` store (`"nav::mesh"`):** Build a mesh via `NavMeshBuilder::new(NavBuildConfig::default())` (`add_ground_plane`, `add_box`, `add_triangle`, `add_area_volume`, `.build()`) or directly via `NavMesh::from_polys` / `NavMesh::from_triangles`, then install it in a startup system (declaring `.writes_opaque::<NavMesh>()`) via `ctx.opaque_mut::<NavMesh>()?.replace(mesh)`. Calling `.replace(...)` increments `NavMesh::version()` so active agents automatically replan, and the full mesh persists automatically in `Sim::snapshot()` / `Sim::hash()`. Note: `NavBuildConfig::agent_radius` erodes walkable cells inward by `erode_rings = ceil(agent_radius / cell_size)` rings (minimum navigable corridor width is `(2 * erode_rings + 1) * cell_size`).
- **Components (paired with `Transform`, requiring unit `Transform::scale == Vec3::ONE`):**
  - `NavAgent` (`target`, `radius`, `max_speed`, `max_accel`, `arrival_tolerance`, `avoidance_weight`, `avoidance_horizon`, `repath_interval`, `velocity`, `status: Idle | Moving | Arrived | Unreachable | Blocked | Stopping`, `path`, `waypoint_index`, `mask`; builders `NavAgent::new(r, speed)`, `.with_target()`, `.with_mask()`, `.with_arrival_tolerance()`, `.with_avoidance()`). For controlled mid-route braking before turning, interacting, or changing focus, call `agent.request_stop()` (clears `target`/`cached_target`/`path`/`waypoint_index`/`repath_timer`, preserves `max_speed` and `velocity`, transitions straight to `Idle` with canonical `Vec3::ZERO` when horizontal speed is already zero and `velocity.y` is valid, or sets `NavAgentStatus::Stopping` so `nav::step` decelerates smoothly under `max_accel` — unobstructed discrete travel `≈ v² / (2·max_accel) - v·dt/2` when `v / (max_accel·dt)` is integral, with any valid non-zero `velocity.y` and overspeed `‖velocity.xz‖ > max_speed` clamping on tick 1 — while keeping dynamic-obstacle/peer avoidance and surface clamping active before settling to `Idle` once `velocity == Vec3::ZERO`, and letting a mid-brake `agent.set_target(...)` resume on the next tick without losing `max_speed` or keep braking smoothly until a `max_repaths_per_tick` slot opens; adding `NavAgentStatus::Stopping` changes `Sim::layout_id()` for `SCRSNAP2` snapshots containing `NavAgent`). Reserve `agent.clear_target()` for immediate zero-travel hard cancels and `agent.max_speed = 0.0` for an immediate hard speed cap.
  - `NavObstacle` (`kind: ObstacleShape::Cylinder | Box`, `half_extents`, `enabled`, `blocks_path`; builders `NavObstacle::cylinder(r, half_h)`, `NavObstacle::cuboid(hx, hy, hz)`). `ObstacleShape::Box` projects its horizontal yaw orientation into XZ (pitch/roll are ignored). Segment obstacle checks (`ObstacleFootprint::blocked_interval_on_segment`) use strict open-interior overlap matching `push_out_xz`, so grazing departures/arrivals/tangential slides at exact contact distance remain passable on direct chords while genuine penetrations and zero-clearance pinches stay blocked (when obstacles clip a shared portal edge, portal gap sweeps additionally enforce a `max(1e-3 m, 1e-6 * portal_len)` minimum passable gap width, interior Dijkstra detours enforce a `1e-3 m` minimum clear gap floor across all local blocking cylinder pairs per polygon via per-polygon cached X-axis sweep-and-prune and 3D vertical-slab segment checks, narrow-gap interior two-cylinder throat-waypoint injection covers up to 64 surface-overlapping cylinders per polygon, interior two-box corridors remain passable down to `>= 5e-4 m` near the origin—scaling with `4 * f32::EPSILON * world_scale` at large coordinates—via `2.5e-4 m` corners, and `nav::step` obstacle push-out resolves overlapping multi-obstacle wedges simultaneously along an exact `f64` open-cone bisector / intersection / wall-tangent escape without tunneling or re-entering neighbors while keeping genuinely trapped pockets drift-free). Moving, toggling, or spawning a blocking obstacle automatically triggers deterministic replanning.
- **Resources & Events:** `NavConfig` (`integrate_transforms`, `snap_to_surface`, `max_repaths_per_tick`, `max_astar_expansions`, `avoidance_iterations`, `neighbor_dist`, `max_vertical_snap`), `NavTelemetry` (`steps`, `active_agents`, `moving_agents`, `arrived_agents`, `unreachable_agents`, `paths_computed`, `active_obstacles`, `max_agent_overlap`, `peak_agent_overlap`, `repath_cursor`), and `NavEvent` (`agent`, `kind: PathComputed | Repathed | Arrived | Unreachable | Blocked`, `target`, `path_len`, `remaining_distance`).
- **Physics coupling:** Set `NavConfig.integrate_transforms = false` when pairing with `scrim-physics` `CharacterController`, order a bridge system `after = ["nav::step"]` / `before = ["physics::step"]` copying `NavAgent.velocity` into `CharacterController.desired_velocity` (leaving `NavConfig.snap_to_surface = true` keeps Step 3c's walkable-LOS intermediate corner guard active in steering-only mode).
- **Direct queries:** `nearest_point`, `nearest_clear_point`, `raycast_nav`, `move_along_surface`, `find_path`, and `find_path_with_diagnostics` (deterministic A* + exact `O(N)` Lee–Preparata deque funnel string-pulling when obstacle-free, and bounded deterministic portal-keyed obstacle-aware A* tracking up to `MAX_PORTAL_GAPS = 8` widest passable gaps—with `>= max(1e-3 m, 1e-6 * portal_len)` when obstacles clip a shared edge, including stepped multi-level risers—with `MAX_DETOUR_CANDIDATES = 48` intra-polygon detour legs using exact `f64` zero-trig tangent-arc corners around direct-blocking cylinders, narrow-gap fallback over up to 64 surface-overlapping local cylinders, fan-surface verification on non-planar polygons, wall-sealing across multi-polygon floors, clean-polygon state merging, and coplanar/surface-verified shortcutting when active blocking obstacles overlap the mesh). `nearest_clear_point(&mesh, point, max_displacement, &query) -> Result<Option<NavPoint>, Error>` resolves a bounded, permutation-invariant unobstructed walkable destination within `max_displacement` m horizontally (XZ) of the snapped anchor (`base = nearest_point(...)`): preserves already-clear points directly (with no extra heap allocation in `nearest_clear_point` itself—calling `nearest_point` once on flat exact anchors, or twice when sloped or shifted to verify `find_path`'s re-snap stays clear), searches only walkable polygons connected to `base.poly` whose XZ bounds overlap `B_xz(base.pos, max_displacement)` up to `query.max_expansions` (plus an adjacent walkable portal neighbor when `nearest_point` tie-breaks onto a shared seam, while respecting disconnected height layers and `area_mask`), evaluates exact zero-trig `f64` single-obstacle exits, pairwise `∂O_i ∩ ∂O_j` intersections across cylinders and orthonormal boxes (plus flat sides of non-orthonormal/sheared boxes; capped to `MAX_PAIRWISE_OBS = 96` closest non-empty obstacles in 3D and `MAX_PAIRWISE_CHECKS = 4096` pairs), polygon edge/vertex and edge × obstacle intersections (per-polygon Y/XZ filter up to `MAX_PAIRWISE_OBS = 96`, capped at `MAX_EDGE_OBS_CHECKS = 4096`), and sloped vertical-band contour exits (capped at `MAX_CONTOUR_SLICES = 4096` slices and `MAX_CONTOUR_CHECKS = 4096` contour × obstacle pairs), validates every candidate post-snap through `nearest_point` and all `blocks_path == true` obstacles so `find_path` will not hit `GoalObstructed`, and tie-breaks deterministically by `(d2_xz_f64, x, y, z, poly)` (`NavPoint::dist_sq` holds 3D distance² from input `point`). `find_path_with_diagnostics` returns the bit-identical `NavPath` alongside `Option<UnreachableReason>` (`Some(reason)` iff `status == PathStatus::Unreachable`, `None` for `Complete` and `Partial`) identifying the exact failure branch: `EmptyMesh`, `EmptyAreaMask`, `StartSnapFailed`, `GoalSnapFailed { start_point }`, `StartObstructed { start_point, goal_point, obstacle_index }`, `GoalObstructed { start_point, goal_point, obstacle_index }`, or `NoRoute { start_point, goal_point, best_frontier_poly, best_frontier_pos, active_obstacle_count }` (with lowest canonical `PathQuery::obstacles` index for obstructed endpoints and `.start_point()` / `.goal_point()` / `.obstacle_index()` / `.hash_into()` helpers).
- **Opt-In Hash-Invisible Steering Unreachable Trace (`NavUnreachableTrace`):** Strictly for host-side diagnostics and QA (never for replay-critical gameplay branching — excluded from snapshots/hashes/`Sim::layout_id()` and cleared atomically on `Sim::restore()`). Call `attach_nav_unreachable_trace(&mut sim)` (or `attach_nav_unreachable_trace_with_limit(&mut sim, max_samples)`) and read via `nav_unreachable_trace(&sim)` / `nav_unreachable_trace_mut(&mut sim)` / `detach_nav_unreachable_trace(&mut sim)` to record per-tick `NavUnreachableSample` records (`tick`, `agent`, `start`, `target`, `area_mask`, `agent_radius`, `max_vertical_snap`, `expansions`, `emitted_event`, `reason: UnreachableReason`, `obstacle_entity: Option<Entity>`, committed in canonical `Entity` order with `last_tick()`, `last_tick_samples()`, `last_for_agent(entity)`, `dropped()`, `drain()`, `clear()`). Backed by `scrim_core::World::attach_observer` / diagnostic `Ctx::observe`: zero overhead when detached, zero impact on `Sim::hash()` / `Sim::snapshot()` / `Sim::layout_id()`, and cleared atomically on `Sim::restore()`.
- **Local obstacles that only some agents avoid.** Register `app.component::<scrim_nav::NavLocalFilter>()` when building the app. Leave passersby in group 0. Give a contact agent `NavLocalFilter { agent_group: 1, ..Default::default() }` and a local obstacle (`blocks_path = false`) `NavLocalFilter { affected_groups: 1 << 0, ..Default::default() }`. Only group 0 avoids that obstacle. Groups are numbers 0 through 31. Untagged obstacles affect all groups and a zero bitmask affects none.
  - Edits take effect on the next navigation step, including during push-out and `nav::no_overlap`. Enabled obstacles still count in `NavTelemetry.active_obstacles`. Peers, path blockers, direct queries, `NavAgent.mask` and any physics contacts are independent. Register the component for both recording and replay.
- **Built-in scenario assertions (`[[sim.assert]]`):**
  - `name = "nav::all_arrived"`, `params = {}` — fails if `steps == 0`, 0 targeted agents exist, or any targeted agent is not `Arrived`.
  - `name = "nav::no_overlap"`, `params = { max = 0.05 }` — fails if `steps == 0`, 0 active agents exist, or historical `peak_agent_overlap > max`.
  - `name = "nav::on_navmesh"`, `params = { max_dist = 0.05 }` — fails if `steps == 0`, 0 active agents exist, mesh is empty, or any agent lies further than `max_dist` from a walkable polygon.

## 9. Deterministic 3D Skeletal Animation (`scrim-anim`)

To enable skeletal animation in a CLI/scenario game, add `&scrim_anim::PLUGIN` to `Game::plugins` **and** include `"anim"` in `game.toml`'s `plugins = ["anim", "my_game"]` (in standalone Rust tests using `App` directly, call `app.plugin(&scrim_anim::PLUGIN)`):

- **Opaque stores (`"anim::library"` & `"anim::poses"`):** Register validated topological [`Skeleton`]s (`Skeleton::new` or `Skeleton::humanoid_biped`) and keyframe [`AnimClip`]s (`AnimClip::new`, `procedural_walk_cycle`, `procedural_idle`) into `AnimLibrary` inside a startup system (`.writes_opaque::<AnimLibrary>()`) via `ctx.opaque_mut::<AnimLibrary>()?.add_skeleton(...)` / `.add_clip(...)`. After `anim::step` runs, read evaluated `LocalPose`, `ModelPose`, and column-major `[f32; 16]` `SkinPalette` directly from `AnimPoseStore` (`ctx.opaque::<AnimPoseStore>()` or `sim.world.try_opaque::<AnimPoseStore>()`). Both stores serialize automatically in `Sim::snapshot()` / `Sim::hash()`.
- **Components:**
  - `AnimPlayer` (`skeleton`, `clip`, `time`, `speed`, `loop_mode: Once | Loop | PingPong`, `playing`, `prev_clip` / `blend_duration` / `blend_curve: Linear | Smoothstep | Inertial`, 1D phase-synced `blend_clip` / `blend_weight`, masked `additive_clip` / `additive_weight` / `additive_mask_root`, `apply_root_motion` / `root_motion_delta`, `left_foot_bone` / `right_foot_bone`; call `player.transition_to(...)` for smooth cross-fades). If paired with `Transform`, `Transform::scale` must be unit `Vec3::ONE` (scale via bone tracks; non-unit scale fails with `E-ANIM`).
  - `AnimTwoBoneIk` (`end_bone`, `target`, `pole`, `target_in_world`, `weight`, `max_stretch`, `last_error`, `last_stretch_error` — exact law-of-cosines solver conserving bone lengths rigidly when `max_stretch == 1.0`). For standalone rigid-attachment aiming (tools, blades, poles, handles), use `solve_two_bone_socket_ik` (fixed authored orientation, `SocketIkTarget` + optional `WristTwistLimit`), `solve_two_bone_paired_socket_ik` (returns `TwoSocketIkResult` for two independent 3-bone chains sharing a rigid prop grip: supply a model evaluated with `Skeleton::eval_model_pose`; treats `pos_weight == 0.0` as imposing no position reach constraint on `common_translation` — feasible set `ℝ³`, while still applying its own `rot_weight` and still receiving `common_translation` on its `target_model.translation` (validated atomically against `MAX_ANIM_COORD`, returning `E-ANIM` on overflow), so both zero returns `Vec3::ZERO`, `reach_sets_intersect: true`, `reach_gap_m: 0.0`, and one active projects `0` onto that active arm's shell only with canonical `+X` tie-break when `||o|| <= 1e-14 * scale`; when both arms are active, performs exact displacement-space `{0, 1, 2}`-active minimum-norm `f64` spherical reach-shell projection over `[|a_i - b_i| + 1e-4, max(lo_i, hi_raw_i - 1e-4)]` with `hi_raw_i = (a_i + b_i) * max_stretch_i` when `max_stretch_i > 1.0 + 1e-6` else `a_i + b_i` to apply a shared `common_translation` to both targets while keeping `pole_model` points fixed, returns `common_translation == Vec3::ZERO` bit-identically when already feasible, canonicalizes shells lexicographically for bit-exact `(a, b) ↔ (b, a)` order symmetry including collinear circle ties and `D == 0`, returns `Ok` with `reach_sets_intersect: false`, `reach_gap_m > 0.0`, and the symmetric minimum-gap midpoint `~gap / 2` per arm when disjoint, rejects identical/overlapping/ancestor-descendant chains and post-shift `MAX_ANIM_COORD` overflow atomically with `E-ANIM` via scratch poses while permitting shared ancestors strictly above both chain roots such as `chest`; because boundary-projected intersecting solves (`1-active` / `2-active`) place `common_translation` on the exact `f64` shell boundary without nudging inward, `f32` rounding of `target + common_translation` can set `first.reach_limited` or `second.reach_limited` to `true` despite sub-micron `position_error`, so gate grip release on `!reach_sets_intersect`, `position_error`, or `spacing_error_m`, and binding `WristTwistLimit` post-solve recovery or `pos_weight < 1.0` reports remaining residuals), `solve_two_bone_socket_pivot_ik` (point-priority exact `f64` reach-shell cone projection: keeps already-feasible poses and `< 1e-6 m` scaled offsets bit-identical, smoothly scales the minimum roll-preserving swing by `pos_weight` when the implied wrist distance from shoulder lies outside `[lo, max(lo, hi_raw - 1e-4)]` (`lo = |a - b| + 1e-4`, `hi_raw = (a + b) * max_stretch` when `max_stretch > 1.0 + 1e-6`, else `a + b`) with a deterministic `pole_model` fallback for collinear shafts, falls back to fixed-orientation twist recovery whenever post-pivot `WristTwistLimit` clamping degrades reachability/contact/tie-orientation while keeping `reach_limited` invariant across `pos_weight ∈ [0, 1]`, preserves `solve_two_bone_ik`'s `1e-4 m` elbow inset when `max_stretch > 1.0`, and reports original-goal `angle_error_rad` plus remaining `position_error`/`reach_limited`), or `solve_two_bone_socket_swing_ik` (opt-in policy-free end-link swing bound via `EndSwingLimit { axis_local, max_angle_rad }` returning `SocketSwingIkResult { socket, swing_angle_rad, swing_limited }`: supply a `model` pose evaluated with `Skeleton::eval_model_pose`; preserves swing-feasible poses bit-identically to `solve_two_bone_socket_ik` with `swing_limited: false` — even when `reach_limited: true`; when `(pos_weight == 0.0, rot_weight == 0.0)`, writes neither pose and reports the untouched pose's diagnostics; when `pos_weight == 0.0 && rot_weight > 0.0`, leaves `root`/`mid` untouched, projects `local[end].rotation` into `(EndSwingLimit, WristTwistLimit)`, and pins `socket.reach_limited` to the full-weight cone-bounded reach check; when `pos_weight > 0.0` and the preferred orientation violates the cone relative to `end - mid`, solves the rigid composite link `(reach.needed * lower + q_rel * offset)` (where `lower = scale_mid * local[end].translation`) directly in model space via cancellation-free `f64` law of cosines inside `(EndSwingLimit, WristTwistLimit)` (using a `f32`-quantization-scaled inward swing margin so post-FK `swing_angle_rad <= max_angle_rad` holds even far from the origin whenever `max_angle_rad` exceeds the `f32` angular quantization floor `atan2(2 * max_arm_coord * f32::EPSILON, b)`) via zero-swing and baseline-projected fixed-point refinement with interior-reach probing, reach/stretch-boundary bisection, and a multi-radius × 16-azimuth scalar scan with 2D coordinate refinement and non-collinear axial twist-offset seeds, retaining contact, `pole_model`, uniform link lengths/`max_stretch` (outer, inner, and cancelling-link stretch), and hard `WristTwistLimit` — reporting honest residual `swing_angle_rad` if non-collinear twist/swing limits conflict — across full and partial `pos_weight ∈ (0, 1]`).
  - `AnimLookAt` (`bone`, `target`, `target_in_world`, `forward_axis`, `up_axis`, `max_yaw_deg`, `max_pitch_deg`, `weight`).
  - `AnimSpringBone` (`bone`, `stiffness`, `damping`, `gravity`, `max_angle_deg`, `tip_offset`, snapshot-persisted `tip_pos` / `tip_vel` / `prev_origin` / `tip_rel` where non-zero `tip_rel` takes precedence over `tip_pos` once initialized; reset `initialized = false` across teleports or disable/re-enable gaps).
  - Modifiers (`AnimTwoBoneIk`, `AnimLookAt`, `AnimSpringBone`) must sit on an entity that also has `AnimPlayer` (orphan modifiers fail loudly with `E-ANIM`). Entities with `apply_root_motion`, world-space `AnimTwoBoneIk`/`AnimLookAt`, or `AnimSpringBone` must also have a valid `Transform` (missing `Transform` fails with `E-ANIM`).
- **Resources, Events & Offline QA:** `AnimConfig` (`enable_ik`, `enable_look_at`, `enable_springs`, `apply_root_motion`, `bind_flash_eps`, `foot_plant_height_eps`, `spring_substeps`), `AnimTelemetry` (`steps`, `active_players`, `clips_evaluated`, `active_ik_solves`, `active_look_ats`, `active_springs`, `tracked_foot_players`, `events_emitted`, `bind_pose_frames`, `jerk_samples`, `foot_slide_samples`, `max_bone_jerk`, `peak_bone_jerk`, `max_foot_slide`, `peak_foot_slide`, `max_ik_target_error`, `max_ik_stretch`, `peak_ik_stretch`), `AnimEvent` (`Marker | ClipFinished | TransitionComplete | FootPlant`), and `MotionAnalyzer` (`analyze` for swing/lift/slide/cadence/jerk/jitter, `analyze_with_contacts` / `attachment_clearance` / `attachment_sdf_clearance` for support-frame contact & clearance QA, `analyze_joint_angles` for static signed twist/swing box limits, `measure_joint_angles(frames, limits, overrides) -> Result<JointAngleMeasurementReport, Error>` returning every measurable unclamped `JointAngleSample { frame_index, limit_index, joint, twist_deg, flex_deg, lateral_deg }` + `axis_deg(AngleAxis)` alongside `total_frames`/`skipped_frames`/`valid_samples`/`ambiguous_samples`/`ambiguous` with identical `E-ANIM` validation and `to_bits()` parity so callers can evaluate pose-conditioned coupled bounds without mutating poses or duplicating twist/swing math (use `[-180.0, 180.0]` on `JointAngleLimit` bounds when using a limit purely as a measurement frame), and `analyze_angular_motion(frames, bones) -> Result<AngularMotionReport, Error>` (`E-ANIM`; frame 0 requires finite `dt >= +0.0`, frames `1..` require finite `dt > 0.0`) reporting `f64`-ranked peak shortest-arc angular speed `rad/s`, vector velocity change `rad/s` catching constant-speed reversals at `2‖ω‖`, midpoint-spaced acceleration `rad/s²` exact for fixed-axis constant angular acceleration below the `< π rad/step` Nyquist limit on unequal `dt`, and offending frame/bone events across `body`, `model_bones`, and `world_bones`, with quaternion double-cover canonicalization, exact half-turn pairing restricted to `|dq.w| <= 1e-12`—raw or un-renormalized rotated cardinal half-turns, whereas `quat_from_rotation_*(PI)` and `Trs::compose` / `normalize4` or rotated non-cardinal half-turns keep their unique shortest-arc sign whenever `f32` re-rounding shifts `|dq.w| > 1e-12`—and caller-owned budgets).
- **Built-in scenario assertions (`[[sim.assert]]`):**
  - `name = "anim::no_bind_flash"`, `params = {}` — fails if `steps == 0`, 0 active players exist, or `bind_pose_frames > 0`.
  - `name = "anim::max_jerk"`, `params = { max = 10.0 }` — fails if `steps == 0`, `jerk_samples == 0` (needs `>= 3` stepped ticks), or historical `peak_bone_jerk > max` m/s.
  - `name = "anim::max_foot_slide"`, `params = { max = 0.5 }` — fails if `steps == 0`, `foot_slide_samples == 0` (needs `>= 2` stepped ticks), or historical `peak_foot_slide > max` m/s.
  - `name = "anim::no_ik_stretch"`, `params = { max = 0.005 }` — fails if `steps == 0`, 0 active weighted (`weight > 0`) IK solves exist, or historical `peak_ik_stretch > max` m.

## 10. Deterministic Spatial Chunk Streaming (`scrim-stream`)

To enable chunk streaming in a CLI/scenario game, add `&scrim_stream::PLUGIN` to `Game::plugins` **and** include `"stream"` in `game.toml`'s `plugins = ["stream", "my_game"]` (in standalone Rust tests using `App` directly, call `app.plugin(&scrim_stream::PLUGIN)`):

- **Opaque `"stream::state"` store (`StreamStore`):** Wraps a clean-room `ChunkStreamer` with zero OS threads or wall clocks. Deterministic loader systems (scheduled `before = ["stream::step"]` or `after = ["stream::step"]` with `.writes_opaque::<StreamStore>()`) drain `ctx.opaque_mut::<StreamStore>()?.take_pending_requests()` and deliver payloads via `complete_load(req.cell, req.generation, bytes, payload)` (stale generations after cancellation/reload are dropped cleanly). Full resident payloads, pending load requests, budgeted commit queues, and thrash history serialize automatically in `Sim::snapshot()` / `Sim::hash()`.
- **Components & Resources:**
  - `StreamAnchor` (`enabled`, `velocity`, `radius_scale` `[0.1..=4.0]`) paired with `Transform` (must carry finite pose, unit `Transform::scale == Vec3::ONE`, and non-zero `rotation`; missing `Transform` fails with `E-STREAM`). Multiple active anchors are supported simultaneously.
  - `StreamConfig` (`cell_size_m`, `visible_radius_m <= prefetch_radius_m < evict_radius_m`, `velocity_lookahead_s`, `max_resident_bytes`, `max_commit_bytes_per_tick`, `max_inflight`, `thrash_window_ticks`). Changing `cell_size_m` while cells, queued loads, or thrash history exist fails loudly with `E-STREAM` — call `drain_all()` first.
  - `StreamTelemetry` (`steps`, `active_anchors`, `ready_cells`, `loading_cells`, `pending_commits`, `resident_bytes`, `peak_resident_bytes`, `last_commit_bytes`, `peak_commit_bytes`, `total_requests`, `total_commits`, `total_evictions`, `total_cancellations`, `hitch_count`, `popin_count`, `thrash_count`, `mem_violations`, `has_popin`, `min_missing_dist_m`, `worst_popin_tick`), `StreamEvent` (`LoadRequested | Committed | Evicted | Cancelled | PopIn | Hitch | Thrash | MemoryBudgetExceeded`), and standalone `StreamQaRecorder` (`W-STREAM-HITCH`, `W-STREAM-POPIN`, `W-STREAM-MEM`, `W-STREAM-THRASH`, plus `check_drain` leak detection).
- **Built-in scenario assertions (`[[sim.assert]]`):**
  - `name = "stream::no_hitch"`, `params = {}` — fails if `steps == 0`, `active_anchors == 0`, `total_commits == 0`, or `hitch_count > 0`.
  - `name = "stream::no_popin"`, `params = {}` — fails if `steps == 0`, `active_anchors == 0`, or `popin_count > 0`.
  - `name = "stream::no_thrash"`, `params = {}` — fails if `steps == 0`, `active_anchors == 0`, or `thrash_count > 0`.
  - `name = "stream::within_memory_budget"`, `params = {}` — fails if `steps == 0`, `active_anchors == 0`, `total_commits == 0`, `mem_violations > 0`, or `peak_resident_bytes > max_resident_bytes`.

## 11. Deterministic Audio (`scrim-audio`)

To enable deterministic audio in a CLI/scenario game, add `&scrim_audio::PLUGIN` to `Game::plugins` **and** include `"audio"` in `game.toml`'s `plugins = ["audio", "my_game"]` (in standalone Rust tests using `App` directly, call `app.plugin(&scrim_audio::PLUGIN)`):

- **Opaque `"audio::state"` store (`AudioStore`):** Wraps a zero-allocation `48_000` Hz / `256`-sample stereo block mixer (`AudioState`) with zero OS audio devices, threads, or `thread_local!` state. Register procedural waveforms (`Sine | Triangle | Saw | Square | Noise` with `AdsrEnv`) or `48_000` Hz mono PCM clips (up to 12M samples / 48 MB cumulative, `|sample| <= 16.0`) into `AudioBank` inside a startup system (`.writes_opaque::<AudioStore>()`) via `register_procedural` / `register_pcm`, and trigger cues either via ECS `AudioEmitter` components or `store.play(&Cue)` directly. `Cue::{bus, priority, looping}` default to `None` in `Cue::default`/`new`/`spatial` so one-shot cues inherit the registered `ClipMeta::{bus, priority, looping}` defaults at trigger time (while explicit `Some(...)` or `Cue::with_priority(p)` overrides unambiguously, including `Some(128)`). Full clip bank, active voices, RNG states, occlusion LPF states, 5 ms `240`-sample declick tails, cooldowns, emitter bindings, and streaming QA accumulators serialize automatically in `Sim::snapshot()` / `Sim::hash()` (`SAUD` v1 binary codec).
- **Hash-invisible WAV capture (`AudioCursor` + `AudioSink`):** External tools capture mixed audio via an owned `AudioCursor::new()` calling `cursor.drain_sim(&sim, &mut wav_sink)` with an immutable `&Sim` — statically guaranteed never to perturb `Sim::hash()` — and export bit-exact 48 kHz PCM16 LE WAV bytes via `wav_sink.into_wav_pcm16_le()` / `encode_wav_pcm16_le`. Reusing an `AudioCursor` across `Sim::restore` or `TapRing::clear` automatically detects the new transient ring epoch and drains from sequence `0` (reporting any pre-drain overflow in `blocks_missed` without affecting snapshot bytes or `Sim::hash()`).
- **Components, Resources & Events:**
  - `AudioListener` (`enabled`, `gain`) and `AudioEmitter` (`clip_id`, `bus`, `enabled`, `playing`, `looping`, `spatial`, `gain`, `pitch`, `pan`, `min_dist_m`, `max_dist_m`, `occlusion`, `priority` — concrete component fields submitted as explicit `Some(...)` overrides over `ClipMeta`), each paired with `Transform` (must have finite pose, unit scale `|scale - 1.0| <= 1e-3`, and non-zero finite quaternion; validated even when paused or disabled).
  - `AudioConfig` (`enabled`, `mix_in_step`, per-bus gains & voice caps for `Master`/`Sfx`/`Music`/`Voice`/`Ambience`, `max_voices`, `max_starts_per_block`, `mute_mask`), `AudioTelemetry` (`steps`, `blocks_mixed`, `sample_clock`, `played`, `active_voices`, `stolen`, `dropped`, `clipped_samples`, `over_samples`, `peak_abs`, `rms_dbfs`, `peak_dbfs`, `max_abs_dc`, `silence_ratio`, `click_count`, `max_step`, `has_lufs`, `integrated_lufs`, `band_low`/`band_mid`/`band_high`), `AudioEvent` (`Started | Stolen | Dropped | Stopped | Clipped`), plus offline `AudioQaRecorder`, `analyze_pcm`, `spectrogram_json`, and `bench_mixer`.
- **Built-in scenario assertions (`[[sim.assert]]`):**
  - `name = "audio::no_clip"`, `params = { max_clipped = 0 }` — fails if `steps == 0`, `blocks_mixed == 0`, `played == 0`, `over_samples > 0`, or `clipped_samples > max_clipped`.
  - `name = "audio::audible"`, `params = { min_rms_dbfs = -60.0, max_silence_ratio = 0.99 }` — fails if silent or no cues played.
  - `name = "audio::no_dc"`, `params = { max_abs_dc = 0.02 }` — fails if DC offset exceeds limit.
  - `name = "audio::no_clicks"`, `params = { max_clicks = 0 }` — fails if sample-to-sample discontinuities exceed `max_clicks`.
  - `name = "audio::no_drops"`, `params = { max_dropped = 0 }` — fails if governed dropped cues exceed `max_dropped`.
  - `name = "audio::lufs_range"`, `params = { min_lufs = -30.0, max_lufs = -6.0 }` — fails if `< 400 ms` ITU-R BS.1770-4 gated loudness or outside `[min_lufs, max_lufs]`.

### Deterministic UI (`scrim-ui`)

To enable deterministic UI in a CLI/scenario game, add `&scrim_ui::PLUGIN` to `Game::plugins` **and** include `"ui"` in `game.toml`'s `plugins = ["ui", "my_game"]` (in standalone Rust tests using `App` directly, call `app.plugin(&scrim_ui::PLUGIN)`):

- **Opaque `"ui::state"` store (`UiStore`):** Wraps [`UiEngine`] with 12 widgets (`Box`, `Label`, `Button`, `Choice`, `Chip`, `Check`, `Slider`, `Progress`, `Radial`, `Canvas`, `Image`, `Scroll`), 4 layouts (`Column`, `Row`, `Stack`, `Grid { columns }`), neutral TOML design tokens (`UiTheme`), dirty-flag zero-allocation steady-state layout/paint (`DIRTY_TREE | DIRTY_LAYOUT | DIRTY_PAINT`) + `TextWrapCache`, GPU-ready `UiDisplayList`, zero-alloc software RGBA8 rasterizer (`rasterize_rgba8` / `rasterize_rgba8_with_font` + `UiImage` PNG I/O), 6-direction focus navigation (`FocusDir`), and strict canonical `SUID` v1/v2 binary checkpoints (`encode_suid` / `decode_suid` / `decode_suid_with_font`).
- **Opt-in Authored `R8` Glyph Atlases (`GlyphAtlas`, `GlyphAtlasDesc`, `GlyphMetrics`):** Install caller-baked single-channel `R8` coverage atlases via `UiEngine::set_glyph_atlas(Some(atlas))` (zero OS font discovery, zero runtime font parsers; default `None` preserves built-in 5×7 metrics, `SUID` v1 bytes, and digests bit-for-bit). Supports proportional `advance_px`, signed `bearing_x_px`/`bearing_y_px`, `line_height_px`/`baseline_px`, arbitrary Unicode `cmap` with explicit `fallback_glyph_id`, and non-integer `base_scale` (plus direct `TextWrapCache::wrap_lines_with_font`). `WrapKey` keys on `(font_revision, font_hash, scale_bits)` so swapping atlases on a warm cache updates widths, missing-glyph fallbacks, and focus bounds immediately; `UiDisplayList` stamps `(font_revision, font_hash)` so `rasterize_rgba8` / `rasterize_rgba8_with_font` fail loudly (`E-UI`) on mismatch (or call `UiEngine::rasterize_rgba8` / `render_image`); `SUID` v2 (`SUID_VERSION_FONT = 2`) persists the canonical atlas and verifies `content_hash` on decode (`decode_suid_with_font` enforces an expected atlas explicitly).
- **Opt-in Desktop & Offscreen UI Overlay Bridge (`scrim-platform` `ui` feature):** Enable `scrim-platform` with `features = ["ui"]` (display-free, zero `winit`) or `features = ["window", "ui"]` (for live desktop swapchains) to render a single shared `UiDisplayList` + `UiAssets` + `Option<&GlyphAtlas>` from identical rasterized UI pixels across CPU reference images, pure-CPU offscreen premultiplied `RenderedImage` recording (`composite_ui_on_image` / `composite_engine_on_image` / `*_with_config` / `*_in_space`), headless GPU `Renderer::render_to_view` targets (`UiOverlayRenderer::render_to_view` / `render_engine_to_view`), and `DesktopRunner::with_overlay` / `run_desktop_with_overlay` (`UiOverlayRenderer::render_overlay` / `render_engine_overlay`) without pulling `wgpu`/`winit` into `scrim-ui` or `scrim-ui` into `default`/`window`-only builds. Uses 1 non-filterable texture (`textureLoad`), 0 samplers, 0 storage buffers, `Features::empty()`, zero-alloc steady-state upload caching (invalidating on display-list, font, or in-place `Canvas`/`Image` edits), `UiOverlaySizing::{TargetPixels, DisplayListViewport}`, premultiplied 4-tap `UiOverlayFilter::{Nearest, Linear}`, and explicit `UiOverlayBlendSpace::{LinearLight, Encoded}` matching `*UnormSrgb` (linear-light) and `*Unorm` (sRGB-encoded) targets.
- **Resources, Events & Control Methods:**
  - `UiConfig` (`viewport_w`, `viewport_h`, `min_hit_target_px`, `min_contrast_normal`, `min_contrast_large`, `check_unbound`), `UiTelemetry` (`steps`, `node_count`, `interactive_count`, `focusable_count`, `text_checked_count`, `batch_count`, `quad_count`, `has_focus`, `focused_node`, `qa_config_hash`, QA counts, `min_contrast_observed`; transient pipeline/wrap-cache counters are unhashed on `UiEngine::stats()` and `ui::describe`), `UiEvent` (`FocusChanged | Activated | ValueChanged | Scrolled | Resized | QaWarning`).
  - Control-protocol methods: `ui::describe` (`{}`, read-only), `ui::probe` (`{ x, y }`, read-only), and `ui::script` (`{ ops: [UiScriptOp] }`, atomic).
- **Built-in scenario assertions (`[[sim.assert]]`):**
  - `name = "ui::no_overlap"`, `params = {}` — fails on 0 steps/visible nodes or overlapping non-`Stack` siblings / interactives (`W-UI-OVERLAP`).
  - `name = "ui::no_clip"`, `params = {}` — fails if any node overflows a non-`Scroll` parent container (`W-UI-CLIP`).
  - `name = "ui::in_bounds"`, `params = {}` — fails if any non-`Scroll` node exits `[0, viewport_w] × [0, viewport_h]` (`W-UI-BOUNDS`).
  - `name = "ui::min_hit_target"`, `params = { min_px = 24.0 }` — fails on 0 interactive nodes or any hit target `< min_px` (`W-UI-HIT-TARGET`).
  - `name = "ui::min_contrast"`, `params = { min_normal = 4.5, min_large = 3.0 }` — fails on 0 text nodes or any text below exact WCAG 2.1 contrast (`W-UI-CONTRAST`).
  - `name = "ui::no_unreachable_focus"`, `params = {}` — fails on 0 focusable nodes or any unreachable/zero-rect focusable node (`W-UI-FOCUS`).
  - `name = "ui::readable"`, `params = { min_px = 24.0, min_normal = 4.5, min_large = 3.0, require_bound = true }` — composite fuzz/CI gate checking all 6 above plus action bindings (`W-UI-UNBOUND`).

### Tier-3 Companion Kit (`scrim-kit`)

`scrim-kit` (`crates/scrim-kit`) is an opt-in, `#![forbid(unsafe_code)]`, pure-CPU / `wasm32`-clean Tier-3 companion crate (`default = []`) that composes Tier-1 sim crates and `scrim-render-ir` without adding mutual dependencies across core crates or pulling GPU/windowing/UI dependencies. Enable only the modules you need:

- **`qa` (`scrim-render-ir`):** `scrim_kit::sdf_qa::PointSdfClearanceAccumulator` measures arbitrary world-space points or final post-skinning (`skin_vertices_dqs_into` / `skin_vertices_into`) vertices against a `scrim_math::sdf::ValidatedSdf` using `f64` TwoSum coordinate splitting for large world coordinates (`MAX_QA_COORD = 100_000.0`). Reports `SdfPointClearanceReport` (`evaluated_samples`, `violation_count`, `min_signed_distance_m`, `worst: Option<WorstPointClearance>`) with strict `< -tolerance_m` violation semantics and deterministic first-occurrence tie-breaking. Note: point-sample clearance checks discrete vertices (catching DQS crease bulge missed by rigid bone probes), not continuous triangle-surface or swept-volume collision.
- **`physics-handoff` (`scrim-anim` + `scrim-physics`):** `scrim_kit::handoff` provides reflected ECS `HandoffMode` / `PropHandoffState` (snapshot/rollback-safe, zero hidden host clocks), `bone_world_pose` (`f64` off-axis attachment transform under a rotating, translating parent), `finite_difference_twist` (canonical shortest-hemisphere quaternion log with small-angle branch), `record_attached_sample` (same-tick hit-stop / multi-camera guard that rejects regressive ticks and never clobbers the prior velocity sample), `release_attached_body` (atomic idempotent once-only kinematic → `BodyKind::Dynamic` handoff that clears stale kinematic force/torque/impulse/grounded queues, restores `mass`/`gravity_scale`, sets `v` + `ω`, and applies optional off-center `ReleaseConfig::extra_impulse`; reset `*state = PropHandoffState::default()` to re-attach), and `world_point_velocity` (`v + ω × r`).
- **`rig-helpers` (`scrim-anim`):** `scrim_kit::rig` provides `LandmarkSurfaceSpec` (deriving both solver `ContactPadSpec` and independent `AttachmentSampleSphere` witness probes from a single bone-local anchor + outward normal + surface thickness) and `audit_contact_pads_against_landmarks(pads, landmarks, max_drift_m, max_normal_drift_deg)` (`RigPadAuditReport` / `PadDriftDiagnostic`) to flag stale contact pads (position drift, normal unit-length/angular drift, bone mismatch, or `contact_enabled` mismatch) after mesh edits at fixed bone length.
- **`surface-presets` (`scrim-render-ir`):** `scrim_kit::surface_presets` provides validated pure-WGSL `SurfaceShaderData` presets with typed parameter structs and machine-readable `PARAM_LAYOUT: &[SurfaceParamSlot]` metadata (`WetStoneParams`/`wet_stone_shader`, `TurbulentWaterParams`/`turbulent_water_shader`, `BrushedMetalParams`/`brushed_metal_shader`, `ForgeGlowParams`/`forge_glow_shader` with configurable `core_radius_m`). For planar reflections on wet stone or water, also set `Material::reflection_strength > 0.0` alongside `Frame::planar_reflection = Some(...)`.
- **`surface-authoring` (`scrim-render-ir`):** `scrim_kit::surface_authoring` keeps annotated, multi-fragment WGSL surface hooks editable without relaxing `MAX_SURFACE_SHADER_BYTES` (`16 KiB`) or changing `SurfaceShaderData::new`: `compact_surface_fragments`, `build_surface_shader_from_fragments`, and `build_surface_shader` normalize `\r\n`/`\r`, strip `//` and arbitrarily nested `/* /* */ */` comments plus redundant whitespace with full WGSL token-fusion prevention (keeping 1 compact line per non-empty source line so Naga's `Primary`/`Secondary` expression spans stay distinct from `EnclosingFunction`), report per-fragment byte budgets (`SurfaceShaderAuthoringReport::{is_within_budget, largest_fragments}` and actionable `E-RENDER` excess-byte diagnostics), enrich preflight line errors with `[origin frag:line]`, and return `SurfaceSourceMap` (`remap_line`, `remap_location`, `remap_span`, `remap_error_message`) mapping compacted diagnostics directly back to exact `(fragment_name, orig_line, orig_col, end_col)`.
- **`full`:** Convenience feature enabling all five modules above (still strictly CPU-only and `wasm32`-clean).

## 12. Error Code Recovery Table

| Code | Meaning & Immediate Fix |
| --- | --- |
| `E-USAGE` | Unknown flag or malformed CLI arg — check `my-sim help` (unknown flags are always rejected, never ignored) |
| `E-IO` | Filesystem read/write failure when loading or saving a scenario, `game.toml`, snapshot, trace, metrics store, CSV/TSV, SVG, PNG, or recording — verify path and permissions |
| `E-SCENARIO` | Bad TOML key (`deny_unknown_fields`), missing plugin, invalid `tick_hz`, 0 fuzz targets/ticks, or vacuous `[sim.determinism]` |
| `E-SCENE` | Invalid declarative TOML scene/prefab schema, `extends` cycle/depth/symlink violation, duplicate/dangling `{ ref = "..." }`, ref in non-`Entity` field, or `Parent` cycle/missing `Transform` — run `describe scene [scene.toml]` to inspect valid stores & resolved entities |
| `E-CONTROL` | Live control protocol error (`--serve`, `--mcp`, `ctl`, `attach`) — use a numeric loopback `IP:PORT` (`127.0.0.1:<port>` or `[::1]:<port>`, no DNS or port `0`), keep NDJSON lines `<= 4 MiB`, pass valid method/params (`--param-str` for raw hex/slot/path strings), stay within snapshot slot/byte caps (`16` slots / `64 MiB` / `1 MiB` hex), and keep `snapshot.path` / `restore.path` portable, forward-slash relative, non-hidden, and symlink-free inside the session snapshot root (`snapshot.path` also refuses to overwrite existing non-snapshot files) |
| `E-RUNNER` | Delegated `runner` missing, failed to build, symlink-escaped game dir, or looped (`SCRIM_DELEGATE_DEPTH`) |
| `E-PATH` | Typo in store/field/channel/command name or type mismatch — run `describe --game game.toml` to inspect exact names |
| `E-RANGE` | Value outside field's `[lo..=hi]` range — clamp via `scrim_math::dmath::clamp` or widen the declared range |
| `E-ACCESS` | System accessed a store not declared in `.reads::<T>()` / `.writes::<T>()` / `.reads_if_registered::<T>()` / `.writes_if_registered::<T>()` / `.reads_opaque::<T>()` / `.writes_opaque::<T>()` / `.emits::<T>()` / `.emits_if_registered::<T>()` / `.spawns()` |
| `E-SCHEDULE` | Unknown system in schedule, dependency cycle, or parallel read/write/spawn conflict — add `[[order]]` (`first`, `then`) / `app.order_tick(...)` (or `[[schedule.order]]` / `[[sim.schedule.order]]`), `after = [...]` on a system's own `[[tick]]` entry, or fix access |
| `E-SNAPSHOT` | Truncated/corrupt/mismatched snapshot or `DecodeLimits` exceeded |
| `E-DETERMINISM` | State diverged across rates, serial/parallel, replay, snapshot, `diff`, or a render extractor perturbed `Sim::hash()` — inspect `first`, `first_world_diff`, and `sections` |
| `E-INVARIANT` | Invariant, detector, expect, assertion, fuzz check, visual `--check`, or `img-diff` threshold failed (check `samples == 0`, `first_failed_tick`, and `detail` / `why`) |
| `E-PHYSICS` | Invalid physics state (missing `Transform`/`Collider`, `CharacterController` + `RigidBody` conflict, non-unit `Transform::scale`, non-finite/out-of-range pose/config, zero-length quaternion, or invalid spatial query arguments) |
| `E-NAV` | Invalid navigation state (invalid `NavMesh`/builder geometry, missing `Transform`, non-unit `Transform::scale`, zero-length quaternion, out-of-range `NavAgent`/`NavObstacle`/`NavConfig`, or invalid spatial query arguments) |
| `E-ANIM` | Invalid animation state (invalid `Skeleton`/`AnimClip`/`AnimLibrary`, missing skeleton/clip/bone/IK-chain ancestry, orphan `AnimTwoBoneIk`/`AnimLookAt`/`AnimSpringBone` without `AnimPlayer`, `apply_root_motion` / world-space IK or look-at / `AnimSpringBone` without `Transform`, non-unit `Transform::scale`, or out-of-range fields/config) |
| `E-STREAM` | Invalid streaming state (invalid `StreamConfig`/hysteresis rings/ring size cap, `StreamAnchor` without `Transform`, non-unit `Transform::scale`, changing `cell_size_m` while cells, queued loads, or thrash history exist, or invalid `complete_load` payload/declared bytes) |
| `E-AUDIO` | Invalid audio state (invalid `AudioBank`/`Clip`/`Cue`/`Listener`/`AudioConfig`/`AudioEmitter`/`AudioListener`, missing `Transform`, non-unit `Transform::scale`, non-48 kHz PCM rate, or invalid WAV/spectrogram/QA budgets) |
| `E-UI` | Invalid UI state (invalid `UiTheme`/`UiTree`/`UiNode`/`WidgetKind`/`UiConfig`/viewport, asset dimension or cumulative byte budget overflow, cyclic/deep tree, invalid focus/scroll/script op, or PNG raster codec error) |
| `E-RENDER` | Invalid Render IR (degenerate camera, out-of-range material/primitive, missing custom mesh, `frame.tick` mismatch), oversized PNG/contact sheet, or no Vulkan/Lavapipe adapter (on Linux install `libvulkan1 mesa-vulkan-drivers` and point `VK_DRIVER_FILES` at `lvp_icd*.json`) |
| `E-ASSET` | Deterministic asset import validation error in `scrim-gltf`: corrupt/oversized glTF 2.0 or GLB container, unsupported extension/schema (only `KHR_mesh_quantization` for validated quantized `BYTE`/`SHORT` `TANGENT` on otherwise unquantized geometry is accepted, with bounded `GltfAsset::warnings`), quantized non-`TANGENT` attributes or malformed/misaligned `TANGENT`, out-of-bounds bufferView/accessor, disallowed external URI/symlink traversal, unsupported/mismatched/oversized image (PNG by default; enable opt-in `scrim-gltf/jpeg` for 8-bit Grayscale/YCbCr/Adobe-RGB Baseline/Extended/Progressive `image/jpeg`, rejecting CMYK/12-bit/arithmetic/lossless/DNL), invalid/sheared/cyclic node DAG or skin IBM, or invalid animation track |
| `E-SYSTEM` | Domain error returned by a user simulation system or plugin method |
| `E-MATH` | Deterministic math domain error or invalid numeric invariant violation |
| `E-IP-CHECK` | Clean-room / IP scanner detected forbidden reference tokens, markers, or symlinks |
