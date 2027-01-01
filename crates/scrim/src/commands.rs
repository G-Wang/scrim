//! Built-in `scrim` CLI subcommands (`help`, `describe`, `run`, `ctl`, `attach`,
//! `test`, `replay`, `diff`, `fuzz`, `plot`) and public API catalog.
//!
//! An explicit help request takes precedence over command arguments. Otherwise
//! every command validates all flags strictly (rejecting unknown flags with
//! `E-USAGE`), emits deterministic JSON (or NDJSON on live streaming commands),
//! and operates solely through an explicit `&mut Host<'_>` with zero process-wide
//! mutable globals.

use crate::control::{
    ControlMeta, ControlState, DEFAULT_CONTROL_TIMEOUT_MS, DEFAULT_SERVE_ADDR, attach_repl,
    ctl_call, serve_mcp, serve_tcp, validate_loopback_addr,
};
use crate::errors::{
    ERROR_CODES, canonicalize_json_zeros, io_err, parse_cli_value, replace_file, scenario_err,
    toml_to_json, usage,
};
use crate::game::{
    CmdResult, Host, dir_of, find_runner_for_scenario, load_game, load_game_if_present,
};
use crate::metrics::cmd_metrics;
use crate::perf::cmd_perf;
use crate::plot::{PlotOpts, run_plot};
use crate::scenario::{
    FuzzDomain, LoadedScenario, RunOpts, build_app_and_config, execute_scenario, load_scenario,
    print_paths,
};
use scrim_core::monkey::{
    self, Act as MonkeyAct, Event as MonkeyEvent, Params as MonkeyParams, Target as MonkeyTarget,
};
use scrim_core::{
    App, Checking, Config, Error, INVARIANT_KINDS, InputRecord, Invariant, Overrides,
    ResolvedScene, Value, Watching, describe_scene_json, load_scene, validate_scene,
};
use scrim_math::dmath;
use serde_json::{Map, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

/// Built-in subcommand catalog emitted by `scrim help` and `scrim describe`.
pub const COMMANDS: &[(&str, &str, &str)] = &[
    (
        "help",
        "scrim help [command] [--game <game.toml>]",
        "List commands or describe one command without running it (also <command> --help or -h)",
    ),
    (
        "describe",
        "scrim describe [game|scene|api|invariants|errors] [scene.toml] [--game <game.toml>] [--plugin <name>]... [--tick-hz <N>]",
        "Emit machine-readable schema (components, resources, events, commands, actions, schedule, scenes, invariants, API)",
    ),
    (
        "run",
        "scrim run <scenario.toml> [--seed N] [--seeds N] [--ticks N] [--set path=val]... [--invariant SPEC]... [--parallel|--serial] [--print a,b] [--every N] [--events] [--trace out.jsonl] [--snapshot out.bin] [--record out.rec] [--record-inputs out.json] [--hash-only] [--det] [--serve [127.0.0.1:PORT|[::1]:PORT] | --serve=ADDR | --mcp]",
        "Execute one or more seeded scenario runs (with telemetry/hashes/invariants) or start a live loopback JSON-RPC (`--serve`) or MCP stdio (`--mcp`) session (compatible with `--seed`, `--set`, `--parallel`, `--serial`)",
    ),
    (
        "ctl",
        "scrim ctl <127.0.0.1:PORT|[::1]:PORT> <method> [--params <json>] [--param k=v]... [--param-str k=v]... [--timeout-ms N]",
        "Send a one-shot NDJSON JSON-RPC 2.0 control request to a live loopback `--serve` session (`--param-str` keeps hex/slot/path values as raw strings)",
    ),
    (
        "attach",
        "scrim attach <127.0.0.1:PORT|[::1]:PORT> [--timeout-ms N]",
        "Attach an interactive NDJSON REPL to a live loopback `--serve` session",
    ),
    (
        "test",
        "scrim test [path...] [--seed N] [--filter SUBSTR] [--no-det]",
        "Discover and run all scenarios under given paths (including [sim.determinism] checks and runner delegation; skips scenes/ & prefabs/)",
    ),
    (
        "replay",
        "scrim replay <record.json> [--scenario <scenario.toml> | --game <game.toml>] [--plugin <name>]... [--ticks N] [--set path=val]... [--expect-hash HEX] [--print a,b]",
        "Replay a recorded InputRecord with schema/tick_hz validation and optional hash assertion",
    ),
    (
        "diff",
        "scrim diff <a.toml|a.bin> <b.toml|b.bin> [--game <game.toml>] [--plugin <name>]... [--seed-a N] [--seed-b N] [--ticks N] [--set-a path=val]... [--set-b path=val]...",
        "Compare two scenario runs or binary snapshots and pinpoint the first differing path and sections",
    ),
    (
        "fuzz",
        "scrim fuzz <scenario.toml> [--seeds N] [--start-seed N] [--ticks N] [--rate F] [--burst F] [--domain action=int|float:min..max]... [--set path=val]... [--invariant SPEC]... [--no-shrink] [--shrink-budget N] [--out-repro path.toml]",
        "Run seeded deterministic monkey fuzzing over all actions/commands (with optional per-delta sampling domains and action coverage summary) and auto-shrink failures via ddmin + hold shortening",
    ),
    (
        "plot",
        "scrim plot <record.rec> [--fields a,b] [--stats] [--png out.png] [--width W] [--height H]",
        "Inspect a binary .rec flight recording: emit per-channel stats JSON and/or render a deterministic PNG line chart",
    ),
    (
        "perf",
        "scrim perf <run|ab|sweep> <scenario.toml> [b.toml] [--scene <scene.toml>] [--warmup N] [--iters N|--blocks N] [--axis k=v1,v2] [--lane advisory|strict] [--budget-ms F] [--plot out.svg] [--png out.png] [--out report.json]",
        "Benchmark scenario step/build latency, run paired interleaved A/B Wilcoxon/bootstrap comparisons, or sweep 1D/2D parameters with deterministic SVG/PNG plots",
    ),
    (
        "metrics",
        "scrim metrics <extract|record|compare> <path> [path2] [--from auto|run|perf|trace|rec|inspect|clip|img-diff] [--format json|csv|tsv] [--label NAME] [--baseline-label NAME] [--rule key:dir[:abs=F][:rel=F]] [--lane advisory|strict] [--out path]",
        "Extract flat metrics/CSV/TSV from Scrim artifacts, record into an atomic JSONL history store, and compare baselines with directional tolerances",
    ),
];

/// Stable public API catalog emitted by `scrim describe api` for coding agents.
pub const API: &[(&str, &str)] = &[
    (
        "scrim::run(&Game) -> ExitCode",
        "Standard `main` entry point for a game binary linking plugins and custom verbs",
    ),
    (
        "scrim::exec(&Game, &[String]) -> CmdResult",
        "Pure in-process CLI dispatcher (zero globals, never calls process::exit)",
    ),
    (
        "scrim::Game { name, doc, plugins, verbs, root }",
        "Static game descriptor registering linked plugins and custom CLI verbs",
    ),
    (
        "scrim::Host::new(&Game)",
        "Per-invocation execution host with app builder, game.toml checker, and runner cache",
    ),
    (
        "scrim::scenario_sim(&Host, &Path, &[(String, Value)]) -> Result<(App, Sim, u64), Error>",
        "Builds a scenario's Sim at tick 0 with scene + startup systems executed (for custom verbs & tests)",
    ),
    (
        "scrim::control::{ControlState, ControlMeta, CONTROL_METHODS, DEFAULT_SERVER_IO_TIMEOUT_MS, validate_loopback_addr, read_bounded_line, handle_request, serve_tcp, serve_tcp_on_listener, serve_tcp_on_listener_with_timeout, serve_mcp, serve_mcp_io, ctl_call, attach_repl, attach_repl_io}",
        "Loopback-only NDJSON JSON-RPC 2.0 server, MCP stdio server, one-shot ctl client, and attach REPL",
    ),
    (
        "scrim::plot::{PlotOpts, run_plot, render_plot_png, load_recording_file}",
        "Pure-Rust deterministic flight-recording stats inspector and RGBA8 PNG line-chart renderer",
    ),
    (
        "scrim::perf::{cmd_perf, split_axis_values, render_sweep_svg}",
        "Benchmarking CLI (`perf run | ab | sweep`) with deterministic SVG/PNG sweep plotting",
    ),
    (
        "scrim::metrics::{cmd_metrics, ArtifactKind, MetricDir}",
        "Artifact metric extraction (`json|csv|tsv`), atomic JSONL store recording, and directional baseline regression checks",
    ),
    (
        "scrim_core::time::{Cooldown, StopWatch, HAS_CLOCK}",
        "Game-seconds timers and WASM-safe unhashed wall-clock stopwatch",
    ),
    (
        "scrim_core::perf::{TimingLane, SampleStats, PerfBudget, BudgetReport, AbOpts, AbVerdict, AbComparison, MIN_AB_BLOCKS, MAX_AB_BLOCKS, MIN_BOOT_ITERS, MAX_BOOT_ITERS, compute_stats, check_budget, compare_ab}",
        "Pure Welford/quantile sample statistics, budget gating, and exact Wilcoxon + SplitMix bootstrap A/B testing",
    ),
    (
        "scrim_core::{reflect!, reflect_enum!, App, Plugin, Method, Assertion, Sim, Ctx, Entity, Error, Value}",
        "Zero-global reflection, sparse-set ECS, TOML schedule DAG, and deterministic fixed-step runtime",
    ),
    (
        "scrim_core::scene::{SceneSpec, PrefabSpec, EntitySpec, ResolvedEntity, ResolvedScene, ValidatedScene, SceneReport, load_scene, load_scene_with, parse_scene_str, validate_scene, spawn_scene, describe_scene_json, scene_err, validate_relative_scene_path, check_no_symlink_components, MAX_SCENE_DEPTH, MAX_PREFAB_DEPTH, MAX_CHILD_DEPTH, MAX_SCENE_ENTITIES, MAX_SCENE_FILE_BYTES, MAX_SCENE_EXPANDED_BYTES}",
        "Declarative TOML scenes/prefabs with extends, nested children, symbolic { ref = \"...\" } links, and 2-pass atomic validation",
    ),
    (
        "scrim_core::{Command, Received, Script, InputRecord, Bindings, EventCursor, Tail, Tween, Tweens, Cooldown}",
        "Typed commands, compact input scripts, input recording/replay, unhashed event cursors, and game-time timers",
    ),
    (
        "scrim_core::{Channel, Recording, Detector, Watching, Expect, Expecting, Invariant, Checking, monkey}",
        "Flight recorder, stateful detectors, whole-run expectations, built-in invariants, and ddmin shrinker",
    ),
    (
        "scrim_math::{dmath, spatial, rng, hash, stats, colour, bits}",
        "Cross-architecture bit-exact math kernel (`x86_64 == arm64`, `dev == release`)",
    ),
    (
        "scrim_physics::{PLUGIN, RigidBody, Collider, CharacterController, PhysicsConfig, PhysicsTelemetry, ContactEvent, raycast_world, overlap_aabb, overlap_sphere}",
        "Clean-room deterministic 3D rigid-body physics, swept character controller, exact Sphere/Box/Capsule narrowphase, and spatial queries",
    ),
    (
        "scrim_nav::{PLUGIN, NavMesh, NavMeshBuilder, NavBuildConfig, NavAgent, NavObstacle, NavConfig, NavTelemetry, NavEvent, UnreachableReason, NavUnreachableTrace, find_path, find_path_with_diagnostics, nearest_point, raycast_nav, move_along_surface, attach_nav_unreachable_trace}",
        "Clean-room deterministic 3D voxel heightfield navmesh, admissible A* + funnel pathfinding, dynamic obstacles, and reciprocal local avoidance",
    ),
    (
        "scrim_anim::{PLUGIN, Skeleton, AnimClip, AnimLibrary, AnimPoseStore, AnimPlayer, AnimTwoBoneIk, AnimLookAt, AnimSpringBone, AnimConfig, AnimTelemetry, AnimEvent, MotionAnalyzer}",
        "Clean-room deterministic 3D skeletal animation, clip blending, root motion, analytical 2-bone IK, clamped look-at, spring bones, and motion telemetry",
    ),
    (
        "scrim_stream::{PLUGIN, CellId, CellState, ChunkStreamer, StreamLifecycleRecord, StreamStore, StreamAnchor, StreamConfig, StreamTelemetry, StreamEvent, StreamQaBudgets, StreamQaRecorder, StreamQaReport}",
        "Clean-room deterministic spatial chunk streaming, hysteresis rings, budgeted commits, full binary checkpoints, and streaming QA telemetry",
    ),
    (
        "scrim_audio::{PLUGIN, AudioBank, ClipId, ClipMeta, ClipSource, Waveform, AdsrEnv, AudioState, AudioStore, AudioCursor, AudioSink, VecSink, WavBufSink, Cue, Listener, AudioListener, AudioEmitter, AudioConfig, AudioTelemetry, AudioEvent, AudioQaRecorder, AudioQaBudgets, analyze_pcm, encode_wav_pcm16_le, spectrogram_json, bench_mixer}",
        "Clean-room deterministic 48 kHz block audio mixer, voice governance, click-free declick tails, PCM16 WAV export, full SAUD checkpoints, and signal QA telemetry",
    ),
    (
        "scrim_ui::{PLUGIN, UiTheme, UiTree, UiNode, UiEngine, UiStore, UiConfig, UiTelemetry, UiEvent, UiDisplayList, UiQaReport, FontAtlas, GlyphAtlas, GlyphAtlasDesc, GlyphMetrics, FocusDir, UiScriptOp, UiImage, encode_suid, decode_suid, decode_suid_with_font, rasterize_rgba8, rasterize_rgba8_with_font, wcag_contrast_ratio}",
        "Clean-room deterministic UI layout, opt-in authored R8 GlyphAtlas & per-glyph metrics, zero-alloc dirty-flag display-list pipeline, software RGBA8 rasterizer, 6-direction focus navigation, SUID v1/v2 checkpoints, and WCAG 2.1 QA",
    ),
    (
        "scrim_render::{Frame, Camera, Material, Primitive, Instance, Renderer, VisualCheck, render_verbs!}",
        "Typed Rust Render IR, headless Lavapipe/GPU PBR renderer, contact sheets, visual invariants, and clip/inspect/img-diff verbs",
    ),
];

/// Internal dispatch output distinguishing standard single-JSON commands from streaming
/// control sessions (`run --serve`, `run --mcp`, `attach`) that already own stdout.
pub(crate) enum DispatchOutcome {
    Json(Value),
    Streamed { ok: bool },
}

/// Dispatches `args` against `host` (`args` excludes `argv[0]`).
pub fn dispatch(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    match dispatch_io(host, args)? {
        DispatchOutcome::Json(v) => Ok(v),
        DispatchOutcome::Streamed { ok } => Ok(json!({ "ok": ok, "streamed": true })),
    }
}

pub(crate) fn dispatch_io(host: &mut Host<'_>, args: &[String]) -> Result<DispatchOutcome, Error> {
    let Some((cmd, rest)) = args.split_first() else {
        return cmd_help(host, &[]).map(DispatchOutcome::Json);
    };
    if matches!(cmd.as_str(), "help" | "--help" | "-h") {
        return cmd_help(host, rest).map(DispatchOutcome::Json);
    }
    if let Some(help) = command_help_args(cmd, rest) {
        // A host may register an option-shaped name. Never execute such a
        // verb on a help request or interpret it as an option to help itself.
        if cmd.starts_with('-') {
            return Err(usage(format!("invalid help topic `{cmd}`")));
        }
        return cmd_help(host, &help).map(DispatchOutcome::Json);
    }
    match cmd.as_str() {
        "describe" => cmd_describe(host, rest).map(DispatchOutcome::Json),
        "run" => cmd_run_io(host, rest),
        "ctl" => cmd_ctl(rest).map(DispatchOutcome::Json),
        "attach" => cmd_attach_io(rest),
        "test" => cmd_test(host, rest).map(DispatchOutcome::Json),
        "replay" => cmd_replay(host, rest).map(DispatchOutcome::Json),
        "diff" => cmd_diff(host, rest).map(DispatchOutcome::Json),
        "fuzz" => cmd_fuzz(host, rest).map(DispatchOutcome::Json),
        "plot" => cmd_plot(rest).map(DispatchOutcome::Json),
        "perf" => cmd_perf(host, rest).map(DispatchOutcome::Json),
        "metrics" => cmd_metrics(rest).map(DispatchOutcome::Json),
        other => {
            if let Some(verb) = host.game().verb(other) {
                return (verb.run)(host, rest).map(DispatchOutcome::Json);
            }
            if !other.starts_with('-')
                && host.game().plugins.is_empty()
                && host.game().verbs.is_empty()
                && let Some(delegated) = try_delegate_verb(host, args, rest)?
            {
                return Ok(DispatchOutcome::Json(delegated));
            }
            let mut names: Vec<&str> = COMMANDS.iter().map(|(n, _, _)| *n).collect();
            names.extend(host.game().verbs.iter().map(|v| v.name));
            let hint = if host.game().plugins.is_empty() && host.game().verbs.is_empty() {
                " (for game-defined verbs such as `clip`, `inspect`, or `img-diff`, pass `--game <game.toml>` or a scenario `.toml`, or run from a directory containing `game.toml`)"
            } else {
                ""
            };
            Err(usage(format!(
                "unknown command `{other}`; available commands: {names:?}{hint}"
            )))
        }
    }
}

/// Flags that take a following value token (excluded from scenario `.toml` discovery
/// when bare `scrim` delegates custom game verbs).
fn is_known_value_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--out"
            | "--inspect-out"
            | "--frames-dir"
            | "--set"
            | "--set-a"
            | "--set-b"
            | "--check"
            | "--invariant"
            | "--snapshot"
            | "--record"
            | "--record-inputs"
            | "--trace"
            | "--every"
            | "--fields"
            | "--png"
            | "--out-repro"
            | "--at"
            | "--backend"
            | "--seed"
            | "--seed-a"
            | "--seed-b"
            | "--seeds"
            | "--start-seed"
            | "--ticks"
            | "--frames"
            | "--width"
            | "--height"
            | "--shadow-size"
            | "--cols"
            | "--pad"
            | "--amplify"
            | "--tolerance"
            | "--max-mae"
            | "--min-psnr"
            | "--max-diff-fraction"
            | "--max-contiguous-pixels"
            | "--plugin"
            | "--tick-hz"
            | "--print"
            | "--scenario"
            | "--filter"
            | "--expect-hash"
            | "--rate"
            | "--burst"
            | "--domain"
            | "--shrink-budget"
            | "--params"
            | "--param"
            | "--param-str"
            | "--timeout-ms"
            | "--scene"
            | "--scene-a"
            | "--scene-b"
            | "--warmup"
            | "--iters"
            | "--blocks"
            | "--alpha"
            | "--min-effect-pct"
            | "--max-abs-delta-ms"
            | "--max-regress-pct"
            | "--boot-iters"
            | "--stat-seed"
            | "--lane"
            | "--budget-ms"
            | "--max-p95-ms"
            | "--max-p99-ms"
            | "--min-ticks-per-s"
            | "--max-entities"
            | "--max-snapshot-bytes"
            | "--axis"
            | "--plot"
            | "--format"
            | "--from"
            | "--from-baseline"
            | "--from-candidate"
            | "--rule"
            | "--max-abs"
            | "--max-rel-pct"
            | "--max"
            | "--min"
            | "--tag"
            | "--label"
            | "--baseline-label"
    )
}

/// When invoked through the bare `scrim` engine binary, discovers a game's
/// `runner` from `--game <game.toml>`, the first existing positional `.toml`
/// scenario argument, or `./game.toml` in the working directory, and delegates
/// custom game verbs (such as `clip`, `inspect`, `img-diff`, or game-defined verbs).
fn try_delegate_verb(
    host: &mut Host<'_>,
    full_args: &[String],
    rest: &[String],
) -> Result<Option<Value>, Error> {
    let mut game_arg: Option<PathBuf> = None;
    let mut scenario_arg: Option<PathBuf> = None;
    let mut forwarded: Vec<String> = Vec::with_capacity(full_args.len());
    if let Some(cmd) = full_args.first() {
        forwarded.push(cmd.clone());
    }

    let mut i = 0;
    let mut after_double_dash = false;
    while i < rest.len() {
        let a = rest[i].as_str();
        if !after_double_dash && a == "--" {
            after_double_dash = true;
            forwarded.push(rest[i].clone());
            i += 1;
            continue;
        }
        if !after_double_dash && a == "--game" {
            if game_arg.is_some() {
                return Err(usage("duplicate `--game` flag"));
            }
            let val = rest
                .get(i + 1)
                .ok_or_else(|| usage("`--game` requires a value"))?;
            if val.is_empty() {
                return Err(usage("`--game` path must not be empty"));
            }
            game_arg = Some(PathBuf::from(val));
            i += 2;
            continue;
        }
        if !after_double_dash && let Some(val) = a.strip_prefix("--game=") {
            if game_arg.is_some() {
                return Err(usage("duplicate `--game` flag"));
            }
            if val.is_empty() {
                return Err(usage("`--game=` requires a non-empty path"));
            }
            game_arg = Some(PathBuf::from(val));
            i += 1;
            continue;
        }
        if !after_double_dash && a.starts_with('-') {
            forwarded.push(rest[i].clone());
            if is_known_value_flag(a) && i + 1 < rest.len() {
                forwarded.push(rest[i + 1].clone());
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        forwarded.push(rest[i].clone());
        let p = Path::new(a);
        if scenario_arg.is_none()
            && p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
            && let Ok(meta) = std::fs::symlink_metadata(p)
        {
            if meta.file_type().is_symlink() {
                return Err(scenario_err(format!(
                    "{}: scenario must not be a symlink",
                    p.display()
                )));
            }
            if meta.file_type().is_file() {
                scenario_arg = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    if let Some(gp) = game_arg {
        let gf = load_game(&gp)?;
        let Some(runner) = gf.runner else {
            let cmd = full_args.first().map_or("", String::as_str);
            return Err(crate::errors::runner_err(format!(
                "{}: no `runner` declared in `game.toml`; cannot delegate verb `{cmd}`",
                gp.display()
            )));
        };
        return host.delegate(&gp, &runner, &forwarded).map(Some);
    }

    if let Some(sp) = scenario_arg {
        let sc = load_scenario(&sp)?;
        if let Some((gp, runner)) =
            find_runner_for_scenario(&sp, sc.game_toml.as_deref(), &sc.plugins)?
        {
            return host.delegate(&gp, &runner, full_args).map(Some);
        }
    }

    let cwd_game = Path::new("game.toml");
    if let Some(gf) = load_game_if_present(cwd_game)?
        && let Some(runner) = gf.runner
    {
        return host.delegate(cwd_game, &runner, full_args).map(Some);
    }

    Ok(None)
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, Error> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| usage(format!("`{flag}` requires a value")))
}

fn parse_u64_flag(raw: &str, flag: &str) -> Result<u64, Error> {
    raw.parse::<u64>().map_err(|_| {
        usage(format!(
            "`{flag}` expects a non-negative integer, got `{raw}`"
        ))
    })
}

fn parse_u32_flag(raw: &str, flag: &str) -> Result<u32, Error> {
    raw.parse::<u32>().map_err(|_| {
        usage(format!(
            "`{flag}` expects a non-negative integer, got `{raw}`"
        ))
    })
}

fn parse_usize_flag(raw: &str, flag: &str) -> Result<usize, Error> {
    raw.parse::<usize>().map_err(|_| {
        usage(format!(
            "`{flag}` expects a non-negative integer, got `{raw}`"
        ))
    })
}

fn parse_f32_flag(raw: &str, flag: &str) -> Result<f32, Error> {
    let v = raw
        .parse::<f32>()
        .map_err(|_| usage(format!("`{flag}` expects a finite number, got `{raw}`")))?;
    if !v.is_finite() {
        return Err(usage(format!("`{flag}` must be finite, got `{raw}`")));
    }
    Ok(v)
}

fn parse_set_arg(raw: &str, flag: &str) -> Result<(String, Value), Error> {
    let Some((path, val_str)) = raw.split_once('=') else {
        return Err(usage(format!("`{flag}` expects `path=value`, got `{raw}`")));
    };
    let path = path.trim();
    if path.is_empty() {
        return Err(usage(format!(
            "`{flag}` path before `=` must not be empty in `{raw}`"
        )));
    }
    Ok((path.to_string(), parse_cli_value(val_str)?))
}

/// Recognize help before dispatch, including before invoking a host verb.
/// Only the command name and explicit game selection belong to the help
/// request. Never forward scenario arguments or side-effect flags to a runner.
fn command_help_args(cmd: &str, rest: &[String]) -> Option<Vec<String>> {
    let is_help = |s: &str| matches!(s, "--help" | "-h");
    if !rest.iter().any(|arg| is_help(arg)) {
        return None;
    }
    let mut args = vec![cmd.to_string()];
    let mut found = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--" => break,
            a if is_help(a) => found = true,
            "--game" => {
                args.push(arg.clone());
                args.extend(iter.next().cloned());
            }
            a if a.starts_with("--game=") => args.push(arg.clone()),
            flag if is_known_value_flag(flag) => {
                iter.next();
            }
            _ => {}
        }
    }
    found.then_some(args)
}

fn command_usage(bin: &str, usage: &str) -> String {
    usage
        .strip_prefix("scrim ")
        .map_or_else(|| usage.to_string(), |rest| format!("{bin} {rest}"))
}

fn commands_json(bin_name: &str) -> Vec<Value> {
    COMMANDS
        .iter()
        .map(|(name, usage, doc)| {
            let rendered = command_usage(bin_name, usage);
            json!({ "name": name, "usage": rendered, "doc": doc })
        })
        .collect()
}

fn cmd_help(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut game_path: Option<PathBuf> = None;
    let mut topic = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--game" => {
                if game_path.is_some() {
                    return Err(usage("duplicate `--game` flag for `help`"));
                }
                let val = next_val(args, &mut i, "--game")?;
                if val.is_empty() {
                    return Err(usage("`--game` path must not be empty"));
                }
                game_path = Some(PathBuf::from(val));
            }
            a if a.starts_with("--game=") => {
                if game_path.is_some() {
                    return Err(usage("duplicate `--game` flag for `help`"));
                }
                let val = a.strip_prefix("--game=").unwrap_or("");
                if val.is_empty() {
                    return Err(usage("`--game=` requires a non-empty path"));
                }
                game_path = Some(PathBuf::from(val));
            }
            "-h" | "--help" if topic.is_none() => topic = Some("help"),
            name if !name.starts_with('-') && !name.is_empty() && topic.is_none() => {
                topic = Some(name);
            }
            other => {
                return Err(usage(format!(
                    "expected `help [command] [--game <game.toml>]`, got unexpected argument `{other}`"
                )));
            }
        }
        i += 1;
    }

    let bare = host.game().plugins.is_empty() && host.game().verbs.is_empty();
    if let Some(gp) = &game_path {
        let gf = load_game(gp)?;
        if bare {
            let Some(runner) = &gf.runner else {
                return Err(crate::errors::runner_err(format!(
                    "{}: no `runner` declared in `game.toml`; cannot delegate `help`",
                    gp.display()
                )));
            };
            let mut forwarded = vec!["help".to_string()];
            forwarded.extend(topic.map(str::to_string));
            return host.delegate(gp, runner, &forwarded);
        }
    }

    let bin = host.game().name;
    let game = json!({ "name": bin, "doc": host.game().doc, "root": host.game().root });
    if let Some(name) = topic {
        let command = if let Some((_, synopsis, doc)) = COMMANDS.iter().find(|(n, _, _)| *n == name)
        {
            json!({
                "name": name, "kind": "builtin",
                "usage": command_usage(bin, synopsis), "doc": doc,
            })
        } else if let Some(verb) = host.game().verb(name) {
            json!({
                "name": name, "kind": "verb",
                "usage": verb.usage, "doc": verb.doc,
            })
        } else {
            let hint = if bare {
                " or pass `--game <game.toml>` for game verbs"
            } else {
                ""
            };
            return Err(usage(format!(
                "unknown command `{name}` (try `{bin} help`{hint})"
            )));
        };
        return Ok(json!({ "ok": true, "game": game, "command": command }));
    }
    let commands = commands_json(bin);
    let verbs: Vec<Value> = host
        .game()
        .verbs
        .iter()
        .map(|v| json!({ "name": v.name, "usage": v.usage, "doc": v.doc }))
        .collect();
    Ok(json!({
        "ok": true,
        "game": game,
        "commands": commands,
        "verbs": verbs,
        "hint": format!(
            "Run `{bin} describe` (or `{bin} describe --game game.toml`) for full reflected schema, invariants, and error codes."
        ),
    }))
}

fn cmd_describe(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut target: Option<&str> = None;
    let mut scene_arg: Option<PathBuf> = None;
    let mut game_path: Option<PathBuf> = None;
    let mut plugins: Vec<String> = Vec::new();
    let mut tick_hz: Option<u32> = None;
    let mut after_double_dash = false;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--game" => {
                    if game_path.is_some() {
                        return Err(usage("duplicate `--game` flag for `describe`"));
                    }
                    let val = next_val(args, &mut i, "--game")?;
                    if val.is_empty() {
                        return Err(usage("`--game` path must not be empty"));
                    }
                    game_path = Some(PathBuf::from(val));
                    i += 1;
                    continue;
                }
                a if a.starts_with("--game=") => {
                    if game_path.is_some() {
                        return Err(usage("duplicate `--game` flag for `describe`"));
                    }
                    let val = a.strip_prefix("--game=").unwrap_or("");
                    if val.is_empty() {
                        return Err(usage("`--game=` requires a non-empty path"));
                    }
                    game_path = Some(PathBuf::from(val));
                    i += 1;
                    continue;
                }
                "--plugin" => {
                    plugins.push(next_val(args, &mut i, "--plugin")?.to_string());
                    i += 1;
                    continue;
                }
                "--tick-hz" => {
                    let hz = parse_u32_flag(next_val(args, &mut i, "--tick-hz")?, "--tick-hz")?;
                    if !(1..=1000).contains(&hz) {
                        return Err(usage(format!("`--tick-hz` must be in 1..=1000, got {hz}")));
                    }
                    tick_hz = Some(hz);
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `describe` (expected `--game`, `--plugin`, `--tick-hz`)"
                    )));
                }
                _ => {}
            }
        }
        if target.is_none() {
            target = Some(tok);
        } else if target == Some("scene") && scene_arg.is_none() {
            scene_arg = Some(PathBuf::from(tok));
        } else {
            return Err(usage(format!(
                "`describe` accepts topic (`game`, `scene [scene.toml]`, `api`, `invariants`, `errors`), got extra `{tok}`"
            )));
        }
        i += 1;
    }

    match target {
        Some("api") => {
            if game_path.is_some() || !plugins.is_empty() || tick_hz.is_some() {
                return Err(usage(
                    "`describe api` does not accept `--game`, `--plugin`, or `--tick-hz`",
                ));
            }
            return Ok(json!({
                "ok": true,
                "topic": "api",
                "items": API.iter().map(|(item, doc)| json!({ "item": item, "doc": doc })).collect::<Vec<_>>(),
            }));
        }
        Some("invariants") => {
            if game_path.is_some() || !plugins.is_empty() || tick_hz.is_some() {
                return Err(usage(
                    "`describe invariants` does not accept `--game`, `--plugin`, or `--tick-hz`",
                ));
            }
            return Ok(json!({
                "ok": true,
                "topic": "invariants",
                "invariants": INVARIANT_KINDS
                    .iter()
                    .map(|(kind, params, doc)| json!({ "kind": kind, "params": params, "doc": doc }))
                    .collect::<Vec<_>>(),
            }));
        }
        Some("errors") => {
            if game_path.is_some() || !plugins.is_empty() || tick_hz.is_some() {
                return Err(usage(
                    "`describe errors` does not accept `--game`, `--plugin`, or `--tick-hz`",
                ));
            }
            return Ok(json!({
                "ok": true,
                "topic": "errors",
                "errors": ERROR_CODES
                    .iter()
                    .map(|(code, doc)| json!({ "code": code, "doc": doc }))
                    .collect::<Vec<_>>(),
            }));
        }
        Some("game") | Some("scene") | None => {}
        Some(other) => {
            return Err(usage(format!(
                "unknown describe topic `{other}` (expected `game`, `scene`, `api`, `invariants`, or `errors`)"
            )));
        }
    }

    let mut overrides = Overrides::default();
    let mut req_plugins: Vec<String> = Vec::new();
    let mut resolved_hz = tick_hz;
    let mut game_file_meta: Option<Value> = None;
    if let Some(gp) = &game_path {
        let gf = load_game(gp)?;
        for p in &gf.plugins {
            if !req_plugins.contains(p) {
                req_plugins.push(p.clone());
            }
        }
        if resolved_hz.is_none() {
            resolved_hz = gf.tick_hz;
        }
        for p in &plugins {
            if !req_plugins.contains(p) {
                req_plugins.push(p.clone());
            }
        }
        let missing = host.missing_plugins(&req_plugins);
        let bare_engine = host.game().plugins.is_empty() && host.game().verbs.is_empty();
        if (!missing.is_empty() || bare_engine)
            && let Some(runner) = &gf.runner
        {
            let mut forwarded = vec!["describe".to_string()];
            forwarded.extend(args.iter().cloned());
            return host.delegate(gp, runner, &forwarded);
        }
        let mut set_json = Map::new();
        for (k, v) in &gf.set {
            set_json.insert(k.clone(), toml_to_json(v, &format!("game.toml [set].{k}"))?);
        }
        game_file_meta = Some(json!({
            "path": gp.display().to_string(),
            "name": gf.name,
            "doc": gf.doc,
            "tick_hz": gf.tick_hz,
            "plugins": gf.plugins,
            "runner": gf.runner,
            "set": Value::Object(set_json),
        }));
        overrides = gf.schedule;
    } else {
        req_plugins = if plugins.is_empty() {
            host.game()
                .plugins
                .iter()
                .map(|p| p.name.to_string())
                .collect()
        } else {
            plugins
        };
    }

    let app = host.app(&req_plugins, resolved_hz)?;
    if target == Some("scene") {
        let world = app.world()?;
        let loaded_scene = match &scene_arg {
            Some(sp) => {
                let sc = load_scene(sp)?;
                if let Err(err) = validate_scene(&sc, &world) {
                    if game_path.is_none()
                        && host.game().plugins.is_empty()
                        && err.code == "E-SCENE"
                        && (err.message.contains("unknown component store")
                            || err.message.contains("unknown resource store"))
                    {
                        return Err(Error::new(
                            err.code,
                            format!(
                                "{}; pass `--game <game.toml>` or run via the game binary to validate against game-registered stores",
                                err.message
                            ),
                        ));
                    }
                    return Err(err);
                }
                Some(sc)
            }
            None => None,
        };
        let mut out = Map::new();
        out.insert("ok".into(), json!(true));
        out.insert("topic".into(), json!("scene"));
        if let Some(gf_meta) = game_file_meta {
            out.insert("game_file".into(), gf_meta);
        }
        if let Value::Object(scene_desc) = describe_scene_json(&world, loaded_scene.as_ref()) {
            for (k, v) in scene_desc {
                out.insert(k, v);
            }
        }
        return Ok(Value::Object(out));
    }

    let schema = app.describe(&overrides)?;
    let linked_plugins: Vec<Value> = host
        .game()
        .plugins
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "doc": p.doc,
                "methods": p.methods.iter().map(|m| json!({ "name": m.name, "params": m.params, "doc": m.doc })).collect::<Vec<_>>(),
                "assertions": p.assertions.iter().map(|a| json!({ "name": a.name, "params": a.params, "doc": a.doc })).collect::<Vec<_>>(),
            })
        })
        .collect();
    let verbs: Vec<Value> = host
        .game()
        .verbs
        .iter()
        .map(|v| json!({ "name": v.name, "usage": v.usage, "doc": v.doc }))
        .collect();

    let mut out = Map::new();
    out.insert("ok".into(), json!(true));
    out.insert(
        "game".into(),
        json!({
            "name": host.game().name,
            "doc": host.game().doc,
            "root": host.game().root,
            "plugins": linked_plugins,
            "verbs": verbs,
        }),
    );
    if let Some(gf_meta) = game_file_meta {
        out.insert("game_file".into(), gf_meta);
    }
    out.insert(
        "commands".into(),
        Value::Array(commands_json(host.game().name)),
    );
    out.insert("verbs".into(), Value::Array(verbs));
    out.insert(
        "invariants".into(),
        Value::Array(
            INVARIANT_KINDS
                .iter()
                .map(|(k, p, d)| json!({ "kind": k, "params": p, "doc": d }))
                .collect(),
        ),
    );
    out.insert(
        "errors".into(),
        Value::Array(
            ERROR_CODES
                .iter()
                .map(|(c, d)| json!({ "code": c, "doc": d }))
                .collect(),
        ),
    );
    out.insert("schema".into(), schema);
    Ok(Value::Object(out))
}

fn maybe_delegate_scenario(
    host: &mut Host<'_>,
    scenario: &LoadedScenario,
    full_args: &[String],
) -> Result<Option<Value>, Error> {
    let missing = host.missing_plugins(&scenario.plugins);
    if missing.is_empty() {
        return Ok(None);
    }
    if let Some((game_toml, runner)) =
        find_runner_for_scenario(&scenario.path, scenario.game_toml.as_deref(), &missing)?
    {
        return host.delegate(&game_toml, &runner, full_args).map(Some);
    }
    let have: Vec<&str> = host.game().plugins.iter().map(|p| p.name).collect();
    Err(scenario_err(format!(
        "{}: requires plugin(s) {missing:?} not linked in `{}` (linked: {have:?}), and no `game.toml` with a `runner` was found",
        scenario.path.display(),
        host.game().name
    )))
}

fn maybe_delegate_scenario_stdio(
    host: &mut Host<'_>,
    scenario: &LoadedScenario,
    full_args: &[String],
) -> Result<Option<bool>, Error> {
    let missing = host.missing_plugins(&scenario.plugins);
    if missing.is_empty() {
        return Ok(None);
    }
    if let Some((game_toml, runner)) =
        find_runner_for_scenario(&scenario.path, scenario.game_toml.as_deref(), &missing)?
    {
        return host
            .delegate_stdio(&game_toml, &runner, full_args)
            .map(Some);
    }
    let have: Vec<&str> = host.game().plugins.iter().map(|p| p.name).collect();
    Err(scenario_err(format!(
        "{}: requires plugin(s) {missing:?} not linked in `{}` (linked: {have:?}), and no `game.toml` with a `runner` was found",
        scenario.path.display(),
        host.game().name
    )))
}

fn is_windows_drive_path(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && matches!(b[2], b'\\' | b'/')
}

fn looks_like_serve_addr_token(tok: &str) -> bool {
    if tok.is_empty() {
        return true;
    }
    if tok.starts_with('-')
        || tok.to_ascii_lowercase().ends_with(".toml")
        || is_windows_drive_path(tok)
    {
        return false;
    }
    tok.parse::<std::net::SocketAddr>().is_ok()
        || tok.parse::<std::net::IpAddr>().is_ok()
        || tok.eq_ignore_ascii_case("localhost")
        || tok.contains(':')
}

fn cmd_run_io(host: &mut Host<'_>, args: &[String]) -> Result<DispatchOutcome, Error> {
    let mut scenario_path: Option<PathBuf> = None;
    let mut opts = RunOpts::default();
    let mut seeds_count: Option<u64> = None;
    let mut serve_addr: Option<String> = None;
    let mut mcp_mode = false;
    let mut after_double_dash = false;
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--seed" => {
                    opts.seed = Some(parse_u64_flag(next_val(args, &mut i, "--seed")?, "--seed")?);
                    i += 1;
                    continue;
                }
                "--seeds" => {
                    let n = parse_u64_flag(next_val(args, &mut i, "--seeds")?, "--seeds")?;
                    if n == 0 {
                        return Err(usage("`--seeds` must be >= 1"));
                    }
                    seeds_count = Some(n);
                    i += 1;
                    continue;
                }
                "--ticks" => {
                    opts.ticks = Some(parse_u64_flag(
                        next_val(args, &mut i, "--ticks")?,
                        "--ticks",
                    )?);
                    i += 1;
                    continue;
                }
                "--set" => {
                    opts.extra_sets
                        .push(parse_set_arg(next_val(args, &mut i, "--set")?, "--set")?);
                    i += 1;
                    continue;
                }
                "--invariant" => {
                    let raw = next_val(args, &mut i, "--invariant")?;
                    opts.extra_invariants.push(Invariant::parse_arg(raw)?);
                    i += 1;
                    continue;
                }
                "--parallel" => {
                    opts.parallel = Some(true);
                    i += 1;
                    continue;
                }
                "--serial" => {
                    opts.parallel = Some(false);
                    i += 1;
                    continue;
                }
                "--print" => {
                    let raw = next_val(args, &mut i, "--print")?;
                    if raw.trim().is_empty() {
                        return Err(usage("`--print` requires at least one path"));
                    }
                    for seg in raw.split(',') {
                        let p = seg.trim();
                        if p.is_empty() {
                            return Err(usage(format!(
                                "`--print` contains an empty path in `{raw}`"
                            )));
                        }
                        opts.print_paths.push(p.to_string());
                    }
                    i += 1;
                    continue;
                }
                "--every" => {
                    let n = parse_u64_flag(next_val(args, &mut i, "--every")?, "--every")?;
                    if n == 0 {
                        return Err(usage("`--every` must be >= 1"));
                    }
                    opts.every = Some(n);
                    i += 1;
                    continue;
                }
                "--events" => {
                    opts.collect_events = true;
                    i += 1;
                    continue;
                }
                "--trace" => {
                    opts.trace_out = Some(PathBuf::from(next_val(args, &mut i, "--trace")?));
                    i += 1;
                    continue;
                }
                "--snapshot" => {
                    opts.snapshot_out = Some(PathBuf::from(next_val(args, &mut i, "--snapshot")?));
                    i += 1;
                    continue;
                }
                "--record" => {
                    opts.record_out = Some(PathBuf::from(next_val(args, &mut i, "--record")?));
                    i += 1;
                    continue;
                }
                "--record-inputs" => {
                    opts.record_inputs_out =
                        Some(PathBuf::from(next_val(args, &mut i, "--record-inputs")?));
                    i += 1;
                    continue;
                }
                "--hash-only" => {
                    opts.hash_only = true;
                    i += 1;
                    continue;
                }
                "--det" => {
                    opts.run_determinism = true;
                    i += 1;
                    continue;
                }
                "--serve" => {
                    if serve_addr.is_some() {
                        return Err(usage("duplicate `--serve` flag for `run`"));
                    }
                    if let Some(next) = args.get(i + 1)
                        && looks_like_serve_addr_token(next)
                    {
                        serve_addr = Some(next.clone());
                        i += 2;
                    } else {
                        serve_addr = Some(DEFAULT_SERVE_ADDR.to_string());
                        i += 1;
                    }
                    continue;
                }
                a if a.starts_with("--serve=") => {
                    if serve_addr.is_some() {
                        return Err(usage("duplicate `--serve` flag for `run`"));
                    }
                    let val = a.strip_prefix("--serve=").unwrap_or("");
                    if val.is_empty() {
                        return Err(usage("`--serve=` requires a loopback address"));
                    }
                    serve_addr = Some(val.to_string());
                    i += 1;
                    continue;
                }
                "--mcp" => {
                    if mcp_mode {
                        return Err(usage("duplicate `--mcp` flag for `run`"));
                    }
                    mcp_mode = true;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `run` (expected `--seed`, `--seeds`, `--ticks`, `--set`, `--invariant`, `--parallel`, `--serial`, `--print`, `--every`, `--events`, `--trace`, `--snapshot`, `--record`, `--record-inputs`, `--hash-only`, `--det`, `--serve`, `--mcp`)"
                    )));
                }
                _ => {}
            }
        }
        if scenario_path.is_some() {
            return Err(usage(format!(
                "`run` accepts one scenario path, got extra `{tok}`"
            )));
        }
        scenario_path = Some(PathBuf::from(tok));
        i += 1;
    }

    if serve_addr.is_some() && mcp_mode {
        return Err(usage("`--serve` and `--mcp` cannot be combined"));
    }
    if let Some(ref addr) = serve_addr {
        validate_loopback_addr(addr)?;
    }
    if serve_addr.is_some() || mcp_mode {
        let mode_flag = if mcp_mode { "--mcp" } else { "--serve" };
        if seeds_count.is_some()
            || opts.ticks.is_some()
            || opts.hash_only
            || opts.run_determinism
            || opts.record_out.is_some()
            || opts.record_inputs_out.is_some()
            || opts.snapshot_out.is_some()
            || opts.trace_out.is_some()
            || opts.collect_events
            || opts.every.is_some()
            || !opts.print_paths.is_empty()
            || !opts.extra_invariants.is_empty()
        {
            return Err(usage(format!(
                "`{mode_flag}` cannot be combined with batch run flags (`--seeds`, `--ticks`, `--hash-only`, `--det`, `--record`, `--record-inputs`, `--snapshot`, `--trace`, `--events`, `--every`, `--print`, `--invariant`)"
            )));
        }
    }

    if opts.every.is_some() && opts.print_paths.is_empty() && opts.trace_out.is_none() {
        return Err(usage(
            "`--every` requires `--print <paths>` or `--trace <path>`",
        ));
    }
    if opts.hash_only && (opts.collect_events || opts.trace_out.is_some() || opts.every.is_some()) {
        return Err(usage(
            "`--hash-only` cannot be combined with `--events`, `--trace`, or `--every`",
        ));
    }
    if let Some(n) = seeds_count
        && n > 1
        && (opts.snapshot_out.is_some()
            || opts.record_out.is_some()
            || opts.record_inputs_out.is_some()
            || opts.trace_out.is_some())
    {
        return Err(usage(
            "`--seeds > 1` cannot be combined with single-file output flags (`--snapshot`, `--record`, `--record-inputs`, `--trace`)",
        ));
    }

    let path = scenario_path.ok_or_else(|| {
        usage("`run` requires a scenario `.toml` path: `scrim run <scenario.toml>`")
    })?;
    let sc = load_scenario(&path)?;

    let mut full_args = vec!["run".to_string()];
    full_args.extend(args.iter().cloned());

    if serve_addr.is_some() || mcp_mode {
        if let Some(ok) = maybe_delegate_scenario_stdio(host, &sc, &full_args)? {
            return Ok(DispatchOutcome::Streamed { ok });
        }
        let seed = opts.seed.unwrap_or(sc.seed);
        let parallel = opts.parallel.unwrap_or(sc.parallel);
        let (app, cfg) = build_app_and_config(host, &sc, seed, parallel, &opts.extra_sets, None)?;
        let schema_json = app.describe(&cfg.overrides)?;
        let tick_hz = app.tick_hz;
        let sim = app.build_with_scene(&cfg, sc.scene.as_ref())?;
        let mut state = ControlState::new(
            sim,
            ControlMeta {
                scenario_path: sc.path.display().to_string(),
                scenario_name: sc.name.clone(),
                tick_hz,
                parallel,
                schema_json,
                snapshot_root: Some(dir_of(&sc.path).to_path_buf()),
            },
        );
        if let Some(addr) = serve_addr {
            serve_tcp(&mut state, &addr)?;
        } else {
            serve_mcp(&mut state)?;
        }
        return Ok(DispatchOutcome::Streamed { ok: true });
    }

    if let Some(delegated) = maybe_delegate_scenario(host, &sc, &full_args)? {
        return Ok(DispatchOutcome::Json(delegated));
    }

    if let Some(n) = seeds_count {
        let start_seed = opts.seed.unwrap_or(sc.seed);
        if start_seed.checked_add(n - 1).is_none() {
            return Err(usage(format!(
                "`--seed {start_seed}` + `--seeds {n}` overflows u64"
            )));
        }
        let mut runs = Vec::with_capacity(usize::try_from(n).unwrap_or(64).min(1024));
        let mut passed: u64 = 0;
        let mut failed: u64 = 0;
        let mut det_failed = false;
        let mut total_wall_ms = 0.0_f64;
        let ticks = opts.ticks.unwrap_or(sc.ticks);
        let mut tick_hz = sc.tick_hz.unwrap_or(60);
        for offset in 0..n {
            let mut one_opts = opts.clone();
            one_opts.seed = Some(start_seed + offset);
            let rep = execute_scenario(host, &sc, &one_opts)?;
            if rep.ok {
                passed += 1;
            } else {
                failed += 1;
                if rep.json.get("code").and_then(Value::as_str) == Some("E-DETERMINISM") {
                    det_failed = true;
                }
            }
            if let Some(hz) = rep.json.get("tick_hz").and_then(Value::as_u64)
                && let Ok(hz_u32) = u32::try_from(hz)
            {
                tick_hz = hz_u32;
            }
            if let Some(ms) = rep.json.get("wall_ms").and_then(Value::as_f64)
                && ms.is_finite()
                && ms >= 0.0
            {
                total_wall_ms += ms;
            }
            runs.push(rep.json);
        }
        let all_ok = failed == 0;
        let total_ticks = ticks.saturating_mul(n);
        let ticks_per_s = if total_ticks > 0 && total_wall_ms > 0.0 {
            let rate = (total_ticks as f64) / (total_wall_ms / 1000.0);
            if rate.is_finite() { rate } else { 0.0 }
        } else {
            0.0
        };
        let mut out = Map::new();
        out.insert("ok".into(), json!(all_ok));
        if !all_ok {
            out.insert(
                "code".into(),
                json!(if det_failed {
                    "E-DETERMINISM"
                } else {
                    "E-INVARIANT"
                }),
            );
        }
        out.insert("scenario".into(), json!(sc.path.display().to_string()));
        out.insert("name".into(), json!(sc.name));
        out.insert("start_seed".into(), json!(start_seed));
        out.insert("seeds".into(), json!(n));
        out.insert("ticks".into(), json!(ticks));
        out.insert("tick_hz".into(), json!(tick_hz));
        out.insert("passed".into(), json!(passed));
        out.insert("failed".into(), json!(failed));
        if !opts.hash_only {
            out.insert("wall_ms".into(), json!(total_wall_ms));
            out.insert("ticks_per_s".into(), json!(ticks_per_s));
        }
        out.insert("runs".into(), Value::Array(runs));
        return Ok(DispatchOutcome::Json(Value::Object(out)));
    }

    let report = execute_scenario(host, &sc, &opts)?;
    Ok(DispatchOutcome::Json(report.json))
}

fn parse_str_kv(raw: &str, flag: &str) -> Result<(String, Value), Error> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(usage(format!("`{flag}` expects `key=value`, got `{raw}`")));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(usage(format!("`{flag}` key must not be empty in `{raw}`")));
    }
    Ok((key.to_string(), Value::String(v.to_string())))
}

fn cmd_ctl(args: &[String]) -> CmdResult {
    let mut addr: Option<String> = None;
    let mut method: Option<String> = None;
    let mut raw_params: Option<String> = None;
    let mut kv_params: Vec<(String, Value)> = Vec::new();
    let mut timeout_ms = DEFAULT_CONTROL_TIMEOUT_MS;
    let mut seen_timeout = false;
    let mut after_double_dash = false;
    let mut i = 0;

    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--params" => {
                    if raw_params.is_some() {
                        return Err(usage("duplicate `--params` flag for `ctl`"));
                    }
                    raw_params = Some(next_val(args, &mut i, "--params")?.to_string());
                    i += 1;
                    continue;
                }
                a if a.starts_with("--params=") => {
                    if raw_params.is_some() {
                        return Err(usage("duplicate `--params` flag for `ctl`"));
                    }
                    raw_params = Some(a.strip_prefix("--params=").unwrap_or("").to_string());
                    i += 1;
                    continue;
                }
                "--param" => {
                    let pair = parse_set_arg(next_val(args, &mut i, "--param")?, "--param")?;
                    kv_params.push(pair);
                    i += 1;
                    continue;
                }
                a if a.starts_with("--param=") => {
                    let pair = parse_set_arg(a.strip_prefix("--param=").unwrap_or(""), "--param")?;
                    kv_params.push(pair);
                    i += 1;
                    continue;
                }
                "--param-str" => {
                    let pair = parse_str_kv(next_val(args, &mut i, "--param-str")?, "--param-str")?;
                    kv_params.push(pair);
                    i += 1;
                    continue;
                }
                a if a.starts_with("--param-str=") => {
                    let pair =
                        parse_str_kv(a.strip_prefix("--param-str=").unwrap_or(""), "--param-str")?;
                    kv_params.push(pair);
                    i += 1;
                    continue;
                }
                "--timeout-ms" => {
                    if seen_timeout {
                        return Err(usage("duplicate `--timeout-ms` flag for `ctl`"));
                    }
                    seen_timeout = true;
                    timeout_ms =
                        parse_u64_flag(next_val(args, &mut i, "--timeout-ms")?, "--timeout-ms")?;
                    i += 1;
                    continue;
                }
                a if a.starts_with("--timeout-ms=") => {
                    if seen_timeout {
                        return Err(usage("duplicate `--timeout-ms` flag for `ctl`"));
                    }
                    seen_timeout = true;
                    timeout_ms = parse_u64_flag(
                        a.strip_prefix("--timeout-ms=").unwrap_or(""),
                        "--timeout-ms",
                    )?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `ctl` (expected `--params`, `--param`, `--param-str`, `--timeout-ms`)"
                    )));
                }
                _ => {}
            }
        }
        if addr.is_none() {
            addr = Some(tok.to_string());
        } else if method.is_none() {
            method = Some(tok.to_string());
        } else {
            return Err(usage(format!(
                "`ctl` expects `<127.0.0.1:PORT> <method>`, got extra `{tok}`"
            )));
        }
        i += 1;
    }

    let addr = addr.ok_or_else(|| {
        usage("`ctl` requires `<127.0.0.1:PORT> <method>`: `scrim ctl 127.0.0.1:9000 status`")
    })?;
    let method = method
        .ok_or_else(|| usage("`ctl` requires `<method>`: `scrim ctl 127.0.0.1:9000 <method>`"))?;

    let mut params_map = match raw_params {
        Some(raw) => {
            let parsed: Value = serde_json::from_str(&raw)
                .map_err(|e| usage(format!("`--params` must be valid JSON object: {e}")))?;
            match canonicalize_json_zeros(parsed) {
                Value::Object(m) => m,
                other => {
                    return Err(usage(format!(
                        "`--params` must be a JSON object, got {other}"
                    )));
                }
            }
        }
        None => Map::new(),
    };
    for (k, v) in kv_params {
        if params_map.contains_key(&k) {
            return Err(usage(format!("duplicate parameter `{k}` in `ctl`")));
        }
        params_map.insert(k, v);
    }

    ctl_call(&addr, &method, Value::Object(params_map), timeout_ms)
}

fn cmd_attach_io(args: &[String]) -> Result<DispatchOutcome, Error> {
    let mut addr: Option<String> = None;
    let mut timeout_ms = DEFAULT_CONTROL_TIMEOUT_MS;
    let mut seen_timeout = false;
    let mut after_double_dash = false;
    let mut i = 0;

    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--timeout-ms" => {
                    if seen_timeout {
                        return Err(usage("duplicate `--timeout-ms` flag for `attach`"));
                    }
                    seen_timeout = true;
                    timeout_ms =
                        parse_u64_flag(next_val(args, &mut i, "--timeout-ms")?, "--timeout-ms")?;
                    i += 1;
                    continue;
                }
                a if a.starts_with("--timeout-ms=") => {
                    if seen_timeout {
                        return Err(usage("duplicate `--timeout-ms` flag for `attach`"));
                    }
                    seen_timeout = true;
                    timeout_ms = parse_u64_flag(
                        a.strip_prefix("--timeout-ms=").unwrap_or(""),
                        "--timeout-ms",
                    )?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `attach` (expected `--timeout-ms`)"
                    )));
                }
                _ => {}
            }
        }
        if addr.is_some() {
            return Err(usage(format!(
                "`attach` expects one `<127.0.0.1:PORT>` address, got extra `{tok}`"
            )));
        }
        addr = Some(tok.to_string());
        i += 1;
    }

    let addr = addr.ok_or_else(|| {
        usage("`attach` requires `<127.0.0.1:PORT>`: `scrim attach 127.0.0.1:9000`")
    })?;
    attach_repl(&addr, timeout_ms)?;
    Ok(DispatchOutcome::Streamed { ok: true })
}

fn cmd_plot(args: &[String]) -> CmdResult {
    let mut rec_path: Option<PathBuf> = None;
    let mut opts = PlotOpts::default();
    let mut seen_width = false;
    let mut seen_height = false;
    let mut after_double_dash = false;
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--fields" => {
                    let raw = next_val(args, &mut i, "--fields")?;
                    if raw.trim().is_empty() {
                        return Err(usage("`--fields` requires at least one channel name"));
                    }
                    for seg in raw.split(',') {
                        let name = seg.trim();
                        if name.is_empty() {
                            return Err(usage(format!(
                                "`--fields` contains an empty channel name in `{raw}`"
                            )));
                        }
                        opts.fields.push(name.to_string());
                    }
                    i += 1;
                    continue;
                }
                "--stats" => {
                    opts.stats = true;
                    i += 1;
                    continue;
                }
                "--png" => {
                    if opts.png_out.is_some() {
                        return Err(usage("duplicate `--png` flag for `plot`"));
                    }
                    let val = next_val(args, &mut i, "--png")?;
                    opts.png_out = Some(PathBuf::from(val));
                    i += 1;
                    continue;
                }
                "--width" => {
                    if seen_width {
                        return Err(usage("duplicate `--width` flag for `plot`"));
                    }
                    seen_width = true;
                    opts.width = parse_u32_flag(next_val(args, &mut i, "--width")?, "--width")?;
                    i += 1;
                    continue;
                }
                "--height" => {
                    if seen_height {
                        return Err(usage("duplicate `--height` flag for `plot`"));
                    }
                    seen_height = true;
                    opts.height = parse_u32_flag(next_val(args, &mut i, "--height")?, "--height")?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `plot` (expected `--fields`, `--stats`, `--png`, `--width`, `--height`)"
                    )));
                }
                _ => {}
            }
        }
        if rec_path.is_some() {
            return Err(usage(format!(
                "`plot` accepts one recording path, got extra `{tok}`"
            )));
        }
        rec_path = Some(PathBuf::from(tok));
        i += 1;
    }

    let path = rec_path.ok_or_else(|| {
        usage("`plot` requires a recording `.rec` path: `scrim plot <record.rec> [--fields a,b] [--stats] [--png out.png]`")
    })?;
    run_plot(&path, &opts)
}

fn collect_scenarios(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), Error> {
    let root_meta =
        std::fs::symlink_metadata(root).map_err(|e| io_err(format!("{}: {e}", root.display())))?;
    if root_meta.file_type().is_symlink() {
        return Err(scenario_err(format!(
            "{}: symlinks are forbidden during scenario discovery",
            root.display()
        )));
    }
    if root_meta.file_type().is_file() {
        out.push(root.to_path_buf());
        return Ok(());
    }
    if !root_meta.file_type().is_dir() {
        return Err(io_err(format!(
            "{}: expected file or directory",
            root.display()
        )));
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(root)
        .map_err(|e| io_err(format!("{}: read dir: {e}", root.display())))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| io_err(format!("{}: read dir entry: {e}", root.display())))?
        .into_iter()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for p in entries {
        let meta =
            std::fs::symlink_metadata(&p).map_err(|e| io_err(format!("{}: {e}", p.display())))?;
        if meta.file_type().is_symlink() {
            return Err(scenario_err(format!(
                "{}: symlinks are forbidden during scenario discovery",
                p.display()
            )));
        }
        let Some(os_name) = p.file_name() else {
            continue;
        };
        let lossy = os_name.to_string_lossy();
        if meta.file_type().is_dir() {
            if os_name == "target"
                || os_name == "scenes"
                || os_name == "prefabs"
                || lossy.starts_with('.')
            {
                continue;
            }
            collect_scenarios(&p, out)?;
        } else if meta.file_type().is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
            && !matches!(
                os_name.to_str(),
                Some(
                    "Cargo.toml"
                        | "game.toml"
                        | "rust-toolchain.toml"
                        | "deny.toml"
                        | "clippy.toml"
                )
            )
        {
            out.push(p);
        }
    }
    Ok(())
}

fn cmd_test(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut seed: Option<u64> = None;
    let mut filter: Option<String> = None;
    let mut run_det = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                seed = Some(parse_u64_flag(next_val(args, &mut i, "--seed")?, "--seed")?);
            }
            "--filter" => {
                filter = Some(next_val(args, &mut i, "--filter")?.to_string());
            }
            "--no-det" => run_det = false,
            flag if flag.starts_with('-') => {
                return Err(usage(format!(
                    "unknown flag `{flag}` for `test` (expected `--seed`, `--filter`, `--no-det`)"
                )));
            }
            pos => paths.push(PathBuf::from(pos)),
        }
        i += 1;
    }

    if paths.is_empty() {
        let default_dir = Path::new(host.game().root).join("scenarios");
        if default_dir.is_dir() {
            paths.push(default_dir);
        } else if Path::new("scenarios").is_dir() {
            paths.push(PathBuf::from("scenarios"));
        } else {
            return Err(scenario_err(
                "no scenario paths given and no `scenarios/` directory found (pass one or more `.toml` paths or directories)",
            ));
        }
    }

    let mut files = Vec::new();
    for p in &paths {
        collect_scenarios(p, &mut files)?;
    }
    files.sort();
    files.dedup();
    if let Some(sub) = &filter {
        files.retain(|p| p.to_string_lossy().contains(sub.as_str()));
    }
    if files.is_empty() {
        return Err(scenario_err(
            "no matching scenario `.toml` files found (refusing vacuous 0-test pass)",
        ));
    }

    let mut results = Vec::with_capacity(files.len());
    let mut passed = 0usize;
    let mut failed = 0usize;
    for file in files {
        let sc = load_scenario(&file)?;
        let missing = host.missing_plugins(&sc.plugins);
        let rep_json = if !missing.is_empty() {
            let file_utf8 = file.to_str().ok_or_else(|| {
                scenario_err(format!(
                    "{}: cannot delegate non-UTF-8 scenario path to external runner",
                    file.display()
                ))
            })?;
            let mut child_args = vec!["run".to_string(), file_utf8.to_string()];
            if let Some(s) = seed {
                child_args.push("--seed".into());
                child_args.push(s.to_string());
            }
            if run_det {
                child_args.push("--det".into());
            }
            match maybe_delegate_scenario(host, &sc, &child_args)? {
                Some(v) => v,
                None => unreachable!("missing was non-empty"),
            }
        } else {
            let opts = RunOpts {
                seed,
                run_determinism: run_det,
                ..RunOpts::default()
            };
            execute_scenario(host, &sc, &opts)?.json
        };

        if rep_json["ok"] == Value::Bool(true) {
            passed += 1;
        } else {
            failed += 1;
        }
        results.push(rep_json);
    }

    let ok = failed == 0;
    let mut out = Map::new();
    out.insert("ok".into(), json!(ok));
    if !ok {
        let code = if results.iter().any(|r| r["code"] == "E-DETERMINISM") {
            "E-DETERMINISM"
        } else {
            "E-INVARIANT"
        };
        out.insert("code".into(), json!(code));
    }
    out.insert("passed".into(), json!(passed));
    out.insert("failed".into(), json!(failed));
    out.insert("total".into(), json!(passed + failed));
    out.insert("results".into(), Value::Array(results));
    let builds = host.runner_builds_json();
    if !builds.is_empty() {
        out.insert("runner_builds".into(), Value::Array(builds));
    }
    Ok(Value::Object(out))
}

struct AppSelection {
    app: App,
    overrides: Overrides,
    sets: BTreeMap<String, Value>,
    scene: Option<ResolvedScene>,
}

fn select_app(
    host: &mut Host<'_>,
    game_path: Option<&Path>,
    plugins: &[String],
    tick_hz: Option<u32>,
    forward_args: &[String],
) -> Result<Result<AppSelection, Value>, Error> {
    let mut req_plugins = Vec::new();
    let mut overrides = Overrides::default();
    let mut sets = BTreeMap::new();
    let mut hz = tick_hz;

    if let Some(gp) = game_path {
        let gf = load_game(gp)?;
        for p in &gf.plugins {
            if !req_plugins.contains(p) {
                req_plugins.push(p.clone());
            }
        }
        for p in plugins {
            if !req_plugins.contains(p) {
                req_plugins.push(p.clone());
            }
        }
        if hz.is_none() {
            hz = gf.tick_hz;
        }
        overrides = gf.schedule;
        for (k, v) in &gf.set {
            sets.insert(k.clone(), toml_to_json(v, &format!("game.toml [set].{k}"))?);
        }
        let missing = host.missing_plugins(&req_plugins);
        if !missing.is_empty()
            && let Some(runner) = gf.runner
        {
            return host.delegate(gp, &runner, forward_args).map(Err);
        }
    } else if !plugins.is_empty() {
        req_plugins = plugins.to_vec();
    } else {
        req_plugins = host
            .game()
            .plugins
            .iter()
            .map(|p| p.name.to_string())
            .collect();
    }

    let app = host.app(&req_plugins, hz)?;
    Ok(Ok(AppSelection {
        app,
        overrides,
        sets,
        scene: None,
    }))
}

fn cmd_replay(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut record_path: Option<PathBuf> = None;
    let mut scenario_path: Option<PathBuf> = None;
    let mut game_path: Option<PathBuf> = None;
    let mut plugins: Vec<String> = Vec::new();
    let mut ticks: Option<u64> = None;
    let mut extra_sets: Vec<(String, Value)> = Vec::new();
    let mut expect_hash: Option<String> = None;
    let mut print_list: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--scenario" => {
                scenario_path = Some(PathBuf::from(next_val(args, &mut i, "--scenario")?));
            }
            "--game" => {
                game_path = Some(PathBuf::from(next_val(args, &mut i, "--game")?));
            }
            "--plugin" => {
                plugins.push(next_val(args, &mut i, "--plugin")?.to_string());
            }
            "--ticks" => {
                ticks = Some(parse_u64_flag(
                    next_val(args, &mut i, "--ticks")?,
                    "--ticks",
                )?);
            }
            "--set" => {
                extra_sets.push(parse_set_arg(next_val(args, &mut i, "--set")?, "--set")?);
            }
            "--expect-hash" => {
                expect_hash = Some(next_val(args, &mut i, "--expect-hash")?.to_string());
            }
            "--print" => {
                let raw = next_val(args, &mut i, "--print")?;
                for seg in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    print_list.push(seg.to_string());
                }
            }
            flag if flag.starts_with('-') => {
                return Err(usage(format!(
                    "unknown flag `{flag}` for `replay` (expected `--scenario`, `--game`, `--plugin`, `--ticks`, `--set`, `--expect-hash`, `--print`)"
                )));
            }
            pos => {
                if record_path.is_some() {
                    return Err(usage(format!(
                        "`replay` accepts one record JSON path, got extra `{pos}`"
                    )));
                }
                record_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    if scenario_path.is_some() && (game_path.is_some() || !plugins.is_empty()) {
        return Err(usage(
            "`replay`: `--scenario` cannot be combined with `--game` or `--plugin` (the scenario already defines its game, plugins, schedule, and `[sim.set]`)",
        ));
    }

    let path = record_path.ok_or_else(|| {
        usage("`replay` requires an input record JSON path: `scrim replay <record.json>`")
    })?;
    let text =
        std::fs::read_to_string(&path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    let record = InputRecord::parse(&text)?;

    let mut forward = vec!["replay".to_string()];
    forward.extend(args.iter().cloned());

    let (sel, scenario_ticks) = if let Some(sc_path) = &scenario_path {
        let sc = load_scenario(sc_path)?;
        if let Some(delegated) = maybe_delegate_scenario(host, &sc, &forward)? {
            return Ok(delegated);
        }
        let app = host.app(&sc.plugins, sc.tick_hz)?;
        let sets: BTreeMap<String, Value> = sc.sets.into_iter().collect();
        (
            AppSelection {
                app,
                overrides: sc.schedule,
                sets,
                scene: sc.scene,
            },
            Some(sc.ticks),
        )
    } else {
        // When `--game` is specified, keep `game.toml`'s configured `tick_hz`
        // (default 120) so `record.check_app` catches any tick-rate mismatch.
        let hz_hint = if game_path.is_some() {
            None
        } else {
            Some(record.tick_hz)
        };
        match select_app(host, game_path.as_deref(), &plugins, hz_hint, &forward)? {
            Ok(sel) => (sel, None),
            Err(delegated) => return Ok(delegated),
        }
    };

    // Validate schema and tick_hz BEFORE building and running startup systems.
    record.check_app(&sel.app)?;

    let target_ticks = match ticks.or(scenario_ticks) {
        Some(t) => t,
        None => record
            .entries
            .iter()
            .map(|e| match e {
                scrim_core::InputEntry::Level(ev) => ev.tick,
                scrim_core::InputEntry::Command(cmd) => cmd.tick,
            })
            .max()
            .map_or(0, |max_t| max_t.saturating_add(1)),
    };

    let mut sets = sel.sets;
    for (k, v) in extra_sets {
        sets.insert(k, v);
    }

    let rec_script = record.script();
    let mut sim = sel.app.build_with_scene(
        &Config {
            seed: record.seed,
            overrides: sel.overrides,
            parallel: false,
            sets: sets.into_iter().collect(),
            inputs: rec_script.inputs,
            commands: rec_script.commands,
        },
        sel.scene.as_ref(),
    )?;
    sim.steps(target_ticks)?;
    let hash = sim.hash()?;
    let matches_expected = expect_hash.as_deref().is_none_or(|want| want == hash);

    let mut out = Map::new();
    out.insert("ok".into(), json!(matches_expected));
    if !matches_expected {
        out.insert("code".into(), json!("E-DETERMINISM"));
    }
    out.insert("record".into(), json!(path.display().to_string()));
    if let Some(sc_path) = &scenario_path {
        out.insert("scenario".into(), json!(sc_path.display().to_string()));
    }
    out.insert("seed".into(), json!(record.seed));
    out.insert("ticks".into(), json!(target_ticks));
    out.insert("tick_hz".into(), json!(sim.tick_hz()));
    out.insert("schema".into(), json!(record.schema));
    out.insert("hash".into(), json!(hash));
    if let Some(want) = expect_hash {
        out.insert("expected_hash".into(), json!(want));
        out.insert("matches_expected".into(), json!(matches_expected));
        if !matches_expected {
            out.insert("sections".into(), json!(sim.section_hashes()?));
            if scenario_path.is_none() {
                out.insert(
                    "hint".into(),
                    json!(
                        "If the original run used a scenario with `[sim] scene`, `[sim.set]`, `[sim.schedule]`, or a specific tick count, pass `--scenario <scenario.toml>` (or matching `--set` / `--ticks` flags)."
                    ),
                );
            }
        }
    }
    if !print_list.is_empty() {
        out.insert("printed".into(), print_paths(&sim, &print_list)?);
    }
    Ok(Value::Object(out))
}

fn is_toml_path(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
}

fn cmd_diff(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut path_a: Option<PathBuf> = None;
    let mut path_b: Option<PathBuf> = None;
    let mut game_path: Option<PathBuf> = None;
    let mut plugins: Vec<String> = Vec::new();
    let mut seed_a: Option<u64> = None;
    let mut seed_b: Option<u64> = None;
    let mut ticks: Option<u64> = None;
    let mut sets_a: Vec<(String, Value)> = Vec::new();
    let mut sets_b: Vec<(String, Value)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--game" => {
                game_path = Some(PathBuf::from(next_val(args, &mut i, "--game")?));
            }
            "--plugin" => {
                plugins.push(next_val(args, &mut i, "--plugin")?.to_string());
            }
            "--seed-a" => {
                seed_a = Some(parse_u64_flag(
                    next_val(args, &mut i, "--seed-a")?,
                    "--seed-a",
                )?);
            }
            "--seed-b" => {
                seed_b = Some(parse_u64_flag(
                    next_val(args, &mut i, "--seed-b")?,
                    "--seed-b",
                )?);
            }
            "--ticks" => {
                ticks = Some(parse_u64_flag(
                    next_val(args, &mut i, "--ticks")?,
                    "--ticks",
                )?);
            }
            "--set-a" => {
                sets_a.push(parse_set_arg(
                    next_val(args, &mut i, "--set-a")?,
                    "--set-a",
                )?);
            }
            "--set-b" => {
                sets_b.push(parse_set_arg(
                    next_val(args, &mut i, "--set-b")?,
                    "--set-b",
                )?);
            }
            flag if flag.starts_with('-') => {
                return Err(usage(format!(
                    "unknown flag `{flag}` for `diff` (expected `--game`, `--plugin`, `--seed-a`, `--seed-b`, `--ticks`, `--set-a`, `--set-b`)"
                )));
            }
            pos => {
                if path_a.is_none() {
                    path_a = Some(PathBuf::from(pos));
                } else if path_b.is_none() {
                    path_b = Some(PathBuf::from(pos));
                } else {
                    return Err(usage(format!(
                        "`diff` takes exactly two paths (`<a> <b>`), got extra `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let (a_path, b_path) = match (path_a, path_b) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            return Err(usage(
                "`diff` requires two scenario `.toml` or snapshot `.bin` paths: `scrim diff <a> <b>`",
            ));
        }
    };

    let (sim_a, sim_b) = if is_toml_path(&a_path) && is_toml_path(&b_path) {
        if game_path.is_some() || !plugins.is_empty() {
            return Err(usage(
                "`diff` on `.toml` scenarios does not accept `--game` or `--plugin` (scenarios declare their own game and plugins)",
            ));
        }
        let sc_a = load_scenario(&a_path)?;
        let sc_b = load_scenario(&b_path)?;

        let mut combined_missing = host.missing_plugins(&sc_a.plugins);
        for p in host.missing_plugins(&sc_b.plugins) {
            if !combined_missing.contains(&p) {
                combined_missing.push(p);
            }
        }
        if !combined_missing.is_empty() {
            let mut forward = vec!["diff".to_string()];
            forward.extend(args.iter().cloned());
            if let Some((gt, r)) = match find_runner_for_scenario(
                &sc_a.path,
                sc_a.game_toml.as_deref(),
                &combined_missing,
            )? {
                Some(found) => Some(found),
                None => find_runner_for_scenario(
                    &sc_b.path,
                    sc_b.game_toml.as_deref(),
                    &combined_missing,
                )?,
            } {
                return host.delegate(&gt, &r, &forward);
            }
            let have: Vec<&str> = host.game().plugins.iter().map(|p| p.name).collect();
            return Err(scenario_err(format!(
                "`diff` requires plugin(s) {combined_missing:?} not linked in `{}` (linked: {have:?}), and no single game runner provides all required plugins",
                host.game().name
            )));
        }

        let (app_a, cfg_a) = build_app_and_config(
            host,
            &sc_a,
            seed_a.unwrap_or(sc_a.seed),
            sc_a.parallel,
            &sets_a,
            None,
        )?;
        let (app_b, cfg_b) = build_app_and_config(
            host,
            &sc_b,
            seed_b.unwrap_or(sc_b.seed),
            sc_b.parallel,
            &sets_b,
            None,
        )?;
        let mut sa = app_a.build_with_scene(&cfg_a, sc_a.scene.as_ref())?;
        let mut sb = app_b.build_with_scene(&cfg_b, sc_b.scene.as_ref())?;
        sa.steps(ticks.unwrap_or(sc_a.ticks))?;
        sb.steps(ticks.unwrap_or(sc_b.ticks))?;
        (sa, sb)
    } else if !is_toml_path(&a_path) && !is_toml_path(&b_path) {
        if ticks.is_some()
            || seed_a.is_some()
            || seed_b.is_some()
            || !sets_a.is_empty()
            || !sets_b.is_empty()
        {
            return Err(usage(
                "`diff` on binary snapshots does not accept `--ticks`, `--seed-a`, `--seed-b`, `--set-a`, or `--set-b`",
            ));
        }
        let bytes_a =
            std::fs::read(&a_path).map_err(|e| io_err(format!("{}: {e}", a_path.display())))?;
        let bytes_b =
            std::fs::read(&b_path).map_err(|e| io_err(format!("{}: {e}", b_path.display())))?;

        let mut forward = vec!["diff".to_string()];
        forward.extend(args.iter().cloned());
        let sel = match select_app(host, game_path.as_deref(), &plugins, None, &forward)? {
            Ok(sel) => sel,
            Err(delegated) => return Ok(delegated),
        };
        let cfg = Config {
            overrides: sel.overrides,
            ..Config::default()
        };
        let mut sa = sel.app.build(&cfg)?;
        let mut sb = sel.app.build(&cfg)?;
        sa.restore(&bytes_a)?;
        sb.restore(&bytes_b)?;
        (sa, sb)
    } else {
        return Err(usage(
            "`diff` compares either two `.toml` scenarios or two binary snapshot files (cannot mix `.toml` and binary)",
        ));
    };

    let hash_a = sim_a.hash()?;
    let hash_b = sim_b.hash()?;
    let diff = sim_a.diff(&sim_b)?;
    let identical = diff.is_none();
    let (first, sections) = match diff {
        Some(d) => (d["first"].clone(), d["sections"].clone()),
        None => (Value::Null, json!([])),
    };
    let first_world_diff = if !identical {
        sim_a.world.first_diff(&sim_b.world)?.and_then(|w| {
            let wj = w.to_json();
            (first.get("path") != wj.get("path")).then_some(wj)
        })
    } else {
        None
    };

    let mut out = Map::new();
    out.insert("ok".into(), json!(identical));
    if !identical {
        out.insert("code".into(), json!("E-DETERMINISM"));
    }
    out.insert("identical".into(), json!(identical));
    out.insert("a".into(), json!(a_path.display().to_string()));
    out.insert("b".into(), json!(b_path.display().to_string()));
    out.insert("hash_a".into(), json!(hash_a));
    out.insert("hash_b".into(), json!(hash_b));
    out.insert("first".into(), first);
    if let Some(wd) = first_world_diff {
        out.insert("first_world_diff".into(), wd);
    }
    out.insert("sections".into(), sections);
    Ok(Value::Object(out))
}

fn parse_fuzz_domain_arg(raw: &str) -> Result<(String, FuzzDomain), Error> {
    let Some((action, spec)) = raw.split_once('=') else {
        return Err(usage(format!(
            "invalid `--domain {raw}` (expected `<action>=int:<min>..<max>` or `<action>=float:<min>..<max>`)"
        )));
    };
    if action.trim().is_empty() || action != action.trim() {
        return Err(usage(format!(
            "invalid `--domain {raw}`: action name must be non-empty without surrounding whitespace"
        )));
    }
    let Some((kind, range)) = spec.split_once(':') else {
        return Err(usage(format!(
            "invalid `--domain {raw}`: missing `:` between kind (`int` or `float`) and `<min>..<max>`"
        )));
    };
    if range.contains("...") {
        return Err(usage(format!(
            "invalid `--domain {raw}`: expected `..` range separator, got `...`"
        )));
    }
    let Some((lo_s, hi_s)) = range.split_once("..") else {
        return Err(usage(format!(
            "invalid `--domain {raw}`: expected `<min>..<max>` range after `{kind}:`"
        )));
    };
    if lo_s.is_empty()
        || hi_s.is_empty()
        || hi_s.contains("..")
        || lo_s != lo_s.trim()
        || hi_s != hi_s.trim()
    {
        return Err(usage(format!(
            "invalid `--domain {raw}`: expected `<min>..<max>` with two bounds separated by a single `..`"
        )));
    }
    let parsed = match kind {
        "int" => {
            let min = lo_s.parse::<i64>().map_err(|_| {
                usage(format!(
                    "invalid `--domain {raw}`: expected signed integer min, got `{lo_s}`"
                ))
            })?;
            let max = hi_s.parse::<i64>().map_err(|_| {
                usage(format!(
                    "invalid `--domain {raw}`: expected signed integer max, got `{hi_s}`"
                ))
            })?;
            FuzzDomain::Int { min, max }
        }
        "float" => {
            let parse_float_bound = |tok: &str, label: &str| -> Result<f64, Error> {
                let (neg, digits) = if let Some(d) = tok.strip_prefix('-') {
                    (true, d)
                } else if let Some(d) = tok.strip_prefix('+') {
                    (false, d)
                } else {
                    (false, tok)
                };
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    let mag = digits.parse::<u128>().map_err(|_| {
                        usage(format!(
                            "invalid `--domain {raw}`: integer {label} `{tok}` cannot be represented losslessly as f64; use a float literal or an exact dyadic integer representable in f64 (e.g. within [-2^53, 2^53])"
                        ))
                    })?;
                    let exact =
                        mag == 0 || (128 - mag.leading_zeros() - mag.trailing_zeros()) <= 53;
                    if !exact {
                        return Err(usage(format!(
                            "invalid `--domain {raw}`: integer {label} `{tok}` cannot be represented losslessly as f64; use a float literal or an exact dyadic integer representable in f64 (e.g. within [-2^53, 2^53])"
                        )));
                    }
                    let f = if mag == 0 {
                        0.0
                    } else if neg {
                        -(mag as f64)
                    } else {
                        mag as f64
                    };
                    return Ok(f);
                }
                tok.parse::<f64>().map_err(|_| {
                    usage(format!(
                        "invalid `--domain {raw}`: expected finite float {label}, got `{tok}`"
                    ))
                })
            };
            let min = parse_float_bound(lo_s, "min")?;
            let max = parse_float_bound(hi_s, "max")?;
            FuzzDomain::Float { min, max }
        }
        other => {
            return Err(usage(format!(
                "invalid `--domain {raw}`: unknown domain kind `{other}` (expected `int` or `float`)"
            )));
        }
    };
    let domain = parsed
        .validated()
        .map_err(|msg| usage(format!("invalid `--domain {raw}`: {msg}")))?;
    Ok((action.to_string(), domain))
}

fn validate_fuzz_domains(
    desc: &Value,
    scenario_path: &Path,
    scenario_domains: Option<&BTreeMap<String, FuzzDomain>>,
    cli_domains: &BTreeMap<String, FuzzDomain>,
) -> Result<BTreeMap<String, FuzzDomain>, Error> {
    let mut action_kinds: BTreeMap<&str, &str> = BTreeMap::new();
    let mut delta_names: Vec<&str> = Vec::new();
    if let Some(actions) = desc["actions"].as_array() {
        for act in actions {
            if let (Some(name), Some(kind)) = (act["name"].as_str(), act["kind"].as_str()) {
                action_kinds.insert(name, kind);
                if kind == "delta" {
                    delta_names.push(name);
                }
            }
        }
    }
    delta_names.sort_unstable();
    let delta_list = if delta_names.is_empty() {
        "none".to_string()
    } else {
        format!("{delta_names:?}")
    };
    let mut command_names: BTreeSet<&str> = BTreeSet::new();
    if let Some(cmds) = desc["commands"].as_array() {
        for cmd in cmds {
            if let Some(name) = cmd["name"].as_str() {
                command_names.insert(name);
            }
        }
    }

    let check_name = |name: &str, origin: &str, mk_err: fn(String) -> Error| -> Result<(), Error> {
        match action_kinds.get(name).copied() {
            Some("delta") => Ok(()),
            Some(kind) => Err(mk_err(format!(
                "{origin}: action `{name}` has kind `{kind}`; fuzz domains only apply to `delta` actions (registered delta actions: {delta_list})"
            ))),
            None if command_names.contains(name) => Err(mk_err(format!(
                "{origin}: `{name}` is a registered command (typed commands already use reflected field ranges), not a `delta` action (registered delta actions: {delta_list})"
            ))),
            None => Err(mk_err(format!(
                "{origin}: unknown action `{name}` (registered delta actions: {delta_list})"
            ))),
        }
    };

    let mut merged = BTreeMap::new();
    if let Some(sc_map) = scenario_domains {
        for (name, domain) in sc_map {
            let origin = format!("{}: [sim.fuzz.domain.{name}]", scenario_path.display());
            check_name(name, &origin, scenario_err)?;
            merged.insert(name.clone(), domain.clone());
        }
    }
    for (name, domain) in cli_domains {
        let origin = format!("`--domain {name}=...`");
        check_name(name, &origin, usage)?;
        merged.insert(name.clone(), domain.clone());
    }
    Ok(merged)
}

fn targets_from_description(
    desc: &Value,
    domains: &BTreeMap<String, FuzzDomain>,
) -> Vec<MonkeyTarget> {
    let mut targets = Vec::new();
    if let Some(actions) = desc["actions"].as_array() {
        for act in actions {
            let Some(name) = act["name"].as_str() else {
                continue;
            };
            if act["kind"].as_str() == Some("delta") {
                match domains.get(name) {
                    Some(FuzzDomain::Int { min, max }) => {
                        targets.push(MonkeyTarget::DeltaInt {
                            action: name.to_string(),
                            lo: *min as i32,
                            hi: *max as i32,
                        });
                    }
                    Some(FuzzDomain::Float { min, max }) => {
                        targets.push(MonkeyTarget::DeltaExact {
                            action: name.to_string(),
                            lo: *min as f32,
                            hi: *max as f32,
                        });
                    }
                    None => {
                        targets.push(MonkeyTarget::Delta {
                            action: name.to_string(),
                            lo: -1.0,
                            hi: 1.0,
                        });
                    }
                }
            } else {
                targets.push(MonkeyTarget::Button(name.to_string()));
                targets.push(MonkeyTarget::Axis {
                    action: name.to_string(),
                    lo: -1.0,
                    hi: 1.0,
                });
            }
        }
    }
    if let Some(cmds) = desc["commands"].as_array() {
        targets.extend(monkey::targets_from_commands(cmds, &BTreeSet::new()));
    }
    targets
}

struct ActionCoverage {
    kind: String,
    domain: Option<FuzzDomain>,
    count: u64,
    min: Option<f32>,
    max: Option<f32>,
}

fn init_action_coverage(
    desc: &Value,
    domains: &BTreeMap<String, FuzzDomain>,
) -> BTreeMap<String, ActionCoverage> {
    let mut map = BTreeMap::new();
    if let Some(actions) = desc["actions"].as_array() {
        for act in actions {
            let Some(name) = act["name"].as_str() else {
                continue;
            };
            let kind = act["kind"].as_str().unwrap_or("level").to_string();
            let domain = if kind == "delta" {
                domains.get(name).cloned()
            } else {
                None
            };
            map.insert(
                name.to_string(),
                ActionCoverage {
                    kind,
                    domain,
                    count: 0,
                    min: None,
                    max: None,
                },
            );
        }
    }
    map
}

fn record_action_coverage(coverage: &mut BTreeMap<String, ActionCoverage>, events: &[MonkeyEvent]) {
    for ev in events {
        let (action, raw_val) = match &ev.act {
            MonkeyAct::Press { action, .. } => (action.as_str(), 1.0_f32),
            MonkeyAct::Set { action, value, .. } => (action.as_str(), *value),
            MonkeyAct::Command { .. } => continue,
        };
        if let Some(entry) = coverage.get_mut(action) {
            let v = if raw_val == 0.0 { 0.0 } else { raw_val };
            entry.count = entry.count.saturating_add(1);
            entry.min = Some(entry.min.map_or(v, |cur| dmath::min(cur, v)));
            entry.max = Some(entry.max.map_or(v, |cur| dmath::max(cur, v)));
        }
    }
}

fn action_summary_json(coverage: &BTreeMap<String, ActionCoverage>) -> Value {
    let mut out = Map::new();
    for (name, entry) in coverage {
        let mut obj = Map::new();
        obj.insert("kind".into(), json!(entry.kind));
        if entry.kind == "delta" {
            let dom_val = match &entry.domain {
                Some(d) => d.to_json(),
                None => json!({ "kind": "default", "min": -1.0, "max": 1.0 }),
            };
            obj.insert("domain".into(), dom_val);
        }
        obj.insert("count".into(), json!(entry.count));
        obj.insert(
            "min".into(),
            entry
                .min
                .map(|v| json!(if v == 0.0 { 0.0 } else { f64::from(v) }))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "max".into(),
            entry
                .max
                .map(|v| json!(if v == 0.0 { 0.0 } else { f64::from(v) }))
                .unwrap_or(Value::Null),
        );
        out.insert(name.clone(), Value::Object(obj));
    }
    Value::Object(out)
}

struct FuzzEnv<'a> {
    app: &'a App,
    scenario: &'a LoadedScenario,
    sets: &'a [(String, Value)],
    extra_invariants: &'a [Invariant],
    ticks: u64,
}

fn eval_fuzz_run(
    env: &FuzzEnv<'_>,
    seed: u64,
    events: &[MonkeyEvent],
    check_zero_samples: bool,
) -> Result<Option<Value>, Error> {
    let script = monkey::expand(events);
    let mut sim = env.app.build_with_scene(
        &Config {
            seed,
            overrides: env.scenario.schedule.clone(),
            parallel: false,
            sets: env.sets.to_vec(),
            inputs: script.inputs,
            commands: script.commands,
        },
        env.scenario.scene.as_ref(),
    )?;
    let mut detectors: Vec<Watching> = env
        .scenario
        .detectors
        .iter()
        .cloned()
        .map(|d| Watching::new(d, &sim))
        .collect::<Result<_, _>>()?;
    let mut invariants: Vec<Checking> = env
        .scenario
        .invariants
        .iter()
        .chain(env.extra_invariants)
        .cloned()
        .map(|inv| Checking::new(inv, &sim))
        .collect::<Result<_, _>>()?;
    if detectors.is_empty() && invariants.is_empty() {
        invariants.push(Checking::new(Invariant::parse_arg("no_nan")?, &sim)?);
    }

    for _ in 0..env.ticks {
        if let Err(e) = sim.step() {
            return Ok(Some(json!({
                "kind": "error",
                "tick": sim.tick(),
                "code": e.code,
                "message": e.message,
            })));
        }
        for d in &mut detectors {
            d.check(&sim)?;
            if d.over_budget() {
                return Ok(Some(json!({
                    "kind": "detector",
                    "tick": sim.tick(),
                    "report": d.report(),
                })));
            }
        }
        for inv in &mut invariants {
            inv.check(&sim)?;
            if inv.over_budget() {
                return Ok(Some(json!({
                    "kind": "invariant",
                    "tick": sim.tick(),
                    "report": inv.report(),
                })));
            }
        }
    }
    if check_zero_samples {
        for d in &detectors {
            if !d.pass() {
                return Ok(Some(json!({
                    "kind": "vacuous_detector",
                    "tick": sim.tick(),
                    "report": d.report(),
                })));
            }
        }
        for inv in &invariants {
            if !inv.pass() {
                return Ok(Some(json!({
                    "kind": "vacuous_invariant",
                    "tick": sim.tick(),
                    "report": inv.report(),
                })));
            }
        }
    }
    Ok(None)
}

fn json_value_to_toml(v: &Value, path: &str) -> Result<toml::Value, Error> {
    match v {
        Value::Null => Err(scenario_err(format!("{path}: TOML cannot encode `null`"))),
        Value::Bool(b) => Ok(toml::Value::Boolean(*b)),
        Value::String(s) => Ok(toml::Value::String(s.clone())),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(toml::Value::Integer(i))
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u)
                    .map(toml::Value::Integer)
                    .map_err(|_| scenario_err(format!("{path}: integer {u} exceeds TOML i64::MAX")))
            } else if let Some(f) = n.as_f64()
                && f.is_finite()
            {
                let clean = if f == 0.0 { 0.0 } else { f };
                Ok(toml::Value::Float(clean))
            } else {
                Err(scenario_err(format!("{path}: non-finite float")))
            }
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                out.push(json_value_to_toml(item, &format!("{path}[{idx}]"))?);
            }
            Ok(toml::Value::Array(out))
        }
        Value::Object(map) => {
            let mut tbl = toml::Table::new();
            for (k, val) in map {
                if val.is_null() {
                    continue;
                }
                tbl.insert(k.clone(), json_value_to_toml(val, &format!("{path}.{k}"))?);
            }
            Ok(toml::Value::Table(tbl))
        }
    }
}

fn overrides_to_toml(ov: &Overrides) -> Option<toml::Table> {
    let mut tbl = toml::Table::new();
    if !ov.disable.is_empty() {
        tbl.insert(
            "disable".into(),
            toml::Value::Array(
                ov.disable
                    .iter()
                    .map(|s| toml::Value::String(s.clone()))
                    .collect(),
            ),
        );
    }
    if !ov.replace.is_empty() {
        let mut rep = toml::Table::new();
        for (k, v) in &ov.replace {
            rep.insert(k.clone(), toml::Value::String(v.clone()));
        }
        tbl.insert("replace".into(), toml::Value::Table(rep));
    }
    if !ov.add.is_empty() {
        let entries: Vec<toml::Value> = ov
            .add
            .iter()
            .map(|e| {
                let mut et = toml::Table::new();
                et.insert("name".into(), toml::Value::String(e.name.clone()));
                if !e.after.is_empty() {
                    et.insert(
                        "after".into(),
                        toml::Value::Array(
                            e.after
                                .iter()
                                .map(|s| toml::Value::String(s.clone()))
                                .collect(),
                        ),
                    );
                }
                if !e.before.is_empty() {
                    et.insert(
                        "before".into(),
                        toml::Value::Array(
                            e.before
                                .iter()
                                .map(|s| toml::Value::String(s.clone()))
                                .collect(),
                        ),
                    );
                }
                if let Some(sub) = e.substeps {
                    et.insert("substeps".into(), toml::Value::Integer(i64::from(sub)));
                }
                toml::Value::Table(et)
            })
            .collect();
        tbl.insert("add".into(), toml::Value::Array(entries));
    }
    if !ov.substeps.is_empty() {
        let mut sub = toml::Table::new();
        for (k, &v) in &ov.substeps {
            sub.insert(k.clone(), toml::Value::Integer(i64::from(v)));
        }
        tbl.insert("substeps".into(), toml::Value::Table(sub));
    }
    if !ov.order.is_empty() {
        let edges: Vec<toml::Value> = ov
            .order
            .iter()
            .map(|edge| {
                let mut et = toml::Table::new();
                et.insert("first".into(), toml::Value::String(edge.first.clone()));
                et.insert("then".into(), toml::Value::String(edge.then.clone()));
                toml::Value::Table(et)
            })
            .collect();
        tbl.insert("order".into(), toml::Value::Array(edges));
    }
    (!tbl.is_empty()).then_some(tbl)
}

fn absolutize_path(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = path.canonicalize() {
        return Some(canon);
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let mut existing = normalized.clone();
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Some(normalized);
        };
        suffix.push(name.to_os_string());
        if !existing.pop() {
            return Some(normalized);
        }
    }
    let mut resolved = existing.canonicalize().unwrap_or(existing);
    for seg in suffix.into_iter().rev() {
        resolved.push(seg);
    }
    Some(resolved)
}

fn portable_game_path(repro_path: &Path, game_toml: &Path) -> String {
    let target = crate::game::strip_verbatim_disk(
        game_toml
            .canonicalize()
            .unwrap_or_else(|_| game_toml.to_path_buf()),
    );
    let Some(base_dir) = absolutize_path(dir_of(repro_path)).map(crate::game::strip_verbatim_disk)
    else {
        return target.display().to_string();
    };
    let base_comps: Vec<Component<'_>> = base_dir.components().collect();
    let target_comps: Vec<Component<'_>> = target.components().collect();
    let common = base_comps
        .iter()
        .zip(&target_comps)
        .take_while(|(a, b)| a == b)
        .count();
    let min_common = if matches!(base_comps.first(), Some(Component::RootDir)) {
        1
    } else {
        2
    };
    if common < min_common {
        return target.display().to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    for _ in common..base_comps.len() {
        parts.push("..".to_string());
    }
    for comp in &target_comps[common..] {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => parts.push("..".to_string()),
            Component::Normal(os) => parts.push(os.to_string_lossy().into_owned()),
            Component::RootDir | Component::Prefix(_) => {
                return target.display().to_string();
            }
        }
    }
    if parts.is_empty() {
        return target.display().to_string();
    }
    parts.join("/")
}

fn format_repro_scenario_toml(
    repro_path: &Path,
    scenario: &LoadedScenario,
    sets: &[(String, Value)],
    seed: u64,
    ticks: u64,
    extra_invariants: &[Invariant],
    events: &[MonkeyEvent],
) -> Result<String, Error> {
    let mut sim_tbl = toml::Table::new();
    if let Some(gp) = &scenario.game_toml {
        let game_ref = portable_game_path(repro_path, gp);
        sim_tbl.insert("game".into(), toml::Value::String(game_ref));
    }
    if let Some(sp) = &scenario.scene_path {
        let scene_ref = portable_game_path(repro_path, sp);
        sim_tbl.insert("scene".into(), toml::Value::String(scene_ref));
    }
    let extra_plugins: Vec<String> = match &scenario.game_file {
        Some(gf) => scenario
            .plugins
            .iter()
            .filter(|p| !gf.plugins.contains(p))
            .cloned()
            .collect(),
        None => scenario.plugins.clone(),
    };
    if !extra_plugins.is_empty() {
        sim_tbl.insert(
            "plugins".into(),
            toml::Value::Array(extra_plugins.into_iter().map(toml::Value::String).collect()),
        );
    }
    sim_tbl.insert(
        "seed".into(),
        toml::Value::Integer(
            i64::try_from(seed)
                .map_err(|_| scenario_err(format!("repro seed {seed} exceeds TOML i64::MAX")))?,
        ),
    );
    sim_tbl.insert(
        "ticks".into(),
        toml::Value::Integer(
            i64::try_from(ticks)
                .map_err(|_| scenario_err(format!("repro ticks {ticks} exceeds TOML i64::MAX")))?,
        ),
    );
    if let Some(hz) = scenario.tick_hz {
        sim_tbl.insert("tick_hz".into(), toml::Value::Integer(i64::from(hz)));
    }
    // When `sim.game` is emitted, write only the scenario-local `[sim.schedule]`
    // so `load_scenario` doesn't duplicate `game.toml`'s `[[schedule.add]]` or
    // `[[schedule.order]]` entries.
    let sched_to_emit = if scenario.game_toml.is_some() {
        &scenario.raw_schedule
    } else {
        &scenario.schedule
    };
    if let Some(sched_tbl) = overrides_to_toml(sched_to_emit) {
        sim_tbl.insert("schedule".into(), toml::Value::Table(sched_tbl));
    }
    if !sets.is_empty() {
        let mut set_tbl = toml::Table::new();
        for (k, v) in sets {
            set_tbl.insert(k.clone(), json_value_to_toml(v, &format!("[sim.set].{k}"))?);
        }
        sim_tbl.insert("set".into(), toml::Value::Table(set_tbl));
    }
    let inputs = monkey::to_toml(events)?;
    sim_tbl.insert("input".into(), toml::Value::Array(inputs));

    if !scenario.detectors.is_empty() {
        let det_vals: Vec<toml::Value> = scenario
            .detectors
            .iter()
            .map(|d| {
                toml::Value::try_from(d)
                    .map_err(|e| scenario_err(format!("serialize detector: {e}")))
            })
            .collect::<Result<_, _>>()?;
        sim_tbl.insert("detector".into(), toml::Value::Array(det_vals));
    }

    let mut invs: Vec<Invariant> = scenario
        .invariants
        .iter()
        .chain(extra_invariants)
        .cloned()
        .collect();
    if scenario.detectors.is_empty() && invs.is_empty() {
        invs.push(Invariant::parse_arg("no_nan")?);
    }
    if !invs.is_empty() {
        let inv_vals: Vec<toml::Value> = invs
            .iter()
            .map(|inv| {
                toml::Value::try_from(inv)
                    .map_err(|e| scenario_err(format!("serialize invariant: {e}")))
            })
            .collect::<Result<_, _>>()?;
        sim_tbl.insert("invariant".into(), toml::Value::Array(inv_vals));
    }

    let mut root = toml::Table::new();
    root.insert(
        "name".into(),
        toml::Value::String(format!("{}_fuzz_repro_seed_{seed}", scenario.name)),
    );
    root.insert("sim".into(), toml::Value::Table(sim_tbl));
    toml::to_string_pretty(&root).map_err(|e| scenario_err(format!("format repro TOML: {e}")))
}

fn cmd_fuzz(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut scenario_path: Option<PathBuf> = None;
    let mut seeds: u64 = 10;
    let mut start_seed: u64 = 0;
    let mut ticks_override: Option<u64> = None;
    let mut rate: f32 = 8.0;
    let mut burst: f32 = 0.15;
    let mut cli_domains: BTreeMap<String, FuzzDomain> = BTreeMap::new();
    let mut extra_sets: Vec<(String, Value)> = Vec::new();
    let mut extra_invariants: Vec<Invariant> = Vec::new();
    let mut do_shrink = true;
    let mut shrink_budget: usize = 300;
    let mut out_repro: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                seeds = parse_u64_flag(next_val(args, &mut i, "--seeds")?, "--seeds")?;
                if seeds == 0 {
                    return Err(usage("`--seeds` must be >= 1"));
                }
            }
            "--start-seed" => {
                start_seed =
                    parse_u64_flag(next_val(args, &mut i, "--start-seed")?, "--start-seed")?;
            }
            "--ticks" => {
                let t = parse_u64_flag(next_val(args, &mut i, "--ticks")?, "--ticks")?;
                if t == 0 {
                    return Err(usage("`--ticks` for `fuzz` must be >= 1"));
                }
                ticks_override = Some(t);
            }
            "--rate" => {
                rate = parse_f32_flag(next_val(args, &mut i, "--rate")?, "--rate")?;
                if rate <= 0.0 {
                    return Err(usage(format!("`--rate` must be > 0, got {rate}")));
                }
            }
            "--burst" => {
                burst = parse_f32_flag(next_val(args, &mut i, "--burst")?, "--burst")?;
                if !(0.0..=1.0).contains(&burst) {
                    return Err(usage(format!(
                        "`--burst` must be in [0.0, 1.0], got {burst}"
                    )));
                }
            }
            "--domain" => {
                let (action, domain) = parse_fuzz_domain_arg(next_val(args, &mut i, "--domain")?)?;
                if cli_domains.insert(action.clone(), domain).is_some() {
                    return Err(usage(format!("duplicate `--domain` for action `{action}`")));
                }
            }
            "--set" => {
                extra_sets.push(parse_set_arg(next_val(args, &mut i, "--set")?, "--set")?);
            }
            "--invariant" => {
                let raw = next_val(args, &mut i, "--invariant")?;
                extra_invariants.push(Invariant::parse_arg(raw)?);
            }
            "--no-shrink" => do_shrink = false,
            "--shrink-budget" => {
                shrink_budget = parse_usize_flag(
                    next_val(args, &mut i, "--shrink-budget")?,
                    "--shrink-budget",
                )?;
            }
            "--out-repro" => {
                out_repro = Some(PathBuf::from(next_val(args, &mut i, "--out-repro")?));
            }
            flag if flag.starts_with('-') => {
                return Err(usage(format!(
                    "unknown flag `{flag}` for `fuzz` (expected `--seeds`, `--start-seed`, `--ticks`, `--rate`, `--burst`, `--domain`, `--set`, `--invariant`, `--no-shrink`, `--shrink-budget`, `--out-repro`)"
                )));
            }
            pos => {
                if scenario_path.is_some() {
                    return Err(usage(format!(
                        "`fuzz` accepts one scenario path, got extra `{pos}`"
                    )));
                }
                scenario_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let path = scenario_path.ok_or_else(|| {
        usage("`fuzz` requires a scenario `.toml` path: `scrim fuzz <scenario.toml>`")
    })?;
    let sc = load_scenario(&path)?;

    let mut forward = vec!["fuzz".to_string()];
    forward.extend(args.iter().cloned());
    if let Some(delegated) = maybe_delegate_scenario(host, &sc, &forward)? {
        return Ok(delegated);
    }

    let ticks = ticks_override.unwrap_or(sc.ticks);
    if ticks == 0 {
        return Err(scenario_err(format!(
            "{}: `fuzz` requires `ticks >= 1` (got 0)",
            sc.path.display()
        )));
    }

    let app = host.app(&sc.plugins, sc.tick_hz)?;
    let desc = app.describe(&sc.schedule)?;
    let effective_domains = validate_fuzz_domains(
        &desc,
        &sc.path,
        sc.fuzz.as_ref().map(|f| &f.domain),
        &cli_domains,
    )?;
    let targets = targets_from_description(&desc, &effective_domains);
    if targets.is_empty() {
        return Err(scenario_err(format!(
            "{}: `fuzz` found 0 registered actions and 0 commands to fuzz (register at least one action or command)",
            sc.path.display()
        )));
    }
    let tick_hz = app.tick_hz;

    let mut set_map: BTreeMap<String, Value> = sc.sets.iter().cloned().collect();
    for (k, v) in extra_sets {
        set_map.insert(k, v);
    }
    let merged_sets: Vec<(String, Value)> = set_map.into_iter().collect();

    // Pre-validate invariants and detectors on a tick-0 simulation before running any fuzz seed!
    {
        let probe = app.build_with_scene(
            &Config {
                seed: start_seed,
                overrides: sc.schedule.clone(),
                parallel: false,
                sets: merged_sets.clone(),
                ..Config::default()
            },
            sc.scene.as_ref(),
        )?;
        for d in &sc.detectors {
            Watching::new(d.clone(), &probe)?;
        }
        for inv in sc.invariants.iter().chain(&extra_invariants) {
            Checking::new(inv.clone(), &probe)?;
        }
    }

    let env = FuzzEnv {
        app: &app,
        scenario: &sc,
        sets: &merged_sets,
        extra_invariants: &extra_invariants,
        ticks,
    };
    let params = MonkeyParams {
        ticks,
        tick_hz,
        rate,
        burst,
    };
    let mut coverage = init_action_coverage(&desc, &effective_domains);

    for offset in 0..seeds {
        let seed = start_seed.wrapping_add(offset);
        let events = monkey::generate(&targets, seed, &params);
        record_action_coverage(&mut coverage, &events);
        if let Some(failure) = eval_fuzz_run(&env, seed, &events, true)? {
            let orig_len = events.len();
            let is_vacuous = matches!(
                failure["kind"].as_str(),
                Some("vacuous_detector" | "vacuous_invariant")
            );
            let shrunk = do_shrink && shrink_budget > 0 && !is_vacuous && !events.is_empty();
            let final_events = if shrunk {
                let mut budget = shrink_budget;
                let mut fails = |cand: &[MonkeyEvent]| -> bool {
                    eval_fuzz_run(&env, seed, cand, false)
                        .ok()
                        .flatten()
                        .is_some()
                };
                let dd = monkey::ddmin(events, &mut budget, &mut fails);
                let short = monkey::shorten_holds(dd, &mut budget, &mut fails);
                if budget > 0 {
                    let packed = monkey::pack(&short);
                    if fails(&packed) { packed } else { short }
                } else {
                    short
                }
            } else {
                events
            };

            let (final_failure, original_failure, shrunk_reproduced) = if shrunk {
                match eval_fuzz_run(&env, seed, &final_events, false)? {
                    Some(shrunk_fail) if shrunk_fail != failure => {
                        (shrunk_fail, Some(failure), true)
                    }
                    Some(shrunk_fail) => (shrunk_fail, None, true),
                    None => (failure, None, false),
                }
            } else {
                (failure, None, true)
            };

            let failure_code = if final_failure["kind"] == "error" {
                final_failure["code"].as_str().unwrap_or("E-INVARIANT")
            } else {
                "E-INVARIANT"
            };

            let mut out = Map::new();
            out.insert("ok".into(), json!(false));
            out.insert("code".into(), json!(failure_code));
            out.insert("scenario".into(), json!(sc.path.display().to_string()));
            out.insert("seeds_tested".into(), json!(offset + 1));
            out.insert("failing_seed".into(), json!(seed));
            out.insert("ticks".into(), json!(ticks));
            out.insert("targets".into(), json!(targets.len()));
            out.insert("action_summary".into(), action_summary_json(&coverage));
            out.insert("original_events".into(), json!(orig_len));
            out.insert("shrunk_events".into(), json!(final_events.len()));
            if !shrunk_reproduced {
                out.insert("shrunk_reproduced".into(), json!(false));
            }
            out.insert("failure".into(), final_failure);
            if let Some(orig) = original_failure {
                out.insert("original_failure".into(), orig);
            }
            match monkey::to_toml(&final_events) {
                Ok(rows) => {
                    let rendered = toml::Value::Array(rows).to_string();
                    out.insert("repro_input_toml".into(), json!(rendered));
                }
                Err(e) => {
                    out.insert(
                        "repro_input_toml_note".into(),
                        json!(format!("TOML export unavailable: {e}")),
                    );
                }
            }
            if let Some(repro_path) = &out_repro {
                match format_repro_scenario_toml(
                    repro_path,
                    &sc,
                    &merged_sets,
                    seed,
                    ticks,
                    &extra_invariants,
                    &final_events,
                ) {
                    Ok(toml_doc) => {
                        replace_file(repro_path, toml_doc.as_bytes())?;
                        out.insert("repro_file".into(), json!(repro_path.display().to_string()));
                    }
                    Err(e) => {
                        out.insert("repro_file_error".into(), json!(e.message));
                    }
                }
            }
            return Ok(Value::Object(out));
        }
    }

    Ok(json!({
        "ok": true,
        "scenario": sc.path.display().to_string(),
        "seeds_tested": seeds,
        "start_seed": start_seed,
        "ticks": ticks,
        "tick_hz": tick_hz,
        "targets": targets.len(),
        "action_summary": action_summary_json(&coverage),
    }))
}

#[cfg(test)]
mod value_flag_tests {
    use super::*;

    #[test]
    fn img_diff_max_contiguous_pixels_is_known_value_flag() {
        assert!(is_known_value_flag("--max-contiguous-pixels"));
    }

    #[test]
    fn fuzz_domain_is_known_value_flag_and_parser_rejects_malformed_specs() {
        assert!(is_known_value_flag("--domain"));
        assert_eq!(
            parse_fuzz_domain_arg("pick=int:1..8").unwrap(),
            ("pick".into(), FuzzDomain::Int { min: 1, max: 8 })
        );
        assert_eq!(
            parse_fuzz_domain_arg("panel::pick=int:1..8").unwrap(),
            ("panel::pick".into(), FuzzDomain::Int { min: 1, max: 8 })
        );
        assert_eq!(
            parse_fuzz_domain_arg("scroll=float:-120.5..120.5").unwrap(),
            (
                "scroll".into(),
                FuzzDomain::Float {
                    min: -120.5,
                    max: 120.5
                }
            )
        );
        assert_eq!(
            parse_fuzz_domain_arg("fine=float:1e-4..2e-4").unwrap(),
            (
                "fine".into(),
                FuzzDomain::Float {
                    min: f64::from(1.0e-4_f32),
                    max: f64::from(2.0e-4_f32),
                }
            )
        );
        assert_eq!(
            parse_fuzz_domain_arg("zero=float:-0.0..-0.0").unwrap(),
            ("zero".into(), FuzzDomain::Float { min: 0.0, max: 0.0 })
        );
        // 1-ULP adjacent f32 bounds are valid because Target::DeltaExact splits them 50/50.
        assert_eq!(
            parse_fuzz_domain_arg("edge=float:1.0..1.0000001192092896").unwrap(),
            (
                "edge".into(),
                FuzzDomain::Float {
                    min: 1.0,
                    max: f64::from(f32::from_bits(1.0_f32.to_bits() + 1)),
                }
            )
        );
        // Exact dyadic powers of two up to 2^127 (and exact -0 / +0 integers) are lossless in f64.
        assert_eq!(
            parse_fuzz_domain_arg(
                "pow=float:-170141183460469231731687303715884105728..170141183460469231731687303715884105728"
            )
            .unwrap(),
            (
                "pow".into(),
                FuzzDomain::Float {
                    min: -((1u128 << 127) as f64),
                    max: (1u128 << 127) as f64,
                }
            )
        );
        assert_eq!(
            parse_fuzz_domain_arg("zero_int=float:-0..+0").unwrap(),
            ("zero_int".into(), FuzzDomain::Float { min: 0.0, max: 0.0 })
        );
        for bad in [
            "pick",
            "=int:1..8",
            " =int:1..8",
            "pick=int",
            "pick=int:1",
            "pick=int:..8",
            "pick=int:1..",
            "pick=int:1...8",
            "pick=int:1..2..3",
            "pick=int:8..1",
            "pick=int:1.0..8.0",
            "pick=int:-16777217..0",
            "pick=int:0..16777217",
            "pick=float:0...1",
            "pick=float:NaN..1",
            "pick=float:-inf..1",
            "pick=float:0..inf",
            "pick=float:1e40..2e40",
            "pick=float:1.0..1.0000000001",
            "pick=float:9007199254740993..9007199254740992",
            "pick=float:9007199254740992..9007199254740993",
            "pick=float:0..170141183460469231731687303715884105727",
            "pick=float:0..170141183460469231731687303715884105729",
            "pick=float:0..300000000000000000000000000000000000000",
            "pick=float:-300000000000000000000000000000000000000..0",
            "pick=float:170141183460469231731687303715884105729..170141183460469231731687303715884105728",
            "pick=float:170141183460469231731687303715884105727..170141183460469231731687303715884105728",
            "pick=float:0..1000000000000000000000000000000000000000",
            "pick=float:+..1",
            "pick=float:-..1",
            "pick=bool:0..1",
            "pick=int: 1..8",
            "pick=int:1..8 ",
            "pick=int:1 ..8",
            "pick=int:1.. 8",
        ] {
            let err = parse_fuzz_domain_arg(bad).expect_err(bad);
            assert_eq!(err.code, "E-USAGE", "bad spec `{bad}`");
        }
    }
}
