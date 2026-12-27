//! Performance benchmarking CLI commands: `scrim perf run | ab | sweep`.
//!
//! Runs fresh deterministic `Sim` instances per sample, measures build and step
//! wall-clock durations separately via [`scrim_core::StopWatch`], delegates
//! missing plugins through [`Host`], and emits structured JSON reports plus
//! optional deterministic SVG/PNG sweep charts. Wall-clock measurements never
//! enter simulation state or canonical hashes.

use crate::errors::{
    io_err, parse_cli_value, replace_file, scenario_err, usage, validate_output_file_arg,
};
use crate::game::{CmdResult, Host, find_runner_for_scenario};
use crate::plot::{
    AXIS_COLOR, BG_COLOR, Canvas, DEFAULT_PLOT_HEIGHT, DEFAULT_PLOT_WIDTH, GRID_COLOR,
    MAX_PLOT_DIM, MAX_PLOT_SERIES, MIN_PLOT_HEIGHT, MIN_PLOT_WIDTH, MUTED_TEXT_COLOR, PALETTE,
    PANE_COLOR, TEXT_COLOR, format_axis_num, nice_step, truncate_label,
};
use crate::scenario::{LoadedScenario, build_app_and_config, load_scenario};
use scrim_core::perf::{
    AbOpts, MAX_AB_BLOCKS, MAX_BOOT_ITERS, MIN_AB_BLOCKS, MIN_BOOT_ITERS, PerfBudget, SampleStats,
    TimingLane, check_budget, compare_ab, compute_stats,
};
use scrim_core::{Error, ResolvedScene, StopWatch, Value, load_scene};
use scrim_math::dmath::{clamp_f64, ln as dmath_ln, max_f64, min_f64};
use serde_json::{Map, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Maximum warmup iterations allowed by `perf run` / `perf ab` / `perf sweep`.
pub const MAX_PERF_WARMUP: usize = 20;
/// Maximum measured iterations allowed by `perf run`.
pub const MAX_PERF_ITERS: usize = 100;
/// Maximum measured iterations per point allowed by `perf sweep`.
pub const MAX_SWEEP_ITERS: usize = 50;
/// Maximum total simulation executions across `perf run` or `perf sweep`.
pub const MAX_PERF_TOTAL_RUNS: usize = 512;
/// Maximum values per `--axis` in `perf sweep`.
pub const MAX_SWEEP_AXIS_LEN: usize = 32;
/// Maximum total grid points in `perf sweep`.
pub const MAX_SWEEP_POINTS: usize = 64;
/// Maximum generated SVG byte size (`16 MiB`).
pub const MAX_SVG_BYTES: usize = 16 * 1024 * 1024;

const DEFAULT_RUN_WARMUP: usize = 2;
const DEFAULT_RUN_ITERS: usize = 9;
const DEFAULT_AB_WARMUP: usize = 2;
const DEFAULT_AB_BLOCKS: usize = 12;
const DEFAULT_SWEEP_WARMUP: usize = 1;
const DEFAULT_SWEEP_ITERS: usize = 5;

/// Dispatches `scrim perf <run|ab|sweep> ...`.
pub fn cmd_perf(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let Some((sub, rest)) = args.split_first() else {
        return Err(usage(
            "`perf` requires a subcommand: `run`, `ab`, or `sweep` (e.g. `scrim perf run <scenario.toml>`)",
        ));
    };
    match sub.as_str() {
        "run" => cmd_perf_run(host, rest),
        "ab" => cmd_perf_ab(host, rest),
        "sweep" => cmd_perf_sweep(host, rest),
        other => Err(usage(format!(
            "unknown `perf` subcommand `{other}`; expected `run`, `ab`, or `sweep`"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Shared parsing & execution helpers
// ---------------------------------------------------------------------------

fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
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

fn parse_non_neg_f64(raw: &str, flag: &str) -> Result<f64, Error> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| usage(format!("`{flag}` expects a finite number, got `{raw}`")))?;
    if !v.is_finite() || v < 0.0 {
        return Err(usage(format!(
            "`{flag}` must be finite and >= 0.0, got `{raw}`"
        )));
    }
    Ok(canon_zero(v))
}

fn parse_lane(raw: &str) -> Result<TimingLane, Error> {
    match raw {
        "advisory" => Ok(TimingLane::Advisory),
        "strict" => Ok(TimingLane::Strict),
        other => Err(usage(format!(
            "`--lane` expects `advisory` or `strict`, got `{other}`"
        ))),
    }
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

fn set_once<T>(slot: &mut Option<T>, val: T, flag: &str, cmd: &str) -> Result<(), Error> {
    if slot.is_some() {
        return Err(usage(format!("duplicate `{flag}` flag for `{cmd}`")));
    }
    *slot = Some(val);
    Ok(())
}

fn env_json(ticks: u64, tick_hz: u32) -> Value {
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    json!({
        "profile": profile,
        "arch": std::env::consts::ARCH,
        "os": std::env::consts::OS,
        "tick_hz": tick_hz,
        "ticks": ticks,
    })
}

fn delegate_if_missing(
    host: &mut Host<'_>,
    scenarios: &[&LoadedScenario],
    sub: &str,
    args: &[String],
) -> Result<Option<Value>, Error> {
    let mut combined_missing: Vec<String> = Vec::new();
    for sc in scenarios {
        for p in host.missing_plugins(&sc.plugins) {
            if !combined_missing.contains(&p) {
                combined_missing.push(p);
            }
        }
    }
    if combined_missing.is_empty() {
        return Ok(None);
    }

    let mut forward = vec!["perf".to_string(), sub.to_string()];
    forward.extend(args.iter().cloned());

    for sc in scenarios {
        if let Some((game_toml, runner)) =
            find_runner_for_scenario(&sc.path, sc.game_toml.as_deref(), &combined_missing)?
        {
            return host.delegate(&game_toml, &runner, &forward).map(Some);
        }
    }

    let have: Vec<&str> = host.game().plugins.iter().map(|p| p.name).collect();
    Err(scenario_err(format!(
        "`perf {sub}` requires plugin(s) {combined_missing:?} not linked in `{}` (linked: {have:?}), and no single `game.toml` runner provides all required plugins",
        host.game().name
    )))
}

struct SingleSample {
    build_ms: f64,
    step_ms: f64,
    ticks_per_s: f64,
    hash: String,
    entities: u64,
    snapshot_bytes: Option<usize>,
    systems: Vec<(String, f64, f64)>,
    write_costs: Vec<Value>,
}

struct SampleConfig<'a> {
    app: &'a scrim_core::App,
    cfg: &'a scrim_core::Config,
    scene: Option<&'a ResolvedScene>,
    ticks: u64,
    measure_snapshot: bool,
}

fn run_single_sample(scfg: &SampleConfig<'_>) -> Result<SingleSample, Error> {
    let t_build = StopWatch::start();
    let mut sim = scfg.app.build_with_scene(scfg.cfg, scfg.scene)?;
    let build_ms = t_build.elapsed_ms();

    let t_step = StopWatch::start();
    sim.steps(scfg.ticks)?;
    let step_ms = t_step.elapsed_ms();

    let ticks_per_s = if scfg.ticks > 0 && step_ms > 0.0 {
        let r = (scfg.ticks as f64) / (step_ms / 1000.0);
        if r.is_finite() { canon_zero(r) } else { 0.0 }
    } else {
        0.0
    };

    let hash = sim.hash()?;
    let entities = sim.world.live_entities() as u64;
    let snapshot_bytes = if scfg.measure_snapshot {
        Some(sim.try_snapshot()?.len())
    } else {
        None
    };

    let mut systems = Vec::new();
    if let Value::Array(rows) = sim.systems() {
        for row in rows {
            let name = row
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mean_ms = row.get("mean_ms").and_then(Value::as_f64).unwrap_or(0.0);
            let p95_ms = row.get("p95_ms").and_then(Value::as_f64).unwrap_or(0.0);
            systems.push((name, mean_ms, p95_ms));
        }
    }

    let write_costs = match sim.write_costs(false)? {
        Value::Array(rows) => rows,
        _ => Vec::new(),
    };

    Ok(SingleSample {
        build_ms,
        step_ms,
        ticks_per_s,
        hash,
        entities,
        snapshot_bytes,
        systems,
        write_costs,
    })
}

struct AggregatedSamples {
    step_stats: SampleStats,
    build_stats: SampleStats,
    tps_stats: SampleStats,
    samples_ms: Vec<f64>,
    hash: String,
    entities: u64,
    snapshot_bytes: Option<usize>,
    systems: Vec<Value>,
    write_costs: Vec<Value>,
}

fn aggregate_samples(samples: &[SingleSample], context: &str) -> Result<AggregatedSamples, Error> {
    let first = samples
        .first()
        .ok_or_else(|| Error::new("E-MATH", format!("{context}: 0 samples collected")))?;
    let hash = first.hash.clone();
    let entities = first.entities;
    let snapshot_bytes = first.snapshot_bytes;

    for (idx, s) in samples.iter().enumerate().skip(1) {
        if s.hash != hash {
            return Err(Error::new(
                "E-DETERMINISM",
                format!(
                    "{context}: non-deterministic hash across repeated samples (sample 0 = {hash}, sample {idx} = {})",
                    s.hash
                ),
            ));
        }
    }

    let step_raw: Vec<f64> = samples.iter().map(|s| s.step_ms).collect();
    let build_raw: Vec<f64> = samples.iter().map(|s| s.build_ms).collect();
    let tps_raw: Vec<f64> = samples.iter().map(|s| s.ticks_per_s).collect();

    let step_stats = compute_stats(&step_raw)?;
    let build_stats = compute_stats(&build_raw)?;
    let tps_stats = compute_stats(&tps_raw)?;

    // Preserve resolved schedule order from sample 0 while aggregating per-system medians & max p95.
    let mut sys_order: Vec<String> = Vec::new();
    let mut sys_means: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut sys_p95s: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for s in samples {
        for (name, mean_ms, p95_ms) in &s.systems {
            if !sys_means.contains_key(name) {
                sys_order.push(name.clone());
            }
            sys_means.entry(name.clone()).or_default().push(*mean_ms);
            sys_p95s.entry(name.clone()).or_default().push(*p95_ms);
        }
    }
    let mut systems = Vec::with_capacity(sys_order.len());
    for name in sys_order {
        let means = sys_means.get(&name).map_or(&[][..], Vec::as_slice);
        let p95s = sys_p95s.get(&name).map_or(&[][..], Vec::as_slice);
        let mean_stat = compute_stats(means)?;
        let p95_stat = compute_stats(p95s)?;
        systems.push(json!({
            "name": name,
            "median_mean_ms": mean_stat.median,
            "median_p95_ms": p95_stat.median,
            "max_p95_ms": p95_stat.max,
        }));
    }

    let write_costs = samples
        .last()
        .map(|s| s.write_costs.clone())
        .unwrap_or_default();

    Ok(AggregatedSamples {
        step_stats,
        build_stats,
        tps_stats,
        samples_ms: step_raw,
        hash,
        entities,
        snapshot_bytes,
        systems,
        write_costs,
    })
}

fn write_json_out(path: &Path, val: &Value) -> Result<(), Error> {
    let mut text = serde_json::to_string_pretty(val)
        .map_err(|e| io_err(format!("{}: format JSON: {e}", path.display())))?;
    text.push('\n');
    replace_file(path, text.as_bytes())
}

// ---------------------------------------------------------------------------
// `scrim perf run`
// ---------------------------------------------------------------------------

fn cmd_perf_run(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut scenario_path: Option<PathBuf> = None;
    let mut scene_override: Option<PathBuf> = None;
    let mut seed: Option<u64> = None;
    let mut ticks: Option<u64> = None;
    let mut warmup: Option<usize> = None;
    let mut iters: Option<usize> = None;
    let mut parallel: Option<bool> = None;
    let mut sets: Vec<(String, Value)> = Vec::new();
    let mut measure_snapshot = false;
    let mut lane: Option<TimingLane> = None;
    let mut budget = PerfBudget::default();
    let mut out_path: Option<PathBuf> = None;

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
                "--scene" => {
                    let v = next_val(args, &mut i, "--scene")?;
                    set_once(&mut scene_override, PathBuf::from(v), "--scene", "perf run")?;
                    i += 1;
                    continue;
                }
                "--seed" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--seed")?, "--seed")?;
                    set_once(&mut seed, v, "--seed", "perf run")?;
                    i += 1;
                    continue;
                }
                "--ticks" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--ticks")?, "--ticks")?;
                    set_once(&mut ticks, v, "--ticks", "perf run")?;
                    i += 1;
                    continue;
                }
                "--warmup" => {
                    let v = parse_usize_flag(next_val(args, &mut i, "--warmup")?, "--warmup")?;
                    set_once(&mut warmup, v, "--warmup", "perf run")?;
                    i += 1;
                    continue;
                }
                "--iters" => {
                    let v = parse_usize_flag(next_val(args, &mut i, "--iters")?, "--iters")?;
                    set_once(&mut iters, v, "--iters", "perf run")?;
                    i += 1;
                    continue;
                }
                "--parallel" => {
                    if parallel == Some(false) {
                        return Err(usage("`perf run`: `--parallel` conflicts with `--serial`"));
                    }
                    parallel = Some(true);
                    i += 1;
                    continue;
                }
                "--serial" => {
                    if parallel == Some(true) {
                        return Err(usage("`perf run`: `--serial` conflicts with `--parallel`"));
                    }
                    parallel = Some(false);
                    i += 1;
                    continue;
                }
                "--set" => {
                    sets.push(parse_set_arg(next_val(args, &mut i, "--set")?, "--set")?);
                    i += 1;
                    continue;
                }
                "--measure-snapshot" => {
                    measure_snapshot = true;
                    i += 1;
                    continue;
                }
                "--lane" => {
                    let v = parse_lane(next_val(args, &mut i, "--lane")?)?;
                    set_once(&mut lane, v, "--lane", "perf run")?;
                    i += 1;
                    continue;
                }
                "--budget-ms" => {
                    let v =
                        parse_non_neg_f64(next_val(args, &mut i, "--budget-ms")?, "--budget-ms")?;
                    set_once(&mut budget.max_median_ms, v, "--budget-ms", "perf run")?;
                    i += 1;
                    continue;
                }
                "--max-p95-ms" => {
                    let v =
                        parse_non_neg_f64(next_val(args, &mut i, "--max-p95-ms")?, "--max-p95-ms")?;
                    set_once(&mut budget.max_p95_ms, v, "--max-p95-ms", "perf run")?;
                    i += 1;
                    continue;
                }
                "--max-p99-ms" => {
                    let v =
                        parse_non_neg_f64(next_val(args, &mut i, "--max-p99-ms")?, "--max-p99-ms")?;
                    set_once(&mut budget.max_p99_ms, v, "--max-p99-ms", "perf run")?;
                    i += 1;
                    continue;
                }
                "--min-ticks-per-s" => {
                    let v = parse_non_neg_f64(
                        next_val(args, &mut i, "--min-ticks-per-s")?,
                        "--min-ticks-per-s",
                    )?;
                    set_once(
                        &mut budget.min_ticks_per_s,
                        v,
                        "--min-ticks-per-s",
                        "perf run",
                    )?;
                    i += 1;
                    continue;
                }
                "--max-entities" => {
                    let v = parse_u64_flag(
                        next_val(args, &mut i, "--max-entities")?,
                        "--max-entities",
                    )?;
                    set_once(&mut budget.max_entities, v, "--max-entities", "perf run")?;
                    i += 1;
                    continue;
                }
                "--max-snapshot-bytes" => {
                    let v = parse_usize_flag(
                        next_val(args, &mut i, "--max-snapshot-bytes")?,
                        "--max-snapshot-bytes",
                    )?;
                    set_once(
                        &mut budget.max_snapshot_bytes,
                        v,
                        "--max-snapshot-bytes",
                        "perf run",
                    )?;
                    i += 1;
                    continue;
                }
                "--out" => {
                    let v = next_val(args, &mut i, "--out")?;
                    set_once(&mut out_path, PathBuf::from(v), "--out", "perf run")?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `perf run` (expected `--scene`, `--seed`, `--ticks`, `--warmup`, `--iters`, `--parallel`, `--serial`, `--set`, `--measure-snapshot`, `--lane`, `--budget-ms`, `--max-p95-ms`, `--max-p99-ms`, `--min-ticks-per-s`, `--max-entities`, `--max-snapshot-bytes`, `--out`)"
                    )));
                }
                _ => {}
            }
        }
        if scenario_path.is_some() {
            return Err(usage(format!(
                "`perf run` accepts one scenario path, got extra `{tok}`"
            )));
        }
        scenario_path = Some(PathBuf::from(tok));
        i += 1;
    }

    let path = scenario_path.ok_or_else(|| {
        usage("`perf run` requires a scenario path: `scrim perf run <scenario.toml>`")
    })?;
    let warmup = warmup.unwrap_or(DEFAULT_RUN_WARMUP);
    let iters = iters.unwrap_or(DEFAULT_RUN_ITERS);
    let lane = lane.unwrap_or(TimingLane::Advisory);

    if warmup > MAX_PERF_WARMUP {
        return Err(usage(format!(
            "`--warmup` must be in 0..={MAX_PERF_WARMUP}, got {warmup}"
        )));
    }
    if !(1..=MAX_PERF_ITERS).contains(&iters) {
        return Err(usage(format!(
            "`--iters` must be in 1..={MAX_PERF_ITERS}, got {iters}"
        )));
    }
    if warmup.saturating_add(iters) > MAX_PERF_TOTAL_RUNS {
        return Err(usage(format!(
            "`warmup + iters` must be <= {MAX_PERF_TOTAL_RUNS}, got {}",
            warmup.saturating_add(iters)
        )));
    }
    if let Some(p) = &out_path {
        validate_output_file_arg(p, "--out")?;
    }

    let mut sc = load_scenario(&path)?;
    if let Some(delegated) = delegate_if_missing(host, &[&sc], "run", args)? {
        return Ok(delegated);
    }

    let effective_scene_path = if let Some(sp) = &scene_override {
        let resolved = load_scene(sp)?;
        sc.scene = Some(resolved);
        sc.scene_path = Some(sp.clone());
        Some(sp.display().to_string())
    } else {
        sc.scene_path.as_ref().map(|p| p.display().to_string())
    };

    let seed = seed.unwrap_or(sc.seed);
    let ticks = ticks.unwrap_or(sc.ticks);
    let parallel = parallel.unwrap_or(sc.parallel);
    let do_snapshot = measure_snapshot || budget.max_snapshot_bytes.is_some();

    let (app, cfg) = build_app_and_config(host, &sc, seed, parallel, &sets, None)?;
    let tick_hz = app.tick_hz;
    let scfg = SampleConfig {
        app: &app,
        cfg: &cfg,
        scene: sc.scene.as_ref(),
        ticks,
        measure_snapshot: do_snapshot,
    };

    for _ in 0..warmup {
        let _ = run_single_sample(&scfg)?;
    }

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        samples.push(run_single_sample(&scfg)?);
    }
    let agg = aggregate_samples(&samples, "perf run")?;

    let budget_report = check_budget(
        &agg.step_stats,
        &agg.tps_stats,
        agg.entities,
        agg.snapshot_bytes,
        &budget,
        lane,
    )?;

    let ms_per_tick_med = if ticks > 0 {
        canon_zero(agg.step_stats.median / (ticks as f64))
    } else {
        0.0
    };
    let ms_per_tick_p95 = if ticks > 0 {
        canon_zero(agg.step_stats.p95 / (ticks as f64))
    } else {
        0.0
    };

    let mut out = Map::new();
    out.insert("ok".into(), json!(budget_report.pass));
    if !budget_report.pass {
        out.insert("code".into(), json!("E-INVARIANT"));
    }
    out.insert("command".into(), json!("perf run"));
    out.insert("scenario".into(), json!(sc.path.display().to_string()));
    out.insert("name".into(), json!(sc.name));
    out.insert(
        "scene".into(),
        effective_scene_path.map_or(Value::Null, Value::String),
    );
    out.insert("seed".into(), json!(seed));
    out.insert("ticks".into(), json!(ticks));
    out.insert("tick_hz".into(), json!(tick_hz));
    out.insert("parallel".into(), json!(parallel));
    out.insert("lane".into(), json!(lane.as_str()));
    out.insert("judged".into(), json!(budget_report.judged));
    out.insert("warmup".into(), json!(warmup));
    out.insert("iters".into(), json!(iters));
    out.insert("hash".into(), json!(agg.hash));
    out.insert("entities".into(), json!(agg.entities));
    if let Some(bytes) = agg.snapshot_bytes {
        out.insert("snapshot_bytes".into(), json!(bytes));
    }
    out.insert("env".into(), env_json(ticks, tick_hz));
    out.insert("step_ms".into(), json!(agg.step_stats));
    out.insert("build_ms".into(), json!(agg.build_stats));
    out.insert("ticks_per_s".into(), json!(agg.tps_stats));
    out.insert(
        "ms_per_tick".into(),
        json!({ "median": ms_per_tick_med, "p95": ms_per_tick_p95 }),
    );
    out.insert("samples_ms".into(), json!(agg.samples_ms));
    out.insert("systems".into(), Value::Array(agg.systems));
    if !agg.write_costs.is_empty() {
        out.insert("write_costs".into(), Value::Array(agg.write_costs));
    }
    out.insert("budget".into(), json!(budget_report));

    let report = Value::Object(out);
    if let Some(p) = &out_path {
        write_json_out(p, &report)?;
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// `scrim perf ab`
// ---------------------------------------------------------------------------

fn cmd_perf_ab(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut path_a: Option<PathBuf> = None;
    let mut path_b: Option<PathBuf> = None;
    let mut scene_a: Option<PathBuf> = None;
    let mut scene_b: Option<PathBuf> = None;
    let mut seed_a: Option<u64> = None;
    let mut seed_b: Option<u64> = None;
    let mut ticks: Option<u64> = None;
    let mut warmup: Option<usize> = None;
    let mut blocks: Option<usize> = None;
    let mut parallel_a: Option<bool> = None;
    let mut parallel_b: Option<bool> = None;
    let mut sets_a: Vec<(String, Value)> = Vec::new();
    let mut sets_b: Vec<(String, Value)> = Vec::new();
    let mut alpha: Option<f64> = None;
    let mut min_effect_pct: Option<f64> = None;
    let mut max_abs_delta_ms: Option<f64> = None;
    let mut max_regress_pct: Option<f64> = None;
    let mut boot_iters: Option<usize> = None;
    let mut stat_seed: Option<u64> = None;
    let mut lane: Option<TimingLane> = None;
    let mut require_same_hash = false;
    let mut measure_snapshot = false;
    let mut out_path: Option<PathBuf> = None;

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
                "--scene-a" => {
                    let v = next_val(args, &mut i, "--scene-a")?;
                    set_once(&mut scene_a, PathBuf::from(v), "--scene-a", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--scene-b" => {
                    let v = next_val(args, &mut i, "--scene-b")?;
                    set_once(&mut scene_b, PathBuf::from(v), "--scene-b", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--seed-a" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--seed-a")?, "--seed-a")?;
                    set_once(&mut seed_a, v, "--seed-a", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--seed-b" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--seed-b")?, "--seed-b")?;
                    set_once(&mut seed_b, v, "--seed-b", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--ticks" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--ticks")?, "--ticks")?;
                    set_once(&mut ticks, v, "--ticks", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--warmup" => {
                    let v = parse_usize_flag(next_val(args, &mut i, "--warmup")?, "--warmup")?;
                    set_once(&mut warmup, v, "--warmup", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--blocks" => {
                    let v = parse_usize_flag(next_val(args, &mut i, "--blocks")?, "--blocks")?;
                    set_once(&mut blocks, v, "--blocks", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--parallel-a" => {
                    if parallel_a == Some(false) {
                        return Err(usage(
                            "`perf ab`: `--parallel-a` conflicts with `--serial-a`",
                        ));
                    }
                    parallel_a = Some(true);
                    i += 1;
                    continue;
                }
                "--serial-a" => {
                    if parallel_a == Some(true) {
                        return Err(usage(
                            "`perf ab`: `--serial-a` conflicts with `--parallel-a`",
                        ));
                    }
                    parallel_a = Some(false);
                    i += 1;
                    continue;
                }
                "--parallel-b" => {
                    if parallel_b == Some(false) {
                        return Err(usage(
                            "`perf ab`: `--parallel-b` conflicts with `--serial-b`",
                        ));
                    }
                    parallel_b = Some(true);
                    i += 1;
                    continue;
                }
                "--serial-b" => {
                    if parallel_b == Some(true) {
                        return Err(usage(
                            "`perf ab`: `--serial-b` conflicts with `--parallel-b`",
                        ));
                    }
                    parallel_b = Some(false);
                    i += 1;
                    continue;
                }
                "--set-a" => {
                    sets_a.push(parse_set_arg(
                        next_val(args, &mut i, "--set-a")?,
                        "--set-a",
                    )?);
                    i += 1;
                    continue;
                }
                "--set-b" => {
                    sets_b.push(parse_set_arg(
                        next_val(args, &mut i, "--set-b")?,
                        "--set-b",
                    )?);
                    i += 1;
                    continue;
                }
                "--alpha" => {
                    let v = parse_non_neg_f64(next_val(args, &mut i, "--alpha")?, "--alpha")?;
                    set_once(&mut alpha, v, "--alpha", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--min-effect-pct" => {
                    let v = parse_non_neg_f64(
                        next_val(args, &mut i, "--min-effect-pct")?,
                        "--min-effect-pct",
                    )?;
                    set_once(&mut min_effect_pct, v, "--min-effect-pct", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--max-abs-delta-ms" => {
                    let v = parse_non_neg_f64(
                        next_val(args, &mut i, "--max-abs-delta-ms")?,
                        "--max-abs-delta-ms",
                    )?;
                    set_once(&mut max_abs_delta_ms, v, "--max-abs-delta-ms", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--max-regress-pct" => {
                    let v = parse_non_neg_f64(
                        next_val(args, &mut i, "--max-regress-pct")?,
                        "--max-regress-pct",
                    )?;
                    set_once(&mut max_regress_pct, v, "--max-regress-pct", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--boot-iters" => {
                    let v =
                        parse_usize_flag(next_val(args, &mut i, "--boot-iters")?, "--boot-iters")?;
                    set_once(&mut boot_iters, v, "--boot-iters", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--stat-seed" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--stat-seed")?, "--stat-seed")?;
                    set_once(&mut stat_seed, v, "--stat-seed", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--lane" => {
                    let v = parse_lane(next_val(args, &mut i, "--lane")?)?;
                    set_once(&mut lane, v, "--lane", "perf ab")?;
                    i += 1;
                    continue;
                }
                "--require-same-hash" => {
                    require_same_hash = true;
                    i += 1;
                    continue;
                }
                "--measure-snapshot" => {
                    measure_snapshot = true;
                    i += 1;
                    continue;
                }
                "--out" => {
                    let v = next_val(args, &mut i, "--out")?;
                    set_once(&mut out_path, PathBuf::from(v), "--out", "perf ab")?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `perf ab` (expected `--scene-a`, `--scene-b`, `--seed-a`, `--seed-b`, `--ticks`, `--warmup`, `--blocks`, `--parallel-a`, `--serial-a`, `--parallel-b`, `--serial-b`, `--set-a`, `--set-b`, `--alpha`, `--min-effect-pct`, `--max-abs-delta-ms`, `--max-regress-pct`, `--boot-iters`, `--stat-seed`, `--lane`, `--require-same-hash`, `--measure-snapshot`, `--out`)"
                    )));
                }
                _ => {}
            }
        }
        if path_a.is_none() {
            path_a = Some(PathBuf::from(tok));
        } else if path_b.is_none() {
            path_b = Some(PathBuf::from(tok));
        } else {
            return Err(usage(format!(
                "`perf ab` accepts one or two scenario paths (`<a.toml> [b.toml]`), got extra `{tok}`"
            )));
        }
        i += 1;
    }

    let a_path = path_a.ok_or_else(|| {
        usage("`perf ab` requires at least one scenario path: `scrim perf ab <a.toml> [b.toml]`")
    })?;
    let b_path = path_b.unwrap_or_else(|| a_path.clone());

    let warmup = warmup.unwrap_or(DEFAULT_AB_WARMUP);
    let blocks = blocks.unwrap_or(DEFAULT_AB_BLOCKS);
    let ab_opts = AbOpts {
        alpha: alpha.unwrap_or(0.05),
        min_effect_pct: min_effect_pct.unwrap_or(5.0),
        max_abs_delta_ms,
        max_regress_pct,
        boot_iters: boot_iters.unwrap_or(2000),
        stat_seed: stat_seed.unwrap_or(0),
        lane: lane.unwrap_or(TimingLane::Advisory),
    };

    if warmup > MAX_PERF_WARMUP {
        return Err(usage(format!(
            "`--warmup` must be in 0..={MAX_PERF_WARMUP}, got {warmup}"
        )));
    }
    if !(MIN_AB_BLOCKS..=MAX_AB_BLOCKS).contains(&blocks) {
        return Err(usage(format!(
            "`--blocks` must be in {MIN_AB_BLOCKS}..={MAX_AB_BLOCKS}, got {blocks}"
        )));
    }
    if ab_opts.alpha <= 0.0 || ab_opts.alpha >= 0.5 {
        return Err(usage(format!(
            "`--alpha` must be in (0.0, 0.5), got {}",
            ab_opts.alpha
        )));
    }
    if !(MIN_BOOT_ITERS..=MAX_BOOT_ITERS).contains(&ab_opts.boot_iters) {
        return Err(usage(format!(
            "`--boot-iters` must be in {MIN_BOOT_ITERS}..={MAX_BOOT_ITERS}, got {}",
            ab_opts.boot_iters
        )));
    }
    if let Some(p) = &out_path {
        validate_output_file_arg(p, "--out")?;
    }

    let mut sc_a = load_scenario(&a_path)?;
    let mut sc_b = load_scenario(&b_path)?;

    if let Some(delegated) = delegate_if_missing(host, &[&sc_a, &sc_b], "ab", args)? {
        return Ok(delegated);
    }

    let scene_a_label = if let Some(sp) = &scene_a {
        sc_a.scene = Some(load_scene(sp)?);
        sc_a.scene_path = Some(sp.clone());
        Some(sp.display().to_string())
    } else {
        sc_a.scene_path.as_ref().map(|p| p.display().to_string())
    };
    let scene_b_label = if let Some(sp) = &scene_b {
        sc_b.scene = Some(load_scene(sp)?);
        sc_b.scene_path = Some(sp.clone());
        Some(sp.display().to_string())
    } else {
        sc_b.scene_path.as_ref().map(|p| p.display().to_string())
    };

    let seed_a = seed_a.unwrap_or(sc_a.seed);
    let seed_b = seed_b.unwrap_or(sc_b.seed);
    let ticks_a = ticks.unwrap_or(sc_a.ticks);
    let ticks_b = ticks.unwrap_or(sc_b.ticks);
    let par_a = parallel_a.unwrap_or(sc_a.parallel);
    let par_b = parallel_b.unwrap_or(sc_b.parallel);

    let (app_a, cfg_a) = build_app_and_config(host, &sc_a, seed_a, par_a, &sets_a, None)?;
    let (app_b, cfg_b) = build_app_and_config(host, &sc_b, seed_b, par_b, &sets_b, None)?;

    let scfg_a = SampleConfig {
        app: &app_a,
        cfg: &cfg_a,
        scene: sc_a.scene.as_ref(),
        ticks: ticks_a,
        measure_snapshot,
    };
    let scfg_b = SampleConfig {
        app: &app_b,
        cfg: &cfg_b,
        scene: sc_b.scene.as_ref(),
        ticks: ticks_b,
        measure_snapshot,
    };

    for w in 0..warmup {
        if w % 2 == 0 {
            let _ = run_single_sample(&scfg_a)?;
            let _ = run_single_sample(&scfg_b)?;
        } else {
            let _ = run_single_sample(&scfg_b)?;
            let _ = run_single_sample(&scfg_a)?;
        }
    }

    let mut samples_a = Vec::with_capacity(blocks);
    let mut samples_b = Vec::with_capacity(blocks);
    let mut order: Vec<&'static str> = Vec::with_capacity(blocks);
    for blk in 0..blocks {
        if blk % 2 == 0 {
            order.push("AB");
            samples_a.push(run_single_sample(&scfg_a)?);
            samples_b.push(run_single_sample(&scfg_b)?);
        } else {
            order.push("BA");
            samples_b.push(run_single_sample(&scfg_b)?);
            samples_a.push(run_single_sample(&scfg_a)?);
        }
    }

    let agg_a = aggregate_samples(&samples_a, "perf ab (A)")?;
    let agg_b = aggregate_samples(&samples_b, "perf ab (B)")?;
    let cmp = compare_ab(&agg_a.samples_ms, &agg_b.samples_ms, &ab_opts)?;

    let hashes_equal = agg_a.hash == agg_b.hash;
    let hash_failed = require_same_hash && !hashes_equal;
    let timing_failed = cmp.is_strict_failure(&ab_opts);
    let ok = !hash_failed && !timing_failed;
    let judged = require_same_hash || ab_opts.lane == TimingLane::Strict;

    let mut cmp_val =
        serde_json::to_value(&cmp).map_err(|e| io_err(format!("serialize A/B comparison: {e}")))?;
    if let Value::Object(m) = &mut cmp_val {
        m.insert("order".into(), json!(order));
    }

    let make_side = |sc: &LoadedScenario,
                     scene_lbl: Option<String>,
                     seed: u64,
                     ticks: u64,
                     tick_hz: u32,
                     parallel: bool,
                     agg: &AggregatedSamples|
     -> Value {
        let mut m = Map::new();
        m.insert("scenario".into(), json!(sc.path.display().to_string()));
        m.insert("name".into(), json!(sc.name));
        m.insert("scene".into(), scene_lbl.map_or(Value::Null, Value::String));
        m.insert("seed".into(), json!(seed));
        m.insert("ticks".into(), json!(ticks));
        m.insert("tick_hz".into(), json!(tick_hz));
        m.insert("parallel".into(), json!(parallel));
        m.insert("hash".into(), json!(agg.hash));
        m.insert("entities".into(), json!(agg.entities));
        if let Some(bytes) = agg.snapshot_bytes {
            m.insert("snapshot_bytes".into(), json!(bytes));
        }
        m.insert("step_ms".into(), json!(agg.step_stats));
        m.insert("build_ms".into(), json!(agg.build_stats));
        m.insert("ticks_per_s".into(), json!(agg.tps_stats));
        m.insert("samples_ms".into(), json!(agg.samples_ms));
        m.insert("systems".into(), Value::Array(agg.systems.clone()));
        if !agg.write_costs.is_empty() {
            m.insert("write_costs".into(), Value::Array(agg.write_costs.clone()));
        }
        Value::Object(m)
    };

    let mut out = Map::new();
    out.insert("ok".into(), json!(ok));
    if hash_failed {
        out.insert("code".into(), json!("E-DETERMINISM"));
    } else if timing_failed {
        out.insert("code".into(), json!("E-INVARIANT"));
    }
    out.insert("command".into(), json!("perf ab"));
    out.insert("lane".into(), json!(ab_opts.lane.as_str()));
    out.insert("judged".into(), json!(judged));
    out.insert("warmup".into(), json!(warmup));
    out.insert("blocks".into(), json!(blocks));
    out.insert("alpha".into(), json!(ab_opts.alpha));
    out.insert("min_effect_pct".into(), json!(ab_opts.min_effect_pct));
    if let Some(v) = ab_opts.max_abs_delta_ms {
        out.insert("max_abs_delta_ms".into(), json!(v));
    }
    if let Some(v) = ab_opts.max_regress_pct {
        out.insert("max_regress_pct".into(), json!(v));
    }
    out.insert("boot_iters".into(), json!(ab_opts.boot_iters));
    out.insert("stat_seed".into(), json!(ab_opts.stat_seed));
    out.insert("hash_a".into(), json!(agg_a.hash));
    out.insert("hash_b".into(), json!(agg_b.hash));
    out.insert("hashes_equal".into(), json!(hashes_equal));
    out.insert("env".into(), env_json(ticks_a, app_a.tick_hz));
    out.insert(
        "a".into(),
        make_side(
            &sc_a,
            scene_a_label,
            seed_a,
            ticks_a,
            app_a.tick_hz,
            par_a,
            &agg_a,
        ),
    );
    out.insert(
        "b".into(),
        make_side(
            &sc_b,
            scene_b_label,
            seed_b,
            ticks_b,
            app_b.tick_hz,
            par_b,
            &agg_b,
        ),
    );
    out.insert("comparison".into(), cmp_val);

    let report = Value::Object(out);
    if let Some(p) = &out_path {
        write_json_out(p, &report)?;
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// `scrim perf sweep` + axis parsing + deterministic SVG/PNG charts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SweepAxis {
    key: String,
    raw_values: Vec<String>,
    kind: AxisKind,
}

#[derive(Clone, Debug)]
enum AxisKind {
    Ticks(Vec<u64>),
    Parallel(Vec<bool>),
    Seed(Vec<u64>),
    Scene(Vec<PathBuf>),
    Reflected(Vec<Value>),
}

/// Quote- and bracket-aware top-level comma splitter for `--axis key=v1,v2,...`.
pub fn split_axis_values(raw: &str) -> Result<Vec<String>, Error> {
    if raw.trim().is_empty() {
        return Err(usage("`--axis` value list must not be empty"));
    }
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut bracket_depth: usize = 0;
    let mut brace_depth: usize = 0;

    for ch in raw.chars() {
        if in_quotes {
            current.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_quotes = true;
                current.push(ch);
            }
            '[' => {
                bracket_depth += 1;
                current.push(ch);
            }
            ']' => {
                if bracket_depth == 0 {
                    return Err(usage(format!("`--axis` has unmatched `]` in `{raw}`")));
                }
                bracket_depth -= 1;
                current.push(ch);
            }
            '{' => {
                brace_depth += 1;
                current.push(ch);
            }
            '}' => {
                if brace_depth == 0 {
                    return Err(usage(format!("`--axis` has unmatched `}}` in `{raw}`")));
                }
                brace_depth -= 1;
                current.push(ch);
            }
            ',' if bracket_depth == 0 && brace_depth == 0 => {
                let trimmed = current.trim();
                if trimmed.is_empty() {
                    return Err(usage(format!(
                        "`--axis` contains an empty entry in `{raw}`"
                    )));
                }
                parts.push(trimmed.to_string());
                current.clear();
            }
            other => current.push(other),
        }
    }

    if in_quotes {
        return Err(usage(format!("`--axis` has unclosed `\"` in `{raw}`")));
    }
    if bracket_depth != 0 {
        return Err(usage(format!("`--axis` has unclosed `[` in `{raw}`")));
    }
    if brace_depth != 0 {
        return Err(usage(format!("`--axis` has unclosed `{{` in `{raw}`")));
    }
    let trimmed = current.trim();
    if trimmed.is_empty() {
        return Err(usage(format!(
            "`--axis` contains a trailing empty entry in `{raw}`"
        )));
    }
    parts.push(trimmed.to_string());

    if parts.len() > MAX_SWEEP_AXIS_LEN {
        return Err(usage(format!(
            "`--axis` accepts at most {MAX_SWEEP_AXIS_LEN} values, got {}",
            parts.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for p in &parts {
        if !seen.insert(p.clone()) {
            return Err(usage(format!(
                "duplicate value `{p}` in `--axis` list `{raw}`"
            )));
        }
    }
    Ok(parts)
}

fn parse_axis_spec(spec: &str) -> Result<SweepAxis, Error> {
    let Some((key_raw, vals_raw)) = spec.split_once('=') else {
        return Err(usage(format!(
            "`--axis` expects `<key>=<v1,v2,...>`, got `{spec}`"
        )));
    };
    let key = key_raw.trim();
    if key.is_empty() {
        return Err(usage(format!(
            "`--axis` key before `=` must not be empty in `{spec}`"
        )));
    }
    let raw_values = split_axis_values(vals_raw)?;
    let kind = match key {
        "ticks" => {
            let mut vals = Vec::with_capacity(raw_values.len());
            for r in &raw_values {
                vals.push(parse_u64_flag(r, "--axis ticks")?);
            }
            AxisKind::Ticks(vals)
        }
        "seed" => {
            let mut vals = Vec::with_capacity(raw_values.len());
            for r in &raw_values {
                vals.push(parse_u64_flag(r, "--axis seed")?);
            }
            AxisKind::Seed(vals)
        }
        "parallel" => {
            let mut vals = Vec::with_capacity(raw_values.len());
            for r in &raw_values {
                match r.as_str() {
                    "true" => vals.push(true),
                    "false" => vals.push(false),
                    other => {
                        return Err(usage(format!(
                            "`--axis parallel` expects `true` or `false`, got `{other}`"
                        )));
                    }
                }
            }
            AxisKind::Parallel(vals)
        }
        "scene" => {
            let mut vals = Vec::with_capacity(raw_values.len());
            for r in &raw_values {
                let unquoted = if r.starts_with('"') && r.ends_with('"') {
                    serde_json::from_str::<String>(r).map_err(|e| {
                        usage(format!(
                            "invalid quoted scene path `{r}` in `--axis scene`: {e}"
                        ))
                    })?
                } else {
                    r.clone()
                };
                if unquoted.is_empty() {
                    return Err(usage("`--axis scene` path must not be empty"));
                }
                vals.push(PathBuf::from(unquoted));
            }
            AxisKind::Scene(vals)
        }
        _ => {
            let mut vals = Vec::with_capacity(raw_values.len());
            for r in &raw_values {
                vals.push(parse_cli_value(r)?);
            }
            AxisKind::Reflected(vals)
        }
    };

    Ok(SweepAxis {
        key: key.to_string(),
        raw_values,
        kind,
    })
}

fn axis_value_json(axis: &SweepAxis, idx: usize) -> Value {
    match &axis.kind {
        AxisKind::Ticks(v) => json!(v[idx]),
        AxisKind::Seed(v) => json!(v[idx]),
        AxisKind::Parallel(v) => json!(v[idx]),
        AxisKind::Scene(v) => json!(v[idx].display().to_string()),
        AxisKind::Reflected(v) => v[idx].clone(),
    }
}

fn axis_value_numeric(axis: &SweepAxis, idx: usize) -> Option<f64> {
    match &axis.kind {
        AxisKind::Ticks(v) => Some(v[idx] as f64),
        AxisKind::Seed(v) => Some(v[idx] as f64),
        AxisKind::Parallel(_) | AxisKind::Scene(_) => None,
        AxisKind::Reflected(v) => v[idx].as_f64().filter(|x| x.is_finite()),
    }
}

/// Computes log-log OLS scaling exponent for a 1D positive numeric sweep using
/// deterministic `scrim_math::dmath::ln` (returns `None` when `< 3` positive
/// points or zero x-variance).
fn compute_scaling_exponent(axis: &SweepAxis, medians_ms: &[f64]) -> Option<f64> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (idx, &y) in medians_ms.iter().enumerate() {
        let x = axis_value_numeric(axis, idx)?;
        if !(x > 0.0 && x.is_finite() && x <= f64::from(f32::MAX)) {
            continue;
        }
        if !(y > 0.0 && y.is_finite() && y <= f64::from(f32::MAX)) {
            continue;
        }
        let lx = f64::from(dmath_ln(x as f32));
        let ly = f64::from(dmath_ln(y as f32));
        if lx.is_finite() && ly.is_finite() {
            xs.push(lx);
            ys.push(ly);
        }
    }
    if xs.len() < 3 {
        return None;
    }
    let nf = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&lx, &ly) in xs.iter().zip(ys.iter()) {
        let dx = lx - mx;
        let dy = ly - my;
        num += dx * dy;
        den += dx * dx;
    }
    if den <= 1e-18 || !num.is_finite() || !den.is_finite() {
        return None;
    }
    let slope = num / den;
    slope.is_finite().then_some(canon_zero(slope))
}

fn escape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

fn hex_rgba(c: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

struct SweepCurve {
    label: String,
    /// `(x_index, median_ms)` pairs along `axis0`.
    points: Vec<(usize, f64)>,
}

/// Renders a pure-Rust deterministic SVG line chart for a 1D or 2D sweep.
pub fn render_sweep_svg(
    title: &str,
    x_label: &str,
    x_ticks: &[String],
    curves: &[(String, Vec<(usize, f64)>)],
    width: u32,
    height: u32,
) -> Result<String, Error> {
    if !(MIN_PLOT_WIDTH..=MAX_PLOT_DIM).contains(&width)
        || !(MIN_PLOT_HEIGHT..=MAX_PLOT_DIM).contains(&height)
    {
        return Err(usage(format!(
            "plot dimensions must be within {MIN_PLOT_WIDTH}..={MAX_PLOT_DIM} x {MIN_PLOT_HEIGHT}..={MAX_PLOT_DIM}, got {width}x{height}"
        )));
    }
    if curves.len() > MAX_PLOT_SERIES {
        return Err(usage(format!(
            "sweep plot supports at most {MAX_PLOT_SERIES} series, got {}",
            curves.len()
        )));
    }

    let left = 72.0_f64;
    let right = 24.0_f64;
    let top = 48.0_f64 + ((curves.len().max(1).div_ceil(4)) as f64) * 16.0;
    let bottom = 52.0_f64;
    let pw = max_f64(f64::from(width) - left - right, 40.0);
    let ph = max_f64(f64::from(height) - top - bottom, 40.0);

    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    for (_, pts) in curves {
        for &(_, y) in pts {
            if y.is_finite() {
                let c = canon_zero(y);
                y_lo = min_f64(y_lo, c);
                y_hi = max_f64(y_hi, c);
            }
        }
    }
    if !y_lo.is_finite() || !y_hi.is_finite() {
        y_lo = 0.0;
        y_hi = 1.0;
    } else {
        y_lo = min_f64(y_lo, 0.0);
        if (y_hi - y_lo).abs() <= 1e-12 {
            y_hi = y_lo + 1.0;
        } else {
            y_hi += (y_hi - y_lo) * 0.08;
        }
    }

    let y_step = nice_step(y_hi - y_lo, 5);
    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{width}\" height=\"{height}\" fill=\"{}\"/>",
        hex_rgba(BG_COLOR)
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"{left:.1}\" y=\"{top:.1}\" width=\"{pw:.1}\" height=\"{ph:.1}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        hex_rgba(PANE_COLOR),
        hex_rgba(AXIS_COLOR)
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{left:.1}\" y=\"24\" fill=\"{}\" font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\">{}</text>",
        hex_rgba(TEXT_COLOR),
        escape_xml(title)
    );

    // Legend
    for (idx, (label, _)) in curves.iter().enumerate() {
        let col = idx % 4;
        let row = idx / 4;
        let lx = left + (col as f64) * (pw / 4.0);
        let ly = 40.0 + (row as f64) * 16.0;
        let color = hex_rgba(PALETTE[idx % PALETTE.len()]);
        let dash = if idx >= PALETTE.len() {
            " stroke-dasharray=\"5,3\""
        } else {
            ""
        };
        let _ = writeln!(
            svg,
            "  <line x1=\"{lx:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{color}\" stroke-width=\"2\"{dash}/>",
            ly - 4.0,
            lx + 14.0,
            ly - 4.0
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{ly:.1}\" fill=\"{}\" font-family=\"monospace\" font-size=\"11\">{}</text>",
            lx + 18.0,
            hex_rgba(TEXT_COLOR),
            escape_xml(&truncate_label(label, 22))
        );
    }

    // Horizontal Y gridlines & labels
    let map_y = |v: f64| -> f64 {
        let t = clamp_f64((v - y_lo) / (y_hi - y_lo), 0.0, 1.0);
        canon_zero(top + ph * (1.0 - t))
    };
    let mut y_tick = (y_lo / y_step).ceil() * y_step;
    let mut guard = 0usize;
    while y_tick <= y_hi + y_step * 1e-6 && guard < 32 {
        let py = map_y(y_tick);
        let _ = writeln!(
            svg,
            "  <line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"{}\" stroke-width=\"1\"/>",
            left + pw,
            hex_rgba(GRID_COLOR)
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{}\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"end\">{}</text>",
            left - 6.0,
            py + 3.0,
            hex_rgba(MUTED_TEXT_COLOR),
            escape_xml(&format_axis_num(y_tick, y_step))
        );
        y_tick += y_step;
        guard += 1;
    }

    // X ticks
    let nx = x_ticks.len().max(1);
    let map_x = |idx: usize| -> f64 {
        if nx <= 1 {
            left + pw * 0.5
        } else {
            left + pw * ((idx as f64) / ((nx - 1) as f64))
        }
    };
    for (idx, lbl) in x_ticks.iter().enumerate() {
        let px = map_x(idx);
        let _ = writeln!(
            svg,
            "  <line x1=\"{px:.1}\" y1=\"{top:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"{}\" stroke-width=\"1\"/>",
            top + ph,
            hex_rgba(GRID_COLOR)
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{px:.1}\" y=\"{:.1}\" fill=\"{}\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"middle\">{}</text>",
            top + ph + 16.0,
            hex_rgba(MUTED_TEXT_COLOR),
            escape_xml(&truncate_label(lbl, 14))
        );
    }
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{}\" font-family=\"monospace\" font-size=\"11\" text-anchor=\"middle\">{}</text>",
        left + pw * 0.5,
        f64::from(height) - 10.0,
        hex_rgba(TEXT_COLOR),
        escape_xml(x_label)
    );

    // Polylines (breaking runs on non-finite values) + markers
    for (c_idx, (_, pts)) in curves.iter().enumerate() {
        let color = hex_rgba(PALETTE[c_idx % PALETTE.len()]);
        let dash = if c_idx >= PALETTE.len() {
            " stroke-dasharray=\"6,3\""
        } else {
            ""
        };
        let mut run: Vec<(f64, f64)> = Vec::new();
        let flush_run = |svg: &mut String, run: &mut Vec<(f64, f64)>| {
            if run.len() >= 2 {
                let coords: Vec<String> = run
                    .iter()
                    .map(|&(px, py)| format!("{:.2},{:.2}", canon_zero(px), canon_zero(py)))
                    .collect();
                let _ = writeln!(
                    svg,
                    "  <polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"{dash} points=\"{}\"/>",
                    coords.join(" ")
                );
            }
            for &(px, py) in run.iter() {
                let _ = writeln!(
                    svg,
                    "  <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"3\" fill=\"{color}\"/>",
                    canon_zero(px),
                    canon_zero(py)
                );
            }
            run.clear();
        };

        for &(xi, y) in pts {
            if y.is_finite() {
                run.push((map_x(xi), map_y(canon_zero(y))));
            } else {
                flush_run(&mut svg, &mut run);
            }
        }
        flush_run(&mut svg, &mut run);

        if svg.len() > MAX_SVG_BYTES {
            return Err(io_err(format!(
                "sweep SVG output exceeded maximum size ({MAX_SVG_BYTES} bytes)"
            )));
        }
    }

    svg.push_str("</svg>\n");
    if svg.len() > MAX_SVG_BYTES {
        return Err(io_err(format!(
            "sweep SVG output exceeded maximum size ({MAX_SVG_BYTES} bytes)"
        )));
    }
    Ok(svg)
}

fn render_sweep_png(
    title: &str,
    x_ticks: &[String],
    curves: &[SweepCurve],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Error> {
    if !(MIN_PLOT_WIDTH..=MAX_PLOT_DIM).contains(&width)
        || !(MIN_PLOT_HEIGHT..=MAX_PLOT_DIM).contains(&height)
    {
        return Err(usage(format!(
            "plot dimensions must be within {MIN_PLOT_WIDTH}..={MAX_PLOT_DIM} x {MIN_PLOT_HEIGHT}..={MAX_PLOT_DIM}, got {width}x{height}"
        )));
    }
    if curves.len() > MAX_PLOT_SERIES {
        return Err(usage(format!(
            "sweep PNG supports at most {MAX_PLOT_SERIES} series, got {}",
            curves.len()
        )));
    }

    let mut canvas = Canvas::new(width, height, BG_COLOR)?;
    let left: i32 = 72;
    let right: i32 = 18;
    let bottom: i32 = 36;
    let legend_rows = curves.len().max(1).div_ceil(4) as i32;
    let top: i32 = 24 + legend_rows * 12;
    let x1 = (width as i32) - right;
    let y1 = (height as i32) - bottom;
    let pw = (x1 - left).max(16);
    let ph = (y1 - top).max(16);

    canvas.fill_rect(left, top, pw, ph, PANE_COLOR);
    canvas.draw_text(left, 6, &truncate_label(title, 60), TEXT_COLOR, 1);

    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    for c in curves {
        for &(_, y) in &c.points {
            if y.is_finite() {
                let cv = canon_zero(y);
                y_lo = min_f64(y_lo, cv);
                y_hi = max_f64(y_hi, cv);
            }
        }
    }
    if !y_lo.is_finite() || !y_hi.is_finite() {
        y_lo = 0.0;
        y_hi = 1.0;
    } else {
        y_lo = min_f64(y_lo, 0.0);
        if (y_hi - y_lo).abs() <= 1e-12 {
            y_hi = y_lo + 1.0;
        } else {
            y_hi += (y_hi - y_lo) * 0.08;
        }
    }

    let y_step = nice_step(y_hi - y_lo, 5);
    let map_y = |v: f64| -> i32 {
        let t = clamp_f64((v - y_lo) / (y_hi - y_lo), 0.0, 1.0);
        top + ((f64::from(ph) * (1.0 - t)).round() as i32)
    };
    let mut y_tick = (y_lo / y_step).ceil() * y_step;
    let mut guard = 0usize;
    while y_tick <= y_hi + y_step * 1e-6 && guard < 32 {
        let py = map_y(y_tick);
        canvas.draw_hline(left, x1, py, GRID_COLOR);
        let lbl = format_axis_num(y_tick, y_step);
        canvas.draw_text(6, py - 3, &truncate_label(&lbl, 10), MUTED_TEXT_COLOR, 1);
        y_tick += y_step;
        guard += 1;
    }

    let nx = x_ticks.len().max(1);
    let map_x = |idx: usize| -> i32 {
        if nx <= 1 {
            left + pw / 2
        } else {
            left + ((f64::from(pw) * ((idx as f64) / ((nx - 1) as f64))).round() as i32)
        }
    };
    for (idx, lbl) in x_ticks.iter().enumerate() {
        let px = map_x(idx);
        canvas.draw_vline(px, top, y1, GRID_COLOR);
        canvas.draw_text(
            (px - 18).max(4),
            y1 + 8,
            &truncate_label(lbl, 8),
            MUTED_TEXT_COLOR,
            1,
        );
    }

    canvas.draw_hline(left, x1, y1, AXIS_COLOR);
    canvas.draw_vline(left, top, y1, AXIS_COLOR);

    for (c_idx, curve) in curves.iter().enumerate() {
        let color = PALETTE[c_idx % PALETTE.len()];
        let dashed = c_idx >= PALETTE.len();
        let col = (c_idx % 4) as i32;
        let row = (c_idx / 4) as i32;
        let lx = left + col * (pw / 4).max(60);
        let ly = 18 + row * 12;
        canvas.draw_hline(lx, lx + 10, ly + 3, color);
        canvas.draw_text(
            lx + 14,
            ly,
            &truncate_label(&curve.label, 14),
            TEXT_COLOR,
            1,
        );

        let mut prev: Option<(i32, i32)> = None;
        for &(xi, y) in &curve.points {
            if !y.is_finite() {
                prev = None;
                continue;
            }
            let px = map_x(xi);
            let py = map_y(canon_zero(y));
            if let Some((px0, py0)) = prev {
                canvas.draw_line(px0, py0, px, py, color, dashed);
            }
            canvas.draw_marker(px, py, color);
            prev = Some((px, py));
        }
    }

    canvas.encode_png()
}

fn cmd_perf_sweep(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut scenario_path: Option<PathBuf> = None;
    let mut axis_specs: Vec<String> = Vec::new();
    let mut scene_override: Option<PathBuf> = None;
    let mut seed: Option<u64> = None;
    let mut ticks: Option<u64> = None;
    let mut warmup: Option<usize> = None;
    let mut iters: Option<usize> = None;
    let mut parallel: Option<bool> = None;
    let mut sets: Vec<(String, Value)> = Vec::new();
    let mut measure_snapshot = false;
    let mut plot_svg: Option<PathBuf> = None;
    let mut plot_png: Option<PathBuf> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut out_path: Option<PathBuf> = None;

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
                "--axis" => {
                    axis_specs.push(next_val(args, &mut i, "--axis")?.to_string());
                    i += 1;
                    continue;
                }
                "--scene" => {
                    let v = next_val(args, &mut i, "--scene")?;
                    set_once(
                        &mut scene_override,
                        PathBuf::from(v),
                        "--scene",
                        "perf sweep",
                    )?;
                    i += 1;
                    continue;
                }
                "--seed" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--seed")?, "--seed")?;
                    set_once(&mut seed, v, "--seed", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--ticks" => {
                    let v = parse_u64_flag(next_val(args, &mut i, "--ticks")?, "--ticks")?;
                    set_once(&mut ticks, v, "--ticks", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--warmup" => {
                    let v = parse_usize_flag(next_val(args, &mut i, "--warmup")?, "--warmup")?;
                    set_once(&mut warmup, v, "--warmup", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--iters" => {
                    let v = parse_usize_flag(next_val(args, &mut i, "--iters")?, "--iters")?;
                    set_once(&mut iters, v, "--iters", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--parallel" => {
                    if parallel == Some(false) {
                        return Err(usage(
                            "`perf sweep`: `--parallel` conflicts with `--serial`",
                        ));
                    }
                    parallel = Some(true);
                    i += 1;
                    continue;
                }
                "--serial" => {
                    if parallel == Some(true) {
                        return Err(usage(
                            "`perf sweep`: `--serial` conflicts with `--parallel`",
                        ));
                    }
                    parallel = Some(false);
                    i += 1;
                    continue;
                }
                "--set" => {
                    sets.push(parse_set_arg(next_val(args, &mut i, "--set")?, "--set")?);
                    i += 1;
                    continue;
                }
                "--measure-snapshot" => {
                    measure_snapshot = true;
                    i += 1;
                    continue;
                }
                "--plot" => {
                    let v = next_val(args, &mut i, "--plot")?;
                    set_once(&mut plot_svg, PathBuf::from(v), "--plot", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--png" => {
                    let v = next_val(args, &mut i, "--png")?;
                    set_once(&mut plot_png, PathBuf::from(v), "--png", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--width" => {
                    let v = parse_u32_flag(next_val(args, &mut i, "--width")?, "--width")?;
                    set_once(&mut width, v, "--width", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--height" => {
                    let v = parse_u32_flag(next_val(args, &mut i, "--height")?, "--height")?;
                    set_once(&mut height, v, "--height", "perf sweep")?;
                    i += 1;
                    continue;
                }
                "--out" => {
                    let v = next_val(args, &mut i, "--out")?;
                    set_once(&mut out_path, PathBuf::from(v), "--out", "perf sweep")?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `perf sweep` (expected `--axis`, `--scene`, `--seed`, `--ticks`, `--warmup`, `--iters`, `--parallel`, `--serial`, `--set`, `--measure-snapshot`, `--plot`, `--png`, `--width`, `--height`, `--out`)"
                    )));
                }
                _ => {}
            }
        }
        if scenario_path.is_some() {
            return Err(usage(format!(
                "`perf sweep` accepts one scenario path, got extra `{tok}`"
            )));
        }
        scenario_path = Some(PathBuf::from(tok));
        i += 1;
    }

    let path = scenario_path.ok_or_else(|| {
        usage("`perf sweep` requires a scenario path: `scrim perf sweep <scenario.toml> --axis k=v1,v2`")
    })?;
    if axis_specs.is_empty() || axis_specs.len() > 2 {
        return Err(usage(format!(
            "`perf sweep` requires 1 or 2 `--axis` flags, got {}",
            axis_specs.len()
        )));
    }

    let mut axes = Vec::with_capacity(axis_specs.len());
    let mut seen_keys = BTreeSet::new();
    for spec in &axis_specs {
        let axis = parse_axis_spec(spec)?;
        if !seen_keys.insert(axis.key.clone()) {
            return Err(usage(format!("duplicate `--axis` key `{}`", axis.key)));
        }
        axes.push(axis);
    }

    let warmup = warmup.unwrap_or(DEFAULT_SWEEP_WARMUP);
    let iters = iters.unwrap_or(DEFAULT_SWEEP_ITERS);
    let width = width.unwrap_or(DEFAULT_PLOT_WIDTH);
    let height = height.unwrap_or(DEFAULT_PLOT_HEIGHT);

    if warmup > MAX_PERF_WARMUP {
        return Err(usage(format!(
            "`--warmup` must be in 0..={MAX_PERF_WARMUP}, got {warmup}"
        )));
    }
    if !(1..=MAX_SWEEP_ITERS).contains(&iters) {
        return Err(usage(format!(
            "`--iters` must be in 1..={MAX_SWEEP_ITERS}, got {iters}"
        )));
    }
    let total_points: usize = axes
        .iter()
        .try_fold(1usize, |acc, ax| acc.checked_mul(ax.raw_values.len()))
        .ok_or_else(|| usage("`perf sweep` grid size overflowed"))?;
    if total_points > MAX_SWEEP_POINTS {
        return Err(usage(format!(
            "`perf sweep` grid has {total_points} points, exceeding maximum {MAX_SWEEP_POINTS}"
        )));
    }
    let total_runs = total_points
        .checked_mul(warmup.saturating_add(iters))
        .ok_or_else(|| usage("`perf sweep` total runs overflowed"))?;
    if total_runs > MAX_PERF_TOTAL_RUNS {
        return Err(usage(format!(
            "`perf sweep` requires {total_runs} total runs (points * (warmup + iters)), exceeding maximum {MAX_PERF_TOTAL_RUNS}"
        )));
    }
    if (plot_svg.is_some() || plot_png.is_some())
        && axes.len() == 2
        && axes[1].raw_values.len() > MAX_PLOT_SERIES
    {
        return Err(usage(format!(
            "`perf sweep` with `--plot`/`--png` supports at most {MAX_PLOT_SERIES} series on axis 2, got {}",
            axes[1].raw_values.len()
        )));
    }
    if !(MIN_PLOT_WIDTH..=MAX_PLOT_DIM).contains(&width) {
        return Err(usage(format!(
            "`--width` must be in {MIN_PLOT_WIDTH}..={MAX_PLOT_DIM}, got {width}"
        )));
    }
    if !(MIN_PLOT_HEIGHT..=MAX_PLOT_DIM).contains(&height) {
        return Err(usage(format!(
            "`--height` must be in {MIN_PLOT_HEIGHT}..={MAX_PLOT_DIM}, got {height}"
        )));
    }
    if let Some(p) = &plot_svg {
        validate_output_file_arg(p, "--plot")?;
    }
    if let Some(p) = &plot_png {
        validate_output_file_arg(p, "--png")?;
    }
    if let Some(p) = &out_path {
        validate_output_file_arg(p, "--out")?;
    }

    let mut sc = load_scenario(&path)?;
    if let Some(delegated) = delegate_if_missing(host, &[&sc], "sweep", args)? {
        return Ok(delegated);
    }

    if let Some(sp) = &scene_override {
        sc.scene = Some(load_scene(sp)?);
        sc.scene_path = Some(sp.clone());
    }

    // Pre-load any `scene` axis files so invalid scenes fail before running points.
    let mut preloaded_scenes: BTreeMap<PathBuf, ResolvedScene> = BTreeMap::new();
    for ax in &axes {
        if let AxisKind::Scene(paths) = &ax.kind {
            for sp in paths {
                if !preloaded_scenes.contains_key(sp) {
                    preloaded_scenes.insert(sp.clone(), load_scene(sp)?);
                }
            }
        }
    }

    let base_seed = seed.unwrap_or(sc.seed);
    let base_ticks = ticks.unwrap_or(sc.ticks);
    let base_parallel = parallel.unwrap_or(sc.parallel);

    let len0 = axes[0].raw_values.len();
    let len1 = if axes.len() == 2 {
        axes[1].raw_values.len()
    } else {
        1
    };

    let mut points_json = Vec::with_capacity(total_points);
    let mut medians_grid: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(len0); len1];
    let mut tick_hz = sc.tick_hz.unwrap_or(120);
    let mut point_idx = 0usize;

    for (i1, grid_row) in medians_grid.iter_mut().enumerate().take(len1) {
        for i0 in 0..len0 {
            let mut pt_seed = base_seed;
            let mut pt_ticks = base_ticks;
            let mut pt_parallel = base_parallel;
            let mut pt_scene: Option<&ResolvedScene> = sc.scene.as_ref();
            let mut pt_sets = sets.clone();
            let mut params_map = Map::new();

            let indices: &[(usize, usize)] = if axes.len() == 2 {
                &[(0, i0), (1, i1)]
            } else {
                &[(0, i0)]
            };
            for &(ax_i, val_i) in indices {
                let ax = &axes[ax_i];
                params_map.insert(ax.key.clone(), axis_value_json(ax, val_i));
                match &ax.kind {
                    AxisKind::Ticks(v) => pt_ticks = v[val_i],
                    AxisKind::Seed(v) => pt_seed = v[val_i],
                    AxisKind::Parallel(v) => pt_parallel = v[val_i],
                    AxisKind::Scene(v) => pt_scene = preloaded_scenes.get(&v[val_i]),
                    AxisKind::Reflected(v) => pt_sets.push((ax.key.clone(), v[val_i].clone())),
                }
            }

            let (app, cfg) = build_app_and_config(host, &sc, pt_seed, pt_parallel, &pt_sets, None)?;
            tick_hz = app.tick_hz;
            let scfg = SampleConfig {
                app: &app,
                cfg: &cfg,
                scene: pt_scene,
                ticks: pt_ticks,
                measure_snapshot,
            };

            for _ in 0..warmup {
                let _ = run_single_sample(&scfg)?;
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                samples.push(run_single_sample(&scfg)?);
            }
            let agg = aggregate_samples(&samples, &format!("perf sweep point {point_idx}"))?;

            let ms_per_tick_med = if pt_ticks > 0 {
                canon_zero(agg.step_stats.median / (pt_ticks as f64))
            } else {
                0.0
            };
            let ms_per_entity_tick_med = if pt_ticks > 0 && agg.entities > 0 {
                canon_zero(agg.step_stats.median / ((pt_ticks as f64) * (agg.entities as f64)))
            } else {
                0.0
            };

            grid_row.push((i0, agg.step_stats.median));

            let mut pt = Map::new();
            pt.insert("index".into(), json!(point_idx));
            pt.insert("params".into(), Value::Object(params_map));
            pt.insert("hash".into(), json!(agg.hash));
            pt.insert("entities".into(), json!(agg.entities));
            if let Some(bytes) = agg.snapshot_bytes {
                pt.insert("snapshot_bytes".into(), json!(bytes));
            }
            pt.insert("step_ms".into(), json!(agg.step_stats));
            pt.insert("build_ms".into(), json!(agg.build_stats));
            pt.insert("ticks_per_s".into(), json!(agg.tps_stats));
            pt.insert("ms_per_tick_median".into(), json!(ms_per_tick_med));
            pt.insert(
                "ms_per_entity_tick_median".into(),
                json!(ms_per_entity_tick_med),
            );
            pt.insert("systems".into(), Value::Array(agg.systems));
            if !agg.write_costs.is_empty() {
                pt.insert("write_costs".into(), Value::Array(agg.write_costs));
            }
            points_json.push(Value::Object(pt));
            point_idx += 1;
        }
    }

    let scaling_exponent = if axes.len() == 1 {
        let meds: Vec<f64> = medians_grid[0].iter().map(|&(_, m)| m).collect();
        compute_scaling_exponent(&axes[0], &meds)
    } else {
        None
    };

    let axes_json: Vec<Value> = axes
        .iter()
        .map(|ax| {
            let vals: Vec<Value> = (0..ax.raw_values.len())
                .map(|idx| axis_value_json(ax, idx))
                .collect();
            json!({ "key": ax.key, "values": vals })
        })
        .collect();

    let mut out = Map::new();
    out.insert("ok".into(), json!(true));
    out.insert("command".into(), json!("perf sweep"));
    out.insert("scenario".into(), json!(sc.path.display().to_string()));
    out.insert("name".into(), json!(sc.name));
    out.insert("axes".into(), Value::Array(axes_json));
    out.insert("env".into(), env_json(base_ticks, tick_hz));
    out.insert(
        "scaling_exponent".into(),
        scaling_exponent.map_or(Value::Null, |v| json!(v)),
    );
    out.insert("points".into(), Value::Array(points_json));

    if plot_svg.is_some() || plot_png.is_some() {
        let title = format!("{} sweep (median step_ms)", sc.name);
        let x_label = axes[0].key.as_str();
        let x_ticks = &axes[0].raw_values;
        let svg_curves: Vec<(String, Vec<(usize, f64)>)> = (0..len1)
            .map(|i1| {
                let lbl = if axes.len() == 2 {
                    format!("{}={}", axes[1].key, axes[1].raw_values[i1])
                } else {
                    "step_ms.median".to_string()
                };
                (lbl, medians_grid[i1].clone())
            })
            .collect();

        if let Some(svg_path) = &plot_svg {
            let svg_text = render_sweep_svg(&title, x_label, x_ticks, &svg_curves, width, height)?;
            replace_file(svg_path, svg_text.as_bytes())?;
            out.insert(
                "plot".into(),
                json!({
                    "path": svg_path.display().to_string(),
                    "bytes": svg_text.len(),
                }),
            );
        }
        if let Some(png_path) = &plot_png {
            let png_curves: Vec<SweepCurve> = svg_curves
                .iter()
                .map(|(label, points)| SweepCurve {
                    label: label.clone(),
                    points: points.clone(),
                })
                .collect();
            let png_bytes = render_sweep_png(&title, x_ticks, &png_curves, width, height)?;
            replace_file(png_path, &png_bytes)?;
            out.insert(
                "png".into(),
                json!({
                    "path": png_path.display().to_string(),
                    "bytes": png_bytes.len(),
                    "width": width,
                    "height": height,
                }),
            );
        }
    }

    let report = Value::Object(out);
    if let Some(p) = &out_path {
        write_json_out(p, &report)?;
    }
    Ok(report)
}
