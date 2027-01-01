//! Agent-first deterministic simulation CLI, zero-global [`Game`] / [`Host`]
//! harness, TOML [`scenario`] runner, structural differ, and auto-shrinking
//! monkey fuzzer.
//!
//! # Zero Globals
//! Every entry point accepts `&Game` or `&mut Host<'_>` explicitly — no
//! process-wide `OnceLock` or thread-local statics — so multiple games and
//! test suites run concurrently in one process without interference.

#![forbid(unsafe_code)]

pub mod commands;
pub mod control;
pub mod errors;
pub mod game;
pub mod metrics;
pub mod perf;
pub mod plot;
pub mod scenario;

pub use commands::{API, COMMANDS, dispatch};
pub use control::{
    CONTROL_METHODS, ControlMeta, ControlState, DEFAULT_CONTROL_TIMEOUT_MS, DEFAULT_SERVE_ADDR,
    DEFAULT_SERVER_IO_TIMEOUT_MS, LineRead, MAX_CONTROL_GET_PATHS, MAX_CONTROL_LINE_BYTES,
    MAX_CONTROL_STEP_TICKS, MAX_CONTROL_TIMEOUT_MS, MAX_SNAPSHOT_HEX_BYTES, MAX_SNAPSHOT_SLOTS,
    MAX_SNAPSHOT_SLOTS_BYTES, MCP_PROTOCOL_VERSIONS, attach_repl, attach_repl_io, ctl_call,
    handle_request, read_bounded_line, serve_mcp, serve_mcp_io, serve_tcp, serve_tcp_on_listener,
    serve_tcp_on_listener_with_timeout, validate_loopback_addr,
};
pub use errors::{
    ERROR_CODES, control_err, parse_cli_value, replace_file, toml_to_json, validate_output_file_arg,
};
pub use game::{
    CmdResult, DELEGATE_DEPTH_ENV, Game, GameFile, Host, Verb, dir_of, find_runner_for_scenario,
    load_game, load_game_if_present,
};
pub use metrics::{
    ArtifactKind, MAX_ARTIFACT_BYTES, MAX_METRICS_LINES, MAX_METRICS_STORE_BYTES, MetricDir,
    cmd_metrics,
};
pub use perf::{
    MAX_PERF_ITERS, MAX_PERF_TOTAL_RUNS, MAX_PERF_WARMUP, MAX_SVG_BYTES, MAX_SWEEP_AXIS_LEN,
    MAX_SWEEP_ITERS, MAX_SWEEP_POINTS, cmd_perf, render_sweep_svg, split_axis_values,
};
pub use plot::{
    DEFAULT_PLOT_HEIGHT, DEFAULT_PLOT_WIDTH, MAX_PLOT_DIM, MAX_PLOT_SERIES, MAX_RECORD_FILE_BYTES,
    MIN_PLOT_HEIGHT, MIN_PLOT_WIDTH, PlotOpts, PlotPngSummary, load_recording_file,
    render_plot_png, run_plot, select_fields,
};
pub use scenario::{
    AssertSpec, DeterminismSpec, EXACT_F32_INT_LIMIT, FuzzDomain, FuzzSpec, LoadedScenario,
    MAX_COLLECTED_EVENTS, MAX_TRACE_BYTES, RunOpts, ScenarioFile, ScenarioReport, SimSpec,
    build_app_and_config, execute_scenario, load_scenario, print_paths, scenario_sim,
};
pub use scrim_core;
pub use scrim_math;

use commands::{DispatchOutcome, dispatch_io};
use scrim_core::Value;
use std::process::ExitCode;

/// Executes `args` (excluding `argv[0]`) against `game` in-process, returning
/// structured JSON or a prescriptive [`scrim_core::Error`].
///
/// Never touches process globals and never calls `std::process::exit`.
pub fn exec(game: &Game, args: &[String]) -> CmdResult {
    let mut host = Host::new(game);
    exec_with(&mut host, args)
}

/// Executes `args` (excluding `argv[0]`) against an existing [`Host`], reusing
/// its per-host runner build cache across multiple invocations.
pub fn exec_with(host: &mut Host<'_>, args: &[String]) -> CmdResult {
    dispatch(host, args)
}

/// Standard `main()` entry point for any binary built on `scrim`.
///
/// Prints canonical pretty JSON to stdout on normal commands (returning
/// `ExitCode::FAILURE` when `"ok": false` — e.g. failed invariants, tests, or
/// fuzzing), emits **zero** trailing stdout on streaming control sessions
/// (`run --serve`, `run --mcp`, `attach`), and prints
/// `{"ok": false, "code": ..., "error": ...}` to stderr on usage/IO/schema/control errors.
pub fn run(game: &Game) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut host = Host::new(game);
    match dispatch_io(&mut host, &args) {
        Ok(DispatchOutcome::Streamed { ok }) => {
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Ok(DispatchOutcome::Json(val)) => {
            let ok = val.get("ok") != Some(&Value::Bool(false));
            match serde_json::to_string_pretty(&val) {
                Ok(text) => println!("{text}"),
                Err(e) => {
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "ok": false,
                            "code": "E-IO",
                            "error": format!("failed to format JSON output: {e}"),
                        })
                    );
                    return ExitCode::FAILURE;
                }
            }
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!(
                "{}",
                serde_json::json!({
                    "ok": false,
                    "code": e.code,
                    "error": e.message,
                })
            );
            ExitCode::FAILURE
        }
    }
}
