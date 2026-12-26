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
pub mod errors;
pub mod game;
pub mod plot;
pub mod scenario;

pub use commands::{API, COMMANDS, dispatch};
pub use errors::{
    ERROR_CODES, parse_cli_value, replace_file, toml_to_json, validate_output_file_arg,
};
pub use game::{
    CmdResult, DELEGATE_DEPTH_ENV, Game, GameFile, Host, Verb, dir_of, find_runner_for_scenario,
    load_game, load_game_if_present,
};
pub use plot::{
    DEFAULT_PLOT_HEIGHT, DEFAULT_PLOT_WIDTH, MAX_PLOT_DIM, MAX_PLOT_SERIES, MAX_RECORD_FILE_BYTES,
    MIN_PLOT_HEIGHT, MIN_PLOT_WIDTH, PlotOpts, PlotPngSummary, load_recording_file,
    render_plot_png, run_plot, select_fields,
};
pub use scenario::{
    AssertSpec, DeterminismSpec, LoadedScenario, MAX_COLLECTED_EVENTS, MAX_TRACE_BYTES, RunOpts,
    ScenarioFile, ScenarioReport, SimSpec, build_app_and_config, execute_scenario, load_scenario,
    print_paths, scenario_sim,
};
pub use scrim_core;
pub use scrim_math;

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
/// Prints canonical pretty JSON to stdout on command execution (returning
/// `ExitCode::FAILURE` when `"ok": false` — e.g. failed invariants, tests, or
/// fuzzing) and prints `{"ok": false, "code": ..., "error": ...}` to stderr on
/// usage/IO/schema errors.
pub fn run(game: &Game) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match exec(game, &args) {
        Ok(val) => {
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
