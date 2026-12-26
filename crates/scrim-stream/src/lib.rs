//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic spatial chunk streaming, hysteresis residency, budgeted commits,
//! complete binary checkpoints, and agent-first streaming QA crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero OS threads, zero wall clocks, zero filesystem/GPU/window
//!   dependencies, zero `HashMap`/`HashSet`, and zero mutable globals.
//! - **Deterministic spatial residency ([`streamer`]):** [`ChunkStreamer`] manages XZ grid
//!   [`CellId`] lifecycles around one or more predictive velocity-lookahead [`AnchorSample`]s
//!   with hysteresis rings (`visible_radius_m <= prefetch_radius_m < evict_radius_m`),
//!   monotonic generation tokens rejecting stale completions, per-tick commit byte budgets
//!   (`max_commit_bytes_per_tick`), and deterministic LRU eviction under `max_resident_bytes`.
//! - **Complete binary checkpoints ([`StreamStore`]):** The opaque `"stream::state"` store
//!   persists full cell payloads, pending load requests, budgeted commit queues, and thrash
//!   history (`SSTR` magic, DoS-safe pre-allocation validation) inside `Sim::snapshot()` / `Sim::hash()`.
//! - **Streaming QA detectors & built-in assertions ([`qa`], [`PLUGIN`]):** Standalone
//!   [`StreamQaRecorder`] (`W-STREAM-HITCH`, `W-STREAM-POPIN`, `W-STREAM-MEM`, `W-STREAM-THRASH`,
//!   plus drain-leak detection) and non-vacuous scenario assertions (`stream::no_hitch`,
//!   `stream::no_popin`, `stream::no_thrash`, `stream::within_memory_budget`).

#![forbid(unsafe_code)]

pub mod qa;
pub mod streamer;
pub mod system;
pub mod types;

pub use qa::{MAX_QA_WARNINGS, StreamQaBudgets, StreamQaRecorder, StreamQaReport, StreamWarning};
pub use streamer::{
    AnchorSample, CellEntry, ChunkStreamer, CompletedLoad, LoadRequest, StreamLifecycleRecord,
    StreamTickStats,
};
pub use system::{StreamStore, step_stream};
pub use types::{
    CellId, CellState, MAX_CELL_COORD, MAX_CELL_DECLARED_BYTES, MAX_CELL_PAYLOAD_BYTES,
    MAX_EVICTION_HISTORY, MAX_RING_RADIUS_CELLS, MAX_SNAPSHOT_PAYLOAD_BYTES, MAX_STREAM_COORD,
    MAX_TRACKED_CELLS, StreamAnchor, StreamConfig, StreamEvent, StreamEventKind, StreamTelemetry,
    validate_stream_transform,
};

use scrim_core::{App, Assertion, Error, Plugin, Sim, Transform, Value};
use serde_json::json;

/// Constructs a prescriptive `E-STREAM` error.
#[inline]
pub fn stream_err(msg: impl Into<String>) -> Error {
    Error::new("E-STREAM", msg)
}

fn reject_unknown_params(
    assertion_name: &str,
    params: &Value,
    allowed: &[&str],
) -> Result<(), Error> {
    let Some(obj) = params.as_object() else {
        return Err(Error::path(format!(
            "{assertion_name} params must be a JSON object, got {params}"
        )));
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(Error::path(format!(
                "{assertion_name} received unknown parameter `{key}` (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn assert_no_hitch(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("stream::no_hitch", params, &[])?;
    let tel = sim.world.try_resource::<StreamTelemetry>()?;
    let pass =
        tel.steps > 0 && tel.active_anchors > 0 && tel.total_commits > 0 && tel.hitch_count == 0;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_anchors": tel.active_anchors,
        "total_commits": tel.total_commits,
        "hitch_count": tel.hitch_count,
        "peak_commit_bytes": tel.peak_commit_bytes,
    }))
}

fn assert_no_popin(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("stream::no_popin", params, &[])?;
    let tel = sim.world.try_resource::<StreamTelemetry>()?;
    let pass = tel.steps > 0 && tel.active_anchors > 0 && tel.popin_count == 0;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_anchors": tel.active_anchors,
        "popin_count": tel.popin_count,
        "has_popin": tel.has_popin,
        "min_missing_dist_m": tel.min_missing_dist_m,
        "worst_popin_tick": tel.worst_popin_tick,
    }))
}

fn assert_no_thrash(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("stream::no_thrash", params, &[])?;
    let tel = sim.world.try_resource::<StreamTelemetry>()?;
    let pass = tel.steps > 0 && tel.active_anchors > 0 && tel.thrash_count == 0;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_anchors": tel.active_anchors,
        "thrash_count": tel.thrash_count,
        "total_evictions": tel.total_evictions,
    }))
}

fn assert_within_memory_budget(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("stream::within_memory_budget", params, &[])?;
    let cfg = sim.world.try_resource::<StreamConfig>()?;
    let tel = sim.world.try_resource::<StreamTelemetry>()?;
    let pass = tel.steps > 0
        && tel.active_anchors > 0
        && tel.total_commits > 0
        && tel.mem_violations == 0
        && tel.peak_resident_bytes <= cfg.max_resident_bytes;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_anchors": tel.active_anchors,
        "total_commits": tel.total_commits,
        "mem_violations": tel.mem_violations,
        "resident_bytes": tel.resident_bytes,
        "peak_resident_bytes": tel.peak_resident_bytes,
        "max_resident_bytes": cfg.max_resident_bytes,
    }))
}

static ASSERTIONS: &[Assertion] = &[
    Assertion {
        name: "no_hitch",
        params: "{}",
        doc: "Assert streaming committed >= 1 cell with >= 1 active anchor and zero commit-budget hitches (W-STREAM-HITCH)",
        f: assert_no_hitch,
    },
    Assertion {
        name: "no_popin",
        params: "{}",
        doc: "Assert streaming stepped >= 1 tick with >= 1 active anchor and zero visible-ring pop-in frames (W-STREAM-POPIN)",
        f: assert_no_popin,
    },
    Assertion {
        name: "no_thrash",
        params: "{}",
        doc: "Assert streaming stepped >= 1 tick with >= 1 active anchor and zero hysteresis thrash reloads (W-STREAM-THRASH)",
        f: assert_no_thrash,
    },
    Assertion {
        name: "within_memory_budget",
        params: "{}",
        doc: "Assert streaming committed >= 1 cell with >= 1 active anchor and stayed strictly within max_resident_bytes (W-STREAM-MEM)",
        f: assert_within_memory_budget,
    },
];

fn build_plugin(app: &mut App) {
    app.component::<StreamAnchor>()
        .resource(StreamConfig::default())
        .resource(StreamTelemetry::default())
        .event::<StreamEvent>()
        .opaque(
            "stream::state",
            |_| StreamStore::new(),
            StreamStore::to_bytes,
            |bytes, _| StreamStore::from_bytes(bytes),
        );

    app.system("stream::step", system::step_stream)
        .doc("deterministic spatial chunk streaming, hysteresis rings, budgeted commits, and QA telemetry")
        .reads::<Transform>()
        .reads::<StreamAnchor>()
        .reads::<StreamConfig>()
        .writes_opaque::<StreamStore>()
        .writes::<StreamTelemetry>()
        .emits::<StreamEvent>();

    app.schedule(
        r#"
        [[tick]]
        name = "stream::step"
        "#,
    )
    .expect("valid scrim-stream schedule");
}

/// Core `stream` simulation plugin registering [`StreamAnchor`], [`StreamConfig`],
/// [`StreamTelemetry`], [`StreamEvent`], opaque `"stream::state"` ([`StreamStore`]),
/// `stream::step`, and built-in QA assertions (`stream::no_hitch`, `stream::no_popin`,
/// `stream::no_thrash`, `stream::within_memory_budget`).
pub static PLUGIN: Plugin = Plugin {
    name: "stream",
    doc: "Clean-room deterministic spatial chunk streaming, hysteresis residency, budgeted commits, and QA telemetry",
    build: build_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};
