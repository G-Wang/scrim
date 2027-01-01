//! Live loopback control protocol (NDJSON JSON-RPC 2.0 over TCP, MCP stdio server,
//! one-shot `ctl` client, and interactive `attach` REPL).
//!
//! # Architectural Guarantees
//! - `#![forbid(unsafe_code)]`, zero new external crate dependencies, zero globals,
//!   zero background threads (single-owner sequential connection loop), zero `HashMap`/`HashSet`.
//! - **Loopback-only binding:** strictly parses numeric `SocketAddr` (never performs DNS
//!   resolution) and rejects any non-loopback address (`0.0.0.0`, `::`, LAN IPs, hostnames)
//!   with `E-CONTROL`.
//! - **Bounded framing:** reads every TCP/stdio/REPL line through a chunked bounded reader
//!   (`MAX_CONTROL_LINE_BYTES = 4 MiB`) so hostile or malformed streams cannot cause OOM.
//! - **Host pause vs. Sim pause:** `pause { mode: "host" }` pauses host-side stepping with
//!   **zero** effect on `Time::paused` or `Sim::hash()`; `pause { mode: "sim" }` mutates the
//!   reflected `time.paused` resource (visible in `Sim::hash()`).

use crate::errors::{
    control_err, io_err, parse_cli_value, replace_file, usage, validate_output_file_arg,
};
use crate::game::known_code_opt;
use scrim_core::{Error, MAX_JSON_DEPTH, Sim, Time, Value};
use serde_json::{Map, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

/// Maximum NDJSON request or response line length (`4 MiB`).
pub const MAX_CONTROL_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum ticks accepted by a single `step` request (`100_000`).
pub const MAX_CONTROL_STEP_TICKS: u64 = 100_000;
/// Maximum number of in-memory named snapshot slots per control session.
pub const MAX_SNAPSHOT_SLOTS: usize = 16;
/// Maximum total bytes stored across all in-memory snapshot slots or read from disk (`64 MiB`).
pub const MAX_SNAPSHOT_SLOTS_BYTES: usize = 64 * 1024 * 1024;
/// Maximum raw snapshot byte length encoded/decoded via inline hex (`1 MiB` raw = `2 MiB` hex).
pub const MAX_SNAPSHOT_HEX_BYTES: usize = 1024 * 1024;
/// Maximum number of paths accepted by a single batch `get { paths: [...] }` request.
pub const MAX_CONTROL_GET_PATHS: usize = 256;
/// Default client socket connect/read/write timeout (`30_000` ms).
pub const DEFAULT_CONTROL_TIMEOUT_MS: u64 = 30_000;
/// Default server-side per-connection socket read/write timeout (`30_000` ms) to prevent
/// stalled loopback clients from blocking the single-owner TCP accept loop indefinitely.
pub const DEFAULT_SERVER_IO_TIMEOUT_MS: u64 = 30_000;
/// Maximum client socket timeout (`300_000` ms = 5 min).
pub const MAX_CONTROL_TIMEOUT_MS: u64 = 300_000;
/// Default ephemeral loopback bind address for bare `scrim run --serve`.
pub const DEFAULT_SERVE_ADDR: &str = "127.0.0.1:0";
/// Supported MCP protocol versions (NDJSON stdio transport, newest first).
pub const MCP_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// Stable catalog of all 13 core live control methods (`name`, `params_summary`, `doc`).
pub const CONTROL_METHODS: &[(&str, &str, &str)] = &[
    (
        "describe",
        "{}",
        "Return reflected simulation schema, snapshot layout_id, registered stores/actions/commands, and live control methods",
    ),
    (
        "status",
        "{}",
        "Return current tick, elapsed_s, entity count, canonical Sim::hash, snapshot layout_id, host_paused/sim_paused flags, and snapshot slots",
    ),
    (
        "pause",
        "{ mode?: \"host\" | \"sim\" }",
        "Pause stepping (`host` leaves Time::paused and Sim::hash untouched; `sim` sets time.paused = true)",
    ),
    (
        "resume",
        "{ mode?: \"host\" | \"sim\" | \"all\" }",
        "Clear host_paused and/or reflected time.paused",
    ),
    (
        "step",
        "{ ticks?: 1..=100000 }",
        "Deterministically advance the simulation by `ticks` fixed steps (works even while host_paused)",
    ),
    (
        "get",
        "{ path: \"...\" } | { paths: [\"...\"] }",
        "Read one or more reflected resource/component/selector paths from the live Sim",
    ),
    (
        "set",
        "{ path: \"...\", value: <json> }",
        "Mutate a reflected resource or component field with full range/type validation",
    ),
    (
        "input",
        "{ action: \"...\", value: <f32> }",
        "Inject a live action level/edge input onto the current simulation tick",
    ),
    (
        "command",
        "{ name: \"...\", data?: <json> }",
        "Enqueue a typed reflected command onto the current simulation tick",
    ),
    (
        "snapshot",
        "{ slot: \"...\" } | { path: \"...\" } | { hex: true }",
        "Capture a canonical binary snapshot into a bounded memory slot, confined non-hidden relative file path (refusing to overwrite existing non-snapshot files), or inline hex (<= 1 MiB)",
    ),
    (
        "restore",
        "{ slot: \"...\" } | { path: \"...\" } | { hex: \"...\" }",
        "Atomically restore the live Sim from a named slot, confined non-hidden relative snapshot file, or inline hex payload",
    ),
    (
        "hash",
        "{ sections?: bool }",
        "Return canonical Sim::hash (and optional per-section hash breakdown)",
    ),
    (
        "quit",
        "{}",
        "Request clean shutdown of the live control server after flushing the response",
    ),
];

/// Outcome of reading a single bounded NDJSON line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LineRead {
    /// Clean end-of-stream before reading any bytes.
    Eof,
    /// Complete line (trailing `\r\n` or `\n` stripped), guaranteed `<= limit` bytes.
    Line(String),
    /// Line exceeded `limit` bytes before `\n` (buffer never grew past `limit + 1`).
    ///
    /// Stream position is unspecified after `TooLong` (we deliberately do not drain
    /// unbounded attacker bytes); callers MUST close or abort the stream immediately.
    TooLong,
}

/// Strictly validates that `raw` is a numeric loopback `SocketAddr` (`127.0.0.0/8` or `::1`).
///
/// Never performs DNS resolution (`localhost`, hostnames, `0.0.0.0`, `::`, and LAN IPs are
/// all rejected with `E-CONTROL`).
pub fn validate_loopback_addr(raw: &str) -> Result<SocketAddr, Error> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed != raw {
        return Err(control_err(format!(
            "invalid bind/connect address `{raw}`: expected numeric loopback `IP:PORT` (e.g. `127.0.0.1:0` or `[::1]:9000`)"
        )));
    }
    let addr: SocketAddr = raw.parse().map_err(|_| {
        control_err(format!(
            "invalid address `{raw}`: must be a numeric loopback `SocketAddr` (DNS hostnames such as `localhost` are forbidden; use `127.0.0.1:<port>` or `[::1]:<port>`)"
        ))
    })?;
    if !addr.ip().is_loopback() {
        return Err(control_err(format!(
            "refusing non-loopback address `{addr}`: Scrim live control binds/connects exclusively to loopback (`127.0.0.0/8` or `::1`)"
        )));
    }
    Ok(addr)
}

/// Reads at most `limit` content bytes (excluding trailing `\r\n` or `\n`) without
/// unbounded allocation.
///
/// Handles CRLF lines of exact `limit` length even when `\r` and `\n` are split across
/// `BufRead` chunks or when `\r` appears at EOF. On [`LineRead::TooLong`], returns
/// immediately without draining unbounded attacker bytes — callers MUST close or abort
/// the stream rather than attempting to read subsequent frames.
pub fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> Result<LineRead, Error> {
    let mut buf: Vec<u8> = Vec::new();
    let mut saw_any = false;

    loop {
        let chunk = match reader.fill_buf() {
            Ok([]) => {
                if !saw_any {
                    return Ok(LineRead::Eof);
                }
                break;
            }
            Ok(c) => c,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(io_err(format!("control stream read error: {e}"))),
        };
        saw_any = true;
        if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
            let stripped_nl = if nl > 0 && chunk[nl - 1] == b'\r' {
                nl - 1
            } else {
                nl
            };
            let prev_cr = nl == 0 && buf.last() == Some(&b'\r');
            let effective_len = buf
                .len()
                .saturating_sub(usize::from(prev_cr))
                .saturating_add(stripped_nl);
            if effective_len > limit {
                reader.consume(nl + 1);
                return Ok(LineRead::TooLong);
            }
            if prev_cr {
                buf.pop();
            }
            buf.extend_from_slice(&chunk[..stripped_nl]);
            reader.consume(nl + 1);
            break;
        }
        let next_len = buf.len().saturating_add(chunk.len());
        // Permit `limit + 1` buffered bytes solely when the final byte is `\r` so a split
        // exact-`limit` CRLF (`[..limit, '\r']` + `['\n']`) or EOF `\r` succeeds cleanly.
        let allow_pending_cr = next_len == limit.saturating_add(1) && chunk.last() == Some(&b'\r');
        if next_len > limit && !allow_pending_cr {
            let n = chunk.len();
            reader.consume(n);
            return Ok(LineRead::TooLong);
        }
        let n = chunk.len();
        buf.extend_from_slice(chunk);
        reader.consume(n);
    }

    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    if buf.len() > limit {
        return Ok(LineRead::TooLong);
    }
    let text = String::from_utf8(buf)
        .map_err(|e| control_err(format!("control line is not valid UTF-8: {e}")))?;
    Ok(LineRead::Line(text))
}

/// Metadata describing the live session owned by [`ControlState`].
#[derive(Clone, Debug)]
pub struct ControlMeta {
    pub scenario_path: String,
    pub scenario_name: String,
    pub tick_hz: u32,
    pub parallel: bool,
    pub schema_json: Value,
    /// Optional base directory confining relative `snapshot.path` / `restore.path`
    /// file operations (no absolute paths, no `..`, no backslashes, no symlinks, no
    /// hidden/dotfile segments; `snapshot.path` also refuses to overwrite existing
    /// non-snapshot files). When `None`, file-path snapshots/restores are disabled and
    /// clients must use `slot` or `hex`.
    pub snapshot_root: Option<PathBuf>,
}

/// Single-owner mutable simulation session backing TCP JSON-RPC, MCP stdio, and tests.
pub struct ControlState {
    sim: Sim,
    meta: ControlMeta,
    host_paused: bool,
    slots: BTreeMap<String, Vec<u8>>,
    slots_bytes: usize,
    quit_requested: bool,
    mcp_protocol_version: &'static str,
}

impl ControlState {
    /// Creates a new live control session around an initialized [`Sim`].
    pub fn new(sim: Sim, meta: ControlMeta) -> Self {
        Self {
            sim,
            meta,
            host_paused: false,
            slots: BTreeMap::new(),
            slots_bytes: 0,
            quit_requested: false,
            mcp_protocol_version: MCP_PROTOCOL_VERSIONS[0],
        }
    }

    /// Borrow the underlying simulation (read-only).
    #[inline]
    pub fn sim(&self) -> &Sim {
        &self.sim
    }

    /// Whether the host-side pause toggle is active (independent of `Time::paused`).
    #[inline]
    pub fn host_paused(&self) -> bool {
        self.host_paused
    }

    /// Whether a client has invoked `quit`.
    #[inline]
    pub fn quit_requested(&self) -> bool {
        self.quit_requested
    }

    /// Total bytes currently held across named in-memory snapshot slots.
    #[inline]
    pub fn slots_bytes(&self) -> usize {
        self.slots_bytes
    }

    fn sim_paused(&self) -> Result<bool, Error> {
        Ok(self.sim.world.try_resource::<Time>()?.paused)
    }

    fn status_payload(&self) -> Result<Value, Error> {
        let slot_names: Vec<&str> = self.slots.keys().map(String::as_str).collect();
        Ok(json!({
            "scenario": self.meta.scenario_path,
            "name": self.meta.scenario_name,
            "seed": self.sim.seed(),
            "tick_hz": self.meta.tick_hz,
            "parallel": self.meta.parallel,
            "tick": self.sim.tick(),
            "elapsed_s": self.sim.try_elapsed()?,
            "entities": self.sim.world.live_entities(),
            "hash": self.sim.hash()?,
            "layout_id": self.sim.layout_id(),
            "host_paused": self.host_paused,
            "sim_paused": self.sim_paused()?,
            "slots": slot_names,
            "slots_bytes": self.slots_bytes,
        }))
    }

    /// Dispatches one of the 13 core live control methods against `self`.
    pub fn dispatch_method(&mut self, method: &str, params: &Value) -> Result<Value, Error> {
        let obj = match params {
            Value::Null => None,
            Value::Object(m) => Some(m),
            other => {
                return Err(control_err(format!(
                    "`{method}` expects JSON object params, got {other}"
                )));
            }
        };
        let empty = Map::new();
        let params_obj = obj.unwrap_or(&empty);

        match method {
            "describe" => {
                reject_unknown_params(params_obj, &[], method)?;
                let methods: Vec<Value> = CONTROL_METHODS
                    .iter()
                    .map(|(n, p, d)| json!({ "name": n, "params": p, "doc": d }))
                    .collect();
                Ok(json!({
                    "scenario": self.meta.scenario_path,
                    "name": self.meta.scenario_name,
                    "seed": self.sim.seed(),
                    "tick_hz": self.meta.tick_hz,
                    "parallel": self.meta.parallel,
                    "layout_id": self.sim.layout_id(),
                    "methods": methods,
                    "schema": self.meta.schema_json,
                }))
            }
            "status" => {
                reject_unknown_params(params_obj, &[], method)?;
                self.status_payload()
            }
            "pause" => {
                reject_unknown_params(params_obj, &["mode"], method)?;
                let mode = match params_obj.get("mode") {
                    None => "host",
                    Some(v) => v.as_str().ok_or_else(|| {
                        control_err("`pause.mode` must be string `\"host\"` or `\"sim\"`")
                    })?,
                };
                match mode {
                    "host" => {
                        self.host_paused = true;
                    }
                    "sim" => {
                        self.sim.set("time.paused", &json!(true))?;
                    }
                    other => {
                        return Err(control_err(format!(
                            "`pause.mode` must be `\"host\"` or `\"sim\"`, got `{other}`"
                        )));
                    }
                }
                Ok(json!({
                    "mode": mode,
                    "host_paused": self.host_paused,
                    "sim_paused": self.sim_paused()?,
                    "tick": self.sim.tick(),
                    "hash": self.sim.hash()?,
                }))
            }
            "resume" => {
                reject_unknown_params(params_obj, &["mode"], method)?;
                let mode = match params_obj.get("mode") {
                    None => "all",
                    Some(v) => v.as_str().ok_or_else(|| {
                        control_err(
                            "`resume.mode` must be string `\"host\"`, `\"sim\"`, or `\"all\"`",
                        )
                    })?,
                };
                match mode {
                    "host" => {
                        self.host_paused = false;
                    }
                    "sim" => {
                        self.sim.set("time.paused", &json!(false))?;
                    }
                    "all" => {
                        self.host_paused = false;
                        self.sim.set("time.paused", &json!(false))?;
                    }
                    other => {
                        return Err(control_err(format!(
                            "`resume.mode` must be `\"host\"`, `\"sim\"`, or `\"all\"`, got `{other}`"
                        )));
                    }
                }
                Ok(json!({
                    "mode": mode,
                    "host_paused": self.host_paused,
                    "sim_paused": self.sim_paused()?,
                    "tick": self.sim.tick(),
                    "hash": self.sim.hash()?,
                }))
            }
            "step" => {
                reject_unknown_params(params_obj, &["ticks"], method)?;
                let ticks = match params_obj.get("ticks") {
                    None => 1u64,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        control_err(format!(
                            "`step.ticks` must be an integer in 1..={MAX_CONTROL_STEP_TICKS}, got {v}"
                        ))
                    })?,
                };
                if ticks == 0 || ticks > MAX_CONTROL_STEP_TICKS {
                    return Err(control_err(format!(
                        "`step.ticks` = {ticks} out of bounds (allowed: 1..={MAX_CONTROL_STEP_TICKS})"
                    )));
                }
                self.sim.steps(ticks)?;
                Ok(json!({
                    "ticks_advanced": ticks,
                    "tick": self.sim.tick(),
                    "elapsed_s": self.sim.try_elapsed()?,
                    "hash": self.sim.hash()?,
                    "host_paused": self.host_paused,
                    "sim_paused": self.sim_paused()?,
                }))
            }
            "get" => {
                reject_unknown_params(params_obj, &["path", "paths"], method)?;
                match (params_obj.get("path"), params_obj.get("paths")) {
                    (Some(pv), None) => {
                        let path = pv
                            .as_str()
                            .filter(|s| !s.trim().is_empty())
                            .ok_or_else(|| control_err("`get.path` must be a non-empty string"))?;
                        let val = self.sim.get(path)?;
                        Ok(json!({
                            "path": path,
                            "value": val,
                            "tick": self.sim.tick(),
                        }))
                    }
                    (None, Some(psv)) => {
                        let arr = psv.as_array().ok_or_else(|| {
                            control_err("`get.paths` must be an array of non-empty strings")
                        })?;
                        if arr.is_empty() || arr.len() > MAX_CONTROL_GET_PATHS {
                            return Err(control_err(format!(
                                "`get.paths` length {} out of bounds (allowed: 1..={MAX_CONTROL_GET_PATHS})",
                                arr.len()
                            )));
                        }
                        let mut seen = BTreeSet::new();
                        let mut values = Map::with_capacity(arr.len());
                        for item in arr {
                            let path = item.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(
                                || {
                                    control_err(
                                        "every entry in `get.paths` must be a non-empty string",
                                    )
                                },
                            )?;
                            if !seen.insert(path) {
                                return Err(control_err(format!(
                                    "duplicate path `{path}` in `get.paths`"
                                )));
                            }
                            values.insert(path.to_owned(), self.sim.get(path)?);
                        }
                        Ok(json!({
                            "values": Value::Object(values),
                            "tick": self.sim.tick(),
                        }))
                    }
                    (Some(_), Some(_)) => Err(control_err(
                        "`get` accepts either `path` or `paths`, not both",
                    )),
                    (None, None) => Err(control_err("`get` requires `path` or `paths`")),
                }
            }
            "set" => {
                reject_unknown_params(params_obj, &["path", "value"], method)?;
                let path = params_obj
                    .get("path")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| control_err("`set` requires non-empty string `path`"))?;
                let val = params_obj
                    .get("value")
                    .ok_or_else(|| control_err("`set` requires `value`"))?;
                check_json_depth(val, MAX_JSON_DEPTH, "set.value")?;
                self.sim.set(path, val)?;
                let readback = self.sim.get(path)?;
                Ok(json!({
                    "path": path,
                    "value": readback,
                    "tick": self.sim.tick(),
                    "hash": self.sim.hash()?,
                }))
            }
            "input" => {
                reject_unknown_params(params_obj, &["action", "value"], method)?;
                let action = params_obj
                    .get("action")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| control_err("`input` requires non-empty string `action`"))?;
                let raw = params_obj
                    .get("value")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| control_err("`input` requires numeric `value`"))?;
                if !raw.is_finite() || raw.abs() > f64::from(f32::MAX) {
                    return Err(control_err(format!(
                        "`input.value` = {raw} must be a finite f32"
                    )));
                }
                let raw_f32 = raw as f32;
                let val = if raw_f32 == 0.0 { 0.0_f32 } else { raw_f32 };
                self.sim.input(action, val)?;
                Ok(json!({
                    "action": action,
                    "value": val,
                    "tick": self.sim.tick(),
                }))
            }
            "command" => {
                reject_unknown_params(params_obj, &["name", "data"], method)?;
                let name = params_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| control_err("`command` requires non-empty string `name`"))?;
                let default_data = json!({});
                let data = params_obj.get("data").unwrap_or(&default_data);
                check_json_depth(data, MAX_JSON_DEPTH, "command.data")?;
                self.sim.command_json(name, data)?;
                Ok(json!({
                    "name": name,
                    "tick": self.sim.tick(),
                }))
            }
            "snapshot" => self.handle_snapshot(params_obj),
            "restore" => self.handle_restore(params_obj),
            "hash" => {
                reject_unknown_params(params_obj, &["sections"], method)?;
                let sections = match params_obj.get("sections") {
                    None => false,
                    Some(v) => v
                        .as_bool()
                        .ok_or_else(|| control_err("`hash.sections` must be a boolean"))?,
                };
                let mut out = Map::new();
                out.insert("tick".into(), json!(self.sim.tick()));
                out.insert("hash".into(), json!(self.sim.hash()?));
                if sections {
                    out.insert("sections".into(), json!(self.sim.section_hashes()?));
                }
                Ok(Value::Object(out))
            }
            "quit" => {
                reject_unknown_params(params_obj, &[], method)?;
                self.quit_requested = true;
                Ok(json!({
                    "quitting": true,
                    "tick": self.sim.tick(),
                    "hash": self.sim.hash()?,
                }))
            }
            other => {
                let valid: Vec<&str> = CONTROL_METHODS.iter().map(|(n, _, _)| *n).collect();
                Err(control_err(format!(
                    "unknown control method `{other}` (available: {valid:?})"
                )))
            }
        }
    }

    fn handle_snapshot(&mut self, params: &Map<String, Value>) -> Result<Value, Error> {
        reject_unknown_params(params, &["slot", "path", "hex"], "snapshot")?;
        let has_slot = params.contains_key("slot");
        let has_path = params.contains_key("path");
        let has_hex = params.contains_key("hex");
        let count = usize::from(has_slot) + usize::from(has_path) + usize::from(has_hex);
        if count != 1 {
            return Err(control_err(
                "`snapshot` requires exactly one target: `slot`, `path`, or `hex: true`",
            ));
        }

        if let Some(sv) = params.get("slot") {
            let slot = validate_slot_name(sv)?;
            if !self.slots.contains_key(slot) && self.slots.len() >= MAX_SNAPSHOT_SLOTS {
                return Err(control_err(format!(
                    "snapshot slot limit reached ({MAX_SNAPSHOT_SLOTS} slots); overwrite an existing slot"
                )));
            }
            let bytes = self.sim.try_snapshot()?;
            let prev_len = self.slots.get(slot).map_or(0, Vec::len);
            let next_total = self
                .slots_bytes
                .saturating_sub(prev_len)
                .saturating_add(bytes.len());
            if next_total > MAX_SNAPSHOT_SLOTS_BYTES {
                return Err(control_err(format!(
                    "snapshot slot `{slot}` ({} B) would exceed MAX_SNAPSHOT_SLOTS_BYTES ({MAX_SNAPSHOT_SLOTS_BYTES} B)",
                    bytes.len()
                )));
            }
            let byte_len = bytes.len();
            self.slots.insert(slot.to_owned(), bytes);
            self.slots_bytes = next_total;
            return Ok(json!({
                "slot": slot,
                "bytes": byte_len,
                "slots_bytes": self.slots_bytes,
                "tick": self.sim.tick(),
                "hash": self.sim.hash()?,
            }));
        }

        if let Some(pv) = params.get("path") {
            let raw = pv
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| control_err("`snapshot.path` must be a non-empty string"))?;
            let resolved =
                resolve_confined_snapshot_path(self.meta.snapshot_root.as_deref(), raw, true)?;
            validate_output_file_arg(&resolved, "snapshot.path")
                .map_err(|e| control_err(e.message))?;
            verify_existing_snapshot_target(&resolved, raw)?;
            let bytes = self.sim.try_snapshot()?;
            // Re-verify confined parent directories and leaf target immediately before atomic
            // rename so neither a parent-dir symlink swap nor a leaf non-snapshot swap during
            // `try_snapshot()` can escape `snapshot_root` or clobber a non-snapshot file.
            // (Under zero-external-dep safe `std`, a residual kernel-level race remains between
            // these checks and `rename` because directory-fd `renameat` is unavailable.)
            verify_confined_parents(self.meta.snapshot_root.as_deref(), raw, &resolved)?;
            verify_existing_snapshot_target(&resolved, raw)?;
            replace_file(&resolved, &bytes)?;
            return Ok(json!({
                "path": raw,
                "bytes": bytes.len(),
                "tick": self.sim.tick(),
                "hash": self.sim.hash()?,
            }));
        }

        let want_hex = params
            .get("hex")
            .and_then(Value::as_bool)
            .ok_or_else(|| control_err("`snapshot.hex` must be `true`"))?;
        if !want_hex {
            return Err(control_err("`snapshot.hex` must be `true`"));
        }
        let bytes = self.sim.try_snapshot()?;
        if bytes.len() > MAX_SNAPSHOT_HEX_BYTES {
            return Err(control_err(format!(
                "snapshot ({} B) exceeds inline hex limit MAX_SNAPSHOT_HEX_BYTES ({MAX_SNAPSHOT_HEX_BYTES} B); use `slot` or `path` instead",
                bytes.len()
            )));
        }
        let hex = encode_hex(&bytes);
        Ok(json!({
            "hex": hex,
            "bytes": bytes.len(),
            "tick": self.sim.tick(),
            "hash": self.sim.hash()?,
        }))
    }

    fn handle_restore(&mut self, params: &Map<String, Value>) -> Result<Value, Error> {
        reject_unknown_params(params, &["slot", "path", "hex"], "restore")?;
        let has_slot = params.contains_key("slot");
        let has_path = params.contains_key("path");
        let has_hex = params.contains_key("hex");
        let count = usize::from(has_slot) + usize::from(has_path) + usize::from(has_hex);
        if count != 1 {
            return Err(control_err(
                "`restore` requires exactly one source: `slot`, `path`, or `hex`",
            ));
        }

        if let Some(sv) = params.get("slot") {
            let slot = validate_slot_name(sv)?;
            let Some(bytes) = self.slots.get(slot) else {
                let have: Vec<&str> = self.slots.keys().map(String::as_str).collect();
                return Err(control_err(format!(
                    "unknown snapshot slot `{slot}` (saved slots: {have:?})"
                )));
            };
            self.sim.restore(bytes)?;
        } else if let Some(pv) = params.get("path") {
            let raw = pv
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| control_err("`restore.path` must be a non-empty string"))?;
            let resolved =
                resolve_confined_snapshot_path(self.meta.snapshot_root.as_deref(), raw, false)?;
            let bytes = read_snapshot_file_bounded(&resolved)?;
            self.sim.restore(&bytes)?;
        } else if let Some(hv) = params.get("hex") {
            let hex = hv
                .as_str()
                .ok_or_else(|| control_err("`restore.hex` must be a hex string"))?;
            let bytes = decode_hex_bounded(hex, MAX_SNAPSHOT_HEX_BYTES)?;
            self.sim.restore(&bytes)?;
        }

        self.status_payload()
    }
}

fn validate_slot_name(v: &Value) -> Result<&str, Error> {
    let s = v
        .as_str()
        .ok_or_else(|| control_err("snapshot `slot` must be a string"))?;
    if s.trim().is_empty() || s != s.trim() || s.len() > 64 || s.chars().any(char::is_control) {
        return Err(control_err(format!(
            "invalid snapshot slot name `{s}` (must be 1..=64 printable characters without leading/trailing whitespace)"
        )));
    }
    Ok(s)
}

fn reject_unknown_params(
    params: &Map<String, Value>,
    allowed: &[&str],
    method: &str,
) -> Result<(), Error> {
    for key in params.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(control_err(format!(
                "`{method}`: unknown parameter `{key}` (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn check_json_depth(v: &Value, depth: usize, ctx: &str) -> Result<(), Error> {
    if depth == 0 {
        return Err(control_err(format!(
            "{ctx}: JSON value exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
        )));
    }
    match v {
        Value::Array(arr) => {
            for item in arr {
                check_json_depth(item, depth - 1, ctx)?;
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                check_json_depth(val, depth - 1, ctx)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn encode_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_bounded(hex: &str, max_bytes: usize) -> Result<Vec<u8>, Error> {
    if !hex.len().is_multiple_of(2) {
        return Err(control_err(format!(
            "invalid hex snapshot: odd length {}",
            hex.len()
        )));
    }
    let byte_len = hex.len() / 2;
    if byte_len > max_bytes {
        return Err(control_err(format!(
            "hex snapshot ({byte_len} B) exceeds MAX_SNAPSHOT_HEX_BYTES ({max_bytes} B)"
        )));
    }
    let mut out = Vec::with_capacity(byte_len);
    let raw = hex.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        let hi = hex_nibble(raw[i])?;
        let lo = hex_nibble(raw[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Result<u8, Error> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(control_err(format!(
            "invalid hex character 0x{b:02x} in snapshot payload"
        ))),
    }
}

fn is_windows_reserved_segment(seg: &str) -> bool {
    // Windows `RtlIsDosDeviceName_U` strips trailing ASCII spaces before the first `.`
    // (e.g. `CON .snap` and `NUL  .snap` still resolve to DOS devices).
    let stem = seg.split('.').next().unwrap_or(seg).trim_end_matches(' ');
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "CONIN$"
            | "CONOUT$"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "COM\u{00b9}"
            | "COM\u{00b2}"
            | "COM\u{00b3}"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
            | "LPT\u{00b9}"
            | "LPT\u{00b2}"
            | "LPT\u{00b3}"
    )
}

fn validate_confined_path_components<'a>(
    raw: &'a str,
    label: &str,
) -> Result<Vec<&'a std::ffi::OsStr>, Error> {
    if raw.contains('\\') {
        return Err(control_err(format!(
            "`{label}` `{raw}` must use forward slashes `/` instead of backslashes `\\`"
        )));
    }
    if raw.is_empty()
        || raw == "."
        || raw.contains('\0')
        || raw.ends_with('/')
        || raw.ends_with("/.")
        || raw.trim() != raw
    {
        return Err(control_err(format!(
            "`{label}` `{raw}` must be a clean relative file path without trailing separators or NUL bytes"
        )));
    }
    let mut normals: Vec<&std::ffi::OsStr> = Vec::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let Some(seg_str) = seg.to_str() else {
                    return Err(control_err(format!(
                        "`{label}` `{raw}` contains invalid UTF-8 path segment"
                    )));
                };
                if seg_str.starts_with('.') {
                    return Err(control_err(format!(
                        "`{label}` `{raw}` forbids hidden/dotfile path segment `{seg_str}`"
                    )));
                }
                if seg_str.ends_with(' ')
                    || seg_str.ends_with('.')
                    || seg_str.chars().any(|c| {
                        c.is_control() || matches!(c, ':' | '<' | '>' | '"' | '|' | '?' | '*')
                    })
                    || is_windows_reserved_segment(seg_str)
                {
                    return Err(control_err(format!(
                        "`{label}` `{raw}` contains non-portable path segment `{seg_str}`"
                    )));
                }
                normals.push(seg);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(control_err(format!(
                    "`{label}` `{raw}` must be a relative path confined under the session snapshot directory (absolute paths and `..` are forbidden)"
                )));
            }
        }
    }
    if normals.is_empty() {
        return Err(control_err(format!(
            "`{label}` `{raw}` must name a file under the session snapshot directory"
        )));
    }
    Ok(normals)
}

/// Resolves a portable relative snapshot/restore path strictly inside `root`, rejecting
/// absolute paths, `..` traversal, backslashes, hidden/dotfile segments (e.g. `.git`, `.env`),
/// non-portable Windows characters (`: < > " | ? *`), trailing space/dot segments, Windows
/// reserved device names, trailing directory slashes, and any symlink component (parent or leaf).
fn resolve_confined_snapshot_path(
    root: Option<&Path>,
    raw: &str,
    create_parents: bool,
) -> Result<PathBuf, Error> {
    let label = if create_parents {
        "snapshot.path"
    } else {
        "restore.path"
    };
    let Some(root) = root else {
        return Err(control_err(format!(
            "`{label}` is disabled in this control session (use `slot` or `hex`, or configure `ControlMeta::snapshot_root`)"
        )));
    };
    let normals = validate_confined_path_components(raw, label)?;

    let base = fs::canonicalize(root).map_err(|e| {
        io_err(format!(
            "failed to resolve session snapshot root `{}`: {e}",
            root.display()
        ))
    })?;
    if !base.is_dir() {
        return Err(control_err(format!(
            "session snapshot root `{}` is not a directory",
            base.display()
        )));
    }

    let mut cur = base;
    for seg in &normals[..normals.len() - 1] {
        cur.push(seg);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(control_err(format!(
                        "`{label}` `{raw}` traverses symlinked directory `{}` (symlinks are forbidden)",
                        cur.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(control_err(format!(
                        "`{label}` `{raw}` parent `{}` is not a directory",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if create_parents {
                    match fs::create_dir(&cur) {
                        Ok(()) => {}
                        Err(ce) if ce.kind() == ErrorKind::AlreadyExists => {}
                        Err(ce) => {
                            return Err(io_err(format!(
                                "failed to create snapshot directory `{}`: {ce}",
                                cur.display()
                            )));
                        }
                    }
                    let meta = fs::symlink_metadata(&cur).map_err(|me| {
                        io_err(format!(
                            "failed to stat created snapshot directory `{}`: {me}",
                            cur.display()
                        ))
                    })?;
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(control_err(format!(
                            "`{label}` `{raw}` parent `{}` changed concurrently",
                            cur.display()
                        )));
                    }
                } else {
                    return Err(io_err(format!(
                        "failed to read snapshot `{}`: {e}",
                        cur.display()
                    )));
                }
            }
            Err(e) => {
                return Err(io_err(format!(
                    "failed to stat snapshot parent `{}`: {e}",
                    cur.display()
                )));
            }
        }
    }

    cur.push(normals[normals.len() - 1]);
    match fs::symlink_metadata(&cur) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(control_err(format!(
                    "`{label}` `{raw}` targets a symlink (symlinks are forbidden)"
                )));
            }
            if !meta.file_type().is_file() {
                return Err(control_err(format!(
                    "`{label}` `{raw}` is not a regular file"
                )));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if !create_parents {
                return Err(io_err(format!(
                    "failed to read snapshot `{}`: {e}",
                    cur.display()
                )));
            }
        }
        Err(e) => {
            return Err(io_err(format!(
                "failed to stat snapshot `{}`: {e}",
                cur.display()
            )));
        }
    }
    Ok(cur)
}

/// Non-creating pre-rename re-check verifying that `root` still canonicalizes to the
/// same base and every parent directory segment of `raw` remains an existing non-symlink
/// directory yielding `expected_resolved`. Prevents a parent directory swapped to a
/// symlink or removed during `try_snapshot()` serialization from escaping `snapshot_root`.
fn verify_confined_parents(
    root: Option<&Path>,
    raw: &str,
    expected_resolved: &Path,
) -> Result<(), Error> {
    let Some(root) = root else {
        return Err(control_err(
            "`snapshot.path` is disabled in this control session",
        ));
    };
    let normals = validate_confined_path_components(raw, "snapshot.path")?;
    let base = fs::canonicalize(root).map_err(|e| {
        io_err(format!(
            "failed to resolve session snapshot root `{}`: {e}",
            root.display()
        ))
    })?;
    if !base.is_dir() {
        return Err(control_err(format!(
            "session snapshot root `{}` is not a directory",
            base.display()
        )));
    }
    let mut cur = base;
    for seg in &normals[..normals.len() - 1] {
        cur.push(seg);
        let meta = match fs::symlink_metadata(&cur) {
            Ok(meta) => meta,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Err(control_err(format!(
                    "`snapshot.path` `{raw}` parent `{}` vanished concurrently before write",
                    cur.display()
                )));
            }
            Err(e) => {
                return Err(io_err(format!(
                    "failed to stat snapshot parent `{}`: {e}",
                    cur.display()
                )));
            }
        };
        if meta.file_type().is_symlink() {
            return Err(control_err(format!(
                "`snapshot.path` `{raw}` traverses symlinked directory `{}` (symlinks are forbidden)",
                cur.display()
            )));
        }
        if !meta.is_dir() {
            return Err(control_err(format!(
                "`snapshot.path` `{raw}` parent `{}` is not a directory",
                cur.display()
            )));
        }
    }
    cur.push(normals[normals.len() - 1]);
    if cur != expected_resolved {
        return Err(control_err(format!(
            "`snapshot.path` `{raw}` resolved root changed concurrently before write"
        )));
    }
    Ok(())
}

/// Guards `snapshot.path` against clobbering arbitrary non-snapshot files (e.g.
/// scenario TOML or source files) inside `snapshot_root`. Creating a new file
/// or overwriting an existing Scrim binary snapshot (`SCRSNAP2` / `SCRSNPT2` /
/// legacy `SCRSNAP1` / `SCRSNPT1`) is allowed; any other existing file is rejected.
fn verify_existing_snapshot_target(path: &Path, raw: &str) -> Result<(), Error> {
    let pre = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(io_err(format!(
                "failed to stat snapshot target `{}`: {e}",
                path.display()
            )));
        }
    };
    if pre.file_type().is_symlink() {
        return Err(control_err(format!(
            "`snapshot.path` `{raw}` targets a symlink (symlinks are forbidden)"
        )));
    }
    if !pre.file_type().is_file() {
        return Err(control_err(format!(
            "`snapshot.path` `{raw}` is not a regular file"
        )));
    }
    if pre.len() < 8 {
        return Err(control_err(format!(
            "refusing to overwrite existing non-snapshot file `snapshot.path` `{raw}` (only missing files or existing Scrim snapshots may be written)"
        )));
    }
    // Note: without external `libc`/`rustix` crates, `std` does not expose portable OS/arch
    // `O_NOFOLLOW`/`O_NONBLOCK` flag constants for `OpenOptionsExt::custom_flags` (leaving a
    // residual concurrent FIFO-swap blocking window); we verify regular-file type & identity
    // immediately on the open handle below (`(dev, ino)` on Unix, length on non-Unix).
    let mut file = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(control_err(format!(
                "`snapshot.path` `{raw}` changed concurrently while validating"
            )));
        }
        Err(e) => {
            return Err(io_err(format!(
                "failed to inspect existing snapshot target `{}`: {e}",
                path.display()
            )));
        }
    };
    let open = file.metadata().map_err(|e| {
        io_err(format!(
            "failed to stat snapshot target `{}`: {e}",
            path.display()
        ))
    })?;
    if !open.file_type().is_file() {
        return Err(control_err(format!(
            "`snapshot.path` `{raw}` is not a regular file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open.dev() != pre.dev() || open.ino() != pre.ino() {
            return Err(control_err(format!(
                "`snapshot.path` `{raw}` changed concurrently while validating"
            )));
        }
    }
    #[cfg(not(unix))]
    {
        if open.len() != pre.len() {
            return Err(control_err(format!(
                "`snapshot.path` `{raw}` changed concurrently while validating"
            )));
        }
    }
    let mut magic = [0u8; 8];
    let mut read = 0usize;
    while read < magic.len() {
        match file.read(&mut magic[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(io_err(format!(
                    "failed to read header of existing snapshot target `{}`: {e}",
                    path.display()
                )));
            }
        }
    }
    let is_scrim_snapshot = read == 8
        && matches!(
            &magic,
            b"SCRSNAP2" | b"SCRSNPT2" | b"SCRSNAP1" | b"SCRSNPT1"
        );
    if !is_scrim_snapshot {
        return Err(control_err(format!(
            "refusing to overwrite existing non-snapshot file `snapshot.path` `{raw}` (only missing files or existing Scrim snapshots may be written)"
        )));
    }
    Ok(())
}

fn read_snapshot_file_bounded(path: &Path) -> Result<Vec<u8>, Error> {
    let pre = fs::symlink_metadata(path)
        .map_err(|e| io_err(format!("failed to read snapshot `{}`: {e}", path.display())))?;
    if pre.file_type().is_symlink() {
        return Err(control_err(format!(
            "snapshot `{}` is a symlink (symlinks are forbidden)",
            path.display()
        )));
    }
    if !pre.file_type().is_file() {
        return Err(control_err(format!(
            "snapshot `{}` is not a regular file",
            path.display()
        )));
    }
    if pre.len() > MAX_SNAPSHOT_SLOTS_BYTES as u64 {
        return Err(Error::new(
            "E-SNAPSHOT",
            format!(
                "snapshot `{}` ({} B) exceeds maximum snapshot size ({MAX_SNAPSHOT_SLOTS_BYTES} B)",
                path.display(),
                pre.len()
            ),
        ));
    }
    // Note: without external `libc`/`rustix` crates, `std` does not expose portable OS/arch
    // `O_NOFOLLOW`/`O_NONBLOCK` flag constants for `OpenOptionsExt::custom_flags` (leaving a
    // residual concurrent FIFO-swap blocking window); we verify regular-file type & identity
    // immediately on the open handle below (`(dev, ino)` on Unix, length on non-Unix).
    let file = fs::File::open(path)
        .map_err(|e| io_err(format!("failed to open snapshot `{}`: {e}", path.display())))?;
    let open = file
        .metadata()
        .map_err(|e| io_err(format!("failed to stat snapshot `{}`: {e}", path.display())))?;
    if !open.file_type().is_file() {
        return Err(control_err(format!(
            "snapshot `{}` is not a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open.dev() != pre.dev() || open.ino() != pre.ino() {
            return Err(control_err(format!(
                "snapshot `{}` changed concurrently while opening",
                path.display()
            )));
        }
    }
    #[cfg(not(unix))]
    {
        if open.len() != pre.len() {
            return Err(control_err(format!(
                "snapshot `{}` changed concurrently while opening",
                path.display()
            )));
        }
    }
    let mut bytes = Vec::new();
    file.take(MAX_SNAPSHOT_SLOTS_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| io_err(format!("failed to read snapshot `{}`: {e}", path.display())))?;
    if bytes.len() > MAX_SNAPSHOT_SLOTS_BYTES {
        return Err(Error::new(
            "E-SNAPSHOT",
            format!(
                "snapshot `{}` exceeds maximum snapshot size ({MAX_SNAPSHOT_SLOTS_BYTES} B)",
                path.display()
            ),
        ));
    }
    Ok(bytes)
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_err(id: Value, rpc_code: i64, message: impl Into<String>, scrim_code: &str) -> Value {
    let msg = message.into();
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": rpc_code,
            "message": msg,
            "data": {
                "code": scrim_code,
            },
        },
    })
}

fn validate_rpc_id(id: &Value) -> bool {
    match id {
        Value::Null | Value::String(_) => true,
        Value::Number(n) => n.is_i64() || n.is_u64(),
        _ => false,
    }
}

struct RpcEnvelope {
    id: Option<Value>,
    method: String,
    params: Value,
}

enum EnvelopeError {
    /// Non-JSON frame (`-32700`), such as HTTP/1.x request lines or corrupt NDJSON.
    Parse(Value),
    /// Syntactically valid JSON that violates the JSON-RPC 2.0 envelope.
    Invalid(Option<Value>),
}

impl EnvelopeError {
    fn into_response(self) -> Option<Value> {
        match self {
            Self::Parse(resp) => Some(resp),
            Self::Invalid(resp) => resp,
        }
    }
}

/// Shared JSON-RPC 2.0 request/notification envelope parser used by both TCP control and MCP stdio.
/// Batch arrays are intentionally rejected for bounded single-frame DoS safety.
fn parse_jsonrpc_envelope(line: &str) -> Result<RpcEnvelope, EnvelopeError> {
    let parsed: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return Err(EnvelopeError::Parse(jsonrpc_err(
                Value::Null,
                -32700,
                format!("JSON parse error: {e}"),
                "E-CONTROL",
            )));
        }
    };
    let Some(obj) = parsed.as_object() else {
        return Err(EnvelopeError::Invalid(Some(jsonrpc_err(
            Value::Null,
            -32600,
            "invalid JSON-RPC request: expected JSON object (batch arrays are not supported)",
            "E-CONTROL",
        ))));
    };
    let id = match obj.get("id") {
        Some(v) if validate_rpc_id(v) => Some(v.clone()),
        Some(_) => {
            return Err(EnvelopeError::Invalid(Some(jsonrpc_err(
                Value::Null,
                -32600,
                "invalid JSON-RPC `id` (must be string, integer, or null)",
                "E-CONTROL",
            ))));
        }
        None => None,
    };
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(EnvelopeError::Invalid(Some(jsonrpc_err(
            id.unwrap_or(Value::Null),
            -32600,
            "invalid JSON-RPC request: expected `\"jsonrpc\": \"2.0\"`",
            "E-CONTROL",
        ))));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Err(EnvelopeError::Invalid(Some(jsonrpc_err(
            id.unwrap_or(Value::Null),
            -32600,
            "invalid JSON-RPC request: missing string `method`",
            "E-CONTROL",
        ))));
    };
    let params = match obj.get("params") {
        None | Some(Value::Null) => json!({}),
        Some(v) if v.is_object() => v.clone(),
        Some(_) => {
            return Err(EnvelopeError::Invalid(id.map(|req_id| {
                jsonrpc_err(
                    req_id,
                    -32602,
                    "invalid JSON-RPC `params`: expected JSON object",
                    "E-CONTROL",
                )
            })));
        }
    };
    Ok(RpcEnvelope {
        id,
        method: method.to_owned(),
        params,
    })
}

fn dispatch_envelope(state: &mut ControlState, env: RpcEnvelope) -> Option<Value> {
    let is_known = CONTROL_METHODS.iter().any(|(n, _, _)| *n == env.method);
    if !is_known {
        return env.id.map(|req_id| {
            let valid: Vec<&str> = CONTROL_METHODS.iter().map(|(n, _, _)| *n).collect();
            jsonrpc_err(
                req_id,
                -32601,
                format!(
                    "unknown control method `{}` (available: {valid:?})",
                    env.method
                ),
                "E-CONTROL",
            )
        });
    }

    match state.dispatch_method(&env.method, &env.params) {
        Ok(res) => env.id.map(|req_id| jsonrpc_ok(req_id, res)),
        Err(err) => {
            let rpc_code = if err.code == "E-CONTROL" {
                -32602
            } else {
                -32000
            };
            env.id
                .map(|req_id| jsonrpc_err(req_id, rpc_code, err.message, err.code))
        }
    }
}

/// Processes a single NDJSON JSON-RPC 2.0 request line against `state`.
///
/// Returns `None` for valid JSON-RPC notifications (no `"id"` key).
pub fn handle_request(state: &mut ControlState, line: &str) -> Option<Value> {
    match parse_jsonrpc_envelope(line) {
        Ok(env) => dispatch_envelope(state, env),
        Err(err) => err.into_response(),
    }
}

/// Binds a loopback TCP listener at `addr_str`, prints a single NDJSON ready line to stdout,
/// and serves sequential single-owner JSON-RPC 2.0 connections until `quit`.
pub fn serve_tcp(state: &mut ControlState, addr_str: &str) -> Result<(), Error> {
    let addr = validate_loopback_addr(addr_str)?;
    let listener = TcpListener::bind(addr).map_err(|e| {
        control_err(format!(
            "failed to bind loopback control socket `{addr}`: {e}"
        ))
    })?;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    serve_tcp_on_listener(state, listener, &mut lock)
}

/// Serves NDJSON JSON-RPC 2.0 over an already-bound loopback `TcpListener` using
/// [`DEFAULT_SERVER_IO_TIMEOUT_MS`] per-connection read/write timeouts, writing the startup
/// ready line to `ready_out`.
pub fn serve_tcp_on_listener<W: Write>(
    state: &mut ControlState,
    listener: TcpListener,
    ready_out: &mut W,
) -> Result<(), Error> {
    serve_tcp_on_listener_with_timeout(
        state,
        listener,
        ready_out,
        Duration::from_millis(DEFAULT_SERVER_IO_TIMEOUT_MS),
    )
}

/// Serves NDJSON JSON-RPC 2.0 over an already-bound loopback `TcpListener` with an explicit
/// per-connection socket read/write timeout so stalled clients are dropped without blocking
/// subsequent `ctl` / `attach` / `quit` requests.
pub fn serve_tcp_on_listener_with_timeout<W: Write>(
    state: &mut ControlState,
    listener: TcpListener,
    ready_out: &mut W,
    io_timeout: Duration,
) -> Result<(), Error> {
    if io_timeout.is_zero() {
        return Err(control_err("server `io_timeout` must be greater than zero"));
    }
    let local_addr = listener
        .local_addr()
        .map_err(|e| control_err(format!("failed to query local_addr: {e}")))?;
    if !local_addr.ip().is_loopback() {
        return Err(control_err(format!(
            "refusing non-loopback listener address `{local_addr}`"
        )));
    }
    let ready = json!({
        "ok": true,
        "event": "listening",
        "addr": local_addr.to_string(),
        "scenario": state.meta.scenario_path,
        "name": state.meta.scenario_name,
        "seed": state.sim.seed(),
        "tick_hz": state.meta.tick_hz,
        "tick": state.sim.tick(),
        "hash": state.sim.hash()?,
        "layout_id": state.sim.layout_id(),
    });
    write_ndjson_line(ready_out, &ready)?;

    while !state.quit_requested() {
        let (stream, _peer) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(control_err(format!("TCP accept error: {e}"))),
        };
        let _ = serve_tcp_connection(state, stream, io_timeout);
    }
    Ok(())
}

fn serve_tcp_connection(
    state: &mut ControlState,
    stream: TcpStream,
    io_timeout: Duration,
) -> Result<(), Error> {
    let _ = stream.set_nodelay(true);
    stream
        .set_read_timeout(Some(io_timeout))
        .map_err(|e| io_err(format!("set TCP read timeout: {e}")))?;
    stream
        .set_write_timeout(Some(io_timeout))
        .map_err(|e| io_err(format!("set TCP write timeout: {e}")))?;
    let mut writer = stream
        .try_clone()
        .map_err(|e| io_err(format!("clone TCP stream: {e}")))?;
    let mut reader = BufReader::new(stream);
    let mut seen_valid_frame = false;
    while !state.quit_requested() {
        match read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES) {
            Ok(LineRead::Eof) => break,
            Ok(LineRead::TooLong) => {
                let err = jsonrpc_err(
                    Value::Null,
                    -32600,
                    format!("request exceeds MAX_CONTROL_LINE_BYTES ({MAX_CONTROL_LINE_BYTES} B)"),
                    "E-CONTROL",
                );
                let _ = write_ndjson_line(&mut writer, &err);
                let _ = writer.shutdown(std::net::Shutdown::Write);
                break;
            }
            Ok(LineRead::Line(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                match parse_jsonrpc_envelope(&line) {
                    Ok(env) => {
                        seen_valid_frame = true;
                        if let Some(resp) = dispatch_envelope(state, env) {
                            write_ndjson_line(&mut writer, &resp)?;
                        }
                    }
                    Err(EnvelopeError::Parse(resp)) => {
                        // Immediately close on any non-JSON frame (including cross-origin HTTP
                        // POST/GET/OPTIONS request lines) so smuggled body lines are never read.
                        let _ = write_ndjson_line(&mut writer, &resp);
                        let _ = writer.shutdown(std::net::Shutdown::Write);
                        break;
                    }
                    Err(EnvelopeError::Invalid(resp)) => {
                        if let Some(resp) = resp {
                            if !seen_valid_frame {
                                let _ = write_ndjson_line(&mut writer, &resp);
                            } else {
                                write_ndjson_line(&mut writer, &resp)?;
                            }
                        }
                        if !seen_valid_frame {
                            let _ = writer.shutdown(std::net::Shutdown::Write);
                            break;
                        }
                    }
                }
            }
            Err(e) if e.code == "E-CONTROL" => {
                let err = jsonrpc_err(Value::Null, -32700, e.message, e.code);
                let _ = write_ndjson_line(&mut writer, &err);
                let _ = writer.shutdown(std::net::Shutdown::Write);
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Runs the MCP NDJSON stdio server (`2025-06-18` / `2025-03-26` / `2024-11-05`, no
/// `Content-Length` framing) over stdin/stdout until EOF or `scrim_quit`.
pub fn serve_mcp(state: &mut ControlState) -> Result<(), Error> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    serve_mcp_io(state, &mut reader, &mut writer)
}

/// Pure I/O MCP NDJSON loop (testable in-memory without touching process stdio).
pub fn serve_mcp_io<R: BufRead, W: Write>(
    state: &mut ControlState,
    reader: &mut R,
    writer: &mut W,
) -> Result<(), Error> {
    while !state.quit_requested() {
        match read_bounded_line(reader, MAX_CONTROL_LINE_BYTES) {
            Ok(LineRead::Eof) => break,
            Ok(LineRead::TooLong) => {
                let err = jsonrpc_err(
                    Value::Null,
                    -32600,
                    format!(
                        "MCP message exceeds MAX_CONTROL_LINE_BYTES ({MAX_CONTROL_LINE_BYTES} B)"
                    ),
                    "E-CONTROL",
                );
                write_ndjson_line(writer, &err)?;
                break;
            }
            Ok(LineRead::Line(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                if let Some(resp) = handle_mcp_line(state, &line) {
                    write_ndjson_line(writer, &resp)?;
                }
            }
            Err(e) if e.code == "E-CONTROL" => {
                let err = jsonrpc_err(Value::Null, -32700, e.message, e.code);
                write_ndjson_line(writer, &err)?;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn mcp_tools_list(include_output_schema: bool) -> Value {
    let mut tools = vec![
        json!({
            "name": "scrim_describe",
            "description": "Return reflected simulation schema, layout_id, stores, actions, commands, and control methods.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "scrim_status",
            "description": "Return current tick, elapsed_s, entity count, Sim::hash, layout_id, host_paused/sim_paused flags, and snapshot slots.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "scrim_pause",
            "description": "Pause stepping: `host` leaves Time::paused and Sim::hash untouched; `sim` sets time.paused = true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["host", "sim"] }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_resume",
            "description": "Clear host_paused and/or reflected time.paused.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["host", "sim", "all"] }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_step",
            "description": "Advance the live simulation deterministically by `ticks` fixed steps (1..=100000).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticks": { "type": "integer", "minimum": 1, "maximum": MAX_CONTROL_STEP_TICKS }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_get",
            "description": "Read one (`path`) or multiple (`paths`) reflected simulation paths.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "minLength": 1 },
                    "paths": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_CONTROL_GET_PATHS,
                        "items": { "type": "string", "minLength": 1 }
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_set",
            "description": "Set a reflected resource or component field with range and type validation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "minLength": 1 },
                    "value": {}
                },
                "required": ["path", "value"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_input",
            "description": "Inject a live input action value onto the current tick.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "minLength": 1 },
                    "value": { "type": "number" }
                },
                "required": ["action", "value"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_command",
            "description": "Enqueue a typed reflected command onto the current tick.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "minLength": 1 },
                    "data": { "type": "object" }
                },
                "required": ["name"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_snapshot",
            "description": "Capture a canonical snapshot into a named memory `slot`, confined non-hidden relative file `path` (refuses to overwrite existing non-snapshot files), or inline `hex: true` (<= 1 MiB).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slot": { "type": "string", "minLength": 1 },
                    "path": { "type": "string", "minLength": 1 },
                    "hex": { "type": "boolean", "const": true }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_restore",
            "description": "Restore the live simulation from a saved `slot`, confined non-hidden relative file `path`, or inline `hex` payload.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slot": { "type": "string", "minLength": 1 },
                    "path": { "type": "string", "minLength": 1 },
                    "hex": { "type": "string" }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_hash",
            "description": "Compute canonical Sim::hash (and optional per-section hashes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sections": { "type": "boolean" }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_quit",
            "description": "Gracefully terminate the live Scrim MCP session.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
    ];
    if include_output_schema {
        for tool in &mut tools {
            if let Some(obj) = tool.as_object_mut() {
                obj.insert("outputSchema".into(), json!({ "type": "object" }));
            }
        }
    }
    json!({ "tools": tools })
}

fn handle_mcp_line(state: &mut ControlState, line: &str) -> Option<Value> {
    let env = match parse_jsonrpc_envelope(line) {
        Ok(env) => env,
        Err(err) => return err.into_response(),
    };

    match (env.method.as_str(), env.id.as_ref()) {
        ("notifications/initialized" | "notifications/cancelled", None) => None,
        ("initialize", _) => {
            let requested = match env.params.get("protocolVersion") {
                None => MCP_PROTOCOL_VERSIONS[0],
                Some(Value::String(s)) => s.as_str(),
                Some(_) => {
                    return env.id.map(|req_id| {
                        jsonrpc_err(
                            req_id,
                            -32602,
                            "`initialize.protocolVersion` must be a string",
                            "E-CONTROL",
                        )
                    });
                }
            };
            let negotiated = MCP_PROTOCOL_VERSIONS
                .iter()
                .copied()
                .find(|v| *v == requested)
                .unwrap_or(MCP_PROTOCOL_VERSIONS[0]);
            state.mcp_protocol_version = negotiated;
            env.id.map(|req_id| {
                jsonrpc_ok(
                    req_id,
                    json!({
                        "protocolVersion": negotiated,
                        "capabilities": {
                            "tools": {},
                        },
                        "serverInfo": {
                            "name": "scrim",
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                    }),
                )
            })
        }
        ("ping", _) => env.id.map(|req_id| jsonrpc_ok(req_id, json!({}))),
        ("tools/list", _) => {
            let include_output_schema = state.mcp_protocol_version == "2025-06-18";
            env.id
                .map(|req_id| jsonrpc_ok(req_id, mcp_tools_list(include_output_schema)))
        }
        ("tools/call", _) => {
            let Some(pobj) = env.params.as_object() else {
                return env.id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        "`tools/call` expects object params",
                        "E-CONTROL",
                    )
                });
            };
            if let Err(e) = reject_unknown_params(pobj, &["name", "arguments"], "tools/call") {
                return env
                    .id
                    .map(|req_id| jsonrpc_err(req_id, -32602, e.message, e.code));
            }
            let Some(tool_name) = pobj.get("name").and_then(Value::as_str) else {
                return env.id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        "`tools/call` requires string `name`",
                        "E-CONTROL",
                    )
                });
            };
            let Some(core_method) = tool_name.strip_prefix("scrim_") else {
                return env.id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        format!("unknown MCP tool `{tool_name}` (expected `scrim_<method>`)"),
                        "E-CONTROL",
                    )
                });
            };
            if !CONTROL_METHODS.iter().any(|(n, _, _)| *n == core_method) {
                return env.id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        format!("unknown MCP tool `{tool_name}`"),
                        "E-CONTROL",
                    )
                });
            }
            let empty_args = json!({});
            let arguments = pobj.get("arguments").unwrap_or(&empty_args);
            let include_structured = state.mcp_protocol_version == "2025-06-18";
            let call_result = match state.dispatch_method(core_method, arguments) {
                Ok(val) => {
                    let text = serde_json::to_string(&val).unwrap_or_else(|_| "{}".into());
                    let mut m = Map::new();
                    m.insert("content".into(), json!([{ "type": "text", "text": text }]));
                    if include_structured {
                        m.insert("structuredContent".into(), val);
                    }
                    m.insert("isError".into(), Value::Bool(false));
                    Value::Object(m)
                }
                Err(err) => {
                    let err_obj = json!({
                        "ok": false,
                        "code": err.code,
                        "error": err.message,
                    });
                    let text = serde_json::to_string(&err_obj).unwrap_or_else(|_| "{}".into());
                    let mut m = Map::new();
                    m.insert("content".into(), json!([{ "type": "text", "text": text }]));
                    if include_structured {
                        m.insert("structuredContent".into(), err_obj);
                    }
                    m.insert("isError".into(), Value::Bool(true));
                    Value::Object(m)
                }
            };
            env.id.map(|req_id| jsonrpc_ok(req_id, call_result))
        }
        (other, _) => env.id.map(|req_id| {
            jsonrpc_err(
                req_id,
                -32601,
                format!("unsupported MCP method `{other}`"),
                "E-CONTROL",
            )
        }),
    }
}

fn write_ndjson_line<W: Write>(writer: &mut W, value: &Value) -> Result<(), Error> {
    let mut line = serde_json::to_string(value)
        .map_err(|e| control_err(format!("failed to serialize NDJSON frame: {e}")))?;
    line.push('\n');
    writer
        .write_all(line.as_bytes())
        .and_then(|()| writer.flush())
        .map_err(|e| io_err(format!("control stream write error: {e}")))
}

fn connect_loopback(addr_str: &str, timeout_ms: u64) -> Result<(SocketAddr, TcpStream), Error> {
    let addr = validate_loopback_addr(addr_str)?;
    if addr.port() == 0 {
        return Err(control_err(format!(
            "cannot connect to port 0 in `{addr}`: pass the concrete listening port printed by `scrim run --serve`"
        )));
    }
    if timeout_ms == 0 || timeout_ms > MAX_CONTROL_TIMEOUT_MS {
        return Err(usage(format!(
            "`--timeout-ms` must be in 1..={MAX_CONTROL_TIMEOUT_MS}, got {timeout_ms}"
        )));
    }
    let timeout = Duration::from_millis(timeout_ms);
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| control_err(format!("failed to connect to `{addr}`: {e}")))?;
    let _ = stream.set_nodelay(true);
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| control_err(format!("failed to configure read timeout: {e}")))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| control_err(format!("failed to configure write timeout: {e}")))?;
    Ok((addr, stream))
}

/// Sends a single JSON-RPC 2.0 request and reads its response.
///
/// Outer `Err` signals a fatal transport/framing/envelope error (caller must close socket);
/// inner `Ok(Err(e))` signals a well-formed JSON-RPC error object where the socket stays open.
fn rpc_roundtrip(
    writer: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    id: u64,
    method: &str,
    params: &Value,
) -> Result<Result<Value, Error>, Error> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    });
    write_ndjson_line(writer, &req)?;
    let line = match read_bounded_line(reader, MAX_CONTROL_LINE_BYTES)? {
        LineRead::Eof => {
            return Err(control_err(
                "control server closed connection before returning a response",
            ));
        }
        LineRead::TooLong => {
            return Err(control_err(format!(
                "control response exceeded MAX_CONTROL_LINE_BYTES ({MAX_CONTROL_LINE_BYTES} B)"
            )));
        }
        LineRead::Line(s) => s,
    };
    let resp: Value = serde_json::from_str(&line)
        .map_err(|e| control_err(format!("invalid JSON-RPC response from server: {e}")))?;
    let Some(obj) = resp.as_object() else {
        return Err(control_err(
            "invalid JSON-RPC response from server: expected JSON object",
        ));
    };
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(control_err(
            "invalid JSON-RPC response from server: missing `\"jsonrpc\": \"2.0\"`",
        ));
    }
    let has_result = obj.contains_key("result");
    let has_error = obj.contains_key("error");
    if has_result == has_error {
        return Err(control_err(
            "invalid JSON-RPC response from server: must contain exactly one of `result` or `error`",
        ));
    }

    let expected_id = json!(id);
    if let Some(err_val) = obj.get("error") {
        let Some(err_obj) = err_val.as_object() else {
            return Err(control_err(
                "invalid JSON-RPC response from server: `error` must be an object",
            ));
        };
        let rpc_code = err_obj.get("code").and_then(Value::as_i64);
        let allow_null_id = matches!(rpc_code, Some(-32700 | -32600));
        let got_id = obj.get("id");
        let id_ok = got_id == Some(&expected_id) || (allow_null_id && got_id == Some(&Value::Null));
        if !id_ok {
            return Err(control_err(format!(
                "JSON-RPC error response `id` mismatch: expected {id}, got {got_id:?}"
            )));
        }
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("control server error");
        let raw_code = err_obj
            .get("data")
            .and_then(|d| d.get("code"))
            .and_then(Value::as_str)
            .unwrap_or("E-CONTROL");
        let code = known_code_opt(raw_code).unwrap_or("E-CONTROL");
        return Ok(Err(Error::new(code, msg.to_owned())));
    }

    if obj.get("id") != Some(&expected_id) {
        return Err(control_err(format!(
            "JSON-RPC response `id` mismatch: expected {id}, got {:?}",
            obj.get("id")
        )));
    }
    Ok(Ok(obj.get("result").cloned().ok_or_else(|| {
        control_err("JSON-RPC response missing `result`")
    })?))
}

/// Executes a single one-shot JSON-RPC call against a running loopback Scrim server.
pub fn ctl_call(
    addr_str: &str,
    method: &str,
    params: Value,
    timeout_ms: u64,
) -> Result<Value, Error> {
    if method.trim().is_empty() {
        return Err(usage("`ctl` method name must not be empty"));
    }
    if !params.is_object() {
        return Err(usage("`ctl` params must be a JSON object"));
    }
    let (addr, stream) = connect_loopback(addr_str, timeout_ms)?;
    let mut writer = stream
        .try_clone()
        .map_err(|e| io_err(format!("clone TCP stream: {e}")))?;
    let mut reader = BufReader::new(stream);
    let result = rpc_roundtrip(&mut writer, &mut reader, 1, method, &params)??;
    Ok(json!({
        "ok": true,
        "addr": addr.to_string(),
        "method": method,
        "result": result,
    }))
}

/// Runs an interactive NDJSON REPL over stdin/stdout attached to a running loopback server.
pub fn attach_repl(addr_str: &str, timeout_ms: u64) -> Result<(), Error> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    attach_repl_io(addr_str, timeout_ms, &mut reader, &mut writer)
}

/// Testable I/O entrypoint for [`attach_repl`].
pub fn attach_repl_io<R: BufRead, W: Write>(
    addr_str: &str,
    timeout_ms: u64,
    input: &mut R,
    output: &mut W,
) -> Result<(), Error> {
    let (addr, stream) = connect_loopback(addr_str, timeout_ms)?;
    let mut tcp_w = stream
        .try_clone()
        .map_err(|e| io_err(format!("clone TCP stream: {e}")))?;
    let mut tcp_r = BufReader::new(stream);

    write_ndjson_line(
        output,
        &json!({
            "ok": true,
            "event": "attached",
            "addr": addr.to_string(),
            "hint": "Type commands (`status`, `step 10`, `get path`, `set path=val` or `set path = val`, `input act 1`, `pause [host|sim]`, `resume`, `snapshot slot=s1`, `restore slot=s1`, `hash`, `quit`, `exit`) or raw JSON `{\"method\":\"...\"}`.",
        }),
    )?;

    let mut next_id: u64 = 1;
    loop {
        let line = match read_bounded_line(input, MAX_CONTROL_LINE_BYTES)? {
            LineRead::Eof => break,
            LineRead::TooLong => {
                write_ndjson_line(
                    output,
                    &json!({
                        "ok": false,
                        "code": "E-CONTROL",
                        "error": format!("REPL line exceeds MAX_CONTROL_LINE_BYTES ({MAX_CONTROL_LINE_BYTES} B)"),
                    }),
                )?;
                break;
            }
            LineRead::Line(s) => s,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "exit" {
            write_ndjson_line(output, &json!({ "ok": true, "event": "detached" }))?;
            break;
        }
        if trimmed == "help" {
            let methods: Vec<Value> = CONTROL_METHODS
                .iter()
                .map(|(n, p, d)| json!({ "name": n, "params": p, "doc": d }))
                .collect();
            write_ndjson_line(output, &json!({ "ok": true, "methods": methods }))?;
            continue;
        }
        let (method, params) = match parse_repl_command(trimmed) {
            Ok(pair) => pair,
            Err(e) => {
                write_ndjson_line(
                    output,
                    &json!({ "ok": false, "code": e.code, "error": e.message }),
                )?;
                continue;
            }
        };
        let id = next_id;
        next_id = next_id.saturating_add(1);
        match rpc_roundtrip(&mut tcp_w, &mut tcp_r, id, &method, &params) {
            Ok(Ok(res)) => {
                write_ndjson_line(
                    output,
                    &json!({ "ok": true, "method": method, "result": res }),
                )?;
                if method == "quit" {
                    break;
                }
            }
            Ok(Err(rpc_err)) => {
                write_ndjson_line(
                    output,
                    &json!({ "ok": false, "code": rpc_err.code, "error": rpc_err.message }),
                )?;
            }
            Err(transport_err) => {
                write_ndjson_line(
                    output,
                    &json!({
                        "ok": false,
                        "code": transport_err.code,
                        "error": transport_err.message,
                        "disconnected": true,
                    }),
                )?;
                break;
            }
        }
    }
    Ok(())
}

fn parse_repl_command(line: &str) -> Result<(String, Value), Error> {
    if line.starts_with('{') {
        let v: Value = serde_json::from_str(line)
            .map_err(|e| usage(format!("invalid raw JSON command: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| usage("raw JSON command must be an object"))?;
        for k in obj.keys() {
            if k != "method" && k != "params" {
                return Err(usage(format!(
                    "unknown key `{k}` in raw JSON REPL command (allowed: `method`, `params`)"
                )));
            }
        }
        let method = obj
            .get("method")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| usage("raw JSON command requires string `method`"))?;
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
        if !params.is_object() {
            return Err(usage("raw JSON command `params` must be a JSON object"));
        }
        return Ok((method.to_owned(), params));
    }

    let mut parts = line.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let rest: Vec<&str> = parts.collect();
    match cmd {
        "describe" | "status" | "quit" => {
            if !rest.is_empty() {
                return Err(usage(format!("`{cmd}` takes no arguments")));
            }
            Ok((cmd.to_owned(), json!({})))
        }
        "pause" => match rest.as_slice() {
            [] => Ok(("pause".into(), json!({ "mode": "host" }))),
            [mode] => Ok(("pause".into(), json!({ "mode": mode }))),
            _ => Err(usage("usage: `pause [host|sim]`")),
        },
        "resume" => match rest.as_slice() {
            [] => Ok(("resume".into(), json!({ "mode": "all" }))),
            [mode] => Ok(("resume".into(), json!({ "mode": mode }))),
            _ => Err(usage("usage: `resume [host|sim|all]`")),
        },
        "step" => match rest.as_slice() {
            [] => Ok(("step".into(), json!({ "ticks": 1 }))),
            [n] => {
                let ticks: u64 = n
                    .parse()
                    .map_err(|_| usage(format!("`step` expects positive integer, got `{n}`")))?;
                Ok(("step".into(), json!({ "ticks": ticks })))
            }
            _ => Err(usage("usage: `step [ticks]`")),
        },
        "get" => match rest.as_slice() {
            [] => Err(usage("usage: `get <path> [path2 ...]`")),
            [one] => Ok(("get".into(), json!({ "path": one }))),
            many => Ok(("get".into(), json!({ "paths": many }))),
        },
        "set" => {
            const SET_USAGE: &str = "usage: `set <path> = <value>` (or `set <path>=<value>` / `set <path> <value>`; quote strings starting with `=`)";
            let tail = line.strip_prefix("set").map(str::trim).unwrap_or("");
            let eq_before_ws = match (tail.find('='), tail.find(char::is_whitespace)) {
                (Some(eq), Some(ws)) => eq < ws,
                (Some(_), None) => true,
                (None, _) => false,
            };
            if eq_before_ws {
                let Some((path, val_str)) = tail.split_once('=') else {
                    return Err(usage(SET_USAGE));
                };
                let p = path.trim();
                let v = val_str.trim();
                if p.is_empty() || v.is_empty() || v.starts_with('=') {
                    return Err(usage(SET_USAGE));
                }
                Ok((
                    "set".into(),
                    json!({ "path": p, "value": parse_cli_value(v)? }),
                ))
            } else {
                let mut sp = tail.splitn(2, char::is_whitespace);
                let Some(p) = sp.next().filter(|s| !s.is_empty()) else {
                    return Err(usage(SET_USAGE));
                };
                let Some(v) = sp.next().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Err(usage(SET_USAGE));
                };
                let v = if let Some(after_eq) = v.strip_prefix('=') {
                    let trimmed = after_eq.trim();
                    if trimmed.is_empty() || trimmed.starts_with('=') {
                        return Err(usage(SET_USAGE));
                    }
                    trimmed
                } else {
                    v
                };
                Ok((
                    "set".into(),
                    json!({ "path": p, "value": parse_cli_value(v)? }),
                ))
            }
        }
        "input" => match rest.as_slice() {
            [action, val_str] => {
                let v: f64 = val_str.parse().map_err(|_| {
                    usage(format!("`input` expects numeric value, got `{val_str}`"))
                })?;
                if !v.is_finite() {
                    return Err(usage("`input` value must be finite"));
                }
                Ok(("input".into(), json!({ "action": action, "value": v })))
            }
            _ => Err(usage("usage: `input <action> <value>`")),
        },
        "command" => {
            let tail = line.strip_prefix("command").map(str::trim).unwrap_or("");
            let mut sp = tail.splitn(2, char::is_whitespace);
            let Some(name) = sp.next().filter(|s| !s.is_empty()) else {
                return Err(usage("usage: `command <name> [json_data]`"));
            };
            let data = match sp.next().map(str::trim).filter(|s| !s.is_empty()) {
                None => json!({}),
                Some(raw_json) => serde_json::from_str(raw_json)
                    .map_err(|e| usage(format!("invalid command JSON data: {e}")))?,
            };
            Ok(("command".into(), json!({ "name": name, "data": data })))
        }
        "snapshot" => {
            let tail = line.strip_prefix("snapshot").map(str::trim).unwrap_or("");
            if tail == "hex" {
                Ok(("snapshot".into(), json!({ "hex": true })))
            } else if let Some(slot) = tail.strip_prefix("slot=") {
                Ok(("snapshot".into(), json!({ "slot": slot })))
            } else if let Some(path) = tail.strip_prefix("path=") {
                Ok(("snapshot".into(), json!({ "path": path })))
            } else {
                Err(usage("usage: `snapshot slot=<name> | path=<file> | hex`"))
            }
        }
        "restore" => {
            let tail = line.strip_prefix("restore").map(str::trim).unwrap_or("");
            if let Some(slot) = tail.strip_prefix("slot=") {
                Ok(("restore".into(), json!({ "slot": slot })))
            } else if let Some(path) = tail.strip_prefix("path=") {
                Ok(("restore".into(), json!({ "path": path })))
            } else if let Some(hex) = tail.strip_prefix("hex=") {
                Ok(("restore".into(), json!({ "hex": hex })))
            } else {
                Err(usage(
                    "usage: `restore slot=<name> | path=<file> | hex=<hex>`",
                ))
            }
        }
        "hash" => match rest.as_slice() {
            [] => Ok(("hash".into(), json!({ "sections": false }))),
            ["sections"] => Ok(("hash".into(), json!({ "sections": true }))),
            _ => Err(usage("usage: `hash [sections]`")),
        },
        other => Err(usage(format!(
            "unknown REPL command `{other}` (type `help` for available commands or send raw JSON `{{\"method\":...}}`)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "scrim_control_unit_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create unit temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn verify_confined_parents_detects_vanished_replaced_and_symlink_swapped_parent() {
        let root = TestTempDir::new("confined_root");
        let resolved = resolve_confined_snapshot_path(Some(root.path()), "sub/out.snap", true)
            .expect("resolve sub/out.snap");
        assert!(root.path().join("sub").is_dir());

        // Positive case: real directory intact matches resolved path.
        verify_confined_parents(Some(root.path()), "sub/out.snap", &resolved)
            .expect("intact parent dir verifies");

        // Mismatched expected resolved path is rejected (e.g. snapshot root swapped).
        let wrong_expected = resolved.parent().expect("parent").join("other.snap");
        let err = verify_confined_parents(Some(root.path()), "sub/out.snap", &wrong_expected)
            .expect_err("mismatched resolved path must fail");
        assert_eq!(err.code, "E-CONTROL");
        assert!(
            err.message.contains("resolved root changed concurrently"),
            "unexpected error: {err:?}"
        );

        // Concurrent deletion of parent directory must fail without recreating it.
        fs::remove_dir(root.path().join("sub")).expect("remove sub");
        let err = verify_confined_parents(Some(root.path()), "sub/out.snap", &resolved)
            .expect_err("vanished parent must fail");
        assert_eq!(err.code, "E-CONTROL");
        assert!(
            err.message.contains("vanished concurrently"),
            "unexpected error: {err:?}"
        );
        assert!(
            !root.path().join("sub").exists(),
            "verify_confined_parents must not recreate deleted parent"
        );

        // Parent replaced with a regular file must fail.
        fs::write(root.path().join("sub"), b"not a dir").expect("write blocker file");
        let err = verify_confined_parents(Some(root.path()), "sub/out.snap", &resolved)
            .expect_err("file parent must fail");
        assert_eq!(err.code, "E-CONTROL");
        assert!(
            err.message.contains("is not a directory"),
            "unexpected error: {err:?}"
        );
        fs::remove_file(root.path().join("sub")).expect("remove blocker file");

        // Unix symlink swap of parent directory to an external directory must fail and leave
        // the external directory completely untouched.
        #[cfg(unix)]
        {
            let outside = TestTempDir::new("confined_outside");
            std::os::unix::fs::symlink(outside.path(), root.path().join("sub"))
                .expect("symlink sub -> outside");
            let err = verify_confined_parents(Some(root.path()), "sub/out.snap", &resolved)
                .expect_err("symlinked parent must fail");
            assert_eq!(err.code, "E-CONTROL");
            assert!(
                err.message.contains("symlinked directory"),
                "unexpected error: {err:?}"
            );
            let outside_entries: Vec<_> = fs::read_dir(outside.path())
                .expect("read outside dir")
                .collect();
            assert!(
                outside_entries.is_empty(),
                "external directory must remain untouched"
            );
        }
    }

    #[test]
    fn issue_342_write_ndjson_line_single_write_short_write_and_error_handling() {
        enum Mode {
            Whole,
            ShortWithEintr { max_chunk: usize, eintr_left: usize },
            WriteZero,
            WriteErr,
            FlushErr,
        }

        struct RecordingWriter {
            mode: Mode,
            writes: Vec<Vec<u8>>,
            flushes: usize,
        }

        impl RecordingWriter {
            fn new(mode: Mode) -> Self {
                Self {
                    mode,
                    writes: Vec::new(),
                    flushes: 0,
                }
            }

            fn joined(&self) -> Vec<u8> {
                self.writes.iter().flatten().copied().collect()
            }
        }

        impl Write for RecordingWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                match &mut self.mode {
                    Mode::Whole | Mode::FlushErr => {
                        self.writes.push(buf.to_vec());
                        Ok(buf.len())
                    }
                    Mode::ShortWithEintr {
                        max_chunk,
                        eintr_left,
                    } => {
                        if *eintr_left > 0 {
                            *eintr_left -= 1;
                            return Err(std::io::Error::from(ErrorKind::Interrupted));
                        }
                        let n = buf.len().min(*max_chunk);
                        self.writes.push(buf[..n].to_vec());
                        Ok(n)
                    }
                    Mode::WriteZero => Ok(0),
                    Mode::WriteErr => Err(std::io::Error::from(ErrorKind::BrokenPipe)),
                }
            }

            fn flush(&mut self) -> std::io::Result<()> {
                self.flushes += 1;
                if matches!(self.mode, Mode::FlushErr) {
                    return Err(std::io::Error::from(ErrorKind::BrokenPipe));
                }
                Ok(())
            }
        }

        let payload = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "result": { "tick": 0, "ok": true, "note": "single-write-frame" },
        });
        let mut expected = serde_json::to_string(&payload).expect("serialize");
        expected.push('\n');

        // 1. Whole-buffer writer receives the complete JSON + '\n' frame in one write() + one flush().
        let mut whole = RecordingWriter::new(Mode::Whole);
        write_ndjson_line(&mut whole, &payload).expect("whole write");
        assert_eq!(whole.writes.len(), 1);
        assert_eq!(whole.flushes, 1);
        assert_eq!(whole.writes[0], expected.as_bytes());
        assert!(whole.writes[0].ends_with(b"\n"));

        // 2. Short-write + EINTR writer still reassembles the exact single-line frame + flushes once.
        let mut short = RecordingWriter::new(Mode::ShortWithEintr {
            max_chunk: 5,
            eintr_left: 2,
        });
        write_ndjson_line(&mut short, &payload).expect("short write");
        assert!(short.writes.len() > 1);
        assert_eq!(short.flushes, 1);
        assert_eq!(short.joined(), expected.as_bytes());

        // 3. WriteZero, write error, and flush error preserve E-IO error handling.
        for (label, mode) in [
            ("WriteZero", Mode::WriteZero),
            ("WriteErr", Mode::WriteErr),
            ("FlushErr", Mode::FlushErr),
        ] {
            let mut w = RecordingWriter::new(mode);
            let err = write_ndjson_line(&mut w, &payload).expect_err(&format!("{label} must fail"));
            assert_eq!(err.code, "E-IO", "{label} must map to E-IO: {err:?}");
            assert!(
                err.message.contains("control stream write error"),
                "unexpected message for {label}: {err:?}"
            );
        }
    }
}
