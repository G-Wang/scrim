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
use crate::game::known_code;
use scrim_core::{Error, MAX_JSON_DEPTH, Sim, Time, Value};
use serde_json::{Map, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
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
/// Maximum client socket timeout (`300_000` ms = 5 min).
pub const MAX_CONTROL_TIMEOUT_MS: u64 = 300_000;
/// Default ephemeral loopback bind address for bare `scrim run --serve`.
pub const DEFAULT_SERVE_ADDR: &str = "127.0.0.1:0";
/// Supported MCP protocol versions (NDJSON stdio transport).
pub const MCP_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];

/// Stable catalog of all 13 core live control methods (`name`, `params_summary`, `doc`).
pub const CONTROL_METHODS: &[(&str, &str, &str)] = &[
    (
        "describe",
        "{}",
        "Return reflected simulation schema, registered stores/actions/commands, and live control methods",
    ),
    (
        "status",
        "{}",
        "Return current tick, elapsed_s, entity count, canonical Sim::hash, host_paused/sim_paused flags, and snapshot slots",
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
        "Capture a canonical binary snapshot into a bounded memory slot, atomic file path, or inline hex (<= 1 MiB)",
    ),
    (
        "restore",
        "{ slot: \"...\" } | { path: \"...\" } | { hex: \"...\" }",
        "Atomically restore the live Sim from a named slot, regular snapshot file, or inline hex payload",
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
    /// Line exceeded `limit` bytes before `\n` (buffer was never grown past `limit`).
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

/// Reads at most `limit` bytes up to `\n` without unbounded allocation.
///
/// If a line exceeds `limit` bytes, stops buffering immediately and drains up to
/// `drain_cap` remaining bytes seeking `\n` before returning [`LineRead::TooLong`].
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
        if buf.len().saturating_add(chunk.len()) > limit {
            let chunk_len = chunk.len();
            reader.consume(chunk_len);
            // Drain remaining bytes of this oversized line up to a hard cap so framed stdio can recover or bail cleanly.
            let mut drained: usize = 0;
            let drain_cap = limit.saturating_mul(2).max(1024);
            while drained < drain_cap {
                let more = match reader.fill_buf() {
                    Ok([]) => break,
                    Ok(m) => m,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                };
                if let Some(nl) = more.iter().position(|&b| b == b'\n') {
                    reader.consume(nl + 1);
                    break;
                }
                let n = more.len();
                reader.consume(n);
                drained = drained.saturating_add(n);
            }
            return Ok(LineRead::TooLong);
        }
        let n = chunk.len();
        buf.extend_from_slice(chunk);
        reader.consume(n);
    }

    if buf.last() == Some(&b'\r') {
        buf.pop();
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
    pub seed: u64,
    pub tick_hz: u32,
    pub parallel: bool,
    pub schema_json: Value,
}

/// Single-owner mutable simulation session backing TCP JSON-RPC, MCP stdio, and tests.
pub struct ControlState {
    sim: Sim,
    meta: ControlMeta,
    host_paused: bool,
    slots: BTreeMap<String, Vec<u8>>,
    slots_bytes: usize,
    quit_requested: bool,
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
            "seed": self.meta.seed,
            "tick_hz": self.meta.tick_hz,
            "parallel": self.meta.parallel,
            "tick": self.sim.tick(),
            "elapsed_s": self.sim.try_elapsed()?,
            "entities": self.sim.world.live_entities(),
            "hash": self.sim.hash()?,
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
                    "seed": self.meta.seed,
                    "tick_hz": self.meta.tick_hz,
                    "parallel": self.meta.parallel,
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
                        let mut values = Map::with_capacity(arr.len());
                        for item in arr {
                            let path = item.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(
                                || {
                                    control_err(
                                        "every entry in `get.paths` must be a non-empty string",
                                    )
                                },
                            )?;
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
                let val = if raw == 0.0 { 0.0_f32 } else { raw as f32 };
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
            let bytes = self.sim.try_snapshot()?;
            let prev_len = self.slots.get(slot).map_or(0, Vec::len);
            if !self.slots.contains_key(slot) && self.slots.len() >= MAX_SNAPSHOT_SLOTS {
                return Err(control_err(format!(
                    "snapshot slot limit reached ({MAX_SNAPSHOT_SLOTS} slots); overwrite an existing slot"
                )));
            }
            let next_total = self
                .slots_bytes
                .saturating_sub(prev_len)
                .checked_add(bytes.len())
                .unwrap_or(usize::MAX);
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
            let path = Path::new(raw);
            validate_output_file_arg(path, "snapshot.path")?;
            let bytes = self.sim.try_snapshot()?;
            replace_file(path, &bytes)?;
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
            let bytes = read_snapshot_file_bounded(Path::new(raw))?;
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
    matches!(id, Value::Null | Value::Number(_) | Value::String(_))
}

/// Processes a single NDJSON JSON-RPC 2.0 request line against `state`.
///
/// Returns `None` for valid JSON-RPC notifications (no `"id"` key).
pub fn handle_request(state: &mut ControlState, line: &str) -> Option<Value> {
    let parsed: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_err(
                Value::Null,
                -32700,
                format!("JSON parse error: {e}"),
                "E-CONTROL",
            ));
        }
    };
    let Some(obj) = parsed.as_object() else {
        return Some(jsonrpc_err(
            Value::Null,
            -32600,
            "invalid JSON-RPC request: expected JSON object (batch arrays are not supported)",
            "E-CONTROL",
        ));
    };
    let id = match obj.get("id") {
        Some(v) if validate_rpc_id(v) => Some(v.clone()),
        Some(_) => {
            return Some(jsonrpc_err(
                Value::Null,
                -32600,
                "invalid JSON-RPC `id` (must be string, number, or null)",
                "E-CONTROL",
            ));
        }
        None => None,
    };
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(jsonrpc_err(
            id.unwrap_or(Value::Null),
            -32600,
            "invalid JSON-RPC request: expected `\"jsonrpc\": \"2.0\"`",
            "E-CONTROL",
        ));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(jsonrpc_err(
            id.unwrap_or(Value::Null),
            -32600,
            "invalid JSON-RPC request: missing string `method`",
            "E-CONTROL",
        ));
    };
    let default_params = json!({});
    let params = obj.get("params").unwrap_or(&default_params);
    if !params.is_object() && !params.is_null() {
        return id.map(|req_id| {
            jsonrpc_err(
                req_id,
                -32602,
                "invalid JSON-RPC `params`: expected JSON object",
                "E-CONTROL",
            )
        });
    }

    let is_known = CONTROL_METHODS.iter().any(|(n, _, _)| *n == method);
    if !is_known {
        return id.map(|req_id| {
            let valid: Vec<&str> = CONTROL_METHODS.iter().map(|(n, _, _)| *n).collect();
            jsonrpc_err(
                req_id,
                -32601,
                format!("unknown control method `{method}` (available: {valid:?})"),
                "E-CONTROL",
            )
        });
    }

    match state.dispatch_method(method, params) {
        Ok(res) => id.map(|req_id| jsonrpc_ok(req_id, res)),
        Err(err) => {
            let rpc_code = if err.code == "E-CONTROL" {
                -32602
            } else {
                -32000
            };
            id.map(|req_id| jsonrpc_err(req_id, rpc_code, err.message, err.code))
        }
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

/// Serves NDJSON JSON-RPC 2.0 over an already-bound loopback `TcpListener`, writing the
/// startup ready line to `ready_out`.
pub fn serve_tcp_on_listener<W: Write>(
    state: &mut ControlState,
    listener: TcpListener,
    ready_out: &mut W,
) -> Result<(), Error> {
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
        "seed": state.meta.seed,
        "tick_hz": state.meta.tick_hz,
        "tick": state.sim.tick(),
        "hash": state.sim.hash()?,
    });
    write_ndjson_line(ready_out, &ready)?;

    while !state.quit_requested() {
        let (stream, _peer) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(control_err(format!("TCP accept error: {e}"))),
        };
        let _ = serve_tcp_connection(state, stream);
    }
    Ok(())
}

fn serve_tcp_connection(state: &mut ControlState, stream: TcpStream) -> Result<(), Error> {
    let mut writer = stream
        .try_clone()
        .map_err(|e| io_err(format!("clone TCP stream: {e}")))?;
    let mut reader = BufReader::new(stream);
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
                break;
            }
            Ok(LineRead::Line(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                if let Some(resp) = handle_request(state, &line) {
                    write_ndjson_line(&mut writer, &resp)?;
                }
            }
            Err(e) if e.code == "E-CONTROL" => {
                let err = jsonrpc_err(Value::Null, -32700, e.message, e.code);
                let _ = write_ndjson_line(&mut writer, &err);
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Runs the MCP NDJSON stdio server (`2024-11-05` / `2025-03-26`, no `Content-Length` framing)
/// over stdin/stdout until EOF or `scrim_quit`.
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
        match read_bounded_line(reader, MAX_CONTROL_LINE_BYTES)? {
            LineRead::Eof => break,
            LineRead::TooLong => {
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
            LineRead::Line(line) => {
                if line.trim().is_empty() {
                    continue;
                }
                if let Some(resp) = handle_mcp_line(state, &line) {
                    write_ndjson_line(writer, &resp)?;
                }
            }
        }
    }
    Ok(())
}

fn mcp_tools_list() -> Value {
    let tools = vec![
        json!({
            "name": "scrim_describe",
            "description": "Return reflected simulation schema, stores, actions, commands, and control methods.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "scrim_status",
            "description": "Return current tick, elapsed_s, entity count, Sim::hash, host_paused/sim_paused flags, and snapshot slots.",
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
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } }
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
                    "path": { "type": "string" },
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
                    "action": { "type": "string" },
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
                    "name": { "type": "string" },
                    "data": {}
                },
                "required": ["name"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_snapshot",
            "description": "Capture a canonical snapshot into a named memory `slot`, atomic file `path`, or inline `hex: true` (<= 1 MiB).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slot": { "type": "string" },
                    "path": { "type": "string" },
                    "hex": { "type": "boolean" }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "scrim_restore",
            "description": "Restore the live simulation from a saved `slot`, regular file `path`, or inline `hex` payload.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slot": { "type": "string" },
                    "path": { "type": "string" },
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
    json!({ "tools": tools })
}

fn handle_mcp_line(state: &mut ControlState, line: &str) -> Option<Value> {
    let parsed: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_err(
                Value::Null,
                -32700,
                format!("JSON parse error: {e}"),
                "E-CONTROL",
            ));
        }
    };
    let Some(obj) = parsed.as_object() else {
        return Some(jsonrpc_err(
            Value::Null,
            -32600,
            "invalid MCP JSON-RPC message: expected object",
            "E-CONTROL",
        ));
    };
    let id = match obj.get("id") {
        Some(v) if validate_rpc_id(v) => Some(v.clone()),
        Some(_) => {
            return Some(jsonrpc_err(
                Value::Null,
                -32600,
                "invalid JSON-RPC `id`",
                "E-CONTROL",
            ));
        }
        None => None,
    };
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(jsonrpc_err(
            id.unwrap_or(Value::Null),
            -32600,
            "expected `\"jsonrpc\": \"2.0\"`",
            "E-CONTROL",
        ));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(jsonrpc_err(
            id.unwrap_or(Value::Null),
            -32600,
            "missing string `method`",
            "E-CONTROL",
        ));
    };
    let default_params = json!({});
    let params = obj.get("params").unwrap_or(&default_params);
    if !params.is_object() && !params.is_null() {
        return id.map(|req_id| {
            jsonrpc_err(
                req_id,
                -32602,
                "invalid MCP JSON-RPC `params`: expected JSON object",
                "E-CONTROL",
            )
        });
    }

    match method {
        "notifications/initialized" | "notifications/cancelled" => None,
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(MCP_PROTOCOL_VERSIONS[0]);
            let negotiated = if MCP_PROTOCOL_VERSIONS.contains(&requested) {
                requested
            } else {
                MCP_PROTOCOL_VERSIONS[0]
            };
            id.map(|req_id| {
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
        "ping" => id.map(|req_id| jsonrpc_ok(req_id, json!({}))),
        "tools/list" => id.map(|req_id| jsonrpc_ok(req_id, mcp_tools_list())),
        "tools/call" => {
            let Some(pobj) = params.as_object() else {
                return id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        "`tools/call` expects object params",
                        "E-CONTROL",
                    )
                });
            };
            if let Err(e) = reject_unknown_params(pobj, &["name", "arguments"], "tools/call") {
                return id.map(|req_id| jsonrpc_err(req_id, -32602, e.message, e.code));
            }
            let Some(tool_name) = pobj.get("name").and_then(Value::as_str) else {
                return id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        "`tools/call` requires string `name`",
                        "E-CONTROL",
                    )
                });
            };
            let Some(core_method) = tool_name.strip_prefix("scrim_") else {
                return id.map(|req_id| {
                    jsonrpc_err(
                        req_id,
                        -32602,
                        format!("unknown MCP tool `{tool_name}` (expected `scrim_<method>`)"),
                        "E-CONTROL",
                    )
                });
            };
            if !CONTROL_METHODS.iter().any(|(n, _, _)| *n == core_method) {
                return id.map(|req_id| {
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
            let call_result = match state.dispatch_method(core_method, arguments) {
                Ok(val) => {
                    let text = serde_json::to_string(&val).unwrap_or_else(|_| "{}".into());
                    json!({
                        "content": [{ "type": "text", "text": text }],
                        "structuredContent": val,
                        "isError": false,
                    })
                }
                Err(err) => {
                    let err_obj = json!({
                        "ok": false,
                        "code": err.code,
                        "error": err.message,
                    });
                    let text = serde_json::to_string(&err_obj).unwrap_or_else(|_| "{}".into());
                    json!({
                        "content": [{ "type": "text", "text": text }],
                        "structuredContent": err_obj,
                        "isError": true,
                    })
                }
            };
            id.map(|req_id| jsonrpc_ok(req_id, call_result))
        }
        other => id.map(|req_id| {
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
    let line = serde_json::to_string(value)
        .map_err(|e| control_err(format!("failed to serialize NDJSON frame: {e}")))?;
    writer
        .write_all(line.as_bytes())
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
        .map_err(|e| io_err(format!("control stream write error: {e}")))
}

fn connect_loopback(addr_str: &str, timeout_ms: u64) -> Result<(SocketAddr, TcpStream), Error> {
    let addr = validate_loopback_addr(addr_str)?;
    if timeout_ms == 0 || timeout_ms > MAX_CONTROL_TIMEOUT_MS {
        return Err(usage(format!(
            "`--timeout-ms` must be in 1..={MAX_CONTROL_TIMEOUT_MS}, got {timeout_ms}"
        )));
    }
    let timeout = Duration::from_millis(timeout_ms);
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| control_err(format!("failed to connect to `{addr}`: {e}")))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| control_err(format!("failed to configure read timeout: {e}")))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| control_err(format!("failed to configure write timeout: {e}")))?;
    Ok((addr, stream))
}

fn rpc_roundtrip(
    writer: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    id: u64,
    method: &str,
    params: &Value,
) -> Result<Value, Error> {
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
    if resp.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(control_err(
            "invalid JSON-RPC response from server: missing `\"jsonrpc\": \"2.0\"`",
        ));
    }
    if let Some(err_obj) = resp.get("error").and_then(Value::as_object) {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("control server error");
        let raw_code = err_obj
            .get("data")
            .and_then(|d| d.get("code"))
            .and_then(Value::as_str)
            .unwrap_or("E-CONTROL");
        let code = if raw_code == "E-CONTROL" {
            "E-CONTROL"
        } else {
            let known = known_code(raw_code);
            if known == "E-RUNNER" && raw_code != "E-RUNNER" {
                "E-CONTROL"
            } else {
                known
            }
        };
        return Err(Error::new(code, msg.to_owned()));
    }
    if resp.get("id") != Some(&json!(id)) {
        return Err(control_err(format!(
            "JSON-RPC response `id` mismatch: expected {id}, got {:?}",
            resp.get("id")
        )));
    }
    resp.get("result")
        .cloned()
        .ok_or_else(|| control_err("JSON-RPC response missing `result`"))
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
    let result = rpc_roundtrip(&mut writer, &mut reader, 1, method, &params)?;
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
            "hint": "Type commands (`status`, `step 10`, `get path`, `set path=val`, `input act 1`, `pause [host|sim]`, `resume`, `snapshot slot=s1`, `restore slot=s1`, `hash`, `quit`, `exit`) or raw JSON `{\"method\":\"...\"}`.",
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
            Ok(res) => {
                write_ndjson_line(
                    output,
                    &json!({ "ok": true, "method": method, "result": res }),
                )?;
                if method == "quit" {
                    break;
                }
            }
            Err(e) => {
                write_ndjson_line(
                    output,
                    &json!({ "ok": false, "code": e.code, "error": e.message }),
                )?;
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
            let tail = line.strip_prefix("set").map(str::trim).unwrap_or("");
            if let Some((path, val_str)) = tail.split_once('=') {
                let p = path.trim();
                if p.is_empty() {
                    return Err(usage("usage: `set <path>=<value>`"));
                }
                Ok((
                    "set".into(),
                    json!({ "path": p, "value": parse_cli_value(val_str.trim())? }),
                ))
            } else {
                let mut sp = tail.splitn(2, char::is_whitespace);
                let Some(p) = sp.next().filter(|s| !s.is_empty()) else {
                    return Err(usage("usage: `set <path>=<value>`"));
                };
                let Some(v) = sp.next().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Err(usage("usage: `set <path>=<value>`"));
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
        "snapshot" => match rest.as_slice() {
            ["hex"] => Ok(("snapshot".into(), json!({ "hex": true }))),
            [kv] => {
                if let Some(slot) = kv.strip_prefix("slot=") {
                    Ok(("snapshot".into(), json!({ "slot": slot })))
                } else if let Some(path) = kv.strip_prefix("path=") {
                    Ok(("snapshot".into(), json!({ "path": path })))
                } else {
                    Err(usage("usage: `snapshot slot=<name> | path=<file> | hex`"))
                }
            }
            _ => Err(usage("usage: `snapshot slot=<name> | path=<file> | hex`")),
        },
        "restore" => match rest.as_slice() {
            [kv] => {
                if let Some(slot) = kv.strip_prefix("slot=") {
                    Ok(("restore".into(), json!({ "slot": slot })))
                } else if let Some(path) = kv.strip_prefix("path=") {
                    Ok(("restore".into(), json!({ "path": path })))
                } else if let Some(hex) = kv.strip_prefix("hex=") {
                    Ok(("restore".into(), json!({ "hex": hex })))
                } else {
                    Err(usage(
                        "usage: `restore slot=<name> | path=<file> | hex=<hex>`",
                    ))
                }
            }
            _ => Err(usage(
                "usage: `restore slot=<name> | path=<file> | hex=<hex>`",
            )),
        },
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
