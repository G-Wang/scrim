//! Scripted scenario inputs ([`Script`]) and schema-checked deterministic input
//! recordings ([`InputRecord`], [`InputEntry`], [`Sim::record`], [`Sim::replay`]).
//!
//! Compact scenario lines (`action`/`value`, `set`, `press`/`hold`, `command`/`data`)
//! expand into the exact same [`InputEvent`] and [`Command`] streams recorded from
//! live runs, so replays and hashes are identical regardless of input source.

use crate::commands::Command;
use crate::sim::{App, Config, InputEvent, Sim};
use crate::{Error, Value};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptLine {
    tick: u64,
    action: Option<String>,
    value: Option<f32>,
    #[serde(default)]
    set: BTreeMap<String, f32>,
    press: Option<OneOrMany>,
    hold: Option<u64>,
    command: Option<String>,
    data: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

fn parse_command_line(l: &ScriptLine) -> Result<Option<Command>, String> {
    match (&l.command, &l.data) {
        (None, None) => Ok(None),
        (None, Some(_)) => Err(format!(
            "input at tick {}: `data` is a command payload: specify `command = \"...\"`",
            l.tick
        )),
        (Some(_), _)
            if l.action.is_some()
                || l.value.is_some()
                || !l.set.is_empty()
                || l.press.is_some()
                || l.hold.is_some() =>
        {
            Err(format!(
                "input at tick {}: a `command` line holds only `tick`, `command`, and `data`",
                l.tick
            ))
        }
        (Some(name), data) => {
            if name.is_empty() {
                return Err(format!(
                    "input at tick {}: `command` name must not be empty",
                    l.tick
                ));
            }
            Ok(Some(Command {
                tick: l.tick,
                from: 0,
                name: name.clone(),
                data: data.clone().unwrap_or_else(|| serde_json::json!({})),
            }))
        }
    }
}

fn expand_level_line(l: ScriptLine) -> Result<Vec<InputEvent>, String> {
    let mut out = Vec::new();
    match (l.action, l.value) {
        (Some(a), Some(v)) => {
            if a.is_empty() {
                return Err(format!(
                    "input at tick {}: `action` name must not be empty",
                    l.tick
                ));
            }
            if !v.is_finite() {
                return Err(format!(
                    "input at tick {}: action `{a}` requires finite value, got {v}",
                    l.tick
                ));
            }
            out.push(InputEvent {
                tick: l.tick,
                action: a,
                value: if v == 0.0 { 0.0 } else { v },
            });
        }
        (None, None) => {}
        _ => {
            return Err(format!(
                "input at tick {}: `action` and `value` must be given together",
                l.tick
            ));
        }
    }
    for (a, v) in l.set {
        if a.is_empty() {
            return Err(format!(
                "input at tick {}: `set` action name must not be empty",
                l.tick
            ));
        }
        if !v.is_finite() {
            return Err(format!(
                "input at tick {}: `set.{a}` requires finite value, got {v}",
                l.tick
            ));
        }
        out.push(InputEvent {
            tick: l.tick,
            action: a,
            value: if v == 0.0 { 0.0 } else { v },
        });
    }
    let press = match l.press {
        Some(OneOrMany::One(a)) => vec![a],
        Some(OneOrMany::Many(v)) => {
            if v.is_empty() {
                return Err(format!(
                    "input at tick {}: `press` list must not be empty",
                    l.tick
                ));
            }
            v
        }
        None if l.hold.is_some() => {
            return Err(format!("input at tick {}: `hold` requires `press`", l.tick));
        }
        None => Vec::new(),
    };
    if !press.is_empty() {
        let hold = match l.hold {
            Some(0) => {
                return Err(format!(
                    "input at tick {}: `hold` must be >= 1 tick",
                    l.tick
                ));
            }
            Some(h) => h,
            None => 1,
        };
        let release_tick = l.tick.checked_add(hold).ok_or_else(|| {
            format!(
                "input at tick {}: tick + hold ({hold}) overflows u64",
                l.tick
            )
        })?;
        for a in &press {
            if a.is_empty() {
                return Err(format!(
                    "input at tick {}: `press` action name must not be empty",
                    l.tick
                ));
            }
            out.push(InputEvent {
                tick: l.tick,
                action: a.clone(),
                value: 1.0,
            });
        }
        for a in press {
            out.push(InputEvent {
                tick: release_tick,
                action: a,
                value: 0.0,
            });
        }
    }
    if out.is_empty() {
        return Err(format!(
            "input at tick {}: nothing to do (give `action`+`value`, `set`, `press`, or `command`)",
            l.tick
        ));
    }
    Ok(out)
}

/// Expanded scenario input script combining scalar [`InputEvent`]s and typed
/// [`Command`]s, each stably sorted by tick.
///
/// Deserializes directly from TOML/JSON arrays of compact scenario lines:
/// ```toml
/// input = [
///   { tick = 0, action = "throttle", value = 0.75 },
///   { tick = 10, set = { aim_x = 0.5 }, press = "fire", hold = 3 },
///   { tick = 20, command = "order", data = { amount = 2 } },
/// ]
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Script {
    pub inputs: Vec<InputEvent>,
    pub commands: Vec<Command>,
}

impl<'de> Deserialize<'de> for Script {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let mut level_lines = Vec::new();
        let mut commands = Vec::new();
        for l in Vec::<ScriptLine>::deserialize(d)? {
            match parse_command_line(&l).map_err(serde::de::Error::custom)? {
                Some(c) => commands.push(c),
                None => level_lines.push(l),
            }
        }
        commands.sort_by_key(|c| c.tick);
        let inputs = expand_level_lines(level_lines).map_err(serde::de::Error::custom)?;
        Ok(Self { inputs, commands })
    }
}

fn expand_level_lines(lines: Vec<ScriptLine>) -> Result<Vec<InputEvent>, String> {
    // Group press intervals per action and sweep in O(N log N) to reject any
    // overlapping or touching holds (including duplicate actions within one line).
    let mut intervals: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for l in &lines {
        let names: Vec<&str> = match &l.press {
            Some(OneOrMany::One(a)) => vec![a.as_str()],
            Some(OneOrMany::Many(v)) => v.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        if names.is_empty() {
            continue;
        }
        let hold = match l.hold {
            Some(0) => {
                return Err(format!(
                    "input at tick {}: `hold` must be >= 1 tick",
                    l.tick
                ));
            }
            Some(h) => h,
            None => 1,
        };
        let end = l.tick.checked_add(hold).ok_or_else(|| {
            format!(
                "input at tick {}: tick + hold ({hold}) overflows u64",
                l.tick
            )
        })?;
        for a in names {
            intervals
                .entry(a.to_string())
                .or_default()
                .push((l.tick, end));
        }
    }
    for (action, mut spans) in intervals {
        spans.sort_unstable();
        for w in spans.windows(2) {
            let (from_a, to_a) = w[0];
            let (from_b, _) = w[1];
            if from_b <= to_a {
                return Err(format!(
                    "input at tick {from_b}: `{action}` is pressed while its press at tick {from_a} is held until tick {to_a}; press it again after tick {to_a}"
                ));
            }
        }
    }
    let mut out = Vec::new();
    for l in lines {
        out.extend(expand_level_line(l)?);
    }
    out.sort_by_key(|e| e.tick);
    Ok(out)
}

/// One entry in a recorded simulation input stream: either a scalar action change
/// or a typed reflected command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InputEntry {
    Level(InputEvent),
    Command(Command),
}

/// Self-describing replay log recorded from a [`Sim`] run via [`Sim::record`].
///
/// Captures the 64-bit `Sim::input_schema` fingerprint, root `seed`, fixed
/// `tick_hz`, and every scalar input and typed command in canonical tick order.
/// [`InputRecord::check`] refuses to replay into a simulation with a mismatched
/// schema, tick rate, or seed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputRecord {
    /// `Sim::input_schema()` formatted as 16 lowercase hex digits.
    pub schema: String,
    pub seed: u64,
    pub tick_hz: u32,
    pub entries: Vec<InputEntry>,
}

impl InputRecord {
    /// Converts this recorded stream into a [`Script`] suitable for [`Config`].
    pub fn script(&self) -> Script {
        let mut s = Script::default();
        for e in &self.entries {
            match e {
                InputEntry::Level(l) => s.inputs.push(l.clone()),
                InputEntry::Command(c) => s.commands.push(c.clone()),
            }
        }
        s
    }

    /// Parses and validates a JSON input record string.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let rec: Self = serde_json::from_str(text).map_err(|e| {
            Error::path(format!(
                "not a valid Scrim input record ({e}): expected {{\"schema\": \"<16 hex digits>\", \"seed\": N, \"tick_hz\": N, \"entries\": [...]}}"
            ))
        })?;
        if rec.schema.len() != 16
            || !rec
                .schema
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(Error::path(format!(
                "input record `schema` must be 16 lowercase hex digits, got `{}`",
                rec.schema
            )));
        }
        if rec.tick_hz == 0 {
            return Err(Error::path("input record `tick_hz` must be > 0"));
        }
        for e in &rec.entries {
            if let InputEntry::Level(ev) = e
                && !ev.value.is_finite()
            {
                return Err(Error::path(format!(
                    "input record entry `{}` at tick {} has non-finite value {}",
                    ev.action, ev.tick, ev.value
                )));
            }
        }
        Ok(rec)
    }

    /// Verifies that this record matches `app`'s tick rate and input schema
    /// prior to constructing a `Sim` or running startup systems.
    pub fn check_app(&self, app: &App) -> Result<(), Error> {
        let have = format!("{:016x}", app.input_schema());
        let bad = |what: String| {
            Err(Error::path(format!(
                "recorded input does not fit this simulation: {what}"
            )))
        };
        if self.tick_hz != app.tick_hz {
            return bad(format!(
                "recorded at tick_hz {}, simulation runs at {} Hz",
                self.tick_hz, app.tick_hz
            ));
        }
        if self.schema != have {
            return bad(format!(
                "recorded input schema is {}, this build's is {have} (actions or command schemas changed; record the run again)",
                self.schema
            ));
        }
        Ok(())
    }

    /// Verifies that this record matches `sim`'s tick rate, input schema, and seed.
    pub fn check(&self, sim: &Sim) -> Result<(), Error> {
        let have = format!("{:016x}", sim.input_schema());
        let bad = |what: String| {
            Err(Error::path(format!(
                "recorded input does not fit this simulation: {what}"
            )))
        };
        if self.tick_hz != sim.tick_hz() {
            return bad(format!(
                "recorded at tick_hz {}, simulation runs at {} Hz",
                self.tick_hz,
                sim.tick_hz()
            ));
        }
        if self.schema != have {
            return bad(format!(
                "recorded input schema is {}, this build's is {have} (actions or command schemas changed; record the run again)",
                self.schema
            ));
        }
        if self.seed != sim.seed() {
            return bad(format!(
                "recorded with seed {}, simulation has seed {}",
                self.seed,
                sim.seed()
            ));
        }
        Ok(())
    }
}

impl Sim {
    /// Captures all scalar inputs and typed commands fed so far (both scripted
    /// and live) into a self-describing [`InputRecord`].
    ///
    /// Within each tick, scalar inputs precede commands while preserving exact
    /// submission order within each stream. After a cross-timeline
    /// [`Self::restore`], stale logs from the prior timeline are cleared so
    /// only ticks `>= restored_tick` appear in the returned record.
    pub fn record(&self) -> InputRecord {
        let mut entries: Vec<(u64, u8, InputEntry)> = self
            .input_log()
            .iter()
            .map(|e| (e.tick, 0, InputEntry::Level(e.clone())))
            .collect();
        entries.extend(
            self.command_log()
                .iter()
                .map(|c| (c.tick, 1, InputEntry::Command(c.clone()))),
        );
        entries.sort_by_key(|e| (e.0, e.1));
        InputRecord {
            schema: format!("{:016x}", self.input_schema()),
            seed: self.seed(),
            tick_hz: self.tick_hz(),
            entries: entries.into_iter().map(|e| e.2).collect(),
        }
    }

    /// Checks `record` against `app`'s tick rate and input schema BEFORE running
    /// startup systems, builds a fresh simulation, and replays `ticks` fixed
    /// steps to reproduce the recorded run bit-for-bit.
    pub fn replay(
        app: &App,
        record: &InputRecord,
        sets: Vec<(String, Value)>,
        ticks: u64,
    ) -> Result<Sim, Error> {
        record.check_app(app)?;
        let script = record.script();
        let cfg = Config {
            seed: record.seed,
            sets,
            inputs: script.inputs,
            commands: script.commands,
            ..Config::default()
        };
        let mut sim = app.build(&cfg)?;
        record.check(&sim)?;
        sim.steps(ticks)?;
        Ok(sim)
    }
}
