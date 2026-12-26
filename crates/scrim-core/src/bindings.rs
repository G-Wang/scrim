//! Data-driven TOML input bindings mapping named device inputs (keyboard keys,
//! mouse buttons/motion/wheel, and controller buttons/axes) to simulation
//! actions and commands.
//!
//! Bindings run on the host/presentation side and emit normalized action levels,
//! deltas, and typed commands into any [`Sink`] (such as [`Sim`] or [`Levels`]),
//! keeping hardware devices completely decoupled from deterministic simulation
//! replays. All maps/sets use `BTreeMap`/`BTreeSet` and all float shaping uses
//! `scrim_math::dmath`.

use crate::sim::Sim;
use crate::{Error, Value};
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const MOUSE_KINDS: [&str; 6] = ["x", "y", "dx", "dy", "wheel", "wheel_x"];

/// Analog axis response curve bound to an action.
#[derive(Deserialize, Serialize, Clone, Debug, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AxisBind {
    /// Input identifier: e.g. `"Pad.LeftX"`, `"Wheel2.Throttle"`, or half-axis `"Pad.LeftY+"`.
    pub input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadzone: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curve: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centre: Option<f32>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub invert: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl AxisBind {
    /// Creates a default axis binding for `input`.
    pub fn new(input: &str) -> Self {
        Self {
            input: input.to_string(),
            ..Self::default()
        }
    }

    /// Default deadzone by control type (sticks `0.15`, steering wheel `0.0`, triggers/pedals `0.02`).
    pub fn default_deadzone(input: &str) -> f32 {
        let name = input
            .rsplit('.')
            .next()
            .unwrap_or(input)
            .trim_end_matches(['+', '-']);
        match name {
            "LeftX" | "LeftY" | "RightX" | "RightY" => 0.15,
            "Steer" => 0.0,
            _ => 0.02,
        }
    }

    /// Applies centre offset, range scaling, deadzone, outer cap, power curve,
    /// sign, scale, and inversion deterministically using `scrim_math::dmath`.
    pub fn apply(&self, raw: f32) -> f32 {
        if !raw.is_finite() {
            return 0.0;
        }
        let centre = self.centre.filter(|v| v.is_finite()).unwrap_or(0.0);
        let range = dmath::max(self.range.filter(|v| v.is_finite()).unwrap_or(1.0), 0.01);
        let v = (raw - centre) / range;
        let dz_raw = self
            .deadzone
            .filter(|x| x.is_finite())
            .unwrap_or_else(|| Self::default_deadzone(&self.input));
        let dz = dmath::clamp(dz_raw, 0.0, 0.95);
        let outer_raw = self.outer.filter(|x| x.is_finite()).unwrap_or(1.0);
        let outer = dmath::clamp(outer_raw, dz + 0.01, 1.0);
        let m = v.abs();
        if m <= dz {
            return 0.0;
        }
        let t = dmath::min((m - dz) / (outer - dz), 1.0);
        let curve = dmath::clamp(
            self.curve.filter(|x| x.is_finite()).unwrap_or(1.0),
            0.2,
            5.0,
        );
        let curved = if curve == 1.0 {
            t
        } else {
            dmath::powf(t, curve)
        };
        let scale = self.scale.filter(|x| x.is_finite()).unwrap_or(1.0)
            * if self.invert { -1.0 } else { 1.0 };
        let out = curved * v.signum() * scale;
        if out.is_finite() { out } else { 0.0 }
    }
}

#[derive(Deserialize, Serialize, Clone, Debug, Default, PartialEq)]
#[serde(deny_unknown_fields)]
struct ActionBinding {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "one_or_many"
    )]
    context: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    positive: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    negative: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mouse: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    axes: Vec<AxisBind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rate: Option<f32>,
}

impl ActionBinding {
    fn is_delta(&self) -> bool {
        self.mouse
            .as_deref()
            .is_some_and(|m| !matches!(m, "x" | "y"))
            || self.rate.is_some()
    }

    fn is_cursor(&self) -> bool {
        matches!(self.mouse.as_deref(), Some("x" | "y"))
    }
}

fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(s) => vec![s],
        OneOrMany::Many(v) => v,
    })
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(deny_unknown_fields)]
struct CommandBinding {
    keys: Vec<String>,
    #[serde(default)]
    data: serde_json::Map<String, Value>,
}

impl CommandBinding {
    fn payload(&self) -> Value {
        Value::Object(self.data.clone())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingsFile {
    #[serde(default)]
    action: BTreeMap<String, ActionBinding>,
    #[serde(default)]
    command: BTreeMap<String, CommandBinding>,
}

fn check_binding(name: &str, b: &ActionBinding) -> Result<(), Error> {
    for (field, list) in [
        ("keys", &b.keys),
        ("positive", &b.positive),
        ("negative", &b.negative),
        ("context", &b.context),
    ] {
        if list.iter().any(|s| s.is_empty()) {
            return Err(Error::path(format!(
                "bindings: action `{name}`: `{field}` must not contain empty strings"
            )));
        }
    }
    if let Some(m) = &b.mouse {
        if !MOUSE_KINDS.contains(&m.as_str()) {
            return Err(Error::path(format!(
                "bindings: action `{name}`: unknown mouse input `{m}` (expected one of {MOUSE_KINDS:?})"
            )));
        }
        let cursor = matches!(m.as_str(), "x" | "y");
        if cursor
            && (!b.keys.is_empty()
                || !b.positive.is_empty()
                || !b.negative.is_empty()
                || !b.axes.is_empty()
                || b.rate.is_some())
        {
            return Err(Error::path(format!(
                "bindings: action `{name}`: cursor mouse `{m}` cannot be combined with keys, axes, or rate"
            )));
        }
    } else if b.scale.is_some() {
        return Err(Error::path(format!(
            "bindings: action `{name}`: `scale` only applies to `mouse` bindings (use `axes[].scale` or `rate` for keys/axes)"
        )));
    }
    if let Some(s) = b.scale
        && !s.is_finite()
    {
        return Err(Error::path(format!(
            "bindings: action `{name}`: `scale` must be finite"
        )));
    }
    if let Some(r) = b.rate
        && (!r.is_finite() || r <= 0.0)
    {
        return Err(Error::path(format!(
            "bindings: action `{name}`: `rate` must be finite and > 0"
        )));
    }
    for ax in &b.axes {
        if ax.input.is_empty() {
            return Err(Error::path(format!(
                "bindings: action `{name}`: axis binding `input` must not be empty"
            )));
        }
        for (field, val) in [
            ("deadzone", ax.deadzone),
            ("outer", ax.outer),
            ("curve", ax.curve),
            ("scale", ax.scale),
            ("range", ax.range),
            ("centre", ax.centre),
        ] {
            if let Some(v) = val
                && !v.is_finite()
            {
                return Err(Error::path(format!(
                    "bindings: action `{name}` axis `{}`: `{field}` must be finite",
                    ax.input
                )));
            }
        }
    }
    Ok(())
}

/// Destination receiving evaluated action levels, deltas, and bound commands.
pub trait Sink {
    fn set(&mut self, action: &str, value: f32) -> Result<(), Error>;
    fn add(&mut self, action: &str, delta: f32) -> Result<(), Error>;
    fn command(&mut self, name: &str, payload: &Value) -> Result<(), Error>;
    fn level(&self, action: &str) -> f32;
}

impl Sink for Sim {
    fn set(&mut self, action: &str, value: f32) -> Result<(), Error> {
        self.input(action, value)
    }

    fn add(&mut self, action: &str, delta: f32) -> Result<(), Error> {
        self.input_add(action, delta)
    }

    fn command(&mut self, name: &str, payload: &Value) -> Result<(), Error> {
        self.command_json(name, payload)
    }

    fn level(&self, action: &str) -> f32 {
        self.action(action)
    }
}

/// Standalone [`Sink`] recording evaluated levels, edges, deltas, and commands
/// outside a [`Sim`] (useful for menus, tests, and scenario input generators).
#[derive(Clone, Debug, Default)]
pub struct Levels {
    pub values: BTreeMap<String, f32>,
    pub pressed: BTreeMap<String, u32>,
    pub changes: Vec<(String, f32)>,
    pub deltas: BTreeMap<String, f32>,
    pub commands: Vec<(String, Value)>,
}

impl Levels {
    pub fn take_pressed(&mut self) -> BTreeMap<String, u32> {
        std::mem::take(&mut self.pressed)
    }

    pub fn take_deltas(&mut self) -> BTreeMap<String, f32> {
        std::mem::take(&mut self.deltas)
    }

    pub fn get(&self, action: &str) -> f32 {
        self.values.get(action).copied().unwrap_or(0.0)
    }
}

impl Sink for Levels {
    fn set(&mut self, action: &str, value: f32) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::path(format!(
                "action `{action}` value must be finite, got {value}"
            )));
        }
        let old = self.get(action);
        if old <= 0.5 && value > 0.5 {
            let entry = self.pressed.entry(action.to_string()).or_default();
            *entry = entry.saturating_add(1);
        }
        self.values.insert(action.to_string(), value);
        self.changes.push((action.to_string(), value));
        Ok(())
    }

    fn add(&mut self, action: &str, delta: f32) -> Result<(), Error> {
        if !delta.is_finite() {
            return Err(Error::path(format!(
                "delta action `{action}` increment must be finite, got {delta}"
            )));
        }
        let next = self.deltas.get(action).copied().unwrap_or(0.0) + delta;
        if !next.is_finite() {
            return Err(Error::path(format!(
                "delta action `{action}` overflowed to non-finite value {next}"
            )));
        }
        self.deltas.insert(action.to_string(), next);
        Ok(())
    }

    fn command(&mut self, name: &str, payload: &Value) -> Result<(), Error> {
        self.commands.push((name.to_string(), payload.clone()));
        Ok(())
    }

    fn level(&self, action: &str) -> f32 {
        self.get(action)
    }
}

/// Returns `true` iff binding pattern `bound` (e.g. `"Pad.South"`, `"Pad2.South"`,
/// `"Space"`) matches concrete device input `name` (e.g. `"Pad2.South"`).
pub fn names_input(bound: &str, name: &str) -> bool {
    if bound.is_empty() || name.is_empty() {
        return false;
    }
    if bound == name {
        return true;
    }
    let (Some((bk, brest)), Some((nk, nrest))) = (bound.split_once('.'), name.split_once('.'))
    else {
        return false;
    };
    if bk.is_empty() || brest.is_empty() {
        return false;
    }
    brest == nrest && nk.trim_end_matches(|c: char| c.is_ascii_digit()) == bk && nk.len() > bk.len()
}

fn split_half_axis(bound: &str) -> (&str, i8) {
    if bound.contains('.') {
        if let Some(base) = bound.strip_suffix('+') {
            return (base, 1);
        }
        if let Some(base) = bound.strip_suffix('-') {
            return (base, -1);
        }
    }
    (bound, 0)
}

/// Parsed input binding table plus currently held device inputs and active contexts.
#[derive(Clone, Debug, Default)]
pub struct Bindings {
    actions: BTreeMap<String, ActionBinding>,
    commands: BTreeMap<String, CommandBinding>,
    held: BTreeSet<String>,
    axes: BTreeMap<String, f32>,
    values: BTreeMap<String, f32>,
    contexts: Option<Vec<String>>,
}

impl Bindings {
    /// Parses a bindings TOML document (`[action.<name>]` and `[command.<name>]`).
    pub fn parse(text: &str) -> Result<Self, Error> {
        let f: BindingsFile = toml::from_str(text).map_err(|e| {
            Error::path(format!(
                "bindings TOML: {e} (expected `[action.<name>]` and/or `[command.<name>]`)"
            ))
        })?;
        for (a, b) in &f.action {
            check_binding(a, b)?;
        }
        for (c, b) in &f.command {
            if b.keys.is_empty() || b.keys.iter().any(|k| k.is_empty()) {
                return Err(Error::path(format!(
                    "bindings: command `{c}` must list non-empty entries in `keys = [...]`"
                )));
            }
        }
        Ok(Self {
            actions: f.action,
            commands: f.command,
            ..Self::default()
        })
    }

    /// Validates that every bound action and command exists on `sim` with a
    /// matching level/delta kind and valid fixed command payload.
    pub fn check(&self, sim: &Sim) -> Result<(), Error> {
        for (name, b) in &self.actions {
            if !sim.action_names().iter().any(|a| a == name) {
                return Err(Error::path(format!(
                    "bindings: unknown action `{name}` (registered: {:?})",
                    sim.action_names()
                )));
            }
            let sim_delta = sim.is_delta(name);
            let bind_delta = b.is_delta();
            if sim_delta != bind_delta {
                let kind = if sim_delta { "delta" } else { "level" };
                return Err(Error::path(format!(
                    "bindings: action `{name}` is registered as a {kind} action, incompatible with its binding"
                )));
            }
        }
        for (name, b) in &self.commands {
            sim.command_check(name, &b.payload())?;
        }
        Ok(())
    }

    /// Action bindings serialized as JSON for `describe`.
    pub fn describe(&self) -> Value {
        Value::Object(
            self.actions
                .iter()
                .map(|(a, b)| (a.clone(), serde_json::to_value(b).unwrap_or(Value::Null)))
                .collect(),
        )
    }

    /// Command bindings serialized as JSON for `describe`.
    pub fn describe_commands(&self) -> Value {
        Value::Object(
            self.commands
                .iter()
                .map(|(c, b)| {
                    (
                        c.clone(),
                        serde_json::json!({ "keys": b.keys, "data": b.data }),
                    )
                })
                .collect(),
        )
    }

    /// Bound action names in deterministic sorted order.
    pub fn action_names(&self) -> Vec<String> {
        self.actions.keys().cloned().collect()
    }

    /// Current active context filter (`None` means all contexts enabled).
    pub fn contexts(&self) -> Option<&[String]> {
        self.contexts.as_deref()
    }

    /// Evaluates one bound input pattern against currently held buttons and axes.
    ///
    /// Half-axis projections (`+` / `-`) are applied per matching device input
    /// before taking the strongest magnitude so an opposite-sign axis on another
    /// controller cannot mask a matching half-axis.
    pub fn input_value(&self, bound: &str) -> f32 {
        let (base, side) = split_half_axis(bound);
        let mut best = 0.0_f32;
        if side >= 0 && self.held.iter().any(|h| names_input(base, h)) {
            best = 1.0;
        }
        for (n, &v) in &self.axes {
            if !names_input(base, n) {
                continue;
            }
            let projected = match side {
                1 => dmath::max(v, 0.0),
                -1 => dmath::max(-v, 0.0),
                _ => v,
            };
            if projected.abs() > best.abs() {
                best = projected;
            }
        }
        best
    }

    fn is_down(&self, bound: &str) -> bool {
        self.input_value(bound).abs() > 0.5
    }

    fn context_active(&self, b: &ActionBinding) -> bool {
        b.context.is_empty()
            || self
                .contexts
                .as_ref()
                .is_none_or(|active| b.context.iter().any(|c| active.contains(c)))
    }

    fn eval_action(&self, b: &ActionBinding) -> f32 {
        if !self.context_active(b) {
            return 0.0;
        }
        let mut v = 0.0_f32;
        if b.keys.iter().any(|k| self.is_down(k)) {
            v = 1.0;
        }
        let pos = f32::from(u8::from(b.positive.iter().any(|k| self.is_down(k))));
        let neg = f32::from(u8::from(b.negative.iter().any(|k| self.is_down(k))));
        let k = pos - neg;
        if k.abs() > v.abs() {
            v = k;
        }
        for a in &b.axes {
            let x = a.apply(self.input_value(&a.input));
            if x.abs() > v.abs() {
                v = x;
            }
        }
        v
    }

    /// Handles a key or button press/release (`"Space"`, `"Mouse0"`, `"Pad1.South"`).
    ///
    /// Rolls back `held` if the `Sink` rejects a bound command or level update.
    pub fn press<S: Sink>(&mut self, sink: &mut S, name: &str, down: bool) -> Result<(), Error> {
        let was_held = self.held.contains(name);
        if down && !was_held {
            for (cmd, b) in &self.commands {
                if b.keys.iter().any(|k| names_input(k, name)) {
                    sink.command(cmd, &b.payload())?;
                }
            }
        }
        if down {
            self.held.insert(name.to_string());
        } else {
            self.held.remove(name);
        }
        if let Err(err) = self.flush_levels(sink) {
            if was_held {
                self.held.insert(name.to_string());
            } else {
                self.held.remove(name);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Updates a controller axis (`"Pad1.LeftX"`, `"Wheel1.Steer"`).
    ///
    /// Rolls back the axis value if `Sink::set` returns an error.
    pub fn axis<S: Sink>(&mut self, sink: &mut S, name: &str, value: f32) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::path(format!(
                "axis `{name}` value must be finite, got {value}"
            )));
        }
        let prev = self.axes.insert(name.to_string(), value);
        if let Err(err) = self.flush_levels(sink) {
            match prev {
                Some(old) => {
                    self.axes.insert(name.to_string(), old);
                }
                None => {
                    self.axes.remove(name);
                }
            }
            return Err(err);
        }
        Ok(())
    }

    /// Releases all held keys, buttons, and axes (e.g. window focus lost).
    pub fn release_all<S: Sink>(&mut self, sink: &mut S) -> Result<(), Error> {
        let prev_held = std::mem::take(&mut self.held);
        let prev_axes = std::mem::take(&mut self.axes);
        if let Err(err) = self.flush_levels(sink) {
            self.held = prev_held;
            self.axes = prev_axes;
            return Err(err);
        }
        Ok(())
    }

    /// Releases all inputs matching `prefix` (e.g. `"Pad2."` when controller 2 disconnects).
    pub fn release_prefix<S: Sink>(&mut self, sink: &mut S, prefix: &str) -> Result<(), Error> {
        let prev_held = self.held.clone();
        let prev_axes = self.axes.clone();
        self.held.retain(|h| !h.starts_with(prefix));
        self.axes.retain(|h, _| !h.starts_with(prefix));
        if let Err(err) = self.flush_levels(sink) {
            self.held = prev_held;
            self.axes = prev_axes;
            return Err(err);
        }
        Ok(())
    }

    /// Updates the active context filter, zeroing actions (including cursor
    /// `mouse = "x" | "y"` bindings) from deactivated contexts.
    pub fn set_contexts<S: Sink>(
        &mut self,
        sink: &mut S,
        contexts: Option<&[String]>,
    ) -> Result<(), Error> {
        let next = contexts.map(|c| c.to_vec());
        if next != self.contexts {
            let prev = std::mem::replace(&mut self.contexts, next);
            if let Err(err) = self
                .flush_levels(sink)
                .and_then(|()| self.zero_inactive_cursors(sink))
            {
                self.contexts = prev;
                return Err(err);
            }
        }
        Ok(())
    }

    fn zero_inactive_cursors<S: Sink>(&mut self, sink: &mut S) -> Result<(), Error> {
        for (action, b) in &self.actions {
            if b.is_cursor() && !self.context_active(b) && sink.level(action) != 0.0 {
                sink.set(action, 0.0)?;
            }
        }
        Ok(())
    }

    /// Feeds mouse cursor position `(x, y)` and motion `(dx, dy)` in a `size` window.
    pub fn mouse_move<S: Sink>(
        &mut self,
        sink: &mut S,
        pos: (f32, f32),
        delta: (f32, f32),
        size: (u32, u32),
    ) -> Result<(), Error> {
        if !pos.0.is_finite() || !pos.1.is_finite() || !delta.0.is_finite() || !delta.1.is_finite()
        {
            return Err(Error::path(
                "mouse_move position and delta coordinates must be finite",
            ));
        }
        let w = size.0.max(1) as f32;
        let h = size.1.max(1) as f32;
        self.emit_mouse(
            sink,
            &[("x", pos.0 / w), ("y", pos.1 / h)],
            &[("dx", delta.0), ("dy", delta.1)],
        )
    }

    /// Feeds scroll wheel deltas `(dx, dy)` in lines.
    pub fn wheel<S: Sink>(&mut self, sink: &mut S, dx: f32, dy: f32) -> Result<(), Error> {
        if !dx.is_finite() || !dy.is_finite() {
            return Err(Error::path("mouse wheel deltas must be finite"));
        }
        self.emit_mouse(sink, &[], &[("wheel", dy), ("wheel_x", dx)])
    }

    fn emit_mouse<S: Sink>(
        &mut self,
        sink: &mut S,
        levels: &[(&str, f32)],
        deltas: &[(&str, f32)],
    ) -> Result<(), Error> {
        for (action, b) in &self.actions {
            let Some(m) = b.mouse.as_deref() else {
                continue;
            };
            if !self.context_active(b) {
                continue;
            }
            let scale = b.scale.unwrap_or(1.0);
            if let Some(&(_, v)) = levels.iter().find(|l| l.0 == m) {
                let scaled = v * scale;
                if sink.level(action) != scaled {
                    sink.set(action, scaled)?;
                }
            } else if let Some(&(_, v)) = deltas.iter().find(|l| l.0 == m && l.1 != 0.0) {
                sink.add(action, v * scale)?;
            }
        }
        Ok(())
    }

    /// Integrates rate-based delta actions (e.g. analog stick camera look) over `dt` seconds.
    pub fn advance<S: Sink>(&mut self, sink: &mut S, dt: f64) -> Result<(), Error> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(Error::path(format!(
                "bindings advance `dt` must be finite and >= 0.0, got {dt}"
            )));
        }
        if dt == 0.0 {
            return Ok(());
        }
        for (action, b) in &self.actions {
            let Some(rate) = b.rate else {
                continue;
            };
            let v = self.eval_action(b);
            if v != 0.0 {
                let inc = (f64::from(v) * f64::from(rate) * dt) as f32;
                if inc.is_finite() && inc != 0.0 {
                    sink.add(action, inc)?;
                }
            }
        }
        Ok(())
    }

    fn flush_levels<S: Sink>(&mut self, sink: &mut S) -> Result<(), Error> {
        let changed: Vec<(String, f32)> = self
            .actions
            .iter()
            .filter(|(_, b)| b.mouse.is_none() && !b.is_delta())
            .map(|(a, b)| (a.clone(), self.eval_action(b)))
            .filter(|(a, v)| self.values.get(a).copied().unwrap_or(0.0) != *v)
            .collect();
        for (action, value) in changed {
            sink.set(&action, value)?;
            self.values.insert(action, value);
        }
        Ok(())
    }
}
