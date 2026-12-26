//! Library of built-in simulation invariants ([`KINDS`], [`Invariant`], [`Checking`]).
//!
//! Supported invariant kinds:
//! - `no_nan`: every float in every reflected component, resource, and active
//!   2-tick event window stays finite.
//! - `above_floor`: every sample of `path` stays `>= min`.
//! - `non_negative`: every sample of `path` / `paths` stays `>= min` (default `0.0`).
//! - `in_bounds`: every sample of `path` stays within `[min, max]`.
//! - `bounded_entities`: live entities (or a named component's count) stay `<= max`
//!   and `<= baseline + leak`.
//! - `no_stall`: no entity with `when > 0.5` moves less than `moved` for `seconds`
//!   **game seconds** (`Sim::try_elapsed`, so pause and slow-motion never cause
//!   false stall alerts).
//!
//! All parameters and reflected paths are validated before tick 0, and every
//! invariant enforces **fail on zero samples** (`samples == 0` -> `pass() == false`).

use crate::record::{Channel, ExactNum};
use crate::sim::Sim;
use crate::world::{Entity, Kind, World};
use crate::{Error, Value};
use scrim_math::dmath::min_f64;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Built-in invariant catalog: `(kind, params, doc)` for `scrim describe`.
pub const KINDS: &[(&str, &str, &str)] = &[
    (
        "no_nan",
        "",
        "every float in every reflected component, resource, and active 2-tick event window stays finite",
    ),
    (
        "above_floor",
        "path, min",
        "every value of `path` (scalar or vector element `field[k]`) stays >= `min`",
    ),
    (
        "non_negative",
        "path | paths, min (default 0.0)",
        "every value of each path stays >= `min` (default 0.0)",
    ),
    (
        "in_bounds",
        "path, min and/or max",
        "every value of `path` stays within [min, max]",
    ),
    (
        "bounded_entities",
        "max and/or leak, optional component `path`",
        "live entity count (or component count) stays <= `max` and <= first-checked count + `leak`",
    ),
    (
        "no_stall",
        "when, path, seconds, moved (default 0.01)",
        "no entity has `when` > 0.5 while `path` moves less than `moved` for `seconds` game seconds",
    ),
];

/// Declarative simulation invariant (`[[sim.invariant]]` or `--invariant`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Invariant {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moved: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub from_tick: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every: Option<u64>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub budget: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Invariant {
    /// Parses CLI shorthand `kind[:key=value,key=value]` (`paths` uses `;` separators).
    pub fn parse_arg(s: &str) -> Result<Self, Error> {
        let (kind, rest) = s.split_once(':').unwrap_or((s, ""));
        let mut table = toml::Table::new();
        table.insert("kind".into(), toml::Value::String(kind.trim().into()));
        for kv in rest.split(',').map(str::trim).filter(|kv| !kv.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| {
                Error::path(format!("--invariant {s}: `{kv}`: expected key=value"))
            })?;
            let k = k.trim();
            let v = v.trim();
            if table.contains_key(k) {
                return Err(Error::path(format!("--invariant {s}: duplicate key `{k}`")));
            }
            let val = match k {
                "paths" => toml::Value::Array(
                    v.split(';')
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                        .map(|p| toml::Value::String(p.into()))
                        .collect(),
                ),
                "from_tick" | "every" | "budget" => {
                    let parsed: i64 = v.parse().map_err(|_| {
                        Error::path(format!("--invariant {s}: `{k}` = `{v}`: expected integer"))
                    })?;
                    if parsed < 0 {
                        return Err(Error::path(format!(
                            "--invariant {s}: `{k}` must be >= 0, got {parsed}"
                        )));
                    }
                    toml::Value::Integer(parsed)
                }
                "min" | "max" | "leak" | "seconds" | "moved" => {
                    let parsed: f64 = v.parse().map_err(|_| {
                        Error::path(format!("--invariant {s}: `{k}` = `{v}`: expected number"))
                    })?;
                    if !parsed.is_finite() {
                        return Err(Error::path(format!(
                            "--invariant {s}: `{k}` = `{v}`: must be finite"
                        )));
                    }
                    toml::Value::Float(parsed)
                }
                _ => toml::Value::String(v.into()),
            };
            table.insert(k.into(), val);
        }
        toml::Value::Table(table)
            .try_into()
            .map_err(|e| Error::path(format!("--invariant {s}: {e}")))
    }

    /// Canonical report name (`invariant.<label>`).
    pub fn name(&self) -> String {
        let label = self
            .label
            .clone()
            .unwrap_or_else(|| match (&self.path, self.kind.as_str()) {
                (Some(p), k) if k != "no_nan" => format!("{k}.{p}"),
                _ => self.kind.clone(),
            });
        format!("invariant.{label}")
    }
}

/// Stateful runtime checker for an [`Invariant`].
pub struct Checking {
    pub inv: Invariant,
    chans: Vec<Channel>,
    store: Option<usize>,
    baseline: Option<usize>,
    /// Per entity index: `(generation, last_moved_pos_f64, last_moved_elapsed_s)`.
    anchors: BTreeMap<u32, (u32, Vec<f64>, f64)>,
    pub violations: u64,
    pub first: Option<Value>,
    /// Total values or ticks judged; zero at end of run fails [`Self::pass`].
    pub samples: u64,
}

fn check_finite(name: &str, k: &str, v: Option<f64>) -> Result<(), Error> {
    if let Some(x) = v
        && !x.is_finite()
    {
        return Err(Error::path(format!(
            "[[sim.invariant]] {name}: `{k}` = {x} is not finite"
        )));
    }
    Ok(())
}

impl Checking {
    /// Validates `inv` and resolves its reflected channels against `sim` before tick 0.
    pub fn new(inv: Invariant, sim: &Sim) -> Result<Self, Error> {
        let name = inv.name();
        let bad = |m: String| Error::path(format!("[[sim.invariant]] {name}: {m}"));
        let Some(&(_, params, _)) = KINDS.iter().find(|k| k.0 == inv.kind) else {
            let known: Vec<&str> = KINDS.iter().map(|k| k.0).collect();
            return Err(bad(format!(
                "unknown kind `{}`; kinds: {known:?}",
                inv.kind
            )));
        };
        for (k, v) in [
            ("min", inv.min),
            ("max", inv.max),
            ("leak", inv.leak),
            ("seconds", inv.seconds),
            ("moved", inv.moved),
        ] {
            check_finite(&name, k, v)?;
        }
        if let (Some(lo), Some(hi)) = (inv.min, inv.max)
            && lo > hi
        {
            return Err(bad(format!("`min` ({lo}) is above `max` ({hi})")));
        }
        if inv.every == Some(0) {
            return Err(bad("`every` must be >= 1 tick".into()));
        }
        if let Some(m) = inv.moved
            && m < 0.0
        {
            return Err(bad(format!("`moved` must be >= 0.0, got {m}")));
        }
        if let Some(l) = inv.leak
            && l < 0.0
        {
            return Err(bad(format!("`leak` must be >= 0.0, got {l}")));
        }

        let need = |ok: bool, what: &str| {
            if ok {
                Ok(())
            } else {
                Err(bad(format!("requires {what} (takes: {params})")))
            }
        };
        let forbid = |present: bool, field: &str| {
            if present {
                Err(bad(format!(
                    "`{field}` is not applicable to `{}` (takes: {params})",
                    inv.kind
                )))
            } else {
                Ok(())
            }
        };

        let mut paths: Vec<String> = inv.path.iter().cloned().collect();
        let mut store = None;
        match inv.kind.as_str() {
            "no_nan" => {
                forbid(inv.path.is_some(), "path")?;
                forbid(!inv.paths.is_empty(), "paths")?;
                forbid(inv.min.is_some(), "min")?;
                forbid(inv.max.is_some(), "max")?;
                forbid(inv.leak.is_some(), "leak")?;
                forbid(inv.when.is_some(), "when")?;
                forbid(inv.seconds.is_some(), "seconds")?;
                forbid(inv.moved.is_some(), "moved")?;
            }
            "above_floor" => {
                need(inv.path.is_some() && inv.min.is_some(), "`path` and `min`")?;
                forbid(!inv.paths.is_empty(), "paths")?;
                forbid(inv.max.is_some(), "max")?;
                forbid(inv.leak.is_some(), "leak")?;
                forbid(inv.when.is_some(), "when")?;
                forbid(inv.seconds.is_some(), "seconds")?;
                forbid(inv.moved.is_some(), "moved")?;
            }
            "in_bounds" => {
                need(
                    inv.path.is_some() && (inv.min.is_some() || inv.max.is_some()),
                    "`path` and `min` and/or `max`",
                )?;
                forbid(!inv.paths.is_empty(), "paths")?;
                forbid(inv.leak.is_some(), "leak")?;
                forbid(inv.when.is_some(), "when")?;
                forbid(inv.seconds.is_some(), "seconds")?;
                forbid(inv.moved.is_some(), "moved")?;
            }
            "non_negative" => {
                paths.extend(inv.paths.iter().cloned());
                need(!paths.is_empty(), "`path` or non-empty `paths`")?;
                forbid(inv.max.is_some(), "max")?;
                forbid(inv.leak.is_some(), "leak")?;
                forbid(inv.when.is_some(), "when")?;
                forbid(inv.seconds.is_some(), "seconds")?;
                forbid(inv.moved.is_some(), "moved")?;
            }
            "bounded_entities" => {
                need(
                    inv.max.is_some() || inv.leak.is_some(),
                    "`max` and/or `leak`",
                )?;
                forbid(!inv.paths.is_empty(), "paths")?;
                forbid(inv.min.is_some(), "min")?;
                forbid(inv.when.is_some(), "when")?;
                forbid(inv.seconds.is_some(), "seconds")?;
                forbid(inv.moved.is_some(), "moved")?;
                if let Some(max) = inv.max
                    && max < 0.0
                {
                    return Err(bad(format!("`max` must be >= 0.0, got {max}")));
                }
                if let Some(p) = &inv.path {
                    match sim.world.index_by_name(p) {
                        Some(i) if sim.world.info()[i].kind == Kind::Component => store = Some(i),
                        _ => {
                            return Err(bad(format!(
                                "path `{p}` is not a registered component name"
                            )));
                        }
                    }
                }
                paths.clear();
            }
            "no_stall" => {
                need(
                    inv.path.is_some()
                        && inv.when.is_some()
                        && inv.seconds.is_some_and(|s| s > 0.0),
                    "`when`, `path`, and `seconds` > 0.0",
                )?;
                need(
                    inv.path.as_deref().is_some_and(|p| p.contains("[*]")),
                    "`path` over every entity of a component (e.g. `unit[*].pos`)",
                )?;
                forbid(!inv.paths.is_empty(), "paths")?;
                forbid(inv.min.is_some(), "min")?;
                forbid(inv.max.is_some(), "max")?;
                forbid(inv.leak.is_some(), "leak")?;
                paths.extend(inv.when.iter().cloned());
            }
            _ => unreachable!("validated against KINDS"),
        }

        let mut chans = Vec::with_capacity(paths.len());
        for p in &paths {
            if p.starts_with("derived.") {
                return Err(bad(format!(
                    "`{p}`: invariants read reflected world fields (use a Detector or Expect for `derived.*`)"
                )));
            }
            let whole = inv.kind == "no_stall" && inv.path.as_ref() == Some(p);
            chans.push(Channel::resolve_with(&sim.world, p, whole).map_err(|e| bad(e.message))?);
        }

        if inv.kind == "no_stall" {
            let pos_ch = &chans[0];
            let when_ch = &chans[1];
            if pos_ch.is_event() {
                return Err(bad(format!(
                    "`{}`: `no_stall` `path` must reference a component, not an event store",
                    pos_ch.path
                )));
            }
            if !pos_ch.is_numeric_non_bool_enum() {
                return Err(bad(format!(
                    "`{}`: `no_stall` `path` must be numeric (scalar or vector), not `bool` or `enum`",
                    pos_ch.path
                )));
            }
            if when_ch.is_event() {
                return Err(bad(format!(
                    "`{}`: `no_stall` `when` must reference a component or resource, not an event store",
                    when_ch.path
                )));
            }
        }

        Ok(Self {
            inv,
            chans,
            store,
            baseline: None,
            anchors: BTreeMap::new(),
            violations: 0,
            first: None,
            samples: 0,
        })
    }

    /// Canonical report name (`invariant.<label>`).
    pub fn name(&self) -> String {
        self.inv.name()
    }

    /// Checks `sim` after a tick; returns `Ok(true)` iff this tick violated the invariant.
    pub fn check(&mut self, sim: &Sim) -> Result<bool, Error> {
        let tick = sim.tick();
        let every = self.inv.every.unwrap_or(1);
        if tick < self.inv.from_tick || !tick.is_multiple_of(every) {
            return Ok(false);
        }
        let Some(mut hit) = self.evaluate(sim)? else {
            return Ok(false);
        };
        self.violations += 1;
        if self.first.is_none() {
            hit["invariant"] = json!(self.name());
            hit["kind"] = json!(self.inv.kind);
            hit["tick"] = json!(tick);
            self.first = Some(hit);
        }
        Ok(true)
    }

    fn evaluate(&mut self, sim: &Sim) -> Result<Option<Value>, Error> {
        let w = &sim.world;
        match self.inv.kind.as_str() {
            "no_nan" => {
                self.samples += 1;
                Ok(w.try_non_finite()?.map(|(store, e, field)| {
                    json!({
                        "entity": e.map(|e| e.index),
                        "path": format!("{store}.{field}"),
                        "value": Value::Null,
                        "limit": "finite",
                        "message": format!(
                            "{store}{}.{field} is NaN or infinite",
                            e.map_or(String::new(), |e| format!("[{}]", e.index))
                        ),
                    })
                }))
            }
            "bounded_entities" => {
                self.samples += 1;
                let n = match self.store {
                    Some(i) => w.try_entities_of(i)?.len(),
                    None => w.live_entities(),
                };
                let base = *self.baseline.get_or_insert(n);
                let what = self.inv.path.clone().unwrap_or_else(|| "entities".into());
                if let Some(max) = self.inv.max
                    && (n as f64) > max
                {
                    return Ok(Some(json!({
                        "entity": Value::Null,
                        "path": what,
                        "value": n,
                        "limit": max,
                        "message": format!("{n} live {what}, above max {max}"),
                    })));
                }
                if let Some(leak) = self.inv.leak {
                    let cap = (base as f64) + leak;
                    if (n as f64) > cap {
                        return Ok(Some(json!({
                            "entity": Value::Null,
                            "path": what,
                            "value": n,
                            "limit": cap,
                            "message": format!(
                                "{n} live {what}: {} more than baseline {base} (leak cap {leak})",
                                n.saturating_sub(base)
                            ),
                        })));
                    }
                }
                Ok(None)
            }
            "no_stall" => self.check_stall(sim),
            _ => {
                let lo = self
                    .inv
                    .min
                    .or((self.inv.kind == "non_negative").then_some(0.0));
                let hi = self.inv.max;
                for ch in &self.chans {
                    let p = &ch.path;
                    for (e, x) in per_entity(w, sim, ch)? {
                        self.samples += 1;
                        let is_nan = x.is_nan();
                        let low = !is_nan
                            && lo.is_some_and(|l| {
                                x.cmp_exact(ExactNum::Float(l)) == Some(Ordering::Less)
                            });
                        let high = !is_nan
                            && hi.is_some_and(|h| {
                                x.cmp_exact(ExactNum::Float(h)) == Some(Ordering::Greater)
                            });
                        if low || high || is_nan {
                            let at = e.map_or(String::new(), |idx| format!(" (entity {idx})"));
                            let (limit_json, message) = if is_nan {
                                (json!("finite"), format!("{p}{at} is NaN (must be finite)"))
                            } else if high {
                                let h = hi.unwrap();
                                (json!(h), format!("{p}{at} = {x} is above max {h}"))
                            } else {
                                let l = lo.unwrap();
                                (json!(l), format!("{p}{at} = {x} is below min {l}"))
                            };
                            return Ok(Some(json!({
                                "entity": e,
                                "path": p,
                                "value": x.to_json(),
                                "limit": limit_json,
                                "message": message,
                            })));
                        }
                    }
                }
                Ok(None)
            }
        }
    }

    fn check_stall(&mut self, sim: &Sim) -> Result<Option<Value>, Error> {
        let path = self.inv.path.as_deref().unwrap_or("");
        let when = self.inv.when.as_deref().unwrap_or("");
        let pos_ch = self
            .chans
            .first()
            .ok_or_else(|| Error::path(format!("{path}: channel not resolved")))?;
        let when_ch = self
            .chans
            .get(1)
            .ok_or_else(|| Error::path(format!("{when}: channel not resolved")))?;
        let active = per_entity_full(&sim.world, sim, when_ch)?;
        let moved = self.inv.moved.unwrap_or(0.01);
        let moved_sq = moved * moved;
        let limit_s = self.inv.seconds.unwrap_or(1.0);
        let eps = min_f64(1e-9, limit_s * 0.25);
        let elapsed = sim.try_elapsed()?;

        let mut next_anchors = BTreeMap::new();
        let mut hit = None;
        for (ent, pos) in sample_vectors(&sim.world, pos_ch)? {
            let Some(e) = ent.filter(|_| pos.iter().all(|x| x.is_finite())) else {
                continue;
            };
            let on = active
                .get(&Some(e))
                .or_else(|| active.get(&None))
                .is_some_and(|&a| a.cmp_exact(ExactNum::Float(0.5)) == Some(Ordering::Greater));
            if on {
                self.samples += 1;
            }
            let prev = self
                .anchors
                .remove(&e.index)
                .filter(|(generation, _, _)| *generation == e.generation);
            let moved_far = |from: &[f64]| -> bool {
                if from.len() != pos.len() {
                    return true;
                }
                let dist_sq: f64 = from
                    .iter()
                    .zip(&pos)
                    .map(|(a, b)| {
                        let d = a - b;
                        d * d
                    })
                    .sum();
                dist_sq > moved_sq
            };
            let anchor = match prev {
                Some((generation, from, since)) if on && !moved_far(&from) => {
                    (generation, from, since)
                }
                _ => (e.generation, pos.clone(), elapsed),
            };
            let stalled_s = elapsed - anchor.2;
            if on && stalled_s + eps >= limit_s && hit.is_none() {
                hit = Some(json!({
                    "entity": e.index,
                    "path": path,
                    "value": stalled_s,
                    "limit": limit_s,
                    "message": format!(
                        "entity {}: `{when}` active and `{path}` moved < {moved} for {stalled_s:.2} s (since t={:.2} s)",
                        e.index, anchor.2
                    ),
                }));
            }
            next_anchors.insert(e.index, anchor);
        }
        self.anchors = next_anchors;
        Ok(hit)
    }

    /// True iff violating ticks are within `budget` **and** at least one sample was judged.
    #[inline]
    pub fn pass(&self) -> bool {
        self.violations <= self.inv.budget && self.samples > 0
    }

    /// True iff violating ticks already exceed `budget`.
    #[inline]
    pub fn over_budget(&self) -> bool {
        self.violations > self.inv.budget
    }

    /// Machine-readable report JSON (`{invariant, kind, violating_ticks, budget, samples, pass, first, [why]}`).
    pub fn report(&self) -> Value {
        let mut r = json!({
            "invariant": self.name(),
            "kind": self.inv.kind,
            "violating_ticks": self.violations,
            "budget": self.inv.budget,
            "samples": self.samples,
            "pass": self.pass(),
            "first": self.first,
        });
        if self.samples == 0 {
            r["why"] = json!(if self.inv.kind == "no_stall" {
                "nothing was judged: no entity had `when` active on any checked tick (empty `[*]`, `when` never > 0.5, or run ended before `from_tick`)"
            } else {
                "nothing was judged: no sample matched on any checked tick (empty `[*]`, or run ended before `from_tick`)"
            });
        }
        r
    }
}

fn per_entity(
    world: &World,
    sim: &Sim,
    ch: &Channel,
) -> Result<Vec<(Option<u32>, ExactNum)>, Error> {
    let s = ch.sample_exact_sim(sim)?;
    let who = world.path_entities(ch.base())?;
    Ok(match who {
        Some(es) => es.into_iter().map(|e| Some(e.index)).zip(s).collect(),
        None => s.into_iter().map(|x| (None, x)).collect(),
    })
}

fn per_entity_full(
    world: &World,
    sim: &Sim,
    ch: &Channel,
) -> Result<BTreeMap<Option<Entity>, ExactNum>, Error> {
    let s = ch.sample_exact_sim(sim)?;
    let who = world.path_entities(ch.base())?;
    Ok(match who {
        Some(es) => es.into_iter().map(Some).zip(s).collect(),
        None => s
            .into_iter()
            .next()
            .map(|x| (None, x))
            .into_iter()
            .collect(),
    })
}

type SampledVec = (Option<Entity>, Vec<f64>);

fn sample_vectors(world: &World, ch: &Channel) -> Result<Vec<SampledVec>, Error> {
    let v = world.get(ch.base())?;
    let who = world.path_entities(ch.base())?;
    let elem = ch.elem();
    let num = |x: &Value| x.as_f64().unwrap_or(f64::NAN);
    let to_vec = |x: &Value| match elem {
        Some(k) => vec![x.get(k).map_or(f64::NAN, num)],
        None => match x {
            Value::Array(a) => a.iter().map(num).collect(),
            other => vec![num(other)],
        },
    };
    Ok(match (who, &v) {
        (Some(es), Value::Array(a)) => es.into_iter().map(Some).zip(a.iter().map(to_vec)).collect(),
        (_, other) => vec![(None, to_vec(other))],
    })
}
