//! Structural simulation and world diffing ([`WorldDiff`], [`World::first_diff`],
//! [`Sim::section_hashes`], [`Sim::state_json`], [`Sim::diff`],
//! [`first_difference`], [`differing_sections`]).
//!
//! Used whenever a snapshot, replay, determinism, or cross-architecture check
//! diverges: pinpoints the first differing reflected path (`stats.score: 41 vs 37`)
//! and lists every named simulation section whose canonical hash differs
//! (`clock`, `system:<name>`, `startup:<name>`, `actions`, `entities`,
//! `store:<name>`, `pending_edges`, and `pending_commands`).

use crate::sim::Sim;
use crate::world::{Kind, World};
use crate::{Error, Value};
use scrim_math::hash::Fnv1a64;
use serde_json::{Map, json};
use std::collections::BTreeSet;
use std::fmt;

/// First differing reflected path, entity count, opaque store digest, or
/// internal stamp between two [`World`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldDiff {
    pub path: String,
    pub a: Value,
    pub b: Value,
}

impl WorldDiff {
    /// Serializes this difference as `{text, path, a, b}` for agent diagnostics.
    pub fn to_json(&self) -> Value {
        json!({
            "text": self.to_string(),
            "path": self.path,
            "a": self.a,
            "b": self.b,
        })
    }
}

impl fmt::Display for WorldDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} vs {}", self.path, self.a, self.b)
    }
}

fn raw_first_difference(a: &Value, b: &Value) -> Option<(String, Value, Value)> {
    fn walk(path: &str, a: &Value, b: &Value) -> Option<(String, Value, Value)> {
        let join = |k: &str| {
            if k.starts_with('[') || path.is_empty() {
                format!("{path}{k}")
            } else {
                format!("{path}.{k}")
            }
        };
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                for (k, va) in x {
                    match y.get(k) {
                        Some(vb) => {
                            if let Some(d) = walk(&join(k), va, vb) {
                                return Some(d);
                            }
                        }
                        None => return Some((join(k), va.clone(), Value::Null)),
                    }
                }
                y.iter()
                    .find(|(k, _)| !x.contains_key(*k))
                    .map(|(k, v)| (join(k), Value::Null, v.clone()))
            }
            (Value::Array(x), Value::Array(y)) => {
                for (i, (va, vb)) in x.iter().zip(y).enumerate() {
                    if let Some(d) = walk(&format!("{path}[{i}]"), va, vb) {
                        return Some(d);
                    }
                }
                (x.len() != y.len())
                    .then(|| (format!("{path}.len"), json!(x.len()), json!(y.len())))
            }
            _ => (a != b).then(|| (path.to_string(), a.clone(), b.clone())),
        }
    }
    walk("", a, b)
}

/// Returns the first depth-first path where JSON values `a` and `b` differ as
/// `{text, path, a, b}`, or `None` when equal.
pub fn first_difference(a: &Value, b: &Value) -> Option<Value> {
    raw_first_difference(a, b).map(|(path, va, vb)| {
        json!({
            "text": format!("{path}: {va} vs {vb}"),
            "path": path,
            "a": va,
            "b": vb,
        })
    })
}

impl World {
    /// Finds the first differing reflected path, entity count, opaque store
    /// digest, entity generation, or internal bit/stamp difference against `other`.
    ///
    /// Compares streaming canonical store hashes before materializing JSON so
    /// identical stores are skipped in O(store) without allocating JSON.
    pub fn first_diff(&self, other: &World) -> Result<Option<WorldDiff>, Error> {
        let (la, lb) = (self.live_entities(), other.live_entities());
        if la != lb {
            return Ok(Some(WorldDiff {
                path: "entities".into(),
                a: json!(la),
                b: json!(lb),
            }));
        }
        let (ia, ib) = (self.info(), other.info());
        if ia.len() != ib.len() {
            return Ok(Some(WorldDiff {
                path: "stores.len".into(),
                a: json!(ia.len()),
                b: json!(ib.len()),
            }));
        }
        for (i, (sa, sb)) in ia.iter().zip(ib).enumerate() {
            if sa.name != sb.name || sa.kind != sb.kind {
                return Ok(Some(WorldDiff {
                    path: format!("stores[{i}]"),
                    a: json!(sa.name),
                    b: json!(sb.name),
                }));
            }
            let ha = self.try_store_hash(i)?.unwrap_or(0);
            let hb = other.try_store_hash(i)?.unwrap_or(0);
            if ha == hb {
                continue;
            }
            if sa.kind == Kind::Opaque {
                let len_a = self.try_store_encoded_len(i)?.unwrap_or(0);
                let len_b = other.try_store_encoded_len(i)?.unwrap_or(0);
                return Ok(Some(WorldDiff {
                    path: format!("opaque.{}.hash", sa.name),
                    a: json!({ "hash": format!("{ha:016x}"), "bytes": len_a }),
                    b: json!({ "hash": format!("{hb:016x}"), "bytes": len_b }),
                }));
            }
            let va = self.store_json(i)?;
            let vb = other.store_json(i)?;
            if let Some((sub, da, db)) = raw_first_difference(&va, &vb) {
                let path = if sub.starts_with('[') || sub.is_empty() {
                    format!("{}{sub}", sa.name)
                } else {
                    format!("{}.{sub}", sa.name)
                };
                return Ok(Some(WorldDiff { path, a: da, b: db }));
            }
            if sa.kind == Kind::Component {
                let ea = self.try_entities_of(i)?;
                let eb = other.try_entities_of(i)?;
                if ea != eb {
                    let ja: Vec<[u32; 2]> = ea.iter().map(|e| [e.index, e.generation]).collect();
                    let jb: Vec<[u32; 2]> = eb.iter().map(|e| [e.index, e.generation]).collect();
                    return Ok(Some(WorldDiff {
                        path: format!("{}.entities", sa.name),
                        a: json!(ja),
                        b: json!(jb),
                    }));
                }
            }
            return Ok(Some(WorldDiff {
                path: format!("{}.stamp_or_bits", sa.name),
                a: json!(format!("{ha:016x}")),
                b: json!(format!("{hb:016x}")),
            }));
        }
        let (ea, eb) = (self.entity_hash(), other.entity_hash());
        Ok((ea != eb).then(|| WorldDiff {
            path: "entities.alloc".into(),
            a: json!(format!("{ea:016x}")),
            b: json!(format!("{eb:016x}")),
        }))
    }
}

impl Sim {
    /// Partitions the deterministic simulation state into named sections, each
    /// paired with its canonical 64-bit FNV-1a hex digest:
    /// `clock`, `system:<name>`, `startup:<name>`, `actions`, `entities`,
    /// `store:<name>` for every registered store, plus `pending_edges` and
    /// `pending_commands` when non-empty.
    pub fn section_hashes(&self) -> Result<Vec<(String, String)>, Error> {
        let mut out = Vec::new();

        let mut h_clock = Fnv1a64::new();
        h_clock.write_u64(self.tick);
        h_clock.write_u64(self.seed);
        h_clock.write_u64(self.run_counter);
        h_clock.write_u32(self.tick_hz);
        out.push(("clock".to_string(), format!("{:016x}", h_clock.finish())));

        let tick_len = self.resolved.tick.len();
        for (idx, st) in self.states.iter().enumerate() {
            let mut h_sys = Fnv1a64::new();
            st.hash_into(&mut h_sys);
            let label = if idx < tick_len {
                format!("system:{}", st.name)
            } else {
                format!("startup:{}", st.name)
            };
            out.push((label, format!("{:016x}", h_sys.finish())));
        }

        let mut h_act = Fnv1a64::new();
        h_act.write_u64(self.actions.len() as u64);
        for (name, &val) in &self.actions {
            h_act.write_str(name);
            h_act.write_f32(val);
        }
        out.push(("actions".to_string(), format!("{:016x}", h_act.finish())));

        out.push((
            "entities".to_string(),
            format!("{:016x}", self.world.entity_hash()),
        ));

        for (i, info) in self.world.info().iter().enumerate() {
            let digest = self.world.try_store_hash(i)?.unwrap_or(0);
            out.push((format!("store:{}", info.name), format!("{digest:016x}")));
        }

        if !self.edges.is_empty() {
            let mut h_edges = Fnv1a64::new();
            h_edges.write_u64(self.edges.len() as u64);
            for (name, &(up, down)) in &self.edges {
                h_edges.write_str(name);
                h_edges.write_u32(up);
                h_edges.write_u32(down);
            }
            out.push((
                "pending_edges".to_string(),
                format!("{:016x}", h_edges.finish()),
            ));
        }

        if !self.cmds.queue.is_empty() {
            let mut h_cmds = Fnv1a64::new();
            self.cmds.hash_pending(&mut h_cmds)?;
            out.push((
                "pending_commands".to_string(),
                format!("{:016x}", h_cmds.finish()),
            ));
        }

        Ok(out)
    }

    /// Serializes the reflected simulation state into one diagnostic JSON object
    /// keyed by `tick`, `seed`, `actions`, `entities`, and `stores` (mapping
    /// each registered store name to its reflected JSON snapshot).
    pub fn state_json(&self) -> Result<Value, Error> {
        let mut out = Map::new();
        out.insert("tick".into(), json!(self.tick));
        out.insert("seed".into(), json!(self.seed));
        out.insert("actions".into(), json!(self.actions));
        out.insert("entities".into(), json!(self.world.live_entities()));
        let mut stores = Map::new();
        for (i, info) in self.world.info().iter().enumerate() {
            stores.insert(info.name.clone(), self.world.store_json(i)?);
        }
        out.insert("stores".into(), Value::Object(stores));
        Ok(Value::Object(out))
    }

    fn first_system_diff(&self, other: &Sim) -> Option<Value> {
        let ta = self.resolved.tick.len();
        let tb = other.resolved.tick.len();
        if ta != tb {
            return Some(
                WorldDiff {
                    path: "schedule.tick.len".into(),
                    a: json!(ta),
                    b: json!(tb),
                }
                .to_json(),
            );
        }
        if self.states.len() != other.states.len() {
            return Some(
                WorldDiff {
                    path: "systems.len".into(),
                    a: json!(self.states.len()),
                    b: json!(other.states.len()),
                }
                .to_json(),
            );
        }
        for (idx, (sa, sb)) in self.states.iter().zip(&other.states).enumerate() {
            let prefix = if idx < ta {
                format!("system:{}", sa.name)
            } else {
                format!("startup:{}", sa.name)
            };
            if sa.name != sb.name {
                return Some(
                    WorldDiff {
                        path: format!("systems[{idx}].name"),
                        a: json!(sa.name),
                        b: json!(sb.name),
                    }
                    .to_json(),
                );
            }
            if sa.rng.state() != sb.rng.state() {
                return Some(
                    WorldDiff {
                        path: format!("{prefix}.rng"),
                        a: json!(sa.rng.state()),
                        b: json!(sb.rng.state()),
                    }
                    .to_json(),
                );
            }
            if sa.last_run != sb.last_run {
                return Some(
                    WorldDiff {
                        path: format!("{prefix}.last_run"),
                        a: json!(sa.last_run),
                        b: json!(sb.last_run),
                    }
                    .to_json(),
                );
            }
            if sa.cursors != sb.cursors {
                let ca: Map<String, Value> = sa
                    .cursors
                    .iter()
                    .map(|(k, v)| (k.to_string(), json!(v)))
                    .collect();
                let cb: Map<String, Value> = sb
                    .cursors
                    .iter()
                    .map(|(k, v)| (k.to_string(), json!(v)))
                    .collect();
                if let Some((sub, va, vb)) =
                    raw_first_difference(&Value::Object(ca), &Value::Object(cb))
                {
                    return Some(
                        WorldDiff {
                            path: format!("{prefix}.cursors.{sub}"),
                            a: va,
                            b: vb,
                        }
                        .to_json(),
                    );
                }
            }
        }
        None
    }

    fn first_pending_commands_diff(&self, other: &Sim) -> Result<Option<Value>, Error> {
        let va: Vec<Value> = self
            .cmds
            .queue
            .iter()
            .map(|q| self.cmds.show_queued(q))
            .collect::<Result<_, _>>()?;
        let vb: Vec<Value> = other
            .cmds
            .queue
            .iter()
            .map(|q| other.cmds.show_queued(q))
            .collect::<Result<_, _>>()?;
        Ok(first_difference(
            &json!({ "pending_commands": va }),
            &json!({ "pending_commands": vb }),
        ))
    }

    /// Compares `self` and `other`, returning `{first, sections}` if any
    /// canonical section differs, or `None` when their states match bit-for-bit.
    pub fn diff(&self, other: &Sim) -> Result<Option<Value>, Error> {
        let a = self.section_hashes()?;
        let b = other.section_hashes()?;
        let mut sections: Vec<String> = a
            .iter()
            .filter(|(name, hash)| {
                b.iter()
                    .find(|(bn, _)| bn == name)
                    .is_none_or(|(_, bh)| bh != hash)
            })
            .map(|(name, _)| name.clone())
            .collect();
        sections.extend(
            b.iter()
                .filter(|(bn, _)| a.iter().all(|(an, _)| an != bn))
                .map(|(bn, _)| bn.clone()),
        );
        if sections.is_empty() {
            return Ok(None);
        }
        let first = if self.tick != other.tick {
            Some(
                WorldDiff {
                    path: "tick".into(),
                    a: json!(self.tick),
                    b: json!(other.tick),
                }
                .to_json(),
            )
        } else if self.seed != other.seed {
            Some(
                WorldDiff {
                    path: "seed".into(),
                    a: json!(self.seed),
                    b: json!(other.seed),
                }
                .to_json(),
            )
        } else if self.tick_hz != other.tick_hz {
            Some(
                WorldDiff {
                    path: "tick_hz".into(),
                    a: json!(self.tick_hz),
                    b: json!(other.tick_hz),
                }
                .to_json(),
            )
        } else if self.run_counter != other.run_counter {
            Some(
                WorldDiff {
                    path: "run_counter".into(),
                    a: json!(self.run_counter),
                    b: json!(other.run_counter),
                }
                .to_json(),
            )
        } else if let Some(sys_diff) = self.first_system_diff(other) {
            Some(sys_diff)
        } else if self.actions != other.actions {
            first_difference(
                &json!({ "actions": self.actions }),
                &json!({ "actions": other.actions }),
            )
        } else if let Some(w_diff) = self.world.first_diff(&other.world)? {
            Some(w_diff.to_json())
        } else if self.edges != other.edges {
            first_difference(
                &json!({ "pending_edges": self.edges }),
                &json!({ "pending_edges": other.edges }),
            )
        } else if let Some(cmd_diff) = self.first_pending_commands_diff(other)? {
            Some(cmd_diff)
        } else {
            let sec = &sections[0];
            let ha = a
                .iter()
                .find(|(n, _)| n == sec)
                .map_or(Value::Null, |(_, h)| json!(h));
            let hb = b
                .iter()
                .find(|(n, _)| n == sec)
                .map_or(Value::Null, |(_, h)| json!(h));
            Some(
                WorldDiff {
                    path: sec.clone(),
                    a: ha,
                    b: hb,
                }
                .to_json(),
            )
        };
        Ok(Some(json!({
            "first": first,
            "sections": sections,
        })))
    }
}

/// Returns section names whose hashes differ between `live` and a JSON-recorded
/// `[[name, hash], ...]` array (including sections present on only one side).
pub fn differing_sections(
    live: &[(String, String)],
    recorded: &Value,
) -> Result<Vec<String>, Error> {
    let arr = recorded.as_array().ok_or_else(|| {
        Error::path("recorded section hashes must be a JSON array of [name, hash] pairs")
    })?;
    let mut rec = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    for (idx, item) in arr.iter().enumerate() {
        let pair = item.as_array().ok_or_else(|| {
            Error::path(format!(
                "recorded section hash at index {idx} must be a 2-element [name, hash] array"
            ))
        })?;
        if pair.len() != 2 {
            return Err(Error::path(format!(
                "recorded section hash at index {idx} has {} elements, expected 2",
                pair.len()
            )));
        }
        let name = pair[0].as_str().ok_or_else(|| {
            Error::path(format!(
                "recorded section hash at index {idx} name must be a string"
            ))
        })?;
        let hash = pair[1].as_str().ok_or_else(|| {
            Error::path(format!(
                "recorded section hash at index {idx} digest must be a string"
            ))
        })?;
        if !seen.insert(name) {
            return Err(Error::path(format!(
                "recorded section hashes contain duplicate section `{name}`"
            )));
        }
        rec.push((name.to_string(), hash.to_string()));
    }
    let mut out: Vec<String> = live
        .iter()
        .filter(|(n, h)| rec.iter().find(|r| &r.0 == n).is_none_or(|r| &r.1 != h))
        .map(|(n, _)| n.clone())
        .collect();
    out.extend(
        rec.iter()
            .filter(|r| live.iter().all(|(n, _)| n != &r.0))
            .map(|r| r.0.clone()),
    );
    Ok(out)
}
