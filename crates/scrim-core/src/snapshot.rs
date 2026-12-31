//! Full simulation binary snapshots (`Sim::snapshot`, `Sim::restore`) and
//! hex-formatted streaming state digests (`Sim::hash`).
//!
//! Snapshots capture every bit of deterministic simulation state — `tick`,
//! `seed`, `run_counter`, `tick_hz`, every system's RNG stream/cursors/
//! `last_run`, active action levels, complete `World` state (entities,
//! columns, resources, event window, opaque stores), pending live inputs/edges,
//! and queued typed commands — plus an optional unhashed presentation event
//! tail when any [`crate::EventCursor`] is live.
//!
//! ## Compatibility Boundary
//!
//! Binary snapshots (`SCRSNAP2` / `SCRSNPT2`) are **same-layout only**:
//! cross-version migration across changed reflected types, store registrations,
//! schedules, or tick rates is deliberately unsupported in pre-`1.0` alpha.
//! Every store header and pending command header embeds its recursive 64-bit
//! reflected schema fingerprint so any top-level or nested `reflect!` /
//! `reflect_enum!` layout change fails atomically with a clear `E-SNAPSHOT`
//! schema-mismatch error instead of a misleading truncation or trailing-byte
//! error. Callers that persist snapshots on disk should store and compare
//! [`Sim::layout_id`] (or [`crate::World::layout_id`] for standalone worlds)
//! before calling [`Sim::restore`].
//!
//! Note: [`Kind::Opaque`] stores carry no reflected field list and contribute
//! only `(name, Kind::Opaque)` to [`Sim::layout_id`] / [`crate::StoreInfo::schema_hash`];
//! opaque plugins remain responsible for validating their own internal binary
//! codec version inside their [`crate::LoadFn`] callback.
//!
//! [`Sim::restore`] is **single-pass atomic**: every section (including the
//! world, optional event tail, event tick/floor bounds, and pending commands)
//! is decoded, budget-checked, and validated under [`DecodeLimits`] before
//! mutating `self`, so a corrupt, truncated, or mismatched snapshot never
//! partially overwrites a live simulation.

use crate::Error;
use crate::core_types::Time;
use crate::reflect::{DecodeCtx, DecodeLimits, Field};
use crate::sim::{InputEvent, Sim};
use crate::world::Kind;
use scrim_math::hash::Fnv1a64;
use scrim_math::rng::Rng;
use std::collections::BTreeMap;

/// Snapshot header for simulation state without an attached presentation event tail.
const MAGIC: &[u8; 8] = b"SCRSNAP2";

/// Wrapper header for simulation state followed by an unhashed presentation event tail:
/// `WITH_TAIL || state_len: u64 || state(SCRSNAP2...) || tail`.
const WITH_TAIL: &[u8; 8] = b"SCRSNPT2";

/// Legacy v1 snapshot headers (predating embedded per-store/per-command schema hashes).
const LEGACY_MAGIC_V1: &[u8; 8] = b"SCRSNAP1";
const LEGACY_WITH_TAIL_V1: &[u8; 8] = b"SCRSNPT1";

const MAX_PREALLOC_ITEMS: usize = 1024;

fn hash_json_canonical(h: &mut Fnv1a64, root: &serde_json::Value) {
    enum Work<'a> {
        Val(&'a serde_json::Value),
        Key(&'a str),
    }
    let mut stack = vec![Work::Val(root)];
    while let Some(item) = stack.pop() {
        match item {
            Work::Key(k) => h.write_str(k),
            Work::Val(v) => match v {
                serde_json::Value::Null => h.write_u8(0),
                serde_json::Value::Bool(b) => {
                    h.write_u8(1);
                    h.write_bool(*b);
                }
                serde_json::Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        h.write_u8(2);
                        h.write_u64(u);
                    } else if let Some(i) = n.as_i64() {
                        h.write_u8(3);
                        h.write_i64(i);
                    } else if let Some(f) = n.as_f64() {
                        h.write_u8(4);
                        h.write_f64(f);
                    } else {
                        h.write_u8(5);
                        h.write_str(&n.to_string());
                    }
                }
                serde_json::Value::String(s) => {
                    h.write_u8(6);
                    h.write_str(s);
                }
                serde_json::Value::Array(arr) => {
                    h.write_u8(7);
                    h.write_u64(arr.len() as u64);
                    for elem in arr.iter().rev() {
                        stack.push(Work::Val(elem));
                    }
                }
                serde_json::Value::Object(map) => {
                    h.write_u8(8);
                    h.write_u64(map.len() as u64);
                    let mut entries: Vec<(&str, &serde_json::Value)> =
                        map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                    for (k, val) in entries.into_iter().rev() {
                        stack.push(Work::Val(val));
                        stack.push(Work::Key(k));
                    }
                }
            },
        }
    }
}

fn is_legacy_v1_header(bytes: &[u8]) -> bool {
    bytes.starts_with(LEGACY_WITH_TAIL_V1.as_slice())
        || bytes.starts_with(LEGACY_MAGIC_V1.as_slice())
}

impl Sim {
    /// Deterministic fingerprint of recorded input/command history strictly
    /// before `tick`, used during [`Self::restore`] to distinguish same-timeline
    /// rewinds from cross-timeline restores without global IDs.
    fn history_digest_before(&self, tick: u64) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.seed);
        h.write_u32(self.tick_hz);
        for e in self.log.iter().filter(|e| e.tick < tick) {
            h.write_u8(1);
            h.write_u64(e.tick);
            h.write_str(&e.action);
            h.write_f32(e.value);
        }
        for c in self.cmds.log.iter().filter(|c| c.tick < tick) {
            h.write_u8(2);
            h.write_u64(c.tick);
            h.write_u32(c.from);
            h.write_str(&c.name);
            hash_json_canonical(&mut h, &c.data);
        }
        h.finish()
    }

    /// Canonical 64-bit FNV-1a snapshot layout fingerprint for this simulation.
    ///
    /// Covers the snapshot format version (`SCRSNAP2`), fixed `tick_hz`,
    /// resolved tick/startup system names and per-system substep counts in
    /// schedule order, registered input actions (name + level/delta kind),
    /// registered command schemas (including nested `reflect!` /
    /// `reflect_enum!` types), and [`crate::World::schema_hash`] (every
    /// component, resource, event, and opaque store in registration order).
    ///
    /// Independent of live simulation state (`seed`, `tick`, entity populations,
    /// field values), doc comments, inline units, and `[lo..=hi]` ranges. Compare
    /// [`Self::layout_id`] before restoring persisted snapshots across builds.
    ///
    /// Note: [`Kind::Opaque`] stores have no reflected fields, so they contribute
    /// `(name, Kind::Opaque)` and validate their own binary codec versions in
    /// their [`crate::LoadFn`] callback.
    pub fn schema_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("scrim-sim-layout-2");
        h.write_bytes(MAGIC);
        h.write_u32(self.tick_hz);
        h.write_u64(self.resolved.tick.len() as u64);
        h.write_u64(self.resolved.startup.len() as u64);
        h.write_u64(self.states.len() as u64);
        for st in &self.states {
            h.write_str(&st.name);
        }
        h.write_u64(self.resolved.substeps.len() as u64);
        for &sub in &self.resolved.substeps {
            h.write_u32(sub);
        }
        h.write_u64(self.known_actions.len() as u64);
        for action in &self.known_actions {
            h.write_str(action);
            h.write_bool(self.is_delta(action));
        }
        h.write_u64(self.cmds.kinds.len() as u64);
        for kind in &self.cmds.kinds {
            h.write_u64(kind.schema_hash());
        }
        h.write_u64(self.world.schema_hash());
        h.finish()
    }

    /// Lowercase 16-hex-digit snapshot layout fingerprint matching
    /// [`Self::schema_hash`].
    ///
    /// Persist alongside saved snapshots and compare before calling
    /// [`Self::restore`] to detect build or reflected-type layout drift cleanly.
    pub fn layout_id(&self) -> String {
        format!("{:016x}", self.schema_hash())
    }

    /// Fallibly serializes the entire simulation state (plus optional presentation
    /// event tail when any `EventCursor` is alive) into a deterministic `SCRSNAP2`
    /// / `SCRSNPT2` byte buffer.
    ///
    /// Snapshots are **same-layout only** (see [`Self::layout_id`]): restoring
    /// into a build whose reflected component, resource, event, nested struct,
    /// enum, schedule, or command layout differs fails atomically with
    /// `E-SNAPSHOT`.
    pub fn try_snapshot(&self) -> Result<Vec<u8>, Error> {
        let state = self.try_state_bytes()?;
        let tail = self.world.try_put_tail()?;
        if tail.is_empty() {
            return Ok(state);
        }
        let mut out = Vec::with_capacity(WITH_TAIL.len() + 8 + state.len() + tail.len());
        out.extend_from_slice(WITH_TAIL);
        (state.len() as u64).put(&mut out);
        out.extend_from_slice(&state);
        out.extend_from_slice(&tail);
        Ok(out)
    }

    /// Serializes the entire simulation state into a deterministic `SCRSNAP2` /
    /// `SCRSNPT2` byte buffer (same-layout only; see [`Self::layout_id`]).
    ///
    /// # Panics
    /// Panics if any world store is currently mutably borrowed; prefer
    /// [`Self::try_snapshot`] when store borrows may be live.
    pub fn snapshot(&self) -> Vec<u8> {
        self.try_snapshot().expect("Sim::snapshot")
    }

    /// Encodes deterministic simulation state bytes (excluding presentation-only
    /// event tails, wall-clock timings, frame accumulator, and watches).
    pub(crate) fn try_state_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut out = MAGIC.to_vec();
        self.tick.put(&mut out);
        self.seed.put(&mut out);
        self.run_counter.put(&mut out);
        self.tick_hz.put(&mut out);
        self.history_digest_before(self.tick).put(&mut out);

        let state_count =
            u32::try_from(self.states.len()).expect("E-SNAPSHOT: system count exceeds u32::MAX");
        state_count.put(&mut out);
        for st in &self.states {
            st.name.put(&mut out);
            for word in st.rng.state() {
                word.put(&mut out);
            }
            st.last_run.put(&mut out);
            let cursor_count =
                u32::try_from(st.cursors.len()).expect("E-SNAPSHOT: cursor count exceeds u32::MAX");
            cursor_count.put(&mut out);
            for (&store_idx, &seq) in &st.cursors {
                self.world.info()[store_idx].name.put(&mut out);
                seq.put(&mut out);
            }
        }

        let action_count =
            u32::try_from(self.actions.len()).expect("E-SNAPSHOT: action count exceeds u32::MAX");
        action_count.put(&mut out);
        for (name, &val) in &self.actions {
            name.put(&mut out);
            val.put(&mut out);
        }

        self.world.try_put(&mut out)?;

        // Pending live input edges, current-tick input log entries, and queued commands.
        let edge_count =
            u32::try_from(self.edges.len()).expect("E-SNAPSHOT: edge count exceeds u32::MAX");
        edge_count.put(&mut out);
        for (name, &(up, down)) in &self.edges {
            name.put(&mut out);
            up.put(&mut out);
            down.put(&mut out);
        }

        let now_inputs: Vec<&InputEvent> =
            self.log.iter().filter(|e| e.tick == self.tick).collect();
        let now_count = u32::try_from(now_inputs.len())
            .expect("E-SNAPSHOT: pending input log exceeds u32::MAX");
        now_count.put(&mut out);
        for e in now_inputs {
            e.action.put(&mut out);
            e.value.put(&mut out);
        }

        self.cmds.put_pending(&mut out);
        // Trailing simulation-wide layout fingerprint guarantees `restore()` rejects any
        // build-level action/command/schedule drift (even when queues/actions are idle)
        // while keeping pinpoint per-store and per-pending-command diagnostics earlier.
        self.schema_hash().put(&mut out);
        Ok(out)
    }

    /// Canonical 64-bit FNV-1a simulation state digest formatted as 16 lowercase
    /// hex digits.
    ///
    /// Streams directly via [`Self::state_hash`] with zero snapshot buffer
    /// allocation, canonicalizing `-0.0 == +0.0` and strictly excluding
    /// presentation event tails, wall-clock timings, and frame accumulators.
    pub fn hash(&self) -> Result<String, Error> {
        Ok(format!("{:016x}", self.state_hash()?))
    }

    /// Atomically restores a `SCRSNAP2` / `SCRSNPT2` snapshot produced by a
    /// matching build/schedule/layout of this [`crate::App`] (see
    /// [`Self::layout_id`]) using default [`DecodeLimits`].
    ///
    /// Cross-version snapshot migration is unsupported: legacy `SCRSNAP1` /
    /// `SCRSNPT1` payloads and snapshots whose reflected store or command layout
    /// differs fail atomically with `E-SNAPSHOT`, leaving `self` completely
    /// unchanged.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.restore_with_limits(bytes, DecodeLimits::default())
    }

    /// Atomically restores a same-layout `SCRSNAP2` / `SCRSNPT2` snapshot under
    /// explicit [`DecodeLimits`] (see [`Self::layout_id`]).
    ///
    /// Legacy `SCRSNAP1` / `SCRSNPT1` snapshots, schema mismatches, corruption,
    /// truncation, trailing bytes, and limit violations all fail with
    /// `E-SNAPSHOT` without mutating `self`.
    pub fn restore_with_limits(&mut self, bytes: &[u8], limits: DecodeLimits) -> Result<(), Error> {
        if is_legacy_v1_header(bytes) {
            return Err(legacy_v1_error());
        }

        let mut ctx = DecodeCtx::new(limits);

        // Unwrap optional presentation event tail wrapper (`SCRSNPT2`).
        let (state_bytes, tail_bytes) = match bytes.strip_prefix(WITH_TAIL.as_slice()) {
            Some(mut rest) => {
                let state_len_u64 = u64::take_with(&mut rest, &mut ctx)?;
                let state_len = usize::try_from(state_len_u64).map_err(|_| {
                    Error::snapshot(format!(
                        "snapshot state length {state_len_u64} exceeds usize"
                    ))
                })?;
                if state_len > rest.len() {
                    return Err(Error::snapshot(format!(
                        "snapshot claims {state_len} state bytes, but only {} remain",
                        rest.len()
                    )));
                }
                let (state_part, tail_part) = rest.split_at(state_len);
                if tail_part.is_empty() {
                    return Err(Error::snapshot(
                        "tailed snapshot wrapper carries an empty event tail",
                    ));
                }
                (state_part, Some(tail_part))
            }
            None => (bytes, None),
        };

        if is_legacy_v1_header(state_bytes) {
            return Err(legacy_v1_error());
        }

        let mut input = state_bytes.strip_prefix(MAGIC.as_slice()).ok_or_else(|| {
            Error::snapshot("not a Scrim simulation snapshot (expected SCRSNAP2/SCRSNPT2 magic)")
        })?;
        let i = &mut input;

        let tick = u64::take_with(i, &mut ctx)?;
        let seed = u64::take_with(i, &mut ctx)?;
        let run_counter = u64::take_with(i, &mut ctx)?;
        let tick_hz = u32::take_with(i, &mut ctx)?;
        let snap_history_digest = u64::take_with(i, &mut ctx)?;
        if tick_hz != self.tick_hz {
            return Err(Error::snapshot(format!(
                "snapshot tick_hz is {tick_hz}, but this simulation runs at {} Hz",
                self.tick_hz
            )));
        }

        // Decode and verify every system state (RNG, last_run, event cursors).
        let state_count = u32::take_with(i, &mut ctx)? as usize;
        if state_count != self.states.len() {
            return Err(Error::snapshot(format!(
                "snapshot has {state_count} scheduled systems, but this simulation has {}",
                self.states.len()
            )));
        }
        let state_vec_bytes = state_count
            .checked_mul(std::mem::size_of::<(Rng, u64, BTreeMap<usize, u64>)>())
            .ok_or_else(|| Error::snapshot("system state allocation overflow"))?;
        ctx.charge_alloc(state_vec_bytes)?;
        let mut decoded_states = Vec::with_capacity(state_count.min(MAX_PREALLOC_ITEMS));
        for st in &self.states {
            let name = String::take_with(i, &mut ctx)?;
            if name != st.name {
                return Err(Error::snapshot(format!(
                    "snapshot system `{name}` does not match scheduled system `{}`",
                    st.name
                )));
            }
            let words = [
                u64::take_with(i, &mut ctx)?,
                u64::take_with(i, &mut ctx)?,
                u64::take_with(i, &mut ctx)?,
                u64::take_with(i, &mut ctx)?,
            ];
            if words == [0, 0, 0, 0] {
                return Err(Error::snapshot(format!(
                    "snapshot system `{name}` has degenerate all-zero Xoshiro256** RNG state"
                )));
            }
            let rng = Rng::from_state(words);
            let last_run = u64::take_with(i, &mut ctx)?;
            let cursor_count = u32::take_with(i, &mut ctx)? as usize;
            // Minimum wire bytes per cursor: 4 (empty string) + 8 (u64) = 12.
            let min_cursor_bytes = cursor_count
                .checked_mul(12)
                .ok_or_else(|| Error::snapshot("cursor count wire size overflow"))?;
            if min_cursor_bytes > i.len() {
                return Err(Error::snapshot(format!(
                    "system `{name}` cursor count {cursor_count} exceeds remaining snapshot bytes"
                )));
            }
            let cursor_alloc = cursor_count
                .checked_mul(std::mem::size_of::<(usize, u64)>())
                .ok_or_else(|| Error::snapshot("cursor allocation overflow"))?;
            ctx.charge_alloc(cursor_alloc)?;
            let mut cursors = BTreeMap::new();
            for _ in 0..cursor_count {
                let store_name = String::take_with(i, &mut ctx)?;
                let idx = self.world.index_by_name(&store_name).ok_or_else(|| {
                    Error::snapshot(format!(
                        "system `{name}` references unknown event store `{store_name}`"
                    ))
                })?;
                if self.world.info()[idx].kind != Kind::Event {
                    return Err(Error::snapshot(format!(
                        "system `{name}` cursor references non-event store `{store_name}`"
                    )));
                }
                let seq = u64::take_with(i, &mut ctx)?;
                if cursors.insert(idx, seq).is_some() {
                    return Err(Error::snapshot(format!(
                        "system `{name}` has duplicate cursor for event store `{store_name}`"
                    )));
                }
            }
            decoded_states.push((rng, last_run, cursors));
        }

        // Decode active input actions (must be registered, finite, and unique).
        let action_count = u32::take_with(i, &mut ctx)? as usize;
        // Minimum wire bytes per action: 4 (empty string) + 4 (f32) = 8.
        let min_action_bytes = action_count
            .checked_mul(8)
            .ok_or_else(|| Error::snapshot("action count wire size overflow"))?;
        if min_action_bytes > i.len() {
            return Err(Error::snapshot(format!(
                "action count {action_count} exceeds remaining snapshot bytes"
            )));
        }
        let action_alloc = action_count
            .checked_mul(std::mem::size_of::<(String, f32)>())
            .ok_or_else(|| Error::snapshot("action allocation overflow"))?;
        ctx.charge_alloc(action_alloc)?;
        let mut actions = BTreeMap::new();
        let mut seen_actions = std::collections::BTreeSet::new();
        for _ in 0..action_count {
            let name = String::take_with(i, &mut ctx)?;
            if !self.known_actions.iter().any(|a| a == &name) {
                return Err(Error::snapshot(format!(
                    "snapshot contains unregistered input action `{name}`"
                )));
            }
            let val = f32::take_with(i, &mut ctx)?;
            if !val.is_finite() {
                return Err(Error::snapshot(format!(
                    "snapshot action `{name}` has non-finite value {val}"
                )));
            }
            let val = if val == 0.0 { 0.0 } else { val };
            if seen_actions.contains(&name) {
                return Err(Error::snapshot(format!(
                    "snapshot has duplicate input action `{name}`"
                )));
            }
            if val != 0.0 {
                actions.insert(name.clone(), val);
            }
            seen_actions.insert(name);
        }

        // Stage world state (and optional presentation event tail) without mutating `self`,
        // validating that no event store has a floor or event tick beyond `tick` (P0-2).
        let mut staged_world = self.world.decode_staged(i, &mut ctx)?;
        staged_world.validate_event_ticks(tick, self.world.info())?;
        let tail_orders = match tail_bytes {
            Some(t) => {
                let orders = self
                    .world
                    .decode_tail_staged(&mut staged_world, t, &mut ctx)?;
                staged_world.validate_event_ticks(tick, self.world.info())?;
                Some(orders)
            }
            None => None,
        };

        // Decode pending edges, pending current-tick input log, and pending commands.
        let edge_count = u32::take_with(i, &mut ctx)? as usize;
        // Minimum wire bytes per edge entry: 4 (empty string) + 4 + 4 = 12.
        let min_edge_bytes = edge_count
            .checked_mul(12)
            .ok_or_else(|| Error::snapshot("pending edge count wire size overflow"))?;
        if min_edge_bytes > i.len() {
            return Err(Error::snapshot(format!(
                "pending edge count {edge_count} exceeds remaining snapshot bytes"
            )));
        }
        let edge_alloc = edge_count
            .checked_mul(std::mem::size_of::<(String, (u32, u32))>())
            .ok_or_else(|| Error::snapshot("pending edge allocation overflow"))?;
        ctx.charge_alloc(edge_alloc)?;
        let mut edges = BTreeMap::new();
        for _ in 0..edge_count {
            let name = String::take_with(i, &mut ctx)?;
            if !self.known_actions.iter().any(|a| a == &name) {
                return Err(Error::snapshot(format!(
                    "snapshot pending edge references unregistered action `{name}`"
                )));
            }
            let up = u32::take_with(i, &mut ctx)?;
            let down = u32::take_with(i, &mut ctx)?;
            if edges.insert(name.clone(), (up, down)).is_some() {
                return Err(Error::snapshot(format!(
                    "snapshot has duplicate pending edge `{name}`"
                )));
            }
        }

        let now_count = u32::take_with(i, &mut ctx)? as usize;
        // Minimum wire bytes per pending log entry: 4 (empty string) + 4 (f32) = 8.
        let min_now_bytes = now_count
            .checked_mul(8)
            .ok_or_else(|| Error::snapshot("pending input count wire size overflow"))?;
        if min_now_bytes > i.len() {
            return Err(Error::snapshot(format!(
                "pending input count {now_count} exceeds remaining snapshot bytes"
            )));
        }
        let now_alloc = now_count
            .checked_mul(std::mem::size_of::<InputEvent>())
            .ok_or_else(|| Error::snapshot("pending input allocation overflow"))?;
        ctx.charge_alloc(now_alloc)?;
        let mut now_inputs = Vec::with_capacity(now_count.min(MAX_PREALLOC_ITEMS));
        for _ in 0..now_count {
            let action = String::take_with(i, &mut ctx)?;
            if !self.known_actions.iter().any(|a| a == &action) {
                return Err(Error::snapshot(format!(
                    "snapshot pending input references unregistered action `{action}`"
                )));
            }
            let value = f32::take_with(i, &mut ctx)?;
            if !value.is_finite() {
                return Err(Error::snapshot(format!(
                    "snapshot pending input `{action}` has non-finite value {value}"
                )));
            }
            now_inputs.push(InputEvent {
                tick,
                action,
                value: if value == 0.0 { 0.0 } else { value },
            });
        }

        let pending_cmds = self.cmds.decode_pending(i, tick, &mut ctx)?;

        let snap_sim_schema = u64::take_with(i, &mut ctx)?;
        let expected_sim_schema = self.schema_hash();
        if snap_sim_schema != expected_sim_schema {
            return Err(Error::snapshot(format!(
                "simulation layout mismatch (snapshot={snap_sim_schema:016x}, sim={expected_sim_schema:016x}): \
                 registered actions, commands, schedule phases/substeps, or reflected schemas changed; \
                 compare Sim::layout_id() before restoring"
            )));
        }

        if !i.is_empty() {
            return Err(Error::snapshot(format!(
                "simulation snapshot had {} unexpected trailing bytes",
                i.len()
            )));
        }

        // Determine whether `self` shares the exact pre-`tick` timeline of this snapshot
        // so cross-timeline restores never retain stale prior-timeline logs (P1-9).
        let same_timeline =
            self.seed == seed && self.history_digest_before(tick) == snap_history_digest;

        // All sections decoded and validated — commit atomically!
        self.world.commit_staged(staged_world, tail_orders);
        if tail_orders.is_none() {
            let now = self.world.try_resource::<Time>().map_or(0.0, |t| t.elapsed);
            self.world.retime_events(tick, now, self.dt);
        }
        self.tick = tick;
        self.seed = seed;
        self.run_counter = run_counter;
        self.actions = actions;
        self.edges = edges;
        for (st, (rng, last_run, cursors)) in self.states.iter_mut().zip(decoded_states) {
            st.rng = rng;
            st.last_run = last_run;
            st.cursors = cursors;
        }
        self.cmds
            .commit_pending(pending_cmds, tick, same_timeline, limits);
        self.world.set_now_all(self.run_counter.saturating_add(1));
        self.derived.clear();
        self.acc = 0.0;
        self.lead = 1;
        self.restores = self.restores.saturating_add(1);
        if same_timeline {
            self.log.retain(|e| e.tick < tick);
        } else {
            self.log.clear();
        }
        self.log.extend(now_inputs);
        self.applied = self.script.iter().take_while(|e| e.tick < tick).count();
        Ok(())
    }
}

fn legacy_v1_error() -> Error {
    Error::snapshot(
        "unsupported legacy snapshot format SCRSNAP1/SCRSNPT1 (expected SCRSNAP2/SCRSNPT2): \
         v1 snapshots lack embedded per-store schema hashes and cross-version snapshot restore is unsupported; \
         re-capture the snapshot with this build",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, Value, json};

    fn json_digest(v: &Value) -> u64 {
        let mut h = Fnv1a64::new();
        hash_json_canonical(&mut h, v);
        h.finish()
    }

    #[test]
    fn hash_json_canonical_covers_all_tags_and_is_object_key_order_invariant() {
        let mut map_ab = Map::new();
        map_ab.insert("a".into(), json!(1u64));
        map_ab.insert("b".into(), json!(-2i64));
        map_ab.insert("c".into(), Value::from(0.0_f64));
        map_ab.insert("d".into(), json!([null, true, false, "hi"]));

        let mut map_ba = Map::new();
        map_ba.insert("d".into(), json!([null, true, false, "hi"]));
        map_ba.insert("c".into(), Value::from(-0.0_f64));
        map_ba.insert("b".into(), json!(-2i64));
        map_ba.insert("a".into(), json!(1u64));

        assert_eq!(
            json_digest(&Value::Object(map_ab)),
            json_digest(&Value::Object(map_ba))
        );

        let distinct = [
            json_digest(&Value::Null),
            json_digest(&json!(false)),
            json_digest(&json!(true)),
            json_digest(&json!(0u64)),
            json_digest(&json!(-1i64)),
            json_digest(&Value::from(0.0_f64)),
            json_digest(&json!("0")),
            json_digest(&json!([])),
            json_digest(&json!({})),
        ];
        let unique: std::collections::BTreeSet<u64> = distinct.into_iter().collect();
        assert_eq!(unique.len(), 9);
    }
}
