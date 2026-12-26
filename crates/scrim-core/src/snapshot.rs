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
const MAGIC: &[u8; 8] = b"SCRSNAP1";

/// Wrapper header for simulation state followed by an unhashed presentation event tail:
/// `WITH_TAIL || state_len: u64 || state(SCRSNAP1...) || tail`.
const WITH_TAIL: &[u8; 8] = b"SCRSNPT1";

const MAX_PREALLOC_ITEMS: usize = 1024;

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
            h.write_str(&c.data.to_string());
        }
        h.finish()
    }

    /// Fallibly serializes the entire simulation state (plus optional presentation
    /// event tail when any `EventCursor` is alive) into a deterministic byte buffer.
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

    /// Serializes the entire simulation state into a deterministic byte buffer.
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

    /// Atomically restores a snapshot produced by a matching build/schedule of
    /// this [`crate::App`] using default [`DecodeLimits`].
    ///
    /// On any schema mismatch, corruption, truncation, trailing bytes, or limit
    /// violation, `self` is left completely unchanged.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.restore_with_limits(bytes, DecodeLimits::default())
    }

    /// Atomically restores a snapshot under explicit [`DecodeLimits`].
    pub fn restore_with_limits(&mut self, bytes: &[u8], limits: DecodeLimits) -> Result<(), Error> {
        let mut ctx = DecodeCtx::new(limits);

        // Unwrap optional presentation event tail wrapper (`SCRSNPT1`).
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

        let mut input = state_bytes.strip_prefix(MAGIC.as_slice()).ok_or_else(|| {
            Error::snapshot("not a Scrim simulation snapshot (expected SCRSNAP1/SCRSNPT1 magic)")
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
            if actions.contains_key(&name) {
                return Err(Error::snapshot(format!(
                    "snapshot has duplicate input action `{name}`"
                )));
            }
            if val != 0.0 {
                actions.insert(name, val);
            }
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
