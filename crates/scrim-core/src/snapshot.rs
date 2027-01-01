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
use crate::commands::Command;
use crate::core_types::Time;
use crate::reflect::{DecodeCtx, DecodeLimits, Field};
use crate::sim::{InputEvent, Sim};
use crate::world::Kind;
use scrim_math::hash::Fnv1a64;
use scrim_math::rng::Rng;
use std::cell::Cell;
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

pub(crate) const INPUT_DIGEST_CHECKPOINT_STRIDE: usize = 256;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HistoryVisits {
    pub(crate) prefix_inputs: usize,
    pub(crate) prefix_cmds: usize,
    pub(crate) current_inputs: usize,
}

#[inline]
fn base_history_hasher(seed: u64, tick_hz: u32) -> Fnv1a64 {
    let mut h = Fnv1a64::new();
    h.write_u64(seed);
    h.write_u32(tick_hz);
    h
}

#[inline]
fn hash_input_event(h: &mut Fnv1a64, e: &InputEvent) {
    h.write_u8(1);
    h.write_u64(e.tick);
    h.write_str(&e.action);
    h.write_f32(e.value);
}

#[inline]
fn hash_command_event(h: &mut Fnv1a64, c: &Command) {
    h.write_u8(2);
    h.write_u64(c.tick);
    h.write_u32(c.from);
    h.write_str(&c.name);
    hash_json_canonical(h, &c.data);
}

/// Incremental `< self.tick` history-digest state keeping `SCRSNAP2` bytes
/// bit-identical while avoiding full input-log rescans on save and restore.
///
/// Complexity (preserving `SCRSNAP2`'s single FNV-1a stream `seed || tick_hz || inputs || cmds`):
/// - Same-tick save / restore: `O(1)` digest lookup (`0` prefix inputs, `0` prefix commands)
///   plus `O(|now_inputs|)` zero-alloc slice serialization.
/// - Input-only advance + save/restore: `O(1)` digest (`0` old inputs); rewind visits
///   `< INPUT_DIGEST_CHECKPOINT_STRIDE` (`<= 255`) prefix inputs after `O(log I)` search.
/// - Command-only advance (no new inputs since the last cached digest): `O(|new_cmds|)`
///   incremental fold onto `full_cache`.
/// - Mixed advance/rewind/forward-seek where `inputs(< tick)` changes while `cmd_prefix > 0`:
///   `0` old inputs rescanned (or `< 256` on rewind; a forward-seek crossing a stride boundary
///   re-folds only the newly absorbed pending inputs `O(|new_inputs|)` to emit checkpoints),
///   while `cmds.log[..cmd_prefix]` re-folds in `O(C)` once on that save/restore (subsequent
///   same-tick saves/restores hit `full_cache` in `O(1)`).
pub(crate) struct HistoryDigestState {
    /// Count of entries in `Sim::log` with `e.tick < self.tick`.
    input_prefix_len: usize,
    /// Count of entries in `CommandState::log` with `c.tick < self.tick`.
    cmd_prefix_len: usize,
    /// Running FNV-1a state over `(seed, tick_hz, log[..input_prefix_len])`.
    input_hasher: Fnv1a64,
    /// Checkpoints `[k] = FNV-1a(seed, tick_hz, log[..k * INPUT_DIGEST_CHECKPOINT_STRIDE])`.
    /// Always has `len() == input_prefix_len / INPUT_DIGEST_CHECKPOINT_STRIDE + 1`.
    input_checkpoints: Vec<Fnv1a64>,
    /// Memoized `(cached_cmd_len, FNV-1a after cmds[..cached_cmd_len])` built on top of
    /// `input_hasher` (always `cached_cmd_len <= cmd_prefix_len` when `Some`).
    full_cache: Cell<Option<(usize, Fnv1a64)>>,
    #[cfg(test)]
    last_visits: Cell<HistoryVisits>,
}

impl HistoryDigestState {
    pub(crate) fn new(seed: u64, tick_hz: u32) -> Self {
        let base = base_history_hasher(seed, tick_hz);
        Self {
            input_prefix_len: 0,
            cmd_prefix_len: 0,
            input_hasher: base,
            input_checkpoints: vec![base],
            full_cache: Cell::new(Some((0, base))),
            #[cfg(test)]
            last_visits: Cell::new(HistoryVisits::default()),
        }
    }

    /// Resets cached history state for a fresh timeline (`!same_timeline` restore),
    /// preserving `last_visits` from the triggering restore check for test inspection.
    fn reset(&mut self, seed: u64, tick_hz: u32) {
        let base = base_history_hasher(seed, tick_hz);
        self.input_prefix_len = 0;
        self.cmd_prefix_len = 0;
        self.input_hasher = base;
        self.input_checkpoints = vec![base];
        self.full_cache.set(Some((0, base)));
    }

    /// Folds newly completed tick entries into `< self.tick` after `self.tick` strictly advances.
    pub(crate) fn advance_tick(&mut self, log: &[InputEvent], cmd_prefix_len: usize) {
        let new_input_len = log.len();
        debug_assert!(
            new_input_len >= self.input_prefix_len,
            "Sim::log shrank past input_prefix_len without updating HistoryDigestState"
        );
        debug_assert!(
            cmd_prefix_len >= self.cmd_prefix_len,
            "CommandState::log shrank past cmd_prefix_len without updating HistoryDigestState"
        );
        if new_input_len > self.input_prefix_len {
            for (i, e) in log[self.input_prefix_len..new_input_len].iter().enumerate() {
                let global_idx = self.input_prefix_len + i;
                hash_input_event(&mut self.input_hasher, e);
                if (global_idx + 1).is_multiple_of(INPUT_DIGEST_CHECKPOINT_STRIDE) {
                    self.input_checkpoints.push(self.input_hasher);
                }
            }
            self.input_prefix_len = new_input_len;
            self.cmd_prefix_len = cmd_prefix_len;
            if cmd_prefix_len == 0 {
                self.full_cache.set(Some((0, self.input_hasher)));
            } else {
                // Lazy invalidation avoids O(T * C) command re-hashing during stepping when
                // no snapshot/restore occurs.
                self.full_cache.set(None);
            }
        } else {
            // No new inputs entered `< self.tick`; `full_cache` stays a valid prefix of
            // `cmds.log[..cmd_prefix_len]` (`cached_cmd_len <= old_cmd_prefix_len <= cmd_prefix_len`).
            self.cmd_prefix_len = cmd_prefix_len;
        }
    }

    /// Folds `cmds[..cmd_prefix]` onto `self.input_hasher`, reusing `self.full_cache` whenever
    /// it holds a valid prefix (`cached_cmds <= cmd_prefix`). Returns `(full_hasher, visited)`.
    fn fold_cmds_from_cache(&self, cmds: &[Command], cmd_prefix: usize) -> (Fnv1a64, usize) {
        match self.full_cache.get() {
            Some((cached_cmds, mut h)) if cached_cmds <= cmd_prefix => {
                let slice = &cmds[cached_cmds..cmd_prefix];
                for c in slice {
                    hash_command_event(&mut h, c);
                }
                (h, slice.len())
            }
            _ => {
                let mut h = self.input_hasher;
                let slice = &cmds[..cmd_prefix];
                for c in slice {
                    hash_command_event(&mut h, c);
                }
                (h, slice.len())
            }
        }
    }

    /// Commits a `same_timeline` restore (same-tick, rewind, or forward-seek) onto `self`.
    fn commit_same_timeline(
        &mut self,
        log: &[InputEvent],
        input_prefix: usize,
        cmd_prefix: usize,
        input_hasher: Fnv1a64,
        full_hasher: Fnv1a64,
    ) {
        if input_prefix < self.input_prefix_len {
            self.input_checkpoints
                .truncate(input_prefix / INPUT_DIGEST_CHECKPOINT_STRIDE + 1);
            self.input_hasher = input_hasher;
            self.input_prefix_len = input_prefix;
        } else if input_prefix > self.input_prefix_len {
            let old_ckpt = self.input_prefix_len / INPUT_DIGEST_CHECKPOINT_STRIDE;
            let new_ckpt = input_prefix / INPUT_DIGEST_CHECKPOINT_STRIDE;
            if new_ckpt > old_ckpt {
                // Stride boundary crossed during forward-seek: fold pending slice to record
                // exact intermediate stride checkpoints.
                for (i, e) in log[self.input_prefix_len..input_prefix].iter().enumerate() {
                    let global_idx = self.input_prefix_len + i;
                    hash_input_event(&mut self.input_hasher, e);
                    if (global_idx + 1).is_multiple_of(INPUT_DIGEST_CHECKPOINT_STRIDE) {
                        self.input_checkpoints.push(self.input_hasher);
                    }
                }
            } else {
                // No stride boundary crossed: reuse the already-folded `input_hasher` directly.
                self.input_hasher = input_hasher;
            }
            self.input_prefix_len = input_prefix;
        }
        self.cmd_prefix_len = cmd_prefix;
        self.full_cache.set(Some((cmd_prefix, full_hasher)));
    }

    #[cfg(test)]
    pub(crate) fn last_visits(&self) -> HistoryVisits {
        self.last_visits.get()
    }
}

struct HistoryDigestQuery {
    digest: u64,
    input_prefix: usize,
    cmd_prefix: usize,
    input_hasher: Fnv1a64,
    full_hasher: Fnv1a64,
    #[cfg(test)]
    prefix_inputs_visited: usize,
    #[cfg(test)]
    prefix_cmds_visited: usize,
}

impl Sim {
    /// Deterministic fingerprint of recorded input/command history strictly
    /// before `tick`, used during [`Self::restore`] to distinguish same-timeline
    /// rewinds from cross-timeline restores without global IDs.
    fn query_history_digest_before(&self, tick: u64) -> HistoryDigestQuery {
        if tick == self.tick {
            let input_prefix = self.history.input_prefix_len;
            let cmd_prefix = self.history.cmd_prefix_len;
            let input_hasher = self.history.input_hasher;
            let (full_hasher, cmds_visited) = self
                .history
                .fold_cmds_from_cache(&self.cmds.log, cmd_prefix);
            let _ = cmds_visited;
            self.history.full_cache.set(Some((cmd_prefix, full_hasher)));
            #[cfg(test)]
            self.history.last_visits.set(HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: cmds_visited,
                current_inputs: 0,
            });
            return HistoryDigestQuery {
                digest: full_hasher.finish(),
                input_prefix,
                cmd_prefix,
                input_hasher,
                full_hasher,
                #[cfg(test)]
                prefix_inputs_visited: 0,
                #[cfg(test)]
                prefix_cmds_visited: cmds_visited,
            };
        }

        if tick > self.tick {
            let input_prefix = self.log.len();
            let cmd_prefix = self.cmds.log.len();
            let mut input_hasher = self.history.input_hasher;
            let (full_hasher, inputs_visited, cmds_visited) =
                if input_prefix == self.history.input_prefix_len {
                    let (fh, cv) = self
                        .history
                        .fold_cmds_from_cache(&self.cmds.log, cmd_prefix);
                    (fh, 0, cv)
                } else {
                    let in_slice = &self.log[self.history.input_prefix_len..input_prefix];
                    for e in in_slice {
                        hash_input_event(&mut input_hasher, e);
                    }
                    let mut fh = input_hasher;
                    let cmd_slice = &self.cmds.log[..cmd_prefix];
                    for c in cmd_slice {
                        hash_command_event(&mut fh, c);
                    }
                    (fh, in_slice.len(), cmd_slice.len())
                };
            let _ = (inputs_visited, cmds_visited);
            #[cfg(test)]
            self.history.last_visits.set(HistoryVisits {
                prefix_inputs: inputs_visited,
                prefix_cmds: cmds_visited,
                current_inputs: 0,
            });
            return HistoryDigestQuery {
                digest: full_hasher.finish(),
                input_prefix,
                cmd_prefix,
                input_hasher,
                full_hasher,
                #[cfg(test)]
                prefix_inputs_visited: inputs_visited,
                #[cfg(test)]
                prefix_cmds_visited: cmds_visited,
            };
        }

        // Rewind (`tick < self.tick`): binary-search strictly inside the `< self.tick` prefixes
        // and resume input hashing from the nearest stride checkpoint (`< STRIDE` inputs).
        let input_prefix =
            self.log[..self.history.input_prefix_len].partition_point(|e| e.tick < tick);
        let cmd_prefix =
            self.cmds.log[..self.history.cmd_prefix_len].partition_point(|c| c.tick < tick);

        let (input_hasher, full_hasher, inputs_visited, cmds_visited) =
            if input_prefix == self.history.input_prefix_len {
                let (fh, cv) = self
                    .history
                    .fold_cmds_from_cache(&self.cmds.log, cmd_prefix);
                (self.history.input_hasher, fh, 0, cv)
            } else {
                let ckpt = input_prefix / INPUT_DIGEST_CHECKPOINT_STRIDE;
                let start = ckpt * INPUT_DIGEST_CHECKPOINT_STRIDE;
                let mut ih = self.history.input_checkpoints[ckpt];
                let in_slice = &self.log[start..input_prefix];
                for e in in_slice {
                    hash_input_event(&mut ih, e);
                }
                let mut fh = ih;
                let cmd_slice = &self.cmds.log[..cmd_prefix];
                for c in cmd_slice {
                    hash_command_event(&mut fh, c);
                }
                (ih, fh, in_slice.len(), cmd_slice.len())
            };
        let _ = (inputs_visited, cmds_visited);
        #[cfg(test)]
        self.history.last_visits.set(HistoryVisits {
            prefix_inputs: inputs_visited,
            prefix_cmds: cmds_visited,
            current_inputs: 0,
        });
        HistoryDigestQuery {
            digest: full_hasher.finish(),
            input_prefix,
            cmd_prefix,
            input_hasher,
            full_hasher,
            #[cfg(test)]
            prefix_inputs_visited: inputs_visited,
            #[cfg(test)]
            prefix_cmds_visited: cmds_visited,
        }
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
        let digest_query = self.query_history_digest_before(self.tick);
        digest_query.digest.put(&mut out);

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

        let now_inputs = &self.log[self.history.input_prefix_len..];
        #[cfg(test)]
        self.history.last_visits.set(HistoryVisits {
            prefix_inputs: digest_query.prefix_inputs_visited,
            prefix_cmds: digest_query.prefix_cmds_visited,
            current_inputs: now_inputs.len(),
        });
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
        let same_timeline_query = if self.seed == seed {
            let q = self.query_history_digest_before(tick);
            (q.digest == snap_history_digest).then_some(q)
        } else {
            #[cfg(test)]
            self.history.last_visits.set(HistoryVisits::default());
            None
        };
        let same_timeline = same_timeline_query.is_some();
        let cmd_prefix = same_timeline_query.as_ref().map_or(0, |q| q.cmd_prefix);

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
            .commit_pending(pending_cmds, tick, same_timeline, cmd_prefix, limits);
        self.world.set_now_all(self.run_counter.saturating_add(1));
        self.derived.clear();
        self.acc = 0.0;
        self.lead = 1;
        self.restores = self.restores.saturating_add(1);
        if let Some(q) = same_timeline_query {
            self.log.truncate(q.input_prefix);
            self.history.commit_same_timeline(
                &self.log,
                q.input_prefix,
                q.cmd_prefix,
                q.input_hasher,
                q.full_hasher,
            );
        } else {
            self.log.clear();
            self.history.reset(seed, self.tick_hz);
        }
        self.log.extend(now_inputs);
        self.applied = self.script.partition_point(|e| e.tick < tick);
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
    use crate::{App, Config};
    use serde_json::{Map, Value, json};

    fn json_digest(v: &Value) -> u64 {
        let mut h = Fnv1a64::new();
        hash_json_canonical(&mut h, v);
        h.finish()
    }

    fn brute_force_input_hasher(seed: u64, tick_hz: u32, inputs: &[InputEvent]) -> Fnv1a64 {
        let mut h = base_history_hasher(seed, tick_hz);
        for e in inputs {
            hash_input_event(&mut h, e);
        }
        h
    }

    fn brute_force_history_digest_before(sim: &Sim, tick: u64) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(sim.seed);
        h.write_u32(sim.tick_hz);
        for e in sim.log.iter().filter(|e| e.tick < tick) {
            h.write_u8(1);
            h.write_u64(e.tick);
            h.write_str(&e.action);
            h.write_f32(e.value);
        }
        for c in sim.cmds.log.iter().filter(|c| c.tick < tick) {
            h.write_u8(2);
            h.write_u64(c.tick);
            h.write_u32(c.from);
            h.write_str(&c.name);
            hash_json_canonical(&mut h, &c.data);
        }
        h.finish()
    }

    fn snap_history_digest(snap: &[u8]) -> u64 {
        let state = if snap.starts_with(WITH_TAIL.as_slice()) {
            let state_len = u64::from_le_bytes(snap[8..16].try_into().unwrap()) as usize;
            &snap[16..16 + state_len]
        } else {
            snap
        };
        assert!(state.starts_with(MAGIC.as_slice()));
        u64::from_le_bytes(state[36..44].try_into().unwrap())
    }

    fn assert_history_invariants(sim: &Sim) {
        let exp_input_prefix = sim.log.iter().take_while(|e| e.tick < sim.tick).count();
        assert_eq!(sim.history.input_prefix_len, exp_input_prefix);
        assert!(
            sim.log[..exp_input_prefix]
                .iter()
                .all(|e| e.tick < sim.tick)
        );
        assert!(
            sim.log[exp_input_prefix..]
                .iter()
                .all(|e| e.tick == sim.tick)
        );

        let exp_cmd_prefix = sim
            .cmds
            .log
            .iter()
            .take_while(|c| c.tick < sim.tick)
            .count();
        assert_eq!(sim.history.cmd_prefix_len, exp_cmd_prefix);
        assert!(
            sim.cmds.log[..exp_cmd_prefix]
                .iter()
                .all(|c| c.tick < sim.tick)
        );
        assert!(
            sim.cmds.log[exp_cmd_prefix..]
                .iter()
                .all(|c| c.tick == sim.tick)
        );

        // Verify `input_hasher` and EVERY stride checkpoint value against brute force.
        assert_eq!(
            sim.history.input_hasher,
            brute_force_input_hasher(sim.seed, sim.tick_hz, &sim.log[..exp_input_prefix])
        );
        assert_eq!(
            sim.history.input_checkpoints.len(),
            sim.history.input_prefix_len / INPUT_DIGEST_CHECKPOINT_STRIDE + 1
        );
        for (k, &ckpt) in sim.history.input_checkpoints.iter().enumerate() {
            let end = k * INPUT_DIGEST_CHECKPOINT_STRIDE;
            assert_eq!(
                ckpt,
                brute_force_input_hasher(sim.seed, sim.tick_hz, &sim.log[..end]),
                "checkpoint {k} (end={end}) drifted from brute force"
            );
        }

        // Verify `full_cache` (when present) before snapshot mutates it.
        if let Some((cached_cmds, cached_h)) = sim.history.full_cache.get() {
            assert!(cached_cmds <= exp_cmd_prefix);
            let mut exp_h = sim.history.input_hasher;
            for c in &sim.cmds.log[..cached_cmds] {
                hash_command_event(&mut exp_h, c);
            }
            assert_eq!(
                cached_h, exp_h,
                "full_cache drifted at cached_cmds={cached_cmds}"
            );
        }

        let snap = sim.try_snapshot().unwrap();
        assert_eq!(
            snap_history_digest(&snap),
            brute_force_history_digest_before(sim, sim.tick)
        );
    }

    fn cfg_seed(seed: u64) -> Config {
        Config {
            seed,
            ..Config::default()
        }
    }

    fn cmd_name(label: &str) -> crate::core_types::Name {
        crate::core_types::Name {
            name: label.to_string(),
        }
    }

    crate::reflect! {
        pub struct TailPing {
            pub seq: u32,
        }
    }

    fn test_app() -> App {
        let mut app = App::new();
        app.tick_hz = 60;
        app.action_delta("look_x", "")
            .action_delta("look_y", "")
            .action("fire", "");
        app.command::<crate::core_types::Name>("");
        app.command::<crate::core_types::Transform>("");
        app.event::<TailPing>();
        app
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

    #[test]
    fn issue_350_incremental_history_digest_visit_bounds_and_lifecycle_oracle() {
        let app = test_app();
        let mut sim = app.build(&cfg_seed(7)).unwrap();

        // 1. Tick 0 with pending inputs (including duplicates & -0.0) and pending commands.
        sim.input_add("look_x", -0.0).unwrap();
        sim.input_add("look_x", 0.25).unwrap();
        sim.input("fire", 1.0).unwrap();
        sim.command(cmd_name("alpha")).unwrap();
        sim.command(cmd_name("beta")).unwrap();
        let snap_t0 = sim.try_snapshot().unwrap();
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 3,
            }
        );
        assert_history_invariants(&sim);

        // 2. Populate past many checkpoint strides (5,100 ticks x 2 inputs = 10,200 inputs).
        let mut snap_mid = None;
        let mut snap_mid_with_pending = None;
        for step in 0..5_100u64 {
            if step == 1 {
                sim.input("fire", 0.0).unwrap();
            }
            sim.input_add("look_x", 0.1).unwrap();
            sim.input_add("look_y", -0.1).unwrap();
            sim.step().unwrap();
            if step == 4_000 {
                let s1 = sim.try_snapshot().unwrap();
                sim.input("fire", 1.0).unwrap();
                sim.input_add("look_x", 0.5).unwrap();
                sim.command(cmd_name("gamma")).unwrap();
                let s2 = sim.try_snapshot().unwrap();
                assert_eq!(sim.history.last_visits().prefix_inputs, 0);
                assert_eq!(sim.history.last_visits().prefix_cmds, 0);
                assert_eq!(sim.history.last_visits().current_inputs, 2);
                snap_mid = Some((sim.tick(), s1, sim.hash().unwrap()));
                snap_mid_with_pending = Some((sim.tick(), s2, sim.hash().unwrap()));
            }
        }
        assert!(sim.input_log().len() > 10_000);
        assert_history_invariants(&sim);

        // 3. Same-tick save & same-tick restore at >10k events must visit ZERO prefix entries!
        let snap_top_1 = sim.try_snapshot().unwrap();
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        let snap_top_2 = sim.try_snapshot().unwrap();
        assert_eq!(snap_top_1, snap_top_2);
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        sim.restore(&snap_top_1).unwrap();
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        assert_eq!(sim.input_log().len(), sim.history.input_prefix_len);
        assert!(sim.input_log().len() > 10_000);

        // 4. Advance by 1 tick with new inputs while 3 prior commands exist:
        //    0 prefix inputs scanned; `SCRSNAP2` re-folds the 3 commands once (`O(C)`), then
        //    repeat saves and same-tick restores hit `full_cache` in `O(1)` (`(0, 0, 0)`).
        sim.input_add("look_x", 0.3).unwrap();
        sim.input_add("look_y", -0.3).unwrap();
        sim.step().unwrap();
        let snap_after_step = sim.try_snapshot().unwrap();
        assert_eq!(sim.history.last_visits().prefix_inputs, 0);
        assert_eq!(sim.history.last_visits().prefix_cmds, 3);
        let _ = sim.try_snapshot().unwrap();
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        sim.restore(&snap_after_step).unwrap();
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );

        // 5. Pure input-only simulation (matching Issue #350's exact repro): advance + save visits
        //    (0, 0, 0) even on the very first save after stepping!
        let mut pure = app.build(&cfg_seed(9)).unwrap();
        for _ in 0..3_000 {
            pure.input_add("look_x", 0.1).unwrap();
            pure.input_add("look_y", -0.1).unwrap();
            pure.step().unwrap();
        }
        let pure_snap = pure.try_snapshot().unwrap();
        assert_eq!(
            pure.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        pure.restore(&pure_snap).unwrap();
        assert_eq!(
            pure.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        assert_eq!(pure.input_log().len(), 6_000);
        assert_history_invariants(&pure);

        // 6. Rewind across checkpoint stride boundaries: visited prefix inputs strictly < STRIDE,
        //    exact two-snapshot same-tick restore, and diverging input after rewind!
        let (mid_tick, mid_s1, _mid_h1) = snap_mid.unwrap();
        let (mid_tick2, mid_s2, mid_h2) = snap_mid_with_pending.unwrap();
        assert_eq!(mid_tick, mid_tick2);
        sim.restore(&mid_s2).unwrap();
        assert!(sim.history.last_visits().prefix_inputs < INPUT_DIGEST_CHECKPOINT_STRIDE);
        assert_eq!(sim.tick(), mid_tick);
        assert_eq!(sim.hash().unwrap(), mid_h2);
        assert_eq!(sim.command_log().len(), 3);
        assert_eq!(sim.command_log()[2].name, "name");
        assert_eq!(sim.command_log()[2].data, json!({ "name": "gamma" }));
        assert_eq!(sim.edges.get("fire"), Some(&(1, 0)));
        assert_history_invariants(&sim);

        // Restore the OTHER snapshot taken at the exact same tick (before pending input/edge/cmd).
        sim.restore(&mid_s1).unwrap();
        assert_eq!(
            sim.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        assert!(sim.edges.is_empty());
        assert_eq!(sim.command_log().len(), 2);
        assert_history_invariants(&sim);

        // Advance with a DIVERGING input at `mid_tick`, then attempt a same-seed diverging
        // forward-seek to old post-mid snapshot `snap_top_1`: DIFFERENT pre-`tick` history -> MUST clear logs!
        let saved_prefix_before_diverge = sim.input_log().len();
        sim.input_add("look_x", 9.0).unwrap();
        sim.step().unwrap();
        assert_eq!(sim.input_log().len(), saved_prefix_before_diverge + 1);
        sim.restore(&snap_top_1).unwrap();
        assert!(
            sim.input_log().is_empty(),
            "same-seed diverging timeline restore must clear stale input log"
        );
        assert!(
            sim.command_log().is_empty(),
            "same-seed diverging timeline restore must clear stale command log"
        );
        assert_history_invariants(&sim);

        // 7. Rewind to stride boundary snapshots (255/256/257/511/512/513) PLUS shrink-then-regrow
        //    back past 512 and rewind again to 513.
        let mut stride_sim = app.build(&cfg_seed(42)).unwrap();
        let mut boundary_snaps = Vec::new();
        for i in 0..600usize {
            stride_sim.input_add("look_x", (i as f32) * 0.01).unwrap();
            stride_sim.step().unwrap();
            if matches!(
                stride_sim.input_log().len(),
                255 | 256 | 257 | 511 | 512 | 513
            ) {
                boundary_snaps.push((
                    stride_sim.input_log().len(),
                    stride_sim.try_snapshot().unwrap(),
                ));
            }
        }
        assert_eq!(boundary_snaps.len(), 6);
        for (expected_len, snap) in boundary_snaps.iter().rev() {
            stride_sim.restore(snap).unwrap();
            assert_eq!(stride_sim.input_log().len(), *expected_len);
            assert_eq!(
                stride_sim.history.last_visits().prefix_inputs,
                expected_len % INPUT_DIGEST_CHECKPOINT_STRIDE
            );
            assert_history_invariants(&stride_sim);
        }
        // Regrow from 255 past 512 using the same inputs, then rewind to 513 again.
        assert_eq!(stride_sim.input_log().len(), 255);
        for i in 255..600usize {
            stride_sim.input_add("look_x", (i as f32) * 0.01).unwrap();
            stride_sim.step().unwrap();
        }
        assert_eq!(stride_sim.history.input_checkpoints.len(), 3);
        let (len_513, ref snap_513) = boundary_snaps[5];
        assert_eq!(len_513, 513);
        stride_sim.restore(snap_513).unwrap();
        assert_eq!(stride_sim.input_log().len(), 513);
        assert_eq!(stride_sim.history.last_visits().prefix_inputs, 1);
        assert_history_invariants(&stride_sim);

        // 8. Cross-seed restore short-circuits digest computation completely (0 visits) and clears logs.
        //    Prime `other_seed` with a pending input + command + snapshot so `last_visits` is non-zero
        //    and restoring `mid_s2` (`tick == 4001 > 600`, seed 7) would have visited pending entries
        //    if the `self.seed == seed` guard were absent.
        let mut other_seed = app.build(&cfg_seed(999)).unwrap();
        for _ in 0..600 {
            other_seed.input_add("look_x", 0.2).unwrap();
            other_seed.step().unwrap();
        }
        other_seed.input_add("look_y", 0.4).unwrap();
        other_seed.command(cmd_name("other_pending")).unwrap();
        let _ = other_seed.try_snapshot().unwrap();
        assert_eq!(other_seed.history.last_visits().current_inputs, 1);
        other_seed.restore(&mid_s2).unwrap();
        assert_eq!(
            other_seed.history.last_visits(),
            HistoryVisits {
                prefix_inputs: 0,
                prefix_cmds: 0,
                current_inputs: 0,
            }
        );
        assert_eq!(other_seed.seed(), 7);
        assert_eq!(other_seed.tick(), mid_tick);
        assert_eq!(other_seed.input_log().len(), 2);
        assert_eq!(other_seed.command_log().len(), 1);
        assert_history_invariants(&other_seed);
        // Also verify cross-seed restore back to tick 0 (`snap_t0`).
        let mut other_seed_t0 = app.build(&cfg_seed(999)).unwrap();
        other_seed_t0.input_add("look_x", 0.2).unwrap();
        let _ = other_seed_t0.try_snapshot().unwrap();
        assert_eq!(other_seed_t0.history.last_visits().current_inputs, 1);
        other_seed_t0.restore(&snap_t0).unwrap();
        assert_eq!(
            other_seed_t0.history.last_visits(),
            HistoryVisits::default()
        );
        assert_eq!(other_seed_t0.seed(), 7);
        assert_eq!(other_seed_t0.tick(), 0);
        assert_eq!(other_seed_t0.input_log().len(), 3);
        assert_eq!(other_seed_t0.command_log().len(), 2);
        assert_history_invariants(&other_seed_t0);

        // 9. Forward-seek (`tick > self.tick`) with pending inputs BOTH crossing a checkpoint stride
        //    boundary (255 -> 257, then advancing & rewinding to consume `input_checkpoints[1]`) AND
        //    not crossing a stride boundary (257 -> 259, reusing `q.input_hasher` directly), plus
        //    command-only advance/rewind and diverging forward-seek.
        let mut fwd = app.build(&cfg_seed(77)).unwrap();
        for _ in 0..255 {
            fwd.input_add("look_x", 0.125).unwrap();
            fwd.step().unwrap();
        }
        assert_eq!(fwd.history.input_prefix_len, 255);
        assert_eq!(fwd.history.input_checkpoints.len(), 1);
        // Queue 2 pending inputs + 1 command at tick 255 so stepping crosses the 256 stride!
        fwd.input_add("look_y", -0.5).unwrap();
        fwd.input_add("look_x", 0.25).unwrap();
        fwd.command(cmd_name("fwd_cmd")).unwrap();
        let snap_255_pending = fwd.try_snapshot().unwrap();
        fwd.step().unwrap();
        let snap_256 = fwd.try_snapshot().unwrap();
        // Now at tick 256: add a command-only tick (no new inputs) to test zero-input advance/rewind.
        fwd.command(cmd_name("cmd_only")).unwrap();
        fwd.step().unwrap();
        let snap_257 = fwd.try_snapshot().unwrap();
        assert_eq!(fwd.history.last_visits().prefix_inputs, 0);
        assert_history_invariants(&fwd);

        // Rewind to tick 255 (with 2 pending inputs + 1 pending command), then forward-seek to snap_256!
        fwd.restore(&snap_255_pending).unwrap();
        assert_eq!(fwd.tick(), 255);
        assert_eq!(fwd.history.input_prefix_len, 255);
        assert_eq!(fwd.history.input_checkpoints.len(), 1);
        assert_eq!(fwd.input_log().len(), 257);
        assert_eq!(fwd.command_log().len(), 1);
        // Matching same-timeline forward-seek absorbs pending entries AND pushes `input_checkpoints[1]`!
        fwd.restore(&snap_256).unwrap();
        assert_eq!(fwd.tick(), 256);
        assert_eq!(fwd.history.input_prefix_len, 257);
        assert_eq!(fwd.history.input_checkpoints.len(), 2);
        assert_eq!(fwd.input_log().len(), 257);
        assert_eq!(fwd.command_log().len(), 1);
        assert_eq!(fwd.history.last_visits().prefix_inputs, 2);
        assert_history_invariants(&fwd);

        // Non-stride-crossing forward-seek (`257 -> 259`, both `ckpt == 1`): exercises the
        // `new_ckpt == old_ckpt` branch of `commit_same_timeline` (`self.input_hasher = input_hasher`)
        // and verifies a follow-up same-tick restore still matches `same_timeline` with `(0, 0, 0)`.
        fwd.input_add("look_x", 0.35).unwrap();
        fwd.input_add("look_y", -0.15).unwrap();
        fwd.command(cmd_name("nc_cmd")).unwrap();
        let snap_256_nc_pend = fwd.try_snapshot().unwrap();
        fwd.step().unwrap();
        let snap_257_nc = fwd.try_snapshot().unwrap();
        fwd.restore(&snap_256_nc_pend).unwrap();
        assert_eq!(fwd.tick(), 256);
        assert_eq!(fwd.history.input_prefix_len, 257);
        assert_eq!(fwd.input_log().len(), 259);
        fwd.restore(&snap_257_nc).unwrap();
        assert_eq!(fwd.tick(), 257);
        assert_eq!(fwd.history.input_prefix_len, 259);
        assert_eq!(fwd.history.input_checkpoints.len(), 2);
        assert_eq!(fwd.input_log().len(), 259);
        assert_eq!(fwd.command_log().len(), 2);
        assert_eq!(fwd.history.last_visits().prefix_inputs, 2);
        assert_history_invariants(&fwd);
        // Prime `last_visits` non-zero, then same-tick restore `snap_257_nc`: proves `input_hasher`
        // was updated (not stale) so `same_timeline` still succeeds and writes `(0, 0, 0)`.
        fwd.history.last_visits.set(HistoryVisits {
            prefix_inputs: 9,
            prefix_cmds: 9,
            current_inputs: 9,
        });
        fwd.restore(&snap_257_nc).unwrap();
        assert_eq!(fwd.history.last_visits(), HistoryVisits::default());
        assert_eq!(fwd.input_log().len(), 259);
        assert_eq!(fwd.command_log().len(), 2);
        assert_history_invariants(&fwd);

        // Rewind from `259` back to `snap_256` (`257`): MUST consume `input_checkpoints[1]`
        // (populated above by `commit_same_timeline`) with exact `prefix_inputs == 1`!
        fwd.restore(&snap_256).unwrap();
        assert_eq!(fwd.tick(), 256);
        assert_eq!(fwd.input_log().len(), 257);
        assert_eq!(fwd.history.last_visits().prefix_inputs, 1);
        assert_history_invariants(&fwd);

        // Command-only advance (no new inputs) + rewind back to 256 keeps input visits at 0
        // and exercises `cached_cmds (2) > cmd_prefix (1)` fallback (`prefix_cmds == 1`).
        fwd.command(cmd_name("cmd_only")).unwrap();
        fwd.step().unwrap();
        let _ = fwd.try_snapshot().unwrap();
        assert_eq!(fwd.history.last_visits().prefix_inputs, 0);
        assert_eq!(fwd.history.last_visits().prefix_cmds, 1);
        fwd.restore(&snap_256).unwrap();
        assert_eq!(fwd.history.last_visits().prefix_inputs, 0);
        assert_eq!(fwd.history.last_visits().prefix_cmds, 1);
        assert_eq!(fwd.command_log().len(), 1);
        assert_history_invariants(&fwd);

        // Diverging forward-seek from 256 -> 257 (missing `cmd_only` at tick 256) hits `full_cache`
        // with zero visits and clears logs on mismatch (primed non-zero first to stay non-vacuous).
        fwd.history.last_visits.set(HistoryVisits {
            prefix_inputs: 9,
            prefix_cmds: 9,
            current_inputs: 9,
        });
        fwd.restore(&snap_257).unwrap();
        assert_eq!(fwd.history.last_visits(), HistoryVisits::default());
        assert!(fwd.input_log().is_empty());
        assert!(fwd.command_log().is_empty());
        assert_history_invariants(&fwd);
    }

    #[test]
    fn issue_350_history_digest_edge_matrix() {
        let app = test_app();

        // 1. Same-seed diverging rewind (`tick < self.tick`) & same-seed same-tick diverging
        //    restore (`tick == self.tick`) must both clear logs and reset checkpoints/cache.
        let mut a = app.build(&cfg_seed(11)).unwrap();
        let mut b = app.build(&cfg_seed(11)).unwrap();
        for _ in 0..300 {
            a.input_add("look_x", 0.1).unwrap();
            a.step().unwrap();
            b.input_add("look_x", 0.1).unwrap();
            b.step().unwrap();
        }
        a.command(cmd_name("a_only")).unwrap();
        a.step().unwrap();
        let snap_a_301 = a.try_snapshot().unwrap();
        // Advance `a` past 301 so `b` can snapshot at 301 with different history, then `a` rewinds to `b`'s 301.
        a.input_add("look_x", 0.2).unwrap();
        a.step().unwrap();
        b.command(cmd_name("b_only")).unwrap();
        b.step().unwrap();
        let snap_b_301 = b.try_snapshot().unwrap();
        // 1a. Same-seed diverging REWIND (`snap_b_301` tick 301 onto `a` at tick 302).
        a.restore(&snap_b_301).unwrap();
        assert_eq!(a.tick(), 301);
        assert!(a.input_log().is_empty());
        assert!(a.command_log().is_empty());
        assert_eq!(a.history.input_checkpoints.len(), 1);
        assert_eq!(a.history.cmd_prefix_len, 0);
        assert_eq!(
            a.history.full_cache.get(),
            Some((0, base_history_hasher(11, 60)))
        );
        assert_history_invariants(&a);
        // 1b. Same-seed SAME-TICK diverging restore (`snap_a_301` tick 301 onto `b` at tick 301).
        b.restore(&snap_a_301).unwrap();
        assert_eq!(b.tick(), 301);
        assert!(b.input_log().is_empty());
        assert!(b.command_log().is_empty());
        assert_eq!(b.history.input_checkpoints.len(), 1);
        assert_eq!(b.history.cmd_prefix_len, 0);
        assert_eq!(
            b.history.full_cache.get(),
            Some((0, base_history_hasher(11, 60)))
        );
        assert_history_invariants(&b);

        // 2. Scripted inputs & scripted commands across rewind, forward-seek, and `tick_once`
        //    error rollback (exercising `partition_point` on `script` / `cmds.script` and
        //    `input_mark`/`cmd_mark` rollback in `tick_once`).
        let mut scripted_cfg = cfg_seed(22);
        scripted_cfg.inputs = vec![
            InputEvent {
                tick: 5,
                action: "look_x".into(),
                value: 2.0,
            },
            InputEvent {
                tick: 2,
                action: "look_x".into(),
                value: 1.0,
            },
            InputEvent {
                tick: 5,
                action: "look_y".into(),
                value: -1.0,
            },
        ];
        scripted_cfg.commands = vec![
            Command {
                tick: 5,
                from: 0,
                name: "name".into(),
                data: json!({ "name": "s5" }),
            },
            Command {
                tick: 2,
                from: 0,
                name: "name".into(),
                data: json!({ "name": "s2" }),
            },
        ];
        let mut sc = app.build(&scripted_cfg).unwrap();
        let snap_sc_0 = sc.try_snapshot().unwrap();
        sc.steps(3).unwrap(); // applies tick 2 scripted input & command
        assert_eq!(sc.applied, 1);
        assert_eq!(sc.cmds.mark().2, 1);
        let snap_sc_3 = sc.try_snapshot().unwrap();
        sc.steps(3).unwrap(); // tick 3..=5 -> applies tick 5 scripted inputs (2) & command (1)
        assert_eq!(sc.tick(), 6);
        assert_eq!(sc.applied, 3);
        assert_eq!(sc.cmds.mark().2, 2);
        let snap_sc_6 = sc.try_snapshot().unwrap();
        // Rewind to tick 3 resets both script cursors via `partition_point` to 1.
        sc.restore(&snap_sc_3).unwrap();
        assert_eq!(sc.applied, 1);
        assert_eq!(sc.cmds.mark().2, 1);
        assert_history_invariants(&sc);
        // Step to tick 5 (right before tick-5 scripted inputs/commands), trigger a `tick_once`
        // failure so `input_mark` AND `cmd_mark` rollback both fire cleanly!
        sc.steps(2).unwrap();
        assert_eq!(sc.tick(), 5);
        assert_eq!(sc.applied, 1);
        assert_eq!(sc.cmds.mark().2, 1);
        sc.world.resource_mut::<Time>().scale = -1.0;
        assert!(sc.step().is_err());
        assert_eq!(sc.tick(), 5);
        assert_eq!(sc.applied, 1);
        assert_eq!(sc.cmds.mark().2, 1);
        assert_eq!(sc.input_log().len(), 1);
        assert_eq!(sc.command_log().len(), 1);
        assert_history_invariants(&sc);
        // Recover time scale, finish tick 5 cleanly, and verify exact hash parity with `snap_sc_6`.
        sc.world.resource_mut::<Time>().scale = 1.0;
        sc.step().unwrap();
        assert_eq!(sc.try_snapshot().unwrap(), snap_sc_6);
        // Rewind to tick 0 (`partition_point` -> 0), then forward-seek back to tick 3 (`partition_point` -> 1).
        sc.restore(&snap_sc_0).unwrap();
        assert_eq!(sc.applied, 0);
        assert_eq!(sc.cmds.mark().2, 0);
        sc.restore(&snap_sc_3).unwrap();
        assert_eq!(sc.applied, 1);
        assert_eq!(sc.cmds.mark().2, 1);

        // 3. `query_history_digest_before` subtle branches:
        //    (a) `tick > self.tick` with `input_prefix == input_prefix_len` and pending command,
        //        both with `full_cache == Some` and `full_cache == None`.
        //    (b) `tick < self.tick` with `input_prefix == input_prefix_len` and `cached_cmds <= cmd_prefix`.
        //    (c) Rewind to `tick == 0` when `input_prefix_len > 256 && cmd_prefix_len > 0`.
        let mut br = app.build(&cfg_seed(33)).unwrap();
        let snap_br_0 = br.try_snapshot().unwrap();
        for _ in 0..260 {
            br.input_add("look_x", 0.5).unwrap();
            br.step().unwrap();
        }
        br.command(cmd_name("c0")).unwrap();
        br.step().unwrap();
        let _ = br.try_snapshot().unwrap(); // populates full_cache = Some((1, _))
        // Queue pending command at 261 (no new inputs) -> snapshot -> step to 262.
        br.command(cmd_name("c1")).unwrap();
        let snap_br_261_pend = br.try_snapshot().unwrap();
        br.step().unwrap();
        let snap_br_262 = br.try_snapshot().unwrap();
        // Rewind to 261 with pending c1; `full_cache == Some((1, _))`, `cmd_prefix == 2` on forward-seek to 262!
        br.restore(&snap_br_261_pend).unwrap();
        assert_eq!(br.history.full_cache.get().map(|(n, _)| n), Some(1));
        br.restore(&snap_br_262).unwrap();
        assert_eq!(br.history.last_visits().prefix_inputs, 0);
        assert_eq!(br.history.last_visits().prefix_cmds, 1);
        assert_history_invariants(&br);
        // Same forward-seek (`input_prefix == input_prefix_len`) when `full_cache == None`:
        br.restore(&snap_br_261_pend).unwrap();
        br.history.full_cache.set(None);
        br.restore(&snap_br_262).unwrap();
        assert_eq!(br.history.last_visits().prefix_inputs, 0);
        assert_eq!(br.history.last_visits().prefix_cmds, 2);
        assert_history_invariants(&br);
        // Now at tick 262 with `cmd_prefix_len == 2`; step a command-only tick (262 -> 263) without
        // snapshotting so `full_cache` stays `Some((2, _))` while `cmd_prefix_len == 3`, then rewind
        // to `snap_br_262` (`cmd_prefix == 2 == cached_cmds <= cmd_prefix`) -> ZERO visits!
        br.command(cmd_name("c2")).unwrap();
        br.step().unwrap();
        assert_eq!(br.history.full_cache.get().map(|(n, _)| n), Some(2));
        br.restore(&snap_br_262).unwrap();
        assert_eq!(br.history.last_visits(), HistoryVisits::default());
        assert_history_invariants(&br);
        // Rewind all the way to tick 0 (`input_prefix_len > 256 && cmd_prefix_len > 0`), priming
        // `last_visits` non-zero first so asserting `(0, 0, 0)` is non-vacuous.
        br.history.last_visits.set(HistoryVisits {
            prefix_inputs: 9,
            prefix_cmds: 9,
            current_inputs: 9,
        });
        br.restore(&snap_br_0).unwrap();
        assert_eq!(br.history.last_visits(), HistoryVisits::default());
        assert!(br.input_log().is_empty());
        assert!(br.command_log().is_empty());
        assert_history_invariants(&br);

        // 4. `SCRSNPT2` (tailed snapshot with live `EventCursor`) save, rewind, forward-seek, and
        //    same-seed corrupt-tail, truncated-`SCRSNAP2`-state, and schema-mismatch atomic failure isolation.
        let mut tailed = app.build(&cfg_seed(44)).unwrap();
        let _cursor = tailed
            .world
            .event_cursor::<TailPing>(crate::Tail::Seconds(5.0), 0, 0.0, 60, 0)
            .unwrap();
        for _ in 0..260 {
            tailed.input_add("look_x", 0.25).unwrap();
            tailed.step().unwrap();
        }
        tailed.command(cmd_name("tail_cmd")).unwrap();
        let snap_tail_260 = tailed.try_snapshot().unwrap();
        assert!(snap_tail_260.starts_with(WITH_TAIL.as_slice()));
        assert_history_invariants(&tailed);
        tailed.step().unwrap();
        let snap_tail_261 = tailed.try_snapshot().unwrap();
        assert!(snap_tail_261.starts_with(WITH_TAIL.as_slice()));
        // Rewind + forward-seek on `SCRSNPT2`:
        tailed.restore(&snap_tail_260).unwrap();
        assert_eq!(tailed.tick(), 260);
        assert_eq!(tailed.command_log().len(), 1);
        assert_history_invariants(&tailed);
        tailed.restore(&snap_tail_261).unwrap();
        assert_eq!(tailed.tick(), 261);
        assert_eq!(tailed.input_log().len(), 260);
        assert_eq!(tailed.command_log().len(), 1);
        assert_history_invariants(&tailed);
        // Same-seed corrupt `SCRSNPT2` tail (trailing byte & truncated tail), truncated inner
        // `SCRSNAP2` state, and flipped trailing schema hash must fail atomically leaving
        // `history` (`input_prefix_len`, `cmd_prefix_len`, `input_checkpoints`, `full_cache`) & logs intact.
        let before_state = (
            tailed.input_log().len(),
            tailed.command_log().len(),
            tailed.history.input_prefix_len,
            tailed.history.cmd_prefix_len,
            tailed.history.input_checkpoints.len(),
            tailed.history.full_cache.get(),
        );
        let mut bad_tail = snap_tail_261.clone();
        bad_tail.push(0xFF);
        assert!(tailed.restore(&bad_tail).is_err());
        let bad_tail_trunc = &snap_tail_261[..snap_tail_261.len() - 4];
        assert!(tailed.restore(bad_tail_trunc).is_err());
        let plain_state = tailed.try_state_bytes().unwrap();
        assert!(
            tailed
                .restore(&plain_state[..plain_state.len() - 4])
                .is_err()
        );
        let mut bad_schema = plain_state;
        let last = bad_schema.len() - 1;
        bad_schema[last] ^= 0x01;
        assert!(tailed.restore(&bad_schema).is_err());
        assert_eq!(
            (
                tailed.input_log().len(),
                tailed.command_log().len(),
                tailed.history.input_prefix_len,
                tailed.history.cmd_prefix_len,
                tailed.history.input_checkpoints.len(),
                tailed.history.full_cache.get(),
            ),
            before_state
        );
        assert_history_invariants(&tailed);

        // 5. Canonical `-0.0` vs `+0.0` parity for BOTH raw `InputEvent` and float-bearing command.
        let mut h_neg = base_history_hasher(1, 60);
        let mut h_pos = base_history_hasher(1, 60);
        hash_input_event(
            &mut h_neg,
            &InputEvent {
                tick: 0,
                action: "look_x".into(),
                value: -0.0_f32,
            },
        );
        hash_input_event(
            &mut h_pos,
            &InputEvent {
                tick: 0,
                action: "look_x".into(),
                value: 0.0_f32,
            },
        );
        assert_eq!(h_neg.finish(), h_pos.finish());

        let mut nz_neg = app.build(&cfg_seed(55)).unwrap();
        let mut nz_pos = app.build(&cfg_seed(55)).unwrap();
        nz_neg
            .command(crate::core_types::Transform::from_translation(
                scrim_math::glam::Vec3::new(-0.0, 0.0, -0.0),
            ))
            .unwrap();
        nz_pos
            .command(crate::core_types::Transform::from_translation(
                scrim_math::glam::Vec3::new(0.0, 0.0, 0.0),
            ))
            .unwrap();
        nz_neg.step().unwrap();
        nz_pos.step().unwrap();
        assert_eq!(
            snap_history_digest(&nz_neg.try_snapshot().unwrap()),
            snap_history_digest(&nz_pos.try_snapshot().unwrap())
        );

        // 6. Full `u64::MAX` saturation lifecycle: input + command at `u64::MAX - 1`, step to
        //    `u64::MAX`, input + command at `u64::MAX`, step (saturated), same-tick restore at
        //    `u64::MAX`, and rewind back to `u64::MAX - 1`.
        let mut sat = app.build(&cfg_seed(123)).unwrap();
        sat.tick = u64::MAX - 1;
        sat.input_add("look_x", 1.0).unwrap();
        sat.command(cmd_name("at_max_minus_1")).unwrap();
        let snap_max_m1 = sat.try_snapshot().unwrap();
        sat.step().unwrap();
        assert_eq!(sat.tick(), u64::MAX);
        assert_eq!(sat.history.input_prefix_len, 1);
        assert_eq!(sat.history.cmd_prefix_len, 1);
        assert_history_invariants(&sat);

        sat.input_add("look_x", 2.0).unwrap();
        sat.command(cmd_name("at_max")).unwrap();
        sat.step().unwrap();
        assert_eq!(sat.tick(), u64::MAX);
        assert_eq!(sat.history.input_prefix_len, 1);
        assert_eq!(sat.history.cmd_prefix_len, 1);
        assert_eq!(sat.input_log().len(), 2);
        assert_eq!(sat.command_log().len(), 2);
        let snap_max = sat.try_snapshot().unwrap();
        assert_history_invariants(&sat);

        // Same-tick restore at `u64::MAX` (preserves prefix len = 1 and restores current-tick entries).
        sat.input_add("look_y", 3.0).unwrap();
        sat.restore(&snap_max).unwrap();
        assert_eq!(sat.tick(), u64::MAX);
        assert_eq!(sat.history.input_prefix_len, 1);
        assert_eq!(sat.history.cmd_prefix_len, 1);
        assert_eq!(sat.input_log().len(), 2);
        assert_eq!(sat.command_log().len(), 1); // `at_max` was consumed by `step()` queue clear before snap_max
        assert_history_invariants(&sat);

        // Rewind from `u64::MAX` back to `u64::MAX - 1`.
        sat.restore(&snap_max_m1).unwrap();
        assert_eq!(sat.tick(), u64::MAX - 1);
        assert_eq!(sat.history.input_prefix_len, 0);
        assert_eq!(sat.history.cmd_prefix_len, 0);
        assert_eq!(sat.input_log().len(), 1);
        assert_eq!(sat.command_log().len(), 1);
        assert_history_invariants(&sat);
    }
}
