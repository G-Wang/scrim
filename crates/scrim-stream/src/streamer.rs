//! Clean-room deterministic spatial chunk residency engine ([`ChunkStreamer`]) with
//! predictive multi-anchor lookahead, hysteresis load/evict rings, per-tick commit budgets,
//! memory-pressure LRU eviction, and DoS-safe full binary checkpoints (`SSTR`).

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::Vec3;
use scrim_math::hash::Fnv1a64;

use crate::stream_err;
use crate::types::{
    CellId, CellState, MAX_CELL_COORD, MAX_CELL_DECLARED_BYTES, MAX_CELL_PAYLOAD_BYTES,
    MAX_EVICTION_HISTORY, MAX_SNAPSHOT_PAYLOAD_BYTES, MAX_STREAM_COORD, MAX_TRACKED_CELLS,
    StreamConfig, StreamEventKind, canon_f32, canon_f64, canon_vec3, clamp_ring_radius_f64,
    vec3_in_range,
};

const STREAM_MAGIC: [u8; 4] = *b"SSTR";
const STREAM_FORMAT_VERSION: u32 = 1;

/// One spatial anchor sample fed into [`ChunkStreamer::update`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorSample {
    /// World-space anchor position (`m`, XZ drives cell lookup).
    pub pos: Vec3,
    /// World-space anchor velocity (`m/s`, drives predictive lookahead ring).
    pub velocity: Vec3,
    /// Per-anchor multiplier on `visible_radius_m`, `prefetch_radius_m`, and `evict_radius_m` (`[0.1, 4.0]`).
    pub radius_scale: f32,
}

impl AnchorSample {
    /// Constructs an anchor at `pos` moving with `velocity` and unit radius scale.
    #[inline]
    pub const fn new(pos: Vec3, velocity: Vec3) -> Self {
        Self {
            pos,
            velocity,
            radius_scale: 1.0,
        }
    }

    /// Builder setting per-anchor radius scale `[0.1, 4.0]`.
    #[inline]
    pub const fn with_radius_scale(mut self, radius_scale: f32) -> Self {
        self.radius_scale = radius_scale;
        self
    }

    /// Validates finite coordinates, velocity, and radius scale bounds.
    pub fn validate(&self) -> Result<(), Error> {
        if !vec3_in_range(self.pos, -MAX_STREAM_COORD, MAX_STREAM_COORD) {
            return Err(stream_err(format!(
                "AnchorSample.pos={:?} must be finite and in [-{MAX_STREAM_COORD}, {MAX_STREAM_COORD}]",
                self.pos
            )));
        }
        if !vec3_in_range(self.velocity, -1000.0, 1000.0) {
            return Err(stream_err(format!(
                "AnchorSample.velocity={:?} must be finite and in [-1000.0, 1000.0]",
                self.velocity
            )));
        }
        if !self.radius_scale.is_finite() || !(0.1..=4.0).contains(&self.radius_scale) {
            return Err(stream_err(format!(
                "AnchorSample.radius_scale={} must be finite and in [0.1, 4.0]",
                self.radius_scale
            )));
        }
        Ok(())
    }
}

/// Active or loading cell record stored inside [`ChunkStreamer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellEntry {
    /// Grid cell identifier.
    pub cell: CellId,
    /// Current lifecycle state (`Loading` or `Ready`).
    pub state: CellState,
    /// Monotonic generation token distinguishing reloads from stale completions.
    pub generation: u64,
    /// Declared resident memory accounting size (`B`; `0` while `Loading`, `>= payload.len()` when `Ready`).
    pub bytes: u64,
    /// Most recent tick on which this cell was requested, committed, or touched by an anchor ring.
    pub last_used_tick: u64,
    /// Opaque cell payload bytes persisted verbatim in checkpoints and snapshots.
    pub payload: Vec<u8>,
}

/// Deterministic load request emitted when a cell enters `CellState::Loading`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadRequest {
    /// Target grid cell.
    pub cell: CellId,
    /// Generation token that must be echoed back to [`ChunkStreamer::complete_load`].
    pub generation: u64,
    /// Minimum squared XZ distance (`m^2`) to the nearest requesting anchor at request time.
    pub priority_dist_sq: f32,
}

/// Completed load waiting in the deterministic per-tick commit budget queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletedLoad {
    /// Target grid cell.
    pub cell: CellId,
    /// Generation token matching the `Loading` cell.
    pub generation: u64,
    /// Declared accounting size (`B`, `>= payload.len()`).
    pub bytes: u64,
    /// Opaque cell payload bytes.
    pub payload: Vec<u8>,
}

/// Exact causal lifecycle transition emitted during [`ChunkStreamer::update`] with preserved
/// `generation` and `bytes` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamLifecycleRecord {
    /// Transition kind (`Cancelled`, `Evicted`, `Committed`, `LoadRequested`, or `Thrash`).
    pub kind: StreamEventKind,
    /// Target grid cell.
    pub cell: CellId,
    /// Exact generation token of the affected cell entry.
    pub generation: u64,
    /// Exact byte accounting size (`B`) for `Committed` / `Evicted` (`0` for `Cancelled`/`LoadRequested`/`Thrash`).
    pub bytes: u64,
}

/// Complete per-tick summary returned by [`ChunkStreamer::update`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamTickStats {
    /// Monotonic streamer tick index after stepping.
    pub tick: u64,
    /// Total bytes committed to `Ready` on this tick (`B`).
    pub commit_bytes: u64,
    /// Caller-reported commit time (`ms`) for optional standalone benchmarks (`0.0` in deterministic sim).
    pub commit_ms: f64,
    /// Total resident bytes across all `Ready` cells after this tick (`B`).
    pub resident_bytes: u64,
    /// Total `Ready` cells after this tick.
    pub ready_count: usize,
    /// Total `Loading` cells after this tick.
    pub inflight_count: usize,
    /// Total completed loads still queued awaiting future tick commit budgets.
    pub pending_commit_count: usize,
    /// New load requests issued on this tick (nearest-first priority order).
    pub requested_cells: Vec<LoadRequest>,
    /// Cells committed to `Ready` on this tick (commit order).
    pub committed_cells: Vec<CellId>,
    /// Cells evicted on this tick (hysteresis exit + LRU memory pressure).
    pub evicted_cells: Vec<CellId>,
    /// In-flight `Loading` cells cancelled on this tick.
    pub cancelled_cells: Vec<CellId>,
    /// Newly requested cells that had been evicted within `thrash_window_ticks`.
    pub thrashed_cells: Vec<CellId>,
    /// Exact causal stream of per-cell lifecycle records with generation & byte metadata.
    pub lifecycle_events: Vec<StreamLifecycleRecord>,
    /// Visible-ring cells that were not `Ready` at the end of this tick (canonical `CellId` order).
    pub missing_visible_cells: Vec<CellId>,
    /// Closest horizontal distance (`m`) among `missing_visible_cells`, or `None` if zero pop-in.
    pub min_missing_dist_m: Option<f32>,
    /// `true` iff `commit_bytes > config.max_commit_bytes_per_tick`.
    pub hitch_bytes: bool,
    /// `true` iff `resident_bytes > config.max_resident_bytes`.
    pub mem_exceeded: bool,
}

#[derive(Clone, Copy)]
struct AnchorEval {
    pos: Vec3,
    mid: Vec3,
    lookahead: Vec3,
    has_lookahead: bool,
    r_vis_sq: f64,
    r_pref: f64,
    r_pref_sq: f64,
    r_evict_sq: f64,
}

impl AnchorEval {
    #[inline]
    fn min_dist_sq_all_samples(&self, cell: CellId, cell_size_m: f32) -> f64 {
        let mut d = cell.aabb_dist_sq_xz_f64(self.pos, cell_size_m);
        if self.has_lookahead {
            d = dmath::min_f64(d, cell.aabb_dist_sq_xz_f64(self.mid, cell_size_m));
            d = dmath::min_f64(d, cell.aabb_dist_sq_xz_f64(self.lookahead, cell_size_m));
        }
        d
    }

    #[inline]
    fn center_dist_sq(&self, cell: CellId, cell_size_m: f32) -> f64 {
        cell.center_dist_sq_xz_f64(self.pos, cell_size_m)
    }
}

/// Clean-room deterministic spatial chunk residency streamer.
///
/// Replay requires the exact same anchor trajectories and the exact same deterministic
/// [`ChunkStreamer::complete_load`] calls at the exact same ticks. No background threads,
/// OS timers, or ambient I/O exist inside this crate.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkStreamer {
    config: StreamConfig,
    tick: u64,
    next_generation: u64,
    resident_bytes: u64,
    total_payload_bytes: usize,
    cells: BTreeMap<CellId, CellEntry>,
    pending_requests: Vec<LoadRequest>,
    completed_queue: Vec<CompletedLoad>,
    queued_completions: BTreeSet<CellId>,
    last_evicted_tick: BTreeMap<CellId, u64>,
}

impl Default for ChunkStreamer {
    fn default() -> Self {
        Self::new(StreamConfig::default()).expect("default StreamConfig is valid")
    }
}

impl ChunkStreamer {
    /// Creates an empty deterministic [`ChunkStreamer`] enforcing `config`.
    pub fn new(config: StreamConfig) -> Result<Self, Error> {
        config.validate()?;
        Ok(Self {
            config,
            tick: 0,
            next_generation: 1,
            resident_bytes: 0,
            total_payload_bytes: 0,
            cells: BTreeMap::new(),
            pending_requests: Vec::new(),
            completed_queue: Vec::new(),
            queued_completions: BTreeSet::new(),
            last_evicted_tick: BTreeMap::new(),
        })
    }

    /// Returns the active [`StreamConfig`].
    #[inline]
    pub fn config(&self) -> &StreamConfig {
        &self.config
    }

    /// Validates whether `config` can be applied to the current streamer state without mutating it.
    ///
    /// Requires `next_generation + config.max_inflight <= u64::MAX` (matching the `from_bytes`
    /// snapshot invariant). Changing `cell_size_m` while resident/loading cells, queued loads, or
    /// thrash history exist is rejected with `E-STREAM` (call [`ChunkStreamer::drain_all`] first).
    pub fn validate_config_transition(&self, config: &StreamConfig) -> Result<(), Error> {
        config.validate()?;
        if self
            .next_generation
            .checked_add(u64::from(config.max_inflight))
            .is_none()
        {
            return Err(stream_err("ChunkStreamer generation counter exhausted"));
        }
        if (config.cell_size_m - self.config.cell_size_m).abs() > 0.0
            && (!self.cells.is_empty()
                || !self.pending_requests.is_empty()
                || !self.completed_queue.is_empty()
                || !self.last_evicted_tick.is_empty())
        {
            return Err(stream_err(
                "cannot change StreamConfig.cell_size_m while cells, queued loads, or thrash history exist; call drain_all() first",
            ));
        }
        Ok(())
    }

    /// Verifies that one full `update()` tick issuing up to `config.max_inflight` requests will
    /// still preserve the `from_bytes` / `validate_config_transition` invariant
    /// `next_generation + max_inflight <= u64::MAX`.
    pub(crate) fn validate_update_headroom(&self, config: &StreamConfig) -> Result<(), Error> {
        let required = u64::from(config.max_inflight).saturating_mul(2);
        if self.next_generation.checked_add(required).is_none() {
            return Err(stream_err("ChunkStreamer generation counter exhausted"));
        }
        Ok(())
    }

    /// Updates the streamer configuration.
    ///
    /// Changing `cell_size_m` while resident/loading cells, queued loads, or thrash history exist
    /// is rejected with `E-STREAM` (call [`ChunkStreamer::drain_all`] first so spatial cell
    /// coordinates and thrash history stay consistent).
    pub fn set_config(&mut self, config: StreamConfig) -> Result<(), Error> {
        self.validate_config_transition(&config)?;
        self.config = config;
        Ok(())
    }

    /// Current monotonic streamer tick.
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Current total resident bytes across all `Ready` cells (`B`).
    #[inline]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Current total opaque payload bytes stored across resident cells and queued completions (`B`).
    #[inline]
    pub fn total_payload_bytes(&self) -> usize {
        self.total_payload_bytes
    }

    /// Canonical `CellId`-ordered map of all active (`Loading` + `Ready`) cells.
    #[inline]
    pub fn cells(&self) -> &BTreeMap<CellId, CellEntry> {
        &self.cells
    }

    /// Looks up a single cell entry.
    #[inline]
    pub fn cell(&self, id: CellId) -> Option<&CellEntry> {
        self.cells.get(&id)
    }

    /// Returns the lifecycle state of `id` (`CellState::Unloaded` if absent).
    #[inline]
    pub fn cell_state(&self, id: CellId) -> CellState {
        self.cells.get(&id).map_or(CellState::Unloaded, |e| e.state)
    }

    /// Number of currently `Ready` resident cells.
    #[inline]
    pub fn ready_count(&self) -> usize {
        self.cells
            .values()
            .filter(|e| e.state == CellState::Ready)
            .count()
    }

    /// Number of currently in-flight `Loading` cells.
    #[inline]
    pub fn inflight_count(&self) -> usize {
        self.cells
            .values()
            .filter(|e| e.state == CellState::Loading)
            .count()
    }

    /// Number of completed loads queued awaiting per-tick commit budget.
    #[inline]
    pub fn pending_commit_count(&self) -> usize {
        self.completed_queue.len()
    }

    /// Unfulfilled load requests awaiting deterministic [`ChunkStreamer::complete_load`].
    #[inline]
    pub fn pending_requests(&self) -> &[LoadRequest] {
        &self.pending_requests
    }

    /// Drains and returns all currently pending load requests (cells remain `CellState::Loading`
    /// until [`ChunkStreamer::complete_load`] or cancellation).
    pub fn take_pending_requests(&mut self) -> Vec<LoadRequest> {
        std::mem::take(&mut self.pending_requests)
    }

    /// Delivers a deterministic load completion for `(cell, generation)`.
    ///
    /// - Returns `Ok(false)` and drops the payload cleanly if `cell` is no longer `Loading`,
    ///   if `generation` is stale, or if `(cell, generation)` is already queued to commit.
    /// - Returns `Err(E-STREAM)` if `payload.len() > MAX_CELL_PAYLOAD_BYTES`,
    ///   `bytes > MAX_CELL_DECLARED_BYTES`, `bytes < payload.len() as u64`, or adding `payload`
    ///   would exceed [`MAX_SNAPSHOT_PAYLOAD_BYTES`].
    pub fn complete_load(
        &mut self,
        cell: CellId,
        generation: u64,
        bytes: u64,
        payload: Vec<u8>,
    ) -> Result<bool, Error> {
        if payload.len() > MAX_CELL_PAYLOAD_BYTES {
            return Err(stream_err(format!(
                "complete_load({},{}) payload len {} exceeds MAX_CELL_PAYLOAD_BYTES ({MAX_CELL_PAYLOAD_BYTES})",
                cell.x,
                cell.z,
                payload.len()
            )));
        }
        if bytes > MAX_CELL_DECLARED_BYTES {
            return Err(stream_err(format!(
                "complete_load({},{}) declared bytes {bytes} exceeds MAX_CELL_DECLARED_BYTES ({MAX_CELL_DECLARED_BYTES})",
                cell.x, cell.z
            )));
        }
        if bytes < payload.len() as u64 {
            return Err(stream_err(format!(
                "complete_load({},{}) declared bytes {bytes} < payload.len() {}",
                cell.x,
                cell.z,
                payload.len()
            )));
        }
        let Some(entry) = self.cells.get(&cell) else {
            return Ok(false);
        };
        if entry.state != CellState::Loading || entry.generation != generation {
            return Ok(false);
        }
        if self.queued_completions.contains(&cell) {
            return Ok(false);
        }
        let new_total_payload = self
            .total_payload_bytes
            .checked_add(payload.len())
            .ok_or_else(|| stream_err("complete_load cumulative payload size overflow"))?;
        if new_total_payload > MAX_SNAPSHOT_PAYLOAD_BYTES {
            return Err(stream_err(format!(
                "complete_load({},{}) cumulative payload bytes {new_total_payload} exceeds MAX_SNAPSHOT_PAYLOAD_BYTES ({MAX_SNAPSHOT_PAYLOAD_BYTES})",
                cell.x, cell.z
            )));
        }
        if !self.pending_requests.is_empty() {
            self.pending_requests
                .retain(|r| !(r.cell == cell && r.generation == generation));
        }
        self.total_payload_bytes = new_total_payload;
        self.queued_completions.insert(cell);
        self.completed_queue.push(CompletedLoad {
            cell,
            generation,
            bytes,
            payload,
        });
        Ok(true)
    }

    /// Advances one deterministic streaming tick around `anchors`, enforcing predictive prefetch,
    /// hysteresis cancellation/eviction, per-tick commit budgets, LRU memory budgets, and bounded
    /// preemption of lowest-priority non-visible deferred completions when `max_inflight` or
    /// `MAX_TRACKED_CELLS` would otherwise starve newly visible cells.
    ///
    /// Requires `next_generation + 2 * config.max_inflight <= u64::MAX` upfront so issuing up to
    /// `config.max_inflight` new loads still preserves the `from_bytes` / `validate_config_transition`
    /// invariant `next_generation + config.max_inflight <= u64::MAX`.
    pub fn update(
        &mut self,
        anchors: &[AnchorSample],
        dt: f32,
        commit_ms: f64,
    ) -> Result<StreamTickStats, Error> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(stream_err(format!("ChunkStreamer::update invalid dt={dt}")));
        }
        if !commit_ms.is_finite() || commit_ms < 0.0 {
            return Err(stream_err(format!(
                "ChunkStreamer::update invalid commit_ms={commit_ms}"
            )));
        }
        self.config.validate()?;
        self.validate_update_headroom(&self.config)?;

        let cs = self.config.cell_size_m;
        let cs_f64 = cs as f64;
        let lookahead_s = self.config.velocity_lookahead_s as f64;

        // 1. Validate all anchors upfront BEFORE mutating any state.
        let mut evals = Vec::with_capacity(anchors.len());
        for a in anchors {
            a.validate()?;
            let r_vis = clamp_ring_radius_f64(self.config.visible_radius_m, a.radius_scale, cs)?;
            let r_pref = clamp_ring_radius_f64(self.config.prefetch_radius_m, a.radius_scale, cs)?;
            let r_evict = (self.config.evict_radius_m as f64) * (a.radius_scale as f64);

            let pos = canon_vec3(a.pos);
            let vel = canon_vec3(a.velocity);
            let has_lookahead = lookahead_s > 0.0 && (vel.x != 0.0 || vel.z != 0.0);
            let mid = Vec3::new(
                dmath::clamp(
                    (pos.x as f64 + (vel.x as f64) * lookahead_s * 0.5) as f32,
                    -MAX_STREAM_COORD,
                    MAX_STREAM_COORD,
                ),
                pos.y,
                dmath::clamp(
                    (pos.z as f64 + (vel.z as f64) * lookahead_s * 0.5) as f32,
                    -MAX_STREAM_COORD,
                    MAX_STREAM_COORD,
                ),
            );
            let lookahead = Vec3::new(
                dmath::clamp(
                    (pos.x as f64 + (vel.x as f64) * lookahead_s) as f32,
                    -MAX_STREAM_COORD,
                    MAX_STREAM_COORD,
                ),
                pos.y,
                dmath::clamp(
                    (pos.z as f64 + (vel.z as f64) * lookahead_s) as f32,
                    -MAX_STREAM_COORD,
                    MAX_STREAM_COORD,
                ),
            );
            if CellId::from_pos(pos, cs).is_none()
                || (has_lookahead && CellId::from_pos(lookahead, cs).is_none())
            {
                return Err(stream_err(format!(
                    "AnchorSample pos={pos:?} / lookahead={lookahead:?} falls outside valid CellId range"
                )));
            }
            evals.push(AnchorEval {
                pos,
                mid,
                lookahead,
                has_lookahead,
                r_vis_sq: r_vis * r_vis,
                r_pref,
                r_pref_sq: r_pref * r_pref,
                r_evict_sq: r_evict * r_evict,
            });
        }

        // 2. Advance tick and enumerate visible & desired prefetch cell sets across all anchors.
        self.tick = self.tick.saturating_add(1);
        let cur_tick = self.tick;

        // cell -> (min_aabb_dist_sq, min_center_dist_sq)
        let mut desired: BTreeMap<CellId, (f64, f64)> = BTreeMap::new();
        let mut visible: BTreeMap<CellId, f64> = BTreeMap::new();

        for ev in &evals {
            let sample_points = [ev.pos, ev.mid, ev.lookahead];
            let n_samples = if ev.has_lookahead { 3 } else { 1 };
            for (si, &pt) in sample_points[..n_samples].iter().enumerate() {
                // Pad by +/-1 cell around floored bounds so exact-boundary cells on -X/-Z and
                // +X/+Z are enumerated symmetrically and filtered strictly by `d_aabb_sq`.
                let min_x = ((((pt.x as f64 - ev.r_pref) / cs_f64).floor() as i64) - 1)
                    .clamp(-(MAX_CELL_COORD as i64), MAX_CELL_COORD as i64)
                    as i32;
                let max_x = ((((pt.x as f64 + ev.r_pref) / cs_f64).floor() as i64) + 1)
                    .clamp(-(MAX_CELL_COORD as i64), MAX_CELL_COORD as i64)
                    as i32;
                let min_z = ((((pt.z as f64 - ev.r_pref) / cs_f64).floor() as i64) - 1)
                    .clamp(-(MAX_CELL_COORD as i64), MAX_CELL_COORD as i64)
                    as i32;
                let max_z = ((((pt.z as f64 + ev.r_pref) / cs_f64).floor() as i64) + 1)
                    .clamp(-(MAX_CELL_COORD as i64), MAX_CELL_COORD as i64)
                    as i32;

                for cz in min_z..=max_z {
                    for cx in min_x..=max_x {
                        let cid = CellId::new(cx, cz);
                        let d_aabb_sq = cid.aabb_dist_sq_xz_f64(pt, cs);
                        if d_aabb_sq <= ev.r_pref_sq {
                            let d_center_sq = cid.center_dist_sq_xz_f64(pt, cs);
                            desired
                                .entry(cid)
                                .and_modify(|(ba, bc)| {
                                    if d_aabb_sq < *ba || (d_aabb_sq == *ba && d_center_sq < *bc) {
                                        *ba = d_aabb_sq;
                                        *bc = d_center_sq;
                                    }
                                })
                                .or_insert((d_aabb_sq, d_center_sq));
                        }
                        if si == 0 && d_aabb_sq <= ev.r_vis_sq {
                            visible
                                .entry(cid)
                                .and_modify(|b| {
                                    if d_aabb_sq < *b {
                                        *b = d_aabb_sq;
                                    }
                                })
                                .or_insert(d_aabb_sq);
                        }
                    }
                }
            }
        }

        // 3. Cancel in-flight loads and evict ready cells outside ALL anchors' hysteresis `evict_radius_m`.
        let mut evicted_cells: Vec<CellId> = Vec::new();
        let mut cancelled_cells: Vec<CellId> = Vec::new();
        let mut lifecycle_events: Vec<StreamLifecycleRecord> = Vec::new();

        let existing_ids: Vec<CellId> = self.cells.keys().copied().collect();
        for cid in existing_ids {
            let keep = evals
                .iter()
                .any(|ev| ev.min_dist_sq_all_samples(cid, cs) <= ev.r_evict_sq);
            if !keep && let Some(entry) = self.cells.remove(&cid) {
                match entry.state {
                    CellState::Ready => {
                        self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
                        self.total_payload_bytes =
                            self.total_payload_bytes.saturating_sub(entry.payload.len());
                        self.last_evicted_tick.insert(cid, cur_tick);
                        evicted_cells.push(cid);
                        lifecycle_events.push(StreamLifecycleRecord {
                            kind: StreamEventKind::Evicted,
                            cell: cid,
                            generation: entry.generation,
                            bytes: entry.bytes,
                        });
                    }
                    CellState::Loading => {
                        if !self.pending_requests.is_empty() {
                            self.pending_requests.retain(|r| r.cell != cid);
                        }
                        if self.queued_completions.remove(&cid) {
                            let mut kept = Vec::with_capacity(self.completed_queue.len());
                            for item in std::mem::take(&mut self.completed_queue) {
                                if item.cell == cid {
                                    self.total_payload_bytes =
                                        self.total_payload_bytes.saturating_sub(item.payload.len());
                                } else {
                                    kept.push(item);
                                }
                            }
                            self.completed_queue = kept;
                        }
                        cancelled_cells.push(cid);
                        lifecycle_events.push(StreamLifecycleRecord {
                            kind: StreamEventKind::Cancelled,
                            cell: cid,
                            generation: entry.generation,
                            bytes: 0,
                        });
                    }
                    CellState::Unloaded | CellState::Evicted => {}
                }
            }
        }

        // 4. Touch `last_used_tick` on all Ready cells inside desired/visible rings.
        for (&cid, entry) in self.cells.iter_mut() {
            if entry.state == CellState::Ready
                && (visible.contains_key(&cid) || desired.contains_key(&cid))
            {
                entry.last_used_tick = cur_tick;
            }
        }

        // 5. Commit queued completed loads in priority order (visible first, then nearest)
        //    subject to `max_commit_bytes_per_tick` and `max_resident_bytes` LRU pressure.
        let mut candidates: Vec<CompletedLoad> = Vec::new();
        for item in std::mem::take(&mut self.completed_queue) {
            let valid = self
                .cells
                .get(&item.cell)
                .is_some_and(|e| e.state == CellState::Loading && e.generation == item.generation);
            if valid {
                candidates.push(item);
            } else {
                self.total_payload_bytes =
                    self.total_payload_bytes.saturating_sub(item.payload.len());
                self.queued_completions.remove(&item.cell);
            }
        }

        let cell_dists = |cid: CellId| -> (f64, f64) {
            if let Some(&(da, dc)) = desired.get(&cid) {
                (da, dc)
            } else {
                let da = evals
                    .iter()
                    .map(|ev| ev.min_dist_sq_all_samples(cid, cs))
                    .fold(f64::INFINITY, dmath::min_f64);
                let dc = evals
                    .iter()
                    .map(|ev| ev.center_dist_sq(cid, cs))
                    .fold(f64::INFINITY, dmath::min_f64);
                (da, dc)
            }
        };
        let cell_priority = |cid: CellId| -> (bool, f64, f64, CellId) {
            let is_vis = visible.contains_key(&cid);
            let (da, dc) = cell_dists(cid);
            (!is_vis, da, dc, cid)
        };
        // Non-visible priority rank: desired cells beat hysteresis-band cells, then nearest first.
        let non_vis_rank = |cid: CellId| -> (bool, f64, f64, CellId) {
            let (da, dc) = cell_dists(cid);
            (!desired.contains_key(&cid), da, dc, cid)
        };
        let cmp_rank = |a: &(bool, f64, f64, CellId), b: &(bool, f64, f64, CellId)| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        };

        candidates.sort_by(|a, b| cmp_rank(&cell_priority(a.cell), &cell_priority(b.cell)));

        let mut commit_bytes = 0u64;
        let mut committed_cells: Vec<CellId> = Vec::new();
        let mut deferred: Vec<CompletedLoad> = Vec::new();

        for item in candidates {
            if commit_bytes > 0
                && commit_bytes.saturating_add(item.bytes) > self.config.max_commit_bytes_per_tick
            {
                deferred.push(item);
                continue;
            }

            let cand_is_vis = visible.contains_key(&item.cell);
            let cand_rank = non_vis_rank(item.cell);

            // Evict least-recently-used eligible non-visible Ready cells if needed for `max_resident_bytes`.
            // Visible candidates may evict any non-visible Ready cell; non-visible candidates may ONLY
            // evict strictly lower-priority non-visible Ready cells (and defer without evicting if
            // eligible victims cannot free enough bytes).
            if self.resident_bytes.saturating_add(item.bytes) > self.config.max_resident_bytes {
                let mut victims: Vec<(bool, u64, f64, CellId, u64)> = self
                    .cells
                    .iter()
                    .filter(|(cid, e)| {
                        if e.state != CellState::Ready
                            || visible.contains_key(cid)
                            || **cid == item.cell
                        {
                            return false;
                        }
                        if cand_is_vis {
                            true
                        } else {
                            cmp_rank(&non_vis_rank(**cid), &cand_rank).is_gt()
                        }
                    })
                    .map(|(&cid, e)| {
                        let (dist_sq, _) = cell_dists(cid);
                        (
                            !desired.contains_key(&cid),
                            e.last_used_tick,
                            dist_sq,
                            cid,
                            e.bytes,
                        )
                    })
                    .collect();

                // Eviction order: non-desired (hysteresis band) first, then oldest last_used_tick,
                // then FARTHEST from anchor, then smallest CellId.
                victims.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| b.2.total_cmp(&a.2))
                        .then_with(|| a.3.cmp(&b.3))
                });

                if !cand_is_vis {
                    let reclaimable = victims.iter().map(|v| v.4).fold(0u64, u64::saturating_add);
                    if self
                        .resident_bytes
                        .saturating_sub(reclaimable)
                        .saturating_add(item.bytes)
                        > self.config.max_resident_bytes
                    {
                        deferred.push(item);
                        continue;
                    }
                }

                for (_, _, _, v_id, _) in victims {
                    if self.resident_bytes.saturating_add(item.bytes)
                        <= self.config.max_resident_bytes
                    {
                        break;
                    }
                    if let Some(evicted) = self.cells.remove(&v_id) {
                        self.resident_bytes = self.resident_bytes.saturating_sub(evicted.bytes);
                        self.total_payload_bytes = self
                            .total_payload_bytes
                            .saturating_sub(evicted.payload.len());
                        self.last_evicted_tick.insert(v_id, cur_tick);
                        evicted_cells.push(v_id);
                        lifecycle_events.push(StreamLifecycleRecord {
                            kind: StreamEventKind::Evicted,
                            cell: v_id,
                            generation: evicted.generation,
                            bytes: evicted.bytes,
                        });
                    }
                }
            }

            if let Some(entry) = self.cells.get_mut(&item.cell)
                && entry.state == CellState::Loading
                && entry.generation == item.generation
            {
                self.queued_completions.remove(&item.cell);
                // Payload ownership transfers from `completed_queue` into `entry.payload`, so
                // `total_payload_bytes` stays exact.
                entry.state = CellState::Ready;
                entry.bytes = item.bytes;
                entry.last_used_tick = cur_tick;
                entry.payload = item.payload;
                self.resident_bytes = self.resident_bytes.saturating_add(item.bytes);
                commit_bytes = commit_bytes.saturating_add(item.bytes);
                committed_cells.push(item.cell);
                lifecycle_events.push(StreamLifecycleRecord {
                    kind: StreamEventKind::Committed,
                    cell: item.cell,
                    generation: item.generation,
                    bytes: item.bytes,
                });
            }
        }
        self.completed_queue = deferred;

        // 6. Queue new `Loading` requests for desired cells not yet tracked (visible first, nearest first).
        //    When `max_inflight` or `MAX_TRACKED_CELLS` is saturated by deferred completions waiting
        //    in `completed_queue`, newly visible candidates (`!not_vis`) deterministically preempt
        //    the lowest-priority non-visible deferred entries in a single pass (`O(M log M)` sorting
        //    and single post-loop compaction, with `O(M * A)` anchor-distance evaluation for
        //    hysteresis-band entries matching Step 5):
        //    - Preemption order (worst first): hysteresis-band (`!desired`), then farthest from
        //      anchors (squared AABB distance, then squared center distance), then largest `CellId`.
        //    - Non-visible desired candidates (`not_vis`) never preempt deferred entries, preserving
        //      the configured `evict_radius_m > prefetch_radius_m` hysteresis band under boundary jitter.
        //    - Deferred visible entries and unfulfilled in-flight loads are never preempted.
        let mut to_request: Vec<(bool, f64, f64, CellId)> = desired
            .iter()
            .filter(|(cid, _)| !self.cells.contains_key(cid))
            .map(|(&cid, &(da, dc))| (!visible.contains_key(&cid), da, dc, cid))
            .collect();
        to_request.sort_by(cmp_rank);

        let mut inflight_cur = self.inflight_count();
        let max_inflight = self.config.max_inflight as usize;
        let mut requested_cells: Vec<LoadRequest> = Vec::new();
        let mut thrashed_cells: Vec<CellId> = Vec::new();

        #[derive(Clone, Copy)]
        struct PreemptVictim {
            rank: (bool, f64, f64, CellId),
            generation: u64,
        }
        // Lazily built once on the first visible candidate requiring preemption; sorted ascending
        // by `non_vis_rank` so `.pop()` yields the worst-ranked victim in O(1).
        let mut preempt_pool: Option<Vec<PreemptVictim>> = None;
        let mut preempted_victims: BTreeSet<CellId> = BTreeSet::new();

        for (not_vis, da, _, cid) in to_request {
            if requested_cells.len() >= max_inflight {
                break;
            }
            let need_inflight = inflight_cur.saturating_add(1).saturating_sub(max_inflight);
            let need_tracked = self
                .cells
                .len()
                .saturating_add(1)
                .saturating_sub(MAX_TRACKED_CELLS);
            let need = need_inflight.max(need_tracked);
            if need > 0 {
                if not_vis {
                    break;
                }
                let pool = preempt_pool.get_or_insert_with(|| {
                    let mut p: Vec<PreemptVictim> = self
                        .completed_queue
                        .iter()
                        .filter(|item| !visible.contains_key(&item.cell))
                        .map(|item| PreemptVictim {
                            rank: non_vis_rank(item.cell),
                            generation: item.generation,
                        })
                        .collect();
                    // Sort ascending by `non_vis_rank` so `.pop()` returns worst-ranked first:
                    // hysteresis-band (`!desired`), then farthest from anchors (AABB dist sq, then
                    // center dist sq), then largest `CellId`.
                    p.sort_by(|a, b| cmp_rank(&a.rank, &b.rank));
                    p
                });
                if pool.len() < need {
                    break;
                }
                for _ in 0..need {
                    let Some(victim) = pool.pop() else {
                        break;
                    };
                    let victim_cid = victim.rank.3;
                    preempted_victims.insert(victim_cid);
                    self.queued_completions.remove(&victim_cid);
                    if let Some(removed) = self.cells.remove(&victim_cid) {
                        debug_assert_eq!(removed.state, CellState::Loading);
                        inflight_cur = inflight_cur.saturating_sub(1);
                    }
                    cancelled_cells.push(victim_cid);
                    lifecycle_events.push(StreamLifecycleRecord {
                        kind: StreamEventKind::Cancelled,
                        cell: victim_cid,
                        generation: victim.generation,
                        bytes: 0,
                    });
                }
            }
            let thrashed = self.last_evicted_tick.remove(&cid).is_some_and(|ev_tick| {
                cur_tick.saturating_sub(ev_tick) <= self.config.thrash_window_ticks
            });
            let generation = self.next_generation;
            self.next_generation = self
                .next_generation
                .checked_add(1)
                .expect("generation headroom checked upfront");
            self.cells.insert(
                cid,
                CellEntry {
                    cell: cid,
                    state: CellState::Loading,
                    generation,
                    bytes: 0,
                    last_used_tick: cur_tick,
                    payload: Vec::new(),
                },
            );
            inflight_cur = inflight_cur.saturating_add(1);
            let req = LoadRequest {
                cell: cid,
                generation,
                priority_dist_sq: canon_f32(da as f32),
            };
            self.pending_requests.push(req);
            requested_cells.push(req);
            lifecycle_events.push(StreamLifecycleRecord {
                kind: StreamEventKind::LoadRequested,
                cell: cid,
                generation,
                bytes: 0,
            });
            if thrashed {
                thrashed_cells.push(cid);
                lifecycle_events.push(StreamLifecycleRecord {
                    kind: StreamEventKind::Thrash,
                    cell: cid,
                    generation,
                    bytes: 0,
                });
            }
        }
        if !preempted_victims.is_empty() {
            debug_assert!(
                !self
                    .pending_requests
                    .iter()
                    .any(|r| preempted_victims.contains(&r.cell))
            );
            let mut kept = Vec::with_capacity(
                self.completed_queue
                    .len()
                    .saturating_sub(preempted_victims.len()),
            );
            for item in std::mem::take(&mut self.completed_queue) {
                if preempted_victims.contains(&item.cell) {
                    self.total_payload_bytes =
                        self.total_payload_bytes.saturating_sub(item.payload.len());
                } else {
                    kept.push(item);
                }
            }
            self.completed_queue = kept;
        }

        // 7. Prune expired eviction timestamps and enforce MAX_EVICTION_HISTORY so heap usage
        //    and binary snapshots remain strictly bounded even under rapid teleports.
        let window = self.config.thrash_window_ticks;
        self.last_evicted_tick
            .retain(|_, ev_tick| cur_tick.saturating_sub(*ev_tick) <= window);
        if self.last_evicted_tick.len() > MAX_EVICTION_HISTORY {
            let overflow = self.last_evicted_tick.len() - MAX_EVICTION_HISTORY;
            let mut by_age: Vec<(u64, CellId)> = self
                .last_evicted_tick
                .iter()
                .map(|(&cid, &ev_tick)| (ev_tick, cid))
                .collect();
            by_age.sort_unstable();
            for (_, cid) in by_age.into_iter().take(overflow) {
                self.last_evicted_tick.remove(&cid);
            }
        }

        // 8. Measure post-step visible pop-in & budget status.
        let mut missing_visible_cells: Vec<CellId> = Vec::new();
        let mut min_missing_sq = f64::INFINITY;
        for (&cid, &d_sq) in &visible {
            if self.cell_state(cid) != CellState::Ready {
                missing_visible_cells.push(cid);
                if d_sq < min_missing_sq {
                    min_missing_sq = d_sq;
                }
            }
        }
        let min_missing_dist_m = if missing_visible_cells.is_empty() {
            None
        } else {
            Some(canon_f32(min_missing_sq.sqrt() as f32))
        };

        let hitch_bytes = commit_bytes > self.config.max_commit_bytes_per_tick;
        let mem_exceeded = self.resident_bytes > self.config.max_resident_bytes;

        Ok(StreamTickStats {
            tick: cur_tick,
            commit_bytes,
            commit_ms: canon_f64(commit_ms),
            resident_bytes: self.resident_bytes,
            ready_count: self.ready_count(),
            inflight_count: self.inflight_count(),
            pending_commit_count: self.completed_queue.len(),
            requested_cells,
            committed_cells,
            evicted_cells,
            cancelled_cells,
            thrashed_cells,
            lifecycle_events,
            missing_visible_cells,
            min_missing_dist_m,
            hitch_bytes,
            mem_exceeded,
        })
    }

    /// Cleanly unloads every resident and in-flight cell, resetting `resident_bytes` and
    /// `total_payload_bytes` to `0` (used for teardown / leak verification via
    /// [`StreamQaRecorder::check_drain`](crate::StreamQaRecorder::check_drain)).
    pub fn drain_all(&mut self) {
        self.cells.clear();
        self.pending_requests.clear();
        self.completed_queue.clear();
        self.queued_completions.clear();
        self.last_evicted_tick.clear();
        self.resident_bytes = 0;
        self.total_payload_bytes = 0;
    }

    /// Computes a deterministic 64-bit FNV-1a checksum over the complete canonical checkpoint.
    pub fn state_hash(&self) -> u64 {
        let bytes = self.to_bytes();
        let mut h = Fnv1a64::new();
        h.write_u64(bytes.len() as u64);
        for &b in &bytes {
            h.write_u8(b);
        }
        h.finish()
    }

    /// Encodes the full streamer state (including resident cell payloads, pending load requests,
    /// completed commit queue, and thrash history) into canonical little-endian bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + self.cells.len() * 48 + self.total_payload_bytes);
        out.extend_from_slice(&STREAM_MAGIC);
        out.extend_from_slice(&STREAM_FORMAT_VERSION.to_le_bytes());

        // StreamConfig
        put_f32(&mut out, self.config.cell_size_m);
        put_f32(&mut out, self.config.visible_radius_m);
        put_f32(&mut out, self.config.prefetch_radius_m);
        put_f32(&mut out, self.config.evict_radius_m);
        put_f32(&mut out, self.config.velocity_lookahead_s);
        out.extend_from_slice(&self.config.max_resident_bytes.to_le_bytes());
        out.extend_from_slice(&self.config.max_commit_bytes_per_tick.to_le_bytes());
        out.extend_from_slice(&self.config.max_inflight.to_le_bytes());
        out.extend_from_slice(&self.config.thrash_window_ticks.to_le_bytes());

        // Header scalars
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.next_generation.to_le_bytes());
        out.extend_from_slice(&self.resident_bytes.to_le_bytes());

        // Cells (canonical strictly-ascending CellId order from BTreeMap)
        out.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());
        for entry in self.cells.values() {
            out.extend_from_slice(&entry.cell.x.to_le_bytes());
            out.extend_from_slice(&entry.cell.z.to_le_bytes());
            out.push(cell_state_to_u8(entry.state));
            out.extend_from_slice(&entry.generation.to_le_bytes());
            out.extend_from_slice(&entry.bytes.to_le_bytes());
            out.extend_from_slice(&entry.last_used_tick.to_le_bytes());
            out.extend_from_slice(&(entry.payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&entry.payload);
        }

        // Pending requests
        out.extend_from_slice(&(self.pending_requests.len() as u32).to_le_bytes());
        for req in &self.pending_requests {
            out.extend_from_slice(&req.cell.x.to_le_bytes());
            out.extend_from_slice(&req.cell.z.to_le_bytes());
            out.extend_from_slice(&req.generation.to_le_bytes());
            put_f32(&mut out, req.priority_dist_sq);
        }

        // Completed queue awaiting budget
        out.extend_from_slice(&(self.completed_queue.len() as u32).to_le_bytes());
        for item in &self.completed_queue {
            out.extend_from_slice(&item.cell.x.to_le_bytes());
            out.extend_from_slice(&item.cell.z.to_le_bytes());
            out.extend_from_slice(&item.generation.to_le_bytes());
            out.extend_from_slice(&item.bytes.to_le_bytes());
            out.extend_from_slice(&(item.payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&item.payload);
        }

        // Thrash eviction history (canonical strictly-ascending CellId order from BTreeMap)
        out.extend_from_slice(&(self.last_evicted_tick.len() as u32).to_le_bytes());
        for (cid, ev_tick) in &self.last_evicted_tick {
            out.extend_from_slice(&cid.x.to_le_bytes());
            out.extend_from_slice(&cid.z.to_le_bytes());
            out.extend_from_slice(&ev_tick.to_le_bytes());
        }

        out
    }

    /// Decodes a [`ChunkStreamer`] strictly from canonical checkpoint bytes.
    ///
    /// Pre-validates all section lengths and counts BEFORE allocating to prevent DoS/OOM,
    /// enforces strictly canonical encoding (ascending keys, no `-0.0`, unique generations,
    /// tick bounds `<= tick`), cross-checks `resident_bytes` against `Ready` cells, validates
    /// request/queue consistency, and rejects trailing bytes with `E-SNAPSHOT`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut cur = bytes;
        let magic = take_bytes(&mut cur, 4)?;
        if magic != STREAM_MAGIC {
            return Err(Error::snapshot(format!(
                "ChunkStreamer snapshot bad magic {magic:?}"
            )));
        }
        let fmt_ver = take_u32(&mut cur)?;
        if fmt_ver != STREAM_FORMAT_VERSION {
            return Err(Error::snapshot(format!(
                "ChunkStreamer snapshot unsupported format version {fmt_ver}"
            )));
        }

        let config = StreamConfig {
            cell_size_m: take_canonical_f32(&mut cur, "config.cell_size_m")?,
            visible_radius_m: take_canonical_f32(&mut cur, "config.visible_radius_m")?,
            prefetch_radius_m: take_canonical_f32(&mut cur, "config.prefetch_radius_m")?,
            evict_radius_m: take_canonical_f32(&mut cur, "config.evict_radius_m")?,
            velocity_lookahead_s: take_canonical_f32(&mut cur, "config.velocity_lookahead_s")?,
            max_resident_bytes: take_u64(&mut cur)?,
            max_commit_bytes_per_tick: take_u64(&mut cur)?,
            max_inflight: take_u32(&mut cur)?,
            thrash_window_ticks: take_u64(&mut cur)?,
        };
        config.validate().map_err(|e| Error::snapshot(e.message))?;

        let tick = take_u64(&mut cur)?;
        let next_generation = take_u64(&mut cur)?;
        let max_allowed = u64::MAX - u64::from(config.max_inflight);
        if next_generation == 0 || next_generation > max_allowed {
            return Err(Error::snapshot(format!(
                "ChunkStreamer snapshot next_generation {next_generation} outside allowed range 1..={max_allowed} for max_inflight={}",
                config.max_inflight
            )));
        }
        let stored_resident_bytes = take_u64(&mut cur)?;

        let cell_count = take_u32(&mut cur)? as usize;
        if cell_count > MAX_TRACKED_CELLS {
            return Err(Error::snapshot(format!(
                "ChunkStreamer snapshot cell count {cell_count} exceeds {MAX_TRACKED_CELLS}"
            )));
        }
        // Minimum cell record: 4(x) + 4(z) + 1(state) + 8(gen) + 8(bytes) + 8(last_used) + 4(plen) = 37 bytes.
        if cur.len() < cell_count.saturating_mul(37) {
            return Err(Error::snapshot("ChunkStreamer snapshot truncated in cells"));
        }

        let mut cells = BTreeMap::new();
        let mut seen_generations = BTreeSet::new();
        let mut prev_cell_id: Option<CellId> = None;
        let mut computed_resident_bytes = 0u64;
        let mut total_payload_bytes = 0usize;

        for _ in 0..cell_count {
            let cid = take_cell_id(&mut cur)?;
            if prev_cell_id.is_some_and(|prev| cid <= prev) {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot non-canonical/unsorted or duplicate cell ({},{})",
                    cid.x, cid.z
                )));
            }
            prev_cell_id = Some(cid);

            let state = cell_state_from_u8(take_bytes(&mut cur, 1)?[0])?;
            let generation = take_u64(&mut cur)?;
            if generation == 0 || generation >= next_generation {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot cell ({},{}) generation {generation} outside 1..{next_generation}",
                    cid.x, cid.z
                )));
            }
            if !seen_generations.insert(generation) {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot duplicate cell generation {generation}"
                )));
            }
            let declared_bytes = take_u64(&mut cur)?;
            if declared_bytes > MAX_CELL_DECLARED_BYTES {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot cell ({},{}) declared_bytes {declared_bytes} out of bounds",
                    cid.x, cid.z
                )));
            }
            let last_used_tick = take_u64(&mut cur)?;
            if last_used_tick > tick {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot cell ({},{}) last_used_tick {last_used_tick} > tick {tick}",
                    cid.x, cid.z
                )));
            }
            let plen = take_u32(&mut cur)? as usize;
            if plen > MAX_CELL_PAYLOAD_BYTES
                || total_payload_bytes.saturating_add(plen) > MAX_SNAPSHOT_PAYLOAD_BYTES
                || cur.len() < plen
            {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot invalid/truncated cell payload length {plen}"
                )));
            }
            let payload = take_bytes(&mut cur, plen)?.to_vec();
            total_payload_bytes = total_payload_bytes.saturating_add(plen);

            match state {
                CellState::Loading => {
                    if declared_bytes != 0 || !payload.is_empty() {
                        return Err(Error::snapshot(
                            "ChunkStreamer snapshot Loading cell must have bytes=0 and empty payload",
                        ));
                    }
                }
                CellState::Ready => {
                    if declared_bytes < plen as u64 {
                        return Err(Error::snapshot(
                            "ChunkStreamer snapshot Ready cell bytes < payload.len()",
                        ));
                    }
                    computed_resident_bytes = computed_resident_bytes
                        .checked_add(declared_bytes)
                        .ok_or_else(|| {
                        Error::snapshot("ChunkStreamer snapshot resident_bytes overflow")
                    })?;
                }
                CellState::Unloaded | CellState::Evicted => {
                    return Err(Error::snapshot(format!(
                        "ChunkStreamer snapshot invalid stored cell state {state:?}"
                    )));
                }
            }
            cells.insert(
                cid,
                CellEntry {
                    cell: cid,
                    state,
                    generation,
                    bytes: declared_bytes,
                    last_used_tick,
                    payload,
                },
            );
        }

        if computed_resident_bytes != stored_resident_bytes {
            return Err(Error::snapshot(format!(
                "ChunkStreamer snapshot resident_bytes mismatch: header={stored_resident_bytes} vs sum={computed_resident_bytes}"
            )));
        }

        let req_count = take_u32(&mut cur)? as usize;
        if req_count > MAX_TRACKED_CELLS || cur.len() < req_count.saturating_mul(20) {
            return Err(Error::snapshot(
                "ChunkStreamer snapshot invalid/truncated pending_requests",
            ));
        }
        let mut pending_requests = Vec::with_capacity(req_count);
        let mut seen_req = BTreeSet::new();
        for _ in 0..req_count {
            let cid = take_cell_id(&mut cur)?;
            let generation = take_u64(&mut cur)?;
            let priority_dist_sq =
                take_canonical_f32(&mut cur, "pending_request.priority_dist_sq")?;
            if priority_dist_sq < 0.0 {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot invalid negative priority_dist_sq",
                ));
            }
            let Some(entry) = cells.get(&cid) else {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot pending_request references missing cell",
                ));
            };
            if entry.state != CellState::Loading || entry.generation != generation {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot pending_request does not match active Loading cell",
                ));
            }
            if !seen_req.insert(cid) {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot duplicate pending_request cell",
                ));
            }
            pending_requests.push(LoadRequest {
                cell: cid,
                generation,
                priority_dist_sq,
            });
        }

        let comp_count = take_u32(&mut cur)? as usize;
        if comp_count > MAX_TRACKED_CELLS || cur.len() < comp_count.saturating_mul(28) {
            return Err(Error::snapshot(
                "ChunkStreamer snapshot invalid/truncated completed_queue",
            ));
        }
        let mut completed_queue = Vec::with_capacity(comp_count);
        let mut queued_completions = BTreeSet::new();
        for _ in 0..comp_count {
            let cid = take_cell_id(&mut cur)?;
            let generation = take_u64(&mut cur)?;
            let declared_bytes = take_u64(&mut cur)?;
            let plen = take_u32(&mut cur)? as usize;
            if declared_bytes > MAX_CELL_DECLARED_BYTES
                || plen > MAX_CELL_PAYLOAD_BYTES
                || declared_bytes < plen as u64
                || total_payload_bytes.saturating_add(plen) > MAX_SNAPSHOT_PAYLOAD_BYTES
                || cur.len() < plen
            {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot invalid/truncated completed_queue item",
                ));
            }
            let payload = take_bytes(&mut cur, plen)?.to_vec();
            total_payload_bytes = total_payload_bytes.saturating_add(plen);

            let Some(entry) = cells.get(&cid) else {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot completed_queue references missing cell",
                ));
            };
            if entry.state != CellState::Loading || entry.generation != generation {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot completed_queue does not match active Loading cell",
                ));
            }
            if seen_req.contains(&cid) || !queued_completions.insert(cid) {
                return Err(Error::snapshot(
                    "ChunkStreamer snapshot duplicate or conflicting completed_queue cell",
                ));
            }
            completed_queue.push(CompletedLoad {
                cell: cid,
                generation,
                bytes: declared_bytes,
                payload,
            });
        }

        let ev_count = take_u32(&mut cur)? as usize;
        if ev_count > MAX_EVICTION_HISTORY || cur.len() < ev_count.saturating_mul(16) {
            return Err(Error::snapshot(
                "ChunkStreamer snapshot invalid/truncated last_evicted_tick",
            ));
        }
        let mut last_evicted_tick = BTreeMap::new();
        let mut prev_ev_id: Option<CellId> = None;
        for _ in 0..ev_count {
            let cid = take_cell_id(&mut cur)?;
            if prev_ev_id.is_some_and(|prev| cid <= prev) {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot non-canonical/unsorted or duplicate last_evicted_tick cell ({},{})",
                    cid.x, cid.z
                )));
            }
            prev_ev_id = Some(cid);
            let ev_tick = take_u64(&mut cur)?;
            if ev_tick > tick {
                return Err(Error::snapshot(format!(
                    "ChunkStreamer snapshot last_evicted_tick ({},{}) ev_tick {ev_tick} > tick {tick}",
                    cid.x, cid.z
                )));
            }
            last_evicted_tick.insert(cid, ev_tick);
        }

        if !cur.is_empty() {
            return Err(Error::snapshot(format!(
                "ChunkStreamer snapshot has {} trailing unread bytes",
                cur.len()
            )));
        }

        Ok(Self {
            config,
            tick,
            next_generation,
            resident_bytes: computed_resident_bytes,
            total_payload_bytes,
            cells,
            pending_requests,
            completed_queue,
            queued_completions,
            last_evicted_tick,
        })
    }
}

#[inline]
fn cell_state_to_u8(s: CellState) -> u8 {
    match s {
        CellState::Unloaded => 0,
        CellState::Loading => 1,
        CellState::Ready => 2,
        CellState::Evicted => 3,
    }
}

#[inline]
fn cell_state_from_u8(tag: u8) -> Result<CellState, Error> {
    match tag {
        0 => Ok(CellState::Unloaded),
        1 => Ok(CellState::Loading),
        2 => Ok(CellState::Ready),
        3 => Ok(CellState::Evicted),
        other => Err(Error::snapshot(format!(
            "ChunkStreamer snapshot invalid CellState tag {other}"
        ))),
    }
}

#[inline]
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&canon_f32(v).to_le_bytes());
}

#[inline]
fn take_bytes<'a>(cur: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    if cur.len() < n {
        return Err(Error::snapshot(format!(
            "stream snapshot truncated: needed {n} bytes, only {} left",
            cur.len()
        )));
    }
    let (head, tail) = cur.split_at(n);
    *cur = tail;
    Ok(head)
}

#[inline]
fn take_i32(cur: &mut &[u8]) -> Result<i32, Error> {
    let b = take_bytes(cur, 4)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn take_u32(cur: &mut &[u8]) -> Result<u32, Error> {
    let b = take_bytes(cur, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn take_u64(cur: &mut &[u8]) -> Result<u64, Error> {
    let b = take_bytes(cur, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

#[inline]
fn take_canonical_f32(cur: &mut &[u8], field: &str) -> Result<f32, Error> {
    let b = take_bytes(cur, 4)?;
    let bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let v = f32::from_bits(bits);
    if !v.is_finite() || bits == (-0.0_f32).to_bits() {
        return Err(Error::snapshot(format!(
            "ChunkStreamer snapshot non-canonical float for {field}: bits=0x{bits:08x}"
        )));
    }
    Ok(v)
}

fn take_cell_id(cur: &mut &[u8]) -> Result<CellId, Error> {
    let x = take_i32(cur)?;
    let z = take_i32(cur)?;
    if !(-MAX_CELL_COORD..=MAX_CELL_COORD).contains(&x)
        || !(-MAX_CELL_COORD..=MAX_CELL_COORD).contains(&z)
    {
        return Err(Error::snapshot(format!(
            "ChunkStreamer snapshot CellId ({x},{z}) outside [-{MAX_CELL_COORD}, {MAX_CELL_COORD}]"
        )));
    }
    Ok(CellId::new(x, z))
}
