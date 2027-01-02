//! Reflected ECS components, resources, events, [`CellId`], and validation helpers for `scrim-stream`.

use scrim_core::{Entity, Error, Transform, reflect, reflect_enum};
use scrim_math::dmath;
use scrim_math::glam::Vec3;
use scrim_math::spatial::dot4;

use crate::stream_err;

/// Maximum finite XZ/Y world coordinate magnitude allowed for streaming anchors (`m`).
pub const MAX_STREAM_COORD: f32 = 1_000_000.0;

/// Maximum absolute grid cell coordinate along X or Z (`[-1_000_000, 1_000_000]`).
pub const MAX_CELL_COORD: i32 = 1_000_000;

/// Maximum ring radius measured in grid cells per anchor (bounds per-tick enumeration cost).
pub const MAX_RING_RADIUS_CELLS: i32 = 64;

/// Maximum resident + loading cells tracked simultaneously in a [`ChunkStreamer`](crate::ChunkStreamer).
pub const MAX_TRACKED_CELLS: usize = 16_384;

/// Maximum eviction-history entries retained for thrash detection (`MAX_TRACKED_CELLS * 2`).
pub const MAX_EVICTION_HISTORY: usize = MAX_TRACKED_CELLS * 2;

/// Maximum byte length of a single cell payload stored inside a snapshot (`16 MiB`).
pub const MAX_CELL_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum total payload bytes allowed across a live [`ChunkStreamer`](crate::ChunkStreamer) and
/// binary snapshot (`60 MiB`, leaving metadata headroom inside `scrim-core`'s default `64 MiB`
/// `DecodeLimits::max_alloc_bytes` so every live streamer round-trips through `Sim::restore`).
pub const MAX_SNAPSHOT_PAYLOAD_BYTES: usize = 60 * 1024 * 1024;

/// Maximum declared accounting size for a single cell (`1 GiB`).
pub const MAX_CELL_DECLARED_BYTES: u64 = 1024 * 1024 * 1024;

/// Canonical 2D XZ world-space grid cell identifier `(x, z)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellId {
    /// Grid index along world `+X`.
    pub x: i32,
    /// Grid index along world `+Z`.
    pub z: i32,
}

impl CellId {
    /// Constructs a [`CellId`] from integer grid coordinates `(x, z)`.
    #[inline]
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    /// Maps an XZ world position to grid cell coordinates using `floor(pos / cell_size_m)`.
    ///
    /// Returns `None` if `pos` or `cell_size_m` is non-finite, `cell_size_m <= 0.0`, or the
    /// resulting indices fall outside `[-MAX_CELL_COORD, MAX_CELL_COORD]`.
    #[inline]
    pub fn from_pos(pos: Vec3, cell_size_m: f32) -> Option<Self> {
        if !pos.x.is_finite()
            || !pos.z.is_finite()
            || !cell_size_m.is_finite()
            || cell_size_m <= 0.0
        {
            return None;
        }
        let cs = cell_size_m as f64;
        let gx = (pos.x as f64 / cs).floor();
        let gz = (pos.z as f64 / cs).floor();
        let lim = MAX_CELL_COORD as f64;
        if !gx.is_finite() || !gz.is_finite() || gx < -lim || gx > lim || gz < -lim || gz > lim {
            return None;
        }
        Some(Self {
            x: gx as i32,
            z: gz as i32,
        })
    }

    /// World-space XZ center `(x, 0.0, z)` of this cell (`m`).
    #[inline]
    pub fn center(self, cell_size_m: f32) -> Vec3 {
        let cs = cell_size_m as f64;
        Vec3::new(
            canon_f32(((self.x as f64 + 0.5) * cs) as f32),
            0.0,
            canon_f32(((self.z as f64 + 0.5) * cs) as f32),
        )
    }

    /// Squared horizontal Euclidean distance (`m^2`, in `f64`) from `pos` to the nearest point
    /// on this cell's XZ axis-aligned square `[x*s, (x+1)*s] x [z*s, (z+1)*s]`.
    ///
    /// Returns `0.0` everywhere inside or on the boundary of the cell, and `f64::NAN` if
    /// `pos` XZ or `cell_size_m` is non-finite or `cell_size_m <= 0.0`.
    #[inline]
    pub fn aabb_dist_sq_xz_f64(self, pos: Vec3, cell_size_m: f32) -> f64 {
        let cs = cell_size_m as f64;
        let px = pos.x as f64;
        let pz = pos.z as f64;
        if !px.is_finite() || !pz.is_finite() || !cs.is_finite() || cs <= 0.0 {
            return f64::NAN;
        }
        let x0 = (self.x as f64) * cs;
        let x1 = x0 + cs;
        let z0 = (self.z as f64) * cs;
        let z1 = z0 + cs;
        let dx = if px < x0 {
            x0 - px
        } else if px > x1 {
            px - x1
        } else {
            0.0
        };
        let dz = if pz < z0 {
            z0 - pz
        } else if pz > z1 {
            pz - z1
        } else {
            0.0
        };
        dx * dx + dz * dz
    }

    /// Squared horizontal Euclidean distance (`m^2`, in `f64`) from `pos` to this cell's center.
    #[inline]
    pub fn center_dist_sq_xz_f64(self, pos: Vec3, cell_size_m: f32) -> f64 {
        let cs = cell_size_m as f64;
        let dx = (self.x as f64 + 0.5) * cs - pos.x as f64;
        let dz = (self.z as f64 + 0.5) * cs - pos.z as f64;
        dx * dx + dz * dz
    }

    /// Horizontal Euclidean distance (`m`) from `pos` to the nearest point on this cell's XZ footprint.
    #[inline]
    pub fn dist_xz(self, pos: Vec3, cell_size_m: f32) -> f32 {
        canon_f32(self.aabb_dist_sq_xz_f64(pos, cell_size_m).sqrt() as f32)
    }

    /// Chebyshev grid distance `max(|dx|, |dz|)` between two cells.
    #[inline]
    pub fn chebyshev_dist(self, other: Self) -> u32 {
        let dx = self.x.abs_diff(other.x);
        let dz = self.z.abs_diff(other.z);
        if dx >= dz { dx } else { dz }
    }
}

reflect_enum! {
    /// Deterministic residency lifecycle state for a spatial streaming cell.
    pub enum CellState {
        /// Not currently resident or requested.
        Unloaded,
        /// Load request issued; awaiting deterministic `complete_load` + commit budget.
        Loading,
        /// Payload committed and resident within `resident_bytes`.
        Ready,
        /// Previously resident or loading cell that was cleanly evicted or cancelled.
        Evicted,
    }
}

reflect_enum! {
    /// Semantic kind for a deterministic [`StreamEvent`].
    pub enum StreamEventKind {
        /// New cell entered the prefetch ring and issued a deterministic load request.
        LoadRequested,
        /// Completed cell payload was committed to `CellState::Ready` within tick budgets.
        Committed,
        /// Resident cell was evicted (hysteresis ring exit or memory-pressure LRU).
        Evicted,
        /// In-flight `Loading` cell was cancelled before committing (either after leaving all
        /// anchors' eviction rings or when a deferred non-visible completion was preempted for a
        /// newly visible cell).
        Cancelled,
        /// One or more cells inside an anchor's `visible_radius_m` were not `Ready` (`W-STREAM-POPIN`).
        PopIn,
        /// Tick committed bytes exceeded `max_commit_bytes_per_tick` (`W-STREAM-HITCH`).
        Hitch,
        /// A cell was re-requested within `thrash_window_ticks` of eviction (`W-STREAM-THRASH`).
        Thrash,
        /// Resident bytes exceeded `max_resident_bytes` after evicting all non-visible cells (`W-STREAM-MEM`).
        MemoryBudgetExceeded,
    }
}

reflect! {
    /// Reflected streaming anchor component paired with [`Transform`] (e.g. player camera or focus point).
    ///
    /// Multiple active `StreamAnchor` entities are supported simultaneously; cells are retained if
    /// inside ANY active anchor's hysteresis ring.
    pub struct StreamAnchor {
        /// Enables or disables streaming residency around this entity.
        pub enabled: bool = true,
        /// Anchor world-space velocity (`m/s`) used for predictive lookahead prefetching.
        pub velocity: Vec3 ["m/s"] [-1000.0..=1000.0] = Vec3::ZERO,
        /// Per-anchor multiplier applied to `visible_radius_m`, `prefetch_radius_m`, and `evict_radius_m`.
        pub radius_scale: f32 [0.1..=4.0] = 1.0,
    }
}

impl StreamAnchor {
    /// Creates an enabled [`StreamAnchor`] with default velocity and unit radius scale.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder setting predictive lookahead velocity (`m/s`).
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    /// Builder setting per-anchor radius scale `[0.1, 4.0]`.
    pub fn with_radius_scale(mut self, scale: f32) -> Self {
        self.radius_scale = scale;
        self
    }

    /// Validates all reflected bounds strictly.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if !vec3_in_range(self.velocity, -1000.0, 1000.0) {
            return Err(stream_err(format!(
                "entity {}:{} StreamAnchor.velocity={:?} must be finite and in [-1000.0, 1000.0]",
                entity.index, entity.generation, self.velocity
            )));
        }
        if !self.radius_scale.is_finite() || !(0.1..=4.0).contains(&self.radius_scale) {
            return Err(stream_err(format!(
                "entity {}:{} StreamAnchor.radius_scale={} must be finite and in [0.1, 4.0]",
                entity.index, entity.generation, self.radius_scale
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Global deterministic spatial chunk-streaming configuration resource.
    pub struct StreamConfig {
        /// Edge length of one square XZ grid cell (`m`).
        pub cell_size_m: f32 ["m"] [1.0..=1000.0] = 64.0,
        /// Radius around each anchor within which non-`Ready` cells count as visible pop-in (`m`).
        pub visible_radius_m: f32 ["m"] [1.0..=10_000.0] = 128.0,
        /// Radius around each anchor (and its velocity lookahead) queued for prefetch (`m`, `>= visible_radius_m`).
        pub prefetch_radius_m: f32 ["m"] [1.0..=15_000.0] = 192.0,
        /// Hysteresis eviction radius beyond which cells are cancelled/evicted (`m`, strictly `> prefetch_radius_m`).
        pub evict_radius_m: f32 ["m"] [2.0..=20_000.0] = 288.0,
        /// Predictive velocity lookahead horizon (`s`).
        pub velocity_lookahead_s: f32 ["s"] [0.0..=10.0] = 1.5,
        /// Soft/asserted maximum resident cell memory watermark (`B`).
        pub max_resident_bytes: u64 ["B"] [1024..=16_000_000_000] = 67_108_864,
        /// Per-tick commit byte budget preventing frame hitches (`B`).
        pub max_commit_bytes_per_tick: u64 ["B"] [1024..=1_000_000_000] = 4_194_304,
        /// Maximum simultaneous in-flight `Loading` cell requests.
        pub max_inflight: u32 [1..=4096] = 16,
        /// Tick window after eviction during which re-requesting the same cell counts as thrash.
        pub thrash_window_ticks: u64 [1..=10_000] = 120,
    }
}

impl StreamConfig {
    /// Validates all configuration bounds, hysteresis ring ordering, and per-anchor ring size caps.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.cell_size_m.is_finite() || !(1.0..=1000.0).contains(&self.cell_size_m) {
            return Err(stream_err(format!(
                "StreamConfig.cell_size_m={} must be finite and in [1.0, 1000.0]",
                self.cell_size_m
            )));
        }
        if !self.visible_radius_m.is_finite() || !(1.0..=10_000.0).contains(&self.visible_radius_m)
        {
            return Err(stream_err(format!(
                "StreamConfig.visible_radius_m={} must be finite and in [1.0, 10000.0]",
                self.visible_radius_m
            )));
        }
        if !self.prefetch_radius_m.is_finite()
            || !(1.0..=15_000.0).contains(&self.prefetch_radius_m)
        {
            return Err(stream_err(format!(
                "StreamConfig.prefetch_radius_m={} must be finite and in [1.0, 15000.0]",
                self.prefetch_radius_m
            )));
        }
        if !self.evict_radius_m.is_finite() || !(2.0..=20_000.0).contains(&self.evict_radius_m) {
            return Err(stream_err(format!(
                "StreamConfig.evict_radius_m={} must be finite and in [2.0, 20000.0]",
                self.evict_radius_m
            )));
        }
        if self.prefetch_radius_m < self.visible_radius_m {
            return Err(stream_err(format!(
                "StreamConfig.prefetch_radius_m={} must be >= visible_radius_m={}",
                self.prefetch_radius_m, self.visible_radius_m
            )));
        }
        if self.evict_radius_m <= self.prefetch_radius_m {
            return Err(stream_err(format!(
                "StreamConfig.evict_radius_m={} must be strictly > prefetch_radius_m={} (hysteresis gap required)",
                self.evict_radius_m, self.prefetch_radius_m
            )));
        }
        if !self.velocity_lookahead_s.is_finite()
            || !(0.0..=10.0).contains(&self.velocity_lookahead_s)
        {
            return Err(stream_err(format!(
                "StreamConfig.velocity_lookahead_s={} must be finite and in [0.0, 10.0]",
                self.velocity_lookahead_s
            )));
        }
        if !(1024..=16_000_000_000).contains(&self.max_resident_bytes) {
            return Err(stream_err(format!(
                "StreamConfig.max_resident_bytes={} must be in [1024, 16000000000]",
                self.max_resident_bytes
            )));
        }
        if !(1024..=1_000_000_000).contains(&self.max_commit_bytes_per_tick) {
            return Err(stream_err(format!(
                "StreamConfig.max_commit_bytes_per_tick={} must be in [1024, 1000000000]",
                self.max_commit_bytes_per_tick
            )));
        }
        if !(1..=4096).contains(&self.max_inflight) {
            return Err(stream_err(format!(
                "StreamConfig.max_inflight={} must be in 1..=4096",
                self.max_inflight
            )));
        }
        if !(1..=10_000).contains(&self.thrash_window_ticks) {
            return Err(stream_err(format!(
                "StreamConfig.thrash_window_ticks={} must be in 1..=10000",
                self.thrash_window_ticks
            )));
        }
        // Bound the cell ring radius so misconfigured tiny cells + giant radii cannot hang enumeration.
        let ring_cells = ((self.prefetch_radius_m as f64) / (self.cell_size_m as f64)).ceil();
        if ring_cells > MAX_RING_RADIUS_CELLS as f64 {
            return Err(stream_err(format!(
                "StreamConfig prefetch_radius_m/cell_size_m ({:.1} cells) exceeds MAX_RING_RADIUS_CELLS ({MAX_RING_RADIUS_CELLS})",
                ring_cells
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Rich per-tick and historical streaming QA telemetry resource updated by `stream::step`.
    pub struct StreamTelemetry {
        /// Total non-paused `stream::step` executions completed.
        pub steps: u64 = 0,
        /// Number of enabled [`StreamAnchor`] entities on the latest tick.
        pub active_anchors: u32 = 0,
        /// Number of `Ready` resident cells on the latest tick.
        pub ready_cells: u32 = 0,
        /// Number of in-flight `Loading` cells on the latest tick.
        pub loading_cells: u32 = 0,
        /// Number of completed loads currently queued awaiting next-tick commit budget.
        pub pending_commits: u32 = 0,
        /// Current total resident bytes across all `Ready` cells (`B`).
        pub resident_bytes: u64 ["B"] = 0,
        /// Historical peak resident bytes across all stepped ticks (`B`).
        pub peak_resident_bytes: u64 ["B"] = 0,
        /// Bytes committed on the latest tick (`B`).
        pub last_commit_bytes: u64 ["B"] = 0,
        /// Historical peak single-tick committed bytes (`B`).
        pub peak_commit_bytes: u64 ["B"] = 0,
        /// Cumulative load requests issued.
        pub total_requests: u64 = 0,
        /// Cumulative cell commits completed.
        pub total_commits: u64 = 0,
        /// Cumulative cell evictions completed.
        pub total_evictions: u64 = 0,
        /// Cumulative in-flight load cancellations.
        pub total_cancellations: u64 = 0,
        /// Cumulative commit-budget hitch ticks (`W-STREAM-HITCH`).
        pub hitch_count: u64 = 0,
        /// Cumulative visible-ring pop-in ticks (`W-STREAM-POPIN`).
        pub popin_count: u64 = 0,
        /// Cumulative hysteresis thrash reloads within `thrash_window_ticks` (`W-STREAM-THRASH`).
        pub thrash_count: u64 = 0,
        /// Cumulative ticks where `resident_bytes > max_resident_bytes` (`W-STREAM-MEM`).
        pub mem_violations: u64 = 0,
        /// `true` iff at least one visible pop-in occurred (distinguishing `0.0 m` camera-cell pop-in from no pop-in).
        pub has_popin: bool = false,
        /// Closest horizontal distance (`m`) of any missing visible cell across all pop-in ticks (`0.0` when `!has_popin`).
        pub min_missing_dist_m: f32 ["m"] = 0.0,
        /// Tick number at which `min_missing_dist_m` occurred (`0` when `!has_popin`).
        pub worst_popin_tick: u64 = 0,
    }
}

reflect! {
    /// Deterministic streaming lifecycle and QA warning event emitted by `stream::step`.
    pub struct StreamEvent {
        /// Semantic kind of streaming event or QA warning.
        pub kind: StreamEventKind,
        /// Grid cell X index (or `0` for aggregate tick warnings).
        pub cell_x: i32 = 0,
        /// Grid cell Z index (or `0` for aggregate tick warnings).
        pub cell_z: i32 = 0,
        /// Monotonic request generation (`0` for non-cell events).
        pub generation: u64 = 0,
        /// Associated byte size (`B`, `0` when not applicable).
        pub bytes: u64 ["B"] = 0,
        /// Human/agent-readable diagnostic detail.
        pub detail: String = String::new(),
    }
}

/// Validates a `Transform` paired with [`StreamAnchor`] (finite position within bounds, unit scale, non-zero rotation).
pub fn validate_stream_transform(entity: Entity, xf: &Transform) -> Result<Vec3, Error> {
    if !vec3_in_range(xf.translation, -MAX_STREAM_COORD, MAX_STREAM_COORD) {
        return Err(stream_err(format!(
            "entity {}:{} Transform.translation={:?} must be finite and in [-{MAX_STREAM_COORD}, {MAX_STREAM_COORD}]",
            entity.index, entity.generation, xf.translation
        )));
    }
    let q = xf.rotation;
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return Err(stream_err(format!(
            "entity {}:{} Transform.rotation must be finite",
            entity.index, entity.generation
        )));
    }
    let l2 = dot4(q, q);
    if !l2.is_finite() || l2 < 1e-6 {
        return Err(stream_err(format!(
            "entity {}:{} Transform.rotation has degenerate zero length",
            entity.index, entity.generation
        )));
    }
    if !xf.scale.x.is_finite()
        || !xf.scale.y.is_finite()
        || !xf.scale.z.is_finite()
        || (xf.scale.x - 1.0).abs() > 1e-4
        || (xf.scale.y - 1.0).abs() > 1e-4
        || (xf.scale.z - 1.0).abs() > 1e-4
    {
        return Err(stream_err(format!(
            "entity {}:{} Transform.scale={:?} must be unit Vec3::ONE for streaming anchors",
            entity.index, entity.generation, xf.scale
        )));
    }
    Ok(canon_vec3(xf.translation))
}

#[inline]
pub(crate) fn vec3_in_range(v: Vec3, lo: f32, hi: f32) -> bool {
    v.x.is_finite()
        && v.y.is_finite()
        && v.z.is_finite()
        && v.x >= lo
        && v.x <= hi
        && v.y >= lo
        && v.y <= hi
        && v.z >= lo
        && v.z <= hi
}

#[inline]
pub(crate) fn canon_f32(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(crate) fn canon_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(crate) fn canon_vec3(v: Vec3) -> Vec3 {
    Vec3::new(canon_f32(v.x), canon_f32(v.y), canon_f32(v.z))
}

#[inline]
pub(crate) fn clamp_ring_radius_f64(
    radius: f32,
    scale: f32,
    cell_size_m: f32,
) -> Result<f64, Error> {
    let scaled = (radius as f64) * (scale as f64);
    let cells = (scaled / (cell_size_m as f64)).ceil();
    if !cells.is_finite() || cells > MAX_RING_RADIUS_CELLS as f64 {
        return Err(stream_err(format!(
            "scaled streaming radius {scaled:.1}m / cell_size {cell_size_m}m ({cells:.0} cells) exceeds MAX_RING_RADIUS_CELLS ({MAX_RING_RADIUS_CELLS})"
        )));
    }
    Ok(dmath::max_f64(scaled, 0.0))
}
