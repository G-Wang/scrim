//! Deterministic `stream::step` ECS system and snapshot-persisted opaque `"stream::state"`
//! [`StreamStore`].

use scrim_core::{Ctx, Entity, Error, Transform};

use crate::stream_err;
use crate::streamer::{AnchorSample, ChunkStreamer, LoadRequest};
use crate::types::{
    CellId, CellState, StreamAnchor, StreamConfig, StreamEvent, StreamEventKind, StreamTelemetry,
    canon_f32, clamp_ring_radius_f64, validate_stream_transform,
};

/// Snapshot-persisted opaque `"stream::state"` store wrapping a deterministic [`ChunkStreamer`].
///
/// Gameplay loader systems (scheduled `before = ["stream::step"]` or `after = ["stream::step"]`)
/// drain [`StreamStore::take_pending_requests`] and deliver deterministic payloads via
/// [`StreamStore::complete_load`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamStore {
    streamer: ChunkStreamer,
}

impl StreamStore {
    /// Creates a new empty [`StreamStore`] with default [`StreamConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Read-only access to the underlying [`ChunkStreamer`].
    #[inline]
    pub fn streamer(&self) -> &ChunkStreamer {
        &self.streamer
    }

    /// Mutable access to the underlying [`ChunkStreamer`].
    #[inline]
    pub fn streamer_mut(&mut self) -> &mut ChunkStreamer {
        &mut self.streamer
    }

    /// Returns the lifecycle state of `cell`.
    #[inline]
    pub fn cell_state(&self, cell: CellId) -> CellState {
        self.streamer.cell_state(cell)
    }

    /// Returns unfulfilled load requests awaiting [`StreamStore::complete_load`].
    #[inline]
    pub fn pending_requests(&self) -> &[LoadRequest] {
        self.streamer.pending_requests()
    }

    /// Drains pending load requests so a deterministic loader system can fulfill them.
    pub fn take_pending_requests(&mut self) -> Vec<LoadRequest> {
        self.streamer.take_pending_requests()
    }

    /// Delivers a deterministic cell load completion into the budgeted commit queue.
    pub fn complete_load(
        &mut self,
        cell: CellId,
        generation: u64,
        bytes: u64,
        payload: Vec<u8>,
    ) -> Result<bool, Error> {
        self.streamer
            .complete_load(cell, generation, bytes, payload)
    }

    /// Validates whether `config` can be applied to the underlying streamer without mutating it.
    pub fn validate_config_transition(&self, config: &StreamConfig) -> Result<(), Error> {
        self.streamer.validate_config_transition(config)
    }

    /// Cleanly unloads all resident and loading cells (`resident_bytes = 0`).
    pub fn drain_all(&mut self) {
        self.streamer.drain_all();
    }

    /// Encodes the full streaming residency & payload checkpoint into canonical bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.streamer.to_bytes()
    }

    /// Decodes a [`StreamStore`] strictly from canonical bytes (`E-SNAPSHOT` on malformed data).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Ok(Self {
            streamer: ChunkStreamer::from_bytes(bytes)?,
        })
    }
}

/// Deterministic fixed-timestep spatial streaming system scheduled as `stream::step`.
pub fn step_stream(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    if !dt.is_finite() || dt < 0.0 {
        return Err(stream_err(format!("stream::step received invalid dt={dt}")));
    }

    let cfg = ctx.res::<StreamConfig>()?.clone();
    cfg.validate()?;

    // 1. Collect and sort all StreamAnchor entities in canonical Entity order BEFORE validating,
    //    so multi-entity error messages are deterministic and run even while paused (`dt == 0.0`).
    let mut raw_anchors: Vec<(Entity, StreamAnchor)> = {
        let anchors = ctx.read::<StreamAnchor>()?;
        anchors.iter().map(|(e, a)| (e, a.clone())).collect()
    };
    raw_anchors.sort_unstable_by_key(|(ent, _)| *ent);

    let mut samples: Vec<AnchorSample> = Vec::new();
    {
        let xfs = ctx.read::<Transform>()?;
        for (ent, a) in raw_anchors {
            a.validate(ent)?;
            let Some(xf) = xfs.get(ent) else {
                return Err(stream_err(format!(
                    "entity {}:{} has StreamAnchor without Transform",
                    ent.index, ent.generation
                )));
            };
            let pos = validate_stream_transform(ent, xf)?;
            let sample = AnchorSample {
                pos,
                velocity: a.velocity,
                radius_scale: a.radius_scale,
            };
            sample.validate()?;
            // Validate scaled prefetch ring cells and CellId range even while paused or disabled.
            let _ = clamp_ring_radius_f64(cfg.prefetch_radius_m, a.radius_scale, cfg.cell_size_m)?;
            if CellId::from_pos(pos, cfg.cell_size_m).is_none() {
                return Err(stream_err(format!(
                    "entity {}:{} Transform.translation={pos:?} outside valid CellId range",
                    ent.index, ent.generation
                )));
            }
            if a.enabled {
                samples.push(sample);
            }
        }
    }

    // Validate config transition upfront via immutable borrow (zero cloning of cell payloads!).
    ctx.opaque::<StreamStore>()?
        .validate_config_transition(&cfg)?;

    // Pause preservation: validation already ran above; do not advance residency or telemetry when `dt == 0.0`.
    if dt == 0.0 {
        return Ok(());
    }

    // Verify full-tick generation headroom before mutating `store.streamer.config`.
    ctx.opaque::<StreamStore>()?
        .streamer()
        .validate_update_headroom(&cfg)?;

    // Apply config & step in-place (ChunkStreamer::update validates all inputs before mutating).
    let stats = {
        let mut store = ctx.opaque_mut::<StreamStore>()?;
        store.streamer.set_config(cfg.clone())?;
        store.streamer.update(&samples, dt, 0.0)?
    };

    // Build deterministic events in exact causal lifecycle order with preserved generation & bytes.
    let mut events: Vec<StreamEvent> = Vec::with_capacity(stats.lifecycle_events.len() + 3);
    for rec in &stats.lifecycle_events {
        let detail = match rec.kind {
            StreamEventKind::Cancelled => {
                format!(
                    "cancelled in-flight load ({}, {}) gen={}",
                    rec.cell.x, rec.cell.z, rec.generation
                )
            }
            StreamEventKind::Evicted => {
                format!(
                    "evicted resident cell ({}, {}) gen={} ({} B)",
                    rec.cell.x, rec.cell.z, rec.generation, rec.bytes
                )
            }
            StreamEventKind::Committed => {
                format!(
                    "committed cell ({}, {}) gen={} ({} B)",
                    rec.cell.x, rec.cell.z, rec.generation, rec.bytes
                )
            }
            StreamEventKind::LoadRequested => {
                format!(
                    "requested cell ({}, {}) gen={}",
                    rec.cell.x, rec.cell.z, rec.generation
                )
            }
            StreamEventKind::Thrash => {
                format!(
                    "W-STREAM-THRASH: cell ({}, {}) gen={} reloaded within {} ticks of eviction",
                    rec.cell.x, rec.cell.z, rec.generation, cfg.thrash_window_ticks
                )
            }
            _ => continue,
        };
        events.push(StreamEvent {
            kind: rec.kind,
            cell_x: rec.cell.x,
            cell_z: rec.cell.z,
            generation: rec.generation,
            bytes: rec.bytes,
            detail,
        });
    }
    if stats.hitch_bytes {
        let first = stats.committed_cells.first().copied().unwrap_or_default();
        events.push(StreamEvent {
            kind: StreamEventKind::Hitch,
            cell_x: first.x,
            cell_z: first.z,
            generation: 0,
            bytes: stats.commit_bytes,
            detail: format!(
                "W-STREAM-HITCH: committed {} B exceeds max_commit_bytes_per_tick={}",
                stats.commit_bytes, cfg.max_commit_bytes_per_tick
            ),
        });
    }
    if !stats.missing_visible_cells.is_empty() {
        let first = stats.missing_visible_cells[0];
        let dist = stats.min_missing_dist_m.unwrap_or(0.0);
        events.push(StreamEvent {
            kind: StreamEventKind::PopIn,
            cell_x: first.x,
            cell_z: first.z,
            generation: 0,
            bytes: 0,
            detail: format!(
                "W-STREAM-POPIN: {} visible cell(s) not Ready (closest dist={dist:.2}m)",
                stats.missing_visible_cells.len()
            ),
        });
    }
    if stats.mem_exceeded {
        events.push(StreamEvent {
            kind: StreamEventKind::MemoryBudgetExceeded,
            cell_x: 0,
            cell_z: 0,
            generation: 0,
            bytes: stats.resident_bytes,
            detail: format!(
                "W-STREAM-MEM: resident_bytes={} exceeds max_resident_bytes={}",
                stats.resident_bytes, cfg.max_resident_bytes
            ),
        });
    }

    {
        let mut tel = ctx.res_mut::<StreamTelemetry>()?;
        tel.steps = tel.steps.saturating_add(1);
        tel.active_anchors = samples.len() as u32;
        tel.ready_cells = stats.ready_count as u32;
        tel.loading_cells = stats.inflight_count as u32;
        tel.pending_commits = stats.pending_commit_count as u32;
        tel.resident_bytes = stats.resident_bytes;
        if stats.resident_bytes > tel.peak_resident_bytes {
            tel.peak_resident_bytes = stats.resident_bytes;
        }
        tel.last_commit_bytes = stats.commit_bytes;
        if stats.commit_bytes > tel.peak_commit_bytes {
            tel.peak_commit_bytes = stats.commit_bytes;
        }
        tel.total_requests = tel
            .total_requests
            .saturating_add(stats.requested_cells.len() as u64);
        tel.total_commits = tel
            .total_commits
            .saturating_add(stats.committed_cells.len() as u64);
        tel.total_evictions = tel
            .total_evictions
            .saturating_add(stats.evicted_cells.len() as u64);
        tel.total_cancellations = tel
            .total_cancellations
            .saturating_add(stats.cancelled_cells.len() as u64);
        if stats.hitch_bytes {
            tel.hitch_count = tel.hitch_count.saturating_add(1);
        }
        if !stats.missing_visible_cells.is_empty() {
            tel.popin_count = tel.popin_count.saturating_add(1);
            if let Some(d) = stats.min_missing_dist_m {
                let d = canon_f32(d);
                if !tel.has_popin || d < tel.min_missing_dist_m {
                    tel.has_popin = true;
                    tel.min_missing_dist_m = d;
                    tel.worst_popin_tick = stats.tick;
                }
            }
        }
        tel.thrash_count = tel
            .thrash_count
            .saturating_add(stats.thrashed_cells.len() as u64);
        if stats.mem_exceeded {
            tel.mem_violations = tel.mem_violations.saturating_add(1);
        }
    }

    for ev in events {
        ctx.send(ev)?;
    }

    Ok(())
}
