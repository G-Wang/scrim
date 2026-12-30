//! Opt-in CPU preparation breakdown and optional non-blocking GPU pass timestamp
//! reporting for [`super::Renderer`] (Issue #74).
//!
//! Strictly isolated from deterministic render IR, [`super::FrameRenderStats`],
//! `Frame::ir_hash()`, and simulation state:
//! - Disabled by default (`Renderer::set_timing_enabled(false)`), performing zero
//!   clock syscalls, zero GPU query allocations, and zero extra command writes.
//! - Default [`super::Renderer::new`] keeps `wgpu::Features::empty()` on
//!   `downlevel_defaults()`. Callers opt into hardware pass timestamps via
//!   [`super::Renderer::new_with_gpu_timestamps`] or by passing a `wgpu::Device`
//!   with `wgpu::Features::TIMESTAMP_QUERY` to [`super::Renderer::from_device`].
//! - GPU timestamp queries use a bounded non-blocking staging ring (zero
//!   synchronous waits per pass/frame) and compute `total_gpu_busy_ms` as the
//!   merged union of sorted `[begin_ms, end_ms]` intervals so overlapping Metal
//!   passes are never double-counted.

use super::BuiltInPassSetupTimings;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::mpsc;

/// Number of in-flight GPU timestamp query slots in the non-blocking staging ring.
const MAX_IN_FLIGHT_GPU_TIMING_SLOTS: usize = 4;
/// Maximum completed GPU timing reports retained for [`super::Renderer::poll_gpu_timings`]
/// before oldest-by-`(frame_seq, view_index)` eviction increments the dropped-report counter.
const MAX_PENDING_GPU_TIMING_REPORTS: usize = 64;
/// Maximum timed render passes recorded per command encoder submission (`64 * 2 = 128` queries).
pub(super) const MAX_TIMED_PASSES_PER_SUBMIT: usize = 64;
const QUERIES_PER_SLOT: u32 = (MAX_TIMED_PASSES_PER_SUBMIT as u32) * 2;
const RESOLVE_BUFFER_BYTES: u64 = (QUERIES_PER_SLOT as u64) * 8;

/// Host CPU wall-clock breakdown for one render invocation (milliseconds).
///
/// `total_wall_ms` is measured from the outer entry-to-exit wall clock of the
/// render call — never computed by summing individual sub-spans. `upload_prep_ms`
/// covers the full resource-staging phase (including any first-use built-in
/// `pass_setup_ms` and custom `surface_shader_compile_ms`, which are isolated
/// separately so callers can distinguish cold setup from routine per-frame
/// uploads). `readback_ms` covers the full synchronous readback phase (including
/// `wait_ms`), while `wait_ms` isolates the host poll wait; both are `0.0` on
/// host-surface `render_to_view*` calls.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CpuTimingBreakdown {
    /// `PreparedFrame::prepare` validation + posed-bounds collection (`0.0` on `*_prepared` calls).
    pub validate_ms: f64,
    /// World AABB union, shadow frustum fit, point-shadow planning, and per-view frustum culling.
    pub bounds_and_cull_ms: f64,
    /// Skin upload plan, custom/primitive mesh staging, texture cache, instance/uniform writes,
    /// plus any first-use `pass_setup_ms` and `surface_shader_compile_ms`.
    pub upload_prep_ms: f64,
    /// First-use built-in pass pipeline compilation and render-target allocation/resize
    /// sub-span within [`Self::upload_prep_ms`] (`0.0` when all built-in passes are already warm;
    /// equals `pass_setup_breakdown.total_ms`).
    #[serde(default)]
    pub pass_setup_ms: f64,
    /// Custom `SurfaceShader` WGSL module and pipeline compilation sub-span within
    /// [`Self::upload_prep_ms`] (`0.0` when all referenced custom shaders hit cache).
    #[serde(default)]
    pub surface_shader_compile_ms: f64,
    /// Per-family breakdown of [`Self::pass_setup_ms`] (`0.0` for any pass family that did no setup).
    #[serde(default)]
    pub pass_setup_breakdown: BuiltInPassSetupTimings,
    /// Command encoder creation and GPU render-pass command recording across views.
    pub encode_ms: f64,
    /// `wgpu::Queue::submit` host overhead.
    pub submit_ms: f64,
    /// Synchronous host wait (`device.poll` + map channel recv during readback; `0.0` for `render_to_view`).
    pub wait_ms: f64,
    /// Full synchronous readback phase including copy, map, wait, and CPU row unpack (`0.0` for `render_to_view`).
    pub readback_ms: f64,
    /// End-to-end host wall-clock duration measured across outer render call boundaries.
    pub total_wall_ms: f64,
}

/// Availability and readiness status of a [`GpuTimingReport`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTimingStatus {
    /// Frame timing is disabled on the renderer.
    Disabled,
    /// Adapter/device does not expose valid `wgpu::Features::TIMESTAMP_QUERY` support.
    Unavailable,
    /// GPU timestamps were submitted and are awaiting non-blocking completion/harvest.
    Pending,
    /// GPU timestamp intervals were resolved and validated.
    Ready,
}

/// One resolved GPU render-pass timestamp interval relative to the submission's earliest tick.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuPassTiming {
    /// Stable pass identifier (e.g. `"sun_shadow"`, `"point_shadow"`, `"planar_reflection"`, `"main"`, `"composite"`).
    pub pass_name: String,
    /// Zero-based camera view index within the originating frame submission.
    pub view_index: usize,
    /// Pass begin offset in milliseconds from the earliest valid timestamp tick in the submission.
    pub begin_ms: f64,
    /// Pass end offset in milliseconds from the earliest valid timestamp tick in the submission.
    pub end_ms: f64,
    /// Individual pass duration (`end_ms - begin_ms`).
    pub duration_ms: f64,
}

/// Resolved or pending GPU pass timing report for a single command submission.
///
/// Missing, pending, or unsupported data always leaves `total_gpu_busy_ms == None`
/// rather than conflating absence with `0.0`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuTimingReport {
    pub status: GpuTimingStatus,
    /// Originating timed `frame_seq` when `status` is `Ready` or `Pending`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_seq: Option<u64>,
    /// Originating zero-based view index when `status` is `Ready` or `Pending`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_index: Option<usize>,
    /// Human-readable reason GPU timestamps are unavailable, when `status == Unavailable`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable_reason: Option<String>,
    /// Merged union of sorted `[begin_ms, end_ms]` pass intervals (never a naive sum of overlapping passes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_gpu_busy_ms: Option<f64>,
    /// `true` if the submission exceeded the bounded query-set slot capacity (`64` passes) and dropped trailing pass timestamps.
    #[serde(default)]
    pub truncated: bool,
    /// Raw individually scoped pass intervals in submission order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passes: Vec<GpuPassTiming>,
}

impl GpuTimingReport {
    pub(super) fn disabled() -> Self {
        Self {
            status: GpuTimingStatus::Disabled,
            frame_seq: None,
            view_index: None,
            unavailable_reason: None,
            total_gpu_busy_ms: None,
            truncated: false,
            passes: Vec::new(),
        }
    }

    pub(super) fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            status: GpuTimingStatus::Unavailable,
            frame_seq: None,
            view_index: None,
            unavailable_reason: Some(reason.into()),
            total_gpu_busy_ms: None,
            truncated: false,
            passes: Vec::new(),
        }
    }

    pub(super) fn pending(frame_seq: u64, view_index: usize) -> Self {
        Self {
            status: GpuTimingStatus::Pending,
            frame_seq: Some(frame_seq),
            view_index: Some(view_index),
            unavailable_reason: None,
            total_gpu_busy_ms: None,
            truncated: false,
            passes: Vec::new(),
        }
    }
}

/// Opt-in per-frame CPU preparation breakdown and optional delayed GPU pass timings.
///
/// Never included in `Frame::ir_hash()`, `FrameRenderStats`, or simulation snapshots.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameTimingReport {
    /// Monotonic 1-based sequence number of timed frames recorded on this `Renderer`.
    pub frame_seq: u64,
    /// Active graphics backend (`Vulkan`, `Metal`, `Dx12`, etc.).
    pub backend: String,
    /// Render target pixel dimensions `[width, height]`.
    pub target_size: [u32; 2],
    /// Whether the host target exposes a monotonic wall clock (`false` on bare `wasm32-unknown-unknown`).
    pub cpu_clock_available: bool,
    /// Caller-configured warmup frame count recorded in report context.
    pub warmup_frames: u32,
    /// Total timed frames recorded since timing was enabled (`== frame_seq` unless reset).
    pub sample_count: u64,
    /// Optional caller-configured frames-in-flight pacing limit (e.g., from `FramePacer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames_in_flight_policy: Option<u32>,
    /// Host CPU wall-clock breakdown for this frame.
    pub cpu: CpuTimingBreakdown,
    /// Latest harvested completed GPU pass timing report (or `Pending` / `Unavailable` / `Disabled`).
    pub gpu: GpuTimingReport,
}

/// Computes the total busy duration covered by a set of `[begin_ms, end_ms]`
/// intervals via sorted interval-union merging.
///
/// Overlapping intervals (such as concurrent passes on Metal tile GPUs) are
/// merged rather than summed, and invalid (`!is_finite()` or `end < begin`)
/// intervals are ignored. Returns `None` if no valid interval is present.
pub(super) fn merge_interval_union_ms(intervals: &[(f64, f64)]) -> Option<f64> {
    let mut valid: Vec<(f64, f64)> = intervals
        .iter()
        .copied()
        .filter(|&(a, b)| a.is_finite() && b.is_finite() && b >= a)
        .collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut total = 0.0f64;
    let (mut cur_start, mut cur_end) = valid[0];
    for &(start, end) in &valid[1..] {
        if start <= cur_end {
            if end > cur_end {
                cur_end = end;
            }
        } else {
            total += cur_end - cur_start;
            cur_start = start;
            cur_end = end;
        }
    }
    total += cur_end - cur_start;
    Some(if total.is_finite() && total >= 0.0 {
        total
    } else {
        0.0
    })
}

/// Converts raw `u64` GPU timestamp tick pairs and `period_ns` into a validated
/// [`GpuTimingReport`], rejecting non-monotonic (`end < begin`) pairs cleanly.
pub(super) fn decode_timestamp_ticks(
    frame_seq: u64,
    view_index: usize,
    pass_tags: &[(String, usize)],
    raw_ticks: &[u64],
    period_ns: f64,
    truncated: bool,
) -> GpuTimingReport {
    if !period_ns.is_finite() || period_ns <= 0.0 {
        return GpuTimingReport {
            frame_seq: Some(frame_seq),
            view_index: Some(view_index),
            truncated,
            ..GpuTimingReport::unavailable(
                "queue.get_timestamp_period() returned a non-positive or non-finite period",
            )
        };
    }
    let mut valid_pairs: Vec<(&str, usize, u64, u64)> = Vec::with_capacity(pass_tags.len());
    let mut min_tick = u64::MAX;
    for (idx, (name, v_idx)) in pass_tags.iter().enumerate() {
        let Some(&begin_tick) = raw_ticks.get(idx * 2) else {
            break;
        };
        let Some(&end_tick) = raw_ticks.get(idx * 2 + 1) else {
            break;
        };
        if end_tick < begin_tick {
            continue;
        }
        if begin_tick < min_tick {
            min_tick = begin_tick;
        }
        valid_pairs.push((name.as_str(), *v_idx, begin_tick, end_tick));
    }
    if valid_pairs.is_empty() {
        return GpuTimingReport {
            status: GpuTimingStatus::Unavailable,
            frame_seq: Some(frame_seq),
            view_index: Some(view_index),
            unavailable_reason: Some(
                "GPU timestamp ticks were empty or non-monotonic (end < begin)".to_string(),
            ),
            total_gpu_busy_ms: None,
            truncated,
            passes: Vec::new(),
        };
    }

    let ns_to_ms = period_ns * 1e-6;
    let mut passes = Vec::with_capacity(valid_pairs.len());
    let mut intervals = Vec::with_capacity(valid_pairs.len());
    for (name, v_idx, begin_tick, end_tick) in valid_pairs {
        let begin_ms = ((begin_tick - min_tick) as f64) * ns_to_ms;
        let end_ms = ((end_tick - min_tick) as f64) * ns_to_ms;
        let duration_ms = ((end_tick - begin_tick) as f64) * ns_to_ms;
        if begin_ms.is_finite() && end_ms.is_finite() && duration_ms.is_finite() {
            passes.push(GpuPassTiming {
                pass_name: name.to_string(),
                view_index: v_idx,
                begin_ms,
                end_ms,
                duration_ms,
            });
            intervals.push((begin_ms, end_ms));
        }
    }
    let total_gpu_busy_ms = merge_interval_union_ms(&intervals);
    if total_gpu_busy_ms.is_none() {
        return GpuTimingReport {
            status: GpuTimingStatus::Unavailable,
            frame_seq: Some(frame_seq),
            view_index: Some(view_index),
            unavailable_reason: Some(
                "GPU timestamp interval conversion overflowed to non-finite values".to_string(),
            ),
            total_gpu_busy_ms: None,
            truncated,
            passes: Vec::new(),
        };
    }

    GpuTimingReport {
        status: GpuTimingStatus::Ready,
        frame_seq: Some(frame_seq),
        view_index: Some(view_index),
        unavailable_reason: None,
        total_gpu_busy_ms,
        truncated,
        passes,
    }
}

enum SlotState {
    Idle,
    Waiting {
        submitted: SubmittedSlot,
        drawn: mpsc::Receiver<()>,
        discarded: bool,
    },
    Mapping {
        frame_seq: u64,
        view_index: usize,
        pass_tags: Vec<(String, usize)>,
        truncated: bool,
        rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        discarded: bool,
    },
}

struct QuerySlot {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    state: SlotState,
}

impl QuerySlot {
    fn new(device: &wgpu::Device, index: usize) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some(&format!("scrim-timing-qs-{index}")),
            ty: wgpu::QueryType::Timestamp,
            count: QUERIES_PER_SLOT,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("scrim-timing-resolve-{index}")),
            size: RESOLVE_BUFFER_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("scrim-timing-readback-{index}")),
            size: RESOLVE_BUFFER_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buf,
            readback_buf,
            state: SlotState::Idle,
        }
    }
}

/// Active per-submission GPU timestamp recorder using cheap `wgpu` handle clones
/// (zero lifetime borrow on `Renderer` during pass encoding).
pub(super) struct ActiveSubmitTiming {
    slot_idx: usize,
    query_set: wgpu::QuerySet,
    frame_seq: u64,
    view_index: usize,
    pass_tags: Vec<(String, usize)>,
    truncated: bool,
}

impl ActiveSubmitTiming {
    /// Allocates a `(begin, end)` query index pair for one render pass on this submission.
    ///
    /// Returns `None` (setting `truncated = true`) once the bounded `64`-pass slot cap is reached.
    pub(super) fn next_pass_writes<'a>(
        &'a mut self,
        pass_name: impl Into<String>,
        view_index: usize,
    ) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
        let idx = self.pass_tags.len();
        if idx >= MAX_TIMED_PASSES_PER_SUBMIT {
            self.truncated = true;
            return None;
        }
        self.pass_tags.push((pass_name.into(), view_index));
        let begin = (idx as u32) * 2;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(begin + 1),
        })
    }
}

impl QuerySlot {
    fn resolve(&self, encoder: &mut wgpu::CommandEncoder, passes: usize) {
        let query_count = (passes as u32) * 2;
        if query_count == 0 {
            return;
        }
        let byte_len = (query_count as u64) * 8;
        encoder.resolve_query_set(&self.query_set, 0..query_count, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.readback_buf, 0, byte_len);
    }
}

impl ActiveSubmitTiming {
    /// Metadata to collect the completed submission without blocking.
    pub(super) fn into_submitted(self) -> SubmittedSlot {
        SubmittedSlot {
            slot_idx: self.slot_idx,
            frame_seq: self.frame_seq,
            view_index: self.view_index,
            pass_tags: self.pass_tags,
            truncated: self.truncated,
        }
    }
}

pub(super) struct SubmittedSlot {
    slot_idx: usize,
    frame_seq: u64,
    view_index: usize,
    pass_tags: Vec<(String, usize)>,
    truncated: bool,
}

impl SubmittedSlot {
    fn unavailable(&self, reason: &str) -> GpuTimingReport {
        GpuTimingReport {
            frame_seq: Some(self.frame_seq),
            view_index: Some(self.view_index),
            truncated: self.truncated,
            ..GpuTimingReport::unavailable(reason)
        }
    }
}

/// Bounded non-blocking GPU timestamp query ring + capability/context state owned by [`super::Renderer`].
pub(super) struct TimingState {
    pub(super) enabled: bool,
    pub(super) gpu_supported: bool,
    pub(super) gpu_unavailable_reason: Option<String>,
    pub(super) period_ns: f64,
    pub(super) warmup_frames: u32,
    pub(super) frames_in_flight_policy: Option<u32>,
    pub(super) frame_seq: u64,
    pub(super) sample_count: u64,
    pub(super) last_report: Option<FrameTimingReport>,
    pub(super) latest_gpu_report: Option<GpuTimingReport>,
    pub(super) dropped_queue_reports: u64,
    pub(super) skipped_slot_exhaustions: u64,
    ready_queue: VecDeque<GpuTimingReport>,
    slots: Vec<QuerySlot>,
    resolve_queue: Option<wgpu::Queue>,
}

impl TimingState {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let has_feature = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let period_ns = f64::from(queue.get_timestamp_period());
        let (gpu_supported, gpu_unavailable_reason) = if !has_feature {
            (
                false,
                Some(
                    "device was created without wgpu::Features::TIMESTAMP_QUERY (opt in via Renderer::new_with_gpu_timestamps or Renderer::from_device)"
                        .to_string(),
                ),
            )
        } else if !period_ns.is_finite() || period_ns <= 0.0 {
            (
                false,
                Some(
                    "adapter reported non-positive or non-finite GPU timestamp period".to_string(),
                ),
            )
        } else {
            (true, None)
        };
        Self {
            enabled: false,
            gpu_supported,
            gpu_unavailable_reason,
            period_ns,
            warmup_frames: 0,
            frames_in_flight_policy: None,
            frame_seq: 0,
            sample_count: 0,
            last_report: None,
            latest_gpu_report: None,
            dropped_queue_reports: 0,
            skipped_slot_exhaustions: 0,
            ready_queue: VecDeque::new(),
            slots: Vec::new(),
            resolve_queue: (gpu_supported && device.adapter_info().backend == wgpu::Backend::Metal)
                .then(|| queue.clone()),
        }
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub(super) fn set_context(&mut self, warmup_frames: u32, frames_in_flight_policy: Option<u32>) {
        self.warmup_frames = warmup_frames;
        self.frames_in_flight_policy = frames_in_flight_policy;
    }

    /// Lazily initializes the bounded query-set ring on first timed submission, harvests any
    /// already-completed slots without blocking into the bounded public queue, and returns an
    /// owned recorder for an idle slot (incrementing `skipped_slot_exhaustions` when full).
    pub(super) fn begin_submit(
        &mut self,
        device: &wgpu::Device,
        frame_seq: u64,
        view_index: usize,
    ) -> Option<ActiveSubmitTiming> {
        if !self.enabled || !self.gpu_supported {
            return None;
        }
        if self.slots.is_empty() {
            self.slots = (0..MAX_IN_FLIGHT_GPU_TIMING_SLOTS)
                .map(|i| QuerySlot::new(device, i))
                .collect();
        }
        self.poll_harvest(device);
        let Some(slot_idx) = self
            .slots
            .iter()
            .position(|s| matches!(s.state, SlotState::Idle))
        else {
            self.skipped_slot_exhaustions = self.skipped_slot_exhaustions.saturating_add(1);
            return None;
        };
        let slot = &self.slots[slot_idx];
        Some(ActiveSubmitTiming {
            slot_idx,
            query_set: slot.query_set.clone(),
            frame_seq,
            view_index,
            pass_tags: Vec::new(),
            truncated: false,
        })
    }

    pub(super) fn encode_resolve(
        &self,
        rec: &ActiveSubmitTiming,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.resolve_queue.is_none() {
            self.slots[rec.slot_idx].resolve(encoder, rec.pass_tags.len());
        }
    }

    pub(super) fn finish_submit(&mut self, submitted: SubmittedSlot) {
        if submitted.pass_tags.is_empty() {
            return;
        }
        let slot = &mut self.slots[submitted.slot_idx];
        // A Metal counter resolve can race the fragment stage, even when
        // recorded in a second encoder. Keep the slot reserved until the
        // producer completes. The callback only signals, never submits.
        if let Some(queue) = &self.resolve_queue {
            let (tx, drawn) = mpsc::channel();
            queue.on_submitted_work_done(move || {
                let _ = tx.send(());
            });
            slot.state = SlotState::Waiting {
                submitted,
                drawn,
                discarded: false,
            };
        } else {
            Self::map(slot, submitted, false);
        }
    }

    /// Rolls back buffered and in-flight timing state for an aborted frame so a subsequent
    /// retry reusing `aborted_frame_seq` cannot emit duplicate `(frame_seq, view_index)` reports.
    ///
    /// In-flight slots remain reserved with `discarded = true` until their GPU signal or map
    /// callback completes, ensuring buffers/query sets are released and unmapped safely without
    /// pushing to `ready_queue` or advancing `latest_gpu_report`.
    pub(super) fn rollback_aborted_frame(
        &mut self,
        aborted_frame_seq: u64,
        prev_latest: Option<GpuTimingReport>,
    ) {
        self.ready_queue
            .retain(|r| r.frame_seq != Some(aborted_frame_seq));
        for slot in &mut self.slots {
            match &mut slot.state {
                SlotState::Idle => {}
                SlotState::Waiting {
                    submitted,
                    discarded,
                    ..
                } => {
                    if submitted.frame_seq == aborted_frame_seq {
                        *discarded = true;
                    }
                }
                SlotState::Mapping {
                    frame_seq,
                    discarded,
                    ..
                } => {
                    if *frame_seq == aborted_frame_seq {
                        *discarded = true;
                    }
                }
            }
        }
        if self.latest_gpu_report.as_ref().and_then(|r| r.frame_seq) == Some(aborted_frame_seq) {
            let mut restored = prev_latest;
            for r in &self.ready_queue {
                update_latest_gpu_report(&mut restored, r);
            }
            self.latest_gpu_report = restored;
        }
    }

    fn map(slot: &mut QuerySlot, submitted: SubmittedSlot, discarded: bool) {
        let byte_len = ((submitted.pass_tags.len() as u64) * 2) * 8;
        let (tx, rx) = mpsc::channel();
        slot.readback_buf
            .slice(0..byte_len)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        slot.state = SlotState::Mapping {
            frame_seq: submitted.frame_seq,
            view_index: submitted.view_index,
            pass_tags: submitted.pass_tags,
            truncated: submitted.truncated,
            rx,
            discarded,
        };
    }

    /// Non-blocking harvest of all completed GPU timestamp slots (calls `device.poll(PollType::Poll)`).
    ///
    /// Updates `latest_gpu_report` monotonically and buffers every harvested report in
    /// `ready_queue` (bounded to [`MAX_PENDING_GPU_TIMING_REPORTS`], evicting the oldest by
    /// `(frame_seq, view_index)` on overflow) so internal slot recycling never drops completed
    /// samples before [`Self::drain_gpu_timings`].
    pub(super) fn poll_harvest(&mut self, device: &wgpu::Device) {
        if self.slots.is_empty() {
            return;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        let mut ready = Vec::new();
        for slot in &mut self.slots {
            let poll_res = match &slot.state {
                SlotState::Idle => continue,
                SlotState::Waiting { drawn, .. } => {
                    let done = drawn.try_recv();
                    if matches!(done, Err(mpsc::TryRecvError::Empty)) {
                        continue;
                    }
                    let SlotState::Waiting {
                        submitted,
                        discarded,
                        ..
                    } = std::mem::replace(&mut slot.state, SlotState::Idle)
                    else {
                        unreachable!()
                    };
                    if discarded {
                        continue;
                    }
                    if done.is_err() {
                        ready.push(
                            submitted.unavailable("GPU timestamp completion signal was dropped"),
                        );
                        continue;
                    }
                    let queue = self.resolve_queue.as_ref().expect("deferred resolve queue");
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("scrim-timing-resolve"),
                        });
                    slot.resolve(&mut encoder, submitted.pass_tags.len());
                    let _index = queue.submit([encoder.finish()]);
                    #[cfg(not(target_family = "wasm"))]
                    if _index.is_none() && device.as_core().is_some() {
                        ready
                            .push(submitted.unavailable("GPU timestamp resolve submission failed"));
                        continue;
                    }
                    Self::map(slot, submitted, false);
                    continue;
                }
                SlotState::Mapping { rx, .. } => match rx.try_recv() {
                    Ok(res) => Some(res),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => Some(Err(wgpu::BufferAsyncError)),
                },
            };
            let Some(map_res) = poll_res else {
                continue;
            };
            let SlotState::Mapping {
                frame_seq,
                view_index,
                pass_tags,
                truncated,
                discarded,
                ..
            } = std::mem::replace(&mut slot.state, SlotState::Idle)
            else {
                unreachable!()
            };
            if discarded {
                if map_res.is_ok() {
                    slot.readback_buf.unmap();
                }
                continue;
            }
            let report = match map_res {
                Ok(()) => {
                    let byte_len = ((pass_tags.len() as u64) * 2) * 8;
                    let slice = slot.readback_buf.slice(0..byte_len);
                    let decoded = match slice.get_mapped_range() {
                        Ok(view) => {
                            let ticks: Vec<u64> = view
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|b| u64::from_le_bytes(*b))
                                .collect();
                            decode_timestamp_ticks(
                                frame_seq,
                                view_index,
                                &pass_tags,
                                &ticks,
                                self.period_ns,
                                truncated,
                            )
                        }
                        Err(e) => GpuTimingReport {
                            status: GpuTimingStatus::Unavailable,
                            frame_seq: Some(frame_seq),
                            view_index: Some(view_index),
                            unavailable_reason: Some(format!(
                                "GPU timestamp buffer map range failed: {e}"
                            )),
                            total_gpu_busy_ms: None,
                            truncated,
                            passes: Vec::new(),
                        },
                    };
                    slot.readback_buf.unmap();
                    decoded
                }
                Err(e) => GpuTimingReport {
                    status: GpuTimingStatus::Unavailable,
                    frame_seq: Some(frame_seq),
                    view_index: Some(view_index),
                    unavailable_reason: Some(format!("GPU timestamp buffer map failed: {e}")),
                    total_gpu_busy_ms: None,
                    truncated,
                    passes: Vec::new(),
                },
            };
            ready.push(report);
        }
        self.record_ready_reports(ready);
    }

    /// Harvests any newly completed GPU timestamp slots and drains all buffered reports in
    /// monotonic `(frame_seq, view_index)` order for [`super::Renderer::poll_gpu_timings`].
    pub(super) fn drain_gpu_timings(&mut self, device: &wgpu::Device) -> Vec<GpuTimingReport> {
        self.poll_harvest(device);
        self.take_ready_reports()
    }

    fn record_ready_reports(&mut self, mut ready: Vec<GpuTimingReport>) {
        if ready.is_empty() {
            return;
        }
        ready.sort_by_key(report_sort_key);
        if let Some(last) = ready.last() {
            update_latest_gpu_report(&mut self.latest_gpu_report, last);
        }
        for report in ready {
            if self.ready_queue.len() >= MAX_PENDING_GPU_TIMING_REPORTS {
                if let Some((min_idx, min_key)) = self
                    .ready_queue
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i, report_sort_key(r)))
                    .min_by_key(|&(_, k)| k)
                    && report_sort_key(&report) >= min_key
                {
                    self.ready_queue.remove(min_idx);
                    self.ready_queue.push_back(report);
                }
                self.dropped_queue_reports = self.dropped_queue_reports.saturating_add(1);
            } else {
                self.ready_queue.push_back(report);
            }
        }
    }

    fn take_ready_reports(&mut self) -> Vec<GpuTimingReport> {
        let mut drained: Vec<GpuTimingReport> = self.ready_queue.drain(..).collect();
        drained.sort_by_key(report_sort_key);
        drained
    }

    pub(super) fn snapshot_gpu_report(&self, frame_seq: u64, view_index: usize) -> GpuTimingReport {
        if !self.enabled {
            return GpuTimingReport::disabled();
        }
        if !self.gpu_supported {
            return GpuTimingReport::unavailable(
                self.gpu_unavailable_reason
                    .as_deref()
                    .unwrap_or("GPU timestamps unavailable on this device"),
            );
        }
        if let Some(latest) = &self.latest_gpu_report {
            return latest.clone();
        }
        GpuTimingReport::pending(frame_seq, view_index)
    }
}

fn report_sort_key(r: &GpuTimingReport) -> (u64, usize) {
    (r.frame_seq.unwrap_or(0), r.view_index.unwrap_or(0))
}

/// Updates `slot` only when `candidate` is monotonically newer in `(frame_seq, view_index)` order
/// so out-of-order async buffer-map completions never regress `latest_gpu_report` backward.
fn update_latest_gpu_report(slot: &mut Option<GpuTimingReport>, candidate: &GpuTimingReport) {
    if slot
        .as_ref()
        .is_none_or(|cur| report_sort_key(candidate) >= report_sort_key(cur))
    {
        *slot = Some(candidate.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_union_merges_overlapping_metal_passes_and_sums_disjoint() {
        // Overlapping intervals [0, 10] and [3, 12] -> union is 12.0, NOT 19.0.
        let overlapped = [(3.0, 12.0), (0.0, 10.0)];
        assert_eq!(merge_interval_union_ms(&overlapped), Some(12.0));

        // Nested interval [2, 5] inside [0, 10] -> still 10.0.
        let nested = [(0.0, 10.0), (2.0, 5.0)];
        assert_eq!(merge_interval_union_ms(&nested), Some(10.0));

        // Disjoint intervals [0, 4] and [6, 9] -> 7.0.
        let disjoint = [(6.0, 9.0), (0.0, 4.0)];
        assert_eq!(merge_interval_union_ms(&disjoint), Some(7.0));

        // Empty or all-invalid returns None (never conflated with 0.0).
        assert_eq!(merge_interval_union_ms(&[]), None);
        assert_eq!(
            merge_interval_union_ms(&[(5.0, 2.0), (f64::NAN, 1.0)]),
            None
        );
    }

    #[test]
    fn decode_timestamp_ticks_merges_overlaps_and_rejects_inverted_pairs() {
        let tags = vec![
            ("shadow".to_string(), 0),
            ("main".to_string(), 0),
            ("bad_inverted".to_string(), 0),
        ];
        // period_ns = 1_000.0 (1 us/tick -> 0.001 ms/tick)
        // shadow: [1000, 11000] -> [0.0, 10.0] ms
        // main:   [4000, 13000] -> [3.0, 12.0] ms (overlaps shadow by 7.0 ms!)
        // bad:    [9000, 5000]  -> inverted, skipped cleanly without underflow
        let ticks = [1000, 11000, 4000, 13000, 9000, 5000];
        let rep = decode_timestamp_ticks(7, 0, &tags, &ticks, 1_000.0, false);
        assert_eq!(rep.status, GpuTimingStatus::Ready);
        assert_eq!(rep.frame_seq, Some(7));
        assert_eq!(rep.passes.len(), 2);
        assert!((rep.passes[0].duration_ms - 10.0).abs() < 1e-9);
        assert!((rep.passes[1].duration_ms - 9.0).abs() < 1e-9);
        // Merged union = 12.0 ms, strictly less than naive sum 19.0 ms!
        assert!((rep.total_gpu_busy_ms.unwrap() - 12.0).abs() < 1e-9);

        // Non-positive period reports Unavailable with total_gpu_busy_ms == None and preserves metadata.
        let bad_period = decode_timestamp_ticks(7, 0, &tags, &ticks, 0.0, true);
        assert_eq!(bad_period.status, GpuTimingStatus::Unavailable);
        assert_eq!(bad_period.frame_seq, Some(7));
        assert_eq!(bad_period.view_index, Some(0));
        assert!(bad_period.truncated);
        assert_eq!(bad_period.total_gpu_busy_ms, None);
        assert!(bad_period.unavailable_reason.is_some());

        // All-inverted ticks report Unavailable with total_gpu_busy_ms == None.
        let all_bad =
            decode_timestamp_ticks(7, 0, &[("inv".to_string(), 0)], &[100, 50], 1_000.0, false);
        assert_eq!(all_bad.status, GpuTimingStatus::Unavailable);
        assert_eq!(all_bad.total_gpu_busy_ms, None);
    }

    fn empty_state() -> TimingState {
        TimingState {
            enabled: true,
            gpu_supported: true,
            gpu_unavailable_reason: None,
            period_ns: 1_000.0,
            warmup_frames: 0,
            frames_in_flight_policy: None,
            frame_seq: 0,
            sample_count: 0,
            last_report: None,
            latest_gpu_report: None,
            dropped_queue_reports: 0,
            skipped_slot_exhaustions: 0,
            ready_queue: VecDeque::new(),
            slots: Vec::new(),
            resolve_queue: None,
        }
    }

    fn make_report(seq: u64, view: usize) -> GpuTimingReport {
        decode_timestamp_ticks(
            seq,
            view,
            &[("main".to_string(), view)],
            &[0, 100],
            1_000.0,
            false,
        )
    }

    #[test]
    fn latest_gpu_report_is_monotonic_under_out_of_order_completion() {
        let r_2_0 = make_report(2, 0);
        let r_1_0 =
            decode_timestamp_ticks(1, 0, &[("main".to_string(), 0)], &[0, 200], 1_000.0, false);
        let r_2_1 =
            decode_timestamp_ticks(2, 1, &[("main".to_string(), 1)], &[0, 300], 1_000.0, false);

        let mut latest = None;
        update_latest_gpu_report(&mut latest, &r_2_0);
        assert_eq!(latest.as_ref().unwrap().frame_seq, Some(2));
        assert_eq!(latest.as_ref().unwrap().view_index, Some(0));

        // Out-of-order completion of frame 1 must NOT overwrite frame 2!
        update_latest_gpu_report(&mut latest, &r_1_0);
        assert_eq!(latest.as_ref().unwrap().frame_seq, Some(2));
        assert_eq!(latest.as_ref().unwrap().view_index, Some(0));

        // Newer view (2, 1) advances monotonically.
        update_latest_gpu_report(&mut latest, &r_2_1);
        assert_eq!(latest.as_ref().unwrap().frame_seq, Some(2));
        assert_eq!(latest.as_ref().unwrap().view_index, Some(1));
    }

    fn timing_renderer() -> super::super::Renderer {
        let cfg = super::super::RenderConfig {
            width: 32,
            height: 32,
            shadow_size: super::super::MIN_SHADOW_SIZE,
            backend: if cfg!(target_os = "macos") {
                super::super::BackendPref::Auto
            } else {
                super::super::BackendPref::Software
            },
        };
        super::super::Renderer::new_with_gpu_timestamps(cfg).unwrap()
    }

    #[test]
    fn waiting_slots_apply_backpressure_and_release_on_dropped_signal() {
        let mut r = timing_renderer();
        if !r.gpu_timestamps_supported() {
            return;
        }
        r.set_timing_enabled(true);
        // Simulate a slow producer without depending on callback scheduling.
        let mut pending = Vec::new();
        for i in 0..MAX_IN_FLIGHT_GPU_TIMING_SLOTS {
            let mut rec = r.timing.begin_submit(&r.device, i as u64 + 1, 3).unwrap();
            rec.truncated = true;
            let (send, drawn) = mpsc::channel();
            pending.push(send);
            let slot_idx = rec.slot_idx;
            r.timing.slots[slot_idx].state = SlotState::Waiting {
                submitted: rec.into_submitted(),
                drawn,
                discarded: false,
            };
        }
        assert!(r.timing.begin_submit(&r.device, 100, 3).is_none());
        assert_eq!(r.gpu_timing_skipped_count(), 1);
        assert_eq!(r.gpu_timing_dropped_count(), 0);
        drop(pending.remove(1));
        // An internal `begin_submit` harvest recycles slot 1 AND preserves the completed
        // Unavailable report in `ready_queue` for the next public `poll_gpu_timings()`.
        assert_eq!(
            r.timing.begin_submit(&r.device, 101, 3).unwrap().slot_idx,
            1
        );
        let reports = r.poll_gpu_timings();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].status, GpuTimingStatus::Unavailable);
        assert_eq!(reports[0].frame_seq, Some(2));
        assert_eq!(reports[0].view_index, Some(3));
        assert!(reports[0].truncated);
        assert_eq!(r.gpu_timing_dropped_count(), 0);
        assert_eq!(r.gpu_timing_skipped_count(), 1);
    }

    #[test]
    fn waiting_slot_drains_across_set_timing_enabled_false() {
        let mut r = timing_renderer();
        if !r.gpu_timestamps_supported() {
            return;
        }
        r.set_timing_enabled(true);
        let mut rec = r.timing.begin_submit(&r.device, 5, 2).unwrap();
        rec.truncated = true;
        let (send, drawn) = mpsc::channel();
        let slot_idx = rec.slot_idx;
        r.timing.slots[slot_idx].state = SlotState::Waiting {
            submitted: rec.into_submitted(),
            drawn,
            discarded: false,
        };
        r.set_timing_enabled(false);
        drop(send);
        let reports = r.poll_gpu_timings();
        assert!(matches!(r.timing.slots[slot_idx].state, SlotState::Idle));
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].status, GpuTimingStatus::Unavailable);
        assert_eq!(reports[0].frame_seq, Some(5));
        assert_eq!(reports[0].view_index, Some(2));
        assert!(reports[0].truncated);
        assert_eq!(r.gpu_timing_dropped_count(), 0);
        assert_eq!(r.gpu_timing_skipped_count(), 0);
    }

    #[test]
    fn rollback_aborted_frame_discards_in_flight_slot_and_prevents_duplicate_on_retry() {
        let mut r = timing_renderer();
        if !r.gpu_timestamps_supported() {
            return;
        }
        r.set_timing_enabled(true);

        // Prior committed frame 0 snapshot; aborted frame 1 submits view 0 (buffered),
        // view 1 (in-flight Waiting), and view 2 (in-flight Mapping).
        let prev_latest = Some(make_report(0, 0));
        r.timing.latest_gpu_report = prev_latest.clone();
        r.timing.record_ready_reports(vec![make_report(1, 0)]);
        assert_eq!(
            r.timing.latest_gpu_report.as_ref().unwrap().frame_seq,
            Some(1)
        );

        let rec_v1 = r.timing.begin_submit(&r.device, 1, 1).unwrap();
        let slot_v1 = rec_v1.slot_idx;
        let (tx_v1, drawn_v1) = mpsc::channel();
        r.timing.slots[slot_v1].state = SlotState::Waiting {
            submitted: rec_v1.into_submitted(),
            drawn: drawn_v1,
            discarded: false,
        };

        let mut rec_v2 = r.timing.begin_submit(&r.device, 1, 2).unwrap();
        let slot_v2 = rec_v2.slot_idx;
        assert_ne!(slot_v1, slot_v2);
        rec_v2.pass_tags.push(("main".to_string(), 2));
        QuerySlot::map_for_test(&mut r.timing.slots[slot_v2], rec_v2.into_submitted());

        r.timing.rollback_aborted_frame(1, prev_latest.clone());
        assert!(r.timing.ready_queue.is_empty());
        assert_eq!(r.timing.latest_gpu_report, prev_latest);
        assert!(matches!(
            r.timing.slots[slot_v1].state,
            SlotState::Waiting {
                discarded: true,
                ..
            }
        ));
        assert!(matches!(
            r.timing.slots[slot_v2].state,
            SlotState::Mapping {
                discarded: true,
                ..
            }
        ));

        // Complete view 1 (signal) and view 2 (async buffer map): both must recycle to Idle
        // cleanly without pushing to `ready_queue` or advancing `latest_gpu_report`.
        tx_v1.send(()).unwrap();
        r.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        r.timing.poll_harvest(&r.device);
        assert!(matches!(r.timing.slots[slot_v1].state, SlotState::Idle));
        assert!(matches!(r.timing.slots[slot_v2].state, SlotState::Idle));
        assert!(r.timing.ready_queue.is_empty());
        assert_eq!(r.timing.latest_gpu_report, prev_latest);

        // Retry frame_seq = 1, view 0 -> strictly one (1, 0) report and clean latest_gpu_report.
        r.timing.record_ready_reports(vec![make_report(1, 0)]);
        let drained = r.poll_gpu_timings();
        let keys: Vec<_> = drained
            .iter()
            .map(|rep| (rep.frame_seq.unwrap(), rep.view_index.unwrap()))
            .collect();
        assert_eq!(keys, vec![(1, 0)]);
        assert_eq!(r.timing.latest_gpu_report, Some(make_report(1, 0)));
    }

    impl QuerySlot {
        fn map_for_test(slot: &mut Self, submitted: SubmittedSlot) {
            TimingState::map(slot, submitted, false);
        }
    }

    #[test]
    fn ready_queue_preserves_multi_harvest_batches_sorts_and_survives_disable() {
        let mut state = empty_state();

        // Simulate three separate internal harvests arriving out of order across batches
        // (including multi-view frames) before the caller calls `poll_gpu_timings()`.
        state.record_ready_reports(vec![make_report(2, 0)]);
        state.record_ready_reports(vec![make_report(1, 1), make_report(1, 0)]);
        state.record_ready_reports(vec![make_report(2, 1), make_report(3, 0)]);

        // Latest snapshot stayed monotonically at (3, 0).
        let latest_before = state.latest_gpu_report.clone();
        assert_eq!(latest_before.as_ref().unwrap().frame_seq, Some(3));
        assert_eq!(latest_before.as_ref().unwrap().view_index, Some(0));

        // Disabling timing leaves buffered tail reports intact for draining.
        state.set_enabled(false);
        assert_eq!(
            state.snapshot_gpu_report(4, 0).status,
            GpuTimingStatus::Disabled
        );

        let drained = state.take_ready_reports();
        let keys: Vec<_> = drained
            .iter()
            .map(|r| (r.frame_seq.unwrap(), r.view_index.unwrap()))
            .collect();
        assert_eq!(keys, vec![(1, 0), (1, 1), (2, 0), (2, 1), (3, 0)]);
        assert_eq!(state.latest_gpu_report, latest_before);
        assert_eq!(state.dropped_queue_reports, 0);
        assert!(state.take_ready_reports().is_empty());
    }

    #[test]
    fn ready_queue_enforces_fifo_cap_counts_drops_and_preserves_monotonic_latest() {
        let mut state = empty_state();

        let total = (MAX_PENDING_GPU_TIMING_REPORTS as u64) + 7;
        for seq in 1..=total {
            state.record_ready_reports(vec![make_report(seq, 0)]);
        }
        assert_eq!(state.dropped_queue_reports, 7);
        assert_eq!(
            state.latest_gpu_report.as_ref().unwrap().frame_seq,
            Some(total)
        );

        let drained = state.take_ready_reports();
        assert_eq!(drained.len(), MAX_PENDING_GPU_TIMING_REPORTS);
        assert_eq!(drained.first().unwrap().frame_seq, Some(8));
        assert_eq!(drained.last().unwrap().frame_seq, Some(total));
        // Drop counter is cumulative across drains.
        assert_eq!(state.dropped_queue_reports, 7);

        // Out-of-order overflow must evict the minimum (frame_seq, view_index), NOT insertion head:
        // (2, 0) followed by (1, 0) then (3, 0)..=(65, 0) must evict (1, 0), retaining (2, 0)..=(65, 0).
        let mut ooo = empty_state();
        ooo.record_ready_reports(vec![make_report(2, 0)]);
        ooo.record_ready_reports(vec![make_report(1, 0)]);
        for seq in 3..=(MAX_PENDING_GPU_TIMING_REPORTS as u64 + 1) {
            ooo.record_ready_reports(vec![make_report(seq, 0)]);
        }
        assert_eq!(ooo.dropped_queue_reports, 1);
        // Incoming report older than the retained minimum is dropped without evicting (2, 0).
        ooo.record_ready_reports(vec![make_report(0, 0)]);
        assert_eq!(ooo.dropped_queue_reports, 2);
        let ooo_keys: Vec<_> = ooo
            .take_ready_reports()
            .into_iter()
            .map(|r| (r.frame_seq.unwrap(), r.view_index.unwrap()))
            .collect();
        assert_eq!(
            ooo_keys,
            (2..=(MAX_PENDING_GPU_TIMING_REPORTS as u64 + 1))
                .map(|s| (s, 0))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn active_submit_timing_caps_passes_and_marks_truncated_cleanly() {
        let mut renderer = timing_renderer();
        if !renderer.gpu_timestamps_supported() {
            return;
        }
        renderer.set_timing_enabled(true);
        let mut rec = renderer
            .timing
            .begin_submit(&renderer.device, 1, 0)
            .expect("idle slot");
        for i in 0..MAX_TIMED_PASSES_PER_SUBMIT {
            let writes = rec
                .next_pass_writes(format!("p{i}"), 0)
                .expect("within cap");
            assert_eq!(writes.beginning_of_pass_write_index, Some((i as u32) * 2));
            assert_eq!(writes.end_of_pass_write_index, Some((i as u32) * 2 + 1));
            assert!(!rec.truncated);
        }
        // Pass 65 exceeds cap -> returns None and marks truncated without exceeding QUERIES_PER_SLOT.
        assert!(rec.next_pass_writes("overflow", 0).is_none());
        assert!(rec.truncated);
        assert_eq!(rec.pass_tags.len(), MAX_TIMED_PASSES_PER_SUBMIT);
    }
}
