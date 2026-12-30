//! Opt-in bounded 2-slot overlapped CPU preparation and GPU rendering pipeline
//! for `scrim-platform` (Issue #218).
//!
//! Keeps serial rendering as the default on `DesktopRunner` while offering an
//! opt-in 2-slot pipeline for CPU-bound scenes:
//! - The **owning thread** retains `Sim`, `Bindings`, `LiveSession`, input
//!   callbacks, `winit::Window`, `wgpu::Surface`, `get_current_texture()`,
//!   `pre_present_notify()`, `queue.present()`, and surface reconfiguration.
//! - The **producer** fills a recycled `&mut Frame` slot alongside an owned
//!   immutable overlay payload `H: Send + 'static`, validates/bounds it into an
//!   [`OwnedPreparedFrame`], and hands it off to the worker.
//! - A single **render worker thread** owns `Renderer`, `FramePacer`, and the
//!   `Send` overlay renderer `O`, executing `Renderer::render_to_view_prepared_paced`
//!   and `overlay(&SnapshotOverlayContext<'_, H>)` with the exact matching
//!   overlay payload `H`, then returns the target token and recycled `Frame`
//!   slot to the owning thread.
//! - At most **one** render job is ever in flight on the worker while the
//!   owning thread prepares the **second** slot (strictly 2 `Frame` slots total).
//! - Exposes [`OverlappedFrameMetrics`] (including `sample_to_submit_ms` age,
//!   `prep_ms`, `render_and_pace_ms`, and `pre_sample_wait_ms`) and optional
//!   [`OverlapPacingPolicy::BoundedLatencyWait`] so callers can benchmark
//!   headroom and stay serial on GPU-bound hardware where overlap only adds
//!   submission age.

use crate::scene_scale::{
    SceneBlitter, resolve_scene_size, validate_blit_target, validate_scene_scale,
};
use scrim_core::Error;
use scrim_math::dmath;
use scrim_render::{
    Frame, FramePacer, MAX_IN_FLIGHT_FRAMES, OwnedPreparedFrame, Renderer, render_err,
};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Fixed number of reusable [`Frame`] slots managed by [`OverlappedRenderPipeline`].
pub const OVERLAP_FRAME_SLOTS: usize = 2;

/// Maximum configurable pre-sample wait or margin in milliseconds (`100 ms`).
pub const MAX_OVERLAP_WAIT_MS: f64 = 100.0;

/// Pre-sample pacing policy for [`OverlappedRenderPipeline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OverlapPacingPolicy {
    /// Start extracting and preparing the next frame immediately while the
    /// previous frame encodes and submits on the render worker. Maximizes CPU
    /// overlap on CPU-bound scenes at the cost of up to ~1 frame of additional
    /// sample-to-submit age.
    Immediate,
    /// Wait up to a bounded budget before sampling the next input:
    /// `wait_ms = clamp(prev.render_and_pace_ms - prev.prep_ms - margin_ms, 0.0, max_wait_ms)`.
    /// Wakes immediately if the in-flight worker completes early, reclaiming
    /// input latency whenever CPU preparation is shorter than render+pace time.
    BoundedLatencyWait {
        /// Safety margin subtracted from `prev.render_and_pace_ms - prev.prep_ms`
        /// (default `0.4` ms).
        margin_ms: f64,
        /// Hard upper bound on the pre-sample wait (default `16.67` ms).
        max_wait_ms: f64,
    },
}

impl Default for OverlapPacingPolicy {
    fn default() -> Self {
        Self::BoundedLatencyWait {
            margin_ms: 0.4,
            max_wait_ms: 16.67,
        }
    }
}

/// Configuration for [`OverlappedRenderPipeline`] and opt-in overlapped desktop runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlapConfig {
    /// Bounded GPU submission window passed to [`FramePacer::new`]
    /// (`1..=MAX_IN_FLIGHT_FRAMES`, default `2`).
    pub max_in_flight: usize,
    /// Pre-sample latency pacing policy.
    pub pacing: OverlapPacingPolicy,
}

impl Default for OverlapConfig {
    fn default() -> Self {
        Self {
            max_in_flight: 2,
            pacing: OverlapPacingPolicy::default(),
        }
    }
}

impl OverlapConfig {
    /// Validates pacing bounds and GPU in-flight window.
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_in_flight == 0 || self.max_in_flight > MAX_IN_FLIGHT_FRAMES {
            return Err(render_err(format!(
                "OverlapConfig::max_in_flight={} must be in 1..={MAX_IN_FLIGHT_FRAMES}",
                self.max_in_flight
            )));
        }
        if let OverlapPacingPolicy::BoundedLatencyWait {
            margin_ms,
            max_wait_ms,
        } = self.pacing
        {
            if !margin_ms.is_finite() || !(0.0..=MAX_OVERLAP_WAIT_MS).contains(&margin_ms) {
                return Err(render_err(format!(
                    "OverlapPacingPolicy::margin_ms={margin_ms} must be finite in 0.0..={MAX_OVERLAP_WAIT_MS}"
                )));
            }
            if !max_wait_ms.is_finite() || !(0.0..=MAX_OVERLAP_WAIT_MS).contains(&max_wait_ms) {
                return Err(render_err(format!(
                    "OverlapPacingPolicy::max_wait_ms={max_wait_ms} must be finite in 0.0..={MAX_OVERLAP_WAIT_MS}"
                )));
            }
        }
        Ok(())
    }
}

/// Computes the deterministic pre-sample wait budget (in milliseconds) for the
/// next frame from `policy` and the previous frame's [`OverlappedFrameMetrics`].
pub fn compute_pre_sample_wait_ms(
    policy: OverlapPacingPolicy,
    last_metrics: Option<OverlappedFrameMetrics>,
) -> f64 {
    match (policy, last_metrics) {
        (OverlapPacingPolicy::Immediate, _) | (_, None) => 0.0,
        (
            OverlapPacingPolicy::BoundedLatencyWait {
                margin_ms,
                max_wait_ms,
            },
            Some(prev),
        ) => {
            if !prev.render_and_pace_ms.is_finite()
                || !prev.prep_ms.is_finite()
                || !margin_ms.is_finite()
                || !max_wait_ms.is_finite()
                || max_wait_ms <= 0.0
            {
                return 0.0;
            }
            let raw = prev.render_and_pace_ms - prev.prep_ms - margin_ms;
            if !raw.is_finite() || raw <= 0.0 {
                0.0
            } else {
                dmath::min_f64(raw, max_wait_ms)
            }
        }
    }
}

/// Per-frame throughput and input-age telemetry emitted when an overlapped frame
/// finishes GPU and overlay submission on the render worker.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OverlappedFrameMetrics {
    /// Simulation tick stored in the submitted `Frame`.
    pub frame_tick: u64,
    /// Full producer wall-clock duration from `sample_start` through fixed-step
    /// simulation, extraction, and [`OwnedPreparedFrame::prepare`] (ms).
    pub prep_ms: f64,
    /// Worker wall-clock duration for `render_to_view_prepared_paced`, post-tonemap
    /// overlay submission, and overlay-inclusive `FramePacer::pace` (ms).
    pub render_and_pace_ms: f64,
    /// Actual pre-sample pacing wait slept before sampling this frame (ms).
    pub pre_sample_wait_ms: f64,
    /// End-to-end age from producer sample start (`Instant` before sim/extract)
    /// to returning from HUD/overlay submission (ms).
    pub sample_to_submit_ms: f64,
}

/// Borrowed post-tonemap presentation target and immutable frame-matched overlay
/// payload `H` passed to overlapped overlay callbacks on the render worker thread.
///
/// Because `payload` is captured atomically alongside the `Frame` at the same
/// [`crate::ExtractContext`] tick and presentation fraction, the overlay rendered
/// on Frame `N` can never observe Frame `N + 1`'s simulation state while Frame
/// `N + 1` prepares in parallel on the main thread.
#[non_exhaustive]
pub struct SnapshotOverlayContext<'a, H> {
    /// Device owning [`Self::view`].
    pub device: &'a wgpu::Device,
    /// Queue paired with [`Self::device`]; `render_to_view_prepared_paced` has already submitted.
    pub queue: &'a wgpu::Queue,
    /// Default view of the target texture (`RENDER_ATTACHMENT`).
    pub view: &'a wgpu::TextureView,
    /// Target texture format matching `Renderer::from_device`.
    pub format: wgpu::TextureFormat,
    /// Physical target width in pixels matching `view`.
    pub width: u32,
    /// Physical target height in pixels matching `view`.
    pub height: u32,
    /// Simulation tick recorded in the rendered `Frame`.
    pub frame_tick: u64,
    /// Immutable overlay snapshot captured alongside the rendered `Frame`.
    pub payload: &'a H,
}

/// Render target token owned by the producer/surface thread and loaned to the
/// render worker for one overlapped submission.
pub trait OverlappedTarget: Send + 'static {
    /// Creates the default `wgpu::TextureView` rendered to by `Renderer` and the overlay.
    fn create_view(&self) -> wgpu::TextureView;
    /// Target format matching `Renderer::from_device`.
    fn format(&self) -> wgpu::TextureFormat;
    /// Target physical width in pixels.
    fn width(&self) -> u32;
    /// Target physical height in pixels.
    fn height(&self) -> u32;
}

/// Offscreen `wgpu::Texture` target token for display-free overlapped throughput
/// tests, offscreen recordings, and Lavapipe parity verification.
#[derive(Debug)]
pub struct OffscreenTarget {
    pub texture: wgpu::Texture,
    pub format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
}

impl OverlappedTarget for OffscreenTarget {
    fn create_view(&self) -> wgpu::TextureView {
        self.texture
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    #[inline]
    fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    #[inline]
    fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    fn height(&self) -> u32 {
        self.height
    }
}

struct RenderJob<T, H> {
    prepared: OwnedPreparedFrame,
    payload: H,
    target: T,
    sample_start: Instant,
    prep_ms: f64,
    pre_sample_wait_ms: f64,
}

// Keep `RenderJob` inline so `sync_channel(1)` stores the single in-flight slot
// without a per-frame heap allocation; `DrainGpu` is only sent on resize/teardown.
#[allow(clippy::large_enum_variant)]
enum WorkerMsg<T, H> {
    Render(RenderJob<T, H>),
    DrainGpu { release_scene: bool },
}

struct CompletedJob<T> {
    target: T,
    frame: Frame,
    metrics: OverlappedFrameMetrics,
    result: Result<(), Error>,
    worker_exiting: bool,
}

/// Bounded 2-slot overlapped CPU-preparation / GPU-submission pipeline.
///
/// Manages exactly [`OVERLAP_FRAME_SLOTS`] (`2`) reusable [`Frame`] slots and a
/// single dedicated render worker thread with at most one render job in flight.
/// On [`Drop`], signals the worker to exit, drains pending GPU work, and joins
/// the thread cleanly.
pub struct OverlappedRenderPipeline<T: OverlappedTarget, H: Send + 'static> {
    cfg: OverlapConfig,
    scene_scale: f32,
    device: wgpu::Device,
    free_slots: Vec<Frame>,
    in_flight: bool,
    worker_failed: bool,
    last_metrics: Option<OverlappedFrameMetrics>,
    job_tx: Option<mpsc::SyncSender<WorkerMsg<T, H>>>,
    done_rx: mpsc::Receiver<CompletedJob<T>>,
    drain_rx: mpsc::Receiver<Result<(), Error>>,
    worker: Option<JoinHandle<()>>,
}

impl<T: OverlappedTarget, H: Send + 'static> OverlappedRenderPipeline<T, H> {
    /// Spawns a single bounded render worker owning `renderer`, `FramePacer`, and
    /// `overlay`, paired with two reusable [`Frame`] slots on the calling thread.
    ///
    /// Uses `renderer.device()` and `renderer.queue()` directly so the 3D render
    /// pass, post-tonemap overlay pass, and GPU pacer are guaranteed to share the
    /// same `wgpu::Device` and `wgpu::Queue`.
    pub fn new<O>(renderer: Renderer, cfg: OverlapConfig, overlay: O) -> Result<Self, Error>
    where
        O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    {
        Self::with_scene_scale(renderer, cfg, 1.0, overlay)
    }

    /// Spawns a bounded 2-slot overlapped pipeline with an opt-in 3D scene
    /// scale in `(0.0, 1.0]` (`E-USAGE` otherwise), keeping
    /// [`SnapshotOverlayContext`] at native target resolution. Rounded 1:1
    /// sizes render directly and drop any cached scene target; scaled frames
    /// render in target format and clear-blit (`blend: None`) before `overlay`.
    pub fn with_scene_scale<O>(
        mut renderer: Renderer,
        cfg: OverlapConfig,
        scene_scale: f32,
        mut overlay: O,
    ) -> Result<Self, Error>
    where
        O: FnMut(&SnapshotOverlayContext<'_, H>) -> Result<(), Error> + Send + 'static,
    {
        let scene_scale = validate_scene_scale(scene_scale)?;
        cfg.validate()?;
        let owner_device = renderer.device().clone();
        let device = owner_device.clone();
        let queue = renderer.queue().clone();
        let mut pacer = FramePacer::new(cfg.max_in_flight)?;
        let mut blitter = SceneBlitter::new();

        let (job_tx, job_rx) = mpsc::sync_channel::<WorkerMsg<T, H>>(1);
        let (done_tx, done_rx) = mpsc::channel::<CompletedJob<T>>();
        let (drain_tx, drain_rx) = mpsc::channel::<Result<(), Error>>();

        let worker = thread::Builder::new()
            .name("scrim-overlap-render".to_string())
            .spawn(move || {
                while let Ok(msg) = job_rx.recv() {
                    match msg {
                        WorkerMsg::Render(job) => {
                            let t_render = Instant::now();
                            let frame_tick = job.prepared.frame().tick;
                            let mut submit_done: Option<Instant> = None;
                            let mut panicked = false;
                            let result = match std::panic::catch_unwind(
                                std::panic::AssertUnwindSafe(|| -> Result<(), Error> {
                                    let format = job.target.format();
                                    if format != renderer.target_format() {
                                        return Err(render_err(format!(
                                            "OverlappedTarget format {format:?} does not match Renderer target format {:?}",
                                            renderer.target_format()
                                        )));
                                    }
                                    let view = job.target.create_view();
                                    let width = job.target.width();
                                    let height = job.target.height();
                                    let (scene_w, scene_h) =
                                        resolve_scene_size(width, height, scene_scale);
                                    let (sub, blit_sub) = if scene_w == 0
                                        || scene_h == 0
                                        || (scene_w == width && scene_h == height)
                                    {
                                        blitter.drop_target();
                                        let sub = renderer.render_to_view_prepared_paced(
                                            &job.prepared.as_prepared(),
                                            &view,
                                            width,
                                            height,
                                        )?;
                                        (sub, None)
                                    } else {
                                        validate_blit_target(&device, &view, format, width, height)?;
                                        let scene_view = blitter
                                            .prepare_target(&device, format, scene_w, scene_h)?;
                                        let sub = renderer.render_to_view_prepared_paced(
                                            &job.prepared.as_prepared(),
                                            scene_view,
                                            scene_w,
                                            scene_h,
                                        )?;
                                        let blit_sub =
                                            match blitter.blit(&device, &queue, &view, format) {
                                                Ok(blit_sub) => blit_sub,
                                                Err(err) => {
                                                    // Drain already-submitted 3D scene work before
                                                    // returning the failed target to be dropped on
                                                    // the owning thread.
                                                    let _ = pacer.pace(&device, sub);
                                                    let _ =
                                                        drain_device_and_pacer(&mut pacer, &device);
                                                    return Err(err);
                                                }
                                            };
                                        (sub, blit_sub)
                                    };
                                    let scene_sub = blit_sub.or(sub);
                                    let ctx = SnapshotOverlayContext {
                                        device: &device,
                                        queue: &queue,
                                        view: &view,
                                        format,
                                        width,
                                        height,
                                        frame_tick,
                                        payload: &job.payload,
                                    };
                                    let overlay_res = overlay(&ctx);
                                    // Submit a zero-command trailing fence so `FramePacer` tracks
                                    // the 3D pass, optional scene-scale blit, and every post-3D
                                    // overlay submission (including `max_in_flight == 1`).
                                    let pace_sub = match &overlay_res {
                                        Ok(()) => {
                                            let tail = queue.submit(std::iter::empty());
                                            #[cfg(not(target_family = "wasm"))]
                                            if tail.is_none() && device.as_core().is_some() {
                                                let _ = pacer.pace(&device, scene_sub);
                                                let _ = drain_device_and_pacer(&mut pacer, &device);
                                                return Err(render_err(
                                                    "overlapped overlay trailing queue fence failed without returning a submission index",
                                                ));
                                            }
                                            tail.or(scene_sub)
                                        }
                                        Err(_) => scene_sub,
                                    };
                                    submit_done = Some(Instant::now());
                                    match overlay_res {
                                        Ok(()) => {
                                            if let Err(err) = pacer.pace(&device, pace_sub) {
                                                let _ = drain_device_and_pacer(&mut pacer, &device);
                                                return Err(err);
                                            }
                                            Ok(())
                                        }
                                        Err(err) => {
                                            // Drain already-submitted 3D/blit/overlay GPU work
                                            // before returning the failed target to be dropped on
                                            // the owning thread.
                                            let _ = pacer.pace(&device, pace_sub);
                                            let _ = drain_device_and_pacer(&mut pacer, &device);
                                            Err(err)
                                        }
                                    }
                                }),
                            ) {
                                Ok(res) => res,
                                Err(payload) => {
                                    panicked = true;
                                    // Always drain submitted 3D + blit + partial overlay work
                                    // before returning `job.target` to drop on the owning thread.
                                    let _ = drain_device_and_pacer(&mut pacer, &device);
                                    let msg = panic_payload_message(payload.as_ref());
                                    Err(render_err(format!(
                                        "overlapped render worker panicked: {msg}"
                                    )))
                                }
                            };
                            let end = Instant::now();
                            let submit_end = submit_done.unwrap_or(end);
                            let render_and_pace_ms =
                                end.saturating_duration_since(t_render).as_secs_f64() * 1000.0;
                            let sample_to_submit_ms = submit_end
                                .saturating_duration_since(job.sample_start)
                                .as_secs_f64()
                                * 1000.0;
                            // Release PreparedFrame and return the owned Frame slot ONLY after
                            // the consumer finished using it.
                            let frame = job.prepared.into_frame();
                            let metrics = OverlappedFrameMetrics {
                                frame_tick,
                                prep_ms: job.prep_ms,
                                render_and_pace_ms,
                                pre_sample_wait_ms: job.pre_sample_wait_ms,
                                sample_to_submit_ms,
                            };
                            if done_tx
                                .send(CompletedJob {
                                    target: job.target,
                                    frame,
                                    metrics,
                                    result,
                                    worker_exiting: panicked,
                                })
                                .is_err()
                                || panicked
                            {
                                break;
                            }
                        }
                        WorkerMsg::DrainGpu { release_scene } => {
                            let res = drain_device_and_pacer(&mut pacer, &device);
                            if release_scene {
                                blitter.drop_target();
                            }
                            if drain_tx.send(res).is_err() {
                                break;
                            }
                        }
                    }
                }
                let _ = drain_device_and_pacer(&mut pacer, &device);
            })
            .map_err(|e| render_err(format!("failed to spawn overlapped render worker: {e}")))?;

        let mut free_slots = Vec::with_capacity(OVERLAP_FRAME_SLOTS);
        for _ in 0..OVERLAP_FRAME_SLOTS {
            free_slots.push(Frame::default());
        }

        Ok(Self {
            cfg,
            scene_scale,
            device: owner_device,
            free_slots,
            in_flight: false,
            worker_failed: false,
            last_metrics: None,
            job_tx: Some(job_tx),
            done_rx,
            drain_rx,
            worker: Some(worker),
        })
    }

    /// Returns the active [`OverlapConfig`].
    #[inline]
    pub fn config(&self) -> OverlapConfig {
        self.cfg
    }

    /// Returns the validated 3D scene render scale in `(0.0, 1.0]`.
    #[inline]
    pub fn scene_scale(&self) -> f32 {
        self.scene_scale
    }

    /// Returns `true` when one frame is currently encoding/submitting on the worker.
    #[inline]
    pub fn has_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Number of recycled [`Frame`] slots currently free on the producer thread
    /// (`2` when idle, `1` while one job is in flight, `0` while preparing slot 2
    /// in parallel with slot 1).
    #[inline]
    pub fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    /// Metrics from the most recently succeeded render job, if any.
    #[inline]
    pub fn last_metrics(&self) -> Option<OverlappedFrameMetrics> {
        self.last_metrics
    }

    /// Waits up to the configured pre-sample latency budget before sampling the
    /// next input. If the in-flight worker completes early, wakes immediately,
    /// recycles its `Frame` slot, and invokes `on_completed(target, metrics)`.
    ///
    /// Returns the actual wait duration in milliseconds (`0.0` when idle or
    /// under [`OverlapPacingPolicy::Immediate`]).
    pub fn wait_pacing_budget(
        &mut self,
        mut on_completed: impl FnMut(T, OverlappedFrameMetrics),
    ) -> Result<f64, Error> {
        if !self.in_flight {
            return Ok(0.0);
        }
        let budget_ms = compute_pre_sample_wait_ms(self.cfg.pacing, self.last_metrics);
        if budget_ms <= 0.0 {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let timeout = Duration::from_secs_f64(budget_ms / 1000.0);
        match self.done_rx.recv_timeout(timeout) {
            Ok(completed) => {
                let waited = t0.elapsed().as_secs_f64() * 1000.0;
                self.finish_completed(completed, &mut on_completed)?;
                Ok(waited)
            }
            Err(RecvTimeoutError::Timeout) => Ok(t0.elapsed().as_secs_f64() * 1000.0),
            Err(RecvTimeoutError::Disconnected) => {
                self.in_flight = false;
                self.retire_failed_worker();
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                Err(render_err(
                    "overlapped render worker thread terminated unexpectedly",
                ))
            }
        }
    }

    /// Checks out a recycled [`Frame`] slot (cleared via [`Frame::clear_for_reuse`]
    /// while preserving `Vec` capacities). Fails loudly if both slots are already
    /// checked out.
    pub fn take_slot(&mut self) -> Result<Frame, Error> {
        let mut slot = self.free_slots.pop().ok_or_else(|| {
            render_err(format!(
                "all {OVERLAP_FRAME_SLOTS} overlapped Frame slots are in use; drain or return a slot first"
            ))
        })?;
        slot.clear_for_reuse();
        Ok(slot)
    }

    /// Returns an unused [`Frame`] slot (for example, when a frame is skipped on
    /// `0x0`, `Outdated`, `Lost`, `Timeout`, `Occluded`, or extraction error).
    pub fn return_unused_slot(&mut self, mut frame: Frame) {
        if self.free_slots.len() < OVERLAP_FRAME_SLOTS {
            frame.clear_for_reuse();
            self.free_slots.push(frame);
        }
    }

    /// Waits for the single in-flight render job (if any), recycles its [`Frame`]
    /// slot, records [`OverlappedFrameMetrics`] on success (leaving prior metrics
    /// unpoisoned on error), propagates any render/overlay error (dropping `target`
    /// on the calling thread), and invokes `on_completed(target, metrics)` on success.
    pub fn drain_in_flight(
        &mut self,
        mut on_completed: impl FnMut(T, OverlappedFrameMetrics),
    ) -> Result<(), Error> {
        if !self.in_flight {
            return Ok(());
        }
        match self.done_rx.recv() {
            Ok(completed) => self.finish_completed(completed, &mut on_completed),
            Err(_) => {
                self.in_flight = false;
                self.retire_failed_worker();
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                Err(render_err(
                    "overlapped render worker thread terminated unexpectedly",
                ))
            }
        }
    }

    /// Dispatches a validated [`OwnedPreparedFrame`] and its frame-matched
    /// immutable overlay `payload` to the render worker.
    ///
    /// Pass `prep_ms` covering the full producer pre-dispatch work starting at
    /// `sample_start` (simulation stepping + extraction + `OwnedPreparedFrame::prepare`)
    /// so [`OverlapPacingPolicy::BoundedLatencyWait`] never oversleeps.
    ///
    /// Requires `!self.has_in_flight()` (call [`Self::drain_in_flight`] before
    /// acquiring the next target and dispatching). On send failure, recycles the
    /// `Frame` slot before returning `Err`.
    pub fn dispatch(
        &mut self,
        prepared: OwnedPreparedFrame,
        payload: H,
        target: T,
        sample_start: Instant,
        prep_ms: f64,
        pre_sample_wait_ms: f64,
    ) -> Result<(), Error> {
        if self.in_flight {
            self.return_unused_slot(prepared.into_frame());
            return Err(render_err(
                "cannot dispatch a second overlapped frame while one is still in flight; call drain_in_flight first",
            ));
        }
        let Some(tx) = &self.job_tx else {
            self.return_unused_slot(prepared.into_frame());
            return Err(render_err(
                "overlapped render pipeline is already shut down",
            ));
        };
        let job = RenderJob {
            prepared,
            payload,
            target,
            sample_start,
            prep_ms,
            pre_sample_wait_ms,
        };
        if let Err(mpsc::SendError(WorkerMsg::Render(returned))) = tx.send(WorkerMsg::Render(job)) {
            self.return_unused_slot(returned.prepared.into_frame());
            self.retire_failed_worker();
            return Err(render_err(
                "overlapped render worker thread terminated unexpectedly",
            ));
        }
        self.in_flight = true;
        Ok(())
    }

    /// Drains any in-flight render job and then waits until the GPU finishes all
    /// submitted 3D, scene-scale blit, and overlay work (`FramePacer::drain` +
    /// `device.poll`).
    ///
    /// Call before swapchain resize (`surface.configure`), surface recreation,
    /// occlusion/minimize teardown, or offscreen target destruction.
    pub fn drain_gpu(
        &mut self,
        on_completed: impl FnMut(T, OverlappedFrameMetrics),
    ) -> Result<(), Error> {
        self.drain_gpu_inner(on_completed, false)
    }

    #[cfg(feature = "window")]
    pub(crate) fn drain_gpu_and_release_scene(
        &mut self,
        on_completed: impl FnMut(T, OverlappedFrameMetrics),
    ) -> Result<(), Error> {
        self.drain_gpu_inner(on_completed, true)
    }

    fn drain_gpu_inner(
        &mut self,
        on_completed: impl FnMut(T, OverlappedFrameMetrics),
        release_scene: bool,
    ) -> Result<(), Error> {
        let in_flight_res = self.drain_in_flight(on_completed);
        let gpu_res = if let Some(tx) = &self.job_tx {
            if tx.send(WorkerMsg::DrainGpu { release_scene }).is_ok() {
                self.drain_rx.recv().unwrap_or_else(|_| {
                    self.retire_failed_worker();
                    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                    Err(render_err(
                        "overlapped render worker thread terminated while draining GPU",
                    ))
                })
            } else {
                self.retire_failed_worker();
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                Err(render_err(
                    "overlapped render worker thread terminated while draining GPU",
                ))
            }
        } else {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            if self.worker_failed {
                Err(render_err(
                    "overlapped render worker thread terminated while draining GPU",
                ))
            } else {
                Ok(())
            }
        };
        in_flight_res.and(gpu_res)
    }

    fn retire_failed_worker(&mut self) {
        self.worker_failed = true;
        self.job_tx = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }

    fn finish_completed(
        &mut self,
        completed: CompletedJob<T>,
        on_completed: &mut impl FnMut(T, OverlappedFrameMetrics),
    ) -> Result<(), Error> {
        self.in_flight = false;
        self.return_unused_slot(completed.frame);
        if completed.worker_exiting {
            self.retire_failed_worker();
        }
        match completed.result {
            Ok(()) => {
                self.last_metrics = Some(completed.metrics);
                on_completed(completed.target, completed.metrics);
                Ok(())
            }
            Err(err) => {
                drop(completed.target);
                Err(err)
            }
        }
    }
}

impl<T: OverlappedTarget, H: Send + 'static> Drop for OverlappedRenderPipeline<T, H> {
    fn drop(&mut self) {
        if self.in_flight {
            let _ = self.drain_in_flight(|target, _| drop(target));
        }
        // Close channel so worker drains GPU and exits cleanly.
        self.job_tx = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        // Defense in depth: ensure GPU is idle even if the worker exited early.
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn drain_device_and_pacer(pacer: &mut FramePacer, device: &wgpu::Device) -> Result<(), Error> {
    pacer.drain(device)?;
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|e| {
            render_err(format!(
                "wgpu device poll failed while draining overlapped GPU work: {e}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_config_validation_and_pre_sample_wait_math() {
        assert!(OverlapConfig::default().validate().is_ok());
        assert_eq!(
            OverlapConfig {
                max_in_flight: 0,
                ..OverlapConfig::default()
            }
            .validate()
            .unwrap_err()
            .code,
            "E-RENDER"
        );
        assert_eq!(
            OverlapConfig {
                max_in_flight: MAX_IN_FLIGHT_FRAMES + 1,
                ..OverlapConfig::default()
            }
            .validate()
            .unwrap_err()
            .code,
            "E-RENDER"
        );
        for bad in [-0.1, f64::NAN, f64::INFINITY, MAX_OVERLAP_WAIT_MS + 1.0] {
            assert_eq!(
                OverlapConfig {
                    max_in_flight: 2,
                    pacing: OverlapPacingPolicy::BoundedLatencyWait {
                        margin_ms: bad,
                        max_wait_ms: 16.67,
                    },
                }
                .validate()
                .unwrap_err()
                .code,
                "E-RENDER"
            );
            assert_eq!(
                OverlapConfig {
                    max_in_flight: 2,
                    pacing: OverlapPacingPolicy::BoundedLatencyWait {
                        margin_ms: 0.4,
                        max_wait_ms: bad,
                    },
                }
                .validate()
                .unwrap_err()
                .code,
                "E-RENDER"
            );
        }

        let policy = OverlapPacingPolicy::BoundedLatencyWait {
            margin_ms: 0.4,
            max_wait_ms: 16.67,
        };
        assert_eq!(compute_pre_sample_wait_ms(policy, None), 0.0);
        assert_eq!(
            compute_pre_sample_wait_ms(
                OverlapPacingPolicy::Immediate,
                Some(OverlappedFrameMetrics {
                    render_and_pace_ms: 15.0,
                    prep_ms: 5.0,
                    ..OverlappedFrameMetrics::default()
                })
            ),
            0.0
        );
        // 15.0 - 10.0 - 0.4 = 4.6 ms
        let w1 = compute_pre_sample_wait_ms(
            policy,
            Some(OverlappedFrameMetrics {
                render_and_pace_ms: 15.0,
                prep_ms: 10.0,
                ..OverlappedFrameMetrics::default()
            }),
        );
        assert!((w1 - 4.6).abs() < 1e-9, "expected 4.6 ms, got {w1}");
        // Negative diff clamps to 0.0 ms.
        assert_eq!(
            compute_pre_sample_wait_ms(
                policy,
                Some(OverlappedFrameMetrics {
                    render_and_pace_ms: 8.0,
                    prep_ms: 10.0,
                    ..OverlappedFrameMetrics::default()
                })
            ),
            0.0
        );
        // Excess diff clamps to max_wait_ms (16.67 ms).
        assert_eq!(
            compute_pre_sample_wait_ms(
                policy,
                Some(OverlappedFrameMetrics {
                    render_and_pace_ms: 40.0,
                    prep_ms: 2.0,
                    ..OverlappedFrameMetrics::default()
                })
            ),
            16.67
        );
    }
}
