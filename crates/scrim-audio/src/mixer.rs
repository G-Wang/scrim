//! Fixed-rate (`48_000` Hz, `256`-sample block) zero-allocation deterministic
//! audio mixer, voice governance, click-free declick tails, streaming signal QA
//! accumulator, hash-invisible [`AudioSink`] / [`AudioCursor`] observation API,
//! and canonical `SAUD` v1 binary checkpoint codec.

use scrim_core::glam::Vec3;
use scrim_core::{Entity, Error};
use scrim_math::dmath;
use scrim_math::rng::Rng;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Weak};

use crate::audio_err;
use crate::bank::{AudioBank, ClipId, ClipSource};
use crate::types::{
    AudioBus, AudioConfig, AudioEvent, AudioEventKind, AudioStats, AudioTelemetry, BLOCK_SAMPLES,
    BLOCK_STEREO_SAMPLES, Cue, DECLICK_SAMPLES, DropReason, Listener, MAX_AUDIO_COORD,
    MAX_BANK_CLIPS, MAX_BANK_PCM_SAMPLES, MAX_CLIP_NAME_BYTES, MAX_DECLICK_TAILS,
    MAX_PCM_AMPLITUDE, MAX_PCM_SAMPLES_PER_CLIP, MAX_VOICES, MAX_WAV_FRAMES, NUM_BUSES,
    SAMPLE_RATE_HZ, Waveform, canon_f32, canon_f64, canon_vec3, flush_f32, flush_f64,
};

/// Binary snapshot magic header for opaque `"audio::state"`.
pub const SAUD_MAGIC: [u8; 4] = *b"SAUD";
/// Current canonical `SAUD` binary format version.
pub const SAUD_VERSION: u32 = 1;
/// Hard cap on tracked ECS emitter-to-voice bindings in a snapshot.
pub const MAX_TRACKED_EMITTERS: usize = 4_096;
/// Hard cap on tracked per-clip cooldown entries in a snapshot.
pub const MAX_TRACKED_COOLDOWNS: usize = MAX_BANK_CLIPS;
/// Hard cap on pending lifecycle events drained per tick.
pub const MAX_PENDING_EVENTS: usize = 512;
/// Fixed number of 0.5-LU bins covering `[-70.0, +10.0]` LUFS for ITU-R BS.1770-4 relative gating.
pub const LUFS_HIST_BINS: usize = 160;
/// 100 ms sub-block frame count at `48_000` Hz (4 sub-blocks = 400 ms gating block).
pub const LUFS_SUB_BLOCK_FRAMES: u32 = 4_800;
/// Default sample-to-sample step threshold considered a discontinuity click.
pub const DEFAULT_CLICK_STEP_THRESHOLD: f32 = 0.25;
/// RMS threshold (`-80 dBFS`) below which a 256-sample block counts as silent.
pub const SILENCE_BLOCK_RMS_THRESHOLD: f32 = 1e-4;
/// Floor in dBFS/LUFS used when signal energy is zero.
pub const DB_FLOOR: f32 = -240.0;
/// Number of recent mixed blocks retained in the transient, hash-invisible tap ring.
pub const TAP_RING_BLOCKS: usize = 64;

/// Stable handle referencing a live voice slot and its monotonic generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VoiceHandle {
    pub slot: u16,
    pub generation: u64,
}

/// Persisted ECS emitter-to-voice binding tracking both voice handle and triggered `clip_id`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EmitterBinding {
    pub handle: VoiceHandle,
    pub clip_id: u32,
}

/// Deterministic caller-owned sink receiving each mixed `48_000` Hz stereo block.
///
/// Sinks are purely observational and NEVER feed back into [`AudioState`] or `Sim::hash()`.
pub trait AudioSink {
    fn on_block(&mut self, block_index: u64, interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES]);
}

/// No-op sink used for headless mixing and benchmarking.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullSink;

impl AudioSink for NullSink {
    #[inline]
    fn on_block(&mut self, _block_index: u64, _interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES]) {}
}

/// Bounded in-memory stereo `f32` capture sink (interleaved `L, R` at `48_000` Hz).
#[derive(Clone, Debug)]
pub struct VecSink {
    pub samples: Vec<f32>,
    pub max_frames: usize,
    pub blocks_received: u64,
    pub dropped_frames: u64,
}

impl Default for VecSink {
    fn default() -> Self {
        Self::with_max_frames(MAX_WAV_FRAMES)
    }
}

impl VecSink {
    /// Creates a stereo capture sink capped at `max_frames` frames (clamped to `MAX_WAV_FRAMES`).
    pub fn with_max_frames(max_frames: usize) -> Self {
        Self {
            samples: Vec::new(),
            max_frames: max_frames.min(MAX_WAV_FRAMES),
            blocks_received: 0,
            dropped_frames: 0,
        }
    }

    #[inline]
    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.blocks_received = 0;
        self.dropped_frames = 0;
    }

    /// Encodes all captured stereo frames into a deterministic 48 kHz PCM16 LE WAV buffer.
    pub fn to_wav_pcm16_le(&self) -> Result<Vec<u8>, Error> {
        crate::qa::encode_wav_pcm16_le(&self.samples)
    }
}

impl AudioSink for VecSink {
    fn on_block(&mut self, _block_index: u64, interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES]) {
        self.blocks_received = self.blocks_received.saturating_add(1);
        let cur_frames = self.samples.len() / 2;
        if cur_frames >= self.max_frames {
            self.dropped_frames = self.dropped_frames.saturating_add(BLOCK_SAMPLES as u64);
            return;
        }
        let avail_frames = (self.max_frames - cur_frames).min(BLOCK_SAMPLES);
        self.samples
            .extend_from_slice(&interleaved_stereo[..avail_frames * 2]);
        if avail_frames < BLOCK_SAMPLES {
            self.dropped_frames = self
                .dropped_frames
                .saturating_add((BLOCK_SAMPLES - avail_frames) as u64);
        }
    }
}

/// Convenience WAV capture sink that records stereo frames and exports canonical PCM16 LE WAV bytes.
#[derive(Clone, Debug, Default)]
pub struct WavBufSink {
    inner: VecSink,
}

impl WavBufSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_frames(max_frames: usize) -> Self {
        Self {
            inner: VecSink::with_max_frames(max_frames),
        }
    }

    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.inner.samples
    }

    #[inline]
    pub fn frames(&self) -> usize {
        self.inner.frames()
    }

    #[inline]
    pub fn dropped_frames(&self) -> u64 {
        self.inner.dropped_frames
    }

    pub fn into_wav_pcm16_le(&self) -> Result<Vec<u8>, Error> {
        self.inner.to_wav_pcm16_le()
    }
}

impl AudioSink for WavBufSink {
    fn on_block(&mut self, block_index: u64, interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES]) {
        self.inner.on_block(block_index, interleaved_stereo);
    }
}

/// Summary returned by [`AudioCursor::drain_ring`] / [`AudioCursor::drain_sim`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrainStats {
    pub blocks_read: u64,
    pub blocks_missed: u64,
}

/// Transient, non-serialized, hash-invisible ring buffer storing the most recent
/// mixed blocks so external [`AudioCursor`] observers can read audio via `&Sim`
/// without mutating simulation state or using `thread_local!`.
#[derive(Debug)]
pub struct TapRing {
    blocks: [[f32; BLOCK_STEREO_SAMPLES]; TAP_RING_BLOCKS],
    block_indices: [u64; TAP_RING_BLOCKS],
    total_written: u64,
    /// Per-timeline identity token (zero globals, hash-invisible, never serialized).
    /// Rotated on [`TapRing::clear`] and freshly allocated on [`TapRing::new`] /
    /// [`Clone::clone`] so [`AudioCursor`] detects restored, cleared, or distinct rings
    /// even when `total_written >= next_tap_seq`.
    epoch: Arc<()>,
}

impl Clone for TapRing {
    fn clone(&self) -> Self {
        Self {
            blocks: self.blocks,
            block_indices: self.block_indices,
            total_written: self.total_written,
            epoch: Arc::new(()),
        }
    }
}

impl Default for TapRing {
    fn default() -> Self {
        Self::new()
    }
}

impl TapRing {
    pub fn new() -> Self {
        Self {
            blocks: [[0.0; BLOCK_STEREO_SAMPLES]; TAP_RING_BLOCKS],
            block_indices: [0; TAP_RING_BLOCKS],
            total_written: 0,
            epoch: Arc::new(()),
        }
    }

    /// Resets the ring's write sequence to `0` and starts a new timeline epoch so
    /// previously attached [`AudioCursor`] instances rebind from sequence `0` on
    /// their next drain. Allocates one new `Arc<()>` epoch token (unlike
    /// [`TapRing::push`], which is strictly zero-allocation).
    pub fn clear(&mut self) {
        self.total_written = 0;
        self.epoch = Arc::new(());
    }

    #[inline]
    pub fn push(&mut self, block_index: u64, block: &[f32; BLOCK_STEREO_SAMPLES]) {
        let slot = (self.total_written as usize) % TAP_RING_BLOCKS;
        self.blocks[slot].copy_from_slice(block);
        self.block_indices[slot] = block_index;
        self.total_written = self.total_written.saturating_add(1);
    }

    #[inline]
    pub fn total_written(&self) -> u64 {
        self.total_written
    }

    #[inline]
    pub fn oldest_available(&self) -> u64 {
        self.total_written.saturating_sub(TAP_RING_BLOCKS as u64)
    }

    #[inline]
    pub fn get(&self, seq: u64) -> Option<(u64, &[f32; BLOCK_STEREO_SAMPLES])> {
        if seq < self.oldest_available() || seq >= self.total_written {
            return None;
        }
        let slot = (seq as usize) % TAP_RING_BLOCKS;
        Some((self.block_indices[slot], &self.blocks[slot]))
    }
}

/// Reusable, preallocated, zero-allocation DSP mixing scratch buffer plus
/// precomputed `5 ms` (`240`-sample) raised-cosine declick LUT.
#[derive(Clone, Debug)]
pub struct MixScratch {
    pub bus_l: [[f32; BLOCK_SAMPLES]; NUM_BUSES],
    pub bus_r: [[f32; BLOCK_SAMPLES]; NUM_BUSES],
    pub out_stereo: [f32; BLOCK_STEREO_SAMPLES],
    pub declick_lut: [f32; DECLICK_SAMPLES],
}

impl Default for MixScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl MixScratch {
    /// Builds a reusable scratch buffer with precomputed deterministic raised-cosine LUT.
    pub fn new() -> Self {
        let mut declick_lut = [0.0f32; DECLICK_SAMPLES];
        let denom = DECLICK_SAMPLES as f32;
        for (i, slot) in declick_lut.iter_mut().enumerate() {
            let t = (i as f32 + 0.5) / denom;
            let c = dmath::cos(core::f32::consts::PI * t);
            *slot = canon_f32(dmath::clamp(0.5 * (1.0 - c), 0.0, 1.0));
        }
        Self {
            bus_l: [[0.0; BLOCK_SAMPLES]; NUM_BUSES],
            bus_r: [[0.0; BLOCK_SAMPLES]; NUM_BUSES],
            out_stereo: [0.0; BLOCK_STEREO_SAMPLES],
            declick_lut,
        }
    }

    #[inline]
    fn zero_buses(&mut self) {
        for b in 0..NUM_BUSES {
            self.bus_l[b].fill(0.0);
            self.bus_r[b].fill(0.0);
        }
    }

    /// Evaluates a smooth `0.0 -> 1.0` raised-cosine ramp at `idx` of `total`.
    #[inline]
    fn declick_up(&self, idx: u32, total: u32) -> f32 {
        if total == 0 || idx >= total {
            return 1.0;
        }
        if total as usize == DECLICK_SAMPLES {
            return self.declick_lut[idx as usize];
        }
        let t = (idx as f32 + 0.5) / (total as f32);
        canon_f32(dmath::clamp(
            0.5 * (1.0 - dmath::cos(core::f32::consts::PI * t)),
            0.0,
            1.0,
        ))
    }

    /// Evaluates a smooth `1.0 -> 0.0` raised-cosine ramp when `rem` (`1..=total`) samples remain.
    #[inline]
    fn declick_down(&self, rem: u32, total: u32) -> f32 {
        if total == 0 || rem == 0 {
            return 0.0;
        }
        if total as usize == DECLICK_SAMPLES && (rem as usize) <= DECLICK_SAMPLES {
            return self.declick_lut[(rem - 1) as usize];
        }
        let t = (rem as f32 - 0.5) / (total as f32);
        canon_f32(dmath::clamp(
            0.5 * (1.0 - dmath::cos(core::f32::consts::PI * t)),
            0.0,
            1.0,
        ))
    }
}

/// Caller-owned, hash-invisible audio observation cursor.
///
/// Holds its own [`MixScratch`] (for direct [`Self::mix_block`] driving), a weak
/// attachment to the last observed [`TapRing`] timeline epoch, and a per-epoch
/// monotonic sequence cursor (resetting to `0` on [`Self::reset`] or epoch
/// change) for read-only draining of `Sim`'s transient [`TapRing`].
#[derive(Clone, Debug)]
pub struct AudioCursor {
    scratch: MixScratch,
    ring_epoch: Weak<()>,
    next_tap_seq: u64,
    blocks_observed: u64,
}

impl Default for AudioCursor {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCursor {
    pub fn new() -> Self {
        Self {
            scratch: MixScratch::new(),
            ring_epoch: Weak::new(),
            next_tap_seq: 0,
            blocks_observed: 0,
        }
    }

    /// Detaches from any previously observed [`TapRing`] and resets the cursor's
    /// sequence position and observed-block counter to `0`.
    pub fn reset(&mut self) {
        self.ring_epoch = Weak::new();
        self.next_tap_seq = 0;
        self.blocks_observed = 0;
    }

    /// Synchronizes the cursor to start observing from `ring`'s current epoch and write head.
    pub fn sync_to_ring(&mut self, ring: &TapRing) {
        self.ring_epoch = Arc::downgrade(&ring.epoch);
        self.next_tap_seq = ring.total_written();
    }

    /// Total blocks observed by this cursor across [`Self::drain_ring`], [`Self::drain_sim`],
    /// and [`Self::mix_block`]. Continues accumulating across timeline epoch rebinds until
    /// [`Self::reset`] is called.
    #[inline]
    pub fn blocks_observed(&self) -> u64 {
        self.blocks_observed
    }

    #[inline]
    pub fn scratch_mut(&mut self) -> &mut MixScratch {
        &mut self.scratch
    }

    /// Drains all newly mixed blocks from an immutable [`TapRing`] into `sink`.
    ///
    /// Never mutates simulation state and allocates zero heap memory during
    /// steady-state draining or timeline rebinding. When `ring` belongs to a new
    /// or cleared timeline (for example after `Sim::restore` or [`TapRing::clear`]),
    /// the cursor automatically rebinds to `ring`'s epoch and starts draining from
    /// sequence `0` so newly mixed blocks are never silently skipped and any
    /// pre-drain wrap past [`TAP_RING_BLOCKS`] is reported in [`DrainStats::blocks_missed`].
    pub fn drain_ring(&mut self, ring: &TapRing, sink: &mut impl AudioSink) -> DrainStats {
        let same_ring = self
            .ring_epoch
            .upgrade()
            .is_some_and(|attached| Arc::ptr_eq(&attached, &ring.epoch));
        if !same_ring {
            self.ring_epoch = Arc::downgrade(&ring.epoch);
            self.next_tap_seq = 0;
        }
        let total = ring.total_written();
        let oldest = ring.oldest_available();
        let mut missed = 0u64;
        if self.next_tap_seq < oldest {
            missed = oldest - self.next_tap_seq;
            self.next_tap_seq = oldest;
        }
        let mut read = 0u64;
        while self.next_tap_seq < total {
            if let Some((block_index, block)) = ring.get(self.next_tap_seq) {
                sink.on_block(block_index, block);
                read += 1;
                self.blocks_observed = self.blocks_observed.saturating_add(1);
            }
            self.next_tap_seq += 1;
        }
        DrainStats {
            blocks_read: read,
            blocks_missed: missed,
        }
    }

    /// Drains all newly mixed blocks from a [`scrim_core::Sim`] via shared `&Sim`.
    ///
    /// Statically guaranteed hash-invisible because `&Sim` is immutable. Reusing
    /// the same cursor across `Sim::restore` automatically rebinds to the restored
    /// store's transient [`TapRing`] from sequence `0` (see [`Self::drain_ring`]).
    pub fn drain_sim(
        &mut self,
        sim: &scrim_core::Sim,
        sink: &mut impl AudioSink,
    ) -> Result<DrainStats, Error> {
        let store = sim.world.try_opaque::<crate::system::AudioStore>()?;
        Ok(self.drain_ring(store.tap_ring(), sink))
    }

    /// Directly mixes one 256-sample block from `state` into `sink` using this cursor's
    /// reusable [`MixScratch`] (zero allocations).
    pub fn mix_block(&mut self, state: &mut AudioState, sink: &mut impl AudioSink) {
        state.mix_block(&mut self.scratch, sink);
        self.blocks_observed = self.blocks_observed.saturating_add(1);
    }
}

/// Deterministic 2nd-order Direct-Form II Transposed biquad filter in `f64`
/// with explicit subnormal flushing (`SUBNORMAL_FLUSH_F64`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BiquadF64 {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
    pub z1: f64,
    pub z2: f64,
}

impl BiquadF64 {
    #[inline]
    pub const fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Exact ITU-R BS.1770-4 Stage 1 K-weighting pre-filter (high-shelf) at `48_000` Hz.
    #[inline]
    pub const fn k_weight_shelf_48k() -> Self {
        Self::new(
            1.535_124_859_586_97,
            -2.691_696_189_406_38,
            1.198_392_810_852_85,
            -1.690_659_293_182_41,
            0.732_480_774_215_85,
        )
    }

    /// Exact ITU-R BS.1770-4 Stage 2 K-weighting RLB high-pass filter at `48_000` Hz.
    #[inline]
    pub const fn k_weight_hp_48k() -> Self {
        Self::new(1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21)
    }

    /// Deterministic 2nd-order Butterworth low-pass at `cutoff_hz` for `48_000` Hz.
    pub fn butterworth_lp_48k(cutoff_hz: f32) -> Self {
        let k = f64::from(dmath::tan(
            core::f32::consts::PI * cutoff_hz / (SAMPLE_RATE_HZ as f32),
        ));
        let k2 = k * k;
        let sqrt2 = core::f64::consts::SQRT_2;
        let norm = 1.0 / (1.0 + sqrt2 * k + k2);
        let b0 = k2 * norm;
        let b1 = 2.0 * b0;
        let b2 = b0;
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - sqrt2 * k + k2) * norm;
        Self::new(b0, b1, b2, a1, a2)
    }

    /// Deterministic 2nd-order Butterworth high-pass at `cutoff_hz` for `48_000` Hz.
    pub fn butterworth_hp_48k(cutoff_hz: f32) -> Self {
        let k = f64::from(dmath::tan(
            core::f32::consts::PI * cutoff_hz / (SAMPLE_RATE_HZ as f32),
        ));
        let k2 = k * k;
        let sqrt2 = core::f64::consts::SQRT_2;
        let norm = 1.0 / (1.0 + sqrt2 * k + k2);
        let b0 = norm;
        let b1 = -2.0 * norm;
        let b2 = norm;
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - sqrt2 * k + k2) * norm;
        Self::new(b0, b1, b2, a1, a2)
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        let z1 = self.b1 * x - self.a1 * y + self.z2;
        let z2 = self.b2 * x - self.a2 * y;
        self.z1 = flush_f64(z1);
        self.z2 = flush_f64(z2);
        flush_f64(y)
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// O(1)-memory streaming signal QA accumulator persisted in `SAUD` snapshots.
///
/// Computes ITU-R BS.1770-4 K-weighted integrated LUFS (with `-70 LUFS` absolute
/// and `-10 LU` relative gates via a fixed 160-bin histogram), 3-band spectral
/// balance (`< 250 Hz`, `250..4000 Hz`, `> 4000 Hz`), DC offset, RMS/Peak dBFS,
/// click/discontinuity counts, and silent block ratio with zero allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioQaAccum {
    pub frames: u64,
    pub total_blocks: u64,
    pub silent_blocks: u64,
    pub sum_l: f64,
    pub sum_r: f64,
    pub sum_sq: f64,
    pub peak_abs: f32,
    pub has_prev_sample: bool,
    pub prev_l: f32,
    pub prev_r: f32,
    pub click_count: u64,
    pub max_step: f32,
    pub k_shelf_l: BiquadF64,
    pub k_hp_l: BiquadF64,
    pub k_shelf_r: BiquadF64,
    pub k_hp_r: BiquadF64,
    pub sub_energy: [f64; 4],
    pub cur_sub_energy: f64,
    pub cur_sub_frames: u32,
    pub sub_count: u64,
    pub abs_gated_energy_sum: f64,
    pub abs_gated_blocks: u64,
    pub lufs_hist: [u32; LUFS_HIST_BINS],
    pub lp_250: BiquadF64,
    pub hp_250: BiquadF64,
    pub lp_4000: BiquadF64,
    pub hp_4000: BiquadF64,
    pub band_low_sq: f64,
    pub band_mid_sq: f64,
    pub band_high_sq: f64,
}

impl Default for AudioQaAccum {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioQaAccum {
    pub fn new() -> Self {
        Self {
            frames: 0,
            total_blocks: 0,
            silent_blocks: 0,
            sum_l: 0.0,
            sum_r: 0.0,
            sum_sq: 0.0,
            peak_abs: 0.0,
            has_prev_sample: false,
            prev_l: 0.0,
            prev_r: 0.0,
            click_count: 0,
            max_step: 0.0,
            k_shelf_l: BiquadF64::k_weight_shelf_48k(),
            k_hp_l: BiquadF64::k_weight_hp_48k(),
            k_shelf_r: BiquadF64::k_weight_shelf_48k(),
            k_hp_r: BiquadF64::k_weight_hp_48k(),
            sub_energy: [0.0; 4],
            cur_sub_energy: 0.0,
            cur_sub_frames: 0,
            sub_count: 0,
            abs_gated_energy_sum: 0.0,
            abs_gated_blocks: 0,
            lufs_hist: [0; LUFS_HIST_BINS],
            lp_250: BiquadF64::butterworth_lp_48k(250.0),
            hp_250: BiquadF64::butterworth_hp_48k(250.0),
            lp_4000: BiquadF64::butterworth_lp_48k(4_000.0),
            hp_4000: BiquadF64::butterworth_hp_48k(4_000.0),
            band_low_sq: 0.0,
            band_mid_sq: 0.0,
            band_high_sq: 0.0,
        }
    }

    /// Feeds one stereo frame `(l, r)` into every QA detector (RMS, peak, DC, click,
    /// ITU-R BS.1770-4 K-weighting + 400 ms/100 ms LUFS gating, and 3-band Butterworth
    /// spectral balance), returning `l^2 + r^2` (zero allocations).
    pub fn observe_frame(&mut self, l: f32, r: f32, click_threshold: f32) -> f64 {
        let l = flush_f32(l);
        let r = flush_f32(r);
        let lf = f64::from(l);
        let rf = f64::from(r);

        self.frames = self.frames.saturating_add(1);
        self.sum_l = canon_f64(self.sum_l + lf);
        self.sum_r = canon_f64(self.sum_r + rf);
        let sq = lf * lf + rf * rf;
        self.sum_sq = canon_f64(self.sum_sq + sq);

        let p = dmath::max(l.abs(), r.abs());
        self.peak_abs = canon_f32(dmath::max(self.peak_abs, p));

        if self.has_prev_sample {
            let step = dmath::max((l - self.prev_l).abs(), (r - self.prev_r).abs());
            self.max_step = canon_f32(dmath::max(self.max_step, step));
            if step > click_threshold {
                self.click_count = self.click_count.saturating_add(1);
            }
        }
        self.has_prev_sample = true;
        self.prev_l = l;
        self.prev_r = r;

        // ITU-R BS.1770-4 K-weighting + 400 ms / 100 ms hop gating
        let kl = self.k_hp_l.process(self.k_shelf_l.process(lf));
        let kr = self.k_hp_r.process(self.k_shelf_r.process(rf));
        self.cur_sub_energy = canon_f64(self.cur_sub_energy + kl * kl + kr * kr);
        self.cur_sub_frames += 1;
        if self.cur_sub_frames >= LUFS_SUB_BLOCK_FRAMES {
            let slot = (self.sub_count as usize) % 4;
            self.sub_energy[slot] = self.cur_sub_energy;
            self.cur_sub_energy = 0.0;
            self.cur_sub_frames = 0;
            self.sub_count = self.sub_count.saturating_add(1);
            if self.sub_count >= 4 {
                let sum4 = self.sub_energy[0]
                    + self.sub_energy[1]
                    + self.sub_energy[2]
                    + self.sub_energy[3];
                let mean_sq = sum4 / (4.0 * f64::from(LUFS_SUB_BLOCK_FRAMES));
                if mean_sq > 1e-12 {
                    let lufs = -0.691 + 10.0 * dmath::log10(mean_sq as f32);
                    if lufs > -70.0 {
                        self.abs_gated_energy_sum = canon_f64(self.abs_gated_energy_sum + mean_sq);
                        self.abs_gated_blocks = self.abs_gated_blocks.saturating_add(1);
                        let bin_f = ((lufs + 70.0) * 2.0).floor();
                        let bin = if bin_f <= 0.0 {
                            0
                        } else if bin_f >= (LUFS_HIST_BINS - 1) as f32 {
                            LUFS_HIST_BINS - 1
                        } else {
                            bin_f as usize
                        };
                        self.lufs_hist[bin] = self.lufs_hist[bin].saturating_add(1);
                    }
                }
            }
        }

        // 3-band true 2nd-order Butterworth filterbank (<250 Hz, 250..4000 Hz, >4000 Hz)
        let mono = 0.5 * (lf + rf);
        let low = self.lp_250.process(mono);
        let mid = self.lp_4000.process(self.hp_250.process(mono));
        let high = self.hp_4000.process(mono);
        self.band_low_sq = canon_f64(self.band_low_sq + low * low);
        self.band_mid_sq = canon_f64(self.band_mid_sq + mid * mid);
        self.band_high_sq = canon_f64(self.band_high_sq + high * high);

        sq
    }

    /// Feeds one interleaved stereo block (`256` frames) into the QA accumulator (zero alloc).
    pub fn observe_block(
        &mut self,
        interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES],
        click_threshold: f32,
    ) {
        let mut block_sq = 0.0f64;
        for i in 0..BLOCK_SAMPLES {
            block_sq += self.observe_frame(
                interleaved_stereo[i * 2],
                interleaved_stereo[i * 2 + 1],
                click_threshold,
            );
        }

        self.total_blocks = self.total_blocks.saturating_add(1);
        let block_rms = (block_sq / (BLOCK_STEREO_SAMPLES as f64)).sqrt() as f32;
        if block_rms < SILENCE_BLOCK_RMS_THRESHOLD {
            self.silent_blocks = self.silent_blocks.saturating_add(1);
        }
    }

    /// Computes RMS amplitude in dBFS (or [`DB_FLOOR`] when silent).
    pub fn rms_dbfs(&self) -> f32 {
        if self.frames == 0 {
            return DB_FLOOR;
        }
        let rms = (self.sum_sq / (2.0 * (self.frames as f64))).sqrt() as f32;
        linear_to_dbfs(rms)
    }

    /// Computes peak amplitude in dBFS (or [`DB_FLOOR`] when silent).
    pub fn peak_dbfs(&self) -> f32 {
        linear_to_dbfs(self.peak_abs)
    }

    /// Computes maximum absolute DC offset across left and right channels.
    pub fn max_abs_dc(&self) -> f32 {
        if self.frames == 0 {
            return 0.0;
        }
        let inv = 1.0 / (self.frames as f64);
        let dc_l = (self.sum_l * inv).abs() as f32;
        let dc_r = (self.sum_r * inv).abs() as f32;
        canon_f32(dmath::max(dc_l, dc_r))
    }

    /// Fraction of mixed blocks whose RMS fell below `-80 dBFS` (`[0.0, 1.0]`).
    pub fn silence_ratio(&self) -> f32 {
        if self.total_blocks == 0 {
            return 1.0;
        }
        canon_f32(dmath::clamp(
            (self.silent_blocks as f64 / self.total_blocks as f64) as f32,
            0.0,
            1.0,
        ))
    }

    /// Computes ITU-R BS.1770-4 integrated LUFS (`-70 LUFS` absolute gate + `-10 LU` relative gate).
    pub fn integrated_lufs(&self) -> Option<f32> {
        if self.abs_gated_blocks == 0 {
            return None;
        }
        let abs_mean = self.abs_gated_energy_sum / (self.abs_gated_blocks as f64);
        if abs_mean <= 1e-12 {
            return None;
        }
        let abs_lufs = -0.691 + 10.0 * dmath::log10(abs_mean as f32);
        let rel_gate = abs_lufs - 10.0;

        let mut rel_energy_sum = 0.0f64;
        let mut rel_count = 0u64;
        for (i, &cnt) in self.lufs_hist.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bin_center = -70.0 + (i as f32 + 0.5) * 0.5;
            if bin_center >= rel_gate {
                let bin_energy = f64::from(dmath::powf(10.0, (bin_center + 0.691) * 0.1));
                rel_energy_sum += f64::from(cnt) * bin_energy;
                rel_count += u64::from(cnt);
            }
        }
        if rel_count == 0 {
            return Some(canon_f32(abs_lufs));
        }
        let rel_mean = rel_energy_sum / (rel_count as f64);
        if rel_mean <= 1e-12 {
            return Some(canon_f32(abs_lufs));
        }
        Some(canon_f32(-0.691 + 10.0 * dmath::log10(rel_mean as f32)))
    }

    /// Normalized `[low, mid, high]` spectral energy ratios summing to `1.0` (or `[0, 0, 0]` if silent).
    pub fn band_ratios(&self) -> [f32; 3] {
        let total = self.band_low_sq + self.band_mid_sq + self.band_high_sq;
        if total <= 1e-18 {
            return [0.0, 0.0, 0.0];
        }
        let inv = 1.0 / total;
        [
            canon_f32((self.band_low_sq * inv) as f32),
            canon_f32((self.band_mid_sq * inv) as f32),
            canon_f32((self.band_high_sq * inv) as f32),
        ]
    }
}

/// Converts a non-negative linear amplitude to dBFS with deterministic [`DB_FLOOR`].
#[inline]
pub fn linear_to_dbfs(amp: f32) -> f32 {
    if !amp.is_finite() || amp <= 1e-12 {
        DB_FLOOR
    } else {
        canon_f32(dmath::max(20.0 * dmath::log10(amp), DB_FLOOR))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EnvStage {
    #[default]
    Attack,
    Decay,
    Sustain,
    Release,
    Done,
}

impl EnvStage {
    #[inline]
    const fn to_u8(self) -> u8 {
        match self {
            Self::Attack => 0,
            Self::Decay => 1,
            Self::Sustain => 2,
            Self::Release => 3,
            Self::Done => 4,
        }
    }

    #[inline]
    const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Attack),
            1 => Some(Self::Decay),
            2 => Some(Self::Sustain),
            3 => Some(Self::Release),
            4 => Some(Self::Done),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct VoiceSlot {
    active: bool,
    generation: u64,
    clip_id: u32,
    bus: AudioBus,
    priority: u8,
    started_sample: u64,
    gain: f32,
    pitch: f32,
    pan: f32,
    spatial: bool,
    position: Vec3,
    min_dist_m: f32,
    max_dist_m: f32,
    occlusion: f32,
    looping: bool,
    phase: f64,
    pcm_pos: f64,
    age_samples: u64,
    env_stage: EnvStage,
    env_stage_pos: u32,
    env_level: f32,
    env_release_start: f32,
    fade_in_pos: u32,
    fade_in_total: u32,
    fade_out_rem: u32,
    fade_out_total: u32,
    stopping: bool,
    lpf_state: f32,
    gain_slewed_init: bool,
    cur_gain_l: f32,
    cur_gain_r: f32,
    last_out_l: f32,
    last_out_r: f32,
    rng_state: [u64; 4],
}

impl Default for VoiceSlot {
    fn default() -> Self {
        Self {
            active: false,
            generation: 0,
            clip_id: 0,
            bus: AudioBus::Sfx,
            priority: 128,
            started_sample: 0,
            gain: 1.0,
            pitch: 1.0,
            pan: 0.0,
            spatial: false,
            position: Vec3::ZERO,
            min_dist_m: 1.0,
            max_dist_m: 100.0,
            occlusion: 0.0,
            looping: false,
            phase: 0.0,
            pcm_pos: 0.0,
            age_samples: 0,
            env_stage: EnvStage::Done,
            env_stage_pos: 0,
            env_level: 0.0,
            env_release_start: 0.0,
            fade_in_pos: 0,
            fade_in_total: 0,
            fade_out_rem: 0,
            fade_out_total: 0,
            stopping: false,
            lpf_state: 0.0,
            gain_slewed_init: false,
            cur_gain_l: 0.0,
            cur_gain_r: 0.0,
            last_out_l: 0.0,
            last_out_r: 0.0,
            rng_state: [0; 4],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DeclickTail {
    active: bool,
    bus: AudioBus,
    left: f32,
    right: f32,
    rem: u16,
    total: u16,
}

/// Non-`AudioBank` rollback snapshot for `step_audio`'s slow-path dry-run near `u64::MAX`.
pub(crate) struct AudioSyncRollback {
    config: AudioConfig,
    listener: Listener,
    stats: AudioStats,
    next_generation: u64,
    starts_this_block: u32,
    voices: [VoiceSlot; MAX_VOICES],
    tails: [DeclickTail; MAX_DECLICK_TAILS],
    cooldowns: BTreeMap<u32, u64>,
    emitter_voices: BTreeMap<(u32, u32), EmitterBinding>,
    pending_events: Vec<AudioEvent>,
}

/// Complete deterministic audio simulation state persisted inside opaque `"audio::state"`.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioState {
    pub seed: u64,
    pub bank: AudioBank,
    pub config: AudioConfig,
    pub listener: Listener,
    pub stats: AudioStats,
    pub qa: AudioQaAccum,
    pub fractional_frames: f64,
    next_generation: u64,
    starts_this_block: u32,
    voices: [VoiceSlot; MAX_VOICES],
    tails: [DeclickTail; MAX_DECLICK_TAILS],
    cooldowns: BTreeMap<u32, u64>,
    emitter_voices: BTreeMap<(u32, u32), EmitterBinding>,
    pending_events: Vec<AudioEvent>,
}

impl Default for AudioState {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AudioState {
    /// Creates a fresh deterministic audio state seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            bank: AudioBank::new(),
            config: AudioConfig::default(),
            listener: Listener::default(),
            stats: AudioStats::default(),
            qa: AudioQaAccum::new(),
            fractional_frames: 0.0,
            next_generation: 1,
            starts_this_block: 0,
            voices: [VoiceSlot::default(); MAX_VOICES],
            tails: [DeclickTail::default(); MAX_DECLICK_TAILS],
            cooldowns: BTreeMap::new(),
            emitter_voices: BTreeMap::new(),
            pending_events: Vec::with_capacity(MAX_PENDING_EVENTS),
        }
    }

    /// Updates global audio configuration after strict validation.
    pub fn set_config(&mut self, cfg: AudioConfig) -> Result<(), Error> {
        cfg.validate()?;
        self.config = cfg;
        Ok(())
    }

    /// Updates 3D listener pose after strict validation and basis orthonormalization.
    pub fn set_listener(&mut self, listener: Listener) -> Result<(), Error> {
        self.listener = listener.validated()?;
        Ok(())
    }

    /// Returns the number of currently active voices.
    #[inline]
    pub fn active_voice_count(&self) -> u32 {
        self.stats.active_voices
    }

    /// Returns whether `handle` currently refers to a live voice.
    pub fn is_voice_active(&self, handle: VoiceHandle) -> bool {
        let idx = handle.slot as usize;
        idx < MAX_VOICES
            && self.voices[idx].active
            && self.voices[idx].generation == handle.generation
    }

    /// Drains deterministic lifecycle events recorded since the previous drain while
    /// keeping `pending_events`'s preallocated capacity intact for zero-alloc `mix_block`.
    pub fn drain_events(&mut self) -> Vec<AudioEvent> {
        let mut out = Vec::with_capacity(self.pending_events.len());
        out.append(&mut self.pending_events);
        out
    }

    fn push_event(&mut self, ev: AudioEvent) {
        if self.pending_events.len() < MAX_PENDING_EVENTS {
            self.pending_events.push(ev);
        }
    }

    fn record_drop(&mut self, clip_id: u32, bus: AudioBus, reason: DropReason, detail: &str) {
        self.stats.dropped = self.stats.dropped.saturating_add(1);
        self.stats.drops_by_reason[reason.index()] =
            self.stats.drops_by_reason[reason.index()].saturating_add(1);
        self.push_event(AudioEvent {
            kind: AudioEventKind::Dropped,
            clip_id,
            voice_gen: 0,
            bus,
            drop_reason: reason,
            detail: detail.to_owned(),
        });
    }

    pub(crate) fn has_generation_headroom(&self, count: u64) -> bool {
        self.next_generation.checked_add(count).is_some()
    }

    /// Snapshots all non-`AudioBank` mutable fields touched by `step_audio`'s emitter-sync pass
    /// so near-`u64::MAX` dry-run atomicity checks never clone PCM clip buffers.
    pub(crate) fn save_sync_rollback(&self) -> AudioSyncRollback {
        AudioSyncRollback {
            config: self.config.clone(),
            listener: self.listener,
            stats: self.stats,
            next_generation: self.next_generation,
            starts_this_block: self.starts_this_block,
            voices: self.voices,
            tails: self.tails,
            cooldowns: self.cooldowns.clone(),
            emitter_voices: self.emitter_voices.clone(),
            pending_events: self.pending_events.clone(),
        }
    }

    /// Restores the non-`AudioBank` snapshot captured by [`Self::save_sync_rollback`] while
    /// preserving `pending_events`'s preallocated capacity for zero-alloc `mix_block`.
    pub(crate) fn restore_sync_rollback(&mut self, saved: AudioSyncRollback) {
        self.config = saved.config;
        self.listener = saved.listener;
        self.stats = saved.stats;
        self.next_generation = saved.next_generation;
        self.starts_this_block = saved.starts_this_block;
        self.voices = saved.voices;
        self.tails = saved.tails;
        self.cooldowns = saved.cooldowns;
        self.emitter_voices = saved.emitter_voices;
        self.pending_events.clear();
        self.pending_events.extend(saved.pending_events);
    }

    /// Returns `true` iff `cue` can currently be started to resume a stolen/stopped looping
    /// emitter without recording a drop or stealing an equal-or-higher-priority voice.
    ///
    /// Intentionally does *not* check `next_generation` exhaustion so `step_audio` still invokes
    /// [`Self::play`] and fails loudly with `E-AUDIO` at `u64::MAX` rather than silently skipping.
    pub(crate) fn can_resume_cue_with(
        &self,
        cue: &Cue,
        cfg: &AudioConfig,
        listener: &Listener,
    ) -> bool {
        let Ok(cue) = cue.finite() else {
            return false;
        };
        let Some(clip) = self.bank.get(ClipId(cue.clip_id)) else {
            return false;
        };
        let bus = cue.bus.unwrap_or(clip.meta.bus);
        let priority = cue.priority.unwrap_or(clip.meta.priority);

        // 1. Spatial range cull
        if cue.spatial && clip.meta.cull_range_m > 0.0 {
            let delta = cue.position - listener.position;
            let dist_sq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
            let cull = dmath::min(clip.meta.cull_range_m, cue.max_dist_m);
            if dist_sq >= cull * cull {
                return false;
            }
        }

        // 2. Per-clip cooldown
        let cd_samples = clip.meta.cooldown_samples();
        if cd_samples > 0
            && let Some(&last_sample) = self.cooldowns.get(&cue.clip_id)
            && self.stats.sample_clock.saturating_sub(last_sample) < cd_samples
        {
            return false;
        }

        // 3. Per-block start budget
        if self.starts_this_block >= cfg.max_starts_per_block {
            return false;
        }

        // 4. Clip / bus / global caps: require a free slot or a strictly lower-priority victim
        //    (`v.priority < priority`) so equal-priority loops never thrash each other.
        let clip_active = self
            .voices
            .iter()
            .filter(|v| v.active && v.clip_id == cue.clip_id)
            .count() as u32;
        let bus_cap = cfg.bus_caps()[bus.index()];
        let bus_active = self
            .voices
            .iter()
            .filter(|v| v.active && v.bus == bus)
            .count() as u32;
        let global_active = self.voices.iter().filter(|v| v.active).count() as u32;

        if bus_active > bus_cap
            || global_active > cfg.max_voices
            || clip_active > clip.meta.max_instances
        {
            return false;
        }

        let clip_full = clip_active == clip.meta.max_instances;
        let bus_full = bus_active == bus_cap;
        let global_full = global_active == cfg.max_voices;

        if clip_full || bus_full || global_full {
            let bus_filter = if bus_full { Some(bus) } else { None };
            let clip_filter = if clip_full { Some(cue.clip_id) } else { None };
            self.voices.iter().any(|v| {
                v.active
                    && v.priority < priority
                    && bus_filter.is_none_or(|b| v.bus == b)
                    && clip_filter.is_none_or(|cid| v.clip_id == cid)
            })
        } else {
            self.voices.iter().any(|v| !v.active)
        }
    }

    /// Triggers a cue under full deterministic governance (finiteness, clip lookup,
    /// distance cull, cooldown, per-block start budget, per-clip cap, bus/global cap,
    /// priority-ranked voice stealing with 5 ms declick tail).
    ///
    /// Resolves `cue.bus`, `cue.priority`, and `cue.looping` by using the cue's explicit
    /// `Some(...)` override when present and otherwise inheriting the registered
    /// [`ClipMeta`](crate::ClipMeta) defaults (`bus`, `priority`, `looping`). Under a full
    /// voice cap, an incoming cue may steal an eligible active voice with
    /// `victim.priority <= incoming_priority` and never steals a strictly higher-priority voice.
    ///
    /// Copies only [`ClipMeta`](crate::ClipMeta) and optional procedural
    /// [`AdsrEnv`](crate::AdsrEnv) parameters from [`AudioBank`] without cloning
    /// clip names or PCM sample buffers, so admission and culling cost are
    /// independent of clip PCM length.
    ///
    /// Returns `Ok(Some(VoiceHandle))` when played, or `Ok(None)` when governed/dropped
    /// (with the explicit reason counted in `stats.drops_by_reason` and emitted as an
    /// `AudioEventKind::Dropped` event). Returns `Err(E-AUDIO)` without mutating state if
    /// the 64-bit voice generation counter is exhausted.
    pub fn play(&mut self, cue: &Cue) -> Result<Option<VoiceHandle>, Error> {
        let Some(next_gen) = self.next_generation.checked_add(1) else {
            return Err(audio_err("AudioState generation counter exhausted"));
        };

        let cue = match cue.finite() {
            Ok(c) => c,
            Err(e) => {
                self.record_drop(
                    cue.clip_id,
                    cue.bus.unwrap_or(AudioBus::Sfx),
                    DropReason::NonFiniteCue,
                    &e.message,
                );
                return Ok(None);
            }
        };

        let Some((clip_meta, proc_env)) = self.bank.get(ClipId(cue.clip_id)).map(|clip| {
            let proc_env = match clip.source {
                ClipSource::Procedural { env, .. } => Some(env),
                ClipSource::Pcm { .. } => None,
            };
            (clip.meta, proc_env)
        }) else {
            self.record_drop(
                cue.clip_id,
                cue.bus.unwrap_or(AudioBus::Sfx),
                DropReason::UnknownClip,
                "clip_id not registered in AudioBank",
            );
            return Ok(None);
        };

        let bus = cue.bus.unwrap_or(clip_meta.bus);
        let priority = cue.priority.unwrap_or(clip_meta.priority);
        let looping = cue.looping.unwrap_or(clip_meta.looping);

        // 1. Spatial range cull
        if cue.spatial && clip_meta.cull_range_m > 0.0 {
            let delta = cue.position - self.listener.position;
            let dist_sq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
            let cull = dmath::min(clip_meta.cull_range_m, cue.max_dist_m);
            if dist_sq >= cull * cull {
                self.record_drop(
                    cue.clip_id,
                    bus,
                    DropReason::CulledRange,
                    "cue exceeded spatial cull range",
                );
                return Ok(None);
            }
        }

        // 2. Per-clip cooldown
        let cd_samples = clip_meta.cooldown_samples();
        if cd_samples > 0
            && let Some(&last_sample) = self.cooldowns.get(&cue.clip_id)
            && self.stats.sample_clock.saturating_sub(last_sample) < cd_samples
        {
            self.record_drop(
                cue.clip_id,
                bus,
                DropReason::Cooldown,
                "clip within cooldown window",
            );
            return Ok(None);
        }

        // 3. Per-block start budget
        if self.starts_this_block >= self.config.max_starts_per_block {
            self.record_drop(
                cue.clip_id,
                bus,
                DropReason::StartBudget,
                "max_starts_per_block budget exhausted",
            );
            return Ok(None);
        }

        // 4 & 5. Atomically resolve clip cap, bus cap, and global cap BEFORE mutating any slot.
        // Never steal destructively unless a single victim satisfies EVERY active cap simultaneously.
        let clip_active = self
            .voices
            .iter()
            .filter(|v| v.active && v.clip_id == cue.clip_id)
            .count() as u32;
        let bus_cap = self.config.bus_caps()[bus.index()];
        let bus_active = self
            .voices
            .iter()
            .filter(|v| v.active && v.bus == bus)
            .count() as u32;
        let global_active = self.voices.iter().filter(|v| v.active).count() as u32;

        // If a cap was dynamically lowered below current active counts, a single replacement
        // still exceeds the lowered cap; drop cleanly without corrupting live voices.
        if bus_active > bus_cap || global_active > self.config.max_voices {
            self.record_drop(
                cue.clip_id,
                bus,
                DropReason::BusOrVoiceCap,
                "active voices exceed lowered bus or global cap",
            );
            return Ok(None);
        }
        if clip_active > clip_meta.max_instances {
            self.record_drop(
                cue.clip_id,
                bus,
                DropReason::ClipCap,
                "active clip voices exceed max_instances",
            );
            return Ok(None);
        }

        let clip_full = clip_active == clip_meta.max_instances;
        let bus_full = bus_active == bus_cap;
        let global_full = global_active == self.config.max_voices;

        let slot = if clip_full || bus_full || global_full {
            let bus_filter = if bus_full { Some(bus) } else { None };
            let clip_filter = if clip_full { Some(cue.clip_id) } else { None };
            let Some(victim) = self.pick_steal_victim(priority, bus_filter, clip_filter) else {
                let (reason, msg) = if bus_full || global_full {
                    (
                        DropReason::BusOrVoiceCap,
                        "bus/global voice cap reached with no eligible steal victim",
                    )
                } else {
                    (
                        DropReason::ClipCap,
                        "clip max_instances reached with higher-priority voices",
                    )
                };
                self.record_drop(cue.clip_id, bus, reason, msg);
                return Ok(None);
            };
            self.steal_slot(victim);
            victim
        } else {
            let Some(free) = self.voices.iter().position(|v| !v.active) else {
                self.record_drop(
                    cue.clip_id,
                    bus,
                    DropReason::BusOrVoiceCap,
                    "voice pool exhausted",
                );
                return Ok(None);
            };
            free
        };

        let generation = self.next_generation;
        self.next_generation = next_gen;
        let rng = Rng::keyed(self.seed, &[u64::from(cue.clip_id), generation]);
        let fade_in_total = (f64::from(cue.fade_in_s) * f64::from(SAMPLE_RATE_HZ)).round() as u32;
        let fade_out_total = (f64::from(cue.fade_out_s) * f64::from(SAMPLE_RATE_HZ)).round() as u32;

        let combined_gain = canon_f32(dmath::clamp(cue.gain * clip_meta.default_gain, 0.0, 16.0));
        let (env_stage, env_level) = match proc_env {
            Some(env) => {
                if env.attack_samples() == 0 {
                    if env.decay_samples() == 0 {
                        (EnvStage::Sustain, env.sustain)
                    } else {
                        (EnvStage::Decay, 1.0)
                    }
                } else {
                    (EnvStage::Attack, 0.0)
                }
            }
            None => (EnvStage::Sustain, 1.0),
        };

        self.voices[slot] = VoiceSlot {
            active: true,
            generation,
            clip_id: cue.clip_id,
            bus,
            priority,
            started_sample: self.stats.sample_clock,
            gain: combined_gain,
            pitch: cue.pitch,
            pan: cue.pan,
            spatial: cue.spatial,
            position: cue.position,
            min_dist_m: cue.min_dist_m,
            max_dist_m: cue.max_dist_m,
            occlusion: cue.occlusion,
            looping,
            phase: 0.0,
            pcm_pos: 0.0,
            age_samples: 0,
            env_stage,
            env_stage_pos: 0,
            env_level,
            env_release_start: 0.0,
            fade_in_pos: 0,
            fade_in_total,
            fade_out_rem: 0,
            fade_out_total,
            stopping: false,
            lpf_state: 0.0,
            gain_slewed_init: false,
            cur_gain_l: 0.0,
            cur_gain_r: 0.0,
            last_out_l: 0.0,
            last_out_r: 0.0,
            rng_state: rng.state(),
        };

        self.cooldowns.insert(cue.clip_id, self.stats.sample_clock);
        self.starts_this_block = self.starts_this_block.saturating_add(1);
        self.stats.played = self.stats.played.saturating_add(1);
        self.recompute_active_counts();

        self.push_event(AudioEvent {
            kind: AudioEventKind::Started,
            clip_id: cue.clip_id,
            voice_gen: generation,
            bus,
            drop_reason: DropReason::None,
            detail: String::new(),
        });

        Ok(Some(VoiceHandle {
            slot: slot as u16,
            generation,
        }))
    }

    /// Gracefully stops a live voice using its configured `fade_out_s` ramp (or a
    /// `5 ms` / `240`-sample raised-cosine declick ramp when `fade_out_s == 0.0`).
    pub fn stop(&mut self, handle: VoiceHandle) -> bool {
        let idx = handle.slot as usize;
        if idx >= MAX_VOICES
            || !self.voices[idx].active
            || self.voices[idx].generation != handle.generation
        {
            return false;
        }
        let v = &mut self.voices[idx];
        if !v.stopping {
            v.stopping = true;
            let fade = if v.fade_out_total > 0 {
                v.fade_out_total
            } else {
                DECLICK_SAMPLES as u32
            };
            v.fade_out_total = fade;
            v.fade_out_rem = fade;
            if v.env_stage != EnvStage::Release && v.env_stage != EnvStage::Done {
                v.env_stage = EnvStage::Release;
                v.env_stage_pos = 0;
                v.env_release_start = v.env_level;
            }
        }
        true
    }

    /// Validates and updates a live voice's spatial pose & gain/pitch/pan/occlusion in place.
    #[allow(clippy::too_many_arguments)]
    pub fn update_voice_params(
        &mut self,
        handle: VoiceHandle,
        position: Vec3,
        gain: f32,
        pitch: f32,
        pan: f32,
        min_dist_m: f32,
        max_dist_m: f32,
        occlusion: f32,
        spatial: bool,
    ) -> Result<bool, Error> {
        if !position.x.is_finite()
            || !position.y.is_finite()
            || !position.z.is_finite()
            || position.x.abs() > MAX_AUDIO_COORD
            || position.y.abs() > MAX_AUDIO_COORD
            || position.z.abs() > MAX_AUDIO_COORD
        {
            return Err(audio_err(format!(
                "update_voice_params position {position:?} must be finite and within ±{MAX_AUDIO_COORD}"
            )));
        }
        if !gain.is_finite() || !(0.0..=4.0).contains(&gain) {
            return Err(audio_err(format!(
                "update_voice_params gain={gain} must be finite and in 0.0..=4.0"
            )));
        }
        if !pitch.is_finite() || !(0.25..=4.0).contains(&pitch) {
            return Err(audio_err(format!(
                "update_voice_params pitch={pitch} must be finite and in 0.25..=4.0"
            )));
        }
        if !pan.is_finite() || !(-1.0..=1.0).contains(&pan) {
            return Err(audio_err(format!(
                "update_voice_params pan={pan} must be finite and in -1.0..=1.0"
            )));
        }
        if !min_dist_m.is_finite() || !(0.01..=1_000.0).contains(&min_dist_m) {
            return Err(audio_err(format!(
                "update_voice_params min_dist_m={min_dist_m} must be finite and in 0.01..=1000.0"
            )));
        }
        if !max_dist_m.is_finite() || !(min_dist_m..=10_000.0).contains(&max_dist_m) {
            return Err(audio_err(format!(
                "update_voice_params max_dist_m={max_dist_m} must be finite and in {min_dist_m}..=10000.0"
            )));
        }
        if !occlusion.is_finite() || !(0.0..=1.0).contains(&occlusion) {
            return Err(audio_err(format!(
                "update_voice_params occlusion={occlusion} must be finite and in 0.0..=1.0"
            )));
        }

        let idx = handle.slot as usize;
        if idx >= MAX_VOICES
            || !self.voices[idx].active
            || self.voices[idx].generation != handle.generation
        {
            return Ok(false);
        }
        let Some(clip) = self.bank.get(ClipId(self.voices[idx].clip_id)) else {
            return Ok(false);
        };
        let default_gain = clip.meta.default_gain;
        let v = &mut self.voices[idx];
        v.position = canon_vec3(position);
        v.gain = canon_f32(dmath::clamp(gain * default_gain, 0.0, 16.0));
        v.pitch = canon_f32(pitch);
        v.pan = canon_f32(pan);
        v.min_dist_m = canon_f32(min_dist_m);
        v.max_dist_m = canon_f32(max_dist_m);
        v.occlusion = canon_f32(occlusion);
        v.spatial = spatial;
        Ok(true)
    }

    /// Associates a live ECS entity with its owned [`VoiceHandle`] and triggered `clip_id`,
    /// enforcing `MAX_TRACKED_EMITTERS` so snapshots stay strictly bounded.
    pub(crate) fn set_emitter_voice(
        &mut self,
        ent: Entity,
        handle: VoiceHandle,
        clip_id: u32,
    ) -> Result<(), Error> {
        let key = (ent.index, ent.generation);
        if !self.emitter_voices.contains_key(&key)
            && self.emitter_voices.len() >= MAX_TRACKED_EMITTERS
        {
            return Err(audio_err(format!(
                "tracked emitter bindings exceeded MAX_TRACKED_EMITTERS ({MAX_TRACKED_EMITTERS})"
            )));
        }
        self.emitter_voices
            .insert(key, EmitterBinding { handle, clip_id });
        Ok(())
    }

    pub(crate) fn emitter_voice(&self, ent: Entity) -> Option<EmitterBinding> {
        self.emitter_voices
            .get(&(ent.index, ent.generation))
            .copied()
    }

    pub(crate) fn remove_emitter_voice(&mut self, ent: Entity) -> Option<EmitterBinding> {
        self.emitter_voices.remove(&(ent.index, ent.generation))
    }

    pub(crate) fn emitter_keys(&self) -> Vec<(u32, u32)> {
        self.emitter_voices.keys().copied().collect()
    }

    fn estimate_audibility(&self, v: &VoiceSlot) -> f32 {
        let atten = if v.spatial {
            spatial_attenuation(
                v.position,
                self.listener.position,
                v.min_dist_m,
                v.max_dist_m,
            )
        } else {
            1.0
        };
        let occ = 1.0 - 0.5 * v.occlusion;
        canon_f32(v.gain * atten * occ * v.env_level)
    }

    fn pick_steal_victim(
        &self,
        incoming_priority: u8,
        bus_filter: Option<AudioBus>,
        clip_filter: Option<u32>,
    ) -> Option<usize> {
        let mut best: Option<(usize, u8, f32, u64, u64)> = None;
        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                continue;
            }
            if let Some(bus) = bus_filter
                && v.bus != bus
            {
                continue;
            }
            if let Some(cid) = clip_filter
                && v.clip_id != cid
            {
                continue;
            }
            // Never steal a strictly higher-priority voice.
            if v.priority > incoming_priority {
                continue;
            }
            let aud = self.estimate_audibility(v);
            let replace = match best {
                None => true,
                Some((_, bp, baud, bstart, bgen)) => {
                    // Prefer lowest priority, then quietest, then oldest, then lowest generation.
                    if v.priority != bp {
                        v.priority < bp
                    } else {
                        match aud.total_cmp(&baud) {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Greater => false,
                            std::cmp::Ordering::Equal => {
                                (v.started_sample, v.generation) < (bstart, bgen)
                            }
                        }
                    }
                }
            };
            if replace {
                best = Some((idx, v.priority, aud, v.started_sample, v.generation));
            }
        }
        best.map(|(idx, _, _, _, _)| idx)
    }

    fn steal_slot(&mut self, slot: usize) {
        let victim = self.voices[slot];
        if !victim.active {
            return;
        }
        // Transfer victim's last output amplitude into a 5 ms click-free declick tail.
        if victim.last_out_l.abs() > 1e-6 || victim.last_out_r.abs() > 1e-6 {
            let tail_idx = self
                .tails
                .iter()
                .position(|t| !t.active)
                .unwrap_or_else(|| {
                    // Overwrite tail with fewest remaining samples (closest to silence).
                    self.tails
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, t)| t.rem)
                        .map(|(i, _)| i)
                        .unwrap_or(0)
                });
            self.tails[tail_idx] = DeclickTail {
                active: true,
                bus: victim.bus,
                left: victim.last_out_l,
                right: victim.last_out_r,
                rem: DECLICK_SAMPLES as u16,
                total: DECLICK_SAMPLES as u16,
            };
        }
        self.voices[slot] = VoiceSlot::default();
        self.stats.stolen = self.stats.stolen.saturating_add(1);
        self.push_event(AudioEvent {
            kind: AudioEventKind::Stolen,
            clip_id: victim.clip_id,
            voice_gen: victim.generation,
            bus: victim.bus,
            drop_reason: DropReason::None,
            detail: String::new(),
        });
    }

    fn recompute_active_counts(&mut self) {
        let mut total = 0u32;
        let mut by_bus = [0u32; NUM_BUSES];
        for v in &self.voices {
            if v.active {
                total += 1;
                by_bus[v.bus.index()] += 1;
            }
        }
        self.stats.active_voices = total;
        self.stats.active_by_bus = by_bus;
    }

    /// Mixes exactly one `256`-sample stereo block (`48_000` Hz) into `scratch`,
    /// updates deterministic mixer telemetry + [`AudioQaAccum`], and forwards the
    /// interleaved stereo block to `sink`.
    ///
    /// Performs **zero heap allocations** when `pending_events` is not emitting new strings
    /// (steady-state mixing allocates 0 bytes).
    pub fn mix_block(&mut self, scratch: &mut MixScratch, sink: &mut impl AudioSink) {
        scratch.zero_buses();
        self.starts_this_block = 0;

        let listener_pos = self.listener.position;
        let listener_right = self.listener.right();
        let inv_block = 1.0 / (BLOCK_SAMPLES as f32);

        let mut stopped_any = false;
        for slot in 0..MAX_VOICES {
            if !self.voices[slot].active {
                continue;
            }
            let clip_id = self.voices[slot].clip_id;
            let Some(clip) = self.bank.get(ClipId(clip_id)) else {
                self.voices[slot].active = false;
                stopped_any = true;
                continue;
            };

            let v = &mut self.voices[slot];
            let bus_idx = v.bus.index();

            // Target spatial/stereo gains for this block
            let (atten, pan) = if v.spatial {
                let delta = v.position - listener_pos;
                let dist_sq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
                let dist = dist_sq.sqrt();
                let atten = spatial_attenuation_from_dist(dist, v.min_dist_m, v.max_dist_m);
                let pan = if dist > 1e-4 {
                    dmath::clamp(delta.dot(listener_right) / dist, -1.0, 1.0)
                } else {
                    0.0
                };
                (atten, pan)
            } else {
                (1.0, v.pan)
            };

            let angle = (pan + 1.0) * core::f32::consts::FRAC_PI_4;
            let (sin_a, cos_a) = dmath::sin_cos(angle);
            let occ_gain = 1.0 - 0.5 * v.occlusion;
            let base_gain = v.gain * atten * occ_gain;
            let target_l = canon_f32(base_gain * cos_a);
            let target_r = canon_f32(base_gain * sin_a);

            let (start_l, start_r) = if v.gain_slewed_init {
                (v.cur_gain_l, v.cur_gain_r)
            } else {
                v.gain_slewed_init = true;
                (target_l, target_r)
            };
            let step_l = (target_l - start_l) * inv_block;
            let step_r = (target_r - start_r) * inv_block;

            let lpf_alpha = if v.occlusion > 0.0 {
                let cutoff = 20_000.0 * dmath::powf(600.0 / 20_000.0, v.occlusion);
                1.0 - dmath::exp(-core::f32::consts::TAU * cutoff / (SAMPLE_RATE_HZ as f32))
            } else {
                1.0
            };

            let mut rng = Rng::from_state(v.rng_state);
            let mut finished = false;

            for i in 0..BLOCK_SAMPLES {
                let raw_sample = match &clip.source {
                    ClipSource::Procedural {
                        waveform,
                        freq_hz,
                        duration_s,
                        env,
                    } => {
                        // Advance ADSR envelope
                        let dur_samples = ((f64::from(*duration_s) * f64::from(SAMPLE_RATE_HZ))
                            .round() as u64)
                            .max(1);
                        let env_amp = step_adsr(v, *env, dur_samples);
                        if v.env_stage == EnvStage::Done {
                            finished = true;
                            0.0
                        } else {
                            let osc = match waveform {
                                Waveform::Sine => {
                                    dmath::sin((v.phase as f32) * core::f32::consts::TAU)
                                }
                                Waveform::Triangle => {
                                    let p = v.phase as f32;
                                    if p < 0.25 {
                                        4.0 * p
                                    } else if p < 0.75 {
                                        2.0 - 4.0 * p
                                    } else {
                                        4.0 * p - 4.0
                                    }
                                }
                                Waveform::Saw => 2.0 * (v.phase as f32) - 1.0,
                                Waveform::Square => {
                                    if v.phase < 0.5 {
                                        1.0
                                    } else {
                                        -1.0
                                    }
                                }
                                Waveform::Noise => rng.f32() * 2.0 - 1.0,
                            };
                            let inc = f64::from(*freq_hz) * f64::from(v.pitch)
                                / f64::from(SAMPLE_RATE_HZ);
                            v.phase += inc;
                            v.phase -= v.phase.floor();
                            v.phase = canon_f64(v.phase);
                            osc * env_amp
                        }
                    }
                    ClipSource::Pcm {
                        samples,
                        loop_start,
                        loop_end,
                    } => {
                        let len = samples.len();
                        let loop_s = *loop_start as usize;
                        let loop_e = *loop_end as usize;
                        let has_loop = v.looping && loop_e > loop_s && loop_e <= len;
                        if has_loop && v.pcm_pos >= loop_e as f64 {
                            let span = (loop_e - loop_s) as f64;
                            v.pcm_pos = loop_s as f64 + ((v.pcm_pos - loop_s as f64) % span);
                        }
                        let idx0 = v.pcm_pos.floor() as usize;
                        if idx0 >= len {
                            finished = true;
                            0.0
                        } else {
                            let frac = (v.pcm_pos - (idx0 as f64)) as f32;
                            let s0 = samples[idx0];
                            let idx1 = if has_loop {
                                if idx0 + 1 < loop_e { idx0 + 1 } else { loop_s }
                            } else if idx0 + 1 < len {
                                idx0 + 1
                            } else {
                                idx0
                            };
                            let s1 = samples[idx1];
                            let sample = s0 + (s1 - s0) * frac;
                            v.pcm_pos = canon_f64(v.pcm_pos + f64::from(v.pitch));
                            if has_loop && v.pcm_pos >= loop_e as f64 {
                                let span = (loop_e - loop_s) as f64;
                                v.pcm_pos = loop_s as f64 + ((v.pcm_pos - loop_s as f64) % span);
                            }
                            // Apply end-of-clip smooth fade-out for non-looping PCM if fade_out_total > 0
                            let mut end_fade = 1.0f32;
                            if !has_loop && v.fade_out_total > 0 && !v.stopping {
                                let rem_f = ((len as f64) - v.pcm_pos) / f64::from(v.pitch);
                                let fade_len = (v.fade_out_total as usize).min(len / 2);
                                if fade_len > 0 && rem_f < (fade_len as f64) {
                                    let rem_u = dmath::clamp(rem_f as f32, 0.0, fade_len as f32)
                                        .ceil()
                                        as u32;
                                    end_fade = scratch.declick_down(rem_u, fade_len as u32);
                                }
                            }
                            sample * end_fade
                        }
                    }
                };

                if finished {
                    v.last_out_l = 0.0;
                    v.last_out_r = 0.0;
                    break;
                }

                // Smooth fade-in and explicit stop fade-out ramps
                let mut declick = 1.0f32;
                if v.fade_in_pos < v.fade_in_total {
                    declick *= scratch.declick_up(v.fade_in_pos, v.fade_in_total);
                    v.fade_in_pos += 1;
                }
                if v.stopping {
                    if v.fade_out_rem == 0 {
                        v.last_out_l = 0.0;
                        v.last_out_r = 0.0;
                        finished = true;
                        break;
                    }
                    declick *= scratch.declick_down(v.fade_out_rem, v.fade_out_total);
                    v.fade_out_rem -= 1;
                    if v.fade_out_rem == 0 {
                        finished = true;
                    }
                }

                // Occlusion 1-pole low-pass filter (reset state when occlusion drops to 0.0)
                let filtered = if v.occlusion > 0.0 {
                    v.lpf_state = flush_f32(v.lpf_state + lpf_alpha * (raw_sample - v.lpf_state));
                    v.lpf_state
                } else {
                    v.lpf_state = 0.0;
                    raw_sample
                };

                let mono = filtered * declick;
                let gl = start_l + step_l * (i as f32 + 1.0);
                let gr = start_r + step_r * (i as f32 + 1.0);
                let out_l = flush_f32(mono * gl);
                let out_r = flush_f32(mono * gr);

                scratch.bus_l[bus_idx][i] = flush_f32(scratch.bus_l[bus_idx][i] + out_l);
                scratch.bus_r[bus_idx][i] = flush_f32(scratch.bus_r[bus_idx][i] + out_r);
                v.last_out_l = out_l;
                v.last_out_r = out_r;
                v.age_samples = v.age_samples.saturating_add(1);

                if finished {
                    break;
                }
            }

            v.cur_gain_l = target_l;
            v.cur_gain_r = target_r;
            v.rng_state = rng.state();

            if finished {
                let vgen = v.generation;
                let bus = v.bus;
                self.voices[slot] = VoiceSlot::default();
                stopped_any = true;
                self.push_event(AudioEvent {
                    kind: AudioEventKind::Stopped,
                    clip_id,
                    voice_gen: vgen,
                    bus,
                    drop_reason: DropReason::None,
                    detail: String::new(),
                });
            }
        }

        // Mix click-free stolen voice declick tails onto their respective buses.
        for tail in &mut self.tails {
            if !tail.active {
                continue;
            }
            let bus_idx = tail.bus.index();
            for i in 0..BLOCK_SAMPLES {
                if tail.rem == 0 {
                    tail.active = false;
                    break;
                }
                let g = scratch.declick_down(u32::from(tail.rem), u32::from(tail.total));
                scratch.bus_l[bus_idx][i] =
                    flush_f32(scratch.bus_l[bus_idx][i] + flush_f32(tail.left * g));
                scratch.bus_r[bus_idx][i] =
                    flush_f32(scratch.bus_r[bus_idx][i] + flush_f32(tail.right * g));
                tail.rem -= 1;
                if tail.rem == 0 {
                    tail.active = false;
                    break;
                }
            }
        }

        // Bus sum in f64 + master gain + mute mask + clip/over metering (overflow-proof)
        let bus_gains = self.config.bus_gains();
        let mute_mask = self.config.mute_mask;
        let master_muted = (mute_mask & AudioBus::Master.mute_bit()) != 0;
        let master_scale = if master_muted {
            0.0f64
        } else {
            f64::from(canon_f32(
                bus_gains[AudioBus::Master.index()] * self.listener.gain,
            ))
        };

        let mut block_clipped = false;
        for i in 0..BLOCK_SAMPLES {
            let mut sum_l = 0.0f64;
            let mut sum_r = 0.0f64;
            if !master_muted {
                sum_l += f64::from(scratch.bus_l[0][i]);
                sum_r += f64::from(scratch.bus_r[0][i]);
                for b in 1..NUM_BUSES {
                    if (mute_mask & (1u8 << (b as u8))) == 0 {
                        let bg = f64::from(bus_gains[b]);
                        sum_l += f64::from(scratch.bus_l[b][i]) * bg;
                        sum_r += f64::from(scratch.bus_r[b][i]) * bg;
                    }
                }
                sum_l *= master_scale;
                sum_r *= master_scale;
            }

            let sum_l_f32 = dmath::clamp_f64(sum_l, -1e6, 1e6) as f32;
            let sum_r_f32 = dmath::clamp_f64(sum_r, -1e6, 1e6) as f32;
            let abs_l = sum_l_f32.abs();
            let abs_r = sum_r_f32.abs();
            let raw_peak = dmath::max(abs_l, abs_r);
            self.stats.peak_abs = canon_f32(dmath::max(self.stats.peak_abs, raw_peak));

            if abs_l > 1.0 {
                self.stats.over_samples = self.stats.over_samples.saturating_add(1);
            }
            if abs_r > 1.0 {
                self.stats.over_samples = self.stats.over_samples.saturating_add(1);
            }
            if abs_l >= 0.999 {
                self.stats.clipped_samples = self.stats.clipped_samples.saturating_add(1);
                block_clipped = true;
            }
            if abs_r >= 0.999 {
                self.stats.clipped_samples = self.stats.clipped_samples.saturating_add(1);
                block_clipped = true;
            }

            scratch.out_stereo[i * 2] = flush_f32(dmath::clamp(sum_l_f32, -1.0, 1.0));
            scratch.out_stereo[i * 2 + 1] = flush_f32(dmath::clamp(sum_r_f32, -1.0, 1.0));
        }

        if block_clipped {
            self.push_event(AudioEvent {
                kind: AudioEventKind::Clipped,
                clip_id: 0,
                voice_gen: 0,
                bus: AudioBus::Master,
                drop_reason: DropReason::None,
                detail: String::new(),
            });
        }

        if stopped_any {
            self.recompute_active_counts();
        }

        let block_index = self.stats.blocks_mixed;
        self.stats.blocks_mixed = self.stats.blocks_mixed.saturating_add(1);
        self.stats.sample_clock = self.stats.sample_clock.saturating_add(BLOCK_SAMPLES as u64);

        self.qa
            .observe_block(&scratch.out_stereo, DEFAULT_CLICK_STEP_THRESHOLD);
        sink.on_block(block_index, &scratch.out_stereo);
    }

    /// Mixes `count` consecutive 256-sample blocks into `sink` using reusable `scratch`.
    pub fn mix_blocks(
        &mut self,
        count: usize,
        scratch: &mut MixScratch,
        sink: &mut impl AudioSink,
    ) {
        for _ in 0..count {
            self.mix_block(scratch, sink);
        }
    }

    /// Snapshots deterministic mixer telemetry into an [`AudioTelemetry`] resource.
    pub fn fill_telemetry(&self, steps: u64, out: &mut AudioTelemetry) {
        let [low, mid, high] = self.qa.band_ratios();
        let lufs = self.qa.integrated_lufs();
        out.steps = steps;
        out.blocks_mixed = self.stats.blocks_mixed;
        out.sample_clock = self.stats.sample_clock;
        out.played = self.stats.played;
        out.active_voices = self.stats.active_voices;
        out.stolen = self.stats.stolen;
        out.dropped = self.stats.dropped;
        out.clipped_samples = self.stats.clipped_samples;
        out.over_samples = self.stats.over_samples;
        out.peak_abs = canon_f32(self.stats.peak_abs);
        out.rms_dbfs = self.qa.rms_dbfs();
        out.peak_dbfs = self.qa.peak_dbfs();
        out.max_abs_dc = self.qa.max_abs_dc();
        out.silence_ratio = self.qa.silence_ratio();
        out.click_count = self.qa.click_count;
        out.max_step = canon_f32(self.qa.max_step);
        out.has_lufs = lufs.is_some();
        out.integrated_lufs = lufs.unwrap_or(DB_FLOOR);
        out.band_low = low;
        out.band_mid = mid;
        out.band_high = high;
    }

    /// Encodes complete deterministic audio state into canonical `SAUD` v1 bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&SAUD_MAGIC);
        put_u32(&mut buf, SAUD_VERSION);
        put_u64(&mut buf, self.seed);
        put_f64(&mut buf, self.fractional_frames);
        put_u64(&mut buf, self.next_generation);
        put_u32(&mut buf, self.starts_this_block);

        // Config
        put_bool(&mut buf, self.config.enabled);
        put_bool(&mut buf, self.config.mix_in_step);
        put_f32(&mut buf, self.config.master_gain);
        put_f32(&mut buf, self.config.sfx_gain);
        put_f32(&mut buf, self.config.music_gain);
        put_f32(&mut buf, self.config.voice_gain);
        put_f32(&mut buf, self.config.ambience_gain);
        put_u32(&mut buf, self.config.max_voices);
        put_u32(&mut buf, self.config.sfx_max_voices);
        put_u32(&mut buf, self.config.music_max_voices);
        put_u32(&mut buf, self.config.voice_max_voices);
        put_u32(&mut buf, self.config.ambience_max_voices);
        put_u32(&mut buf, self.config.max_starts_per_block);
        buf.push(self.config.mute_mask);

        // Listener
        put_vec3(&mut buf, self.listener.position);
        put_vec3(&mut buf, self.listener.forward);
        put_vec3(&mut buf, self.listener.up);
        put_f32(&mut buf, self.listener.gain);

        // Stats
        put_u64(&mut buf, self.stats.played);
        put_u32(&mut buf, self.stats.active_voices);
        for c in self.stats.active_by_bus {
            put_u32(&mut buf, c);
        }
        put_u64(&mut buf, self.stats.stolen);
        put_u64(&mut buf, self.stats.dropped);
        for c in self.stats.drops_by_reason {
            put_u64(&mut buf, c);
        }
        put_u64(&mut buf, self.stats.clipped_samples);
        put_u64(&mut buf, self.stats.over_samples);
        put_f32(&mut buf, self.stats.peak_abs);
        put_u64(&mut buf, self.stats.blocks_mixed);
        put_u64(&mut buf, self.stats.sample_clock);

        // QA accumulator
        put_u64(&mut buf, self.qa.frames);
        put_u64(&mut buf, self.qa.total_blocks);
        put_u64(&mut buf, self.qa.silent_blocks);
        put_f64(&mut buf, self.qa.sum_l);
        put_f64(&mut buf, self.qa.sum_r);
        put_f64(&mut buf, self.qa.sum_sq);
        put_f32(&mut buf, self.qa.peak_abs);
        put_bool(&mut buf, self.qa.has_prev_sample);
        put_f32(&mut buf, self.qa.prev_l);
        put_f32(&mut buf, self.qa.prev_r);
        put_u64(&mut buf, self.qa.click_count);
        put_f32(&mut buf, self.qa.max_step);
        for bq in [
            self.qa.k_shelf_l,
            self.qa.k_hp_l,
            self.qa.k_shelf_r,
            self.qa.k_hp_r,
            self.qa.lp_250,
            self.qa.hp_250,
            self.qa.lp_4000,
            self.qa.hp_4000,
        ] {
            put_f64(&mut buf, bq.z1);
            put_f64(&mut buf, bq.z2);
        }
        for e in self.qa.sub_energy {
            put_f64(&mut buf, e);
        }
        put_f64(&mut buf, self.qa.cur_sub_energy);
        put_u32(&mut buf, self.qa.cur_sub_frames);
        put_u64(&mut buf, self.qa.sub_count);
        put_f64(&mut buf, self.qa.abs_gated_energy_sum);
        put_u64(&mut buf, self.qa.abs_gated_blocks);
        for &bin in &self.qa.lufs_hist {
            put_u32(&mut buf, bin);
        }
        put_f64(&mut buf, self.qa.band_low_sq);
        put_f64(&mut buf, self.qa.band_mid_sq);
        put_f64(&mut buf, self.qa.band_high_sq);

        // AudioBank (strictly ascending ClipId order)
        put_u32(&mut buf, self.bank.len() as u32);
        for (&id, def) in self.bank.iter() {
            put_u32(&mut buf, id.0);
            put_u32(&mut buf, def.name.len() as u32);
            buf.extend_from_slice(def.name.as_bytes());
            buf.push(def.meta.bus.index() as u8);
            buf.push(def.meta.priority);
            put_f32(&mut buf, def.meta.cull_range_m);
            put_f32(&mut buf, def.meta.cooldown_s);
            put_u32(&mut buf, def.meta.max_instances);
            put_f32(&mut buf, def.meta.default_gain);
            put_bool(&mut buf, def.meta.looping);
            match &def.source {
                ClipSource::Procedural {
                    waveform,
                    freq_hz,
                    duration_s,
                    env,
                } => {
                    buf.push(0);
                    buf.push(waveform.to_u8());
                    put_f32(&mut buf, *freq_hz);
                    put_f32(&mut buf, *duration_s);
                    put_f32(&mut buf, env.attack_s);
                    put_f32(&mut buf, env.decay_s);
                    put_f32(&mut buf, env.sustain);
                    put_f32(&mut buf, env.release_s);
                }
                ClipSource::Pcm {
                    samples,
                    loop_start,
                    loop_end,
                } => {
                    buf.push(1);
                    put_u32(&mut buf, *loop_start);
                    put_u32(&mut buf, *loop_end);
                    put_u32(&mut buf, samples.len() as u32);
                    for &s in samples {
                        put_f32(&mut buf, s);
                    }
                }
            }
        }

        // Active voices (only active slots with their slot index)
        let active_voices: Vec<(u16, &VoiceSlot)> = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.active)
            .map(|(i, v)| (i as u16, v))
            .collect();
        put_u32(&mut buf, active_voices.len() as u32);
        for (slot_idx, v) in active_voices {
            put_u16(&mut buf, slot_idx);
            put_u64(&mut buf, v.generation);
            put_u32(&mut buf, v.clip_id);
            buf.push(v.bus.index() as u8);
            buf.push(v.priority);
            put_u64(&mut buf, v.started_sample);
            put_f32(&mut buf, v.gain);
            put_f32(&mut buf, v.pitch);
            put_f32(&mut buf, v.pan);
            put_bool(&mut buf, v.spatial);
            put_vec3(&mut buf, v.position);
            put_f32(&mut buf, v.min_dist_m);
            put_f32(&mut buf, v.max_dist_m);
            put_f32(&mut buf, v.occlusion);
            put_bool(&mut buf, v.looping);
            put_f64(&mut buf, v.phase);
            put_f64(&mut buf, v.pcm_pos);
            put_u64(&mut buf, v.age_samples);
            buf.push(v.env_stage.to_u8());
            put_u32(&mut buf, v.env_stage_pos);
            put_f32(&mut buf, v.env_level);
            put_f32(&mut buf, v.env_release_start);
            put_u32(&mut buf, v.fade_in_pos);
            put_u32(&mut buf, v.fade_in_total);
            put_u32(&mut buf, v.fade_out_rem);
            put_u32(&mut buf, v.fade_out_total);
            put_bool(&mut buf, v.stopping);
            put_f32(&mut buf, v.lpf_state);
            put_bool(&mut buf, v.gain_slewed_init);
            put_f32(&mut buf, v.cur_gain_l);
            put_f32(&mut buf, v.cur_gain_r);
            put_f32(&mut buf, v.last_out_l);
            put_f32(&mut buf, v.last_out_r);
            for word in v.rng_state {
                put_u64(&mut buf, word);
            }
        }

        // Active declick tails
        let active_tails: Vec<(u16, &DeclickTail)> = self
            .tails
            .iter()
            .enumerate()
            .filter(|(_, t)| t.active)
            .map(|(i, t)| (i as u16, t))
            .collect();
        put_u32(&mut buf, active_tails.len() as u32);
        for (slot_idx, t) in active_tails {
            put_u16(&mut buf, slot_idx);
            buf.push(t.bus.index() as u8);
            put_f32(&mut buf, t.left);
            put_f32(&mut buf, t.right);
            put_u16(&mut buf, t.rem);
            put_u16(&mut buf, t.total);
        }

        // Cooldowns (strictly ascending clip_id)
        put_u32(&mut buf, self.cooldowns.len() as u32);
        for (&cid, &sample) in &self.cooldowns {
            put_u32(&mut buf, cid);
            put_u64(&mut buf, sample);
        }

        // Emitter-to-voice bindings (strictly ascending (index, ent_gen))
        put_u32(&mut buf, self.emitter_voices.len() as u32);
        for (&(idx, ent_gen), &binding) in &self.emitter_voices {
            put_u32(&mut buf, idx);
            put_u32(&mut buf, ent_gen);
            put_u16(&mut buf, binding.handle.slot);
            put_u64(&mut buf, binding.handle.generation);
            put_u32(&mut buf, binding.clip_id);
        }

        // Pending lifecycle events (bounded by MAX_PENDING_EVENTS)
        put_u32(&mut buf, self.pending_events.len() as u32);
        for ev in &self.pending_events {
            buf.push(ev.kind.to_u8());
            put_u32(&mut buf, ev.clip_id);
            put_u64(&mut buf, ev.voice_gen);
            buf.push(ev.bus.index() as u8);
            buf.push(ev.drop_reason.index() as u8);
            let mut clamped_len = ev.detail.len().min(256);
            while clamped_len > 0 && !ev.detail.is_char_boundary(clamped_len) {
                clamped_len -= 1;
            }
            let detail_bytes = &ev.detail.as_bytes()[..clamped_len];
            put_u32(&mut buf, detail_bytes.len() as u32);
            buf.extend_from_slice(detail_bytes);
        }

        buf
    }

    /// Decodes canonical `SAUD` v1 bytes with strict DoS, ordering, finiteness,
    /// cross-field invariant, and negative-zero rejection.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = Reader::new(bytes);
        let magic = r.take_bytes(4)?;
        if magic != SAUD_MAGIC {
            return Err(Error::snapshot("invalid SAUD magic header"));
        }
        let version = r.take_u32()?;
        if version != SAUD_VERSION {
            return Err(Error::snapshot(format!(
                "unsupported SAUD version {version} (expected {SAUD_VERSION})"
            )));
        }
        let seed = r.take_u64()?;
        let fractional_frames = r.take_strict_f64("fractional_frames")?;
        if !(0.0..1_000_000.0).contains(&fractional_frames) {
            return Err(Error::snapshot("SAUD fractional_frames out of range"));
        }
        let next_generation = r.take_u64()?;
        if next_generation == 0 {
            return Err(Error::snapshot("SAUD next_generation must be >= 1"));
        }
        let starts_this_block = r.take_u32()?;
        if starts_this_block > MAX_VOICES as u32 {
            return Err(Error::snapshot("SAUD starts_this_block exceeds MAX_VOICES"));
        }

        let config = AudioConfig {
            enabled: r.take_bool()?,
            mix_in_step: r.take_bool()?,
            master_gain: r.take_strict_f32("config.master_gain")?,
            sfx_gain: r.take_strict_f32("config.sfx_gain")?,
            music_gain: r.take_strict_f32("config.music_gain")?,
            voice_gain: r.take_strict_f32("config.voice_gain")?,
            ambience_gain: r.take_strict_f32("config.ambience_gain")?,
            max_voices: r.take_u32()?,
            sfx_max_voices: r.take_u32()?,
            music_max_voices: r.take_u32()?,
            voice_max_voices: r.take_u32()?,
            ambience_max_voices: r.take_u32()?,
            max_starts_per_block: r.take_u32()?,
            mute_mask: r.take_u8()?,
        };
        config
            .validate()
            .map_err(|e| Error::snapshot(format!("SAUD invalid AudioConfig: {}", e.message)))?;

        let raw_listener = Listener {
            position: r.take_strict_vec3("listener.position")?,
            forward: r.take_strict_vec3("listener.forward")?,
            up: r.take_strict_vec3("listener.up")?,
            gain: r.take_strict_f32("listener.gain")?,
        };
        let fwd_len = raw_listener.forward.length();
        let up_len = raw_listener.up.length();
        let fwd_dot_up = raw_listener.forward.dot(raw_listener.up);
        if !fwd_len.is_finite()
            || !up_len.is_finite()
            || !fwd_dot_up.is_finite()
            || (fwd_len - 1.0).abs() > 1e-4
            || (up_len - 1.0).abs() > 1e-4
            || fwd_dot_up.abs() > 1e-4
        {
            return Err(Error::snapshot(
                "SAUD listener forward/up basis must be orthonormal",
            ));
        }
        let listener = raw_listener
            .validated()
            .map_err(|e| Error::snapshot(format!("SAUD invalid Listener: {}", e.message)))?;

        let played = r.take_u64()?;
        let active_voices = r.take_u32()?;
        if active_voices > MAX_VOICES as u32 {
            return Err(Error::snapshot(
                "SAUD stats.active_voices exceeds MAX_VOICES",
            ));
        }
        let mut active_by_bus = [0u32; NUM_BUSES];
        for c in &mut active_by_bus {
            *c = r.take_u32()?;
            if *c > MAX_VOICES as u32 {
                return Err(Error::snapshot(
                    "SAUD stats.active_by_bus exceeds MAX_VOICES",
                ));
            }
        }
        let stolen = r.take_u64()?;
        let dropped = r.take_u64()?;
        let mut drops_by_reason = [0u64; crate::types::NUM_DROP_REASONS];
        let mut drops_sum = 0u64;
        for c in &mut drops_by_reason {
            *c = r.take_u64()?;
            drops_sum = drops_sum
                .checked_add(*c)
                .ok_or_else(|| Error::snapshot("SAUD stats.drops_by_reason sum overflow"))?;
        }
        if drops_by_reason[DropReason::None.index()] != 0 {
            return Err(Error::snapshot(
                "SAUD stats.drops_by_reason[None] must be 0",
            ));
        }
        if dropped != drops_sum {
            return Err(Error::snapshot(
                "SAUD stats.dropped does not equal sum of drops_by_reason",
            ));
        }
        let clipped_samples = r.take_u64()?;
        let over_samples = r.take_u64()?;
        if over_samples > clipped_samples {
            return Err(Error::snapshot(
                "SAUD stats.over_samples exceeds stats.clipped_samples",
            ));
        }
        let peak_abs = r.take_strict_f32("stats.peak_abs")?;
        if !(0.0..=1e6).contains(&peak_abs) {
            return Err(Error::snapshot(
                "SAUD stats.peak_abs out of range (0.0..=1e6)",
            ));
        }
        let blocks_mixed = r.take_u64()?;
        let sample_clock = r.take_u64()?;
        let expected_clock = blocks_mixed
            .checked_mul(BLOCK_SAMPLES as u64)
            .ok_or_else(|| Error::snapshot("SAUD stats.blocks_mixed overflow"))?;
        if sample_clock != expected_clock {
            return Err(Error::snapshot(
                "SAUD stats.sample_clock does not match blocks_mixed * BLOCK_SAMPLES",
            ));
        }
        if clipped_samples > sample_clock.saturating_mul(2) {
            return Err(Error::snapshot(
                "SAUD stats.clipped_samples exceeds total mixed channel samples",
            ));
        }
        let stats = AudioStats {
            played,
            active_voices,
            active_by_bus,
            stolen,
            dropped,
            drops_by_reason,
            clipped_samples,
            over_samples,
            peak_abs,
            blocks_mixed,
            sample_clock,
        };

        let mut qa = AudioQaAccum::new();
        qa.frames = r.take_u64()?;
        qa.total_blocks = r.take_u64()?;
        qa.silent_blocks = r.take_u64()?;
        if qa.total_blocks != stats.blocks_mixed || qa.frames != stats.sample_clock {
            return Err(Error::snapshot(
                "SAUD qa block/frame counts do not match stats",
            ));
        }
        if qa.silent_blocks > qa.total_blocks {
            return Err(Error::snapshot("SAUD qa.silent_blocks > qa.total_blocks"));
        }
        qa.sum_l = r.take_strict_f64("qa.sum_l")?;
        qa.sum_r = r.take_strict_f64("qa.sum_r")?;
        if qa.sum_l.abs() > 1e18 || qa.sum_r.abs() > 1e18 {
            return Err(Error::snapshot("SAUD qa.sum_l/sum_r out of range"));
        }
        qa.sum_sq = r.take_strict_f64("qa.sum_sq")?;
        if !(0.0..=1e24).contains(&qa.sum_sq) {
            return Err(Error::snapshot("SAUD qa.sum_sq out of range"));
        }
        qa.peak_abs = r.take_strict_f32("qa.peak_abs")?;
        if !(0.0..=MAX_PCM_AMPLITUDE).contains(&qa.peak_abs) {
            return Err(Error::snapshot("SAUD qa.peak_abs out of range"));
        }
        qa.has_prev_sample = r.take_bool()?;
        qa.prev_l = r.take_strict_f32("qa.prev_l")?;
        qa.prev_r = r.take_strict_f32("qa.prev_r")?;
        if qa.prev_l.abs() > MAX_PCM_AMPLITUDE || qa.prev_r.abs() > MAX_PCM_AMPLITUDE {
            return Err(Error::snapshot("SAUD qa.prev_l/prev_r out of range"));
        }
        if qa.frames == 0 {
            if qa.has_prev_sample || qa.prev_l != 0.0 || qa.prev_r != 0.0 {
                return Err(Error::snapshot(
                    "SAUD qa.has_prev_sample/prev_l/prev_r must be zero at frame 0",
                ));
            }
        } else if !qa.has_prev_sample {
            return Err(Error::snapshot(
                "SAUD qa.has_prev_sample must be true when qa.frames > 0",
            ));
        }
        qa.click_count = r.take_u64()?;
        if qa.click_count > qa.frames.saturating_mul(2) {
            return Err(Error::snapshot("SAUD qa.click_count exceeds frame count"));
        }
        qa.max_step = r.take_strict_f32("qa.max_step")?;
        if !(0.0..=(2.0 * MAX_PCM_AMPLITUDE)).contains(&qa.max_step) {
            return Err(Error::snapshot("SAUD qa.max_step out of range"));
        }
        for bq in [
            &mut qa.k_shelf_l,
            &mut qa.k_hp_l,
            &mut qa.k_shelf_r,
            &mut qa.k_hp_r,
            &mut qa.lp_250,
            &mut qa.hp_250,
            &mut qa.lp_4000,
            &mut qa.hp_4000,
        ] {
            bq.z1 = r.take_strict_f64("qa.biquad.z1")?;
            bq.z2 = r.take_strict_f64("qa.biquad.z2")?;
            if bq.z1.abs() > 1e12 || bq.z2.abs() > 1e12 {
                return Err(Error::snapshot("SAUD qa biquad state out of range"));
            }
        }
        for e in &mut qa.sub_energy {
            *e = r.take_strict_f64("qa.sub_energy")?;
            if !(0.0..=1e24).contains(e) {
                return Err(Error::snapshot("SAUD qa.sub_energy out of range"));
            }
        }
        qa.cur_sub_energy = r.take_strict_f64("qa.cur_sub_energy")?;
        if !(0.0..=1e24).contains(&qa.cur_sub_energy) {
            return Err(Error::snapshot("SAUD qa.cur_sub_energy out of range"));
        }
        qa.cur_sub_frames = r.take_u32()?;
        qa.sub_count = r.take_u64()?;
        let expected_sub_count = qa.frames / u64::from(LUFS_SUB_BLOCK_FRAMES);
        let expected_cur_sub_frames = (qa.frames % u64::from(LUFS_SUB_BLOCK_FRAMES)) as u32;
        if qa.sub_count != expected_sub_count || qa.cur_sub_frames != expected_cur_sub_frames {
            return Err(Error::snapshot(
                "SAUD qa.sub_count / cur_sub_frames inconsistent with qa.frames",
            ));
        }
        qa.abs_gated_energy_sum = r.take_strict_f64("qa.abs_gated_energy_sum")?;
        if !(0.0..=1e24).contains(&qa.abs_gated_energy_sum) {
            return Err(Error::snapshot("SAUD qa.abs_gated_energy_sum out of range"));
        }
        qa.abs_gated_blocks = r.take_u64()?;
        if qa.abs_gated_blocks > qa.sub_count.saturating_sub(3) {
            return Err(Error::snapshot(
                "SAUD qa.abs_gated_blocks exceeds completed 400 ms gating blocks",
            ));
        }
        let mut hist_sum = 0u64;
        for bin in &mut qa.lufs_hist {
            *bin = r.take_u32()?;
            hist_sum = hist_sum.saturating_add(u64::from(*bin));
        }
        if hist_sum != qa.abs_gated_blocks {
            return Err(Error::snapshot(
                "SAUD qa.lufs_hist sum does not match qa.abs_gated_blocks",
            ));
        }
        qa.band_low_sq = r.take_strict_f64("qa.band_low_sq")?;
        qa.band_mid_sq = r.take_strict_f64("qa.band_mid_sq")?;
        qa.band_high_sq = r.take_strict_f64("qa.band_high_sq")?;
        if !(0.0..=1e24).contains(&qa.band_low_sq)
            || !(0.0..=1e24).contains(&qa.band_mid_sq)
            || !(0.0..=1e24).contains(&qa.band_high_sq)
        {
            return Err(Error::snapshot("SAUD band energy out of range"));
        }

        // AudioBank
        let clip_count = r.take_u32()? as usize;
        if clip_count > MAX_BANK_CLIPS || clip_count > r.remaining() / 24 {
            return Err(Error::snapshot(format!(
                "SAUD clip_count {clip_count} exceeds bounds"
            )));
        }
        let mut bank = AudioBank::new();
        let mut prev_clip_id: Option<u32> = None;
        let mut total_pcm_samples = 0usize;
        for _ in 0..clip_count {
            let id = r.take_u32()?;
            if let Some(prev) = prev_clip_id
                && id <= prev
            {
                return Err(Error::snapshot(
                    "SAUD bank clips must be strictly ascending by ClipId",
                ));
            }
            prev_clip_id = Some(id);

            let name_len = r.take_u32()? as usize;
            if name_len == 0 || name_len > MAX_CLIP_NAME_BYTES || name_len > r.remaining() {
                return Err(Error::snapshot("SAUD invalid clip name length"));
            }
            let name_bytes = r.take_bytes(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| Error::snapshot("SAUD clip name is not valid UTF-8"))?
                .to_owned();

            let bus = AudioBus::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD invalid clip bus tag"))?;
            let priority = r.take_u8()?;
            let cull_range_m = r.take_strict_f32("clip.cull_range_m")?;
            let cooldown_s = r.take_strict_f32("clip.cooldown_s")?;
            let max_instances = r.take_u32()?;
            let default_gain = r.take_strict_f32("clip.default_gain")?;
            let looping = r.take_bool()?;
            let meta = crate::bank::ClipMeta {
                bus,
                priority,
                cull_range_m,
                cooldown_s,
                max_instances,
                default_gain,
                looping,
            };

            let src_tag = r.take_u8()?;
            let source = match src_tag {
                0 => {
                    let waveform = Waveform::from_u8(r.take_u8()?)
                        .ok_or_else(|| Error::snapshot("SAUD invalid waveform tag"))?;
                    let freq_hz = r.take_strict_f32("clip.freq_hz")?;
                    let duration_s = r.take_strict_f32("clip.duration_s")?;
                    let attack_s = r.take_strict_f32("clip.env.attack_s")?;
                    let decay_s = r.take_strict_f32("clip.env.decay_s")?;
                    let sustain = r.take_strict_f32("clip.env.sustain")?;
                    let release_s = r.take_strict_f32("clip.env.release_s")?;
                    ClipSource::Procedural {
                        waveform,
                        freq_hz,
                        duration_s,
                        env: crate::bank::AdsrEnv {
                            attack_s,
                            decay_s,
                            sustain,
                            release_s,
                        },
                    }
                }
                1 => {
                    let loop_start = r.take_u32()?;
                    let loop_end = r.take_u32()?;
                    let sample_count = r.take_u32()? as usize;
                    let next_total = total_pcm_samples.saturating_add(sample_count);
                    if sample_count == 0
                        || sample_count > MAX_PCM_SAMPLES_PER_CLIP
                        || next_total > MAX_BANK_PCM_SAMPLES
                        || sample_count > r.remaining() / 4
                    {
                        return Err(Error::snapshot("SAUD invalid PCM sample count"));
                    }
                    total_pcm_samples = next_total;
                    let mut samples = Vec::with_capacity(sample_count);
                    for _ in 0..sample_count {
                        samples.push(r.take_strict_f32("clip.pcm_sample")?);
                    }
                    ClipSource::Pcm {
                        samples,
                        loop_start,
                        loop_end,
                    }
                }
                _ => return Err(Error::snapshot("SAUD invalid ClipSource tag")),
            };

            bank.register(ClipId(id), name, meta, source)
                .map_err(|e| Error::snapshot(format!("SAUD invalid clip: {}", e.message)))?;
        }

        // Active voices
        let voice_count = r.take_u32()? as usize;
        if voice_count > MAX_VOICES || voice_count > r.remaining() / 128 {
            return Err(Error::snapshot("SAUD active voice count out of bounds"));
        }
        let mut voices = [VoiceSlot::default(); MAX_VOICES];
        let mut prev_slot: Option<u16> = None;
        let mut seen_generations: BTreeSet<u64> = BTreeSet::new();
        let max_fade_samples = 10 * SAMPLE_RATE_HZ;
        for _ in 0..voice_count {
            let slot_idx = r.take_u16()?;
            if slot_idx as usize >= MAX_VOICES {
                return Err(Error::snapshot("SAUD voice slot out of range"));
            }
            if let Some(prev) = prev_slot
                && slot_idx <= prev
            {
                return Err(Error::snapshot(
                    "SAUD active voices must be strictly ascending by slot index",
                ));
            }
            prev_slot = Some(slot_idx);

            let generation = r.take_u64()?;
            if generation == 0 || generation >= next_generation {
                return Err(Error::snapshot(
                    "SAUD active voice generation out of range (1..next_generation)",
                ));
            }
            if !seen_generations.insert(generation) {
                return Err(Error::snapshot("SAUD duplicate active voice generation"));
            }
            let clip_id = r.take_u32()?;
            let Some(clip) = bank.get(ClipId(clip_id)) else {
                return Err(Error::snapshot(
                    "SAUD active voice references unknown clip_id",
                ));
            };
            let bus = AudioBus::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD voice invalid bus tag"))?;
            let priority = r.take_u8()?;
            let started_sample = r.take_u64()?;
            if started_sample > stats.sample_clock {
                return Err(Error::snapshot(
                    "SAUD voice started_sample exceeds stats.sample_clock",
                ));
            }
            let gain = r.take_strict_f32("voice.gain")?;
            let pitch = r.take_strict_f32("voice.pitch")?;
            let pan = r.take_strict_f32("voice.pan")?;
            let spatial = r.take_bool()?;
            let position = r.take_strict_vec3("voice.position")?;
            let min_dist_m = r.take_strict_f32("voice.min_dist_m")?;
            let max_dist_m = r.take_strict_f32("voice.max_dist_m")?;
            let occlusion = r.take_strict_f32("voice.occlusion")?;
            let looping = r.take_bool()?;
            let phase = r.take_strict_f64("voice.phase")?;
            let pcm_pos = r.take_strict_f64("voice.pcm_pos")?;
            let age_samples = r.take_u64()?;
            let env_stage = EnvStage::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD voice invalid EnvStage tag"))?;
            let env_stage_pos = r.take_u32()?;
            let env_level = r.take_strict_f32("voice.env_level")?;
            let env_release_start = r.take_strict_f32("voice.env_release_start")?;
            let fade_in_pos = r.take_u32()?;
            let fade_in_total = r.take_u32()?;
            let fade_out_rem = r.take_u32()?;
            let fade_out_total = r.take_u32()?;
            let stopping = r.take_bool()?;
            let lpf_state = r.take_strict_f32("voice.lpf_state")?;
            let gain_slewed_init = r.take_bool()?;
            let cur_gain_l = r.take_strict_f32("voice.cur_gain_l")?;
            let cur_gain_r = r.take_strict_f32("voice.cur_gain_r")?;
            let last_out_l = r.take_strict_f32("voice.last_out_l")?;
            let last_out_r = r.take_strict_f32("voice.last_out_r")?;
            let rng_state = [r.take_u64()?, r.take_u64()?, r.take_u64()?, r.take_u64()?];

            if !(0.0..=16.0).contains(&gain)
                || !(0.25..=4.0).contains(&pitch)
                || !(-1.0..=1.0).contains(&pan)
                || position.x.abs() > MAX_AUDIO_COORD
                || position.y.abs() > MAX_AUDIO_COORD
                || position.z.abs() > MAX_AUDIO_COORD
                || !(0.01..=1_000.0).contains(&min_dist_m)
                || !(min_dist_m..=10_000.0).contains(&max_dist_m)
                || !(0.0..=1.0).contains(&occlusion)
                || !(0.0..1.0).contains(&phase)
                || pcm_pos < 0.0
                || !(0.0..=1.0).contains(&env_level)
                || !(0.0..=1.0).contains(&env_release_start)
                || env_stage == EnvStage::Done
                || fade_in_total > max_fade_samples
                || fade_in_pos > fade_in_total
                || fade_out_total > max_fade_samples
                || fade_out_rem > fade_out_total
                || (stopping && (fade_out_total == 0 || fade_out_rem == 0))
                || lpf_state.abs() > 1e6
                || cur_gain_l.abs() > 1e4
                || cur_gain_r.abs() > 1e4
                || last_out_l.abs() > 1e4
                || last_out_r.abs() > 1e4
                || rng_state == [0; 4]
            {
                return Err(Error::snapshot("SAUD voice parameter out of range"));
            }

            // Clip-source-specific DSP cursor & ADSR invariants
            match &clip.source {
                ClipSource::Procedural { env, .. } => {
                    if pcm_pos != 0.0 {
                        return Err(Error::snapshot(
                            "SAUD procedural voice must have pcm_pos == 0.0",
                        ));
                    }
                    let env_ok = match env_stage {
                        EnvStage::Attack => {
                            let att = env.attack_samples();
                            att > 0 && env_stage_pos < att
                        }
                        EnvStage::Decay => {
                            let dec = env.decay_samples();
                            dec > 0 && env_stage_pos < dec
                        }
                        EnvStage::Sustain => env_stage_pos == 0,
                        EnvStage::Release => {
                            let rel = env.release_samples();
                            if rel == 0 {
                                env_stage_pos == 0 && stopping && fade_out_rem > 0
                            } else {
                                env_stage_pos < rel
                            }
                        }
                        EnvStage::Done => false,
                    };
                    if !env_ok {
                        return Err(Error::snapshot(
                            "SAUD procedural voice env_stage / env_stage_pos out of bounds",
                        ));
                    }
                }
                ClipSource::Pcm { samples, .. } => {
                    if phase != 0.0
                        || !matches!(env_stage, EnvStage::Sustain | EnvStage::Release)
                        || env_stage_pos != 0
                        || pcm_pos > (samples.len() as f64) + 4.0
                    {
                        return Err(Error::snapshot(
                            "SAUD PCM voice cursor or envelope state out of bounds",
                        ));
                    }
                }
            }

            voices[slot_idx as usize] = VoiceSlot {
                active: true,
                generation,
                clip_id,
                bus,
                priority,
                started_sample,
                gain,
                pitch,
                pan,
                spatial,
                position,
                min_dist_m,
                max_dist_m,
                occlusion,
                looping,
                phase,
                pcm_pos,
                age_samples,
                env_stage,
                env_stage_pos,
                env_level,
                env_release_start,
                fade_in_pos,
                fade_in_total,
                fade_out_rem,
                fade_out_total,
                stopping,
                lpf_state,
                gain_slewed_init,
                cur_gain_l,
                cur_gain_r,
                last_out_l,
                last_out_r,
                rng_state,
            };
        }

        // Active declick tails
        let tail_count = r.take_u32()? as usize;
        if tail_count > MAX_DECLICK_TAILS || tail_count > r.remaining() / 15 {
            return Err(Error::snapshot("SAUD declick tail count out of bounds"));
        }
        let mut tails = [DeclickTail::default(); MAX_DECLICK_TAILS];
        let mut prev_tail: Option<u16> = None;
        for _ in 0..tail_count {
            let slot_idx = r.take_u16()?;
            if slot_idx as usize >= MAX_DECLICK_TAILS {
                return Err(Error::snapshot("SAUD declick tail slot out of range"));
            }
            if let Some(prev) = prev_tail
                && slot_idx <= prev
            {
                return Err(Error::snapshot(
                    "SAUD declick tails must be strictly ascending by slot index",
                ));
            }
            prev_tail = Some(slot_idx);
            let bus = AudioBus::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD tail invalid bus tag"))?;
            let left = r.take_strict_f32("tail.left")?;
            let right = r.take_strict_f32("tail.right")?;
            if left.abs() > 1e4 || right.abs() > 1e4 {
                return Err(Error::snapshot("SAUD tail amplitude out of range"));
            }
            let rem = r.take_u16()?;
            let total = r.take_u16()?;
            if total == 0 || total > DECLICK_SAMPLES as u16 || rem == 0 || rem > total {
                return Err(Error::snapshot("SAUD tail invalid rem/total"));
            }
            tails[slot_idx as usize] = DeclickTail {
                active: true,
                bus,
                left,
                right,
                rem,
                total,
            };
        }

        // Cooldowns
        let cd_count = r.take_u32()? as usize;
        if cd_count > MAX_TRACKED_COOLDOWNS || cd_count > r.remaining() / 12 {
            return Err(Error::snapshot("SAUD cooldown count out of bounds"));
        }
        let mut cooldowns = BTreeMap::new();
        let mut prev_cd: Option<u32> = None;
        for _ in 0..cd_count {
            let cid = r.take_u32()?;
            if let Some(prev) = prev_cd
                && cid <= prev
            {
                return Err(Error::snapshot(
                    "SAUD cooldowns must be strictly ascending by clip_id",
                ));
            }
            prev_cd = Some(cid);
            if bank.get(ClipId(cid)).is_none() {
                return Err(Error::snapshot("SAUD cooldown references unknown clip_id"));
            }
            let sample = r.take_u64()?;
            if sample > stats.sample_clock {
                return Err(Error::snapshot(
                    "SAUD cooldown timestamp exceeds stats.sample_clock",
                ));
            }
            cooldowns.insert(cid, sample);
        }

        // Emitter-to-voice bindings
        let em_count = r.take_u32()? as usize;
        if em_count > MAX_TRACKED_EMITTERS || em_count > r.remaining() / 22 {
            return Err(Error::snapshot("SAUD emitter binding count out of bounds"));
        }
        let mut emitter_voices = BTreeMap::new();
        let mut prev_em: Option<(u32, u32)> = None;
        let mut seen_bindings: BTreeSet<(u16, u64)> = BTreeSet::new();
        for _ in 0..em_count {
            let idx = r.take_u32()?;
            let ent_gen = r.take_u32()?;
            let key = (idx, ent_gen);
            if let Some(prev) = prev_em
                && key <= prev
            {
                return Err(Error::snapshot(
                    "SAUD emitter bindings must be strictly ascending",
                ));
            }
            prev_em = Some(key);
            let slot = r.take_u16()?;
            let vgen = r.take_u64()?;
            let clip_id = r.take_u32()?;
            if slot as usize >= MAX_VOICES {
                return Err(Error::snapshot("SAUD emitter binding slot out of range"));
            }
            if vgen == 0 || vgen >= next_generation {
                return Err(Error::snapshot(
                    "SAUD emitter binding generation out of range (1..next_generation)",
                ));
            }
            if bank.get(ClipId(clip_id)).is_none() {
                return Err(Error::snapshot(
                    "SAUD emitter binding references unknown clip_id",
                ));
            }
            if !seen_bindings.insert((slot, vgen)) {
                return Err(Error::snapshot(
                    "SAUD duplicate emitter binding for same voice handle",
                ));
            }
            let bound_voice = &voices[slot as usize];
            if bound_voice.active
                && bound_voice.generation == vgen
                && bound_voice.clip_id != clip_id
            {
                return Err(Error::snapshot(
                    "SAUD emitter binding clip_id mismatches active voice slot",
                ));
            }
            emitter_voices.insert(
                key,
                EmitterBinding {
                    handle: VoiceHandle {
                        slot,
                        generation: vgen,
                    },
                    clip_id,
                },
            );
        }

        // Pending lifecycle events (preallocate full capacity so restored state stays zero-alloc)
        let ev_count = r.take_u32()? as usize;
        if ev_count > MAX_PENDING_EVENTS || ev_count > r.remaining() / 19 {
            return Err(Error::snapshot("SAUD pending event count out of bounds"));
        }
        let mut pending_events = Vec::with_capacity(MAX_PENDING_EVENTS);
        for _ in 0..ev_count {
            let kind = AudioEventKind::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD invalid AudioEventKind tag"))?;
            let clip_id = r.take_u32()?;
            let voice_gen = r.take_u64()?;
            let bus = AudioBus::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD event invalid bus tag"))?;
            let drop_reason = DropReason::from_u8(r.take_u8()?)
                .ok_or_else(|| Error::snapshot("SAUD event invalid drop_reason tag"))?;
            let detail_len = r.take_u32()? as usize;
            if detail_len > 256 || detail_len > r.remaining() {
                return Err(Error::snapshot("SAUD event detail length out of bounds"));
            }
            let detail_bytes = r.take_bytes(detail_len)?;
            let detail = std::str::from_utf8(detail_bytes)
                .map_err(|_| Error::snapshot("SAUD event detail is not valid UTF-8"))?
                .to_owned();
            pending_events.push(AudioEvent {
                kind,
                clip_id,
                voice_gen,
                bus,
                drop_reason,
                detail,
            });
        }

        if r.remaining() != 0 {
            return Err(Error::snapshot(format!(
                "SAUD snapshot has {} unexpected trailing bytes",
                r.remaining()
            )));
        }

        let mut state = Self {
            seed,
            bank,
            config,
            listener,
            stats,
            qa,
            fractional_frames,
            next_generation,
            starts_this_block,
            voices,
            tails,
            cooldowns,
            emitter_voices,
            pending_events,
        };

        // Reconcile declared active voice counts against actual decoded active voices.
        let expected_active = state.stats.active_voices;
        let expected_by_bus = state.stats.active_by_bus;
        state.recompute_active_counts();
        if state.stats.active_voices != expected_active
            || state.stats.active_by_bus != expected_by_bus
        {
            return Err(Error::snapshot(
                "SAUD stats active voice counts do not match active voice slots",
            ));
        }

        Ok(state)
    }
}

fn spatial_attenuation(pos: Vec3, listener_pos: Vec3, min_dist: f32, max_dist: f32) -> f32 {
    let delta = pos - listener_pos;
    let dist = (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z).sqrt();
    spatial_attenuation_from_dist(dist, min_dist, max_dist)
}

#[inline]
fn spatial_attenuation_from_dist(dist: f32, min_dist: f32, max_dist: f32) -> f32 {
    if dist >= max_dist {
        return 0.0;
    }
    if dist <= min_dist || max_dist <= min_dist {
        return 1.0;
    }
    let inv = min_dist / dist;
    let t = (dist - min_dist) / (max_dist - min_dist);
    let window = 1.0 - t * t;
    canon_f32(dmath::clamp(inv * window, 0.0, 1.0))
}

fn step_adsr(v: &mut VoiceSlot, env: crate::bank::AdsrEnv, dur_samples: u64) -> f32 {
    if !v.looping && !v.stopping && v.age_samples >= dur_samples && v.env_stage != EnvStage::Release
    {
        v.env_stage = EnvStage::Release;
        v.env_stage_pos = 0;
        v.env_release_start = v.env_level;
        if env.release_samples() == 0 && v.fade_out_total > 0 {
            v.stopping = true;
            v.fade_out_rem = v.fade_out_total;
        }
    }

    match v.env_stage {
        EnvStage::Attack => {
            let att = env.attack_samples();
            if att == 0 {
                v.env_level = 1.0;
                v.env_stage = if env.decay_samples() == 0 {
                    v.env_level = env.sustain;
                    EnvStage::Sustain
                } else {
                    EnvStage::Decay
                };
                v.env_stage_pos = 0;
                v.env_level
            } else {
                let amp = canon_f32(dmath::clamp(
                    (v.env_stage_pos as f32 + 1.0) / (att as f32),
                    0.0,
                    1.0,
                ));
                v.env_level = amp;
                v.env_stage_pos = v.env_stage_pos.saturating_add(1);
                if v.env_stage_pos >= att {
                    v.env_stage = if env.decay_samples() == 0 {
                        v.env_level = env.sustain;
                        EnvStage::Sustain
                    } else {
                        EnvStage::Decay
                    };
                    v.env_stage_pos = 0;
                }
                amp
            }
        }
        EnvStage::Decay => {
            let dec = env.decay_samples();
            if dec == 0 {
                v.env_level = env.sustain;
                v.env_stage = EnvStage::Sustain;
                v.env_stage_pos = 0;
                v.env_level
            } else {
                let t = dmath::clamp((v.env_stage_pos as f32 + 1.0) / (dec as f32), 0.0, 1.0);
                let amp = canon_f32(1.0 + (env.sustain - 1.0) * t);
                v.env_level = amp;
                v.env_stage_pos = v.env_stage_pos.saturating_add(1);
                if v.env_stage_pos >= dec {
                    v.env_stage = EnvStage::Sustain;
                    v.env_stage_pos = 0;
                }
                amp
            }
        }
        EnvStage::Sustain => {
            v.env_level = env.sustain;
            env.sustain
        }
        EnvStage::Release => {
            let rel = env.release_samples();
            if rel == 0 {
                if v.stopping && v.fade_out_rem > 0 {
                    // Hold release-entry envelope level while `v.fade_out_rem` performs the
                    // click-free raised-cosine fade-out ramp.
                    v.env_level = v.env_release_start;
                    v.env_release_start
                } else {
                    v.env_level = 0.0;
                    v.env_stage = EnvStage::Done;
                    0.0
                }
            } else {
                let t = dmath::clamp((v.env_stage_pos as f32 + 1.0) / (rel as f32), 0.0, 1.0);
                let amp = canon_f32(v.env_release_start * (1.0 - t));
                v.env_level = amp;
                v.env_stage_pos = v.env_stage_pos.saturating_add(1);
                if v.env_stage_pos >= rel {
                    v.env_stage = EnvStage::Done;
                    v.env_level = 0.0;
                }
                amp
            }
        }
        EnvStage::Done => 0.0,
    }
}

#[inline]
fn put_bool(out: &mut Vec<u8>, v: bool) {
    out.push(u8::from(v));
}

#[inline]
fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&canon_f32(v).to_bits().to_le_bytes());
}

#[inline]
fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&canon_f64(v).to_bits().to_le_bytes());
}

#[inline]
fn put_vec3(out: &mut Vec<u8>, v: Vec3) {
    put_f32(out, v.x);
    put_f32(out, v.y);
    put_f32(out, v.z);
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take_bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::snapshot("SAUD reader offset overflow"))?;
        if end > self.data.len() {
            return Err(Error::snapshot("SAUD unexpected end of input"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn take_u8(&mut self) -> Result<u8, Error> {
        Ok(self.take_bytes(1)?[0])
    }

    fn take_bool(&mut self) -> Result<bool, Error> {
        match self.take_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(Error::snapshot(format!("SAUD invalid bool byte {b}"))),
        }
    }

    fn take_u16(&mut self) -> Result<u16, Error> {
        let b: [u8; 2] = self.take_bytes(2)?.try_into().expect("2 bytes");
        Ok(u16::from_le_bytes(b))
    }

    fn take_u32(&mut self) -> Result<u32, Error> {
        let b: [u8; 4] = self.take_bytes(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn take_u64(&mut self) -> Result<u64, Error> {
        let b: [u8; 8] = self.take_bytes(8)?.try_into().expect("8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn take_strict_f32(&mut self, ctx: &str) -> Result<f32, Error> {
        let bits = self.take_u32()?;
        if bits == 0x8000_0000 {
            return Err(Error::snapshot(format!(
                "SAUD {ctx} contains non-canonical -0.0"
            )));
        }
        let v = f32::from_bits(bits);
        if !v.is_finite() {
            return Err(Error::snapshot(format!(
                "SAUD {ctx} contains non-finite float {v}"
            )));
        }
        Ok(v)
    }

    fn take_strict_f64(&mut self, ctx: &str) -> Result<f64, Error> {
        let bits = self.take_u64()?;
        if bits == 0x8000_0000_0000_0000 {
            return Err(Error::snapshot(format!(
                "SAUD {ctx} contains non-canonical -0.0"
            )));
        }
        let v = f64::from_bits(bits);
        if !v.is_finite() {
            return Err(Error::snapshot(format!(
                "SAUD {ctx} contains non-finite float {v}"
            )));
        }
        Ok(v)
    }

    fn take_strict_vec3(&mut self, ctx: &str) -> Result<Vec3, Error> {
        Ok(Vec3::new(
            self.take_strict_f32(ctx)?,
            self.take_strict_f32(ctx)?,
            self.take_strict_f32(ctx)?,
        ))
    }
}

/// Helper validating that a stereo PCM buffer is even-length, bounded, finite,
/// and within `±MAX_PCM_AMPLITUDE`.
pub fn validate_stereo_pcm(samples: &[f32]) -> Result<(), Error> {
    if !samples.len().is_multiple_of(2) {
        return Err(audio_err(format!(
            "stereo PCM slice length {} must be even",
            samples.len()
        )));
    }
    let frames = samples.len() / 2;
    if frames > MAX_WAV_FRAMES {
        return Err(audio_err(format!(
            "stereo PCM frame count {frames} exceeds MAX_WAV_FRAMES ({MAX_WAV_FRAMES})"
        )));
    }
    for (i, &s) in samples.iter().enumerate() {
        if !s.is_finite() || s.abs() > MAX_PCM_AMPLITUDE {
            return Err(audio_err(format!(
                "stereo PCM sample[{i}]={s} must be finite and within ±{MAX_PCM_AMPLITUDE}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::{AdsrEnv, ClipMeta};

    #[test]
    fn utf8_detail_truncates_on_char_boundary_and_roundtrips() {
        let mut st = AudioState::new(901);
        // 1 ASCII byte + 80 * 4-byte emoji = 321 bytes => byte 256 falls INSIDE a 4-byte char.
        let mut detail = String::from("x");
        for _ in 0..80 {
            detail.push('🦀');
        }
        st.push_event(AudioEvent {
            kind: AudioEventKind::Dropped,
            clip_id: 1,
            voice_gen: 0,
            bus: AudioBus::Sfx,
            drop_reason: DropReason::UnknownClip,
            detail,
        });
        let bytes = st.to_bytes();
        let decoded = AudioState::from_bytes(&bytes).expect("must decode valid UTF-8 prefix");
        assert_eq!(decoded.pending_events.len(), 1);
        assert!(decoded.pending_events[0].detail.len() <= 256);
        assert!(decoded.pending_events[0].detail.starts_with("x🦀"));
        assert_eq!(decoded.pending_events[0].detail.len(), 253); // 1 + 63*4
    }

    #[test]
    fn saud_rejects_forged_tails_cooldowns_emitters_and_unsorted_tables() {
        let mut st = AudioState::new(902);
        st.config.max_voices = 4;
        st.config.sfx_max_voices = 4;
        st.bank
            .register_procedural(
                ClipId(1),
                "c1",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        st.bank
            .register_pcm(
                ClipId(2),
                "c2",
                SAMPLE_RATE_HZ,
                vec![0.2; 64],
                0,
                64,
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        let vh1 = st.play(&Cue::new(1)).unwrap().unwrap();
        let vh2 = st.play(&Cue::new(2)).unwrap().unwrap();
        let mut scratch = MixScratch::new();
        st.mix_block(&mut scratch, &mut NullSink);

        // Attach 2 valid emitter bindings and 2 live declick tails
        st.set_emitter_voice(
            Entity {
                index: 1,
                generation: 1,
            },
            vh1,
            1,
        )
        .unwrap();
        st.set_emitter_voice(
            Entity {
                index: 2,
                generation: 1,
            },
            vh2,
            2,
        )
        .unwrap();
        st.tails[0] = DeclickTail {
            active: true,
            bus: AudioBus::Sfx,
            left: 0.25,
            right: -0.25,
            rem: 120,
            total: DECLICK_SAMPLES as u16,
        };
        st.tails[1] = DeclickTail {
            active: true,
            bus: AudioBus::Sfx,
            left: 0.1,
            right: 0.1,
            rem: 60,
            total: DECLICK_SAMPLES as u16,
        };
        assert_eq!(AudioState::from_bytes(&st.to_bytes()).unwrap(), st);

        // 1. Forged DeclickTail amplitude f32::MAX (P0 #4)
        let mut bad_tail = st.clone();
        bad_tail.tails[0].left = f32::MAX;
        assert_eq!(
            AudioState::from_bytes(&bad_tail.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        // 2. Forged PCM voice phase != 0.0 / pcm_pos > samples.len() + 4.0
        let mut bad_pcm_phase = st.clone();
        bad_pcm_phase.voices[vh2.slot as usize].phase = 0.25;
        assert_eq!(
            AudioState::from_bytes(&bad_pcm_phase.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );
        let mut bad_pcm_pos = st.clone();
        bad_pcm_pos.voices[vh2.slot as usize].pcm_pos = 100.0;
        assert_eq!(
            AudioState::from_bytes(&bad_pcm_pos.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        // 3. Forged cooldown unknown clip_id and future sample timestamp
        let mut bad_cd_clip = st.clone();
        bad_cd_clip.cooldowns.insert(999, 0);
        assert_eq!(
            AudioState::from_bytes(&bad_cd_clip.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );
        let mut bad_cd_time = st.clone();
        bad_cd_time.cooldowns.insert(1, st.stats.sample_clock + 10);
        assert_eq!(
            AudioState::from_bytes(&bad_cd_time.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        // 4. Forged emitter binding: unknown clip_id, vgen=0, duplicate handle, clip_id mismatch
        let mut bad_em_clip = st.clone();
        bad_em_clip.emitter_voices.insert(
            (3, 1),
            EmitterBinding {
                handle: VoiceHandle {
                    slot: 5,
                    generation: 1,
                },
                clip_id: 999,
            },
        );
        assert_eq!(
            AudioState::from_bytes(&bad_em_clip.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        let mut bad_em_gen = st.clone();
        bad_em_gen
            .emitter_voices
            .get_mut(&(1, 1))
            .unwrap()
            .handle
            .generation = 0;
        assert_eq!(
            AudioState::from_bytes(&bad_em_gen.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        let mut bad_em_dup = st.clone();
        bad_em_dup.emitter_voices.insert(
            (3, 1),
            EmitterBinding {
                handle: vh1,
                clip_id: 1,
            },
        );
        assert_eq!(
            AudioState::from_bytes(&bad_em_dup.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        let mut bad_em_mismatch = st.clone();
        bad_em_mismatch
            .emitter_voices
            .get_mut(&(1, 1))
            .unwrap()
            .clip_id = 2;
        assert_eq!(
            AudioState::from_bytes(&bad_em_mismatch.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        // 5. Forged active voice stopping && fade_out_rem == 0
        let mut bad_stopping = st.clone();
        bad_stopping.voices[vh1.slot as usize].stopping = true;
        bad_stopping.voices[vh1.slot as usize].fade_out_rem = 0;
        assert_eq!(
            AudioState::from_bytes(&bad_stopping.to_bytes())
                .unwrap_err()
                .code,
            "E-SNAPSHOT"
        );

        // 6. Unsorted bank ClipIds, voice slots, tail slots, cooldowns, and emitter keys
        //    (swap adjacent table entries in serialized bytes)
        let bytes = st.to_bytes();
        // Clip 1 id is at offset 1208..1212; set Clip 1 id = 5 > Clip 2 id = 2
        let mut unsorted_bank = bytes.clone();
        assert_eq!(
            u32::from_le_bytes(unsorted_bank[1208..1212].try_into().unwrap()),
            1
        );
        unsorted_bank[1208..1212].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(
            AudioState::from_bytes(&unsorted_bank).unwrap_err().code,
            "E-SNAPSHOT"
        );
    }

    #[test]
    fn play_generation_exhaustion_fails_atomically_before_stealing_and_preserves_round_trip() {
        let mut st = AudioState::new(77);
        st.set_config(AudioConfig {
            max_voices: 1,
            sfx_max_voices: 1,
            ..AudioConfig::default()
        })
        .unwrap();
        st.bank
            .register_procedural(
                ClipId(1),
                "ambience",
                Waveform::Sine,
                220.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        st.bank
            .register_procedural(
                ClipId(2),
                "impact",
                Waveform::Square,
                440.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta::default(),
            )
            .unwrap();

        // 1. At u64::MAX - 1, one final play succeeds with generation == u64::MAX - 1,
        //    advances next_generation to u64::MAX, and round-trips through SAUD cleanly.
        st.next_generation = u64::MAX - 1;
        let mut low = Cue::new(1).with_priority(50);
        low.looping = Some(true);
        let vh = st.play(&low).unwrap().expect("final generation plays");
        assert_eq!(vh.generation, u64::MAX - 1);
        assert_eq!(st.next_generation, u64::MAX);
        assert!(st.is_voice_active(vh));
        let mut scratch = MixScratch::new();
        st.mix_block(&mut scratch, &mut NullSink);
        assert_eq!(AudioState::from_bytes(&st.to_bytes()).unwrap(), st);

        // 2. At u64::MAX, a higher-priority cue that WOULD steal slot 0 fails with E-AUDIO
        //    BEFORE stealing the victim or mutating any stats, tails, or events.
        let before = st.clone();
        let high = Cue::new(2).with_priority(250);
        let err = st.play(&high).unwrap_err();
        assert_eq!(err.code, "E-AUDIO");
        assert!(err.message.contains("generation counter exhausted"));
        assert_eq!(st, before);
        assert!(st.is_voice_active(vh));
        assert_eq!(st.stats.stolen, 0);
        assert_eq!(st.stats.dropped, 0);

        // 3. Invalid/non-finite cue also fails atomically without recording a drop.
        let mut nan_cue = Cue::new(2);
        nan_cue.gain = f32::NAN;
        assert_eq!(st.play(&nan_cue).unwrap_err().code, "E-AUDIO");
        assert_eq!(st, before);

        // 4. Forged snapshot with active voice generation == next_generation == u64::MAX fails.
        let mut forged = st.clone();
        forged.voices[vh.slot as usize].generation = u64::MAX;
        assert_eq!(
            AudioState::from_bytes(&forged.to_bytes()).unwrap_err().code,
            "E-SNAPSHOT"
        );
    }

    #[test]
    fn play_initializes_adsr_stages_and_handles_lowered_clip_cap() {
        let mut st = AudioState::new(19);
        st.bank
            .register_procedural(
                ClipId(1),
                "attack",
                Waveform::Square,
                20.0,
                1.0,
                AdsrEnv {
                    attack_s: 0.01,
                    decay_s: 0.01,
                    sustain: 0.5,
                    release_s: 0.01,
                },
                ClipMeta::default(),
            )
            .unwrap();
        st.bank
            .register_procedural(
                ClipId(2),
                "decay",
                Waveform::Square,
                20.0,
                1.0,
                AdsrEnv {
                    attack_s: 0.0,
                    decay_s: 0.02,
                    sustain: 0.4,
                    release_s: 0.01,
                },
                ClipMeta::default(),
            )
            .unwrap();
        st.bank
            .register_procedural(
                ClipId(3),
                "sustain",
                Waveform::Square,
                20.0,
                1.0,
                AdsrEnv {
                    attack_s: 0.0,
                    decay_s: 0.0,
                    sustain: 0.75,
                    release_s: 0.01,
                },
                ClipMeta::default(),
            )
            .unwrap();
        st.bank
            .register_pcm(
                ClipId(4),
                "pcm",
                SAMPLE_RATE_HZ,
                vec![0.25; 512],
                0,
                512,
                ClipMeta {
                    max_instances: 1,
                    ..ClipMeta::default()
                },
            )
            .unwrap();

        let h1 = st.play(&Cue::new(1)).unwrap().unwrap();
        let h2 = st.play(&Cue::new(2)).unwrap().unwrap();
        let h3 = st.play(&Cue::new(3)).unwrap().unwrap();
        let h4 = st.play(&Cue::new(4)).unwrap().unwrap();

        assert_eq!(st.voices[h1.slot as usize].env_stage, EnvStage::Attack);
        assert_eq!(st.voices[h1.slot as usize].env_level, 0.0);
        assert_eq!(st.voices[h2.slot as usize].env_stage, EnvStage::Decay);
        assert_eq!(st.voices[h2.slot as usize].env_level, 1.0);
        assert_eq!(st.voices[h3.slot as usize].env_stage, EnvStage::Sustain);
        assert_eq!(st.voices[h3.slot as usize].env_level, 0.75);
        assert_eq!(st.voices[h4.slot as usize].env_stage, EnvStage::Sustain);
        assert_eq!(st.voices[h4.slot as usize].env_level, 1.0);

        // Exercise lowered ClipCap (`clip_active > clip_meta.max_instances`) directly:
        // duplicate an active voice slot for ClipId(4) so 2 > max_instances (1).
        let free = st.voices.iter().position(|v| !v.active).unwrap();
        st.voices[free] = st.voices[h4.slot as usize];
        st.voices[free].generation = st.next_generation;
        st.next_generation += 1;
        let _ = st.drain_events();

        let high = Cue::new(4).with_priority(255);
        assert!(st.play(&high).unwrap().is_none());
        let evs = st.drain_events();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].kind, AudioEventKind::Dropped);
        assert_eq!(evs[0].drop_reason, DropReason::ClipCap);
        assert!(evs[0].detail.contains("exceed max_instances"));
    }

    #[test]
    fn can_resume_cue_with_resolves_inherited_and_explicit_priority() {
        let mut st = AudioState::new(353);
        let cfg = AudioConfig {
            max_voices: 1,
            sfx_max_voices: 1,
            ..AudioConfig::default()
        };
        st.set_config(cfg.clone()).unwrap();
        let listener = Listener::default();
        st.set_listener(listener).unwrap();

        st.bank
            .register_pcm(
                ClipId(1),
                "mid_holder",
                SAMPLE_RATE_HZ,
                vec![0.1; 480],
                0,
                480,
                ClipMeta {
                    priority: 150,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        st.bank
            .register_pcm(
                ClipId(2),
                "high_meta",
                SAMPLE_RATE_HZ,
                vec![0.1; 480],
                0,
                480,
                ClipMeta {
                    priority: 220,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        st.bank
            .register_pcm(
                ClipId(3),
                "low_meta",
                SAMPLE_RATE_HZ,
                vec![0.1; 480],
                0,
                480,
                ClipMeta {
                    priority: 40,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();

        // Fill the lone voice slot with clip 1 at inherited priority 150.
        let holder = st.play(&Cue::new(1)).unwrap().unwrap();
        assert_eq!(st.voices[holder.slot as usize].priority, 150);

        // Inherited priority 220 > 150 -> can resume.
        assert!(st.can_resume_cue_with(&Cue::new(2), &cfg, &listener));
        // Equal inherited priority 150 == 150 -> cannot resume (no equal-priority loop thrash).
        assert!(!st.can_resume_cue_with(&Cue::new(1), &cfg, &listener));
        // Inherited priority 40 < 150 -> cannot resume.
        assert!(!st.can_resume_cue_with(&Cue::new(3), &cfg, &listener));
        // Explicit Some(128) overrides clip 2's ClipMeta.priority (220) down to 128 < 150.
        assert!(!st.can_resume_cue_with(&Cue::new(2).with_priority(128), &cfg, &listener));
        // Explicit Some(200) overrides clip 3's ClipMeta.priority (40) up to 200 > 150.
        assert!(st.can_resume_cue_with(&Cue::new(3).with_priority(200), &cfg, &listener));
    }
}
