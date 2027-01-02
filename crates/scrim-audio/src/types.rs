//! Core types, constants, reflected ECS components/resources/events, and
//! deterministic validation helpers for `scrim-audio`.

use scrim_core::glam::Vec3;
use scrim_core::{Entity, Error, Transform, reflect, reflect_enum};
use scrim_math::spatial;

use crate::audio_err;

/// Fixed simulation/mixer sample rate in Hertz (`48_000` Hz).
pub const SAMPLE_RATE_HZ: u32 = 48_000;
/// Stereo interleaved channel count (`L`, `R`).
pub const CHANNELS: usize = 2;
/// Fixed DSP mix block length in stereo frames (`256` frames ≈ `5.333 ms`).
pub const BLOCK_SAMPLES: usize = 256;
/// Stereo interleaved sample count per mix block (`256 * 2 = 512`).
pub const BLOCK_STEREO_SAMPLES: usize = BLOCK_SAMPLES * CHANNELS;
/// Exact `5 ms` anti-click fade-in/out ramp length at `48_000` Hz (`240` frames).
pub const DECLICK_SAMPLES: usize = 240;
/// Hard global voice pool capacity (`1..=64`).
pub const MAX_VOICES: usize = 64;
/// Hard declick tail pool capacity for click-free voice stealing.
pub const MAX_DECLICK_TAILS: usize = 64;
/// Maximum number of clips permitted inside an [`AudioBank`](crate::AudioBank).
pub const MAX_BANK_CLIPS: usize = 512;
/// Maximum mono PCM samples permitted in a single clip (~21.8 s @ 48 kHz = 4 MiB).
pub const MAX_PCM_SAMPLES_PER_CLIP: usize = 1_048_576;
/// Maximum cumulative mono PCM samples across an entire [`AudioBank`](crate::AudioBank)
/// (48 MB decimal / 45.78 MiB of f32 payload, leaving headroom below `scrim-core`'s 64 MiB default `DecodeLimits`).
pub const MAX_BANK_PCM_SAMPLES: usize = 12_000_000;
/// Maximum allowed PCM sample amplitude magnitude (`±16.0`, preventing bus-sum float overflow).
pub const MAX_PCM_AMPLITUDE: f32 = 16.0;
/// Maximum permitted `dt` in a single `audio::step` call (`10.0` s = at most 1,875 blocks).
pub const MAX_STEP_DT_S: f32 = 10.0;
/// Maximum stereo frames encoded into a single PCM16 WAV buffer (10 minutes @ 48 kHz).
pub const MAX_WAV_FRAMES: usize = 48_000 * 600;
/// Maximum clip/bus name length in bytes.
pub const MAX_CLIP_NAME_BYTES: usize = 128;
/// Maximum allowed spatial world coordinate magnitude (`±1e6` m).
pub const MAX_AUDIO_COORD: f32 = 1_000_000.0;
/// Threshold below which recursive `f32` filter states are flushed to `+0.0`.
pub const SUBNORMAL_FLUSH: f32 = 1e-20;
/// Threshold below which recursive `f64` filter states are flushed to `+0.0`.
pub const SUBNORMAL_FLUSH_F64: f64 = 1e-30;
/// Number of mixing buses (`Master`, `Sfx`, `Music`, `Voice`, `Ambience`).
pub const NUM_BUSES: usize = 5;
/// Number of [`DropReason`] variants.
pub const NUM_DROP_REASONS: usize = 8;

/// Canonicalizes `-0.0` to `+0.0` so signed-zero bits never leak into hashes or snapshots.
#[inline]
pub fn canon_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Canonicalizes `-0.0` to `+0.0` for `f64`.
#[inline]
pub fn canon_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Flushes subnormal/tiny `f32` values to exact `+0.0`.
#[inline]
pub fn flush_f32(v: f32) -> f32 {
    if !v.is_finite() || v.abs() < SUBNORMAL_FLUSH {
        0.0
    } else {
        canon_f32(v)
    }
}

/// Flushes subnormal/tiny `f64` values to exact `+0.0`.
#[inline]
pub fn flush_f64(v: f64) -> f64 {
    if !v.is_finite() || v.abs() < SUBNORMAL_FLUSH_F64 {
        0.0
    } else {
        canon_f64(v)
    }
}

/// Canonicalizes every component of a `Vec3` (`-0.0` -> `+0.0`).
#[inline]
pub fn canon_vec3(v: Vec3) -> Vec3 {
    Vec3::new(canon_f32(v.x), canon_f32(v.y), canon_f32(v.z))
}

/// Validates a `Transform` attached to an `AudioListener` or `AudioEmitter`:
/// finite position within `±MAX_AUDIO_COORD`, finite non-zero quaternion, and
/// finite unit scale (`|scale - 1| <= 1e-3`).
pub fn validate_audio_transform(ent: Entity, xf: &Transform) -> Result<(Vec3, Vec3, Vec3), Error> {
    let t = xf.translation;
    if !t.x.is_finite()
        || !t.y.is_finite()
        || !t.z.is_finite()
        || t.x.abs() > MAX_AUDIO_COORD
        || t.y.abs() > MAX_AUDIO_COORD
        || t.z.abs() > MAX_AUDIO_COORD
    {
        return Err(audio_err(format!(
            "entity {}:{} has invalid audio Transform translation {:?}",
            ent.index, ent.generation, t
        )));
    }
    let s = xf.scale;
    if !s.x.is_finite()
        || !s.y.is_finite()
        || !s.z.is_finite()
        || (s.x - 1.0).abs() > 1e-3
        || (s.y - 1.0).abs() > 1e-3
        || (s.z - 1.0).abs() > 1e-3
    {
        return Err(audio_err(format!(
            "entity {}:{} has non-unit Transform scale {:?} (scrim-audio requires unit scale)",
            ent.index, ent.generation, s
        )));
    }
    let r = xf.rotation;
    let q_len_sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    if !r.x.is_finite()
        || !r.y.is_finite()
        || !r.z.is_finite()
        || !r.w.is_finite()
        || !q_len_sq.is_finite()
        || q_len_sq < 1e-8
    {
        return Err(audio_err(format!(
            "entity {}:{} has degenerate Transform rotation {:?}",
            ent.index, ent.generation, r
        )));
    }
    let inv_len = 1.0 / q_len_sq.sqrt();
    let q = scrim_core::glam::Quat::from_xyzw(
        r.x * inv_len,
        r.y * inv_len,
        r.z * inv_len,
        r.w * inv_len,
    );
    let forward = canon_vec3(spatial::quat_rotate_vec3(q, Vec3::NEG_Z));
    let up = canon_vec3(spatial::quat_rotate_vec3(q, Vec3::Y));
    Ok((canon_vec3(t), forward, up))
}

reflect_enum! {
    /// Deterministic mixing bus routing target.
    pub enum AudioBus {
        Master,
        Sfx,
        Music,
        Voice,
        Ambience,
    }
}

impl AudioBus {
    /// Stable integer index in `0..NUM_BUSES`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Master => 0,
            Self::Sfx => 1,
            Self::Music => 2,
            Self::Voice => 3,
            Self::Ambience => 4,
        }
    }

    /// Converts a canonical bus tag `0..5` back into [`AudioBus`].
    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Master),
            1 => Some(Self::Sfx),
            2 => Some(Self::Music),
            3 => Some(Self::Voice),
            4 => Some(Self::Ambience),
            _ => None,
        }
    }

    /// Stable bitmask bit for `AudioConfig::mute_mask`.
    #[inline]
    pub const fn mute_bit(self) -> u8 {
        1u8 << (self.index() as u8)
    }
}

reflect_enum! {
    /// Explicit governance reason why a cue was dropped instead of played.
    pub enum DropReason {
        None,
        NonFiniteCue,
        UnknownClip,
        CulledRange,
        Cooldown,
        StartBudget,
        ClipCap,
        BusOrVoiceCap,
    }
}

impl DropReason {
    /// Stable integer index in `0..NUM_DROP_REASONS`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::None => 0,
            Self::NonFiniteCue => 1,
            Self::UnknownClip => 2,
            Self::CulledRange => 3,
            Self::Cooldown => 4,
            Self::StartBudget => 5,
            Self::ClipCap => 6,
            Self::BusOrVoiceCap => 7,
        }
    }

    /// Converts a canonical tag `0..8` back into [`DropReason`].
    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::None),
            1 => Some(Self::NonFiniteCue),
            2 => Some(Self::UnknownClip),
            3 => Some(Self::CulledRange),
            4 => Some(Self::Cooldown),
            5 => Some(Self::StartBudget),
            6 => Some(Self::ClipCap),
            7 => Some(Self::BusOrVoiceCap),
            _ => None,
        }
    }
}

reflect_enum! {
    /// Built-in procedural oscillator waveforms (zero external DSP crates).
    pub enum Waveform {
        Sine,
        Triangle,
        Saw,
        Square,
        Noise,
    }
}

impl Waveform {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Sine => 0,
            Self::Triangle => 1,
            Self::Saw => 2,
            Self::Square => 3,
            Self::Noise => 4,
        }
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Sine),
            1 => Some(Self::Triangle),
            2 => Some(Self::Saw),
            3 => Some(Self::Square),
            4 => Some(Self::Noise),
            _ => None,
        }
    }
}

reflect_enum! {
    /// Lifecycle and governance event kind emitted by `audio::step`.
    pub enum AudioEventKind {
        Started,
        Stolen,
        Dropped,
        Stopped,
        Clipped,
    }
}

impl AudioEventKind {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Started => 0,
            Self::Stolen => 1,
            Self::Dropped => 2,
            Self::Stopped => 3,
            Self::Clipped => 4,
        }
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Started),
            1 => Some(Self::Stolen),
            2 => Some(Self::Dropped),
            3 => Some(Self::Stopped),
            4 => Some(Self::Clipped),
            _ => None,
        }
    }
}

/// Deterministic playback request submitted to [`AudioState`](crate::AudioState).
///
/// The optional fields [`bus`](Self::bus), [`priority`](Self::priority), and
/// [`looping`](Self::looping) default to `None`, inheriting the clip's registered
/// [`ClipMeta`](crate::ClipMeta) values at trigger time. Setting `Some(...)` overrides
/// the registered clip default unambiguously for that cue (including `Some(128)` for
/// `priority`).
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub clip_id: u32,
    /// Optional bus override; `None` inherits [`ClipMeta::bus`](crate::ClipMeta::bus).
    pub bus: Option<AudioBus>,
    pub gain: f32,
    pub pitch: f32,
    pub pan: f32,
    pub spatial: bool,
    pub position: Vec3,
    pub min_dist_m: f32,
    pub max_dist_m: f32,
    pub occlusion: f32,
    /// Optional voice-stealing priority override (`0..=255`, higher wins).
    ///
    /// `None` (the default on [`Cue::default`], [`Cue::new`], and [`Cue::spatial`])
    /// inherits [`ClipMeta::priority`](crate::ClipMeta::priority) from the registered clip.
    /// `Some(p)` overrides it for this cue, including `Some(128)`.
    pub priority: Option<u8>,
    /// Optional loop override; `None` inherits [`ClipMeta::looping`](crate::ClipMeta::looping).
    pub looping: Option<bool>,
    pub fade_in_s: f32,
    pub fade_out_s: f32,
}

impl Default for Cue {
    fn default() -> Self {
        Self {
            clip_id: 0,
            bus: None,
            gain: 1.0,
            pitch: 1.0,
            pan: 0.0,
            spatial: false,
            position: Vec3::ZERO,
            min_dist_m: 1.0,
            max_dist_m: 100.0,
            occlusion: 0.0,
            priority: None,
            looping: None,
            fade_in_s: 0.005,
            fade_out_s: 0.005,
        }
    }
}

impl Cue {
    /// Creates a non-spatial cue for `clip_id` with default gain/pitch/pan and
    /// `bus`/`priority`/`looping` set to `None` (inheriting from [`ClipMeta`](crate::ClipMeta)).
    pub fn new(clip_id: u32) -> Self {
        Self {
            clip_id,
            ..Self::default()
        }
    }

    /// Creates a spatial 3D cue at `position` with `bus`/`priority`/`looping` set to
    /// `None` (inheriting from [`ClipMeta`](crate::ClipMeta)).
    pub fn spatial(clip_id: u32, position: Vec3) -> Self {
        Self {
            clip_id,
            spatial: true,
            position,
            ..Self::default()
        }
    }

    /// Sets an explicit voice-stealing priority override (`Some(priority)`),
    /// overriding [`ClipMeta::priority`](crate::ClipMeta::priority) for this cue.
    #[inline]
    pub fn with_priority(mut self, priority: u8) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Validates that every numeric parameter in this cue is finite and in its
    /// legal deterministic domain, returning a `-0.0`-canonicalized copy.
    pub fn finite(&self) -> Result<Self, Error> {
        if !self.gain.is_finite() || !(0.0..=4.0).contains(&self.gain) {
            return Err(audio_err(format!(
                "Cue gain {} must be finite and in 0.0..=4.0",
                self.gain
            )));
        }
        if !self.pitch.is_finite() || !(0.25..=4.0).contains(&self.pitch) {
            return Err(audio_err(format!(
                "Cue pitch {} must be finite and in 0.25..=4.0",
                self.pitch
            )));
        }
        if !self.pan.is_finite() || !(-1.0..=1.0).contains(&self.pan) {
            return Err(audio_err(format!(
                "Cue pan {} must be finite and in -1.0..=1.0",
                self.pan
            )));
        }
        if !self.position.x.is_finite()
            || !self.position.y.is_finite()
            || !self.position.z.is_finite()
            || self.position.x.abs() > MAX_AUDIO_COORD
            || self.position.y.abs() > MAX_AUDIO_COORD
            || self.position.z.abs() > MAX_AUDIO_COORD
        {
            return Err(audio_err(format!(
                "Cue position {:?} must be finite and within ±{MAX_AUDIO_COORD}",
                self.position
            )));
        }
        if !self.min_dist_m.is_finite() || !(0.01..=1_000.0).contains(&self.min_dist_m) {
            return Err(audio_err(format!(
                "Cue min_dist_m {} must be finite and in 0.01..=1000.0",
                self.min_dist_m
            )));
        }
        if !self.max_dist_m.is_finite() || !(self.min_dist_m..=10_000.0).contains(&self.max_dist_m)
        {
            return Err(audio_err(format!(
                "Cue max_dist_m {} must be finite and in {}..=10000.0",
                self.max_dist_m, self.min_dist_m
            )));
        }
        if !self.occlusion.is_finite() || !(0.0..=1.0).contains(&self.occlusion) {
            return Err(audio_err(format!(
                "Cue occlusion {} must be finite and in 0.0..=1.0",
                self.occlusion
            )));
        }
        if !self.fade_in_s.is_finite() || !(0.0..=10.0).contains(&self.fade_in_s) {
            return Err(audio_err(format!(
                "Cue fade_in_s {} must be finite and in 0.0..=10.0",
                self.fade_in_s
            )));
        }
        if !self.fade_out_s.is_finite() || !(0.0..=10.0).contains(&self.fade_out_s) {
            return Err(audio_err(format!(
                "Cue fade_out_s {} must be finite and in 0.0..=10.0",
                self.fade_out_s
            )));
        }
        Ok(Self {
            clip_id: self.clip_id,
            bus: self.bus,
            gain: canon_f32(self.gain),
            pitch: canon_f32(self.pitch),
            pan: canon_f32(self.pan),
            spatial: self.spatial,
            position: canon_vec3(self.position),
            min_dist_m: canon_f32(self.min_dist_m),
            max_dist_m: canon_f32(self.max_dist_m),
            occlusion: canon_f32(self.occlusion),
            priority: self.priority,
            looping: self.looping,
            fade_in_s: canon_f32(self.fade_in_s),
            fade_out_s: canon_f32(self.fade_out_s),
        })
    }
}

/// Deterministic 3D audio listener pose and master listener gain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Listener {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub gain: f32,
}

impl Default for Listener {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            gain: 1.0,
        }
    }
}

impl Listener {
    /// Validates finite position, non-degenerate orthonormalizable basis, and
    /// gain in `0.0..=2.0`, returning a normalized `-0.0`-canonicalized copy.
    pub fn validated(&self) -> Result<Self, Error> {
        if !self.position.x.is_finite()
            || !self.position.y.is_finite()
            || !self.position.z.is_finite()
            || self.position.x.abs() > MAX_AUDIO_COORD
            || self.position.y.abs() > MAX_AUDIO_COORD
            || self.position.z.abs() > MAX_AUDIO_COORD
        {
            return Err(audio_err(format!(
                "Listener position {:?} must be finite and within ±{MAX_AUDIO_COORD}",
                self.position
            )));
        }
        if !self.gain.is_finite() || !(0.0..=2.0).contains(&self.gain) {
            return Err(audio_err(format!(
                "Listener gain {} must be finite and in 0.0..=2.0",
                self.gain
            )));
        }
        let fwd_sq = self.forward.length_squared();
        let up_sq = self.up.length_squared();
        if !fwd_sq.is_finite() || fwd_sq < 1e-8 || !up_sq.is_finite() || up_sq < 1e-8 {
            return Err(audio_err(format!(
                "Listener basis vectors forward={:?} up={:?} must be finite and non-zero",
                self.forward, self.up
            )));
        }
        let fwd = self.forward / fwd_sq.sqrt();
        let up_n = self.up / up_sq.sqrt();
        let right = fwd.cross(up_n);
        let right_sq = right.length_squared();
        if !right_sq.is_finite() || right_sq < 1e-8 {
            return Err(audio_err(format!(
                "Listener forward={:?} and up={:?} must not be collinear",
                self.forward, self.up
            )));
        }
        let right_n = right / right_sq.sqrt();
        let ortho_up = right_n.cross(fwd);
        Ok(Self {
            position: canon_vec3(self.position),
            forward: canon_vec3(fwd),
            up: canon_vec3(ortho_up),
            gain: canon_f32(self.gain),
        })
    }

    /// Right-hand unit vector (`normalize(forward × up)`).
    #[inline]
    pub fn right(&self) -> Vec3 {
        let r = self.forward.cross(self.up);
        let sq = r.length_squared();
        if sq > 1e-8 {
            canon_vec3(r / sq.sqrt())
        } else {
            Vec3::X
        }
    }
}

/// Cumulative deterministic mixer governance and metering counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioStats {
    pub played: u64,
    pub active_voices: u32,
    pub active_by_bus: [u32; NUM_BUSES],
    pub stolen: u64,
    pub dropped: u64,
    pub drops_by_reason: [u64; NUM_DROP_REASONS],
    pub clipped_samples: u64,
    pub over_samples: u64,
    pub peak_abs: f32,
    pub blocks_mixed: u64,
    pub sample_clock: u64,
}

reflect! {
    /// Spatial audio listener component (paired with `Transform`).
    pub struct AudioListener {
        pub enabled: bool = true,
        pub gain: f32 [0.0..=2.0] = 1.0,
    }
}

impl AudioListener {
    pub fn validate(&self, ent: Entity) -> Result<(), Error> {
        if !self.gain.is_finite() || !(0.0..=2.0).contains(&self.gain) {
            return Err(audio_err(format!(
                "entity {}:{} AudioListener.gain={} must be in 0.0..=2.0",
                ent.index, ent.generation, self.gain
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Spatial audio emitter component (paired with `Transform`).
    ///
    /// Initial starts and `clip_id` switches use normal `AudioState::play` governance (including
    /// drop telemetry when capped/culled). Once bound, a looping emitter whose voice is
    /// priority-stolen or externally stopped automatically resumes without repeated drop spam as
    /// soon as a free slot or strictly lower-priority victim is available within cull/cooldown/
    /// start budgets; non-looping emitters and non-loopable PCM clips stay silent after ending
    /// until `playing` cycles or `clip_id` changes.
    ///
    /// Because `AudioEmitter` stores concrete reflected fields (`bus`, `looping`, `priority`),
    /// `step_audio` submits them as explicit `Some(...)` overrides on the underlying [`Cue`],
    /// taking precedence over [`ClipMeta`](crate::ClipMeta) defaults. One-shot [`Cue::new`] and
    /// [`Cue::spatial`] requests default `bus`, `looping`, and `priority` to `None` so they
    /// inherit [`ClipMeta`] unless explicitly overridden.
    pub struct AudioEmitter {
        pub clip_id: u32 = 0,
        pub bus: AudioBus = AudioBus::Sfx,
        pub enabled: bool = true,
        pub playing: bool = false,
        pub looping: bool = false,
        pub spatial: bool = true,
        pub gain: f32 [0.0..=4.0] = 1.0,
        pub pitch: f32 [0.25..=4.0] = 1.0,
        pub pan: f32 [-1.0..=1.0] = 0.0,
        pub min_dist_m: f32 [0.01..=1000.0] = 1.0,
        pub max_dist_m: f32 [0.01..=10000.0] = 100.0,
        pub occlusion: f32 [0.0..=1.0] = 0.0,
        pub priority: u8 = 128,
    }
}

impl AudioEmitter {
    pub fn validate(&self, ent: Entity) -> Result<(), Error> {
        if !self.gain.is_finite() || !(0.0..=4.0).contains(&self.gain) {
            return Err(audio_err(format!(
                "entity {}:{} AudioEmitter.gain={} must be in 0.0..=4.0",
                ent.index, ent.generation, self.gain
            )));
        }
        if !self.pitch.is_finite() || !(0.25..=4.0).contains(&self.pitch) {
            return Err(audio_err(format!(
                "entity {}:{} AudioEmitter.pitch={} must be in 0.25..=4.0",
                ent.index, ent.generation, self.pitch
            )));
        }
        if !self.pan.is_finite() || !(-1.0..=1.0).contains(&self.pan) {
            return Err(audio_err(format!(
                "entity {}:{} AudioEmitter.pan={} must be in -1.0..=1.0",
                ent.index, ent.generation, self.pan
            )));
        }
        if !self.min_dist_m.is_finite() || !(0.01..=1_000.0).contains(&self.min_dist_m) {
            return Err(audio_err(format!(
                "entity {}:{} AudioEmitter.min_dist_m={} must be in 0.01..=1000.0",
                ent.index, ent.generation, self.min_dist_m
            )));
        }
        if !self.max_dist_m.is_finite() || !(self.min_dist_m..=10_000.0).contains(&self.max_dist_m)
        {
            return Err(audio_err(format!(
                "entity {}:{} AudioEmitter.max_dist_m={} must be in {}..=10000.0",
                ent.index, ent.generation, self.max_dist_m, self.min_dist_m
            )));
        }
        if !self.occlusion.is_finite() || !(0.0..=1.0).contains(&self.occlusion) {
            return Err(audio_err(format!(
                "entity {}:{} AudioEmitter.occlusion={} must be in 0.0..=1.0",
                ent.index, ent.generation, self.occlusion
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Global deterministic audio mixer & governance configuration resource.
    pub struct AudioConfig {
        pub enabled: bool = true,
        /// When true, `audio::step` mixes accumulated 48 kHz / 256-sample blocks internally
        /// so audio metering, QA telemetry, and built-in assertions stay live headlessly.
        pub mix_in_step: bool = true,
        pub master_gain: f32 [0.0..=2.0] = 1.0,
        pub sfx_gain: f32 [0.0..=2.0] = 1.0,
        pub music_gain: f32 [0.0..=2.0] = 1.0,
        pub voice_gain: f32 [0.0..=2.0] = 1.0,
        pub ambience_gain: f32 [0.0..=2.0] = 1.0,
        pub max_voices: u32 [1..=64] = 64,
        pub sfx_max_voices: u32 [1..=64] = 32,
        pub music_max_voices: u32 [1..=64] = 4,
        pub voice_max_voices: u32 [1..=64] = 8,
        pub ambience_max_voices: u32 [1..=64] = 16,
        pub max_starts_per_block: u32 [1..=64] = 16,
        /// Bitmask of muted buses (`1 << bus.index()`, bits 0..5).
        pub mute_mask: u8 [0..=31] = 0,
    }
}

impl AudioConfig {
    /// Validates every gain, voice budget, and mute mask bit strictly.
    pub fn validate(&self) -> Result<(), Error> {
        for (name, val) in [
            ("master_gain", self.master_gain),
            ("sfx_gain", self.sfx_gain),
            ("music_gain", self.music_gain),
            ("voice_gain", self.voice_gain),
            ("ambience_gain", self.ambience_gain),
        ] {
            if !val.is_finite() || !(0.0..=2.0).contains(&val) {
                return Err(audio_err(format!(
                    "AudioConfig.{name}={val} must be finite and in 0.0..=2.0"
                )));
            }
        }
        for (name, cap) in [
            ("max_voices", self.max_voices),
            ("sfx_max_voices", self.sfx_max_voices),
            ("music_max_voices", self.music_max_voices),
            ("voice_max_voices", self.voice_max_voices),
            ("ambience_max_voices", self.ambience_max_voices),
            ("max_starts_per_block", self.max_starts_per_block),
        ] {
            if !(1..=MAX_VOICES as u32).contains(&cap) {
                return Err(audio_err(format!(
                    "AudioConfig.{name}={cap} must be in 1..={MAX_VOICES}"
                )));
            }
        }
        if self.mute_mask > 31 {
            return Err(audio_err(format!(
                "AudioConfig.mute_mask={} must be in 0..=31",
                self.mute_mask
            )));
        }
        Ok(())
    }

    /// Returns canonical bus gains `[Master, Sfx, Music, Voice, Ambience]`.
    #[inline]
    pub fn bus_gains(&self) -> [f32; NUM_BUSES] {
        [
            canon_f32(self.master_gain),
            canon_f32(self.sfx_gain),
            canon_f32(self.music_gain),
            canon_f32(self.voice_gain),
            canon_f32(self.ambience_gain),
        ]
    }

    /// Returns per-bus voice caps `[Master, Sfx, Music, Voice, Ambience]`.
    #[inline]
    pub fn bus_caps(&self) -> [u32; NUM_BUSES] {
        [
            self.max_voices,
            self.sfx_max_voices,
            self.music_max_voices,
            self.voice_max_voices,
            self.ambience_max_voices,
        ]
    }
}

reflect! {
    /// Reflected per-tick audio governance & signal QA telemetry resource.
    pub struct AudioTelemetry {
        pub steps: u64 = 0,
        pub blocks_mixed: u64 = 0,
        pub sample_clock: u64 = 0,
        pub played: u64 = 0,
        pub active_voices: u32 = 0,
        pub stolen: u64 = 0,
        pub dropped: u64 = 0,
        pub clipped_samples: u64 = 0,
        pub over_samples: u64 = 0,
        pub peak_abs: f32 = 0.0,
        pub rms_dbfs: f32 = -240.0,
        pub peak_dbfs: f32 = -240.0,
        pub max_abs_dc: f32 = 0.0,
        pub silence_ratio: f32 = 1.0,
        pub click_count: u64 = 0,
        pub max_step: f32 = 0.0,
        pub has_lufs: bool = false,
        pub integrated_lufs: f32 = -240.0,
        pub band_low: f32 = 0.0,
        pub band_mid: f32 = 0.0,
        pub band_high: f32 = 0.0,
    }
}

reflect! {
    /// Deterministic audio lifecycle & governance event emitted by `audio::step`.
    pub struct AudioEvent {
        pub kind: AudioEventKind = AudioEventKind::Started,
        pub clip_id: u32 = 0,
        pub voice_gen: u64 = 0,
        pub bus: AudioBus = AudioBus::Sfx,
        pub drop_reason: DropReason = DropReason::None,
        pub detail: String = String::new(),
    }
}
