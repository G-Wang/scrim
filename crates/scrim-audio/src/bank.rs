//! Deterministic audio clip registry ([`AudioBank`]), procedural waveform
//! definitions, ADSR envelopes, and validated PCM buffer storage.

use scrim_core::Error;
use std::collections::BTreeMap;

use crate::audio_err;
use crate::types::{
    AudioBus, MAX_BANK_CLIPS, MAX_BANK_PCM_SAMPLES, MAX_CLIP_NAME_BYTES, MAX_PCM_SAMPLES_PER_CLIP,
    SAMPLE_RATE_HZ, Waveform, canon_f32,
};

/// Stable numeric identifier for a registered clip inside an [`AudioBank`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClipId(pub u32);

/// Deterministic ADSR amplitude envelope (times in seconds, sustain in `0.0..=1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdsrEnv {
    pub attack_s: f32,
    pub decay_s: f32,
    pub sustain: f32,
    pub release_s: f32,
}

impl Default for AdsrEnv {
    fn default() -> Self {
        Self {
            attack_s: 0.005,
            decay_s: 0.05,
            sustain: 0.7,
            release_s: 0.05,
        }
    }
}

impl AdsrEnv {
    /// Validates finite durations (`0.0..=60.0` s) and sustain level (`0.0..=1.0`),
    /// returning a `-0.0`-canonicalized copy.
    pub fn validated(&self) -> Result<Self, Error> {
        for (name, val) in [
            ("attack_s", self.attack_s),
            ("decay_s", self.decay_s),
            ("release_s", self.release_s),
        ] {
            if !val.is_finite() || !(0.0..=60.0).contains(&val) {
                return Err(audio_err(format!(
                    "AdsrEnv.{name}={val} must be finite and in 0.0..=60.0"
                )));
            }
        }
        if !self.sustain.is_finite() || !(0.0..=1.0).contains(&self.sustain) {
            return Err(audio_err(format!(
                "AdsrEnv.sustain={} must be finite and in 0.0..=1.0",
                self.sustain
            )));
        }
        Ok(Self {
            attack_s: canon_f32(self.attack_s),
            decay_s: canon_f32(self.decay_s),
            sustain: canon_f32(self.sustain),
            release_s: canon_f32(self.release_s),
        })
    }

    #[inline]
    pub fn attack_samples(self) -> u32 {
        (f64::from(self.attack_s) * f64::from(SAMPLE_RATE_HZ)).round() as u32
    }

    #[inline]
    pub fn decay_samples(self) -> u32 {
        (f64::from(self.decay_s) * f64::from(SAMPLE_RATE_HZ)).round() as u32
    }

    #[inline]
    pub fn release_samples(self) -> u32 {
        (f64::from(self.release_s) * f64::from(SAMPLE_RATE_HZ)).round() as u32
    }
}

/// Per-clip governance metadata enforced deterministically on cue trigger.
///
/// [`bus`](Self::bus), [`priority`](Self::priority), and [`looping`](Self::looping)
/// supply clip-level defaults whenever a [`Cue`](crate::Cue) leaves the matching
/// `Option` field as `None` (the default for [`Cue::new`](crate::Cue::new) and
/// [`Cue::spatial`](crate::Cue::spatial)). A `Cue` that sets `Some(...)` — or an ECS
/// [`AudioEmitter`](crate::AudioEmitter), whose reflected `bus`/`priority`/`looping`
/// component fields are always explicit overrides — takes precedence over `ClipMeta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipMeta {
    pub bus: AudioBus,
    /// Default voice-stealing priority (`0..=255`, higher wins) inherited by cues with
    /// `Cue::priority == None`.
    pub priority: u8,
    pub cull_range_m: f32,
    pub cooldown_s: f32,
    pub max_instances: u32,
    pub default_gain: f32,
    pub looping: bool,
}

impl Default for ClipMeta {
    fn default() -> Self {
        Self {
            bus: AudioBus::Sfx,
            priority: 128,
            cull_range_m: 120.0,
            cooldown_s: 0.0,
            max_instances: 8,
            default_gain: 1.0,
            looping: false,
        }
    }
}

impl ClipMeta {
    /// Validates finite governance bounds and canonicalizes `-0.0` -> `+0.0`.
    pub fn validated(&self) -> Result<Self, Error> {
        if !self.cull_range_m.is_finite() || !(0.0..=100_000.0).contains(&self.cull_range_m) {
            return Err(audio_err(format!(
                "ClipMeta.cull_range_m={} must be finite and in 0.0..=100000.0",
                self.cull_range_m
            )));
        }
        if !self.cooldown_s.is_finite() || !(0.0..=600.0).contains(&self.cooldown_s) {
            return Err(audio_err(format!(
                "ClipMeta.cooldown_s={} must be finite and in 0.0..=600.0",
                self.cooldown_s
            )));
        }
        if !(1..=64).contains(&self.max_instances) {
            return Err(audio_err(format!(
                "ClipMeta.max_instances={} must be in 1..=64",
                self.max_instances
            )));
        }
        if !self.default_gain.is_finite() || !(0.0..=4.0).contains(&self.default_gain) {
            return Err(audio_err(format!(
                "ClipMeta.default_gain={} must be finite and in 0.0..=4.0",
                self.default_gain
            )));
        }
        Ok(Self {
            bus: self.bus,
            priority: self.priority,
            cull_range_m: canon_f32(self.cull_range_m),
            cooldown_s: canon_f32(self.cooldown_s),
            max_instances: self.max_instances,
            default_gain: canon_f32(self.default_gain),
            looping: self.looping,
        })
    }

    #[inline]
    pub fn cooldown_samples(self) -> u64 {
        (f64::from(self.cooldown_s) * f64::from(SAMPLE_RATE_HZ)).round() as u64
    }
}

/// Signal generator or validated 48 kHz mono PCM sample buffer backing a clip.
#[derive(Clone, Debug, PartialEq)]
pub enum ClipSource {
    Procedural {
        waveform: Waveform,
        freq_hz: f32,
        duration_s: f32,
        env: AdsrEnv,
    },
    Pcm {
        samples: Vec<f32>,
        loop_start: u32,
        loop_end: u32,
    },
}

impl ClipSource {
    /// Validates finite bounds, PCM rate/length caps, and loop indices,
    /// returning a `-0.0`-canonicalized copy.
    pub fn validated(&self) -> Result<Self, Error> {
        match self {
            Self::Procedural {
                waveform,
                freq_hz,
                duration_s,
                env,
            } => {
                if !freq_hz.is_finite() || !(20.0..=20_000.0).contains(freq_hz) {
                    return Err(audio_err(format!(
                        "Procedural freq_hz={freq_hz} must be finite and in 20.0..=20000.0"
                    )));
                }
                if !duration_s.is_finite() || !(0.001..=600.0).contains(duration_s) {
                    return Err(audio_err(format!(
                        "Procedural duration_s={duration_s} must be finite and in 0.001..=600.0"
                    )));
                }
                Ok(Self::Procedural {
                    waveform: *waveform,
                    freq_hz: canon_f32(*freq_hz),
                    duration_s: canon_f32(*duration_s),
                    env: env.validated()?,
                })
            }
            Self::Pcm {
                samples,
                loop_start,
                loop_end,
            } => {
                if samples.is_empty() {
                    return Err(audio_err("PCM clip must contain at least 1 sample"));
                }
                if samples.len() > MAX_PCM_SAMPLES_PER_CLIP {
                    return Err(audio_err(format!(
                        "PCM clip length {} exceeds limit ({MAX_PCM_SAMPLES_PER_CLIP} samples)",
                        samples.len()
                    )));
                }
                let len_u32 = samples.len() as u32;
                if *loop_start > *loop_end || *loop_end > len_u32 {
                    return Err(audio_err(format!(
                        "PCM loop range {}..{} out of bounds for length {len_u32}",
                        loop_start, loop_end
                    )));
                }
                let mut clean = Vec::with_capacity(samples.len());
                for (i, &s) in samples.iter().enumerate() {
                    if !s.is_finite() || s.abs() > crate::types::MAX_PCM_AMPLITUDE {
                        return Err(audio_err(format!(
                            "PCM sample[{i}]={s} must be finite and within ±{}",
                            crate::types::MAX_PCM_AMPLITUDE
                        )));
                    }
                    clean.push(canon_f32(s));
                }
                Ok(Self::Pcm {
                    samples: clean,
                    loop_start: *loop_start,
                    loop_end: *loop_end,
                })
            }
        }
    }

    #[inline]
    pub fn pcm_len(&self) -> usize {
        match self {
            Self::Procedural { .. } => 0,
            Self::Pcm { samples, .. } => samples.len(),
        }
    }
}

/// Registered clip entry combining name, governance metadata, and signal source.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipDef {
    pub id: ClipId,
    pub name: String,
    pub meta: ClipMeta,
    pub source: ClipSource,
}

/// Deterministic, DoS-bounded audio clip bank persisted inside `SAUD` snapshots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioBank {
    clips: BTreeMap<ClipId, ClipDef>,
    by_name: BTreeMap<String, ClipId>,
    total_pcm_samples: usize,
}

impl AudioBank {
    /// Creates an empty [`AudioBank`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a validated clip with explicit [`ClipId`], enforcing unique IDs,
    /// unique non-empty names, clip count cap (`MAX_BANK_CLIPS`), and cumulative
    /// PCM sample budget (`MAX_BANK_PCM_SAMPLES`).
    pub fn register(
        &mut self,
        id: ClipId,
        name: impl Into<String>,
        meta: ClipMeta,
        source: ClipSource,
    ) -> Result<ClipId, Error> {
        let name = name.into();
        if name.is_empty() || name.len() > MAX_CLIP_NAME_BYTES {
            return Err(audio_err(format!(
                "clip name `{name}` must be 1..={MAX_CLIP_NAME_BYTES} bytes"
            )));
        }
        if self.clips.contains_key(&id) {
            return Err(audio_err(format!("duplicate clip id {}", id.0)));
        }
        if self.by_name.contains_key(&name) {
            return Err(audio_err(format!("duplicate clip name `{name}`")));
        }
        if self.clips.len() >= MAX_BANK_CLIPS {
            return Err(audio_err(format!(
                "AudioBank clip limit ({MAX_BANK_CLIPS}) exceeded"
            )));
        }
        let meta = meta.validated()?;
        let source = source.validated()?;
        let add_samples = source.pcm_len();
        let next_total = self
            .total_pcm_samples
            .checked_add(add_samples)
            .ok_or_else(|| audio_err("AudioBank total PCM sample count overflow"))?;
        if next_total > MAX_BANK_PCM_SAMPLES {
            return Err(audio_err(format!(
                "AudioBank cumulative PCM samples {next_total} exceeds cap ({MAX_BANK_PCM_SAMPLES})"
            )));
        }
        self.total_pcm_samples = next_total;
        self.by_name.insert(name.clone(), id);
        self.clips.insert(
            id,
            ClipDef {
                id,
                name,
                meta,
                source,
            },
        );
        Ok(id)
    }

    /// Convenience helper to register a procedural waveform clip.
    #[allow(clippy::too_many_arguments)]
    pub fn register_procedural(
        &mut self,
        id: ClipId,
        name: impl Into<String>,
        waveform: Waveform,
        freq_hz: f32,
        duration_s: f32,
        env: AdsrEnv,
        meta: ClipMeta,
    ) -> Result<ClipId, Error> {
        self.register(
            id,
            name,
            meta,
            ClipSource::Procedural {
                waveform,
                freq_hz,
                duration_s,
                env,
            },
        )
    }

    /// Convenience helper to register a `48_000` Hz mono PCM clip.
    #[allow(clippy::too_many_arguments)]
    pub fn register_pcm(
        &mut self,
        id: ClipId,
        name: impl Into<String>,
        sample_rate_hz: u32,
        samples: Vec<f32>,
        loop_start: u32,
        loop_end: u32,
        meta: ClipMeta,
    ) -> Result<ClipId, Error> {
        if sample_rate_hz != SAMPLE_RATE_HZ {
            return Err(audio_err(format!(
                "PCM clip sample_rate_hz={sample_rate_hz} unsupported (scrim-audio requires {SAMPLE_RATE_HZ} Hz)"
            )));
        }
        self.register(
            id,
            name,
            meta,
            ClipSource::Pcm {
                samples,
                loop_start,
                loop_end,
            },
        )
    }

    #[inline]
    pub fn get(&self, id: ClipId) -> Option<&ClipDef> {
        self.clips.get(&id)
    }

    #[inline]
    pub fn id_by_name(&self, name: &str) -> Option<ClipId> {
        self.by_name.get(name).copied()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.clips.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    #[inline]
    pub fn total_pcm_samples(&self) -> usize {
        self.total_pcm_samples
    }

    /// Iterates clips in strictly ascending [`ClipId`] order.
    pub fn iter(&self) -> impl Iterator<Item = (&ClipId, &ClipDef)> {
        self.clips.iter()
    }

    /// Clears all clips from the bank.
    pub fn clear(&mut self) {
        self.clips.clear();
        self.by_name.clear();
        self.total_pcm_samples = 0;
    }
}
