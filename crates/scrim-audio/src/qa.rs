//! Deterministic `48_000` Hz stereo PCM16 LE WAV encoder/decoder, standalone
//! audio signal QA analyzer ([`AudioQaRecorder`], [`analyze_pcm`]), deterministic
//! log-band spectrogram summary ([`spectrogram_json`]), and headless mixer
//! throughput harness ([`bench_mixer`]).

use scrim_core::glam::Vec3;
use scrim_core::{Error, Value};
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use serde_json::json;

use crate::audio_err;
use crate::bank::{AdsrEnv, ClipId, ClipMeta};
use crate::mixer::{
    AudioQaAccum, AudioSink, AudioState, DEFAULT_CLICK_STEP_THRESHOLD, MixScratch, NullSink,
    validate_stereo_pcm,
};
use crate::types::{
    BLOCK_SAMPLES, BLOCK_STEREO_SAMPLES, CHANNELS, Cue, MAX_VOICES, MAX_WAV_FRAMES, SAMPLE_RATE_HZ,
    Waveform, canon_f32,
};

/// Maximum warnings retained in an [`AudioQaReport`].
pub const MAX_QA_WARNINGS: usize = 256;
/// Maximum spectrogram analysis windows returned by [`spectrogram_json`].
pub const MAX_SPECTROGRAM_WINDOWS: usize = 256;
/// Maximum blocks allowed in a single [`bench_mixer`] invocation.
pub const MAX_BENCH_BLOCKS: usize = 10_000;

/// 16 deterministic log-spaced center frequencies (Hz) for [`spectrogram_json`].
pub const SPECTROGRAM_BANDS_HZ: [f32; 16] = [
    63.0, 100.0, 160.0, 250.0, 400.0, 630.0, 1_000.0, 1_600.0, 2_500.0, 3_150.0, 4_000.0, 5_000.0,
    6_300.0, 8_000.0, 10_000.0, 12_500.0,
];

/// Encodes interleaved stereo `f32` samples (`48_000` Hz, `[-1.0, 1.0]`) into a
/// bit-exact canonical 44-byte RIFF/WAVE PCM16 little-endian byte buffer.
pub fn encode_wav_pcm16_le(interleaved_stereo: &[f32]) -> Result<Vec<u8>, Error> {
    validate_stereo_pcm(interleaved_stereo)?;
    let data_bytes = interleaved_stereo
        .len()
        .checked_mul(2)
        .ok_or_else(|| audio_err("WAV byte size overflow"))?;
    let data_bytes_u32 = u32::try_from(data_bytes)
        .map_err(|_| audio_err("WAV payload exceeds 4 GiB RIFF u32 limit"))?;
    let riff_chunk_size = 36u32
        .checked_add(data_bytes_u32)
        .ok_or_else(|| audio_err("WAV RIFF chunk size overflow"))?;

    let channels_u16 = CHANNELS as u16;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels_u16 * (bits_per_sample / 8);
    let byte_rate: u32 = SAMPLE_RATE_HZ * u32::from(block_align);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_chunk_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk length
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format tag
    out.extend_from_slice(&channels_u16.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE_HZ.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes_u32.to_le_bytes());

    for &s in interleaved_stereo {
        let clamped = dmath::clamp(canon_f32(s), -1.0, 1.0);
        let scaled = (f64::from(clamped) * 32_767.0).round() as i32;
        let q = scaled.clamp(-32_768, 32_767) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    Ok(out)
}

/// Strictly decodes a canonical `48_000` Hz stereo PCM16 LE WAV buffer produced by
/// [`encode_wav_pcm16_le`].
pub fn decode_wav_pcm16_le(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    if bytes.len() < 44 {
        return Err(audio_err("WAV buffer shorter than 44-byte RIFF header"));
    }
    if &bytes[0..4] != b"RIFF"
        || &bytes[8..12] != b"WAVE"
        || &bytes[12..16] != b"fmt "
        || &bytes[36..40] != b"data"
    {
        return Err(audio_err("WAV buffer has invalid RIFF/WAVE/fmt/data tags"));
    }
    let riff_size = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes")) as usize;
    let fmt_len = u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes"));
    let audio_fmt = u16::from_le_bytes(bytes[20..22].try_into().expect("2 bytes"));
    let channels = u16::from_le_bytes(bytes[22..24].try_into().expect("2 bytes"));
    let sample_rate = u32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes"));
    let byte_rate = u32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes"));
    let block_align = u16::from_le_bytes(bytes[32..34].try_into().expect("2 bytes"));
    let bits_per_sample = u16::from_le_bytes(bytes[34..36].try_into().expect("2 bytes"));
    let data_bytes = u32::from_le_bytes(bytes[40..44].try_into().expect("4 bytes")) as usize;

    if fmt_len != 16
        || audio_fmt != 1
        || channels != CHANNELS as u16
        || sample_rate != SAMPLE_RATE_HZ
        || bits_per_sample != 16
        || block_align != 4
        || byte_rate != SAMPLE_RATE_HZ * 4
    {
        return Err(audio_err(
            "WAV header does not match canonical 48000 Hz stereo PCM16 format",
        ));
    }
    if !data_bytes.is_multiple_of(4) {
        return Err(audio_err(
            "WAV data chunk byte count is not a multiple of 4",
        ));
    }
    let frames = data_bytes / 4;
    if frames > MAX_WAV_FRAMES {
        return Err(audio_err(format!(
            "WAV frame count {frames} exceeds MAX_WAV_FRAMES ({MAX_WAV_FRAMES})"
        )));
    }
    if bytes.len() != 44 + data_bytes || riff_size != 36 + data_bytes {
        return Err(audio_err(
            "WAV chunk size header does not match actual buffer length",
        ));
    }

    let mut samples = Vec::with_capacity(frames * 2);
    for &[lo, hi] in bytes[44..].as_chunks::<2>().0 {
        let q = i16::from_le_bytes([lo, hi]);
        samples.push(canon_f32(dmath::clamp(f32::from(q) / 32_767.0, -1.0, 1.0)));
    }
    Ok(samples)
}

/// Signal QA thresholds evaluated by [`AudioQaRecorder::finish`] and [`analyze_pcm`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioQaBudgets {
    pub max_clipped_samples: u64,
    pub max_click_count: u64,
    pub click_step_threshold: f32,
    pub max_abs_dc: f32,
    pub min_rms_dbfs: f32,
    pub max_silence_ratio: f32,
    pub lufs_min: Option<f32>,
    pub lufs_max: Option<f32>,
    pub max_dropped: Option<u64>,
}

impl Default for AudioQaBudgets {
    fn default() -> Self {
        Self {
            max_clipped_samples: 0,
            max_click_count: 0,
            click_step_threshold: DEFAULT_CLICK_STEP_THRESHOLD,
            max_abs_dc: 0.02,
            min_rms_dbfs: -60.0,
            max_silence_ratio: 0.99,
            lufs_min: None,
            lufs_max: None,
            max_dropped: None,
        }
    }
}

impl AudioQaBudgets {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.click_step_threshold.is_finite()
            || !(0.001..=2.0).contains(&self.click_step_threshold)
        {
            return Err(audio_err(format!(
                "AudioQaBudgets.click_step_threshold={} must be in 0.001..=2.0",
                self.click_step_threshold
            )));
        }
        if !self.max_abs_dc.is_finite() || !(0.0..=1.0).contains(&self.max_abs_dc) {
            return Err(audio_err(format!(
                "AudioQaBudgets.max_abs_dc={} must be in 0.0..=1.0",
                self.max_abs_dc
            )));
        }
        if !self.min_rms_dbfs.is_finite() || !(-240.0..=0.0).contains(&self.min_rms_dbfs) {
            return Err(audio_err(format!(
                "AudioQaBudgets.min_rms_dbfs={} must be in -240.0..=0.0",
                self.min_rms_dbfs
            )));
        }
        if !self.max_silence_ratio.is_finite() || !(0.0..=1.0).contains(&self.max_silence_ratio) {
            return Err(audio_err(format!(
                "AudioQaBudgets.max_silence_ratio={} must be in 0.0..=1.0",
                self.max_silence_ratio
            )));
        }
        if let Some(lo) = self.lufs_min
            && (!lo.is_finite() || !(-240.0..=10.0).contains(&lo))
        {
            return Err(audio_err(format!("AudioQaBudgets.lufs_min={lo} invalid")));
        }
        if let Some(hi) = self.lufs_max
            && (!hi.is_finite() || !(-240.0..=10.0).contains(&hi))
        {
            return Err(audio_err(format!("AudioQaBudgets.lufs_max={hi} invalid")));
        }
        if let (Some(lo), Some(hi)) = (self.lufs_min, self.lufs_max)
            && lo > hi
        {
            return Err(audio_err(format!(
                "AudioQaBudgets lufs_min ({lo}) must be <= lufs_max ({hi})"
            )));
        }
        Ok(())
    }
}

/// Structured audio QA violation warning (`W-AUDIO-*`).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioQaWarning {
    pub code: String,
    pub message: String,
    pub block_index: u64,
    pub value: f64,
}

/// Complete deterministic signal QA summary returned by [`AudioQaRecorder::finish`] and [`analyze_pcm`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioQaReport {
    pub frames: u64,
    pub blocks: u64,
    pub clipped_samples: u64,
    pub over_samples: u64,
    pub peak_abs: f32,
    pub peak_dbfs: f32,
    pub rms_dbfs: f32,
    pub max_abs_dc: f32,
    pub silence_ratio: f32,
    pub click_count: u64,
    pub max_step: f32,
    pub integrated_lufs: Option<f32>,
    pub band_low: f32,
    pub band_mid: f32,
    pub band_high: f32,
    pub warnings: Vec<AudioQaWarning>,
    pub dropped_warnings: u64,
}

impl AudioQaReport {
    #[inline]
    pub fn passed(&self) -> bool {
        self.frames > 0 && self.warnings.is_empty() && self.dropped_warnings == 0
    }

    pub fn to_json(&self) -> Value {
        let warnings_json: Vec<Value> = self
            .warnings
            .iter()
            .map(|w| {
                json!({
                    "code": w.code,
                    "message": w.message,
                    "block_index": w.block_index,
                    "value": w.value,
                })
            })
            .collect();
        json!({
            "pass": self.passed(),
            "frames": self.frames,
            "blocks": self.blocks,
            "clipped_samples": self.clipped_samples,
            "over_samples": self.over_samples,
            "peak_abs": self.peak_abs,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "max_abs_dc": self.max_abs_dc,
            "silence_ratio": self.silence_ratio,
            "click_count": self.click_count,
            "max_step": self.max_step,
            "integrated_lufs": self.integrated_lufs,
            "band_low": self.band_low,
            "band_mid": self.band_mid,
            "band_high": self.band_high,
            "warnings": warnings_json,
            "dropped_warnings": self.dropped_warnings,
        })
    }
}

/// Standalone [`AudioSink`] recorder evaluating signal QA over streamed 256-sample blocks.
#[derive(Clone, Debug)]
pub struct AudioQaRecorder {
    accum: AudioQaAccum,
    click_step_threshold: f32,
    clipped_samples: u64,
    over_samples: u64,
    last_block_index: u64,
}

impl Default for AudioQaRecorder {
    fn default() -> Self {
        Self::new(DEFAULT_CLICK_STEP_THRESHOLD)
    }
}

impl AudioQaRecorder {
    /// Creates a new recorder, defaulting `click_step_threshold` if non-finite or out of `0.001..=2.0`.
    pub fn new(click_step_threshold: f32) -> Self {
        let thr =
            if click_step_threshold.is_finite() && (0.001..=2.0).contains(&click_step_threshold) {
                canon_f32(click_step_threshold)
            } else {
                DEFAULT_CLICK_STEP_THRESHOLD
            };
        Self {
            accum: AudioQaAccum::new(),
            click_step_threshold: thr,
            clipped_samples: 0,
            over_samples: 0,
            last_block_index: 0,
        }
    }

    /// Validating constructor rejecting invalid `click_step_threshold` with `E-AUDIO`.
    pub fn try_new(click_step_threshold: f32) -> Result<Self, Error> {
        if !click_step_threshold.is_finite() || !(0.001..=2.0).contains(&click_step_threshold) {
            return Err(audio_err(format!(
                "AudioQaRecorder click_step_threshold={click_step_threshold} must be finite and in 0.001..=2.0"
            )));
        }
        Ok(Self::new(click_step_threshold))
    }

    pub fn finish(&self, budgets: &AudioQaBudgets) -> Result<AudioQaReport, Error> {
        budgets.validate()?;
        Ok(build_report(
            &self.accum,
            self.clipped_samples,
            self.over_samples,
            self.last_block_index,
            None,
            budgets,
        ))
    }

    /// Evaluates QA report including governance `dropped_cues` against `budgets.max_dropped`.
    pub fn finish_with_drops(
        &self,
        dropped_cues: u64,
        budgets: &AudioQaBudgets,
    ) -> Result<AudioQaReport, Error> {
        budgets.validate()?;
        Ok(build_report(
            &self.accum,
            self.clipped_samples,
            self.over_samples,
            self.last_block_index,
            Some(dropped_cues),
            budgets,
        ))
    }
}

impl AudioSink for AudioQaRecorder {
    fn on_block(&mut self, block_index: u64, interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES]) {
        self.last_block_index = block_index;
        for &s in interleaved_stereo {
            let a = s.abs();
            if a > 1.0 {
                self.over_samples = self.over_samples.saturating_add(1);
            }
            if a >= 0.999 {
                self.clipped_samples = self.clipped_samples.saturating_add(1);
            }
        }
        self.accum
            .observe_block(interleaved_stereo, self.click_step_threshold);
    }
}

/// Analyzes an arbitrary finite interleaved stereo `48_000` Hz buffer against `budgets`.
pub fn analyze_pcm(
    interleaved_stereo: &[f32],
    budgets: &AudioQaBudgets,
) -> Result<AudioQaReport, Error> {
    validate_stereo_pcm(interleaved_stereo)?;
    budgets.validate()?;

    let mut rec = AudioQaRecorder::try_new(budgets.click_step_threshold)?;
    let mut block_idx = 0u64;
    let (full_blocks, rem) = interleaved_stereo.as_chunks::<BLOCK_STEREO_SAMPLES>();
    for ch in full_blocks {
        rec.on_block(block_idx, ch);
        block_idx += 1;
    }
    if !rem.is_empty() {
        let rem_frames = rem.len() / 2;
        let mut rem_sq = 0.0f64;
        for i in 0..rem_frames {
            let l = crate::types::flush_f32(rem[i * 2]);
            let r = crate::types::flush_f32(rem[i * 2 + 1]);
            for s in [l, r] {
                let a = s.abs();
                if a > 1.0 {
                    rec.over_samples = rec.over_samples.saturating_add(1);
                }
                if a >= 0.999 {
                    rec.clipped_samples = rec.clipped_samples.saturating_add(1);
                }
            }
            rem_sq += rec.accum.observe_frame(l, r, budgets.click_step_threshold);
        }
        rec.accum.total_blocks = rec.accum.total_blocks.saturating_add(1);
        let rms = (rem_sq / (2.0 * (rem_frames as f64))).sqrt() as f32;
        if rms < crate::mixer::SILENCE_BLOCK_RMS_THRESHOLD {
            rec.accum.silent_blocks = rec.accum.silent_blocks.saturating_add(1);
        }
        rec.last_block_index = block_idx;
    }

    rec.finish(budgets)
}

fn push_warning(
    warnings: &mut Vec<AudioQaWarning>,
    dropped: &mut u64,
    code: &str,
    message: String,
    block_index: u64,
    value: f64,
) {
    if warnings.len() < MAX_QA_WARNINGS {
        warnings.push(AudioQaWarning {
            code: code.to_owned(),
            message,
            block_index,
            value,
        });
    } else {
        *dropped = dropped.saturating_add(1);
    }
}

fn build_report(
    accum: &AudioQaAccum,
    clipped_samples: u64,
    over_samples: u64,
    last_block_index: u64,
    dropped_cues: Option<u64>,
    budgets: &AudioQaBudgets,
) -> AudioQaReport {
    let mut warnings = Vec::new();
    let mut dropped_warnings = 0u64;

    let rms_dbfs = accum.rms_dbfs();
    let peak_dbfs = accum.peak_dbfs();
    let max_abs_dc = accum.max_abs_dc();
    let silence_ratio = accum.silence_ratio();
    let integrated_lufs = accum.integrated_lufs();
    let [band_low, band_mid, band_high] = accum.band_ratios();

    if accum.frames == 0 {
        push_warning(
            &mut warnings,
            &mut dropped_warnings,
            "W-AUDIO-SILENT",
            "no audio frames observed".to_owned(),
            last_block_index,
            0.0,
        );
    } else {
        if clipped_samples > budgets.max_clipped_samples {
            push_warning(
                &mut warnings,
                &mut dropped_warnings,
                "W-AUDIO-CLIP",
                format!(
                    "clipped_samples={clipped_samples} exceeds max_clipped_samples={}",
                    budgets.max_clipped_samples
                ),
                last_block_index,
                clipped_samples as f64,
            );
        }
        if accum.click_count > budgets.max_click_count {
            push_warning(
                &mut warnings,
                &mut dropped_warnings,
                "W-AUDIO-CLICK",
                format!(
                    "click_count={} (max_step={:.4}) exceeds max_click_count={}",
                    accum.click_count, accum.max_step, budgets.max_click_count
                ),
                last_block_index,
                accum.click_count as f64,
            );
        }
        if max_abs_dc > budgets.max_abs_dc {
            push_warning(
                &mut warnings,
                &mut dropped_warnings,
                "W-AUDIO-DC",
                format!(
                    "max_abs_dc={max_abs_dc:.4} exceeds max_abs_dc={:.4}",
                    budgets.max_abs_dc
                ),
                last_block_index,
                f64::from(max_abs_dc),
            );
        }
        if rms_dbfs < budgets.min_rms_dbfs || silence_ratio > budgets.max_silence_ratio {
            push_warning(
                &mut warnings,
                &mut dropped_warnings,
                "W-AUDIO-SILENT",
                format!(
                    "rms_dbfs={rms_dbfs:.2} (min {:.2}), silence_ratio={silence_ratio:.3} (max {:.3})",
                    budgets.min_rms_dbfs, budgets.max_silence_ratio
                ),
                last_block_index,
                f64::from(rms_dbfs),
            );
        }
        if budgets.lufs_min.is_some() || budgets.lufs_max.is_some() {
            match integrated_lufs {
                None => push_warning(
                    &mut warnings,
                    &mut dropped_warnings,
                    "W-AUDIO-LUFS",
                    "integrated LUFS unavailable (< 400 ms above -70 LUFS gate)".to_owned(),
                    last_block_index,
                    f64::from(crate::mixer::DB_FLOOR),
                ),
                Some(lufs) => {
                    let below = budgets.lufs_min.is_some_and(|lo| lufs < lo);
                    let above = budgets.lufs_max.is_some_and(|hi| lufs > hi);
                    if below || above {
                        push_warning(
                            &mut warnings,
                            &mut dropped_warnings,
                            "W-AUDIO-LUFS",
                            format!(
                                "integrated_lufs={lufs:.2} outside [{:?}, {:?}]",
                                budgets.lufs_min, budgets.lufs_max
                            ),
                            last_block_index,
                            f64::from(lufs),
                        );
                    }
                }
            }
        }
    }

    if let (Some(dropped), Some(max_d)) = (dropped_cues, budgets.max_dropped)
        && dropped > max_d
    {
        push_warning(
            &mut warnings,
            &mut dropped_warnings,
            "W-AUDIO-DROP",
            format!("dropped cues {dropped} exceeds max_dropped={max_d}"),
            last_block_index,
            dropped as f64,
        );
    }

    AudioQaReport {
        frames: accum.frames,
        blocks: accum.total_blocks,
        clipped_samples,
        over_samples,
        peak_abs: accum.peak_abs,
        peak_dbfs,
        rms_dbfs,
        max_abs_dc,
        silence_ratio,
        click_count: accum.click_count,
        max_step: accum.max_step,
        integrated_lufs,
        band_low,
        band_mid,
        band_high,
        warnings,
        dropped_warnings,
    }
}

/// Computes a bounded, bit-exact Hann-windowed 16-band log-frequency spectrogram
/// JSON summary over `interleaved_stereo` (`48_000` Hz) using `scrim_math::dmath`
/// (zero external FFT crates).
pub fn spectrogram_json(
    interleaved_stereo: &[f32],
    window_frames: usize,
    hop_frames: usize,
) -> Result<Value, Error> {
    validate_stereo_pcm(interleaved_stereo)?;
    if !(64..=4096).contains(&window_frames) {
        return Err(audio_err(format!(
            "spectrogram window_frames={window_frames} must be in 64..=4096"
        )));
    }
    if hop_frames == 0 || hop_frames > window_frames {
        return Err(audio_err(format!(
            "spectrogram hop_frames={hop_frames} must be in 1..={window_frames}"
        )));
    }
    let total_frames = interleaved_stereo.len() / 2;
    let mut hann = Vec::with_capacity(window_frames);
    let denom = (window_frames - 1) as f32;
    for n in 0..window_frames {
        let w = 0.5 * (1.0 - dmath::cos(core::f32::consts::TAU * (n as f32) / denom));
        hann.push(canon_f32(w));
    }

    let mut windows_json = Vec::new();
    let mut start = 0usize;
    while start + window_frames <= total_frames && windows_json.len() < MAX_SPECTROGRAM_WINDOWS {
        let mut band_db = Vec::with_capacity(SPECTROGRAM_BANDS_HZ.len());
        for &freq_hz in &SPECTROGRAM_BANDS_HZ {
            let omega = core::f32::consts::TAU * freq_hz / (SAMPLE_RATE_HZ as f32);
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &w) in hann.iter().enumerate() {
                let idx = (start + n) * 2;
                let mono = 0.5 * (interleaved_stereo[idx] + interleaved_stereo[idx + 1]) * w;
                let (s, c) = dmath::sin_cos(omega * (n as f32));
                re += f64::from(mono) * f64::from(c);
                im -= f64::from(mono) * f64::from(s);
            }
            let norm = (window_frames as f64) * 0.5;
            let mag = ((re * re + im * im).sqrt() / norm) as f32;
            band_db.push(crate::mixer::linear_to_dbfs(mag));
        }
        windows_json.push(json!({
            "start_frame": start,
            "time_s": canon_f32((start as f32) / (SAMPLE_RATE_HZ as f32)),
            "bands_dbfs": band_db,
        }));
        start += hop_frames;
    }

    Ok(json!({
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_frames": window_frames,
        "hop_frames": hop_frames,
        "bands_hz": SPECTROGRAM_BANDS_HZ,
        "windows": windows_json,
    }))
}

/// Deterministic summary returned by [`bench_mixer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchMixerResult {
    pub voices: usize,
    pub blocks: usize,
    pub frames: u64,
    pub active_voices_end: u32,
    pub peak_abs: f32,
    pub output_hash: u64,
}

/// Deterministic headless mixer throughput/regression harness exercising `voice_count`
/// spatialized procedural voices over `blocks` consecutive `256`-sample blocks using
/// [`MixScratch`] + [`NullSink`].
pub fn bench_mixer(
    voice_count: usize,
    blocks: usize,
    seed: u64,
) -> Result<BenchMixerResult, Error> {
    if !(1..=MAX_VOICES).contains(&voice_count) {
        return Err(audio_err(format!(
            "bench_mixer voice_count={voice_count} must be in 1..={MAX_VOICES}"
        )));
    }
    if !(1..=MAX_BENCH_BLOCKS).contains(&blocks) {
        return Err(audio_err(format!(
            "bench_mixer blocks={blocks} must be in 1..={MAX_BENCH_BLOCKS}"
        )));
    }
    let mut state = AudioState::new(seed);
    state.config.max_voices = MAX_VOICES as u32;
    state.config.sfx_max_voices = MAX_VOICES as u32;
    state.config.max_starts_per_block = MAX_VOICES as u32;

    let meta = ClipMeta {
        max_instances: MAX_VOICES as u32,
        looping: true,
        ..ClipMeta::default()
    };
    state.bank.register_procedural(
        ClipId(1),
        "bench_sine",
        Waveform::Sine,
        220.0,
        10.0,
        AdsrEnv {
            attack_s: 0.005,
            decay_s: 0.02,
            sustain: 0.8,
            release_s: 0.02,
        },
        meta,
    )?;

    let per_voice_gain = canon_f32(0.5 / (voice_count as f32).sqrt());
    for i in 0..voice_count {
        let angle = core::f32::consts::TAU * (i as f32) / (voice_count as f32);
        let (s, c) = dmath::sin_cos(angle);
        let mut cue = Cue::spatial(1, Vec3::new(c * 4.0, 0.0, s * 4.0));
        cue.gain = per_voice_gain;
        cue.pitch = canon_f32(0.75 + 0.5 * ((i % 8) as f32) / 8.0);
        cue.looping = Some(true);
        state.play(&cue)?;
    }

    let mut scratch = MixScratch::new();
    let mut sink = NullSink;
    let mut hasher = Fnv1a64::new();
    for _ in 0..blocks {
        state.mix_block(&mut scratch, &mut sink);
        for &s in &scratch.out_stereo {
            hasher.write_u32(s.to_bits());
        }
    }

    Ok(BenchMixerResult {
        voices: voice_count,
        blocks,
        frames: (blocks as u64) * (BLOCK_SAMPLES as u64),
        active_voices_end: state.stats.active_voices,
        peak_abs: state.stats.peak_abs,
        output_hash: hasher.finish(),
    })
}
