//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic `48_000` Hz block audio mixer, voice governance, spatialization,
//! click-free declick tails, PCM16 LE WAV export, complete `SAUD` binary checkpoints,
//! and agent-first audio QA crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero OS audio devices, zero threads, zero wall clocks,
//!   zero filesystem/GPU/window dependencies, zero `HashMap`/`HashSet`, and zero
//!   mutable globals or `thread_local!` state.
//! - **Deterministic `48_000` Hz / `256`-sample block mixer ([`mixer`]):** [`AudioState`]
//!   mixes up to 64 voices across 5 buses (`Master`, `Sfx`, `Music`, `Voice`, `Ambience`)
//!   with constant-power stereo panning, smooth distance rolloff, 1-pole occlusion LPF,
//!   per-block parameter slewing, priority-ranked voice stealing with 5 ms (`240`-sample)
//!   raised-cosine `DeclickTail` continuity, and zero steady-state heap allocations.
//! - **Hash-invisible observation ([`AudioCursor`], [`AudioSink`]):** External observers
//!   read mixed blocks via an owned [`AudioCursor`] and `&Sim` (statically immutable),
//!   guaranteeing identical `Sim::hash()` whether audio is captured to WAV or silent.
//! - **Complete binary checkpoints ([`AudioStore`]):** Opaque `"audio::state"` persists
//!   the full [`AudioBank`], active voices, RNG states, filter states, declick tails,
//!   cooldowns, emitter bindings, and streaming [`AudioQaAccum`] (`SAUD` magic, strict
//!   DoS and `-0.0`/NaN rejection) inside `Sim::snapshot()` / `Sim::hash()`.
//! - **Agent audio QA & built-in assertions ([`qa`], [`PLUGIN`]):** ITU-R BS.1770-4
//!   K-weighted LUFS (absolute `-70` LUFS + relative `-10` LU gates), 3-band spectral
//!   balance, click/DC/silence/clip detectors, WAV PCM16 LE codec, and non-vacuous
//!   assertions (`audio::no_clip`, `audio::audible`, `audio::no_dc`, `audio::no_clicks`,
//!   `audio::no_drops`, `audio::lufs_range`).

#![forbid(unsafe_code)]

pub mod bank;
pub mod mixer;
pub mod qa;
pub mod system;
pub mod types;

pub use bank::{AdsrEnv, AudioBank, ClipDef, ClipId, ClipMeta, ClipSource};
pub use mixer::{
    AudioCursor, AudioQaAccum, AudioSink, AudioState, BiquadF64, DB_FLOOR,
    DEFAULT_CLICK_STEP_THRESHOLD, DrainStats, EmitterBinding, LUFS_HIST_BINS,
    LUFS_SUB_BLOCK_FRAMES, MAX_PENDING_EVENTS, MAX_TRACKED_COOLDOWNS, MAX_TRACKED_EMITTERS,
    MixScratch, NullSink, SAUD_MAGIC, SAUD_VERSION, SILENCE_BLOCK_RMS_THRESHOLD, TAP_RING_BLOCKS,
    TapRing, VecSink, VoiceHandle, WavBufSink, linear_to_dbfs, validate_stereo_pcm,
};
pub use qa::{
    AudioQaBudgets, AudioQaRecorder, AudioQaReport, AudioQaWarning, BenchMixerResult,
    MAX_BENCH_BLOCKS, MAX_QA_WARNINGS, MAX_SPECTROGRAM_WINDOWS, SPECTROGRAM_BANDS_HZ, analyze_pcm,
    bench_mixer, decode_wav_pcm16_le, encode_wav_pcm16_le, spectrogram_json,
};
pub use system::{AudioStore, step_audio};
pub use types::{
    AudioBus, AudioConfig, AudioEmitter, AudioEvent, AudioEventKind, AudioListener, AudioStats,
    AudioTelemetry, BLOCK_SAMPLES, BLOCK_STEREO_SAMPLES, CHANNELS, Cue, DECLICK_SAMPLES,
    DropReason, Listener, MAX_AUDIO_COORD, MAX_BANK_CLIPS, MAX_BANK_PCM_SAMPLES,
    MAX_CLIP_NAME_BYTES, MAX_DECLICK_TAILS, MAX_PCM_AMPLITUDE, MAX_PCM_SAMPLES_PER_CLIP,
    MAX_STEP_DT_S, MAX_VOICES, MAX_WAV_FRAMES, NUM_BUSES, NUM_DROP_REASONS, SAMPLE_RATE_HZ,
    SUBNORMAL_FLUSH, SUBNORMAL_FLUSH_F64, Waveform, canon_f32, canon_f64, canon_vec3, flush_f32,
    flush_f64, validate_audio_transform,
};

use scrim_core::{App, Assertion, Error, Plugin, Sim, Transform, Value};
use serde_json::json;

/// Constructs a prescriptive `E-AUDIO` error.
#[inline]
pub fn audio_err(msg: impl Into<String>) -> Error {
    Error::new("E-AUDIO", msg)
}

fn reject_unknown_params(
    assertion_name: &str,
    params: &Value,
    allowed: &[&str],
) -> Result<(), Error> {
    let Some(obj) = params.as_object() else {
        return Err(Error::path(format!(
            "{assertion_name} params must be a JSON object, got {params}"
        )));
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(Error::path(format!(
                "{assertion_name} received unknown parameter `{key}` (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn opt_f32_param(
    assertion_name: &str,
    params: &Value,
    key: &str,
    default: f32,
) -> Result<f32, Error> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    let Some(f) = v.as_f64() else {
        return Err(Error::path(format!(
            "{assertion_name} param `{key}` must be a finite number"
        )));
    };
    let f32v = f as f32;
    if !f32v.is_finite() {
        return Err(Error::path(format!(
            "{assertion_name} param `{key}` must be finite"
        )));
    }
    Ok(f32v)
}

fn opt_u64_param(
    assertion_name: &str,
    params: &Value,
    key: &str,
    default: u64,
) -> Result<u64, Error> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    v.as_u64().ok_or_else(|| {
        Error::path(format!(
            "{assertion_name} param `{key}` must be a non-negative integer"
        ))
    })
}

fn assert_no_clip(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("audio::no_clip", params, &["max_clipped"])?;
    let max_clipped = opt_u64_param("audio::no_clip", params, "max_clipped", 0)?;
    let tel = sim.world.try_resource::<AudioTelemetry>()?;
    let pass = tel.steps > 0
        && tel.blocks_mixed > 0
        && tel.played > 0
        && tel.clipped_samples <= max_clipped
        && tel.over_samples == 0;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "blocks_mixed": tel.blocks_mixed,
        "played": tel.played,
        "clipped_samples": tel.clipped_samples,
        "over_samples": tel.over_samples,
        "peak_abs": tel.peak_abs,
        "peak_dbfs": tel.peak_dbfs,
        "max_clipped": max_clipped,
    }))
}

fn assert_audible(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params(
        "audio::audible",
        params,
        &["min_rms_dbfs", "max_silence_ratio"],
    )?;
    let min_rms_dbfs = opt_f32_param("audio::audible", params, "min_rms_dbfs", -60.0)?;
    let max_silence_ratio = opt_f32_param("audio::audible", params, "max_silence_ratio", 0.99)?;
    if !(-240.0..=0.0).contains(&min_rms_dbfs) {
        return Err(Error::path(format!(
            "audio::audible param `min_rms_dbfs` ({min_rms_dbfs}) must be in -240.0..=0.0"
        )));
    }
    if !(0.0..=1.0).contains(&max_silence_ratio) {
        return Err(Error::path(format!(
            "audio::audible param `max_silence_ratio` ({max_silence_ratio}) must be in 0.0..=1.0"
        )));
    }
    let tel = sim.world.try_resource::<AudioTelemetry>()?;
    let pass = tel.steps > 0
        && tel.blocks_mixed > 0
        && tel.played > 0
        && tel.rms_dbfs >= min_rms_dbfs
        && tel.silence_ratio <= max_silence_ratio;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "blocks_mixed": tel.blocks_mixed,
        "played": tel.played,
        "rms_dbfs": tel.rms_dbfs,
        "min_rms_dbfs": min_rms_dbfs,
        "silence_ratio": tel.silence_ratio,
        "max_silence_ratio": max_silence_ratio,
    }))
}

fn assert_no_dc(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("audio::no_dc", params, &["max_abs_dc"])?;
    let max_abs_dc = opt_f32_param("audio::no_dc", params, "max_abs_dc", 0.02)?;
    if !(0.0..=1.0).contains(&max_abs_dc) {
        return Err(Error::path(format!(
            "audio::no_dc param `max_abs_dc` ({max_abs_dc}) must be in 0.0..=1.0"
        )));
    }
    let tel = sim.world.try_resource::<AudioTelemetry>()?;
    let pass =
        tel.steps > 0 && tel.blocks_mixed > 0 && tel.played > 0 && tel.max_abs_dc <= max_abs_dc;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "blocks_mixed": tel.blocks_mixed,
        "played": tel.played,
        "max_abs_dc": tel.max_abs_dc,
        "limit": max_abs_dc,
    }))
}

fn assert_no_clicks(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("audio::no_clicks", params, &["max_clicks"])?;
    let max_clicks = opt_u64_param("audio::no_clicks", params, "max_clicks", 0)?;
    let tel = sim.world.try_resource::<AudioTelemetry>()?;
    let pass =
        tel.steps > 0 && tel.blocks_mixed > 0 && tel.played > 0 && tel.click_count <= max_clicks;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "blocks_mixed": tel.blocks_mixed,
        "played": tel.played,
        "click_count": tel.click_count,
        "max_step": tel.max_step,
        "max_clicks": max_clicks,
    }))
}

fn assert_no_drops(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("audio::no_drops", params, &["max_dropped"])?;
    let max_dropped = opt_u64_param("audio::no_drops", params, "max_dropped", 0)?;
    let tel = sim.world.try_resource::<AudioTelemetry>()?;
    let pass =
        tel.steps > 0 && tel.blocks_mixed > 0 && tel.played > 0 && tel.dropped <= max_dropped;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "blocks_mixed": tel.blocks_mixed,
        "played": tel.played,
        "dropped": tel.dropped,
        "stolen": tel.stolen,
        "max_dropped": max_dropped,
    }))
}

fn assert_lufs_range(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("audio::lufs_range", params, &["min_lufs", "max_lufs"])?;
    let min_lufs = opt_f32_param("audio::lufs_range", params, "min_lufs", -30.0)?;
    let max_lufs = opt_f32_param("audio::lufs_range", params, "max_lufs", -6.0)?;
    if !(-240.0..=10.0).contains(&min_lufs)
        || !(-240.0..=10.0).contains(&max_lufs)
        || min_lufs > max_lufs
    {
        return Err(Error::path(format!(
            "audio::lufs_range invalid range [{min_lufs}, {max_lufs}]"
        )));
    }
    let tel = sim.world.try_resource::<AudioTelemetry>()?;
    let pass = tel.steps > 0
        && tel.blocks_mixed > 0
        && tel.played > 0
        && tel.has_lufs
        && tel.integrated_lufs >= min_lufs
        && tel.integrated_lufs <= max_lufs;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "blocks_mixed": tel.blocks_mixed,
        "played": tel.played,
        "has_lufs": tel.has_lufs,
        "integrated_lufs": tel.integrated_lufs,
        "min_lufs": min_lufs,
        "max_lufs": max_lufs,
    }))
}

static ASSERTIONS: &[Assertion] = &[
    Assertion {
        name: "no_clip",
        params: "{max_clipped?: u64}",
        doc: "Assert audio stepped, played >= 1 cue, mixed >= 1 block, had zero >1.0 over-samples and clipped_samples <= max_clipped (W-AUDIO-CLIP)",
        f: assert_no_clip,
    },
    Assertion {
        name: "audible",
        params: "{min_rms_dbfs?: f32, max_silence_ratio?: f32}",
        doc: "Assert audio stepped, played >= 1 cue, mixed >= 1 block, and achieved rms_dbfs >= min_rms_dbfs and silence_ratio <= max_silence_ratio (W-AUDIO-SILENT)",
        f: assert_audible,
    },
    Assertion {
        name: "no_dc",
        params: "{max_abs_dc?: f32}",
        doc: "Assert audio stepped, played >= 1 cue, mixed >= 1 block, and kept max_abs_dc <= limit (W-AUDIO-DC)",
        f: assert_no_dc,
    },
    Assertion {
        name: "no_clicks",
        params: "{max_clicks?: u64}",
        doc: "Assert audio stepped, played >= 1 cue, mixed >= 1 block, and kept click_count <= max_clicks (W-AUDIO-CLICK)",
        f: assert_no_clicks,
    },
    Assertion {
        name: "no_drops",
        params: "{max_dropped?: u64}",
        doc: "Assert audio stepped, played >= 1 cue, mixed >= 1 block, and kept governed dropped cues <= max_dropped (W-AUDIO-DROP)",
        f: assert_no_drops,
    },
    Assertion {
        name: "lufs_range",
        params: "{min_lufs?: f32, max_lufs?: f32}",
        doc: "Assert audio stepped, played >= 1 cue, accumulated >= 400 ms gated ITU-R BS.1770-4 LUFS, and landed inside [min_lufs, max_lufs] (W-AUDIO-LUFS)",
        f: assert_lufs_range,
    },
];

fn build_plugin(app: &mut App) {
    app.component::<AudioListener>()
        .component::<AudioEmitter>()
        .resource(AudioConfig::default())
        .resource(AudioTelemetry::default())
        .event::<AudioEvent>()
        .opaque(
            "audio::state",
            |_| AudioStore::new(0),
            AudioStore::to_bytes,
            |bytes, _| AudioStore::from_bytes(bytes),
        );

    app.system("audio::step", system::step_audio)
        .doc("deterministic 48 kHz / 256-sample audio mixer, spatial emitter sync, voice governance, and signal QA telemetry")
        .reads::<Transform>()
        .reads::<AudioListener>()
        .reads::<AudioEmitter>()
        .reads::<AudioConfig>()
        .writes_opaque::<AudioStore>()
        .writes::<AudioTelemetry>()
        .emits::<AudioEvent>();

    app.schedule(
        r#"
        [[tick]]
        name = "audio::step"
        "#,
    )
    .expect("valid scrim-audio schedule");
}

/// Core `audio` simulation plugin registering [`AudioListener`], [`AudioEmitter`],
/// [`AudioConfig`], [`AudioTelemetry`], [`AudioEvent`], opaque `"audio::state"`
/// ([`AudioStore`]), `audio::step`, and built-in signal QA assertions (`audio::no_clip`,
/// `audio::audible`, `audio::no_dc`, `audio::no_clicks`, `audio::no_drops`,
/// `audio::lufs_range`).
pub static PLUGIN: Plugin = Plugin {
    name: "audio",
    doc: "Clean-room deterministic 48 kHz block audio mixer, voice governance, WAV export, and signal QA telemetry",
    build: build_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};
