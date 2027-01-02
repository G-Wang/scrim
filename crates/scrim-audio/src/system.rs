//! Deterministic `audio::step` ECS system and snapshot-persisted opaque `"audio::state"`
//! [`AudioStore`].

use scrim_core::{Ctx, Entity, Error, Transform};
use std::collections::BTreeSet;

use crate::audio_err;
use crate::bank::{AdsrEnv, ClipId, ClipMeta, ClipSource};
use crate::mixer::{AudioSink, AudioState, MixScratch, TapRing, VoiceHandle};
use crate::types::{
    AudioConfig, AudioEmitter, AudioListener, AudioTelemetry, BLOCK_SAMPLES, BLOCK_STEREO_SAMPLES,
    Cue, Listener, SAMPLE_RATE_HZ, Waveform, canon_f64, validate_audio_transform,
};

/// Snapshot-persisted opaque `"audio::state"` store wrapping deterministic [`AudioState`]
/// alongside transient, non-serialized, hash-invisible [`MixScratch`] and [`TapRing`].
#[derive(Clone, Debug)]
pub struct AudioStore {
    state: AudioState,
    scratch: Box<MixScratch>,
    tap_ring: Box<TapRing>,
}

impl Default for AudioStore {
    fn default() -> Self {
        Self::new(0)
    }
}

impl PartialEq for AudioStore {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state
    }
}

impl AudioStore {
    /// Creates a new [`AudioStore`] seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            state: AudioState::new(seed),
            scratch: Box::new(MixScratch::new()),
            tap_ring: Box::new(TapRing::new()),
        }
    }

    /// Read-only access to the deterministic [`AudioState`].
    #[inline]
    pub fn state(&self) -> &AudioState {
        &self.state
    }

    /// Mutable access to the deterministic [`AudioState`].
    #[inline]
    pub fn state_mut(&mut self) -> &mut AudioState {
        &mut self.state
    }

    /// Read-only access to the transient, hash-invisible [`TapRing`] for [`AudioCursor`](crate::AudioCursor).
    #[inline]
    pub fn tap_ring(&self) -> &TapRing {
        &self.tap_ring
    }

    /// Convenience helper registering a clip into the store's [`AudioBank`](crate::AudioBank).
    pub fn register_clip(
        &mut self,
        id: ClipId,
        name: impl Into<String>,
        meta: ClipMeta,
        source: ClipSource,
    ) -> Result<ClipId, Error> {
        self.state.bank.register(id, name, meta, source)
    }

    /// Convenience helper registering a procedural waveform clip.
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
        self.state
            .bank
            .register_procedural(id, name, waveform, freq_hz, duration_s, env, meta)
    }

    /// Convenience helper registering a `48_000` Hz mono PCM clip.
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
        self.state.bank.register_pcm(
            id,
            name,
            sample_rate_hz,
            samples,
            loop_start,
            loop_end,
            meta,
        )
    }

    /// Plays a deterministic [`Cue`] directly on the underlying [`AudioState`].
    pub fn play(&mut self, cue: &Cue) -> Result<Option<VoiceHandle>, Error> {
        self.state.play(cue)
    }

    /// Gracefully stops a live voice handle.
    pub fn stop(&mut self, handle: VoiceHandle) -> bool {
        self.state.stop(handle)
    }

    /// Mixes one 256-sample block using the store's reusable scratch buffer and pushes
    /// the output into the transient tap ring (zero allocations).
    pub(crate) fn mix_one_block_to_tap(&mut self) {
        struct TapSink<'a>(&'a mut TapRing);
        impl AudioSink for TapSink<'_> {
            #[inline]
            fn on_block(
                &mut self,
                block_index: u64,
                interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES],
            ) {
                self.0.push(block_index, interleaved_stereo);
            }
        }
        let mut sink = TapSink(&mut self.tap_ring);
        self.state.mix_block(&mut self.scratch, &mut sink);
    }

    /// Encodes the deterministic [`AudioState`] into canonical `SAUD` v1 bytes.
    /// Transient `scratch` and `tap_ring` are deliberately excluded (hash-invisible).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.state.to_bytes()
    }

    /// Decodes an [`AudioStore`] strictly from canonical `SAUD` v1 bytes (`E-SNAPSHOT` on error).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Ok(Self {
            state: AudioState::from_bytes(bytes)?,
            scratch: Box::new(MixScratch::new()),
            tap_ring: Box::new(TapRing::new()),
        })
    }

    /// Decodes an [`AudioStore`] rejecting payloads larger than `max_bytes` with `E-SNAPSHOT`.
    pub fn from_bytes_with_limit(bytes: &[u8], max_bytes: usize) -> Result<Self, Error> {
        if bytes.len() > max_bytes {
            return Err(Error::snapshot(format!(
                "SAUD payload ({} B) exceeds max_bytes ({max_bytes} B)",
                bytes.len(),
            )));
        }
        Self::from_bytes(bytes)
    }
}

#[inline]
fn emitter_clip_can_loop(bank: &crate::bank::AudioBank, em: &AudioEmitter) -> bool {
    em.looping
        && bank
            .get(ClipId(em.clip_id))
            .is_some_and(|clip| match &clip.source {
                ClipSource::Procedural { .. } => true,
                ClipSource::Pcm {
                    samples,
                    loop_start,
                    loop_end,
                } => *loop_end > *loop_start && (*loop_end as usize) <= samples.len(),
            })
}

#[inline]
fn build_emitter_cue(em: &AudioEmitter, pos: scrim_core::glam::Vec3) -> Cue {
    Cue {
        clip_id: em.clip_id,
        bus: Some(em.bus),
        gain: em.gain,
        pitch: em.pitch,
        pan: em.pan,
        spatial: em.spatial,
        position: pos,
        min_dist_m: em.min_dist_m,
        max_dist_m: em.max_dist_m,
        occlusion: em.occlusion,
        priority: Some(em.priority),
        looping: Some(em.looping),
        ..Cue::default()
    }
}

fn sync_emitters_pass(
    state: &mut AudioState,
    cfg: &AudioConfig,
    listener: Listener,
    validated_emitters: &[(Entity, AudioEmitter, scrim_core::glam::Vec3)],
) -> Result<(), Error> {
    state.set_config(cfg.clone())?;
    state.set_listener(listener)?;

    // Reconcile orphaned emitter bindings (despawned entities or removed AudioEmitter components).
    let live_keys: BTreeSet<(u32, u32)> = validated_emitters
        .iter()
        .map(|(e, _, _)| (e.index, e.generation))
        .collect();
    let existing_keys = state.emitter_keys();
    for (idx, ent_gen) in existing_keys {
        if !live_keys.contains(&(idx, ent_gen)) {
            let ent = Entity {
                index: idx,
                generation: ent_gen,
            };
            if let Some(binding) = state.remove_emitter_voice(ent) {
                state.stop(binding.handle);
            }
        }
    }

    // Sync live AudioEmitter components in canonical Entity order.
    for (ent, em, pos) in validated_emitters {
        let ent = *ent;
        let pos = *pos;
        if !em.enabled || !em.playing {
            if let Some(binding) = state.remove_emitter_voice(ent) {
                state.stop(binding.handle);
            }
            continue;
        }

        let cue = build_emitter_cue(em, pos);

        if let Some(binding) = state.emitter_voice(ent) {
            if binding.clip_id == em.clip_id {
                if state.is_voice_active(binding.handle) {
                    state.update_voice_params(
                        binding.handle,
                        pos,
                        em.gain,
                        em.pitch,
                        em.pan,
                        em.min_dist_m,
                        em.max_dist_m,
                        em.occlusion,
                        em.spatial,
                    )?;
                    continue;
                }
                if !emitter_clip_can_loop(&state.bank, em)
                    || !state.can_resume_cue_with(&cue, cfg, &listener)
                {
                    // Either the voice finished naturally on a non-looping (or non-loopable
                    // PCM) emitter, or a looping emitter's voice was stolen and capacity/cull/
                    // cooldown does not yet allow a non-thrashing resume.
                    continue;
                }
                // Looping emitter lost its voice and can cleanly re-acquire one now.
            } else {
                state.stop(binding.handle);
                state.remove_emitter_voice(ent);
            }
        }

        if let Some(vh) = state.play(&cue)? {
            state.set_emitter_voice(ent, vh, em.clip_id)?;
        }
    }
    Ok(())
}

/// Deterministic fixed-timestep audio system scheduled as `audio::step`.
pub fn step_audio(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    if !dt.is_finite() || dt < 0.0 || dt > crate::types::MAX_STEP_DT_S {
        return Err(audio_err(format!(
            "audio::step received invalid dt={dt} (must be finite and in 0.0..={})",
            crate::types::MAX_STEP_DT_S
        )));
    }

    let cfg = ctx.res::<AudioConfig>()?.clone();
    cfg.validate()?;

    // 1. Collect and sort all AudioListener entities in canonical Entity order BEFORE validating,
    //    so multi-entity error messages are deterministic and validation runs even while paused/disabled.
    let mut raw_listeners: Vec<(Entity, AudioListener)> = {
        let listeners = ctx.read::<AudioListener>()?;
        listeners.iter().map(|(e, l)| (e, l.clone())).collect()
    };
    raw_listeners.sort_unstable_by_key(|(ent, _)| *ent);

    let mut active_listener: Option<Listener> = None;
    {
        let xfs = ctx.read::<Transform>()?;
        for (ent, l) in raw_listeners {
            l.validate(ent)?;
            let Some(xf) = xfs.get(ent) else {
                return Err(audio_err(format!(
                    "entity {}:{} has AudioListener without Transform",
                    ent.index, ent.generation
                )));
            };
            let (pos, forward, up) = validate_audio_transform(ent, xf)?;
            let validated = Listener {
                position: pos,
                forward,
                up,
                gain: l.gain,
            }
            .validated()?;
            if l.enabled && active_listener.is_none() {
                active_listener = Some(validated);
            }
        }
    }

    // 2. Collect and sort all AudioEmitter entities in canonical Entity order BEFORE validating.
    let mut raw_emitters: Vec<(Entity, AudioEmitter)> = {
        let emitters = ctx.read::<AudioEmitter>()?;
        emitters.iter().map(|(e, em)| (e, em.clone())).collect()
    };
    if raw_emitters.len() > crate::mixer::MAX_TRACKED_EMITTERS {
        return Err(audio_err(format!(
            "AudioEmitter count {} exceeds MAX_TRACKED_EMITTERS ({})",
            raw_emitters.len(),
            crate::mixer::MAX_TRACKED_EMITTERS
        )));
    }
    raw_emitters.sort_unstable_by_key(|(ent, _)| *ent);

    let mut validated_emitters: Vec<(Entity, AudioEmitter, scrim_core::glam::Vec3)> =
        Vec::with_capacity(raw_emitters.len());
    {
        let xfs = ctx.read::<Transform>()?;
        for (ent, em) in raw_emitters {
            em.validate(ent)?;
            let Some(xf) = xfs.get(ent) else {
                return Err(audio_err(format!(
                    "entity {}:{} has AudioEmitter without Transform",
                    ent.index, ent.generation
                )));
            };
            let (pos, _, _) = validate_audio_transform(ent, xf)?;
            validated_emitters.push((ent, em, pos));
        }
    }

    // Pause or disabled preservation: validation already ran above; do not advance clock or telemetry.
    if dt == 0.0 || !cfg.enabled {
        return Ok(());
    }

    let listener = active_listener.unwrap_or_default();

    // Fast path: if `next_generation` has headroom for every enabled+playing emitter in this tick,
    // `sync_emitters_pass` can never hit generation exhaustion (zero extra work or cloning).
    // Slow path (within `max_possible_plays` of `u64::MAX`): run an exact non-bank-cloning dry-run
    // with rollback BEFORE advancing `ctx.rng()` or committing any mutation to `AudioStore`.
    let max_possible_plays = validated_emitters
        .iter()
        .filter(|(_, em, _)| em.enabled && em.playing)
        .count() as u64;
    let needs_dry_run = max_possible_plays > 0
        && !ctx
            .opaque::<AudioStore>()?
            .state
            .has_generation_headroom(max_possible_plays);
    if needs_dry_run {
        let dry_res = {
            let mut store = ctx.opaque_mut::<AudioStore>()?;
            let saved = store.state.save_sync_rollback();
            let res = sync_emitters_pass(&mut store.state, &cfg, listener, &validated_emitters);
            store.state.restore_sync_rollback(saved);
            res
        };
        dry_res?;
    }

    let derived_seed = ctx.rng().next_u64() | 1;
    let events = {
        let mut store = ctx.opaque_mut::<AudioStore>()?;
        if store.state.seed == 0
            && store.state.stats.played == 0
            && store.state.stats.blocks_mixed == 0
        {
            store.state.seed = derived_seed;
        }
        sync_emitters_pass(&mut store.state, &cfg, listener, &validated_emitters)?;

        // Accumulate 48 kHz frames and mix full 256-sample blocks ONLY when `mix_in_step` is enabled.
        // When `mix_in_step == false`, the host drives blocks directly via `AudioCursor::mix_block`
        // so `fractional_frames` never drifts unboundedly across long runs.
        if cfg.mix_in_step {
            let added_frames = f64::from(dt) * f64::from(SAMPLE_RATE_HZ);
            store.state.fractional_frames = canon_f64(store.state.fractional_frames + added_frames);
            let block_f = BLOCK_SAMPLES as f64;
            while store.state.fractional_frames >= block_f {
                store.state.fractional_frames = canon_f64(store.state.fractional_frames - block_f);
                store.mix_one_block_to_tap();
            }
        }

        let drained = store.state.drain_events();
        {
            let mut tel = ctx.res_mut::<AudioTelemetry>()?;
            let next_steps = tel.steps.saturating_add(1);
            store.state.fill_telemetry(next_steps, &mut tel);
        }
        drained
    };

    for ev in events {
        ctx.send(ev)?;
    }
    Ok(())
}
