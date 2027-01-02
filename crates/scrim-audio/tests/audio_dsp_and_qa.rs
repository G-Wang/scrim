//! Comprehensive unit, integration, and adversarial test suite for `scrim-audio`.

use scrim_audio::{
    AdsrEnv, AudioBank, AudioBus, AudioConfig, AudioCursor, AudioEmitter, AudioEvent,
    AudioEventKind, AudioListener, AudioQaBudgets, AudioQaRecorder, AudioSink, AudioState,
    AudioStore, AudioTelemetry, BLOCK_SAMPLES, ClipId, ClipMeta, Cue, DropReason, MAX_BANK_CLIPS,
    MixScratch, NullSink, PLUGIN, SAMPLE_RATE_HZ, SAUD_MAGIC, VecSink, VoiceHandle, WavBufSink,
    Waveform, analyze_pcm, bench_mixer, decode_wav_pcm16_le, encode_wav_pcm16_le, spectrogram_json,
};
use scrim_core::glam::{Quat, Vec3};
use scrim_core::{App, Config, Sim, Transform};
use scrim_math::dmath;
use serde_json::json;
use std::thread;

fn sine_pcm(freq_hz: f32, amp: f32, frames: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames);
    for n in 0..frames {
        let phase = (n as f32) * freq_hz / (SAMPLE_RATE_HZ as f32);
        out.push(amp * dmath::sin(phase * core::f32::consts::TAU));
    }
    out
}

fn stereo_from_mono(mono: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(mono.len() * 2);
    for &s in mono {
        out.push(s);
        out.push(s);
    }
    out
}

fn build_audio_sim(seed: u64) -> (App, Sim) {
    let mut app = App::new();
    app.plugin(&PLUGIN);
    let sim = app
        .build(&Config {
            seed,
            ..Config::default()
        })
        .unwrap();
    (app, sim)
}

#[test]
fn bank_validation_waveforms_pcm_and_limits() {
    let mut bank = AudioBank::new();

    // Empty name rejected
    assert_eq!(
        bank.register_procedural(
            ClipId(1),
            "",
            Waveform::Sine,
            440.0,
            0.5,
            AdsrEnv::default(),
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );

    // Unsupported sample rate rejected
    assert_eq!(
        bank.register_pcm(
            ClipId(1),
            "bad_rate",
            44_100,
            vec![0.0; 64],
            0,
            64,
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );

    // Non-finite PCM sample rejected
    assert_eq!(
        bank.register_pcm(
            ClipId(1),
            "nan_pcm",
            SAMPLE_RATE_HZ,
            vec![0.0, f32::NAN, 0.1],
            0,
            3,
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );

    // Out-of-bounds loop range rejected
    assert_eq!(
        bank.register_pcm(
            ClipId(1),
            "bad_loop",
            SAMPLE_RATE_HZ,
            vec![0.0; 16],
            12,
            8,
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );

    // Register valid clip and test duplicate id / duplicate name
    bank.register_procedural(
        ClipId(1),
        "kick",
        Waveform::Sine,
        110.0,
        0.2,
        AdsrEnv::default(),
        ClipMeta::default(),
    )
    .unwrap();
    assert_eq!(
        bank.register_procedural(
            ClipId(1),
            "other",
            Waveform::Square,
            220.0,
            0.2,
            AdsrEnv::default(),
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );
    assert_eq!(
        bank.register_procedural(
            ClipId(2),
            "kick",
            Waveform::Saw,
            220.0,
            0.2,
            AdsrEnv::default(),
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );

    // Verify all 5 waveforms mix cleanly with finite canonical output
    let mut state = AudioState::new(123);
    for (idx, wf) in [
        Waveform::Sine,
        Waveform::Triangle,
        Waveform::Saw,
        Waveform::Square,
        Waveform::Noise,
    ]
    .into_iter()
    .enumerate()
    {
        let cid = (idx + 1) as u32;
        state
            .bank
            .register_procedural(
                ClipId(cid),
                format!("wf_{idx}"),
                wf,
                440.0,
                0.05,
                AdsrEnv {
                    attack_s: 0.005,
                    decay_s: 0.01,
                    sustain: 0.5,
                    release_s: 0.01,
                },
                ClipMeta::default(),
            )
            .unwrap();
        let mut cue = Cue::new(cid);
        cue.gain = 0.12;
        state.play(&cue).unwrap().unwrap();
    }

    let mut scratch = MixScratch::new();
    let mut sink = VecSink::default();
    state.mix_blocks(20, &mut scratch, &mut sink);
    assert_eq!(sink.frames(), 20 * BLOCK_SAMPLES);
    assert!(sink.samples.iter().all(|s| s.is_finite()));
    assert!(
        sink.samples.iter().all(|s| s.to_bits() != 0x8000_0000),
        "output must never contain -0.0"
    );
    assert!(state.stats.peak_abs > 0.05);

    // Enforce MAX_BANK_CLIPS cap
    let mut full = AudioBank::new();
    for i in 0..MAX_BANK_CLIPS as u32 {
        full.register_procedural(
            ClipId(i),
            format!("c{i}"),
            Waveform::Sine,
            440.0,
            0.1,
            AdsrEnv::default(),
            ClipMeta::default(),
        )
        .unwrap();
    }
    assert_eq!(
        full.register_procedural(
            ClipId(MAX_BANK_CLIPS as u32),
            "overflow",
            Waveform::Sine,
            440.0,
            0.1,
            AdsrEnv::default(),
            ClipMeta::default()
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );
}

#[test]
fn pcm_raw_playback_and_looping() {
    let mut state = AudioState::new(7);
    let src = sine_pcm(500.0, 0.5, 512);
    state
        .bank
        .register_pcm(
            ClipId(10),
            "loop_pcm",
            SAMPLE_RATE_HZ,
            src.clone(),
            0,
            512,
            ClipMeta {
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();

    // Non-spatial center pan with 0 fade matches cos(pi/4) * sample exactly
    let mut cue = Cue::new(10);
    cue.fade_in_s = 0.0;
    cue.fade_out_s = 0.0;
    cue.looping = Some(true);
    let vh = state.play(&cue).unwrap().unwrap();

    let mut scratch = MixScratch::new();
    let mut sink = VecSink::default();
    // Mix 4 blocks = 1024 frames = 2 full loop cycles
    state.mix_blocks(4, &mut scratch, &mut sink);
    assert!(state.is_voice_active(vh));
    assert_eq!(sink.frames(), 1024);

    // Second cycle must match first cycle bit-for-bit
    for f in 0..512 {
        assert_eq!(
            sink.samples[f * 2].to_bits(),
            sink.samples[(f + 512) * 2].to_bits()
        );
        assert_eq!(
            sink.samples[f * 2 + 1].to_bits(),
            sink.samples[(f + 512) * 2 + 1].to_bits()
        );
    }
}

#[test]
fn spatial_pan_attenuation_colocated_and_occlusion_lpf() {
    let measure_lr = |pos: Vec3, occlusion: f32, freq_hz: f32| -> (f32, f32, f32) {
        let mut state = AudioState::new(9);
        state
            .bank
            .register_procedural(
                ClipId(1),
                "tone",
                Waveform::Sine,
                freq_hz,
                1.0,
                AdsrEnv {
                    attack_s: 0.005,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.01,
                },
                ClipMeta::default(),
            )
            .unwrap();
        let mut cue = Cue::spatial(1, pos);
        cue.gain = 0.5;
        cue.min_dist_m = 1.0;
        cue.max_dist_m = 50.0;
        cue.occlusion = occlusion;
        state.play(&cue).unwrap().unwrap();

        let mut scratch = MixScratch::new();
        let mut sink = VecSink::default();
        state.mix_blocks(20, &mut scratch, &mut sink);

        let (mut l_sq, mut r_sq) = (0.0f64, 0.0f64);
        for &[l, r] in sink.samples.as_chunks::<2>().0 {
            l_sq += f64::from(l) * f64::from(l);
            r_sq += f64::from(r) * f64::from(r);
        }
        let n = (sink.samples.len() / 2) as f64;
        (
            (l_sq / n).sqrt() as f32,
            (r_sq / n).sqrt() as f32,
            state.qa.band_ratios()[2],
        )
    };

    // Listener faces -Z, up +Y => right is +X.
    let (ll, lr, _) = measure_lr(Vec3::new(-5.0, 0.0, 0.0), 0.0, 1000.0);
    assert!(ll > 0.05 && lr < 1e-5, "hard left expected: L={ll} R={lr}");

    let (rl, rr, _) = measure_lr(Vec3::new(5.0, 0.0, 0.0), 0.0, 1000.0);
    assert!(rr > 0.05 && rl < 1e-5, "hard right expected: L={rl} R={rr}");

    let (cl, cr, _) = measure_lr(Vec3::new(0.0, 0.0, -5.0), 0.0, 1000.0);
    assert!(
        (cl - cr).abs() < 1e-5,
        "center should balance L={cl} R={cr}"
    );
    // Constant-power law: center L^2 + R^2 ≈ hard-right R^2 at equal distance 5m
    let p_center = cl * cl + cr * cr;
    let p_right = rl * rl + rr * rr;
    assert!(
        (p_center - p_right).abs() < 1e-4,
        "constant power mismatch: center={p_center} right={p_right}"
    );

    // Distance attenuation decreases monotonically
    let (near_l, _, _) = measure_lr(Vec3::new(0.0, 0.0, -2.0), 0.0, 1000.0);
    let (far_l, _, _) = measure_lr(Vec3::new(0.0, 0.0, -20.0), 0.0, 1000.0);
    assert!(
        near_l > far_l * 4.0,
        "near={near_l} should exceed far={far_l}"
    );

    // Co-located emitter (dist == 0) must be centered and finite (zero div-by-0)
    let (zl, zr, _) = measure_lr(Vec3::ZERO, 0.0, 1000.0);
    assert!(zl.is_finite() && zr.is_finite() && (zl - zr).abs() < 1e-5 && zl > 0.1);

    // Occlusion low-pass attenuates high-frequency tone strongly
    let (open_l, _, open_hi) = measure_lr(Vec3::new(0.0, 0.0, -2.0), 0.0, 6_000.0);
    let (occ_l, _, occ_hi) = measure_lr(Vec3::new(0.0, 0.0, -2.0), 0.95, 6_000.0);
    assert!(
        occ_l < open_l * 0.25,
        "occluded 6 kHz tone should attenuate strongly: open={open_l} occ={occ_l}"
    );
    assert!(open_hi > 0.8 && occ_hi <= open_hi);
}

#[test]
fn voice_governance_and_click_free_stealing() {
    let mut state = AudioState::new(42);
    state.config.max_voices = 4;
    state.config.sfx_max_voices = 4;
    state.config.max_starts_per_block = 4;

    // Clip 1: cooldown 0.1s, cull_range 20m, max_instances 4
    state
        .bank
        .register_procedural(
            ClipId(1),
            "cd_clip",
            Waveform::Sine,
            440.0,
            2.0,
            AdsrEnv {
                attack_s: 0.005,
                decay_s: 0.0,
                sustain: 1.0,
                release_s: 0.01,
            },
            ClipMeta {
                cooldown_s: 0.1,
                cull_range_m: 20.0,
                max_instances: 4,
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();

    // Clip 2: no cooldown, max_instances 2
    state
        .bank
        .register_procedural(
            ClipId(2),
            "steal_clip",
            Waveform::Sine,
            330.0,
            2.0,
            AdsrEnv {
                attack_s: 0.005,
                decay_s: 0.0,
                sustain: 1.0,
                release_s: 0.01,
            },
            ClipMeta {
                cooldown_s: 0.0,
                cull_range_m: 100.0,
                max_instances: 4,
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();

    // 1. NonFiniteCue drop
    let mut bad_cue = Cue::new(1);
    bad_cue.gain = f32::NAN;
    assert!(state.play(&bad_cue).unwrap().is_none());
    assert_eq!(
        state.stats.drops_by_reason[DropReason::NonFiniteCue.index()],
        1
    );

    // 2. UnknownClip drop
    assert!(state.play(&Cue::new(999)).unwrap().is_none());
    assert_eq!(
        state.stats.drops_by_reason[DropReason::UnknownClip.index()],
        1
    );

    // 3. CulledRange drop
    let far = Cue::spatial(1, Vec3::new(30.0, 0.0, 0.0));
    assert!(state.play(&far).unwrap().is_none());
    assert_eq!(
        state.stats.drops_by_reason[DropReason::CulledRange.index()],
        1
    );

    // 4. Cooldown drop
    let mut c1 = Cue::new(1);
    c1.gain = 0.15;
    c1.priority = Some(200);
    assert!(state.play(&c1).unwrap().is_some());
    assert!(state.play(&c1).unwrap().is_none());
    assert_eq!(state.stats.drops_by_reason[DropReason::Cooldown.index()], 1);

    // Fill remaining 3 slots with priority 100 voices (total 4/4 active)
    let mut c2 = Cue::new(2);
    c2.gain = 0.15;
    c2.priority = Some(100);
    for _ in 0..3 {
        assert!(state.play(&c2).unwrap().is_some());
    }
    assert_eq!(state.active_voice_count(), 4);

    // 5. StartBudget drop (5th start in same block)
    assert!(state.play(&c2).unwrap().is_none());
    assert_eq!(
        state.stats.drops_by_reason[DropReason::StartBudget.index()],
        1
    );

    // Advance 4 blocks so voices are at full steady amplitude before stealing
    let mut scratch = MixScratch::new();
    let mut recorder = AudioQaRecorder::default();
    state.mix_blocks(4, &mut scratch, &mut recorder);

    // 6. Lower-priority cue (50 < 100) CANNOT steal -> BusOrVoiceCap drop
    let mut low_prio = Cue::new(2);
    low_prio.gain = 0.15;
    low_prio.priority = Some(50);
    assert!(state.play(&low_prio).unwrap().is_none());
    assert_eq!(
        state.stats.drops_by_reason[DropReason::BusOrVoiceCap.index()],
        1
    );

    // 7. Higher-priority cue (150) steals a priority-100 voice with ZERO clicks via 5 ms declick tail
    for round in 0..8u32 {
        let mut hi = Cue::new(2);
        hi.gain = 0.15;
        hi.pitch = 0.8 + 0.05 * (round as f32);
        hi.priority = Some(150);
        assert!(state.play(&hi).unwrap().is_some());
        state.mix_blocks(3, &mut scratch, &mut recorder);
    }

    assert_eq!(state.stats.stolen, 8);
    let report = recorder.finish(&AudioQaBudgets::default()).unwrap();
    assert_eq!(
        report.click_count, 0,
        "voice stealing with 5 ms declick tails must produce zero clicks (max_step={})",
        report.max_step
    );
    assert!(
        report.passed(),
        "expected clean QA report: {:?}",
        report.warnings
    );
}

#[test]
fn hash_invisibility_and_multithread_isolation() {
    let setup = |seed: u64| -> (App, Sim) {
        let (app, mut sim) = build_audio_sim(seed);
        {
            let mut store = sim.world.opaque_mut::<AudioStore>();
            store
                .register_procedural(
                    ClipId(1),
                    "pad",
                    Waveform::Sine,
                    440.0,
                    2.0,
                    AdsrEnv::default(),
                    ClipMeta {
                        looping: true,
                        ..ClipMeta::default()
                    },
                )
                .unwrap();
        }
        let listener = sim.world.spawn();
        sim.world.insert(listener, Transform::default());
        sim.world.insert(listener, AudioListener::default());

        let emitter = sim.world.spawn();
        sim.world.insert(
            emitter,
            Transform {
                translation: Vec3::new(2.0, 0.0, -3.0),
                ..Transform::default()
            },
        );
        sim.world.insert(
            emitter,
            AudioEmitter {
                clip_id: 1,
                playing: true,
                looping: true,
                gain: 0.4,
                ..AudioEmitter::default()
            },
        );
        (app, sim)
    };

    // Observed via AudioCursor + WavBufSink vs completely unobserved
    let (_app_a, mut sim_a) = setup(777);
    let (_app_b, mut sim_b) = setup(777);
    let mut cursor = AudioCursor::new();
    let mut wav = WavBufSink::new();

    for _ in 0..30 {
        sim_a.step().unwrap();
        let d = cursor.drain_sim(&sim_a, &mut wav).unwrap();
        assert_eq!(d.blocks_missed, 0);

        sim_b.step().unwrap();
        assert_eq!(
            sim_a.hash().unwrap(),
            sim_b.hash().unwrap(),
            "observing audio via AudioCursor must NEVER perturb Sim::hash()"
        );
    }
    let wav_bytes = wav.into_wav_pcm16_le().unwrap();
    assert!(wav_bytes.len() > 44);

    // Multi-thread isolation: 4 concurrent sims with zero thread_local! state
    let handles: Vec<_> = (0..4u64)
        .map(|tid| {
            thread::spawn(move || {
                let (_, mut sim) = setup(1000 + tid);
                let mut cur = AudioCursor::new();
                let mut sink = WavBufSink::new();
                for _ in 0..20 {
                    sim.step().unwrap();
                    cur.drain_sim(&sim, &mut sink).unwrap();
                }
                (sim.hash().unwrap(), sink.into_wav_pcm16_le().unwrap())
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

    // Re-run sequentially and assert exact match for every thread's seed
    for (tid, (h_par, wav_par)) in results.into_iter().enumerate() {
        let (_, mut sim) = setup(1000 + tid as u64);
        let mut cur = AudioCursor::new();
        let mut sink = WavBufSink::new();
        for _ in 0..20 {
            sim.step().unwrap();
            cur.drain_sim(&sim, &mut sink).unwrap();
        }
        assert_eq!(sim.hash().unwrap(), h_par);
        assert_eq!(sink.into_wav_pcm16_le().unwrap(), wav_par);
    }
}

#[test]
fn mid_voice_snapshot_restore_continues_bit_exact_hash_and_wav() {
    let (_app, mut sim_a) = build_audio_sim(2026);
    {
        let mut store = sim_a.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "noise_amb",
                Waveform::Noise,
                440.0,
                3.0,
                AdsrEnv::default(),
                ClipMeta {
                    bus: AudioBus::Ambience,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_pcm(
                ClipId(2),
                "pcm_loop",
                SAMPLE_RATE_HZ,
                sine_pcm(440.0, 0.35, 1024),
                0,
                1024,
                ClipMeta {
                    bus: AudioBus::Music,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        let mut c1 = Cue::new(1);
        c1.gain = 0.08;
        c1.looping = Some(true);
        store.play(&c1).unwrap().unwrap();

        let mut c2 = Cue::spatial(2, Vec3::new(-3.0, 0.0, -4.0));
        c2.gain = 0.4;
        c2.occlusion = 0.3;
        c2.looping = Some(true);
        store.play(&c2).unwrap().unwrap();
    }

    // Step 15 ticks so voices, Noise RNG, occlusion LPF, K-weighting filters, and LUFS ring are mid-flight.
    sim_a.steps(15).unwrap();
    let snap = sim_a.try_snapshot().unwrap();
    let hash_at_15 = sim_a.hash().unwrap();

    // Restore into a fresh Sim
    let (_, mut sim_b) = build_audio_sim(9999);
    sim_b.restore(&snap).unwrap();
    assert_eq!(sim_b.hash().unwrap(), hash_at_15);

    // Sync cursors at tick 15 and step both 30 more ticks
    let mut cur_a = AudioCursor::new();
    cur_a.sync_to_ring(sim_a.world.opaque::<AudioStore>().tap_ring());
    let mut cur_b = AudioCursor::new();
    cur_b.sync_to_ring(sim_b.world.opaque::<AudioStore>().tap_ring());

    let mut wav_a = WavBufSink::new();
    let mut wav_b = WavBufSink::new();
    for _ in 0..30 {
        sim_a.step().unwrap();
        sim_b.step().unwrap();
        cur_a.drain_sim(&sim_a, &mut wav_a).unwrap();
        cur_b.drain_sim(&sim_b, &mut wav_b).unwrap();
        assert_eq!(sim_a.hash().unwrap(), sim_b.hash().unwrap());
    }

    let bytes_a = wav_a.into_wav_pcm16_le().unwrap();
    let bytes_b = wav_b.into_wav_pcm16_le().unwrap();
    assert!(bytes_a.len() > 44);
    assert_eq!(
        bytes_a, bytes_b,
        "post-restore WAV bytes must be bit-for-bit identical"
    );
    assert_eq!(
        *sim_a.world.resource::<AudioTelemetry>(),
        *sim_b.world.resource::<AudioTelemetry>()
    );
}

#[test]
fn saud_codec_rejects_forged_truncated_unsorted_neg_zero_and_dos() {
    let mut state = AudioState::new(11);
    state
        .bank
        .register_procedural(
            ClipId(1),
            "a",
            Waveform::Sine,
            440.0,
            1.0,
            AdsrEnv::default(),
            ClipMeta::default(),
        )
        .unwrap();
    state.play(&Cue::new(1)).unwrap().unwrap();
    let mut scratch = MixScratch::new();
    state.mix_block(&mut scratch, &mut NullSink);

    let valid = state.to_bytes();
    assert_eq!(AudioState::from_bytes(&valid).unwrap(), state);

    // 1. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        AudioState::from_bytes(&bad_magic).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 2. Bad version
    let mut bad_ver = valid.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_ver).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 3. Trailing bytes
    let mut trailing = valid.clone();
    trailing.push(0);
    assert_eq!(
        AudioState::from_bytes(&trailing).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 4. Truncated at various offsets
    for cut in [0, 3, 8, 24, 64, valid.len() - 1] {
        assert_eq!(
            AudioState::from_bytes(&valid[..cut]).unwrap_err().code,
            "E-SNAPSHOT"
        );
    }

    // 5. Non-canonical -0.0 in f64 fractional_frames (offset 16..24)
    let mut neg_zero_f64 = valid.clone();
    neg_zero_f64[16..24].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&neg_zero_f64).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 6. NaN in f64 fractional_frames
    let mut nan_f64 = valid.clone();
    nan_f64[16..24].copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&nan_f64).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 7. Non-canonical -0.0 in f32 config.master_gain (offset 38..42)
    // Header: magic(4) + ver(4) + seed(8) + frac_frames(8) + next_gen(8) + starts(4) + enabled(1) + mix_in_step(1) = 38
    let mut neg_zero_f32 = valid.clone();
    neg_zero_f32[38..42].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&neg_zero_f32).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 8. DoS header with forged huge clip_count does not OOM
    let mut dos = Vec::new();
    dos.extend_from_slice(&SAUD_MAGIC);
    dos.extend_from_slice(&1u32.to_le_bytes());
    dos.extend_from_slice(&vec![0xffu8; 256]);
    assert_eq!(AudioState::from_bytes(&dos).unwrap_err().code, "E-SNAPSHOT");
}

#[test]
fn wav_codec_signal_qa_detectors_lufs_bands_spectrogram_and_bench() {
    // 1. Clean 1 kHz stereo sine (0.5 amp, 1.0 s)
    let s1k = stereo_from_mono(&sine_pcm(1_000.0, 0.5, SAMPLE_RATE_HZ as usize));
    let wav = encode_wav_pcm16_le(&s1k).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + (SAMPLE_RATE_HZ as usize) * 4);
    let decoded = decode_wav_pcm16_le(&wav).unwrap();
    assert_eq!(decoded.len(), s1k.len());
    for (a, b) in s1k.iter().zip(decoded.iter()) {
        assert!((a - b).abs() < 1e-4);
    }

    // Corrupt WAV headers rejected
    let mut bad_wav = wav.clone();
    bad_wav[24..28].copy_from_slice(&44_100u32.to_le_bytes());
    assert_eq!(decode_wav_pcm16_le(&bad_wav).unwrap_err().code, "E-AUDIO");
    assert_eq!(
        encode_wav_pcm16_le(&[0.0, 0.0, 0.0]).unwrap_err().code,
        "E-AUDIO"
    );
    assert_eq!(
        encode_wav_pcm16_le(&[0.0, f32::NAN]).unwrap_err().code,
        "E-AUDIO"
    );

    // Signal QA on clean 1 kHz sine: passes, mid-band dominant, calibrated LUFS
    let budgets = AudioQaBudgets {
        lufs_min: Some(-12.0),
        lufs_max: Some(-4.0),
        ..AudioQaBudgets::default()
    };
    let rep_mid = analyze_pcm(&s1k, &budgets).unwrap();
    assert!(
        rep_mid.passed(),
        "clean 1kHz sine failed QA: {:?}",
        rep_mid.warnings
    );
    assert!(
        rep_mid.band_mid > 0.85,
        "expected mid-band dominant: {}",
        rep_mid.band_mid
    );
    assert!(rep_mid.integrated_lufs.is_some());
    assert_eq!(rep_mid.click_count, 0);
    assert!(rep_mid.max_abs_dc < 1e-3);

    // Low 100 Hz sine -> band_low dominant; High 8 kHz sine -> band_high dominant
    let s100 = stereo_from_mono(&sine_pcm(100.0, 0.5, SAMPLE_RATE_HZ as usize / 2));
    let rep_low = analyze_pcm(&s100, &AudioQaBudgets::default()).unwrap();
    assert!(
        rep_low.band_low > 0.85,
        "expected low-band dominant: {}",
        rep_low.band_low
    );

    let s8k = stereo_from_mono(&sine_pcm(8_000.0, 0.5, SAMPLE_RATE_HZ as usize / 2));
    let rep_hi = analyze_pcm(&s8k, &AudioQaBudgets::default()).unwrap();
    assert!(
        rep_hi.band_high > 0.85,
        "expected high-band dominant: {}",
        rep_hi.band_high
    );

    // Fault injection: clip, click, DC, silence, out-of-range LUFS
    let clipped = stereo_from_mono(&sine_pcm(440.0, 1.3, 2048));
    let rep_clip = analyze_pcm(&clipped, &AudioQaBudgets::default()).unwrap();
    assert!(rep_clip.warnings.iter().any(|w| w.code == "W-AUDIO-CLIP"));

    let mut click_buf = vec![0.0f32; 2048];
    for s in click_buf.iter_mut().skip(1024) {
        *s = 0.6;
    }
    let rep_click = analyze_pcm(&click_buf, &AudioQaBudgets::default()).unwrap();
    assert!(rep_click.warnings.iter().any(|w| w.code == "W-AUDIO-CLICK"));
    assert!(rep_click.warnings.iter().any(|w| w.code == "W-AUDIO-DC"));

    let silent = vec![0.0f32; 2048];
    let rep_sil = analyze_pcm(&silent, &AudioQaBudgets::default()).unwrap();
    assert!(rep_sil.warnings.iter().any(|w| w.code == "W-AUDIO-SILENT"));

    // Spectrogram peaks at 1_000 Hz band (index 6 in SPECTROGRAM_BANDS_HZ)
    let spec = spectrogram_json(&s1k[..8192], 1024, 1024).unwrap();
    let bands = spec["windows"][0]["bands_dbfs"].as_array().unwrap();
    let peak_idx = bands
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.as_f64().unwrap().total_cmp(&b.as_f64().unwrap()))
        .unwrap()
        .0;
    assert_eq!(peak_idx, 6, "1 kHz sine should peak at 1000 Hz band");

    // Deterministic bench_mixer
    let b1 = bench_mixer(16, 32, 42).unwrap();
    let b2 = bench_mixer(16, 32, 42).unwrap();
    assert_eq!(b1, b2);
    assert_eq!(b1.active_voices_end, 16);
    assert!(b1.peak_abs > 0.0);
    assert_eq!(bench_mixer(0, 10, 1).unwrap_err().code, "E-AUDIO");
}

#[test]
fn ecs_validation_pause_orphans_and_non_vacuous_assertions() {
    // 1. All 6 assertions FAIL vacuously at tick 0 and reject unknown params
    let (app, sim0) = build_audio_sim(1);
    for name in [
        "audio::no_clip",
        "audio::audible",
        "audio::no_dc",
        "audio::no_clicks",
        "audio::no_drops",
        "audio::lufs_range",
    ] {
        let a = app.assertion(name).expect("registered assertion");
        let res = (a.f)(&sim0, &json!({})).unwrap();
        assert_eq!(
            res["pass"],
            json!(false),
            "{name} must fail vacuously at tick 0"
        );
        assert_eq!(
            (a.f)(&sim0, &json!({"bogus": 1})).unwrap_err().code,
            "E-PATH",
            "{name} must reject unknown params"
        );
    }

    // 2. Missing Transform on AudioEmitter fails even when paused (dt == 0.0)
    let (_, mut sim_bad) = build_audio_sim(2);
    let bad_ent = sim_bad.world.spawn();
    sim_bad.world.insert(bad_ent, AudioEmitter::default());
    sim_bad.set("time.paused", &json!(true)).unwrap();
    assert_eq!(sim_bad.step().unwrap_err().code, "E-AUDIO");

    // 3. Non-unit Transform scale fails even when audio_config.enabled == false
    let (_, mut sim_scale) = build_audio_sim(3);
    let sc_ent = sim_scale.world.spawn();
    sim_scale.world.insert(
        sc_ent,
        Transform {
            scale: Vec3::splat(2.0),
            ..Transform::default()
        },
    );
    sim_scale.world.insert(sc_ent, AudioListener::default());
    sim_scale
        .set("audio_config.enabled", &json!(false))
        .unwrap();
    assert_eq!(sim_scale.step().unwrap_err().code, "E-AUDIO");

    // 4. Clean ECS playback passes all 6 assertions (including LUFS over >= 0.5 s = 35 ticks @ 60 Hz)
    let (app, mut sim) = build_audio_sim(101);
    {
        let mut store = sim.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "hum",
                Waveform::Sine,
                440.0,
                2.0,
                AdsrEnv {
                    attack_s: 0.01,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.02,
                },
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let listener = sim.world.spawn();
    sim.world.insert(listener, Transform::default());
    sim.world.insert(listener, AudioListener::default());

    let emitter = sim.world.spawn();
    sim.world.insert(
        emitter,
        Transform {
            translation: Vec3::new(0.0, 0.0, -1.5),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    );
    sim.world.insert(
        emitter,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            looping: true,
            gain: 0.45,
            ..AudioEmitter::default()
        },
    );

    // Pause check: stepping while paused does NOT advance sample_clock or steps
    sim.set("time.paused", &json!(true)).unwrap();
    sim.steps(5).unwrap();
    assert_eq!(sim.world.resource::<AudioTelemetry>().steps, 0);
    assert_eq!(sim.world.resource::<AudioTelemetry>().sample_clock, 0);

    // Resume and run 65 ticks (~0.54 s at default 120 Hz > 400 ms BS.1770-4 gating window)
    sim.set("time.paused", &json!(false)).unwrap();
    sim.steps(65).unwrap();

    for (name, params) in [
        ("audio::no_clip", json!({})),
        ("audio::audible", json!({"min_rms_dbfs": -30.0})),
        ("audio::no_dc", json!({})),
        ("audio::no_clicks", json!({})),
        ("audio::no_drops", json!({})),
        (
            "audio::lufs_range",
            json!({"min_lufs": -25.0, "max_lufs": -5.0}),
        ),
    ] {
        let a = app.assertion(name).unwrap();
        let res = (a.f)(&sim, &params).unwrap();
        assert_eq!(res["pass"], json!(true), "{name} failed: {res}");
    }

    // 5. Despawning emitter entity reconciles and stops its active voice cleanly
    assert_eq!(sim.world.resource::<AudioTelemetry>().active_voices, 1);
    assert!(sim.world.despawn(emitter));
    let mut ev_cursor = 0u64;
    let mut saw_stopped = false;
    for _ in 0..5 {
        sim.step().unwrap();
        let evs = sim.world.events::<AudioEvent>();
        if evs
            .read_from(&mut ev_cursor)
            .into_iter()
            .any(|e| e.kind == AudioEventKind::Stopped)
        {
            saw_stopped = true;
        }
    }
    assert_eq!(sim.world.resource::<AudioTelemetry>().active_voices, 0);
    assert!(
        saw_stopped,
        "expected AudioEventKind::Stopped after despawning emitter"
    );

    // 6. Clipping fault causes audio::no_clip to FAIL
    let (app_clip, mut sim_clip) = build_audio_sim(202);
    {
        let mut store = sim_clip.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "loud",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta::default(),
            )
            .unwrap();
        let mut c = Cue::new(1);
        c.gain = 3.0;
        store.play(&c).unwrap().unwrap();
    }
    sim_clip.steps(10).unwrap();
    let res = (app_clip.assertion("audio::no_clip").unwrap().f)(&sim_clip, &json!({})).unwrap();
    assert_eq!(
        res["pass"],
        json!(false),
        "clipped mix must fail audio::no_clip"
    );
}

#[test]
fn mix_in_step_false_long_run_snapshot_and_dt_cap() {
    let (_, mut sim) = build_audio_sim(303);
    sim.set("audio_config.mix_in_step", &json!(false)).unwrap();
    // Run 3,000 ticks (at 120 Hz = 25 s = 1,200,000 frames > old 1_000_000 snapshot limit).
    sim.steps(3_000).unwrap();
    assert_eq!(
        sim.world.opaque::<AudioStore>().state().fractional_frames,
        0.0,
        "mix_in_step == false must not drift fractional_frames"
    );
    assert_eq!(sim.world.resource::<AudioTelemetry>().blocks_mixed, 0);
    let snap = sim.try_snapshot().unwrap();
    let (_, mut restored) = build_audio_sim(999);
    restored.restore(&snap).unwrap();
    assert_eq!(sim.hash().unwrap(), restored.hash().unwrap());

    // Huge dt (> MAX_STEP_DT_S = 10.0s) via tick_hz=10 + time.scale=200 -> dt = 20.0s must fail with E-AUDIO.
    let mut app_dt = App::new();
    app_dt.tick_hz = 10;
    app_dt.plugin(&PLUGIN);
    let mut sim_dt = app_dt
        .build(&Config {
            seed: 304,
            ..Config::default()
        })
        .unwrap();
    sim_dt.set("time.scale", &json!(200.0)).unwrap();
    assert_eq!(sim_dt.step().unwrap_err().code, "E-AUDIO");
}

#[test]
fn atomic_play_governance_caps_mute_and_per_bus_stealing() {
    let mut state = AudioState::new(404);
    state.config.max_voices = 3;
    state.config.sfx_max_voices = 2;
    state.config.music_max_voices = 1;
    state.config.max_starts_per_block = 16;

    // Clip 1: Sfx, max_instances = 1
    state
        .bank
        .register_procedural(
            ClipId(1),
            "sfx_one",
            Waveform::Sine,
            440.0,
            2.0,
            AdsrEnv::default(),
            ClipMeta {
                bus: AudioBus::Sfx,
                max_instances: 1,
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();
    // Clip 2: Sfx, max_instances = 4
    state
        .bank
        .register_procedural(
            ClipId(2),
            "sfx_many",
            Waveform::Sine,
            660.0,
            2.0,
            AdsrEnv::default(),
            ClipMeta {
                bus: AudioBus::Sfx,
                max_instances: 4,
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();
    // Clip 3: Music, max_instances = 2
    state
        .bank
        .register_procedural(
            ClipId(3),
            "music_pad",
            Waveform::Sine,
            220.0,
            2.0,
            AdsrEnv::default(),
            ClipMeta {
                bus: AudioBus::Music,
                max_instances: 2,
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();

    // Explicit ClipCap drop while bus & global still have free slots:
    let mut c1_hi = Cue::new(1);
    c1_hi.priority = Some(200);
    c1_hi.gain = 0.2;
    let vh1 = state.play(&c1_hi).unwrap().unwrap();

    let mut c1_lo = Cue::new(1);
    c1_lo.priority = Some(100);
    assert!(state.play(&c1_lo).unwrap().is_none());
    assert_eq!(state.stats.drops_by_reason[DropReason::ClipCap.index()], 1);
    assert!(state.is_voice_active(vh1));
    assert_eq!(state.stats.stolen, 0);

    // Fill Sfx bus (2/2) with high-prio Clip 2, and Music bus (1/1) with low-prio Clip 3.
    let mut c2_hi = Cue::new(2);
    c2_hi.priority = Some(220);
    c2_hi.gain = 0.2;
    let vh2 = state.play(&c2_hi).unwrap().unwrap();

    let mut c3_lo = Cue::new(3);
    c3_lo.priority = Some(50);
    c3_lo.gain = 0.2;
    let vh3 = state.play(&c3_lo).unwrap().unwrap();
    assert_eq!(state.stats.active_voices, 3);

    // Counterexample A: Clip 1 (Sfx, prio 150) cannot steal Clip 1 (prio 200) or Clip 2 (prio 220).
    // Even though Music has prio 50, Sfx bus is full so Music MUST NOT be stolen!
    let mut c1_mid = Cue::new(1);
    c1_mid.priority = Some(150);
    assert!(state.play(&c1_mid).unwrap().is_none());
    assert!(state.is_voice_active(vh1));
    assert!(state.is_voice_active(vh2));
    assert!(state.is_voice_active(vh3));
    assert_eq!(state.stats.stolen, 0);
    assert_eq!(state.stats.active_voices, 3);

    // Per-bus stealing: high-prio Music cue steals ONLY Music voice vh3 (never touches Sfx vh1/vh2).
    let mut c3_hi = Cue::new(3);
    c3_hi.priority = Some(180);
    c3_hi.gain = 0.25;
    let vh3_new = state.play(&c3_hi).unwrap().unwrap();
    assert!(!state.is_voice_active(vh3));
    assert!(state.is_voice_active(vh3_new));
    assert!(state.is_voice_active(vh1));
    assert!(state.is_voice_active(vh2));
    assert_eq!(state.stats.stolen, 1);

    // Counterexample C: lowered max_voices below current active count drops cleanly without pre-steal.
    state.config.max_voices = 1;
    let mut c2_max = Cue::new(2);
    c2_max.priority = Some(255);
    assert!(state.play(&c2_max).unwrap().is_none());
    assert_eq!(state.stats.stolen, 1);
    assert_eq!(state.stats.active_voices, 3);

    // Mute mask: mute Sfx -> only Music remains; mute Master -> exact silence!
    state.config.max_voices = 8;
    state.config.mute_mask = AudioBus::Sfx.mute_bit();
    let mut scratch = MixScratch::new();
    let mut sink_music = VecSink::default();
    state.mix_blocks(2, &mut scratch, &mut sink_music);
    assert!(sink_music.samples.iter().any(|s| s.abs() > 1e-4));

    state.config.mute_mask = AudioBus::Master.mute_bit();
    let mut sink_muted = VecSink::default();
    state.mix_blocks(2, &mut scratch, &mut sink_muted);
    assert!(
        sink_muted.samples.iter().all(|&s| s == 0.0),
        "muted Master bus must output exact zeros"
    );
}

#[test]
fn saud_codec_adversarial_invariants_amplitude_and_utf8_detail() {
    use scrim_audio::{AudioConfig, Listener, MAX_PCM_AMPLITUDE, validate_stereo_pcm};

    // 1. Amplitude > MAX_PCM_AMPLITUDE rejected in bank & stereo PCM validator
    let mut bank = AudioBank::new();
    assert_eq!(
        bank.register_pcm(
            ClipId(1),
            "too_loud",
            SAMPLE_RATE_HZ,
            vec![MAX_PCM_AMPLITUDE + 1.0; 16],
            0,
            16,
            ClipMeta::default(),
        )
        .unwrap_err()
        .code,
        "E-AUDIO"
    );
    assert_eq!(
        validate_stereo_pcm(&[f32::MAX, 0.0]).unwrap_err().code,
        "E-AUDIO"
    );
    assert_eq!(
        encode_wav_pcm16_le(&[17.0, 0.0]).unwrap_err().code,
        "E-AUDIO"
    );

    // 2. Multi-byte UTF-8 event detail > 256 bytes truncates on char boundary and roundtrips cleanly
    let mut utf8_state = AudioState::new(505);
    let mut bad_cue = Cue::new(999);
    bad_cue.gain = f32::NAN;
    utf8_state.play(&bad_cue).unwrap();
    // Manually test a valid roundtrip with pending events & AudioStore::from_bytes_with_limit
    let snap_utf8 = utf8_state.to_bytes();
    assert_eq!(AudioState::from_bytes(&snap_utf8).unwrap(), utf8_state);
    assert_eq!(
        AudioStore::from_bytes_with_limit(&snap_utf8, 8)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 3. Build a rich state with 2 clips (1 procedural, 1 PCM), 2 active voices, 1 declick tail,
    //    1 cooldown, and 1 emitter binding, then corrupt individual fields at known offsets.
    let mut st = AudioState::new(506);
    st.config.max_voices = 2;
    st.config.sfx_max_voices = 2;
    st.bank
        .register_procedural(
            ClipId(1),
            "proc",
            Waveform::Sine,
            440.0,
            1.0,
            AdsrEnv {
                attack_s: 0.01,
                decay_s: 0.01,
                sustain: 0.8,
                release_s: 0.02,
            },
            ClipMeta {
                cooldown_s: 0.1,
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();
    st.bank
        .register_pcm(
            ClipId(2),
            "pcm",
            SAMPLE_RATE_HZ,
            vec![0.25; 64],
            0,
            64,
            ClipMeta {
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();
    let mut c1 = Cue::new(1);
    c1.priority = Some(100);
    c1.gain = 0.3;
    st.play(&c1).unwrap().unwrap();
    let mut c2 = Cue::new(2);
    c2.priority = Some(50);
    c2.gain = 0.3;
    st.play(&c2).unwrap().unwrap();
    let mut scratch = MixScratch::new();
    st.mix_block(&mut scratch, &mut NullSink);
    // Steal voice 2 so a live DeclickTail exists too
    let mut c2_hi = Cue::new(2);
    c2_hi.priority = Some(200);
    c2_hi.gain = 0.3;
    st.play(&c2_hi).unwrap().unwrap();

    let valid = st.to_bytes();
    assert_eq!(AudioState::from_bytes(&valid).unwrap(), st);

    // Offset layout check:
    // 0..4 magic, 4..8 ver, 8..16 seed, 16..24 frac_frames, 24..32 next_generation, 32..36 starts
    // next_generation == 0 rejected
    let mut bad_gen = valid.clone();
    bad_gen[24..32].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_gen).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Config starts at 36: 2 bools (2) + 5 f32 (20) + 6 u32 (24) + 1 u8 (1) = 47 bytes -> Listener at 83
    // Listener: pos(12) + forward(12) + up(12) + gain(4) = 40 bytes -> forward at 95..107
    // Non-unit forward (2.0, 0, 0) rejected (P2 #24)
    let mut bad_listener = valid.clone();
    bad_listener[95..99].copy_from_slice(&2.0f32.to_bits().to_le_bytes());
    bad_listener[99..103].copy_from_slice(&0.0f32.to_bits().to_le_bytes());
    bad_listener[103..107].copy_from_slice(&0.0f32.to_bits().to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_listener).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Stats starts at 83 + 40 = 123:
    // played(8)@123, active_voices(4)@131, active_by_bus(20)@135, stolen(8)@155, dropped(8)@163,
    // drops_by_reason(64)@171, clipped(8)@235, over(8)@243, peak_abs(4)@251, blocks(8)@255, clock(8)@263
    // 1) dropped != sum(drops_by_reason)
    let mut bad_drops = valid.clone();
    bad_drops[163..171].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_drops).unwrap_err().code,
        "E-SNAPSHOT"
    );
    // 2) drops_by_reason[None] != 0 (matching dropped=1)
    let mut bad_none_drop = valid.clone();
    bad_none_drop[163..171].copy_from_slice(&1u64.to_le_bytes());
    bad_none_drop[171..179].copy_from_slice(&1u64.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_none_drop).unwrap_err().code,
        "E-SNAPSHOT"
    );
    // 3) over_samples > clipped_samples
    let mut bad_over = valid.clone();
    bad_over[243..251].copy_from_slice(&99u64.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_over).unwrap_err().code,
        "E-SNAPSHOT"
    );
    // 4) stats.peak_abs = f32::MAX (P0 #4)
    let mut bad_peak = valid.clone();
    bad_peak[251..255].copy_from_slice(&f32::MAX.to_bits().to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_peak).unwrap_err().code,
        "E-SNAPSHOT"
    );
    // 5) sample_clock != blocks_mixed * BLOCK_SAMPLES
    let mut bad_clock = valid.clone();
    bad_clock[263..271].copy_from_slice(&123u64.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_clock).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // QA starts at 271:
    // frames(8)@271, total_blocks(8)@279, silent_blocks(8)@287, sum_l(8)@295, sum_r(8)@303,
    // sum_sq(8)@311, peak_abs(4)@319, has_prev(1)@323, prev_l(4)@324, prev_r(4)@328,
    // click_count(8)@332, max_step(4)@340, 8 biquads(128)@344..472,
    // sub_energy(32)@472..504, cur_sub_energy(8)@504, cur_sub_frames(4)@512, sub_count(8)@516,
    // abs_gated_energy_sum(8)@524, abs_gated_blocks(8)@532, lufs_hist(640)@540..1180,
    // band_low/mid/high(24)@1180..1204 -> clip_count(4) @ 1204!
    let mut bad_qa_peak = valid.clone();
    bad_qa_peak[319..323].copy_from_slice(&999.0f32.to_bits().to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_qa_peak).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_bq = valid.clone();
    bad_bq[344..352].copy_from_slice(&1e20f64.to_bits().to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_bq).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_hist = valid.clone();
    bad_hist[540..544].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_hist).unwrap_err().code,
        "E-SNAPSHOT"
    );
    // True DoS check at exact clip_count offset (1204): u32::MAX rejected immediately without OOM
    let mut dos_clip_count = valid.clone();
    dos_clip_count[1204..1208].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&dos_clip_count).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Find voice 0 (procedural Clip 1) env_stage_pos and poison with u32::MAX (P0 #3) and rng_state = [0; 4]
    // Bank: clip_count(4)@1204;
    // Clip 1 ("proc", 4 bytes): id(4)+nlen(4)+name(4)+bus(1)+prio(1)+cull(4)+cd(4)+max(4)+gain(4)+loop(1)+tag(1)+wf(1)+freq(4)+dur(4)+adsr(16) = 57 bytes -> 1265
    // Clip 2 ("pcm", 3 bytes, 64 samples): id(4)+nlen(4)+name(3)+bus(1)+prio(1)+cull(4)+cd(4)+max(4)+gain(4)+loop(1)+tag(1)+ls(4)+le(4)+sc(4)+256 = 299 bytes -> 1564
    // Active voices at 1564: count(4)@1564, voice 0 starts at 1568:
    // slot(2)@1568, gen(8)@1570, clip_id(4)@1578, bus(1)@1582, prio(1)@1583, started(8)@1584,
    // gain(4)@1592, pitch(4)@1596, pan(4)@1600, spatial(1)@1604, pos(12)@1605, min_d(4)@1617,
    // max_d(4)@1621, occ(4)@1625, loop(1)@1629, phase(8)@1630, pcm_pos(8)@1638, age(8)@1646,
    // env_stage(1)@1654, env_stage_pos(4)@1655, env_level(4)@1659, env_rel_start(4)@1663,
    // fade_in_pos(4)@1667, fade_in_total(4)@1671, fade_out_rem(4)@1675, fade_out_total(4)@1679,
    // stopping(1)@1683, lpf_state(4)@1684, slew_init(1)@1688, cur_l(4)@1689, cur_r(4)@1693,
    // last_l(4)@1697, last_r(4)@1701, rng_state(32)@1705..1737.
    assert_eq!(
        u32::from_le_bytes(valid[1564..1568].try_into().unwrap()),
        2,
        "voice count offset sanity check"
    );
    let mut bad_env_pos = valid.clone();
    bad_env_pos[1655..1659].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_env_pos).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_env_done = valid.clone();
    bad_env_done[1654] = 4; // EnvStage::Done
    assert_eq!(
        AudioState::from_bytes(&bad_env_done).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_rng = valid.clone();
    bad_rng[1705..1737].fill(0);
    assert_eq!(
        AudioState::from_bytes(&bad_rng).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_lpf = valid.clone();
    bad_lpf[1684..1688].copy_from_slice(&1e9f32.to_bits().to_le_bytes());
    assert_eq!(
        AudioState::from_bytes(&bad_lpf).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Silence unused imports warning if AudioConfig/Listener aren't referenced elsewhere
    let _ = (AudioConfig::default(), Listener::default());
}

#[test]
fn remainder_lufs_subrange_pcm_loop_wav_i16_min_and_qa_edge_cases() {
    // 1. P1 #5: analyze_pcm with remainder frames (4_800 silent + 19_200 loud = 24_000 frames = 93*256 + 192)
    //    Only if the 192 remainder frames run K-weighting + LUFS gating does the 400 ms loud window complete!
    let mut mixed = vec![0.0f32; 4_800 * 2];
    mixed.extend_from_slice(&stereo_from_mono(&sine_pcm(1_000.0, 0.5, 19_200)));
    assert_eq!(mixed.len() / 2, 24_000);
    assert_ne!(24_000 % BLOCK_SAMPLES, 0);
    let rep = analyze_pcm(&mixed, &AudioQaBudgets::default()).unwrap();
    assert!(
        rep.integrated_lufs.is_some(),
        "remainder frames must feed ITU-R BS.1770-4 K-weighting and LUFS gating"
    );
    let lufs = rep.integrated_lufs.unwrap();
    assert!(
        (-12.0..=-4.0).contains(&lufs),
        "expected calibrated LUFS around -6..-8, got {lufs}"
    );

    // 2. P1 #7: sub-range PCM loop wraps idx1 cleanly at loop_end without reading sentinel samples[loop_end]
    let mut pcm = vec![0.2f32; 64];
    pcm[24] = 15.0; // Sentinel immediately past loop_end=24 (within MAX_PCM_AMPLITUDE=16.0)
    let mut st = AudioState::new(606);
    st.bank
        .register_pcm(
            ClipId(1),
            "subrange_loop",
            SAMPLE_RATE_HZ,
            pcm,
            8,
            24,
            ClipMeta {
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();
    let mut cue = Cue::new(1);
    cue.pitch = 1.3;
    cue.fade_in_s = 0.0;
    cue.looping = Some(true);
    st.play(&cue).unwrap().unwrap();
    let mut scratch = MixScratch::new();
    let mut sink = VecSink::default();
    st.mix_blocks(8, &mut scratch, &mut sink);
    assert!(
        st.stats.peak_abs < 0.3,
        "sub-range PCM loop leaked sentinel at samples[loop_end]: peak_abs={}",
        st.stats.peak_abs
    );

    // 3. P2 #13, #16, #20: AudioQaRecorder::try_new, finish_with_drops, decode_wav i16::MIN & corrupt lengths
    assert_eq!(
        AudioQaRecorder::try_new(f32::NAN).unwrap_err().code,
        "E-AUDIO"
    );
    assert_eq!(AudioQaRecorder::try_new(0.0).unwrap_err().code, "E-AUDIO");
    let mut rec = AudioQaRecorder::try_new(0.25).unwrap();
    let block = [0.25f32; BLOCK_SAMPLES * 2];
    rec.on_block(0, &block);
    let drop_budgets = AudioQaBudgets {
        max_dropped: Some(1),
        max_abs_dc: 1.0,
        ..AudioQaBudgets::default()
    };
    let drop_rep = rec.finish_with_drops(3, &drop_budgets).unwrap();
    assert!(
        drop_rep.warnings.iter().any(|w| w.code == "W-AUDIO-DROP"),
        "expected W-AUDIO-DROP warning: {:?}",
        drop_rep.warnings
    );

    // WAV with raw i16::MIN (-32768) decodes clamped to -1.0 (never < -1.0)
    let mut wav = encode_wav_pcm16_le(&[0.0, 0.0]).unwrap();
    wav[44..46].copy_from_slice(&i16::MIN.to_le_bytes());
    let dec = decode_wav_pcm16_le(&wav).unwrap();
    assert_eq!(dec[0], -1.0);
    // Corrupt WAV data_bytes not multiple of 4
    let mut bad_align = wav.clone();
    bad_align[40..44].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(decode_wav_pcm16_le(&bad_align).unwrap_err().code, "E-AUDIO");
    // Spectrogram bad params
    assert_eq!(
        spectrogram_json(&[0.0; 512], 32, 16).unwrap_err().code,
        "E-AUDIO"
    );
    assert_eq!(
        spectrogram_json(&[0.0; 512], 128, 0).unwrap_err().code,
        "E-AUDIO"
    );
    assert_eq!(
        spectrogram_json(&[0.0; 512], 128, 256).unwrap_err().code,
        "E-AUDIO"
    );
}

#[test]
fn release_zero_click_free_stop_natural_end_params_and_quat_overflow() {
    // 1. P1 #11: release_s == 0.0 must fade click-free on BOTH explicit stop() and natural end
    for explicit_stop in [true, false] {
        let mut st = AudioState::new(707);
        st.bank
            .register_procedural(
                ClipId(1),
                "zero_rel",
                Waveform::Sine,
                440.0,
                0.05,
                AdsrEnv {
                    attack_s: 0.005,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.0,
                },
                ClipMeta {
                    looping: explicit_stop,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        let mut cue = Cue::new(1);
        cue.gain = 0.6;
        cue.looping = Some(explicit_stop);
        let vh = st.play(&cue).unwrap().unwrap();
        let mut scratch = MixScratch::new();
        let mut rec = AudioQaRecorder::default();
        st.mix_blocks(5, &mut scratch, &mut rec);
        if explicit_stop {
            assert!(st.stop(vh));
        }
        st.mix_blocks(15, &mut scratch, &mut rec);
        assert!(!st.is_voice_active(vh));
        let rep = rec.finish(&AudioQaBudgets::default()).unwrap();
        assert_eq!(
            rep.click_count, 0,
            "release_s == 0.0 (explicit_stop={explicit_stop}) must be click-free (max_step={})",
            rep.max_step
        );
    }

    // 2. P1 #8: update_voice_params validates all arguments without mutating live voice
    let mut st = AudioState::new(708);
    st.bank
        .register_procedural(
            ClipId(1),
            "tone",
            Waveform::Sine,
            440.0,
            2.0,
            AdsrEnv::default(),
            ClipMeta {
                looping: true,
                ..ClipMeta::default()
            },
        )
        .unwrap();
    let vh = st.play(&Cue::new(1)).unwrap().unwrap();
    assert_eq!(
        st.update_voice_params(vh, Vec3::ZERO, f32::NAN, 1.0, 0.0, 1.0, 100.0, 0.0, false)
            .unwrap_err()
            .code,
        "E-AUDIO"
    );
    assert_eq!(
        st.update_voice_params(vh, Vec3::ZERO, 1.0, 10.0, 0.0, 1.0, 100.0, 0.0, false)
            .unwrap_err()
            .code,
        "E-AUDIO"
    );
    assert_eq!(
        st.update_voice_params(vh, Vec3::ZERO, 1.0, 1.0, 0.0, 10.0, 5.0, 0.0, false)
            .unwrap_err()
            .code,
        "E-AUDIO"
    );
    assert_eq!(
        st.update_voice_params(vh, Vec3::ZERO, 1.0, 1.0, 0.0, 1.0, 100.0, 1.5, false)
            .unwrap_err()
            .code,
        "E-AUDIO"
    );

    // 3. P1 #9: overflowing quaternion on AudioListener fails with E-AUDIO (never produces NaN)
    let (_, mut sim) = build_audio_sim(709);
    let ent = sim.world.spawn();
    sim.world.insert(
        ent,
        Transform {
            rotation: Quat::from_xyzw(1e20, 0.0, 0.0, 0.0),
            ..Transform::default()
        },
    );
    sim.world.insert(ent, AudioListener::default());
    assert_eq!(sim.step().unwrap_err().code, "E-AUDIO");
}

#[test]
fn ecs_emitter_lifecycle_cursor_wrap_and_all_assertion_faults() {
    let (app, mut sim) = build_audio_sim(808);
    {
        let mut store = sim.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "oneshot",
                Waveform::Sine,
                440.0,
                0.02,
                AdsrEnv {
                    attack_s: 0.002,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.005,
                },
                ClipMeta {
                    looping: false,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "loop2",
                Waveform::Sine,
                660.0,
                2.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let listener = sim.world.spawn();
    sim.world.insert(listener, Transform::default());
    sim.world.insert(listener, AudioListener::default());

    let em = sim.world.spawn();
    sim.world.insert(em, Transform::default());
    sim.world.insert(
        em,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            looping: false,
            gain: 0.3,
            ..AudioEmitter::default()
        },
    );

    // 1. One-shot plays ONCE and does not re-trigger while playing remains true
    sim.steps(15).unwrap();
    assert_eq!(sim.world.resource::<AudioTelemetry>().played, 1);
    assert_eq!(sim.world.resource::<AudioTelemetry>().active_voices, 0);

    // 2. Clip switch (1 -> 2) triggers new voice immediately
    sim.world.insert(
        em,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            looping: true,
            gain: 0.3,
            ..AudioEmitter::default()
        },
    );
    sim.steps(4).unwrap();
    assert_eq!(sim.world.resource::<AudioTelemetry>().played, 2);
    assert_eq!(sim.world.resource::<AudioTelemetry>().active_voices, 1);

    // 3. playing: true -> false stops live voice cleanly
    sim.world.insert(
        em,
        AudioEmitter {
            clip_id: 2,
            playing: false,
            looping: true,
            gain: 0.3,
            ..AudioEmitter::default()
        },
    );
    sim.steps(5).unwrap();
    assert_eq!(sim.world.resource::<AudioTelemetry>().active_voices, 0);

    // 4. AudioCursor wrap past TAP_RING_BLOCKS (64 blocks) reports blocks_missed > 0 and real block_index
    let mut cursor = AudioCursor::new();
    sim.steps(100).unwrap(); // 100 ticks @ 120 Hz ≈ 156 blocks > 64-block ring
    struct IndexRecorder(Vec<u64>);
    impl scrim_audio::AudioSink for IndexRecorder {
        fn on_block(&mut self, block_index: u64, _: &[f32; BLOCK_SAMPLES * 2]) {
            self.0.push(block_index);
        }
    }
    let mut idx_rec = IndexRecorder(Vec::new());
    let drain = cursor.drain_sim(&sim, &mut idx_rec).unwrap();
    assert!(
        drain.blocks_missed > 0,
        "expected ring wrap blocks_missed > 0"
    );
    assert_eq!(idx_rec.0.len(), scrim_audio::TAP_RING_BLOCKS);
    assert!(
        idx_rec.0.windows(2).all(|w| w[1] == w[0] + 1),
        "block_index forwarded by AudioCursor must be strictly consecutive"
    );
    assert!(
        idx_rec.0[0] > 0,
        "wrapped ring must report real non-zero block_index"
    );

    // 5. Out-of-range assertion params fail with E-PATH
    assert_eq!(
        (app.assertion("audio::audible").unwrap().f)(&sim, &json!({"min_rms_dbfs": 5.0}))
            .unwrap_err()
            .code,
        "E-PATH"
    );
    assert_eq!(
        (app.assertion("audio::no_dc").unwrap().f)(&sim, &json!({"max_abs_dc": 2.0}))
            .unwrap_err()
            .code,
        "E-PATH"
    );
    assert_eq!(
        (app.assertion("audio::lufs_range").unwrap().f)(
            &sim,
            &json!({"min_lufs": -5.0, "max_lufs": -20.0})
        )
        .unwrap_err()
        .code,
        "E-PATH"
    );

    // 6. Fault-induced FAIL for audible, no_dc, no_clicks, no_drops, lufs_range
    let (app_f, mut sim_f) = build_audio_sim(809);
    {
        let mut store = sim_f.world.opaque_mut::<AudioStore>();
        // DC + step discontinuity PCM clip (0.0 -> 0.8 constant)
        let mut bad_pcm = vec![0.0f32; 512];
        for s in bad_pcm.iter_mut().skip(256) {
            *s = 0.8;
        }
        store
            .register_pcm(
                ClipId(1),
                "dc_click",
                SAMPLE_RATE_HZ,
                bad_pcm,
                256,
                512,
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        let mut cue = Cue::new(1);
        cue.fade_in_s = 0.0;
        cue.looping = Some(true);
        store.play(&cue).unwrap().unwrap();
        // Also trigger a governed drop (UnknownClip)
        store.play(&Cue::new(777)).unwrap();
    }
    sim_f.steps(65).unwrap();
    assert_eq!(
        (app_f.assertion("audio::no_dc").unwrap().f)(&sim_f, &json!({})).unwrap()["pass"],
        json!(false)
    );
    assert_eq!(
        (app_f.assertion("audio::no_clicks").unwrap().f)(&sim_f, &json!({})).unwrap()["pass"],
        json!(false)
    );
    assert_eq!(
        (app_f.assertion("audio::no_drops").unwrap().f)(&sim_f, &json!({})).unwrap()["pass"],
        json!(false)
    );
    assert_eq!(
        (app_f.assertion("audio::lufs_range").unwrap().f)(
            &sim_f,
            &json!({"min_lufs": -50.0, "max_lufs": -45.0})
        )
        .unwrap()["pass"],
        json!(false)
    );
    // Silent cue -> audio::audible fails
    let (app_s, mut sim_s) = build_audio_sim(810);
    {
        let mut store = sim_s.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "silent",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta::default(),
            )
            .unwrap();
        let mut cue = Cue::new(1);
        cue.gain = 0.0;
        store.play(&cue).unwrap().unwrap();
    }
    sim_s.steps(10).unwrap();
    assert_eq!(
        (app_s.assertion("audio::audible").unwrap().f)(&sim_s, &json!({})).unwrap()["pass"],
        json!(false)
    );
}

fn patch_saud_next_gen_and_seed(store: &mut AudioStore, next_gen: u64, seed: Option<u64>) {
    let mut bytes = store.to_bytes();
    if let Some(s) = seed {
        bytes[8..16].copy_from_slice(&s.to_le_bytes());
    }
    bytes[24..32].copy_from_slice(&next_gen.to_le_bytes());
    *store = AudioStore::from_bytes(&bytes).unwrap();
}

/// Proves that a failed `sim.step()` did NOT advance `audio::step`'s `ctx.rng()` stream,
/// even when `AudioStore.state.seed` was already non-zero: compare a fresh `AudioStore`
/// (`seed = 0, played = 0, blocks_mixed = 0`) stepped on `sim_after_fail` vs `sim_untouched`
/// and verify both derive the exact same `derived_seed` from `ctx.rng()`.
fn assert_audio_rng_unchanged_after_fail(sim_after_fail: &Sim, sim_untouched: &Sim) {
    let snap_fail = sim_after_fail.snapshot();
    let snap_clean = sim_untouched.snapshot();
    let (_, mut probe_fail) = build_audio_sim(1);
    let (_, mut probe_clean) = build_audio_sim(1);
    probe_fail.restore(&snap_fail).unwrap();
    probe_clean.restore(&snap_clean).unwrap();
    // Reset both probes to an empty AudioStore (seed == 0, played == 0, blocks_mixed == 0)
    // and remove all AudioEmitters so the next step only derives `seed = ctx.rng().next_u64() | 1`.
    for p in [&mut probe_fail, &mut probe_clean] {
        *p.world.opaque_mut::<AudioStore>() = AudioStore::new(0);
        let ents: Vec<_> = p
            .world
            .column::<AudioEmitter>()
            .iter()
            .map(|(e, _)| e)
            .collect();
        for e in ents {
            p.world.despawn(e);
        }
        p.step().unwrap();
    }
    let seed_fail = probe_fail.world.opaque::<AudioStore>().state().seed;
    let seed_clean = probe_clean.world.opaque::<AudioStore>().state().seed;
    assert_ne!(seed_fail, 0);
    assert_eq!(
        seed_fail, seed_clean,
        "failed audio::step must not advance ctx.rng()"
    );
}

fn drain_audio_events(sim: &Sim, cursor: &mut u64) -> Vec<AudioEvent> {
    sim.world.events::<AudioEvent>().read_from(cursor)
}

fn drain_cursor_rms(cursor: &mut AudioCursor, sim: &Sim) -> (usize, f32) {
    let mut sink = VecSink::default();
    cursor.drain_sim(sim, &mut sink).unwrap();
    let n = sink.samples.len();
    if n == 0 {
        return (0, 0.0);
    }
    let sum_sq: f64 = sink
        .samples
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    (sink.frames(), (sum_sq / (n as f64)).sqrt() as f32)
}

#[test]
fn stolen_looping_emitter_resumes_without_thrash_or_drop_spam_and_matches_snapshot() {
    // 1. Looping Procedural emitter (priority 50) stolen by a short priority-200 one-shot
    //    under max_voices = 1: zero spurious drops while blocked, exact AudioEvent sequence,
    //    non-vacuous post-resume AudioCursor PCM energy, and bit-exact snapshot/restore parity.
    let (_app, mut sim) = build_audio_sim(901);
    sim.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "amb_loop",
                Waveform::Sine,
                220.0,
                0.05,
                AdsrEnv {
                    attack_s: 0.002,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.005,
                },
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "burst_oneshot",
                Waveform::Square,
                880.0,
                0.04,
                AdsrEnv {
                    attack_s: 0.001,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.005,
                },
                ClipMeta::default(),
            )
            .unwrap();
    }

    let listener = sim.world.spawn();
    sim.world.insert(listener, Transform::default());
    sim.world.insert(listener, AudioListener::default());

    let amb = sim.world.spawn();
    sim.world.insert(amb, Transform::default());
    sim.world.insert(
        amb,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            gain: 0.5,
            ..AudioEmitter::default()
        },
    );

    let mut cur = AudioCursor::new();
    let mut ev_cur = 0u64;
    sim.step().unwrap();
    assert!(
        drain_audio_events(&sim, &mut ev_cur)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
    );
    sim.steps(4).unwrap();
    let _ = drain_audio_events(&sim, &mut ev_cur);
    cur.sync_to_ring(sim.world.opaque::<AudioStore>().tap_ring());
    assert_eq!(sim.world.opaque::<AudioStore>().state().stats.played, 1);

    // Spawn higher-priority one-shot emitter that steals the looping ambience.
    let burst = sim.world.spawn();
    sim.world.insert(burst, Transform::default());
    sim.world.insert(
        burst,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            spatial: false,
            looping: false,
            priority: 200,
            gain: 0.4,
            ..AudioEmitter::default()
        },
    );
    sim.step().unwrap();
    {
        let evs = drain_audio_events(&sim, &mut ev_cur);
        assert!(
            evs.iter()
                .any(|e| e.kind == AudioEventKind::Stolen && e.clip_id == 1)
        );
        assert!(
            evs.iter()
                .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 2)
        );
        let store = sim.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(st.stats.stolen, 1);
        assert_eq!(st.stats.dropped, 0);
        assert_eq!(st.stats.played, 2);
    }

    // Take a snapshot mid-steal while the higher-priority one-shot is still active.
    let mid_snap = sim.snapshot();
    let (_, mut restored) = build_audio_sim(9999);
    restored.restore(&mid_snap).unwrap();

    // Advance enough ticks for the 45 ms one-shot to finish and for ambience (clip 1) to auto-resume.
    let mut saw_burst_stopped = false;
    let mut saw_amb_resumed = false;
    for _ in 0..10 {
        sim.step().unwrap();
        restored.step().unwrap();
        for ev in drain_audio_events(&sim, &mut ev_cur) {
            if ev.kind == AudioEventKind::Stopped && ev.clip_id == 2 {
                saw_burst_stopped = true;
            }
            if ev.kind == AudioEventKind::Started && ev.clip_id == 1 {
                saw_amb_resumed = true;
            }
            assert_ne!(
                ev.kind,
                AudioEventKind::Dropped,
                "no spurious Dropped event while waiting to resume"
            );
        }
    }
    assert!(saw_burst_stopped, "burst one-shot must finish");
    assert!(
        saw_amb_resumed,
        "clip 1 ambience must emit Started on auto-resume"
    );
    assert_eq!(sim.hash().unwrap(), restored.hash().unwrap());
    {
        let store = sim.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(st.stats.dropped, 0);
        assert_eq!(st.stats.played, 3);
        assert_eq!(st.active_voice_count(), 1);
        assert_eq!(st.stats.stolen, 1);
    }

    // Non-vacuous post-resume PCM energy check: sync cursor AFTER resume, step 10 ticks,
    // and assert live post-resume audio output is actively non-silent!
    cur.sync_to_ring(sim.world.opaque::<AudioStore>().tap_ring());
    let pre_blocks_played = sim.world.opaque::<AudioStore>().state().stats.played;
    sim.steps(10).unwrap();
    let (post_frames, post_rms) = drain_cursor_rms(&mut cur, &sim);
    assert!(post_frames > 0, "must have mixed post-resume audio blocks");
    assert!(
        post_rms > 0.05,
        "resumed ambience must emit audible post-resume PCM (rms={post_rms})"
    );
    let store = sim.world.opaque::<AudioStore>();
    let st = store.state();
    assert_eq!(st.stats.played, pre_blocks_played);
    assert_eq!(st.active_voice_count(), 1);

    // 2. Loopable PCM auto-resumes; non-loopable PCM (0..0 AND non-zero 64..64) and
    //    em.looping == false on ClipMeta { looping: true } play ONCE and do NOT re-trigger.
    let (_app2, mut sim2) = build_audio_sim(902);
    sim2.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim2.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim2.world.opaque_mut::<AudioStore>();
        let pcm: Vec<f32> = (0..512)
            .map(|i| if i % 32 < 16 { 0.4 } else { -0.4 })
            .collect();
        store
            .register_pcm(
                ClipId(10),
                "pcm_loop",
                SAMPLE_RATE_HZ,
                pcm.clone(),
                0,
                512,
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_pcm(
                ClipId(11),
                "pcm_noloop_zero",
                SAMPLE_RATE_HZ,
                pcm.clone(),
                0,
                0,
                ClipMeta::default(),
            )
            .unwrap();
        store
            .register_pcm(
                ClipId(13),
                "pcm_noloop_nonzero",
                SAMPLE_RATE_HZ,
                pcm,
                64,
                64,
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(12),
                "stealer",
                Waveform::Sine,
                660.0,
                0.03,
                AdsrEnv {
                    attack_s: 0.001,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.005,
                },
                ClipMeta::default(),
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(14),
                "meta_loop_oneshot",
                Waveform::Sine,
                330.0,
                0.02,
                AdsrEnv {
                    attack_s: 0.001,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.005,
                },
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let e_pcm_loop = sim2.world.spawn();
    sim2.world.insert(e_pcm_loop, Transform::default());
    sim2.world.insert(
        e_pcm_loop,
        AudioEmitter {
            clip_id: 10,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim2.steps(3).unwrap();
    assert_eq!(sim2.world.opaque::<AudioStore>().state().stats.played, 1);

    let e_steal = sim2.world.spawn();
    sim2.world.insert(e_steal, Transform::default());
    sim2.world.insert(
        e_steal,
        AudioEmitter {
            clip_id: 12,
            playing: true,
            spatial: false,
            looping: false,
            priority: 200,
            ..AudioEmitter::default()
        },
    );
    let mut ev_cur2 = 0u64;
    let _ = drain_audio_events(&sim2, &mut ev_cur2);
    let mut pcm_resumed = false;
    for _ in 0..10 {
        sim2.step().unwrap();
        if drain_audio_events(&sim2, &mut ev_cur2)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 10)
        {
            pcm_resumed = true;
        }
    }
    assert!(
        pcm_resumed,
        "loopable PCM clip 10 must emit Started on resume"
    );
    let mut cur2 = AudioCursor::new();
    cur2.sync_to_ring(sim2.world.opaque::<AudioStore>().tap_ring());
    sim2.steps(5).unwrap();
    let (pcm_frames, pcm_rms) = drain_cursor_rms(&mut cur2, &sim2);
    assert!(pcm_frames > 0 && pcm_rms > 0.05);
    {
        let store = sim2.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(st.stats.stolen, 1);
        assert_eq!(st.stats.dropped, 0);
        assert_eq!(st.stats.played, 3);
        assert_eq!(st.active_voice_count(), 1);
    }

    // Non-loopable PCM (loop_start == loop_end == 0) with em.looping = true -> plays once.
    sim2.world.despawn(e_steal);
    sim2.world.insert(
        e_pcm_loop,
        AudioEmitter {
            clip_id: 11,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim2.steps(10).unwrap();
    assert_eq!(sim2.world.opaque::<AudioStore>().state().stats.played, 4);
    assert_eq!(
        sim2.world
            .opaque::<AudioStore>()
            .state()
            .active_voice_count(),
        0
    );

    // Non-loopable PCM (loop_start == loop_end == 64 > 0) with em.looping = true -> plays once.
    sim2.world.insert(
        e_pcm_loop,
        AudioEmitter {
            clip_id: 13,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim2.steps(10).unwrap();
    assert_eq!(sim2.world.opaque::<AudioStore>().state().stats.played, 5);
    assert_eq!(
        sim2.world
            .opaque::<AudioStore>()
            .state()
            .active_voice_count(),
        0
    );

    // em.looping == false overrides ClipMeta { looping: true } -> plays once and stays silent.
    sim2.world.insert(
        e_pcm_loop,
        AudioEmitter {
            clip_id: 14,
            playing: true,
            spatial: false,
            looping: false,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim2.steps(10).unwrap();
    assert_eq!(sim2.world.opaque::<AudioStore>().state().stats.played, 6);
    assert_eq!(
        sim2.world
            .opaque::<AudioStore>()
            .state()
            .active_voice_count(),
        0
    );

    // 3. Two equal-priority looping emitters under max_voices = 1 NEVER thrash; once the winner
    //    stops, the waiting emitter immediately resumes (verified by exact clip_id Started event).
    let (_app3, mut sim3) = build_audio_sim(903);
    sim3.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim3.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim3.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "loop_a",
                Waveform::Sine,
                220.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "loop_b",
                Waveform::Triangle,
                330.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let ea = sim3.world.spawn();
    sim3.world.insert(ea, Transform::default());
    sim3.world.insert(
        ea,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    let eb = sim3.world.spawn();
    sim3.world.insert(eb, Transform::default());
    sim3.world.insert(
        eb,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            spatial: false,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim3.steps(20).unwrap();
    {
        let store = sim3.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(st.stats.played, 2);
        assert_eq!(st.stats.stolen, 1);
        assert_eq!(st.stats.dropped, 0);
        assert_eq!(st.active_voice_count(), 1);
    }
    sim3.world.insert(
        eb,
        AudioEmitter {
            clip_id: 2,
            playing: false,
            spatial: false,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    let mut ev_cur3 = 0u64;
    let _ = drain_audio_events(&sim3, &mut ev_cur3);
    let mut ea_resumed = false;
    for _ in 0..5 {
        sim3.step().unwrap();
        if drain_audio_events(&sim3, &mut ev_cur3)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
        {
            ea_resumed = true;
        }
    }
    assert!(
        ea_resumed,
        "waiting emitter A (clip 1) must resume after B stops"
    );
    {
        let store = sim3.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(st.stats.played, 3);
        assert_eq!(st.stats.dropped, 0);
        assert_eq!(st.active_voice_count(), 1);
    }

    // 4. Stolen looping emitter resumes by stealing a strictly lower-priority voice (100 > 50),
    //    exact spatial cull boundary (`dist_sq == cull * cull`) suppresses resume without drop spam,
    //    and moving inside (`9.99 < 10.0`) steals clip 2 and emits audible clip 1 output.
    let (_app4, mut sim4) = build_audio_sim(904);
    sim4.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim4.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim4.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "mid_loop",
                Waveform::Sine,
                220.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    cull_range_m: 10.0,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "low_loop",
                Waveform::Triangle,
                180.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    cull_range_m: 0.0,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(3),
                "high_burst",
                Waveform::Square,
                660.0,
                0.02,
                AdsrEnv {
                    attack_s: 0.001,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.005,
                },
                ClipMeta::default(),
            )
            .unwrap();
    }
    let l4 = sim4.world.spawn();
    sim4.world.insert(l4, Transform::default());
    sim4.world.insert(l4, AudioListener::default());

    let em_mid = sim4.world.spawn();
    sim4.world.insert(em_mid, Transform::default());
    sim4.world.insert(
        em_mid,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: true,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim4.steps(2).unwrap();
    // Place em_mid at exact cull boundary (`dist == 10.0`, `dist_sq == cull * cull`) and steal it.
    sim4.world.insert(
        em_mid,
        Transform::from_translation(Vec3::new(10.0, 0.0, 0.0)),
    );
    {
        let mut store = sim4.world.opaque_mut::<AudioStore>();
        let burst = Cue::new(3).with_priority(200);
        store.play(&burst).unwrap().unwrap();
    }
    sim4.steps(5).unwrap();
    assert_eq!(
        sim4.world
            .opaque::<AudioStore>()
            .state()
            .active_voice_count(),
        0
    );
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.dropped, 0);

    // Spawn lower-priority (50) looping emitter while em_mid sits at exact cull boundary 10.0 m.
    let em_low = sim4.world.spawn();
    sim4.world.insert(em_low, Transform::default());
    sim4.world.insert(
        em_low,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim4.steps(5).unwrap();
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.dropped, 0);
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.played, 3);
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.stolen, 1);

    // Move em_mid just inside cull_range_m (9.99 m < 10.0 m) -> clip 1 steals clip 2!
    let mut ev_cur4 = 0u64;
    let _ = drain_audio_events(&sim4, &mut ev_cur4);
    sim4.world.insert(
        em_mid,
        Transform::from_translation(Vec3::new(9.99, 0.0, 0.0)),
    );
    sim4.step().unwrap();
    {
        let evs = drain_audio_events(&sim4, &mut ev_cur4);
        assert!(
            evs.iter()
                .any(|e| e.kind == AudioEventKind::Stolen && e.clip_id == 2)
        );
        assert!(
            evs.iter()
                .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
        );
    }
    let mut cur4 = AudioCursor::new();
    cur4.sync_to_ring(sim4.world.opaque::<AudioStore>().tap_ring());
    sim4.steps(5).unwrap();
    let (frames4, rms4) = drain_cursor_rms(&mut cur4, &sim4);
    assert!(frames4 > 0 && rms4 > 0.01);
    {
        let store = sim4.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(st.stats.played, 4);
        assert_eq!(st.stats.stolen, 2);
        assert_eq!(st.stats.dropped, 0);
        assert_eq!(st.active_voice_count(), 1);
    }
}

#[test]
fn looping_emitter_resume_handles_external_stop_cooldown_start_budget_and_disjoint_caps() {
    // 1. External `AudioState::stop(vh)` on a looping emitter fades out and auto-resumes cleanly.
    let (_app1, mut sim1) = build_audio_sim(911);
    {
        let mut store = sim1.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "ext_stop_loop",
                Waveform::Sine,
                260.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let e1 = sim1.world.spawn();
    sim1.world.insert(e1, Transform::default());
    sim1.world.insert(
        e1,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    let mut ev_cur1 = 0u64;
    sim1.step().unwrap();
    let initial_gen = drain_audio_events(&sim1, &mut ev_cur1)
        .iter()
        .find(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
        .expect("initial Started")
        .voice_gen;
    assert!(
        sim1.world
            .opaque_mut::<AudioStore>()
            .state_mut()
            .stop(VoiceHandle {
                slot: 0,
                generation: initial_gen,
            }),
        "external stop must target live voice"
    );
    let mut resumed_gen = None;
    for _ in 0..8 {
        sim1.step().unwrap();
        for ev in drain_audio_events(&sim1, &mut ev_cur1) {
            assert_ne!(ev.kind, AudioEventKind::Dropped);
            if ev.kind == AudioEventKind::Started && ev.clip_id == 1 && ev.voice_gen > initial_gen {
                resumed_gen = Some(ev.voice_gen);
            }
        }
    }
    assert!(resumed_gen.is_some(), "externally stopped loop must resume");
    let mut cur1 = AudioCursor::new();
    cur1.sync_to_ring(sim1.world.opaque::<AudioStore>().tap_ring());
    sim1.steps(4).unwrap();
    let (f1, r1) = drain_cursor_rms(&mut cur1, &sim1);
    assert!(f1 > 0 && r1 > 0.05);

    // 2. Cooldown suppresses resume with zero drops until cooldown expires, then resumes clip 1.
    let (_app2, mut sim2) = build_audio_sim(912);
    sim2.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim2.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim2.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "cd_loop",
                Waveform::Sine,
                220.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    cooldown_s: 0.15,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "short_steal",
                Waveform::Square,
                440.0,
                0.015,
                AdsrEnv {
                    attack_s: 0.001,
                    decay_s: 0.0,
                    sustain: 1.0,
                    release_s: 0.002,
                },
                ClipMeta::default(),
            )
            .unwrap();
    }
    let e_cd = sim2.world.spawn();
    sim2.world.insert(e_cd, Transform::default());
    sim2.world.insert(
        e_cd,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim2.step().unwrap();
    // Immediately steal clip 1 with a 17 ms burst; burst ends ~tick 3 while 150 ms cooldown lasts ~tick 10.
    {
        let mut store = sim2.world.opaque_mut::<AudioStore>();
        let c = Cue::new(2).with_priority(200);
        store.play(&c).unwrap().unwrap();
    }
    sim2.steps(4).unwrap();
    {
        let store = sim2.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(
            st.active_voice_count(),
            0,
            "still in cooldown after burst ended"
        );
        assert_eq!(st.stats.dropped, 0, "no Cooldown drop spam while waiting");
        assert_eq!(st.stats.played, 2);
    }
    // At default 120 Hz (8.33 ms/tick), 5 ticks = 41.7 ms < 150 ms cooldown.
    // Stepping 20 more ticks (+166.7 ms -> 208 ms > 150 ms) expires cooldown and resumes clip 1!
    let mut ev_cur_cd = 0u64;
    let _ = drain_audio_events(&sim2, &mut ev_cur_cd);
    let mut cd_resumed = false;
    for _ in 0..20 {
        sim2.step().unwrap();
        if drain_audio_events(&sim2, &mut ev_cur_cd)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
        {
            cd_resumed = true;
        }
    }
    assert!(cd_resumed, "clip 1 must resume after cooldown expires");
    assert_eq!(sim2.world.opaque::<AudioStore>().state().stats.dropped, 0);

    // 3. `max_starts_per_block = 1` suppresses resume without drop spam while `starts_this_block == 1`
    //    (with `mix_in_step = false`), then resumes as soon as one block is mixed.
    let (_app3, mut sim3) = build_audio_sim(913);
    sim3.world.resource_mut::<AudioConfig>().mix_in_step = false;
    sim3.world
        .resource_mut::<AudioConfig>()
        .max_starts_per_block = 1;
    {
        let mut store = sim3.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "sb_loop",
                Waveform::Sine,
                220.0,
                0.2,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let e_sb = sim3.world.spawn();
    sim3.world.insert(e_sb, Transform::default());
    sim3.world.insert(
        e_sb,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    let mut ev_cur_sb = 0u64;
    sim3.step().unwrap();
    let g3 = drain_audio_events(&sim3, &mut ev_cur_sb)
        .iter()
        .find(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
        .unwrap()
        .voice_gen;
    // Stop voice and mix enough blocks so it finishes, then consume the block's single start budget.
    {
        let mut store = sim3.world.opaque_mut::<AudioStore>();
        assert!(store.state_mut().stop(VoiceHandle {
            slot: 0,
            generation: g3,
        }));
        let mut scratch = MixScratch::new();
        for _ in 0..10 {
            store.state_mut().mix_block(&mut scratch, &mut NullSink);
        }
        assert_eq!(store.state().active_voice_count(), 0);
        // Consume the sole start budget for this unmixed block.
        let mut filler = Cue::new(1);
        filler.looping = Some(false);
        let vh_fill = store.play(&filler).unwrap().unwrap();
        assert!(store.state_mut().is_voice_active(vh_fill));
    }
    // Step twice with mix_in_step == false: start budget is exhausted, so e_sb waits with zero drops!
    sim3.steps(2).unwrap();
    let _ = drain_audio_events(&sim3, &mut ev_cur_sb);
    assert_eq!(sim3.world.opaque::<AudioStore>().state().stats.dropped, 0);
    assert_eq!(sim3.world.opaque::<AudioStore>().state().stats.played, 2);
    // Mix one block (resets starts_this_block to 0) -> e_sb resumes cleanly on next step!
    {
        let mut store = sim3.world.opaque_mut::<AudioStore>();
        let mut scratch = MixScratch::new();
        store.state_mut().mix_block(&mut scratch, &mut NullSink);
    }
    sim3.step().unwrap();
    assert!(
        drain_audio_events(&sim3, &mut ev_cur_sb)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
    );
    assert_eq!(sim3.world.opaque::<AudioStore>().state().stats.dropped, 0);
    assert_eq!(sim3.world.opaque::<AudioStore>().state().stats.played, 3);

    // 4. `clip_full`, `bus_full` (distinct from `global_full`), and `clip_full && bus_full` with
    //    DISJOINT lower-priority victims (Voice A matches bus, Voice B matches clip, neither matches both).
    let (_app4, mut sim4) = build_audio_sim(914);
    sim4.world.resource_mut::<AudioConfig>().max_voices = 4;
    sim4.world.resource_mut::<AudioConfig>().sfx_max_voices = 4;
    sim4.world.resource_mut::<AudioConfig>().music_max_voices = 1;
    {
        let mut store = sim4.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "shared_clip",
                Waveform::Sine,
                220.0,
                0.5,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    max_instances: 1,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "other_music",
                Waveform::Triangle,
                330.0,
                0.5,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    max_instances: 4,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    // Start e_wait (clip 1, Music bus, priority 100), then steal it with a Music-bus prio-200 voice.
    let e_wait = sim4.world.spawn();
    sim4.world.insert(e_wait, Transform::default());
    sim4.world.insert(
        e_wait,
        AudioEmitter {
            clip_id: 1,
            bus: AudioBus::Music,
            playing: true,
            spatial: false,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim4.step().unwrap();
    // Steal via bus_full (Music cap = 1, global cap = 4 has free slots!) using clip 2 prio 200.
    let vh_hi = {
        let mut store = sim4.world.opaque_mut::<AudioStore>();
        let mut c = Cue::new(2).with_priority(200);
        c.bus = Some(AudioBus::Music);
        c.looping = Some(true);
        store.play(&c).unwrap().unwrap()
    };
    sim4.steps(2).unwrap();
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.dropped, 0);
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.played, 2);

    // Stop vh_hi, let it finish, then place TWO DISJOINT lower-priority victims (prio 50 < 100):
    //   - Voice A: clip 2 on AudioBus::Music (fills music_max_voices == 1)
    //   - Voice B: clip 1 on AudioBus::Sfx   (fills clip 1 max_instances == 1)
    // Neither voice satisfies BOTH bus_filter (Music) and clip_filter (1)!
    let (vh_a, vh_b) = {
        let mut store = sim4.world.opaque_mut::<AudioStore>();
        assert!(store.state_mut().stop(vh_hi));
        let mut scratch = MixScratch::new();
        for _ in 0..10 {
            store.state_mut().mix_block(&mut scratch, &mut NullSink);
        }
        let mut ca = Cue::new(2).with_priority(50);
        ca.bus = Some(AudioBus::Music);
        ca.looping = Some(true);
        let a = store.play(&ca).unwrap().unwrap();
        let mut cb = Cue::new(1).with_priority(50);
        cb.bus = Some(AudioBus::Sfx);
        cb.looping = Some(true);
        let b = store.play(&cb).unwrap().unwrap();
        (a, b)
    };
    // Because no single victim matches BOTH Music AND clip 1, e_wait must NOT attempt play() or record drops!
    sim4.steps(5).unwrap();
    {
        let store = sim4.world.opaque::<AudioStore>();
        let st = store.state();
        assert_eq!(
            st.stats.dropped, 0,
            "disjoint clip+bus cap must not spam drops"
        );
        assert!(st.is_voice_active(vh_a));
        assert!(st.is_voice_active(vh_b));
        assert_eq!(st.stats.played, 4);
    }

    // Stop Voice B (clip 1 on Sfx): now ONLY bus_full holds (Voice A is Music prio 50 < 100),
    // so e_wait cleanly resumes by stealing Voice A!
    sim4.world.opaque_mut::<AudioStore>().state_mut().stop(vh_b);
    let mut ev_cur_dj = 0u64;
    let _ = drain_audio_events(&sim4, &mut ev_cur_dj);
    let mut resumed_disjoint = false;
    for _ in 0..8 {
        sim4.step().unwrap();
        if drain_audio_events(&sim4, &mut ev_cur_dj)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started && e.clip_id == 1)
        {
            resumed_disjoint = true;
        }
    }
    assert!(resumed_disjoint, "e_wait must resume once clip_full clears");
    assert_eq!(sim4.world.opaque::<AudioStore>().state().stats.dropped, 0);
}

#[test]
fn step_audio_generation_exhaustion_is_atomic_including_dynamic_resumes_and_rng() {
    // 1. Basic exhaustion atomicity + RNG non-advance proof on BOTH seed == 0 and seed != 0.
    let (_app, mut sim) = build_audio_sim(905);
    {
        let mut store = sim.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "tone",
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
        patch_saud_next_gen_and_seed(&mut store, u64::MAX - 1, None);
    }

    let e1 = sim.world.spawn();
    sim.world.insert(e1, Transform::default());
    sim.world.insert(
        e1,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    let e2 = sim.world.spawn();
    sim.world.insert(e2, Transform::default());
    sim.world.insert(
        e2,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );

    let clean_before_1 = {
        let s = sim.snapshot();
        let (_, mut c) = build_audio_sim(905);
        c.restore(&s).unwrap();
        c
    };
    let pre_store = sim.world.opaque::<AudioStore>().to_bytes();
    let pre_tel = sim.world.resource::<AudioTelemetry>().clone();
    let err = sim.step().unwrap_err();
    assert_eq!(err.code, "E-AUDIO");
    assert!(err.message.contains("generation counter exhausted"));
    assert_eq!(sim.world.opaque::<AudioStore>().to_bytes(), pre_store);
    assert_eq!(*sim.world.resource::<AudioTelemetry>(), pre_tel);
    assert_eq!(sim.world.opaque::<AudioStore>().state().seed, 0);
    assert_audio_rng_unchanged_after_fail(&sim, &clean_before_1);

    // Disable e2 so only 1 play candidate remains -> succeeds using final generation u64::MAX - 1!
    sim.world.insert(
        e2,
        AudioEmitter {
            clip_id: 1,
            playing: false,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    sim.step().unwrap();
    assert_eq!(sim.world.opaque::<AudioStore>().state().stats.played, 1);
    assert_ne!(sim.world.opaque::<AudioStore>().state().seed, 0);
    let snap = sim.snapshot();
    sim.restore(&snap).unwrap();

    // Existing active emitter continues mixing cleanly with zero new play candidates.
    sim.steps(3).unwrap();
    assert!(sim.world.opaque::<AudioStore>().state().stats.blocks_mixed > 0);

    // Re-enabling e2 at next_generation == u64::MAX (with seed != 0!) fails atomically with
    // zero AudioStore, AudioTelemetry, AND ctx.rng() mutation.
    sim.world.insert(
        e2,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    let clean_before_2 = {
        let s = sim.snapshot();
        let (_, mut c) = build_audio_sim(905);
        c.restore(&s).unwrap();
        c
    };
    let pre_exhaust_store = sim.world.opaque::<AudioStore>().to_bytes();
    let pre_exhaust_tel = sim.world.resource::<AudioTelemetry>().clone();
    assert_eq!(sim.step().unwrap_err().code, "E-AUDIO");
    assert_eq!(
        sim.world.opaque::<AudioStore>().to_bytes(),
        pre_exhaust_store
    );
    assert_eq!(*sim.world.resource::<AudioTelemetry>(), pre_exhaust_tel);
    assert_audio_rng_unchanged_after_fail(&sim, &clean_before_2);

    // 2. Dynamic same-tick resume Counterexample 1A (cross-bus max_instances freed mid-loop):
    //    `ea` steals `ed`, freeing clip 3 so `ec` becomes resumable mid-loop and hits u64::MAX ->
    //    rollback dry-run MUST reject BEFORE advancing ctx.rng() or mutating AudioStore!
    let (_app_a, mut sim_a) = build_audio_sim(921);
    {
        let mut cfg = sim_a.world.resource_mut::<AudioConfig>();
        cfg.max_voices = 2;
        cfg.sfx_max_voices = 1;
        cfg.ambience_max_voices = 1;
    }
    {
        let mut store = sim_a.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "sfx_burst",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    max_instances: 1,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(3),
                "shared_loop",
                Waveform::Triangle,
                220.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    max_instances: 1,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let ea = sim_a.world.spawn();
    let ec = sim_a.world.spawn();
    let ed = sim_a.world.spawn();
    for e in [ea, ec, ed] {
        sim_a.world.insert(e, Transform::default());
    }
    sim_a.world.insert(
        ea,
        AudioEmitter {
            clip_id: 1,
            bus: AudioBus::Sfx,
            playing: false,
            spatial: false,
            looping: false,
            priority: 150,
            ..AudioEmitter::default()
        },
    );
    sim_a.world.insert(
        ec,
        AudioEmitter {
            clip_id: 3,
            bus: AudioBus::Ambience,
            playing: true,
            spatial: false,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim_a.world.insert(
        ed,
        AudioEmitter {
            clip_id: 3,
            bus: AudioBus::Sfx,
            playing: true,
            spatial: false,
            looping: true,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim_a.step().unwrap();
    patch_saud_next_gen_and_seed(
        &mut sim_a.world.opaque_mut::<AudioStore>(),
        u64::MAX - 1,
        None,
    );
    sim_a.world.insert(
        ea,
        AudioEmitter {
            clip_id: 1,
            bus: AudioBus::Sfx,
            playing: true,
            spatial: false,
            looping: false,
            priority: 150,
            ..AudioEmitter::default()
        },
    );
    let clean_a = {
        let s = sim_a.snapshot();
        let (_, mut c) = build_audio_sim(921);
        c.restore(&s).unwrap();
        c
    };
    let pre_a = sim_a.world.opaque::<AudioStore>().to_bytes();
    let tel_a = sim_a.world.resource::<AudioTelemetry>().clone();
    assert_eq!(sim_a.step().unwrap_err().code, "E-AUDIO");
    assert_eq!(sim_a.world.opaque::<AudioStore>().to_bytes(), pre_a);
    assert_eq!(*sim_a.world.resource::<AudioTelemetry>(), tel_a);
    assert_audio_rng_unchanged_after_fail(&sim_a, &clean_a);

    // 3. Dynamic same-tick resume Counterexample 1B (live emitter priority raised before steal):
    let (_app_b, mut sim_b) = build_audio_sim(922);
    sim_b.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim_b.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim_b.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "clip_a",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta::default(),
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "clip_b",
                Waveform::Triangle,
                220.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let e_b0 = sim_b.world.spawn();
    let e_b1 = sim_b.world.spawn();
    for e in [e_b0, e_b1] {
        sim_b.world.insert(e, Transform::default());
    }
    sim_b.world.insert(
        e_b0,
        AudioEmitter {
            clip_id: 1,
            playing: false,
            spatial: false,
            priority: 200,
            ..AudioEmitter::default()
        },
    );
    sim_b.world.insert(
        e_b1,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim_b.step().unwrap();
    patch_saud_next_gen_and_seed(
        &mut sim_b.world.opaque_mut::<AudioStore>(),
        u64::MAX - 1,
        None,
    );
    sim_b.world.insert(
        e_b0,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            priority: 200,
            ..AudioEmitter::default()
        },
    );
    sim_b.world.insert(
        e_b1,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            spatial: false,
            looping: true,
            priority: 250,
            ..AudioEmitter::default()
        },
    );
    let clean_b = {
        let s = sim_b.snapshot();
        let (_, mut c) = build_audio_sim(922);
        c.restore(&s).unwrap();
        c
    };
    let pre_b = sim_b.world.opaque::<AudioStore>().to_bytes();
    let tel_b = sim_b.world.resource::<AudioTelemetry>().clone();
    assert_eq!(sim_b.step().unwrap_err().code, "E-AUDIO");
    assert_eq!(sim_b.world.opaque::<AudioStore>().to_bytes(), pre_b);
    assert_eq!(*sim_b.world.resource::<AudioTelemetry>(), tel_b);
    assert_audio_rng_unchanged_after_fail(&sim_b, &clean_b);

    // 4. Dynamic same-tick resume Counterexample 1C (live emitter bus switched before steal):
    let (_app_c, mut sim_c) = build_audio_sim(923);
    {
        let mut cfg = sim_c.world.resource_mut::<AudioConfig>();
        cfg.max_voices = 2;
        cfg.sfx_max_voices = 1;
        cfg.music_max_voices = 1;
    }
    {
        let mut store = sim_c.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "clip_a",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta::default(),
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "clip_b",
                Waveform::Triangle,
                220.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let e_c0 = sim_c.world.spawn();
    let e_c1 = sim_c.world.spawn();
    for e in [e_c0, e_c1] {
        sim_c.world.insert(e, Transform::default());
    }
    sim_c.world.insert(
        e_c0,
        AudioEmitter {
            clip_id: 1,
            bus: AudioBus::Sfx,
            playing: false,
            spatial: false,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim_c.world.insert(
        e_c1,
        AudioEmitter {
            clip_id: 2,
            bus: AudioBus::Sfx,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    sim_c.step().unwrap();
    patch_saud_next_gen_and_seed(
        &mut sim_c.world.opaque_mut::<AudioStore>(),
        u64::MAX - 1,
        None,
    );
    sim_c.world.insert(
        e_c0,
        AudioEmitter {
            clip_id: 1,
            bus: AudioBus::Sfx,
            playing: true,
            spatial: false,
            priority: 100,
            ..AudioEmitter::default()
        },
    );
    sim_c.world.insert(
        e_c1,
        AudioEmitter {
            clip_id: 2,
            bus: AudioBus::Music,
            playing: true,
            spatial: false,
            looping: true,
            priority: 50,
            ..AudioEmitter::default()
        },
    );
    let clean_c = {
        let s = sim_c.snapshot();
        let (_, mut c) = build_audio_sim(923);
        c.restore(&s).unwrap();
        c
    };
    let pre_c = sim_c.world.opaque::<AudioStore>().to_bytes();
    let tel_c = sim_c.world.resource::<AudioTelemetry>().clone();
    assert_eq!(sim_c.step().unwrap_err().code, "E-AUDIO");
    assert_eq!(sim_c.world.opaque::<AudioStore>().to_bytes(), pre_c);
    assert_eq!(*sim_c.world.resource::<AudioTelemetry>(), tel_c);
    assert_audio_rng_unchanged_after_fail(&sim_c, &clean_c);

    // 5. Mutually-exclusive candidates at u64::MAX - 1 (max_starts_per_block = 1):
    //    `ea` consumes the sole start budget (`u64::MAX - 1`), so dead looping `eb` does NOT
    //    invoke `play()` -> exact dry-run succeeds without false rejection!
    let (_app_d, mut sim_d) = build_audio_sim(924);
    sim_d
        .world
        .resource_mut::<AudioConfig>()
        .max_starts_per_block = 1;
    {
        let mut store = sim_d.world.opaque_mut::<AudioStore>();
        store
            .register_procedural(
                ClipId(1),
                "clip_a",
                Waveform::Sine,
                440.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta::default(),
            )
            .unwrap();
        store
            .register_procedural(
                ClipId(2),
                "clip_b",
                Waveform::Triangle,
                220.0,
                1.0,
                AdsrEnv::default(),
                ClipMeta {
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
    }
    let e_d0 = sim_d.world.spawn();
    let e_d1 = sim_d.world.spawn();
    for e in [e_d0, e_d1] {
        sim_d.world.insert(e, Transform::default());
    }
    sim_d.world.insert(
        e_d0,
        AudioEmitter {
            clip_id: 1,
            playing: false,
            spatial: false,
            ..AudioEmitter::default()
        },
    );
    sim_d.world.insert(
        e_d1,
        AudioEmitter {
            clip_id: 2,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    let mut ev_cur_d = 0u64;
    sim_d.step().unwrap();
    let gd1 = drain_audio_events(&sim_d, &mut ev_cur_d)
        .iter()
        .find(|e| e.kind == AudioEventKind::Started && e.clip_id == 2)
        .unwrap()
        .voice_gen;
    {
        let mut store = sim_d.world.opaque_mut::<AudioStore>();
        assert!(store.state_mut().stop(VoiceHandle {
            slot: 0,
            generation: gd1,
        }));
        let mut scratch = MixScratch::new();
        for _ in 0..10 {
            store.state_mut().mix_block(&mut scratch, &mut NullSink);
        }
        assert_eq!(store.state().active_voice_count(), 0);
        patch_saud_next_gen_and_seed(&mut store, u64::MAX - 1, None);
    }
    sim_d.world.insert(
        e_d0,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            ..AudioEmitter::default()
        },
    );
    let _ = drain_audio_events(&sim_d, &mut ev_cur_d);
    sim_d.step().unwrap();
    assert!(
        drain_audio_events(&sim_d, &mut ev_cur_d)
            .iter()
            .any(|e| e.kind == AudioEventKind::Started
                && e.clip_id == 1
                && e.voice_gen == u64::MAX - 1)
    );
    assert_eq!(sim_d.world.opaque::<AudioStore>().state().stats.dropped, 0);
}

#[test]
fn issue_323_reused_audio_cursor_rebinds_cleanly_after_restore_and_clear() {
    use scrim_audio::{BLOCK_STEREO_SAMPLES, DrainStats, TAP_RING_BLOCKS, TapRing};

    struct BlockIndexRecorder {
        indices: Vec<u64>,
        samples: Vec<f32>,
    }
    impl AudioSink for BlockIndexRecorder {
        fn on_block(&mut self, block_index: u64, interleaved_stereo: &[f32; BLOCK_STEREO_SAMPLES]) {
            self.indices.push(block_index);
            self.samples.extend_from_slice(interleaved_stereo);
        }
    }

    let build_repro_sim = || {
        let mut app = App::new();
        app.tick_hz = 30;
        app.plugin(&PLUGIN);
        let sim = app.build(&Config::default()).unwrap();
        {
            let mut store = sim.world.opaque_mut::<AudioStore>();
            store
                .register_pcm(
                    ClipId(1),
                    "test",
                    SAMPLE_RATE_HZ,
                    (0..48_000)
                        .map(|i| (i % 81) as f32 * 0.002 - 0.08)
                        .collect(),
                    0,
                    48_000,
                    ClipMeta {
                        looping: true,
                        ..ClipMeta::default()
                    },
                )
                .unwrap();
            assert!(store.play(&Cue::new(1)).unwrap().is_some());
        }
        sim
    };

    // 1. Exact #323 reproduction: cursor at seq=6 -> restore -> step 1 tick (equal 6 blocks).
    let mut sim = build_repro_sim();
    let mut cursor = AudioCursor::new();
    sim.step().unwrap();
    let first = cursor.drain_sim(&sim, &mut VecSink::default()).unwrap();
    assert_eq!(
        first,
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(cursor.blocks_observed(), 6);

    let saved = sim.try_snapshot().unwrap();
    let saved_saud = sim.world.opaque::<AudioStore>().to_bytes();

    // Uninterrupted 1-tick and 2-tick continuations from the same snapshot point.
    let mut control_one = cursor.clone();
    let mut expected_one = VecSink::default();
    sim.step().unwrap();
    let ctrl1_stats = control_one.drain_sim(&sim, &mut expected_one).unwrap();
    assert_eq!(
        ctrl1_stats,
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(expected_one.frames(), 6 * BLOCK_SAMPLES);
    assert!(expected_one.samples.iter().any(|v| v.abs() > 0.001));
    let hash_after_one = sim.hash().unwrap();
    let saud_after_one = sim.world.opaque::<AudioStore>().to_bytes();

    let mut expected_two = expected_one.samples.clone();
    let mut second_tick_sink = VecSink::default();
    sim.step().unwrap();
    let ctrl2_stats = control_one.drain_sim(&sim, &mut second_tick_sink).unwrap();
    assert_eq!(
        ctrl2_stats,
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    expected_two.extend_from_slice(&second_tick_sink.samples);
    assert_eq!(expected_two.len(), 12 * BLOCK_STEREO_SAMPLES);

    // Restore and step 1 tick -> equal block count (6 == 6) must rebind and read all 6 blocks.
    sim.restore(&saved).unwrap();
    assert_eq!(sim.world.opaque::<AudioStore>().to_bytes(), saved_saud);
    sim.step().unwrap();

    let mut out = VecSink::default();
    let reused = cursor.drain_sim(&sim, &mut out).unwrap();
    assert_eq!(
        reused,
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(cursor.blocks_observed(), 12);
    assert_eq!(out.samples, expected_one.samples);

    let mut fresh = VecSink::default();
    let fresh_stats = AudioCursor::new().drain_sim(&sim, &mut fresh).unwrap();
    assert_eq!(fresh_stats, reused);
    assert_eq!(fresh.samples, expected_one.samples);
    assert_eq!(sim.hash().unwrap(), hash_after_one);
    assert_eq!(sim.world.opaque::<AudioStore>().to_bytes(), saud_after_one);

    // Second drain without stepping must read nothing and report zero misses.
    let mut empty_sink = VecSink::default();
    assert_eq!(
        cursor.drain_sim(&sim, &mut empty_sink).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );
    assert!(empty_sink.samples.is_empty());

    // Explicit reset re-reads the current ring and continues seamlessly on subsequent ticks.
    cursor.reset();
    assert_eq!(cursor.blocks_observed(), 0);
    let mut retry = VecSink::default();
    assert_eq!(
        cursor.drain_sim(&sim, &mut retry).unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(retry.samples, expected_one.samples);
    sim.step().unwrap();
    let mut next_tick = VecSink::default();
    assert_eq!(
        cursor.drain_sim(&sim, &mut next_tick).unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(next_tick.samples, second_tick_sink.samples);

    // 2. New ring with FEWER blocks than previous cursor position (seq=12 -> restored 6 blocks).
    assert_eq!(cursor.blocks_observed(), 12);
    sim.restore(&saved).unwrap();
    sim.step().unwrap();
    let mut fewer_out = VecSink::default();
    assert_eq!(
        cursor.drain_sim(&sim, &mut fewer_out).unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(fewer_out.samples, expected_one.samples);
    assert_eq!(
        cursor.drain_sim(&sim, &mut VecSink::default()).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );

    // 3. New ring with MORE blocks than previous cursor position (seq=6 -> restored 12 blocks).
    sim.restore(&saved).unwrap();
    sim.steps(2).unwrap();
    let mut more_out = VecSink::default();
    assert_eq!(
        cursor.drain_sim(&sim, &mut more_out).unwrap(),
        DrainStats {
            blocks_read: 12,
            blocks_missed: 0,
        }
    );
    assert_eq!(more_out.samples, expected_two);
    assert_eq!(
        cursor.drain_sim(&sim, &mut VecSink::default()).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );

    // 4. Empty ring drained immediately after restore before stepping, then stepped and drained.
    sim.restore(&saved).unwrap();
    assert_eq!(
        cursor.drain_sim(&sim, &mut VecSink::default()).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );
    sim.step().unwrap();
    let mut after_empty = VecSink::default();
    assert_eq!(
        cursor.drain_sim(&sim, &mut after_empty).unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(after_empty.samples, expected_one.samples);
    assert_eq!(
        cursor.drain_sim(&sim, &mut VecSink::default()).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );

    // 5. Overflowed new ring (> TAP_RING_BLOCKS written before drain): both a low-seq cursor
    //    (seq=6) and a high-seq cursor (seq >= 100 > total=75) must report exact blocks_missed == 11
    //    (at 30 Hz, 48_000 / 30 = 1600 frames = 6.25 blocks/tick; tick 1 leaves 64 residual frames
    //    in `saved`, so 12 steps mix 12 * 1600 + 64 = 19_264 frames = 75 blocks -> 75 - 64 = 11 missed).
    let mut high_seq_cursor = AudioCursor::new();
    {
        let mut sim_hi = build_repro_sim();
        for _ in 0..17 {
            sim_hi.step().unwrap();
            high_seq_cursor.drain_sim(&sim_hi, &mut NullSink).unwrap();
        }
        assert!(high_seq_cursor.blocks_observed() >= 100);
    }
    sim.restore(&saved).unwrap();
    sim.steps(12).unwrap();
    let expected_total = sim.world.opaque::<AudioStore>().tap_ring().total_written();
    assert_eq!(expected_total, 75);
    let expected_missed = expected_total - TAP_RING_BLOCKS as u64;
    assert_eq!(expected_missed, 11);

    let mut fresh_ov = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    let fresh_ov_stats = AudioCursor::new().drain_sim(&sim, &mut fresh_ov).unwrap();
    assert_eq!(
        fresh_ov_stats,
        DrainStats {
            blocks_read: TAP_RING_BLOCKS as u64,
            blocks_missed: expected_missed,
        }
    );

    let mut low_ov = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(cursor.drain_sim(&sim, &mut low_ov).unwrap(), fresh_ov_stats);
    assert_eq!(low_ov.indices, fresh_ov.indices);
    assert_eq!(low_ov.samples, fresh_ov.samples);

    let mut high_ov = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        high_seq_cursor.drain_sim(&sim, &mut high_ov).unwrap(),
        fresh_ov_stats
    );
    assert_eq!(high_ov.indices, fresh_ov.indices);
    assert_eq!(high_ov.samples, fresh_ov.samples);

    // 6. sync_to_ring before restore (both overflowed 75->6 and equal 6==6), AudioCursor::clone
    //    taken before restore, failed Sim::restore preserving attachment, never-drained Sim::hash
    //    parity, and AudioStore::PartialEq / clone / from_bytes epoch isolation.
    let mut never_drained = build_repro_sim();
    never_drained.steps(2).unwrap();
    assert_eq!(never_drained.hash().unwrap(), hash_after_one);

    let mut synced = AudioCursor::new();
    synced.sync_to_ring(sim.world.opaque::<AudioStore>().tap_ring());
    assert_eq!(
        synced.drain_sim(&sim, &mut VecSink::default()).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );
    sim.restore(&saved).unwrap();
    sim.step().unwrap();
    let mut synced_out = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        synced.drain_sim(&sim, &mut synced_out).unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(synced_out.indices, vec![6, 7, 8, 9, 10, 11]);
    assert_eq!(synced_out.samples, expected_one.samples);

    // Failed restore must leave the cursor attached so draining does not duplicate blocks.
    assert!(sim.restore(b"NOT_A_VALID_SNAPSHOT").is_err());
    assert_eq!(
        synced.drain_sim(&sim, &mut VecSink::default()).unwrap(),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );

    // Equal-count sync_to_ring (6 == 6) and cloned cursor taken before restore both rebind.
    let mut synced_eq = AudioCursor::new();
    synced_eq.sync_to_ring(sim.world.opaque::<AudioStore>().tap_ring());
    let mut cloned_before_restore = synced.clone();
    sim.restore(&saved).unwrap();
    sim.step().unwrap();
    let mut synced_eq_out = VecSink::default();
    assert_eq!(
        synced_eq.drain_sim(&sim, &mut synced_eq_out).unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(synced_eq_out.samples, expected_one.samples);
    let mut cloned_out = VecSink::default();
    assert_eq!(
        cloned_before_restore
            .drain_sim(&sim, &mut cloned_out)
            .unwrap(),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(cloned_out.samples, expected_one.samples);

    // AudioStore::PartialEq ignores tap_ring/epoch; AudioStore::clone and from_bytes isolate epochs.
    let store_a = sim.world.opaque::<AudioStore>().clone();
    let store_b = AudioStore::from_bytes(&store_a.to_bytes()).unwrap();
    assert_eq!(store_a, store_b);
    let mut store_cur = AudioCursor::new();
    assert_eq!(
        store_cur.drain_ring(store_a.tap_ring(), &mut NullSink),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    let store_a_clone = store_a.clone();
    assert_eq!(store_a, store_a_clone);
    assert_eq!(
        store_cur.drain_ring(store_a_clone.tap_ring(), &mut NullSink),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(
        store_cur.drain_ring(store_b.tap_ring(), &mut NullSink),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );

    // 7. Direct TapRing::clear (fewer/equal/more/overflow + sync_to_ring on empty & populated)
    //    and TapRing::clone epoch isolation.
    let make_block = |tag: f32| [tag; BLOCK_STEREO_SAMPLES];
    let mut ring = TapRing::new();
    let mut rc = AudioCursor::new();
    rc.sync_to_ring(&ring);
    assert_eq!(
        rc.drain_ring(&ring, &mut NullSink),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );
    for i in 0..4u64 {
        ring.push(100 + i, &make_block((i + 1) as f32 * 0.1));
    }
    let mut rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&ring, &mut rec),
        DrainStats {
            blocks_read: 4,
            blocks_missed: 0,
        }
    );
    assert_eq!(rec.indices, vec![100, 101, 102, 103]);

    // Clone gets a fresh independent epoch: draining the clone rebinds and reads its blocks.
    let mut cloned_ring = ring.clone();
    let mut clone_rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&cloned_ring, &mut clone_rec),
        DrainStats {
            blocks_read: 4,
            blocks_missed: 0,
        }
    );
    assert_eq!(clone_rec.indices, vec![100, 101, 102, 103]);
    // Divergent push on original ring vs clone: switching back rebinds cleanly.
    ring.push(104, &make_block(0.5));
    cloned_ring.push(999, &make_block(-0.5));
    let mut back_rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&ring, &mut back_rec),
        DrainStats {
            blocks_read: 5,
            blocks_missed: 0,
        }
    );
    assert_eq!(back_rec.indices, vec![100, 101, 102, 103, 104]);

    // Clear + equal count refill (5 == 5) after sync_to_ring.
    rc.sync_to_ring(&ring);
    ring.clear();
    for i in 0..5u64 {
        ring.push(200 + i, &make_block((i + 1) as f32 * 0.2));
    }
    let mut eq_rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&ring, &mut eq_rec),
        DrainStats {
            blocks_read: 5,
            blocks_missed: 0,
        }
    );
    assert_eq!(eq_rec.indices, vec![200, 201, 202, 203, 204]);
    assert_eq!(
        rc.drain_ring(&ring, &mut NullSink),
        DrainStats {
            blocks_read: 0,
            blocks_missed: 0,
        }
    );

    // Clear + fewer refill (2 < 5).
    ring.clear();
    for i in 0..2u64 {
        ring.push(300 + i, &make_block(0.3));
    }
    let mut less_rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&ring, &mut less_rec),
        DrainStats {
            blocks_read: 2,
            blocks_missed: 0,
        }
    );
    assert_eq!(less_rec.indices, vec![300, 301]);

    // Clear + more refill (6 > 2).
    ring.clear();
    for i in 0..6u64 {
        ring.push(400 + i, &make_block(0.4));
    }
    let mut more_rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&ring, &mut more_rec),
        DrainStats {
            blocks_read: 6,
            blocks_missed: 0,
        }
    );
    assert_eq!(more_rec.indices, vec![400, 401, 402, 403, 404, 405]);

    // Clear + overflow (> TAP_RING_BLOCKS) reports exact blocks_missed.
    ring.clear();
    for i in 0..(TAP_RING_BLOCKS as u64 + 7) {
        ring.push(500 + i, &make_block(0.5));
    }
    let mut ov_rec = BlockIndexRecorder {
        indices: Vec::new(),
        samples: Vec::new(),
    };
    assert_eq!(
        rc.drain_ring(&ring, &mut ov_rec),
        DrainStats {
            blocks_read: TAP_RING_BLOCKS as u64,
            blocks_missed: 7,
        }
    );
    assert_eq!(ov_rec.indices.first(), Some(&507));
    assert_eq!(
        ov_rec.indices.last(),
        Some(&(500 + TAP_RING_BLOCKS as u64 + 6))
    );
}

#[test]
fn issue_353_clip_meta_priority_inheritance_overrides_and_saud_round_trip() {
    // 1. Constructor defaults and Cue::finite() preserve None vs Some(p).
    assert_eq!(Cue::default().priority, None);
    assert_eq!(Cue::new(1).priority, None);
    assert_eq!(Cue::spatial(1, Vec3::new(1.0, 0.0, 0.0)).priority, None);
    assert_eq!(Cue::new(1).with_priority(128).priority, Some(128));
    assert_eq!(Cue::new(1).finite().unwrap().priority, None);
    assert_eq!(
        Cue::new(1).with_priority(128).finite().unwrap().priority,
        Some(128)
    );

    // 2. Exact Issue #353 matrix across [250, 1], [1, 250], [200, 200], [0, 0],
    //    inherited vs explicit, fresh vs SAUD-restored, and Cue::new vs Cue::spatial.
    for priorities in [[250u8, 1], [1, 250], [200, 200], [0, 0]] {
        for explicit in [false, true] {
            for restore in [false, true] {
                for spatial in [false, true] {
                    let mut a = AudioState::new(7);
                    a.set_config(AudioConfig {
                        max_voices: 1,
                        ..Default::default()
                    })
                    .unwrap();
                    for (id, priority) in [1u32, 2].into_iter().zip(priorities) {
                        a.bank
                            .register_pcm(
                                ClipId(id),
                                format!("clip{id}"),
                                SAMPLE_RATE_HZ,
                                vec![0.125; 480],
                                0,
                                480,
                                ClipMeta {
                                    priority,
                                    ..Default::default()
                                },
                            )
                            .unwrap();
                    }
                    if restore {
                        a = AudioState::from_bytes(&a.to_bytes()).unwrap();
                    }
                    let make_cue = |id: u32, prio: u8| {
                        let c = if spatial {
                            Cue::spatial(id, Vec3::new(1.0, 0.0, -2.0))
                        } else {
                            Cue::new(id)
                        };
                        if explicit { c.with_priority(prio) } else { c }
                    };
                    let first = make_cue(1, priorities[0]);
                    let second = make_cue(2, priorities[1]);
                    let handle = a.play(&first).unwrap().unwrap();
                    let admitted = a.play(&second).unwrap().is_some();

                    let expect_steal = priorities[1] >= priorities[0];
                    assert_eq!(
                        a.is_voice_active(handle),
                        !expect_steal,
                        "priorities={priorities:?} explicit={explicit} restore={restore} spatial={spatial}"
                    );
                    assert_eq!(
                        admitted, expect_steal,
                        "priorities={priorities:?} explicit={explicit} restore={restore} spatial={spatial}"
                    );
                    assert_eq!(
                        a.stats.stolen,
                        u64::from(expect_steal),
                        "priorities={priorities:?} explicit={explicit} restore={restore} spatial={spatial}"
                    );
                    assert_eq!(
                        a.stats.drops_by_reason[DropReason::BusOrVoiceCap.index()],
                        u64::from(!expect_steal),
                        "priorities={priorities:?} explicit={explicit} restore={restore} spatial={spatial}"
                    );
                    // Post-competition SAUD snapshot round-trip remains exact.
                    assert_eq!(AudioState::from_bytes(&a.to_bytes()).unwrap(), a);
                }
            }
        }
    }

    // 3. Explicit Some(128) unambiguously overrides ClipMeta.priority both downward and upward.
    let make_override_state = || {
        let mut st = AudioState::new(353);
        st.set_config(AudioConfig {
            max_voices: 1,
            ..Default::default()
        })
        .unwrap();
        for (id, prio) in [(1u32, 250u8), (2, 180), (3, 100), (4, 10)] {
            st.bank
                .register_pcm(
                    ClipId(id),
                    format!("c{id}"),
                    SAMPLE_RATE_HZ,
                    vec![0.125; 480],
                    0,
                    480,
                    ClipMeta {
                        priority: prio,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        st
    };

    // 3a. Downward override: clip 1 (meta=250) played with Some(128) is stolen by clip 2 (meta=180).
    let mut st = make_override_state();
    let h1 = st.play(&Cue::new(1).with_priority(128)).unwrap().unwrap();
    assert!(st.play(&Cue::new(2)).unwrap().is_some());
    assert!(!st.is_voice_active(h1));
    assert_eq!(st.stats.stolen, 1);

    // 3b. Downward override: clip 2 (meta=180) active -> clip 1 with Some(128) is rejected,
    //     while clip 1 with None (inheriting 250) steals it.
    let mut st = make_override_state();
    let h2 = st.play(&Cue::new(2)).unwrap().unwrap();
    assert!(st.play(&Cue::new(1).with_priority(128)).unwrap().is_none());
    assert!(st.is_voice_active(h2));
    assert_eq!(st.stats.stolen, 0);
    assert_eq!(
        st.stats.drops_by_reason[DropReason::BusOrVoiceCap.index()],
        1
    );
    assert!(st.play(&Cue::new(1)).unwrap().is_some());
    assert!(!st.is_voice_active(h2));
    assert_eq!(st.stats.stolen, 1);

    // 3c. Upward override: clip 3 (meta=100) active -> clip 4 with None (meta=10) is rejected,
    //     while clip 4 with Some(128) steals it and then resists clip 3 (meta=100).
    let mut st = make_override_state();
    let h3 = st.play(&Cue::new(3)).unwrap().unwrap();
    assert!(st.play(&Cue::new(4)).unwrap().is_none());
    assert!(st.is_voice_active(h3));
    let h4 = st.play(&Cue::new(4).with_priority(128)).unwrap().unwrap();
    assert!(!st.is_voice_active(h3));
    assert!(st.is_voice_active(h4));
    assert!(st.play(&Cue::new(3)).unwrap().is_none());
    assert!(st.is_voice_active(h4));

    // 4. Per-clip ClipCap and per-bus BusOrVoiceCap obey inherited ClipMeta.priority and overrides.
    let mut st = AudioState::new(354);
    st.set_config(AudioConfig {
        max_voices: 8,
        music_max_voices: 1,
        ..Default::default()
    })
    .unwrap();
    st.bank
        .register_pcm(
            ClipId(10),
            "solo_sfx",
            SAMPLE_RATE_HZ,
            vec![0.1; 480],
            0,
            480,
            ClipMeta {
                bus: AudioBus::Sfx,
                priority: 200,
                max_instances: 1,
                ..Default::default()
            },
        )
        .unwrap();
    st.bank
        .register_pcm(
            ClipId(11),
            "music_hi",
            SAMPLE_RATE_HZ,
            vec![0.1; 480],
            0,
            480,
            ClipMeta {
                bus: AudioBus::Music,
                priority: 210,
                ..Default::default()
            },
        )
        .unwrap();
    st.bank
        .register_pcm(
            ClipId(12),
            "music_lo",
            SAMPLE_RATE_HZ,
            vec![0.1; 480],
            0,
            480,
            ClipMeta {
                bus: AudioBus::Music,
                priority: 60,
                ..Default::default()
            },
        )
        .unwrap();
    // ClipCap: inherited 200 survives explicit 128, but inherited 200 (200 >= 200) steals it.
    let s1 = st.play(&Cue::new(10)).unwrap().unwrap();
    assert!(st.play(&Cue::new(10).with_priority(128)).unwrap().is_none());
    assert_eq!(st.stats.drops_by_reason[DropReason::ClipCap.index()], 1);
    assert!(st.is_voice_active(s1));
    let s2 = st.play(&Cue::new(10)).unwrap().unwrap();
    assert!(!st.is_voice_active(s1));
    assert!(st.is_voice_active(s2));
    // Per-bus cap: Music clip 11 (meta=210) survives Music clip 12 (meta=60), while Sfx stays intact.
    let m1 = st.play(&Cue::new(11)).unwrap().unwrap();
    assert!(st.play(&Cue::new(12)).unwrap().is_none());
    assert!(st.is_voice_active(m1));
    assert!(st.is_voice_active(s2));
    assert_eq!(
        st.stats.drops_by_reason[DropReason::BusOrVoiceCap.index()],
        1
    );

    // 5. AudioEmitter concrete priority overrides ClipMeta.priority (including default 128).
    let (_app, mut sim) = build_audio_sim(355);
    sim.world.resource_mut::<AudioConfig>().max_voices = 1;
    sim.world.resource_mut::<AudioConfig>().sfx_max_voices = 1;
    {
        let mut store = sim.world.opaque_mut::<AudioStore>();
        store
            .register_pcm(
                ClipId(1),
                "high_clip_meta",
                SAMPLE_RATE_HZ,
                vec![0.1; 4800],
                0,
                4800,
                ClipMeta {
                    priority: 250,
                    looping: true,
                    ..Default::default()
                },
            )
            .unwrap();
        store
            .register_pcm(
                ClipId(2),
                "mid_clip_meta",
                SAMPLE_RATE_HZ,
                vec![0.1; 4800],
                0,
                4800,
                ClipMeta {
                    priority: 180,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    // Spawn AudioEmitter with default concrete priority = 128 referencing clip 1 (ClipMeta.priority = 250).
    let em = sim.world.spawn();
    sim.world.insert(em, Transform::default());
    sim.world.insert(
        em,
        AudioEmitter {
            clip_id: 1,
            playing: true,
            spatial: false,
            looping: true,
            ..AudioEmitter::default()
        },
    );
    sim.step().unwrap();
    assert_eq!(
        sim.world
            .opaque::<AudioStore>()
            .state()
            .active_voice_count(),
        1
    );
    // A one-shot Cue::new(2) inherits ClipMeta.priority = 180 > emitter's explicit 128 -> steals!
    {
        let mut store = sim.world.opaque_mut::<AudioStore>();
        assert!(store.play(&Cue::new(2)).unwrap().is_some());
        assert_eq!(store.state().stats.stolen, 1);
    }
}
