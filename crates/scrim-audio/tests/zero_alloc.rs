//! Dedicated zero-allocation steady-state proof for `scrim-audio`'s 48 kHz block mixer.
//!
//! Kept in its own integration test binary so the counting global allocator only
//! observes deterministic DSP mixing without concurrent test threads interfering.

use scrim_audio::{
    AdsrEnv, AudioCursor, AudioEventKind, AudioState, BLOCK_STEREO_SAMPLES, ClipId, ClipMeta, Cue,
    DropReason, MAX_VOICES, MixScratch, NullSink, SAMPLE_RATE_HZ, TapRing, VecSink, Waveform,
};
use scrim_core::glam::Vec3;
use scrim_math::dmath;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static MAX_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocStats {
    count: usize,
    total_bytes: usize,
    max_single_bytes: usize,
}

#[inline]
fn record_alloc_if_counting(bytes: usize) {
    let _ = COUNTING.try_with(|counting| {
        if counting.get() {
            let _ = ALLOC_COUNT.try_with(|n| n.set(n.get().saturating_add(1)));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(bytes)));
            let _ = MAX_ALLOC_BYTES.try_with(|m| {
                if bytes > m.get() {
                    m.set(bytes);
                }
            });
        }
    });
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc_if_counting(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc_if_counting(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    // Records full `new_size` for both `total_bytes` and `max_single_bytes` so any
    // sample-sized growth or reallocation is caught regardless of prior capacity.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc_if_counting(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct CountGuard;

impl Drop for CountGuard {
    fn drop(&mut self) {
        COUNTING.with(|c| c.set(false));
    }
}

fn measure_alloc_stats(f: impl FnOnce()) -> AllocStats {
    ALLOC_COUNT.with(|n| n.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    MAX_ALLOC_BYTES.with(|m| m.set(0));
    COUNTING.with(|c| c.set(true));
    let guard = CountGuard;
    f();
    drop(guard);
    AllocStats {
        count: ALLOC_COUNT.with(Cell::get),
        total_bytes: ALLOC_BYTES.with(Cell::get),
        max_single_bytes: MAX_ALLOC_BYTES.with(Cell::get),
    }
}

fn measure_allocs(f: impl FnOnce()) -> usize {
    measure_alloc_stats(f).count
}

#[test]
fn steady_state_mix_block_performs_zero_heap_allocations() {
    let mut state = AudioState::new(77);
    state.config.max_voices = MAX_VOICES as u32;
    state.config.sfx_max_voices = MAX_VOICES as u32;
    state.config.max_starts_per_block = MAX_VOICES as u32;

    let loop_meta = ClipMeta {
        max_instances: MAX_VOICES as u32,
        looping: true,
        ..ClipMeta::default()
    };
    state
        .bank
        .register_procedural(
            ClipId(1),
            "tone",
            Waveform::Sine,
            330.0,
            10.0,
            AdsrEnv::default(),
            loop_meta,
        )
        .unwrap();
    state
        .bank
        .register_procedural(
            ClipId(2),
            "noise_occ",
            Waveform::Noise,
            440.0,
            10.0,
            AdsrEnv::default(),
            loop_meta,
        )
        .unwrap();
    let pcm: Vec<f32> = (0..512)
        .map(|i| 0.4 * dmath::sin((i as f32) * core::f32::consts::TAU / 64.0))
        .collect();
    state
        .bank
        .register_pcm(
            ClipId(3),
            "pcm_loop",
            SAMPLE_RATE_HZ,
            pcm,
            0,
            512,
            loop_meta,
        )
        .unwrap();
    // Short non-looping clip so mix_block emits AudioEventKind::Stopped inside the counted window.
    state
        .bank
        .register_procedural(
            ClipId(4),
            "short_oneshot",
            Waveform::Sine,
            880.0,
            0.015,
            AdsrEnv {
                attack_s: 0.002,
                decay_s: 0.0,
                sustain: 1.0,
                release_s: 0.005,
            },
            ClipMeta {
                max_instances: 8,
                looping: false,
                ..ClipMeta::default()
            },
        )
        .unwrap();

    // Populate Sine + Noise + occluded Pcm voices
    for i in 0..20usize {
        let ang = core::f32::consts::TAU * (i as f32) / 20.0;
        let (s, c) = dmath::sin_cos(ang);
        let cid = match i % 3 {
            0 => 1,
            1 => 2,
            _ => 3,
        };
        let mut cue = Cue::spatial(cid, Vec3::new(c * 3.0, 0.0, s * 3.0));
        cue.gain = 0.04;
        cue.occlusion = if i % 2 == 0 { 0.45 } else { 0.0 };
        cue.looping = Some(true);
        state.play(&cue).unwrap().unwrap();
    }

    let mut scratch = MixScratch::new();
    let mut sink = NullSink;
    // Warm up 1 block & drain startup events (drain_events MUST preserve Vec capacity).
    state.mix_block(&mut scratch, &mut sink);
    let _ = state.drain_events();

    // Queue a short one-shot (will finish & emit Stopped during mixing) AND trigger a loud voice
    // (will emit Clipped during mixing), plus force a steal to create a live DeclickTail.
    let mut oneshot = Cue::new(4);
    oneshot.gain = 0.2;
    oneshot.priority = 240;
    oneshot.looping = Some(false);
    state.play(&oneshot).unwrap().unwrap();

    let mut loud = Cue::new(1);
    loud.gain = 3.0;
    loud.priority = 250;
    loud.looping = Some(true);
    let loud_vh = state.play(&loud).unwrap().unwrap();
    let _ = state.drain_events();

    // Force a voice steal -> spawns a live DeclickTail before entering the counted loop.
    state.config.max_voices = state.active_voice_count();
    let mut stealer = Cue::new(1);
    stealer.gain = 0.05;
    stealer.priority = 255;
    stealer.looping = Some(true);
    state.play(&stealer).unwrap().unwrap();
    let _ = state.drain_events();

    let allocs = measure_allocs(|| {
        for _ in 0..64 {
            state.mix_block(&mut scratch, &mut sink);
        }
    });
    assert_eq!(
        allocs, 0,
        "mix_block across Sine/Noise/Pcm/LPF/DeclickTail/Stopped/Clipped must allocate 0 bytes, observed {allocs}"
    );
    let evs = state.drain_events();
    assert!(
        evs.iter().any(|e| e.kind == AudioEventKind::Stopped),
        "expected Stopped event during zero-alloc window"
    );
    assert!(
        evs.iter().any(|e| e.kind == AudioEventKind::Clipped),
        "expected Clipped event during zero-alloc window"
    );
    assert!(state.is_voice_active(loud_vh));

    // Also prove a SAUD-restored AudioState performs 0 heap allocations in mix_block
    // (including when emitting Clipped/Stopped events).
    let snap = state.to_bytes();
    let mut restored = AudioState::from_bytes(&snap).unwrap();
    restored.config.max_voices = MAX_VOICES as u32;
    let mut oneshot2 = Cue::new(4);
    oneshot2.gain = 0.2;
    oneshot2.looping = Some(false);
    restored.play(&oneshot2).unwrap().unwrap();
    let _ = restored.drain_events();

    let restored_allocs = measure_allocs(|| {
        for _ in 0..64 {
            restored.mix_block(&mut scratch, &mut sink);
        }
    });
    assert_eq!(
        restored_allocs, 0,
        "SAUD-restored AudioState mix_block must allocate 0 bytes, observed {restored_allocs}"
    );
    let rev = restored.drain_events();
    assert!(rev.iter().any(|e| e.kind == AudioEventKind::Stopped));
    assert!(rev.iter().any(|e| e.kind == AudioEventKind::Clipped));

    // Prove TapRing::push + AudioCursor::drain_ring allocate 0 bytes in steady state,
    // when switching between live rings, and when rebinding after the previous TapRing
    // was dropped (upgrade() == None, matching Sim::restore).
    let mut ring_a = Box::new(TapRing::new());
    let mut ring_b = Some(Box::new(TapRing::new()));
    let mut ring_c = Box::new(TapRing::new());
    let mut cursor = AudioCursor::new();
    let block = [0.125f32; BLOCK_STEREO_SAMPLES];
    ring_a.push(0, &block);
    assert_eq!(cursor.drain_ring(&ring_a, &mut sink).blocks_read, 1);

    let drain_allocs = measure_allocs(|| {
        for i in 1..32u64 {
            ring_a.push(i, &block);
            let st = cursor.drain_ring(&ring_a, &mut sink);
            assert_eq!(st.blocks_read, 1);
            assert_eq!(st.blocks_missed, 0);
        }
        let rb = ring_b.as_mut().unwrap();
        rb.push(0, &block);
        let rebound_live = cursor.drain_ring(rb, &mut sink);
        assert_eq!(rebound_live.blocks_read, 1);
        assert_eq!(rebound_live.blocks_missed, 0);
        // Drop the previously attached TapRing before draining ring_c so ring_epoch.upgrade()
        // returns None and overwrites the expired Weak<()> inside the zero-alloc window.
        drop(ring_b.take());
        ring_c.push(0, &block);
        let rebound_dropped = cursor.drain_ring(&ring_c, &mut sink);
        assert_eq!(rebound_dropped.blocks_read, 1);
        assert_eq!(rebound_dropped.blocks_missed, 0);
    });
    assert_eq!(
        drain_allocs, 0,
        "TapRing::push and AudioCursor::drain_ring (steady-state + live/dropped epoch rebind) must allocate 0 bytes, observed {drain_allocs}"
    );
}

#[test]
fn counting_allocator_isolates_measured_thread_from_background_allocations() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // Real allocations on the measured thread are still observed (alloc + realloc).
    let observed = measure_allocs(|| {
        let mut v = Vec::with_capacity(4);
        v.extend_from_slice(&[1u64, 2, 3, 4, 5, 6, 7, 8]);
        std::hint::black_box(&v);
    });
    assert!(
        observed >= 2,
        "expected CountingAlloc to record alloc + realloc on measured thread, observed {observed}"
    );

    // Concurrent allocations on another thread must never pollute the measured thread.
    let stop = Arc::new(AtomicBool::new(false));
    let bg_allocs = Arc::new(AtomicUsize::new(0));
    let stop2 = Arc::clone(&stop);
    let bg_allocs2 = Arc::clone(&bg_allocs);
    let bg = std::thread::spawn(move || {
        while !stop2.load(Ordering::Acquire) {
            let v: Vec<u8> = vec![7u8; 256];
            std::hint::black_box(&v);
            bg_allocs2.fetch_add(1, Ordering::Release);
        }
    });
    while bg_allocs.load(Ordering::Acquire) == 0 {
        std::thread::yield_now();
    }
    let before = bg_allocs.load(Ordering::Acquire);
    let cross_thread = measure_allocs(|| {
        // Wait inside the counted window until >= 10 off-thread allocations occur.
        while bg_allocs.load(Ordering::Acquire).saturating_sub(before) < 10 {
            std::hint::spin_loop();
        }
    });
    stop.store(true, Ordering::Release);
    bg.join().unwrap();
    assert_eq!(
        cross_thread, 0,
        "background thread allocations must not affect measured thread, observed {cross_thread}"
    );
}

#[test]
fn issue_325_audio_state_play_never_clones_pcm_buffer_across_all_paths() {
    use scrim_audio::BLOCK_SAMPLES;

    const SMALL_LEN: usize = 1_024;
    const MID_LEN: usize = 96_000;
    const LARGE_LEN: usize = 1_048_576; // 4 MiB of f32 samples (supported per-clip limit)
    const LARGE_PCM_BYTES: usize = LARGE_LEN * core::mem::size_of::<f32>();

    // Non-vacuous self-check: confirm measure_alloc_stats observes a sample-sized Vec<f32> clone.
    let sentinel_src = vec![0.125f32; LARGE_LEN];
    let sentinel_stats = measure_alloc_stats(|| {
        let cloned = sentinel_src.clone();
        std::hint::black_box(&cloned);
    });
    assert!(
        sentinel_stats.max_single_bytes >= LARGE_PCM_BYTES,
        "CountingAlloc must observe a {LARGE_PCM_BYTES}-byte Vec<f32> clone, got {sentinel_stats:?}"
    );
    drop(sentinel_src);

    // Precompute a 256-sample non-zero cycle so generating 1M-sample PCM fixtures is instant.
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        // Offset by +0.2 so index 0 and every sample near block boundaries are non-zero.
        *slot = 0.2 + 0.25 * dmath::sin((i as f32) * core::f32::consts::TAU / 256.0);
    }
    let make_pcm = |len: usize| -> Vec<f32> { (0..len).map(|i| lut[i & 255]).collect() };

    let lengths = [SMALL_LEN, MID_LEN, LARGE_LEN];
    // 120-byte clip names (within MAX_CLIP_NAME_BYTES = 128) so max_single_bytes < 100
    // rejects both PCM sample cloning and clip-name String cloning.
    let long_name_suffix = "_".repeat(115);

    // 1. Exact #325 repro: CulledRange across 1_024 / 96_000 / 1_048_576 samples.
    let mut audio = AudioState::new(1);
    for (id, len) in lengths.into_iter().enumerate() {
        audio
            .bank
            .register_pcm(
                ClipId(id as u32),
                format!("size{id}{long_name_suffix}"),
                SAMPLE_RATE_HZ,
                make_pcm(len),
                0,
                len as u32,
                ClipMeta::default(),
            )
            .unwrap();
    }

    let mut cull_stats = [AllocStats {
        count: 0,
        total_bytes: 0,
        max_single_bytes: 0,
    }; 3];
    for (id, slot) in cull_stats.iter_mut().enumerate() {
        let cue = Cue::spatial(id as u32, Vec3::X * 250.0);
        *slot = measure_alloc_stats(|| {
            for _ in 0..128 {
                assert!(audio.play(std::hint::black_box(&cue)).unwrap().is_none());
            }
        });
        let events = audio.drain_events();
        assert_eq!(events.len(), 128);
        assert!(events.iter().all(|e| e.kind == AudioEventKind::Dropped
            && e.clip_id == id as u32
            && e.drop_reason == DropReason::CulledRange));
        assert_eq!(audio.active_voice_count(), 0);
        assert!(
            slot.max_single_bytes < 100,
            "CulledRange must never allocate 120-byte clip name or PCM buffer (len={}), got {slot:?}",
            lengths[id]
        );
    }
    assert_eq!(
        cull_stats[0], cull_stats[1],
        "CulledRange allocations must be invariant between 1_024 and 96_000 samples"
    );
    assert_eq!(
        cull_stats[0], cull_stats[2],
        "CulledRange allocations must be invariant between 1_024 and 1_048_576 samples"
    );

    // 2. Cooldown, StartBudget, ClipCap (normal; lowered ClipCap covered by mixer::tests),
    //    global & per-bus BusOrVoiceCap (normal & lowered), NonFiniteCue, and UnknownClip
    //    must allocate identically across 1_024 / 96_000 / 1_048_576 samples (zero PCM cloning).
    let assert_drop_invariant_across_lengths =
        |meta: ClipMeta,
         setup: &dyn Fn(&mut AudioState, u32),
         drop_cue: &dyn Fn(u32) -> Cue,
         expected_reason: DropReason| {
            let mut results = [AllocStats {
                count: 0,
                total_bytes: 0,
                max_single_bytes: 0,
            }; 3];
            for (idx, clip_len) in lengths.into_iter().enumerate() {
                let mut st = AudioState::new(9);
                st.bank
                    .register_pcm(
                        ClipId(10),
                        format!("clip_{long_name_suffix}"),
                        SAMPLE_RATE_HZ,
                        make_pcm(clip_len),
                        0,
                        clip_len as u32,
                        meta,
                    )
                    .unwrap();
                setup(&mut st, 10);
                let _ = st.drain_events();
                let cue = drop_cue(10);
                let stats = measure_alloc_stats(|| {
                    assert!(st.play(std::hint::black_box(&cue)).unwrap().is_none());
                });
                let evs = st.drain_events();
                assert_eq!(evs.len(), 1);
                assert_eq!(evs[0].kind, AudioEventKind::Dropped);
                assert_eq!(evs[0].drop_reason, expected_reason);
                assert!(
                    stats.max_single_bytes < 100,
                    "{expected_reason:?} must never clone 120-byte clip name or PCM buffer (len={clip_len}), got {stats:?}"
                );
                results[idx] = stats;
            }
            assert_eq!(
                results[0], results[1],
                "{expected_reason:?} allocations differed between {SMALL_LEN} and {MID_LEN}"
            );
            assert_eq!(
                results[0], results[2],
                "{expected_reason:?} allocations differed between {SMALL_LEN} and {LARGE_LEN}"
            );
        };

    // 2a. Cooldown
    assert_drop_invariant_across_lengths(
        ClipMeta {
            cooldown_s: 1.0,
            ..ClipMeta::default()
        },
        &|st, cid| {
            assert!(st.play(&Cue::new(cid)).unwrap().is_some());
        },
        &Cue::new,
        DropReason::Cooldown,
    );

    // 2b. StartBudget
    assert_drop_invariant_across_lengths(
        ClipMeta::default(),
        &|st, cid| {
            st.config.max_starts_per_block = 1;
            assert!(st.play(&Cue::new(cid)).unwrap().is_some());
        },
        &Cue::new,
        DropReason::StartBudget,
    );

    // 2c. ClipCap (max_instances reached with higher-priority voice)
    assert_drop_invariant_across_lengths(
        ClipMeta {
            max_instances: 1,
            ..ClipMeta::default()
        },
        &|st, cid| {
            let mut hi = Cue::new(cid);
            hi.priority = 200;
            assert!(st.play(&hi).unwrap().is_some());
        },
        &|cid| {
            let mut lo = Cue::new(cid);
            lo.priority = 100;
            lo
        },
        DropReason::ClipCap,
    );

    // 2d. Global BusOrVoiceCap (normal cap reached + dynamically lowered cap)
    for lowered in [false, true] {
        assert_drop_invariant_across_lengths(
            ClipMeta::default(),
            &|st, cid| {
                st.config.max_voices = 2;
                let mut hi = Cue::new(cid);
                hi.priority = 200;
                assert!(st.play(&hi).unwrap().is_some());
                assert!(st.play(&hi).unwrap().is_some());
                if lowered {
                    st.config.max_voices = 1;
                }
            },
            &|cid| {
                let mut lo = Cue::new(cid);
                lo.priority = 100;
                lo
            },
            DropReason::BusOrVoiceCap,
        );
    }

    // 2e. Per-bus BusOrVoiceCap (`sfx_max_voices`, normal + dynamically lowered, global headroom > 2)
    for lowered in [false, true] {
        assert_drop_invariant_across_lengths(
            ClipMeta::default(),
            &|st, cid| {
                st.config.max_voices = 8;
                st.config.sfx_max_voices = 2;
                let mut hi = Cue::new(cid);
                hi.priority = 200;
                assert!(st.play(&hi).unwrap().is_some());
                assert!(st.play(&hi).unwrap().is_some());
                if lowered {
                    st.config.sfx_max_voices = 1;
                }
            },
            &|cid| {
                let mut lo = Cue::new(cid);
                lo.priority = 100;
                lo
            },
            DropReason::BusOrVoiceCap,
        );
    }

    // 2f. NonFiniteCue and UnknownClip
    assert_drop_invariant_across_lengths(
        ClipMeta::default(),
        &|_, _| {},
        &|cid| {
            let mut bad = Cue::new(cid);
            bad.gain = f32::NAN;
            bad
        },
        DropReason::NonFiniteCue,
    );
    assert_drop_invariant_across_lengths(
        ClipMeta::default(),
        &|_, _| {},
        &|_| Cue::new(999_999),
        DropReason::UnknownClip,
    );

    // 3. Admitted play: cold cooldown insert allocates identically for SMALL_LEN vs LARGE_LEN
    //    (count == 1, zero name/PCM clone), and steady-state admitted play + priority voice steal
    //    (with a non-zero active victim populating a DeclickTail) allocates literally 0 bytes.
    let measure_first_admit = |len: usize| -> (AudioState, AllocStats) {
        let mut st = AudioState::new(42);
        st.config.max_voices = 2;
        st.config.max_starts_per_block = 8;
        st.bank
            .register_pcm(
                ClipId(99),
                format!("huge_{long_name_suffix}"),
                SAMPLE_RATE_HZ,
                make_pcm(len),
                0,
                len as u32,
                ClipMeta {
                    max_instances: 4,
                    default_gain: 0.5,
                    looping: true,
                    ..ClipMeta::default()
                },
            )
            .unwrap();
        let mut cue_low = Cue::new(99);
        cue_low.priority = 10;
        cue_low.fade_in_s = 0.0;
        let stats = measure_alloc_stats(|| {
            let vh = st.play(std::hint::black_box(&cue_low)).unwrap().unwrap();
            assert_eq!(vh.slot, 0);
            assert_eq!(vh.generation, 1);
        });
        (st, stats)
    };
    let (_live_small, first_small) = measure_first_admit(SMALL_LEN);
    let (mut live, first_large) = measure_first_admit(LARGE_LEN);
    assert_eq!(
        first_small, first_large,
        "cold admitted play must be invariant to PCM length"
    );
    assert_eq!(
        first_large.count, 1,
        "cold admitted play must allocate only the single cooldown BTreeMap node (no name/PCM clone), got {first_large:?}"
    );
    assert!(first_large.max_single_bytes < 512);
    let _ = live.drain_events();

    // Mix 1 block before stealing so slot 0 has non-zero last_out_l/r and stealing populates a DeclickTail.
    let mut scratch = MixScratch::new();
    let mut pcm_sink = VecSink::default();
    live.mix_block(&mut scratch, &mut pcm_sink);
    assert_eq!(pcm_sink.samples.len(), BLOCK_STEREO_SAMPLES);
    // Closed-form sample-by-sample verification of the 4 MiB PCM clip (pan=0 -> cos(pi/4)=sin(pi/4), default_gain=0.5).
    let (sin_c, cos_c) = dmath::sin_cos(core::f32::consts::FRAC_PI_4);
    for i in 0..BLOCK_SAMPLES {
        let exp_l = lut[i & 255] * (0.5 * cos_c);
        let exp_r = lut[i & 255] * (0.5 * sin_c);
        assert!(
            (pcm_sink.samples[i * 2] - exp_l).abs() < 1e-6,
            "PCM sample L[{i}] mismatch: got {}, expected {exp_l}",
            pcm_sink.samples[i * 2]
        );
        assert!(
            (pcm_sink.samples[i * 2 + 1] - exp_r).abs() < 1e-6,
            "PCM sample R[{i}] mismatch: got {}, expected {exp_r}",
            pcm_sink.samples[i * 2 + 1]
        );
    }
    let live_snap = live.to_bytes();
    assert_eq!(AudioState::from_bytes(&live_snap).unwrap(), live);

    let mut cue_low = Cue::new(99);
    cue_low.priority = 10;
    let mut cue_high = Cue::new(99);
    cue_high.priority = 200;
    let steady_admit_and_steal = measure_alloc_stats(|| {
        let vh2 = live.play(std::hint::black_box(&cue_low)).unwrap().unwrap();
        assert_eq!(vh2.slot, 1);
        assert_eq!(vh2.generation, 2);
        // Voices full (2/2): steals oldest equal-lowest-priority slot 0 (with non-zero DeclickTail) at 0 bytes.
        let vh3 = live.play(std::hint::black_box(&cue_high)).unwrap().unwrap();
        assert_eq!(vh3.slot, 0);
        assert_eq!(vh3.generation, 3);
    });
    assert_eq!(
        steady_admit_and_steal,
        AllocStats {
            count: 0,
            total_bytes: 0,
            max_single_bytes: 0,
        },
        "steady-state admitted play and DeclickTail steal on a 4 MiB PCM clip must allocate 0 bytes"
    );
    let admit_evs = live.drain_events();
    assert_eq!(admit_evs.len(), 3);
    assert_eq!(admit_evs[0].kind, AudioEventKind::Started);
    assert_eq!(admit_evs[0].voice_gen, 2);
    assert_eq!(admit_evs[1].kind, AudioEventKind::Stolen);
    assert_eq!(admit_evs[1].voice_gen, 1);
    assert_eq!(admit_evs[2].kind, AudioEventKind::Started);
    assert_eq!(admit_evs[2].voice_gen, 3);

    // 4. Non-vacuous closed-form sample-by-sample verification of all three procedural ADSR
    //    entry stages (Attack, Decay, Sustain) individually + SAUD round-trip parity.
    //    At 20 Hz, Waveform::Square is identically +1.0 for the first 1,200 samples (> 256).
    let mut verify_procedural_env =
        |name: &str, env: AdsrEnv, expected_env: &dyn Fn(usize) -> f32| {
            let mut st = AudioState::new(7);
            st.bank
                .register_procedural(
                    ClipId(1),
                    name,
                    Waveform::Square,
                    20.0,
                    1.0,
                    env,
                    ClipMeta {
                        default_gain: 0.5,
                        ..ClipMeta::default()
                    },
                )
                .unwrap();
            let mut cue = Cue::new(1);
            cue.fade_in_s = 0.0;
            assert!(st.play(&cue).unwrap().is_some());
            let snap = st.to_bytes();
            let mut restored = AudioState::from_bytes(&snap).unwrap();
            assert_eq!(st, restored);

            let mut s_orig = VecSink::default();
            let mut s_rest = VecSink::default();
            st.mix_block(&mut scratch, &mut s_orig);
            restored.mix_block(&mut scratch, &mut s_rest);
            assert_eq!(s_orig.samples, s_rest.samples);
            assert_eq!(s_orig.samples.len(), BLOCK_STEREO_SAMPLES);
            for i in 0..BLOCK_SAMPLES {
                let amp = expected_env(i);
                let exp_l = amp * (0.5 * cos_c);
                let exp_r = amp * (0.5 * sin_c);
                assert!(
                    (s_orig.samples[i * 2] - exp_l).abs() < 1e-5,
                    "{name} sample L[{i}] mismatch: got {}, expected {exp_l}",
                    s_orig.samples[i * 2]
                );
                assert!(
                    (s_orig.samples[i * 2 + 1] - exp_r).abs() < 1e-5,
                    "{name} sample R[{i}] mismatch: got {}, expected {exp_r}",
                    s_orig.samples[i * 2 + 1]
                );
            }
        };

    // Attack: ramps up linearly from 1/480..=256/480 across block 0.
    verify_procedural_env(
        "attack",
        AdsrEnv {
            attack_s: 0.01, // 480 samples
            decay_s: 0.01,
            sustain: 0.5,
            release_s: 0.01,
        },
        &|i| (i as f32 + 1.0) / 480.0,
    );
    // Decay: skips attack, ramps down from 1.0 toward sustain=0.4 over 960 samples.
    verify_procedural_env(
        "decay",
        AdsrEnv {
            attack_s: 0.0,
            decay_s: 0.02, // 960 samples
            sustain: 0.4,
            release_s: 0.01,
        },
        &|i| 1.0 + (0.4 - 1.0) * ((i as f32 + 1.0) / 960.0),
    );
    // Sustain: skips attack & decay, holds constant sustain=0.75 from sample 0.
    verify_procedural_env(
        "sustain",
        AdsrEnv {
            attack_s: 0.0,
            decay_s: 0.0,
            sustain: 0.75,
            release_s: 0.01,
        },
        &|_| 0.75,
    );
}
