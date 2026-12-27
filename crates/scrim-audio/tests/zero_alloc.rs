//! Dedicated zero-allocation steady-state proof for `scrim-audio`'s 48 kHz block mixer.
//!
//! Kept in its own integration test binary so the counting global allocator only
//! observes deterministic DSP mixing without concurrent test threads interfering.

use scrim_audio::{
    AdsrEnv, AudioEventKind, AudioState, ClipId, ClipMeta, Cue, MAX_VOICES, MixScratch, NullSink,
    SAMPLE_RATE_HZ, Waveform,
};
use scrim_core::glam::Vec3;
use scrim_math::dmath;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    f();
    COUNTING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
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
}
