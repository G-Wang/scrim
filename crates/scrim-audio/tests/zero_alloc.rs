//! Dedicated zero-allocation steady-state proof for `scrim-audio`'s 48 kHz block mixer.
//!
//! Kept in its own integration test binary so the counting global allocator only
//! observes deterministic DSP mixing without concurrent test threads interfering.

use scrim_audio::{
    AdsrEnv, AudioCursor, AudioEventKind, AudioState, BLOCK_STEREO_SAMPLES, ClipId, ClipMeta, Cue,
    MAX_VOICES, MixScratch, NullSink, SAMPLE_RATE_HZ, TapRing, Waveform,
};
use scrim_core::glam::Vec3;
use scrim_math::dmath;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc_if_counting() {
    let _ = COUNTING.try_with(|counting| {
        if counting.get() {
            let _ = ALLOC_COUNT.try_with(|n| n.set(n.get().saturating_add(1)));
        }
    });
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc_if_counting();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc_if_counting();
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

fn measure_allocs(f: impl FnOnce()) -> usize {
    ALLOC_COUNT.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let guard = CountGuard;
    f();
    drop(guard);
    ALLOC_COUNT.with(Cell::get)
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
