use scrim_core::{App, Config, Error, Reflect, Sim, Time, Transform};
use scrim_math::glam::{Quat, Vec3};
use scrim_stream::{
    AnchorSample, CellId, CellState, ChunkStreamer, MAX_CELL_DECLARED_BYTES,
    MAX_CELL_PAYLOAD_BYTES, MAX_EVICTION_HISTORY, MAX_SNAPSHOT_PAYLOAD_BYTES, StreamAnchor,
    StreamConfig, StreamEvent, StreamEventKind, StreamQaBudgets, StreamQaRecorder, StreamStore,
    StreamTelemetry, StreamTickStats,
};
use serde_json::json;

fn stream_app(tick_hz: u32) -> App {
    let mut app = App::new();
    app.tick_hz = tick_hz;
    app.plugin(&scrim_stream::PLUGIN);
    app
}

fn default_sim(app: &App) -> Sim {
    app.build(&Config::default()).expect("build stream sim")
}

fn run_assertion(
    app: &App,
    name: &str,
    sim: &Sim,
    params: serde_json::Value,
) -> Result<serde_json::Value, Error> {
    let a = app
        .assertion(name)
        .unwrap_or_else(|| panic!("missing assertion `{name}`"));
    (a.f)(sim, &params)
}

fn cell_payload(c: CellId, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    let seed = (c.x as u32).wrapping_mul(31).wrapping_add(c.z as u32);
    for (i, slot) in v.iter_mut().enumerate() {
        *slot = (seed.wrapping_add(i as u32) & 0xff) as u8;
    }
    v
}

#[test]
fn cell_id_aabb_distance_hysteresis_and_lookahead() {
    // 1. CellId mapping (floor semantics on negative coordinates) & corner AABB distance.
    assert_eq!(
        CellId::from_pos(Vec3::new(0.0, 10.0, 0.0), 64.0),
        Some(CellId::new(0, 0))
    );
    assert_eq!(
        CellId::from_pos(Vec3::new(-0.01, 0.0, -64.01), 64.0),
        Some(CellId::new(-1, -2))
    );
    assert_eq!(CellId::from_pos(Vec3::new(f32::NAN, 0.0, 0.0), 64.0), None);
    assert_eq!(CellId::from_pos(Vec3::ZERO, 0.0), None);

    let c0 = CellId::new(0, 0);
    // Everywhere inside [0, 64]x[0, 64], AABB distance to cell (0, 0) is strictly 0.0.
    assert_eq!(c0.dist_xz(Vec3::new(0.0, 0.0, 0.0), 64.0), 0.0);
    assert_eq!(c0.dist_xz(Vec3::new(63.99, 0.0, 63.99), 64.0), 0.0);
    assert!((c0.dist_xz(Vec3::new(74.0, 0.0, 32.0), 64.0) - 10.0).abs() < 1e-4);
    assert_eq!(CellId::new(0, 0).chebyshev_dist(CellId::new(-3, 5)), 5);

    // 2. Velocity lookahead prefetches ahead of a moving camera for zero pop-in after prewarm!
    let cfg = StreamConfig {
        cell_size_m: 32.0,
        visible_radius_m: 32.0,
        prefetch_radius_m: 64.0,
        evict_radius_m: 112.0,
        velocity_lookahead_s: 2.0,
        max_resident_bytes: 16 * 1024 * 1024,
        max_commit_bytes_per_tick: 2 * 1024 * 1024,
        max_inflight: 64,
        thrash_window_ticks: 60,
    };
    let mut streamer = ChunkStreamer::new(cfg.clone()).unwrap();

    // Prewarm initial ring before starting motion.
    let start = AnchorSample::new(Vec3::new(16.0, 0.0, 16.0), Vec3::new(20.0, 0.0, 0.0));
    streamer.update(&[start], 1.0 / 60.0, 0.0).unwrap();
    for req in streamer.take_pending_requests() {
        streamer
            .complete_load(req.cell, req.generation, 4096, cell_payload(req.cell, 64))
            .unwrap();
    }
    let pre = streamer.update(&[start], 1.0 / 60.0, 0.0).unwrap();
    assert!(
        pre.missing_visible_cells.is_empty(),
        "prewarmed visible ring must have zero pop-in: {:?}",
        pre.missing_visible_cells
    );

    // Now traverse 200m along +X at 20 m/s with 1-tick load latency: lookahead keeps pop-in at 0!
    let mut qa = StreamQaRecorder::new(StreamQaBudgets::from_config(&cfg));
    let mut pos = Vec3::new(16.0, 0.0, 16.0);
    let vel = Vec3::new(20.0, 0.0, 0.0);
    let dt = 1.0 / 30.0;
    for _ in 0..300 {
        pos += vel * dt;
        let stats = streamer
            .update(&[AnchorSample::new(pos, vel)], dt, 0.25)
            .unwrap();
        qa.record_tick(&stats);
        for req in streamer.take_pending_requests() {
            streamer
                .complete_load(req.cell, req.generation, 4096, cell_payload(req.cell, 64))
                .unwrap();
        }
    }
    let rep = qa.report();
    assert!(
        rep.passed(),
        "lookahead streaming traversal must pass all QA gates: {}",
        rep.to_json()
    );
    assert!(
        streamer.cell_state(CellId::new(0, 0)) == CellState::Unloaded,
        "origin cell far behind camera must be evicted"
    );

    // 3. Multi-anchor residency retains cells around anchor B even when anchor A walks far away.
    let mut multi = ChunkStreamer::new(cfg).unwrap();
    let a = AnchorSample::new(Vec3::new(16.0, 0.0, 16.0), Vec3::ZERO);
    let b = AnchorSample::new(Vec3::new(500.0, 0.0, 16.0), Vec3::ZERO);
    multi.update(&[a, b], dt, 0.0).unwrap();
    for req in multi.take_pending_requests() {
        multi
            .complete_load(req.cell, req.generation, 2048, vec![1; 16])
            .unwrap();
    }
    multi.update(&[a, b], dt, 0.0).unwrap();
    let b_cell = CellId::from_pos(b.pos, 32.0).unwrap();
    assert_eq!(multi.cell_state(b_cell), CellState::Ready);

    // Move anchor A very far away; anchor B keeps `b_cell` resident.
    let a_far = AnchorSample::new(Vec3::new(-800.0, 0.0, 16.0), Vec3::ZERO);
    multi.update(&[a_far, b], dt, 0.0).unwrap();
    assert_eq!(multi.cell_state(b_cell), CellState::Ready);
    assert_eq!(multi.cell_state(CellId::new(0, 0)), CellState::Unloaded);
}

#[test]
fn commit_budget_lru_eviction_stale_generations_and_drain() {
    // 1. Per-tick commit budget spreads completed loads across ticks with zero hitch,
    //    and prioritizes visible cells over prefetch cells.
    let cfg = StreamConfig {
        cell_size_m: 32.0,
        visible_radius_m: 16.0,
        prefetch_radius_m: 48.0,
        evict_radius_m: 96.0,
        velocity_lookahead_s: 0.0,
        max_resident_bytes: 16 * 1024,
        max_commit_bytes_per_tick: 4 * 1024,
        max_inflight: 32,
        thrash_window_ticks: 30,
    };
    let mut s = ChunkStreamer::new(cfg.clone()).unwrap();
    let anchor = AnchorSample::new(Vec3::new(16.0, 0.0, 16.0), Vec3::ZERO);
    s.update(&[anchor], 1.0 / 60.0, 0.0).unwrap();
    let reqs = s.take_pending_requests();
    assert!(reqs.len() >= 5);
    for r in &reqs {
        assert!(
            s.complete_load(r.cell, r.generation, 2048, cell_payload(r.cell, 32))
                .unwrap()
        );
        // Duplicate completion for same (cell, generation) is ignored cleanly.
        assert!(
            !s.complete_load(r.cell, r.generation, 2048, cell_payload(r.cell, 32))
                .unwrap()
        );
    }

    let st1 = s.update(&[anchor], 1.0 / 60.0, 0.0).unwrap();
    assert_eq!(
        st1.commit_bytes, 4096,
        "budget allows exactly two 2 KiB cells per tick"
    );
    assert!(!st1.hitch_bytes);
    assert!(
        st1.committed_cells.contains(&CellId::new(0, 0)),
        "visible origin cell must commit ahead of prefetch ring"
    );
    assert!(st1.pending_commit_count > 0);

    // Step until all queued commits drain; memory pressure LRU keeps resident_bytes <= 16 KiB!
    for _ in 0..10 {
        let st = s.update(&[anchor], 1.0 / 60.0, 0.0).unwrap();
        assert!(
            st.resident_bytes <= cfg.max_resident_bytes,
            "LRU eviction must maintain resident_bytes={} <= {}",
            st.resident_bytes,
            cfg.max_resident_bytes
        );
    }

    // 2. Stale generation after cancellation is dropped cleanly (`Ok(false)`).
    let far = AnchorSample::new(Vec3::new(1000.0, 0.0, 1000.0), Vec3::ZERO);
    let st_far = s.update(&[far], 1.0 / 60.0, 0.0).unwrap();
    assert!(!st_far.evicted_cells.is_empty());
    let new_reqs = s.take_pending_requests();
    let first_far = new_reqs[0];
    // Move away again to cancel `first_far` before its completion arrives.
    let st_cancel = s.update(&[anchor], 1.0 / 60.0, 0.0).unwrap();
    assert!(st_cancel.cancelled_cells.contains(&first_far.cell));
    assert!(
        !s.complete_load(first_far.cell, first_far.generation, 2048, vec![0; 16])
            .unwrap(),
        "stale cancelled generation must be dropped cleanly"
    );

    // Invalid complete_load declared bytes < payload.len() fails with E-STREAM.
    let pending = s.pending_requests().to_vec();
    if let Some(p) = pending.first() {
        assert_eq!(
            s.complete_load(p.cell, p.generation, 4, vec![0; 16])
                .unwrap_err()
                .code,
            "E-STREAM"
        );
    }

    // 3. Oversized single chunk commits without livelocking and triggers W-STREAM-HITCH.
    let mut big = ChunkStreamer::new(cfg.clone()).unwrap();
    big.update(&[anchor], 1.0 / 60.0, 0.0).unwrap();
    let r0 = big.take_pending_requests()[0];
    big.complete_load(r0.cell, r0.generation, 8192, vec![7; 64])
        .unwrap();
    let st_big = big.update(&[anchor], 1.0 / 60.0, 0.0).unwrap();
    assert_eq!(st_big.committed_cells, vec![r0.cell]);
    assert!(
        st_big.hitch_bytes,
        "8 KiB chunk > 4 KiB budget must flag hitch"
    );

    // 4. check_drain catches leaked bytes before drain_all(), passes after drain_all().
    let mut qa_leak = StreamQaRecorder::new(StreamQaBudgets::from_config(&cfg));
    qa_leak.record_tick(&st_big);
    qa_leak.check_drain(&big);
    assert!(qa_leak.report().leaked_bytes >= 8192);
    assert!(!qa_leak.report().passed());

    big.drain_all();
    assert_eq!(big.resident_bytes(), 0);
    assert_eq!(big.ready_count(), 0);
    assert_eq!(big.inflight_count(), 0);
    let mut qa_clean = StreamQaRecorder::new(StreamQaBudgets::from_config(&cfg));
    qa_clean.check_drain(&big);
    assert_eq!(qa_clean.report().leaked_bytes, 0);
}

#[test]
fn qa_detectors_and_built_in_assertions_catch_planted_bugs() {
    let cfg = StreamConfig {
        cell_size_m: 32.0,
        visible_radius_m: 32.0,
        prefetch_radius_m: 64.0,
        evict_radius_m: 112.0,
        velocity_lookahead_s: 1.5,
        max_resident_bytes: 512 * 1024,
        max_commit_bytes_per_tick: 64 * 1024,
        max_inflight: 64,
        thrash_window_ticks: 60,
    };

    // 1. Clean prewarmed ECS streaming scenario passes ALL 4 built-in assertions!
    {
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg.clone();
        let cam = sim.world.spawn();
        sim.world
            .insert(cam, Transform::from_translation(Vec3::new(16.0, 0.0, 16.0)));
        sim.world.insert(
            cam,
            StreamAnchor::new().with_velocity(Vec3::new(10.0, 0.0, 0.0)),
        );

        // Prewarm opaque StreamStore directly before running the measured ECS ticks.
        {
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            store.streamer_mut().set_config(cfg.clone()).unwrap();
            let init = AnchorSample::new(Vec3::new(16.0, 0.0, 16.0), Vec3::new(10.0, 0.0, 0.0));
            store
                .streamer_mut()
                .update(&[init], 1.0 / 60.0, 0.0)
                .unwrap();
            for req in store.take_pending_requests() {
                store
                    .complete_load(req.cell, req.generation, 4096, cell_payload(req.cell, 32))
                    .unwrap();
            }
            // Commit all prewarmed cells across 2 budget ticks.
            store
                .streamer_mut()
                .update(&[init], 1.0 / 60.0, 0.0)
                .unwrap();
            store
                .streamer_mut()
                .update(&[init], 1.0 / 60.0, 0.0)
                .unwrap();
        }

        for _ in 0..60 {
            sim.world
                .try_column_mut::<Transform>()
                .unwrap()
                .get_mut(cam)
                .unwrap()
                .translation
                .x += 10.0 / 60.0;
            sim.step().unwrap();
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            for req in store.take_pending_requests() {
                store
                    .complete_load(req.cell, req.generation, 4096, cell_payload(req.cell, 32))
                    .unwrap();
            }
        }

        for name in [
            "stream::no_hitch",
            "stream::no_popin",
            "stream::no_thrash",
            "stream::within_memory_budget",
        ] {
            let res = run_assertion(&app, name, &sim, json!({})).unwrap();
            assert!(
                res["pass"].as_bool().unwrap(),
                "{name} must pass clean scenario: {res}"
            );
        }
    }

    // 2. Planted Bug A (Pop-in: cold camera starts in unloaded area) -> stream::no_popin FAILS!
    {
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg.clone();
        let cam = sim.world.spawn();
        sim.world.insert(cam, Transform::default());
        sim.world.insert(cam, StreamAnchor::new());
        sim.step().unwrap();
        let res = run_assertion(&app, "stream::no_popin", &sim, json!({})).unwrap();
        assert!(
            !res["pass"].as_bool().unwrap(),
            "expected pop-in failure: {res}"
        );
        assert!(res["has_popin"].as_bool().unwrap());
        assert_eq!(res["min_missing_dist_m"].as_f64().unwrap(), 0.0);
    }

    // 3. Planted Bug B (Hitch: oversized chunk > max_commit_bytes_per_tick) -> stream::no_hitch FAILS!
    {
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg.clone();
        let cam = sim.world.spawn();
        sim.world.insert(cam, Transform::default());
        sim.world.insert(cam, StreamAnchor::new());
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            let req = store.take_pending_requests()[0];
            store
                .complete_load(req.cell, req.generation, 128 * 1024, vec![1; 64])
                .unwrap();
        }
        sim.step().unwrap();
        let res = run_assertion(&app, "stream::no_hitch", &sim, json!({})).unwrap();
        assert!(
            !res["pass"].as_bool().unwrap(),
            "expected hitch failure: {res}"
        );
    }

    // 4. Planted Bug C (Thrash: jump past evict_radius_m and immediately back) -> stream::no_thrash FAILS!
    {
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg.clone();
        let cam = sim.world.spawn();
        sim.world.insert(cam, Transform::default());
        sim.world.insert(cam, StreamAnchor::new());
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            for req in store.take_pending_requests() {
                store
                    .complete_load(req.cell, req.generation, 4096, vec![2; 16])
                    .unwrap();
            }
        }
        sim.step().unwrap();
        // Jump far away -> evicts origin cells.
        sim.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(cam)
            .unwrap()
            .translation
            .x = 500.0;
        sim.step().unwrap();
        // Jump right back within thrash_window_ticks -> reloads evicted cells -> THRASH!
        sim.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(cam)
            .unwrap()
            .translation
            .x = 0.0;
        sim.step().unwrap();
        let res = run_assertion(&app, "stream::no_thrash", &sim, json!({})).unwrap();
        assert!(
            !res["pass"].as_bool().unwrap(),
            "expected thrash failure: {res}"
        );
    }

    // 5. Planted Bug D (Memory watermark exceeded by visible cells) -> stream::within_memory_budget FAILS!
    {
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        let mut tight = cfg.clone();
        tight.max_resident_bytes = 4096;
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = tight;
        let cam = sim.world.spawn();
        sim.world.insert(cam, Transform::default());
        sim.world.insert(cam, StreamAnchor::new());
        sim.step().unwrap();
        {
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            for req in store.take_pending_requests() {
                store
                    .complete_load(req.cell, req.generation, 4096, vec![3; 16])
                    .unwrap();
            }
        }
        sim.step().unwrap();
        let res = run_assertion(&app, "stream::within_memory_budget", &sim, json!({})).unwrap();
        assert!(
            !res["pass"].as_bool().unwrap(),
            "expected memory budget failure: {res}"
        );
    }

    // 6. Zero-sample & unknown-param non-vacuity checks.
    {
        let app = stream_app(60);
        let fresh = default_sim(&app);
        for name in [
            "stream::no_hitch",
            "stream::no_popin",
            "stream::no_thrash",
            "stream::within_memory_budget",
        ] {
            assert!(
                !run_assertion(&app, name, &fresh, json!({})).unwrap()["pass"]
                    .as_bool()
                    .unwrap(),
                "{name} must fail on zero steps"
            );
            assert_eq!(
                run_assertion(&app, name, &fresh, json!({ "bogus": 1 }))
                    .unwrap_err()
                    .code,
                "E-PATH"
            );
        }
    }
}

#[test]
fn checkpoint_codec_dos_guards_snapshot_restore_pause_and_validation() {
    // 1. Full ChunkStreamer binary checkpoint round-trip (resident payloads + pending + completed + thrash).
    let cfg = StreamConfig {
        cell_size_m: 32.0,
        visible_radius_m: 32.0,
        prefetch_radius_m: 64.0,
        evict_radius_m: 96.0,
        velocity_lookahead_s: 1.0,
        max_resident_bytes: 1024 * 1024,
        max_commit_bytes_per_tick: 4096,
        max_inflight: 16,
        thrash_window_ticks: 60,
    };
    let mut s = ChunkStreamer::new(cfg.clone()).unwrap();
    let a0 = AnchorSample::new(Vec3::new(16.0, 0.0, 16.0), Vec3::ZERO);
    s.update(&[a0], 1.0 / 60.0, 0.0).unwrap();
    let reqs = s.take_pending_requests();
    // Complete first 3 loads (2 commit immediately, 1 stays in completed_queue!), leave rest pending.
    for r in reqs.iter().take(3) {
        s.complete_load(r.cell, r.generation, 2048, cell_payload(r.cell, 40))
            .unwrap();
    }
    s.update(&[a0], 1.0 / 60.0, 0.0).unwrap();
    // Leave at least one ready cell, one pending commit, and one loading request!
    assert!(s.ready_count() > 0);
    assert!(s.pending_commit_count() > 0);
    assert!(s.inflight_count() > 0);

    let bytes = s.to_bytes();
    let rt = ChunkStreamer::from_bytes(&bytes).expect("decode ChunkStreamer checkpoint");
    assert_eq!(rt, s);
    assert_eq!(rt.to_bytes(), bytes);
    assert_eq!(rt.state_hash(), s.state_hash());

    // DoS & corruption guards (all E-SNAPSHOT before allocating).
    assert_eq!(
        ChunkStreamer::from_bytes(&[]).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        ChunkStreamer::from_bytes(&bad_magic).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut trailing = bytes.clone();
    trailing.push(0xaa);
    assert_eq!(
        ChunkStreamer::from_bytes(&trailing).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(
        ChunkStreamer::from_bytes(&bytes[..bytes.len() - 4])
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    // Tampered header resident_bytes mismatch must fail with E-SNAPSHOT.
    let mut bad_res = bytes.clone();
    // Offset: 4(magic) + 4(ver) + 48(config) + 8(tick) + 8(next_gen) = 72..80
    bad_res[72] ^= 0x01;
    assert_eq!(
        ChunkStreamer::from_bytes(&bad_res).unwrap_err().code,
        "E-SNAPSHOT"
    );
    // Tiny DoS buffer claiming 100,000 cells must fail cleanly before allocating.
    let mut dos = bytes[..80].to_vec();
    dos.extend_from_slice(&100_000u32.to_le_bytes());
    assert_eq!(
        ChunkStreamer::from_bytes(&dos).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 2. App::describe exposes all stream types & system.
    let app = stream_app(60);
    let schema = app.describe(&Default::default()).unwrap().to_string();
    for needle in [
        "stream_anchor",
        "stream_config",
        "stream_telemetry",
        "stream_event",
        "stream::step",
    ] {
        assert!(schema.contains(needle), "describe missing `{needle}`");
    }

    // 3. Mid-run ECS Sim::snapshot() / Sim::restore() bit-exact parity!
    let step_with_loader =
        |sim: &mut Sim, cam: scrim_core::Entity, n: u32| -> Vec<StreamEventKind> {
            let mut ev_cursor = 0u64;
            let mut kinds = Vec::new();
            for _ in 0..n {
                sim.world
                    .try_column_mut::<Transform>()
                    .unwrap()
                    .get_mut(cam)
                    .unwrap()
                    .translation
                    .x += 12.0 / 60.0;
                sim.step().unwrap();
                {
                    let evs = sim.world.try_events::<StreamEvent>().unwrap();
                    for e in evs.read_from(&mut ev_cursor) {
                        kinds.push(e.kind);
                    }
                }
                let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
                let reqs = store.take_pending_requests();
                for req in reqs {
                    store
                        .complete_load(req.cell, req.generation, 2048, cell_payload(req.cell, 48))
                        .unwrap();
                }
            }
            kinds
        };

    let setup = |sim: &mut Sim| {
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg.clone();
        let cam = sim.world.spawn();
        sim.world.insert(cam, Transform::default());
        sim.world.insert(
            cam,
            StreamAnchor::new().with_velocity(Vec3::new(12.0, 0.0, 0.0)),
        );
        cam
    };

    let mut full = default_sim(&app);
    let cam_full = setup(&mut full);
    let kinds = step_with_loader(&mut full, cam_full, 60);
    assert!(kinds.contains(&StreamEventKind::LoadRequested));
    assert!(kinds.contains(&StreamEventKind::Committed));

    let mut split = default_sim(&app);
    let cam_split = setup(&mut split);
    step_with_loader(&mut split, cam_split, 30);
    let snap = split.snapshot();
    let mut restored = default_sim(&app);
    restored.restore(&snap).unwrap();
    assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
    step_with_loader(&mut restored, cam_split, 30);
    assert_eq!(restored.hash().unwrap(), full.hash().unwrap());

    // 4. Pause preservation (`dt == 0.0`): valid state untouched, invalid configs/anchors STILL rejected!
    let tel_before = full
        .world
        .try_resource::<StreamTelemetry>()
        .unwrap()
        .clone();
    let state_before = full.world.try_opaque::<StreamStore>().unwrap().to_bytes();
    full.world.try_resource_mut::<Time>().unwrap().paused = true;
    full.steps(5).unwrap();
    assert_eq!(
        *full.world.try_resource::<StreamTelemetry>().unwrap(),
        tel_before
    );
    assert_eq!(
        full.world.try_opaque::<StreamStore>().unwrap().to_bytes(),
        state_before
    );

    // Changing cell_size_m while cells are resident fails loudly with E-STREAM even while paused!
    full.world
        .try_resource_mut::<StreamConfig>()
        .unwrap()
        .cell_size_m = 48.0;
    assert_eq!(full.step().unwrap_err().code, "E-STREAM");

    // StreamAnchor without Transform fails with E-STREAM even while paused.
    {
        let mut bad = default_sim(&app);
        bad.world.try_resource_mut::<Time>().unwrap().paused = true;
        let e = bad.world.spawn();
        bad.world.insert(e, StreamAnchor::new());
        assert_eq!(bad.step().unwrap_err().code, "E-STREAM");
    }

    // Non-unit Transform::scale fails with E-STREAM.
    {
        let mut bad = default_sim(&app);
        let e = bad.world.spawn();
        bad.world.insert(
            e,
            Transform {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::splat(2.0),
            },
        );
        bad.world.insert(e, StreamAnchor::new());
        assert_eq!(bad.step().unwrap_err().code, "E-STREAM");
    }

    // Hysteresis violation (`evict_radius_m <= prefetch_radius_m`) and excessive ring radius fail with E-STREAM.
    {
        let bad_cfg = StreamConfig {
            evict_radius_m: StreamConfig::default().prefetch_radius_m,
            ..StreamConfig::default()
        };
        assert_eq!(bad_cfg.validate().unwrap_err().code, "E-STREAM");

        let huge_ring = StreamConfig {
            cell_size_m: 1.0,
            prefetch_radius_m: 500.0,
            evict_radius_m: 600.0,
            ..StreamConfig::default()
        };
        assert_eq!(huge_ring.validate().unwrap_err().code, "E-STREAM");
    }

    // Reflect range check on StreamConfig.
    let mut rcfg = StreamConfig::default();
    assert_eq!(
        rcfg.set("max_inflight", &json!(0)).unwrap_err().code,
        "E-RANGE"
    );
}

#[test]
fn adversarial_pass1_regressions() {
    // 1. P0 #1: Bounded `last_evicted_tick` under rapid large teleports always round-trips through
    //    `to_bytes`/`from_bytes` AND `Sim::snapshot`/`Sim::restore`, while crafted `ev_count > MAX_EVICTION_HISTORY` fails!
    {
        let cfg = StreamConfig {
            cell_size_m: 1.0,
            visible_radius_m: 40.0,
            prefetch_radius_m: 40.0,
            evict_radius_m: 41.0,
            velocity_lookahead_s: 0.0,
            max_resident_bytes: 64 * 1024 * 1024,
            max_commit_bytes_per_tick: 64 * 1024 * 1024,
            max_inflight: 4096,
            thrash_window_ticks: 120,
        };
        let mut s = ChunkStreamer::new(cfg.clone()).unwrap();
        for k in 0..10u32 {
            let a = AnchorSample::new(Vec3::new((k as f32) * 200.0, 0.0, 0.0), Vec3::ZERO);
            s.update(&[a], 1.0 / 60.0, 0.0).unwrap();
            for req in s.take_pending_requests() {
                s.complete_load(req.cell, req.generation, 1, vec![0])
                    .unwrap();
            }
            s.update(&[a], 1.0 / 60.0, 0.0).unwrap();
        }
        let ckpt = s.to_bytes();
        let rt =
            ChunkStreamer::from_bytes(&ckpt).expect("bounded eviction history must round-trip");
        assert_eq!(rt, s);

        // Also prove full ECS Sim::snapshot -> Sim::restore succeeds on that bounded state.
        let app = stream_app(60);
        let sim = default_sim(&app);
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg;
        *sim.world
            .try_opaque_mut::<StreamStore>()
            .unwrap()
            .streamer_mut() = s;
        let snap = sim.snapshot();
        let mut restored = default_sim(&app);
        restored
            .restore(&snap)
            .expect("Sim::restore must succeed after bounded rapid teleports");
        assert_eq!(restored.hash().unwrap(), sim.hash().unwrap());

        // Crafted snapshot claiming `ev_count = MAX_EVICTION_HISTORY + 1` must be rejected with E-SNAPSHOT.
        let empty = ChunkStreamer::default();
        let mut crafted = empty.to_bytes();
        let ev_off = crafted.len() - 4;
        crafted[ev_off..].copy_from_slice(&((MAX_EVICTION_HISTORY as u32) + 1).to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&crafted).unwrap_err().code,
            "E-SNAPSHOT"
        );
    }

    // 2. P1 #2: Symmetric exact-boundary ring inclusion on -X/+X/-Z/+Z with default config at Vec3::ZERO.
    {
        let cfg = StreamConfig {
            max_inflight: 256,
            ..StreamConfig::default()
        };
        let mut s = ChunkStreamer::new(cfg).unwrap();
        let stats = s
            .update(
                &[AnchorSample::new(Vec3::ZERO, Vec3::ZERO)],
                1.0 / 60.0,
                0.0,
            )
            .unwrap();
        let req_set: std::collections::BTreeSet<CellId> =
            stats.requested_cells.iter().map(|r| r.cell).collect();
        for c in [
            CellId::new(-4, 0),
            CellId::new(3, 0),
            CellId::new(0, -4),
            CellId::new(0, 3),
        ] {
            assert!(
                req_set.contains(&c),
                "expected exact prefetch boundary cell {c:?} to be requested symmetrically"
            );
        }
        let vis_set: std::collections::BTreeSet<CellId> =
            stats.missing_visible_cells.iter().copied().collect();
        for c in [
            CellId::new(-3, 0),
            CellId::new(2, 0),
            CellId::new(0, -3),
            CellId::new(0, 2),
        ] {
            assert!(
                vis_set.contains(&c),
                "expected exact visible boundary cell {c:?} in missing_visible_cells symmetrically"
            );
        }
    }

    // 3. P1 #3: Same-tick LRU eviction cannot let farther non-visible cell evict closer cell;
    //    lifecycle events preserve exact causal ordering and non-zero generation & bytes.
    {
        let cfg = StreamConfig {
            cell_size_m: 32.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 96.0,
            evict_radius_m: 128.0,
            velocity_lookahead_s: 0.0,
            max_resident_bytes: 4096,
            max_commit_bytes_per_tick: 16_384,
            max_inflight: 64,
            thrash_window_ticks: 60,
        };
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg;
        let cam = sim.world.spawn();
        sim.world
            .insert(cam, Transform::from_translation(Vec3::new(16.0, 0.0, 16.0)));
        sim.world.insert(cam, StreamAnchor::new());

        // Tick 1: request cells around (0,0).
        sim.step().unwrap();
        let mut gen_00 = 0u64;
        let mut gen_10 = 0u64;
        let mut gen_20 = 0u64;
        {
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            for req in store.take_pending_requests() {
                if req.cell == CellId::new(0, 0) {
                    gen_00 = req.generation;
                } else if req.cell == CellId::new(1, 0) {
                    gen_10 = req.generation;
                    store
                        .complete_load(req.cell, req.generation, 4096, cell_payload(req.cell, 16))
                        .unwrap();
                } else if req.cell == CellId::new(2, 0) {
                    gen_20 = req.generation;
                    store
                        .complete_load(req.cell, req.generation, 4096, cell_payload(req.cell, 16))
                        .unwrap();
                }
            }
        }
        assert!(gen_00 > 0 && gen_10 > 0 && gen_20 > 0);

        // Tick 2: closer (1,0) must commit and STAY Ready; farther (2,0) must NOT evict (1,0)!
        let mut cursor = 0u64;
        sim.step().unwrap();
        {
            let store = sim.world.try_opaque::<StreamStore>().unwrap();
            assert_eq!(store.cell_state(CellId::new(1, 0)), CellState::Ready);
            assert_eq!(store.cell_state(CellId::new(2, 0)), CellState::Loading);
        }
        let evs: Vec<StreamEvent> = sim
            .world
            .try_events::<StreamEvent>()
            .unwrap()
            .read_from(&mut cursor);
        let comm_10 = evs
            .iter()
            .find(|e| e.kind == StreamEventKind::Committed && e.cell_x == 1 && e.cell_z == 0)
            .expect("Committed(1,0) event must exist");
        assert_eq!(comm_10.generation, gen_10);
        assert_eq!(comm_10.bytes, 4096);

        // Tick 3: complete visible (0,0) -> it MUST evict non-visible (1,0) BEFORE committing (0,0),
        // preserving causal order and exact non-zero generation & bytes on BOTH events!
        {
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            store
                .complete_load(
                    CellId::new(0, 0),
                    gen_00,
                    4096,
                    cell_payload(CellId::new(0, 0), 16),
                )
                .unwrap();
        }
        sim.step().unwrap();
        let evs3: Vec<StreamEvent> = sim
            .world
            .try_events::<StreamEvent>()
            .unwrap()
            .read_from(&mut cursor);
        let idx_ev = evs3
            .iter()
            .position(|e| e.kind == StreamEventKind::Evicted && e.cell_x == 1 && e.cell_z == 0)
            .expect("Evicted(1,0) must exist");
        let idx_cm = evs3
            .iter()
            .position(|e| e.kind == StreamEventKind::Committed && e.cell_x == 0 && e.cell_z == 0)
            .expect("Committed(0,0) must exist");
        assert!(
            idx_ev < idx_cm,
            "LRU Evicted(1,0) must precede Committed(0,0)"
        );
        assert_eq!(evs3[idx_ev].generation, gen_10);
        assert_eq!(evs3[idx_ev].bytes, 4096);
        assert_eq!(evs3[idx_cm].generation, gen_00);
        assert_eq!(evs3[idx_cm].bytes, 4096);
    }

    // 4. P1 #4: `set_config` rejects `cell_size_m` change when `last_evicted_tick` is non-empty;
    //    `drain_all()` clears thrash history so changing `cell_size_m` then succeeds cleanly.
    {
        let cfg32 = StreamConfig {
            cell_size_m: 32.0,
            visible_radius_m: 16.0,
            prefetch_radius_m: 16.0,
            evict_radius_m: 24.0,
            velocity_lookahead_s: 0.0,
            ..StreamConfig::default()
        };
        let mut s = ChunkStreamer::new(cfg32.clone()).unwrap();
        let a = AnchorSample::new(Vec3::new(176.0, 0.0, 16.0), Vec3::ZERO); // Cell (5, 0)
        s.update(&[a], 1.0 / 60.0, 0.0).unwrap();
        for req in s.take_pending_requests() {
            s.complete_load(req.cell, req.generation, 1024, vec![1; 16])
                .unwrap();
        }
        s.update(&[a], 1.0 / 60.0, 0.0).unwrap();
        // Evict all cells via 0 anchors -> `cells` is empty, `last_evicted_tick` still holds (5, 0).
        s.update(&[], 1.0 / 60.0, 0.0).unwrap();
        assert!(s.cells().is_empty());

        let cfg64 = StreamConfig {
            cell_size_m: 64.0,
            ..cfg32
        };
        assert_eq!(
            s.validate_config_transition(&cfg64).unwrap_err().code,
            "E-STREAM"
        );
        assert_eq!(s.set_config(cfg64.clone()).unwrap_err().code, "E-STREAM");

        s.drain_all();
        s.set_config(cfg64).unwrap();
        let st = s
            .update(
                &[AnchorSample::new(Vec3::new(330.0, 0.0, 16.0), Vec3::ZERO)],
                1.0 / 60.0,
                0.0,
            )
            .unwrap();
        assert!(
            st.thrashed_cells.is_empty(),
            "drain_all must prevent cross-grid thrash"
        );
    }

    // 5. P1 #6: `StreamQaRecorder` fails closed on NaN/Inf/negative `commit_ms` & bad budget,
    //    and never poisons `min_missing_dist_m` with NaN or emits invalid JSON.
    {
        let mut qa = StreamQaRecorder::new(StreamQaBudgets {
            max_commit_bytes_per_tick: 64 * 1024,
            max_commit_ms: 2.0,
            max_resident_bytes: 1024 * 1024,
            thrash_window_ticks: 60,
        });
        for (tick, bad_ms) in [(1, f64::INFINITY), (2, f64::NAN), (3, -1.0)] {
            qa.record_tick(&StreamTickStats {
                tick,
                commit_ms: bad_ms,
                ..StreamTickStats::default()
            });
        }
        assert_eq!(qa.report().hitch_count, 3);
        assert!(!qa.report().passed());

        // Bad negative/NaN budget also fails closed.
        let mut bad_budget_qa = StreamQaRecorder::new(StreamQaBudgets {
            max_commit_ms: f64::NAN,
            ..StreamQaBudgets::default()
        });
        bad_budget_qa.record_tick(&StreamTickStats {
            tick: 1,
            commit_ms: 0.1,
            ..StreamTickStats::default()
        });
        assert_eq!(bad_budget_qa.report().hitch_count, 1);

        // NaN `min_missing_dist_m` on tick 1 must NOT poison tick 2's valid distance `5.0`,
        // and `None` prints `unknown` instead of `0.00m`.
        let mut pop_qa = StreamQaRecorder::new(StreamQaBudgets::default());
        pop_qa.record_tick(&StreamTickStats {
            tick: 1,
            missing_visible_cells: vec![CellId::new(0, 0)],
            min_missing_dist_m: Some(f32::NAN),
            ..StreamTickStats::default()
        });
        assert!(pop_qa.report().warnings[0].detail.contains("unknown"));
        pop_qa.record_tick(&StreamTickStats {
            tick: 2,
            missing_visible_cells: vec![CellId::new(1, 0)],
            min_missing_dist_m: Some(5.0),
            ..StreamTickStats::default()
        });
        assert_eq!(pop_qa.report().min_missing_dist_m, Some(5.0));
        assert_eq!(pop_qa.report().worst_popin_tick, Some(2));
        assert_eq!(pop_qa.report().to_json()["min_missing_dist_m"], json!(5.0));
    }

    // 6. P1 #7: `stream::no_hitch` fails non-vacuously when `total_commits == 0`.
    {
        let app = stream_app(60);
        let mut sim = default_sim(&app);
        let cam = sim.world.spawn();
        sim.world.insert(cam, Transform::default());
        sim.world.insert(cam, StreamAnchor::new());
        sim.steps(5).unwrap();
        let res = run_assertion(&app, "stream::no_hitch", &sim, json!({})).unwrap();
        assert!(
            !res["pass"].as_bool().unwrap(),
            "no_hitch must fail when total_commits == 0: {res}"
        );
        assert_eq!(res["total_commits"].as_u64().unwrap(), 0);
    }

    // 7. P1 #8: `complete_load` enforces cumulative `MAX_SNAPSHOT_PAYLOAD_BYTES` (60 MiB) so
    //    every valid streamer round-trips through `from_bytes` AND default `Sim::restore`.
    {
        let mut s = ChunkStreamer::new(StreamConfig {
            max_inflight: 16,
            max_resident_bytes: 256 * 1024 * 1024,
            max_commit_bytes_per_tick: 256 * 1024 * 1024,
            ..StreamConfig::default()
        })
        .unwrap();
        s.update(
            &[AnchorSample::new(Vec3::ZERO, Vec3::ZERO)],
            1.0 / 60.0,
            0.0,
        )
        .unwrap();
        let reqs = s.take_pending_requests();
        assert!(reqs.len() >= 5);
        // 3 * 16 MiB = 48 MiB <= 60 MiB succeeds; 4th 16 MiB = 64 MiB > 60 MiB fails with E-STREAM!
        let chunk_16m = vec![0xABu8; MAX_CELL_PAYLOAD_BYTES];
        for r in &reqs[0..3] {
            assert!(
                s.complete_load(
                    r.cell,
                    r.generation,
                    MAX_CELL_PAYLOAD_BYTES as u64,
                    chunk_16m.clone()
                )
                .unwrap()
            );
        }
        assert_eq!(s.total_payload_bytes(), 3 * MAX_CELL_PAYLOAD_BYTES);
        assert_eq!(
            s.complete_load(
                reqs[3].cell,
                reqs[3].generation,
                MAX_CELL_PAYLOAD_BYTES as u64,
                chunk_16m
            )
            .unwrap_err()
            .code,
            "E-STREAM"
        );
        // Accepting an additional payload right up to the 60 MiB ceiling still succeeds & decodes cleanly.
        let rem = MAX_SNAPSHOT_PAYLOAD_BYTES - s.total_payload_bytes();
        assert!(
            s.complete_load(
                reqs[3].cell,
                reqs[3].generation,
                rem as u64,
                vec![0xCDu8; rem]
            )
            .unwrap()
        );
        let bytes = s.to_bytes();
        assert_eq!(ChunkStreamer::from_bytes(&bytes).unwrap(), s);
    }

    // 8. P2 #9/#10/#11: Strict canonical `from_bytes`, `complete_load` limits, `update` validation,
    //    disabled `StreamAnchor` validation, and `CellId::aabb_dist_sq_xz_f64` NaN handling.
    {
        assert!(
            CellId::new(0, 0)
                .aabb_dist_sq_xz_f64(Vec3::new(f32::NAN, 0.0, 0.0), 32.0)
                .is_nan()
        );

        let mut s = ChunkStreamer::default();
        // Negative / NaN dt or commit_ms rejected with E-STREAM.
        assert_eq!(s.update(&[], -0.01, 0.0).unwrap_err().code, "E-STREAM");
        assert_eq!(s.update(&[], f32::NAN, 0.0).unwrap_err().code, "E-STREAM");
        assert_eq!(s.update(&[], 0.016, -1.0).unwrap_err().code, "E-STREAM");
        assert_eq!(s.update(&[], 0.016, f64::NAN).unwrap_err().code, "E-STREAM");

        // complete_load over single-cell payload / declared byte limits rejected with E-STREAM.
        assert_eq!(
            s.complete_load(
                CellId::new(0, 0),
                1,
                (MAX_CELL_PAYLOAD_BYTES + 1) as u64,
                vec![0u8; MAX_CELL_PAYLOAD_BYTES + 1]
            )
            .unwrap_err()
            .code,
            "E-STREAM"
        );
        assert_eq!(
            s.complete_load(
                CellId::new(0, 0),
                1,
                MAX_CELL_DECLARED_BYTES + 1,
                Vec::new()
            )
            .unwrap_err()
            .code,
            "E-STREAM"
        );

        // Disabled StreamAnchor with missing Transform or bad radius_scale still rejected with E-STREAM.
        let app = stream_app(60);
        {
            let mut bad = default_sim(&app);
            let e = bad.world.spawn();
            let mut a = StreamAnchor::new();
            a.enabled = false;
            bad.world.insert(e, a);
            assert_eq!(bad.step().unwrap_err().code, "E-STREAM");
        }
        {
            let mut bad = default_sim(&app);
            let e = bad.world.spawn();
            let mut a = StreamAnchor::new();
            a.enabled = false;
            a.radius_scale = 9.0;
            bad.world.insert(e, Transform::default());
            bad.world.insert(e, a);
            assert_eq!(bad.step().unwrap_err().code, "E-STREAM");
        }

        // Canonical `from_bytes` negative tests:
        // Header layout: magic(4) + ver(4) + 5*f32(20) + 2*u64(16) + u32(4) + u64(8) = 56 bytes config+hdr
        // Then tick(8) at 56..64, next_gen(8) at 64..72, resident_bytes(8) at 72..80, cell_count(4) at 80..84.
        let base_empty = ChunkStreamer::default().to_bytes();
        // (a) -0.0 in velocity_lookahead_s (offset 4 + 4 + 16 = 24..28) rejected with E-SNAPSHOT.
        let mut neg_zero = base_empty.clone();
        neg_zero[24..28].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&neg_zero).unwrap_err().code,
            "E-SNAPSHOT"
        );
        // (b) next_generation == 0 (offset 64..72) rejected with E-SNAPSHOT.
        let mut zero_gen = base_empty.clone();
        zero_gen[64..72].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&zero_gen).unwrap_err().code,
            "E-SNAPSHOT"
        );

        // Build a 2-cell streamer (one Loading, one Ready) to test cell-level strictness.
        let mut s2 = ChunkStreamer::new(StreamConfig {
            cell_size_m: 32.0,
            visible_radius_m: 16.0,
            prefetch_radius_m: 32.0,
            evict_radius_m: 64.0,
            velocity_lookahead_s: 0.0,
            ..StreamConfig::default()
        })
        .unwrap();
        let a0 = AnchorSample::new(Vec3::new(16.0, 0.0, 16.0), Vec3::ZERO);
        s2.update(&[a0], 1.0 / 60.0, 0.0).unwrap();
        let reqs = s2.take_pending_requests();
        s2.complete_load(reqs[0].cell, reqs[0].generation, 1024, vec![7; 8])
            .unwrap();
        s2.update(&[a0], 1.0 / 60.0, 0.0).unwrap();
        let bytes2 = s2.to_bytes();
        assert_eq!(ChunkStreamer::from_bytes(&bytes2).unwrap(), s2);

        // (c) Invalid CellState tag (0=Unloaded, 3=Evicted, 99=invalid) at first cell's state byte (84 + 8 = 92).
        for bad_tag in [0u8, 3u8, 99u8] {
            let mut m = bytes2.clone();
            m[92] = bad_tag;
            assert_eq!(
                ChunkStreamer::from_bytes(&m).unwrap_err().code,
                "E-SNAPSHOT"
            );
        }
        // (d) Cell generation >= next_generation (offset 93..101).
        let mut bad_gen = bytes2.clone();
        bad_gen[93..101].copy_from_slice(&999_999u64.to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&bad_gen).unwrap_err().code,
            "E-SNAPSHOT"
        );
        // (e) Cell last_used_tick > tick (offset 109..117).
        let mut bad_tick = bytes2.clone();
        bad_tick[109..117].copy_from_slice(&999_999u64.to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&bad_tick).unwrap_err().code,
            "E-SNAPSHOT"
        );
        // (f) Out-of-bounds CellId x = i32::MAX (offset 84..88).
        let mut bad_cid = bytes2.clone();
        bad_cid[84..88].copy_from_slice(&i32::MAX.to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&bad_cid).unwrap_err().code,
            "E-SNAPSHOT"
        );
        // (g) Unsorted cell order: bump first cell's x above second cell's x.
        let mut unsorted = bytes2.clone();
        unsorted[84..88].copy_from_slice(&500i32.to_le_bytes());
        assert_eq!(
            ChunkStreamer::from_bytes(&unsorted).unwrap_err().code,
            "E-SNAPSHOT"
        );
        // (h) next_generation exhaustion boundary in from_bytes (offset 64..72):
        //     default max_inflight = 16 -> u64::MAX and u64::MAX - 15 rejected with E-SNAPSHOT.
        let max_inflight = u64::from(StreamConfig::default().max_inflight);
        for bad_next_gen in [u64::MAX, u64::MAX - max_inflight + 1] {
            let mut m = base_empty.clone();
            m[64..72].copy_from_slice(&bad_next_gen.to_le_bytes());
            assert_eq!(
                ChunkStreamer::from_bytes(&m).unwrap_err().code,
                "E-SNAPSHOT"
            );
        }

        // (i) At next_generation == u64::MAX - max_inflight (terminal snapshot-valid state):
        //     from_bytes + validate_config_transition + paused step_stream(dt==0) succeed,
        //     while update() and active step_stream(dt>0) fail atomically without mutating state.
        let mut term_bytes = base_empty.clone();
        term_bytes[64..72].copy_from_slice(&(u64::MAX - max_inflight).to_le_bytes());
        let mut term = ChunkStreamer::from_bytes(&term_bytes).unwrap();
        assert!(term.validate_config_transition(term.config()).is_ok());
        let before_term = term.clone();
        let err = term.update(&[a0], 1.0 / 60.0, 0.0).unwrap_err();
        assert_eq!(err.code, "E-STREAM");
        assert!(err.message.contains("generation counter exhausted"));
        assert_eq!(term, before_term);

        // Verify step_stream preserves config atomicity at terminal next_generation:
        let mut sim_term = default_sim(&app);
        *sim_term.world.opaque_mut::<StreamStore>() = StreamStore::from_bytes(&term_bytes).unwrap();
        let e_term = sim_term.world.spawn();
        sim_term.world.insert(e_term, Transform::default());
        sim_term.world.insert(e_term, StreamAnchor::new());
        // Changing an unrelated config field (visible_radius_m) passes paused dt == 0.0
        // without mutating streamer.config, and fails atomically at dt > 0.0 without
        // mutating streamer.config!
        sim_term
            .world
            .resource_mut::<StreamConfig>()
            .visible_radius_m = 96.0;
        sim_term.world.resource_mut::<Time>().paused = true;
        sim_term.step().unwrap();
        assert_eq!(
            sim_term
                .world
                .opaque::<StreamStore>()
                .streamer()
                .config()
                .visible_radius_m,
            StreamConfig::default().visible_radius_m
        );
        sim_term.world.resource_mut::<Time>().paused = false;
        let pre_store = sim_term.world.opaque::<StreamStore>().to_bytes();
        let pre_tel = sim_term.world.resource::<StreamTelemetry>().clone();
        let err_step = sim_term.step().unwrap_err();
        assert_eq!(err_step.code, "E-STREAM");
        assert_eq!(sim_term.world.opaque::<StreamStore>().to_bytes(), pre_store);
        assert_eq!(*sim_term.world.resource::<StreamTelemetry>(), pre_tel);
        assert_eq!(
            sim_term
                .world
                .opaque::<StreamStore>()
                .streamer()
                .config()
                .visible_radius_m,
            StreamConfig::default().visible_radius_m
        );

        // (j) At next_generation == u64::MAX - 2 * max_inflight, one full update issuing all
        //     max_inflight requests succeeds, reaches u64::MAX - max_inflight, round-trips
        //     cleanly through to_bytes() -> from_bytes(), and then fails cleanly on the next tick.
        let mut cfg_small = StreamConfig {
            cell_size_m: 16.0,
            visible_radius_m: 32.0,
            prefetch_radius_m: 64.0,
            evict_radius_m: 96.0,
            velocity_lookahead_s: 0.0,
            max_inflight: 4,
            ..StreamConfig::default()
        };
        let mut near_bytes = ChunkStreamer::new(cfg_small.clone()).unwrap().to_bytes();
        let start_gen = u64::MAX - 2 * u64::from(cfg_small.max_inflight);
        near_bytes[64..72].copy_from_slice(&start_gen.to_le_bytes());
        let mut near = ChunkStreamer::from_bytes(&near_bytes).unwrap();
        let st1 = near.update(&[a0], 1.0 / 60.0, 0.0).unwrap();
        assert_eq!(st1.requested_cells.len(), 4);
        assert_eq!(
            st1.requested_cells.last().unwrap().generation,
            start_gen + 3
        );
        let roundtrip = ChunkStreamer::from_bytes(&near.to_bytes()).unwrap();
        assert_eq!(roundtrip, near);
        // Increasing max_inflight beyond remaining headroom is rejected cleanly.
        cfg_small.max_inflight = 5;
        assert_eq!(
            near.validate_config_transition(&cfg_small)
                .unwrap_err()
                .code,
            "E-STREAM"
        );
        // Next update at u64::MAX - 4 fails atomically with zero mutation.
        let before_next = near.clone();
        assert_eq!(
            near.update(&[a0], 1.0 / 60.0, 0.0).unwrap_err().code,
            "E-STREAM"
        );
        assert_eq!(near, before_next);

        // (k) Extreme max_inflight bounds (1 and 4096): exact from_bytes & update headroom boundaries.
        for extreme_inflight in [1u32, 4096u32] {
            let cfg_ext = StreamConfig {
                cell_size_m: 32.0,
                visible_radius_m: 16.0,
                prefetch_radius_m: 32.0,
                evict_radius_m: 64.0,
                velocity_lookahead_s: 0.0,
                max_inflight: extreme_inflight,
                ..StreamConfig::default()
            };
            let base_ext = ChunkStreamer::new(cfg_ext).unwrap().to_bytes();
            let mi = u64::from(extreme_inflight);
            // u64::MAX - mi + 1 rejected by from_bytes with E-SNAPSHOT
            let mut bad_ext = base_ext.clone();
            bad_ext[64..72].copy_from_slice(&(u64::MAX - mi + 1).to_le_bytes());
            let err_ext = ChunkStreamer::from_bytes(&bad_ext).unwrap_err();
            assert_eq!(err_ext.code, "E-SNAPSHOT");
            assert!(err_ext.message.contains(&format!("1..={}", u64::MAX - mi)));
            // u64::MAX - mi accepted by from_bytes, rejected by update()
            let mut term_ext = base_ext.clone();
            term_ext[64..72].copy_from_slice(&(u64::MAX - mi).to_le_bytes());
            let mut s_term = ChunkStreamer::from_bytes(&term_ext).unwrap();
            assert_eq!(
                s_term.update(&[a0], 1.0 / 60.0, 0.0).unwrap_err().code,
                "E-STREAM"
            );
            // u64::MAX - 2 * mi accepted by from_bytes and succeeds one update(), then round-trips!
            let mut step_ext = base_ext;
            step_ext[64..72].copy_from_slice(&(u64::MAX - 2 * mi).to_le_bytes());
            let mut s_ok = ChunkStreamer::from_bytes(&step_ext).unwrap();
            let st_ok = s_ok.update(&[a0], 1.0 / 60.0, 0.0).unwrap();
            assert!(!st_ok.requested_cells.is_empty());
            assert_eq!(ChunkStreamer::from_bytes(&s_ok.to_bytes()).unwrap(), s_ok);
        }
    }
}

#[test]
fn issue_376_deferred_prefetches_never_starve_visible_cells() {
    use scrim_stream::StreamEventKind;

    // 1. Exact Issue #376 reproduction + zero steady-state request storm + causal Cancelled -> LoadRequested
    //    ordering + stale generation rejection + SSTR checkpoint round-trip across t=4, t=5, t=6.
    {
        let cfg = StreamConfig {
            cell_size_m: 100.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 90.0,
            evict_radius_m: 140.0,
            max_inflight: 2,
            max_resident_bytes: 2048,
            max_commit_bytes_per_tick: 2048,
            ..StreamConfig::default()
        };
        let mut s = ChunkStreamer::new(cfg.clone()).unwrap();
        let mut qa = StreamQaRecorder::new(StreamQaBudgets::from_config(&cfg));
        let cam = |x: f32| AnchorSample::new(Vec3::new(x, 0.0, 50.0), Vec3::ZERO);
        let both = [cam(50.0), cam(1050.0)];

        let mut issued_gen_0_1: Option<u64> = None;
        let mut cancelled_at_t5: Option<(CellId, u64)> = None;
        let mut snap_t4 = Vec::new();
        let mut snap_t5 = Vec::new();
        let mut snap_t6 = Vec::new();

        for t in 0..40u32 {
            let active = if t < 5 { &both[..1] } else { &both[..] };
            let stats = s.update(active, 0.1, 0.0).unwrap();
            qa.record_tick(&stats);

            assert!(s.inflight_count() <= cfg.max_inflight as usize);
            assert!(s.pending_commit_count() <= cfg.max_inflight as usize);
            assert!(s.resident_bytes() <= cfg.max_resident_bytes);
            assert_eq!(s.ready_count() + s.inflight_count(), s.cells().len());

            if (2..=4).contains(&t) {
                assert!(
                    stats.requested_cells.is_empty() && stats.cancelled_cells.is_empty(),
                    "t={t} must not storm requests or cancellations while steady"
                );
                assert_eq!(stats.pending_commit_count, 2);
                assert!(stats.missing_visible_cells.is_empty());
            }
            if t == 5 {
                // Worst-ranked deferred prefetch `(0, 1)` (largest CellId tie-break) is preempted
                // in favor of newly visible `(10, 0)`, with Cancelled emitted before LoadRequested.
                assert_eq!(stats.cancelled_cells, vec![CellId::new(0, 1)]);
                assert_eq!(stats.requested_cells.len(), 1);
                assert_eq!(stats.requested_cells[0].cell, CellId::new(10, 0));
                assert_eq!(stats.pending_commit_count, 1);
                let cancel_idx = stats
                    .lifecycle_events
                    .iter()
                    .position(|ev| {
                        ev.kind == StreamEventKind::Cancelled && ev.cell == CellId::new(0, 1)
                    })
                    .expect("Cancelled event for preempted deferred prefetch");
                let req_idx = stats
                    .lifecycle_events
                    .iter()
                    .position(|ev| {
                        ev.kind == StreamEventKind::LoadRequested && ev.cell == CellId::new(10, 0)
                    })
                    .expect("LoadRequested event for newly visible cell");
                assert!(
                    cancel_idx < req_idx,
                    "Cancelled must precede LoadRequested in causal lifecycle order"
                );
                let expected_gen = issued_gen_0_1.expect("(0,1) must have been issued at t=1");
                assert!(expected_gen > 0);
                assert_eq!(
                    stats.lifecycle_events[cancel_idx].generation, expected_gen,
                    "Cancelled lifecycle record must carry the exact issued generation"
                );
                cancelled_at_t5 = Some((
                    stats.lifecycle_events[cancel_idx].cell,
                    stats.lifecycle_events[cancel_idx].generation,
                ));
                snap_t5 = s.to_bytes();
                assert_eq!(ChunkStreamer::from_bytes(&snap_t5).unwrap(), s);
            }
            if t == 6 {
                assert!(stats.evicted_cells.contains(&CellId::new(-1, 0)));
                assert!(stats.committed_cells.contains(&CellId::new(10, 0)));
                assert!(stats.missing_visible_cells.is_empty());
            }
            if t >= 6 {
                assert!(
                    stats.missing_visible_cells.is_empty(),
                    "t={t} visible cell must stay Ready once loaded"
                );
            }
            if t >= 8 {
                assert!(
                    stats.requested_cells.is_empty() && stats.cancelled_cells.is_empty(),
                    "t={t} must settle with zero steady-state churn"
                );
            }

            for r in s.take_pending_requests() {
                if r.cell == CellId::new(0, 1) {
                    issued_gen_0_1 = Some(r.generation);
                }
                assert!(
                    s.complete_load(r.cell, r.generation, 1024, vec![1])
                        .unwrap()
                );
            }
            if t == 4 {
                snap_t4 = s.to_bytes();
                assert_eq!(ChunkStreamer::from_bytes(&snap_t4).unwrap(), s);
            }
            if t == 6 {
                snap_t6 = s.to_bytes();
                assert_eq!(ChunkStreamer::from_bytes(&snap_t6).unwrap(), s);
            }
        }

        // Stale completion for the preempted generation must return Ok(false) without leaking bytes,
        // both while `(0, 1)` is absent AND after `(0, 1)` is re-requested under a newer `gen2`
        // (live and across `SSTR` restore).
        let (stale_cell, stale_gen) = cancelled_at_t5.unwrap();
        let payload_before = s.total_payload_bytes();
        let commits_before = s.pending_commit_count();
        assert!(
            !s.complete_load(stale_cell, stale_gen, 1024, vec![9; 16])
                .unwrap()
        );
        assert_eq!(s.total_payload_bytes(), payload_before);
        assert_eq!(s.pending_commit_count(), commits_before);

        // Re-request `(0, 1)` by moving anchor 1 directly onto `(0, 1)` (`(50, 0, 150)`),
        // yielding a strictly newer generation `gen2 > stale_gen`.
        let mut s_rereq = s.clone();
        let cam_on_0_1 = AnchorSample::new(Vec3::new(50.0, 0.0, 150.0), Vec3::ZERO);
        let st_re = s_rereq.update(&[both[0], cam_on_0_1], 0.1, 0.0).unwrap();
        let req_re = st_re
            .requested_cells
            .iter()
            .find(|r| r.cell == stale_cell)
            .expect("preempted cell (0,1) must be re-requested when it becomes visible");
        assert!(req_re.generation > stale_gen);
        let rereq_snap = s_rereq.to_bytes();
        for mut cand in [s_rereq, ChunkStreamer::from_bytes(&rereq_snap).unwrap()] {
            let pb = cand.total_payload_bytes();
            let pc = cand.pending_commit_count();
            assert!(
                !cand
                    .complete_load(stale_cell, stale_gen, 1024, vec![9; 16])
                    .unwrap(),
                "stale generation must be rejected even while cell is Loading with newer gen2"
            );
            assert_eq!(cand.total_payload_bytes(), pb);
            assert_eq!(cand.pending_commit_count(), pc);
            assert!(
                cand.complete_load(stale_cell, req_re.generation, 1024, vec![1; 4])
                    .unwrap(),
                "newer generation gen2 must succeed"
            );
        }

        // Verify checkpoint restore at t=4, t=5, and t=6 reproduces the final hash bit-for-bit
        // and rejects stale generations after restore too.
        let final_hash = s.state_hash();
        for (start_t, snap) in [(5u32, &snap_t4), (6u32, &snap_t5), (7u32, &snap_t6)] {
            let mut r = ChunkStreamer::from_bytes(snap).unwrap();
            if start_t >= 6 {
                assert!(
                    !r.complete_load(stale_cell, stale_gen, 1024, vec![9])
                        .unwrap()
                );
            }
            if start_t == 6 {
                // `snap_t5` was captured BEFORE `take_pending_requests()` at t=5.
                for req in r.take_pending_requests() {
                    assert!(
                        r.complete_load(req.cell, req.generation, 1024, vec![1])
                            .unwrap()
                    );
                }
            }
            for _t in start_t..40u32 {
                r.update(&both, 0.1, 0.0).unwrap();
                for req in r.take_pending_requests() {
                    assert!(
                        r.complete_load(req.cell, req.generation, 1024, vec![1])
                            .unwrap()
                    );
                }
            }
            assert_eq!(
                r.state_hash(),
                final_hash,
                "restore from t={start_t} diverged"
            );
        }

        s.drain_all();
        qa.check_drain(&s);
        let rep = qa.report();
        assert_eq!(s.total_payload_bytes(), 0);
        assert_eq!(rep.leaked_bytes, 0);
        assert_eq!(rep.hitch_count, 0);
        assert_eq!(rep.mem_violations, 0);
    }

    // 2. Anchor-permutation determinism + two simultaneous newly visible cells preempting both slots.
    {
        let cfg = StreamConfig {
            cell_size_m: 100.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 90.0,
            evict_radius_m: 140.0,
            max_inflight: 2,
            max_resident_bytes: 3072,
            max_commit_bytes_per_tick: 3072,
            ..StreamConfig::default()
        };
        let cam = |x: f32| AnchorSample::new(Vec3::new(x, 0.0, 50.0), Vec3::ZERO);
        let run = |order: [AnchorSample; 3]| -> (u64, Vec<CellId>, Vec<CellId>) {
            let mut s = ChunkStreamer::new(cfg.clone()).unwrap();
            let mut c_t5 = Vec::new();
            let mut r_t5 = Vec::new();
            for t in 0..10u32 {
                let active: &[AnchorSample] = if t < 5 { &[cam(50.0)] } else { &order };
                let stats = s.update(active, 0.1, 0.0).unwrap();
                if t == 5 {
                    c_t5 = stats.cancelled_cells.clone();
                    r_t5 = stats.requested_cells.iter().map(|r| r.cell).collect();
                }
                if t >= 6 {
                    assert!(stats.missing_visible_cells.is_empty());
                }
                for r in s.take_pending_requests() {
                    s.complete_load(r.cell, r.generation, 1024, vec![2])
                        .unwrap();
                }
            }
            (s.state_hash(), c_t5, r_t5)
        };
        let (h_a, c_a, r_a) = run([cam(50.0), cam(1050.0), cam(2050.0)]);
        let (h_b, c_b, r_b) = run([cam(2050.0), cam(1050.0), cam(50.0)]);
        assert_eq!(h_a, h_b);
        assert_eq!(c_a, c_b);
        assert_eq!(r_a, r_b);
        assert_eq!(
            c_a,
            vec![CellId::new(1, 0), CellId::new(0, 1)],
            "two visible cells must preempt both deferred slots in worst-first CellId order"
        );
        assert_eq!(r_a, vec![CellId::new(10, 0), CellId::new(20, 0)]);
    }

    // 3. Commit-budget-deferred non-visible prefetches ARE preempted, whereas commit-budget-deferred
    //    visible cells are NEVER preempted (preventing ping-pong livelock).
    {
        let cfg = StreamConfig {
            cell_size_m: 100.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 90.0,
            evict_radius_m: 140.0,
            max_inflight: 2,
            max_resident_bytes: 65_536,
            max_commit_bytes_per_tick: 1024, // commits 1 cell/tick
            ..StreamConfig::default()
        };
        let cam = |x: f32| AnchorSample::new(Vec3::new(x, 0.0, 50.0), Vec3::ZERO);

        // 3a. Non-visible commit-budget-deferred prefetches get preempted immediately by a new visible cell.
        {
            let mut s2 = ChunkStreamer::new(StreamConfig {
                max_inflight: 3,
                ..cfg.clone()
            })
            .unwrap();
            s2.update(&[cam(50.0)], 0.1, 0.0).unwrap();
            for r in s2.take_pending_requests() {
                s2.complete_load(r.cell, r.generation, 1024, vec![3])
                    .unwrap();
            }
            // Lower max_inflight=2 so after Step 5 commits (0,0) [1024 B], the two commit-budget-
            // deferred prefetches (-1,0) and (0,-1) saturate max_inflight when cam1=(1050,50) arrives.
            s2.set_config(cfg.clone()).unwrap();
            let st = s2.update(&[cam(50.0), cam(1050.0)], 0.1, 0.0).unwrap();
            assert_eq!(st.committed_cells, vec![CellId::new(0, 0)]);
            assert_eq!(st.cancelled_cells, vec![CellId::new(0, -1)]);
            assert_eq!(st.requested_cells.len(), 1);
            assert_eq!(st.requested_cells[0].cell, CellId::new(10, 0));
            assert_eq!(s2.inflight_count(), 2);
        }

        // 3b. Visible commit-budget-deferred cells are NEVER preempted by a third visible cell.
        {
            let mut s = ChunkStreamer::new(StreamConfig {
                max_inflight: 3,
                ..cfg.clone()
            })
            .unwrap();
            let three = [cam(50.0), cam(1050.0), cam(2050.0)];
            s.update(&three, 0.1, 0.0).unwrap();
            for r in s.take_pending_requests() {
                s.complete_load(r.cell, r.generation, 1024, vec![4])
                    .unwrap();
            }
            // Shrink max_inflight=2 so after Step 5 commits (0,0), the remaining 2 deferred visible
            // cells ((10,0), (20,0)) saturate max_inflight=2 when a 4th visible anchor (30,0) arrives.
            s.set_config(cfg.clone()).unwrap();
            let four = [cam(50.0), cam(1050.0), cam(2050.0), cam(3050.0)];
            let st1 = s.update(&four, 0.1, 0.0).unwrap();
            assert_eq!(st1.committed_cells, vec![CellId::new(0, 0)]);
            assert!(
                st1.cancelled_cells.is_empty(),
                "deferred visible cells must NEVER be preempted"
            );
            assert!(st1.requested_cells.is_empty());
            assert_eq!(s.pending_commit_count(), 2);
            // Next tick commits (10,0), freeing 1 slot so (30,0) is requested cleanly without livelock.
            let st2 = s.update(&four, 0.1, 0.0).unwrap();
            assert!(st2.cancelled_cells.is_empty());
            assert_eq!(st2.committed_cells, vec![CellId::new(10, 0)]);
            assert_eq!(st2.requested_cells.len(), 1);
            assert_eq!(st2.requested_cells[0].cell, CellId::new(30, 0));
            for r in s.take_pending_requests() {
                s.complete_load(r.cell, r.generation, 1024, vec![4])
                    .unwrap();
            }
            s.update(&four, 0.1, 0.0).unwrap();
            let st4 = s.update(&four, 0.1, 0.0).unwrap();
            assert!(st4.missing_visible_cells.is_empty());
        }
    }

    // 4. Unfulfilled in-flight loads are NEVER preempted, AND dynamic `max_inflight` shrink cancels
    //    either all `need` deferred prefetches atomically or 0 (never useless partial cancellations).
    {
        let cfg4 = StreamConfig {
            cell_size_m: 100.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 90.0,
            evict_radius_m: 140.0,
            max_inflight: 4,
            max_resident_bytes: 2048,
            max_commit_bytes_per_tick: 2048,
            ..StreamConfig::default()
        };
        let cfg2 = StreamConfig {
            max_inflight: 2,
            ..cfg4.clone()
        };
        let cam = |x: f32| AnchorSample::new(Vec3::new(x, 0.0, 50.0), Vec3::ZERO);

        // 4a. Unfulfilled Loading entries are never preempted.
        let mut s_un = ChunkStreamer::new(cfg2.clone()).unwrap();
        s_un.update(&[cam(50.0)], 0.1, 0.0).unwrap();
        assert_eq!(s_un.inflight_count(), 2);
        assert_eq!(s_un.pending_commit_count(), 0);
        let st_un = s_un.update(&[cam(50.0), cam(1050.0)], 0.1, 0.0).unwrap();
        assert!(st_un.cancelled_cells.is_empty());
        assert!(st_un.requested_cells.is_empty());

        // 4b. Dynamic shrink 4 -> 2 with 2 unfulfilled + 2 deferred (need = 3 > preemptible = 2):
        //     0 useless partial cancellations; once 1 unfulfilled completes (preemptible = 3 == need),
        //     all 3 are cancelled atomically and the visible cell is requested with inflight_count == 2.
        let mut s_sh = ChunkStreamer::new(cfg4).unwrap();
        // Warm up 2 Ready cells ((0,0), (-1,0)) + 4 deferred/in-flight prefetches.
        s_sh.update(&[cam(50.0)], 0.1, 0.0).unwrap();
        let req0 = s_sh.take_pending_requests();
        assert_eq!(req0.len(), 4);
        // Complete all 4 initial requests so t=1 commits 2 (filling max_resident_bytes=2048),
        // defers the other 2 under memory pressure, and issues 2 new unfulfilled requests.
        for r in req0 {
            s_sh.complete_load(r.cell, r.generation, 1024, vec![5])
                .unwrap();
        }
        s_sh.update(&[cam(50.0)], 0.1, 0.0).unwrap();
        assert_eq!(s_sh.ready_count(), 2);
        assert_eq!(s_sh.pending_commit_count(), 2);
        let unfulfilled = s_sh.take_pending_requests();
        assert_eq!(unfulfilled.len(), 2);
        assert_eq!(s_sh.inflight_count(), 4);

        s_sh.set_config(cfg2).unwrap();
        let st_no = s_sh.update(&[cam(50.0), cam(1050.0)], 0.1, 0.0).unwrap();
        assert!(
            st_no.cancelled_cells.is_empty() && st_no.requested_cells.is_empty(),
            "need=3 > preemptible=2 must not perform useless partial cancellations"
        );
        assert_eq!(s_sh.pending_commit_count(), 2);

        // Complete 1 unfulfilled prefetch -> now 3 deferred + 1 unfulfilled; need=3 == preemptible=3!
        assert!(
            s_sh.complete_load(
                unfulfilled[0].cell,
                unfulfilled[0].generation,
                1024,
                vec![5]
            )
            .unwrap()
        );
        let st_yes = s_sh.update(&[cam(50.0), cam(1050.0)], 0.1, 0.0).unwrap();
        assert_eq!(st_yes.cancelled_cells.len(), 3);
        assert!(
            !st_yes.cancelled_cells.contains(&unfulfilled[1].cell),
            "remaining unfulfilled load must not be cancelled"
        );
        assert_eq!(s_sh.cell_state(unfulfilled[1].cell), CellState::Loading);
        assert_eq!(st_yes.requested_cells.len(), 1);
        assert_eq!(st_yes.requested_cells[0].cell, CellId::new(10, 0));
        assert_eq!(s_sh.inflight_count(), 2);
        assert_eq!(s_sh.pending_commit_count(), 0);
    }

    // 5. Boundary-jitter hysteresis preservation (no silent storm under 2 mm oscillation across
    //    `prefetch_radius_m`) AND hysteresis-first victim priority when a newly visible cell arrives.
    {
        let cfg = StreamConfig {
            cell_size_m: 100.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 50.0,
            evict_radius_m: 140.0,
            max_inflight: 2,
            max_resident_bytes: 2048,
            max_commit_bytes_per_tick: 2048,
            ..StreamConfig::default()
        };
        let mut s = ChunkStreamer::new(cfg).unwrap();
        let a1 = AnchorSample::new(Vec3::new(550.0, 0.0, 50.0), Vec3::ZERO);
        let a0_n = AnchorSample::new(Vec3::new(50.0, 0.0, 50.001), Vec3::ZERO);
        let a0_s = AnchorSample::new(Vec3::new(50.0, 0.0, 49.999), Vec3::ZERO);
        // t=0: requests visible (0,0) and (5,0); complete both.
        s.update(&[a0_n, a1], 0.1, 0.0).unwrap();
        for r in s.take_pending_requests() {
            s.complete_load(r.cell, r.generation, 1024, vec![6])
                .unwrap();
        }
        // t=1: commits (0,0) and (5,0); requests (0,1) [dz=49.999] and (-1,0) [dx=50.0]; complete both.
        s.update(&[a0_n, a1], 0.1, 0.0).unwrap();
        for r in s.take_pending_requests() {
            s.complete_load(r.cell, r.generation, 1024, vec![6])
                .unwrap();
        }
        // 40 ticks of 2 mm boundary jitter across `prefetch_radius_m = 50.0`:
        // non-visible desired prefetches must NEVER preempt hysteresis-band deferred entries.
        for t in 0..40u32 {
            let a0 = if t % 2 == 0 { a0_s } else { a0_n };
            let st = s.update(&[a0, a1], 0.1, 0.0).unwrap();
            assert!(
                st.cancelled_cells.is_empty() && st.requested_cells.is_empty(),
                "2 mm prefetch boundary jitter at tick {t} must cause zero churn"
            );
            assert_eq!(s.pending_commit_count(), 2);
        }
        // Discriminating hysteresis-first (`!desired`) check: `(-11, 1)` is strictly closer on
        // `aabb_dist_sq` (400 < 2500), strictly closer on `center_dist_sq` (4900 < 10000), AND
        // strictly smaller on `CellId` (`(-11, 1) < (-1, 0)`), yet enters the hysteresis band
        // (`!desired`) when `a0` shrinks its `radius_scale` from `0.5` to `0.35`, so `(-11, 1)`
        // MUST be preempted strictly ahead of desired `(-1, 0)`.
        {
            let cfg_h = StreamConfig {
                cell_size_m: 100.0,
                visible_radius_m: 10.0,
                prefetch_radius_m: 55.0,
                evict_radius_m: 140.0,
                max_inflight: 2,
                max_resident_bytes: 2048,
                max_commit_bytes_per_tick: 2048,
                ..StreamConfig::default()
            };
            let mut sh = ChunkStreamer::new(cfg_h).unwrap();
            let a0_pre =
                AnchorSample::new(Vec3::new(-1050.0, 0.0, 80.0), Vec3::ZERO).with_radius_scale(0.5);
            let a1_h = AnchorSample::new(Vec3::new(50.0, 0.0, 50.0), Vec3::ZERO);
            // t=0: request & complete visible `(-11, 0)` and `(0, 0)` (1024 B each).
            sh.update(&[a0_pre, a1_h], 0.1, 0.0).unwrap();
            for r in sh.take_pending_requests() {
                sh.complete_load(r.cell, r.generation, 1024, vec![6])
                    .unwrap();
            }
            // t=1: commits both; requests & completes `(-11, 1)` (`d_aabb=20`, `d_center=70`) and
            // `(-1, 0)` (`d_aabb=50`, `d_center=100`).
            sh.update(&[a0_pre, a1_h], 0.1, 0.0).unwrap();
            for r in sh.take_pending_requests() {
                sh.complete_load(r.cell, r.generation, 1024, vec![6])
                    .unwrap();
            }
            // t=2: `a0_pre` shrinks to `0.35` (`r_pref = 19.25 < 20.0 < r_evict = 49.0`), putting
            // `(-11, 1)` into `!desired` hysteresis band while `(-1, 0)` stays `desired`.
            let a0_shrunk = a0_pre.with_radius_scale(0.35);
            let a2_vis = AnchorSample::new(Vec3::new(1050.0, 0.0, 50.0), Vec3::ZERO);
            let st_h = sh.update(&[a0_shrunk, a1_h, a2_vis], 0.1, 0.0).unwrap();
            assert_eq!(st_h.cancelled_cells, vec![CellId::new(-11, 1)]);
            assert_eq!(st_h.requested_cells.len(), 1);
            assert_eq!(st_h.requested_cells[0].cell, CellId::new(10, 0));
        }

        // Discriminating `center_dist_sq` tie-breaker check: `a0_c = (18, 0, 24)` gives `(-1, -1)`
        // exact `aabb_dist_sq = 18^2 + 24^2 = 900` and `center_dist_sq = 68^2 + 74^2 = 10_100`,
        // while `a1_c = (530, 0, 50)` gives `(4, 0)` exact `aabb_dist_sq = 30^2 = 900` and
        // `center_dist_sq = 80^2 = 6_400 < 10_100` with larger `CellId` `(4, 0) > (-1, -1)`.
        // Committing the 4 closer cells (`(0,0)`, `(5,0)`, `(-1,0)`, `(0,-1)`) leaves `(-1, -1)`
        // and `(4, 0)` deferred; `(-1, -1)` MUST be preempted first via `center_dist_sq`.
        {
            let mut sc = ChunkStreamer::new(StreamConfig {
                cell_size_m: 100.0,
                visible_radius_m: 10.0,
                prefetch_radius_m: 31.0,
                evict_radius_m: 140.0,
                max_inflight: 2,
                max_resident_bytes: 4096,
                max_commit_bytes_per_tick: 4096,
                ..StreamConfig::default()
            })
            .unwrap();
            let a0_c = AnchorSample::new(Vec3::new(18.0, 0.0, 24.0), Vec3::ZERO);
            let a1_c = AnchorSample::new(Vec3::new(530.0, 0.0, 50.0), Vec3::ZERO);
            for _ in 0..3 {
                sc.update(&[a0_c, a1_c], 0.1, 0.0).unwrap();
                for r in sc.take_pending_requests() {
                    sc.complete_load(r.cell, r.generation, 1024, vec![6])
                        .unwrap();
                }
            }
            sc.update(&[a0_c, a1_c], 0.1, 0.0).unwrap();
            assert_eq!(sc.ready_count(), 4);
            assert_eq!(sc.pending_commit_count(), 2);
            let a2_c = AnchorSample::new(Vec3::new(1050.0, 0.0, 50.0), Vec3::ZERO);
            let st_c = sc.update(&[a0_c, a1_c, a2_c], 0.1, 0.0).unwrap();
            assert_eq!(
                st_c.cancelled_cells,
                vec![CellId::new(-1, -1)],
                "equal aabb_dist_sq=900 must preempt larger center_dist_sq (-1,-1) ahead of larger CellId (4,0)"
            );
            assert_eq!(st_c.requested_cells[0].cell, CellId::new(10, 0));
        }
    }

    // 6. Full ECS `Sim` snapshot/restore parity + `StreamTelemetry` consistency across preemption.
    {
        let app = stream_app(10);
        let cfg = StreamConfig {
            cell_size_m: 100.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 90.0,
            evict_radius_m: 140.0,
            max_inflight: 2,
            max_resident_bytes: 2048,
            max_commit_bytes_per_tick: 2048,
            ..StreamConfig::default()
        };
        let setup = |sim: &mut scrim_core::Sim| {
            *sim.world.try_resource_mut::<StreamConfig>().unwrap() = cfg.clone();
            let a0 = sim.world.spawn();
            sim.world
                .insert(a0, Transform::from_translation(Vec3::new(50.0, 0.0, 50.0)));
            sim.world.insert(a0, StreamAnchor::new());
        };
        let step_load = |sim: &mut scrim_core::Sim| {
            sim.step().unwrap();
            let mut store = sim.world.try_opaque_mut::<StreamStore>().unwrap();
            for r in store.take_pending_requests() {
                store
                    .complete_load(r.cell, r.generation, 1024, vec![7])
                    .unwrap();
            }
        };
        let spawn_second = |sim: &mut scrim_core::Sim| {
            let a1 = sim.world.spawn();
            sim.world.insert(
                a1,
                Transform::from_translation(Vec3::new(1050.0, 0.0, 50.0)),
            );
            sim.world.insert(a1, StreamAnchor::new());
        };

        let mut full = default_sim(&app);
        setup(&mut full);
        for t in 0..12 {
            if t == 5 {
                spawn_second(&mut full);
            }
            step_load(&mut full);
        }

        let mut split = default_sim(&app);
        setup(&mut split);
        for t in 0..6 {
            if t == 5 {
                spawn_second(&mut split);
            }
            step_load(&mut split);
        }
        let snap = split.snapshot();
        let mut restored = default_sim(&app);
        restored.restore(&snap).unwrap();
        assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
        for _ in 6..12 {
            step_load(&mut restored);
        }
        assert_eq!(restored.hash().unwrap(), full.hash().unwrap());
        let tel = full.world.try_resource::<StreamTelemetry>().unwrap();
        assert_eq!(tel.total_cancellations, 1);
        assert_eq!(tel.total_evictions, 1);
        assert_eq!(tel.ready_cells, 2);
        assert_eq!(tel.loading_cells, 2);
        assert_eq!(tel.pending_commits, 2);
        assert_eq!(tel.resident_bytes, 2048);
        assert_eq!(
            full.world
                .try_opaque::<StreamStore>()
                .unwrap()
                .streamer()
                .cell_state(CellId::new(10, 0)),
            CellState::Ready
        );
    }

    // 7. `need_tracked > need_inflight`: at `cells.len() == MAX_TRACKED_CELLS` (`16_384`) while
    //    `inflight_cur < max_inflight`, a newly visible cell sets `need = need_tracked = 1`,
    //    preempts the worst deferred non-visible completion, and preserves `MAX_TRACKED_CELLS`;
    //    conversely, when all `16_384` tracked cells are `Ready` (0 preemptible), it breaks cleanly.
    {
        use scrim_stream::MAX_TRACKED_CELLS;

        let make_at_cap = |max_resident_bytes: u64| -> (ChunkStreamer, [AnchorSample; 3]) {
            let cfg = StreamConfig {
                cell_size_m: 1.0,
                visible_radius_m: 1.0,
                prefetch_radius_m: 45.0,
                evict_radius_m: 60.0,
                max_inflight: 4096,
                max_resident_bytes,
                max_commit_bytes_per_tick: 65_536,
                ..StreamConfig::default()
            };
            let mut s = ChunkStreamer::new(cfg).unwrap();
            let anchors = [
                AnchorSample::new(Vec3::new(0.5, 0.0, 0.5), Vec3::ZERO),
                AnchorSample::new(Vec3::new(200.5, 0.0, 0.5), Vec3::ZERO),
                AnchorSample::new(Vec3::new(400.5, 0.0, 0.5), Vec3::ZERO),
            ];
            for _ in 0..5 {
                s.update(&anchors, 0.1, 0.0).unwrap();
                for r in s.take_pending_requests() {
                    s.complete_load(r.cell, r.generation, 1, Vec::new())
                        .unwrap();
                }
            }
            // One final tick commits all eligible entries within `max_resident_bytes`.
            s.update(&anchors, 0.1, 0.0).unwrap();
            for r in s.take_pending_requests() {
                s.complete_load(r.cell, r.generation, 1, Vec::new())
                    .unwrap();
            }
            s.update(&anchors, 0.1, 0.0).unwrap();
            (s, anchors)
        };

        // 7a. 16_383 Ready + 1 deferred non-visible completion (`inflight_cur = 1 << 4096`).
        let (mut s_def, anchors) = make_at_cap((MAX_TRACKED_CELLS - 1) as u64);
        assert_eq!(s_def.cells().len(), MAX_TRACKED_CELLS);
        assert_eq!(s_def.ready_count(), MAX_TRACKED_CELLS - 1);
        assert_eq!(s_def.inflight_count(), 1);
        assert_eq!(s_def.pending_commit_count(), 1);
        let new_vis =
            AnchorSample::new(Vec3::new(1000.5, 0.0, 0.5), Vec3::ZERO).with_radius_scale(0.25);
        let st_cap = s_def
            .update(&[anchors[0], anchors[1], anchors[2], new_vis], 0.1, 0.0)
            .unwrap();
        assert_eq!(st_cap.cancelled_cells.len(), 1);
        assert_eq!(st_cap.requested_cells.len(), 1);
        assert_eq!(st_cap.requested_cells[0].cell, CellId::new(1000, 0));
        assert_eq!(s_def.cells().len(), MAX_TRACKED_CELLS);
        assert_eq!(s_def.pending_commit_count(), 0);

        // 7b. Negative control: all 16_384 tracked cells are Ready (`preemptible == 0`) -> clean break.
        let (mut s_full, anchors_full) = make_at_cap(MAX_TRACKED_CELLS as u64);
        assert_eq!(s_full.cells().len(), MAX_TRACKED_CELLS);
        assert_eq!(s_full.ready_count(), MAX_TRACKED_CELLS);
        assert_eq!(s_full.inflight_count(), 0);
        let st_full = s_full
            .update(
                &[anchors_full[0], anchors_full[1], anchors_full[2], new_vis],
                0.1,
                0.0,
            )
            .unwrap();
        assert!(st_full.cancelled_cells.is_empty());
        assert!(st_full.requested_cells.is_empty());
        assert_eq!(s_full.cells().len(), MAX_TRACKED_CELLS);
    }

    // 8. Large-queue single-pass preemption (`max_inflight = 1024`):
    //    saturate `completed_queue` with 1024 desired deferred prefetches, then open 3 anchors
    //    with > 1024 newly visible cells; all 1024 deferred entries preempt cleanly in one tick
    //    in monotonic farthest-first `aabb_dist_sq` order with exact `total_payload_bytes` accounting.
    {
        let cfg = StreamConfig {
            cell_size_m: 1.0,
            visible_radius_m: 10.0,
            prefetch_radius_m: 40.0,
            evict_radius_m: 60.0,
            max_inflight: 1024,
            max_resident_bytes: 16_384,
            max_commit_bytes_per_tick: 16_384,
            ..StreamConfig::default()
        };
        let mut s = ChunkStreamer::new(cfg).unwrap();
        // Anchor 0 (`vis = 10 m` ~350 cells, `pref = 40 m` ~5000 cells): tick 1 commits 1024 closest
        // cells (all visible + closest prefetches = 16_384 B = `max_resident_bytes`), and tick 2
        // requests 1024 strictly farther non-visible prefetches that all defer on tick 3.
        let a0_fit = AnchorSample::new(Vec3::new(0.5, 0.0, 0.5), Vec3::ZERO);
        s.update(&[a0_fit], 0.1, 0.0).unwrap();
        let reqs1 = s.take_pending_requests();
        assert_eq!(reqs1.len(), 1024);
        for r in reqs1 {
            s.complete_load(r.cell, r.generation, 16, vec![0xAA; 4])
                .unwrap();
        }
        // Tick 2: commits 1024 cells (16,384 B = max_resident_bytes), requests 1024 non-visible prefetches.
        s.update(&[a0_fit], 0.1, 0.0).unwrap();
        assert_eq!(s.resident_bytes(), 16_384);
        let ready_payload = s.total_payload_bytes();
        assert_eq!(ready_payload, 1024 * 4);
        let reqs2 = s.take_pending_requests();
        assert_eq!(reqs2.len(), 1024);
        for r in reqs2 {
            s.complete_load(r.cell, r.generation, 16, vec![0xBB; 6])
                .unwrap();
        }
        // Tick 3: all 1024 prefetches defer into `completed_queue`.
        s.update(&[a0_fit], 0.1, 0.0).unwrap();
        assert_eq!(s.pending_commit_count(), 1024);
        assert_eq!(s.total_payload_bytes(), ready_payload + 1024 * 6);

        // Open 3 unit-scale anchors (`3 * ~350 > 1024` newly visible cells) while keeping anchor 0
        // stationary so all 1024 deferred prefetches are preempted in one single-pass tick.
        let a1_big = AnchorSample::new(Vec3::new(500.5, 0.0, 0.5), Vec3::ZERO);
        let a2_big = AnchorSample::new(Vec3::new(800.5, 0.0, 0.5), Vec3::ZERO);
        let a3_big = AnchorSample::new(Vec3::new(1100.5, 0.0, 0.5), Vec3::ZERO);
        let st_big = s
            .update(&[a0_fit, a1_big, a2_big, a3_big], 0.1, 0.0)
            .unwrap();
        assert_eq!(st_big.requested_cells.len(), 1024);
        assert_eq!(s.inflight_count(), 1024);
        assert_eq!(s.pending_commit_count(), 0);
        assert_eq!(s.total_payload_bytes(), ready_payload);
        assert_eq!(
            st_big.cancelled_cells.len(),
            1024,
            "all 1024 deferred prefetches must be cancelled to serve 1024 newly visible cells"
        );
        let unique_cancels: std::collections::BTreeSet<CellId> =
            st_big.cancelled_cells.iter().copied().collect();
        assert_eq!(unique_cancels.len(), 1024);
        // Verify worst-first monotonic distance ordering across the 1024 cancelled cells.
        let dist_sq = |c: CellId| c.aabb_dist_sq_xz_f64(a0_fit.pos, 1.0);
        for pair in st_big.cancelled_cells.windows(2) {
            assert!(
                dist_sq(pair[0]) >= dist_sq(pair[1]),
                "cancelled cells must be ordered farthest-first: {:?} ({}) before {:?} ({})",
                pair[0],
                dist_sq(pair[0]),
                pair[1],
                dist_sq(pair[1])
            );
        }
    }
}
