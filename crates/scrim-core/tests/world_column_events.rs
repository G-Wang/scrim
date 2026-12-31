//! Exhaustive integration tests for `scrim-core` M2.2:
//! - Sparse-set `Column<T>`, `Mut` change stamps, and O(1)-hint `join`/`join3`/`join_mut`/`join3_mut`
//! - Generational `Entity`/`Entities` allocator (LIFO reuse, generation retirement, corrupt snapshot guards)
//! - Namespaced `World` store registry, `describe()` exact 64-bit bounds, atomic path reflection & `insert_json`
//! - `Events<T>` 2-tick window vs unhashed `EventCursor<T>` tail (hash invariance, cross-world detection, churn, tail snapshots)
//! - Atomic `World` snapshot restore, `Opaque` stores, DoS limits, and zero-alloc streaming `World::canonical_hash`

use scrim_core::glam::Vec3;
use scrim_core::{
    Column, DecodeCtx, DecodeLimits, Entities, Entity, Error, Events, Field, KEPT_MAX, Kind,
    MAX_EVENT_TIME_S, Reflect, TAIL_MAX_S, Tail, World, join, join_mut, join3, join3_mut, reflect,
};
use serde_json::json;
use std::sync::Arc;

reflect! {
    /// Spatial position component.
    pub struct Pos {
        pub p: Vec3 ["m"] [-1000.0..=1000.0] = Vec3::ZERO,
    }
}

reflect! {
    /// Linear velocity component.
    pub struct Vel {
        pub v: Vec3 ["m/s"] [-500.0..=500.0] = Vec3::ZERO,
    }
}

reflect! {
    /// Health component with range `[1..=100]` and valid default `50`.
    pub struct Health {
        pub hp: u32 ["hp"] [1..=100] = 50,
    }
}

reflect! {
    /// Struct whose default `width` (0) intentionally lies outside `[1..=100]`.
    pub struct StrictConfig {
        pub width: u32 [1..=100],
        pub seed: u64 [0..=9_007_199_254_740_993] = 9_007_199_254_740_993,
    }
}

reflect! {
    /// Event emitted on damage.
    pub struct HitEvent {
        pub target: Entity,
        pub amount: u32 [0..=1000] = 10,
    }
}

reflect! {
    /// Second event type for cross-type global order tests.
    pub struct SpawnEvent {
        pub who: Entity,
        pub tag: String,
    }
}

mod plugin_a {
    use scrim_core::reflect;

    reflect! {
        /// Plugin A configuration.
        pub struct Config {
            pub scale: f32 [0.1..=10.0] = 1.0,
        }
    }
}

mod plugin_b {
    use scrim_core::reflect;

    reflect! {
        /// Plugin B configuration (same short struct name as `plugin_a::Config`).
        pub struct Config {
            pub limit: u32 [1..=1000] = 100,
        }
    }
}

fn e(index: u32) -> Entity {
    Entity::new(index, 0)
}

#[test]
fn column_sparse_set_change_stamps_and_joins() {
    let mut a: Column<u32> = Column::new();
    let mut b: Column<u32> = Column::new();
    let mut c: Column<u32> = Column::new();

    for i in 0..5 {
        a.insert(e(i), i * 10);
        b.insert(e(i), i * 100);
        c.insert(e(i), 0);
    }

    // Aligned fast-path join & join3.
    let aligned: Vec<_> = join(&a, &b).map(|(id, x, y)| (id.index, *x, *y)).collect();
    assert_eq!(
        aligned,
        vec![
            (0, 0, 0),
            (1, 10, 100),
            (2, 20, 200),
            (3, 30, 300),
            (4, 40, 400)
        ]
    );
    let aligned3: Vec<_> = join3(&a, &b, &c)
        .map(|(id, x, y, z)| (id.index, *x, *y, *z))
        .collect();
    assert_eq!(aligned3.len(), 5);

    // Same length + same first entity, swapped middle order + reused index with NEW generation!
    assert_eq!(a.remove(e(2)), Some(20));
    a.insert(e(2), 20);
    assert_eq!(b.remove(e(3)), Some(300));
    b.insert(Entity::new(3, 1), 777); // generation 1 != a's generation 0

    let rows: Vec<_> = join(&a, &b).map(|(id, x, y)| (id.index, *x, *y)).collect();
    assert_eq!(
        rows,
        vec![(0, 0, 0), (1, 10, 100), (2, 20, 200), (4, 40, 400)]
    );

    // Deref on Mut does NOT stamp; DerefMut DOES stamp.
    b.set_write_stamp(5);
    for (_, x, mut y) in join_mut(&a, &mut b) {
        if *x >= 20 {
            *y = *x + 1;
        } else {
            let _read_only = *y;
        }
    }
    let changed: Vec<_> = b.iter_changed(4).map(|(id, v)| (id.index, *v)).collect();
    assert_eq!(changed, vec![(2, 21), (4, 41)]);
    assert!(!b.changed_since(e(0), 4));
    assert!(!b.changed_since(e(1), 4));
    assert!(b.changed_since(e(2), 4));

    // Early break after 1 item stamps only that 1 row.
    b.set_write_stamp(8);
    *join_mut(&a, &mut b).next().unwrap().2 = 999;
    assert_eq!(b.iter_changed(5).count(), 1);
    assert!(b.changed_since(e(0), 5));

    // join3_mut when `a` misses mid-stream while `b` & `c` have different ordering:
    c.set_write_stamp(11);
    for (_, x, y, mut z) in join3_mut(&a, &b, &mut c) {
        *z = *x + *y;
    }
    assert_eq!(c.get(e(0)), Some(&999));
    assert_eq!(c.get(e(1)), Some(&110));
    assert_eq!(c.get(e(2)), Some(&41));
    assert_eq!(c.get(e(3)), Some(&0)); // missed because b has gen=1 at index 3
    assert!(!c.changed_since(e(3), 10));
    assert_eq!(c.get(e(4)), Some(&81));

    // `values_mut` and `parts_mut` stamp every row.
    c.set_write_stamp(20);
    for v in c.values_mut() {
        *v += 1;
    }
    assert_eq!(c.iter_changed(19).count(), 5);

    c.set_write_stamp(25);
    let (ents, vals) = c.parts_mut();
    assert_eq!(ents.len(), 5);
    vals[0] += 1;
    assert_eq!(c.iter_changed(24).count(), 5);

    // Removing stale generation returns None and leaves live generation intact.
    assert_eq!(b.remove(Entity::new(3, 0)), None);
    assert_eq!(b.get(Entity::new(3, 1)), Some(&777));
}

#[test]
#[should_panic(expected = "u32::MAX is reserved")]
fn column_insert_rejects_absent_sentinel_index() {
    let mut col: Column<u32> = Column::new();
    col.insert(Entity::new(u32::MAX, 0), 1);
}

#[test]
fn entities_allocator_lifo_retirement_and_corrupt_snapshot_guards() {
    let mut ents = Entities::default();
    let e0 = ents.alloc();
    let e1 = ents.alloc();
    let e2 = ents.alloc();
    assert_eq!(
        (e0, e1, e2),
        (Entity::new(0, 0), Entity::new(1, 0), Entity::new(2, 0))
    );
    assert_eq!(ents.live(), 3);

    // LIFO free-list reuse.
    assert!(ents.free(e1));
    assert!(!ents.free(e1)); // double-free is a safe no-op
    assert!(ents.free(e0));
    assert_eq!(ents.live(), 1);
    assert!(!ents.is_alive(e0));
    assert_eq!(ents.at(0), None);
    assert_eq!(ents.at(2), Some(e2));

    let e0_g1 = ents.alloc();
    let e1_g1 = ents.alloc();
    let e3 = ents.alloc();
    assert_eq!(e0_g1, Entity::new(0, 1));
    assert_eq!(e1_g1, Entity::new(1, 1));
    assert_eq!(e3, Entity::new(3, 0));
    assert_eq!(ents.live(), 4);

    // Entity JSON validation rejects overflow, negatives, floats, and wrong shapes.
    assert_eq!(
        Entity::from_json(&json!([0, 1])).unwrap(),
        Entity::new(0, 1)
    );
    for bad in [
        json!([4_294_967_296u64, 0]),
        json!([0, 4_294_967_296u64]),
        json!([-1, 0]),
        json!([1.0, 0]),
        json!([0]),
        json!([0, 1, 2]),
        json!("entity"),
    ] {
        assert_eq!(Entity::from_json(&bad).unwrap_err().code, "E-PATH");
    }

    // Generation exhaustion retirement: live generations are 0..u32::MAX;
    // freeing generation `u32::MAX - 1` advances to permanent retired tombstone `u32::MAX`!
    let mut max_gen_buf = Vec::new();
    1u32.put(&mut max_gen_buf); // 1 slot
    (u32::MAX - 1).put(&mut max_gen_buf);
    true.put(&mut max_gen_buf); // alive at gen = u32::MAX - 1
    0u32.put(&mut max_gen_buf); // 0 free
    let mut s: &[u8] = &max_gen_buf;
    let mut ctx = DecodeCtx::default();
    let mut max_ents = Entities::take_with(&mut s, &mut ctx).unwrap();
    let doomed = Entity::new(0, u32::MAX - 1);
    assert!(max_ents.is_alive(doomed));
    assert!(max_ents.free(doomed));
    assert!(!max_ents.is_alive(doomed));
    assert_eq!(max_ents.live(), 0);
    // Next alloc MUST NOT reuse retired slot 0!
    assert_eq!(max_ents.alloc(), Entity::new(1, 0));
    // Retired state round-trips cleanly through put/take_with.
    let mut rt_buf = Vec::new();
    max_ents.put(&mut rt_buf);
    let mut rt_in: &[u8] = &rt_buf;
    let restored = Entities::take_with(&mut rt_in, &mut DecodeCtx::default()).unwrap();
    assert_eq!(restored, max_ents);

    // P0 #1: Alive slot at reserved retired generation `u32::MAX` MUST fail with E-SNAPSHOT.
    let mut alive_retired = Vec::new();
    1u32.put(&mut alive_retired);
    u32::MAX.put(&mut alive_retired);
    true.put(&mut alive_retired);
    0u32.put(&mut alive_retired);
    assert_eq!(
        Entities::take_with(&mut alive_retired.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // P0 #1: Retired slot `(alive=false, gen=u32::MAX)` listed in `free` MUST fail with E-SNAPSHOT.
    let mut retired_in_free = Vec::new();
    1u32.put(&mut retired_in_free);
    u32::MAX.put(&mut retired_in_free);
    false.put(&mut retired_in_free);
    1u32.put(&mut retired_in_free);
    0u32.put(&mut retired_in_free);
    assert_eq!(
        Entities::take_with(&mut retired_in_free.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // Corrupt Entities snapshots must ALL fail with E-SNAPSHOT:
    // 1. Dead slot with generation 0.
    let mut dead_gen0 = Vec::new();
    1u32.put(&mut dead_gen0);
    0u32.put(&mut dead_gen0);
    false.put(&mut dead_gen0);
    1u32.put(&mut dead_gen0);
    0u32.put(&mut dead_gen0);
    assert_eq!(
        Entities::take_with(&mut dead_gen0.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 2. Duplicate free index `[0, 0]`.
    let mut dup_free = Vec::new();
    2u32.put(&mut dup_free);
    1u32.put(&mut dup_free);
    false.put(&mut dup_free);
    1u32.put(&mut dup_free);
    false.put(&mut dup_free);
    2u32.put(&mut dup_free);
    0u32.put(&mut dup_free);
    0u32.put(&mut dup_free);
    assert_eq!(
        Entities::take_with(&mut dup_free.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 3. Free index pointing at an alive slot.
    let mut free_alive = Vec::new();
    1u32.put(&mut free_alive);
    1u32.put(&mut free_alive);
    true.put(&mut free_alive);
    1u32.put(&mut free_alive);
    0u32.put(&mut free_alive);
    assert_eq!(
        Entities::take_with(&mut free_alive.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 4. Non-retired dead slot missing from free list.
    let mut missing_free = Vec::new();
    1u32.put(&mut missing_free);
    1u32.put(&mut missing_free);
    false.put(&mut missing_free);
    0u32.put(&mut missing_free);
    assert_eq!(
        Entities::take_with(&mut missing_free.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // 5. OOM slot count.
    let mut oom_ents = Vec::new();
    10_000_000u32.put(&mut oom_ents);
    oom_ents.extend_from_slice(&[0u8; 16]);
    assert_eq!(
        Entities::take_with(&mut oom_ents.as_slice(), &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
}

#[test]
fn world_namespaced_registration_validation_and_describe() {
    let mut w = World::new();

    // Two distinct `Config` structs from different plugins coexist via namespaces!
    let idx_a = w
        .register_resource_in("combat", plugin_a::Config { scale: 2.5 })
        .unwrap();
    let idx_b = w
        .register_resource_in("ai::steering", plugin_b::Config { limit: 42 })
        .unwrap();
    assert_ne!(idx_a, idx_b);
    assert_eq!(w.info()[idx_a].name, "combat::config");
    assert_eq!(w.info()[idx_a].namespace.as_deref(), Some("combat"));
    assert_eq!(w.info()[idx_a].short_name, "config");
    assert_eq!(w.info()[idx_b].name, "ai::steering::config");

    // Duplicate TypeId rejected even in a different namespace.
    let err = w
        .register_resource_in("other", plugin_a::Config::default())
        .unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");

    // Duplicate canonical name in same namespace rejected with hint.
    let mut w_dup = World::new();
    w_dup
        .register_resource(plugin_a::Config::default())
        .unwrap();
    let err = w_dup
        .register_resource(plugin_b::Config::default())
        .unwrap_err();
    assert_eq!(err.code, "E-SCHEDULE");
    assert!(err.message.contains("*_in"));

    // Invalid namespace syntax rejected cleanly.
    for bad_ns in ["", "Combat", "a.b", "a[0]", "a::", "::a", "a::::b", "a b"] {
        let mut wt = World::new();
        let err = wt.register_component_in::<Pos>(bad_ns).unwrap_err();
        assert_eq!(err.code, "E-SCHEDULE", "namespace `{bad_ns}` should fail");
    }

    // Component with out-of-range default fails registration,
    // while Resource with valid explicit initial value SUCCEEDS!
    assert_eq!(
        w.register_component::<StrictConfig>().unwrap_err().code,
        "E-SCHEDULE"
    );
    assert_eq!(
        w.register_resource(StrictConfig { width: 0, seed: 1 })
            .unwrap_err()
            .code,
        "E-SCHEDULE"
    );
    let res_idx = w
        .register_resource(StrictConfig {
            width: 64,
            seed: 9_007_199_254_740_993,
        })
        .unwrap();

    // `World::describe()` preserves exact 64-bit integer bounds losslessly!
    let desc = w.describe();
    let strict_desc = &desc.as_array().unwrap()[res_idx];
    assert_eq!(strict_desc["name"], "strict_config");
    assert_eq!(strict_desc["kind"], "resource");
    let seed_field = &strict_desc["fields"][1];
    assert_eq!(seed_field["name"], "seed");
    assert_eq!(seed_field["range"], json!([0, 9_007_199_254_740_993u64]));
}

#[test]
fn world_path_reflection_atomicity_and_error_codes() {
    let mut w = World::new();
    let pos_id = w.register_component::<Pos>().unwrap();
    let hp_id = w.register_component_in::<Health>("combat").unwrap();
    w.register_resource_in("combat", plugin_a::Config { scale: 1.5 })
        .unwrap();
    w.register_event::<HitEvent>().unwrap();
    w.register_opaque(
        "physics::sim",
        vec![1i32, 2, 3],
        Arc::new(|v: &Vec<i32>| v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Arc::new(|b: &[u8]| {
            let (chunks, rem) = b.as_chunks::<4>();
            if !rem.is_empty() {
                return Err(Error::snapshot("bad physics bytes"));
            }
            Ok(chunks.iter().copied().map(i32::from_le_bytes).collect())
        }),
    )
    .unwrap();

    // Empty column `[*]` set STILL validates field name, JSON type, and declared ranges!
    assert_eq!(
        w.set("combat::health[*].bogus", &json!(1))
            .unwrap_err()
            .code,
        "E-PATH"
    );
    assert_eq!(
        w.set("combat::health[*].hp", &json!("bad"))
            .unwrap_err()
            .code,
        "E-PATH"
    );
    assert_eq!(
        w.set("combat::health[*].hp", &json!(0)).unwrap_err().code,
        "E-RANGE"
    );
    w.set("combat::health[*].hp", &json!(50)).unwrap();

    let e0 = w.spawn();
    let e1 = w.spawn();
    w.insert(
        e0,
        Pos {
            p: Vec3::new(1.0, 2.0, 3.0),
        },
    );
    w.insert(e0, Health { hp: 80 });
    w.insert(e1, Health { hp: 40 });
    assert!(w.has(pos_id, e0));
    assert!(!w.has(pos_id, e1));

    // Read & mutate global and namespaced paths.
    assert_eq!(w.get("pos[0].p").unwrap(), json!([1.0, 2.0, 3.0]));
    assert_eq!(w.get("combat::health[0].hp").unwrap(), json!(80));
    assert_eq!(w.get("combat::health[*].hp").unwrap(), json!([80, 40]));
    assert_eq!(
        w.path_entities("combat::health[*]").unwrap(),
        Some(vec![e0, e1])
    );
    assert_eq!(w.path_entities("combat::health[0]").unwrap(), None);
    assert_eq!(w.path_entities("combat::config").unwrap(), None);

    // E-RANGE preserved through `World::set` and leaves target + stamps untouched!
    w.set_now_all(10);
    let err = w.set("combat::health[0].hp", &json!(101)).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert_eq!(w.get("combat::health[0].hp").unwrap(), json!(80));
    assert!(!w.column::<Health>().changed_since(e0, 5));

    // All-or-nothing `[*]` failure leaves earlier entity untouched.
    let err = w.set("combat::health[*].hp", &json!(0)).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert_eq!(w.get("combat::health[*].hp").unwrap(), json!([80, 40]));
    assert!(!w.column::<Health>().changed_since(e0, 5));

    // Atomic `insert_json`: failing on invalid field MUST NOT leave default component attached!
    let e2 = w.spawn();
    let err = w.insert_json(e2, hp_id, &json!({"hp": 0})).unwrap_err();
    assert_eq!(err.code, "E-RANGE");
    assert!(!w.has(hp_id, e2));

    w.insert_json(e2, hp_id, &json!({"hp": 77})).unwrap();
    assert!(w.has(hp_id, e2));
    assert_eq!(w.get("combat::health[2].hp").unwrap(), json!(77));

    // Event & opaque path semantics.
    assert_eq!(w.get("hit_event").unwrap(), json!([]));
    assert_eq!(w.set("hit_event", &json!([])).unwrap_err().code, "E-PATH");
    let op = w.get("physics::sim").unwrap();
    assert_eq!(op["opaque"], true);
    assert_eq!(op["bytes"], 12);
    assert_eq!(w.get("physics::sim.foo").unwrap_err().code, "E-PATH");
    assert_eq!(
        w.set("physics::sim", &json!({})).unwrap_err().code,
        "E-PATH"
    );

    // Borrow conflict returns E-ACCESS.
    {
        let _guard = w.column_mut::<Health>();
        assert_eq!(w.try_column::<Health>().unwrap_err().code, "E-ACCESS");
        assert_eq!(w.get("combat::health[0].hp").unwrap_err().code, "E-ACCESS");
        assert_eq!(
            w.set("combat::health[0].hp", &json!(50)).unwrap_err().code,
            "E-ACCESS"
        );
    }

    // Wrong kind access returns E-ACCESS.
    assert_eq!(w.try_resource::<Health>().unwrap_err().code, "E-ACCESS");

    // Malformed path syntax returns E-PATH.
    for bad in [
        "",
        "pos.",
        "pos[]",
        "pos[0",
        "pos0]",
        "pos",
        "combat::config[0]",
        "unknown_store",
        "pos[999]",
    ] {
        assert_eq!(
            w.get(bad).unwrap_err().code,
            "E-PATH",
            "path `{bad}` should fail with E-PATH"
        );
    }

    // Despawn removes all components; inserting onto dead entity is safely ignored.
    assert!(w.despawn(e0));
    assert!(!w.is_alive(e0));
    assert!(!w.has(pos_id, e0));
    assert!(!w.has(hp_id, e0));
    w.insert(e0, Pos { p: Vec3::ONE });
    assert!(!w.has(pos_id, e0));
    assert_eq!(
        w.insert_json(e0, pos_id, &json!({})).unwrap_err().code,
        "E-PATH"
    );
}

#[test]
fn events_window_cursors_hash_invariance_and_tail_snapshots() {
    let mut w_no_cur = World::new();
    let mut w_cur = World::new();
    for w in [&mut w_no_cur, &mut w_cur] {
        w.register_event::<HitEvent>().unwrap();
        w.register_event::<SpawnEvent>().unwrap();
    }

    // Attach multiple presentation cursors ONLY to `w_cur`.
    let mut cur_now = w_cur
        .event_cursor::<HitEvent>(Tail::Now, 0, 0.0, 60, 0)
        .unwrap();
    let mut cur_sec = w_cur
        .event_cursor::<HitEvent>(Tail::Seconds(10.0), 0, 0.0, 60, 0)
        .unwrap();
    // NaN and negative Tail::Seconds must never panic.
    let _cur_nan = w_cur
        .event_cursor::<HitEvent>(Tail::Seconds(f32::NAN), 0, 0.0, 60, 0)
        .unwrap();
    let _cur_neg = w_cur
        .event_cursor::<SpawnEvent>(Tail::Seconds(-5.0), 0, 0.0, 60, 0)
        .unwrap();

    let mut sys_cursor = 0u64;
    let dt = 1.0 / 60.0;
    for tick in 0..30u64 {
        let now = (tick as f64) * dt;
        w_no_cur.new_tick(tick, now);
        w_cur.new_tick(tick, now);

        let hit = HitEvent {
            target: Entity::new(tick as u32, 0),
            amount: (tick as u32) * 5,
        };
        let sp = SpawnEvent {
            who: Entity::new(tick as u32, 0),
            tag: format!("t{tick}"),
        };
        w_no_cur.send_event(tick, now, hit.clone()).unwrap();
        w_no_cur.send_event(tick, now, sp.clone()).unwrap();
        w_cur.send_event(tick, now, hit).unwrap();
        w_cur.send_event(tick, now, sp).unwrap();

        // Simulation state hashes and serialized state bytes MUST be bit-for-bit identical
        // regardless of presentation cursors!
        assert_eq!(w_no_cur.canonical_hash(), w_cur.canonical_hash());
        assert_eq!(w_no_cur.to_bytes(), w_cur.to_bytes());
    }

    // Without cursors, only the 2-tick window (ticks 28 & 29) is retained.
    assert_eq!(w_no_cur.events::<HitEvent>().window_len(), 2);
    assert_eq!(w_no_cur.events::<HitEvent>().retained_len(), 2);
    // With a 10s cursor, all 30 events are retained in memory while window_len is still 2!
    assert_eq!(w_cur.events::<HitEvent>().window_len(), 2);
    assert_eq!(w_cur.events::<HitEvent>().retained_len(), 30);

    // Simulation reader (`read_from`) only sees the 2-tick window (never older tail events).
    let sys_seen = w_cur.events::<HitEvent>().read_from(&mut sys_cursor);
    assert_eq!(sys_seen.len(), 2);
    assert_eq!(sys_seen[0].amount, 28 * 5);
    assert_eq!(sys_seen[1].amount, 29 * 5);

    // Presentation cursors see all 30 events with increasing global cross-type order!
    let got_now = w_cur.events_since(&mut cur_now, 29.0 * dt, 60, 0).unwrap();
    assert_eq!(got_now.len(), 30);
    assert_eq!(got_now[0].tick, 0);
    assert_eq!(got_now[0].order, 0);
    assert_eq!(got_now[1].order, 2); // SpawnEvent took order 1
    assert_eq!(cur_now.lost, 0);
    assert!(!cur_now.restored);

    // Tail snapshot round-trip preserves older tail events + send times + global order!
    let state_bytes = w_cur.to_bytes();
    let tail_bytes = w_cur.put_tail();
    assert!(!tail_bytes.is_empty());
    assert!(w_no_cur.put_tail().is_empty());

    let mut w_restored = World::new();
    w_restored.register_event::<HitEvent>().unwrap();
    w_restored.register_event::<SpawnEvent>().unwrap();
    w_restored.from_bytes(&state_bytes).unwrap();
    w_restored
        .take_tail_with(&tail_bytes, &mut DecodeCtx::default())
        .unwrap();
    assert_eq!(w_restored.canonical_hash(), w_cur.canonical_hash());
    assert_eq!(w_restored.events::<HitEvent>().retained_len(), 30);

    // Cross-world cursor reuse sets `cursor.restored == true` even when both worlds have `restores == 0`!
    let restored_events = w_restored
        .events_since(&mut cur_sec, 29.0 * dt, 60, 0)
        .unwrap();
    assert!(cur_sec.restored);
    assert_eq!(restored_events.len(), 30);

    // Retime without tail reconstructs monotonic send times and global order.
    let mut w_notail = World::new();
    w_notail.register_event::<HitEvent>().unwrap();
    w_notail.register_event::<SpawnEvent>().unwrap();
    w_notail.from_bytes(&state_bytes).unwrap();
    w_notail.retime_events(29, 29.0 * dt, dt);
    let mut c_nt = w_notail
        .event_cursor::<HitEvent>(Tail::Seconds(5.0), 29, 29.0 * dt, 60, 1)
        .unwrap();
    let nt_events = w_notail.events_since(&mut c_nt, 29.0 * dt, 60, 1).unwrap();
    assert_eq!(nt_events.len(), 2);
    assert!(nt_events[0].time <= nt_events[1].time);

    // Cursor churn detection climbs when a cursor is dropped and recreated on consecutive ticks.
    for t in 31..35u64 {
        let _ephemeral = w_no_cur
            .event_cursor::<HitEvent>(Tail::Now, t, (t as f64) * dt, 60, 0)
            .unwrap();
    }
    assert_eq!(w_no_cur.cursor_churn::<HitEvent>().unwrap(), 4);
}

#[test]
fn world_atomic_snapshot_restore_validation_and_canonical_hash() {
    let make_world = || {
        let mut w = World::new();
        w.register_component::<Pos>().unwrap();
        w.register_component_in::<Health>("combat").unwrap();
        w.register_resource_in("combat", plugin_a::Config { scale: 2.0 })
            .unwrap();
        w.register_event::<HitEvent>().unwrap();
        w.register_opaque(
            "opaque_counter",
            42u64,
            Arc::new(|v: &u64| v.to_le_bytes().to_vec()),
            Arc::new(|b: &[u8]| {
                if b.len() != 8 {
                    return Err(Error::snapshot("expected 8 bytes for opaque_counter"));
                }
                Ok(u64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
            }),
        )
        .unwrap();
        w
    };

    let mut w = make_world();
    let e0 = w.spawn();
    let e1 = w.spawn();
    let _e2 = w.spawn();
    w.despawn(e1); // creates free-list entry
    w.insert(
        e0,
        Pos {
            p: Vec3::new(-0.0, 5.0, 2.5),
        },
    );
    w.insert(e0, Health { hp: 90 });
    w.send_event(
        0,
        0.0,
        HitEvent {
            target: e0,
            amount: 15,
        },
    )
    .unwrap();
    *w.opaque_mut::<u64>() = 999;

    // Canonical hash collapses -0.0 == +0.0 while snapshot bytes preserve exact -0.0 sign bit.
    let mut w_pos_zero = make_world();
    let p0 = w_pos_zero.spawn();
    let p1 = w_pos_zero.spawn();
    let _p2 = w_pos_zero.spawn();
    w_pos_zero.despawn(p1);
    w_pos_zero.insert(
        p0,
        Pos {
            p: Vec3::new(0.0, 5.0, 2.5),
        },
    );
    w_pos_zero.insert(p0, Health { hp: 90 });
    w_pos_zero
        .send_event(
            0,
            0.0,
            HitEvent {
                target: p0,
                amount: 15,
            },
        )
        .unwrap();
    *w_pos_zero.opaque_mut::<u64>() = 999;
    assert_eq!(w.canonical_hash(), w_pos_zero.canonical_hash());

    let snap = w.to_bytes();
    let mut restored = make_world();
    restored.from_bytes(&snap).unwrap();
    assert_eq!(restored.canonical_hash(), w.canonical_hash());
    assert_eq!(restored.entity_hash(), w.entity_hash());
    assert_eq!(restored.store_hash(0), w.store_hash(0));
    assert_eq!(*restored.opaque::<u64>(), 999);
    // Exact -0.0 bit survived snapshot round-trip.
    assert_eq!(
        restored.column::<Pos>().get(e0).unwrap().p.x.to_bits(),
        (-0.0_f32).to_bits()
    );

    // ATOMICITY TEST: corrupt the very last byte (inside opaque_counter, store #4).
    // Restoring into `baseline` MUST fail with E-SNAPSHOT and leave `baseline` 100% untouched!
    let mut baseline = make_world();
    let b0 = baseline.spawn();
    baseline.insert(
        b0,
        Pos {
            p: Vec3::new(9.0, 9.0, 9.0),
        },
    );
    *baseline.opaque_mut::<u64>() = 7;
    let baseline_hash = baseline.canonical_hash();
    let baseline_bytes = baseline.to_bytes();

    // Truncate last byte of `snap`.
    let truncated = &snap[..snap.len() - 1];
    assert_eq!(
        baseline.from_bytes(truncated).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(baseline.canonical_hash(), baseline_hash);
    assert_eq!(baseline.to_bytes(), baseline_bytes);

    // Trailing byte rejected atomically.
    let mut with_extra = snap.clone();
    with_extra.push(0xff);
    assert_eq!(
        baseline.from_bytes(&with_extra).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(baseline.canonical_hash(), baseline_hash);

    // Tight allocation budget rejects snapshot atomically without modifying baseline.
    let tiny = DecodeLimits {
        max_alloc_bytes: 8,
        ..DecodeLimits::default()
    };
    assert_eq!(
        baseline
            .from_bytes_with_limits(&snap, tiny)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    assert_eq!(baseline.canonical_hash(), baseline_hash);

    // Corrupt column referencing a DEAD entity (`e1` at index 1, gen 0) rejected atomically.
    let mut w_one = World::new();
    w_one.register_component::<Pos>().unwrap();
    let pos_schema = w_one.info()[0].schema_hash();
    let live0 = w_one.spawn();
    w_one.insert(live0, Pos { p: Vec3::ONE });
    let before_hash = w_one.canonical_hash();

    let mut dead_row_snap = Vec::new();
    let mut dead_ents = Entities::default();
    let d0 = dead_ents.alloc();
    let d1 = dead_ents.alloc();
    dead_ents.free(d1);
    dead_ents.put(&mut dead_row_snap);
    1u32.put(&mut dead_row_snap); // 1 store
    String::from("pos").put(&mut dead_row_snap);
    0u8.put(&mut dead_row_snap); // Kind::Component
    pos_schema.put(&mut dead_row_snap);
    let mut col_bytes = Vec::new();
    1u32.put(&mut col_bytes); // 1 row
    d1.put(&mut col_bytes); // DEAD entity!
    1u64.put(&mut col_bytes);
    Reflect::put(&Pos::default(), &mut col_bytes);
    (col_bytes.len() as u64).put(&mut dead_row_snap);
    dead_row_snap.extend_from_slice(&col_bytes);

    let dead_err = w_one.from_bytes(&dead_row_snap).unwrap_err();
    assert_eq!(dead_err.code, "E-SNAPSHOT");
    assert!(
        dead_err.message.contains("dead or invalid entity"),
        "expected dead-entity error, got: {}",
        dead_err.message
    );
    assert_eq!(w_one.canonical_hash(), before_hash);

    // Duplicate entity row in a single column snapshot rejected atomically.
    let mut dup_row_snap = Vec::new();
    let mut two_ents = Entities::default();
    let _t0 = two_ents.alloc();
    let _t1 = two_ents.alloc();
    two_ents.put(&mut dup_row_snap);
    1u32.put(&mut dup_row_snap);
    String::from("pos").put(&mut dup_row_snap);
    0u8.put(&mut dup_row_snap);
    pos_schema.put(&mut dup_row_snap);
    let mut dup_col = Vec::new();
    2u32.put(&mut dup_col);
    d0.put(&mut dup_col);
    1u64.put(&mut dup_col);
    Reflect::put(&Pos::default(), &mut dup_col);
    d0.put(&mut dup_col); // duplicate entity!
    2u64.put(&mut dup_col);
    Reflect::put(&Pos::default(), &mut dup_col);
    (dup_col.len() as u64).put(&mut dup_row_snap);
    dup_row_snap.extend_from_slice(&dup_col);
    let dup_err = w_one.from_bytes(&dup_row_snap).unwrap_err();
    assert_eq!(dup_err.code, "E-SNAPSHOT");
    assert!(
        dup_err.message.contains("duplicate row"),
        "expected duplicate-row error, got: {}",
        dup_err.message
    );
    assert_eq!(w_one.canonical_hash(), before_hash);

    // `non_finite` and `out_of_range` / `store_out_of_range` scan components, resources, and events.
    w.set_now_all(5);
    w.column_mut::<Health>().get_mut(e0).unwrap().hp = 0;
    assert!(w.out_of_range().is_some());
    assert!(
        w.store_out_of_range(1, 5)
            .unwrap()
            .unwrap()
            .contains("combat::health[0].hp")
    );
    assert!(w.store_out_of_range(1, 6).unwrap().is_none()); // written at run 5, not >= 6

    w.column_mut::<Pos>().get_mut(e0).unwrap().p.y = f32::NAN;
    assert_eq!(w.non_finite(), Some(("pos", Some(e0), "p")));

    // Check `Kind::name` coverage.
    assert_eq!(Kind::Component.name(), "component");
    assert_eq!(Kind::Resource.name(), "resource");
    assert_eq!(Kind::Event.name(), "event");
    assert_eq!(Kind::Opaque.name(), "opaque");
}

// ===========================================================================
// Adversarial review regression tests (P0 #1-#2, P1 #1-#10, P2 sweeps)
// ===========================================================================

reflect! {
    /// Identical wire layout to `HitEvent`, used to test tail store-name verification (P1 #2).
    pub struct AltHitEvent {
        pub target: Entity,
        pub amount: u32 [0..=1000] = 10,
    }
}

reflect! {
    /// Zero-sized reflected marker component (P1 #10).
    pub struct Tag {}
}

reflect! {
    /// Zero-sized reflected event (P1 #10).
    pub struct Ping {}
}

#[test]
#[should_panic(expected = "mismatched generation")]
fn column_insert_panics_on_mismatched_generation_same_index() {
    let mut col: Column<u32> = Column::new();
    col.insert(Entity::new(0, 0), 10);
    // Inserting a different generation without first removing the old one MUST panic (P1 #1).
    col.insert(Entity::new(0, 1), 20);
}

#[test]
#[should_panic(expected = "does not match current tick floor")]
fn events_send_panics_on_mismatched_tick_floor() {
    let mut ev: Events<u32> = Events::default();
    ev.send(1, 0.016, 0, 42);
}

#[test]
#[should_panic(expected = "time must be finite")]
fn events_send_panics_on_negative_time() {
    let mut ev: Events<u32> = Events::default();
    ev.send(0, -0.1, 0, 42);
}

#[test]
#[should_panic(expected = "regressed below current floor")]
fn events_new_tick_panics_on_tick_regression() {
    let mut ev: Events<u32> = Events::default();
    ev.new_tick(5, 0.5);
    ev.new_tick(4, 0.4);
}

#[test]
#[should_panic(expected = "simulation time must be finite")]
fn events_new_tick_panics_on_non_finite_time() {
    let mut ev: Events<u32> = Events::default();
    ev.new_tick(1, f64::NAN);
}

#[test]
fn events_send_validation_and_tail_forgeries_are_rejected_atomically() {
    let mut w = World::new();
    w.register_event::<HitEvent>().unwrap();
    w.register_event::<AltHitEvent>().unwrap();

    // P1 #4: `send_event` rejects invalid time / mismatched tick WITHOUT advancing `next_order()`.
    let bad_times = [
        f64::NAN,
        -0.01,
        f64::INFINITY,
        f64::NEG_INFINITY,
        MAX_EVENT_TIME_S + 1e12,
    ];
    for t in bad_times {
        assert_eq!(
            w.send_event(0, t, HitEvent::default()).unwrap_err().code,
            "E-DETERMINISM"
        );
    }
    assert_eq!(
        w.send_event(1, 0.016, HitEvent::default())
            .unwrap_err()
            .code,
        "E-DETERMINISM"
    );
    // First valid event MUST still receive order 0!
    let mut cur = w
        .event_cursor::<HitEvent>(Tail::Seconds(60.0), 0, 0.0, 60, 0)
        .unwrap();
    w.send_event(
        0,
        0.0,
        HitEvent {
            target: e(0),
            amount: 1,
        },
    )
    .unwrap();
    let got = w.events_since(&mut cur, 0.0, 60, 0).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].order, 0);

    // Advance across ticks 1..=10 sending at tick 5 and tick 9.
    for tick in 1..=10u64 {
        let now = (tick as f64) * (1.0 / 60.0);
        w.new_tick(tick, now);
        if tick == 5 || tick == 9 {
            w.send_event(
                tick,
                now,
                HitEvent {
                    target: e(tick as u32),
                    amount: tick as u32,
                },
            )
            .unwrap();
        }
    }
    // `w` now has: tail = [E@0, E@5], window = [E@9], floor = 10, next = 3.
    let hash_before = w.canonical_hash();
    assert_eq!(w.events::<HitEvent>().window_len(), 1);
    assert_eq!(w.events::<HitEvent>().retained_len(), 3);

    // P0 #2: Calling `take_tail_with` onto a world that ALREADY holds tail events
    // (even with a forged `old = 0, floor = 6` trying to pull E@5 into the window) MUST FAIL!
    let hit_schema = w.info()[w.index_by_name("hit_event").unwrap()].schema_hash();
    let alt_hit_schema = w.info()[w.index_by_name("alt_hit_event").unwrap()].schema_hash();
    let mut forged_pull = Vec::new();
    10u64.put(&mut forged_pull); // orders
    2u32.put(&mut forged_pull); // 2 event stores
    // Store 0: hit_event with floor = 6, old = 0, total = 3
    String::from("hit_event").put(&mut forged_pull);
    hit_schema.put(&mut forged_pull);
    let mut hit_tail = Vec::new();
    6u64.put(&mut hit_tail); // forged floor = 6
    0u32.put(&mut hit_tail); // old = 0
    3u32.put(&mut hit_tail); // total = 3
    for k in 0..3u64 {
        (k as f64).put(&mut hit_tail);
        k.put(&mut hit_tail);
    }
    (hit_tail.len() as u64).put(&mut forged_pull);
    forged_pull.extend_from_slice(&hit_tail);
    // Store 1: alt_hit_event empty
    String::from("alt_hit_event").put(&mut forged_pull);
    alt_hit_schema.put(&mut forged_pull);
    let mut alt_tail = Vec::new();
    10u64.put(&mut alt_tail);
    0u32.put(&mut alt_tail);
    0u32.put(&mut alt_tail);
    (alt_tail.len() as u64).put(&mut forged_pull);
    forged_pull.extend_from_slice(&alt_tail);

    let forged_pull_err = w
        .take_tail_with(&forged_pull, &mut DecodeCtx::default())
        .unwrap_err();
    assert_eq!(forged_pull_err.code, "E-SNAPSHOT");
    assert!(
        forged_pull_err
            .message
            .contains("already contains tail events"),
        "expected duplicate-tail rejection, got: {}",
        forged_pull_err.message
    );
    assert_eq!(w.canonical_hash(), hash_before);
    assert_eq!(w.events::<HitEvent>().window_len(), 1);

    // P2 #12: Empty tail buffer rejected with E-SNAPSHOT.
    let snap = w.to_bytes();
    let tail = w.put_tail();
    let mut fresh = World::new();
    fresh.register_event::<HitEvent>().unwrap();
    fresh.register_event::<AltHitEvent>().unwrap();
    fresh.from_bytes(&snap).unwrap();
    assert_eq!(
        fresh
            .take_tail_with(&[], &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // P1 #2: Swapped identical-layout event stores MUST reject tail due to store-name header!
    let mut swapped = World::new();
    swapped.register_event::<AltHitEvent>().unwrap();
    swapped.register_event::<HitEvent>().unwrap();
    assert_eq!(
        swapped
            .take_tail_with(&tail, &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // P1 #2: Wrong event store count rejected!
    let mut fewer = World::new();
    fewer.register_event::<HitEvent>().unwrap();
    assert_eq!(
        fewer
            .take_tail_with(&tail, &mut DecodeCtx::default())
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );

    // Helper to build a single-store tail targeting `hit_event` + empty `alt_hit_event`.
    let make_tail = |orders: u64, floor: u64, front: &[(u64, HitEvent)], meta: &[(f64, u64)]| {
        let mut buf = Vec::new();
        orders.put(&mut buf);
        2u32.put(&mut buf);
        String::from("hit_event").put(&mut buf);
        hit_schema.put(&mut buf);
        let mut ht = Vec::new();
        floor.put(&mut ht);
        (front.len() as u32).put(&mut ht);
        for (tk, ev) in front {
            tk.put(&mut ht);
            Reflect::put(ev, &mut ht);
        }
        (meta.len() as u32).put(&mut ht);
        for &(tm, ord) in meta {
            tm.put(&mut ht);
            ord.put(&mut ht);
        }
        (ht.len() as u64).put(&mut buf);
        buf.extend_from_slice(&ht);
        String::from("alt_hit_event").put(&mut buf);
        alt_hit_schema.put(&mut buf);
        let mut at = Vec::new();
        floor.put(&mut at);
        0u32.put(&mut at);
        0u32.put(&mut at);
        (at.len() as u64).put(&mut buf);
        buf.extend_from_slice(&at);
        buf
    };

    // P0 #2: Forged floor = 11 pushes existing window event E@9 out of window -> REJECTED!
    let bad_floor_high = make_tail(10, 11, &[], &[(0.15, 0)]);
    let err_fh = fresh
        .take_tail_with(&bad_floor_high, &mut DecodeCtx::default())
        .unwrap_err();
    assert_eq!(err_fh.code, "E-SNAPSHOT");
    assert!(
        err_fh
            .message
            .contains("does not match restored simulation window"),
        "expected floor mismatch, got: {}",
        err_fh.message
    );

    // P0 #2: Forged floor = 8 < window event E@9 -> REJECTED!
    let bad_floor_low = make_tail(10, 8, &[], &[(0.15, 0)]);
    let err_fl = fresh
        .take_tail_with(&bad_floor_low, &mut DecodeCtx::default())
        .unwrap_err();
    assert_eq!(err_fl.code, "E-SNAPSHOT");
    assert!(
        err_fl
            .message
            .contains("does not match restored simulation window"),
        "expected floor mismatch, got: {}",
        err_fl.message
    );

    // P0 #2: Forged tail entry at tick 9 (inside window for floor 10) -> REJECTED!
    let bad_front_in_win = make_tail(10, 10, &[(9, HitEvent::default())], &[(0.1, 0), (0.15, 1)]);
    let err_fiw = fresh
        .take_tail_with(&bad_front_in_win, &mut DecodeCtx::default())
        .unwrap_err();
    assert_eq!(err_fiw.code, "E-SNAPSHOT");
    assert!(
        err_fiw.message.contains("falls inside simulation window"),
        "expected in-window tail rejection, got: {}",
        err_fiw.message
    );

    // P1 #5: Negative time, f64::MAX time, NaN time, order >= max_orders, non-increasing order -> ALL REJECTED!
    for (bad_meta, expected_sub) in [
        (vec![(-1.0, 0)], "invalid send time"),
        (vec![(f64::MAX, 0)], "invalid send time"),
        (vec![(f64::NAN, 0)], "invalid send time"),
        (vec![(0.15, 10)], "out of bounds for world orders"), // order == max_orders
    ] {
        let bad = make_tail(10, 10, &[], &bad_meta);
        let err_m = fresh
            .take_tail_with(&bad, &mut DecodeCtx::default())
            .unwrap_err();
        assert_eq!(err_m.code, "E-SNAPSHOT");
        assert!(
            err_m.message.contains(expected_sub),
            "expected `{expected_sub}`, got: {}",
            err_m.message
        );
    }
    let bad_dup_order = make_tail(
        10,
        10,
        &[(5, HitEvent::default())],
        &[(0.08, 2), (0.15, 2)], // duplicate order
    );
    let err_dup = fresh
        .take_tail_with(&bad_dup_order, &mut DecodeCtx::default())
        .unwrap_err();
    assert_eq!(err_dup.code, "E-SNAPSHOT");
    assert!(
        err_dup.message.contains("not strictly increasing"),
        "expected non-increasing order error, got: {}",
        err_dup.message
    );

    // Valid tail succeeds, preserves hash, and cannot be applied a second time!
    fresh
        .take_tail_with(&tail, &mut DecodeCtx::default())
        .unwrap();
    assert_eq!(fresh.canonical_hash(), hash_before);
    assert_eq!(fresh.events::<HitEvent>().retained_len(), 3);
    let err_twice = fresh
        .take_tail_with(&tail, &mut DecodeCtx::default())
        .unwrap_err();
    assert_eq!(err_twice.code, "E-SNAPSHOT");
    assert!(
        err_twice.message.contains("already contains tail events"),
        "expected duplicate-tail rejection, got: {}",
        err_twice.message
    );
}

#[test]
fn events_decode_fresh_span_floor_infinity_tail_lost_and_same_world_restore() {
    // P1 #3: `Events::decode_fresh` rejects window spanning >= 2 ticks (tick 0 and tick 2).
    let mut w = World::new();
    let ev_store = w.register_event::<HitEvent>().unwrap();
    let hit_schema = w.info()[ev_store].schema_hash();

    let mut bad_span_snap = Vec::new();
    Entities::default().put(&mut bad_span_snap);
    1u32.put(&mut bad_span_snap);
    String::from("hit_event").put(&mut bad_span_snap);
    2u8.put(&mut bad_span_snap); // Kind::Event
    hit_schema.put(&mut bad_span_snap);
    let mut ev_bytes = Vec::new();
    2u64.put(&mut ev_bytes); // next = 2
    2u32.put(&mut ev_bytes); // n = 2
    0u64.put(&mut ev_bytes); // seq 0
    0u64.put(&mut ev_bytes); // tick 0
    Reflect::put(&HitEvent::default(), &mut ev_bytes);
    1u64.put(&mut ev_bytes); // seq 1
    2u64.put(&mut ev_bytes); // tick 2 (span = 2 >= 2 -> invalid!)
    Reflect::put(&HitEvent::default(), &mut ev_bytes);
    (ev_bytes.len() as u64).put(&mut bad_span_snap);
    bad_span_snap.extend_from_slice(&ev_bytes);

    let err_span = w.from_bytes(&bad_span_snap).unwrap_err();
    assert_eq!(err_span.code, "E-SNAPSHOT");
    assert!(
        err_span
            .message
            .contains("exceeds 2-tick simulation window"),
        "expected 2-tick span error, got: {}",
        err_span.message
    );

    // Also test corrupt `seq` and regressed `tick` in `Events::decode_fresh`.
    let make_ev_snap = |next: u64, rows: &[(u64, u64)]| {
        let mut buf = Vec::new();
        Entities::default().put(&mut buf);
        1u32.put(&mut buf);
        String::from("hit_event").put(&mut buf);
        2u8.put(&mut buf);
        hit_schema.put(&mut buf);
        let mut eb = Vec::new();
        next.put(&mut eb);
        (rows.len() as u32).put(&mut eb);
        for &(seq, tick) in rows {
            seq.put(&mut eb);
            tick.put(&mut eb);
            Reflect::put(&HitEvent::default(), &mut eb);
        }
        (eb.len() as u64).put(&mut buf);
        buf.extend_from_slice(&eb);
        buf
    };
    let err_seq = w
        .from_bytes(&make_ev_snap(2, &[(9, 0), (1, 0)]))
        .unwrap_err();
    assert_eq!(err_seq.code, "E-SNAPSHOT");
    assert!(
        err_seq.message.contains("has sequence"),
        "expected corrupt sequence error, got: {}",
        err_seq.message
    );
    let err_reg = w
        .from_bytes(&make_ev_snap(2, &[(0, 5), (1, 4)]))
        .unwrap_err();
    assert_eq!(err_reg.code, "E-SNAPSHOT");
    assert!(
        err_reg.message.contains("regressed below previous tick"),
        "expected regressed tick error, got: {}",
        err_reg.message
    );

    // P1 #3: `decode_fresh` restores `floor = prev_tick` so `store_out_of_range` works after tail-less restore!
    let mut w_oor = World::new();
    let oor_ev = w_oor.register_event::<HitEvent>().unwrap();
    w_oor.new_tick(5, 0.5);
    w_oor
        .send_event(
            5,
            0.5,
            HitEvent {
                target: e(0),
                amount: 50,
            },
        )
        .unwrap();
    w_oor.new_tick(6, 0.6);
    w_oor
        .send_event(
            6,
            0.6,
            HitEvent {
                target: e(0),
                amount: 9999,
            },
        ) // out of [0..=1000]!
        .unwrap();
    let oor_snap = w_oor.to_bytes();
    let mut w_oor_rt = World::new();
    let oor_rt_ev = w_oor_rt.register_event::<HitEvent>().unwrap();
    w_oor_rt.from_bytes(&oor_snap).unwrap();
    assert_eq!(w_oor_rt.events::<HitEvent>().floor(), 6);
    assert!(
        w_oor_rt
            .store_out_of_range(oor_rt_ev, 0)
            .unwrap()
            .unwrap()
            .contains("hit_event.amount")
    );
    let _ = oor_ev;

    // P1 #6: `Tail::Seconds(f32::INFINITY)` clamps to `TAIL_MAX_S` (120s), NOT 0s!
    let mut w_inf = World::new();
    w_inf.register_event::<HitEvent>().unwrap();
    let _keep_alive = w_inf
        .event_cursor::<HitEvent>(Tail::Seconds(f32::INFINITY), 0, 0.0, 1, 0)
        .unwrap();
    for tick in 0..=100u64 {
        let now = tick as f64;
        w_inf.new_tick(tick, now);
        w_inf
            .send_event(
                tick,
                now,
                HitEvent {
                    target: e(tick as u32),
                    amount: tick as u32,
                },
            )
            .unwrap();
    }
    let mut inf_cur = w_inf
        .event_cursor::<HitEvent>(Tail::Seconds(f32::INFINITY), 100, 100.0, 1, 0)
        .unwrap();
    let inf_got = w_inf.events_since(&mut inf_cur, 100.0, 1, 0).unwrap();
    assert_eq!(inf_got.len(), 101);
    assert!((TAIL_MAX_S - 120.0).abs() == 0.0);

    // P2 #1: Standalone `World::from_bytes` onto the SAME `World` rotates `event_timeline`,
    // flagging `cursor.restored == true` even when caller passes `restores = 0`!
    let inf_snap = w_inf.to_bytes();
    w_inf.from_bytes(&inf_snap).unwrap();
    let after_same_world_restore = w_inf.events_since(&mut inf_cur, 100.0, 1, 0).unwrap();
    assert!(inf_cur.restored);
    assert_eq!(after_same_world_restore.len(), 2); // 2-tick window (ticks 99 & 100)

    // P1 #10: `drain_cursor` `lost > 0` accounting when events age out past `TAIL_FLOOR_S` and `KEPT_MAX`.
    let mut w_loss = World::new();
    w_loss.register_event::<HitEvent>().unwrap();
    let mut slow_cur = w_loss
        .event_cursor::<HitEvent>(Tail::Now, 0, 0.0, 2, 0)
        .unwrap();
    for tick in 0..20u64 {
        let now = tick as f64; // 1s per tick, floor_ticks = 2, TAIL_FLOOR_S = 1.0s
        w_loss.new_tick(tick, now);
        w_loss
            .send_event(
                tick,
                now,
                HitEvent {
                    target: e(0),
                    amount: tick as u32,
                },
            )
            .unwrap();
    }
    let drained = w_loss.events_since(&mut slow_cur, 19.0, 2, 0).unwrap();
    assert!(slow_cur.lost > 0);
    assert_eq!(slow_cur.lost as usize + drained.len(), 20);

    // KEPT_MAX eviction under high event burst in a single tick.
    let mut w_burst = World::new();
    w_burst.register_event::<Ping>().unwrap();
    let mut burst_cur = w_burst
        .event_cursor::<Ping>(Tail::Seconds(60.0), 0, 0.0, 60, 0)
        .unwrap();
    w_burst.new_tick(0, 0.0);
    for _ in 0..(KEPT_MAX + 5) {
        w_burst.send_event(0, 0.0, Ping {}).unwrap();
    }
    w_burst.new_tick(2, 0.032);
    assert_eq!(w_burst.events::<Ping>().retained_len(), KEPT_MAX);
    let _ = w_burst.events_since(&mut burst_cur, 0.032, 60, 0).unwrap();
    assert_eq!(burst_cur.lost, 5);

    // P2 #5: `retime_events` with NaN, negative `dt`, huge `dt`, and `tick < e.tick` stays finite & >= 0.0.
    w.new_tick(10, 1.0);
    w.send_event(10, 1.0, HitEvent::default()).unwrap();
    for (tk, now, dt) in [
        (5, f64::NAN, 0.016),
        (5, -10.0, -5.0),
        (100, 10.0, f64::MAX),
        (0, f64::INFINITY, f64::NAN),
    ] {
        w.retime_events(tk, now, dt);
        let mut c = w
            .event_cursor::<HitEvent>(Tail::Seconds(10.0), tk, 0.0, 60, 0)
            .unwrap();
        let evs = w.events_since(&mut c, 0.0, 60, 0).unwrap();
        assert_eq!(evs.len(), 1);
        assert!(evs[0].time.is_finite() && evs[0].time >= 0.0);
    }
    assert_eq!(w.events_sent(ev_store, 10).len(), 1);
}

#[test]
fn world_fallible_accessors_schema_mismatches_zst_and_budgets() {
    let mut w = World::new();
    let pos_i = w.register_component::<Pos>().unwrap();
    let hp_i = w.register_component_in::<Health>("combat").unwrap();
    let tag_i = w.register_component::<Tag>().unwrap();
    let cfg_i = w
        .register_resource_in("combat", plugin_a::Config { scale: 2.0 })
        .unwrap();
    let hit_i = w.register_event::<HitEvent>().unwrap();
    let ping_i = w.register_event::<Ping>().unwrap();
    let op_i = w
        .register_opaque(
            "physics::state",
            vec![10u8; 64],
            Arc::new(|v: &Vec<u8>| v.clone()),
            Arc::new(|b: &[u8]| Ok(b.to_vec())),
        )
        .unwrap();

    // P2 #11: `register_opaque` invalid names, duplicate TypeId (with kind), and duplicate name (with kind).
    assert_eq!(
        w.register_opaque(
            "Bad::Name",
            0u8,
            Arc::new(|_: &u8| vec![]),
            Arc::new(|_: &[u8]| Ok(0)),
        )
        .unwrap_err()
        .code,
        "E-SCHEDULE"
    );
    let dup_tid = w
        .register_opaque(
            "other_buf",
            vec![1u8],
            Arc::new(|v: &Vec<u8>| v.clone()),
            Arc::new(|b: &[u8]| Ok(b.to_vec())),
        )
        .unwrap_err();
    assert_eq!(dup_tid.code, "E-SCHEDULE");
    assert!(dup_tid.message.contains("opaque"));
    let dup_name = w
        .register_opaque(
            "pos",
            0u16,
            Arc::new(|_: &u16| vec![]),
            Arc::new(|_: &[u8]| Ok(0)),
        )
        .unwrap_err();
    assert_eq!(dup_name.code, "E-SCHEDULE");
    assert!(dup_name.message.contains("component"));

    // P2 #9: Resource out-of-range error reports canonical namespaced name.
    let bad_res = w
        .register_resource_in("ui", plugin_b::Config { limit: 0 })
        .unwrap_err();
    assert_eq!(bad_res.code, "E-SCHEDULE");
    assert!(bad_res.message.contains("ui::config"));

    let e0 = w.spawn();
    let e1 = w.spawn();
    w.insert(
        e0,
        Pos {
            p: Vec3::new(1.0, 2.0, 3.0),
        },
    );
    w.insert(e0, Health { hp: 80 });
    w.insert(e0, Tag {});
    w.insert(e1, Tag {});
    w.send_event(
        0,
        0.0,
        HitEvent {
            target: e0,
            amount: 5,
        },
    )
    .unwrap();
    w.send_event(0, 0.0, Ping {}).unwrap();

    // P2 #7: Strict canonical entity index parsing rejects `+0`, `00`, `01`.
    for bad_ix in ["pos[+0]", "pos[00]", "pos[01]", "pos[-0]"] {
        assert_eq!(
            w.get(bad_ix).unwrap_err().code,
            "E-PATH",
            "`{bad_ix}` should fail"
        );
    }

    // P2 #8: `insert_json` patching an existing entity with empty `{}` does NOT bump change stamp.
    w.set_now_all(50);
    w.insert_json(e0, hp_i, &json!({})).unwrap();
    assert!(!w.column::<Health>().changed_since(e0, 49));
    // Attaching to a new entity with `{}` inserts default and DOES stamp.
    w.insert_json(e1, hp_i, &json!({})).unwrap();
    assert!(w.column::<Health>().changed_since(e1, 49));
    assert_eq!(w.get("combat::health[1].hp").unwrap(), json!(50));

    // `alive`, `entities_of`, `events_sent`, and `store_json` across all store kinds.
    assert_eq!(w.alive(), vec![e0, e1]);
    assert_eq!(w.entities_of(tag_i), vec![e0, e1]);
    assert_eq!(w.events_sent(hit_i, 0).len(), 1);
    assert_eq!(
        w.store_json(pos_i).unwrap(),
        json!({ "[0]": { "p": [1.0, 2.0, 3.0] } })
    );
    assert_eq!(w.store_json(cfg_i).unwrap(), json!({ "scale": 2.0 }));
    assert_eq!(w.store_json(ping_i).unwrap(), json!([{}]));
    assert_eq!(w.store_json(op_i).unwrap()["opaque"], true);
    assert_eq!(w.store_json(999).unwrap(), json!(null));

    // P1 #9: Borrow conflict returns `E-ACCESS` across ALL fallible accessors (never swallowed!).
    {
        let _hp_mut = w.column_mut::<Health>();
        assert_eq!(w.try_has(hp_i, e0).unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_entities_of(hp_i).unwrap_err().code, "E-ACCESS");
        assert_eq!(w.store_out_of_range(hp_i, 0).unwrap_err().code, "E-ACCESS");
        assert_eq!(w.store_json(hp_i).unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_non_finite().unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_out_of_range().unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_canonical_hash().unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_store_hash(hp_i).unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_to_bytes().unwrap_err().code, "E-ACCESS");
    }
    {
        let _ev_mut = w.events_mut::<HitEvent>();
        assert_eq!(w.cursor_churn::<HitEvent>().unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_events_sent(hit_i, 0).unwrap_err().code, "E-ACCESS");
        assert_eq!(w.try_put_tail().unwrap_err().code, "E-ACCESS");
    }

    // ZST component (`Tag`) + ZST event (`Ping`) snapshot & canonical hash round-trip.
    let snap = w.to_bytes();
    let mut rt = World::new();
    rt.register_component::<Pos>().unwrap();
    rt.register_component_in::<Health>("combat").unwrap();
    rt.register_component::<Tag>().unwrap();
    rt.register_resource_in("combat", plugin_a::Config { scale: 1.0 })
        .unwrap();
    rt.register_event::<HitEvent>().unwrap();
    rt.register_event::<Ping>().unwrap();
    rt.register_opaque(
        "physics::state",
        Vec::<u8>::new(),
        Arc::new(|v: &Vec<u8>| v.clone()),
        Arc::new(|b: &[u8]| Ok(b.to_vec())),
    )
    .unwrap();
    rt.from_bytes(&snap).unwrap();
    assert_eq!(rt.canonical_hash(), w.canonical_hash());
    assert_eq!(rt.column::<Tag>().len(), 2);
    assert_eq!(rt.events::<Ping>().window_len(), 1);

    // P1 #8: `Opaque::decode_fresh` charges `input.len()` BEFORE calling `LoadFn`.
    let load_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = Arc::clone(&load_called);
    let mut w_op = World::new();
    w_op.register_opaque(
        "big_blob",
        vec![7u8; 128],
        Arc::new(|v: &Vec<u8>| v.clone()),
        Arc::new(move |b: &[u8]| {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(b.to_vec())
        }),
    )
    .unwrap();
    let op_snap = w_op.to_bytes();
    let tight_op = DecodeLimits {
        max_alloc_bytes: 64,
        ..DecodeLimits::default()
    };
    assert_eq!(
        w_op.from_bytes_with_limits(&op_snap, tight_op)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    assert!(
        !load_called.load(std::sync::atomic::Ordering::SeqCst),
        "Opaque LoadFn must not run when input.len() exceeds alloc budget"
    );

    // P1 #10: `World::from_bytes` schema mismatch cases (count, store name, kind tag, per-store trailing bytes).
    let mut w_count = World::new();
    w_count.register_component::<Pos>().unwrap();
    assert_eq!(w_count.from_bytes(&snap).unwrap_err().code, "E-SNAPSHOT");

    let mut w_name = World::new();
    w_name.register_component::<Vel>().unwrap();
    let pos_only_snap = w_count.to_bytes();
    assert_eq!(
        w_name.from_bytes(&pos_only_snap).unwrap_err().code,
        "E-SNAPSHOT"
    );

    let mut w_kind = World::new();
    w_kind.register_resource(Pos::default()).unwrap();
    assert_eq!(
        w_kind.from_bytes(&pos_only_snap).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Trailing byte inside a single store payload rejected atomically.
    let mut inner_trailing = Vec::new();
    Entities::default().put(&mut inner_trailing);
    1u32.put(&mut inner_trailing);
    String::from("pos").put(&mut inner_trailing);
    0u8.put(&mut inner_trailing);
    w_count.info()[0].schema_hash().put(&mut inner_trailing);
    let mut col_with_extra = Vec::new();
    0u32.put(&mut col_with_extra); // 0 rows
    col_with_extra.push(0xaa); // unexpected trailing byte inside store!
    (col_with_extra.len() as u64).put(&mut inner_trailing);
    inner_trailing.extend_from_slice(&col_with_extra);
    let trailing_err = w_count.from_bytes(&inner_trailing).unwrap_err();
    assert_eq!(trailing_err.code, "E-SNAPSHOT");
    assert!(
        trailing_err.message.contains("trailing bytes"),
        "expected trailing-bytes error, got: {}",
        trailing_err.message
    );

    // P2 #3: Sparse-gap `Column::decode_fresh` rejects sparse-index allocation exceeding `max_alloc_bytes`
    // while accepting the exact fit.
    let mut w_sparse = World::new();
    w_sparse.register_component::<Tag>().unwrap();
    let mut last_e = Entity::default();
    for _ in 0..256 {
        last_e = w_sparse.spawn();
    }
    // Attach `Tag` ONLY to entity index 255 -> 1 row (16 bytes), sparse index needs 256 * 4 = 1024 bytes.
    w_sparse.insert(last_e, Tag {});
    let sparse_snap = w_sparse.to_bytes();
    // Entities table charges 256 * 5 = 1280 + 32 = 1312 bytes; row = 16; sparse = 1024 -> total ~2352 bytes.
    let too_tight_sparse = DecodeLimits {
        max_alloc_bytes: 2000,
        ..DecodeLimits::default()
    };
    let mut w_sparse_rt = World::new();
    w_sparse_rt.register_component::<Tag>().unwrap();
    assert_eq!(
        w_sparse_rt
            .from_bytes_with_limits(&sparse_snap, too_tight_sparse)
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    let exact_sparse = DecodeLimits {
        max_alloc_bytes: 2500,
        ..DecodeLimits::default()
    };
    w_sparse_rt
        .from_bytes_with_limits(&sparse_snap, exact_sparse)
        .unwrap();
    assert_eq!(w_sparse_rt.canonical_hash(), w_sparse.canonical_hash());
}
