//! Integration tests for nested reflected struct and indexed struct telemetry channels (#76).

use scrim_core::glam::Vec3;
use scrim_core::{
    App, Channel, Checking, Config, Detector, Expect, Expecting, Invariant, MAX_CHANNEL_DEPTH,
    Recording, Watching, reflect, reflect_enum,
};
use scrim_math::spatial::Xform;
use std::collections::BTreeMap;

reflect_enum! {
    pub enum Stance {
        Idle,
        Guard,
        Attack,
    }
}

reflect! {
    pub struct InnerStats {
        pub atk: u32 = 5,
        pub big_id: u64 = 9_007_199_254_740_997, // 2^53 + 5 (> f64 exact int range)
    }
}

reflect! {
    pub struct Avatar {
        pub gear: u32 = 1,
        pub hp: u32 = 10,
        pub alive: bool = true,
        pub stance: Stance = Stance::Idle,
        pub pos: Vec3 = Vec3::new(1.0, 2.0, 3.0),
        pub stats: InnerStats,
        pub label: String,
    }
}

reflect! {
    pub struct Empty {}
}

reflect! {
    pub struct FieldState {
        pub avatar: Avatar,
        pub maybe_avatar: Option<Avatar>,
        pub steps: u32 = 0,
        pub party: Vec<Avatar>,
        pub squad: [Avatar; 2],
        pub maybe_party: Option<Vec<Avatar>>,
        pub opt_party: Vec<Option<Avatar>>,
        pub avatar_grid: Vec<Vec<Avatar>>,
        pub stances: Vec<Stance>,
        pub opt_stance: Option<Stance>,
        pub opt_nums: Vec<Option<u32>>,
        pub empty: Empty,
        pub matrix: Vec<Vec<u32>>,
        pub xf: Xform,
    }
}

reflect! {
    pub struct Unit {
        pub active: bool = true,
        pub avatar: Avatar,
        pub party: Vec<Avatar>,
    }
}

reflect! {
    pub struct HitDetail {
        pub damage: i32 = 0,
        pub stance: Stance = Stance::Idle,
    }
}

reflect! {
    pub struct HitEvent {
        pub detail: HitDetail,
        pub hits: Vec<HitDetail>,
    }
}

reflect! {
    pub struct ChainNode {
        pub val: u32 = 42,
        pub next: Vec<ChainNode>,
    }
}

#[test]
fn issue_76_repro_nested_struct_and_indexed_party_resolve_and_sample() {
    let mut app = App::new();
    app.resource(FieldState {
        avatar: Avatar {
            gear: 3,
            hp: 25,
            alive: true,
            stance: Stance::Attack,
            pos: Vec3::new(4.0, 5.5, -2.0),
            stats: InnerStats {
                atk: 17,
                big_id: 9_007_199_254_740_997,
            },
            label: "hero".into(),
        },
        party: vec![
            Avatar {
                hp: 40,
                stance: Stance::Guard,
                pos: Vec3::new(10.0, 11.0, 12.0),
                ..Default::default()
            },
            Avatar {
                hp: 15,
                alive: false,
                ..Default::default()
            },
        ],
        squad: [
            Avatar {
                hp: 88,
                ..Default::default()
            },
            Avatar {
                hp: 77,
                ..Default::default()
            },
        ],
        maybe_avatar: Some(Avatar {
            hp: 99,
            ..Default::default()
        }),
        maybe_party: Some(vec![Avatar {
            hp: 61,
            ..Default::default()
        }]),
        opt_party: vec![
            Some(Avatar {
                hp: 53,
                ..Default::default()
            }),
            None,
        ],
        matrix: vec![vec![11, 22], vec![33, 44]],
        steps: 7,
        ..Default::default()
    });
    let sim = app.build(&Config::default()).unwrap();
    let empty = BTreeMap::new();

    // Direct field, nested struct scalar, nested bool, nested enum, nested Vec3 element,
    // deeply nested struct, Vec<Struct>, [Struct; N], Option<Struct>, Option<Vec<Struct>>,
    // Vec<Option<Struct>>, and 2D Vec<Vec<u32>>.
    let cases = [
        ("field_state.steps", 7.0f32),
        ("field_state.avatar.hp", 25.0),
        ("field_state.avatar.gear", 3.0),
        ("field_state.avatar.alive", 1.0),
        ("field_state.avatar.stance", 2.0),
        ("field_state.avatar.pos[1]", 5.5),
        ("field_state.avatar.stats.atk", 17.0),
        ("field_state.party[0].hp", 40.0),
        ("field_state.party[0].stance", 1.0),
        ("field_state.party[0].pos[2]", 12.0),
        ("field_state.party[1].hp", 15.0),
        ("field_state.party[1].alive", 0.0),
        ("field_state.squad[1].hp", 77.0),
        ("field_state.maybe_avatar.hp", 99.0),
        ("field_state.maybe_party[0].hp", 61.0),
        ("field_state.opt_party[0].hp", 53.0),
        ("field_state.matrix[1][0]", 33.0),
    ];
    for (path, expected) in cases {
        let ch = Channel::resolve(&sim.world, path)
            .unwrap_or_else(|e| panic!("failed to resolve `{path}`: {e}"));
        let vals = ch.sample(&sim.world, &empty).unwrap();
        assert_eq!(vals, vec![expected], "path `{path}`");
    }

    // Enum variants are sourced from the leaf FieldInfo (not the top-level struct).
    let stance_ch = Channel::resolve(&sim.world, "field_state.party[0].stance").unwrap();
    assert_eq!(stance_ch.variants, &["Idle", "Guard", "Attack"]);
    let hp_ch = Channel::resolve(&sim.world, "field_state.party[0].hp").unwrap();
    assert!(hp_ch.variants.is_empty());

    // None inside Vec<Option<Avatar>> yields NaN (distinct from 0).
    let none_ch = Channel::resolve(&sim.world, "field_state.opt_party[1].hp").unwrap();
    let none_vals = none_ch.sample(&sim.world, &empty).unwrap();
    assert_eq!(none_vals.len(), 1);
    assert!(none_vals[0].is_nan(), "expected NaN, got {:?}", none_vals);
}

#[test]
fn dynamic_list_shrink_and_option_none_stay_distinct_from_zero_and_preserve_i64_precision() {
    let mut app = App::new();
    app.resource(FieldState {
        avatar: Avatar {
            stats: InnerStats {
                atk: 5,
                big_id: 9_007_199_254_740_997,
            },
            ..Default::default()
        },
        maybe_avatar: Some(Avatar {
            hp: 12,
            ..Default::default()
        }),
        party: vec![Avatar {
            hp: 30,
            ..Default::default()
        }],
        ..Default::default()
    });
    app.system("shrink", |ctx| {
        let mut fs = ctx.res_mut::<FieldState>()?;
        if ctx.tick() == 1 {
            fs.party.clear();
            fs.maybe_avatar = None;
        } else if ctx.tick() == 2 {
            fs.party.push(Avatar {
                hp: 0,
                ..Default::default()
            });
        }
        Ok(())
    })
    .writes::<FieldState>();
    app.schedule("[[tick]]\nname = \"shrink\"\n").unwrap();
    let mut sim = app.build(&Config::default()).unwrap();

    let mut rec = Recording::new(
        &[
            "field_state.party[0].hp".into(),
            "field_state.maybe_avatar.hp".into(),
            "field_state.avatar.pos".into(),
        ],
        0,
    );
    rec.resolve(&sim.world).unwrap();

    // Exact 64-bit integer comparisons > 2^53 (2^53+5 != 2^53+4, though both share f64 rounding).
    let mut det_exact_hit = Watching::new(
        Detector {
            name: "exact_hit".into(),
            when: "field_state.avatar.stats.big_id == 9007199254740997".into(),
            budget: 10,
            from_tick: 0,
        },
        &sim,
    )
    .unwrap();
    let mut det_exact_miss = Watching::new(
        Detector {
            name: "exact_miss".into(),
            when: "field_state.avatar.stats.big_id == 9007199254740996".into(),
            budget: 0,
            from_tick: 0,
        },
        &sim,
    )
    .unwrap();
    // Missing Option::None must NOT look like 0 (must not fire `< 1`).
    let mut det_missing_not_zero = Watching::new(
        Detector {
            name: "missing_not_zero".into(),
            when: "field_state.maybe_avatar.hp < 1".into(),
            budget: 0,
            from_tick: 0,
        },
        &sim,
    )
    .unwrap();
    let mut exp_party_max = Expecting::new(
        Expect {
            channel: "field_state.party[0].hp".into(),
            stat: "max".into(),
            at: None,
            below: Some(35.0),
            above: Some(25.0),
            from_tick: 0,
            name: Some("party0_hp_peak".into()),
        },
        &sim,
    )
    .unwrap();

    // Tick 0: party[0].hp = 30, maybe_avatar.hp = 12
    rec.capture(&sim).unwrap();
    assert!(det_exact_hit.check(&sim).unwrap());
    assert!(!det_exact_miss.check(&sim).unwrap());
    assert!(!det_missing_not_zero.check(&sim).unwrap());
    exp_party_max.check(&sim).unwrap();

    // Step tick 0 (no-op) and tick 1 -> party=[], maybe_avatar=None
    sim.step().unwrap();
    sim.step().unwrap();
    rec.capture(&sim).unwrap();
    assert!(!det_missing_not_zero.check(&sim).unwrap());
    exp_party_max.check(&sim).unwrap();

    // Step tick 2 -> party=[Avatar { hp: 0 }] (real zero, distinct from missing NaN)
    sim.step().unwrap();
    rec.capture(&sim).unwrap();
    exp_party_max.check(&sim).unwrap();

    // In Recording::series JSON, missing item is `null`, NOT `0.0`.
    let party_series = rec.series("field_state.party[0].hp", Some(0)).unwrap();
    let samples = party_series.as_array().unwrap();
    assert_eq!(samples[0], serde_json::json!(30.0));
    assert!(
        samples[1].is_null(),
        "shrunk list item must serialize as null, got {:?}",
        samples[1]
    );
    assert_eq!(samples[2], serde_json::json!(0.0));

    // In Recording::stats, NaN sample is dropped (samples = 2: 30 and 0), not counted as an extra 0.
    let stats = rec.stats("field_state.party[0].hp").unwrap();
    assert_eq!(stats["samples"], 2);
    assert_eq!(stats["mean"], 15.0);

    // Exact i128 detector matched 2^53+5 and rejected 2^53+4; None never fired `< 1`.
    assert!(det_exact_hit.pass());
    assert!(det_exact_miss.pass());
    assert!(det_missing_not_zero.pass());
    assert_eq!(exp_party_max.report().1["pass"], true);

    // Whole-vector nested path on resource captures all 3 Vec3 components.
    assert_eq!(rec.ticks[0][2], vec![1.0, 2.0, 3.0]);
}

#[test]
fn component_star_events_and_no_stall_work_on_nested_struct_paths() {
    let mut app = App::new();
    app.tick_hz = 10;
    app.component::<Unit>();
    app.event::<HitEvent>();
    app.system("move_and_hit", |ctx| {
        for (_, mut u) in ctx.write::<Unit>()?.iter_mut() {
            u.avatar.pos.x += 1.0;
            u.avatar.hp += 1;
            if let Some(m) = u.party.get_mut(0) {
                m.pos.y += 0.5;
            }
        }
        if ctx.tick() == 0 {
            ctx.send(HitEvent {
                detail: HitDetail {
                    damage: 25,
                    stance: Stance::Attack,
                },
                hits: vec![HitDetail {
                    damage: 7,
                    stance: Stance::Guard,
                }],
            })?;
        }
        Ok(())
    })
    .writes::<Unit>()
    .writes::<HitEvent>();
    app.schedule("[[tick]]\nname = \"move_and_hit\"\n").unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    let e0 = sim.world.spawn();
    let e1 = sim.world.spawn();
    sim.world.insert(
        e0,
        Unit {
            active: true,
            avatar: Avatar {
                hp: 10,
                pos: Vec3::ZERO,
                ..Default::default()
            },
            party: vec![Avatar {
                hp: 50,
                pos: Vec3::ZERO,
                ..Default::default()
            }],
        },
    );
    sim.world.insert(
        e1,
        Unit {
            active: true,
            avatar: Avatar {
                hp: 20,
                pos: Vec3::new(0.0, 1.0, 0.0),
                ..Default::default()
            },
            party: Vec::new(),
        },
    );

    let mut rec = Recording::new(
        &[
            "unit[*].avatar.hp".into(),
            "unit[*].party[0].hp".into(),
            "hit_event.detail.damage".into(),
            "hit_event.hits[0].damage".into(),
        ],
        0,
    );
    rec.resolve(&sim.world).unwrap();

    // `no_stall` exercises `invariants::sample_vectors` on a whole nested Vec3 (moving -> passes).
    let mut inv_moving = Checking::new(
        Invariant::parse_arg(
            "no_stall:when=unit[*].active,path=unit[*].avatar.pos,seconds=0.25,moved=0.5",
        )
        .unwrap(),
        &sim,
    )
    .unwrap();
    // Stalled nested scalar path (`unit[*].party[0].hp` never moves -> must fire `no_stall`!).
    let mut inv_stalled = Checking::new(
        Invariant::parse_arg(
            "no_stall:when=unit[*].active,path=unit[*].party[0].hp,seconds=0.25,moved=0.5",
        )
        .unwrap(),
        &sim,
    )
    .unwrap();
    // Nested enum detector across event store.
    let mut det_enum = Watching::new(
        Detector {
            name: "attack_hit".into(),
            when: "hit_event.detail.stance == Attack".into(),
            budget: 5,
            from_tick: 0,
        },
        &sim,
    )
    .unwrap();

    let mut saw_stall = false;
    for _ in 0..5 {
        sim.step().unwrap();
        rec.capture(&sim).unwrap();
        assert!(!inv_moving.check(&sim).unwrap());
        if inv_stalled.check(&sim).unwrap() {
            saw_stall = true;
        }
        det_enum.check(&sim).unwrap();
    }

    // Component `[*]` samples both entities in order.
    assert_eq!(rec.ticks[0][0], vec![11.0, 21.0]);
    assert_eq!(rec.ticks[4][0], vec![15.0, 25.0]);

    // Entity 1 has empty party -> index 0 is NaN (distinct from 0).
    assert_eq!(rec.ticks[0][1][0], 50.0);
    assert!(rec.ticks[0][1][1].is_nan());

    // Event emitted only on tick 0 -> sampled on tick 0 only (not double-counted on tick 1).
    assert_eq!(rec.ticks[0][2], vec![25.0]);
    assert_eq!(rec.ticks[0][3], vec![7.0]);
    assert!(rec.ticks[1][2].is_empty());
    assert!(rec.ticks[1][3].is_empty());
    assert_eq!(det_enum.report()["violating_ticks"], 1);

    // `no_stall` passed for moving nested `avatar.pos` and fired for stationary nested `party[0].hp`.
    assert!(inv_moving.pass());
    assert!(saw_stall);
    assert!(!inv_stalled.pass());
}

#[test]
fn unsupported_forms_depth_limit_and_error_diagnostics() {
    let mut app = App::new();
    app.resource(FieldState::default());
    app.resource(ChainNode::default());
    app.component::<Unit>();
    let sim = app.build(&Config::default()).unwrap();

    // Self-referential struct works up to MAX_CHANNEL_DEPTH (32 steps) and rejects beyond it.
    // Top field `next` is base (0 steps); `[0]` = 1 step; 15 * (`.next` + `[0]`) = 30 steps; `.val` = 1 step -> 32 steps.
    let mut ok_path = String::from("chain_node.next[0]");
    for _ in 0..15 {
        ok_path.push_str(".next[0]");
    }
    ok_path.push_str(".val");
    assert!(
        Channel::resolve(&sim.world, &ok_path).is_ok(),
        "path at depth={MAX_CHANNEL_DEPTH} should resolve: {ok_path}"
    );

    let mut too_deep = String::from("chain_node.next[0]");
    for _ in 0..16 {
        too_deep.push_str(".next[0]");
    }
    too_deep.push_str(".val");
    let err = Channel::resolve(&sim.world, &too_deep).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(
        err.message.contains("maximum nesting depth") && err.message.contains("derived."),
        "{}",
        err.message
    );

    // Unsupported/malformed forms must return E-PATH naming the offending segment and derived workaround.
    let bad_cases: &[(&str, &[&str])] = &[
        ("field_state.avatar", &["avatar", "Avatar", "derived."]),
        ("field_state.party", &["party", "party[0]", "derived."]),
        (
            "field_state.party.hp",
            &["party", "party[0].hp", "derived."],
        ),
        ("field_state.party[0]", &["party[0]", "Avatar", "derived."]),
        ("field_state.party[*].hp", &["party[*]", "derived."]),
        (
            "field_state.avatar.label",
            &["avatar.label", "string", "derived."],
        ),
        ("field_state.xf.origin", &["xf", "Xform", "derived."]),
        ("field_state.avatar.missing", &["avatar", "missing"]),
        ("field_state.squad[2].hp", &["out of range", "squad"]),
        ("field_state.party[01].hp", &["invalid element index"]),
        ("field_state.party[+0].hp", &["invalid element index"]),
        ("field_state.avatar.hp[0]", &["avatar.hp", "not a vector"]),
        ("field_state.avatar..hp", &["empty field segment"]),
        ("field_state.avatar.", &["empty field segment"]),
        ("field_state.", &["trailing `.`"]),
        (
            "field_state.avatar.pos.x",
            &["avatar.pos", "avatar.pos[0]", "derived."],
        ),
        (
            "field_state.avatar_grid",
            &[
                "avatar_grid",
                "field_state.avatar_grid[0][0].gear",
                "derived.",
            ],
        ),
        (
            "field_state.avatar_grid.hp",
            &["avatar_grid", "avatar_grid[0][0].hp", "derived."],
        ),
        (
            "field_state.matrix",
            &["matrix", "field_state.matrix[0][0]", "derived."],
        ),
        ("field_state.empty", &["empty", "Empty", "derived."]),
        ("field_state.empty.x", &["empty", "Empty", "derived."]),
    ];
    for (path, needles) in bad_cases {
        let err =
            Channel::resolve(&sim.world, path).expect_err(&format!("expected E-PATH for `{path}`"));
        assert_eq!(err.code, "E-PATH", "path `{path}`: {}", err.message);
        for needle in *needles {
            assert!(
                err.message.contains(needle),
                "path `{path}` error {:?} missing `{needle}`",
                err.message
            );
        }
    }
    // Verify the suggested paths from the P1 hints actually resolve cleanly!
    assert!(Channel::resolve(&sim.world, "field_state.avatar.pos[0]").is_ok());
    assert!(Channel::resolve(&sim.world, "field_state.avatar_grid[0][0].gear").is_ok());
    assert!(Channel::resolve(&sim.world, "field_state.avatar_grid[0][0].hp").is_ok());
    assert!(Channel::resolve(&sim.world, "field_state.matrix[0][0]").is_ok());
    assert!(
        !Channel::resolve(&sim.world, "field_state.avatar.pos.x")
            .unwrap_err()
            .message
            .contains("avatar.pos[0].x")
    );

    // P2 coverage: Vec<Stance>[0] & Option<Stance> leaf variants, Vec<Option<u32>>, and `::` namespace.
    let mut ns_app = App::new();
    ns_app.resource_in(
        "combat",
        FieldState {
            avatar: Avatar {
                hp: 42,
                ..Default::default()
            },
            stances: vec![Stance::Attack],
            opt_stance: Some(Stance::Guard),
            opt_nums: vec![Some(9), None],
            ..Default::default()
        },
    );
    let ns_sim = ns_app.build(&Config::default()).unwrap();
    let empty_derived = BTreeMap::new();
    let ns_hp = Channel::resolve(&ns_sim.world, "combat::field_state.avatar.hp").unwrap();
    assert_eq!(
        ns_hp.sample(&ns_sim.world, &empty_derived).unwrap(),
        vec![42.0]
    );
    let vec_st = Channel::resolve(&ns_sim.world, "combat::field_state.stances[0]").unwrap();
    assert_eq!(vec_st.variants, &["Idle", "Guard", "Attack"]);
    assert_eq!(
        vec_st.sample(&ns_sim.world, &empty_derived).unwrap(),
        vec![2.0]
    );
    let opt_st = Channel::resolve(&ns_sim.world, "combat::field_state.opt_stance").unwrap();
    assert_eq!(opt_st.variants, &["Idle", "Guard", "Attack"]);
    assert_eq!(
        opt_st.sample(&ns_sim.world, &empty_derived).unwrap(),
        vec![1.0]
    );
    let opt_n0 = Channel::resolve(&ns_sim.world, "combat::field_state.opt_nums[0]").unwrap();
    let opt_n1 = Channel::resolve(&ns_sim.world, "combat::field_state.opt_nums[1]").unwrap();
    assert_eq!(
        opt_n0.sample(&ns_sim.world, &empty_derived).unwrap(),
        vec![9.0]
    );
    assert!(opt_n1.sample(&ns_sim.world, &empty_derived).unwrap()[0].is_nan());

    // Recording::resolve still rejects whole vector over `[*]` even when nested inside a struct.
    let mut bad_rec = Recording::new(&["unit[*].avatar.pos".into()], 0);
    let err = bad_rec.resolve(&sim.world).unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(err.message.contains("[0]"), "{}", err.message);
}
