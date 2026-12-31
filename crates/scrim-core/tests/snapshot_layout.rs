//! Regression tests for Issue #289:
//! - Recursive per-store & per-command schema fingerprints in `SCRSNAP2`/`SCRSNPT2`,
//!   `World::to_bytes`/`from_bytes`, and `World::put_tail`/`take_tail_with`.
//! - Stable `StoreInfo::layout_id()`, `World::layout_id()`, and `Sim::layout_id()`.
//! - Explicit rejection of legacy `SCRSNAP1`/`SCRSNPT1` snapshots without mutating live state.

#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_core::{
    App, Config, Ctx, DecodeCtx, Entities, Error, Field, Overrides, Tail, World, reflect,
    reflect_enum,
};
use std::sync::Arc;

mod v1_nested {
    use super::*;

    reflect_enum! {
        pub enum RigMode {
            Idle,
            Swing,
        }
    }

    reflect! {
        pub struct SpringState {
            pub bone: String = String::new(),
            pub stiffness: f32 ["1/s^2"] [0.0..=500.0] = 64.0,
            pub tip_pos: Vec3 = Vec3::ZERO,
            pub tip_vel: Vec3 = Vec3::ZERO,
            pub mode: RigMode = RigMode::Idle,
        }
    }

    reflect! {
        pub struct Demo {
            pub spring: SpringState,
            pub weight: f32 = 1.0,
        }
    }

    reflect! {
        pub struct DemoRes {
            pub primary: SpringState,
        }
    }

    reflect! {
        pub struct DemoEvent {
            pub snapshot_spring: SpringState,
        }
    }

    reflect! {
        pub struct RigCmd {
            pub spring: SpringState,
        }
    }
}

mod v2_nested {
    use super::*;

    reflect_enum! {
        pub enum RigMode {
            Idle,
            Swing,
        }
    }

    // Mirrors #287 adding `prev_origin` and `tip_rel` to `AnimSpringBone`.
    reflect! {
        pub struct SpringState {
            pub bone: String = String::new(),
            pub stiffness: f32 ["1/s^2"] [0.0..=500.0] = 64.0,
            pub tip_pos: Vec3 = Vec3::ZERO,
            pub tip_vel: Vec3 = Vec3::ZERO,
            pub prev_origin: Vec3 = Vec3::ZERO,
            pub tip_rel: Vec3 = Vec3::ZERO,
            pub mode: RigMode = RigMode::Idle,
        }
    }

    reflect! {
        pub struct Demo {
            pub spring: SpringState,
            pub weight: f32 = 1.0,
        }
    }

    reflect! {
        pub struct DemoRes {
            pub primary: SpringState,
        }
    }

    reflect! {
        pub struct DemoEvent {
            pub snapshot_spring: SpringState,
        }
    }

    reflect! {
        pub struct RigCmd {
            pub spring: SpringState,
        }
    }
}

// Same binary layout as `v1_nested`, differing ONLY in doc comments, units, ranges, and defaults.
mod v1_meta_only {
    use super::*;

    reflect_enum! {
        /// Updated enum doc.
        pub enum RigMode {
            /// Updated Idle doc.
            Idle,
            /// Updated Swing doc.
            Swing,
        }
    }

    reflect! {
        /// Updated struct doc.
        pub struct SpringState {
            /// Bone path.
            pub bone: String = String::from("spine"),
            /// Tuned range and unit label.
            pub stiffness: f32 ["rad/s^2"] [1.0..=900.0] = 120.0,
            pub tip_pos: Vec3 = Vec3::X,
            pub tip_vel: Vec3 = Vec3::Y,
            pub mode: RigMode = RigMode::Swing,
        }
    }

    reflect! {
        /// Updated outer doc.
        pub struct Demo {
            pub spring: SpringState,
            pub weight: f32 ["kg"] [0.0..=10.0] = 2.5,
        }
    }
}

mod same_size_change {
    use super::*;

    pub mod a {
        use super::*;
        reflect! {
            pub struct Packed {
                pub x: u32 = 7,
                pub y: f32 = 1.0,
            }
        }
    }

    pub mod b_type {
        use super::*;
        reflect! {
            pub struct Packed {
                pub x: f32 = 7.0,
                pub y: f32 = 1.0,
            }
        }
    }

    pub mod b_order {
        use super::*;
        reflect! {
            pub struct Packed {
                pub y: f32 = 1.0,
                pub x: u32 = 7,
            }
        }
    }

    pub mod b_rename {
        use super::*;
        reflect! {
            pub struct Packed {
                pub renamed_x: u32 = 7,
                pub y: f32 = 1.0,
            }
        }
    }
}

mod enum_and_containers {
    use super::*;

    pub mod a {
        use super::*;
        reflect_enum! {
            pub enum Stance {
                Stand,
                Crouch,
            }
        }
        reflect! {
            pub struct Inner {
                pub val: f32 = 0.0,
            }
        }
        reflect! {
            pub struct Holder {
                pub stance: Stance = Stance::Stand,
                pub items: Vec<Inner>,
                pub maybe: Option<Inner>,
                pub fixed: [f32; 2] = [0.0, 0.0],
            }
        }
        reflect! {
            pub struct TreeNode {
                pub weight: f32 = 1.0,
                pub children: Vec<TreeNode>,
            }
        }
    }

    pub mod b_enum_add {
        use super::*;
        reflect_enum! {
            pub enum Stance {
                Stand,
                Crouch,
                Prone,
            }
        }
        reflect! {
            pub struct Inner {
                pub val: f32 = 0.0,
            }
        }
        reflect! {
            pub struct Holder {
                pub stance: Stance = Stance::Stand,
                pub items: Vec<Inner>,
                pub maybe: Option<Inner>,
                pub fixed: [f32; 2] = [0.0, 0.0],
            }
        }
    }

    pub mod b_enum_reorder {
        use super::*;
        reflect_enum! {
            pub enum Stance {
                Crouch,
                Stand,
            }
        }
        reflect! {
            pub struct Inner {
                pub val: f32 = 0.0,
            }
        }
        reflect! {
            pub struct Holder {
                pub stance: Stance = Stance::Crouch,
                pub items: Vec<Inner>,
                pub maybe: Option<Inner>,
                pub fixed: [f32; 2] = [0.0, 0.0],
            }
        }
    }

    pub mod b_vec_inner {
        use super::*;
        reflect_enum! {
            pub enum Stance {
                Stand,
                Crouch,
            }
        }
        reflect! {
            pub struct Inner {
                pub val: f32 = 0.0,
                pub extra: u32 = 0,
            }
        }
        reflect! {
            pub struct Holder {
                pub stance: Stance = Stance::Stand,
                pub items: Vec<Inner>,
                pub maybe: Option<Inner>,
                pub fixed: [f32; 2] = [0.0, 0.0],
            }
        }
    }

    pub mod b_array_len {
        use super::*;
        reflect_enum! {
            pub enum Stance {
                Stand,
                Crouch,
            }
        }
        reflect! {
            pub struct Inner {
                pub val: f32 = 0.0,
            }
        }
        reflect! {
            pub struct Holder {
                pub stance: Stance = Stance::Stand,
                pub items: Vec<Inner>,
                pub maybe: Option<Inner>,
                pub fixed: [f32; 3] = [0.0, 0.0, 0.0],
            }
        }
    }

    pub mod b_tree {
        use super::*;
        reflect! {
            pub struct TreeNode {
                pub weight: f32 = 1.0,
                pub tag: u32 = 0,
                pub children: Vec<TreeNode>,
            }
        }
    }
}

fn assert_hex_16(s: &str) {
    assert_eq!(s.len(), 16, "expected 16 hex digits, got `{s}`");
    assert!(
        s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "expected lowercase hex, got `{s}`"
    );
}

fn assert_schema_mismatch(err: &Error, expected_subject: &str) {
    assert_eq!(err.code, "E-SNAPSHOT", "unexpected error: {err:?}");
    assert!(
        err.message.contains("schema mismatch"),
        "expected `schema mismatch`, got: {}",
        err.message
    );
    assert!(
        err.message.contains(expected_subject),
        "expected subject `{expected_subject}` in error, got: {}",
        err.message
    );
    assert!(
        !err.message.contains("truncated") && !err.message.contains("trailing bytes"),
        "must NOT misreport layout drift as truncation/trailing bytes, got: {}",
        err.message
    );
}

fn step_v1(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut demos = ctx.write::<v1_nested::Demo>()?;
    for (_, mut d) in demos.iter_mut() {
        d.weight += ctx.dt();
    }
    Ok(())
}

fn step_v2(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut demos = ctx.write::<v2_nested::Demo>()?;
    for (_, mut d) in demos.iter_mut() {
        d.weight += ctx.dt();
    }
    Ok(())
}

fn step_v1_meta(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut demos = ctx.write::<v1_meta_only::Demo>()?;
    for (_, mut d) in demos.iter_mut() {
        d.weight += ctx.dt();
    }
    Ok(())
}

fn build_v1_app() -> App {
    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<v1_nested::Demo>()
        .resource(v1_nested::DemoRes::default())
        .event::<v1_nested::DemoEvent>()
        .action("jump", "Jump")
        .command::<v1_nested::RigCmd>("Update spring rig");
    app.system("demo::step", step_v1)
        .writes::<v1_nested::Demo>();
    app.schedule(
        r#"
        [[tick]]
        name = "demo::step"
        "#,
    )
    .unwrap();
    app
}

fn build_v2_app() -> App {
    let mut app = App::new();
    app.tick_hz = 60;
    app.component::<v2_nested::Demo>()
        .resource(v2_nested::DemoRes::default())
        .event::<v2_nested::DemoEvent>()
        .action("jump", "Jump")
        .command::<v2_nested::RigCmd>("Update spring rig");
    app.system("demo::step", step_v2)
        .writes::<v2_nested::Demo>();
    app.schedule(
        r#"
        [[tick]]
        name = "demo::step"
        "#,
    )
    .unwrap();
    app
}

#[test]
fn issue_289_nested_struct_layout_change_reports_schema_mismatch_both_directions() {
    let app_v1 = build_v1_app();
    let app_v2 = build_v2_app();

    let mut sim_v1 = app_v1.build(&Config::default()).unwrap();
    let mut sim_v2 = app_v2.build(&Config::default()).unwrap();

    assert_hex_16(&sim_v1.layout_id());
    assert_hex_16(&sim_v2.layout_id());
    assert_eq!(sim_v1.layout_id(), format!("{:016x}", sim_v1.schema_hash()));
    assert_eq!(
        sim_v1.world.layout_id(),
        format!("{:016x}", sim_v1.world.schema_hash())
    );
    assert_ne!(sim_v1.layout_id(), sim_v2.layout_id());
    assert_ne!(sim_v1.world.layout_id(), sim_v2.world.layout_id());

    // Even when the `demo` component column is completely EMPTY (0 entities), layout drift
    // must be caught upfront rather than silently accepted.
    let empty_snap_v1 = sim_v1.try_snapshot().unwrap();
    assert!(empty_snap_v1.starts_with(b"SCRSNAP2"));
    let pre_v2_hash = sim_v2.hash().unwrap();
    let err_empty = sim_v2.restore(&empty_snap_v1).unwrap_err();
    assert_schema_mismatch(&err_empty, "demo");
    assert_eq!(sim_v2.hash().unwrap(), pre_v2_hash);

    // Populate `Demo` component (exact #289 repro: v1 has fewer bytes than v2).
    let e1 = sim_v1.world.spawn();
    sim_v1.world.insert(
        e1,
        v1_nested::Demo {
            spring: v1_nested::SpringState {
                bone: "cape".into(),
                stiffness: 80.0,
                tip_pos: Vec3::new(1.0, 2.0, 3.0),
                tip_vel: Vec3::new(0.1, 0.2, 0.3),
                mode: v1_nested::RigMode::Swing,
            },
            weight: 3.5,
        },
    );
    sim_v1.steps(4).unwrap();

    let e2 = sim_v2.world.spawn();
    sim_v2.world.insert(
        e2,
        v2_nested::Demo {
            spring: v2_nested::SpringState {
                bone: "cape".into(),
                stiffness: 80.0,
                tip_pos: Vec3::new(1.0, 2.0, 3.0),
                tip_vel: Vec3::new(0.1, 0.2, 0.3),
                prev_origin: Vec3::new(0.5, 0.0, 0.0),
                tip_rel: Vec3::new(0.0, -0.4, 0.0),
                mode: v2_nested::RigMode::Swing,
            },
            weight: 9.0,
        },
    );
    sim_v2.steps(7).unwrap();

    let snap_v1 = sim_v1.try_snapshot().unwrap();
    let snap_v2 = sim_v2.try_snapshot().unwrap();
    let world_v1 = sim_v1.world.to_bytes();
    let world_v2 = sim_v2.world.to_bytes();

    // Direction 1: old v1 snapshot -> new v2 Sim & World (previously failed as "snapshot truncated").
    let v2_hash_before = sim_v2.hash().unwrap();
    let v2_tick_before = sim_v2.tick();
    let v2_restores_before = sim_v2.restores();
    assert_schema_mismatch(&sim_v2.restore(&snap_v1).unwrap_err(), "demo");
    assert_eq!(sim_v2.hash().unwrap(), v2_hash_before);
    assert_eq!(sim_v2.tick(), v2_tick_before);
    assert_eq!(sim_v2.restores(), v2_restores_before);
    assert_schema_mismatch(&sim_v2.world.from_bytes(&world_v1).unwrap_err(), "demo");
    assert_eq!(sim_v2.hash().unwrap(), v2_hash_before);

    // Direction 2: new v2 snapshot -> old v1 Sim & World (previously failed as "trailing bytes").
    let v1_hash_before = sim_v1.hash().unwrap();
    let v1_tick_before = sim_v1.tick();
    assert_schema_mismatch(&sim_v1.restore(&snap_v2).unwrap_err(), "demo");
    assert_eq!(sim_v1.hash().unwrap(), v1_hash_before);
    assert_eq!(sim_v1.tick(), v1_tick_before);
    assert_schema_mismatch(&sim_v1.world.from_bytes(&world_v2).unwrap_err(), "demo");
    assert_eq!(sim_v1.hash().unwrap(), v1_hash_before);
}

#[test]
fn issue_289_resource_event_tail_and_pending_command_schema_mismatch() {
    // 1. Resource-only schema mismatch.
    let mut w_res_v1 = World::new();
    w_res_v1
        .register_resource(v1_nested::DemoRes::default())
        .unwrap();
    let mut w_res_v2 = World::new();
    w_res_v2
        .register_resource(v2_nested::DemoRes::default())
        .unwrap();
    assert_schema_mismatch(
        &w_res_v2.from_bytes(&w_res_v1.to_bytes()).unwrap_err(),
        "demo_res",
    );
    assert_schema_mismatch(
        &w_res_v1.from_bytes(&w_res_v2.to_bytes()).unwrap_err(),
        "demo_res",
    );

    // 2. Event store + standalone presentation event tail (`put_tail`/`take_tail_with`) schema mismatch.
    let mut w_ev_v1 = World::new();
    w_ev_v1.register_event::<v1_nested::DemoEvent>().unwrap();
    let _cur1 = w_ev_v1
        .event_cursor::<v1_nested::DemoEvent>(Tail::Seconds(5.0), 0, 0.0, 60, 0)
        .unwrap();
    w_ev_v1.new_tick(0, 0.0);
    w_ev_v1
        .send_event(0, 0.0, v1_nested::DemoEvent::default())
        .unwrap();
    w_ev_v1.new_tick(1, 1.0 / 60.0);
    w_ev_v1.new_tick(2, 2.0 / 60.0);
    w_ev_v1.new_tick(3, 3.0 / 60.0); // pushes tick-0 event into presentation tail
    let tail_v1 = w_ev_v1.put_tail();
    assert!(!tail_v1.is_empty());

    let mut w_ev_v2 = World::new();
    w_ev_v2.register_event::<v2_nested::DemoEvent>().unwrap();
    let ev_hash_v2 = w_ev_v2.canonical_hash();
    assert_schema_mismatch(
        &w_ev_v2.from_bytes(&w_ev_v1.to_bytes()).unwrap_err(),
        "demo_event",
    );
    assert_schema_mismatch(
        &w_ev_v2
            .take_tail_with(&tail_v1, &mut DecodeCtx::default())
            .unwrap_err(),
        "event tail store `demo_event`",
    );
    assert_eq!(w_ev_v2.canonical_hash(), ev_hash_v2);

    // 3. Pending command with changed nested struct (identical World stores, only RigCmd differs).
    let mut app_cmd_v1 = App::new();
    app_cmd_v1.tick_hz = 60;
    app_cmd_v1.command::<v1_nested::RigCmd>("Rig command v1");
    let mut app_cmd_v2 = App::new();
    app_cmd_v2.tick_hz = 60;
    app_cmd_v2.command::<v2_nested::RigCmd>("Rig command v2");

    let mut sim_cmd_v1 = app_cmd_v1.build(&Config::default()).unwrap();
    let mut sim_cmd_v2 = app_cmd_v2.build(&Config::default()).unwrap();
    assert_eq!(sim_cmd_v1.world.layout_id(), sim_cmd_v2.world.layout_id());
    assert_ne!(sim_cmd_v1.layout_id(), sim_cmd_v2.layout_id());

    sim_cmd_v1
        .command(v1_nested::RigCmd {
            spring: v1_nested::SpringState {
                bone: "hair".into(),
                ..v1_nested::SpringState::default()
            },
        })
        .unwrap();
    sim_cmd_v2
        .command(v2_nested::RigCmd {
            spring: v2_nested::SpringState {
                bone: "hair".into(),
                prev_origin: Vec3::ONE,
                ..v2_nested::SpringState::default()
            },
        })
        .unwrap();

    let snap_cmd_v1 = sim_cmd_v1.try_snapshot().unwrap();
    let snap_cmd_v2 = sim_cmd_v2.try_snapshot().unwrap();
    let h1 = sim_cmd_v1.hash().unwrap();
    let h2 = sim_cmd_v2.hash().unwrap();

    assert_schema_mismatch(
        &sim_cmd_v2.restore(&snap_cmd_v1).unwrap_err(),
        "pending command `rig_cmd`",
    );
    assert_eq!(sim_cmd_v2.hash().unwrap(), h2);

    assert_schema_mismatch(
        &sim_cmd_v1.restore(&snap_cmd_v2).unwrap_err(),
        "pending command `rig_cmd`",
    );
    assert_eq!(sim_cmd_v1.hash().unwrap(), h1);
}

#[test]
fn issue_289_same_size_type_order_rename_enum_container_and_recursive_drift() {
    // Same wire size (`u32` vs `f32`), swapped field order, and field rename all reject cleanly
    // instead of silently decoding garbage bits.
    let mut wa = World::new();
    wa.register_component::<same_size_change::a::Packed>()
        .unwrap();
    let e = wa.spawn();
    wa.insert(e, same_size_change::a::Packed { x: 42, y: 1.5 });
    let snap_a = wa.to_bytes();

    let mut wb_type = World::new();
    wb_type
        .register_component::<same_size_change::b_type::Packed>()
        .unwrap();
    assert_schema_mismatch(&wb_type.from_bytes(&snap_a).unwrap_err(), "packed");

    let mut wb_order = World::new();
    wb_order
        .register_component::<same_size_change::b_order::Packed>()
        .unwrap();
    assert_schema_mismatch(&wb_order.from_bytes(&snap_a).unwrap_err(), "packed");

    let mut wb_rename = World::new();
    wb_rename
        .register_component::<same_size_change::b_rename::Packed>()
        .unwrap();
    assert_schema_mismatch(&wb_rename.from_bytes(&snap_a).unwrap_err(), "packed");

    // Enum variant addition, enum variant reorder, nested `Vec<T>`/`Option<T>` change, and
    // fixed array length change all change `schema_hash` and reject even on empty containers.
    let mut wh_a = World::new();
    wh_a.register_component::<enum_and_containers::a::Holder>()
        .unwrap();
    let eh = wh_a.spawn();
    wh_a.insert(eh, enum_and_containers::a::Holder::default());
    let snap_h = wh_a.to_bytes();

    let mut wh_add = World::new();
    wh_add
        .register_component::<enum_and_containers::b_enum_add::Holder>()
        .unwrap();
    assert_schema_mismatch(&wh_add.from_bytes(&snap_h).unwrap_err(), "holder");

    let mut wh_reorder = World::new();
    wh_reorder
        .register_component::<enum_and_containers::b_enum_reorder::Holder>()
        .unwrap();
    assert_schema_mismatch(&wh_reorder.from_bytes(&snap_h).unwrap_err(), "holder");

    let mut wh_vec = World::new();
    wh_vec
        .register_component::<enum_and_containers::b_vec_inner::Holder>()
        .unwrap();
    assert_schema_mismatch(&wh_vec.from_bytes(&snap_h).unwrap_err(), "holder");

    let mut wh_arr = World::new();
    wh_arr
        .register_component::<enum_and_containers::b_array_len::Holder>()
        .unwrap();
    assert_schema_mismatch(&wh_arr.from_bytes(&snap_h).unwrap_err(), "holder");

    // Self-referential reflected struct terminates cleanly and catches field addition.
    let mut wt_a = World::new();
    wt_a.register_component::<enum_and_containers::a::TreeNode>()
        .unwrap();
    let mut wt_b = World::new();
    wt_b.register_component::<enum_and_containers::b_tree::TreeNode>()
        .unwrap();
    assert_ne!(wt_a.layout_id(), wt_b.layout_id());
    assert_schema_mismatch(&wt_b.from_bytes(&wt_a.to_bytes()).unwrap_err(), "tree_node");
}

#[test]
fn issue_289_metadata_only_edits_stay_compatible_and_layout_id_tracks_sim_structure() {
    // Doc comments, inline units, numeric ranges, and defaults do NOT affect binary wire layout
    // or `layout_id`, and snapshots round-trip seamlessly across metadata-only updates.
    let mut app_a = App::new();
    app_a.tick_hz = 60;
    app_a.component::<v1_nested::Demo>();
    app_a
        .system("demo::step", step_v1)
        .writes::<v1_nested::Demo>();
    app_a
        .schedule(
            r#"
            [[tick]]
            name = "demo::step"
            "#,
        )
        .unwrap();

    let mut app_meta = App::new();
    app_meta.tick_hz = 60;
    app_meta.component::<v1_meta_only::Demo>();
    app_meta
        .system("demo::step", step_v1_meta)
        .writes::<v1_meta_only::Demo>();
    app_meta
        .schedule(
            r#"
            [[tick]]
            name = "demo::step"
            "#,
        )
        .unwrap();

    let mut sim_a = app_a
        .build(&Config {
            seed: 11,
            ..Config::default()
        })
        .unwrap();
    let mut sim_meta = app_meta
        .build(&Config {
            seed: 99,
            ..Config::default()
        })
        .unwrap();

    assert_eq!(sim_a.layout_id(), sim_meta.layout_id());
    assert_eq!(sim_a.world.layout_id(), sim_meta.world.layout_id());
    assert_eq!(
        sim_a.world.info()[sim_a.world.index_by_name("demo").unwrap()].layout_id(),
        sim_meta.world.info()[sim_meta.world.index_by_name("demo").unwrap()].layout_id()
    );

    let e = sim_a.world.spawn();
    sim_a.world.insert(
        e,
        v1_nested::Demo {
            spring: v1_nested::SpringState {
                bone: "neck".into(),
                stiffness: 42.0,
                tip_pos: Vec3::new(0.25, 0.5, 0.75),
                tip_vel: Vec3::new(-1.0, 0.0, 1.0),
                mode: v1_nested::RigMode::Swing,
            },
            weight: 4.5,
        },
    );
    sim_a.steps(5).unwrap();
    // Live state changes must NOT change `layout_id()`.
    let layout_after_steps = sim_a.layout_id();
    assert_eq!(layout_after_steps, sim_meta.layout_id());

    let snap = sim_a.try_snapshot().unwrap();
    sim_meta.restore(&snap).unwrap();
    assert_eq!(sim_meta.hash().unwrap(), sim_a.hash().unwrap());

    // `Sim::layout_id()` MUST change when tick_hz, schedule, startup/tick phase, action kind,
    // or opaque registration changes.
    let base_id = build_v1_app()
        .build(&Config::default())
        .unwrap()
        .layout_id();

    let mut app_120 = build_v1_app();
    app_120.tick_hz = 120;
    assert_ne!(
        app_120.build(&Config::default()).unwrap().layout_id(),
        base_id
    );

    let disabled_cfg = Config {
        overrides: Overrides {
            disable: vec!["demo::step".into()],
            ..Overrides::default()
        },
        ..Config::default()
    };
    assert_ne!(
        build_v1_app().build(&disabled_cfg).unwrap().layout_id(),
        base_id
    );

    let mut app_startup = App::new();
    app_startup.tick_hz = 60;
    app_startup
        .component::<v1_nested::Demo>()
        .resource(v1_nested::DemoRes::default())
        .event::<v1_nested::DemoEvent>()
        .action("jump", "Jump")
        .command::<v1_nested::RigCmd>("Update spring rig");
    app_startup
        .system("demo::step", step_v1)
        .writes::<v1_nested::Demo>();
    app_startup
        .schedule(
            r#"
            startup = ["demo::step"]
            "#,
        )
        .unwrap();
    assert_ne!(
        app_startup.build(&Config::default()).unwrap().layout_id(),
        base_id
    );

    let mut app_delta = App::new();
    app_delta.tick_hz = 60;
    app_delta
        .component::<v1_nested::Demo>()
        .resource(v1_nested::DemoRes::default())
        .event::<v1_nested::DemoEvent>()
        .action_delta("jump", "Jump delta")
        .command::<v1_nested::RigCmd>("Update spring rig");
    app_delta
        .system("demo::step", step_v1)
        .writes::<v1_nested::Demo>();
    app_delta
        .schedule(
            r#"
            [[tick]]
            name = "demo::step"
            "#,
        )
        .unwrap();
    assert_ne!(
        app_delta.build(&Config::default()).unwrap().layout_id(),
        base_id
    );

    // Opaque store contributes `(name, Kind::Opaque)`: payload values do not change `layout_id`,
    // while renaming or switching to a reflected store does.
    let mut w_op_a = World::new();
    w_op_a
        .register_opaque(
            "blob",
            vec![1u8, 2, 3],
            Arc::new(|v: &Vec<u8>| v.clone()),
            Arc::new(|b: &[u8]| Ok(b.to_vec())),
        )
        .unwrap();
    let mut w_op_b = World::new();
    w_op_b
        .register_opaque(
            "blob",
            vec![9u8; 32],
            Arc::new(|v: &Vec<u8>| v.clone()),
            Arc::new(|b: &[u8]| Ok(b.to_vec())),
        )
        .unwrap();
    assert_eq!(w_op_a.layout_id(), w_op_b.layout_id());
    let mut w_op_renamed = World::new();
    w_op_renamed
        .register_opaque(
            "blob2",
            vec![1u8, 2, 3],
            Arc::new(|v: &Vec<u8>| v.clone()),
            Arc::new(|b: &[u8]| Ok(b.to_vec())),
        )
        .unwrap();
    assert_ne!(w_op_a.layout_id(), w_op_renamed.layout_id());
}

#[test]
fn issue_289_legacy_v1_snapshots_and_world_buffers_fail_clearly_and_atomically() {
    let app = build_v1_app();
    let mut sim = app.build(&Config::default()).unwrap();
    let e = sim.world.spawn();
    sim.world.insert(e, v1_nested::Demo::default());
    sim.steps(3).unwrap();

    let pre_hash = sim.hash().unwrap();
    let pre_tick = sim.tick();
    let pre_restores = sim.restores();

    // 1. Legacy plain SCRSNAP1 header -> explicit unsupported legacy format error.
    let mut legacy_plain = b"SCRSNAP1".to_vec();
    legacy_plain.extend_from_slice(&[0u8; 64]);
    let err_v1 = sim.restore(&legacy_plain).unwrap_err();
    assert_eq!(err_v1.code, "E-SNAPSHOT");
    assert!(
        err_v1.message.contains("SCRSNAP1/SCRSNPT1")
            && err_v1.message.contains("SCRSNAP2/SCRSNPT2"),
        "expected explicit legacy format error, got: {}",
        err_v1.message
    );

    // 2. Legacy tailed SCRSNPT1 header -> explicit unsupported legacy format error.
    let mut legacy_tailed = b"SCRSNPT1".to_vec();
    legacy_tailed.extend_from_slice(&[0u8; 64]);
    let err_t1 = sim.restore(&legacy_tailed).unwrap_err();
    assert_eq!(err_t1.code, "E-SNAPSHOT");
    assert!(
        err_t1.message.contains("SCRSNAP1/SCRSNPT1")
            && err_t1.message.contains("SCRSNAP2/SCRSNPT2"),
        "expected explicit legacy format error, got: {}",
        err_t1.message
    );

    // 3. SCRSNPT2 outer wrapper containing a legacy SCRSNAP1 inner state payload.
    let mut mixed_v2_v1 = b"SCRSNPT2".to_vec();
    (legacy_plain.len() as u64).put(&mut mixed_v2_v1);
    mixed_v2_v1.extend_from_slice(&legacy_plain);
    mixed_v2_v1.push(0x01); // non-empty dummy tail
    let err_mixed = sim.restore(&mixed_v2_v1).unwrap_err();
    assert_eq!(err_mixed.code, "E-SNAPSHOT");
    assert!(
        err_mixed.message.contains("SCRSNAP1/SCRSNPT1"),
        "expected explicit legacy format error for wrapped SCRSNAP1, got: {}",
        err_mixed.message
    );

    // 3b. SCRSNPT2 outer wrapper containing a legacy SCRSNPT1 inner payload.
    let mut mixed_v2_t1 = b"SCRSNPT2".to_vec();
    (legacy_tailed.len() as u64).put(&mut mixed_v2_t1);
    mixed_v2_t1.extend_from_slice(&legacy_tailed);
    mixed_v2_t1.push(0x01);
    let err_mixed_t1 = sim.restore(&mixed_v2_t1).unwrap_err();
    assert_eq!(err_mixed_t1.code, "E-SNAPSHOT");
    assert!(
        err_mixed_t1.message.contains("SCRSNAP1/SCRSNPT1"),
        "expected explicit legacy format error for wrapped SCRSNPT1, got: {}",
        err_mixed_t1.message
    );

    // 4. Unrecognized magic still points to SCRSNAP2/SCRSNPT2.
    let err_bad = sim.restore(b"NOTSCRIM").unwrap_err();
    assert_eq!(err_bad.code, "E-SNAPSHOT");
    assert!(
        err_bad.message.contains("SCRSNAP2/SCRSNPT2"),
        "expected SCRSNAP2/SCRSNPT2 magic hint, got: {}",
        err_bad.message
    );

    // Live simulation remained 100% untouched.
    assert_eq!(sim.hash().unwrap(), pre_hash);
    assert_eq!(sim.tick(), pre_tick);
    assert_eq!(sim.restores(), pre_restores);

    // 5. Legacy standalone World buffer (lacking embedded per-store schema_hash) fails atomically
    //    with the legacy pre-v2 hint.
    let mut w = World::new();
    w.register_component::<same_size_change::a::Packed>()
        .unwrap();
    let ew = w.spawn();
    w.insert(ew, same_size_change::a::Packed { x: 99, y: 2.5 });
    let pre_world_hash = w.canonical_hash();

    let mut legacy_world = Vec::new();
    Entities::default().put(&mut legacy_world);
    1u32.put(&mut legacy_world);
    String::from("packed").put(&mut legacy_world);
    0u8.put(&mut legacy_world);
    // In v1, payload length (`4` bytes = `0u32` empty column) came right after kind_tag!
    4u64.put(&mut legacy_world);
    0u32.put(&mut legacy_world);

    let err_world = w.from_bytes(&legacy_world).unwrap_err();
    assert_schema_mismatch(&err_world, "packed");
    assert!(
        err_world.message.contains("legacy pre-v2"),
        "expected legacy pre-v2 hint in World::from_bytes error, got: {}",
        err_world.message
    );
    assert_eq!(w.canonical_hash(), pre_world_hash);
}

#[test]
fn issue_289_idle_command_and_action_kind_drift_rejected_by_sim_restore() {
    // 1. Mismatched Command layout with EMPTY pending queue must still be rejected by Sim::restore!
    let mut app_cmd_v1 = App::new();
    app_cmd_v1.tick_hz = 60;
    app_cmd_v1.command::<v1_nested::RigCmd>("Rig command v1");
    let mut app_cmd_v2 = App::new();
    app_cmd_v2.tick_hz = 60;
    app_cmd_v2.command::<v2_nested::RigCmd>("Rig command v2");

    let mut sim_v1 = app_cmd_v1.build(&Config::default()).unwrap();
    let mut sim_v2 = app_cmd_v2.build(&Config::default()).unwrap();
    sim_v1.steps(2).unwrap(); // pending queue is empty
    let snap_idle_v1 = sim_v1.try_snapshot().unwrap();
    let pre_v2 = sim_v2.hash().unwrap();
    let err_idle_cmd = sim_v2.restore(&snap_idle_v1).unwrap_err();
    assert_eq!(err_idle_cmd.code, "E-SNAPSHOT");
    assert!(
        err_idle_cmd.message.contains("simulation layout mismatch")
            && err_idle_cmd.message.contains(&sim_v1.layout_id())
            && err_idle_cmd.message.contains(&sim_v2.layout_id()),
        "expected simulation layout mismatch with both layout IDs, got: {}",
        err_idle_cmd.message
    );
    assert_eq!(sim_v2.hash().unwrap(), pre_v2);

    // 2. Held level `action("jump")` must NOT silently restore into `action_delta("jump")`.
    let mut app_level = App::new();
    app_level.tick_hz = 60;
    app_level.action("jump", "Jump level");
    let mut app_delta = App::new();
    app_delta.tick_hz = 60;
    app_delta.action_delta("jump", "Jump delta");

    let mut sim_level = app_level.build(&Config::default()).unwrap();
    let mut sim_delta = app_delta.build(&Config::default()).unwrap();
    sim_level.input("jump", 1.0).unwrap();
    sim_level.step().unwrap();
    let snap_level = sim_level.try_snapshot().unwrap();
    let pre_delta = sim_delta.hash().unwrap();
    let err_delta = sim_delta.restore(&snap_level).unwrap_err();
    assert_eq!(err_delta.code, "E-SNAPSHOT");
    assert!(
        err_delta.message.contains("simulation layout mismatch"),
        "expected simulation layout mismatch for level->delta flip, got: {}",
        err_delta.message
    );
    assert_eq!(sim_delta.hash().unwrap(), pre_delta);

    // 3. Added/removed unused action or command must fail Sim::restore atomically.
    let mut app_extra_action = App::new();
    app_extra_action.tick_hz = 60;
    app_extra_action.action("jump", "Jump level");
    app_extra_action.action("crouch", "Unused crouch");
    let mut sim_extra = app_extra_action.build(&Config::default()).unwrap();
    let pre_extra = sim_extra.hash().unwrap();
    let err_extra = sim_extra.restore(&snap_level).unwrap_err();
    assert_eq!(err_extra.code, "E-SNAPSHOT");
    assert!(err_extra.message.contains("simulation layout mismatch"));
    assert_eq!(sim_extra.hash().unwrap(), pre_extra);
}

#[test]
fn issue_289_reverse_v2_to_v1_event_tail_mismatch_and_minus_zero_command_history() {
    // 1. Reverse direction `v2 -> v1` for standalone `World::take_tail_with`.
    let mut w_ev_v2 = World::new();
    w_ev_v2.register_event::<v2_nested::DemoEvent>().unwrap();
    let _cur2 = w_ev_v2
        .event_cursor::<v2_nested::DemoEvent>(Tail::Seconds(5.0), 0, 0.0, 60, 0)
        .unwrap();
    w_ev_v2.new_tick(0, 0.0);
    w_ev_v2
        .send_event(0, 0.0, v2_nested::DemoEvent::default())
        .unwrap();
    w_ev_v2.new_tick(1, 1.0 / 60.0);
    w_ev_v2.new_tick(2, 2.0 / 60.0);
    w_ev_v2.new_tick(3, 3.0 / 60.0);
    let tail_v2 = w_ev_v2.put_tail();
    assert!(!tail_v2.is_empty());

    let mut w_ev_v1 = World::new();
    w_ev_v1.register_event::<v1_nested::DemoEvent>().unwrap();
    let pre_v1 = w_ev_v1.canonical_hash();
    let expected_v2_hex = w_ev_v2.info()[w_ev_v2.index_by_name("demo_event").unwrap()].layout_id();
    let expected_v1_hex = w_ev_v1.info()[w_ev_v1.index_by_name("demo_event").unwrap()].layout_id();
    let err_rev = w_ev_v1
        .take_tail_with(&tail_v2, &mut DecodeCtx::default())
        .unwrap_err();
    assert_schema_mismatch(&err_rev, "event tail store `demo_event`");
    assert!(
        err_rev
            .message
            .contains(&format!("snapshot={expected_v2_hex}"))
            && err_rev
                .message
                .contains(&format!("world={expected_v1_hex}")),
        "expected both snapshot={expected_v2_hex} and world={expected_v1_hex} in tail error, got: {}",
        err_rev.message
    );
    assert!(err_rev.message.contains("legacy pre-v2"));
    assert_eq!(w_ev_v1.canonical_hash(), pre_v1);

    // 2. Canonical `-0.0` vs `+0.0` in `Command.data` preserves `history_digest_before`
    //    so same-timeline rewinds retain pre-tick command/input logs.
    reflect! {
        pub struct FloatCmd {
            pub val: f32 = 0.0,
        }
    }
    let mut app = App::new();
    app.tick_hz = 60;
    app.command::<FloatCmd>("Float command");

    let mut sim_pos = app
        .build(&Config {
            seed: 7,
            ..Config::default()
        })
        .unwrap();
    let mut sim_neg = app
        .build(&Config {
            seed: 7,
            ..Config::default()
        })
        .unwrap();

    sim_pos.command(FloatCmd { val: 0.0_f32 }).unwrap();
    sim_neg.command(FloatCmd { val: -0.0_f32 }).unwrap();
    sim_pos.step().unwrap();
    sim_neg.step().unwrap();
    assert_eq!(sim_pos.hash().unwrap(), sim_neg.hash().unwrap());

    let snap_pos = sim_pos.try_snapshot().unwrap();
    sim_neg.steps(3).unwrap();
    // Rewinding `sim_neg` back to `snap_pos` (identical timeline up to `-0.0 == +0.0`)
    // MUST retain tick 0's recorded command in `command_log()`.
    sim_neg.restore(&snap_pos).unwrap();
    assert_eq!(sim_neg.command_log().len(), 1);
    assert_eq!(sim_neg.command_log()[0].tick, 0);
}

#[test]
fn issue_289_diamond_dag_24_levels_cyclic_and_mutual_recursion_hash_linearly() {
    macro_rules! define_diamond_dag {
        ($mod_name:ident, $($leaf_fields:tt)*) => {
            mod $mod_name {
                use scrim_core::reflect;
                reflect! { pub struct L0 { $($leaf_fields)* } }
                reflect! { pub struct L1 { pub a: Vec<L0>, pub b: Vec<L0> } }
                reflect! { pub struct L2 { pub a: Vec<L1>, pub b: Vec<L1> } }
                reflect! { pub struct L3 { pub a: Vec<L2>, pub b: Vec<L2> } }
                reflect! { pub struct L4 { pub a: Vec<L3>, pub b: Vec<L3> } }
                reflect! { pub struct L5 { pub a: Vec<L4>, pub b: Vec<L4> } }
                reflect! { pub struct L6 { pub a: Vec<L5>, pub b: Vec<L5> } }
                reflect! { pub struct L7 { pub a: Vec<L6>, pub b: Vec<L6> } }
                reflect! { pub struct L8 { pub a: Vec<L7>, pub b: Vec<L7> } }
                reflect! { pub struct L9 { pub a: Vec<L8>, pub b: Vec<L8> } }
                reflect! { pub struct L10 { pub a: Vec<L9>, pub b: Vec<L9> } }
                reflect! { pub struct L11 { pub a: Vec<L10>, pub b: Vec<L10> } }
                reflect! { pub struct L12 { pub a: Vec<L11>, pub b: Vec<L11> } }
                reflect! { pub struct L13 { pub a: Vec<L12>, pub b: Vec<L12> } }
                reflect! { pub struct L14 { pub a: Vec<L13>, pub b: Vec<L13> } }
                reflect! { pub struct L15 { pub a: Vec<L14>, pub b: Vec<L14> } }
                reflect! { pub struct L16 { pub a: Vec<L15>, pub b: Vec<L15> } }
                reflect! { pub struct L17 { pub a: Vec<L16>, pub b: Vec<L16> } }
                reflect! { pub struct L18 { pub a: Vec<L17>, pub b: Vec<L17> } }
                reflect! { pub struct L19 { pub a: Vec<L18>, pub b: Vec<L18> } }
                reflect! { pub struct L20 { pub a: Vec<L19>, pub b: Vec<L19> } }
                reflect! { pub struct L21 { pub a: Vec<L20>, pub b: Vec<L20> } }
                reflect! { pub struct L22 { pub a: Vec<L21>, pub b: Vec<L21> } }
                reflect! { pub struct L23 { pub a: Vec<L22>, pub b: Vec<L22> } }
                reflect! { pub struct L24 { pub a: Vec<L23>, pub b: Vec<L23> } }
            }
        };
    }

    // 1. Acyclic 24-level diamond DAG has 2^24 (>16M) paths from root `L24` to leaf `L0`.
    //    DFS discovery-ID `Field::hash_schema_with` + cached `StoreInfo::schema_hash` must
    //    register, snapshot, and detect leaf drift instantaneously without OOM.
    define_diamond_dag!(dag_a, pub leaf: f32 = 0.0);
    define_diamond_dag!(dag_b, pub leaf: f32 = 0.0, pub added: u32 = 1);

    let mut wa = World::new();
    wa.register_component::<dag_a::L24>().unwrap();
    let mut wb = World::new();
    wb.register_component::<dag_b::L24>().unwrap();

    assert_ne!(wa.layout_id(), wb.layout_id());
    let snap_a = wa.to_bytes();
    assert_schema_mismatch(&wb.from_bytes(&snap_a).unwrap_err(), "l24");

    // 2. Cyclic 24-level diamond DAG (`L0 -> Vec<L1> x2 ... L24 -> Vec<L0>`): every node sits on
    //    a cycle to `L0`, so partial ancestor-only memoization would blow up to O(2^24). DFS
    //    discovery-ID hashing stays strictly O((V + E) log V) and detects drift at `L24`.
    macro_rules! define_cyclic_diamond_dag {
        ($mod_name:ident, $($tail_fields:tt)*) => {
            mod $mod_name {
                use scrim_core::reflect;
                reflect! { pub struct L0 { pub a: Vec<L1>, pub b: Vec<L1> } }
                reflect! { pub struct L1 { pub a: Vec<L2>, pub b: Vec<L2> } }
                reflect! { pub struct L2 { pub a: Vec<L3>, pub b: Vec<L3> } }
                reflect! { pub struct L3 { pub a: Vec<L4>, pub b: Vec<L4> } }
                reflect! { pub struct L4 { pub a: Vec<L5>, pub b: Vec<L5> } }
                reflect! { pub struct L5 { pub a: Vec<L6>, pub b: Vec<L6> } }
                reflect! { pub struct L6 { pub a: Vec<L7>, pub b: Vec<L7> } }
                reflect! { pub struct L7 { pub a: Vec<L8>, pub b: Vec<L8> } }
                reflect! { pub struct L8 { pub a: Vec<L9>, pub b: Vec<L9> } }
                reflect! { pub struct L9 { pub a: Vec<L10>, pub b: Vec<L10> } }
                reflect! { pub struct L10 { pub a: Vec<L11>, pub b: Vec<L11> } }
                reflect! { pub struct L11 { pub a: Vec<L12>, pub b: Vec<L12> } }
                reflect! { pub struct L12 { pub a: Vec<L13>, pub b: Vec<L13> } }
                reflect! { pub struct L13 { pub a: Vec<L14>, pub b: Vec<L14> } }
                reflect! { pub struct L14 { pub a: Vec<L15>, pub b: Vec<L15> } }
                reflect! { pub struct L15 { pub a: Vec<L16>, pub b: Vec<L16> } }
                reflect! { pub struct L16 { pub a: Vec<L17>, pub b: Vec<L17> } }
                reflect! { pub struct L17 { pub a: Vec<L18>, pub b: Vec<L18> } }
                reflect! { pub struct L18 { pub a: Vec<L19>, pub b: Vec<L19> } }
                reflect! { pub struct L19 { pub a: Vec<L20>, pub b: Vec<L20> } }
                reflect! { pub struct L20 { pub a: Vec<L21>, pub b: Vec<L21> } }
                reflect! { pub struct L21 { pub a: Vec<L22>, pub b: Vec<L22> } }
                reflect! { pub struct L22 { pub a: Vec<L23>, pub b: Vec<L23> } }
                reflect! { pub struct L23 { pub a: Vec<L24>, pub b: Vec<L24> } }
                reflect! { pub struct L24 { pub back: Vec<L0>, $($tail_fields)* } }
            }
        };
    }

    define_cyclic_diamond_dag!(cyc_a, pub weight: f32 = 1.0);
    define_cyclic_diamond_dag!(cyc_b, pub weight: f32 = 1.0, pub extra: u32 = 0);

    let mut w_cyc_a = World::new();
    w_cyc_a.register_component::<cyc_a::L0>().unwrap();
    let mut w_cyc_b = World::new();
    w_cyc_b.register_component::<cyc_b::L0>().unwrap();
    assert_ne!(w_cyc_a.layout_id(), w_cyc_b.layout_id());
    assert_schema_mismatch(&w_cyc_b.from_bytes(&w_cyc_a.to_bytes()).unwrap_err(), "l0");

    // 3. Mutual recursion `A <-> B` terminates cleanly, detects drift inside `B`, and gives
    //    identical per-store `schema_hash` regardless of store registration order.
    mod rec_v1 {
        use scrim_core::reflect;
        reflect! { pub struct NodeA { pub bs: Vec<NodeB>, pub x: f32 = 0.0 } }
        reflect! { pub struct NodeB { pub a_s: Vec<NodeA>, pub y: u32 = 0 } }
    }
    mod rec_v2 {
        use scrim_core::reflect;
        reflect! { pub struct NodeA { pub bs: Vec<NodeB>, pub x: f32 = 0.0 } }
        reflect! { pub struct NodeB { pub a_s: Vec<NodeA>, pub y: u32 = 0, pub extra: bool = false } }
    }

    let mut w_ab = World::new();
    w_ab.register_component::<rec_v1::NodeA>().unwrap();
    w_ab.register_component::<rec_v1::NodeB>().unwrap();

    let mut w_ba = World::new();
    w_ba.register_component::<rec_v1::NodeB>().unwrap();
    w_ba.register_component::<rec_v1::NodeA>().unwrap();

    assert_eq!(
        w_ab.info()[w_ab.index_by_name("node_b").unwrap()].schema_hash(),
        w_ba.info()[w_ba.index_by_name("node_b").unwrap()].schema_hash(),
    );

    let mut w_v2 = World::new();
    w_v2.register_component::<rec_v2::NodeA>().unwrap();
    w_v2.register_component::<rec_v2::NodeB>().unwrap();
    assert_ne!(
        w_ab.info()[w_ab.index_by_name("node_a").unwrap()].schema_hash(),
        w_v2.info()[w_v2.index_by_name("node_a").unwrap()].schema_hash(),
    );
    assert_schema_mismatch(&w_v2.from_bytes(&w_ab.to_bytes()).unwrap_err(), "node_a");
}

#[test]
fn issue_289_substeps_opaque_vs_resource_custom_field_and_trailing_hash_tamper() {
    // 1. Substep count drift (`substeps = 1` vs `substeps = 4`, both inline `[[tick]]` and
    //    `Overrides::substeps`) must change `Sim::layout_id()` and fail `Sim::restore()`
    //    atomically with `"simulation layout mismatch"`.
    let app_sub1 = build_v1_app();
    let mut sim_sub1 = app_sub1.build(&Config::default()).unwrap();

    let mut app_sub4_toml = App::new();
    app_sub4_toml.tick_hz = 60;
    app_sub4_toml
        .component::<v1_nested::Demo>()
        .resource(v1_nested::DemoRes::default())
        .event::<v1_nested::DemoEvent>()
        .action("jump", "Jump")
        .command::<v1_nested::RigCmd>("Update spring rig");
    app_sub4_toml
        .system("demo::step", step_v1)
        .writes::<v1_nested::Demo>();
    app_sub4_toml
        .schedule(
            r#"
            [[tick]]
            name = "demo::step"
            substeps = 4
            "#,
        )
        .unwrap();
    let mut sim_sub4_toml = app_sub4_toml.build(&Config::default()).unwrap();

    let mut override_substeps = std::collections::BTreeMap::new();
    override_substeps.insert("demo::step".to_string(), 4u32);
    let cfg_sub4 = Config {
        overrides: Overrides {
            substeps: override_substeps,
            ..Overrides::default()
        },
        ..Config::default()
    };
    let mut sim_sub4_override = app_sub1.build(&cfg_sub4).unwrap();

    assert_ne!(sim_sub1.layout_id(), sim_sub4_toml.layout_id());
    assert_eq!(sim_sub4_toml.layout_id(), sim_sub4_override.layout_id());

    sim_sub1.steps(3).unwrap();
    let snap_sub1 = sim_sub1.try_snapshot().unwrap();
    let pre_sub4_hash = sim_sub4_override.hash().unwrap();
    let err_sub = sim_sub4_override.restore(&snap_sub1).unwrap_err();
    assert_eq!(err_sub.code, "E-SNAPSHOT");
    assert!(
        err_sub.message.contains("simulation layout mismatch")
            && err_sub.message.contains(&sim_sub1.layout_id())
            && err_sub.message.contains(&sim_sub4_override.layout_id()),
        "expected substep layout mismatch with both IDs, got: {}",
        err_sub.message
    );
    assert_eq!(sim_sub4_override.hash().unwrap(), pre_sub4_hash);

    // 2. Trailing 8-byte `Sim::schema_hash()` bit-flip and truncation both fail atomically.
    let mut sim_target = app_sub1.build(&Config::default()).unwrap();
    sim_target.steps(2).unwrap();
    let pre_target_hash = sim_target.hash().unwrap();
    let pre_target_tick = sim_target.tick();
    let pre_target_restores = sim_target.restores();

    let mut flipped = snap_sub1.clone();
    let last_idx = flipped.len() - 1;
    flipped[last_idx] ^= 0x01;
    let err_flip = sim_target.restore(&flipped).unwrap_err();
    assert_eq!(err_flip.code, "E-SNAPSHOT");
    assert!(
        err_flip.message.contains("simulation layout mismatch")
            && err_flip.message.contains(&sim_target.layout_id()),
        "expected simulation layout mismatch on trailing hash bit-flip, got: {}",
        err_flip.message
    );
    assert_eq!(sim_target.hash().unwrap(), pre_target_hash);
    assert_eq!(sim_target.tick(), pre_target_tick);
    assert_eq!(sim_target.restores(), pre_target_restores);

    let truncated_trailing = &snap_sub1[..snap_sub1.len() - 8];
    let err_trunc = sim_target.restore(truncated_trailing).unwrap_err();
    assert_eq!(err_trunc.code, "E-SNAPSHOT");
    assert!(
        err_trunc.message.contains("truncated"),
        "expected truncation error when trailing 8-byte Sim::schema_hash is stripped, got: {}",
        err_trunc.message
    );
    assert_eq!(sim_target.hash().unwrap(), pre_target_hash);
    assert_eq!(sim_target.tick(), pre_target_tick);
    assert_eq!(sim_target.restores(), pre_target_restores);

    // Also verify `sim_sub4_toml` accepts `sim_sub4_override` snapshot (identical layout).
    sim_sub4_override.steps(2).unwrap();
    let snap_sub4 = sim_sub4_override.try_snapshot().unwrap();
    sim_sub4_toml.restore(&snap_sub4).unwrap();
    assert_eq!(
        sim_sub4_toml.hash().unwrap(),
        sim_sub4_override.hash().unwrap()
    );

    // 3. Same-name `Kind::Opaque` vs `Kind::Resource` (even an empty reflected struct `Blob {}`)
    //    produce distinct `layout_id()`s and reject `World::from_bytes` in both directions.
    reflect! {
        pub struct Blob {}
    }
    let mut w_opaque = World::new();
    w_opaque
        .register_opaque(
            "blob",
            vec![1u8, 2, 3],
            Arc::new(|v: &Vec<u8>| v.clone()),
            Arc::new(|b: &[u8]| Ok(b.to_vec())),
        )
        .unwrap();
    let mut w_res = World::new();
    w_res.register_resource(Blob::default()).unwrap();

    assert_ne!(w_opaque.layout_id(), w_res.layout_id());
    let pre_res = w_res.canonical_hash();
    let err_op_to_res = w_res.from_bytes(&w_opaque.to_bytes()).unwrap_err();
    assert_eq!(err_op_to_res.code, "E-SNAPSHOT");
    assert!(
        err_op_to_res.message.contains("kind tag"),
        "expected kind tag mismatch for Opaque -> Resource, got: {}",
        err_op_to_res.message
    );
    assert_eq!(w_res.canonical_hash(), pre_res);

    let pre_op = w_opaque.canonical_hash();
    let err_res_to_op = w_opaque.from_bytes(&w_res.to_bytes()).unwrap_err();
    assert_eq!(err_res_to_op.code, "E-SNAPSHOT");
    assert!(
        err_res_to_op.message.contains("kind tag"),
        "expected kind tag mismatch for Resource -> Opaque, got: {}",
        err_res_to_op.message
    );
    assert_eq!(w_opaque.canonical_hash(), pre_op);

    // 4. Custom manual `impl Field` types sharing identical `ty()` that override
    //    `hash_schema_with` produce distinct store schema hashes and fail atomically.
    mod custom_field {
        use scrim_core::scrim_math::hash::Fnv1a64;
        use scrim_core::{DecodeCtx, Error, Field, Value, reflect};
        use std::any::TypeId;
        use std::collections::BTreeMap;

        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct CustomV1(pub u32);

        impl Field for CustomV1 {
            const MIN_BYTES: usize = 4;
            fn ty() -> String {
                "CustomToken".into()
            }
            fn schema_with(_seen: &mut Vec<TypeId>) -> String {
                "CustomToken{v1:u32}".into()
            }
            fn hash_schema_with(h: &mut Fnv1a64, _visited: &mut BTreeMap<TypeId, u64>) {
                h.write_u8(0);
                h.write_str("CustomToken{v1:u32}");
            }
            fn to_json(&self) -> Value {
                Value::from(self.0)
            }
            fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
                Ok(Self(u32::from_json(v)?))
            }
            fn put(&self, out: &mut Vec<u8>) {
                self.0.put(out);
            }
            fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
                Ok(Self(u32::take_with(input, ctx)?))
            }
            fn hash_into(&self, h: &mut Fnv1a64) {
                self.0.hash_into(h);
            }
        }

        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct CustomV2(pub u32, pub u32);

        impl Field for CustomV2 {
            const MIN_BYTES: usize = 8;
            fn ty() -> String {
                "CustomToken".into()
            }
            fn schema_with(_seen: &mut Vec<TypeId>) -> String {
                "CustomToken{v2:u32,u32}".into()
            }
            fn hash_schema_with(h: &mut Fnv1a64, _visited: &mut BTreeMap<TypeId, u64>) {
                h.write_u8(0);
                h.write_str("CustomToken{v2:u32,u32}");
            }
            fn to_json(&self) -> Value {
                serde_json::json!([self.0, self.1])
            }
            fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
                let arr = v
                    .as_array()
                    .ok_or_else(|| Error::path("expected 2-element array"))?;
                if arr.len() != 2 {
                    return Err(Error::path("expected 2 elements"));
                }
                Ok(Self(u32::from_json(&arr[0])?, u32::from_json(&arr[1])?))
            }
            fn put(&self, out: &mut Vec<u8>) {
                self.0.put(out);
                self.1.put(out);
            }
            fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
                Ok(Self(
                    u32::take_with(input, ctx)?,
                    u32::take_with(input, ctx)?,
                ))
            }
            fn hash_into(&self, h: &mut Fnv1a64) {
                self.0.hash_into(h);
                self.1.hash_into(h);
            }
        }

        pub mod a {
            use super::*;
            reflect! {
                pub struct Carrier {
                    pub tok: CustomV1,
                }
            }
        }
        pub mod b {
            use super::*;
            reflect! {
                pub struct Carrier {
                    pub tok: CustomV2,
                }
            }
        }
    }

    let mut w_custom_a = World::new();
    w_custom_a
        .register_component::<custom_field::a::Carrier>()
        .unwrap();
    let e_ca = w_custom_a.spawn();
    w_custom_a.insert(
        e_ca,
        custom_field::a::Carrier {
            tok: custom_field::CustomV1(7),
        },
    );

    let mut w_custom_b = World::new();
    w_custom_b
        .register_component::<custom_field::b::Carrier>()
        .unwrap();
    assert_ne!(w_custom_a.layout_id(), w_custom_b.layout_id());
    assert_schema_mismatch(
        &w_custom_b.from_bytes(&w_custom_a.to_bytes()).unwrap_err(),
        "carrier",
    );
}

#[test]
fn issue_289_pass3_dag_step_describe_container_tags_legacy_tail_and_dup_zero_action() {
    use scrim_core::Reflect;

    // 1. Acyclic & cyclic 24-level diamond DAGs run through `Sim::step()` (range_checks = true),
    //    `App::describe()`, and `World::describe()` in linear time without hang or OOM.
    macro_rules! define_acyclic_dag {
        ($mod_name:ident) => {
            mod $mod_name {
                use scrim_core::reflect;
                reflect! { pub struct L0 { pub leaf: f32 = 0.0 } }
                reflect! { pub struct L1 { pub a: Vec<L0>, pub b: Vec<L0> } }
                reflect! { pub struct L2 { pub a: Vec<L1>, pub b: Vec<L1> } }
                reflect! { pub struct L3 { pub a: Vec<L2>, pub b: Vec<L2> } }
                reflect! { pub struct L4 { pub a: Vec<L3>, pub b: Vec<L3> } }
                reflect! { pub struct L5 { pub a: Vec<L4>, pub b: Vec<L4> } }
                reflect! { pub struct L6 { pub a: Vec<L5>, pub b: Vec<L5> } }
                reflect! { pub struct L7 { pub a: Vec<L6>, pub b: Vec<L6> } }
                reflect! { pub struct L8 { pub a: Vec<L7>, pub b: Vec<L7> } }
                reflect! { pub struct L9 { pub a: Vec<L8>, pub b: Vec<L8> } }
                reflect! { pub struct L10 { pub a: Vec<L9>, pub b: Vec<L9> } }
                reflect! { pub struct L11 { pub a: Vec<L10>, pub b: Vec<L10> } }
                reflect! { pub struct L12 { pub a: Vec<L11>, pub b: Vec<L11> } }
                reflect! { pub struct L13 { pub a: Vec<L12>, pub b: Vec<L12> } }
                reflect! { pub struct L14 { pub a: Vec<L13>, pub b: Vec<L13> } }
                reflect! { pub struct L15 { pub a: Vec<L14>, pub b: Vec<L14> } }
                reflect! { pub struct L16 { pub a: Vec<L15>, pub b: Vec<L15> } }
                reflect! { pub struct L17 { pub a: Vec<L16>, pub b: Vec<L16> } }
                reflect! { pub struct L18 { pub a: Vec<L17>, pub b: Vec<L17> } }
                reflect! { pub struct L19 { pub a: Vec<L18>, pub b: Vec<L18> } }
                reflect! { pub struct L20 { pub a: Vec<L19>, pub b: Vec<L19> } }
                reflect! { pub struct L21 { pub a: Vec<L20>, pub b: Vec<L20> } }
                reflect! { pub struct L22 { pub a: Vec<L21>, pub b: Vec<L21> } }
                reflect! { pub struct L23 { pub a: Vec<L22>, pub b: Vec<L22> } }
                reflect! { pub struct L24 { pub a: Vec<L23>, pub b: Vec<L23> } }
            }
        };
    }
    macro_rules! define_cyclic_dag {
        ($mod_name:ident, $($extra_root_fields:tt)*) => {
            mod $mod_name {
                use scrim_core::reflect;
                reflect! { pub struct L0 { pub a: Vec<L1>, pub b: Vec<L1>, $($extra_root_fields)* } }
                reflect! { pub struct L1 { pub a: Vec<L2>, pub b: Vec<L2> } }
                reflect! { pub struct L2 { pub a: Vec<L3>, pub b: Vec<L3> } }
                reflect! { pub struct L3 { pub a: Vec<L4>, pub b: Vec<L4> } }
                reflect! { pub struct L4 { pub a: Vec<L5>, pub b: Vec<L5> } }
                reflect! { pub struct L5 { pub a: Vec<L6>, pub b: Vec<L6> } }
                reflect! { pub struct L6 { pub a: Vec<L7>, pub b: Vec<L7> } }
                reflect! { pub struct L7 { pub a: Vec<L8>, pub b: Vec<L8> } }
                reflect! { pub struct L8 { pub a: Vec<L9>, pub b: Vec<L9> } }
                reflect! { pub struct L9 { pub a: Vec<L10>, pub b: Vec<L10> } }
                reflect! { pub struct L10 { pub a: Vec<L11>, pub b: Vec<L11> } }
                reflect! { pub struct L11 { pub a: Vec<L12>, pub b: Vec<L12> } }
                reflect! { pub struct L12 { pub a: Vec<L13>, pub b: Vec<L13> } }
                reflect! { pub struct L13 { pub a: Vec<L14>, pub b: Vec<L14> } }
                reflect! { pub struct L14 { pub a: Vec<L15>, pub b: Vec<L15> } }
                reflect! { pub struct L15 { pub a: Vec<L16>, pub b: Vec<L16> } }
                reflect! { pub struct L16 { pub a: Vec<L17>, pub b: Vec<L17> } }
                reflect! { pub struct L17 { pub a: Vec<L18>, pub b: Vec<L18> } }
                reflect! { pub struct L18 { pub a: Vec<L19>, pub b: Vec<L19> } }
                reflect! { pub struct L19 { pub a: Vec<L20>, pub b: Vec<L20> } }
                reflect! { pub struct L20 { pub a: Vec<L21>, pub b: Vec<L21> } }
                reflect! { pub struct L21 { pub a: Vec<L22>, pub b: Vec<L22> } }
                reflect! { pub struct L22 { pub a: Vec<L23>, pub b: Vec<L23> } }
                reflect! { pub struct L23 { pub a: Vec<L24>, pub b: Vec<L24> } }
                reflect! { pub struct L24 { pub back: Vec<L0> } }
            }
        };
    }

    define_acyclic_dag!(step_dag);
    define_cyclic_dag!(step_cyc_unranged, pub tag: u32 = 0);
    define_cyclic_dag!(step_cyc_ranged, pub bounded: f32 [0.0..=1.0] = 0.5);

    fn touch_acyclic(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _col = ctx.write::<step_dag::L24>()?;
        Ok(())
    }
    fn touch_cyc_unranged(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let _col = ctx.write::<step_cyc_unranged::L0>()?;
        Ok(())
    }
    fn violate_cyc_ranged(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut col = ctx.write::<step_cyc_ranged::L0>()?;
        for (_, mut row) in col.iter_mut() {
            row.bounded = 2.5;
        }
        Ok(())
    }

    assert!(!<step_dag::L24 as Reflect>::has_ranges());
    assert!(!<step_cyc_unranged::L0 as Reflect>::has_ranges());
    // Cyclic ancestor range on later sibling field `bounded` MUST still return `true`!
    assert!(<step_cyc_ranged::L0 as Reflect>::has_ranges());
    assert!(<step_cyc_ranged::L1 as Reflect>::has_ranges());

    let mut app_dag = App::new();
    app_dag.tick_hz = 60;
    app_dag.component::<step_dag::L24>();
    app_dag
        .system("dag::step", touch_acyclic)
        .writes::<step_dag::L24>();
    app_dag
        .schedule("[[tick]]\nname = \"dag::step\"\n")
        .unwrap();
    let desc_dag = app_dag.describe(&Overrides::default()).unwrap();
    let desc_dag_json = serde_json::to_string(&desc_dag).unwrap();
    assert!(
        desc_dag_json.len() < 32_768,
        "DAG describe JSON must stay bounded, got {} bytes",
        desc_dag_json.len()
    );
    let mut sim_dag = app_dag.build(&Config::default()).unwrap();
    assert!(
        serde_json::to_string(&sim_dag.world.describe())
            .unwrap()
            .len()
            < 32_768
    );
    let e_dag = sim_dag.world.spawn();
    sim_dag.world.insert(e_dag, step_dag::L24::default());
    sim_dag.steps(2).unwrap();

    let mut app_cyc = App::new();
    app_cyc.tick_hz = 60;
    app_cyc.component::<step_cyc_unranged::L0>();
    app_cyc
        .system("cyc::step", touch_cyc_unranged)
        .writes::<step_cyc_unranged::L0>();
    app_cyc
        .schedule("[[tick]]\nname = \"cyc::step\"\n")
        .unwrap();
    let desc_cyc = app_cyc.describe(&Overrides::default()).unwrap();
    assert!(serde_json::to_string(&desc_cyc).unwrap().len() < 32_768);
    let mut sim_cyc = app_cyc.build(&Config::default()).unwrap();
    assert!(
        serde_json::to_string(&sim_cyc.world.describe())
            .unwrap()
            .len()
            < 32_768
    );
    let e_cyc = sim_cyc.world.spawn();
    sim_cyc
        .world
        .insert(e_cyc, step_cyc_unranged::L0::default());
    sim_cyc.steps(2).unwrap();

    // Verify cached `StoreInfo::ranged` catches runtime range violation on cyclic DAG.
    let mut app_cyc_rng = App::new();
    app_cyc_rng.tick_hz = 60;
    app_cyc_rng.component::<step_cyc_ranged::L0>();
    app_cyc_rng
        .system("cyc::violate", violate_cyc_ranged)
        .writes::<step_cyc_ranged::L0>();
    app_cyc_rng
        .schedule("[[tick]]\nname = \"cyc::violate\"\n")
        .unwrap();
    let mut sim_cyc_rng = app_cyc_rng.build(&Config::default()).unwrap();
    sim_cyc_rng.set_range_checks(true);
    let e_rng = sim_cyc_rng.world.spawn();
    sim_cyc_rng
        .world
        .insert(e_rng, step_cyc_ranged::L0::default());
    let err_rng = sim_cyc_rng.step().unwrap_err();
    assert_eq!(err_rng.code, "E-RANGE");

    // 2. Prefix-free container tag separation: bare T, [T; 1], Vec<T>, Option<T>,
    //    Vec<Option<T>>, and Option<Vec<T>> must all yield pairwise distinct layout IDs.
    mod tag_sep {
        use scrim_core::reflect;
        pub mod bare {
            use super::*;
            reflect! { pub struct Boxed { pub v: u32 = 0 } }
        }
        pub mod arr1 {
            use super::*;
            reflect! { pub struct Boxed { pub v: [u32; 1] = [0] } }
        }
        pub mod vec_t {
            use super::*;
            reflect! { pub struct Boxed { pub v: Vec<u32> } }
        }
        pub mod opt_t {
            use super::*;
            reflect! { pub struct Boxed { pub v: Option<u32> } }
        }
        pub mod vec_opt {
            use super::*;
            reflect! { pub struct Boxed { pub v: Vec<Option<u32>> } }
        }
        pub mod opt_vec {
            use super::*;
            reflect! { pub struct Boxed { pub v: Option<Vec<u32>> } }
        }
    }
    let mut ids = std::collections::BTreeSet::new();
    for id in [
        {
            let mut w = World::new();
            w.register_component::<tag_sep::bare::Boxed>().unwrap();
            w.layout_id()
        },
        {
            let mut w = World::new();
            w.register_component::<tag_sep::arr1::Boxed>().unwrap();
            w.layout_id()
        },
        {
            let mut w = World::new();
            w.register_component::<tag_sep::vec_t::Boxed>().unwrap();
            w.layout_id()
        },
        {
            let mut w = World::new();
            w.register_component::<tag_sep::opt_t::Boxed>().unwrap();
            w.layout_id()
        },
        {
            let mut w = World::new();
            w.register_component::<tag_sep::vec_opt::Boxed>().unwrap();
            w.layout_id()
        },
        {
            let mut w = World::new();
            w.register_component::<tag_sep::opt_vec::Boxed>().unwrap();
            w.layout_id()
        },
    ] {
        assert!(
            ids.insert(id.clone()),
            "duplicate container tag layout_id `{id}`"
        );
    }
    assert_eq!(ids.len(), 6);

    // 3. Legacy pre-v2 standalone event tail buffer (missing 8-byte schema_hash between
    //    store name and len_u64) fails atomically with schema mismatch + legacy pre-v2 hint.
    let mut w_ev = World::new();
    w_ev.register_event::<v1_nested::DemoEvent>().unwrap();
    let pre_ev_hash = w_ev.canonical_hash();
    let mut legacy_tail = Vec::new();
    1u64.put(&mut legacy_tail); // new_orders
    1u32.put(&mut legacy_tail); // 1 event store
    String::from("demo_event").put(&mut legacy_tail);
    // In v1, payload length (12 bytes = floor u64 + count u32) followed store name directly!
    12u64.put(&mut legacy_tail);
    0u64.put(&mut legacy_tail);
    0u32.put(&mut legacy_tail);
    let err_legacy_tail = w_ev
        .take_tail_with(&legacy_tail, &mut DecodeCtx::default())
        .unwrap_err();
    assert_schema_mismatch(&err_legacy_tail, "event tail store `demo_event`");
    assert!(err_legacy_tail.message.contains("legacy pre-v2"));
    assert_eq!(w_ev.canonical_hash(), pre_ev_hash);

    // 4. Forged SCRSNAP2 with duplicate zero-valued input actions (`0.0`/`0.0`, `0.0`/`-0.0`,
    //    and `0.0`/`1.0`) must be rejected by `Sim::restore()`.
    let mut app_act = App::new();
    app_act.tick_hz = 60;
    app_act.action("jump", "Jump");
    let mut sim_act = app_act.build(&Config::default()).unwrap();
    sim_act.step().unwrap();
    let pre_act_hash = sim_act.hash().unwrap();

    for second_val in [0.0_f32, -0.0_f32, 1.0_f32] {
        let mut forged = Vec::new();
        forged.extend_from_slice(b"SCRSNAP2");
        1u64.put(&mut forged); // tick
        0u64.put(&mut forged); // seed
        1u64.put(&mut forged); // run_counter
        60u32.put(&mut forged); // tick_hz
        0u64.put(&mut forged); // history_digest
        0u32.put(&mut forged); // state_count (0 systems)
        2u32.put(&mut forged); // action_count = 2 duplicates!
        String::from("jump").put(&mut forged);
        0.0_f32.put(&mut forged);
        String::from("jump").put(&mut forged);
        second_val.put(&mut forged);
        // Append valid world + empty edges/inputs/cmds + trailing schema_hash so only duplicate check triggers.
        sim_act.world.put(&mut forged);
        0u32.put(&mut forged);
        0u32.put(&mut forged);
        0u32.put(&mut forged);
        sim_act.schema_hash().put(&mut forged);

        let err_dup = sim_act.restore(&forged).unwrap_err();
        assert_eq!(err_dup.code, "E-SNAPSHOT");
        assert!(
            err_dup.message.contains("duplicate input action `jump`"),
            "expected duplicate input action error for second_val={second_val}, got: {}",
            err_dup.message
        );
        assert_eq!(sim_act.hash().unwrap(), pre_act_hash);
    }

    // 5. Deeply nested (70-layer = 142 decode depth > default MAX_SNAPSHOT_DEPTH=128) pending
    //    command JSON genuinely requires caller-raised `DecodeLimits::max_depth` and exercises
    //    both iterative `approx_json_bytes` (on restore) and iterative `hash_json_canonical`
    //    (on post-step rewind `history_digest_before(tick == 1)`).
    reflect! {
        pub struct ChainNode {
            pub next: Vec<ChainNode>,
        }
    }
    let mut app_deep = App::new();
    app_deep.tick_hz = 60;
    app_deep.command::<ChainNode>("Deep chain");
    let mut sim_deep = app_deep.build(&Config::default()).unwrap();
    let high_limits = scrim_core::DecodeLimits {
        max_depth: 256,
        ..scrim_core::DecodeLimits::default()
    };
    let init_snap = sim_deep.try_snapshot().unwrap();
    sim_deep
        .restore_with_limits(&init_snap, high_limits)
        .unwrap();
    let mut deep = ChainNode { next: Vec::new() };
    for _ in 0..70 {
        deep = ChainNode { next: vec![deep] };
    }
    sim_deep.command(deep).unwrap();
    let snap_deep = sim_deep.try_snapshot().unwrap();

    // Default `max_depth = 128` MUST reject 70-layer pending command (non-vacuous depth check).
    let mut sim_deep_rt = app_deep.build(&Config::default()).unwrap();
    let err_default_depth = sim_deep_rt.restore(&snap_deep).unwrap_err();
    assert_eq!(err_default_depth.code, "E-SNAPSHOT");
    assert!(
        err_default_depth.message.contains("nesting depth"),
        "expected nesting depth failure under default limits, got: {}",
        err_default_depth.message
    );

    // Raised `max_depth = 256` succeeds cleanly through `approx_json_bytes`.
    sim_deep_rt
        .restore_with_limits(&snap_deep, high_limits)
        .unwrap();
    assert_eq!(sim_deep_rt.hash().unwrap(), sim_deep.hash().unwrap());

    // Advance both past tick 0 so the 70-layer command enters `cmds.log` (`tick == 0 < 1`),
    // then snapshot at tick 1 and rewind from tick 2 -> tick 1 to exercise `hash_json_canonical`
    // on both snapshot capture and `same_timeline` restore verification.
    sim_deep.step().unwrap();
    sim_deep_rt.step().unwrap();
    let snap_after = sim_deep.try_snapshot().unwrap();
    sim_deep_rt.step().unwrap();
    assert_eq!(sim_deep_rt.tick(), 2);
    sim_deep_rt
        .restore_with_limits(&snap_after, high_limits)
        .unwrap();
    assert_eq!(sim_deep_rt.tick(), 1);
    assert_eq!(sim_deep_rt.command_log().len(), 1);
    assert_eq!(sim_deep_rt.command_log()[0].tick, 0);
}
