//! Display-free integration tests for `scrim-platform` proving fixed-step
//! stall clamping, resized `0x0` and occlusion guards, focus-loss input release,
//! canonical key/mouse translation, same-tick tap edge vs level semantics, and
//! bit-exact `InputRecord` replay parity across 30 / 60 / 120 / 144 Hz display
//! presentation schedules.

use scrim_core::{App, Bindings, Config, Ctx, Error, InputEntry, InputRecord, Sim, reflect};
use scrim_platform::{
    ALL_MOUSE_BUTTONS, ALL_PLATFORM_KEYS, FixedStepClock, LiveSession, PlatformConfig,
    PlatformEvent, PlatformKey, PlatformMouseButton, canonical_key_name, canonical_mouse_button,
};
use std::collections::BTreeSet;

reflect! {
    struct PlayerState {
        x: f32,
        y: f32,
        yaw: f32,
        zoom: f32,
        cursor_x: f32,
        fire_held_ticks: u32,
        jump_edges: u32,
        jump_held_ticks: u32,
        pause_count: u32,
    }
}

reflect! {
    struct TogglePause {
        reason: u32,
    }
}

fn integrate(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let move_x = ctx.action("move_x");
    let move_y = ctx.action("move_y");
    let fire = ctx.action("fire");
    let jump_level = ctx.action("jump");
    let jump_pressed = ctx.pressed("jump");
    let look_x = ctx.action("look_x");
    let zoom = ctx.action("zoom");
    let cursor_x = ctx.action("cursor_x");
    let pauses = ctx.commands::<TogglePause>()?.len() as u32;

    let mut state = ctx.res_mut::<PlayerState>()?;
    state.x += move_x * dt;
    state.y += move_y * dt;
    state.yaw += look_x;
    state.zoom += zoom;
    state.cursor_x = cursor_x;
    if fire > 0.5 {
        state.fire_held_ticks += 1;
    }
    state.jump_edges += jump_pressed;
    if jump_level > 0.5 {
        state.jump_held_ticks += 1;
    }
    state.pause_count += pauses;
    Ok(())
}

fn build_test_app() -> App {
    let mut app = App::new();
    app.tick_hz = 60;
    app.resource(PlayerState::default())
        .action("move_x", "horizontal move")
        .action("move_y", "vertical move")
        .action("fire", "primary fire")
        .action("jump", "jump button")
        .action_delta("look_x", "horizontal camera look delta")
        .action_delta("zoom", "scroll wheel zoom delta")
        .action("cursor_x", "normalized cursor x")
        .command::<TogglePause>("toggle pause command");
    app.system("game::integrate", integrate)
        .writes::<PlayerState>();
    app.schedule("[[tick]]\nname = \"game::integrate\"\n")
        .expect("valid test schedule");
    app
}

fn read_state(sim: &Sim) -> PlayerState {
    sim.world
        .try_resource::<PlayerState>()
        .expect("PlayerState resource")
        .clone()
}

fn build_test_bindings() -> Bindings {
    let toml = r#"
[action.move_x]
positive = ["KeyD"]
negative = ["KeyA"]

[action.move_y]
positive = ["KeyW"]
negative = ["KeyS"]

[action.fire]
keys = ["Mouse0"]

[action.jump]
keys = ["Space"]

[action.look_x]
positive = ["ArrowRight"]
negative = ["ArrowLeft"]
rate = 2.0

[action.zoom]
mouse = "wheel"

[action.cursor_x]
mouse = "x"

[command.toggle_pause]
keys = ["Escape"]
[command.toggle_pause.data]
reason = 7
"#;
    Bindings::parse(toml).expect("valid test bindings TOML")
}

fn new_sim(app: &App, seed: u64) -> Sim {
    app.build(&Config {
        seed,
        ..Config::default()
    })
    .expect("build test sim")
}

#[test]
fn config_and_clock_validation_rejects_invalid_bounds() {
    for bad in [
        PlatformConfig {
            initial_size: (0, 720),
            ..PlatformConfig::default()
        },
        PlatformConfig {
            initial_size: (4097, 720),
            ..PlatformConfig::default()
        },
        PlatformConfig {
            shadow_size: 64,
            ..PlatformConfig::default()
        },
        PlatformConfig {
            max_frame_dt_s: f64::NAN,
            ..PlatformConfig::default()
        },
        PlatformConfig {
            max_substeps: 0,
            ..PlatformConfig::default()
        },
    ] {
        assert_eq!(bad.validate().unwrap_err().code, "E-USAGE");
    }

    assert_eq!(FixedStepClock::new(0, 0.1, 8).unwrap_err().code, "E-USAGE");
    assert_eq!(
        FixedStepClock::new(60, -0.1, 8).unwrap_err().code,
        "E-USAGE"
    );
    assert_eq!(FixedStepClock::new(60, 0.1, 0).unwrap_err().code, "E-USAGE");
}

#[test]
fn stall_dt_clamp_non_finite_and_anti_spiral_shedding() {
    let mut clock = FixedStepClock::new(60, 0.1, 4).unwrap();

    // Non-finite and non-positive deltas must never corrupt the accumulator.
    assert_eq!(clock.advance(f64::NAN), 0);
    assert_eq!(clock.advance(f64::INFINITY), 0);
    assert_eq!(clock.advance(f64::NEG_INFINITY), 0);
    assert_eq!(clock.advance(-0.5), 0);
    assert_eq!(clock.advance(0.0), 0);
    assert_eq!(clock.accumulator_s(), 0.0);

    // 10.0s stall clamps to 0.1s (6 ticks at 60 Hz), executes max_substeps=4,
    // and sheds remaining 2 ticks so the next tiny frame does not spiral.
    assert_eq!(clock.advance(10.0), 4);
    assert_eq!(clock.accumulator_s(), 0.0);
    assert_eq!(clock.advance(0.001), 0);

    // Non-saturated frame keeps its sub-tick remainder accurately.
    let mut exact = FixedStepClock::new(60, 0.1, 8).unwrap();
    assert_eq!(exact.advance(0.025), 1); // 1.5 ticks -> 1 tick + 0.5 tick remainder
    assert!(exact.accumulator_s() > 0.008 && exact.accumulator_s() < 0.009);
    assert_eq!(exact.advance(0.010), 1); // 0.5 + 0.6 ticks -> 1 tick
}

#[test]
fn minimized_zero_size_and_occlusion_gate_should_render() {
    let app = build_test_app();
    let cfg = PlatformConfig::default();
    let mut session = LiveSession::new(new_sim(&app, 7), build_test_bindings(), &cfg).unwrap();

    assert!(session.should_render());
    assert_eq!(session.surface_size(), (1280, 720));

    session
        .handle_event(PlatformEvent::Resized {
            width: 0,
            height: 0,
        })
        .unwrap();
    assert!(!session.should_render());
    assert_eq!(session.surface_size(), (0, 0));

    session
        .handle_event(PlatformEvent::Resized {
            width: 800,
            height: 0,
        })
        .unwrap();
    assert!(!session.should_render());

    session
        .handle_event(PlatformEvent::Resized {
            width: 800,
            height: 600,
        })
        .unwrap();
    assert!(session.should_render());

    session.handle_event(PlatformEvent::Occluded(true)).unwrap();
    assert!(!session.should_render());
    assert!(session.occluded());

    session
        .handle_event(PlatformEvent::Occluded(false))
        .unwrap();
    assert!(session.should_render());
    assert!(!session.occluded());

    assert!(!session.close_requested());
    session.handle_event(PlatformEvent::CloseRequested).unwrap();
    assert!(session.close_requested());
}

#[test]
fn focus_loss_releases_all_held_inputs_and_ignores_unfocused_events() {
    let app = build_test_app();
    let cfg = PlatformConfig::default();
    let mut session = LiveSession::new(new_sim(&app, 11), build_test_bindings(), &cfg).unwrap();

    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::KeyW,
            down: true,
        })
        .unwrap();
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::Space,
            down: true,
        })
        .unwrap();
    session
        .handle_event(PlatformEvent::MouseButton {
            button: PlatformMouseButton::Left,
            down: true,
        })
        .unwrap();
    assert_eq!(session.step_frame(1.0 / 60.0).unwrap(), 1);

    let before = read_state(session.sim());
    assert!(before.y > 0.0);
    assert_eq!(before.fire_held_ticks, 1);
    assert_eq!(before.jump_held_ticks, 1);

    // Losing focus must call Bindings::release_all so nothing sticks on the next tick.
    session.handle_event(PlatformEvent::Focused(false)).unwrap();
    assert!(!session.focused());

    // Ghost inputs while unfocused must be ignored.
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::Escape,
            down: true,
        })
        .unwrap();
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::KeyD,
            down: true,
        })
        .unwrap();
    session
        .handle_event(PlatformEvent::MouseButton {
            button: PlatformMouseButton::Left,
            down: true,
        })
        .unwrap();

    assert_eq!(session.step_frame(1.0 / 60.0).unwrap(), 1);
    let after = read_state(session.sim());
    assert_eq!(after.x, before.x);
    assert_eq!(after.y, before.y);
    assert_eq!(after.fire_held_ticks, 1);
    assert_eq!(after.jump_held_ticks, 1);
    assert_eq!(after.pause_count, 0);

    // Regaining focus restores normal input handling.
    session.handle_event(PlatformEvent::Focused(true)).unwrap();
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::KeyD,
            down: true,
        })
        .unwrap();
    assert_eq!(session.step_frame(1.0 / 60.0).unwrap(), 1);
    assert!(read_state(session.sim()).x > after.x);
}

#[test]
fn canonical_key_and_mouse_names_are_unique_and_duplicate_press_fires_command_once() {
    let key_names: BTreeSet<&str> = ALL_PLATFORM_KEYS
        .into_iter()
        .map(canonical_key_name)
        .collect();
    assert_eq!(key_names.len(), ALL_PLATFORM_KEYS.len());

    let btn_names: BTreeSet<&str> = ALL_MOUSE_BUTTONS
        .into_iter()
        .map(canonical_mouse_button)
        .collect();
    assert_eq!(btn_names.len(), ALL_MOUSE_BUTTONS.len());
    assert!(key_names.is_disjoint(&btn_names));

    let app = build_test_app();
    let cfg = PlatformConfig::default();
    let mut session = LiveSession::new(new_sim(&app, 19), build_test_bindings(), &cfg).unwrap();

    // Repeated down:true without an intervening release must not fire Escape's command twice.
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::Escape,
            down: true,
        })
        .unwrap();
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::Escape,
            down: true,
        })
        .unwrap();
    session.step_frame(1.0 / 60.0).unwrap();
    assert_eq!(read_state(session.sim()).pause_count, 1);
}

#[test]
fn same_tick_tap_records_edge_zero_level_and_replays_bit_exact() {
    let app = build_test_app();
    let cfg = PlatformConfig::default();
    let mut session = LiveSession::new(new_sim(&app, 23), build_test_bindings(), &cfg).unwrap();

    // Press and release Space within the exact same tick before stepping.
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::Space,
            down: true,
        })
        .unwrap();
    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::Space,
            down: false,
        })
        .unwrap();
    assert_eq!(session.step_frame(1.0 / 60.0).unwrap(), 1);

    let state = read_state(session.sim());
    assert_eq!(
        state.jump_edges, 1,
        "edge counter must observe same-tick tap"
    );
    assert_eq!(
        state.jump_held_ticks, 0,
        "level action() is 0.0 when released before run_tick"
    );

    let record = session.record();
    let jump_entries: Vec<_> = record
        .entries
        .iter()
        .filter(|e| matches!(e, InputEntry::Level(ev) if ev.action == "jump"))
        .collect();
    assert_eq!(
        jump_entries.len(),
        2,
        "both press and release transitions must be preserved in InputRecord"
    );

    let replayed = Sim::replay(&app, &record, Vec::new(), 1).unwrap();
    assert_eq!(replayed.hash().unwrap(), session.sim().hash().unwrap());
    assert_eq!(read_state(&replayed), state);
}

#[test]
fn multi_rate_30_60_120_144_hz_match_bit_exact_and_replay_via_input_record() {
    let app = build_test_app();
    let cfg = PlatformConfig {
        max_frame_dt_s: 0.1,
        max_substeps: 8,
        ..PlatformConfig::default()
    };

    // 13 timed transitions spanning 1.0 second (60 fixed sim ticks):
    // held movement, rate-integrated analog look (`Bindings::advance`),
    // same-tick jump tap, mouse move, wheel delta, bound command, and focus loss.
    let timeline = || -> Vec<(f64, PlatformEvent)> {
        vec![
            (
                0.0,
                PlatformEvent::Key {
                    key: PlatformKey::KeyD,
                    down: true,
                },
            ),
            (
                0.005,
                PlatformEvent::Key {
                    key: PlatformKey::ArrowRight,
                    down: true,
                },
            ),
            // Same-tick Space press+release during tick 2 ([2/60, 3/60)).
            (
                2.2 / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: true,
                },
            ),
            (
                2.7 / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: false,
                },
            ),
            (
                5.0 / 60.0,
                PlatformEvent::MouseButton {
                    button: PlatformMouseButton::Left,
                    down: true,
                },
            ),
            (
                8.5 / 60.0,
                PlatformEvent::MouseMove {
                    pos: (640.0, 360.0),
                    delta: (12.0, -4.0),
                },
            ),
            (12.25 / 60.0, PlatformEvent::Wheel { dx: 0.0, dy: 1.5 }),
            (
                18.0 / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::Escape,
                    down: true,
                },
            ),
            (
                25.0 / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::KeyW,
                    down: true,
                },
            ),
            // Focus loss mid-run clears KeyD, KeyW, ArrowRight, Mouse0, Escape.
            (36.0 / 60.0, PlatformEvent::Focused(false)),
            (42.0 / 60.0, PlatformEvent::Focused(true)),
            (
                45.0 / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::KeyA,
                    down: true,
                },
            ),
            (
                55.0 / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::KeyA,
                    down: false,
                },
            ),
        ]
    };

    let mut baseline: Option<(String, String, PlayerState)> = None;
    for display_hz in [30u32, 60, 120, 144] {
        let mut session = LiveSession::new(new_sim(&app, 42), build_test_bindings(), &cfg).unwrap();
        let mut pending = timeline();
        let frame_dt = 1.0 / f64::from(display_hz);
        let mut total_ticks = 0u32;
        for _ in 0..display_hz {
            total_ticks += session
                .step_with_timed_events(frame_dt, &mut pending)
                .unwrap();
        }
        assert_eq!(
            total_ticks, 60,
            "1.0s at {display_hz} Hz display must execute exactly 60 fixed sim ticks"
        );
        assert!(
            pending.is_empty(),
            "all timed events must have been drained at {display_hz} Hz"
        );

        let hash = session.sim().hash().unwrap();
        let record = session.record();
        let record_json = serde_json::to_string(&record).unwrap();
        let parsed = InputRecord::parse(&record_json).unwrap();
        let replayed = Sim::replay(&app, &parsed, Vec::new(), 60).unwrap();
        assert_eq!(
            replayed.hash().unwrap(),
            hash,
            "Sim::replay diverged for {display_hz} Hz live capture"
        );

        let state = read_state(session.sim());
        assert!(state.x != 0.0 && state.y > 0.0 && state.yaw > 0.0);
        assert_eq!(state.jump_edges, 1);
        assert_eq!(state.jump_held_ticks, 0);
        assert_eq!(state.pause_count, 1);
        assert_eq!(state.zoom, 1.5);
        assert_eq!(state.cursor_x, 0.5);

        match &baseline {
            None => baseline = Some((hash, record_json, state)),
            Some((base_hash, base_json, base_state)) => {
                assert_eq!(
                    hash, *base_hash,
                    "sim hash differed between 30 Hz and {display_hz} Hz"
                );
                assert_eq!(
                    record_json, *base_json,
                    "InputRecord JSON differed between 30 Hz and {display_hz} Hz"
                );
                assert_eq!(state, *base_state);
            }
        }
    }
}

#[test]
fn irregular_live_frames_and_stall_replay_bit_exact() {
    let app = build_test_app();
    let cfg = PlatformConfig::default();
    let mut session = LiveSession::new(new_sim(&app, 99), build_test_bindings(), &cfg).unwrap();

    session
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::KeyW,
            down: true,
        })
        .unwrap();
    let mut ticks = 0u64;
    for dt in [0.004, 0.019, 0.031, 5.0, 0.008, 0.022] {
        ticks += u64::from(session.step_frame(dt).unwrap());
    }
    assert!(ticks >= 8);
    let record = session.record();
    let replayed = Sim::replay(&app, &record, Vec::new(), ticks).unwrap();
    assert_eq!(replayed.hash().unwrap(), session.sim().hash().unwrap());
    assert_eq!(read_state(&replayed), read_state(session.sim()));

    // Negative and non-finite timed-event timestamps must fail atomically before stepping.
    let tick_before = session.sim().tick();
    let acc_before = session.clock().accumulator_s();
    for bad_t in [-0.01, f64::NAN, f64::INFINITY] {
        let mut bad = vec![(
            bad_t,
            PlatformEvent::Key {
                key: PlatformKey::Space,
                down: true,
            },
        )];
        let err = session
            .step_with_timed_events(1.0 / 60.0, &mut bad)
            .unwrap_err();
        assert_eq!(err.code, "E-PATH");
        assert_eq!(session.sim().tick(), tick_before);
        assert_eq!(session.clock().accumulator_s(), acc_before);
    }
}
