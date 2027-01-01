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
fn issue_340_host_staged_pending_input_cancels_on_focus_loss_and_replays_bit_exact() {
    reflect! {
        struct PendingSeen {
            held: f32,
            presses: u32,
            releases: u32,
            extra_presses: u32,
            dx: f32,
        }
    }

    fn sample_pending(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let value = PendingSeen {
            held: ctx.action("use_item"),
            presses: ctx.pressed("use_item"),
            releases: ctx.released("use_item"),
            extra_presses: ctx.pressed("extra"),
            dx: ctx.action("look"),
        };
        *ctx.res_mut::<PendingSeen>()? = value;
        Ok(())
    }

    let mut app = App::new();
    app.tick_hz = 30;
    app.resource(PendingSeen::default())
        .action("use_item", "Use")
        .action("extra", "Extra")
        .action_delta("look", "Look");
    app.system("case::sample_pending", sample_pending)
        .writes::<PendingSeen>();
    app.schedule("[[tick]]\nname = \"case::sample_pending\"")
        .unwrap();

    let parse_bindings = || {
        Bindings::parse(
            "[action.use_item]\nkeys=[\"Mouse0\"]\n[action.extra]\nkeys=[\"KeyW\"]\n[action.look]\nmouse=\"dx\"",
        )
        .unwrap()
    };
    let make_session = || {
        LiveSession::new(
            app.build(&Config::default()).unwrap(),
            parse_bindings(),
            &PlatformConfig::default(),
        )
        .unwrap()
    };
    let seen = |sim: &Sim| sim.world.resource::<PendingSeen>().clone();

    // Helper implementing the documented 3-step host staging pattern:
    // - Lifecycle events route immediately; Focused(false) also drops uncommitted gameplay events.
    // - Gameplay input events only stage while session.focused() is true, stamped at the upcoming
    //   tick's exact fixed-time start `sim.tick() * fixed_dt_s`.
    let route_staged = |session: &mut LiveSession,
                        pending: &mut Vec<(f64, PlatformEvent)>,
                        event: PlatformEvent| {
        match event {
            PlatformEvent::Focused(false) => {
                pending.clear();
                session.handle_event(PlatformEvent::Focused(false)).unwrap();
            }
            PlatformEvent::Focused(true)
            | PlatformEvent::Resized { .. }
            | PlatformEvent::Occluded(_)
            | PlatformEvent::CloseRequested => {
                session.handle_event(event).unwrap();
            }
            PlatformEvent::Key { .. }
            | PlatformEvent::MouseButton { .. }
            | PlatformEvent::MouseMove { .. }
            | PlatformEvent::Wheel { .. } => {
                if session.focused() {
                    let t = session.sim().tick() as f64 * session.clock().fixed_dt_s();
                    pending.push((t, event));
                }
            }
        }
    };

    // 1. Default immediate API control: Focused(false) releases held levels without retracting
    //    already-written rising edges or mouse deltas from an earlier handle_event before the tick.
    {
        let mut live = make_session();
        live.handle_event(PlatformEvent::MouseButton {
            button: PlatformMouseButton::Left,
            down: true,
        })
        .unwrap();
        live.handle_event(PlatformEvent::MouseMove {
            pos: (80.0, 40.0),
            delta: (7.0, 0.0),
        })
        .unwrap();
        assert_eq!(live.step_frame(1.0 / 120.0).unwrap(), 0);
        live.handle_event(PlatformEvent::Focused(false)).unwrap();
        live.handle_event(PlatformEvent::Focused(true)).unwrap();
        assert_eq!(live.step_frame(1.0 / 30.0).unwrap(), 1);
        let p = seen(live.sim());
        assert_eq!(
            (p.held, p.presses, p.releases, p.extra_presses, p.dx),
            (0.0, 1, 1, 0, 7.0),
            "immediate handle_event preserves already-written edge + delta across focus loss"
        );
        let replayed = Sim::replay(&app, &live.record(), Vec::new(), 1).unwrap();
        assert_eq!(replayed.hash().unwrap(), live.sim().hash().unwrap());
        assert_eq!(seen(&replayed), p);
    }

    // 2. Host-staged uninterrupted complete tap + look delta across a zero-step redraw:
    //    keeps pending intact on 0-tick redraws, delivers (0, 1, 1, 7) on tick 0, and replays exact.
    {
        let mut live = make_session();
        let mut pending = Vec::new();
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseButton {
                button: PlatformMouseButton::Left,
                down: true,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseButton {
                button: PlatformMouseButton::Left,
                down: false,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseMove {
                pos: (80.0, 40.0),
                delta: (7.0, 0.0),
            },
        );
        assert_eq!(
            live.step_with_timed_events(1.0 / 120.0, &mut pending)
                .unwrap(),
            0
        );
        assert_eq!(
            pending.len(),
            3,
            "zero-step redraw must keep staged gameplay events intact"
        );
        assert_eq!(
            live.step_with_timed_events(1.0 / 30.0, &mut pending)
                .unwrap(),
            1
        );
        assert!(pending.is_empty());
        let p = seen(live.sim());
        assert_eq!(
            (p.held, p.presses, p.releases, p.extra_presses, p.dx),
            (0.0, 1, 1, 0, 7.0)
        );
        let replayed = Sim::replay(&app, &live.record(), Vec::new(), 1).unwrap();
        assert_eq!(replayed.hash().unwrap(), live.sim().hash().unwrap());
        assert_eq!(seen(&replayed), p);
    }

    // 3. Host-staged complete tap + look delta cancelled on focus loss before the first tick,
    //    plus stray events arriving while unfocused must not leak when focus returns before tick 0.
    {
        let mut live = make_session();
        let mut pending = Vec::new();
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseButton {
                button: PlatformMouseButton::Left,
                down: true,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseButton {
                button: PlatformMouseButton::Left,
                down: false,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseMove {
                pos: (80.0, 40.0),
                delta: (7.0, 0.0),
            },
        );
        assert_eq!(
            live.step_with_timed_events(1.0 / 120.0, &mut pending)
                .unwrap(),
            0
        );
        assert_eq!(pending.len(), 3);

        // Interruption: clear uncommitted gameplay events and release focus immediately.
        route_staged(&mut live, &mut pending, PlatformEvent::Focused(false));
        assert!(pending.is_empty());
        assert!(!live.focused());

        // Stray inputs while unfocused are dropped at staging time so they cannot leak on refocus.
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::Key {
                key: PlatformKey::KeyW,
                down: true,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseMove {
                pos: (90.0, 40.0),
                delta: (11.0, 0.0),
            },
        );
        assert!(pending.is_empty());

        route_staged(&mut live, &mut pending, PlatformEvent::Focused(true));
        assert!(live.focused());
        assert_eq!(
            live.step_with_timed_events(1.0 / 30.0, &mut pending)
                .unwrap(),
            1
        );
        let p = seen(live.sim());
        assert_eq!(
            (p.held, p.presses, p.releases, p.extra_presses, p.dx),
            (0.0, 0, 0, 0, 0.0),
            "cancelled pre-tick tap and look delta must produce zero edges and zero delta"
        );
        let record = live.record();
        assert!(
            record.entries.is_empty(),
            "cancelled pre-tick input must leave InputRecord completely empty"
        );
        let replayed = Sim::replay(&app, &record, Vec::new(), 1).unwrap();
        assert_eq!(replayed.hash().unwrap(), live.sim().hash().unwrap());
        assert_eq!(seen(&replayed), p);
    }

    // 4. Previously held control from committed tick 0 still releases cleanly on focus loss,
    //    while uncommitted tick-1 press/delta are cancelled and committed tick-0 history is kept;
    //    also exercises `step_with_timed_events_until`.
    {
        let mut live = make_session();
        let mut pending = Vec::new();
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseButton {
                button: PlatformMouseButton::Left,
                down: true,
            },
        );
        assert_eq!(
            live.step_with_timed_events_until(1.0 / 30.0, &mut pending, |_| {
                std::ops::ControlFlow::Continue(())
            })
            .unwrap(),
            1
        );
        let tick0 = seen(live.sim());
        assert_eq!(
            (
                tick0.held,
                tick0.presses,
                tick0.releases,
                tick0.extra_presses,
                tick0.dx
            ),
            (1.0, 1, 0, 0, 0.0)
        );
        let tick0_hash = live.sim().hash().unwrap();

        // Zero-step frame before tick 1: stage extra press + look delta, then lose focus.
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::Key {
                key: PlatformKey::KeyW,
                down: true,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseMove {
                pos: (80.0, 40.0),
                delta: (7.0, 0.0),
            },
        );
        assert_eq!(
            live.step_with_timed_events_until(1.0 / 120.0, &mut pending, |_| {
                std::ops::ControlFlow::Continue(())
            })
            .unwrap(),
            0
        );
        assert_eq!(pending.len(), 2);

        route_staged(&mut live, &mut pending, PlatformEvent::Focused(false));
        assert!(pending.is_empty());
        route_staged(&mut live, &mut pending, PlatformEvent::Focused(true));

        // Step tick 1 with an early-stop break after tick 1; committed tick 0 must stay intact,
        // previously held Mouse0 must release (0/0/1), and cancelled KeyW/delta must be 0.
        assert_eq!(
            live.step_with_timed_events_until(2.0 / 30.0, &mut pending, |sim| {
                if sim.tick() >= 2 {
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            })
            .unwrap(),
            1
        );
        assert_eq!(live.sim().tick(), 2);
        let tick1 = seen(live.sim());
        assert_eq!(
            (
                tick1.held,
                tick1.presses,
                tick1.releases,
                tick1.extra_presses,
                tick1.dx
            ),
            (0.0, 0, 1, 0, 0.0),
            "previously held button must release while uncommitted press/delta vanish"
        );
        let record = live.record();
        let replayed_t1 = Sim::replay(&app, &record, Vec::new(), 1).unwrap();
        assert_eq!(replayed_t1.hash().unwrap(), tick0_hash);
        assert_eq!(seen(&replayed_t1), tick0);
        let replayed_t2 = Sim::replay(&app, &record, Vec::new(), 2).unwrap();
        assert_eq!(replayed_t2.hash().unwrap(), live.sim().hash().unwrap());
        assert_eq!(seen(&replayed_t2), tick1);
    }

    // 5. In-game modal open while the OS window stays focused: clear uncommitted gameplay input,
    //    release previously held controls via Focused(false)+Focused(true) while focused() stays
    //    true, suppress gameplay staging while the modal owns input, then accept post-modal input.
    {
        let mut live = make_session();
        let mut pending = Vec::new();
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseButton {
                button: PlatformMouseButton::Left,
                down: true,
            },
        );
        assert_eq!(
            live.step_with_timed_events(1.0 / 30.0, &mut pending)
                .unwrap(),
            1
        );
        let tick0 = seen(live.sim());
        assert_eq!(
            (
                tick0.held,
                tick0.presses,
                tick0.releases,
                tick0.extra_presses,
                tick0.dx
            ),
            (1.0, 1, 0, 0, 0.0)
        );
        let tick0_hash = live.sim().hash().unwrap();

        // Sub-tick press + look delta right before the modal opens on a zero-step frame.
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::Key {
                key: PlatformKey::KeyW,
                down: true,
            },
        );
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::MouseMove {
                pos: (80.0, 40.0),
                delta: (7.0, 0.0),
            },
        );
        assert_eq!(
            live.step_with_timed_events(1.0 / 120.0, &mut pending)
                .unwrap(),
            0
        );
        assert_eq!(pending.len(), 2);

        // Modal opens without OS focus loss: drop uncommitted gameplay input and release held
        // controls without leaving `live.focused()` wedged `false`.
        pending.clear();
        if live.focused() {
            live.handle_event(PlatformEvent::Focused(false)).unwrap();
            live.handle_event(PlatformEvent::Focused(true)).unwrap();
        }
        assert!(
            live.focused(),
            "in-game modal release must preserve focused()"
        );

        // Tick 1 executes while modal is open: held Mouse0 releases, cancelled KeyW/delta vanish.
        assert_eq!(
            live.step_with_timed_events(1.0 / 30.0, &mut pending)
                .unwrap(),
            1
        );
        let tick1 = seen(live.sim());
        assert_eq!(
            (
                tick1.held,
                tick1.presses,
                tick1.releases,
                tick1.extra_presses,
                tick1.dx
            ),
            (0.0, 0, 1, 0, 0.0)
        );

        // Modal closes (no OS Focused(true) ever arrives): gameplay input must still stage and run.
        route_staged(
            &mut live,
            &mut pending,
            PlatformEvent::Key {
                key: PlatformKey::KeyW,
                down: true,
            },
        );
        assert_eq!(
            live.step_with_timed_events(1.0 / 30.0, &mut pending)
                .unwrap(),
            1
        );
        let tick2 = seen(live.sim());
        assert_eq!(
            (
                tick2.held,
                tick2.presses,
                tick2.releases,
                tick2.extra_presses,
                tick2.dx
            ),
            (0.0, 0, 0, 1, 0.0)
        );

        let record = live.record();
        let replayed_t1 = Sim::replay(&app, &record, Vec::new(), 1).unwrap();
        assert_eq!(replayed_t1.hash().unwrap(), tick0_hash);
        let replayed_t3 = Sim::replay(&app, &record, Vec::new(), 3).unwrap();
        assert_eq!(replayed_t3.hash().unwrap(), live.sim().hash().unwrap());
        assert_eq!(seen(&replayed_t3), tick2);
    }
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

#[test]
fn post_tick_observer_sees_every_committed_tick_once_across_six_display_rates() {
    // 7-second (420 fixed ticks at 60 Hz) timed sequence with 10 discrete 1-tick edge triggers
    // (Space taps) plus focus-loss and focus-restore transitions. Every display rate
    // (30 / 40 / 45 / 60 / 120 / 144 Hz) must observe ticks 1..=420 strictly once, detect all
    // 10 single-tick cut starts identically, and match the unobserved run bit-for-bit in
    // InputRecord, snapshot bytes, and Sim::hash.
    let app = build_test_app();
    let cfg = PlatformConfig::default();

    let timeline = || -> Vec<(f64, PlatformEvent)> {
        let mut events = vec![(
            0.25 / 60.0,
            PlatformEvent::Key {
                key: PlatformKey::KeyD,
                down: true,
            },
        )];
        // 10 discrete single-tick Space taps spread across 7 seconds (avoiding the focus-loss window 180..=210).
        let cut_ticks: [u32; 10] = [15, 42, 77, 111, 150, 225, 263, 305, 349, 398];
        for t in cut_ticks {
            let t_f = f64::from(t);
            events.push((
                (t_f + 0.1) / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: true,
                },
            ));
            events.push((
                (t_f + 0.4) / 60.0,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: false,
                },
            ));
        }
        // Focus loss & restore mid-sequence (clears held KeyD; ignores unfocused tap at tick 195).
        events.push((180.0 / 60.0, PlatformEvent::Focused(false)));
        events.push((
            195.1 / 60.0,
            PlatformEvent::Key {
                key: PlatformKey::Space,
                down: true,
            },
        ));
        events.push((
            195.4 / 60.0,
            PlatformEvent::Key {
                key: PlatformKey::Space,
                down: false,
            },
        ));
        events.push((210.0 / 60.0, PlatformEvent::Focused(true)));
        events.push((
            215.0 / 60.0,
            PlatformEvent::Key {
                key: PlatformKey::KeyW,
                down: true,
            },
        ));
        events
    };

    let expected_ticks: Vec<u64> = (1..=420).collect();
    let mut baseline: Option<(String, String, Vec<u8>, Vec<u64>)> = None;

    for display_hz in [30u32, 40, 45, 60, 120, 144] {
        // Observed run.
        let mut session =
            LiveSession::new(new_sim(&app, 189), build_test_bindings(), &cfg).unwrap();
        let mut pending = timeline();
        let frame_dt = 1.0 / f64::from(display_hz);
        let total_frames = display_hz * 7;

        let mut observed_ticks = Vec::with_capacity(420);
        let mut cut_start_ticks = Vec::new();
        let mut prev_edges = 0u32;

        let mut stepped = 0u32;
        for _ in 0..total_frames {
            stepped += session
                .step_with_timed_events_observing(frame_dt, &mut pending, |sim| {
                    observed_ticks.push(sim.tick());
                    let edges = read_state(sim).jump_edges;
                    if edges > prev_edges {
                        cut_start_ticks.push(sim.tick());
                        prev_edges = edges;
                    }
                })
                .unwrap();
        }
        assert_eq!(
            stepped, 420,
            "7.0s at {display_hz} Hz must execute exactly 420 fixed ticks"
        );
        assert!(
            pending.is_empty(),
            "all timed events drained at {display_hz} Hz"
        );
        assert_eq!(
            observed_ticks, expected_ticks,
            "{display_hz} Hz must observe ticks 1..=420 strictly once"
        );
        assert_eq!(
            cut_start_ticks,
            vec![16, 43, 78, 112, 151, 226, 264, 306, 350, 399],
            "{display_hz} Hz must observe exact 10 cut-start ticks (excluding unfocused tap at 196)"
        );
        let final_state = read_state(session.sim());
        // KeyD held ticks 0..180 (~3.0s) and released on Focused(false), KeyW held ticks 215..420 (~3.42s).
        assert!(
            (final_state.x - 3.0).abs() < 0.05 && (final_state.y - (205.0 / 60.0)).abs() < 0.05,
            "focus loss must release KeyD and focus restore must accept KeyW: {final_state:?}"
        );

        let hash_obs = session.sim().hash().unwrap();
        let record_obs = serde_json::to_string(&session.record()).unwrap();
        let snap_obs = session.sim().snapshot();

        // Matching unobserved run at the exact same display rate.
        let mut ref_session =
            LiveSession::new(new_sim(&app, 189), build_test_bindings(), &cfg).unwrap();
        let mut ref_pending = timeline();
        for _ in 0..total_frames {
            ref_session
                .step_with_timed_events(frame_dt, &mut ref_pending)
                .unwrap();
        }
        assert_eq!(ref_session.sim().hash().unwrap(), hash_obs);
        assert_eq!(
            serde_json::to_string(&ref_session.record()).unwrap(),
            record_obs
        );
        assert_eq!(ref_session.sim().snapshot(), snap_obs);

        match &baseline {
            None => baseline = Some((hash_obs, record_obs, snap_obs, cut_start_ticks)),
            Some((base_hash, base_rec, base_snap, base_cuts)) => {
                assert_eq!(hash_obs, *base_hash, "hash mismatch at {display_hz} Hz");
                assert_eq!(record_obs, *base_rec, "record mismatch at {display_hz} Hz");
                assert_eq!(snap_obs, *base_snap, "snapshot mismatch at {display_hz} Hz");
                assert_eq!(
                    cut_start_ticks, *base_cuts,
                    "observed cut-start ticks differed at {display_hz} Hz"
                );
            }
        }
    }
}

#[test]
fn post_tick_observer_skips_zero_step_clamped_time_and_failed_ticks() {
    // 1) Zero-step frames, extra draws, non-finite/negative dt, and clamped-away stall time
    //    must emit zero spurious callbacks in BOTH step_frame_observing and
    //    step_with_timed_events_observing.
    let app = build_test_app();
    let cfg = PlatformConfig {
        max_frame_dt_s: 0.1,
        max_substeps: 4,
        ..PlatformConfig::default()
    };
    let mut session = LiveSession::new(new_sim(&app, 77), build_test_bindings(), &cfg).unwrap();
    let mut seen = Vec::new();

    for dt in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.005] {
        assert_eq!(
            session
                .step_frame_observing(dt, |sim| seen.push(sim.tick()))
                .unwrap(),
            0
        );
    }
    assert!(
        seen.is_empty(),
        "zero-step/extra-draw deltas must emit nothing"
    );

    // 10.0s stall clamps to 0.1s (6 ticks) and caps at max_substeps=4, shedding the remaining 2 ticks.
    assert_eq!(
        session
            .step_frame_observing(10.0, |sim| seen.push(sim.tick()))
            .unwrap(),
        4
    );
    assert_eq!(seen, vec![1, 2, 3, 4]);
    // Shed remainder must not emit anything on a tiny follow-up frame.
    assert_eq!(
        session
            .step_frame_observing(0.001, |sim| seen.push(sim.tick()))
            .unwrap(),
        0
    );
    assert_eq!(seen, vec![1, 2, 3, 4]);

    // Repeat zero-step and clamped-stall checks on step_with_timed_events_observing.
    let mut timed_session =
        LiveSession::new(new_sim(&app, 78), build_test_bindings(), &cfg).unwrap();
    let mut timed_pending = Vec::new();
    let mut timed_seen = Vec::new();
    for dt in [0.0, -0.5, f64::NAN, f64::INFINITY, 0.005] {
        assert_eq!(
            timed_session
                .step_with_timed_events_observing(dt, &mut timed_pending, |sim| {
                    timed_seen.push(sim.tick());
                })
                .unwrap(),
            0
        );
    }
    assert!(timed_seen.is_empty());
    assert_eq!(
        timed_session
            .step_with_timed_events_observing(10.0, &mut timed_pending, |sim| {
                timed_seen.push(sim.tick());
            })
            .unwrap(),
        4
    );
    assert_eq!(timed_seen, vec![1, 2, 3, 4]);

    // 2) Failed tick must NEVER be reported as completed in either step path.
    fn fail_on_tick_3(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        if ctx.tick() == 2 {
            // Tick index 2 is advancing from tick 2 -> tick 3.
            return Err(Error::new("E-SYNTHETIC", "intentional failure on tick 3"));
        }
        Ok(())
    }
    let mut fail_app = App::new();
    fail_app.tick_hz = 60;
    fail_app.system("fail_third", fail_on_tick_3);
    fail_app
        .schedule("[[tick]]\nname = \"fail_third\"\n")
        .unwrap();

    // 2a) step_frame_observing: 4-tick catchup fails on tick 3 -> only ticks [1, 2] observed.
    let mut s_frame = LiveSession::new(
        fail_app.build(&Config::default()).unwrap(),
        Bindings::default(),
        &cfg,
    )
    .unwrap();
    let mut seen_frame = Vec::new();
    let err = s_frame
        .step_frame_observing(4.0 / 60.0, |sim| seen_frame.push(sim.tick()))
        .unwrap_err();
    assert_eq!(err.code, "E-SYNTHETIC");
    assert_eq!(seen_frame, vec![1, 2]);
    assert_eq!(s_frame.sim().tick(), 2);

    // 2b) step_with_timed_events_observing: same 4-tick catchup -> only ticks [1, 2] observed.
    let mut s_timed = LiveSession::new(
        fail_app.build(&Config::default()).unwrap(),
        Bindings::default(),
        &cfg,
    )
    .unwrap();
    let mut pending = vec![(0.5 / 60.0, PlatformEvent::Focused(true))];
    let mut seen_timed = Vec::new();
    let err = s_timed
        .step_with_timed_events_observing(4.0 / 60.0, &mut pending, |sim| {
            seen_timed.push(sim.tick());
        })
        .unwrap_err();
    assert_eq!(err.code, "E-SYNTHETIC");
    assert_eq!(seen_timed, vec![1, 2]);
    assert_eq!(s_timed.sim().tick(), 2);

    // 2c) Bad timed timestamp fails before advancing or calling observer.
    let mut bad_pending = vec![(-0.1, PlatformEvent::Focused(false))];
    let mut seen_bad = Vec::new();
    let err = session
        .step_with_timed_events_observing(1.0 / 60.0, &mut bad_pending, |sim| {
            seen_bad.push(sim.tick());
        })
        .unwrap_err();
    assert_eq!(err.code, "E-PATH");
    assert!(seen_bad.is_empty());

    // 2d) Mid-catchup handle_event failure (non-finite MouseMove on tick 2 of 4)
    //     reports only already-committed tick [1] and never the aborted tick.
    let mut s_ev_fail = LiveSession::new(new_sim(&app, 79), build_test_bindings(), &cfg).unwrap();
    let mut ev_pending = vec![(
        1.25 / 60.0,
        PlatformEvent::MouseMove {
            pos: (f32::NAN, 0.0),
            delta: (0.0, 0.0),
        },
    )];
    let mut seen_ev_fail = Vec::new();
    assert!(
        s_ev_fail
            .step_with_timed_events_observing(4.0 / 60.0, &mut ev_pending, |sim| {
                seen_ev_fail.push(sim.tick());
            })
            .is_err()
    );
    assert_eq!(seen_ev_fail, vec![1]);
    assert_eq!(s_ev_fail.sim().tick(), 1);

    // 2e) Bindings::advance failure (rate-based binding targeting unregistered action)
    //     never reports the failed tick.
    let bad_bindings = Bindings::parse(
        r#"
[action.nonexistent_delta]
positive = ["KeyD"]
rate = 1.0
"#,
    )
    .unwrap();
    let mut s_adv_fail = LiveSession::new(new_sim(&app, 80), bad_bindings, &cfg).unwrap();
    s_adv_fail
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::KeyD,
            down: true,
        })
        .unwrap();
    let mut seen_adv_fail = Vec::new();
    assert!(
        s_adv_fail
            .step_frame_observing(2.0 / 60.0, |sim| seen_adv_fail.push(sim.tick()))
            .is_err()
    );
    assert!(seen_adv_fail.is_empty());

    // 3) Paused committed ticks still fire on_tick once per tick while elapsed time stays frozen.
    let mut s_paused = LiveSession::new(new_sim(&app, 81), build_test_bindings(), &cfg).unwrap();
    s_paused.step_frame(1.0 / 60.0).unwrap();
    let elapsed_before_pause = s_paused.sim().try_elapsed().unwrap();
    s_paused
        .sim_mut()
        .world
        .try_resource_mut::<scrim_core::Time>()
        .unwrap()
        .paused = true;
    let mut paused_ticks = Vec::new();
    let mut paused_elapsed = Vec::new();
    assert_eq!(
        s_paused
            .step_frame_observing(3.0 / 60.0, |sim| {
                paused_ticks.push(sim.tick());
                paused_elapsed.push(sim.try_elapsed().unwrap());
            })
            .unwrap(),
        3
    );
    assert_eq!(paused_ticks, vec![2, 3, 4]);
    assert_eq!(
        paused_elapsed,
        vec![
            elapsed_before_pause,
            elapsed_before_pause,
            elapsed_before_pause
        ]
    );
}

#[test]
fn presentation_alpha_and_extract_context_cover_six_rates_same_tick_pause_and_drops() {
    use scrim_platform::ExtractContext;

    let app = build_test_app();
    let cfg = PlatformConfig::default();

    // 1) Initial startup frame (tick 0): alpha == 0.0, paused == false, time_dropped == false.
    let mut live = LiveSession::new(new_sim(&app, 193), build_test_bindings(), &cfg).unwrap();
    let ctx0: ExtractContext<'_> = live.extract_context(0);
    assert_eq!(ctx0.sim().tick(), 0);
    assert_eq!(ctx0.alpha(), 0.0);
    assert_eq!(ctx0.ticks_committed(), 0);
    assert!(!ctx0.paused());
    assert!(!ctx0.time_dropped());

    // 2) Same-tick zero-step redraws expose distinct presentation fractions while Sim::hash stays identical.
    assert_eq!(live.step_frame(1.0 / 60.0).unwrap(), 1);
    let hash_t1 = live.sim().hash().unwrap();
    let ctx_a = live.extract_context(1);
    assert_eq!(ctx_a.alpha(), 0.0);
    assert_eq!(ctx_a.ticks_committed(), 1);
    assert!(!ctx_a.time_dropped());

    assert_eq!(live.step_frame(1.0 / 120.0).unwrap(), 0);
    assert_eq!(live.sim().hash().unwrap(), hash_t1);
    let ctx_b = live.extract_context(0);
    assert!((ctx_b.alpha() - 0.5).abs() < 1e-12);
    assert_eq!(ctx_b.ticks_committed(), 0);
    assert!(!ctx_b.time_dropped());

    // 3) Stall clamp (1.0s > max_frame_dt_s = 0.1s -> 6 ticks) sets time_dropped == true,
    //    then clears on the next normal step.
    let stall_ticks = live.step_frame(1.0).unwrap();
    assert_eq!(stall_ticks, 6);
    let ctx_stall = live.extract_context(stall_ticks);
    assert!(ctx_stall.time_dropped());
    assert!((ctx_stall.alpha() - 0.5).abs() < 1e-12);

    let normal_ticks = live.step_frame(1.0 / 120.0).unwrap();
    assert!(!live.extract_context(normal_ticks).time_dropped());

    // 4) Anti-spiral shedding (max_substeps = 4, dt = 0.1s -> 4 ticks + shed) sets alpha == 0.0 & time_dropped == true.
    let shed_cfg = PlatformConfig {
        max_frame_dt_s: 0.1,
        max_substeps: 4,
        ..PlatformConfig::default()
    };
    let mut shed_live =
        LiveSession::new(new_sim(&app, 194), build_test_bindings(), &shed_cfg).unwrap();
    let shed_ticks = shed_live.step_frame(0.1).unwrap();
    assert_eq!(shed_ticks, 4);
    let ctx_shed = shed_live.extract_context(shed_ticks);
    assert_eq!(ctx_shed.alpha(), 0.0);
    assert!(ctx_shed.time_dropped());

    // 5) reset_accumulator() discards remainder (alpha == 0.0) and reports time_dropped == true
    //    both immediately and across a subsequent zero-dt redraw, clearing on the next normal redraw.
    assert_eq!(shed_live.step_frame(1.0 / 120.0).unwrap(), 0);
    assert!((shed_live.presentation_alpha() - 0.5).abs() < 1e-12);
    shed_live.clock_mut().reset_accumulator();
    assert_eq!(shed_live.clock().alpha(), 0.0);
    assert!(shed_live.clock().last_time_dropped());
    assert_eq!(shed_live.step_frame(0.0).unwrap(), 0);
    assert!(shed_live.extract_context(0).time_dropped());
    assert_eq!(shed_live.step_frame(0.0).unwrap(), 0);
    assert!(!shed_live.extract_context(0).time_dropped());

    // 5b) Non-finite and non-positive deltas return 0 ticks, keep alpha finite/+0.0/<=1.0,
    //     and clear last_time_dropped when no reset is pending.
    assert_eq!(shed_live.step_frame(1.0).unwrap(), 4);
    assert!(shed_live.clock().last_time_dropped());
    for bad_dt in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5, -0.0, 0.0] {
        assert_eq!(shed_live.step_frame(bad_dt).unwrap(), 0);
        let a = shed_live.clock().alpha();
        assert!(a.is_finite() && (0.0..=1.0).contains(&a));
        assert_eq!(a.to_bits(), 0.0_f64.to_bits());
        assert!(!shed_live.clock().last_time_dropped());
    }

    // 6) Pause policy: Time::paused == true pins alpha to 1.0 and sets paused == true across
    //    both zero-step and tick-boundary redraws; unpausing restores smooth clock alpha cleanly.
    shed_live
        .sim_mut()
        .world
        .try_resource_mut::<scrim_core::Time>()
        .unwrap()
        .paused = true;
    assert_eq!(shed_live.step_frame(0.3 / 60.0).unwrap(), 0);
    let ctx_paused = shed_live.extract_context(0);
    assert!(ctx_paused.paused());
    assert_eq!(ctx_paused.alpha(), 1.0);
    assert!((shed_live.clock().alpha() - 0.3).abs() < 1e-12);
    // Stepping across a tick boundary while paused keeps paused == true and alpha == 1.0.
    let paused_boundary_ticks = shed_live.step_frame(1.2 / 60.0).unwrap();
    assert_eq!(paused_boundary_ticks, 1);
    let ctx_paused_boundary = shed_live.extract_context(paused_boundary_ticks);
    assert!(ctx_paused_boundary.paused());
    assert_eq!(ctx_paused_boundary.alpha(), 1.0);
    assert!((shed_live.clock().alpha() - 0.5).abs() < 1e-12);
    shed_live
        .sim_mut()
        .world
        .try_resource_mut::<scrim_core::Time>()
        .unwrap()
        .paused = false;
    let ctx_resumed = shed_live.extract_context(0);
    assert!(!ctx_resumed.paused());
    assert!((ctx_resumed.alpha() - 0.5).abs() < 1e-12);

    // 7) Smooth presentation time across all 6 rates [40, 42, 45, 60, 120, 144] Hz,
    //    including previous/current pose interpolation + discontinuity snapping and
    //    bit-exact tick/InputRecord/Sim::hash parity vs context-disabled baseline.
    for hz in [40u32, 42, 45, 60, 120, 144] {
        let mut with_ctx =
            LiveSession::new(new_sim(&app, 77), build_test_bindings(), &cfg).unwrap();
        let mut baseline =
            LiveSession::new(new_sim(&app, 77), build_test_bindings(), &cfg).unwrap();
        assert_eq!(with_ctx.step_frame(1.0 / 60.0).unwrap(), 1);
        assert_eq!(baseline.step_frame(1.0 / 60.0).unwrap(), 1);

        let mut prev_pos = 0.0_f64;
        let mut curr_pos = 6.0 / 60.0; // 6 m/s motion at tick 1
        let mut last_present_t = 0.0_f64;
        let mut counts = [0u32; 3];

        for _ in 0..hz {
            let dt = 1.0 / f64::from(hz);
            let ticks = with_ctx
                .step_frame_observing(dt, |sim| {
                    prev_pos = curr_pos;
                    curr_pos = (sim.tick() as f64) * (6.0 / 60.0);
                })
                .unwrap();
            let base_ticks = baseline.step_frame(dt).unwrap();
            assert_eq!(ticks, base_ticks);
            counts[ticks as usize] += 1;

            let ctx = with_ctx.extract_context(ticks);
            assert!(!ctx.time_dropped());
            assert!(!ctx.paused());
            assert!((0.0..=1.0).contains(&ctx.alpha()));

            // Presentation time advances uniformly by 60 / hz ticks per draw.
            let present_t = (ctx.sim().tick() - 1) as f64 + ctx.alpha();
            let expected_step = 60.0 / f64::from(hz);
            assert!(
                (present_t - last_present_t - expected_step).abs() < 1e-8,
                "{hz} Hz non-uniform present step: got {}, expected {expected_step}",
                present_t - last_present_t
            );
            last_present_t = present_t;

            // At 6 m/s on 40 Hz, previous/current blending produces exact 15 cm per draw.
            let blended = prev_pos + (curr_pos - prev_pos) * ctx.alpha();
            let expected_pos = present_t * (6.0 / 60.0);
            assert!(
                (blended - expected_pos).abs() < 1e-8,
                "{hz} Hz pose blend mismatch: {blended} vs {expected_pos}"
            );
        }

        assert_eq!(with_ctx.sim().tick(), 61);
        assert_eq!(counts[0], hz.saturating_sub(60));
        assert_eq!(counts[2], 60u32.saturating_sub(hz));
        assert_eq!(
            with_ctx.sim().hash().unwrap(),
            baseline.sim().hash().unwrap(),
            "{hz} Hz hash diverged"
        );
        assert_eq!(
            with_ctx.record(),
            baseline.record(),
            "{hz} Hz InputRecord diverged"
        );
    }
}

#[test]
fn issue_319_early_stop_matches_across_schedules_drops_remainder_and_preserves_pending_events() {
    use std::ops::ControlFlow;

    // 1) Exact #319 display-free 30 Hz empty-sim repro (`1/30 s` vs `100 ms`):
    //    both schedules stop on tick 4 with identical observed ticks `[1, 2, 3, 4]` and
    //    identical final hash (`f71dd114c61a2f00`), while only the 100 ms catch-up frame
    //    reports `time_dropped() == true` for the 2 discarded unexecuted ticks.
    let mut empty_app = App::new();
    empty_app.tick_hz = 30;
    let empty_cfg = PlatformConfig::default();
    let mut empty_hashes = Vec::new();
    for (dt, expect_drop) in [(1.0 / 30.0, false), (0.100, true)] {
        let mut live = LiveSession::new(
            empty_app.build(&Config::default()).unwrap(),
            Bindings::default(),
            &empty_cfg,
        )
        .unwrap();
        let mut observed = Vec::new();
        let mut last_committed = 0u32;
        while live.sim().tick() < 4 {
            last_committed = live
                .step_frame_until(dt, |s| {
                    observed.push(s.tick());
                    if s.tick() == 4 {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
                .unwrap();
        }
        assert_eq!(observed, vec![1, 2, 3, 4]);
        assert_eq!(live.sim().tick(), 4);
        assert_eq!(last_committed, 1);
        assert_eq!(live.clock().accumulator_s().to_bits(), 0.0_f64.to_bits());
        assert_eq!(live.clock().alpha(), 0.0);
        let ctx = live.extract_context(last_committed);
        assert_eq!(ctx.ticks_committed(), 1);
        assert_eq!(ctx.alpha(), 0.0);
        assert_eq!(ctx.time_dropped(), expect_drop);
        let h = live.sim().hash().unwrap();
        assert_eq!(h, "f71dd114c61a2f00");
        empty_hashes.push(h);
    }
    assert_eq!(empty_hashes[0], empty_hashes[1]);

    // 2) Held key (`KeyD` + rate-integrated `ArrowRight`) AND a timed event scheduled at tick 5
    //    (`4.25 / 30.0`, plus a boundary event at exact `4.0 / 30.0`):
    //    stop at tick 4 under BOTH `1/30 s` and `100 ms` schedules, prove identical tick,
    //    InputRecord, Sim::hash, PlayerState, and queued tick-5 pending events at the stop,
    //    then resume and prove bit-exact parity + lossless Sim::replay parity at tick 7.
    let mut app30 = build_test_app();
    app30.tick_hz = 30;
    let cfg = PlatformConfig::default();

    let run_stop_and_resume = |dt: f64, expect_drop_at_stop: bool| {
        let mut live = LiveSession::new(new_sim(&app30, 319), build_test_bindings(), &cfg).unwrap();
        let mut pending = vec![
            (
                0.0,
                PlatformEvent::Key {
                    key: PlatformKey::KeyD,
                    down: true,
                },
            ),
            (
                0.0,
                PlatformEvent::Key {
                    key: PlatformKey::ArrowRight,
                    down: true,
                },
            ),
            // Exact tick-5 start boundary `[4/30, 5/30)` and mid-tick-5 event:
            // both must stay queued when stopping at tick 4 and fire on tick 5 upon resume.
            (
                4.0 / 30.0,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: true,
                },
            ),
            (
                4.25 / 30.0,
                PlatformEvent::Key {
                    key: PlatformKey::Escape,
                    down: true,
                },
            ),
            (
                5.5 / 30.0,
                PlatformEvent::Key {
                    key: PlatformKey::KeyD,
                    down: false,
                },
            ),
        ];

        let mut observed_before = Vec::new();
        let mut stop_committed = 0u32;
        while live.sim().tick() < 4 {
            stop_committed = live
                .step_with_timed_events_until(dt, &mut pending, |s| {
                    observed_before.push(s.tick());
                    if s.tick() == 4 {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
                .unwrap();
        }

        assert_eq!(observed_before, vec![1, 2, 3, 4]);
        assert_eq!(stop_committed, 1);
        assert_eq!(live.sim().tick(), 4);
        assert_eq!(live.clock().accumulator_s(), 0.0);
        assert_eq!(live.clock().alpha(), 0.0);
        let ctx_stop = live.extract_context(stop_committed);
        assert_eq!(ctx_stop.time_dropped(), expect_drop_at_stop);
        assert_eq!(ctx_stop.alpha(), 0.0);
        // All three tick-5/6 events must still be queued in `pending` untouched.
        assert_eq!(pending.len(), 3);
        let state_at_stop = read_state(live.sim());
        assert_eq!(state_at_stop.jump_edges, 0);
        assert_eq!(state_at_stop.pause_count, 0);
        assert!(state_at_stop.x > 0.0 && state_at_stop.yaw > 0.0);
        let record_at_stop = live.record();
        let hash_at_stop = live.sim().hash().unwrap();
        let pending_at_stop = pending.clone();

        // Resume from tick 4 to tick 7 (3 more ticks: 3×(1/30 s) or 1×(100 ms)).
        let mut observed_after = Vec::new();
        while live.sim().tick() < 7 {
            let committed = live
                .step_with_timed_events_until(dt, &mut pending, |s| {
                    observed_after.push(s.tick());
                    ControlFlow::Continue(())
                })
                .unwrap();
            assert!(committed > 0);
            // Next frame after resume must NOT inherit a sticky `time_dropped` from the stop.
            assert!(
                !live.extract_context(committed).time_dropped(),
                "resumed frame (dt={dt}) must not inherit stale time_dropped from prior early stop"
            );
        }
        assert_eq!(observed_after, vec![5, 6, 7]);
        assert!(pending.is_empty());
        let state_at_end = read_state(live.sim());
        assert_eq!(state_at_end.jump_edges, 1);
        assert_eq!(
            state_at_end.jump_held_ticks, 3,
            "Space at 4.0/30.0 must fire on tick 5 and stay held across ticks 5, 6, 7"
        );
        assert!(
            (state_at_end.x - (5.0_f32 / 30.0)).abs() < 1e-6,
            "KeyD held for ticks 1..=5 and released at 5.5/30.0 (tick 6) must integrate 5/30, got {}",
            state_at_end.x
        );
        assert_eq!(state_at_end.pause_count, 1);
        let record_at_end = live.record();
        let hash_at_end = live.sim().hash().unwrap();
        let replayed = Sim::replay(&app30, &record_at_end, Vec::new(), 7).unwrap();
        assert_eq!(replayed.hash().unwrap(), hash_at_end);
        assert_eq!(read_state(&replayed), state_at_end);

        (
            state_at_stop,
            record_at_stop,
            hash_at_stop,
            pending_at_stop,
            state_at_end,
            record_at_end,
            hash_at_end,
        )
    };

    let run_30 = run_stop_and_resume(1.0 / 30.0, false);
    let run_100 = run_stop_and_resume(0.100, true);
    assert_eq!(run_30.0, run_100.0, "PlayerState at stop must match");
    assert_eq!(run_30.1, run_100.1, "InputRecord at stop must match");
    assert_eq!(run_30.2, run_100.2, "Sim::hash at stop must match");
    assert_eq!(
        run_30.3, run_100.3,
        "queued pending events at stop must match"
    );
    assert_eq!(run_30.4, run_100.4, "PlayerState after resume must match");
    assert_eq!(run_30.5, run_100.5, "InputRecord after resume must match");
    assert_eq!(run_30.6, run_100.6, "Sim::hash after resume must match");

    // 3) Fractional accumulator drop (`dt = 0.050 s` at 30 Hz = 1.5 ticks -> 1 committed tick +
    //    0.5-tick fractional remainder): breaking on that single committed tick drops the
    //    fractional remainder (`accumulator_s == 0.0`, `alpha == 0.0`, `time_dropped == true`)
    //    and clears cleanly on the following frame.
    let mut frac = LiveSession::new(new_sim(&app30, 320), build_test_bindings(), &cfg).unwrap();
    let frac_ticks = frac
        .step_frame_until(0.050, |_| ControlFlow::Break(()))
        .unwrap();
    assert_eq!(frac_ticks, 1);
    assert_eq!(frac.sim().tick(), 1);
    assert_eq!(frac.clock().accumulator_s(), 0.0);
    assert_eq!(frac.clock().alpha(), 0.0);
    assert!(frac.clock().last_time_dropped());
    let ctx_frac = frac.extract_context(frac_ticks);
    assert_eq!(ctx_frac.alpha(), 0.0);
    assert!(ctx_frac.time_dropped());
    // Tiny follow-up `0.020 s < 1/30 s` must NOT fire an extra tick from the discarded 0.5-tick remainder.
    assert_eq!(
        frac.step_frame_until(0.020, |_| ControlFlow::Break(()))
            .unwrap(),
        0
    );
    assert_eq!(frac.sim().tick(), 1);
    assert!(!frac.extract_context(0).time_dropped());
    assert!((frac.clock().alpha() - 0.6).abs() < 1e-12);

    // 3b) Breaking on the final due tick of an exact multi-tick frame (`dt = 0.100 s` at 30 Hz =
    //     3 ticks, leaving only `2^-56 ≈ 1.4e-17 s` IEEE-754 iterative-subtraction dust
    //     `<= fixed_dt_s * 1e-9`) zeroes `accumulator_s` without falsely raising `time_dropped()`.
    let mut exact_end =
        LiveSession::new(new_sim(&app30, 321), build_test_bindings(), &cfg).unwrap();
    let exact_ticks = exact_end
        .step_frame_until(0.100, |s| {
            if s.tick() == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(exact_ticks, 3);
    assert_eq!(exact_end.clock().accumulator_s(), 0.0);
    assert!(!exact_end.clock().last_time_dropped());
    assert!(!exact_end.extract_context(exact_ticks).time_dropped());

    // 4) Zero-step frames (non-positive, non-finite, and sub-tick deltas) emit zero callbacks,
    //    return `Ok(0)`, and preserve the fractional accumulator untouched.
    let mut zero_sess =
        LiveSession::new(new_sim(&app30, 322), build_test_bindings(), &cfg).unwrap();
    let mut zero_calls = 0u32;
    let mut zero_pending = vec![(0.0, PlatformEvent::Focused(true))];
    assert_eq!(
        zero_sess
            .step_frame_until(0.010, |_| {
                zero_calls += 1;
                ControlFlow::Break(())
            })
            .unwrap(),
        0
    );
    let acc_before = zero_sess.clock().accumulator_s();
    assert!((acc_before - 0.010).abs() < 1e-12);
    for dt in [
        0.0,
        -0.0,
        -0.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.005,
    ] {
        assert_eq!(
            zero_sess
                .step_with_timed_events_until(dt, &mut zero_pending, |_| {
                    zero_calls += 1;
                    ControlFlow::Break(())
                })
                .unwrap(),
            0
        );
    }
    assert_eq!(zero_calls, 0);
    assert_eq!(zero_sess.sim().tick(), 0);
    assert_eq!(zero_pending.len(), 1);
    assert!((zero_sess.clock().accumulator_s() - 0.015).abs() < 1e-12);

    // 5) Stall at `max_substeps` limit (`max_frame_dt_s = 0.200`, `max_substeps = 4` at 30 Hz ->
    //    6 ticks clamped/shed to 4): breaking early on tick 2 AND breaking right on tick 4 both
    //    preserve `time_dropped() == true`, `alpha() == 0.0`, and leave later timed events queued.
    let stall_cfg = PlatformConfig {
        max_frame_dt_s: 0.200,
        max_substeps: 4,
        ..PlatformConfig::default()
    };
    let ev_space = (
        2.5 / 30.0,
        PlatformEvent::Key {
            key: PlatformKey::Space,
            down: true,
        },
    );
    let ev_escape = (
        4.5 / 30.0,
        PlatformEvent::Key {
            key: PlatformKey::Escape,
            down: true,
        },
    );
    for break_at in [2u64, 4u64] {
        let mut stall =
            LiveSession::new(new_sim(&app30, 323), build_test_bindings(), &stall_cfg).unwrap();
        let mut stall_pending = vec![ev_space.clone(), ev_escape.clone()];
        let mut stall_seen = Vec::new();
        let committed = stall
            .step_with_timed_events_until(10.0, &mut stall_pending, |s| {
                stall_seen.push(s.tick());
                if s.tick() == break_at {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(committed, break_at as u32);
        assert_eq!(stall_seen, (1..=break_at).collect::<Vec<_>>());
        assert_eq!(stall.clock().accumulator_s(), 0.0);
        assert_eq!(stall.clock().alpha(), 0.0);
        assert!(stall.extract_context(committed).time_dropped());
        if break_at == 2 {
            assert_eq!(stall_pending, vec![ev_space.clone(), ev_escape.clone()]);
            assert_eq!(read_state(stall.sim()).jump_edges, 0);
        } else {
            assert_eq!(stall_pending, vec![ev_escape.clone()]);
            assert_eq!(read_state(stall.sim()).jump_edges, 1);
        }
        assert_eq!(read_state(stall.sim()).pause_count, 0);
        // Subsequent tiny frame must not run leftover shed ticks and must clear `time_dropped`.
        assert_eq!(
            stall
                .step_with_timed_events_until(0.001, &mut stall_pending, |_| {
                    ControlFlow::Continue(())
                })
                .unwrap(),
            0
        );
        assert!(!stall.extract_context(0).time_dropped());
    }

    // 6) Always-`Continue(())` agrees bit-identically with `step_frame_observing` and
    //    `step_with_timed_events_observing` (committed count, observed ticks, `FixedStepClock`,
    //    `InputRecord`, and `Sim::hash`).
    let mut a_obs = LiveSession::new(new_sim(&app30, 324), build_test_bindings(), &cfg).unwrap();
    let mut a_unt = LiveSession::new(new_sim(&app30, 324), build_test_bindings(), &cfg).unwrap();
    let mut b_obs = LiveSession::new(new_sim(&app30, 325), build_test_bindings(), &cfg).unwrap();
    let mut b_unt = LiveSession::new(new_sim(&app30, 325), build_test_bindings(), &cfg).unwrap();
    let mut b_pend_obs = vec![
        (
            0.0,
            PlatformEvent::Key {
                key: PlatformKey::KeyW,
                down: true,
            },
        ),
        (
            2.4 / 30.0,
            PlatformEvent::Key {
                key: PlatformKey::Space,
                down: true,
            },
        ),
    ];
    let mut b_pend_unt = b_pend_obs.clone();
    let mut obs_ticks = Vec::new();
    let mut unt_ticks = Vec::new();
    let mut b_obs_ticks = Vec::new();
    let mut b_unt_ticks = Vec::new();
    for dt in [0.020, 0.050, 0.100, 0.005, 0.045] {
        let c1 = a_obs
            .step_frame_observing(dt, |s| obs_ticks.push(s.tick()))
            .unwrap();
        let c2 = a_unt
            .step_frame_until(dt, |s| {
                unt_ticks.push(s.tick());
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(c1, c2);
        assert_eq!(a_obs.clock(), a_unt.clock());

        let t1 = b_obs
            .step_with_timed_events_observing(dt, &mut b_pend_obs, |s| {
                b_obs_ticks.push(s.tick());
            })
            .unwrap();
        let t2 = b_unt
            .step_with_timed_events_until(dt, &mut b_pend_unt, |s| {
                b_unt_ticks.push(s.tick());
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(t1, t2);
        assert_eq!(b_obs.clock(), b_unt.clock());
        assert_eq!(b_pend_obs, b_pend_unt);
    }
    assert_eq!(obs_ticks, unt_ticks);
    assert_eq!(b_obs_ticks, b_unt_ticks);
    assert_eq!(a_obs.sim().hash().unwrap(), a_unt.sim().hash().unwrap());
    assert_eq!(a_obs.record(), a_unt.record());
    assert_eq!(b_obs.sim().hash().unwrap(), b_unt.sim().hash().unwrap());
    assert_eq!(b_obs.record(), b_unt.record());

    // 7) Error handling directly on `*_until`: failed `Sim::step` (both frame and timed paths),
    //    `handle_event`, `Bindings::advance`, and invalid timed timestamps (`NaN`, `±inf`, `< 0`)
    //    never invoke `on_tick` for the failed tick and return `Err`.
    fn fail_tick_2(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        if ctx.tick() == 1 {
            return Err(Error::new("E-SYNTHETIC", "fail on tick 2"));
        }
        Ok(())
    }
    let mut err_app = App::new();
    err_app.tick_hz = 30;
    err_app.system("fail_2", fail_tick_2);
    err_app.schedule("[[tick]]\nname = \"fail_2\"\n").unwrap();

    // 7a) `step_frame_until` Sim::step failure.
    let mut err_sess = LiveSession::new(
        err_app.build(&Config::default()).unwrap(),
        Bindings::default(),
        &cfg,
    )
    .unwrap();
    let mut err_seen = Vec::new();
    let err = err_sess
        .step_frame_until(0.100, |s| {
            err_seen.push(s.tick());
            ControlFlow::Continue(())
        })
        .unwrap_err();
    assert_eq!(err.code, "E-SYNTHETIC");
    assert_eq!(err_seen, vec![1]);
    assert_eq!(err_sess.sim().tick(), 1);

    // 7b) `step_with_timed_events_until` Sim::step failure.
    let mut err_timed = LiveSession::new(
        err_app.build(&Config::default()).unwrap(),
        Bindings::default(),
        &cfg,
    )
    .unwrap();
    let mut err_timed_pend = vec![(0.5 / 30.0, PlatformEvent::Focused(true))];
    let mut err_timed_seen = Vec::new();
    let err = err_timed
        .step_with_timed_events_until(0.100, &mut err_timed_pend, |s| {
            err_timed_seen.push(s.tick());
            ControlFlow::Continue(())
        })
        .unwrap_err();
    assert_eq!(err.code, "E-SYNTHETIC");
    assert_eq!(err_timed_seen, vec![1]);
    assert_eq!(err_timed.sim().tick(), 1);

    // 7c) `step_with_timed_events_until` mid-catchup `handle_event` failure.
    let mut ev_fail = LiveSession::new(new_sim(&app30, 326), build_test_bindings(), &cfg).unwrap();
    let mut ev_fail_pend = vec![(
        1.25 / 30.0,
        PlatformEvent::MouseMove {
            pos: (f32::NAN, 0.0),
            delta: (0.0, 0.0),
        },
    )];
    let mut ev_fail_seen = Vec::new();
    assert!(
        ev_fail
            .step_with_timed_events_until(0.100, &mut ev_fail_pend, |s| {
                ev_fail_seen.push(s.tick());
                ControlFlow::Continue(())
            })
            .is_err()
    );
    assert_eq!(ev_fail_seen, vec![1]);
    assert_eq!(ev_fail.sim().tick(), 1);

    // 7d) `step_frame_until` `Bindings::advance` failure.
    let bad_bindings = Bindings::parse(
        r#"
[action.nonexistent_delta]
positive = ["KeyD"]
rate = 1.0
"#,
    )
    .unwrap();
    let mut adv_fail = LiveSession::new(new_sim(&app30, 327), bad_bindings, &cfg).unwrap();
    adv_fail
        .handle_event(PlatformEvent::Key {
            key: PlatformKey::KeyD,
            down: true,
        })
        .unwrap();
    let mut adv_seen = Vec::new();
    assert!(
        adv_fail
            .step_frame_until(0.100, |s| {
                adv_seen.push(s.tick());
                ControlFlow::Continue(())
            })
            .is_err()
    );
    assert!(adv_seen.is_empty());

    // 7e) Bad timed event timestamps (`NaN`, `±inf`, negative) fail before advancing clock or calling `on_tick`.
    for bad_t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        let mut bad_sess =
            LiveSession::new(new_sim(&app30, 328), build_test_bindings(), &cfg).unwrap();
        let mut bad_pend = vec![(bad_t, PlatformEvent::Focused(true))];
        let mut bad_calls = 0u32;
        assert_eq!(
            bad_sess
                .step_with_timed_events_until(0.100, &mut bad_pend, |_| {
                    bad_calls += 1;
                    ControlFlow::Break(())
                })
                .unwrap_err()
                .code,
            "E-PATH"
        );
        assert_eq!(bad_calls, 0);
        assert_eq!(bad_sess.sim().tick(), 0);
        assert_eq!(bad_sess.clock().accumulator_s(), 0.0);
        assert!(!bad_sess.clock().last_time_dropped());
        assert_eq!(bad_pend.len(), 1);
    }

    // 8) Additional edge contracts:
    // 8a) `step_with_timed_events_until` fractional break drops remainder, preserves later events,
    //     and clears `time_dropped` on a subsequent zero-dt redraw.
    let mut timed_frac =
        LiveSession::new(new_sim(&app30, 329), build_test_bindings(), &cfg).unwrap();
    let mut tf_pending = vec![(
        1.5 / 30.0,
        PlatformEvent::Key {
            key: PlatformKey::Space,
            down: true,
        },
    )];
    assert_eq!(
        timed_frac
            .step_with_timed_events_until(0.050, &mut tf_pending, |_| ControlFlow::Break(()))
            .unwrap(),
        1
    );
    assert_eq!(timed_frac.clock().accumulator_s(), 0.0);
    assert!(timed_frac.extract_context(1).time_dropped());
    assert_eq!(tf_pending.len(), 1);
    assert_eq!(
        timed_frac
            .step_with_timed_events_until(0.0, &mut tf_pending, |_| ControlFlow::Continue(()))
            .unwrap(),
        0
    );
    assert!(!timed_frac.extract_context(0).time_dropped());

    // 8b) `Time::paused == true` on an early stop pins `ExtractContext::alpha()` to `1.0` while
    //     `FixedStepClock::alpha()` is `0.0`, so pose caches present the identical stopped pose
    //     across both `1/30 s` and `100 ms` schedules.
    for (dt, expect_drop) in [(1.0 / 30.0, false), (0.100, true)] {
        let mut paused_live =
            LiveSession::new(new_sim(&app30, 330), build_test_bindings(), &cfg).unwrap();
        paused_live
            .sim_mut()
            .world
            .try_resource_mut::<scrim_core::Time>()
            .unwrap()
            .paused = true;
        let committed = paused_live
            .step_frame_until(dt, |_| ControlFlow::Break(()))
            .unwrap();
        assert_eq!(committed, 1);
        assert_eq!(paused_live.clock().alpha(), 0.0);
        let ctx = paused_live.extract_context(committed);
        assert!(ctx.paused());
        assert_eq!(ctx.alpha(), 1.0);
        assert_eq!(ctx.time_dropped(), expect_drop);
    }

    // 8c) `reset_accumulator()` before `step_frame_until` breaking cleanly on tick 1 retains
    //     `time_dropped() == true` for that frame and clears cleanly on the next frame.
    let mut reset_live =
        LiveSession::new(new_sim(&app30, 331), build_test_bindings(), &cfg).unwrap();
    reset_live.clock_mut().reset_accumulator();
    assert_eq!(
        reset_live
            .step_frame_until(1.0 / 30.0, |_| ControlFlow::Break(()))
            .unwrap(),
        1
    );
    assert!(reset_live.extract_context(1).time_dropped());
    assert_eq!(
        reset_live
            .step_frame_until(1.0 / 30.0, |_| ControlFlow::Continue(()))
            .unwrap(),
        1
    );
    assert!(!reset_live.extract_context(1).time_dropped());

    // 8d) Tiny sub-eps accumulator (`<= fixed_dt_s * 1e-9`) carried from a prior frame into an
    //     exact single-tick break clears to `0.0` without raising `time_dropped()`.
    let mut dust_live =
        LiveSession::new(new_sim(&app30, 332), build_test_bindings(), &cfg).unwrap();
    assert_eq!(
        dust_live
            .step_frame_until(1e-12, |_| ControlFlow::Continue(()))
            .unwrap(),
        0
    );
    assert!(dust_live.clock().accumulator_s() > 0.0);
    assert_eq!(
        dust_live
            .step_frame_until(1.0 / 30.0, |_| ControlFlow::Break(()))
            .unwrap(),
        1
    );
    assert_eq!(dust_live.clock().accumulator_s(), 0.0);
    assert!(!dust_live.extract_context(1).time_dropped());

    // 8e) `-0.0` and `+0.0` timestamps compare equal symmetrically during stable sort, preserving
    //     input order (`[(+0.0, down), (-0.0, up)]` and `[(-0.0, down), (+0.0, up)]` both record
    //     a same-tick tap with zero held level).
    for (t_first, t_second) in [(0.0_f64, -0.0_f64), (-0.0_f64, 0.0_f64)] {
        let mut sign_live =
            LiveSession::new(new_sim(&app30, 333), build_test_bindings(), &cfg).unwrap();
        let mut sign_pend = vec![
            (
                t_first,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: true,
                },
            ),
            (
                t_second,
                PlatformEvent::Key {
                    key: PlatformKey::Space,
                    down: false,
                },
            ),
        ];
        assert_eq!(
            sign_live
                .step_with_timed_events_until(1.0 / 30.0, &mut sign_pend, |_| {
                    ControlFlow::Break(())
                })
                .unwrap(),
            1
        );
        let sign_state = read_state(sign_live.sim());
        assert_eq!(sign_state.jump_edges, 1);
        assert_eq!(sign_state.jump_held_ticks, 0);
    }
}
