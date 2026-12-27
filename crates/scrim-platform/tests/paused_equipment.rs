//! Apply the core recipe to a headless desktop session with held controls.
#![forbid(unsafe_code)]
#[path = "../../scrim-core/examples/paused_equipment.rs"]
pub mod recipe;
use recipe::{Combat, Gear, Menu, app, confirm};
use scrim_core::{Bindings, Config, Error, Sim};
use scrim_platform::{LiveSession, PlatformConfig, PlatformEvent, PlatformKey};

fn gate(session: &mut LiveSession, menu: bool) -> Result<(), Error> {
    // Every gameplay action here has a context. Unscoped levels and key-bound
    // commands bypass that filter. Route those events to the menu instead.
    // This host restores its initial context filter (None) on resume.
    // Borrow both halves without leaving a default binding map on errors.
    let mut bindings = std::mem::take(session.bindings_mut());
    let result = bindings.release_all(session.sim_mut()).and_then(|()| {
        bindings.set_contexts(session.sim_mut(), if menu { Some(&[]) } else { None })
    });
    *session.bindings_mut() = bindings;
    result
}

#[test]
fn paused_equipment_releases_controls_and_discards_catch_up() -> Result<(), Error> {
    let app = app()?;
    let bindings = Bindings::parse(
        r#"
        [action.attack]
        keys = ["Space"]
        context = "combat"
    "#,
    )?;
    let mut session = LiveSession::new(
        app.build(&Config::default())?,
        bindings,
        &PlatformConfig::default(),
    )?;
    let step = session.clock().fixed_dt_s();
    let attack = PlatformEvent::Key {
        key: PlatformKey::Space,
        down: true,
    };
    session.handle_event(attack.clone())?;
    assert_eq!(session.step_frame(step * 2.5)?, 2);
    assert!(session.clock().accumulator_s() > 0.0);
    // Open on the next due boundary, avoiding a catch-up batch across it.
    gate(&mut session, true)?;
    session.sim_mut().command(Menu { open: true })?;
    assert_eq!(session.step_frame(step * 0.75)?, 1);
    assert!(session.clock().accumulator_s() > 0.0);
    session.clock_mut().reset_accumulator();
    assert_eq!(session.sim().action("attack"), 0.0);
    let frozen = session.sim().elapsed();
    let combat = session.sim().world.resource::<Combat>().clone();
    assert_eq!(combat.pending_power, 1);

    // A new key-down during browsing must not retrigger when the menu closes.
    session.handle_event(attack)?;
    assert_eq!(session.sim().action("attack"), 0.0);
    for slot in [1, 2] {
        confirm(session.sim_mut(), slot)?;
        session.clock_mut().reset_accumulator();
        assert_eq!(session.sim().world.resource::<Gear>().slot, slot);
        assert_eq!(*session.sim().world.resource::<Combat>(), combat);
    }
    gate(&mut session, false)?;
    session.sim_mut().command(Menu { open: false })?;
    session.sim_mut().step()?;
    session.clock_mut().reset_accumulator();
    assert_eq!(session.sim().elapsed(), frozen);
    // Restart the host's wall-clock baseline too. Never feed the duration
    // of the menu to step_frame when resuming.
    assert_eq!(session.step_frame(step * 0.875)?, 0);
    assert_eq!(session.step_frame(step * 0.125)?, 1);
    assert_eq!(session.sim().elapsed(), frozen + step);
    assert_eq!(session.sim().action("attack"), 0.0);
    for _ in 0..5 {
        assert_eq!(session.step_frame(step * 4.0)?, 4);
    }
    let state = session.sim().world.resource::<Combat>();
    assert_eq!(state.pending_power, 0);
    assert_eq!(state.damage, 1);
    drop(state);
    // An actual release and fresh press must work with the new weapon.
    for down in [false, true] {
        session.handle_event(PlatformEvent::Key {
            key: PlatformKey::Space,
            down,
        })?;
    }
    assert_eq!(session.step_frame(step)?, 1);
    assert_eq!(session.sim().world.resource::<Combat>().pending_power, 3);
    let replay = Sim::replay(&app, &session.record(), vec![], session.sim().tick())?;
    assert_eq!(replay.hash()?, session.sim().hash()?);
    Ok(())
}
