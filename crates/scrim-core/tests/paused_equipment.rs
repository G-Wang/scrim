//! Run the same equipment recipe that ships in examples.
#![forbid(unsafe_code)]
#[path = "../examples/paused_equipment.rs"]
mod recipe;
use recipe::{Combat, Gear, Menu, Select, Swing, app, confirm};
use scrim_core::{Config, Error, Sim, Time};

#[test]
fn paused_equipment_example_runs() -> Result<(), Error> {
    recipe::main()
}

#[test]
fn paused_equipment_rejects_invalid_selection_before_logging_or_stepping() -> Result<(), Error> {
    let mut sim = app()?.build(&Config::default())?;
    assert_eq!(confirm(&mut sim, 1).unwrap_err().code, "E-PATH");
    assert_eq!(sim.tick(), 0);
    sim.command(Menu { open: true })?;
    sim.step()?;
    let before = (sim.hash()?, sim.tick(), sim.elapsed(), sim.record());
    for invalid in [3, u32::MAX] {
        assert_eq!(confirm(&mut sim, invalid).unwrap_err().code, "E-RANGE");
        assert_eq!(
            (sim.hash()?, sim.tick(), sim.elapsed(), sim.record()),
            before
        );
    }
    confirm(&mut sim, 1)?;
    assert_eq!(sim.tick(), 2);
    assert_eq!(sim.world.resource::<Gear>().slot, 1);
    Ok(())
}

#[test]
fn paused_equipment_preserves_pending_attack_across_snapshot_and_replay() -> Result<(), Error> {
    let app = app()?;
    let mut sim = app.build(&Config::default())?;
    sim.input("attack", 1.0)?;
    sim.step()?;
    sim.command(Menu { open: true })?;
    sim.step()?;
    let state = sim.world.resource::<Combat>().clone();
    assert_eq!(state.pending_power, 1);
    assert!(state.windup.left > 0.0);
    assert_eq!(sim.world.events::<Swing>().iter_window().count(), 1);
    let frozen = sim.elapsed();
    // Even a held level must not run combat during a paused tick.
    for slot in [2, 0, 1] {
        confirm(&mut sim, slot)?;
        assert_eq!(sim.world.resource::<Gear>().slot, slot);
        assert_eq!(*sim.world.resource::<Combat>(), state);
        assert_eq!(sim.elapsed(), frozen);
    }
    assert_eq!(sim.world.events::<Swing>().iter_window().count(), 0);
    assert_eq!(sim.tick(), 5);
    sim.input("attack", 0.0)?;
    sim.command(Select { slot: 2 })?;
    let queued = sim.snapshot();
    let finish = |sim: &mut Sim| -> Result<(), Error> {
        assert_eq!(sim.world.resource::<Gear>().slot, 1);
        sim.step()?;
        assert_eq!(sim.world.resource::<Gear>().slot, 2);
        assert!(sim.world.resource::<Time>().paused);
        sim.command(Menu { open: false })?;
        sim.step()?;
        assert_eq!(sim.elapsed(), frozen);
        assert_eq!(*sim.world.resource::<Combat>(), state);
        sim.steps(15)?;
        let after = sim.world.resource::<Combat>();
        assert_eq!(after.damage, 1, "use the weapon selected at swing start");
        assert_eq!(after.pending_power, 0);
        assert!(after.last_hit_s > frozen);
        assert!(after.hazard_beats > state.hazard_beats);
        assert_eq!(sim.world.resource::<Gear>().slot, 2);
        Ok(())
    };
    finish(&mut sim)?;
    let expected = sim.hash()?;
    let record = sim.record();
    let target = sim.tick();
    sim.restore(&queued)?;
    finish(&mut sim)?;
    assert_eq!(sim.hash()?, expected);
    assert_eq!(sim.record(), record);
    let replay = Sim::replay(&app, &record, vec![], target)?;
    assert_eq!(replay.hash()?, expected);
    assert_ne!(
        target,
        u64::from(sim.world.resource::<Combat>().active_steps)
    );
    Ok(())
}

#[test]
fn paused_equipment_drops_menu_taps_and_ignores_running_commits() -> Result<(), Error> {
    let mut sim = app()?.build(&Config::default())?;
    sim.command(Select { slot: 1 })?;
    sim.command(Menu { open: true })?;
    sim.input("attack", 1.0)?;
    sim.input("attack", 0.0)?;
    sim.step()?;
    assert_eq!(sim.world.resource::<Gear>().slot, 0);
    assert_eq!(sim.world.resource::<Combat>().pending_power, 0);
    // A replay may contain a tap on a paused tick. It is not buffered.
    sim.input("attack", 1.0)?;
    sim.input("attack", 0.0)?;
    confirm(&mut sim, 1)?;
    sim.command(Menu { open: false })?;
    sim.step()?;
    sim.steps(20)?;
    assert_eq!(sim.world.resource::<Combat>().pending_power, 0);
    assert_eq!(sim.world.resource::<Combat>().damage, 0);
    Ok(())
}
