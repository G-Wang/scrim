//! Run with `cargo run -p scrim-core --example paused_equipment`.
//!
//! The host queues Open on the last **already due** gameplay tick. Time is
//! sampled at tick start, so the new pause flag takes effect on the next
//! tick. Do not step an extra running tick just to open a menu. For an
//! immediate visual pause, draw the menu locally until that boundary.
//!
//! While browsing, call no Sim methods. On confirmation, step one paused
//! tick. Resume is another paused tick. Only the next normal tick advances
//! game time. These commands are recorded, unlike direct resource edits.
//!
//! Keep gameplay VFX on Sim::elapsed() and menu animation on a host clock.
//! A paused tick still clears button edges and advances the two-tick event
//! window. Gate gameplay input, consume events promptly and store pending
//! gameplay consequences in resources. The replay target is Sim::tick(),
//! including every paused tick.
#![forbid(unsafe_code)]
use scrim_core::{App, Config, Cooldown, Ctx, Error, Sim, Time, reflect};

reflect! {
    pub struct Menu {
        pub open: bool,
    }
}
reflect! {
    pub struct Select {
        pub slot: u32 [0..=2],
    }
}
reflect! {
    pub struct Gear {
        pub slot: u32 [0..=2],
    }
}
reflect! {
    pub struct Combat {
        pub active_steps: u32,
        pub enemy_distance: f32 = 10.0,
        pub hazard_beats: u32,
        pub pending_power: u32,
        pub windup: Cooldown,
        pub damage: u32,
        pub last_hit_s: f64,
    }
}
reflect! {
    pub struct Swing {
        pub power: u32,
    }
}

fn gameplay(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    if dt <= 0.0 {
        return Ok(());
    }
    let mut state = ctx.res_mut::<Combat>()?;
    state.active_steps += 1;
    state.enemy_distance -= dt;
    state.hazard_beats += u32::from(ctx.every(0.125, 7));
    if state.pending_power > 0 && state.windup.advance(dt) {
        state.damage += state.pending_power;
        state.pending_power = 0;
        state.last_hit_s = ctx.elapsed();
    }
    // A tap queued alongside Open belongs to the menu. A swing already in
    // progress keeps the weapon power it had when the player started it.
    let opening = ctx.commands::<Menu>()?.iter().any(|m| m.open);
    if !opening && state.windup.ready() && (ctx.pressed("attack") > 0 || ctx.action("attack") > 0.0)
    {
        let power = 1 + ctx.res::<Gear>()?.slot;
        state.pending_power = power;
        state.windup.start(0.25);
        ctx.send(Swing { power })?;
    }
    Ok(())
}

fn equipment(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut time = ctx.res_mut::<Time>()?;
    // A hit-stop (scale=0) alone does not open the equipment menu.
    if time.paused {
        for choice in ctx.commands::<Select>()? {
            ctx.res_mut::<Gear>()?.slot = choice.slot;
        }
    }
    if let Some(menu) = ctx.commands::<Menu>()?.last() {
        time.paused = menu.open;
    }
    Ok(())
}

pub fn app() -> Result<App, Error> {
    let mut app = App::new();
    app.tick_hz = 64;
    app.resource(Combat::default())
        .resource(Gear::default())
        .event::<Swing>()
        .action("attack", "Start or repeat a swing")
        .command::<Menu>("Set the menu state for the following tick")
        .command::<Select>("Equip an owned slot during a pause");
    app.system("demo::gameplay", gameplay)
        .reads::<Gear>()
        .writes::<Combat>()
        .emits::<Swing>();
    app.system("demo::equipment", equipment)
        .writes::<Gear>()
        .writes::<Time>();
    app.schedule(
        r#"
        [[tick]]
        name = "demo::gameplay"
        [[tick]]
        name = "demo::equipment"
        after = ["demo::gameplay"]
    "#,
    )?;
    Ok(app)
}

pub fn confirm(sim: &mut Sim, slot: u32) -> Result<(), Error> {
    if !sim.world.resource::<Time>().paused {
        return Err(Error::path("open the menu before confirming"));
    }
    // Range validation happens at enqueue time. A rejected command costs no tick.
    sim.command(Select { slot })?;
    sim.step()
}

pub fn main() -> Result<(), Error> {
    let app = app()?;
    let mut sim = app.build(&Config::default())?;
    sim.command(Menu { open: true })?;
    sim.step()?; // one scheduled gameplay tick
    let frozen = sim.elapsed();

    // Browsing and cancel are just UI state. Only the final choice crosses
    // into the simulation.
    let mut preview = 0;
    for _ in 0..5 {
        preview = (preview + 1) % 3;
    }
    confirm(&mut sim, preview)?;
    assert_eq!(sim.world.resource::<Gear>().slot, 2);
    sim.command(Menu { open: false })?;
    sim.step()?;
    assert_eq!(sim.elapsed(), frozen);
    assert_eq!(sim.tick(), 3);
    sim.step()?;
    assert_eq!(sim.world.resource::<Combat>().active_steps, 2);
    let replay = Sim::replay(&app, &sim.record(), vec![], sim.tick())?;
    assert_eq!(sim.hash()?, replay.hash()?);
    Ok(())
}
