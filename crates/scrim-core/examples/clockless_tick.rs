//! Smoke test for ticking and verifying ranges on a host without a system clock.
//! Run with `cargo xtask wasm-check`.
#![forbid(unsafe_code)]

use scrim_core::{App, Config, Ctx, Error, Sim, reflect};

reflect! {
    pub struct Counter {
        pub taps: u32 = 0,
        pub value: u32 [0..=2] = 0,
    }
}

fn advance(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut work = [0u32; 2];
    ctx.par_each_mut_min(&mut work, 1, |i, value| *value = i as u32 + 1);
    assert_eq!(work, [1, 2]);
    let presses = ctx.pressed("tap");
    assert_eq!(ctx.released("tap"), presses);
    assert_eq!(ctx.action("tap"), 0.0);
    let mut counter = ctx.res_mut::<Counter>()?;
    counter.taps += presses;
    counter.value += work[0];
    Ok(())
}

pub fn main() {
    let mut app = App::new();
    app.action("tap", "Single tick tap");
    app.resource(Counter::default());
    app.system("counter::advance", advance).writes::<Counter>();
    app.schedule("[[tick]]\nname = \"counter::advance\"")
        .unwrap();
    let mut sim = app
        .build(&Config {
            parallel: true,
            ..Config::default()
        })
        .unwrap();
    sim.input("tap", 1.0).unwrap();
    sim.input("tap", 0.0).unwrap();
    sim.step().unwrap();
    assert_eq!(sim.world.resource::<Counter>().taps, 1);
    let save = sim.snapshot();
    sim.step().unwrap();
    assert_eq!(sim.world.resource::<Counter>().taps, 1);
    let hash = sim.hash().unwrap();
    let record = sim.record();
    assert_eq!(record.entries.len(), 2);
    let replay = Sim::replay(&app, &record, Vec::new(), sim.tick()).unwrap();
    assert_eq!(replay.hash().unwrap(), hash);
    assert_eq!(sim.tick(), 2);
    assert_eq!(sim.systems()[0]["ticks"], 2);
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    {
        for key in ["last_ms", "mean_ms", "p95_ms"] {
            assert_eq!(sim.systems()[0][key], 0.0);
        }
        assert_eq!(
            sim.write_costs(true).unwrap()[0]["range_check_ms_per_tick"],
            0.0
        );
    }
    assert_eq!(sim.step().unwrap_err().code, "E-RANGE");
    sim.restore(&save).unwrap();
    sim.set_range_checks(false);
    sim.step().unwrap();
    assert_eq!(sim.hash().unwrap(), hash);
    sim.step().unwrap();
    assert_eq!(sim.tick(), 3);
}
