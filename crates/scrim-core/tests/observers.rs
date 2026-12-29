//! Integration tests for hash-invisible host observers on `World` and `Ctx::observe`.

#![forbid(unsafe_code)]

use scrim_core::{App, Config, Ctx, DecodeCtx, DecodeLimits, Error, Sim, Tail, reflect};

reflect! {
    struct Counter {
        pub value: u64 = 0,
    }
}

reflect! {
    struct PingEvent {
        pub seq: u64 = 0,
    }
}

#[derive(Default, Debug, PartialEq)]
struct StepAudit {
    ticks: Vec<(u64, u64)>,
    restores: u32,
}

fn step_counter(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let mut c = ctx.res_mut::<Counter>()?;
    c.value += 1;
    let val = c.value;
    let tick = ctx.tick();
    ctx.send(PingEvent { seq: val })?;
    ctx.observe::<StepAudit>(|obs| obs.ticks.push((tick, val)))?;
    Ok(())
}

fn build_app() -> App {
    let mut app = App::new();
    app.resource(Counter::default()).event::<PingEvent>();
    app.system("test::step", step_counter)
        .writes::<Counter>()
        .emits::<PingEvent>();
    app.schedule("[[tick]]\nname = \"test::step\"\n").unwrap();
    app
}

fn build_sim() -> Sim {
    build_app().build(&Config::default()).unwrap()
}

#[test]
fn observers_are_hash_and_snapshot_invisible_and_reset_atomically_on_restore() {
    let app = build_app();
    let mut untraced = app.build(&Config::default()).unwrap();
    let mut traced = app.build(&Config::default()).unwrap();

    assert!(!traced.world.has_observer::<StepAudit>());
    assert!(traced.world.observer::<StepAudit>().is_none());
    assert!(
        traced
            .world
            .attach_observer(StepAudit::default(), |obs| {
                obs.ticks.clear();
                obs.restores += 1;
            })
            .is_none()
    );
    assert!(traced.world.has_observer::<StepAudit>());

    // Describe output must not expose host observers.
    assert_eq!(traced.world.describe(), untraced.world.describe());

    // Live EventCursor activates presentation event tails (`try_put_tail`): observers must stay
    // excluded from both state snapshots and tail bytes.
    let _cursor_traced = traced
        .event_cursor::<PingEvent>(Tail::Seconds(1.0))
        .unwrap();
    let _cursor_untraced = untraced
        .event_cursor::<PingEvent>(Tail::Seconds(1.0))
        .unwrap();

    for _ in 0..5 {
        untraced.step().unwrap();
        traced.step().unwrap();
        assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());
        assert_eq!(traced.snapshot(), untraced.snapshot());
        assert_eq!(
            traced.world.try_put_tail().unwrap(),
            untraced.world.try_put_tail().unwrap()
        );
        assert!(traced.diff(&untraced).unwrap().is_none());
    }
    assert_eq!(
        traced.world.observer::<StepAudit>().unwrap().ticks,
        vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    );

    // Sim::replay reproduces the traced run bit-for-bit without requiring an observer.
    let replayed = Sim::replay(&app, &traced.record(), Vec::new(), 5).unwrap();
    assert_eq!(replayed.hash().unwrap(), traced.hash().unwrap());

    let snap = untraced.snapshot();
    traced.step().unwrap();
    assert_eq!(traced.world.observer::<StepAudit>().unwrap().ticks.len(), 6);

    // Failed restore must leave observer untouched.
    assert!(traced.restore(b"corrupt").is_err());
    {
        let obs = traced.world.observer::<StepAudit>().unwrap();
        assert_eq!(obs.ticks.len(), 6);
        assert_eq!(obs.restores, 0);
    }

    // Successful restore atomically invokes on_restore.
    traced.restore(&snap).unwrap();
    {
        let obs = traced.world.observer::<StepAudit>().unwrap();
        assert!(obs.ticks.is_empty());
        assert_eq!(obs.restores, 1);
    }
    assert_eq!(traced.hash().unwrap(), untraced.hash().unwrap());

    // Direct World::from_bytes and World::take_with also reset observers atomically and preserve
    // observer state on failed decode.
    let mut world_bytes = Vec::new();
    untraced.world.try_put(&mut world_bytes).unwrap();
    traced.step().unwrap();
    assert_eq!(traced.world.observer::<StepAudit>().unwrap().ticks.len(), 1);
    assert!(traced.world.from_bytes(b"bad-world").is_err());
    assert_eq!(traced.world.observer::<StepAudit>().unwrap().ticks.len(), 1);
    assert_eq!(traced.world.observer::<StepAudit>().unwrap().restores, 1);

    traced.world.from_bytes(&world_bytes).unwrap();
    assert!(
        traced
            .world
            .observer::<StepAudit>()
            .unwrap()
            .ticks
            .is_empty()
    );
    assert_eq!(traced.world.observer::<StepAudit>().unwrap().restores, 2);

    traced.step().unwrap();
    let mut slice = world_bytes.as_slice();
    let mut dctx = DecodeCtx::new(DecodeLimits::default());
    traced.world.take_with(&mut slice, &mut dctx).unwrap();
    assert!(
        traced
            .world
            .observer::<StepAudit>()
            .unwrap()
            .ticks
            .is_empty()
    );
    assert_eq!(traced.world.observer::<StepAudit>().unwrap().restores, 3);

    // Live borrow conflicts return E-ACCESS for both try_observer and try_observer_mut.
    {
        let _guard = traced.world.observer_mut::<StepAudit>().unwrap();
        assert_eq!(
            traced.world.try_observer::<StepAudit>().unwrap_err().code,
            "E-ACCESS"
        );
        assert_eq!(
            traced
                .world
                .try_observer_mut::<StepAudit>()
                .unwrap_err()
                .code,
            "E-ACCESS"
        );
    }
    {
        let _shared = traced.world.observer::<StepAudit>().unwrap();
        assert_eq!(
            traced
                .world
                .try_observer_mut::<StepAudit>()
                .unwrap_err()
                .code,
            "E-ACCESS"
        );
    }

    // Re-attaching returns the previous observer; detaching removes it cleanly.
    let prev = traced
        .world
        .attach_observer(StepAudit::default(), |o| o.ticks.clear())
        .unwrap();
    assert_eq!(prev.restores, 3);
    let detached = traced.world.detach_observer::<StepAudit>().unwrap();
    assert!(detached.ticks.is_empty());
    assert!(!traced.world.has_observer::<StepAudit>());

    // Confirm World + Sim remain Send across threads with an observer attached.
    let mut thread_sim = build_sim();
    thread_sim
        .world
        .attach_observer(StepAudit::default(), |o| o.ticks.clear());
    thread_sim.steps(4).unwrap();
    let handle = std::thread::spawn(move || {
        thread_sim.step().unwrap();
        thread_sim
            .world
            .observer::<StepAudit>()
            .unwrap()
            .ticks
            .len()
    });
    assert_eq!(handle.join().unwrap(), 5);
}

#[test]
fn recursive_ctx_observe_returns_access_error_without_panicking() {
    fn reentrant_system(ctx: &mut Ctx<'_>) -> Result<(), Error> {
        let mut inner_err = None;
        ctx.observe::<StepAudit>(|_| {
            inner_err = ctx.observe::<StepAudit>(|_| {}).err();
        })?;
        match inner_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    let mut app = App::new();
    app.system("test::reentrant", reentrant_system);
    app.schedule("[[tick]]\nname = \"test::reentrant\"\n")
        .unwrap();
    let mut sim = app.build(&Config::default()).unwrap();
    sim.world
        .attach_observer(StepAudit::default(), |o| o.ticks.clear());
    let err = sim.step().unwrap_err();
    assert_eq!(err.code, "E-ACCESS");
}
