#![forbid(unsafe_code)]

// Run the exact same program on native CI and in a bare WebAssembly instance.
#[path = "../examples/clockless_tick.rs"]
mod clockless_tick;

#[test]
fn clockless_example_replays_and_enforces_ranges() {
    clockless_tick::main();
}
