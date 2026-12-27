# Scrim Design Principles

This document records the non-negotiable architectural invariants that govern every crate added to Scrim.

## 1. Agent-First Ergonomics

- **Inspectable by CLI and data:** Every registered type, field, range, unit, system access declaration, and resolved schedule must be queryable as structured JSON without parsing Rust source files.
- **Prescriptive error codes:** Failures emit stable codes (`E-USAGE`, `E-IO`, `E-SCENARIO`, `E-SCENE`, `E-CONTROL`, `E-RUNNER`, `E-PATH`, `E-RANGE`, `E-ACCESS`, `E-SCHEDULE`, `E-SNAPSHOT`, `E-DETERMINISM`, `E-INVARIANT`, `E-PHYSICS`, `E-NAV`, `E-ANIM`, `E-STREAM`, `E-AUDIO`, `E-UI`, `E-RENDER`, `E-SYSTEM`, `E-MATH`, `E-IP-CHECK`, `W-*`) naming the offending symbol and the valid alternatives.
- **Fast edit-compile-verify loops:** Keep workspace compile times short, dev builds optimized (`opt-level = 1`, dependencies at `opt-level = 3`), and zero heavy binary assets in the engine repository.

## 2. Bit-Exact Cross-Architecture Determinism

- Identical initial state + identical seed + identical input/command stream must produce the **exact same state hash** on `x86_64` and `arm64`.
- Fixed-timestep simulation ticks (`Sim::step`) are decoupled from render frames (`Sim::advance` / interpolation `alpha`).
- All hashing operates on explicit little-endian byte encodings with canonicalized floating-point representations (`-0.0` normalized to `+0.0`, canonical quiet `NaN`).
- Every crate introducing simulation logic must register deterministic cases with `cargo xtask hash` so CI verifies `x86_64` vs. `arm64` bit equality on every pull request.

## 3. Strict `sim` / `view` Isolation

- Simulation crates (`scrim-math`, `scrim-core`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-ui`, and future domain crates) must compile and pass all tests completely headless with zero GPU, windowing, or audio-device dependencies.
- Presentation (`scrim-render`, and caller-owned `AudioCursor` / `AudioSink` observation) consumes read-only snapshots/deltas and typed Render IR extracted from the simulation without perturbing `Sim::hash()`.
- Multiple `Sim` instances must be able to run concurrently in the same process with zero shared mutable global state.

## 4. Clean Typed Boundaries (No Legacy Compatibility Baggage)

- Scrim does not carry external engine compatibility layers (no untyped stringly JSON scene DOMs, no third-party shader-language emulators).
- Runtime scene extraction (`scrim-render`) uses strongly typed Rust structs so both the Rust compiler and coding agents catch invalid fields at compile time.
