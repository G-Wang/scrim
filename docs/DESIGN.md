# Scrim Design Principles

This document records the non-negotiable architectural invariants that govern every crate added to Scrim.

## 1. Agent-First Ergonomics

- **Inspectable by CLI and data:** Every registered type, field, range, unit, system access declaration, and resolved schedule must be queryable as structured JSON without parsing Rust source files.
- **Prescriptive error codes:** Failures emit stable codes (`E-USAGE`, `E-IO`, `E-SCENARIO`, `E-SCENE`, `E-CONTROL`, `E-RUNNER`, `E-PATH`, `E-RANGE`, `E-ACCESS`, `E-SCHEDULE`, `E-SNAPSHOT`, `E-DETERMINISM`, `E-INVARIANT`, `E-PHYSICS`, `E-NAV`, `E-ANIM`, `E-STREAM`, `E-AUDIO`, `E-UI`, `E-ASSET`, `E-RENDER`, `E-SYSTEM`, `E-MATH`, `E-IP-CHECK`, `W-*`) naming the offending symbol and the valid alternatives.
- **Fast edit-compile-verify loops:** Keep workspace compile times short, dev builds optimized (`opt-level = 1`, dependencies at `opt-level = 3`), and zero heavy binary assets in the engine repository.

## 2. Bit-Exact Cross-Architecture Determinism

- Identical initial state + identical seed + identical input/command stream must produce the **exact same state hash** on `x86_64` and `arm64`.
- Fixed-timestep simulation ticks (`Sim::step`) are decoupled from render frames (`Sim::advance` / interpolation `alpha`).
- All hashing operates on explicit little-endian byte encodings with canonicalized floating-point representations (`-0.0` normalized to `+0.0`, canonical quiet `NaN`).
- Every crate introducing simulation, Render IR, or deterministic Tier-3 logic must register deterministic cases in `xtask/src/hash.rs` (`cargo xtask hash`) so `cargo xtask verify` checks pinned goldens locally in `dev` and on-demand cross-OS CI (`run-ci` / `workflow_dispatch`) verifies `x86_64` vs. `arm64` and `dev == release` bit equality.

## 3. Strict `sim` / `view` Isolation

- Simulation crates (`scrim-math`, `scrim-core`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-ui`, and future domain crates) must compile and pass all tests completely headless with zero GPU, windowing, or audio-device dependencies.
- Presentation (`scrim-render-ir`, `scrim-render`, and caller-owned `AudioCursor` / `AudioSink` observation) consumes read-only snapshots/deltas and typed Render IR extracted from the simulation without perturbing `Sim::hash()`.
- Multiple `Sim` instances must be able to run concurrently in the same process with zero shared mutable global state.

## 4. Clean Typed Boundaries (No Legacy Compatibility Baggage)

- Scrim does not carry external engine compatibility layers (no untyped stringly JSON scene DOMs, no third-party shader-language emulators).
- Runtime scene extraction (`scrim-render-ir` / `scrim-render`) uses strongly typed Rust structs so both the Rust compiler and coding agents catch invalid fields at compile time.

## 5. Layered One-Stop-Shop Architecture (No Core Bloat)

Scrim aims to give coding agents a batteries-included, one-stop-shop toolkit **without** turning core simulation crates or a monolithic renderer into an unmaintainable bottleneck. Capabilities are routed into four explicit tiers:

1. **Tier 1 — Core Deterministic Simulation Crates & Headless Host**
   - *Pure simulation crates* (`scrim-math`, `scrim-core`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-ui`): 100% headless, `wasm32`-clean, `#![forbid(unsafe_code)]`, zero mutual Cargo dependencies between domain crates (`anim` / `physics` / `render` / `ui`), bit-exact `x86_64 == arm64`. Accept only genuine simulation primitives, bug/perf fixes, or hidden-state observability gaps (using hash-invisible observers rather than hashed config toggles).
   - *Native CLI & control host* (`scrim`): headless native runner, scenario/diff/fuzz/perf/metrics CLI, and loopback JSON-RPC/MCP server (zero GPU/window dependencies; uses native OS process/filesystem/socket APIs).
2. **Tier 2 — Modular Presentation Stack** (`scrim-render-ir` CPU-only/`wasm32`-clean Render IR + meshes + skinning, `scrim-render` GPU/PNG/CLI renderer re-exporting `scrim-render-ir`, and `scrim-platform` opt-in desktop runner): General-purpose, stateless (`Frame -> Image`) rendering and windowing primitives that respect `wgpu::Limits::downlevel_defaults()` and Scrim's `required_limits()` (`<= 16` fragment sampled textures, `<= 16` samplers/stage, `<= 12` UBOs/stage at `<= 16 KiB`, `<= 4` bind groups, `<= 1` storage buffer, default `Features::empty()`). Decompose, atlas, or modularize passes before expanding binding budgets or flat IR structs.
3. **Tier 3 — Opt-In Companion / Kit & Importer Crates** (CPU-only cross-crate asset importer `scrim-gltf` composing `scrim-anim` + `scrim-render-ir` under default features, opt-in per-module companion crate `scrim-kit` with `qa` / `physics-handoff` / `rig-helpers` / `surface-presets` / `surface-authoring` features, and opt-in `scrim-platform` feature bridges such as `ui`): Allowed to compose multiple Tier 1 + Tier 2 IR crates (plus Tier 2 GPU presentation/`wgpu` specifically for opt-in `scrim-platform` feature bridges such as `ui`) so agents get reusable cross-crate QA probes, skeleton-to-physics handoff utilities, rig landmark audits, generic procedural builders, pure-WGSL `SurfaceShader` presets and offline authoring/source-map helpers, and UI-to-overlay bridges without polluting `scrim-math`, core domain crates, or `examples/sandbox`.
4. **Tier 4 — Game Repository**: Game-specific art direction, sculpted rigs/assets, level layouts, tuning curves, and single-scene visual hacks stay in game code — or get reshaped into a general Tier 2/3 primitive before entering Scrim.

See [`AGENTS.md`](../AGENTS.md) and [`skills/scrim-steward/SKILL.md`](../skills/scrim-steward/SKILL.md) for the six non-negotiable Engine Stewardship Rules governing triage and PR review.
