# Changelog

All notable changes to Scrim are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-`1.0` alpha releases may contain breaking API changes).

## [0.1.0-alpha.1] - Unreleased

### Added
- **Workspace & Verification Foundation (`xtask`, `.devcontainer/`, CI):**
  - Clean-room repository scanner (`cargo xtask ip-check`), unified verification gate (`cargo xtask verify` running `ip-check`, `fmt`, `clippy --locked`, `cargo doc -D warnings`, `test --locked`, and determinism self-check), and canonical cross-architecture hash exporter/differ (`cargo xtask hash`, `cargo xtask hash-diff`).
  - GitHub Actions CI enforcing `x86_64` vs. `arm64` bit-exact hash parity (both `dev` and `release`), `cargo-deny` supply-chain checks, standalone out-of-tree workspace builds, and headless Mesa Lavapipe visual smoke tests.
- **Deterministic Math Kernel (`scrim-math`):**
  - Portable scalar transcendentals (`dmath`), canonical float bit normalization (`-0.0` and `NaN`), streaming FNV-1a 64-bit hashing, SplitMix64/Xoshiro256\*\* seeded RNG streams, order statistics, luminance, and fixed-order 3D spatial math built on `glam/scalar-math`.
  - Workspace-wide `clippy.toml` bans preventing accidental platform `libm`, `mul_add`, native float `min`/`max`/`clamp`, and lane-divergent SIMD reductions.
- **Headless Deterministic Simulation Core (`scrim-core`):**
  - Zero-global `reflect!` and `reflect_enum!` macros with units, compile-time checked numeric ranges, depth/budget-guarded binary snapshots, and streaming canonical hashing.
  - Sparse-set `Column<T>` with change stamps and joins, windowed simulation `Events<T>` with unhashed presentation `EventCursor<T>`, and isolated `World` containers.
  - Declarative TOML schedule DAG with static read/write/spawn conflict verification, `App`/`Sim`/`Ctx`/`RngKey`, typed reflected commands, game-seconds timers/cooldowns, transform hierarchy, presentation tweens, and TOML input bindings.
  - Single-pass atomic `Sim` snapshots, structural `WorldDiff` + section hashes, schema-checked input recording/replay, flight recorder channels/detectors/expects, built-in invariants (failing loudly on zero samples), and seeded monkey fuzzer with `ddmin` + hold-shortening shrinking.
- **Agent-First CLI, Out-of-Tree Example, and Skill (`scrim`, `examples/outside`, `skills/scrim/SKILL.md`):**
  - Machine-readable JSON CLI (`help`, `describe`, `run`, `test`, `replay`, `diff`, `fuzz`) with prescriptive `E-*` error codes and bare `scrim` runner delegation via `game.toml`.
  - Standalone out-of-tree game workspace (`examples/outside`) proving external games build and verify cleanly against Scrim.
  - Self-contained agent engineering manual (`skills/scrim/SKILL.md`).
- **Typed Render IR, Headless PBR Renderer, Visual Invariants, and 3D Sandbox (`scrim-render`, `examples/sandbox`):**
  - Strongly typed Rust Render IR (`Frame`, `Camera`, `Environment`, `DirectionalLight`, `PointLight`, `Material` with linear and sRGB helpers, `Primitive`, `Instance`) with pure read-only `&Sim -> Frame` extraction and cross-architecture `Frame::ir_hash`.
  - Deterministic procedural 3D meshes (`Cube`, `Sphere`, `Cylinder`, `Capsule`, `Plane`, plus custom meshes) and headless offscreen `wgpu` PBR + 3×3 PCF shadows + analytic sky specular IBL + sky/fog renderer (tested on Mesa Lavapipe and NVIDIA Vulkan hardware).
  - Pure-Rust PNG I/O, labeled contact sheets, amplified diff heatmaps, machine-checkable visual invariants (`not_blank`, `motion`, `visible`, `grounded`, `no_overlap`), and one-line `render_verbs!` CLI integration (`clip`, `inspect`, `img-diff`).
  - Zero-asset 3D courtyard sandbox (`examples/sandbox`) with clean and planted-bug scenarios.
