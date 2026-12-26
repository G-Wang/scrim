# Changelog

All notable changes to Scrim are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-`1.0` alpha releases may contain breaking API changes).

## [Unreleased]

### Added
- **Core Perf Telemetry, Diagnostic Run Flags & `scrim plot`:**
  - Wired `wall_ms`, `ticks_per_s`, `Sim::systems()`, and `Sim::write_costs(false)` (`W-BIG-REFLECTED-WRITE`) into full `scrim run` / `ScenarioReport` JSON outputs while keeping `--hash-only` minimal and determinism hashes unchanged.
  - Added `--seeds N`, `--events` (capped with truncation metadata), `--every N` cadence sampling, and atomic `--trace <out.jsonl>` (written even on `E-INVARIANT` / `E-DETERMINISM` failures) to `scrim run`.
  - Added pure-Rust `scrim plot <record.rec> [--fields a,b] [--stats] [--png out.png] [--width W] [--height H]` (zero GPU/font/C deps, `scrim-math` only, byte-identical RGBA8 PNG charts with min/max envelopes, spike-preserving downsampling, NaN gap breaks, and explicit `NO DATA` frames).
- **4-Way Cross-Platform CI (`Linux x86_64`, `Linux arm64`, `macOS arm64`, `Windows x86_64`):**
  - Expanded GitHub Actions determinism matrix to compile, lint, test, and assert bit-exact `dev == release` hash parity across `ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-latest`, and `windows-latest`, with platform-aware `wgpu` adapter diagnostics (Metal / DX12 WARP / Lavapipe), Windows verbatim disk prefix (`\\?\`) stripping for delegated `cargo`/runner paths, and portable runner path validation in `scrim`.
- **Clean-Room Deterministic Spatial Chunk Streaming (`scrim-stream`):**
  - Predictive multi-anchor XZ grid residency engine (`ChunkStreamer`, `CellId`, `CellState`, `AnchorSample`) with hysteresis load/prefetch/evict rings, velocity lookahead, monotonic generation tokens rejecting stale loads, per-tick commit byte budgets (`max_commit_bytes_per_tick`), memory-pressure LRU eviction (`max_resident_bytes`), and DoS-safe full binary checkpoints (`SSTR`, `"stream::state"` opaque `StreamStore`).
  - Agent-first streaming QA detectors (`StreamQaRecorder`, `StreamQaBudgets`, `StreamQaReport`, `StreamWarning`: `W-STREAM-HITCH`, `W-STREAM-POPIN`, `W-STREAM-MEM`, `W-STREAM-THRASH`, and drain-leak checks), ECS `StreamAnchor` / `StreamConfig` / `StreamTelemetry` / `StreamEvent` / `stream::step`, `E-STREAM` error catalog entry, non-vacuous built-in assertions (`stream::no_hitch`, `stream::no_popin`, `stream::no_thrash`, `stream::within_memory_budget`), and `m5::stream_chunk_residency_budgets_and_snapshot` cross-architecture determinism gate.
- **Clean-Room Deterministic 3D Skeletal Animation (`scrim-anim`):**
  - Flat topological `Skeleton` (`parent < child`, `Trs`, bit-exact scalar `SkinPalette`), keyframe `AnimClip` (`Once`/`Loop`/`PingPong` forward & reverse playback, smooth `Linear`/`Smoothstep`/`Inertial` cross-fades, phase-synced 1D locomotion blending, subtree-masked additive overlays, loop-aware root-motion extraction, timed `AnimMarker`s), and snapshot-persisted opaque `"anim::library"` (`AnimLibrary`) and `"anim::poses"` (`AnimPoseStore`) stores with DoS-safe canonical binary codecs.
  - Clean-room procedural pose modifiers (`AnimTwoBoneIk` exact law-of-cosines solver, yaw/pitch-clamped `AnimLookAt`, and fixed-substep cone-clamped `AnimSpringBone`), rich motion-quality telemetry (`AnimTelemetry` tracking `bind_pose_frames`, `peak_bone_jerk`, `peak_foot_slide`, `peak_ik_stretch`), standalone `MotionAnalyzer`, `E-ANIM` error catalog entry, built-in assertions (`anim::no_bind_flash`, `anim::max_jerk`, `anim::max_foot_slide`, `anim::no_ik_stretch`), and `m5::anim_skeleton_blend_ik_spring_and_snapshot` cross-architecture determinism gate.
- **Clean-Room Deterministic 3D Navigation (`scrim-nav`):**
  - Reflected ECS components, resources, and events (`NavAgent`, `NavAgentStatus`, `NavObstacle`, `ObstacleShape`, `NavConfig`, `NavTelemetry`, `NavEvent`, `NavEventKind`) inspectable via `scrim describe`, overridable via `[sim.set]`, and paired with a snapshot-persisted opaque `"nav::mesh"` store (`NavMesh::to_bytes` / `from_bytes` with DoS-safe bounds and strict geometric/symmetry validation).
  - Multi-layer 3D voxel heightfield `NavMeshBuilder` supporting triangles, filled solid oriented boxes (floors, pillars, walls, stairs, ramps, bridges, low overhangs), `agent_radius` boundary erosion, custom area/cost volumes, and T-junction-free convex rectangle merging (`<= 16` vertices).
  - Exact deterministic queries (`nearest_point`, `raycast_nav`, `move_along_surface`, admissible A* + CCW funnel `find_path`), budgeted per-tick replanning on target/mesh/obstacle changes, reciprocal predictive local avoidance with right-hand symmetry breaking, steering-only vs. surface-clamped transform integration, `E-NAV` error catalog entry, built-in assertions (`nav::all_arrived`, `nav::no_overlap`, `nav::on_navmesh`), and `m5::nav_mesh_pathfinding_crowd_and_snapshot` cross-architecture determinism gate.
- **Clean-Room Deterministic 3D Physics (`scrim-physics`):**
  - Reflected ECS components, resources, and events (`RigidBody`, `BodyKind`, `Collider`, `ShapeKind`, `CharacterController`, `PhysicsConfig`, `PhysicsTelemetry`, `ContactEvent`) inspectable via `scrim describe`, overridable via `[sim.set]`, and bit-exact across `Sim::try_snapshot()` / `Sim::restore()`.
  - Exact narrowphase solvers for all 6 Sphere / Oriented Box (3D SAT with Sutherland–Hodgman face clipping and closest-edge contacts) / Capsule (exact exterior & interior box depth) pairs plus cancellation-safe analytic `ray_sphere`, `ray_box`, and `ray_capsule` intersections.
  - Sorted X-axis Sweep-and-Prune broadphase, substepped Projected Gauss–Seidel sequential-impulse linear/translational rigid-body solver (restitution, Coulomb friction, Baumgarte stabilization, kinematic bodies, sensor triggers, layer/mask filtering, optional analytic `floor_y`, true post-step penetration telemetry), and swept `CharacterController` (anti-tunneling linear sweeps, collide-and-slide along walls/ramps/overhangs, slope limits, curb/stair step-up, jump, ceiling stop, swept sensor detection).
  - Read-only spatial queries (`raycast_world`, `overlap_aabb`, `overlap_sphere`), `E-PHYSICS` error catalog entry, built-in physics assertions (`physics::max_penetration`, `physics::all_grounded`), and `m5::physics_deterministic_world_and_snapshot` cross-architecture determinism gate.
- **Optional Warm Vast.ai GPU Rendering Helper (`scripts/vast_gpu.py`, `docs/GPU_WORKFLOW.md`):**
  - On-demand hardware Vulkan rendering lifecycle helper (`offers`, `up`, `status`, `render`, `down`) with isolated instance-receipt safety, secret-excluding `rsync`, and offline unit tests in CI.

## [0.1.0-alpha.1] - 2026-12-26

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
