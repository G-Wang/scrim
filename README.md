# Scrim

[![CI](https://github.com/G-Wang/scrim/actions/workflows/ci.yml/badge.svg)](https://github.com/G-Wang/scrim/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.100.0](https://img.shields.io/badge/rust-1.100.0-orange.svg)](rust-toolchain.toml)

**A bit-exact, cross-architecture deterministic simulation engine in Rust — built for coding agents, not humans.**

> *Scrim* (n.): in theater, a translucent screen that separates the visible illusion from the machinery behind it; in games, a practice run.

> [!NOTE]
> **Early Alpha (`v0.1.0-alpha.1`):** The deterministic math kernel, headless ECS/schedule/snapshot/scene/fuzzing core, clean-room 3D physics, navmesh, skeletal animation/IK, spatial chunk-streaming, 48 kHz deterministic audio, deterministic UI (`scrim-ui`), CPU-only Render IR (`scrim-render-ir`), glTF 2.0 importer (`scrim-gltf`), opt-in Tier-3 companion crate (`scrim-kit`), agent CLI + live loopback JSON-RPC/MCP control protocol, headless 3D PBR v2 visual verification stack (HDR post-FX, skinning, 32-light point capacity, 2-split CSM atlas, directional sun light filters/gobos, LTC area lights, planar reflections, baked octahedral HDR reflection probes, depth-aware screen-space refraction, `SurfaceShader`, world-space linear `SurfaceFieldConfig`, lightmaps, L1 irradiance), opt-in desktop `scrim-platform`, and zero-bundler Three.js `Frame` viewer are implemented and verified. Public APIs may change before `1.0`.

Scrim separates deterministic world simulation (`sim`) from visual/audio presentation (`view`) and wraps every invariant, schedule edge, replay, structural diff, fuzz shrinker, and headless 3D render check into a tight, machine-inspectable JSON CLI loop designed for autonomous coding agents.

[**What can I build with Scrim?**](docs/GAME_GUIDE.md) Choose a game task, find a working example and check the result.

## Showcase

**Dexterity** · Watch the thumb return the coin beneath the fingers. The two views show the same roll. The pen pass uses the same five-finger rig.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/showcase/knuckle-roll.jpg">
    <img src="docs/showcase/knuckle-roll.gif" width="480" alt="Synchronized views of a coin rolling across four knuckles and returning on the thumb beneath the palm">
  </picture>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/showcase/pen-pass.jpg">
    <img src="docs/showcase/pen-pass.gif" width="288" alt="A teal pen passes between adjacent fingers and back again">
  </picture>
</p>

Scrim poses, skins and renders the hand. The external study supplies the hand model, motion and prop physics. [How it works and what you can run](docs/SHOWCASE.md#dexterity)

## Why Scrim?

Most game engines optimize for GUI editors, visual node graphs, and manual playtesting. Coding agents work best with the opposite:

- **Bit-exact cross-platform determinism:** Identical simulation hashes across **Linux (`x86_64`, `arm64`), macOS (`arm64`), and Windows (`x86_64`)** — and between `dev` and `release` builds — verified on every pull request (`clippy.toml` bans platform `libm`, `mul_add`, native float `min`/`max`/`clamp`, and lane-divergent SIMD reductions).
- **Closed-loop headless & visual verification:** Run thousands of fixed-timestep ticks, assert domain and 3D visual invariants (failing loudly on zero samples or zero matched entities), automatically shrink failing fuzz seeds via `ddmin`, and render headless 3D frames across Vulkan/Lavapipe (Linux), Metal (macOS), and DX12/WARP (Windows) without a discrete GPU.
- **Zero-guess introspection:** Query every component, resource, event, command, numeric `[lo..=hi]` range, unit, system access rule, schedule edge, and CLI verb as structured JSON (`describe --game game.toml`).
- **Prescriptive diagnostics:** Stable `E-*` error codes identify the exact offending path, tick, and valid fix. Every workspace crate enforces `#![forbid(unsafe_code)]` and zero process-wide or thread-local mutable globals.

## Agent Closed-Loop Architecture

```mermaid
flowchart LR
    Agent["Coding Agent / CLI"] --> Describe["describe --game game.toml (JSON Schema)"]
    Agent --> Sim["scrim-core Sim (x86_64 == arm64)"]
    Sim --> Verify["test / diff / fuzz + ddmin shrinker"]
    Sim -->|"&Sim read-only"| IR["scrim-render Render IR (ir_hash + AABBs)"]
    IR --> Inspect["inspect (CPU-only geometry JSON)"]
    IR --> Clip["clip (Headless wgpu PBR + VisualCheck)"]
    Clip --> ImgDiff["img-diff (PSNR / MAE / Heatmap)"]
    Verify -->|"JSON E-* diagnostics"| Agent
    Inspect -->|"JSON bboxes"| Agent
    Clip -->|"JSON E-INVARIANT + PNG sheet"| Agent
```

## What Agent Output Looks Like

Running `scrim-sandbox clip` on a scenario with planted visual bugs (`examples/sandbox/scenarios/visual_bugs.toml`):

```bash
cargo run --locked -p scrim-sandbox -- clip examples/sandbox/scenarios/visual_bugs.toml \
  --at 0,60 --width 240 --height 135 --backend software \
  --out .scrim-out/visual-bugs.png \
  --check grounded:rover_0:0.0:0.05 \
  --check no_overlap:rover_0:beacon_pillar:0.0
```

still writes the contact sheet for inspection, exits non-zero, and emits structured JSON pinning down the exact tick, instance, and geometry violation (abbreviated for readability; full output also includes `adapter`, `frames`, `max_tick`, and `viewport`):

```json
{
  "ok": false,
  "code": "E-INVARIANT",
  "scenario": "examples/sandbox/scenarios/visual_bugs.toml",
  "seed": 7,
  "sim_hash": "77fbb4c348f05acd",
  "contact_sheet": { "path": ".scrim-out/visual-bugs.png", "width": 502, "height": 165 },
  "checks": [
    {
      "spec": "grounded:rover_0:0.0:0.05",
      "passed": false,
      "first_failed_tick": 0,
      "detail": "tick 0: instance \"rover_0\" (id=100) is floating 0.8500m above ground_y=0.000 (world_aabb.min.y=0.8500, max_gap=0.0500)"
    },
    {
      "spec": "no_overlap:rover_0:beacon_pillar:0.0",
      "passed": false,
      "first_failed_tick": 0,
      "detail": "tick 0: \"rover_0\" (id=100, aabb=[-0.36,0.85,-0.86]..[1.58,1.65,1.31]) overlaps \"beacon_pillar\" (id=2, aabb=[-0.75,0.00,-0.75]..[0.75,3.20,0.75]) with margin=0.0000"
    }
  ]
}
```

## Crate Map

| Crate / Path | Role | Key Guarantees |
| --- | --- | --- |
| [`crates/scrim-math`](crates/scrim-math) | Deterministic scalar transcendentals (`dmath`), canonical float bits, FNV-1a hashing, seeded RNG streams, 3D spatial math (`glam/scalar-math`) | `#![forbid(unsafe_code)]`, bit-exact `x86_64 == arm64` |
| [`crates/scrim-core`](crates/scrim-core) | `reflect!` / `reflect_enum!`, sparse-set ECS (including conditional `reads_if_registered` / `writes_if_registered` / `can_read` / `can_write`), windowed events (including conditional `emits_if_registered` / `can_emit`), TOML schedule DAG (including `[[order]]` / `App::order_tick` / `Overrides::order` edges for already-scheduled plugins), atomic `SCRSNAP2`/`SCRSNPT2` schema-checked snapshots (`Sim::layout_id()` / `World::layout_id()`), structural diff, invariants, hash-invisible host observers, `ddmin` monkey fuzzer | Zero GPU/window deps, zero globals, DoS-safe `DecodeLimits` |
| [`crates/scrim-physics`](crates/scrim-physics) | Clean-room deterministic 3D rigid-body physics (`PLUGIN` linear + opt-in `ANGULAR_PLUGIN` 6-DOF + opt-in replay-safe `SUBSTEP_CONTACTS_PLUGIN` / `SubstepContactEvent` + opt-in `CONSTRAINTS_PLUGIN` / `DistanceConstraint` rope/rod/pin constraints, Sphere/OBB-SAT/Capsule/Cylinder narrowphase, exact continuous `sweep_capsule_sphere` TOI, SAP broadphase, PGS impulse solver, tooling-only `ContactImpulseTrace` & `ConstraintTrace`), swept character controller (slide, slopes, step-up), spatial queries | Headless-only, zero globals, hash-invisible observers, snapshot/diff safe, bit-exact `x86_64 == arm64` |
| [`crates/scrim-nav`](crates/scrim-nav) | Clean-room multi-level 3D voxel heightfield navmesh builder, deterministic A* + funnel string-pulling (with bounded portal-keyed dynamic-obstacle routing and multi-polygon wall sealing), nav raycast/surface clamping, dynamic obstacles, reciprocal local avoidance, and controlled mid-route braking (`NavAgent::request_stop` / `NavAgentStatus::Stopping`) | Headless-only, opaque snapshot-persisted `NavMesh`, bit-exact `x86_64 == arm64` |
| [`crates/scrim-anim`](crates/scrim-anim) | Clean-room flat topological skeletons, keyframe clip blending/root motion/markers, analytical 2-bone IK (including fixed, paired rigid-grip via `solve_two_bone_paired_socket_ik`, and reach-pivoting rigid socket IK), clamped look-at, spring bones, skin palettes, and motion-quality telemetry (including `MotionAnalyzer::analyze_joint_angles`, `measure_joint_angles`, and `analyze_angular_motion`) | Headless-only, opaque snapshot-persisted `AnimLibrary` & `AnimPoseStore`, bit-exact `x86_64 == arm64` |
| [`crates/scrim-stream`](crates/scrim-stream) | Clean-room predictive spatial chunk streaming, hysteresis rings, budgeted per-tick commits, LRU memory eviction, binary checkpoints, and streaming QA detectors | Headless-only, zero OS threads/IO, opaque snapshot-persisted `StreamStore`, bit-exact `x86_64 == arm64` |
| [`crates/scrim-audio`](crates/scrim-audio) | Clean-room `48_000` Hz / `256`-sample zero-alloc block mixer, voice governance, click-free 5 ms declick tails, PCM16 LE WAV export, `SAUD` checkpoints, and ITU-R BS.1770-4 LUFS/signal QA | Headless-only, zero OS audio devices/threads/`thread_local!`, hash-invisible `AudioCursor`, bit-exact `x86_64 == arm64` |
| [`crates/scrim-ui`](crates/scrim-ui) | Clean-room deterministic UI layout (`Column`/`Row`/`Stack`/`Grid`), 12 widgets, opt-in caller-supplied `R8` `GlyphAtlas` & per-glyph metrics (`advance`/`bearing`/`baseline`/non-integer scale), dirty-flag GPU-ready `UiDisplayList`, software RGBA8 rasterizer + PNG I/O, 6-way focus nav, `SUID` v1/v2 checkpoints, and WCAG 2.1 QA | Headless-only, zero-alloc steady-state paint/wrap-hit, zero OS font discovery/parsers or GPU/window deps, 3 control methods & 7 non-vacuous assertions, bit-exact `x86_64 == arm64` |
| [`crates/scrim`](crates/scrim) | Agent-first JSON CLI (`help`, `describe`, `run`, `ctl`, `attach`, `test`, `replay`, `diff`, `fuzz`, `plot`), live loopback JSON-RPC & MCP stdio control (`--serve` / `--mcp`), `Game` host, bare `scrim` runner delegation via `game.toml` | Zero globals, loopback-only control, symlink/path-traversal safe |
| [`crates/scrim-render-ir`](crates/scrim-render-ir) | Pure CPU-only typed Rust Render IR (`Frame`, `Frame::clear_for_reuse`/`reset_from_sim`, `TextureData::with_mips`/`resident_byte_size`, `Frame::texture_budget`/`TextureBudget`, `Frame::custom_mesh_budget`/`CustomMeshBudget`/`retain_referenced_custom_meshes`/`CustomMeshTrim`, `Frame::surface_shader_budget`/`retain_referenced_surface_shaders`, `PreparedFrame`, `OwnedPreparedFrame`, `PreparedSkinStats`, `Material`, `TransmissionConfig`, `DirectionalLightFilter`, `SurfaceFieldConfig`, `PostFxConfig`, `ReflectionProbeData`/`ReflectionProbeConfig`, `ir_hash`), deterministic procedural/lofted meshes (convex fan & opt-in planar concave `LoftCapMode::EarClip` caps), prevalidated CPU LBS/DQS skinning, deterministic CPU GGX octahedral probe prefiltering, and `SurfaceShaderData` / `SurfaceShaderBudget` preflight validation | Zero GPU/window/PNG/CLI deps, `#![forbid(unsafe_code)]`, `wasm32`-clean, re-exported identically by `scrim-render` |
| [`crates/scrim-render`](crates/scrim-render) | Full Render IR re-exports (`scrim-render-ir`), headless `wgpu` PBR + 3×3 PCF shadows (with opt-in 2-split CSM atlas, directional sun light filters/gobos, & shadow diagnostics) + analytic sky, opt-in stateless 4× hardware MSAA (`PostFxConfig::msaa_samples = 1 \| 4`, SDR + HDR, `alpha_to_coverage_enabled = false`, `min(d0..d3)` depth resolve, 4× highlight parity, automatic VRAM release on `4× -> 1×`, `msaa_4x_supported` / `msaa_4x_fallback_reason` & `FrameRenderingTelemetry::{msaa_samples, msaa_fallback_reason}`), stateless baked octahedral HDR reflection-probe IBL (`Renderer::bake_reflection_probe`), opt-in depth-aware HDR screen-space refraction & Beer–Lambert depth absorption (`Material::transmission` / `TransmissionConfig::with_attenuation_distance`), pre-frame built-in pass & `SurfaceShader` warming (`Renderer::warm_passes` / `warm_passes_for_size` / `warm_surface_shaders` + `PassWarmStats` / `SurfaceShaderWarmStats` + `FrameRenderStats::pass_setup` & `CpuTimingBreakdown` setup/compile attribution), opt-in isolated headless pixel picking (`Renderer::pick_visible_instance*` -> `Option<PixelHit>` evaluating main-pass `alpha_cutoff` & `SurfaceShader` cutouts), and shared world-space `SurfaceFieldConfig` (`SurfaceInput.field`), PNG/contact sheets, `VisualCheck`, `render_verbs!` | Optional `gpu` and `cli` features (CPU-only IR/inspect build supported) |
| [`crates/scrim-gltf`](crates/scrim-gltf) | Clean-room glTF 2.0 / GLB static & skinned mesh, PBR material, PNG (and opt-in pure-scalar integer ITU-T T.81 JPEG) texture, topological skeleton, and animation clip importer (including narrow `KHR_mesh_quantization` quantized-`TANGENT` validation with explicit cotangent-frame warnings) | Tier-3 opt-in (`anim` + `render` via `scrim-render-ir`, opt-in `jpeg`), `#![forbid(unsafe_code)]`, `wasm32`-clean |
| [`crates/scrim-kit`](crates/scrim-kit) | Opt-in Tier-3 companion crate (`default = []`) with independent features: `qa` (deformed-vertex `PointSdfClearanceAccumulator`), `physics-handoff` (reflected skeleton → dynamic rigid-body release), `rig-helpers` (landmark-to-pad consistency & stale-pad drift audit), and `surface-presets` (validated pure-WGSL wet-stone, water, brushed-metal, forge-glow presets) | Pure CPU, zero GPU/window/UI runtime deps, `#![forbid(unsafe_code)]`, `wasm32`-clean, bit-exact `x86_64 == arm64` |
| [`crates/scrim-platform`](crates/scrim-platform) | Opt-in standalone desktop presentation workspace (`LiveSession`, `FixedStepClock::alpha`, `ExtractContext`, per-tick `step_*_observing`, serial `DesktopRunner` / `with_context` / `with_renderer_init` / `with_scene_scale` / `with_pointer_capture` / `run_desktop` + opt-in bounded 2-slot `OverlappedDesktopRunner` (`with_scene_scale`, `with_pointer_capture`) / `OverlappedRenderPipeline` (`with_scene_scale`) behind `window`, and `UiOverlayRenderer` + `composite_ui_on_image` + `OverlappedRenderPipeline` behind `ui`) reusing `Renderer::from_device` / `render_to_view_prepared_paced` and exporting `InputRecord` | Excluded from root workspace (zero `winit` in core or `ui`-only builds; zero `scrim-ui` in `default`/`window`-only builds), `#![forbid(unsafe_code)]`, display-free default & `ui` offscreen tests, `30/40/45/60/120/144 Hz` observer parity + `40/42/45/60/120/144 Hz` smooth alpha + bit-exact overlapped HUD lockstep + native-res HUD with lower 3D `with_scene_scale` + `Locked -> Confined -> None` relative pointer capture (zero IR/hash impact) |
| [`examples/sandbox`](examples/sandbox) | Zero-asset 3D courtyard showcase (`scrim-sandbox`) with clean and planted-bug scenarios | Demonstrates full `sim -> view` + visual invariant closed loop |
| [`examples/outside`](examples/outside) | Standalone out-of-tree Cargo workspace (`outpost-scrim`) excluded from root workspace | Proves external games build, lint, and delegate cleanly |
| [`examples/web-three`](examples/web-three) | Optional zero-bundler Three.js `Frame` viewer (with native-only WGSL custom-surface key/hash/`surface_params` inspector & deltas) + excluded `wasm32-unknown-unknown` `cdylib` (`examples/web-three/wasm`) | Zero JS/Node deps in core workspace, zero WASM host imports, bit-exact `InputRecord` replay parity |
| [`xtask`](xtask) | Unified workspace gate (`verify`, `ip-check`, `hash`, `hash-diff`) | Clean-room checks + cross-arch canonical digest diffing |

**Optional HDR depth priming.** [Headroom Z](docs/HEADROOM_Z.md) can reduce hidden shading in scenes with heavy overdraw. It starts off everywhere. After profiling, desktop games can call `renderer.set_depth_priming_enabled(true)` in `with_renderer_init` before warming. Check sparse scenes and compare final images too.

**Area lights.** [Horizon Ring](docs/HORIZON_RING.md) derives the LTC clipping schedule for rectangular lights. It runs automatically. The guide includes a hardware timing test and an optional Lean check.

## Quickstart

### Prerequisites

- **Rust `1.100.0`** (automatically picked up by `rustup` via [`rust-toolchain.toml`](rust-toolchain.toml), with `rustfmt` and `clippy`).
- **Headless 3D tests on Linux (no hardware GPU needed):** install Mesa Lavapipe software Vulkan:
  ```bash
  sudo apt-get update && sudo apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers
  ```
  Use Ubuntu 24.04 with Mesa 25.2+ as the Linux software rendering baseline. On older hosts, see [choosing a Vulkan driver](docs/GPU_WORKFLOW.md#local-linux-vulkan) before diagnosing a normal-map test failure.

  The optional Debian [`.devcontainer/`](.devcontainer) includes Rust `1.100.0` and Lavapipe. Its Mesa version may differ from CI. On **macOS / Windows**, pass `--backend auto` to `clip` to use Metal / DX12 / Vulkan.
- **First build note:** The initial cold compile linking `scrim-render` (`wgpu`/`naga`/`ash` at `opt-level = 3`) takes ~2 minutes; subsequent incremental builds and Lavapipe captures take ~1 second.

### Run Verification & Examples

```bash
# 1. Full workspace verification (ip-check, fmt, clippy, rustdoc -D warnings, tests, determinism self-check)
cargo xtask verify

# Optional bare WebAssembly smoke test for scrim-core (Node.js, no JS bindings)
# System and range-check durations report zero here. Tick counts and checks still work.
rustup target add wasm32-unknown-unknown
cargo xtask wasm-check

# 2. Run the 3D courtyard sandbox determinism suite (30Hz/60Hz, serial/parallel, replay, snapshot)
cargo run --locked -p scrim-sandbox -- test examples/sandbox/scenarios/courtyard.toml

# 3. Capture a headless 3D contact sheet and verify 9 visual invariants (writes into gitignored .scrim-out/)
cargo run --locked -p scrim-sandbox -- clip examples/sandbox/scenarios/courtyard.toml \
  --frames 4 --width 320 --height 180 --cols 2 --backend software \
  --out .scrim-out/courtyard.png \
  --inspect-out .scrim-out/courtyard-inspect.json \
  --check not_blank \
  --check motion \
  --check visible:rover_0:0.5:unclipped \
  --check visible:rover_1:0.25:unclipped \
  --check visible:beacon_pillar:0.5:unclipped \
  --check grounded:rover*:0.0:0.02 \
  --check no_overlap:rover_0:beacon_pillar:0.1 \
  --check no_overlap:rover_0:rover_1:0.1 \
  --check no_overlap:rover_0:energy_shield:0.1

# 4. Run the standalone out-of-tree workspace tests & bare scrim CLI delegation
cargo test --manifest-path examples/outside/Cargo.toml --locked
cargo run --locked -p scrim -- test examples/outside/scenarios/smoke.toml

# 5. Emit canonical cross-architecture determinism hashes
cargo xtask hash --out .scrim-out/hashes.json
```

### For Coding Agents

Start by reading [`skills/scrim/SKILL.md`](skills/scrim/SKILL.md) — a self-contained engineering manual covering workspace templates, `reflect!`, `Ctx`/`scrim-math` APIs, declarative TOML scenarios, `scrim-physics` rigid bodies & character controllers, `scrim-nav` navmesh pathfinding & steering, `scrim-anim` skeletal animation & IK, `scrim-stream` spatial chunk streaming & QA detectors, `scrim-audio` deterministic 48 kHz mixing & signal QA, `scrim-ui` deterministic UI layout, display lists & WCAG 2.1 QA, `scrim-render` scene extraction, `--check` visual invariant syntax, and `E-*` error recovery. Always run `describe --game <path/to/game.toml>` before editing scenarios or systems.

## Milestone Roadmap

Scrim is developed incrementally in clean, verified pull requests:

| Milestone | Scope | Verification Gate | Status |
| --- | --- | --- | --- |
| **M0** | Workspace foundation, `xtask`, clean-room gate, cross-arch CI, devcontainer | `cargo xtask verify` + `x86_64`/`arm64` hash diff | Done |
| **M1** | `scrim-math`: deterministic math kernel + SIMD/libm clippy bans | 150k-op cross-arch bit-exact digest | Done |
| **M2** | `scrim-core`: ECS, `reflect!`, TOML schedule DAG, snapshots, replay, invariants, `ddmin` shrinker | Standalone tests + 10k-tick cross-arch fuzz parity | Done |
| **M3** | `scrim` CLI, `describe`, out-of-tree workspace smoke test, `SKILL.md` v1 | Fresh coding agent builds & verifies a headless sim from `SKILL.md` alone | Done |
| **M4** | `scrim-render`: typed Rust Render IR + headless Lavapipe/GPU PBR + visual invariants + 3D sandbox | Headless visual closed-loop fix in CI + real-GPU parity verification | Done |
| **M5a** | `scrim-physics`: clean-room linear 3D rigid bodies, Sphere/OBB-SAT/Capsule narrowphase, swept character controller, spatial queries | Solver/narrowphase tests + mid-run snapshot parity + `x86_64 == arm64` hash gate | Done |
| **M5b** | `scrim-nav`: clean-room multi-level 3D voxel navmesh, A* + funnel, dynamic obstacles, local avoidance | Multi-level voxel/query/crowd tests + opaque snapshot parity + `x86_64 == arm64` hash gate | Done |
| **M5c** | `scrim-anim`: clean-room flat skeletons, clip blending/root motion/markers, analytical 2-bone IK, look-at, spring bones, motion QA telemetry | Kinematics/IK/spring/motion-QA tests + opaque snapshot parity + `x86_64 == arm64` hash gate | Done |
| **M5d** | `scrim-stream`: clean-room predictive spatial chunk streaming, hysteresis rings, budgeted commits, LRU eviction, binary checkpoints, streaming QA | Residency/budget/QA/checkpoint tests + opaque snapshot parity + `x86_64 == arm64` hash gate | Done |
| **M6a** | `scrim-audio`: clean-room 48 kHz / 256-sample zero-alloc block mixer, voice governance, click-free declick tails, WAV export, `SAUD` checkpoints, ITU-R BS.1770-4 LUFS/signal QA | DSP/zero-alloc/WAV/QA/checkpoint tests + hash-invisible `AudioCursor` + 4-way cross-OS hash gate | Done |
| **M6b** | `scrim-ui`: clean-room deterministic UI layout, dirty-flag display-list pipeline, software rasterizer, focus nav, `SUID` checkpoints, WCAG QA | Layout/zero-alloc/focus/QA/checkpoint tests + 4-way cross-OS hash gate | Done |
| **M7a** | Declarative TOML scenes & prefabs (`[sim] scene`, `describe scene`) and live loopback JSON-RPC / MCP stdio control (`--serve`, `--mcp`, `ctl`, `attach`) | Atomic scene validation, loopback/confinement/framing/MCP tests + 4-way cross-OS hash gate | Done |
| **M7b** | Optional standalone `examples/web-three` lightweight Three.js `Frame` viewer (`wasm32-unknown-unknown` `Sim` → `Frame`, lossless timeline scrubber, `InputRecord` export/replay, zero core JS deps) | Zero-import WASM ABI & replay hash parity in CI + native `Sim::replay` tests | Done |
| **M7c** | `scrim-render` v2: extended PBR channels (normal/MR/emissive/`alpha_cutoff`), shared linear HDR + depth post-FX, `SkinPalette` vertex skinning, LTC area lights, planar reflections, `SurfaceShader`, lightmaps, L1 irradiance | PBR/HDR/skinning pixel-QA gates + cross-platform visual parity | Done |
| **M8** | `scrim-gltf` importer, soft tissue / contact shading, `scrim-platform` desktop host, `scrim-render-ir` extraction (`#179`), `scrim-render` pass modularization (`#180`), opt-in Tier-3 `scrim-kit` (`#181`) | Cross-arch 4-OS hash parity + WebGPU downlevel budget gates | In Progress |

## Documentation

- [Game development by task](docs/GAME_GUIDE.md) — Connect engine features to gameplay, visuals and debugging.
- [Mesh cache keys](docs/MESH_KEYS.md) — Measure CPU work for changing geometry and check the byte order used by the cache.
- [`skills/scrim/SKILL.md`](skills/scrim/SKILL.md) — Self-contained coding-agent skill and API quick reference.
- [`skills/scrim-lean-perf/SKILL.md`](skills/scrim-lean-perf/SKILL.md) — From a slow game to a Lean proof, a tested implementation and an end-to-end comparison.
- [`skills/scrim-photoskin/SKILL.md`](skills/scrim-photoskin/SKILL.md) — Optional model-agnostic image-guided surface authoring, PBR baking / `SurfaceFieldConfig` multi-state look-dev, and blind visual judging workflow.
- [`skills/scrim-steward/SKILL.md`](skills/scrim-steward/SKILL.md) — Engine stewardship mantra, triage rubric, and adversarial PR review playbook for engine maintainers.
- [`AGENTS.md`](AGENTS.md) — Repository engineering contract, stewardship mantra, and verification workflow.
- [Angular contact solver](docs/CONTACT_PLAN.md) — Which quantities can be reused across sweeps, with a proof and a stack convergence experiment.
- [`docs/DESIGN.md`](docs/DESIGN.md) — Determinism contract, `sim`/`view` isolation, and error codes.
- [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md) — Optional warm Vast.ai GPU helper for high-resolution hardware Vulkan clips.
- [`examples/sandbox/README.md`](examples/sandbox/README.md) — 3D courtyard sandbox and visual CLI walkthrough.
- [`examples/outside/README.md`](examples/outside/README.md) — Standalone out-of-tree game workspace example.
- [`examples/web-three/README.md`](examples/web-three/README.md) — Optional zero-bundler Three.js `Frame` viewer & `wasm32` bridge.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Branching rules, adversarial review gate, and CI checks.
- [`SECURITY.md`](SECURITY.md) — Security boundaries and private vulnerability reporting.
- [`CHANGELOG.md`](CHANGELOG.md) — Release history.
- [`THIRD_PARTY.md`](THIRD_PARTY.md) — Clean-room published algorithms and license notices.

## License

Dual-licensed under either of:
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))
- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
