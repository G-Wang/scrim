# Scrim

[![CI](https://github.com/G-Wang/scrim/actions/workflows/ci.yml/badge.svg)](https://github.com/G-Wang/scrim/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust 1.100.0](https://img.shields.io/badge/rust-1.100.0-orange.svg)](rust-toolchain.toml)

**A bit-exact, cross-architecture deterministic simulation engine in Rust — built for coding agents, not humans.**

> *Scrim* (n.): in theater, a translucent screen that separates the visible illusion from the machinery behind it; in games, a practice run.

> [!NOTE]
> **Early Alpha (`v0.1.0-alpha.1`):** All M0–M8 crates are implemented — deterministic math/ECS/CLI core, clean-room 3D physics, navmesh, animation/IK, chunk streaming, audio, UI, glTF 2.0 importer, opt-in `scrim-kit`, CPU-only Render IR (`scrim-render-ir`), headless PBR/HDR `scrim-render`, opt-in desktop `scrim-platform`, and the zero-bundler Three.js `Frame` viewer. The CPU simulation, `scrim-gltf`, `scrim-kit`, and `scrim-render-ir` crates are verified across `62` determinism goldens, while CLI, GPU rendering, `scrim-platform`, `examples/outside`, and `examples/web-three` are covered by dedicated workspace tests and on-demand CI jobs. Public APIs may change before `1.0`.

Scrim separates deterministic world simulation (`sim`) from visual/audio presentation (`view`) and wraps every invariant, schedule edge, replay, structural diff, fuzz shrinker, and headless 3D render check into a tight, machine-inspectable JSON CLI loop designed for autonomous coding agents.

[**What can I build with Scrim?**](docs/GAME_GUIDE.md) Choose a game task, find a working example, and check the result.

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

- **Bit-exact cross-platform determinism:** Identical simulation and Render IR hashes across **Linux (`x86_64`, `arm64`), macOS (`arm64`), and Windows (`x86_64`)** — and between `dev` and `release` builds — checked against `62` determinism goldens in `dev` by `cargo xtask verify` (unit-test goldens + double-run self-check), exported via `cargo xtask hash` (compared with `cargo xtask hash-diff`), and checked for `dev == release` and 4-OS parity in on-demand CI (`run-ci` / `workflow_dispatch`), with [`clippy.toml`](clippy.toml) banning platform `libm`, `mul_add`, native float `min`/`max`/`clamp`, and lane-divergent SIMD reductions.
- **Closed-loop headless & visual verification:** Run thousands of fixed-timestep ticks, assert domain and 3D visual invariants (failing loudly on zero samples or zero matched entities), automatically shrink failing fuzz seeds via `ddmin`, and render headless 3D frames across Vulkan/Lavapipe (Linux), Metal (macOS), and DX12/WARP (Windows) without a discrete GPU.
- **Zero-guess introspection:** Query every component, resource, event, command, numeric `[lo..=hi]` range, unit, system access rule, schedule edge, and CLI verb as structured JSON (`describe --game game.toml`).
- **Prescriptive diagnostics:** Stable `E-*` error codes identify the exact offending path, tick, and valid fix. Every workspace crate enforces `#![forbid(unsafe_code)]`, and every simulation, render, and host crate enforces zero process-wide or thread-local mutable globals.

## Agent Closed-Loop Architecture

```mermaid
flowchart LR
    Agent["Coding Agent / CLI"] --> Describe["describe --game game.toml (JSON Schema)"]
    Agent --> Sim["scrim-core Sim (x86_64 == arm64)"]
    Sim --> Verify["test / diff / fuzz + ddmin shrinker"]
    Sim -->|"&Sim read-only"| IR["scrim-render-ir Render IR (ir_hash + AABBs)"]
    IR --> Inspect["inspect (CPU-only geometry JSON)"]
    IR --> Clip["clip (Headless wgpu PBR + VisualCheck)"]
    Clip --> ImgDiff["img-diff (PSNR / MAE / Heatmap)"]
    Verify -->|"JSON E-* diagnostics"| Agent
    Inspect -->|"JSON bboxes"| Agent
    Clip -->|"JSON E-INVARIANT + PNG sheet"| Agent
```

## What Agent Output Looks Like

Running `scrim-sandbox clip` on a scenario with planted visual bugs ([`examples/sandbox/scenarios/visual_bugs.toml`](examples/sandbox/scenarios/visual_bugs.toml)):

```bash
cargo run --locked -p scrim-sandbox -- clip examples/sandbox/scenarios/visual_bugs.toml \
  --at 0,60 --width 240 --height 135 --backend software \
  --out .scrim-out/visual-bugs.png \
  --check grounded:rover_0:0.0:0.05 \
  --check no_overlap:rover_0:beacon_pillar:0.0
```

still writes the contact sheet for inspection, exits non-zero, and emits structured JSON pinning down the exact tick, instance, and geometry violation (abbreviated for readability; full output also includes `adapter`, `frames`, `max_tick`, `viewport`, `contact_sheet.pixel_hash`, and per-check fields such as `check` and `checked_samples`):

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

## Architecture & Crate Map

Scrim keeps core simulation headless, stateless, and free of cross-domain coupling (for full API signatures and feature flags, see [`skills/scrim/SKILL.md`](skills/scrim/SKILL.md) and [`CHANGELOG.md`](CHANGELOG.md)):

### Tier 1 — Core Deterministic Simulation & Native CLI

Pure headless simulation crates (`wasm32`-clean, zero mutual domain dependencies, zero OS/GPU deps, bit-exact `x86_64 == arm64`; all 8 gated on `wasm32-unknown-unknown` via `cargo xtask wasm-check`) plus the native agent CLI host:

| Crate | Role | Key Guarantees |
| --- | --- | --- |
| [`crates/scrim-math`](crates/scrim-math) | Scalar transcendentals (`dmath`), canonical float bits, FNV-1a hashing, seeded RNGs, 3D spatial math & analytic SDFs | `#![forbid(unsafe_code)]`, `wasm32`-clean, bit-exact |
| [`crates/scrim-core`](crates/scrim-core) | `reflect!` / `reflect_enum!`, sparse-set ECS, windowed events, TOML schedule DAG, `SCRSNAP2` schema-checked snapshots (`layout_id()`), diff, invariants, `ddmin` fuzzer | Zero GPU/window deps, zero globals, DoS-safe `DecodeLimits` |
| [`crates/scrim-physics`](crates/scrim-physics) | 3D rigid-body physics (linear `PLUGIN`, opt-in 6-DOF `ANGULAR_PLUGIN`, substep contacts, XPBD distance constraints), swept character controller, continuous capsule-vs-sphere TOI sweep & raycasts | Headless-only, hash-invisible observers, snapshot/diff safe |
| [`crates/scrim-nav`](crates/scrim-nav) | Multi-level 3D voxel navmesh builder, deterministic A* + funnel & obstacle-aware routing, bounded clearance lookup (`nearest_clear_point`), reciprocal avoidance, controlled mid-route braking (`request_stop`) | Headless-only, opaque snapshot-persisted `NavMesh` |
| [`crates/scrim-anim`](crates/scrim-anim) | Flat topological skeletons, clip blending/root motion, analytical 2-bone & paired/pivoting/swing-bounded socket IK, look-at, spring bones, retargeting/contact solver, `MotionAnalyzer` QA | Headless-only, opaque snapshot-persisted `AnimLibrary` & `AnimPoseStore` |
| [`crates/scrim-stream`](crates/scrim-stream) | Predictive spatial chunk streaming, hysteresis rings, budgeted commits, LRU eviction, binary checkpoints, hitch/pop-in/thrash QA | Headless-only, zero OS threads/IO, snapshot-persisted `StreamStore` |
| [`crates/scrim-audio`](crates/scrim-audio) | `48_000` Hz / `256`-sample zero-alloc block mixer, voice governance, click-free tails, WAV export, `SAUD` checkpoints, ITU-R BS.1770-4 LUFS/signal QA | Headless-only, zero OS audio devices, hash-invisible `AudioCursor` |
| [`crates/scrim-ui`](crates/scrim-ui) | Deterministic UI layout & 12 widgets, opt-in `R8` `GlyphAtlas`, dirty-flag `UiDisplayList`, software RGBA8 rasterizer, 6-way focus nav, `SUID` checkpoints, WCAG 2.1 QA | Headless-only, zero-alloc steady-state paint, zero OS font parsers |
| [`crates/scrim`](crates/scrim) | Agent JSON CLI (`help`, `describe`, `run`, `test`, `replay`, `diff`, `fuzz`, `plot`, `perf`, `metrics`, `ctl`, `attach`), loopback JSON-RPC (`--serve`) & MCP (`--mcp`), runner delegation | Native host, zero globals, loopback-only control |

### Tier 2 — Stateless Presentation & Opt-In Desktop Host

| Crate | Role | Key Guarantees |
| --- | --- | --- |
| [`crates/scrim-render-ir`](crates/scrim-render-ir) | Pure CPU Render IR (`Frame`, `PreparedFrame`, `Material`, `PostFxConfig`, `SurfaceShaderData`, `SurfaceFieldConfig`, `ReflectionProbeData`, `ir_hash`), lofted meshes, CPU LBS/DQS skinning, pre-validation texture/mesh/shader budgets | Zero GPU/window/PNG/CLI deps, `wasm32`-clean, re-exported by `scrim-render` |
| [`crates/scrim-render`](crates/scrim-render) | Headless `wgpu` PBR renderer (linear HDR post-FX, 4× MSAA, 2-split CSM & sun light filters, LTC area lights, planar reflections, baked octahedral probes, Beer–Lambert HDR refraction, `SurfaceShader`, pixel picking, pass warming, timings), contact sheets, `VisualCheck`, `render_verbs!` | Stateless `Frame -> Image`, `downlevel_defaults()`, default `gpu`/`cli` features (opt-out) |
| [`crates/scrim-platform`](crates/scrim-platform) | Opt-in standalone desktop host (`LiveSession`, serial & bounded 2-slot overlapped runners, lower-res 3D scaling under native-res HUD, UI overlay compositing, relative pointer capture, `InputRecord` export) | Excluded from root workspace (zero `winit` in core), display-free headless tests |

### Tier 3 — Opt-In Companion & Bridge Crates

| Crate | Role | Key Guarantees |
| --- | --- | --- |
| [`crates/scrim-gltf`](crates/scrim-gltf) | Clean-room glTF 2.0 / GLB static & skinned mesh, PBR material, PNG (and opt-in pure-scalar JPEG) texture, skeleton, and animation clip importer | Default `anim`/`render` + opt-in `jpeg` features, `#![forbid(unsafe_code)]`, `wasm32`-clean |
| [`crates/scrim-kit`](crates/scrim-kit) | Opt-in cross-crate helpers (`default = []`): `qa` (deformed-vertex SDF clearance), `physics-handoff` (skeleton-to-rigid-body release), `rig-helpers` (landmark/pad drift audit), `surface-presets` (4 pure-WGSL surface presets), `surface-authoring` (offline WGSL compactor, per-fragment byte budget, and exact `(line, col)` source map) | Pure CPU, zero GPU/window/UI runtime deps, `wasm32`-clean |

### Examples & Verification Tooling

| Path | Role | Key Guarantees |
| --- | --- | --- |
| [`examples/sandbox`](examples/sandbox) | Zero-asset 3D courtyard showcase (`scrim-sandbox`) with clean and planted-bug scenarios | Demonstrates full `sim -> view` + visual invariant closed loop |
| [`examples/outside`](examples/outside) | Standalone out-of-tree game workspace (`outpost-scrim`), excluded from root workspace | Proves external games build, lint, and delegate via bare `scrim` |
| [`examples/web-three`](examples/web-three) | Optional zero-bundler Three.js `Frame` viewer + excluded `wasm32-unknown-unknown` `cdylib` (`examples/web-three/wasm`) | Zero JS/Node deps in core workspace, zero WASM host imports, replay parity |
| [`xtask`](xtask) | Unified workspace gate (`verify`, `wasm-check`, `ip-check`, `hash`, `hash-diff`) | Clean-room checks + 64-case canonical determinism digest verification |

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

# Optional WebAssembly cleanliness gate (all 8 Tier-1 sim crates, scrim-render-ir, scrim-gltf --features jpeg, scrim-kit --features full)
# plus bare clockless scrim-core tick/replay smoke test under Node.js (zero JS bindings).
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

# 5. Emit canonical cross-architecture determinism hashes (64 cases)
cargo xtask hash --out .scrim-out/hashes.json

# 6. Let one agent cross a local obstacle while another avoids it (NavLocalFilter)
cargo test --locked -p scrim-nav --test local_filters
```

### For Coding Agents

1. Start with [`docs/GAME_GUIDE.md`](docs/GAME_GUIDE.md) to jump straight from a gameplay, visual, or debugging task to a runnable example and check—including [SurfaceShader budgets & best practices](docs/GAME_GUIDE.md#surfaceshader-budgets--best-practices) (why single hooks are capped at `16 KiB`, sharing parameterized hooks via `Material::surface_params`, baking detail into PBR textures, offline compaction with `scrim-kit`'s `surface-authoring` feature, and pre-warming before frame 0).
2. Read [`skills/scrim/SKILL.md`](skills/scrim/SKILL.md) for workspace templates, `reflect!`, full domain APIs, Render IR contracts, `--check` grammar, and `E-*` error recovery.
3. Always run `describe --game <path/to/game.toml>` before editing scenarios or systems.

## Status & Roadmap

| Phase | Scope | Verification Gate | Status |
| --- | --- | --- | --- |
| **M0–M3** | Workspace foundation, `xtask`, `scrim-math`, `scrim-core`, `scrim` CLI (`describe`, `test`, `replay`, `diff`, `fuzz`, plus later `plot`/`perf`/`metrics`), out-of-tree workspace, `SKILL.md` | `cargo xtask verify`, `wasm-check`, 10k-tick fuzz/replay parity | Done |
| **M4 & M7c** | `scrim-render` PBR v2 (HDR post-FX, 4× MSAA, CSM & sun light filters, LTC area lights, planar reflections, octahedral probes, Beer–Lambert HDR refraction, `SurfaceShader`, `SurfaceFieldConfig`, lightmaps, L1 irradiance, pixel picking) | Headless Lavapipe + real-GPU visual & telemetry gates, `downlevel_defaults()` budget tests | Done |
| **M5a–M6b** | Clean-room deterministic simulation domains: `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-ui` | Domain test suites, opaque/checkpoint snapshot parity, cross-OS hash gate | Done |
| **M7a–M7b** | Declarative TOML scenes & prefabs, live loopback JSON-RPC / MCP control (`--serve`, `--mcp`), and optional zero-bundler `examples/web-three` WASM/Three.js viewer | Atomic scene & control tests, zero-import WASM ABI & replay hash parity | Done |
| **M8** | `scrim-gltf` importer, DQS/soft-tissue/contact shading, `scrim-platform` desktop host, `scrim-render-ir` extraction, `scrim-render` pass split, opt-in Tier-3 `scrim-kit` | 64-case CPU determinism goldens (`dev == release` & cross-arch via CI), isolated feature-matrix builds | Done |
| **Pre-`1.0`** | Real-game dogfooding stabilization, Vulkan/Metal/DX12 parity hardening, Tier-3 `scrim-kit` ergonomics, and proof-guided performance work | Adversarial review gate + local full `cargo xtask verify` & paired benchmarks | In Progress |

## Documentation

### Start Here & Agent Skills
- [`docs/GAME_GUIDE.md`](docs/GAME_GUIDE.md) — Connect 12 common gameplay, visual, and debugging tasks (including [SurfaceShader budgets & best practices](docs/GAME_GUIDE.md#surfaceshader-budgets--best-practices)) to runnable examples and checks.
- [`skills/scrim/SKILL.md`](skills/scrim/SKILL.md) — Self-contained coding-agent skill and full API quick reference.
- [`skills/scrim-photoskin/SKILL.md`](skills/scrim-photoskin/SKILL.md) — Optional model-agnostic image-guided surface authoring, PBR baking / `SurfaceFieldConfig` look-dev, and blind visual judging workflow.
- [`skills/scrim-lean-perf/SKILL.md`](skills/scrim-lean-perf/SKILL.md) — Proof-guided performance workflow using Lean, independent oracles, and paired measurements.
- [`skills/scrim-steward/SKILL.md`](skills/scrim-steward/SKILL.md) — Engine stewardship mantra, triage rubric, and adversarial PR review playbook for maintainers.

### Architecture & Guides
- [`docs/DESIGN.md`](docs/DESIGN.md) — Determinism contract, `sim`/`view` isolation, and `E-*` error codes.
- [`docs/SHOWCASE.md`](docs/SHOWCASE.md) — Dexterity hand showcase breakdown and runnable thin-prop contact test.
- [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md) — Local Linux Vulkan driver baseline and optional warm Vast.ai GPU helper.
- [`AGENTS.md`](AGENTS.md) — Repository engineering contract, stewardship rules, and verification workflow.

### Performance & Proof Notes
- [`docs/HEADROOM_Z.md`](docs/HEADROOM_Z.md) — Opt-in HDR depth priming (`renderer.set_depth_priming_enabled(true)`) for scenes with heavy opaque overdraw.
- [`docs/HORIZON_RING.md`](docs/HORIZON_RING.md) — Derived LTC rectangular area-light horizon clipping schedule, hardware timing test, and optional Lean check.
- [`docs/MESH_KEYS.md`](docs/MESH_KEYS.md) — Interleaved custom-mesh cache key benchmarks and byte-order verification.
- [`docs/CONTACT_PLAN.md`](docs/CONTACT_PLAN.md) — Angular contact coefficient reuse across solver sweeps, proof, and stack convergence experiment.

### Examples & Project Policies
- [`examples/sandbox/README.md`](examples/sandbox/README.md) — Zero-asset 3D courtyard sandbox and visual CLI walkthrough.
- [`examples/outside/README.md`](examples/outside/README.md) — Standalone out-of-tree game workspace example.
- [`examples/web-three/README.md`](examples/web-three/README.md) — Optional zero-bundler Three.js `Frame` viewer & `wasm32` bridge.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Branching rules, adversarial review gate, and Linux Lavapipe troubleshooting.
- [`SECURITY.md`](SECURITY.md) — Security boundaries and private vulnerability reporting.
- [`CHANGELOG.md`](CHANGELOG.md) — Release history.
- [`THIRD_PARTY.md`](THIRD_PARTY.md) — Clean-room published algorithms and third-party notices.

## License

Dual-licensed under either of:
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))
- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
