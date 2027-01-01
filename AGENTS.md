# AGENTS.md — Engineering Contract for Coding Agents

This repository is built for coding agents and maintained with coding agents.
Keep every change small, verifiable, deterministic, and clean-room.

## Core Invariants (Non-Negotiable)

1. **Bit-exact cross-arch determinism (`x86_64` == `arm64`):**
   - Never use `HashMap`/`HashSet` iteration order in simulation logic (`BTreeMap`/`BTreeSet` or sorted slices only).
   - Never read ambient wall-clock time (`SystemTime`, `Instant`), OS entropy, thread scheduling order, or environment variables inside simulation steps.
   - Never use platform `libm` transcendentals, `mul_add`, native `f32`/`f64` `min`/`max`/`clamp`, or lane-divergent SIMD float reductions; route math through `scrim-math` (enforced workspace-wide by `clippy.toml`).
   - Canonicalize `-0.0` and `NaN` payloads before hashing float bits.
2. **Strict `sim` / `view` separation:**
   - Simulation state never depends on rendering, frame rate, windowing, or UI state.
   - Every `Sim` instance must be fully isolated: **no process-wide or thread-local mutable globals**.
3. **Safety & typed boundaries:**
   - Every workspace crate (`scrim-math`, `scrim-core`, `scrim`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-ui`, `scrim-gltf`, `scrim-kit`, `scrim-render-ir`, `scrim-render`, `scrim-platform`, `examples/sandbox`, `examples/outside`, and `xtask`) must carry `#![forbid(unsafe_code)]`.
   - Prefer typed Rust structs/enums over untyped JSON DOMs (`serde_json::Value`) for runtime state and render extraction.
4. **Clean-room hygiene:**
   - No external proprietary game ports, tuning tables, or assets.
   - No Godot scene/shader compatibility layers.
   - Any external algorithm or vendored code must be permissive (`MIT`/`Apache-2.0`/`CC0`/etc.) and logged in `THIRD_PARTY.md`.

## Required Verification Commands

Before opening or updating any PR, run:

```bash
cargo xtask verify
```

This runs, in order:
1. `cargo xtask ip-check` (clean-room & legacy-identifier scanner)
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets --locked -- -D warnings`
4. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
5. `cargo test --workspace --locked`
6. Isolated feature-subset checks (`scrim-gltf` `--no-default-features --features render` clippy/test without `anim` or `jpeg`; `scrim-kit` `--no-default-features` clippy & `-D warnings` doc, `--no-default-features --features <feat>` clippy for each of `qa`/`physics-handoff`/`rig-helpers`/`surface-presets`/`surface-authoring`, and `--no-default-features --features surface-presets` & `--features surface-authoring` tests)
7. Determinism hash double-run self-consistency check (`hash::run_suite` × 2)

## Engine Stewardship Mantra (Triage & Scope Discipline)

Every engine agent reviewing PRs, triaging `[agent-friction]` issues, or scoping new work MUST enforce these six rules:

1. **Route every capability to the right layer — push back on core bloat:**
   - **Core crates (simulation crates, native CLI/host `scrim`, `scrim-render-ir`, `scrim-render`, and opt-in desktop runner `scrim-platform`):** Accept only when the engine hides internal state, breaks an invariant, fixes a real bug/perf bottleneck, or adds a clean, general-purpose primitive.
   - **Opt-in companion / kit crates (cross-crate importers like `scrim-gltf`, `scrim-kit`, and opt-in `scrim-platform` feature bridges such as `ui`):** Route reusable cross-crate glue, QA helpers, procedural builders, and shader presets here — never into `scrim-math` or `examples/sandbox`.
   - **Game repo:** Push back single-game art direction, specific rigs/assets, and scene-specific hacks (e.g. hardcoding `N = 2` planar reflection heights) to game code, or replace them with a general primitive.
2. **Protect `scrim-render` hardware budgets and decompose before adding:**
   - Verify remaining `wgpu::Limits::downlevel_defaults()` and Scrim `required_limits()` headroom (`<= 16` fragment sampled textures, `<= 16` samplers/stage, `<= 12` UBOs/stage at `<= 16 KiB`, `<= 4` bind groups, `<= 1` storage buffer, default `Features::empty()`) across `shader.wgsl` and secondary shaders (`post_fx.wgsl`, etc.) before accepting any render feature.
   - Do not keep bolting flat fields, passes, or texture slots onto `scrim-render-ir` / `renderer.rs` / `Material` when headroom is tight — split, atlas, or modularize first.
3. **Zero hidden state and hard observer isolation:**
   - Diagnostic or tracing toggles NEVER enter hashed reflected resources (such as `PhysicsConfig`); use caller-owned, hash-invisible observers (`AudioCursor` pattern) and prove `hash(traced) == hash(untraced)`.
   - Presentation features NEVER cache hidden frame-history state inside `Renderer` (stateless `Frame -> Image`; identical `ir_hash` must produce identical rendering semantics regardless of call history).
4. **Verify every triage claim against the live codebase before saying "yes":**
   - Before accepting or scoping any issue or PR, check actual `Cargo.toml` dependencies, WGSL bind-group/texture counts, struct field shapes, snapshot/checkpoint codecs, and already-landed PRs/docs. Never rubber-stamp requests or make unverified cross-crate promises.
5. **Enforce crate-role purity, `examples/sandbox` hygiene, and PR limits:**
   - Keep `scrim-math` pure stateless math/geometry, maintain zero mutual Cargo dependencies across `scrim-anim`, `scrim-physics`, `scrim-render`, and `scrim-ui`, keep `examples/sandbox` focused on the courtyard rover showcase, stay within the 300–1,500 LOC PR target, and require full `cargo xtask verify` (never cherry-picked test subsets).
6. **Keep determinism gates, non-vacuous tests, and docs synchronized in the same PR:**
   - Every new simulation or Render IR capability must register an `xtask/src/hash.rs` case, ship non-vacuous happy-path and negative/boundary assertions (failing loudly on zero samples), and update `README.md`, `skills/scrim/SKILL.md`, and `CHANGELOG.md` in the same PR.

## PR & Adversarial Review Workflow

- Never push directly to `main`. Use a focused branch (`feat/...`, `fix/...`, `ci/...`, `docs/...`, `chore/...`) and open a PR sized for clean human review (target 300–1,500 LOC).
- **Mandatory Adversarial Review Gate:** Before pushing a PR or completing any medium-to-large change, run a fresh, independent adversarial review pass (human reviewer or frontier-model coding agent) to attack the diff for nondeterminism, edge-case bugs, missing negative tests, agent-ergonomics traps, and clean-room violations. Fix every `P0`/`P1` finding with a regression test before pushing.
- **Mandatory PR Proof Block:** Every PR must state what changed, tests/invariants added, determinism hash impact, and adversarial review findings resolved.

## Skills

- [Build games](skills/scrim/SKILL.md) with the engine, CLI and scenarios.
- [Maintain Scrim](skills/scrim-steward/SKILL.md) when triaging requests or reviewing engine changes.
- [Optimize with Lean](skills/scrim-lean-perf/SKILL.md) when an engine bottleneck calls for a cheaper algorithm or higher fidelity at a fixed cost.
- [Author image-guided surfaces](skills/scrim-photoskin/SKILL.md) with an optional, model-agnostic PBR baking / `SurfaceFieldConfig` look-dev and blind visual judging workflow.
