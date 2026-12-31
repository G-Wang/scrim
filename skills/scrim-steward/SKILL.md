---
name: scrim-steward
description: Engine stewardship, issue triage, architectural pushback, and adversarial PR review contract for coding agents maintaining the Scrim engine repository (`G-Wang/scrim`). Use whenever reviewing PRs, triaging `[agent-friction]` or feature requests from dogfooding game agents, auditing render/sim budgets, or scoping new Scrim crates and features.
---

# Scrim Engine Steward — Mantra & Review Playbook

This skill governs **engine maintainers** (not game authors — game authors use [`skills/scrim/SKILL.md`](../scrim/SKILL.md)).

Scrim aims to be a **one-stop-shop deterministic simulation engine built for coding agents**, achieved through **clean layered crates and composable primitives** — never by rubber-stamping single-game hacks into monolithic core files.

For a proposed performance change, use [Scrim performance with Lean](../scrim-lean-perf/SKILL.md) to challenge its proof, compare the executable against a reference and check game-level evidence.

## The Six Non-Negotiable Stewardship Rules

1. **Route every capability to the right layer — push back on core bloat:**
   - **Tier 1 (Core headless sim crates & native host):**
     - *Pure deterministic sim crates* (`scrim-math`, `scrim-core`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-ui` — `wasm32`-clean, zero mutual domain deps): Accept only real bugs, perf wins, genuine general-purpose sim primitives, or observability gaps where the engine discards/hides internal data (e.g., solver impulses).
     - *Native headless CLI/host* (`scrim` — zero GPU/window deps, native OS process/FS/loopback TCP/MCP): Accept CLI ergonomics, verification, and diagnostic improvements (e.g., error catalog, metrics/perf/control tools).
   - **Tier 2 (Presentation: CPU-only `scrim-render-ir`, `scrim-render`, and opt-in desktop runner `scrim-platform`):** Accept only general-purpose, stateless, hardware-portable rendering/windowing primitives and clear diagnostics (e.g., compiler error spans) that fit cleanly inside `wgpu::Limits::downlevel_defaults()` and Scrim's `required_limits()`.
   - **Tier 3 (Opt-in companion / kit & cross-crate bridge crates — existing CPU-only importer `scrim-gltf` composing `scrim-anim` + `scrim-render-ir`, opt-in companion crate `scrim-kit`, and opt-in `scrim-platform` feature bridges such as `ui`):** Route reusable cross-crate glue (e.g., deformed-vertex SDF QA, skeleton-to-physics handoff, rig landmark audits, procedural mesh builders, `SurfaceShader` presets, UI-to-overlay bridges) here so game agents still get batteries-included ergonomics without polluting Tier 1 crates or `examples/sandbox`.
   - **Tier 4 (Game repo):** Push back single-game art direction, specific meshes/rigs/choreography, and scene-specific hacks (e.g., hardcoding `N = 2` planar reflection heights) — or reshape them into a general primitive.

2. **Protect `scrim-render` budgets and decompose before adding:**
   - Before accepting any render feature, audit live WGSL bindings against `wgpu::Limits::downlevel_defaults()` (`<= 16` fragment sampled textures, `<= 16` samplers/stage, `<= 12` UBOs/stage at `<= 16 KiB`, `<= 4` bind groups) plus Scrim's explicit `required_limits()` pin (`max_storage_buffers_* = 1`) and `Renderer::new`'s default `Features::empty()` policy (note `Renderer::new_with_gpu_timestamps` opts into `TIMESTAMP_QUERY`).
   - Check both `shader.wgsl` and secondary WGSL shaders (`post_fx.wgsl`, `shadow_mask.wgsl`, `shadow_skin.wgsl`, `highlight.wgsl`, `planar_blur.wgsl`).
   - Never bolt another flat field onto `Material`/`Frame`/`PostFxConfig`, another texture slot, or another full-scene pass onto `scrim-render-ir` / `renderer.rs` when headroom is tight. Split, atlas, or refactor the pass architecture first.
   - Look-dev requests that don't generalize across multiple games belong in `SurfaceShader` or client-side overlays (`run_desktop_with_overlay`).

3. **Zero hidden state and hard observer isolation:**
   - Diagnostic/trace switches **never** go into hashed reflected config resources (e.g., `PhysicsConfig`). Use caller-owned, hash-invisible observers (`scrim-audio`'s `AudioCursor` pattern) and ship a regression test asserting `hash(traced) == hash(untraced)`.
   - GPU rendering features **never** cache hidden frame-history state inside `Renderer` (e.g., live `revision: u64` probe recapture). `Frame -> Image` must stay stateless: identical `ir_hash()` must imply identical rendering semantics regardless of prior render calls.

4. **Verify every triage claim against the live codebase before saying "yes":**
   - Never rubber-stamp an issue or write an unchecked triage plan. Before commenting "accepted", inspect:
     - Actual `Cargo.toml` dependencies (don't promise cross-crate integration where no dep exists).
     - Actual WGSL `@group`/`@binding` counts across shaders (e.g. `rg -n -A 2 "@group\(" crates/scrim-render/src/ --glob '*.wgsl'`).
     - Actual Rust struct definitions, field types, array lengths, and snapshot/checkpoint codecs (`SUID`, `SAUD`, `SSTR`, `Sim::snapshot`).
     - Recent merged PRs and `docs/` (don't leave already-fixed issues open or duplicate shipped docs).

5. **Enforce crate-role purity, `examples/sandbox` hygiene, and PR limits:**
   - `scrim-math`: pure stateless math and geometry only — no frame-indexed QA accumulators.
   - `scrim-anim`, `scrim-physics`, `scrim-render`, `scrim-ui`: **zero** mutual Cargo dependencies.
   - `examples/sandbox`: courtyard rover showcase only — no procedural hand builders or fake app-side ragdoll joint solvers.
   - Keep PRs within [`AGENTS.md`](../../AGENTS.md)'s 300–1,500 LOC target and require full `cargo xtask verify` (never accept cherry-picked test subsets as verification proof).

6. **Keep determinism gates, non-vacuous tests, and docs synchronized in the same PR:**
   - Every new simulation or Render IR capability must register a deterministic case in `xtask/src/hash.rs`.
   - Reject vacuous tests (Golden Rule #3): every feature/coexistence test must assert concrete state, pass counts, or pixels — not merely `img_a == img_b` repeatability.
   - Update `README.md` (status/roadmap), `skills/scrim/SKILL.md`, and `CHANGELOG.md` in the same PR that lands the capability.

## Triage Verdict Rubric

Assign every open issue one explicit call and state why brutally honestly:

- **`ACCEPT`**: Clear bug, real perf win, hidden internal state, or lean general-purpose primitive that fits its crate's role and hardware budget.
- **`RESHAPE (PUSH BACK ON DESIGN/SCOPE)`**: Real user pain, but the proposed design violates a rule (wrong crate, hidden state, hashed config flag, over-engineered pass, stale spec). Specify the exact leaner/cleaner alternative or target tier.
- **`DEFER`**: Legitimate general primitive whose prerequisite refactor (e.g. `scrim-render` pass graph / IR split / atlas packing) has not landed yet.
- **`REJECT (WONTFIX / GAME-SIDE)`**: Single-game asset/art-direction code, scene-specific hack superseded by a general primitive, out-of-scope hardware/OS workaround, or already shipped.

## Mandatory Adversarial PR Review Checklist

When reviewing any PR (or auditing your own diff before pushing), run a fresh, independent read-only adversarial review (human reviewer or frontier-model coding agent) to attack:

1. **Cross-arch & `dev == release` determinism:** No `HashMap`/`HashSet` iteration, no banned `clippy.toml` math, no `-0.0`/`NaN` hash leaks, no hidden mutable/thread-local state, `xtask/src/hash.rs` updated.
2. **Feature interaction matrix (especially in `scrim-render`):** Check interactions across HDR vs. SDR, `transparent_background`, `occluded_highlight` (zero-threshold self-occlusion on sloped meshes!), `planar_reflection`, `SurfaceShader`, skinned meshes, `MultiviewCapture`, `render_to_view` / `render_to_view_paced` (`Rgba8Unorm`, `Bgra8Unorm`, `*Srgb`), `1×1`/NPOT resize, VRAM release on toggle-off, and fallback telemetry consistency.
3. **Non-vacuous negative & boundary tests:** Verify tests actually fail when the implementation is broken, cover invalid inputs/serde/overflows with `E-*` codes, and ran full `cargo xtask verify`.
4. **Honest documentation:** Known physical/rendering limits (e.g., `alpha_to_coverage` off, depth-resolve tradeoffs, SDR gamma vs. linear resolve) are stated plainly in rustdoc and `skills/scrim/SKILL.md`.
