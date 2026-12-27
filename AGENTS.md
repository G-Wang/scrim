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
   - Every workspace crate (`scrim-math`, `scrim-core`, `scrim`, `scrim-physics`, `scrim-nav`, `scrim-anim`, `scrim-stream`, `scrim-audio`, `scrim-render`, `examples/sandbox`, `examples/outside`, and `xtask`) must carry `#![forbid(unsafe_code)]`.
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
6. `cargo xtask hash` self-consistency check

## PR & Adversarial Review Workflow

- Never push directly to `main`. Use a focused branch (`feat/...`, `fix/...`, `ci/...`, `chore/...`) and open a PR sized for clean human review (target 300–1,500 LOC).
- **Mandatory Adversarial Review Gate:** Before pushing a PR or completing any medium-to-large change, run a fresh, independent adversarial review pass (human reviewer or frontier-model coding agent) to attack the diff for nondeterminism, edge-case bugs, missing negative tests, agent-ergonomics traps, and clean-room violations. Fix every `P0`/`P1` finding with a regression test before pushing.
- **Mandatory PR Proof Block:** Every PR must state what changed, tests/invariants added, determinism hash impact, and adversarial review findings resolved.
