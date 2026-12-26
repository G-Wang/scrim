# Out-of-Tree Standalone Workspace Example (`outpost-scrim`)

This directory is an **independent Cargo workspace** (explicitly excluded from the root `Cargo.toml`) proving that external games build, lint, test, and delegate cleanly against Scrim without living inside the engine's source tree.

## What It Demonstrates

- **Standalone workspace layout:** Own `Cargo.toml` (`[workspace]`), `Cargo.lock`, and copied [`clippy.toml`](clippy.toml) (checked in CI via `diff -u clippy.toml examples/outside/clippy.toml` so determinism lint bans stay synchronized with the engine).
- **Headless simulation plugin ([`src/lib.rs`](src/lib.rs)):** Reflected logistics/economy components, resources, windowed events, typed commands, custom assertions, and a 3-line `main.rs` (`scrim::run(&outpost_scrim::GAME)`).
- **Bare `scrim` runner delegation:** [`game.toml`](game.toml) declares `runner = "outpost-scrim"`, allowing the engine's bare `scrim` CLI to automatically build and delegate commands (`describe`, `run`, `test`, `replay`, `diff`, `fuzz`) to this standalone game binary.

## Quick Commands

Run from the repository root:

```bash
# Run standalone formatting, determinism clippy lints, and unit/integration tests
cargo fmt --manifest-path examples/outside/Cargo.toml -- --check
cargo clippy --manifest-path examples/outside/Cargo.toml --all-targets --locked -- -D warnings
cargo test --manifest-path examples/outside/Cargo.toml --locked

# Run the scenario directly via the game binary
cargo run --manifest-path examples/outside/Cargo.toml --locked -- test examples/outside/scenarios/smoke.toml

# Or delegate through the bare engine `scrim` CLI (auto-discovers examples/outside/game.toml)
cargo run --locked -p scrim -- test examples/outside/scenarios/smoke.toml
```

See [`skills/scrim/SKILL.md`](../../skills/scrim/SKILL.md) for the complete template and API reference for creating your own standalone Scrim workspace.
