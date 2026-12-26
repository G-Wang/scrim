# Scrim

**A bit-exact, cross-architecture deterministic simulation engine in Rust — built for coding agents, not humans.**

> *Scrim* (n.): in theater, a translucent screen that separates the visible illusion from the machinery behind it; in games, a practice run.

Scrim separates deterministic world simulation (`sim`) from visual/audio presentation (`view`) and wraps every invariant, schedule rule, replay, diff, fuzz shrinker, and headless frame capture into a tight, machine-inspectable CLI loop designed for autonomous coding agents.

## Why Scrim?

Most game engines are designed around GUI editors, visual inspectors, and human intuition. Coding agents work best with the opposite:
- **Bit-exact cross-arch determinism:** identical simulation hashes on `x86_64` and `arm64`, enforced in CI on every PR.
- **Closed-loop headless verification:** run thousands of ticks, assert domain invariants (failing loudly on zero samples), shrink failing fuzz seeds automatically, and capture headless Vulkan frames without a hardware GPU.
- **Machine-readable introspection:** structured descriptions of every component, resource, command, event, and schedule edge — no guessing string keys or editor metadata.
- **Prescriptive diagnostics:** stable error codes (`E-*` / `W-*`) that tell an agent exactly what failed and how to fix it.

## Organic Milestone Roadmap

Scrim is being built cleanly from commit #1 in small, verified milestones:

| Milestone | Scope | Verification Gate | Status |
| --- | --- | --- | --- |
| **M0** | Workspace foundation, `xtask`, clean-room gate, cross-arch CI, devcontainer | `cargo xtask verify` + x86-64/ARM64 hash diff | Done |
| **M1** | `scrim-math`: deterministic math kernel + SIMD/libm clippy bans | 150k-op cross-arch bit-exact digest | Done |
| **M2** | `scrim-core`: ECS, `reflect!`, TOML schedule DAG, snapshots, replay, invariants, `ddmin` shrinker | Standalone tests + 10k-tick cross-arch fuzz parity | Done |
| **M3** | `scrim` CLI, `describe`, out-of-tree workspace smoke test, `SKILL.md` v1 | Fresh coding agent builds & verifies a headless sim from `SKILL.md` alone | Done |
| **M4** | `scrim-render`: typed Rust Render IR + headless Lavapipe clip capture + procedural sandbox | Headless visual closed-loop fix in CI without a GPU | Done |
| **M5–M6** | Clean-room physics, navmesh, animation, streaming, audio, UI | One crate per milestone with snapshot roundtrip & cross-arch hash gate | Planned |

## Quickstart

Requires Rust `1.100.0` (pinned in `rust-toolchain.toml`).

```bash
# Run all workspace checks (clean-room scan, fmt, clippy --locked, tests --locked, determinism self-check)
cargo xtask verify

# Run clean-room scan (optionally with a local gitignored denylist file)
cargo xtask ip-check

# Emit canonical determinism hashes for this host architecture and diff two runs
cargo xtask hash --out hashes.json
cargo xtask hash-diff hashes.json hashes.json

# Capture a headless 3D contact sheet and verify visual invariants on Lavapipe (no hardware GPU needed)
cargo run -p scrim-sandbox -- clip examples/sandbox/scenarios/courtyard.toml \
  --frames 4 --width 320 --height 180 --cols 2 --backend software --out courtyard.png \
  --check not_blank --check motion --check visible:rover_0:0.5:unclipped --check grounded:rover_0:0.0:0.02
```

## Documentation

- [`AGENTS.md`](AGENTS.md) — Engineering contract and verification workflow for coding agents.
- [`docs/DESIGN.md`](docs/DESIGN.md) — Determinism contract, `sim`/`view` boundary, and core invariants.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Branching, PR proof requirements, and adversarial review gate.
- [`THIRD_PARTY.md`](THIRD_PARTY.md) — Third-party algorithms and license notices.

## License

Dual-licensed under either of:
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))
- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
