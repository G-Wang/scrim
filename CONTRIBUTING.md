# Contributing to Scrim

Scrim is built organically in small, self-contained, thoroughly tested pull requests.

## Branch & PR Rules

1. **Protected `main`, squash-merge only:** Work on a short-lived branch (`feat/<topic>`, `fix/<topic>`, `ci/<topic>`, `docs/<topic>`).
2. **One slice per PR:** Keep PRs focused (typically 300–1,500 LOC) with a clear verification gate.
3. **Tests are mandatory (including negative tests):** Every bug fix or invariant must ship with tests proving both the happy path and the failure/boundary cases.
4. **Clean-room provenance:** All contributions must be original work or cleanly attributed permissive third-party algorithms recorded in `THIRD_PARTY.md` and passing `deny.toml` + `cargo xtask ip-check`.
5. **Dual licensing:** Contributions are submitted under `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).

## Adversarial Review Gate

For every PR and medium-to-large unit of work, run an isolated adversarial review pass (fresh context — human reviewer or frontier-model coding agent) focused on breaking:
- Cross-arch determinism (`x86_64` vs. `arm64`, `dev` vs. `release`, float edge cases, unordered iteration, hidden globals)
- API clarity and anti-hallucination guardrails for coding agents
- Edge cases, error handling, and missing negative tests
- Clean-room & dependency hygiene

Resolve all `P0`/`P1` findings before requesting merge.

## Local Checks

```bash
cargo xtask verify
```

This runs `ip-check`, `fmt --check`, `clippy --workspace --all-targets --locked -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`, `test --workspace --locked`, isolated feature-subset checks for `scrim-gltf` (`--no-default-features --features render`) and `scrim-kit` (`--no-default-features` clippy/doc, per-feature clippy, and `surface-presets`/`surface-authoring` tests), and a determinism hash self-check.

On-demand CI (`workflow_dispatch`, or applying the `run-ci` label to a pull request targeting `main`; new pushes do not auto-trigger — re-apply `run-ci` or run `workflow_dispatch`) runs these 11 checks:
- `Check, lint & test (x86_64)`
- `Determinism (x86_64)` (Linux x86_64)
- `Determinism (arm64)` (Linux ARM64)
- `Determinism (macos-arm64)` (macOS Apple Silicon, `macos-latest`)
- `Determinism (windows-x86_64)` (Windows x86_64)
- `Cross-arch bit-exact hash diff (x86_64 == arm64)` (4-way Linux/macOS/Windows, dev == release)
- `Supply-chain & license check (cargo-deny)`
- `Opt-in desktop platform workspace (crates/scrim-platform)`
- `Out-of-tree game workspace (examples/outside)`
- `Standalone Three.js viewer WASM bridge (examples/web-three)`
- `Headless visual closed-loop smoke (Lavapipe)`

### Troubleshooting Linux Lavapipe GPU Tests

On older Linux Vulkan stacks where the system loader (`libvulkan1`) + Mesa Lavapipe version lags behind a newer Vulkan SDK `VK_LAYER_KHRONOS_validation` layer, running multiple `scrim-render` GPU tests concurrently in one process can intermittently crash inside the validation layer (see [#34](https://github.com/G-Wang/scrim/issues/34)). Keep validation enabled and serialize the GPU test suite when running locally on affected Lavapipe stacks:

```bash
cargo test -p scrim-render -- --test-threads=1
```
