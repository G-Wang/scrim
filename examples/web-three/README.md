# Scrim `examples/web-three` — Lightweight Three.js `Frame` Viewer

An optional, zero-bundler browser viewer that consumes Scrim's typed `scrim_render::Frame` IR directly from a raw `wasm32-unknown-unknown` `cdylib` (zero `wasm-bindgen`, zero npm, zero Node.js dependencies in Scrim's core Rust workspace).

## Why This Does Not Break Scrim's Principles

- **Core crates stay 100% pure Rust:** `examples/web-three/wasm` is an excluded standalone Cargo workspace (`Cargo.toml` `exclude`), mirroring `examples/outside`.
- **Deterministic simulation unchanged:** The browser runs the exact same `scrim-core::Sim` + `scrim-render::Frame` (`default-features = false`, CPU-only) with live `Sim::hash()` and `Frame::ir_hash()` displayed on every tick.
- **Lossless replay loop:** Interactive playtesting in the browser exports a canonical `InputRecord` (`playtest.record.json`) that replays bit-for-bit identically on native `Sim::replay`.
- **Headless authority preserved:** `scrim-render` (Lavapipe/Vulkan/Metal/DX12) remains the canonical pixel-diff authority; Three.js `0.174.0` (MIT License) is strictly a lightweight visual `Frame` inspector (matching linear RGB, `DataTexture` `SRGBColorSpace` + `flipY = false`, `uv_scale`/`uv_offset`, world-XZ `checker_scale`, linear-space pre-tonemap Euclidean `FogExp`, sky dome, and translucent sorting).

## Quickstart

```bash
# 1. Install the wasm32 target once
rustup target add wasm32-unknown-unknown

# 2. Build the raw cdylib (zero host imports) and copy into examples/web-three/
cargo build --manifest-path examples/web-three/wasm/Cargo.toml \
  --target wasm32-unknown-unknown --lib --release --locked
cp examples/web-three/wasm/target/wasm32-unknown-unknown/release/scrim_web_three_wasm.wasm \
  examples/web-three/scrim_web_three_wasm.wasm

# 3. Serve locally (ES modules + fetch require HTTP, not file://)
python3 -m http.server 8080 -d examples/web-three
# Open http://127.0.0.1:8080 in your browser
```

### Offline / Airgapped Mode

To avoid CDN imports altogether (with SHA-256 verification of Three.js `0.174.0`, including `three.module.min.js`, sibling `three.core.min.js`, `OrbitControls.js`, and `THREE_LICENSE`):

```bash
bash examples/web-three/fetch-three.sh
```

Then update the `<script type="importmap">` in `index.html` to point `"three"` to `./vendor/three.module.min.js` and `"three/addons/controls/OrbitControls.js"` to `./vendor/OrbitControls.js`.

## Verification

```bash
# Verify clippy determinism bans match root
diff -u clippy.toml examples/web-three/wasm/clippy.toml

# Syntax-check ES module viewer (portable across Node 18/20/22+)
node --input-type=module --check < examples/web-three/viewer.js

# Format, determinism clippy, and native Session/replay parity unit tests
cargo fmt --manifest-path examples/web-three/wasm/Cargo.toml -- --check
cargo clippy --manifest-path examples/web-three/wasm/Cargo.toml --all-targets --locked -- -D warnings
cargo test --manifest-path examples/web-three/wasm/Cargo.toml --locked
```

## License Notice

This example references **Three.js `0.174.0`** (MIT License, <https://github.com/mrdoob/three.js>) via browser ES import map (not bundled in the repository or linked into any Rust crate).
