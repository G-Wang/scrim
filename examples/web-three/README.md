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

## Opt-in Typed Instance Stream (`scrim-frame-typed-v1`)

The existing `wasm_frame_json` / `WasmBridge.frameEnvelope()` (`scrim-frame-v1`) JSON inspector path remains the default and is 100% unchanged for human inspection, debugging, and offline `.frame.json` dumps.

For dense scenes (1k–4k+ instances), callers can opt into the versioned little-endian binary instance stream alongside the JSON inspector:

- **Viewer query parameter:** open `http://127.0.0.1:8080/?stream=typed` to use `WasmBridge.frameEnvelopeTyped()`.
- **WASM C-ABI exports:**
  - `wasm_frame_typed_json(handle) -> u32`: extracts the frame, packs all instances into the `"SCRI"` v1 binary buffer, and writes the compact `scrim-frame-typed-v1` JSON metadata envelope (camera, environment, lights, texture metadata, `sim_hash`, `ir_hash`, and deduplicated `mesh_dict` / `label_dict` / `texture_key_dict`, omitting per-instance JSON) into the session output buffer (`wasm_out_ptr` / `wasm_out_len`).
  - `wasm_instances_bin_ptr(handle) -> *const u8` / `wasm_instances_bin_len(handle) -> u32`: returns the packed little-endian binary stream populated by the most recent successful `wasm_frame_typed_json(handle)` call (returns `0` before the first typed call or after `wasm_frame_json(handle)`).
- **Binary layout (`"SCRI"` v1, all little-endian, 8-byte aligned internal offsets):**
  - **Header (`32` bytes):**
    - `0..4`: ASCII magic `b"SCRI"`
    - `4..8`: `version: u32 = 1`
    - `8..12`: `instance_count: u32`
    - `12..16`: `record_stride_bytes: u32 = 128`
    - `16..20`: `mesh_dict_len: u32`
    - `20..24`: `label_dict_len: u32`
    - `24..28`: `texture_dict_len: u32`
    - `28..32`: `flags: u32 = 0` (reserved)
  - **Record `i` (`128` bytes at offset `32 + i * 128`):**
    - `0..8`: `id: u64` (full 64-bit unsigned ID, including values `> 2^53`; read with `DataView.getBigUint64(off, true)`)
    - `8..12`: `entity_index: u32` (`0xFFFF_FFFF` sentinel for `None`)
    - `12..16`: `mesh_idx: u32` (index into `frame.mesh_dict`)
    - `16..20`: `label_idx: u32` (index into `frame.label_dict`)
    - `20..24`: `base_color_tex_idx: u32` (`0xFFFF_FFFF` sentinel for `None`, otherwise index into `frame.texture_key_dict`)
    - `24..28`: `flags: u32` (bit `0` = `cast_shadow`, remaining bits `0`)
    - `28..32`: `reserved: u32 = 0`
    - `32..44`: `position: [f32; 3]`
    - `44..60`: `rotation: [f32; 4]` (`[x, y, z, w]`)
    - `60..72`: `scale: [f32; 3]`
    - `72..88`: `albedo: [f32; 4]`
    - `88..92`: `metallic: f32`
    - `92..96`: `roughness: f32`
    - `96..108`: `emissive: [f32; 3]`
    - `108..112`: `checker_scale: f32`
    - `112..120`: `uv_scale: [f32; 2]`
    - `120..128`: `uv_offset: [f32; 2]`
- **Optional sparse extended material metadata (`frame.material_ext` & `material.ext`):** The fixed 128-byte `"SCRI"` v1 record layout is unchanged. When any instance uses extended material fields beyond the v1 base PBR subset — such as a custom WGSL `Material::surface_shader` or non-zero `Material::surface_params` (`[[f32; 4]; 4]`, 16 floats) — `scrim-frame-typed-v1` attaches a sparse `frame.material_ext` object keyed by **record index** (`"0"`, `"1"`, ..., avoiding repeated `Instance::id` collisions), and `scrim-frame-v1` / `decodeInstancesBin` expose the same entry at `instance.material.ext` (`{ custom_surface: { surface_shader, content_hash, surface_params } }`, with decimal-string `u64` keys and `content_hash: null` when a shader key is missing from `frame.surface_shaders`). Both `frame.material_ext` and `frame.surface_shaders` (`{ byte_size, content_hash }`) are omitted when empty so base PBR envelopes remain byte-identical. Three.js continues to render the base PBR fallback (never executing arbitrary WGSL in WebGL) while the inspector flags native-only WGSL draws, displays all four `surface_params` vectors, and reports per-slot deltas against peer instances sharing the same shader key (including offline raw Rust `Frame` JSON dumps).
- **Alignment & WASM linear-memory lifetime:** All offsets within the stream are naturally aligned (`u64` at 8-byte boundaries, `u32`/`f32` at 4-byte boundaries), while the backing Rust `Vec<u8>` guarantees 1-byte base alignment inside WASM linear memory and any subsequent WASM call may grow memory and detach views over `memory.buffer`. Copy out immediately via `new Uint8Array(memory.buffer, ptr, len).slice()` (which returns a detached-safe, 8-byte aligned `ArrayBuffer` usable with `DataView`, `BigUint64Array`, `Uint32Array`, and `Float32Array`), or decode synchronously with `DataView` before calling another WASM export. See `instance_stream.js` (`readInstanceHeader`, `decodeInstancesBin`, `decodeTypedFrameEnvelope`, `summarizeCustomSurfaceForInspector`) and `WasmBridge.frameTypedRaw()`.

## Verification

```bash
# Verify clippy determinism bans match root
diff -u clippy.toml examples/web-three/wasm/clippy.toml

# Syntax-check ES modules and run pure-JS stream & custom-surface inspector tests (Node 18/20/22+)
node --input-type=module --check < examples/web-three/instance_stream.js
node --input-type=module --check < examples/web-three/viewer.js
node --test examples/web-three/instance_stream.test.mjs

# Format, determinism clippy, and native Session/replay/typed-stream/surface-transport tests
cargo fmt --manifest-path examples/web-three/wasm/Cargo.toml -- --check
cargo clippy --manifest-path examples/web-three/wasm/Cargo.toml --all-targets --locked -- -D warnings
cargo test --manifest-path examples/web-three/wasm/Cargo.toml --locked
```

## License Notice

This example references **Three.js `0.174.0`** (MIT License, <https://github.com/mrdoob/three.js>) via browser ES import map (not bundled in the repository or linked into any Rust crate).
