# Optional Warm GPU Workflow (Vast.ai)

Scrim runs all simulation tests, fuzzing, CPU-only `inspect`, and small headless Vulkan smoke clips locally via Mesa Lavapipe with **zero hardware GPU required**.

When you need real hardware GPU speed (high-resolution 1080p/4K renders, long multi-frame clips, complex shaders, or real NVIDIA Vulkan driver parity checks), [`scripts/vast_gpu.py`](../scripts/vast_gpu.py) automates renting, bootstrapping, syncing, rendering, and cleanly tearing down a single warm Vast.ai GPU box.

## Local Linux Vulkan

The [Linux CI jobs](../.github/workflows/ci.yml) use Ubuntu 24.04 and its Mesa packages. The supported reference for Lavapipe is Mesa 25.2 or newer. CI installs the distribution package without pinning a patch release.

On Ubuntu 20.04 with Mesa 21.2.6 Lavapipe, the positive X normal in `pbr_materials_on_headless_adapter` can appear darker than a flat surface ([#87](https://github.com/G-Wang/scrim/issues/87)). Check which driver is active before changing the shader or the assertion. With `vulkan-tools` installed, list visible drivers in the test environment with `vulkaninfo | grep -E 'deviceType|deviceName|driverName|driverInfo'`. If several software adapters appear, point both loader variables below at the same ICD manifest to isolate one driver.

- For the full gate, run `cargo xtask verify` in an Ubuntu 24.04 environment with current Lavapipe. A container with that userspace works on an older host.
- With an installed SwiftShader Vulkan driver, point the loader at its ICD manifest. Replace the example path with the actual path. Set both variables for older and newer loaders, scoped to this invocation.

  ```sh
  icd=/path/to/vk_swiftshader_icd.json
  VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" cargo xtask verify
  ```

- To check the material on a physical Vulkan GPU, expose its driver and run the hardware test below. This checks the same scene separately. The headless Linux test still requests a software adapter.

  ```sh
  (unset VK_DRIVER_FILES VK_ICD_FILENAMES
   cargo test --locked -p scrim-render --lib pbr_materials_on_hardware -- --ignored --nocapture)
  ```

### A single headless test aborts while loading a debug label

If a development build prints `Unable to load cmd_begin_debug_utils_label_ext`
and exits with `SIGABRT`, check the Vulkan loader as well as the driver.
The ICD variables above select drivers. The process loads the Vulkan loader
itself from `libvulkan.so.1`.

Keep the ICD fixed and rerun the failing test with a directory containing
only a trusted, newer `libvulkan.so.1`. Scope the change to one invocation.

```sh
icd=/path/to/lavapipe-icd.json
loader_dir=/path/to/loader-directory
VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" \
LD_LIBRARY_PATH="$loader_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  cargo test --locked -p scrim-kit --features surface-authoring \
  --test surface_authoring_gpu -- \
  issue_312_tricky_wgsl_operators_compile_on_gpu_and_source_map_bounds_hold \
  --exact --test-threads=1
```

In [#369](https://github.com/G-Wang/scrim/issues/369), with Mesa 21.2.6
Lavapipe fixed, the same test binary passed with loader 1.3.301, aborted with
1.2.131 and passed again with 1.3.301. The minimum compatible loader version
is unknown. The SwiftShader alternative above also passed this test
with 1.2.131. Use the supported CI environment for the full suite.

### Hardware adapter vanishes after several captures

If the first few renders work and a later `Renderer::new` in the **same process** reports `No suitable graphics adapter found`, repeat the failing command with `VK_LOADER_DEBUG=error`. Keep the same driver selection and test flags. For Cargo tests, add `--nocapture` after `--` to see diagnostics from passing tests too.

Look for `cannot allocate memory in static TLS block` while loading a driver. On some older glibc and NVIDIA combinations, repeated Vulkan instance creation and teardown can exhaust static thread-local storage even in a single-threaded test. [#98](https://github.com/G-Wang/scrim/issues/98) reproduces this with bare wgpu on Ubuntu 20.04 and NVIDIA 535.183.01. The number of successful opens is specific to the process and driver. An adapter error alone does not establish this cause.

Create one `Renderer` outside the capture loop and call `render` for each frame. A host that already owns a compatible device and queue can use [`Renderer::from_device`](../crates/scrim-render/src/renderer.rs) with that pair. Keep the renderer in the host or test fixture for its useful lifetime.

### Parallel hardware tests crash when a thread exits

If a Linux Vulkan test process exits with `SIGSEGV` and the stack includes `__nptl_deallocate_tsd`, rerun the same tests serially. Keep the same driver, test filters and environment for both runs. Add `--test-threads=1` after Cargo's `--`, inserting `--` first if it is missing.

The example below runs the ignored hardware tests one at a time. If `VK_DRIVER_FILES` or `VK_ICD_FILENAMES` restricts Vulkan to a software driver, expose the physical driver as shown above before running the example.

```sh
cargo test --locked -p scrim-render --lib hardware -- --ignored --test-threads=1 --nocapture
```

In [#129](https://github.com/G-Wang/scrim/issues/129), a separate three-test hardware fixture failed in 2 of 24 parallel runs and 0 of 12 serial runs on Ubuntu 20.04 (glibc 2.31, NVIDIA 535.183.01). The cause is unconfirmed. If it recurs, include the driver, loader and glibc versions, backtrace and serial result in the issue. A serial pass only checks that configuration.

## Apple Silicon / Metal Dense-Overlap Derivative Caveat

On Apple Silicon Metal GPUs, repeating an identical frozen `Frame` containing densely overlapping thin primitives (such as tight rings of thin cylinders) can change a handful of silhouette/overlap pixels across consecutive submits whenever the fragment shader evaluates screen-space quad derivatives (`fwidth` / `fwidthFine` / `fwidthCoarse` / `dpdx` / `dpdy` in a custom `SurfaceShader`, or built-in `Material::normal_texture` and `Material::micro_detail_texture` sampling in stock `shader.wgsl`). In [#139](https://github.com/G-Wang/scrim/issues/139), `Frame::ir_hash()`, derivative-free controls (`0/12`), separated non-overlapping cylinders at `960×540` (`0/120`), and discrete NVIDIA Vulkan (`0/960`) all stayed strictly bit-exact, while densely overlapping cylinders on Metal varied by a few dozen edge pixels even with zero `SurfaceShader`s.

If a derivative controls an alpha cutoff, even stored depth can vary between repeats. Test a fixed-width cutoff as a control. When comparing [Headroom Z](HEADROOM_Z.md), also repeat each arm independently.

- **Keep strict exactness on simulation, IR, and render telemetry invariants:** Always assert exact `Sim::hash()`, `Frame::ir_hash()`, shader diagnostics, and `FrameRenderingTelemetry::surface_shaders` (plus `#[cfg(test)] pub(crate) Renderer::surface_shader_cache_stats()` inside in-crate `scrim-render` unit tests) independently of image diffs; never relax simulation or Render IR gates.
- **Keep Metal visual gates clean without driver hacks:** Use derivative-free controls (e.g. constant or `in.world_pos`-only shaders) or separated geometry for strict `--exact` within-device pixel-repeatability checks on Metal. For derivative-driven visual gates on Metal, report exact `ImageDiff` separately and bound with `img-diff` thresholds (`--tolerance`, `--max-diff-fraction`, `--max-contiguous-pixels`) rather than `--exact`.
- **Re-check on future macOS / Metal driver updates** with the opt-in hardware probe:

```sh
cargo test --locked -p scrim-render --lib metal_dense_overlap_derivative_probe_on_hardware -- --ignored --nocapture
```

## Safety & Security Guardrails

- **Strict single-instance isolation:** `up` acquires an exclusive lockfile before renting and writes ONLY its own rented `instance_id` to a gitignored `0600` receipt at `.scrim-out/vast-receipt.json` (never committed, never containing API keys or tokens). `down` destroys **only** that recorded `instance_id` and polls Vast.ai (with strict JSON response validation) until the instance disappears — it will never touch any other Vast.ai instance on your account.
- **No accidental double-renting or billing leaks:** `up` refuses to launch if an active receipt or lock already exists, persists the receipt immediately upon contract creation (destroying immediately if receipt persistence fails), auto-destroys on boot/bootstrap errors or `Ctrl-C` (unless `--keep-on-error`), and enforces a hard `--max-dph` price cap (default `$0.25/hr`, safety cap `$5.00/hr` unless `--allow-expensive`) and `--ttl-minutes` teardown deadline.
- **Secret-free workspace sync & safe artifact pulls:** `sync` uses `rsync -rtz --no-links --no-devices --no-specials` (preserving source timestamps for fast incremental Cargo builds while skipping symlinks) with case-insensitive exclusions for `.git/`, `target/`, `.scrim-out/`, `.scrim-denylist`, `.env*`, `.envrc`, SSH keys (`id_*`, `*.pem`, `*.key`), cloud credentials (`.aws/`, `.kube/`, `.netrc`), and `*secret*`/`*token*`/`*apikey*`/`*password*` files while preserving the remote `target/` Cargo cache. Artifact pulls from the rented host pass `rsync -rz --no-links --no-devices --no-specials --no-perms --no-owner --no-group` and refuse symlinked local paths.
- **Hardened SSH & HTTPS:** SSH invocations isolate from `~/.ssh/config` (`-F /dev/null`) with `ForwardAgent=no`, `ForwardX11=no`, and `ClearAllForwardings=yes`. API calls enforce HTTPS on port 443 to Vast.ai hosts only and redact `VAST_API_KEY` from all error messages.

## Prerequisites

- Local **Python 3.11+** (`tomllib`), `ssh`, and `rsync`.
- Export `VAST_API_KEY` in your shell (never commit it or copy it to the remote box).
- Create a dedicated Ed25519 SSH key (registered automatically on Vast.ai on first `up`):
  ```bash
  ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_vast -N ""
  chmod 600 ~/.ssh/id_ed25519_vast
  ```
- Container images must expose NVIDIA Vulkan ICDs (the default `nvidia/cuda:12.6.3-base-ubuntu24.04` image plus the helper's automatic Vulkan/GLVND bootstrap exposes `DiscreteGpu` Vulkan cleanly).

## Lifecycle Commands

```bash
# 1. Inspect matching offers (read-only, zero spend)
python3 scripts/vast_gpu.py offers --gpu "RTX 3060" --max-dph 0.15

# 2. Spin up 1 warm GPU box, install NVIDIA Vulkan/GLVND libs + Rust toolchain matching rust-toolchain.toml
#    Optional flags: --disk-gb 40 --ttl-minutes 60 --ssh-key ~/.ssh/id_ed25519_vast --no-bootstrap --keep-on-error
python3 scripts/vast_gpu.py up --gpu "RTX 3060" --max-dph 0.15 --disk-gb 40 --ttl-minutes 60

# 3. Check live status, remaining TTL, and estimated accrued cost
python3 scripts/vast_gpu.py status

# 4. Sync workspace explicitly (optional; `render` runs this automatically unless `--no-sync` is passed)
python3 scripts/vast_gpu.py sync

# 5. Sync workspace (secret-free), render a hardware Vulkan clip, and pull PNG + JSON into .scrim-out/vast/
#    Note: place helper flags (--package, --pull-dir, --no-sync, --ignore-deadline) BEFORE <scenario>;
#    all flags after <scenario> are forwarded directly to `clip`.
python3 scripts/vast_gpu.py render --package scrim-sandbox examples/sandbox/scenarios/courtyard.toml \
  --frames 4 --width 640 --height 360 --cols 2 \
  --check not_blank --check motion --check visible:rover_0:0.5:unclipped --check grounded:rover*:0.0:0.02

# 6. Run an ad-hoc command on the warm box (e.g. hardware tests or nvidia-smi)
python3 scripts/vast_gpu.py exec -- nvidia-smi

# 7. Destroy ONLY our recorded instance_id and confirm billing stopped
python3 scripts/vast_gpu.py down
```
