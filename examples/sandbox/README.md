# Scrim 3D Courtyard Sandbox (`scrim-sandbox`)

A zero-asset 3D deterministic simulation demonstrating Scrim's strict `sim -> view` architecture, headless Vulkan PBR rendering (Mesa Lavapipe or hardware GPU), and machine-checkable visual invariants.

## What It Demonstrates

- **Deterministic ECS simulation ([`src/lib.rs`](src/lib.rs)):** Two autonomous rovers orbiting a central beacon pillar using `scrim_math::{dmath, spatial}`, scoped parallel stepping (`ctx.par_each_mut`), typed reflected commands (`InspectOrder`), and custom domain assertions (`sandbox::all_rovers_clear_of_beacon`).
- **Pure read-only Render IR extraction (`extract_scene`):** Builds a typed `scrim_render::Frame` from `&Sim` with a dark checkerboard courtyard, metallic perimeter curbs, corner bollards with amber lanterns, central titanium beacon with a custom 4-sided pyramid spire, pulsing cyan point light, framed translucent energy shield, and two sRGB-calibrated rovers.
- **One-line visual CLI integration:** `scrim_render::render_verbs!(extract_scene)` wires `inspect`, `clip`, and `img-diff` into `scrim::Game` with zero global state.

## Quick Commands

Run from the repository root:

```bash
# 1. Inspect the game schema, actions, commands, systems, schedule, and visual verbs
cargo run --locked -p scrim-sandbox -- describe --game examples/sandbox/game.toml

# 2. Run simulation determinism (30Hz/60Hz, serial/parallel, replay, snapshot) & invariants
cargo run --locked -p scrim-sandbox -- test examples/sandbox/scenarios/courtyard.toml

# 3. CPU-only visual geometry inspection (world AABBs, screen bboxes, ir_hash — no GPU required)
cargo run --locked -p scrim-sandbox -- inspect examples/sandbox/scenarios/courtyard.toml --at 60

# 4. Headless 4-frame PBR contact sheet + visual invariant verification (software Lavapipe on Linux; use --backend auto on macOS/Windows)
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

# 5. Watch visual invariants catch planted hover + pillar-overlap bugs (exits 1 with E-INVARIANT while still saving the contact sheet)
cargo run --locked -p scrim-sandbox -- clip examples/sandbox/scenarios/visual_bugs.toml \
  --at 0,60 --width 240 --height 135 --backend software \
  --out .scrim-out/visual-bugs.png \
  --check grounded:rover_0:0.0:0.05 \
  --check no_overlap:rover_0:beacon_pillar:0.0

# 6. Compare two PNG captures and emit an amplified pixel diff heatmap
cargo run --locked -p scrim-sandbox -- img-diff \
  .scrim-out/courtyard.png .scrim-out/courtyard.png --exact
```

> **Linux headless rendering note:** Software Vulkan capture requires `libvulkan1` and `mesa-vulkan-drivers` (preinstalled in `.devcontainer/`). If multiple Vulkan ICDs exist on your machine, point `VK_DRIVER_FILES` at `/usr/share/vulkan/icd.d/lvp_icd.*.json`.
