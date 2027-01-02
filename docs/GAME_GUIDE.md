# Building a game with Scrim

Pick a task, follow the links to a working example, then try the check in your own game.
Commands run from the root of a Scrim checkout with the [pinned toolchain](../rust-toolchain.toml).
Follow the [agent skill](../skills/scrim/SKILL.md) for full signatures, scenario syntax and error recovery.

| I want to… | Start with | First thing to check |
| --- | --- | --- |
| [Build a small game outside the engine](#start-a-game) | `scrim-core`, `scrim-math`, `scrim` | Does the game expose the expected actions and schedule? |
| [Reproduce an intermittent bug](#keep-a-reproduction) | `run`, `replay`, `diff`, `fuzz` | Where do the first two runs disagree? |
| [Get a crowd through a closing gate](#change-a-route) | `scrim-nav`, `scrim-physics` | Who writes position this tick? |
| [Make a thrown object bounce and sound right](#throw-an-object) | `scrim-kit`, `scrim-physics`, `scrim-audio` | Did a single impact play several times? |
| [Put both hands on one handle](#hold-a-prop) | `scrim-gltf`, `scrim-anim`, `scrim-kit` | What happens just beyond reach? |
| [Diagnose a stiff turn or sliding foot](#measure-motion) | `MotionAnalyzer` | Do the body, joints and support points agree? |
| [Cross a world boundary and come back](#travel-and-restore) | `scrim-stream` | Can a late load replace newer data? |
| [Open a menu without triggering play](#route-input) | `scrim-ui`, `scrim-platform` | Does one press cause two actions? |
| [Find a missing or floating object](#inspect-a-frame) | `scrim-render-ir`, `scrim-render` | Is the object present before rasterization? |
| [Light a room or see through a surface](#choose-a-surface) | Materials, lighting, `SurfaceShader` | Does the effect follow geometry when the camera moves? |
| [Play on desktop or preview on the web](#choose-a-host) | `LiveSession`, `examples/web-three` | Can I replay what I just did? |
| [Explain a hitch](#measure-a-slow-frame) | `perf`, `metrics`, renderer statistics | Is it in a tick, scene extraction or rendering? |

## Start a game

Start with the [standalone example](../examples/outside/README.md) for a simulation,
or the [courtyard](../examples/sandbox/README.md) for a zero-asset 3D view.
The first two commands exercise a game in its own Cargo workspace without a graphics device.

```sh
cargo run --locked --manifest-path examples/outside/Cargo.toml -- describe --game examples/outside/game.toml
cargo run --locked --manifest-path examples/outside/Cargo.toml -- test examples/outside/scenarios/smoke.toml
```

1. Find `surge` and `dispatch_order` in the description. Compare the payload of that
   command with [the input at tick 15](../examples/outside/scenarios/smoke.toml).
   Use the names the game reports, including namespaces.
2. Follow one delivery through [the plugin](../examples/outside/src/lib.rs).
   Register data, declare each system's reads and writes, then schedule the systems.
   Put rules such as who gets paid and how much in the game.
3. Assert the outcome. The example checks the maximum credit balance and requires
   at least three deliveries. A balance alone could pass if the player started rich.

**Where should state live?** If changing it can affect a future tick, give it to the
simulation and test snapshot/restore. Use reflected data for values you want to inspect
or override. Use the domain plugins' snapshot-aware stores for complex data.
Have the view read `&Sim` to build a `Frame`. A camera, image or profiling toggle
must never decide a hit or advance a timer.

For another domain, check its registration instructions before adding it to both
`Game::plugins` and `game.toml`. A Cargo dependency alone runs no systems.
Use `ctx.dt()` for a time step, `ctx.rng()` or keyed randomness for variation,
stable iteration order and [Scrim math](../crates/scrim-math/src/lib.rs) for simulation.
Copy the [determinism lint configuration](../clippy.toml) into a standalone workspace.
Set `disallowed_methods = "deny"` under `[lints.clippy]` as in the
[example manifest](../examples/outside/Cargo.toml) and run Clippy.

## Keep a reproduction

Capture the inputs that caused the bug and a short trace of the symptom.
This example records a run, samples one resource every ten ticks, then replays it.

```sh
mkdir -p .scrim-out
cargo run --locked --manifest-path examples/outside/Cargo.toml -- run examples/outside/scenarios/smoke.toml \
  --print treasury.credits --every 10 --trace .scrim-out/credits.jsonl --record-inputs .scrim-out/orders.json
cargo run --locked --manifest-path examples/outside/Cargo.toml -- replay .scrim-out/orders.json \
  --scenario examples/outside/scenarios/smoke.toml
```

Keep the scenario, seed, tick rate, overrides, input record and exact revision together.
Compare the `hash` fields from `run` and `replay`. Pass `--expect-hash` followed
by the original hash to make replay fail on a mismatch. For two scenarios, use
`diff` with `--ticks` at a known bad tick. Its `first` field identifies a difference
at that tick. Compare earlier ticks to find when the divergence began, including
transient differences that disappear later. You can also diff snapshots or inspect
paths with [the control protocol](../crates/scrim/tests/control_protocol.rs).

If you have a **rule** but no failing input, put it in a `[[sim.invariant]]` or
`[[sim.detector]]` and run `fuzz` with `--out-repro`. Fuzzing checks those continuous
conditions. Run `test` separately for final expectations and game assertions.
Check `original_failure` against `failure` after shrinking. When `repro_file` is
present, run `test` on it. Keep the case if it catches the intended fault and the
rule actually sees samples.

## Change a route

For a courier that must reach a gate, keep the destination and decision to
wait, turn back or reroute in game code. Give `scrim-nav` the walkable
[surfaces](../crates/scrim-nav/src/builder.rs) and a `NavAgent` with a radius,
target and acceleration limit. Model a door with a `NavObstacle`. Update it
before steering. Set `blocks_path` when it should affect path planning too.

- **Choose one mover.** With navigation alone, let it integrate transforms.
  With a physics character, set `NavConfig.integrate_transforms = false`.
  Schedule a bridge after `nav::step` and before `physics::step`. Copy the
  agent's desired planar motion from `NavAgent.velocity` into
  `CharacterController.desired_velocity` and let physics move the body.
- **Brake before changing focus.** [`request_stop()`](../crates/scrim-nav/src/types.rs)
  keeps velocity for subsequent braking steps. `clear_target()` zeros it immediately.
  `set_target()` can interrupt braking. The game still chooses how the body turns.
- **Filter obstacles per agent without splitting polygons.** Keep `NavAgent.mask`
  for walkable surface areas, and pair `NavAgent::with_obstacle_layer_mask` with
  `NavObstacle::with_agent_layer_mask` when a local reserved-space obstacle should
  deflect passersby while letting a contact actor pass through in the same `nav::step`.
- **Try to break it.** Close the gate mid-route, wait for rest, then reopen and
  retarget. Test a saturated replanning budget and a second agent approaching from
  the other side. `nav::no_overlap` checks peak overlap against `max`.
  `nav::on_navmesh` checks current positions against `max_dist`. Check it at
  intermediate ticks too. Use `nav::all_arrived` with active destinations.

[Obstacle ordering](../crates/scrim-nav/tests/ordered_obstacles.rs) ·
[Steering and replanning tests](../crates/scrim-nav/tests/nav_determinism_and_queries.rs)

```sh
cargo test --locked -p scrim-nav --test nav_determinism_and_queries issue_286_graceful_mid_route_stop
```

Check the test count. A stale name filter can exit successfully with zero tests.

## Throw an object

A rotating tool released from a moving hand needs more than the owner's velocity.

1. Pick **one** [physics plugin](../crates/scrim-physics/src/lib.rs).
   `PLUGIN` handles linear dynamics. For this throw use `ANGULAR_PLUGIN` and
   an `AngularBody` alongside the rigid body. Use unit transform scale on
   physical bodies and set dimensions on the collider.
2. Enable `scrim-kit`'s `physics-handoff` feature for the
   [bone-to-body handoff](../crates/scrim-kit/tests/qa_and_handoff.rs).
   Keep a `PropHandoffState`. Call `record_attached_sample` on two distinct
   simulation ticks before `release_attached_body`. One pose gives zero release
   velocity. Check the velocity at both the anchor and tip. A rotating parent
   can move the tip even while the anchor is still.
3. For a fast hit between ticks, [`sweep_capsule_sphere`](../crates/scrim-physics/tests/sweep_capsule_sphere.rs)
   answers a specific shape-pair question. Use `raycast_world` for a ray against
   world colliders. For a tether, see [distance constraints](../crates/scrim-physics/tests/distance_constraints.rs).
4. For sound, explicitly order `physics::step`, a game system that handles
   `ContactEvent`, then `audio::step`. Pick a cue from the materials and
   map normal impulse to gain. A resting contact can recur.
   Group by pair and define a threshold and cooldown in game time.
   Enable [`SUBSTEP_CONTACTS_PLUGIN`](../crates/scrim-physics/tests/substep_contact_events.rs)
   to catch brief contacts through `SubstepContactEvent`. Use one stream
   or deduplicate the two before playing sound. Keep [impulse tracing](../crates/scrim-physics/tests/contact_impulse_trace.rs)
   for diagnosis. Turning tracing off must leave gameplay unchanged.

Place the listener and emitter in world space. Capture the `scrim-audio` mix with
an `AudioCursor` and a sink. Keep `AudioConfig::mix_in_step` enabled (default;
disabling it leaves the tap ring empty), drain with `drain_sim` within the
`64`-block `TapRing` capacity (~0.34 s at 48 kHz), and verify `blocks_missed == 0`
on each drain plus cumulative `blocks_read > 0` across the run. Reusing the same
`AudioCursor` across `Sim::restore` automatically rebinds to the restored
transient `TapRing` from sequence `0`, so the first post-restore drain captures
every block mixed since restore without skipping or needing a manual reset.
Try an impact, sustained rest and enough simultaneous
hits to exhaust a voice budget. Register clip defaults once in `ClipMeta` (`bus`,
`priority`, `looping`); `Cue::new` and `Cue::spatial` leave those fields `None`
to inherit from `ClipMeta`, and `Cue::with_priority(p)` (or `Some(p)`) overrides
priority for a single cue (`AudioEmitter` carries concrete component fields that
override `ClipMeta`). Check `audio::audible` alongside `audio::no_clip`
and inspect dropped and stolen voices. A silent mix can have perfect headroom.
[Audio tests](../crates/scrim-audio/tests/audio_dsp_and_qa.rs) also restore a
snapshot mid-voice and compare the continuation without opening an audio device.

```sh
cargo test --locked -p scrim-kit --features full --test qa_and_handoff
cargo test --locked -p scrim-audio --test audio_dsp_and_qa
```

## Hold a prop

Start with [`scrim-gltf`](../crates/scrim-gltf/tests/gltf_import.rs).
Use `load_glb_bytes` for embedded data. The default `anim` and `render` features
cover animation and render data. Enable `jpeg` for JPEG images. Check scale,
rest transforms, joint indices and bind pose before tuning a solver.

- For a point target, start with `solve_two_bone_ik`.
  For an offset grip, specify the socket relative to the effector.
  When the preferred orientation is reachable but bends the end link past an
  authored cone relative to the incoming segment, use
  [`solve_two_bone_socket_swing_ik`](../crates/scrim-anim/tests/socket_swing_ik.rs)
  with a caller-supplied `EndSwingLimit` (`axis_local`, `max_angle_rad`) and
  inspect `swing_angle_rad`, `swing_limited`, `socket.twist_limited`,
  `socket.reach_limited`, and `socket.position_error`.
  For two grips on a shared handle, see
  [`solve_two_bone_paired_socket_ik`](../crates/scrim-anim/tests/paired_socket_ik.rs).
  Check the two socket residuals, including a deliberately unreachable target.
- For fingers against a shaped surface, use the
  [retarget contact tests](../crates/scrim-anim/tests/retarget_contact.rs).
  Check contact at the pads. Audit different points on the deformed mesh
  with [`scrim-kit`'s `qa` feature](../crates/scrim-kit/src/sdf_qa.rs).
  A point sample can miss penetration between samples or between frames.

## Measure motion

Capture an ordered series of `MotionFrame` values at the pose stage you actually
display. Include sample timing and enough frames before and after a transition.
Use [`MotionAnalyzer`](../crates/scrim-anim/src/metrics.rs) to separate symptoms.

| Symptom | Measurement | Control |
| --- | --- | --- |
| Foot slips on a moving lift | [`analyze_with_contacts`](../crates/scrim-anim/tests/foot_contacts.rs) with annotated support phases | Move the platform under a planted foot and measure relative motion. |
| Feet stay planted but the torso snaps | [`analyze_angular_motion`](../crates/scrim-anim/tests/angular_motion.rs) | Compare body and bone rotation across the turn. A quaternion sign change alone represents the same orientation. |
| Grip reaches the handle but a joint folds strangely | [`analyze_joint_angles`](../crates/scrim-anim/tests/joint_angles.rs) | Define axes and limits for this rig. Report ambiguous samples separately from passing samples. |

```sh
cargo test --locked -p scrim-anim --test foot_contacts --test angular_motion --test joint_angles
```

For an angle trace before setting thresholds, use
[`measure_joint_angles`](../crates/scrim-anim/src/angle_qa.rs). It returns signed
twist and swing samples for measurable frame and limit pairs. Use valid ranges
even for measurement. They don't clamp the returned angles. Examine the outliers
before turning a rig-specific range into a test.

**Can a pose pass the elbow check and still miss the intended arm position?**
Run the [two-link example](../crates/scrim-anim/tests/joint_coverage.rs).
Both poses have the same wrist position, link lengths and −90° elbow flexion.
The wrist orientation changes. With these axes, shoulder flexion relative to
the torso changes from 0° to 90° and twist from 0° to +180°. Choose which
measurements matter for the action.

```sh
cargo test --locked -p scrim-anim --test joint_coverage -- --nocapture
```

Check coverage by `(frame_index, limit_index)`. A frame can have one measurable
joint and one ambiguous joint even when `skipped_frames == 0`. Look up missing
pairs in `report.ambiguous` before deciding whether a pose passed.

Review the full move at playback speed and inspect the worst interval from
a second angle. A solver can hit both targets while the weight shift still looks wrong.

## Travel and restore

Use [`ChunkStreamer`](../crates/scrim-stream/tests/stream_residency_and_qa.rs)
for spatial residency. Set a visible radius, a prefetch radius at least that large
and a larger eviction radius. Give the streamer an anchor with velocity.
The game supplies cell payloads. Keep generation tokens with requests so an old
completion cannot silently overwrite a later request.

1. Preload and commit the starting visible cells before measuring pop-ins.
   Approach a boundary fast, reverse several times and then leave the area.
   Set commit bytes per tick separately from total resident bytes.
2. Save with requests pending. Restore and feed the same completions on the same
   ticks. Compare resident cells and hashes. [`StreamStore`](../crates/scrim-stream/src/lib.rs)
   includes pending work in its checkpoint. Keep host I/O timing out of the simulation.
3. Check `stream::no_popin`, `stream::no_thrash` and `stream::within_memory_budget`.
   Measure mesh and texture residency separately. A stream budget counts declared
   cell bytes and cannot tell you how much memory the driver holds.

```sh
cargo test --locked -p scrim-stream --test stream_residency_and_qa
```

## Route input

When a button also fires a weapon, trace the press from the host to both consumers.
A drawn menu alone does not decide who gets input.

- Give [`scrim-ui`](../crates/scrim-ui/tests/ui_layout_qa_and_suid.rs) the current
  viewport. Use `ui::probe` to identify a hit. Exercise focus, scrolling and
  activation with `ui::script` in a **test simulation**. This changes UI state
  and can emit events. A platform input recording won't reproduce direct calls.
- In the host, decide who owns a press before queueing gameplay actions.
  Test a press and release in one tick. For purely local browsing use a
  host-owned `UiEngine`. Commit the selection through
  a recorded command. The [paused equipment example](../crates/scrim-core/examples/paused_equipment.rs)
  shows how a paused step advances the tick and consumes input edges even with
  `ctx.dt() == 0`. Include those ticks in replay.
- Enable the `ui` feature in [`scrim-platform`](../crates/scrim-platform/Cargo.toml)
  for [UI compositing](../crates/scrim-platform/tests/ui_overlay.rs).
  Match pointer coordinates to the rendered viewport. Try a small viewport,
  doubled scale, the last item in a long list and focus loss while a key is held.
  Check `ui::readable` (which already checks `ui::no_unreachable_focus`). Also assert the gameplay
  consequence, such as an unchanged ammunition count.
- **Cancel uncommitted presses and mouse deltas on focus loss between ticks:**
  `LiveSession::handle_event` writes rising edges, mouse deltas, and bound commands
  straight into `Sim` so short taps work normally, and `PlatformEvent::Focused(false)`
  calls `Bindings::release_all` to release held levels without retracting edges,
  deltas, or bound commands already written before the next fixed tick.
  (`DesktopRunner` and `OverlappedDesktopRunner` route events immediately through
  `handle_event` and step via `step_frame_observing`.) In a custom host loop driving
  [`LiveSession`](../crates/scrim-platform/src/session.rs) directly, cancel uncommitted
  sub-tick gameplay input on focus loss or a modal open without advancing simulation
  time or breaking replay:

  1. Route window lifecycle events (`Focused`, `Resized`, `Occluded`, `CloseRequested`)
     immediately to `LiveSession::handle_event`, and route menu input directly to your
     host UI consumer instead of `LiveSession`. While `session.focused()` is `true` and
     no modal or menu owns input, stage live gameplay events (`Key`, `MouseButton`,
     `MouseMove`, `Wheel`) in a dedicated host-owned `Vec<(f64, PlatformEvent)>`
     stamped with `session.sim().tick() as f64 * session.clock().fixed_dt_s()`.
     (Guarding staging on `session.focused()` prevents stray events while unfocused
     from leaking if focus returns before the next fixed tick; keeping live input in
     its own vector avoids wiping future scripted events on `clear()`. Note that an
     immediate `Resized` updates `surface_size` before dispatch, so staged
     `MouseMove::pos` normalizes against dispatch-time size while `delta` is
     unaffected.)
  2. On an interruption before the next fixed tick, clear the uncommitted vector
     (`pending.clear()`) so uncommitted presses, deltas, and bound commands vanish and
     committed `InputRecord` history stays intact, then release previously held
     controls from committed ticks:
     - **OS focus loss:** call `session.handle_event(PlatformEvent::Focused(false))?`
       (leaving `session.focused() == false` until the OS sends `Focused(true)`).
     - **In-game modal/menu open while the window stays focused:** because
       `LiveSession` does not expose a standalone `release_all` helper (calling
       `bindings_mut` and `sim_mut` together borrows `&mut session` twice), release
       held controls without leaving `focused()` wedged `false` via:
       ```rust
       if session.focused() {
           session.handle_event(PlatformEvent::Focused(false))?;
           session.handle_event(PlatformEvent::Focused(true))?;
       }
       ```
  3. Advance with `LiveSession::step_with_timed_events` or
     `LiveSession::step_with_timed_events_until`, keeping `pending` intact across
     redraws that run zero fixed ticks.

```sh
cargo run --locked -p scrim-core --example paused_equipment
cargo test --locked -p scrim-core --test paused_equipment
cargo test --locked --manifest-path crates/scrim-platform/Cargo.toml --test session_headless issue_340_
```

## Inspect a frame

First separate three questions. Did the simulation put the object in the right
place? Did extraction submit it? Which surface actually covered the pixel?

1. Trace the object's simulated pose at the failing tick.
2. Build a [`Frame`](../crates/scrim-render-ir/src/ir/frame.rs) from that state.
   Give instances stable IDs and useful labels. Follow
   [`extract_scene` and `render_verbs!`](../examples/sandbox/src/lib.rs) to expose
   visual commands from a game binary. `inspect` computes bounds on the CPU.
3. Render the same ticks with `clip`. For an occlusion question, use
   [`Renderer::pick_visible_instance`](../crates/scrim-render/src/renderer/pick.rs)
   in Rust. It handles opaque and cutout geometry. A translucent layer may
   contribute color without owning the pick.

Try a healthy scene, then run the **same checks** against a planted failure.
The first command needs no graphics adapter. The clips need a supported adapter,
including a suitable software Vulkan implementation on a headless host (pass
`--backend software` on Linux to target Lavapipe deterministically, or `--backend auto`
on macOS/Windows).

```sh
mkdir -p .scrim-out
cargo run --locked -p scrim-sandbox -- inspect examples/sandbox/scenarios/courtyard.toml --at 60
# Linux Lavapipe; use --backend auto on macOS/Windows
cargo run --locked -p scrim-sandbox -- clip examples/sandbox/scenarios/courtyard.toml \
  --at 0,60 --width 320 --height 180 --backend software --out .scrim-out/clear.png \
  --check grounded:rover_0:0.0:0.05 --check no_overlap:rover_0:beacon_pillar:0.0
```

Run this last command separately. Expect exit **1**, `E-INVARIANT` and a sheet
showing [the injected defects](../examples/sandbox/scenarios/visual_bugs.toml).
Both checks should report `first_failed_tick` of 0. The rover floats 0.85 m
above the floor and intersects the pillar. Check `checked_samples` on both runs.
A missing adapter or a usage error would invalidate the exercise.

```sh
# Linux Lavapipe; use --backend auto on macOS/Windows
cargo run --locked -p scrim-sandbox -- clip examples/sandbox/scenarios/visual_bugs.toml \
  --at 0,60 --width 320 --height 180 --backend software --out .scrim-out/fault.png \
  --check grounded:rover_0:0.0:0.05 --check no_overlap:rover_0:beacon_pillar:0.0
```

`grounded` and `no_overlap` check world-space bounding boxes. They cannot
certify precise surface contact. `motion` can pass on camera motion alone.
Pair a visual check with a gameplay assertion and review the sequence.

## Choose a surface

| Goal | Try first | Verify |
| --- | --- | --- |
| Light a room with fixed geometry | [Baked lightmaps](../crates/scrim-render/src/renderer/lightmap_tests.rs) and [diffuse irradiance](../crates/scrim-render/src/renderer/diffuse_irradiance_tests.rs) | Move a dynamic object across a lighting boundary. Check seams and double lighting. |
| Reflect the scene on a floor | [Planar reflection](../crates/scrim-render/src/renderer/planar_reflection_tests.rs) for one plane or a [baked probe](../crates/scrim-render/src/renderer/reflection_probe_tests.rs) for local surroundings | Move the camera, then move the reflected object. A baked probe captures a fixed environment. |
| Tint glass or water by depth | [`TransmissionConfig`](../crates/scrim-render-ir/src/ir/material.rs) with `with_attenuation_color` and `with_attenuation_distance` | Put identical opaque cards behind one sheet at two depths, then exchange them. The tint should follow depth. |
| Paint a footprint across mesh seams | [`SurfaceFieldConfig`](../crates/scrim-render-ir/src/ir/surface_field.rs) ([tests](../crates/scrim-render/src/renderer/surface_field_tests.rs)) sampled by a `SurfaceShader` | Move the camera with the field fixed. If you shift the origin, remap the texels to keep the mark fixed in world space. |

Start with a [`scrim-kit` surface preset](../crates/scrim-kit/src/surface_presets.rs)
(feature `surface-presets`) before writing custom WGSL.
For [transmission](../crates/scrim-render/src/renderer/refraction_tests.rs),
set `frame.post_fx.hdr_pipeline = true` and a positive transmission factor (plus
a non-white `attenuation_color` for color tinting, and `with_attenuation_distance`
for Beer–Lambert depth absorption). Check `frame_rendering_telemetry` for
`refraction_active == true` and `refraction_fallback_reason == None`, and
`last_render_stats()` for a nonzero `refraction_passes` count.
Thickness controls refraction displacement. Attenuation distance is a separate
control measured in meters. Compare against constant tint with the distance unset.
Test screen edges and missing opaque receivers because this uses screen data.

```sh
cargo test --locked -p scrim-render --lib issue_298_repro_monotonic_depth_absorption -- --nocapture
```

This test requires a working adapter. It selects `Auto` on macOS and `Software`
elsewhere. On Linux, use a compatible software Vulkan driver such as Lavapipe.
Confirm one test ran. An initialization failure means the depth check never ran.
See [Linux GPU test troubleshooting](../CONTRIBUTING.md#troubleshooting-linux-lavapipe-gpu-tests)
for validation-layer and test concurrency issues.

### SurfaceShader budgets & best practices

`SurfaceShader` is intentionally scoped as a small, pure `eval_surface(in: SurfaceInput) -> SurfaceOutput`
material hook rather than a custom render pipeline or uber-shader. Its runtime
Render IR limits—[`MAX_SURFACE_SHADER_BYTES`](../crates/scrim-render-ir/src/surface_shader.rs)
(`16 KiB` per snippet), `MAX_FRAME_SURFACE_SHADERS` (`16` distinct active hooks
per frame), `MAX_SURFACE_SHADERS` (`64` registered catalog entries), and
`MAX_REGISTERED_SURFACE_SHADER_BYTES` (`512 KiB` aggregate)—exist for three
deliberate reasons:

1. **Bounded untrusted IR validation:** `Frame` is a serializable, content-hashed
   Render IR. Enforcing `16 KiB` directly inside the `serde` visitor bounds
   retained IR allocation, CPU WGSL preflight scanning, and hashing on untrusted
   input.
2. **Predictable compile latency & cache footprint:** Each active snippet is
   spliced into Scrim's `shader.wgsl` template (compiling one `wgpu::ShaderModule`
   per unique snippet hash and separate `RenderPipeline` variants per
   `(target, blend, skinned, reflection_cw, sample_count)` inside `scrim-render`'s
   `32`-module / `64`-pipeline LRU cache). Small hooks avoid driver compile
   hitches, high fragment register pressure, and slow software-Lavapipe tests.
3. **Clean material decomposition:** Keeping each hook compact pushes complex
   looks toward reusable parameterized hooks and baked textures instead of
   monolithic procedural branches.

Follow this order when authoring custom materials:

- **Reuse a preset first:** Check [`scrim-kit` `surface-presets`](../crates/scrim-kit/src/surface_presets.rs)
  before writing custom WGSL.
- **Parameterize and split cleanly:** Share one hook across related finishes via
  `Material::surface_params` (`[[f32; 4]; 4]`) so instances contiguous in
  `frame.instances` (all visible with the same opacity class; for translucents,
  still adjacent with ascending index after back-to-front depth sort) sharing
  `(is_custom, mesh, skin_palette, surface_shader, mat_key)` (keyed by shader
  content hash) still coalesce into one instanced draw, and put genuinely
  unrelated materials under separate shader keys (up to `16` active per frame /
  `64` registered).
- **Bake static detail into textures:** Put static multi-layer albedo, roughness,
  normal, or micro-surface detail into PBR textures—enabling
  `TextureData::with_mips(true)` on implicit-derivative material maps
  (`base_color`, `normal`, `metallic_roughness`, `emissive`) while keeping
  `micro_detail_texture`, `lightmap_texture`, `sun.light_filter`, and
  `surface_field` at `with_mips(false)` since they sample explicit LOD `0.0`.
  See [`skills/scrim-photoskin/SKILL.md`](../skills/scrim-photoskin/SKILL.md)
  for image-guided PBR baking. For dynamic world-space wetness, scorch, snow, or
  flow fields, drive
  [`SurfaceFieldConfig`](../crates/scrim-render-ir/src/ir/surface_field.rs)
  ([tests](../crates/scrim-render/src/renderer/surface_field_tests.rs)) instead
  of encoding giant procedural branches in WGSL.
- **Keep source readable with offline compaction:** When comments, formatting,
  or modular helper files push an annotated hook past `16 KiB`, enable
  `scrim-kit`'s `surface-authoring` Cargo feature
  ([`surface_authoring.rs`](../crates/scrim-kit/src/surface_authoring.rs)).
  It accepts up to `256 KiB` across `64` named fragments: `build_surface_shader*`
  compacts comments and whitespace to fit `<= 16 KiB` without relaxing Render IR
  bounds, enriches line-level CPU preflight errors with `[origin frag:line]`,
  and returns a `SurfaceSourceMap` (`remap_error_message`) mapping
  `scrim-render` Naga compile diagnostics back to exact `(fragment, line, col)`
  locations, while `compact_surface_fragments` reports per-fragment byte budgets
  even when oversized.
- **Pre-warm and inspect headroom:** Call `renderer.warm_passes(&frame)?` and
  `renderer.warm_surface_shaders(&frame)?` on a representative `Frame` before
  frame 0 (inside `with_renderer_init` on desktop; `warm_surface_shaders`
  supports up to `16` distinct active hooks per call and warms main-pass
  variants for `(hdr_pipeline, transparent_background, msaa_samples)` plus `Hdr`
  planar-reflection variants alongside `warm_passes`' active built-in passes,
  separate from lazy `pick_visible_instance*` or different-format / `1×` /
  opaque-bg probe bakes). If a later frame still reports
  `surface_shader_pipeline_misses > 0`, read
  `renderer.last_surface_shader_misses()` (`SurfaceShaderMissReport`) to see
  each newly compiled `(shader_key, shader_hash, target, blend, skinned,
  reflection_cw, sample_count, module_compiled)` variant (bounded to
  `MAX_SURFACE_SHADER_MISS_DIAGNOSTICS = 64` with `overflow_pipelines`), and
  check `Frame::surface_shader_budget()`, `Frame::texture_budget()`, and
  `Frame::custom_mesh_budget()` before hitting validation caps.
- **Respect pass scope:** `eval_surface` runs in the main color pass,
  planar-reflection pass, `Renderer::bake_reflection_probe`, and
  `Renderer::pick_visible_instance*` (`fs_pick`, opaque/alpha-cutout only).
  Directional/point shadow maps and occluded-highlight depth silhouettes do not
  run `eval_surface` and instead follow base `albedo[3] * base_color_texture.a`
  (set `cast_shadow = false` for procedural dissolves or author shadow cutouts
  in `base_color_texture`).

## Choose a host

**Desktop.** [`scrim-platform`](../crates/scrim-platform/src/lib.rs) has its own
Cargo workspace. Use [`LiveSession` tests](../crates/scrim-platform/tests/session_headless.rs)
to exercise input recording, focus loss, stalls and zero-size windows without
opening a window. Replay an `InputRecord` at a different presentation cadence.
Check live display pacing and device behavior separately.

```sh
cargo test --locked --manifest-path crates/scrim-platform/Cargo.toml --test session_headless
```

**Web.** Start with [the browser example](../examples/web-three/README.md)
for a WASM simulation and a Three.js view of frame data. Check a replay in the
simulation first. Verify materials in the renderer you plan to ship. A browser
preview cannot establish native shader or lighting parity.

## Measure a slow frame

Time the same route with the same inputs. Keep first use separate from steady
state and inspect slow frames as well as the median.

1. **Tick.** Run `perf run` with `--measure-snapshot`. For a paired simulation
   comparison, use [`perf ab`](../crates/scrim/tests/perf_and_metrics.rs) with
   `--require-same-hash` when behavior should stay fixed.
2. **Extraction.** Time building the frame separately. Inspect
   [`Frame::custom_mesh_budget`](../crates/scrim-render-ir/src/ir/frame.rs) for
   registered versus referenced meshes. Try `retain_referenced_custom_meshes`
   after all instances are present. Removing entries changes the IR hash, so
   check the visible output and confirm the simulation hashes still agree.
3. **Render.** Enable [timing](../crates/scrim-render/src/renderer.rs) with
   `set_timing_enabled(true)`. Read `last_render_stats()` and `last_frame_timing()`
   after a successful measured render. For GPU timings use
   `Renderer::new_with_gpu_timestamps` on a supported adapter and drain
   `poll_gpu_timings()`. Match delayed results by `(frame_seq, view_index)`.
   Include readback for capture and measure live presentation on its own.
4. **Verify.** Repeat the unchanged build to establish variation. Compare
   simulation hashes, `Frame::ir_hash()` and images at matched ticks.
   Equal simulation hashes can accompany different frames, and equal frame
   descriptions can still produce different pixels across devices.

```sh
cargo run --locked --manifest-path examples/outside/Cargo.toml -- perf run examples/outside/scenarios/smoke.toml \
  --warmup 1 --iters 3 --measure-snapshot
```

Three iterations are a smoke test. For a performance decision keep the raw
results, include a second workload, and [check the cost of the whole change](../skills/scrim-lean-perf/SKILL.md).
