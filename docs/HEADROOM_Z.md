# Headroom Z

Depth priming can save expensive shading when several opaque surfaces cover the
same pixels. It costs another geometry draw per eligible batch. Check frame time
on a representative route, especially in sparse scenes or with heavy vertex work.

## Opt in after profiling

`DesktopRunner`, `OverlappedDesktopRunner`, `Renderer::new` and
`Renderer::from_device` all default to priming off on every adapter. This keeps
reference captures and ordinary gameplay on the same path. SDR, shadows,
probe bakes and the choice to use HDR are unchanged.

For a game with substantial opaque overdraw, test an explicit opt-in on
representative hardware. If you already have an initialization hook, put
the setter at its beginning, before `warm_passes`. Leave it off for reference
captures and any scene where the extra geometry costs more than it saves.

```rust
let runner = runner.with_renderer_init(|renderer, _sim| {
    renderer.set_depth_priming_enabled(true);
    Ok(())
});
```

A standalone host can call the same setter. `renderer.depth_priming_enabled()`
reports the requested setting. Draw counters show whether it was used.
Warming an enabled HDR frame prepares one camera pipeline and a second
pipeline if the frame uses planar reflections. Pass 1 depth priming is
automatically skipped while `msaa_samples == 4` is active (because pixel-center
`@builtin(frag_depth)` cannot safely upper-bound sloped per-subsample depths),
while `1×` Pass 0r planar reflection priming still runs.
`pass_setup.depth_prime_pipelines_built` counts builds.
Setup time is included in `hdr_ms`. Frame and per-view `depth_prime_draws` and
`reflection_prime_draws` are subsets of `opaque_draws` and `reflection_draws`
respectively. The totals include this extra work even with zero pixels saved.

## Why leave a gap?

Suppose a wall at depth 0.3 hides a room at 0.7. A cheap draw first stores a
limit just behind the wall, around 0.30001. The room can now fail the depth
test before lighting. The original wall still passes strict `Less`, writes
its real depth and shades normally. Storing 0.3 would reject the wall too.
The original draw order decides which of two surfaces tied at 0.3 wins.

The camera and mirrored passes use their own visibility masks and winding.
The primer shares the invariant vertex position and existing Depth32Float
attachment, masks all color writes, and binds only the existing frame group.
The shader proposes `min(1, z + 0.00001)` and uses clear depth on a failed
strict comparison. A larger gap can leave more shading work. No geometry
order, attachment format, binding limit or required device feature changes.

Whole batches stay out if any instance is masked, skinned, translucent or
missing world bounds. Custom-shaded billboards can change vertex coverage.
Mirrors also check the side of the plane on the CPU and use a scale-sensitive
clearance check on the interpolated height in the shader. Those margins are
engineering guards for floating-point cancellation.

## Proof and limits

[The optional Lean proof](../proofs/Headroom.lean) uses ordered ranks of finite
stored depths. At each sample it assumes the same ordered list of surviving
opaque fragments with fixed values, and a strictly closer real fragment for
each useful bound. Under these assumptions the final winner and depth are
identical and the number of successful color-pass depth writes cannot increase.
It does not verify GPU rasterization, floating-point interpolation, derivatives,
or execution time. The Rust build and CI need no Lean installation.

On Metal, [derivatives can vary across submissions](GPU_WORKFLOW.md#apple-silicon--metal-dense-overlap-derivative-caveat).
This can change color and, when a derivative feeds an alpha cutoff, coverage.
Excluding cutouts from the primer prevents them from supplying a false bound.
It cannot force identical evaluation of a later shader. Post-processing can
amplify small color differences. Keep image comparisons separate from exact
simulation and frame IR checks.

## Reproduce the controls

```sh
cargo test --locked -p scrim-render --lib depth_priming
cargo test --release --locked -p scrim-render --lib headroom_cost -- --ignored --nocapture
# Optional, with Lean 4.36.0 and its bundled Std
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/Headroom.lean
```

The manual hardware test compares single, front-first, tied, back-first and
disjoint geometry. Each CSV row reports layout, layer count, pair index, first
arm and milliseconds per frame off and on. It includes synchronous readback
at 640 × 360. Use it to see where extra geometry pays for itself. Measure a
game separately with its usual simulation, extraction, rendering and UI.
