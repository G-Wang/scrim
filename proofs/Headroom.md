# Headroom Z

Experimental HDR renderer switch on the [Lean branch](https://github.com/G-Wang/scrim/issues/220). **Off by default.** Try it when opaque fragment shading is expensive and much of it is covered by later geometry. A scene of small, separate objects can get slower.

```rust
renderer.set_depth_priming_enabled(true);
// Render the same replay, including HUD and a final GPU drain.
renderer.set_depth_priming_enabled(false);
```

This is a variant of [depth priming](https://docs.unity.com/en-us/engine/6000.3/manual/materials-and-shaders/shaders/writing-custom-shaders-urp/writing-shaders-urp/depth-only). The working name describes a strict gap behind a real opaque sample. We make no priority claim.

## Why leave a gap?

Scrim uses strict `Less`. With clear depth 9 and a single surface at 5, a depth-only pass that writes 5 causes the color pass to reject the surface itself. Changing color to `LessEqual` can give a later coplanar surface the win.

Instead, give the original color pass an initial upper bound. Here the primer found the last surface, blue, and wrote 5. A smaller depth is closer.

| Original color order | Depth | Starting at 9 | Starting at 5 |
| --- | ---: | --- | --- |
| Gray | 8 | Writes | Rejected |
| Green | 6 | Writes | Rejected |
| Red | 4 | Writes | Writes |
| Blue | 4 | Rejected | Rejected |

Both paths end at **red, depth 4**. Blue helped reject gray and green without changing which surface won the tie. A discarded surface at depth 2 writing 3 would incorrectly hide red. That example is why eligibility matters.

## What Lean checked

[Headroom.lean](Headroom.lean) models one sample with ordered finite stored-depth ranks. It allows arbitrary proposed depths, including a rounding tie, and any subset, order or duplication of genuine candidates.

- `guardZ` accepts a trial only when strictly farther than the candidate. A tie or reversal proposes clear. The primer combines proposals by minimum.
- `forget` proves that a later fragment strictly closer than both starting depths erases their influence. The first fragment at least as close as that witness wins against either starting depth.
- `headroom` preserves the final depth and payload. Use a unique fragment ID as the payload to express identity of the winner. The number of successful depth writes in the **original color pass** cannot increase. `fewer` gives a strict saving if the first fragment previously passed and is now rejected.

The premises are identical ordered, surviving opaque fragments in both executions and a genuine strictly nearer witness for every bound below clear. A color payload also requires identical shading inputs and results. Lean does not verify Rust, WGSL, clipping, depth conversion, interpolation, derivatives, actual GPU shader invocations or elapsed time. The cost theorem excludes all extra primer work. A GPU may shade fragments before testing depth.

## Implementation and limits

[Batch selection and pipeline](../crates/scrim-render/src/renderer/depth_priming.rs) · [depth shader](../crates/scrim-render/src/shader.wgsl) · [pass order](../crates/scrim-render/src/renderer/passes.rs) · [tests](../crates/scrim-render/src/renderer/depth_priming/tests.rs)

- After sky and before the original opaque draws, replay eligible batches in the same render pass. Cover the HDR camera, including split refraction, and its HDR planar reflection. Leave SDR and reflection probe bakes alone. The existing lighting, alpha, color order, strict comparison, transparency and refraction snapshot stay in place.
- Reuse the static vertex path, visibility mask, winding, buffers and instance range. The shader proposes `min(1, z + 0.00001)` at a nonnegative sample depth and falls back to 1 if strict separation fails. The gap is in projected depth units. Near the far plane it can reject nothing. One sample, `Depth32Float`, color writes masked, one existing bind group, no new textures or samplers. The two pipelines are lazy.
- Skip skinned and translucent draws, custom-shaded billboards, and an entire color batch if **any** member uses an alpha cutoff or lacks known world bounds. Never split a mixed batch to prime its neighbors. Check a mirror's whole box on the retained side, then check the interpolated position with a margin scaled by the transform inputs. Both margins are engineering safeguards.
- `last_render_stats()` counts the extra draws per view and in aggregate. `depth_prime_draws` is included in `opaque_draws` and `main_draws`. `reflection_prime_draws` is included in `reflection_draws`. The geometry draw count in a covered pass can double. No simulation or frame IR field selects this switch.
- [WGSL position invariance](https://www.w3.org/TR/WGSL/#invariant-attribute) requires matching computations. It gives no general guarantee for other interpolants or derivative-based cutouts. Even skipping a cutout as an occluder cannot prove it survives identically in both color passes. [Metal repeatability limits](../docs/GPU_WORKFLOW.md#apple-silicon--metal-dense-overlap-derivative-caveat) apply. Real scenes showed nonzero pixel differences. Use repeated controls and inspect depth, alpha and final color separately. For depth, use a GPU capture or the [in-crate readback tests](../crates/scrim-render/src/renderer/depth_priming/tests.rs). The public image contains color and alpha. Leave this disabled where exact visual parity is required.

## Adversarial checks

| Failed assumption | Counterexample and response |
| --- | --- |
| A transformed world box alone decides mirror clipping. | Y = 8193, scale = 128.09375 and translation = −1049472 give 0.125 with intermediate rounding and 0.09375 with contraction. They straddle a plane at 0.11. The shader checks transform scale. The mirror test reads back the primer alone for that card and a regular card. Where depth copies are supported, it also compares the complete mirror depth attachment in each mode. |
| The interpolated height alone captures the scale. | Opposite heights around ±4096 can cancel near the plane. The CPU vetoes straddling or marginal bounds even if the fragment appears safe. These rounding examples are arithmetic countermodels. |
| Every custom surface preserves the base vertex computation. | A user helper called `inverseSqrt` can collapse an upright billboard in the spliced shader. A full rectangle still wrote depth in the base primer. The depth regression reproduced on Metal. Custom-shaded billboards now skip priming. |
| The first material describes a whole run. | An alpha-tested middle instance can share the same texture key. The test keeps a hole open and verifies one original draw with zero extra draws. |
| Counting draws proves useful rejection. | A shader always returning 1 would submit draws and preserve the image. The tests call the production emitter and read its depth alone. They check both instances in a batch with a hidden prefix, near depth < bound < far depth, the clear fallback and near-plane clipping where depth copies are supported. |

## Reproduce

Run the proof with the optional pinned toolchain. No Lean installation is needed to build Scrim.

```sh
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/Headroom.lean
cargo test --locked -p scrim-render --lib depth_priming -- --test-threads=1
cargo test --locked --release -p scrim-render --lib headroom_cost -- --ignored --nocapture
```

The proof prints `propext` and `Quot.sound`. The manual cost test requires a hardware adapter. It uses the same renderer, verifies matching solid-color outputs, warms both modes, then alternates which arm goes first in a repeating off/on/on/off pattern. Each observation averages six synchronized renders including readback. No timing threshold gates CI.

### Public controls

Apple M2, Metal, 640 × 360, release, 12 pairs each. Columns give median milliseconds per render, median of paired off/on ratios and the count of pairs in which priming won. [All 60 pairs](headroom.csv) include the adverse results.

| Opaque layout | Off, ms | On, ms | Speed ratio | Faster |
| --- | ---: | ---: | ---: | ---: |
| One card | 0.573 | 0.581 | 0.987× | 4/12 |
| 12 front to back | 0.835 | 0.712 | 1.105× | 10/12 |
| 12 at equal depth | 0.642 | 0.685 | 0.949× | 2/12 |
| 12 back to front | 1.341 | 0.626 | 2.148× | 12/12 |
| 192 disjoint tiles, alternating keys | 0.770 | 0.843 | 0.916× | 0/12 |

These small fixtures isolate draw order and repeated submission overhead. The simple write count cannot explain every timing difference, including the front-to-back result. Profile the actual scene before opting in.
