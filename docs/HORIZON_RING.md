# Horizon Ring

A rectangular light can straddle the horizon of a shaded point. Inside Scrim's
linearly transformed cosine (LTC) shader we need the visible piece twice,
first in surface space and again after the specular warp. Every lit fragment
can do this for several lights. The opportunity is to simplify the decisions
while leaving the interpolation and integration formulas alone.

## What the search found

- **Physical quad.** Keep the old exclusions for masks 0, 5 and 10. Keep
  all four corners and the repeated last corner for mask 15. For each other
  mask, search rotations and run lengths against the original ordered vertex
  list. The four derived bitsets encode the rotation by two and one places
  and whether the run has one or three visible corners. The shader selects
  two directed cuts and repeats the last point to fill five slots.
- **Warped edges.** Try both orders of the two possible emissions with each
  of the 16 Boolean predicates on each site. Of these 512 possibilities,
  the search picks a cut when the signs differ, then the destination vertex
  when it is inside. Entry needs both emissions. Two sites are minimal in
  this instruction set. The five edges can yield seven pushes for arbitrary
  signs, so the streaming consumer has no six-element cap.

For example, if only corner 0 is inside, emit corner 0, cut(0,1), then
cut(3,0) three times. Reversing the last cut can change the result. For a
tiny denominator the existing helper uses its **first** endpoint. Reordering
a polygon with the same area could also change a floating-point sum.

## What to check

[The optional Lean file](../proofs/HorizonRing.lean) checks both search
results, the physical path for all 16 masks, and the warped path for an
arbitrary edge list and ordered consumer. Its embedded WGSL emitter and
source checks catch drift in the two dispatch functions. They also reject
a reversed cut and an inverted sign guard. Those text checks run separately
from the mathematical proofs.

[The GPU test](../crates/scrim-render/src/renderer/horizon_ring_tests.rs)
extracts both dispatch functions from the production shader. It swaps in
distinct integer tags for vertices and directed cuts. It runs all 32 warped
masks twice, using negative and exactly zero outside heights, against an
independent Rust walk. The area-light suite exercises the actual floating
point helpers. Neither the search nor the tag probe verifies the compiler,
driver, pixel parity or speed. No new bindings, passes or runtime knobs.

```sh
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/HorizonRing.lean
cargo test --locked --release -p scrim-render --lib horizon_ring_tests
cargo test --locked --release -p scrim-render --lib area_light_tests
cargo test --locked --release -p scrim-render --lib horizon_cost -- --ignored --nocapture
```

For an A/B, use two disposable copies of the change. Restore just
`crates/scrim-render/src/shader.wgsl` from the parent in one copy, keeping
the manual test identical. Build each with its own target directory.
Alternate the two release binaries in both orders on one idle adapter.
Check the adapter (automatic selection can pick software) and compare the
image digests across builds. Each `panels,count,height,ms,pixel_hash` row
averages 24 frames after four warmups at 960 × 540
with synchronous readback. Zero lights is a control. The elevated one- and six-light
rows cover the full physical mask and the warp. Six lower panels straddle
the horizon and exercise the rotation. Each lit row must be brighter than
the control. Measure a full game separately with
its resolution, lights, shadows, reflections and output settings held fixed.
Keep regressions and compare intermediate and final images on the target GPU.
