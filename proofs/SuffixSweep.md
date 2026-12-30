# Suffix Sweep

[Lean model](SuffixSweep.lean) · [Rust scan](../crates/scrim-nav/src/steering/lanes.rs) · [Surface test](../crates/scrim-nav/tests/ordered_obstacles.rs)

During steering, one push can change which obstacle matters next.
Walking the same list of nearby obstacles from the initial position can
miss a contact. Sorting candidates by cell can change contact order.

A concrete case starts at x = 7.75 m with a 2 m agent. The first 4 m post
at 7.5 pushes it to 13.5. The second post at 16.25 is now close enough to
push it back to 10.25. Keeping the original exclusions loses that second
push. Restarting from the first post repeats a contact. The test checks
the original residual overlap as well as position. This narrow gap still
doesn't fit the agent.

A second test places a wall at x = 13.5 m. The first post requests
x = 7.625 m, but the surface keeps the agent near 13.5. The second
post can still move it sideways. Refreshing from the requested point
instead would lose almost six metres of sideways motion.

## What the index buys

* Keep the original entity order. Each group of 64 obstacles gets sixteen
  bit sets per horizontal axis. Each bit stands for the same obstacle
  across all rows. Always visit boxes and large cylinders.
* Combine the current cell with its two neighboring cells per axis.
  Intersect the axes and include both endpoints for avoidance.
  The periodic buckets can include distant obstacles, which costs work.
* Visit the lowest set bit. After a push, use the actual position after
  the surface constraint, rebuild the mask and remove the consumed
  prefix. Missing bits in the last group never select a nonexistent item.
* Use a direct scan below 64 obstacles or four eligible agents. Agents
  with radius over 2 m always scan directly and never count toward that
  minimum. Nonfinite points use every occupied slot. No table survives a step.

A lone remote post can make a tight cluster look spread out. A post
128 m away can even land in the same periodic stripe. Counting separated
pairs also admits dense cases. Skipping only one sixth of the callbacks
was too little to cover the cost of indexing on a packed control.

Sampling every 32nd post of a 32-column grid sees just one column.
Use the entire distribution so a regular layout can still qualify.

The full rule counts eligible cylinders per 8 m stripe on each axis.
For each ring, test all sixteen windows of four consecutive stripes.
Each window also pays for every unconditional obstacle. Build the index
only if at least one axis fits every window into half the list. A query
with an adjacent prediction reaches at most four stripes per axis. Its
intersection can be no larger than either bound.

This bound is sharp given only one axis. Align all the other coordinates
at zero. Put the query and its prediction in the middle two stripes.
The mask now includes every obstacle counted by that window, even at
wraparound. A specific two-dimensional layout can still do better.

The half-list bound applies to completed indexed scans with a fixed
finite point, a radius up to 2 m and a prediction in the same or
neighboring stripes on both axes. It includes single-point scans.
It excludes construction time, distant predictions and moving contacts.
In one test a moving point starts with just 29 bits set, yet a chain of
pushes makes it visit all 64 posts. Another test moves the prediction
9 m from x = 15.5 to 24.5, reaching both halves instead of one.

A path query still receives the entire obstacle list. No position,
velocity, obstacle hash, event or path cache changes representation.

## Where Lean meets Rust

| Checked in Lean | Rust obligation |
| --- | --- |
| `assembled`, `prepared` | Set a slot once in the correct axis rows, or in the unconditional word. A signed cast truncates and saturates before the arithmetic right shift. |
| `near_preserved`, `reject` | Validated inputs, identical operation order and the rounding rules below. Every omitted cylinder must fail the original point query. |
| `after_bit`, `visit_exact` | The two shifts implement a strict suffix even at bit 63. Every position change must return the new point. Errors terminate immediately. |
| `charge`, `visit_exact` | Even after pushes, the callback count equals the number of occupied candidates seen by a full walk. Test membership for each slot at the position just before that slot. The opening count can be wrong. |
| `slot_exact`, `cover`, `charge_window`, `half` | A slot matches the two-point mask. The four-stripe counts on either axis bound the calls for the fixed queries above. |
| `tight` | The bound is attainable on a layout projected onto one axis. This is a statement about the masks. Movement rules may further restrict reachable endpoints. |
| `fixed_cost` | For a completed indexed scan with fixed points, the number of callbacks is exactly the initial number of set bits given enough fuel. Building and looking up masks also costs time. |

The model uses integer multiples of 2⁻¹⁴⁹ for finite binary32 inputs.
`Grid` requires monotone rounding and exact values at a short list of
representable endpoints. Products take two grid units as input scale and
return one. This only models comparisons with finite cutoffs. Positive
overflow in squared distances still exceeds the cutoff. `inhabits` checks
consistency with an example arithmetic, leaving IEEE arithmetic and the
compiler as separate obligations.

For indexed cylinders the validated radius used for the bound and slab
queries is the same x half-extent. The largest steering bound is
(4 + 2) + 1.5 = 7.5 m. Both endpoints must fail that test before skipping
the original steering body. Its extra clearances are applied inside that
body. For the other scans the first binary64 cylinder rejection uses
`(hr + r) * (1.0 + 1e-12) + f64::MIN_POSITIVE`, below 7 m even at 4 + 2.
A missing stripe implies at least 8 m on one axis. Every retained
obstacle goes through the original arithmetic.

In Lean an effect includes updating the steering or overlap accumulator.
In Rust `Ok(None)` can mean the accumulator changed while both query points
stayed fixed. That case uses the fixed-mask proof. Push-out returns
`Ok(Some(point))` to request a refresh. An absorbing error state models
early termination for the output theorem. Work counts on a failed call
can end earlier.

## Reproduce

```sh
cargo test --locked -p scrim-nav
cargo test --locked --release -p scrim-nav --test ordered_obstacles ordered_obstacle_steps -- --ignored --nocapture --test-threads=1
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/SuffixSweep.lean
```

Copy the integration test into the reference tree for the same release
comparison. It warms 20 ticks and times 360 simulation steps, verifies
progress and prints end hashes. Adverse controls include packed posts,
one remote post, one periodic alias and 86 or 256 shifted posts out of
512 at the old and new thresholds. Separate cases use only oversized
agents and a row-major 32 by 8 grid of posts.
The optional Lean command uses only `Std` and checks the five Rust fixture
words against the proved table construction. Those rows, the compiled
tests and cross-CPU replays check different parts of the translation.
They do not establish a proof of the Rust compiler or hardware.
