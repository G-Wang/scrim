# Contact Plan

In a projected Gauss–Seidel sweep the upper of two stacked boxes can load
a floor contact the solver has already visited. Each visit needs current
velocities and impulses. Contact points and lever arms stay put. The angular
solver prepares those fixed terms once. The default stays at six velocity
sweeps per substep.

## What is safe to reuse?

| Data | Lifetime |
| --- | --- |
| Contact identity, normal, point, bias, friction, body positions, inverse masses and world inverse inertia | Fixed during this velocity solve |
| Converted normal, lever arms and normal effective mass denominator | Prepared on the first visit |
| Tangent basis, two diagonal coefficients, cross term and determinant | Prepared the first time friction actually runs |
| Linear and angular velocities, normal impulse, tangent impulse and reported normal impulse | Updated in order, immediately visible to the next visit |

Keep the original arithmetic inside each update, including the post-normal
velocity used for friction. A sensor or a row with a nonpositive denominator
does no work. If the **entire** first sweep leaves all state untouched, later
sweeps would receive identical inputs. A friction visit conservatively keeps
the loop running. There is no tolerance-based exit.

Contact Plan applies to `ANGULAR_PLUGIN` with more than two sweeps and no
active constraints. It prepares one row per solid contact and reuses only capacity
across substeps. Empty and all-sensor lists skip preparation. Short angular
solves use the serial pass. Position corrections are unchanged.

**With distance constraints.** An enabled `DistanceConstraint` with
`CONSTRAINTS_PLUGIN` selects the serial `f64` loop for both `PLUGIN` and
`ANGULAR_PLUGIN`. A moving pin can load a contact that was quiet on the first
visit. The next contact pass must see that load. The moving-pin regression
starts a unit mass at rest on the floor. The pin sets a downward speed of
1 m/s after every floor visit. The accumulated support impulse after k passes
is k−1 N·s. Lean checks both quantities. The Rust test reads the impulse
trace and final velocity. A missing last pin update leaves this trace
unchanged but the mass at rest.

## Checks and assumptions

[The optional Lean proof](../proofs/ContactPlan.lean) treats preparation and
updates as arbitrary pure functions. It proves ordered sweep equivalence,
then proves that combining preparation with the first sweep and skipping
future work on exact quiescence preserves the result. This requires the
fixed inputs above, correct cached coefficients and a sound negative
change flag. The lazy-fill lemma assumes an initialized slot holds the
coefficient determined by the same geometry. No associativity or real
arithmetic assumption is needed for these scheduling arguments.

Source guards check [dispatch](../crates/scrim-physics/src/solver.rs) and
[the schedule](../crates/scrim-physics/src/solver/contact_plan.rs). They
reject three deliberate mutations. They cannot establish that each
visit uses the right fields. [Compiled tests](../crates/scrim-physics/src/solver/contact_plan/tests.rs)
compare velocity and impulse bits with the joint solver’s serial pass and
exercise shared bodies, late friction, stale geometry, signed zero, singular
friction matrices and nonfinite internal states. The pin test covers both
plugin combinations and checks angular velocity on the angular path.

```sh
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/ContactPlan.lean
cargo test --release --locked -p scrim-physics
cargo test --release --locked -p scrim-physics --lib angular_sweeps_bench -- --ignored --nocapture
cargo test --release --locked -p scrim-physics --lib stacked_contact_budget -- --ignored --nocapture
cargo test --release --locked -p scrim-physics --test contact_plan contact_tick_cost -- --ignored --nocapture
```

## Reading the benchmarks

**Cost at equal sweeps.** The first benchmark checks exact state, then
alternates order for 12 pairs. Modes 0–5 cover mixed, coupled, frictionless,
zero effective mass, upward-moving centers with spin and sensor-only rows.
Check `plan_bytes`.
Setup and one packet per solid contact plus spare capacity can erase a win.

**Residual speed within a budget.** The second compares six serial sweeps
with several prepared counts. It checks state bits at matching counts
before timing. Each batch has 256 contacts across 128 stacks of two, 64 of
four or 32 of eight unit masses. Each stack falls at 1 m/s with friction,
floor contact first, no bounce and no lateral motion.
Times include plan allocation and release. They exclude fixture resets,
contact detection, position correction, other systems and rendering.

For two masses the floor stops the lower one, then the pair shares the
remaining speed equally. The simultaneous inelastic solution is zero.
Lean’s `twoMasses` proves this recurrence in scaled integers. Rust checks
both velocities and normal impulses at all 32 counts. Going from six to ten
sweeps cuts residual speed from 1/64 to 1/1024 m/s. Compare times within pairs.
Taller stacks converge differently. Changing counts would affect replays.

**Order matters.** The [whole-tick test](../crates/scrim-physics/tests/contact_plan.rs)
spawns a static support first or uses an analytic floor after body pairs.
In the latter case only the lower mass stops on sweep one. Lean’s
`floorLast` gives upper speed 2^(1−k) m/s after k sweeps, twice the
floor-first residual. Rust tests both orders at all 32 counts.

Copy the integration test into a clean base checkout. Alternate the last
command above between revisions. Each row averages 32 whole ticks after
four warmups, restoring 128 columns before each tick. Restoration and
validation are untimed. Compare hashes at equal counts and support types.
The supports have different entity counts. No renderer runs.

## What can these tests miss?

Try ending a long solve after one sweep if every changed row is frictionless
and its normal impulse changed by at most 0.001 N·s. For two 1/256 kg spheres
at 1/4 m/s, each change is at most 1/1024 N·s. In both light cases the upper
sphere keeps **32 times** its expected speed after six requested sweeps.
The 64 frictional cases miss this shortcut.

The Lean model allows a fixed order and sweep cap per floor type plus one
shared small-impulse shortcut. For these faults and the two final vertical
velocities, both 32-sweep cases and either light case suffice. No two do.
Keep all 66 inputs. A bug specific to seven sweeps escapes the three, as
Lean checks. A shortcut on just one floor type can need the other light case.
