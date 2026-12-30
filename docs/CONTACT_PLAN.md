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

One or two sweeps use temporary rows. Longer solves use a vector in contact
order, skipping sensors. We only reuse capacity across substeps in a tick.
All-sensor and empty lists bypass preparation. The linear-only plugin and
position corrections are unchanged.

## Checks and assumptions

[The optional Lean proof](../proofs/ContactPlan.lean) treats preparation and
updates as arbitrary pure functions. It proves ordered sweep equivalence,
then proves that combining preparation with the first sweep and skipping
future work on exact quiescence preserves the result. This requires the
fixed inputs above, correct cached coefficients and a sound negative
change flag. The lazy-fill lemma assumes an initialized slot holds the
coefficient determined by the same geometry. No associativity or real
arithmetic assumption is needed for these scheduling arguments.

A source guard checks the [Rust schedule](../crates/scrim-physics/src/solver/contact_plan.rs)
and rejects two deliberate mutations. The guard cannot establish that each
visit uses the right fields. [Compiled tests](../crates/scrim-physics/src/solver/contact_plan/tests.rs)
compare velocity and impulse bits with the frozen serial equations and
exercise shared bodies, late friction, stale geometry and quiet rows.

```sh
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/ContactPlan.lean
cargo test --release --locked -p scrim-physics
cargo test --release --locked -p scrim-physics --lib angular_sweeps_bench -- --ignored --nocapture
cargo test --release --locked -p scrim-physics --lib stacked_contact_budget -- --ignored --nocapture
cargo test --release --locked -p scrim-physics --test contact_plan contact_tick_cost -- --ignored --nocapture
```

## Two different questions

**Same sweeps, lower cost.** The first manual benchmark compares the old
and prepared loops, checks exact state, and alternates order for 12 pairs.
Modes 0 through 5 cover mixed, coupled, frictionless, zero effective mass,
separating and sensor-only rows. Inspect `plan_bytes` and the small cases.
For long solves the extra storage is one plan per solid contact plus spare capacity.
Setup and memory traffic can outweigh reuse.

**Same budget, less residual motion.** The second benchmark compares six
serial sweeps against several prepared counts. Each batch contains 256
floor-first centered contacts in stacks of two, four or eight unit masses moving down at
1 m/s. No bounce or lateral motion. Friction is active. These tests include
plan allocation and release. Before timing, we check state bits against
the serial solver for every stack height at each matching sweep count.
Timings exclude resetting the fixture, detecting contacts, correcting positions, other systems and rendering.

For two masses in this fixture, the floor first stops the lower one. The pair
then shares its remaining speed equally. The simultaneous inelastic solution
is zero. Lean's `twoMasses` proves the recurrence in scaled integer units.
The Rust test checks both velocities and both accumulated normal impulses
for all supported counts. Going from six to ten sweeps cuts the residual from 1/64 to
1/1024 m/s. Taller stacks converge differently. Compare elapsed time in each
pair before drawing a budget conclusion. Changing the number of sweeps is a
separate gameplay and replay decision. No iteration counts change here.

**Contact order matters.** The [whole-tick test](../crates/scrim-physics/tests/contact_plan.rs)
uses two spheres and a support. Spawning a static support first puts that
contact first. The analytic floor instead follows body pairs. The first
sweep then stops only the lower mass. After k sweeps the upper speed is
2^(1−k) m/s, twice the floor-first residual. Lean's `floorLast` proves this
second recurrence. We test both orders through `Sim::step` at all 32 counts.

For a full simulation control, copy just the integration test into a clean
base checkout. Run the last command above in both revisions in alternating
order. Each row averages 32 whole ticks after four warmups on the same
128-column input restored before each tick. Snapshot restoration and
validation are outside the timer. Compare state hashes at equal sweep
counts and the same support type. The two support types have different
numbers of entities. These are controlled collisions without a renderer.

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
