# Worked cases

Use these as prompts for new proofs. Check the active engine revision
before relying on an example. These examples do not authorize changing a
default or imply a performance result on a different device.

## A bound that must leave room

In Scrim, see `proofs/Headroom.lean`, `docs/HEADROOM_Z.md` and
`crates/scrim-render/src/renderer/depth_priming.rs` where available.

Imagine a wall at stored depth 30 and hidden objects at 70. The color pass
uses a strict less-than test. Priming at 30 can reject the wall itself.
Priming at 31 lets the wall through while rejecting work behind it. A tie
between two real walls is still decided in the original draw order.

The proof obligation for each useful bound is an actual surviving fragment
strictly nearer than the bound, at this sample in this pass. Lean can prove
that starting with the minimum such bound gives the same final winner for
the same ordered fragment list. It can also bound successful depth writes.
It cannot infer whether the hardware runs an expensive shader early.

- Check the **stored** strict comparison after rounding. If it fails, use
  the clear depth. Check that each primer has witnesses in **its own**
  color pass. Camera and mirror masks can differ. Check sample counts too.
  Scrim skips main priming with 4× MSAA. A single-sampled mirror can still
  use it.
- Try a cutout that has a hole in front of a bright object. The proof's
  witness is missing in the hole. A failed coverage assumption can change
  the picture while leaving both the math and the Render IR digest intact.
- Test ties and depth order. Include disjoint faces. The extra pass has a
  cost even when there is nothing to cull. Compare whole images and latency.

## A search small enough to exhaust

In `crates/scrim-render/src/shader.wgsl`, `ltc_accum_clip_edge` emits the
vertices for each edge of a polygon. It calls `ltc_clip_horizon_edge` for a cut.
The two-guard solution below is already in that path. Rectangles first go
through `clip_quad_horizon_unrolled` (Horizon Ring, see `docs/HORIZON_RING.md`).
Keep these two operations distinct. For the edge problem label endpoints
inside if `z > 0` and freeze this ordered reference output.

| Start | End | Emissions in order |
| --- | --- | --- |
| Outside | Outside | Empty |
| Inside | Inside | End |
| Inside | Outside | Cut(start, end) |
| Outside | Inside | Cut(start, end), End |

Search two orders and two predicates from the 16 Boolean functions on
two inputs. That makes 512 programs. A solution emits a directed cut on
a crossing, then the end if inside. Entry needs both. This establishes
a lower bound on single-emission sites in this small language. It says
nothing about compiled instruction count or divergence.

Prove equality of the emitted list. Lifting it through an arbitrary ordered
consumer preserves a non-associative sum without assuming real arithmetic.
Generate the two guards from the solution. Run the actual shader dispatch
with tagged inputs that distinguish `cut(a,b)` from `cut(b,a)`. Reverse
the cut and require the check to fail. Then test real interpolation near
zero denominators, where the fallback can select the first endpoint.

## Physics at a fixed cost

A contact solver can repeatedly read the same geometry but see different
velocities on every visit. Split preparation from the ordered update.
Prove equivalence for arbitrary pure preparation and update functions
when every prepared field is invariant until the end of the solve.
Keep live impulses and velocities, contact order and arithmetic unchanged.
Rebuild the plan whenever positions or other dependencies can change.

On revisions with `CONSTRAINTS_PLUGIN`, an enabled `DistanceConstraint`
puts both the linear and angular physics plugins on the joint `f64` path.
A pin can push a stationary body downward just after a quiet floor contact.
Check both the floor impulse and the **final velocity**. One sweep with
a skipped pin can give the right impulse and the wrong velocity. Repeat
with each physics plugin. Inspect contact impulses in `ContactImpulseTrace`
and joint responses in `ConstraintTrace`. These public traces report
substep results at `f32` precision. To check internal `f64` parity, compare
both solvers before narrowing in a separate differential test. With
`SUBSTEP_CONTACTS_PLUGIN`, `SubstepContactEvent` includes pre-impulse
motion. Keep additional instrumentation outside the timed comparison.

Name the class of faults before calling a test redundant. Show that every
member passing the remaining checks also passes the proposed removal.
For a gap, exhibit one wrong result that the whole suite misses. Recheck
after each removal. Two individually removable tests can cover each other.

For a strict cutoff, test equality and the very next representable value.
A nondecreasing yes/no decision is pinned by the last rejection and the
first acceptance. Construct inputs that actually reach both values after
rounding. A dropout above the cutoff can pass both checks. Keep the wider
suite unless the monotonicity assumption is justified.

Test a chain of shared bodies, late friction, sensors and a second substep.
Deliberately cache a live velocity or reverse the contact order in a scratch
build. Compare every velocity and impulse, including internal precision.
Count setup, storage and short solves in the cost.

A separate experiment can spend the savings on more iterations. For a
one-dimensional toy stack, take two equal masses moving down at 1 m/s.
In each sweep the floor brings the lower body to rest, then the pair shares
its remaining downward speed equally. With no bounce, separation bias,
warm start or lateral motion, speed after `n` sweeps is `2⁻ⁿ` m/s in exact
arithmetic. Six to ten sweeps reduces this residual by 16×. Compare the
actual elapsed cost before claiming a fixed-budget improvement. Report wall time
separately and repeat the experiment on taller stacks. Extra iterations
can change simulation hashes and require a separate behavioral decision.

Suppose a cached six-sweep solve gets faster. Ten cached sweeps fit the
old six-sweep budget on centered stacks but exceed it on mixed contacts.
Keep six as the default. Evaluate the cache and the iteration count as
separate decisions. Time six against ten directly in each workload.
Record even apparently inactive costs such as friction calculations on
a stack with no sideways motion.

## A proof can stay green when Rust is wrong

See `proofs/TwinFold.lean` and `docs/MESH_KEYS.md` in Scrim.
A mesh cache key consumes two byte streams in a specified order. Prove
a schedule preserves each stream's ordered fold for arbitrary step functions.
Emit that schedule and compare the complete small Rust module when practical.
Separately pin known outputs and compare compiled code to the old serial
oracle, including both empty inputs and either tail being longer.

Swap two streams **in Rust only**. The abstract theorem should still hold.
The source guard and compiled differential test should fail independently.
If they both pass, check that the test loads the real module, uses distinct
bytes and runs the failing path. Keep a small permanent regression. Restoring
the file and rerunning closes the loop.
