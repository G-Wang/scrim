---
name: scrim-lean-perf
description: Investigate a measured Scrim game-engine bottleneck using Lean to derive a cheaper algorithm or improve fidelity at fixed cost. Use for proof-guided optimization, checking Lean against Rust or WGSL, and auditing simulation or rendering speedup claims.
---

# Scrim performance with Lean

Start with the slow game. Finish by telling its developer exactly which work
got cheaper, which outcomes stayed the same, what changed for players, and
where the technique loses. A failed experiment can eliminate a whole line
of work.

Read the checkout's `AGENTS.md`, the relevant code and tests, and the
[engine stewardship guide](../scrim-steward/SKILL.md) in `skills/scrim-steward/`.
Follow the user's scope. For an audit, inspect existing evidence first.
Treat running jobs, using paid hardware and publishing as separate decisions.

## 1. Find work worth proving away

- Set one target. At **fixed output**, minimize wall time. At **fixed
  budget**, minimize a named error against a trustworthy reference. Define
  the acceptance test, workloads and what would disprove the idea up front.
- Reproduce a slow route in release mode. Record the engine and game
  revisions, inputs, seed, device, backend, resolution, switches and frame
  range. Keep a second route or game out of candidate selection.
- Locate the limiting path. Separate simulation, extraction, submission,
  GPU passes, queue waits, readback and display. Match GPU reports by `(frame_seq, view_index)`
  and count missing reports. CPU and GPU can overlap. Nested timers overlap too.
  Check one effect at a time to estimate opportunity. Never add those savings.
- Budget in milliseconds. A 52 ms frame needs roughly 35.33 ms removed
  to reach 60 FPS. Even eliminating 3 ms of serial work cannot do that.
  Choose a repeated operation large enough to matter for the stated goal.
  For CPU simulation throughput, measure ticks directly.

Check the budget before designing a shortcut.

- Count fragment textures on the **spliced** `SurfaceShader` path. It already
  uses 15 of 16 sampled textures under `wgpu::Limits::downlevel_defaults()`
  on this revision. Recount on the target branch. Keep `Renderer` stateless
  from `Frame` to image. Never hide frame history in a cache.
- Preserve `#![forbid(unsafe_code)]` and isolated simulations. Use ordered
  data without `HashMap`, `HashSet` or `thread_local!`. Check `clippy.toml`
  for banned floating-point operations including `mul_add`, platform math
  and native float `min`, `max` and `clamp`. Use `scrim-math`.

## 2. Make the theorem choose the algorithm

Write the slow, obvious specification first. Name the observable output and
give a counterexample to the tempting shortcut. Then ask which operations
can be skipped, shared or rescheduled **by proof**. Keep competing kernels
and their work counts separate from predictions about hardware.

| Opportunity | Question for Lean | Break it with |
| --- | --- | --- |
| Visibility or collision pruning | Does every rejected candidate have a valid witness? | Equal depth, boundary touches, cutouts |
| Branch-heavy shading | Can a finite search synthesize a shorter ordered program? | Reversed cuts, repeated corners, signed zero |
| Physics iterations | Which inputs remain invariant for a whole sweep? | Shared bodies, late friction, changed geometry |
| Independent reductions | Can operations interleave while preserving each lane's order? | Empty input, unequal tails, swapped bytes |

Prefer a statement about arbitrary pure operators or exact ordered tokens
when that keeps the floating-point operations unchanged. If the math itself
changes, model rounding, ranges and exceptional cases or supply an explicit
error budget. A real-number identity alone cannot license reassociation of
deterministic floats. For higher fidelity, identify exactly which physical
quantity improves and which model assumptions make the reference valid.

Use a small optional Lean file under `proofs/` following local conventions.
Check the claimed theorem, its domain, nonempty witnesses and `#print axioms`.
Exclude admissions, circular assumptions and unverified evaluation shortcuts.
State the scope of any optimality result, including the instruction set.
If the hot path has no interesting mathematical choice, say so and pick a
better target for this line of work.

## 3. Check the translation independently

Draw the boundary between the theorem, generated or hand-written program,
compiler and running engine. See [worked cases](references/cases.md) for
concrete proof obligations and negative controls.

1. Map each assumption to a field, branch, validation site or fallback in
   the actual caller. If a precondition fails, preserve the reference path.
2. Where feasible, emit a schedule, table or small full module from the
   same definition Lean proves. Compare with the checked-in source. A text
   guard checks drift. It cannot verify the emitter or the host language.
3. Run the **compiled** candidate against an independent simple oracle.
   Freeze the old path before editing. Include known answers, boundary
   cases and shuffled or adversarial workloads. Count actual executions.
4. In a disposable copy, deliberately break one critical assumption in
   the implementation alone. Pick an input where this changes a known
   answer. Verify the original passes, the mutation fails for the expected
   reason and the restored program passes. A missed counterexample exposes
   a blind spot. Check the build actually took the changed branch. Test
   a threshold at equality and on both sides. Never publish the mutant.
5. Test beyond the kernel. Compare all relevant replay ticks, state and
   Render IR, plus separate image or physical checks. Re-render unchanged
   controls. Investigate repeatable pixel differences even inside the noise
   range. Matching input hashes say nothing about rendered pixels.

## 4. Decide from paired measurements

Use the [experiment sheet](references/experiment.md) to plan and record a
comparison. Hold quality and workload fixed unless the question explicitly
trades them. Time the shipping path with diagnostics off. Report per-game
paired changes and losses, sample counts and hitch behavior. Screen ideas
on short windows. Confirm on full routes and unseen inputs. A faster kernel
can lose when setup, memory or synchronization dominates.

Ask a **fresh adversarial reviewer** to break the proof, its implementation
and the performance conclusion. Share the diff, reference and raw evidence
only within authorized boundaries. Give external reviewers a sanitized
reproduction. State the limits of what they could verify.
Request a concrete counterexample, missed workload, or reason to narrow the
claim. Fix blockers with regressions and recheck substantive revisions.
If required review is unavailable, report the gap and hold submission.

Use the smallest defensible outcome. Drop a loss. Keep uncertain or
hardware-specific benefits experimental. Recommend a default only with
evidence for its intended users and controls for unaffected paths. Respect
the current maintainer's requirements. Run the repository gates before
submitting or updating an authorized PR. Keep private games and receipts
out of public changes. Leave a reproducible public control when possible.

Finally, rerun the original profile with the accepted combination. Choose
the next theorem from the new limiting path. Earlier speedups may overlap.
