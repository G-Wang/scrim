# Experiment sheet

Copy the relevant sections into a private lab note. Make a public summary
from safe aggregates and a shareable control. Replace game identities,
machine names and private assets with workload descriptions.

## Before tuning

| Record | Detail |
| --- | --- |
| Decision | What could ship, the budget or error target and a rejection condition |
| Identity | Exact base and change, patches, lockfiles, Rust and Lean versions, shader hashes, build profile, device and driver |
| Workload | Route, seed, input stream, start and end tick, warmup, frames, quality, output size, worker count, frames in flight |
| Split | Selection windows, untouched validation routes, cheap and hostile controls |
| Contract | Intended invariant or allowed error, reference, proof assumptions, observables and tolerance units |
| Attribution | Timing boundary, overlapping stages, missing samples and largest plausible saving |

Write one row per run or retain a pointer to the raw record. Useful columns
include `workload,route,pair,order,arm,frames,elapsed_ms,p95_ms,max_ms,
missed_budget,state_ok,ir_ok,quality_ok,notes`. Record the actual conditions
behind each flag. Missing data stays unknown. Never translate a skipped
test or an empty capture into a pass.

## Scrim diagnostics

A quick headless smoke test in the public sandbox is

```sh
cargo run --locked --release -p scrim-sandbox -- clip \
  examples/sandbox/scenarios/courtyard.toml --frames 4 --width 320 --height 180 \
  --backend auto --timings --check not_blank --check motion
```

Check the backend, active effects, `sim_hash`, `ir_hash` and `pixel_hash`
for each capture. Read GPU measurements only for `status = ready` and flag
`truncated` reports as partial. Both this clip and the manual depth test
below include synchronous readback. The manual probe times six-frame
batches on synthetic geometry. Measure gameplay pacing separately.

For GPU profiling in a game, request a timestamp-capable renderer with
`Renderer::new_with_gpu_timestamps`, call `set_timing_enabled(true)` and
check `gpu_timestamps_supported()`. The ordinary constructor does not
request timestamps. A snapshot from `last_frame_timing()` may contain
an earlier GPU result. Drain `poll_gpu_timings()` regularly and match
`(frame_seq, view_index)` within each renderer. After the final submission,
allow for delayed results with a bounded wait. On versions with the
buffered timing reports from #247, check the changes in
`gpu_timing_dropped_count()` and `gpu_timing_skipped_count()`. Report
unmatched frames, timeouts and unsupported timestamps explicitly. Older
versions can silently lose samples when the renderer reuses slots.

## Paired test

1. Pin inputs and build each revision in an isolated target directory.
   Record which engine the game actually links. Confirm the changed path is
   exercised. Keep the same settings on both sides. Use a separate labeled
   experiment for changes in resolution, features or iteration count.
2. Compare consecutive base and candidate runs in both orders on an idle
   machine. Avoid concurrent builds, captures and profiling. Use identical
   warmup and queue depth. Drain pending GPU work inside the measured
   boundary. Record startup, warmup and steady-state costs separately.
3. Compute each run's frame cost as `elapsed_ms / completed_frames`.
   Within each pair, record `base_ms - candidate_ms` and
   `base_ms / candidate_ms`. Positive savings favor the candidate.
   Report the median **of paired differences**, their range, wins and
   number of valid pairs, grouped by workload. Keep the arm medians too.
   Never pair independently collected medians. Match the baseline to the
   actual candidate in each trial, including any different iteration count.
   Include conflicting results and any exclusion rule with the raw rows.
4. Use per-frame samples for tails. Label CPU submit time, GPU pass time,
   completed-frame intervals and presentation intervals separately. A
   throughput average below 16.67 ms does not establish sustained 60 FPS.
   Show p95, worst frame and deadline misses when available. If only
   totals exist, say that pacing is unknown. If results change with order,
   repeat under quieter conditions or call the comparison inconclusive.
5. For a fixed-time fidelity claim, show the cost distribution against the
   stated budget, the baseline error and candidate error at that cost,
   plus harder cases. Avoid choosing the budget after seeing results.
   A solver residual measures a constraint violation. Validation against
   real-world measurements is a separate task.

Example for a single route, with illustrative numbers only. Pair 1 runs
base then candidate at 52 and 48 ms. Pair 2 reverses order and sees
candidate 53 and base 51 ms. Savings are +4 and −2 ms. The median is
+1 ms, but only one of two pairs wins and the later arm always wins.
Check drift before recommending a default.

## Proof and engine checks

On a checkout with Headroom Z, this is a small public starting point.
Adapt the proof and filters to the actual change. Confirm the intended
tests ran by name. An ignored manual cost probe belongs in a release build
on the relevant adapter. Keep timing out of correctness assertions.

```sh
(
set -eu
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/Headroom.lean
cargo test --locked --release -p scrim-render --lib depth_priming
cargo test --locked --release -p scrim-render --lib headroom_cost -- --ignored --nocapture
)
```

Before opening or updating a Scrim PR, run `cargo xtask verify` in the
actual checkout. For deterministic equivalence, run the following in
each clean worktree using different output paths for base and candidate.

```sh
(
set -eu
mkdir -p .scrim-out
d=$(mktemp -d .scrim-out/lean-check.XXXXXXXX)
cargo xtask hash --out "$d/dev.json"
cargo run --locked --release -p xtask -- hash --out "$d/release.json"
cargo xtask hash-diff "$d/dev.json" "$d/release.json"
echo "Checked $d"
)
```

Use `cargo xtask hash-diff` again between revisions. Inspect the cases,
especially any that changed intentionally. Same-host checks leave
cross-architecture parity unverified until independently exercised. Follow
the current repository rules for new cases, docs, clean-room checks and
review. An optional Lean check remains separate from the ordinary build.

## Hand off the decision

- **Scope** — changed code, triggering workloads, default state and rollback.
- **Proof** — exact statement, assumptions mapped to callers, work count,
  trusted pieces and what remains unproved.
- **Counterexample** — failed shortcut or mutation, observed failing check,
  regression after restoration, real input count and parity results.
- **Performance** — per-workload base and candidate, deltas, losses, tails,
  error units, settings and the next limiting stage.
- **Review** — independent findings, fixes and retest, verification commands,
  hash impact and skipped backends. Distinguish a local result from CI.
- **Decision** — adopt, opt in, investigate or reject, with one reason the
  decision could change. Leave the next agent a specific falsifiable test.
