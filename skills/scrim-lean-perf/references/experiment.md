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
  --backend hardware --timings --check not_blank --check motion
```

Run the clip from the workspace root. Pin `--backend hardware` or
`--backend software` for repeatable comparisons. Record the selected
adapter too. The manual `headroom_cost` probe hardcodes `BackendPref::Hardware`.
Use `--test-threads=1` for GPU tests on Linux Lavapipe.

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
Call `set_timing_enabled(false)` for final paired shipping measurements
and restore the production constructor and frame loop.

## Paired test

For simulation comparisons within one game binary, use `perf run` to
establish a baseline and `perf ab` to interleave configurations in AB/BA
order. Inspect the paired deltas, Wilcoxon test, bootstrap interval and
Cliff's delta. Use `scrim metrics compare` for compatible saved reports.
In `perf ab`, A is the baseline and B is the candidate. The unit is the
whole batch of ticks. A negative `comparison.paired_median_delta_ms`
(median of B − A) favors B. The field `median_delta_ms` subtracts
the arm medians and `median_ratio` divides median B by median A when
defined. Check `lane` and the comparison's `verdict`, `power_sufficient`
and `reason`. Hash checks alone can set `judged` to true. Only the
`strict` lane enforces timing.

Use an external paired harness for separate binaries. The frame measurements
below report **savings**, reversing the sign and ratio convention. Measure
rendering on the actual frame path.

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
root=$(git rev-parse --show-toplevel)
cd "$root"
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/Headroom.lean
cargo test --locked --release -p scrim-render --lib depth_priming -- --test-threads=1
cargo test --locked --release -p scrim-render --lib headroom_cost -- --ignored --nocapture --test-threads=1
)
```

Before opening or updating a Scrim PR, run `cargo xtask verify` in the
actual checkout. For deterministic equivalence, run the following in
each clean worktree using different output paths for base and candidate.

```sh
(
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
mkdir -p .scrim-out
d=$(mktemp -d "$root/.scrim-out/lean-check.XXXXXXXX")
cargo run --locked --package xtask -- hash --out "$d/dev.json"
cargo run --locked --release -p xtask -- hash --out "$d/release.json"
cargo run --locked --package xtask -- hash-diff "$d/dev.json" "$d/release.json"
echo "Checked $d"
)
```

Use `cargo run --locked --package xtask -- hash-diff` on the two revisions'
output paths as well. Inspect any cases that changed. Same-host checks leave
cross-architecture parity unverified until independently exercised. Follow
the current repository rules for new cases, docs, clean-room checks and
review. An optional Lean check remains separate from the ordinary build.

Check the current gate list in `xtask` and `.github/workflows/ci.yml`.
Run the additional checks for the layers your change reaches.

- For WebAssembly, run the locked form of `cargo xtask wasm-check` with
  `cargo run --locked --package xtask -- wasm-check`.
- For the standalone desktop workspace, start with
  `cargo test --locked --manifest-path crates/scrim-platform/Cargo.toml`.
  Its default features are display-free. Check any affected feature
  combinations separately.
- For the renderer, include `cargo test --locked -p scrim-render --no-default-features`
  and the relevant `cli` and `gpu` configurations.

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
