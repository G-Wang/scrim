# Fencepost Sweep

For the separate HDR rendering experiment, see [Headroom Z](Headroom.md).

Experimental work for [#220](https://github.com/G-Wang/scrim/issues/220) on the `lean` branch. Lean is optional. The engine builds without it.

**Fencepost Sweep** is our working name for a guard on adaptive single-axis sweep-and-prune. Before taking an alternate sweep, check the first neighbor beyond the permitted count in each sorted row. One strict gap there certifies that all later neighbors are out of reach. The name refers to that test and the fallback rule. The underlying collision algorithm is well established.

For 1,024 unit boxes in a straight lane along Z, every X interval shares a point. The X sweep reaches the remaining-axis checks **523,776 times**. With centers a unit apart, a Z sweep reaches those checks **1,023 times**. The faces that just touch still count. Both sorts, allocation, the terminating gap comparisons and the entire contact solver still cost time.

## What changes

[The selector](../crates/scrim-physics/src/solver.rs) keeps X for fewer than 512 entries. It samples eight disjoint pairs in entity order and requires a strict Z gap in at least four. It then checks every entry for finite well-formed boxes, strictly increasing entity keys and a common X coordinate. If those checks succeed, it sorts the indices on Z.

With `n` entries, set `k = min(16, floor(n / 256))`. The final guard compares each box with its **(k+1)th successor** in Z order, if present. Any touch or overlap sends the batch back to X before emitting any pair. Each accepted row can reach at most two later candidates at 512 boxes, four at 1,024 and sixteen from 4,096 onward. A large static collider can therefore veto an otherwise useful change of axis. The heuristics can miss a good workload or spend time sorting twice. Either path emits the same canonically sorted entity pairs on valid inputs.

### Why the name

Suppose a row may visit at most two later boxes. Compare the current right endpoint with the **third** later left endpoint. In the second case below the third box touches the endpoint, so taking a shortcut could violate the limit.

```text
Current interval   Later starts, sorted     Decision for this row
[0, 10]            2    7    11    12       10 < 11   pass
[0, 10]            2    7    10    12       10 = 10   fall back
```

One failed row vetoes the whole switch. The engine never truncates a list of potential contacts.

### Prior work and portability

[Single-axis box pruning and persistent sweep-and-prune](https://www.codercorner.com/SAP.pdf) are established techniques. [Cannon.js](https://schteppe.github.io/cannon.js/docs/files/src_collision_SAPBroadphase.js.html) offers an axis selector based on position variance. [MuJoCo](https://mujoco.readthedocs.io/en/stable/computation/index.html#collision-detection) uses the direction of greatest spread of geometry centers. A large spread can coexist with two dense clusters. The guard here directly limits how many interval starts a row can reach. These references give context. There is no claim of priority or a measured advantage over those implementations.

Any engine rebuilding a sorted interval list could try the same check with its own axes and budget. The guard costs one linear pass **after** sorting. An incremental system must also consider the value of the order it already maintains. A [dynamic tree such as Box2D’s](https://box2d.org/documentation/group__tree.html) needs a different approach. The optimization changes how candidate contacts are found. It leaves the physics equations, integration step and contact solver alone.

## What Lean establishes

[The model](Broadphase.lean) uses ranks of finite endpoints and entity keys. Equal numeric coordinates have the same rank, including signed zeros. Rust’s `total_cmp` can refine those ties while preserving nondecreasing numeric order.

1. `gap` and `row_exact` show that a strict gap excludes the entire remaining suffix. The other primary-axis inequality follows from sorting and well-formed intervals.
2. `sweep_exact` gives the exhaustive list for that traversal order. `exhaustive_perm` shows that reordering the input preserves all canonical pairs, including multiplicities.
3. `same_ordered_pairs` gives **equality of ordered output lists** for X and Z given the permutation and ordering contracts of the two sorts. Order matters to the sequential solver.
4. `bounded_row` bounds the length of the prefix before the first gap for any limit `k`. Suffix index `k` is the (k+1)th successor. `emitted_le_candidates` connects this prefix to the modeled sweep. `bounded_output` proves a guarded batch emits at most `n × k` pairs before sorting. It puts no bound on timing.
5. `row_visits` expresses the row result as applying the remaining-axis predicate to that prefix. `visits_x` counts every pair when all X intervals meet. `visits_z` bounds the corresponding count by `n × k` under the guard.

### The portable claim

[`visit_reduction`](Broadphase.lean) proves **`511 × visitsZ ≤ 4 × visitsX`** for a permutation of the same boxes when X has a common point, every Z row passes its guard, `n ≥ 512` and `k ≤ floor(n/256)`. Thus at most **0.783%** as many pairs reach the other-axis checks on an accepted batch.

The arithmetic is short. X reaches `n(n−1)/2` pairs. Z reaches at most `nk ≤ n²/256`. Divide to obtain `n / (128(n−1))`, which is largest at `n = 512` and equals `4/511` there. For 1,024 boxes the bound is 4,096 visits, and the unit lane has only 1,023.

This counts modeled entries into the remaining-axis predicate. **The final overlap list stays identical** by the separate `same_ordered_pairs` theorem under the sort contracts above. The work bound alone would still hold for some unsorted inputs that miss contacts. Costs for the gap comparisons, sampling, guard, sorting, allocations, contacts and simulation are outside the bound. Rejected batches can cost extra. The number of candidates can still be quadratic in the number of boxes for dense X sweeps, with final ordering costs on top.

Lean checks the interval model. The finite-float correspondence, Rust implementation, sort contracts, entity-to-index mapping and solver behavior still need separate checks. The Rust [differential tests](../crates/scrim-physics/src/solver/broadphase_tests.rs) compare actual index lists for both axes against an all-pairs `Aabb3::overlaps` oracle. They cover signed zero, touching, ties, generation keys, 128 seeded scenes, selector boundaries and the dense regression. Invalid inputs retain the old X path.

## First local measurements

One arm64 macOS machine, Rust 1.100.0, release profile, during development. Times below are medians in microseconds. Ratios are medians of paired X/branch observations. Larger than one favors the branch. These synthetic measurements have no CI threshold. On the same machine, `cargo xtask verify` passed and all 43 standard hash cases matched the baseline byte for byte (aggregate `318257acdf2f4df8`). No x86_64 run is claimed.

### Full simulation tick

[Fixture](../crates/scrim-physics/tests/sweep_ticks.rs) · [paired rows](ticks.csv) · [comparison](compare_ticks.py) · [baseline](https://github.com/G-Wang/scrim/commit/9ae72d26c14b14758703f524a2eff839e18d2749)

| Fixture | X | Branch | Paired ratio | Branch faster |
|---|---:|---:|---:|---:|
| lane | 1,694.872 | 487.238 | 3.486× | 36/36 |
| grid | 530.404 | 526.438 | 1.005× | 21/36 |
| chains | 1,777.005 | 575.916 | 3.091× | 36/36 |
| sensor-128 | 70.727 | 70.355 | 1.006× | 7/12 |
| sensor-512 | 531.054 | 563.113 | 0.951× | 0/12 |
| sensor-1024 | 1,690.711 | 1,757.715 | 0.962× | 0/12 |

The three moving-body layouts use 1,024 dynamic spheres with zero gravity. Lane and grid begin with 512 overlapping pairs. Chains group four spheres at a time so adjacent contacts share bodies. Seeds 42, 1337 and 9001 shuffle spawn order. The sensor layouts use the indicated number of static colliders and one of them is a sensor. These preserve the adversarial Z ordering, with a single seed of 42. The largest sensor batch still pays for a rejected Z sort.

Each binary steps a fresh world for 20 ticks at 60 Hz. Each row in the CSV averages the last 16 timed `Sim::step` calls. The harness alternates binary order for 12 pairs per seed. Repeats of three scenes do not sample 36 independent games.

Outside the timer, all 20 ticks contribute the simulation hash, broadphase and contact counts and every field of each new contact event in send order to a digest. All 144 paired digests and contact totals matched the baseline. The fixture checks per-tick event counts, the 512 expected contacts in lane and grid and the 16 sensor contacts. A digest can miss differences. This fixture omits gravity-driven stacks, game logic, rendering, GPU work and frame pacing. The grid offers no convincing gain and the large sensors regress.

### One broadphase call

[Raw observations](broadphase.csv) include allocation, input sort, candidate checks, canonical output sort and deallocation. Both choices use the same compiled sweep kernel specialized to their axis. Each row summarizes 16 alternating pairs after warmup.

| Layout | Boxes | X | Adaptive | Paired ratio |
|---|---:|---:|---:|---:|
| small | 32 | 0.807 | 0.804 | 0.969× |
| below-threshold | 64 | 2.897 | 2.856 | 1.011× |
| lane-128 | 128 | 8.445 | 8.141 | 1.015× |
| lane-256 | 256 | 28.729 | 28.683 | 1.000× |
| lane-511 | 511 | 115.278 | 115.216 | 1.000× |
| threshold | 512 | 112.641 | 21.449 | 5.306× |
| wide-128 | 128 | 14.004 | 13.939 | 1.003× |
| wide-256 | 256 | 42.622 | 43.070 | 0.999× |
| wide-512 | 512 | 139.423 | 147.496 | 0.948× |
| wide-1024 | 1,024 | 481.597 | 501.830 | 0.960× |
| limit-512 | 512 | 110.965 | 31.406 | 3.528× |
| over-512 | 512 | 113.310 | 123.358 | 0.924× |
| limit-1024 | 1,024 | 454.957 | 129.557 | 3.596× |
| over-1024 | 1,024 | 467.597 | 479.894 | 0.963× |
| lane | 1,024 | 440.884 | 44.097 | 10.010× |
| separated-x | 1,024 | 37.636 | 37.753 | 1.001× |
| grid | 1,024 | 142.783 | 142.475 | 0.999× |
| dense | 512 | 508.688 | 508.927 | 1.000× |
| outlier | 512 | 507.448 | 508.177 | 0.999× |
| twin-clusters | 1,024 | 1,265.854 | 1,286.354 | 0.984× |

`wide` uses a Z span of 16, `limit` uses the permitted span and `over` exceeds that span by one. All three scramble Z with equal X minima. The rejected sort is most visible just over the limit at 512 entries.

## How it broke

- The first rule switched from 64 boxes if any two Z intervals were disjoint and all X intervals met. One outlier caused a loss in all 16 trials (0.970×). Sampling fixed that example.
- An independent adversarial review found two dense Z clusters. Every sample can show a gap while both clusters generate a **scrambled output of 261,632 pairs**. The final sort overwhelmed the saved work. Local medians were 1,457 µs on X and 14,705 µs with sampling alone. A 16-candidate guard rejected this case. Even with the final selector, the two-cluster control still loses about 2%.
- The next independent reviewer broke that fixed cap. With 128 equal X minima, a Z span of 16 and centers permuted by `89 × index mod 128`, the X output is already ordered. Z scrambles all 1,912 pairs. A local reproduction gave **0.266×** and lost 16/16 pairs. The regression also appeared in full ticks with a single sensor. Raising the cutoff to 512 and scaling the cap with batch size protects small batches. Unit tests cover the exact cap and the first excluded neighbor. The comparison refuses two paths to the same file, including hard links. Separate copies can still contain the same code. Check the revisions when building. The fixture now asserts the expected contacts and includes chains and sensors.
- A fresh review reproduced the documented losses and matched ordered pairs on 35 additional inputs. A late rejection can waste a sort. A second failure mode misses an opportunity entirely. At 512, 1,024 or 2,048 unit boxes, let `z = 2 × (i mod (n / 2))`. Each sample sees two coincident boxes. The full Z sweep would be sparse, but X is kept.
- Treat the tuned layouts as development data. Challenge each revision with a fresh independent agent. Look for dense outputs near the cutoff and a real captured game workload. Keep the losing cases. A win on the synthetic lane says little about frame rate.

## Repeat locally

From the root of this branch, using the optional Lean 4.36.0 toolchain for the first command, run

```sh
lean +leanprover/lean4:v4.36.0 proofs/Broadphase.lean
cargo test --locked -p scrim-physics --lib broadphase_tests
cargo test --release --locked -p scrim-physics --lib broadphase_cost -- --ignored --nocapture --test-threads=1
cargo xtask verify
```

Lean prints the axioms of five theorems. The timing test emits `sap,layout,count,pair,x_ns,adaptive_ns`. To compare full ticks, compile the same integration test against the archived baseline and the current checkout. Use separate target directories. The following assumes a full clone, POSIX shell, Python 3.11+ and the pinned Rust toolchain.

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/base"
git archive 9ae72d26c14b14758703f524a2eff839e18d2749 | tar -x -C "$d/base"
cp crates/scrim-physics/tests/sweep_ticks.rs "$d/base/crates/scrim-physics/tests/"
build_probe() {
  (cd "$1" && CARGO_TARGET_DIR="$d/$2-target" cargo test --release --locked \
    -p scrim-physics --test sweep_ticks --no-run --message-format=json) > "$d/$2.jsonl"
  python3 -c 'import json,sys
print(next(r["executable"] for r in map(json.loads,sys.stdin)
           if r.get("target",{}).get("name")=="sweep_ticks" and r.get("executable")))' < "$d/$2.jsonl"
}
base=$(build_probe "$d/base" base)
candidate=$(build_probe . candidate)
python3 proofs/compare_ticks.py "$base" "$candidate" > "$d/ticks.csv"
echo "$d"
```

The last command prints the temporary directory containing the results and both builds. The comparison rejects missing samples, zero contacts, changed contact counts and changed digests. Use a quiet machine and inspect individual rows. A different scene or architecture needs its own evidence.
