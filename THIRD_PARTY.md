# Third-Party Notices

Scrim is dual-licensed under `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).

Every vendored file, ported algorithm, or external asset added to this repository
must be recorded here with its upstream URL, copyright notice, and license before
a PR is merged.

## Algorithms Implemented from Published Descriptions

- **SplitMix64 and Xoshiro256\*\*** (`crates/scrim-math/src/rng.rs`):
  Pseudorandom number generators designed by Sebastiano Vigna and David Blackman,
  released to the public domain (`CC0-1.0`). Implemented cleanly from their published
  specification (<https://prng.di.unimi.it/>).

- **FNV-1a 64-bit hash** (`crates/scrim-math/src/hash.rs`):
  Fowler–Noll–Vo hash function (public domain; <https://www.isthe.com/chongo/tech/comp/fnv/>).

- **Nearly Divisionless Unbiased Integer Range Sampling** (`crates/scrim-math/src/rng.rs`):
  Algorithm by Daniel Lemire ("Fast Random Integer Generation in an Interval",
  *ACM TOMACS*, 2019), implemented cleanly from the published algorithm.

- **Payne–Hanek Trigonometric Range Reduction** (`crates/scrim-math/src/dmath.rs`):
  Classic multi-precision argument reduction algorithm (M. Payne and R. Hanek,
  *ACM SIGNUM Newsletter*, 1983), implemented cleanly from first principles.

- **Shepperd's Matrix-to-Quaternion Extraction** (`crates/scrim-math/src/spatial.rs`):
  Classic numerical algorithm (S. W. Shepperd, *Journal of Guidance and Control*, 1978),
  implemented cleanly from the published derivation.

- **Delta Debugging (`ddmin`)** (`crates/scrim-core/src/monkey.rs`):
  Input minimization algorithm by Andreas Zeller and Ralf Hildebrandt ("Simplifying
  and Isolating Failure-Inducing Input", *IEEE Transactions on Software Engineering*,
  2002), implemented cleanly from the published algorithm.
