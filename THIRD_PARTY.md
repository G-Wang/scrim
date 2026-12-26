# Third-Party Notices

Scrim is dual-licensed under `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).

Every vendored file, ported algorithm, or external asset added to this repository
must be recorded here with its upstream URL, copyright notice, and license before
a PR is merged.

## Algorithms Implemented from Published Descriptions

- **SplitMix64 and Xoshiro256\*\*** (`xtask/src/hash.rs`):
  Pseudorandom number generators designed by Sebastiano Vigna and David Blackman,
  released to the public domain (`CC0-1.0`). Implemented cleanly from their published
  specification (<https://prng.di.unimi.it/>).

- **FNV-1a 64-bit hash** (`xtask/src/hash.rs`):
  Fowler–Noll–Vo hash function (public domain; <https://www.isthe.com/chongo/tech/comp/fnv/>).
