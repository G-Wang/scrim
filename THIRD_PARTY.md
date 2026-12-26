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

- **Cook–Torrance GGX Microfacet BRDF** (`crates/scrim-render/src/shader.wgsl`):
  Standard microfacet PBR formulation (B. Walter et al., *EGSR*, 2007; C. Schlick,
  *Computer Graphics Forum*, 1994; B. Karis, *Real Shading in Unreal Engine 4*, 2013),
  implemented cleanly from published equations.

- **ACES Filmic Tone Mapping Rational Fit** (`crates/scrim-render/src/shader.wgsl`):
  Rational approximation curve published by Krzysztof Narkowicz (2016,
  <https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/>,
  public domain / CC0), implemented directly in WGSL.

- **Segment–Segment Closest Points & 3D Separating Axis Theorem (OBB/OBB)** (`crates/scrim-physics/src/geometry.rs`):
  Standard computational geometry formulations from Christer Ericson, *Real-Time Collision Detection*
  (Morgan Kaufmann, 2004, §5.1.9 and §4.4.1), implemented cleanly from published equations.

- **Sequential Impulse (Projected Gauss–Seidel) Contact Solver** (`crates/scrim-physics/src/solver.rs`):
  Iterative impulse accumulation and Baumgarte positional stabilization formulation published by
  Erin Catto ("Iterative Dynamics with Temporal Coherence", *GDC*, 2005), implemented cleanly
  from published equations.
