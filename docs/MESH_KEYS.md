# CPU cost of changing mesh geometry

Scrim checks raw vertex and index bytes when it needs a cache key for a custom mesh. A hit can still mean reading the whole mesh. Inspect `FrameRenderStats::custom_mesh_rehash_bytes` together with `CpuTimingBreakdown::upload_prep_ms`. The latter also includes other preparation. Reuse a `PreparedMesh` for static geometry.

## Twin Fold

The two existing cache digests are independent. Each has a different prefix that includes its domain and the two element counts. After those prefixes, one reads vertices followed by indices and the other reads indices followed by vertices.

```text
                  first byte                             last byte
A                 [ vertex bytes             ][ index bytes      ]
B                 [ index bytes      ][ vertex bytes             ]
```

Each update depends on the previous value in its own row. The loop takes one byte from each row at a time so the processor can overlap the two chains of multiplies. It uses chained slice iterators and allocates no concatenated buffer. Changing the order of the two rows' updates preserves the order *within* each row.

Twin Fold is a working name for this use of instruction-level parallelism. Both FNV-1a digests, the cache lookup rules, the validation path and the separate canonical Render IR hash stay intact.

## Checks

```sh
cargo test --locked -p scrim-render-ir --lib mesh_hash_tests
cargo test --locked --release -p scrim-render-ir --lib raw_mesh_key_bench -- --ignored --nocapture
```

The first command compares against the former serial implementation, including empty slices, unequal sizes, ties, changed tails and raw floating-point bit patterns. The manual benchmark times both methods on identical generated grids with alternating order. It excludes construction, validation, uploads and rendering. Compare paired timings on the target CPU. Both the compiler and the amount of changing geometry matter. GPU-bound games may see little change in frame time.

The optional [Lean model](../proofs/TwinFold.lean) proves the two zipped folds return the same pair as independent folds for **every** byte update function and starting pair. The two orders have equal total length, so zip cannot drop a tail. Each starting value stands for the state after the domain and element counts.

The same Lean schedule prints [the Rust module](../crates/scrim-render-ir/src/mesh/content_hash.rs) that Cargo compiles. During the Lean check, executable guards compare the entire module with this output and check both byte-update implementations in `scrim-math`. Two intentionally crossed wires must fail the guard. Even a harmless formatting change can trip the check. Review the difference before changing the printer.

These guards check source agreement. The theorem covers the schedule. It assumes ordinary slice, chain, zip and byte-update semantics. The printer, prefix construction, casts, Rust compiler and hardware remain outside the proof. The independent Rust oracle and pinned small mesh exercise that boundary. Speed is a separate measurement.

```sh
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true proofs/TwinFold.lean
```

Lean uses the bundled standard library and is optional for Cargo builds and CI.
