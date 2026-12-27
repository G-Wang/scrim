//! Scrim's bit-exact deterministic math kernel.
//!
//! Every function in this crate produces identical bits across `x86_64` and
//! `arm64`, in both `dev` and `release` profiles, without calling platform
//! `libm` transcendentals, hardware FMA (`mul_add`), or lane-divergent SIMD
//! reductions.
//!
//! # Modules
//! - [`bits`]: Canonical IEEE-754 bit encoding (`-0.0 -> +0.0`, canonical `NaN`).
//! - [`dmath`]: Bit-exact scalar transcendentals (`sin_cos`, `tan`, `atan2`,
//!   `asin`, `acos`, `exp`, `exp2`, `ln`, `log2`, `log10`, `powf`, `powi`,
//!   `hypot`, `cbrt`).
//! - [`hash`]: FNV-1a 64-bit functions, zero-alloc streaming [`hash::Fnv1a64`],
//!   and 128-bit [`hash::content_key`].
//! - [`rng`]: Named `Xoshiro256**` streams ([`rng::Rng`]) and [`rng::SplitMix`].
//! - [`stats`]: Total-ordered [`stats::median`], [`stats::median_high`], and
//!   [`stats::percentile`].
//! - [`colour`]: Deterministic Rec. 709, BT.601, and limited-range Y' luma.
//! - [`sdf`]: Exact analytical signed distance fields ([`sdf::SdfPrimitive`],
//!   [`sdf::SdfNode`]) and segment closest-point queries.
//! - [`spatial`]: Fixed-order `glam` wrappers (`dot4`, `normalize4`, `quat_mul`,
//!   `quat_rotate_vec3`, `slerp`, `nlerp`, `quat_from_*`), scalar [`spatial::SQuat`],
//!   [`spatial::Xform`], and deterministic [`spatial::PickCamera`] / [`spatial::Ray`].
//!
//! `scrim-math` enables `glam/scalar-math` (portable scalar Rust across all
//! architectures, eliminating SSE2 vs NEON SIMD/FMA divergence; note that
//! `Vec3A`/`Vec4`/`Quat` use 4-byte alignment in scalar mode).

#![forbid(unsafe_code)]

pub use glam;

pub mod bits;
pub mod colour;
pub mod dmath;
pub mod hash;
pub mod rng;
pub mod sdf;
pub mod spatial;
pub mod stats;
