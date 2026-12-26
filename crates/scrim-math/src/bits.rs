//! Canonical IEEE-754 floating-point bit encoding for cross-architecture hashing.
//!
//! IEEE-754 permits `-0.0` and `+0.0` (which compare equal but differ in sign bit)
//! as well as multiple quiet and signaling `NaN` payloads whose exact bit patterns
//! can differ between `x86_64` (SSE2) and `arm64` (NEON/FP). Collapsing zeros and
//! `NaN`s through this module guarantees identical state hashes on every platform.

/// Canonical quiet `NaN` bit pattern for `f32`.
pub const CANONICAL_F32_NAN: u32 = 0x7fc0_0000;

/// Canonical quiet `NaN` bit pattern for `f64`.
pub const CANONICAL_F64_NAN: u64 = 0x7ff8_0000_0000_0000;

/// Returns canonical IEEE-754 bits for `x`:
/// - Any `NaN` (quiet, signaling, positive, or negative) becomes [`CANONICAL_F32_NAN`].
/// - `-0.0` and `+0.0` both become `0x0000_0000`.
/// - All other finite and infinite values retain their exact IEEE-754 bit pattern.
#[inline]
pub fn canonical_f32_bits(x: f32) -> u32 {
    if x.is_nan() {
        CANONICAL_F32_NAN
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// Returns canonical IEEE-754 bits for `x`:
/// - Any `NaN` (quiet, signaling, positive, or negative) becomes [`CANONICAL_F64_NAN`].
/// - `-0.0` and `+0.0` both become `0x0000_0000_0000_0000`.
/// - All other finite and infinite values retain their exact IEEE-754 bit pattern.
#[inline]
pub fn canonical_f64_bits(x: f64) -> u64 {
    if x.is_nan() {
        CANONICAL_F64_NAN
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// Normalizes `-0.0` to `+0.0` and any `NaN` payload to the canonical quiet `NaN`.
#[inline]
pub fn canonical_f32(x: f32) -> f32 {
    f32::from_bits(canonical_f32_bits(x))
}

/// Normalizes `-0.0` to `+0.0` and any `NaN` payload to the canonical quiet `NaN`.
#[inline]
pub fn canonical_f64(x: f64) -> f64 {
    f64::from_bits(canonical_f64_bits(x))
}
