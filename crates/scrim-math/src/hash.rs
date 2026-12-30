//! Deterministic FNV-1a 64-bit hashing, streaming state hasher, and 128-bit content keys.
//!
//! All numeric writers encode values in little-endian byte order, and floating-point
//! writers normalize `-0.0` and `NaN` payloads via [`crate::bits`] so state hashes
//! agree bit-for-bit across `x86_64` and `arm64`.

use crate::bits::{canonical_f32_bits, canonical_f64_bits};
use glam::{Quat, Vec2, Vec3, Vec4};

/// FNV-1a 64-bit offset basis (Fowler–Noll–Vo, public domain).
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime (Fowler–Noll–Vo, public domain).
pub const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Computes the 64-bit FNV-1a hash of `bytes`.
#[inline]
pub fn fnv64(bytes: &[u8]) -> u64 {
    fnv64_extend(FNV_OFFSET, bytes)
}

// The optional proofs/TwinFold.lean guard matches the exact function text.
// Formatting changes and inline comments inside the body also require a guard update.
/// Extends an existing FNV-1a 64-bit hash `h` over `bytes`.
///
/// Satisfies `fnv64(a ++ b) == fnv64_extend(fnv64(a), b)`.
#[inline]
pub fn fnv64_extend(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Applies one word-wise FNV-1a mixing step with a full 64-bit word.
///
/// Note: this is a distinct word-level mixing step, not identical to hashing
/// `word.to_le_bytes()` byte-by-byte.
#[inline]
pub const fn fnv64_word(h: u64, word: u64) -> u64 {
    (h ^ word).wrapping_mul(FNV_PRIME)
}

/// Zero-allocation streaming FNV-1a 64-bit hasher for simulation state and test vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv1a64(u64);

impl Default for Fnv1a64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv1a64 {
    /// Creates a new hasher initialized to [`FNV_OFFSET`].
    #[inline]
    pub const fn new() -> Self {
        Self(FNV_OFFSET)
    }

    /// Creates a hasher seeded with an explicit starting state.
    #[inline]
    pub const fn from_seed(state: u64) -> Self {
        Self(state)
    }

    // proofs/TwinFold.lean also checks this function verbatim.
    /// Mixes raw `bytes` into the digest.
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.0 = fnv64_extend(self.0, bytes);
    }

    // proofs/TwinFold.lean also checks this function verbatim.
    /// Mixes a single byte.
    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.0 = (self.0 ^ u64::from(v)).wrapping_mul(FNV_PRIME);
    }

    /// Mixes a boolean as `0u8` or `1u8`.
    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    /// Mixes a `u32` in little-endian byte order.
    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Mixes an `i32` in little-endian byte order.
    #[inline]
    pub fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Mixes a `u64` in little-endian byte order.
    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Mixes an `i64` in little-endian byte order.
    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Mixes a length-prefixed UTF-8 string (`u64` byte length followed by bytes)
    /// so adjacent string boundaries cannot collide (`("ab", "c") != ("a", "bc")`).
    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    /// Mixes an `f32` using [`canonical_f32_bits`] (`-0.0 -> +0.0`, canonical `NaN`).
    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        self.write_u32(canonical_f32_bits(v));
    }

    /// Mixes an `f64` using [`canonical_f64_bits`] (`-0.0 -> +0.0`, canonical `NaN`).
    #[inline]
    pub fn write_f64(&mut self, v: f64) {
        self.write_u64(canonical_f64_bits(v));
    }

    /// Mixes a `Vec2` in `(x, y)` order with canonical float bit normalization.
    #[inline]
    pub fn write_vec2(&mut self, v: Vec2) {
        self.write_f32(v.x);
        self.write_f32(v.y);
    }

    /// Mixes a `Vec3` in `(x, y, z)` order with canonical float bit normalization.
    #[inline]
    pub fn write_vec3(&mut self, v: Vec3) {
        self.write_f32(v.x);
        self.write_f32(v.y);
        self.write_f32(v.z);
    }

    /// Mixes a `Vec4` in `(x, y, z, w)` order with canonical float bit normalization.
    #[inline]
    pub fn write_vec4(&mut self, v: Vec4) {
        self.write_f32(v.x);
        self.write_f32(v.y);
        self.write_f32(v.z);
        self.write_f32(v.w);
    }

    /// Mixes a `Quat` in `(x, y, z, w)` order with canonical float bit normalization.
    #[inline]
    pub fn write_quat(&mut self, q: Quat) {
        self.write_f32(q.x);
        self.write_f32(q.y);
        self.write_f32(q.z);
        self.write_f32(q.w);
    }

    /// Returns the finalized 64-bit FNV-1a digest.
    #[inline]
    pub const fn finish(&self) -> u64 {
        self.0
    }
}

/// Computes a 128-bit lowercase hexadecimal content key over length-prefixed `parts`.
///
/// Length prefixing guarantees `content_key(&[b"ab", b"c"]) != content_key(&[b"a", b"bc"])`.
pub fn content_key(parts: &[&[u8]]) -> String {
    let mut h = [FNV_OFFSET, 0x8422_2325_cbf2_9ce4u64];
    for part in parts {
        for &b in (part.len() as u64).to_le_bytes().iter().chain(part.iter()) {
            for x in &mut h {
                *x = fnv64_word(*x, u64::from(b));
            }
            h[1] = h[1].rotate_left(5);
        }
    }
    format!("{:016x}{:016x}", h[0], h[1])
}
