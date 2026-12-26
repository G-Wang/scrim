//! Seeded deterministic pseudorandom number streams.
//!
//! - [`Rng`]: `Xoshiro256**` seeded through `SplitMix64` (public domain / CC0-1.0,
//!   Blackman & Vigna). Named streams (`Rng::stream(seed, name)`) isolate each
//!   system's draws so adding, removing, or reordering one system never perturbs
//!   another's sequence.
//! - [`SplitMix`]: compact single-word `SplitMix64` generator for lightweight
//!   procedural generation and test corpora.

use crate::hash::fnv64;

/// Advances a `SplitMix64` state `x` by one step and returns the mixed output.
#[inline]
pub fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic `Xoshiro256**` stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Creates an isolated stream named `name` from a world `seed`.
    ///
    /// Because `splitmix64` is a bijection on `u64`, four consecutive calls
    /// produce four distinct words and therefore can never produce the
    /// all-zero degenerate `Xoshiro256**` state.
    pub fn stream(seed: u64, name: &str) -> Self {
        let mut x = seed ^ fnv64(name.as_bytes());
        Self::from_splitmix(&mut x)
    }

    /// Creates an isolated stream from a `seed` and a slice of `u64` keys
    /// (for per-entity or per-tick sub-streams).
    ///
    /// Mixes `key.len()` so keys of different lengths (including `&[]`) are
    /// domain-separated from each other and from [`Self::from_seed`].
    pub fn keyed(seed: u64, key: &[u64]) -> Self {
        let mut x = seed ^ (key.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = splitmix64(&mut x);
        for &k in key {
            let mut mixed = x ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x = splitmix64(&mut mixed);
        }
        Self::from_splitmix(&mut x)
    }

    /// Seeds a generator directly from a single `u64` via `SplitMix64`.
    pub fn from_seed(mut seed: u64) -> Self {
        Self::from_splitmix(&mut seed)
    }

    fn from_splitmix(x: &mut u64) -> Self {
        Self {
            s: [splitmix64(x), splitmix64(x), splitmix64(x), splitmix64(x)],
        }
    }

    /// Returns the complete 256-bit internal state for lossless snapshotting.
    #[inline]
    pub const fn state(&self) -> [u64; 4] {
        self.s
    }

    /// Restores a generator from a state previously returned by [`Self::state`].
    ///
    /// Note: `[0, 0, 0, 0]` is the fixed point of `Xoshiro256**` and will always
    /// output `0`. Prefer [`Self::stream`], [`Self::keyed`], or [`Self::from_seed`]
    /// when initializing new streams.
    #[inline]
    pub const fn from_state(state: [u64; 4]) -> Self {
        Self { s: state }
    }

    /// Returns the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Returns a uniform `u32` from the high 32 bits of [`Self::next_u64`].
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)` with 24 bits of mantissa precision.
    #[inline]
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Returns a uniform `f32` in `[lo, hi)` (or `lo` when `lo == hi`).
    ///
    /// # Panics
    /// Panics if `lo` or `hi` is non-finite or `lo > hi`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "E-MATH: Rng::range requires finite bounds with lo <= hi (got [{lo}, {hi}))"
        );
        if lo == hi {
            return lo;
        }
        let u = f64::from((self.next_u64() >> 40) as u32) * (1.0 / 16_777_216.0);
        let v = (f64::from(lo) + (f64::from(hi) - f64::from(lo)) * u) as f32;
        if v >= hi { lo } else { v }
    }

    /// Returns an unbiased uniform `u32` in `0..n` using Lemire's rejection method,
    /// or `None` if `n == 0`.
    pub fn try_below(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return None;
        }
        let n64 = u64::from(n);
        let mut m = u64::from(self.next_u32()) * n64;
        let mut l = m as u32;
        if l < n {
            let threshold = n.wrapping_neg() % n;
            while l < threshold {
                m = u64::from(self.next_u32()) * n64;
                l = m as u32;
            }
        }
        Some((m >> 32) as u32)
    }

    /// Returns an unbiased uniform `u32` in `0..n`.
    ///
    /// # Panics
    /// Panics if `n == 0`. Use [`Self::try_below`] for fallible bounds.
    pub fn below(&mut self, n: u32) -> u32 {
        self.try_below(n)
            .expect("E-MATH: Rng::below requires n > 0")
    }

    /// Returns a uniform `bool`.
    #[inline]
    pub fn bool(&mut self) -> bool {
        (self.next_u64() >> 63) != 0
    }

    /// Returns `true` with probability `p` (`p <= 0.0` always false, `p >= 1.0` always true,
    /// `NaN` always false).
    ///
    /// Always consumes one draw for `0.0 < p < 1.0`; for boundary/NaN values,
    /// consumes no draw.
    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        if p.is_nan() || p <= 0.0 {
            false
        } else if p >= 1.0 {
            true
        } else {
            self.f32() < p
        }
    }
}

/// Single-word `SplitMix64` generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix(pub u64);

impl SplitMix {
    /// Creates a new `SplitMix` generator at `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the next `u64` output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.0)
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Returns a uniform `f32` in `[lo, hi)` (or `lo` when `lo == hi`).
    ///
    /// # Panics
    /// Panics if `lo` or `hi` is non-finite or `lo > hi`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "E-MATH: SplitMix::range requires finite bounds with lo <= hi (got [{lo}, {hi}))"
        );
        if lo == hi {
            return lo;
        }
        let u = f64::from((self.next_u64() >> 40) as u32) * (1.0 / 16_777_216.0);
        let v = (f64::from(lo) + (f64::from(hi) - f64::from(lo)) * u) as f32;
        if v >= hi { lo } else { v }
    }
}
