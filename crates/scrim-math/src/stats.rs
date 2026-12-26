//! Deterministic order statistics (medians and nearest-rank percentiles).
//!
//! Sorting uses IEEE-754 `total_cmp`, which defines a strict total order over
//! all values:
//! `-qNaN < -sNaN < -∞ < ... < -0.0 < +0.0 < ... < +∞ < +sNaN < +qNaN`.
//!
//! Note that `total_cmp` orders distinct `NaN` payloads differently (and places
//! negative `NaN`s below `-∞`). Simulation callers that need payload-invariant
//! statistics should filter or canonicalize `NaN` inputs via [`crate::bits`]
//! before sorting.

use std::cmp::Ordering;

/// A floating-point sample type supporting IEEE-754 total ordering.
pub trait Sample: Copy {
    fn total(&self, other: &Self) -> Ordering;
}

impl Sample for f32 {
    #[inline]
    fn total(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

impl Sample for f64 {
    #[inline]
    fn total(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

/// Computes the median of `values` (sorting in place by `f64::total_cmp`).
///
/// For an even number of elements, returns the arithmetic mean of the two middle
/// samples without overflowing on large finite values (if the two middle values
/// are `-∞` and `+∞`, IEEE-754 yields `NaN`). Returns `None` when empty.
pub fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(values[n / 2]),
        _ => {
            let a = values[n / 2 - 1];
            let b = values[n / 2];
            let sum = a + b;
            if sum.is_infinite() && a.is_finite() && b.is_finite() {
                Some(a * 0.5 + b * 0.5)
            } else {
                Some(sum * 0.5)
            }
        }
    }
}

/// Returns the upper middle element of `values` (sorting in place by `total_cmp`),
/// always selecting one of the input samples; returns `None` when empty.
pub fn median_high<T: Sample>(values: &mut [T]) -> Option<T> {
    values.sort_by(T::total);
    values.get(values.len() / 2).copied()
}

/// Computes the nearest-rank `p` quantile (`0.0 <= p <= 1.0`) of a slice already
/// sorted ascending by `f64::total_cmp`.
///
/// Rank index uses `((n as f64) * p).ceil() as usize` in IEEE-754 binary64
/// (deterministic on every architecture; note that binary64 representations of
/// some decimals such as `0.14` round slightly above the exact decimal, so
/// `ceil(100.0 * 0.14)` evaluates to `15`).
///
/// Returns `None` if `sorted` is empty, `p` is `NaN`, or `p` is outside `[0.0, 1.0]`.
pub fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    let n = sorted.len();
    if n == 0 || !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return None;
    }
    debug_assert!(
        sorted.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()),
        "E-MATH: stats::percentile requires input sorted ascending by f64::total_cmp"
    );
    let rank = ((n as f64) * p).ceil() as usize;
    let idx = rank.clamp(1, n) - 1;
    Some(sorted[idx])
}
