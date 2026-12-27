//! Game-seconds timing primitives ([`Cooldown`] and the cadence behind
//! `Ctx::every`) plus unhashed wall-clock telemetry histograms for system
//! profiling.
//!
//! All simulation timers count **game seconds** (`Ctx::dt`: fixed step ×
//! `Time.scale`, `0.0` while paused), never tick counts, so gameplay behavior
//! remains invariant under pause, hit-stop, slow motion, and changes to
//! `tick_hz`.

use crate::reflect;
use scrim_math::dmath;
use scrim_math::hash::fnv64;
use std::time::Instant;

/// Whether the current target provides a monotonic host wall clock.
///
/// Bare `wasm32-unknown-unknown` has no host clock (`Instant::now()` panics),
/// so [`StopWatch`] returns `0.0` ms there while native and WASI targets keep
/// wall-clock profiling. Simulation hashes never observe wall-clock values.
pub const HAS_CLOCK: bool = !cfg!(all(target_family = "wasm", target_os = "unknown"));

/// WASM-safe monotonic wall-clock stopwatch for diagnostic telemetry.
///
/// Strictly unhashed: never mix [`StopWatch::elapsed_ms`] into simulation state
/// or canonical hashes.
#[derive(Clone, Copy, Debug)]
pub struct StopWatch {
    start: Option<Instant>,
}

impl StopWatch {
    /// Starts a stopwatch using the monotonic host clock when available.
    #[inline]
    pub fn start() -> Self {
        Self {
            start: HAS_CLOCK.then(Instant::now),
        }
    }

    /// Returns elapsed wall-clock time in canonical non-negative milliseconds
    /// (`0.0` on targets without a host clock).
    #[inline]
    pub fn elapsed_ms(&self) -> f64 {
        self.start.map_or(0.0, |t| {
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if ms.is_finite() && ms > 0.0 { ms } else { 0.0 }
        })
    }
}

reflect! {
    /// Deterministic one-shot or repeating-on-demand timer stored in game seconds.
    ///
    /// Embed `Cooldown` directly inside any `reflect!` component or resource so
    /// it participates automatically in binary snapshots, JSON reflection, and
    /// canonical hashes.
    ///
    /// - `left > 0.0`: counting down (`!ready()`).
    /// - `left == 0.0`: ready and due to report on the next [`Cooldown::advance`]
    ///   with positive `dt`.
    /// - `left < 0.0`: finished and already reported (`ready()`).
    pub struct Cooldown {
        /// Remaining game seconds until ready (`<= 0.0` means ready; `< 0.0` already reported).
        pub left: f32 ["s"],
    }
}

impl Cooldown {
    /// Creates a cooldown with `seconds` of game time remaining.
    ///
    /// Negative or non-finite inputs clamp safely to `0.0` (due on the next
    /// running `advance`).
    #[inline]
    pub fn new(seconds: f32) -> Self {
        let left = if seconds.is_finite() {
            dmath::max(seconds, 0.0)
        } else {
            0.0
        };
        Self { left }
    }

    /// Restarts the cooldown to finish after `seconds` of game time.
    ///
    /// Starting with `0.0` makes it immediately [`Self::ready`] and still fires
    /// `true` once on the next running [`Self::advance`].
    #[inline]
    pub fn start(&mut self, seconds: f32) {
        self.left = if seconds.is_finite() {
            dmath::max(seconds, 0.0)
        } else {
            0.0
        };
    }

    /// Returns `true` iff the cooldown has elapsed (`left <= 0.0`).
    #[inline]
    pub fn ready(&self) -> bool {
        self.left <= 0.0
    }

    /// Advances the cooldown by `dt` game seconds (`ctx.dt()`), returning `true`
    /// on the single call in which it finishes.
    ///
    /// Does nothing (returns `false`) while paused (`dt <= 0.0`), for non-finite
    /// `dt`, or after the finish edge has already been reported.
    #[inline]
    pub fn advance(&mut self, dt: f32) -> bool {
        if !self.left.is_finite() || self.left < 0.0 || !dt.is_finite() || dt <= 0.0 {
            return false;
        }
        self.left -= dt;
        if self.left <= 0.0 {
            self.left = -1.0;
            return true;
        }
        false
    }
}

/// Deterministic phase-spread periodic cadence used by `Ctx::every`.
///
/// Returns `true` iff `key`'s hashed phase offset within `period` crosses a
/// period boundary during `[t, t + dt)`. Pure IEEE-754 `f64` `+`, `*`, `/`,
/// and `floor` guarantee identical decisions across `x86_64` and `arm64`.
///
/// Returns `false` when paused (`dt <= 0.0`) or when `t`, `dt`, or `period` is
/// non-finite or non-positive (`period <= 0.0`).
pub(crate) fn beat(t: f64, dt: f64, period: f64, key: u64) -> bool {
    if !t.is_finite() || !dt.is_finite() || !period.is_finite() || dt <= 0.0 || period <= 0.0 {
        return false;
    }
    if period <= dt {
        return true;
    }
    let frac = ((fnv64(&key.to_le_bytes()) >> 11) as f64) / ((1u64 << 53) as f64);
    let phase = frac * period;
    let lo = (t + phase) / period;
    let hi = (t + dt + phase) / period;
    if !lo.is_finite() || !hi.is_finite() {
        return false;
    }
    lo.floor() != hi.floor()
}

/// Unhashed wall-clock timing histogram per system (1/8-octave nanosecond
/// buckets, ~9% quantile accuracy). Strictly diagnostic telemetry — never mixed
/// into simulation hashes or snapshots.
#[derive(Clone, Debug)]
pub(crate) struct Timing {
    pub(crate) last_ms: f64,
    sum_ms: f64,
    pub(crate) n: u64,
    hist: Vec<u32>,
}

const TIMING_BUCKETS: usize = 64 * 8;

impl Default for Timing {
    fn default() -> Self {
        Self {
            last_ms: 0.0,
            sum_ms: 0.0,
            n: 0,
            hist: vec![0; TIMING_BUCKETS],
        }
    }
}

impl Timing {
    #[inline]
    fn bucket(ns: u64) -> usize {
        if ns < 8 {
            return ns as usize;
        }
        let octave = 63 - u64::from(ns.leading_zeros());
        (octave * 8 + ((ns >> (octave - 3)) & 7)) as usize
    }

    #[inline]
    fn floor_ms(b: usize) -> f64 {
        if b < 8 {
            return (b as f64) * 1e-6;
        }
        let octave = (b as u64) / 8;
        let sub = (b as u64) % 8;
        let shift = octave.saturating_sub(3);
        if shift >= 64 {
            return (u64::MAX as f64) * 1e-6;
        }
        (((8 + sub) as f64) * ((1u64 << shift) as f64)) * 1e-6
    }

    pub(crate) fn add(&mut self, ms: f64) {
        let safe_ms = if ms.is_finite() && ms >= 0.0 { ms } else { 0.0 };
        self.last_ms = safe_ms;
        self.sum_ms += safe_ms;
        self.n = self.n.saturating_add(1);
        let ns = dmath::clamp_f64(safe_ms * 1e6, 0.0, u64::MAX as f64) as u64;
        let idx = Self::bucket(ns).min(TIMING_BUCKETS - 1);
        self.hist[idx] = self.hist[idx].saturating_add(1);
    }

    #[inline]
    pub(crate) fn mean_ms(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum_ms / (self.n as f64)
        }
    }

    pub(crate) fn quantile_ms(&self, q: f64) -> f64 {
        if self.n == 0 || !q.is_finite() {
            return 0.0;
        }
        let clamped_q = dmath::clamp_f64(q, 0.0, 1.0);
        let want = dmath::max_f64((clamped_q * (self.n as f64)).ceil(), 1.0) as u64;
        let mut seen = 0u64;
        for (b, &count) in self.hist.iter().enumerate() {
            seen = seen.saturating_add(u64::from(count));
            if seen >= want {
                // The first bucket contains only zero whole nanoseconds.
                if b == 0 {
                    return 0.0;
                }
                return 0.5 * (Self::floor_ms(b) + Self::floor_ms(b + 1));
            }
        }
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooldown_counts_game_seconds_and_fires_once() {
        let mut c = Cooldown::new(0.25);
        assert!(!c.ready());
        assert!(!c.advance(0.0));
        assert!(!c.advance(-0.1));
        assert!(!c.advance(f32::NAN));
        let fired: Vec<bool> = (0..5).map(|_| c.advance(0.1)).collect();
        assert_eq!(fired, [false, false, true, false, false]);
        assert!(c.ready());

        c.start(1.0);
        assert!(!c.ready());
        assert_eq!(c.left, 1.0);

        // Zero-duration start is immediately ready and still fires once on next running advance.
        c.start(0.0);
        assert!(c.ready());
        assert_eq!(
            [c.advance(0.0), c.advance(0.1), c.advance(0.1)],
            [false, true, false]
        );
        assert!(c.ready());

        // Non-finite / negative durations clamp cleanly to 0.0.
        assert_eq!(Cooldown::new(-5.0).left, 0.0);
        assert_eq!(Cooldown::new(f32::NAN).left, 0.0);
        assert_eq!(Cooldown::new(f32::INFINITY).left, 0.0);

        let mut d = Cooldown::default();
        assert_eq!(
            [d.ready(), d.advance(0.1), d.advance(0.1)],
            [true, true, false]
        );
    }

    #[test]
    fn beat_is_rate_invariant_and_spreads_keys() {
        for hz in [20.0_f64, 30.0, 60.0, 120.0] {
            let dt = 1.0 / hz;
            for key in [0u64, 1, 2, 77, u64::MAX] {
                let count = (0..((10.0 * hz) as u64))
                    .filter(|&k| beat((k as f64) * dt, dt, 0.5, key))
                    .count();
                assert!(
                    (19..=21).contains(&count),
                    "{count} beats in 10s at {hz} Hz for key {key}"
                );
            }
        }
        assert!(!beat(1.0, 0.0, 0.5, 3));
        assert!(beat(1.0, 0.01, 0.001, 3));
        assert!(beat(1.0, 0.01, 0.01, 3));
        for never in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!((0..256).all(|k| !beat((k as f64) * 0.01, 0.01, never, 3)));
        }
        assert!(!beat(f64::NAN, 0.01, 1.0, 0));
        assert!(!beat(1.0, f64::NAN, 1.0, 0));

        // 100 entities over 1.0s period at 100 Hz should spread evenly across ticks.
        let worst = (0..100u64)
            .map(|k| {
                (0..100u64)
                    .filter(|&key| beat((k as f64) * 0.01, 0.01, 1.0, key))
                    .count()
            })
            .max()
            .unwrap();
        assert!(worst <= 6, "worst tick clustered {worst} of 100 entities");
    }

    #[test]
    fn zero_duration_is_exact_in_the_histogram() {
        let mut t = Timing::default();
        t.add(0.0);
        assert_eq!(t.quantile_ms(0.95), 0.0);
        t.add(0.1);
        assert_eq!(t.quantile_ms(0.5), 0.0);
        assert!(t.quantile_ms(0.95) > 0.0);
    }

    #[test]
    fn timing_histogram_computes_mean_and_quantiles() {
        let mut t = Timing::default();
        assert_eq!(t.mean_ms(), 0.0);
        assert_eq!(t.quantile_ms(0.95), 0.0);
        for k in 0..1000u32 {
            t.add(if k % 20 == 0 { 5.0 } else { 0.1 });
        }
        assert!((t.mean_ms() - (0.95 * 0.1 + 0.05 * 5.0)).abs() < 1e-9);
        let p50 = t.quantile_ms(0.50);
        let p95 = t.quantile_ms(0.95);
        let p99 = t.quantile_ms(0.99);
        assert!((p50 - 0.1).abs() < 0.02, "p50={p50}");
        assert!((p95 - 0.1).abs() < 0.02, "p95={p95}");
        assert!((p99 - 5.0).abs() < 0.5, "p99={p99}");
        t.add(f64::NAN);
        t.add(-1.0);
        assert!(t.mean_ms().is_finite());
    }
}
