//! Presentation-side interpolation between fixed simulation ticks ([`Blend`],
//! [`Tween<T>`], [`Tweens<K, T>`]).
//!
//! Presentation state is strictly separate from simulation state: nothing here
//! enters snapshots, canonical hashes, or system reads. All maps use
//! [`BTreeMap`] (zero `HashMap`) and all float arithmetic goes through
//! `scrim_math::dmath` / `scrim_math::spatial`.

use crate::core_types::Transform;
use crate::sim::Sim;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec2, Vec3};
use scrim_math::spatial::{SQuat, nlerp};
use std::collections::BTreeMap;

/// A presentation value that can interpolate smoothly between two adjacent
/// simulation ticks (`t = 0.0` → `self`, `t = 1.0` → `to`).
pub trait Blend: Clone {
    fn blend(&self, to: &Self, t: f32) -> Self;
}

impl Blend for f32 {
    #[inline]
    fn blend(&self, to: &f32, t: f32) -> f32 {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        scrim_math::spatial::lerp(*self, *to, t)
    }
}

impl Blend for f64 {
    #[inline]
    fn blend(&self, to: &f64, t: f32) -> f64 {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        let tf = f64::from(t);
        self * (1.0 - tf) + to * tf
    }
}

impl Blend for Vec2 {
    #[inline]
    fn blend(&self, to: &Vec2, t: f32) -> Vec2 {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        Vec2::new(self.x.blend(&to.x, t), self.y.blend(&to.y, t))
    }
}

impl Blend for Vec3 {
    #[inline]
    fn blend(&self, to: &Vec3, t: f32) -> Vec3 {
        if t == 0.0 {
            return *self;
        }
        if t == 1.0 {
            return *to;
        }
        Vec3::new(
            self.x.blend(&to.x, t),
            self.y.blend(&to.y, t),
            self.z.blend(&to.z, t),
        )
    }
}

impl Blend for Quat {
    /// Shortest-arc deterministic normalized lerp (`scrim_math::spatial::nlerp`).
    #[inline]
    fn blend(&self, to: &Quat, t: f32) -> Quat {
        nlerp(*self, *to, t)
    }
}

impl Blend for SQuat {
    #[inline]
    fn blend(&self, to: &SQuat, t: f32) -> SQuat {
        SQuat::from_glam(nlerp(self.to_glam(), to.to_glam(), t))
    }
}

impl Blend for Transform {
    #[inline]
    fn blend(&self, to: &Transform, t: f32) -> Transform {
        Transform {
            translation: self.translation.blend(&to.translation, t),
            rotation: self.rotation.blend(&to.rotation, t),
            scale: self.scale.blend(&to.scale, t),
        }
    }
}

impl<A: Blend, B: Blend> Blend for (A, B) {
    #[inline]
    fn blend(&self, to: &(A, B), t: f32) -> (A, B) {
        (self.0.blend(&to.0, t), self.1.blend(&to.1, t))
    }
}

impl Sim {
    /// Fractional progress into the next fixed tick (`[0.0, 1.0]`) for
    /// render-rate interpolation via [`Tween`] / [`Tweens`].
    ///
    /// Returns `1.0` after outright `step`/`steps` calls (and on the first
    /// `advance` call before a driver tick runs) so headless captures and tests
    /// always display the latest simulated tick cleanly.
    #[inline]
    pub fn alpha(&self) -> f32 {
        if self.lead != 0 || self.dt <= 0.0 || !self.acc.is_finite() {
            return 1.0;
        }
        dmath::clamp_f64(self.acc / self.dt, 0.0, 1.0) as f32
    }
}

/// Single-value presentation interpolator tracking the previous and latest
/// observed simulation tick values.
///
/// Automatically snaps (never blends across timelines) on first sight, after a
/// snapshot restore, or if the tick counter decreases.
#[derive(Clone, Debug)]
pub struct Tween<T> {
    prev: T,
    cur: T,
    tick: u64,
    span: u64,
    epoch: u64,
}

impl<T: Blend> Tween<T> {
    /// Initializes a tween snapped to `value` at `sim`'s current tick.
    pub fn new(sim: &Sim, value: T) -> Self {
        Self {
            prev: value.clone(),
            cur: value,
            tick: sim.tick(),
            span: 0,
            epoch: sim.restores(),
        }
    }

    /// Records the current simulated `value` for this frame.
    pub fn set(&mut self, sim: &Sim, value: T) {
        let tick = sim.tick();
        if sim.restores() != self.epoch || tick < self.tick {
            self.snap(sim, value);
        } else if tick > self.tick {
            self.prev = std::mem::replace(&mut self.cur, value);
            self.span = tick - self.tick;
            self.tick = tick;
        }
    }

    /// Jumps immediately to `value` with zero interpolation (teleports, cuts, respawns).
    pub fn snap(&mut self, sim: &Sim, value: T) {
        *self = Self::new(sim, value);
    }

    /// Evaluates the blended value at `alpha` in `[0.0, 1.0]`.
    pub fn at(&self, alpha: f32) -> T {
        if self.span == 0 || alpha.is_nan() || alpha >= 1.0 {
            return self.cur.clone();
        }
        let clamped = dmath::clamp(alpha, 0.0, 1.0);
        let t = (((self.span - 1) as f32) + clamped) / (self.span as f32);
        self.prev.blend(&self.cur, t)
    }

    /// Convenience for [`Self::set`] followed by [`Self::at`]`(sim.alpha())`.
    pub fn sample(&mut self, sim: &Sim, value: T) -> T {
        self.set(sim, value);
        self.at(sim.alpha())
    }
}

/// Keyed collection of presentation [`Tween`]s (e.g. one per `Entity`), backed
/// by a deterministic [`BTreeMap`] with automatic age-based pruning.
#[derive(Clone, Debug)]
pub struct Tweens<K, T> {
    map: BTreeMap<K, (Tween<T>, u64)>,
    pruned_at: usize,
}

impl<K, T> Default for Tweens<K, T> {
    fn default() -> Self {
        Self {
            map: BTreeMap::new(),
            pruned_at: 0,
        }
    }
}

impl<K: Ord, T: Blend> Tweens<K, T> {
    /// Samples (or creates on first sight) the interpolated value for `key`.
    ///
    /// Keys unseen for more than one second of ticks (or from a future tick
    /// after a timeline rewind) are automatically pruned once the map doubles.
    pub fn sample(&mut self, sim: &Sim, key: K, value: T) -> T {
        let now = sim.tick();
        if let Some((tween, seen)) = self.map.get_mut(&key) {
            *seen = now;
            return tween.sample(sim, value);
        }
        let threshold = 32usize.max(self.pruned_at.saturating_mul(2));
        if self.map.len() >= threshold {
            let keep = u64::from(sim.tick_hz());
            self.map
                .retain(|_, (_, seen)| *seen <= now && now - *seen <= keep);
            self.pruned_at = self.map.len();
        }
        self.map.insert(key, (Tween::new(sim, value.clone()), now));
        value
    }

    /// Snaps `key` directly to `value` with no blend.
    pub fn snap(&mut self, sim: &Sim, key: K, value: T) {
        self.map.insert(key, (Tween::new(sim, value), sim.tick()));
    }

    /// Number of currently tracked keys.
    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns `true` iff no keys are currently tracked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}
