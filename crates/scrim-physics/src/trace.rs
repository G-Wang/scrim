//! Opt-in, hash-invisible tooling observers for `scrim-physics`:
//! - [`ContactImpulseTrace`] (`Issue #135`): per-substep solved normal and world-space tangential
//!   friction impulses alongside pre-Baumgarte contact geometry (`point`, `normal`, `depth`, and
//!   lever arms `r_a`, `r_b`).
//! - [`BroadphaseTrace`] (`Issue #339`): per-sweep adaptive Sweep-and-Prune diagnostics
//!   (`sweep_axis`, `body_count`, `interval_checks`, `overlap_checks`, and `surviving_pairs`)
//!   covering every substep sweep and the post-step residual penetration sweep.
//!
//! Neither observer alters [`Sim::hash`], [`Sim::snapshot`], `PhysicsConfig`, `PhysicsTelemetry`,
//! or `ContactEvent` semantics.
//!
//! **Tooling-only vs. replay-safe gameplay:** `ContactImpulseTrace` and `BroadphaseTrace` are
//! strictly for host-side diagnostics, QA, and verification harnesses — they are excluded from
//! snapshots/hashes and are cleared automatically on `Sim::restore()`. For replay-safe gameplay
//! systems that branch on per-substep closing/sliding velocities or sensor impacts (breakage,
//! damage, spark bursts, deterministic audio), opt into the reflected
//! [`crate::SubstepContactEvent`] stream via [`crate::SUBSTEP_CONTACTS_PLUGIN`] instead.
//!
//! # Scope & Sign Conventions
//! Every [`ContactImpulseSample`] orders its entity pair canonically (`a < b` whenever `b` is
//! `Some`), matching [`ContactEvent`](crate::ContactEvent):
//! - `normal` points from `b` toward `a` (separation direction for `a`).
//! - `normal_impulse >= 0.0` is the unclamped scalar normal impulse magnitude resolved by the PGS
//!   solver in that substep (note: reflected [`ContactEvent::normal_impulse`](crate::ContactEvent)
//!   is independently clamped to `1_000_000.0` across a tick, whereas `ContactImpulseSample` keeps
//!   the exact unclamped solver impulse so Newton-Euler momentum balance and the Coulomb cone
//!   `|J_t| <= mu * J_n` hold even on very heavy impacts).
//! - `tangent_impulse_a` is the signed world-space tangential friction impulse applied to `a`
//!   in that substep; `b` receives the equal and opposite `-tangent_impulse_a`
//!   ([`ContactImpulseSample::tangent_impulse_b`]).
//! - `r_a` (`point - pre_baumgarte_pos_a`) and `r_b` (`Some(point - pre_baumgarte_pos_b)`) record
//!   the exact pre-Baumgarte substep lever arms used by `ANGULAR_PLUGIN`'s 6-DOF PGS solver.
//!   (`PLUGIN` is linear-only and applies no contact torque; post-substep `max_speed` and
//!   `max_angular_speed` velocity clamps run after trace sampling.)
//! - Sensor contacts are recorded with `sensor = true`, `normal_impulse = 0.0`, and
//!   `tangent_impulse_a = Vec3::ZERO`.
//! - Covers all rigid-body substep contacts solved by `physics::step` (including dynamic bodies
//!   against character proxies). Pure kinematic `CharacterController` sweep hits against static
//!   obstacles, floor, or sensors are not PGS impulse contacts and are not recorded here.

use crate::angular::canon_f32;
use scrim_core::glam::Vec3;
use scrim_core::{Entity, Sim};
use scrim_math::hash::Fnv1a64;
use std::cell::{Ref, RefMut};
use std::collections::VecDeque;

/// Default maximum number of buffered [`ContactImpulseSample`] records retained by
/// [`ContactImpulseTrace`] before oldest entries are evicted.
pub const MAX_CONTACT_TRACE_SAMPLES: usize = 65_536;

#[inline]
pub(crate) fn canon_vec3_zero(v: Vec3) -> Vec3 {
    Vec3::new(canon_f32(v.x), canon_f32(v.y), canon_f32(v.z))
}

/// One solved rigid-body contact sample recorded immediately after PGS convergence in a substep
/// (before Baumgarte positional correction).
///
/// Impulses reflect the converged substep accumulator after all `solver_iterations` finish
/// (never double-counted across solver sweeps). `r_a` and `r_b` preserve the exact pre-Baumgarte
/// lever arms used by `ANGULAR_PLUGIN`'s 6-DOF solver so multi-substep angular impulse queries via
/// [`Self::angular_impulse_for`] do not need to guess post-step body positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactImpulseSample {
    /// Simulation tick (`ctx.tick()`) during which this substep ran.
    pub tick: u64,
    /// Zero-based substep index in `0..PhysicsConfig::substeps`.
    pub substep: u32,
    /// Primary contacting entity (`a < b` whenever `b` is `Some`).
    pub a: Entity,
    /// Counterpart entity (`None` for the analytic `PhysicsConfig::floor_y` plane).
    pub b: Option<Entity>,
    /// World-space contact point (`m`) at which the substep impulse acted.
    pub point: Vec3,
    /// Unit contact normal pointing from `b` toward `a`.
    pub normal: Vec3,
    /// Pre-Baumgarte lever arm `point - pos_a` (`m`) used by the substep solver for `a`.
    pub r_a: Vec3,
    /// Pre-Baumgarte lever arm `point - pos_b` (`m`) used by the substep solver for `b`
    /// (`None` when `b` is the analytic floor plane).
    pub r_b: Option<Vec3>,
    /// Penetration depth (`>= 0.0`, meters).
    pub depth: f32,
    /// Converged unclamped substep normal impulse magnitude (`>= 0.0`, `N·s`; `0.0` for sensors).
    pub normal_impulse: f32,
    /// Converged substep world-space tangential friction impulse applied to `a` (`N·s`;
    /// `Vec3::ZERO` for sensors or zero friction).
    pub tangent_impulse_a: Vec3,
    /// `true` when either collider has `sensor = true`.
    pub sensor: bool,
}

impl ContactImpulseSample {
    /// World-space tangential friction impulse applied to `b` (`-self.tangent_impulse_a`).
    #[inline]
    #[must_use]
    pub fn tangent_impulse_b(&self) -> Vec3 {
        canon_vec3_zero(-self.tangent_impulse_a)
    }

    /// World-space normal impulse vector applied to `a` (`self.normal * self.normal_impulse`).
    #[inline]
    #[must_use]
    pub fn normal_impulse_vec_a(&self) -> Vec3 {
        canon_vec3_zero(self.normal * self.normal_impulse)
    }

    /// World-space combined impulse vector (`normal + tangent`) applied to `a`.
    #[inline]
    #[must_use]
    pub fn total_impulse_a(&self) -> Vec3 {
        canon_vec3_zero(self.normal * self.normal_impulse + self.tangent_impulse_a)
    }

    /// Returns `(normal_impulse_vec, tangent_impulse_vec)` applied to `entity` with automatic
    /// sign negation when `entity == b`, or `None` if `entity` is not part of this contact.
    #[inline]
    #[must_use]
    pub fn impulse_for(&self, entity: Entity) -> Option<(Vec3, Vec3)> {
        if entity == self.a {
            Some((
                self.normal_impulse_vec_a(),
                canon_vec3_zero(self.tangent_impulse_a),
            ))
        } else if self.b == Some(entity) {
            Some((
                canon_vec3_zero(-self.normal * self.normal_impulse),
                self.tangent_impulse_b(),
            ))
        } else {
            None
        }
    }

    /// Returns the world-space angular impulse `r × (J_n + J_t)` about `entity`'s pre-Baumgarte
    /// substep center of mass (using [`Self::r_a`] or [`Self::r_b`]), or `None` if `entity` is not
    /// part of this contact.
    ///
    /// Note: `ANGULAR_PLUGIN` accumulates `(r × J_n)` and `(r × J_t)` in `f64`, whereas this
    /// helper evaluates `r.cross(J_n + J_t)` in `f32`; linear-only `PLUGIN` worlds do not apply
    /// contact torque.
    #[inline]
    #[must_use]
    pub fn angular_impulse_for(&self, entity: Entity) -> Option<Vec3> {
        let (r, jn, jt) = if entity == self.a {
            (
                self.r_a,
                self.normal_impulse_vec_a(),
                canon_vec3_zero(self.tangent_impulse_a),
            )
        } else if self.b == Some(entity) {
            (
                self.r_b?,
                canon_vec3_zero(-self.normal * self.normal_impulse),
                self.tangent_impulse_b(),
            )
        } else {
            return None;
        };
        Some(canon_vec3_zero(r.cross(jn + jt)))
    }

    /// Hashes this sample deterministically into `h` (canonicalizing `-0.0` and `NaN` via `Fnv1a64`).
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.tick);
        h.write_u32(self.substep);
        h.write_u32(self.a.index);
        h.write_u32(self.a.generation);
        match self.b {
            Some(eb) => {
                h.write_u8(1);
                h.write_u32(eb.index);
                h.write_u32(eb.generation);
            }
            None => h.write_u8(0),
        }
        h.write_vec3(self.point);
        h.write_vec3(self.normal);
        h.write_vec3(self.r_a);
        match self.r_b {
            Some(rb) => {
                h.write_u8(1);
                h.write_vec3(rb);
            }
            None => h.write_u8(0),
        }
        h.write_f32(self.depth);
        h.write_f32(self.normal_impulse);
        h.write_vec3(self.tangent_impulse_a);
        h.write_bool(self.sensor);
    }
}

/// Bounded, hash-invisible per-substep contact impulse recorder attached to a [`Sim`].
///
/// Automatically cleared on successful [`Sim::restore`](scrim_core::Sim::restore) so stale
/// post-rollback samples never leak across restores, while leaving `Sim::hash()` and
/// `Sim::snapshot()` bit-identical to an untraced simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactImpulseTrace {
    samples: VecDeque<ContactImpulseSample>,
    staged: Vec<ContactImpulseSample>,
    staged_tick: Option<u64>,
    staged_dropped: u64,
    max_samples: usize,
    last_tick: Option<u64>,
    last_tick_count: usize,
    dropped: u64,
}

impl Default for ContactImpulseTrace {
    fn default() -> Self {
        Self::new()
    }
}

impl ContactImpulseTrace {
    /// Creates an empty trace bounded to [`MAX_CONTACT_TRACE_SAMPLES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_samples(MAX_CONTACT_TRACE_SAMPLES)
    }

    /// Creates an empty trace bounded to at most `max_samples` buffered samples.
    ///
    /// When the buffer is full, pushing a new sample evicts the oldest entry and increments
    /// [`Self::dropped`].
    #[must_use]
    pub fn with_max_samples(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            staged: Vec::new(),
            staged_tick: None,
            staged_dropped: 0,
            max_samples,
            last_tick: None,
            last_tick_count: 0,
            dropped: 0,
        }
    }

    /// Configured maximum buffered sample count.
    #[inline]
    #[must_use]
    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// All currently retained samples in deterministic chronological/canonical order.
    #[inline]
    #[must_use]
    pub fn samples(&self) -> &VecDeque<ContactImpulseSample> {
        &self.samples
    }

    /// Tick index of the most recent `physics::step` invocation (`None` before stepping or after
    /// [`Self::clear`] / `Sim::restore`).
    #[inline]
    #[must_use]
    pub fn last_tick(&self) -> Option<u64> {
        self.last_tick
    }

    /// Iterator over the retained samples recorded during the most recent `physics::step` tick.
    ///
    /// Empty when the last tick had zero rigid-body contacts or was paused (`dt == 0.0`). If a
    /// single tick emits more than [`Self::max_samples`] contacts, only the most recent
    /// `max_samples` contacts are retained and [`Self::dropped`] increments accordingly.
    #[inline]
    pub fn last_tick_samples(&self) -> std::collections::vec_deque::Iter<'_, ContactImpulseSample> {
        let start = self.samples.len().saturating_sub(self.last_tick_count);
        self.samples.range(start..)
    }

    /// Sums `(normal_impulse, tangent_impulse_for_entity_a)` over the **retained** samples of the
    /// most recent tick for pair `(a, b)`, automatically flipping the tangent sign if the caller
    /// passes `(b, Some(a))` in reverse entity order.
    ///
    /// Check [`Self::dropped`] if a single tick may exceed [`Self::max_samples`].
    #[must_use]
    pub fn last_tick_pair_totals(&self, a: Entity, b: Option<Entity>) -> (f32, Vec3) {
        let (canon_a, canon_b, flip) = match b {
            Some(eb) if eb < a => (eb, Some(a), true),
            other => (a, other, false),
        };
        let mut normal_sum = 0.0_f32;
        let mut tangent_sum = Vec3::ZERO;
        for s in self.last_tick_samples() {
            if s.a == canon_a && s.b == canon_b {
                normal_sum += s.normal_impulse;
                tangent_sum += if flip {
                    -s.tangent_impulse_a
                } else {
                    s.tangent_impulse_a
                };
            }
        }
        (canon_f32(normal_sum), canon_vec3_zero(tangent_sum))
    }

    /// Number of oldest samples evicted due to [`Self::max_samples`] since creation or last
    /// [`Self::clear`].
    #[inline]
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Drains all currently buffered samples into a `Vec` and resets the last-tick slice count.
    pub fn drain(&mut self) -> Vec<ContactImpulseSample> {
        self.last_tick_count = 0;
        self.samples.drain(..).collect()
    }

    /// Clears all buffered samples, tick metadata, and the dropped counter.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.staged.clear();
        self.staged_tick = None;
        self.staged_dropped = 0;
        self.last_tick = None;
        self.last_tick_count = 0;
        self.dropped = 0;
    }

    pub(crate) fn commit_empty_tick(&mut self, tick: u64) {
        self.staged.clear();
        self.staged_tick = None;
        self.staged_dropped = 0;
        self.last_tick = Some(tick);
        self.last_tick_count = 0;
    }

    pub(crate) fn begin_staged(&mut self, tick: u64) {
        self.staged.clear();
        self.staged_tick = Some(tick);
        self.staged_dropped = 0;
    }

    /// Stages one substep's samples without allocating when `max_samples == 0`.
    pub(crate) fn stage_substep_with(
        &mut self,
        contact_count: usize,
        fill: impl FnOnce(&mut Vec<ContactImpulseSample>),
    ) {
        if self.max_samples == 0 {
            self.staged_dropped = self.staged_dropped.saturating_add(contact_count as u64);
            return;
        }
        let start = self.staged.len();
        self.staged.reserve(contact_count);
        fill(&mut self.staged);
        self.staged[start..].sort_by_key(|x| (x.a, x.b));
    }

    pub(crate) fn commit_staged(&mut self) {
        let Some(tick) = self.staged_tick.take() else {
            return;
        };
        self.last_tick = Some(tick);
        self.last_tick_count = 0;
        if self.staged_dropped > 0 {
            self.dropped = self.dropped.saturating_add(self.staged_dropped);
            self.staged_dropped = 0;
        }
        for sample in self.staged.drain(..) {
            if self.max_samples == 0 {
                self.dropped = self.dropped.saturating_add(1);
                continue;
            }
            if self.samples.len() == self.max_samples {
                if self.last_tick_count == self.samples.len() {
                    self.last_tick_count = self.last_tick_count.saturating_sub(1);
                }
                self.samples.pop_front();
                self.dropped = self.dropped.saturating_add(1);
            }
            self.samples.push_back(sample);
            self.last_tick_count = (self.last_tick_count + 1).min(self.samples.len());
        }
    }
}

/// Attaches a default-bounded ([`MAX_CONTACT_TRACE_SAMPLES`]) hash-invisible
/// [`ContactImpulseTrace`] observer to `sim`, returning any previously attached trace.
///
/// Enabling or disabling this observer never perturbs `sim.hash()` or `sim.snapshot()`, and
/// successful `sim.restore()` calls automatically clear buffered samples.
pub fn attach_contact_impulse_trace(sim: &mut Sim) -> Option<ContactImpulseTrace> {
    attach_contact_impulse_trace_with_limit(sim, MAX_CONTACT_TRACE_SAMPLES)
}

/// Attaches a hash-invisible [`ContactImpulseTrace`] bounded to `max_samples` to `sim`,
/// returning any previously attached trace.
pub fn attach_contact_impulse_trace_with_limit(
    sim: &mut Sim,
    max_samples: usize,
) -> Option<ContactImpulseTrace> {
    sim.world.attach_observer(
        ContactImpulseTrace::with_max_samples(max_samples),
        |trace| {
            trace.clear();
        },
    )
}

/// Detaches and returns the [`ContactImpulseTrace`] observer from `sim`, if attached.
pub fn detach_contact_impulse_trace(sim: &mut Sim) -> Option<ContactImpulseTrace> {
    sim.world.detach_observer::<ContactImpulseTrace>()
}

/// Borrows the attached [`ContactImpulseTrace`] read-only from `sim` (`None` if not attached).
pub fn contact_impulse_trace(sim: &Sim) -> Option<Ref<'_, ContactImpulseTrace>> {
    sim.world.observer::<ContactImpulseTrace>()
}

/// Borrows the attached [`ContactImpulseTrace`] mutably from `sim` (`None` if not attached),
/// e.g. to call [`ContactImpulseTrace::drain`] or [`ContactImpulseTrace::clear`].
pub fn contact_impulse_trace_mut(sim: &Sim) -> Option<RefMut<'_, ContactImpulseTrace>> {
    sim.world.observer_mut::<ContactImpulseTrace>()
}

/// Default maximum number of buffered [`BroadphaseSample`] records retained by
/// [`BroadphaseTrace`] before oldest entries are evicted.
pub const MAX_BROADPHASE_TRACE_SAMPLES: usize = 4_096;

/// World axis selected by the deterministic Sweep-and-Prune broadphase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BroadphaseAxis {
    /// Sweep along world X (`±X`).
    X,
    /// Sweep along world Y (`±Y`).
    Y,
    /// Sweep along world Z (`±Z`).
    Z,
}

impl BroadphaseAxis {
    /// Stable numeric discriminant (`0 = X`, `1 = Y`, `2 = Z`).
    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// Hashes this axis deterministically into `h`.
    #[inline]
    pub fn hash_into(self, h: &mut Fnv1a64) {
        h.write_u8(self.as_u8());
    }
}

/// Which broadphase invocation inside `physics::step` produced a [`BroadphaseSample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BroadphasePassKind {
    /// Per-substep rigid-body broadphase sweep (`0..PhysicsConfig::substeps`).
    Substep(u32),
    /// Post-step final-pose residual penetration broadphase sweep.
    Residual,
}

impl BroadphasePassKind {
    /// Hashes this pass kind deterministically into `h`.
    #[inline]
    pub fn hash_into(self, h: &mut Fnv1a64) {
        match self {
            Self::Substep(idx) => {
                h.write_u8(0);
                h.write_u32(idx);
            }
            Self::Residual => {
                h.write_u8(1);
            }
        }
    }
}

/// Per-sweep diagnostic counters recorded by the adaptive Sweep-and-Prune broadphase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BroadphaseSample {
    /// Simulation tick (`ctx.tick()`) during which this sweep ran.
    pub tick: u64,
    /// Which pass inside `physics::step` ran this sweep.
    pub pass: BroadphasePassKind,
    /// Deterministic sweep axis chosen for this sweep (`X`, `Y`, or `Z`).
    pub sweep_axis: BroadphaseAxis,
    /// Number of AABB entries submitted to the sweep.
    pub body_count: u32,
    /// Sweep-axis interval comparisons (`b.min[axis] > a.max[axis]`), including the terminating
    /// break comparison for each body with a successor. For `N` disjoint bodies along the chosen
    /// axis, this equals `N - 1`.
    pub interval_checks: u64,
    /// Sweep-axis overlapping pairs that reached the two orthogonal-axis AABB overlap checks
    /// (`0` for disjoint bodies along the chosen sweep axis).
    pub overlap_checks: u64,
    /// Canonical pairs overlapping on all three axes that survived the broadphase.
    pub surviving_pairs: u32,
}

impl BroadphaseSample {
    /// Hashes this sample deterministically into `h`.
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.tick);
        self.pass.hash_into(h);
        self.sweep_axis.hash_into(h);
        h.write_u32(self.body_count);
        h.write_u64(self.interval_checks);
        h.write_u64(self.overlap_checks);
        h.write_u32(self.surviving_pairs);
    }
}

/// Aggregated broadphase comparison and pair totals over the retained sweeps of one tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BroadphaseTotals {
    /// Number of retained sweeps in the last tick (`substeps + 1` when unpaused and unclipped).
    pub sweep_count: usize,
    /// Sum of [`BroadphaseSample::interval_checks`] across retained last-tick sweeps.
    pub interval_checks: u64,
    /// Sum of [`BroadphaseSample::overlap_checks`] across retained last-tick sweeps.
    pub overlap_checks: u64,
    /// Sum of [`BroadphaseSample::surviving_pairs`] across retained last-tick sweeps.
    pub surviving_pairs: u64,
}

/// Bounded, hash-invisible broadphase sweep observer attached to a [`Sim`].
///
/// Records every substep broadphase sweep and the post-step residual penetration sweep in
/// `physics::step`, exposing the selected [`BroadphaseAxis`], `interval_checks`, `overlap_checks`,
/// and `surviving_pairs` without altering [`Sim::hash`], [`Sim::snapshot`], `PhysicsTelemetry`, or
/// reflected schemas. Automatically cleared on successful [`Sim::restore`](scrim_core::Sim::restore)
/// and completely inert (zero allocation, zero closure execution) when detached.
#[derive(Clone, Debug)]
pub struct BroadphaseTrace {
    samples: VecDeque<BroadphaseSample>,
    staged: Vec<BroadphaseSample>,
    staged_tick: Option<u64>,
    staged_dropped: u64,
    max_samples: usize,
    last_tick: Option<u64>,
    last_tick_count: usize,
    dropped: u64,
}

impl PartialEq for BroadphaseTrace {
    /// Compares committed observable trace state only, ignoring uncommitted per-tick scratch
    /// staging buffers (`staged`, `staged_tick`, `staged_dropped`).
    fn eq(&self, other: &Self) -> bool {
        self.samples == other.samples
            && self.max_samples == other.max_samples
            && self.last_tick == other.last_tick
            && self.last_tick_count == other.last_tick_count
            && self.dropped == other.dropped
    }
}

impl Eq for BroadphaseTrace {}

impl Default for BroadphaseTrace {
    fn default() -> Self {
        Self::new()
    }
}

impl BroadphaseTrace {
    /// Creates an empty trace bounded to [`MAX_BROADPHASE_TRACE_SAMPLES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_samples(MAX_BROADPHASE_TRACE_SAMPLES)
    }

    /// Creates an empty trace bounded to at most `max_samples` buffered samples.
    ///
    /// When the buffer is full, pushing a new sample evicts the oldest entry and increments
    /// [`Self::dropped`].
    #[must_use]
    pub fn with_max_samples(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            staged: Vec::new(),
            staged_tick: None,
            staged_dropped: 0,
            max_samples,
            last_tick: None,
            last_tick_count: 0,
            dropped: 0,
        }
    }

    /// Configured maximum buffered sample count.
    #[inline]
    #[must_use]
    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// All currently retained samples in deterministic chronological order (`Substep(0..substeps)`,
    /// then `Residual` per tick).
    #[inline]
    #[must_use]
    pub fn samples(&self) -> &VecDeque<BroadphaseSample> {
        &self.samples
    }

    /// Tick index of the most recent committed `physics::step` invocation (`None` before stepping
    /// or after [`Self::clear`] / `Sim::restore`).
    #[inline]
    #[must_use]
    pub fn last_tick(&self) -> Option<u64> {
        self.last_tick
    }

    /// Iterator over the retained samples recorded during the most recent `physics::step` tick.
    ///
    /// Empty when the last tick was paused (`dt == 0.0`). If a single tick emits more than
    /// [`Self::max_samples`] sweeps, only the most recent `max_samples` sweeps are retained and
    /// [`Self::dropped`] increments accordingly.
    #[inline]
    pub fn last_tick_samples(&self) -> std::collections::vec_deque::Iter<'_, BroadphaseSample> {
        let start = self.samples.len().saturating_sub(self.last_tick_count);
        self.samples.range(start..)
    }

    /// Sums broadphase comparison counters and surviving pairs across the **retained** samples of
    /// the most recent tick. Check [`Self::dropped`] if `max_samples` may clip sweeps.
    #[must_use]
    pub fn last_tick_totals(&self) -> BroadphaseTotals {
        let mut totals = BroadphaseTotals::default();
        for s in self.last_tick_samples() {
            totals.sweep_count += 1;
            totals.interval_checks = totals.interval_checks.saturating_add(s.interval_checks);
            totals.overlap_checks = totals.overlap_checks.saturating_add(s.overlap_checks);
            totals.surviving_pairs = totals
                .surviving_pairs
                .saturating_add(u64::from(s.surviving_pairs));
        }
        totals
    }

    /// Number of oldest samples evicted due to [`Self::max_samples`] since creation or last
    /// [`Self::clear`].
    #[inline]
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Drains all currently buffered samples into a `Vec` and resets the last-tick slice count.
    pub fn drain(&mut self) -> Vec<BroadphaseSample> {
        self.last_tick_count = 0;
        self.samples.drain(..).collect()
    }

    /// Clears all buffered samples, tick metadata, and the dropped counter.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.staged.clear();
        self.staged_tick = None;
        self.staged_dropped = 0;
        self.last_tick = None;
        self.last_tick_count = 0;
        self.dropped = 0;
    }

    pub(crate) fn commit_empty_tick(&mut self, tick: u64) {
        self.staged.clear();
        self.staged_tick = None;
        self.staged_dropped = 0;
        self.last_tick = Some(tick);
        self.last_tick_count = 0;
    }

    pub(crate) fn begin_staged(&mut self, tick: u64) {
        self.staged.clear();
        self.staged_tick = Some(tick);
        self.staged_dropped = 0;
    }

    /// Stages one broadphase sweep sample without allocating when `max_samples == 0`.
    pub(crate) fn stage_sample(&mut self, sample: BroadphaseSample) {
        if self.max_samples == 0 {
            self.staged_dropped = self.staged_dropped.saturating_add(1);
            return;
        }
        self.staged.push(sample);
    }

    pub(crate) fn commit_staged(&mut self) {
        let Some(tick) = self.staged_tick.take() else {
            return;
        };
        self.last_tick = Some(tick);
        self.last_tick_count = 0;
        if self.staged_dropped > 0 {
            self.dropped = self.dropped.saturating_add(self.staged_dropped);
            self.staged_dropped = 0;
        }
        for sample in self.staged.drain(..) {
            if self.max_samples == 0 {
                self.dropped = self.dropped.saturating_add(1);
                continue;
            }
            if self.samples.len() == self.max_samples {
                if self.last_tick_count == self.samples.len() {
                    self.last_tick_count = self.last_tick_count.saturating_sub(1);
                }
                self.samples.pop_front();
                self.dropped = self.dropped.saturating_add(1);
            }
            self.samples.push_back(sample);
            self.last_tick_count = (self.last_tick_count + 1).min(self.samples.len());
        }
    }
}

/// Attaches a default-bounded ([`MAX_BROADPHASE_TRACE_SAMPLES`]) hash-invisible
/// [`BroadphaseTrace`] observer to `sim`, returning any previously attached trace.
///
/// Enabling or disabling this observer never perturbs `sim.hash()`, `sim.snapshot()`,
/// `schema_hash`, or `layout_id`, and successful `sim.restore()` calls automatically clear
/// buffered samples.
pub fn attach_broadphase_trace(sim: &mut Sim) -> Option<BroadphaseTrace> {
    attach_broadphase_trace_with_limit(sim, MAX_BROADPHASE_TRACE_SAMPLES)
}

/// Attaches a hash-invisible [`BroadphaseTrace`] bounded to `max_samples` to `sim`, returning any
/// previously attached trace.
pub fn attach_broadphase_trace_with_limit(
    sim: &mut Sim,
    max_samples: usize,
) -> Option<BroadphaseTrace> {
    sim.world
        .attach_observer(BroadphaseTrace::with_max_samples(max_samples), |trace| {
            trace.clear();
        })
}

/// Detaches and returns the [`BroadphaseTrace`] observer from `sim`, if attached.
pub fn detach_broadphase_trace(sim: &mut Sim) -> Option<BroadphaseTrace> {
    sim.world.detach_observer::<BroadphaseTrace>()
}

/// Borrows the attached [`BroadphaseTrace`] read-only from `sim` (`None` if not attached).
pub fn broadphase_trace(sim: &Sim) -> Option<Ref<'_, BroadphaseTrace>> {
    sim.world.observer::<BroadphaseTrace>()
}

/// Borrows the attached [`BroadphaseTrace`] mutably from `sim` (`None` if not attached), e.g. to
/// call [`BroadphaseTrace::drain`] or [`BroadphaseTrace::clear`].
pub fn broadphase_trace_mut(sim: &mut Sim) -> Option<RefMut<'_, BroadphaseTrace>> {
    sim.world.observer_mut::<BroadphaseTrace>()
}
