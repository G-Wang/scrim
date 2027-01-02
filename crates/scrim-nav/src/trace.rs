//! Opt-in, hash-invisible steering-time unreachable-path observer (`Issue #335`).
//!
//! Attaching a [`NavUnreachableTrace`] to a [`Sim`] records the exact [`UnreachableReason`]
//! (along with the snapped endpoints, blocking obstacle [`Entity`], expansion count, and whether
//! a reflected [`NavEventKind::Unreachable`](crate::NavEventKind::Unreachable) transition event
//! was emitted) whenever `nav::step` computes a [`PathStatus::Unreachable`](crate::PathStatus::Unreachable)
//! path for an agent — without altering [`Sim::hash`], [`Sim::snapshot`], [`Sim::layout_id`],
//! `NavAgent`, `NavConfig`, or `NavEvent` semantics.
//!
//! **Tooling-only vs. replay-safe gameplay:** `NavUnreachableTrace` is strictly for host-side
//! diagnostics, debugging, and verification harnesses — it is excluded from snapshots/hashes,
//! incurs zero work when detached, and is cleared automatically on `Sim::restore()`.

use std::cell::{Ref, RefMut};
use std::collections::VecDeque;

use scrim_core::glam::Vec3;
use scrim_core::{Entity, Sim};
use scrim_math::hash::Fnv1a64;

use crate::query::UnreachableReason;

/// Default maximum number of buffered [`NavUnreachableSample`] records retained by
/// [`NavUnreachableTrace`] before oldest entries are evicted.
pub const MAX_NAV_UNREACHABLE_TRACE_SAMPLES: usize = 4_096;

/// One steering-time unreachable path evaluation recorded during `nav::step`.
///
/// Samples within a single tick are committed in canonical [`Entity`] order (matching
/// [`NavEvent`](crate::NavEvent) emission order regardless of `NavTelemetry::repath_cursor`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavUnreachableSample {
    /// Simulation tick (`ctx.tick()`) during which `nav::step` ran.
    pub tick: u64,
    /// Agent entity whose replan returned [`PathStatus::Unreachable`](crate::PathStatus::Unreachable).
    pub agent: Entity,
    /// World position of `agent` (`Transform::translation`) passed to pathfinding.
    pub start: Vec3,
    /// Target world position (`NavAgent::target`) passed to pathfinding.
    pub target: Vec3,
    /// Agent walkable polygon area bitmask (`NavAgent::mask`).
    pub area_mask: u32,
    /// Agent footprint radius (`NavAgent::radius`, meters).
    pub agent_radius: f32,
    /// Vertical snap tolerance (`NavConfig::max_vertical_snap`, meters).
    pub max_vertical_snap: f32,
    /// Number of A* expansions performed before returning `Unreachable`.
    pub expansions: u32,
    /// `true` if this evaluation emitted a reflected [`NavEventKind::Unreachable`](crate::NavEventKind::Unreachable)
    /// event on this tick (initial transition or state invalidation); `false` on steady-state
    /// periodic repaths that remained `Unreachable`.
    pub emitted_event: bool,
    /// Exact failure branch reported by [`find_path_with_diagnostics`](crate::find_path_with_diagnostics).
    /// Note that `reason.obstacle_index()` indexes the agent's filter-matching obstacle slice (and
    /// `NoRoute::active_obstacle_count` counts matching obstacles only), not `NavTelemetry::active_obstacles`;
    /// use [`Self::obstacle_entity`] for the owning ECS entity.
    pub reason: UnreachableReason,
    /// Owning ECS entity of the first canonical matching blocking [`NavObstacle`](crate::NavObstacle)
    /// when `reason` is [`UnreachableReason::StartObstructed`] or
    /// [`UnreachableReason::GoalObstructed`]; `None` otherwise.
    pub obstacle_entity: Option<Entity>,
}

impl NavUnreachableSample {
    /// Hashes this sample deterministically into `h` (cross-arch identical across
    /// `wasm32 == x86_64 == arm64`, canonicalizing `-0.0` and `NaN` via `Fnv1a64`).
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.tick);
        h.write_u32(self.agent.index);
        h.write_u32(self.agent.generation);
        h.write_vec3(self.start);
        h.write_vec3(self.target);
        h.write_u32(self.area_mask);
        h.write_f32(self.agent_radius);
        h.write_f32(self.max_vertical_snap);
        h.write_u32(self.expansions);
        h.write_bool(self.emitted_event);
        self.reason.hash_into(h);
        match self.obstacle_entity {
            Some(ent) => {
                h.write_u8(1);
                h.write_u32(ent.index);
                h.write_u32(ent.generation);
            }
            None => h.write_u8(0),
        }
    }
}

/// Bounded, hash-invisible steering unreachable-path recorder attached to a [`Sim`].
///
/// Automatically cleared on successful [`Sim::restore`](scrim_core::Sim::restore) so stale
/// post-rollback samples never leak across restores, while leaving `Sim::hash()`,
/// `Sim::snapshot()`, and `Sim::layout_id()` bit-identical to an untraced simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct NavUnreachableTrace {
    samples: VecDeque<NavUnreachableSample>,
    staged: Vec<NavUnreachableSample>,
    staged_tick: Option<u64>,
    staged_dropped: u64,
    max_samples: usize,
    last_tick: Option<u64>,
    last_tick_count: usize,
    dropped: u64,
}

impl Default for NavUnreachableTrace {
    fn default() -> Self {
        Self::new()
    }
}

impl NavUnreachableTrace {
    /// Creates an empty trace bounded to [`MAX_NAV_UNREACHABLE_TRACE_SAMPLES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_samples(MAX_NAV_UNREACHABLE_TRACE_SAMPLES)
    }

    /// Creates an empty trace bounded to at most `max_samples` buffered samples.
    ///
    /// When the buffer is full, pushing a new sample evicts the oldest entry and increments
    /// [`Self::dropped`]. Setting `max_samples == 0` counts dropped samples without allocating.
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

    /// All currently retained samples in deterministic chronological / canonical `Entity` order.
    #[inline]
    #[must_use]
    pub fn samples(&self) -> &VecDeque<NavUnreachableSample> {
        &self.samples
    }

    /// Tick index of the most recent successful `nav::step` invocation (`None` before stepping
    /// or after [`Self::clear`] / `Sim::restore`).
    #[inline]
    #[must_use]
    pub fn last_tick(&self) -> Option<u64> {
        self.last_tick
    }

    /// Iterator over the retained samples recorded during the most recent `nav::step` tick.
    ///
    /// Empty when the last tick had zero `Unreachable` repaths or was paused (`dt == 0.0`).
    #[inline]
    pub fn last_tick_samples(&self) -> std::collections::vec_deque::Iter<'_, NavUnreachableSample> {
        let start = self.samples.len().saturating_sub(self.last_tick_count);
        self.samples.range(start..)
    }

    /// Returns the most recent retained sample for `agent`, if any.
    #[inline]
    #[must_use]
    pub fn last_for_agent(&self, agent: Entity) -> Option<&NavUnreachableSample> {
        self.samples.iter().rev().find(|s| s.agent == agent)
    }

    /// Number of samples evicted or dropped due to [`Self::max_samples`] since creation or last
    /// [`Self::clear`].
    #[inline]
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Drains all currently buffered samples into a `Vec` and resets the last-tick slice count.
    pub fn drain(&mut self) -> Vec<NavUnreachableSample> {
        self.last_tick_count = 0;
        self.samples.drain(..).collect()
    }

    /// Clears all buffered samples, staged state, tick metadata, and the dropped counter.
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

    pub(crate) fn stage_sample(&mut self, sample: NavUnreachableSample) {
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
        self.staged.sort_unstable_by_key(|s| s.agent);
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

/// Attaches a default-bounded ([`MAX_NAV_UNREACHABLE_TRACE_SAMPLES`]) hash-invisible
/// [`NavUnreachableTrace`] observer to `sim`, returning any previously attached trace.
///
/// Enabling or disabling this observer never perturbs `sim.hash()`, `sim.snapshot()`, or
/// `sim.layout_id()`, and successful `sim.restore()` calls automatically clear buffered samples.
pub fn attach_nav_unreachable_trace(sim: &mut Sim) -> Option<NavUnreachableTrace> {
    attach_nav_unreachable_trace_with_limit(sim, MAX_NAV_UNREACHABLE_TRACE_SAMPLES)
}

/// Attaches a hash-invisible [`NavUnreachableTrace`] bounded to `max_samples` to `sim`,
/// returning any previously attached trace.
pub fn attach_nav_unreachable_trace_with_limit(
    sim: &mut Sim,
    max_samples: usize,
) -> Option<NavUnreachableTrace> {
    sim.world.attach_observer(
        NavUnreachableTrace::with_max_samples(max_samples),
        |trace| {
            trace.clear();
        },
    )
}

/// Detaches and returns the [`NavUnreachableTrace`] observer from `sim`, if attached.
pub fn detach_nav_unreachable_trace(sim: &mut Sim) -> Option<NavUnreachableTrace> {
    sim.world.detach_observer::<NavUnreachableTrace>()
}

/// Borrows the attached [`NavUnreachableTrace`] read-only from `sim` (`None` if not attached).
pub fn nav_unreachable_trace(sim: &Sim) -> Option<Ref<'_, NavUnreachableTrace>> {
    sim.world.observer::<NavUnreachableTrace>()
}

/// Borrows the attached [`NavUnreachableTrace`] mutably from `sim` (`None` if not attached),
/// e.g. to call [`NavUnreachableTrace::drain`] or [`NavUnreachableTrace::clear`].
pub fn nav_unreachable_trace_mut(sim: &mut Sim) -> Option<RefMut<'_, NavUnreachableTrace>> {
    sim.world.observer_mut::<NavUnreachableTrace>()
}
