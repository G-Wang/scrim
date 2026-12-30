//! Per-system execution context ([`Ctx`] and [`RngKey`]).
//!
//! Every store read/write and structural spawn/despawn passes through [`Ctx`],
//! enforcing the permissions declared on [`crate::SystemDecl`] at runtime
//! (`E-ACCESS`) and routing borrows through `World::try_*` so conflicts return
//! structured errors rather than panicking.
//!
//! Also provides deterministic per-entity RNG sub-streams ([`RngKey`]) and a
//! deterministic scoped parallel iterator ([`Ctx::par_each_mut`]) whose output
//! is bit-for-bit identical between `threads == 1` and `threads > 1`.

use crate::Error;
use crate::column::Column;
use crate::commands::{CommandKind, QueuedCommand};
use crate::reflect::{DecodeLimits, Reflect, snake_case};
use crate::schedule::Access;
use crate::world::{Entity, World};
use scrim_math::hash::fnv64;
use scrim_math::rng::Rng;
use std::any::TypeId;
use std::cell::{Ref, RefMut};
use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

/// Deferred world mutation (component insert, despawn, event send) flushed in
/// exact call order after a system returns `Ok(())`.
pub(crate) type Deferred = Box<dyn FnOnce(&mut World) -> Result<(), Error>>;

/// Execution context passed to each startup and tick system.
pub struct Ctx<'a> {
    pub(crate) world: &'a World,
    pub(crate) name: &'a str,
    pub(crate) access: &'a Access,
    pub(crate) rng: &'a mut Rng,
    /// Per-event-store sequence read cursors private to this system.
    pub(crate) cursors: &'a mut BTreeMap<usize, u64>,
    pub(crate) actions: &'a BTreeMap<String, f32>,
    pub(crate) edges: &'a BTreeMap<String, (u32, u32)>,
    pub(crate) cmd_kinds: &'a [CommandKind],
    pub(crate) cmd_queue: &'a [QueuedCommand],
    pub(crate) cmd_limits: DecodeLimits,
    pub(crate) commands: Vec<Deferred>,
    pub(crate) tick: u64,
    pub(crate) fixed_dt: f64,
    pub(crate) dt: f64,
    pub(crate) game_time: f64,
    /// `(substep_index, substeps_per_tick)`: `(0, 1)` for normal systems.
    pub(crate) sub: (u32, u32),
    pub(crate) last_run: u64,
    pub(crate) seed: u64,
    pub(crate) threads: usize,
    pub(crate) may_spawn: bool,
    pub(crate) derived: Vec<(String, Entity, f32)>,
}

/// Copyable key deriving deterministic, order-independent per-entity [`Rng`]
/// sub-streams for one system run (safe to pass into [`Ctx::par_each_mut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RngKey {
    seed: u64,
    tick: u64,
}

impl RngKey {
    /// Derives `e`'s deterministic RNG stream for this system, tick, and substep,
    /// independent of entity iteration order or thread count.
    #[inline]
    pub fn entity(&self, e: Entity) -> Rng {
        let packed = (u64::from(e.index) << 32) | u64::from(e.generation);
        Rng::keyed(self.seed, &[self.tick, packed])
    }
}

impl<'a> Ctx<'a> {
    /// Registered name of the currently executing system.
    #[inline]
    pub fn name(&self) -> &str {
        self.name
    }

    /// Zero-based tick counter of the tick currently executing.
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Game-time step for this run in seconds (`fixed_dt * time.scale`, or `0.0`
    /// while paused; divided by `substeps` for sub-stepped systems).
    #[inline]
    pub fn dt(&self) -> f32 {
        self.dt as f32
    }

    /// Unscaled fixed step (`1.0 / (tick_hz * substeps)`), independent of pause
    /// and `time.scale`.
    #[inline]
    pub fn fixed_dt(&self) -> f32 {
        self.fixed_dt as f32
    }

    /// Sub-step coordinate `(index, total)` for this run (`(0, 1)` normally).
    #[inline]
    pub fn substep(&self) -> (u32, u32) {
        self.sub
    }

    /// Cumulative scaled game seconds elapsed at the start of this system run.
    #[inline]
    pub fn elapsed(&self) -> f64 {
        self.game_time
    }

    /// Returns `true` on the tick where `key`'s hashed periodic beat of
    /// `period_s` game seconds crosses a boundary (always `false` while paused).
    #[inline]
    pub fn every(&self, period_s: f32, key: u64) -> bool {
        crate::time::beat(self.game_time, self.dt, f64::from(period_s), key)
    }

    /// Run ID of this system's previous execution (`0` before its first run),
    /// for passing to `Column::changed_since` / `Column::iter_changed`.
    #[inline]
    pub fn last_run(&self) -> u64 {
        self.last_run
    }

    fn check<T: Reflect>(&self, write: bool) -> Result<usize, Error> {
        self.check_id(
            TypeId::of::<T>(),
            write,
            &snake_case(T::type_name()),
            T::type_name(),
            "",
        )
    }

    fn check_id(
        &self,
        tid: TypeId,
        write: bool,
        fallback_name: &str,
        ty: &str,
        suffix: &str,
    ) -> Result<usize, Error> {
        match self.world.index_of(tid) {
            Some(idx)
                if self.access.writes.contains(&idx)
                    || (!write && self.access.reads.contains(&idx)) =>
            {
                Ok(idx)
            }
            Some(idx) => {
                let verb = if write { "writes" } else { "reads" };
                Err(Error::access(format!(
                    "`{}` {verb} `{}` without declaring it: add `.{verb}{suffix}::<{ty}>()` where the system is registered",
                    self.name,
                    self.world.info()[idx].name
                )))
            }
            None => {
                let verb = if write { "writes" } else { "reads" };
                Err(Error::access(format!(
                    "`{}` {verb} unregistered store `{fallback_name}` (type `{ty}`)",
                    self.name
                )))
            }
        }
    }

    /// Borrows a declared component column `T` for reading.
    pub fn read<T: Reflect>(&self) -> Result<Ref<'a, Column<T>>, Error> {
        self.check::<T>(false)?;
        self.world.try_column::<T>()
    }

    /// Borrows a declared component column `T` for mutation.
    pub fn write<T: Reflect>(&self) -> Result<RefMut<'a, Column<T>>, Error> {
        self.check::<T>(true)?;
        self.world.try_column_mut::<T>()
    }

    /// Borrows a declared resource `T` for reading.
    pub fn res<T: Reflect>(&self) -> Result<Ref<'a, T>, Error> {
        self.check::<T>(false)?;
        self.world.try_resource::<T>()
    }

    /// Borrows a declared resource `T` for mutation.
    pub fn res_mut<T: Reflect>(&self) -> Result<RefMut<'a, T>, Error> {
        self.check::<T>(true)?;
        self.world.try_resource_mut::<T>()
    }

    /// Borrows a declared opaque store `T` for reading.
    pub fn opaque<T: 'static>(&self) -> Result<Ref<'a, T>, Error> {
        let ty = std::any::type_name::<T>();
        self.check_id(TypeId::of::<T>(), false, ty, ty, "_opaque")?;
        self.world.try_opaque::<T>()
    }

    /// Borrows a declared opaque store `T` for mutation.
    pub fn opaque_mut<T: 'static>(&self) -> Result<RefMut<'a, T>, Error> {
        let ty = std::any::type_name::<T>();
        self.check_id(TypeId::of::<T>(), true, ty, ty, "_opaque")?;
        self.world.try_opaque_mut::<T>()
    }

    /// Records diagnostic data into an optional host-attached observer `T`, if attached.
    ///
    /// Observers are strictly hash-invisible, snapshot-excluded, and reset automatically on
    /// [`crate::Sim::restore`]. By contract, simulation systems must treat this hook as
    /// write-only diagnostic recording and must never branch simulation behavior on whether
    /// an observer is attached (the return value is intentionally `Result<(), Error>`, never
    /// `bool`, though Rust's type system does not prevent closures from inspecting `T`).
    pub fn observe<T: 'static>(&self, f: impl FnOnce(&mut T)) -> Result<(), Error> {
        self.world.observe_mut(f)
    }

    /// Reads unread events of `T` in the 2-tick simulation window, advancing
    /// this system's private cursor.
    pub fn events<T: Reflect>(&mut self) -> Result<Vec<T>, Error> {
        let idx = self.check::<T>(false)?;
        let ev = self.world.try_events::<T>()?;
        Ok(ev.read_from(self.cursors.entry(idx).or_default()))
    }

    /// Reads events of `T` in the 2-tick simulation window using an external
    /// observer cursor without modifying this system's own cursor.
    pub fn observe_events<T: Reflect>(&self, cursor: &mut u64) -> Result<Vec<T>, Error> {
        self.check::<T>(false)?;
        Ok(self.world.try_events::<T>()?.read_from(cursor))
    }

    /// Sequence number of the first event of `T` emitted during the current tick.
    pub fn event_tick_start<T: Reflect>(&self) -> Result<u64, Error> {
        self.check::<T>(false)?;
        Ok(self.world.try_events::<T>()?.tick_start(self.tick))
    }

    /// Weak timeline token identifying this world instance (expires on restore).
    #[inline]
    pub fn event_timeline(&self) -> Weak<()> {
        Arc::downgrade(&self.world.event_timeline)
    }

    /// Returns `true` iff reflected store `T` (component, resource, or event) is
    /// registered in this world and this system has read permission on it — via
    /// [`crate::SystemDecl::reads`], [`crate::SystemDecl::reads_if_registered`], or
    /// implied by write/emit access ([`crate::SystemDecl::writes`],
    /// [`crate::SystemDecl::writes_if_registered`], [`crate::SystemDecl::emits`], or
    /// [`crate::SystemDecl::emits_if_registered`]).
    ///
    /// Matches [`Self::read`], [`Self::res`], [`Self::events`],
    /// [`Self::observe_events`], and [`Self::event_tick_start`] permission checks
    /// (returns `false` for unregistered types and [`crate::Kind::Opaque`] stores,
    /// which are accessed via [`Self::opaque`] / [`Self::opaque_mut`] instead;
    /// startup systems obey the same declared [`Access`] checks as tick systems).
    #[inline]
    pub fn can_read<T: Reflect>(&self) -> bool {
        self.world.index_of(TypeId::of::<T>()).is_some_and(|idx| {
            self.world.info()[idx].kind != crate::world::Kind::Opaque
                && (self.access.reads.contains(&idx) || self.access.writes.contains(&idx))
        })
    }

    /// Returns `true` iff reflected store `T` (component, resource, or event) is
    /// registered in this world and this system has write permission on it — via
    /// [`crate::SystemDecl::writes`], [`crate::SystemDecl::writes_if_registered`],
    /// [`crate::SystemDecl::emits`], or [`crate::SystemDecl::emits_if_registered`].
    ///
    /// Matches [`Self::write`], [`Self::res_mut`], [`Self::insert`], and
    /// [`Self::send`] permission checks (returns `false` for unregistered types and
    /// [`crate::Kind::Opaque`] stores, which are accessed via [`Self::opaque`] /
    /// [`Self::opaque_mut`] instead; write access implies [`Self::can_read`], and
    /// startup systems obey the same declared [`Access`] checks as tick systems).
    #[inline]
    pub fn can_write<T: Reflect>(&self) -> bool {
        self.world.index_of(TypeId::of::<T>()).is_some_and(|idx| {
            self.world.info()[idx].kind != crate::world::Kind::Opaque
                && self.access.writes.contains(&idx)
        })
    }

    /// Returns `true` iff event store `T` is registered in this world as an event and
    /// this system has write/emit access to it (e.g., via [`crate::SystemDecl::emits`] or
    /// [`crate::SystemDecl::emits_if_registered`]).
    #[inline]
    pub fn can_emit<T: Reflect>(&self) -> bool {
        self.world.index_of(TypeId::of::<T>()).is_some_and(|idx| {
            self.world.info()[idx].kind == crate::world::Kind::Event
                && self.access.writes.contains(&idx)
        })
    }

    /// Queues an event of `T` to be emitted after this system returns.
    pub fn send<T: Reflect>(&mut self, event: T) -> Result<(), Error> {
        let idx = self.check::<T>(true)?;
        if self.world.info()[idx].kind != crate::world::Kind::Event {
            return Err(Error::access(format!(
                "`{}` is registered as a {}, not an event",
                self.world.info()[idx].name,
                self.world.info()[idx].kind.name()
            )));
        }
        let (tick, time) = (self.tick, self.game_time);
        self.commands.push(Box::new(move |w: &mut World| {
            w.send_event(tick, time, event)
        }));
        Ok(())
    }

    /// Records a derived diagnostic channel sample `(name, entity, value)` for
    /// this tick (unhashed telemetry for recorders/detectors).
    pub fn derive(&mut self, name: &str, e: Entity, value: f32) {
        self.derived.push((name.to_string(), e, value));
    }

    /// Borrows this system's deterministic per-system [`Rng`] stream.
    #[inline]
    pub fn rng(&mut self) -> &mut Rng {
        self.rng
    }

    /// Returns a copyable [`RngKey`] for deterministic per-entity RNG sub-streams.
    pub fn rng_key(&self) -> RngKey {
        let name_hash = fnv64(self.name.as_bytes());
        let mut derived = if self.sub.0 == 0 {
            Rng::keyed(self.seed, &[name_hash])
        } else {
            Rng::keyed(self.seed, &[name_hash, u64::from(self.sub.0)])
        };
        RngKey {
            seed: derived.next_u64(),
            tick: self.tick,
        }
    }

    /// Current value of registered input action `name` (`0.0` if never set).
    #[inline]
    pub fn action(&self, name: &str) -> f32 {
        self.actions.get(name).copied().unwrap_or(0.0)
    }

    /// Rising edge count (crossing `> 0.5`) for `name` since the previous tick.
    #[inline]
    pub fn pressed(&self, name: &str) -> u32 {
        self.edges.get(name).map_or(0, |e| e.0)
    }

    /// Falling edge count (crossing `<= 0.5`) for `name` since the previous tick.
    #[inline]
    pub fn released(&self, name: &str) -> u32 {
        self.edges.get(name).map_or(0, |e| e.1)
    }

    /// Returns `true` iff entity `e` is currently alive.
    #[inline]
    pub fn is_alive(&self, e: Entity) -> bool {
        self.world.is_alive(e)
    }

    /// Allocates a new live [`Entity`] (requires `.spawns()` on tick systems;
    /// always permitted in startup systems).
    ///
    /// Components attached with [`Self::insert`] become visible once this system
    /// returns.
    pub fn spawn(&mut self) -> Result<Entity, Error> {
        if !self.may_spawn {
            return Err(Error::access(format!(
                "`{}` spawns without declaring it: add `.spawns()` where the system is registered",
                self.name
            )));
        }
        let mut ents = self.world.entities.try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "`{}` cannot spawn while entity table is borrowed",
                self.name
            ))
        })?;
        Ok(ents.alloc())
    }

    /// Queues attachment/replacement of component `T` on `e` when this system returns.
    pub fn insert<T: Reflect>(&mut self, e: Entity, value: T) -> Result<(), Error> {
        let idx = self.check::<T>(true)?;
        if self.world.info()[idx].kind != crate::world::Kind::Component {
            return Err(Error::access(format!(
                "`{}` is registered as a {}, not a component",
                self.world.info()[idx].name,
                self.world.info()[idx].kind.name()
            )));
        }
        self.commands.push(Box::new(move |w: &mut World| {
            w.insert(e, value);
            Ok(())
        }));
        Ok(())
    }

    /// Queues despawn of `e` (and removal of all its components) when this system returns.
    pub fn despawn(&mut self, e: Entity) -> Result<(), Error> {
        if !self.may_spawn {
            return Err(Error::access(format!(
                "`{}` despawns without declaring it: add `.spawns()` where the system is registered",
                self.name
            )));
        }
        self.commands.push(Box::new(move |w: &mut World| {
            w.despawn(e);
            Ok(())
        }));
        Ok(())
    }

    /// Runs `f(index, item)` across `items`, parallelized via `std::thread::scope`
    /// when `Config::parallel` is enabled and `items.len() >= 512`.
    ///
    /// Because each index writes strictly to its own slice slot, results are
    /// bit-for-bit identical regardless of thread count.
    pub fn par_each_mut<T: Send>(&self, items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
        self.par_each_mut_min(items, 512, f);
    }

    /// Like [`Self::par_each_mut`] with an explicit minimum chunk size per thread.
    pub fn par_each_mut_min<T: Send>(
        &self,
        items: &mut [T],
        min_chunk: usize,
        f: impl Fn(usize, &mut T) + Sync,
    ) {
        let min_chunk = min_chunk.max(1);
        let threads = self.threads.min(items.len() / min_chunk).max(1);
        if threads <= 1 {
            items.iter_mut().enumerate().for_each(|(i, t)| f(i, t));
            return;
        }
        let chunk = items.len().div_ceil(threads);
        let f = &f;
        std::thread::scope(|scope| {
            for (chunk_idx, part) in items.chunks_mut(chunk).enumerate() {
                let base = chunk_idx * chunk;
                scope.spawn(move || {
                    for (offset, item) in part.iter_mut().enumerate() {
                        f(base + offset, item);
                    }
                });
            }
        });
    }
}
