//! Deterministic ECS [`World`], generational [`Entity`] allocator, namespaced
//! store registry, path reflection, atomic snapshot restore, and zero-allocation
//! streaming canonical hashing.
//!
//! All internal registries use `BTreeMap` (zero `HashMap`) and stores are
//! ordered deterministically by registration sequence. Components, resources,
//! and events may be registered either globally or inside a `::`-delimited
//! plugin/module namespace (e.g., `"combat::stats"`), preventing name collisions
//! across independent plugins.

use crate::Error;
use crate::column::{ABSENT, Column};
use crate::events::{EventCursor, Events, MAX_EVENT_TIME_S, Sent, Tail};
use crate::reflect::{
    DecodeCtx, DecodeLimits, Field, FieldInfo, Reflect, dec_json_depth, set_object, snake_case,
    take_bytes,
};
use scrim_math::hash::{Fnv1a64, fnv64};
use serde_json::Value;
use std::any::{Any, TypeId};
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Cap upfront `Vec::with_capacity` during entity/column snapshot decoding (64 KiB).
const INITIAL_STORE_BYTES: usize = 64 * 1024;

#[inline]
fn initial_cap<T>(requested: usize) -> usize {
    INITIAL_STORE_BYTES
        .checked_div(std::mem::size_of::<T>())
        .map_or(0, |cap| requested.min(cap))
}

/// Generational entity handle (`index` + `generation`).
///
/// Freed indices are reused deterministically (LIFO) with an incremented
/// generation. Live generations occupy `0..u32::MAX`; `u32::MAX` is reserved
/// exclusively as a permanent retired tombstone so generations never wrap
/// around and snapshot states remain unambiguous.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

impl Entity {
    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

impl Field for Entity {
    const MIN_BYTES: usize = 8;

    fn ty() -> String {
        "entity".into()
    }

    fn to_json(&self) -> Value {
        serde_json::json!([self.index, self.generation])
    }

    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
        let next_depth = dec_json_depth(depth_left)?;
        let arr = v.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            Error::path(format!(
                "expected an entity as [index, generation], got {v}"
            ))
        })?;
        let index =
            u32::from_json_with(&arr[0], next_depth).map_err(|e| e.with_prefix("entity.index"))?;
        let generation = u32::from_json_with(&arr[1], next_depth)
            .map_err(|e| e.with_prefix("entity.generation"))?;
        Ok(Entity { index, generation })
    }

    fn put(&self, out: &mut Vec<u8>) {
        self.index.put(out);
        self.generation.put(out);
    }

    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        let index = u32::take_with(input, ctx)?;
        let generation = u32::take_with(input, ctx)?;
        Ok(Entity { index, generation })
    }

    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u32(self.index);
        h.write_u32(self.generation);
    }
}

/// Deterministic generational entity allocator with LIFO free-list reuse and
/// generation-exhaustion retirement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entities {
    generations: Vec<u32>,
    alive: Vec<bool>,
    free: Vec<u32>,
    live_count: usize,
}

impl Entities {
    /// Allocates a new live entity (reusing the most recently freed index if available).
    pub fn alloc(&mut self) -> Entity {
        if let Some(index) = self.free.pop() {
            let idx = index as usize;
            self.alive[idx] = true;
            self.live_count += 1;
            return Entity {
                index,
                generation: self.generations[idx],
            };
        }
        assert!(
            self.generations.len() < ABSENT as usize,
            "Entities::alloc: entity table capacity exceeded u32::MAX - 1"
        );
        let index = self.generations.len() as u32;
        self.generations.push(0);
        self.alive.push(true);
        self.live_count += 1;
        Entity {
            index,
            generation: 0,
        }
    }

    /// Frees `e` if alive, returning `true` if freed or `false` if already dead/stale.
    ///
    /// Live generations occupy `0..u32::MAX`. When a live entity at generation
    /// `u32::MAX - 1` is freed, its generation advances to the permanent retired
    /// tombstone `u32::MAX` and the slot is never returned to the free list.
    pub fn free(&mut self, e: Entity) -> bool {
        if !self.is_alive(e) {
            return false;
        }
        let idx = e.index as usize;
        self.alive[idx] = false;
        self.live_count -= 1;
        let next_gen = self.generations[idx]
            .checked_add(1)
            .expect("Entities::free: live entity cannot have retired generation u32::MAX");
        self.generations[idx] = next_gen;
        if next_gen < u32::MAX {
            self.free.push(e.index);
        }
        true
    }

    /// Total allocated slot capacity (live + free + retired).
    #[inline]
    pub fn len(&self) -> usize {
        self.generations.len()
    }

    /// Returns `true` iff no slots have ever been allocated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.generations.is_empty()
    }

    /// Current number of live entities (O(1)).
    #[inline]
    pub fn live(&self) -> usize {
        self.live_count
    }

    /// Returns `true` iff `e` matches an alive slot with the exact generation.
    #[inline]
    pub fn is_alive(&self, e: Entity) -> bool {
        let idx = e.index as usize;
        self.alive.get(idx) == Some(&true) && self.generations[idx] == e.generation
    }

    /// Returns the currently live [`Entity`] at `index`, if any.
    #[inline]
    pub fn at(&self, index: u32) -> Option<Entity> {
        let idx = index as usize;
        (self.alive.get(idx) == Some(&true)).then(|| Entity {
            index,
            generation: self.generations[idx],
        })
    }

    /// Encodes the allocator state into `out`.
    pub fn put(&self, out: &mut Vec<u8>) {
        let count = u32::try_from(self.generations.len())
            .expect("E-SNAPSHOT: entity count exceeds u32::MAX");
        count.put(out);
        for (&g, &a) in self.generations.iter().zip(&self.alive) {
            g.put(out);
            a.put(out);
        }
        let free_len =
            u32::try_from(self.free.len()).expect("E-SNAPSHOT: free entity list exceeds u32::MAX");
        free_len.put(out);
        for &f in &self.free {
            f.put(out);
        }
    }

    /// Decodes an [`Entities`] table under `ctx`, validating slot bounds,
    /// generation invariants, retired-slot tombstones, and duplicate-free
    /// free-list integrity.
    pub fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        let count = u32::take_with(input, ctx)? as usize;
        if count >= ABSENT as usize {
            return Err(Error::snapshot(format!(
                "entity table count {count} exceeds maximum {}",
                ABSENT - 1
            )));
        }
        // Each slot encodes u32 (4 bytes) + bool (1 byte) = 5 bytes.
        let max_slots = input.len() / 5;
        if count > max_slots {
            return Err(Error::snapshot(format!(
                "entity table of {count} slots exceeds safe limit {max_slots} for {} remaining bytes",
                input.len()
            )));
        }
        let slot_alloc = count
            .checked_mul(std::mem::size_of::<u32>() + std::mem::size_of::<bool>())
            .ok_or_else(|| Error::snapshot("entity table allocation overflow"))?;
        ctx.charge_alloc(slot_alloc)?;

        let mut generations = Vec::with_capacity(initial_cap::<u32>(count));
        let mut alive = Vec::with_capacity(initial_cap::<bool>(count));
        let mut live_count = 0usize;
        for slot in 0..count {
            let generation = u32::take_with(input, ctx)?;
            let is_alive = bool::take_with(input, ctx)?;
            if is_alive && generation == u32::MAX {
                return Err(Error::snapshot(format!(
                    "entity slot {slot} is alive with reserved retired generation u32::MAX"
                )));
            }
            if !is_alive && generation == 0 {
                return Err(Error::snapshot(format!(
                    "entity slot {slot} is dead with generation 0 (unreachable allocator state)"
                )));
            }
            if is_alive {
                live_count += 1;
            }
            generations.push(generation);
            alive.push(is_alive);
        }

        let free_len = u32::take_with(input, ctx)? as usize;
        let max_free = (input.len() / 4).min(count);
        if free_len > max_free {
            return Err(Error::snapshot(format!(
                "free entity list of {free_len} entries exceeds safe limit {max_free}"
            )));
        }
        let free_alloc = free_len
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| Error::snapshot("free entity list allocation overflow"))?;
        let seen_bytes = count.div_ceil(8);
        let total_free_alloc = free_alloc
            .checked_add(seen_bytes)
            .ok_or_else(|| Error::snapshot("free entity list allocation overflow"))?;
        ctx.charge_alloc(total_free_alloc)?;

        let mut free = Vec::with_capacity(initial_cap::<u32>(free_len));
        let mut seen_free = vec![0u8; seen_bytes];
        for _ in 0..free_len {
            let f = u32::take_with(input, ctx)?;
            let idx = f as usize;
            if alive.get(idx) != Some(&false) {
                return Err(Error::snapshot(format!(
                    "free entity index {f} is not a dead slot in table of {count}"
                )));
            }
            if generations[idx] == u32::MAX {
                return Err(Error::snapshot(format!(
                    "retired entity index {f} (generation u32::MAX) must not appear in free list"
                )));
            }
            let mask = 1u8 << (idx & 7);
            if (seen_free[idx >> 3] & mask) != 0 {
                return Err(Error::snapshot(format!(
                    "duplicate free entity index {f} in snapshot"
                )));
            }
            seen_free[idx >> 3] |= mask;
            free.push(f);
        }

        // Every non-retired dead slot (`generation < u32::MAX`) must appear in `free` once.
        for idx in 0..count {
            let is_seen = (seen_free[idx >> 3] & (1u8 << (idx & 7))) != 0;
            if !alive[idx] && generations[idx] < u32::MAX && !is_seen {
                return Err(Error::snapshot(format!(
                    "dead entity slot {idx} (generation {}) is missing from free list",
                    generations[idx]
                )));
            }
        }

        Ok(Self {
            generations,
            alive,
            free,
            live_count,
        })
    }

    /// Streams a zero-allocation canonical hash of the allocator state into `h`.
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.generations.len() as u64);
        for (&g, &a) in self.generations.iter().zip(&self.alive) {
            h.write_u32(g);
            h.write_bool(a);
        }
        h.write_u64(self.free.len() as u64);
        for &f in &self.free {
            h.write_u32(f);
        }
    }
}

/// Entity selection for a reflected path: `[3]` for one entity, `[*]` for all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sel {
    One(Entity),
    All,
}

/// Classification of a registered store inside a [`World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Component,
    Resource,
    Event,
    /// Non-reflected subsystem state (e.g. a physics world) persisted via save/load callbacks.
    Opaque,
}

impl Kind {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Kind::Component => "component",
            Kind::Resource => "resource",
            Kind::Event => "event",
            Kind::Opaque => "opaque",
        }
    }

    #[inline]
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Kind::Component => 0,
            Kind::Resource => 1,
            Kind::Event => 2,
            Kind::Opaque => 3,
        }
    }
}

/// Type-erased store interface implemented by [`Column<T>`], resources,
/// [`Events<T>`], and opaque stores.
pub(crate) trait Store: Send {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    fn put(&self, out: &mut Vec<u8>);

    /// Decodes a fresh store instance from `input` without mutating `self` so
    /// [`World::take_with`] remains completely atomic on error.
    fn decode_fresh(
        &self,
        input: &mut &[u8],
        entities: &Entities,
        ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error>;

    /// Zero-allocation canonical hash of this store's simulation state.
    fn hash_into(&self, h: &mut Fnv1a64);

    fn get(&self, sel: Sel, field: Option<&str>) -> Result<Value, Error>;
    fn set(&mut self, sel: Sel, field: Option<&str>, v: &Value) -> Result<(), Error>;

    fn remove(&mut self, _e: Entity) {}
    fn contains_entity(&self, _e: Entity) -> bool {
        false
    }
    fn entities(&self) -> &[Entity] {
        &[]
    }

    /// Advances an event store to `tick` at simulation time `now`.
    fn new_tick(&mut self, _tick: u64, _now: f64) {}

    /// Sets the change stamp written onto component mutations.
    fn set_now(&mut self, _run: u64) {}

    /// Events emitted during `tick` as JSON (event stores only).
    fn sent_at(&self, _tick: u64) -> Vec<Value> {
        Vec::new()
    }

    /// Maximum event tick or floor currently recorded in this event store (for snapshot validation).
    fn max_event_tick(&self) -> Option<u64> {
        None
    }

    /// First non-finite float field: `(Option<Entity>, field_name)`.
    fn non_finite(&self) -> Option<(Option<Entity>, &'static str)> {
        None
    }

    /// First field violating its declared range: `(Option<Entity>, "field: why")`.
    fn out_of_range(&self) -> Option<(Option<Entity>, String)> {
        None
    }

    /// First out-of-range value written at or after `run`.
    fn out_of_range_in(&self, _run: u64) -> Option<(Option<Entity>, String)> {
        self.out_of_range()
    }

    /// Unhashed presentation tail encoding (event stores only).
    fn put_tail(&self, _out: &mut Vec<u8>) {}
    fn decode_tail_fresh(
        &self,
        _input: &mut &[u8],
        _max_orders: u64,
        _ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error> {
        Err(Error::snapshot("store does not support event tails"))
    }
    fn has_tail(&self) -> bool {
        false
    }
    fn retime(&mut self, _tick: u64, _now: f64, _dt: f64, _order: &mut u64) {}

    /// Atomically constructs/updates `e`'s component from a JSON object (components only).
    fn insert_json(&mut self, _e: Entity, _v: &Value) -> Result<(), Error> {
        Err(Error::path("insert_json only applies to component stores"))
    }

    /// Validates a JSON object against this component or resource store without mutating it.
    fn validate_json(&self, _v: &Value) -> Result<(), Error> {
        Err(Error::path(
            "validate_json only applies to component and resource stores",
        ))
    }
}

pub(crate) fn field_of<T: Reflect>(t: &T, field: Option<&str>) -> Result<Value, Error> {
    match field {
        None => Ok(Reflect::to_json(t)),
        Some(f) => t.get(f).ok_or_else(|| no_field::<T>(f)),
    }
}

fn set_field<T: Reflect>(t: &mut T, field: Option<&str>, v: &Value) -> Result<(), Error> {
    match field {
        None => set_object(t, v),
        Some(f) if !T::fields().iter().any(|x| x.name == f) => Err(no_field::<T>(f)),
        Some(f) => t
            .set(f, v)
            .map_err(|e| e.with_prefix(format!("{}.{f}", snake_case(T::type_name())))),
    }
}

fn no_field<T: Reflect>(f: &str) -> Error {
    let names: Vec<&str> = T::fields().iter().map(|x| x.name).collect();
    if names.is_empty() {
        Error::path(format!(
            "`{}` has no fields (got `{f}`)",
            snake_case(T::type_name())
        ))
    } else {
        Error::path(format!(
            "`{}` has no field `{f}` (valid fields: {})",
            snake_case(T::type_name()),
            names.join(", ")
        ))
    }
}

fn missing<T: Reflect>(e: Entity) -> Error {
    Error::path(format!(
        "entity {} (generation {}) has no `{}`",
        e.index,
        e.generation,
        snake_case(T::type_name())
    ))
}

impl<T: Reflect> Store for Column<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn put(&self, out: &mut Vec<u8>) {
        let len = u32::try_from(self.len()).expect("E-SNAPSHOT: column length exceeds u32::MAX");
        len.put(out);
        for ((e, v), &stamp) in self.iter().zip(self.stamps()) {
            e.put(out);
            stamp.put(out);
            v.put(out);
        }
    }

    fn decode_fresh(
        &self,
        input: &mut &[u8],
        entities: &Entities,
        ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error> {
        let n = u32::take_with(input, ctx)? as usize;
        // Every row encodes Entity (8) + stamp (8) + T (MIN_ENCODED_BYTES) >= 16 bytes.
        let min_row_bytes = 16usize.saturating_add(T::MIN_ENCODED_BYTES);
        let limit = (input.len() / min_row_bytes).min(entities.live());
        if n > limit {
            return Err(Error::snapshot(format!(
                "column `{}` row count {n} exceeds safe limit {limit} (live entities: {}, remaining bytes: {})",
                snake_case(T::type_name()),
                entities.live(),
                input.len()
            )));
        }

        let row_size = std::mem::size_of::<T>()
            .saturating_add(std::mem::size_of::<Entity>())
            .saturating_add(std::mem::size_of::<u64>());
        let row_alloc = n
            .checked_mul(row_size)
            .ok_or_else(|| Error::snapshot("column row allocation overflow"))?;
        ctx.charge_alloc(row_alloc)?;

        let mut col = Column::<T>::default();
        col.set_write_stamp(self.write_stamp());
        col.reserve_rows_exact(n);
        for row in 0..n {
            let e = Entity::take_with(input, ctx)?;
            if !entities.is_alive(e) {
                return Err(Error::snapshot(format!(
                    "column `{}` row {row} references dead or invalid entity [{}, {}]",
                    snake_case(T::type_name()),
                    e.index,
                    e.generation
                )));
            }
            if col.contains(e) {
                return Err(Error::snapshot(format!(
                    "column `{}` has duplicate row for entity [{}, {}]",
                    snake_case(T::type_name()),
                    e.index,
                    e.generation
                )));
            }
            let stamp = u64::take_with(input, ctx)?;
            let value = T::take_with(input, ctx)?;
            let needed = (e.index as usize) + 1;
            let cur_cap = col.sparse_capacity();
            if needed > cur_cap {
                let doubled = cur_cap.saturating_mul(2).min(entities.len());
                let want = needed.max(doubled);
                let max_affordable =
                    cur_cap.saturating_add(ctx.alloc_bytes_left() / std::mem::size_of::<u32>());
                let target = if want <= max_affordable { want } else { needed };
                let growth = (target - cur_cap)
                    .checked_mul(std::mem::size_of::<u32>())
                    .ok_or_else(|| Error::snapshot("column sparse index allocation overflow"))?;
                ctx.charge_alloc(growth)?;
                col.reserve_sparse_exact_to(target);
            }
            col.insert_with_stamp(e, value, stamp);
        }
        Ok(Box::new(col))
    }

    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.len() as u64);
        for ((e, v), &stamp) in self.iter().zip(self.stamps()) {
            e.hash_into(h);
            h.write_u64(stamp);
            v.hash_into(h);
        }
    }

    fn get(&self, sel: Sel, field: Option<&str>) -> Result<Value, Error> {
        match sel {
            Sel::One(e) => field_of(self.get(e).ok_or_else(|| missing::<T>(e))?, field),
            Sel::All => self
                .values()
                .iter()
                .map(|t| field_of(t, field))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array),
        }
    }

    fn set(&mut self, sel: Sel, field: Option<&str>, v: &Value) -> Result<(), Error> {
        let which: Vec<Entity> = match sel {
            Sel::One(e) => vec![e],
            Sel::All => self.entities().to_vec(),
        };
        if which.is_empty() {
            // Still validate field existence, value type, and declared ranges
            // even when the column currently has 0 entities.
            let mut probe = T::default();
            return set_field(&mut probe, field, v);
        }
        let mut next = Vec::with_capacity(which.len());
        for &e in &which {
            let mut t = self.get(e).ok_or_else(|| missing::<T>(e))?.clone();
            set_field(&mut t, field, v)?;
            next.push(t);
        }
        for (e, t) in which.into_iter().zip(next) {
            if let Some(mut slot) = self.get_mut(e) {
                *slot = t;
            }
        }
        Ok(())
    }

    fn remove(&mut self, e: Entity) {
        Column::remove(self, e);
    }

    fn contains_entity(&self, e: Entity) -> bool {
        Column::contains(self, e)
    }

    fn entities(&self) -> &[Entity] {
        Column::entities(self)
    }

    fn set_now(&mut self, run: u64) {
        self.set_write_stamp(run);
    }

    fn non_finite(&self) -> Option<(Option<Entity>, &'static str)> {
        self.iter()
            .find_map(|(e, t)| t.non_finite().map(|f| (Some(e), f)))
    }

    fn out_of_range(&self) -> Option<(Option<Entity>, String)> {
        self.iter()
            .find_map(|(e, t)| t.out_of_range().map(|f| (Some(e), f)))
    }

    fn out_of_range_in(&self, run: u64) -> Option<(Option<Entity>, String)> {
        self.iter()
            .zip(self.stamps())
            .filter(|(_, s)| **s >= run)
            .find_map(|((e, t), _)| t.out_of_range().map(|f| (Some(e), f)))
    }

    fn insert_json(&mut self, e: Entity, v: &Value) -> Result<(), Error> {
        if let Some(existing) = self.get(e) {
            let mut val = existing.clone();
            set_object(&mut val, v)?;
            if v.as_object().is_some_and(|m| !m.is_empty())
                && let Some(mut slot) = self.get_mut(e)
            {
                *slot = val;
            }
            return Ok(());
        }
        let mut val = T::default();
        set_object(&mut val, v)?;
        self.insert(e, val);
        Ok(())
    }

    fn validate_json(&self, v: &Value) -> Result<(), Error> {
        let mut val = T::default();
        set_object(&mut val, v)
    }
}

/// Resource store holding a single reflected value of type `T`.
#[derive(Clone, Debug)]
pub(crate) struct Res<T>(pub(crate) T);

impl<T: Reflect> Store for Res<T> {
    fn as_any(&self) -> &dyn Any {
        &self.0
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        &mut self.0
    }

    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out);
    }

    fn decode_fresh(
        &self,
        input: &mut &[u8],
        _entities: &Entities,
        ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error> {
        Ok(Box::new(Res(T::take_with(input, ctx)?)))
    }

    fn hash_into(&self, h: &mut Fnv1a64) {
        self.0.hash_into(h);
    }

    fn get(&self, _: Sel, field: Option<&str>) -> Result<Value, Error> {
        field_of(&self.0, field)
    }

    fn set(&mut self, _: Sel, field: Option<&str>, v: &Value) -> Result<(), Error> {
        let mut next = self.0.clone();
        set_field(&mut next, field, v)?;
        self.0 = next;
        Ok(())
    }

    fn non_finite(&self) -> Option<(Option<Entity>, &'static str)> {
        self.0.non_finite().map(|f| (None, f))
    }

    fn out_of_range(&self) -> Option<(Option<Entity>, String)> {
        self.0.out_of_range().map(|f| (None, f))
    }

    fn validate_json(&self, v: &Value) -> Result<(), Error> {
        let mut next = self.0.clone();
        set_object(&mut next, v)
    }
}

/// Callback saving an opaque store's deterministic state to bytes.
pub type SaveFn<T> = Arc<dyn Fn(&T) -> Vec<u8> + Send + Sync>;

/// Callback restoring an opaque store's deterministic state from bytes.
///
/// Snapshot decoding charges `input.len()` against [`DecodeCtx`] before invoking
/// this callback; callbacks that decompress or amplify serialized payloads are
/// responsible for bounding their own internal allocations.
pub type LoadFn<T> = Arc<dyn Fn(&[u8]) -> Result<T, Error> + Send + Sync>;

/// Non-reflected subsystem state (e.g. physics world) persisted via save/load callbacks.
pub(crate) struct Opaque<T> {
    pub(crate) value: T,
    pub(crate) save: SaveFn<T>,
    pub(crate) load: LoadFn<T>,
}

impl<T: Send + 'static> Store for Opaque<T> {
    fn as_any(&self) -> &dyn Any {
        &self.value
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        &mut self.value
    }

    fn put(&self, out: &mut Vec<u8>) {
        out.extend((self.save)(&self.value));
    }

    fn decode_fresh(
        &self,
        input: &mut &[u8],
        _entities: &Entities,
        ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error> {
        ctx.charge_alloc(input.len())?;
        let value = (self.load)(input)?;
        *input = &[];
        Ok(Box::new(Opaque {
            value,
            save: Arc::clone(&self.save),
            load: Arc::clone(&self.load),
        }))
    }

    fn hash_into(&self, h: &mut Fnv1a64) {
        let bytes = (self.save)(&self.value);
        h.write_u64(bytes.len() as u64);
        h.write_bytes(&bytes);
    }

    fn get(&self, _: Sel, field: Option<&str>) -> Result<Value, Error> {
        if let Some(f) = field {
            return Err(Error::path(format!(
                "opaque store has no reflected field `{f}`"
            )));
        }
        let bytes = (self.save)(&self.value);
        Ok(serde_json::json!({
            "opaque": true,
            "bytes": bytes.len(),
            "hash": format!("{:016x}", fnv64(&bytes)),
        }))
    }

    fn set(&mut self, _: Sel, _: Option<&str>, _: &Value) -> Result<(), Error> {
        Err(Error::path(
            "opaque stores cannot be mutated by path; use the owning plugin's methods",
        ))
    }
}

/// Static + registration metadata for one registered store in a [`World`].
#[derive(Clone, Debug)]
pub struct StoreInfo {
    /// Canonical path name (`"health"` or `"combat::health"`).
    pub name: String,
    /// Optional plugin/module namespace (`Some("combat")`), or `None` for global stores.
    pub namespace: Option<String>,
    /// Unqualified `snake_case` type name (`"health"`).
    pub short_name: String,
    pub kind: Kind,
    pub doc: &'static str,
    pub fields: &'static [FieldInfo],
    schema_hash: u64,
    ranged: bool,
}

fn compute_store_schema_hash(name: &str, kind: Kind, fields: &[FieldInfo]) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_str("scrim-store-schema-3");
    h.write_str(name);
    h.write_u8(kind.tag());
    h.write_u64(fields.len() as u64);
    let mut visited = std::collections::BTreeMap::new();
    for f in fields {
        h.write_str(f.name);
        (f.hash_schema)(&mut h, &mut visited);
    }
    h.finish()
}

/// Serializes one [`FieldInfo`] to JSON for CLI `describe` introspection.
///
/// Exact integer ranges emit lossless JSON integers (preserving full `i64`/`u64`
/// precision); open ends serialize as `null`.
pub fn field_json(f: &FieldInfo) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("name".into(), Value::String(f.name.into()));
    map.insert("type".into(), Value::String((f.ty)()));
    map.insert("schema".into(), Value::String((f.describe_schema)()));
    map.insert("unit".into(), Value::String(f.unit.into()));
    map.insert("doc".into(), Value::String(f.doc.into()));

    if let Some(r) = f.exact_range {
        let bound_to_json = |has: bool, is_float: bool, flt: f64, int: i128| -> Value {
            if !has {
                return Value::Null;
            }
            if !is_float {
                if let Ok(u) = u64::try_from(int) {
                    return serde_json::json!(u);
                }
                if let Ok(i) = i64::try_from(int) {
                    return serde_json::json!(i);
                }
            }
            if flt.is_finite() {
                serde_json::json!(flt)
            } else {
                Value::Null
            }
        };
        let lo = bound_to_json(r.has_lo, r.lo_is_float, r.lo, r.int_lo);
        let hi = bound_to_json(r.has_hi, r.hi_is_float, r.hi, r.int_hi);
        map.insert("range".into(), Value::Array(vec![lo, hi]));
    } else if let Some((lo, hi)) = f.range {
        map.insert(
            "range".into(),
            serde_json::json!([lo.is_finite().then_some(lo), hi.is_finite().then_some(hi)]),
        );
    }

    let variants = (f.variants)();
    if !variants.is_empty() {
        map.insert("variants".into(), serde_json::json!(variants));
    }
    Value::Object(map)
}

impl StoreInfo {
    /// Cached canonical 64-bit FNV-1a layout fingerprint of this store: covers its
    /// canonical registration name, store [`Kind`], and every reflected field's
    /// `(name, recursive schema)` in declaration order.
    ///
    /// Nested `reflect!` structs, `reflect_enum!` variant lists, fixed arrays,
    /// `Vec<T>`, and `Option<T>` wrappers are hashed recursively with DFS
    /// discovery-ID hashing via [`crate::Field::hash_schema_with`]. Doc comments,
    /// inline units, and `[lo..=hi]` ranges are excluded so non-layout metadata
    /// tweaks do not invalidate binary-compatible snapshots.
    ///
    /// [`Kind::Opaque`] stores have no reflected fields (`fields` is empty):
    /// they contribute `(name, Kind::Opaque)` and remain responsible for
    /// validating their own internal binary codec version inside [`LoadFn`].
    #[inline]
    pub fn schema_hash(&self) -> u64 {
        self.schema_hash
    }

    /// Lowercase 16-hex-digit layout fingerprint matching [`Self::schema_hash`].
    pub fn layout_id(&self) -> String {
        format!("{:016x}", self.schema_hash())
    }

    /// Emits a structured JSON description of this store for coding-agent inspection.
    pub fn describe(&self) -> Value {
        let fields: Vec<Value> = self.fields.iter().map(field_json).collect();
        let mut map = serde_json::Map::new();
        map.insert("name".into(), Value::String(self.name.clone()));
        if let Some(ns) = &self.namespace {
            map.insert("namespace".into(), Value::String(ns.clone()));
        }
        map.insert("short_name".into(), Value::String(self.short_name.clone()));
        map.insert("kind".into(), Value::String(self.kind.name().into()));
        map.insert("doc".into(), Value::String(self.doc.into()));
        map.insert("fields".into(), Value::Array(fields));
        Value::Object(map)
    }
}

/// Validates a single lowercase ASCII identifier segment `[a-z_][a-z0-9_]*`.
pub(crate) fn validate_segment(seg: &str, raw: &str, label: &str) -> Result<(), Error> {
    if seg.is_empty() {
        return Err(Error::schedule(format!(
            "{label} `{raw}` contains an empty `::` segment"
        )));
    }
    let bytes = seg.as_bytes();
    let first_ok = bytes[0].is_ascii_lowercase() || bytes[0] == b'_';
    let rest_ok = bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_');
    if !first_ok || !rest_ok {
        return Err(Error::schedule(format!(
            "{label} `{raw}` has invalid segment `{seg}` (expected lowercase ASCII `[a-z_][a-z0-9_]*`)"
        )));
    }
    Ok(())
}

/// Validates a `::`-delimited namespace or store identifier (no `.`, `[`, `]`, or empty segments).
pub(crate) fn validate_scoped_name(raw: &str, label: &str) -> Result<(), Error> {
    if raw.is_empty() {
        return Err(Error::schedule(format!("{label} must not be empty")));
    }
    for seg in raw.split("::") {
        validate_segment(seg, raw, label)?;
    }
    Ok(())
}

/// First non-finite float found by [`World::non_finite`]: `(store_name, Option<Entity>, field)`.
pub type NonFiniteHit<'a> = (&'a str, Option<Entity>, &'static str);

/// First out-of-range value found by [`World::out_of_range`]: `(store_name, Option<Entity>, reason)`.
pub type OutOfRangeHit<'a> = (&'a str, Option<Entity>, String);

type DecodedTail = (u64, Vec<(usize, Box<dyn Store>)>);

trait ObserverSlot: Send {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
    fn on_restore(&mut self);
}

struct TypedObserver<T> {
    value: T,
    on_restore: fn(&mut T),
}

impl<T: Send + 'static> ObserverSlot for TypedObserver<T> {
    fn as_any(&self) -> &dyn Any {
        &self.value
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        &mut self.value
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        Box::new(self.value)
    }

    fn on_restore(&mut self) {
        (self.on_restore)(&mut self.value);
    }
}

/// Simulation state container holding generational [`Entities`] and all
/// registered component columns, resources, event stores, and opaque stores.
///
/// Each store lives inside its own [`RefCell`] so systems can borrow disjoint
/// stores simultaneously (read/write access is enforced by the scheduler).
pub struct World {
    pub(crate) entities: RefCell<Entities>,
    stores: Vec<RefCell<Box<dyn Store>>>,
    info: Vec<StoreInfo>,
    by_type: BTreeMap<TypeId, usize>,
    by_name: BTreeMap<String, usize>,
    /// Unique timeline identity for [`EventCursor`] cross-world detection (unhashed).
    pub(crate) event_timeline: Arc<()>,
    /// Global cross-type event counter (`Sent::order`, presentation-only, unhashed).
    orders: Cell<u64>,
    /// Optional host-attached diagnostic observers (strictly excluded from hashing,
    /// snapshots, diffs, and `describe`; reset automatically on atomic restore).
    observers: BTreeMap<TypeId, RefCell<Box<dyn ObserverSlot>>>,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("stores", &self.stores.len())
            .field("entities_len", &self.entities.try_borrow().map(|e| e.len()))
            .finish()
    }
}

impl World {
    /// Creates an empty world with zero registered stores and zero entities.
    pub fn new() -> Self {
        Self {
            entities: RefCell::new(Entities::default()),
            stores: Vec::new(),
            info: Vec::new(),
            by_type: BTreeMap::new(),
            by_name: BTreeMap::new(),
            event_timeline: Arc::new(()),
            orders: Cell::new(0),
            observers: BTreeMap::new(),
        }
    }

    fn canonical_store_name<T: Reflect>(
        namespace: Option<&str>,
    ) -> Result<(String, Option<String>, String), Error> {
        let short_name = snake_case(T::type_name());
        if short_name.is_empty() {
            return Err(Error::schedule("reflected store name must not be empty"));
        }
        validate_segment(&short_name, &short_name, "store name")?;
        match namespace {
            Some(ns) => {
                validate_scoped_name(ns, "store namespace")?;
                Ok((
                    format!("{ns}::{short_name}"),
                    Some(ns.to_string()),
                    short_name,
                ))
            }
            None => Ok((short_name.clone(), None, short_name)),
        }
    }

    fn add<T: Reflect>(
        &mut self,
        namespace: Option<&str>,
        kind: Kind,
        store: Box<dyn Store>,
    ) -> Result<usize, Error> {
        let (canonical, ns_owned, short_name) = Self::canonical_store_name::<T>(namespace)?;

        let tid = TypeId::of::<T>();
        if let Some(&existing) = self.by_type.get(&tid) {
            let other = &self.info[existing];
            return Err(Error::schedule(format!(
                "type `{}` is already registered as `{}` ({})",
                T::type_name(),
                other.name,
                other.kind.name()
            )));
        }
        if let Some(&existing) = self.by_name.get(&canonical) {
            let other = &self.info[existing];
            return Err(Error::schedule(format!(
                "store name `{canonical}` is already registered as a {} (use `*_in(\"namespace\")` to disambiguate plugin types)",
                other.kind.name()
            )));
        }

        // Components and events may be default-constructed on insertion/probing;
        // resources validate their explicit initial value in `register_resource_opt`.
        if kind != Kind::Resource {
            let def = T::default();
            if let Some(f) = def.non_finite() {
                return Err(Error::schedule(format!(
                    "`{canonical}`: default value has non-finite field `{f}`"
                )));
            }
            if let Some(bad) = def.out_of_range() {
                return Err(Error::schedule(format!(
                    "`{canonical}`: its default violates its own range: {bad} (fix the default or range in reflect!)"
                )));
            }
        }

        let idx = self.stores.len();
        let fields = T::fields();
        let schema_hash = compute_store_schema_hash(&canonical, kind, fields);
        let ranged = T::has_ranges();
        self.by_type.insert(tid, idx);
        self.by_name.insert(canonical.clone(), idx);
        self.info.push(StoreInfo {
            name: canonical,
            namespace: ns_owned,
            short_name,
            kind,
            doc: T::doc(),
            fields,
            schema_hash,
            ranged,
        });
        self.stores.push(RefCell::new(store));
        Ok(idx)
    }

    /// Registers component type `T` in the global store namespace.
    pub fn register_component<T: Reflect>(&mut self) -> Result<usize, Error> {
        self.add::<T>(None, Kind::Component, Box::new(Column::<T>::default()))
    }

    /// Registers component type `T` under `namespace` (e.g. `"combat::health"`).
    pub fn register_component_in<T: Reflect>(&mut self, namespace: &str) -> Result<usize, Error> {
        self.add::<T>(
            Some(namespace),
            Kind::Component,
            Box::new(Column::<T>::default()),
        )
    }

    /// Registers resource type `T` with initial `value` in the global store namespace.
    pub fn register_resource<T: Reflect>(&mut self, value: T) -> Result<usize, Error> {
        self.register_resource_opt(None, value)
    }

    /// Registers resource type `T` with initial `value` under `namespace` (e.g. `"combat::config"`).
    pub fn register_resource_in<T: Reflect>(
        &mut self,
        namespace: &str,
        value: T,
    ) -> Result<usize, Error> {
        self.register_resource_opt(Some(namespace), value)
    }

    fn register_resource_opt<T: Reflect>(
        &mut self,
        namespace: Option<&str>,
        value: T,
    ) -> Result<usize, Error> {
        let (canonical, _, _) = Self::canonical_store_name::<T>(namespace)?;
        if let Some(f) = value.non_finite() {
            return Err(Error::schedule(format!(
                "`{canonical}`: initial resource value has non-finite field `{f}`"
            )));
        }
        if let Some(bad) = value.out_of_range() {
            return Err(Error::schedule(format!(
                "`{canonical}`: initial resource value violates its range: {bad}"
            )));
        }
        self.add::<T>(namespace, Kind::Resource, Box::new(Res(value)))
    }

    /// Registers event type `T` in the global store namespace.
    pub fn register_event<T: Reflect>(&mut self) -> Result<usize, Error> {
        self.add::<T>(None, Kind::Event, Box::new(Events::<T>::default()))
    }

    /// Registers event type `T` under `namespace` (e.g. `"combat::hit"`).
    pub fn register_event_in<T: Reflect>(&mut self, namespace: &str) -> Result<usize, Error> {
        self.add::<T>(
            Some(namespace),
            Kind::Event,
            Box::new(Events::<T>::default()),
        )
    }

    /// Registers an opaque (non-reflected) store persisted via `save`/`load` callbacks.
    pub fn register_opaque<T: Send + 'static>(
        &mut self,
        name: &str,
        value: T,
        save: SaveFn<T>,
        load: LoadFn<T>,
    ) -> Result<usize, Error> {
        validate_scoped_name(name, "opaque store name")?;
        let tid = TypeId::of::<T>();
        if let Some(&existing) = self.by_type.get(&tid) {
            let other = &self.info[existing];
            return Err(Error::schedule(format!(
                "opaque store type is already registered as `{}` ({})",
                other.name,
                other.kind.name()
            )));
        }
        if let Some(&existing) = self.by_name.get(name) {
            let other = &self.info[existing];
            return Err(Error::schedule(format!(
                "store name `{name}` is already registered as a {}",
                other.kind.name()
            )));
        }
        let (namespace, short_name) = match name.rsplit_once("::") {
            Some((ns, short)) => (Some(ns.to_string()), short.to_string()),
            None => (None, name.to_string()),
        };
        let idx = self.stores.len();
        let schema_hash = compute_store_schema_hash(name, Kind::Opaque, &[]);
        self.by_type.insert(tid, idx);
        self.by_name.insert(name.to_string(), idx);
        self.info.push(StoreInfo {
            name: name.to_string(),
            namespace,
            short_name,
            kind: Kind::Opaque,
            doc: "opaque state persisted via plugin save/load callbacks",
            fields: &[],
            schema_hash,
            ranged: false,
        });
        self.stores
            .push(RefCell::new(Box::new(Opaque { value, save, load })));
        Ok(idx)
    }

    /// Metadata for every registered store, in registration order.
    #[inline]
    pub fn info(&self) -> &[StoreInfo] {
        &self.info
    }

    /// Store index by Rust [`TypeId`].
    #[inline]
    pub fn index_of(&self, t: TypeId) -> Option<usize> {
        self.by_type.get(&t).copied()
    }

    /// Store index by canonical name (`"health"` or `"combat::health"`).
    #[inline]
    pub fn index_by_name(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    fn require_store<T: 'static>(&self, expected: Kind) -> Result<usize, Error> {
        let Some(idx) = self.index_of(TypeId::of::<T>()) else {
            return Err(Error::access(format!(
                "type `{}` is not registered in this world",
                std::any::type_name::<T>()
            )));
        };
        let actual = self.info[idx].kind;
        if actual != expected {
            return Err(Error::access(format!(
                "`{}` is registered as a {}, not a {}",
                self.info[idx].name,
                actual.name(),
                expected.name()
            )));
        }
        Ok(idx)
    }

    /// Fallibly borrows component column `T`.
    pub fn try_column<T: Reflect>(&self) -> Result<Ref<'_, Column<T>>, Error> {
        let idx = self.require_store::<T>(Kind::Component)?;
        let borrow = self.stores[idx].try_borrow().map_err(|_| {
            Error::access(format!(
                "component `{}` is already borrowed mutably",
                self.info[idx].name
            ))
        })?;
        Ok(Ref::map(borrow, |s| {
            s.as_any()
                .downcast_ref::<Column<T>>()
                .expect("store kind matches Column<T>")
        }))
    }

    /// Fallibly borrows component column `T` mutably.
    pub fn try_column_mut<T: Reflect>(&self) -> Result<RefMut<'_, Column<T>>, Error> {
        let idx = self.require_store::<T>(Kind::Component)?;
        let borrow = self.stores[idx].try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "component `{}` is already borrowed",
                self.info[idx].name
            ))
        })?;
        Ok(RefMut::map(borrow, |s| {
            s.as_any_mut()
                .downcast_mut::<Column<T>>()
                .expect("store kind matches Column<T>")
        }))
    }

    /// Borrows component column `T` (panics if unregistered or mutably borrowed).
    pub fn column<T: Reflect>(&self) -> Ref<'_, Column<T>> {
        self.try_column::<T>().expect("World::column")
    }

    /// Borrows component column `T` mutably (panics if unregistered or borrowed).
    pub fn column_mut<T: Reflect>(&self) -> RefMut<'_, Column<T>> {
        self.try_column_mut::<T>().expect("World::column_mut")
    }

    /// Fallibly borrows resource `T`.
    pub fn try_resource<T: Reflect>(&self) -> Result<Ref<'_, T>, Error> {
        let idx = self.require_store::<T>(Kind::Resource)?;
        let borrow = self.stores[idx].try_borrow().map_err(|_| {
            Error::access(format!(
                "resource `{}` is already borrowed mutably",
                self.info[idx].name
            ))
        })?;
        Ok(Ref::map(borrow, |s| {
            s.as_any()
                .downcast_ref::<T>()
                .expect("store kind matches resource T")
        }))
    }

    /// Fallibly borrows resource `T` mutably.
    pub fn try_resource_mut<T: Reflect>(&self) -> Result<RefMut<'_, T>, Error> {
        let idx = self.require_store::<T>(Kind::Resource)?;
        let borrow = self.stores[idx].try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "resource `{}` is already borrowed",
                self.info[idx].name
            ))
        })?;
        Ok(RefMut::map(borrow, |s| {
            s.as_any_mut()
                .downcast_mut::<T>()
                .expect("store kind matches resource T")
        }))
    }

    /// Borrows resource `T` (panics if unregistered or mutably borrowed).
    pub fn resource<T: Reflect>(&self) -> Ref<'_, T> {
        self.try_resource::<T>().expect("World::resource")
    }

    /// Borrows resource `T` mutably (panics if unregistered or borrowed).
    pub fn resource_mut<T: Reflect>(&self) -> RefMut<'_, T> {
        self.try_resource_mut::<T>().expect("World::resource_mut")
    }

    /// Fallibly borrows event store `Events<T>`.
    pub fn try_events<T: Reflect>(&self) -> Result<Ref<'_, Events<T>>, Error> {
        let idx = self.require_store::<T>(Kind::Event)?;
        let borrow = self.stores[idx].try_borrow().map_err(|_| {
            Error::access(format!(
                "event store `{}` is already borrowed mutably",
                self.info[idx].name
            ))
        })?;
        Ok(Ref::map(borrow, |s| {
            s.as_any()
                .downcast_ref::<Events<T>>()
                .expect("store kind matches Events<T>")
        }))
    }

    /// Fallibly borrows event store `Events<T>` mutably.
    pub fn try_events_mut<T: Reflect>(&self) -> Result<RefMut<'_, Events<T>>, Error> {
        let idx = self.require_store::<T>(Kind::Event)?;
        let borrow = self.stores[idx].try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "event store `{}` is already borrowed",
                self.info[idx].name
            ))
        })?;
        Ok(RefMut::map(borrow, |s| {
            s.as_any_mut()
                .downcast_mut::<Events<T>>()
                .expect("store kind matches Events<T>")
        }))
    }

    /// Borrows event store `Events<T>` (panics if unregistered or mutably borrowed).
    pub fn events<T: Reflect>(&self) -> Ref<'_, Events<T>> {
        self.try_events::<T>().expect("World::events")
    }

    /// Borrows event store `Events<T>` mutably (panics if unregistered or borrowed).
    pub fn events_mut<T: Reflect>(&self) -> RefMut<'_, Events<T>> {
        self.try_events_mut::<T>().expect("World::events_mut")
    }

    /// Fallibly borrows opaque store `T`.
    pub fn try_opaque<T: 'static>(&self) -> Result<Ref<'_, T>, Error> {
        let idx = self.require_store::<T>(Kind::Opaque)?;
        let borrow = self.stores[idx].try_borrow().map_err(|_| {
            Error::access(format!(
                "opaque store `{}` is already borrowed mutably",
                self.info[idx].name
            ))
        })?;
        Ok(Ref::map(borrow, |s| {
            s.as_any()
                .downcast_ref::<T>()
                .expect("store kind matches opaque T")
        }))
    }

    /// Fallibly borrows opaque store `T` mutably.
    pub fn try_opaque_mut<T: 'static>(&self) -> Result<RefMut<'_, T>, Error> {
        let idx = self.require_store::<T>(Kind::Opaque)?;
        let borrow = self.stores[idx].try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "opaque store `{}` is already borrowed",
                self.info[idx].name
            ))
        })?;
        Ok(RefMut::map(borrow, |s| {
            s.as_any_mut()
                .downcast_mut::<T>()
                .expect("store kind matches opaque T")
        }))
    }

    /// Borrows opaque store `T` (panics if unregistered or mutably borrowed).
    pub fn opaque<T: 'static>(&self) -> Ref<'_, T> {
        self.try_opaque::<T>().expect("World::opaque")
    }

    /// Borrows opaque store `T` mutably (panics if unregistered or borrowed).
    pub fn opaque_mut<T: 'static>(&self) -> RefMut<'_, T> {
        self.try_opaque_mut::<T>().expect("World::opaque_mut")
    }

    // -----------------------------------------------------------------------
    // Hash-invisible host observers
    // -----------------------------------------------------------------------

    /// Attaches a host-owned, hash-invisible diagnostic observer `T`, returning any previously
    /// attached observer of the same type.
    ///
    /// Observers are strictly excluded from [`World::hash_into`], [`World::try_put`],
    /// [`World::try_put_tail`], `Sim::diff`, and `Sim::describe`. `on_restore` is invoked
    /// atomically whenever world state is restored via `Sim::restore` or `World::from_bytes`.
    pub fn attach_observer<T: Send + 'static>(
        &mut self,
        observer: T,
        on_restore: fn(&mut T),
    ) -> Option<T> {
        let slot: Box<dyn ObserverSlot> = Box::new(TypedObserver {
            value: observer,
            on_restore,
        });
        self.observers
            .insert(TypeId::of::<T>(), RefCell::new(slot))
            .map(|prev| {
                *prev
                    .into_inner()
                    .into_any()
                    .downcast::<T>()
                    .expect("observer TypeId matches T")
            })
    }

    /// Detaches and returns the attached observer `T`, if present.
    pub fn detach_observer<T: 'static>(&mut self) -> Option<T> {
        self.observers.remove(&TypeId::of::<T>()).map(|prev| {
            *prev
                .into_inner()
                .into_any()
                .downcast::<T>()
                .expect("observer TypeId matches T")
        })
    }

    /// Returns `true` if a host observer of type `T` is currently attached.
    #[inline]
    #[must_use]
    pub fn has_observer<T: 'static>(&self) -> bool {
        self.observers.contains_key(&TypeId::of::<T>())
    }

    /// Fallibly borrows attached observer `T` read-only (`Ok(None)` if not attached).
    pub fn try_observer<T: 'static>(&self) -> Result<Option<Ref<'_, T>>, Error> {
        let Some(cell) = self.observers.get(&TypeId::of::<T>()) else {
            return Ok(None);
        };
        let borrow = cell.try_borrow().map_err(|_| {
            Error::access(format!(
                "observer `{}` is already borrowed mutably",
                std::any::type_name::<T>()
            ))
        })?;
        Ok(Some(Ref::map(borrow, |s| {
            s.as_any()
                .downcast_ref::<T>()
                .expect("observer TypeId matches T")
        })))
    }

    /// Borrows attached observer `T` read-only (`None` if not attached; panics if mutably borrowed).
    pub fn observer<T: 'static>(&self) -> Option<Ref<'_, T>> {
        self.try_observer::<T>().expect("World::observer")
    }

    /// Fallibly borrows attached observer `T` mutably (`Ok(None)` if not attached).
    pub fn try_observer_mut<T: 'static>(&self) -> Result<Option<RefMut<'_, T>>, Error> {
        let Some(cell) = self.observers.get(&TypeId::of::<T>()) else {
            return Ok(None);
        };
        let borrow = cell.try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "observer `{}` is already borrowed",
                std::any::type_name::<T>()
            ))
        })?;
        Ok(Some(RefMut::map(borrow, |s| {
            s.as_any_mut()
                .downcast_mut::<T>()
                .expect("observer TypeId matches T")
        })))
    }

    /// Borrows attached observer `T` mutably (`None` if not attached; panics if already borrowed).
    pub fn observer_mut<T: 'static>(&self) -> Option<RefMut<'_, T>> {
        self.try_observer_mut::<T>().expect("World::observer_mut")
    }

    pub(crate) fn observe_mut<T: 'static>(&self, f: impl FnOnce(&mut T)) -> Result<(), Error> {
        if self.observers.is_empty() {
            return Ok(());
        }
        let Some(cell) = self.observers.get(&TypeId::of::<T>()) else {
            return Ok(());
        };
        let mut borrow = cell.try_borrow_mut().map_err(|_| {
            Error::access(format!(
                "observer `{}` is already borrowed",
                std::any::type_name::<T>()
            ))
        })?;
        let typed = borrow
            .as_any_mut()
            .downcast_mut::<T>()
            .expect("observer TypeId matches T");
        f(typed);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Entity lifecycle & typed component helpers
    // -----------------------------------------------------------------------

    /// Allocates a new live [`Entity`].
    pub fn spawn(&mut self) -> Entity {
        self.entities.get_mut().alloc()
    }

    /// Attaches or replaces component `T` on `e` iff `e` is currently alive.
    ///
    /// Stale/dead entity handles are safely ignored so dead entities never
    /// orphan rows in component columns.
    pub fn insert<T: Reflect>(&mut self, e: Entity, value: T) {
        if self.entities.get_mut().is_alive(e) {
            self.column_mut::<T>().insert(e, value);
        }
    }

    /// Atomically inserts or patches component store `store` on live entity `e`
    /// from JSON object `v`. Leaves the store untouched on any validation error.
    pub fn insert_json(&mut self, e: Entity, store: usize, v: &Value) -> Result<(), Error> {
        if !self.entities.get_mut().is_alive(e) {
            return Err(Error::path(format!(
                "entity {} (generation {}) is not alive",
                e.index, e.generation
            )));
        }
        let s = self
            .stores
            .get_mut(store)
            .ok_or_else(|| Error::path(format!("store index {store} out of bounds")))?;
        s.get_mut().insert_json(e, v)
    }

    /// Validates JSON object `v` against component store `store` without mutating the [`World`].
    pub fn validate_component_json(&self, store: usize, v: &Value) -> Result<(), Error> {
        let info = self
            .info
            .get(store)
            .ok_or_else(|| Error::path(format!("store index {store} out of bounds")))?;
        if info.kind != Kind::Component {
            return Err(Error::path(format!(
                "store `{}` is a {:?}, not a Component",
                info.name, info.kind
            )));
        }
        let s = self.stores[store]
            .try_borrow()
            .map_err(|_| Error::access(format!("component `{}` is mutably borrowed", info.name)))?;
        s.validate_json(v)
    }

    /// Validates JSON object `v` against resource store `store` without mutating the [`World`].
    pub fn validate_resource_json(&self, store: usize, v: &Value) -> Result<(), Error> {
        let info = self
            .info
            .get(store)
            .ok_or_else(|| Error::path(format!("store index {store} out of bounds")))?;
        if info.kind != Kind::Resource {
            return Err(Error::path(format!(
                "store `{}` is a {:?}, not a Resource",
                info.name, info.kind
            )));
        }
        let s = self.stores[store]
            .try_borrow()
            .map_err(|_| Error::access(format!("resource `{}` is mutably borrowed", info.name)))?;
        s.validate_json(v)
    }

    /// Despawns `e` and removes all of its components in registration order.
    /// Returns `true` iff `e` was alive.
    pub fn despawn(&mut self, e: Entity) -> bool {
        if !self.entities.get_mut().free(e) {
            return false;
        }
        for s in &mut self.stores {
            s.get_mut().remove(e);
        }
        true
    }

    /// Returns `true` iff `e` is currently alive.
    #[inline]
    pub fn is_alive(&self, e: Entity) -> bool {
        self.entities.borrow().is_alive(e)
    }

    /// Number of currently live entities (O(1)).
    #[inline]
    pub fn live_entities(&self) -> usize {
        self.entities.borrow().live()
    }

    /// Returns all currently live entities ordered by entity index.
    pub fn alive(&self) -> Vec<Entity> {
        let ents = self.entities.borrow();
        (0..ents.len() as u32).filter_map(|i| ents.at(i)).collect()
    }

    /// Fallibly checks whether component store `store` currently holds `e` (O(1)).
    pub fn try_has(&self, store: usize, e: Entity) -> Result<bool, Error> {
        let Some(s) = self.stores.get(store) else {
            return Ok(false);
        };
        let guard = s.try_borrow().map_err(|_| {
            Error::access(format!(
                "store `{}` is already borrowed mutably",
                self.info[store].name
            ))
        })?;
        Ok(guard.contains_entity(e))
    }

    /// Returns `true` iff component store `store` currently holds `e` (O(1)).
    ///
    /// # Panics
    /// Panics if `store` is currently mutably borrowed; use [`Self::try_has`]
    /// when calling while store borrows may be live.
    pub fn has(&self, store: usize, e: Entity) -> bool {
        self.try_has(store, e).expect("World::has")
    }

    /// Fallibly returns the entities currently in store `store` in dense iteration order.
    pub fn try_entities_of(&self, store: usize) -> Result<Vec<Entity>, Error> {
        let Some(s) = self.stores.get(store) else {
            return Ok(Vec::new());
        };
        let guard = s.try_borrow().map_err(|_| {
            Error::access(format!(
                "store `{}` is already borrowed mutably",
                self.info[store].name
            ))
        })?;
        Ok(guard.entities().to_vec())
    }

    /// Returns the entities currently in store `store` in dense iteration order.
    ///
    /// # Panics
    /// Panics if `store` is currently mutably borrowed; use [`Self::try_entities_of`]
    /// when calling while store borrows may be live.
    pub fn entities_of(&self, store: usize) -> Vec<Entity> {
        self.try_entities_of(store).expect("World::entities_of")
    }

    // -----------------------------------------------------------------------
    // Change stamps & event helpers
    // -----------------------------------------------------------------------

    /// Sets the write stamp for every component store (used between ticks).
    pub fn set_now_all(&mut self, run: u64) {
        for s in &mut self.stores {
            s.get_mut().set_now(run);
        }
    }

    /// Sets the write stamp for store `store` before a writing system executes.
    pub fn set_now(&mut self, store: usize, run: u64) {
        if let Some(s) = self.stores.get_mut(store) {
            s.get_mut().set_now(run);
        }
    }

    /// Advances every event store to `tick` at simulation time `now`.
    ///
    /// # Panics
    /// Panics if `tick` regresses below an event store's current floor or if
    /// `now` is not finite or outside `[0.0, MAX_EVENT_TIME_S]`.
    pub fn new_tick(&mut self, tick: u64, now: f64) {
        for s in &mut self.stores {
            s.get_mut().new_tick(tick, now);
        }
    }

    /// Next global cross-type event order number (presentation-only, unhashed).
    pub fn next_order(&self) -> u64 {
        let n = self.orders.get();
        self.orders.set(n.saturating_add(1));
        n
    }

    /// Sends one event of type `T` at `(tick, time)`, assigning the next global order.
    ///
    /// Validates that `time` is finite in `[0.0, MAX_EVENT_TIME_S]` and `tick`
    /// matches the event store's current tick floor (never regressing) **before**
    /// consuming a global order number.
    pub fn send_event<T: Reflect>(&self, tick: u64, time: f64, event: T) -> Result<(), Error> {
        if !time.is_finite() || !(0.0..=MAX_EVENT_TIME_S).contains(&time) {
            return Err(Error::determinism(format!(
                "event send time must be finite and in [0.0, {MAX_EVENT_TIME_S}], got {time}"
            )));
        }
        let idx = self.require_store::<T>(Kind::Event)?;
        let mut ev = self.try_events_mut::<T>()?;
        if tick != ev.floor() {
            return Err(Error::determinism(format!(
                "cannot send `{}` at tick {tick} when event store floor is {} (call `World::new_tick({tick}, now)` first)",
                self.info[idx].name,
                ev.floor()
            )));
        }
        if let Some(last_tick) = ev.last_tick()
            && tick < last_tick
        {
            return Err(Error::determinism(format!(
                "event tick {tick} regressed below previous event tick {last_tick}"
            )));
        }
        let order = self.next_order();
        ev.send(tick, time, order, event);
        Ok(())
    }

    /// Fallibly returns events of `store` sent during `tick` as JSON, in send order.
    pub fn try_events_sent(&self, store: usize, tick: u64) -> Result<Vec<Value>, Error> {
        let Some(s) = self.stores.get(store) else {
            return Ok(Vec::new());
        };
        let guard = s.try_borrow().map_err(|_| {
            Error::access(format!(
                "store `{}` is already borrowed mutably",
                self.info[store].name
            ))
        })?;
        Ok(guard.sent_at(tick))
    }

    /// Events of `store` sent during `tick` as JSON, in send order.
    ///
    /// # Panics
    /// Panics if `store` is currently mutably borrowed; use [`Self::try_events_sent`]
    /// when calling while store borrows may be live.
    pub fn events_sent(&self, store: usize, tick: u64) -> Vec<Value> {
        self.try_events_sent(store, tick)
            .expect("World::events_sent")
    }

    /// Creates a presentation [`EventCursor<T>`] starting `tail` back.
    pub fn event_cursor<T: Reflect>(
        &self,
        tail: Tail,
        tick: u64,
        elapsed: f64,
        tick_hz: u32,
        restores: u64,
    ) -> Result<EventCursor<T>, Error> {
        let mut ev = self.try_events_mut::<T>()?;
        Ok(ev.make_cursor(
            tail,
            tick,
            elapsed,
            tick_hz,
            restores,
            Arc::downgrade(&self.event_timeline),
        ))
    }

    /// Reads all events of `T` emitted since `cursor`'s last call.
    pub fn events_since<T: Reflect>(
        &self,
        cursor: &mut EventCursor<T>,
        elapsed: f64,
        tick_hz: u32,
        restores: u64,
    ) -> Result<Vec<Sent<T>>, Error> {
        let mut ev = self.try_events_mut::<T>()?;
        Ok(ev.drain_cursor(cursor, elapsed, tick_hz, restores, &self.event_timeline))
    }

    /// Consecutive cursor-churn count for event type `T`.
    ///
    /// Returns `Err(E-ACCESS)` if `T` is unregistered, registered as a non-event
    /// store, or currently borrowed mutably.
    pub fn cursor_churn<T: Reflect>(&self) -> Result<u32, Error> {
        Ok(self.try_events::<T>()?.churn_count())
    }

    // -----------------------------------------------------------------------
    // Validation scans (finiteness & ranges)
    // -----------------------------------------------------------------------

    /// Fallibly finds the first non-finite float in any registered store:
    /// `(store_name, Option<Entity>, field)`.
    pub fn try_non_finite(&self) -> Result<Option<NonFiniteHit<'_>>, Error> {
        for (s, i) in self.stores.iter().zip(&self.info) {
            let guard = s.try_borrow().map_err(|_| {
                Error::access(format!("store `{}` is already borrowed mutably", i.name))
            })?;
            if let Some((e, f)) = guard.non_finite() {
                return Ok(Some((i.name.as_str(), e, f)));
            }
        }
        Ok(None)
    }

    /// First non-finite float in any registered store: `(store_name, Option<Entity>, field)`.
    ///
    /// # Panics
    /// Panics if any store is currently mutably borrowed; use [`Self::try_non_finite`]
    /// when calling while store borrows may be live.
    pub fn non_finite(&self) -> Option<NonFiniteHit<'_>> {
        self.try_non_finite().expect("World::non_finite")
    }

    /// Fallibly finds the first field violating its declared range in any registered store.
    pub fn try_out_of_range(&self) -> Result<Option<OutOfRangeHit<'_>>, Error> {
        for (s, i) in self.stores.iter().zip(&self.info) {
            let guard = s.try_borrow().map_err(|_| {
                Error::access(format!("store `{}` is already borrowed mutably", i.name))
            })?;
            if let Some((e, why)) = guard.out_of_range() {
                return Ok(Some((i.name.as_str(), e, why)));
            }
        }
        Ok(None)
    }

    /// First field violating its declared range in any registered store.
    ///
    /// # Panics
    /// Panics if any store is currently mutably borrowed; use [`Self::try_out_of_range`]
    /// when calling while store borrows may be live.
    pub fn out_of_range(&self) -> Option<OutOfRangeHit<'_>> {
        self.try_out_of_range().expect("World::out_of_range")
    }

    /// Store `store`'s first value written at/after `run` violating its range.
    ///
    /// Returns `Ok(None)` if `store` is out of bounds, has no ranges, or all
    /// values written since `run` are in range; returns `Err(E-ACCESS)` if
    /// `store` is currently borrowed mutably.
    pub fn store_out_of_range(&self, store: usize, run: u64) -> Result<Option<String>, Error> {
        let Some(cell) = self.stores.get(store) else {
            return Ok(None);
        };
        let s = cell.try_borrow().map_err(|_| {
            Error::access(format!(
                "store `{}` is already borrowed mutably",
                self.info[store].name
            ))
        })?;
        if !self.info[store].ranged {
            return Ok(None);
        }
        Ok(s.out_of_range_in(run).map(|(e, why)| {
            format!(
                "{}{}.{why}",
                self.info[store].name,
                e.map_or(String::new(), |e| format!("[{}]", e.index))
            )
        }))
    }

    // -----------------------------------------------------------------------
    // Reflected path queries & mutations
    // -----------------------------------------------------------------------

    /// Parses `<store>[.<field>]` or `<store>[<index>|*][.<field>]`, supporting
    /// `::`-namespaced stores (e.g. `"combat::health[3].hp"`).
    pub fn parse<'p>(&self, path: &'p str) -> Result<(usize, Sel, Option<&'p str>), Error> {
        if path.is_empty() {
            return Err(Error::path("empty path"));
        }
        let (head, field) = match path.split_once('.') {
            Some((_, "")) => {
                return Err(Error::path(format!(
                    "{path}: trailing `.` with empty field name"
                )));
            }
            Some((h, f)) => (h, Some(f)),
            None => (path, None),
        };
        let (name, sel_str) = match head.split_once('[') {
            Some((n, rest)) => {
                let inner = rest.strip_suffix(']').ok_or_else(|| {
                    Error::path(format!("{path}: expected `name[index]` or `name[*]`"))
                })?;
                if inner.is_empty() {
                    return Err(Error::path(format!(
                        "{path}: empty `[]` selector (use `[index]` or `[*]`)"
                    )));
                }
                (n, Some(inner))
            }
            None => {
                if head.contains(']') {
                    return Err(Error::path(format!("{path}: unexpected `]` without `[`")));
                }
                (head, None)
            }
        };

        let i = self.index_by_name(name).ok_or_else(|| {
            let names: Vec<&str> = self.info.iter().map(|i| i.name.as_str()).collect();
            Error::path(format!(
                "{path}: no store `{name}` (registered: [{}])",
                names.join(", ")
            ))
        })?;
        let kind = self.info[i].kind;
        let sel = match (kind, sel_str) {
            (Kind::Component, Some("*")) => Sel::All,
            (Kind::Component, Some(ix)) => {
                let canonical_digits = !ix.is_empty()
                    && ix.bytes().all(|b| b.is_ascii_digit())
                    && (ix.len() == 1 || !ix.starts_with('0'));
                if !canonical_digits {
                    return Err(Error::path(format!(
                        "{path}: `{ix}` is not a canonical entity index (expected `0`, positive integer without `+`/leading zeros, or `*`)"
                    )));
                }
                let ix: u32 = ix.parse().map_err(|_| {
                    Error::path(format!("{path}: `{ix}` is not a valid entity index or `*`"))
                })?;
                let ents = self.entities.try_borrow().map_err(|_| {
                    Error::access(format!(
                        "{path}: entity table is currently borrowed mutably"
                    ))
                })?;
                let entity = ents
                    .at(ix)
                    .ok_or_else(|| Error::path(format!("{path}: no live entity at index {ix}")))?;
                Sel::One(entity)
            }
            (Kind::Component, None) => {
                return Err(Error::path(format!(
                    "{path}: `{name}` is a component (specify `{name}[0]` or `{name}[*]`)"
                )));
            }
            (_, None) => Sel::All,
            (_, Some(_)) => {
                return Err(Error::path(format!(
                    "{path}: `{name}` is a {}, not indexed by entity",
                    kind.name()
                )));
            }
        };
        Ok((i, sel, field))
    }

    /// Reads a value by path (`<resource>[.<field>]` or `<component>[<index>|*][.<field>]`).
    pub fn get(&self, path: &str) -> Result<Value, Error> {
        let (i, sel, field) = self.parse(path)?;
        self.stores[i]
            .try_borrow()
            .map_err(|_| Error::access(format!("{path}: store is currently borrowed mutably")))?
            .get(sel, field)
    }

    /// Returns the entity list aligned with a `<component>[*]...` path, or `None`
    /// for single-entity, resource, event, or opaque paths.
    pub fn path_entities(&self, path: &str) -> Result<Option<Vec<Entity>>, Error> {
        let (i, sel, _) = self.parse(path)?;
        Ok(match sel {
            Sel::All if self.info[i].kind == Kind::Component => Some(
                self.stores[i]
                    .try_borrow()
                    .map_err(|_| {
                        Error::access(format!("{path}: store is currently borrowed mutably"))
                    })?
                    .entities()
                    .to_vec(),
            ),
            _ => None,
        })
    }

    /// Mutates a resource or component path from JSON atomically, preserving `E-RANGE` vs `E-PATH`.
    pub fn set(&self, path: &str, v: &Value) -> Result<(), Error> {
        let (i, sel, field) = self.parse(path)?;
        self.stores[i]
            .try_borrow_mut()
            .map_err(|_| Error::access(format!("{path}: store is currently borrowed")))?
            .set(sel, field, v)
    }

    /// Emits a JSON summary of every registered store for agent CLI inspection.
    pub fn describe(&self) -> Value {
        Value::Array(self.info.iter().map(StoreInfo::describe).collect())
    }

    // -----------------------------------------------------------------------
    // Streaming canonical hashing & per-store diagnostics
    // -----------------------------------------------------------------------

    /// Fallibly streams a canonical hash of the entire deterministic world state
    /// into `h` (entities + all stores in registration order, excluding
    /// presentation event tails and cursor state).
    ///
    /// Acquires all store borrows up front (one guard `Vec` sized to the number
    /// of registered stores) so `h` is never partially written on `E-ACCESS`,
    /// with zero per-entity/per-row allocation for reflected stores; [`Kind::Opaque`]
    /// stores invoke their [`SaveFn`] callback. Use [`Self::hash_into`] for
    /// strictly zero-allocation hashing of reflected stores when no mutable
    /// borrows are active.
    pub fn try_hash_into(&self, h: &mut Fnv1a64) -> Result<(), Error> {
        let ents = self
            .entities
            .try_borrow()
            .map_err(|_| Error::access("entity table is currently borrowed mutably"))?;
        let mut guards = Vec::with_capacity(self.stores.len());
        for (s, info) in self.stores.iter().zip(&self.info) {
            let guard = s.try_borrow().map_err(|_| {
                Error::access(format!("store `{}` is already borrowed mutably", info.name))
            })?;
            guards.push(guard);
        }
        ents.hash_into(h);
        h.write_u64(self.stores.len() as u64);
        for (guard, info) in guards.iter().zip(&self.info) {
            h.write_str(&info.name);
            h.write_u8(info.kind.tag());
            guard.hash_into(h);
        }
        Ok(())
    }

    /// Streams a canonical hash of the entire deterministic world state into `h`.
    ///
    /// Hashing is zero-allocation for all reflected stores; [`Kind::Opaque`]
    /// stores invoke their [`SaveFn`] callback.
    ///
    /// # Panics
    /// Panics if any store is currently mutably borrowed; use [`Self::try_hash_into`]
    /// when calling while store borrows may be live.
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        self.entities.borrow().hash_into(h);
        h.write_u64(self.stores.len() as u64);
        for (s, info) in self.stores.iter().zip(&self.info) {
            h.write_str(&info.name);
            h.write_u8(info.kind.tag());
            s.borrow().hash_into(h);
        }
    }

    /// Fallibly computes the finalized 64-bit FNV-1a canonical hash of this world.
    pub fn try_canonical_hash(&self) -> Result<u64, Error> {
        let mut h = Fnv1a64::new();
        self.try_hash_into(&mut h)?;
        Ok(h.finish())
    }

    /// Finalized 64-bit FNV-1a canonical hash of this world's simulation state.
    ///
    /// # Panics
    /// Panics if any store is currently mutably borrowed; use
    /// [`Self::try_canonical_hash`] when calling while store borrows may be live.
    pub fn canonical_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        self.hash_into(&mut h);
        h.finish()
    }

    /// Canonical 64-bit hash of the entity allocator state alone (for diffs).
    pub fn entity_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        self.entities.borrow().hash_into(&mut h);
        h.finish()
    }

    /// Fallibly computes the canonical 64-bit hash of one store (`store` in registration order).
    pub fn try_store_hash(&self, store: usize) -> Result<Option<u64>, Error> {
        let Some(s) = self.stores.get(store) else {
            return Ok(None);
        };
        let guard = s.try_borrow().map_err(|_| {
            Error::access(format!(
                "store `{}` is already borrowed mutably",
                self.info[store].name
            ))
        })?;
        let mut h = Fnv1a64::new();
        guard.hash_into(&mut h);
        Ok(Some(h.finish()))
    }

    /// Canonical 64-bit hash of one store (`store` in registration order, for diffs).
    ///
    /// # Panics
    /// Panics if `store` is currently mutably borrowed; use [`Self::try_store_hash`]
    /// when calling while store borrows may be live.
    pub fn store_hash(&self, store: usize) -> Option<u64> {
        self.try_store_hash(store).expect("World::store_hash")
    }

    /// Fallibly returns the binary-encoded byte size of one store (for write-cost diagnostics).
    pub fn try_store_encoded_len(&self, store: usize) -> Result<Option<usize>, Error> {
        let Some(s) = self.stores.get(store) else {
            return Ok(None);
        };
        let guard = s.try_borrow().map_err(|_| {
            Error::access(format!(
                "store `{}` is already borrowed mutably",
                self.info[store].name
            ))
        })?;
        let mut buf = Vec::new();
        guard.put(&mut buf);
        Ok(Some(buf.len()))
    }

    /// Reflected JSON view of a single store for diff diagnostics.
    ///
    /// Returns `Ok(Value::Null)` if `store` is out of bounds; returns
    /// `Err(E-ACCESS)` if `store` is currently mutably borrowed.
    pub fn store_json(&self, store: usize) -> Result<Value, Error> {
        let Some(info) = self.info.get(store) else {
            return Ok(Value::Null);
        };
        match info.kind {
            Kind::Component => {
                let s = self.stores[store].try_borrow().map_err(|_| {
                    Error::access(format!(
                        "component `{}` is already borrowed mutably",
                        info.name
                    ))
                })?;
                let ents = s.entities();
                let vals = match s.get(Sel::All, None)? {
                    Value::Array(arr) => arr,
                    other => vec![other],
                };
                Ok(Value::Object(
                    ents.iter()
                        .zip(vals)
                        .map(|(e, v)| (format!("[{}]", e.index), v))
                        .collect(),
                ))
            }
            _ => self.get(&info.name),
        }
    }

    // -----------------------------------------------------------------------
    // Atomic binary snapshots (state + unhashed event presentation tails)
    // -----------------------------------------------------------------------

    /// Canonical 64-bit FNV-1a layout fingerprint of every registered store in
    /// registration order (store name, [`Kind`], and recursive reflected field
    /// schemas via [`StoreInfo::schema_hash`]).
    ///
    /// Independent of live entities, component values, doc comments, units, and
    /// `[lo..=hi]` ranges. Compare [`Self::layout_id`] before restoring
    /// standalone [`Self::to_bytes`] buffers across builds.
    ///
    /// Note: [`Kind::Opaque`] stores carry no reflected field list and
    /// contribute `(name, Kind::Opaque)`; opaque plugins remain responsible for
    /// validating their own internal binary codec version inside [`LoadFn`].
    pub fn schema_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("scrim-world-schema-1");
        h.write_u64(self.info.len() as u64);
        for info in &self.info {
            h.write_u64(info.schema_hash());
        }
        h.finish()
    }

    /// Lowercase 16-hex-digit layout fingerprint matching [`Self::schema_hash`].
    pub fn layout_id(&self) -> String {
        format!("{:016x}", self.schema_hash())
    }

    /// Fallibly encodes the deterministic world state (entities + every store
    /// with its embedded [`StoreInfo::schema_hash`]) to `out`.
    ///
    /// World snapshots are **same-layout only** (see [`Self::layout_id`]).
    pub fn try_put(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        let ents = self
            .entities
            .try_borrow()
            .map_err(|_| Error::access("entity table is currently borrowed mutably"))?;
        let mut guards = Vec::with_capacity(self.stores.len());
        for (s, info) in self.stores.iter().zip(&self.info) {
            let guard = s.try_borrow().map_err(|_| {
                Error::access(format!("store `{}` is already borrowed mutably", info.name))
            })?;
            guards.push(guard);
        }
        ents.put(out);
        let store_count =
            u32::try_from(self.stores.len()).expect("E-SNAPSHOT: store count exceeds u32::MAX");
        store_count.put(out);
        let mut scratch = Vec::new();
        for (guard, info) in guards.iter().zip(&self.info) {
            info.name.put(out);
            info.kind.tag().put(out);
            info.schema_hash().put(out);
            scratch.clear();
            guard.put(&mut scratch);
            (scratch.len() as u64).put(out);
            out.extend_from_slice(&scratch);
        }
        Ok(())
    }

    /// Encodes the deterministic world state (entities + every store) to `out`.
    ///
    /// # Panics
    /// Panics if any store is currently mutably borrowed; use [`Self::try_put`]
    /// when calling while store borrows may be live.
    pub fn put(&self, out: &mut Vec<u8>) {
        self.try_put(out).expect("World::put");
    }

    /// Fallibly encodes the entire deterministic world state into a standalone
    /// byte buffer (same-layout only; see [`Self::layout_id`]).
    pub fn try_to_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        self.try_put(&mut out)?;
        Ok(out)
    }

    /// Encodes the entire deterministic world state into a standalone byte
    /// buffer (same-layout only; see [`Self::layout_id`]).
    ///
    /// # Panics
    /// Panics if any store is currently mutably borrowed; use [`Self::try_to_bytes`]
    /// when calling while store borrows may be live.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes().expect("World::to_bytes")
    }

    pub(crate) fn decode_staged(
        &self,
        input: &mut &[u8],
        ctx: &mut DecodeCtx,
    ) -> Result<StagedWorld, Error> {
        let new_entities = Entities::take_with(input, ctx)?;
        let n = u32::take_with(input, ctx)? as usize;
        if n != self.stores.len() {
            return Err(Error::snapshot(format!(
                "snapshot has {n} stores, but this world has {} (snapshots restore only into a matching registration schema)",
                self.stores.len()
            )));
        }

        let mut staged: Vec<Box<dyn Store>> = Vec::with_capacity(n);
        for (s, info) in self.stores.iter().zip(&self.info) {
            let name = String::take_with(input, ctx)?;
            if name != info.name {
                return Err(Error::snapshot(format!(
                    "snapshot store `{name}` does not match expected `{}`",
                    info.name
                )));
            }
            let kind_tag = u8::take_with(input, ctx)?;
            if kind_tag != info.kind.tag() {
                return Err(Error::snapshot(format!(
                    "snapshot store `{name}` has kind tag {kind_tag}, expected {} ({})",
                    info.kind.tag(),
                    info.kind.name()
                )));
            }
            let snap_schema = u64::take_with(input, ctx)?;
            let expected_schema = info.schema_hash();
            if snap_schema != expected_schema {
                return Err(Error::snapshot(format!(
                    "store `{name}` schema mismatch (snapshot={snap_schema:016x}, world={expected_schema:016x}): store or nested reflected type layout changed (or buffer uses the legacy pre-v2 format without embedded schema hashes); compare Sim::layout_id() / World::layout_id() before restoring"
                )));
            }
            let len_u64 = u64::take_with(input, ctx)?;
            let len = usize::try_from(len_u64).map_err(|_| {
                Error::snapshot(format!("store `{name}` length {len_u64} exceeds usize"))
            })?;
            let mut bytes = take_bytes(input, len)?;
            let guard = s.try_borrow().map_err(|_| {
                Error::access(format!("store `{name}` is already borrowed mutably"))
            })?;
            let fresh = guard
                .decode_fresh(&mut bytes, &new_entities, ctx)
                .map_err(|e| e.with_prefix(&name))?;
            if !bytes.is_empty() {
                return Err(Error::snapshot(format!(
                    "store `{name}` had {} unexpected trailing bytes",
                    bytes.len()
                )));
            }
            staged.push(fresh);
        }
        Ok(StagedWorld {
            entities: new_entities,
            stores: staged,
        })
    }

    fn decode_tail_with_provider(
        &self,
        mut input: &[u8],
        ctx: &mut DecodeCtx,
        mut decode_store: impl FnMut(
            usize,
            &mut &[u8],
            u64,
            &mut DecodeCtx,
        ) -> Result<Box<dyn Store>, Error>,
    ) -> Result<DecodedTail, Error> {
        if input.is_empty() {
            return Err(Error::snapshot(
                "empty event tail buffer (expected non-empty bytes from World::put_tail)",
            ));
        }
        let new_orders = u64::take_with(&mut input, ctx)?;
        let n = u32::take_with(&mut input, ctx)? as usize;
        let expected_events = self
            .info
            .iter()
            .filter(|info| info.kind == Kind::Event)
            .count();
        if n != expected_events {
            return Err(Error::snapshot(format!(
                "event tail has {n} event stores, but this world has {expected_events}"
            )));
        }

        let mut decoded_tails: Vec<(usize, Box<dyn Store>)> = Vec::with_capacity(n);
        for (idx, info) in self.info.iter().enumerate() {
            if info.kind == Kind::Event {
                let name = String::take_with(&mut input, ctx)?;
                if name != info.name {
                    return Err(Error::snapshot(format!(
                        "event tail store `{name}` does not match expected `{}`",
                        info.name
                    )));
                }
                let snap_schema = u64::take_with(&mut input, ctx)?;
                let expected_schema = info.schema_hash();
                if snap_schema != expected_schema {
                    return Err(Error::snapshot(format!(
                        "event tail store `{name}` schema mismatch (snapshot={snap_schema:016x}, world={expected_schema:016x}): event or nested reflected type layout changed (or buffer uses the legacy pre-v2 format without embedded schema hashes); compare Sim::layout_id() / World::layout_id() before restoring"
                    )));
                }
                let len_u64 = u64::take_with(&mut input, ctx)?;
                let len = usize::try_from(len_u64).map_err(|_| {
                    Error::snapshot(format!(
                        "event tail `{}` length {len_u64} exceeds usize",
                        info.name
                    ))
                })?;
                let mut bytes = take_bytes(&mut input, len)?;
                let fresh = decode_store(idx, &mut bytes, new_orders, ctx)
                    .map_err(|e| e.with_prefix(&info.name))?;
                if !bytes.is_empty() {
                    return Err(Error::snapshot(format!(
                        "event tail `{}` had {} unexpected trailing bytes",
                        info.name,
                        bytes.len()
                    )));
                }
                decoded_tails.push((idx, fresh));
            }
        }
        if !input.is_empty() {
            return Err(Error::snapshot(format!(
                "world event tail had {} unexpected trailing bytes",
                input.len()
            )));
        }
        Ok((new_orders, decoded_tails))
    }

    /// Validates and decodes an unhashed presentation event tail against a
    /// freshly staged [`StagedWorld`], replacing its event stores in-place
    /// without mutating `self`. Returns the decoded global event `orders` counter.
    pub(crate) fn decode_tail_staged(
        &self,
        staged: &mut StagedWorld,
        input: &[u8],
        ctx: &mut DecodeCtx,
    ) -> Result<u64, Error> {
        let (new_orders, decoded_tails) =
            self.decode_tail_with_provider(input, ctx, |idx, bytes, orders, ctx| {
                staged.stores[idx].decode_tail_fresh(bytes, orders, ctx)
            })?;
        for (idx, fresh) in decoded_tails {
            staged.stores[idx] = fresh;
        }
        Ok(new_orders)
    }

    pub(crate) fn commit_staged(&mut self, staged: StagedWorld, orders: Option<u64>) {
        *self.entities.get_mut() = staged.entities;
        for (slot, fresh) in self.stores.iter_mut().zip(staged.stores) {
            *slot.get_mut() = fresh;
        }
        if let Some(new_orders) = orders {
            self.orders.set(new_orders);
        }
        // Rotate timeline identity so any existing `EventCursor` observes
        // `cursor.restored == true` even on standalone `World::from_bytes` restores.
        self.event_timeline = Arc::new(());
        // Atomically reset attached diagnostic observers so post-rollback samples never leak.
        for slot in self.observers.values_mut() {
            slot.get_mut().on_restore();
        }
    }

    /// Atomically decodes same-layout world state from `input` under `ctx`
    /// (see [`Self::layout_id`]).
    ///
    /// If any entity table, store header, schema fingerprint, payload, or
    /// budget check fails, `self` is left completely untouched.
    pub fn take_with(&mut self, input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<(), Error> {
        let staged = self.decode_staged(input, ctx)?;
        self.commit_staged(staged, None);
        Ok(())
    }

    /// Atomically restores same-layout deterministic world state from a
    /// standalone byte buffer (see [`Self::layout_id`]), rejecting schema
    /// mismatches and trailing bytes without mutating `self`.
    pub fn from_bytes_with_limits(
        &mut self,
        mut bytes: &[u8],
        limits: DecodeLimits,
    ) -> Result<(), Error> {
        let mut ctx = DecodeCtx::new(limits);
        let staged = self.decode_staged(&mut bytes, &mut ctx)?;
        if !bytes.is_empty() {
            return Err(Error::snapshot(format!(
                "world snapshot had {} unexpected trailing bytes",
                bytes.len()
            )));
        }
        self.commit_staged(staged, None);
        Ok(())
    }

    /// Atomically restores same-layout deterministic world state using default
    /// [`DecodeLimits`] (see [`Self::layout_id`]).
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.from_bytes_with_limits(bytes, DecodeLimits::default())
    }

    /// Fallibly encodes unhashed presentation event tails (empty when no cursor
    /// is alive), embedding each event store's [`StoreInfo::schema_hash`].
    pub fn try_put_tail(&self) -> Result<Vec<u8>, Error> {
        let mut guards = Vec::new();
        let mut any_tail = false;
        for (s, info) in self.stores.iter().zip(&self.info) {
            if info.kind == Kind::Event {
                let guard = s.try_borrow().map_err(|_| {
                    Error::access(format!(
                        "event store `{}` is already borrowed mutably",
                        info.name
                    ))
                })?;
                if guard.has_tail() {
                    any_tail = true;
                }
                guards.push((guard, info));
            }
        }
        let mut out = Vec::new();
        if !any_tail {
            return Ok(out);
        }
        self.orders.get().put(&mut out);
        let event_count =
            u32::try_from(guards.len()).expect("E-SNAPSHOT: event store count exceeds u32::MAX");
        event_count.put(&mut out);
        let mut scratch = Vec::new();
        for (guard, info) in guards {
            info.name.put(&mut out);
            info.schema_hash().put(&mut out);
            scratch.clear();
            guard.put_tail(&mut scratch);
            (scratch.len() as u64).put(&mut out);
            out.extend_from_slice(&scratch);
        }
        Ok(out)
    }

    /// Encodes unhashed presentation event tails (empty when no cursor is alive).
    ///
    /// # Panics
    /// Panics if any event store is currently mutably borrowed; use
    /// [`Self::try_put_tail`] when calling while store borrows may be live.
    pub fn put_tail(&self) -> Vec<u8> {
        self.try_put_tail().expect("World::put_tail")
    }

    /// Atomically restores unhashed presentation event tails under `ctx`.
    ///
    /// Expects a non-empty byte buffer previously produced by [`Self::put_tail`]
    /// for a matching event-store schema, applied onto a freshly restored
    /// simulation window (leaving `self` untouched on any error).
    pub fn take_tail_with(&mut self, input: &[u8], ctx: &mut DecodeCtx) -> Result<(), Error> {
        let (new_orders, staged) =
            self.decode_tail_with_provider(input, ctx, |idx, bytes, orders, ctx| {
                let guard = self.stores[idx].try_borrow().map_err(|_| {
                    Error::access(format!(
                        "event store `{}` is already borrowed mutably",
                        self.info[idx].name
                    ))
                })?;
                guard.decode_tail_fresh(bytes, orders, ctx)
            })?;
        self.orders.set(new_orders);
        for (idx, fresh) in staged {
            *self.stores[idx].get_mut() = fresh;
        }
        Ok(())
    }

    /// Reconstructs presentation send times and global order numbers for restored
    /// window events when a snapshot carries no tail.
    pub fn retime_events(&mut self, tick: u64, now: f64, dt: f64) {
        let mut order = self.orders.get();
        for s in &mut self.stores {
            s.get_mut().retime(tick, now, dt, &mut order);
        }
        self.orders.set(order);
    }
}

/// Decoded world state staged for atomic commit into a [`World`].
pub(crate) struct StagedWorld {
    entities: Entities,
    stores: Vec<Box<dyn Store>>,
}

impl StagedWorld {
    /// Rejects any event store whose decoded floor or event tick exceeds `sim_tick`
    /// (preventing a tick-regression panic on the next `Sim::step()`).
    pub(crate) fn validate_event_ticks(
        &self,
        sim_tick: u64,
        info: &[StoreInfo],
    ) -> Result<(), Error> {
        for (store, meta) in self.stores.iter().zip(info) {
            if let Some(max_t) = store.max_event_tick()
                && max_t > sim_tick
            {
                return Err(Error::snapshot(format!(
                    "event store `{}` has tick/floor {max_t} beyond snapshot tick {sim_tick}",
                    meta.name
                )));
            }
        }
        Ok(())
    }
}
