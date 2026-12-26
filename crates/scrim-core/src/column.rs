//! Sparse-set component columns ([`Column<T>`]), per-write change stamps via
//! [`Mut`], and deterministic O(1)-hint joins ([`join`], [`join_mut`],
//! [`join3`], [`join3_mut`]).
//!
//! Iteration always walks the dense array in deterministic insertion/swap-remove
//! order, independent of memory addresses or hash randomization. Change stamps
//! record the schedule run ID of the last mutation so "changed since this system
//! last ran" is identical regardless of thread scheduling.

use crate::world::Entity;

/// Sentinel stored in the sparse index when an entity does not have this component.
pub(crate) const ABSENT: u32 = u32::MAX;

/// Sparse-set storage for all components of one type `T`.
#[derive(Clone, Debug)]
pub struct Column<T> {
    dense: Vec<T>,
    entities: Vec<Entity>,
    changed: Vec<u64>,
    sparse: Vec<u32>,
    /// Run ID stamped onto subsequent writes (initialized to `1` so writes made
    /// before any tick are visible to systems whose `last_run` starts at `0`).
    pub(crate) now: u64,
}

impl<T> Default for Column<T> {
    fn default() -> Self {
        Self {
            dense: Vec::new(),
            entities: Vec::new(),
            changed: Vec::new(),
            sparse: Vec::new(),
            now: 1,
        }
    }
}

/// Mutable handle to a component that stamps the row's change ID upon [`std::ops::DerefMut`].
///
/// Simply obtaining a `Mut<'_, T>` and reading through [`std::ops::Deref`] does **not**
/// stamp the component as changed.
pub struct Mut<'a, T> {
    value: &'a mut T,
    stamp: &'a mut u64,
    now: u64,
}

impl<T> std::ops::Deref for Mut<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.value
    }
}

impl<T> std::ops::DerefMut for Mut<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        *self.stamp = self.now;
        self.value
    }
}

impl<T> Column<T> {
    /// Creates an empty column with initial write stamp `1`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored components in this column.
    #[inline]
    pub fn len(&self) -> usize {
        self.dense.len()
    }

    /// Returns `true` iff no entity currently holds this component.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dense.is_empty()
    }

    #[inline]
    fn slot(&self, e: Entity) -> Option<usize> {
        let s = *self.sparse.get(e.index as usize)?;
        (s != ABSENT && self.entities[s as usize] == e).then_some(s as usize)
    }

    /// Reads `e`'s component, if present (verifying full index + generation).
    #[inline]
    pub fn get(&self, e: Entity) -> Option<&T> {
        self.slot(e).map(|s| &self.dense[s])
    }

    /// Returns a [`Mut`] guard for `e`'s component (stamps only on `DerefMut`).
    #[inline]
    pub fn get_mut(&mut self, e: Entity) -> Option<Mut<'_, T>> {
        let now = self.now;
        let s = self.slot(e)?;
        Some(Mut {
            value: &mut self.dense[s],
            stamp: &mut self.changed[s],
            now,
        })
    }

    /// Returns `true` iff `e` (matching index and generation) is in this column.
    #[inline]
    pub fn contains(&self, e: Entity) -> bool {
        self.slot(e).is_some()
    }

    /// Inserts or replaces `e`'s component, stamping it with the current run ID.
    ///
    /// Note: the internal sparse array grows linearly with `e.index`; prefer
    /// [`crate::World::insert`] so entity indices come from [`crate::Entities`].
    ///
    /// # Panics
    /// Panics if `e.index == u32::MAX` (reserved internal sentinel), if a
    /// different generation already occupies `e.index` without having been
    /// removed, or if dense length exceeds `u32::MAX - 1`.
    pub fn insert(&mut self, e: Entity, value: T) {
        self.insert_with_stamp(e, value, self.now);
    }

    /// Pre-allocates exact capacity for `dense`/`entities`/`changed` during snapshot decode.
    pub(crate) fn reserve_rows_exact(&mut self, count: usize) {
        self.dense.reserve_exact(count);
        self.entities.reserve_exact(count);
        self.changed.reserve_exact(count);
    }

    /// Current capacity of the internal sparse index array.
    #[inline]
    pub(crate) fn sparse_capacity(&self) -> usize {
        self.sparse.capacity()
    }

    /// Reserves exact capacity up to `target_cap` slots in `sparse` without geometric over-allocation.
    pub(crate) fn reserve_sparse_exact_to(&mut self, target_cap: usize) {
        if target_cap > self.sparse.capacity() {
            self.sparse.reserve_exact(target_cap - self.sparse.len());
        }
    }

    /// Internal insertion with an explicit change stamp (used by snapshot restore).
    pub(crate) fn insert_with_stamp(&mut self, e: Entity, value: T, stamp: u64) {
        assert!(
            e.index != ABSENT,
            "Column::insert: entity index u32::MAX is reserved"
        );
        let idx = e.index as usize;
        if let Some(&s) = self.sparse.get(idx)
            && s != ABSENT
        {
            let slot = s as usize;
            assert_eq!(
                self.entities[slot], e,
                "Column::insert: stale or mismatched generation {:?} already occupies entity index {} (got {:?})",
                self.entities[slot], e.index, e
            );
            self.dense[slot] = value;
            self.changed[slot] = stamp;
            return;
        }
        assert!(
            self.dense.len() < ABSENT as usize,
            "Column::insert: column dense length exceeds u32::MAX - 1"
        );
        if self.sparse.len() <= idx {
            self.sparse.resize(idx + 1, ABSENT);
        }
        self.sparse[idx] = self.dense.len() as u32;
        self.dense.push(value);
        self.entities.push(e);
        self.changed.push(stamp);
    }

    /// Removes `e`'s component via deterministic swap-remove, returning the old value.
    pub fn remove(&mut self, e: Entity) -> Option<T> {
        let s = self.slot(e)?;
        self.sparse[e.index as usize] = ABSENT;
        let last = self.entities[self.entities.len() - 1];
        let value = self.dense.swap_remove(s);
        self.entities.swap_remove(s);
        self.changed.swap_remove(s);
        if last != e {
            self.sparse[last.index as usize] = s as u32;
        }
        Some(value)
    }

    /// Iterates `(Entity, &T)` in deterministic dense order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (Entity, &T)> {
        self.entities.iter().copied().zip(&self.dense)
    }

    /// Iterates `(Entity, Mut<'_, T>)` in deterministic dense order; only rows
    /// actually dereferenced mutably are stamped changed.
    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Entity, Mut<'_, T>)> {
        let now = self.now;
        self.entities
            .iter()
            .copied()
            .zip(self.dense.iter_mut().zip(self.changed.iter_mut()))
            .map(move |(e, (value, stamp))| (e, Mut { value, stamp, now }))
    }

    /// Returns `(entities, values)` in dense order, stamping **every** row as changed.
    #[inline]
    pub fn parts_mut(&mut self) -> (&[Entity], &mut [T]) {
        let now = self.now;
        self.changed.fill(now);
        (&self.entities, &mut self.dense)
    }

    /// Dense entity slice in iteration order.
    #[inline]
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    /// Dense component value slice in iteration order.
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.dense
    }

    /// Mutable dense value slice, stamping **every** row as changed.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        let now = self.now;
        self.changed.fill(now);
        &mut self.dense
    }

    /// Returns `true` iff `e`'s component was written after run ID `since`.
    #[inline]
    pub fn changed_since(&self, e: Entity, since: u64) -> bool {
        self.slot(e).is_some_and(|s| self.changed[s] > since)
    }

    /// Iterates rows written after run ID `since` in dense order.
    #[inline]
    pub fn iter_changed(&self, since: u64) -> impl Iterator<Item = (Entity, &T)> {
        self.iter()
            .zip(&self.changed)
            .filter(move |(_, c)| **c > since)
            .map(|(row, _)| row)
    }

    /// Per-row change stamps aligned 1-to-1 with [`Self::entities`] and [`Self::values`].
    #[inline]
    pub fn stamps(&self) -> &[u64] {
        &self.changed
    }

    /// Current write stamp (`now`) applied to mutations on this column.
    #[inline]
    pub fn write_stamp(&self) -> u64 {
        self.now
    }

    /// Sets the write stamp (`now`) for subsequent mutations on this column.
    #[inline]
    pub fn set_write_stamp(&mut self, run: u64) {
        self.now = run;
    }

    /// O(1) alignment hint for joins: when `len` and the first entity match `other`,
    /// advance the dense iterator in lockstep, verifying the **full** `Entity`
    /// (index + generation) on every consumed row and falling back to sparse
    /// lookup on any mismatch. Never scans ahead over unconsumed suffixes.
    fn join_lookup<'a>(
        &'a self,
        other: &[Entity],
    ) -> impl FnMut(Entity) -> Option<&'a T> + use<'a, T> {
        let mut aligned = self.len() == other.len() && self.entities.first() == other.first();
        let mut rows = self.iter();
        move |e| {
            if aligned {
                if let Some((id, x)) = rows.next()
                    && id == e
                {
                    return Some(x);
                }
                aligned = false;
            }
            self.get(e)
        }
    }
}

/// Iterates entities present in both `a` and `b`, in `b`'s dense order.
/// Setup is O(1) regardless of column lengths.
pub fn join<'c, A, B>(
    a: &'c Column<A>,
    b: &'c Column<B>,
) -> impl Iterator<Item = (Entity, &'c A, &'c B)> {
    let mut lookup_a = a.join_lookup(b.entities());
    b.iter()
        .filter_map(move |(e, y)| Some((e, lookup_a(e)?, y)))
}

/// Iterates entities present in `a`, `b`, and `c`, in `c`'s dense order.
/// Setup is O(1) regardless of column lengths.
pub fn join3<'c, A, B, C>(
    a: &'c Column<A>,
    b: &'c Column<B>,
    c: &'c Column<C>,
) -> impl Iterator<Item = (Entity, &'c A, &'c B, &'c C)> {
    let mut lookup_a = a.join_lookup(c.entities());
    let mut lookup_b = b.join_lookup(c.entities());
    c.iter()
        .filter_map(move |(e, z)| Some((e, lookup_a(e)?, lookup_b(e)?, z)))
}

/// Iterates entities present in both `a` and `b` with mutable [`Mut`] access to `b`,
/// in `b`'s dense order. Only dereferenced `b` rows are stamped changed.
pub fn join_mut<'c, A, B>(
    a: &'c Column<A>,
    b: &'c mut Column<B>,
) -> impl Iterator<Item = (Entity, &'c A, Mut<'c, B>)> {
    let mut lookup_a = a.join_lookup(b.entities());
    b.iter_mut()
        .filter_map(move |(e, y)| Some((e, lookup_a(e)?, y)))
}

/// Iterates entities present in `a`, `b`, and `c` with mutable [`Mut`] access to `c`,
/// in `c`'s dense order. Only dereferenced `c` rows are stamped changed.
pub fn join3_mut<'c, A, B, C>(
    a: &'c Column<A>,
    b: &'c Column<B>,
    c: &'c mut Column<C>,
) -> impl Iterator<Item = (Entity, &'c A, &'c B, Mut<'c, C>)> {
    let mut lookup_a = a.join_lookup(c.entities());
    let mut lookup_b = b.join_lookup(c.entities());
    c.iter_mut()
        .filter_map(move |(e, z)| Some((e, lookup_a(e)?, lookup_b(e)?, z)))
}
