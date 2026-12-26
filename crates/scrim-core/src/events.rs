//! Deterministic event queues ([`Events<T>`]) and presentation-side cursors
//! ([`EventCursor<T>`], [`Tail`], [`Sent<T>`]).
//!
//! Each event store cleanly separates two concerns:
//! - **Simulation window** (the last two ticks: `floor.saturating_sub(tick) < 2`):
//!   the sole state readable by simulation systems, serialized into every
//!   snapshot and mixed into [`Events::hash_into`].
//! - **Presentation tail** (older events plus send times and cross-type world
//!   order numbers): kept strictly for live [`EventCursor`] readers, carried in
//!   an unhashed snapshot trailer so presentation fade windows never alter
//!   simulation hashes.

use crate::Error;
use crate::reflect::{DecodeCtx, Field, Reflect, snake_case};
use crate::world::{Entities, Entity, Sel, Store, field_of};
use scrim_math::dmath::{clamp_f64, max_f64};
use scrim_math::hash::Fnv1a64;
use serde_json::Value;
use std::any::Any;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::{Arc, Weak};

/// Maximum number of events of one type retained for presentation readers past
/// the two-tick simulation window.
pub const KEPT_MAX: usize = 1 << 16;

/// Maximum lookback tail duration (in simulation seconds) a cursor may request.
pub const TAIL_MAX_S: f64 = 120.0;

/// Minimum retention floor (in simulation seconds) kept for every live cursor
/// so multi-tick render frames never drop events.
pub const TAIL_FLOOR_S: f64 = 1.0;

/// Maximum accepted simulation timestamp (in seconds) for event send/tail metadata.
///
/// Bounding event timestamps to `[0.0, 1e15]` (~31.7 million years) prevents
/// `e.time + keep` arithmetic from overflowing to `+inf` and pinning forged
/// presentation tails in memory forever.
pub const MAX_EVENT_TIME_S: f64 = 1e15;

/// Cap upfront `VecDeque::with_capacity` during snapshot decoding (64 KiB).
const INITIAL_DEQUE_BYTES: usize = 64 * 1024;

#[inline]
fn initial_deque_cap<T>(requested: usize) -> usize {
    INITIAL_DEQUE_BYTES
        .checked_div(std::mem::size_of::<T>())
        .map_or(0, |cap| requested.min(cap))
}

#[derive(Clone, Debug)]
struct Entry<T> {
    tick: u64,
    /// Game time when sent (presentation-only, unhashed).
    time: f64,
    /// Cross-type event sequence number across the world (presentation-only, unhashed).
    order: u64,
    event: T,
}

/// Event store for one reflected event type `T`.
///
/// Events are stored in deterministic send order (by tick, schedule order, then
/// send call order).
#[derive(Clone, Debug)]
pub struct Events<T> {
    /// Entry `k` has sequence number `first() + k`.
    sent: VecDeque<Entry<T>>,
    /// Sequence number to be assigned to the next sent event.
    next: u64,
    /// Current tick floor from the most recent `new_tick`.
    floor: u64,
    /// Live cursors' requested tail durations (pruned on cursor creation/drain and `new_tick`).
    tails: Vec<(Weak<()>, f64)>,
    /// Tracks consecutive cursor re-creation across ticks (detects per-frame cursor churn).
    churn: (Weak<()>, u64, u32),
    /// Tick-count retention floor (`tick_hz`) so scaled game time still keeps >= 1s of ticks.
    floor_ticks: u64,
}

impl<T> Default for Events<T> {
    fn default() -> Self {
        Self {
            sent: VecDeque::new(),
            next: 0,
            floor: 0,
            tails: Vec::new(),
            churn: (Weak::new(), 0, 0),
            floor_ticks: 0,
        }
    }
}

impl<T: Clone> Events<T> {
    /// Current tick floor set by the most recent [`Self::new_tick`] (or restored window).
    #[inline]
    pub fn floor(&self) -> u64 {
        self.floor
    }

    /// Tick of the most recently sent event, if any.
    #[inline]
    pub(crate) fn last_tick(&self) -> Option<u64> {
        self.sent.back().map(|e| e.tick)
    }

    /// Advances the event store to `tick` at simulation time `now`, pruning dead
    /// cursor tokens and evicting events outside both the 2-tick simulation
    /// window and all live presentation cursor tails.
    ///
    /// # Panics
    /// Panics if `tick < self.floor()` or if `now` is not finite or lies outside
    /// `[0.0, MAX_EVENT_TIME_S]`.
    pub fn new_tick(&mut self, tick: u64, now: f64) {
        assert!(
            tick >= self.floor,
            "Events::new_tick: tick {tick} regressed below current floor {}",
            self.floor
        );
        assert!(
            now.is_finite() && (0.0..=MAX_EVENT_TIME_S).contains(&now),
            "Events::new_tick: simulation time must be finite and in [0.0, {MAX_EVENT_TIME_S}], got {now}"
        );
        self.floor = tick;
        self.tails.retain(|t| t.0.strong_count() > 0);
        if self.tails.is_empty() {
            self.floor_ticks = 0;
        }
        let keep = self.keep_s();
        while let Some(e) = self.sent.front() {
            let wanted = keep > 0.0
                && (e.time + keep >= now || e.tick.saturating_add(self.floor_ticks) >= tick)
                && self.sent.len() <= KEPT_MAX;
            if self.in_window(e) || wanted {
                break;
            }
            self.sent.pop_front();
        }
    }

    /// Appends an event sent during `tick` at simulation time `time` with world `order`.
    ///
    /// # Panics
    /// Panics if:
    /// - `time` is not finite or outside `[0.0, MAX_EVENT_TIME_S]`,
    /// - `tick != self.floor()` (call [`Self::new_tick`] before advancing to a new tick),
    /// - `tick` regresses below the previous event's tick, or
    /// - the `u64` event sequence counter overflows.
    ///
    /// Prefer [`crate::World::send_event`], which validates these invariants and
    /// returns `Err(Error::determinism(...))` without panicking.
    pub fn send(&mut self, tick: u64, time: f64, order: u64, event: T) {
        assert!(
            time.is_finite() && (0.0..=MAX_EVENT_TIME_S).contains(&time),
            "Events::send: time must be finite and in [0.0, {MAX_EVENT_TIME_S}], got {time}"
        );
        assert_eq!(
            tick, self.floor,
            "Events::send: event tick {tick} does not match current tick floor {} (call `new_tick` first)",
            self.floor
        );
        if let Some(last) = self.sent.back() {
            assert!(
                tick >= last.tick,
                "Events::send: event tick {tick} regressed below previous tick {}",
                last.tick
            );
        }
        self.sent.push_back(Entry {
            tick,
            time,
            order,
            event,
        });
        self.next = self
            .next
            .checked_add(1)
            .expect("Events::send: u64 event sequence overflow");
    }

    /// Sequence number of the oldest currently retained event (or `next` when empty).
    #[inline]
    pub fn first(&self) -> u64 {
        self.next - (self.sent.len() as u64)
    }

    /// Next sequence number to be assigned.
    #[inline]
    pub fn next_seq(&self) -> u64 {
        self.next
    }

    /// Number of events currently in the two-tick simulation window.
    #[inline]
    pub fn window_len(&self) -> usize {
        self.sent.len() - self.tail_len()
    }

    /// Total retained events (simulation window plus presentation tail).
    #[inline]
    pub fn retained_len(&self) -> usize {
        self.sent.len()
    }

    /// Number of currently live presentation cursors registered on this store.
    #[inline]
    pub fn active_cursor_count(&self) -> usize {
        self.tails.iter().filter(|t| t.0.strong_count() > 0).count()
    }

    #[inline]
    fn in_window(&self, e: &Entry<T>) -> bool {
        self.floor.saturating_sub(e.tick) < 2
    }

    /// Count of oldest events past the two-tick simulation window (presentation tail).
    fn tail_len(&self) -> usize {
        self.sent.iter().take_while(|e| !self.in_window(e)).count()
    }

    /// Sequence number of the first event in the latest contiguous suffix sent
    /// during `tick` (intended for querying the current/latest tick; returns
    /// `next_seq()` if the most recent event was not sent during `tick`).
    pub fn tick_start(&self, tick: u64) -> u64 {
        self.next
            - self
                .sent
                .iter()
                .rev()
                .take_while(|e| e.tick == tick)
                .count() as u64
    }

    /// Reads unread events still in the simulation window and advances `cursor`.
    pub fn read_from(&self, cursor: &mut u64) -> Vec<T> {
        let skip = usize::try_from(cursor.saturating_sub(self.first()))
            .unwrap_or(usize::MAX)
            .max(self.tail_len());
        *cursor = self.next;
        self.sent
            .iter()
            .skip(skip)
            .map(|e| e.event.clone())
            .collect()
    }

    /// Iterates events currently in the two-tick simulation window in send order.
    pub fn iter_window(&self) -> impl Iterator<Item = &T> {
        self.sent.iter().skip(self.tail_len()).map(|e| &e.event)
    }

    /// Longest tail duration (seconds) requested by any currently alive cursor.
    fn keep_s(&self) -> f64 {
        self.tails
            .iter()
            .filter(|t| t.0.strong_count() > 0)
            .map(|t| t.1)
            .fold(0.0, max_f64)
    }

    /// Registers a new presentation cursor, tracking cursor churn across ticks.
    pub(crate) fn make_cursor(
        &mut self,
        tail: Tail,
        tick: u64,
        elapsed: f64,
        tick_hz: u32,
        restores: u64,
        timeline: Weak<()>,
    ) -> EventCursor<T> {
        let secs = match tail {
            Tail::Now => 0.0,
            Tail::Seconds(s) if s.is_nan() => 0.0,
            Tail::Seconds(s) => clamp_f64(f64::from(s), 0.0, TAIL_MAX_S),
        };
        let token = Arc::new(());
        let before = self.churn.2;
        let count = match (
            self.churn.0.strong_count() == 0 && before > 0,
            tick > self.churn.1,
        ) {
            (true, true) => before.saturating_add(1),
            (true, false) => before,
            (false, _) => 1,
        };
        self.churn = (Arc::downgrade(&token), tick, count);
        self.tails.retain(|t| t.0.strong_count() > 0);
        self.floor_ticks = self.floor_ticks.max(u64::from(tick_hz));
        self.tails
            .push((Arc::downgrade(&token), max_f64(secs, TAIL_FLOOR_S)));

        let seq = match tail {
            Tail::Now => self.next,
            Tail::Seconds(_) => {
                self.first()
                    + self
                        .sent
                        .iter()
                        .take_while(|e| e.time + secs < elapsed)
                        .count() as u64
            }
        };

        EventCursor {
            seq,
            epoch: restores,
            timeline,
            token,
            tail: secs,
            lost: 0,
            restored: false,
            _t: PhantomData,
        }
    }

    /// Consecutive cursor-churn count for diagnostics/tests (0 or 1 in healthy views).
    #[inline]
    pub fn churn_count(&self) -> u32 {
        self.churn.2
    }

    /// Reads all events sent since `cursor`'s last call, handling timeline restores,
    /// cross-world cursor reuse, and dropped-event accounting.
    pub(crate) fn drain_cursor(
        &mut self,
        cursor: &mut EventCursor<T>,
        elapsed: f64,
        tick_hz: u32,
        restores: u64,
        world_timeline: &Arc<()>,
    ) -> Vec<Sent<T>> {
        // Prune dead cursor tokens and re-register this cursor if it came from
        // another world or survived a restore.
        self.tails.retain(|t| t.0.strong_count() > 0);
        if !self
            .tails
            .iter()
            .any(|t| t.0.as_ptr() == Arc::as_ptr(&cursor.token))
        {
            self.tails.push((
                Arc::downgrade(&cursor.token),
                max_f64(cursor.tail, TAIL_FLOOR_S),
            ));
        }
        self.floor_ticks = self.floor_ticks.max(u64::from(tick_hz));

        let same_world = cursor
            .timeline
            .upgrade()
            .is_some_and(|w| Arc::ptr_eq(&w, world_timeline));
        let first = self.first();
        cursor.restored = !same_world || cursor.epoch != restores || cursor.seq > self.next;
        if cursor.restored {
            cursor.seq = first
                + self
                    .sent
                    .iter()
                    .take_while(|e| e.time + cursor.tail < elapsed && !self.in_window(e))
                    .count() as u64;
            cursor.epoch = restores;
            cursor.timeline = Arc::downgrade(world_timeline);
        }

        if cursor.seq < first {
            cursor.lost = cursor.lost.saturating_add(first - cursor.seq);
            cursor.seq = first;
        }

        let skip = usize::try_from(cursor.seq - first).unwrap_or(usize::MAX);
        let out = self
            .sent
            .iter()
            .skip(skip)
            .map(|e| Sent {
                tick: e.tick,
                time: e.time,
                order: e.order,
                event: e.event.clone(),
            })
            .collect();
        cursor.seq = self.next;
        out
    }
}

impl<T: Reflect> Store for Events<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn put(&self, out: &mut Vec<u8>) {
        let skip = self.tail_len();
        let win_len = self.sent.len() - skip;
        self.next.put(out);
        let count = u32::try_from(win_len).expect("E-SNAPSHOT: event window exceeds u32::MAX");
        count.put(out);
        for (k, e) in self.sent.iter().enumerate().skip(skip) {
            (self.first() + (k as u64)).put(out);
            e.tick.put(out);
            e.event.put(out);
        }
    }

    fn decode_fresh(
        &self,
        input: &mut &[u8],
        _entities: &Entities,
        ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error> {
        let next = u64::take_with(input, ctx)?;
        let n = u32::take_with(input, ctx)? as usize;

        // Every encoded event starts with 16 bytes (seq: u64 + tick: u64) plus T::MIN_ENCODED_BYTES.
        let min_entry_bytes = 16usize.saturating_add(T::MIN_ENCODED_BYTES);
        let limit = input.len() / min_entry_bytes;
        if n > limit {
            return Err(Error::snapshot(format!(
                "event window of {n} `{}` items exceeds safe limit {limit} for {} remaining bytes",
                snake_case(T::type_name()),
                input.len()
            )));
        }

        let alloc_bytes = n
            .checked_mul(std::mem::size_of::<Entry<T>>())
            .ok_or_else(|| {
                Error::snapshot(format!(
                    "event window of {n} `{}` items overflows allocation budget",
                    snake_case(T::type_name())
                ))
            })?;
        ctx.charge_alloc(alloc_bytes)?;

        let mut sent = VecDeque::with_capacity(initial_deque_cap::<Entry<T>>(n));
        let mut first_tick = 0u64;
        let mut prev_tick = 0u64;
        for k in 0..n {
            let seq = u64::take_with(input, ctx)?;
            let remaining = (n - k) as u64;
            if seq.checked_add(remaining) != Some(next) {
                return Err(Error::snapshot(format!(
                    "event {k} of {n} has sequence {seq} with next={next} (damaged snapshot)"
                )));
            }
            let tick = u64::take_with(input, ctx)?;
            if k == 0 {
                first_tick = tick;
            } else if tick < prev_tick {
                return Err(Error::snapshot(format!(
                    "event {k} tick {tick} regressed below previous tick {prev_tick}"
                )));
            } else if tick.saturating_sub(first_tick) >= 2 {
                return Err(Error::snapshot(format!(
                    "event {k} tick {tick} exceeds 2-tick simulation window starting at tick {first_tick}"
                )));
            }
            prev_tick = tick;
            let event = T::take_with(input, ctx)?;
            sent.push_back(Entry {
                tick,
                time: 0.0,
                order: 0,
                event,
            });
        }

        // Preserve live cursor weak registrations across restores so existing
        // presentation cursors keep their retention floor after a restore.
        let fresh = Events::<T> {
            sent,
            next,
            floor: if n > 0 { prev_tick } else { 0 },
            tails: self
                .tails
                .iter()
                .filter(|t| t.0.strong_count() > 0)
                .cloned()
                .collect(),
            churn: self.churn.clone(),
            floor_ticks: self.floor_ticks,
        };
        Ok(Box::new(fresh))
    }

    fn hash_into(&self, h: &mut Fnv1a64) {
        // Hash strictly the deterministic simulation window (never presentation tails or cursors).
        let skip = self.tail_len();
        let win_len = self.sent.len() - skip;
        h.write_u64(self.next);
        h.write_u64(win_len as u64);
        let first = self.first();
        for (k, e) in self.sent.iter().enumerate().skip(skip) {
            h.write_u64(first + (k as u64));
            h.write_u64(e.tick);
            e.event.hash_into(h);
        }
    }

    fn get(&self, _: Sel, field: Option<&str>) -> Result<Value, Error> {
        self.sent
            .iter()
            .skip(self.tail_len())
            .map(|e| field_of(&e.event, field))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array)
    }

    fn set(&mut self, _: Sel, _: Option<&str>, _: &Value) -> Result<(), Error> {
        Err(Error::path(format!(
            "`{}` is an event store: events are sent by systems, not mutated by path",
            snake_case(T::type_name())
        )))
    }

    fn new_tick(&mut self, tick: u64, now: f64) {
        Events::new_tick(self, tick, now);
    }

    fn sent_at(&self, tick: u64) -> Vec<Value> {
        self.sent
            .iter()
            .filter(|e| e.tick == tick)
            .map(|e| Reflect::to_json(&e.event))
            .collect()
    }

    fn max_event_tick(&self) -> Option<u64> {
        Some(self.sent.iter().map(|e| e.tick).fold(self.floor, u64::max))
    }

    fn non_finite(&self) -> Option<(Option<Entity>, &'static str)> {
        self.sent
            .iter()
            .skip(self.tail_len())
            .find_map(|e| e.event.non_finite().map(|f| (None, f)))
    }

    fn ranged(&self) -> bool {
        T::has_ranges()
    }

    fn out_of_range(&self) -> Option<(Option<Entity>, String)> {
        self.sent
            .iter()
            .skip(self.tail_len())
            .find_map(|e| e.event.out_of_range().map(|why| (None, why)))
    }

    fn out_of_range_in(&self, _run: u64) -> Option<(Option<Entity>, String)> {
        self.sent
            .iter()
            .rev()
            .take_while(|e| e.tick >= self.floor)
            .find_map(|e| e.event.out_of_range().map(|why| (None, why)))
    }

    fn put_tail(&self, out: &mut Vec<u8>) {
        let old = self.tail_len();
        self.floor.put(out);
        let old_u32 = u32::try_from(old).expect("E-SNAPSHOT: event tail exceeds u32::MAX");
        old_u32.put(out);
        for e in self.sent.iter().take(old) {
            e.tick.put(out);
            e.event.put(out);
        }
        let total_u32 =
            u32::try_from(self.sent.len()).expect("E-SNAPSHOT: retained events exceed u32::MAX");
        total_u32.put(out);
        for e in &self.sent {
            e.time.put(out);
            e.order.put(out);
        }
    }

    fn decode_tail_fresh(
        &self,
        input: &mut &[u8],
        max_orders: u64,
        ctx: &mut DecodeCtx,
    ) -> Result<Box<dyn Store>, Error> {
        // Tail restoration is only valid onto a freshly restored simulation window
        // (zero pre-existing tail events); applying a tail twice or onto a world
        // that already holds presentation tail events could pull older events back
        // into the hashed simulation window.
        if self.tail_len() != 0 {
            return Err(Error::snapshot(
                "cannot apply event tail onto an event store that already contains tail events",
            ));
        }

        let floor = u64::take_with(input, ctx)?;
        // Verify that `floor` keeps EVERY existing simulation-window event inside
        // the 2-tick window (guaranteeing canonical hash invariance).
        for e in &self.sent {
            if e.tick > floor || floor.saturating_sub(e.tick) >= 2 {
                return Err(Error::snapshot(format!(
                    "event tail floor {floor} does not match restored simulation window event at tick {}",
                    e.tick
                )));
            }
        }

        let old = u32::take_with(input, ctx)? as usize;
        if old > KEPT_MAX {
            return Err(Error::snapshot(format!(
                "event tail of {old} items exceeds KEPT_MAX ({KEPT_MAX})"
            )));
        }
        let min_tail_bytes = 8usize.saturating_add(T::MIN_ENCODED_BYTES);
        let limit = input.len() / min_tail_bytes;
        if old > limit {
            return Err(Error::snapshot(format!(
                "event tail of {old} items exceeds safe limit {limit} for {} remaining bytes",
                input.len()
            )));
        }
        let alloc_bytes = old
            .checked_mul(std::mem::size_of::<Entry<T>>())
            .ok_or_else(|| Error::snapshot("event tail allocation overflow"))?;
        ctx.charge_alloc(alloc_bytes)?;

        let mut front = Vec::with_capacity(initial_deque_cap::<Entry<T>>(old));
        let mut prev_tick = 0u64;
        for k in 0..old {
            let tick = u64::take_with(input, ctx)?;
            if k > 0 && tick < prev_tick {
                return Err(Error::snapshot(format!(
                    "event tail tick {tick} regressed below previous tick {prev_tick}"
                )));
            }
            if floor.saturating_sub(tick) < 2 {
                return Err(Error::snapshot(format!(
                    "event tail entry {k} tick {tick} falls inside simulation window for floor {floor}"
                )));
            }
            prev_tick = tick;
            let event = T::take_with(input, ctx)?;
            front.push(Entry {
                tick,
                time: 0.0,
                order: 0,
                event,
            });
        }

        let total = u32::take_with(input, ctx)? as usize;
        let expected_total = old
            .checked_add(self.sent.len())
            .ok_or_else(|| Error::snapshot("event tail + window count overflow"))?;
        if total != expected_total {
            return Err(Error::snapshot(format!(
                "event tail metadata count {total} does not match tail+window ({expected_total})"
            )));
        }
        if (expected_total as u64) > self.next {
            return Err(Error::snapshot(format!(
                "event tail + window count ({expected_total}) exceeds sequence next={}",
                self.next
            )));
        }
        let meta_bytes = total
            .checked_mul(16)
            .ok_or_else(|| Error::snapshot("event tail metadata byte count overflow"))?;
        if input.len() < meta_bytes {
            return Err(Error::snapshot(format!(
                "event tail metadata truncated: needed {meta_bytes} bytes, only {} remaining",
                input.len()
            )));
        }
        ctx.charge_alloc(meta_bytes)?;

        let mut meta = Vec::with_capacity(initial_deque_cap::<(f64, u64)>(total));
        let mut prev_order = 0u64;
        for k in 0..total {
            let time = f64::take_with(input, ctx)?;
            if !time.is_finite() || !(0.0..=MAX_EVENT_TIME_S).contains(&time) {
                return Err(Error::snapshot(format!(
                    "event tail metadata entry {k} has invalid send time {time} (expected finite in [0.0, {MAX_EVENT_TIME_S}])"
                )));
            }
            let order = u64::take_with(input, ctx)?;
            if order >= max_orders {
                return Err(Error::snapshot(format!(
                    "event tail metadata entry {k} order {order} is out of bounds for world orders={max_orders}"
                )));
            }
            if k > 0 && order <= prev_order {
                return Err(Error::snapshot(format!(
                    "event tail metadata entry {k} order {order} is not strictly increasing (previous {prev_order})"
                )));
            }
            prev_order = order;
            meta.push((time, order));
        }

        let mut fresh = self.clone();
        for e in front.into_iter().rev() {
            fresh.sent.push_front(e);
        }
        for (e, (time, order)) in fresh.sent.iter_mut().zip(meta) {
            e.time = time;
            e.order = order;
        }
        fresh.floor = floor;
        Ok(Box::new(fresh))
    }

    fn retime(&mut self, tick: u64, now: f64, dt: f64, order: &mut u64) {
        let safe_now = if now.is_finite() {
            clamp_f64(now, 0.0, MAX_EVENT_TIME_S)
        } else {
            0.0
        };
        let safe_dt = if dt.is_finite() && dt >= 0.0 { dt } else { 0.0 };
        for e in &mut self.sent {
            let age = (tick.saturating_sub(e.tick) as f64) * safe_dt;
            let t = if age.is_finite() {
                max_f64(safe_now - age, 0.0)
            } else {
                0.0
            };
            e.time = clamp_f64(t, 0.0, MAX_EVENT_TIME_S);
            e.order = *order;
            *order = order.saturating_add(1);
        }
    }

    fn has_tail(&self) -> bool {
        self.tails.iter().any(|t| t.0.strong_count() > 0)
    }
}

/// Event delivered to a presentation reader via [`EventCursor`], annotated with
/// its simulation `tick`, simulation `time`, and global cross-type `order`.
#[derive(Clone, Debug, PartialEq)]
pub struct Sent<T> {
    pub tick: u64,
    pub time: f64,
    pub order: u64,
    pub event: T,
}

/// Retention lookback requested when creating an [`EventCursor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tail {
    /// Start at the current head (see only events emitted after cursor creation).
    Now,
    /// Replay events up to this many simulation seconds old (clamped to `[0, TAIL_MAX_S]`).
    Seconds(f32),
}

/// Stateful reader cursor for consuming events from presentation/view code without
/// affecting simulation hashes.
pub struct EventCursor<T> {
    seq: u64,
    epoch: u64,
    timeline: Weak<()>,
    token: Arc<()>,
    tail: f64,
    /// Cumulative count of events dropped before this cursor read them.
    pub lost: u64,
    /// `true` iff the most recent read detected a snapshot restore or different world timeline.
    pub restored: bool,
    _t: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for EventCursor<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventCursor")
            .field("next", &self.seq)
            .field("tail_s", &self.tail)
            .field("lost", &self.lost)
            .field("restored", &self.restored)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_and_drain_cursor_prune_dead_tokens_and_preserve_max_floor_ticks() {
        let mut ev: Events<u32> = Events::default();
        let timeline = Arc::new(());

        // Creating and dropping 500 cursors without calling `new_tick` must never grow `tails` unboundedly.
        for _ in 0..500 {
            let _ephemeral = ev.make_cursor(Tail::Now, 0, 0.0, 60, 0, Arc::downgrade(&timeline));
        }
        assert_eq!(ev.tails.len(), 1);
        assert_eq!(ev.active_cursor_count(), 0);

        // Higher `tick_hz` floor must not be clobbered by a lower-Hz cursor.
        let c_hi = ev.make_cursor(
            Tail::Seconds(5.0),
            0,
            0.0,
            120,
            0,
            Arc::downgrade(&timeline),
        );
        let mut c_lo = ev.make_cursor(Tail::Now, 0, 0.0, 30, 0, Arc::downgrade(&timeline));
        assert_eq!(ev.floor_ticks, 120);
        assert_eq!(ev.tails.len(), 2);
        assert_eq!(ev.active_cursor_count(), 2);

        let _ = ev.drain_cursor(&mut c_lo, 0.0, 30, 0, &timeline);
        assert_eq!(ev.floor_ticks, 120);

        // Tail::Seconds(+inf) clamps to TAIL_MAX_S rather than collapsing to 0.0.
        let c_inf = ev.make_cursor(
            Tail::Seconds(f32::INFINITY),
            0,
            0.0,
            60,
            0,
            Arc::downgrade(&timeline),
        );
        assert_eq!(c_inf.tail, TAIL_MAX_S);

        // Tail::Seconds(-inf) and NaN clamp to 0.0.
        let c_neg_inf = ev.make_cursor(
            Tail::Seconds(f32::NEG_INFINITY),
            0,
            0.0,
            60,
            0,
            Arc::downgrade(&timeline),
        );
        assert_eq!(c_neg_inf.tail, 0.0);

        drop((c_hi, c_lo, c_inf, c_neg_inf));
        ev.new_tick(1, 0.016);
        assert_eq!(ev.tails.len(), 0);
        assert_eq!(ev.floor_ticks, 0);
    }
}
