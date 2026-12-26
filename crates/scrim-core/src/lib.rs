//! Scrim's headless deterministic simulation core.
//!
//! Built cleanly in milestones with `#![forbid(unsafe_code)]`, zero GPU or
//! platform dependencies, and zero mutable process/thread-local globals:
//! - **M2.1:** Prescriptive [`Error`] codes, zero-global [`reflect!`] and
//!   [`reflect_enum!`], typed [`Field`] codecs, bit-exact compile-time range
//!   checks, DoS-safe binary snapshot encoding, and zero-alloc canonical hashing.
//! - **M2.2 (present):** Sparse-set [`Column<T>`] + [`Mut`] change stamps +
//!   O(1)-hint joins ([`join`], [`join_mut`], [`join3`], [`join3_mut`]),
//!   windowed [`Events<T>`] + unhashed [`EventCursor<T>`], and namespaced
//!   [`World`] with atomic snapshots and zero-alloc streaming [`World::canonical_hash`].
//! - **M2.3–M2.4 (upcoming):** TOML schedule DAG, `App`/`Sim`/`Ctx`, snapshots,
//!   replay/diff, invariants, and `ddmin` shrinkable fuzzing.

#![forbid(unsafe_code)]

pub mod column;
mod const_bound;
pub mod error;
pub mod events;
pub mod fields;
pub mod reflect;
pub mod world;

pub use column::{Column, Mut, join, join_mut, join3, join3_mut};
pub use const_bound::{ParsedBound, parse_const_bound};
pub use error::Error;
pub use events::{
    EventCursor, Events, KEPT_MAX, MAX_EVENT_TIME_S, Sent, TAIL_FLOOR_S, TAIL_MAX_S, Tail,
};
pub use reflect::{
    DecodeCtx, DecodeLimits, Field, FieldInfo, MAX_JSON_DEPTH, MAX_SNAPSHOT_ALLOC_BYTES,
    MAX_SNAPSHOT_DEPTH, MAX_ZERO_BYTE_ITEMS, Num, Range, Reflect, dec_json_depth, has_range,
    parse_value, range_error, set_object, snake_case, take_bytes, unknown_field_error, walk_type,
};
pub use scrim_math;
pub use scrim_math::glam;
pub use serde_json::Value;
pub use world::{
    Entities, Entity, Kind, LoadFn, NonFiniteHit, OutOfRangeHit, SaveFn, Sel, StoreInfo, World,
    field_json,
};
