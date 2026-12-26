//! Scrim's headless deterministic simulation core.
//!
//! Built cleanly in milestones with `#![forbid(unsafe_code)]`, zero GPU or
//! platform dependencies, and zero mutable process/thread-local globals:
//! - **M2.1 (present):** Prescriptive [`Error`] codes, zero-global [`reflect!`]
//!   and [`reflect_enum!`], typed [`Field`] codecs (`glam`, `scrim-math`,
//!   arrays, DoS-safe `Vec<T>`, strict `Option<T>`), bit-exact compile-time
//!   range checks, depth- and budget-guarded binary snapshot encoding, and
//!   zero-alloc canonical streaming hashes.
//! - **M2.2–M2.4 (upcoming):** Sparse-set ECS (`Entities`, `Column`, `World`),
//!   TOML schedule DAG, `App`/`Sim`/`Ctx`, events, snapshots/replay/diff,
//!   invariants, and `ddmin` shrinkable fuzzing.

#![forbid(unsafe_code)]

mod const_bound;
pub mod error;
pub mod fields;
pub mod reflect;

pub use const_bound::{ParsedBound, parse_const_bound};
pub use error::Error;
pub use reflect::{
    DecodeCtx, DecodeLimits, Field, FieldInfo, MAX_JSON_DEPTH, MAX_SNAPSHOT_ALLOC_BYTES,
    MAX_SNAPSHOT_DEPTH, MAX_ZERO_BYTE_ITEMS, Num, Range, Reflect, dec_json_depth, has_range,
    parse_value, range_error, set_object, snake_case, take_bytes, unknown_field_error, walk_type,
};
pub use scrim_math;
pub use scrim_math::glam;
pub use serde_json::Value;
