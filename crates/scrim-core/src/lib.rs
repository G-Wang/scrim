//! Scrim's headless deterministic simulation core.
//!
//! Built with `#![forbid(unsafe_code)]`, zero GPU or platform dependencies,
//! zero `HashMap`/`HashSet`, and zero mutable process/thread-local globals:
//! - **Reflection & Codecs:** Prescriptive [`Error`] codes, zero-global
//!   [`reflect!`] and [`reflect_enum!`], typed [`Field`] codecs, bit-exact
//!   compile-time range checks, DoS-safe binary snapshot encoding, and
//!   zero-alloc canonical hashing.
//! - **ECS & Events:** Sparse-set [`Column<T>`] + [`Mut`] change stamps +
//!   O(1)-hint joins ([`join`], [`join_mut`], [`join3`], [`join3_mut`]),
//!   windowed [`Events<T>`] + unhashed [`EventCursor<T>`], and namespaced
//!   [`World`] with atomic snapshots and streaming [`World::canonical_hash`].
//! - **Schedule & Runtime:** Declarative TOML schedule DAG ([`ScheduleFile`],
//!   [`Overrides`], [`resolve`]) with structural `.spawns()` conflict checks,
//!   [`App`]/[`Sim`]/[`Ctx`]/[`RngKey`], typed reflected [`Command`]s,
//!   game-seconds [`Time`]/[`Cooldown`]/`Ctx::every`, core transform hierarchy
//!   (`Transform` → `core::transforms` → `GlobalTransform`), presentation
//!   [`Tween`]/[`Tweens`], and TOML input [`Bindings`].
//! - **Verification & Fuzzing:** Single-pass atomic `Sim` snapshots & streaming
//!   [`Sim::hash`], structural [`WorldDiff`]/[`Sim::diff`]/[`Sim::section_hashes`],
//!   schema-checked [`InputRecord`]/[`Script`]/[`Sim::replay`], flight
//!   [`Recording`]/[`Channel`]/[`Detector`]/[`Expect`], built-in [`Invariant`]s
//!   (fail on 0 samples, game-seconds `no_stall`), and seeded [`monkey`] fuzzer
//!   with `ddmin` + binary-search hold shrinking.

#![forbid(unsafe_code)]

pub mod bindings;
pub mod column;
pub mod commands;
mod const_bound;
pub mod core_types;
pub mod ctx;
pub mod diff;
pub mod error;
pub mod events;
pub mod fields;
pub mod input_script;
pub mod invariants;
pub mod monkey;
pub mod perf;
pub mod record;
pub mod reflect;
pub mod scene;
pub mod schedule;
pub mod sim;
pub mod snapshot;
pub mod time;
pub mod tween;
pub mod world;

pub use bindings::{AxisBind, Bindings, Levels, Sink, names_input};
pub use column::{Column, Mut, join, join_mut, join3, join3_mut};
pub use commands::{Command, Received};
pub use const_bound::{ParsedBound, parse_const_bound};
pub use core_types::{
    AttachToBone, BoneOffset, GlobalTransform, Mesh, MeshKind, Name, Parent, Time, Transform,
};
pub use ctx::{Ctx, RngKey};
pub use diff::{WorldDiff, differing_sections, first_difference};
pub use error::Error;
pub use events::{
    EventCursor, Events, KEPT_MAX, MAX_EVENT_TIME_S, Sent, TAIL_FLOOR_S, TAIL_MAX_S, Tail,
};
pub use input_script::{InputEntry, InputRecord, Script};
pub use invariants::{Checking, Invariant, KINDS as INVARIANT_KINDS};
pub use perf::{
    AbComparison, AbOpts, AbVerdict, BudgetReport, MAX_AB_BLOCKS, MAX_BOOT_ITERS, MIN_AB_BLOCKS,
    MIN_BOOT_ITERS, PerfBudget, SampleStats, TimingLane, check_budget, compare_ab, compute_stats,
};
pub use record::{Channel, Detector, Expect, Expecting, MAX_CHANNEL_DEPTH, Recording, Watching};
pub use reflect::{
    DecodeCtx, DecodeLimits, Field, FieldInfo, MAX_JSON_DEPTH, MAX_SNAPSHOT_ALLOC_BYTES,
    MAX_SNAPSHOT_DEPTH, MAX_ZERO_BYTE_ITEMS, Num, Range, Reflect, SchemaHashFn, dec_json_depth,
    has_range, parse_value, range_error, set_object, snake_case, take_bytes, unknown_field_error,
    visit_type_once, walk_type,
};
pub use scene::{
    EntitySpec, MAX_CHILD_DEPTH, MAX_PREFAB_DEPTH, MAX_SCENE_DEPTH, MAX_SCENE_ENTITIES,
    MAX_SCENE_EXPANDED_BYTES, MAX_SCENE_FILE_BYTES, PrefabSpec, ResolvedEntity, ResolvedScene,
    SceneReport, SceneSpec, ValidatedScene, check_no_symlink_components, describe_scene_json,
    load_scene, load_scene_with, parse_scene_str, scene_err, spawn_scene,
    validate_relative_scene_path, validate_scene,
};
pub use schedule::{
    Access, Entry, MAX_SUBSTEPS, OrderEdge, Overrides, Resolved, ScheduleFile, SystemDecl,
    SystemFn, resolve,
};
pub use scrim_math;
pub use scrim_math::glam;
pub use serde_json::Value;
pub use sim::{
    App, Assertion, BIG_RESOURCE_BYTES, Config, InputEvent, Method, Plugin, Sim, WRITE_CHECK_MS,
    drive_at,
};
pub use time::{Cooldown, HAS_CLOCK, StopWatch};
pub use tween::{Blend, Tween, Tweens};
pub use world::{
    Entities, Entity, Kind, LoadFn, NonFiniteHit, OutOfRangeHit, SaveFn, Sel, StoreInfo, World,
    field_json,
};
