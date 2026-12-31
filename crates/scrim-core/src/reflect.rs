//! Zero-global reflection, typed field codec, range validation, DoS-safe binary
//! snapshot encoding, and zero-allocation streaming canonical hashing.
//!
//! Every component, resource, and event in Scrim is a plain Rust struct declared
//! via [`crate::reflect!`] (a readable `macro_rules!`, no proc-macro compile tax). This
//! automatically generates:
//! - Machine-readable metadata ([`FieldInfo`]: name, type, recursive schema,
//!   enum variants, inline unit, exact and `f64` numeric range, doc comment).
//! - Depth-guarded JSON get/set by field name with strict float-overflow
//!   rejection, faithful `E-RANGE` vs `E-PATH` propagation through nested
//!   structs/collections, and all-or-nothing [`set_object`] updates.
//! - Little-endian binary `put`/`take_with` snapshot encoding guarded by
//!   [`DecodeLimits`] (nesting depth, cumulative allocation byte budget,
//!   [`Field::MIN_BYTES`], and cumulative zero-byte work budget).
//! - Zero-allocation streaming [`Field::hash_into`] / [`Reflect::hash_into`]
//!   using [`scrim_math::hash::Fnv1a64`] with canonical float bit normalization.
//! - Zero thread-local or process-global statics: recursive schema/range walks
//!   pass an explicit `&mut Vec<TypeId>` cycle stack.

use crate::Error;
use scrim_math::hash::Fnv1a64;
use serde_json::Value;
use std::any::TypeId;

/// Default maximum container/struct nesting depth during binary snapshot decoding.
pub const MAX_SNAPSHOT_DEPTH: usize = 128;

/// Default maximum container/struct nesting depth during JSON decoding
/// (guards programmatically constructed `serde_json::Value` trees).
pub const MAX_JSON_DEPTH: usize = 128;

/// Default cumulative decoded heap-byte budget per snapshot (`64 MiB`),
/// preventing memory amplification attacks such as `Vec<Option<LargeType>>`.
pub const MAX_SNAPSHOT_ALLOC_BYTES: usize = 64 * 1024 * 1024;

/// Default cumulative budget of zero-byte element decode steps (empty structs,
/// `[T; 0]`, nested ZST arrays/lists) per snapshot.
pub const MAX_ZERO_BYTE_ITEMS: usize = 1 << 20;

/// Resource limits enforced across an entire snapshot decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeLimits {
    pub max_depth: usize,
    pub max_alloc_bytes: usize,
    pub max_zero_byte_items: usize,
}

impl Default for DecodeLimits {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: MAX_SNAPSHOT_DEPTH,
            max_alloc_bytes: MAX_SNAPSHOT_ALLOC_BYTES,
            max_zero_byte_items: MAX_ZERO_BYTE_ITEMS,
        }
    }
}

/// Mutable resource budget threaded through [`Field::take_with`] and
/// [`Reflect::take_with`] to prevent stack overflows, OOM amplification,
/// and ZST CPU-spin attacks on untrusted binary snapshots.
#[derive(Clone, Copy, Debug)]
pub struct DecodeCtx {
    depth_left: usize,
    alloc_bytes_left: usize,
    zero_byte_left: usize,
    zst_precharged: bool,
}

impl Default for DecodeCtx {
    #[inline]
    fn default() -> Self {
        Self::new(DecodeLimits::default())
    }
}

impl DecodeCtx {
    /// Creates a new decode context with explicit limits.
    #[inline]
    pub const fn new(limits: DecodeLimits) -> Self {
        Self {
            depth_left: limits.max_depth,
            alloc_bytes_left: limits.max_alloc_bytes,
            zero_byte_left: limits.max_zero_byte_items,
            zst_precharged: false,
        }
    }

    /// Remaining decoded heap-allocation budget in bytes.
    #[inline]
    pub const fn alloc_bytes_left(&self) -> usize {
        self.alloc_bytes_left
    }

    /// Remaining zero-byte decode budget.
    #[inline]
    pub const fn zero_byte_left(&self) -> usize {
        self.zero_byte_left
    }

    /// Runs `f` one nesting level deeper, failing with `E-SNAPSHOT` if depth is exhausted.
    #[inline]
    pub fn with_depth<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
        if self.depth_left == 0 {
            return Err(Error::snapshot(
                "snapshot nesting depth exceeded safe limit",
            ));
        }
        self.depth_left -= 1;
        let res = f(self);
        self.depth_left += 1;
        res
    }

    /// Charges `bytes` against the cumulative decoded heap-allocation budget.
    #[inline]
    pub fn charge_alloc(&mut self, bytes: usize) -> Result<(), Error> {
        if bytes > self.alloc_bytes_left {
            return Err(Error::snapshot(format!(
                "snapshot decoded allocation of {bytes} bytes exceeds remaining budget ({} bytes)",
                self.alloc_bytes_left
            )));
        }
        self.alloc_bytes_left -= bytes;
        Ok(())
    }

    /// Charges `units` against the cumulative zero-byte item work budget.
    #[inline]
    pub fn charge_zero_byte(&mut self, units: usize) -> Result<(), Error> {
        if units > self.zero_byte_left {
            return Err(Error::snapshot(format!(
                "snapshot zero-byte decode work ({units} units) exceeds remaining budget ({} units)",
                self.zero_byte_left
            )));
        }
        self.zero_byte_left -= units;
        Ok(())
    }

    /// Charges `units` once at the outermost zero-byte subtree entry so nested
    /// zero-byte arrays/structs are neither double-charged nor left unbounded.
    #[inline]
    pub fn with_precharged_zero_byte<R>(
        &mut self,
        units: usize,
        f: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
        if self.zst_precharged {
            return f(self);
        }
        self.charge_zero_byte(units)?;
        self.zst_precharged = true;
        let res = f(self);
        self.zst_precharged = false;
        res
    }
}

/// Checks JSON nesting depth before entering a nested struct or container.
#[inline]
pub fn dec_json_depth(depth_left: usize) -> Result<usize, Error> {
    depth_left
        .checked_sub(1)
        .ok_or_else(|| Error::path("JSON nesting depth exceeded safe limit"))
}

/// Streaming cycle- and DAG-safe structural layout hasher function pointer used
/// by [`FieldInfo::hash_schema`] and [`Field::hash_schema_with`].
pub type SchemaHashFn = fn(&mut Fnv1a64, &mut std::collections::BTreeMap<TypeId, u64>);

/// Metadata for one field of a reflected struct (used by CLI introspection and schemas).
#[derive(Clone, Copy, Debug)]
pub struct FieldInfo {
    pub name: &'static str,
    /// Human/CLI type display name (`f32`, `Vec3`, `[u32; 4]`, `Option<i32>`, `enum Phase`).
    pub ty: fn() -> String,
    /// Structural layout string including nested struct fields (preserves uncollapsed tree
    /// expansion for `scrim-input-1` compatibility; may expand exponentially on diamond-DAG
    /// structs — prefer [`Self::describe_schema`] for introspection and [`Self::hash_schema`]
    /// for snapshot layout fingerprints).
    pub schema: fn() -> String,
    /// DAG-safe structural layout string for `describe()` introspection (expands each nested
    /// `reflect!` struct at most once so acyclic and cyclic diamond DAGs stay linear).
    pub describe_schema: fn() -> String,
    /// Streaming `O((V + E) log V)` cycle- and DAG-safe structural layout hasher
    /// (avoids exponential expansion on acyclic and cyclic diamond-DAG structs).
    pub hash_schema: SchemaHashFn,
    /// Variant names if the field is a `reflect_enum!`, else empty.
    pub variants: fn() -> &'static [&'static str],
    /// Subfield metadata if the field is (or wraps) a reflected struct, else empty.
    pub subfields: fn() -> &'static [FieldInfo],
    /// Inline physical unit declared as `["m"]`, or `""` when omitted.
    pub unit: &'static str,
    /// Inclusive numeric bounds as `(lo, hi)` (open ends as `±f64::INFINITY`), or `None`.
    pub range: Option<(f64, f64)>,
    /// Exact numeric range preserving full `i128` precision for 64-bit integer fields.
    pub exact_range: Option<Range>,
    /// Trimmed doc comment string.
    pub doc: &'static str,
}

/// Numeric value extracted during range validation.
///
/// - Integers use `i128` so 64-bit integer bounds compare with zero precision loss.
/// - `f32` and `f64` stay distinct so `f32` fields compare against `f32`-rounded bounds
///   (e.g. `pub ratio: f32 [0.7..=1.0] = 0.7` accepts `0.7_f32` even though `f64::from(0.7_f32) < 0.7_f64`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i128),
    F32(f32),
    F64(f64),
}

/// Declared inclusive range on a numeric field (`[lo..=hi]`, `[lo..]`, `[..=hi]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub has_lo: bool,
    pub has_hi: bool,
    pub lo: f64,
    pub hi: f64,
    pub int_lo: i128,
    pub int_hi: i128,
    pub lo_is_float: bool,
    pub hi_is_float: bool,
}

impl Range {
    #[inline]
    pub const fn inclusive(
        lo: f64,
        hi: f64,
        int_lo: i128,
        int_hi: i128,
        lo_is_float: bool,
        hi_is_float: bool,
    ) -> Self {
        Self {
            has_lo: true,
            has_hi: true,
            lo,
            hi,
            int_lo,
            int_hi,
            lo_is_float,
            hi_is_float,
        }
    }

    #[inline]
    pub const fn from_lo(lo: f64, int_lo: i128, lo_is_float: bool) -> Self {
        Self {
            has_lo: true,
            has_hi: false,
            lo,
            hi: f64::INFINITY,
            int_lo,
            int_hi: i128::MAX,
            lo_is_float,
            hi_is_float: false,
        }
    }

    #[inline]
    pub const fn to_hi(hi: f64, int_hi: i128, hi_is_float: bool) -> Self {
        Self {
            has_lo: false,
            has_hi: true,
            lo: f64::NEG_INFINITY,
            hi,
            int_lo: i128::MIN,
            int_hi,
            lo_is_float: false,
            hi_is_float,
        }
    }

    /// Converts this range into `(lo, hi)` with open ends as `±f64::INFINITY`.
    #[inline]
    pub const fn as_f64_pair(self) -> (f64, f64) {
        (self.lo, self.hi)
    }
}

/// Helper used by `reflect!` to test at compile time whether a field declared a range.
#[inline]
pub const fn has_range(r: Option<Range>) -> bool {
    r.is_some()
}

/// Value type usable as a field of a [`crate::reflect!`] struct.
pub trait Field: Sized + 'static {
    /// Minimum number of bytes consumed by [`Self::take_with`] for one valid value.
    ///
    /// Used by `Vec<T>::take_with` to reject malicious/corrupt list lengths before
    /// allocating. Defaults to `0` (bounded cumulatively by [`DecodeCtx`]).
    const MIN_BYTES: usize = 0;

    /// Minimum zero-byte decode steps required to construct one value when
    /// `MIN_BYTES == 0` (prevents nested ZST amplification like `Vec<[[[Tag; 32]; 32]; 32]>`).
    const ZERO_BYTE_UNITS: usize = 0;

    /// Whether this type contains numbers that a declared range may constrain.
    const NUMERIC: bool = false;

    /// Whether numeric values produced by [`Self::numbers`] are exact integers.
    const IS_INT: bool = false;

    /// Minimum and maximum values representable by this type (for compile-time range checks).
    const MIN: f64 = f64::NEG_INFINITY;
    const MAX: f64 = f64::INFINITY;
    const INT_MIN: i128 = i128::MIN;
    const INT_MAX: i128 = i128::MAX;

    /// Whether values of this type may contain nested reflected structs with their own ranges.
    const NESTED: bool = false;

    /// Short display type name (`"f32"`, `"Vec3"`, `"Vec<u32>"`, `"enum Phase"`).
    fn ty() -> String;

    /// Variant names for `reflect_enum!` types (empty otherwise).
    fn variants() -> &'static [&'static str] {
        &[]
    }

    /// Subfield metadata when this type is (or wraps via `[T; N]`, `Vec<T>`, or `Option<T>`)
    /// a reflected struct; empty otherwise.
    fn subfields() -> &'static [FieldInfo] {
        &[]
    }

    /// Structural schema string (recursively expands nested reflected structs while
    /// guarding self-referential cycles via `seen`).
    ///
    /// Preserves uncollapsed tree expansion for `scrim-input-1` `InputRecord`
    /// compatibility and therefore may expand exponentially on diamond-DAG nested
    /// structs; use [`Self::describe_schema`] for bounded human/CLI introspection
    /// and [`Self::hash_schema_with`] for linear snapshot schema fingerprinting.
    ///
    /// Manual [`Field`] implementations that override `schema_with` (because their
    /// binary layout carries more structure than [`Self::ty`]) MUST also override
    /// [`Self::hash_schema_with`] so snapshot schema fingerprints track layout edits,
    /// and generic container/wrapper implementations delegating to `T::schema_with(seen)`
    /// MUST also override [`Self::describe_schema_with`] to delegate to
    /// `T::describe_schema_with(seen)`.
    fn schema_with(_seen: &mut Vec<TypeId>) -> String {
        Self::ty()
    }

    /// Convenience wrapper for [`Self::schema_with`] with a fresh cycle stack.
    fn schema() -> String {
        let mut seen = Vec::new();
        Self::schema_with(&mut seen)
    }

    /// DAG-safe structural schema string for `describe()` introspection: expands
    /// each nested `reflect!` struct at most once per call (replacing subsequent
    /// diamond/cyclic references with the type name) so acyclic and cyclic diamond
    /// DAGs avoid exponential expansion.
    ///
    /// Manual container/wrapper [`Field`] implementations that override
    /// [`Self::schema_with`] to recurse into `T::schema_with(seen)` MUST also
    /// override `describe_schema_with` to recurse into `T::describe_schema_with(seen)`.
    fn describe_schema_with(seen: &mut Vec<TypeId>) -> String {
        Self::schema_with(seen)
    }

    /// Convenience wrapper for [`Self::describe_schema_with`] with a fresh visited list.
    fn describe_schema() -> String {
        let mut seen = Vec::new();
        Self::describe_schema_with(&mut seen)
    }

    /// Streams an `O((V + E) log V)` cycle- and DAG-safe structural layout hash into
    /// `h` using DFS pre-order discovery IDs in `visited` (never hashing or iterating
    /// `TypeId`).
    ///
    /// Distinct leading byte tags (`0` = primitive/custom leaf, `1` = first struct
    /// visit, `2` = revisited/cyclic struct discovery ID, `3` = enum, `4` = array,
    /// `5` = `Vec`, `6` = `Option`) keep the stream unambiguously prefix-free.
    /// Manual [`Field`] implementations that override [`Self::schema_with`] MUST
    /// also override `hash_schema_with` (and generic wrappers MUST also override
    /// [`Self::describe_schema_with`]).
    fn hash_schema_with(h: &mut Fnv1a64, _visited: &mut std::collections::BTreeMap<TypeId, u64>) {
        h.write_u8(0);
        h.write_str(&Self::ty());
    }

    /// Serializes this value to JSON.
    ///
    /// Note: `serde_json` represents non-finite floats (`NaN`, `±∞`) as `null`;
    /// use [`Self::finite`] rather than JSON inspection to detect non-finite state.
    fn to_json(&self) -> Value;

    /// Deserializes this value from JSON with an explicit recursion depth budget.
    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error>;

    /// Deserializes this value from JSON with [`MAX_JSON_DEPTH`], rejecting type
    /// mismatches, integer out-of-range values, `f32` overflow to infinity,
    /// excessive nesting, and nested field range violations.
    fn from_json(v: &Value) -> Result<Self, Error> {
        Self::from_json_with(v, MAX_JSON_DEPTH)
    }

    /// Appends a lossless little-endian binary encoding to `out`.
    fn put(&self, out: &mut Vec<u8>);

    /// Decodes a value from the front of `input` under `ctx`, advancing the slice.
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error>;

    /// Decodes a value from the front of `input` using default [`DecodeLimits`].
    fn take(input: &mut &[u8]) -> Result<Self, Error> {
        let mut ctx = DecodeCtx::default();
        Self::take_with(input, &mut ctx)
    }

    /// Streams a canonical, cross-architecture deterministic hash into `h`
    /// without heap allocation (`-0.0 -> +0.0`, canonical `NaN`).
    fn hash_into(&self, h: &mut Fnv1a64);

    /// Returns `true` iff no floating-point number anywhere in `self` is `NaN` or infinite.
    fn finite(&self) -> bool {
        true
    }

    /// Visits every numeric component inside `self` for range validation.
    fn numbers(&self, _each: &mut dyn FnMut(Num)) {}

    /// Returns `true` iff this type (or any reachable nested struct) declares a range.
    fn holds_ranges_with(_seen: &mut Vec<TypeId>) -> bool {
        false
    }

    /// Convenience wrapper for [`Self::holds_ranges_with`] with a fresh visited list.
    fn holds_ranges() -> bool {
        let mut seen = Vec::new();
        Self::holds_ranges_with(&mut seen)
    }

    /// Returns the first nested field violating its declared range, formatted as `"field: why"`.
    fn range_fault(&self) -> Option<String> {
        None
    }
}

/// Checks whether every number in `v` satisfies `range`.
///
/// Floats must be finite even for open-ended ranges (`[1.0..]` rejects `+∞` and `NaN`).
/// `f32` values compare against `f32`-rounded bounds so inclusive endpoints like
/// `[0.7..=1.0]` or `[0.0..=0.3]` accept `0.7_f32` and `0.3_f32`.
pub fn range_error<T: Field>(v: &T, range: Option<Range>) -> Option<String> {
    let r = range?;
    let mut bad = None;
    v.numbers(&mut |n| {
        if bad.is_some() {
            return;
        }
        let inside = match n {
            Num::Int(i) => (!r.has_lo || r.int_lo <= i) && (!r.has_hi || i <= r.int_hi),
            Num::F32(f) => {
                f.is_finite()
                    && (!r.has_lo || (r.lo as f32) <= f)
                    && (!r.has_hi || f <= (r.hi as f32))
            }
            Num::F64(f) => f.is_finite() && (!r.has_lo || r.lo <= f) && (!r.has_hi || f <= r.hi),
        };
        if !inside {
            bad = Some(n);
        }
    });

    bad.map(|n| {
        let value = match n {
            Num::Int(i) => i.to_string(),
            Num::F32(f) => format!("{f}"),
            Num::F64(f) => format!("{f}"),
        };
        let lo_str = if !r.has_lo {
            String::new()
        } else {
            match n {
                Num::Int(_) => r.int_lo.to_string(),
                Num::F32(_) => format!("{}", r.lo as f32),
                Num::F64(_) => format!("{}", r.lo),
            }
        };
        let hi_str = if !r.has_hi {
            String::new()
        } else {
            match n {
                Num::Int(_) => r.int_hi.to_string(),
                Num::F32(_) => format!("{}", r.hi as f32),
                Num::F64(_) => format!("{}", r.hi),
            }
        };
        let eq = if r.has_hi { "=" } else { "" };
        format!("{value} is outside {lo_str}..{eq}{hi_str}")
    })
}

/// Reflected struct contract (implemented automatically by [`crate::reflect!`]).
pub trait Reflect: Clone + Default + Send + Sync + 'static {
    /// Minimum number of bytes consumed by [`Self::take_with`] for one valid value.
    const MIN_ENCODED_BYTES: usize = 0;

    /// Rust struct identifier as written (e.g. `"FormationSlot"`).
    fn type_name() -> &'static str;

    /// Trimmed struct doc comment.
    fn doc() -> &'static str;

    /// Static field metadata slice in declaration order.
    fn fields() -> &'static [FieldInfo];

    /// Reads one field by name as JSON, or `None` if no such field exists.
    fn get(&self, field: &str) -> Option<Value>;

    /// Sets one field by name from JSON with an explicit JSON recursion depth budget.
    fn set_with_depth(&mut self, field: &str, v: &Value, depth_left: usize) -> Result<(), Error>;

    /// Sets one field by name from JSON, enforcing type, finiteness (`f32` overflow),
    /// nesting depth, and declared ranges. Leaves `self` unchanged on error.
    fn set(&mut self, field: &str, v: &Value) -> Result<(), Error> {
        self.set_with_depth(field, v, MAX_JSON_DEPTH)
    }

    /// Appends a lossless little-endian binary encoding of every field to `out`.
    fn put(&self, out: &mut Vec<u8>);

    /// Decodes a struct from `input` under `ctx` without enforcing external input ranges
    /// (snapshots store exact simulation state).
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error>;

    /// Decodes a struct from `input` using default [`DecodeLimits`].
    fn take(input: &mut &[u8]) -> Result<Self, Error> {
        let mut ctx = DecodeCtx::default();
        Self::take_with(input, &mut ctx)
    }

    /// Encodes `self` into a standalone little-endian byte buffer.
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put(&mut out);
        out
    }

    /// Decodes `self` from a standalone byte buffer under explicit [`DecodeLimits`],
    /// rejecting trailing bytes.
    fn from_bytes_with_limits(mut bytes: &[u8], limits: DecodeLimits) -> Result<Self, Error> {
        let mut ctx = DecodeCtx::new(limits);
        let value = Self::take_with(&mut bytes, &mut ctx)?;
        if !bytes.is_empty() {
            return Err(Error::snapshot(format!(
                "`{}` snapshot had {} unexpected trailing bytes",
                Self::type_name(),
                bytes.len()
            )));
        }
        Ok(value)
    }

    /// Decodes `self` from a standalone byte buffer using default [`DecodeLimits`],
    /// rejecting trailing bytes.
    fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Self::from_bytes_with_limits(bytes, DecodeLimits::default())
    }

    /// Streams canonical deterministic state hash into `h` with zero heap allocation.
    fn hash_into(&self, h: &mut Fnv1a64);

    /// Convenience helper returning the finalized 64-bit FNV-1a canonical hash of `self`.
    fn canonical_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        self.hash_into(&mut h);
        h.finish()
    }

    /// Returns the name of the first field containing a `NaN` or `±∞`, if any.
    fn non_finite(&self) -> Option<&'static str>;

    /// Returns the first field violating its declared range (including nested fields).
    fn out_of_range(&self) -> Option<String>;

    /// Returns `true` iff this struct (or any reachable nested struct) declares a range.
    fn has_ranges_with(seen: &mut Vec<TypeId>) -> bool;

    /// Convenience wrapper for [`Self::has_ranges_with`] with a fresh visited list.
    fn has_ranges() -> bool {
        let mut seen = Vec::new();
        Self::has_ranges_with(&mut seen)
    }

    /// Serializes every field into a deterministic JSON object (inserting fields
    /// in declaration order; `serde_json::Map` sorts keys unless `preserve_order` is enabled).
    fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        for f in Self::fields() {
            map.insert(f.name.to_string(), self.get(f.name).unwrap_or(Value::Null));
        }
        Value::Object(map)
    }
}

/// Applies a JSON object patch to `target` atomically (all-or-nothing):
/// if any field name is unknown, has the wrong type, overflows `f32`, or
/// violates its range, `target` is left completely untouched.
pub fn set_object<T: Reflect>(target: &mut T, v: &Value) -> Result<(), Error> {
    let obj = v.as_object().ok_or_else(|| {
        Error::path(format!(
            "expected a JSON object of `{}` fields, got {v}",
            T::type_name()
        ))
    })?;
    let mut next = target.clone();
    for (k, fv) in obj {
        let known = T::fields().iter().any(|f| f.name == k);
        next.set(k, fv)
            .map_err(|e| if known { e.with_prefix(k) } else { e })?;
    }
    *target = next;
    Ok(())
}

/// Formats an unknown-field error listing all valid fields of `T` so agents can self-correct.
#[doc(hidden)]
pub fn unknown_field_error<T: Reflect>(field: &str) -> Error {
    let valid: Vec<&str> = T::fields().iter().map(|f| f.name).collect();
    if valid.is_empty() {
        Error::path(format!(
            "`{}` has no fields (got `{field}`)",
            T::type_name()
        ))
    } else {
        Error::path(format!(
            "`{}` has no field `{field}` (valid fields: {})",
            T::type_name(),
            valid.join(", ")
        ))
    }
}

/// Converts `UpperCamelCase` (`FormationSlot`) into `snake_case` (`formation_slot`).
pub fn snake_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (i, c) in s.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// Parses a CLI `--set path=value` string as JSON if valid, otherwise as a JSON string.
pub fn parse_value(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_string()))
}

/// Takes exactly `n` bytes from the front of `input`, or returns an `E-SNAPSHOT` truncation error.
pub fn take_bytes<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    if input.len() < n {
        return Err(Error::snapshot(format!(
            "snapshot truncated: needed {n} bytes, only {} remaining",
            input.len()
        )));
    }
    let (head, tail) = input.split_at(n);
    *input = tail;
    Ok(head)
}

/// Helper used by `reflect!` to traverse self-referential types without thread-locals.
#[doc(hidden)]
pub fn walk_type<T: 'static, R>(
    seen: &mut Vec<TypeId>,
    on_cycle: impl FnOnce() -> R,
    visit: impl FnOnce(&mut Vec<TypeId>) -> R,
) -> R {
    let id = TypeId::of::<T>();
    if seen.contains(&id) {
        return on_cycle();
    }
    seen.push(id);
    let result = visit(seen);
    seen.pop();
    result
}

/// Non-popping DAG/cycle traversal helper used by `reflect!` for `has_ranges_with`
/// and `describe_schema_with` so diamond-DAG structs expand each type at most once.
#[doc(hidden)]
pub fn visit_type_once<T: 'static, R>(
    seen: &mut Vec<TypeId>,
    on_revisit: impl FnOnce() -> R,
    visit: impl FnOnce(&mut Vec<TypeId>) -> R,
) -> R {
    let id = TypeId::of::<T>();
    if seen.contains(&id) {
        return on_revisit();
    }
    seen.push(id);
    visit(seen)
}

// ---------------------------------------------------------------------------
// Primitive `Field` implementations
// ---------------------------------------------------------------------------

macro_rules! impl_int_field {
    ($($t:ty => $name:literal, $json:ident);* $(;)?) => {$(
        impl Field for $t {
            const MIN_BYTES: usize = std::mem::size_of::<$t>();
            const NUMERIC: bool = true;
            const IS_INT: bool = true;
            const MIN: f64 = <$t>::MIN as f64;
            const MAX: f64 = <$t>::MAX as f64;
            const INT_MIN: i128 = <$t>::MIN as i128;
            const INT_MAX: i128 = <$t>::MAX as i128;

            fn ty() -> String {
                $name.into()
            }
            fn to_json(&self) -> Value {
                serde_json::json!(*self)
            }
            fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
                let x = v
                    .$json()
                    .ok_or_else(|| Error::path(format!("expected a {} integer, got {v}", $name)))?;
                <$t>::try_from(x)
                    .map_err(|_| Error::path(format!("{x} is out of range for {}", $name)))
            }
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn take_with(input: &mut &[u8], _ctx: &mut DecodeCtx) -> Result<Self, Error> {
                let b = take_bytes(input, std::mem::size_of::<$t>())?;
                let mut arr = [0u8; std::mem::size_of::<$t>()];
                arr.copy_from_slice(b);
                Ok(<$t>::from_le_bytes(arr))
            }
            fn hash_into(&self, h: &mut Fnv1a64) {
                h.write_bytes(&self.to_le_bytes());
            }
            fn numbers(&self, each: &mut dyn FnMut(Num)) {
                each(Num::Int(i128::from(*self)));
            }
        }
    )*};
}

impl_int_field!(
    u8 => "u8", as_u64;
    u16 => "u16", as_u64;
    u32 => "u32", as_u64;
    u64 => "u64", as_u64;
    i8 => "i8", as_i64;
    i16 => "i16", as_i64;
    i32 => "i32", as_i64;
    i64 => "i64", as_i64;
);

impl Field for f32 {
    const MIN_BYTES: usize = 4;
    const NUMERIC: bool = true;
    const MIN: f64 = f32::MIN as f64;
    const MAX: f64 = f32::MAX as f64;

    fn ty() -> String {
        "f32".into()
    }
    fn to_json(&self) -> Value {
        serde_json::json!(f64::from(*self))
    }
    fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
        let raw = v
            .as_f64()
            .ok_or_else(|| Error::path(format!("expected a finite f32 number, got {v}")))?;
        let narrowed = raw as f32;
        if narrowed.is_finite() {
            Ok(narrowed)
        } else {
            Err(Error::path(format!(
                "{v} overflows f32 (must be within ±{})",
                f32::MAX
            )))
        }
    }
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        u32::take_with(input, ctx).map(f32::from_bits)
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f32(*self);
    }
    fn finite(&self) -> bool {
        self.is_finite()
    }
    fn numbers(&self, each: &mut dyn FnMut(Num)) {
        each(Num::F32(*self));
    }
}

impl Field for f64 {
    const MIN_BYTES: usize = 8;
    const NUMERIC: bool = true;
    const MIN: f64 = f64::MIN;
    const MAX: f64 = f64::MAX;

    fn ty() -> String {
        "f64".into()
    }
    fn to_json(&self) -> Value {
        serde_json::json!(*self)
    }
    fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
        let x = v
            .as_f64()
            .ok_or_else(|| Error::path(format!("expected a finite f64 number, got {v}")))?;
        if x.is_finite() {
            Ok(x)
        } else {
            Err(Error::path(format!("{v} is not a finite f64")))
        }
    }
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        u64::take_with(input, ctx).map(f64::from_bits)
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(*self);
    }
    fn finite(&self) -> bool {
        self.is_finite()
    }
    fn numbers(&self, each: &mut dyn FnMut(Num)) {
        each(Num::F64(*self));
    }
}

impl Field for bool {
    const MIN_BYTES: usize = 1;

    fn ty() -> String {
        "bool".into()
    }
    fn to_json(&self) -> Value {
        Value::Bool(*self)
    }
    fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
        v.as_bool()
            .ok_or_else(|| Error::path(format!("expected true or false, got {v}")))
    }
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        match u8::take_with(input, ctx)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(Error::snapshot(format!(
                "invalid bool tag {other} (expected 0 or 1)"
            ))),
        }
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_bool(*self);
    }
}

impl Field for String {
    const MIN_BYTES: usize = 4;

    fn ty() -> String {
        "string".into()
    }
    fn to_json(&self) -> Value {
        Value::String(self.clone())
    }
    fn from_json_with(v: &Value, _depth_left: usize) -> Result<Self, Error> {
        v.as_str()
            .map(String::from)
            .ok_or_else(|| Error::path(format!("expected a string, got {v}")))
    }
    fn put(&self, out: &mut Vec<u8>) {
        let len = u32::try_from(self.len()).expect("E-SNAPSHOT: String length exceeds u32::MAX");
        len.put(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        let n = u32::take_with(input, ctx)? as usize;
        let raw = take_bytes(input, n)?;
        ctx.charge_alloc(n)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|e| Error::snapshot(format!("invalid UTF-8 string: {e}")))
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_str(self);
    }
}

// ---------------------------------------------------------------------------
// `reflect!` declarative macro
// ---------------------------------------------------------------------------

/// Declares a reflected struct implementing `Clone`, `Debug`, `PartialEq`,
/// `Default`, [`Reflect`], and [`Field`].
///
/// Field syntax:
/// `pub name: Type ["unit"] [range] = default` (unit, range, and default are
/// each optional, in that order). Ranges support `[lo..=hi]`, `[lo..]`, and
/// `[..=hi]` with unsuffixed numeric literals (optional leading `-`).
///
/// # Examples
/// ```
/// use scrim_core::{Reflect, reflect};
///
/// reflect! {
///     /// A moving body's state.
///     pub struct Body {
///         /// Horizontal coordinate.
///         pub x: f32 ["m"] [-100.0..=100.0] = 0.0,
///         /// Team identifier.
///         pub team: u32 [0..=1],
///     }
/// }
///
/// let mut b = Body::default();
/// b.set("x", &serde_json::json!(12.5)).unwrap();
/// assert_eq!(b.get("x"), Some(serde_json::json!(12.5)));
/// assert_eq!(b.set("team", &serde_json::json!(2)).unwrap_err().code, "E-RANGE");
/// ```
///
/// Invalid declarations fail at compile time with prescriptive errors:
/// ```compile_fail
/// scrim_core::reflect! { pub struct BadOrder { pub x: f32 = 1.0 ["m"] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct RangeBeforeUnit { pub x: f32 [0.0..=1.0] ["m"] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct EmptyBrackets { pub x: f32 [] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NonStringUnitInt { pub x: f32 [42] = 1.0 } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NonStringUnitFloat { pub x: f32 [0.0] = 1.0 } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NonStringUnitBool { pub x: f32 [true] = 1.0 } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NonStringUnitChar { pub x: f32 ['m'] = 1.0 } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NonStringUnitBytes { pub x: f32 [b"m"] = 1.0 } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NonNumericRange { pub name: String [0..=9] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct ExclusiveEnd { pub x: f32 [0.0..1.0] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct SuffixedIntRange { pub n: u32 [0u32..=10u32] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct SuffixedFloatRange { pub x: f32 [0.0f32..=1.0f32] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct OutOfTypeBounds { pub n: u8 [0..=300] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct U32Overflow { pub n: u32 [0..=4_294_967_296] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct U64Overflow { pub n: u64 [0..=18_446_744_073_709_551_616] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct I64Underflow { pub n: i64 [-9_223_372_036_854_775_809..=0] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct NegativeUnsigned { pub n: u32 [-1..=10] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct EmptyRange { pub n: i32 [5..=1] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct FractionalIntRange { pub n: i32 [0.5..=2.5] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct FloatSyntaxOnInt { pub n: i32 [1.0..=2.0] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct FloatOutOfF32Hi { pub x: f32 [0.0..=1e100] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct FloatOutOfF32Lo { pub x: f32 [-1e100..=0.0] } }
/// ```
/// ```compile_fail
/// scrim_core::reflect! { pub struct FloatOutOfF64 { pub x: f64 [0.0..=1e400] } }
/// ```
#[macro_export]
macro_rules! reflect {
    ($(#[doc = $doc:literal])* $vis:vis struct $name:ident { $($body:tt)* }) => {
        $crate::__reflect_fields! { [$(#[doc = $doc])* $vis struct $name] [] $($body)* }
    };
}

/// Validates at compile time that an optional unit literal is strictly a `&str`.
#[doc(hidden)]
#[macro_export]
macro_rules! __unit_str {
    () => {
        ""
    };
    ($u:literal) => {{
        const U: &str = $u;
        U
    }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __reflect_fields {
    ([$($head:tt)*] [$($done:tt)*]) => {
        $crate::__reflect_struct! { $($head)* { $($done)* } }
    };
    // Reject empty `[]` explicitly.
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [] $($rest:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: field `", ::core::stringify!($f),
            "`: empty `[]` is invalid; omit brackets or write `[\"unit\"]` / `[lo..=hi]`"
        ));
    };
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$unit:literal] [] $($rest:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: field `", ::core::stringify!($f),
            "`: empty range `[]` is invalid; write `[lo..=hi]`, `[lo..]`, or `[..=hi]`"
        ));
    };
    // Helpful compile errors when unit or range is placed after `= default`.
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty = $d:literal [$($after:tt)+] $($rest:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: field `", ::core::stringify!($f),
            "`: unit/range must come before `= default` (write `",
            ::core::stringify!($f), ": ", ::core::stringify!($t), " [", ::core::stringify!($($after)+), "] = ", ::core::stringify!($d), "`)"
        ));
    };
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty = - $d:literal [$($after:tt)+] $($rest:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: field `", ::core::stringify!($f),
            "`: unit/range must come before `= default` (write `",
            ::core::stringify!($f), ": ", ::core::stringify!($t), " [", ::core::stringify!($($after)+), "] = -", ::core::stringify!($d), "`)"
        ));
    };
    // unit + range
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$unit:literal] [$($range:tt)+] $(= $default:expr)? $(, $($rest:tt)*)?) => {
        $crate::__reflect_fields! { [$($head)*] [$($done)* $(#[doc = $fdoc])* $fvis $f : $t [$unit] [$($range)+] $(= $default)?,] $($($rest)*)? }
    };
    // range before unit (reversed order) -> helpful compile error
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$($range:tt)+] [$unit:literal] $($rest:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: field `", ::core::stringify!($f),
            "`: unit must come before range (write `[", ::core::stringify!($unit), "] [", ::core::stringify!($($range)+), "]`)"
        ));
    };
    // two non-literal bracket groups -> helpful compile error
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$($first:tt)+] [$($second:tt)+] $($rest:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: field `", ::core::stringify!($f),
            "`: expected at most one `[\"unit\"]` followed by one `[lo..=hi]` range"
        ));
    };
    // unit only (non-string literals rejected at compile time by `__unit_str!`)
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$unit:literal] $(= $default:expr)? $(, $($rest:tt)*)?) => {
        $crate::__reflect_fields! { [$($head)*] [$($done)* $(#[doc = $fdoc])* $fvis $f : $t [$unit] [] $(= $default)?,] $($($rest)*)? }
    };
    // range only
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$($range:tt)+] $(= $default:expr)? $(, $($rest:tt)*)?) => {
        $crate::__reflect_fields! { [$($head)*] [$($done)* $(#[doc = $fdoc])* $fvis $f : $t [] [$($range)+] $(= $default)?,] $($($rest)*)? }
    };
    // neither unit nor range
    ([$($head:tt)*] [$($done:tt)*] $(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty $(= $default:expr)? $(, $($rest:tt)*)?) => {
        $crate::__reflect_fields! { [$($head)*] [$($done)* $(#[doc = $fdoc])* $fvis $f : $t [] [] $(= $default)?,] $($($rest)*)? }
    };
}

/// Bit-exact compile-time `Option<Range>` parser used as single source of truth
/// for compile-time validation, `FieldInfo`, and runtime `range_error`.
#[doc(hidden)]
#[macro_export]
macro_rules! __reflect_range_const {
    () => {
        ::core::option::Option::None
    };
    (- $lo:literal ..= - $hi:literal) => {{
        let lo = $crate::parse_const_bound(true, ::core::stringify!($lo));
        let hi = $crate::parse_const_bound(true, ::core::stringify!($hi));
        ::core::option::Option::Some($crate::Range::inclusive(
            lo.float,
            hi.float,
            lo.int,
            hi.int,
            lo.is_float,
            hi.is_float,
        ))
    }};
    (- $lo:literal ..= $hi:literal) => {{
        let lo = $crate::parse_const_bound(true, ::core::stringify!($lo));
        let hi = $crate::parse_const_bound(false, ::core::stringify!($hi));
        ::core::option::Option::Some($crate::Range::inclusive(
            lo.float,
            hi.float,
            lo.int,
            hi.int,
            lo.is_float,
            hi.is_float,
        ))
    }};
    ($lo:literal ..= - $hi:literal) => {{
        let lo = $crate::parse_const_bound(false, ::core::stringify!($lo));
        let hi = $crate::parse_const_bound(true, ::core::stringify!($hi));
        ::core::option::Option::Some($crate::Range::inclusive(
            lo.float,
            hi.float,
            lo.int,
            hi.int,
            lo.is_float,
            hi.is_float,
        ))
    }};
    ($lo:literal ..= $hi:literal) => {{
        let lo = $crate::parse_const_bound(false, ::core::stringify!($lo));
        let hi = $crate::parse_const_bound(false, ::core::stringify!($hi));
        ::core::option::Option::Some($crate::Range::inclusive(
            lo.float,
            hi.float,
            lo.int,
            hi.int,
            lo.is_float,
            hi.is_float,
        ))
    }};
    (- $lo:literal ..) => {{
        let lo = $crate::parse_const_bound(true, ::core::stringify!($lo));
        ::core::option::Option::Some($crate::Range::from_lo(lo.float, lo.int, lo.is_float))
    }};
    ($lo:literal ..) => {{
        let lo = $crate::parse_const_bound(false, ::core::stringify!($lo));
        ::core::option::Option::Some($crate::Range::from_lo(lo.float, lo.int, lo.is_float))
    }};
    (..= - $hi:literal) => {{
        let hi = $crate::parse_const_bound(true, ::core::stringify!($hi));
        ::core::option::Option::Some($crate::Range::to_hi(hi.float, hi.int, hi.is_float))
    }};
    (..= $hi:literal) => {{
        let hi = $crate::parse_const_bound(false, ::core::stringify!($hi));
        ::core::option::Option::Some($crate::Range::to_hi(hi.float, hi.int, hi.is_float))
    }};
    ($($other:tt)*) => {
        ::core::compile_error!(::core::concat!(
            "reflect!: range must be `[lo..=hi]`, `[lo..]`, or `[..=hi]` with unsuffixed number literals (optional `-`), got `[",
            ::core::stringify!($($other)*),
            "]`"
        ))
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __reflect_range_type {
    ($f:ident, $t:ty,) => {};
    ($f:ident, $t:ty, $($range:tt)+) => {
        const _: () = ::core::assert!(
            <$t as $crate::Field>::NUMERIC,
            ::core::concat!(
                "reflect!: field `",
                ::core::stringify!($f),
                "` declares a range, but its type is not numeric"
            )
        );
        const _: () = {
            let r: $crate::Range = match $crate::__reflect_range_const!($($range)+) {
                ::core::option::Option::Some(r) => r,
                ::core::option::Option::None => ::core::panic!("expected range"),
            };
            if <$t as $crate::Field>::IS_INT {
                ::core::assert!(
                    !r.lo_is_float && !r.hi_is_float,
                    ::core::concat!(
                        "reflect!: field `",
                        ::core::stringify!($f),
                        "`: integer field requires integer range bounds"
                    )
                );
                ::core::assert!(
                    r.int_lo <= r.int_hi,
                    ::core::concat!(
                        "reflect!: field `",
                        ::core::stringify!($f),
                        "`: range is empty (low bound exceeds high bound)"
                    )
                );
                ::core::assert!(
                    (!r.has_lo || r.int_lo >= <$t as $crate::Field>::INT_MIN)
                        && (!r.has_hi || r.int_hi <= <$t as $crate::Field>::INT_MAX),
                    ::core::concat!(
                        "reflect!: field `",
                        ::core::stringify!($f),
                        "`: range reaches outside what its integer type can hold"
                    )
                );
            } else {
                ::core::assert!(
                    !r.lo.is_nan() && !r.hi.is_nan() && r.lo <= r.hi,
                    ::core::concat!(
                        "reflect!: field `",
                        ::core::stringify!($f),
                        "`: range is empty or NaN"
                    )
                );
                ::core::assert!(
                    (!r.has_lo || (r.lo.is_finite() && r.lo >= <$t as $crate::Field>::MIN))
                        && (!r.has_hi || (r.hi.is_finite() && r.hi <= <$t as $crate::Field>::MAX)),
                    ::core::concat!(
                        "reflect!: field `",
                        ::core::stringify!($f),
                        "`: range reaches outside what its float type can hold"
                    )
                );
            }
        };
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __reflect_struct {
    ($(#[doc = $doc:literal])* $vis:vis struct $name:ident {
        $($(#[doc = $fdoc:literal])* $fvis:vis $f:ident : $t:ty [$($unit:literal)?] [$($range:tt)*] $(= $default:expr)?),* $(,)?
    }) => {
        $(#[doc = $doc])*
        #[derive(::core::clone::Clone, ::core::fmt::Debug, ::core::cmp::PartialEq)]
        $vis struct $name { $($(#[doc = $fdoc])* $fvis $f: $t),* }

        const _: () = {
            $(let _: &str = $crate::__unit_str!($($unit)?);)*
            $($crate::__reflect_range_type!($f, $t, $($range)*);)*
        };

        impl ::core::default::Default for $name {
            fn default() -> Self {
                $name { $($f: $crate::__default_or!($($default)?)),* }
            }
        }

        impl $crate::Reflect for $name {
            const MIN_ENCODED_BYTES: usize = <$name as $crate::Field>::MIN_BYTES;

            fn type_name() -> &'static str {
                ::core::stringify!($name)
            }
            fn doc() -> &'static str {
                ::core::concat!("" $(, $doc)*).trim_ascii()
            }
            fn fields() -> &'static [$crate::FieldInfo] {
                const F: &[$crate::FieldInfo] = &[$($crate::FieldInfo {
                    name: ::core::stringify!($f),
                    ty: <$t as $crate::Field>::ty,
                    schema: <$t as $crate::Field>::schema,
                    describe_schema: <$t as $crate::Field>::describe_schema,
                    hash_schema: <$t as $crate::Field>::hash_schema_with,
                    variants: <$t as $crate::Field>::variants,
                    subfields: <$t as $crate::Field>::subfields,
                    unit: $crate::__unit_str!($($unit)?),
                    range: match $crate::__reflect_range_const!($($range)*) {
                        ::core::option::Option::Some(r) => {
                            let r: $crate::Range = r;
                            ::core::option::Option::Some(r.as_f64_pair())
                        }
                        ::core::option::Option::None => ::core::option::Option::None,
                    },
                    exact_range: $crate::__reflect_range_const!($($range)*),
                    doc: ::core::concat!("" $(, $fdoc)*).trim_ascii(),
                }),*];
                F
            }
            #[allow(unused_variables, clippy::match_single_binding)]
            fn get(&self, field: &str) -> ::core::option::Option<$crate::Value> {
                match field {
                    $(::core::stringify!($f) => ::core::option::Option::Some($crate::Field::to_json(&self.$f)),)*
                    _ => ::core::option::Option::None,
                }
            }
            #[allow(unused_variables, clippy::match_single_binding)]
            fn set_with_depth(
                &mut self,
                field: &str,
                v: &$crate::Value,
                depth_left: usize,
            ) -> ::core::result::Result<(), $crate::Error> {
                match field {
                    $(::core::stringify!($f) => {
                        const RANGE: ::core::option::Option<$crate::Range> =
                            $crate::__reflect_range_const!($($range)*);
                        let x = <$t as $crate::Field>::from_json_with(v, depth_left)?;
                        if let ::core::option::Option::Some(why) = $crate::range_error(&x, RANGE) {
                            return ::core::result::Result::Err($crate::Error::range(why));
                        }
                        if <$t as $crate::Field>::NESTED {
                            if let ::core::option::Option::Some(why) = $crate::Field::range_fault(&x) {
                                return ::core::result::Result::Err($crate::Error::range(why));
                            }
                        }
                        self.$f = x;
                        ::core::result::Result::Ok(())
                    })*
                    _ => ::core::result::Result::Err($crate::unknown_field_error::<$name>(field)),
                }
            }
            #[allow(unused_variables)]
            fn put(&self, out: &mut ::std::vec::Vec<u8>) {
                $($crate::Field::put(&self.$f, out);)*
            }
            #[allow(unused_variables)]
            fn take_with(
                input: &mut &[u8],
                ctx: &mut $crate::DecodeCtx,
            ) -> ::core::result::Result<Self, $crate::Error> {
                ctx.with_depth(|ctx| {
                    ::core::result::Result::Ok($name {
                        $($f: <$t as $crate::Field>::take_with(input, ctx)?),*
                    })
                })
            }
            #[allow(unused_variables)]
            fn hash_into(&self, h: &mut $crate::scrim_math::hash::Fnv1a64) {
                $($crate::Field::hash_into(&self.$f, h);)*
            }
            fn non_finite(&self) -> ::core::option::Option<&'static str> {
                $(if !$crate::Field::finite(&self.$f) {
                    return ::core::option::Option::Some(::core::stringify!($f));
                })*
                ::core::option::Option::None
            }
            #[allow(unused_variables)]
            fn has_ranges_with(seen: &mut ::std::vec::Vec<::core::any::TypeId>) -> bool {
                $crate::visit_type_once::<$name, bool>(
                    seen,
                    || false,
                    |seen| {
                        false
                            $(|| $crate::has_range($crate::__reflect_range_const!($($range)*))
                                || <$t as $crate::Field>::holds_ranges_with(seen))*
                    },
                )
            }
            fn out_of_range(&self) -> ::core::option::Option<::std::string::String> {
                $({
                    const RANGE: ::core::option::Option<$crate::Range> =
                        $crate::__reflect_range_const!($($range)*);
                    if let ::core::option::Option::Some(why) = $crate::range_error(&self.$f, RANGE) {
                        return ::core::option::Option::Some(::std::format!(
                            "{}: {why}",
                            ::core::stringify!($f)
                        ));
                    }
                    if <$t as $crate::Field>::NESTED {
                        if let ::core::option::Option::Some(why) = $crate::Field::range_fault(&self.$f) {
                            return ::core::option::Option::Some(::std::format!(
                                "{}.{why}",
                                ::core::stringify!($f)
                            ));
                        }
                    }
                })*
                ::core::option::Option::None
            }
        }

        impl $crate::Field for $name {
            const MIN_BYTES: usize = 0usize $(.saturating_add(<$t as $crate::Field>::MIN_BYTES))*;
            const ZERO_BYTE_UNITS: usize = if Self::MIN_BYTES == 0 {
                let sum = 0usize $(.saturating_add(<$t as $crate::Field>::ZERO_BYTE_UNITS))*;
                if sum == 0 { 1 } else { sum }
            } else {
                0
            };
            const NESTED: bool = true;

            fn ty() -> ::std::string::String {
                ::std::string::ToString::to_string(::core::stringify!($name))
            }
            fn subfields() -> &'static [$crate::FieldInfo] {
                <$name as $crate::Reflect>::fields()
            }
            #[allow(unused_variables)]
            fn schema_with(seen: &mut ::std::vec::Vec<::core::any::TypeId>) -> ::std::string::String {
                $crate::walk_type::<$name, ::std::string::String>(
                    seen,
                    || ::std::string::ToString::to_string(::core::stringify!($name)),
                    |seen| {
                        let fields: ::std::vec::Vec<::std::string::String> = ::std::vec![$(
                            ::std::format!(
                                "{}:{}",
                                ::core::stringify!($f),
                                <$t as $crate::Field>::schema_with(seen)
                            )
                        ),*];
                        ::std::format!("{}{{{}}}", ::core::stringify!($name), fields.join(","))
                    },
                )
            }
            #[allow(unused_variables)]
            fn describe_schema_with(
                seen: &mut ::std::vec::Vec<::core::any::TypeId>,
            ) -> ::std::string::String {
                $crate::visit_type_once::<$name, ::std::string::String>(
                    seen,
                    || ::std::string::ToString::to_string(::core::stringify!($name)),
                    |seen| {
                        let fields: ::std::vec::Vec<::std::string::String> = ::std::vec![$(
                            ::std::format!(
                                "{}:{}",
                                ::core::stringify!($f),
                                <$t as $crate::Field>::describe_schema_with(seen)
                            )
                        ),*];
                        ::std::format!("{}{{{}}}", ::core::stringify!($name), fields.join(","))
                    },
                )
            }
            #[allow(unused_variables)]
            fn hash_schema_with(
                h: &mut $crate::scrim_math::hash::Fnv1a64,
                visited: &mut ::std::collections::BTreeMap<::core::any::TypeId, u64>,
            ) {
                let tid = ::core::any::TypeId::of::<$name>();
                if let ::core::option::Option::Some(&disc_id) = visited.get(&tid) {
                    h.write_u8(2);
                    h.write_u64(disc_id);
                    return;
                }
                let disc_id = visited.len() as u64;
                visited.insert(tid, disc_id);
                h.write_u8(1);
                h.write_u64(disc_id);
                h.write_str("reflect-struct-1");
                h.write_str(::core::stringify!($name));
                h.write_u64(<$name as $crate::Reflect>::fields().len() as u64);
                $({
                    h.write_str(::core::stringify!($f));
                    <$t as $crate::Field>::hash_schema_with(h, visited);
                })*
            }
            fn to_json(&self) -> $crate::Value {
                <$name as $crate::Reflect>::to_json(self)
            }
            fn from_json_with(
                v: &$crate::Value,
                depth_left: usize,
            ) -> ::core::result::Result<Self, $crate::Error> {
                let next_depth = $crate::dec_json_depth(depth_left)?;
                let o = v.as_object().ok_or_else(|| {
                    $crate::Error::path(::std::format!(
                        "expected a `{}` JSON object, got {v}",
                        ::core::stringify!($name)
                    ))
                })?;
                let mut x = <$name as ::core::default::Default>::default();
                for (k, fv) in o {
                    let known = <$name as $crate::Reflect>::fields()
                        .iter()
                        .any(|f| f.name == k);
                    <$name as $crate::Reflect>::set_with_depth(&mut x, k, fv, next_depth)
                        .map_err(|e| if known { e.with_prefix(k) } else { e })?;
                }
                if let ::core::option::Option::Some(why) = <$name as $crate::Reflect>::out_of_range(&x) {
                    return ::core::result::Result::Err($crate::Error::range(why));
                }
                ::core::result::Result::Ok(x)
            }
            fn put(&self, out: &mut ::std::vec::Vec<u8>) {
                <$name as $crate::Reflect>::put(self, out)
            }
            fn take_with(
                input: &mut &[u8],
                ctx: &mut $crate::DecodeCtx,
            ) -> ::core::result::Result<Self, $crate::Error> {
                <$name as $crate::Reflect>::take_with(input, ctx)
            }
            fn hash_into(&self, h: &mut $crate::scrim_math::hash::Fnv1a64) {
                <$name as $crate::Reflect>::hash_into(self, h)
            }
            fn finite(&self) -> bool {
                <$name as $crate::Reflect>::non_finite(self).is_none()
            }
            fn holds_ranges_with(seen: &mut ::std::vec::Vec<::core::any::TypeId>) -> bool {
                <$name as $crate::Reflect>::has_ranges_with(seen)
            }
            fn range_fault(&self) -> ::core::option::Option<::std::string::String> {
                <$name as $crate::Reflect>::out_of_range(self)
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __default_or {
    () => {
        ::core::default::Default::default()
    };
    ($e:expr) => {
        $e
    };
}
