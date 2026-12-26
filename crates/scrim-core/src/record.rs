//! Flight recorder channels ([`Channel`]), compact binary recordings
//! ([`Recording`]), stateful predicate detectors ([`Detector`], [`Watching`]),
//! and whole-run statistical assertions ([`Expect`], [`Expecting`]).
//!
//! Every channel path is resolved and type-checked against the simulation's
//! reflected schema **before tick 0** — misspelt fields, non-numeric fields, or
//! missing vector element indices fail immediately instead of silently
//! recording `NaN`s. Both [`Watching`] and [`Expecting`] enforce **fail on zero
//! samples**: a check that observed nothing cannot pass.

use crate::reflect::DecodeLimits;
use crate::sim::Sim;
use crate::world::{Entity, Kind, Sel, World};
use crate::{Error, Value};
use scrim_math::dmath::min_f64;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

const RECORD_FORMAT: &str = "scrim-record 1";

/// Exact numeric sample preserving full `f64` and `i64`/`u64` (`i128`) precision
/// without narrowing through `f32`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ExactNum {
    Int(i128),
    Float(f64),
}

fn cmp_i128_f64(a: i128, b: f64) -> Option<Ordering> {
    if b.is_nan() {
        return None;
    }
    if b == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if b == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    // 2^127 is exactly representable in IEEE-754 f64.
    const TWO_127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if b >= TWO_127 {
        return Some(Ordering::Less);
    }
    if b < -TWO_127 {
        return Some(Ordering::Greater);
    }
    let b_trunc = b.trunc();
    let b_int = b_trunc as i128;
    match a.cmp(&b_int) {
        Ordering::Equal => {
            let frac = b - b_trunc;
            if frac > 0.0 {
                Some(Ordering::Less)
            } else if frac < 0.0 {
                Some(Ordering::Greater)
            } else {
                Some(Ordering::Equal)
            }
        }
        ord => Some(ord),
    }
}

impl ExactNum {
    #[inline]
    pub(crate) fn is_nan(self) -> bool {
        matches!(self, Self::Float(f) if f.is_nan())
    }

    #[inline]
    pub(crate) fn is_finite(self) -> bool {
        match self {
            Self::Int(_) => true,
            Self::Float(f) => f.is_finite(),
        }
    }

    #[inline]
    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Int(i) => i as f64,
            Self::Float(f) => f,
        }
    }

    #[inline]
    pub(crate) fn cmp_exact(self, other: Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Some(a.cmp(&b)),
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(&b),
            (Self::Int(a), Self::Float(b)) => cmp_i128_f64(a, b),
            (Self::Float(a), Self::Int(b)) => cmp_i128_f64(b, a).map(Ordering::reverse),
        }
    }

    pub(crate) fn to_json(self) -> Value {
        match self {
            Self::Int(i) => {
                if let Ok(u) = u64::try_from(i) {
                    json!(u)
                } else if let Ok(s) = i64::try_from(i) {
                    json!(s)
                } else {
                    json!(i as f64)
                }
            }
            Self::Float(f) => {
                if f.is_finite() {
                    json!(f)
                } else {
                    Value::Null
                }
            }
        }
    }
}

impl std::fmt::Display for ExactNum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(x) => write!(f, "{x}"),
        }
    }
}

/// A numeric, boolean, enum, or vector-element channel resolved against a
/// [`World`]'s reflected schema (or a `derived.<name>` telemetry stream).
#[derive(Clone, Debug)]
pub struct Channel {
    pub path: String,
    base: String,
    elem: Option<usize>,
    /// True when sampling `[*]` across a component or event store (or `derived.*`).
    all: bool,
    /// True when reading a whole vector/array/list field without an element index.
    whole: bool,
    /// True when the scalar/element type is `bool`.
    is_bool: bool,
    /// True when the scalar/element type is a reflected enum.
    is_enum: bool,
    /// Set for event channels `(store_index, field_name)` so per-tick callers
    /// sample strictly the tick just completed rather than the 2-tick rolling window.
    event_store: Option<(usize, String)>,
    /// Enum variant names in declaration order (empty for non-enum fields).
    pub variants: &'static [&'static str],
}

enum Shape {
    Number,
    Bool,
    Enum,
    List(Option<usize>, String),
    Other,
}

fn shape(ty: &str) -> Shape {
    let inner = |p: &str| ty.strip_prefix(p).and_then(|t| t.strip_suffix('>'));
    match ty {
        "f32" | "f64" | "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64" => {
            Shape::Number
        }
        "bool" => Shape::Bool,
        "Vec2" => Shape::List(Some(2), "f32".into()),
        "Vec3" => Shape::List(Some(3), "f32".into()),
        "Vec4" | "Quat" | "SQuat" => Shape::List(Some(4), "f32".into()),
        "Mat3" => Shape::List(Some(9), "f32".into()),
        "Mat4" => Shape::List(Some(16), "f32".into()),
        "IVec2" => Shape::List(Some(2), "i32".into()),
        "IVec3" => Shape::List(Some(3), "i32".into()),
        "UVec2" => Shape::List(Some(2), "u32".into()),
        "UVec3" => Shape::List(Some(3), "u32".into()),
        t if t.starts_with("enum ") => Shape::Enum,
        _ => {
            if let Some(t) = inner("Option<") {
                return shape(t);
            }
            if let Some(t) = inner("Vec<") {
                return Shape::List(None, t.into());
            }
            match ty
                .strip_prefix('[')
                .and_then(|t| t.strip_suffix(']'))
                .and_then(|t| t.rsplit_once("; "))
            {
                Some((t, n)) => n
                    .parse()
                    .map_or(Shape::Other, |n| Shape::List(Some(n), t.into())),
                None => Shape::Other,
            }
        }
    }
}

fn parse_canonical_index(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    s.parse().ok()
}

impl Channel {
    /// Resolves scalar channel `path` against `world`'s registered schema.
    pub fn resolve(world: &World, path: &str) -> Result<Self, Error> {
        Self::resolve_with(world, path, false)
    }

    /// Resolves `path` against `world`, optionally accepting a whole vector
    /// field (`whole == true`) without a trailing `[k]` element index.
    pub(crate) fn resolve_with(world: &World, path: &str, whole: bool) -> Result<Self, Error> {
        if let Some(name) = path.strip_prefix("derived.") {
            if name.is_empty() {
                return Err(Error::path(format!(
                    "{path}: name the derived value as `derived.<name>`"
                )));
            }
            return Ok(Self {
                path: path.into(),
                base: path.into(),
                elem: None,
                all: true,
                whole: false,
                is_bool: false,
                is_enum: false,
                event_store: None,
                variants: &[],
            });
        }

        // A trailing `[k]` after a field name selects one element of a vector/array/list.
        let (base, elem) = match path.rsplit_once('[') {
            Some((b, k)) if b.contains('.') && !b.ends_with(']') => {
                let k: usize = k
                    .strip_suffix(']')
                    .and_then(parse_canonical_index)
                    .ok_or_else(|| Error::path(format!("{path}: invalid element index")))?;
                (b, Some(k))
            }
            _ => (path, None),
        };

        let (i, sel, field) = world.parse(base)?;
        let info = &world.info()[i];
        let names: Vec<&str> = info.fields.iter().map(|f| f.name).collect();
        let Some(field) = field else {
            return Err(Error::path(format!(
                "{path}: `{}` is a {}: name one of its fields {names:?}",
                info.name,
                info.kind.name()
            )));
        };
        let f = info
            .fields
            .iter()
            .find(|f| f.name == field)
            .ok_or_else(|| {
                Error::path(format!(
                    "{path}: `{}` has no field `{field}`; fields: {names:?}",
                    info.name
                ))
            })?;
        let ty = (f.ty)();
        let mut is_whole = false;
        let is_bool;
        let is_enum;
        let not_number = |what: &str| {
            Error::path(format!(
                "{path}: `{field}` is `{what}`, not numeric (a channel reads numbers, bools, enums, or a vector element `{field}[k]`)"
            ))
        };
        match (shape(&ty), elem) {
            (Shape::Number, None) => {
                is_bool = false;
                is_enum = false;
            }
            (Shape::Bool, None) => {
                is_bool = true;
                is_enum = false;
            }
            (Shape::Enum, None) => {
                is_bool = false;
                is_enum = true;
            }
            (Shape::Number | Shape::Bool | Shape::Enum, Some(_)) => {
                return Err(Error::path(format!(
                    "{path}: `{field}` is `{ty}`, not a vector: drop the element index"
                )));
            }
            (Shape::List(n, of), k) => {
                match shape(&of) {
                    Shape::Number => {
                        is_bool = false;
                        is_enum = false;
                    }
                    Shape::Bool => {
                        is_bool = true;
                        is_enum = false;
                    }
                    Shape::Enum => {
                        is_bool = false;
                        is_enum = true;
                    }
                    _ => return Err(not_number(&ty)),
                }
                match (k, n) {
                    (None, _) if whole => is_whole = true,
                    (None, _) => {
                        return Err(Error::path(format!(
                            "{path}: `{field}` is `{ty}`: pick an element such as `{path}[0]`"
                        )));
                    }
                    (Some(k), Some(n)) if k >= n => {
                        return Err(Error::path(format!(
                            "{path}: element index {k} out of range for `{ty}` (length {n})"
                        )));
                    }
                    _ => {}
                }
            }
            (Shape::Other, _) => return Err(not_number(&ty)),
        }

        let all = matches!(sel, Sel::All) && matches!(info.kind, Kind::Component | Kind::Event);
        let event_store = (info.kind == Kind::Event).then(|| (i, field.to_string()));
        Ok(Self {
            path: path.into(),
            base: base.into(),
            elem,
            all,
            whole: is_whole,
            is_bool,
            is_enum,
            event_store,
            variants: (f.variants)(),
        })
    }

    /// Underlying world path without any trailing element selector (`[k]`).
    #[inline]
    pub(crate) fn base(&self) -> &str {
        &self.base
    }

    /// Optional trailing vector/array element index (`[k]`).
    #[inline]
    pub(crate) fn elem(&self) -> Option<usize> {
        self.elem
    }

    /// True when this channel reads an event store.
    #[inline]
    pub(crate) fn is_event(&self) -> bool {
        self.event_store.is_some()
    }

    /// True when this channel's scalar/element type is strictly numeric (not `bool` or `enum`).
    #[inline]
    pub(crate) fn is_numeric_non_bool_enum(&self) -> bool {
        !self.is_bool && !self.is_enum
    }

    /// Returns the derived telemetry name if this is a `derived.<name>` channel.
    #[inline]
    pub fn derived(&self) -> Option<&str> {
        self.path.strip_prefix("derived.")
    }

    fn extract_exact(&self, x: &Value) -> ExactNum {
        let x = match self.elem {
            Some(k) => x.get(k).unwrap_or(&Value::Null),
            None => x,
        };
        match x {
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    ExactNum::Int(i128::from(u))
                } else if let Some(i) = n.as_i64() {
                    ExactNum::Int(i128::from(i))
                } else {
                    ExactNum::Float(n.as_f64().unwrap_or(f64::NAN))
                }
            }
            Value::Bool(b) => ExactNum::Int(i128::from(u8::from(*b))),
            Value::String(s) => self
                .variants
                .iter()
                .position(|n| n == s)
                .map_or(ExactNum::Float(f64::NAN), |i| ExactNum::Int(i as i128)),
            _ => ExactNum::Float(f64::NAN),
        }
    }

    /// Samples current channel values with full `f64` / `i64` / `u64` precision.
    pub(crate) fn sample_exact(
        &self,
        world: &World,
        derived: &BTreeMap<String, Vec<(Entity, f32)>>,
    ) -> Result<Vec<ExactNum>, Error> {
        if let Some(name) = self.derived() {
            return Ok(derived
                .get(name)
                .map(|v| {
                    v.iter()
                        .map(|(_, val)| ExactNum::Float(f64::from(*val)))
                        .collect()
                })
                .unwrap_or_default());
        }
        let v = world.get(&self.base)?;
        Ok(match &v {
            Value::Array(a) if self.all || self.whole => {
                a.iter().map(|x| self.extract_exact(x)).collect()
            }
            x => vec![self.extract_exact(x)],
        })
    }

    /// Samples this channel against a [`Sim`] with full numeric precision,
    /// filtering event channels to strictly the most recently completed tick
    /// (`sim.tick() - 1`) so events are never double-counted across the 2-tick
    /// rolling event window.
    pub(crate) fn sample_exact_sim(&self, sim: &Sim) -> Result<Vec<ExactNum>, Error> {
        if let Some((store_idx, field_name)) = &self.event_store {
            let Some(prev_tick) = sim.tick().checked_sub(1) else {
                return Ok(Vec::new());
            };
            let sent = sim.world.try_events_sent(*store_idx, prev_tick)?;
            return Ok(sent
                .iter()
                .map(|ev| {
                    let fv = ev.get(field_name).unwrap_or(&Value::Null);
                    self.extract_exact(fv)
                })
                .collect());
        }
        self.sample_exact(&sim.world, sim.derived())
    }

    /// Samples current channel values as `f32` (`bool` as `0.0`/`1.0`, enum as
    /// variant index, missing/`null` as `f32::NAN`).
    pub fn sample(
        &self,
        world: &World,
        derived: &BTreeMap<String, Vec<(Entity, f32)>>,
    ) -> Result<Vec<f32>, Error> {
        Ok(self
            .sample_exact(world, derived)?
            .into_iter()
            .map(|n| n.as_f64() as f32)
            .collect())
    }

    /// Samples this channel against a [`Sim`] as `f32`, filtering event
    /// channels to strictly the most recently completed tick (`sim.tick() - 1`).
    pub fn sample_sim(&self, sim: &Sim) -> Result<Vec<f32>, Error> {
        Ok(self
            .sample_exact_sim(sim)?
            .into_iter()
            .map(|n| n.as_f64() as f32)
            .collect())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordHeader {
    format: String,
    channels: Vec<String>,
    from_tick: u64,
    ticks: u64,
}

/// Compact multi-channel flight recording captured tick by tick.
#[derive(Default, Clone, Debug)]
pub struct Recording {
    pub channels: Vec<String>,
    pub from_tick: u64,
    /// `ticks[tick_offset][channel_idx][sample_idx]`.
    pub ticks: Vec<Vec<Vec<f32>>>,
    resolved: Vec<Channel>,
}

impl Recording {
    /// Creates a new recording buffer for `channels` starting at `from_tick`.
    pub fn new(channels: &[String], from_tick: u64) -> Self {
        Self {
            channels: channels.to_vec(),
            from_tick,
            ticks: Vec::new(),
            resolved: Vec::new(),
        }
    }

    /// Resolves and type-checks every channel against `world`'s schema before tick 0.
    ///
    /// A whole vector on a single entity or resource (`transform[0].translation`)
    /// is accepted; a vector over `[*]` requires an explicit element index
    /// (`transform[*].translation[1]`).
    pub fn resolve(&mut self, world: &World) -> Result<(), Error> {
        let mut seen = BTreeSet::new();
        for c in &self.channels {
            if !seen.insert(c.as_str()) {
                return Err(Error::path(format!("duplicate recording channel `{c}`")));
            }
        }
        self.resolved = self
            .channels
            .iter()
            .map(|c| {
                let ch = Channel::resolve_with(world, c, true)?;
                if ch.whole && ch.all {
                    return Err(Error::path(format!(
                        "{c}: vector per entity requires an element index such as `{c}[0]`"
                    )));
                }
                Ok(ch)
            })
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Captures one tick's samples across all configured channels.
    pub fn capture(&mut self, sim: &Sim) -> Result<(), Error> {
        if self.resolved.len() != self.channels.len() {
            self.resolve(&sim.world)?;
        }
        let row = self
            .resolved
            .iter()
            .map(|c| c.sample_sim(sim))
            .collect::<Result<Vec<_>, _>>()?;
        self.ticks.push(row);
        Ok(())
    }

    /// Serializes this recording into a self-describing header line followed by
    /// length-prefixed little-endian `f32` sample arrays.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header = json!({
            "format": RECORD_FORMAT,
            "channels": self.channels,
            "from_tick": self.from_tick,
            "ticks": self.ticks.len(),
        });
        let mut out = format!("{header}\n").into_bytes();
        for row in &self.ticks {
            for s in row {
                let len =
                    u32::try_from(s.len()).expect("E-SNAPSHOT: recording channel exceeds u32::MAX");
                out.extend_from_slice(&len.to_le_bytes());
                for x in s {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
            }
        }
        out
    }

    /// Parses a binary recording buffer using default [`DecodeLimits`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Self::from_bytes_with_limits(bytes, DecodeLimits::default())
    }

    /// Parses a binary recording buffer under explicit [`DecodeLimits`],
    /// rejecting format mismatches, unknown header fields, duplicate channels,
    /// OOM amplification, truncation, and trailing bytes.
    pub fn from_bytes_with_limits(bytes: &[u8], limits: DecodeLimits) -> Result<Self, Error> {
        let bad = |m: String| Error::snapshot(format!("invalid Scrim recording: {m}"));
        let nl = bytes
            .iter()
            .position(|&c| c == b'\n')
            .ok_or_else(|| bad("missing JSON header line".into()))?;
        let header: RecordHeader =
            serde_json::from_slice(&bytes[..nl]).map_err(|e| bad(e.to_string()))?;
        if header.format != RECORD_FORMAT {
            return Err(bad(format!(
                "unsupported format `{}` (expected `{RECORD_FORMAT}`)",
                header.format
            )));
        }
        let channels = header.channels;
        let mut seen_channels = BTreeSet::new();
        for ch in &channels {
            if !seen_channels.insert(ch.as_str()) {
                return Err(bad(format!("duplicate channel `{ch}` in header")));
            }
        }
        let tick_count = usize::try_from(header.ticks)
            .map_err(|_| bad(format!("`ticks` {} exceeds usize", header.ticks)))?;
        let from_tick = header.from_tick;

        let mut at = &bytes[nl + 1..];
        // Validate minimum byte size and allocation budget before allocating.
        let min_bytes = tick_count
            .checked_mul(channels.len())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| bad("recording dimensions overflow".into()))?;
        if min_bytes > at.len() {
            return Err(bad(format!(
                "header claims {tick_count} ticks × {} channels (needs >= {min_bytes} bytes), only {} remain",
                channels.len(),
                at.len()
            )));
        }
        let mut alloc_left = limits.max_alloc_bytes;
        let charge = |alloc_left: &mut usize, nbytes: usize| -> Result<(), Error> {
            if nbytes > *alloc_left {
                return Err(bad(format!(
                    "decoded recording exceeds allocation limit ({} bytes)",
                    limits.max_alloc_bytes
                )));
            }
            *alloc_left -= nbytes;
            Ok(())
        };
        if channels.is_empty() && tick_count > limits.max_zero_byte_items {
            return Err(bad(format!(
                "zero-channel recording tick count {tick_count} exceeds limit {}",
                limits.max_zero_byte_items
            )));
        }

        fn take_slice<'a>(buf: &mut &'a [u8], k: usize) -> Result<&'a [u8], Error> {
            if buf.len() < k {
                return Err(Error::snapshot(
                    "invalid Scrim recording: unexpected EOF in recording payload",
                ));
            }
            let (head, rest) = buf.split_at(k);
            *buf = rest;
            Ok(head)
        }

        let outer_bytes = tick_count
            .checked_mul(std::mem::size_of::<Vec<Vec<f32>>>())
            .ok_or_else(|| bad("recording tick allocation size overflow".into()))?;
        charge(&mut alloc_left, outer_bytes)?;
        let mut ticks = Vec::with_capacity(tick_count);
        for _ in 0..tick_count {
            let row_bytes = channels
                .len()
                .checked_mul(std::mem::size_of::<Vec<f32>>())
                .ok_or_else(|| bad("recording channel allocation size overflow".into()))?;
            charge(&mut alloc_left, row_bytes)?;
            let mut row = Vec::with_capacity(channels.len());
            for _ in 0..channels.len() {
                let len = u32::from_le_bytes(
                    take_slice(&mut at, 4)?
                        .try_into()
                        .expect("4-byte slice converts to [u8; 4]"),
                ) as usize;
                let byte_len = len
                    .checked_mul(4)
                    .ok_or_else(|| bad("channel sample count overflow".into()))?;
                if byte_len > at.len() {
                    return Err(bad(format!(
                        "channel claims {len} samples ({byte_len} bytes), only {} remain",
                        at.len()
                    )));
                }
                charge(&mut alloc_left, byte_len)?;
                let mut samples = Vec::with_capacity(len);
                for _ in 0..len {
                    let bits = u32::from_le_bytes(
                        take_slice(&mut at, 4)?
                            .try_into()
                            .expect("4-byte slice converts to [u8; 4]"),
                    );
                    samples.push(f32::from_bits(bits));
                }
                row.push(samples);
            }
            ticks.push(row);
        }

        if !at.is_empty() {
            return Err(bad(format!(
                "recording had {} unexpected trailing bytes",
                at.len()
            )));
        }
        Ok(Self {
            channels,
            from_tick,
            ticks,
            resolved: Vec::new(),
        })
    }

    /// Extracts one channel's time series as JSON (`entity`: select one dense index per tick).
    pub fn series(&self, channel: &str, entity: Option<usize>) -> Result<Value, Error> {
        let c = self
            .channels
            .iter()
            .position(|x| x == channel)
            .ok_or_else(|| {
                Error::path(format!(
                    "no channel `{channel}`; channels: {:?}",
                    self.channels
                ))
            })?;
        let num = |x: f32| {
            if x.is_finite() {
                json!(f64::from(x))
            } else {
                Value::Null
            }
        };
        Ok(Value::Array(
            self.ticks
                .iter()
                .map(|row| match entity {
                    Some(i) => row[c].get(i).map_or(Value::Null, |x| num(*x)),
                    None => Value::Array(row[c].iter().map(|x| num(*x)).collect()),
                })
                .collect(),
        ))
    }

    /// Computes `{channel, samples, mean, min, max}` across all finite samples
    /// of `channel` (with exact tick and entity indices of min/max).
    pub fn stats(&self, channel: &str) -> Result<Value, Error> {
        let c = self
            .channels
            .iter()
            .position(|x| x == channel)
            .ok_or_else(|| {
                Error::path(format!(
                    "no channel `{channel}`; channels: {:?}",
                    self.channels
                ))
            })?;
        let mut lo: Option<(f32, u64, usize)> = None;
        let mut hi: Option<(f32, u64, usize)> = None;
        let mut sum = 0.0_f64;
        let mut n = 0_u64;
        for (t, row) in self.ticks.iter().enumerate() {
            let tick = self.from_tick.saturating_add(t as u64);
            for (e, &x) in row[c].iter().enumerate().filter(|(_, x)| x.is_finite()) {
                if lo.is_none_or(|(best, _, _)| x < best) {
                    lo = Some((x, tick, e));
                }
                if hi.is_none_or(|(best, _, _)| x > best) {
                    hi = Some((x, tick, e));
                }
                sum += f64::from(x);
                n += 1;
            }
        }
        let mean = (n > 0).then(|| sum / (n as f64));
        let extreme = |e: Option<(f32, u64, usize)>| match e {
            Some((v, tick, entity)) => json!({
                "value": f64::from(v),
                "tick": tick,
                "entity": entity,
            }),
            None => json!({
                "value": Value::Null,
                "tick": Value::Null,
                "entity": Value::Null,
            }),
        };
        Ok(json!({
            "channel": channel,
            "samples": n,
            "mean": mean,
            "min": extreme(lo),
            "max": extreme(hi),
        }))
    }
}

/// Named predicate checked across simulation ticks (`[[sim.detector]]`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Detector {
    pub name: String,
    pub when: String,
    #[serde(default)]
    pub budget: u64,
    #[serde(default)]
    pub from_tick: u64,
}

#[derive(Clone, Debug)]
struct Term {
    ch: Channel,
    op: String,
    value: ExactNum,
}

impl Term {
    fn matches(&self, x: ExactNum) -> bool {
        matches!(
            (self.op.as_str(), x.cmp_exact(self.value)),
            ("<", Some(Ordering::Less))
                | ("<=", Some(Ordering::Less | Ordering::Equal))
                | (">", Some(Ordering::Greater))
                | (">=", Some(Ordering::Greater | Ordering::Equal))
                | ("==", Some(Ordering::Equal))
                | ("!=", Some(Ordering::Less | Ordering::Greater))
        )
    }
}

/// Stateful runtime evaluator for a [`Detector`].
pub struct Watching {
    pub d: Detector,
    terms: Vec<Term>,
    nan: bool,
    pub violations: u64,
    pub first: Option<Value>,
    /// Total entity/event samples judged; `0` at end of run fails [`Self::pass`].
    pub samples: u64,
    reported: BTreeSet<String>,
}

fn parse_exact_literal(raw_val: &str, bad: &dyn Fn(String) -> Error) -> Result<ExactNum, Error> {
    if let Ok(i) = raw_val.parse::<i128>() {
        return Ok(ExactNum::Int(i));
    }
    match raw_val.parse::<f64>() {
        Ok(x) if x.is_finite() => Ok(ExactNum::Float(x)),
        Ok(_) => Err(bad(format!(
            "`{raw_val}` is not a finite number (use `when = \"nan\"` to detect non-finite floats)"
        ))),
        Err(_) => Err(bad(format!("`{raw_val}` is not a number"))),
    }
}

impl Watching {
    /// Parses `d.when` and resolves every channel and comparison literal against
    /// `sim`'s schema before tick 0.
    pub fn new(d: Detector, sim: &Sim) -> Result<Self, Error> {
        if d.name.trim().is_empty() {
            return Err(Error::path("detector `name` must not be empty"));
        }
        let when_trimmed = d.when.trim();
        if when_trimmed.is_empty() {
            return Err(Error::path(format!(
                "detector `{}`: `when` predicate must not be empty",
                d.name
            )));
        }
        let nan = when_trimmed == "nan";
        let mut terms = Vec::new();
        if !nan {
            for clause in when_trimmed.split(" and ") {
                let bad = |m: String| {
                    Error::path(format!("detector `{}`: `{}`: {m}", d.name, clause.trim()))
                };
                let parts: Vec<&str> = clause.split_whitespace().collect();
                let [path, op, raw_val] = parts[..] else {
                    return Err(bad(
                        "expected `<channel> <op> <number|bool|variant>` (op: < <= > >= == !=) or `nan`"
                            .into(),
                    ));
                };
                if !["<", "<=", ">", ">=", "==", "!="].contains(&op) {
                    return Err(bad(format!("unknown operator `{op}`")));
                }
                let ch = Channel::resolve(&sim.world, path).map_err(|e| bad(e.message))?;
                let value = if !ch.variants.is_empty() {
                    // Check enum variant names BEFORE numeric parsing so variants like "NaN" match by name.
                    if let Some(idx) = ch.variants.iter().position(|n| *n == raw_val) {
                        ExactNum::Int(idx as i128)
                    } else if let Some(idx) = parse_canonical_index(raw_val)
                        && idx < ch.variants.len()
                    {
                        ExactNum::Int(idx as i128)
                    } else {
                        return Err(bad(format!(
                            "`{raw_val}` is not a valid variant of {:?} (by name or index 0..{})",
                            ch.variants,
                            ch.variants.len()
                        )));
                    }
                } else if ch.is_bool {
                    match raw_val {
                        "true" => ExactNum::Int(1),
                        "false" => ExactNum::Int(0),
                        _ => parse_exact_literal(raw_val, &bad)?,
                    }
                } else {
                    parse_exact_literal(raw_val, &bad)?
                };
                terms.push(Term {
                    ch,
                    op: op.into(),
                    value,
                });
            }
        }
        Ok(Self {
            d,
            terms,
            nan,
            violations: 0,
            first: None,
            samples: 0,
            reported: BTreeSet::new(),
        })
    }

    /// Evaluates the detector on `sim`'s current tick state.
    pub fn check(&mut self, sim: &Sim) -> Result<bool, Error> {
        let tick = sim.tick();
        if tick < self.d.from_tick {
            return Ok(false);
        }
        if self.samples == 0 {
            self.reported.extend(sim.derived().keys().cloned());
        }
        let hit = if self.nan {
            self.samples += 1;
            sim.world.try_non_finite()?.map(|(store, e, field)| {
                json!({
                    "store": store,
                    "entity": e.map(|e| e.index),
                    "field": field,
                })
            })
        } else {
            self.terms_hit(sim)?
        };
        if let Some(mut h) = hit {
            self.violations += 1;
            if self.first.is_none() {
                h["tick"] = json!(tick);
                self.first = Some(h);
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn terms_hit(&mut self, sim: &Sim) -> Result<Option<Value>, Error> {
        enum Vals {
            All(ExactNum),
            EachComp(BTreeMap<Entity, ExactNum>),
            EachDerived {
                name: String,
                by_entity: BTreeMap<Entity, Vec<ExactNum>>,
            },
            Events {
                store_idx: usize,
                values: Vec<ExactNum>,
            },
        }

        let mut vals = Vec::with_capacity(self.terms.len());
        for t in &self.terms {
            let s = t.ch.sample_exact_sim(sim)?;
            if let Some(name) = t.ch.derived() {
                let mut by_entity: BTreeMap<Entity, Vec<ExactNum>> = BTreeMap::new();
                if let Some(entries) = sim.derived().get(name) {
                    for &(e, v) in entries {
                        by_entity
                            .entry(e)
                            .or_default()
                            .push(ExactNum::Float(f64::from(v)));
                    }
                }
                vals.push(Vals::EachDerived {
                    name: name.to_string(),
                    by_entity,
                });
            } else if let Some((store_idx, _)) = t.ch.event_store {
                vals.push(Vals::Events {
                    store_idx,
                    values: s,
                });
            } else {
                let who = sim.world.path_entities(t.ch.base())?;
                vals.push(match who {
                    Some(es) => Vals::EachComp(es.into_iter().zip(s).collect()),
                    None => Vals::All(s.first().copied().unwrap_or(ExactNum::Float(f64::NAN))),
                });
            }
        }

        // 1. Validate global (`All`) terms first: any NaN skips this tick.
        let mut all_ok = true;
        for (ti, v) in vals.iter().enumerate() {
            if let Vals::All(x) = v {
                if x.is_nan() {
                    return Ok(None);
                }
                if !self.terms[ti].matches(*x) {
                    all_ok = false;
                }
            }
        }

        // 2. Group `Events` terms by `store_idx`: terms on the same event store
        //    must match at the SAME event index; terms on different event stores
        //    are independent existential streams.
        let mut event_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (ti, v) in vals.iter().enumerate() {
            if let Vals::Events { store_idx, .. } = v {
                event_groups.entry(*store_idx).or_default().push(ti);
            }
        }
        let mut event_valid_counts: BTreeMap<usize, u64> = BTreeMap::new();
        let mut event_matched_idx: BTreeMap<usize, Option<usize>> = BTreeMap::new();
        for (&store_idx, term_indices) in &event_groups {
            let len = match &vals[term_indices[0]] {
                Vals::Events { values, .. } => values.len(),
                _ => unreachable!(),
            };
            let mut valid = 0u64;
            let mut matched = None;
            for ev_idx in 0..len {
                let mut any_nan = false;
                let mut all_pass = true;
                for &ti in term_indices {
                    let x = match &vals[ti] {
                        Vals::Events { values, .. } => values[ev_idx],
                        _ => unreachable!(),
                    };
                    if x.is_nan() {
                        any_nan = true;
                        break;
                    }
                    if !self.terms[ti].matches(x) {
                        all_pass = false;
                    }
                }
                if any_nan {
                    continue;
                }
                valid += 1;
                if all_pass && matched.is_none() {
                    matched = Some(ev_idx);
                }
            }
            if valid == 0 {
                // No valid event in this store this tick -> nothing can be judged.
                return Ok(None);
            }
            event_valid_counts.insert(store_idx, valid);
            event_matched_idx.insert(store_idx, matched);
        }
        let events_ok = event_matched_idx.values().all(Option::is_some);

        // 3. Collect per-entity terms (`EachComp` and `EachDerived`, grouped by derived name).
        let mut comp_terms: Vec<usize> = Vec::new();
        let mut derived_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (ti, v) in vals.iter().enumerate() {
            match v {
                Vals::EachComp(_) => comp_terms.push(ti),
                Vals::EachDerived { name, .. } => {
                    derived_groups.entry(name.clone()).or_default().push(ti);
                }
                Vals::All(_) | Vals::Events { .. } => {}
            }
        }

        let build_values = |chosen: &BTreeMap<usize, ExactNum>| -> serde_json::Map<String, Value> {
            self.terms
                .iter()
                .enumerate()
                .map(|(ti, t)| (t.ch.path.clone(), chosen[&ti].to_json()))
                .collect()
        };

        if !comp_terms.is_empty() || !derived_groups.is_empty() {
            // Candidate entities: keys from the first entity-bearing term, intersected with all others.
            let mut entities: Vec<Entity> = if let Some(&first_ti) = comp_terms.first() {
                match &vals[first_ti] {
                    Vals::EachComp(m) => m.keys().copied().collect(),
                    _ => unreachable!(),
                }
            } else {
                let first_ti = derived_groups.values().next().unwrap()[0];
                match &vals[first_ti] {
                    Vals::EachDerived { by_entity, .. } => by_entity.keys().copied().collect(),
                    _ => unreachable!(),
                }
            };
            entities.retain(|e| {
                comp_terms.iter().all(|&ti| match &vals[ti] {
                    Vals::EachComp(m) => m.get(e).is_some_and(|x| !x.is_nan()),
                    _ => unreachable!(),
                }) && derived_groups.values().all(|tis| match &vals[tis[0]] {
                    Vals::EachDerived { by_entity, .. } => by_entity
                        .get(e)
                        .is_some_and(|vs| vs.iter().any(|x| !x.is_nan())),
                    _ => unreachable!(),
                })
            });

            for e in entities {
                self.samples += 1;
                if !all_ok || !events_ok {
                    continue;
                }
                let mut chosen: BTreeMap<usize, ExactNum> = BTreeMap::new();
                for (ti, v) in vals.iter().enumerate() {
                    if let Vals::All(x) = v {
                        chosen.insert(ti, *x);
                    }
                }
                for (&store_idx, term_indices) in &event_groups {
                    let ev_idx = event_matched_idx[&store_idx].unwrap();
                    for &ti in term_indices {
                        if let Vals::Events { values, .. } = &vals[ti] {
                            chosen.insert(ti, values[ev_idx]);
                        }
                    }
                }
                let mut entity_ok = true;
                for &ti in &comp_terms {
                    let x = match &vals[ti] {
                        Vals::EachComp(m) => m[&e],
                        _ => unreachable!(),
                    };
                    if !self.terms[ti].matches(x) {
                        entity_ok = false;
                        break;
                    }
                    chosen.insert(ti, x);
                }
                if !entity_ok {
                    continue;
                }
                for term_indices in derived_groups.values() {
                    let vs = match &vals[term_indices[0]] {
                        Vals::EachDerived { by_entity, .. } => &by_entity[&e],
                        _ => unreachable!(),
                    };
                    let hit_val = vs.iter().copied().find(|&x| {
                        !x.is_nan() && term_indices.iter().all(|&ti| self.terms[ti].matches(x))
                    });
                    match hit_val {
                        Some(x) => {
                            for &ti in term_indices {
                                chosen.insert(ti, x);
                            }
                        }
                        None => {
                            entity_ok = false;
                            break;
                        }
                    }
                }
                if entity_ok {
                    return Ok(Some(json!({
                        "entity": e.index,
                        "values": build_values(&chosen),
                    })));
                }
            }
            return Ok(None);
        }

        // 4. Event-stream terms (when no per-entity component or derived term is present).
        if !event_groups.is_empty() {
            if event_groups.len() == 1 {
                let (&store_idx, _) = event_groups.iter().next().unwrap();
                self.samples += event_valid_counts[&store_idx];
            } else {
                self.samples += 1;
            }
            if !all_ok || !events_ok {
                return Ok(None);
            }
            let mut chosen: BTreeMap<usize, ExactNum> = BTreeMap::new();
            for (ti, v) in vals.iter().enumerate() {
                if let Vals::All(x) = v {
                    chosen.insert(ti, *x);
                }
            }
            for (&store_idx, term_indices) in &event_groups {
                let ev_idx = event_matched_idx[&store_idx].unwrap();
                for &ti in term_indices {
                    if let Vals::Events { values, .. } = &vals[ti] {
                        chosen.insert(ti, values[ev_idx]);
                    }
                }
            }
            return Ok(Some(json!({
                "entity": Value::Null,
                "values": build_values(&chosen),
            })));
        }

        // 5. Global / resource-only terms.
        self.samples += 1;
        if !all_ok {
            return Ok(None);
        }
        let mut chosen: BTreeMap<usize, ExactNum> = BTreeMap::new();
        for (ti, v) in vals.iter().enumerate() {
            if let Vals::All(x) = v {
                chosen.insert(ti, *x);
            }
        }
        Ok(Some(json!({
            "entity": Value::Null,
            "values": build_values(&chosen),
        })))
    }

    /// True iff violating ticks are within `budget` **and** at least one sample was judged.
    #[inline]
    pub fn pass(&self) -> bool {
        self.violations <= self.d.budget && self.samples > 0
    }

    /// True iff violating ticks already exceed `budget`.
    #[inline]
    pub fn over_budget(&self) -> bool {
        self.violations > self.d.budget
    }

    /// Machine-readable report JSON (`{detector, when, violating_ticks, budget, samples, pass, first, [why]}`).
    pub fn report(&self) -> Value {
        let mut r = json!({
            "detector": self.d.name,
            "when": self.d.when,
            "violating_ticks": self.violations,
            "budget": self.d.budget,
            "samples": self.samples,
            "pass": self.pass(),
            "first": self.first,
        });
        if self.samples == 0 {
            let unreported: Vec<&str> = self
                .terms
                .iter()
                .filter_map(|t| t.ch.derived())
                .filter(|n| !self.reported.contains(*n))
                .collect();
            r["why"] = json!(if unreported.is_empty() {
                "nothing was judged: no entity or event had a value for every term on any checked tick (empty `[*]`, or run ended before `from_tick`)".to_string()
            } else {
                format!(
                    "nothing was judged: no system reported derived {unreported:?} (reported: {:?})",
                    self.reported
                )
            });
        }
        r
    }
}

/// Whole-run statistical expectation (`[[sim.expect]]`): checks a channel's
/// `max`, `min`, `mean`, or value `at` a game-seconds timestamp against
/// inclusive `below` and/or `above` bounds.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    pub channel: String,
    /// `"max"`, `"min"`, `"mean"`, or `"at"`.
    pub stat: String,
    #[serde(default)]
    pub at: Option<f64>,
    #[serde(default)]
    pub below: Option<f64>,
    #[serde(default)]
    pub above: Option<f64>,
    #[serde(default)]
    pub from_tick: u64,
    #[serde(default)]
    pub name: Option<String>,
}

/// Stateful runtime evaluator for an [`Expect`].
pub struct Expecting {
    pub e: Expect,
    ch: Channel,
    best: Option<(ExactNum, u64, usize)>,
    sum: f64,
    n: u64,
}

impl Expecting {
    /// Validates `e` and resolves `e.channel` against `sim`'s schema before tick 0.
    pub fn new(e: Expect, sim: &Sim) -> Result<Self, Error> {
        let bad = |m: String| Error::path(format!("[[sim.expect]] {}: {m}", e.channel));
        match e.stat.as_str() {
            "max" | "min" | "mean" => {
                if e.at.is_some() {
                    return Err(bad("`at` is only valid when `stat = \"at\"`".into()));
                }
            }
            "at" => match e.at {
                Some(t) if t.is_finite() && t >= 0.0 => {}
                Some(t) => return Err(bad(format!("`at` must be finite and >= 0.0, got {t}"))),
                None => return Err(bad("`stat = \"at\"` requires `at` (game seconds)".into())),
            },
            s => {
                return Err(bad(format!(
                    "unknown stat `{s}` (expected `max`, `min`, `mean`, or `at`)"
                )));
            }
        }
        for (label, val) in [("below", e.below), ("above", e.above)] {
            if let Some(x) = val
                && !x.is_finite()
            {
                return Err(bad(format!("`{label}` must be finite, got {x}")));
            }
        }
        if e.below.is_none() && e.above.is_none() {
            return Err(bad(
                "requires `below` and/or `above` (an unbounded check cannot fail)".into(),
            ));
        }
        if let (Some(above), Some(below)) = (e.above, e.below)
            && above > below
        {
            return Err(bad(format!("`above` ({above}) exceeds `below` ({below})")));
        }
        let ch = Channel::resolve(&sim.world, &e.channel).map_err(|m| bad(m.message))?;
        if e.stat == "at" && ch.all {
            return Err(bad(
                "`stat = \"at\"` requires a single-value channel (resource, single entity `comp[0].field`, or vector element), not `[*]` or `derived.*`"
                    .into(),
            ));
        }
        Ok(Self {
            e,
            ch,
            best: None,
            sum: 0.0,
            n: 0,
        })
    }

    /// Canonical expectation name (`name` or `<channel>.<stat>`).
    pub fn name(&self) -> String {
        self.e
            .name
            .clone()
            .unwrap_or_else(|| format!("{}.{}", self.e.channel, self.e.stat))
    }

    /// Samples `sim` after a tick.
    pub fn check(&mut self, sim: &Sim) -> Result<(), Error> {
        let tick = sim.tick();
        if tick < self.e.from_tick || (self.e.stat == "at" && self.best.is_some()) {
            return Ok(());
        }
        if self.e.stat == "at" {
            let at = self.e.at.unwrap_or(0.0);
            let eps = if at > 0.0 {
                min_f64(1e-9, at * 0.25)
            } else {
                0.0
            };
            if sim.try_elapsed()? + eps < at {
                return Ok(());
            }
        }
        let s = self.ch.sample_exact_sim(sim)?;
        for (k, &x) in s.iter().enumerate().filter(|(_, x)| x.is_finite()) {
            let take = match (self.e.stat.as_str(), self.best) {
                (_, None) => true,
                ("max", Some((b, ..))) => x.cmp_exact(b) == Some(Ordering::Greater),
                ("min", Some((b, ..))) => x.cmp_exact(b) == Some(Ordering::Less),
                _ => false,
            };
            if take {
                self.best = Some((x, tick, k));
            }
            self.sum += x.as_f64();
            self.n += 1;
        }
        Ok(())
    }

    /// Returns `(computed_value, report_json)`; fails when zero samples were observed.
    pub fn report(&self) -> (Option<f64>, Value) {
        let exact_value = match self.e.stat.as_str() {
            "mean" => (self.n > 0).then(|| ExactNum::Float(self.sum / (self.n as f64))),
            _ => self.best.map(|(v, _, _)| v),
        };
        let pass = exact_value.is_some_and(|v| {
            self.e.below.is_none_or(|b| {
                matches!(
                    v.cmp_exact(ExactNum::Float(b)),
                    Some(Ordering::Less | Ordering::Equal)
                )
            }) && self.e.above.is_none_or(|a| {
                matches!(
                    v.cmp_exact(ExactNum::Float(a)),
                    Some(Ordering::Greater | Ordering::Equal)
                )
            })
        });
        let value_f64 = exact_value.map(ExactNum::as_f64);
        let mut r = json!({
            "name": self.name(),
            "channel": self.e.channel,
            "stat": self.e.stat,
            "value": exact_value.map_or(Value::Null, ExactNum::to_json),
            "below": self.e.below,
            "above": self.e.above,
            "samples": self.n,
            "pass": pass,
        });
        if let (Some((_, tick, entity)), false) = (self.best, self.e.stat == "mean") {
            r["tick"] = json!(tick);
            r["entity"] = json!(entity);
        }
        if exact_value.is_none() {
            r["why"] = json!(if self.e.stat == "at" {
                "run ended before `at`, or channel had no finite sample then"
            } else {
                "channel had no finite sample on any checked tick (zero samples fails)"
            });
        }
        (value_f64, r)
    }
}
