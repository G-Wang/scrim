//! Deterministic seeded input monkey fuzzer and reproducer shrinker
//! (`ddmin` + binary-search hold shortening + timeline packing).
//!
//! Generates realistic, schema-valid input units — taps, holds, analog sticks,
//! cursor positions, delta motion/wheel bursts, chords, mashing bursts, long
//! pauses, and schema-bounded typed reflected commands — using pure integer and
//! deterministic `scrim_math` arithmetic over [`Rng`] so the exact same seed
//! yields bit-identical input streams across `x86_64` and `arm64`.

use crate::commands::Command;
use crate::input_script::Script;
use crate::sim::InputEvent;
use crate::{Error, Value};
use scrim_math::dmath::{clamp, clamp_f64, max, max_f64};
use scrim_math::rng::Rng;
use scrim_math::spatial::quat_from_rotation_y;
use std::collections::{BTreeMap, BTreeSet};

/// Reflected command field metadata used to synthesize schema-valid command payloads.
#[derive(Clone, Debug, PartialEq)]
pub struct CmdField {
    pub name: String,
    pub ty: String,
    pub range: Option<(Option<f64>, Option<f64>)>,
    /// Lossless integer range bounds parsed directly from JSON integers when
    /// available so `i64`/`u64` bounds above `2^53` never lose precision.
    pub int_range: Option<(Option<i128>, Option<i128>)>,
    pub variants: Vec<String>,
}

/// Largest integer magnitude (`2^24 = 16_777_216`) representable losslessly in `f32`.
///
/// [`Target::DeltaInt`] falls back to `[-1, 1]` outside `[-EXACT_F32_INT_LIMIT, EXACT_F32_INT_LIMIT]`
/// so every sampled integer action value survives `f32` transport without rounding.
pub const EXACT_F32_INT_LIMIT: i32 = 1 << 24;

/// One fuzzable input target declared by a game or its `describe()` schema.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// Level button held at `1.0` for `hold` ticks, then released to `0.0`.
    Button(String),
    /// Analog level axis held in `[lo, hi]` for `hold` ticks, then returned to `0.0`.
    Axis { action: String, lo: f32, hi: f32 },
    /// Normalized cursor coordinate in `[0.0, 1.0]` (persistent level).
    Cursor(String),
    /// Per-tick delta impulse in `[lo, hi]` (rounded to 3 decimal places for compact defaults).
    Delta { action: String, lo: f32, hi: f32 },
    /// Per-tick discrete integer delta impulse sampled uniformly over inclusive `[lo, hi]`.
    ///
    /// Bounds must satisfy `-EXACT_F32_INT_LIMIT <= lo <= hi <= EXACT_F32_INT_LIMIT`; invalid
    /// bounds fall back to `[-1, 1]`. When `lo == hi`, emits `lo as f32` without advancing RNG.
    DeltaInt { action: String, lo: i32, hi: i32 },
    /// Per-tick continuous `f32` delta impulse in `[lo, hi]` preserving full `f32` precision
    /// (without `round3` quantization).
    ///
    /// Bounds must be finite with `lo <= hi`; invalid bounds fall back to `[-1.0, 1.0]`.
    /// When `lo == hi`, emits `lo` without advancing RNG.
    DeltaExact { action: String, lo: f32, hi: f32 },
    /// Command bound with a fixed JSON payload.
    Command { name: String, data: Value },
    /// Reflected command whose payload fields are sampled deterministically within declared bounds.
    TypedCommand { name: String, fields: Vec<CmdField> },
}

/// One generated input action unit before expansion into raw [`InputEvent`] / [`Command`] logs.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    Press {
        action: String,
        hold: u64,
    },
    /// `hold`: return to `0.0` after `hold` ticks (analog axis); `None`: persistent cursor or 1-tick delta.
    Set {
        action: String,
        value: f32,
        hold: Option<u64>,
    },
    Command {
        name: String,
        data: Value,
    },
}

/// One scheduled input unit emitted by [`generate`] and shrunk by [`ddmin`] / [`shorten_holds`].
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub tick: u64,
    pub act: Act,
}

impl Event {
    /// Hold duration in ticks (`0` when this unit has no hold to shorten).
    #[inline]
    pub fn hold(&self) -> u64 {
        match &self.act {
            Act::Press { hold, .. }
            | Act::Set {
                hold: Some(hold), ..
            } => *hold,
            _ => 0,
        }
    }

    /// Returns a copy of this event with its hold duration clamped to `h.max(1)`.
    pub fn with_hold(&self, h: u64) -> Self {
        let mut e = self.clone();
        match &mut e.act {
            Act::Press { hold, .. }
            | Act::Set {
                hold: Some(hold), ..
            } => *hold = h.max(1),
            _ => {}
        }
        e
    }

    fn action(&self) -> &str {
        match &self.act {
            Act::Press { action, .. } | Act::Set { action, .. } => action,
            Act::Command { name, .. } => name,
        }
    }
}

/// Generation parameters controlling duration, cadence, and burst probability.
#[derive(Clone, Debug)]
pub struct Params {
    pub ticks: u64,
    pub tick_hz: u32,
    /// Average events per game second.
    pub rate: f32,
    /// Probability `[0.0, 1.0]` that a step triggers a mashing burst.
    pub burst: f32,
}

#[inline]
fn round3(v: f32) -> f32 {
    let scaled = v * 1000.0;
    if !scaled.is_finite() {
        return if v == 0.0 { 0.0 } else { v };
    }
    let r = scaled.round() / 1000.0;
    if r == 0.0 { 0.0 } else { r }
}

/// Uniform integer in `[0, n)` (`n > 0`) via exact rejection sampling over `u64`.
fn below_u64(rng: &mut Rng, n: u64) -> u64 {
    debug_assert!(n > 0);
    let threshold = n.wrapping_neg() % n;
    loop {
        let v = rng.next_u64();
        if v >= threshold {
            return v % n;
        }
    }
}

fn int_bounds(
    range: Option<(Option<f64>, Option<f64>)>,
    int_range: Option<(Option<i128>, Option<i128>)>,
    tmin: i128,
    tmax: i128,
    dlo: i128,
    dhi: i128,
) -> (i128, i128) {
    let to_i128_ceil = |x: f64| -> i128 {
        let c = clamp_f64(x.ceil(), tmin as f64, tmax as f64);
        (c as i128).clamp(tmin, tmax)
    };
    let to_i128_floor = |x: f64| -> i128 {
        let c = clamp_f64(x.floor(), tmin as f64, tmax as f64);
        (c as i128).clamp(tmin, tmax)
    };
    let lo_bound = int_range.and_then(|(a, _)| a).or_else(|| {
        range
            .and_then(|(a, _)| a)
            .filter(|x| x.is_finite())
            .map(to_i128_ceil)
    });
    let hi_bound = int_range.and_then(|(_, b)| b).or_else(|| {
        range
            .and_then(|(_, b)| b)
            .filter(|x| x.is_finite())
            .map(to_i128_floor)
    });

    let (mut lo, mut hi) = match (lo_bound, hi_bound) {
        (Some(a), Some(b)) => (a, b),
        (Some(a), None) => (a, a.saturating_add((dhi - dlo).max(16))),
        (None, Some(b)) => (b.saturating_sub((dhi - dlo).max(16)), b),
        (None, None) => (dlo, dhi),
    };
    lo = lo.clamp(tmin, tmax);
    hi = hi.clamp(tmin, tmax);
    if hi < lo {
        hi = lo;
    }
    (lo, hi)
}

fn float_bounds(range: Option<(Option<f64>, Option<f64>)>, dlo: f64, dhi: f64) -> (f64, f64) {
    let fin = |v: Option<f64>| v.filter(|x| x.is_finite());
    let span = max_f64((dhi - dlo).abs(), 1.0);
    let (lo, mut hi) = match (
        fin(range.and_then(|(a, _)| a)),
        fin(range.and_then(|(_, b)| b)),
    ) {
        (Some(a), Some(b)) => (a, b),
        (Some(a), None) => {
            let b = a + span;
            (a, if b.is_finite() { b } else { f64::MAX })
        }
        (None, Some(b)) => {
            let a = b - span;
            (if a.is_finite() { a } else { f64::MIN }, b)
        }
        (None, None) => (dlo, dhi),
    };
    if hi < lo {
        hi = lo;
    }
    (lo, hi)
}

fn sample_f32(range: Option<(Option<f64>, Option<f64>)>, rng: &mut Rng) -> Value {
    let (lo, hi) = float_bounds(range, -10.0, 10.0);
    let lim = f64::from(f32::MAX);
    let lo32 = clamp_f64(lo, -lim, lim) as f32;
    let hi32 = max(clamp_f64(hi, -lim, lim) as f32, lo32);
    let raw = rng.range(lo32, hi32);
    let r = round3(raw);
    let v = if r.is_finite() && r >= lo32 && r <= hi32 {
        r
    } else if raw.is_finite() {
        clamp(raw, lo32, hi32)
    } else {
        lo32
    };
    let clean = if v.is_finite() {
        if v == 0.0 { 0.0 } else { f64::from(v) }
    } else {
        0.0
    };
    serde_json::json!(clean)
}

fn sample_f64(range: Option<(Option<f64>, Option<f64>)>, rng: &mut Rng) -> Value {
    let (lo, hi) = float_bounds(range, -10.0, 10.0);
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let raw = if lo == hi {
        lo
    } else if (hi - lo).is_finite() {
        lo + (hi - lo) * u
    } else {
        lo * (1.0 - u) + hi * u
    };
    let raw = clamp_f64(raw, lo, hi);
    let scaled = raw * 1000.0;
    let rounded = if scaled.is_finite() {
        scaled.round() / 1000.0
    } else {
        raw
    };
    let v = if rounded.is_finite() && rounded >= lo && rounded <= hi {
        rounded
    } else if raw.is_finite() {
        raw
    } else {
        lo
    };
    let clean = if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    };
    serde_json::json!(clean)
}

fn sample_int(
    range: Option<(Option<f64>, Option<f64>)>,
    int_range: Option<(Option<i128>, Option<i128>)>,
    tmin: i128,
    tmax: i128,
    dlo: i128,
    dhi: i128,
    rng: &mut Rng,
) -> Value {
    let (lo, hi) = int_bounds(range, int_range, tmin, tmax, dlo, dhi);
    let span = (hi - lo) as u128;
    let pick = if span == 0 {
        0_i128
    } else if span < u128::from(u32::MAX) {
        i128::from(rng.below((span as u32) + 1))
    } else if span == u128::from(u64::MAX) {
        i128::from(rng.next_u64())
    } else {
        i128::from(below_u64(rng, (span as u64) + 1))
    };
    let v = lo + pick;
    if v >= 0 {
        Value::from(v as u64)
    } else {
        Value::from(v as i64)
    }
}

fn sample_value(
    ty: &str,
    range: Option<(Option<f64>, Option<f64>)>,
    int_range: Option<(Option<i128>, Option<i128>)>,
    variants: &[String],
    rng: &mut Rng,
) -> Option<Value> {
    if let Some(inner) = ty.strip_prefix("Option<").and_then(|s| s.strip_suffix('>')) {
        return if rng.f32() < 0.25 {
            Some(Value::Null)
        } else {
            sample_value(inner, range, int_range, variants, rng)
        };
    }
    if let Some(inner) = ty.strip_prefix("Vec<").and_then(|s| s.strip_suffix('>')) {
        let len = rng.below(3) as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(sample_value(inner, range, int_range, variants, rng)?);
        }
        return Some(Value::Array(out));
    }
    if let Some((inner, n)) = ty
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .and_then(|s| s.rsplit_once(';'))
    {
        let count: usize = n.trim().parse().ok()?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(sample_value(inner.trim(), range, int_range, variants, rng)?);
        }
        return Some(Value::Array(out));
    }
    if !variants.is_empty() {
        let idx = rng.below(variants.len() as u32) as usize;
        return Some(Value::String(variants[idx].clone()));
    }
    match ty {
        "bool" => Some(Value::Bool(rng.bool())),
        "u8" => Some(sample_int(
            range,
            int_range,
            0,
            i128::from(u8::MAX),
            0,
            16,
            rng,
        )),
        "u16" => Some(sample_int(
            range,
            int_range,
            0,
            i128::from(u16::MAX),
            0,
            16,
            rng,
        )),
        "u32" => Some(sample_int(
            range,
            int_range,
            0,
            i128::from(u32::MAX),
            0,
            16,
            rng,
        )),
        "u64" => Some(sample_int(
            range,
            int_range,
            0,
            i128::from(u64::MAX),
            0,
            16,
            rng,
        )),
        "i8" => Some(sample_int(
            range,
            int_range,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
            -8,
            8,
            rng,
        )),
        "i16" => Some(sample_int(
            range,
            int_range,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
            -8,
            8,
            rng,
        )),
        "i32" => Some(sample_int(
            range,
            int_range,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            -8,
            8,
            rng,
        )),
        "i64" => Some(sample_int(
            range,
            int_range,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            -8,
            8,
            rng,
        )),
        "f32" => Some(sample_f32(range, rng)),
        "f64" => Some(sample_f64(range, rng)),
        "string" => {
            const WORDS: [&str; 4] = ["", "a", "b", "order"];
            Some(Value::String(WORDS[rng.below(4) as usize].to_string()))
        }
        "Vec2" => Some(Value::Array(
            (0..2).map(|_| sample_f32(range, rng)).collect(),
        )),
        "Vec3" => Some(Value::Array(
            (0..3).map(|_| sample_f32(range, rng)).collect(),
        )),
        "Vec4" => Some(Value::Array(
            (0..4).map(|_| sample_f32(range, rng)).collect(),
        )),
        "IVec2" => Some(Value::Array(
            (0..2)
                .map(|_| {
                    sample_int(
                        range,
                        int_range,
                        i128::from(i32::MIN),
                        i128::from(i32::MAX),
                        -8,
                        8,
                        rng,
                    )
                })
                .collect(),
        )),
        "IVec3" => Some(Value::Array(
            (0..3)
                .map(|_| {
                    sample_int(
                        range,
                        int_range,
                        i128::from(i32::MIN),
                        i128::from(i32::MAX),
                        -8,
                        8,
                        rng,
                    )
                })
                .collect(),
        )),
        "UVec2" => Some(Value::Array(
            (0..2)
                .map(|_| sample_int(range, int_range, 0, i128::from(u32::MAX), 0, 16, rng))
                .collect(),
        )),
        "UVec3" => Some(Value::Array(
            (0..3)
                .map(|_| sample_int(range, int_range, 0, i128::from(u32::MAX), 0, 16, rng))
                .collect(),
        )),
        "Quat" | "SQuat" if range.is_none() => {
            let yaw = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
            let q = quat_from_rotation_y(yaw);
            Some(serde_json::json!([
                f64::from(round3(q.x)),
                f64::from(round3(q.y)),
                f64::from(round3(q.z)),
                f64::from(round3(q.w)),
            ]))
        }
        "Quat" | "SQuat" => Some(Value::Array(
            (0..4).map(|_| sample_f32(range, rng)).collect(),
        )),
        "entity" => Some(serde_json::json!([0, 0])),
        _ => None,
    }
}

/// Samples a deterministic JSON command payload matching `fields`, declared
/// ranges, and enum variants.
pub fn sample_command_payload(fields: &[CmdField], rng: &mut Rng) -> Value {
    let mut obj = serde_json::Map::new();
    for f in fields {
        if let Some(v) = sample_value(&f.ty, f.range, f.int_range, &f.variants, rng) {
            obj.insert(f.name.clone(), v);
        }
    }
    Value::Object(obj)
}

/// Converts `App::describe()["commands"]` entries into fuzzable
/// [`Target::TypedCommand`] entries, skipping any command name in `skip`.
pub fn targets_from_commands(described: &[Value], skip: &BTreeSet<String>) -> Vec<Target> {
    let parse_int_bound = |v: &Value| -> Option<i128> {
        v.as_u64()
            .map(i128::from)
            .or_else(|| v.as_i64().map(i128::from))
    };
    described
        .iter()
        .filter_map(|c| {
            let name = c["name"].as_str()?;
            if skip.contains(name) {
                return None;
            }
            let fields = c["fields"]
                .as_array()
                .map(|fs| {
                    fs.iter()
                        .filter_map(|f| {
                            let fname = f["name"].as_str()?.to_string();
                            let ty = f["type"].as_str()?.to_string();
                            let range = f.get("range").and_then(|r| r.as_array()).and_then(|a| {
                                (a.len() == 2).then(|| (a[0].as_f64(), a[1].as_f64()))
                            });
                            let int_range =
                                f.get("range").and_then(|r| r.as_array()).and_then(|a| {
                                    if a.len() == 2 {
                                        let lo = parse_int_bound(&a[0]);
                                        let hi = parse_int_bound(&a[1]);
                                        (lo.is_some() || hi.is_some()).then_some((lo, hi))
                                    } else {
                                        None
                                    }
                                });
                            let variants = f
                                .get("variants")
                                .and_then(|v| v.as_array())
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|s| s.as_str().map(String::from))
                                        .collect()
                                })
                                .unwrap_or_default();
                            Some(CmdField {
                                name: fname,
                                ty,
                                range,
                                int_range,
                                variants,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(Target::TypedCommand {
                name: name.to_string(),
                fields,
            })
        })
        .collect()
}

/// Generates a seeded, deterministic sequence of realistic input units over
/// `targets`. Never overlaps holds of the same action.
pub fn generate(targets: &[Target], seed: u64, p: &Params) -> Vec<Event> {
    if targets.is_empty() || p.ticks == 0 {
        return Vec::new();
    }
    let mut rng = Rng::stream(seed, "scrim::monkey");
    let hz = u64::from(p.tick_hz.max(1));
    let rate = if p.rate.is_finite() {
        max(p.rate, 0.01)
    } else {
        1.0
    };
    let burst = if p.burst.is_finite() {
        clamp(p.burst, 0.0, 1.0)
    } else {
        0.0
    };
    let gap = (((hz as f32) / rate) as u32).clamp(1, u32::MAX / 2);
    let hz_u32 = p.tick_hz.clamp(1, u32::MAX / 2);

    let mut busy: BTreeMap<String, u64> = BTreeMap::new();
    let mut out = Vec::new();
    let mut t = 0u64;

    while t < p.ticks {
        let r = rng.f32();
        let at: Vec<u64> = if r < burst {
            // Mashing burst: 3–8 actions 1–2 ticks apart.
            let n = 3 + u64::from(rng.below(6));
            (0..n)
                .map(|i| t.saturating_add(i.saturating_mul(1 + u64::from(rng.below(2)))))
                .collect()
        } else if r < burst + 0.15 {
            // Chord: two inputs on the same tick.
            vec![t, t]
        } else {
            vec![t]
        };

        for tick in at.into_iter().filter(|&x| x < p.ticks) {
            let target = &targets[rng.below(targets.len() as u32) as usize];
            let act = match target {
                Target::Button(a) => {
                    let hold = if rng.f32() < 0.7 {
                        1 + u64::from(rng.below(3))
                    } else {
                        (hz / 4).max(1) + u64::from(rng.below(2 * hz_u32))
                    };
                    Act::Press {
                        action: a.clone(),
                        hold,
                    }
                }
                Target::Axis { action, lo, hi } => {
                    let (a, b) = if lo.is_finite() && hi.is_finite() && lo <= hi {
                        (*lo, *hi)
                    } else {
                        (-1.0, 1.0)
                    };
                    let val = clamp(round3(rng.range(a, b)), a, b);
                    Act::Set {
                        action: action.clone(),
                        value: if val == 0.0 { 0.0 } else { val },
                        hold: Some(1 + u64::from(rng.below(hz_u32))),
                    }
                }
                Target::Cursor(a) => Act::Set {
                    action: a.clone(),
                    value: round3(rng.f32()),
                    hold: None,
                },
                Target::Delta { action, lo, hi } => {
                    let (a, b) = if lo.is_finite() && hi.is_finite() && lo <= hi {
                        (*lo, *hi)
                    } else {
                        (-1.0, 1.0)
                    };
                    let val = clamp(round3(rng.range(a, b)), a, b);
                    Act::Set {
                        action: action.clone(),
                        value: if val == 0.0 { 0.0 } else { val },
                        hold: None,
                    }
                }
                Target::DeltaInt { action, lo, hi } => {
                    let (a, b) = if *lo <= *hi
                        && *lo >= -EXACT_F32_INT_LIMIT
                        && *hi <= EXACT_F32_INT_LIMIT
                    {
                        (*lo, *hi)
                    } else {
                        (-1, 1)
                    };
                    let v = if a == b {
                        a
                    } else {
                        // Span is at most `2 * 2^24 = 2^25 < u32::MAX`, so `span + 1` cannot overflow.
                        let span = (i64::from(b) - i64::from(a)) as u32;
                        (i64::from(a) + i64::from(rng.below(span + 1))) as i32
                    };
                    let vf = v as f32;
                    Act::Set {
                        action: action.clone(),
                        value: if vf == 0.0 { 0.0 } else { vf },
                        hold: None,
                    }
                }
                Target::DeltaExact { action, lo, hi } => {
                    let (a, b) = if lo.is_finite() && hi.is_finite() && lo <= hi {
                        (*lo, *hi)
                    } else {
                        (-1.0, 1.0)
                    };
                    let val = if a == b {
                        a
                    } else {
                        // Uniform 24-bit closed grid `k / (2^24 - 1)` in `[0.0, 1.0]`:
                        // `k == 0` yields exact `a`, `k == 0x00FF_FFFF` yields exact `b`, and
                        // because `2^24 - 1` is odd, any 1-ULP adjacent `f32` pair splits 50/50
                        // with zero tie-collapse while keeping `f64` differences overflow-free
                        // across `[-f32::MAX, f32::MAX]`.
                        const MAX_U24: u32 = (1u32 << 24) - 1;
                        let k = (rng.next_u64() >> 40) as u32;
                        if k == 0 {
                            a
                        } else if k == MAX_U24 {
                            b
                        } else {
                            let u = f64::from(k) / f64::from(MAX_U24);
                            let v = (f64::from(a) + (f64::from(b) - f64::from(a)) * u) as f32;
                            clamp(v, a, b)
                        }
                    };
                    Act::Set {
                        action: action.clone(),
                        value: if val == 0.0 { 0.0 } else { val },
                        hold: None,
                    }
                }
                Target::Command { name, data } => Act::Command {
                    name: name.clone(),
                    data: data.clone(),
                },
                Target::TypedCommand { name, fields } => Act::Command {
                    name: name.clone(),
                    data: sample_command_payload(fields, &mut rng),
                },
            };
            let e = Event { tick, act };
            let key = e.action().to_string();
            if busy.get(&key).is_some_and(|&until| tick <= until) {
                continue;
            }
            let h = e.hold();
            if h > 0 {
                let Some(end) = tick.checked_add(h) else {
                    continue;
                };
                busy.insert(key, end);
            }
            out.push(e);
        }

        t = t.saturating_add(1 + u64::from(rng.below(2 * gap)));
        if rng.f32() < 0.05 {
            t = t.saturating_add(hz.saturating_add(u64::from(rng.below(2 * hz_u32))));
        }
    }
    out.sort_by_key(|e| e.tick);
    out
}

/// Expands monkey [`Event`] units into a [`Script`] (`inputs` + `commands`),
/// stably sorted by tick.
pub fn expand(events: &[Event]) -> Script {
    let mut s = Script::default();
    for e in events {
        match &e.act {
            Act::Press { action, hold } => {
                s.inputs.push(InputEvent {
                    tick: e.tick,
                    action: action.clone(),
                    value: 1.0,
                });
                s.inputs.push(InputEvent {
                    tick: e.tick.saturating_add((*hold).max(1)),
                    action: action.clone(),
                    value: 0.0,
                });
            }
            Act::Set {
                action,
                value,
                hold,
            } => {
                s.inputs.push(InputEvent {
                    tick: e.tick,
                    action: action.clone(),
                    value: if *value == 0.0 { 0.0 } else { *value },
                });
                if let Some(h) = hold {
                    s.inputs.push(InputEvent {
                        tick: e.tick.saturating_add((*h).max(1)),
                        action: action.clone(),
                        value: 0.0,
                    });
                }
            }
            Act::Command { name, data } => {
                s.commands.push(Command {
                    tick: e.tick,
                    from: 0,
                    name: name.clone(),
                    data: data.clone(),
                });
            }
        }
    }
    s.inputs.sort_by_key(|e| e.tick);
    s.commands.sort_by_key(|c| c.tick);
    s
}

fn json_to_toml(v: &Value, path: &str) -> Result<toml::Value, Error> {
    match v {
        Value::Null => Err(Error::path(format!(
            "{path}: TOML cannot encode `null` outside an omitted object field"
        ))),
        Value::Bool(b) => Ok(toml::Value::Boolean(*b)),
        Value::String(s) => Ok(toml::Value::String(s.clone())),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(toml::Value::Integer(i))
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u)
                    .map(toml::Value::Integer)
                    .map_err(|_| Error::path(format!("{path}: integer {u} exceeds TOML i64::MAX")))
            } else if let Some(f) = n.as_f64() {
                if f.is_finite() {
                    Ok(toml::Value::Float(f))
                } else {
                    Err(Error::path(format!("{path}: non-finite float")))
                }
            } else {
                Err(Error::path(format!(
                    "{path}: unsupported JSON number `{n}`"
                )))
            }
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                out.push(json_to_toml(item, &format!("{path}[{i}]"))?);
            }
            Ok(toml::Value::Array(out))
        }
        Value::Object(map) => {
            let mut table = toml::Table::new();
            for (k, val) in map {
                // Reflected `Option<T> = None` fields are omitted so sibling fields survive TOML export.
                if val.is_null() {
                    continue;
                }
                table.insert(k.clone(), json_to_toml(val, &format!("{path}.{k}"))?);
            }
            Ok(toml::Value::Table(table))
        }
    }
}

/// Formats monkey [`Event`] units as compact scenario TOML input lines
/// compatible with [`Script`] deserialization.
///
/// Returns `E-PATH` instead of silently truncating if any tick/hold exceeds
/// TOML's `i64::MAX` range, a scalar value is non-finite, or a command payload
/// contains an unrepresentable TOML value (such as `null` inside an array or an
/// integer above `i64::MAX`). `Option<T> = None` object fields (`Value::Null`)
/// are omitted cleanly so sibling fields remain intact (note: because TOML has
/// no `null` literal, schema-free export assumes `Option<T>` fields default to
/// `None`).
pub fn to_toml(events: &[Event]) -> Result<Vec<toml::Value>, Error> {
    let line = |pairs: Vec<(&str, toml::Value)>| {
        toml::Value::Table(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    };
    let to_i64 = |x: u64, what: &str| -> Result<toml::Value, Error> {
        i64::try_from(x)
            .map(toml::Value::Integer)
            .map_err(|_| Error::path(format!("monkey TOML export: {what} ({x}) exceeds i64::MAX")))
    };
    let mut out = Vec::new();
    for (idx, e) in events.iter().enumerate() {
        let tick_val = to_i64(e.tick, &format!("events[{idx}].tick"))?;
        match &e.act {
            Act::Press { action, hold } => {
                let h = (*hold).max(1);
                let end = e.tick.checked_add(h).ok_or_else(|| {
                    Error::path(format!(
                        "monkey TOML export: events[{idx}] tick+hold overflows u64"
                    ))
                })?;
                let _ = to_i64(end, &format!("events[{idx}] release tick"))?;
                out.push(line(vec![
                    ("tick", tick_val),
                    ("press", toml::Value::String(action.clone())),
                    ("hold", to_i64(h, &format!("events[{idx}].hold"))?),
                ]));
            }
            Act::Set {
                action,
                value,
                hold,
            } => {
                if !value.is_finite() {
                    return Err(Error::path(format!(
                        "monkey TOML export: events[{idx}].value for `{action}` is non-finite"
                    )));
                }
                let v = if *value == 0.0 {
                    0.0
                } else {
                    f64::from(*value)
                };
                out.push(line(vec![
                    ("tick", tick_val),
                    ("action", toml::Value::String(action.clone())),
                    ("value", toml::Value::Float(v)),
                ]));
                if let Some(h) = hold {
                    let end = e.tick.checked_add((*h).max(1)).ok_or_else(|| {
                        Error::path(format!(
                            "monkey TOML export: events[{idx}] release tick overflows u64"
                        ))
                    })?;
                    out.push(line(vec![
                        ("tick", to_i64(end, &format!("events[{idx}] release tick"))?),
                        ("action", toml::Value::String(action.clone())),
                        ("value", toml::Value::Float(0.0)),
                    ]));
                }
            }
            Act::Command { name, data } => {
                let data_toml = json_to_toml(data, &format!("events[{idx}].command({name}).data"))?;
                out.push(line(vec![
                    ("tick", tick_val),
                    ("command", toml::Value::String(name.clone())),
                    ("data", data_toml),
                ]));
            }
        }
    }
    Ok(out)
}

/// Zeller's delta debugging (`ddmin`): shrinks `items` to a 1-minimal sublist
/// for which `fails` still returns `true`, within `budget` predicate evaluations.
pub fn ddmin<T: Clone>(
    items: Vec<T>,
    budget: &mut usize,
    fails: &mut dyn FnMut(&[T]) -> bool,
) -> Vec<T> {
    let mut cur = items;
    if cur.is_empty() || (take_budget(budget) && fails(&[])) {
        return Vec::new();
    }
    let mut n = 2usize;
    while cur.len() >= 2 && *budget > 0 {
        let n_eff = n.min(cur.len());
        let size = cur.len().div_ceil(n_eff);
        let chunks: Vec<Vec<T>> = cur.chunks(size).map(|c| c.to_vec()).collect();
        let mut next = None;

        for c in &chunks {
            if !take_budget(budget) {
                break;
            }
            if fails(c) {
                next = Some((c.clone(), 2));
                break;
            }
        }

        if next.is_none() && chunks.len() > 2 {
            for k in 0..chunks.len() {
                if !take_budget(budget) {
                    break;
                }
                let rest: Vec<T> = chunks
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != k)
                    .flat_map(|(_, c)| c.iter().cloned())
                    .collect();
                if fails(&rest) {
                    next = Some((rest, (n_eff - 1).max(2)));
                    break;
                }
            }
        }

        match next {
            Some((c, m)) => {
                cur = c;
                n = m;
            }
            None if n_eff >= cur.len() => break,
            None => n = (n_eff * 2).min(cur.len()),
        }
    }
    cur
}

#[inline]
fn take_budget(budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    true
}

/// Binary-searches every hold duration in `events` down to the shortest hold
/// (`>= 1`) for which `fails` still returns `true`, within `budget` evaluations.
pub fn shorten_holds(
    mut events: Vec<Event>,
    budget: &mut usize,
    fails: &mut dyn FnMut(&[Event]) -> bool,
) -> Vec<Event> {
    for k in 0..events.len() {
        let h = events[k].hold();
        if h <= 1 || *budget == 0 {
            continue;
        }
        let mut hi = h;
        let mut try_hold = |events: &[Event], x: u64, budget: &mut usize| -> bool {
            if !take_budget(budget) {
                return false;
            }
            let mut candidate = events.to_vec();
            candidate[k] = candidate[k].with_hold(x);
            fails(&candidate)
        };
        if try_hold(&events, 1, budget) {
            hi = 1;
        } else {
            let mut lo = 1u64;
            while hi - lo > 1 && *budget > 0 {
                let mid = lo + (hi - lo) / 2;
                if try_hold(&events, mid, budget) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
        events[k] = events[k].with_hold(hi);
    }
    events
}

/// Shifts `events` as early as possible in tick order while preventing hold
/// overlap within normal tick horizons, yielding the shortest tick-horizon
/// reproducer.
///
/// Note: cumulative tick arithmetic saturates at `u64::MAX` if inputs contain
/// near-`u64::MAX` hold durations.
pub fn pack(events: &[Event]) -> Vec<Event> {
    let mut t = 0u64;
    events
        .iter()
        .map(|e| {
            let mut shifted = e.clone();
            shifted.tick = t;
            t = t.saturating_add(e.hold().max(1)).saturating_add(1);
            shifted
        })
        .collect()
}
