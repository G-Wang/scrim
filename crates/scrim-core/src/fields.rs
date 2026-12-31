//! Reflected field codecs for math types (`glam`, `scrim-math`), fixed arrays,
//! growable `Vec<T>`, `Option<T>`, and [`crate::reflect_enum!`].
//!
//! - Vectors and quaternions serialize as JSON arrays (`[x, y, z]`, `[x, y, z, w]`).
//! - `Mat3` and `Mat4` serialize as 9- and 16-element column-major JSON arrays.
//! - `Xform` serializes as `{"basis": [9 floats], "origin": [3 floats]}`.
//! - `Option<T>` serializes as `null` or `T`; binary tags are strictly `0` or `1`.
//! - `Vec<T>` decodes with [`DecodeCtx`] depth, byte-scaled initial capacity,
//!   cumulative heap-byte budget, and cumulative zero-byte work protection.

use crate::Error;
use crate::reflect::{DecodeCtx, Field, Num, dec_json_depth, take_bytes};
use scrim_math::glam::{IVec2, IVec3, Mat3, Mat4, Quat, UVec2, UVec3, Vec2, Vec3, Vec4};
use scrim_math::hash::Fnv1a64;
use scrim_math::spatial::{SQuat, Xform};
use serde_json::Value;
use std::any::TypeId;

/// Byte cap on upfront `Vec::with_capacity` during snapshot and JSON decoding so
/// large element types (`size_of::<T>() >> 1`) cannot trigger upfront allocation spikes.
const INITIAL_ALLOC_BYTES: usize = 64 * 1024;

#[inline]
fn initial_vec_cap<T>(requested: usize) -> usize {
    INITIAL_ALLOC_BYTES
        .checked_div(std::mem::size_of::<T>())
        .map_or(0, |cap| requested.min(cap))
}

macro_rules! impl_float_vec_field {
    ($($t:ty, $name:literal, $n:literal, |$s:ident| $to:expr, |$a:ident| $from:expr);* $(;)?) => {$(
        impl Field for $t {
            const MIN_BYTES: usize = $n * f32::MIN_BYTES;
            const NUMERIC: bool = true;
            const MIN: f64 = f32::MIN as f64;
            const MAX: f64 = f32::MAX as f64;

            fn ty() -> String {
                $name.into()
            }
            fn to_json(&self) -> Value {
                let $s = self;
                ($to as [f32; $n]).to_json()
            }
            fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
                let $a = <[f32; $n]>::from_json_with(v, depth_left)
                    .map_err(|e| e.with_prefix($name))?;
                Ok($from)
            }
            fn put(&self, out: &mut Vec<u8>) {
                let $s = self;
                ($to as [f32; $n]).put(out);
            }
            fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
                let $a = <[f32; $n]>::take_with(input, ctx)?;
                Ok($from)
            }
            fn hash_into(&self, h: &mut Fnv1a64) {
                let $s = self;
                for x in $to as [f32; $n] {
                    h.write_f32(x);
                }
            }
            fn finite(&self) -> bool {
                let $s = self;
                ($to as [f32; $n]).iter().all(|x| x.is_finite())
            }
            fn numbers(&self, each: &mut dyn FnMut(Num)) {
                let $s = self;
                for x in $to as [f32; $n] {
                    each(Num::F32(x));
                }
            }
        }
    )*};
}

impl_float_vec_field!(
    Vec2, "Vec2", 2, |s| s.to_array(), |a| Vec2::from_array(a);
    Vec3, "Vec3", 3, |s| s.to_array(), |a| Vec3::from_array(a);
    Vec4, "Vec4", 4, |s| s.to_array(), |a| Vec4::from_array(a);
    Quat, "Quat", 4, |s| s.to_array(), |a| Quat::from_array(a);
    SQuat, "SQuat", 4, |s| [s.x, s.y, s.z, s.w], |a| SQuat::new(a[0], a[1], a[2], a[3]);
    Mat3, "Mat3", 9, |s| s.to_cols_array(), |a| Mat3::from_cols_array(&a);
    Mat4, "Mat4", 16, |s| s.to_cols_array(), |a| Mat4::from_cols_array(&a);
);

macro_rules! impl_int_vec_field {
    ($($t:ty, $elem:ty, $name:literal, $n:literal);* $(;)?) => {$(
        impl Field for $t {
            const MIN_BYTES: usize = $n * <$elem as Field>::MIN_BYTES;
            const NUMERIC: bool = true;
            const IS_INT: bool = true;
            const MIN: f64 = <$elem>::MIN as f64;
            const MAX: f64 = <$elem>::MAX as f64;
            const INT_MIN: i128 = <$elem>::MIN as i128;
            const INT_MAX: i128 = <$elem>::MAX as i128;

            fn ty() -> String {
                $name.into()
            }
            fn to_json(&self) -> Value {
                self.to_array().to_json()
            }
            fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
                let arr = <[$elem; $n]>::from_json_with(v, depth_left)
                    .map_err(|e| e.with_prefix($name))?;
                Ok(Self::from_array(arr))
            }
            fn put(&self, out: &mut Vec<u8>) {
                self.to_array().put(out);
            }
            fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
                <[$elem; $n]>::take_with(input, ctx).map(Self::from_array)
            }
            fn hash_into(&self, h: &mut Fnv1a64) {
                self.to_array().hash_into(h);
            }
            fn numbers(&self, each: &mut dyn FnMut(Num)) {
                for x in self.to_array() {
                    each(Num::Int(i128::from(x)));
                }
            }
        }
    )*};
}

impl_int_vec_field!(
    IVec2, i32, "IVec2", 2;
    IVec3, i32, "IVec3", 3;
    UVec2, u32, "UVec2", 2;
    UVec3, u32, "UVec3", 3;
);

impl Field for Xform {
    const MIN_BYTES: usize = Mat3::MIN_BYTES + Vec3::MIN_BYTES;
    const NUMERIC: bool = true;
    const MIN: f64 = f32::MIN as f64;
    const MAX: f64 = f32::MAX as f64;

    fn ty() -> String {
        "Xform".into()
    }
    fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("basis".into(), self.basis.to_json());
        map.insert("origin".into(), self.origin.to_json());
        Value::Object(map)
    }
    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
        let next_depth = dec_json_depth(depth_left)?;
        let obj = v.as_object().ok_or_else(|| {
            Error::path(format!(
                "Xform: expected JSON object {{\"basis\", \"origin\"}}, got {v}"
            ))
        })?;
        for k in obj.keys() {
            if k != "basis" && k != "origin" {
                return Err(Error::path(format!(
                    "Xform: unknown key `{k}` (valid keys: basis, origin)"
                )));
            }
        }
        let basis = match obj.get("basis") {
            Some(bv) => {
                Mat3::from_json_with(bv, next_depth).map_err(|e| e.with_prefix("Xform.basis"))?
            }
            None => Mat3::IDENTITY,
        };
        let origin = match obj.get("origin") {
            Some(ov) => {
                Vec3::from_json_with(ov, next_depth).map_err(|e| e.with_prefix("Xform.origin"))?
            }
            None => Vec3::ZERO,
        };
        Ok(Xform::new(basis, origin))
    }
    fn put(&self, out: &mut Vec<u8>) {
        self.basis.put(out);
        self.origin.put(out);
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        let basis = Mat3::take_with(input, ctx)?;
        let origin = Vec3::take_with(input, ctx)?;
        Ok(Xform::new(basis, origin))
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        self.basis.hash_into(h);
        self.origin.hash_into(h);
    }
    fn finite(&self) -> bool {
        self.basis.finite() && self.origin.finite()
    }
    fn numbers(&self, each: &mut dyn FnMut(Num)) {
        self.basis.numbers(each);
        self.origin.numbers(each);
    }
}

impl<T: Field + Default, const N: usize> Field for [T; N] {
    const MIN_BYTES: usize = N.saturating_mul(T::MIN_BYTES);
    const ZERO_BYTE_UNITS: usize = if Self::MIN_BYTES == 0 {
        let per = if T::ZERO_BYTE_UNITS == 0 {
            1
        } else {
            T::ZERO_BYTE_UNITS
        };
        let total = N.saturating_mul(per);
        if total == 0 { 1 } else { total }
    } else {
        0
    };
    const NUMERIC: bool = T::NUMERIC;
    const IS_INT: bool = T::IS_INT;
    const MIN: f64 = T::MIN;
    const MAX: f64 = T::MAX;
    const INT_MIN: i128 = T::INT_MIN;
    const INT_MAX: i128 = T::INT_MAX;
    const NESTED: bool = T::NESTED;

    fn ty() -> String {
        format!("[{}; {N}]", T::ty())
    }
    fn variants() -> &'static [&'static str] {
        T::variants()
    }
    fn subfields() -> &'static [crate::FieldInfo] {
        T::subfields()
    }
    fn schema_with(seen: &mut Vec<TypeId>) -> String {
        format!("[{}; {N}]", T::schema_with(seen))
    }
    fn describe_schema_with(seen: &mut Vec<TypeId>) -> String {
        format!("[{}; {N}]", T::describe_schema_with(seen))
    }
    fn hash_schema_with(h: &mut Fnv1a64, visited: &mut std::collections::BTreeMap<TypeId, u64>) {
        h.write_u8(4);
        h.write_u64(N as u64);
        T::hash_schema_with(h, visited);
    }
    fn to_json(&self) -> Value {
        Value::Array(self.iter().map(Field::to_json).collect())
    }
    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
        let next_depth = dec_json_depth(depth_left)?;
        let a = v.as_array().filter(|a| a.len() == N).ok_or_else(|| {
            Error::path(format!("expected an array of {N} `{}`, got {v}", T::ty()))
        })?;
        let mut out = std::array::from_fn(|_| T::default());
        for (idx, (o, x)) in out.iter_mut().zip(a).enumerate() {
            *o = T::from_json_with(x, next_depth).map_err(|e| e.with_prefix(format!("[{idx}]")))?;
        }
        Ok(out)
    }
    fn put(&self, out: &mut Vec<u8>) {
        for x in self {
            x.put(out);
        }
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        if N == 0 {
            return Ok(std::array::from_fn(|_| T::default()));
        }
        ctx.with_depth(|ctx| {
            let mut decode = |ctx: &mut DecodeCtx| -> Result<Self, Error> {
                let mut out = std::array::from_fn(|_| T::default());
                for o in &mut out {
                    *o = T::take_with(input, ctx)?;
                }
                Ok(out)
            };
            if T::MIN_BYTES == 0 {
                let needed = N.saturating_mul(T::ZERO_BYTE_UNITS.max(1));
                ctx.with_precharged_zero_byte(needed, decode)
            } else {
                decode(ctx)
            }
        })
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        for x in self {
            x.hash_into(h);
        }
    }
    fn finite(&self) -> bool {
        self.iter().all(Field::finite)
    }
    fn numbers(&self, each: &mut dyn FnMut(Num)) {
        for x in self {
            x.numbers(each);
        }
    }
    fn holds_ranges_with(seen: &mut Vec<TypeId>) -> bool {
        T::holds_ranges_with(seen)
    }
    fn range_fault(&self) -> Option<String> {
        if !T::NESTED {
            return None;
        }
        self.iter()
            .enumerate()
            .find_map(|(k, x)| x.range_fault().map(|w| format!("[{k}].{w}")))
    }
}

impl<T: Field> Field for Vec<T> {
    const MIN_BYTES: usize = u32::MIN_BYTES;
    const NUMERIC: bool = T::NUMERIC;
    const IS_INT: bool = T::IS_INT;
    const MIN: f64 = T::MIN;
    const MAX: f64 = T::MAX;
    const INT_MIN: i128 = T::INT_MIN;
    const INT_MAX: i128 = T::INT_MAX;
    const NESTED: bool = T::NESTED;

    fn ty() -> String {
        format!("Vec<{}>", T::ty())
    }
    fn variants() -> &'static [&'static str] {
        T::variants()
    }
    fn subfields() -> &'static [crate::FieldInfo] {
        T::subfields()
    }
    fn schema_with(seen: &mut Vec<TypeId>) -> String {
        format!("Vec<{}>", T::schema_with(seen))
    }
    fn describe_schema_with(seen: &mut Vec<TypeId>) -> String {
        format!("Vec<{}>", T::describe_schema_with(seen))
    }
    fn hash_schema_with(h: &mut Fnv1a64, visited: &mut std::collections::BTreeMap<TypeId, u64>) {
        h.write_u8(5);
        T::hash_schema_with(h, visited);
    }
    fn to_json(&self) -> Value {
        Value::Array(self.iter().map(Field::to_json).collect())
    }
    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
        let next_depth = dec_json_depth(depth_left)?;
        let a = v.as_array().ok_or_else(|| {
            Error::path(format!("expected a JSON array of `{}`, got {v}", T::ty()))
        })?;
        let mut out = Vec::with_capacity(initial_vec_cap::<T>(a.len()));
        for (idx, x) in a.iter().enumerate() {
            out.push(
                T::from_json_with(x, next_depth).map_err(|e| e.with_prefix(format!("[{idx}]")))?,
            );
        }
        Ok(out)
    }
    fn put(&self, out: &mut Vec<u8>) {
        let len = u32::try_from(self.len()).expect("E-SNAPSHOT: Vec length exceeds u32::MAX");
        len.put(out);
        for x in self {
            x.put(out);
        }
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        ctx.with_depth(|ctx| {
            let n = u32::take_with(input, ctx)? as usize;
            let rem_len = input.len();
            let elem_size = std::mem::size_of::<T>();
            let mut decode_items = |ctx: &mut DecodeCtx| -> Result<Self, Error> {
                if elem_size > 0 {
                    let needed_bytes = n.checked_mul(elem_size).ok_or_else(|| {
                        Error::snapshot(format!(
                            "list of {n} `{}` items overflows allocation byte budget",
                            T::ty()
                        ))
                    })?;
                    ctx.charge_alloc(needed_bytes)?;
                }
                let mut out = Vec::with_capacity(initial_vec_cap::<T>(n));
                for _ in 0..n {
                    out.push(T::take_with(input, ctx)?);
                }
                Ok(out)
            };

            match rem_len.checked_div(T::MIN_BYTES) {
                None => {
                    // Charge leaf zero-byte units once for the whole subtree (prevents double-charging).
                    let unit_cost = T::ZERO_BYTE_UNITS.max(1);
                    let needed_units = n.checked_mul(unit_cost).ok_or_else(|| {
                        Error::snapshot(format!(
                            "list of {n} zero-byte `{}` items overflows decode work budget",
                            T::ty()
                        ))
                    })?;
                    ctx.with_precharged_zero_byte(needed_units, decode_items)
                }
                Some(limit) => {
                    if n > limit {
                        return Err(Error::snapshot(format!(
                            "list of {n} `{}` items exceeds safe limit {limit} for {rem_len} remaining bytes",
                            T::ty()
                        )));
                    }
                    decode_items(ctx)
                }
            }
        })
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u64(self.len() as u64);
        for x in self {
            x.hash_into(h);
        }
    }
    fn finite(&self) -> bool {
        self.iter().all(Field::finite)
    }
    fn numbers(&self, each: &mut dyn FnMut(Num)) {
        for x in self {
            x.numbers(each);
        }
    }
    fn holds_ranges_with(seen: &mut Vec<TypeId>) -> bool {
        T::holds_ranges_with(seen)
    }
    fn range_fault(&self) -> Option<String> {
        if !T::NESTED {
            return None;
        }
        self.iter()
            .enumerate()
            .find_map(|(k, x)| x.range_fault().map(|w| format!("[{k}].{w}")))
    }
}

impl<T: Field> Field for Option<T> {
    const MIN_BYTES: usize = 1;
    const NUMERIC: bool = T::NUMERIC;
    const IS_INT: bool = T::IS_INT;
    const MIN: f64 = T::MIN;
    const MAX: f64 = T::MAX;
    const INT_MIN: i128 = T::INT_MIN;
    const INT_MAX: i128 = T::INT_MAX;
    const NESTED: bool = T::NESTED;

    fn ty() -> String {
        format!("Option<{}>", T::ty())
    }
    fn variants() -> &'static [&'static str] {
        T::variants()
    }
    fn subfields() -> &'static [crate::FieldInfo] {
        T::subfields()
    }
    fn schema_with(seen: &mut Vec<TypeId>) -> String {
        format!("Option<{}>", T::schema_with(seen))
    }
    fn describe_schema_with(seen: &mut Vec<TypeId>) -> String {
        format!("Option<{}>", T::describe_schema_with(seen))
    }
    fn hash_schema_with(h: &mut Fnv1a64, visited: &mut std::collections::BTreeMap<TypeId, u64>) {
        h.write_u8(6);
        T::hash_schema_with(h, visited);
    }
    fn to_json(&self) -> Value {
        self.as_ref().map_or(Value::Null, Field::to_json)
    }
    fn from_json_with(v: &Value, depth_left: usize) -> Result<Self, Error> {
        if v.is_null() {
            Ok(None)
        } else {
            let next_depth = dec_json_depth(depth_left)?;
            T::from_json_with(v, next_depth).map(Some)
        }
    }
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            None => out.push(0),
            Some(t) => {
                out.push(1);
                t.put(out);
            }
        }
    }
    fn take_with(input: &mut &[u8], ctx: &mut DecodeCtx) -> Result<Self, Error> {
        match take_bytes(input, 1)?[0] {
            0 => Ok(None),
            1 => ctx.with_depth(|ctx| T::take_with(input, ctx).map(Some)),
            other => Err(Error::snapshot(format!(
                "invalid Option tag {other} (expected 0 or 1)"
            ))),
        }
    }
    fn hash_into(&self, h: &mut Fnv1a64) {
        match self {
            None => h.write_u8(0),
            Some(t) => {
                h.write_u8(1);
                t.hash_into(h);
            }
        }
    }
    fn finite(&self) -> bool {
        self.as_ref().is_none_or(Field::finite)
    }
    fn numbers(&self, each: &mut dyn FnMut(Num)) {
        if let Some(x) = self {
            x.numbers(each);
        }
    }
    fn holds_ranges_with(seen: &mut Vec<TypeId>) -> bool {
        T::holds_ranges_with(seen)
    }
    fn range_fault(&self) -> Option<String> {
        if !T::NESTED {
            return None;
        }
        self.as_ref().and_then(Field::range_fault)
    }
}

/// Declares a C-like enum usable as a reflected [`Field`]: named variants in JSON,
/// first variant is `#[default]`, `u32` discriminant in snapshots and hashes.
///
/// # Examples
/// ```
/// use scrim_core::{Field, reflect_enum};
///
/// reflect_enum! {
///     /// Lifecycle phase of an actor.
///     pub enum Phase { Idle, Active, Cooldown }
/// }
///
/// assert_eq!(Phase::default(), Phase::Idle);
/// assert_eq!(Phase::Active.to_json(), serde_json::json!("Active"));
/// assert_eq!(Phase::from_json(&serde_json::json!("Cooldown")).unwrap(), Phase::Cooldown);
/// assert_eq!(Phase::from_json(&serde_json::json!("Invalid")).unwrap_err().code, "E-PATH");
/// ```
#[macro_export]
macro_rules! reflect_enum {
    (
        $(#[doc = $doc:literal])*
        $vis:vis enum $name:ident {
            $(#[doc = $d0:literal])* $first:ident
            $(, $(#[doc = $dn:literal])* $rest:ident)* $(,)?
        }
    ) => {
        $(#[doc = $doc])*
        #[derive(
            ::core::clone::Clone,
            ::core::marker::Copy,
            ::core::fmt::Debug,
            ::core::default::Default,
            ::core::cmp::PartialEq,
            ::core::cmp::Eq,
            ::core::hash::Hash,
            ::core::cmp::PartialOrd,
            ::core::cmp::Ord,
        )]
        $vis enum $name {
            $(#[doc = $d0])*
            #[default]
            $first,
            $($(#[doc = $dn])* $rest),*
        }

        impl $name {
            pub const VARIANTS: &'static [&'static str] = &[
                ::core::stringify!($first) $(, ::core::stringify!($rest))*
            ];
            const ALL: &'static [$name] = &[
                $name::$first $(, $name::$rest)*
            ];

            /// Zero-based discriminant index matching `VARIANTS`.
            #[inline]
            pub fn discriminant(self) -> u32 {
                Self::ALL
                    .iter()
                    .position(|v| *v == self)
                    .expect("enum variant in ALL") as u32
            }

            /// Canonical variant name as declared in source.
            #[inline]
            pub fn name(self) -> &'static str {
                Self::VARIANTS[self.discriminant() as usize]
            }
        }

        impl $crate::Field for $name {
            const MIN_BYTES: usize = <u32 as $crate::Field>::MIN_BYTES;

            fn ty() -> ::std::string::String {
                ::std::string::String::from(::core::concat!("enum ", ::core::stringify!($name)))
            }
            fn variants() -> &'static [&'static str] {
                Self::VARIANTS
            }
            fn schema_with(_seen: &mut ::std::vec::Vec<::core::any::TypeId>) -> ::std::string::String {
                ::std::format!(
                    "enum {}({})",
                    ::core::stringify!($name),
                    Self::VARIANTS.join("|")
                )
            }
            fn hash_schema_with(
                h: &mut $crate::scrim_math::hash::Fnv1a64,
                _visited: &mut ::std::collections::BTreeMap<::core::any::TypeId, u64>,
            ) {
                h.write_u8(3);
                h.write_str(::core::stringify!($name));
                h.write_u64(Self::VARIANTS.len() as u64);
                for &v in Self::VARIANTS {
                    h.write_str(v);
                }
            }
            fn to_json(&self) -> $crate::Value {
                $crate::Value::String(::std::string::String::from(self.name()))
            }
            fn from_json_with(
                v: &$crate::Value,
                _depth_left: usize,
            ) -> ::core::result::Result<Self, $crate::Error> {
                let s = v.as_str().ok_or_else(|| {
                    $crate::Error::path(::std::format!(
                        "expected a `{}` variant string (one of: {}), got {v}",
                        ::core::stringify!($name),
                        Self::VARIANTS.join(", ")
                    ))
                })?;
                Self::VARIANTS
                    .iter()
                    .position(|n| *n == s)
                    .map(|i| Self::ALL[i])
                    .ok_or_else(|| {
                        $crate::Error::path(::std::format!(
                            "`{s}` is not a valid `{}` variant (expected one of: {})",
                            ::core::stringify!($name),
                            Self::VARIANTS.join(", ")
                        ))
                    })
            }
            fn put(&self, out: &mut ::std::vec::Vec<u8>) {
                $crate::Field::put(&self.discriminant(), out);
            }
            fn take_with(
                input: &mut &[u8],
                ctx: &mut $crate::DecodeCtx,
            ) -> ::core::result::Result<Self, $crate::Error> {
                let idx = <u32 as $crate::Field>::take_with(input, ctx)? as usize;
                Self::ALL.get(idx).copied().ok_or_else(|| {
                    $crate::Error::snapshot(::std::format!(
                        "`{}` has no variant at discriminant {idx} (valid 0..{})",
                        ::core::stringify!($name),
                        Self::ALL.len()
                    ))
                })
            }
            fn hash_into(&self, h: &mut $crate::scrim_math::hash::Fnv1a64) {
                h.write_u32(self.discriminant());
            }
        }
    };
}
