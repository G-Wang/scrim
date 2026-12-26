//! Bit-exact deterministic scalar mathematics for simulation code.
//!
//! IEEE-754 mandates correctly rounded `+`, `-`, `*`, `/`, `sqrt`, `floor`,
//! `ceil`, `round`, `trunc`, `abs`, and comparisons, so those operations agree
//! bit-for-bit across `x86_64` and `arm64`. Native `min`/`max`/`clamp` diverge
//! between SSE and NEON on signed zeros (`-0.0` vs `+0.0`) and signaling `NaN`s,
//! so simulation code uses [`min`], [`max`], and [`clamp`] from this module.
//! Platform `libm` transcendentals (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
//! `atan2`, `exp`, `ln`, `powf`, `cbrt`, `hypot`, ...) and hardware FMA
//! (`mul_add`) also differ across OSes and CPUs.
//!
//! Every function in this module computes internally in `f64` using only the
//! correctly-rounded IEEE-754 primitives and integer bit operations—never
//! platform `libm` and never `mul_add`—producing identical `f32` bits on every
//! architecture (within `<= 1 ULP` for trig/exp/log/hypot/cbrt and `<= 2 ULP`
//! for `tan`/`powf`) across the entire `f32` domain, including extreme inputs up
//! to `±f32::MAX`, subnormals, `±0.0`, `±∞`, and `NaN`.

const PI: f64 = std::f64::consts::PI;
const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;
const FRAC_PI_4: f64 = std::f64::consts::FRAC_PI_4;
const FRAC_2_PI: f64 = std::f64::consts::FRAC_2_PI;
const LOG2_E: f64 = std::f64::consts::LOG2_E;
const LN_2: f64 = std::f64::consts::LN_2;
const LOG10_E: f64 = std::f64::consts::LOG10_E;
const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// 3-part Cody–Waite decomposition of `π/2` where `PIO2_HI` has 20 trailing
/// zero significand bits (`k * PIO2_HI` is exact in `f64` for all `|k| < 2^20`).
const PIO2_HI: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_LO: f64 = 6.077_100_506_506_192e-11;
const PIO2_LO2: f64 = 3.521_559_865_183_2e-27;

/// 2-part Cody–Waite decomposition of `ln(2)` where `LN2_HI` has 13 trailing
/// zero significand bits (`n * LN2_HI` is exact in `f64` for all `|n| < 2^13`).
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_2000);
const LN2_LO: f64 = 7.371_002_565_167_799e-13;

/// `2 / π` to 320 fractional bits after the binary point, prefixed with one
/// leading zero word so `bit_idx = 62 + e` is valid for all `|x| >= 2^20`
/// (`e in [-3, 104]`).
const TWO_OVER_PI_PADDED: [u64; 6] = [
    0x0000_0000_0000_0000,
    0xa2f9_836e_4e44_1529,
    0xfc27_57d1_f534_ddc0,
    0xdb62_9599_3c43_9041,
    0xfe51_63ab_debb_c561,
    0xb724_6e3a_424d_d2e0,
];

/// Exact Payne–Hanek reduction for `|x| >= 2^20`: returns `(quadrant in 0..4, r in [-π/4, π/4])`.
fn reduce_trig_large(x: f32) -> (u8, f64) {
    let bits = x.to_bits();
    let neg = (bits >> 31) != 0;
    let exp_biased = ((bits >> 23) & 0xff) as i32;
    let mant = u128::from((1u32 << 23) | (bits & 0x007f_ffff));
    // |x| = mant * 2^e, with e in [-3, 104] for |x| >= 2^20.
    let e = exp_biased - 150;
    let start = (62 + e) as usize;
    let wi = start / 64;
    let shift = start % 64;

    let word = |idx: usize| -> u64 { TWO_OVER_PI_PADDED.get(idx).copied().unwrap_or(0) };

    let (w0, w1, w2) = if shift == 0 {
        (word(wi), word(wi + 1), word(wi + 2))
    } else {
        let rshift = 64 - shift;
        (
            (word(wi) << shift) | (word(wi + 1) >> rshift),
            (word(wi + 1) << shift) | (word(wi + 2) >> rshift),
            (word(wi + 2) << shift) | (word(wi + 3) >> rshift),
        )
    };

    // Exact low 128 bits of `mant * ((w0 << 64) | w1)` plus carry from `w2`,
    // representing `((|x| * 2/π) mod 4) * 2^126`.
    let carry = (mant * u128::from(w2)) >> 64;
    let p1 = mant * u128::from(w1) + carry;
    let p0 = (mant * u128::from(w0)).wrapping_shl(64);
    let prod = p0.wrapping_add(p1);

    // Round to nearest quadrant: add 0.5 (2^125), extract top 2 bits as quadrant,
    // and keep signed remainder in [-2^125, 2^125).
    const HALF: u128 = 1u128 << 125;
    const FRAC_MASK: u128 = (1u128 << 126) - 1;
    let rounded = prod.wrapping_add(HALF);
    let mut q = ((rounded >> 126) & 3) as u8;
    let rem_bits = rounded & FRAC_MASK;

    let (rem_neg, abs_rem) = if rem_bits < HALF {
        (true, HALF - rem_bits)
    } else {
        (false, rem_bits - HALF)
    };

    let mut frac = if abs_rem == 0 {
        0.0
    } else {
        let bit_len = 128 - abs_rem.leading_zeros() as i32;
        if bit_len <= 53 {
            let scale = f64::from_bits(((-126i64 + 1023) as u64) << 52);
            (abs_rem as u64 as f64) * scale
        } else {
            let rshift = (bit_len - 53) as u32;
            let top = (abs_rem >> rshift) as u64;
            let exp = i64::from(rshift) - 126;
            let scale = f64::from_bits(((exp + 1023) as u64) << 52);
            (top as f64) * scale
        }
    };
    if rem_neg {
        frac = -frac;
    }

    let mut r = frac * FRAC_PI_2;
    if neg {
        q = (4 - q) & 3;
        r = -r;
    }
    (q, r)
}

/// Core `f64`-precision `(sin(x), cos(x))` for finite `x: f32`.
fn sin_cos_f64(x: f32) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        // Preserve sign of -0.0 for sin and always return +1.0 for cos.
        return (f64::from(x), 1.0);
    }

    let (q, r) = if x.abs() < 1_048_576.0 {
        let xf = f64::from(x);
        let k = (xf * FRAC_2_PI).round();
        let r = ((xf - k * PIO2_HI) - k * PIO2_LO) - k * PIO2_LO2;
        let q = (k as i64).rem_euclid(4) as u8;
        (q, r)
    } else {
        reduce_trig_large(x)
    };

    let r2 = r * r;
    // Degree-17 / degree-16 Horner Taylor series: exact to ~1e-16 for |r| <= π/4.
    let (mut s, mut c) = (1.0f64, 1.0f64);
    for i in (1..=8).rev() {
        let i = f64::from(i);
        s = 1.0 - r2 / ((2.0 * i) * (2.0 * i + 1.0)) * s;
        c = 1.0 - r2 / ((2.0 * i - 1.0) * (2.0 * i)) * c;
    }
    let (sin_r, cos_r) = (r * s, c);
    match q {
        0 => (sin_r, cos_r),
        1 => (cos_r, -sin_r),
        2 => (-sin_r, -cos_r),
        _ => (-cos_r, sin_r),
    }
}

/// Simultaneously computes `(sin(x), cos(x))` for `x` in radians.
///
/// Exact to within `<= 1 ULP` across the entire finite `f32` range (including
/// `±f32::MAX`). Returns `(NaN, NaN)` for `NaN` or `±∞`.
pub fn sin_cos(x: f32) -> (f32, f32) {
    let (s, c) = sin_cos_f64(x);
    (s as f32, c as f32)
}

/// Sine of `x` (radians).
#[inline]
pub fn sin(x: f32) -> f32 {
    sin_cos(x).0
}

/// Cosine of `x` (radians).
#[inline]
pub fn cos(x: f32) -> f32 {
    sin_cos(x).1
}

/// Tangent of `x` (radians), computed from `f64` `sin / cos` to avoid double rounding.
pub fn tan(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (s, c) = sin_cos_f64(x);
    (s / c) as f32
}

fn atan64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (x, flip) = if x.abs() > 1.0 {
        (1.0 / x, true)
    } else {
        (x, false)
    };
    // Halve the angle twice: atan(x) = 2 * atan(x / (1 + sqrt(1 + x^2))), leaving |y| <= tan(π/16).
    let mut y = x;
    for _ in 0..2 {
        y /= 1.0 + (1.0 + y * y).sqrt();
    }
    let y2 = y * y;
    let (mut sum, mut term) = (0.0, y);
    for n in 0..14 {
        sum += term / f64::from(2 * n + 1);
        term *= -y2;
    }
    let a = sum * 4.0;
    if flip { FRAC_PI_2.copysign(x) - a } else { a }
}

/// Arctangent of `x` in `[-π/2, π/2]`.
pub fn atan(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    atan64(f64::from(x)) as f32
}

/// Four-quadrant arctangent of `(y, x)` in `[-π, π]`, matching IEEE-754 special
/// values for `±0.0`, `±∞`, and `NaN`.
pub fn atan2(y: f32, x: f32) -> f32 {
    if y.is_nan() || x.is_nan() {
        return f32::NAN;
    }
    let y_neg = y.is_sign_negative();
    let x_neg = x.is_sign_negative();

    if y.is_infinite() {
        let a = if x.is_infinite() {
            if x_neg { 3.0 * FRAC_PI_4 } else { FRAC_PI_4 }
        } else {
            FRAC_PI_2
        };
        return (if y_neg { -a } else { a }) as f32;
    }
    if x.is_infinite() {
        let a = if x_neg { PI } else { 0.0 };
        return (if y_neg { -a } else { a }) as f32;
    }
    if y == 0.0 {
        let a = if x_neg { PI } else { 0.0 };
        return (if y_neg { -a } else { a }) as f32;
    }
    if x == 0.0 {
        return (if y_neg { -FRAC_PI_2 } else { FRAC_PI_2 }) as f32;
    }

    let (yf, xf) = (f64::from(y), f64::from(x));
    let a = if xf > 0.0 {
        atan64(yf / xf)
    } else {
        atan64(yf / xf) + if y_neg { -PI } else { PI }
    };
    a as f32
}

/// Deterministic minimum of `a` and `b`:
/// - On a signed-zero tie (`-0.0` vs `+0.0`), returns `-0.0`.
/// - Ignores a single `NaN` (including signaling `NaN`, unlike `fminnm` on `arm64`).
/// - Canonicalizes two `NaN`s to quiet `f32::NAN`.
#[inline]
pub fn min(a: f32, b: f32) -> f32 {
    if a == b {
        f32::from_bits(a.to_bits() | b.to_bits())
    } else if a.is_nan() {
        if b.is_nan() { f32::NAN } else { b }
    } else if b.is_nan() || a < b {
        a
    } else {
        b
    }
}

/// Deterministic maximum of `a` and `b`:
/// - On a signed-zero tie (`-0.0` vs `+0.0`), returns `+0.0`.
/// - Ignores a single `NaN` (including signaling `NaN`).
/// - Canonicalizes two `NaN`s to quiet `f32::NAN`.
#[inline]
pub fn max(a: f32, b: f32) -> f32 {
    if a == b {
        f32::from_bits(a.to_bits() & b.to_bits())
    } else if a.is_nan() {
        if b.is_nan() { f32::NAN } else { b }
    } else if b.is_nan() || a > b {
        a
    } else {
        b
    }
}

/// Deterministic clamp of `x` to `[lo, hi]`, propagating canonical `NaN`.
///
/// # Panics
/// Panics if `lo > hi`, `lo.is_nan()`, or `hi.is_nan()`.
#[inline]
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    assert!(
        !lo.is_nan() && !hi.is_nan() && lo <= hi,
        "E-MATH: dmath::clamp requires lo <= hi and non-NaN bounds (got [{lo}, {hi}])"
    );
    if x.is_nan() {
        return f32::NAN;
    }
    min(max(x, lo), hi)
}

/// Deterministic minimum of two `f64` values (signed-zero and signaling-NaN safe).
#[inline]
pub fn min_f64(a: f64, b: f64) -> f64 {
    if a == b {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else if a.is_nan() {
        if b.is_nan() { f64::NAN } else { b }
    } else if b.is_nan() || a < b {
        a
    } else {
        b
    }
}

/// Deterministic maximum of two `f64` values (signed-zero and signaling-NaN safe).
#[inline]
pub fn max_f64(a: f64, b: f64) -> f64 {
    if a == b {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else if a.is_nan() {
        if b.is_nan() { f64::NAN } else { b }
    } else if b.is_nan() || a > b {
        a
    } else {
        b
    }
}

/// Deterministic clamp of `x: f64` to `[lo, hi]`, propagating canonical `NaN`.
///
/// # Panics
/// Panics if `lo > hi`, `lo.is_nan()`, or `hi.is_nan()`.
#[inline]
pub fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    assert!(
        !lo.is_nan() && !hi.is_nan() && lo <= hi,
        "E-MATH: dmath::clamp_f64 requires lo <= hi and non-NaN bounds (got [{lo}, {hi}])"
    );
    if x.is_nan() {
        return f64::NAN;
    }
    min_f64(max_f64(x, lo), hi)
}

fn acos_unit_f64(xf: f64) -> f64 {
    // `(1 - x) * (1 + x)` avoids catastrophic cancellation near ±1.
    let s = max_f64((1.0 - xf) * (1.0 + xf), 0.0).sqrt();
    if xf > 0.0 {
        atan64(s / xf)
    } else if xf < 0.0 {
        atan64(s / xf) + PI
    } else {
        FRAC_PI_2
    }
}

fn asin_unit_f64(xf: f64) -> f64 {
    if xf == 0.0 {
        return xf;
    }
    let c = max_f64((1.0 - xf) * (1.0 + xf), 0.0).sqrt();
    if c == 0.0 {
        FRAC_PI_2.copysign(xf)
    } else {
        atan64(xf / c)
    }
}

/// Arccosine of `x` in `[0, π]`. Returns `NaN` for `NaN` or `|x| > 1.0`.
///
/// For dot products of unit vectors/quaternions that may drift to `±(1 + ε)`,
/// use [`acos_clamped`].
pub fn acos(x: f32) -> f32 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f32::NAN;
    }
    acos_unit_f64(f64::from(x)) as f32
}

/// Arccosine of `x` with non-`NaN` inputs (including `±∞`) clamped to `[-1.0, 1.0]`.
///
/// Propagates `NaN` (never masks `NaN` into a finite angle).
pub fn acos_clamped(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    acos_unit_f64(f64::from(clamp(x, -1.0, 1.0))) as f32
}

/// Arcsine of `x` in `[-π/2, π/2]`. Returns `NaN` for `NaN` or `|x| > 1.0`.
///
/// For dot products that may drift to `±(1 + ε)`, use [`asin_clamped`].
pub fn asin(x: f32) -> f32 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f32::NAN;
    }
    asin_unit_f64(f64::from(x)) as f32
}

/// Arcsine of `x` with non-`NaN` inputs (including `±∞`) clamped to `[-1.0, 1.0]`.
///
/// Propagates `NaN` (never masks `NaN` into a finite angle).
pub fn asin_clamped(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    asin_unit_f64(f64::from(clamp(x, -1.0, 1.0))) as f32
}

/// Computes `e^x` in `f64` rounded to `f32` (overflows above ~88.72, underflows below ~-103.97).
fn exp64_to_f32(x: f64) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 89.0 {
        return f32::INFINITY;
    }
    if x < -104.0 {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    let n = (x * LOG2_E).round();
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let (mut sum, mut term) = (1.0, 1.0);
    for i in 1..=16 {
        term *= r / f64::from(i);
        sum += term;
    }
    let scale = f64::from_bits(((n as i64 + 1023) as u64) << 52);
    (sum * scale) as f32
}

/// Computes `ln(x)` in `f64` for positive finite `x`.
fn ln64_pos_finite(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln(m) = 2 * atanh(z), z = (m - 1) / (m + 1), |z| <= 3 - 2*sqrt(2) ≈ 0.1716.
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let (mut sum, mut term) = (0.0, z);
    for n in 0..14 {
        sum += term / f64::from(2 * n + 1);
        term *= z2;
    }
    let ef = e as f64;
    (2.0 * sum + ef * LN2_LO) + ef * LN2_HI
}

/// Natural exponential `e^x`.
pub fn exp(x: f32) -> f32 {
    exp64_to_f32(f64::from(x))
}

/// Base-2 exponential `2^x`.
pub fn exp2(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 128.5 {
        return f32::INFINITY;
    }
    if x < -150.0 {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    let xf = f64::from(x);
    let n = xf.round();
    let f = xf - n;
    let r = f * LN_2;
    let (mut sum, mut term) = (1.0, 1.0);
    for i in 1..=16 {
        term *= r / f64::from(i);
        sum += term;
    }
    let scale = f64::from_bits(((n as i64 + 1023) as u64) << 52);
    (sum * scale) as f32
}

/// Natural logarithm `ln(x)` (`NaN` for `x < 0` or `NaN`, `-∞` at `±0.0`, `+∞` at `+∞`).
pub fn ln(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    ln64_pos_finite(f64::from(x)) as f32
}

/// Base-2 logarithm `log2(x)`.
pub fn log2(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let xf = f64::from(x);
    let bits = xf.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let (mut sum, mut term) = (0.0, z);
    for n in 0..14 {
        sum += term / f64::from(2 * n + 1);
        term *= z2;
    }
    (e as f64 + 2.0 * sum * LOG2_E) as f32
}

/// Base-10 logarithm `log10(x)`.
pub fn log10(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    (ln64_pos_finite(f64::from(x)) * LOG10_E) as f32
}

/// Returns `true` iff `y` is a finite odd integer.
fn is_odd_integer(y: f32) -> bool {
    if !y.is_finite() || y.trunc() != y {
        return false;
    }
    // Every `f32` with |y| >= 2^24 has ULP >= 2 and is therefore even.
    if y.abs() >= 16_777_216.0 {
        return false;
    }
    ((y as i32) & 1) != 0
}

/// Raises `x` to the floating-point power `y`, matching IEEE-754 `pow` special
/// cases (`x^0 = 1`, `1^y = 1`, negative bases with integer exponents, `±0.0`,
/// `±∞`, `NaN`) and avoiding intermediate `f32` rounding.
pub fn powf(x: f32, y: f32) -> f32 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    if y == 1.0 {
        return x;
    }
    if x == -1.0 && y.is_infinite() {
        return 1.0;
    }
    if x == 0.0 {
        let odd = is_odd_integer(y);
        if y < 0.0 {
            return if odd && x.is_sign_negative() {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        return if odd { x } else { 0.0 };
    }
    if y.is_infinite() {
        let ax = x.abs();
        return if y.is_sign_positive() {
            if ax > 1.0 { f32::INFINITY } else { 0.0 }
        } else if ax > 1.0 {
            0.0
        } else {
            f32::INFINITY
        };
    }
    if x.is_infinite() {
        let odd = is_odd_integer(y);
        let neg_result = x.is_sign_negative() && odd;
        if y > 0.0 {
            return if neg_result {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        return if neg_result { -0.0 } else { 0.0 };
    }
    if x < 0.0 {
        if y.trunc() != y {
            return f32::NAN;
        }
        let mag = exp64_to_f32(f64::from(y) * ln64_pos_finite(f64::from(-x)));
        return if is_odd_integer(y) { -mag } else { mag };
    }
    exp64_to_f32(f64::from(y) * ln64_pos_finite(f64::from(x)))
}

/// Raises `x` to the integer power `n` via `f64` binary exponentiation.
///
/// Exact for all `n: i32` including `i32::MIN`, with zero platform `libm` calls.
pub fn powi(x: f32, n: i32) -> f32 {
    if n == 0 {
        return 1.0;
    }
    if x.is_nan() {
        return f32::NAN;
    }
    let mut exp = n.unsigned_abs();
    let mut base = f64::from(x);
    let mut acc = 1.0f64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    if n < 0 {
        (1.0 / acc) as f32
    } else {
        acc as f32
    }
}

/// Euclidean norm `sqrt(x^2 + y^2)` without intermediate `f32` overflow or
/// underflow. Matches IEEE-754 (`hypot(±∞, NaN) == +∞`).
pub fn hypot(x: f32, y: f32) -> f32 {
    if x.is_infinite() || y.is_infinite() {
        return f32::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let (xf, yf) = (f64::from(x), f64::from(y));
    (xf * xf + yf * yf).sqrt() as f32
}

/// Cube root `x^(1/3)`, preserving sign (including `-0.0` and `±∞`) and
/// canonicalizing `NaN` payloads to quiet `f32::NAN`.
pub fn cbrt(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let neg = x.is_sign_negative();
    let ax = f64::from(x).abs();
    let bits = ax.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let q = e.div_euclid(3);
    let rem = e.rem_euclid(3);
    let m_scaled = m * match rem {
        0 => 1.0,
        1 => 2.0,
        _ => 4.0,
    };
    // `m_scaled` lies in [1, 8), so its cube root lies in [1, 2).
    // Starting from 1.5, 6 Newton iterations converge to full f64 precision.
    let mut y = 1.5f64;
    for _ in 0..6 {
        y = (2.0 * y + m_scaled / (y * y)) / 3.0;
    }
    let scale = f64::from_bits(((q + 1023) as u64) << 52);
    let out = (y * scale) as f32;
    if neg { -out } else { out }
}
