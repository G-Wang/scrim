//! Bit-exact compile-time numeric literal parser for `reflect!` range bounds.
//!
//! Uses Clinger's exact fast path (`<= 15` significant digits, `|exp10| <= 22`)
//! and a fixed-width 3,840-bit `BigUint` exact round-to-nearest-even fallback
//! so compile-time range validation, [`crate::FieldInfo`] metadata, and runtime
//! [`crate::range_error`] share a single source of truth matching rustc's exact
//! `f64` and `i128` literal values with zero double-rounding.

/// Parsed unsuffixed numeric literal bound produced at compile time.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParsedBound {
    pub float: f64,
    pub int: i128,
    pub is_float: bool,
}

const POW10_EXACT: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Maximum significant decimal digits needed to decide exact IEEE-754 binary64
/// round-to-nearest-even for any decimal string (`5^-1074` has 768 digits).
const MAX_SIG_DIGITS: usize = 768;

/// Fixed-width unsigned big integer (120 × 32 = 3,840 bits), sufficient for
/// exact `num / den` scaling up to `10^1092 * 2^54 < 2^3683`.
const LIMBS: usize = 120;

#[derive(Clone, Copy)]
struct BigUint {
    limbs: [u32; LIMBS],
    len: usize,
}

impl BigUint {
    const fn zero() -> Self {
        Self {
            limbs: [0; LIMBS],
            len: 0,
        }
    }

    const fn from_u32(v: u32) -> Self {
        let mut out = Self::zero();
        if v != 0 {
            out.limbs[0] = v;
            out.len = 1;
        }
        out
    }

    const fn normalize(&mut self) {
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    const fn bit_len(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            let top = self.limbs[self.len - 1];
            (self.len - 1) * 32 + (32 - top.leading_zeros() as usize)
        }
    }

    /// Multiplies `self` in place by `mul` and adds `add` (`mul` <= 10^9).
    const fn mul_add_u32(&mut self, mul: u32, add: u32) {
        let mut carry = add as u64;
        let m = mul as u64;
        let mut i = 0;
        while i < self.len {
            let prod = (self.limbs[i] as u64) * m + carry;
            self.limbs[i] = prod as u32;
            carry = prod >> 32;
            i += 1;
        }
        if carry != 0 {
            assert!(self.len < LIMBS, "const_bound BigUint overflow");
            self.limbs[self.len] = carry as u32;
            self.len += 1;
        }
    }

    /// Multiplies `self` in place by `10^pow`.
    const fn mul_pow10(&mut self, mut pow: u32) {
        while pow >= 9 {
            self.mul_add_u32(1_000_000_000, 0);
            pow -= 9;
        }
        if pow > 0 {
            let mut factor = 1u32;
            let mut k = 0;
            while k < pow {
                factor *= 10;
                k += 1;
            }
            self.mul_add_u32(factor, 0);
        }
    }

    /// Shifts `self` left by `bits` bits in place.
    const fn shl(&mut self, bits: u32) {
        if self.len == 0 || bits == 0 {
            return;
        }
        let word_shift = (bits / 32) as usize;
        let bit_shift = bits % 32;
        let new_len = self.len + word_shift + if bit_shift > 0 { 1 } else { 0 };
        assert!(new_len <= LIMBS, "const_bound BigUint shift overflow");

        if bit_shift == 0 {
            let mut i = self.len;
            while i > 0 {
                i -= 1;
                self.limbs[i + word_shift] = self.limbs[i];
            }
        } else {
            let right_shift = 32 - bit_shift;
            let mut i = self.len;
            let mut carry = 0u32;
            while i > 0 {
                i -= 1;
                let w = self.limbs[i];
                let hi = w >> right_shift;
                let lo = w << bit_shift;
                if i + word_shift + 1 < LIMBS {
                    self.limbs[i + word_shift + 1] = carry | hi;
                }
                carry = lo;
            }
            self.limbs[word_shift] = carry;
        }
        let mut z = 0;
        while z < word_shift {
            self.limbs[z] = 0;
            z += 1;
        }
        self.len = new_len;
        self.normalize();
    }

    /// Shifts `self` right by 1 bit in place.
    const fn shr1(&mut self) {
        let mut carry = 0u32;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let w = self.limbs[i];
            self.limbs[i] = (w >> 1) | carry;
            carry = (w & 1) << 31;
        }
        self.normalize();
    }

    /// Returns `-1` if `self < other`, `0` if equal, `1` if `self > other`.
    const fn cmp(&self, other: &Self) -> i32 {
        if self.len != other.len {
            return if self.len < other.len { -1 } else { 1 };
        }
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let a = self.limbs[i];
            let b = other.limbs[i];
            if a != b {
                return if a < b { -1 } else { 1 };
            }
        }
        0
    }

    /// Subtracts `other` from `self` in place (`self >= other` required).
    const fn sub_assign(&mut self, other: &Self) {
        let mut borrow = 0u64;
        let mut i = 0;
        while i < self.len {
            let a = self.limbs[i] as u64;
            let b = if i < other.len {
                other.limbs[i] as u64
            } else {
                0
            };
            let need = b + borrow;
            if a >= need {
                self.limbs[i] = (a - need) as u32;
                borrow = 0;
            } else {
                self.limbs[i] = ((1u64 << 32) + a - need) as u32;
                borrow = 1;
            }
            i += 1;
        }
        assert!(borrow == 0, "const_bound BigUint underflow");
        self.normalize();
    }
}

/// Parses an unsuffixed Rust numeric literal (`stringify!($lit)`) at compile time.
///
/// Supports decimal/hex/octal/binary integers across full `i128` (including
/// `i128::MIN`, `i64::MIN`, `u32::MAX`, `u64::MAX`) and bit-exact IEEE-754
/// decimal/scientific `f64` literals.
#[doc(hidden)]
pub const fn parse_const_bound(neg: bool, s: &str) -> ParsedBound {
    let b = s.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() {
        panic!("reflect!: range bound must be an unsuffixed numeric literal");
    }

    // Radix-prefixed integers: 0x..., 0o..., 0b...
    if b.len() >= 2 && b[0] == b'0' && matches!(b[1], b'x' | b'X' | b'o' | b'O' | b'b' | b'B') {
        let radix: u128 = match b[1] {
            b'x' | b'X' => 16,
            b'o' | b'O' => 8,
            _ => 2,
        };
        let mut i = 2usize;
        let mut val: u128 = 0;
        let mut digits = 0usize;
        while i < b.len() {
            let c = b[i];
            i += 1;
            if c == b'_' {
                continue;
            }
            let d = match c {
                b'0'..=b'9' => (c - b'0') as u128,
                b'a'..=b'f' if radix == 16 => (c - b'a' + 10) as u128,
                b'A'..=b'F' if radix == 16 => (c - b'A' + 10) as u128,
                _ => panic!("reflect!: omit type suffix and use valid digits in range bounds"),
            };
            if d >= radix {
                panic!("reflect!: invalid digit for integer radix in range bound");
            }
            val = match val.checked_mul(radix) {
                Some(v) => match v.checked_add(d) {
                    Some(v2) => v2,
                    None => panic!("reflect!: integer range bound overflows u128"),
                },
                None => panic!("reflect!: integer range bound overflows u128"),
            };
            digits += 1;
        }
        if digits == 0 {
            panic!("reflect!: empty radix integer literal in range bound");
        }
        let int = signed_from_u128(neg, val);
        return ParsedBound {
            float: int as f64,
            int,
            is_float: false,
        };
    }

    // Detect whether the decimal literal contains `.` or `e`/`E`.
    let mut is_float = false;
    let mut scan = 0usize;
    while scan < b.len() {
        if matches!(b[scan], b'.' | b'e' | b'E') {
            is_float = true;
            break;
        }
        scan += 1;
    }

    if !is_float {
        let mut i = 0usize;
        let mut val: u128 = 0;
        let mut digits = 0usize;
        while i < b.len() {
            let c = b[i];
            i += 1;
            if c == b'_' {
                continue;
            }
            if !c.is_ascii_digit() {
                panic!(
                    "reflect!: omit type suffix in range bounds (write [0..=100], not [0u32..=100u32])"
                );
            }
            let d = (c - b'0') as u128;
            val = match val.checked_mul(10) {
                Some(v) => match v.checked_add(d) {
                    Some(v2) => v2,
                    None => panic!("reflect!: integer range bound overflows u128"),
                },
                None => panic!("reflect!: integer range bound overflows u128"),
            };
            digits += 1;
        }
        if digits == 0 {
            panic!("reflect!: empty integer literal in range bound");
        }
        let int = signed_from_u128(neg, val);
        return ParsedBound {
            float: int as f64,
            int,
            is_float: false,
        };
    }

    let float = parse_decimal_f64(neg, b);
    ParsedBound {
        float,
        int: float as i128,
        is_float: true,
    }
}

const fn parse_decimal_f64(neg: bool, b: &[u8]) -> f64 {
    let mut digits = [0u8; MAX_SIG_DIGITS + 1];
    let mut num_digits = 0usize;
    let mut seen_nonzero = false;
    let mut sticky = false;
    let mut in_frac = false;
    let mut any_digit = false;
    // Value represented is `0.(digits[0..num_digits]) * 10^point_pos`.
    let mut point_pos: i32 = 0;

    let mut i = 0usize;
    let mut saw_exp = false;
    while i < b.len() {
        let c = b[i];
        i += 1;
        if c == b'_' {
            continue;
        }
        if c == b'.' {
            if in_frac {
                panic!("reflect!: invalid float literal in range bound");
            }
            in_frac = true;
            continue;
        }
        if c == b'e' || c == b'E' {
            saw_exp = true;
            break;
        }
        if !c.is_ascii_digit() {
            panic!(
                "reflect!: omit type suffix in range bounds (write [0.0..=1.0], not [0.0f32..=1.0f32])"
            );
        }
        any_digit = true;
        let d = c - b'0';
        if !seen_nonzero {
            if d == 0 {
                if in_frac {
                    point_pos = point_pos.saturating_sub(1);
                }
            } else {
                seen_nonzero = true;
                digits[0] = d;
                num_digits = 1;
                if !in_frac {
                    point_pos = point_pos.saturating_add(1);
                }
            }
        } else {
            if !in_frac {
                point_pos = point_pos.saturating_add(1);
            }
            if num_digits < MAX_SIG_DIGITS {
                digits[num_digits] = d;
                num_digits += 1;
            } else if d != 0 {
                sticky = true;
            }
        }
    }

    if !any_digit {
        panic!("reflect!: invalid float literal in range bound");
    }

    if saw_exp {
        let mut exp_neg = false;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            exp_neg = b[i] == b'-';
            i += 1;
        }
        let mut exp_val: i32 = 0;
        let mut exp_digits = 0usize;
        while i < b.len() {
            let c = b[i];
            i += 1;
            if c == b'_' {
                continue;
            }
            if !c.is_ascii_digit() {
                panic!("reflect!: invalid character or type suffix in float exponent");
            }
            exp_val = exp_val.saturating_mul(10).saturating_add((c - b'0') as i32);
            exp_digits += 1;
        }
        if exp_digits == 0 {
            panic!("reflect!: missing exponent digits in range bound");
        }
        if exp_neg {
            point_pos = point_pos.saturating_sub(exp_val);
        } else {
            point_pos = point_pos.saturating_add(exp_val);
        }
    }

    if !seen_nonzero {
        return if neg { -0.0 } else { 0.0 };
    }

    if sticky {
        // Append a non-zero sticky digit at position 769 to preserve exact tie-breaking.
        digits[num_digits] = 1;
        num_digits += 1;
    } else {
        while num_digits > 1 && digits[num_digits - 1] == 0 {
            num_digits -= 1;
        }
    }

    // Leading significant digit sits at `10^(point_pos - 1)`.
    let first_exp10 = point_pos.saturating_sub(1);
    if first_exp10 > 308 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if first_exp10 < -324 {
        return if neg { -0.0 } else { 0.0 };
    }

    // Clinger's exact 0-ULP fast path: `mant < 10^15 < 2^53` and `|dec_exp| <= 22`.
    let dec_exp = point_pos - (num_digits as i32);
    if num_digits <= 15 && dec_exp >= -22 && dec_exp <= 22 {
        let mut mant: u64 = 0;
        let mut k = 0;
        while k < num_digits {
            mant = mant * 10 + (digits[k] as u64);
            k += 1;
        }
        let v = if dec_exp >= 0 {
            (mant as f64) * POW10_EXACT[dec_exp as usize]
        } else {
            (mant as f64) / POW10_EXACT[(-dec_exp) as usize]
        };
        return if neg { -v } else { v };
    }

    // Exact big-integer rational `num / den` with round-to-nearest-even.
    let mut num = BigUint::zero();
    let mut k = 0usize;
    while k < num_digits {
        let mut chunk: u32 = 0;
        let mut factor: u32 = 1;
        let end = if k + 9 < num_digits {
            k + 9
        } else {
            num_digits
        };
        while k < end {
            chunk = chunk * 10 + (digits[k] as u32);
            factor *= 10;
            k += 1;
        }
        num.mul_add_u32(factor, chunk);
    }

    let mut den = BigUint::from_u32(1);
    if dec_exp > 0 {
        num.mul_pow10(dec_exp as u32);
    } else if dec_exp < 0 {
        den.mul_pow10((-dec_exp) as u32);
    }

    // Determine exact `bin_exp = floor(log2(num / den))`.
    let diff = (num.bit_len() as i32) - (den.bit_len() as i32);
    let bin_exp = if diff >= 0 {
        let mut den_shifted = den;
        den_shifted.shl(diff as u32);
        if num.cmp(&den_shifted) >= 0 {
            diff
        } else {
            diff - 1
        }
    } else {
        let mut num_shifted = num;
        num_shifted.shl((-diff) as u32);
        if num_shifted.cmp(&den) >= 0 {
            diff
        } else {
            diff - 1
        }
    };

    if bin_exp > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if bin_exp < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }

    let (lsb_exp, mut biased_exp): (i32, u64) = if bin_exp >= -1022 {
        (bin_exp - 52, (bin_exp + 1023) as u64)
    } else {
        (-1074, 0)
    };

    if lsb_exp < 0 {
        num.shl((-lsb_exp) as u32);
    } else if lsb_exp > 0 {
        den.shl(lsb_exp as u32);
    }

    // Exact 53-bit restoring division: `q = floor(num / den) < 2^53`, `rem = num % den`.
    let mut q: u64 = 0;
    let mut rem = num;
    let mut d = den;
    d.shl(52);
    let mut bit: i32 = 52;
    while bit >= 0 {
        if rem.cmp(&d) >= 0 {
            rem.sub_assign(&d);
            q |= 1u64 << (bit as u32);
        }
        d.shr1();
        bit -= 1;
    }

    // IEEE-754 round-to-nearest-even using `2 * rem` vs `den`.
    let mut rem2 = rem;
    rem2.shl(1);
    let cmp_half = rem2.cmp(&den);
    let round_up = cmp_half > 0 || (cmp_half == 0 && (q & 1) == 1);
    if round_up {
        q += 1;
    }

    if biased_exp == 0 {
        if q == (1u64 << 52) {
            biased_exp = 1;
            q = 0;
        }
    } else if q == (1u64 << 53) {
        q >>= 1;
        biased_exp += 1;
        if biased_exp >= 2047 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
    }

    let sign_bit: u64 = if neg { 1u64 << 63 } else { 0 };
    let mant_bits: u64 = q & 0x000f_ffff_ffff_ffff;
    f64::from_bits(sign_bit | (biased_exp << 52) | mant_bits)
}

const fn signed_from_u128(neg: bool, val: u128) -> i128 {
    if !neg {
        if val > i128::MAX as u128 {
            panic!("reflect!: positive integer range bound overflows i128");
        }
        val as i128
    } else if val == (i128::MAX as u128) + 1 {
        i128::MIN
    } else if val <= i128::MAX as u128 {
        -(val as i128)
    } else {
        panic!("reflect!: negative integer range bound overflows i128");
    }
}
