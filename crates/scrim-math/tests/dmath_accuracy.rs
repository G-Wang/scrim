use scrim_math::bits::CANONICAL_F32_NAN;
use scrim_math::dmath;
use std::hint::black_box;

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    assert!(
        !a.is_nan() && !b.is_nan() && a.is_finite() && b.is_finite(),
        "non-finite comparison: a={a:?} b={b:?}"
    );
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            0x8000_0000_u32 as i64 - (bits as u32 as i64)
        } else {
            i64::from(bits)
        }
    };
    (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
}

fn assert_ulp(got: f32, want: f32, max_ulp: u32, ctx: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
        return;
    }
    if want.is_infinite() {
        assert_eq!(got, want, "{ctx}: expected {want:?}, got {got:?}");
        return;
    }
    let u = ulp_diff_f32(got, want);
    assert!(
        u <= max_ulp,
        "{ctx}: got={got:.9e} (0x{:08x}) want={want:.9e} (0x{:08x}) ulp={u} > {max_ulp}",
        got.to_bits(),
        want.to_bits()
    );
}

#[test]
#[allow(clippy::disallowed_methods)] // comparing against platform f64 libm reference
fn trig_dense_and_large_angles_within_1_ulp() {
    // Dense sweep across normal simulation angles.
    let mut x = -40.0f32;
    while x <= 40.0 {
        let (s, c) = dmath::sin_cos(x);
        let rs = f64::from(x).sin() as f32;
        let rc = f64::from(x).cos() as f32;
        assert_ulp(s, rs, 1, &format!("sin({x})"));
        assert_ulp(c, rc, 1, &format!("cos({x})"));
        assert_eq!(dmath::sin(x).to_bits(), s.to_bits());
        assert_eq!(dmath::cos(x).to_bits(), c.to_bits());

        let t = dmath::tan(x);
        let rt = f64::from(x).tan() as f32;
        assert_ulp(t, rt, 2, &format!("tan({x})"));

        // Pythagorean identity check.
        let norm2 = f64::from(s) * f64::from(s) + f64::from(c) * f64::from(c);
        assert!((norm2 - 1.0).abs() < 5e-7, "sin^2+cos^2={norm2} at x={x}");
        assert!(s.abs() <= 1.0 && c.abs() <= 1.0, "out of [-1, 1] at x={x}");
        x += 0.0137;
    }

    // Both sides of the 2^20 Cody-Waite / Payne-Hanek transition and every
    // exponent / shift / limb boundary up to ±f32::MAX.
    let boundary = 1_048_576.0f32.to_bits();
    let extras = [
        f32::from_bits(boundary - 1),
        f32::from_bits(boundary),
        f32::from_bits(boundary + 1),
        1e7,
        1e12,
        1e18,
        1e21,
        1e30,
        f32::MAX,
    ];
    let sweep = (147u32..255u32).flat_map(|e| {
        [0u32, 1, 0x2a_aaaa, 0x55_5555, 0x7f_ffff].map(move |m| f32::from_bits((e << 23) | m))
    });
    for mag in extras.into_iter().chain(sweep) {
        for angle in [mag, -mag] {
            let (s, c) = dmath::sin_cos(angle);
            let rs = f64::from(angle).sin() as f32;
            let rc = f64::from(angle).cos() as f32;
            assert_ulp(s, rs, 1, &format!("large sin({angle:e})"));
            assert_ulp(c, rc, 1, &format!("large cos({angle:e})"));
            assert!(s.abs() <= 1.0 && c.abs() <= 1.0);

            let t = dmath::tan(angle);
            let rt = f64::from(angle).tan() as f32;
            assert_ulp(t, rt, 2, &format!("large tan({angle:e})"));
        }
    }
}

#[test]
fn trig_special_values_and_signed_zero() {
    let (sp, cp) = dmath::sin_cos(0.0);
    assert_eq!(sp.to_bits(), 0.0f32.to_bits());
    assert_eq!(cp.to_bits(), 1.0f32.to_bits());

    let (sn, cn) = dmath::sin_cos(-0.0);
    assert_eq!(sn.to_bits(), (-0.0f32).to_bits());
    assert_eq!(cn.to_bits(), 1.0f32.to_bits());

    assert_eq!(dmath::tan(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(dmath::tan(-0.0).to_bits(), (-0.0f32).to_bits());

    for bad in [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
    ] {
        let (s, c) = dmath::sin_cos(bad);
        assert!(
            s.is_nan() && c.is_nan(),
            "sin_cos({bad:?}) -> ({s:?}, {c:?})"
        );
        assert!(dmath::tan(bad).is_nan(), "tan({bad:?})");
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // comparing against platform f64 libm reference
fn inverse_trig_accuracy_and_ieee_edges() {
    let mut x = -25.0f32;
    while x <= 25.0 {
        assert_ulp(
            dmath::atan(x),
            f64::from(x).atan() as f32,
            1,
            &format!("atan({x})"),
        );
        assert_ulp(
            dmath::atan2(x, 3.0 - x),
            f64::from(x).atan2(f64::from(3.0 - x)) as f32,
            1,
            &format!("atan2({x}, {})", 3.0 - x),
        );
        x += 0.0313;
    }

    // Precision near ±1 where f32 `1 - x*x` suffers catastrophic cancellation.
    let unit_samples = [
        -1.0f32,
        -0.999_999_94,
        -0.999_99,
        -0.9999,
        -0.5,
        -0.0,
        0.0,
        1e-7,
        0.5,
        0.9999,
        0.999_99,
        0.999_999_94,
        1.0,
    ];
    for u in unit_samples {
        assert_ulp(
            dmath::acos(u),
            f64::from(u).acos() as f32,
            1,
            &format!("acos({u})"),
        );
        assert_ulp(
            dmath::asin(u),
            f64::from(u).asin() as f32,
            1,
            &format!("asin({u})"),
        );
        assert_eq!(dmath::acos_clamped(u).to_bits(), dmath::acos(u).to_bits());
        assert_eq!(dmath::asin_clamped(u).to_bits(), dmath::asin(u).to_bits());
    }

    // Strict domain rejects |x| > 1 and NaN; clamped variants clamp finite |x| > 1
    // while still propagating NaN.
    for out in [
        -2.0f32,
        -1.0001,
        1.0001,
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(dmath::acos(out).is_nan(), "acos({out}) must be NaN");
        assert!(dmath::asin(out).is_nan(), "asin({out}) must be NaN");
    }
    assert_eq!(dmath::acos_clamped(1.0001), 0.0);
    assert_ulp(
        dmath::acos_clamped(-1.0001),
        std::f32::consts::PI,
        1,
        "acos_clamped(-1.0001)",
    );
    assert_ulp(
        dmath::asin_clamped(1.0001),
        std::f32::consts::FRAC_PI_2,
        1,
        "asin_clamped(1.0001)",
    );
    assert_ulp(
        dmath::asin_clamped(-1.0001),
        -std::f32::consts::FRAC_PI_2,
        1,
        "asin_clamped(-1.0001)",
    );

    assert!(dmath::acos(f32::NAN).is_nan());
    assert!(dmath::asin(f32::NAN).is_nan());
    assert!(dmath::acos_clamped(f32::NAN).is_nan());
    assert!(dmath::asin_clamped(f32::NAN).is_nan());
    assert!(dmath::atan(f32::NAN).is_nan());
    assert_ulp(
        dmath::atan(f32::INFINITY),
        std::f32::consts::FRAC_PI_2,
        1,
        "atan(+Inf)",
    );
    assert_ulp(
        dmath::atan(f32::NEG_INFINITY),
        -std::f32::consts::FRAC_PI_2,
        1,
        "atan(-Inf)",
    );
    assert_eq!(dmath::atan(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(dmath::asin(-0.0).to_bits(), (-0.0f32).to_bits());

    // Exhaustive IEEE-754 atan2 special-value matrix.
    let vals = [
        -f32::INFINITY,
        -1.0,
        -0.0,
        0.0,
        1.0,
        f32::INFINITY,
        f32::NAN,
    ];
    for y in vals {
        for xv in vals {
            let got = dmath::atan2(y, xv);
            let want = f64::from(y).atan2(f64::from(xv)) as f32;
            if want.is_nan() {
                assert!(got.is_nan(), "atan2({y:?}, {xv:?}) -> {got:?}, want NaN");
            } else if want == 0.0 {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "atan2({y:?}, {xv:?}) zero sign"
                );
            } else {
                assert_ulp(got, want, 1, &format!("atan2({y:?}, {xv:?})"));
            }
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // comparing against platform f64 libm reference
fn exp_log_pow_hypot_cbrt_accuracy_and_edges() {
    // exp / exp2 across underflow, subnormal, normal, overflow.
    let mut x = -105.0f32;
    while x <= 90.0 {
        assert_ulp(
            dmath::exp(x),
            f64::from(x).exp() as f32,
            1,
            &format!("exp({x})"),
        );
        x += 0.137;
    }
    let mut x2 = -152.0f32;
    while x2 <= 130.0 {
        assert_ulp(
            dmath::exp2(x2),
            f64::from(x2).exp2() as f32,
            1,
            &format!("exp2({x2})"),
        );
        x2 += 0.25;
    }
    assert_eq!(dmath::exp(0.0), 1.0);
    assert_eq!(dmath::exp(-0.0), 1.0);
    assert_eq!(dmath::exp(f32::INFINITY), f32::INFINITY);
    assert_eq!(dmath::exp(f32::NEG_INFINITY), 0.0);
    assert!(dmath::exp(f32::NAN).is_nan());
    assert_eq!(dmath::exp2(f32::INFINITY), f32::INFINITY);
    assert_eq!(dmath::exp2(f32::NEG_INFINITY), 0.0);
    assert!(dmath::exp2(f32::NAN).is_nan());

    // ln / log2 / log10 including subnormals and f32::MAX.
    for x in [
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1e-20,
        0.001,
        0.5,
        std::f32::consts::FRAC_1_SQRT_2,
        1.0,
        std::f32::consts::SQRT_2,
        2.0,
        10.0,
        1000.0,
        1e20,
        f32::MAX,
    ] {
        assert_ulp(
            dmath::ln(x),
            f64::from(x).ln() as f32,
            1,
            &format!("ln({x:e})"),
        );
        assert_ulp(
            dmath::log2(x),
            f64::from(x).log2() as f32,
            1,
            &format!("log2({x:e})"),
        );
        assert_ulp(
            dmath::log10(x),
            f64::from(x).log10() as f32,
            1,
            &format!("log10({x:e})"),
        );
    }
    for f in [dmath::ln, dmath::log2, dmath::log10] {
        assert_eq!(f(0.0), f32::NEG_INFINITY);
        assert_eq!(f(-0.0), f32::NEG_INFINITY);
        assert_eq!(f(f32::INFINITY), f32::INFINITY);
        assert!(f(-1.0).is_nan());
        assert!(f(f32::NEG_INFINITY).is_nan());
        assert!(f(f32::NAN).is_nan());
    }

    // powf IEEE-754 special matrix + high-precision check.
    for (base, exp, want) in [
        (0.0f32, 0.0f32, 1.0f32),
        (-0.0, -0.0, 1.0),
        (f32::NAN, 0.0, 1.0),
        (f32::INFINITY, -0.0, 1.0),
        (1.0, f32::NAN, 1.0),
        (1.0, f32::INFINITY, 1.0),
        (-1.0, f32::INFINITY, 1.0),
        (-1.0, f32::NEG_INFINITY, 1.0),
        (0.0, 3.5, 0.0),
        (0.0, -2.0, f32::INFINITY),
        (-0.0, 3.0, -0.0),
        (-0.0, 4.0, 0.0),
        (-0.0, -3.0, f32::NEG_INFINITY),
        (-0.0, -2.0, f32::INFINITY),
        (-2.0, 3.0, -8.0),
        (-2.0, 2.0, 4.0),
        (-2.0, -3.0, -0.125),
        (-1.0, 16_777_215.0, -1.0),
        (-1.0, 16_777_216.0, 1.0),
        (0.5, f32::INFINITY, 0.0),
        (0.5, f32::NEG_INFINITY, f32::INFINITY),
        (2.0, f32::INFINITY, f32::INFINITY),
        (2.0, f32::NEG_INFINITY, 0.0),
        (f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY),
        (f32::NEG_INFINITY, 2.0, f32::INFINITY),
        (f32::NEG_INFINITY, -3.0, -0.0),
        (f32::NEG_INFINITY, -2.0, 0.0),
        (f32::from_bits(1), 1.0, f32::from_bits(1)),
        (-0.0, 1.0, -0.0),
    ] {
        assert_eq!(
            dmath::powf(base, exp).to_bits(),
            want.to_bits(),
            "powf({base:?}, {exp:?})"
        );
    }
    assert!(dmath::powf(-2.0, 0.5).is_nan());
    assert!(dmath::powf(-0.5, -0.25).is_nan());
    assert!(dmath::powf(f32::NAN, 1.0).is_nan());
    assert!(dmath::powf(2.0, f32::NAN).is_nan());
    // High-exponent accuracy test (fails badly if ln is rounded to f32 first).
    assert_ulp(
        dmath::powf(1.0001, 10_000.0),
        f64::from(1.0001f32).powf(10_000.0) as f32,
        2,
        "powf(1.0001, 10000)",
    );

    // powi edge cases including i32::MIN.
    assert_eq!(dmath::powi(f32::NAN, 0), 1.0);
    assert_eq!(dmath::powi(0.0, 0), 1.0);
    assert!(dmath::powi(f32::NAN, 3).is_nan());
    assert_eq!(dmath::powi(-1.0, i32::MIN), 1.0);
    assert_eq!(dmath::powi(-1.0, i32::MAX), -1.0);
    assert_eq!(dmath::powi(2.0, -3), 0.125);
    assert_eq!(dmath::powi(-2.0, 3), -8.0);
    assert_eq!(dmath::powi(-0.0, -3), f32::NEG_INFINITY);
    assert_eq!(dmath::powi(-0.0, -2), f32::INFINITY);
    assert_eq!(
        dmath::powi(f32::NEG_INFINITY, -3).to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(dmath::powi(f32::from_bits(1), -1), f32::INFINITY);
    assert_eq!(dmath::powi(2.0, -2000), 0.0);

    // hypot overflow/underflow immunity and IEEE-754 (Inf, NaN) == +Inf.
    assert_eq!(dmath::hypot(3.0, 4.0), 5.0);
    assert_ulp(
        dmath::hypot(1e30, 1e30),
        f64::from(1e30f32).hypot(f64::from(1e30f32)) as f32,
        1,
        "hypot(1e30)",
    );
    assert_ulp(
        dmath::hypot(1e-30, 1e-30),
        f64::from(1e-30f32).hypot(f64::from(1e-30f32)) as f32,
        1,
        "hypot(1e-30)",
    );
    assert_eq!(dmath::hypot(f32::INFINITY, f32::NAN), f32::INFINITY);
    assert_eq!(dmath::hypot(f32::NAN, f32::NEG_INFINITY), f32::INFINITY);
    assert!(dmath::hypot(f32::NAN, 1.0).is_nan());

    // cbrt across signs, subnormals, and extremes.
    assert_eq!(dmath::cbrt(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(dmath::cbrt(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(dmath::cbrt(f32::INFINITY), f32::INFINITY);
    assert_eq!(dmath::cbrt(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert_eq!(
        dmath::cbrt(black_box(f32::from_bits(0xffa0_0020))).to_bits(),
        CANONICAL_F32_NAN
    );
    assert!(dmath::cbrt(f32::NAN).is_nan());
    for v in [
        -f32::MAX,
        -1e20,
        -27.0,
        -8.0,
        -1.0,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.125,
        1.0,
        8.0,
        27.0,
        1e20,
        f32::MAX,
    ] {
        assert_ulp(
            dmath::cbrt(v),
            f64::from(v).cbrt() as f32,
            1,
            &format!("cbrt({v:e})"),
        );
    }
}

#[test]
fn min_max_clamp_signed_zeros_and_signaling_nans() {
    for (a, b) in [(0.0f32, -0.0f32), (-0.0f32, 0.0f32)] {
        assert_eq!(dmath::min(a, b).to_bits(), (-0.0f32).to_bits());
        assert_eq!(dmath::max(a, b).to_bits(), 0.0f32.to_bits());
    }
    for (a, b) in [(0.0f64, -0.0f64), (-0.0f64, 0.0f64)] {
        assert_eq!(dmath::min_f64(a, b).to_bits(), (-0.0f64).to_bits());
        assert_eq!(dmath::max_f64(a, b).to_bits(), 0.0f64.to_bits());
    }

    let snan32 = black_box(f32::from_bits(0xffa0_0020));
    for f in [dmath::min, dmath::max] {
        assert_eq!(f(-0.0, -0.0).to_bits(), (-0.0f32).to_bits());
        for num in [1.0f32, -0.0, 0.0, f32::NEG_INFINITY, f32::INFINITY] {
            assert_eq!(f(snan32, num).to_bits(), num.to_bits());
            assert_eq!(f(num, snan32).to_bits(), num.to_bits());
        }
        assert_eq!(f(snan32, f32::NAN).to_bits(), CANONICAL_F32_NAN);
        assert_eq!(f(-f32::NAN, f32::NAN).to_bits(), CANONICAL_F32_NAN);
    }

    let snan64 = black_box(f64::from_bits(0xfff0_0000_0000_0020));
    for f in [dmath::min_f64, dmath::max_f64] {
        assert_eq!(f(snan64, 3.0).to_bits(), 3.0f64.to_bits());
        assert_eq!(f(3.0, snan64).to_bits(), 3.0f64.to_bits());
        assert_eq!(f(snan64, f64::NAN).to_bits(), f64::NAN.to_bits());
    }

    assert_eq!(dmath::clamp(-5.0, 0.0, 1.0), 0.0);
    assert_eq!(dmath::clamp(5.0, 0.0, 1.0), 1.0);
    assert_eq!(dmath::clamp(-0.0, 0.0, 1.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(dmath::clamp(snan32, 0.0, 1.0).to_bits(), CANONICAL_F32_NAN);
    assert_eq!(
        dmath::clamp_f64(snan64, 0.0, 1.0).to_bits(),
        f64::NAN.to_bits()
    );
}

#[test]
#[should_panic(expected = "E-MATH: dmath::clamp")]
fn clamp_panics_on_inverted_bounds() {
    let _ = dmath::clamp(0.5, 2.0, 1.0);
}

#[test]
#[should_panic(expected = "E-MATH: dmath::clamp")]
fn clamp_panics_on_nan_bound() {
    let _ = dmath::clamp(0.5, f32::NAN, 1.0);
}

#[test]
#[should_panic(expected = "E-MATH: dmath::clamp_f64")]
fn clamp_f64_panics_on_inverted_bounds() {
    let _ = dmath::clamp_f64(0.5, 2.0, 1.0);
}

#[test]
#[should_panic(expected = "E-MATH: dmath::clamp_f64")]
fn clamp_f64_panics_on_nan_bound() {
    let _ = dmath::clamp_f64(0.5, f64::NAN, 1.0);
}
