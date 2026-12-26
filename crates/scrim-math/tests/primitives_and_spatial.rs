use scrim_math::bits::{
    CANONICAL_F32_NAN, CANONICAL_F64_NAN, canonical_f32, canonical_f32_bits, canonical_f64,
    canonical_f64_bits,
};
use scrim_math::colour::{bt601, bt601_f32, rec709, rec709_f32, y_of};
use scrim_math::dmath;
use scrim_math::glam::{Mat3, Quat, Vec2, Vec3, Vec4};
use scrim_math::hash::{FNV_OFFSET, Fnv1a64, content_key, fnv64, fnv64_extend, fnv64_word};
use scrim_math::rng::{Rng, SplitMix, splitmix64};
use scrim_math::spatial::{
    PickCamera, Ray, SQuat, Xform, angle_between, angle_to, axis_angle, dot4, dot4_vec,
    is_normalized4, length4, length4_vec, lerp, limit2, looking_at, move_toward, move_toward3,
    nlerp, normalize4, normalize4_or_identity, normalize4_vec, orthonormalized,
    quat_from_axis_angle, quat_from_rotation_arc, quat_from_rotation_x, quat_from_rotation_y,
    quat_from_rotation_z, quat_from_yaw, quat_mul, quat_rotate_vec3, rotation, signed_angle_to,
    slerp, smoothstep, try_looking_at, try_normalize4, try_normalize4_vec, try_orthonormalized,
    try_rotation, vec2_from_angle, wrap,
};
use scrim_math::stats::{median, median_high, percentile};

#[test]
fn canonical_bits_collapse_zeros_and_all_nans() {
    assert_eq!(canonical_f32_bits(0.0), 0);
    assert_eq!(canonical_f32_bits(-0.0), 0);
    assert_eq!(canonical_f32(-0.0).to_bits(), 0);
    for nan in [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_9999),
        f32::from_bits(0x7f80_0001),
    ] {
        assert_eq!(canonical_f32_bits(nan), CANONICAL_F32_NAN);
        assert_eq!(canonical_f32(nan).to_bits(), CANONICAL_F32_NAN);
    }

    assert_eq!(canonical_f64_bits(0.0), 0);
    assert_eq!(canonical_f64_bits(-0.0), 0);
    assert_eq!(canonical_f64(-0.0).to_bits(), 0);
    for nan in [
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff8_1234_5678_9abc),
        f64::from_bits(0xfff8_abcd_0001_0002),
        f64::from_bits(0x7ff0_0000_0000_0001),
    ] {
        assert_eq!(canonical_f64_bits(nan), CANONICAL_F64_NAN);
        assert_eq!(canonical_f64(nan).to_bits(), CANONICAL_F64_NAN);
    }
}

#[test]
fn fnv_vectors_streaming_and_content_key() {
    assert_eq!(fnv64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv64(b"foobar"), 0x8594_4171_f739_67e8);
    assert_eq!(fnv64_extend(fnv64(b"foo"), b"bar"), fnv64(b"foobar"));
    assert_eq!(fnv64_word(FNV_OFFSET, u64::from(b'a')), fnv64(b"a"));

    let mut h1 = Fnv1a64::new();
    h1.write_f32(-0.0);
    h1.write_f32(f32::from_bits(0x7f80_0001));
    h1.write_f64(-0.0);
    h1.write_f64(f64::from_bits(0xfff8_0000_0000_1234));
    let mut h2 = Fnv1a64::new();
    h2.write_f32(0.0);
    h2.write_f32(f32::NAN);
    h2.write_f64(0.0);
    h2.write_f64(f64::NAN);
    assert_eq!(h1.finish(), h2.finish());

    let mut s1 = Fnv1a64::new();
    s1.write_str("ab");
    s1.write_str("c");
    let mut s2 = Fnv1a64::new();
    s2.write_str("a");
    s2.write_str("bc");
    assert_ne!(s1.finish(), s2.finish());

    let k1 = content_key(&[b"ab", b"c"]);
    let k2 = content_key(&[b"a", b"bc"]);
    assert_eq!(k1.len(), 32);
    assert_ne!(k1, k2);
}

#[test]
fn rng_pinned_streams_bounds_and_state() {
    assert_eq!(splitmix64(&mut 0), 0xe220_a839_7b1d_cdaf);
    assert_eq!(Rng::stream(7, "a").next_u64(), 0x4228_5a1d_c86e_edf4);

    assert_ne!(
        Rng::stream(7, "a").next_u64(),
        Rng::stream(7, "b").next_u64()
    );
    assert_ne!(
        Rng::stream(7, "a").next_u64(),
        Rng::stream(8, "a").next_u64()
    );
    assert_ne!(
        Rng::keyed(7, &[1, 2]).next_u64(),
        Rng::keyed(7, &[2, 1]).next_u64()
    );
    assert_ne!(
        Rng::keyed(7, &[]).next_u64(),
        Rng::from_seed(7).next_u64(),
        "empty keyed stream must be domain-separated from raw from_seed"
    );
    assert_ne!(
        Rng::keyed(7, &[]).next_u64(),
        Rng::keyed(7, &[0]).next_u64()
    );

    let mut r = Rng::stream(42, "sim");
    assert_eq!(r.try_below(0), None);
    for _ in 0..2_000 {
        let f = r.f32();
        assert!((0.0..1.0).contains(&f));
        assert!(r.below(1) == 0);
        assert!(r.below(7) < 7);
        let adj_lo = 1.0f32;
        let adj_hi = f32::from_bits(adj_lo.to_bits() + 1);
        let rv = r.range(adj_lo, adj_hi);
        assert!(rv >= adj_lo && rv < adj_hi, "adjacent range: {rv}");
        let big = r.range(-f32::MAX, f32::MAX);
        assert!(big.is_finite() && (-f32::MAX..f32::MAX).contains(&big));
    }
    assert_eq!(r.range(3.5, 3.5), 3.5);

    // State round-trip and chance non-consumption on boundaries/NaN.
    let saved = r.state();
    assert!(!r.chance(0.0));
    assert!(!r.chance(-1.0));
    assert!(!r.chance(f32::NAN));
    assert!(r.chance(1.0));
    assert!(r.chance(2.0));
    assert_eq!(r.state(), saved);
    let mut restored = Rng::from_state(saved);
    assert_eq!(r.next_u64(), restored.next_u64());

    let mut sm = SplitMix::new(9);
    for _ in 0..500 {
        let f = sm.f32();
        assert!((0.0..1.0).contains(&f));
        let v = sm.range(-5.0, 5.0);
        assert!((-5.0..5.0).contains(&v));
    }
    assert_eq!(sm.range(2.0, 2.0), 2.0);
}

#[test]
#[should_panic(expected = "E-MATH: Rng::below")]
fn rng_below_zero_panics() {
    let mut r = Rng::stream(1, "z");
    let _ = r.below(0);
}

#[test]
#[should_panic(expected = "E-MATH: Rng::range")]
fn rng_range_inverted_panics() {
    let mut r = Rng::stream(1, "z");
    let _ = r.range(2.0, 1.0);
}

#[test]
#[should_panic(expected = "E-MATH: Rng::range")]
fn rng_range_non_finite_panics() {
    let mut r = Rng::stream(1, "z");
    let _ = r.range(0.0, f32::INFINITY);
}

#[test]
#[should_panic(expected = "E-MATH: SplitMix::range")]
fn splitmix_range_inverted_panics() {
    let mut sm = SplitMix::new(1);
    let _ = sm.range(3.0, 1.0);
}

#[test]
fn stats_and_colour_edge_cases() {
    assert_eq!(median(&mut []), None);
    assert_eq!(median(&mut [5.0, 1.0, 3.0]), Some(3.0));
    assert_eq!(median(&mut [5.0, 1.0, 3.0, 2.0]), Some(2.5));
    // Overflow-safe even median on f64::MAX.
    assert_eq!(median(&mut [f64::MAX, f64::MAX]), Some(f64::MAX));
    // IEEE-754 total_cmp ordering for -NaN, +NaN, -Inf/+Inf, and signed zeros.
    let neg_nan = f64::from_bits(0xfff8_0000_0000_0000);
    assert_eq!(median(&mut [neg_nan, 1.0, 2.0]), Some(1.0));
    assert_eq!(median(&mut [f64::NAN, 1.0, 2.0]), Some(2.0));
    assert!(
        median(&mut [f64::NEG_INFINITY, f64::INFINITY])
            .unwrap()
            .is_nan()
    );
    let mut zeros = [0.0f64, -0.0f64];
    assert_eq!(median(&mut zeros), Some(0.0));
    assert_eq!(zeros[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(zeros[1].to_bits(), 0.0f64.to_bits());
    assert!(percentile(&[neg_nan, 1.0, 2.0], 0.01).unwrap().is_nan());

    assert_eq!(median_high(&mut [5.0f64, 1.0, 3.0, 2.0]), Some(3.0));
    assert_eq!(median_high(&mut [2.0f32, 1.0]), Some(2.0));
    assert_eq!(median_high::<f32>(&mut []), None);

    let mut v: Vec<f64> = (1..=20).rev().map(f64::from).collect();
    assert_eq!(median(&mut v), Some(10.5));
    assert_eq!(percentile(&v, 0.0), Some(1.0));
    assert_eq!(percentile(&v, 0.01), Some(1.0));
    assert_eq!(percentile(&v, 0.95), Some(19.0));
    assert_eq!(percentile(&v, 1.0), Some(20.0));
    assert_eq!(percentile(&[], 0.5), None);
    assert_eq!(percentile(&v, -0.01), None);
    assert_eq!(percentile(&v, 1.01), None);
    assert_eq!(percentile(&v, f64::NAN), None);
    assert_eq!(percentile(&v, f64::INFINITY), None);

    assert_eq!((y_of(0, 0, 0), y_of(255, 255, 255)), (16, 235));
    assert!((rec709([1.0; 3]) - 1.0).abs() < 1e-12);
    assert!((bt601([1.0; 3]) - 1.0).abs() < 1e-12);
    assert!((rec709_f32([1.0; 3]) - 1.0).abs() < 1e-6);
    assert!((bt601_f32([1.0; 3]) - 1.0).abs() < 1e-6);
}

#[test]
#[allow(clippy::disallowed_methods)] // comparing against glam reference in tests
fn spatial_quats_xforms_helpers_and_picking() {
    // Fixed-order 4-lane checks & degenerate guards.
    assert!(try_normalize4(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)).is_none());
    assert_eq!(
        normalize4_or_identity(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)),
        Quat::IDENTITY
    );
    assert!(try_normalize4_vec(Vec4::ZERO).is_none());
    let v4 = Vec4::new(1.5, 2.0, 3.0, 4.0);
    assert!((length4_vec(normalize4_vec(v4)) - 1.0).abs() < 1e-6);
    assert_eq!(
        dot4_vec(v4, Vec4::new(-2.0, 0.5, 2.0, -0.25)),
        (1.5 * -2.0 + 2.0 * 0.5) + (3.0 * 2.0 + 4.0 * -0.25)
    );

    // P0 regression: unfused scalar cross-product bit pattern on FMA boundary counterexample.
    let q_fma = Quat::from_xyzw(0.0, 0.5, 0.5 + dmath::powi(2.0, -24), 0.5);
    let v_fma = Vec3::new(0.0, 1.0 + f32::EPSILON, 1.0 + 2.0 * f32::EPSILON);
    let rot_scalar = quat_rotate_vec3(q_fma, v_fma);
    let rot_squat = SQuat::from_glam(q_fma).rotate_vec3(v_fma);
    assert_eq!(rot_scalar.x.to_bits(), 0x0000_0000);
    assert_eq!(
        rot_scalar.to_array().map(f32::to_bits),
        rot_squat.to_array().map(f32::to_bits)
    );

    // Rotation builders & slerp/nlerp/angle_between.
    let qa = quat_from_yaw(0.2);
    let qb = quat_from_axis_angle(Vec3::new(0.0, 0.6, 0.8), 1.9);
    assert!(is_normalized4(qa) && is_normalized4(qb));
    let s = slerp(qa, qb, 0.3);
    let g = qa.slerp(qb, 0.3);
    assert!(dot4(s, g).abs() > 1.0 - 1e-5);
    assert!(dot4(nlerp(qa, qb, 0.5), slerp(qa, qb, 0.5)).abs() > 0.99);
    assert!((angle_between(qa, qb) - qa.angle_between(qb)).abs() < 1e-4);
    assert!((length4(quat_mul(qa, qb)) - 1.0).abs() < 1e-5);
    let _ = (
        quat_from_rotation_x(0.4),
        quat_from_rotation_y(0.5),
        quat_from_rotation_z(0.6),
    );

    // Rotation arc sweep including identical & antipodal (and non-unit antipodal safety).
    for i in 0..20 {
        for j in 0..20 {
            let (a, b) = (i as f32 * 0.314, j as f32 * 0.622);
            let from = Vec3::new(
                dmath::sin(a) * dmath::cos(b),
                dmath::cos(a),
                dmath::sin(a) * dmath::sin(b),
            )
            .normalize();
            let to =
                Vec3::new(dmath::cos(b * 1.7), dmath::sin(a * 2.3), dmath::sin(b - a)).normalize();
            let q = quat_from_rotation_arc(from, to);
            let rotated = quat_rotate_vec3(q, from);
            assert!((rotated - to).length() < 1e-5, "{from} -> {to}: {rotated}");
        }
    }
    assert_eq!(quat_from_rotation_arc(Vec3::Y, Vec3::Y), Quat::IDENTITY);
    let half = quat_from_rotation_arc(Vec3::Y, -Vec3::Y);
    assert!((quat_rotate_vec3(half, Vec3::Y) + Vec3::Y).length() < 1e-6);
    let nonunit_anti = quat_from_rotation_arc(Vec3::new(1.0, 1.0, 0.0), Vec3::new(-1.0, -1.0, 0.0));
    assert!(is_normalized4(nonunit_anti));

    // SQuat fixed-order bits, dot parity with dot4, small-angle axis/angle precision.
    let (sa, sb) = (
        SQuat::new(0.1, 0.2, 0.3, 0.9),
        SQuat::new(-0.4, 0.5, 0.1, 0.7),
    );
    assert_eq!(
        sa.times(sb).w.to_bits(),
        (sa.w * sb.w - sa.x * sb.x - sa.y * sb.y - sa.z * sb.z).to_bits()
    );
    assert_eq!(
        sa.dot(sb).to_bits(),
        dot4(sa.to_glam(), sb.to_glam()).to_bits()
    );
    assert!(SQuat::new(0.0, 0.0, 0.0, 0.0).try_normalized().is_none());
    assert!(SQuat::new(0.0, 0.0, 0.0, 0.0).try_basis().is_none());
    assert_eq!(SQuat::IDENTITY.try_axis(), None);
    assert_eq!(SQuat::IDENTITY.axis(), Vec3::X);
    assert_eq!(SQuat::IDENTITY.angle(), 0.0);
    for small_ang in [2e-3f32, 2e-4f32] {
        let axis = Vec3::new(0.3, -0.4, 0.866_025_4).normalize();
        let q = SQuat::from_glam(quat_from_axis_angle(axis, small_ang));
        let got_axis = q.try_axis().unwrap();
        assert!(
            (got_axis.length() - 1.0).abs() < 1e-6,
            "unit axis at {small_ang}"
        );
        assert!(
            (got_axis - axis).length() < 1e-5,
            "accurate axis at {small_ang}: {got_axis}"
        );
        assert!(
            (q.angle() - small_ang).abs() < 1e-6,
            "accurate angle at {small_ang}: {}",
            q.angle()
        );
    }

    // All 4 branches of Shepperd's rotation extraction + degenerate fallible guards.
    let pi = std::f32::consts::PI;
    for (axis, ang) in [
        (Vec3::Y, 0.7), // trace > 0
        (Vec3::X, pi),  // m00 dominant
        (Vec3::Y, pi),  // m11 dominant
        (Vec3::Z, pi),  // m22 dominant
    ] {
        let m = axis_angle(axis, ang);
        let q = try_rotation(m).unwrap();
        let back = q.try_basis().unwrap();
        assert!(
            (back - m).abs_diff_eq(Mat3::ZERO, 1e-5),
            "axis={axis} ang={ang}"
        );
        let qr = rotation(-m);
        assert!((qr.basis() - m).abs_diff_eq(Mat3::ZERO, 1e-5));
    }
    assert!(try_orthonormalized(Mat3::ZERO).is_none());
    assert!(try_orthonormalized(Mat3::from_cols(Vec3::X, Vec3::X, Vec3::Z)).is_none());
    assert!(try_rotation(Mat3::ZERO).is_none());
    assert!(try_rotation(Mat3::from_cols(Vec3::X, Vec3::X, Vec3::Z)).is_none());
    assert!(Xform::new(Mat3::ZERO, Vec3::ZERO).try_parts().is_none());

    let q_nonunit = Quat::from_xyzw(1.0, 2.0, 3.0, 4.0);
    assert!(is_normalized4(normalize4(q_nonunit)));
    let ortho = orthonormalized(Mat3::from_diagonal(Vec3::new(2.0, 3.0, 4.0)));
    assert!((ortho - Mat3::IDENTITY).abs_diff_eq(Mat3::ZERO, 1e-6));

    // looking_at degenerate, collinear & NaN safety.
    assert!(try_looking_at(Vec3::ZERO, Vec3::Y).is_none());
    assert!(try_looking_at(Vec3::Y, Vec3::Y).is_none());
    assert!(try_looking_at(Vec3::NEG_Z, Vec3::NAN).is_none());
    for (dir, up) in [
        (Vec3::ZERO, Vec3::Y),
        (Vec3::Y, Vec3::Y),
        (Vec3::NEG_Y, Vec3::Y),
        (Vec3::NEG_Z, Vec3::ZERO),
        (Vec3::NEG_Z, Vec3::NAN),
    ] {
        let b = looking_at(dir, up);
        assert!(b.is_finite());
        assert!(
            (b.determinant() - 1.0).abs() < 1e-5,
            "dir={dir} up={up}: det={}",
            b.determinant()
        );
    }

    // Xform composition, inverse, small uniform scale inverse, singular guard, interpolate, parts.
    let xf_a = Xform::new(axis_angle(Vec3::Y, 0.7), Vec3::new(1.0, 2.0, -3.0));
    let xf_inv = xf_a.try_inverse().unwrap();
    let roundtrip = xf_a.then(&xf_inv);
    assert!((roundtrip.basis - Mat3::IDENTITY).abs_diff_eq(Mat3::ZERO, 1e-5));
    assert!(roundtrip.origin.length() < 1e-5);
    assert!(Xform::new(Mat3::ZERO, Vec3::ONE).try_inverse().is_none());
    let small_scale = Xform::new(Mat3::from_diagonal(Vec3::splat(1e-4)), Vec3::ZERO);
    let small_inv = small_scale.try_inverse().unwrap();
    assert!((small_inv.basis.x_axis.x - 1e4).abs() < 1e-1);
    let mid = Xform::IDENTITY.interpolate(&xf_a, 0.5);
    assert!((rotation(mid.basis).angle() - 0.35).abs() < 1e-4);
    let (rq, ro) = xf_a.try_parts().unwrap();
    assert!((Xform::from_parts(rq, ro).basis - xf_a.basis).abs_diff_eq(Mat3::ZERO, 1e-5));
    assert_eq!(ro, xf_a.origin);

    // Motion & scalar helper edge fixes (overflow-safe f64 arithmetic).
    assert!((vec2_from_angle(pi * 0.5) - Vec2::Y).length() < 1e-6);
    assert!((angle_to(Vec3::X, Vec3::Y) - pi * 0.5).abs() < 1e-5);
    assert!((signed_angle_to(Vec3::NEG_Z, Vec3::X, Vec3::Y) + pi * 0.5).abs() < 1e-5);
    assert_eq!(move_toward(1.0, 5.0, -2.0), 1.0);
    assert_eq!(move_toward(1.0, 5.0, 2.0), 3.0);
    assert_eq!(move_toward(1.0, 5.0, 10.0), 5.0);
    assert!(move_toward(1.0, 5.0, f32::NAN).is_nan());
    assert_eq!(move_toward(-f32::MAX, f32::MAX, 1.0), -f32::MAX);
    assert_eq!(move_toward3(Vec3::ZERO, Vec3::X * 5.0, -1.0), Vec3::ZERO);
    assert_eq!(move_toward3(Vec3::ZERO, Vec3::X * 5.0, 2.0), Vec3::X * 2.0);
    assert_eq!(
        move_toward3(Vec3::ZERO, Vec3::new(1e25, 0.0, 0.0), 1.0),
        Vec3::X
    );
    let tiny_step = move_toward3(Vec3::ZERO, Vec3::new(1e-7, 0.0, 0.0), 1e-8);
    assert!(
        (tiny_step.x - 1e-8).abs() < 1e-13,
        "no overshoot snap: {tiny_step}"
    );

    assert_eq!(wrap(-1e-10, 0.0, 1.0), 0.0);
    assert_eq!(wrap(0.0, -f32::MAX, f32::MAX), 0.0);
    let w_big = wrap(1.5e38, -2.0e38, 2.0e38);
    assert!(w_big.is_finite() && (-2.0e38..2.0e38).contains(&w_big));
    assert!((wrap(4.0, -pi, pi) - (4.0 - 2.0 * pi)).abs() < 1e-6);
    assert_eq!(wrap(5.0, 2.0, 2.0), 2.0);
    assert!(wrap(f32::NAN, 0.0, 1.0).is_nan());

    assert_eq!(smoothstep(5.0, 5.0, 4.9), 0.0);
    assert_eq!(smoothstep(5.0, 5.0, 5.0), 1.0);
    assert_eq!(smoothstep(5.0, 5.0, 6.0), 1.0);
    assert_eq!(smoothstep(-f32::MAX, f32::MAX, 0.0), 0.5);
    assert!(smoothstep(0.0, 1.0, f32::NAN).is_nan());
    assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);

    assert_eq!(limit2(Vec2::new(3.0, 4.0), -1.0), Vec2::ZERO);
    assert!((limit2(Vec2::new(3.0, 4.0), 2.5).length() - 2.5).abs() < 1e-6);
    assert_eq!(limit2(Vec2::new(1e25, 0.0), 10.0), Vec2::new(10.0, 0.0));
    let lim_diag = limit2(Vec2::new(1e20, 1e20), 2.5);
    assert!((lim_diag.length() - 2.5).abs() < 1e-5, "{lim_diag}");
    let lim_max = limit2(Vec2::new(f32::MAX, f32::MAX), 1.0);
    assert!((lim_max.length() - 1.0).abs() < 1e-5, "{lim_max}");

    assert_eq!(lerp(2.0, 6.0, 0.25), 3.0);
    assert_eq!(lerp(-f32::MAX, f32::MAX, 0.0), -f32::MAX);

    // PickCamera & Ray edge cases.
    let cam = PickCamera::new(
        Vec3::new(3.0, 20.0, 16.0),
        Vec3::new(3.0, 0.0, 0.0),
        45.0,
        16.0 / 9.0,
    );
    assert!(cam.is_valid());
    for p in [
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, -6.0),
        Vec3::new(-8.0, 0.0, 5.0),
    ] {
        let (u, v) = cam.project(p).unwrap();
        let hit = cam.ray(u, v).ground(0.0).unwrap();
        assert!((hit - p).length() < 1e-3, "{p} -> {u},{v} -> {hit}");
    }
    assert_eq!(cam.ray_px(959.5, 539.5, 1920.0, 1080.0), cam.ray(0.5, 0.5));
    assert!(cam.try_ray_px(0.0, 0.0, 0.0, 1080.0).is_none());
    assert!(cam.try_ray_px(0.0, 0.0, 1920.0, 0.0).is_none());
    assert!(cam.project(Vec3::new(3.0, 30.0, 40.0)).is_none());
    assert!(
        PickCamera::new(Vec3::ZERO, Vec3::NEG_Z, 0.0, 1.0)
            .try_ray(0.5, 0.5)
            .is_none()
    );
    assert!(
        PickCamera::new(Vec3::ZERO, Vec3::NEG_Z, 0.0, 1.0)
            .project(Vec3::NEG_Z)
            .is_none()
    );
    assert!(
        PickCamera::new(Vec3::ZERO, Vec3::NEG_Z, 180.0, 1.0)
            .project(Vec3::NEG_Z)
            .is_none()
    );
    assert!(
        PickCamera::new(Vec3::ZERO, Vec3::NEG_Z, 45.0, 0.0)
            .project(Vec3::NEG_Z)
            .is_none()
    );
    // Tiny fov_y * aspect: f64 projection preserves exact on-axis center, rejects
    // overflowing off-axis coordinates, and rejects underflowed tan == 0.
    let tiny_cam = PickCamera::new(Vec3::ZERO, Vec3::NEG_Z, 1e-35, 0.001);
    assert_eq!(tiny_cam.project(Vec3::NEG_Z), Some((0.5, 0.5)));
    assert!(tiny_cam.project(Vec3::new(1.0, 0.0, -1.0)).is_none());
    assert!(
        PickCamera::new(Vec3::ZERO, Vec3::NEG_Z, f32::from_bits(1), 0.001)
            .project(Vec3::NEG_Z)
            .is_none()
    );
    // Huge target distance must not overflow normalize and snap to -Z.
    let far_cam = PickCamera::new(Vec3::ZERO, Vec3::new(1e25, 0.0, 0.0), 45.0, 1.0);
    let far_ray = far_cam.try_ray(0.5, 0.5).unwrap();
    assert!(
        (far_ray.dir - Vec3::X).length() < 1e-6,
        "far target dir: {}",
        far_ray.dir
    );

    let horiz = Ray {
        origin: Vec3::new(0.0, 10.0, 0.0),
        dir: Vec3::X,
    };
    assert!(horiz.ground(0.0).is_none());
    let flat = |_: f32, _: f32| 0.0;
    for (step, max) in [
        (0.0, 100.0),
        (-1.0, 100.0),
        (f32::NAN, 100.0),
        (1.0, -5.0),
        (1.0, f32::INFINITY),
    ] {
        assert!(horiz.heightfield(flat, step, max).is_none(), "{step} {max}");
    }
    let down = Ray {
        origin: Vec3::new(0.0, 10.0, 0.0),
        dir: Vec3::NEG_Y,
    };
    let hit = down.heightfield(flat, 0.5, 100.0).unwrap();
    assert!(hit.y.abs() < 0.01, "{hit}");
    assert!(down.heightfield(flat, 0.5, -1.0).is_none());
    // Finite hit at huge step stays finite, while step overflowing `t = k * step`
    // to +Inf breaks cleanly instead of returning Some((NaN, -Inf, NaN)).
    assert!(down.heightfield(flat, 1e35, f32::MAX).unwrap().is_finite());
    assert!(down.heightfield(|_, _| -3.2e38, 1e38, f32::MAX).is_none());
    assert!(horiz.heightfield(flat, 1e38, f32::MAX).is_none());
    // Non-finite ray must return None.
    let nan_ray = Ray {
        origin: Vec3::NAN,
        dir: Vec3::NEG_Y,
    };
    assert!(nan_ray.heightfield(flat, 0.5, 10.0).is_none());
    assert!(nan_ray.ground(0.0).is_none());
    // Hitting ray beyond MAX_MARCH * step (~1.048m) is bounded and returns None.
    assert!(down.heightfield(flat, 1e-6, 100.0).is_none());
}
