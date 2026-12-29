#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_math::{dmath, rng::Rng, spatial};
use scrim_physics::geometry::{
    CapsuleSphereSweepHit, SWEEP_TANGENT_TOLERANCE, collide_capsule_sphere, sweep_capsule_sphere,
};

fn segment_sphere_dist_f64(a0: Vec3, b0: Vec3, a1: Vec3, b1: Vec3, c: Vec3, t: f64) -> (f64, f64) {
    let at = [
        f64::from(a0.x) + (f64::from(a1.x) - f64::from(a0.x)) * t - f64::from(c.x),
        f64::from(a0.y) + (f64::from(a1.y) - f64::from(a0.y)) * t - f64::from(c.y),
        f64::from(a0.z) + (f64::from(a1.z) - f64::from(a0.z)) * t - f64::from(c.z),
    ];
    let bt = [
        f64::from(b0.x) + (f64::from(b1.x) - f64::from(b0.x)) * t - f64::from(c.x),
        f64::from(b0.y) + (f64::from(b1.y) - f64::from(b0.y)) * t - f64::from(c.y),
        f64::from(b0.z) + (f64::from(b1.z) - f64::from(b0.z)) * t - f64::from(c.z),
    ];
    let d = [bt[0] - at[0], bt[1] - at[1], bt[2] - at[2]];
    let d_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let u = if d_sq <= 1e-24 {
        0.0
    } else {
        dmath::clamp_f64(
            -(at[0] * d[0] + at[1] * d[1] + at[2] * d[2]) / d_sq,
            0.0,
            1.0,
        )
    };
    let p = [at[0] + d[0] * u, at[1] + d[1] * u, at[2] + d[2] * u];
    (u, (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
}

fn assert_no_neg_zero(hit: CapsuleSphereSweepHit) {
    for v in [
        hit.t,
        hit.u,
        hit.point.x,
        hit.point.y,
        hit.point.z,
        hit.segment_point.x,
        hit.segment_point.y,
        hit.segment_point.z,
        hit.normal.x,
        hit.normal.y,
        hit.normal.z,
        hit.depth,
    ] {
        assert!(v.is_finite(), "non-finite hit field: {hit:?}");
        assert_ne!(
            v.to_bits(),
            (-0.0_f32).to_bits(),
            "negative zero in {hit:?}"
        );
    }
}

#[test]
fn issue_208_fast_tunneling_pass_and_offset_miss() {
    // Exact repro from issue #208: 1 cm capsule moves 1 m past a 2 cm sphere.
    // Both endpoints and 11 uniform discrete probes miss, while continuous sweep hits at t = 0.42, u = 0.5.
    let a0 = Vec3::new(-0.45, 0.0, -0.5);
    let b0 = a0 + Vec3::Z;
    let a1 = Vec3::new(0.55, 0.0, -0.5);
    let b1 = a1 + Vec3::Z;

    assert!(collide_capsule_sphere(a0, b0, 0.01, Vec3::ZERO, 0.02).is_none());
    assert!(collide_capsule_sphere(a1, b1, 0.01, Vec3::ZERO, 0.02).is_none());

    let hit = sweep_capsule_sphere(a0, b0, a1, b1, 0.01, Vec3::ZERO, 0.02)
        .expect("continuous sweep must detect fast crossing");
    assert_no_neg_zero(hit);
    assert!(
        (hit.t - 0.42).abs() < 1e-6,
        "expected t=0.42, got {}",
        hit.t
    );
    assert!((hit.u - 0.5).abs() < 1e-6, "expected u=0.5, got {}", hit.u);
    assert!(
        (hit.normal - Vec3::NEG_X).length() < 1e-5,
        "normal={:?}",
        hit.normal
    );
    assert!((hit.segment_point - Vec3::new(-0.03, 0.0, 0.0)).length() < 1e-6);
    assert!((hit.point - Vec3::new(-0.02, 0.0, 0.0)).length() < 1e-6);
    assert_eq!(hit.depth, 0.0);

    // 31 mm vertical offset is a genuine 1 mm miss.
    let a0_miss = Vec3::new(-0.45, 0.031, -0.5);
    let a1_miss = Vec3::new(0.55, 0.031, -0.5);
    assert!(
        sweep_capsule_sphere(
            a0_miss,
            a0_miss + Vec3::Z,
            a1_miss,
            a1_miss + Vec3::Z,
            0.01,
            Vec3::ZERO,
            0.02
        )
        .is_none()
    );
    // Tight 0.1 mm miss must also stay clean.
    let a0_tight_miss = Vec3::new(-0.45, 0.0301, -0.5);
    let a1_tight_miss = Vec3::new(0.55, 0.0301, -0.5);
    assert!(
        sweep_capsule_sphere(
            a0_tight_miss,
            a0_tight_miss + Vec3::Z,
            a1_tight_miss,
            a1_tight_miss + Vec3::Z,
            0.01,
            Vec3::ZERO,
            0.02,
        )
        .is_none()
    );
}

#[test]
fn initial_overlap_matches_discrete_narrowphase_and_center_fallback() {
    let a0 = Vec3::new(0.01, 0.0, -0.5);
    let b0 = Vec3::new(0.01, 0.0, 0.5);
    let a1 = Vec3::new(1.01, 0.0, -0.5);
    let b1 = Vec3::new(1.01, 0.0, 0.5);
    let discrete = collide_capsule_sphere(a0, b0, 0.01, Vec3::ZERO, 0.02).expect("initial overlap");
    let hit = sweep_capsule_sphere(a0, b0, a1, b1, 0.01, Vec3::ZERO, 0.02).expect("sweep overlap");
    assert_no_neg_zero(hit);
    assert_eq!(hit.t, 0.0);
    assert!((hit.u - 0.5).abs() < 1e-6);
    assert!((hit.depth - discrete.depth).abs() < 1e-6);
    assert!((hit.normal - discrete.normal).length() < 1e-6);
    assert!((hit.point - discrete.point).length() < 1e-6);

    // Coincident center at t = 0: moving uses -vel_u, stationary falls back to +Y.
    let center_moving = sweep_capsule_sphere(
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(2.0, 0.0, -1.0),
        Vec3::new(2.0, 0.0, 1.0),
        0.05,
        Vec3::ZERO,
        0.05,
    )
    .expect("moving coincident overlap");
    assert_eq!(center_moving.t, 0.0);
    assert!((center_moving.normal - Vec3::NEG_X).length() < 1e-6);
    assert!((center_moving.depth - 0.1).abs() < 1e-6);

    let center_static = sweep_capsule_sphere(
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
        0.05,
        Vec3::ZERO,
        0.05,
    )
    .expect("stationary coincident overlap");
    assert_eq!(center_static.t, 0.0);
    assert_eq!(center_static.normal, Vec3::Y);
}

#[test]
fn zero_length_tool_and_mid_sweep_segment_collapse() {
    // Zero-length capsule reduces to exact moving sphere vs sphere with u = 0.0.
    let hit = sweep_capsule_sphere(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        0.1,
        Vec3::ZERO,
        0.3,
    )
    .expect("zero-length sphere sweep hit");
    assert_no_neg_zero(hit);
    assert!((hit.t - 0.3).abs() < 1e-6, "got t={}", hit.t);
    assert_eq!(hit.u, 0.0);
    assert!((hit.normal - Vec3::NEG_X).length() < 1e-6);
    assert!((hit.point - Vec3::new(-0.3, 0.0, 0.0)).length() < 1e-6);
    assert_eq!(hit.depth, 0.0);

    // Mid-sweep segment collapse far from sphere (`a(0.5) == b(0.5) == (10, 0, 0)`):
    // `Q(0.5) == 0` trivially when `D(0.5) == 0`, so solver MUST NOT report a false hit.
    assert!(
        sweep_capsule_sphere(
            Vec3::new(10.0, -1.0, 0.0),
            Vec3::new(10.0, 1.0, 0.0),
            Vec3::new(10.0, 1.0, 0.0),
            Vec3::new(10.0, -1.0, 0.0),
            0.05,
            Vec3::ZERO,
            0.05,
        )
        .is_none()
    );

    // Collapse at t = 0.25 far from origin, then expand and strike sphere at origin later.
    // a(t) = (0, 2 - 4t, 0), b(t) = (0, 2 - 4t + (4t - 1), 0) -> at t=0.25, a=b=(0,1,0);
    // at t=0.5, a=(0,0,0), b=(0,1,0) -> hits sphere at origin of radius 0.1 before t=0.5.
    let collapse_then_hit = sweep_capsule_sphere(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -2.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        0.05,
        Vec3::ZERO,
        0.05,
    )
    .expect("must hit after earlier degenerate collapse");
    assert_no_neg_zero(collapse_then_hit);
    // a(t) = (0, 2 - 4t, 0) reaches y = 0.1 at t = 1.9 / 4.0 = 0.475 (u = 0.0).
    assert!(
        (collapse_then_hit.t - 0.475).abs() < 1e-5,
        "expected t=0.475, got {}",
        collapse_then_hit.t
    );
    assert_eq!(collapse_then_hit.u, 0.0);
}

#[test]
fn tip_only_rotating_sweep_and_tangents() {
    // Handle fixed at origin, tip swings from (1, -1, 0) to (1, +1, 0).
    // At t = 0.5 the segment lies on +X from (0,0,0) to (1,0,0), hitting a sphere at (0.8, 0, 0).
    let pivot = Vec3::ZERO;
    let b0 = Vec3::new(1.0, -1.0, 0.0);
    let b1 = Vec3::new(1.0, 1.0, 0.0);
    let tip_sweep =
        sweep_capsule_sphere(pivot, b0, pivot, b1, 0.02, Vec3::new(0.8, 0.0, 0.0), 0.03)
            .expect("tip-only rotating sweep must hit");
    assert_no_neg_zero(tip_sweep);
    let (u_check, dist_check) = segment_sphere_dist_f64(
        pivot,
        b0,
        pivot,
        b1,
        Vec3::new(0.8, 0.0, 0.0),
        f64::from(tip_sweep.t),
    );
    assert!((dist_check - 0.05).abs() < 1e-5, "dist_check={dist_check}");
    assert!((f64::from(tip_sweep.u) - u_check).abs() < 1e-5);
    assert!(tip_sweep.t > 0.45 && tip_sweep.t < 0.5);
    assert!(tip_sweep.u > 0.78 && tip_sweep.u < 0.82);

    // Pure tip-cap contact: sphere sits just past x = 1.0 so only u = 1.0 touches it.
    let tip_only =
        sweep_capsule_sphere(pivot, b0, pivot, b1, 0.02, Vec3::new(1.03, 0.0, 0.0), 0.03)
            .expect("tip cap must hit");
    assert!(
        (tip_only.u - 1.0).abs() < 1e-5,
        "expected u=1.0, got {}",
        tip_only.u
    );
    assert!(
        (tip_only.t - 0.48).abs() < 1e-5,
        "expected t=0.48, got {}",
        tip_only.t
    );

    // 1. Axis-aligned exact tangent (h == 0.03 == 0.01 + 0.02).
    let tan_exact = sweep_capsule_sphere(
        Vec3::new(-0.45, 0.03, -0.5),
        Vec3::new(-0.45, 0.03, 0.5),
        Vec3::new(0.55, 0.03, -0.5),
        Vec3::new(0.55, 0.03, 0.5),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("exact axis-aligned tangent must hit");
    assert!((tan_exact.t - 0.45).abs() < 1e-5, "t={}", tan_exact.t);
    assert!((tan_exact.u - 0.5).abs() < 1e-5, "u={}", tan_exact.u);
    assert_eq!(tan_exact.depth, 0.0);
    assert!((tan_exact.normal - Vec3::Y).length() < 1e-5);

    // 2. 1-ULP f32 radius sum rounding trap: `0.1_f32 + 0.2_f32` rounds up to `0.3_f32`,
    //    which is 7.45e-9 above `f64::from(0.1_f32) + f64::from(0.2_f32)`.
    let h_sum: f32 = 0.1_f32 + 0.2_f32;
    let tan_sum = sweep_capsule_sphere(
        Vec3::new(-1.0, h_sum, -0.5),
        Vec3::new(-1.0, h_sum, 0.5),
        Vec3::new(1.0, h_sum, -0.5),
        Vec3::new(1.0, h_sum, 0.5),
        0.1,
        Vec3::ZERO,
        0.2,
    )
    .expect("0.1 + 0.2 f32 tangent must hit via grazing tolerance");
    assert!((tan_sum.t - 0.5).abs() < 1e-5, "t={}", tan_sum.t);
    assert_eq!(tan_sum.depth, 0.0);

    // 3. Rotated 45-degree tangent constructed in f32.
    let q = spatial::quat_from_rotation_z(std::f32::consts::FRAC_PI_4);
    let rot = |v: Vec3| spatial::quat_rotate_vec3(q, v);
    let tan_rot = sweep_capsule_sphere(
        rot(Vec3::new(-0.5, 0.03, -0.5)),
        rot(Vec3::new(-0.5, 0.03, 0.5)),
        rot(Vec3::new(0.5, 0.03, -0.5)),
        rot(Vec3::new(0.5, 0.03, 0.5)),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("rotated f32 tangent must hit");
    assert!((tan_rot.t - 0.5).abs() < 1e-4, "t={}", tan_rot.t);
    assert_eq!(tan_rot.depth, 0.0);

    // 4. Strictly outside SWEEP_TANGENT_TOLERANCE (5x tolerance) must miss.
    let h_outside = 0.03 + 5.0 * SWEEP_TANGENT_TOLERANCE;
    assert!(
        sweep_capsule_sphere(
            Vec3::new(-0.5, h_outside, -0.5),
            Vec3::new(-0.5, h_outside, 0.5),
            Vec3::new(0.5, h_outside, -0.5),
            Vec3::new(0.5, h_outside, 0.5),
            0.01,
            Vec3::ZERO,
            0.02,
        )
        .is_none()
    );
}

#[test]
fn moving_sphere_relative_frame_large_coords_and_invalid_inputs() {
    // 1. Relative-frame recipe for a moving target sphere at normal world scale.
    let c0_norm = Vec3::new(1.0, -2.0, 0.5);
    let c1_norm = c0_norm + Vec3::new(-0.6, 0.0, 0.0);
    let dv_norm = c1_norm - c0_norm;
    let a0_norm = c0_norm + Vec3::new(-0.6, 0.0, -0.4);
    let b0_norm = c0_norm + Vec3::new(-0.6, 0.0, 0.4);
    let a1_norm = c0_norm + Vec3::new(0.2, 0.0, -0.4);
    let b1_norm = c0_norm + Vec3::new(0.2, 0.0, 0.4);
    let rel_norm = sweep_capsule_sphere(
        a0_norm,
        b0_norm,
        a1_norm - dv_norm,
        b1_norm - dv_norm,
        0.02,
        c0_norm,
        0.03,
    )
    .expect("head-on moving sphere sweep must hit");
    // Relative X speed = 0.8 - (-0.6) = 1.4; initial gap = 0.6 - 0.05 = 0.55 -> t = 0.55 / 1.4.
    let expected_t = 0.55 / 1.4;
    assert!((rel_norm.t - expected_t).abs() < 1e-6, "got {}", rel_norm.t);
    let world_seg_norm = rel_norm.segment_point + dv_norm * rel_norm.t;
    let world_c_norm = c0_norm + dv_norm * rel_norm.t;
    assert!(((world_seg_norm - world_c_norm).length() - 0.05).abs() < 1e-5);

    // 2. Large world-coordinate offset (`10 km` from origin): f64 sphere-centered math
    //    preserves exactness for the actual f32-represented inputs with zero cancellation.
    let c0 = Vec3::new(10_000.0, -5_000.0, 2_500.0);
    let c1 = c0 + Vec3::new(-0.6, 0.0, 0.0);
    let dv = c1 - c0;
    let a0 = c0 + Vec3::new(-0.6, 0.0, -0.4);
    let b0 = c0 + Vec3::new(-0.6, 0.0, 0.4);
    let a1 = c0 + Vec3::new(0.2, 0.0, -0.4);
    let b1 = c0 + Vec3::new(0.2, 0.0, 0.4);

    let rel_hit = sweep_capsule_sphere(a0, b0, a1 - dv, b1 - dv, 0.02, c0, 0.03)
        .expect("large-coord moving sphere sweep must hit");
    let (_, exact_d) = segment_sphere_dist_f64(a0, b0, a1 - dv, b1 - dv, c0, f64::from(rel_hit.t));
    assert!((exact_d - 0.05).abs() < 1e-6, "exact_d={exact_d}");
    assert!((rel_hit.t - expected_t).abs() < 5e-4, "got {}", rel_hit.t);

    // Zero-radius segment vs point (r = 0).
    let zero_r = sweep_capsule_sphere(
        Vec3::new(-1.0, 0.0, -0.5),
        Vec3::new(-1.0, 0.0, 0.5),
        Vec3::new(1.0, 0.0, -0.5),
        Vec3::new(1.0, 0.0, 0.5),
        0.0,
        Vec3::ZERO,
        0.0,
    )
    .expect("zero-radius segment crossing origin must hit");
    assert!((zero_r.t - 0.5).abs() < 1e-5);
    assert!((zero_r.u - 0.5).abs() < 1e-5);
    assert!((zero_r.normal - Vec3::NEG_X).length() < 1e-5);

    // Invalid inputs cleanly return None.
    assert!(
        sweep_capsule_sphere(
            Vec3::ZERO,
            Vec3::X,
            Vec3::ZERO,
            Vec3::X,
            -0.01,
            Vec3::ZERO,
            0.1
        )
        .is_none()
    );
    assert!(
        sweep_capsule_sphere(
            Vec3::ZERO,
            Vec3::X,
            Vec3::ZERO,
            Vec3::X,
            0.1,
            Vec3::ZERO,
            -0.01
        )
        .is_none()
    );
    assert!(
        sweep_capsule_sphere(
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::X,
            Vec3::ZERO,
            Vec3::X,
            0.1,
            Vec3::ZERO,
            0.1,
        )
        .is_none()
    );
    assert!(
        sweep_capsule_sphere(
            Vec3::ZERO,
            Vec3::X,
            Vec3::ZERO,
            Vec3::X,
            f32::INFINITY,
            Vec3::ZERO,
            0.1,
        )
        .is_none()
    );
}

#[test]
fn seeded_twisting_sweeps_match_dense_f64_oracle() {
    let mut rng = Rng::stream(0x2080_2080_cafe_babe, "sweep-capsule-sphere-oracle");
    let mut hit_count = 0usize;
    let mut miss_count = 0usize;
    let mut interior_hits = 0usize;

    for case in 0..600 {
        let mut rand_vec =
            |lo: f32, hi: f32| Vec3::new(rng.range(lo, hi), rng.range(lo, hi), rng.range(lo, hi));
        let a0 = rand_vec(-1.2, 1.2);
        let b0 = rand_vec(-1.2, 1.2);
        let a1 = rand_vec(-1.2, 1.2);
        let b1 = rand_vec(-1.2, 1.2);
        let c = rand_vec(-0.4, 0.4);
        let cap_r = rng.range(0.01, 0.15);
        let sphere_r = rng.range(0.01, 0.15);
        let r_sum = f64::from(cap_r) + f64::from(sphere_r);

        let result = sweep_capsule_sphere(a0, b0, a1, b1, cap_r, c, sphere_r);

        // Dense 4,000-sample oracle over [0, 1].
        const STEPS: usize = 4000;
        let mut oracle_first_strict: Option<f64> = None;
        let mut oracle_min_dist = f64::INFINITY;
        for i in 0..=STEPS {
            let t = (i as f64) / (STEPS as f64);
            let (_, d) = segment_sphere_dist_f64(a0, b0, a1, b1, c, t);
            if d < oracle_min_dist {
                oracle_min_dist = d;
            }
            if oracle_first_strict.is_none() && d <= r_sum - 1e-4 {
                oracle_first_strict = Some(t);
            }
        }

        match result {
            Some(hit) => {
                hit_count += 1;
                assert_no_neg_zero(hit);
                if hit.u > 0.01 && hit.u < 0.99 && hit.t > 0.0 {
                    interior_hits += 1;
                }
                let (u_eval, d_eval) = segment_sphere_dist_f64(a0, b0, a1, b1, c, f64::from(hit.t));
                assert!(
                    d_eval <= r_sum + f64::from(SWEEP_TANGENT_TOLERANCE) + 1e-5,
                    "case {case}: hit dist {d_eval} > R {r_sum} (hit={hit:?})"
                );
                assert!(
                    (f64::from(hit.u) - u_eval).abs() < 1e-4,
                    "case {case}: hit.u={} vs u_eval={u_eval}",
                    hit.u
                );
                assert!((hit.normal.length() - 1.0).abs() < 1e-4);
                if hit.t > 0.0 {
                    assert_eq!(hit.depth, 0.0);
                }
                // Must never report a hit later than the oracle's strict interior crossing,
                // and no strictly earlier sample may penetrate below `r_sum - 1e-5`.
                if let Some(t_strict) = oracle_first_strict {
                    assert!(
                        f64::from(hit.t) <= t_strict + 2e-3,
                        "case {case}: missed earlier hit! hit.t={} vs oracle={t_strict}",
                        hit.t
                    );
                }
                if hit.t > 5e-4 {
                    let check_before = f64::from(hit.t) - 5e-4;
                    for s in 0..=64 {
                        let tp = check_before * (s as f64) / 64.0;
                        let (_, dp) = segment_sphere_dist_f64(a0, b0, a1, b1, c, tp);
                        assert!(
                            dp >= r_sum - 1e-5,
                            "case {case}: earlier penetration at t={tp} (d={dp} < R={r_sum}) before hit.t={}",
                            hit.t
                        );
                    }
                }
            }
            None => {
                miss_count += 1;
                assert!(
                    oracle_first_strict.is_none() && oracle_min_dist >= r_sum - 1e-4,
                    "case {case}: false negative! oracle_min_dist={oracle_min_dist}, R={r_sum}"
                );
            }
        }
    }

    // Non-vacuous guards: ensure hits, misses, and genuine interior rotating hits all occurred.
    assert!(hit_count >= 50, "too few hits: {hit_count}");
    assert!(miss_count >= 100, "too few misses: {miss_count}");
    assert!(
        interior_hits >= 20,
        "too few interior hits: {interior_hits}"
    );
}

#[test]
fn adversarial_stage2_stretching_submicron_high_aspect_and_boundary_regressions() {
    // 1. P1 Counterexample 1: stretching capsule in Stage 2 where Q_{r_tol}' stays strictly
    //    negative across an interior minimum (t ≈ 0.0124) and local maximum (t ≈ 0.25).
    let ce1 = sweep_capsule_sphere(
        Vec3::new(-6.388_200_7e-6, -0.005_063_882, 0.020_000_1),
        Vec3::new(-6.388_200_7e-6, 0.004_936_118, 0.020_000_1),
        Vec3::new(-0.055_006_39, -0.005_063_882, 0.020_000_02),
        Vec3::new(0.054_993_61, 0.004_936_118, 0.020_000_02),
        0.0,
        Vec3::ZERO,
        0.02,
    )
    .expect("CE1 stretching Stage 2 grazing tangent must hit");
    assert_no_neg_zero(ce1);
    assert!(
        (ce1.t - 0.0124).abs() < 1e-3,
        "CE1 must pinpoint interior minimum t≈0.0124, got t={}",
        ce1.t
    );
    assert_eq!(ce1.depth, 0.0);

    // 2. P1 Counterexample 2: stretching r=0 capsule with two interior minima (t ≈ 0.0940 deeper
    //    and t ≈ 0.7106 shallower) separated by a local max inside a single Q_{r_tol} bracket.
    let ce2 = sweep_capsule_sphere(
        Vec3::new(-4.774_122_4e-8, -0.000_500_238_73, 2.105_263_1e-7),
        Vec3::new(-4.774_122_4e-8, 0.000_499_761_3, 2.105_263_1e-7),
        Vec3::new(-0.002_250_047_6, -0.000_500_238_73, -2.631_578_9e-8),
        Vec3::new(0.002_249_952_2, 0.000_499_761_3, -2.631_578_9e-8),
        0.0,
        Vec3::ZERO,
        0.0,
    )
    .expect("CE2 double-minimum stretching Stage 2 tangent must hit");
    assert_no_neg_zero(ce2);
    assert!(
        (ce2.t - 0.0940).abs() < 2e-3,
        "CE2 must pinpoint deeper interior minimum t≈0.0940, got t={}",
        ce2.t
    );
    assert_eq!(ce2.depth, 0.0);

    // 3. Two disconnected Stage 2 grazing components: returns the earliest grazing encounter.
    let two_comp = sweep_capsule_sphere(
        Vec3::new(-0.5, 0.8e-6, 0.0),
        Vec3::new(-2.833_333_3, 0.1e-6, 0.85e-5),
        Vec3::new(2.833_333_3, 0.8e-6, 0.0),
        Vec3::new(0.5, 0.1e-6, -0.15e-5),
        0.0,
        Vec3::ZERO,
        0.0,
    )
    .expect("earliest disconnected Stage 2 encounter must hit");
    assert_no_neg_zero(two_comp);
    assert!(
        (two_comp.t - 0.1582).abs() < 5e-3,
        "expected earliest grazing encounter t≈0.1582, got t={}",
        two_comp.t
    );
    assert_eq!(two_comp.depth, 0.0);

    // 4. Sub-micron tangent (`cap_r = sphere_r = 1e-7`): geometric normal must be +Y, not motion fallback.
    let submicron = sweep_capsule_sphere(
        Vec3::new(-1.0, 2e-7, -0.5),
        Vec3::new(-1.0, 2e-7, 0.5),
        Vec3::new(1.0, 2e-7, -0.5),
        Vec3::new(1.0, 2e-7, 0.5),
        1e-7,
        Vec3::ZERO,
        1e-7,
    )
    .expect("sub-micron tangent must hit");
    assert_no_neg_zero(submicron);
    assert!(
        (submicron.normal - Vec3::Y).length() < 1e-4,
        "sub-micron geometric normal must be +Y, got {:?}",
        submicron.normal
    );
    assert!((submicron.point - Vec3::new(0.0, 1e-7, 0.0)).length() < 1e-8);

    // 5. High-aspect tiny-displacement sweep (`100 m` rod moving `5e-11 m` past `2e-11 m` sphere):
    //    Stage 1 must detect exact entry t ≈ 0.1536, not skip endpoint sweep and fall back to t = 0.5.
    let high_aspect = sweep_capsule_sphere(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 100.0),
        Vec3::new(5e-11, 0.0, 0.0),
        Vec3::new(5e-11, 0.0, 100.0),
        1e-11,
        Vec3::new(2.5e-11, 1e-11, 0.0),
        1e-11,
    )
    .expect("high-aspect tiny-displacement Stage 1 hit");
    assert_no_neg_zero(high_aspect);
    let expected_ha_t = (2.5e-11_f64 - (3.0_f64).sqrt() * 1e-11_f64) / 5e-11_f64;
    assert!(
        (f64::from(high_aspect.t) - expected_ha_t).abs() < 1e-4,
        "expected Stage 1 entry t≈{expected_ha_t}, got {}",
        high_aspect.t
    );
    assert_eq!(high_aspect.u, 0.0);
    let expected_ha_n = Vec3::new(-(3.0_f32).sqrt() * 0.5, -0.5, 0.0);
    assert!(
        (high_aspect.normal - expected_ha_n).length() < 1e-4,
        "high_aspect must compute geometric normal {:?}, got {:?}",
        expected_ha_n,
        high_aspect.normal
    );

    // 5b. Citardauq cancellation-free tiny-displacement endpoint contact (`t_closest >> 1`).
    let tiny_disp = sweep_capsule_sphere(
        Vec3::new(-1e-14, 0.0, 0.0),
        Vec3::new(-1e-14, 0.0, 0.0),
        Vec3::new(1e-14, 0.0, 0.0),
        Vec3::new(1e-14, 0.0, 0.0),
        1.0,
        Vec3::new(1.0, 0.0, 0.0),
        0.0,
    )
    .expect("tiny-displacement endpoint hit");
    assert_no_neg_zero(tiny_disp);
    assert!(
        (tiny_disp.t - 0.5).abs() < 1e-3,
        "Citardauq entry must not cancel when t_closest >> 1: got t={}",
        tiny_disp.t
    );

    // 6. Exact t == 0.0 surface touch (`dist == R, depth == 0.0`), endpoint grazing tangents (u=0, u=1),
    //    and f32 radius-sum / witness-point overflow rejection.
    let touch0 = sweep_capsule_sphere(
        Vec3::new(0.0, 0.03, -0.5),
        Vec3::new(0.0, 0.03, 0.5),
        Vec3::new(0.0, 1.03, -0.5),
        Vec3::new(0.0, 1.03, 0.5),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("exact t=0 surface touch must hit");
    assert_eq!(touch0.t, 0.0);
    assert_eq!(touch0.depth, 0.0);
    assert!((touch0.normal - Vec3::Y).length() < 1e-6);

    let u0_tangent = sweep_capsule_sphere(
        Vec3::new(-0.5, 0.03 + 2e-7, 0.0),
        Vec3::new(-0.5, 1.03, 0.0),
        Vec3::new(0.5, 0.03 + 2e-7, 0.0),
        Vec3::new(0.5, 1.03, 0.0),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("u=0 endpoint grazing tangent must hit");
    assert!((u0_tangent.t - 0.5).abs() < 1e-4 && u0_tangent.u == 0.0 && u0_tangent.depth == 0.0);

    let u1_tangent = sweep_capsule_sphere(
        Vec3::new(-0.5, 1.03, 0.0),
        Vec3::new(-0.5, 0.03 + 2e-7, 0.0),
        Vec3::new(0.5, 1.03, 0.0),
        Vec3::new(0.5, 0.03 + 2e-7, 0.0),
        0.01,
        Vec3::ZERO,
        0.02,
    )
    .expect("u=1 endpoint grazing tangent must hit");
    assert!(
        (u1_tangent.t - 0.5).abs() < 1e-4
            && (u1_tangent.u - 1.0).abs() < 1e-6
            && u1_tangent.depth == 0.0
    );

    // Radius sum overflow (`3e38 + 3e38 > f32::MAX`) and witness point overflow (`3e38 + 1e38 > f32::MAX`)
    // cleanly return None instead of Inf fields.
    assert!(
        sweep_capsule_sphere(
            Vec3::ZERO,
            Vec3::X,
            Vec3::ZERO,
            Vec3::X,
            3e38,
            Vec3::ZERO,
            3e38,
        )
        .is_none()
    );
    assert!(
        sweep_capsule_sphere(
            Vec3::new(3.3e38, 0.0, 0.0),
            Vec3::new(3.3e38, 0.0, 0.0),
            Vec3::new(3.3e38, 0.0, 0.0),
            Vec3::new(3.3e38, 0.0, 0.0),
            0.0,
            Vec3::new(3.0e38, 0.0, 0.0),
            1.0e38,
        )
        .is_none()
    );
}
