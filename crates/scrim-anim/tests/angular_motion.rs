//! Deterministic integration tests for `MotionAnalyzer::analyze_angular_motion` (Issue #280).

use scrim_anim::{
    AngularMotionReport, AngularPeakEvent, BoneAngularPeakEvent, MAX_POSE_COORD, MAX_POSE_SCALE,
    MAX_SKELETON_BONES, MIN_POSE_SCALE, MotionAnalyzer, MotionFrame, Trs,
};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial as sp;

fn make_frame(dt: f32, body_rot: Quat, bone_rots: &[Quat]) -> MotionFrame {
    MotionFrame {
        dt,
        body_pos: Vec3::ZERO,
        body_rot,
        model_bones: bone_rots
            .iter()
            .enumerate()
            .map(|(i, &r)| Trs::from_tr(Vec3::new(0.0, i as f32 * 0.5, 0.0), r))
            .collect(),
        local_bones: None,
    }
}

#[test]
fn issue_280_planted_feet_orientation_snap_repro() {
    let dt = 1.0_f32 / 30.0;
    let build = |yaws: [f32; 7]| -> Vec<MotionFrame> {
        yaws.into_iter()
            .map(|deg| MotionFrame {
                dt,
                body_pos: Vec3::ZERO,
                body_rot: Quat::IDENTITY,
                model_bones: vec![
                    Trs::from_tr(Vec3::Y * 1.57, sp::quat_from_rotation_y(deg.to_radians())),
                    Trs::from_translation(Vec3::NEG_X * 0.11),
                    Trs::from_translation(Vec3::X * 0.11),
                ],
                local_bones: None,
            })
            .collect()
    };

    let still = build([0.0; 7]);
    let steady = build([0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0]);
    let snap = build([0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]);

    // Confirm the original position-only heuristic cannot distinguish these three traces.
    let s_still = MotionAnalyzer::analyze(&still, Some([1, 2]), None, 1e-5);
    let s_steady = MotionAnalyzer::analyze(&steady, Some([1, 2]), None, 1e-5);
    let s_snap = MotionAnalyzer::analyze(&snap, Some([1, 2]), None, 1e-5);
    assert_eq!(s_still, s_steady);
    assert_eq!(s_still, s_snap);
    assert_eq!(s_snap.peak_bone_jerk, 0.0);
    assert_eq!(s_snap.max_zigzag_jitter, 0);
    assert_eq!(s_snap.planted_slide_ratio, 0.0);

    // 1. Still trace: exact zeros with deterministic first-step events.
    let r_still = MotionAnalyzer::analyze_angular_motion(&still, &[0, 1, 2]).unwrap();
    assert_eq!(r_still.total_frames, 7);
    assert_eq!(r_still.speed_steps, 6);
    assert_eq!(r_still.accel_steps, 5);
    assert_eq!(r_still.body.peak_speed_rad_s, Some(0.0));
    assert_eq!(r_still.body.peak_vel_change_rad_s, Some(0.0));
    assert_eq!(r_still.body.peak_accel_rad_s2, Some(0.0));
    assert_eq!(
        r_still.model_bones.worst_speed,
        Some(BoneAngularPeakEvent {
            frame_index: 1,
            bone_index: 0,
            value: 0.0,
        })
    );
    assert_eq!(
        r_still.model_bones.worst_vel_change,
        Some(BoneAngularPeakEvent {
            frame_index: 2,
            bone_index: 0,
            value: 0.0,
        })
    );
    assert_eq!(
        r_still.model_bones.worst_accel,
        Some(BoneAngularPeakEvent {
            frame_index: 2,
            bone_index: 0,
            value: 0.0,
        })
    );
    assert_eq!(r_still.world_bones, r_still.model_bones);

    // 2. Steady 90 deg/s turn: exact speed, near-zero velocity change & acceleration.
    let r_steady = MotionAnalyzer::analyze_angular_motion(&steady, &[0, 1, 2]).unwrap();
    let expected_steady_rad_s = 90.0_f32.to_radians();
    assert!(
        (r_steady.model_bones.peak_speed_rad_s.unwrap() - expected_steady_rad_s).abs() < 1e-4,
        "steady peak_speed={:?}",
        r_steady.model_bones.peak_speed_rad_s
    );
    assert_eq!(r_steady.model_bones.worst_speed.unwrap().bone_index, 0);
    assert!(
        r_steady.model_bones.peak_vel_change_rad_s.unwrap() < 1e-4,
        "steady vel_change={:?}",
        r_steady.model_bones.peak_vel_change_rad_s
    );
    assert!(
        r_steady.model_bones.peak_accel_rad_s2.unwrap() < 1e-2,
        "steady accel={:?}",
        r_steady.model_bones.peak_accel_rad_s2
    );
    assert_eq!(r_steady.body.peak_speed_rad_s, Some(0.0));

    // 3. Snap (+90 deg on frame 3, -90 deg back on frame 4):
    //    2700 deg/s speed on frame 3, 5400 deg/s reversal vel change on frame 4.
    let r_snap = MotionAnalyzer::analyze_angular_motion(&snap, &[0, 1, 2]).unwrap();
    let expected_snap_speed = 2700.0_f32.to_radians();
    let expected_snap_dv = 5400.0_f32.to_radians();
    let expected_snap_accel = expected_snap_dv / dt;
    let ws = r_snap.model_bones.worst_speed.unwrap();
    assert_eq!(ws.frame_index, 3);
    assert_eq!(ws.bone_index, 0);
    assert!((ws.value - expected_snap_speed).abs() < 1e-3);
    assert_eq!(r_snap.model_bones.peak_speed_rad_s, Some(ws.value));

    let wdv = r_snap.model_bones.worst_vel_change.unwrap();
    assert_eq!(wdv.frame_index, 4);
    assert_eq!(wdv.bone_index, 0);
    assert!((wdv.value - expected_snap_dv).abs() < 1e-3);
    assert_eq!(r_snap.model_bones.peak_vel_change_rad_s, Some(wdv.value));

    let wa = r_snap.model_bones.worst_accel.unwrap();
    assert_eq!(wa.frame_index, 4);
    assert_eq!(wa.bone_index, 0);
    assert!((wa.value - expected_snap_accel).abs() < 0.05);
    assert_eq!(r_snap.model_bones.peak_accel_rad_s2, Some(wa.value));

    // World matches model when body_rot is identity.
    assert_eq!(r_snap.world_bones, r_snap.model_bones);
    assert_eq!(r_snap.body.peak_speed_rad_s, Some(0.0));
}

#[test]
fn double_cover_sign_flips_measure_exact_zero_and_preserve_motion() {
    let body_q = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_y(0.73),
        sp::quat_from_rotation_x(-0.41),
    ));
    let bone_q = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_z(1.12),
        sp::quat_from_rotation_y(-0.29),
    ));
    // Also exercise an exact half-turn quaternion with signed `-0.0` components.
    let half_q = Quat::from_xyzw(-0.0, 1.0, -0.0, -0.0);

    let constant_frames = vec![
        make_frame(0.0, body_q, &[bone_q, half_q]),
        make_frame(1.0 / 60.0, -body_q, &[bone_q, -half_q]),
        make_frame(1.0 / 30.0, body_q, &[-bone_q, half_q]),
        make_frame(1.0 / 24.0, -body_q, &[-bone_q, -half_q]),
        make_frame(1.0 / 60.0, body_q, &[bone_q, half_q]),
    ];

    let r = MotionAnalyzer::analyze_angular_motion(&constant_frames, &[0, 1]).unwrap();
    for v in [
        r.body.peak_speed_rad_s,
        r.body.peak_vel_change_rad_s,
        r.body.peak_accel_rad_s2,
        r.model_bones.peak_speed_rad_s,
        r.model_bones.peak_vel_change_rad_s,
        r.model_bones.peak_accel_rad_s2,
        r.world_bones.peak_speed_rad_s,
        r.world_bones.peak_vel_change_rad_s,
        r.world_bones.peak_accel_rad_s2,
    ] {
        assert_eq!(v.unwrap().to_bits(), 0.0_f32.to_bits());
    }

    // Flipping arbitrary frames' signs on an active 3D motion trace must produce a bit-identical report.
    let base: Vec<MotionFrame> = (0..8)
        .map(|i| {
            let t = i as f32 * 0.1;
            let b = sp::quat_from_rotation_y(t * 0.8);
            let m0 = sp::quat_from_rotation_x(t * t * 1.4);
            let m1 = sp::quat_from_rotation_z(-t * 1.2);
            make_frame(if i == 0 { 0.0 } else { 0.05 }, b, &[m0, m1])
        })
        .collect();
    let flipped: Vec<MotionFrame> = base
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut out = f.clone();
            if i % 2 == 1 {
                out.body_rot = -out.body_rot;
            }
            if i % 3 == 0 {
                out.model_bones[0].rotation = -out.model_bones[0].rotation;
            }
            if i % 2 == 0 {
                out.model_bones[1].rotation = -out.model_bones[1].rotation;
            }
            out
        })
        .collect();

    let r_base = MotionAnalyzer::analyze_angular_motion(&base, &[0, 1]).unwrap();
    let r_flip = MotionAnalyzer::analyze_angular_motion(&flipped, &[0, 1]).unwrap();
    assert_eq!(r_base, r_flip);
    assert!(r_base.body.peak_speed_rad_s.unwrap() > 0.5);
    assert!(r_base.model_bones.peak_accel_rad_s2.unwrap() > 1.0);
}

#[test]
fn constant_speed_direction_reversal_and_axis_jump() {
    let dt = 0.05_f32;
    let speed = 120.0_f32.to_radians(); // 2*pi/3 rad/s
    let step_deg = 6.0_f32; // 6 deg per 0.05 s = 120 deg/s

    // Reversal: +6, +6, +6, -6, -6, -6 deg about Y.
    let yaws = [0.0_f32, 6.0, 12.0, 18.0, 12.0, 6.0, 0.0];
    let frames: Vec<MotionFrame> = yaws
        .into_iter()
        .enumerate()
        .map(|(i, deg)| {
            make_frame(
                if i == 0 { 0.0 } else { dt },
                sp::quat_from_rotation_y(deg.to_radians()),
                &[Quat::IDENTITY],
            )
        })
        .collect();
    let r = MotionAnalyzer::analyze_angular_motion(&frames, &[0]).unwrap();
    assert!((r.body.peak_speed_rad_s.unwrap() - speed).abs() < 1e-4);
    // Reversal happens on step 3 -> 4 (frame_index == 4): ||(-w) - (+w)|| = 2 * speed.
    assert_eq!(r.body.worst_vel_change.unwrap().frame_index, 4);
    assert!((r.body.peak_vel_change_rad_s.unwrap() - 2.0 * speed).abs() < 1e-4);
    assert_eq!(r.body.worst_accel.unwrap().frame_index, 4);
    assert!((r.body.peak_accel_rad_s2.unwrap() - (2.0 * speed / dt)).abs() < 1e-2);
    assert_eq!(r.model_bones.peak_speed_rad_s, Some(0.0));
    assert_eq!(r.world_bones.worst_vel_change.unwrap().frame_index, 4);
    assert!((r.world_bones.peak_vel_change_rad_s.unwrap() - 2.0 * speed).abs() < 1e-4);

    // 90-degree spatial axis jump starting from a non-identity 3D orientation `q0`
    // (where `ω_1^b != ω_1^s`, so mixing spatial and body-fixed frames would fail):
    // +X spatial step then +Y spatial step => ||w_y - w_x|| = sqrt(2) * speed.
    let q0 = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_z(0.95),
        sp::quat_from_rotation_y(-0.62),
    ));
    let q1 = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_x(step_deg.to_radians()),
        q0,
    ));
    let q2 = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_y(step_deg.to_radians()),
        q1,
    ));
    let axis_frames = vec![
        make_frame(0.0, q0, &[Quat::IDENTITY]),
        make_frame(dt, q1, &[Quat::IDENTITY]),
        make_frame(dt, q2, &[Quat::IDENTITY]),
    ];
    let ra = MotionAnalyzer::analyze_angular_motion(&axis_frames, &[]).unwrap();
    let expected_dv = 2.0_f32.sqrt() * speed;
    let expected_accel = expected_dv / dt;
    assert!((ra.body.peak_speed_rad_s.unwrap() - speed).abs() < 1e-4);
    assert!((ra.body.peak_vel_change_rad_s.unwrap() - expected_dv).abs() < 1e-4);
    assert_eq!(ra.body.worst_vel_change.unwrap().frame_index, 2);
    assert!((ra.body.peak_accel_rad_s2.unwrap() - expected_accel).abs() < 2e-2);
    assert_eq!(ra.body.worst_accel.unwrap().frame_index, 2);
}

#[test]
fn small_angle_branch_and_f64_ranking_on_f32_tie() {
    // Exercise the `v_len <= SMALL_SIN_RATIO * w_pos` branch (`v_len = 5e-9`, `theta ≈ 1e-8 rad`)
    // directly, including exact reversal (`dv ≈ 2e-8 / dt`).
    let dt = 0.01_f32;
    let tiny = Quat::from_xyzw(0.0, 5e-9, 0.0, 1.0);
    let tiny_frames = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(dt, tiny, &[]),
        make_frame(dt, Quat::IDENTITY, &[]),
    ];
    let rt = MotionAnalyzer::analyze_angular_motion(&tiny_frames, &[]).unwrap();
    let expected_speed = 1e-8_f32 / dt; // 1e-6 rad/s
    let expected_dv = 2e-8_f32 / dt; // 2e-6 rad/s
    assert!(
        (rt.body.peak_speed_rad_s.unwrap() - expected_speed).abs() < 1e-11,
        "small-angle speed={:?}, expected {expected_speed}",
        rt.body.peak_speed_rad_s
    );
    assert!(
        (rt.body.peak_vel_change_rad_s.unwrap() - expected_dv).abs() < 1e-11,
        "small-angle dv={:?}, expected {expected_dv}",
        rt.body.peak_vel_change_rad_s
    );
    assert!(
        (rt.body.peak_accel_rad_s2.unwrap() - expected_dv / dt).abs() < 1e-9,
        "small-angle accel={:?}",
        rt.body.peak_accel_rad_s2
    );

    // Exercise `f64` ranking when two distinct `f64` steps round to the identical `f32`:
    // Adding an orthogonal `1e-5` component shifts `theta` by `~1.73e-10` (strictly larger in `f64`,
    // `~688x` below `f32` ULP at `1.047` so both speeds round to the bit-identical `f32`).
    let qa = Quat::from_xyzw(0.0, 0.5, 0.0, 0.866_025_4);
    let qb = Quat::from_xyzw(1e-5, 0.5, 0.0, 0.866_025_4);
    let tie_f64_frames = vec![
        make_frame(0.0, Quat::IDENTITY, &[Quat::IDENTITY, Quat::IDENTITY]),
        make_frame(1.0, Quat::IDENTITY, &[qa, qb]),
    ];
    let r_a = MotionAnalyzer::analyze_angular_motion(&tie_f64_frames, &[0]).unwrap();
    let r_b = MotionAnalyzer::analyze_angular_motion(&tie_f64_frames, &[1]).unwrap();
    assert_eq!(
        r_a.model_bones.peak_speed_rad_s,
        r_b.model_bones.peak_speed_rad_s
    );
    let r_both = MotionAnalyzer::analyze_angular_motion(&tie_f64_frames, &[0, 1]).unwrap();
    assert_eq!(r_both.model_bones.worst_speed.unwrap().bone_index, 1);
    assert_eq!(
        r_both.model_bones.peak_speed_rad_s,
        Some(r_both.model_bones.worst_speed.unwrap().value)
    );
}

#[test]
fn unequal_dt_constant_speed_and_exact_constant_acceleration() {
    let dts = [0.0_f32, 0.02, 0.05, 0.01, 0.07, 0.03];
    let mut times = vec![0.0_f32];
    for &d in &dts[1..] {
        times.push(*times.last().unwrap() + d);
    }

    // 1. Constant speed omega = 1.5 rad/s on unequal dt => zero acceleration.
    let omega = 1.5_f32;
    let const_speed_frames: Vec<MotionFrame> = dts
        .iter()
        .zip(&times)
        .map(|(&dt, &t)| make_frame(dt, sp::quat_from_rotation_z(omega * t), &[]))
        .collect();
    let r_cs = MotionAnalyzer::analyze_angular_motion(&const_speed_frames, &[]).unwrap();
    assert!((r_cs.body.peak_speed_rad_s.unwrap() - omega).abs() < 1e-4);
    assert!(r_cs.body.peak_vel_change_rad_s.unwrap() < 1e-4);
    assert!(r_cs.body.peak_accel_rad_s2.unwrap() < 5e-3);

    // 2. Constant angular acceleration alpha = 4.0 rad/s^2 (theta(t) = 0.5 * alpha * t^2):
    //    midpoint spacing 0.5 * (dt_{i-1} + dt_i) recovers exact alpha on arbitrary unequal dt!
    let alpha = 4.0_f32;
    let const_accel_frames: Vec<MotionFrame> = dts
        .iter()
        .zip(&times)
        .map(|(&dt, &t)| make_frame(dt, sp::quat_from_rotation_x(0.5 * alpha * t * t), &[]))
        .collect();
    let r_ca = MotionAnalyzer::analyze_angular_motion(&const_accel_frames, &[]).unwrap();
    assert!(
        (r_ca.body.peak_accel_rad_s2.unwrap() - alpha).abs() < 2e-3,
        "expected exact constant alpha={alpha}, got {:?}",
        r_ca.body.peak_accel_rad_s2
    );
    let n = times.len();
    let expected_peak_speed = alpha * 0.5 * (times[n - 2] + times[n - 1]);
    assert_eq!(r_ca.body.worst_speed.unwrap().frame_index, n - 1);
    assert!((r_ca.body.peak_speed_rad_s.unwrap() - expected_peak_speed).abs() < 1e-4);

    // 3. Same 30 deg angle over 0.1 s vs 0.01 s must flag the shorter-dt step as worst_speed.
    let q0 = Quat::IDENTITY;
    let q1 = sp::quat_from_rotation_y(30.0_f32.to_radians());
    let q2 = sp::quat_from_rotation_y(60.0_f32.to_radians());
    let step_frames = vec![
        make_frame(0.0, q0, &[]),
        make_frame(0.1, q1, &[]),
        make_frame(0.01, q2, &[]),
    ];
    let r_step = MotionAnalyzer::analyze_angular_motion(&step_frames, &[]).unwrap();
    assert_eq!(r_step.body.worst_speed.unwrap().frame_index, 2);
    assert!((r_step.body.peak_speed_rad_s.unwrap() - 30.0_f32.to_radians() / 0.01).abs() < 1e-3);

    // 4. Extreme large `dt = f32::MAX`: never overflows/panics, returns finite values & valid events.
    let max_dt_frames = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(f32::MAX, sp::quat_from_rotation_y(1.0), &[]),
        make_frame(f32::MAX, Quat::IDENTITY, &[]),
    ];
    let r_max = MotionAnalyzer::analyze_angular_motion(&max_dt_frames, &[]).unwrap();
    assert!(r_max.body.peak_speed_rad_s.unwrap().is_finite());
    assert!(r_max.body.peak_speed_rad_s.unwrap() > 0.0);
    assert!(r_max.body.peak_vel_change_rad_s.unwrap().is_finite());
    assert!(r_max.body.peak_vel_change_rad_s.unwrap() > 0.0);
    assert_eq!(r_max.body.worst_speed.unwrap().frame_index, 1);
    assert_eq!(r_max.body.worst_vel_change.unwrap().frame_index, 2);
    assert_eq!(r_max.body.peak_accel_rad_s2, Some(0.0));
    assert_eq!(
        r_max.body.worst_accel,
        Some(AngularPeakEvent {
            frame_index: 2,
            value: 0.0,
        })
    );
}

#[test]
fn body_relative_vs_world_counter_rotation_and_frame_invariance() {
    let dt = 1.0_f32 / 30.0;
    let yaws = [0.0_f32, 3.0, 6.0, 66.0, 69.0, 72.0];

    let frames: Vec<MotionFrame> = yaws
        .into_iter()
        .enumerate()
        .map(|(i, deg)| {
            let body_rot = sp::quat_from_rotation_y(deg.to_radians());
            make_frame(
                if i == 0 { 0.0 } else { dt },
                body_rot,
                &[body_rot.conjugate(), Quat::IDENTITY],
            )
        })
        .collect();

    let r_b0 = MotionAnalyzer::analyze_angular_motion(&frames, &[0]).unwrap();
    let expected_snap = 60.0_f32.to_radians() / dt;
    assert_eq!(r_b0.body.worst_speed.unwrap().frame_index, 3);
    assert!((r_b0.body.peak_speed_rad_s.unwrap() - expected_snap).abs() < 1e-3);
    assert_eq!(r_b0.model_bones.worst_speed.unwrap().frame_index, 3);
    assert_eq!(r_b0.model_bones.worst_speed.unwrap().bone_index, 0);
    assert!((r_b0.model_bones.peak_speed_rad_s.unwrap() - expected_snap).abs() < 1e-3);
    assert_eq!(r_b0.world_bones.peak_speed_rad_s, Some(0.0));
    assert_eq!(r_b0.world_bones.peak_vel_change_rad_s, Some(0.0));
    assert_eq!(r_b0.world_bones.peak_accel_rad_s2, Some(0.0));

    let r_b1 = MotionAnalyzer::analyze_angular_motion(&frames, &[1]).unwrap();
    assert_eq!(r_b1.model_bones.peak_speed_rad_s, Some(0.0));
    assert_eq!(r_b1.model_bones.peak_vel_change_rad_s, Some(0.0));
    assert_eq!(r_b1.world_bones.worst_speed.unwrap().frame_index, 3);
    assert_eq!(r_b1.world_bones.worst_speed.unwrap().bone_index, 1);
    assert!((r_b1.world_bones.peak_speed_rad_s.unwrap() - expected_snap).abs() < 1e-3);

    // Frame invariance under constant global Q0 and local Q1 offsets.
    let q0 = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_x(0.61),
        sp::quat_from_rotation_z(-0.83),
    ));
    let q1 = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_z(0.47),
        sp::quat_from_rotation_y(1.05),
    ));
    let compound: Vec<MotionFrame> = (0..6)
        .map(|i| {
            let a = i as f32 * 0.25;
            let body = sp::quat_from_rotation_y(a);
            let bone = sp::quat_from_rotation_x(a * a * 0.7);
            make_frame(if i == 0 { 0.0 } else { 0.04 }, body, &[bone])
        })
        .collect();
    let shifted: Vec<MotionFrame> = compound
        .iter()
        .map(|f| {
            let mut out = f.clone();
            out.body_rot = sp::normalize4(sp::quat_mul(q0, f.body_rot));
            out.model_bones[0].rotation =
                sp::normalize4(sp::quat_mul(f.model_bones[0].rotation, q1));
            out
        })
        .collect();
    let r_c = MotionAnalyzer::analyze_angular_motion(&compound, &[0]).unwrap();
    let r_s = MotionAnalyzer::analyze_angular_motion(&shifted, &[0]).unwrap();
    assert!((r_c.body.peak_speed_rad_s.unwrap() - r_s.body.peak_speed_rad_s.unwrap()).abs() < 1e-3);
    assert!(
        (r_c.model_bones.peak_vel_change_rad_s.unwrap()
            - r_s.model_bones.peak_vel_change_rad_s.unwrap())
        .abs()
            < 1e-3
    );
    assert!(
        (r_c.world_bones.peak_accel_rad_s2.unwrap() - r_s.world_bones.peak_accel_rad_s2.unwrap())
            .abs()
            < 5e-2
    );
}

#[test]
fn exact_half_turn_symmetry_boundaries_and_composed_world_half_turn() {
    let dt = 0.1_f32;
    let half_x = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
    let half_y = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);

    let half_z = Quat::from_xyzw(0.0, 0.0, 1.0, 0.0);
    let canon_dot_f64 = |a: Quat, b: Quat| -> f64 {
        let norm = |q: Quat| {
            let neg = [q.w, q.x, q.y, q.z]
                .into_iter()
                .find(|v| *v != 0.0)
                .is_some_and(|v| v < 0.0);
            let q = if neg { -q } else { q };
            let (x, y, z, w) = (
                f64::from(q.x),
                f64::from(q.y),
                f64::from(q.z),
                f64::from(q.w),
            );
            let inv = 1.0 / ((x * x + y * y) + (z * z + w * w)).sqrt();
            (x * inv, y * inv, z * inv, w * inv)
        };
        let (ax, ay, az, aw) = norm(a);
        let (bx, by, bz, bw) = norm(b);
        (ax * bx + ay * by) + (az * bz + aw * bw)
    };

    // 1. Two consecutive exact 180 deg turns about Y: speed = pi/dt, vel_change = 0.0.
    let double_half = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(dt, half_y, &[]),
        make_frame(dt, Quat::IDENTITY, &[]),
    ];
    let r_dh = MotionAnalyzer::analyze_angular_motion(&double_half, &[]).unwrap();
    assert!((r_dh.body.peak_speed_rad_s.unwrap() - std::f32::consts::PI / dt).abs() < 1e-4);
    assert_eq!(r_dh.body.peak_vel_change_rad_s, Some(0.0));
    assert_eq!(r_dh.body.peak_accel_rad_s2, Some(0.0));

    // 2. -179 deg then un-renormalized exact 180 deg about Y matches +179 deg and unequal-dt
    //    time-reversed order (verifying `|dot_f64| <= 1e-12` triggers `min_f64` pairing directly).
    let q_neg179_y = sp::quat_from_rotation_y((-179.0_f32).to_radians());
    let q_pos179_y = sp::quat_from_rotation_y(179.0_f32.to_radians());
    let q_neg_end_y = sp::quat_mul(half_y, q_neg179_y);
    let q_pos_end_y = sp::quat_mul(half_y, q_pos179_y);
    assert!(canon_dot_f64(q_neg_end_y, q_neg179_y).abs() <= 1e-12);
    assert!(canon_dot_f64(q_pos_end_y, q_pos179_y).abs() <= 1e-12);

    let dt_a = 0.08_f32;
    let dt_b = 0.12_f32;
    let neg_trace = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(dt_a, q_neg179_y, &[]),
        make_frame(dt_b, q_neg_end_y, &[]),
    ];
    let pos_trace = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(dt_a, q_pos179_y, &[]),
        make_frame(dt_b, q_pos_end_y, &[]),
    ];
    let rev_trace = vec![
        make_frame(0.0, q_neg_end_y, &[]),
        make_frame(dt_b, q_neg179_y, &[]),
        make_frame(dt_a, Quat::IDENTITY, &[]),
    ];
    let expected_unequal_dv = (179.0_f32.to_radians() / dt_a - std::f32::consts::PI / dt_b).abs();
    let expected_unequal_accel = expected_unequal_dv / (0.5 * (dt_a + dt_b));
    for trace in [&neg_trace, &pos_trace, &rev_trace] {
        let r = MotionAnalyzer::analyze_angular_motion(trace, &[]).unwrap();
        assert!((r.body.peak_vel_change_rad_s.unwrap() - expected_unequal_dv).abs() < 1e-3);
        assert!((r.body.peak_accel_rad_s2.unwrap() - expected_unequal_accel).abs() < 2e-2);
    }

    // 3. Un-renormalized rotated cardinal half-turns about both X and Y axes (exact `0.0`
    //    under pairwise `f64` dot reduction) plus composed `world_bones` half-turn (exercises
    //    non-zero `~1e-16 <= 1e-12` `f64` dot residual + `min_f64` pairing), and rotated
    //    `double_half` across X, Y, and Z.
    let basis = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_x(0.7),
        sp::quat_from_rotation_z(-0.5),
    ));
    let expected_1deg_dt = 1.0_f32.to_radians() / dt;
    let q_neg179_x = sp::quat_from_rotation_x((-179.0_f32).to_radians());
    let q_pos179_x = sp::quat_from_rotation_x(179.0_f32.to_radians());
    for (half_axis, q_neg179, q_pos179) in [
        (half_x, q_neg179_x, q_pos179_x),
        (half_y, q_neg179_y, q_pos179_y),
    ] {
        let f1_neg = sp::normalize4(sp::quat_mul(basis, q_neg179));
        let f2_neg = sp::quat_mul(f1_neg, half_axis);
        let f1_pos = sp::normalize4(sp::quat_mul(basis, q_pos179));
        let f2_pos = sp::quat_mul(f1_pos, half_axis);

        assert_eq!(canon_dot_f64(f2_neg, f1_neg), 0.0);
        assert_eq!(canon_dot_f64(f2_pos, f1_pos), 0.0);

        let rot_neg = vec![
            make_frame(0.0, basis, &[]),
            make_frame(dt, f1_neg, &[]),
            make_frame(dt, f2_neg, &[]),
        ];
        let rot_pos = vec![
            make_frame(0.0, basis, &[]),
            make_frame(dt, f1_pos, &[]),
            make_frame(dt, f2_pos, &[]),
        ];
        assert!(
            (MotionAnalyzer::analyze_angular_motion(&rot_neg, &[])
                .unwrap()
                .body
                .peak_vel_change_rad_s
                .unwrap()
                - expected_1deg_dt)
                .abs()
                < 2e-3
        );
        assert!(
            (MotionAnalyzer::analyze_angular_motion(&rot_pos, &[])
                .unwrap()
                .body
                .peak_vel_change_rad_s
                .unwrap()
                - expected_1deg_dt)
                .abs()
                < 2e-3
        );
    }
    // Composed `world_bones` half-turn under a rotated constant body (`basis * q_neg179_y` ->
    // `basis * quat_mul(half_y, q_neg179_y)`): exercises non-zero `0 < |dot_f64| <= 1e-12`
    // in `dquat_mul_canonical` and verifies `world_bones` pairs cleanly to `1 deg / dt`.
    let dmul_dot = |body: Quat, m1: Quat, m2: Quat| -> f64 {
        let to_d = |q: Quat| {
            let (x, y, z, w) = (
                f64::from(q.x),
                f64::from(q.y),
                f64::from(q.z),
                f64::from(q.w),
            );
            let inv = 1.0 / ((x * x + y * y) + (z * z + w * w)).sqrt();
            (x * inv, y * inv, z * inv, w * inv)
        };
        let mul = |a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)| {
            let x = (a.3 * b.0 + a.0 * b.3) + (a.1 * b.2 - a.2 * b.1);
            let y = (a.3 * b.1 - a.0 * b.2) + (a.1 * b.3 + a.2 * b.0);
            let z = (a.3 * b.2 + a.0 * b.1) + (a.2 * b.3 - a.1 * b.0);
            let w = (a.3 * b.3 - a.0 * b.0) - (a.1 * b.1 + a.2 * b.2);
            let inv = 1.0 / ((x * x + y * y) + (z * z + w * w)).sqrt();
            (x * inv, y * inv, z * inv, w * inv)
        };
        let bd = to_d(body);
        let w1 = mul(bd, to_d(m1));
        let w2 = mul(bd, to_d(m2));
        ((w2.0 * w1.0 + w2.1 * w1.1) + (w2.2 * w1.2 + w2.3 * w1.3)).abs()
    };
    let m1_4lane = sp::normalize4(sp::quat_mul(
        sp::quat_from_rotation_x(0.3),
        sp::quat_from_rotation_z(-0.4),
    ));
    let m0_4lane = sp::normalize4(sp::quat_mul(q_pos179_y, m1_4lane));
    let m2_4lane = sp::quat_mul(half_y, m1_4lane);
    let w_dot = dmul_dot(basis, m1_4lane, m2_4lane);
    assert!(
        w_dot > 0.0 && w_dot <= 1e-12,
        "composed world_bones exact half-turn should have 0 < |dot_f64| <= 1e-12, got {w_dot}"
    );
    let world_rot_half = vec![
        make_frame(0.0, basis, &[m0_4lane]),
        make_frame(dt, basis, &[m1_4lane]),
        make_frame(dt, basis, &[m2_4lane]),
    ];
    let r_wrh = MotionAnalyzer::analyze_angular_motion(&world_rot_half, &[0]).unwrap();
    assert!((r_wrh.world_bones.peak_vel_change_rad_s.unwrap() - expected_1deg_dt).abs() < 2e-3);
    for half_axis in [half_x, half_y, half_z] {
        let f1 = sp::quat_mul(basis, half_axis);
        assert_eq!(canon_dot_f64(f1, basis), 0.0);
        let rot_dh = vec![
            make_frame(0.0, basis, &[]),
            make_frame(dt, f1, &[]),
            make_frame(dt, basis, &[]),
        ];
        let r = MotionAnalyzer::analyze_angular_motion(&rot_dh, &[]).unwrap();
        assert!(
            r.body.peak_vel_change_rad_s.unwrap() < 1e-6,
            "rotated cardinal double_half should pair cleanly, got {:?}",
            r.body.peak_vel_change_rad_s
        );
    }

    // 4. Distinguishable < 180 deg reversal (`[0°, 179.999°, 0°]`, |dq.w| ≈ 8.7e-6) must NOT collapse,
    //    and `quat_from_rotation_y(PI)` (|w| ≈ 4.37e-8 > 1e-12 due to f32 PI rounding) keeps its
    //    unique shortest-arc sign (`peak_vel_change ≈ 2*pi/dt`).
    let q_179_999 = sp::quat_from_rotation_y(179.999_f32.to_radians());
    let near_rev = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(dt, q_179_999, &[]),
        make_frame(dt, Quat::IDENTITY, &[]),
    ];
    let r_near = MotionAnalyzer::analyze_angular_motion(&near_rev, &[]).unwrap();
    let expected_near = (2.0 * 179.999_f32.to_radians()) / dt;
    assert!((r_near.body.peak_vel_change_rad_s.unwrap() - expected_near).abs() < 1e-2);

    let q_pi_f32 = sp::quat_from_rotation_y(std::f32::consts::PI);
    let pi_f32_rev = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(dt, q_pi_f32, &[]),
        make_frame(dt, Quat::IDENTITY, &[]),
    ];
    let r_pi = MotionAnalyzer::analyze_angular_motion(&pi_f32_rev, &[]).unwrap();
    assert!(
        (r_pi.body.peak_vel_change_rad_s.unwrap() - (2.0 * std::f32::consts::PI / dt)).abs() < 1e-2
    );

    // 5. Composed `world_bones` exact 180 deg half-turn when body and model each turn +90 deg
    //    (`q90 * q90 = exact half_y` while neither body nor model alone is a half-turn).
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let q90 = Quat::from_xyzw(0.0, s, 0.0, s);
    let world_half = vec![
        make_frame(0.0, Quat::IDENTITY, &[Quat::IDENTITY]),
        make_frame(dt, q90, &[q90]),
        make_frame(dt, Quat::IDENTITY, &[Quat::IDENTITY]),
    ];
    let r_wh = MotionAnalyzer::analyze_angular_motion(&world_half, &[0]).unwrap();
    assert!((r_wh.body.peak_vel_change_rad_s.unwrap() - std::f32::consts::PI / dt).abs() < 1e-3);
    assert!(
        (r_wh.model_bones.peak_vel_change_rad_s.unwrap() - std::f32::consts::PI / dt).abs() < 1e-3
    );
    assert!((r_wh.world_bones.peak_speed_rad_s.unwrap() - std::f32::consts::PI / dt).abs() < 1e-3);
    assert!(
        r_wh.world_bones.peak_vel_change_rad_s.unwrap() < 1e-6,
        "composed world half-turn vel_change={:?}",
        r_wh.world_bones.peak_vel_change_rad_s
    );

    // 6. `Trs::compose` / `normalize4` re-rounding of a cardinal half-turn when `f32`
    //    re-rounding shifts `|dq.w| > 1e-12` (tested on both an in-range un-normalized parent
    //    and a `normalize4`-ed generic unit parent) preserves the unique shortest-arc sign.
    let norm_basis = sp::normalize4(Quat::from_xyzw(0.3, 0.37, 0.51, 0.73));
    for parent_q in [Quat::from_xyzw(0.3, 0.4, 0.5, 0.707_17), norm_basis] {
        let composed_half = Trs::compose(
            Trs::from_tr(Vec3::ZERO, parent_q),
            Trs::from_tr(Vec3::ZERO, half_x),
        )
        .rotation;
        let dot_abs = canon_dot_f64(composed_half, parent_q).abs();
        assert!(
            dot_abs > 1e-12,
            "expected Trs::compose re-rounding |dq.w| > 1e-12, got {dot_abs}"
        );
        let composed_rev = vec![
            make_frame(0.0, parent_q, &[]),
            make_frame(dt, composed_half, &[]),
            make_frame(dt, parent_q, &[]),
        ];
        let r_comp = MotionAnalyzer::analyze_angular_motion(&composed_rev, &[]).unwrap();
        assert!(
            (r_comp.body.peak_vel_change_rad_s.unwrap() - (2.0 * std::f32::consts::PI / dt)).abs()
                < 1e-2,
            "Trs::compose rerounded cardinal half-turn should keep unique sign, got {:?}",
            r_comp.body.peak_vel_change_rad_s
        );
    }

    // 7. Constant-speed yaw sweep crossing the +/-180 deg seam (`+170 -> -170 -> -150 deg`):
    //    step 1 has `dot(canonical(q1), canonical(q0)) ≈ -0.9848 < 0` (exercises `else if w < 0.0`)
    //    while step 2 has `dot ≈ +0.9848 > 0`, both rotating `+20 deg` about `+Y`.
    let dt_seam = 0.05_f32;
    let seam_frames = vec![
        make_frame(0.0, sp::quat_from_rotation_y(170.0_f32.to_radians()), &[]),
        make_frame(
            dt_seam,
            sp::quat_from_rotation_y((-170.0_f32).to_radians()),
            &[],
        ),
        make_frame(
            dt_seam,
            sp::quat_from_rotation_y((-150.0_f32).to_radians()),
            &[],
        ),
    ];
    let r_seam = MotionAnalyzer::analyze_angular_motion(&seam_frames, &[]).unwrap();
    let expected_seam_speed = 20.0_f32.to_radians() / dt_seam;
    assert!(
        (r_seam.body.peak_speed_rad_s.unwrap() - expected_seam_speed).abs() < 1e-4,
        "seam speed={:?}, expected {expected_seam_speed}",
        r_seam.body.peak_speed_rad_s
    );
    assert!(
        r_seam.body.peak_vel_change_rad_s.unwrap() < 1e-4,
        "seam vel_change={:?}",
        r_seam.body.peak_vel_change_rad_s
    );
    assert!(
        r_seam.body.peak_accel_rad_s2.unwrap() < 1e-2,
        "seam accel={:?}",
        r_seam.body.peak_accel_rad_s2
    );
}

#[test]
fn frame_counts_empty_bones_duplicates_and_tie_breaking() {
    // 0 frames: empty report, all None.
    let r0 = MotionAnalyzer::analyze_angular_motion(&[], &[0, 1]).unwrap();
    assert_eq!(r0, AngularMotionReport::default());

    // 1 frame: validated, 0 speed/accel steps, all None.
    let f0 = make_frame(0.0, Quat::IDENTITY, &[Quat::IDENTITY, Quat::IDENTITY]);
    let r1 = MotionAnalyzer::analyze_angular_motion(std::slice::from_ref(&f0), &[0, 1]).unwrap();
    assert_eq!(r1.total_frames, 1);
    assert_eq!(r1.speed_steps, 0);
    assert_eq!(r1.accel_steps, 0);
    assert_eq!(r1.body.peak_speed_rad_s, None);
    assert_eq!(r1.model_bones.peak_speed_rad_s, None);

    // 2 frames: speed populated, vel_change and accel remain None.
    let f1 = make_frame(
        0.1,
        sp::quat_from_rotation_y(0.5),
        &[Quat::IDENTITY, sp::quat_from_rotation_x(0.25)],
    );
    let r2 = MotionAnalyzer::analyze_angular_motion(&[f0, f1], &[1]).unwrap();
    assert_eq!(r2.total_frames, 2);
    assert_eq!(r2.speed_steps, 1);
    assert_eq!(r2.accel_steps, 0);
    assert_eq!(
        r2.body.worst_speed,
        Some(AngularPeakEvent {
            frame_index: 1,
            value: r2.body.peak_speed_rad_s.unwrap(),
        })
    );
    assert!((r2.body.peak_speed_rad_s.unwrap() - 5.0).abs() < 1e-4);
    assert_eq!(r2.body.peak_vel_change_rad_s, None);
    assert_eq!(r2.body.peak_accel_rad_s2, None);
    assert_eq!(r2.model_bones.worst_speed.unwrap().bone_index, 1);
    assert!((r2.model_bones.peak_speed_rad_s.unwrap() - 2.5).abs() < 1e-4);
    assert_eq!(r2.model_bones.peak_vel_change_rad_s, None);

    // Empty bones with zero-bone frames: body computed, bone summaries remain None.
    let no_bone_frames = vec![
        make_frame(0.0, Quat::IDENTITY, &[]),
        make_frame(0.1, sp::quat_from_rotation_y(0.3), &[]),
        make_frame(0.1, Quat::IDENTITY, &[]),
    ];
    let r_nb = MotionAnalyzer::analyze_angular_motion(&no_bone_frames, &[]).unwrap();
    assert!(r_nb.body.peak_speed_rad_s.unwrap() > 2.9);
    assert!(r_nb.body.peak_vel_change_rad_s.unwrap() > 5.9);
    assert_eq!(r_nb.model_bones.peak_speed_rad_s, None);
    assert_eq!(r_nb.world_bones.peak_speed_rad_s, None);

    // Tie-breaking: first frame wins; within same frame, caller `bones` input order wins;
    // duplicate bone entries deduplicate cleanly without changing tie order.
    let q_turn = sp::quat_from_rotation_y(0.4);
    let tied_frames = vec![
        make_frame(0.0, Quat::IDENTITY, &[Quat::IDENTITY; 3]),
        make_frame(0.1, Quat::IDENTITY, &[Quat::IDENTITY, q_turn, q_turn]),
        make_frame(0.1, Quat::IDENTITY, &[Quat::IDENTITY, q_turn, q_turn]),
        make_frame(0.1, Quat::IDENTITY, &[Quat::IDENTITY; 3]),
    ];
    let r_tied_21 = MotionAnalyzer::analyze_angular_motion(&tied_frames, &[2, 0, 2, 1]).unwrap();
    let r_tied_dedup = MotionAnalyzer::analyze_angular_motion(&tied_frames, &[2, 0, 1]).unwrap();
    assert_eq!(r_tied_21, r_tied_dedup);
    assert_eq!(r_tied_21.model_bones.worst_speed.unwrap().frame_index, 1);
    assert_eq!(r_tied_21.model_bones.worst_speed.unwrap().bone_index, 2);

    let r_tied_12 = MotionAnalyzer::analyze_angular_motion(&tied_frames, &[1, 2, 0]).unwrap();
    assert_eq!(r_tied_12.model_bones.worst_speed.unwrap().frame_index, 1);
    assert_eq!(r_tied_12.model_bones.worst_speed.unwrap().bone_index, 1);
}

#[test]
fn validation_rejects_malformed_inputs_and_overflows() {
    let valid_f = |dt: f32| make_frame(dt, Quat::IDENTITY, &[Quat::IDENTITY, Quat::IDENTITY]);

    let expect_err = |frames: &[MotionFrame], bones: &[usize], needle: &str| {
        let err = MotionAnalyzer::analyze_angular_motion(frames, bones).unwrap_err();
        assert_eq!(err.code, "E-ANIM", "expected E-ANIM, got {err:?}");
        assert!(
            err.message.contains(needle),
            "expected `{needle}` in `{}`",
            err.message
        );
    };

    // Out-of-bounds bones (empty frames, empty model_bones, 1 frame, late in slice, usize::MAX).
    expect_err(&[], &[MAX_SKELETON_BONES], "outside");
    expect_err(&[], &[usize::MAX], "outside");
    expect_err(&[make_frame(0.0, Quat::IDENTITY, &[])], &[0], "outside");
    expect_err(&[valid_f(0.0)], &[2], "outside");
    expect_err(&[valid_f(0.0), valid_f(0.1)], &[0, 1, 9], "outside");

    // Invalid dt on frame 0 (-0.0, negative, NaN, +/-inf) and frame >= 1 (0.0, negative, NaN, +/-inf).
    for bad0 in [-0.0_f32, -0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        expect_err(&[valid_f(bad0), valid_f(0.1)], &[0], "invalid dt");
    }
    for bad1 in [
        0.0_f32,
        -0.0,
        -0.01,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        expect_err(&[valid_f(0.0), valid_f(bad1)], &[0], "invalid dt");
    }

    // Overflowing body speed from extreme subnormal dt.
    let f_rot = make_frame(
        1e-40_f32,
        sp::quat_from_rotation_y(1.0),
        &[Quat::IDENTITY, Quat::IDENTITY],
    );
    expect_err(&[valid_f(0.0), f_rot], &[], "f32-overflowing");

    // Body and model stay individually finite (`0.8 / 4e-39 = 2e38 < f32::MAX`),
    // while composed world rotation (`1.6 / 4e-39 = 4e38 > f32::MAX`) overflows f32!
    let f_world_ovf = make_frame(
        4e-39_f32,
        sp::quat_from_rotation_y(0.8),
        &[sp::quat_from_rotation_y(0.8), Quat::IDENTITY],
    );
    expect_err(&[valid_f(0.0), f_world_ovf], &[0], "world bone 0");

    // Speed finite (~1e22 rad/s <= f32::MAX), but accel (~2e44 rad/s^2 > f32::MAX) overflows f32.
    let f_fast1 = make_frame(1e-22_f32, sp::quat_from_rotation_y(1.0), &[]);
    let f_fast2 = make_frame(1e-22_f32, Quat::IDENTITY, &[]);
    expect_err(
        &[make_frame(0.0, Quat::IDENTITY, &[]), f_fast1, f_fast2],
        &[],
        "velocity change or acceleration",
    );

    // Model-bone accel-only overflow while body stays stationary.
    let f_mfast1 = make_frame(1e-22_f32, Quat::IDENTITY, &[sp::quat_from_rotation_y(1.0)]);
    let f_mfast2 = make_frame(1e-22_f32, Quat::IDENTITY, &[Quat::IDENTITY]);
    expect_err(
        &[
            make_frame(0.0, Quat::IDENTITY, &[Quat::IDENTITY]),
            f_mfast1,
            f_mfast2,
        ],
        &[0],
        "model bone 0: non-finite or f32-overflowing angular velocity change or acceleration",
    );

    // Individual step speeds stay finite (`0.8 / 4e-39 = 2e38 < f32::MAX`),
    // while reversal `vel_change` (`1.6 / 4e-39 = 4e38 > f32::MAX`) overflows f32.
    let f_dv1 = make_frame(4e-39_f32, sp::quat_from_rotation_y(0.8), &[]);
    let f_dv2 = make_frame(4e-39_f32, Quat::IDENTITY, &[]);
    expect_err(
        &[make_frame(0.0, Quat::IDENTITY, &[]), f_dv1, f_dv2],
        &[],
        "velocity change or acceleration",
    );

    // Non-unit / zero / NaN body_rot and unselected bone rotation/translation.
    let mut bad_body = valid_f(0.0);
    bad_body.body_rot = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
    expect_err(&[bad_body], &[0], "unit quaternion");

    let mut bad_unselected_rot = valid_f(0.0);
    bad_unselected_rot.model_bones[1].rotation = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
    expect_err(&[bad_unselected_rot], &[0], "bone 1");

    let mut bad_unselected_pos = valid_f(0.0);
    bad_unselected_pos.model_bones[1].translation = Vec3::new(MAX_POSE_COORD * 2.0, 0.0, 0.0);
    expect_err(&[bad_unselected_pos], &[0], "bone 1");

    let mut bad_local_pos = valid_f(0.0);
    bad_local_pos.local_bones = Some(vec![
        Trs::IDENTITY,
        Trs::from_translation(Vec3::new(0.0, MAX_POSE_COORD * 2.0, 0.0)),
    ]);
    expect_err(&[bad_local_pos], &[0], "bone 1");

    // Invalid scales across model_bones and local_bones.
    for bad_scale in [
        0.0_f32,
        -1.0,
        MIN_POSE_SCALE * 0.5,
        MAX_POSE_SCALE * 2.0,
        f32::NAN,
    ] {
        let mut bad_ms = valid_f(0.0);
        bad_ms.model_bones[1].scale = Vec3::splat(bad_scale);
        expect_err(&[bad_ms], &[0], "bone 1");

        let mut bad_ls = valid_f(0.0);
        bad_ls.local_bones = Some(vec![
            Trs::IDENTITY,
            Trs {
                scale: Vec3::splat(bad_scale),
                ..Trs::IDENTITY
            },
        ]);
        expect_err(&[bad_ls], &[0], "bone 1");
    }

    // Out-of-range body_pos and bad local_bones length/transform.
    let mut bad_pos = valid_f(0.0);
    bad_pos.body_pos = Vec3::new(1e12, 0.0, 0.0);
    expect_err(&[bad_pos], &[0], "body");

    let mut bad_local_len = valid_f(0.0);
    bad_local_len.local_bones = Some(vec![Trs::IDENTITY]);
    expect_err(&[bad_local_len], &[0], "local bones");

    let mut bad_local_rot = valid_f(0.0);
    bad_local_rot.local_bones = Some(vec![
        Trs::IDENTITY,
        Trs::from_tr(Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)),
    ]);
    expect_err(&[bad_local_rot], &[0], "local");

    // Inconsistent model_bones length across frames (both shorter and longer).
    let short_f = make_frame(0.1, Quat::IDENTITY, &[Quat::IDENTITY]);
    expect_err(&[valid_f(0.0), short_f], &[0], "expected 2 model bones");
    let long_f = make_frame(0.1, Quat::IDENTITY, &[Quat::IDENTITY; 3]);
    expect_err(&[valid_f(0.0), long_f], &[0], "expected 2 model bones");

    // Exceeding MAX_SKELETON_BONES.
    let too_many = MotionFrame {
        dt: 0.0,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: vec![Trs::IDENTITY; MAX_SKELETON_BONES + 1],
        local_bones: None,
    };
    expect_err(&[too_many], &[], "exceed");
}
