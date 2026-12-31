//! Offline joint QA using only scrim-anim's public interface.
#![forbid(unsafe_code)]
use scrim_anim::*;
use scrim_math::{
    glam::{Quat, Vec3},
    spatial::{
        quat_from_rotation_x as rx, quat_from_rotation_y as ry, quat_from_rotation_z as rz,
        quat_mul,
    },
};

fn sample() -> MotionFrame {
    // Upper link points down. The forearm points along Z.
    let mut model_bones = vec![Trs::IDENTITY; 3];
    model_bones[0].translation = Vec3::Y * 0.3;
    model_bones[2].translation = Vec3::Z * 0.26;
    MotionFrame {
        dt: 1. / 60.,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones,
        local_bones: None,
    }
}

fn limit() -> JointAngleLimit {
    JointAngleLimit {
        reference: JointReference::BoneParent {
            parent: 1,
            child: 2,
        },
        frame: JointFrame {
            long_axis: Vec3::Z,
            flex_axis: Vec3::X,
            lateral_axis: Vec3::Y,
        },
        neutral_offset: Quat::IDENTITY,
        twist_deg: [-45., 45.],
        flex_deg: [-18., 32.],
        lateral_deg: [-20., 20.],
        twist_singularity_eps: 1e-5,
    }
}
fn plane(flip_normal: bool) -> JointAngleLimit {
    JointAngleLimit {
        frame: JointFrame {
            long_axis: Vec3::Z,
            flex_axis: Vec3::Y,
            lateral_axis: Vec3::NEG_X,
        },
        reference: JointReference::FlexionPlane {
            proximal: 0,
            mid: 1,
            distal: 2,
            child: 2,
            min_bend_deg: 5.,
            flip_normal,
        },
        ..limit()
    }
}
fn audit(f: &[MotionFrame], rules: &[JointAngleLimit]) -> JointAngleReport {
    MotionAnalyzer::analyze_joint_angles(f, rules, &[]).unwrap()
}
fn same_bits(a: &JointAngleReport, b: &JointAngleReport) {
    assert_eq!(a, b);
    for (v, w) in a.violations.iter().zip(&b.violations) {
        assert_eq!(v.measured_deg.to_bits(), w.measured_deg.to_bits());
        assert_eq!(v.overshoot_deg.to_bits(), w.overshoot_deg.to_bits());
    }
}
fn near(actual: f32, want: f32) {
    assert!((actual - want).abs() < 0.0002, "{actual} != {want}");
}

#[test]
fn a_slow_hand_only_turn_is_visible_with_stationary_origins() {
    let mut frames = Vec::new();
    for i in 0..=60 {
        let mut f = sample();
        let turn = rz((2. * i as f32).to_radians());
        f.model_bones[1].rotation = turn;
        f.model_bones[2].rotation = turn;
        frames.push(f);
    }
    let paired = audit(&frames, &[limit()]);
    assert_eq!(paired.valid_samples, 61);
    assert!(paired.violations.is_empty());
    for f in &mut frames {
        f.model_bones[1].rotation = Quat::IDENTITY;
    }
    let r = audit(&frames, &[limit()]);
    assert_eq!(r.total_frames, 61);
    assert_eq!(r.skipped_frames, 0);
    assert_eq!(r.violations[0].frame_index, 23);
    let v = r.violations.last().unwrap();
    assert_eq!(
        (v.frame_index, v.limit_index, v.joint, v.axis),
        (60, 0, 2, AngleAxis::Twist)
    );
    near(v.measured_deg, 120.);
    near(v.overshoot_deg, 75.);
    // Both reports have zero origin movement.
    assert_eq!(
        MotionAnalyzer::analyze(&frames, None, None, 0.).peak_bone_jerk,
        0.
    );
}

#[test]
fn parent_twist_keeps_the_flex_axis_and_respects_the_neutral_offset() {
    let mut f = sample();
    let mut l = limit();
    l.neutral_offset = ry(0.47);
    l.lateral_deg = [0., 0.]; // Up to 0.0001 degree roundoff.
    f.model_bones[1].rotation = rx(0.29);
    f.model_bones[2].rotation = quat_mul(
        quat_mul(f.model_bones[1].rotation, l.neutral_offset),
        quat_mul(rz(90f32.to_radians()), rx(40f32.to_radians())),
    );
    let r = audit(&[f.clone()], &[l]);
    assert_eq!(r.violations.len(), 2);
    assert_eq!(r.violations[0].axis, AngleAxis::Twist);
    assert_eq!(r.violations[1].axis, AngleAxis::Flex);
    near(r.violations[0].measured_deg, 90.);
    near(r.violations[1].measured_deg, 40.);
    near(r.violations[1].overshoot_deg, 8.);
    for m in 0..8 {
        let mut each = f.clone();
        let mut check = l;
        if m & 1 != 0 {
            each.model_bones[1].rotation = -each.model_bones[1].rotation;
        }
        if m & 2 != 0 {
            each.model_bones[2].rotation = -each.model_bones[2].rotation;
        }
        if m & 4 != 0 {
            check.neutral_offset = -check.neutral_offset;
        }
        same_bits(&r, &audit(&[each], &[check]));
    }
}

#[test]
fn mirrored_axes_and_asymmetric_ranges() {
    let mut f = sample();
    f.model_bones[2].rotation = rx(24f32.to_radians());
    let mut mirrored = limit();
    mirrored.frame.flex_axis = Vec3::NEG_X;
    mirrored.frame.lateral_axis = Vec3::NEG_Y;
    let r = audit(&[f], &[limit(), mirrored]);
    assert_eq!(r.violations.len(), 1);
    let v = r.violations[0];
    assert_eq!((v.limit_index, v.axis), (1, AngleAxis::Flex));
    near(v.measured_deg, -24.);
    near(v.overshoot_deg, 6.);
}

#[test]
fn attachment_override_is_local_to_one_limit_and_one_sample() {
    let a = EffectorOverride {
        limit_index: 1,
        rotation_model: ry(48f32.to_radians()),
    };
    let frames = [sample(), sample()];
    let r =
        MotionAnalyzer::analyze_joint_angles(&frames, &[limit(), limit()], &[&[a], &[]]).unwrap();
    assert_eq!(r.valid_samples, 4);
    assert_eq!(r.violations.len(), 1);
    let v = r.violations[0];
    assert_eq!(
        (v.frame_index, v.limit_index, v.axis),
        (0, 1, AngleAxis::Lateral)
    );
    near(v.measured_deg, 48.);
    let b = EffectorOverride {
        rotation_model: -a.rotation_model,
        ..a
    };
    assert_eq!(
        r,
        MotionAnalyzer::analyze_joint_angles(&frames, &[limit(), limit()], &[&[b], &[]]).unwrap()
    );
}

#[test]
fn the_elbow_plane_follows_the_arm_and_can_be_mirrored() {
    let mut f = sample();
    let q = quat_mul(ry(0.74), rx(-0.62));
    for t in &mut f.model_bones {
        t.translation =
            scrim_math::spatial::quat_rotate_vec3(q, t.translation) + Vec3::new(1., 2., 3.);
    }
    f.model_bones[2].rotation = quat_mul(q, rz(-1.4));
    let r = audit(&[f.clone()], &[plane(false)]);
    assert_eq!(r.violations.len(), 1);
    near(r.violations[0].measured_deg, (-1.4f32).to_degrees());
    f.model_bones[2].rotation = quat_mul(q, Quat::from_xyzw(0., 0., 1., 0.));
    let r = audit(&[f], &[plane(true)]);
    assert_eq!(r.valid_samples, 1);
    assert!(r.violations.is_empty());
}

#[test]
fn ambiguous_does_not_mean_zero_angle() {
    let mut straight = sample();
    straight.model_bones[0].translation = Vec3::NEG_Z;
    let mut almost = straight.clone();
    almost.model_bones[0].translation.y = 0.023;
    let mut folded = straight.clone();
    folded.model_bones[0].translation = Vec3::Z * 0.29;
    let mut short = sample();
    short.model_bones[1].translation = short.model_bones[2].translation;
    let mut half = sample();
    half.model_bones[2].rotation = Quat::from_xyzw(1., 0., 0., 0.);
    let r = audit(&[straight, almost, folded, short, half], &[plane(false)]);
    assert_eq!(
        (
            r.total_frames,
            r.skipped_frames,
            r.valid_samples,
            r.ambiguous_samples
        ),
        (5, 5, 0, 5)
    );
    assert_eq!(
        r.ambiguous.iter().map(|v| v.reason).collect::<Vec<_>>(),
        vec![
            AmbiguousReason::CollinearFlexionPlane,
            AmbiguousReason::CollinearFlexionPlane,
            AmbiguousReason::CollinearFlexionPlane,
            AmbiguousReason::DegenerateLink,
            AmbiguousReason::TwistSingularity,
        ]
    );
    assert!(r.violations.is_empty());
    assert_eq!(audit(&[], &[limit()]), JointAngleReport::default());
    assert_eq!(audit(&[sample()], &[]).skipped_frames, 1);
}

#[test]
fn half_turn_twist_has_a_single_canonical_sign() {
    let mut f = sample();
    let mut l = limit();
    l.twist_deg = [-0., 0.];
    for (sign, w) in [(1., 0.), (1., -0.), (-1., 0.), (-1., -0.)] {
        f.model_bones[2].rotation = Quat::from_xyzw(0., 0., sign, w);
        let r = audit(&[f.clone()], &[l]);
        assert_eq!(r.violations.len(), 1);
        let v = r.violations[0];
        assert_eq!(v.min_deg.to_bits(), 0);
        assert_eq!(v.measured_deg.to_bits(), 180f32.to_bits());
    }
}

#[test]
fn bad_geometry_or_configuration_rejects_the_recording() {
    fn invalid(frames: &[MotionFrame], l: JointAngleLimit, over: &[&[EffectorOverride]]) {
        let e = MotionAnalyzer::analyze_joint_angles(frames, &[l], over).unwrap_err();
        assert_eq!(e.code, "E-ANIM");
    }
    let bad = Quat::from_xyzw(0., 0., 0., 0.5);
    let edits: &[fn(&mut JointAngleLimit)] = &[
        |l: &mut JointAngleLimit| l.twist_deg = [-181., 0.],
        |l| l.flex_deg = [1., -1.],
        |l| l.lateral_deg = [0., f32::NAN],
        |l| l.frame.long_axis = Vec3::ZERO,
        |l| l.frame.flex_axis = Vec3::Z,
        |l| l.frame.lateral_axis = Vec3::NEG_Y,
        |l| l.frame.lateral_axis.x = f32::INFINITY,
        |l| l.twist_singularity_eps = f32::NAN,
        |l| l.twist_singularity_eps = 0.,
        |l| l.twist_singularity_eps = 1e-8,
        |l| l.twist_singularity_eps = 1.,
        |l| l.neutral_offset.x = f32::INFINITY,
        |l| {
            l.reference = JointReference::BoneParent {
                parent: 2,
                child: 2,
            }
        },
        |l| {
            l.reference = JointReference::BoneParent {
                parent: 0,
                child: 3,
            }
        },
    ];
    for edit in edits {
        let mut l = limit();
        edit(&mut l);
        invalid(&[sample()], l, &[]);
    }
    let f = sample();
    let a = EffectorOverride {
        limit_index: 0,
        rotation_model: Quat::IDENTITY,
    };
    invalid(&[], limit(), &[&[a]]);
    for (i, j, k, child, deg) in [
        (0, 0, 2, 2, 5.),
        (0, 1, 1, 2, 5.),
        (0, 1, 0, 2, 5.),
        (0, 1, 2, 3, 5.),
        (0, 1, 2, 2, 90.),
        (0, 1, 2, 2, -1.),
        (0, 1, 2, 2, f32::NAN),
        (0, 1, 2, 2, f32::INFINITY),
    ] {
        let mut l = plane(false);
        l.reference = JointReference::FlexionPlane {
            proximal: i,
            mid: j,
            distal: k,
            child,
            min_bend_deg: deg,
            flip_normal: false,
        };
        invalid(&[sample()], l, &[]);
    }
    for q in [
        bad,
        Quat::from_xyzw(0., 0., 0., 0.),
        Quat::from_xyzw(f32::NAN, 0., 0., 1.),
    ] {
        invalid(
            &[sample()],
            JointAngleLimit {
                neutral_offset: q,
                ..limit()
            },
            &[],
        );
        invalid(
            &[sample()],
            limit(),
            &[&[EffectorOverride {
                rotation_model: q,
                ..a
            }]],
        );
    }
    invalid(&[sample()], limit(), &[&[], &[]]);
    invalid(&[sample()], limit(), &[&[a, a]]);
    invalid(
        &[sample()],
        limit(),
        &[&[EffectorOverride {
            limit_index: 1,
            ..a
        }]],
    );
    for dt in [f32::NAN, 0., f32::INFINITY, -0.1] {
        invalid(&[MotionFrame { dt, ..f.clone() }], limit(), &[]);
    }
    for n in [0, 2, 4, MAX_SKELETON_BONES + 1] {
        invalid(
            &[
                sample(),
                MotionFrame {
                    model_bones: vec![Trs::IDENTITY; n],
                    ..f.clone()
                },
            ],
            limit(),
            &[],
        );
    }
    for n in [0, 1, 4] {
        invalid(
            &[MotionFrame {
                local_bones: Some(vec![Trs::IDENTITY; n]),
                ..f.clone()
            }],
            limit(),
            &[],
        );
    }
    for scale in [0., -1.] {
        let mut wrong = sample();
        wrong.model_bones[0].scale.x = scale;
        invalid(&[wrong], limit(), &[]);
    }
    let mut wrong = sample();
    wrong.model_bones[1].translation.y = f32::INFINITY;
    invalid(&[wrong], limit(), &[]);
    let mut bones = f.model_bones.clone();
    bones[2].rotation = bad;
    invalid(
        &[MotionFrame {
            local_bones: Some(bones.clone()),
            ..f.clone()
        }],
        limit(),
        &[],
    );
    invalid(
        &[MotionFrame {
            model_bones: bones,
            ..f
        }],
        limit(),
        &[&[a]],
    );
}

#[test]
fn inclusive_limits_tolerate_roundoff_but_reject_angular_excess() {
    for sign in [-1., 1.] {
        let mut f = sample();
        f.model_bones[2].rotation = rz(sign * 45f32.to_radians());
        assert!(audit(&[f.clone()], &[limit()]).violations.is_empty());
        f.model_bones[2].rotation = rz(sign * 45.001_f32.to_radians());
        assert_eq!(audit(&[f], &[limit()]).violations.len(), 1);
    }
}

#[test]
fn preserve_the_side_of_a_near_half_turn() {
    for w in [1.2e-7, 1e-8] {
        let mut pair = [0.; 2];
        for (i, sign) in [-1., 1.].into_iter().enumerate() {
            let mut f = sample();
            let q = Quat::from_xyzw(0., 0., sign, w);
            f.model_bones[2].rotation = q;
            let mut rule = limit();
            let edge = 179.999_9;
            rule.twist_deg = if sign < 0. { [-edge, 0.] } else { [0., edge] };
            assert!(audit(&[f.clone()], &[rule]).violations.is_empty());
            let a = audit(&[f.clone()], &[limit()]);
            f.model_bones[2].rotation = -q;
            same_bits(&a, &audit(&[f], &[limit()]));
            let measured = a.violations[0].measured_deg;
            assert!(
                measured * sign > 179.9999 && measured.abs() < 180.,
                "{measured}"
            );
            pair[i] = measured * sign;
        }
        assert_eq!(pair[0].to_bits(), pair[1].to_bits());
    }
}

#[test]
fn simultaneous_bends_use_signed_exponential_coordinates_after_twist() {
    // 50 degrees around (0.6, 0.8, 0) has components (30, 40).
    let mut f = sample();
    let a = rx(50f32.to_radians());
    let swing = Quat::from_xyzw(0.6 * a.x, 0.8 * a.x, 0., a.w);
    f.model_bones[2].rotation = quat_mul(rz(90f32.to_radians()), swing);
    let mut rule = limit();
    rule.flex_deg = [0., 0.];
    let report = audit(&[f], &[rule]);
    assert_eq!(report.violations.len(), 3);
    for (v, expected) in report.violations.iter().zip([90., 30., 40.]) {
        near(v.measured_deg, expected);
    }
}

#[test]
fn tolerated_axis_roundoff_keeps_the_same_inclusive_bounds() {
    let mut f = sample();
    f.model_bones[2].rotation = rx(40f32.to_radians());
    let mut l = limit();
    l.frame.lateral_axis += Vec3::X * 0.00008;
    l.lateral_deg = [0., 0.];
    l.flex_deg = [-40., 40.];
    assert!(audit(&[f], &[l]).violations.is_empty());
    for rot in [rx, ry] {
        let mut f = sample();
        let mut rule = limit();
        rule.frame.flex_axis *= 1.000_045;
        rule.frame.lateral_axis *= 1.000_045;
        rule.flex_deg = [-40., 40.];
        rule.lateral_deg = rule.flex_deg;
        f.model_bones[2].rotation = rot(40f32.to_radians());
        assert!(audit(&[f], &[rule]).violations.is_empty());
    }
}

#[test]
fn malformed_frames_point_to_the_fault_before_the_limit() {
    let mut f = sample();
    let reject = |frame: MotionFrame, field: &str| {
        let e = MotionAnalyzer::analyze_joint_angles(&[frame], &[limit()], &[]).unwrap_err();
        assert_eq!(e.code, "E-ANIM");
        assert!(
            e.message.contains("frame 0") && e.message.contains(field),
            "{}",
            e.message
        );
    };
    for n in [0, MAX_SKELETON_BONES + 1] {
        reject(
            MotionFrame {
                model_bones: vec![Trs::IDENTITY; n],
                ..sample()
            },
            "model_bones",
        );
    }
    f.body_rot.w = 0.5;
    reject(f, "body_rot");
    reject(
        MotionFrame {
            body_pos: Vec3::splat(f32::NAN),
            ..sample()
        },
        "body_pos",
    );
}

#[test]
fn plane_axes_and_attachment_follow_the_joint_offset_in_each_frame() {
    // The reference frame's long axis is Z and proximal lies along Y.
    // The joint uses local flex X, so the plane rotates it to Y.
    let mut l = limit();
    l.reference = plane(false).reference;
    l.neutral_offset = rz(0.24);
    l.flex_deg = [0., 0.];
    l.lateral_deg = [0., 0.];
    let base = quat_mul(rz(90f32.to_radians()), l.neutral_offset);
    let report = |sign: f32| {
        let grip = |r| EffectorOverride {
            limit_index: 0,
            rotation_model: quat_mul(base, r) * sign,
        };
        let f = grip(rx(41f32.to_radians()));
        let g = grip(ry(-34f32.to_radians()));
        MotionAnalyzer::analyze_joint_angles(&[sample(), sample()], &[l], &[&[f], &[g]]).unwrap()
    };
    let a = report(1.);
    same_bits(&a, &report(-1.));
    assert_eq!(a.violations.len(), 2);
    for (index, (axis, bend)) in [(AngleAxis::Flex, 41.), (AngleAxis::Lateral, -34.)]
        .into_iter()
        .enumerate()
    {
        let v = a.violations[index];
        assert_eq!((v.frame_index, v.axis), (index, axis));
        near(v.measured_deg, bend);
    }
}

#[test]
fn one_measurable_rule_keeps_a_frame_with_an_ambiguous_plane() {
    for (p, reason) in [
        (Vec3::ZERO, AmbiguousReason::DegenerateLink),
        (
            Vec3::new(0., 0.012, 0.29),
            AmbiguousReason::CollinearFlexionPlane,
        ),
    ] {
        let mut f = sample();
        f.model_bones[0].translation = p;
        let r = audit(&[f], &[plane(false), limit()]);
        assert_eq!(
            (r.valid_samples, r.ambiguous_samples, r.skipped_frames),
            (1, 1, 0)
        );
        assert_eq!(r.ambiguous[0].reason, reason);
    }
}

#[test]
fn a_half_swing_in_a_rotated_basis_cannot_fabricate_twist() {
    use scrim_math::spatial::quat_rotate_vec3;
    let r = quat_mul(rx(0.59), ry(-0.85));
    let mut l = limit();
    let axis = |v| quat_rotate_vec3(r, v);
    l.frame = JointFrame {
        long_axis: axis(Vec3::Z),
        flex_axis: axis(Vec3::X),
        lateral_axis: axis(Vec3::Y),
    };
    l.twist_singularity_eps = 1e-6;
    let v = l.frame.flex_axis;
    for w in [0., 5e-7, -5e-7] {
        let mut f = sample();
        f.model_bones[2].rotation = Quat::from_xyzw(v.x, v.y, v.z, w);
        let report = audit(&[f], &[l]);
        assert_eq!(
            report.ambiguous[0].reason,
            AmbiguousReason::TwistSingularity
        );
        assert!(report.violations.is_empty());
    }
}

#[test]
fn a_half_turn_stays_exact_in_a_rotated_parent_or_neutral_frame() {
    let r = Quat::from_xyzw(0.5, 0.5, -0.02, 0.706_823_9);
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        let mut l = limit();
        l.frame = JointFrame {
            long_axis: axis,
            flex_axis: Vec3::new(axis.z, axis.x, axis.y),
            lateral_axis: Vec3::new(axis.y, axis.z, axis.x),
        };
        l.twist_deg = [0., 90.];
        let half = Quat::from_xyzw(axis.x, axis.y, axis.z, 0.);
        for (parent, offset) in [(r, Quat::IDENTITY), (Quat::IDENTITY, r)] {
            let mut f = sample();
            f.model_bones[1].rotation = parent;
            l.neutral_offset = offset;
            f.model_bones[2].rotation = quat_mul(r, half);
            let report = audit(&[f], &[l]);
            assert_eq!(report.violations.len(), 1);
            let v = report.violations[0];
            assert_eq!(v.axis, AngleAxis::Twist);
            assert_eq!(v.measured_deg, 180.);
        }
    }
}

#[test]
fn issue_295_measure_joint_angles_parity_partition_and_pose_coupled_bounds() {
    // 1. Multi-frame, multi-limit stream combining in-range poses, box-violating poses,
    //    FlexionPlane ambiguity, neutral_offset, and EffectorOverride: verify bit-exact parity
    //    with `analyze_joint_angles`, exact disjoint partition of `(frame, limit)` pairs, and
    //    strict lexicographic ordering.
    let mut f_in_range = sample();
    f_in_range.model_bones[2].rotation = quat_mul(rz(18f32.to_radians()), rx(12f32.to_radians()));

    let mut f_violating = sample();
    f_violating.model_bones[1].rotation = rx(0.29);
    let mut l_offset = limit();
    l_offset.neutral_offset = ry(0.47);
    f_violating.model_bones[2].rotation = quat_mul(
        quat_mul(f_violating.model_bones[1].rotation, l_offset.neutral_offset),
        quat_mul(rz(90f32.to_radians()), rx(40f32.to_radians())),
    );

    let mut f_ambig_plane = sample();
    f_ambig_plane.model_bones[0].translation = Vec3::NEG_Z; // collinear flexion plane
    f_ambig_plane.model_bones[2].rotation = ry(-11f32.to_radians());

    let mut f_all_ambig = sample();
    f_all_ambig.model_bones[1].translation = f_all_ambig.model_bones[2].translation; // DegenerateLink
    f_all_ambig.model_bones[2].rotation = Quat::from_xyzw(1., 0., 0., 0.); // TwistSingularity for l_base

    let l_base = limit();
    let l_plane = plane(false);
    let l_plane_flip = plane(true);
    let limits = [l_base, l_offset, l_plane, l_plane_flip];
    let frames = [f_in_range, f_violating, f_ambig_plane, f_all_ambig];
    let ov = EffectorOverride {
        limit_index: 0,
        rotation_model: quat_mul(rz(-25f32.to_radians()), ry(15f32.to_radians())),
    };
    let overrides: [&[EffectorOverride]; 4] = [&[ov], &[], &[], &[]];

    let analyzed = MotionAnalyzer::analyze_joint_angles(&frames, &limits, &overrides).unwrap();
    let measured = MotionAnalyzer::measure_joint_angles(&frames, &limits, &overrides).unwrap();

    assert_eq!(measured.total_frames, analyzed.total_frames);
    assert_eq!(measured.skipped_frames, analyzed.skipped_frames);
    assert_eq!(measured.valid_samples, analyzed.valid_samples);
    assert_eq!(measured.ambiguous_samples, analyzed.ambiguous_samples);
    assert_eq!(measured.ambiguous, analyzed.ambiguous);
    assert_eq!(measured.samples.len(), measured.valid_samples);
    assert_eq!(measured.ambiguous.len(), measured.ambiguous_samples);
    assert_eq!(
        measured.valid_samples + measured.ambiguous_samples,
        frames.len() * limits.len()
    );
    // Frame 3 had l_base (TwistSingularity), l_plane (DegenerateLink), l_plane_flip (DegenerateLink),
    // while l_offset has rotated neutral_offset so it stays measurable -> skipped_frames == 0.
    assert_eq!(measured.skipped_frames, 0);

    // Every sample and ambiguous entry is strictly sorted by (frame_index, limit_index) and
    // their union covers every (frame_index, limit_index) pair exactly once.
    for w in measured.samples.windows(2) {
        assert!((w[0].frame_index, w[0].limit_index) < (w[1].frame_index, w[1].limit_index));
    }
    for w in measured.ambiguous.windows(2) {
        assert!((w[0].frame_index, w[0].limit_index) < (w[1].frame_index, w[1].limit_index));
    }
    for fi in 0..frames.len() {
        for li in 0..limits.len() {
            let in_s = measured
                .samples
                .iter()
                .filter(|s| s.frame_index == fi && s.limit_index == li)
                .count();
            let in_a = measured
                .ambiguous
                .iter()
                .filter(|a| a.frame_index == fi && a.limit_index == li)
                .count();
            assert_eq!(
                in_s + in_a,
                1,
                "pair ({fi}, {li}) must partition cleanly across samples and ambiguous"
            );
        }
    }

    // Every violation from `analyze_joint_angles` matches `measure_joint_angles` bit-for-bit.
    assert!(!analyzed.violations.is_empty());
    for v in &analyzed.violations {
        let s = measured
            .samples
            .iter()
            .find(|s| s.frame_index == v.frame_index && s.limit_index == v.limit_index)
            .expect("violating pair must exist in measured samples");
        assert_eq!(s.joint, v.joint);
        assert_eq!(s.axis_deg(v.axis).to_bits(), v.measured_deg.to_bits());
    }

    // Frame 0 limit 0 used `ov` (-25° twist, 0° flex, 15° lateral) which is IN-RANGE (no violation
    // in `analyzed`), yet `measure_joint_angles` surfaces all three exact signed angles.
    let s00 = measured
        .samples
        .iter()
        .find(|s| s.frame_index == 0 && s.limit_index == 0)
        .unwrap();
    near(s00.twist_deg, -25.0);
    near(s00.flex_deg, 0.0);
    near(s00.lateral_deg, 15.0);
    assert!(
        !analyzed
            .violations
            .iter()
            .any(|v| v.frame_index == 0 && v.limit_index == 0)
    );

    // Direct `FlexionPlane` (`flip_normal = false` vs `true`) angle checks on frame 0
    // (`rz(18°) * rx(12°)`): flipping the plane normal rotates the reference frame by 180°
    // about `long_axis`, shifting twist from `+18°` to `-162°` while keeping swing `(-12° lateral)`.
    let s02 = measured
        .samples
        .iter()
        .find(|s| s.frame_index == 0 && s.limit_index == 2)
        .unwrap();
    let s03 = measured
        .samples
        .iter()
        .find(|s| s.frame_index == 0 && s.limit_index == 3)
        .unwrap();
    near(s02.twist_deg, 18.0);
    near(s02.flex_deg, 0.0);
    near(s02.lateral_deg, -12.0);
    near(s03.twist_deg, -162.0);
    near(s03.flex_deg, 0.0);
    near(s03.lateral_deg, -12.0);

    // Direct `axis_deg` accessor check on a sample with 3 distinct non-zero angles.
    let mut f_three_axis = sample();
    f_three_axis.model_bones[2].rotation = quat_mul(
        rz(35f32.to_radians()),
        quat_mul(rx(22f32.to_radians()), ry(-17f32.to_radians())),
    );
    let s3 = MotionAnalyzer::measure_joint_angles(&[f_three_axis], &[l_base], &[])
        .unwrap()
        .samples[0];
    assert!(s3.twist_deg.abs() > 10.0 && s3.flex_deg.abs() > 10.0 && s3.lateral_deg.abs() > 10.0);
    assert_ne!(s3.twist_deg.to_bits(), s3.flex_deg.to_bits());
    assert_ne!(s3.twist_deg.to_bits(), s3.lateral_deg.to_bits());
    assert_ne!(s3.flex_deg.to_bits(), s3.lateral_deg.to_bits());
    assert_eq!(
        s3.axis_deg(AngleAxis::Twist).to_bits(),
        s3.twist_deg.to_bits()
    );
    assert_eq!(
        s3.axis_deg(AngleAxis::Flex).to_bits(),
        s3.flex_deg.to_bits()
    );
    assert_eq!(
        s3.axis_deg(AngleAxis::Lateral).to_bits(),
        s3.lateral_deg.to_bits()
    );

    // Out-of-order multi-override slice (`[limit_index 1, limit_index 0]`): each override maps
    // strictly to its own `limit_index` and preserves bit-exact parity with `analyze_joint_angles`.
    let ov1 = EffectorOverride {
        limit_index: 1,
        rotation_model: quat_mul(
            l_offset.neutral_offset,
            quat_mul(rz(31f32.to_radians()), rx(-14f32.to_radians())),
        ),
    };
    let desc_overrides: [&[EffectorOverride]; 4] = [&[ov1, ov], &[], &[], &[]];
    let analyzed_desc =
        MotionAnalyzer::analyze_joint_angles(&frames, &limits, &desc_overrides).unwrap();
    let measured_desc =
        MotionAnalyzer::measure_joint_angles(&frames, &limits, &desc_overrides).unwrap();
    assert_eq!(measured_desc.ambiguous, analyzed_desc.ambiguous);
    for v in &analyzed_desc.violations {
        let s = measured_desc
            .samples
            .iter()
            .find(|s| s.frame_index == v.frame_index && s.limit_index == v.limit_index)
            .unwrap();
        assert_eq!(s.axis_deg(v.axis).to_bits(), v.measured_deg.to_bits());
    }
    let desc_s00 = measured_desc
        .samples
        .iter()
        .find(|s| s.frame_index == 0 && s.limit_index == 0)
        .unwrap();
    let desc_s01 = measured_desc
        .samples
        .iter()
        .find(|s| s.frame_index == 0 && s.limit_index == 1)
        .unwrap();
    near(desc_s00.twist_deg, -25.0);
    near(desc_s00.flex_deg, 0.0);
    near(desc_s00.lateral_deg, 15.0);
    near(desc_s01.twist_deg, 31.0);
    near(desc_s01.flex_deg, -14.0);
    near(desc_s01.lateral_deg, 0.0);

    // Sign-flip invariance on override, pose rotations, and `neutral_offset` (`-q` yields identical bits).
    let ov_neg = EffectorOverride {
        rotation_model: -ov.rotation_model,
        ..ov
    };
    let mut limits_neg = limits;
    limits_neg[1].neutral_offset = -limits_neg[1].neutral_offset;
    let mut frames_neg = frames.clone();
    frames_neg[1].model_bones[1].rotation = -frames_neg[1].model_bones[1].rotation;
    frames_neg[1].model_bones[2].rotation = -frames_neg[1].model_bones[2].rotation;
    let measured_neg =
        MotionAnalyzer::measure_joint_angles(&frames_neg, &limits_neg, &[&[ov_neg], &[], &[], &[]])
            .unwrap();
    assert_eq!(measured, measured_neg);
    assert_eq!(measured.ambiguous, measured_neg.ambiguous);
    for (a, b) in measured.samples.iter().zip(&measured_neg.samples) {
        assert_eq!(
            (a.frame_index, a.limit_index, a.joint),
            (b.frame_index, b.limit_index, b.joint)
        );
        assert_eq!(a.twist_deg.to_bits(), b.twist_deg.to_bits());
        assert_eq!(a.flex_deg.to_bits(), b.flex_deg.to_bits());
        assert_eq!(a.lateral_deg.to_bits(), b.lateral_deg.to_bits());
    }

    // 2. Issue #295 pose-conditioned coupled-bound observability demo:
    //    Box limits allow knee flexion `[0°, 135°]` and tibial twist `[-35°, 35°]`.
    //    A caller-side coupled rule tightens allowed tibial twist as knee approaches extension:
    //    `|twist_deg| <= 5° + 30° * (flex_deg / 90°).clamp(0, 1)`.
    //    Both clips pass static `analyze_joint_angles` with 0 violations, while
    //    `measure_joint_angles` exposes the exact unclamped `(twist, flex)` so the caller's
    //    coupled check passes deep-flexed twist (90° flex, 28° twist) and rejects locked-knee
    //    twist (5° flex, 28° twist).
    let knee_box = JointAngleLimit {
        twist_deg: [-35.0, 35.0],
        flex_deg: [0.0, 135.0],
        lateral_deg: [-10.0, 10.0],
        ..limit()
    };
    let make_knee_clip = |flex_deg: f32, twist_deg: f32| -> [MotionFrame; 1] {
        let mut f = sample();
        f.model_bones[2].rotation = quat_mul(rz(twist_deg.to_radians()), rx(flex_deg.to_radians()));
        [f]
    };
    let safe_clip = make_knee_clip(90.0, 28.0);
    let unsafe_clip = make_knee_clip(5.0, 28.0);
    // Static box limits see 0 violations on both clips.
    assert!(
        MotionAnalyzer::analyze_joint_angles(&safe_clip, &[knee_box], &[])
            .unwrap()
            .violations
            .is_empty()
    );
    assert!(
        MotionAnalyzer::analyze_joint_angles(&unsafe_clip, &[knee_box], &[])
            .unwrap()
            .violations
            .is_empty()
    );
    let max_tibial_twist =
        |flex_deg: f32| 5.0 + 30.0 * scrim_math::dmath::clamp(flex_deg / 90.0, 0.0, 1.0);
    let safe_s = MotionAnalyzer::measure_joint_angles(&safe_clip, &[knee_box], &[])
        .unwrap()
        .samples[0];
    let unsafe_s = MotionAnalyzer::measure_joint_angles(&unsafe_clip, &[knee_box], &[])
        .unwrap()
        .samples[0];
    near(safe_s.flex_deg, 90.0);
    near(safe_s.twist_deg, 28.0);
    near(unsafe_s.flex_deg, 5.0);
    near(unsafe_s.twist_deg, 28.0);
    assert!(safe_s.twist_deg.abs() <= max_tibial_twist(safe_s.flex_deg));
    assert!(unsafe_s.twist_deg.abs() > max_tibial_twist(unsafe_s.flex_deg));
}

#[test]
fn issue_295_measure_joint_angles_edges_canonical_zero_half_turns_and_validation_parity() {
    // Empty frames, empty limits, all-ambiguous skipped frames, and mixed measurable + skipped frames.
    assert_eq!(
        MotionAnalyzer::measure_joint_angles(&[], &[limit()], &[]).unwrap(),
        JointAngleMeasurementReport::default()
    );
    let no_limits = MotionAnalyzer::measure_joint_angles(&[sample(), sample()], &[], &[]).unwrap();
    assert_eq!(
        (
            no_limits.total_frames,
            no_limits.skipped_frames,
            no_limits.valid_samples,
            no_limits.ambiguous_samples,
            no_limits.samples.len(),
            no_limits.ambiguous.len(),
        ),
        (2, 2, 0, 0, 0, 0)
    );
    let mut all_ambig = sample();
    all_ambig.model_bones[2].rotation = Quat::from_xyzw(1., 0., 0., 0.);
    let skipped =
        MotionAnalyzer::measure_joint_angles(std::slice::from_ref(&all_ambig), &[limit()], &[])
            .unwrap();
    assert_eq!(
        (
            skipped.total_frames,
            skipped.skipped_frames,
            skipped.valid_samples,
            skipped.ambiguous_samples,
            skipped.samples.len(),
        ),
        (1, 1, 0, 1, 0)
    );
    assert_eq!(
        skipped.ambiguous[0].reason,
        AmbiguousReason::TwistSingularity
    );

    // Mixed measurable and all-ambiguous frames (`0 < skipped_frames < total_frames`):
    // proves per-frame `valid_samples == old` delta counting (not `valid_samples == 0`).
    let mixed_frames = [sample(), all_ambig, sample()];
    let mixed_a = MotionAnalyzer::analyze_joint_angles(&mixed_frames, &[limit()], &[]).unwrap();
    let mixed_m = MotionAnalyzer::measure_joint_angles(&mixed_frames, &[limit()], &[]).unwrap();
    assert_eq!(
        (
            mixed_m.total_frames,
            mixed_m.skipped_frames,
            mixed_m.valid_samples,
            mixed_m.ambiguous_samples,
            mixed_m.samples.len(),
            mixed_m.ambiguous.len(),
        ),
        (3, 1, 2, 1, 2, 1)
    );
    assert_eq!(mixed_m.total_frames, mixed_a.total_frames);
    assert_eq!(mixed_m.skipped_frames, mixed_a.skipped_frames);
    assert_eq!(mixed_m.valid_samples, mixed_a.valid_samples);
    assert_eq!(mixed_m.ambiguous_samples, mixed_a.ambiguous_samples);
    assert_eq!(mixed_m.ambiguous, mixed_a.ambiguous);
    assert_eq!(
        mixed_m
            .samples
            .iter()
            .map(|s| (s.frame_index, s.limit_index, s.joint))
            .collect::<Vec<_>>(),
        vec![(0, 0, 2), (2, 0, 2)]
    );
    assert_eq!(
        mixed_m.ambiguous,
        vec![AmbiguousAngle {
            frame_index: 1,
            limit_index: 0,
            joint: 2,
            reason: AmbiguousReason::TwistSingularity,
        }]
    );

    // Canonical +0.0 bits (never -0.0) on neutral pose, exact +180° half turn, and signed
    // near-half-turn seam preservation across (-180°, 180°) for both `+w` and `-w` representatives.
    let neutral = MotionAnalyzer::measure_joint_angles(&[sample()], &[limit()], &[]).unwrap();
    let ns = neutral.samples[0];
    assert_eq!(ns.twist_deg.to_bits(), 0);
    assert_eq!(ns.flex_deg.to_bits(), 0);
    assert_eq!(ns.lateral_deg.to_bits(), 0);

    for (sign, w) in [(1., 0.), (1., -0.), (-1., 0.), (-1., -0.)] {
        let mut f = sample();
        f.model_bones[2].rotation = Quat::from_xyzw(0., 0., sign, w);
        let m = MotionAnalyzer::measure_joint_angles(&[f], &[limit()], &[]).unwrap();
        assert_eq!(m.samples[0].twist_deg.to_bits(), 180f32.to_bits());
        assert_eq!(m.samples[0].flex_deg.to_bits(), 0);
        assert_eq!(m.samples[0].lateral_deg.to_bits(), 0);
    }
    for sign in [-1., 1.] {
        for w in [1e-8, -1e-8] {
            let mut f = sample();
            f.model_bones[2].rotation = Quat::from_xyzw(0., 0., sign, w);
            let m = MotionAnalyzer::measure_joint_angles(&[f], &[limit()], &[]).unwrap();
            let expected_sign = if w < 0. { -sign } else { sign };
            assert!(
                m.samples[0].twist_deg * expected_sign > 179.9999
                    && m.samples[0].twist_deg.abs() < 180.
            );
        }
    }

    // Identical upfront E-ANIM validation as `analyze_joint_angles` (including invalid limit
    // box bounds, bad frames, local_bones checks, bone count limits, non-unit quaternions,
    // and bad/mismatched overrides).
    let check_same_err =
        |frames: &[MotionFrame], limits: &[JointAngleLimit], over: &[&[EffectorOverride]]| {
            let ea = MotionAnalyzer::analyze_joint_angles(frames, limits, over).unwrap_err();
            let em = MotionAnalyzer::measure_joint_angles(frames, limits, over).unwrap_err();
            assert_eq!(ea.code, "E-ANIM");
            assert_eq!(em.code, ea.code);
            assert_eq!(em.message, ea.message);
        };
    let mut bad_bounds = limit();
    bad_bounds.twist_deg = [10., -10.];
    check_same_err(&[sample()], &[bad_bounds], &[]);
    let mut bad_nan = limit();
    bad_nan.flex_deg = [0., f32::NAN];
    check_same_err(&[sample()], &[bad_nan], &[]);
    let mut bad_eps = limit();
    bad_eps.twist_singularity_eps = 0.0;
    check_same_err(&[sample()], &[bad_eps], &[]);
    let mut bad_dt = sample();
    bad_dt.dt = 0.0;
    check_same_err(&[bad_dt], &[limit()], &[]);
    let mut bad_bone_len = sample();
    bad_bone_len.model_bones.clear();
    check_same_err(&[bad_bone_len], &[limit()], &[]);
    let mut too_many_bones = sample();
    too_many_bones.model_bones = vec![Trs::IDENTITY; MAX_SKELETON_BONES + 1];
    check_same_err(&[too_many_bones], &[limit()], &[]);
    let mut bad_local_len = sample();
    bad_local_len.local_bones = Some(vec![Trs::IDENTITY; 2]);
    check_same_err(&[bad_local_len], &[limit()], &[]);
    let mut bad_local_rot = sample();
    bad_local_rot.local_bones = Some(vec![
        Trs::IDENTITY,
        Trs {
            rotation: Quat::from_xyzw(0., 0., 0., 0.5),
            ..Trs::IDENTITY
        },
        Trs::IDENTITY,
    ]);
    check_same_err(&[bad_local_rot], &[limit()], &[]);
    let bad_ov = EffectorOverride {
        limit_index: 0,
        rotation_model: Quat::from_xyzw(0., 0., 0., 0.5),
    };
    check_same_err(&[sample()], &[limit()], &[&[bad_ov]]);
    check_same_err(&[], &[limit()], &[&[bad_ov]]);
    check_same_err(&[sample(), sample()], &[limit()], &[&[]]);
    let ok_ov = EffectorOverride {
        limit_index: 0,
        rotation_model: Quat::IDENTITY,
    };
    check_same_err(&[sample()], &[limit()], &[&[ok_ov, ok_ov]]);
    check_same_err(
        &[sample()],
        &[limit()],
        &[&[EffectorOverride {
            limit_index: 1,
            rotation_model: Quat::IDENTITY,
        }]],
    );
}
