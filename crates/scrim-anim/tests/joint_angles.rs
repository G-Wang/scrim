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
        assert_eq!(r, audit(&[each], &[check]));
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
    for sign in [1., -1.] {
        f.model_bones[2].rotation = Quat::from_xyzw(0., 0., sign, -0.);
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
        |l| {
            l.reference = JointReference::FlexionPlane {
                proximal: 0,
                mid: 0,
                distal: 1,
                child: 2,
                min_bend_deg: 1.,
                flip_normal: false,
            }
        },
        |l| {
            l.reference = JointReference::FlexionPlane {
                proximal: 0,
                mid: 1,
                distal: 2,
                child: 2,
                min_bend_deg: 90.,
                flip_normal: false,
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
    invalid(
        &[sample()],
        limit(),
        &[&[EffectorOverride {
            rotation_model: bad,
            ..a
        }]],
    );
    invalid(
        &[MotionFrame {
            body_rot: bad,
            ..f.clone()
        }],
        limit(),
        &[],
    );
    invalid(
        &[MotionFrame {
            body_pos: Vec3::splat(f32::NAN),
            ..f.clone()
        }],
        limit(),
        &[],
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
    invalid(
        &[MotionFrame {
            local_bones: Some(vec![]),
            ..f.clone()
        }],
        limit(),
        &[],
    );
    let mut bad_frame = f.clone();
    bad_frame.model_bones[0].scale.x = 0.;
    invalid(&[bad_frame], limit(), &[]);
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
    for sign in [-1., 1.] {
        let mut f = sample();
        f.model_bones[2].rotation = Quat::from_xyzw(0., 0., sign, 1.2e-7);
        let mut rule = limit();
        rule.twist_deg = if sign < 0. { [-180., 0.] } else { [0., 180.] };
        assert!(audit(&[f.clone()], &[rule]).violations.is_empty());
        let measured = audit(&[f], &[limit()]).violations[0].measured_deg;
        assert!(
            measured * sign > 179.9999 && measured.abs() < 180.,
            "{measured}"
        );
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
