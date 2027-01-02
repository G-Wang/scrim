//! Run with `cargo test --locked -p scrim-anim --test joint_coverage -- --nocapture`.
//! These are independent, synthetic final poses. The angle windows below describe
//! the fixture only. A motion preset would supply its own axes and expectations.
#![forbid(unsafe_code)]

use scrim_anim::{
    AmbiguousReason, JointAngleLimit, JointAngleMeasurementReport, JointAngleSample, JointFrame,
    JointReference, MotionAnalyzer, MotionFrame, Trs,
};
use scrim_math::{
    glam::{Quat, Vec3},
    spatial::{quat_from_rotation_x, quat_mul, quat_rotate_vec3},
};
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

const TORSO: usize = 0;
const UPPER: usize = 1;
const FOREARM: usize = 2;
const WRIST: usize = 3;

fn pose(upper: Quat) -> MotionFrame {
    // Both links point down in their local rest frame. Rotate the forearm
    // relative to the upper arm, then record the final model-space transforms.
    let link = Vec3::NEG_Y * 0.30;
    let lower = quat_mul(upper, quat_from_rotation_x(-FRAC_PI_2));
    let elbow = quat_rotate_vec3(upper, link);
    let wrist = elbow + quat_rotate_vec3(lower, link);
    MotionFrame {
        dt: 1. / 60.,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: vec![
            Trs::IDENTITY,
            Trs::from_tr(Vec3::ZERO, upper),
            Trs::from_tr(elbow, lower),
            Trs::from_tr(wrist, lower),
        ],
        local_bones: None,
    }
}

fn limits() -> [JointAngleLimit; 2] {
    let elbow = JointAngleLimit {
        reference: JointReference::BoneParent {
            parent: UPPER,
            child: FOREARM,
        },
        frame: JointFrame {
            long_axis: Vec3::NEG_Y,
            flex_axis: Vec3::X,
            lateral_axis: Vec3::Z,
        },
        neutral_offset: Quat::IDENTITY,
        twist_deg: [-1., 1.],
        flex_deg: [-91., -89.],
        lateral_deg: [-1., 1.],
        twist_singularity_eps: 1e-5,
    };
    // Ask for the shoulder measurement without narrowing its range.
    let shoulder = JointAngleLimit {
        reference: JointReference::BoneParent {
            parent: TORSO,
            child: UPPER,
        },
        twist_deg: [-180., 180.],
        flex_deg: [-180., 180.],
        lateral_deg: [-180., 180.],
        ..elbow
    };
    [elbow, shoulder]
}

// Look up a requested pair explicitly. Ambiguous pairs have no sample,
// so frame * limit_count + limit can point at a different joint or frame.
fn sample(
    report: &JointAngleMeasurementReport,
    frame: usize,
    limit: usize,
) -> Option<&JointAngleSample> {
    report
        .samples
        .iter()
        .find(|s| (s.frame_index, s.limit_index) == (frame, limit))
}

#[test]
fn matching_wrist_position_and_hinge_leave_the_upper_arm_free() {
    // A half turn around the shoulder-to-wrist line keeps the wrist position fixed.
    // The wrist rotates and the elbow moves from below the shoulder to in front.
    let h = FRAC_1_SQRT_2;
    let poses = [pose(Quat::IDENTITY), pose(Quat::from_xyzw(0., -h, h, 0.))];
    for frame in &poses {
        let wrist = frame.model_bones[WRIST].translation;
        let elbow = frame.model_bones[FOREARM].translation;
        assert!(wrist.distance(Vec3::new(0., -0.30, 0.30)) < 1e-6);
        assert!((elbow.length() - 0.30).abs() < 1e-6);
        assert!((wrist.distance(elbow) - 0.30).abs() < 1e-6);
    }
    let rules = limits();
    let hinge = MotionAnalyzer::analyze_joint_angles(&poses, &rules[..1], &[]).unwrap();
    assert_eq!(hinge.valid_samples, 2);
    assert!(hinge.violations.is_empty() && hinge.ambiguous.is_empty());

    let report = MotionAnalyzer::measure_joint_angles(&poses, &rules, &[]).unwrap();
    assert_eq!(report.valid_samples, 4);
    for (i, (flex, twist)) in [(0., 0.), (90., 180.)].into_iter().enumerate() {
        let elbow = sample(&report, i, 0).expect("missing elbow measurement");
        let shoulder = sample(&report, i, 1).expect("missing shoulder measurement");
        println!(
            "pose={i} elbow_flex_deg={:.2} shoulder_flex_deg={:.2} shoulder_twist_deg={:.2}",
            elbow.flex_deg, shoulder.flex_deg, shoulder.twist_deg
        );
        assert!((elbow.flex_deg + 90.).abs() < 0.001);
        assert!((shoulder.flex_deg - flex).abs() < 0.001);
        assert!((shoulder.twist_deg - twist).abs() < 0.001);
    }
}

#[test]
fn a_measured_elbow_can_hide_an_ambiguous_shoulder_in_the_frame_count() {
    // A half turn perpendicular to the long axis has no unique twist.
    let poses = [pose(Quat::from_xyzw(1., 0., 0., 0.)), pose(Quat::IDENTITY)];
    let report = MotionAnalyzer::measure_joint_angles(&poses, &limits(), &[]).unwrap();
    assert_eq!(report.skipped_frames, 0);
    assert_eq!(report.valid_samples, 3);
    let [missing] = report.ambiguous.as_slice() else {
        panic!("expected one ambiguity")
    };
    assert_eq!((missing.frame_index, missing.limit_index), (0, 1));
    assert_eq!(missing.reason, AmbiguousReason::TwistSingularity);
    assert!(sample(&report, 0, 0).is_some());
    assert_eq!(sample(&report, 0, 1), None);
    assert_eq!(sample(&report, 1, 1).unwrap().flex_deg, 0.);
}
