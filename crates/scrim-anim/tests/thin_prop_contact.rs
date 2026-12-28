//! Recipe for a fingertip on a coin. Run with
//! `cargo test -p scrim-anim --test thin_prop_contact`.
//! The single hinged lever deliberately removes coupling, friction loads,
//! skin deformation and other digits from the choice of face.
#![forbid(unsafe_code)]

use scrim_anim::{
    AttachmentSampleSphere, Bone, ContactPadSpec, ContactSolverConfig, JointAxisKind, JointFrame,
    JointLimitSpec, ModelPose, MotionAnalyzer, MotionFrame, Skeleton, Trs, solve_multi_contact_lm,
};
use scrim_math::{
    glam::{Quat, Vec3},
    sdf::{SdfNode, SdfPrimitive},
    spatial::quat_from_rotation_x,
};

const HALF: f64 = 0.00107; // 2.14 mm thick
const TIP: Vec3 = Vec3::new(0.0, 0.030, 0.0);

// Shift the centre away from the desired face by the same amount we
// add to half-height. Both edges of the desired cap stay fixed.
// Pass 0 for the actual prop, +1 to fit +Z or -1 to fit -Z.
fn disc(face: i8) -> SdfNode {
    let shift = 0.018 * f64::from(face);
    let rotation = quat_from_rotation_x(std::f32::consts::FRAC_PI_2);
    SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
            radius: 0.01485,
            half_height: HALF + shift.abs(),
        })),
        translation: [0.0, f64::from(TIP.y), -shift],
        rotation_xyzw: rotation.as_dquat().normalize().to_array(),
    }
}

fn fit(seed: f32, target: &SdfNode) -> MotionFrame {
    let skeleton = Skeleton::new(
        "lever",
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new("hinge", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let joint = JointLimitSpec {
        bone_idx: 1,
        frame: JointFrame {
            long_axis: Vec3::Y,
            flex_axis: Vec3::NEG_X,
            lateral_axis: Vec3::Z,
        },
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-0.33, 0.33],
        secondary_rad: [0.0; 2],
        preferred_rad: [0.0; 3],
    };
    let pad = ContactPadSpec {
        bone_idx: 1,
        local_point: TIP,
        local_normal: Vec3::NEG_Z,
        target_depth: 0.0,
        seat_weight: 5200.0,
        pen_weight: 16500.0,
        align_weight: 0.0, // isolate the nearest-surface objective
        friction_mu: 0.65,
        opposition_strength: 0.0,
        contact_enabled: true,
    };
    let cfg = ContactSolverConfig {
        pose_prior_weight: 0.012,
        wrench_force_weight: 0.0,
        wrench_torque_weight: 0.0,
        coarse_start_radius: 0.0,
        step_tol_rad: 1e-6,
        ..Default::default()
    };
    let mut pose = skeleton.bind_local_pose();
    let report = solve_multi_contact_lm(
        &skeleton,
        &[joint],
        &[],
        &[pad],
        &[],
        &[],
        target,
        &cfg,
        &[seed],
        &mut pose,
        &mut [seed],
    )
    .unwrap();
    // All four fits pass this test, even on the wrong side.
    assert!(report.max_seat_error < 1e-5);
    let mut model = ModelPose::default();
    skeleton.eval_model_pose(&pose, &mut model);
    MotionFrame {
        dt: 1.0 / 60.0,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: model.bones,
        local_bones: Some(pose.bones),
    }
}

// Always measure on the unextended prop. Check each intended contact
// separately because "worst" is the minimum across all supplied samples.
fn check_cap(frame: MotionFrame, expected: Vec3) -> bool {
    let prop = disc(0);
    let tip = AttachmentSampleSphere {
        bone_index: 1,
        local_point: TIP,
        radius: 0.0,
    };
    let report =
        MotionAnalyzer::attachment_sdf_clearance(&[frame], &[tip], &[Some(&prop)]).unwrap();
    let hit = report.worst.unwrap();
    assert!(hit.signed_clearance_m.abs() < 1e-5);
    let normal = prop.query(hit.world_center).unwrap().normal;
    expected.as_dvec3().dot(normal.into()) > 0.99
}

#[test]
fn equally_well_seated_points_can_touch_opposite_faces() {
    // The tips start 0.15 mm either side of the mid-plane. Positive
    // flexion about -X moves the tip towards -Z.
    let prop = disc(0);
    assert!(check_cap(fit(-0.005, &prop), Vec3::Z));
    let wrong_face = fit(0.005, &prop);
    assert!(!check_cap(wrong_face.clone(), Vec3::Z));
    assert!(check_cap(wrong_face, Vec3::NEG_Z));
}

#[test]
fn extend_only_the_far_side_and_check_the_true_prop_in_both_directions() {
    // Deliberately seed each pad nearer the unwanted cap.
    assert!(check_cap(fit(0.005, &disc(1)), Vec3::Z));
    assert!(check_cap(fit(-0.005, &disc(-1)), Vec3::NEG_Z));
}
