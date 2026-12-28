#![forbid(unsafe_code)]

use scrim_anim::{
    AttachmentClearanceReport, AttachmentSamplePoint, ContactPhase, FootContactAnnotation,
    FrameFootContacts, MAX_POSE_COORD, MotionAnalyzer, MotionFrame, SupportKind, SupportPlane, Trs,
};
use scrim_math::glam::{Quat, Vec3};

fn frame() -> MotionFrame {
    MotionFrame {
        dt: 1. / 60.,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: vec![Trs::IDENTITY; 2],
        local_bones: None,
    }
}

fn point(p: Vec3) -> AttachmentSamplePoint {
    AttachmentSamplePoint {
        bone_index: 0,
        local_point: p,
    }
}

fn ground() -> SupportPlane {
    SupportPlane {
        support_id: 10,
        support_kind: SupportKind::StaticGround,
        support_transform: Trs::IDENTITY,
        plane_point_local: Vec3::ZERO,
        support_normal_local: Vec3::Y,
    }
}

fn one(
    frame: MotionFrame,
    pt: AttachmentSamplePoint,
    plane: SupportPlane,
) -> AttachmentClearanceReport {
    MotionAnalyzer::attachment_clearance(&[frame], &[pt], &[&[plane]]).unwrap()
}

#[test]
fn planted_anchor_can_stay_put_while_a_toe_penetrates() {
    let stance = FootContactAnnotation {
        phase: ContactPhase::Stance,
        local_point: Vec3::ZERO,
        support_id: 10,
        support_kind: SupportKind::StaticGround,
        support_transform: Trs::IDENTITY,
        support_normal_local: Vec3::Y,
    };
    let mark = Some(FrameFootContacts {
        left: Some(stance),
        right: None,
    });
    let mut frames = [frame(), frame()];
    frames[1].model_bones[0].rotation = Quat::from_xyzw(0.1, 0., 0., 0.9949874);
    let slip =
        MotionAnalyzer::analyze_with_contacts(&frames, &[mark, mark], Some([0, 1]), None, 0.)
            .unwrap()
            .contacts;
    assert_eq!(slip.evaluated_pairs, 1);
    assert_eq!(slip.peak_anchor_slip_m, Some(0.));
    assert_eq!(slip.peak_normal_separation_m, Some(0.));

    let planes = [ground()];
    let measure = |toe| {
        MotionAnalyzer::attachment_clearance(
            &frames,
            &[point(Vec3::ZERO), point(toe)],
            &[&planes, &planes],
        )
        .unwrap()
    };
    let report = measure(Vec3::Z * 0.165);
    assert_eq!((report.evaluated_samples, report.penetration_count), (4, 1));
    let event = report.worst.unwrap();
    assert_eq!(
        (event.frame_index, event.point_index, event.bone_index),
        (1, 1, 0)
    );
    assert_eq!(
        (event.support_id, event.support_kind),
        (10, SupportKind::StaticGround)
    );
    assert_eq!(
        report.min_signed_clearance_m,
        Some(event.signed_clearance_m)
    );
    assert!((event.signed_clearance_m + 0.03283459).abs() < 1e-7);
    let lifted = measure(Vec3::new(0., 0.04, 0.165));
    assert_eq!(lifted.penetration_count, 0);
    assert_eq!(lifted.min_signed_clearance_m.unwrap().to_bits(), 0);
}

#[test]
fn moving_rotated_support_retains_small_clearances_at_a_large_origin() {
    let mut frames = [frame(), frame()];
    let mut deck = [SupportPlane {
        support_kind: SupportKind::MovingPlatform,
        ..ground()
    }; 2];
    for (i, (f, plane)) in frames.iter_mut().zip(&mut deck).enumerate() {
        f.body_pos = Vec3::splat(999_999_872. - i as f32 * 256.);
        f.body_rot = if i == 0 {
            Quat::IDENTITY
        } else {
            Quat::from_xyzw(0., 0., 1., 0.)
        };
        plane.support_transform = Trs::from_tr(f.body_pos, f.body_rot);
        plane.plane_point_local = Vec3::Y * 0.25;
        f.model_bones[1].translation = Vec3::Y * 0.25;
        f.model_bones[1].scale.y = 2.;
        f.model_bones[1].rotation = Quat::from_xyzw(1., 0., 0., 0.);
    }
    let pt = AttachmentSamplePoint {
        bone_index: 1,
        local_point: Vec3::Y * 0.002,
    };
    let report =
        MotionAnalyzer::attachment_clearance(&frames, &[pt], &[&deck[..1], &deck[1..]]).unwrap();
    assert_eq!(report.penetration_count, 2);
    assert_eq!(report.min_signed_clearance_m, Some(-0.004));
    assert_eq!(report.worst.unwrap().frame_index, 0);
    assert_eq!(report.worst.unwrap().bone_index, 1);
}

#[test]
fn normal_uses_inverse_transpose_and_reports_metres() {
    let mut plane = ground();
    plane.support_transform.scale = Vec3::new(2., 1., 3.);
    plane.support_normal_local = Vec3::new(0.6, 0.8, 0.);
    plane.plane_point_local = Vec3::X;
    // World-axis normal is normalize(0.3, 0.8, 0). The plane passes through (2,0,0).
    let r = one(frame(), point(Vec3::new(3., 1., 4.)), plane);
    assert_eq!(r.penetration_count, 0);
    assert!((r.min_signed_clearance_m.unwrap() - 1.1 / 0.73_f32.sqrt()).abs() < 1e-6);
    assert_eq!(
        r.min_signed_clearance_m,
        Some(r.worst.unwrap().signed_clearance_m)
    );
}

#[test]
fn ties_use_input_order_and_missing_data_is_not_a_perfect_fit() {
    let pts = [point(Vec3::NEG_Y); 2];
    let deck = [
        ground(),
        SupportPlane {
            support_id: 1,
            ..ground()
        },
    ];
    let r = MotionAnalyzer::attachment_clearance(&[frame(), frame()], &pts, &[&[], &deck]).unwrap();
    assert_eq!((r.evaluated_samples, r.penetration_count), (4, 4));
    let event = r.worst.unwrap();
    assert_eq!(
        (event.frame_index, event.point_index, event.support_id),
        (1, 0, 10)
    );
    let empty = AttachmentClearanceReport::default();
    assert_eq!(
        MotionAnalyzer::attachment_clearance(&[], &pts, &[]).unwrap(),
        empty
    );
    assert_eq!(
        MotionAnalyzer::attachment_clearance(&[frame()], &[], &[&deck]).unwrap(),
        empty
    );
    assert_eq!(
        MotionAnalyzer::attachment_clearance(&[frame()], &pts, &[&[]]).unwrap(),
        empty
    );
    assert_eq!(empty.min_signed_clearance_m, None);
    assert_eq!(empty.worst, None);
}

#[test]
fn invalid_attachment_data_fails_even_with_no_comparisons() {
    let good = point(Vec3::ZERO);
    let invalid = |f: &[MotionFrame], p: &[AttachmentSamplePoint], s: &[&[SupportPlane]]| {
        let err = MotionAnalyzer::attachment_clearance(f, p, s).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        assert!(err.message.contains("attachment_clearance"));
    };
    invalid(&[frame()], &[good], &[]);
    invalid(
        &[frame()],
        &[AttachmentSamplePoint {
            bone_index: 2,
            ..good
        }],
        &[&[]],
    );
    for x in [f32::NAN, f32::INFINITY, MAX_POSE_COORD * 2.] {
        invalid(&[frame()], &[point(Vec3::splat(x))], &[&[]]);
        invalid(
            &[frame()],
            &[],
            &[&[SupportPlane {
                plane_point_local: Vec3::splat(x),
                ..ground()
            }]],
        );
    }
    for n in [Vec3::ZERO, Vec3::X * 1.002, Vec3::splat(f32::NAN)] {
        invalid(
            &[frame()],
            &[],
            &[&[SupportPlane {
                support_normal_local: n,
                ..ground()
            }]],
        );
    }
    let changed = SupportPlane {
        support_kind: SupportKind::Stair,
        ..ground()
    };
    invalid(&[frame(), frame()], &[good], &[&[ground()], &[changed]]);
    let mut f = frame();
    f.body_rot = Quat::from_xyzw(0., 0., 0., 2.);
    invalid(&[f], &[], &[&[]]);
    let mut f = frame();
    f.model_bones[1].scale.x = 0.;
    invalid(&[f], &[good], &[&[ground()]]);
    let mut f = frame();
    f.model_bones.pop();
    invalid(&[frame(), f], &[good], &[&[ground()], &[]]);
    let mut plane = ground();
    plane.support_transform.translation.z = f32::NAN;
    invalid(&[frame()], &[], &[&[plane]]);
}

#[test]
fn exact_contact_survives_uneven_scale_without_hiding_real_penetration() {
    let mut f = frame();
    f.body_pos = Vec3::Y;
    f.model_bones[0].translation = Vec3::Y * 2.;
    let mut plane = ground();
    plane.support_transform.scale.y = 3.;
    plane.plane_point_local = Vec3::Y;
    let exact = one(f.clone(), point(Vec3::ZERO), plane);
    assert_eq!(exact.penetration_count, 0);
    assert_eq!(exact.min_signed_clearance_m.unwrap().to_bits(), 0);
    let below = one(f, point(Vec3::NEG_Y * 1e-9), plane);
    assert_eq!(below.penetration_count, 1);
    assert_eq!(below.min_signed_clearance_m, Some(-1e-9));
}

#[test]
fn distant_tangent_origins_and_close_minima_preserve_the_offender() {
    let mut plane = ground();
    plane.plane_point_local = Vec3::new(1e9, -1e9, 0.);
    plane.support_transform.scale = Vec3::splat(1e9);
    let c = std::f32::consts::FRAC_1_SQRT_2;
    plane.support_normal_local = Vec3::new(c, c, 0.);
    let r = one(frame(), point(Vec3::NEG_Y * 0.003), plane);
    assert!((r.min_signed_clearance_m.unwrap() + 0.003 * c).abs() < 1e-8);

    plane.plane_point_local = Vec3::ZERO;
    plane.support_transform.scale = Vec3::new(12., 1., 1.);
    let tangent = one(frame(), point(Vec3::new(12., -1., 0.)), plane);
    assert_eq!(tangent.min_signed_clearance_m.unwrap().to_bits(), 0);

    let mut f = frame();
    f.body_pos = Vec3::NEG_Y * 1e6;
    let raised = SupportPlane {
        plane_point_local: Vec3::Y * 0.01,
        ..ground()
    };
    let r = MotionAnalyzer::attachment_clearance(
        &[f],
        &[point(Vec3::ZERO), point(Vec3::NEG_Y * 0.01)],
        &[&[ground(), raised]],
    )
    .unwrap();
    let event = r.worst.unwrap();
    assert_eq!((event.point_index, event.plane_index), (1, 1));

    let mut f = frame();
    f.body_rot = Quat::from_xyzw(0., 0., c, c);
    f.model_bones[0].translation = Vec3::Y;
    let mut plane = ground();
    plane.plane_point_local = Vec3::Y;
    plane.support_transform.rotation = f.body_rot;
    assert_eq!(
        one(f, point(Vec3::X), plane)
            .min_signed_clearance_m
            .unwrap()
            .to_bits(),
        0
    );
}
