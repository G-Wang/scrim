#![forbid(unsafe_code)]
use scrim_anim::{
    AttachmentSampleSphere as Probe, MAX_POSE_COORD, MAX_SKELETON_BONES, MotionAnalyzer,
    MotionFrame, SdfClearanceReport, Trs,
};
use scrim_math::{
    glam::{Quat, Vec3},
    sdf::{SdfNode, SdfPrimitive},
};
fn frame() -> MotionFrame {
    MotionFrame {
        dt: 1. / 60.,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: vec![Trs::IDENTITY; 2],
        local_bones: None,
    }
}
fn ball(radius: f64) -> SdfNode {
    SdfNode::Primitive(SdfPrimitive::Sphere { radius })
}
fn probe(x: f32, radius: f32) -> Probe {
    Probe {
        bone_index: 1,
        local_point: Vec3::X * x,
        radius,
    }
}
fn check(samples: &[Probe], sdf: &SdfNode) -> SdfClearanceReport {
    MotionAnalyzer::attachment_sdf_clearance(&[frame()], samples, &[Some(sdf)]).unwrap()
}

#[test]
fn no_comparisons_exact_touch_and_finite_radius_are_distinct() {
    let ball = ball(0.125);
    let zero = probe(0.125, 0.);
    let empty = SdfClearanceReport::default();
    assert_eq!(
        MotionAnalyzer::attachment_sdf_clearance(&[], &[zero], &[]).unwrap(),
        empty
    );
    assert_eq!(
        MotionAnalyzer::attachment_sdf_clearance(&[frame()], &[zero], &[None]).unwrap(),
        empty
    );
    assert_eq!(check(&[], &ball), empty);
    let touching = check(&[zero, probe(0.1875, 0.0625)], &ball);
    assert_eq!(touching.evaluated_samples, 2);
    assert_eq!(touching.penetration_count, 0);
    assert_eq!(touching.min_signed_clearance_m, Some(0.));
    assert_eq!(touching.worst.unwrap().sample_index, 0);
    let probes = [zero, probe(0.15625, 0.0625), probe(0.15625, 0.0625)];
    let report = check(&probes, &ball);
    assert_eq!(report.evaluated_samples, 3);
    assert_eq!(report.penetration_count, 2);
    assert_eq!(report.min_signed_clearance_m, Some(-0.03125));
    let event = report.worst.unwrap();
    assert_eq!(event.signed_clearance_m, -0.03125);
    assert_eq!((event.sample_index, event.bone_index), (1, 1));
    assert_eq!(event.world_center, [0.15625, 0., 0.]);
    assert_eq!(event.closest_point, [0.125, 0., 0.]);
}

#[test]
fn moving_union_body_and_bone_transforms_and_first_tie() {
    let mut f = frame();
    // A scaled unit offset along +X rotates to -X. Body translation
    // and the second half turn then take that point into world space.
    f.model_bones[1] = Trs {
        translation: Vec3::Y,
        rotation: Quat::from_xyzw(0., 0., -1., 0.),
        scale: Vec3::new(2., 3., 4.),
    };
    f.body_rot = Quat::from_xyzw(0., 1., 0., 0.);
    f.body_pos = Vec3::new(10., 0., 1.);
    let far = ball(0.5);
    let moving = SdfNode::Transform {
        child: Box::new(SdfNode::Union(vec![ball(0.5), ball(1.)])),
        translation: [10.75, 1., 1.],
        rotation_xyzw: [0., 0., 0., 1.],
    };
    let surfaces = [Some(&far), None, Some(&moving), Some(&moving)];
    let samples = [probe(1., 0.125)];
    let frames = vec![f; 4];
    let report = MotionAnalyzer::attachment_sdf_clearance(&frames, &samples, &surfaces).unwrap();
    assert_eq!(report.evaluated_samples, 3);
    assert_eq!(report.penetration_count, 0);
    // The radius stays 0.125 m with a non-uniformly scaled bone.
    assert_eq!(report.min_signed_clearance_m, Some(0.125));
    let event = report.worst.unwrap();
    assert_eq!((event.frame_index, event.sample_index), (2, 0));
    assert_eq!(event.world_center, [12., 1., 1.]);
    assert_eq!(event.closest_point, [11.75, 1., 1.]);
}

#[test]
fn ranking_preserves_small_offsets_at_large_origins() {
    let mut f = frame();
    f.body_pos.x = 1e8;
    let sdf = ball(0.5);
    let report = MotionAnalyzer::attachment_sdf_clearance(
        std::slice::from_ref(&f),
        &[probe(0.125, 0.), probe(0.0625, 0.)],
        &[Some(&sdf)],
    )
    .unwrap();
    assert_eq!(report.worst.unwrap().sample_index, 1);
    assert_eq!(report.min_signed_clearance_m, Some(1e8 + 0.0625 - 0.5));

    f.model_bones[1].translation.x = -1e8;
    let tiny = ball(1e-10);
    let report =
        MotionAnalyzer::attachment_sdf_clearance(&[f], &[probe(1e-9, 0.)], &[Some(&tiny)]).unwrap();
    assert!(report.min_signed_clearance_m.unwrap() > 0.);
}

#[test]
fn errors_include_the_affected_sample_or_frame_even_without_comparisons() {
    let s = ball(0.125);
    let invalid = ball(f64::NAN);
    let f = frame();
    let frames = std::slice::from_ref(&f);
    let fail = |fs: &[MotionFrame], ps: &[Probe], ss: &[Option<&SdfNode>], where_: &str| {
        let err = MotionAnalyzer::attachment_sdf_clearance(fs, ps, ss).unwrap_err();
        assert!(err.message.contains(where_), "{err:?}");
    };
    fail(frames, &[], &[], "surfaces");
    fail(frames, &[], &[Some(&invalid)], "frame 0: surface");
    for radius in [-0.1, f32::NAN, f32::INFINITY, MAX_POSE_COORD * 2.] {
        fail(frames, &[probe(1., radius)], &[None], "sample 0: radius");
    }
    for x in [f32::NAN, f32::NEG_INFINITY, -2. * MAX_POSE_COORD] {
        fail(
            frames,
            &[probe(x, 0.)],
            &[Some(&s)],
            "sample 0: local_point",
        );
    }
    let mut oob = probe(0., 0.);
    oob.bone_index = 2;
    fail(frames, &[oob], &[None], "sample 0: bone");
    oob.bone_index = MAX_SKELETON_BONES;
    fail(&[], &[oob], &[], "sample 0: bone");
    let mut bad = frame();
    bad.body_rot = Quat::from_xyzw(0., 1., 2., 0.);
    fail(&[bad], &[], &[None], "frame 0: body");
    let mut bad = frame();
    bad.model_bones[0].scale.y = 0.;
    fail(&[bad], &[], &[None], "frame 0: bone 0");
    let mut bad = frame();
    bad.model_bones.pop();
    fail(&[frame(), bad], &[], &[None, None], "frame 1");
    let mut big = frame();
    big.model_bones = vec![Trs::IDENTITY; MAX_SKELETON_BONES + 1];
    fail(&[big], &[], &[None], "bones exceed");
    let oversized = SdfNode::Union(vec![ball(1.), ball(2e9)]);
    fail(frames, &[], &[Some(&oversized)], "frame 0: surface");
    let overflow = SdfNode::Transform {
        child: Box::new(s),
        translation: [f64::MAX, 0., 0.],
        rotation_xyzw: [0., 0., 0., 1.],
    };
    fail(frames, &[probe(0., 0.)], &[Some(&overflow)], "frame 0");
}

#[test]
fn nearly_unit_rotations_normalize_in_f64_before_ranking() {
    let raw = Quat::from_xyzw(0., 0., 0.6, 0.80001);
    let z = f64::from(raw.z);
    let w = f64::from(raw.w);
    let x = 1e8 * (w * w - z * z) / (w * w + z * z);
    let offset = 28_001_150.;
    let sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [1., 0., 0.],
        offset,
    });
    for body in [true, false] {
        let mut f = frame();
        if body {
            f.body_rot = raw;
        } else {
            f.model_bones[1].rotation = raw;
        }
        let report =
            MotionAnalyzer::attachment_sdf_clearance(&[f], &[probe(1e8, 0.)], &[Some(&sdf)])
                .unwrap();
        let d = report.min_signed_clearance_m.unwrap();
        assert!(
            (d - (x - offset)).abs() < 1e-6,
            "body={body}, got {d}, expected {}",
            x - offset
        );
        assert_eq!(report.penetration_count, 0);
    }
}

#[test]
fn grazing_is_preserved_when_actor_and_shape_share_a_large_origin() {
    let mut f = frame();
    f.body_pos.x = 1e8;
    let x = 0.004_f32;
    let moved = SdfNode::Transform {
        translation: [1e8, 0., 0.],
        rotation_xyzw: [0., 0., 0., 1.],
        child: Box::new(ball(f64::from(x))),
    };
    let union = SdfNode::Union(vec![ball(1.), moved]);
    for (joint, point) in [(0., x), (x, 0.)] {
        f.model_bones[1].translation.x = joint;
        let report = MotionAnalyzer::attachment_sdf_clearance(
            std::slice::from_ref(&f),
            &[probe(point, 0.)],
            &[Some(&union)],
        )
        .unwrap();
        assert_eq!(report.min_signed_clearance_m.unwrap().to_bits(), 0);
        assert_eq!(report.penetration_count, 0);
        assert_eq!(
            report.worst.unwrap().closest_point,
            [1e8 + f64::from(x), 0., 0.]
        );
    }
}
