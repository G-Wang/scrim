//! The measurements use only public types, so a controller need not
//! change its sampler, rig, input recording or snapshot format.
#![forbid(unsafe_code)]
use scrim_anim::*;
use scrim_math::{
    glam::{Quat, Vec3},
    spatial::{quat_from_rotation_x, quat_from_rotation_y},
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
fn mark(id: u64) -> FootContactAnnotation {
    FootContactAnnotation {
        phase: ContactPhase::Stance,
        local_point: Vec3::ZERO,
        support_id: id,
        support_kind: SupportKind::StaticGround,
        support_transform: Trs::IDENTITY,
        support_normal_local: Vec3::Y,
    }
}
fn left(c: FootContactAnnotation) -> Option<FrameFootContacts> {
    Some(FrameFootContacts {
        left: Some(c),
        right: None,
    })
}
fn analyze(f: &[MotionFrame], c: &[Option<FrameFootContacts>]) -> ContactSlipReport {
    MotionAnalyzer::analyze_with_contacts(f, c, Some([0, 1]), None, 0.0001)
        .unwrap()
        .contacts
}
fn near(x: Option<f32>, want: f32) {
    let value = x.unwrap();
    assert!((value - want).abs() < 2e-6, "{value} != {want}");
}

#[test]
fn sole_roll_and_stationary_toe_are_not_ankle_slip() {
    let heel = Vec3::new(0., -0.095, -0.05);
    let toe = Vec3::new(0., -0.095, 0.21);
    let onset = FootContactAnnotation {
        local_point: heel,
        ..mark(11)
    };
    let pivot = FootContactAnnotation {
        phase: ContactPhase::Pivot,
        local_point: toe,
        ..onset
    };
    let mut a = frame();
    a.model_bones[0].translation = Vec3::Y * 0.095;
    let point = a.model_bones[0].transform_point(toe);
    let mut frames = vec![a];
    for t in [0.19, 0.33, 0.61] {
        let mut b = frame();
        b.model_bones[0].rotation = quat_from_rotation_x(t);
        b.model_bones[0].translation = point - b.model_bones[0].transform_point(toe);
        frames.push(b);
    }
    assert!(frames[3].model_bones[0].translation.y > 0.18);
    let r = analyze(
        &frames,
        &[left(onset), left(pivot), left(pivot), left(pivot)],
    );
    assert_eq!(r.source, SlipSource::Annotated);
    assert_eq!(r.evaluated_pairs, 3);
    near(r.peak_tangential_slip_m, 0.);
    near(r.peak_anchor_slip_m, 0.);
    near(r.peak_normal_separation_m, 0.);
}

#[test]
fn split_level_double_support_and_ties() {
    let step = FootContactAnnotation {
        support_kind: SupportKind::Stair,
        support_transform: Trs::from_translation(Vec3::Y * 0.25),
        ..mark(2)
    };
    let marked = Some(FrameFootContacts {
        left: Some(mark(1)),
        right: Some(step),
    });
    let mut a = frame();
    a.model_bones[1].translation = Vec3::Y * 0.25;
    let mut b = a.clone();
    b.model_bones[1].translation += Vec3::new(0.03, 0.04, 0.);
    let mut c = b.clone();
    c.model_bones[1].translation.x += 0.015;
    let r = analyze(&[a.clone(), b, c], &[marked; 3]);
    assert_eq!(r.declared_planted_samples, 6);
    assert_eq!(r.evaluated_pairs, 4);
    let event = WorstContactEvent {
        frame_index: 1,
        side: FootSide::Right,
        support_id: 2,
        support_kind: SupportKind::Stair,
        value_m: 0.03,
    };
    assert_eq!(r.worst_slip, Some(event));
    near(r.peak_tangential_slip_m, 0.03);
    near(r.peak_anchor_slip_m, 0.045);
    let drift = r.worst_anchor_slip.unwrap();
    assert_eq!(drift.frame_index, 2);
    assert_eq!(drift.side, FootSide::Right);
    assert_eq!(Some(drift.value_m), r.peak_anchor_slip_m);
    near(r.peak_normal_separation_m, 0.04);
    assert_eq!(
        r.worst_separation,
        Some(WorstContactEvent {
            value_m: 0.29 - 0.25,
            ..event
        })
    );
    let tie = analyze(&[a.clone(), a.clone(), a], &[marked; 3]);
    assert_eq!(tie.worst_slip.unwrap().side, FootSide::Left);
    assert_eq!(tie.worst_anchor_slip, tie.worst_slip);
    assert_eq!(tie.worst_slip.unwrap().frame_index, 1);
    assert_eq!(tie.worst_separation.unwrap().side, FootSide::Left);
    assert_eq!(tie.peak_normal_separation_m.unwrap().to_bits(), 0);
}

#[test]
fn platform_yaw_is_removed_before_measuring_a_slide() {
    let mut a = frame();
    let mut c = mark(3);
    c.local_point = Vec3::new(0.1, -0.125, 0.22);
    c.support_kind = SupportKind::MovingPlatform;
    c.support_transform = Trs::from_translation(Vec3::new(5., 3., 2.));
    a.body_pos = c.support_transform.translation;
    a.model_bones[0] = Trs::from_tr(Vec3::new(0.3, 1., 0.33), quat_from_rotation_x(0.23));
    let mut b = a.clone();
    let mut d = c;
    d.support_transform = Trs::from_tr(Vec3::new(-4., 2., 6.), quat_from_rotation_y(1.34));
    b.body_pos = d.support_transform.translation;
    b.body_rot = d.support_transform.rotation;
    let mut end = b.clone();
    end.model_bones[0].translation.x += 0.03;
    end.model_bones[0].translation.y -= 0.02;
    let r = analyze(&[a.clone(), b.clone()], &[left(c), left(d)]);
    near(r.peak_tangential_slip_m, 0.);
    near(r.peak_normal_separation_m, 0.);
    let r = analyze(&[a, b, end], &[left(c), left(d), left(d)]);
    near(r.peak_tangential_slip_m, 0.03);
    near(r.peak_normal_separation_m, 0.02);
    assert_eq!(r.worst_slip.unwrap().frame_index, 2);
}

#[test]
fn slope_uses_the_declared_normal_and_the_contact_plane() {
    for scale in [0.9995, 1., 1.0005] {
        let mut a = frame();
        a.body_pos = Vec3::Y * 3.;
        let mut c = mark(55);
        c.support_kind = SupportKind::Slope;
        c.support_normal_local = Vec3::new(0., 0.6, 0.8) * scale;
        let mut b = a.clone();
        b.body_pos += Vec3::new(0., 0.03, 0.04);
        let r = analyze(&[a, b], &[left(c); 2]);
        near(r.peak_normal_separation_m, 0.05);
        near(r.peak_tangential_slip_m, 0.);
    }
}

#[test]
fn no_contact_pair_is_distinct_from_zero_slip_and_fallback() {
    let mut b = frame();
    b.body_pos += Vec3::X * 97.;
    let frames = [frame(), b.clone(), frame(), b];
    let swing = FootContactAnnotation {
        phase: ContactPhase::Swing,
        ..mark(1)
    };
    for gap in [
        None,
        Some(FrameFootContacts::default()),
        left(swing),
        left(mark(2)),
    ] {
        let r = analyze(&frames, &[left(mark(1)), gap, left(mark(1)), left(mark(8))]);
        assert_eq!(r.source, SlipSource::NoSamples);
        assert_eq!(r.evaluated_pairs, 0);
        assert_eq!(r.peak_tangential_slip_m, None);
        assert_eq!(r.peak_anchor_slip_m, None);
        assert_eq!(r.peak_normal_separation_m, None);
        assert_eq!(r.worst_separation, None);
        assert_eq!(r.worst_anchor_slip, None);
        assert_eq!(r.worst_slip, None);
    }
    let r = analyze(&frames, &[left(swing); 4]);
    assert_eq!(
        (r.source, r.declared_planted_samples),
        (SlipSource::NoSamples, 0)
    );
    for feet in [None, Some([0, 1])] {
        let x = MotionAnalyzer::analyze_with_contacts(&frames, &[None; 4], feet, None, 0.).unwrap();
        assert_eq!(x.motion, MotionAnalyzer::analyze(&frames, feet, None, 0.));
        assert_eq!(x.contacts.source, SlipSource::HeuristicFallback);
        assert_eq!(x.contacts.peak_anchor_slip_m, None);
    }
    assert_eq!(analyze(&[], &[]).source, SlipSource::HeuristicFallback);
}

#[test]
fn rejects_invalid_annotations_even_for_unpaired_samples() {
    let feet = Some([0, 1]);
    let bad = |f: MotionFrame, c: &[Option<FrameFootContacts>], feet| {
        let e = MotionAnalyzer::analyze_with_contacts(&[f], c, feet, None, 0.).unwrap_err();
        assert_eq!(e.code, "E-ANIM");
    };
    bad(frame(), &[], feet);
    bad(frame(), &[None, None], feet);
    bad(frame(), &[left(mark(1))], None);
    bad(frame(), &[left(mark(1))], Some([0, 2]));
    bad(frame(), &[left(mark(1))], Some([usize::MAX, 0]));
    for n in [Vec3::ZERO, Vec3::NAN, Vec3::splat(f32::INFINITY)] {
        let c = FootContactAnnotation {
            support_normal_local: n,
            ..mark(0)
        };
        bad(frame(), &[left(c)], feet);
    }
    for x in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        let c = FootContactAnnotation {
            phase: ContactPhase::Swing,
            local_point: Vec3::splat(x),
            ..mark(1)
        };
        bad(frame(), &[left(c)], feet);
    }
    for trs in [
        Trs::from_translation(Vec3::NAN),
        Trs {
            scale: Vec3::ZERO,
            ..Trs::IDENTITY
        },
        Trs {
            scale: -Vec3::X,
            ..Trs::IDENTITY
        },
        Trs::from_tr(Vec3::ZERO, Quat::from_xyzw(0., 0., 0., 3.)),
        Trs::from_tr(Vec3::ZERO, Quat::NAN),
    ] {
        let c = FootContactAnnotation {
            support_transform: trs,
            ..mark(1)
        };
        bad(frame(), &[left(c)], feet);
        let mut f = frame();
        f.model_bones[0] = trs;
        bad(f, &[left(mark(1))], feet);
    }
    let mut f = frame();
    f.body_rot = Quat::NAN;
    bad(f, &[left(mark(1))], feet);
}

#[test]
fn changes_of_sample_normal_do_not_move_the_onset_plane() {
    let mut step = frame();
    step.body_pos.y = 0.04;
    let side = FootContactAnnotation {
        support_normal_local: Vec3::X,
        ..mark(9)
    };
    let r = analyze(
        &[frame(), step.clone(), step],
        &[left(mark(9)), left(side), left(side)],
    );
    near(r.peak_normal_separation_m, 0.04);
    near(r.peak_anchor_slip_m, 0.);
    near(r.peak_tangential_slip_m, 0.04);
    assert_eq!(r.worst_separation.unwrap().frame_index, 1);
}

#[test]
fn shared_world_origin_does_not_swallow_a_small_slide() {
    let mut a = frame();
    a.body_pos.x = 1_048_576.;
    let mut b = a.clone();
    b.model_bones[0].translation.x = 0.03;
    let mut c = mark(1);
    c.support_transform.translation = a.body_pos;
    c.support_transform.scale.x = 2.;
    let r = analyze(&[a, b], &[left(c), left(c)]);
    near(r.peak_tangential_slip_m, 0.03);
    near(r.peak_anchor_slip_m, 0.03);
}

#[test]
fn small_sole_motion_survives_an_identity_support_at_world_scale() {
    for x in [1_048_576., 1e8, -1e8, MAX_POSE_COORD] {
        let mut a = frame();
        a.body_pos = Vec3::splat(x);
        let mut b = a.clone();
        b.model_bones[0].translation = Vec3::new(0.03, -0.02, 0.);
        let r = analyze(&[a, b], &[left(mark(1)); 2]);
        near(r.peak_tangential_slip_m, 0.03);
        near(r.peak_anchor_slip_m, 0.03);
        near(r.peak_normal_separation_m, 0.02);
    }
}

#[test]
fn scaled_supports_use_metres_and_inverse_transpose_normals() {
    for scale in [Vec3::splat(2.), Vec3::new(1., 2., 1.)] {
        let mut c = mark(4);
        c.support_transform.scale = scale;
        c.support_normal_local = Vec3::new(0., 1., 1.).normalize();
        let up = (c.support_normal_local / scale).normalize();
        let mut b = frame();
        b.body_pos = up;
        let r = analyze(&[frame(), b.clone()], &[left(c); 2]);
        near(r.peak_tangential_slip_m, 0.);
        near(r.peak_normal_separation_m, 1.);
        b.body_pos += Vec3::X * 0.03;
        let r = analyze(&[frame(), b], &[left(c); 2]);
        near(r.peak_tangential_slip_m, 0.03);
        near(r.peak_anchor_slip_m, 0.03);
    }
}

#[test]
fn support_transfer_resets_the_plane_and_tracks_slow_drift_on_the_new_support() {
    let a = FootContactAnnotation {
        support_kind: SupportKind::Prop,
        ..mark(3)
    };
    let b = FootContactAnnotation {
        support_kind: SupportKind::Custom(3),
        support_normal_local: Vec3::X,
        ..mark(4)
    };
    let mut new = frame();
    new.body_pos = Vec3::Y * 3.;
    let mut slip = new.clone();
    slip.body_pos += Vec3::new(0.01, 0.02, 0.);
    let mut more = slip.clone();
    more.body_pos.y += 0.01;
    let r = analyze(
        &[frame(), new, slip, more],
        &[left(a), left(b), left(b), left(b)],
    );
    assert_eq!(r.evaluated_pairs, 2);
    near(r.peak_tangential_slip_m, 0.02);
    near(r.peak_anchor_slip_m, 0.03);
    near(r.peak_normal_separation_m, 0.01);
    assert_eq!(r.worst_slip.unwrap().support_kind, b.support_kind);
}

#[test]
fn an_offset_rider_follows_pitch_roll_and_translation_but_a_fixed_foot_slips() {
    let mut a = frame();
    a.body_pos = Vec3::X;
    let mut c = mark(2);
    c.support_kind = SupportKind::MovingPlatform;
    let mut d = c;
    d.support_transform = Trs::from_tr(
        Vec3::new(0.1, 0.2, 0.3),
        scrim_math::spatial::quat_mul(
            quat_from_rotation_x(0.5),
            scrim_math::spatial::quat_from_rotation_z(0.3),
        ),
    );
    let mut b = frame();
    b.body_pos = d.support_transform.transform_point(a.body_pos);
    b.body_rot = d.support_transform.rotation;
    let r = analyze(&[a.clone(), b], &[left(c), left(d)]);
    near(r.peak_tangential_slip_m, 0.);
    near(r.peak_normal_separation_m, 0.);
    let expected = d.support_transform.inverse_transform_point(a.body_pos) - a.body_pos;
    let r = analyze(&[a.clone(), a], &[left(c), left(d)]);
    near(
        r.peak_tangential_slip_m,
        Vec3::new(expected.x, 0., expected.z).length(),
    );
    near(r.peak_normal_separation_m, expected.y.abs());
    assert!(r.peak_tangential_slip_m.unwrap() > 0.1);
}

#[test]
fn validate_the_same_inputs_with_or_without_annotations() {
    let feet = Some([0, 1]);
    let sk = Skeleton::humanoid_biped("rig");
    for annotation in [None, left(mark(9))] {
        let reject = |f: MotionFrame, indices, eps| {
            let e = MotionAnalyzer::analyze_with_contacts(&[f], &[annotation], indices, None, eps)
                .unwrap_err();
            assert_eq!(e.code, "E-ANIM");
        };
        for i in [[0, 0], [0, 999], [999, 999], [usize::MAX, 0]] {
            reject(frame(), Some(i), 0.);
        }
        reject(
            MotionFrame {
                dt: -0.0,
                ..frame()
            },
            feet,
            0.,
        );
        for bad in [-1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            reject(frame(), feet, bad);
            reject(MotionFrame { dt: bad, ..frame() }, feet, 0.);
        }
        let first = MotionFrame { dt: 0., ..frame() };
        MotionAnalyzer::analyze_with_contacts(
            &[first.clone(), frame()],
            &[annotation; 2],
            feet,
            None,
            0.,
        )
        .unwrap();
        let err = MotionAnalyzer::analyze_with_contacts(
            &[frame(), first],
            &[annotation; 2],
            feet,
            None,
            0.,
        )
        .unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        reject(
            MotionFrame {
                body_pos: Vec3::NAN,
                ..frame()
            },
            feet,
            0.,
        );
        reject(
            MotionFrame {
                body_rot: Quat::NAN,
                ..frame()
            },
            feet,
            0.,
        );
        let mut other = frame();
        other.model_bones.push(Trs::from_translation(Vec3::NAN));
        reject(other, feet, 0.);
        let pose = sk.bind_local_pose();
        let mut model = ModelPose::default();
        sk.eval_model_pose(&pose, &mut model);
        let mut valid = MotionFrame {
            model_bones: model.bones,
            local_bones: Some(pose.bones),
            ..frame()
        };
        let check = |f: MotionFrame| {
            MotionAnalyzer::analyze_with_contacts(&[f], &[annotation], feet, Some(&sk), 0.)
        };
        assert_eq!(check(valid.clone()).unwrap().motion.bind_pose_frames, 1);
        let mut wrong = valid.clone();
        wrong.local_bones.as_mut().unwrap()[0].scale = Vec3::NAN;
        assert_eq!(check(wrong).unwrap_err().code, "E-ANIM");
        let mut wrong = valid.clone();
        wrong.local_bones.as_mut().unwrap().pop();
        assert_eq!(check(wrong).unwrap_err().code, "E-ANIM");
        valid.model_bones.pop();
        valid.local_bones = None;
        assert_eq!(check(valid).unwrap_err().code, "E-ANIM");
    }
}

#[test]
fn reject_conflicting_labels_non_unit_normals_and_out_of_bounds_points() {
    let feet = Some([0, 1]);
    let reject = |c: &[Option<FrameFootContacts>]| {
        let e = MotionAnalyzer::analyze_with_contacts(&vec![frame(); c.len()], c, feet, None, 0.)
            .unwrap_err();
        assert_eq!(e.code, "E-ANIM");
    };
    let prop = FootContactAnnotation {
        support_kind: SupportKind::Prop,
        ..mark(1)
    };
    reject(&[left(mark(1)), left(prop)]);
    reject(&[left(mark(1)), None, left(prop)]);
    reject(&[Some(FrameFootContacts {
        left: Some(mark(1)),
        right: Some(prop),
    })]);
    for phase in [
        ContactPhase::Stance,
        ContactPhase::Swing,
        ContactPhase::Pivot,
    ] {
        for k in [0.001, 0.998, 1.002, 5e24] {
            reject(&[left(FootContactAnnotation {
                phase,
                support_normal_local: Vec3::Y * k,
                ..mark(2)
            })]);
        }
        reject(&[left(FootContactAnnotation {
            phase,
            local_point: Vec3::X * MAX_POSE_COORD * 2.,
            ..mark(2)
        })]);
    }
}

#[test]
fn pivoting_to_the_toe_keeps_the_support_plane_for_lift_and_penetration() {
    for step in [0.05, -0.05] {
        let mut lifted = frame();
        lifted.body_pos.y = step;
        let toe = FootContactAnnotation {
            phase: ContactPhase::Pivot,
            local_point: Vec3::Z * 0.2,
            ..mark(11)
        };
        let r = analyze(
            &[frame(), lifted.clone(), lifted],
            &[left(mark(11)), left(toe), left(toe)],
        );
        near(r.peak_tangential_slip_m, 0.);
        near(r.peak_anchor_slip_m, 0.);
        near(r.peak_normal_separation_m, 0.05);
        assert_eq!(r.worst_separation.unwrap().frame_index, 1);
    }
}

#[test]
fn subthreshold_sole_noise_is_not_scaled_into_drift() {
    let mut f = frame();
    f.model_bones[0].scale.x = 1000.;
    let toe = FootContactAnnotation {
        local_point: Vec3::X * 9e-6,
        ..mark(11)
    };
    let r = analyze(&[f.clone(), f], &[left(mark(11)), left(toe)]);
    near(r.peak_tangential_slip_m, 0.);
    near(r.peak_anchor_slip_m, 0.);
}

#[test]
fn moving_support_scale_transports_the_anchor_before_measuring_slip() {
    let first = MotionFrame {
        body_pos: Vec3::X,
        ..frame()
    };
    let mut c = mark(8);
    c.support_transform.scale.x = 2.;
    for gap in [0., 0.03] {
        let second = MotionFrame {
            body_pos: Vec3::X * (2. + gap),
            ..frame()
        };
        let r = analyze(&[first.clone(), second], &[left(mark(8)), left(c)]);
        near(r.peak_tangential_slip_m, gap);
        near(r.peak_anchor_slip_m, gap);
    }
}

#[test]
fn changing_the_sole_label_never_erases_net_slide() {
    // Changing the selected point cannot clear a half metre of movement.
    // Retracing the path must not double the peak, either.
    for phase in [ContactPhase::Stance, ContactPhase::Pivot] {
        let mut frames = Vec::new();
        let mut contacts = Vec::new();
        for tick in 0_i32..=200 {
            let x = (100 - (100 - tick).abs()) as f32 * 0.005;
            frames.push(MotionFrame {
                body_pos: Vec3::X * x,
                ..frame()
            });
            contacts.push(left(FootContactAnnotation {
                phase,
                local_point: Vec3::X * if tick % 2 == 0 { 0. } else { 2e-5 },
                ..mark(8)
            }));
        }
        let r = analyze(&frames, &contacts);
        near(r.peak_tangential_slip_m, 0.005);
        near(r.peak_anchor_slip_m, 0.50);
        assert_eq!(r.worst_anchor_slip.unwrap().frame_index, 100);
    }
}

#[test]
fn a_pivot_counts_the_slide_on_the_transition_tick() {
    let toe = FootContactAnnotation {
        phase: ContactPhase::Pivot,
        local_point: Vec3::Z * 0.26,
        ..mark(4)
    };
    let b = MotionFrame {
        body_pos: Vec3::X * 0.05,
        ..frame()
    };
    let r = analyze(&[frame(), b], &[left(mark(4)), left(toe)]);
    near(r.peak_tangential_slip_m, 0.05);
    near(r.peak_anchor_slip_m, 0.05);
    near(r.peak_normal_separation_m, 0.);
}

#[test]
fn all_metrics_track_the_same_scaled_point_during_a_turn() {
    let toe = FootContactAnnotation {
        local_point: Vec3::X * 9e-6,
        ..mark(11)
    };
    let mut a = frame();
    a.model_bones[0].scale.x = 1000.;
    let contact = a.model_bones[0].transform_point(toe.local_point);
    for rot in [
        quat_from_rotation_y(core::f32::consts::FRAC_PI_2),
        scrim_math::spatial::quat_from_rotation_z(core::f32::consts::FRAC_PI_2),
    ] {
        let mut b = a.clone();
        b.model_bones[0].rotation = rot;
        b.model_bones[0].translation = contact - b.model_bones[0].transform_point(toe.local_point);
        let r = analyze(&[a.clone(), b], &[left(mark(11)), left(toe)]);
        near(r.peak_tangential_slip_m, 0.);
        near(r.peak_anchor_slip_m, 0.);
        near(r.peak_normal_separation_m, 0.);
    }
}

#[test]
fn small_offsets_survive_a_rotated_anisotropic_support_at_world_scale() {
    let mut c = mark(2);
    c.support_kind = SupportKind::Slope;
    c.support_normal_local = Vec3::new(0., 1., 1.).normalize();
    c.support_transform.scale = Vec3::new(0.5, 2., 1.);
    c.support_transform.rotation = quat_from_rotation_y(0.82);
    // X is tangent. Inverse transpose gives the normal in the tilted YZ section.
    let normal = Vec3::new(0., 0.5, 1.).normalize();
    let a = MotionFrame {
        body_pos: Vec3::splat(1e8),
        ..frame()
    };
    let mut b = a.clone();
    b.model_bones[0].translation = c.support_transform.rotation * (normal * 0.07 + Vec3::X * 0.03);
    let r = analyze(&[a, b], &[left(c); 2]);
    near(r.peak_tangential_slip_m, 0.03);
    near(r.peak_anchor_slip_m, 0.03);
    near(r.peak_normal_separation_m, 0.07);
}

#[test]
fn repeated_short_steps_never_accumulate_far_origin_roundoff() {
    let mut a = frame();
    a.body_pos.x = MAX_POSE_COORD;
    let mut b = a.clone();
    b.model_bones[0].translation.x = 0.005;
    let labels = [
        left(mark(1)),
        left(FootContactAnnotation {
            local_point: Vec3::X * 9e-6,
            ..mark(1)
        }),
    ];
    let frames = [a, b].into_iter().cycle().take(20_001).collect::<Vec<_>>();
    let contacts = labels
        .into_iter()
        .cycle()
        .take(frames.len())
        .collect::<Vec<_>>();
    let r = analyze(&frames, &contacts);
    near(r.peak_tangential_slip_m, 0.005);
    near(r.peak_anchor_slip_m, 0.005);
    assert_eq!(r.worst_anchor_slip.unwrap().frame_index, 1);
}
