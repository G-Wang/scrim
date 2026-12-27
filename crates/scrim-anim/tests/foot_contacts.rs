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
    near(r.peak_anchor_slip_m, 0.26);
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
    for scale in [1e-18, 1., 1e24] {
        let mut a = frame();
        a.body_pos = Vec3::Y * 3.;
        let mut c = mark(55);
        c.support_kind = SupportKind::Slope;
        c.support_normal_local = Vec3::new(0., 3., 4.) * scale;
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
    near(r.peak_tangential_slip_m, 0.015);
    near(r.peak_anchor_slip_m, 0.015);
}
