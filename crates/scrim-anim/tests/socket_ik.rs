//! Exercise the offset solver through the public Scrim API.
#![forbid(unsafe_code)]
use core::f32::consts::PI;
use scrim_anim::{
    LocalPose, ModelPose, Skeleton, SocketIkResult, SocketIkTarget, Trs, WristTwistLimit,
    solve_two_bone_socket_ik,
};
use scrim_math::{
    dmath,
    glam::{Quat, Vec3},
    spatial::{
        quat_from_rotation_x as rx, quat_from_rotation_y as ry, quat_from_rotation_z as rz,
        quat_mul, quat_rotate_vec3, slerp,
    },
};

fn rig() -> (Skeleton, LocalPose, ModelPose) {
    let s = Skeleton::humanoid_biped("fixture");
    let l = s.bind_local_pose();
    let mut m = ModelPose::default();
    s.eval_model_pose(&l, &mut m);
    (s, l, m)
}
fn grip() -> SocketIkTarget {
    SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.082, rz(0.21)),
        target_model: Trs::from_tr(Vec3::new(0.0, 1.22, 0.313), rx(-0.17)),
        pole_model: Vec3::new(-0.56, 1., 0.),
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    }
}
fn twist() -> WristTwistLimit {
    WristTwistLimit {
        axis_local: Vec3::NEG_Y,
        max_angle_rad: 0.24,
        preferred_angle_rad: 0.06,
    }
}
fn equal_bytes(a: &[Trs], b: &[Trs]) {
    let bits = |t: &Trs| {
        t.translation
            .to_array()
            .into_iter()
            .chain(t.rotation.to_array())
            .chain(t.scale.to_array())
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(bits(x), bits(y), "bone {i}");
    }
}
fn check(
    s: &Skeleton,
    l: &LocalPose,
    m: &ModelPose,
    end: usize,
    t: &SocketIkTarget,
    r: &SocketIkResult,
) {
    let mut fk = ModelPose::default();
    s.eval_model_pose(l, &mut fk);
    equal_bytes(&fk.bones, &m.bones);
    let actual = Trs::compose(m.bones[end], t.socket_local).canonicalized();
    assert_eq!(r.reachable_socket, actual);
    assert!(
        (r.position_error - (actual.translation - t.target_model.translation).length()).abs()
            < 1e-6
    );
    assert!(r.angle_error_rad.is_finite() && (0.0..=PI).contains(&r.angle_error_rad));
    assert!(r.stretch_error.is_finite() && r.stretch_error >= 0.);
    if t.max_stretch == 1. {
        assert!(r.stretch_error < 1e-5, "{r:?}");
        for (idx, length) in [(end - 1, 0.30), (end, 0.26)] {
            let d = m.bones[idx]
                .translation
                .distance(m.bones[idx - 1].translation);
            assert!((d - length).abs() < 1e-5, "{idx} length {d}");
        }
    }
}

#[test]
fn bind_pose_palm_contacts_on_either_arm_leave_the_other_chain_alone() {
    for (side, hand, other) in [
        (1., "hand_l", "upper_arm_r"),
        (-1., "hand_r", "upper_arm_l"),
    ] {
        let (s, mut l, mut m) = rig();
        assert_eq!(s.bone_count(), 18);
        let i = s.bone_index(hand).unwrap();
        let j = s.bone_index(other).unwrap();
        let before = m.clone();
        let mut t = grip();
        t.pole_model.x = side * 0.56;
        let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
        check(&s, &l, &m, i, &t, &r);
        assert!(r.position_error < 1e-5 && r.angle_error_rad < 1e-5, "{r:?}");
        assert!(!r.reach_limited && !r.twist_limited);
        assert!(
            (m.bones[i]
                .translation
                .distance(r.reachable_socket.translation)
                - 0.082)
                .abs()
                < 1e-5
        );
        equal_bytes(&m.bones[j..j + 3], &before.bones[j..j + 3]);
    }
}

#[test]
fn secondary_pommel_contact_is_relative_to_the_achieved_primary_grip() {
    let (s, mut l, mut m) = rig();
    let mut t = grip();
    t.target_model.translation.x = -0.07;
    let h = s.bone_index("hand_r").unwrap();
    let g = s.bone_index("hand_l").unwrap();
    let first = solve_two_bone_socket_ik(&s, &mut l, &mut m, h, &t).unwrap();
    assert!(first.position_error < 1e-5);
    let right = m.bones[h];
    t.target_model = Trs::compose(
        first.reachable_socket,
        Trs::from_tr(Vec3::X * 0.128, rz(PI)),
    );
    t.pole_model.x = 0.56;
    let second = solve_two_bone_socket_ik(&s, &mut l, &mut m, g, &t).unwrap();
    check(&s, &l, &m, g, &t, &second);
    assert!(
        second.position_error < 1e-5 && second.angle_error_rad < 1e-5,
        "{second:?}"
    );
    assert_eq!(right, m.bones[h]);
    let d = first
        .reachable_socket
        .translation
        .distance(second.reachable_socket.translation);
    assert!((d - 0.128).abs() < 1e-5);
}

#[test]
fn a_rotation_blend_keeps_full_contact_and_does_not_accumulate_weight() {
    for rot_weight in [0., 0.25, 0.5, 0.9, 1.] {
        let (s, mut l, mut m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let mut t = grip();
        t.rot_weight = rot_weight;
        t.socket_local.rotation = Quat::IDENTITY;
        t.target_model.rotation = ry(1.24);
        let expected = slerp(m.bones[i].rotation, t.target_model.rotation, rot_weight);
        let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
        check(&s, &l, &m, i, &t, &r);
        assert!(r.position_error < 1e-5, "{r:?}");
        assert!((r.angle_error_rad - 1.24 * (1. - rot_weight)).abs() < 1e-5);
        let got = quat_rotate_vec3(m.bones[i].rotation, Vec3::Z);
        assert!(got.distance(quat_rotate_vec3(expected, Vec3::Z)) < 1e-5);
    }
}

#[test]
fn binding_twist_compensates_an_off_axis_palm() {
    for q in [-3.04, -3.0, -2.93, -1.55, -1.1, 1.25, 1.58] {
        let (s, mut l, mut m) = rig();
        let mut t = grip();
        let i = s.bone_index("hand_r").unwrap();
        t.socket_local.rotation = Quat::IDENTITY;
        t.target_model.rotation = ry(q);
        t.twist_limit = Some(twist());
        let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
        check(&s, &l, &m, i, &t, &r);
        let wrist = l.bones[i].rotation;
        let turn = 2. * dmath::atan2(-wrist.y, wrist.w);
        assert!((turn - 0.06).abs() <= 0.24001, "{q} {turn}");
        assert!(r.twist_limited && !r.reach_limited && r.angle_error_rad > 0.02);
        assert!(r.position_error < 0.001, "{q} {r:?}");
    }
}

#[test]
fn reach_limits_include_a_collinear_pole_and_a_folded_origin() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let p = m.bones[i - 2].translation;
    let mut t = grip();
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model.rotation = Quat::IDENTITY;
    t.pole_model = p - Vec3::Y * 0.7;
    for (reach, limited) in [(0., true), (0.01, true), (0.37, false), (1.45, true)] {
        t.target_model.translation = p + Vec3::Z * 0.082 - Vec3::Y * reach;
        let (mut a, mut b) = (l.clone(), m.clone());
        let r = solve_two_bone_socket_ik(&s, &mut a, &mut b, i, &t).unwrap();
        check(&s, &a, &b, i, &t, &r);
        assert_eq!(r.reach_limited, limited, "{r:?}");
        if limited {
            assert!(r.position_error > 0.01);
        } else {
            assert!(r.position_error < 1e-5);
        }
        assert!(!r.twist_limited);
        let mut c = l.clone();
        let mut d = m.clone();
        let again = solve_two_bone_socket_ik(&s, &mut c, &mut d, i, &t).unwrap();
        equal_bytes(&a.bones, &c.bones);
        equal_bytes(&b.bones, &d.bones);
        assert_eq!(r, again);
    }
}

#[test]
fn refinement_does_not_compound_stretch_or_pull_the_rotation_only_shoulder() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let mut t = grip();
    t.target_model.translation.z = 1.5;
    t.target_model.rotation = quat_mul(ry(1.67), rz(0.19));
    t.twist_limit = Some(twist());
    t.max_stretch = 1.15;
    for weight in [0., 0.5, 1.] {
        let (mut a, mut b) = (l.clone(), m.clone());
        t.pos_weight = weight;
        let r = solve_two_bone_socket_ik(&s, &mut a, &mut b, i, &t).unwrap();
        check(&s, &a, &b, i, &t, &r);
        assert!(r.reach_limited && r.position_error > 0.5);
        assert!(r.stretch_error <= 0.56 * 0.15 + 1e-5);
        if weight == 0. {
            equal_bytes(&a.bones[..i], &l.bones[..i]);
            assert_eq!(r.stretch_error.to_bits(), 0);
        }
        if weight == 1. {
            assert!((r.stretch_error - 0.56 * 0.15).abs() < 1e-5);
        }
    }
}

#[test]
fn zero_blend_reports_the_existing_contact_and_preserves_even_signed_zeros() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_l").unwrap();
    let mut t = grip();
    t.target_model.rotation = ry(1.8);
    solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    l.bones[0].translation.x = -0.;
    s.eval_model_pose(&l, &mut m);
    let (before, original) = (l.clone(), m.clone());
    t.pos_weight = 0.;
    t.rot_weight = 0.;
    t.twist_limit = Some(twist());
    t.target_model.translation.x = 2.;
    t.target_model.rotation = Quat::IDENTITY;
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    check(&s, &l, &m, i, &t, &r);
    assert!(r.reach_limited && r.twist_limited);
    assert!(r.position_error > 1.9 && r.angle_error_rad > 1.7);
    equal_bytes(&l.bones, &before.bones);
    equal_bytes(&m.bones, &original.bones);
}

#[test]
fn a_wrapped_preference_and_a_singular_swing_are_well_defined() {
    for sign in [-1., 1.] {
        let (s, mut l, mut m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let mut t = grip();
        t.pos_weight = 0.;
        t.socket_local.rotation = Quat::IDENTITY;
        t.twist_limit = Some(WristTwistLimit {
            preferred_angle_rad: PI - 0.01,
            axis_local: Vec3::Y * 2.,
            ..twist()
        });
        for turn in [ry(-PI + 0.05), Quat::from_xyzw(1., 0., 0., 0.)] {
            t.target_model.rotation = turn * sign;
            let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
            assert!(!r.twist_limited && r.angle_error_rad < 1e-5);
            for f in r
                .reachable_socket
                .rotation
                .to_array()
                .into_iter()
                .chain(r.reachable_socket.translation.to_array())
                .chain([r.position_error, r.angle_error_rad, r.stretch_error])
            {
                assert_ne!(f.to_bits(), (-0f32).to_bits());
            }
        }
    }
}

#[test]
fn all_contact_inputs_are_validated_without_partial_writes() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let reject = |mut a: LocalPose, mut b: ModelPose, end, t: SocketIkTarget| {
        let (before, world) = (a.clone(), b.clone());
        let err = solve_two_bone_socket_ik(&s, &mut a, &mut b, end, &t).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_bytes(&before.bones, &a.bones);
        equal_bytes(&world.bones, &b.bones);
    };
    for bad in [0, 1, 18, usize::MAX] {
        reject(l.clone(), m.clone(), bad, grip());
    }
    for n in [0, 17, 19] {
        reject(
            LocalPose {
                bones: vec![Trs::IDENTITY; n],
            },
            m.clone(),
            i,
            grip(),
        );
        reject(
            l.clone(),
            ModelPose {
                bones: vec![Trs::IDENTITY; n],
            },
            i,
            grip(),
        );
    }
    let invalid = |t: SocketIkTarget| reject(l.clone(), m.clone(), i, t);
    for f in [-0.01, 1.01, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        invalid(SocketIkTarget {
            pos_weight: f,
            ..grip()
        });
        invalid(SocketIkTarget {
            rot_weight: f,
            ..grip()
        });
    }
    for f in [0.99, 1.51, f32::INFINITY, f32::NAN] {
        invalid(SocketIkTarget {
            max_stretch: f,
            ..grip()
        });
    }
    let bad_limit = |k| {
        invalid(SocketIkTarget {
            twist_limit: Some(k),
            ..grip()
        })
    };
    for f in [PI + 0.01, -PI - 0.01, f32::NAN, f32::INFINITY] {
        bad_limit(WristTwistLimit {
            max_angle_rad: f,
            ..twist()
        });
        bad_limit(WristTwistLimit {
            preferred_angle_rad: f,
            ..twist()
        });
    }
    bad_limit(WristTwistLimit {
        max_angle_rad: -0.1,
        ..twist()
    });
    bad_limit(WristTwistLimit {
        axis_local: Vec3::ZERO,
        ..twist()
    });
    for v in [Vec3::splat(f32::INFINITY), Vec3::new(0., 0., f32::NAN)] {
        invalid(SocketIkTarget {
            pole_model: v,
            ..grip()
        });
        bad_limit(WristTwistLimit {
            axis_local: v,
            ..twist()
        });
    }
    let mut short = m.clone();
    short.bones[i].translation = short.bones[i - 1].translation;
    reject(l.clone(), short, i, grip());
    for bad in [
        Trs::from_translation(Vec3::splat(f32::NAN)),
        Trs::from_translation(Vec3::splat(f32::INFINITY)),
        Trs::from_tr(Vec3::ZERO, Quat::from_xyzw(0., 0., 0., 0.)),
        Trs::from_tr(Vec3::ZERO, Quat::IDENTITY * 2.),
        Trs::from_tr(Vec3::ZERO, Quat::from_xyzw(0., 0., f32::NAN, 1.)),
        Trs {
            scale: Vec3::ZERO,
            ..Trs::IDENTITY
        },
        Trs {
            scale: Vec3::splat(f32::NAN),
            ..Trs::IDENTITY
        },
    ] {
        let mut a = l.clone();
        let mut b = m.clone();
        a.bones[i] = bad;
        b.bones[i - 1] = bad;
        reject(a, m.clone(), i, grip());
        reject(l.clone(), b, i, grip());
        invalid(SocketIkTarget {
            socket_local: bad,
            ..grip()
        });
        invalid(SocketIkTarget {
            target_model: bad,
            ..grip()
        });
    }
    let scaled = Trs {
        scale: Vec3::new(1., 1.0002, 1.),
        ..Trs::IDENTITY
    };
    invalid(SocketIkTarget {
        socket_local: scaled,
        ..grip()
    });
    invalid(SocketIkTarget {
        target_model: scaled,
        pos_weight: 0.,
        rot_weight: 0.,
        ..grip()
    });
}

#[test]
fn a_scaled_wrist_keeps_the_second_hilt_contact_rigid() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    l.bones[i].scale = Vec3::splat(2.);
    s.eval_model_pose(&l, &mut m);
    let mut t = grip();
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    let mut fk = ModelPose::default();
    s.eval_model_pose(&l, &mut fk);
    equal_bytes(&fk.bones, &m.bones);
    let at = Trs::compose(m.bones[i], t.socket_local);
    assert!((at.translation.distance(t.target_model.translation) - r.position_error).abs() < 1e-6);
    assert_eq!(r.reachable_socket.scale, Vec3::ONE);
    assert!(r.position_error < 1e-5);
    assert!(
        (m.bones[i]
            .translation
            .distance(r.reachable_socket.translation)
            - 0.164)
            .abs()
            < 1e-5
    );
    t.target_model = Trs::compose(r.reachable_socket, Trs::from_translation(Vec3::X * 0.128));
    t.pole_model.x = 0.56;
    let j = s.bone_index("hand_l").unwrap();
    let g = solve_two_bone_socket_ik(&s, &mut l, &mut m, j, &t).unwrap();
    check(&s, &l, &m, j, &t, &g);
    assert!(
        (g.reachable_socket
            .translation
            .distance(r.reachable_socket.translation)
            - 0.128)
            .abs()
            < 1e-5
    );
}

#[test]
fn reject_stretch_outside_the_local_pose_domain_even_when_fk_is_small() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    l.bones[i - 2].scale = Vec3::splat(1e-6);
    l.bones[i - 1].translation = Vec3::NEG_Y * 9e8;
    l.bones[i].translation = l.bones[i - 1].translation;
    s.eval_model_pose(&l, &mut m);
    let mut t = grip();
    t.target_model.translation = m.bones[i - 2].translation + Vec3::NEG_Y * 3000.;
    t.max_stretch = 1.5;
    let (a, b) = (l.clone(), m.clone());
    let e = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap_err();
    assert_eq!(e.code, "E-ANIM");
    equal_bytes(&l.bones, &a.bones);
    equal_bytes(&m.bones, &b.bones);
}

#[test]
fn far_diagonal_pole_roundoff_must_not_straighten_a_bent_arm() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let p = m.bones[i - 2].translation;
    let mut t = grip();
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model =
        Trs::from_translation(p + Vec3::new(0.25, 0., 0.25) + t.socket_local.translation);
    t.pole_model = p + Vec3::new(16., 0., 16.);
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    assert!(r.position_error < 1e-5, "{r:?}");
}

#[test]
fn a_near_perpendicular_swing_must_respect_the_local_limit() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    l.bones[i - 1].rotation = rz(1.5);
    s.eval_model_pose(&l, &mut m);
    let mut t = grip();
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model.rotation = quat_mul(
        m.bones[i - 1].rotation,
        Quat::from_xyzw(1., 1.1e-6, 0., 1e-6),
    );
    t.twist_limit = Some(WristTwistLimit {
        axis_local: Vec3::Y,
        ..twist()
    });
    t.pos_weight = 0.;
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    assert!(r.twist_limited);
    let q = l.bones[i].rotation;
    let actual = 2. * dmath::atan2(q.y, q.w);
    assert!((actual - 0.3).abs() < 1e-5, "{actual}");
}

#[test]
fn releasing_a_grip_cannot_snap_the_elbow_to_a_new_pole() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    l.bones[i - 1].rotation = rx(-1.35);
    s.eval_model_pose(&l, &mut m);
    let before = m.clone();
    let t = SocketIkTarget {
        pos_weight: 1e-6,
        rot_weight: 1e-6,
        ..grip()
    };
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    check(&s, &l, &m, i, &t, &r);
    for j in i - 1..=i {
        assert!(m.bones[j].translation.distance(before.bones[j].translation) < 4e-6);
    }
}

#[test]
fn reachable_high_cross_body_grip_keeps_contact_after_clamping() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let mut t = grip();
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model = Trs::from_tr(Vec3::new(0., 1.52, 0.313), ry(-1.));
    t.twist_limit = Some(twist());
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    check(&s, &l, &m, i, &t, &r);
    let q = l.bones[i].rotation;
    let turn = 2. * dmath::atan2(-q.y, q.w);
    assert!(
        (turn - 0.06).abs() <= 0.24001 && !r.reach_limited && r.twist_limited,
        "{turn} {r:?}"
    );
    assert!(r.position_error < 0.001, "{r:?}");
}

#[test]
fn oblique_axis_is_bounded_even_when_the_swing_nearly_reverses_it() {
    for (center, width) in [
        (0.06, 0.24),
        (0.11, 0.01),
        (0.012, 0.),
        (-1.6, 0.),
        (2.82, 1e-4),
    ] {
        let (s, mut l, mut m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let mut t = grip();
        t.pos_weight = 0.;
        t.socket_local.rotation = Quat::IDENTITY;
        // A perpendicular direction perturbed by four and thirteen ULPs.
        let bits = core::f32::consts::FRAC_1_SQRT_2.to_bits();
        t.target_model.rotation = Quat::from_xyzw(
            f32::from_bits(bits + 4),
            -f32::from_bits(bits - 13),
            0.,
            1e-6,
        );
        let axis = Vec3::new(1., 1., 0.);
        t.twist_limit = Some(WristTwistLimit {
            axis_local: axis,
            preferred_angle_rad: center,
            max_angle_rad: width,
        });
        let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
        assert!(r.twist_limited);
        let q = l.bones[i].rotation;
        let d = Vec3::new(q.x, q.y, q.z).dot(axis.normalize());
        let turn = 2. * dmath::atan2(d, q.w);
        assert!((turn - center).abs() <= width + 1e-5, "{turn} {q:?}");
        let widened = (f64::from(q.x) + f64::from(q.y)) * std::f64::consts::FRAC_1_SQRT_2;
        let alt = 2. * dmath::atan2(widened as f32, q.w);
        assert!((alt - center).abs() <= width + 1e-5, "{alt} {q:?}");
    }
}

#[test]
fn a_light_touch_from_a_legal_half_swing_stays_near_the_source() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    l.bones[i].rotation = Quat::from_xyzw(0.9999995, 0., 0., 0.001);
    s.eval_model_pose(&l, &mut m);
    let mut t = grip();
    t.pos_weight = 0.;
    t.rot_weight = 0.001;
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model.rotation = ry(2.7);
    t.twist_limit = Some(WristTwistLimit {
        axis_local: Vec3::Y,
        ..twist()
    });
    let before = Trs::compose(m.bones[i], t.socket_local);
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    let distance = before.translation.distance(r.reachable_socket.translation);
    assert!(distance < 0.001, "moved {distance} m");
}

#[test]
fn twist_depends_on_direction_even_at_the_extremes_of_axis_scale() {
    for y in [1e-8, 1e25, f32::MAX, f32::from_bits(1)] {
        let (s, mut l, mut m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let mut t = grip();
        t.pos_weight = 0.;
        t.socket_local.rotation = Quat::IDENTITY;
        t.target_model.rotation = ry(1.);
        t.twist_limit = Some(WristTwistLimit {
            axis_local: Vec3::Y * y,
            ..twist()
        });
        let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
        assert!(r.twist_limited && (r.angle_error_rad - 0.7).abs() < 1e-5);
    }
}

#[test]
fn activating_the_limit_does_not_change_the_bend_plane() {
    let mut previous = None;
    for angle in [-0.0097, -0.0098] {
        let (s, mut l, mut m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let mut t = grip();
        t.socket_local.rotation = Quat::IDENTITY;
        t.target_model.rotation = ry(angle);
        t.twist_limit = Some(twist());
        let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
        let elbow = m.bones[i - 1].translation;
        if let Some(last) = previous {
            assert!(r.twist_limited);
            assert!(
                elbow.distance(last) < 0.001,
                "elbow moved {} m",
                elbow.distance(last)
            );
            assert!(r.angle_error_rad < 0.001, "{r:?}");
        } else {
            assert!(!r.twist_limited);
        }
        assert!(r.position_error < 1e-5, "{r:?}");
        previous = Some(elbow);
    }
}

#[test]
fn clamped_contacts_can_use_the_remaining_physical_stretch() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let mut t = grip();
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model = Trs::from_tr(Vec3::new(0.25, 1.32, 0.15), ry(-3.));
    t.twist_limit = Some(twist());
    for limit in [1.15, 1.02, 1.] {
        let (mut a, mut b) = (l.clone(), m.clone());
        t.max_stretch = limit;
        let r = solve_two_bone_socket_ik(&s, &mut a, &mut b, i, &t).unwrap();
        check(&s, &a, &b, i, &t, &r);
        assert!(r.twist_limited);
        if limit > 1.1 {
            assert!(!r.reach_limited && r.position_error < 0.001, "{r:?}");
            assert!(r.stretch_error > 0.01 && r.stretch_error < 0.032, "{r:?}");
        } else {
            assert!(r.reach_limited && r.position_error > 0.01, "{r:?}");
        }
        assert!(r.stretch_error <= 0.56 * (limit - 1.) + 1e-5);
        assert!(
            (b.bones[i]
                .translation
                .distance(r.reachable_socket.translation)
                - 0.082)
                .abs()
                < 1e-6
        );
    }
}

#[test]
fn fully_weighting_a_saturated_target_cannot_snap_the_arm() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let mut t = grip();
    t.target_model.translation.z = 1.5;
    t.target_model.rotation = ry(1.67);
    t.twist_limit = Some(twist());
    let mut prev = None;
    for w in [0.999999, 1.] {
        let (mut c, mut d) = (l.clone(), m.clone());
        t.pos_weight = w;
        let r = solve_two_bone_socket_ik(&s, &mut c, &mut d, i, &t).unwrap();
        assert!(r.twist_limited && r.reach_limited);
        if let Some(last) = prev {
            let displacement = r.reachable_socket.translation.distance(last);
            assert!(displacement < 1e-4, "moved {displacement} m");
        }
        prev = Some(r.reachable_socket.translation);
    }
}

#[test]
fn a_sweep_of_two_weighted_grips_remains_finite_and_reproducible() {
    let (s, l, m) = rig();
    for (name, side) in [("hand_r", -1.), ("hand_l", 1.)] {
        let i = s.bone_index(name).unwrap();
        for frame in 0..=120 {
            let u = frame as f32 / 120.;
            let mut t = grip();
            t.pos_weight = u;
            t.rot_weight = 1. - u;
            t.pole_model.x = side * 0.5;
            t.target_model = Trs::from_tr(
                Vec3::new(0.15 * side, 1.18 + 0.32 * u, 0.3),
                quat_mul(ry(-2.7 + 4.8 * u), rx(0.65 * side)),
            );
            let limit = twist();
            t.twist_limit = Some(limit);
            let solve = || {
                let (mut a, mut b) = (l.clone(), m.clone());
                let r = solve_two_bone_socket_ik(&s, &mut a, &mut b, i, &t).unwrap();
                check(&s, &a, &b, i, &t, &r);
                let q = a.bones[i].rotation;
                let turn = 2. * dmath::atan2(-q.y, q.w);
                assert!((turn - limit.preferred_angle_rad).abs() <= limit.max_angle_rad + 1e-5);
                (a, b, r)
            };
            let (a, b, r) = solve();
            let (c, d, u) = solve();
            assert_eq!(r, u);
            equal_bytes(&a.bones, &c.bones);
            equal_bytes(&b.bones, &d.bones);
        }
    }
}

#[test]
fn twist_can_make_a_previously_out_of_range_contact_reachable() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let root = m.bones[i - 2].translation;
    let mut t = grip();
    t.socket_local.rotation = Quat::IDENTITY;
    for (reach, stretch) in [(0.52, 1.), (0.58, 1.15)] {
        t.target_model = Trs::from_tr(root + Vec3::Z * reach, ry(3.));
        t.max_stretch = stretch;
        t.twist_limit = None;
        t.pos_weight = 1.;
        let initial = solve_two_bone_socket_ik(&s, &mut l.clone(), &mut m.clone(), i, &t).unwrap();
        assert!(
            initial.reach_limited && initial.position_error > 0.01,
            "{initial:?}"
        );

        t.twist_limit = Some(twist());
        let mut prior = None;
        for weight in [0.999999, 1.] {
            t.pos_weight = weight;
            let (mut a, mut b) = (l.clone(), m.clone());
            let r = solve_two_bone_socket_ik(&s, &mut a, &mut b, i, &t).unwrap();
            check(&s, &a, &b, i, &t, &r);
            assert!(r.twist_limited && !r.reach_limited, "{r:?}");
            assert!(r.position_error < 1e-5, "{r:?}");
            let elbow = b.bones[i - 1].translation;
            if let Some(last) = prior {
                assert!(
                    elbow.distance(last) < 1e-4,
                    "elbow moved {}",
                    elbow.distance(last)
                );
            }
            prior = Some(elbow);
        }
    }
}

#[test]
fn half_weight_twist_fit_blends_the_supporting_chain_just_once() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let mut t = grip();
    t.pos_weight = 0.5;
    t.socket_local.rotation = Quat::IDENTITY;
    t.target_model.rotation = ry(2.1);
    let (mut start, mut model) = (l.clone(), m.clone());
    solve_two_bone_socket_ik(&s, &mut start, &mut model, i, &t).unwrap();
    let unbounded = Trs::compose(model.bones[i], t.socket_local).translation;
    let (mut a, mut b) = (l.clone(), m.clone());
    t.twist_limit = Some(twist());
    let r = solve_two_bone_socket_ik(&s, &mut a, &mut b, i, &t).unwrap();
    assert!(r.twist_limited);
    check(&s, &a, &b, i, &t, &r);
    // A reachable point is already halfway blended. The clamp moves
    // the palm on this same pose. Only that shift needs compensation.
    start.bones[i].rotation = a.bones[i].rotation;
    s.eval_model_pose(&start, &mut model);
    let limited = Trs::compose(model.bones[i], t.socket_local).translation;
    let expected = limited + (unbounded - limited) * t.pos_weight;
    assert!(limited.distance(unbounded) > 0.02);
    assert!(
        r.reachable_socket.translation.distance(expected) < 1e-5,
        "{r:?}, expected {expected:?}"
    );
}

#[test]
fn partial_weight_is_continuous_as_the_twist_limit_engages() {
    for weight in [0.2, 0.5, 0.85, 1.] {
        let (s, l, m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let mut t = grip();
        t.pos_weight = weight;
        t.socket_local.rotation = Quat::IDENTITY;
        t.target_model.rotation = ry(1.2);
        let (mut free, mut full) = (l.clone(), m.clone());
        solve_two_bone_socket_ik(&s, &mut free, &mut full, i, &t).unwrap();
        let q = free.bones[i].rotation;
        let angle = (2. * dmath::atan2(-q.y, q.w)).abs();
        let mut bound = twist();
        bound.preferred_angle_rad = 0.;
        bound.max_angle_rad = angle - 0.0001;
        t.twist_limit = Some(bound);
        let (mut fixed, mut clamped) = (l, m);
        let r = solve_two_bone_socket_ik(&s, &mut fixed, &mut clamped, i, &t).unwrap();
        assert!(r.twist_limited);
        let elbow = clamped.bones[i - 1]
            .translation
            .distance(full.bones[i - 1].translation);
        let change = clamped.bones[i]
            .translation
            .distance(full.bones[i].translation);
        assert!(
            elbow < 0.001 && change < 0.001 && r.angle_error_rad < 0.001,
            "weight {weight} moved elbow {elbow} and wrist {change}, {r:?}"
        );
    }
}

#[test]
fn clipped_reach_does_not_snap_in_at_the_twist_boundary() {
    for weight in [0.2, 0.5, 0.85, 1.] {
        let (s, l, m) = rig();
        let i = s.bone_index("hand_r").unwrap();
        let root = m.bones[i - 2].translation;
        let mut t = grip();
        t.pos_weight = weight;
        t.socket_local.rotation = Quat::IDENTITY;
        t.target_model = Trs::from_tr(
            root + Vec3::Z * 1.5 + quat_rotate_vec3(ry(1.2), t.socket_local.translation),
            ry(1.2),
        );
        t.pole_model = root - Vec3::Y;
        let (mut free, mut full) = (l.clone(), m.clone());
        let before = solve_two_bone_socket_ik(&s, &mut free, &mut full, i, &t).unwrap();
        t.twist_limit = Some(WristTwistLimit {
            preferred_angle_rad: 0.,
            max_angle_rad: 1.1999,
            ..twist()
        });
        let (mut fixed, mut clamped) = (l, m);
        let r = solve_two_bone_socket_ik(&s, &mut fixed, &mut clamped, i, &t).unwrap();
        assert!(r.twist_limited && r.reach_limited);
        let elbow = clamped.bones[i - 1]
            .translation
            .distance(full.bones[i - 1].translation);
        let change = r
            .reachable_socket
            .translation
            .distance(before.reachable_socket.translation);
        assert!(
            elbow < 0.001 && change < 0.001 && r.angle_error_rad < 0.001,
            "weight {weight} moved elbow {elbow} and grip {change}, {r:?}"
        );
    }
}

#[test]
fn partial_twist_onset_keeps_weighted_lengths() {
    let (s, l, m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let root = m.bones[i - 2].translation;
    let mut t = grip();
    t.pos_weight = 0.2;
    t.max_stretch = 1.15;
    t.socket_local = Trs::from_translation(Vec3::Y * 0.082);
    t.target_model = Trs::from_tr(root + Vec3::Z * 0.54 + t.socket_local.translation, ry(1.2));
    t.pole_model = root - Vec3::Y;
    let (mut free, mut full) = (l.clone(), m.clone());
    let before = solve_two_bone_socket_ik(&s, &mut free, &mut full, i, &t).unwrap();
    t.twist_limit = Some(WristTwistLimit {
        preferred_angle_rad: 0.,
        max_angle_rad: 1.1999,
        ..twist()
    });
    let (mut fixed, mut clamped) = (l, m);
    let r = solve_two_bone_socket_ik(&s, &mut fixed, &mut clamped, i, &t).unwrap();
    assert!(r.twist_limited);
    assert!(
        (r.stretch_error - before.stretch_error).abs() < 0.0001,
        "{r:?}"
    );
    assert!(
        clamped.bones[i - 1]
            .translation
            .distance(full.bones[i - 1].translation)
            < 0.001
    );
}

#[test]
fn infinitesimal_weight_does_not_bend_a_straight_virtual_link() {
    let (s, mut l, mut m) = rig();
    let i = s.bone_index("hand_r").unwrap();
    let root = m.bones[i - 2].translation;
    let mut t = grip();
    t.pos_weight = 1e-6;
    t.socket_local = Trs::from_translation(Vec3::NEG_Y * 0.08);
    t.target_model = Trs::from_tr(root + Vec3::Z * 0.4 + t.socket_local.translation, ry(1.2));
    t.twist_limit = Some(twist());
    t.pole_model = root - Vec3::Y;
    let before = m.bones[i - 1].translation;
    let r = solve_two_bone_socket_ik(&s, &mut l, &mut m, i, &t).unwrap();
    assert!(r.twist_limited);
    let delta = m.bones[i - 1].translation.distance(before);
    assert!(delta < 1e-5, "elbow moved {delta}");
}
