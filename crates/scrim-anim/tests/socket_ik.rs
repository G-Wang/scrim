//! Exercise the offset solver through the public Scrim API.
#![forbid(unsafe_code)]
use core::f32::consts::PI;
use scrim_anim::{
    LocalPose, ModelPose, Skeleton, SocketIkResult, SocketIkTarget, Trs, WristTwistLimit,
    solve_two_bone_socket_ik, solve_two_bone_socket_pivot_ik,
};
use scrim_math::{
    dmath,
    glam::{Quat, Vec3},
    spatial::{
        normalize4, quat_from_rotation_x as rx, quat_from_rotation_y as ry,
        quat_from_rotation_z as rz, quat_mul, quat_rotate_vec3, slerp,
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

#[test]
fn pivot_ik_issue_211_exact_repro_keeps_feasible_unchanged_and_fixes_090_rad() {
    let s = Skeleton::humanoid_biped("arm");
    let mut fresh = ModelPose::default();
    s.eval_model_pose(&s.bind_local_pose(), &mut fresh);
    let end = 11usize;
    let shoulder = fresh.bones[9].translation;
    let contact = shoulder + 0.90 * Vec3::Z;

    // 1. Feasible preferred angles (0.50 rad and 0.00 rad) match solve_two_bone_socket_ik bit-for-bit.
    for angle in [0.50_f32, 0.0] {
        let cfg = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
            target_model: Trs::from_tr(contact, ry(angle)),
            pole_model: shoulder + Vec3::NEG_Y,
            pos_weight: 1.,
            rot_weight: 1.,
            max_stretch: 1.,
            twist_limit: None,
        };
        let (mut l_fixed, mut m_fixed) = (s.bind_local_pose(), fresh.clone());
        let r_fixed = solve_two_bone_socket_ik(&s, &mut l_fixed, &mut m_fixed, end, &cfg).unwrap();
        let (mut l_pivot, mut m_pivot) = (s.bind_local_pose(), fresh.clone());
        let r_pivot =
            solve_two_bone_socket_pivot_ik(&s, &mut l_pivot, &mut m_pivot, end, &cfg).unwrap();

        check(&s, &l_pivot, &m_pivot, end, &cfg, &r_pivot);
        equal_bytes(&l_fixed.bones, &l_pivot.bones);
        equal_bytes(&m_fixed.bones, &m_pivot.bones);
        assert_eq!(r_fixed, r_pivot);
        assert!(!r_pivot.reach_limited && r_pivot.position_error < 1e-4);
        assert!(r_pivot.angle_error_rad < 1e-5);
    }

    // 2. Over-extended preferred angle (0.90 rad): fixed misses by 159 mm, pivot hits < 0.1 mm
    //    with zero arm stretch, exact tool length, minimum geodesic swing, and preserved roll.
    let cfg_090 = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(contact, ry(0.90)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };
    let (mut l_fixed, mut m_fixed) = (s.bind_local_pose(), fresh.clone());
    let r_fixed = solve_two_bone_socket_ik(&s, &mut l_fixed, &mut m_fixed, end, &cfg_090).unwrap();
    assert!(r_fixed.reach_limited && r_fixed.position_error > 0.15);

    let (mut l_pivot, mut m_pivot) = (s.bind_local_pose(), fresh.clone());
    let r_pivot =
        solve_two_bone_socket_pivot_ik(&s, &mut l_pivot, &mut m_pivot, end, &cfg_090).unwrap();
    check(&s, &l_pivot, &m_pivot, end, &cfg_090, &r_pivot);
    assert!(
        !r_pivot.reach_limited && !r_pivot.twist_limited,
        "0.90 rad contact is well inside combined rigid reach: {r_pivot:?}"
    );
    assert!(
        r_pivot.position_error < 1e-4,
        "expected < 0.1 mm tip error, got {}",
        r_pivot.position_error
    );
    assert!(
        r_pivot.stretch_error < 1e-5,
        "expected zero arm stretch, got {}",
        r_pivot.stretch_error
    );
    let achieved_tool_len =
        (r_pivot.reachable_socket.translation - m_pivot.bones[end].translation).length();
    assert!(
        (achieved_tool_len - 0.70).abs() < 1e-5,
        "rigid tool length must stay 0.70 m, got {achieved_tool_len}"
    );
    // Theoretical minimum swing angle: 0.90 - acos((0.90^2 + 0.70^2 - 0.5599^2) / (2 * 0.90 * 0.70)).
    let cos_max = (0.90_f32 * 0.90 + 0.70 * 0.70 - 0.5599 * 0.5599) / (2.0 * 0.90 * 0.70);
    let expected_swing = 0.90 - dmath::acos(cos_max);
    assert!(
        (r_pivot.angle_error_rad - expected_swing).abs() < 1e-3,
        "expected minimum swing ~{expected_swing:.5} rad, got {:.5} rad",
        r_pivot.angle_error_rad
    );
    // Pure yaw swing in XZ plane preserves the socket's +Y axis (zero spurious axial roll).
    let achieved_up = quat_rotate_vec3(r_pivot.reachable_socket.rotation, Vec3::Y);
    assert!(
        achieved_up.distance(Vec3::Y) < 1e-5,
        "pure XZ swing must preserve +Y roll axis, got {achieved_up:?}"
    );
}

#[test]
fn pivot_ik_oblique_tool_inner_shell_and_geodesic_minimality() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;

    // 1. Oblique tool translation + non-identity socket_local rotation hitting outer reach boundary.
    let socket_local = Trs::from_tr(Vec3::new(0.25, -0.35, 0.55), quat_mul(rx(0.4), rz(-0.3)));
    let tool_len = socket_local.translation.length();
    let contact = shoulder + Vec3::new(0.30, -0.15, 0.85);
    let pref_rot = quat_mul(ry(1.1), rx(-0.5));
    let cfg = SocketIkTarget {
        socket_local,
        target_model: Trs::from_tr(contact, pref_rot),
        pole_model: shoulder + Vec3::new(-0.3, -1.0, 0.0),
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };
    let (mut lp, mut mp) = (l.clone(), m.clone());
    let r = solve_two_bone_socket_pivot_ik(&s, &mut lp, &mut mp, end, &cfg).unwrap();
    check(&s, &lp, &mp, end, &cfg, &r);
    assert!(!r.reach_limited && r.position_error < 1e-4 && r.stretch_error < 1e-5);
    assert!(r.angle_error_rad > 0.05);
    let actual_len = (r.reachable_socket.translation - mp.bones[end].translation).length();
    assert!((actual_len - tool_len).abs() < 1e-5);

    // Brute-force check over random deterministic rotations around the feasible cone:
    // none may beat `r.angle_error_rad` while keeping `|W - S| in [0.0401, 0.5599]`.
    let a = (m.bones[end - 1].translation - shoulder).length();
    let b = (m.bones[end].translation - m.bones[end - 1].translation).length();
    let hi = a + b - 1e-4;
    let axis = (contact - shoulder).normalize();
    let basis_u = axis.cross(Vec3::Y).normalize();
    let basis_v = axis.cross(basis_u).normalize();
    let d = (contact - shoulder).length();
    let c_lo = dmath::clamp(
        (d * d + tool_len * tool_len - hi * hi) / (2.0 * d * tool_len),
        -1.0,
        1.0,
    );
    let s_lo = dmath::max(0.0, 1.0 - c_lo * c_lo).sqrt();
    let wanted_wrist = quat_mul(pref_rot, socket_local.rotation.conjugate());
    let u_pref = quat_rotate_vec3(wanted_wrist, socket_local.translation).normalize();
    let mut best_oracle_swing = f32::INFINITY;
    for k in 0..720 {
        let phi = (k as f32) * (2.0 * PI / 720.0);
        let (sp, cp) = dmath::sin_cos(phi);
        let cand_u = axis * c_lo + (basis_u * cp + basis_v * sp) * s_lo;
        let dot = dmath::clamp(u_pref.dot(cand_u), -1.0, 1.0);
        let ang = dmath::acos(dot);
        if ang < best_oracle_swing {
            best_oracle_swing = ang;
        }
    }
    assert!(
        r.angle_error_rad <= best_oracle_swing + 2e-3,
        "pivot angle {:.5} exceeded dense cone oracle {:.5}",
        r.angle_error_rad,
        best_oracle_swing
    );

    // 2. Inner reach dead-zone (`|W_pref - S| < lo = 0.0401`): contact at 0.71 m with 0.70 m tool
    //    and preferred yaw = 0.0 places wrist at 0.01 m < lo. Pivot swings wrist cleanly out onto lo.
    let inner_cfg = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 0.71, Quat::IDENTITY),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };
    let (mut lf, mut mf) = (l.clone(), m.clone());
    let rf = solve_two_bone_socket_ik(&s, &mut lf, &mut mf, end, &inner_cfg).unwrap();
    assert!(rf.reach_limited && rf.position_error > 0.025);

    let (mut li, mut mi) = (l, m);
    let ri = solve_two_bone_socket_pivot_ik(&s, &mut li, &mut mi, end, &inner_cfg).unwrap();
    check(&s, &li, &mi, end, &inner_cfg, &ri);
    assert!(
        !ri.reach_limited && ri.position_error < 1e-4 && ri.stretch_error < 1e-5,
        "inner dead-zone pivot must reach contact cleanly: {ri:?}"
    );
    assert!(ri.angle_error_rad > 0.03);
}

#[test]
fn pivot_ik_unreachable_spans_and_shoulder_coincident_contact_report_exact_residuals() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;
    let a = (m.bones[end - 1].translation - shoulder).length();
    let b = (m.bones[end].translation - m.bones[end - 1].translation).length();
    let lo = (a - b).abs() + 1e-4;
    let hi = a + b - 1e-4;

    // 1. Beyond combined outer span (D = 1.50 > hi + 0.70 = 1.2599).
    let far_cfg = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 1.50, ry(1.2)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };
    let (mut lf, mut mf) = (l.clone(), m.clone());
    let rf = solve_two_bone_socket_pivot_ik(&s, &mut lf, &mut mf, end, &far_cfg).unwrap();
    check(&s, &lf, &mf, end, &far_cfg, &rf);
    assert!(rf.reach_limited && rf.stretch_error < 1e-5);
    let expected_far_err = 1.50 - (hi + 0.70);
    assert!(
        (rf.position_error - expected_far_err).abs() < 2e-3,
        "expected far residual ~{expected_far_err:.5}, got {:.5}",
        rf.position_error
    );

    // 2. Tool longer than D + hi (D = 0.10, L = 0.90 => L - D = 0.80 > hi = 0.5599).
    let long_tool_cfg = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.90, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 0.10, ry(0.8)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };
    let (mut lt, mut mt) = (l.clone(), m.clone());
    let rt = solve_two_bone_socket_pivot_ik(&s, &mut lt, &mut mt, end, &long_tool_cfg).unwrap();
    check(&s, &lt, &mt, end, &long_tool_cfg, &rt);
    assert!(rt.reach_limited && rt.stretch_error < 1e-5);
    let expected_long_err = (0.90 - 0.10) - hi;
    assert!(
        (rt.position_error - expected_long_err).abs() < 2e-3,
        "expected long-tool residual ~{expected_long_err:.5}, got {:.5}",
        rt.position_error
    );

    // 3. Inside inner dead-zone beyond tool reach (D = 0.005, L = 0.01 => D + L = 0.015 < lo = 0.0401).
    let inner_unreach_cfg = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.01, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 0.005, Quat::IDENTITY),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };
    let (mut li, mut mi) = (l.clone(), m.clone());
    let ri = solve_two_bone_socket_pivot_ik(&s, &mut li, &mut mi, end, &inner_unreach_cfg).unwrap();
    check(&s, &li, &mi, end, &inner_unreach_cfg, &ri);
    assert!(ri.reach_limited && ri.stretch_error < 1e-5);
    let expected_inner_err = lo - 0.015;
    assert!(
        (ri.position_error - expected_inner_err).abs() < 2e-3,
        "expected inner residual ~{expected_inner_err:.5}, got {:.5}",
        ri.position_error
    );

    // 4. Contact coincident with shoulder (D = 0): reachable iff L in [lo, hi].
    for (tool_len, expect_limited) in [(0.30_f32, false), (0.70_f32, true)] {
        let cfg = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * tool_len, Quat::IDENTITY),
            target_model: Trs::from_tr(shoulder, ry(0.4)),
            pole_model: shoulder + Vec3::NEG_Y,
            pos_weight: 1.,
            rot_weight: 1.,
            max_stretch: 1.,
            twist_limit: None,
        };
        let (mut lc, mut mc) = (l.clone(), m.clone());
        let rc = solve_two_bone_socket_pivot_ik(&s, &mut lc, &mut mc, end, &cfg).unwrap();
        check(&s, &lc, &mc, end, &cfg, &rc);
        assert_eq!(rc.reach_limited, expect_limited, "tool_len={tool_len}");
        if !expect_limited {
            assert!(rc.position_error < 1e-4);
        } else {
            assert!((rc.position_error - (tool_len - hi)).abs() < 2e-3);
        }
    }
}

#[test]
fn pivot_ik_collinear_preferred_axis_is_deterministic_and_follows_pole_plane() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;
    let contact = shoulder + Vec3::Z * 0.90;

    // Antiparallel preferred shaft (`ry(PI)` -> u_pref = -Z, axis = +Z): must swing cleanly in the
    // pole plane and hit `contact` to < 0.1 mm without singularity.
    let make_cfg = |pole_dir: Vec3, dist: f32| SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * dist, ry(PI)),
        pole_model: shoulder + pole_dir,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: None,
    };

    // Reachable collinear antiparallel with pole -Y vs +Y mirrors wrist Y deterministically.
    let cfg_neg_y = make_cfg(Vec3::NEG_Y, 0.90);
    let cfg_pos_y = make_cfg(Vec3::Y, 0.90);
    let (mut l1, mut m1) = (l.clone(), m.clone());
    let r1 = solve_two_bone_socket_pivot_ik(&s, &mut l1, &mut m1, end, &cfg_neg_y).unwrap();
    let (mut l1b, mut m1b) = (l.clone(), m.clone());
    let r1b = solve_two_bone_socket_pivot_ik(&s, &mut l1b, &mut m1b, end, &cfg_neg_y).unwrap();
    equal_bytes(&l1.bones, &l1b.bones);
    assert_eq!(r1, r1b);
    check(&s, &l1, &m1, end, &cfg_neg_y, &r1);
    assert!(!r1.reach_limited && r1.position_error < 1e-4);

    let (mut l2, mut m2) = (l.clone(), m.clone());
    let r2 = solve_two_bone_socket_pivot_ik(&s, &mut l2, &mut m2, end, &cfg_pos_y).unwrap();
    check(&s, &l2, &m2, end, &cfg_pos_y, &r2);
    assert!(!r2.reach_limited && r2.position_error < 1e-4);

    // Pole -Y vs +Y swings the shaft into opposite Y half-planes around `contact`.
    let dy1 = m1.bones[end].translation.y - contact.y;
    let dy2 = m2.bones[end].translation.y - contact.y;
    assert!(
        dy1.abs() > 0.20 && dy2.abs() > 0.20 && dy1 * dy2 < 0.0,
        "opposite poles must swing collinear shaft into opposite half-planes: dy1={dy1}, dy2={dy2}"
    );

    // Exact 180-degree collinear flip on unreachable far target (D = 1.50, u_pref = -Z -> +Z)
    // and collinear pole (`pole_dir = Vec3::Z` triggering fallback plane).
    for pole_dir in [Vec3::NEG_Y, Vec3::Z] {
        let cfg_180 = make_cfg(pole_dir, 1.50);
        let (mut l180, mut m180) = (l.clone(), m.clone());
        let r180 = solve_two_bone_socket_pivot_ik(&s, &mut l180, &mut m180, end, &cfg_180).unwrap();
        check(&s, &l180, &m180, end, &cfg_180, &r180);
        assert!(r180.reach_limited && r180.position_error < 0.25);
        assert!(
            (r180.angle_error_rad - PI).abs() < 1e-3,
            "180-degree collinear flip must report ~PI angle error, got {}",
            r180.angle_error_rad
        );
    }
}

#[test]
fn pivot_ik_twist_limit_stretch_weights_scale_and_atomic_errors() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;
    let contact = shoulder + Vec3::Z * 0.90;

    // 1. WristTwistLimit honored alongside reach pivoting.
    let cfg_twist = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(contact, quat_mul(ry(0.95), rz(1.4))),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.,
        twist_limit: Some(WristTwistLimit {
            axis_local: Vec3::Z,
            max_angle_rad: 0.25,
            preferred_angle_rad: 0.0,
        }),
    };
    let (mut lt, mut mt) = (l.clone(), m.clone());
    let rt = solve_two_bone_socket_pivot_ik(&s, &mut lt, &mut mt, end, &cfg_twist).unwrap();
    check(&s, &lt, &mt, end, &cfg_twist, &rt);
    assert!(rt.twist_limited, "expected twist limit to bind: {rt:?}");
    let q_rel = lt.bones[end].rotation;
    let axial_ang = (2.0 * dmath::atan2(q_rel.z, q_rel.w)).abs();
    assert!(
        axial_ang <= 0.25 + 1e-3,
        "local wrist twist exceeded 0.25 rad: {axial_ang}"
    );

    // 2. max_stretch > 1.0 expands feasible cone before pivoting, reducing required angle_error_rad
    //    while preserving solve_two_bone_ik's 1e-4 m anti-straight-lock elbow inset.
    let cfg_rigid = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(contact, ry(0.90)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.,
        rot_weight: 1.,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut cfg_stretch = cfg_rigid;
    cfg_stretch.max_stretch = 1.25;
    let (mut lr, mut mr) = (l.clone(), m.clone());
    let rr = solve_two_bone_socket_pivot_ik(&s, &mut lr, &mut mr, end, &cfg_rigid).unwrap();
    let (mut ls, mut ms) = (l.clone(), m.clone());
    let rs = solve_two_bone_socket_pivot_ik(&s, &mut ls, &mut ms, end, &cfg_stretch).unwrap();
    assert!(!rs.reach_limited && rs.position_error < 1.5e-4, "{rs:?}");
    assert!(
        rs.angle_error_rad + 0.05 < rr.angle_error_rad && rs.stretch_error > 0.05,
        "max_stretch=1.25 should trade arm stretch for smaller swing: stretch={rs:?} rigid={rr:?}"
    );

    // 3. pos_weight == 0.0 keeps bit-identical poses to solve_two_bone_socket_ik while reporting
    //    pivot reachability consistently with pos_weight > 0.0 (no reach_limited flip at 0 -> 1e-6).
    for (pw, rw, expect_fixed_limited) in [(0.0_f32, 0.0_f32, false), (0.0, 1.0, true)] {
        let mut cfg_w = cfg_rigid;
        cfg_w.pos_weight = pw;
        cfg_w.rot_weight = rw;
        let (mut la, mut ma) = (l.clone(), m.clone());
        let ra = solve_two_bone_socket_ik(&s, &mut la, &mut ma, end, &cfg_w).unwrap();
        let (mut lb, mut mb) = (l.clone(), m.clone());
        let rb = solve_two_bone_socket_pivot_ik(&s, &mut lb, &mut mb, end, &cfg_w).unwrap();
        equal_bytes(&la.bones, &lb.bones);
        equal_bytes(&ma.bones, &mb.bones);
        assert_eq!(ra.reachable_socket, rb.reachable_socket);
        assert_eq!(ra.position_error, rb.position_error);
        assert_eq!(ra.angle_error_rad, rb.angle_error_rad);
        assert_eq!(ra.stretch_error, rb.stretch_error);
        assert_eq!(ra.twist_limited, rb.twist_limited);
        assert_eq!(ra.reach_limited, expect_fixed_limited);
        assert!(!rb.reach_limited);
    }

    // 4. Non-uniform wrist bone scale and non-uniform parent/shoulder scale keep exact contact.
    let mut l_scaled = l.clone();
    l_scaled.bones[end - 2].scale = Vec3::new(1.1, 0.9, 1.05);
    l_scaled.bones[end].scale = Vec3::new(1.0, 1.2, 0.8);
    let mut m_scaled = ModelPose::default();
    s.eval_model_pose(&l_scaled, &mut m_scaled);
    let mut cfg_scaled = cfg_rigid;
    cfg_scaled.target_model = Trs::from_tr(
        m_scaled.bones[end - 2].translation + Vec3::Z * 0.90,
        ry(0.95),
    );
    let r_sc =
        solve_two_bone_socket_pivot_ik(&s, &mut l_scaled, &mut m_scaled, end, &cfg_scaled).unwrap();
    let mut fk_scaled = ModelPose::default();
    s.eval_model_pose(&l_scaled, &mut fk_scaled);
    equal_bytes(&fk_scaled.bones, &m_scaled.bones);
    assert_eq!(r_sc.reachable_socket.scale, Vec3::ONE);
    let expected_offset_len =
        (m_scaled.bones[end].scale * cfg_scaled.socket_local.translation).length();
    assert!(
        ((r_sc.reachable_socket.translation - m_scaled.bones[end].translation).length()
            - expected_offset_len)
            .abs()
            < 1e-4
    );
    assert!(!r_sc.reach_limited && r_sc.position_error < 1e-4);

    // 5. Invalid inputs across target, weights, stretch, twist, and bone index return E-ANIM
    //    atomically without writing either pose.
    let mut bad_nan = cfg_rigid;
    bad_nan.target_model.translation.x = f32::NAN;
    let mut bad_weight = cfg_rigid;
    bad_weight.pos_weight = 1.5;
    let mut bad_stretch = cfg_rigid;
    bad_stretch.max_stretch = 0.9;
    let mut bad_scale = cfg_rigid;
    bad_scale.socket_local.scale = Vec3::splat(2.0);
    let mut bad_twist = cfg_rigid;
    bad_twist.twist_limit = Some(WristTwistLimit {
        axis_local: Vec3::ZERO,
        max_angle_rad: 0.5,
        preferred_angle_rad: 0.0,
    });
    for (bad_end, bad_cfg) in [
        (end, bad_nan),
        (end, bad_weight),
        (end, bad_stretch),
        (end, bad_scale),
        (end, bad_twist),
        (0usize, cfg_rigid),
        (999usize, cfg_rigid),
    ] {
        let (mut l_err, mut m_err) = (l.clone(), m.clone());
        let err = solve_two_bone_socket_pivot_ik(&s, &mut l_err, &mut m_err, bad_end, &bad_cfg)
            .unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        assert!(err.message.contains("solve_two_bone_socket_pivot_ik"));
        equal_bytes(&l.bones, &l_err.bones);
        equal_bytes(&m.bones, &m_err.bones);
    }
}

#[test]
fn pivot_ik_pos_weight_is_continuous_including_180_flip_and_stretch() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;

    // 1. Issue #211 case, 180-degree flip (rot_weight=1.0), and max_stretch=1.5 sweep.
    let cases = [
        (
            "issue_211_090",
            l.clone(),
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(shoulder + Vec3::Z * 0.90, ry(0.90)),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 0.,
                rot_weight: 1.,
                max_stretch: 1.,
                twist_limit: None,
            },
            false,
            1e-4_f32,
        ),
        (
            "flip_180_rot1",
            l.clone(),
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(shoulder + Vec3::Z * 1.50, ry(PI)),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 0.,
                rot_weight: 1.,
                max_stretch: 1.,
                twist_limit: None,
            },
            true,
            0.25_f32,
        ),
        (
            "stretch_150",
            l.clone(),
            SocketIkTarget {
                socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
                target_model: Trs::from_tr(shoulder + Vec3::Z * 1.30, ry(0.90)),
                pole_model: shoulder + Vec3::NEG_Y,
                pos_weight: 0.,
                rot_weight: 1.,
                max_stretch: 1.5,
                twist_limit: None,
            },
            false,
            1.5e-4_f32,
        ),
    ];

    for (name, base_l, base_cfg, expect_limited, max_full_err) in cases {
        let mut base_m = ModelPose::default();
        s.eval_model_pose(&base_l, &mut base_m);

        // Zero -> 1e-6 must not snap wrist angle, tip position, or reach_limited.
        let mut c0 = base_cfg;
        c0.pos_weight = 0.0;
        let (mut l0, mut m0) = (base_l.clone(), base_m.clone());
        let r0 = solve_two_bone_socket_pivot_ik(&s, &mut l0, &mut m0, end, &c0).unwrap();

        let mut c_eps = base_cfg;
        c_eps.pos_weight = 1e-6;
        let (mut le, mut me) = (base_l.clone(), base_m.clone());
        let re = solve_two_bone_socket_pivot_ik(&s, &mut le, &mut me, end, &c_eps).unwrap();

        assert_eq!(r0.reach_limited, expect_limited, "{name} at w=0");
        assert_eq!(re.reach_limited, expect_limited, "{name} at w=1e-6");
        let tip_jump = r0
            .reachable_socket
            .translation
            .distance(re.reachable_socket.translation);
        let ang_jump = (r0.angle_error_rad - re.angle_error_rad).abs();
        assert!(
            tip_jump < 2e-5 && ang_jump < 1e-5,
            "{name} snapped at 0 -> 1e-6: tip_jump={tip_jump}, ang_jump={ang_jump}"
        );

        // Dense monotonic sweep across [0, 1] has bounded per-step motion and constant reach_limited.
        let mut prev_tip = r0.reachable_socket.translation;
        let mut prev_ang = r0.angle_error_rad;
        for step in 1..=20 {
            let w = step as f32 / 20.0;
            let mut cw = base_cfg;
            cw.pos_weight = w;
            let (mut lw, mut mw) = (base_l.clone(), base_m.clone());
            let rw = solve_two_bone_socket_pivot_ik(&s, &mut lw, &mut mw, end, &cw).unwrap();
            check(&s, &lw, &mw, end, &cw, &rw);
            assert_eq!(rw.reach_limited, expect_limited, "{name} flipped at w={w}");
            let dt = rw.reachable_socket.translation.distance(prev_tip);
            let da = (rw.angle_error_rad - prev_ang).abs();
            assert!(
                dt < 0.20 && da < 0.25,
                "{name} discontinuous at w={w}: dt={dt}, da={da}"
            );
            prev_tip = rw.reachable_socket.translation;
            prev_ang = rw.angle_error_rad;
            if step == 20 {
                assert!(
                    rw.position_error <= max_full_err,
                    "{name} full error {} > {max_full_err}",
                    rw.position_error
                );
            }
        }

        // 0.999999 -> 1.0 continuity.
        let mut c99 = base_cfg;
        c99.pos_weight = 0.999999;
        let (mut l99, mut m99) = (base_l.clone(), base_m.clone());
        let r99 = solve_two_bone_socket_pivot_ik(&s, &mut l99, &mut m99, end, &c99).unwrap();
        assert!(
            r99.reachable_socket.translation.distance(prev_tip) < 1e-4,
            "{name} snapped at 0.999999 -> 1.0"
        );
    }

    // 2. 180-degree flip with rot_weight == 0.0 (initial hand rotated ry(PI)) and partial rot_weight.
    let mut l_pi = l.clone();
    l_pi.bones[end].rotation = ry(PI);
    let mut m_pi = ModelPose::default();
    s.eval_model_pose(&l_pi, &mut m_pi);
    let mut cfg_rw0 = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 1.50, ry(PI)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 0.0,
        rot_weight: 0.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let (mut la, mut ma) = (l_pi.clone(), m_pi.clone());
    let ra = solve_two_bone_socket_pivot_ik(&s, &mut la, &mut ma, end, &cfg_rw0).unwrap();
    cfg_rw0.pos_weight = 1e-6;
    let (mut lb, mut mb) = (l_pi.clone(), m_pi.clone());
    let rb = solve_two_bone_socket_pivot_ik(&s, &mut lb, &mut mb, end, &cfg_rw0).unwrap();
    assert!(
        ra.reachable_socket
            .translation
            .distance(rb.reachable_socket.translation)
            < 2e-5,
        "rot_weight=0 180-deg flip snapped at 0 -> 1e-6"
    );

    // 3. rot_weight = 0.0 and 0.5 with pos_weight = 1.0 still reach exact contact.
    for rw in [0.0_f32, 0.5] {
        let cfg_r = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
            target_model: Trs::from_tr(shoulder + Vec3::Z * 0.90, ry(0.90)),
            pole_model: shoulder + Vec3::NEG_Y,
            pos_weight: 1.0,
            rot_weight: rw,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let (mut lr, mut mr) = (l.clone(), m.clone());
        let rr = solve_two_bone_socket_pivot_ik(&s, &mut lr, &mut mr, end, &cfg_r).unwrap();
        check(&s, &lr, &mr, end, &cfg_r, &rr);
        assert!(
            !rr.reach_limited && rr.position_error < 1e-4,
            "rw={rw}: {rr:?}"
        );
    }
}

#[test]
fn pivot_ik_twist_limit_never_regresses_fixed_socket_ik_and_handles_coupled_axes() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;

    // 1. Swing-coupled twist axis (forearm -Y axis, same as rig helper `twist()`) + partial weight sweep.
    let cfg_coupled = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 0.90, ry(1.2)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: Some(twist()),
    };
    let (mut lc, mut mc) = (l.clone(), m.clone());
    let rc = solve_two_bone_socket_pivot_ik(&s, &mut lc, &mut mc, end, &cfg_coupled).unwrap();
    check(&s, &lc, &mc, end, &cfg_coupled, &rc);
    let q_rel = lc.bones[end].rotation;
    let turn = 2. * dmath::atan2(-q_rel.y, q_rel.w);
    assert!(
        (turn - twist().preferred_angle_rad).abs() <= twist().max_angle_rad + 1e-4,
        "coupled -Y twist exceeded bound: {turn}"
    );
    assert!(!rc.reach_limited && rc.position_error < 1e-4, "{rc:?}");

    // 2. Deterministic 2,000-sample randomized stress test with arbitrary WristTwistLimit axes,
    //    oblique offsets, and max_stretch in [1.0, 1.35]: pivot IK must never regress reach_limited
    //    from false -> true, position_error by > 1.5e-4 m, or orientation on reachable contact ties,
    //    and `reach_limited` must stay invariant across `pos_weight` in [0.0, 1e-6, 0.25, 0.5, 1.0].
    let mut state: u64 = 0x5EED_0211_CAFE_BEEF;
    let next_f32 = |st: &mut u64| -> f32 {
        *st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (*st >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32)
    };
    let next_signed = |st: &mut u64, scale: f32| (next_f32(st) * 2.0 - 1.0) * scale;

    let mut twist_bound_count = 0usize;
    let mut fallback_saved_count = 0usize;
    let mut sweep_checked = 0usize;
    for sample in 0..2000 {
        let off = Vec3::new(
            next_signed(&mut state, 0.8),
            next_signed(&mut state, 0.8),
            next_signed(&mut state, 0.8),
        );
        if off.length() < 0.05 {
            continue;
        }
        let goal_pos = shoulder
            + Vec3::new(
                next_signed(&mut state, 1.0),
                next_signed(&mut state, 1.0),
                next_signed(&mut state, 1.0),
            );
        let goal_rot = normalize4(quat_mul(
            quat_mul(
                ry(next_signed(&mut state, PI)),
                rx(next_signed(&mut state, PI)),
            ),
            rz(next_signed(&mut state, PI)),
        ));
        let sock_rot = normalize4(quat_mul(
            rx(next_signed(&mut state, PI)),
            rz(next_signed(&mut state, PI)),
        ));
        let axis = Vec3::new(
            next_signed(&mut state, 1.0),
            next_signed(&mut state, 1.0),
            next_signed(&mut state, 1.0),
        );
        if axis.length() < 0.1 {
            continue;
        }
        let lim = WristTwistLimit {
            axis_local: axis.normalize(),
            max_angle_rad: 0.15 + next_f32(&mut state) * 1.4,
            preferred_angle_rad: next_signed(&mut state, PI),
        };
        let rot_w = match sample % 4 {
            0 => 0.0,
            1 => 0.5,
            _ => 1.0,
        };
        let cfg = SocketIkTarget {
            socket_local: Trs::from_tr(off, sock_rot).canonicalized(),
            target_model: Trs::from_tr(goal_pos, goal_rot).canonicalized(),
            pole_model: shoulder
                + Vec3::new(
                    next_signed(&mut state, 1.0),
                    -0.5 + next_signed(&mut state, 0.5),
                    next_signed(&mut state, 1.0),
                ),
            pos_weight: 1.0,
            rot_weight: rot_w,
            max_stretch: 1.0 + next_f32(&mut state) * 0.35,
            twist_limit: Some(lim),
        };
        let (mut lf, mut mf) = (l.clone(), m.clone());
        let rf = solve_two_bone_socket_ik(&s, &mut lf, &mut mf, end, &cfg).unwrap();
        let (mut lp, mut mp) = (l.clone(), m.clone());
        let rp = solve_two_bone_socket_pivot_ik(&s, &mut lp, &mut mp, end, &cfg).unwrap();
        let mut cfg_norm = cfg;
        cfg_norm.socket_local =
            Trs::from_tr(off, normalize4(cfg.socket_local.rotation)).canonicalized();
        check(&s, &lp, &mp, end, &cfg_norm, &rp);
        if rp.twist_limited {
            twist_bound_count += 1;
        }
        if !rf.reach_limited {
            assert!(
                !rp.reach_limited,
                "sample {sample} regressed reach_limited: fixed={rf:?}, pivot={rp:?}"
            );
        }
        assert!(
            rp.position_error <= rf.position_error + 1.5e-4,
            "sample {sample} regressed position_error: fixed={rf:?}, pivot={rp:?}"
        );
        if (rp.twist_limited || rot_w == 1.0)
            && !rf.reach_limited
            && !rp.reach_limited
            && rf.position_error < 1e-4
            && rp.position_error < 1e-4
        {
            assert!(
                rp.angle_error_rad <= rf.angle_error_rad + 1.5e-3,
                "sample {sample} regressed angle on contact tie: fixed={rf:?}, pivot={rp:?}"
            );
        }
        let is_fallback_saved = rf.twist_limited
            && !rf.reach_limited
            && (rf.position_error - rp.position_error).abs() < 1e-6;
        if is_fallback_saved {
            fallback_saved_count += 1;
        }
        if sample < 160 || is_fallback_saved {
            // Only enforce pivot reach_limited invariance across pos_weight when the preferred
            // wrist actually lay outside [lo, hi] (otherwise pivot delegates bit-identically to
            // solve_two_bone_socket_ik).
            let wrist = m.bones[end];
            let a = (m.bones[end - 1].translation - shoulder).length();
            let b = (wrist.translation - m.bones[end - 1].translation).length();
            let lo = (a - b).abs() + 1e-4;
            let hi = dmath::max(lo, (a + b) * cfg.max_stretch - 1e-4);
            let wanted = normalize4(quat_mul(
                cfg.target_model.rotation,
                cfg_norm.socket_local.rotation.conjugate(),
            ));
            let rot_pref = slerp(wrist.rotation, wanted, cfg.rot_weight);
            let dist_pref = ((cfg.target_model.translation - shoulder)
                - quat_rotate_vec3(rot_pref, off))
            .length();
            let pivoted_path = dist_pref < lo - 1e-5 || dist_pref > hi + 1e-5;
            if pivoted_path {
                let mut r0_pos = Vec3::ZERO;
                for &w in &[0.0_f32, 1e-6, 0.001, 0.25, 0.5, 0.999999, 1.0] {
                    let mut cw = cfg;
                    cw.pos_weight = w;
                    let (mut lw, mut mw) = (l.clone(), m.clone());
                    let rw =
                        solve_two_bone_socket_pivot_ik(&s, &mut lw, &mut mw, end, &cw).unwrap();
                    assert_eq!(
                        rw.reach_limited, rp.reach_limited,
                        "sample {sample} flipped reach_limited at w={w} (rot_w={rot_w})"
                    );
                    if w == 0.0 {
                        r0_pos = rw.reachable_socket.translation;
                    } else if w == 1e-6 && rot_w > 0.0 {
                        assert!(
                            r0_pos.distance(rw.reachable_socket.translation) < 1e-4,
                            "sample {sample} snapped at 0 -> 1e-6"
                        );
                    }
                }
                sweep_checked += 1;
            }
        }
    }
    assert!(twist_bound_count > 100 && fallback_saved_count > 10 && sweep_checked > 100);
}

#[test]
fn pivot_ik_boundary_smoothness_collinear_fallbacks_and_extreme_geometry() {
    let (s, l, m) = rig();
    let end = s.bone_index("hand_r").unwrap();
    let shoulder = m.bones[end - 2].translation;

    // 1. Near-collinear crossing of outer reach boundary `dist_pref == hi` must not jump by ~1 mm.
    let mut prev_wrist: Option<Vec3> = None;
    for step in 0..=20 {
        let ang = 0.0040 + (step as f32) * 0.0001;
        let cfg = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
            target_model: Trs::from_tr(shoulder + Vec3::Z * 1.25988, ry(ang)),
            pole_model: shoulder + Vec3::NEG_Y,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let (mut lp, mut mp) = (l.clone(), m.clone());
        let r = solve_two_bone_socket_pivot_ik(&s, &mut lp, &mut mp, end, &cfg).unwrap();
        assert!(
            !r.reach_limited && r.position_error < 1e-4,
            "step {step}: {r:?}"
        );
        if let Some(prev) = prev_wrist {
            assert!(
                mp.bones[end].translation.distance(prev) < 2e-4,
                "boundary jump at step {step}"
            );
        }
        prev_wrist = Some(mp.bones[end].translation);
    }

    // 2. Parallel collinear preferred shaft (`u_pref == +axis`) in inner dead-zone exercising
    //    `pole_model`, `mid_pos - shoulder`, and `+X` fallback planes (`axis == +Y` skips `mid_v` & `+Y`).
    for (axis_dir, pole_dir, pref_rot) in [
        (Vec3::Z, Vec3::NEG_Y, Quat::IDENTITY),
        (Vec3::Z, Vec3::Z, Quat::IDENTITY),
        (Vec3::Y, Vec3::Y, rx(-PI * 0.5)),
        (Vec3::X, Vec3::X, ry(PI * 0.5)),
    ] {
        let cfg = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
            target_model: Trs::from_tr(shoulder + axis_dir * 0.71, pref_rot),
            pole_model: shoulder + pole_dir,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let (mut lp, mut mp) = (l.clone(), m.clone());
        let r = solve_two_bone_socket_pivot_ik(&s, &mut lp, &mut mp, end, &cfg).unwrap();
        check(&s, &lp, &mp, end, &cfg, &r);
        assert!(!r.reach_limited && r.position_error < 1e-4);
    }

    // 3. Oblique tool preserves axial roll about the rotated shaft (zero twist around shaft).
    let socket_local = Trs::from_tr(Vec3::new(0.25, -0.35, 0.55), quat_mul(rx(0.4), rz(-0.3)));
    let pref_rot = quat_mul(ry(1.1), rx(-0.5));
    let cfg_ob = SocketIkTarget {
        socket_local,
        target_model: Trs::from_tr(shoulder + Vec3::new(0.30, -0.15, 0.85), pref_rot),
        pole_model: shoulder + Vec3::new(-0.3, -1.0, 0.0),
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let (mut lo_p, mut mo_p) = (l.clone(), m.clone());
    let ro = solve_two_bone_socket_pivot_ik(&s, &mut lo_p, &mut mo_p, end, &cfg_ob).unwrap();
    let dq = quat_mul(ro.reachable_socket.rotation, pref_rot.conjugate());
    let u_pref = quat_rotate_vec3(
        quat_mul(pref_rot, socket_local.rotation.conjugate()),
        socket_local.translation,
    )
    .normalize();
    let dq_axis = Vec3::new(dq.x, dq.y, dq.z).normalize();
    assert!(dq_axis.dot(u_pref).abs() < 1e-4);

    // 4. Degenerate shell (`a == b == 1e-4` => `lo == hi == 1e-4`) and straight-Z arm hitting the
    //    `+Y` fallback plane (`pole_model` & `mid_pos` both collinear with `+Z`).
    let tiny = Skeleton::new(
        "tiny",
        vec![
            scrim_anim::Bone {
                name: "root".into(),
                parent: None,
                bind_local: Trs::IDENTITY,
            },
            scrim_anim::Bone {
                name: "mid".into(),
                parent: Some(0),
                bind_local: Trs::from_translation(Vec3::Z * 1e-4),
            },
            scrim_anim::Bone {
                name: "end".into(),
                parent: Some(1),
                bind_local: Trs::from_translation(Vec3::Z * 1e-4),
            },
        ],
    )
    .unwrap();
    for (target_z, pref_rot, pole) in [
        (0.01005_f32, ry(0.8), Vec3::NEG_Y),
        (0.01005_f32, Quat::IDENTITY, Vec3::Z),
    ] {
        let mut lt = tiny.bind_local_pose();
        let mut mt = ModelPose::default();
        tiny.eval_model_pose(&lt, &mut mt);
        let cfg_tiny = SocketIkTarget {
            socket_local: Trs::from_tr(Vec3::Z * 0.01, Quat::IDENTITY),
            target_model: Trs::from_tr(Vec3::Z * target_z, pref_rot),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let rt = solve_two_bone_socket_pivot_ik(&tiny, &mut lt, &mut mt, 2, &cfg_tiny).unwrap();
        assert!(!rt.reach_limited && rt.position_error < 1e-4 && rt.angle_error_rad.is_finite());
    }

    // Large translation near MAX_ANIM_COORD (`50_000.0`) & tiny wrist scale (`MIN_POSE_SCALE = 1e-6`).
    let mut l_far = l.clone();
    l_far.bones[0].translation = Vec3::new(50_000.0, 0.0, 0.0);
    let mut m_far = ModelPose::default();
    s.eval_model_pose(&l_far, &mut m_far);
    let far_shoulder = m_far.bones[end - 2].translation;
    let cfg_far = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(far_shoulder + Vec3::Z * 0.90, ry(0.90)),
        pole_model: far_shoulder + Vec3::NEG_Y,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let r_far = solve_two_bone_socket_pivot_ik(&s, &mut l_far, &mut m_far, end, &cfg_far).unwrap();
    assert!(
        !r_far.reach_limited && r_far.position_error < 1e-2 && r_far.angle_error_rad.is_finite()
    );

    let mut l_min = l.clone();
    l_min.bones[end].scale = Vec3::splat(scrim_anim::MIN_POSE_SCALE);
    let mut m_min = ModelPose::default();
    s.eval_model_pose(&l_min, &mut m_min);
    let cfg_min = SocketIkTarget {
        socket_local: Trs::from_tr(Vec3::Z * 0.70, Quat::IDENTITY),
        target_model: Trs::from_tr(shoulder + Vec3::Z * 0.40, ry(0.90)),
        pole_model: shoulder + Vec3::NEG_Y,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let (mut lf_min, mut mf_min) = (l_min.clone(), m_min.clone());
    let rf_min = solve_two_bone_socket_ik(&s, &mut lf_min, &mut mf_min, end, &cfg_min).unwrap();
    let rp_min = solve_two_bone_socket_pivot_ik(&s, &mut l_min, &mut m_min, end, &cfg_min).unwrap();
    equal_bytes(&lf_min.bones, &l_min.bones);
    assert_eq!(rf_min, rp_min);
}
