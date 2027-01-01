//! Compiled recipe and comprehensive regression suite for [`solve_two_bone_socket_swing_ik`]
//! (Issue #322: bounding end-link swing while solving a reachable two-bone socket).
#![forbid(unsafe_code)]

use core::f32::consts::{FRAC_PI_2, PI};
use scrim_anim::{
    Bone, EndSwingLimit, LocalPose, ModelPose, Skeleton, SocketIkTarget, SocketSwingIkResult, Trs,
    WristTwistLimit, solve_two_bone_socket_ik, solve_two_bone_socket_pivot_ik,
    solve_two_bone_socket_swing_ik,
};
use scrim_math::{
    dmath,
    glam::{Quat, Vec3},
    spatial::{
        angle_to, normalize4, quat_from_rotation_x as rx, quat_from_rotation_y as ry,
        quat_from_rotation_z as rz, quat_mul, quat_rotate_vec3, wrap,
    },
};

fn issue_322_arm() -> Skeleton {
    Skeleton::new(
        "arm",
        vec![
            Bone::new("a", None, Trs::IDENTITY),
            Bone::new("b", Some(0), Trs::from_translation(-Vec3::Y * 0.30)),
            Bone::new("c", Some(1), Trs::from_translation(-Vec3::Y * 0.25)),
        ],
    )
    .unwrap()
}

fn equal_pose_bits(a: &[Trs], b: &[Trs]) {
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
        assert_eq!(bits(x), bits(y), "bone {i} bit mismatch");
    }
}

fn twist_angle_around(local_rot: Quat, axis: Vec3) -> f32 {
    let k = axis.normalize();
    let v = Vec3::new(local_rot.x, local_rot.y, local_rot.z);
    let axial = v.dot(k);
    2.0 * dmath::atan2(axial, local_rot.w)
}

fn quat_geodesic_angle(a: Quat, b: Quat) -> f32 {
    let d = quat_mul(a.conjugate(), b);
    let v = Vec3::new(d.x, d.y, d.z);
    2.0 * dmath::atan2(v.length(), d.w.abs())
}

fn check_invariants(
    s: &Skeleton,
    l: &LocalPose,
    m: &ModelPose,
    end: usize,
    t: &SocketIkTarget,
    sw: EndSwingLimit,
    r: &SocketSwingIkResult,
) {
    let mut fk = ModelPose::default();
    s.eval_model_pose(l, &mut fk);
    equal_pose_bits(&fk.bones, &m.bones);

    let sock_v = Trs::from_tr(
        t.socket_local.translation,
        normalize4(t.socket_local.rotation),
    )
    .canonicalized();
    let mut actual = Trs::compose(m.bones[end], sock_v).canonicalized();
    actual.scale = Vec3::ONE;
    assert_eq!(r.socket.reachable_socket, actual);
    assert!(
        (r.socket.position_error - (actual.translation - t.target_model.translation).length())
            .abs()
            < 1e-5
    );
    let expected_ang = quat_geodesic_angle(actual.rotation, t.target_model.rotation);
    assert!(
        (r.socket.angle_error_rad - expected_ang).abs() < 1e-4,
        "reported angle_error {} != measured {expected_ang}",
        r.socket.angle_error_rad
    );
    assert!(r.socket.angle_error_rad.is_finite() && (0.0..=PI).contains(&r.socket.angle_error_rad));
    assert!(r.socket.stretch_error.is_finite() && r.socket.stretch_error >= 0.0);
    assert!(r.swing_angle_rad.is_finite() && (0.0..=PI).contains(&r.swing_angle_rad));
    for (label, val) in [
        ("position_error", r.socket.position_error),
        ("angle_error_rad", r.socket.angle_error_rad),
        ("stretch_error", r.socket.stretch_error),
        ("swing_angle_rad", r.swing_angle_rad),
    ] {
        assert_ne!(
            val.to_bits(),
            (-0.0_f32).to_bits(),
            "{label} must canonicalize -0.0 to +0.0"
        );
    }

    let mid = usize::from(s.bones()[end].parent.unwrap());
    let fore = m.bones[end].translation - m.bones[mid].translation;
    let hand = quat_rotate_vec3(m.bones[end].rotation, sw.axis_local.normalize());
    let measured = angle_to(fore, hand);
    assert!(
        (r.swing_angle_rad - measured).abs() < 1e-4,
        "reported swing {} != measured {measured}",
        r.swing_angle_rad
    );
}

#[test]
fn issue_322_repro_bounds_end_swing_preserves_contact_twist_and_feasible_poses() {
    let arm = issue_322_arm();
    let point = Vec3::new(0.0, 0.125, -0.175);
    let pole = Vec3::new(0.0, -0.30, -0.20);
    let twist = WristTwistLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.05,
        preferred_angle_rad: 0.0,
    };
    let swing = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.35,
    };

    // Confirm the exact baseline #322 pathology on both fixed and pivot solvers (~153.96 deg).
    for use_pivot in [false, true] {
        for with_twist in [false, true] {
            let mut l = arm.bind_local_pose();
            let mut m = ModelPose::default();
            arm.eval_model_pose(&l, &mut m);
            let target = SocketIkTarget {
                socket_local: Trs::from_translation(-Vec3::Y * 0.10),
                target_model: Trs::from_tr(point, rx(FRAC_PI_2)),
                pole_model: pole,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: with_twist.then_some(twist),
            };
            let r = if use_pivot {
                solve_two_bone_socket_pivot_ik(&arm, &mut l, &mut m, 2, &target).unwrap()
            } else {
                solve_two_bone_socket_ik(&arm, &mut l, &mut m, 2, &target).unwrap()
            };
            let fore = m.bones[2].translation - m.bones[1].translation;
            let hand = quat_rotate_vec3(m.bones[2].rotation, -Vec3::Y);
            let bend_deg = angle_to(fore, hand).to_degrees();
            assert!(r.position_error < 1e-6);
            assert!(!r.reach_limited && !r.twist_limited);
            assert!((bend_deg - 153.96).abs() < 0.1, "got {bend_deg}");
        }
    }

    // With EndSwingLimit (0.35 rad), both untwisted and ±0.05 rad twist cases solve inside the
    // cone with < 1 µm contact error, zero arm stretch, exact pole plane, and better orientation
    // than a strict 0 rad straight alignment.
    for with_twist in [false, true] {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let target = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 0.10),
            target_model: Trs::from_tr(point, rx(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: with_twist.then_some(twist),
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &target, swing).unwrap();
        check_invariants(&arm, &l, &m, 2, &target, swing, &r);
        assert!(r.socket.position_error < 1e-6, "{r:?}");
        assert!(r.socket.stretch_error < 1e-5, "{r:?}");
        assert!(!r.socket.reach_limited, "{r:?}");
        assert!(!r.socket.twist_limited, "{r:?}");
        assert!(r.swing_limited, "{r:?}");
        assert!(
            r.swing_angle_rad <= swing.max_angle_rad,
            "swing {} exceeded {}",
            r.swing_angle_rad,
            swing.max_angle_rad
        );
        // Elbow stays coplanar in the YZ pole plane (`x == 0`) on the authored pole side (`y < 0, z < 0`).
        assert!(
            m.bones[1].translation.x.abs() < 1e-5,
            "elbow drifted out of pole plane: {:?}",
            m.bones[1].translation
        );
        assert!(m.bones[1].translation.y < 0.0 && m.bones[1].translation.z < 0.0);
        // Link lengths rigidly conserved.
        assert!((m.bones[1].translation.distance(m.bones[0].translation) - 0.30).abs() < 1e-5);
        assert!((m.bones[2].translation.distance(m.bones[1].translation) - 0.25).abs() < 1e-5);
        if with_twist {
            let tw = wrap(twist_angle_around(l.bones[2].rotation, -Vec3::Y), -PI, PI).abs();
            assert!(tw <= 0.05 + 1e-4, "twist {tw} exceeded 0.05 rad");
        }

        // Compare against a 0 rad cone: the 0.35 rad cone must achieve strictly lower angle_error.
        let sw0 = EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.0,
        };
        let mut l0 = arm.bind_local_pose();
        let mut m0 = ModelPose::default();
        arm.eval_model_pose(&l0, &mut m0);
        let r0 = solve_two_bone_socket_swing_ik(&arm, &mut l0, &mut m0, 2, &target, sw0).unwrap();
        check_invariants(&arm, &l0, &m0, 2, &target, sw0, &r0);
        assert!(r0.socket.position_error < 1e-6);
        assert!(!r0.socket.reach_limited && r0.swing_limited);
        assert!(r0.swing_angle_rad < 1e-4);
        assert!(
            r.socket.angle_error_rad + 0.20 < r0.socket.angle_error_rad,
            "0.35 rad cone ({}) should stay noticeably closer to goal than 0 rad cone ({})",
            r.socket.angle_error_rad,
            r0.socket.angle_error_rad
        );
    }

    // Row 3 (angle = 3.21 rad): already feasible (~0.10 deg <= 0.35 rad) -> bit-identical to
    // solve_two_bone_socket_ik with swing_limited == false.
    let target_ok = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(point, rx(3.21)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: Some(twist),
    };
    let mut l_ref = arm.bind_local_pose();
    let mut m_ref = ModelPose::default();
    arm.eval_model_pose(&l_ref, &mut m_ref);
    let r_ref = solve_two_bone_socket_ik(&arm, &mut l_ref, &mut m_ref, 2, &target_ok).unwrap();

    let mut l_sw = arm.bind_local_pose();
    let mut m_sw = ModelPose::default();
    arm.eval_model_pose(&l_sw, &mut m_sw);
    let r_sw =
        solve_two_bone_socket_swing_ik(&arm, &mut l_sw, &mut m_sw, 2, &target_ok, swing).unwrap();
    check_invariants(&arm, &l_sw, &m_sw, 2, &target_ok, swing, &r_sw);
    assert!(!r_sw.swing_limited);
    assert!(r_sw.swing_angle_rad < 0.01);
    assert_eq!(r_sw.socket, r_ref);
    equal_pose_bits(&l_sw.bones, &l_ref.bones);
    equal_pose_bits(&m_sw.bones, &m_ref.bones);

    // Swing-feasible UNREACHABLE pose (`base_swing <= max_angle_rad && base_res.reach_limited`):
    // must still stay bit-identical to solve_two_bone_socket_ik with swing_limited == false.
    let target_unreach_ok = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.80, 0.0), Quat::IDENTITY),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut lu_ref = arm.bind_local_pose();
    let mut mu_ref = ModelPose::default();
    arm.eval_model_pose(&lu_ref, &mut mu_ref);
    let ru_ref =
        solve_two_bone_socket_ik(&arm, &mut lu_ref, &mut mu_ref, 2, &target_unreach_ok).unwrap();
    assert!(ru_ref.reach_limited);

    let mut lu_sw = arm.bind_local_pose();
    let mut mu_sw = ModelPose::default();
    arm.eval_model_pose(&lu_sw, &mut mu_sw);
    let ru_sw =
        solve_two_bone_socket_swing_ik(&arm, &mut lu_sw, &mut mu_sw, 2, &target_unreach_ok, swing)
            .unwrap();
    check_invariants(&arm, &lu_sw, &mu_sw, 2, &target_unreach_ok, swing, &ru_sw);
    assert!(!ru_sw.swing_limited);
    assert!(ru_sw.socket.reach_limited);
    assert!(ru_sw.swing_angle_rad <= swing.max_angle_rad);
    assert_eq!(ru_sw.socket, ru_ref);
    equal_pose_bits(&lu_sw.bones, &lu_ref.bones);
    equal_pose_bits(&mu_sw.bones, &mu_ref.bones);
}

#[test]
fn swing_and_twist_coexist_for_collinear_noncollinear_and_incompatible_axes() {
    let arm = issue_322_arm();
    let point = Vec3::new(0.0, 0.125, -0.175);
    let pole = Vec3::new(0.0, -0.30, -0.20);

    // 1. Collinear axis (-Y) with BOTH large swing AND large twist (1.4 rad vs ±0.20 rad).
    let twist = WristTwistLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.20,
        preferred_angle_rad: 0.05,
    };
    let swing = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.35,
    };
    let target = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(point, normalize4(quat_mul(rx(FRAC_PI_2), ry(1.4)))),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: Some(twist),
    };
    let mut l = arm.bind_local_pose();
    let mut m = ModelPose::default();
    arm.eval_model_pose(&l, &mut m);
    let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &target, swing).unwrap();
    check_invariants(&arm, &l, &m, 2, &target, swing, &r);
    assert!(r.socket.position_error < 1e-5, "{r:?}");
    assert!(r.socket.stretch_error < 1e-5, "{r:?}");
    assert!(!r.socket.reach_limited, "{r:?}");
    assert!(r.socket.twist_limited, "{r:?}");
    assert!(r.swing_limited, "{r:?}");
    assert!(r.swing_angle_rad <= 0.35, "{r:?}");
    let tw_err = wrap(
        twist_angle_around(l.bones[2].rotation, -Vec3::Y) - twist.preferred_angle_rad,
        -PI,
        PI,
    )
    .abs();
    assert!(tw_err <= 0.20 + 1e-4, "twist error {tw_err}");

    // 2. Non-collinear compatible axes: twist around +Z (±0.10 rad, genuinely binding inside the
    //    0.40 rad -Y swing cone), exercising alternating closed-set projection.
    let target_nc = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(point, normalize4(quat_mul(rx(FRAC_PI_2), rz(0.8)))),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: Some(WristTwistLimit {
            axis_local: Vec3::Z,
            max_angle_rad: 0.10,
            preferred_angle_rad: 0.0,
        }),
    };
    let sw_nc = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.40,
    };
    let mut l_nc = arm.bind_local_pose();
    let mut m_nc = ModelPose::default();
    arm.eval_model_pose(&l_nc, &mut m_nc);
    let r_nc =
        solve_two_bone_socket_swing_ik(&arm, &mut l_nc, &mut m_nc, 2, &target_nc, sw_nc).unwrap();
    check_invariants(&arm, &l_nc, &m_nc, 2, &target_nc, sw_nc, &r_nc);
    assert!(r_nc.socket.position_error < 1e-5, "{r_nc:?}");
    assert!(r_nc.socket.stretch_error < 1e-5, "{r_nc:?}");
    assert!(!r_nc.socket.reach_limited, "{r_nc:?}");
    assert!(r_nc.socket.twist_limited, "{r_nc:?}");
    assert!(r_nc.swing_limited, "{r_nc:?}");
    assert!(r_nc.swing_angle_rad <= 0.40, "{r_nc:?}");
    let tw_z = wrap(twist_angle_around(l_nc.bones[2].rotation, Vec3::Z), -PI, PI).abs();
    assert!(tw_z <= 0.10 + 1e-4, "Z twist {tw_z}");

    // 3. Tightly coupled non-collinear bounds: f_mid = -Y, swing asks -Y -> -Y (0 rad), while
    //    twist pins +Z rotation at 1.5 rad (±0). Outside `limit_twist`'s `r <= 1e-6` cutoff,
    //    rotations near `ry(π)` can approach arbitrarily small swing while keeping exact +Z twist
    //    1.5 rad; alternating projection preserves hard twist in all cases (converging close on
    //    general seeds, and settling on the exact `rz(1.5)` 2-cycle on bind pose with swing ~1.5).
    let target_inc = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(point, rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: Some(WristTwistLimit {
            axis_local: Vec3::Z,
            max_angle_rad: 0.0,
            preferred_angle_rad: 1.5,
        }),
    };
    let sw_inc = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.0,
    };
    let mut l_inc = arm.bind_local_pose();
    let mut m_inc = ModelPose::default();
    arm.eval_model_pose(&l_inc, &mut m_inc);
    let r_inc =
        solve_two_bone_socket_swing_ik(&arm, &mut l_inc, &mut m_inc, 2, &target_inc, sw_inc)
            .unwrap();
    check_invariants(&arm, &l_inc, &m_inc, 2, &target_inc, sw_inc, &r_inc);
    assert!(r_inc.swing_limited);
    assert!(r_inc.socket.twist_limited);
    assert!(r_inc.socket.position_error < 1e-5, "{r_inc:?}");
    assert!(
        r_inc.swing_angle_rad > 0.005,
        "conflicting non-collinear bounds must report positive residual swing, got {}",
        r_inc.swing_angle_rad
    );
    let tw_inc = wrap(
        twist_angle_around(l_inc.bones[2].rotation, Vec3::Z) - 1.5,
        -PI,
        PI,
    )
    .abs();
    assert!(tw_inc < 1e-3, "hard twist must still hold: {tw_inc}");

    // Exact 2-cycle (`rz(1.5) <-> Identity`) on bind pose (`pos_weight = 0.0, rot_weight = 1.0`):
    // hard twist strictly dominates, leaving `swing_angle_rad ≈ 1.5 rad > 1.4`.
    let target_inc_2cycle = SocketIkTarget {
        target_model: Trs::from_tr(point, rz(1.5)),
        pos_weight: 0.0,
        ..target_inc
    };
    let mut l_2c = arm.bind_local_pose();
    let mut m_2c = ModelPose::default();
    arm.eval_model_pose(&l_2c, &mut m_2c);
    let r_2c =
        solve_two_bone_socket_swing_ik(&arm, &mut l_2c, &mut m_2c, 2, &target_inc_2cycle, sw_inc)
            .unwrap();
    check_invariants(&arm, &l_2c, &m_2c, 2, &target_inc_2cycle, sw_inc, &r_2c);
    assert!(r_2c.swing_limited && r_2c.socket.twist_limited);
    assert!(
        r_2c.swing_angle_rad > 1.4,
        "2-cycle hard-twist priority should leave swing ~1.5 rad, got {}",
        r_2c.swing_angle_rad
    );
    let tw_2c = wrap(
        twist_angle_around(l_2c.bones[2].rotation, Vec3::Z) - 1.5,
        -PI,
        PI,
    )
    .abs();
    assert!(
        tw_2c < 1e-3,
        "hard twist must still hold on 2-cycle: {tw_2c}"
    );
}

#[test]
fn outer_reach_bisection_inner_reach_wide_cones_narrow_azimuths_and_cancelling_stretch() {
    let arm = issue_322_arm();
    let pole = Vec3::new(0.0, -0.30, -0.20);

    // 1. Outer reach bisection: a=0.30, b=0.25, o=0.10 -> straight max=0.65, 0.50 rad cone max=0.6411.
    //    Target at dist=0.648 is reachable inside (0, 0.50) but NOT at the 0.50 rad boundary.
    let target_outer = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.648, 0.0), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let sw_outer = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.50,
    };
    let mut l_o = arm.bind_local_pose();
    let mut m_o = ModelPose::default();
    arm.eval_model_pose(&l_o, &mut m_o);
    let r_o = solve_two_bone_socket_swing_ik(&arm, &mut l_o, &mut m_o, 2, &target_outer, sw_outer)
        .unwrap();
    check_invariants(&arm, &l_o, &m_o, 2, &target_outer, sw_outer, &r_o);
    assert!(r_o.socket.position_error < 1e-5, "{r_o:?}");
    assert!(r_o.socket.stretch_error < 1e-5, "{r_o:?}");
    assert!(!r_o.socket.reach_limited, "{r_o:?}");
    assert!(r_o.swing_limited);
    assert!(
        r_o.swing_angle_rad > 0.05 && r_o.swing_angle_rad <= 0.50,
        "bisection should use available swing inside (0.05, 0.50], got {}",
        r_o.swing_angle_rad
    );

    // 1b. Same outer-reach target WITH `max_stretch = 1.3`: must still bisect to the unstretched
    //     interior boundary rather than stretching rigid bones unnecessarily.
    let mut target_outer_st = target_outer;
    target_outer_st.max_stretch = 1.3;
    let mut l_os = arm.bind_local_pose();
    let mut m_os = ModelPose::default();
    arm.eval_model_pose(&l_os, &mut m_os);
    let r_os =
        solve_two_bone_socket_swing_ik(&arm, &mut l_os, &mut m_os, 2, &target_outer_st, sw_outer)
            .unwrap();
    check_invariants(&arm, &l_os, &m_os, 2, &target_outer_st, sw_outer, &r_os);
    assert!(r_os.socket.position_error < 1e-5, "{r_os:?}");
    assert!(r_os.socket.stretch_error < 1e-5, "{r_os:?}");
    assert!(!r_os.socket.reach_limited, "{r_os:?}");
    assert!(r_os.swing_limited && r_os.swing_angle_rad > 0.05 && r_os.swing_angle_rad <= 0.50);

    // 2. Inner reach: straight link has |a - (b + o)| = |0.30 - 0.35| = 0.05 > 0.045,
    //    whereas bending at 0.50 rad shortens lower+o to 0.3411 (|0.30 - 0.3411| = 0.0411 <= 0.045).
    let target_inner = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.045, 0.0), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut l_i = arm.bind_local_pose();
    let mut m_i = ModelPose::default();
    arm.eval_model_pose(&l_i, &mut m_i);
    let r_i = solve_two_bone_socket_swing_ik(&arm, &mut l_i, &mut m_i, 2, &target_inner, sw_outer)
        .unwrap();
    check_invariants(&arm, &l_i, &m_i, 2, &target_inner, sw_outer, &r_i);
    assert!(r_i.socket.position_error < 1e-5, "{r_i:?}");
    assert!(r_i.socket.stretch_error < 1e-5, "{r_i:?}");
    assert!(!r_i.socket.reach_limited, "{r_i:?}");
    assert!(r_i.swing_limited && r_i.swing_angle_rad <= 0.50);

    // 3. Sideways offset (`+0.10 X`, perpendicular to `axis_local = -Y`) with tight twist limit:
    //    At 0 rad swing, link_len = sqrt(0.25^2 + 0.10^2) = 0.2693 -> max reach 0.5693 < 0.595.
    //    Tilting -Y toward -X tilts +X toward -Y, lengthening link_len up to 0.3054 -> max 0.6054 >= 0.595!
    let target_side = SocketIkTarget {
        socket_local: Trs::from_translation(Vec3::X * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.595, 0.0), rz(-FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: Some(WristTwistLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.05,
            preferred_angle_rad: 0.0,
        }),
    };
    let sw_side = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.45,
    };
    let mut l_s = arm.bind_local_pose();
    let mut m_s = ModelPose::default();
    arm.eval_model_pose(&l_s, &mut m_s);
    let r_s =
        solve_two_bone_socket_swing_ik(&arm, &mut l_s, &mut m_s, 2, &target_side, sw_side).unwrap();
    check_invariants(&arm, &l_s, &m_s, 2, &target_side, sw_side, &r_s);
    assert!(r_s.socket.position_error < 1e-5, "{r_s:?}");
    assert!(r_s.socket.stretch_error < 1e-5, "{r_s:?}");
    assert!(!r_s.socket.reach_limited, "{r_s:?}");
    assert!(r_s.swing_limited && r_s.swing_angle_rad <= 0.45);
    let tw_s = wrap(twist_angle_around(l_s.bones[2].rotation, -Vec3::Y), -PI, PI).abs();
    assert!(tw_s <= 0.05 + 1e-4, "sideways twist {tw_s} exceeded 0.05");

    // 4. Wide cone (`max_angle_rad = 2.5 > π/2`) where neither `swing = 0` (`max = 0.5693`) nor
    //    ANY point on the `swing = 2.5` cone boundary (`max <= 0.6200`) reaches `0.645`, while
    //    interior orientations near `swing = π/2` reach up to `0.650`.
    let target_wide = SocketIkTarget {
        socket_local: Trs::from_translation(Vec3::X * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.645, 0.0), rz(-3.0)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let sw_wide = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 2.5,
    };
    let mut l_w = arm.bind_local_pose();
    let mut m_w = ModelPose::default();
    arm.eval_model_pose(&l_w, &mut m_w);
    let r_w =
        solve_two_bone_socket_swing_ik(&arm, &mut l_w, &mut m_w, 2, &target_wide, sw_wide).unwrap();
    check_invariants(&arm, &l_w, &m_w, 2, &target_wide, sw_wide, &r_w);
    assert!(r_w.socket.position_error < 1e-5, "{r_w:?}");
    assert!(r_w.socket.stretch_error < 1e-5, "{r_w:?}");
    assert!(!r_w.socket.reach_limited, "{r_w:?}");
    assert!(r_w.swing_limited && r_w.swing_angle_rad <= 2.5);
    assert!(
        r_w.socket.angle_error_rad < 1.25,
        "interior refinement should pull past pi/2 toward rz(-3.0), got err={}",
        r_w.socket.angle_error_rad
    );

    // 4b. Oblique offset (`(0.08, -0.06, 0.0)`, angle α ≈ 0.927 rad from `-Y`) inside a wide 2.5 rad
    //     cone where peak reach occurs strictly at `r = α`, not at `0`, `π/2`, or `2.5`.
    let target_oblique = SocketIkTarget {
        socket_local: Trs::from_translation(Vec3::new(0.08, -0.06, 0.0)),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.648, 0.0), rz(-2.8)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut l_ob = arm.bind_local_pose();
    let mut m_ob = ModelPose::default();
    arm.eval_model_pose(&l_ob, &mut m_ob);
    let r_ob =
        solve_two_bone_socket_swing_ik(&arm, &mut l_ob, &mut m_ob, 2, &target_oblique, sw_wide)
            .unwrap();
    check_invariants(&arm, &l_ob, &m_ob, 2, &target_oblique, sw_wide, &r_ob);
    assert!(r_ob.socket.position_error < 1e-5, "{r_ob:?}");
    assert!(r_ob.socket.stretch_error < 1e-5, "{r_ob:?}");
    assert!(!r_ob.socket.reach_limited, "{r_ob:?}");
    assert!(r_ob.swing_limited && r_ob.swing_angle_rad <= 2.5);
    assert!(
        r_ob.socket.angle_error_rad < 1.75,
        "interior refinement should pull past alpha=0.927 toward rz(-2.8), got err={}",
        r_ob.socket.angle_error_rad
    );

    // 5. Narrow azimuth windows at rotated poles (`22.5°`, `11.25°`, `5.0°` around `-Y`) truly
    //    straddling the `22.5°` (`FRAC_PI_8`) coarse azimuth grid: at `dist = 0.6068` vs feasible
    //    peak `0.60690` (after `1e-4` inset) at `max_angle = 0.45`, the reachable azimuth window
    //    is only `8.56°` wide (`< 22.5°`), forcing 2D coordinate refinement to close the gap.
    for deg in [22.5_f32, 11.25, 5.0] {
        let rot_pole = quat_rotate_vec3(ry(deg.to_radians()), pole);
        let target_narrow = SocketIkTarget {
            socket_local: Trs::from_translation(Vec3::X * 0.10),
            target_model: Trs::from_tr(Vec3::new(0.0, -0.6068, 0.0), rx(FRAC_PI_2)),
            pole_model: rot_pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let mut l_n = arm.bind_local_pose();
        let mut m_n = ModelPose::default();
        arm.eval_model_pose(&l_n, &mut m_n);
        let r_n =
            solve_two_bone_socket_swing_ik(&arm, &mut l_n, &mut m_n, 2, &target_narrow, sw_side)
                .unwrap();
        check_invariants(&arm, &l_n, &m_n, 2, &target_narrow, sw_side, &r_n);
        assert!(r_n.socket.position_error < 1e-5, "deg={deg}: {r_n:?}");
        assert!(r_n.socket.stretch_error < 1e-5, "deg={deg}: {r_n:?}");
        assert!(!r_n.socket.reach_limited, "deg={deg}: {r_n:?}");
        assert!(
            r_n.swing_limited && r_n.swing_angle_rad <= 0.45,
            "deg={deg}: {r_n:?}"
        );
        // Elbow stays coplanar in the rotated pole plane `(target - root) x (rot_pole - root)`.
        let plane_n = Vec3::new(0.0, -0.6068, 0.0).cross(rot_pole).normalize();
        assert!(
            m_n.bones[1].translation.dot(plane_n).abs() < 1e-5,
            "deg={deg}: elbow drifted out of rotated pole plane: {:?}",
            m_n.bones[1].translation
        );
    }

    // 6. Cancelling offset (`+0.25 Y` cancels `lower = -0.25 Y`) WITH `max_stretch = 1.5`:
    //    unstretched composite link is zero, yet stretching un-cancels the link and reaches `0.50 m`.
    let target_cancel_st = SocketIkTarget {
        socket_local: Trs::from_translation(Vec3::Y * 0.25),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.50, 0.0), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.5,
        twist_limit: None,
    };
    let sw_35 = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.35,
    };
    let mut l_cs = arm.bind_local_pose();
    let mut m_cs = ModelPose::default();
    arm.eval_model_pose(&l_cs, &mut m_cs);
    let r_cs =
        solve_two_bone_socket_swing_ik(&arm, &mut l_cs, &mut m_cs, 2, &target_cancel_st, sw_35)
            .unwrap();
    check_invariants(&arm, &l_cs, &m_cs, 2, &target_cancel_st, sw_35, &r_cs);
    assert!(!r_cs.socket.reach_limited, "{r_cs:?}");
    assert!(r_cs.socket.position_error < 1e-5, "{r_cs:?}");
    assert!(r_cs.socket.stretch_error > 0.05, "{r_cs:?}");
    assert!(r_cs.swing_limited && r_cs.swing_angle_rad <= 0.35);
}

#[test]
fn unreachable_stretch_weights_singularities_nonuniform_scale_and_atomic_errors() {
    let arm = issue_322_arm();
    let pole = Vec3::new(0.0, -0.30, -0.20);
    let swing = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.35,
    };

    // 1. Unreachable without stretch vs reachable with max_stretch = 1.3.
    let target_far_rigid = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.75, 0.0), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut l_f = arm.bind_local_pose();
    let mut m_f = ModelPose::default();
    arm.eval_model_pose(&l_f, &mut m_f);
    let r_f = solve_two_bone_socket_swing_ik(&arm, &mut l_f, &mut m_f, 2, &target_far_rigid, swing)
        .unwrap();
    check_invariants(&arm, &l_f, &m_f, 2, &target_far_rigid, swing, &r_f);
    assert!(r_f.socket.reach_limited);
    assert!(r_f.swing_limited && r_f.swing_angle_rad <= 0.35);
    assert!((r_f.socket.position_error - 0.10).abs() < 1e-3, "{r_f:?}");
    assert!(r_f.socket.stretch_error < 1e-5);

    let mut target_far_stretch = target_far_rigid;
    target_far_stretch.max_stretch = 1.3;
    let mut l_st = arm.bind_local_pose();
    let mut m_st = ModelPose::default();
    arm.eval_model_pose(&l_st, &mut m_st);
    let r_st =
        solve_two_bone_socket_swing_ik(&arm, &mut l_st, &mut m_st, 2, &target_far_stretch, swing)
            .unwrap();
    check_invariants(&arm, &l_st, &m_st, 2, &target_far_stretch, swing, &r_st);
    assert!(!r_st.socket.reach_limited, "{r_st:?}");
    assert!(r_st.socket.position_error < 1e-5, "{r_st:?}");
    assert!(r_st.socket.stretch_error > 0.05);
    assert!(r_st.swing_limited && r_st.swing_angle_rad <= 0.35);

    // 2. Non-identity `socket_local.rotation`, `rot_weight` variations (`0.35`, `0.0`),
    //    partial `pos_weight` with `twist_limit` + `max_stretch` + unreachable targets, and
    //    `(0, 0)` no-write with twist-violating & unreachable input.
    let target_rot_sock = SocketIkTarget {
        socket_local: Trs::from_tr(-Vec3::Y * 0.10, normalize4(quat_mul(ry(0.7), rx(0.4)))),
        target_model: Trs::from_tr(Vec3::new(0.0, 0.125, -0.175), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut l_rs = arm.bind_local_pose();
    let mut m_rs = ModelPose::default();
    arm.eval_model_pose(&l_rs, &mut m_rs);
    let r_rs =
        solve_two_bone_socket_swing_ik(&arm, &mut l_rs, &mut m_rs, 2, &target_rot_sock, swing)
            .unwrap();
    check_invariants(&arm, &l_rs, &m_rs, 2, &target_rot_sock, swing, &r_rs);
    assert!(r_rs.socket.position_error < 1e-5, "{r_rs:?}");
    assert!(r_rs.socket.stretch_error < 1e-5, "{r_rs:?}");
    assert!(!r_rs.socket.reach_limited && r_rs.swing_limited && r_rs.swing_angle_rad <= 0.35);

    // Partial `rot_weight = 1.0`, `0.35`, and `0.0` with `pos_weight = 1.0`:
    // input pose tilted along `rz(1.0)` (distinct meridian from goal `rx(pi/2)`, still > 0.35 rad)
    // produces strictly ordered cone-boundary orientations `err(1.0) < err(0.35) < err(0.0)`.
    let mut rw_errs = [0.0_f32; 3];
    for (idx, rw_val) in [1.0_f32, 0.35, 0.0].into_iter().enumerate() {
        let mut l_rw = arm.bind_local_pose();
        l_rw.bones[2].rotation = rz(1.0);
        let mut m_rw = ModelPose::default();
        arm.eval_model_pose(&l_rw, &mut m_rw);
        let t_rw = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 0.10),
            target_model: Trs::from_tr(Vec3::new(0.0, 0.125, -0.175), rx(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: rw_val,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let r_rw =
            solve_two_bone_socket_swing_ik(&arm, &mut l_rw, &mut m_rw, 2, &t_rw, swing).unwrap();
        check_invariants(&arm, &l_rw, &m_rw, 2, &t_rw, swing, &r_rw);
        assert!(r_rw.socket.position_error < 1e-5, "rw={rw_val}: {r_rw:?}");
        assert!(!r_rw.socket.reach_limited, "rw={rw_val}: {r_rw:?}");
        assert!(
            r_rw.swing_limited && r_rw.swing_angle_rad <= 0.35,
            "rw={rw_val}: {r_rw:?}"
        );
        rw_errs[idx] = r_rw.socket.angle_error_rad;
    }
    assert!(
        rw_errs[0] + 0.05 < rw_errs[1] && rw_errs[1] + 0.05 < rw_errs[2],
        "expected strict angle_error ordering err(1.0) < err(0.35) < err(0.0), got {rw_errs:?}"
    );

    // `(0, 0)` no-write with simultaneously swing-violating, twist-violating, and unreachable input.
    let target_00 = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, -0.90, 0.0), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 0.0,
        rot_weight: 0.0,
        max_stretch: 1.0,
        twist_limit: Some(WristTwistLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.05,
            preferred_angle_rad: 0.0,
        }),
    };
    let mut l00 = arm.bind_local_pose();
    l00.bones[2].rotation = normalize4(quat_mul(rx(1.0), ry(0.5)));
    let mut m00 = ModelPose::default();
    arm.eval_model_pose(&l00, &mut m00);
    let l00_before = l00.clone();
    let m00_before = m00.clone();
    let r00 =
        solve_two_bone_socket_swing_ik(&arm, &mut l00, &mut m00, 2, &target_00, swing).unwrap();
    check_invariants(&arm, &l00, &m00, 2, &target_00, swing, &r00);
    equal_pose_bits(&l00.bones, &l00_before.bones);
    equal_pose_bits(&m00.bones, &m00_before.bones);
    assert!(r00.swing_limited);
    assert!(r00.socket.twist_limited);
    assert!(r00.socket.reach_limited);
    assert!((r00.swing_angle_rad - 1.0).abs() < 1e-4);

    // Partial `pos_weight` monotonic sweep on reachable target + `pos_weight = 0.0` supporting-joint invariance.
    let target_w = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, 0.125, -0.175), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 0.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let mut prev_pos_err = f32::INFINITY;
    for w in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        let mut t = target_w;
        t.pos_weight = w;
        let mut lw = arm.bind_local_pose();
        let mut mw = ModelPose::default();
        arm.eval_model_pose(&lw, &mut mw);
        let lw_in = lw.clone();
        let rw = solve_two_bone_socket_swing_ik(&arm, &mut lw, &mut mw, 2, &t, swing).unwrap();
        check_invariants(&arm, &lw, &mw, 2, &t, swing, &rw);
        assert!(rw.swing_limited);
        assert!(rw.swing_angle_rad <= 0.35, "w={w}: {rw:?}");
        assert!(!rw.socket.reach_limited, "w={w}: {rw:?}");
        if w == 0.0 {
            equal_pose_bits(&lw.bones[0..2], &lw_in.bones[0..2]);
        }
        assert!(
            rw.socket.position_error <= prev_pos_err + 1e-4,
            "w={w}: pos_err {} > prev {prev_pos_err}",
            rw.socket.position_error
        );
        prev_pos_err = rw.socket.position_error;
    }

    // Partial `pos_weight` with `twist_limit = Some`, `max_stretch = 1.3`, and unreachable target
    // (`pos_weight = 0.0` & `0.5` must report `reach_limited == true` when full-weight is unreachable,
    // and enforce twist + swing + smooth stretch interpolation when reachable with stretch).
    for (w, far_y, max_st, expect_reach_lim) in [
        (0.0_f32, -0.80_f32, 1.0_f32, true),
        (0.5_f32, -0.80_f32, 1.0_f32, true),
        (0.5_f32, -0.75_f32, 1.3_f32, false),
    ] {
        let tw_lim = WristTwistLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.10,
            preferred_angle_rad: 0.0,
        };
        let t_pw = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 0.10),
            target_model: Trs::from_tr(
                Vec3::new(0.0, far_y, 0.0),
                normalize4(quat_mul(rx(FRAC_PI_2), ry(1.2))),
            ),
            pole_model: pole,
            pos_weight: w,
            rot_weight: 1.0,
            max_stretch: max_st,
            twist_limit: Some(tw_lim),
        };
        let mut l_pw = arm.bind_local_pose();
        let mut m_pw = ModelPose::default();
        arm.eval_model_pose(&l_pw, &mut m_pw);
        let r_pw =
            solve_two_bone_socket_swing_ik(&arm, &mut l_pw, &mut m_pw, 2, &t_pw, swing).unwrap();
        check_invariants(&arm, &l_pw, &m_pw, 2, &t_pw, swing, &r_pw);
        assert_eq!(
            r_pw.socket.reach_limited, expect_reach_lim,
            "w={w}: {r_pw:?}"
        );
        assert!(r_pw.swing_limited && r_pw.swing_angle_rad <= 0.35);
        assert!(r_pw.socket.twist_limited);
        let tw_pw = wrap(
            twist_angle_around(l_pw.bones[2].rotation, -Vec3::Y),
            -PI,
            PI,
        )
        .abs();
        assert!(tw_pw <= 0.10 + 1e-4, "w={w}: twist {tw_pw}");
        if !expect_reach_lim {
            assert!(
                r_pw.socket.stretch_error > 0.02,
                "w={w}: expected partial stretch"
            );
        }
    }

    // 3. Antiparallel 180-deg preferred swing, zero socket offset, cancelling offset (rigid),
    //    max_angle = PI, subnormal axis_local, and tilted non-uniform scale (rigid & stretched).
    for (name, tgt_pos, offset, rot, max_ang) in [
        (
            "antiparallel_180",
            Vec3::new(0.0, -0.45, 0.0),
            -Vec3::Y * 0.10,
            rx(PI),
            0.35,
        ),
        (
            "zero_offset",
            Vec3::new(0.0, 0.125, -0.175),
            Vec3::ZERO,
            rx(FRAC_PI_2),
            0.35,
        ),
        (
            "cancelling_offset",
            Vec3::new(0.0, 0.125, -0.175),
            Vec3::Y * 0.25,
            rx(FRAC_PI_2),
            0.0,
        ),
        (
            "full_pi_cone",
            Vec3::new(0.0, 0.125, -0.175),
            -Vec3::Y * 0.10,
            rx(FRAC_PI_2),
            PI,
        ),
    ] {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(offset),
            target_model: Trs::from_tr(tgt_pos, rot),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let sw_case = EndSwingLimit {
            axis_local: if name == "antiparallel_180" {
                Vec3::new(0.0, -1e-40, 0.0)
            } else {
                -Vec3::Y
            },
            max_angle_rad: max_ang,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw_case).unwrap();
        check_invariants(
            &arm,
            &l,
            &m,
            2,
            &t,
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: max_ang,
            },
            &r,
        );
        if max_ang > 0.0 {
            assert!(r.swing_angle_rad <= max_ang, "{name}: {r:?}");
        } else {
            assert!(r.swing_angle_rad <= 1e-4, "{name}: {r:?}");
        }
        if name == "full_pi_cone" {
            assert!(!r.swing_limited);
        } else if name == "cancelling_offset" {
            assert!(r.swing_limited && r.socket.reach_limited);
        } else {
            assert!(
                r.swing_limited && r.socket.position_error < 1e-5,
                "{name}: {r:?}"
            );
        }
    }

    // Tilted lower bone (`(0.08, -0.24, 0.0)`) under non-uniform `scale_mid = (1.0, 1.2, 0.8)`
    // so non-uniform scale genuinely rotates the incoming forearm vector relative to `local[end].t`,
    // tested both rigidly (`max_stretch = 1.0`) and stretched (`max_stretch = 1.2`).
    let tilted_arm = Skeleton::new(
        "tilted_arm",
        vec![
            Bone::new("a", None, Trs::IDENTITY),
            Bone::new("b", Some(0), Trs::from_translation(-Vec3::Y * 0.30)),
            Bone::new(
                "c",
                Some(1),
                Trs::from_translation(Vec3::new(0.08, -0.24, 0.0)),
            ),
        ],
    )
    .unwrap();
    for (max_st, tgt_pos, expect_stretch) in [
        (1.0_f32, Vec3::new(0.0, 0.125, -0.175), false),
        (1.2_f32, Vec3::new(0.0, -0.76, 0.0), true),
    ] {
        let mut l = tilted_arm.bind_local_pose();
        l.bones[1].scale = Vec3::new(1.0, 1.2, 0.8);
        let mut m = ModelPose::default();
        tilted_arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 0.10),
            target_model: Trs::from_tr(tgt_pos, rx(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: max_st,
            twist_limit: None,
        };
        let r = solve_two_bone_socket_swing_ik(&tilted_arm, &mut l, &mut m, 2, &t, swing).unwrap();
        check_invariants(&tilted_arm, &l, &m, 2, &t, swing, &r);
        assert!(r.swing_limited && r.swing_angle_rad <= 0.35, "{r:?}");
        assert!(!r.socket.reach_limited, "{r:?}");
        assert!(r.socket.position_error < 1e-5, "{r:?}");
        if expect_stretch {
            assert!(r.socket.stretch_error > 0.02, "{r:?}");
        } else {
            assert!(r.socket.stretch_error < 1e-5, "{r:?}");
        }
    }

    // 4. Humanoid biped isolation: solving hand_l leaves right arm untouched.
    let biped = Skeleton::humanoid_biped("biped");
    let mut lb = biped.bind_local_pose();
    let mut mb = ModelPose::default();
    biped.eval_model_pose(&lb, &mut mb);
    let mb_before = mb.clone();
    let hl = biped.bone_index("hand_l").unwrap();
    let ur = biped.bone_index("upper_arm_r").unwrap();
    let t_b = SocketIkTarget {
        socket_local: Trs::from_translation(Vec3::Z * 0.082),
        target_model: Trs::from_tr(Vec3::new(0.18, 1.15, 0.25), rx(2.2)),
        pole_model: Vec3::new(0.56, 1.0, -0.2),
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let rb = solve_two_bone_socket_swing_ik(&biped, &mut lb, &mut mb, hl, &t_b, swing).unwrap();
    check_invariants(&biped, &lb, &mb, hl, &t_b, swing, &rb);
    assert!(rb.socket.position_error < 1e-5 && rb.swing_angle_rad <= 0.35);
    equal_pose_bits(&mb.bones[ur..ur + 3], &mb_before.bones[ur..ur + 3]);

    // 5. Atomic E-ANIM rejection on invalid EndSwingLimit, target, pole_model, bone index,
    //    degenerate lower link, non-unit pose rotation, out-of-bounds bone scale, mismatched
    //    pose length, and overflow; plus `-0.0` canonicalization of `max_angle_rad`/`pos_weight`.
    let valid_t = SocketIkTarget {
        socket_local: Trs::from_translation(-Vec3::Y * 0.10),
        target_model: Trs::from_tr(Vec3::new(0.0, 0.125, -0.175), rx(FRAC_PI_2)),
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: 1.0,
        max_stretch: 1.0,
        twist_limit: None,
    };
    let bad_limits = [
        EndSwingLimit {
            axis_local: Vec3::ZERO,
            max_angle_rad: 0.35,
        },
        EndSwingLimit {
            axis_local: Vec3::new(f32::NAN, -1.0, 0.0),
            max_angle_rad: 0.35,
        },
        EndSwingLimit {
            axis_local: Vec3::new(0.0, f32::INFINITY, 0.0),
            max_angle_rad: 0.35,
        },
        EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: -0.01,
        },
        EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: PI + 0.01,
        },
        EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: f32::NAN,
        },
        EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: f32::INFINITY,
        },
        EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: f32::NEG_INFINITY,
        },
    ];
    let base_l = arm.bind_local_pose();
    let mut base_m = ModelPose::default();
    arm.eval_model_pose(&base_l, &mut base_m);
    for bad in bad_limits {
        let mut l = base_l.clone();
        let mut m = base_m.clone();
        let err =
            solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &valid_t, bad).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &base_l.bones);
        equal_pose_bits(&m.bones, &base_m.bones);
    }

    // Invalid target / pole_model / bone index.
    let mut bad_t_nan = valid_t;
    bad_t_nan.target_model.translation = Vec3::NAN;
    let mut bad_t_stretch = valid_t;
    bad_t_stretch.max_stretch = 2.0;
    let mut bad_t_pole = valid_t;
    bad_t_pole.pole_model = Vec3::splat(f32::INFINITY);
    for (end_idx, bad_t) in [
        (1usize, valid_t),
        (2usize, bad_t_nan),
        (2usize, bad_t_stretch),
        (2usize, bad_t_pole),
    ] {
        let mut l = base_l.clone();
        let mut m = base_m.clone();
        let err = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, end_idx, &bad_t, swing)
            .unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &base_l.bones);
        equal_pose_bits(&m.bones, &base_m.bones);
    }

    // Degenerate lower link (`local[2].translation = ZERO`).
    {
        let mut l = base_l.clone();
        l.bones[2].translation = Vec3::ZERO;
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let l_in = l.clone();
        let m_in = m.clone();
        let err =
            solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &valid_t, swing).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &l_in.bones);
        equal_pose_bits(&m.bones, &m_in.bones);
    }

    // Non-unit pose quaternion.
    {
        let mut l = base_l.clone();
        l.bones[2].rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
        let mut m = base_m.clone();
        let l_in = l.clone();
        let m_in = m.clone();
        let err =
            solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &valid_t, swing).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &l_in.bones);
        equal_pose_bits(&m.bones, &m_in.bones);
    }

    // Out-of-bounds bone scale (`< MIN_POSE_SCALE = 1e-6` and `> MAX_POSE_SCALE = 1e9`).
    for bad_scale in [Vec3::splat(1e-7), Vec3::splat(2e9)] {
        let mut l = base_l.clone();
        l.bones[1].scale = bad_scale;
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let l_in = l.clone();
        let m_in = m.clone();
        let err =
            solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &valid_t, swing).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &l_in.bones);
        equal_pose_bits(&m.bones, &m_in.bones);
    }

    // Mismatched pose length.
    {
        let mut l = base_l.clone();
        l.bones.pop();
        let mut m = base_m.clone();
        let l_in = l.clone();
        let m_in = m.clone();
        let err =
            solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &valid_t, swing).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &l_in.bones);
        equal_pose_bits(&m.bones, &m_in.bones);
    }

    // Out-of-bounds target translation (`> MAX_ANIM_COORD = 100_000.0`) rejects atomically.
    {
        let mut l = base_l.clone();
        let mut m = base_m.clone();
        let mut t_oob = valid_t;
        t_oob.target_model.translation = Vec3::new(0.0, -200_000.0, 0.0);
        let err =
            solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t_oob, swing).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        equal_pose_bits(&l.bones, &base_l.bones);
        equal_pose_bits(&m.bones, &base_m.bones);
    }

    // `-0.0` canonicalization of `max_angle_rad` and `pos_weight` matches `+0.0` bit-for-bit.
    for (pw_pos, pw_neg, sw_pos, sw_neg) in [
        (1.0_f32, 1.0_f32, 0.0_f32, -0.0_f32),
        (0.0_f32, -0.0_f32, 0.35_f32, 0.35_f32),
    ] {
        let mut lp = base_l.clone();
        let mut mp = base_m.clone();
        let mut tp = valid_t;
        tp.pos_weight = pw_pos;
        let rp = solve_two_bone_socket_swing_ik(
            &arm,
            &mut lp,
            &mut mp,
            2,
            &tp,
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: sw_pos,
            },
        )
        .unwrap();
        let mut ln = base_l.clone();
        let mut mn = base_m.clone();
        let mut tn = valid_t;
        tn.pos_weight = pw_neg;
        let rn = solve_two_bone_socket_swing_ik(
            &arm,
            &mut ln,
            &mut mn,
            2,
            &tn,
            EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: sw_neg,
            },
        )
        .unwrap();
        assert_eq!(rp, rn);
        equal_pose_bits(&lp.bones, &ln.bones);
        equal_pose_bits(&mp.bones, &mn.bones);
    }
}

#[test]
fn pass3_audit_regressions_stretch_caps_inner_stretch_far_origin_tiny_cone_scales_and_axes() {
    let arm = issue_322_arm();
    let pole = Vec3::new(0.0, -0.30, -0.20);
    let swing35 = EndSwingLimit {
        axis_local: -Vec3::Y,
        max_angle_rad: 0.35,
    };

    // P0-1: Cancelling link after stretch (`offset = +0.375 Y` cancels `-0.25 Y * 1.5`) must
    // NEVER double-stretch (> max_stretch = 1.5) or asymmetrically stretch upper vs lower bones.
    for far_y in [-1.0_f32, -0.50] {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(Vec3::Y * 0.375),
            target_model: Trs::from_tr(Vec3::new(0.0, far_y, 0.0), rx(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.5,
            twist_limit: None,
        };
        let sw0 = EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.0,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw0).unwrap();
        check_invariants(&arm, &l, &m, 2, &t, sw0, &r);
        assert!(r.socket.reach_limited, "far_y={far_y}: {r:?}");
        assert!(r.swing_limited, "far_y={far_y}: {r:?}");
        let upper_ratio = m.bones[1].translation.distance(m.bones[0].translation) / 0.30;
        let lower_ratio = m.bones[2].translation.distance(m.bones[1].translation) / 0.25;
        assert!(
            upper_ratio <= 1.5 + 1e-5 && lower_ratio <= 1.5 + 1e-5,
            "far_y={far_y}: stretch cap violated: upper={upper_ratio}, lower={lower_ratio}"
        );
        assert!(
            (upper_ratio - lower_ratio).abs() < 1e-5,
            "far_y={far_y}: asymmetric stretch: upper={upper_ratio}, lower={lower_ratio}"
        );
    }

    // P1-1: Stretch-enabled inner-reach (partial-opposing, cancelling, quadratic crossing,
    // strictly convex `disc < 0` interior minimum where `||lower|| > a`, and narrow two-island
    // stretch where `1.0`, `s_min`, `s_stat`, and `1.5` are ALL infeasible).
    let inner_cases = [
        (
            "partial_opposing_inner",
            0.20_f32,
            0.30_f32,
            Vec3::new(0.0, 0.25, 0.0),
            0.12_f32,
        ),
        (
            "cancelling_inner",
            0.20,
            0.30,
            Vec3::new(0.0, 0.30, 0.0),
            0.18,
        ),
        (
            "quadratic_interior_crossing",
            0.25,
            0.40,
            Vec3::new(0.0, 0.20, 0.0),
            0.01,
        ),
        (
            "strictly_convex_disc_neg_inner",
            0.25,
            0.50,
            Vec3::new(0.35, 0.425, 0.0),
            0.095,
        ),
        (
            "two_island_narrow_stretch",
            0.01,
            1.00,
            Vec3::new(0.02, 1.20, 0.0),
            0.10,
        ),
    ];
    for (name, len_a, len_b, off_vec, goal_d) in inner_cases {
        let skel = Skeleton::new(
            name,
            vec![
                Bone::new("a", None, Trs::IDENTITY),
                Bone::new("b", Some(0), Trs::from_translation(-Vec3::Y * len_a)),
                Bone::new("c", Some(1), Trs::from_translation(-Vec3::Y * len_b)),
            ],
        )
        .unwrap();
        let mut l = skel.bind_local_pose();
        let mut m = ModelPose::default();
        skel.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(off_vec),
            target_model: Trs::from_tr(Vec3::new(0.0, -goal_d, 0.0), rx(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.5,
            twist_limit: None,
        };
        let sw0 = EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.0,
        };
        let r = solve_two_bone_socket_swing_ik(&skel, &mut l, &mut m, 2, &t, sw0).unwrap();
        check_invariants(&skel, &l, &m, 2, &t, sw0, &r);
        assert!(!r.socket.reach_limited, "{name}: {r:?}");
        assert!(r.socket.position_error < 1e-5, "{name}: {r:?}");
        assert!(r.socket.stretch_error > 0.02, "{name}: {r:?}");
        assert!(r.swing_limited && r.swing_angle_rad < 1e-4, "{name}: {r:?}");
        let upper_ratio = m.bones[1].translation.distance(m.bones[0].translation) / len_a;
        let lower_ratio = m.bones[2].translation.distance(m.bones[1].translation) / len_b;
        assert!(
            upper_ratio <= 1.5 + 1e-5
                && lower_ratio <= 1.5 + 1e-5
                && (upper_ratio - lower_ratio).abs() < 1e-4,
            "{name}: ratios upper={upper_ratio}, lower={lower_ratio}"
        );
    }

    // P1-2: Far-from-origin root translation (`x = 256` and `x = 10_000`) with off-YZ pole — both
    // without twist and with a slightly non-collinear binding `WristTwistLimit` at `max_angle_rad`
    // above (`0.35`) and below (`0.005`) `swing_margin` — must strictly satisfy `<= max_angle_rad`
    // and hard twist compliance.
    for x_off in [256.0_f32, 10_000.0] {
        for (case_tag, max_ang, tw_lim) in [
            ("no_twist_35", 0.35_f32, None),
            (
                "binding_noncollinear_twist_35",
                0.35_f32,
                Some(WristTwistLimit {
                    axis_local: Vec3::new(0.08, -0.9968, 0.0),
                    max_angle_rad: 0.05,
                    preferred_angle_rad: 0.0,
                }),
            ),
            (
                "binding_noncollinear_twist_005",
                0.005_f32,
                Some(WristTwistLimit {
                    axis_local: Vec3::new(0.08, -0.9968, 0.0),
                    max_angle_rad: 0.05,
                    preferred_angle_rad: 0.0,
                }),
            ),
        ] {
            let mut l = arm.bind_local_pose();
            l.bones[0].translation = Vec3::new(x_off, 0.0, 0.0);
            let mut m = ModelPose::default();
            arm.eval_model_pose(&l, &mut m);
            let t = SocketIkTarget {
                socket_local: Trs::from_translation(-Vec3::Y * 0.10),
                target_model: Trs::from_tr(
                    Vec3::new(x_off, 0.125, -0.175),
                    normalize4(quat_mul(rx(FRAC_PI_2), ry(1.4))),
                ),
                pole_model: Vec3::new(x_off + 0.20, -0.30, -0.20),
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.0,
                twist_limit: tw_lim,
            };
            let sw_case = EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: max_ang,
            };
            let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw_case).unwrap();
            check_invariants(&arm, &l, &m, 2, &t, sw_case, &r);
            assert!(r.swing_limited, "x={x_off} {case_tag}: {r:?}");
            assert!(!r.socket.reach_limited, "x={x_off} {case_tag}: {r:?}");
            assert!(
                r.swing_angle_rad <= max_ang,
                "x={x_off} {case_tag}: swing {} exceeded {max_ang}",
                r.swing_angle_rad,
            );
            assert!(
                r.socket.position_error < 2e-3,
                "x={x_off} {case_tag}: {r:?}"
            );
            if let Some(tl) = tw_lim {
                assert!(r.socket.twist_limited, "x={x_off} {case_tag}: {r:?}");
                let tw_err = wrap(
                    twist_angle_around(l.bones[2].rotation, tl.axis_local),
                    -PI,
                    PI,
                )
                .abs();
                assert!(
                    tw_err <= tl.max_angle_rad + 1e-4,
                    "x={x_off} {case_tag}: twist {tw_err}"
                );
            }
        }
    }

    // P1-3: Tiny `max_angle_rad = 1e-7` paired with permissive `±π` `WristTwistLimit` must NEVER
    // falsely report `twist_limited == true`.
    {
        let tilted_arm = Skeleton::new(
            "tilted_tiny",
            vec![
                Bone::new("a", None, Trs::IDENTITY),
                Bone::new("b", Some(0), Trs::from_translation(-Vec3::Y * 0.30)),
                Bone::new(
                    "c",
                    Some(1),
                    Trs::from_translation(Vec3::new(0.08, -0.24, 0.0)),
                ),
            ],
        )
        .unwrap();
        let mut l = tilted_arm.bind_local_pose();
        l.bones[1].scale = Vec3::new(1.0, 1.2, 0.8);
        let mut m = ModelPose::default();
        tilted_arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 0.10),
            target_model: Trs::from_tr(Vec3::new(0.0, 0.125, -0.175), rx(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: Some(WristTwistLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: PI,
                preferred_angle_rad: 0.0,
            }),
        };
        let sw_tiny = EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 1e-7,
        };
        let r =
            solve_two_bone_socket_swing_ik(&tilted_arm, &mut l, &mut m, 2, &t, sw_tiny).unwrap();
        check_invariants(&tilted_arm, &l, &m, 2, &t, sw_tiny, &r);
        assert!(r.swing_limited, "{r:?}");
        assert!(
            !r.socket.twist_limited,
            "permissive +-pi twist must not flag: {r:?}"
        );
        assert!(
            !r.socket.reach_limited && r.socket.position_error < 1e-5,
            "{r:?}"
        );
    }

    // P1-4: Tiny non-uniform scale `scale_mid.x = 1e-6` with large `-5000 Y` socket offset solves
    // cleanly without `/ scale_mid` overflow and agrees across `pos_weight = 0.0, 0.001, 1.0`.
    for w in [0.0_f32, 0.001, 1.0] {
        let mut l = arm.bind_local_pose();
        l.bones[1].scale = Vec3::new(1e-6, 1.0, 1.0);
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(-Vec3::Y * 5000.0),
            target_model: Trs::from_tr(Vec3::new(0.0, -5000.50, 0.0), rz(FRAC_PI_2)),
            pole_model: pole,
            pos_weight: w,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: None,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, swing35).unwrap();
        check_invariants(&arm, &l, &m, 2, &t, swing35, &r);
        assert!(!r.socket.reach_limited, "w={w}: {r:?}");
        assert!(r.swing_limited && r.swing_angle_rad <= 0.35, "w={w}: {r:?}");
        if w == 1.0 {
            assert!(r.socket.position_error < 1e-3, "w={w}: {r:?}");
            assert!(r.socket.stretch_error < 1e-4, "w={w}: {r:?}");
        }
    }

    // P1-5 #3: Non-`-Y` `axis_local` (`+X` and oblique `(0.6, -0.8, 0.0)`) with matching/oblique
    // offsets and optional `WristTwistLimit`.
    for (name, axis, off, tw) in [
        ("x_axis_no_twist", Vec3::X, Vec3::X * 0.10, None),
        (
            "x_axis_with_twist",
            Vec3::X,
            Vec3::X * 0.10,
            Some(WristTwistLimit {
                axis_local: Vec3::X,
                max_angle_rad: 0.20,
                preferred_angle_rad: 0.0,
            }),
        ),
        (
            "oblique_axis_with_twist",
            Vec3::new(0.6, -0.8, 0.0),
            Vec3::new(0.06, -0.08, 0.02),
            Some(WristTwistLimit {
                axis_local: Vec3::new(0.6, -0.8, 0.0),
                max_angle_rad: 0.25,
                preferred_angle_rad: 0.0,
            }),
        ),
    ] {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(off),
            target_model: Trs::from_tr(
                Vec3::new(0.0, 0.125, -0.175),
                normalize4(quat_mul(rx(FRAC_PI_2), ry(0.9))),
            ),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: tw,
        };
        let sw_ax = EndSwingLimit {
            axis_local: axis,
            max_angle_rad: 0.35,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw_ax).unwrap();
        check_invariants(&arm, &l, &m, 2, &t, sw_ax, &r);
        assert!(
            r.swing_limited && r.swing_angle_rad <= 0.35,
            "{name}: {r:?}"
        );
        assert!(
            !r.socket.reach_limited && r.socket.position_error < 1e-5,
            "{name}: {r:?}"
        );
        assert!(r.socket.stretch_error < 1e-5, "{name}: {r:?}");
        if let Some(tl) = tw {
            let tw_err = wrap(
                twist_angle_around(l.bones[2].rotation, tl.axis_local),
                -PI,
                PI,
            )
            .abs();
            assert!(tw_err <= tl.max_angle_rad + 1e-4, "{name}: twist {tw_err}");
        }
    }

    // P2-1: Non-collinear `+Z` twist (`max = 0.0`) + wide cone (`2.5 rad`) + sideways offset
    // (`+0.10 X`) at `dist = 0.645` where axial twist-offset seeds unlock interior reachability.
    {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(Vec3::X * 0.10),
            target_model: Trs::from_tr(Vec3::new(0.0, -0.645, 0.0), rx(3.0)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: Some(WristTwistLimit {
                axis_local: Vec3::Z,
                max_angle_rad: 0.0,
                preferred_angle_rad: 0.0,
            }),
        };
        let sw_wide = EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 2.5,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw_wide).unwrap();
        check_invariants(&arm, &l, &m, 2, &t, sw_wide, &r);
        assert!(!r.socket.reach_limited, "{r:?}");
        assert!(r.socket.position_error < 1e-5, "{r:?}");
        assert!(r.socket.stretch_error < 1e-5, "{r:?}");
        assert!(r.swing_limited && r.swing_angle_rad <= 2.5, "{r:?}");
        let tw_z = wrap(twist_angle_around(l.bones[2].rotation, Vec3::Z), -PI, PI).abs();
        assert!(tw_z < 1e-3, "hard Z twist violated: {tw_z}");
    }

    // Pass 4 P1-1: Widening `max_angle_rad` from `0.50` to `1.50` with `max_stretch = 1.05` on
    // an unstretched-reachable outer target (`dist = 0.648`) must preserve `require_rigid = true`
    // bisection even when the cone boundary itself becomes unreachable (`!next_cr.reachable`),
    // avoiding regression back to `swing = 0.0`.
    {
        let mut results = Vec::new();
        for max_ang in [0.50_f32, 1.50] {
            let mut l = arm.bind_local_pose();
            let mut m = ModelPose::default();
            arm.eval_model_pose(&l, &mut m);
            let t = SocketIkTarget {
                socket_local: Trs::from_translation(-Vec3::Y * 0.10),
                target_model: Trs::from_tr(Vec3::new(0.0, -0.648, 0.0), rx(1.5)),
                pole_model: pole,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.05,
                twist_limit: None,
            };
            let sw_case = EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: max_ang,
            };
            let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw_case).unwrap();
            check_invariants(&arm, &l, &m, 2, &t, sw_case, &r);
            assert!(!r.socket.reach_limited, "max={max_ang}: {r:?}");
            assert!(r.socket.position_error < 1e-5, "max={max_ang}: {r:?}");
            assert!(r.socket.stretch_error < 1e-5, "max={max_ang}: {r:?}");
            assert!(r.swing_limited, "max={max_ang}: {r:?}");
            assert!(
                r.swing_angle_rad > 0.20 && r.swing_angle_rad <= max_ang,
                "max={max_ang}: expected unstretched boundary ~0.233 rad, got {r:?}"
            );
            results.push(r);
        }
        assert!(
            results[1].socket.angle_error_rad <= results[0].socket.angle_error_rad + 1e-4,
            "widening cone regressed angle error: 0.50 -> {}, 1.50 -> {}",
            results[0].socket.angle_error_rad,
            results[1].socket.angle_error_rad
        );
    }

    // Pass 4 P1-2: Non-uniformly scaled large cancelling offset near `link_len == 1e-4` at a
    // non-dyadic stretch factor (`(scale_mid * local_end_t) * s` vs `scale_mid * (local_end_t * s)`
    // can straddle `1e-4` by 1 ULP). Must NEVER skip `solve_composite_chain` while claiming
    // `reach_limited == false` with large `position_error`.
    {
        let base_len_b = 100.0_f32 / (1.2_f32 * 1.23_f32);
        let base_bits = base_len_b.to_bits();
        for delta in -8_i32..=8_i32 {
            let len_b = f32::from_bits(base_bits.wrapping_add_signed(delta));
            let skel = Skeleton::new(
                "ulp_cancel_arm",
                vec![
                    Bone::new("a", None, Trs::IDENTITY),
                    Bone::new("b", Some(0), Trs::from_translation(-Vec3::Y * 0.30)),
                    Bone::new("c", Some(1), Trs::from_translation(-Vec3::Y * len_b)),
                ],
            )
            .unwrap();
            let mut l = skel.bind_local_pose();
            l.bones[1].scale = Vec3::new(1.0, 1.2, 1.0);
            let mut m = ModelPose::default();
            skel.eval_model_pose(&l, &mut m);
            let t = SocketIkTarget {
                socket_local: Trs::from_translation(Vec3::Y * 100.0),
                target_model: Trs::from_tr(Vec3::new(0.0, -0.369, 0.0), rx(FRAC_PI_2)),
                pole_model: pole,
                pos_weight: 1.0,
                rot_weight: 1.0,
                max_stretch: 1.5,
                twist_limit: None,
            };
            let sw0 = EndSwingLimit {
                axis_local: -Vec3::Y,
                max_angle_rad: 0.0,
            };
            let r = solve_two_bone_socket_swing_ik(&skel, &mut l, &mut m, 2, &t, sw0).unwrap();
            check_invariants(&skel, &l, &m, 2, &t, sw0, &r);
            assert!(
                r.socket.reach_limited || r.socket.position_error < 1e-3,
                "delta={delta}: silent skip reported !reach_limited with err={}",
                r.socket.position_error
            );
            let upper_ratio = m.bones[1].translation.distance(m.bones[0].translation) / 0.30;
            let lower_ratio =
                m.bones[2].translation.distance(m.bones[1].translation) / (1.2 * len_b);
            assert!(
                upper_ratio <= 1.5 + 1e-4 && lower_ratio <= 1.5 + 1e-4,
                "delta={delta}: stretch cap violated upper={upper_ratio}, lower={lower_ratio}"
            );
        }
    }

    // Pass 4 P2-1: Non-collinear `+Z` twist (`preferred = 0.6 rad`, `max = 0.0`) paired with a
    // tight `0.62 rad` cone + sideways offset where Seed C must refine `sw_ex > 1e-5` down into
    // strict cone compliance while keeping hard `+Z` twist satisfied.
    {
        let mut l = arm.bind_local_pose();
        let mut m = ModelPose::default();
        arm.eval_model_pose(&l, &mut m);
        let t = SocketIkTarget {
            socket_local: Trs::from_translation(Vec3::X * 0.10),
            target_model: Trs::from_tr(Vec3::new(0.0, -0.58, 0.0), rx(2.5)),
            pole_model: pole,
            pos_weight: 1.0,
            rot_weight: 1.0,
            max_stretch: 1.0,
            twist_limit: Some(WristTwistLimit {
                axis_local: Vec3::Z,
                max_angle_rad: 0.0,
                preferred_angle_rad: 0.6,
            }),
        };
        let sw_tight = EndSwingLimit {
            axis_local: -Vec3::Y,
            max_angle_rad: 0.62,
        };
        let r = solve_two_bone_socket_swing_ik(&arm, &mut l, &mut m, 2, &t, sw_tight).unwrap();
        check_invariants(&arm, &l, &m, 2, &t, sw_tight, &r);
        assert!(!r.socket.reach_limited, "{r:?}");
        assert!(r.socket.position_error < 1e-5, "{r:?}");
        assert!(r.swing_limited && r.swing_angle_rad <= 0.62, "{r:?}");
        let tw_z = wrap(
            twist_angle_around(l.bones[2].rotation, Vec3::Z) - 0.6,
            -PI,
            PI,
        )
        .abs();
        assert!(tw_z < 1e-3, "hard Z twist violated: {tw_z}");
    }
}
