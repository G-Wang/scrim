//! Public solver input checks, including default pose buffers and degenerate bend guides.
#![forbid(unsafe_code)]

use scrim_anim::{
    AnimSpringBone, ModelPose, Skeleton, Trs, solve_look_at, solve_two_bone_ik, step_spring_bone,
};
use scrim_math::glam::{Quat, Vec3};

fn reject(solver: &str) {
    let rig = Skeleton::humanoid_biped("courier");
    let n = rig.bone_count();
    for (nl, nm) in [
        (0, 0),
        (n - 1, n - 1),
        (n, 0),
        (0, n),
        (n - 1, n),
        (n, n - 1),
        (n + 1, n),
        (n, n + 1),
    ] {
        let mut local = rig.bind_local_pose();
        let mut model = ModelPose::default();
        rig.eval_model_pose(&local, &mut model);
        local.bones.resize(nl, Trs::IDENTITY);
        model.bones.resize(nm, Trs::IDENTITY);
        let mut spring = AnimSpringBone::default();
        let before = (local.clone(), model.clone(), spring.clone());
        let err = match solver {
            "solve_two_bone_ik" => {
                solve_two_bone_ik(&rig, &mut local, &mut model, 11, Vec3::Z, Vec3::X, 1., 1.)
                    .unwrap_err()
            }
            "solve_look_at" => solve_look_at(
                &rig,
                &mut local,
                &mut model,
                5,
                Vec3::X,
                Vec3::Z,
                Vec3::Y,
                45.,
                35.,
                1.,
            )
            .unwrap_err(),
            "step_spring_bone" => step_spring_bone(
                &rig,
                &mut local,
                &mut model,
                3,
                Vec3::ZERO,
                Quat::IDENTITY,
                &mut spring,
                1. / 60.,
                2,
            )
            .unwrap_err(),
            _ => unreachable!(),
        };
        assert_eq!(err.code, "E-ANIM");
        for part in [
            solver.to_owned(),
            format!("local={nl}"),
            format!("model={nm}"),
            format!("expected {n}"),
        ] {
            assert!(err.message.contains(&part), "{}", err.message);
        }
        assert_eq!((local, model, spring), before);
    }
}

#[test]
fn ik_rejects_incompatible_poses() {
    reject("solve_two_bone_ik");
}

#[test]
fn look_at_rejects_incompatible_poses() {
    reject("solve_look_at");
}

#[test]
fn spring_rejects_incompatible_poses() {
    reject("step_spring_bone");
}

#[test]
fn a_distant_collinear_pole_cannot_point_the_elbow_along_the_reach_axis() {
    let rig = Skeleton::humanoid_biped("courier");
    let hand = rig.bone_index("hand_r").unwrap();
    for v in [
        Vec3::new(0.25, 0., 0.25),
        Vec3::new(-0.25, 0., 0.25),
        Vec3::new(0.19375, 0., 0.193751),
        Vec3::new(0.19, 0.17, 0.23),
    ] {
        for k in [-64., 64.] {
            let mut l = rig.bind_local_pose();
            let mut m = ModelPose::default();
            rig.eval_model_pose(&l, &mut m);
            let root = m.bones[hand - 2].translation;
            let goal = root + v;
            let pole = root + v * k;
            let out = solve_two_bone_ik(&rig, &mut l, &mut m, hand, goal, pole, 1., 1.).unwrap();
            assert!(out.target_error < 1e-5, "{out:?}");
            assert!(out.stretch_error < 1e-5);
            let dir = v.normalize();
            let fallback = (Vec3::NEG_Y + dir * dir.y).normalize();
            let elbow = m.bones[hand - 1].translation - root;
            assert!(elbow.dot(fallback) > 0.1, "{v:?}, {k}, {elbow:?}");
        }
    }
}

#[test]
fn near_axis_noise_uses_one_fallback_and_a_resolvable_pole_selects_the_bend() {
    let rig = Skeleton::humanoid_biped("courier");
    let hand = rig.bone_index("hand_r").unwrap();
    for k in [16., 16.000004] {
        for (offset, sign) in [(16. * f32::EPSILON, -1.), (0.001, 1.)] {
            let mut l = rig.bind_local_pose();
            let mut m = ModelPose::default();
            rig.eval_model_pose(&l, &mut m);
            let root = m.bones[hand - 2].translation;
            let goal = root + Vec3::new(0.25, 0., 0.25);
            let pole = root + Vec3::new(k, offset, k);
            let out = solve_two_bone_ik(&rig, &mut l, &mut m, hand, goal, pole, 1., 1.).unwrap();
            assert!(out.target_error < 1e-5, "{out:?}");
            assert!(out.stretch_error < 1e-5);
            let rise = m.bones[hand - 1].translation.y - root.y;
            assert!(rise * sign > 0.1, "k={k}, offset={offset}, rise={rise}");
        }
    }
}

#[test]
fn recover_the_positive_bend_for_a_distant_asymmetric_or_large_finite_guide() {
    let rig = Skeleton::humanoid_biped("courier");
    let hand = rig.bone_index("hand_r").unwrap();
    let v = Vec3::new(0.2, 0., 0.3);
    let d = Vec3::new(0.19, 0., 0.23);
    for (goal, guide) in [
        (v, v * 1024. + Vec3::Y * 0.001),
        (d, d * 1024. + Vec3::Y * 0.001),
        (Vec3::X * 0.25, Vec3::new(2e19, 1e16, 0.)),
        (Vec3::X * 0.25, Vec3::new(1e32, 1e32, 0.)),
    ] {
        let mut l = rig.bind_local_pose();
        let mut m = ModelPose::default();
        rig.eval_model_pose(&l, &mut m);
        let root = m.bones[hand - 2].translation;
        let r = solve_two_bone_ik(
            &rig,
            &mut l,
            &mut m,
            hand,
            root + goal,
            root + guide,
            1.,
            1.,
        )
        .unwrap();
        assert!(
            r.target_error < 1e-5 && r.stretch_error < 1e-5,
            "{guide:?}: {r:?}"
        );
        assert!(m.bones[hand - 1].translation.y > root.y + 0.1, "{guide:?}");
    }
}
