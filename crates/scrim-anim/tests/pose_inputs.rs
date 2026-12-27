//! Public solvers should reject incompatible pose buffers before writing
//! any joints, including when an empty buffer was just defaulted.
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
