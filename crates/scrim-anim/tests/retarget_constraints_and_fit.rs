#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f32::consts::PI;

use scrim_anim::{
    Bone, BoneCapsuleSpec, CouplingMode, JointAxisKind, JointFrame, JointLimitSpec,
    LeverArmSeatConfig, LinearJointCoupling, LocalPose, MAX_ACTIVE_DOFS, MAX_COUPLING_ROWS,
    MAX_LEVER_ARM_ITERS, MAX_SMOOTH_HALF_WINDOW, ModelPose, Skeleton, SmoothingKernel, Trs,
    WindowEdgeMode, WindowSmoothConfig, apply_couplings_q, apply_q_to_pose,
    coupling_residual_and_weight, fit_capsule_from_samples, seat_chain_lever_arm_sdf,
    smooth_quat_window, smooth_vec3_window, validate_coupling_system,
};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::sdf::{SdfNode, SdfPrimitive};
use scrim_math::spatial::{dot4, normalize4, quat_from_axis_angle, quat_mul, quat_rotate_vec3};

fn default_frame() -> JointFrame {
    JointFrame {
        long_axis: Vec3::X,
        flex_axis: Vec3::Y,
        lateral_axis: Vec3::Z,
    }
}

fn rotated_frame(q: Quat) -> JointFrame {
    let q = normalize4(q);
    JointFrame {
        long_axis: quat_rotate_vec3(q, Vec3::X),
        flex_axis: quat_rotate_vec3(q, Vec3::Y),
        lateral_axis: quat_rotate_vec3(q, Vec3::Z),
    }
}

fn cross_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn sub_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[test]
fn oracle1_analytical_vs_fd_jacobians_across_all_joint_kinds() {
    let frame_rot = normalize4(quat_mul(
        quat_from_axis_angle(Vec3::Z, 0.37),
        quat_from_axis_angle(Vec3::X, -0.52),
    ));
    let frame = rotated_frame(frame_rot);
    let neutral = normalize4(quat_mul(
        quat_from_axis_angle(Vec3::Y, 0.41),
        quat_from_axis_angle(Vec3::X, 0.29),
    ));

    // Oblique axes at 55° and 125°.
    let deg55 = 55.0_f32.to_radians();
    let deg125 = 125.0_f32.to_radians();
    let (s55, c55) = dmath::sin_cos(deg55);
    let (s125, c125) = dmath::sin_cos(deg125);
    let u1_55 = quat_rotate_vec3(frame_rot, Vec3::Y);
    let u2_55 = quat_rotate_vec3(frame_rot, Vec3::new(0.0, c55, s55));
    let u2_125 = quat_rotate_vec3(frame_rot, Vec3::new(0.0, c125, s125));

    let specs = [
        JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: neutral,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-1.5, 2.0],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.0, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: neutral,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.7,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-0.8, 1.6],
            secondary_rad: [-0.5, 0.5],
            preferred_rad: [0.1, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: neutral,
            kind: JointAxisKind::ObliqueSaddle2 {
                axis_1: u1_55,
                axis_2: u2_55,
                diag_slab: None,
            },
            primary_rad: [-1.0, 1.0],
            secondary_rad: [-1.0, 1.0],
            preferred_rad: [0.0, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: neutral,
            kind: JointAxisKind::ObliqueSaddle2 {
                axis_1: u1_55,
                axis_2: u2_125,
                diag_slab: None,
            },
            primary_rad: [-1.0, 1.0],
            secondary_rad: [-1.0, 1.0],
            preferred_rad: [0.0, 0.0, 0.0],
        },
        JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: neutral,
            kind: JointAxisKind::SphericalSwingTwist3 {
                twist_rad: [-1.2, 1.2],
                abd_narrow_k: 0.5,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-1.4, 1.4],
            secondary_rad: [-1.0, 1.0],
            preferred_rad: [0.0, 0.0, 0.0],
        },
    ];

    let probe = Vec3::new(0.73, -0.41, 0.54);
    let test_qs = [
        [0.0_f32, 0.0, 0.0],
        [0.65, -0.35, 0.42],
        [-0.72, 0.48, -0.51],
    ];
    let h = 2e-3_f32;

    for spec in &specs {
        spec.validate(1).expect("spec must validate");
        for &q in &test_qs {
            let r0 = spec.eval_local_rotation(q);
            let p0 = v3_f64(quat_rotate_vec3(r0, probe));
            let jac = spec.local_rotation_jacobian(q);
            assert_eq!(jac.dof_count, spec.dof_count());

            for slot in 0..(jac.dof_count as usize) {
                let axis = jac.axes_parent[slot];
                assert!(
                    (len_f64(axis) - 1.0).abs() < 1e-12,
                    "axis must be unit length"
                );
                let analytical = cross_f64(axis, p0);

                let mut qp = q;
                let mut qm = q;
                qp[slot] += h;
                qm[slot] -= h;
                let pp = v3_f64(quat_rotate_vec3(spec.eval_local_rotation(qp), probe));
                let pm = v3_f64(quat_rotate_vec3(spec.eval_local_rotation(qm), probe));
                let inv_2h = 1.0 / (2.0 * f64::from(h));
                let fd = [
                    (pp[0] - pm[0]) * inv_2h,
                    (pp[1] - pm[1]) * inv_2h,
                    (pp[2] - pm[2]) * inv_2h,
                ];
                let err = len_f64(sub_f64(analytical, fd));
                let scale = dmath::max_f64(len_f64(fd), 1.0);
                assert!(
                    err / scale < 1e-4,
                    "Oracle #1 Jacobian mismatch for {:?} slot={slot} q={q:?}: analytical={analytical:?} fd={fd:?} rel_err={}",
                    spec.kind,
                    err / scale
                );
            }
            for &unused_axis in jac.axes_parent.iter().skip(jac.dof_count as usize) {
                assert_eq!(unused_axis, [0.0; 3]);
            }
        }
    }
}

#[test]
fn joint_limit_roundtrip_flexion_narrowing_and_oblique_slab_projection() {
    let neutral = normalize4(quat_from_axis_angle(Vec3::Z, 0.25));
    let frame = default_frame();

    // 1. Hinge1 roundtrip + exact 180° swing fallback.
    let hinge = JointLimitSpec {
        bone_idx: 0,
        frame,
        neutral_offset: neutral,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-0.2, 1.8],
        secondary_rad: [0.0, 0.0],
        preferred_rad: [0.3, 0.0, 0.0],
    };
    let r_h = hinge.eval_local_rotation([1.15, 0.0, 0.0]);
    let (q_h, r_h_out) = hinge.project_local_rotation(r_h).expect("hinge project");
    assert!((q_h[0] - 1.15).abs() < 1e-4);
    assert!(dot4(r_h, r_h_out).abs() > 0.999999);
    // 180° perpendicular swing about X -> deterministic fallback to preferred_rad[0].
    let perp_180 = normalize4(quat_mul(neutral, quat_from_axis_angle(Vec3::X, PI)));
    let (q_sing, _) = hinge.project_local_rotation(perp_180).expect("singularity");
    assert!((q_sing[0] - 0.3).abs() < 1e-4);

    // 2. Condyloid2 flexion-dependent abduction narrowing + roundtrip including q1 = ±PI/2.
    let condyloid = JointLimitSpec {
        bone_idx: 0,
        frame,
        neutral_offset: neutral,
        kind: JointAxisKind::Condyloid2 {
            abd_narrow_k: 0.7,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [-0.4, 1.5],
        secondary_rad: [-0.4, 0.4],
        preferred_rad: [0.0, 0.0, 0.0],
    };
    let c_neutral = condyloid.clamp_q([0.0, 0.4, 0.9]);
    assert!((c_neutral[1] - 0.4).abs() < 1e-6);
    assert_eq!(c_neutral[2], 0.0);
    let c_full = condyloid.clamp_q([1.5, 0.4, 0.0]);
    // At full flexion: s = 1 - 0.7 = 0.3 => max abd = 0.4 * 0.3 = 0.12.
    assert!((c_full[1] - 0.12).abs() < 1e-5, "got {:?}", c_full);
    assert_eq!(
        condyloid.clamp_q(c_full),
        c_full,
        "clamp_q must be idempotent"
    );

    let condyloid_wide = JointLimitSpec {
        kind: JointAxisKind::Condyloid2 {
            abd_narrow_k: 0.0,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [-2.5, 2.5],
        secondary_rad: [-2.5, 2.5],
        ..condyloid
    };
    for &(q0, q1) in &[(0.4_f32, -0.3_f32), (0.8, PI * 0.5), (-1.1, 2.1)] {
        let r = condyloid_wide.eval_local_rotation([q0, q1, 0.0]);
        let (qp, rp) = condyloid_wide
            .project_local_rotation(r)
            .expect("condyloid rt");
        assert!(
            dot4(r, rp).abs() > 0.99999,
            "condyloid roundtrip failed at ({q0}, {q1}): got {qp:?}"
        );
    }

    // 3. ObliqueSaddle2 roundtrip (55° and 125°) + diag_slab exact Box ∩ Slab projection.
    for angle_deg in [55.0_f32, 125.0_f32] {
        let (s, c) = dmath::sin_cos(angle_deg.to_radians());
        let saddle = JointLimitSpec {
            bone_idx: 0,
            frame,
            neutral_offset: neutral,
            kind: JointAxisKind::ObliqueSaddle2 {
                axis_1: Vec3::Y,
                axis_2: Vec3::new(0.0, c, s),
                diag_slab: Some([1.0, 1.0, -0.6, 0.8]),
            },
            primary_rad: [-1.0, 1.0],
            secondary_rad: [-1.0, 1.0],
            preferred_rad: [0.0, 0.0, 0.0],
        };
        saddle.validate(1).expect("saddle valid");
        let r_in = saddle.eval_local_rotation([0.35, 0.25, 0.0]);
        let (q_out, r_out) = saddle.project_local_rotation(r_in).expect("saddle rt");
        assert!((q_out[0] - 0.35).abs() < 1e-4 && (q_out[1] - 0.25).abs() < 1e-4);
        assert!(dot4(r_in, r_out).abs() > 0.99999);

        // Outside diagonal slab: (0.9, 0.9) has sum 1.8 > 0.8 -> exact Euclidean projection is (0.4, 0.4).
        let clamped = saddle.clamp_q([0.9, 0.9, 0.0]);
        assert!((clamped[0] - 0.4).abs() < 1e-5 && (clamped[1] - 0.4).abs() < 1e-5);
        assert!(clamped[0] + clamped[1] <= 0.8 + 1e-5);
        assert_eq!(
            saddle.clamp_q(clamped),
            clamped,
            "Box ∩ Slab must be idempotent"
        );
    }

    // 4. SphericalSwingTwist3 roundtrip including |q1| > PI/2 and gimbal singularity q1 = +PI/2.
    let sph = JointLimitSpec {
        bone_idx: 0,
        frame,
        neutral_offset: neutral,
        kind: JointAxisKind::SphericalSwingTwist3 {
            twist_rad: [-2.8, 2.8],
            abd_narrow_k: 0.0,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [-2.8, 2.8],
        secondary_rad: [-2.8, 2.8],
        preferred_rad: [0.0, 0.0, 0.0],
    };
    for &q in &[
        [0.45_f32, -0.32, 0.71],
        [-0.6, 2.05, 0.4],
        [0.5, PI * 0.5, 0.3],
    ] {
        let r = sph.eval_local_rotation(q);
        let (_, rp) = sph.project_local_rotation(r).expect("spherical rt");
        assert!(
            dot4(r, rp).abs() > 0.9999,
            "spherical roundtrip failed for {q:?}"
        );
    }
}

#[test]
fn linear_couplings_handle_hard_unilateral_and_contact_override_decay() {
    let frame = default_frame();
    let specs: Vec<JointLimitSpec> = (0..3u16)
        .map(|bone_idx| JointLimitSpec {
            bone_idx,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [0.0, 1.5],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.0, 0.0, 0.0],
        })
        .collect();

    let couplings = vec![
        LinearJointCoupling {
            dst: (1, 0),
            bias_rad: 0.0,
            terms: vec![((0, 0), 0.75)],
            weight: 1.0,
            mode: CouplingMode::Hard,
        },
        LinearJointCoupling {
            dst: (2, 0),
            bias_rad: 0.0,
            terms: vec![((1, 0), 0.667)],
            weight: 2.0,
            mode: CouplingMode::UnilateralContactOverride {
                override_pad: 0,
                blocked_weight_fraction: 0.05,
            },
        },
    ];

    let dof_map = validate_coupling_system(&specs, &couplings, 3).expect("valid couplings");
    assert_eq!(dof_map.len(), 3);

    // Chained apply_couplings_q: q0 = 1.2 => q1 = 0.9 => q2 >= 0.6003.
    let mut q = [1.2_f32, 0.1, 0.1];
    apply_couplings_q(&specs, &couplings, 3, &mut q).expect("apply couplings");
    assert!((q[1] - 0.9).abs() < 1e-5);
    assert!((q[2] - 0.9 * 0.667).abs() < 1e-4);

    // Unilateral slack: if q2 already exceeds 0.667 * q1, it stays untouched.
    let mut q_slack = [1.2_f32, 0.9, 1.3];
    apply_couplings_q(&specs, &couplings, 3, &mut q_slack).expect("apply slack");
    assert!((q_slack[2] - 1.3).abs() < 1e-5);

    // Contact override decay curve when residual < 0 (q2 < target).
    let q_lag = [1.2_f32, 0.9, 0.2];
    let (r0, w0) =
        coupling_residual_and_weight(&couplings[1], &dof_map, &q_lag, &[0.0]).expect("alpha=0");
    let (r_mid, w_mid) =
        coupling_residual_and_weight(&couplings[1], &dof_map, &q_lag, &[0.5]).expect("alpha=0.5");
    let (r1, w1) =
        coupling_residual_and_weight(&couplings[1], &dof_map, &q_lag, &[1.0]).expect("alpha=1");
    assert!(r0 < 0.0 && (r0 - r_mid).abs() < 1e-12 && (r0 - r1).abs() < 1e-12);
    let eta = f64::from(0.05_f32);
    assert!((w0 - 2.0).abs() < 1e-12);
    assert!((w_mid - 2.0 * (eta + (1.0 - eta) * 0.5)).abs() < 1e-12);
    assert!((w1 - 2.0 * eta).abs() < 1e-12);

    // When residual >= 0, unilateral weight is strictly 0.0.
    let (r_pos, w_pos) = coupling_residual_and_weight(&couplings[1], &dof_map, &q_slack, &[0.0])
        .expect("slack weight");
    assert!(r_pos > 0.0);
    assert_eq!(w_pos, 0.0);

    // Atomic no-mutation on validation error.
    let mut q_err = [0.5_f32, f32::NAN, 0.2];
    assert!(apply_couplings_q(&specs, &couplings, 3, &mut q_err).is_err());
    assert_eq!(q_err[0], 0.5);
    assert!(q_err[1].is_nan());
}

#[test]
fn quantile_capsule_fit_resists_outliers_and_enforces_floor() {
    let mut samples = Vec::new();
    // 100 clean samples on a cylinder of radius 0.02 m along +X in [0.0, 0.10].
    for i in 0..20 {
        let t = (i as f32) / 19.0 * 0.10;
        for j in 0..5 {
            let ang = (j as f32) * (2.0 * PI / 5.0);
            let (s, c) = dmath::sin_cos(ang);
            samples.push(Vec3::new(t, 0.02 * c, 0.02 * s));
        }
    }
    // Add 4 extreme outliers far outside radius and axial span.
    samples.push(Vec3::new(-5.0, 10.0, 0.0));
    samples.push(Vec3::new(5.0, 0.0, 10.0));
    samples.push(Vec3::new(-4.0, -8.0, 0.0));
    samples.push(Vec3::new(4.0, 0.0, -8.0));

    let cap = fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &samples, 0.90, 0.05, 8, 0.005)
        .expect("fit capsule");
    assert_eq!(cap.sample_count, samples.len());
    assert!((cap.radius - 0.02).abs() < 1e-4, "radius={}", cap.radius);
    assert!(cap.a.x >= -0.001 && cap.a.x <= 0.02, "a={:?}", cap.a);
    assert!(cap.b.x >= 0.08 && cap.b.x <= 0.101, "b={:?}", cap.b);

    // Floor check on collinear zero-radius samples.
    let flat = [
        Vec3::ZERO,
        Vec3::new(0.05, 0.0, 0.0),
        Vec3::new(0.1, 0.0, 0.0),
    ];
    let floored = fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &flat, 0.95, 0.0, 3, 0.012)
        .expect("floor fit");
    assert!((floored.radius - 0.012).abs() < 1e-6);
}

#[test]
fn lever_arm_sdf_seating_resolves_finger_and_non_humanoid_claw_with_zero_stretch() {
    // --- Case A: 3-link generic chain vs capped cylinder SDF ---
    let finger_skel = Skeleton::new(
        "chain3",
        vec![
            Bone::new("base", None, Trs::IDENTITY),
            Bone::new(
                "link0",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            ),
            Bone::new(
                "link1",
                Some(1),
                Trs::from_translation(Vec3::new(0.04, 0.0, 0.0)),
            ),
            Bone::new(
                "link2",
                Some(2),
                Trs::from_translation(Vec3::new(0.03, 0.0, 0.0)),
            ),
        ],
    )
    .expect("chain3 skeleton");

    let frame = JointFrame {
        long_axis: Vec3::X,
        flex_axis: Vec3::Z,
        lateral_axis: Vec3::NEG_Y,
    };
    let specs: Vec<JointLimitSpec> = (1..=3u16)
        .map(|bone_idx| JointLimitSpec {
            bone_idx,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-1.8, 1.8],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.0, 0.0, 0.0],
        })
        .collect();
    let capsules = vec![
        BoneCapsuleSpec {
            bone_idx: 1,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.04, 0.0, 0.0),
            radius: 0.008,
        },
        BoneCapsuleSpec {
            bone_idx: 2,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.03, 0.0, 0.0),
            radius: 0.007,
        },
        BoneCapsuleSpec {
            bone_idx: 3,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.025, 0.0, 0.0),
            radius: 0.006,
        },
    ];
    // Cylinder placed underneath the straight chain so curling downwards penetrates it.
    let cylinder = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
            half_height: 0.08,
            radius: 0.032,
        })),
        rotation_xyzw: {
            let q = quat_from_axis_angle(Vec3::X, PI * 0.5);
            [
                f64::from(q.x),
                f64::from(q.y),
                f64::from(q.z),
                f64::from(q.w),
            ]
        },
        translation: [0.055, -0.025, 0.0],
    };

    let mut local_pose = finger_skel.bind_local_pose();
    let mut model_before = ModelPose::default();
    finger_skel.eval_model_pose(&local_pose, &mut model_before);
    let len01_before =
        (model_before.bones[2].translation - model_before.bones[1].translation).length();
    let len12_before =
        (model_before.bones[3].translation - model_before.bones[2].translation).length();

    // Start curled downward directly into the cylinder.
    let mut q = [-0.45_f32, -0.55, -0.55];
    let report = seat_chain_lever_arm_sdf(
        &finger_skel,
        &specs,
        &[],
        &capsules,
        &[],
        &cylinder,
        LeverArmSeatConfig {
            max_iters: 12,
            ..LeverArmSeatConfig::default()
        },
        &mut local_pose,
        &mut q,
    )
    .expect("seat finger chain");

    assert!(report.initial_max_sdf_penetration > 0.015);
    assert!(
        report.final_max_sdf_penetration < 0.002,
        "expected < 2mm residual penetration, got {:?}",
        report
    );

    let mut model_after = ModelPose::default();
    finger_skel.eval_model_pose(&local_pose, &mut model_after);
    let len01_after =
        (model_after.bones[2].translation - model_after.bones[1].translation).length();
    let len12_after =
        (model_after.bones[3].translation - model_after.bones[2].translation).length();
    assert!(
        (len01_after - len01_before).abs() < 1e-6,
        "zero bone stretch"
    );
    assert!(
        (len12_after - len12_before).abs() < 1e-6,
        "zero bone stretch"
    );

    // --- Case B: Non-humanoid 3-jaw radial claw vs sphere + inter-claw self-collision ---
    let mut claw_bones = vec![Bone::new("hub", None, Trs::IDENTITY)];
    for k in 0..3 {
        let ang = (k as f32) * (2.0 * PI / 3.0);
        let (s, c) = dmath::sin_cos(ang);
        let rot = quat_from_axis_angle(Vec3::Y, ang);
        claw_bones.push(Bone::new(
            format!("jaw_{k}"),
            Some(0),
            Trs::from_tr(Vec3::new(0.025 * c, 0.0, -0.025 * s), rot),
        ));
    }
    let claw_skel = Skeleton::new("radial_claw", claw_bones).expect("claw skeleton");
    let claw_specs: Vec<JointLimitSpec> = (1..=3u16)
        .map(|bone_idx| JointLimitSpec {
            bone_idx,
            frame: default_frame(),
            neutral_offset: claw_skel.bones()[bone_idx as usize].bind_local.rotation,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.0,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-2.4, 2.4],
            secondary_rad: [-2.4, 2.4],
            preferred_rad: [0.0, 0.0, 0.0],
        })
        .collect();
    let claw_caps: Vec<BoneCapsuleSpec> = (1..=3u16)
        .map(|bone_idx| BoneCapsuleSpec {
            bone_idx,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.05, 0.0, 0.0),
            radius: 0.012,
        })
        .collect();
    let self_pairs = [(1u16, 2u16), (1, 3), (2, 3)];
    let sphere = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.035 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 0.045, 0.0],
    };

    // Fold all 3 jaws inward past vertical so they penetrate both the sphere and one another.
    let q_init = [0.0_f32, 2.05, 0.0, 2.05, 0.0, 2.05];
    let mut pose_a = claw_skel.bind_local_pose();
    let mut q_a = q_init;
    let rep_a = seat_chain_lever_arm_sdf(
        &claw_skel,
        &claw_specs,
        &[],
        &claw_caps,
        &self_pairs,
        &sphere,
        LeverArmSeatConfig {
            max_iters: 14,
            ..LeverArmSeatConfig::default()
        },
        &mut pose_a,
        &mut q_a,
    )
    .expect("seat claw A");

    assert!(rep_a.initial_max_sdf_penetration > 0.01);
    assert!(rep_a.initial_max_self_penetration > 0.005);
    assert!(
        rep_a.final_max_sdf_penetration < 0.002 && rep_a.final_max_self_penetration < 0.002,
        "claw clearance failed: {rep_a:?}"
    );

    // Stateless determinism check: identical input yields bit-exact identical output.
    let mut pose_b = claw_skel.bind_local_pose();
    let mut q_b = q_init;
    let rep_b = seat_chain_lever_arm_sdf(
        &claw_skel,
        &claw_specs,
        &[],
        &claw_caps,
        &self_pairs,
        &sphere,
        LeverArmSeatConfig {
            max_iters: 14,
            ..LeverArmSeatConfig::default()
        },
        &mut pose_b,
        &mut q_b,
    )
    .expect("seat claw B");
    assert_eq!(rep_a, rep_b);
    for (va, vb) in q_a.iter().zip(q_b.iter()) {
        assert_eq!(va.to_bits(), vb.to_bits());
    }
}

#[test]
fn oracle7_windowed_smoothing_is_sign_flip_invariant_across_w_zero_seam() {
    // Continuous trajectory sweeping 140° -> 220° about Y (crosses w = 0 at 180°).
    let mut clean = Vec::new();
    for i in 0..17 {
        let deg = 140.0 + (i as f32) * 5.0;
        clean.push(quat_from_axis_angle(Vec3::Y, deg.to_radians()));
    }
    // Adversarially flip signs across arbitrary entries including index 0 and the seam.
    let mut flipped = clean.clone();
    for &idx in &[0usize, 2, 5, 7, 8, 9, 12, 16] {
        let q = flipped[idx];
        flipped[idx] = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
    }

    for kernel in [
        SmoothingKernel::Box,
        SmoothingKernel::Triangular,
        SmoothingKernel::Gaussian { sigma_samples: 1.5 },
    ] {
        for edge_mode in [WindowEdgeMode::Clamp, WindowEdgeMode::Reflect] {
            let cfg = WindowSmoothConfig {
                half_window: 3,
                kernel,
                edge_mode,
            };
            let out_clean = smooth_quat_window(&clean, cfg).expect("smooth clean");
            let out_flip = smooth_quat_window(&flipped, cfg).expect("smooth flipped");
            assert_eq!(out_clean.len(), clean.len());
            for (a, b) in out_clean.iter().zip(out_flip.iter()) {
                assert_eq!(a.x.to_bits(), b.x.to_bits());
                assert_eq!(a.y.to_bits(), b.y.to_bits());
                assert_eq!(a.z.to_bits(), b.z.to_bits());
                assert_eq!(a.w.to_bits(), b.w.to_bits());
            }
            for w in out_clean.windows(2) {
                assert!(
                    dot4(w[0], w[1]) >= 0.0,
                    "hemisphere continuity violated across seam"
                );
            }
        }
    }

    // Vec3 smoothing: constant preservation, spike attenuation, Clamp vs Reflect exact values, len=1.
    let constant = vec![Vec3::new(1.25, -2.5, 0.75); 9];
    let sm_const = smooth_vec3_window(
        &constant,
        WindowSmoothConfig {
            half_window: 3,
            kernel: SmoothingKernel::Gaussian { sigma_samples: 1.2 },
            edge_mode: WindowEdgeMode::Reflect,
        },
    )
    .expect("const vec3");
    for (a, b) in constant.iter().zip(sm_const.iter()) {
        assert!((*a - *b).length() < 1e-6);
    }

    // Clamp vs Reflect on [0, 3, 0] with half_window=1 Box:
    // Clamp at i=0: [0, 0, 3] / 3 = 1.0; Reflect at i=0: [3, 0, 3] / 3 = 2.0.
    let impulse = [Vec3::ZERO, Vec3::new(3.0, 0.0, 0.0), Vec3::ZERO];
    let clamp_out = smooth_vec3_window(
        &impulse,
        WindowSmoothConfig {
            half_window: 1,
            kernel: SmoothingKernel::Box,
            edge_mode: WindowEdgeMode::Clamp,
        },
    )
    .expect("clamp impulse");
    let refl_out = smooth_vec3_window(
        &impulse,
        WindowSmoothConfig {
            half_window: 1,
            kernel: SmoothingKernel::Box,
            edge_mode: WindowEdgeMode::Reflect,
        },
    )
    .expect("reflect impulse");
    assert!((clamp_out[0].x - 1.0).abs() < 1e-6);
    assert!((refl_out[0].x - 2.0).abs() < 1e-6);

    // len == 1 with half_window > len must not panic, and -0.0 canonicalizes at half_window=0.
    let single = smooth_vec3_window(
        &[Vec3::new(-0.0, 1.0, -0.0)],
        WindowSmoothConfig {
            half_window: 4,
            kernel: SmoothingKernel::Triangular,
            edge_mode: WindowEdgeMode::Reflect,
        },
    )
    .expect("single reflect");
    assert_eq!(single[0].x.to_bits(), 0.0_f32.to_bits());
}

#[test]
fn negative_validation_matrix_rejects_all_malformed_inputs_with_e_anim() {
    let assert_e_anim = |res: Result<(), scrim_core::Error>, ctx: &str| {
        let err = res.expect_err(ctx);
        assert_eq!(err.code, "E-ANIM", "{ctx}: unexpected error {err}");
    };

    let valid = JointLimitSpec {
        bone_idx: 0,
        frame: default_frame(),
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-0.5, 0.5],
        secondary_rad: [-0.5, 0.5],
        preferred_rad: [0.0, 0.0, 0.0],
    };

    // Out-of-bounds bone, left-handed frame, non-unit neutral, inverted range.
    assert_e_anim(valid.validate(0), "oob bone");
    let mut bad = valid;
    bad.frame.lateral_axis = Vec3::NEG_Z;
    assert_e_anim(bad.validate(1), "left-handed frame");
    bad = valid;
    bad.neutral_offset = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
    assert_e_anim(bad.validate(1), "non-unit neutral");
    bad = valid;
    bad.primary_rad = [0.5, -0.5];
    assert_e_anim(bad.validate(1), "inverted primary_rad");
    bad = valid;
    bad.kind = JointAxisKind::Condyloid2 {
        abd_narrow_k: 1.2,
        abd_neutral_flex_rad: 0.0,
    };
    assert_e_anim(bad.validate(1), "abd_narrow_k > 1");
    bad = valid;
    bad.kind = JointAxisKind::Condyloid2 {
        abd_narrow_k: 0.5,
        abd_neutral_flex_rad: 0.9,
    };
    assert_e_anim(bad.validate(1), "abd_neutral_flex_rad outside primary_rad");
    bad = valid;
    bad.kind = JointAxisKind::ObliqueSaddle2 {
        axis_1: Vec3::Y,
        axis_2: Vec3::new(0.0, 0.99, 0.14106736),
        diag_slab: None,
    };
    assert_e_anim(bad.validate(1), "collinear oblique axes");
    bad = valid;
    bad.kind = JointAxisKind::ObliqueSaddle2 {
        axis_1: Vec3::Y,
        axis_2: Vec3::Z,
        diag_slab: Some([1.0, 1.0, 2.0, 3.0]),
    };
    assert_e_anim(bad.validate(1), "empty Box ∩ Slab");
    assert_e_anim(
        valid
            .project_local_rotation(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0))
            .map(|_| ()),
        "zero quat project",
    );

    // Coupling limits: duplicate bone, > MAX_ACTIVE_DOFS, > MAX_COUPLING_ROWS, self-ref, unsorted terms, oob pad.
    assert_e_anim(
        validate_coupling_system(&[valid, valid], &[], 2).map(|_| ()),
        "dup bone",
    );
    let too_many_specs: Vec<JointLimitSpec> = (0..=(MAX_ACTIVE_DOFS as u16))
        .map(|bone_idx| JointLimitSpec { bone_idx, ..valid })
        .collect();
    assert_e_anim(
        validate_coupling_system(&too_many_specs, &[], MAX_ACTIVE_DOFS + 2).map(|_| ()),
        "> MAX_ACTIVE_DOFS",
    );
    let two_specs = [
        JointLimitSpec {
            bone_idx: 0,
            ..valid
        },
        JointLimitSpec {
            bone_idx: 1,
            ..valid
        },
    ];
    let too_many_rows: Vec<LinearJointCoupling> = (0..=MAX_COUPLING_ROWS)
        .map(|_| LinearJointCoupling {
            dst: (1, 0),
            bias_rad: 0.0,
            terms: vec![((0, 0), 0.5)],
            weight: 1.0,
            mode: CouplingMode::Hard,
        })
        .collect();
    assert_e_anim(
        validate_coupling_system(&two_specs, &too_many_rows, 2).map(|_| ()),
        "> MAX_COUPLING_ROWS",
    );
    assert_e_anim(
        validate_coupling_system(
            &two_specs,
            &[LinearJointCoupling {
                dst: (0, 0),
                bias_rad: 0.0,
                terms: vec![((0, 0), 1.0)],
                weight: 1.0,
                mode: CouplingMode::Hard,
            }],
            2,
        )
        .map(|_| ()),
        "self-ref coupling",
    );
    let three_specs = [
        JointLimitSpec {
            bone_idx: 0,
            ..valid
        },
        JointLimitSpec {
            bone_idx: 1,
            ..valid
        },
        JointLimitSpec {
            bone_idx: 2,
            ..valid
        },
    ];
    assert_e_anim(
        validate_coupling_system(
            &three_specs,
            &[LinearJointCoupling {
                dst: (2, 0),
                bias_rad: 0.0,
                terms: vec![((1, 0), 0.5), ((0, 0), 0.5)],
                weight: 1.0,
                mode: CouplingMode::Hard,
            }],
            3,
        )
        .map(|_| ()),
        "unsorted coupling terms",
    );
    let map = BTreeMap::from([((0u16, 0u8), 0usize), ((1, 0), 1)]);
    let pad_coupling = LinearJointCoupling {
        dst: (1, 0),
        bias_rad: 0.0,
        terms: vec![((0, 0), 0.5)],
        weight: 1.0,
        mode: CouplingMode::UnilateralContactOverride {
            override_pad: 2,
            blocked_weight_fraction: 0.1,
        },
    };
    assert_e_anim(
        coupling_residual_and_weight(&pad_coupling, &map, &[0.5, 0.1], &[0.0, 0.0]).map(|_| ()),
        "oob override_pad",
    );

    // Capsule fit & smoothing validation errors.
    assert_e_anim(
        fit_capsule_from_samples(Vec3::ZERO, Vec3::ZERO, &[Vec3::X], 0.9, 0.0, 1, 0.01).map(|_| ()),
        "zero axis",
    );
    assert_e_anim(
        fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &[Vec3::X], 0.0, 0.0, 1, 0.01).map(|_| ()),
        "radius_quantile == 0",
    );
    assert_e_anim(
        fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &[Vec3::X], 0.9, 0.5, 1, 0.01).map(|_| ()),
        "axial_trim_quantile == 0.5",
    );
    assert_e_anim(
        smooth_vec3_window(
            &[Vec3::ZERO],
            WindowSmoothConfig {
                half_window: MAX_SMOOTH_HALF_WINDOW + 1,
                kernel: SmoothingKernel::Box,
                edge_mode: WindowEdgeMode::Clamp,
            },
        )
        .map(|_| ()),
        "> MAX_SMOOTH_HALF_WINDOW",
    );
    assert_e_anim(
        smooth_quat_window(
            &[Quat::IDENTITY],
            WindowSmoothConfig {
                half_window: 1,
                kernel: SmoothingKernel::Gaussian { sigma_samples: 0.0 },
                edge_mode: WindowEdgeMode::Clamp,
            },
        )
        .map(|_| ()),
        "sigma <= 0",
    );

    // Lever-arm config & self-collision validation errors.
    let skel = Skeleton::new(
        "s2",
        vec![
            Bone::new("b0", None, Trs::IDENTITY),
            Bone::new("b1", Some(0), Trs::from_translation(Vec3::X)),
        ],
    )
    .expect("s2");
    let mut lp: LocalPose = skel.bind_local_pose();
    let mut q = [0.0_f32];
    let sdf = SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.1 });
    assert_e_anim(
        seat_chain_lever_arm_sdf(
            &skel,
            &[JointLimitSpec {
                bone_idx: 1,
                ..valid
            }],
            &[],
            &[],
            &[],
            &sdf,
            LeverArmSeatConfig {
                max_iters: MAX_LEVER_ARM_ITERS + 1,
                ..LeverArmSeatConfig::default()
            },
            &mut lp,
            &mut q,
        )
        .map(|_| ()),
        "> MAX_LEVER_ARM_ITERS",
    );
    assert_e_anim(
        seat_chain_lever_arm_sdf(
            &skel,
            &[JointLimitSpec {
                bone_idx: 1,
                ..valid
            }],
            &[],
            &[],
            &[(1, 0)],
            &sdf,
            LeverArmSeatConfig::default(),
            &mut lp,
            &mut q,
        )
        .map(|_| ()),
        "unordered self_collision pair a >= b",
    );

    // Non-uniform bone scale, oversized capsule radius, and oob override_pad in seat_chain_lever_arm_sdf.
    let mut non_uniform_lp = skel.bind_local_pose();
    non_uniform_lp.bones[1].scale = Vec3::new(1.0, 2.0, 1.0);
    assert_e_anim(
        seat_chain_lever_arm_sdf(
            &skel,
            &[JointLimitSpec {
                bone_idx: 1,
                ..valid
            }],
            &[],
            &[],
            &[],
            &sdf,
            LeverArmSeatConfig::default(),
            &mut non_uniform_lp,
            &mut q,
        )
        .map(|_| ()),
        "non-uniform scale rejected",
    );
    assert_e_anim(
        seat_chain_lever_arm_sdf(
            &skel,
            &[JointLimitSpec {
                bone_idx: 1,
                ..valid
            }],
            &[],
            &[BoneCapsuleSpec {
                bone_idx: 1,
                local_a: Vec3::ZERO,
                local_b: Vec3::X,
                radius: 1e6,
            }],
            &[],
            &sdf,
            LeverArmSeatConfig::default(),
            &mut lp,
            &mut q,
        )
        .map(|_| ()),
        "capsule radius > MAX_ANIM_COORD rejected",
    );
    let mut q2 = [0.0_f32, 0.0];
    assert_e_anim(
        seat_chain_lever_arm_sdf(
            &skel,
            &[
                JointLimitSpec {
                    bone_idx: 0,
                    ..valid
                },
                JointLimitSpec {
                    bone_idx: 1,
                    ..valid
                },
            ],
            &[LinearJointCoupling {
                dst: (1, 0),
                bias_rad: 0.0,
                terms: vec![((0, 0), 0.5)],
                weight: 1.0,
                mode: CouplingMode::UnilateralContactOverride {
                    override_pad: 0,
                    blocked_weight_fraction: 0.05,
                },
            }],
            &[],
            &[],
            &sdf,
            LeverArmSeatConfig::default(),
            &mut lp,
            &mut q2,
        )
        .map(|_| ()),
        "oob override_pad for empty capsules rejected",
    );

    // Additional P2 negative coverage: fit_capsule_from_samples & coupling_residual_and_weight.
    assert_e_anim(
        fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &[Vec3::X], 0.9, 0.0, 0, 0.01).map(|_| ()),
        "min_samples == 0",
    );
    assert_e_anim(
        fit_capsule_from_samples(
            Vec3::ZERO,
            Vec3::X,
            &[Vec3::new(f32::NAN, 0.0, 0.0)],
            0.9,
            0.0,
            1,
            0.01,
        )
        .map(|_| ()),
        "non-finite sample",
    );
    assert_e_anim(
        fit_capsule_from_samples(Vec3::ZERO, Vec3::X, &[Vec3::X], 0.9, 0.0, 1, 0.0).map(|_| ()),
        "min_radius <= 0",
    );
    assert_e_anim(
        fit_capsule_from_samples(
            Vec3::new(f32::MAX, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            &[Vec3::new(f32::MAX, f32::MAX, 0.0)],
            1.0,
            0.0,
            1,
            0.01,
        )
        .map(|_| ()),
        "f32::MAX overflow in fit_capsule_from_samples",
    );
    assert_e_anim(
        coupling_residual_and_weight(&pad_coupling, &map, &[0.5, 0.1], &[0.0, 0.0, 1.2])
            .map(|_| ()),
        "pad_engagement > 1.0",
    );
    assert_e_anim(
        coupling_residual_and_weight(&pad_coupling, &map, &[0.5, 0.1], &[0.0, 0.0, f32::NAN])
            .map(|_| ()),
        "pad_engagement NaN",
    );
}

#[test]
fn pass1_adversarial_regressions_slab_narrowing_override_pad_and_180_smoothing() {
    let frame = default_frame();

    // 1. P1 #1: near-tangent slab outside box_max by 2.3e-10 must be rejected by validate(),
    // while exact corner-tangent slab projects cleanly to the corner [0.001, 0.001].
    let impossible_slab = JointLimitSpec {
        bone_idx: 0,
        frame,
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::ObliqueSaddle2 {
            axis_1: Vec3::Y,
            axis_2: Vec3::Z,
            diag_slab: Some([1.0, 1.0, 0.002_f32.next_up(), 0.01_f32]),
        },
        primary_rad: [0.0, 0.001_f32],
        secondary_rad: [0.0, 0.001_f32],
        preferred_rad: [0.0; 3],
    };
    assert_eq!(impossible_slab.validate(1).unwrap_err().code, "E-ANIM");

    let exact_corner_slab = JointLimitSpec {
        kind: JointAxisKind::ObliqueSaddle2 {
            axis_1: Vec3::Y,
            axis_2: Vec3::Z,
            diag_slab: Some([1.0, 1.0, 0.002_f32, 0.01_f32]),
        },
        ..impossible_slab
    };
    exact_corner_slab
        .validate(1)
        .expect("exact corner tangent valid");
    let proj_corner = exact_corner_slab.clamp_q([0.0, 0.0, 0.0]);
    assert!(
        (proj_corner[0] - 0.001_f32).abs() < 1e-6 && (proj_corner[1] - 0.001_f32).abs() < 1e-6,
        "expected corner [0.001, 0.001], got {proj_corner:?}"
    );

    // 2. P2 #1 & P2 #7: offset secondary_rad excluding 0.0 never exits [0.2, 0.6],
    // and SphericalSwingTwist3 honors abd_narrow_k > 0.
    let offset_condyloid = JointLimitSpec {
        bone_idx: 0,
        frame,
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Condyloid2 {
            abd_narrow_k: 0.5,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [0.0, 1.0],
        secondary_rad: [0.2, 0.6],
        preferred_rad: [0.0, 0.2, 0.0],
    };
    let cl_off = offset_condyloid.clamp_q([1.0, 0.6, 0.0]);
    assert!(
        cl_off[1] >= 0.2 - 1e-6 && cl_off[1] <= 0.4 + 1e-6,
        "offset narrowed bound escaped secondary_rad: {cl_off:?}"
    );

    let narrow_sph = JointLimitSpec {
        bone_idx: 0,
        frame,
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::SphericalSwingTwist3 {
            twist_rad: [-0.8, 0.8],
            abd_narrow_k: 0.5,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [0.0, 1.0],
        secondary_rad: [-0.6, 0.6],
        preferred_rad: [0.0; 3],
    };
    let cl_sph = narrow_sph.clamp_q([1.0, 0.6, 1.5]);
    assert!((cl_sph[1] - 0.3).abs() < 1e-5 && (cl_sph[2] - 0.8).abs() < 1e-5);

    // 3. P2 #7: coupling_residual_and_weight Hard & UnilateralAtLeast.
    let map = BTreeMap::from([((0u16, 0u8), 0usize), ((1, 0), 1)]);
    let hard_c = LinearJointCoupling {
        dst: (1, 0),
        bias_rad: 0.1,
        terms: vec![((0, 0), 0.5)],
        weight: 3.0,
        mode: CouplingMode::Hard,
    };
    let (rh, wh) = coupling_residual_and_weight(&hard_c, &map, &[1.0, 0.9], &[]).unwrap();
    assert!((rh - 0.3).abs() < 1e-6 && (wh - 3.0).abs() < 1e-12);
    let uni_c = LinearJointCoupling {
        mode: CouplingMode::UnilateralAtLeast,
        ..hard_c
    };
    let (ru_pos, wu_pos) = coupling_residual_and_weight(&uni_c, &map, &[1.0, 0.9], &[]).unwrap();
    let (ru_neg, wu_neg) = coupling_residual_and_weight(&uni_c, &map, &[1.0, 0.2], &[]).unwrap();
    assert!(ru_pos > 0.0 && wu_pos == 0.0);
    assert!(ru_neg < 0.0 && (wu_neg - 3.0).abs() < 1e-12);

    // 4. P1 #2: seat_chain_lever_arm_sdf honors distal override_pad & blocked_weight_fraction.
    let skel = Skeleton::new(
        "override_chain",
        vec![
            Bone::new("base", None, Trs::IDENTITY),
            Bone::new("prox", Some(0), Trs::IDENTITY),
            Bone::new(
                "mid",
                Some(1),
                Trs::from_translation(Vec3::new(0.05, 0.0, 0.0)),
            ),
            Bone::new(
                "tip",
                Some(2),
                Trs::from_translation(Vec3::new(0.05, 0.0, 0.0)),
            ),
        ],
    )
    .expect("override_chain");
    let hinge_frame = JointFrame {
        long_axis: Vec3::X,
        flex_axis: Vec3::Z,
        lateral_axis: Vec3::NEG_Y,
    };
    let specs: Vec<JointLimitSpec> = (1..=3u16)
        .map(|bone_idx| JointLimitSpec {
            bone_idx,
            frame: hinge_frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-1.5, 1.5],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.0; 3],
        })
        .collect();
    // Capsule 0 = mid (bone 2), Capsule 1 = tip (bone 3).
    // Only the tip penetrates a sphere at x=0.125; coupling drives mid (bone 2) with override_pad = 1 (tip!).
    let capsules = vec![
        BoneCapsuleSpec {
            bone_idx: 2,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.04, 0.0, 0.0),
            radius: 0.005,
        },
        BoneCapsuleSpec {
            bone_idx: 3,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.04, 0.0, 0.0),
            radius: 0.005,
        },
    ];
    let coupling_override = vec![LinearJointCoupling {
        dst: (2, 0),
        bias_rad: 0.0,
        terms: vec![((1, 0), 1.0)],
        weight: 1.0,
        mode: CouplingMode::UnilateralContactOverride {
            override_pad: 1,
            blocked_weight_fraction: 0.0,
        },
    }];
    // Sphere positioned strictly under the tip capsule (bone 3, at ~[0.099, 0.068]) while mid (bone 2) stays clear.
    // Positive mid rotation lifts the tip UP and OUT of the sphere, cleanly separating eta=0.0 vs eta=0.5 vs free-space!
    let tip_blocker = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.02 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.099, 0.048, 0.0],
    };
    let far_sphere = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.02 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [5.0, 5.0, 0.0],
    };
    let coupling_eta_half = vec![LinearJointCoupling {
        mode: CouplingMode::UnilateralContactOverride {
            override_pad: 1,
            blocked_weight_fraction: 0.5,
        },
        ..coupling_override[0].clone()
    }];
    let cfg1 = LeverArmSeatConfig {
        max_iters: 1,
        step_damping: 0.2,
        max_step_rad: 0.05,
        ..LeverArmSeatConfig::default()
    };

    // (a) Blocked tip with eta = 0.0: distal override suppresses coupling completely (only small lever-arm step <= 0.05).
    let mut lp_ov0 = skel.bind_local_pose();
    let mut q_ov0 = [0.6_f32, 0.0, 0.0];
    let rep_ov0 = seat_chain_lever_arm_sdf(
        &skel,
        &specs,
        &coupling_override,
        &capsules,
        &[],
        &tip_blocker,
        cfg1,
        &mut lp_ov0,
        &mut q_ov0,
    )
    .expect("override eta=0");
    assert!(rep_ov0.initial_max_sdf_penetration > 0.002);
    assert!(
        q_ov0[1] <= 0.06,
        "eta=0.0 should suppress mid coupling when tip penetrates: q_ov0={q_ov0:?}"
    );

    // (b) Blocked tip with eta = 0.5: coupling pulls mid halfway (~0.3) before seating.
    let mut lp_ov5 = skel.bind_local_pose();
    let mut q_ov5 = [0.6_f32, 0.0, 0.0];
    seat_chain_lever_arm_sdf(
        &skel,
        &specs,
        &coupling_eta_half,
        &capsules,
        &[],
        &tip_blocker,
        cfg1,
        &mut lp_ov5,
        &mut q_ov5,
    )
    .expect("override eta=0.5");
    assert!(
        (q_ov5[1] - 0.3).abs() < 0.06,
        "eta=0.5 should pull mid halfway (~0.3): q_ov5={q_ov5:?}"
    );

    // (c) Unblocked tip in free space with eta = 0.0: full unilateral coupling pulls mid to 0.6.
    let mut lp_free = skel.bind_local_pose();
    let mut q_free = [0.6_f32, 0.0, 0.0];
    seat_chain_lever_arm_sdf(
        &skel,
        &specs,
        &coupling_override,
        &capsules,
        &[],
        &far_sphere,
        cfg1,
        &mut lp_free,
        &mut q_free,
    )
    .expect("free space override");
    assert!(
        (q_free[1] - 0.6).abs() < 1e-5,
        "unblocked override should pull mid fully to 0.6: q_free={q_free:?}"
    );

    // 5. P1 #3: exact 180° consecutive step (dot4 == 0.0) sign-flip invariance in smooth_quat_window.
    let s_clean = [Quat::IDENTITY, Quat::from_xyzw(0.0, 1.0, 0.0, 0.0)];
    let s_flip = [Quat::IDENTITY, Quat::from_xyzw(0.0, -1.0, 0.0, 0.0)];
    let cfg = WindowSmoothConfig {
        half_window: 1,
        kernel: SmoothingKernel::Box,
        edge_mode: WindowEdgeMode::Clamp,
    };
    let o_clean = smooth_quat_window(&s_clean, cfg).expect("clean 180");
    let o_flip = smooth_quat_window(&s_flip, cfg).expect("flip 180");
    for (a, b) in o_clean.iter().zip(o_flip.iter()) {
        assert_eq!(a.x.to_bits(), b.x.to_bits());
        assert_eq!(a.y.to_bits(), b.y.to_bits());
        assert_eq!(a.z.to_bits(), b.z.to_bits());
        assert_eq!(a.w.to_bits(), b.w.to_bits());
    }
}

#[test]
fn apply_q_to_pose_replays_mixed_dofs_flexion_splay_and_fails_atomically() {
    let assert_e_anim = |res: Result<(), scrim_core::Error>, ctx: &str| {
        let err = res.expect_err(ctx);
        assert_eq!(err.code, "E-ANIM", "{ctx}: {err:?}");
    };

    let r_root = normalize4(quat_from_axis_angle(Vec3::Y, 0.35));
    let r_spacer = normalize4(quat_from_axis_angle(Vec3::Z, -0.42));
    let r_branch = normalize4(quat_from_axis_angle(Vec3::X, 0.27));

    let skel = Skeleton::new(
        "mixed_playback",
        vec![
            Bone {
                name: "root".to_string(),
                parent: None,
                bind_local: Trs {
                    translation: Vec3::new(0.2, 1.0, -0.1),
                    rotation: r_root,
                    scale: Vec3::new(1.1, 0.9, 1.05),
                },
            },
            Bone {
                name: "base_2dof".to_string(),
                parent: Some(0),
                bind_local: Trs {
                    translation: Vec3::new(0.15, 0.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(1.0, 1.2, 0.85),
                },
            },
            Bone {
                name: "untouched_spacer".to_string(),
                parent: Some(1),
                bind_local: Trs {
                    translation: Vec3::new(0.12, 0.03, 0.0),
                    rotation: r_spacer,
                    scale: Vec3::new(0.95, 1.05, 1.0),
                },
            },
            Bone {
                name: "hinge_1dof".to_string(),
                parent: Some(2),
                bind_local: Trs {
                    translation: Vec3::new(0.10, 0.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(1.0, 0.9, 1.15),
                },
            },
            Bone {
                name: "untouched_branch".to_string(),
                parent: Some(0),
                bind_local: Trs {
                    translation: Vec3::new(-0.08, 0.04, 0.06),
                    rotation: r_branch,
                    scale: Vec3::new(1.02, 0.98, 1.0),
                },
            },
            Bone {
                name: "thumb_3dof".to_string(),
                parent: Some(4),
                bind_local: Trs {
                    translation: Vec3::new(0.09, -0.02, 0.05),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(0.88, 1.12, 0.96),
                },
            },
        ],
    )
    .expect("valid 6-bone mixed skeleton");

    // Non-consecutive constrained bone indices: 1 (2-DOF Condyloid2), 3 (1-DOF Hinge1),
    // 5 (3-DOF SphericalSwingTwist3) => 6 total active DOFs.
    let spec_base = JointLimitSpec {
        bone_idx: 1,
        frame: default_frame(),
        neutral_offset: normalize4(quat_from_axis_angle(Vec3::X, 0.15)),
        kind: JointAxisKind::Condyloid2 {
            abd_narrow_k: 0.75,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [-0.2, 1.6],
        secondary_rad: [-0.6, 0.6],
        preferred_rad: [0.0, 0.0, 0.0],
    };
    let spec_hinge = JointLimitSpec {
        bone_idx: 3,
        frame: default_frame(),
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [0.0, 1.8],
        secondary_rad: [0.0, 0.0],
        preferred_rad: [0.0, 0.0, 0.0],
    };
    let spec_thumb = JointLimitSpec {
        bone_idx: 5,
        frame: rotated_frame(quat_from_axis_angle(Vec3::Z, 0.25)),
        neutral_offset: normalize4(quat_from_axis_angle(Vec3::Y, -0.2)),
        kind: JointAxisKind::SphericalSwingTwist3 {
            twist_rad: [-0.7, 0.7],
            abd_narrow_k: 0.5,
            abd_neutral_flex_rad: 0.0,
        },
        primary_rad: [-0.4, 1.2],
        secondary_rad: [-0.5, 0.5],
        preferred_rad: [0.0, 0.0, 0.0],
    };
    let specs = [spec_base, spec_hinge, spec_thumb];

    // Blend two poses: pose A has deep flexion with zero splay, pose B has extended fingers
    // with wide splay. Their blend lands at high flexion + wide splay, which MUST be narrowed
    // by Condyloid2's flexion-dependent splay limit.
    let q_a = [1.5_f32, 0.0, 1.4, 1.0, 0.0, 0.3];
    let q_b = [0.9_f32, 0.6, 0.2, 0.8, 0.5, 0.9]; // note q_b[5]=0.9 exceeds twist max 0.7
    let alpha = 0.6_f32;
    let mut q_blended = [0.0_f32; 6];
    for i in 0..6 {
        q_blended[i] = q_a[i] * (1.0 - alpha) + q_b[i] * alpha;
    }
    // Over-splay the blended secondary coordinate to prove flexion-dependent narrowing engages.
    q_blended[1] = 0.55;

    let mut q_expected = q_blended;
    apply_couplings_q(&specs, &[], skel.bone_count(), &mut q_expected)
        .expect("empty-coupling projection");
    // At flex ~1.14 / 1.6 with k=0.75, narrowed max splay is ~0.6 * (1 - 0.75 * 1.14/1.6) ~ 0.28 < 0.55.
    assert!(
        q_expected[1] < 0.35 && q_expected[1] > 0.15,
        "flexion-dependent splay narrowing must engage: q_expected={q_expected:?}"
    );

    let initial_local = skel.bind_local_pose();
    let mut local_pose = initial_local.clone();
    let mut model_pose = ModelPose::default();
    let mut q_live = q_blended;

    apply_q_to_pose(
        &skel,
        &specs,
        &[],
        &mut q_live,
        &mut local_pose,
        &mut model_pose,
    )
    .expect("apply_q_to_pose with empty couplings");

    // 1. Projected coordinates match apply_couplings_q(..., &[], ...) bit-for-bit.
    for i in 0..6 {
        assert_eq!(q_live[i].to_bits(), q_expected[i].to_bits());
    }

    // 2. Controlled bone rotations match individual specs; untouched bones & all translations/scales survive bit-for-bit.
    let expected_r1 = spec_base.eval_local_rotation([q_live[0], q_live[1], 0.0]);
    let expected_r3 = spec_hinge.eval_local_rotation([q_live[2], 0.0, 0.0]);
    let expected_r5 = spec_thumb.eval_local_rotation([q_live[3], q_live[4], q_live[5]]);
    assert_eq!(local_pose.bones[1].rotation, expected_r1);
    assert_eq!(local_pose.bones[3].rotation, expected_r3);
    assert_eq!(local_pose.bones[5].rotation, expected_r5);

    for untouched in [0_usize, 2, 4] {
        assert_eq!(local_pose.bones[untouched], initial_local.bones[untouched]);
    }
    for i in 0..skel.bone_count() {
        assert_eq!(
            local_pose.bones[i].translation,
            initial_local.bones[i].translation
        );
        assert_eq!(local_pose.bones[i].scale, initial_local.bones[i].scale);
    }

    // 3. ModelPose matches independent Skeleton::eval_model_pose bit-for-bit.
    let mut expected_model = ModelPose::default();
    skel.eval_model_pose(&local_pose, &mut expected_model);
    assert_eq!(model_pose, expected_model);

    // 4. Non-empty LinearJointCoupling (bone 3 hinge tracks 0.8 * bone 1 flexion).
    let couplings = [LinearJointCoupling {
        dst: (3, 0),
        bias_rad: 0.0,
        terms: vec![((1, 0), 0.8)],
        weight: 1.0,
        mode: CouplingMode::Hard,
    }];
    let mut q_coupled = q_blended;
    let mut local_coupled = initial_local.clone();
    let mut model_coupled = ModelPose::default();
    apply_q_to_pose(
        &skel,
        &specs,
        &couplings,
        &mut q_coupled,
        &mut local_coupled,
        &mut model_coupled,
    )
    .expect("apply_q_to_pose with hard coupling");
    assert!((q_coupled[2] - 0.8 * q_coupled[0]).abs() < 1e-6);
    assert_eq!(
        local_coupled.bones[3].rotation,
        spec_hinge.eval_local_rotation([q_coupled[2], 0.0, 0.0])
    );

    // 5. Empty specs/q succeeds cleanly and evaluates FK.
    let mut empty_q: [f32; 0] = [];
    let mut local_empty = initial_local.clone();
    let mut model_empty = ModelPose::default();
    apply_q_to_pose(
        &skel,
        &[],
        &[],
        &mut empty_q,
        &mut local_empty,
        &mut model_empty,
    )
    .expect("empty specs");
    assert_eq!(local_empty, initial_local);
    let mut expected_bind_model = ModelPose::default();
    skel.eval_model_pose(&initial_local, &mut expected_bind_model);
    assert_eq!(model_empty, expected_bind_model);

    // 5b. Non-monotonic unique spec order ([5, 1, 3]) produces bit-identical local & model poses.
    let specs_reordered = [spec_thumb, spec_base, spec_hinge];
    let mut q_reordered = [
        q_blended[3],
        q_blended[4],
        q_blended[5],
        q_blended[0],
        q_blended[1],
        q_blended[2],
    ];
    let mut local_reordered = initial_local.clone();
    let mut model_reordered = ModelPose::default();
    apply_q_to_pose(
        &skel,
        &specs_reordered,
        &[],
        &mut q_reordered,
        &mut local_reordered,
        &mut model_reordered,
    )
    .expect("non-monotonic specs");
    assert_eq!(local_reordered, local_pose);
    assert_eq!(model_reordered, model_pose);

    // 6. Strict atomicity on every malformed input: q, local_pose, and model_pose stay unchanged.
    let saved_local = local_pose.clone();
    let saved_model = model_pose.clone();

    // (a) Wrong q length (short & long)
    let mut q_short = [0.1_f32; 5];
    let q_short_orig = q_short;
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs,
            &[],
            &mut q_short,
            &mut local_pose,
            &mut model_pose,
        ),
        "short q",
    );
    assert_eq!(q_short, q_short_orig);
    assert_eq!(local_pose, saved_local);
    assert_eq!(model_pose, saved_model);

    let mut q_long = [0.1_f32; 7];
    let q_long_orig = q_long;
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs,
            &[],
            &mut q_long,
            &mut local_pose,
            &mut model_pose,
        ),
        "long q",
    );
    assert_eq!(q_long, q_long_orig);
    assert_eq!(local_pose, saved_local);
    assert_eq!(model_pose, saved_model);

    // (b) Non-finite q (NaN and +inf)
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut q_bad = [0.2_f32; 6];
        q_bad[4] = bad_val;
        assert_e_anim(
            apply_q_to_pose(
                &skel,
                &specs,
                &[],
                &mut q_bad,
                &mut local_pose,
                &mut model_pose,
            ),
            "non-finite q",
        );
        assert_eq!(q_bad[0], 0.2_f32);
        assert_eq!(q_bad[4].to_bits(), bad_val.to_bits());
        assert_eq!(local_pose, saved_local);
        assert_eq!(model_pose, saved_model);
    }

    // (c) Out-of-bounds bone index & duplicate bone index
    let mut specs_oob = specs;
    specs_oob[2].bone_idx = 99;
    let mut q_ok = [0.2_f32; 6];
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs_oob,
            &[],
            &mut q_ok,
            &mut local_pose,
            &mut model_pose,
        ),
        "oob bone_idx",
    );
    assert_eq!(q_ok, [0.2_f32; 6]);
    assert_eq!(local_pose, saved_local);
    assert_eq!(model_pose, saved_model);

    let specs_dup = [spec_base, spec_base];
    let mut q_dup = [0.2_f32; 4];
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs_dup,
            &[],
            &mut q_dup,
            &mut local_pose,
            &mut model_pose,
        ),
        "duplicate bone_idx",
    );
    assert_eq!(q_dup, [0.2_f32; 4]);
    assert_eq!(local_pose, saved_local);
    assert_eq!(model_pose, saved_model);

    // (d) Mismatched local_pose length & non-finite bone transform in local_pose
    let mut short_local = LocalPose {
        bones: initial_local.bones[..3].to_vec(),
    };
    let short_local_orig = short_local.clone();
    let mut q_mut = [0.9_f32; 6]; // intentionally out-of-range for splay so mutation would be visible
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs,
            &[],
            &mut q_mut,
            &mut short_local,
            &mut model_pose,
        ),
        "short local_pose",
    );
    assert_eq!(q_mut, [0.9_f32; 6]);
    assert_eq!(short_local, short_local_orig);
    assert_eq!(model_pose, saved_model);

    let mut nan_local = initial_local.clone();
    nan_local.bones[2].translation.x = f32::NAN;
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs,
            &[],
            &mut q_mut,
            &mut nan_local,
            &mut model_pose,
        ),
        "NaN local_pose",
    );
    assert_eq!(q_mut, [0.9_f32; 6]);
    assert_eq!(model_pose, saved_model);

    // (e) Invalid coupling referencing inactive bone 2
    let bad_coupling = [LinearJointCoupling {
        dst: (2, 0),
        bias_rad: 0.0,
        terms: vec![((1, 0), 0.5)],
        weight: 1.0,
        mode: CouplingMode::Hard,
    }];
    assert_e_anim(
        apply_q_to_pose(
            &skel,
            &specs,
            &bad_coupling,
            &mut q_mut,
            &mut local_pose,
            &mut model_pose,
        ),
        "inactive coupling dst",
    );
    assert_eq!(q_mut, [0.9_f32; 6]);
    assert_eq!(local_pose, saved_local);
    assert_eq!(model_pose, saved_model);
}
