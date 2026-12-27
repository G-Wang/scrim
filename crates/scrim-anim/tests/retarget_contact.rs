#![forbid(unsafe_code)]

use std::f32::consts::PI;

use scrim_anim::{
    AnimClip, AttachmentSampleSphere, Bone, BoneCapsuleSpec, BoneTrack, ContactPadSpec,
    ContactSolverConfig, CouplingMode, DEFAULT_STITCH_DOT_TOL, JointAxisKind, JointFrame,
    JointLimitSpec, Keyframe, LeverArmSeatConfig, LinearJointCoupling, LocalPose, MAX_CONTACT_PADS,
    MAX_FRICTION_ITERS, MAX_LM_ITERS, ModelPose, MotionAnalyzer, MotionFrame, PadContactDiagnostic,
    Skeleton, Trs, check_clip_stitch_continuity, evaluate_contact_objective,
    evaluate_ferrari_canny_epsilon, require_chain_bones, sample_quarter_frame_contacts,
    solve_friction_cone_forces, solve_multi_contact_lm,
};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::sdf::{SdfNode, SdfPrimitive};
use scrim_math::spatial::{normalize4, quat_from_axis_angle, quat_from_rotation_x, quat_mul};

fn finger_frame() -> JointFrame {
    // long (+Y) × flex (+X) = lateral (-Z); positive flex curls +Y toward +Z (palmward).
    JointFrame {
        long_axis: Vec3::Y,
        flex_axis: Vec3::X,
        lateral_axis: Vec3::NEG_Z,
    }
}

struct HandRig {
    skeleton: Skeleton,
    specs: Vec<JointLimitSpec>,
    couplings: Vec<LinearJointCoupling>,
    pads: Vec<ContactPadSpec>,
    capsules: Vec<BoneCapsuleSpec>,
    self_pairs: Vec<(u16, u16)>,
    /// Bone indices: `[index_tip, middle_tip, ring_tip, pinky_tip, thumb_tip]`
    tip_bones: [u16; 5],
}

/// Procedural 16-bone, 20-DOF articulated 5-digit hand (mirrored cleanly by `mirror = ±1.0`,
/// zero hardcoded names required by the solver — names are caller-authored data only).
fn build_hand_rig(name: &str, mirror: f32) -> HandRig {
    let mut bones = vec![Bone::new("palm", None, Trs::IDENTITY)];
    let mut specs = Vec::new();
    let mut couplings = Vec::new();
    let mut pads = Vec::new();
    let mut capsules = Vec::new();
    let mut tip_bones = [0u16; 5];

    // Palm contact pad facing +Z.
    pads.push(ContactPadSpec {
        bone_idx: 0,
        local_point: Vec3::new(0.0, 0.025, 0.010),
        local_normal: Vec3::Z,
        target_depth: -0.002,
        seat_weight: 100.0,
        pen_weight: 2_000.0,
        align_weight: 0.01,
        friction_mu: 0.7,
        opposition_strength: 0.35,
        contact_enabled: true,
    });
    capsules.push(BoneCapsuleSpec {
        bone_idx: 0,
        local_a: Vec3::new(-0.028, 0.020, 0.0),
        local_b: Vec3::new(0.028, 0.020, 0.0),
        radius: 0.010,
    });

    let f_names = ["index", "middle", "ring", "pinky"];
    let f_x = [-0.028_f32, -0.009, 0.010, 0.029];
    let f_len = [
        [0.036_f32, 0.024, 0.018],
        [0.040, 0.026, 0.019],
        [0.037, 0.024, 0.018],
        [0.030, 0.020, 0.016],
    ];
    let frame = finger_frame();

    let mut finger_prox_bones = [0u16; 4];
    let mut finger_mid_bones = [0u16; 4];
    let mut finger_dist_bones = [0u16; 4];

    for fi in 0..4 {
        let base_x = mirror * f_x[fi];
        let prox_idx = bones.len() as u16;
        bones.push(Bone::new(
            format!("{}_prox", f_names[fi]),
            Some(0),
            Trs::from_translation(Vec3::new(base_x, 0.045, 0.0)),
        ));
        let mid_idx = bones.len() as u16;
        bones.push(Bone::new(
            format!("{}_mid", f_names[fi]),
            Some(prox_idx),
            Trs::from_translation(Vec3::new(0.0, f_len[fi][0], 0.0)),
        ));
        let dist_idx = bones.len() as u16;
        bones.push(Bone::new(
            format!("{}_dist", f_names[fi]),
            Some(mid_idx),
            Trs::from_translation(Vec3::new(0.0, f_len[fi][1], 0.0)),
        ));

        finger_prox_bones[fi] = prox_idx;
        finger_mid_bones[fi] = mid_idx;
        finger_dist_bones[fi] = dist_idx;
        tip_bones[fi] = dist_idx;

        specs.push(JointLimitSpec {
            bone_idx: prox_idx,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.65,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-0.35, 1.65],
            secondary_rad: [-0.30, 0.30],
            preferred_rad: [0.3, 0.0, 0.0],
        });
        specs.push(JointLimitSpec {
            bone_idx: mid_idx,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [0.0, 1.85],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.3, 0.0, 0.0],
        });
        specs.push(JointLimitSpec {
            bone_idx: dist_idx,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-0.15, 1.50],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.2, 0.0, 0.0],
        });

        // Palmar distal fingertip pad (+Z in bone-local frame).
        let dist_pad_idx = pads.len() as u16;
        pads.push(ContactPadSpec {
            bone_idx: dist_idx,
            local_point: Vec3::new(0.0, f_len[fi][2], 0.006),
            local_normal: Vec3::Z,
            target_depth: -0.0015,
            seat_weight: 500.0,
            pen_weight: 5_000.0,
            align_weight: 0.015,
            friction_mu: 0.7,
            opposition_strength: 0.6,
            contact_enabled: true,
        });
        // Palmar middle-phalanx pad for power wrap.
        pads.push(ContactPadSpec {
            bone_idx: mid_idx,
            local_point: Vec3::new(0.0, f_len[fi][1] * 0.55, 0.006),
            local_normal: Vec3::Z,
            target_depth: -0.001,
            seat_weight: 200.0,
            pen_weight: 3_000.0,
            align_weight: 0.01,
            friction_mu: 0.7,
            opposition_strength: 0.3,
            contact_enabled: true,
        });

        // DIP-PIP tendon coupling with unilateral contact override on fingertip pad.
        couplings.push(LinearJointCoupling {
            dst: (dist_idx, 0),
            bias_rad: 0.0,
            terms: vec![((mid_idx, 0), 0.667)],
            weight: 0.01,
            mode: CouplingMode::UnilateralContactOverride {
                override_pad: dist_pad_idx,
                blocked_weight_fraction: 0.05,
            },
        });

        capsules.push(BoneCapsuleSpec {
            bone_idx: prox_idx,
            local_a: Vec3::new(0.0, 0.004, 0.0),
            local_b: Vec3::new(0.0, f_len[fi][0] - 0.004, 0.0),
            radius: 0.007,
        });
        capsules.push(BoneCapsuleSpec {
            bone_idx: mid_idx,
            local_a: Vec3::new(0.0, 0.003, 0.0),
            local_b: Vec3::new(0.0, f_len[fi][1] - 0.003, 0.0),
            radius: 0.006,
        });
        capsules.push(BoneCapsuleSpec {
            bone_idx: dist_idx,
            local_a: Vec3::new(0.0, 0.002, 0.0),
            local_b: Vec3::new(0.0, f_len[fi][2], 0.0),
            radius: 0.0055,
        });
    }

    // Thumb chain on the index side, oriented in opposition around +Z.
    let thumb_cmc = bones.len() as u16;
    let thumb_rest = normalize4(quat_mul(
        quat_from_axis_angle(Vec3::Y, mirror * 0.95),
        quat_from_axis_angle(Vec3::X, 0.55),
    ));
    bones.push(Bone::new(
        "thumb_cmc",
        Some(0),
        Trs::from_tr(Vec3::new(mirror * -0.040, 0.012, 0.028), thumb_rest),
    ));
    let thumb_mcp = bones.len() as u16;
    bones.push(Bone::new(
        "thumb_mcp",
        Some(thumb_cmc),
        Trs::from_translation(Vec3::new(0.0, 0.032, 0.0)),
    ));
    let thumb_ip = bones.len() as u16;
    bones.push(Bone::new(
        "thumb_ip",
        Some(thumb_mcp),
        Trs::from_translation(Vec3::new(0.0, 0.025, 0.0)),
    ));
    tip_bones[4] = thumb_ip;

    let (s55, c55) = dmath::sin_cos(55.0_f32.to_radians());
    specs.push(JointLimitSpec {
        bone_idx: thumb_cmc,
        frame,
        neutral_offset: thumb_rest,
        kind: JointAxisKind::ObliqueSaddle2 {
            axis_1: Vec3::X,
            axis_2: Vec3::new(c55, 0.0, -mirror * s55),
            diag_slab: None,
        },
        primary_rad: [-1.1, 1.3],
        secondary_rad: [-1.1, 1.1],
        preferred_rad: [0.2, 0.1, 0.0],
    });
    specs.push(JointLimitSpec {
        bone_idx: thumb_mcp,
        frame,
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-0.2, 1.4],
        secondary_rad: [0.0, 0.0],
        preferred_rad: [0.25, 0.0, 0.0],
    });
    specs.push(JointLimitSpec {
        bone_idx: thumb_ip,
        frame,
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-0.2, 1.4],
        secondary_rad: [0.0, 0.0],
        preferred_rad: [0.2, 0.0, 0.0],
    });

    // Thumb distal pad facing inward (-Z in thumb-opposed frame -> faces back toward fingers!).
    pads.push(ContactPadSpec {
        bone_idx: thumb_ip,
        local_point: Vec3::new(0.0, 0.022, -0.006),
        local_normal: Vec3::NEG_Z,
        target_depth: -0.0015,
        seat_weight: 600.0,
        pen_weight: 5_500.0,
        align_weight: 0.015,
        friction_mu: 0.7,
        opposition_strength: 1.0,
        contact_enabled: true,
    });

    capsules.push(BoneCapsuleSpec {
        bone_idx: thumb_cmc,
        local_a: Vec3::new(0.0, 0.004, 0.0),
        local_b: Vec3::new(0.0, 0.028, 0.0),
        radius: 0.008,
    });
    capsules.push(BoneCapsuleSpec {
        bone_idx: thumb_mcp,
        local_a: Vec3::new(0.0, 0.003, 0.0),
        local_b: Vec3::new(0.0, 0.022, 0.0),
        radius: 0.007,
    });
    capsules.push(BoneCapsuleSpec {
        bone_idx: thumb_ip,
        local_a: Vec3::new(0.0, 0.002, 0.0),
        local_b: Vec3::new(0.0, 0.022, 0.0),
        radius: 0.0065,
    });

    // Self-collision pairs: adjacent finger phalanges + thumb vs index/middle (crucial for #41!).
    let mut self_pairs = Vec::new();
    for fi in 0..3 {
        self_pairs.push((finger_mid_bones[fi], finger_mid_bones[fi + 1]));
        self_pairs.push((finger_dist_bones[fi], finger_dist_bones[fi + 1]));
    }
    for &ib in &[
        finger_prox_bones[0],
        finger_mid_bones[0],
        finger_dist_bones[0],
        finger_dist_bones[1],
    ] {
        self_pairs.push((ib, thumb_mcp));
        self_pairs.push((ib, thumb_ip));
    }
    self_pairs.sort_unstable();
    self_pairs.dedup();

    let skeleton = Skeleton::new(name, bones).expect("valid hand rig");
    HandRig {
        skeleton,
        specs,
        couplings,
        pads,
        capsules,
        self_pairs,
        tip_bones,
    }
}

fn hand_dof_count(rig: &HandRig) -> usize {
    rig.specs.iter().map(|s| s.dof_count() as usize).sum()
}

/// Builds a strictly-feasible joint-angle vector curling flexion (`curl` rad) with neutral
/// abduction (`0.0`) so `Condyloid2` narrowing does not clamp abduction or force adjacent fingers together.
fn make_hand_q(rig: &HandRig, curl: f32) -> Vec<f32> {
    let mut q = Vec::with_capacity(hand_dof_count(rig));
    for spec in &rig.specs {
        match spec.kind {
            JointAxisKind::Hinge1 => {
                let c = spec.clamp_q([curl, 0.0, 0.0]);
                q.push(c[0]);
            }
            JointAxisKind::Condyloid2 { .. } => {
                let c = spec.clamp_q([curl, 0.0, 0.0]);
                q.push(c[0]);
                q.push(c[1]);
            }
            JointAxisKind::ObliqueSaddle2 { .. } => {
                let c = spec.clamp_q([curl * 0.7, curl * 0.3, 0.0]);
                q.push(c[0]);
                q.push(c[1]);
            }
            JointAxisKind::SphericalSwingTwist3 { .. } => {
                let c = spec.clamp_q([curl, 0.0, 0.0]);
                q.push(c[0]);
                q.push(c[1]);
                q.push(c[2]);
            }
        }
    }
    q
}

#[test]
fn oracle1_contact_objective_gradient_matches_central_fd_across_all_six_terms() {
    // 2-branch articulated rig with all 6 terms active simultaneously:
    // E_sdf + E_align (with SdfNode::hessian) + E_wrench (with C^1 gate) + E_self + E_couple + E_prior.
    let skel = Skeleton::new(
        "oracle1_rig",
        vec![
            Bone::new("hub", None, Trs::IDENTITY),
            Bone::new(
                "a0",
                Some(0),
                Trs::from_translation(Vec3::new(-0.02, 0.0, 0.0)),
            ),
            Bone::new(
                "a1",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.04, 0.0)),
            ),
            Bone::new(
                "b0",
                Some(0),
                Trs::from_translation(Vec3::new(0.02, 0.0, 0.0)),
            ),
            Bone::new(
                "b1",
                Some(3),
                Trs::from_translation(Vec3::new(0.0, 0.04, 0.0)),
            ),
        ],
    )
    .expect("oracle1 skel");

    let frame = finger_frame();
    let specs = vec![
        JointLimitSpec {
            bone_idx: 1,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.0,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-1.5, 1.5],
            secondary_rad: [-1.5, 1.5],
            preferred_rad: [0.0; 3],
        },
        JointLimitSpec {
            bone_idx: 2,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-1.5, 1.5],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.0; 3],
        },
        JointLimitSpec {
            bone_idx: 3,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Condyloid2 {
                abd_narrow_k: 0.0,
                abd_neutral_flex_rad: 0.0,
            },
            primary_rad: [-1.5, 1.5],
            secondary_rad: [-1.5, 1.5],
            preferred_rad: [0.0; 3],
        },
        JointLimitSpec {
            bone_idx: 4,
            frame,
            neutral_offset: Quat::IDENTITY,
            kind: JointAxisKind::Hinge1,
            primary_rad: [-1.5, 1.5],
            secondary_rad: [0.0, 0.0],
            preferred_rad: [0.0; 3],
        },
    ];
    let couplings = vec![LinearJointCoupling {
        dst: (2, 0),
        bias_rad: 0.05,
        terms: vec![((1, 0), 0.7)],
        weight: 2.0,
        mode: CouplingMode::Hard,
    }];
    // Sphere positioned right inside the smoothstep engagement transition of both pads so
    // dalpha_i != 0, dg_opp != 0, H_phi != 0, AND capsules (2, 4) overlap slightly (E_self > 0)!
    let sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.045 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 0.06, 0.06],
    };
    let pads = vec![
        ContactPadSpec {
            bone_idx: 2,
            local_point: Vec3::new(0.0, 0.03, 0.005),
            local_normal: Vec3::Z,
            target_depth: -0.002,
            seat_weight: 30.0,
            pen_weight: 30.0,  // smooth across e_i=0 for FD
            align_weight: 0.4, // exact C^1 residual alpha_i * (n_i + g_i) tested inside 0 < alpha_i < 1!
            friction_mu: 0.7,
            opposition_strength: 0.7,
            contact_enabled: true,
        },
        ContactPadSpec {
            bone_idx: 4,
            local_point: Vec3::new(0.0, 0.03, 0.005),
            local_normal: Vec3::Z,
            target_depth: -0.002,
            seat_weight: 30.0,
            pen_weight: 30.0,
            align_weight: 0.4,
            friction_mu: 0.7,
            opposition_strength: 0.8,
            contact_enabled: true,
        },
    ];
    let capsules = vec![
        BoneCapsuleSpec {
            bone_idx: 2,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.0, 0.035, 0.0),
            radius: 0.028,
        },
        BoneCapsuleSpec {
            bone_idx: 4,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.0, 0.035, 0.0),
            radius: 0.028,
        },
    ];
    let config = ContactSolverConfig {
        engage_dist: 0.035,
        sat_depth: 0.015,
        near_band: 0.5,
        wrench_force_weight: 2.0,
        wrench_torque_weight: 2.0,
        self_collision_weight: 50.0,
        pose_prior_weight: 0.5,
        characteristic_radius: 0.045,
        com_world: Vec3::new(0.0, 0.06, 0.06),
        ext_force: Vec3::new(0.1, -0.2, 0.05),
        ext_torque: Vec3::new(0.01, 0.02, -0.01),
        use_sdf_hessian: true,
        ..ContactSolverConfig::default()
    };

    let q_ref = [0.1_f32, 0.0, 0.2, 0.1, 0.0, 0.2];
    let q0 = [0.22_f32, -0.15, 0.25, 0.28, 0.12, 0.18];
    let lp = skel.bind_local_pose();

    let sample = evaluate_contact_objective(
        &skel,
        &specs,
        &couplings,
        &pads,
        &capsules,
        &[(2, 4)],
        &sdf,
        &config,
        &q_ref,
        &lp,
        &q0,
        0.0,
    )
    .expect("eval obj");
    assert!(sample.energy > 0.0);

    let h = 1e-3_f32;
    for k in 0..q0.len() {
        let mut qp = q0;
        let mut qm = q0;
        qp[k] += h;
        qm[k] -= h;
        let ep = evaluate_contact_objective(
            &skel,
            &specs,
            &couplings,
            &pads,
            &capsules,
            &[(2, 4)],
            &sdf,
            &config,
            &q_ref,
            &lp,
            &qp,
            0.0,
        )
        .unwrap()
        .energy;
        let em = evaluate_contact_objective(
            &skel,
            &specs,
            &couplings,
            &pads,
            &capsules,
            &[(2, 4)],
            &sdf,
            &config,
            &q_ref,
            &lp,
            &qm,
            0.0,
        )
        .unwrap()
        .energy;
        let fd = (ep - em) / (2.0 * f64::from(h));
        let an = sample.gradient[k];
        let scale = dmath::max_f64(fd.abs(), 1e-2);
        assert!(
            (an - fd).abs() / scale < 5e-3,
            "Oracle #1 gradient mismatch on DOF {k}: analytical={an} fd={fd} rel={}",
            (an - fd).abs() / scale
        );
    }

    // Separate exact FD verification for E_align with saturated alpha_i = 1.0 (where alpha_i' == 0).
    let mut pads_align = pads.clone();
    pads_align[0].align_weight = 5.0;
    pads_align[1].align_weight = 5.0;
    let cfg_align = ContactSolverConfig {
        engage_dist: 0.20,
        sat_depth: 0.0,
        wrench_force_weight: 0.0,
        wrench_torque_weight: 0.0,
        self_collision_weight: 0.0,
        ..config
    };
    let s_al = evaluate_contact_objective(
        &skel,
        &specs,
        &[],
        &pads_align,
        &[],
        &[],
        &sdf,
        &cfg_align,
        &q_ref,
        &lp,
        &q0,
        0.0,
    )
    .unwrap();
    for k in 0..q0.len() {
        let mut qp = q0;
        let mut qm = q0;
        qp[k] += h;
        qm[k] -= h;
        let ep = evaluate_contact_objective(
            &skel,
            &specs,
            &[],
            &pads_align,
            &[],
            &[],
            &sdf,
            &cfg_align,
            &q_ref,
            &lp,
            &qp,
            0.0,
        )
        .unwrap()
        .energy;
        let em = evaluate_contact_objective(
            &skel,
            &specs,
            &[],
            &pads_align,
            &[],
            &[],
            &sdf,
            &cfg_align,
            &q_ref,
            &lp,
            &qm,
            0.0,
        )
        .unwrap()
        .energy;
        let fd = (ep - em) / (2.0 * f64::from(h));
        let an = s_al.gradient[k];
        let scale = dmath::max_f64(fd.abs(), 1e-2);
        assert!(
            (an - fd).abs() / scale < 5e-3,
            "Oracle #1 E_align gradient mismatch on DOF {k}: an={an} fd={fd}"
        );
    }

    // Verify exact analytical gradient including `d(w_c)/dq` for `UnilateralContactOverride`
    // when pad 0 sits strictly inside the smoothstep engagement band (`0 < alpha_0 < 1`) and `r_c < 0`.
    let override_couplings = vec![LinearJointCoupling {
        dst: (2, 0),
        bias_rad: 0.40, // q_dst = 0.25 < 0.40 + 0.7 * 0.22 = 0.554 -> r_c < 0 (active!)
        terms: vec![((1, 0), 0.7)],
        weight: 8.0,
        mode: CouplingMode::UnilateralContactOverride {
            override_pad: 0,
            blocked_weight_fraction: 0.05,
        },
    }];
    let cfg_ov = ContactSolverConfig {
        engage_dist: 0.035,
        sat_depth: 0.015,
        near_band: 0.5,
        wrench_force_weight: 0.0,
        wrench_torque_weight: 0.0,
        self_collision_weight: 0.0,
        pose_prior_weight: 0.0,
        use_sdf_hessian: true,
        ..ContactSolverConfig::default()
    };
    let s_ov = evaluate_contact_objective(
        &skel,
        &specs,
        &override_couplings,
        &pads,
        &[],
        &[],
        &sdf,
        &cfg_ov,
        &q_ref,
        &lp,
        &q0,
        0.0,
    )
    .expect("eval override");
    for k in 0..q0.len() {
        let mut qp = q0;
        let mut qm = q0;
        qp[k] += h;
        qm[k] -= h;
        let ep = evaluate_contact_objective(
            &skel,
            &specs,
            &override_couplings,
            &pads,
            &[],
            &[],
            &sdf,
            &cfg_ov,
            &q_ref,
            &lp,
            &qp,
            0.0,
        )
        .unwrap()
        .energy;
        let em = evaluate_contact_objective(
            &skel,
            &specs,
            &override_couplings,
            &pads,
            &[],
            &[],
            &sdf,
            &cfg_ov,
            &q_ref,
            &lp,
            &qm,
            0.0,
        )
        .unwrap()
        .energy;
        let fd = (ep - em) / (2.0 * f64::from(h));
        let an = s_ov.gradient[k];
        let scale = dmath::max_f64(fd.abs(), 1e-2);
        assert!(
            (an - fd).abs() / scale < 5e-3,
            "Oracle #1 UnilateralContactOverride gradient mismatch on DOF {k}: an={an} fd={fd}"
        );
    }

    // Verify `use_sdf_hessian = false` matches central FD identically on a planar SDF (`H_phi == 0`).
    let plane_sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 0.0, -1.0],
        offset: -0.02,
    });
    let cfg_no_hess = ContactSolverConfig {
        use_sdf_hessian: false,
        ..config
    };
    let s_nh = evaluate_contact_objective(
        &skel,
        &specs,
        &couplings,
        &pads,
        &capsules,
        &[(2, 4)],
        &plane_sdf,
        &cfg_no_hess,
        &q_ref,
        &lp,
        &q0,
        0.0,
    )
    .expect("eval no_hess");
    for k in 0..q0.len() {
        let mut qp = q0;
        let mut qm = q0;
        qp[k] += h;
        qm[k] -= h;
        let ep = evaluate_contact_objective(
            &skel,
            &specs,
            &couplings,
            &pads,
            &capsules,
            &[(2, 4)],
            &plane_sdf,
            &cfg_no_hess,
            &q_ref,
            &lp,
            &qp,
            0.0,
        )
        .unwrap()
        .energy;
        let em = evaluate_contact_objective(
            &skel,
            &specs,
            &couplings,
            &pads,
            &capsules,
            &[(2, 4)],
            &plane_sdf,
            &cfg_no_hess,
            &q_ref,
            &lp,
            &qm,
            0.0,
        )
        .unwrap()
        .energy;
        let fd = (ep - em) / (2.0 * f64::from(h));
        let an = s_nh.gradient[k];
        let scale = dmath::max_f64(fd.abs(), 1e-2);
        assert!(
            (an - fd).abs() / scale < 5e-3,
            "Oracle #1 use_sdf_hessian=false plane mismatch on DOF {k}: an={an} fd={fd}"
        );
    }
}

#[test]
fn oracle3_ferrari_canny_force_closure_and_coulomb_friction_cone_oracles() {
    let make_pad = |idx: u16, pos: Vec3, sdf_normal: Vec3| PadContactDiagnostic {
        pad_idx: idx,
        bone_idx: 0,
        enabled: true,
        signed_distance: 0.0,
        gap: 0.0,
        penetration: 0.0,
        target_error: 0.0,
        normal_alignment_deg: 0.0,
        engagement_alpha: 1.0,
        world_point: pos,
        world_normal: -sdf_normal,
        sdf_normal,
        min_curvature_radius: 1.0,
        force_world: Vec3::ZERO,
        normal_force: 0.0,
        tangent_force: Vec3::ZERO,
    };

    // 1. 6-axis symmetric antipodal cage on r = 1.0 sphere (mu = 1.0): full 6D force closure.
    let cage = vec![
        make_pad(0, Vec3::X, Vec3::X),
        make_pad(1, Vec3::NEG_X, Vec3::NEG_X),
        make_pad(2, Vec3::Y, Vec3::Y),
        make_pad(3, Vec3::NEG_Y, Vec3::NEG_Y),
        make_pad(4, Vec3::Z, Vec3::Z),
        make_pad(5, Vec3::NEG_Z, Vec3::NEG_Z),
    ];
    let mus = vec![1.0_f32; 6];
    let fc = evaluate_ferrari_canny_epsilon(&cage, &mus, Vec3::ZERO, 1.0, 0.005).expect("cage fc");
    assert!(
        fc.is_force_closure,
        "symmetric 6-axis cage must be force closure: {fc:?}"
    );
    assert!(fc.origin_simplex_distance <= 1e-4);
    assert!(
        fc.epsilon > 0.35 && fc.epsilon <= std::f64::consts::FRAC_1_SQRT_2 + 1e-9,
        "expected valid symmetric cage epsilon, got {}",
        fc.epsilon
    );

    // 2. Duplicate/coplanar contact cones (3x copies of every pad = 144 wrenches):
    //    Gram-Schmidt linear-independence selection must still find exact 6x6 facets and match `fc.epsilon`.
    let mut dup_cage = Vec::new();
    for copy in 0..3u16 {
        for (i, pad) in cage.iter().enumerate() {
            let mut p = *pad;
            p.pad_idx = copy * 6 + (i as u16);
            dup_cage.push(p);
        }
    }
    let dup_mus = vec![1.0_f32; dup_cage.len()];
    let fc_dup = evaluate_ferrari_canny_epsilon(&dup_cage, &dup_mus, Vec3::ZERO, 1.0, 0.005)
        .expect("dup fc");
    assert!(fc_dup.is_force_closure);
    assert!(
        (fc_dup.epsilon - fc.epsilon).abs() <= 1e-6,
        "duplicate cones diverged from base cage: dup={} base={}",
        fc_dup.epsilon,
        fc.epsilon
    );

    // 3. 3-way 120° tripod on sphere with mu = 0.7 -> force closure.
    let mut tripod = Vec::new();
    for k in 0..3 {
        let ang = (k as f32) * (2.0 * PI / 3.0);
        let (s, c) = dmath::sin_cos(ang);
        let dir = Vec3::new(c, 0.0, s);
        tripod.push(make_pad(k, dir * 0.04, dir));
    }
    let fc_tri = evaluate_ferrari_canny_epsilon(&tripod, &[0.7, 0.7, 0.7], Vec3::ZERO, 0.04, 0.005)
        .expect("tripod fc");
    assert!(
        fc_tri.is_force_closure,
        "tripod must be force closure: {fc_tri:?}"
    );
    assert!(fc_tri.epsilon >= 0.15, "tripod eps={}", fc_tri.epsilon);

    // 4. Non-closure edge cases: 0 wrenches, < 6 wrenches, frictionless sphere (rank-3 torque deficit),
    //    and single-sided contacts.
    let fc_empty =
        evaluate_ferrari_canny_epsilon(&[], &[], Vec3::ZERO, 0.04, 0.005).expect("empty fc");
    assert!(!fc_empty.is_force_closure && fc_empty.wrench_count == 0 && fc_empty.epsilon == 0.0);

    // 2 frictionless antipodal sphere contacts (2 wrenches < 6, 5D subspace uncovered -> NOT closure).
    let anti = vec![
        make_pad(0, Vec3::new(0.0, 0.0, 0.03), Vec3::Z),
        make_pad(1, Vec3::new(0.0, 0.0, -0.03), Vec3::NEG_Z),
    ];
    let fc_2_mu0 = evaluate_ferrari_canny_epsilon(&anti, &[0.0, 0.0], Vec3::ZERO, 0.03, 0.005)
        .expect("2-pad mu=0 fc");
    assert!(!fc_2_mu0.is_force_closure && fc_2_mu0.wrench_count == 2 && fc_2_mu0.epsilon == 0.0);

    // 6 frictionless sphere contacts: all normals pass through COM -> zero torque -> NOT force closure!
    let fc_6_mu0 = evaluate_ferrari_canny_epsilon(&cage, &[0.0; 6], Vec3::ZERO, 1.0, 0.005)
        .expect("6-pad mu=0");
    assert!(!fc_6_mu0.is_force_closure && fc_6_mu0.wrench_count == 6 && fc_6_mu0.epsilon == 0.0);

    // Single-sided contacts all pushing +Z -> NOT force closure!
    let onesided = vec![
        make_pad(0, Vec3::new(-0.02, 0.0, -0.02), Vec3::NEG_Z),
        make_pad(1, Vec3::new(0.02, 0.0, -0.02), Vec3::NEG_Z),
    ];
    let fc_no = evaluate_ferrari_canny_epsilon(&onesided, &[0.7, 0.7], Vec3::ZERO, 0.04, 0.005)
        .expect("onesided fc");
    assert!(!fc_no.is_force_closure);
    assert_eq!(fc_no.epsilon, 0.0);
    assert!(fc_no.origin_simplex_distance > 0.5);

    // 5. Coulomb friction-cone post-pass:
    //    (a) pure antipodal equilibrium,
    //    (b) frictionless mu=0.0 produces strictly zero tangential forces,
    //    (c) non-zero ext_force + ext_torque satisfies ||f_t|| <= mu * f_n on every pad!
    let (forces, f_res, t_res) = solve_friction_cone_forces(
        &anti,
        &[0.7, 0.7],
        Vec3::ZERO,
        0.03,
        Vec3::ZERO,
        Vec3::ZERO,
        8,
    )
    .expect("antipodal cone");
    assert!(f_res < 1e-6 && t_res < 1e-6, "f_res={f_res} t_res={t_res}");
    assert!((forces[0][2] + forces[1][2]).abs() < 1e-6);

    let (forces_mu0, _, _) = solve_friction_cone_forces(
        &anti,
        &[0.0, 0.0],
        Vec3::ZERO,
        0.03,
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::ZERO,
        16,
    )
    .expect("frictionless cone");
    for f in &forces_mu0 {
        let tan_norm = (f[0] * f[0] + f[1] * f[1]).sqrt();
        assert!(
            tan_norm <= 1e-12,
            "mu=0 must have zero tangential force, got {tan_norm}"
        );
    }

    let cage_mus = [0.6_f32; 6];
    let (forces_ext, f_res_ext, t_res_ext) = solve_friction_cone_forces(
        &cage,
        &cage_mus,
        Vec3::ZERO,
        1.0,
        Vec3::new(0.4, -1.2, 0.3),
        Vec3::new(0.15, -0.1, 0.2),
        16,
    )
    .expect("loaded cage cone");
    assert!(
        f_res_ext < 0.05 && t_res_ext < 0.05,
        "loaded cage residuals too large: f={f_res_ext} t={t_res_ext}"
    );
    for (pad, (&mu, f)) in cage.iter().zip(cage_mus.iter().zip(forces_ext.iter())) {
        let n_in = [
            -f64::from(pad.sdf_normal.x),
            -f64::from(pad.sdf_normal.y),
            -f64::from(pad.sdf_normal.z),
        ];
        let fn_val = f[0] * n_in[0] + f[1] * n_in[1] + f[2] * n_in[2];
        assert!(fn_val >= -1e-9, "non-compressive force fn={fn_val}");
        let ft = [
            f[0] - fn_val * n_in[0],
            f[1] - fn_val * n_in[1],
            f[2] - fn_val * n_in[2],
        ];
        let ft_norm = (ft[0] * ft[0] + ft[1] * ft[1] + ft[2] * ft[2]).sqrt();
        assert!(
            ft_norm <= f64::from(mu) * dmath::max_f64(fn_val, 0.0) + 1e-9,
            "Coulomb cone violated: ||f_t||={ft_norm} > mu*f_n={}",
            f64::from(mu) * fn_val
        );
    }
}

fn solved_frame(skeleton: &Skeleton, pose: &LocalPose) -> MotionFrame {
    let mut model = ModelPose::default();
    skeleton.eval_model_pose(pose, &mut model);
    MotionFrame {
        dt: 1. / 60.,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: model.bones,
        local_bones: None,
    }
}

#[test]
fn canonical_10_case_prop_agnostic_grasp_and_contact_benchmarks() {
    let cyl_x_rot = {
        let q = quat_from_axis_angle(Vec3::Z, PI * 0.5);
        [
            f64::from(q.x),
            f64::from(q.y),
            f64::from(q.z),
            f64::from(q.w),
        ]
    };

    // === Case 1: cyl_power (5-finger hand vs r=3.2cm cylinder) ===
    {
        let rig = build_hand_rig("hand_cyl_power", 1.0);
        let cyl = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
                half_height: 0.08,
                radius: 0.032,
            })),
            rotation_xyzw: cyl_x_rot,
            translation: [0.0, 0.055, 0.046],
        };
        let d = hand_dof_count(&rig);
        let q_ref = vec![0.45_f32; d];
        let mut q = vec![0.65_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            com_world: Vec3::new(0.0, 0.055, 0.046),
            characteristic_radius: 0.032,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &cyl,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 1 cyl_power");
        assert!(rep.final_energy < rep.initial_energy);
        assert!(rep.max_bone_stretch <= 1e-5);
        assert!(
            rep.max_self_penetration <= 0.002,
            "self_pen={}",
            rep.max_self_penetration
        );
        let mus: Vec<f32> = rig.pads.iter().map(|p| p.friction_mu).collect();
        let fc = evaluate_ferrari_canny_epsilon(&rep.pads, &mus, cfg.com_world, 0.032, 0.008)
            .expect("cyl_power fc");
        assert!(
            fc.is_force_closure,
            "case 1 should reach force closure: {fc:?}"
        );

        // Force closure does not mean every contact is reachable. The
        // palm is locked at the root while the articulated digits close.
        let palm = rig.pads[0];
        let probe = AttachmentSampleSphere {
            bone_index: usize::from(palm.bone_idx),
            local_point: palm.local_point,
            radius: 0.,
        };
        let report = MotionAnalyzer::attachment_sdf_clearance(
            &[solved_frame(&rig.skeleton, &lp)],
            &[probe],
            &[Some(&cyl)],
        )
        .unwrap();
        let gap = report.min_signed_clearance_m.unwrap();
        assert!((gap - 0.014861498).abs() < 1e-7, "palm gap {gap}");
        assert!((gap - f64::from(rep.pads[0].signed_distance)).abs() < 1e-7);
    }

    // === Case 2: sphere_cradle (5-finger hand + oblique thumb CMC vs r=4.5cm sphere) ===
    {
        let rig = build_hand_rig("hand_sphere", 1.0);
        let sphere = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.045 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.055, 0.058],
        };
        let d = hand_dof_count(&rig);
        let q_ref = vec![0.35_f32; d];
        let mut q = vec![0.50_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            com_world: Vec3::new(0.0, 0.055, 0.058),
            characteristic_radius: 0.045,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &sphere,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 2 sphere_cradle");
        assert!(rep.final_energy < rep.initial_energy);
        assert!(rep.max_bone_stretch <= 1e-5);
        assert!(rep.max_self_penetration <= 0.002);
    }

    // === Case 3: slab_pinch (2 digits enabled, 3 disabled + dorsal guard on 1.2cm thin box) ===
    {
        let mut rig = build_hand_rig("hand_slab", 1.0);
        // Disable palm + middle/ring/pinky pads; keep ONLY index fingertip + thumb fingertip,
        // and add a dorsal guard on the back of index fingertip.
        for pad in &mut rig.pads {
            pad.contact_enabled =
                pad.bone_idx == rig.tip_bones[0] || pad.bone_idx == rig.tip_bones[4];
        }
        rig.pads.push(ContactPadSpec {
            bone_idx: rig.tip_bones[0],
            local_point: Vec3::new(0.0, 0.018, -0.006),
            local_normal: Vec3::NEG_Z,
            target_depth: 0.001,
            seat_weight: 0.0,
            pen_weight: 800.0,
            align_weight: 0.0,
            friction_mu: 0.0,
            opposition_strength: 0.0,
            contact_enabled: true,
        });
        let slab = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Box {
                half_extents: [0.04, 0.04, 0.006],
            })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-0.025, 0.075, 0.052],
        };
        let d = hand_dof_count(&rig);
        let q_ref = vec![0.4_f32; d];
        let mut q = vec![0.55_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            com_world: Vec3::new(-0.025, 0.075, 0.052),
            characteristic_radius: 0.02,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &slab,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 3 slab_pinch");
        assert!(
            rep.max_guard_penetration <= 0.0005,
            "guard pen={}",
            rep.max_guard_penetration
        );
        // Every disabled pad must exert strictly zero force.
        for diag in &rep.pads {
            if !diag.enabled {
                assert_eq!(diag.normal_force, 0.0);
                assert_eq!(diag.force_world, Vec3::ZERO);
            }
        }
    }

    // === Case 4: tripod_precision (3 digits active vs r=1.0cm small cylinder) ===
    {
        let mut rig = build_hand_rig("hand_tripod", 1.0);
        for pad in &mut rig.pads {
            pad.contact_enabled = pad.bone_idx == rig.tip_bones[0]
                || pad.bone_idx == rig.tip_bones[1]
                || pad.bone_idx == rig.tip_bones[4];
        }
        let pen = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
                half_height: 0.06,
                radius: 0.010,
            })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-0.018, 0.075, 0.052],
        };
        let d = hand_dof_count(&rig);
        let q_ref = vec![0.4_f32; d];
        let mut q = vec![0.6_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            com_world: Vec3::new(-0.018, 0.075, 0.052),
            characteristic_radius: 0.015,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &pen,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 4 tripod_precision");
        assert!(rep.final_energy < rep.initial_energy);
        assert!(rep.max_bone_stretch <= 1e-5);
    }

    // === Case 5: lateral_key_pinch (3mm thin card) ===
    {
        let mut rig = build_hand_rig("hand_key", 1.0);
        for pad in &mut rig.pads {
            pad.contact_enabled =
                pad.bone_idx == rig.tip_bones[0] || pad.bone_idx == rig.tip_bones[4];
        }
        let card = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Box {
                half_extents: [0.035, 0.025, 0.0015],
            })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-0.025, 0.075, 0.050],
        };
        let d = hand_dof_count(&rig);
        let q_ref = vec![0.4_f32; d];
        let mut q = vec![0.55_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            com_world: Vec3::new(-0.025, 0.075, 0.050),
            characteristic_radius: 0.02,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &card,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 5 lateral_key_pinch");
        assert!(rep.final_energy < rep.initial_energy);
        assert!(rep.max_bone_stretch <= 1e-5);
    }

    // === Case 6: hook_hang (thumb disengaged, horizontal bar + gravity ext_force) ===
    {
        let mut rig = build_hand_rig("hand_hook", 1.0);
        for pad in &mut rig.pads {
            if pad.bone_idx == rig.tip_bones[4] {
                pad.contact_enabled = false;
            }
        }
        let bar = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
                half_height: 0.10,
                radius: 0.018,
            })),
            rotation_xyzw: cyl_x_rot,
            translation: [0.0, 0.070, 0.032],
        };
        let d = hand_dof_count(&rig);
        let q_ref = vec![0.5_f32; d];
        let mut q = vec![0.7_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            com_world: Vec3::new(0.0, 0.070, 0.032),
            characteristic_radius: 0.025,
            ext_force: Vec3::new(0.0, -0.5, 0.0),
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &bar,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 6 hook_hang");
        assert!(rep.final_energy < rep.initial_energy);
        assert!(rep.max_bone_stretch <= 1e-5);
    }

    // === Case 7: two_hand_transfer (dual decoupled 20-DOF islands exchanging reaction wrench + stateless seek) ===
    {
        let right = build_hand_rig("transfer_r", 1.0);
        let left = build_hand_rig("transfer_l", -1.0);
        let wide_box = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Box {
                half_extents: [0.09, 0.05, 0.04],
            })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.06, 0.055],
        };
        let solve_transfer = || -> (Vec<f32>, Vec<f32>) {
            let d = hand_dof_count(&right);
            let q_ref = vec![0.35_f32; d];
            let mut qr = vec![0.45_f32; d];
            let mut ql = vec![0.45_f32; d];
            let mut lpr = right.skeleton.bind_local_pose();
            let mut lpl = left.skeleton.bind_local_pose();
            let mut ext_r = Vec3::ZERO;
            for _ in 0..2 {
                let cfg_r = ContactSolverConfig {
                    max_iters: 8,
                    com_world: Vec3::new(0.0, 0.06, 0.055),
                    characteristic_radius: 0.09,
                    ext_force: ext_r,
                    ..ContactSolverConfig::default()
                };
                let rep_r = solve_multi_contact_lm(
                    &right.skeleton,
                    &right.specs,
                    &right.couplings,
                    &right.pads,
                    &right.capsules,
                    &right.self_pairs,
                    &wide_box,
                    &cfg_r,
                    &q_ref,
                    &mut lpr,
                    &mut qr,
                )
                .expect("transfer right");
                let ext_l = rep_r
                    .pads
                    .iter()
                    .fold(Vec3::ZERO, |acc, p| acc + p.force_world);

                let cfg_l = ContactSolverConfig {
                    max_iters: 8,
                    com_world: Vec3::new(0.0, 0.06, 0.055),
                    characteristic_radius: 0.09,
                    ext_force: ext_l,
                    ..ContactSolverConfig::default()
                };
                let rep_l = solve_multi_contact_lm(
                    &left.skeleton,
                    &left.specs,
                    &left.couplings,
                    &left.pads,
                    &left.capsules,
                    &left.self_pairs,
                    &wide_box,
                    &cfg_l,
                    &q_ref,
                    &mut lpl,
                    &mut ql,
                )
                .expect("transfer left");
                ext_r = rep_l
                    .pads
                    .iter()
                    .fold(Vec3::ZERO, |acc, p| acc + p.force_world);
                assert!(rep_r.max_bone_stretch <= 1e-5 && rep_l.max_bone_stretch <= 1e-5);
            }
            (qr, ql)
        };
        let (qr_a, ql_a) = solve_transfer();
        let (qr_b, ql_b) = solve_transfer();
        for (a, b) in qr_a
            .iter()
            .zip(qr_b.iter())
            .chain(ql_a.iter().zip(ql_b.iter()))
        {
            assert_eq!(a.to_bits(), b.to_bits(), "stateless seek must be bit-exact");
        }
    }

    // === Case 8: foot_uneven_curb (2-link leg + multi-segment foot + oblique ankle vs plane + step box) ===
    {
        let leg = Skeleton::new(
            "leg_foot",
            vec![
                Bone::new(
                    "hip",
                    None,
                    Trs::from_translation(Vec3::new(0.0, 0.82, 0.0)),
                ),
                Bone::new(
                    "knee",
                    Some(0),
                    Trs::from_translation(Vec3::new(0.0, -0.40, 0.0)),
                ),
                Bone::new(
                    "ankle",
                    Some(1),
                    Trs::from_translation(Vec3::new(0.0, -0.40, 0.0)),
                ),
                Bone::new(
                    "toes",
                    Some(2),
                    Trs::from_translation(Vec3::new(0.0, -0.04, 0.14)),
                ),
            ],
        )
        .expect("leg_foot");
        let leg_frame = JointFrame {
            long_axis: Vec3::NEG_Y,
            flex_axis: Vec3::X,
            lateral_axis: Vec3::Z,
        };
        let (s65, c65) = dmath::sin_cos(65.0_f32.to_radians());
        let specs = vec![
            JointLimitSpec {
                bone_idx: 0,
                frame: leg_frame,
                neutral_offset: Quat::IDENTITY,
                kind: JointAxisKind::Hinge1,
                primary_rad: [-0.8, 0.8],
                secondary_rad: [0.0, 0.0],
                preferred_rad: [0.0; 3],
            },
            JointLimitSpec {
                bone_idx: 1,
                frame: leg_frame,
                neutral_offset: Quat::IDENTITY,
                kind: JointAxisKind::Hinge1,
                primary_rad: [0.0, 1.8],
                secondary_rad: [0.0, 0.0],
                preferred_rad: [0.1, 0.0, 0.0],
            },
            JointLimitSpec {
                bone_idx: 2,
                frame: leg_frame,
                neutral_offset: Quat::IDENTITY,
                kind: JointAxisKind::ObliqueSaddle2 {
                    axis_1: Vec3::X,
                    axis_2: Vec3::new(c65, 0.0, s65),
                    diag_slab: None,
                },
                primary_rad: [-0.7, 0.7],
                secondary_rad: [-0.4, 0.4],
                preferred_rad: [0.0; 3],
            },
            JointLimitSpec {
                bone_idx: 3,
                frame: leg_frame,
                neutral_offset: Quat::IDENTITY,
                kind: JointAxisKind::Hinge1,
                primary_rad: [-0.7, 0.7],
                secondary_rad: [0.0, 0.0],
                preferred_rad: [0.0; 3],
            },
        ];
        let pads = vec![
            ContactPadSpec {
                bone_idx: 2,
                local_point: Vec3::new(0.0, -0.04, -0.03),
                local_normal: Vec3::NEG_Y,
                target_depth: 0.0,
                seat_weight: 500.0,
                pen_weight: 5_000.0,
                align_weight: 0.02,
                friction_mu: 0.8,
                opposition_strength: 0.5,
                contact_enabled: true,
            },
            ContactPadSpec {
                bone_idx: 3,
                local_point: Vec3::new(0.0, 0.0, 0.05),
                local_normal: Vec3::NEG_Y,
                target_depth: 0.0,
                seat_weight: 500.0,
                pen_weight: 5_000.0,
                align_weight: 0.02,
                friction_mu: 0.8,
                opposition_strength: 0.5,
                contact_enabled: true,
            },
        ];
        let curb = SdfNode::Union(vec![
            SdfNode::Primitive(SdfPrimitive::Plane {
                normal: [0.0, 1.0, 0.0],
                offset: 0.0,
            }),
            SdfNode::Transform {
                child: Box::new(SdfNode::Primitive(SdfPrimitive::Box {
                    half_extents: [0.5, 0.025, 0.2],
                })),
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                translation: [0.0, 0.025, 0.28],
            },
        ]);
        let q_ref = [0.0_f32, 0.1, 0.0, 0.0, 0.0];
        let mut q = [0.0_f32, 0.05, -0.1, 0.0, 0.0];
        let mut lp = leg.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            coarse_start_radius: 0.0,
            wrench_force_weight: 0.0,
            wrench_torque_weight: 0.0,
            characteristic_radius: 0.1,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &leg,
            &specs,
            &[],
            &pads,
            &[],
            &[],
            &curb,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 8 foot_uneven_curb");
        assert!(
            rep.max_seat_error <= 0.002,
            "foot seat_err={}",
            rep.max_seat_error
        );
        assert!(rep.max_bone_stretch <= 1e-5);
    }

    // === Case 9: claw_3jaw_gripper (non-humanoid 3-radial 120° claw vs sphere) ===
    {
        let mut bones = vec![Bone::new("hub", None, Trs::IDENTITY)];
        let mut specs = Vec::new();
        let mut pads = Vec::new();
        let mut capsules = Vec::new();
        let claw_frame = JointFrame {
            long_axis: Vec3::X,
            flex_axis: Vec3::Z,
            lateral_axis: Vec3::NEG_Y,
        };
        for k in 0..3 {
            let ang = (k as f32) * (2.0 * PI / 3.0);
            let (s, c) = dmath::sin_cos(ang);
            let rot = quat_from_axis_angle(Vec3::Y, ang);
            let b_idx = bones.len() as u16;
            bones.push(Bone::new(
                format!("jaw_{k}"),
                Some(0),
                Trs::from_tr(Vec3::new(0.03 * c, 0.0, -0.03 * s), rot),
            ));
            specs.push(JointLimitSpec {
                bone_idx: b_idx,
                frame: claw_frame,
                neutral_offset: rot,
                kind: JointAxisKind::Hinge1,
                primary_rad: [0.2, 2.2],
                secondary_rad: [0.0, 0.0],
                preferred_rad: [1.3, 0.0, 0.0],
            });
            pads.push(ContactPadSpec {
                bone_idx: b_idx,
                local_point: Vec3::new(0.055, 0.0, 0.0),
                local_normal: Vec3::Y, // faces inward toward hub axis when tilted past vertical
                target_depth: 0.0,
                seat_weight: 200.0,
                pen_weight: 1000.0,
                align_weight: 0.0,
                friction_mu: 0.7,
                opposition_strength: 1.0,
                contact_enabled: true,
            });
            capsules.push(BoneCapsuleSpec {
                bone_idx: b_idx,
                local_a: Vec3::ZERO,
                local_b: Vec3::new(0.055, 0.0, 0.0),
                radius: 0.008,
            });
        }
        let skel = Skeleton::new("claw3", bones).expect("claw3");
        let sphere = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.032 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.052, 0.0],
        };
        let q_ref = [1.2_f32; 3];
        let mut q = [1.0_f32; 3];
        let mut lp = skel.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 12,
            coarse_start_radius: 0.0,
            com_world: Vec3::new(0.0, 0.052, 0.0),
            characteristic_radius: 0.032,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &skel,
            &specs,
            &[],
            &pads,
            &capsules,
            &[(1, 2), (1, 3), (2, 3)],
            &sphere,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 9 claw_3jaw_gripper");
        assert!(
            rep.max_seat_error <= 0.001,
            "claw seat err={}",
            rep.max_seat_error
        );
        assert!(rep.max_bone_stretch <= 1e-5);
        let fc = evaluate_ferrari_canny_epsilon(
            &rep.pads,
            &[0.7, 0.7, 0.7],
            cfg.com_world,
            0.032,
            0.005,
        )
        .expect("claw fc");
        assert!(fc.is_force_closure && fc.epsilon >= 0.20, "claw fc={fc:?}");

        // The centreline pads clear the sphere, but the actual capsule
        // tips extend about 7.54 mm into it at this very same pose.
        let frames = [solved_frame(&skel, &lp)];
        let mut probes: Vec<_> = capsules
            .iter()
            .map(|c| AttachmentSampleSphere {
                bone_index: usize::from(c.bone_idx),
                local_point: c.local_b,
                radius: 0.,
            })
            .collect();
        let centers =
            MotionAnalyzer::attachment_sdf_clearance(&frames, &probes, &[Some(&sphere)]).unwrap();
        assert_eq!(centers.penetration_count, 0);
        for (probe, c) in probes.iter_mut().zip(&capsules) {
            probe.radius = c.radius;
        }
        let tips =
            MotionAnalyzer::attachment_sdf_clearance(&frames, &probes, &[Some(&sphere)]).unwrap();
        assert_eq!(tips.penetration_count, 3);
        let clearance = tips.min_signed_clearance_m.unwrap();
        assert!(
            (clearance + 0.007544).abs() < 0.000002,
            "tip clearance {clearance}"
        );
        assert_eq!(
            clearance,
            centers.min_signed_clearance_m.unwrap() - f64::from(capsules[0].radius)
        );
    }

    // === Case 10: tentacle_spiral_wrap (non-humanoid 10-link 20-DOF chain wrapping tapered union) ===
    {
        let mut bones = vec![Bone::new("anchor", None, Trs::IDENTITY)];
        let mut specs = Vec::new();
        let mut pads = Vec::new();
        let mut capsules = Vec::new();
        let t_frame = JointFrame {
            long_axis: Vec3::X,
            flex_axis: Vec3::Z,
            lateral_axis: Vec3::NEG_Y,
        };
        for i in 0..10u16 {
            let b_idx = bones.len() as u16;
            bones.push(Bone::new(
                format!("seg_{i}"),
                Some(i),
                Trs::from_translation(if i == 0 {
                    Vec3::new(0.0, -0.055, 0.0)
                } else {
                    Vec3::new(0.032, 0.0, 0.0)
                }),
            ));
            specs.push(JointLimitSpec {
                bone_idx: b_idx,
                frame: t_frame,
                neutral_offset: Quat::IDENTITY,
                kind: JointAxisKind::Condyloid2 {
                    abd_narrow_k: 0.0,
                    abd_neutral_flex_rad: 0.0,
                },
                primary_rad: [-1.2, 1.2],
                secondary_rad: [-0.8, 0.8],
                preferred_rad: [0.35, 0.0, 0.0],
            });
            pads.push(ContactPadSpec {
                bone_idx: b_idx,
                local_point: Vec3::new(0.016, 0.008, 0.0),
                local_normal: Vec3::Y,
                target_depth: 0.0,
                seat_weight: 80.0,
                pen_weight: 600.0,
                align_weight: 0.1,
                friction_mu: 0.6,
                opposition_strength: 0.3,
                contact_enabled: true,
            });
            capsules.push(BoneCapsuleSpec {
                bone_idx: b_idx,
                local_a: Vec3::new(0.002, 0.0, 0.0),
                local_b: Vec3::new(0.030, 0.0, 0.0),
                radius: 0.008,
            });
        }
        let mut pairs = Vec::new();
        for i in 1..=10u16 {
            for j in (i + 2)..=10u16 {
                pairs.push((i, j));
            }
        }
        let skel = Skeleton::new("tentacle10", bones).expect("tentacle10");
        let tapered = SdfNode::Union(vec![
            SdfNode::Primitive(SdfPrimitive::Cylinder {
                half_height: 0.05,
                radius: 0.042,
            }),
            SdfNode::Transform {
                child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
                    half_height: 0.04,
                    radius: 0.032,
                })),
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                translation: [0.0, 0.04, 0.0],
            },
        ]);
        let q_ref = vec![0.35_f32; 20];
        let mut q = vec![0.25_f32; 20];
        let mut lp = skel.bind_local_pose();
        let cfg = ContactSolverConfig {
            max_iters: 10,
            coarse_start_radius: 0.0,
            characteristic_radius: 0.042,
            ..ContactSolverConfig::default()
        };
        let rep = solve_multi_contact_lm(
            &skel,
            &specs,
            &[],
            &pads,
            &capsules,
            &pairs,
            &tapered,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("case 10 tentacle_spiral_wrap");
        assert!(rep.final_energy < rep.initial_energy);
        assert!(rep.max_bone_stretch <= 1e-5);
        assert!(rep.max_self_penetration <= 0.001);
        // Monotonic energy trace when coarse_start_radius == 0.0.
        for w in rep.energy_trace.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-12,
                "energy trace increased: {:?}",
                rep.energy_trace
            );
        }
    }
}

#[test]
fn issue_41_bimanual_cylindrical_grip_sweep_quarter_frame_and_stitch_qa() {
    let cyl_x_rot = {
        let q = quat_from_axis_angle(Vec3::Z, PI * 0.5);
        [
            f64::from(q.x),
            f64::from(q.y),
            f64::from(q.z),
            f64::from(q.w),
        ]
    };

    // 1. Mirrored left & right hands across r ∈ {14, 17.5, 19} mm and 21 curl samples 0..=1.
    for mirror in [1.0_f32, -1.0_f32] {
        let rig = build_hand_rig(if mirror > 0.0 { "hand_r" } else { "hand_l" }, mirror);
        let d = hand_dof_count(&rig);

        // Explicit required-bone check passes for present bones and fails loudly on missing bones.
        let found = require_chain_bones(&rig.skeleton, &["palm", "index_prox", "thumb_ip"])
            .expect("required bones present");
        assert_eq!(found.len(), 3);
        let err = require_chain_bones(&rig.skeleton, &["palm", "missing_a", "missing_b"])
            .expect_err("missing bones must fail loudly");
        assert_eq!(err.code, "E-ANIM");
        assert!(err.message.contains("missing_a") && err.message.contains("missing_b"));

        for radius in [0.014_f64, 0.0175, 0.019] {
            let cyl = SdfNode::Transform {
                child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
                    half_height: 0.08,
                    radius,
                })),
                rotation_xyzw: cyl_x_rot,
                translation: [0.0, 0.055, 0.012 + radius],
            };
            let cfg = ContactSolverConfig {
                max_iters: 12,
                self_collision_weight: 50_000.0,
                com_world: Vec3::new(0.0, 0.055, (0.012 + radius) as f32),
                characteristic_radius: radius as f32,
                ..ContactSolverConfig::default()
            };
            // Sweep 21 curl values (0.00..=1.00 step 0.05).
            for step in 0..=20 {
                let curl = (step as f32) / 20.0;
                let q_ref = make_hand_q(&rig, curl * 1.1);
                let mut q = q_ref.clone();
                let mut lp = rig.skeleton.bind_local_pose();
                let rep = solve_multi_contact_lm(
                    &rig.skeleton,
                    &rig.specs,
                    &rig.couplings,
                    &rig.pads,
                    &rig.capsules,
                    &rig.self_pairs,
                    &cyl,
                    &cfg,
                    &q_ref,
                    &mut lp,
                    &mut q,
                )
                .expect("bimanual cyl sweep");
                assert!(
                    rep.max_bone_stretch <= 1e-5,
                    "stretch={}",
                    rep.max_bone_stretch
                );
                // Directly guards against #41's 6.9 mm thumb-vs-index overlap at r = 14 mm!
                let self_tol = if radius <= 0.0175 { 0.0005 } else { 0.001 };
                assert!(
                    rep.max_self_penetration <= self_tol,
                    "mirror={mirror} r={radius} curl={curl} self_pen={} (tol={self_tol})",
                    rep.max_self_penetration
                );
            }
        }

        // Disengage index finger via contact_enabled = false while other 3 fingers stay planted.
        let mut pads_disengaged = rig.pads.clone();
        for p in &mut pads_disengaged {
            if p.bone_idx == rig.tip_bones[0] {
                p.contact_enabled = false;
            }
        }
        let cyl_175 = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
                half_height: 0.08,
                radius: 0.0175,
            })),
            rotation_xyzw: cyl_x_rot,
            translation: [0.0, 0.055, 0.0295],
        };
        let q_ref = vec![0.4_f32; d];
        let mut q = vec![0.5_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let rep = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &pads_disengaged,
            &rig.capsules,
            &rig.self_pairs,
            &cyl_175,
            &ContactSolverConfig {
                max_iters: 10,
                com_world: Vec3::new(0.0, 0.055, 0.0295),
                characteristic_radius: 0.0175,
                ..ContactSolverConfig::default()
            },
            &q_ref,
            &mut lp,
            &mut q,
        )
        .expect("disengage finger");
        let idx_diag = rep
            .pads
            .iter()
            .find(|p| p.bone_idx == rig.tip_bones[0])
            .unwrap();
        assert!(
            !idx_diag.enabled && idx_diag.engagement_alpha == 0.0 && idx_diag.normal_force == 0.0
        );
        // A disabled pad exerts no force, but the geometry is still there.
        let index = pads_disengaged.iter().find(|p| !p.contact_enabled).unwrap();
        let probe = AttachmentSampleSphere {
            bone_index: usize::from(index.bone_idx),
            local_point: index.local_point,
            radius: 0.006,
        };
        let report = MotionAnalyzer::attachment_sdf_clearance(
            &[solved_frame(&rig.skeleton, &lp)],
            &[probe],
            &[Some(&cyl_175)],
        )
        .unwrap();
        assert_eq!(report.evaluated_samples, 1);
        let expected = f64::from(idx_diag.signed_distance) - f64::from(probe.radius);
        assert!((report.min_signed_clearance_m.unwrap() - expected).abs() < 1e-6);
    }

    // 2. Quarter-frame contact QA catches a mid-frame spike hidden at integer frames.
    let skel = Skeleton::new(
        "qa_finger",
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "tip",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.05, 0.0)),
            ),
        ],
    )
    .expect("qa_finger");
    // At 10 Hz (dt = 0.1s), integer frames t=0.0 and t=0.1 sit right at surface (y=0.05 -> z=0),
    // while mid-frame t=0.05 dips sharply into the plane z=0 (rot_x = +0.5 -> z = +0.024 -> inside!).
    let spike_clip = AnimClip::new(
        "mid_frame_spike",
        0.1,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, Quat::IDENTITY),
            Keyframe::new(0.05, quat_from_rotation_x(0.5)),
            Keyframe::new(0.1, Quat::IDENTITY),
        ])],
        vec![],
    )
    .expect("spike_clip");
    let plane = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 0.0, -1.0],
        offset: -0.005, // z <= 0.005 is outside, z > 0.005 penetrates!
    });
    let pad = ContactPadSpec {
        bone_idx: 1,
        local_point: Vec3::ZERO,
        local_normal: Vec3::Z,
        target_depth: 0.0,
        seat_weight: 1.0,
        pen_weight: 10.0,
        align_weight: 0.0,
        friction_mu: 0.7,
        opposition_strength: 0.5,
        contact_enabled: true,
    };
    let qf =
        sample_quarter_frame_contacts(&skel, &spike_clip, 10.0, &[pad], &[], &[], &plane, 0.01)
            .expect("quarter frame qa");
    assert_eq!(
        qf.samples[0].max_penetration, 0.0,
        "integer frame 0 is clean"
    );
    assert_eq!(
        qf.samples.last().unwrap().max_penetration,
        0.0,
        "integer frame 1 is clean"
    );
    assert!(
        qf.worst_penetration > 0.015,
        "quarter-frame QA must catch mid-frame spike: {qf:?}"
    );

    // 3. Clip-stitching continuity QA passes on smooth seam and flags a 5° seam jump.
    let clip_a = AnimClip::new(
        "seg_a",
        0.5,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, Quat::IDENTITY),
            Keyframe::new(0.5, quat_from_rotation_x(0.4)),
        ])],
        vec![],
    )
    .unwrap();
    let clip_b_clean = AnimClip::new(
        "seg_b_clean",
        0.5,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            // Opposite quaternion hemisphere (-q) represents the exact same rotation -> must PASS!
            Keyframe::new(0.0, -quat_from_rotation_x(0.4)),
            Keyframe::new(0.5, quat_from_rotation_x(0.8)),
        ])],
        vec![],
    )
    .unwrap();
    let clip_b_jump = AnimClip::new(
        "seg_b_jump",
        0.5,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, quat_from_rotation_x(0.4 + 5.0_f32.to_radians())),
            Keyframe::new(0.5, quat_from_rotation_x(0.8)),
        ])],
        vec![],
    )
    .unwrap();

    let ok_stitch = check_clip_stitch_continuity(
        &skel,
        &clip_a,
        &clip_b_clean,
        &[0, 1],
        DEFAULT_STITCH_DOT_TOL,
        1e-4,
    )
    .expect("clean stitch");
    assert!(ok_stitch.passed && ok_stitch.mismatches.is_empty());
    assert!(ok_stitch.min_observed_abs_dot4 >= DEFAULT_STITCH_DOT_TOL);

    let bad_stitch = check_clip_stitch_continuity(
        &skel,
        &clip_a,
        &clip_b_jump,
        &[0, 1],
        DEFAULT_STITCH_DOT_TOL,
        1e-4,
    )
    .expect("jump stitch");
    assert!(!bad_stitch.passed && !bad_stitch.mismatches.is_empty());
    assert!(bad_stitch.max_angle_deg > 4.5);
}

#[test]
fn adversarial_edge_cases_open_air_zero_dof_warm_start_and_negative_validation() {
    let rig = build_hand_rig("edge_hand", 1.0);
    let d = hand_dof_count(&rig);

    // 1. Open-air anti-release guard: prop 5 m away -> g_opp == 0, pose stays near q_ref.
    let far_sphere = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.03 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 5.0, 5.0],
    };
    let q_ref = make_hand_q(&rig, 0.3);
    let mut q_air = q_ref.clone();
    let mut lp_air = rig.skeleton.bind_local_pose();
    let rep_air = solve_multi_contact_lm(
        &rig.skeleton,
        &rig.specs,
        &[],
        &rig.pads,
        &rig.capsules,
        &rig.self_pairs,
        &far_sphere,
        &ContactSolverConfig {
            leaky_alpha: 0.0,
            pose_prior_weight: 10.0,
            ..ContactSolverConfig::default()
        },
        &q_ref,
        &mut lp_air,
        &mut q_air,
    )
    .expect("open air");
    for (&a, &b) in q_air.iter().zip(q_ref.iter()) {
        assert!((a - b).abs() < 1e-4, "open air drifted from q_ref");
    }
    assert!(
        rep_air
            .pads
            .iter()
            .all(|p| p.engagement_alpha == 0.0 && p.normal_force == 0.0)
    );

    // 2. Zero-DOF read-only diagnostics (`specs = &[]`) and `max_iters = 0`.
    let mut lp_ro = rig.skeleton.bind_local_pose();
    let mut q_empty: Vec<f32> = Vec::new();
    let rep_ro = solve_multi_contact_lm(
        &rig.skeleton,
        &[],
        &[],
        &rig.pads,
        &rig.capsules,
        &rig.self_pairs,
        &far_sphere,
        &ContactSolverConfig::default(),
        &[],
        &mut lp_ro,
        &mut q_empty,
    )
    .expect("zero-dof diagnostic");
    assert_eq!(rep_ro.iterations, 0);
    assert_eq!(rep_ro.pads.len(), rig.pads.len());

    // 3. Lever-arm warm start + LM refinement path.
    let near_sphere = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.04 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 0.055, 0.055],
    };
    let mut q_warm = vec![0.8_f32; d];
    let mut lp_warm = rig.skeleton.bind_local_pose();
    let rep_warm = solve_multi_contact_lm(
        &rig.skeleton,
        &rig.specs,
        &rig.couplings,
        &rig.pads,
        &rig.capsules,
        &rig.self_pairs,
        &near_sphere,
        &ContactSolverConfig {
            warm_start_lever_arm: Some(LeverArmSeatConfig::default()),
            ..ContactSolverConfig::default()
        },
        &q_ref,
        &mut lp_warm,
        &mut q_warm,
    )
    .expect("warm start solve");
    assert!(rep_warm.max_bone_stretch <= 1e-5);

    // 4. Negative E-ANIM validation matrix (atomic: zero mutation on error).
    let assert_e_anim = |res: Result<(), scrim_core::Error>, ctx: &str| {
        let e = res.expect_err(ctx);
        assert_eq!(e.code, "E-ANIM", "{ctx}: got {e}");
    };
    let mut q_mut = vec![0.42_f32; d];
    let mut lp_mut = rig.skeleton.bind_local_pose();
    assert_e_anim(
        solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &[],
            &rig.pads,
            &[],
            &[],
            &near_sphere,
            &ContactSolverConfig {
                characteristic_radius: 1e-4,
                ..ContactSolverConfig::default()
            },
            &q_ref,
            &mut lp_mut,
            &mut q_mut,
        )
        .map(|_| ()),
        "L_char <= 1e-3",
    );
    assert_eq!(q_mut[0], 0.42, "must not mutate q on validation error");
    assert_e_anim(
        solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &[],
            &rig.pads,
            &[],
            &[],
            &near_sphere,
            &ContactSolverConfig {
                max_iters: MAX_LM_ITERS + 1,
                ..ContactSolverConfig::default()
            },
            &q_ref,
            &mut lp_mut,
            &mut q_mut,
        )
        .map(|_| ()),
        "> MAX_LM_ITERS",
    );
    assert_e_anim(
        solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &[],
            &rig.pads,
            &[],
            &[],
            &near_sphere,
            &ContactSolverConfig {
                friction_cone_iters: MAX_FRICTION_ITERS + 1,
                ..ContactSolverConfig::default()
            },
            &q_ref,
            &mut lp_mut,
            &mut q_mut,
        )
        .map(|_| ()),
        "> MAX_FRICTION_ITERS",
    );
    let too_many_pads = vec![rig.pads[0]; MAX_CONTACT_PADS + 1];
    assert_e_anim(
        solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &[],
            &too_many_pads,
            &[],
            &[],
            &near_sphere,
            &ContactSolverConfig::default(),
            &q_ref,
            &mut lp_mut,
            &mut q_mut,
        )
        .map(|_| ()),
        "> MAX_CONTACT_PADS",
    );
    let mut bad_pad = rig.pads[0];
    bad_pad.local_normal = Vec3::ZERO;
    assert_e_anim(
        solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &[],
            &[bad_pad],
            &[],
            &[],
            &near_sphere,
            &ContactSolverConfig::default(),
            &q_ref,
            &mut lp_mut,
            &mut q_mut,
        )
        .map(|_| ()),
        "zero pad normal",
    );
    assert_e_anim(
        solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &[], // empty pads with override_pad couplings!
            &[],
            &[],
            &near_sphere,
            &ContactSolverConfig::default(),
            &q_ref,
            &mut lp_mut,
            &mut q_mut,
        )
        .map(|_| ()),
        "oob override_pad when pads empty",
    );
    assert_e_anim(
        evaluate_ferrari_canny_epsilon(&[], &[0.7], Vec3::ZERO, 0.05, 0.005).map(|_| ()),
        "len mismatch fc",
    );
    assert_e_anim(
        solve_friction_cone_forces(&[], &[], Vec3::ZERO, 1e-4, Vec3::ZERO, Vec3::ZERO, 8)
            .map(|_| ()),
        "small L_char cone",
    );
}

#[test]
fn pass1_adversarial_regression_matrix() {
    let assert_e_anim = |res: Result<(), scrim_core::Error>, label: &str| {
        let err = res.expect_err(label);
        assert_eq!(err.code, "E-ANIM", "{label}: got {err:?}");
    };

    let skel = Skeleton::new(
        "qa_neg_skel",
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "tip",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.05, 0.0)),
            ),
        ],
    )
    .unwrap();
    let clip = AnimClip::new(
        "qa_clip",
        0.5,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, Quat::IDENTITY),
            Keyframe::new(0.5, Quat::IDENTITY),
        ])],
        vec![],
    )
    .unwrap();
    let plane = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 1.0, 0.0],
        offset: 0.0,
    });
    let pad = ContactPadSpec {
        bone_idx: 1,
        local_point: Vec3::ZERO,
        local_normal: Vec3::Y,
        target_depth: 0.0,
        seat_weight: 10.0,
        pen_weight: 100.0,
        align_weight: 0.0,
        friction_mu: 0.5,
        opposition_strength: 0.5,
        contact_enabled: true,
    };
    let caps = vec![
        BoneCapsuleSpec {
            bone_idx: 0,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.0, 0.04, 0.0),
            radius: 0.01,
        },
        BoneCapsuleSpec {
            bone_idx: 1,
            local_a: Vec3::ZERO,
            local_b: Vec3::new(0.0, 0.04, 0.0),
            radius: 0.01,
        },
    ];

    // 1. `sample_quarter_frame_contacts` negative validation matrix.
    for bad_hz in [0.0_f32, -30.0, f32::NAN, 1001.0] {
        assert_e_anim(
            sample_quarter_frame_contacts(&skel, &clip, bad_hz, &[pad], &[], &[], &plane, 0.01)
                .map(|_| ()),
            "bad frame_rate_hz",
        );
    }
    // Exceeds MAX_QA_FRAMES (e.g. 500s at 60 Hz = 30,000 frames > 4,096).
    let long_clip = AnimClip::new(
        "too_long",
        500.0,
        None,
        vec![BoneTrack::new("root").with_rotations(vec![
            Keyframe::new(0.0, Quat::IDENTITY),
            Keyframe::new(500.0, Quat::IDENTITY),
        ])],
        vec![],
    )
    .unwrap();
    assert_e_anim(
        sample_quarter_frame_contacts(&skel, &long_clip, 60.0, &[pad], &[], &[], &plane, 0.01)
            .map(|_| ()),
        "exceeds MAX_QA_FRAMES",
    );
    // Unsorted / duplicate self-collision pairs rejected.
    assert_e_anim(
        sample_quarter_frame_contacts(&skel, &clip, 30.0, &[pad], &caps, &[(1, 0)], &plane, 0.01)
            .map(|_| ()),
        "unsorted self pair",
    );
    assert_e_anim(
        sample_quarter_frame_contacts(
            &skel,
            &clip,
            30.0,
            &[pad],
            &caps,
            &[(0, 1), (0, 1)],
            &plane,
            0.01,
        )
        .map(|_| ()),
        "duplicate self pair",
    );
    // Negative engage_sd_tol and out-of-range target_depth = f32::MAX rejected.
    assert_e_anim(
        sample_quarter_frame_contacts(&skel, &clip, 30.0, &[pad], &[], &[], &plane, -0.01)
            .map(|_| ()),
        "negative engage_sd_tol",
    );
    let mut huge_depth_pad = pad;
    huge_depth_pad.target_depth = f32::MAX;
    assert_e_anim(
        sample_quarter_frame_contacts(
            &skel,
            &clip,
            30.0,
            &[huge_depth_pad],
            &[],
            &[],
            &plane,
            0.01,
        )
        .map(|_| ()),
        "huge target_depth in quarter frame qa",
    );

    // 2. `check_clip_stitch_continuity` negative matrix + pure-translation mismatch with dot4 == 1.0.
    assert_e_anim(
        check_clip_stitch_continuity(&skel, &clip, &clip, &[], DEFAULT_STITCH_DOT_TOL, 1e-4)
            .map(|_| ()),
        "empty bone_indices",
    );
    assert_e_anim(
        check_clip_stitch_continuity(&skel, &clip, &clip, &[0], 1.01, 1e-4).map(|_| ()),
        "min_abs_dot4 > 1",
    );
    assert_e_anim(
        check_clip_stitch_continuity(&skel, &clip, &clip, &[0], -0.1, 1e-4).map(|_| ()),
        "min_abs_dot4 < 0",
    );
    assert_e_anim(
        check_clip_stitch_continuity(&skel, &clip, &clip, &[0, 0], DEFAULT_STITCH_DOT_TOL, 1e-4)
            .map(|_| ()),
        "duplicate bone_idx",
    );
    let clip_shifted = AnimClip::new(
        "qa_shifted",
        0.5,
        None,
        vec![BoneTrack::new("root").with_translations(vec![
            Keyframe::new(0.0, Vec3::new(0.02, 0.0, 0.0)),
            Keyframe::new(0.5, Vec3::new(0.02, 0.0, 0.0)),
        ])],
        vec![],
    )
    .unwrap();
    let pos_rep = check_clip_stitch_continuity(
        &skel,
        &clip,
        &clip_shifted,
        &[0, 1],
        DEFAULT_STITCH_DOT_TOL,
        1e-3,
    )
    .expect("pos mismatch stitch");
    assert!(!pos_rep.passed && !pos_rep.mismatches.is_empty());
    assert!(
        pos_rep.min_observed_abs_dot4 >= 0.999_999 && pos_rep.max_pos_delta_m > 0.015,
        "expected pure translation mismatch with dot4==1.0: {pos_rep:?}"
    );

    // 3. Relative uniform-scale parity between `solve_multi_contact_lm` and `warm_start_lever_arm`
    //    at scale = (50.0, 50.0002, 50.0) (relative diff 4e-6 <= 1e-4, absolute diff 2e-4 > 1e-4).
    let spec = JointLimitSpec {
        bone_idx: 1,
        frame: finger_frame(),
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-1.0, 1.0],
        secondary_rad: [0.0, 0.0],
        preferred_rad: [0.0; 3],
    };
    let mut lp_scaled = skel.bind_local_pose();
    lp_scaled.bones[0].scale = Vec3::new(50.0, 50.0002, 50.0);
    let mut q_scaled = [0.1_f32];
    let warm_res = solve_multi_contact_lm(
        &skel,
        &[spec],
        &[],
        &[pad],
        &caps,
        &[],
        &plane,
        &ContactSolverConfig {
            max_iters: 2,
            warm_start_lever_arm: Some(LeverArmSeatConfig::default()),
            ..ContactSolverConfig::default()
        },
        &[0.1_f32],
        &mut lp_scaled,
        &mut q_scaled,
    );
    assert!(
        warm_res.is_ok(),
        "relative uniform scale 50.0 vs 50.0002 must pass both LM and warm-start: {warm_res:?}"
    );

    // 4. Overflowing external loads and sloppy non-unit pad normals rejected atomically.
    let mut lp_clean = skel.bind_local_pose();
    let mut q_clean = [0.1_f32];
    assert_e_anim(
        solve_multi_contact_lm(
            &skel,
            &[spec],
            &[],
            &[pad],
            &[],
            &[],
            &plane,
            &ContactSolverConfig {
                ext_force: Vec3::splat(f32::MAX),
                ..ContactSolverConfig::default()
            },
            &[0.1_f32],
            &mut lp_clean,
            &mut q_clean,
        )
        .map(|_| ()),
        "ext_force f32::MAX in LM",
    );
    assert_e_anim(
        solve_friction_cone_forces(
            &[],
            &[],
            Vec3::ZERO,
            0.05,
            Vec3::splat(f32::MAX),
            Vec3::ZERO,
            8,
        )
        .map(|_| ()),
        "ext_force f32::MAX in friction cone",
    );
    let mut sloppy_pad = pad;
    sloppy_pad.local_normal = Vec3::new(0.0, 1.0003, 0.0);
    assert_e_anim(
        solve_multi_contact_lm(
            &skel,
            &[spec],
            &[],
            &[sloppy_pad],
            &[],
            &[],
            &plane,
            &ContactSolverConfig::default(),
            &[0.1_f32],
            &mut lp_clean,
            &mut q_clean,
        )
        .map(|_| ()),
        "sloppy local_normal beyond 1e-4",
    );
}

#[test]
#[ignore = "run explicitly in --release to verify < 0.5 ms per-solve CPU budget"]
fn release_perf_budget_under_half_millisecond() {
    let rig = build_hand_rig("perf_hand", 1.0);
    let d = hand_dof_count(&rig);
    let cyl_x_rot = {
        let q = quat_from_axis_angle(Vec3::Z, PI * 0.5);
        [
            f64::from(q.x),
            f64::from(q.y),
            f64::from(q.z),
            f64::from(q.w),
        ]
    };
    let cyl = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
            half_height: 0.08,
            radius: 0.032,
        })),
        rotation_xyzw: cyl_x_rot,
        translation: [0.0, 0.055, 0.046],
    };
    let q_ref = vec![0.45_f32; d];
    let cfg = ContactSolverConfig {
        max_iters: 8,
        com_world: Vec3::new(0.0, 0.055, 0.046),
        characteristic_radius: 0.032,
        ..ContactSolverConfig::default()
    };

    // Warm up then time 200 solves.
    let mut times_us = Vec::with_capacity(200);
    for _ in 0..200 {
        let mut q = vec![0.65_f32; d];
        let mut lp = rig.skeleton.bind_local_pose();
        let t0 = std::time::Instant::now();
        let _ = solve_multi_contact_lm(
            &rig.skeleton,
            &rig.specs,
            &rig.couplings,
            &rig.pads,
            &rig.capsules,
            &rig.self_pairs,
            &cyl,
            &cfg,
            &q_ref,
            &mut lp,
            &mut q,
        )
        .unwrap();
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(f64::total_cmp);
    let median_us = times_us[times_us.len() / 2];
    let p95_us = times_us[(times_us.len() * 95) / 100];
    eprintln!(
        "[M8.2c perf] d={d}, pads={}, pairs={}, T=8: median={median_us:.1} us, p95={p95_us:.1} us",
        rig.pads.len(),
        rig.self_pairs.len()
    );
    assert!(
        median_us < 500.0,
        "M8.2c exceeded 500 us budget: median={median_us:.1} us"
    );
}
